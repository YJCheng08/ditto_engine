---
name: ditto
description: >-
  Use this skill when the user asks to optimize, evolve, or tune an LLM/Agent system prompt,
  source code file, or GPU kernel using Ditto Engine (GEPA Pareto search) with execution feedback.
---

# Ditto Engine Skill (`ditto`)

当用户要求用 Ditto（GEPA 进化优化器）自动优化提示词、策略代码或 GPU Kernel 时，**严格按以下 5 步执行（核心：先 1 轮试飞交互校准，再后台长跑）**。

## 硬性约束

1. **绝不凭空猜测模型接口与 Key**：如果用户未明确给出反思 LLM 的 `base_url` + `model`（以及 `command_json` 被测模型接口），先向用户确认，不要编造。
2. **禁止同目录并发写**：同一个 `--run-dir` 同时只能有一个 `ditto run` 进程。
3. **先 1 轮试飞，再放开预算**：建完初稿后必须先跑 `--max-iterations 1`，执行 `ditto status` 体检并与用户交互确认 Task Modify 后，再后台跑正式预算（`15~30 × |valset|`）。

---

## Step 0：定位 `ditto` 可执行文件

按以下顺序查找 `ditto`（Windows 为 `ditto.exe`），找到即用：
1. 本 Skill 所在插件内置二进制：`<this_skill_dir>/../../bin/ditto`（或 `ditto.exe`）；
2. 系统 `PATH` 中的 `ditto`；
3. 当前工作区内的 `./target/release/ditto`（若在源码仓库且尚未编译，先执行 `cargo build --release -p ditto-cli`）。

---

## Step 1：确定配置模式与产出目标

1. **评估类型（`evaluator.type`）**：
   - 优化 **LLM / Agent 提示词或工作流策略** → 选 **`command_json`**（编写轻量 `eval.py` 桥接脚本）。
   - 直接优化 **源码 / Kernel / 配置文件** → 选 **`shell_check`**（写入隔离目录直接跑检查命令）。
2. **数据模式（`mode`）**：
   - **`generalize`** *(默认)*：需泛化到未见过的新题（小数据集按 `50/50` 切分 `train`/`val`，或填 `pool`）。
   - **`multi`**：只在这批固定样本上搜索并留优（默认屏蔽 `expected` / `Expected answer` / `answer`）。
   - **`single`**：单一问题调优（无数据集文件），设 `"minibatch_size": 1`；开启 `"merge"` 需设 `"val_overlap_floor": 1`。
3. **区分产出目标 & 主观任务**：
   - 若求**推理期最优结果**（如刷覆盖率/算子寻优），在 `eval.py` 开启跨轮最佳产出归档/并集累计；
   - 若无客观测试，用固定 `temperature=0` + 细化 Rubric 的 LLM-as-a-Judge 评分，并配合 `max_chars` 防堆字数刷分。

---

## Step 2：编写初版 `eval.py` 与 `task.json`

`command_json` 脚本协议（UTF-8）：
- 从 `stdin` 读取 `{"candidate": {"system_prompt": "..."}, "split": "train"|"val", "id": 0, "example": {...}, "capture_traces": true}`。
- 调目标 LLM/Agent 时（尤其内网地址）用 `urllib.request.build_opener(urllib.request.ProxyHandler({}))` 绕过代理。
- 向 `stdout` 打印单行 JSON：`{"score": <float>, "objectives": {"pass": 0|1, ...}, "side_info": {"Stage": ..., "Detail": ..., "Reply (tail)": ...}}`（截断中间冗余日志，显式标出失败阶段）。

`shell_check` 任务注意：
- 将测试文件与评分器列入 `protect` 数组，防止候选覆盖或篡改作弊。
- 检查脚本在 `stdout` 打印 `DITTO_SCORE=<float>`（可选 `DITTO_SCORES={"metric": float}`；兼容旧版 `GEPA_SCORE=`/`GEPA_SCORES=`）。

`task.json` 关键配置（可用 `<ditto> init` 生成骨架）：
- 必填 `reflector.objective`、`reflector.background`、`reflector.lm`（`base_url`、`model`）和 `engine.stop`。
- 防膨胀与查手册护栏：`reflector.skills`（外挂参考文件或 `SKILL.md` 目录，**仅反思模型可见**）、`reflector.additional_instructions`、`reflector.max_chars`（超限自动触发重问压缩，不截断）。

---

## Step 3：单样本冒烟 + 第 1 轮试飞（Pilot）

1. **单样本冒烟**：用 `train` 第 1 条数据喂给 `eval.py`（或跑一次 `check`），确认退出码为 `0` 且能解析出合法分数。
2. **跑第 1 轮试飞**（测完 `#0` 基线并产出 `#1` 首轮子代）：
   ```bash
   <ditto> run task.json --run-dir runs/<name> --max-iterations 1 --budget 10 --fresh
   <ditto> status runs/<name>
   ```

---

## Step 4：暂停！与用户交互确认 Task Modify

根据首轮结果与 `<ditto> status` 输出（重点查看 `length:` 与 `diagnostics:`），**暂停并向用户逐项确认修改**：

1. **题目太粗/太噪**：混合大题建议按子模块拆成多条独立样本，配 `skip_perfect_score: true` 跳过满分题。
2. **膨胀或参数幻觉**：字数暴涨配 `reflector.max_chars` + `additional_instructions`；缺手册配 `reflector.skills`。
3. **Harness 卡死上限**：将客观算分留在 `eval.py` + `protect`，把“挑题/抽上下文/过滤命令”等策略函数抽成独立 `.py` 放进 `seed_files` 一起进化；独立组件用 `component_selector: "round_robin"`，强耦合切 `"all"`。
4. **子指标被主分门控拦截（`gate-blocked sub-metric leader`）**：**标量 `score` 决定进门，`objectives` 只管进门后选父代**；把关键子指标/过程健康度按小权重合入主分 `score`（高噪任务配 `acceptance: "improvement_or_equal"`），正交指标留给 `objectives` 与对应 `frontier`。
5. **续跑与重开保护**：只改护栏或引擎策略（如 `acceptance`、`max_chars`、`skills`）可直接原目录热更续跑；改了题库、组件或 `eval.py` 算分尺子时引擎会报错拦截，需先将首轮好规则固化进新版 `seed` 再加 `--fresh` 重开。

---

## Step 5：后台启动正式长跑并交付结果

1. 按 `15~30 × |valset|` 设预算并在后台运行（随时可用 `<ditto> status` / `<ditto> stop` 监控控制）：
   ```bash
   <ditto> run task.json --run-dir runs/<name> --budget <N>
   ```
2. 结束后读取 `runs/<name>/summary.json`、`best_candidate.json` 与 `best/*.txt`：对比基线与最优分数（含 `test_score`、`best_objectives`、`diagnostics`），总结核心改动并经确认后写入用户项目。
