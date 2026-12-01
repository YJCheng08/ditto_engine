# Agent.md — 编码 Agent 使用 `ditto`（Ditto Engine）的标准操作指南

本文写给编码 Agent（Claude Code、Cursor、DSH、Antigravity 等）。当用户给你一个 `ditto` 可执行文件（或当前仓库），并用一句话提出“用 Ditto / GEPA 优化我的提示词 / 代码 / Kernel”时，**严格按以下 5 步执行**。

---

## 硬性约束（必读）

1. **绝不凭空猜测模型接口与 Key**：如果用户没有明确给出反思 LLM 的 `base_url` + `model`（以及 `command_json` 被测模型接口），必须先询问用户，不要自己编造。
2. **禁止同目录并发写**：同一个 `--run-dir` 同时只能运行一个 `ditto run` 进程，否则 `checkpoint.json` 会互相覆盖。
3. **先 1 轮试飞交互校准，再后台长跑**：绝不建完初稿就直接挂机跑几十轮；必须先跑 `--max-iterations 1`，执行 `ditto status` 体检并向用户确认任务调整后再放开预算。
4. **后台运行正式预算**：`--budget > 0` 的长跑任务放到后台执行，不要阻塞对话；用 `ditto status <run_dir>`（首行即为自包含摘要）观察进度，用 `ditto stop <run_dir>` 优雅停止。

---

## Step 1：确认评估模式、数据模式与产物目标

1. **决定评估类型（`evaluator.type`）**：
   - 优化 **LLM / Agent 提示词或工作流策略** → 选 **`command_json`**（编写轻量 `eval.py` 桥接脚本）。
   - 直接优化 **一份源码 / Kernel / 配置文件** → 选 **`shell_check`**（写入隔离工作区直接跑检查命令）。
2. **决定数据模式（`mode`）与产出目标**：
   - **`generalize`** *(默认)*：需要泛化到未见过的新题。提供 `train` + `val`（或单一 `pool` 自动切分；小数据按 `50/50` 切分，正式预算按 `15~30 × |valset|` 估算）。
   - **`multi`**：只在这批固定样本上搜索并留优（引擎默认屏蔽 `expected` / `Expected answer` / `answer` 防抄答案）。
   - **`single`**：单一问题调优（无需数据集文件），设 `"minibatch_size": 1`；若开启 `"merge"` 需设 `"val_overlap_floor": 1`。
   - **区分两种交付物**：
     - **求通用 Prompt/代码**：以验证集最优候选 `best/*.txt` 为最终产出；
     - **推理期搜索（如刷高分支覆盖率 / 搜最优算子）**：提示用户在 `eval.py` 额外对每次有效运行做跨轮最佳产出归档/并集累计（参考 `track_best_outputs`）。
3. **无客观测试的主观任务**：必须在 `eval.py` 中使用 **固定 `temperature=0` + 细化 Rubric 的 LLM-as-a-Judge** 评分，并在后续校准 `max_chars` 防止堆字数刷分。

---

## Step 2：编写初版 `eval.py` 与 `task.json`

### 2.1 `eval.py` 最小模板（强调“分段报错 + 截断长日志”）

```python
import json, sys, urllib.request

SOLVER_URL = "http://<host>:<port>/v1/chat/completions"
SOLVER_MODEL = "<model-id>"

def call_solver(system_prompt: str, user_prompt: str) -> str:
    body = json.dumps({
        "model": SOLVER_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.6,
    }).encode("utf-8")
    req = urllib.request.Request(SOLVER_URL, data=body, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 绕过内网代理
    with opener.open(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"] or ""

def main():
    req = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    prompt = req["candidate"]["system_prompt"]
    ex = req["example"]
    capture_traces = bool(req.get("capture_traces", True))

    reply = call_solver(prompt, ex["problem"])
    # TODO: 替换为实际判分逻辑，按阶段标注失败点并保留关键子目标到 objectives
    score, stage, passed, detail = 0.0, "grade", False, "replace with real grader"

    out = {"score": float(score), "objectives": {"pass": 1.0 if passed else 0.0}}
    if capture_traces:
        out["side_info"] = {
            "Problem": ex["problem"][:1200],
            "Stage": stage,
            "Detail": detail[-1500:],       # 截断冗余过程输出，保留明确失分原因
            "Reply (tail)": reply[-500:],   # 单轮工具输出尽量精简
        }
    print(json.dumps(out, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
```

### 2.2 生成 `task.json`

可用 `ditto init <name> --mode <mode> --eval <command-json|shell-check> -o task.json` 生成骨架后填充：
- **`reflector.objective` / `reflector.background`**：写清优化目标、打分规则、输出契约与已知坑点。
- **可选护栏（防止膨胀与瞎编）**：
  - `reflector.skills`：挂载 `.md` / `.txt` 或含 `SKILL.md` 的目录，**仅给反思模型查表**，不进被测候选；
  - `reflector.additional_instructions`：常驻改写风格纪律（如“仅用祈使句短条目”）；
  - `reflector.max_chars`：超过上限时引擎自动重问压缩，不暴力截断（建议设为 clean seed 的 `1.2x~1.5x`）。
- **`protect`**（仅 `shell_check`）：将测试脚本与评分器列入 `protect` 防作弊。

---

## Step 3：单样本冒烟 + 第 1 轮试飞（Pilot）

1. **单样本冒烟**：
   - `command_json`：喂 `train` 第 1 条 JSON 给 `python -X utf8 eval.py`，确认退出码 `0` 且 `stdout` 返回合法 JSON；
   - `shell_check`：确认初始文件能运行 `check` 并输出 `DITTO_SCORE=`（兼容 `GEPA_SCORE=`）或合法退出码。
2. **跑第 1 轮试飞（同时测完 `#0` 基线 + 第 1 个变异子代 `#1`）**：
   ```bash
   ditto run task.json --run-dir runs/<name> --max-iterations 1 --budget 10 --fresh
   ```
   紧接着运行体检命令：
   ```bash
   ditto status runs/<name>
   ```

---

## Step 4：暂停并执行《五维交互校准（Modify Task）》

拿到第 1 轮真实结果与 `ditto status` 输出后，**必须暂停，主动向用户汇报首轮体检情况**，并对照下面 5 类问题与用户逐一确认修改：

1. **题目设置（拆大题 / 控噪）**
   - 若多个子模块揉在 1 道题（`val_len=1`）或波动过大：建议**拆分成按模块划分的多条样本**以撑开帕累托前沿，并开启 `skip_perfect_score: true` + `perfect_score` 跳过已满分样本；若是求最终产出任务，开启跨轮最优结果归档/并集。
2. **Prompt 护栏与反馈配方**
   - 若 `ditto status` 报字数暴涨（`>1.5x seed`）或出现瞎编参数：建议补上 `reflector.max_chars`、`reflector.additional_instructions` 和只给反思看的 `reflector.skills`；同时精简 `eval.py` 中的 `side_info`、高亮格式报错。
3. **Harness 策略组件拆分（裁判与策略分离）**
   - 若提示词怎么改都受限于 `eval.py` 里写死的逻辑（如过滤规则、抽源码上下文策略、多轮节奏）：建议把**客观裁判锁进 `eval.py` + `protect`**，把**卡脖子的策略函数抽成独立 `.py` 放进 `seed_files` 一起进化**（在 `background` 写清工具边界）。
   - 多组件互不干扰用 `component_selector: "round_robin"` + `merge`；接口强耦合则切为 `"all"`。
4. **主分门控与帕累托前沿对齐**
   - **记住**：标量 `score` 决定子代能不能进门，`objectives` 仅用于进门后的父代抽样！
   - 若 `ditto status` 出现 `gate-blocked sub-metric leader`（子指标创新高但主分未过门控）：建议**把关键子指标/过程健康度按小权重（如 `0.05`）并入主分 `score`**，高噪声任务可设 `engine.acceptance: "improvement_or_equal"`；正交子指标留给 `objectives`，并选对 `engine.frontier`（`instance` / `objective` / `hybrid` / `cartesian`）。
5. **安全续跑 vs 换尺重开**
   - **仅修改护栏（`skills`/`max_chars`/`additional_instructions`）或引擎策略（`acceptance`/`component_selector`/`merge` 等）**：原 `--run-dir` 直接续跑即可，引擎会自动热更新配置。
   - **修改了题库数量、组件列表、`frontier` 类型或 `eval.py` 算分尺子**：引擎会报错拦截混比；先让用户确认把第 1 轮有效改动合入新版 `seed`，再加 `--fresh`（或新开 `--run-dir`）开跑。

---

## Step 5：后台启动正式长跑并交付结果

1. **启动正式优化**（按 `15~30 × |valset|` 设定预算，放到后台执行）：
   ```bash
   ditto run task.json --run-dir runs/<name> --budget <N>
   ```
2. **监控与交付**：
   - 通过 `ditto status runs/<name>` 查进度，可用 `ditto stop runs/<name>` 优雅停止。
   - 完成后读取 `runs/<name>/summary.json`、`best_candidate.json` 与 `best/*.txt`，向用户汇报**基线 vs 最优分数**（含 `test_score`、各子指标、`diagnostics` 与核心规则改动），经确认后写入用户目标文件。
