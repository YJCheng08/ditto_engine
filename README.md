<p align="center">
  <img src="assets/ditto_logo.svg" alt="Ditto Engine Logo" width="480">
</p>

<p align="center">
  <strong>Improve anything — prompts, code, agent workflows, GPU kernels — using LLM-based reflection and Pareto-efficient evolutionary search.</strong>
</p>

<p align="center">
  <a href="#全流程如何配合-llm-agent-使用"><strong>全流程</strong></a> &ensp;|&ensp;
  <a href="#1-直接使用已有编译好的-ditto-可执行文件"><strong>快速开始</strong></a> &ensp;|&ensp;
  <a href="#2-如果你想自己搭建与手动配置"><strong>手动搭建</strong></a> &ensp;|&ensp;
  <a href="Agent.md"><strong>Agent.md</strong></a> &ensp;|&ensp;
  <a href="IMPLEMENTATION.md"><strong>实现说明</strong></a> &ensp;|&ensp;
  <a href="https://github.com/YJCheng08/ditto_engine/releases"><strong>Releases</strong></a> &ensp;|&ensp;
  <a href="https://arxiv.org/abs/2507.19457"><strong>Paper</strong></a>
</p>

<p align="center">
  <a href="https://github.com/YJCheng08/ditto_engine/releases"><img src="https://img.shields.io/github/v/release/YJCheng08/ditto_engine?logo=rust&logoColor=white&color=9333ea" alt="Release"></a>
  <a href="https://github.com/YJCheng08/ditto_engine/actions"><img src="https://img.shields.io/github/actions/workflow/status/YJCheng08/ditto_engine/release.yml?label=build&logo=github" alt="Build"></a>
  <a href="https://github.com/YJCheng08/ditto_engine"><img src="https://img.shields.io/github/stars/YJCheng08/ditto_engine?style=flat&logo=github&color=181717" alt="GitHub stars"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="License"></a>
</p>

---

**Ditto Engine（`ditto`）** 是一个单文件跨平台进化优化器，底层实现 **GEPA（遗传帕累托反思进化）** 算法。不同于把所有过程折叠成单一标量奖惩的黑盒调参，`ditto` 通过“真实评估 → 大模型阅读失败日志反思改写 → 帕累托留优”的闭环，用极少评估次数持续改进任意文本参数。

**Improve anything：只要能评测，就能进化** — **Agent 系统提示词**、**工作流策略脚本**、**源码**、**GPU Kernel** 都可以直接优化；不依赖 Python `gepa` / `litellm`，也不绑定特定 Agent 工具。

## 全流程：如何配合 LLM Agent 使用

```mermaid
flowchart TD
    Start["新任务：用 Ditto（GEPA）进化 Prompt 或代码"] --> InitA["0a. 立项准备（外层开发者 / 编码 Agent）<br/>定好三要素：① 初始种子 P0  ② 样本集 Train/Val  ③ 评估脚本或验收命令"]
    InitA --> InitB["0b. Init 测基线（ditto run --budget 0）<br/>用 P0 跑完整 Val 集测出初始 score，写入帕累托池生成 #0 号祖先"]
    InitB --> Step1

    subgraph Loop ["阶段 1..N：ditto 内部单轮进化闭环（随时可 ditto status / stop）"]
        Step1["1. 选父代 & 抽题（ditto-core）<br/>从帕累托池加权挑出父代 P + 抽出本轮小批量样本（Minibatch）"]
        Step2["2. 父代试跑（ditto-eval）<br/>驱动被测 Agent 或隔离编译测速 → 得 before 分 + 报错日志"]
        Step3["3. 反思改写（ditto-reflect + Lineage）<br/>拼装翻车轨迹 + 历史失败/最优分支 Diff → 反思 LLM 生成新候选 P'"]
        Step4["4. 子代复测（ditto-eval）<br/>拿新候选 P' 重跑同一批样本 → 得 after 分"]
        Gate{"5. 门控判分<br/>after > before ?"}
        Reject["淘汰：不进帕累托池<br/>失败 Diff 记入 lineage.json 防重踩坑"]
        Accept["晋级：跑完整 Val 集算总账<br/>更新多维帕累托池，原子落盘 checkpoint.json 与 best/"]

        Step1 --> Step2 --> Step3 --> Step4 --> Gate
        Gate -- "否（未涨分）" --> Reject
        Gate -- "是（涨分）" --> Accept
    end

    Reject --> CheckStop{"达到预算或目标分?"}
    Accept --> CheckStop
    CheckStop -- "否（继续下一轮）" --> Step1
    CheckStop -- "是（收敛交付）" --> Done["输出最优产物 runs/目录/best/*.txt 与 summary.json"]

    classDef init fill:#EFF6FF,stroke:#2563EB,color:#1E3A8A,stroke-width:1.5px;
    classDef core fill:#F8FAFC,stroke:#475569,color:#0F172A,stroke-width:1.5px;
    classDef eval fill:#ECFEFF,stroke:#0891B2,color:#164E63,stroke-width:1.5px;
    classDef reflect fill:#FAF5FF,stroke:#9333EA,color:#581C87,stroke-width:1.5px;
    classDef pass fill:#ECFDF5,stroke:#059669,color:#064E3B,stroke-width:1.5px;
    classDef rej fill:#FFFBEB,stroke:#D97706,color:#78350F,stroke-width:1.5px;

    class Start,Step1,Gate,CheckStop core;
    class InitA,InitB init;
    class Step2,Step4 eval;
    class Step3 reflect;
    class Accept,Done pass;
    class Reject rej;
```

- 让你的编码 Agent 自动接管配置与调优：[Agent.md](Agent.md)
- 实现原理、算法细节与源码索引：[IMPLEMENTATION.md](IMPLEMENTATION.md)

---

## 1. 直接使用（已有编译好的 `ditto` 可执行文件）

如果你手里已经有了编译好的 `ditto`（从 [GitHub Releases](https://github.com/YJCheng08/ditto_engine/releases) 下载或本机 `target/release/ditto.exe`），推荐直接交给编码 Agent（Claude Code、Cursor、Antigravity 等）跑：

### 方式一：一句话交给编码 Agent 自动完成（推荐）

把 `@Agent.md` 和 `ditto` 路径交给你的编码 Agent，然后只需在对话框里说清楚 **① 数据在哪、② 怎么评估打分、③ 反思大模型接口是什么**，例如：

> 请阅读 `@Agent.md`，用 `ditto` 帮我优化系统提示词。  
> 数据在 `data/train.jsonl` 和 `data/val.jsonl`；评估时把候选作为 system prompt 发给 `http://127.0.0.1:8080/v1`（`<model-name>`）运行我的判分逻辑；反思模型也用这个地址，先跑 1 轮试飞校准后再跑 50 预算。

编码 Agent 会按 [Agent.md](Agent.md) 自动编写评估桥接脚本和 `task.json`、先跑单样本与 1 轮试飞校准、后台启动优化，最后把最优结果交付给你。

### 方式二：直接运行现成 `task.json`

```bash
# 启动或断点续跑（中断后重跑同一命令自动从 checkpoint 恢复；加 --fresh 从头重跑）
./target/release/ditto run task.json --run-dir runs/my_task --budget 50

# 随时查看进度（含字数膨胀与门控诊断）/ 优雅停止（最优产物输出在 runs/my_task/best/ 与 summary.json）
./target/release/ditto status runs/my_task
./target/release/ditto stop runs/my_task
```

### 方式三：作为 Agent Skill 插件安装（免手动 `@Agent.md`）

将 Release 压缩包解压到 `~/.gemini/config/plugins/`（Antigravity）、`~/.claude/plugins/`（Claude Code）或项目 `.agents/skills/ditto/`，即可自动注册 `ditto` Skill 与内置的 `bin/ditto` 二进制，无需每次手动 `@Agent.md`。

---

## 2. 如果你想自己搭建与手动配置

### 2.1 从源码编译与运行流程

前置条件：Rust 工具链（`cargo`），以及任意 OpenAI 兼容聊天接口（本地/内网 SGLang、vLLM 或云端 API；仅跑 `--budget 0` 基线时无需大模型）。

```bash
# 0. 编译单文件可执行程序 target/release/ditto（Windows 为 ditto.exe）
cargo build --release -p ditto-cli

# 1. 生成任务模板（eval 可选 command-json / shell-check / http）
./target/release/ditto init demo --mode generalize --eval command-json -o task.json

# 2. 先跑 1 轮试飞（测完基线 + 1 个子代），再 `status` 体检并按需交互修改 task.json
./target/release/ditto run task.json --run-dir runs/demo --max-iterations 1 --budget 10 --fresh
./target/release/ditto status runs/demo

# 3. 校准确认后启动正式优化（预算建议 15~30 × |valset|；改了护栏/策略可直接续跑，改了题库/算分需加 --fresh）
./target/release/ditto run task.json --run-dir runs/demo --budget 50

# 4. 随时查看进度（含字数与门控诊断）或优雅停止
./target/release/ditto status runs/demo
./target/release/ditto stop runs/demo
```

### 2.2 两类最小 `task.json` 模板

#### 模板 A：优化 LLM Agent 提示词（`command_json`）

```json
{
  "schema_version": 1,
  "mode": "generalize",
  "seed": { "system_prompt": "You are a careful coding assistant." },
  "dataset": { "train": "train.jsonl", "val": "val.jsonl" },
  "evaluator": {
    "type": "command_json",
    "program": "python",
    "args": ["-X", "utf8", "eval_agent.py"],
    "cwd": ".",
    "concurrency": 2,
    "timeout_secs": 300
  },
  "reflector": {
    "lm": { "base_url": "http://127.0.0.1:8080/v1", "model": "default" },
    "objective": "Maximize pass rate and speed."
  },
  "engine": { "minibatch_size": 3, "stop": { "max_metric_calls": 50 } }
}
```

- **引擎写给 `stdin`**：`{"candidate": {"system_prompt": "..."}, "split": "train", "id": 0, "example": {...}, "capture_traces": true}`。
- **脚本写回 `stdout`**（整段或最后一行以 `{` 开头的 JSON）：`{"score": 1.0, "objectives": {"pass": 1.0, "speedup": 1.2}, "side_info": {"Error": "..."}}`。

#### 模板 B：直接优化代码 / GPU Kernel 文件（`shell_check`）

```json
{
  "schema_version": 1,
  "mode": "single",
  "seed_files": { "code": "solve.py" },
  "evaluator": {
    "type": "shell_check",
    "template_dir": ".",
    "targets": { "code": "solve.py" },
    "protect": ["check.py"],
    "check": "python check.py",
    "timeout_secs": 60
  },
  "reflector": {
    "lm": { "base_url": "http://127.0.0.1:8080/v1", "model": "default" },
    "objective": "Pass all checks as fast as possible."
  },
  "engine": { "minibatch_size": 1, "stop": { "max_metric_calls": 20 } }
}
```

- `protect` 里的文件会被快照校验，候选覆盖或脚本篡改直接记 `0` 分。
- `check` 在 `stdout` 打印 `DITTO_SCORE=<浮点数>` 作为主分（兼容旧版 `GEPA_SCORE=`；不打印则退出码 `0` 记 `1.0`，非 `0` 记 `0.0`）；可选打印 `DITTO_SCORES={"acc": 1.0, "speed": 1.5}`（兼容 `GEPA_SCORES=`）维护多目标帕累托前沿。

### 2.3 常用配置速查

| 配置项 | 说明 |
| :--- | :--- |
| **数据模式（`mode`）** | `single`（单题调优，无需题库）、`multi`（同题库搜索并自动隐藏 `expected` / `Expected answer` / `answer`）、`generalize`（默认，`train`+`val` 或 `pool` 自动切分） |
| **多组件与交叉（`merge`）** | `seed` / `seed_files` 放多个 key 即按 `round_robin` 轮流改写（强耦合可切 `"all"`）；`engine` 加 `"merge": {"max_invocations": 5, "val_overlap_floor": 1}` 开启三路合并 |
| **全量谱系记忆** | 默认开启（`reflector.lineage: false` 可关闭）：自动注入历史失败 Diff、跨分支最优与子指标榜首，并拦截重复提案 |
| **反思护栏与防膨胀** | `reflector.skills` 挂载参考手册或 `SKILL.md` 目录（仅反思模型可见）；`reflector.additional_instructions` 追加改写纪律；`reflector.max_chars` 超限自动重问压缩 |
| **安全 Task Modify 续跑** | 仅改护栏或引擎策略（`acceptance`、`component_selector`、`merge` 等）直接原目录热更续跑；改题库、组件、前沿类型或 `eval.py` 算分逻辑时会拦截并提示 `--fresh` |
| **旧版迁移** | 直接 `ditto run old_task.json` 自动兼容旧版 `gepa_plugin` 配置，或 `ditto convert old_task.json -o task.json` 导出新格式 |
| **鉴权与代理** | API Key 依次读取 `reflector.lm.api_key` → `DITTO_LM_API_KEY` → `GEPA_LM_API_KEY` → `OPENAI_API_KEY`；访问 `localhost`/`127.*`/`10.*`/`172.16–31.*`/`192.168.*` 自动绕过代理 |
| **运行产物** | `runs/<name>/best/*.txt`（最优文本）、`summary.json`、`checkpoint.json`、`lineage.json`、`ruler_fingerprint.json`、`run.log` |

---

## Citation

Ditto Engine 的进化内核与反思帕累托算法基于 [GEPA](https://github.com/gepa-ai/gepa)：

```bibtex
@misc{agrawal2025gepareflectivepromptevolution,
      title={GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning},
      author={Lakshya A Agrawal and Shangyin Tan and Dilara Soylu and Noah Ziems and Rishi Khare and Krista Opsahl-Ong and Arnav Singhvi and Herumb Shandilya and Michael J Ryan and Meng Jiang and Christopher Potts and Koushik Sen and Alexandros G. Dimakis and Ion Stoica and Dan Klein and Matei Zaharia and Omar Khattab},
      year={2025},
      eprint={2507.19457},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2507.19457},
}
```

## License

MIT
