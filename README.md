<p align="center">
  <img src="assets/ditto_logo.svg" alt="Ditto Engine Logo" width="480">
</p>

<p align="center">
  <strong>Improve anything — prompts, code, agent workflows, GPU kernels — using LLM-based reflection and Pareto-efficient evolutionary search.</strong>
</p>

<p align="center">
  <strong>English</strong> &ensp;|&ensp; <a href="README_zh.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="#workflow-using-ditto-with-an-llm-agent"><strong>Workflow</strong></a> &ensp;|&ensp;
  <a href="#1-quick-start-pre-built-binary"><strong>Quick Start</strong></a> &ensp;|&ensp;
  <a href="#2-build-from-source-and-manual-setup"><strong>Manual Setup</strong></a> &ensp;|&ensp;
  <a href="Agent.md"><strong>Agent.md</strong></a> &ensp;|&ensp;
  <a href="https://github.com/YJCheng08/ditto_engine/releases"><strong>Releases</strong></a>
</p>

<p align="center">
  <a href="https://github.com/YJCheng08/ditto_engine/releases"><img src="https://img.shields.io/github/v/release/YJCheng08/ditto_engine?logo=rust&logoColor=white&color=9333ea" alt="Release"></a>
  <a href="https://github.com/YJCheng08/ditto_engine/actions"><img src="https://img.shields.io/github/actions/workflow/status/YJCheng08/ditto_engine/release.yml?label=build&logo=github" alt="Build"></a>
  <a href="https://github.com/YJCheng08/ditto_engine"><img src="https://img.shields.io/github/stars/YJCheng08/ditto_engine?style=flat&logo=github&color=181717" alt="GitHub stars"></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-green?style=flat" alt="License"></a>
</p>

---

**Ditto Engine (`ditto`)** is a single-binary, cross-platform reflective evolutionary optimizer. Rather than collapsing everything into a single black-box scalar reward, `ditto` runs a tight loop of **real evaluation → LLM reflection on failure traces → Pareto frontier selection** to improve any text-represented artifact with minimal evaluations.

**Improve anything: if it can be evaluated, it can evolve** — **Agent system prompts**, **workflow policy scripts**, **source code**, and **GPU kernels** can all be optimized directly with zero Python runtime dependencies and no lock-in to a specific agent framework.

## Workflow: Using Ditto with an LLM Agent

<p align="center">
  <img src="assets/ditto_workflow.svg" alt="Ditto Engine Workflow" width="900">
</p>

- Hand off setup and optimization to your coding agent: [Agent.md](Agent.md)

---

## 1. Quick Start (Pre-built Binary)

If you already have a pre-built `ditto` binary (downloaded from [GitHub Releases](https://github.com/YJCheng08/ditto_engine/releases) or compiled locally at `target/release/ditto.exe`), the fastest path is to let your coding agent (Claude Code, Cursor, Antigravity, etc.) drive it:

### Option 1: One-Prompt Delegation to Your Coding Agent (Recommended)

Point your coding agent to `@Agent.md` and the `ditto` binary path, then state **(1) where the data is, (2) how candidates are evaluated & scored, and (3) what reflection LLM endpoint to use**:

> Read `@Agent.md` and use `ditto` to optimize my system prompt.  
> Datasets are at `data/train.jsonl` and `data/val.jsonl`; evaluate candidates as the system prompt against `http://127.0.0.1:8080/v1` (`<model-name>`) using my scoring script; use the same endpoint for reflection, run a 1-iteration dry-run calibration first, then launch a budget-50 run.

The coding agent follows [Agent.md](Agent.md) to write the evaluator bridge and `task.json`, calibrate with a single sample and a 1-iteration dry run, launch the background optimization, and deliver the best artifacts.

### Option 2: Run an Existing `task.json` Directly

```bash
# Start or resume (re-running the same command auto-resumes from checkpoint; add --fresh to restart)
./target/release/ditto run task.json --run-dir runs/my_task --budget 50

# Check progress (including length bloat and gate diagnostics) / stop gracefully
# Best artifacts are written under runs/my_task/best/ and summary.json
./target/release/ditto status runs/my_task
./target/release/ditto stop runs/my_task
```

### Option 3: Install as an Agent Skill Plugin (No Manual `@Agent.md`)

Extract the Release archive into `~/.gemini/config/plugins/` (Antigravity), `~/.claude/plugins/` (Claude Code), or `.agents/skills/ditto/` in your repo to auto-register the `ditto` skill along with its bundled `bin/ditto` binary.

---

## 2. Build from Source and Manual Setup

### 2.1 Build & Calibration Workflow

Prerequisites: a Rust toolchain (`cargo`), and any OpenAI-compatible chat endpoint (local/intranet SGLang, vLLM, or cloud API; `--budget 0` baseline-only runs require no LLM).

```bash
# 0. Build the single-file binary at target/release/ditto (ditto.exe on Windows)
cargo build --release -p ditto-cli

# 1. Generate a task template (eval supports command-json / shell-check / http)
./target/release/ditto init demo --mode generalize --eval command-json -o task.json

# 2. Run a 1-iteration dry run (baseline + 1 child), inspect `status`, and refine task.json if needed
./target/release/ditto run task.json --run-dir runs/demo --max-iterations 1 --budget 10 --fresh
./target/release/ditto status runs/demo

# 3. Launch full optimization after calibration (recommended budget: 15~30 × |valset|;
#    guardrail/strategy edits can resume in-place; dataset/scoring edits require --fresh)
./target/release/ditto run task.json --run-dir runs/demo --budget 50

# 4. Inspect progress (length & gate diagnostics) or stop gracefully at any time
./target/release/ditto status runs/demo
./target/release/ditto stop runs/demo
```

### 2.2 Minimal `task.json` Templates

#### Template A: Optimize LLM / Agent Prompts (`command_json`)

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

- **Written to `stdin`**: `{"candidate": {"system_prompt": "..."}, "split": "train", "id": 0, "example": {...}, "capture_traces": true}`.
- **Read from `stdout`** (full output or last line starting with `{`): `{"score": 1.0, "objectives": {"pass": 1.0, "speedup": 1.2}, "side_info": {"Error": "..."}}`.

#### Template B: Optimize Source Code / GPU Kernels (`shell_check`)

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

- Files listed in `protect` are verified by snapshot hash; candidate overwrites or script tampering immediately score `0.0`.
- `check` prints `DITTO_SCORE=<float>` on `stdout` as the primary score (legacy `GEPA_SCORE=` is also accepted; if omitted, exit code `0` scores `1.0` and non-zero scores `0.0`). Optionally print `DITTO_SCORES={"acc": 1.0, "speed": 1.5}` (or `GEPA_SCORES=`) for multi-objective Pareto optimization.

### 2.3 Configuration Quick Reference

| Setting | Description |
| :--- | :--- |
| **Data Modes (`mode`)** | `single` (single-task tuning, no dataset), `multi` (same-pool search with `expected` / `Expected answer` / `answer` auto-hidden), `generalize` (default, `train`+`val` or auto-split `pool`) |
| **Multi-component & Crossover (`merge`)** | Add multiple keys under `seed` / `seed_files` to cycle via `round_robin` (or `"all"` for tightly coupled components); add `"merge": {"max_invocations": 5, "val_overlap_floor": 1}` under `engine` for 3-way merge |
| **Full Lineage Memory** | Enabled by default (`reflector.lineage: false` disables): injects failed diff history, cross-branch champions, and per-objective leaders while rejecting duplicate proposals |
| **Reflection Guardrails & Anti-bloat** | Attach reference docs or `SKILL.md` dirs via `reflector.skills` (visible only to the reflector LM); enforce constraints via `reflector.additional_instructions`; auto-compress when exceeding `reflector.max_chars` |
| **Safe Task Modify Resume** | Changes limited to guardrails or engine policies (`acceptance`, `component_selector`, `merge`, etc.) hot-resume in place; dataset, component, frontier-type, or `eval.py` scoring changes are guarded and prompt `--fresh` |
| **Legacy Migration** | `ditto run old_task.json` auto-loads legacy `gepa_plugin` configs, or run `ditto convert old_task.json -o task.json` to migrate explicitly |
| **Auth & Proxy Bypass** | `reflector.lm.api`: `"openai"` (default, `/chat/completions`) or `"anthropic"` (`/messages`, e.g. `base_url: "https://api.anthropic.com/v1"`; Claude 4.6+/5 reject `temperature`, so set `"temperature": null`). API keys resolve in order: `reflector.lm.api_key` → `api_key_env` → `DITTO_LM_API_KEY` → `GEPA_LM_API_KEY` → `OPENAI_API_KEY` (`ANTHROPIC_API_KEY` when `api` is `anthropic`); loopback/private addresses (`localhost`, `127.*`, `10.*`, `172.16–31.*`, `192.168.*`) bypass system proxies automatically |
| **Run Artifacts** | `runs/<name>/best/*.txt` (best artifacts), `summary.json`, `checkpoint.json`, `lineage.json`, `ruler_fingerprint.json`, `run.log` |

---

## License

MIT
