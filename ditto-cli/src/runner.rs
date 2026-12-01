//! Engine runner: Adapter wiring, NDJSON event stream, atomic checkpointing, status, and stop.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use ditto_core::{Adapter, Candidate, DataId, Engine, EvalBatch, Event, Split};
use ditto_eval::{AnyEvaluator, Evaluator};
use ditto_reflect::{Lineage, OpenAiClient, Reflector};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::schema::LoadedTask;

#[derive(Clone, Debug)]
pub struct RunOptions {
    pub run_dir: PathBuf,
    pub budget: Option<usize>,
    pub max_iterations: Option<usize>,
    pub lm_base_url: Option<String>,
    pub lm_model: Option<String>,
    pub concurrency: Option<usize>,
    pub fresh: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentLengthInfo {
    pub seed_chars: usize,
    pub best_chars: usize,
    pub latest_chars: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SummaryJson {
    pub best_idx: usize,
    pub best_val_score: f64,
    pub test_score: Option<f64>,
    pub total_evals: usize,
    pub iterations: usize,
    pub num_candidates: usize,
    pub frontier_counts: FrontierCounts,
    pub best_objectives: BTreeMap<String, f64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub component_lengths: BTreeMap<String, ComponentLengthInfo>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrontierCounts {
    pub instance: usize,
    pub objective: usize,
    pub cartesian: usize,
}

pub struct CliAdapter {
    evaluator: AnyEvaluator,
    reflector: Reflector<OpenAiClient>,
    train_data: Vec<Value>,
    val_data: Vec<Value>,
    log_path: PathBuf,
}

impl CliAdapter {
    fn log_line(&self, line: &str) {
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&self.log_path) {
            let _ = writeln!(file, "{line}");
        }
    }

    fn emit_json(&self, val: &Value) {
        if let Ok(line) = serde_json::to_string(val) {
            println!("{line}");
            let _ = std::io::stdout().flush();
            self.log_line(&line);
        }
    }
}

impl Adapter for CliAdapter {
    fn evaluate(
        &mut self,
        candidate: &Candidate,
        split: Split,
        ids: &[DataId],
        capture_traces: bool,
    ) -> ditto_core::Result<EvalBatch> {
        let dataset = match split {
            Split::Train => &self.train_data,
            Split::Val => &self.val_data,
        };
        let mut examples = Vec::with_capacity(ids.len());
        for &id in ids {
            let ex = dataset
                .get(id)
                .ok_or_else(|| format!("example id {id} out of range for {split:?} (len={})", dataset.len()))?;
            examples.push(ex.clone());
        }
        let batch = self
            .evaluator
            .evaluate(candidate, split, ids, &examples, capture_traces)?;
        self.reflector.record_eval(candidate, split, &batch);
        Ok(batch)
    }

    fn propose(
        &mut self,
        parent: &Candidate,
        ids: &[DataId],
        eval: &EvalBatch,
        components: &[String],
    ) -> ditto_core::Result<BTreeMap<String, String>> {
        self.reflector.propose(parent, ids, eval, components)
    }

    fn on_event(&mut self, event: &Event) {
        if let Ok(val) = serde_json::to_value(event) {
            self.emit_json(&val);
        }
    }
}

/// Atomically write `bytes` to `path` via `<name>.tmp` in the same directory.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> ditto_core::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        "{}.tmp.{}",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("ditto"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

pub fn run_task(mut task: LoadedTask, opts: RunOptions) -> ditto_core::Result<SummaryJson> {
    fs::create_dir_all(&opts.run_dir)?;
    let log_path = opts.run_dir.join("run.log");

    for w in &task.warnings {
        eprintln!("warning: {w}");
    }

    if let Some(base) = opts.lm_base_url {
        task.spec.reflector.lm.base_url = base;
    }
    if let Some(model) = opts.lm_model {
        task.spec.reflector.lm.model = model;
    }
    if let Some(conc) = opts.concurrency {
        task.spec.evaluator.set_concurrency(conc);
    }

    let stop_file = opts.run_dir.join("STOP");
    if stop_file.exists() {
        let _ = fs::remove_file(&stop_file);
    }

    let mut config = task.spec.engine.clone();
    if let Some(b) = opts.budget {
        config.stop.max_metric_calls = Some(b);
    }
    if let Some(m) = opts.max_iterations {
        config.stop.max_iterations = Some(m);
    }
    config.stop.stop_file = Some(stop_file);

    let client = OpenAiClient::new(task.spec.reflector.lm.clone());
    let reflector = Reflector::new(client, task.spec.reflector.prompt.clone());
    let evaluator = AnyEvaluator::new(task.spec.evaluator.clone());

    let mut adapter = CliAdapter {
        evaluator,
        reflector,
        train_data: task.train_data.clone(),
        val_data: task.val_data.clone(),
        log_path,
    };

    let ckpt_path = opts.run_dir.join("checkpoint.json");
    let lineage_path = opts.run_dir.join("lineage.json");
    let ruler_path = opts.run_dir.join("ruler_fingerprint.json");
    let current_eval_hash = compute_ruler_hash(&task)?;

    let mut engine = if !opts.fresh && ckpt_path.exists() {
        let raw = fs::read_to_string(&ckpt_path)?;
        let mut ckpt_val: Value = serde_json::from_str(&raw)?;
        sync_merge_checkpoint_value(&mut ckpt_val, config.merge.as_ref())?;
        let mut resumed: Engine = serde_json::from_value(ckpt_val)?;

        let expected_comps: Vec<String> = task.seed.keys().cloned().collect();
        validate_resume_ruler(
            &resumed,
            &task,
            &expected_comps,
            config.frontier,
            &ruler_path,
            &current_eval_hash,
        )?;
        resumed.config = config;

        if let Ok(lin_raw) = fs::read_to_string(&lineage_path)
            && let Ok(lin) = serde_json::from_str::<Lineage>(&lin_raw)
        {
            adapter.reflector.lineage = lin;
        }
        adapter.reflector.lineage.sync_state(&resumed.state);
        adapter.emit_json(&json!({
            "event": "resumed",
            "iteration": resumed.state.iteration,
            "total_evals": resumed.state.total_evals,
            "candidates": resumed.state.candidates.len(),
        }));
        resumed
    } else {
        let eng = Engine::new(
            config,
            task.seed.clone(),
            task.train_data.len(),
            task.val_data.len(),
            &mut adapter,
        )?;
        adapter.reflector.lineage.sync_state(&eng.state);
        let seed_score = eng.state.val_average(0);
        adapter.emit_json(&json!({
            "event": "seed_evaluated",
            "val_score": seed_score,
            "total_evals": eng.state.total_evals,
        }));
        persist_checkpoint(&opts.run_dir, &eng, &adapter.reflector.lineage, &current_eval_hash)?;
        eng
    };

    while !engine.should_stop() {
        match engine.step(&mut adapter) {
            Ok(_) => {
                adapter.reflector.lineage.sync_state(&engine.state);
                persist_checkpoint(&opts.run_dir, &engine, &adapter.reflector.lineage, &current_eval_hash)?;
            }
            Err(e) => {
                if engine.config.raise_on_error {
                    adapter.reflector.lineage.sync_state(&engine.state);
                    let _ = persist_checkpoint(&opts.run_dir, &engine, &adapter.reflector.lineage, &current_eval_hash);
                    return Err(e);
                }
                adapter.on_event(&Event::Error {
                    iteration: engine.state.iteration,
                    message: e.to_string(),
                });
                adapter.reflector.lineage.sync_state(&engine.state);
                persist_checkpoint(&opts.run_dir, &engine, &adapter.reflector.lineage, &current_eval_hash)?;
            }
        }
    }

    adapter.reflector.lineage.sync_state(&engine.state);
    persist_checkpoint(&opts.run_dir, &engine, &adapter.reflector.lineage, &current_eval_hash)?;

    let (best_idx, best_cand) = engine.best();
    let best_cand_owned = best_cand.clone();
    let test_score = if !task.test_data.is_empty() {
        let ids: Vec<DataId> = (0..task.test_data.len()).collect();
        let batch = adapter
            .evaluator
            .evaluate(&best_cand_owned, Split::Val, &ids, &task.test_data, false)?;
        let mean = if batch.scores.is_empty() {
            0.0
        } else {
            batch.scores.iter().sum::<f64>() / batch.scores.len() as f64
        };
        Some(mean)
    } else {
        None
    };

    let summary = build_summary(&engine, best_idx, test_score, Some(&adapter.reflector.lineage));
    write_atomic(
        &opts.run_dir.join("summary.json"),
        serde_json::to_string_pretty(&summary)?.as_bytes(),
    )?;
    adapter.emit_json(&json!({
        "event": "completed",
        "best_idx": summary.best_idx,
        "best_val_score": summary.best_val_score,
        "test_score": summary.test_score,
        "total_evals": summary.total_evals,
        "iterations": summary.iterations,
        "num_candidates": summary.num_candidates,
    }));

    Ok(summary)
}

fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(FNV_PRIME);
    }
    *hash ^= 0xff;
    *hash = hash.wrapping_mul(FNV_PRIME);
}

fn hash_small_file(hash: &mut u64, path: &Path) {
    const MAX_HASH_BYTES: u64 = 1_048_576;
    if let Ok(meta) = fs::metadata(path)
        && meta.is_file()
        && meta.len() < MAX_HASH_BYTES
        && let Ok(bytes) = fs::read(path)
    {
        fnv1a_update(hash, path.to_string_lossy().as_bytes());
        fnv1a_update(hash, &bytes);
    }
}

fn compute_ruler_hash(task: &LoadedTask) -> ditto_core::Result<String> {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let eval_bytes = serde_json::to_vec(&task.spec.evaluator)?;
    fnv1a_update(&mut hash, &eval_bytes);

    match &task.spec.evaluator {
        ditto_eval::EvalConfig::CommandJson(c) => {
            let base = c.cwd.as_deref().unwrap_or(&task.task_dir);
            for arg in &c.args {
                let p = Path::new(arg);
                let resolved = if p.is_absolute() { p.to_path_buf() } else { base.join(p) };
                hash_small_file(&mut hash, &resolved);
            }
        }
        ditto_eval::EvalConfig::ShellCheck(s) => {
            fnv1a_update(&mut hash, s.check.as_bytes());
            let base = s.template_dir.as_deref().unwrap_or(&task.task_dir);
            for prot in &s.protect {
                let resolved = if prot.is_absolute() { prot.to_path_buf() } else { base.join(prot) };
                hash_small_file(&mut hash, &resolved);
            }
        }
        ditto_eval::EvalConfig::Http(_) => {}
    }
    Ok(format!("{hash:016x}"))
}

fn sync_merge_checkpoint_value(
    ckpt_val: &mut Value,
    merge_cfg: Option<&ditto_core::merge::MergeConfig>,
) -> ditto_core::Result<()> {
    let Some(obj) = ckpt_val.as_object_mut() else {
        return Err("invalid checkpoint JSON: expected object".into());
    };
    match merge_cfg {
        Some(mc) => {
            if obj.get("merge").is_none_or(Value::is_null) {
                obj.insert(
                    "merge".into(),
                    serde_json::to_value(ditto_core::merge::Merge::new(mc.clone()))?,
                );
            } else if let Some(m_obj) = obj.get_mut("merge").and_then(Value::as_object_mut) {
                m_obj.insert("config".into(), serde_json::to_value(mc)?);
            }
        }
        None => {
            obj.insert("merge".into(), Value::Null);
        }
    }
    Ok(())
}

fn validate_resume_ruler(
    resumed: &Engine,
    task: &LoadedTask,
    expected_comps: &[String],
    frontier: ditto_core::FrontierType,
    ruler_path: &Path,
    current_eval_hash: &str,
) -> ditto_core::Result<()> {
    let hint = "Pass `--fresh` or use a new `--run-dir` instead of mixing old and new evaluation scales.";
    if resumed.train_len != task.train_data.len() || resumed.val_len != task.val_data.len() {
        return Err(format!(
            "cannot resume: dataset split sizes changed (checkpoint train/val={}/{}, current={}/{}). {hint}",
            resumed.train_len,
            resumed.val_len,
            task.train_data.len(),
            task.val_data.len()
        )
        .into());
    }
    if resumed.state.components != expected_comps {
        return Err(format!(
            "cannot resume: seed components changed (checkpoint={:?}, current={expected_comps:?}). {hint}",
            resumed.state.components
        )
        .into());
    }
    if resumed.state.frontier_type != frontier {
        return Err(format!(
            "cannot resume: frontier type changed (checkpoint={:?}, current={frontier:?}). {hint}",
            resumed.state.frontier_type
        )
        .into());
    }
    if let Ok(raw_fp) = fs::read_to_string(ruler_path)
        && let Ok(fp) = serde_json::from_str::<Value>(&raw_fp)
        && let Some(prev_hash) = fp.get("eval_hash").and_then(Value::as_str)
        && prev_hash != current_eval_hash
    {
        return Err(format!(
            "cannot resume: evaluator config or grading script changed (previous hash {prev_hash} != current {current_eval_hash}). {hint}"
        )
        .into());
    }
    Ok(())
}

fn persist_checkpoint(
    run_dir: &Path,
    engine: &Engine,
    lineage: &Lineage,
    eval_hash: &str,
) -> ditto_core::Result<()> {
    write_atomic(&run_dir.join("checkpoint.json"), serde_json::to_string(engine)?.as_bytes())?;
    write_atomic(&run_dir.join("lineage.json"), serde_json::to_string(lineage)?.as_bytes())?;
    write_atomic(
        &run_dir.join("ruler_fingerprint.json"),
        serde_json::to_string(&json!({ "eval_hash": eval_hash }))?.as_bytes(),
    )?;
    let (_, best) = engine.best();
    write_atomic(
        &run_dir.join("best_candidate.json"),
        serde_json::to_string_pretty(best)?.as_bytes(),
    )?;
    let best_dir = run_dir.join("best");
    fs::create_dir_all(&best_dir)?;
    for (comp, text) in best {
        let fname = format!("{}.txt", sanitize_component_name(comp));
        write_atomic(&best_dir.join(fname), text.as_bytes())?;
    }
    Ok(())
}

fn sanitize_component_name(name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    if clean.is_empty() { "component".to_string() } else { clean }
}

fn collect_diagnostics(
    engine: &Engine,
    best_idx: usize,
    lineage: Option<&Lineage>,
) -> (BTreeMap<String, ComponentLengthInfo>, Vec<String>) {
    let mut lengths = BTreeMap::new();
    let mut diagnostics = Vec::new();

    for comp in &engine.state.components {
        let seed_chars = engine
            .state
            .candidates
            .first()
            .and_then(|c| c.get(comp))
            .map(|s| s.trim().chars().count())
            .unwrap_or(0);
        let best_chars = engine
            .state
            .candidates
            .get(best_idx)
            .and_then(|c| c.get(comp))
            .map(|s| s.trim().chars().count())
            .unwrap_or(0);
        let latest_chars = lineage
            .and_then(|lin| {
                lin.recent
                    .iter()
                    .rev()
                    .find_map(|&idx| lin.records.get(idx)?.texts.get(comp))
                    .map(|s| s.trim().chars().count())
            })
            .unwrap_or(best_chars);

        if seed_chars > 0 && latest_chars > seed_chars * 3 / 2 && latest_chars > seed_chars + 500 {
            diagnostics.push(format!(
                "component `{comp}` bloated from {seed_chars} to {latest_chars} chars (>1.5x seed); consider reflector.max_chars"
            ));
        }
        lengths.insert(
            comp.clone(),
            ComponentLengthInfo {
                seed_chars,
                best_chars,
                latest_chars,
            },
        );
    }

    if let Some(lin) = lineage {
        let mut obj_keys = std::collections::BTreeSet::new();
        for rec in &lin.records {
            for k in rec.objectives.keys() {
                obj_keys.insert(k.clone());
            }
        }
        for key in obj_keys {
            let best_accepted = engine
                .state
                .objective_scores
                .iter()
                .filter_map(|m| m.get(&key).copied())
                .fold(f64::NEG_INFINITY, f64::max);
            if !best_accepted.is_finite() {
                continue;
            }
            if let Some((rej_idx, rej_rec, rej_val)) = lin
                .records
                .iter()
                .enumerate()
                .filter(|(_, r)| !r.accepted)
                .filter_map(|(i, r)| r.objectives.get(&key).map(|&v| (i, r, v)))
                .max_by(|a, b| a.2.total_cmp(&b.2))
                && rej_val > best_accepted
            {
                diagnostics.push(format!(
                    "gate-blocked sub-metric leader #{rej_idx} on `{key}` ({rej_val:.4} > accepted {best_accepted:.4}, rejected on primary score {:.4})",
                    rej_rec.score
                ));
            }
        }
    }

    (lengths, diagnostics)
}

fn build_summary(
    engine: &Engine,
    best_idx: usize,
    test_score: Option<f64>,
    lineage: Option<&Lineage>,
) -> SummaryJson {
    let (component_lengths, diagnostics) = collect_diagnostics(engine, best_idx, lineage);
    SummaryJson {
        best_idx,
        best_val_score: engine.state.val_average(best_idx),
        test_score,
        total_evals: engine.state.total_evals,
        iterations: engine.state.iteration,
        num_candidates: engine.state.candidates.len(),
        frontier_counts: FrontierCounts {
            instance: engine.state.front_val.len(),
            objective: engine.state.front_objective.len(),
            cartesian: engine
                .state
                .front_cartesian
                .values()
                .map(|m| m.len())
                .sum(),
        },
        best_objectives: engine
            .state
            .objective_scores
            .get(best_idx)
            .cloned()
            .unwrap_or_default(),
        component_lengths,
        diagnostics,
    }
}

pub fn status_text(run_dir: &Path, as_json: bool) -> ditto_core::Result<String> {
    let ckpt_path = run_dir.join("checkpoint.json");
    let raw = fs::read_to_string(&ckpt_path)
        .map_err(|e| format!("failed to read `{}`: {e}", ckpt_path.display()))?;
    let engine: Engine = serde_json::from_str(&raw)?;
    let lineage: Option<Lineage> = fs::read_to_string(run_dir.join("lineage.json"))
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());
    let (best_idx, best_cand) = engine.best();
    let test_score = run_dir
        .join("summary.json")
        .exists()
        .then(|| fs::read_to_string(run_dir.join("summary.json")).ok())
        .flatten()
        .and_then(|s| serde_json::from_str::<SummaryJson>(&s).ok())
        .and_then(|s| s.test_score);

    let summary = build_summary(&engine, best_idx, test_score, lineage.as_ref());
    if as_json {
        return Ok(serde_json::to_string_pretty(&summary)?);
    }

    let budget_str = engine
        .config
        .stop
        .max_metric_calls
        .map(|b| b.to_string())
        .unwrap_or_else(|| "∞".to_string());
    // Line 1 is intentionally self-contained for collapsed UI views.
    let mut out = format!(
        "ditto status: iter={} evals={}/{} candidates={} best=#{} (val={:.4})",
        summary.iterations,
        summary.total_evals,
        budget_str,
        summary.num_candidates,
        summary.best_idx,
        summary.best_val_score
    );
    if let Some(ts) = summary.test_score {
        out.push_str(&format!(" test={ts:.4}"));
    }
    out.push_str(&format!(
        "\nfrontiers: instance={} objective={} cartesian={}",
        summary.frontier_counts.instance,
        summary.frontier_counts.objective,
        summary.frontier_counts.cartesian
    ));
    if !summary.best_objectives.is_empty() {
        let objs: Vec<String> = summary
            .best_objectives
            .iter()
            .map(|(k, v)| format!("{k}={v:.4}"))
            .collect();
        out.push_str(&format!("\nobjectives: {}", objs.join(", ")));
    }
    out.push_str(&format!(
        "\ncomponents: {}",
        best_cand.keys().cloned().collect::<Vec<_>>().join(", ")
    ));
    for (comp, info) in &summary.component_lengths {
        let pct = if info.seed_chars > 0 {
            (((info.latest_chars as f64 - info.seed_chars as f64) * 100.0) / info.seed_chars as f64)
                .round() as isize
        } else {
            0
        };
        out.push_str(&format!(
            "\nlength: {comp} seed={} chars, best={} chars, latest={} chars ({pct:+}%)",
            info.seed_chars, info.best_chars, info.latest_chars
        ));
    }
    if !summary.diagnostics.is_empty() {
        out.push_str(&format!("\ndiagnostics: {}", summary.diagnostics.join("; ")));
    }
    Ok(out)
}

pub fn stop_run(run_dir: &Path) -> ditto_core::Result<PathBuf> {
    fs::create_dir_all(run_dir)?;
    let stop_file = run_dir.join("STOP");
    write_atomic(&stop_file, b"stop\n")?;
    Ok(stop_file)
}
