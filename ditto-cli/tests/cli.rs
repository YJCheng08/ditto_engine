use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use serde_json::{Value, json};

fn ditto_bin() -> &'static str {
    env!("CARGO_BIN_EXE_ditto")
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ditto_cli_test_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn init_and_convert_legacy_task_work() {
    let dir = temp_dir("init_convert");
    let init_path = dir.join("demo.task.json");
    let st = Command::new(ditto_bin())
        .args(["init", "demo", "--mode", "multi", "--eval", "command-json", "-o"])
        .arg(&init_path)
        .status()
        .unwrap();
    assert!(st.success());
    let init_json: Value = serde_json::from_str(&fs::read_to_string(&init_path).unwrap()).unwrap();
    assert_eq!(init_json["schema_version"], 1);
    assert_eq!(init_json["mode"], "multi");
    assert_eq!(init_json["evaluator"]["type"], "command_json");

    // Convert a legacy gepa_plugin task.json
    let legacy_path = dir.join("legacy.json");
    let converted_path = dir.join("converted.json");
    fs::write(
        &legacy_path,
        serde_json::to_string_pretty(&json!({
            "mode": "single",
            "candidate": "file",
            "target": "solution.txt",
            "score": "command",
            "check": "{python} -c \"print('GEPA_SCORE=1.0')\"",
            "protect": ["tests/hidden.py"],
            "objective": "Solve puzzle",
            "seed": "init",
            "budget": 20
        }))
        .unwrap(),
    )
    .unwrap();

    let st2 = Command::new(ditto_bin())
        .args(["convert"])
        .arg(&legacy_path)
        .args(["-o"])
        .arg(&converted_path)
        .args(["--python", "py3"])
        .status()
        .unwrap();
    assert!(st2.success());
    let conv: Value = serde_json::from_str(&fs::read_to_string(&converted_path).unwrap()).unwrap();
    assert_eq!(conv["mode"], "single");
    assert_eq!(conv["evaluator"]["type"], "shell_check");
    assert_eq!(conv["evaluator"]["targets"]["target"], "solution.txt");
    assert!(conv["evaluator"]["check"].as_str().unwrap().starts_with("py3 "));
    assert_eq!(conv["engine"]["stop"]["max_metric_calls"], 20);

    // Also test converting a kernelbench.json-style generalize task (pool + array test + stop_at_score).
    let kb_legacy_path = dir.join("kb_legacy.json");
    let kb_conv_path = dir.join("kb_converted.json");
    fs::write(
        &kb_legacy_path,
        serde_json::to_string_pretty(&json!({
            "mode": "generalize",
            "candidate": "agents_md",
            "objective": "Optimize CUDA kernel prompt",
            "seed": "You are a CUDA engineer.",
            "score": "command",
            "check": "\"{python}\" \"{task_dir}/check.py\"",
            "data": "data.jsonl",
            "test": ["test.jsonl"],
            "stop_at_score": 1.0,
            "check_timeout": 900
        }))
        .unwrap(),
    )
    .unwrap();
    let st3 = Command::new(ditto_bin())
        .args(["convert"])
        .arg(&kb_legacy_path)
        .args(["-o"])
        .arg(&kb_conv_path)
        .status()
        .unwrap();
    assert!(st3.success());
    let kb_conv: Value = serde_json::from_str(&fs::read_to_string(&kb_conv_path).unwrap()).unwrap();
    assert_eq!(kb_conv["mode"], "generalize");
    assert_eq!(kb_conv["dataset"]["pool"], "data.jsonl");
    assert_eq!(kb_conv["dataset"]["test"], "test.jsonl");
    assert_eq!(kb_conv["engine"]["stop"]["score_threshold"], 1.0);
    assert_eq!(kb_conv["evaluator"]["type"], "command_json");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn end_to_end_run_resume_status_and_stop() {
    let dir = temp_dir("e2e");
    let run_dir = dir.join("run_out");
    let task_path = dir.join("task.json");

    // Mock OpenAI server: first call appends "good", subsequent calls append "x".
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_srv = Arc::clone(&calls);

    let srv = thread::spawn(move || {
        // Serve up to 8 requests; stop once listener drops or enough calls finish.
        for stream in listener.incoming().take(6) {
            let Ok(mut stream) = stream else { break };
            let mut buf = [0u8; 8192];
            let _ = stream.read(&mut buf);
            let n = calls_srv.fetch_add(1, Ordering::SeqCst);
            let proposed = if n == 0 { "good" } else { "good_extra" };
            let body = json!({
                "choices": [{
                    "message": {
                        "content": format!("```\n{proposed}\n```")
                    }
                }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    // Shell check scores 1.0 iff solution.txt contains "good", 0.0 otherwise.
    #[cfg(windows)]
    let check_cmd = "findstr /C:\"good\" solution.txt >nul && echo DITTO_SCORE=1.0 || echo DITTO_SCORE=0.0";
    #[cfg(unix)]
    let check_cmd = "grep -q good solution.txt && echo DITTO_SCORE=1.0 || echo DITTO_SCORE=0.0";

    // Legacy single-mode task auto-detected by `ditto run`.
    let legacy_task = json!({
        "name": "toy",
        "mode": "single",
        "candidate": "file",
        "target": "solution.txt",
        "score": "command",
        "check": check_cmd,
        "objective": "Include keyword good",
        "seed": "bad",
        "budget": 0
    });
    fs::write(&task_path, serde_json::to_string_pretty(&legacy_task).unwrap()).unwrap();

    // 1) Budget 0: seed evaluation only.
    let out0 = Command::new(ditto_bin())
        .args(["run"])
        .arg(&task_path)
        .args(["--run-dir"])
        .arg(&run_dir)
        .args(["--budget", "0"])
        .output()
        .unwrap();
    assert!(out0.status.success(), "stderr: {}", String::from_utf8_lossy(&out0.stderr));
    let stdout0 = String::from_utf8_lossy(&out0.stdout);
    assert!(stdout0.contains("\"seed_evaluated\""));
    assert!(stdout0.contains("\"completed\""));
    assert!(run_dir.join("checkpoint.json").exists());
    assert!(run_dir.join("summary.json").exists());

    // 2) Resume with higher budget and mock LM server: finds "good" with val_score=1.0.
    let out1 = Command::new(ditto_bin())
        .args(["run"])
        .arg(&task_path)
        .args(["--run-dir"])
        .arg(&run_dir)
        .args(["--budget", "10", "--max-iterations", "2", "--lm-base-url"])
        .arg(format!("http://{addr}/v1"))
        .output()
        .unwrap();
    assert!(out1.status.success(), "stderr: {}", String::from_utf8_lossy(&out1.stderr));
    let stdout1 = String::from_utf8_lossy(&out1.stdout);
    assert!(stdout1.contains("\"resumed\""), "stdout:\n{stdout1}");
    assert!(stdout1.contains("\"new_candidate\""), "stdout:\n{stdout1}");

    let best_txt = fs::read_to_string(run_dir.join("best").join("target.txt")).unwrap();
    assert_eq!(best_txt, "good");

    // 3) Check `ditto status` first-line summary.
    let st_out = Command::new(ditto_bin())
        .args(["status"])
        .arg(&run_dir)
        .output()
        .unwrap();
    assert!(st_out.status.success());
    let status_s = String::from_utf8_lossy(&st_out.stdout);
    let line1 = status_s.lines().next().unwrap();
    assert!(line1.starts_with("ditto status: "), "line1={line1}");
    assert!(line1.contains("val=1.0000"), "line1={line1}");

    // 4) Check `ditto stop` creates STOP sentinel.
    let stop_out = Command::new(ditto_bin())
        .args(["stop"])
        .arg(&run_dir)
        .output()
        .unwrap();
    assert!(stop_out.status.success());
    assert!(run_dir.join("STOP").exists());

    drop(srv);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pilot_calibration_skills_guard_and_diagnostics() {
    let dir = temp_dir("pilot_cal");
    let run_dir = dir.join("run_out");
    let task_path = dir.join("task.json");

    // Create a single skill file and a directory skill containing SKILL.md.
    let skill_file = dir.join("cli_ref.md");
    fs::write(&skill_file, "REF_SKILL_TOKEN: always preserve JSON contract.").unwrap();
    let skill_dir = dir.join("style_skill");
    fs::create_dir_all(&skill_dir).unwrap();
    fs::write(skill_dir.join("SKILL.md"), "DIR_SKILL_TOKEN: check exit codes.").unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let captured_prompts: Arc<std::sync::Mutex<Vec<String>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cap_srv = Arc::clone(&captured_prompts);
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_srv = Arc::clone(&calls);

    let srv = thread::spawn(move || {
        for stream in listener.incoming().take(4) {
            let Ok(mut stream) = stream else { break };
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut header_end = None;
            let mut content_len = None;
            loop {
                let n = stream.read(&mut tmp).unwrap_or(0);
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none()
                    && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    header_end = Some(pos + 4);
                    let hdrs = String::from_utf8_lossy(&buf[..pos]);
                    for line in hdrs.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse::<usize>().ok();
                        }
                    }
                }
                if let Some(hend) = header_end
                    && buf.len() >= hend + content_len.unwrap_or(0)
                {
                    break;
                }
            }
            if let Some(hend) = header_end {
                cap_srv
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf[hend..]).into_owned());
            }
            let n = calls_srv.fetch_add(1, Ordering::SeqCst);
            let proposed = if n == 0 { "same_tie_a" } else { "same_tie_b" };
            let body = json!({
                "choices": [{
                    "message": { "content": format!("```\n{proposed}\n```") }
                }]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    // Seed scores (0.5, aux=0.2); mutated child scores (0.5, aux=1.0).
    #[cfg(windows)]
    let check_cmd = "findstr /C:\"seed\" solution.txt >nul && (echo DITTO_SCORE=0.5& echo DITTO_SCORES={\"aux\":0.2}) || (echo DITTO_SCORE=0.5& echo DITTO_SCORES={\"aux\":1.0})";
    #[cfg(unix)]
    let check_cmd = "if grep -q seed solution.txt; then echo DITTO_SCORE=0.5; echo 'DITTO_SCORES={\"aux\":0.2}'; else echo DITTO_SCORE=0.5; echo 'DITTO_SCORES={\"aux\":1.0}'; fi";

    let mut task_json = json!({
        "schema_version": 1,
        "name": "pilot",
        "mode": "single",
        "seed": { "prompt": "seed_text" },
        "evaluator": {
            "type": "shell_check",
            "targets": { "prompt": "solution.txt" },
            "check": check_cmd,
            "timeout_secs": 10
        },
        "reflector": {
            "lm": {
                "base_url": format!("http://{addr}/v1"),
                "model": "mock"
            },
            "skills": ["cli_ref.md", "style_skill"],
            "additional_instructions": "IMPERATIVE_ONLY",
            "max_chars": 64,
            "objective": "Improve score and aux"
        },
        "engine": {
            "minibatch_size": 1,
            "stop": { "max_iterations": 1, "max_metric_calls": 20 }
        }
    });
    fs::write(&task_path, serde_json::to_string_pretty(&task_json).unwrap()).unwrap();

    // 1) Pilot iteration 1: child rejected on strict_improvement (0.5 <= 0.5) despite aux=1.0 > 0.2.
    let out1 = Command::new(ditto_bin())
        .args(["run"])
        .arg(&task_path)
        .args(["--run-dir"])
        .arg(&run_dir)
        .output()
        .unwrap();
    assert!(out1.status.success(), "stderr: {}", String::from_utf8_lossy(&out1.stderr));
    let prompts = captured_prompts.lock().unwrap();
    assert!(!prompts.is_empty());
    assert!(prompts[0].contains("REF_SKILL_TOKEN"));
    assert!(prompts[0].contains("DIR_SKILL_TOKEN"));
    assert!(prompts[0].contains("IMPERATIVE_ONLY"));
    assert!(prompts[0].contains("at most 64 characters"));
    drop(prompts);

    // 2) `ditto status` should report `length:` and `gate-blocked sub-metric leader`.
    let st_out = Command::new(ditto_bin())
        .args(["status"])
        .arg(&run_dir)
        .output()
        .unwrap();
    assert!(st_out.status.success());
    let status_s = String::from_utf8_lossy(&st_out.stdout);
    assert!(status_s.contains("length: prompt seed="), "status:\n{status_s}");
    assert!(
        status_s.contains("gate-blocked sub-metric leader #1 on `aux`"),
        "status:\n{status_s}"
    );

    // 3) Task Modify: switch acceptance to `improvement_or_equal` and hot-resume without `--fresh`.
    task_json["engine"]["acceptance"] = json!("improvement_or_equal");
    task_json["engine"]["stop"]["max_iterations"] = json!(2);
    fs::write(&task_path, serde_json::to_string_pretty(&task_json).unwrap()).unwrap();

    let out2 = Command::new(ditto_bin())
        .args(["run"])
        .arg(&task_path)
        .args(["--run-dir"])
        .arg(&run_dir)
        .output()
        .unwrap();
    assert!(out2.status.success(), "stderr: {}", String::from_utf8_lossy(&out2.stderr));
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert!(stdout2.contains("\"new_candidate\""), "stdout2:\n{stdout2}");

    // 4) Changing evaluator check without `--fresh` must fail safely with `--fresh` hint.
    task_json["evaluator"]["check"] = json!("echo DITTO_SCORE=1.0");
    task_json["engine"]["stop"]["max_iterations"] = json!(3);
    fs::write(&task_path, serde_json::to_string_pretty(&task_json).unwrap()).unwrap();

    let out3 = Command::new(ditto_bin())
        .args(["run"])
        .arg(&task_path)
        .args(["--run-dir"])
        .arg(&run_dir)
        .output()
        .unwrap();
    assert!(!out3.status.success());
    let stderr3 = String::from_utf8_lossy(&out3.stderr);
    assert!(stderr3.contains("--fresh"), "stderr3:\n{stderr3}");

    drop(srv);
    let _ = fs::remove_dir_all(&dir);
}
