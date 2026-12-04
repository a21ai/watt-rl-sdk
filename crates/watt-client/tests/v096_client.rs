//! `v0.9.6` watt-client fleet-feedback tests: sweep lineage verdicts, artifact download retry,
//! `list_active` 405 fallback, failure tails, dataset builder options, and autopilot checks.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use watt_client::{
    AutopilotCheck, AutopilotCheckConfig, AutopilotSnapshot, CheckStatus, DomainCheckResult,
    EndpointCheck, FleetLineageConfig, GitProbe, ProcessCheck, ProcessState, RowAction,
    SweepRunner, TrialEval, WattConfig, WattTrainClient, Wt02BuildOptions, Wt02DatasetBuilder,
};
use watt_rl_sdk::{
    append_fleet_correction_to, append_fleet_experiment_to, ExperimentRecord, ExperimentVerdict,
    FleetCorrection, MetricDirection, ParamDist, ParamSpec, Protein, ProteinConfig, ProteinSpace,
    RecordKind, TapeRecordBuilder, TrainJobSpec, TrialConfig, Wt02ShardReader, Wt02ShardWriter,
};

type Route = dyn Fn(&str, &str, &[u8], &str) -> (u16, Vec<(String, String)>, Vec<u8>) + Send + Sync;

/// Minimal HTTP/1.1 mock: `route(method, path, body, base_url) -> (status, headers, body)`.
struct Mock {
    base: String,
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl Mock {
    fn start(route: Arc<Route>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let base_bg = base.clone();
        let join = thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((s, _)) => handle(s, &*route, &base_bg),
                    Err(_) => thread::sleep(Duration::from_millis(2)),
                }
            }
        });
        Self {
            base,
            stop,
            join: Some(join),
        }
    }
}

impl Drop for Mock {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn handle(mut s: TcpStream, route: &Route, base: &str) {
    let _ = s.set_nonblocking(false);
    let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
    let mut raw = Vec::new();
    let mut tmp = [0u8; 4096];
    let hdr_end = loop {
        match s.read(&mut tmp) {
            Ok(0) | Err(_) => return,
            Ok(n) => {
                raw.extend_from_slice(&tmp[..n]);
                if let Some(p) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break p + 4;
                }
            }
        }
    };
    let hdr = String::from_utf8_lossy(&raw[..hdr_end]).to_string();
    let clen: usize = hdr
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse().ok())?
        })
        .unwrap_or(0);
    while raw.len() < hdr_end + clen {
        match s.read(&mut tmp) {
            Ok(0) | Err(_) => break,
            Ok(n) => raw.extend_from_slice(&tmp[..n]),
        }
    }
    let mut first = hdr.lines().next().unwrap_or("").split_whitespace();
    let method = first.next().unwrap_or("");
    let path = first.next().unwrap_or("");
    let (status, headers, body) = route(method, path, &raw[hdr_end..], base);
    let mut resp = format!(
        "HTTP/1.1 {status} X\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in headers {
        resp.push_str(&format!("{k}: {v}\r\n"));
    }
    resp.push_str("\r\n");
    let _ = s.write_all(resp.as_bytes());
    let _ = s.write_all(&body);
}

fn json(status: u16, body: &str) -> (u16, Vec<(String, String)>, Vec<u8>) {
    (
        status,
        vec![("Content-Type".into(), "application/json".into())],
        body.as_bytes().to_vec(),
    )
}

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("watt_client_v096_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn client(base: &str) -> WattTrainClient {
    WattTrainClient::new(WattConfig::new(base, "watt_test"))
        .with_artifact_retry(4, Duration::from_millis(5))
}

// ---------------------------------------------------------------------------------------------

#[test]
fn artifact_download_retries_transient_redirect_failures() {
    let hits = Arc::new(AtomicUsize::new(0));
    let h = Arc::clone(&hits);
    let mock = Mock::start(Arc::new(move |_m, path, _b, base| {
        if path.starts_with("/v1/train/jobs/j1/artifacts/") {
            let n = h.fetch_add(1, Ordering::SeqCst);
            if n < 2 {
                return json(503, r#"{"error":"busy"}"#);
            }
            return (
                302,
                vec![("Location".into(), format!("{base}/r2/obj"))],
                Vec::new(),
            );
        }
        if path == "/r2/obj" {
            return (200, vec![], vec![7u8; 2_170_000]);
        }
        json(404, "{}")
    }));
    let bytes = client(&mock.base)
        .download_train_artifact("j1", "candidate.wrl6")
        .unwrap();
    assert_eq!(bytes.len(), 2_170_000);
    assert_eq!(hits.load(Ordering::SeqCst), 3);

    // Non-transient 404 fails immediately.
    let err = client(&mock.base)
        .download_train_artifact("nope", "x")
        .unwrap_err();
    assert!(err.contains("404"), "{err}");
}

#[test]
fn list_active_falls_back_to_post_list_on_405_and_never_posts_submit() {
    let posted_submit = Arc::new(AtomicBool::new(false));
    let ps = Arc::clone(&posted_submit);
    let mock = Mock::start(Arc::new(move |m, path, body, _| match (m, path) {
        ("GET", p) if p.starts_with("/v1/train/jobs?") => json(
            405,
            r#"{"ok":false,"error":"method not allowed; use POST"}"#,
        ),
        ("POST", "/v1/train/jobs/list") => {
            assert_eq!(body, br#"{"status":"active"}"#);
            json(
                200,
                r#"{"jobs":[{"id":"a","status":"running"},{"id":"b","status":"succeeded"}]}"#,
            )
        }
        ("POST", "/v1/train/jobs") => {
            ps.store(true, Ordering::SeqCst);
            json(400, "{}")
        }
        _ => json(404, "{}"),
    }));
    let jobs = client(&mock.base).list_active().unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].id, "a");
    assert!(!posted_submit.load(Ordering::SeqCst));
}

#[test]
fn submit_and_wait_error_carries_stderr_tail_and_all_streams_serializes_null() {
    let spec_body = Arc::new(Mutex::new(String::new()));
    let sb = Arc::clone(&spec_body);
    let mock = Mock::start(Arc::new(move |m, path, body, _| match (m, path) {
        ("POST", "/v1/train/jobs") => {
            *sb.lock().unwrap() = String::from_utf8_lossy(body).to_string();
            json(202, r#"{"id":"f1","status":"queued"}"#)
        }
        ("GET", "/v1/train/jobs/f1") => json(
            200,
            r#"{"id":"f1","status":"failed","exit_code":2,"node":"aspen-006","stderr_tail":"Error: CUDA OOM at batch 3","stdout_tail":"[dataset] prep 4/4"}"#,
        ),
        _ => json(404, "{}"),
    }));
    let spec = TrainJobSpec::wt02_for_stream("asg", None);
    let err = client(&mock.base)
        .submit_and_wait(
            &spec,
            Duration::from_millis(5),
            Duration::from_secs(5),
            |_| {},
        )
        .unwrap_err();
    assert!(err.contains("CUDA OOM at batch 3"), "{err}");
    assert!(err.contains("[dataset] prep 4/4"), "{err}");
    assert!(err.contains("aspen-006"), "{err}");
    // All streams = no stream key (Mission Control then omits `--stream`).
    let body = spec_body.lock().unwrap().clone();
    assert!(!body.contains("\"stream\""), "{body}");
}

// ---------------------------------------------------------------------------------------------

fn sweep_mock() -> Mock {
    let n = Arc::new(AtomicUsize::new(0));
    Mock::start(Arc::new(move |m, path, _b, _| {
        if m == "POST" && path == "/v1/train/jobs" {
            let id = n.fetch_add(1, Ordering::SeqCst) + 1;
            return json(202, &format!(r#"{{"id":"g{id}","status":"queued"}}"#));
        }
        if let Some(rest) = path.strip_prefix("/v1/train/jobs/") {
            if rest.contains("/artifacts/") {
                return (200, vec![], b"WRL6-GRID".to_vec());
            }
            let id = rest;
            // Job g1 fails on the node; the others succeed.
            if id == "g1" {
                return json(
                    200,
                    r#"{"id":"g1","status":"failed","exit_code":1,"stderr_tail":"boom"}"#,
                );
            }
            return json(
                200,
                &format!(r#"{{"id":"{id}","status":"succeeded","exit_code":0}}"#),
            );
        }
        json(404, "{}")
    }))
}

fn lineage_cfg(dir: &Path) -> FleetLineageConfig {
    FleetLineageConfig {
        project: "grid-proj".into(),
        model: "m".into(),
        capability: "c".into(),
        arch: "wrl7_multihead".into(),
        baseline: 1.0,
        ceiling: None,
        direction: MetricDirection::HigherIsBetter,
        metric_desc: "lockbox".into(),
        lineage_dir: Some(dir.to_path_buf()),
    }
}

fn run_grid(dir: &Path, predicate: bool) -> Vec<String> {
    let mock = sweep_mock();
    let space = ProteinSpace::new(vec![ParamSpec::new(
        "hidden",
        ParamDist::UniformPow2 { min: 32, max: 128 },
    )]);
    let mut runner = SweepRunner::new(
        WattTrainClient::new(WattConfig::new(&mock.base, "k")),
        Protein::new(space, ProteinConfig::default()),
        1,
        3,
    )
    .with_poll_interval(Duration::from_millis(5))
    .with_max_wait(Duration::from_secs(5))
    .with_fleet_lineage(lineage_cfg(dir));
    if predicate {
        runner = runner.with_promote_predicate(|eval, _art| eval.score > 5.0);
    }
    let cfgs = vec![TrialConfig::default(); 3];
    let mut calls = 0;
    runner
        .run_grid(
            &cfgs,
            |_, tid| TrainJobSpec::wt02_default(format!("t{tid}"), 1),
            |_, _| {
                calls += 1;
                // g2 -> eval error, g3 -> score 9.0
                if calls == 1 {
                    Err("lockbox file missing".into())
                } else {
                    Ok(TrialEval::new(9.0))
                }
            },
        )
        .unwrap();
    let path = dir.join("grid-proj.jsonl");
    let out = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    out.lines().map(str::to_string).collect()
}

#[test]
fn sweep_lineage_defaults_to_held_records_failures_and_promotes_only_via_predicate() {
    let dir = tmp("grid");
    let lines = run_grid(&dir, false);
    assert_eq!(
        lines.len(),
        3,
        "failed trials must be written too: {lines:#?}"
    );
    assert!(
        lines[0].contains("\"verdict\":\"rejected\"")
            && lines[0].contains("\"job_id\":\"g1\"")
            && lines[0].contains("boom")
    );
    assert!(
        lines[1].contains("\"verdict\":\"rejected\"") && lines[1].contains("lockbox file missing")
    );
    assert!(
        lines[2].contains("\"verdict\":\"held\"")
            && lines[2].contains("\"job_id\":\"g3\"")
            && lines[2].contains("\"arch\":\"wrl7_multihead\"")
    );
    assert!(lines
        .iter()
        .all(|l| !l.contains("\"verdict\":\"promoted\"")));

    let lines = run_grid(&dir, true);
    assert!(
        lines[2].contains("\"verdict\":\"promoted\""),
        "{}",
        lines[2]
    );
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------

#[test]
fn dataset_builder_last_n_days_lockbox_row_transform_and_lossless_tails() {
    let base = tmp("builder");
    let in_dir = base.join("in");
    std::fs::create_dir_all(&in_dir).unwrap();
    let day0 = 1_764_806_400_000i64; // 2025-12-04 00:00 UTC
    let mut buf = Vec::new();
    for day in 0..5i64 {
        let mut raw = Vec::new();
        {
            let mut w = Wt02ShardWriter::new(&mut raw).unwrap();
            for r in 0..4i64 {
                let seq = (day * 10 + r) as u64 + 1;
                let tenant = if r == 3 { 99 } else { 1 };
                TapeRecordBuilder::new(RecordKind::Decision, day0 + day * 86_400_000 + r * 1000)
                    .tenant(tenant)
                    .stream(1)
                    .schema_hash(0xBEEF)
                    .features(&[1234.0, r as f32])
                    .logits(&[0.1, 0.9])
                    .decision_seq(seq)
                    .cont_targets(&[10.0 + day as f32])
                    .encode_into(&mut buf)
                    .unwrap();
                w.write_raw_record(&buf).unwrap();
            }
            w.finish().unwrap();
        }
        std::fs::write(in_dir.join(format!("2025120{}.wt02", day + 4)), raw).unwrap();
    }

    let days_seen = Arc::new(Mutex::new(Vec::new()));
    let ds = Arc::clone(&days_seen);
    let out = base.join("out");
    let lb = base.join("lb");
    let built = Wt02DatasetBuilder::new("demo")
        .with_split_fracs(0.75, 0.25)
        .with_causal_residual_window(2)
        .build_with_options(
            &in_dir,
            &out,
            &lb,
            Wt02BuildOptions::new()
                .with_lockbox_last_days(2)
                .with_row_transform(move |row, ctx| {
                    ds.lock().unwrap().push(ctx.day);
                    if row.tenant_id == 99 {
                        return RowAction::Drop;
                    }
                    row.features[0] = 0.0; // PII scrub
                    RowAction::Keep
                }),
        )
        .unwrap();
    assert_eq!(built.total_records, 15);
    assert_eq!(built.lockbox_records, 6, "last 2 days x 3 kept rows");
    assert_eq!(built.train_records + built.val_records, 9);
    let mut days = days_seen.lock().unwrap().clone();
    days.dedup();
    assert_eq!(days.len(), 5);

    let lock_raw = zstd::stream::decode_all(
        std::fs::read(built.lockbox_shard.unwrap())
            .unwrap()
            .as_slice(),
    )
    .unwrap();
    let mut seqs = Vec::new();
    for rec in Wt02ShardReader::new(&lock_raw).unwrap() {
        let rec = rec.unwrap();
        assert!(rec.ts_ms >= day0 + 3 * 86_400_000);
        assert_eq!(rec.feature(0), Some(0.0));
        assert_eq!(rec.schema_hash(), 0xBEEF);
        assert_eq!(rec.num_logits(), 2);
        assert_ne!(rec.tenant_id, 99);
        seqs.push(
            rec.decision_seq()
                .expect("decision_seq survives the re-encode"),
        );
    }
    assert_eq!(seqs, vec![31, 32, 33, 41, 42, 43]);
    let manifest = std::fs::read_to_string(&built.manifest_path).unwrap();
    assert!(!manifest.contains("lockbox.wt02"));
    let _ = std::fs::remove_dir_all(&base);
}

// ---------------------------------------------------------------------------------------------

#[test]
fn autopilot_extension_checks_report_worst_status_and_skip_corrections() {
    let dir = tmp("autopilot");
    let rec = ExperimentRecord::new(
        "ap",
        "m",
        "c",
        "r1",
        ExperimentVerdict::Held,
        "mingru",
        1.0,
        1.0,
        None,
        MetricDirection::HigherIsBetter,
        "x",
    );
    let w = append_fleet_experiment_to(&dir, &rec).unwrap();
    append_fleet_correction_to(
        &dir,
        &FleetCorrection::new(
            "ap",
            "m",
            "c",
            w.experiment_seq,
            ExperimentVerdict::Rejected,
            "audit",
        ),
    )
    .unwrap();

    let cfg = AutopilotCheckConfig::new("ap", &dir).with_lineage_dir(&dir);
    let ok = ("ok_check", |_: &AutopilotSnapshot| {
        DomainCheckResult::new("ok_check", CheckStatus::Ok, "fine")
    });
    let warn = ("warn_check", |s: &AutopilotSnapshot| {
        DomainCheckResult::new("warn_check", CheckStatus::Warn, "stale")
            .with_data(serde_json::json!({ "verdict": s.last_lineage_verdict }))
    });
    let report =
        AutopilotSnapshot::collect_with_checks(&cfg, None, || serde_json::json!({}), &[&ok, &warn]);
    assert_eq!(report.overall, CheckStatus::Warn);
    assert!(report.step1_monitor_required);
    assert_eq!(report.checks.len(), 2);
    assert_eq!(
        report.snapshot.last_lineage_verdict.as_deref(),
        Some("held")
    );
    assert!(report
        .to_json_pretty()
        .contains("\"step1_monitor_required\": true"));
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------

#[test]
fn submit_and_wait_keys_on_job_id_and_exposes_submit_response() {
    let mock = Mock::start(Arc::new(|m, path, _b, _| match (m, path) {
        ("POST", "/v1/train/jobs") => json(
            202,
            r#"{"id":"local-7","job_id":"mc-42","run":42,"status":"queued"}"#,
        ),
        ("GET", "/v1/train/jobs/mc-42") => {
            json(200, r#"{"id":"mc-42","status":"succeeded","exit_code":0}"#)
        }
        ("GET", p) if p.starts_with("/v1/train/jobs/mc-42/artifacts/") => {
            (200, vec![], b"WRL6".to_vec())
        }
        ("GET", "/v1/train/jobs/bad-1") => json(
            200,
            r#"{"id":"bad-1","status":"failed","exit_code":3,"node":"aspen-006","stderr_tail":"panic: x"}"#,
        ),
        _ => json(404, "{}"),
    }));
    let c = client(&mock.base);
    let spec = TrainJobSpec::wt02_default("asg", 1);
    let ok = c
        .submit_and_wait(
            &spec,
            Duration::from_millis(5),
            Duration::from_secs(5),
            |_| {},
        )
        .unwrap();
    assert_eq!(ok.submit.job_id.as_deref(), Some("mc-42"));
    assert_eq!(ok.submit.run, Some(42));
    assert_eq!(ok.artifact_bytes, b"WRL6");

    let mock2 = Mock::start(Arc::new(|m, path, _b, _| match (m, path) {
        ("POST", "/v1/train/jobs") => json(202, r#"{"id":"bad-1","status":"queued"}"#),
        ("GET", "/v1/train/jobs/bad-1") => json(
            200,
            r#"{"id":"bad-1","status":"failed","exit_code":3,"node":"aspen-006","stderr_tail":"panic: x"}"#,
        ),
        _ => json(404, "{}"),
    }));
    let err = client(&mock2.base)
        .submit_and_wait_detailed(
            &spec,
            Duration::from_millis(5),
            Duration::from_secs(5),
            |_| {},
        )
        .unwrap_err();
    assert_eq!(err.submit.as_ref().unwrap().id, "bad-1");
    assert_eq!(
        err.status.as_ref().unwrap().node.as_deref(),
        Some("aspen-006")
    );
    assert!(err.message.contains("panic: x") && err.message.contains("aspen-006"));
}

#[test]
fn autopilot_git_probe_levels_and_builtin_process_endpoint_checks() {
    let dir = tmp("ap2");
    let off = AutopilotSnapshot::collect(
        &AutopilotCheckConfig::new("ap2", &dir).with_git_probe(GitProbe::Off),
        None,
        || serde_json::Value::Null,
    );
    assert_eq!(off.git_probe, "off");
    let cfg = AutopilotCheckConfig::new("ap2", &dir).with_git_cache_ttl(Duration::from_secs(60));
    assert_eq!(
        AutopilotSnapshot::collect(&cfg, None, || serde_json::Value::Null).git_probe,
        "fresh"
    );
    assert_eq!(
        AutopilotSnapshot::collect(&cfg, None, || serde_json::Value::Null).git_probe,
        "cached"
    );
    let head = AutopilotSnapshot::collect(
        &AutopilotCheckConfig::new("ap2", &dir).with_git_probe(GitProbe::HeadOnly),
        None,
        || serde_json::Value::Null,
    );
    assert_eq!(head.git_probe, "head_only");

    let mock = Mock::start(Arc::new(|_m, path, _b, _| match path {
        "/healthz" => json(200, r#"{"ok":true}"#),
        _ => json(503, "{}"),
    }));
    let up = EndpointCheck::new("api", format!("{}/healthz", mock.base)).expecting("\"ok\":true");
    let down = EndpointCheck::new("api2", format!("{}/other", mock.base));
    let proc_missing = ProcessCheck::new("ghost", "watt-v096-no-such-process-zz9");
    assert_eq!(up.name(), "api");
    let report = AutopilotSnapshot::collect_with_checks(
        &AutopilotCheckConfig::new("ap2", &dir).with_git_probe(GitProbe::Off),
        None,
        || serde_json::Value::Null,
        &[&up, &down, &proc_missing],
    );
    assert_eq!(report.checks[0].status, CheckStatus::Ok);
    assert_eq!(report.checks[1].status, CheckStatus::Fail);
    // NotRunning is Fail; if pgrep is unavailable the probe reports Warn (ProbeFailed), never Ok.
    assert_ne!(
        report.checks[2].status,
        CheckStatus::Ok,
        "{:?}",
        report.checks[2]
    );
    assert_eq!(report.overall, CheckStatus::Fail);
    assert!(matches!(
        watt_client::probe_process("watt-v096-no-such-process-zz9"),
        ProcessState::NotRunning | ProcessState::ProbeFailed { .. }
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ledger_completeness_check_fails_on_unledgered_or_heuristic_deciders() {
    let dir = tmp("ledger_check");
    let id = watt_rl_sdk::ModelId::new("ap3", "Roswell");
    let reg = watt_rl_sdk::LiveDecisionRegistry::new("ap3")
        .register_live_decision_model("wake_t3", &id, "wake_t3");
    let check = watt_client::LedgerCompletenessCheck::new(reg.clone(), &dir);
    let cfg = AutopilotCheckConfig::new("ap3", &dir).with_git_probe(GitProbe::Off);
    let r =
        AutopilotSnapshot::collect_with_checks(&cfg, None, || serde_json::Value::Null, &[&check]);
    assert_eq!(r.overall, CheckStatus::Fail);
    assert_eq!(
        r.checks[0].data["missing_from_ledger"][0]["model"],
        "Roswell"
    );

    let mut rec = ExperimentRecord::new(
        "ap3",
        "Roswell",
        "wake_t3",
        "r",
        ExperimentVerdict::Promoted,
        "deltanet",
        0.8,
        0.7,
        Some(1.0),
        MetricDirection::HigherIsBetter,
        "roc_auc",
    );
    rec.generation = 1;
    append_fleet_experiment_to(&dir, &rec).unwrap();
    let r =
        AutopilotSnapshot::collect_with_checks(&cfg, None, || serde_json::Value::Null, &[&check]);
    assert_eq!(r.overall, CheckStatus::Ok);

    let bad = watt_client::LedgerCompletenessCheck::new(
        reg.register_decision(
            "reflex_blend",
            watt_rl_sdk::Decider::HandTunedBlend {
                description: "0.5*p_err+0.3*p_esc+0.2*H".into(),
            },
        ),
        &dir,
    );
    let r = AutopilotSnapshot::collect_with_checks(&cfg, None, || serde_json::Value::Null, &[&bad]);
    assert_eq!(r.overall, CheckStatus::Fail);
    assert_eq!(
        r.checks[0].data["heuristic_deciders"][0]["kind"],
        "hand_tuned_blend"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn list_jobs_passes_project_and_status_filters() {
    let seen = Arc::new(Mutex::new(String::new()));
    let s2 = Arc::clone(&seen);
    let mock = Mock::start(Arc::new(move |m, path, _b, _| {
        if m == "GET" && path.starts_with("/v1/train/jobs") {
            *s2.lock().unwrap() = path.to_string();
            return json(
                200,
                r#"{"jobs":[{"id":"a","status":"running"},{"id":"b","status":"failed"},{"id":"c","status":"queued"}]}"#,
            );
        }
        json(404, "{}")
    }));
    let c = client(&mock.base);
    let active = c.list_jobs(Some("shreddys tacos"), Some("active")).unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        "/v1/train/jobs?project=shreddys%20tacos&status=active"
    );
    assert_eq!(
        active.iter().map(|j| j.id.as_str()).collect::<Vec<_>>(),
        ["a", "c"]
    );
    let failed = c.list_jobs(None, Some("failed")).unwrap();
    assert_eq!(failed.len(), 1);
    assert_eq!(c.list_jobs(None, None).unwrap().len(), 3);
    assert_eq!(*seen.lock().unwrap(), "/v1/train/jobs");
}

#[test]
fn dataset_builder_leakage_guard_fails_the_build_on_the_agentd_leak() {
    let base = tmp("leakbuild");
    let in_dir = base.join("in");
    std::fs::create_dir_all(&in_dir).unwrap();
    let mut raw = Vec::new();
    {
        let mut w = Wt02ShardWriter::new(&mut raw).unwrap();
        let mut buf = Vec::new();
        for i in 0..400usize {
            let mut f: Vec<f32> = (0..36)
                .map(|j| ((i * 31 + j * 17) % 29) as f32 / 29.0)
                .collect();
            f[28] = if (i * 7919) % 5 < 2 { 1.0 } else { 0.0 };
            TapeRecordBuilder::new(RecordKind::Decision, 1_764_806_400_000 + i as i64)
                .features(&f)
                .cont_targets(&[1.0 - f[28]])
                .encode_into(&mut buf)
                .unwrap();
            w.write_raw_record(&buf).unwrap();
        }
        w.finish().unwrap();
    }
    std::fs::write(in_dir.join("20251204.wt02"), raw).unwrap();
    let guard = |cfg: watt_rl_sdk::LeakageConfig| {
        Wt02BuildOptions::new().with_leakage_guard(
            36,
            vec![(
                "immediate_success".into(),
                watt_rl_sdk::TargetRef::ContTarget(0),
            )],
            cfg,
        )
    };
    let err = Wt02DatasetBuilder::new("area21-os")
        .build_with_options(
            &in_dir,
            base.join("out"),
            base.join("lb"),
            guard(watt_rl_sdk::LeakageConfig::default()),
        )
        .unwrap_err();
    assert!(
        err.contains("immediate_success") && err.contains("feature: 28"),
        "{err}"
    );
    // An audited allow lets the build through.
    Wt02DatasetBuilder::new("area21-os")
        .build_with_options(
            &in_dir,
            base.join("out"),
            base.join("lb"),
            guard(watt_rl_sdk::LeakageConfig::default().allowing("immediate_success")),
        )
        .unwrap();
    let _ = std::fs::remove_dir_all(&base);
}

// ---------------------------------------------------------------------------------------------
// R2 is the source of truth (v0.9.12)
// ---------------------------------------------------------------------------------------------

type Objects = Arc<Mutex<std::collections::BTreeMap<String, Vec<u8>>>>;

/// In-memory R2: path-style `PUT/GET/HEAD /<bucket>/<key>?<presign>`.
fn r2_mock(objects: Objects) -> Mock {
    Mock::start(Arc::new(move |method, path, body, _base| {
        let key = path
            .split('?')
            .next()
            .unwrap_or("")
            .trim_start_matches("/bucket/")
            .to_string();
        let mut map = objects.lock().unwrap();
        match method {
            "PUT" => {
                map.insert(key, body.to_vec());
                (200, vec![], vec![])
            }
            "GET" => map.get(&key).map_or_else(
                || (404, vec![], b"NoSuchKey".to_vec()),
                |b| (200, vec![], b.clone()),
            ),
            "HEAD" => map.get(&key).map_or_else(
                || (404, vec![], vec![]),
                // The mock derives Content-Length from the body; ureq does not read a HEAD body.
                |b| (200, vec![], b.clone()),
            ),
            _ => (405, vec![], vec![]),
        }
    }))
}

#[test]
fn lockbox_is_sealed_once_and_fetched_by_version_id_reproducibly() {
    use watt_client::{ContentStore, R2Config};
    use watt_rl_sdk::wire::ArtifactKind;
    let objects: Objects = Arc::default();
    let mock = r2_mock(Arc::clone(&objects));
    let dir = tmp("lockbox_seal");
    let store = ContentStore::new(R2Config {
        endpoint: mock.base.clone(),
        bucket: "bucket".into(),
        access_key_id: "AK".into(),
        secret_access_key: "SK".into(),
    })
    .with_cache(watt_client::DatasetCache::new(dir.join("cache"), 64 << 20));
    let a = dir.join("2026-12-01.wt02");
    let b = dir.join("2026-12-02.wt02");
    std::fs::write(&a, b"shard-one").unwrap();
    std::fs::write(&b, b"shard-two").unwrap();

    let (m, mref) = store
        .seal_lockbox(
            "asg-glass",
            "measure_alert",
            &[b.clone(), a.clone()],
            "lockbox_days=14",
            false,
        )
        .unwrap();
    assert!(m.version_id.starts_with("asg-glass/measure_alert@"));
    assert_eq!(mref.kind, ArtifactKind::Lockbox);
    assert_eq!(
        mref.key,
        format!("lockboxes/{}/manifest.json", m.version_id)
    );
    assert_eq!(m.shards[0].name, "2026-12-01.wt02", "shards sorted by name");
    assert!(m.shards[0].artifact.key.starts_with("blobs/sha256/"));
    // Sealing the same content again is a no-op returning the sealed manifest.
    let (again, _) = store
        .seal_lockbox(
            "asg-glass",
            "measure_alert",
            &[a.clone(), b.clone()],
            "lockbox_days=14",
            true,
        )
        .unwrap();
    assert_eq!(again.shards, m.shards);
    assert!(
        !a.exists() && !b.exists(),
        "R2 holds the only full copy after sealing"
    );

    // Any eval can pull it back by version id; bytes verified, version re-derived.
    let (fm, shards) = store.fetch_lockbox(&m.version_id).unwrap();
    assert_eq!(fm.version_id, m.version_id);
    assert_eq!(shards[1].0, "2026-12-02.wt02");
    assert_eq!(std::fs::read(&shards[1].1).unwrap(), b"shard-two");
    assert!(
        shards[1].1.starts_with(dir.join("cache")),
        "served from the sha256 cache, no extra copy"
    );

    // A tampered blob fails verification (fresh cache, so it is fetched from R2).
    objects
        .lock()
        .unwrap()
        .insert(m.shards[0].artifact.key.clone(), b"tampered!".to_vec());
    let cold = store
        .clone()
        .with_cache(watt_client::DatasetCache::new(dir.join("cold"), 64 << 20));
    assert!(cold.fetch_lockbox(&m.version_id).is_err());
    assert!(cold
        .fetch_lockbox("asg-glass/measure_alert@00000000")
        .is_err());

    // Content-addressed artifacts: same bytes, same key, uploaded once.
    let r1 = store
        .put_bytes(b"model-bytes", ArtifactKind::Model)
        .unwrap();
    let r2 = store
        .put_bytes(b"model-bytes", ArtifactKind::Model)
        .unwrap();
    assert_eq!(r1, r2);
    r1.validate().unwrap();
    assert_eq!(store.get_bytes(&r1).unwrap(), b"model-bytes");
}

#[test]
fn control_client_posts_events_spools_offline_and_flushes_the_ledger() {
    use watt_client::{PostOutcome, WattControlClient};
    use watt_rl_sdk::wire::{RunEvent, RunPhase};
    let up = Arc::new(AtomicBool::new(false));
    let bodies: Arc<Mutex<Vec<(String, String)>>> = Arc::default();
    let (up_bg, bodies_bg) = (Arc::clone(&up), Arc::clone(&bodies));
    let mock = Mock::start(Arc::new(move |_m, path, body, _b| {
        if !up_bg.load(Ordering::SeqCst) {
            return json(503, r#"{"ok":false}"#);
        }
        let text = String::from_utf8_lossy(body).to_string();
        if text.contains("\"run_id\":\"newer\"") {
            return json(400, r#"{"ok":false,"error":"run.detail: unknown field"}"#);
        }
        if text.contains("\"run_id\":\"bad\"") {
            return json(400, r#"{"ok":false,"error":"run.run_id: nope"}"#);
        }
        bodies_bg.lock().unwrap().push((path.to_string(), text));
        json(202, r#"{"ok":true}"#)
    }));
    let dir = tmp("control_client");
    let client = WattControlClient::new(&WattConfig::new(&mock.base, "tok"))
        .with_spool_dir(dir.join("spool"));
    let run = RunEvent::new(
        "asg-glass",
        "Squeegee",
        "job-1",
        RunPhase::Started,
        "train",
        1,
    );

    // Watt down: spooled, nothing lost.
    assert!(matches!(
        client.post_run(&run).unwrap(),
        PostOutcome::Spooled(_)
    ));
    assert_eq!(client.flush_spool().unwrap(), 0, "still down: kept");
    // Watt back: flushing delivers in order and empties the spool.
    up.store(true, Ordering::SeqCst);
    assert_eq!(client.flush_spool().unwrap(), 1);
    assert_eq!(client.flush_spool().unwrap(), 0);
    assert_eq!(bodies.lock().unwrap()[0].0, "/v1/rl/runs");
    // A rejected event is an error, not spooled.
    let bad = RunEvent::new(
        "asg-glass",
        "Squeegee",
        "bad",
        RunPhase::Started,
        "train",
        1,
    );
    assert!(client.post_run(&bad).unwrap_err().contains("HTTP 400"));
    // Watt behind the client (unknown field) is version skew: spooled, not dropped.
    let newer = RunEvent::new(
        "asg-glass",
        "Squeegee",
        "newer",
        RunPhase::Started,
        "train",
        1,
    );
    assert!(matches!(
        client.post_run(&newer).unwrap(),
        PostOutcome::Spooled(_)
    ));
    assert_eq!(
        client.flush_spool().unwrap(),
        0,
        "kept until Watt accepts it"
    );

    // The local lineage JSONL is an offline spool flushed to Watt, idempotently.
    let lineage = dir.join("lineage");
    for score in [0.8, 0.85] {
        let rec = ExperimentRecord::new(
            "asg-glass",
            "Squeegee",
            "measure_alert",
            "r",
            ExperimentVerdict::Held,
            "mingru",
            score,
            0.5,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "auc",
        );
        append_fleet_experiment_to(&lineage, &rec).unwrap();
    }
    assert_eq!(client.flush_ledger(&lineage, "asg-glass").unwrap(), 2);
    assert_eq!(
        client.flush_ledger(&lineage, "asg-glass").unwrap(),
        0,
        "acked rows pruned"
    );
    let local = std::fs::read_to_string(lineage.join("asg-glass.jsonl")).unwrap();
    assert!(
        local.trim().is_empty(),
        "the local JSONL holds only unsent rows: {local}"
    );
    assert!(watt_rl_sdk::ledger_pruned_marker(&lineage, "asg-glass").exists());
    let (path, body) = bodies.lock().unwrap().last().cloned().unwrap();
    assert_eq!(path, "/v1/rl/ledger");
    let rows = watt_rl_sdk::wire::parse_ledger_rows(&body).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|r| r.row_id.is_some()));
}
