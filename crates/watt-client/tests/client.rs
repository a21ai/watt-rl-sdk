//! watt-client integration tests against a local HTTP mock: the sealed lockbox in R2 and the
//! control-plane client's offline spool.

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use watt_client::WattConfig;

type Route = dyn Fn(&str, &str, &[u8], &str) -> (u16, Vec<(String, String)>, Vec<u8>) + Send + Sync;

/// Minimal HTTP/1.1 mock: `route(method, path, body, base_url) -> (status, headers, body)`.
/// The method is prefixed with the request's bearer token, if any: `"op:POST"`.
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
    let token = hdr.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.eq_ignore_ascii_case("authorization")
            .then(|| v.trim().strip_prefix("Bearer "))?
    });
    let method = token.map_or_else(|| method.to_string(), |t| format!("{t}:{method}"));
    // `x-amz-*` request headers ride on the method (`PUT x-amz-k=v`) so routes can check them.
    let amz: String = hdr
        .lines()
        .filter_map(|l| l.split_once(':'))
        .filter(|(k, _)| k.to_ascii_lowercase().starts_with("x-amz-"))
        .map(|(k, v)| format!(" {}={}", k.to_ascii_lowercase(), v.trim()))
        .collect();
    let method = format!("{method}{amz}");
    let (status, headers, body) = route(&method, path, &raw[hdr_end..], base);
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
fn control_client_posts_events_spools_offline_and_flushes() {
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
}

// ---------------------------------------------------------------------------------------------
// `watt-rl` CLI: every subcommand against offline fixtures (local tape + spec, local mocks)
// ---------------------------------------------------------------------------------------------

mod cli {
    use super::*;
    use std::process::Command;
    use watt_rl_sdk::schema::json::{parse, Value};
    use watt_rl_sdk::schema::spec::{
        ActDef, EventSchema, FieldSpec, FieldType, OutcomeDef, ParamPrior, ProjectSpec, Scope,
        SimulatorDef,
    };
    use watt_rl_sdk::tape::{RecordKind, TapeRecordBuilder, Wt02ShardWriter};

    const DAY: i64 = 86_400_000;

    fn spec() -> ProjectSpec {
        let field = |name: &str, ty, slot, width, variants: &[&str]| FieldSpec {
            name: name.into(),
            ty,
            slot,
            width,
            variants: variants.iter().map(|v| (*v).to_string()).collect(),
            target_only: None,
        };
        ProjectSpec {
            schema: 1,
            project: "toy".into(),
            model: "Gen".into(),
            events: EventSchema {
                kinds: vec!["Inbound".into(), "Outbound".into(), "JobBooked".into()],
                fields: vec![
                    field("amount", FieldType::Number, 0, 1, &[]),
                    field("channel", FieldType::Category, 1, 2, &["Sms", "Call"]),
                ],
                obs_dim: 3,
                emb_dim: 0,
                emb_model: None,
                schema_hash: "00000000000000aa".into(),
            },
            outcomes: vec![OutcomeDef {
                name: "alert".into(),
                query: "occurs(JobBooked).within(7d).at(Inbound)".into(),
                quantiles: Vec::new(),
                live: None,
                scope: None,
            }],
            acts: vec![ActDef {
                name: "reply".into(),
                kind: "Outbound".into(),
                field: "channel".into(),
                choices: vec!["Sms".into(), "Call".into()],
                factors: Vec::new(),
                reward: "occurs(JobBooked).within(1d)".into(),
                scope: Scope::Entity,
                propensity: None,
            }],
            ranks: Vec::new(),
            simulator: Some(SimulatorDef {
                name: "toy-sim".into(),
                reward_terms: vec!["booked".into()],
                curriculum: vec![ParamPrior {
                    name: "difficulty".into(),
                    center: 2.0,
                    lo: 1.0,
                    hi: 3.0,
                }],
            }),
            // Generous: the test binary is a debug build.
            latency_us: Some(1_000_000),
            rows: None,
            explore_eps: None,
        }
    }

    /// `spec.json` + a one-shard tape: 4 entities, an event every 6h for 20 days, cycling
    /// Inbound, Outbound, Inbound, JobBooked.
    fn fixture(tag: &str) -> PathBuf {
        fixture_amounts(tag, |i| (i % 7) as f32)
    }

    /// [`fixture`] with record `i`'s `amount` from `amount(i)`.
    fn fixture_amounts(tag: &str, amount: impl Fn(i64) -> f32) -> PathBuf {
        let dir = tmp(&format!("cli_{tag}"));
        std::fs::write(dir.join("spec.json"), spec().to_json()).unwrap();
        let tape = dir.join("tape");
        std::fs::create_dir_all(&tape).unwrap();
        let f = std::fs::File::create(tape.join("2026-12-01.wt02")).unwrap();
        let mut w = Wt02ShardWriter::with_header(f, true).unwrap();
        let mut rec = Vec::new();
        for i in 0..(20 * 4 * 4) {
            let entity = (i % 4) as u64 + 1;
            let ts = 1_764_547_200_000 + (i / 4) * (DAY / 4) + (i % 4);
            let kind = [0u16, 1, 0, 2][((i / 4) % 4) as usize];
            let amount = amount(i);
            let sms = (i / 4) % 2 == 0;
            let features = [
                watt_rl_sdk::event::symlog(f64::from(amount)),
                f32::from(u8::from(sms)),
                f32::from(u8::from(!sms)),
            ];
            TapeRecordBuilder::new(RecordKind::Event, ts)
                .stream(kind)
                .tenant(watt_rl_sdk::mind::tenant_id(entity))
                .features(&features)
                .encode_into(&mut rec)
                .unwrap();
            w.write_raw_record(&rec).unwrap();
        }
        w.finish().unwrap();
        dir
    }

    fn champion() -> Vec<u8> {
        use watt_rl_sdk::{DecisionHead, MultiHeadPolicy};
        let hidden = 8;
        let w = |n: usize, s: f32, k: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 37 + k * 11) % 17) as f32 / 17.0 - 0.5) * s)
                .collect()
        };
        let heads = vec![
            DecisionHead::new("alert", 2, hidden, w(2 * hidden, 0.8, 1), vec![0.0, 0.1]).unwrap(),
            DecisionHead::new("reply", 2, hidden, w(2 * hidden, 0.5, 2), vec![0.0, 0.0]).unwrap(),
        ];
        MultiHeadPolicy::new(
            3,
            hidden,
            2,
            w(hidden * 3, 0.6, 3),
            vec![0.0; hidden],
            vec![
                w(3 * hidden * hidden, 0.2, 5),
                w(3 * hidden * hidden, 0.2, 6),
            ],
            vec![vec![0.0; 3 * hidden], vec![0.0; 3 * hidden]],
            heads,
            Vec::new(),
            0.0,
        )
        .unwrap()
        .to_safetensors_bytes(0)
    }

    /// Run the built `watt-rl` with only the given `WATT_*` env: `(success, stdout, stderr)`.
    fn cli(args: &[&str], env: &[(&str, &str)]) -> (bool, String, String) {
        let mut c = Command::new(env!("CARGO_BIN_EXE_watt-rl"));
        // One HOME per process, never wiped: `tmp` removes its dir, which races parallel tests.
        let home =
            std::env::temp_dir().join(format!("watt_client_cli_home_{}", std::process::id()));
        std::fs::create_dir_all(&home).unwrap();
        c.args(args).env("HOME", home);
        for (k, _) in std::env::vars() {
            if k.starts_with("WATT_") {
                c.env_remove(k);
            }
        }
        for (k, v) in env {
            c.env(k, v);
        }
        let o = c.output().unwrap();
        (
            o.status.success(),
            String::from_utf8_lossy(&o.stdout).to_string(),
            String::from_utf8_lossy(&o.stderr).to_string(),
        )
    }

    fn get<'a>(v: &'a Value, k: &str) -> &'a Value {
        match v {
            Value::Obj(f) => &f.iter().find(|(x, _)| x == k).unwrap().1,
            _ => panic!("not an object: {v:?}"),
        }
    }

    fn arr(v: &Value) -> &[Value] {
        match v {
            Value::Arr(a) => a,
            _ => panic!("not an array: {v:?}"),
        }
    }

    fn n(v: &Value) -> f64 {
        match v {
            Value::Num(s) => s.parse().unwrap(),
            _ => panic!("not a number: {v:?}"),
        }
    }

    fn paths(d: &std::path::Path) -> (String, String) {
        (
            d.join("tape").display().to_string(),
            d.join("spec.json").display().to_string(),
        )
    }

    #[test]
    fn relabel_counts_labels_per_head_from_the_tape() {
        let d = fixture("relabel");
        let (tape, spec) = paths(&d);
        let (ok, out, err) = cli(
            &["relabel", "--tape", &tape, "--spec", &spec, "--json"],
            &[],
        );
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        assert_eq!(n(get(&v, "events")), 320.0);
        let heads = arr(get(&v, "heads"));
        assert_eq!(heads.len(), 2);
        let alert = &heads[0];
        assert_eq!(get(alert, "type"), &Value::Str("bool".into()));
        let labelled = n(get(alert, "labelled"));
        assert_eq!(
            labelled, 160.0,
            "every Inbound row (a booking always follows)"
        );
        assert!(n(get(alert, "positives")) > 0.0);
        let reply = &heads[1];
        assert_eq!(get(reply, "type"), &Value::Str("act".into()));
        let choices = get(reply, "choices");
        assert_eq!(
            n(get(choices, "Sms")) + n(get(choices, "Call")),
            n(get(reply, "labelled"))
        );
        assert_eq!(n(get(reply, "labelled")), 80.0);
        // Text form: a per-head table.
        let (ok, text, _) = cli(&["relabel", "--tape", &tape, "--spec", &spec], &[]);
        assert!(ok);
        assert!(text.contains("heads:") && text.contains("head") && text.contains("alert"));
    }

    #[test]
    fn export_samples_records_with_decoded_fields() {
        let d = fixture("export");
        let (tape, spec) = paths(&d);
        let (ok, out, err) = cli(
            &[
                "export", "--tape", &tape, "--spec", &spec, "--sample", "5", "--json",
            ],
            &[],
        );
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        let names: Vec<&str> = arr(get(&v, "feature_names")).iter().map(s).collect();
        assert_eq!(names, ["amount(symlog)", "channel=Sms", "channel=Call"]);
        let rows = arr(get(&v, "records"));
        assert_eq!(rows.len(), 5);
        assert!(
            s(get(&rows[0], "ts")).starts_with("2025-12-01T00:00:00"),
            "{out}"
        );
        for r in rows {
            let f = get(r, "fields");
            assert!(matches!(get(f, "channel"), Value::Str(c) if c == "Sms" || c == "Call"));
            let amount = n(get(f, "amount"));
            assert!((amount - amount.round()).abs() < 1e-3 && (0.0..7.0).contains(&amount));
            assert_eq!(arr(get(r, "features")).len(), 3);
        }
        assert!(
            n(get(&rows[4], "ts_ms")) > n(get(&rows[0], "ts_ms")),
            "spread over the tape"
        );
    }

    #[test]
    fn bench_reports_p50_p99_against_the_latency_budget() {
        let d = fixture("bench");
        let (tape, spec) = paths(&d);
        let champ = d.join("champion.wrl6");
        std::fs::write(&champ, champion()).unwrap();
        for extra in [vec!["--tape", tape.as_str()], vec![]] {
            let c = champ.display().to_string();
            let mut args = vec![
                "bench",
                "--spec",
                &spec,
                "--champion",
                &c,
                "--events",
                "500",
                "--json",
            ];
            args.extend(extra);
            let (ok, out, err) = cli(&args, &[]);
            assert!(ok, "{err}");
            let v = parse(&out).unwrap();
            assert_eq!(n(get(&v, "events")), 500.0);
            let (p50, p99) = (n(get(&v, "p50_us")), n(get(&v, "p99_us")));
            assert!(p50 > 0.0 && p50 <= p99);
            assert_eq!(n(get(&v, "budget_us")), 1_000_000.0);
            assert_eq!(get(&v, "within_budget"), &Value::Bool(true));
        }
        // A champion directory resolves to its checkpoint file.
        let dir = d.display().to_string();
        let (ok, _, err) = cli(
            &[
                "bench",
                "--spec",
                &spec,
                "--champion",
                &dir,
                "--events",
                "10",
            ],
            &[],
        );
        assert!(ok, "{err}");
    }

    #[test]
    fn predict_prints_champion_outputs_next_to_labels() {
        let d = fixture("predict");
        let champ = d.join("champion.wrl6");
        std::fs::write(&champ, watt_rl_sdk::mind::synthetic_champion(&spec(), &[])).unwrap();
        let (tape, spec) = paths(&d);
        let c = champ.display().to_string();
        let base = [
            "predict",
            "--tape",
            &tape,
            "--spec",
            &spec,
            "--champion",
            &c,
            "--json",
        ];
        let run = |extra: &[&str]| {
            let mut a = base.to_vec();
            a.extend(extra);
            let (ok, out, err) = cli(&a, &[]);
            assert!(ok, "{err}");
            parse(&out).unwrap()
        };
        let v = run(&["--limit", "6"]);
        assert_eq!(n(get(&v, "events")), 320.0, "the whole tape is replayed");
        let rows = arr(get(&v, "rows"));
        assert_eq!(rows.len(), 6);
        for r in rows {
            let p = n(get(r, "alert"));
            assert!((0.0..=1.0).contains(&p), "bool head: P(true)");
            let reply = get(r, "reply");
            assert!(matches!(get(reply, "choice"), Value::Str(c) if c == "Sms" || c == "Call"));
            let probs = get(reply, "probs");
            assert!((n(get(probs, "Sms")) + n(get(probs, "Call")) - 1.0).abs() < 1e-3);
        }
        // Inbound rows carry the alert label; Outbound rows the reply label.
        let kinds: Vec<&str> = rows.iter().map(|r| s(get(r, "kind"))).collect();
        let inbound = kinds.iter().position(|k| *k == "Inbound").unwrap();
        assert!(matches!(get(&rows[inbound], "alert.label"), Value::Num(_)));
        let outbound = kinds.iter().position(|k| *k == "Outbound").unwrap();
        assert!(matches!(
            get(get(&rows[outbound], "reply.label"), "choice"),
            Value::Str(_)
        ));
        // --entity keeps one entity; --limit 0 shows every row.
        let v = run(&["--entity", "2", "--limit", "0"]);
        let rows = arr(get(&v, "rows"));
        assert_eq!(rows.len(), 80);
        let t2 = f64::from(watt_rl_sdk::mind::tenant_id(2));
        assert!(rows.iter().all(|r| n(get(r, "entity")) == t2));
        // --summary: the shared scorers per head, on the labelled rows.
        let v = run(&["--summary"]);
        let heads = arr(get(&v, "heads"));
        assert_eq!(heads.len(), 2);
        assert_eq!(s(get(&heads[0], "metric")), "auc");
        assert_eq!(n(get(&heads[0], "labelled")), 160.0);
        assert!((0.0..=1.0).contains(&n(get(&heads[0], "value"))));
        assert_eq!(s(get(&heads[1], "metric")), "act_value");
        assert_eq!(n(get(&heads[1], "labelled")), 80.0);
        assert!(n(get(&heads[1], "value")).is_finite());
        // A champion directory with its spec.json needs no --spec; text output is a table.
        let dir = d.join("champ");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(&champ, dir.join("champion.wrl6")).unwrap();
        std::fs::copy(&spec, dir.join("spec.json")).unwrap();
        let dir = dir.display().to_string();
        let (ok, text, err) = cli(
            &[
                "predict",
                "--tape",
                &tape,
                "--champion",
                &dir,
                "--limit",
                "3",
            ],
            &[],
        );
        assert!(ok, "{err}");
        assert!(
            text.contains("alert.label") && text.contains("shown: 3"),
            "{text}"
        );
    }

    /// A spec with a bool, a number, a quantile number and an act head over a tape whose
    /// records carry text embeddings, and more entities than a `Mind` sized at one state per
    /// entity holds per shard.
    fn parity_fixture() -> (PathBuf, ProjectSpec) {
        let field = |name: &str, ty, slot, width, variants: &[&str]| FieldSpec {
            name: name.into(),
            ty,
            slot,
            width,
            variants: variants.iter().map(|v| (*v).to_string()).collect(),
            target_only: None,
        };
        let outcome = |name: &str, query: &str, quantiles: Vec<f64>| OutcomeDef {
            name: name.into(),
            query: query.into(),
            quantiles,
            live: None,
            scope: None,
        };
        let spec = ProjectSpec {
            schema: 1,
            project: "toy".into(),
            model: "Gen".into(),
            events: EventSchema {
                kinds: vec!["Start".into(), "Tick".into(), "Decide".into(), "End".into()],
                fields: vec![
                    field("amount", FieldType::Number, 0, 1, &[]),
                    field("channel", FieldType::Category, 1, 2, &["Sms", "Call"]),
                    field("note", FieldType::Text, 0, 4, &[]),
                ],
                obs_dim: 3,
                emb_dim: 4,
                emb_model: None,
                schema_hash: "00000000000000bb".into(),
            },
            outcomes: vec![
                outcome("ends", "occurs(End).within(1d).at(Start)", Vec::new()),
                outcome(
                    "total",
                    "value(amount).sum().within(1d).at(Start)",
                    Vec::new(),
                ),
                outcome(
                    "total_q",
                    "value(amount).sum().within(1d).at(Start)",
                    vec![0.1, 0.5, 0.9],
                ),
            ],
            acts: vec![ActDef {
                name: "reply".into(),
                kind: "Decide".into(),
                field: "channel".into(),
                choices: vec!["Sms".into(), "Call".into()],
                factors: Vec::new(),
                reward: "value(amount).sum().within(1d)".into(),
                scope: Scope::Entity,
                propensity: None,
            }],
            ranks: Vec::new(),
            simulator: None,
            latency_us: None,
            rows: None,
            explore_eps: None,
        };
        let dir = tmp("cli_predict_parity");
        std::fs::write(dir.join("spec.json"), spec.to_json()).unwrap();
        let tape = dir.join("tape");
        std::fs::create_dir_all(&tape).unwrap();
        let f = std::fs::File::create(tape.join("2026-12-01.wt02")).unwrap();
        let mut w = Wt02ShardWriter::with_header(f, true).unwrap();
        let mut rec = Vec::new();
        // 40 entities, 6 cycles each: Start, Tick, Decide, then End on some cycles only.
        for c in 0..6i64 {
            for e in 0..40u64 {
                let h = (e * 7 + c as u64 * 13) % 11;
                for (j, kind) in [0u16, 1, 2, 3].into_iter().enumerate() {
                    if kind == 3 && h.is_multiple_of(3) {
                        continue;
                    }
                    let ts = 1_764_547_200_000 + c * 2 * DAY + j as i64 * 3_600_000 + e as i64;
                    let amount = ((h + j as u64) % 5) as f32;
                    let sms = (h + j as u64).is_multiple_of(2);
                    let features = [
                        watt_rl_sdk::event::symlog(f64::from(amount)),
                        f32::from(u8::from(sms)),
                        f32::from(u8::from(!sms)),
                    ];
                    let q: Vec<i8> = (0..4)
                        .map(|i| ((h as i64 * 29 + i * 17 + j as i64 * 5) % 255 - 127) as i8)
                        .collect();
                    TapeRecordBuilder::new(RecordKind::Event, ts)
                        .stream(kind)
                        .tenant(watt_rl_sdk::mind::tenant_id(e + 1))
                        .features(&features)
                        .emb_i8(0.02, &q)
                        .encode_into(&mut rec)
                        .unwrap();
                    w.write_raw_record(&rec).unwrap();
                }
            }
        }
        w.finish().unwrap();
        (dir, spec)
    }

    /// `predict --summary` is the SDK eval scorer (`champion_rescore` + `champion_scores`, what
    /// eval-in-job writes as the champion's metric) on the same tape and model, for every head;
    /// and `predict`'s per-row Mind replay reads the same values at the same events.
    #[test]
    fn predict_summary_matches_the_sdk_eval_scorer_on_every_head() {
        use watt_rl_sdk::rescore::HeadPreds;
        use watt_rl_sdk::schema::score::{SlotEvent, TapeEvent};
        use watt_rl_sdk::tape::{TapeRecordRef, Wt02ShardReader};
        let (d, spec) = parity_fixture();
        let bytes = watt_rl_sdk::mind::synthetic_champion(
            &spec,
            &[
                ("quantiles.2".into(), "0.1,0.5,0.9".into()),
                ("event_tokens".into(), "1".into()),
            ],
        );
        let champ = d.join("champion.safetensors");
        std::fs::write(&champ, &bytes).unwrap();
        // The eval side: the tape as eval reads it (features and text), scored by the SDK.
        let raw = std::fs::read(d.join("tape/2026-12-01.wt02")).unwrap();
        let mut reader = Wt02ShardReader::new(&raw).unwrap();
        struct Rec {
            tenant: u32,
            kind: u16,
            ts: i64,
            features: Vec<f32>,
            scale: f32,
            emb: Vec<i8>,
        }
        let mut recs = Vec::new();
        while let Some(r) = reader.next_raw() {
            let r = TapeRecordRef::decode(r.unwrap()).unwrap();
            let mut features = vec![0.0; 3];
            r.copy_features_into(&mut features);
            let (scale, q) = r.emb_i8_raw().unwrap();
            recs.push(Rec {
                tenant: r.tenant_id,
                kind: r.stream_id,
                ts: r.ts_ms,
                features,
                scale,
                emb: q.iter().map(|&b| i8::from_ne_bytes([b])).collect(),
            });
        }
        let tev: Vec<TapeEvent<'_>> = recs
            .iter()
            .map(|r| TapeEvent {
                tenant: r.tenant,
                group: None,
                global: false,
                event: SlotEvent {
                    schema: &spec.events,
                    kind: r.kind,
                    ts_ms: r.ts,
                    features: &r.features,
                },
            })
            .collect();
        let text: Vec<Option<(f32, &[i8])>> = recs
            .iter()
            .map(|r| Some((r.scale, r.emb.as_slice())))
            .collect();
        let compiled = spec.compile().unwrap();
        let end = recs.iter().map(|r| r.ts).max().unwrap();
        let labels = compiled.tape_labels(&tev, end);
        let rescore = watt_rl_sdk::champion_rescore(&spec, &bytes, &spec, &tev, &text).unwrap();
        assert_eq!(rescore.unread, 0);
        assert!(matches!(
            rescore.heads[2],
            Some(HeadPreds::Quantiles { .. })
        ));
        let want = watt_rl_sdk::champion_scores(&compiled, &rescore, &tev, &labels, None);
        // The CLI side.
        let (tape, spec_path) = paths(&d);
        let c = champ.display().to_string();
        let run = |extra: &[&str]| {
            let mut a = vec![
                "predict",
                "--tape",
                &tape,
                "--spec",
                &spec_path,
                "--champion",
                &c,
                "--json",
            ];
            a.extend(extra);
            let (ok, out, err) = cli(&a, &[]);
            assert!(ok, "{err}");
            parse(&out).unwrap()
        };
        let v = run(&["--summary"]);
        let heads = arr(get(&v, "heads"));
        let metrics: Vec<&str> = heads.iter().map(|h| s(get(h, "metric"))).collect();
        assert_eq!(metrics, ["auc", "neg_mae", "neg_pinball", "act_value"]);
        for (h, w) in heads.iter().zip(&want) {
            let (got, w) = (n(get(h, "value")), w.expect("every head is scored"));
            assert!(
                (got - w).abs() <= 1e-9,
                "{}: {got} vs eval {w}",
                s(get(h, "head"))
            );
        }
        // Per row: the Mind replay reads what eval's rescore read, at the same events.
        let v = run(&["--limit", "0"]);
        let rows = arr(get(&v, "rows"));
        assert_eq!(rows.len(), tev.len());
        let close = |a: f64, b: f32| (a - f64::from(b)).abs() <= 1e-5 * (1.0 + a.abs());
        for (i, r) in rows.iter().enumerate() {
            for (k, name) in ["ends", "total"].iter().enumerate() {
                let Some(HeadPreds::Value(p)) = &rescore.heads[k] else {
                    panic!("{name}: a value head")
                };
                assert!(close(n(get(r, name)), p[i]), "row {i} {name}");
            }
            let Some(HeadPreds::Quantiles { values, .. }) = &rescore.heads[2] else {
                panic!("total_q: a quantile head")
            };
            for (j, q) in arr(get(get(r, "total_q"), "quantiles")).iter().enumerate() {
                assert!(close(n(q), values[i * 3 + j]), "row {i} total_q[{j}]");
            }
            let choice = rescore.heads[3].as_ref().unwrap().choices(i).unwrap()[0];
            let name = s(get(get(r, "reply"), "choice"));
            assert_eq!(name, ["Sms", "Call"][usize::from(choice)], "row {i} reply");
        }
    }

    #[test]
    fn export_all_streams_jsonl_and_csv() {
        let d = fixture("export_all");
        let (tape, spec) = paths(&d);
        let run = |extra: &[&str]| {
            let mut a = vec!["export", "--tape", &tape, "--spec", &spec];
            a.extend(extra);
            let (ok, out, err) = cli(&a, &[]);
            assert!(ok, "{err}");
            out
        };
        let jsonl = run(&["--all", "--format", "jsonl"]);
        let lines: Vec<&str> = jsonl.lines().collect();
        assert_eq!(lines.len(), 321, "a feature_names line, then every record");
        let head = parse(lines[0]).unwrap();
        let names: Vec<&str> = arr(get(&head, "feature_names")).iter().map(s).collect();
        assert_eq!(names, ["amount(symlog)", "channel=Sms", "channel=Call"]);
        let r = parse(lines[1]).unwrap();
        assert!(s(get(&r, "ts")).starts_with("2025-12-01T00:00:00"));
        assert!(matches!(get(get(&r, "fields"), "channel"), Value::Str(_)));
        let csv = run(&["--all", "--format", "csv"]);
        let mut rows = csv.lines();
        assert_eq!(
            rows.next().unwrap(),
            "entity,ts_ms,ts,kind,global,group,amount,channel,amount(symlog),channel=Sms,channel=Call"
        );
        let first: Vec<&str> = rows.next().unwrap().split(',').collect();
        assert_eq!(first.len(), 11);
        assert_eq!(first[3], "Inbound");
        assert!(first[7] == "Sms" || first[7] == "Call");
        assert_eq!(rows.count(), 319);
        // json --all: export's object with every record; --out writes a file and a summary.
        let v = parse(&run(&["--all", "--json"])).unwrap();
        assert_eq!(arr(get(&v, "records")).len(), 320);
        let f = d.join("all.csv").display().to_string();
        let v = parse(&run(&["--all", "--format", "csv", "--out", &f, "--json"])).unwrap();
        assert_eq!(n(get(&v, "records")), 320.0);
        assert_eq!(std::fs::read_to_string(&f).unwrap(), csv);
        // --format without --all keeps --sample's spacing.
        assert_eq!(
            run(&["--sample", "5", "--format", "csv"]).lines().count(),
            6
        );
        let (ok, _, err) = cli(
            &[
                "export", "--tape", &tape, "--spec", &spec, "--all", "--format", "xml",
            ],
            &[],
        );
        assert!(!ok && err.contains("json, jsonl or csv"), "{err}");
    }

    /// How the presigned-uploads mock misbehaves.
    #[derive(Clone, Copy, PartialEq)]
    enum Fault {
        None,
        /// Read-back of the blob returns other bytes.
        TamperBlob,
        /// The uploads route returns a path escaping its prefix.
        EscapePath,
        /// The blob is already in R2: its slot says `exists: true` with no URL.
        BlobExists,
        /// The slots carry signed `headers` the PUT must send verbatim.
        Headers,
    }

    /// Mission Control with presigned uploads and reads over an in-memory bucket: `(mock,
    /// objects, log)`, the log listing each uploads request body, `PUT <key>` (plus any
    /// ` x-amz-k=v` header sent) and `presign-get <body>` in order. Replies in MC's shape.
    fn presigned_mc(fault: Fault) -> (Mock, Objects, Arc<Mutex<Vec<String>>>) {
        let objects: Objects = Arc::default();
        let log: Arc<Mutex<Vec<String>>> = Arc::default();
        let (objs, lg) = (Arc::clone(&objects), Arc::clone(&log));
        let mock = Mock::start(Arc::new(move |method, path, body, base| {
            let mut map = objs.lock().unwrap();
            match (method, path) {
                ("tok:POST", "/v1/cartridges/toy_sim/uploads") => {
                    let text = String::from_utf8_lossy(body).to_string();
                    lg.lock().unwrap().push(text.clone());
                    let v = parse(&text).unwrap();
                    let slots: Vec<String> = arr(get(&v, "files"))
                        .iter()
                        .map(|f| {
                            let key = s(get(f, "path"));
                            let path = if fault == Fault::EscapePath && key.ends_with(".json") {
                                "cartridges/toy_sim/../../etc/manifest.json".to_string()
                            } else {
                                key.to_string()
                            };
                            if fault == Fault::BlobExists && key.starts_with("blobs/") {
                                return format!("{{\"path\":\"{path}\",\"exists\":true}}");
                            }
                            let headers = if fault == Fault::Headers {
                                ",\"headers\":{\"x-amz-checksum-sha256\":\"c2hh\"}"
                            } else {
                                ""
                            };
                            format!(
                                "{{\"path\":\"{path}\",\"exists\":false,\"url\":\"{base}/put/{key}\"{headers}}}"
                            )
                        })
                        .collect();
                    json(
                        200,
                        &format!(
                            "{{\"ok\":true,\"uploads\":[{}],\"expires_in_secs\":600}}",
                            slots.join(",")
                        ),
                    )
                }
                ("tok:POST", "/v1/datasets/presign-get") => {
                    let text = String::from_utf8_lossy(body).to_string();
                    lg.lock().unwrap().push(format!("presign-get {text}"));
                    let v = parse(&text).unwrap();
                    let key = s(&arr(get(&v, "keys"))[0]).to_string();
                    json(
                        200,
                        &format!("{{\"objects\":[{{\"key\":\"{key}\",\"get_url\":\"{base}/get/{key}\"}}]}}"),
                    )
                }
                (m, p) if m.starts_with("PUT") && p.starts_with("/put/") => {
                    let key = &p["/put/".len()..];
                    lg.lock().unwrap().push(format!("{m} {key}"));
                    map.insert(key.to_string(), body.to_vec());
                    (200, vec![], vec![])
                }
                ("GET", p) if p.starts_with("/get/") => {
                    let key = &p["/get/".len()..];
                    match map.get(key) {
                        Some(_) if fault == Fault::TamperBlob && key.starts_with("blobs/") => {
                            (200, vec![], b"tampered".to_vec())
                        }
                        Some(b) => (200, vec![], b.clone()),
                        None => (404, vec![], vec![]),
                    }
                }
                _ => json(404, "{}"),
            }
        }));
        (mock, objects, log)
    }

    #[test]
    fn cartridge_publish_without_r2_uses_presigned_uploads() {
        use sha2::Digest as _;
        let d = tmp("cli_cartridge_presigned");
        std::fs::create_dir_all(&d).unwrap();
        let mut bytes = if cfg!(target_os = "macos") {
            vec![0xcf, 0xfa, 0xed, 0xfe]
        } else {
            vec![0x7f, b'E', b'L', b'F']
        };
        bytes.extend_from_slice(b"presigned stand-in");
        let sha = hex::encode(sha2::Sha256::digest(&bytes));
        let blob = format!("blobs/sha256/{sha}");
        let manifest = "cartridges/toy_sim/manifest.json";
        let lib = d.join("libtoy_sim.so");
        std::fs::write(&lib, &bytes).unwrap();
        let lib = lib.display().to_string();
        let run = |mc: &Mock| {
            let a = [
                "cartridge",
                "publish",
                &lib,
                "--name",
                "toy_sim",
                "--version",
                "2.0",
                "--json",
            ];
            let env = [("WATT_BASE_URL", mc.base.as_str()), ("WATT_API_KEY", "tok")];
            let (ok, out, err) = cli(&a, &env);
            // Errors print as JSON on stdout under --json.
            (ok, out.clone(), format!("{out}{err}"))
        };
        let split = |log: &Arc<Mutex<Vec<String>>>| {
            let log = log.lock().unwrap().clone();
            let (reads, rest): (Vec<String>, Vec<String>) =
                log.into_iter().partition(|l| l.starts_with("presign-get "));
            (reads, rest)
        };

        // No --project: uploads, then the read-back as absolute keys with no project.
        let (mc, objects, log) = presigned_mc(Fault::None);
        let (ok, out, err) = run(&mc);
        assert!(ok, "{out} {err}");
        let v = parse(&out).unwrap();
        assert_eq!(s(get(&v, "upload")), "presigned");
        assert_eq!(s(get(&v, "key")), blob);
        assert_eq!(s(get(&v, "sha256")), sha);
        let (reads, log) = split(&log);
        assert!(!reads.is_empty());
        for r in &reads {
            let body = parse(&r["presign-get ".len()..]).unwrap();
            let Value::Obj(f) = &body else { panic!("{r}") };
            let field = |k: &str| f.iter().find(|(x, _)| x == k).map(|(_, v)| v);
            assert!(matches!(field("absolute"), Some(Value::Bool(true))), "{r}");
            assert!(field("project").is_none(), "{r}");
        }
        // One uploads request naming the blob (sha, size) then the manifest; PUT in that order,
        // with no x-amz header (the reply carried none).
        assert_eq!(log.len(), 3, "{log:?}");
        let req = parse(&log[0]).unwrap();
        let files = arr(get(&req, "files"));
        assert_eq!(s(get(&files[0], "path")), blob);
        assert_eq!(s(get(&files[0], "sha256")), sha);
        assert_eq!(n(get(&files[0], "bytes")) as usize, bytes.len());
        assert_eq!(s(get(&files[1], "path")), manifest);
        let m = objects.lock().unwrap().get(manifest).cloned().unwrap();
        assert_eq!(
            s(get(&files[1], "sha256")),
            hex::encode(sha2::Sha256::digest(&m))
        );
        assert_eq!(log[1..], [format!("PUT {blob}"), format!("PUT {manifest}")]);
        assert_eq!(objects.lock().unwrap().get(&blob), Some(&bytes));
        let m =
            watt_client::cartridge::CartridgeManifest::from_json(std::str::from_utf8(&m).unwrap())
                .unwrap();
        assert_eq!(m.version, "2.0");
        assert_eq!(
            m.artifacts[&watt_client::cartridge::host_triple()].sha256,
            sha
        );

        // A blob already in R2 (`exists: true`, no URL) is not PUT; the manifest still is, and
        // the read-back checks both.
        let (mc, objects, log) = presigned_mc(Fault::BlobExists);
        objects.lock().unwrap().insert(blob.clone(), bytes.clone());
        let (ok, out, err) = run(&mc);
        assert!(ok, "{out} {err}");
        let (_, log) = split(&log);
        assert_eq!(log[1..], [format!("PUT {manifest}")], "{log:?}");

        // Signed headers in the reply are sent verbatim.
        let (mc, _, log) = presigned_mc(Fault::Headers);
        let (ok, out, err) = run(&mc);
        assert!(ok, "{out} {err}");
        let (_, log) = split(&log);
        let put = |k: &str| format!("PUT x-amz-checksum-sha256=c2hh {k}");
        assert_eq!(log[1..], [put(&blob), put(manifest)], "{log:?}");

        // The read-back's sha256 differs from the upload: the command fails.
        let (mc, _, _) = presigned_mc(Fault::TamperBlob);
        let (ok, out, err) = run(&mc);
        assert!(!ok, "{out}");
        assert!(err.contains("read-back") && err.contains(&sha), "{err}");

        // A returned path outside the two presignable shapes is refused before any PUT.
        let (mc, objects, log) = presigned_mc(Fault::EscapePath);
        let (ok, out, err) = run(&mc);
        assert!(!ok, "{out}");
        assert!(err.contains("refusing upload path"), "{err}");
        assert!(objects.lock().unwrap().is_empty());
        assert!(!log.lock().unwrap().iter().any(|l| l.starts_with("PUT")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn cartridge_publish_then_check_and_sim_resolve_by_name() {
        let d = tmp("cli_cartridge_publish");
        let objects: Objects = Arc::default();
        let r2 = r2_mock(Arc::clone(&objects));
        let mut sp = spec();
        sp.simulator = Some(watt_rl_sdk::schema::spec::SimulatorDef {
            name: "toy_sim:toy_cabi".into(),
            reward_terms: Vec::new(),
            curriculum: Vec::new(),
        });
        let served = sp.to_json();
        let mc = Mock::start(Arc::new(move |_m, path, _b, _base| {
            if path.starts_with("/v1/projects/toy/spec") {
                json(200, &served)
            } else {
                json(404, "{}")
            }
        }));
        let cache = d.join("cache").display().to_string();
        let env = [
            ("WATT_BASE_URL", mc.base.as_str()),
            ("WATT_API_KEY", "tok"),
            ("WATT_R2_ENDPOINT", r2.base.as_str()),
            ("WATT_R2_BUCKET", "bucket"),
            ("WATT_R2_ACCESS_KEY_ID", "AK"),
            ("WATT_R2_SECRET_ACCESS_KEY", "SK"),
            ("WATT_CARTRIDGE_CACHE", cache.as_str()),
        ];
        let host = watt_client::cartridge::host_triple();
        let (ok, out, _) = cli(&["cartridge", "check", "toy", "--json"], &env);
        assert!(!ok && out.contains("`toy_sim` is not published"), "{out}");

        // A stand-in build for this host (right header, not loadable).
        let mut bytes = if cfg!(target_os = "macos") {
            vec![0xcf, 0xfa, 0xed, 0xfe]
        } else {
            vec![0x7f, b'E', b'L', b'F']
        };
        bytes.extend_from_slice(b"not a real library");
        let lib = d.join("libtoy_sim.so");
        std::fs::write(&lib, &bytes).unwrap();
        let lib = lib.display().to_string();
        let publish = |extra: &[&str]| {
            let mut a = vec!["cartridge", "publish", lib.as_str(), "--name", "toy_sim"];
            a.extend_from_slice(extra);
            a.push("--json");
            cli(&a, &env)
        };
        // `--spec` loads the build to measure its width: a stand-in that cannot load, another
        // triple, or a spec naming another library publishes nothing.
        let spec_file = d.join("spec.json");
        std::fs::write(&spec_file, sp.to_json()).unwrap();
        let spec_file = spec_file.display().to_string();
        let (ok, out, _) = publish(&["--spec", &spec_file]);
        assert!(
            !ok && out.contains("prefix toy_cabi wrote no observation"),
            "{out}"
        );
        let (ok, out, _) = publish(&["--spec", &spec_file, "--triple", "linux-riscv64"]);
        assert!(
            !ok && out.contains("measures the build on this host"),
            "{out}"
        );
        let (ok, out, _) = cli(
            &[
                "cartridge",
                "publish",
                &lib,
                "--name",
                "other",
                "--spec",
                &spec_file,
                "--json",
            ],
            &env,
        );
        assert!(!ok && out.contains("not --name other"), "{out}");
        assert!(objects.lock().unwrap().is_empty());

        let (ok, out, err) = publish(&["--version", "1.0"]);
        assert!(ok, "{out} {err}");
        let v = parse(&out).unwrap();
        assert!(
            out.contains("\"obs_dims\":{}"),
            "no --spec, nothing measured: {out}"
        );
        // R2 credentials set: written to R2 directly, the uploads route untouched (MC 404s it).
        assert_eq!(s(get(&v, "upload")), "r2");
        assert_eq!(s(get(&v, "triple")), host);
        assert_eq!(s(get(&v, "manifest")), "cartridges/toy_sim/manifest.json");
        assert!(objects
            .lock()
            .unwrap()
            .contains_key("cartridges/toy_sim/manifest.json"));

        // `check <project>`: resolved by the spec's simulator name, then probed.
        let (ok, out, _) = cli(&["cartridge", "check", "toy", "--json"], &env);
        assert!(!ok, "a stand-in library fails to load: {out}");
        let v = parse(out.trim()).unwrap();
        let r = get(&v, "resolved");
        assert_eq!(s(get(r, "library")), "toy_sim");
        assert_eq!(s(get(r, "prefix")), "toy_cabi");
        assert_eq!(s(get(r, "version")), "1.0");
        assert_eq!(get(r, "downloaded"), &Value::Bool(true));
        assert!(s(get(r, "path")).starts_with(&cache), "{out}");
        assert_eq!(std::fs::read(s(get(r, "path"))).unwrap(), bytes);
        let rows = arr(get(&v, "checks"));
        let row = |name: &str| rows.iter().find(|r| s(get(r, "check")) == name).cloned();
        assert_eq!(get(&row("resolve").unwrap(), "ok"), &Value::Bool(true));
        assert_eq!(get(&row("symbols").unwrap(), "ok"), &Value::Bool(false));
        assert!(
            row("gate baselines").is_some(),
            "the served spec is checked: {out}"
        );
        // Cached: nothing downloaded the second time.
        let (_, out, _) = cli(&["cartridge", "check", "toy", "--json"], &env);
        let v = parse(out.trim()).unwrap();
        assert_eq!(get(get(&v, "resolved"), "downloaded"), &Value::Bool(false));
        // `sim <project>` resolves the same way (and fails to load the stand-in).
        let (ok, out, _) = cli(&["sim", "toy", "--json"], &env);
        assert!(!ok && out.contains(&cache), "{out}");

        // A new version for another triple drops this host's older build.
        let other = format!(
            "{}-{}",
            std::env::consts::OS,
            if std::env::consts::ARCH == "x86_64" {
                "aarch64"
            } else {
                "x86_64"
            }
        );
        let (ok, out, err) = publish(&["--version", "2.0", "--triple", &other]);
        assert!(ok, "{out} {err}");
        assert!(out.contains(&format!("\"dropped\":[\"{host}\"]")), "{out}");
        let (ok, out, _) = cli(&["cartridge", "check", "toy", "--json"], &env);
        assert!(
            !ok && out.contains(&format!("no build for {host}")) && out.contains(&other),
            "{out}"
        );
    }

    #[test]
    fn champion_pull_verifies_and_installs_from_r2_read_only() {
        use sha2::{Digest, Sha256};
        let d = tmp("cli_champion_pull");
        // A raw safetensors checkpoint: its schema hash is in `__metadata__`, no WMD1 footer.
        let hash = spec().events.schema_hash;
        let bytes = watt_rl_sdk::mind::synthetic_champion(&spec(), &[("schema_hash".into(), hash)]);
        let sha: String = Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let manifest = |claimed: &str| watt_rl_sdk::ChampionManifest {
            generation: 3,
            sha256: claimed.into(),
            schema_hash: 0xaa,
            artifact_key: "champion/gen-3.wrl6".into(),
            size_bytes: bytes.len() as u64,
            lockbox_score: 0.71,
            source: "watt".into(),
            published_at_ms: 1_764_547_200_000,
            blob_key: Some(format!("blobs/sha256/{sha}")),
            ..Default::default()
        };
        let objects: Objects = Arc::default();
        {
            let mut o = objects.lock().unwrap();
            // The R2 prefix is `<project>-<model>` lowercased.
            o.insert(
                "toy-gen/champion/manifest.json".into(),
                manifest(&sha).to_json().into_bytes(),
            );
            o.insert(format!("blobs/sha256/{sha}"), bytes.clone());
        }
        let r2 = r2_mock(Arc::clone(&objects));
        // The champion trained on `spec()` (version `v-old`); the project's current spec has
        // moved on (another encoding), which this checkpoint does not load under.
        let trained = spec().to_json();
        let mut current = spec();
        let mut extra = current.outcomes[0].clone();
        extra.name = "alert_1h".into();
        current.outcomes.push(extra);
        let current = current.to_json();
        // The ledger's live promotion of generation 3, with the spec version it trained on.
        let ledger_row = |version: Option<&str>| {
            use watt_rl_sdk::wire::{Direction, LedgerKind, LedgerRow, Verdict};
            let mut r = LedgerRow::new(LedgerKind::Experiment, "toy", "Gen", "alert");
            r.experiment_seq = Some(7);
            r.run_id = Some("run-7".into());
            r.generation = Some(3);
            r.verdict = Some(Verdict::Promoted);
            r.score = Some(0.71);
            r.baseline = Some(0.5);
            r.direction = Some(Direction::HigherIsBetter);
            r.spec_version = version.map(Into::into);
            format!("[{}]", r.to_json())
        };
        let ledger = Arc::new(Mutex::new(ledger_row(Some("v-old"))));
        let served = Arc::clone(&ledger);
        let current_served = current.clone();
        let mc = Mock::start(Arc::new(move |_m, path, _b, _base| match path {
            "/v1/projects/toy/spec?version=v-old" => json(200, &trained),
            p if p.starts_with("/v1/projects/toy/spec?version=") => {
                json(404, r#"{"error":"no spec for that project"}"#)
            }
            p if p.starts_with("/v1/projects/toy/spec") => json(200, &current_served),
            "/v1/projects/toy/experiments?model=Gen" => json(200, &served.lock().unwrap()),
            _ => json(404, "{}"),
        }));
        let env = [
            ("WATT_BASE_URL", mc.base.as_str()),
            ("WATT_API_KEY", "tok"),
            ("WATT_R2_ENDPOINT", r2.base.as_str()),
            ("WATT_R2_BUCKET", "bucket"),
            ("WATT_R2_ACCESS_KEY_ID", "AK"),
            ("WATT_R2_SECRET_ACCESS_KEY", "SK"),
        ];
        let (ok, help, _) = cli(&["champion", "--help"], &[]);
        assert!(
            ok && help.starts_with("watt-rl champion pull <project>"),
            "{help}"
        );
        let out_dir = d.join("champ").display().to_string();
        let pull = || {
            cli(
                &["champion", "pull", "toy", "--out", &out_dir, "--json"],
                &env,
            )
        };
        let (ok, out, err) = pull();
        assert!(ok, "{err} {out}");
        let v = parse(&out).unwrap();
        assert_eq!(n(get(&v, "generation")), 3.0);
        assert_eq!(s(get(&v, "sha256")), sha);
        assert_eq!(s(get(&v, "model")), "Gen");
        assert_eq!(get(&v, "downloaded"), &Value::Bool(true));
        assert_eq!(get(&v, "loads"), &Value::Bool(true), "{out}");
        assert!(
            matches!(get(&v, "spec_version"), Value::Str(x) if x == "v-old"),
            "{out}"
        );
        assert!(!out.contains("\"warning\""), "{out}");
        assert_eq!(
            s(get(&v, "from")),
            format!("r2://bucket/blobs/sha256/{sha}")
        );
        assert_eq!(std::fs::read(s(get(&v, "path"))).unwrap(), bytes);
        let spec_path = d.join("champ/spec.json");
        assert_eq!(
            std::fs::read_to_string(&spec_path).unwrap(),
            spec().to_json()
        );
        // Up to date: nothing downloaded. Nothing was ever written to R2.
        let (ok, out, _) = pull();
        assert!(ok);
        assert_eq!(
            get(&parse(&out).unwrap(), "downloaded"),
            &Value::Bool(false)
        );
        assert_eq!(objects.lock().unwrap().len(), 2, "pull never writes to R2");
        // The pulled directory is a --champion for bench (spec from the directory).
        let (ok, out, err) = cli(
            &["bench", "--champion", &out_dir, "--events", "10", "--json"],
            &[],
        );
        assert!(ok, "{err}");
        assert_eq!(n(get(&parse(&out).unwrap(), "events")), 10.0);
        // No spec_version on the row, or a version Mission Control does not have: the current
        // spec, with a warning (here it does not load the checkpoint).
        for (row, why) in [
            (ledger_row(None), "has no spec_version"),
            (ledger_row(Some("v-gone")), "spec version v-gone"),
            ("[]".to_string(), "no live promoted ledger row"),
        ] {
            *ledger.lock().unwrap() = row;
            let (ok, out, err) = pull();
            assert!(ok, "{err}");
            let v = parse(&out).unwrap();
            assert!(s(get(&v, "warning")).contains(why), "{out}");
            assert!(matches!(get(&v, "spec_version"), Value::Null));
            assert_eq!(get(&v, "loads"), &Value::Bool(false));
            assert_eq!(std::fs::read_to_string(&spec_path).unwrap(), current);
        }
        // A checkpoint that does not match the manifest's sha256 is rejected, not installed.
        objects.lock().unwrap().insert(
            "toy-gen/champion/manifest.json".into(),
            manifest(&"ab".repeat(32)).to_json().into_bytes(),
        );
        let fresh = d.join("fresh").display().to_string();
        let (ok, _, err) = cli(
            &["champion", "pull", "toy", "--out", &fresh, "--model", "gen"],
            &env,
        );
        assert!(!ok && err.contains("sha256 mismatch"), "{err}");
        assert!(!d.join("fresh/champion.wrl6").exists());
        // No champion yet: a clear error.
        objects.lock().unwrap().clear();
        let (ok, out, _) = pull();
        assert!(
            !ok && out.contains("no champion at r2://bucket/toy-gen"),
            "{out}"
        );
    }

    #[test]
    fn audit_fetches_top_disagreements_from_r2() {
        use watt_client::{ContentStore, R2Config};
        use watt_rl_sdk::schema::spec::{
            DisagreementRow, EvalDisagreements, JobDisagreements, JobEval, OutcomeEval,
        };
        use watt_rl_sdk::wire::ArtifactKind;
        let objects: Objects = Arc::default();
        let mock = r2_mock(Arc::clone(&objects));
        let d = tmp("cli_audit");
        let r2 = R2Config {
            endpoint: mock.base.clone(),
            bucket: "bucket".into(),
            access_key_id: "AK".into(),
            secret_access_key: "SK".into(),
        };
        let row = |entity: u64, label: f64, score: f64, confidence: f64| DisagreementRow {
            event_ref: format!("shard-0#{entity}"),
            entity,
            ts_ms: 1_000,
            label,
            score,
            confidence,
        };
        let doc = JobDisagreements {
            schema: 1,
            job_id: "job-7".into(),
            heads: vec![
                EvalDisagreements {
                    head: "alert".into(),
                    rows: vec![
                        row(1, 0.0, 0.91, 0.91),
                        row(2, 1.0, 0.02, 0.98),
                        row(4, 1.0, 0.30, 0.40),
                    ],
                },
                EvalDisagreements {
                    head: "churn".into(),
                    rows: vec![row(3, 1.0, 0.01, 0.99)],
                },
            ],
            candidate: None,
        };
        let art = ContentStore::new(r2)
            .put_bytes(doc.to_json().as_bytes(), ArtifactKind::EvalOutput)
            .unwrap();
        let eval = JobEval {
            schema: 1,
            project: "toy".into(),
            model: "Gen".into(),
            job_id: "job-7".into(),
            run_id: "run-7".into(),
            spec_version: "s".into(),
            dataset_version: "d".into(),
            seed: 1,
            model_sha256: "0".repeat(64),
            champion_sha256: None,
            lockbox_version_id: "toy/alert@0000abcd".into(),
            outcomes: vec![OutcomeEval {
                name: "alert".into(),
                metric: "roc_auc".into(),
                rows: 40,
                candidate: 0.7,
                champion: None,
                live: None,
                lcb: None,
                leak_suspected: false,
                trained_rows: None,
                origins: Vec::new(),
                positives: None,
                off_mode: None,
                ess: Vec::new(),
                support: Vec::new(),
                marginal: None,
            }],
            disagreements: Some(art),
            hardware: None,
            gpu_minutes: None,
            curve: Vec::new(),
            candidate: None,
            teacher: None,
            champion_cutoff_ms: None,
            champion_heads: None,
            lineage_cutoff_ms: None,
            teacher_model: None,
        };
        let eval_path = d.join("eval.json");
        std::fs::write(&eval_path, eval.to_json()).unwrap();
        let ep = eval_path.display().to_string();
        let env = [
            ("WATT_R2_ENDPOINT", mock.base.as_str()),
            ("WATT_R2_BUCKET", "bucket"),
            ("WATT_R2_ACCESS_KEY_ID", "AK"),
            ("WATT_R2_SECRET_ACCESS_KEY", "SK"),
        ];
        let (ok, out, err) = cli(
            &[
                "audit",
                "--eval",
                &ep,
                "--outcome",
                "alert",
                "--top",
                "2",
                "--json",
            ],
            &env,
        );
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        assert_eq!(get(&v, "job_id"), &Value::Str("job-7".into()));
        let heads = arr(get(&v, "heads"));
        assert_eq!(heads.len(), 1, "--outcome keeps one head");
        assert_eq!(n(get(&heads[0], "total")), 3.0);
        let top = arr(get(&heads[0], "rows"));
        assert_eq!(top.len(), 2);
        // |score - label| * confidence: 0.98*0.98 > 0.91*0.91 > 0.7*0.4.
        assert_eq!(n(get(&top[0], "entity")), 2.0, "worst disagreement first");
        assert_eq!(n(get(&top[1], "entity")), 1.0);
        // Text form shows both heads.
        let (ok, text, _) = cli(&["audit", "--eval", &ep], &env);
        assert!(ok);
        // Text: a `head:` line with its total, then one readable row per disagreement.
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "job job-7", "{text}");
        assert_eq!(lines[1], "alert: 3 disagreements, top 3", "{text}");
        let cols: Vec<&str> = lines[2].split_whitespace().collect();
        assert_eq!(
            cols,
            ["event_ref", "entity", "time", "label", "score", "conf"]
        );
        let cols: Vec<&str> = lines[3].split_whitespace().collect();
        assert_eq!(
            cols,
            [
                "shard-0#2",
                "2",
                "1970-01-01T00:00:01.000Z",
                "1",
                "0.02",
                "0.98"
            ],
            "{text}"
        );
        assert!(
            text.contains("churn: 1 disagreements, top 1") && !text.contains('['),
            "{text}"
        );
        // From Mission Control by job id.
        let served = doc.to_json();
        let mc = Mock::start(Arc::new(move |_m, path, _b, _base| {
            if path == "/v1/train/jobs/7/disagreements" {
                json(200, &served)
            } else {
                json(
                    404,
                    "<?xml version=\"1.0\"?><Error><Code>NoSuchKey</Code></Error>",
                )
            }
        }));
        let mc_env = [("WATT_BASE_URL", mc.base.as_str()), ("WATT_API_KEY", "tok")];
        let (ok, out, err) = cli(
            &["audit", "--job", "job-7", "--top", "1", "--json"],
            &mc_env,
        );
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        let heads = arr(get(&v, "heads"));
        assert_eq!(heads.len(), 2);
        assert_eq!(arr(get(&heads[1], "rows")).len(), 1);
        // `job-` (the `runs` run id form) is stripped; a 404 says why, never the raw XML.
        let (ok, _, err) = cli(&["audit", "--job", "99"], &mc_env);
        assert!(
            !ok && err.contains("job 99: no disagreements artifact") && !err.contains("xml"),
            "{err}"
        );
        // Positionally, as `compare` takes runs: `audit <project> <job>`.
        let (ok, out, err) = cli(&["audit", "p", "job-7", "--top", "1", "--json"], &mc_env);
        assert!(
            ok && arr(get(&parse(&out).unwrap(), "heads")).len() == 2,
            "{err}"
        );
        // A tampered artifact fails verification.
        let key = eval.disagreements.as_ref().unwrap().key.clone();
        objects.lock().unwrap().insert(key, b"tampered".to_vec());
        let (ok, out, _) = cli(&["audit", "--eval", &ep, "--json"], &env);
        assert!(!ok && out.contains("\"error\""));
    }

    #[test]
    fn runs_show_failure_reasons() {
        use watt_rl_sdk::wire::{Direction, LedgerKind, LedgerRow, Verdict};
        let mut good = LedgerRow::new(LedgerKind::Experiment, "toy", "Gen", "alert");
        good.generation = Some(1);
        good.experiment_seq = Some(1);
        good.run_id = Some("run-1".into());
        good.job_id = Some("job-1".into());
        good.verdict = Some(Verdict::Promoted);
        good.reason = Some("bootstrap: first champion (no incumbent)".into());
        good.score = Some(0.71);
        good.baseline = Some(0.5);
        good.direction = Some(Direction::HigherIsBetter);
        good.lockbox = Some("toy/alert@00001111".into());
        let mut failed = good.clone();
        failed.experiment_seq = Some(2);
        failed.run_id = Some("run-2".into());
        failed.job_id = Some("job-2".into());
        failed.verdict = Some(Verdict::Failed);
        failed.score = None;
        failed.reason = Some("cancelled: OOM on rtx4090".into());
        let mut noted = failed.clone();
        noted.experiment_seq = Some(3);
        noted.run_id = Some("run-3".into());
        noted.reason = Some(String::new());
        noted.notes = Some("eval download failed".into());
        for r in [&good, &failed] {
            r.validate().unwrap();
        }
        let mut later = good.clone();
        later.experiment_seq = Some(4);
        later.run_id = Some("run-4".into());
        later.job_id = Some("job-4".into());
        later.score = Some(0.69);
        // Scored on a newer lockbox: the two runs' scores are not comparable.
        later.lockbox = Some("toy/alert@00002222".into());
        later.ts_ms = good.ts_ms + 1000;
        let body = format!(
            "[{},{},{},{}]",
            good.to_json(),
            failed.to_json(),
            noted.to_json(),
            later.to_json()
        );
        let status = r#"{"project":"toy","model":"Gen","generation":1,"generation_name":"Gen 1","elo":1067.1674,"experiments":18,"promoted":2,"capabilities":[{"id":"alert","kind":"outcome","metric":"roc_auc","primary":true,"mode":"shadow","armed":false,"lockbox_score":0.68611111}]}"#;
        let mock = Mock::start(Arc::new(move |_m, path, _b, _base| {
            if path.ends_with("model=Nope") {
                json(200, "[]")
            } else if path.starts_with("/v1/projects/toy/experiments") {
                json(200, &body)
            } else if path == "/v1/projects/toy" {
                json(200, status)
            } else {
                json(
                    404,
                    "<?xml version=\"1.0\"?><Error><Code>NoSuchKey</Code></Error>",
                )
            }
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "tok"),
        ];
        let (ok, text, err) = cli(&["runs", "toy"], &env);
        assert!(ok, "{err}");
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].starts_with("seq") && lines[0].ends_with("reason"));
        assert!(lines[1].contains("promoted") && lines[1].contains("0.7100"));
        assert!(
            lines[1].ends_with("bootstrap: first champion (no incumbent)"),
            "{text}"
        );
        assert!(lines[2].contains("failed") && lines[2].ends_with("cancelled: OOM on rtx4090"));
        let (ok, out, _) = cli(&["runs", "toy", "--json"], &env);
        assert!(ok);
        let rows = watt_rl_sdk::wire::parse_ledger_rows(&out).unwrap();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[1].reason.as_deref(), Some("cancelled: OOM on rtx4090"));
        // An empty reason falls back to the notes column.
        assert!(lines[3].contains("failed") && lines[3].ends_with("eval download failed"));
        // compare: run or job ids; deltas to 4 significant digits and the better run by the
        // metric's direction. An unknown id, or a run with no scores, is an error.
        let (ok, out, err) = cli(&["compare", "toy", "run-1", "job-4", "--json"], &env);
        assert!(ok, "{err}");
        assert_eq!(
            out.trim(),
            r#"[{"outcome":"alert","a":0.71,"b":0.69,"delta":-0.02,"better":"a","lockbox_a":"toy/alert@00001111","lockbox_b":"toy/alert@00002222","comparable":false,"warning":"scores are not comparable: lockbox toy/alert@00001111 vs toy/alert@00002222; job-4, scored on the newer lockbox, is the fair one (rescore the other on it)"}]"#
        );
        let (ok, text, _) = cli(&["compare", "toy", "run-4", "run-1"], &env);
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            ok && lines[1].contains("0.02   b")
                && lines[1].contains("toy/alert@00002222  toy/alert@00001111  false"),
            "{text}"
        );
        assert!(
            lines[2].starts_with("warning: alert: scores are not comparable")
                && lines[2].contains("run-4, scored on the newer lockbox"),
            "{text}"
        );
        // Same lockbox: comparable, no warning.
        let (ok, out, _) = cli(&["compare", "toy", "run-1", "run-1", "--json"], &env);
        assert!(
            ok && out.contains("\"comparable\":true") && !out.contains("warning"),
            "{out}"
        );
        let (ok, _, err) = cli(&["compare", "toy", "run-1", "job-2"], &env);
        assert!(
            !ok && err.contains("run job-2 has no scores (failed: cancelled: OOM on rtx4090)"),
            "{err}"
        );
        let (ok, _, err) = cli(&["compare", "toy", "run-1", "nope"], &env);
        assert!(!ok && err.contains("run nope not found in toy"), "{err}");
        // runs: an unknown model lists the valid ones; an R2 XML error shows its code only.
        let (ok, _, err) = cli(&["runs", "toy", "--model", "Nope"], &env);
        assert!(
            !ok && err.contains("no runs for model Nope in toy (models: Gen)"),
            "{err}"
        );
        let (ok, _, err) = cli(&["runs", "gone"], &env);
        assert!(!ok && err.ends_with("HTTP 404: NoSuchKey\n"), "{err}");
        // --json errors go to stdout only.
        let (ok, out, err) = cli(&["runs", "gone", "--json"], &env);
        assert!(
            !ok && out.starts_with("{\"error\":") && err.is_empty(),
            "{err}"
        );
        // status: a summary and one row per capability; --json is Mission Control's view.
        let (ok, text, err) = cli(&["status", "toy"], &env);
        assert!(ok, "{err}");
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines[0].starts_with(
                "toy / Gen: Gen 1 (generation 1), elo 1067.2; 2 promoted, 18 experiment rows"
            ),
            "{text}"
        );
        assert!(
            lines[1].starts_with("capability") && lines[2].starts_with("alert *"),
            "{text}"
        );
        assert!(
            lines[2].contains("roc_auc") && lines[2].contains("0.6861"),
            "{text}"
        );
        // --json: Mission Control's view, plus the SDK's ProjectView of the ledger (`view`).
        let (ok, out, _) = cli(&["status", "toy", "--json"], &env);
        let mc = status.trim().trim_end_matches('}');
        assert!(
            ok && out.trim().starts_with(&format!(
                "{mc},\"view\":{{\"project\":\"toy\",\"model\":\"Gen\""
            )),
            "{out}"
        );
    }

    #[test]
    fn every_subcommand_has_help() {
        let (ok, all, _) = cli(&["--help"], &[]);
        assert!(ok);
        for cmd in [
            "data", "timeline", "outcome", "relabel", "export", "sim", "bench", "audit", "runs",
            "compare", "status", "plan", "elo", "live", "try", "train", "rollback",
        ] {
            assert!(
                all.contains(&format!("watt-rl {cmd} ")),
                "{cmd} missing from --help"
            );
            let (ok, one, _) = cli(&[cmd, "--help"], &[]);
            assert!(ok && one.lines().count() == 2, "{cmd} --help: {one}");
            assert!(one.starts_with(&format!("watt-rl {cmd} ")));
        }
        let (ok, carts, _) = cli(&["cartridge", "--help"], &[]);
        for sub in ["new", "check", "publish", "sim"] {
            assert!(
                ok && carts.contains(&format!("watt-rl cartridge {sub} ")),
                "{carts}"
            );
            assert!(all.contains(&format!("watt-rl cartridge {sub} ")));
        }
        assert_eq!(carts.lines().count(), 8, "{carts}");
        let (ok, _, err) = cli(&["cartridge", "build"], &[]);
        assert!(
            !ok && err.contains("cartridge new|check|publish|sim"),
            "{err}"
        );
        let (ok, _, err) = cli(&[], &[]);
        assert!(!ok && err.contains("--help"));
        assert!(!all.contains("backtest"), "MC has no backtest route");
        // The QUICKSTART's CLI section is this output: every usage line is in it.
        let doc = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/QUICKSTART.md"),
        )
        .unwrap();
        for line in all.lines().filter(|l| l.starts_with("watt-rl ")) {
            assert!(
                doc.contains(line),
                "docs/QUICKSTART.md lacks `{line}`: paste `watt-rl --help`"
            );
        }
    }

    /// Every complete query in QUICKSTART's `outcome try` section (the `watt-rl outcome try`
    /// lines and the table's whole-query examples) parses.
    #[test]
    fn quickstart_outcome_try_examples_parse() {
        use watt_rl_sdk::schema::outcome::Query;
        let doc = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/QUICKSTART.md"),
        )
        .unwrap();
        let start = doc.find("**`outcome try` grammar.**").unwrap();
        let section = &doc[start..start + doc[start..].find("**Offline inputs").unwrap()];
        let mut queries: Vec<&str> = section
            .lines()
            .filter_map(|l| l.strip_prefix("watt-rl outcome try "))
            .map(|l| &l[l.find('\'').unwrap() + 1..l.rfind('\'').unwrap()])
            .collect();
        let window = [".within(", ".over(", ".between(", ".until("];
        queries.extend(section.split('`').skip(1).step_by(2).filter(|q| {
            (q.starts_with("occurs(") || q.starts_with("value("))
                && window.iter().any(|w| q.contains(w))
        }));
        assert!(queries.len() >= 5, "{queries:?}");
        for q in queries {
            assert!(
                Query::parse(q).is_ok(),
                "QUICKSTART: `{q}`: {:?}",
                Query::parse(q)
            );
        }
    }

    #[test]
    fn closed_stdout_is_not_a_panic() {
        let d = fixture("epipe");
        let (tape, spec) = paths(&d);
        let mut c = Command::new(env!("CARGO_BIN_EXE_watt-rl"))
            .args([
                "export", "--tape", &tape, "--spec", &spec, "--sample", "300", "--json",
            ])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        drop(c.stdout.take());
        let o = c.wait_with_output().unwrap();
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success() && !err.contains("panicked"), "{err}");
    }

    #[test]
    fn labels_that_cannot_train_a_head_warn() {
        let d = fixture("warn");
        let (tape, _) = paths(&d);
        let mut s = spec();
        for (name, query) in [
            // An Outbound always follows an Inbound within 7d: every label is vetoed.
            (
                "vetoed",
                "occurs(JobBooked).within(7d).at(Inbound).unless(Outbound)",
            ),
            // 30 days on a 20-day tape: nothing is complete.
            ("month", "value(amount).sum().over(30d)"),
        ] {
            s.outcomes.push(OutcomeDef {
                name: name.into(),
                query: query.into(),
                quantiles: Vec::new(),
                live: None,
                scope: None,
            });
        }
        let sp = d.join("warn.json").display().to_string();
        std::fs::write(&sp, s.to_json()).unwrap();
        let (ok, out, err) = cli(&["relabel", "--tape", &tape, "--spec", &sp, "--json"], &[]);
        assert!(ok, "{err}");
        let heads = parse(&out).unwrap();
        let heads = arr(get(&heads, "heads"));
        let warn = |h: &Value| match get(h, "warning") {
            Value::Str(w) => w.clone(),
            v => panic!("{v:?}"),
        };
        assert!(warn(&heads[1]).contains("use `.until(Outbound)`"), "{out}");
        assert!(
            warn(&heads[2]).contains("window 30d > tape span 19.8d"),
            "{out}"
        );
        let (ok, text, _) = cli(&["relabel", "--tape", &tape, "--spec", &sp], &[]);
        assert!(
            ok && text.contains("warning: vetoed: constant label: 0 positives"),
            "{text}"
        );
        // --strict: the same output, exit non-zero on any warning (and zero without one).
        let (ok, text, _) = cli(
            &["relabel", "--tape", &tape, "--spec", &sp, "--strict"],
            &[],
        );
        assert!(!ok && text.contains("warning: vetoed"), "{text}");
        let mut mixed = spec();
        mixed.outcomes[0].query = "occurs(JobBooked).within(6h).at(Inbound)".into();
        let good = d.join("mixed.json").display().to_string();
        std::fs::write(&good, mixed.to_json()).unwrap();
        let (ok, out, _) = cli(
            &[
                "relabel", "--tape", &tape, "--spec", &good, "--strict", "--json",
            ],
            &[],
        );
        assert!(ok, "{out}");
        // A bool head's mean is its positive rate.
        let v = parse(&out).unwrap();
        let alert = &arr(get(&v, "heads"))[0];
        let rate = n(get(alert, "positives")) / n(get(alert, "labelled"));
        assert!((n(get(alert, "mean")) - rate).abs() < 1e-5, "{out}");
        let (ok, text, _) = cli(
            &[
                "outcome",
                "try",
                "--tape",
                &tape,
                "--spec",
                &sp,
                "value(amount).sum().over(30d)",
            ],
            &[],
        );
        assert!(
            ok && text.contains("warning: 0 labels; window 30d"),
            "{text}"
        );
    }

    const TRAIN_REPLY: &str = r#"{"ok":true,"jobs":[{"job_id":"1001","name":"toy-c0-distill","feature":"top","arch":"mingru","hidden":128},{"job_id":"1002","name":"toy-c1-moe","feature":"top","arch":"deltanet","hidden":256}],"refused":[{"feature":"larger","reason":"over the latency budget"}],"try":null,"follow":"watt-rl runs toy --model Gen"}"#;

    #[test]
    fn train_starts_a_sweep_with_an_operator_key() {
        let busy = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&busy);
        let mock = Mock::start(Arc::new(move |m, path, _b, _base| {
            if path != "/v1/projects/toy/train?model=Gen" {
                json(404, "{}")
            } else if m != "op:POST" {
                json(403, "{\"error\":\"operator key required\"}")
            } else if flag.swap(true, Ordering::SeqCst) {
                json(409, "{\"error\":\"sweep in flight\"}")
            } else {
                json(200, TRAIN_REPLY)
            }
        }));
        let read = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "tok"),
        ];
        // A key without operator rights: Mission Control answers 403.
        let (ok, _, err) = cli(&["train", "toy", "--model", "Gen"], &read);
        assert!(
            !ok && err.contains("train: this key lacks ml_operator") && err.contains("ask ops"),
            "{err}"
        );
        // Any refused key: the same message.
        let wrong = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "nope"),
        ];
        let (ok, _, err) = cli(&["train", "toy", "--model", "Gen"], &wrong);
        assert!(
            !ok && err.contains("train: this key lacks ml_operator"),
            "{err}"
        );
        // WATT_OPERATOR_KEY overrides the key for the action commands only.
        let over = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "tok"),
            ("WATT_OPERATOR_KEY", "op"),
        ];
        let (ok, _, err) = cli(&["train", "toy", "--model", "Gen", "--json"], &over);
        assert!(ok, "{err}");
        busy.store(false, Ordering::SeqCst);
        // WATT_API_KEY_FILE; --json prints the reply as is.
        let key = tmp("operator_key").join("operator.key");
        std::fs::write(&key, "op\n").unwrap();
        let key = key.display().to_string();
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY_FILE", key.as_str()),
        ];
        let (ok, out, err) = cli(&["train", "toy", "--model", "Gen", "--json"], &env);
        assert!(ok, "{err}");
        assert_eq!(out.trim(), TRAIN_REPLY);
        busy.store(false, Ordering::SeqCst);
        // Text: one line per job, the refused ones with their reason, the follow command.
        let (ok, text, err) = cli(&["train", "toy", "--model", "Gen"], &env);
        assert!(ok, "{err}");
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines[0].starts_with("job_id") && lines[0].ends_with("name"),
            "{text}"
        );
        let cols: Vec<&str> = lines[1].split_whitespace().collect();
        assert_eq!(
            cols,
            ["1001", "distill", "mingru", "128", "toy-c0-distill"],
            "{text}"
        );
        assert!(lines[2].starts_with("1002") && lines[2].contains("deltanet"));
        assert_eq!(lines[3], "refused larger: over the latency budget");
        assert_eq!(lines[4], "follow: watt-rl runs toy --model Gen");
        let (ok, _, err) = cli(&["train", "toy", "--model", "Gen"], &env);
        assert!(
            !ok && err.contains("already running") && err.contains("watt-rl runs toy"),
            "{err}"
        );
    }

    /// A packed job (`candidates` on its entry): each candidate an indented row under it, its
    /// feature from its name.
    #[test]
    fn train_lists_a_packed_jobs_candidates() {
        const PACKED: &str = r#"{"ok":true,"jobs":[{"job_id":"2001","name":"toy-pack3","feature":"top","arch":"mingru","hidden":128,"candidates":[{"name":"toy-c0","feature":"top","arch":"mingru","hidden":128},{"name":"toy-c13-moe","feature":"moe","arch":"mingru","hidden":128},{"name":"toy-c17-larger","feature":"larger","arch":"deltanet","hidden":256}]},{"job_id":"2002","name":"toy-c1-moe","feature":"top","arch":"deltanet","hidden":256}],"refused":[],"try":null,"follow":"watt-rl runs toy --model Gen"}"#;
        let mock = Mock::start(Arc::new(move |m, path, _b, _base| {
            if path == "/v1/projects/toy/train?model=Gen" && m == "op:POST" {
                json(200, PACKED)
            } else {
                json(404, "{}")
            }
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let (ok, text, err) = cli(&["train", "toy", "--model", "Gen"], &env);
        assert!(ok, "{err}");
        let lines: Vec<&str> = text.lines().collect();
        let cols = |i: usize| lines[i].split_whitespace().collect::<Vec<_>>();
        assert!(lines[0].starts_with("job_id"), "{text}");
        assert_eq!(
            cols(1),
            ["2001", "top", "mingru", "128", "toy-pack3"],
            "{text}"
        );
        assert!(lines[2].starts_with("  -"), "indented: {text}");
        assert_eq!(cols(2), ["-", "top", "mingru", "128", "toy-c0"], "{text}");
        assert_eq!(
            cols(3),
            ["-", "moe", "mingru", "128", "toy-c13-moe"],
            "{text}"
        );
        assert_eq!(
            cols(4),
            ["-", "larger", "deltanet", "256", "toy-c17-larger"],
            "{text}"
        );
        assert_eq!(
            cols(5),
            ["2002", "moe", "deltanet", "256", "toy-c1-moe"],
            "{text}"
        );
        assert_eq!(lines[6], "follow: watt-rl runs toy --model Gen");
    }

    /// The `request_id` of a train POST's body (`{"request_id":"<hex>"}`).
    fn rid_of(body: &[u8]) -> String {
        let v = parse(std::str::from_utf8(body).unwrap()).unwrap();
        let id = s(get(&v, "request_id")).to_string();
        assert_eq!(id.len(), 32, "{id}");
        assert!(id.bytes().all(|b| b.is_ascii_hexdigit()), "{id}");
        id
    }

    /// Idempotent sweep submission (#73): each sweep sends a fresh `request_id`; a POST that
    /// times out is retried with the same id and Mission Control's replay (the same sweep) is
    /// taken; "this request_id is being submitted" (202, or a 409 naming it) is waited out.
    #[test]
    fn train_retries_a_sweep_with_the_same_request_id() {
        #[derive(Default)]
        struct State {
            // Every POST's request_id, in order.
            ids: Vec<String>,
            // Sweeps Mission Control created: one per distinct request_id.
            sweeps: Vec<String>,
            // What the next POSTs answer, front first; empty: the sweep's reply.
            script: Vec<&'static str>,
        }
        let state: Arc<Mutex<State>> = Arc::default();
        let st = Arc::clone(&state);
        let mock = Mock::start(Arc::new(move |m, path, body, _base| {
            if path != "/v1/projects/toy/train?model=Gen" || m != "op:POST" {
                return json(404, "{}");
            }
            let id = rid_of(body);
            let mut s = st.lock().unwrap();
            s.ids.push(id.clone());
            if !s.sweeps.contains(&id) {
                s.sweeps.push(id.clone());
            }
            let step = if s.script.is_empty() {
                ""
            } else {
                s.script.remove(0)
            };
            drop(s);
            match step {
                // Planning outlasts the client's timeout (1 s): the reply never reaches it.
                "slow" => {
                    thread::sleep(Duration::from_millis(1500));
                    json(200, TRAIN_REPLY)
                }
                "busy" => json(
                    409,
                    r#"{"ok":false,"error":"this request is being submitted; retry it for its answer"}"#,
                ),
                "lane" => json(
                    409,
                    r#"{"ok":false,"error":"a sweep is running for toy/Gen"}"#,
                ),
                // Mission Control answers a submitted sweep with 202 (final, and replayed).
                _ => json(202, TRAIN_REPLY),
            }
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
            ("WATT_TRAIN_TIMEOUT_SECS", "1"),
        ];
        let train = ["train", "toy", "--model", "Gen", "--json"];
        // Two sweeps: two distinct ids.
        for _ in 0..2 {
            let (ok, out, err) = cli(&train, &env);
            assert!(ok, "{err}");
            assert_eq!(out.trim(), TRAIN_REPLY);
        }
        let mut s = std::mem::take(&mut *state.lock().unwrap());
        assert_eq!(s.ids.len(), 2);
        assert_ne!(s.ids[0], s.ids[1]);

        // A timed-out POST: retried with the same id, the replay taken, one sweep.
        state.lock().unwrap().script = vec!["slow"];
        let (ok, out, err) = cli(&train, &env);
        assert!(ok, "{err}");
        assert_eq!(out.trim(), TRAIN_REPLY);
        assert!(err.contains("retrying request_id"), "{err}");
        s = std::mem::take(&mut *state.lock().unwrap());
        assert_eq!(s.ids.len(), 2, "{:?}", s.ids);
        assert_eq!(s.ids[0], s.ids[1]);
        assert_eq!(s.sweeps.len(), 1);

        // Being submitted (409 "being submitted", twice): polled with the same id, then the
        // 202 reply.
        state.lock().unwrap().script = vec!["busy", "busy"];
        let (ok, out, err) = cli(&train, &env);
        assert!(ok, "{err}");
        assert_eq!(out.trim(), TRAIN_REPLY);
        s = std::mem::take(&mut *state.lock().unwrap());
        assert_eq!(s.ids.len(), 3, "{:?}", s.ids);
        assert!(s.ids.iter().all(|i| *i == s.ids[0]));
        assert_eq!(s.sweeps.len(), 1);

        // Any other 409 is final: no poll, the command fails once.
        state.lock().unwrap().script = vec!["lane"];
        let (ok, out, err) = cli(&train, &env);
        assert!(
            !ok && format!("{out}{err}").contains("already running"),
            "{out}{err}"
        );
        assert_eq!(
            state.lock().unwrap().ids.len(),
            1,
            "a final 409 is not retried"
        );
    }

    /// `train --loop` on a two-model project (#66): the sweep for `--model B` is done once its
    /// job has a row in B's ledger (beside A's rows), even when the rows land after the job
    /// ended and `--pause` is long: the ledger is polled, `--pause` is the rest between sweeps.
    /// The loop prints the summary, rests, resubmits, and stops at `--max`. A single-model
    /// project's failed job (a `run_id: "job-<id>"` row, no `job_id`) ends its sweep too.
    #[test]
    fn train_loop_ends_each_sweep_of_a_multi_model_project() {
        use watt_rl_sdk::wire::{Direction, LedgerKind, LedgerRow, Verdict};
        #[derive(Default)]
        struct State {
            posts: Vec<String>,
            ids: Vec<String>,
            rows: Vec<LedgerRow>,
            // Jobs whose row lands on the next ledger read (after the job ended).
            landing: Vec<(String, String)>,
            reads: Vec<String>,
        }
        let row = |model: &str, job: &str, failed: bool| {
            let mut r = LedgerRow::new(LedgerKind::Experiment, "acme", model, "cap");
            r.generation = Some(2);
            r.experiment_seq = Some(1);
            r.baseline = Some(0.5);
            r.direction = Some(Direction::HigherIsBetter);
            if failed {
                r.run_id = Some(format!("job-{job}"));
                r.verdict = Some(Verdict::Failed);
                r.reason = Some("exit 1".into());
            } else {
                r.run_id = Some(format!("{job}#c0"));
                r.job_id = Some(job.into());
                r.candidate = Some("c0".into());
                r.verdict = Some(Verdict::Held);
                r.score = Some(0.5);
            }
            r
        };
        let state: Arc<Mutex<State>> = Arc::default();
        state.lock().unwrap().rows.push(row("A", "1", false));
        let st = Arc::clone(&state);
        let mock = Mock::start(Arc::new(move |m, path, b, _base| {
            let mut s = st.lock().unwrap();
            let (route, model) = path.split_once("?model=").unwrap_or((path, ""));
            match (m, route) {
                ("op:POST", "/v1/projects/acme/train") => {
                    s.ids.push(rid_of(b));
                    let id = format!("{}", 3001 + s.posts.len());
                    s.posts.push(path.to_string());
                    // Every sweep for B also grows A's ledger (another loop runs on A).
                    let a = row("A", &format!("9{id}"), false);
                    s.rows.push(a);
                    s.landing.push((model.to_string(), id.clone()));
                    let name = format!("acme-{}", model.to_lowercase());
                    json(
                        200,
                        &format!(
                            r#"{{"ok":true,"jobs":[{{"job_id":"{id}","name":"{name}"}}],"refused":[]}}"#
                        ),
                    )
                }
                ("op:GET", r) if r.starts_with("/v1/train/jobs/") => json(
                    200,
                    r#"{"status":"succeeded","stages":{"submitted":1000,"ended":6000},"stdout_tail":""}"#,
                ),
                ("op:GET", "/v1/projects/acme/experiments") => {
                    s.reads.push(path.to_string());
                    let shown: Vec<String> = s
                        .rows
                        .iter()
                        .filter(|r| model.is_empty() || r.model == model)
                        .map(LedgerRow::to_json)
                        .collect();
                    // The job's row lands after this read.
                    for (m, id) in std::mem::take(&mut s.landing) {
                        let r = row(if m.is_empty() { "A" } else { &m }, &id, m.is_empty());
                        s.rows.push(r);
                    }
                    json(200, &format!("[{}]", shown.join(",")))
                }
                ("op:GET", "/v1/projects/acme") => json(200, r#"{"generation":2}"#),
                _ => json(404, "{}"),
            }
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let args = [
            "train",
            "acme",
            "--model",
            "B",
            "--loop",
            "--no-sync",
            "--pause",
            "5",
            "--follow",
            "--max",
            "2",
        ];
        let (ok, text, err) = cli(&args, &env);
        assert!(ok, "{err}");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 7, "{text}");
        assert_eq!(lines[0], "acme: sweep 1 started: 3001", "{text}");
        assert_eq!(lines[1], "3001 acme-b: succeeded +5s", "{text}");
        assert!(
            lines[2].starts_with("acme: sweep 1 done: 1 rows (1 held); champion gen 2"),
            "{text}"
        );
        assert_eq!(lines[3], "acme: next sweep in 5s", "{text}");
        assert_eq!(lines[4], "acme: sweep 2 started: 3002", "{text}");
        assert_eq!(lines[5], "3002 acme-b: succeeded +5s", "{text}");
        assert!(
            lines[6].starts_with("acme: sweep 2 done: 1 rows (1 held); champion gen 2"),
            "{text}"
        );
        let seen = state.lock().unwrap();
        assert_eq!(seen.posts, ["/v1/projects/acme/train?model=B"; 2]);
        // `--max 2`: two sweeps, two distinct request_ids.
        assert_eq!(seen.ids.len(), 2);
        assert_ne!(seen.ids[0], seen.ids[1]);
        // B's ledger is read (twice per sweep: before and after the row landed).
        assert_eq!(seen.reads, ["/v1/projects/acme/experiments?model=B"; 4]);
        drop(seen);

        // A single-model project: the job fails (a `job-<id>` row); --json: one summary object.
        let args = [
            "train",
            "acme",
            "--loop",
            "--no-sync",
            "--pause",
            "5",
            "--max",
            "1",
            "--json",
        ];
        let (ok, out, err) = cli(&args, &env);
        assert!(ok, "{err}");
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 1, "{out}");
        let v = parse(lines[0]).unwrap();
        assert_eq!(n(get(&v, "sweep")), 1.0);
        assert_eq!(s(&arr(get(&v, "jobs"))[0]), "3003", "{out}");
        assert_eq!(n(get(get(&v, "verdicts"), "failed")), 1.0, "{out}");
    }

    /// `train --follow`: each job's events streamed as its status grows over polls (node,
    /// stages with +seconds since submit, eval lines, the final status), each printed once and
    /// in order; a job stops being polled once it ended; presigned URLs are redacted.
    #[test]
    fn train_follow_streams_each_jobs_events_once() {
        const PACKED: &str = r#"{"ok":true,"jobs":[{"job_id":"2001","name":"toy-pack3","candidates":[{"name":"toy-c0"},{"name":"toy-c13-moe"}]},{"job_id":"2002","name":"toy-c1-moe"}],"refused":[],"follow":"watt-rl runs toy --model Gen"}"#;
        // Job 2001's status over successive polls (the last repeats); 2002 fails on poll 2.
        const J1: [&str; 4] = [
            r#"{"id":"2001","status":"queued","node":null,"stages":{"submitted":1000},"stdout_tail":""}"#,
            r#"{"id":"2001","status":"running","node":"mini-2","stages":{"submitted":1000,"node_assigned":4000,"prep_started":6000},"stdout_tail":"[dataset] prep"}"#,
            r#"{"id":"2001","status":"running","node":"mini-2","stages":{"submitted":1000,"node_assigned":4000,"prep_started":6000,"train_started":20000,"train_done":80000},"stdout_tail":"[dataset] prep\n[train] epoch 1\n[eval] toy-c0 auc=0.71\n[eval] toy-c13-moe auc=0.74"}"#,
            r#"{"id":"2001","status":"succeeded","node":"mini-2","exit_code":0,"stages":{"submitted":1000,"node_assigned":4000,"prep_started":6000,"train_started":20000,"train_done":80000,"ended":91000},"stdout_tail":"[eval] toy-c0 auc=0.71\n[eval] toy-c13-moe auc=0.74"}"#,
        ];
        const J2: [&str; 2] = [
            r#"{"id":"2002","status":"running","node":"mini-3","stages":{"submitted":1000,"node_assigned":2000},"stdout_tail":""}"#,
            r#"{"id":"2002","status":"failed","node":"mini-3","exit_code":1,"error":"fetch https://r2.example/x?X-Amz-Signature=deadbeef failed","stages":{"submitted":1000,"node_assigned":2000,"ended":9000},"stdout_tail":""}"#,
        ];
        let polls: Arc<Mutex<std::collections::BTreeMap<String, usize>>> = Arc::default();
        let seen = Arc::clone(&polls);
        let mock = Mock::start(Arc::new(move |m, path, _b, _base| {
            if path == "/v1/projects/toy/train?model=Gen" && m == "op:POST" {
                return json(200, PACKED);
            }
            let Some(id) = path.strip_prefix("/v1/train/jobs/") else {
                return json(404, "{}");
            };
            let mut p = seen.lock().unwrap();
            let n = p.entry(id.to_string()).or_default();
            let at = *n;
            *n += 1;
            match id {
                "2001" => json(200, J1[at.min(J1.len() - 1)]),
                "2002" => json(200, J2[at.min(J2.len() - 1)]),
                _ => json(404, "{}"),
            }
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let args = ["train", "toy", "--model", "Gen", "--follow", "--pause", "1"];
        let (ok, text, err) = cli(&args, &env);
        assert!(ok, "{err}");
        let events: Vec<&str> = text
            .lines()
            .skip_while(|l| !l.starts_with("follow: "))
            .skip(1)
            .collect();
        assert_eq!(
            events,
            [
                "2002 toy-c1-moe: node mini-3 +1s",
                "2001 toy-pack3: node mini-2 +3s",
                "2001 toy-pack3: prep_started +5s",
                "2002 toy-c1-moe: failed: fetch https://r2.example/x?<redacted> failed +8s",
                "2001 toy-pack3: train_started +19s",
                "2001 toy-pack3: train_done +79s",
                "2001 toy-c0: [eval] toy-c0 auc=0.71",
                "2001 toy-c13-moe: [eval] toy-c13-moe auc=0.74",
                "2001 toy-pack3: succeeded +90s",
            ],
            "{text}"
        );
        // Each job stops being polled once it ended.
        let p = polls.lock().unwrap().clone();
        assert_eq!((p["2001"], p["2002"]), (4, 2), "{p:?}");
        drop(p);
        // --json: the reply, then one object per event.
        polls.lock().unwrap().clear();
        let mut jargs = args.to_vec();
        jargs.push("--json");
        let (ok, out, err) = cli(&jargs, &env);
        assert!(ok, "{err}");
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines[0], PACKED);
        assert_eq!(lines.len(), 10, "{out}");
        let last = parse(lines[9]).unwrap();
        assert_eq!(s(get(&last, "job")), "2001");
        assert_eq!(s(get(&last, "name")), "toy-pack3");
        assert_eq!(s(get(&last, "kind")), "status");
        assert_eq!(s(get(&last, "text")), "succeeded");
        assert_eq!(n(get(&last, "t")), 90.0);
    }

    #[test]
    fn try_trains_on_an_edited_spec_that_never_promotes() {
        let base = spec();
        let served = base.to_json();
        let seen: Arc<Mutex<Vec<(String, String, String)>>> = Arc::default();
        let log = Arc::clone(&seen);
        let mock = Mock::start(Arc::new(move |m, path, body, _base| {
            log.lock().unwrap().push((
                m.to_string(),
                path.to_string(),
                String::from_utf8_lossy(body).into_owned(),
            ));
            match (m, path) {
                (m, "/v1/projects/toy/spec") if m.ends_with(":GET") => json(200, &served),
                ("op:POST", "/v1/rl/specs") => json(200, "{\"ok\":true}"),
                ("op:POST", p) if p.starts_with("/v1/projects/toy/train?model=Gen&spec=") => {
                    json(200, TRAIN_REPLY)
                }
                (m, _) if m.ends_with(":POST") => {
                    json(403, "{\"error\":\"operator key required\"}")
                }
                _ => json(404, "{}"),
            }
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let q = "occurs(JobBooked).within(2d).at(Inbound)";
        let edit = format!("alert={q}");
        let (ok, out, err) = cli(&["try", "toy", "--outcome", &edit, "--json"], &env);
        assert!(ok, "{err}");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 3, "{reqs:?}");
        // The stored spec is the served one with only that query replaced; the sweep is
        // labelled by its version id.
        let stored = ProjectSpec::from_json(&reqs[1].2).unwrap();
        let mut want = base.clone();
        want.outcomes[0].query = stored.outcomes[0].query.clone();
        assert_eq!(stored, want);
        assert!(
            stored.outcomes[0].query.contains("2d"),
            "{}",
            stored.outcomes[0].query
        );
        let id = stored.version_id();
        assert_eq!(
            reqs[2].1,
            format!("/v1/projects/toy/train?model=Gen&spec={id}")
        );
        let v = parse(&out).unwrap();
        assert_eq!(s(get(&v, "spec")), id);
        let d = &arr(get(&v, "diff"))[0];
        assert_eq!(s(get(d, "head")), "alert");
        assert_eq!(s(get(d, "old")), base.outcomes[0].query);
        assert_eq!(
            s(get(&arr(get(get(&v, "reply"), "jobs"))[0], "job_id")),
            "1001"
        );
        // Text: the diff, the jobs, the note.
        let (ok, text, err) = cli(
            &[
                "try",
                "toy",
                "--reward",
                "reply=occurs(JobBooked).within(2h)",
            ],
            &env,
        );
        assert!(ok, "{err}");
        assert!(
            text.contains("reply (reward): occurs(JobBooked).within(1d) -> ")
                && text.contains("1001")
                && text.contains("follow: watt-rl runs toy --model Gen")
                && text.contains("never promote")
                && text.contains("change the project code and sync"),
            "{text}"
        );
        // Unknown heads list the valid ones; a bad query fails the spec-time check; neither
        // stores a spec.
        seen.lock().unwrap().clear();
        let (ok, _, err) = cli(&["try", "toy", "--outcome", &format!("nope={q}")], &env);
        assert!(
            !ok && err.contains("no outcome `nope` in toy (outcomes: alert)"),
            "{err}"
        );
        let (ok, _, err) = cli(&["try", "toy", "--reward", &format!("alert={q}")], &env);
        assert!(!ok && err.contains("(acts: reply)"), "{err}");
        let (ok, _, err) = cli(
            &["try", "toy", "--outcome", "alert=occurs(Nope).within(1d)"],
            &env,
        );
        assert!(!ok && err.contains("Nope"), "{err}");
        assert!(
            seen.lock().unwrap().iter().all(|r| r.0.ends_with(":GET")),
            "no spec stored on a bad edit"
        );
        // Operator rights are required.
        let (ok, _, err) = cli(
            &["try", "toy", "--outcome", &edit],
            &[
                ("WATT_BASE_URL", mock.base.as_str()),
                ("WATT_API_KEY", "tok"),
            ],
        );
        assert!(
            !ok && err.contains("try: this key lacks ml_operator"),
            "{err}"
        );
    }

    /// A mock Mission Control for `try`: serves the spec, stores specs and starts sweeps with
    /// the operator key `op`, and logs every request `(method, path, body)`.
    /// Requests a mock saw: `(method, path, body)`.
    type Seen = Arc<Mutex<Vec<(String, String, String)>>>;

    fn try_mock(served: String) -> (Mock, Seen) {
        let seen: Seen = Arc::default();
        let log = Arc::clone(&seen);
        let mock = Mock::start(Arc::new(move |m, path, body, _base| {
            log.lock().unwrap().push((
                m.to_string(),
                path.to_string(),
                String::from_utf8_lossy(body).into_owned(),
            ));
            match (m, path) {
                (m, "/v1/projects/toy/spec") if m.ends_with(":GET") => json(200, &served),
                ("op:POST", "/v1/rl/specs") => json(200, "{\"ok\":true}"),
                ("op:POST", p) if p.starts_with("/v1/projects/toy/train?model=Gen&spec=") => {
                    json(200, TRAIN_REPLY)
                }
                _ => json(404, "{}"),
            }
        }));
        (mock, seen)
    }

    #[test]
    fn try_combines_curriculum_latency_and_head_edits() {
        let base = spec();
        let (mock, seen) = try_mock(base.to_json());
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let month = "value(amount).sum().over(30d)";
        let (ok, out, err) = cli(
            &[
                "try",
                "toy",
                "--curriculum",
                "difficulty=2.5,1,4",
                "--latency-us",
                "500",
                "--add-outcome",
                &format!("spend={month}"),
                "--quantiles",
                "0.1,0.5,0.9",
                "--outcome",
                "alert=occurs(JobBooked).within(2d).at(Inbound)",
                "--json",
            ],
            &env,
        );
        assert!(ok, "{err}");
        let reqs = seen.lock().unwrap().clone();
        assert_eq!(reqs.len(), 3, "{reqs:?}");
        let stored = ProjectSpec::from_json(&reqs[1].2).unwrap();
        let mut want = base.clone();
        let sim = want.simulator.as_mut().unwrap();
        (sim.curriculum[0].center, sim.curriculum[0].hi) = (2.5, 4.0);
        want.latency_us = Some(500);
        want.outcomes[0].query = stored.outcomes[0].query.clone();
        want.outcomes.push(OutcomeDef {
            name: "spend".into(),
            query: stored.outcomes[1].query.clone(),
            quantiles: vec![0.1, 0.5, 0.9],
            live: None,
            scope: None,
        });
        assert_eq!(stored, want);
        assert_eq!(
            reqs[2].1,
            format!(
                "/v1/projects/toy/train?model=Gen&spec={}",
                stored.version_id()
            )
        );
        // The diff, in command-line order.
        let v = parse(&out).unwrap();
        let diff = arr(get(&v, "diff"));
        let kinds: Vec<&str> = diff.iter().map(|d| s(get(d, "kind"))).collect();
        assert_eq!(kinds, ["curriculum", "latency", "add_outcome", "outcome"]);
        assert_eq!(s(get(&diff[0], "old")), "2,1,3");
        assert_eq!(s(get(&diff[0], "new")), "2.5,1,4");
        assert_eq!(s(get(&diff[1], "old")), "1000000");
        assert_eq!(*get(&diff[2], "old"), Value::Null);
        assert!(s(get(&diff[2], "new")).ends_with("quantiles 0.1,0.5,0.9"));
        // Dropping a head; the text diff shows it.
        let (ok, text, err) = cli(&["try", "toy", "--drop-head", "alert"], &env);
        assert!(ok, "{err}");
        assert!(
            text.contains("alert (drop_head): occurs(JobBooked).within(7d).at(Inbound) -> -"),
            "{text}"
        );
        let stored = ProjectSpec::from_json(&seen.lock().unwrap().last().unwrap().2);
        assert!(
            stored.is_err(),
            "the last request is the sweep, not the spec"
        );
        // Every edit is checked as the spec build checks it, and nothing is stored on a bad one.
        seen.lock().unwrap().clear();
        for (args, want) in [
            (
                vec!["--curriculum", "speed=1,0,2"],
                "no curriculum parameter `speed` in toy (parameters: difficulty)",
            ),
            (
                vec!["--curriculum", "difficulty=5,1,4"],
                "lo <= center <= hi",
            ),
            (vec!["--curriculum", "difficulty=1,2"], "name=center,lo,hi"),
            (vec!["--latency-us", "1000000"], "latency_us: unchanged"),
            (vec!["--latency-us", "0"], "positive integer"),
            (
                vec![
                    "--add-outcome",
                    "bad=occurs(JobBooked).within(1d)",
                    "--quantiles",
                    "0.5",
                ],
                "quantiles need a number outcome",
            ),
            (vec!["--quantiles", "0.5"], "exactly one --add-outcome"),
            (
                vec!["--add-outcome", "reply=occurs(JobBooked).within(1d)"],
                "`reply` is already a head of toy",
            ),
            (
                vec!["--drop-head", "nope"],
                "no head `nope` in toy (heads: alert, reply)",
            ),
            // The simulator needs an act.
            (vec!["--drop-head", "reply"], "a simulator responds to acts"),
        ] {
            let mut a = vec!["try", "toy"];
            a.extend(args);
            let (ok, _, err) = cli(&a, &env);
            assert!(!ok && err.contains(want), "{a:?}: {err}");
        }
        assert!(
            seen.lock().unwrap().iter().all(|r| r.0.ends_with(":GET")),
            "no spec stored on a bad edit"
        );
    }

    #[test]
    fn plan_prints_the_ranked_candidates() {
        use watt_rl_sdk::planner::{base_job, plan, plan_to_json};
        use watt_rl_sdk::wire::{ArtifactKind, ArtifactRef, DatasetEvent};
        let art = |kind| ArtifactRef {
            bucket: None,
            key: format!("blobs/sha256/{}", "a".repeat(64)),
            sha256: "a".repeat(64),
            bytes: 10,
            kind,
        };
        let ds = DatasetEvent {
            schema: 1,
            ts_ms: 1,
            project: "toy".into(),
            model: "Gen".into(),
            version_id: "0123456789abcdef".into(),
            manifest_url: "r2://toy/datasets/0123456789abcdef/manifest.json".into(),
            manifest: art(ArtifactKind::Dataset),
            lockbox_version_id: "gen@0123abcd".into(),
            lockbox: art(ArtifactKind::Lockbox),
            n_records: 90_433,
            n_train: 70_000,
            n_val: 10_433,
            n_lockbox: 10_000,
            val_from_ms: 5,
            n_entities: 4_000,
            heads: vec!["alert".into()],
            obs_dim: 3,
            emb_dim: 0,
            schema_hash: "00ff".into(),
            first_ts_ms: 0,
            last_ts_ms: 9,
            capability_manifest: None,
            spec_version: None,
            spec_ref: None,
        };
        let mut planned = plan(&base_job(&ds, None), &[], Some(&ds));
        assert!(planned.len() >= 2, "{}", planned.len());
        planned[0].propensity = Some(0.75);
        let body = plan_to_json(&planned);
        let served = body.clone();
        let mock = Mock::start(Arc::new(move |_m, path, _b, _base| match path {
            "/v1/projects/toy/plan?model=Gen" => json(200, &served),
            "/v1/projects/empty/plan" => json(200, "[]"),
            _ => json(404, "{}"),
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "tok"),
        ];
        let (ok, out, err) = cli(&["plan", "toy", "--model", "Gen", "--json"], &env);
        assert!(ok, "{err}");
        assert_eq!(out.trim(), body);
        let (ok, text, err) = cli(&["plan", "toy", "--model", "Gen"], &env);
        assert!(ok, "{err}");
        println!("$ watt-rl plan toy --model Gen\n{text}");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0].split_whitespace().collect::<Vec<_>>(),
            [
                "rank",
                "feature",
                "arch",
                "hidden",
                "layers",
                "p_beat",
                "expected_elo_gain",
                "gpu_minutes",
                "score",
                "propensity",
                "name"
            ]
        );
        assert_eq!(lines.len(), planned.len() + 1, "{text}");
        let first: Vec<&str> = lines[1].split_whitespace().collect();
        let f = &planned[0].features;
        assert_eq!(first[0], "1");
        assert_eq!(first[2], f.arch.as_deref().unwrap_or("-"));
        assert_eq!(first[9], "0.75");
        assert_eq!(first[10], planned[0].job.name);
        let feature = |p: &watt_rl_sdk::planner::PlannedJob| {
            watt_rl_sdk::planner::Feature::of(&p.job).map_or("top", |f| f.suffix())
        };
        for (line, p) in lines[1..].iter().zip(&planned) {
            assert_eq!(line.split_whitespace().nth(1), Some(feature(p)), "{line}");
        }
        let (ok, text, _) = cli(&["plan", "empty"], &env);
        assert!(ok && text.starts_with("no candidates"), "{text}");
        let (ok, _, err) = cli(&["plan", "gone"], &env);
        assert!(!ok && err.contains("HTTP 404"), "{err}");
    }

    /// Two promoted generations of `alert` (the second on a new lockbox) and one of `reply`.
    fn elo_rows() -> Vec<watt_rl_sdk::wire::LedgerRow> {
        use watt_rl_sdk::wire::{Direction, LedgerKind, LedgerRow, Verdict};
        let row = |seq: u64, cap: &str, gen: u64, score: f64, lockbox: &str, arch: &str| {
            let mut r = LedgerRow::new(LedgerKind::Experiment, "toy", "Gen", cap);
            r.experiment_seq = Some(seq);
            r.run_id = Some(format!("run-{seq}"));
            r.generation = Some(gen);
            r.verdict = Some(Verdict::Promoted);
            r.score = Some(score);
            r.baseline = Some(0.5);
            r.direction = Some(Direction::HigherIsBetter);
            r.lockbox = Some(lockbox.into());
            r.arch = Some(arch.into());
            r.ts_ms = 1_764_547_200_000 + i64::try_from(seq).unwrap() * 3_600_000;
            r
        };
        vec![
            row(1, "alert", 1, 0.70, "toy/alert@0001", "mingru"),
            row(2, "alert", 2, 0.75, "toy/alert@0002", "deltanet"),
            row(3, "reply", 2, 0.60, "toy/reply@0001", "deltanet"),
        ]
    }

    #[test]
    fn elo_prints_the_generation_chain_from_mc_or_the_ledger() {
        use watt_rl_sdk::wire::elo_history;
        let rows = elo_rows();
        let hist = elo_history("toy", "Gen", &rows).to_json();
        let ledger = format!(
            "[{}]",
            rows.iter()
                .map(|r| r.to_json())
                .collect::<Vec<_>>()
                .join(",")
        );
        let h = hist.clone();
        let mock = Mock::start(Arc::new(move |_m, path, _b, _base| match path {
            "/v1/projects/toy/elo?model=Gen" => json(200, &h),
            _ => json(404, "{}"),
        }));
        // An older Mission Control: no /elo route, only the ledger.
        let old_mc = Mock::start(Arc::new(move |_m, path, _b, _base| {
            if path.starts_with("/v1/projects/toy/experiments") {
                json(200, &ledger)
            } else {
                json(404, "{}")
            }
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "tok"),
        ];
        let (ok, out, err) = cli(&["elo", "toy", "--model", "Gen", "--json"], &env);
        assert!(ok, "{err}");
        assert_eq!(out.trim(), hist);
        let (ok, text, err) = cli(&["elo", "toy", "--model", "Gen"], &env);
        assert!(ok, "{err}");
        println!("$ watt-rl elo toy --model Gen\n{text}");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "toy / Gen");
        assert_eq!(
            lines[1].split_whitespace().collect::<Vec<_>>(),
            ["generation", "ts", "arch", "elo", "alert", "reply"]
        );
        assert!(
            lines[2].starts_with("1 ") && lines[2].contains("mingru") && lines[2].ends_with('-'),
            "{text}"
        );
        assert!(
            lines[3].starts_with("2 ") && lines[3].contains("deltanet"),
            "{text}"
        );
        assert!(
            text.contains("lockbox_upgraded: alert: lockbox toy/alert@0001 -> toy/alert@0002 (no rebaseline: not linked)"),
            "{text}"
        );
        assert!(text.contains("capability_added: reply added at "), "{text}");
        assert!(
            text.contains("arch_changed: arch mingru -> deltanet"),
            "{text}"
        );
        assert!(text.contains("chain alert: elo "), "{text}");
        // No /elo route: the same history, computed from the ledger (a note on stderr, not
        // with --json).
        let env = [
            ("WATT_BASE_URL", old_mc.base.as_str()),
            ("WATT_API_KEY", "tok"),
        ];
        let (ok, out, err) = cli(&["elo", "toy", "--json"], &env);
        assert!(ok && err.is_empty(), "{err}");
        assert_eq!(out.trim(), hist);
        let (ok, _, err) = cli(&["elo", "toy"], &env);
        assert!(ok && err.contains("computed from the ledger"), "{err}");
    }

    #[test]
    fn live_prints_the_latest_observation() {
        use watt_rl_sdk::wire::{
            CapabilityMode, CapabilityPulse, Direction, DriftPulse, HealthCheck, HealthStatus,
            LiveObservation, RuntimeMetric, RuntimeReport,
        };
        let obs = LiveObservation {
            since_ms: Some(1_764_547_200_000),
            capabilities: vec![CapabilityPulse {
                id: "alert".into(),
                mode: CapabilityMode::Shadow,
                armed: false,
                recent_proposals: 12,
                outcome_count: 40,
                mean_reward: Some(0.25),
                reward_lcb: Some(0.1),
                arm_ready: false,
                last_proposed_ms: 0,
                last_proposal: None,
            }],
            runtime: Some(RuntimeReport {
                sdk_version: "0.9.6".into(),
                loaded: true,
                champion_generation: 7,
                schema_hash: "0x00aa".into(),
                obs_dim: 3,
                total_steps: 1234,
                active_entities: 56,
                reloads: 2,
                val_score: Some(0.71),
                drift: Some(DriftPulse {
                    samples_observed: 1000,
                    nan_or_inf_slots: 0,
                    dropout_slots: 1,
                    unexpected_active_slots: 0,
                    sigma_drift_slots: 0,
                    max_z_score: 3.2,
                    worst_slot: 2,
                    tripped_mask: 0,
                    alarm: false,
                }),
                reward_join: None,
            }),
            model_card: None,
            recent_decisions: Vec::new(),
            metrics: vec![RuntimeMetric {
                key: "mind.p99_us".into(),
                label: "p99 latency".into(),
                value: 410.0,
                prev_value: Some(395.0),
                unit: "us".into(),
                direction: Direction::LowerIsBetter,
                primary: true,
                regime: None,
            }],
            checks: vec![HealthCheck {
                name: "mind.drift".into(),
                status: HealthStatus::Ok,
                detail: "no slot tripped".into(),
            }],
        };
        obs.validate().unwrap();
        let body = obs.to_json();
        let served = body.clone();
        let mock = Mock::start(Arc::new(move |_m, path, _b, _base| match path {
            "/v1/projects/toy/live" => json(200, &served),
            _ => json(404, "{}"),
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "tok"),
        ];
        let (ok, out, err) = cli(&["live", "toy", "--json"], &env);
        assert!(ok, "{err}");
        assert_eq!(out.trim(), body);
        let (ok, text, err) = cli(&["live", "toy"], &env);
        assert!(ok, "{err}");
        println!("$ watt-rl live toy\n{text}");
        let lines: Vec<&str> = text.lines().collect();
        assert!(
            lines[0].starts_with("serving generation 7 (loaded), sdk 0.9.6")
                && lines[0].ends_with("(since 2025-12-01 00:00)"),
            "{text}"
        );
        assert!(
            lines[1].starts_with("drift: ok; 1000 samples, max z 3.2 (slot 2)"),
            "{text}"
        );
        assert_eq!(lines[2], "capabilities:");
        assert!(lines[4].trim_start().starts_with("alert") && lines[4].contains("shadow"));
        assert!(
            text.contains("metrics:") && text.contains("mind.p99_us  410"),
            "{text}"
        );
        assert!(text.contains("lower_is_better"), "{text}");
        assert!(
            text.contains("checks:") && text.contains("no slot tripped"),
            "{text}"
        );
        let (ok, _, err) = cli(&["live", "gone"], &env);
        assert!(
            !ok && err.contains("gone: no live observation yet"),
            "{err}"
        );
    }

    #[test]
    fn planner_reads_and_flips_and_train_shows_the_shadow() {
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let log = Arc::clone(&seen);
        let mock = Mock::start(Arc::new(move |m, path, body, _base| match (m, path) {
            (m, "/v1/projects/toy/planner?model=Gen") if m.ends_with(":GET") => {
                json(200, "{\"ok\":true,\"ranker\":\"heuristic\"}")
            }
            ("op:POST", "/v1/projects/toy/planner") => {
                log.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(body).into_owned());
                json(200, "{\"ok\":true,\"ranker\":\"meta\"}")
            }
            (m, _) if m.ends_with(":POST") => json(403, "{\"error\":\"operator\"}"),
            ("op:GET", "/v1/projects/toy/train?model=Gen") => json(404, "{}"),
            _ => json(404, "{}"),
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let (ok, out, err) = cli(&["planner", "toy", "--model", "Gen", "--json"], &env);
        assert!(ok && out.contains("heuristic"), "{err}");
        let (ok, _, err) = cli(
            &[
                "planner",
                "toy",
                "--model",
                "Gen",
                "--use",
                "meta",
                "--reason",
                "gate green",
            ],
            &env,
        );
        assert!(ok, "{err}");
        assert_eq!(
            seen.lock().unwrap()[0],
            "{\"model\":\"Gen\",\"ranker\":\"meta\",\"reason\":\"gate green\"}"
        );
        let (ok, _, err) = cli(&["planner", "toy", "--model", "Gen", "--use", "meta"], &env);
        assert!(!ok && err.contains("--reason"), "{err}");
        let (ok, _, err) = cli(
            &[
                "planner", "toy", "--model", "Gen", "--use", "best", "--reason", "x",
            ],
            &env,
        );
        assert!(!ok && err.contains("meta|heuristic"), "{err}");
        let plain = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "tok"),
        ];
        let (ok, _, err) = cli(
            &[
                "planner", "toy", "--model", "Gen", "--use", "meta", "--reason", "x",
            ],
            &plain,
        );
        assert!(!ok && err.contains("lacks ml_operator"), "{err}");
        // train's text shows the shadow line and the gate.
        let reply = r#"{"ok":true,"jobs":[],"refused":[],"try":null,"follow":"watt-rl runs toy --model Gen","meta_shadow":{"champion_generation":1,"heuristic_pick":"toy-c0","meta_pick":"toy-c13-moe","agree":false,"meta_beats_heuristic":false,"gate":[{"head":"promoted","meta":0.7,"heuristic":0.74,"beat":false,"reason":null},{"head":"next_config","meta":null,"heuristic":null,"beat":false,"reason":"not judged"}],"meta_scores":[]}}"#;
        let train = Mock::start(Arc::new(move |m, path, _b, _base| {
            if m == "op:POST" && path == "/v1/projects/toy/train?model=Gen" {
                json(200, reply)
            } else {
                json(404, "{}")
            }
        }));
        let env = [
            ("WATT_BASE_URL", train.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let (ok, text, err) = cli(&["train", "toy", "--model", "Gen"], &env);
        assert!(ok, "{err}");
        assert!(text.contains("heuristic picks toy-c0, Meta picks toy-c13-moe (agree: false); Meta beats heuristic: false"), "{text}");
        assert!(
            text.contains("promoted: meta 0.7000 vs heuristic 0.7400: no beat"),
            "{text}"
        );
        assert!(
            text.contains("next_config: meta - vs heuristic -: not judged"),
            "{text}"
        );
    }

    #[test]
    fn spec_check_and_push_parse_once_and_note_a_missing_stamp() {
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let log = Arc::clone(&seen);
        let mock = Mock::start(Arc::new(move |m, path, body, _base| {
            if m == "op:POST" && path == "/v1/rl/specs" {
                log.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(body).into_owned());
                json(200, "{\"ok\":true}")
            } else {
                json(404, "{}")
            }
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let dir = fixture("spec_push");
        let file = dir.join("spec.json");
        let file = file.to_str().unwrap();
        let (ok, out, err) = cli(&["spec", "check", file, "--json"], &env);
        assert!(ok, "{err}");
        let v = parse(out.trim()).unwrap();
        assert!(matches!(get(&v, "stamped"), Value::Bool(false)), "{out}");
        assert!(s(get(&v, "note")).contains("not published yet"), "{out}");
        let (ok, text, _) = cli(&["spec", "check", file], &env);
        assert!(ok && text.contains(": not checked"), "{text}");
        let (ok, out, err) = cli(&["spec", "push", file, "--json"], &env);
        assert!(ok, "{err}");
        let v = parse(out.trim()).unwrap();
        assert_eq!(s(get(&v, "pushed")), spec().version_id());
        assert!(matches!(
            get(get(&v, "trainer"), "stamped"),
            Value::Bool(false)
        ));
        let sent = seen.lock().unwrap().clone();
        assert_eq!(
            ProjectSpec::from_json(&sent[0]).unwrap().version_id(),
            spec().version_id()
        );
        let (ok, text, _) = cli(&["spec", "push", file], &env);
        assert!(ok && text.starts_with("pushed spec ") && text.contains("pushed unchecked"));
        std::fs::write(dir.join("bad.json"), "{\"schema\":1}").unwrap();
        let bad = dir.join("bad.json");
        let (ok, _, err) = cli(&["spec", "push", bad.to_str().unwrap()], &env);
        assert!(!ok && err.contains("watt-rl: spec: "), "{err}");
        assert_eq!(seen.lock().unwrap().len(), 2, "a bad spec is never pushed");
    }

    #[test]
    fn rollback_posts_a_validated_request() {
        use watt_rl_sdk::wire::RollbackRequest;
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let log = Arc::clone(&seen);
        let mock = Mock::start(Arc::new(move |m, path, body, _base| {
            if m == "op:POST" && path == "/v1/projects/toy/rollback" {
                log.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(body).into_owned());
                json(200, "{\"ok\":true}")
            } else {
                json(404, "{}")
            }
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let (ok, _, err) = cli(
            &[
                "rollback",
                "toy",
                "3",
                "--model",
                "Gen",
                "--reason",
                "gen 5 regressed",
                "--json",
            ],
            &env,
        );
        assert!(ok, "{err}");
        let sent = seen.lock().unwrap().clone();
        assert_eq!(
            RollbackRequest::from_json(&sent[0]).unwrap(),
            RollbackRequest::new("Gen", 3, "gen 5 regressed")
        );
        let (ok, _, err) = cli(&["rollback", "toy", "3", "--model", "Gen"], &env);
        assert!(!ok && err.contains("--reason"), "{err}");
        let (ok, _, err) = cli(&["rollback", "toy", "x"], &[]);
        assert!(!ok && err.contains("generation must be a number"));
    }

    #[test]
    fn sim_needs_a_simulator_and_a_cartridge() {
        let d = fixture("sim");
        let (_, spec) = paths(&d);
        let (ok, out, _) = cli(&["sim", "--spec", &spec, "--json"], &[]);
        assert!(!ok && out.contains("--cartridge"), "{out}");
        let missing = d.join("nope.dylib").display().to_string();
        let (ok, out, err) = cli(
            &["sim", "--spec", &spec, "--cartridge", &missing, "--json"],
            &[],
        );
        assert!(
            !ok && out.contains("nope.dylib") && out.contains("\"error\"") && err.is_empty(),
            "{err}"
        );
        let mut no_sim = super::cli::spec();
        no_sim.simulator = None;
        let p = d.join("nosim.json");
        std::fs::write(&p, no_sim.to_json()).unwrap();
        let (ok, _, err) = cli(&["sim", "--spec", &p.display().to_string()], &[]);
        assert!(!ok && err.contains("declares no simulator"), "{err}");
    }

    #[test]
    fn sim_rollout_stats_per_episode() {
        use watt_rl_sdk::env::MultiActionEnv;
        use watt_rl_sdk::rng::Rng;
        /// Reward = action of head 0; ends after `len` steps.
        struct Toy {
            t: u32,
            len: u32,
        }
        impl MultiActionEnv for Toy {
            fn obs_dim(&self) -> usize {
                2
            }
            fn num_action_heads(&self) -> usize {
                1
            }
            fn reset(&mut self, _: &mut Rng, obs: &mut [f32]) {
                self.t = 0;
                obs.fill(0.0);
            }
            fn step(&mut self, a: &[i32], _: &mut Rng, _: &mut [f32]) -> (f32, bool, bool) {
                self.t += 1;
                (a[0] as f32, self.t >= self.len, false)
            }
        }
        let mut env = Toy { t: 0, len: 10 };
        let r = watt_client::sim::rollout(&mut env, &[2], 200, 1000, 7);
        assert_eq!(r.returns.len(), 200);
        assert_eq!(r.cut, 0);
        let s = r.stats();
        assert_eq!(s.mean_length, 10.0);
        assert!(
            (s.mean - 5.0).abs() < 0.6,
            "uniform over {{0,1}} x 10 steps: {}",
            s.mean
        );
        assert!(s.min <= s.p50 && s.p50 <= s.max && s.std > 0.0);
        assert_eq!(
            watt_client::sim::rollout(&mut env, &[2], 200, 1000, 7),
            r,
            "seeded"
        );
        // Episodes longer than max_steps are cut.
        let cut = watt_client::sim::rollout(&mut Toy { t: 0, len: 50 }, &[2], 3, 5, 1);
        assert_eq!((cut.cut, cut.lengths[0]), (3, 5));
    }

    /// `data`'s spread names an injected 1e9 `amount` (and the act reward summing it) at the top
    /// of its extremes, with dominance ~1 and `extreme`; a clean tape has neither.
    #[test]
    fn data_spread_names_an_injected_outlier() {
        let spread = |d: &PathBuf| {
            let (tape, spec) = paths(d);
            let edit = "reply=value(amount).sum().within(1d)";
            let args = ["data", "--tape", &tape, "--spec", &spec, "--reward", edit];
            let (ok, out, err) = cli(&[&args[..], &["--json"]].concat(), &[]);
            assert!(ok, "{err}");
            let (ok, text, _) = cli(&args, &[]);
            assert!(ok && text.contains("dominance"), "{text}");
            let v = parse(&out).unwrap();
            let rows = arr(get(&v, "spread")).to_vec();
            let row = |name: &str| {
                rows.iter()
                    .find(|r| s(get(r, "name")) == name)
                    .unwrap()
                    .clone()
            };
            (row("amount"), row("reply"), rows, text)
        };
        // Record 101: entity 2 (`101 % 4 + 1`), an Outbound, ts base + 25 quarter-days + 1.
        let d = fixture_amounts("spread_bad", |i| {
            if i == 101 {
                1e9
            } else {
                0.003 * (i % 5) as f32
            }
        });
        let (amount, reply, _, text) = spread(&d);
        let top = &arr(get(&amount, "top"))[0];
        let tenant = f64::from(watt_rl_sdk::mind::tenant_id(2));
        let ts = (1_764_547_200_000 + 25 * (DAY / 4) + 1) as f64;
        assert_eq!((n(get(top, "entity")), n(get(top, "ts_ms"))), (tenant, ts));
        assert!(n(get(top, "value")) > 9.9e8 && n(get(&amount, "n")) == 320.0);
        assert!(n(get(&amount, "dominance")) > 0.999, "{amount:?}");
        assert!(matches!(get(&amount, "extreme"), Value::Bool(true)));
        assert_eq!(s(get(&reply, "source")), "reward");
        assert!(n(get(&arr(get(&reply, "top"))[0], "value")) > 9.9e8);
        // 76 reward rows: p99 interpolates toward the spike, so no flag there; dominance shows it.
        assert!(n(get(&reply, "dominance")) > 0.999, "{reply:?}");
        assert!(
            text.contains("extreme: field amount") && !text.contains("extreme: reward"),
            "{text}"
        );
        let (amount, _, rows, text) = spread(&fixture("spread_clean"));
        assert!(n(get(&amount, "dominance")) < 0.01, "{amount:?}");
        assert!(
            rows.iter()
                .all(|r| matches!(get(r, "extreme"), Value::Bool(false))),
            "{rows:?}"
        );
        assert!(!text.contains("extreme:"), "{text}");
    }

    #[test]
    fn data_timeline_outcome_try_print_json_and_text() {
        let d = fixture("data");
        let (tape, spec) = paths(&d);
        let (ok, out, err) = cli(&["data", "--tape", &tape, "--spec", &spec, "--json"], &[]);
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        assert_eq!((n(get(&v, "events")), n(get(&v, "entities"))), (320.0, 4.0));
        let (ok, text, _) = cli(&["data", "--tape", &tape, "--spec", &spec], &[]);
        assert!(ok && text.contains("events: 320") && text.contains("per_kind:"));
        let (ok, out, err) = cli(
            &["timeline", "--tape", &tape, "--spec", &spec, "2", "--json"],
            &[],
        );
        assert!(ok, "{err}");
        let rows = parse(&out).unwrap();
        assert_eq!(arr(&rows).len(), 80);
        assert_eq!(s(get(&arr(&rows)[0], "ts")), "2025-12-01T00:00:00.001Z");
        let (ok, out, err) = cli(
            &[
                "outcome",
                "try",
                "--tape",
                &tape,
                "--spec",
                &spec,
                "occurs(JobBooked).within(1d)",
                "--json",
            ],
            &[],
        );
        assert!(ok, "{err}");
        assert!(n(get(&parse(&out).unwrap(), "labelled")) > 0.0);
        // Filters as the Rust builder writes them; the echo is the query as typed.
        let q = "occurs(JobBooked).where_(\"channel\", Channel::Sms).over(1d)";
        let (ok, out, err) = cli(
            &[
                "outcome", "try", "--tape", &tape, "--spec", &spec, q, "--json",
            ],
            &[],
        );
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        assert_eq!(get(&v, "query"), &Value::Str(q.into()));
        assert!(n(get(&v, "labelled")) > 0.0 && matches!(get(&v, "samples"), Value::Arr(_)));
        let (ok, _, err) = cli(
            &[
                "outcome",
                "try",
                "--tape",
                &tape,
                "--spec",
                &spec,
                "occurs(JobBooked).within(hours(1))",
            ],
            &[],
        );
        assert!(ok, "builder durations paste as written: {err}");
        // The spec-time check runs before labelling: typos and mistyped filters are errors
        // that list what is valid, never a silent constant label.
        let try_q = |q: &str| {
            cli(
                &["outcome", "try", "--tape", &tape, "--spec", &spec, q],
                &[],
            )
        };
        for (q, want) in [
            (
                "occurs(JobBokked).within(1d)",
                "unknown event kind `JobBokked` (kinds: `Inbound`, `Outbound`, `JobBooked`)",
            ),
            (
                "occurs(JobBooked).where_gt(nope, 1).within(1d)",
                "unknown field `nope` (fields: `amount`, `channel`)",
            ),
            (
                "occurs(JobBooked).where_gt(channel, 1).within(1d)",
                "`channel` is a category field",
            ),
            (
                "occurs(JobBooked).where_(amount, true).within(1d)",
                "`amount` is a number field",
            ),
        ] {
            let (ok, _, err) = try_q(q);
            assert!(!ok && err.contains(want), "{q}: {err}");
        }
        let (ok, text, err) =
            try_q("value(amount).on(JobBooked).sum().over(days(1)).quantiles(&[0.1, 0.9])");
        assert!(
            ok && text.contains("note: `.quantiles(..)` ignored"),
            "{text} {err}"
        );
        let (ok, _, err) = cli(&["timeline", "--tape", &tape, "--spec", &spec], &[]);
        assert!(
            !ok && err.contains("timeline needs an <entity> id or --list"),
            "{err}"
        );
        // timeline: --list, `name=id`, act choices by name.
        let (ok, out, _) = cli(
            &[
                "timeline", "--tape", &tape, "--spec", &spec, "--list", "--json",
            ],
            &[],
        );
        assert!(
            ok && out.starts_with("[{\"entity\":1,\"events\":80}"),
            "{out}"
        );
        let (ok, out, err) = cli(
            &[
                "timeline", "--tape", &tape, "--spec", &spec, "thread=2", "--json",
            ],
            &[],
        );
        assert!(
            ok && out.contains("\"choice\":\"Sms\"") || out.contains("\"choice\":\"Call\""),
            "{out} {err}"
        );
        // bench without a champion file.
        let (ok, out, err) = cli(
            &[
                "bench", "--spec", &spec, "--random", "--events", "50", "--json",
            ],
            &[],
        );
        assert!(ok && out.contains("\"champion\":\"random\""), "{out} {err}");
        // export: f32-precision numbers (integers stay integers).
        let (ok, out, _) = cli(
            &[
                "export", "--tape", &tape, "--spec", &spec, "--sample", "40", "--json",
            ],
            &[],
        );
        let mut amounts = out.split("\"amount\":").skip(1);
        assert!(
            ok && amounts.all(|r| r[..r.find(',').unwrap()].parse::<u8>().is_ok()),
            "{out}"
        );
    }

    /// `tape filter --json` on the fixture tape (plus a second shard repeating its first 10
    /// records): the result, and the output's `data`.
    fn filter(tape: &str, spec: &str, out: &str, ops: &[&str]) -> (Value, Value) {
        let mut a = vec![
            "tape", "filter", "--tape", tape, "--spec", spec, "--out", out,
        ];
        a.extend_from_slice(ops);
        a.push("--json");
        let (ok, res, err) = cli(&a, &[]);
        assert!(ok, "{ops:?}: {err}{res}");
        let spec_out = format!("{out}/spec.json");
        let (ok, data, err) = cli(&["data", "--tape", out, "--spec", &spec_out, "--json"], &[]);
        assert!(ok, "{err}");
        (parse(&res).unwrap(), parse(&data).unwrap())
    }

    /// The one step of a filter result: `(in, kept, dropped)`.
    fn step(v: &Value, name: &str) -> (f64, f64, f64) {
        let st = arr(get(v, "steps"));
        let st = st.iter().find(|x| s(get(x, "step")) == name).unwrap();
        (n(get(st, "in")), n(get(st, "kept")), n(get(st, "dropped")))
    }

    /// `tape map` into `out`: its JSON report, and the output's records decoded by
    /// `export --all --format jsonl` (spec from the output).
    fn map(tape: &str, spec: &str, out: &str, ops: &[&str]) -> (Value, Vec<Value>) {
        let mut a = vec!["tape", "map", "--tape", tape, "--spec", spec, "--out", out];
        a.extend_from_slice(ops);
        a.push("--json");
        let (ok, res, err) = cli(&a, &[]);
        assert!(ok, "{ops:?}: {err}{res}");
        (
            parse(&res).unwrap(),
            exported(out, &format!("{out}/spec.json")),
        )
    }

    /// Every record of a tape, decoded (`export --all --format jsonl`).
    fn exported(tape: &str, spec: &str) -> Vec<Value> {
        let (ok, out, err) = cli(
            &[
                "export", "--tape", tape, "--spec", spec, "--all", "--format", "jsonl",
            ],
            &[],
        );
        assert!(ok, "{err}");
        out.lines().skip(1).map(|l| parse(l).unwrap()).collect()
    }

    /// `(touched, changed)` of op `i` of a `tape map` report.
    fn op(v: &Value, i: usize) -> (f64, f64) {
        let o = &arr(get(v, "ops"))[i];
        (n(get(o, "touched")), n(get(o, "changed")))
    }

    fn field_n(r: &Value, f: &str) -> f64 {
        n(get(get(r, "fields"), f))
    }

    #[test]
    fn tape_map_rewrites_values_per_op_and_relabels() {
        let d = fixture("tape_map");
        let (tape, spec) = paths(&d);
        let src = exported(&tape, &spec);
        assert_eq!(src.len(), 320);
        let amount = |r: &Value| field_n(r, "amount");
        let out = |tag: &str| d.join(tag).display().to_string();
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-4 * b.abs().max(1.0);
        let zeros = src.iter().filter(|r| amount(r) == 0.0).count() as f64;
        let sixes = src.iter().filter(|r| amount(r) == 6.0).count() as f64;

        // --clamp: every value in range; only the ones outside changed.
        let (v, rows) = map(&tape, &spec, &out("clamp"), &["--clamp", "amount=1,5"]);
        assert_eq!(op(&v, 0), (320.0, zeros + sixes));
        assert_eq!(n(get(&v, "records")), 320.0);
        for (a, b) in src.iter().zip(&rows) {
            assert!(close(amount(b), amount(a).clamp(1.0, 5.0)));
            assert_eq!(get(a, "ts_ms"), get(b, "ts_ms"));
            assert_eq!(
                get(get(a, "fields"), "channel"),
                get(get(b, "fields"), "channel")
            );
        }
        // relabel works on the output, and labels like the source (only amount moved).
        let relabel = |tape: &str, spec: &str| {
            let (ok, out, err) = cli(&["relabel", "--tape", tape, "--spec", spec, "--json"], &[]);
            assert!(ok, "{err}");
            get(&parse(&out).unwrap(), "heads").clone()
        };
        let o = out("clamp");
        assert_eq!(
            relabel(&o, &format!("{o}/spec.json")),
            relabel(&tape, &spec)
        );

        // --winsorize: the percentiles of the tape's values, then a clamp.
        let (v, rows) = map(&tape, &spec, &out("wins"), &["--winsorize", "amount=0,50"]);
        let w = &arr(get(&v, "ops"))[0];
        assert_eq!((n(get(w, "lo")), n(get(w, "hi"))), (0.0, 3.0));
        assert!(rows.iter().all(|r| amount(r) <= 3.0 + 1e-6));

        // --scale, --log and --symlog act on the decoded value, in command-line order.
        let (_, rows) = map(&tape, &spec, &out("scale"), &["--scale", "amount=2,1"]);
        for (a, b) in src.iter().zip(&rows) {
            assert!(close(amount(b), 2.0 * amount(a) + 1.0), "{a:?} {b:?}");
        }
        let (_, rows) = map(&tape, &spec, &out("log"), &["--log", "amount"]);
        for (a, b) in src.iter().zip(&rows) {
            assert!(close(amount(b), amount(a).max(1e-9).ln()), "{a:?} {b:?}");
        }
        let (_, rows) = map(
            &tape,
            &spec,
            &out("symlog"),
            &["--symlog", "amount", "--scale", "amount=10"],
        );
        for (a, b) in src.iter().zip(&rows) {
            assert!(close(amount(b), 10.0 * amount(a).ln_1p()), "{a:?} {b:?}");
        }

        // --fill: a number's missing value is its 0 slot; set categories are left alone.
        let (v, rows) = map(
            &tape,
            &spec,
            &out("fill"),
            &["--fill", "amount=9", "--fill", "channel=Call"],
        );
        assert_eq!(op(&v, 0), (320.0, zeros));
        assert_eq!(op(&v, 1), (320.0, 0.0));
        assert_eq!(
            rows.iter().filter(|r| amount(r) == 9.0).count() as f64,
            zeros
        );

        // Kind.field scopes an op to one kind.
        let (_, rows) = map(
            &tape,
            &spec,
            &out("scoped"),
            &["--clamp", "Inbound.amount=2,2"],
        );
        for (a, b) in src.iter().zip(&rows) {
            let want = if s(get(a, "kind")) == "Inbound" {
                2.0
            } else {
                amount(a)
            };
            assert!(close(amount(b), want));
        }

        // --rename-kind and --merge-kinds; the output still relabels.
        let kinds =
            |rows: &[Value], k: &str| rows.iter().filter(|r| s(get(r, "kind")) == k).count();
        let (v, rows) = map(
            &tape,
            &spec,
            &out("rename"),
            &["--rename-kind", "JobBooked=Outbound"],
        );
        assert_eq!(op(&v, 0), (80.0, 80.0));
        assert_eq!(
            (kinds(&rows, "JobBooked"), kinds(&rows, "Outbound")),
            (0, 160)
        );
        let (v, rows) = map(
            &tape,
            &spec,
            &out("merge"),
            &["--merge-kinds", "Inbound,Outbound=JobBooked"],
        );
        assert_eq!(op(&v, 0), (240.0, 240.0));
        assert_eq!(kinds(&rows, "JobBooked"), 320);
        let o = out("merge");
        let heads = relabel(&o, &format!("{o}/spec.json"));
        assert_eq!(n(get(&arr(&heads)[0], "labelled")), 0.0, "no Inbound left");

        // --derive fills a declared field from the same event's fields (the slot grows to the
        // spec's width); a bool target is `expr != 0`.
        let mut wide = self::spec();
        let field = |name: &str, ty, slot| FieldSpec {
            name: name.into(),
            ty,
            slot,
            width: 1,
            variants: Vec::new(),
            target_only: None,
        };
        wide.events
            .fields
            .push(field("ratio", FieldType::Number, 3));
        wide.events.fields.push(field("big", FieldType::Bool, 4));
        wide.events.obs_dim = 5;
        let wide_spec = d.join("wide.json");
        std::fs::write(&wide_spec, wide.to_json()).unwrap();
        let wide_spec = wide_spec.display().to_string();
        let (v, rows) = map(
            &tape,
            &wide_spec,
            &out("derive"),
            &[
                "--derive",
                "ratio = max(amount, 1) / 2 + abs(-amount) - log(1)",
                "--derive",
                "big=amount - 3",
            ],
        );
        assert_eq!(n(get(&arr(get(&v, "ops"))[0], "nonfinite")), 0.0);
        for (a, b) in src.iter().zip(&rows) {
            let x = amount(a);
            assert!(close(field_n(b, "ratio"), x.max(1.0) / 2.0 + x), "{b:?}");
            assert_eq!(get(get(b, "fields"), "big"), &Value::Bool(x != 3.0));
            assert_eq!(arr(get(b, "features")).len(), 5);
        }
        let (v, _) = map(
            &tape,
            &wide_spec,
            &out("div0"),
            &["--derive", "ratio=1/(amount-amount)"],
        );
        assert_eq!(n(get(&arr(get(&v, "ops"))[0], "nonfinite")), 320.0);

        // Text output: one line per op.
        let ops = [
            "--winsorize",
            "amount=5,95",
            "--scale",
            "amount=100",
            "--fill",
            "channel=Sms",
            "--rename-kind",
            "JobBooked=Outbound",
        ];
        let mut a = vec!["tape", "map", "--tape", &tape, "--spec", &spec];
        let o = out("text");
        a.extend(["--out", &o]);
        a.extend(ops);
        let (ok, text, err) = cli(&a, &[]);
        assert!(
            ok && text.contains("touched") && text.contains("changed"),
            "{err}{text}"
        );
        println!(
            "$ watt-rl tape map --tape tape --spec tape/spec.json --out mapped {}\n{text}",
            ops.join(" ")
        );

        // Errors name what is valid; a derive cannot reach another event.
        let refused = |spec: &str, ops: &[&str], want: &str| {
            let mut a = vec!["tape", "map", "--tape", &tape, "--spec", spec, "--out"];
            let o = out("refused");
            a.push(&o);
            a.extend_from_slice(ops);
            let (ok, _, err) = cli(&a, &[]);
            assert!(!ok && err.contains(want), "{ops:?}: {err}");
        };
        refused(
            &spec,
            &["--clamp", "amt=1,2"],
            "unknown field `amt`; number fields: `amount`",
        );
        refused(
            &spec,
            &["--clamp", "channel=1,2"],
            "a category field; --clamp takes number fields: `amount`",
        );
        refused(&spec, &["--log", "Nope.amount"], "`Inbound`");
        refused(&spec, &["--rename-kind", "Inbound=Nope"], "`JobBooked`");
        refused(&spec, &["--fill", "channel=Fax"], "Sms, Call");
        refused(
            &spec,
            &["--derive", "ratio=amount"],
            "declare `ratio` in the event type first",
        );
        refused(
            &wide_spec,
            &["--derive", "channel=amount"],
            "a category field",
        );
        refused(
            &wide_spec,
            &["--derive", "ratio=Inbound.amount"],
            "same event only",
        );
        refused(
            &wide_spec,
            &["--derive", "ratio=amount[1]"],
            "same event only",
        );
        refused(
            &wide_spec,
            &["--derive", "ratio=prev(amount)"],
            "unknown function `prev`",
        );
        refused(
            &wide_spec,
            &["--derive", "ratio=lag(amount, 1)"],
            "no lookback",
        );
        refused(
            &wide_spec,
            &["--derive", "ratio=channel * 2"],
            "number and bool fields",
        );
        refused(&wide_spec, &["--derive", "ratio=amount +"], "unexpected");
        refused(&spec, &[], "give at least one op");
        let (ok, _, err) = cli(
            &[
                "tape", "map", "--tape", &tape, "--spec", &spec, "--out", &tape, "--log", "amount",
            ],
            &[],
        );
        assert!(
            !ok && err.contains("different directory from --tape"),
            "{err}"
        );
    }

    #[test]
    fn tape_filter_round_trips_each_step_and_relabels() {
        let d = fixture("tape_filter");
        let (tape, spec) = paths(&d);
        // A second shard: the first 10 records again (exact duplicates, as a re-ingest makes).
        let bytes = std::fs::read(d.join("tape/2026-12-01.wt02")).unwrap();
        let mut r = watt_rl_sdk::tape::Wt02ShardReader::new(&bytes).unwrap();
        let f = std::fs::File::create(d.join("tape/2026-12-02.wt02")).unwrap();
        let mut w = Wt02ShardWriter::with_header(f, true).unwrap();
        for _ in 0..10 {
            w.write_raw_record(r.next_raw().unwrap().unwrap()).unwrap();
        }
        w.finish().unwrap();
        // `data` counts an entity's record that repeats its previous one exactly.
        let dup = d.join("dup");
        std::fs::create_dir_all(&dup).unwrap();
        let mut r = watt_rl_sdk::tape::Wt02ShardReader::new(&bytes).unwrap();
        let first = r.next_raw().unwrap().unwrap().to_vec();
        let f = std::fs::File::create(dup.join("a.wt02")).unwrap();
        let mut w = Wt02ShardWriter::with_header(f, true).unwrap();
        for raw in [&first[..], &first, r.next_raw().unwrap().unwrap()] {
            w.write_raw_record(raw).unwrap();
        }
        w.finish().unwrap();
        let (ok, data, err) = cli(
            &[
                "data",
                "--tape",
                dup.to_str().unwrap(),
                "--spec",
                &spec,
                "--json",
            ],
            &[],
        );
        let data = parse(data.trim()).unwrap_or_else(|_| panic!("{err}"));
        assert!(ok && n(get(&data, "events")) == 3.0 && n(get(&data, "dupes")) == 1.0);
        let out = |tag: &str| d.join(tag).display().to_string();

        // --dedupe: the builder's key drops the 10 copies; the output relabels like the source.
        let o = out("dedupe");
        let (v, data) = filter(&tape, &spec, &o, &["--dedupe"]);
        assert_eq!(step(&v, "dedupe"), (330.0, 320.0, 10.0));
        assert_eq!(n(get(&v, "records_out")), 320.0);
        assert_eq!(n(get(&data, "events")), 320.0);
        assert!(std::path::Path::new(&o).join("2026-12-01.wt02").exists());
        assert!(!std::path::Path::new(&o).join("2026-12-02.wt02").exists());
        let relabel = |tape: &str, spec: &str| {
            let (ok, out, err) = cli(&["relabel", "--tape", tape, "--spec", spec, "--json"], &[]);
            assert!(ok, "{err}");
            let v = parse(&out).unwrap();
            get(&v, "heads").clone()
        };
        let source_without_copies = {
            std::fs::remove_file(d.join("tape/2026-12-02.wt02")).unwrap();
            let h = relabel(&tape, &spec);
            std::fs::copy(
                format!("{o}/2026-12-01.wt02"),
                d.join("tape/2026-12-02.wt02"),
            )
            .unwrap();
            h
        };
        assert_eq!(
            relabel(&o, &format!("{o}/spec.json")),
            source_without_copies
        );
        // The facade's shard reader decodes the output.
        let shard = std::fs::read(format!("{o}/2026-12-01.wt02")).unwrap();
        let ev = watt_rl_sdk::event::shard_json(&shard, &super::cli::spec().events, 3).unwrap();
        assert!(ev.starts_with("[{\"tenant_id\":"), "{ev}");
        // Restore the 10-copy second shard for the steps below.
        let mut r = watt_rl_sdk::tape::Wt02ShardReader::new(&bytes).unwrap();
        let f = std::fs::File::create(d.join("tape/2026-12-02.wt02")).unwrap();
        let mut w = Wt02ShardWriter::with_header(f, true).unwrap();
        for _ in 0..10 {
            w.write_raw_record(r.next_raw().unwrap().unwrap()).unwrap();
        }
        w.finish().unwrap();

        // --where: the outcome grammar's pattern. Inbound is every other 6h slot (i/4 % 4 in
        // {0, 2}), amount = i % 7.
        let want = (0..320)
            .filter(|i: &i64| [0, 2].contains(&((i / 4) % 4)) && i % 7 >= 5)
            .count() as f64;
        let o = out("where");
        let (v, data) = filter(
            &tape,
            &spec,
            &o,
            &["--dedupe", "--where", "Inbound.where(amount>4.5)"],
        );
        assert_eq!(step(&v, "where").1, want);
        let per_kind = get(&data, "per_kind");
        assert_eq!(n(get(per_kind, "Inbound")), want);
        assert_eq!(
            n(get(per_kind, "Outbound")) + n(get(per_kind, "JobBooked")),
            0.0
        );
        // --kind: a list of bare patterns; a record matching any stays.
        let (_, data) = filter(
            &tape,
            &spec,
            &out("kind"),
            &["--dedupe", "--kind", "Inbound,JobBooked"],
        );
        let per_kind = get(&data, "per_kind");
        assert_eq!(n(get(per_kind, "Outbound")), 0.0);
        assert_eq!(
            n(get(per_kind, "Inbound")) + n(get(per_kind, "JobBooked")),
            240.0
        );

        // --drop-entity, --since / --until (dates; the fixture starts 2025-12-01, 16 a day).
        let (v, data) = filter(
            &tape,
            &spec,
            &out("ent"),
            &["--dedupe", "--drop-entity", "1,2"],
        );
        assert_eq!(step(&v, "drop_entity"), (320.0, 160.0, 160.0));
        assert_eq!(n(get(&data, "entities")), 2.0);
        let (v, data) = filter(
            &tape,
            &spec,
            &out("time"),
            &["--since", "2025-12-05", "--until", "2025-12-10T00:00:00Z"],
        );
        assert_eq!(n(get(&data, "events")), 80.0);
        assert_eq!(step(&v, "until").1, 80.0);
        assert_eq!(n(get(&data, "days")), 5.0);

        // --sample N / --fraction F: whole entities, the same ones for the same seed.
        let (v, data) = filter(
            &tape,
            &spec,
            &out("s1"),
            &["--dedupe", "--sample", "2", "--seed", "7"],
        );
        assert_eq!(n(get(&data, "entities")), 2.0);
        assert_eq!(step(&v, "sample"), (320.0, 160.0, 160.0));
        filter(
            &tape,
            &spec,
            &out("s2"),
            &["--dedupe", "--sample", "2", "--seed", "7"],
        );
        assert_eq!(
            std::fs::read(format!("{}/2026-12-01.wt02", out("s1"))).unwrap(),
            std::fs::read(format!("{}/2026-12-01.wt02", out("s2"))).unwrap()
        );
        let (_, data) = filter(
            &tape,
            &spec,
            &out("frac"),
            &["--fraction", "0.5", "--seed", "3"],
        );
        assert_eq!(n(get(&data, "entities")), 2.0);

        // relabel, timeline and export read the output.
        let o = out("s1");
        let so = format!("{o}/spec.json");
        for cmd in [
            vec!["relabel", "--tape", &o, "--spec", &so],
            vec!["timeline", "--tape", &o, "--spec", &so, "--list"],
            vec!["export", "--tape", &o, "--spec", &so, "--sample", "3"],
        ] {
            let (ok, _, err) = cli(&cmd, &[]);
            assert!(ok, "{cmd:?}: {err}");
        }

        // Text: counts per step.
        let (ok, text, err) = cli(
            &[
                "tape",
                "filter",
                "--tape",
                &tape,
                "--spec",
                &spec,
                "--out",
                &out("txt"),
                "--dedupe",
            ],
            &[],
        );
        assert!(
            ok && text.contains("records_out: 320") && text.contains("dedupe"),
            "{text}{err}"
        );
        // Errors: the schema checks --where, the source is never overwritten, nothing left.
        let bad = |ops: &[&str], want: &str| {
            let mut a = vec!["tape", "filter", "--tape", &tape, "--spec", &spec];
            a.extend_from_slice(ops);
            let (ok, _, err) = cli(&a, &[]);
            assert!(!ok && err.contains(want), "{ops:?}: {err}");
        };
        let o = out("bad");
        bad(
            &["--out", &o, "--where", "Nope"],
            "unknown event kind `Nope`",
        );
        bad(
            &["--out", &o, "--where", "Inbound.where(channel>2)"],
            "category field",
        );
        bad(&["--out", &tape, "--dedupe"], "different directory");
        bad(&["--out", &o, "--until", "2020-01-01"], "nothing written");
        bad(&["--out", &o, "--since", "yesterday"], "--since needs ms");
        bad(
            &["--out", &o, "--sample", "1", "--fraction", "0.5"],
            "not both",
        );
        let (ok, help, _) = cli(&["tape", "--help"], &[]);
        assert!(ok && help.starts_with("watt-rl tape filter ") && help.lines().count() == 4);
        assert!(help.contains("\nwatt-rl tape map "), "{help}");
    }

    #[test]
    fn relabel_and_timeline_preview_outcome_and_reward_edits() {
        let d = fixture("edits");
        let (tape, spec) = paths(&d);
        let outcome = "alert=occurs(JobBooked).within(7h).at(Inbound)";
        let reward = "reply=occurs(JobBooked).within(2h)";
        let run = |a: &[&str]| {
            let (ok, out, err) = cli(a, &[]);
            assert!(ok, "{a:?}: {err}");
            out
        };
        let edited = run(&[
            "relabel",
            "--tape",
            &tape,
            "--spec",
            &spec,
            "--outcome",
            outcome,
            "--reward",
            reward,
            "--json",
        ]);
        let v = parse(&edited).unwrap();
        let edits = arr(get(&v, "edits"));
        assert_eq!(edits.len(), 2);
        assert_eq!(s(get(&edits[0], "head")), "alert");
        assert_eq!(s(get(&edits[0], "kind")), "outcome");
        assert_eq!(
            s(get(&edits[0], "old")),
            "occurs(JobBooked).within(7d).at(Inbound)"
        );
        assert_eq!(
            s(get(&edits[0], "new")),
            "occurs(JobBooked).within(7h).at(Inbound)"
        );
        assert_eq!(s(get(&edits[1], "kind")), "reward");
        // The same labels as a hand-edited spec.json.
        let mut sp = super::cli::spec();
        sp.outcomes[0].query = "occurs(JobBooked).within(7h).at(Inbound)".into();
        sp.acts[0].reward = "occurs(JobBooked).within(2h)".into();
        let hand = d.join("hand.json");
        std::fs::write(&hand, sp.to_json()).unwrap();
        let by_hand = run(&[
            "relabel",
            "--tape",
            &tape,
            "--spec",
            &hand.display().to_string(),
            "--json",
        ]);
        let h = parse(&by_hand).unwrap();
        assert_eq!(get(&v, "heads"), get(&h, "heads"));
        assert_eq!(get(&v, "spec_version"), get(&h, "spec_version"));
        let plain = parse(&run(&[
            "relabel", "--tape", &tape, "--spec", &spec, "--json",
        ]))
        .unwrap();
        assert_ne!(
            get(&plain, "heads"),
            get(&v, "heads"),
            "a 7h window labels fewer positives"
        );
        // Text: a one-line diff header, then the usual table.
        let text = run(&[
            "relabel",
            "--tape",
            &tape,
            "--spec",
            &spec,
            "--outcome",
            outcome,
        ]);
        assert_eq!(
            text.lines().next().unwrap(),
            "edited: alert (outcome): occurs(JobBooked).within(7d).at(Inbound) -> occurs(JobBooked).within(7h).at(Inbound)"
        );
        assert!(text.contains("heads:"), "{text}");

        // timeline: {edits, events}, each event labelled under the edit.
        let out = run(&[
            "timeline", "--tape", &tape, "--spec", &spec, "2", "--reward", reward, "--json",
        ]);
        let v = parse(&out).unwrap();
        assert_eq!(arr(get(&v, "edits")).len(), 1);
        let events = arr(get(&v, "events"));
        let by_hand = parse(&run(&[
            "timeline",
            "--tape",
            &tape,
            "--spec",
            &hand.display().to_string(),
            "2",
            "--json",
        ]))
        .unwrap();
        assert_eq!(events.len(), arr(&by_hand).len());
        assert_eq!(
            events.iter().map(|e| get(e, "reply")).collect::<Vec<_>>(),
            arr(&by_hand)
                .iter()
                .map(|e| get(e, "reply"))
                .collect::<Vec<_>>()
        );
        let text = run(&[
            "timeline", "--tape", &tape, "--spec", &spec, "2", "--reward", reward,
        ]);
        assert!(
            text.starts_with("edited: reply (reward): occurs(JobBooked).within(1d) -> "),
            "{text}"
        );
        assert!(text.contains("ts_ms"), "{text}");

        // The spec-time checks of `try`.
        for (edit, want) in [
            (
                "nope=occurs(JobBooked).within(1d)",
                "no outcome `nope` in toy (outcomes: alert)",
            ),
            ("alert=occurs(Nope).within(1d)", "unknown event kind `Nope`"),
            (
                "alert=occurs(JobBooked).within(7d).at(Inbound)",
                "the query is unchanged",
            ),
            ("alert", "write it as name=<value>"),
        ] {
            for cmd in ["relabel", "timeline"] {
                let (ok, _, err) = cli(
                    &[
                        cmd,
                        "--tape",
                        &tape,
                        "--spec",
                        &spec,
                        "2",
                        "--outcome",
                        edit,
                    ],
                    &[],
                );
                assert!(!ok && err.contains(want), "{cmd} {edit}: {err}");
            }
        }
    }

    fn s(v: &Value) -> &str {
        match v {
            Value::Str(x) => x,
            _ => panic!("not a string: {v:?}"),
        }
    }

    /// `watt-rl init <name> --dir <d> --sdk-path <workspace crates/watt> --json`.
    fn init(name: &str, d: &std::path::Path) -> (bool, String, String) {
        let sdk = concat!(env!("CARGO_MANIFEST_DIR"), "/../watt");
        let dir = d.display().to_string();
        cli(
            &["init", name, "--dir", &dir, "--sdk-path", sdk, "--json"],
            &[],
        )
    }

    #[test]
    fn init_scaffolds_a_project_and_never_overwrites() {
        let d = tmp("init").join("demo");
        let (ok, out, err) = init("demo", &d);
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        let files: Vec<String> = arr(get(&v, "files"))
            .iter()
            .map(|x| s(x).to_string())
            .collect();
        for f in [
            "Cargo.toml",
            "src/lib.rs",
            "src/main.rs",
            "tests/local.rs",
            "data/events.json",
            "README.md",
        ] {
            assert!(
                files.iter().any(|x| x == f) && d.join(f).is_file(),
                "{f}: {files:?}"
            );
        }
        let toml = std::fs::read_to_string(d.join("Cargo.toml")).unwrap();
        assert!(
            toml.contains("name = \"demo\"") && toml.contains("watt = { path = \""),
            "{toml}"
        );
        assert!(arr(get(&v, "next"))
            .iter()
            .any(|c| s(c).contains("--local data/events.json tape")));
        let next: Vec<&str> = arr(get(&v, "next")).iter().map(s).collect();
        assert_eq!((next.len(), next[1]), (5, "cargo test"), "{next:?}");
        assert!(next[0].starts_with("cd ") && next[4].starts_with("cargo run   # sync"));
        let (ok, text, _) = cli(&["init", "--help"], &[]);
        assert!(ok && text.contains("watt-rl init <project>"), "{text}");

        let (ok, out, _) = init("demo", &d);
        assert!(!ok && out.contains("not empty"), "{out}");
        let (ok, out, _) = init("Demo_1", &tmp("init_bad").join("x"));
        assert!(!ok && out.contains("project name"), "{out}");
    }

    /// Runs cargo on the generated project (a full `watt` build): `cargo test -p watt-client
    /// --test client -- --ignored init_project`. Shares `target/tmp/init-target` across runs.
    #[test]
    #[ignore = "builds the generated project with cargo (slow on a cold target dir)"]
    fn init_project_tests_builds_locally_and_relabels() {
        let d = tmp("init_e2e").join("demo");
        let (ok, _, err) = init("demo", &d);
        assert!(ok, "{err}");
        let target = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("init-target");
        let cargo = |args: &[&str]| {
            let o = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
                .args(args)
                .current_dir(&d)
                .env("CARGO_TARGET_DIR", &target)
                .output()
                .unwrap();
            let all = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            assert!(o.status.success(), "cargo {args:?}:\n{all}");
            all
        };
        let test = cargo(&["test", "-j", "4"]);
        assert!(test.contains("test every_head_labels ... ok"), "{test}");
        let local = cargo(&[
            "run",
            "-q",
            "-j",
            "4",
            "--",
            "--local",
            "data/events.json",
            "tape",
        ]);
        assert!(local.contains("records, spec "), "{local}");
        let spec = d.join("tape/spec.json");
        assert!(spec.is_file());
        let tape = d.join("tape").display().to_string();
        let spec = spec.display().to_string();
        let (ok, out, err) = cli(
            &["relabel", "--tape", &tape, "--spec", &spec, "--json"],
            &[],
        );
        assert!(ok, "{err}");
        let heads = parse(&out).unwrap();
        let heads = arr(get(&heads, "heads"));
        assert!(
            heads.len() == 1 && s(get(&heads[0], "head")) == "purchase_6h",
            "{out}"
        );
        assert!(
            n(get(&heads[0], "labelled")) > 0.0 && n(get(&heads[0], "positives")) > 0.0,
            "{out}"
        );
    }

    /// `watt-rl cartridge new <name> --dir <d> --sdk-path <workspace crates/watt> --json`.
    fn cartridge_new(name: &str, d: &std::path::Path) -> (bool, String, String) {
        let sdk = concat!(env!("CARGO_MANIFEST_DIR"), "/../watt");
        let dir = d.display().to_string();
        cli(
            &[
                "cartridge",
                "new",
                name,
                "--dir",
                &dir,
                "--sdk-path",
                sdk,
                "--json",
            ],
            &[],
        )
    }

    #[test]
    fn cartridge_new_scaffolds_a_cdylib_and_never_overwrites() {
        let d = tmp("cart_new").join("walker");
        let (ok, out, err) = cartridge_new("walker", &d);
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        let files: Vec<&str> = arr(get(&v, "files")).iter().map(s).collect();
        assert_eq!(
            files,
            ["Cargo.toml", "src/lib.rs", "README.md", ".gitignore"]
        );
        let toml = std::fs::read_to_string(d.join("Cargo.toml")).unwrap();
        assert!(toml.contains("crate-type = [\"cdylib\"]") && toml.contains("watt = { path = \""));
        let lib = watt_client::init::cartridge_lib("walker");
        assert!(arr(get(&v, "next"))
            .iter()
            .any(|c| s(c)
                == format!("watt-rl cartridge check {lib} [--spec <project>/tape/spec.json]")));
        let (ok, text, _) = cli(
            &[
                "cartridge",
                "new",
                "w2",
                "--dir",
                &tmp("cart_new2").join("w2").display().to_string(),
                "--sdk-rev",
                "wip/next",
            ],
            &[],
        );
        assert!(
            ok && text.starts_with("created w2 in ") && text.contains("cargo build --release"),
            "{text}"
        );
        let (ok, out, _) = cartridge_new("walker", &d);
        assert!(!ok && out.contains("not empty"), "{out}");
    }

    #[test]
    fn cartridge_check_reports_a_missing_library_as_a_failing_row() {
        let d = tmp("cart_missing");
        let lib = d.join("libnope.dylib").display().to_string();
        let (ok, out, _) = cli(&["cartridge", "check", &lib, "--json"], &[]);
        assert!(!ok, "a failed check exits non-zero: {out}");
        let v = parse(out.trim()).unwrap();
        assert!(matches!(get(&v, "pass"), Value::Bool(false)), "{out}");
        let rows = arr(get(&v, "checks"));
        let sym = rows
            .iter()
            .find(|r| s(get(r, "check")) == "symbols")
            .unwrap();
        assert!(s(get(sym, "detail")).contains("libnope.dylib"), "{out}");
        let (ok, text, _) = cli(&["cartridge", "check", &lib, "--act-sizes", "2,x"], &[]);
        assert!(!ok && text.is_empty(), "{text}");
        let (_, text, _) = cli(&["cartridge", "check", &lib], &[]);
        let sym = text.lines().find(|l| l.starts_with("symbols ")).unwrap();
        assert!(sym.contains(" FAIL ") && text.ends_with("FAIL\n"), "{text}");
    }

    #[test]
    fn check_flags_bad_widths_nans_and_nondeterminism() {
        use watt_client::sim::{check, Check, CheckPlan};
        use watt_rl_sdk::env::MultiActionEnv;
        use watt_rl_sdk::rng::Rng;
        /// Writes `width` slots; `nan_at` poisons a step; `drift` ignores the seed's rng.
        struct Env {
            width: usize,
            nan_at: Option<u32>,
            drift: u32,
            t: u32,
            seed: u64,
        }
        static CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        impl MultiActionEnv for Env {
            fn obs_dim(&self) -> usize {
                8
            }
            fn num_action_heads(&self) -> usize {
                1
            }
            fn reset(&mut self, _: &mut Rng, obs: &mut [f32]) {
                self.t = 0;
                obs[..self.width].fill(self.seed as f32);
            }
            fn step(&mut self, a: &[i32], rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool) {
                self.t += 1;
                let noise = if self.drift > 0 {
                    CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as f32
                } else {
                    rng.next_f32()
                };
                obs[..self.width].fill(noise);
                let r = if self.nan_at == Some(self.t) {
                    f32::NAN
                } else {
                    a[0] as f32
                };
                (r, self.t.is_multiple_of(10), false)
            }
        }
        let plan = CheckPlan {
            act_sizes: vec![2],
            obs_dim: Some(3),
            levels: vec![1, 2],
            steps: 50,
            seed: 4,
        };
        let run = |width, nan_at, drift| {
            let mut rows: Vec<Check> = Vec::new();
            check(
                |seed, _| {
                    Ok(Env {
                        width,
                        nan_at,
                        drift,
                        t: 0,
                        seed,
                    })
                },
                &plan,
                |c| rows.push(c),
            );
            rows
        };
        let good = run(3, None, 0);
        let names: Vec<&str> = good.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "reset",
                "step",
                "act sizes",
                "reset",
                "step",
                "act sizes",
                "determinism"
            ]
        );
        assert!(good.iter().all(|c| c.ok), "{good:#?}");
        let wide = run(4, None, 0);
        assert!(
            !wide[0].ok && wide[0].detail.contains("the spec's width is 3"),
            "{wide:?}"
        );
        assert_eq!(wide.len(), 1, "a failed reset ends the check");
        let nan = run(3, Some(7), 0);
        assert!(
            !nan[1].ok && nan[1].detail.contains("step 6: reward NaN"),
            "{nan:?}"
        );
        let drift = run(3, None, 1);
        let det = drift.last().unwrap();
        assert!(
            !det.ok && det.detail.contains("trajectories differ"),
            "{det:?}"
        );
        let mut rows = Vec::new();
        check(|_, _| Err::<Env, _>("boom".into()), &plan, |c| rows.push(c));
        assert_eq!(
            (rows.len(), rows[0].ok, rows[0].detail.as_str()),
            (1, false, "param0 1: boom")
        );
    }

    /// Builds a scaffolded cartridge with cargo and checks it through `watt-rl cartridge check`
    /// (passing, against the fixture spec, and after a panic is put in its `step`) and
    /// `cartridge sim`: `cargo test -p watt-client --test client -- --ignored cartridge_built`.
    /// Shares `target/tmp/cartridge-target` across runs.
    #[test]
    #[ignore = "builds the generated cartridge with cargo (slow on a cold target dir)"]
    fn cartridge_built_checks_and_sims() {
        let d = tmp("cart_e2e").join("walker");
        let (ok, _, err) = cartridge_new("walker", &d);
        assert!(ok, "{err}");
        let target = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("cartridge-target");
        let cargo = |args: &[&str]| {
            let o = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()))
                .args(args)
                .current_dir(&d)
                .env("CARGO_TARGET_DIR", &target)
                .output()
                .unwrap();
            let all = format!(
                "{}{}",
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            );
            assert!(o.status.success(), "cargo {args:?}:\n{all}");
            all
        };
        let test = cargo(&["test", "-j", "4"]);
        assert!(
            test.contains("test tests::episodes_end_and_repeat_per_seed ... ok"),
            "{test}"
        );
        cargo(&["build", "--release", "-j", "4"]);
        let lib = target
            .join(watt_client::init::cartridge_lib("walker").trim_start_matches("target/"))
            .display()
            .to_string();
        let (ok, text, err) = cli(
            &[
                "cartridge",
                "check",
                &lib,
                "--obs-dim",
                "3",
                "--act-sizes",
                "3",
            ],
            &[],
        );
        println!("$ watt-rl cartridge check {lib} --obs-dim 3 --act-sizes 3\n{text}{err}");
        assert!(ok && text.ends_with("PASS\n"), "{text}{err}");
        let f = fixture("cart_e2e");
        let spec = f.join("spec.json").display().to_string();
        let (ok, text, err) = cli(&["cartridge", "check", &lib, "--spec", &spec], &[]);
        println!("$ watt-rl cartridge check {lib} --spec spec.json\n{text}{err}");
        assert!(
            ok && text.contains("param0 3: obs width 3, finite"),
            "{text}{err}"
        );
        // `publish --spec`: the manifest records the width `cartridge check` measures.
        let (_, out, _) = cli(
            &["cartridge", "check", &lib, "--spec", &spec, "--json"],
            &[],
        );
        let width = n(get(&parse(out.trim()).unwrap(), "obs_width"));
        assert_eq!(width, 3.0, "{out}");
        let objects: Objects = Arc::default();
        let r2 = r2_mock(Arc::clone(&objects));
        let r2_env = [
            ("WATT_R2_ENDPOINT", r2.base.as_str()),
            ("WATT_R2_BUCKET", "bucket"),
            ("WATT_R2_ACCESS_KEY_ID", "AK"),
            ("WATT_R2_SECRET_ACCESS_KEY", "SK"),
        ];
        let publish = [
            "cartridge",
            "publish",
            &lib,
            "--name",
            "toy-sim",
            "--version",
            "1.0",
            "--spec",
            &spec,
            "--json",
        ];
        let (ok, out, err) = cli(&publish, &r2_env);
        println!("$ watt-rl cartridge publish {lib} --name toy-sim --version 1.0 --spec spec.json\n{out}{err}");
        assert!(
            ok && out.contains("\"obs_dims\":{\"watt_env\":3}"),
            "{out}{err}"
        );
        let m = objects.lock().unwrap()["cartridges/toy-sim/manifest.json"].clone();
        let m =
            watt_client::cartridge::CartridgeManifest::from_json(std::str::from_utf8(&m).unwrap())
                .unwrap();
        assert_eq!(
            m.obs_dims,
            std::collections::BTreeMap::from([("watt_env".to_string(), width as u32)])
        );
        let (ok, text, err) = cli(
            &[
                "cartridge",
                "sim",
                "--spec",
                &spec,
                "--cartridge",
                &lib,
                "--episodes",
                "20",
            ],
            &[],
        );
        println!(
            "$ watt-rl cartridge sim --spec spec.json --cartridge {lib} --episodes 20\n{text}{err}"
        );
        assert!(ok && text.contains("uniform_random"), "{text}{err}");
        // An env with fewer choices than declared panics; the check survives and says where.
        let src = d.join("src/lib.rs");
        let code = std::fs::read_to_string(&src).unwrap().replace(
            "actions[0].clamp(0, 2) - 1",
            "[-1, 0, 1][usize::try_from(actions[0]).unwrap()]",
        );
        std::fs::write(&src, code).unwrap();
        cargo(&["build", "--release", "-j", "4"]);
        let (ok, text, err) = cli(
            &[
                "cartridge",
                "check",
                &lib,
                "--obs-dim",
                "3",
                "--act-sizes",
                "5",
            ],
            &[],
        );
        println!("$ watt-rl cartridge check {lib} --obs-dim 3 --act-sizes 5   # after the panic edit\n{text}{err}");
        assert!(
            !ok && text.contains("aborted") && text.contains("index out of bounds"),
            "{text}{err}"
        );
    }
}
