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
fn control_client_retries_transient_and_fails_loudly() {
    use std::sync::atomic::AtomicUsize;
    use watt_client::WattControlClient;
    use watt_rl_sdk::wire::ChampionInstalled;
    let hits = Arc::new(AtomicUsize::new(0));
    let bodies: Arc<Mutex<Vec<(String, String)>>> = Arc::default();
    let (hits_bg, bodies_bg) = (Arc::clone(&hits), Arc::clone(&bodies));
    let mock = Mock::start(Arc::new(move |_m, path, body, _b| {
        let text = String::from_utf8_lossy(body).to_string();
        if text.contains("\"host\":\"flaky\"") && hits_bg.fetch_add(1, Ordering::SeqCst) == 0 {
            return json(503, r#"{"ok":false}"#);
        }
        if text.contains("\"host\":\"bad\"") {
            return json(400, r#"{"ok":false,"error":"champion.host: nope"}"#);
        }
        bodies_bg.lock().unwrap().push((path.to_string(), text));
        json(202, r#"{"ok":true}"#)
    }));
    let client = WattControlClient::new(&WattConfig::new(&mock.base, "tok"));
    let ev = |host: &str| ChampionInstalled {
        schema: watt_rl_sdk::wire::WIRE_SCHEMA_VERSION,
        ts_ms: 1,
        project: "asg-glass".into(),
        model: "Squeegee".into(),
        generation: 1,
        sha256: "a".repeat(64),
        artifact: None,
        arch: Some("mingru".into()),
        host: Some(host.into()),
        previous_generation: None,
        previous_sha256: None,
        source: Some("local".into()),
    };

    // Transient 503 is retried and succeeds without spooling.
    client.post_champion_installed(&ev("flaky")).unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 2);
    assert_eq!(bodies.lock().unwrap()[0].0, "/v1/rl/champions");

    // 4xx fails loudly immediately.
    let err = client.post_champion_installed(&ev("bad")).unwrap_err();
    assert!(err.contains("HTTP 400"), "{err}");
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
                ref_slots: Vec::new(),
                target_only_kinds: Vec::new(),
            },
            outcomes: vec![OutcomeDef {
                name: "alert".into(),
                query: "occurs(JobBooked).within(7d).at(Inbound)".into(),
                quantiles: Vec::new(),
                live: None,
                scope: None,
                critical: None,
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
                critical: None,
                counterfactual_rewards: Vec::new(),
                ensemble_beta: None,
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
                kind: None,
                acts: Vec::new(),
            }),
            // Generous: the test binary is a debug build.
            latency_us: Some(1_000_000),
            rows: None,
            explore_eps: None,
            ensemble_k: None,
            ensemble_beta: None,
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
            labelled, 104.0,
            "complete-window Inbound rows (trailing 7d horizon rows are unconditionally right-censored)"
        );
        assert!(n(get(alert, "positives")) > 0.0);
        let reply = &heads[1];
        assert_eq!(get(reply, "type"), &Value::Str("act".into()));
        let choices = get(reply, "choices");
        assert_eq!(
            n(get(choices, "Sms")) + n(get(choices, "Call")),
            n(get(reply, "labelled"))
        );
        assert_eq!(n(get(reply, "labelled")), 76.0);
        // Text form: a per-head table.
        let (ok, text, _) = cli(&["relabel", "--tape", &tape, "--spec", &spec], &[]);
        assert!(ok);
        assert!(text.contains("heads:") && text.contains("head") && text.contains("alert"));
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
            ..watt_rl_sdk::schema::spec::SimulatorDef::default()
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
        // A safetensors checkpoint with its input schema (a stray `schema_hash` key is ignored).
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
            artifact_key: "champion/gen-3.safetensors".into(),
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
        // If spec_version is set on the ledger row and cannot be fetched, fail loudly and do not
        // overwrite spec.json with the project's current spec.
        *ledger.lock().unwrap() = ledger_row(Some("v-gone"));
        let (ok, out, _) = pull();
        assert!(!ok && out.contains("spec version v-gone"), "{out}");
        assert_eq!(
            std::fs::read_to_string(&spec_path).unwrap(),
            spec().to_json(),
            "failed pull must not overwrite spec.json with current spec"
        );
        // No spec_version on the row, or no live promoted row: fall back to the current spec
        // with a warning (a self-describing checkpoint still loads cleanly).
        for (row, why) in [
            (ledger_row(None), "has no spec_version"),
            ("[]".to_string(), "no live promoted ledger row"),
        ] {
            *ledger.lock().unwrap() = row;
            let (ok, out, err) = pull();
            assert!(ok, "{err}");
            let v = parse(&out).unwrap();
            assert!(s(get(&v, "warning")).contains(why), "{out}");
            assert!(matches!(get(&v, "spec_version"), Value::Null));
            assert_eq!(get(&v, "loads"), &Value::Bool(true));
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
        assert!(!d.join("fresh/champion.safetensors").exists());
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
                ..OutcomeEval::default()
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
        // Text form shows both heads via the generic renderer.
        let (ok, text, _) = cli(&["audit", "--eval", &ep], &env);
        assert!(ok);
        assert!(text.contains("job_id: job-7"), "{text}");
        assert!(
            text.contains("head: alert") && text.contains("total: 3"),
            "{text}"
        );
        assert!(
            text.contains("shard-0#2") && text.contains("0.02") && text.contains("0.98"),
            "{text}"
        );
        assert!(
            text.contains("head: churn") && text.contains("total: 1"),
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
        let seen_paths: Arc<Mutex<Vec<String>>> = Arc::default();
        let seen_bg = Arc::clone(&seen_paths);
        let mock = Mock::start(Arc::new(move |_m, path, _b, _base| {
            if path.starts_with("/v1/projects/toy/experiments") {
                seen_bg.lock().unwrap().push(path.to_string());
            }
            if path.contains("model=Nope") {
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
        assert_eq!(
            seen_paths.lock().unwrap().last().map(String::as_str),
            Some("/v1/projects/toy/experiments?limit=100")
        );
        let (ok, _, err) = cli(&["runs", "toy", "--model", "Gen", "--limit", "25"], &env);
        assert!(ok, "{err}");
        assert_eq!(
            seen_paths.lock().unwrap().last().map(String::as_str),
            Some("/v1/projects/toy/experiments?model=Gen&limit=25")
        );
        let (ok, _, err) = cli(&["runs", "toy", "--limit", "0"], &env);
        assert!(ok, "{err}");
        assert_eq!(
            seen_paths.lock().unwrap().last().map(String::as_str),
            Some("/v1/projects/toy/experiments")
        );
        let (ok, _, err) = cli(&["runs", "toy", "--limit", "nope"], &env);
        assert!(
            !ok && err.contains("--limit needs a non-negative integer"),
            "{err}"
        );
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
            "timeline", "relabel", "audit", "runs", "compare", "status", "plan", "elo", "try",
            "train", "rollback",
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
        for sub in ["check", "publish"] {
            assert!(
                ok && carts.contains(&format!("watt-rl cartridge {sub} ")),
                "{carts}"
            );
            assert!(all.contains(&format!("watt-rl cartridge {sub} ")));
        }
        assert_eq!(carts.lines().count(), 4, "{carts}");
        let (ok, _, err) = cli(&["cartridge", "build"], &[]);
        assert!(!ok && err.contains("cartridge check|publish"), "{err}");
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
            .args(["timeline", "--tape", &tape, "--spec", &spec, "2", "--json"])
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
                critical: None,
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

    #[test]
    fn try_follow_streams_events_and_exits_cleanly() {
        let served = spec().to_json();
        const REPLY: &str = r#"{"ok":true,"jobs":[{"job_id":"3001","name":"toy-c0"}],"refused":[],"follow":"watt-rl runs toy --model Gen"}"#;
        const POLLS: [&str; 3] = [
            r#"{"id":"3001","status":"queued","node":null,"stages":{"submitted":1000},"stdout_tail":""}"#,
            r#"{"id":"3001","status":"running","node":"mini-2","stages":{"submitted":1000,"node_assigned":3000,"train_started":11000},"stdout_tail":"[eval] toy-c0 auc=0.78"}"#,
            r#"{"id":"3001","status":"succeeded","node":"mini-2","exit_code":0,"stages":{"submitted":1000,"node_assigned":3000,"train_started":11000,"ended":21000},"stdout_tail":"[eval] toy-c0 auc=0.78"}"#,
        ];
        let count: Arc<Mutex<usize>> = Arc::default();
        let c = Arc::clone(&count);
        let mock = Mock::start(Arc::new(move |m, path, _body, _base| match (m, path) {
            (m, "/v1/projects/toy/spec") if m.ends_with(":GET") => json(200, &served),
            ("op:POST", "/v1/rl/specs") => json(200, "{\"ok\":true}"),
            ("op:POST", p) if p.starts_with("/v1/projects/toy/train?model=Gen&spec=") => {
                json(200, REPLY)
            }
            (m, "/v1/train/jobs/3001") if m.ends_with(":GET") => {
                let mut n = c.lock().unwrap();
                let at = *n;
                *n += 1;
                json(200, POLLS[at.min(POLLS.len() - 1)])
            }
            _ => json(404, "{}"),
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        let edit = "alert=occurs(JobBooked).within(2d).at(Inbound)";
        let args = ["try", "toy", "--outcome", edit, "--follow", "--pause", "1"];
        let (ok, text, err) = cli(&args, &env);
        assert!(ok, "{err}");
        assert!(text.contains("note: try jobs never promote"), "{text}");
        let events: Vec<&str> = text
            .lines()
            .skip_while(|l| !l.starts_with("note: "))
            .skip(1)
            .collect();
        assert_eq!(
            events,
            [
                "3001 toy-c0: node mini-2 +2s",
                "3001 toy-c0: train_started +10s",
                "3001 toy-c0: [eval] toy-c0 auc=0.78",
                "3001 toy-c0: succeeded +20s",
            ],
            "{text}"
        );
        assert_eq!(*count.lock().unwrap(), 3);
        // --json: initial try envelope on line 0, then one JSON object per event.
        *count.lock().unwrap() = 0;
        let mut jargs = args.to_vec();
        jargs.push("--json");
        let (ok, out, err) = cli(&jargs, &env);
        assert!(ok, "{err}");
        let lines: Vec<&str> = out.lines().collect();
        assert_eq!(lines.len(), 5, "{out}");
        assert!(!s(get(&parse(lines[0]).unwrap(), "spec")).is_empty());
        let last = parse(lines[4]).unwrap();
        assert_eq!(s(get(&last, "job")), "3001");
        assert_eq!(s(get(&last, "kind")), "status");
        assert_eq!(s(get(&last, "text")), "succeeded");
    }

    #[test]
    fn train_and_try_wait_block_quietly_and_exit_nonzero_on_infra_failure() {
        use watt_rl_sdk::wire::{Direction, LedgerKind, LedgerRow, Verdict};
        let served = spec().to_json();
        const OK_REPLY: &str =
            r#"{"ok":true,"jobs":[{"job_id":"4001","name":"toy-pack"}],"refused":[]}"#;
        const FAIL_REPLY: &str =
            r#"{"ok":true,"jobs":[{"job_id":"4002","name":"toy-fail"}],"refused":[]}"#;
        const OK_POLLS: [&str; 2] = [
            r#"{"id":"4001","status":"running","node":"mini-2","stages":{"submitted":1000,"node_assigned":2000},"stdout_tail":"[eval] toy-c0 auc=0.74"}"#,
            r#"{"id":"4001","status":"succeeded","node":"mini-2","exit_code":0,"stages":{"submitted":1000,"node_assigned":2000,"ended":9000},"stdout_tail":"[eval] toy-c0 auc=0.74"}"#,
        ];
        const FAIL_POLL: &str = r#"{"id":"4002","status":"failed","node":"mini-3","exit_code":1,"error":"fetch https://r2.example/x?X-Amz-Signature=secret failed","stages":{"submitted":1000,"ended":5000},"stdout_tail":""}"#;
        let mk =
            |cap: &str, run: &str, cand: &str, v: Verdict, score: f64, metric: &str, why: &str| {
                let mut r = LedgerRow::new(LedgerKind::Experiment, "toy", "Gen", cap);
                r.generation = Some(2);
                r.experiment_seq = Some(1);
                r.run_id = Some(run.into());
                r.job_id = Some("4001".into());
                r.candidate = Some(cand.into());
                r.verdict = Some(v);
                r.score = Some(score);
                r.baseline = Some(0.5);
                r.direction = Some(Direction::HigherIsBetter);
                r.metric = Some(metric.into());
                r.reason = Some(why.into());
                r.to_json()
            };
        let exp_rows = format!(
            "[{}]",
            [
                mk(
                    "alert",
                    "r1",
                    "toy-c0",
                    Verdict::Promoted,
                    0.74,
                    "auc",
                    "beat incumbent"
                ),
                mk(
                    "reply",
                    "r2",
                    "toy-c1",
                    Verdict::Held,
                    0.61,
                    "dr",
                    "below gate"
                ),
            ]
            .join(",")
        );
        let exp_polls: Arc<Mutex<usize>> = Arc::default();
        let pending_row = {
            let mut r = LedgerRow::new(LedgerKind::Experiment, "toy", "Gen", "alert");
            r.run_id = Some("r1".into());
            r.job_id = Some("4001".into());
            r.candidate = Some("toy-c0".into());
            format!("[{}]", r.to_json())
        };
        let fail_mode: Arc<Mutex<bool>> = Arc::default();
        let polls: Arc<Mutex<usize>> = Arc::default();
        let (fm, pl, ep) = (
            Arc::clone(&fail_mode),
            Arc::clone(&polls),
            Arc::clone(&exp_polls),
        );
        let mock = Mock::start(Arc::new(move |m, path, _body, _base| match (m, path) {
            (m, "/v1/projects/toy/spec") if m.ends_with(":GET") => json(200, &served),
            ("op:POST", "/v1/rl/specs") => json(200, "{\"ok\":true}"),
            ("op:POST", p) if p.starts_with("/v1/projects/toy/train") => json(
                200,
                if *fm.lock().unwrap() {
                    FAIL_REPLY
                } else {
                    OK_REPLY
                },
            ),
            (m, "/v1/train/jobs/4001") if m.ends_with(":GET") => {
                let mut n = pl.lock().unwrap();
                let at = *n;
                *n += 1;
                json(200, OK_POLLS[at.min(OK_POLLS.len() - 1)])
            }
            (m, "/v1/train/jobs/4002") if m.ends_with(":GET") => json(200, FAIL_POLL),
            (m, "/v1/projects/toy/experiments?model=Gen") if m.ends_with(":GET") => {
                let mut n = ep.lock().unwrap();
                let at = *n;
                *n += 1;
                // Simulate MC flushing ledger after job succeeds: empty -> pending verdict -> final rows.
                match at {
                    0 => json(200, "[]"),
                    1 => json(200, &pending_row),
                    _ => json(200, &exp_rows),
                }
            }
            _ => json(404, "{}"),
        }));
        let env = [
            ("WATT_BASE_URL", mock.base.as_str()),
            ("WATT_API_KEY", "op"),
        ];
        // Conflicting --follow + --wait fails before hitting MC.
        let (ok, _, err) = cli(&["train", "toy", "--follow", "--wait"], &env);
        assert!(!ok && err.contains("either --follow or --wait"), "{err}");

        // 1. `train --wait` (flag before positional also works): quiet polling, concise summary, exit 0.
        let (ok, text, err) = cli(
            &["train", "--wait", "toy", "--model", "Gen", "--pause", "1"],
            &env,
        );
        assert!(ok, "{err}");
        assert!(
            !text.contains("[eval]") && !text.contains("node mini-2"),
            "wait must not stream intermediate events: {text}"
        );
        assert!(
            text.contains("toy: done (1/1 jobs succeeded; 1 held, 1 promoted)")
                && text.contains("jobs: 4001 toy-pack (succeeded)")
                && text.contains("0.7400 auc")
                && text.contains("0.6100 dr"),
            "{text}"
        );
        assert_eq!(
            *exp_polls.lock().unwrap(),
            3,
            "wait must poll ledger through empty + pending until verdict lands"
        );

        // 2. `train --wait --json`: single clean JSON object, exit 0.
        *polls.lock().unwrap() = 0;
        let (ok, out, err) = cli(
            &[
                "train", "toy", "--model", "Gen", "--wait", "--pause", "1", "--json",
            ],
            &env,
        );
        assert!(ok, "{err}");
        assert_eq!(out.lines().count(), 1, "{out}");
        let v = parse(out.trim()).unwrap();
        assert!(matches!(get(&v, "ok"), Value::Bool(true)));
        assert_eq!(arr(get(&v, "results")).len(), 2);
        assert_eq!(s(get(&arr(get(&v, "results"))[0], "capability")), "alert");

        // 3. `try --wait` (text + --json): includes spec, quiet, exit 0.
        *polls.lock().unwrap() = 0;
        let edit = "alert=occurs(JobBooked).within(2d).at(Inbound)";
        let (ok, text, err) = cli(
            &["try", "toy", "--outcome", edit, "--wait", "--pause", "1"],
            &env,
        );
        assert!(ok, "{err}");
        assert!(
            text.contains("toy (spec ")
                && text.contains("done (1/1 jobs succeeded;")
                && text.contains("0.7400 auc")
                && !text.contains("[eval]"),
            "{text}"
        );
        *polls.lock().unwrap() = 0;
        let (ok, out, err) = cli(
            &[
                "try",
                "toy",
                "--outcome",
                edit,
                "--wait",
                "--pause",
                "1",
                "--json",
            ],
            &env,
        );
        assert!(ok, "{err}");
        assert_eq!(out.lines().count(), 1, "{out}");
        let v = parse(out.trim()).unwrap();
        assert!(matches!(get(&v, "ok"), Value::Bool(true)));
        assert!(!s(get(&v, "spec")).is_empty());

        // 4. Infra failure on both `train --wait` and `try --wait`: still prints summary, exits non-zero.
        *fail_mode.lock().unwrap() = true;
        let (ok, text, _err) = cli(
            &["train", "toy", "--model", "Gen", "--wait", "--pause", "1"],
            &env,
        );
        assert!(!ok, "infra failure must exit non-zero");
        assert!(
            text.contains("toy: failed (0/1 jobs succeeded)")
                && text.contains(
                    "4002 toy-fail (failed: fetch https://r2.example/x?<redacted> failed)"
                ),
            "{text}"
        );
        let (ok, out, _err) = cli(
            &[
                "try",
                "toy",
                "--outcome",
                edit,
                "--wait",
                "--pause",
                "1",
                "--json",
            ],
            &env,
        );
        assert!(!ok, "try --wait infra failure must exit non-zero");
        let v = parse(out.trim()).unwrap();
        assert!(matches!(get(&v, "ok"), Value::Bool(false)));
        assert_eq!(s(get(&arr(get(&v, "jobs"))[0], "status")), "failed");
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
            critical: None,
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
        assert!(text.contains(&planned[0].job.name), "{text}");
        assert!(text.contains("propensity: 0.75"), "{text}");
        let (ok, _, _) = cli(&["plan", "empty"], &env);
        assert!(ok);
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
        assert!(
            text.contains("project: toy") && text.contains("model: Gen"),
            "{text}"
        );
        assert!(
            text.contains("mingru") && text.contains("deltanet"),
            "{text}"
        );
        assert!(
            text.contains("lockbox_upgraded")
                && text.contains("capability_added")
                && text.contains("arch_changed"),
            "{text}"
        );
        assert!(text.contains("chains:") && text.contains("alert"), "{text}");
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
                "--set",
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
        let (ok, _, err) = cli(&["planner", "toy", "--model", "Gen", "--set", "meta"], &env);
        assert!(!ok && err.contains("--reason"), "{err}");
        let (ok, _, err) = cli(
            &[
                "planner", "toy", "--model", "Gen", "--set", "best", "--reason", "x",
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
                "planner", "toy", "--model", "Gen", "--set", "meta", "--reason", "x",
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
    fn timeline_prints_json_and_text() {
        let d = fixture("timeline");
        let (tape, spec) = paths(&d);
        let (ok, out, err) = cli(
            &["timeline", "--tape", &tape, "--spec", &spec, "2", "--json"],
            &[],
        );
        assert!(ok, "{err}");
        let rows = parse(&out).unwrap();
        assert_eq!(arr(&rows).len(), 80);
        assert_eq!(s(get(&arr(&rows)[0], "ts")), "2025-12-01T00:00:00.001Z");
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
            ok && (out.contains("\"choice\":\"Sms\"") || out.contains("\"choice\":\"Call\"")),
            "{out} {err}"
        );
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

    #[test]
    fn watt_rl_sync_fetches_spec_and_publishes_jsonl_rows() {
        let mut s = spec();
        s.outcomes[0].query = "occurs(JobBooked).within(1h).at(Inbound)".into();
        s.rows = Some(watt_rl_sdk::schema::spec::RowFormat {
            entities: vec!["thread".into()],
            group: None,
        });
        let spec_json = s.to_json();
        let posted: Arc<Mutex<Vec<String>>> = Arc::default();
        let posted_bg = Arc::clone(&posted);
        let watt_mock = Mock::start(Arc::new(move |method, path, _body, _base| {
            if method.ends_with("GET") && path == "/v1/projects/toy/spec?model=Gen" {
                return json(200, &spec_json);
            }
            if method.ends_with("POST")
                && matches!(path, "/v1/rl/specs" | "/v1/rl/manifest" | "/v1/rl/datasets")
            {
                posted_bg.lock().unwrap().push(path.to_string());
                return json(202, r#"{"ok":true}"#);
            }
            json(404, r#"{"error":"not found"}"#)
        }));

        let r2_objs: Objects = Arc::default();
        let r2 = r2_mock(Arc::clone(&r2_objs));

        let dir = tmp("cli_sync");
        let rows_path = dir.join("rows.jsonl");
        let mut lines = String::new();
        for d in 0..8i64 {
            for e in 0..4u64 {
                let ts = (d * 24 + e as i64 * 2) * 3_600_000;
                lines.push_str(&format!(
                    "{{\"kind\":\"Inbound\",\"ts_ms\":{ts},\"thread\":\"t{e}\",\"amount\":10.0,\"channel\":\"Sms\"}}\n"
                ));
                lines.push_str(&format!(
                    "{{\"kind\":\"JobBooked\",\"ts_ms\":{},\"thread\":\"t{e}\",\"amount\":25.0,\"channel\":\"Call\"}}\n",
                    ts + 60_000
                ));
            }
        }
        std::fs::write(&rows_path, &lines).unwrap();
        let watt_home = dir.join("home");

        let (ok, stdout, stderr) = cli(
            &["sync", "toy/Gen", rows_path.to_str().unwrap(), "--json"],
            &[
                ("WATT_BASE_URL", &watt_mock.base),
                ("WATT_API_KEY", "test-key"),
                ("WATT_R2_ENDPOINT", &r2.base),
                ("WATT_R2_BUCKET", "bucket"),
                ("WATT_R2_ACCESS_KEY_ID", "AK"),
                ("WATT_R2_SECRET_ACCESS_KEY", "SK"),
                ("WATT_HOME", watt_home.to_str().unwrap()),
            ],
        );
        assert!(ok, "watt-rl sync failed: stdout={stdout} stderr={stderr}");
        let v = parse(&stdout).expect("valid json output");
        assert_eq!(get(&v, "project"), &Value::Str("toy".into()));
        assert_eq!(get(&v, "model"), &Value::Str("Gen".into()));
        assert_eq!(get(&v, "n_records"), &Value::Num("64".into()));
        assert_eq!(
            *posted.lock().unwrap(),
            vec!["/v1/rl/specs", "/v1/rl/manifest", "/v1/rl/datasets"]
        );
        let keys: Vec<String> = r2_objs.lock().unwrap().keys().cloned().collect();
        assert!(
            keys.iter().any(|k| k == "toy-gen/manifest.json"),
            "{keys:?}"
        );
        assert!(
            keys.iter()
                .any(|k| k.starts_with("lockboxes/toy/Gen%40") && k.ends_with("/manifest.json")),
            "{keys:?}"
        );
        assert!(
            keys.iter().any(|k| k.starts_with("blobs/sha256/")),
            "{keys:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_sync_skips_reuploading_unchanged_historical_shards() {
        let mut s = spec();
        s.outcomes[0].query = "occurs(JobBooked).within(1h).at(Inbound)".into();
        s.rows = Some(watt_rl_sdk::schema::spec::RowFormat {
            entities: vec!["thread".into()],
            group: None,
        });
        let spec_json = s.to_json();
        let watt_mock = Mock::start(Arc::new(move |method, path, _body, _base| {
            if method.ends_with("GET") && path == "/v1/projects/toy/spec?model=Gen" {
                return json(200, &spec_json);
            }
            if method.ends_with("POST") {
                return json(202, r#"{"ok":true}"#);
            }
            json(404, r#"{"error":"not found"}"#)
        }));

        let r2_objs: Objects = Arc::default();
        let puts: Arc<Mutex<Vec<String>>> = Arc::default();
        let (objs_bg, puts_bg) = (Arc::clone(&r2_objs), Arc::clone(&puts));
        let r2 = Mock::start(Arc::new(move |method, path, body, _base| {
            let key = path
                .split('?')
                .next()
                .unwrap_or("")
                .trim_start_matches("/bucket/")
                .to_string();
            let mut map = objs_bg.lock().unwrap();
            match method {
                "PUT" => {
                    puts_bg.lock().unwrap().push(key.clone());
                    map.insert(key, body.to_vec());
                    (200, vec![], vec![])
                }
                "GET" => map.get(&key).map_or_else(
                    || (404, vec![], b"NoSuchKey".to_vec()),
                    |b| (200, vec![], b.clone()),
                ),
                "HEAD" => map
                    .get(&key)
                    .map_or_else(|| (404, vec![], vec![]), |b| (200, vec![], b.clone())),
                _ => (405, vec![], vec![]),
            }
        }));

        let dir = tmp("cli_sync_incr");
        let rows_path = dir.join("rows.jsonl");
        let write_days = |days: i64| {
            let mut lines = String::new();
            for d in 100..(100 + days) {
                for e in 0..2u64 {
                    let ts = d * 86_400_000 + (e as i64) * 60_000;
                    lines.push_str(&format!(
                        "{{\"kind\":\"Inbound\",\"ts_ms\":{ts},\"thread\":\"t{e}\",\"amount\":10.0,\"channel\":\"Sms\"}}\n"
                    ));
                    lines.push_str(&format!(
                        "{{\"kind\":\"JobBooked\",\"ts_ms\":{},\"thread\":\"t{e}\",\"amount\":25.0,\"channel\":\"Call\"}}\n",
                        ts + 1_000
                    ));
                }
            }
            std::fs::write(&rows_path, &lines).unwrap();
        };
        let watt_home = dir.join("home");
        let run_sync = || {
            cli(
                &["sync", "toy/Gen", rows_path.to_str().unwrap(), "--json"],
                &[
                    ("WATT_BASE_URL", &watt_mock.base),
                    ("WATT_API_KEY", "test-key"),
                    ("WATT_R2_ENDPOINT", &r2.base),
                    ("WATT_R2_BUCKET", "bucket"),
                    ("WATT_R2_ACCESS_KEY_ID", "AK"),
                    ("WATT_R2_SECRET_ACCESS_KEY", "SK"),
                    ("WATT_HOME", watt_home.to_str().unwrap()),
                ],
            )
        };

        // First sync: 15 equal days -> closest 85% boundary puts 13 shards in train+val, 2 in lockbox.
        write_days(15);
        let (ok, out, err) = run_sync();
        assert!(ok, "sync 1 failed: {out} {err}");
        let first_shards: Vec<String> = puts
            .lock()
            .unwrap()
            .iter()
            .filter(|k| k.starts_with("toy-gen/") && k.ends_with(".wt02.zst"))
            .cloned()
            .collect();
        assert_eq!(first_shards.len(), 13, "{first_shards:?}");
        // Verify uploaded shards are valid zstd-compressed WTS1 frames and lockbox uses .wt02.zst.
        let sample_bytes = r2_objs
            .lock()
            .unwrap()
            .get(&first_shards[0])
            .unwrap()
            .clone();
        assert!(
            sample_bytes.starts_with(b"\x28\xb5\x2f\xfd"),
            "uploaded shard must start with zstd magic"
        );
        let decoded = zstd::stream::decode_all(sample_bytes.as_slice()).unwrap();
        assert!(
            decoded.starts_with(b"WTS1"),
            "decompressed shard must start with WTS1 magic"
        );
        let lb_key = r2_objs
            .lock()
            .unwrap()
            .keys()
            .find(|k| k.starts_with("lockboxes/toy/Gen%40") && k.ends_with("/manifest.json"))
            .cloned()
            .expect("lockbox manifest uploaded");
        let lb_json =
            String::from_utf8(r2_objs.lock().unwrap().get(&lb_key).unwrap().clone()).unwrap();
        let lb_manifest = watt_rl_sdk::wire::LockboxManifest::from_json(&lb_json).unwrap();
        assert_eq!(lb_manifest.shards.len(), 2);
        assert!(
            lb_manifest
                .shards
                .iter()
                .all(|s| s.name.ends_with(".wt02.zst")),
            "lockbox shards must be .wt02.zst: {:?}",
            lb_manifest.shards
        );
        puts.lock().unwrap().clear();

        // Second sync: append 2 new days (17 total -> 14 train+val, 3 lockbox) -> none of the 13
        // unchanged historical shards are re-PUT, only the 1 newly exposed shard!
        write_days(17);
        let (ok, out, err) = run_sync();
        assert!(ok, "sync 2 failed: {out} {err}");
        let second_shards: Vec<String> = puts
            .lock()
            .unwrap()
            .iter()
            .filter(|k| k.starts_with("toy-gen/") && k.ends_with(".wt02.zst"))
            .cloned()
            .collect();
        assert!(
            second_shards.iter().all(|k| !first_shards.contains(k)),
            "unchanged historical shards were re-uploaded: {second_shards:?} vs {first_shards:?}"
        );
        assert_eq!(second_shards.len(), 1, "{second_shards:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_sync_uploads_concurrently_and_reports_progress() {
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let mut s = spec();
        s.rows = Some(watt_rl_sdk::schema::spec::RowFormat {
            entities: vec!["thread".into()],
            group: None,
        });
        let spec_json = s.to_json();
        let watt_mock = Mock::start(Arc::new(move |method, path, _body, _base| {
            if method.ends_with("GET") && path == "/v1/projects/toy/spec?model=Gen" {
                return json(200, &spec_json);
            }
            if method.ends_with("POST") {
                return json(202, r#"{"ok":true}"#);
            }
            json(404, r#"{"error":"not found"}"#)
        }));

        // Multi-threaded mock R2 server with slight PUT delay to observe true concurrency.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let r2_base = format!("http://{}", listener.local_addr().unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let r2_objs: Objects = Arc::default();
        let (stop_bg, inf_bg, max_bg, objs_bg) = (
            Arc::clone(&stop),
            Arc::clone(&in_flight),
            Arc::clone(&max_in_flight),
            Arc::clone(&r2_objs),
        );
        let srv = std::thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let (inf, max, objs) = (
                            Arc::clone(&inf_bg),
                            Arc::clone(&max_bg),
                            Arc::clone(&objs_bg),
                        );
                        workers.push(std::thread::spawn(move || {
                            let route: Box<Route> = Box::new(move |method, path, body, _base| {
                                let key = path
                                    .split('?')
                                    .next()
                                    .unwrap_or("")
                                    .trim_start_matches("/bucket/")
                                    .to_string();
                                match method {
                                    "PUT" => {
                                        let cur = inf.fetch_add(1, Ordering::SeqCst) + 1;
                                        max.fetch_max(cur, Ordering::SeqCst);
                                        std::thread::sleep(Duration::from_millis(25));
                                        objs.lock().unwrap().insert(key, body.to_vec());
                                        inf.fetch_sub(1, Ordering::SeqCst);
                                        (200, vec![], vec![])
                                    }
                                    "GET" => objs.lock().unwrap().get(&key).map_or_else(
                                        || (404, vec![], b"NoSuchKey".to_vec()),
                                        |b| (200, vec![], b.clone()),
                                    ),
                                    "HEAD" => objs.lock().unwrap().get(&key).map_or_else(
                                        || (404, vec![], vec![]),
                                        |b| (200, vec![], b.clone()),
                                    ),
                                    _ => (405, vec![], vec![]),
                                }
                            });
                            handle(stream, &*route, "");
                        }));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(2)),
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        // 17-year span (6,200 days, sampled every 5 days = 1,240 rows): coalesces to ~207 30-day shards.
        let dir = tmp("cli_sync_17y_par");
        let rows_path = dir.join("rows.jsonl");
        let mut lines = String::new();
        let start = 14_245 * 86_400_000i64;
        for step in 0..1_240i64 {
            let ts = start + step * 5 * 86_400_000 + 1_000;
            let k = if step % 2 == 0 {
                "Inbound"
            } else {
                "JobBooked"
            };
            lines.push_str(&format!(
                "{{\"kind\":\"{k}\",\"ts_ms\":{ts},\"thread\":\"t{}\",\"amount\":10.0,\"channel\":\"Sms\"}}\n",
                step % 4
            ));
        }
        std::fs::write(&rows_path, &lines).unwrap();
        let watt_home = dir.join("home");

        let (ok, stdout, stderr) = cli(
            &["sync", "toy/Gen", rows_path.to_str().unwrap(), "--json"],
            &[
                ("WATT_BASE_URL", &watt_mock.base),
                ("WATT_API_KEY", "test-key"),
                ("WATT_R2_ENDPOINT", &r2_base),
                ("WATT_R2_BUCKET", "bucket"),
                ("WATT_R2_ACCESS_KEY_ID", "AK"),
                ("WATT_R2_SECRET_ACCESS_KEY", "SK"),
                ("WATT_HOME", watt_home.to_str().unwrap()),
            ],
        );
        stop.store(true, Ordering::Release);
        let _ = srv.join();

        assert!(
            ok,
            "17y parallel sync failed: stdout={stdout} stderr={stderr}"
        );
        let v = parse(&stdout).expect("stdout must stay pure JSON");
        assert_eq!(get(&v, "n_records"), &Value::Num("1240".into()));
        let peak = max_in_flight.load(Ordering::SeqCst);
        assert!(
            peak >= 4,
            "expected parallel uploads, got max_in_flight={peak}"
        );
        let shard_count = r2_objs
            .lock()
            .unwrap()
            .keys()
            .filter(|k| k.starts_with("toy-gen/") && k.ends_with(".wt02.zst"))
            .count();
        assert!(
            (140..=190).contains(&shard_count),
            "17y train+val shards should coalesce to ~175 30d shards, got {shard_count}"
        );
        assert!(
            stderr.contains(&format!("[sync] upload {shard_count}/{shard_count}")),
            "missing live upload progress on stderr: {stderr}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_out_and_relabel_batch_roundtrip_into_overlay() {
        use watt_rl_sdk::fnv1a_64;
        use watt_rl_sdk::mind::tenant_id;
        use watt_rl_sdk::schema::spec::{DisagreementRow, EvalDisagreements, JobDisagreements};

        let tid0 = u64::from(tenant_id(fnv1a_64(b"thread:t0")));
        let tid1 = u64::from(tenant_id(fnv1a_64(b"thread:t1")));
        let row =
            |entity: u64, ts_ms: i64, label: f64, score: f64, confidence: f64| DisagreementRow {
                event_ref: format!("shard-0#{entity}"),
                entity,
                ts_ms,
                label,
                score,
                confidence,
            };
        let doc = JobDisagreements {
            schema: 1,
            job_id: "job-7".into(),
            heads: vec![
                EvalDisagreements {
                    head: "amount".into(),
                    rows: vec![
                        row(tid1, 2_000, 0.0, 0.91, 0.91),
                        row(tid0, 1_000, 1.0, 0.02, 0.98),
                        row(999, 3_000, 1.0, 0.30, 0.40),
                    ],
                },
                EvalDisagreements {
                    head: "churn".into(),
                    rows: vec![row(tid0, 1_000, 1.0, 0.05, 0.95)],
                },
            ],
            candidate: None,
        };
        let served = doc.to_json();
        let mc = Mock::start(Arc::new(move |_m, path, _b, _base| {
            if path == "/v1/train/jobs/7/disagreements" {
                json(200, &served)
            } else {
                json(404, r#"{"error":"not found"}"#)
            }
        }));
        let mc_env = [("WATT_BASE_URL", mc.base.as_str()), ("WATT_API_KEY", "tok")];
        let dir = tmp("cli_audit_relabel_batch");
        let batch = dir.join("sub/batch.jsonl");
        let bp = batch.display().to_string();

        // 1. Export top-2 disagreements per head as a ready-to-fill JSONL template.
        let (ok, out, err) = cli(
            &[
                "audit", "toy", "job-7", "--top", "2", "--out", &bp, "--json",
            ],
            &mc_env,
        );
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        assert_eq!(get(&v, "job_id"), &Value::Str("job-7".into()));
        assert_eq!(get(&v, "out"), &Value::Str(bp.clone()));
        assert_eq!(n(get(&v, "written")), 3.0);
        let raw_lines: Vec<String> = std::fs::read_to_string(&batch)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(raw_lines.len(), 3);
        let first = parse(&raw_lines[0]).unwrap();
        assert_eq!(n(get(&first, "entity")), tid0 as f64);
        assert_eq!(n(get(&first, "ts_ms")), 1_000.0);
        assert_eq!(get(&first, "head"), &Value::Str("amount".into()));
        assert_eq!(n(get(&first, "pred")), 0.02);
        assert_eq!(n(get(&first, "label")), 1.0);
        assert_eq!(
            get(&first, "event_ref"),
            &Value::Str(format!("shard-0#{tid0}"))
        );
        assert_eq!(get(&first, "score"), &Value::Null);
        assert_eq!(get(&first, "reason"), &Value::Null);

        // 2. Agent scores rows 0 and 2 in-session, leaves row 1 as score: null.
        let scored_lines = [
            raw_lines[0]
                .replace("\"score\":null", "\"score\":0.92")
                .replace("\"reason\":null", "\"reason\":\"clear positive\""),
            raw_lines[1].clone(),
            raw_lines[2].replace("\"score\":null", "\"score\":0.15"),
        ];
        std::fs::write(&batch, format!("{}\n", scored_lines.join("\n"))).unwrap();

        // 3. `watt-rl relabel --batch` skips null rows, writes default `<stem>.overlay.jsonl`.
        let (ok, out, err) = cli(&["relabel", "--batch", &bp, "--json"], &[]);
        assert!(ok, "{err}");
        let v = parse(&out).unwrap();
        let default_overlay = dir.join("sub/batch.overlay.jsonl");
        assert_eq!(
            get(&v, "out"),
            &Value::Str(default_overlay.display().to_string())
        );
        assert_eq!(n(get(&v, "applied")), 2.0);
        assert_eq!(n(get(&v, "skipped")), 1.0);
        assert_eq!(n(get(get(&v, "heads"), "amount")), 1.0);
        assert_eq!(n(get(get(&v, "heads"), "churn")), 1.0);

        // Text output also shows counts cleanly.
        let (ok, text, err) = cli(&["relabel", "--batch", &bp], &[]);
        assert!(ok, "{err}");
        assert!(
            text.contains("applied: 2") && text.contains("skipped: 1"),
            "{text}"
        );

        // --field overrides target field name and merges onto base rows keyed by `thread`!
        let ov_path = dir.join("distill.jsonl");
        let ovp = ov_path.display().to_string();
        let (ok, _, err) = cli(
            &[
                "relabel", "--batch", &bp, "--out", &ovp, "--field", "amount",
            ],
            &[],
        );
        assert!(ok, "{err}");
        let mut spec = spec();
        spec.rows = Some(watt_rl_sdk::schema::spec::RowFormat {
            entities: vec!["thread".into()],
            group: None,
        });
        let base_path = dir.join("rows.jsonl");
        std::fs::write(
            &base_path,
            concat!(
                r#"{"kind":"Inbound","ts_ms":1000,"thread":"t0","amount":10.0,"channel":"Sms"}"#,
                "\n",
                r#"{"kind":"Inbound","ts_ms":2000,"thread":"t1","amount":20.0,"channel":"Call"}"#,
                "\n",
            ),
        )
        .unwrap();
        let (evs, _, stats) = watt_client::rows::load_rows_with_overlays(
            &spec,
            std::slice::from_ref(&base_path),
            std::slice::from_ref(&ov_path),
        )
        .unwrap();
        assert_eq!(
            stats.merged, 2,
            "both tenant_id overlay rows matched t0@1000"
        );
        assert_eq!(stats.unmatched, 0);
        // Latest overlay row on t0@1000 wrote amount=0.15 (overwriting base 10.0).
        let want0 = watt_client::rows::parse_row(
            &spec,
            spec.rows.as_ref().unwrap(),
            r#"{"kind":"Inbound","ts_ms":1000,"thread":"t0","amount":0.15,"channel":"Sms"}"#,
        )
        .unwrap();
        assert_eq!(evs[0].features(), want0.features());

        // Validation: non-numeric score fails with file:line, --strict fails when 0 scored.
        let bad_score = dir.join("bad.jsonl");
        std::fs::write(
            &bad_score,
            r#"{"entity":1,"ts_ms":1000,"head":"amount","score":"nope"}"#,
        )
        .unwrap();
        let (ok, _, err) = cli(&["relabel", "--batch", bad_score.to_str().unwrap()], &[]);
        assert!(
            !ok && err.contains(":1:") && err.contains("finite number"),
            "{err}"
        );
        let all_null = dir.join("nulls.jsonl");
        std::fs::write(
            &all_null,
            r#"{"entity":1,"ts_ms":1000,"head":"amount","score":null}"#,
        )
        .unwrap();
        let (ok, _, err) = cli(
            &["relabel", "--batch", all_null.to_str().unwrap(), "--strict"],
            &[],
        );
        assert!(!ok && err.contains("no scored rows"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn relabel_and_timeline_read_zstd_wt02_shards() {
        let d = fixture("zst_cli");
        let (tape_plain, spec) = (d.join("tape"), d.join("spec.json"));
        let (ok1, relabel_plain, err1) = cli(
            &[
                "relabel",
                "--tape",
                tape_plain.to_str().unwrap(),
                "--spec",
                spec.to_str().unwrap(),
                "--json",
            ],
            &[],
        );
        assert!(ok1, "{err1}");
        let (ok2, timeline_plain, err2) = cli(
            &[
                "timeline",
                "--tape",
                tape_plain.to_str().unwrap(),
                "--spec",
                spec.to_str().unwrap(),
                "2",
                "--json",
            ],
            &[],
        );
        assert!(ok2, "{err2}");

        let tape_zst = d.join("tape_zst");
        std::fs::create_dir_all(&tape_zst).unwrap();
        for entry in std::fs::read_dir(&tape_plain).unwrap() {
            let p = entry.unwrap().path();
            let raw = std::fs::read(&p).unwrap();
            let zst = zstd::stream::encode_all(raw.as_slice(), 1).unwrap();
            let name = format!("{}.zst", p.file_name().unwrap().to_str().unwrap());
            std::fs::write(tape_zst.join(name), zst).unwrap();
        }
        let (ok3, relabel_zst, err3) = cli(
            &[
                "relabel",
                "--tape",
                tape_zst.to_str().unwrap(),
                "--spec",
                spec.to_str().unwrap(),
                "--json",
            ],
            &[],
        );
        assert!(ok3, "{err3}");
        let (ok4, timeline_zst, err4) = cli(
            &[
                "timeline",
                "--tape",
                tape_zst.to_str().unwrap(),
                "--spec",
                spec.to_str().unwrap(),
                "2",
                "--json",
            ],
            &[],
        );
        assert!(ok4, "{err4}");
        assert_eq!(relabel_plain, relabel_zst);
        assert_eq!(timeline_plain, timeline_zst);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn fetch_lockbox_downloads_shards_in_parallel() {
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use watt_client::{ContentStore, DatasetCache, R2Config};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let r2_base = format!("http://{}", listener.local_addr().unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let objs: Objects = Arc::default();
        let (stop_bg, inf_bg, max_bg, objs_bg) = (
            Arc::clone(&stop),
            Arc::clone(&in_flight),
            Arc::clone(&max_in_flight),
            Arc::clone(&objs),
        );
        let srv = std::thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let (inf, max, objs) = (
                            Arc::clone(&inf_bg),
                            Arc::clone(&max_bg),
                            Arc::clone(&objs_bg),
                        );
                        workers.push(std::thread::spawn(move || {
                            let route: Box<Route> = Box::new(move |method, path, body, _base| {
                                let key = path
                                    .split('?')
                                    .next()
                                    .unwrap_or("")
                                    .trim_start_matches("/bucket/")
                                    .to_string();
                                match method {
                                    "PUT" => {
                                        objs.lock().unwrap().insert(key, body.to_vec());
                                        (200, vec![], vec![])
                                    }
                                    "GET" => {
                                        if key.starts_with("blobs/") {
                                            let cur = inf.fetch_add(1, Ordering::SeqCst) + 1;
                                            max.fetch_max(cur, Ordering::SeqCst);
                                            std::thread::sleep(Duration::from_millis(30));
                                            inf.fetch_sub(1, Ordering::SeqCst);
                                        }
                                        objs.lock().unwrap().get(&key).map_or_else(
                                            || (404, vec![], b"NoSuchKey".to_vec()),
                                            |b| (200, vec![], b.clone()),
                                        )
                                    }
                                    "HEAD" => objs.lock().unwrap().get(&key).map_or_else(
                                        || (404, vec![], vec![]),
                                        |b| (200, vec![], b.clone()),
                                    ),
                                    _ => (405, vec![], vec![]),
                                }
                            });
                            handle(stream, &*route, "");
                        }));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(2)),
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        let dir = tmp("par_lockbox_fetch");
        let shard_paths: Vec<PathBuf> = (0..6)
            .map(|i| {
                let p = dir.join(format!("00179625600000{i}.wt02.zst"));
                let payload = format!("WTS1-shard-payload-{i}-{}", "x".repeat(4096));
                let zst = zstd::stream::encode_all(payload.as_bytes(), 1).unwrap();
                std::fs::write(&p, zst).unwrap();
                p
            })
            .collect();
        let r2 = R2Config {
            endpoint: r2_base,
            bucket: "bucket".into(),
            access_key_id: "AK".into(),
            secret_access_key: "SK".into(),
        };
        let writer = ContentStore::new(r2.clone())
            .with_cache(DatasetCache::new(dir.join("cache_w"), 64 << 20));
        let (m, _) = writer
            .seal_lockbox("toy", "Gen", &shard_paths, "lockbox_days=14", false)
            .unwrap();

        let cold =
            ContentStore::new(r2).with_cache(DatasetCache::new(dir.join("cache_r"), 64 << 20));
        let (fm, fetched) = cold.fetch_lockbox(&m.version_id).unwrap();
        stop.store(true, Ordering::Release);
        let _ = srv.join();

        assert_eq!(fm.version_id, m.version_id);
        assert_eq!(fetched.len(), 6);
        for (i, (name, path)) in fetched.iter().enumerate() {
            assert_eq!(name, &format!("00179625600000{i}.wt02.zst"));
            let raw = zstd::stream::decode_all(std::fs::read(path).unwrap().as_slice()).unwrap();
            assert!(raw.starts_with(format!("WTS1-shard-payload-{i}-").as_bytes()));
        }
        assert!(
            max_in_flight.load(Ordering::SeqCst) >= 2,
            "expected parallel lockbox fetch, got max_in_flight={}",
            max_in_flight.load(Ordering::SeqCst)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn watt_rl_sync_keyless_presigned_uploads_without_r2_creds() {
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let mut s = spec();
        s.outcomes[0].query = "occurs(JobBooked).within(1h).at(Inbound)".into();
        s.rows = Some(watt_rl_sdk::schema::spec::RowFormat {
            entities: vec!["thread".into()],
            group: None,
        });
        let spec_json = s.to_json();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let objs: Objects = Arc::default();
        let put_keys: Arc<Mutex<Vec<String>>> = Arc::default();
        let datasets_posted: Arc<Mutex<Vec<String>>> = Arc::default();

        let (stop_bg, inf_bg, max_bg, objs_bg, puts_bg, ds_bg, base_bg, spec_bg) = (
            Arc::clone(&stop),
            Arc::clone(&in_flight),
            Arc::clone(&max_in_flight),
            Arc::clone(&objs),
            Arc::clone(&put_keys),
            Arc::clone(&datasets_posted),
            base.clone(),
            spec_json.clone(),
        );
        let srv = std::thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let (inf, max, objs, puts, ds, base, spec_json) = (
                            Arc::clone(&inf_bg),
                            Arc::clone(&max_bg),
                            Arc::clone(&objs_bg),
                            Arc::clone(&puts_bg),
                            Arc::clone(&ds_bg),
                            base_bg.clone(),
                            spec_bg.clone(),
                        );
                        workers.push(std::thread::spawn(move || {
                            let route: Box<Route> = Box::new(move |method, path, body, _base| {
                                let verb = method.rsplit(':').next().unwrap_or(method);
                                if verb == "GET" && path == "/v1/projects/toy/spec?model=Gen" {
                                    return json(200, &spec_json);
                                }
                                if verb == "POST" && path == "/v1/datasets/presign" {
                                    let req: serde_json::Value =
                                        serde_json::from_slice(body).unwrap();
                                    let proj = req["project"].as_str().unwrap();
                                    let mut out = Vec::new();
                                    for o in req["objects"].as_array().unwrap() {
                                        let key = o["key"].as_str().unwrap();
                                        let overwrite = o["overwrite"].as_bool().unwrap_or(false);
                                        let want_bytes = o["bytes"].as_u64();
                                        let full = format!("{proj}/{key}");
                                        let exists = !overwrite
                                            && objs.lock().unwrap().get(&full).is_some_and(|b| {
                                                want_bytes.is_none_or(|n| b.len() as u64 == n)
                                            });
                                        if exists {
                                            out.push(serde_json::json!({
                                                "key": key,
                                                "status": "exists",
                                                "put_url": null
                                            }));
                                        } else {
                                            out.push(serde_json::json!({
                                                "key": key,
                                                "status": "upload",
                                                "put_url": format!("{base}/r2/{full}")
                                            }));
                                        }
                                    }
                                    return json(
                                        200,
                                        &serde_json::json!({
                                            "project": proj,
                                            "manifest_url": format!("r2://{proj}/manifest.json"),
                                            "expires_in_secs": 600,
                                            "objects": out
                                        })
                                        .to_string(),
                                    );
                                }
                                if verb == "POST" && path == "/v1/datasets/presign-get" {
                                    let req: serde_json::Value =
                                        serde_json::from_slice(body).unwrap();
                                    let proj = req["project"].as_str().unwrap_or("");
                                    assert!(
                                        proj != "blobs" && proj != "lockboxes",
                                        "sync must never presign-get `{proj}`"
                                    );
                                    let out: Vec<_> = req["keys"]
                                        .as_array()
                                        .unwrap()
                                        .iter()
                                        .map(|k| {
                                            let ks = k.as_str().unwrap();
                                            serde_json::json!({
                                                "key": ks,
                                                "get_url": format!("{base}/r2/{proj}/{ks}")
                                            })
                                        })
                                        .collect();
                                    return json(
                                        200,
                                        &serde_json::json!({
                                            "expires_in_secs": 600,
                                            "objects": out
                                        })
                                        .to_string(),
                                    );
                                }
                                if let Some(full) = path.strip_prefix("/r2/") {
                                    return match verb {
                                        "PUT" => {
                                            if full.ends_with(".wt02.zst") {
                                                let cur = inf.fetch_add(1, Ordering::SeqCst) + 1;
                                                max.fetch_max(cur, Ordering::SeqCst);
                                                std::thread::sleep(Duration::from_millis(20));
                                                inf.fetch_sub(1, Ordering::SeqCst);
                                            }
                                            puts.lock().unwrap().push(full.to_string());
                                            objs.lock()
                                                .unwrap()
                                                .insert(full.to_string(), body.to_vec());
                                            (200, vec![], vec![])
                                        }
                                        "GET" => objs.lock().unwrap().get(full).map_or_else(
                                            || (404, vec![], b"NoSuchKey".to_vec()),
                                            |b| (200, vec![], b.clone()),
                                        ),
                                        _ => (405, vec![], vec![]),
                                    };
                                }
                                if verb == "POST" && path == "/v1/rl/datasets" {
                                    ds.lock()
                                        .unwrap()
                                        .push(String::from_utf8_lossy(body).into_owned());
                                    return json(202, r#"{"ok":true}"#);
                                }
                                if verb == "POST" {
                                    return json(202, r#"{"ok":true}"#);
                                }
                                json(404, r#"{"error":"not found"}"#)
                            });
                            handle(stream, &*route, "");
                        }));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(2)),
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        let dir = tmp("cli_sync_keyless_presigned");
        let rows_path = dir.join("rows.jsonl");
        let write_days = |days: i64| {
            let mut lines = String::new();
            for d in 100..(100 + days) {
                for e in 0..2u64 {
                    let ts = d * 86_400_000 + (e as i64) * 60_000;
                    lines.push_str(&format!(
                        "{{\"kind\":\"Inbound\",\"ts_ms\":{ts},\"thread\":\"t{e}\",\"amount\":10.0,\"channel\":\"Sms\"}}\n"
                    ));
                    lines.push_str(&format!(
                        "{{\"kind\":\"JobBooked\",\"ts_ms\":{},\"thread\":\"t{e}\",\"amount\":25.0,\"channel\":\"Call\"}}\n",
                        ts + 1_000
                    ));
                }
            }
            std::fs::write(&rows_path, &lines).unwrap();
        };
        let watt_home = dir.join("home");
        let run_sync = || {
            // Zero WATT_R2_* env vars — keyless presigned uploads using WATT_API_KEY only!
            cli(
                &["sync", "toy/Gen", rows_path.to_str().unwrap(), "--json"],
                &[
                    ("WATT_BASE_URL", &base),
                    ("WATT_API_KEY", "test-key"),
                    ("WATT_HOME", watt_home.to_str().unwrap()),
                ],
            )
        };

        // Sync 1: 15 days -> 13 train+val .wt02.zst shards + 2 lockbox .wt02.zst shards + manifests.
        write_days(15);
        let (ok, out, err) = run_sync();
        assert!(ok, "keyless sync 1 failed: out={out} err={err}");
        let v = parse(&out).unwrap();
        assert_eq!(get(&v, "n_records"), &Value::Num("60".into()));
        let first_shards: Vec<String> = put_keys
            .lock()
            .unwrap()
            .iter()
            .filter(|k| k.starts_with("toy-gen/") && k.ends_with(".wt02.zst"))
            .cloned()
            .collect();
        assert_eq!(first_shards.len(), 13, "{first_shards:?}");
        assert!(
            max_in_flight.load(Ordering::SeqCst) >= 2,
            "expected parallel presigned uploads, got max_in_flight={}",
            max_in_flight.load(Ordering::SeqCst)
        );
        // Verify zstd payload, lockbox manifest, and DatasetEvent.
        let sample = objs.lock().unwrap().get(&first_shards[0]).unwrap().clone();
        assert!(sample.starts_with(b"\x28\xb5\x2f\xfd"));
        let raw = zstd::stream::decode_all(sample.as_slice()).unwrap();
        assert!(raw.starts_with(b"WTS1"));
        let lb_key = objs
            .lock()
            .unwrap()
            .keys()
            .find(|k| k.starts_with("lockboxes/toy/Gen@") && k.ends_with("/manifest.json"))
            .cloned()
            .expect("lockbox manifest uploaded via presign");
        let lb_json =
            String::from_utf8(objs.lock().unwrap().get(&lb_key).unwrap().clone()).unwrap();
        let lb_manifest = watt_rl_sdk::wire::LockboxManifest::from_json(&lb_json).unwrap();
        assert_eq!(lb_manifest.shards.len(), 2);
        assert!(lb_manifest
            .shards
            .iter()
            .all(|sh| sh.name.ends_with(".wt02.zst")));
        assert_eq!(datasets_posted.lock().unwrap().len(), 1);
        put_keys.lock().unwrap().clear();

        // Sync 2: append 2 days -> 13 unchanged historical shards hit `status: "exists"`, only 1 PUT!
        write_days(17);
        let (ok, out, err) = run_sync();
        stop.store(true, Ordering::Release);
        let _ = srv.join();
        assert!(ok, "keyless sync 2 failed: out={out} err={err}");
        let second_shards: Vec<String> = put_keys
            .lock()
            .unwrap()
            .iter()
            .filter(|k| k.starts_with("toy-gen/") && k.ends_with(".wt02.zst"))
            .cloned()
            .collect();
        assert!(
            second_shards.iter().all(|k| !first_shards.contains(k)),
            "unchanged historical shards re-uploaded: {second_shards:?}"
        );
        assert_eq!(second_shards.len(), 1, "{second_shards:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn watt_rl_sync_binary_wt02_and_incremental_append_reuses_history_and_lockbox() {
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use watt_client::{TapeSyncWriter, DAY_MS};
        use watt_rl_sdk::tape::{RecordKind, TapeRecordBuilder};

        let mut s = spec();
        s.outcomes[0].query = "occurs(JobBooked).within(1h).at(Inbound)".into();
        s.rows = Some(watt_rl_sdk::schema::spec::RowFormat {
            entities: vec!["thread".into()],
            group: None,
        });
        let spec_json = s.to_json();
        let sh = u64::from_str_radix(&s.events.schema_hash, 16).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let objs: Objects = Arc::default();
        let put_keys: Arc<Mutex<Vec<String>>> = Arc::default();
        let datasets_posted: Arc<Mutex<Vec<String>>> = Arc::default();

        let (stop_bg, objs_bg, puts_bg, ds_bg, base_bg, spec_bg) = (
            Arc::clone(&stop),
            Arc::clone(&objs),
            Arc::clone(&put_keys),
            Arc::clone(&datasets_posted),
            base.clone(),
            spec_json.clone(),
        );
        let srv = std::thread::spawn(move || {
            let mut workers = Vec::new();
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let (objs, puts, ds, base, spec_json) = (
                            Arc::clone(&objs_bg),
                            Arc::clone(&puts_bg),
                            Arc::clone(&ds_bg),
                            base_bg.clone(),
                            spec_bg.clone(),
                        );
                        workers.push(std::thread::spawn(move || {
                            let route: Box<Route> = Box::new(move |method, path, body, _base| {
                                let verb = method.rsplit(':').next().unwrap_or(method);
                                if verb == "GET" && path == "/v1/projects/toy/spec?model=Gen" {
                                    return json(200, &spec_json);
                                }
                                if verb == "POST" && path == "/v1/datasets/presign" {
                                    let req: serde_json::Value =
                                        serde_json::from_slice(body).unwrap();
                                    let proj = req["project"].as_str().unwrap();
                                    let mut out = Vec::new();
                                    for o in req["objects"].as_array().unwrap() {
                                        let key = o["key"].as_str().unwrap();
                                        let overwrite = o["overwrite"].as_bool().unwrap_or(false);
                                        let want_bytes = o["bytes"].as_u64();
                                        let full = format!("{proj}/{key}");
                                        let exists = !overwrite
                                            && objs.lock().unwrap().get(&full).is_some_and(|b| {
                                                want_bytes.is_none_or(|n| b.len() as u64 == n)
                                            });
                                        if exists {
                                            out.push(serde_json::json!({
                                                "key": key,
                                                "status": "exists",
                                                "put_url": null
                                            }));
                                        } else {
                                            out.push(serde_json::json!({
                                                "key": key,
                                                "status": "upload",
                                                "put_url": format!("{base}/r2/{full}")
                                            }));
                                        }
                                    }
                                    return json(
                                        200,
                                        &serde_json::json!({
                                            "project": proj,
                                            "manifest_url": format!("r2://{proj}/manifest.json"),
                                            "expires_in_secs": 600,
                                            "objects": out
                                        })
                                        .to_string(),
                                    );
                                }
                                if verb == "POST" && path == "/v1/datasets/presign-get" {
                                    let req: serde_json::Value =
                                        serde_json::from_slice(body).unwrap();
                                    let proj = req["project"].as_str().unwrap_or("");
                                    let out: Vec<_> = req["keys"]
                                        .as_array()
                                        .unwrap()
                                        .iter()
                                        .map(|k| {
                                            let ks = k.as_str().unwrap();
                                            serde_json::json!({
                                                "key": ks,
                                                "get_url": format!("{base}/r2/{proj}/{ks}")
                                            })
                                        })
                                        .collect();
                                    return json(
                                        200,
                                        &serde_json::json!({
                                            "expires_in_secs": 600,
                                            "objects": out
                                        })
                                        .to_string(),
                                    );
                                }
                                if let Some(full) = path.strip_prefix("/r2/") {
                                    return match verb {
                                        "PUT" => {
                                            puts.lock().unwrap().push(full.to_string());
                                            objs.lock()
                                                .unwrap()
                                                .insert(full.to_string(), body.to_vec());
                                            (200, vec![], vec![])
                                        }
                                        "GET" => objs.lock().unwrap().get(full).map_or_else(
                                            || (404, vec![], b"NoSuchKey".to_vec()),
                                            |b| (200, vec![], b.clone()),
                                        ),
                                        _ => (405, vec![], vec![]),
                                    };
                                }
                                if verb == "POST" && path == "/v1/rl/datasets" {
                                    ds.lock()
                                        .unwrap()
                                        .push(String::from_utf8_lossy(body).into_owned());
                                    return json(202, r#"{"ok":true}"#);
                                }
                                if verb == "POST" {
                                    return json(202, r#"{"ok":true}"#);
                                }
                                json(404, r#"{"error":"not found"}"#)
                            });
                            handle(stream, &*route, "");
                        }));
                    }
                    Err(_) => std::thread::sleep(Duration::from_millis(2)),
                }
            }
            for w in workers {
                let _ = w.join();
            }
        });

        let dir = tmp("cli_sync_wt02_append");
        let watt_home = dir.join("home");
        let write_zst_days = |sub: &str, days: &[i64], schema_hash: u64| -> PathBuf {
            let d = dir.join(sub);
            let mut w =
                TapeSyncWriter::open_daily(&d, &s, watt_client::SplitBounds::default()).unwrap();
            let mut rec = Vec::new();
            let mut slot = vec![0.0f32; s.events.obs_dim as usize];
            slot[0] = 10.0;
            for &day in days {
                for e in 0..2u64 {
                    let ts = day * DAY_MS + (e as i64) * 60_000;
                    let tid = watt_rl_sdk::mind::tenant_id(e + 1);
                    for (stream_id, dt) in [(0u16, 0i64), (1u16, 1_000i64)] {
                        let b = TapeRecordBuilder::new(RecordKind::Event, ts + dt)
                            .tenant(tid)
                            .stream(stream_id)
                            .schema_hash(schema_hash)
                            .features(&slot);
                        b.encode_into(&mut rec).unwrap();
                        w.push_raw_record(ts + dt, tid, false, &rec).unwrap();
                    }
                }
            }
            w.finish_shards().unwrap();
            d
        };

        let env = [
            ("WATT_BASE_URL", base.as_str()),
            ("WATT_API_KEY", "test-key"),
            ("WATT_HOME", watt_home.to_str().unwrap()),
        ];

        // 1. Initial full sync from binary .wt02.zst shards: days 100..112 (TV) + 114..116 (lockbox).
        let init_days: Vec<i64> = (100..112).chain(114..116).collect();
        let init_dir = write_zst_days("init", &init_days, sh);
        let val_from = (109 * DAY_MS).to_string();
        let lb_from = (114 * DAY_MS).to_string();
        let (ok, out, err) = cli(
            &[
                "sync",
                "toy/Gen",
                init_dir.to_str().unwrap(),
                "--val-from-ms",
                &val_from,
                "--lockbox-from-ms",
                &lb_from,
                "--json",
            ],
            &env,
        );
        assert!(ok, "binary full sync failed: out={out} err={err}");
        let v1 = parse(&out).unwrap();
        assert_eq!(get(&v1, "n_train"), &Value::Num("36".into()));
        assert_eq!(get(&v1, "n_val"), &Value::Num("12".into()));
        assert_eq!(get(&v1, "n_lockbox"), &Value::Num("8".into()));
        let lb_v1 = get(&v1, "lockbox_version").clone();
        put_keys.lock().unwrap().clear();

        // 2. Append day 112 (falls in val, < lockbox_from_ms): 12 historical shards + lockbox 100% reused!
        let day112_dir = write_zst_days("day112", &[112], sh);
        let (ok, out, err) = cli(
            &[
                "sync",
                "toy/Gen",
                day112_dir.to_str().unwrap(),
                "--append",
                "--json",
            ],
            &env,
        );
        assert!(ok, "append day 112 failed: out={out} err={err}");
        let v2 = parse(&out).unwrap();
        assert_eq!(get(&v2, "n_train"), &Value::Num("36".into()));
        assert_eq!(get(&v2, "n_val"), &Value::Num("16".into()));
        assert_eq!(get(&v2, "n_lockbox"), &Value::Num("8".into()));
        assert_eq!(get(&v2, "reused_shards"), &Value::Num("12".into()));
        assert_eq!(get(&v2, "uploaded_shards"), &Value::Num("1".into()));
        assert_eq!(get(&v2, "reused_lockbox"), &Value::Bool(true));
        assert_eq!(get(&v2, "lockbox_version"), &lb_v1);
        let puts2 = put_keys.lock().unwrap().clone();
        let tv_puts2: Vec<_> = puts2
            .iter()
            .filter(|k| k.starts_with("toy-gen/") && k.ends_with(".wt02.zst"))
            .collect();
        assert_eq!(tv_puts2.len(), 1, "only day 112 shard uploaded: {puts2:?}");
        assert!(
            !puts2.iter().any(|k| k.starts_with("lockboxes/")),
            "sealed lockbox must not be re-uploaded when reused: {puts2:?}"
        );
        put_keys.lock().unwrap().clear();

        // 3. Rolling daily append: advance --lockbox-from-ms to day 115 with days 114..117.
        // All 13 earlier TV shards (100..112) stay untouched; day 114 joins val; days 115..116 seal new lockbox.
        let roll_dir = write_zst_days("roll", &[114, 115, 116], sh);
        let lb_from_next = (115 * DAY_MS).to_string();
        let (ok, out, err) = cli(
            &[
                "sync",
                "toy/Gen",
                roll_dir.to_str().unwrap(),
                "--lockbox-from-ms",
                &lb_from_next,
                "--append",
                "--json",
            ],
            &env,
        );
        assert!(ok, "rolling append failed: out={out} err={err}");
        let v3 = parse(&out).unwrap();
        assert_eq!(get(&v3, "n_train"), &Value::Num("36".into()));
        assert_eq!(get(&v3, "n_val"), &Value::Num("20".into()));
        assert_eq!(get(&v3, "n_lockbox"), &Value::Num("8".into()));
        assert_eq!(get(&v3, "reused_shards"), &Value::Num("13".into()));
        assert_eq!(get(&v3, "uploaded_shards"), &Value::Num("1".into()));
        assert_eq!(get(&v3, "reused_lockbox"), &Value::Bool(false));
        assert_ne!(get(&v3, "lockbox_version"), &lb_v1);
        let puts3 = put_keys.lock().unwrap().clone();
        let tv_puts3: Vec<_> = puts3
            .iter()
            .filter(|k| k.starts_with("toy-gen/") && k.ends_with(".wt02.zst"))
            .collect();
        assert_eq!(
            tv_puts3.len(),
            1,
            "only day 114 TV shard uploaded: {puts3:?}"
        );

        // 4. Reject overlapping timestamp on --append.
        let overlap_dir = write_zst_days("overlap", &[110], sh);
        let (ok, out, err) = cli(
            &[
                "sync",
                "toy/Gen",
                overlap_dir.to_str().unwrap(),
                "--append",
                "--json",
            ],
            &env,
        );
        assert!(
            !ok && format!("{out}{err}").contains("overlapping existing shard"),
            "expected overlap error: out={out} err={err}"
        );

        // 5. Reject partial append into existing lockbox without advancing --lockbox-from-ms.
        let partial_lb = write_zst_days("partial_lb", &[116], sh);
        let (ok, out, err) = cli(
            &[
                "sync",
                "toy/Gen",
                partial_lb.to_str().unwrap(),
                "--append",
                "--json",
            ],
            &env,
        );
        assert!(
            !ok && format!("{out}{err}")
                .contains("cannot partially append into existing sealed lockbox"),
            "expected partial lockbox error: out={out} err={err}"
        );

        // 6. Reject wrong schema_hash in .wt02.zst on --append.
        let bad_schema = write_zst_days("bad_schema", &[117], sh ^ 0xdead);
        let (ok, out, err) = cli(
            &[
                "sync",
                "toy/Gen",
                bad_schema.to_str().unwrap(),
                "--append",
                "--json",
            ],
            &env,
        );
        stop.store(true, Ordering::Release);
        let _ = srv.join();
        assert!(
            !ok && format!("{out}{err}").contains("record schema_hash"),
            "expected schema mismatch error: out={out} err={err}"
        );

        assert_eq!(datasets_posted.lock().unwrap().len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
