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
