//! R2 champion registry watcher & hot-reload attachment (`ChampionWatcher::attach`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use watt_rl_sdk::event::Event;
use watt_rl_sdk::mind::Mind;
use watt_rl_sdk::wire::ChampionInstalled;
use watt_rl_sdk::{ChampionManifest, PolicyError, CHAMPION_MANIFEST_KEY};

use crate::auth::{atomic_write_bytes, sha256_hex, WattConfig};
use crate::control_client::WattControlClient;
use crate::dataset::R2Config;
use crate::r2_store::{ContentStore, WattTransport};

pub const DEFAULT_CHAMPION_POLL_INTERVAL_SECS: u64 = 60;
pub const LOCAL_CHAMPION_MANIFEST_FILENAME: &str = "champion_manifest.json";

#[derive(Debug, Clone)]
pub struct ChampionStore {
    dir: PathBuf,
}

impl ChampionStore {
    pub fn open(dir: impl AsRef<Path>) -> std::io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        Ok(Self { dir })
    }
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }
    #[must_use]
    pub fn champion_path(&self) -> PathBuf {
        self.dir.join("champion.safetensors")
    }
    #[must_use]
    pub fn manifest_path(&self) -> PathBuf {
        self.dir.join(LOCAL_CHAMPION_MANIFEST_FILENAME)
    }
    #[must_use]
    pub fn installed_manifest(&self) -> Option<ChampionManifest> {
        let local_sha = sha256_hex(&std::fs::read(self.champion_path()).ok()?);
        let m = ChampionManifest::from_json(&std::fs::read_to_string(self.manifest_path()).ok()?)
            .ok()?;
        local_sha.eq_ignore_ascii_case(&m.sha256).then_some(m)
    }
    pub fn install_verified_champion(
        &self,
        bytes: &[u8],
        manifest: &ChampionManifest,
    ) -> std::io::Result<u64> {
        atomic_write_bytes(&self.champion_path(), bytes)?;
        atomic_write_bytes(&self.manifest_path(), manifest.to_json().as_bytes())?;
        Ok(manifest.generation)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChampionSyncOutcome {
    NoRemoteManifest,
    UpToDate {
        generation: u64,
        sha256: String,
    },
    Updated {
        local_generation: u64,
        manifest: Box<ChampionManifest>,
    },
}

type OnErrorHook = Arc<dyn Fn(&str) + Send + Sync>;
pub type ChampionWatcher = R2ChampionWatcher;

pub struct R2ChampionWatcher {
    project: String,
    store: ChampionStore,
    transport: WattTransport,
    poll_interval: Duration,
    on_error: Option<OnErrorHook>,
    last_manifest: Arc<Mutex<Option<ChampionManifest>>>,
}

impl R2ChampionWatcher {
    #[must_use]
    pub fn from_transport(
        transport: WattTransport,
        project: impl Into<String>,
        store: ChampionStore,
    ) -> Self {
        let last_manifest = Arc::new(Mutex::new(store.installed_manifest()));
        Self {
            project: project.into().trim().trim_matches('/').to_string(),
            store,
            transport,
            poll_interval: Duration::from_secs(DEFAULT_CHAMPION_POLL_INTERVAL_SECS),
            on_error: None,
            last_manifest,
        }
    }
    #[must_use]
    pub fn from_watt_config(
        cfg: &WattConfig,
        project: impl Into<String>,
        store: ChampionStore,
    ) -> Self {
        Self::from_transport(WattTransport::Presigned(cfg.clone()), project, store)
    }
    #[must_use]
    pub fn from_r2_config(r2: R2Config, project: impl Into<String>, store: ChampionStore) -> Self {
        Self::from_transport(WattTransport::Direct(ContentStore::new(r2)), project, store)
    }
    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval.max(Duration::from_millis(50));
        self
    }
    #[must_use]
    pub fn with_on_error<F: Fn(&str) + Send + Sync + 'static>(mut self, on_error: F) -> Self {
        self.on_error = Some(Arc::new(on_error));
        self
    }
    #[must_use]
    pub fn last_manifest(&self) -> Option<ChampionManifest> {
        self.last_manifest.lock().ok().and_then(|g| g.clone())
    }
    #[must_use]
    pub fn local_manifest_path(&self) -> PathBuf {
        self.store.manifest_path()
    }
    pub fn poll_once(&self) -> Result<ChampionSyncOutcome, String> {
        self.poll_once_inner().map(|(o, _)| o)
    }

    fn poll_once_inner(&self) -> Result<(ChampionSyncOutcome, Option<Vec<u8>>), String> {
        let Some(raw) = self
            .transport
            .get_object(&self.project, CHAMPION_MANIFEST_KEY, false)?
        else {
            return Ok((ChampionSyncOutcome::NoRemoteManifest, None));
        };
        let text = std::str::from_utf8(&raw)
            .map_err(|e| format!("remote champion manifest is not UTF-8: {e}"))?;
        let manifest = ChampionManifest::from_json(text)?;
        manifest.validate()?;
        if let Some(cur) = self.last_manifest().filter(|c| {
            c.generation == manifest.generation && c.sha256.eq_ignore_ascii_case(&manifest.sha256)
        }) {
            if cur != manifest || !self.local_manifest_path().exists() {
                let _ =
                    atomic_write_bytes(&self.local_manifest_path(), manifest.to_json().as_bytes());
                if let Ok(mut g) = self.last_manifest.lock() {
                    *g = Some(manifest.clone());
                }
            }
            return Ok((
                ChampionSyncOutcome::UpToDate {
                    generation: manifest.generation,
                    sha256: manifest.sha256,
                },
                None,
            ));
        }
        let (key, abs) = manifest
            .blob_key
            .as_deref()
            .map_or((manifest.artifact_key.as_str(), false), |b| (b, true));
        let bytes = self
            .transport
            .get_object(&self.project, key, abs)?
            .ok_or_else(|| format!("remote champion artifact `{key}` not found (404)"))?;
        let got_sha = sha256_hex(&bytes);
        if !got_sha.eq_ignore_ascii_case(&manifest.sha256) {
            return Err(format!(
                "rejecting corrupt champion gen {}: sha256 mismatch (expected {}, got {got_sha})",
                manifest.generation, manifest.sha256
            ));
        }
        manifest.verify_size(&bytes)?;
        let local_generation = self
            .store
            .install_verified_champion(&bytes, &manifest)
            .map_err(|e| format!("ChampionStore atomic install failed: {e}"))?;
        if let Ok(mut g) = self.last_manifest.lock() {
            *g = Some(manifest.clone());
        }
        Ok((
            ChampionSyncOutcome::Updated {
                local_generation,
                manifest: Box::new(manifest),
            },
            Some(bytes),
        ))
    }
    #[must_use]
    pub fn attach(
        self,
        mind: Arc<Mind>,
        project: String,
        model: String,
        control: Option<Arc<WattControlClient>>,
    ) -> ChampionWatchHandle {
        self.attach_with(mind, project, model, control, |m, b| m.install(b))
    }
    #[must_use]
    pub fn attach_with_warmup<
        E: Event + Send + Sync + 'static,
        F: Fn() -> Vec<E> + Send + Sync + 'static,
    >(
        self,
        mind: Arc<Mind>,
        project: String,
        model: String,
        control: Option<Arc<WattControlClient>>,
        warmup: F,
    ) -> ChampionWatchHandle {
        self.attach_with(mind, project, model, control, move |m, b| {
            m.install_with_warmup(b, &warmup())
        })
    }
    fn attach_with<I: Fn(&Mind, &[u8]) -> Result<u64, PolicyError> + Send + 'static>(
        self,
        mind: Arc<Mind>,
        project: String,
        model: String,
        control: Option<Arc<WattControlClient>>,
        install: I,
    ) -> ChampionWatchHandle {
        let last: Mutex<Option<(u64, String)>> = Mutex::new(None);
        self.spawn_with_bytes_callback(move |m, _path, bytes| {
            let mut prev = last
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if prev
                .as_ref()
                .is_some_and(|(g, s)| *g == m.generation && *s == m.sha256)
            {
                return;
            }
            if let Err(e) = install(&mind, bytes) {
                eprintln!(
                    "watt mind {project}: champion gen {} refused: {e}",
                    m.generation
                );
                return;
            }
            if let Some(c) = &control {
                let mut ev = ChampionInstalled::new(
                    &project,
                    &model,
                    m.generation,
                    &m.sha256,
                    crate::auth::now_ms(),
                );
                let mut art = m.artifact_ref(None);
                if m.blob_key.is_none() {
                    art.key = format!("{project}/{}", art.key);
                }
                ev.artifact = Some(art);
                ev.previous_generation = prev.as_ref().map(|(g, _)| *g);
                ev.previous_sha256 = prev.as_ref().map(|(_, s)| s.clone());
                ev.source = Some(m.source.clone());
                ev.host = std::env::var("HOSTNAME").ok();
                if let Err(e) = c.post_champion_installed(&ev) {
                    eprintln!("watt mind {project}: ChampionInstalled: {e}");
                }
            }
            *prev = Some((m.generation, m.sha256.clone()));
        })
    }
    #[must_use]
    pub fn spawn_with_bytes_callback<F: Fn(&ChampionManifest, &Path, &[u8]) + Send + 'static>(
        self,
        on_update: F,
    ) -> ChampionWatchHandle {
        let stop = Arc::new(AtomicBool::new(false));
        let (stop_bg, last_manifest) = (Arc::clone(&stop), Arc::clone(&self.last_manifest));
        let (interval, project, path) = (
            self.poll_interval,
            self.project.clone(),
            self.store.champion_path(),
        );
        let join = thread::Builder::new()
            .name(format!("watt-champion-watch-{project}"))
            .spawn(move || {
                let mut first = true;
                while !stop_bg.load(Ordering::Acquire) {
                    let res = self.poll_once_inner();
                    let updated = matches!(res, Ok((ChampionSyncOutcome::Updated { .. }, Some(_))));
                    if std::mem::take(&mut first) && !updated {
                        if let (Some(m), Ok(bytes)) = (self.last_manifest(), std::fs::read(&path)) {
                            if sha256_hex(&bytes).eq_ignore_ascii_case(&m.sha256) {
                                on_update(&m, &path, &bytes);
                            }
                        }
                    }
                    match res {
                        Ok((ChampionSyncOutcome::Updated { manifest, .. }, Some(bytes))) => {
                            on_update(&manifest, &path, &bytes)
                        }
                        Ok(_) => {}
                        Err(e) => match &self.on_error {
                            Some(hook) => hook(&e),
                            None => eprintln!(
                                "watt-client: champion watcher ({project}) poll error: {e}"
                            ),
                        },
                    }
                    let deadline = Instant::now() + interval;
                    while Instant::now() < deadline && !stop_bg.load(Ordering::Acquire) {
                        thread::sleep(
                            deadline
                                .saturating_duration_since(Instant::now())
                                .min(Duration::from_millis(200)),
                        );
                    }
                }
            })
            .expect("spawn watt-champion-watch thread");
        ChampionWatchHandle {
            stop,
            last_manifest,
            join: Some(join),
        }
    }
}

pub struct ChampionWatchHandle {
    stop: Arc<AtomicBool>,
    last_manifest: Arc<Mutex<Option<ChampionManifest>>>,
    join: Option<JoinHandle<()>>,
}

impl ChampionWatchHandle {
    #[must_use]
    pub fn last_manifest(&self) -> Option<ChampionManifest> {
        self.last_manifest.lock().ok().and_then(|g| g.clone())
    }

    pub fn stop(self) {}
}

impl Drop for ChampionWatchHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use watt_rl_sdk::schema::input::InputSchema;
    use watt_rl_sdk::{DecisionHead, HeadKind, MultiHeadPolicy};

    struct Publisher(Arc<Mutex<BTreeMap<String, Vec<u8>>>>);

    struct Published {
        manifest: ChampionManifest,
    }

    impl Publisher {
        fn publish(
            &self,
            project: &str,
            bytes: &[u8],
            m: &ChampionManifest,
        ) -> Result<Published, String> {
            let mut m = m.clone();
            m.sha256 = sha256_hex(bytes);
            m.size_bytes = bytes.len() as u64;
            m.artifact_key = format!(
                "champion/gen-{}-{}.safetensors",
                m.generation,
                &m.sha256[..8]
            );
            m.published_at_ms = 1;
            m.validate()?;
            let mut db = self.0.lock().unwrap();
            db.insert(format!("{project}/{}", m.artifact_key), bytes.to_vec());
            db.insert(
                format!("{project}/{CHAMPION_MANIFEST_KEY}"),
                m.to_json().into_bytes(),
            );
            Ok(Published { manifest: m })
        }
    }

    fn make_champion(obs_dim: usize, hidden: usize, seed_val: f32) -> Vec<u8> {
        let mut enc_w = vec![0.0f32; hidden * obs_dim];
        enc_w[0] = seed_val;
        let head = DecisionHead {
            name: "action".to_string(),
            kind: HeadKind::Discrete,
            num_actions: 2,
            weight: vec![0.0f32; 2 * hidden],
            bias: vec![seed_val, 0.0],
        };
        let p = MultiHeadPolicy::new(
            obs_dim,
            hidden,
            1,
            enc_w,
            vec![0.0f32; hidden],
            vec![vec![0.0f32; 3 * hidden * hidden]],
            vec![vec![0.0f32; 3 * hidden]],
            vec![head],
            vec![],
            seed_val,
        )
        .expect("build MultiHeadPolicy");
        p.to_safetensors_bytes(&InputSchema {
            kinds: Vec::new(),
            fields: Vec::new(),
            dim: obs_dim as u32,
            emb_dim: 0,
            ref_slots: Vec::new(),
        })
    }

    fn load(bytes: &[u8]) -> MultiHeadPolicy {
        MultiHeadPolicy::from_safetensors_bytes(bytes).expect("valid champion")
    }

    fn spawn_mock_r2_server(
        store: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
        corrupt_next_get_key: Arc<Mutex<Option<String>>>,
        champions_posted: Arc<Mutex<Vec<String>>>,
        stop: Arc<AtomicBool>,
    ) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        listener
            .set_nonblocking(true)
            .expect("set nonblocking mock server");
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");
        let base_srv = base_url.clone();

        let handle = thread::spawn(move || {
            while !stop.load(Ordering::Acquire) {
                let Ok((mut stream, _)) = listener.accept() else {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                };
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));

                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let header_end = loop {
                    match stream.read(&mut tmp) {
                        Ok(0) | Err(_) => break None,
                        Ok(n) => {
                            raw.extend_from_slice(&tmp[..n]);
                            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                break Some(pos + 4);
                            }
                        }
                    }
                };
                let Some(hdr_end) = header_end else {
                    continue;
                };
                let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]).to_string();
                let content_len: usize = hdr_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse().ok())?
                    })
                    .unwrap_or(0);
                while raw.len() < hdr_end + content_len {
                    match stream.read(&mut tmp) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => raw.extend_from_slice(&tmp[..n]),
                    }
                }
                let body = &raw[hdr_end..raw.len().min(hdr_end + content_len)];
                let first_line = hdr_str.lines().next().unwrap_or("");
                let mut parts = first_line.split_whitespace();
                let method = parts.next().unwrap_or("");
                let path = parts.next().unwrap_or("");

                if method == "POST" && path == "/v1/datasets/presign-get" {
                    let req: serde_json::Value = serde_json::from_slice(body).unwrap();
                    let project = req.get("project").and_then(|v| v.as_str()).unwrap_or("");
                    let absolute = req
                        .get("absolute")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let keys = req["keys"].as_array().unwrap();
                    let mut resp_objs = Vec::new();
                    for k in keys {
                        let key = k.as_str().unwrap();
                        let get_url = if absolute {
                            format!("{base_srv}/r2/{key}")
                        } else {
                            format!("{base_srv}/r2/{project}/{key}")
                        };
                        resp_objs.push(serde_json::json!({ "key": key, "get_url": get_url }));
                    }
                    let resp_body = serde_json::json!({ "objects": resp_objs }).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if method == "POST" && path == "/v1/rl/champions" {
                    champions_posted
                        .lock()
                        .unwrap()
                        .push(String::from_utf8_lossy(body).to_string());
                    let _ = stream.write_all(
                        b"HTTP/1.1 202 Accepted\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
                    );
                } else if method == "GET" && path.starts_with("/r2/") {
                    let full = &path[4..];
                    let maybe_bytes = store.lock().unwrap().get(full).cloned();
                    match maybe_bytes {
                        Some(mut bytes) => {
                            if let Ok(mut corrupt) = corrupt_next_get_key.lock() {
                                if corrupt.as_deref() == Some(full) {
                                    *corrupt = None;
                                    if let Some(first) = bytes.first_mut() {
                                        *first ^= 0xFF;
                                    }
                                }
                            }
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                bytes.len()
                            );
                            let _ = stream.write_all(hdr.as_bytes());
                            let _ = stream.write_all(&bytes);
                        }
                        None => {
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                    }
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }
        });
        (base_url, handle)
    }

    #[test]
    fn r2_champion_watch_hot_reload_rollback_and_corrupt_rejection() {
        let r2_db = Arc::new(Mutex::new(BTreeMap::<String, Vec<u8>>::new()));
        let corrupt_key = Arc::new(Mutex::new(None));
        let posted = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (base_url, srv) = spawn_mock_r2_server(
            Arc::clone(&r2_db),
            Arc::clone(&corrupt_key),
            Arc::clone(&posted),
            Arc::clone(&stop),
        );

        let dir = std::env::temp_dir().join(format!("watt_champ_sync_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChampionStore::open(&dir).expect("open ChampionStore");
        let cfg = WattConfig::new(&base_url, "test-watt-api-key");

        let publisher = Publisher(Arc::clone(&r2_db));
        let watcher = ChampionWatcher::from_watt_config(&cfg, "shreddys", store.clone());

        assert_eq!(
            watcher.poll_once().unwrap(),
            ChampionSyncOutcome::NoRemoteManifest
        );

        let gen1 = make_champion(4, 8, 1.25);
        let m1 = ChampionManifest {
            generation: 1,
            lockbox_score: 0.72,
            source: "protein-sweep".to_string(),
            notes: Some("gen-1 baseline".to_string()),
            ..ChampionManifest::default()
        };
        let pub1 = publisher.publish("shreddys", &gen1, &m1).unwrap();
        assert!(pub1.manifest.artifact_key.starts_with("champion/gen-1-"));

        match watcher.poll_once().unwrap() {
            ChampionSyncOutcome::Updated {
                local_generation,
                manifest,
            } => {
                assert_eq!(local_generation, 1);
                assert_eq!(manifest.generation, 1);
                assert_eq!(manifest.source, "protein-sweep");
            }
            other => panic!("expected Updated, got {other:?}"),
        }
        let loaded = load(&std::fs::read(store.champion_path()).unwrap());
        assert!((loaded.heads[0].bias[0] - 1.25).abs() < 1e-6);
        assert_eq!(store.installed_manifest().unwrap().generation, 1);

        // Re-polling with no remote change -> UpToDate (zero download).
        assert!(matches!(
            watcher.poll_once().unwrap(),
            ChampionSyncOutcome::UpToDate { generation: 1, .. }
        ));

        // Corrupt gen-2 download must be rejected, incumbent untouched.
        let gen2 = make_champion(4, 8, 2.50);
        let m2 = ChampionManifest {
            generation: 2,
            lockbox_score: 0.85,
            source: "openevolve".to_string(),
            ..ChampionManifest::default()
        };
        let pub2 = publisher.publish("shreddys", &gen2, &m2).unwrap();
        *corrupt_key.lock().unwrap() = Some(format!("shreddys/{}", pub2.manifest.artifact_key));

        let err = watcher
            .poll_once()
            .expect_err("corrupt sha256 download must be rejected");
        assert!(err.contains("sha256 mismatch"), "{err}");
        assert_eq!(store.installed_manifest().unwrap().generation, 1);
        let still_gen1 = load(&std::fs::read(store.champion_path()).unwrap());
        assert!((still_gen1.heads[0].bias[0] - 1.25).abs() < 1e-6);

        // Next poll (uncorrupted) installs gen 2.
        assert!(matches!(
            watcher.poll_once().unwrap(),
            ChampionSyncOutcome::Updated {
                local_generation: 2,
                ..
            }
        ));
        let loaded2 = load(&std::fs::read(store.champion_path()).unwrap());
        assert!((loaded2.heads[0].bias[0] - 2.50).abs() < 1e-6);

        // Rollback back to gen 1 preserves exact manifest.generation == 1 (never fabricates 3!).
        publisher.publish("shreddys", &gen1, &m1).unwrap();
        match watcher.poll_once().unwrap() {
            ChampionSyncOutcome::Updated {
                local_generation,
                manifest,
            } => {
                assert_eq!(local_generation, 1);
                assert_eq!(manifest.generation, 1);
            }
            other => panic!("expected Updated on rollback, got {other:?}"),
        }
        assert_eq!(store.installed_manifest().unwrap().generation, 1);
        let rolled = load(&std::fs::read(store.champion_path()).unwrap());
        assert!((rolled.heads[0].bias[0] - 1.25).abs() < 1e-6);

        stop.store(true, Ordering::Release);
        let _ = srv.join();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn champion_watcher_attach_installs_into_mind_and_reports_control_plane() {
        use watt_rl_sdk::schema::spec::{EventSchema, FieldSpec, FieldType};

        let r2_db = Arc::new(Mutex::new(BTreeMap::<String, Vec<u8>>::new()));
        let corrupt_key = Arc::new(Mutex::new(None));
        let posted = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (base_url, srv) = spawn_mock_r2_server(
            Arc::clone(&r2_db),
            Arc::clone(&corrupt_key),
            Arc::clone(&posted),
            Arc::clone(&stop),
        );

        let dir = std::env::temp_dir().join(format!("watt_attach_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChampionStore::open(&dir).expect("open ChampionStore");
        let cfg = WattConfig::new(&base_url, "test-watt-api-key");

        let gen1 = make_champion(1, 8, 1.0);
        let gen2 = make_champion(1, 8, 2.5);
        let serving = EventSchema {
            kinds: vec!["Ev".into()],
            fields: vec![FieldSpec {
                name: "x".into(),
                ty: FieldType::Number,
                slot: 0,
                width: 1,
                variants: Vec::new(),
                target_only: None,
            }],
            obs_dim: 1,
            emb_dim: 0,
            emb_model: None,
            schema_hash: "0001".into(),
            ref_slots: Vec::new(),
            target_only_kinds: Vec::new(),
        };
        let mind = Arc::new(Mind::open(&serving, &gen1, 64).unwrap());
        assert_eq!(mind.stats().generation, 1);

        // Publish gen 2 using blob_key (absolute bucket key: must NOT be prefixed with project!).
        let sha2 = sha256_hex(&gen2);
        let blob_key = format!("blobs/sha256/{sha2}");
        let m2 = ChampionManifest {
            generation: 2,
            sha256: sha2,
            size_bytes: gen2.len() as u64,
            blob_key: Some(blob_key.clone()),
            source: "autopilot".into(),
            published_at_ms: 1,
            ..ChampionManifest::default()
        };
        {
            let mut db = r2_db.lock().unwrap();
            db.insert(blob_key.clone(), gen2);
            db.insert(
                format!("demo/{CHAMPION_MANIFEST_KEY}"),
                m2.to_json().into_bytes(),
            );
        }

        let control = Arc::new(WattControlClient::new(&cfg));
        let handle = ChampionWatcher::from_watt_config(&cfg, "demo", store)
            .with_poll_interval(Duration::from_millis(50))
            .attach(
                Arc::clone(&mind),
                "demo".into(),
                "Model".into(),
                Some(control),
            );

        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && posted.lock().unwrap().is_empty() {
            thread::sleep(Duration::from_millis(15));
        }
        assert_eq!(mind.stats().generation, 2);
        let events = posted.lock().unwrap().clone();
        assert_eq!(events.len(), 1);
        assert!(
            events[0].contains(&format!("\"key\":\"{blob_key}\"")),
            "{}",
            events[0]
        );
        assert!(
            !events[0].contains(&format!("demo/{blob_key}")),
            "{}",
            events[0]
        );

        handle.stop();
        stop.store(true, Ordering::Release);
        let _ = srv.join();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restart_fires_callback_once_and_persists_last_manifest() {
        let r2_db = Arc::new(Mutex::new(BTreeMap::<String, Vec<u8>>::new()));
        let corrupt_key = Arc::new(Mutex::new(None));
        let posted = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let (base_url, srv) = spawn_mock_r2_server(
            Arc::clone(&r2_db),
            Arc::clone(&corrupt_key),
            Arc::clone(&posted),
            Arc::clone(&stop),
        );

        let dir = std::env::temp_dir().join(format!("watt_restart_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChampionStore::open(&dir).expect("open ChampionStore");
        let cfg = WattConfig::new(&base_url, "test-watt-api-key");

        let publisher = Publisher(Arc::clone(&r2_db));
        let champ = make_champion(4, 8, 1.5);
        let m1 = ChampionManifest {
            generation: 7,
            lockbox_score: 0.91,
            source: "autopilot".to_string(),
            notes: Some("gen-7 note".to_string()),
            ..ChampionManifest::default()
        };
        publisher.publish("asg", &champ, &m1).unwrap();

        let w1 = R2ChampionWatcher::from_watt_config(&cfg, "asg", store.clone());
        assert!(matches!(
            w1.poll_once().unwrap(),
            ChampionSyncOutcome::Updated { .. }
        ));
        assert_eq!(
            w1.last_manifest().unwrap().notes.as_deref(),
            Some("gen-7 note")
        );
        assert!(w1.local_manifest_path().exists());

        let w2 = R2ChampionWatcher::from_watt_config(&cfg, "asg", store.clone())
            .with_poll_interval(Duration::from_secs(30));
        assert_eq!(w2.last_manifest().unwrap().generation, 7);

        let fired = Arc::new(Mutex::new(Vec::<(u64, Option<String>, usize)>::new()));
        let fired_cb = Arc::clone(&fired);
        let handle = w2.spawn_with_bytes_callback(move |m, _path, bytes| {
            fired_cb
                .lock()
                .unwrap()
                .push((m.generation, m.notes.clone(), bytes.len()));
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && fired.lock().unwrap().is_empty() {
            thread::sleep(Duration::from_millis(15));
        }
        thread::sleep(Duration::from_millis(150));
        assert_eq!(
            *fired.lock().unwrap(),
            vec![(7, Some("gen-7 note".to_string()), champ.len())]
        );
        assert_eq!(handle.last_manifest().unwrap().generation, 7);
        handle.stop();

        // Offline restart (server down): persisted manifest still drives one callback.
        stop.store(true, Ordering::Release);
        let _ = srv.join();
        let fired2 = Arc::new(Mutex::new(0usize));
        let fired2_cb = Arc::clone(&fired2);
        let handle2 = R2ChampionWatcher::from_watt_config(&cfg, "asg", store.clone())
            .with_poll_interval(Duration::from_secs(30))
            .with_on_error(|_| {})
            .spawn_with_bytes_callback(move |m, _, _| {
                assert_eq!(m.notes.as_deref(), Some("gen-7 note"));
                *fired2_cb.lock().unwrap() += 1;
            });
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline && *fired2.lock().unwrap() == 0 {
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(*fired2.lock().unwrap(), 1);
        handle2.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn presigned_get_has_no_fallback() {
        use std::io::{BufRead, BufReader};
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen_srv = Arc::clone(&seen);
        let srv = thread::spawn(move || {
            for (i, stream) in listener.incoming().take(2).enumerate() {
                let mut stream = stream.unwrap();
                let mut line = String::new();
                let mut rd = BufReader::new(stream.try_clone().unwrap());
                rd.read_line(&mut line).unwrap();
                loop {
                    let mut h = String::new();
                    rd.read_line(&mut h).unwrap();
                    if h == "\r\n" {
                        break;
                    }
                }
                seen_srv
                    .lock()
                    .unwrap()
                    .push(line.split(' ').nth(1).unwrap().to_string());
                let status = if i == 0 {
                    "404 Not Found"
                } else {
                    "405 Method Not Allowed"
                };
                let resp =
                    format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                stream.write_all(resp.as_bytes()).unwrap();
            }
        });
        let cfg = WattConfig::new(&base, "k");
        let get = |key: &str| crate::r2_store::presigned_get(&cfg, "p", key, false);
        assert!(get("champion/m.json").is_err());
        assert!(get("champion/m.json").is_err());
        srv.join().unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            ["/v1/datasets/presign-get", "/v1/datasets/presign-get"]
        );
    }
}
