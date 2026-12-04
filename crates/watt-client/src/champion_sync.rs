//! Keyless (`WATT_API_KEY`-only) R2 Champion Registry Publisher & Hot-Reload Watcher (`v0.8.4`).
//!
//! Enables any training producer (local Mac research, `[Autopilot]`, `Protein` `SweepRunner`, or
//! `OpenEvolve` running anywhere) to publish a lockbox-verified champion to R2 and any prod
//! runtime (local macOS or k8s container) to verify `sha256` + `WMD1` `schema_hash` and
//! atomically hot-reload via [`ChampionStore`] with zero code changes, zero CI rebuilds, and
//! zero pod restarts.

use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use watt_rl_sdk::{
    champion_artifact_key_with_ext, ChampionManifest, PolicyMetadata, CHAMPION_MANIFEST_KEY,
};

use crate::auth::{atomic_write_bytes, format_ureq_error, WattConfig};
use crate::dataset::{DatasetTransport, R2Config, R2_DEFAULT_PUT_TIMEOUT_SECS};

/// Default background poll interval for [`R2ChampionWatcher`] (`60s`).
pub const DEFAULT_CHAMPION_POLL_INTERVAL_SECS: u64 = 60;

/// Local champion directory the [`R2ChampionWatcher`] installs into: the checkpoint
/// (`champion.wrl6` by default) plus `champion_meta.json` carrying a monotonic `generation`.
#[derive(Debug, Clone)]
pub struct ChampionStore {
    dir: std::path::PathBuf,
    filename: String,
}

impl ChampionStore {
    /// Open (creating) a champion directory using the default `"champion.wrl6"` filename.
    ///
    /// # Errors
    /// The directory cannot be created.
    pub fn open(dir: impl AsRef<Path>) -> std::io::Result<Self> {
        Self::open_with_filename(dir, "champion.wrl6")
    }

    /// Open (creating) a champion directory with a custom checkpoint filename.
    ///
    /// # Errors
    /// The directory cannot be created.
    pub fn open_with_filename(
        dir: impl AsRef<Path>,
        filename: impl Into<String>,
    ) -> std::io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            filename: filename.into(),
        })
    }

    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    #[must_use]
    pub fn champion_path(&self) -> std::path::PathBuf {
        self.dir.join(&self.filename)
    }

    fn meta_path(&self) -> std::path::PathBuf {
        self.dir.join("champion_meta.json")
    }

    /// The installed champion generation (`0` if none).
    #[must_use]
    pub fn champion_generation(&self) -> u64 {
        let Ok(s) = std::fs::read_to_string(self.meta_path()) else {
            return 0;
        };
        s.split_once("\"generation\":")
            .map(|(_, rest)| {
                rest.trim_start()
                    .bytes()
                    .take_while(u8::is_ascii_digit)
                    .fold(0u64, |g, d| {
                        g.saturating_mul(10).saturating_add(u64::from(d - b'0'))
                    })
            })
            .unwrap_or(0)
    }

    /// `Some(champion_path)` when a generation newer than `last_seen_gen` is installed
    /// (updating `last_seen_gen`).
    #[must_use]
    pub fn poll_reload(&self, last_seen_gen: &mut u64) -> Option<std::path::PathBuf> {
        let cur = self.champion_generation();
        let path = self.champion_path();
        (cur > *last_seen_gen && path.exists()).then(|| {
            *last_seen_gen = cur;
            path
        })
    }

    /// Atomically install verified checkpoint `bytes` (weights first, then the meta file).
    /// The new generation is `max(local + 1, remote_generation)`. Returns it.
    ///
    /// # Errors
    /// I/O failures writing the checkpoint or the meta file.
    pub fn install_verified_champion(
        &self,
        bytes: &[u8],
        lockbox_score: Option<f32>,
        remote_generation: Option<u64>,
    ) -> std::io::Result<u64> {
        atomic_write_bytes(&self.champion_path(), bytes)?;
        let gen = self
            .champion_generation()
            .saturating_add(1)
            .max(remote_generation.unwrap_or(0));
        let mut meta = format!(
            "{{\"generation\":{gen},\"filename\":\"{}\",\"bytes\":{}",
            self.filename.escape_default(),
            bytes.len()
        );
        if let Some(s) = lockbox_score.filter(|s| s.is_finite()) {
            meta.push_str(&format!(",\"lockbox_score\":{s}"));
        }
        meta.push('}');
        atomic_write_bytes(&self.meta_path(), meta.as_bytes())?;
        Ok(gen)
    }
}

/// File name of the last verified remote manifest persisted next to the local champion
/// (`<ChampionStore::dir()>/champion_manifest.json`, `v0.9.6`).
pub const LOCAL_CHAMPION_MANIFEST_FILENAME: &str = "champion_manifest.json";

fn load_local_manifest(path: &Path, local_sha256: Option<&str>) -> Option<ChampionManifest> {
    let src = std::fs::read_to_string(path).ok()?;
    let m = ChampionManifest::from_json(&src).ok()?;
    // Only trust a persisted manifest that describes the exact champion bytes on disk.
    local_sha256
        .is_some_and(|s| s.eq_ignore_ascii_case(&m.sha256))
        .then_some(m)
}

#[derive(Debug, Serialize)]
struct PresignPutObjectReq<'a> {
    key: &'a str,
    sha256: &'a str,
    bytes: u64,
    content_type: &'a str,
    overwrite: bool,
}

#[derive(Debug, Serialize)]
struct PresignPutBatchReq<'a> {
    project: &'a str,
    objects: &'a [PresignPutObjectReq<'a>],
}

#[derive(Debug, Deserialize)]
struct PresignPutObjectResp {
    key: String,
    status: String,
    #[serde(default)]
    put_url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PresignPutBatchResp {
    objects: Vec<PresignPutObjectResp>,
}

#[derive(Debug, Serialize)]
struct PresignGetBatchReq<'a> {
    project: &'a str,
    keys: &'a [&'a str],
    /// Keys are absolute fleet-bucket keys (`blobs/sha256/...`), not under `<project>/`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    absolute: bool,
}

#[derive(Debug, Deserialize)]
struct PresignGetObjectResp {
    key: String,
    #[serde(default)]
    get_url: Option<String>,
    #[serde(default)]
    url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PresignGetBatchResp {
    #[serde(default)]
    objects: Vec<PresignGetObjectResp>,
    #[serde(default)]
    urls: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    get_url: Option<String>,
    #[serde(default)]
    url: Option<String>,
}

/// Summary returned by [`R2ChampionPublisher::publish`].
#[derive(Debug, Clone)]
pub struct ChampionPublishReport {
    pub project: String,
    pub manifest_url: String,
    pub artifact_url: String,
    pub manifest: ChampionManifest,
    pub artifact_deduped: bool,
}

/// Keyless (`WATT_API_KEY`) or direct-R2 publisher for `r2://<project>/champion/`.
///
/// Always uploads the content-addressed `champion/gen-<N>-<sha8>.wrl6` blob **before**
/// overwriting `champion/manifest.json` so watchers never observe a dangling manifest.
#[derive(Clone)]
pub struct R2ChampionPublisher {
    transport: DatasetTransport,
    agent: ureq::Agent,
}

impl R2ChampionPublisher {
    /// Construct a **keyless** publisher using `watt-mc`'s `POST {base_url}/v1/datasets/presign`
    /// authenticated with `WATT_API_KEY` (zero R2 credentials needed).
    #[must_use]
    pub fn from_watt_config(cfg: &WattConfig) -> Self {
        let base = cfg.base_url.trim_end_matches('/');
        let transport = DatasetTransport::WattPresign {
            presign_url: format!("{base}/v1/datasets/presign"),
            auth_header: format!("Bearer {}", cfg.api_key),
        };
        let mut put_cfg = cfg.clone();
        if put_cfg.timeout.as_secs() < R2_DEFAULT_PUT_TIMEOUT_SECS {
            put_cfg.timeout = Duration::from_secs(R2_DEFAULT_PUT_TIMEOUT_SECS);
        }
        Self {
            transport,
            agent: put_cfg.agent(),
        }
    }

    /// Construct a direct S3v4 publisher using local [`R2Config`] credentials.
    #[must_use]
    pub fn from_r2_config(r2: R2Config) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(R2_DEFAULT_PUT_TIMEOUT_SECS))
            .user_agent(crate::auth::USER_AGENT)
            .build();
        Self {
            transport: DatasetTransport::Direct(r2),
            agent,
        }
    }

    /// Auto-select keyless `WATT_API_KEY` transport (preferred), falling back to direct
    /// `WATT_R2_*` credentials if `WATT_API_KEY` is unavailable.
    pub fn from_env(service_name: Option<&str>) -> Result<Self, String> {
        if let Ok(cfg) = WattConfig::from_env(service_name) {
            return Ok(Self::from_watt_config(&cfg));
        }
        let r2 = R2Config::from_env()?;
        Ok(Self::from_r2_config(r2))
    }

    /// Upload `wrl6_bytes` to `champion/gen-<N>-<sha8>.wrl6` and atomically update
    /// `champion/manifest.json` under `r2://<project>/`.
    ///
    /// Automatically computes `sha256`, `size_bytes`, `artifact_key`, and `published_at_ms`
    /// when left blank/zero in `manifest`, and validates `sha256` + `WMD1` `schema_hash`
    /// consistency before uploading.
    pub fn publish(
        &self,
        project: &str,
        wrl6_bytes: &[u8],
        manifest: &ChampionManifest,
    ) -> Result<ChampionPublishReport, String> {
        self.publish_artifact(project, wrl6_bytes, "wrl6", manifest)
    }

    /// Upload any champion artifact (`WRL6+WMD1`, PEFT `adapter.safetensors`, `.bin`, etc.) to
    /// `champion/gen-<N>-<sha8>.<ext>` and atomically update `champion/manifest.json` under
    /// `r2://<project>/`.
    ///
    /// - When `manifest.schema_hash != 0`: enforces strict `WMD1` footer verification before upload.
    /// - When `manifest.schema_hash == 0`: auto-populates `schema_hash` if a `WMD1` footer is
    ///   present, or skips `WMD1` cleanly for non-WRL6 artifacts like PEFT `adapter.safetensors`
    ///   while still enforcing strict `sha256`, `size_bytes`, and monotonic `generation`.
    pub fn publish_artifact(
        &self,
        project: &str,
        bytes: &[u8],
        ext: &str,
        manifest: &ChampionManifest,
    ) -> Result<ChampionPublishReport, String> {
        let project = project.trim().trim_matches('/');
        if project.is_empty() || project.contains("..") {
            return Err(format!("invalid project name `{project}`"));
        }
        if bytes.is_empty() {
            return Err("refusing to publish empty champion checkpoint".to_string());
        }

        let computed_sha = sha256_hex(bytes);
        let mut final_manifest = manifest.clone();

        if final_manifest.sha256.is_empty() {
            final_manifest.sha256 = computed_sha.clone();
        } else if !final_manifest.sha256.eq_ignore_ascii_case(&computed_sha) {
            return Err(format!(
                "manifest sha256 mismatch before publish: manifest={}, actual={computed_sha}",
                final_manifest.sha256
            ));
        } else {
            final_manifest.sha256 = computed_sha.clone();
        }

        let actual_len = bytes.len() as u64;
        if final_manifest.size_bytes == 0 {
            final_manifest.size_bytes = actual_len;
        } else if final_manifest.size_bytes != actual_len {
            return Err(format!(
                "manifest size_bytes mismatch before publish: manifest={}, actual={actual_len}",
                final_manifest.size_bytes
            ));
        }

        if final_manifest.schema_hash == 0 {
            if let Some((_, meta)) = PolicyMetadata::strip_from(bytes) {
                final_manifest.schema_hash = meta.schema_hash;
            }
        } else {
            final_manifest.verify_wmd1_schema(bytes, None)?;
        }

        if final_manifest.artifact_key.is_empty() {
            final_manifest.artifact_key = champion_artifact_key_with_ext(
                final_manifest.generation,
                &final_manifest.sha256,
                ext,
            );
        }
        if final_manifest.published_at_ms == 0 {
            final_manifest.published_at_ms = now_ms();
        }
        final_manifest.validate()?;

        // 1. Upload content-addressed checkpoint first (`overwrite: false`).
        let artifact_deduped = self.upload_object(
            project,
            &final_manifest.artifact_key,
            &final_manifest.sha256,
            "application/octet-stream",
            false,
            bytes,
        )?;

        // 2. Only after the `.wrl6` is durably in R2, overwrite `champion/manifest.json`.
        let manifest_json = final_manifest.to_json();
        let manifest_bytes = manifest_json.as_bytes();
        let manifest_sha = sha256_hex(manifest_bytes);
        let _ = self.upload_object(
            project,
            CHAMPION_MANIFEST_KEY,
            &manifest_sha,
            "application/json",
            true,
            manifest_bytes,
        )?;

        Ok(ChampionPublishReport {
            project: project.to_string(),
            manifest_url: format!("r2://{project}/{CHAMPION_MANIFEST_KEY}"),
            artifact_url: format!("r2://{project}/{}", final_manifest.artifact_key),
            manifest: final_manifest,
            artifact_deduped,
        })
    }

    fn upload_object(
        &self,
        project: &str,
        key: &str,
        sha256: &str,
        content_type: &str,
        overwrite: bool,
        bytes: &[u8],
    ) -> Result<bool, String> {
        match &self.transport {
            DatasetTransport::Direct(r2) => {
                let r2_key = format!("{project}/{key}");
                if !overwrite && r2.head_object_matches(&self.agent, &r2_key, bytes.len() as u64) {
                    return Ok(true);
                }
                let url = r2.presign_url("PUT", &r2_key, 900);
                put_bytes_with_retry(
                    &self.agent,
                    &url,
                    &format!("R2 PUT {r2_key}"),
                    content_type,
                    bytes,
                )?;
                Ok(false)
            }
            DatasetTransport::WattPresign {
                presign_url,
                auth_header,
            } => {
                let req = PresignPutBatchReq {
                    project,
                    objects: &[PresignPutObjectReq {
                        key,
                        sha256,
                        bytes: bytes.len() as u64,
                        content_type,
                        overwrite,
                    }],
                };
                let body = serde_json::to_string(&req)
                    .map_err(|e| format!("champion presign encode failed: {e}"))?;
                let resp = self
                    .agent
                    .post(presign_url)
                    .set("Authorization", auth_header)
                    .set("Content-Type", "application/json")
                    .send_string(&body)
                    .map_err(|e| format_ureq_error("champion presign request failed", e))?;
                let parsed: PresignPutBatchResp = resp
                    .into_json()
                    .map_err(|e| format!("champion presign json decode failed: {e}"))?;
                let obj = parsed
                    .objects
                    .into_iter()
                    .find(|o| o.key == key)
                    .ok_or_else(|| format!("presign response missing key `{key}`"))?;
                if obj.status == "exists" && !overwrite {
                    return Ok(true);
                }
                let put_url = obj.put_url.ok_or_else(|| {
                    format!(
                        "presign returned status `{}` for `{key}` without put_url",
                        obj.status
                    )
                })?;
                put_bytes_with_retry(
                    &self.agent,
                    &put_url,
                    &format!("R2 presigned PUT {key}"),
                    content_type,
                    bytes,
                )?;
                Ok(false)
            }
        }
    }
}

/// Result of one [`R2ChampionWatcher::poll_once`] check.
#[derive(Debug, Clone, PartialEq)]
pub enum ChampionSyncOutcome {
    /// No `champion/manifest.json` exists yet in R2 (`404`).
    NoRemoteManifest,
    /// Local champion already matches the remote generation & `sha256` (zero download).
    UpToDate { generation: u64, sha256: String },
    /// Downloaded, verified (`sha256` + `WMD1` `schema_hash`), and atomically installed into
    /// [`ChampionStore`], bumping `local_generation` to trigger zero-downtime hot-reload.
    Updated {
        local_generation: u64,
        manifest: Box<ChampionManifest>,
    },
}

/// Live telemetry snapshot for a running [`R2ChampionWatcher`] / [`ChampionWatchHandle`].
#[derive(Debug, Clone, Default)]
pub struct ChampionWatchStats {
    pub local_generation: u64,
    pub local_sha256: Option<String>,
    pub last_manifest: Option<ChampionManifest>,
    pub reloads: u64,
    pub consecutive_errors: u32,
    pub last_error: Option<String>,
}

type OnErrorHook = Arc<dyn Fn(&str) + Send + Sync>;

/// Keyless (`WATT_API_KEY`) or direct-R2 watcher that polls `r2://<project>/champion/manifest.json`,
/// verifies `sha256` and `WMD1` `schema_hash`, and atomically installs new champions into
/// [`ChampionStore`] so live runtimes hot-reload with zero downtime.
///
/// Works identically on local macOS and inside k8s containers; transient network/R2 errors or
/// corrupt artifacts never touch the live incumbent.
pub struct R2ChampionWatcher {
    project: String,
    store: ChampionStore,
    transport: DatasetTransport,
    agent: ureq::Agent,
    poll_interval: Duration,
    expected_schema_hash: Option<u64>,
    on_error: Option<OnErrorHook>,
    state: Arc<Mutex<ChampionWatchStats>>,
}

impl R2ChampionWatcher {
    /// Construct a **keyless** watcher using `WATT_API_KEY` + `{base_url}/v1/datasets/presign*`.
    #[must_use]
    pub fn from_watt_config(
        cfg: &WattConfig,
        project: impl Into<String>,
        store: ChampionStore,
    ) -> Self {
        let base = cfg.base_url.trim_end_matches('/');
        let transport = DatasetTransport::WattPresign {
            presign_url: format!("{base}/v1/datasets/presign"),
            auth_header: format!("Bearer {}", cfg.api_key),
        };
        Self::new(project, store, transport, cfg.agent())
    }

    /// Construct a direct S3v4 watcher using local [`R2Config`] credentials.
    #[must_use]
    pub fn from_r2_config(r2: R2Config, project: impl Into<String>, store: ChampionStore) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(60))
            .user_agent(crate::auth::USER_AGENT)
            .build();
        Self::new(project, store, DatasetTransport::Direct(r2), agent)
    }

    /// Auto-select keyless `WATT_API_KEY` transport (preferred), falling back to direct
    /// `WATT_R2_*` credentials if `WATT_API_KEY` is unavailable.
    pub fn from_env(
        service_name: Option<&str>,
        project: impl Into<String>,
        store: ChampionStore,
    ) -> Result<Self, String> {
        if let Ok(cfg) = WattConfig::from_env(service_name) {
            return Ok(Self::from_watt_config(&cfg, project, store));
        }
        let r2 = R2Config::from_env()?;
        Ok(Self::from_r2_config(r2, project, store))
    }

    fn new(
        project: impl Into<String>,
        store: ChampionStore,
        transport: DatasetTransport,
        agent: ureq::Agent,
    ) -> Self {
        let local_generation = store.champion_generation();
        let local_sha256 = std::fs::read(store.champion_path())
            .ok()
            .map(|b| sha256_hex(&b));
        let last_manifest = load_local_manifest(
            &store.dir().join(LOCAL_CHAMPION_MANIFEST_FILENAME),
            local_sha256.as_deref(),
        );
        Self {
            project: project.into().trim().trim_matches('/').to_string(),
            store,
            transport,
            agent,
            poll_interval: Duration::from_secs(DEFAULT_CHAMPION_POLL_INTERVAL_SECS),
            expected_schema_hash: None,
            on_error: None,
            state: Arc::new(Mutex::new(ChampionWatchStats {
                local_generation,
                local_sha256,
                last_manifest,
                reloads: 0,
                consecutive_errors: 0,
                last_error: None,
            })),
        }
    }

    /// Override the background poll interval (default `60s`).
    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval.max(Duration::from_millis(50));
        self
    }

    /// Require every downloaded champion's `WMD1` footer (and manifest) to match
    /// `expected_schema_hash` before installing into [`ChampionStore`].
    #[must_use]
    pub fn with_expected_schema_hash(mut self, schema_hash: u64) -> Self {
        self.expected_schema_hash = if schema_hash == 0 {
            None
        } else {
            Some(schema_hash)
        };
        self
    }

    /// Route background `poll_once` errors into a structured logger (e.g. `tracing::warn!`)
    /// instead of raw `eprintln!`.
    #[must_use]
    pub fn with_on_error<F>(mut self, on_error: F) -> Self
    where
        F: Fn(&str) + Send + Sync + 'static,
    {
        self.on_error = Some(Arc::new(on_error));
        self
    }

    /// Read current watcher telemetry snapshot.
    #[must_use]
    pub fn stats(&self) -> ChampionWatchStats {
        self.state.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Last verified champion manifest (`v0.9.6`).
    ///
    /// Survives pod restarts: on construction it is reloaded from
    /// [`Self::local_manifest_path`] when that file describes the champion bytes on disk, so
    /// per-champion runtime config carried in the manifest (e.g. `notes`/`model_card` with
    /// `loops=2`) is available before the first network round trip.
    #[must_use]
    pub fn last_manifest(&self) -> Option<ChampionManifest> {
        self.state.lock().ok().and_then(|g| g.last_manifest.clone())
    }

    /// Path of the persisted manifest (`<store dir>/champion_manifest.json`, `v0.9.6`).
    #[must_use]
    pub fn local_manifest_path(&self) -> std::path::PathBuf {
        self.store.dir().join(LOCAL_CHAMPION_MANIFEST_FILENAME)
    }

    fn remember_manifest(&self, manifest: &ChampionManifest) {
        let changed = self
            .state
            .lock()
            .map(|mut st| {
                let changed = st.last_manifest.as_ref() != Some(manifest);
                if changed {
                    st.last_manifest = Some(manifest.clone());
                }
                changed
            })
            .unwrap_or(false);
        if changed || !self.local_manifest_path().exists() {
            let _ = atomic_write_bytes(&self.local_manifest_path(), manifest.to_json().as_bytes());
        }
    }

    /// Perform one synchronous check against `r2://<project>/champion/manifest.json`.
    ///
    /// - Returns [`ChampionSyncOutcome::NoRemoteManifest`] if the remote manifest returns `404`.
    /// - Returns [`ChampionSyncOutcome::UpToDate`] without downloading the `.wrl6` when
    ///   `manifest.generation <= local_generation && manifest.sha256 == local_sha256`.
    /// - On any newer generation or different `sha256`: downloads `manifest.artifact_key`,
    ///   verifies **both `sha256` and `WMD1` `schema_hash`**, and only then atomically installs
    ///   into [`ChampionStore`] (triggering hot-reload).
    /// - On any network error, corrupt hash, or schema mismatch, returns `Err` and **never**
    ///   modifies the live incumbent on disk.
    pub fn poll_once(&self) -> Result<ChampionSyncOutcome, String> {
        self.poll_once_tracked().map(|(outcome, _)| outcome)
    }

    fn poll_once_tracked(&self) -> Result<(ChampionSyncOutcome, Option<Vec<u8>>), String> {
        let res = self.poll_once_inner();
        if let Ok(mut st) = self.state.lock() {
            match &res {
                Ok(_) => {
                    st.consecutive_errors = 0;
                    st.last_error = None;
                }
                Err(e) => {
                    st.consecutive_errors = st.consecutive_errors.saturating_add(1);
                    st.last_error = Some(e.clone());
                }
            }
        }
        res
    }

    fn poll_once_inner(&self) -> Result<(ChampionSyncOutcome, Option<Vec<u8>>), String> {
        let Some(manifest_bytes) = self.fetch_object_opt(CHAMPION_MANIFEST_KEY)? else {
            return Ok((ChampionSyncOutcome::NoRemoteManifest, None));
        };
        let manifest_str = std::str::from_utf8(&manifest_bytes)
            .map_err(|e| format!("remote champion manifest is not UTF-8: {e}"))?;
        let manifest = ChampionManifest::from_json(manifest_str)?;
        manifest.validate()?;

        let (local_gen, local_sha) = self
            .state
            .lock()
            .map(|s| (s.local_generation, s.local_sha256.clone()))
            .unwrap_or((0, None));

        let same_hash = local_sha
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case(&manifest.sha256));
        if manifest.generation <= local_gen && same_hash {
            self.remember_manifest(&manifest);
            return Ok((
                ChampionSyncOutcome::UpToDate {
                    generation: local_gen,
                    sha256: manifest.sha256,
                },
                None,
            ));
        }

        // Pre-check schema_hash against runtime expectation before downloading weights.
        if let Some(expected) = self.expected_schema_hash {
            if manifest.schema_hash != 0 && manifest.schema_hash != expected {
                return Err(format!(
                    "rejecting remote champion gen {}: manifest schema_hash 0x{:016x} != runtime 0x{expected:016x}",
                    manifest.generation, manifest.schema_hash
                ));
            }
        }

        let (key, absolute) = manifest
            .blob_key
            .as_deref()
            .map_or((manifest.artifact_key.as_str(), false), |b| (b, true));
        let Some(wrl6_bytes) = self.fetch_object_at(key, absolute)? else {
            return Err(format!("remote champion artifact `{key}` not found (404)"));
        };

        // 1. Verify SHA-256 strictly before touching disk.
        let got_sha = sha256_hex(&wrl6_bytes);
        if !got_sha.eq_ignore_ascii_case(&manifest.sha256) {
            return Err(format!(
                "rejecting corrupt champion gen {}: sha256 mismatch (expected {}, got {got_sha})",
                manifest.generation, manifest.sha256
            ));
        }

        // 2. Verify size_bytes and WMD1 schema_hash strictly before touching disk.
        manifest.verify_wmd1_schema(&wrl6_bytes, self.expected_schema_hash)?;

        // 3. Atomically write to ChampionStore (weights first, then champion_meta.json).
        let local_generation = self
            .store
            .install_verified_champion(
                &wrl6_bytes,
                Some(manifest.lockbox_score as f32),
                Some(manifest.generation),
            )
            .map_err(|e| format!("ChampionStore atomic install failed: {e}"))?;

        if let Ok(mut st) = self.state.lock() {
            st.local_generation = local_generation;
            st.local_sha256 = Some(got_sha);
            st.reloads = st.reloads.saturating_add(1);
        }
        self.remember_manifest(&manifest);

        Ok((
            ChampionSyncOutcome::Updated {
                local_generation,
                manifest: Box::new(manifest),
            },
            Some(wrl6_bytes),
        ))
    }

    /// Spawn a lightweight background thread polling at `poll_interval` (default `60s`).
    ///
    /// Performs one immediate check on startup, then polls periodically until the returned
    /// [`ChampionWatchHandle`] is stopped or dropped. Transient network/R2 errors are routed to
    /// [`Self::with_on_error`] (or `eprintln!` if unset) and never disturb the live incumbent.
    #[must_use]
    pub fn spawn(self) -> ChampionWatchHandle {
        self.spawn_with_callback(|_| {})
    }

    /// Same as [`Self::spawn`], invoking `on_update` after each verified champion hot-reload.
    #[must_use]
    pub fn spawn_with_callback<F>(self, on_update: F) -> ChampionWatchHandle
    where
        F: Fn(&ChampionManifest) + Send + 'static,
    {
        self.spawn_with_bytes_callback(move |manifest, _, _| on_update(manifest))
    }

    /// Same as [`Self::spawn`], invoking `on_update(&manifest, &champion_path, &bytes)` with the
    /// already-verified in-memory checkpoint bytes so callers never have to re-read `champion_path()`
    /// from disk.
    ///
    /// `v0.9.6`: the callback also fires **once on the first poll after construction** when that
    /// poll did not install a new champion (up to date, no remote manifest, or a network error)
    /// but a local champion plus a matching manifest exist. A restarted pod therefore re-applies
    /// per-champion runtime config (e.g. `loops=2`) without waiting for the next promotion.
    #[must_use]
    pub fn spawn_with_bytes_callback<F>(self, on_update: F) -> ChampionWatchHandle
    where
        F: Fn(&ChampionManifest, &Path, &[u8]) + Send + 'static,
    {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let stats = Arc::clone(&self.state);
        let interval = self.poll_interval;
        let project = self.project.clone();
        let champion_path = self.store.champion_path();

        let join = thread::Builder::new()
            .name(format!("watt-champion-watch-{project}"))
            .spawn(move || {
                let mut first_poll = true;
                loop {
                    let res = self.poll_once_tracked();
                    let installed =
                        matches!(res, Ok((ChampionSyncOutcome::Updated { .. }, Some(_))));
                    if first_poll && !installed {
                        if let (Some(m), Ok(bytes)) =
                            (self.last_manifest(), std::fs::read(&champion_path))
                        {
                            if sha256_hex(&bytes).eq_ignore_ascii_case(&m.sha256) {
                                on_update(&m, &champion_path, &bytes);
                            }
                        }
                    }
                    first_poll = false;
                    match res {
                        Ok((ChampionSyncOutcome::Updated { manifest, .. }, Some(bytes))) => {
                            on_update(&manifest, &champion_path, &bytes);
                        }
                        Ok(_) => {}
                        Err(e) => {
                            if let Some(ref hook) = self.on_error {
                                hook(&e);
                            } else {
                                eprintln!(
                                    "watt-client: champion watcher ({project}) poll error: {e}"
                                );
                            }
                        }
                    }
                    let deadline = Instant::now() + interval;
                    while Instant::now() < deadline {
                        if stop_bg.load(Ordering::Acquire) {
                            return;
                        }
                        let rem = deadline.saturating_duration_since(Instant::now());
                        thread::sleep(rem.min(Duration::from_millis(200)));
                    }
                    if stop_bg.load(Ordering::Acquire) {
                        return;
                    }
                }
            })
            .expect("spawn watt-champion-watch thread");

        ChampionWatchHandle {
            stop,
            stats,
            join: Some(join),
        }
    }

    fn fetch_object_opt(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        self.fetch_object_at(key, false)
    }

    /// `key` under `<project>/`, or an absolute fleet-bucket key.
    fn fetch_object_at(&self, key: &str, absolute: bool) -> Result<Option<Vec<u8>>, String> {
        match &self.transport {
            DatasetTransport::Direct(r2) => {
                let r2_key = if absolute {
                    key.to_string()
                } else {
                    format!("{}/{key}", self.project)
                };
                let url = r2.presign_url("GET", &r2_key, 300);
                get_bytes_with_retry(&self.agent, &url, &format!("R2 GET {r2_key}"))
            }
            DatasetTransport::WattPresign {
                presign_url,
                auth_header,
            } => self.fetch_keyless_opt(presign_url, auth_header, key, absolute),
        }
    }

    fn fetch_keyless_opt(
        &self,
        presign_url: &str,
        auth_header: &str,
        key: &str,
        absolute: bool,
    ) -> Result<Option<Vec<u8>>, String> {
        // Primary contract: POST {base_url}/v1/datasets/presign-get
        //   { "project": "<project>", "keys": ["<key>"] }
        //   -> { "objects": [{"key": "...", "get_url": "..."}] } (or "urls" map / "url").
        let presign_get_url = presign_get_endpoint(presign_url);
        let req = PresignGetBatchReq {
            project: &self.project,
            keys: &[key],
            absolute,
        };
        let body = serde_json::to_string(&req)
            .map_err(|e| format!("champion presign-get encode failed: {e}"))?;

        match self
            .agent
            .post(&presign_get_url)
            .set("Authorization", auth_header)
            .set("Content-Type", "application/json")
            .send_string(&body)
        {
            Ok(resp) => {
                let parsed: PresignGetBatchResp = resp
                    .into_json()
                    .map_err(|e| format!("champion presign-get json decode failed: {e}"))?;
                let get_url = parsed
                    .objects
                    .into_iter()
                    .find(|o| o.key == key)
                    .and_then(|o| o.get_url.or(o.url))
                    .or_else(|| parsed.urls.get(key).cloned())
                    .or(parsed.get_url)
                    .or(parsed.url)
                    .ok_or_else(|| format!("presign-get response missing URL for `{key}`"))?;
                get_bytes_with_retry(&self.agent, &get_url, &format!("R2 presigned GET {key}"))
            }
            Err(ureq::Error::Status(404, _)) => {
                // Fallback: GET {presign_url}?project=<p>&key=<k> (supports JSON url, 302 redirect,
                // or direct 200 byte stream; 404 means object does not exist).
                self.fetch_keyless_get_fallback(presign_url, auth_header, key)
            }
            Err(ureq::Error::Status(405, _)) => {
                self.fetch_keyless_get_fallback(presign_url, auth_header, key)
            }
            Err(e) => Err(format_ureq_error("champion presign-get request failed", e)),
        }
    }

    fn fetch_keyless_get_fallback(
        &self,
        presign_url: &str,
        auth_header: &str,
        key: &str,
    ) -> Result<Option<Vec<u8>>, String> {
        let url = format!(
            "{presign_url}?project={}&key={}",
            pct_encode_query(&self.project),
            pct_encode_query(key)
        );
        match self
            .agent
            .get(&url)
            .set("Authorization", auth_header)
            .call()
        {
            Ok(resp) => {
                let is_json = resp
                    .header("Content-Type")
                    .is_some_and(|ct| ct.to_ascii_lowercase().contains("application/json"));
                let mut buf = Vec::new();
                resp.into_reader()
                    .read_to_end(&mut buf)
                    .map_err(|e| format!("read presign fallback body: {e}"))?;
                if is_json {
                    if let Ok(parsed) = serde_json::from_slice::<PresignGetBatchResp>(&buf) {
                        if let Some(get_url) = parsed
                            .objects
                            .into_iter()
                            .find(|o| o.key == key)
                            .and_then(|o| o.get_url.or(o.url))
                            .or_else(|| parsed.urls.get(key).cloned())
                            .or(parsed.get_url)
                            .or(parsed.url)
                        {
                            return get_bytes_with_retry(
                                &self.agent,
                                &get_url,
                                &format!("R2 presigned GET {key}"),
                            );
                        }
                    }
                }
                Ok(Some(buf))
            }
            Err(ureq::Error::Status(404, _)) => Ok(None),
            Err(e) => Err(format_ureq_error("champion presign GET fallback failed", e)),
        }
    }
}

/// Handle to a running background [`R2ChampionWatcher`] thread.
pub struct ChampionWatchHandle {
    stop: Arc<AtomicBool>,
    stats: Arc<Mutex<ChampionWatchStats>>,
    join: Option<JoinHandle<()>>,
}

impl ChampionWatchHandle {
    /// Snapshot current watcher telemetry.
    #[must_use]
    pub fn stats(&self) -> ChampionWatchStats {
        self.stats.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Last verified champion manifest (persisted across restarts, `v0.9.6`).
    #[must_use]
    pub fn last_manifest(&self) -> Option<ChampionManifest> {
        self.stats.lock().ok().and_then(|g| g.last_manifest.clone())
    }

    /// Signal the background thread to stop and wait for it to exit cleanly.
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ChampionWatchHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

fn presign_get_endpoint(presign_url: &str) -> String {
    let trimmed = presign_url.trim_end_matches('/');
    if let Some(prefix) = trimmed.strip_suffix("/presign") {
        format!("{prefix}/presign-get")
    } else {
        format!("{trimmed}-get")
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(digest)
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

fn is_transient_status(code: u16) -> bool {
    matches!(code, 429 | 500 | 502 | 503 | 504)
}

fn put_bytes_with_retry(
    agent: &ureq::Agent,
    url: &str,
    ctx: &str,
    content_type: &str,
    bytes: &[u8],
) -> Result<(), String> {
    const MAX_ATTEMPTS: usize = 4;
    const BACKOFF_MS: [u64; 3] = [150, 450, 1200];
    let mut attempt = 0usize;
    loop {
        match agent
            .put(url)
            .set("Content-Type", content_type)
            .send_bytes(bytes)
        {
            Ok(_) => return Ok(()),
            Err(err) => {
                let retryable = match &err {
                    ureq::Error::Status(code, _) => is_transient_status(*code),
                    ureq::Error::Transport(_) => true,
                };
                if retryable && attempt + 1 < MAX_ATTEMPTS {
                    thread::sleep(Duration::from_millis(BACKOFF_MS[attempt]));
                    attempt += 1;
                    continue;
                }
                return Err(format_ureq_error(ctx, err));
            }
        }
    }
}

fn get_bytes_with_retry(
    agent: &ureq::Agent,
    url: &str,
    ctx: &str,
) -> Result<Option<Vec<u8>>, String> {
    const MAX_ATTEMPTS: usize = 3;
    const BACKOFF_MS: [u64; 2] = [150, 450];
    let mut attempt = 0usize;
    loop {
        match agent.get(url).call() {
            Ok(resp) => {
                let mut buf = Vec::new();
                resp.into_reader()
                    .read_to_end(&mut buf)
                    .map_err(|e| format!("{ctx}: read body: {e}"))?;
                return Ok(Some(buf));
            }
            Err(ureq::Error::Status(404, _)) => return Ok(None),
            Err(err) => {
                let retryable = match &err {
                    ureq::Error::Status(code, _) => is_transient_status(*code),
                    ureq::Error::Transport(_) => true,
                };
                if retryable && attempt + 1 < MAX_ATTEMPTS {
                    thread::sleep(Duration::from_millis(BACKOFF_MS[attempt]));
                    attempt += 1;
                    continue;
                }
                return Err(format_ureq_error(ctx, err));
            }
        }
    }
}

fn pct_encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                use std::fmt::Write as _;
                let _ = write!(out, "%{b:02X}");
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::io::Write;
    use std::net::TcpListener;
    use watt_rl_sdk::{DecisionHead, HeadKind, MultiHeadPolicy};

    /// Build a real WRL6 checkpoint stamped with a `WMD1` footer carrying `schema_hash`.
    fn make_stamped_wrl6(
        obs_dim: usize,
        hidden: usize,
        schema_hash: u64,
        seed_val: f32,
    ) -> Vec<u8> {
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
        let mut bytes = p.to_bytes();
        let meta = PolicyMetadata {
            obs_dim: obs_dim as u32,
            hidden_size: hidden as u32,
            num_layers: 1,
            num_actions: 2,
            schema_hash,
            ..PolicyMetadata::default()
        };
        meta.append_to(&mut bytes);
        bytes
    }

    /// Minimal in-memory mock `watt-mc` + R2 server supporting:
    /// - `POST /v1/datasets/presign` (PUT presign)
    /// - `POST /v1/datasets/presign-get` (GET presign)
    /// - `PUT /r2/<project>/<key>`
    /// - `GET /r2/<project>/<key>`
    fn spawn_mock_r2_server(
        store: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
        corrupt_next_get_key: Arc<Mutex<Option<String>>>,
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

                // Read HTTP headers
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
                        if k.eq_ignore_ascii_case("content-length") {
                            v.trim().parse().ok()
                        } else {
                            None
                        }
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

                if method == "POST" && path == "/v1/datasets/presign" {
                    let req: serde_json::Value = serde_json::from_slice(body).unwrap();
                    let project = req["project"].as_str().unwrap();
                    let objs = req["objects"].as_array().unwrap();
                    let mut resp_objs = Vec::new();
                    let db = store.lock().unwrap();
                    for o in objs {
                        let key = o["key"].as_str().unwrap();
                        let overwrite = o["overwrite"].as_bool().unwrap_or(false);
                        let full = format!("{project}/{key}");
                        if !overwrite && db.contains_key(&full) {
                            resp_objs.push(serde_json::json!({
                                "key": key,
                                "status": "exists"
                            }));
                        } else {
                            resp_objs.push(serde_json::json!({
                                "key": key,
                                "status": "upload",
                                "put_url": format!("{base_srv}/r2/{full}")
                            }));
                        }
                    }
                    let resp_body = serde_json::json!({ "objects": resp_objs }).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if method == "POST" && path == "/v1/datasets/presign-get" {
                    let req: serde_json::Value = serde_json::from_slice(body).unwrap();
                    let project = req["project"].as_str().unwrap();
                    let keys = req["keys"].as_array().unwrap();
                    let mut resp_objs = Vec::new();
                    for k in keys {
                        let key = k.as_str().unwrap();
                        resp_objs.push(serde_json::json!({
                            "key": key,
                            "get_url": format!("{base_srv}/r2/{project}/{key}")
                        }));
                    }
                    let resp_body = serde_json::json!({ "objects": resp_objs }).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if method == "PUT" && path.starts_with("/r2/") {
                    let full = &path[4..];
                    store
                        .lock()
                        .unwrap()
                        .insert(full.to_string(), body.to_vec());
                    let _ = stream.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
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
    fn v084_r2_champion_publish_watch_hot_reload_and_corrupt_rejection() {
        let r2_db = Arc::new(Mutex::new(BTreeMap::<String, Vec<u8>>::new()));
        let corrupt_key = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (base_url, srv) = spawn_mock_r2_server(
            Arc::clone(&r2_db),
            Arc::clone(&corrupt_key),
            Arc::clone(&stop),
        );

        let dir = std::env::temp_dir().join(format!("watt_v084_champ_sync_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChampionStore::open(&dir).expect("open ChampionStore");
        let cfg = WattConfig::new(&base_url, "test-watt-api-key");

        let schema_v1: u64 = 0xCAFE_BABE_1234_5678;
        let publisher = R2ChampionPublisher::from_watt_config(&cfg);
        let watcher = R2ChampionWatcher::from_watt_config(&cfg, "shreddys", store.clone())
            .with_expected_schema_hash(schema_v1);

        // 0. Before anything is published -> NoRemoteManifest
        assert_eq!(
            watcher.poll_once().unwrap(),
            ChampionSyncOutcome::NoRemoteManifest
        );

        // 1. Publish Gen-1 champion via keyless presign
        let wrl6_gen1 = make_stamped_wrl6(4, 8, schema_v1, 1.25);
        let m1 = ChampionManifest {
            generation: 1,
            schema_hash: schema_v1,
            lockbox_score: 0.72,
            source: "protein-sweep".to_string(),
            notes: Some("gen-1 baseline".to_string()),
            ..ChampionManifest::default()
        };
        let pub1 = publisher.publish("shreddys", &wrl6_gen1, &m1).unwrap();
        assert!(!pub1.artifact_deduped);
        assert_eq!(pub1.manifest_url, "r2://shreddys/champion/manifest.json");
        assert!(pub1.manifest.artifact_key.starts_with("champion/gen-1-"));

        // 2. Watcher polls -> downloads, verifies sha256 + WMD1 schema_hash, atomically installs
        let mut last_seen_gen = 0u64;
        let out1 = watcher.poll_once().unwrap();
        match out1 {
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
        // ChampionStore::poll_reload must trigger immediately and load the exact policy!
        let reloaded_path = store
            .poll_reload(&mut last_seen_gen)
            .expect("ChampionStore must hot-reload after watcher install");
        assert_eq!(last_seen_gen, 1);
        let loaded = MultiHeadPolicy::from_bytes(&std::fs::read(&reloaded_path).unwrap())
            .expect("valid WRL6");
        assert!((loaded.heads[0].bias[0] - 1.25).abs() < 1e-6);

        // 3. Re-polling with no remote change -> UpToDate (zero download)
        assert!(matches!(
            watcher.poll_once().unwrap(),
            ChampionSyncOutcome::UpToDate { generation: 1, .. }
        ));
        assert!(store.poll_reload(&mut last_seen_gen).is_none());

        // 4. Publish Gen-2 champion, but inject 1-bit corruption on GET -> MUST BE REJECTED
        //    and live Gen-1 incumbent MUST remain untouched!
        let wrl6_gen2 = make_stamped_wrl6(4, 8, schema_v1, 2.50);
        let m2 = ChampionManifest {
            generation: 2,
            schema_hash: schema_v1,
            lockbox_score: 0.85,
            source: "openevolve".to_string(),
            ..ChampionManifest::default()
        };
        let pub2 = publisher.publish("shreddys", &wrl6_gen2, &m2).unwrap();
        *corrupt_key.lock().unwrap() = Some(format!("shreddys/{}", pub2.manifest.artifact_key));

        let err = watcher
            .poll_once()
            .expect_err("corrupt sha256 download must be rejected");
        assert!(
            err.contains("sha256 mismatch"),
            "unexpected error message: {err}"
        );
        // Incumbent on disk is still Gen-1 (bias[0] == 1.25) and generation is still 1!
        assert_eq!(store.champion_generation(), 1);
        let still_gen1 =
            MultiHeadPolicy::from_bytes(&std::fs::read(store.champion_path()).unwrap()).unwrap();
        assert!((still_gen1.heads[0].bias[0] - 1.25).abs() < 1e-6);

        // 5. Next poll (uncorrupted) succeeds and hot-reloads Gen-2!
        assert!(matches!(
            watcher.poll_once().unwrap(),
            ChampionSyncOutcome::Updated {
                local_generation: 2,
                ..
            }
        ));
        let path2 = store
            .poll_reload(&mut last_seen_gen)
            .expect("Gen-2 hot-reload");
        assert_eq!(last_seen_gen, 2);
        let loaded2 = MultiHeadPolicy::from_bytes(&std::fs::read(&path2).unwrap()).unwrap();
        assert!((loaded2.heads[0].bias[0] - 2.50).abs() < 1e-6);

        // 6. Publish Gen-3 with WRONG WMD1 schema_hash -> watcher MUST reject & keep Gen-2!
        let wrl6_bad_schema = make_stamped_wrl6(4, 8, 0x9999_8888_7777_6666, 9.99);
        let m3 = ChampionManifest {
            generation: 3,
            schema_hash: 0x9999_8888_7777_6666,
            lockbox_score: 0.99,
            source: "autopilot".to_string(),
            ..ChampionManifest::default()
        };
        let _ = publisher
            .publish("shreddys", &wrl6_bad_schema, &m3)
            .unwrap();
        let schema_err = watcher
            .poll_once()
            .expect_err("wrong schema_hash must be rejected");
        assert!(
            schema_err.contains("schema_hash"),
            "unexpected error message: {schema_err}"
        );
        assert_eq!(store.champion_generation(), 2);

        // 7. Non-WRL6 artifact (PEFT `adapter.safetensors`, `schema_hash == 0`):
        //    skips WMD1 check while still enforcing strict sha256 + monotonic generation!
        let dir_lora =
            std::env::temp_dir().join(format!("watt_v084_lora_sync_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir_lora);
        let lora_store = ChampionStore::open_with_filename(&dir_lora, "adapter.safetensors")
            .expect("open lora ChampionStore");
        let lora_watcher =
            R2ChampionWatcher::from_watt_config(&cfg, "rust-evolve", lora_store.clone());

        let fake_safetensors =
            b"\x18\x00\x00\x00\x00\x00\x00\x00{\"lora_a\":{\"dtype\":\"F16\"}}rawweights";
        let lora_m1 = ChampionManifest {
            generation: 1,
            schema_hash: 0,
            lockbox_score: 0.91,
            source: "grpo".to_string(),
            notes: Some("Qwen3.5-0.8B LoRA gen-1".to_string()),
            ..ChampionManifest::default()
        };
        let lora_pub = publisher
            .publish_artifact("rust-evolve", fake_safetensors, "safetensors", &lora_m1)
            .expect("publish safetensors");
        assert!(lora_pub.manifest.artifact_key.ends_with(".safetensors"));
        assert_eq!(lora_pub.manifest.schema_hash, 0);

        let mut lora_gen = 0u64;
        assert!(matches!(
            lora_watcher.poll_once().unwrap(),
            ChampionSyncOutcome::Updated {
                local_generation: 1,
                ..
            }
        ));
        let lora_path = lora_store
            .poll_reload(&mut lora_gen)
            .expect("safetensors hot-reload");
        assert_eq!(lora_gen, 1);
        assert_eq!(std::fs::read(&lora_path).unwrap(), fake_safetensors);

        // Corrupt gen-2 safetensors must still be rejected by sha256!
        let fake_safetensors_v2 =
            b"\x18\x00\x00\x00\x00\x00\x00\x00{\"lora_a\":{\"dtype\":\"F16\"}}gen2weight";
        let lora_m2 = ChampionManifest {
            generation: 2,
            schema_hash: 0,
            lockbox_score: 0.94,
            source: "grpo".to_string(),
            ..ChampionManifest::default()
        };
        let lora_pub2 = publisher
            .publish_artifact("rust-evolve", fake_safetensors_v2, "safetensors", &lora_m2)
            .unwrap();
        *corrupt_key.lock().unwrap() =
            Some(format!("rust-evolve/{}", lora_pub2.manifest.artifact_key));
        assert!(lora_watcher
            .poll_once()
            .expect_err("corrupt safetensors must be rejected")
            .contains("sha256 mismatch"));
        assert_eq!(lora_store.champion_generation(), 1);
        assert_eq!(
            std::fs::read(lora_store.champion_path()).unwrap(),
            fake_safetensors
        );

        stop.store(true, Ordering::Release);
        let _ = srv.join();
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir_lora);
    }

    #[test]
    fn v085_spawn_with_bytes_callback_and_structured_on_error_hook() {
        let r2_db = Arc::new(Mutex::new(BTreeMap::<String, Vec<u8>>::new()));
        let corrupt_key = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (base_url, srv) = spawn_mock_r2_server(
            Arc::clone(&r2_db),
            Arc::clone(&corrupt_key),
            Arc::clone(&stop),
        );

        let dir = std::env::temp_dir().join(format!("watt_v085_bytes_cb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChampionStore::open(&dir).expect("open ChampionStore");
        let cfg = WattConfig::new(&base_url, "test-watt-api-key");
        let schema_v1: u64 = 0x1122_3344_5566_7788;

        let publisher = R2ChampionPublisher::from_watt_config(&cfg);
        let wrl6_gen1 = make_stamped_wrl6(4, 8, schema_v1, 3.25);
        let m1 = ChampionManifest {
            generation: 1,
            schema_hash: schema_v1,
            lockbox_score: 0.88,
            source: "autopilot".to_string(),
            ..ChampionManifest::default()
        };
        publisher.publish("asg", &wrl6_gen1, &m1).unwrap();

        let received = Arc::new(Mutex::new(
            Option::<(u64, std::path::PathBuf, Vec<u8>)>::None,
        ));
        let received_cb = Arc::clone(&received);
        let errors = Arc::new(Mutex::new(Vec::<String>::new()));
        let errors_cb = Arc::clone(&errors);

        let handle = R2ChampionWatcher::from_watt_config(&cfg, "asg", store.clone())
            .with_poll_interval(Duration::from_millis(60))
            .with_expected_schema_hash(schema_v1)
            .with_on_error(move |err| {
                errors_cb.lock().unwrap().push(err.to_string());
            })
            .spawn_with_bytes_callback(move |manifest, path, bytes| {
                *received_cb.lock().unwrap() =
                    Some((manifest.generation, path.to_path_buf(), bytes.to_vec()));
            });

        // Wait up to 2s for initial poll to deliver in-memory bytes to callback
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline && received.lock().unwrap().is_none() {
            thread::sleep(Duration::from_millis(15));
        }
        let (gen, path, bytes) = received
            .lock()
            .unwrap()
            .clone()
            .expect("spawn_with_bytes_callback must fire on gen-1");
        assert_eq!(gen, 1);
        assert_eq!(path, store.champion_path());
        assert_eq!(bytes, wrl6_gen1);

        // Publish gen-2 with wrong schema_hash -> triggers structured on_error hook (no panic/eprintln)
        let bad_wrl6 = make_stamped_wrl6(4, 8, 0xAAAA_BBBB_CCCC_DDDD, 9.0);
        let m2 = ChampionManifest {
            generation: 2,
            schema_hash: 0xAAAA_BBBB_CCCC_DDDD,
            lockbox_score: 0.99,
            source: "autopilot".to_string(),
            ..ChampionManifest::default()
        };
        publisher.publish("asg", &bad_wrl6, &m2).unwrap();

        let deadline2 = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline2 && errors.lock().unwrap().is_empty() {
            thread::sleep(Duration::from_millis(15));
        }
        let errs = errors.lock().unwrap().clone();
        assert!(
            errs.iter().any(|e| e.contains("schema_hash")),
            "expected structured on_error hook to capture schema_hash error, got {errs:?}"
        );

        handle.stop();
        stop.store(true, Ordering::Release);
        let _ = srv.join();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v096_restart_fires_callback_once_and_persists_last_manifest() {
        let r2_db = Arc::new(Mutex::new(BTreeMap::<String, Vec<u8>>::new()));
        let corrupt_key = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));
        let (base_url, srv) = spawn_mock_r2_server(
            Arc::clone(&r2_db),
            Arc::clone(&corrupt_key),
            Arc::clone(&stop),
        );

        let dir = std::env::temp_dir().join(format!("watt_v096_restart_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChampionStore::open(&dir).expect("open ChampionStore");
        let cfg = WattConfig::new(&base_url, "test-watt-api-key");
        let schema: u64 = 0x0102_0304_0506_0708;

        let publisher = R2ChampionPublisher::from_watt_config(&cfg);
        let wrl6 = make_stamped_wrl6(4, 8, schema, 1.5);
        let m1 = ChampionManifest {
            generation: 7,
            schema_hash: schema,
            lockbox_score: 0.91,
            source: "autopilot".to_string(),
            notes: Some("loops=2".to_string()),
            ..ChampionManifest::default()
        };
        publisher.publish("asg", &wrl6, &m1).unwrap();

        // 1. First pod: installs gen 7 and persists the manifest next to the champion.
        let w1 = R2ChampionWatcher::from_watt_config(&cfg, "asg", store.clone())
            .with_expected_schema_hash(schema);
        assert!(matches!(
            w1.poll_once().unwrap(),
            ChampionSyncOutcome::Updated { .. }
        ));
        assert_eq!(
            w1.last_manifest().unwrap().notes.as_deref(),
            Some("loops=2")
        );
        assert!(w1.local_manifest_path().exists());

        // 2. Restarted pod: manifest is known before any network call...
        let w2 = R2ChampionWatcher::from_watt_config(&cfg, "asg", store.clone())
            .with_poll_interval(Duration::from_secs(30))
            .with_expected_schema_hash(schema);
        assert_eq!(w2.last_manifest().unwrap().generation, 7);

        // ...and the callback fires exactly once on the first (up-to-date) poll.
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
        let got = fired.lock().unwrap().clone();
        assert_eq!(got, vec![(7, Some("loops=2".to_string()), wrl6.len())]);
        assert_eq!(handle.last_manifest().unwrap().generation, 7);
        handle.stop();

        // 3. Offline restart (server down): the persisted manifest still drives one callback.
        stop.store(true, Ordering::Release);
        let _ = srv.join();
        let fired2 = Arc::new(Mutex::new(0usize));
        let fired2_cb = Arc::clone(&fired2);
        let handle2 = R2ChampionWatcher::from_watt_config(&cfg, "asg", store.clone())
            .with_poll_interval(Duration::from_secs(30))
            .with_on_error(|_| {})
            .spawn_with_bytes_callback(move |m, _, _| {
                assert_eq!(m.notes.as_deref(), Some("loops=2"));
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
}
