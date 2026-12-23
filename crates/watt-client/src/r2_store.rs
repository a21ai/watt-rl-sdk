//! R2 storage transport ([`WattTransport`]) and content-addressed artifact / lockbox store
//! ([`ContentStore`]).

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use watt_rl_sdk::wire::{
    blob_key, lockbox_manifest_key, ArtifactKind, ArtifactRef, LockboxManifest, LockboxShard,
    WIRE_SCHEMA_VERSION,
};

use crate::auth::{format_ureq_error, now_ms, sha256_hex, watt_home, WattConfig};
use crate::dataset::{put_bytes_with_retry, with_retry, DatasetCache, R2Config};

pub const DEFAULT_CACHE_BYTES: u64 = 20 << 30;
pub const MAX_OBJECT_BYTES: u64 = 8 << 30;
pub(crate) const UPLOAD_WORKERS: usize = 16;

pub(crate) fn map_parallel<T: Sync, R: Send>(
    items: &[T],
    label: &str,
    f: impl Fn(&T) -> Result<R, String> + Sync,
) -> Result<Vec<R>, String> {
    let total = items.len();
    if total == 0 {
        return Ok(Vec::new());
    }
    let workers = total.min(UPLOAD_WORKERS);
    let (next, done, failed) = (
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicBool::new(false),
    );
    let last_log = Mutex::new(Instant::now());
    let slots: Mutex<Vec<Option<R>>> = Mutex::new((0..total).map(|_| None).collect());
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    let step = (total / 20).clamp(1, 32);

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                if failed.load(Ordering::Acquire) {
                    break;
                }
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                match f(&items[idx]) {
                    Ok(v) => {
                        slots.lock().unwrap()[idx] = Some(v);
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if total > 1 {
                            let periodic = d == total || d % step == 0;
                            let emit = last_log.lock().ok().is_some_and(|mut t| {
                                let due = periodic || t.elapsed() >= Duration::from_secs(2);
                                if due {
                                    *t = Instant::now();
                                }
                                due
                            });
                            if emit {
                                eprintln!("[sync] {label} {d}/{total}");
                            }
                        }
                    }
                    Err(e) => {
                        failed.store(true, Ordering::Release);
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        break;
                    }
                }
            });
        }
    });
    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }
    Ok(slots
        .into_inner()
        .unwrap()
        .into_iter()
        .map(Option::unwrap)
        .collect())
}

/// Direct S3v4 R2 access (`WATT_R2_*` / `r2.env`) or keyless presigned reads via Mission Control.
#[derive(Debug, Clone)]
pub enum WattTransport {
    Direct(ContentStore),
    Presigned(WattConfig),
}

impl WattTransport {
    pub fn from_env(service: Option<&str>) -> Result<Self, String> {
        match R2Config::from_env() {
            Ok(r2) => Ok(Self::Direct(ContentStore::new(r2))),
            Err(r2_err) => WattConfig::from_env(service)
                .map(Self::Presigned)
                .map_err(|e| {
                    format!(
                        "needs R2 credentials (WATT_R2_* or ~/.config/watt/r2.env: {r2_err}) \
                         or a Watt API key ({e})"
                    )
                }),
        }
    }

    #[must_use]
    pub fn root_label(&self) -> String {
        match self {
            Self::Direct(store) => format!("r2://{}", store.bucket()),
            Self::Presigned(_) => "watt presign".into(),
        }
    }

    pub fn get_object(
        &self,
        project: &str,
        key: &str,
        absolute: bool,
    ) -> Result<Option<Vec<u8>>, String> {
        match self {
            Self::Direct(store) => store.get_object(&if absolute {
                key.to_string()
            } else {
                format!("{project}/{key}")
            }),
            Self::Presigned(cfg) => presigned_get(cfg, project, key, absolute),
        }
    }

    pub fn put_bytes(&self, bytes: &[u8], kind: ArtifactKind) -> Result<ArtifactRef, String> {
        match self {
            Self::Direct(store) => store.put_bytes(bytes, kind),
            Self::Presigned(cfg) => {
                let agent = parallel_agent();
                presigned_put_blob(cfg, &agent, bytes, kind)
            }
        }
    }

    pub fn put_object_under(
        &self,
        project: &str,
        rel_key: &str,
        sha256: &str,
        bytes: &[u8],
        overwrite: bool,
    ) -> Result<(), String> {
        match self {
            Self::Direct(store) => store.put_object(&format!("{project}/{rel_key}"), bytes),
            Self::Presigned(cfg) => {
                let agent = parallel_agent();
                presigned_put(cfg, &agent, project, rel_key, sha256, bytes, overwrite)
            }
        }
    }

    pub fn seal_lockbox(
        &self,
        project: &str,
        capability: &str,
        shard_paths: &[PathBuf],
        split_def: &str,
        remove_local: bool,
    ) -> Result<(LockboxManifest, ArtifactRef), String> {
        match self {
            Self::Direct(store) => {
                store.seal_lockbox(project, capability, shard_paths, split_def, remove_local)
            }
            Self::Presigned(cfg) => presigned_seal_lockbox(
                cfg,
                project,
                capability,
                shard_paths,
                split_def,
                remove_local,
            ),
        }
    }
}

pub(crate) fn parallel_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(15))
        .timeout_read(Duration::from_secs(600))
        .max_idle_connections(UPLOAD_WORKERS * 2)
        .max_idle_connections_per_host(UPLOAD_WORKERS)
        .user_agent(crate::auth::USER_AGENT)
        .build()
}

const PRESIGN_BATCH: usize = 100;
const PRESIGN_UPLOAD_WAVE: usize = 32;

#[derive(Debug, Clone)]
pub(crate) struct PresignedSlot {
    pub(crate) put_url: String,
    pub(crate) headers: Vec<(String, String)>,
}

pub(crate) struct PresignedUpload<'a> {
    pub(crate) rel_key: &'a str,
    pub(crate) display_key: String,
    pub(crate) sha256: &'a str,
    pub(crate) bytes: &'a [u8],
    pub(crate) overwrite: bool,
}

fn is_expired_presign_error(err: &str) -> bool {
    err.contains("HTTP 403")
        && (err.contains("ExpiredRequest") || err.contains("Request has expired"))
}

/// Request presigned PUT URLs (plus signed headers) for a batch of objects in chunks of 100.
/// Map values are `None` when the server reports `status == "exists"`.
pub(crate) fn presign_put_batch(
    cfg: &WattConfig,
    agent: &ureq::Agent,
    project: &str,
    items: &[(&str, &str, u64, bool)],
) -> Result<std::collections::HashMap<String, Option<PresignedSlot>>, String> {
    let mut slots = std::collections::HashMap::with_capacity(items.len());
    if items.is_empty() {
        return Ok(slots);
    }
    let url = format!("{}/v1/datasets/presign", cfg.base_url.trim_end_matches('/'));
    let auth = format!("Bearer {}", cfg.api_key);
    for chunk in items.chunks(PRESIGN_BATCH) {
        let objs: Vec<serde_json::Value> = chunk
            .iter()
            .map(|&(key, sha256, bytes, overwrite)| {
                serde_json::json!({
                    "key": key,
                    "sha256": sha256,
                    "bytes": bytes,
                    "overwrite": overwrite,
                })
            })
            .collect();
        let req = serde_json::json!({
            "project": project,
            "objects": objs,
        })
        .to_string();
        let ctx = format!("presign PUT batch {project} ({} objects)", chunk.len());
        let parsed: serde_json::Value = with_retry(&ctx, &[200, 600, 1500], || {
            Ok(agent
                .post(&url)
                .set("Authorization", &auth)
                .set("Content-Type", "application/json")
                .send_string(&req))
        })?
        .into_json()
        .map_err(|e| format!("{ctx}: decode reply: {e}"))?;
        let arr = parsed
            .get("objects")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| format!("{ctx}: response missing objects array"))?;
        for &(rel_key, _, _, _) in chunk {
            let entry = arr
                .iter()
                .find(|o| o.get("key").and_then(serde_json::Value::as_str) == Some(rel_key))
                .ok_or_else(|| format!("{ctx}: response missing object `{rel_key}`"))?;
            if entry.get("status").and_then(serde_json::Value::as_str) == Some("exists") {
                slots.insert(rel_key.to_string(), None);
                continue;
            }
            let put_url = entry
                .get("put_url")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| format!("{ctx}: response missing put_url for `{rel_key}`"))?
                .to_string();
            let headers = entry
                .get("headers")
                .and_then(serde_json::Value::as_object)
                .into_iter()
                .flatten()
                .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
                .collect();
            slots.insert(
                rel_key.to_string(),
                Some(PresignedSlot { put_url, headers }),
            );
        }
    }
    Ok(slots)
}

pub(crate) fn upload_presigned_slot(
    agent: &ureq::Agent,
    ctx: &str,
    slot: &PresignedSlot,
    bytes: &[u8],
) -> Result<(), String> {
    let hdrs: Vec<(&str, &str)> = slot
        .headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    put_bytes_with_retry(
        agent,
        &slot.put_url,
        ctx,
        "application/octet-stream",
        &hdrs,
        bytes,
    )
}

/// Presign and upload objects lazily in waves of [`PRESIGN_UPLOAD_WAVE`] (32) so long uploads
/// over slow uplinks never outlive R2's 15-minute presign TTL, and automatically re-presign +
/// retry any individual PUT that returns `HTTP 403 ExpiredRequest`.
pub(crate) fn upload_presigned_waves(
    cfg: &WattConfig,
    agent: &ureq::Agent,
    project: &str,
    label: &str,
    items: &[PresignedUpload<'_>],
) -> Result<usize, String> {
    let mut uploaded = 0usize;
    for wave in items.chunks(PRESIGN_UPLOAD_WAVE) {
        let req: Vec<(&str, &str, u64, bool)> = wave
            .iter()
            .map(|u| (u.rel_key, u.sha256, u.bytes.len() as u64, u.overwrite))
            .collect();
        let slots = presign_put_batch(cfg, agent, project, &req)?;
        let to_upload: Vec<(&PresignedUpload<'_>, &PresignedSlot)> = wave
            .iter()
            .filter_map(|u| Some((u, slots.get(u.rel_key)?.as_ref()?)))
            .collect();
        uploaded += to_upload.len();
        if !to_upload.is_empty() {
            map_parallel(&to_upload, label, |(u, slot)| {
                let ctx = format!("R2 presigned PUT {}", u.display_key);
                match upload_presigned_slot(agent, &ctx, slot, u.bytes) {
                    Ok(()) => Ok(()),
                    Err(e) if is_expired_presign_error(&e) => presigned_put(
                        cfg,
                        agent,
                        project,
                        u.rel_key,
                        u.sha256,
                        u.bytes,
                        u.overwrite,
                    ),
                    Err(e) => Err(e),
                }
            })?;
        }
    }
    Ok(uploaded)
}

pub(crate) fn presigned_put(
    cfg: &WattConfig,
    agent: &ureq::Agent,
    project: &str,
    rel_key: &str,
    sha256: &str,
    bytes: &[u8],
    overwrite: bool,
) -> Result<(), String> {
    let slots = presign_put_batch(
        cfg,
        agent,
        project,
        &[(rel_key, sha256, bytes.len() as u64, overwrite)],
    )?;
    if let Some(Some(slot)) = slots.get(rel_key) {
        upload_presigned_slot(
            agent,
            &format!("R2 presigned PUT {project}/{rel_key}"),
            slot,
            bytes,
        )?;
    }
    Ok(())
}

fn presigned_put_blob(
    cfg: &WattConfig,
    agent: &ureq::Agent,
    bytes: &[u8],
    kind: ArtifactKind,
) -> Result<ArtifactRef, String> {
    let sha256 = sha256_hex(bytes);
    let rel_key = format!("sha256/{sha256}");
    presigned_put(cfg, agent, "blobs", &rel_key, &sha256, bytes, false)?;
    Ok(ArtifactRef {
        bucket: None,
        key: blob_key(&sha256),
        sha256,
        bytes: bytes.len() as u64,
        kind,
    })
}

fn presigned_seal_lockbox(
    cfg: &WattConfig,
    project: &str,
    capability: &str,
    shard_paths: &[PathBuf],
    split_def: &str,
    remove_local: bool,
) -> Result<(LockboxManifest, ArtifactRef), String> {
    if shard_paths.is_empty() {
        return Err("a lockbox needs at least one shard".into());
    }
    let hash = watt_rl_sdk::schema::lockbox::lockbox_hash_shards(shard_paths, split_def)
        .map_err(|e| format!("hash lockbox shards: {e}"))?;
    let version_id = watt_rl_sdk::lockbox_version_id(project, capability, hash);
    let mut sorted: Vec<&PathBuf> = shard_paths.iter().collect();
    sorted.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    let agent = parallel_agent();
    let prepared: Vec<(String, String, String, Vec<u8>)> =
        map_parallel(&sorted, "lockbox-hash", |p| {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .ok_or_else(|| format!("shard path {} has no file name", p.display()))?;
            let bytes = fs::read(p).map_err(|e| format!("read {}: {e}", p.display()))?;
            let sha256 = sha256_hex(&bytes);
            let rel_key = format!("sha256/{sha256}");
            Ok((name, sha256, rel_key, bytes))
        })?;
    let uploads: Vec<PresignedUpload<'_>> = prepared
        .iter()
        .map(|(_, sha, rel, b)| PresignedUpload {
            rel_key: rel.as_str(),
            display_key: format!("blobs/{rel}"),
            sha256: sha.as_str(),
            bytes: b.as_slice(),
            overwrite: false,
        })
        .collect();
    upload_presigned_waves(cfg, &agent, "blobs", "lockbox", &uploads)?;
    let shards: Vec<LockboxShard> = prepared
        .into_iter()
        .map(|(name, sha256, _, bytes)| LockboxShard {
            name,
            artifact: ArtifactRef {
                bucket: None,
                key: blob_key(&sha256),
                sha256,
                bytes: bytes.len() as u64,
                kind: ArtifactKind::LockboxShard,
            },
        })
        .collect();
    let manifest = LockboxManifest {
        schema: WIRE_SCHEMA_VERSION,
        version_id: version_id.clone(),
        project: project.into(),
        capability: capability.into(),
        split_def: split_def.into(),
        sealed_ms: now_ms(),
        shards,
    };
    manifest.validate().map_err(|e| e.to_string())?;
    let key = lockbox_manifest_key(&version_id);
    let rel_key = key.strip_prefix("lockboxes/").unwrap_or(&key);
    let body = manifest.to_json().into_bytes();
    let body_sha = sha256_hex(&body);
    presigned_put(cfg, &agent, "lockboxes", rel_key, &body_sha, &body, false)?;
    let r = ArtifactRef {
        bucket: None,
        key,
        sha256: body_sha,
        bytes: body.len() as u64,
        kind: ArtifactKind::Lockbox,
    };
    if remove_local {
        for p in shard_paths {
            fs::remove_file(p).map_err(|e| format!("remove {}: {e}", p.display()))?;
        }
    }
    Ok((manifest, r))
}

fn get_bounded(
    agent: &ureq::Agent,
    ctx: &str,
    backoff: &[u64],
    mut url: impl FnMut() -> String,
) -> Result<Option<Vec<u8>>, String> {
    with_retry(ctx, backoff, || match agent.get(&url()).call() {
        Ok(resp) => {
            let mut buf = Vec::new();
            resp.into_reader()
                .take(MAX_OBJECT_BYTES + 1)
                .read_to_end(&mut buf)
                .map_err(|e| format!("{ctx}: read: {e}"))?;
            if buf.len() as u64 > MAX_OBJECT_BYTES {
                return Err(format!("{ctx}: larger than {MAX_OBJECT_BYTES} bytes"));
            }
            Ok(Ok(Some(buf)))
        }
        Err(ureq::Error::Status(404, _)) => Ok(Ok(None)),
        Err(e) => Ok(Err(e)),
    })
}

pub(crate) fn presigned_get(
    cfg: &WattConfig,
    project: &str,
    key: &str,
    absolute: bool,
) -> Result<Option<Vec<u8>>, String> {
    let agent = cfg.agent();
    let url = format!(
        "{}/v1/datasets/presign-get",
        cfg.base_url.trim_end_matches('/')
    );
    let mut req = serde_json::json!({ "keys": [key] });
    if !project.is_empty() {
        req["project"] = serde_json::json!(project);
    }
    if absolute {
        req["absolute"] = serde_json::json!(true);
    }
    let parsed: serde_json::Value = agent
        .post(&url)
        .set("Authorization", &format!("Bearer {}", cfg.api_key))
        .set("Content-Type", "application/json")
        .send_string(&req.to_string())
        .map_err(|e| format_ureq_error("presign-get request failed", e))?
        .into_json()
        .map_err(|e| format!("presign-get json decode failed: {e}"))?;
    let get_url = parsed
        .get("objects")
        .and_then(serde_json::Value::as_array)
        .into_iter()
        .flatten()
        .find(|o| o.get("key").and_then(serde_json::Value::as_str) == Some(key))
        .and_then(|o| o.get("get_url")?.as_str())
        .ok_or_else(|| format!("presign-get response missing URL for `{key}`"))?;
    get_bounded(
        &agent,
        &format!("R2 presigned GET {key}"),
        &[150, 450],
        || get_url.into(),
    )
}

fn decode_lockbox(key: &str, raw: &[u8]) -> Result<LockboxManifest, String> {
    let text = std::str::from_utf8(raw).map_err(|_| format!("`{key}` is not UTF-8"))?;
    LockboxManifest::from_json(text).map_err(|e| e.to_string())
}

#[derive(Debug, Clone)]
pub struct ContentStore {
    r2: R2Config,
    agent: ureq::Agent,
    cache: DatasetCache,
}

impl ContentStore {
    #[must_use]
    pub fn new(r2: R2Config) -> Self {
        Self {
            r2,
            agent: ureq::AgentBuilder::new()
                .timeout_connect(std::time::Duration::from_secs(15))
                .timeout_read(std::time::Duration::from_secs(600))
                .max_idle_connections(UPLOAD_WORKERS * 2)
                .max_idle_connections_per_host(UPLOAD_WORKERS)
                .user_agent(crate::auth::USER_AGENT)
                .build(),
            cache: DatasetCache::new(watt_home().join("cache"), DEFAULT_CACHE_BYTES),
        }
    }

    #[must_use]
    pub fn bucket(&self) -> &str {
        &self.r2.bucket
    }

    #[must_use]
    pub fn with_cache(mut self, cache: DatasetCache) -> Self {
        self.cache = cache;
        self
    }

    pub fn put_bytes(&self, bytes: &[u8], kind: ArtifactKind) -> Result<ArtifactRef, String> {
        let sha256 = sha256_hex(bytes);
        let key = blob_key(&sha256);
        self.put_object(&key, bytes)?;
        Ok(ArtifactRef {
            bucket: None,
            key,
            sha256,
            bytes: bytes.len() as u64,
            kind,
        })
    }

    pub fn put_file(&self, path: &Path, kind: ArtifactKind) -> Result<ArtifactRef, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        self.put_bytes(&bytes, kind)
    }

    pub fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        get_bounded(
            &self.agent,
            &format!("R2 GET {key}"),
            &[200, 600, 1500],
            || self.r2.presign_url("GET", key, 900),
        )
    }

    pub(crate) fn has_object(&self, key: &str, bytes: u64) -> bool {
        self.r2.head_object_matches(&self.agent, key, bytes)
    }

    pub fn put_object(&self, key: &str, bytes: &[u8]) -> Result<(), String> {
        if key.starts_with("blobs/") && self.has_object(key, bytes.len() as u64) {
            return Ok(());
        }
        self.r2.put_object(&self.agent, key, bytes)
    }

    pub fn get_bytes(&self, r: &ArtifactRef) -> Result<Vec<u8>, String> {
        let bytes = self
            .get_object(&r.key)?
            .ok_or_else(|| format!("R2 object `{}` not found", r.key))?;
        if bytes.len() as u64 != r.bytes || sha256_hex(&bytes) != r.sha256 {
            return Err(format!(
                "R2 object `{}` does not match its ref (size or sha256)",
                r.key
            ));
        }
        Ok(bytes)
    }

    pub fn get_cached(&self, r: &ArtifactRef) -> Result<PathBuf, String> {
        let path = self.cache.blob_path(&r.sha256);
        if fs::metadata(&path).is_ok_and(|m| m.len() == r.bytes) {
            return Ok(path);
        }
        self.cache.put_verified(&r.sha256, &self.get_bytes(r)?)
    }

    pub fn seal_lockbox(
        &self,
        project: &str,
        capability: &str,
        shard_paths: &[PathBuf],
        split_def: &str,
        remove_local: bool,
    ) -> Result<(LockboxManifest, ArtifactRef), String> {
        if shard_paths.is_empty() {
            return Err("a lockbox needs at least one shard".into());
        }
        let hash = watt_rl_sdk::schema::lockbox::lockbox_hash_shards(shard_paths, split_def)
            .map_err(|e| format!("hash lockbox shards: {e}"))?;
        let version_id = watt_rl_sdk::lockbox_version_id(project, capability, hash);
        let mut sorted: Vec<&PathBuf> = shard_paths.iter().collect();
        sorted.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        let shards = map_parallel(&sorted, "lockbox", |p| {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .ok_or_else(|| format!("shard path {} has no file name", p.display()))?;
            Ok(LockboxShard {
                name,
                artifact: self.put_file(p, ArtifactKind::LockboxShard)?,
            })
        })?;
        let manifest = LockboxManifest {
            schema: WIRE_SCHEMA_VERSION,
            version_id: version_id.clone(),
            project: project.into(),
            capability: capability.into(),
            split_def: split_def.into(),
            sealed_ms: now_ms(),
            shards,
        };
        manifest.validate().map_err(|e| e.to_string())?;
        let key = lockbox_manifest_key(&version_id);
        let (manifest, raw) = if let Some(existing) = self.get_object(&key)? {
            let sealed = decode_lockbox(&key, &existing)?;
            if sealed.shards != manifest.shards || sealed.split_def != manifest.split_def {
                return Err(format!(
                    "lockbox `{version_id}` is already sealed with different content"
                ));
            }
            (sealed, existing)
        } else {
            let body = manifest.to_json().into_bytes();
            self.r2.put_object(&self.agent, &key, &body)?;
            (manifest, body)
        };
        let r = ArtifactRef {
            bucket: None,
            key,
            sha256: sha256_hex(&raw),
            bytes: raw.len() as u64,
            kind: ArtifactKind::Lockbox,
        };
        if remove_local {
            for p in shard_paths {
                fs::remove_file(p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
        }
        Ok((manifest, r))
    }

    pub fn lockbox_manifest(&self, version_id: &str) -> Result<LockboxManifest, String> {
        let key = lockbox_manifest_key(version_id);
        let raw = self
            .get_object(&key)?
            .ok_or_else(|| format!("lockbox `{version_id}` is not sealed in R2"))?;
        let manifest = decode_lockbox(&key, &raw)?;
        manifest.validate().map_err(|e| e.to_string())?;
        if manifest.version_id != version_id {
            return Err(format!(
                "`{key}` holds lockbox `{}`, not `{version_id}`",
                manifest.version_id
            ));
        }
        Ok(manifest)
    }

    pub fn champion_cutoff_ms(&self, lockbox_version_id: &str) -> Result<Option<i64>, String> {
        Ok(self.lockbox_manifest(lockbox_version_id)?.lockbox_from_ms())
    }

    pub fn fetch_lockbox(
        &self,
        version_id: &str,
    ) -> Result<(LockboxManifest, Vec<(String, PathBuf)>), String> {
        let manifest = self.lockbox_manifest(version_id)?;
        let total: u64 = manifest.shards.iter().map(|s| s.artifact.bytes).sum();
        if total > self.cache.max_bytes() {
            return Err(format!(
                "lockbox `{version_id}` ({total} bytes) exceeds the download cache bound"
            ));
        }
        let shards = map_parallel(&manifest.shards, "lockbox-fetch", |sh| {
            Ok((sh.name.clone(), self.get_cached(&sh.artifact)?))
        })?;
        let named: Vec<_> = shards
            .iter()
            .map(|(n, p)| (n.as_str(), p.as_path()))
            .collect();
        let hash = watt_rl_sdk::schema::lockbox::lockbox_hash_named(&named, &manifest.split_def)
            .map_err(|e| format!("hash fetched shards: {e}"))?;
        let derived =
            watt_rl_sdk::lockbox_version_id(&manifest.project, &manifest.capability, hash);
        if derived != version_id {
            return Err(format!(
                "fetched lockbox hashes to `{derived}`, not `{version_id}`"
            ));
        }
        Ok((manifest, shards))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn presigned_put_forwards_signed_headers() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let want_checksum = "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=";
        let srv_base = base.clone();
        let handle = std::thread::spawn(move || {
            let mut saw_checksum = false;
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let header_end = loop {
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                let content_len: usize = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while buf.len() < header_end + content_len {
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                }
                let first = head.lines().next().unwrap_or("");
                if first.starts_with("POST /v1/datasets/presign ") {
                    let reply = serde_json::json!({
                        "objects": [{
                            "key": "sha256/abc",
                            "status": "upload",
                            "put_url": format!("{srv_base}/r2/blobs/sha256/abc"),
                            "headers": {
                                "x-amz-checksum-sha256": want_checksum
                            }
                        }]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        reply.len(),
                        reply
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                } else if first.starts_with("PUT /r2/blobs/sha256/abc ") {
                    saw_checksum = head.lines().any(|l| {
                        l.split_once(':').is_some_and(|(k, v)| {
                            k.eq_ignore_ascii_case("x-amz-checksum-sha256")
                                && v.trim() == want_checksum
                        })
                    });
                    let (code, body) = if saw_checksum {
                        ("200 OK", "")
                    } else {
                        ("403 Forbidden", "SignatureDoesNotMatch")
                    };
                    let resp = format!(
                        "HTTP/1.1 {code}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                } else {
                    panic!("unexpected request: {first}");
                }
            }
            saw_checksum
        });

        let cfg = WattConfig {
            base_url: base,
            api_key: "tok".into(),
            timeout: std::time::Duration::from_secs(10),
            service_name: None,
        };
        let agent = parallel_agent();
        presigned_put(
            &cfg,
            &agent,
            "blobs",
            "sha256/abc",
            "abc",
            b"payload",
            false,
        )
        .unwrap();
        assert!(
            handle.join().unwrap(),
            "PUT must carry x-amz-checksum-sha256"
        );
    }

    #[test]
    fn upload_presigned_waves_presigns_lazily_and_refreshes_expired_403() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::{Arc, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let srv_base = base.clone();

        // 70 objects -> 3 waves (32, 32, 6) + 1 expired-slot refresh = 4 presign calls,
        // 70 initial PUTs (one fails with 403 ExpiredRequest) + 1 retried PUT = 71 PUTs.
        let batch_sizes: Arc<Mutex<Vec<usize>>> = Arc::new(Mutex::new(Vec::new()));
        let sizes_srv = Arc::clone(&batch_sizes);
        let expired_key = "shard_0040.wt02.zst";
        let handle = std::thread::spawn(move || {
            let mut expired_once = false;
            let mut completed_puts = 0usize;
            while completed_puts < 70 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let header_end = loop {
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break i + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                let content_len: usize = head
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while buf.len() < header_end + content_len {
                    let n = stream.read(&mut tmp).unwrap();
                    assert!(n > 0);
                    buf.extend_from_slice(&tmp[..n]);
                }
                let first = head.lines().next().unwrap_or("");
                if first.starts_with("POST /v1/datasets/presign ") {
                    let body: serde_json::Value =
                        serde_json::from_slice(&buf[header_end..header_end + content_len]).unwrap();
                    let objs = body["objects"].as_array().unwrap();
                    sizes_srv.lock().unwrap().push(objs.len());
                    let is_refresh = objs.len() == 1
                        && objs[0]["key"].as_str() == Some(expired_key)
                        && expired_once;
                    let reply_objs: Vec<serde_json::Value> = objs
                        .iter()
                        .map(|o| {
                            let k = o["key"].as_str().unwrap();
                            let gen = if is_refresh { "v2" } else { "v1" };
                            serde_json::json!({
                                "key": k,
                                "status": "upload",
                                "put_url": format!("{srv_base}/r2/{gen}/{k}"),
                                "headers": {}
                            })
                        })
                        .collect();
                    let reply = serde_json::json!({ "objects": reply_objs }).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                        reply.len()
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                } else if first.starts_with("PUT /r2/v1/")
                    && first.contains(expired_key)
                    && !expired_once
                {
                    expired_once = true;
                    let body = "<Error><Code>ExpiredRequest</Code><Message>Request has expired</Message></Error>";
                    let resp = format!(
                        "HTTP/1.1 403 Forbidden\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                } else if first.starts_with("PUT /r2/") {
                    completed_puts += 1;
                    let resp = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    stream.write_all(resp.as_bytes()).unwrap();
                } else {
                    panic!("unexpected request: {first}");
                }
            }
            (expired_once, completed_puts)
        });

        let keys: Vec<String> = (0..70).map(|i| format!("shard_{i:04}.wt02.zst")).collect();
        let shas: Vec<String> = keys.iter().map(|k| sha256_hex(k.as_bytes())).collect();
        let items: Vec<PresignedUpload<'_>> = keys
            .iter()
            .zip(&shas)
            .map(|(k, sha)| PresignedUpload {
                rel_key: k.as_str(),
                display_key: format!("proj/{k}"),
                sha256: sha.as_str(),
                bytes: k.as_bytes(),
                overwrite: true,
            })
            .collect();
        let cfg = WattConfig {
            base_url: base,
            api_key: "tok".into(),
            timeout: std::time::Duration::from_secs(10),
            service_name: None,
        };
        let agent = parallel_agent();
        let uploaded = upload_presigned_waves(&cfg, &agent, "proj", "upload", &items).unwrap();
        assert_eq!(uploaded, 70);
        let (expired_once, completed_puts) = handle.join().unwrap();
        assert!(expired_once, "expected simulated 403 ExpiredRequest");
        assert_eq!(completed_puts, 70);
        assert_eq!(*batch_sizes.lock().unwrap(), vec![32, 32, 1, 6]);
    }
}
