//! R2 storage transport ([`WattTransport`]) and content-addressed artifact / lockbox store
//! ([`ContentStore`]).

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use watt_rl_sdk::wire::{
    blob_key, lockbox_manifest_key, ArtifactKind, ArtifactRef, LockboxManifest, LockboxShard,
    WIRE_SCHEMA_VERSION,
};

use crate::auth::{format_ureq_error, now_ms, sha256_hex, watt_home, WattConfig};
use crate::dataset::{with_retry, DatasetCache, R2Config};

pub const DEFAULT_CACHE_BYTES: u64 = 20 << 30;
pub const MAX_OBJECT_BYTES: u64 = 8 << 30;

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

    pub fn put_object(&self, key: &str, bytes: &[u8]) -> Result<(), String> {
        if key.starts_with("blobs/")
            && self
                .r2
                .head_object_matches(&self.agent, key, bytes.len() as u64)
        {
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
        let shards = sorted
            .into_iter()
            .map(|p| {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .ok_or_else(|| format!("shard path {} has no file name", p.display()))?;
                Ok(LockboxShard {
                    name,
                    artifact: self.put_file(p, ArtifactKind::LockboxShard)?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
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
        let lb_ref = |key: String, bytes: &[u8]| ArtifactRef {
            bucket: None,
            key,
            sha256: sha256_hex(bytes),
            bytes: bytes.len() as u64,
            kind: ArtifactKind::Lockbox,
        };
        let sealed = if let Some(existing) = self.get_object(&key)? {
            let sealed = decode_lockbox(&key, &existing)?;
            if sealed.shards != manifest.shards || sealed.split_def != manifest.split_def {
                return Err(format!(
                    "lockbox `{version_id}` is already sealed with different content"
                ));
            }
            (sealed, lb_ref(key, &existing))
        } else {
            let body = manifest.to_json();
            self.r2.put_object(&self.agent, &key, body.as_bytes())?;
            (manifest, lb_ref(key, body.as_bytes()))
        };
        if remove_local {
            for p in shard_paths {
                fs::remove_file(p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
        }
        Ok(sealed)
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
        let shards: Vec<_> = manifest
            .shards
            .iter()
            .map(|sh| Ok((sh.name.clone(), self.get_cached(&sh.artifact)?)))
            .collect::<Result<_, String>>()?;
        let named: Vec<(&str, &Path)> = shards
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
