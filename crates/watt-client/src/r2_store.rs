//! R2 is the source of truth: content-addressed artifacts and sealed lockboxes.
//!
//! - [`ContentStore::put_file`] / [`ContentStore::put_bytes`] upload once to
//!   `blobs/sha256/<sha256>` and return the [`ArtifactRef`] events carry (never a local path).
//! - [`ContentStore::seal_lockbox`] seals a lockbox's shards once under its version id
//!   (`lockboxes/<project>/<capability>@<hash8>/manifest.json`); [`ContentStore::fetch_lockbox`]
//!   pulls it back by version id and re-derives the version from the bytes, so any eval is
//!   reproducible from R2.
//!
//! Storage rule (Harrison): large things live only in R2. Locally there is only a bounded
//! download cache keyed by sha256 ([`DatasetCache`], evicted freely, always re-fetchable),
//! and sealing can remove the local shard copies once R2 holds them.

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use watt_rl_sdk::wire::{
    blob_key, lockbox_manifest_key, ArtifactKind, ArtifactRef, LockboxManifest, LockboxShard,
    WIRE_SCHEMA_VERSION,
};

use crate::auth::{now_ms, sha256_hex};
use crate::dataset::{DatasetCache, R2Config};

/// Default download cache bound (20 GiB).
pub const DEFAULT_CACHE_BYTES: u64 = 20 << 30;

/// Largest object [`ContentStore`] will read into memory on download (8 GiB).
pub const MAX_OBJECT_BYTES: u64 = 8 << 30;

/// Content-addressed artifact and lockbox store on R2.
#[derive(Debug, Clone)]
pub struct ContentStore {
    r2: R2Config,
    agent: ureq::Agent,
    cache: DatasetCache,
}

fn default_cache() -> DatasetCache {
    let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
    DatasetCache::new(home.join(".area21").join("cache"), DEFAULT_CACHE_BYTES)
}

impl ContentStore {
    #[must_use]
    pub fn new(r2: R2Config) -> Self {
        Self {
            r2,
            agent: ureq::AgentBuilder::new()
                .timeout_connect(std::time::Duration::from_secs(15))
                .timeout_read(std::time::Duration::from_secs(600))
                .build(),
            cache: default_cache(),
        }
    }

    #[must_use]
    pub fn with_agent(r2: R2Config, agent: ureq::Agent) -> Self {
        Self {
            r2,
            agent,
            cache: default_cache(),
        }
    }

    /// Use `cache` (sha256-keyed, LRU-bounded) for downloads instead of `~/.area21/cache`.
    #[must_use]
    pub fn with_cache(mut self, cache: DatasetCache) -> Self {
        self.cache = cache;
        self
    }

    /// Upload `bytes` to `blobs/sha256/<sha256>` unless an object of that size is already
    /// there (content addressing makes the upload idempotent).
    ///
    /// # Errors
    /// Upload failures.
    pub fn put_bytes(&self, bytes: &[u8], kind: ArtifactKind) -> Result<ArtifactRef, String> {
        let sha256 = sha256_hex(bytes);
        let key = blob_key(&sha256);
        let len = bytes.len() as u64;
        if !self.r2.head_object_matches(&self.agent, &key, len) {
            self.r2.put_object(&self.agent, &key, bytes)?;
        }
        Ok(ArtifactRef {
            bucket: None,
            key,
            sha256,
            bytes: len,
            kind,
        })
    }

    /// Upload a local file content-addressed (see [`Self::put_bytes`]).
    ///
    /// # Errors
    /// Read or upload failures.
    pub fn put_file(&self, path: &Path, kind: ArtifactKind) -> Result<ArtifactRef, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        self.put_bytes(&bytes, kind)
    }

    /// The object at `key` (an absolute bucket key), `None` when there is none. No verification:
    /// for small named objects (manifests); artifacts go through [`Self::get_bytes`].
    ///
    /// # Errors
    /// Transport errors or an object larger than [`MAX_OBJECT_BYTES`].
    pub fn get_object(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        self.get_raw(key)
    }

    /// Write `bytes` at `key` (an absolute bucket key), replacing any object there; a
    /// [`blob_key`] already holding an object of that size is left alone.
    ///
    /// # Errors
    /// Upload failures.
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

    fn get_raw(&self, key: &str) -> Result<Option<Vec<u8>>, String> {
        let url = self.r2.presign_url("GET", key, 900);
        match self.agent.get(&url).call() {
            Ok(resp) => {
                let mut out = Vec::new();
                resp.into_reader()
                    .take(MAX_OBJECT_BYTES + 1)
                    .read_to_end(&mut out)
                    .map_err(|e| format!("R2 GET {key}: read: {e}"))?;
                if out.len() as u64 > MAX_OBJECT_BYTES {
                    return Err(format!(
                        "R2 GET {key}: larger than {MAX_OBJECT_BYTES} bytes"
                    ));
                }
                Ok(Some(out))
            }
            Err(ureq::Error::Status(404, _)) => Ok(None),
            Err(ureq::Error::Status(code, resp)) => Err(format!(
                "R2 GET {key}: HTTP {code}: {}",
                resp.into_string().unwrap_or_default()
            )),
            Err(e) => Err(format!("R2 GET {key}: {e}")),
        }
    }

    /// Download an artifact and verify its size and SHA-256.
    ///
    /// # Errors
    /// Missing object, transport errors, or a size/hash mismatch.
    pub fn get_bytes(&self, r: &ArtifactRef) -> Result<Vec<u8>, String> {
        let bytes = self
            .get_raw(&r.key)?
            .ok_or_else(|| format!("R2 object `{}` not found", r.key))?;
        if bytes.len() as u64 != r.bytes || sha256_hex(&bytes) != r.sha256 {
            return Err(format!(
                "R2 object `{}` does not match its ref (size or sha256)",
                r.key
            ));
        }
        Ok(bytes)
    }

    /// Path of a verified artifact in the download cache, fetching it from R2 on a miss. The
    /// cache is bounded and keyed by sha256; a path may be evicted later and is always
    /// re-fetchable.
    ///
    /// # Errors
    /// See [`Self::get_bytes`]; cache write failures.
    pub fn get_cached(&self, r: &ArtifactRef) -> Result<PathBuf, String> {
        let path = self.cache.blob_path(&r.sha256);
        if fs::metadata(&path).is_ok_and(|m| m.len() == r.bytes) {
            return Ok(path);
        }
        let bytes = self.get_bytes(r)?;
        self.cache.put_verified(&r.sha256, &bytes)
    }

    /// Seal a lockbox once: upload each shard content-addressed and write the manifest at
    /// `lockboxes/<version_id>/manifest.json`. The version id is the SDK's content hash of the
    /// shard files and `split_def`. Sealing the same content again is a no-op; a different
    /// manifest already at that key is an error (a sealed lockbox never changes).
    ///
    /// Returns the manifest and its [`ArtifactRef`] (kind `lockbox`) for `EvalReport.lockbox`.
    /// With `remove_local`, the local shard files are deleted once every shard is confirmed in
    /// R2 at its size (R2 is the only full copy).
    ///
    /// # Errors
    /// No shards, I/O or upload failures, or a conflicting sealed manifest.
    pub fn seal_lockbox(
        &self,
        project: &str,
        capability: &str,
        shard_paths: &[PathBuf],
        split_def: &str,
        remove_local: bool,
    ) -> Result<(LockboxManifest, ArtifactRef), String> {
        let sealed = self.seal_lockbox_inner(project, capability, shard_paths, split_def)?;
        if remove_local {
            for sh in &sealed.0.shards {
                if !self
                    .r2
                    .head_object_matches(&self.agent, &sh.artifact.key, sh.artifact.bytes)
                {
                    return Err(format!(
                        "sealed shard `{}` not confirmed in R2; keeping local copies",
                        sh.name
                    ));
                }
            }
            for p in shard_paths {
                fs::remove_file(p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            }
        }
        Ok(sealed)
    }

    fn seal_lockbox_inner(
        &self,
        project: &str,
        capability: &str,
        shard_paths: &[PathBuf],
        split_def: &str,
    ) -> Result<(LockboxManifest, ArtifactRef), String> {
        if shard_paths.is_empty() {
            return Err("a lockbox needs at least one shard".to_string());
        }
        let hash = watt_rl_sdk::schema::lockbox::lockbox_hash_shards(shard_paths, split_def)
            .map_err(|e| format!("hash lockbox shards: {e}"))?;
        let version_id = watt_rl_sdk::lockbox_version_id(project, capability, hash);
        let mut sorted: Vec<&PathBuf> = shard_paths.iter().collect();
        sorted.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        let mut shards = Vec::with_capacity(sorted.len());
        for p in sorted {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .ok_or_else(|| format!("shard path {} has no file name", p.display()))?;
            shards.push(LockboxShard {
                name,
                artifact: self.put_file(p, ArtifactKind::LockboxShard)?,
            });
        }
        let manifest = LockboxManifest {
            schema: WIRE_SCHEMA_VERSION,
            version_id: version_id.clone(),
            project: project.to_string(),
            capability: capability.to_string(),
            split_def: split_def.to_string(),
            sealed_ms: now_ms(),
            shards,
        };
        manifest.validate().map_err(|e| e.to_string())?;
        let key = lockbox_manifest_key(&version_id);
        if let Some(existing) = self.get_raw(&key)? {
            let text = String::from_utf8(existing.clone())
                .map_err(|_| format!("sealed manifest `{key}` is not UTF-8"))?;
            let sealed = LockboxManifest::from_json(&text).map_err(|e| e.to_string())?;
            if sealed.shards != manifest.shards || sealed.split_def != manifest.split_def {
                return Err(format!(
                    "lockbox `{version_id}` is already sealed with different content"
                ));
            }
            return Ok((
                sealed,
                ArtifactRef {
                    bucket: None,
                    key,
                    sha256: sha256_hex(&existing),
                    bytes: existing.len() as u64,
                    kind: ArtifactKind::Lockbox,
                },
            ));
        }
        let body = manifest.to_json();
        self.r2.put_object(&self.agent, &key, body.as_bytes())?;
        Ok((
            manifest,
            ArtifactRef {
                bucket: None,
                key,
                sha256: sha256_hex(body.as_bytes()),
                bytes: body.len() as u64,
                kind: ArtifactKind::Lockbox,
            },
        ))
    }

    /// A sealed lockbox's manifest by version id (no shards fetched), validated and checked to
    /// hold that version.
    ///
    /// # Errors
    /// Missing or malformed manifest, or one holding another version.
    pub fn lockbox_manifest(&self, version_id: &str) -> Result<LockboxManifest, String> {
        let key = lockbox_manifest_key(version_id);
        let raw = self
            .get_raw(&key)?
            .ok_or_else(|| format!("lockbox `{version_id}` is not sealed in R2"))?;
        let text = String::from_utf8(raw).map_err(|_| format!("`{key}` is not UTF-8"))?;
        let manifest = LockboxManifest::from_json(&text).map_err(|e| e.to_string())?;
        manifest.validate().map_err(|e| e.to_string())?;
        if manifest.version_id != version_id {
            return Err(format!(
                "`{key}` holds lockbox `{}`, not `{version_id}`",
                manifest.version_id
            ));
        }
        Ok(manifest)
    }

    /// A champion's training cutoff (`JobEval::champion_cutoff_ms`): the lockbox cutoff of the
    /// lockbox its promoted ledger row was scored on (`LedgerRow::lockbox`), so it trained on
    /// exactly the records before it. `None` when that manifest records no cutoff; fall back
    /// to the row's `ts_ms` (an upper bound).
    ///
    /// # Errors
    /// See [`Self::lockbox_manifest`].
    pub fn champion_cutoff_ms(&self, lockbox_version_id: &str) -> Result<Option<i64>, String> {
        Ok(self.lockbox_manifest(lockbox_version_id)?.lockbox_from_ms())
    }

    /// Pull a sealed lockbox by version id into the download cache: every shard is verified
    /// against its SHA-256 and the version id is re-derived from the cached bytes, so the eval
    /// runs on exactly the sealed bytes. Returns `(shard name, cache path)` pairs in manifest
    /// order; no other local copy is made.
    ///
    /// # Errors
    /// Missing manifest, a lockbox larger than the cache bound, verification failures, or a
    /// version id that does not match the bytes.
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
        let mut shards = Vec::with_capacity(manifest.shards.len());
        for sh in &manifest.shards {
            shards.push((sh.name.clone(), self.get_cached(&sh.artifact)?));
        }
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
