//! Content-addressed Dataset Cache backed by **Cloudflare R2** (`$0.00` egress,
//! `$0.015/GB-mo` storage, zero load on prod k8s / `watt-mc` servers) with a
//! bounded local NVMe LRU cache on every sandbox node.
//!
//! Security & hygiene invariants:
//! - Refuses any shard whose name contains `"lockbox"` so sealed lockbox splits
//!   can never be uploaded to shared storage.
//! - Verifies SHA-256 on every downloaded shard before linking into the cache.
//! - Automatically evicts oldest-accessed shards when local cache exceeds `max_bytes`.

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

/// Cloudflare R2 (S3v4-compatible) bucket configuration.
#[derive(Debug, Clone)]
pub struct R2Config {
    /// e.g. `https://<account_id>.r2.cloudflarestorage.com`
    pub endpoint: String,
    pub bucket: String,
    pub access_key_id: String,
    pub secret_access_key: String,
}

impl R2Config {
    /// Load from `WATT_R2_ENDPOINT`, `WATT_R2_BUCKET`, `WATT_R2_ACCESS_KEY_ID`, `WATT_R2_SECRET_ACCESS_KEY`.
    pub fn from_env() -> Result<Self, String> {
        let get = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("missing env var {k}"))
        };
        Ok(Self {
            endpoint: get("WATT_R2_ENDPOINT")?.trim_end_matches('/').to_string(),
            bucket: get("WATT_R2_BUCKET")?,
            access_key_id: get("WATT_R2_ACCESS_KEY_ID")?,
            secret_access_key: get("WATT_R2_SECRET_ACCESS_KEY")?,
        })
    }

    /// Generate an S3v4 presigned URL (`GET` or `PUT`) valid for `expires_secs` (zero proxy load!).
    #[must_use]
    pub fn presign_url(&self, method: &str, object_key: &str, expires_secs: u64) -> String {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let (date_stamp, amz_date) = format_utc_stamp(now);
        let region = "auto";
        let service = "s3";
        let host = self
            .endpoint
            .trim_start_matches("https://")
            .trim_start_matches("http://");
        let canonical_uri = format!("/{}/{}", self.bucket, object_key.trim_start_matches('/'));
        let credential = format!(
            "{}/{}/{}/{}/aws4_request",
            self.access_key_id, date_stamp, region, service
        );
        let canonical_qs = format!(
            "X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential={}&X-Amz-Date={}&X-Amz-Expires={}&X-Amz-SignedHeaders=host",
            pct_encode(&credential),
            amz_date,
            expires_secs.clamp(60, 86_400)
        );
        let canonical_req = format!(
            "{method}\n{canonical_uri}\n{canonical_qs}\nhost:{host}\n\nhost\nUNSIGNED-PAYLOAD"
        );
        let req_hash = hex::encode(Sha256::digest(canonical_req.as_bytes()));
        let scope = format!("{date_stamp}/{region}/{service}/aws4_request");
        let string_to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{req_hash}");
        let sig = sign_v4(
            &self.secret_access_key,
            &date_stamp,
            region,
            service,
            &string_to_sign,
        );
        format!(
            "{}{}?{}&X-Amz-Signature={}",
            self.endpoint, canonical_uri, canonical_qs, sig
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetShard {
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
    pub r2_key: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetManifest {
    pub project: String,
    pub version: u32,
    pub updated_ms: i64,
    /// Must be explicitly `true` before uploading to shared R2 buckets so prod
    /// verticals (`shreddys`, `asg`, `worth`) cannot accidentally upload raw PII.
    #[serde(default)]
    pub pii_scrubbed: bool,
    /// Human-readable audit tag describing the scrubber applied (e.g. `"no-pii-v1"`).
    #[serde(default)]
    pub scrub_policy: String,
    /// Append-only content-addressed shards (e.g. daily `YYYYMMDD.wt02.zst` deltas
    /// so nightly `autoloop` only uploads yesterday's shard instead of full history).
    pub shards: Vec<DatasetShard>,
}

impl DatasetManifest {
    /// Append or replace a shard by name (e.g. daily `20261201.wt02.zst` delta),
    /// rejecting any sealed `*lockbox*` or unsafe path name.
    pub fn append_shard(&mut self, shard: DatasetShard, now_ms: i64) -> Result<(), String> {
        DatasetCache::validate_shard_name(&shard.name)?;
        if let Some(existing) = self.shards.iter_mut().find(|s| s.name == shard.name) {
            *existing = shard;
        } else {
            self.shards.push(shard);
        }
        self.updated_ms = now_ms;
        Ok(())
    }

    /// Enforce both PII-scrub attestation and sealed-lockbox exclusion before R2 upload.
    pub fn validate_for_upload(&self) -> Result<(), String> {
        if !self.pii_scrubbed {
            return Err(format!(
                "refusing upload for `{}`: pii_scrubbed must be explicitly true before uploading to shared R2",
                self.project
            ));
        }
        for shard in &self.shards {
            DatasetCache::validate_shard_name(&shard.name)?;
        }
        Ok(())
    }
}

/// Bounded local NVMe LRU cache for content-addressed dataset shards.
#[derive(Debug, Clone)]
pub struct DatasetCache {
    root: PathBuf,
    max_bytes: u64,
}

impl DatasetCache {
    #[must_use]
    pub fn new(root: impl Into<PathBuf>, max_bytes: u64) -> Self {
        Self {
            root: root.into(),
            max_bytes: max_bytes.max(64 * 1024 * 1024),
        }
    }

    /// Rejects sealed lockbox files so they can never be uploaded to shared buckets.
    pub fn validate_shard_name(name: &str) -> Result<(), String> {
        let lower = name.to_ascii_lowercase();
        if lower.contains("lockbox") || name.contains("..") || name.starts_with('/') {
            return Err(format!(
                "refusing shard `{name}`: sealed lockbox or unsafe path is not allowed in shared datasets"
            ));
        }
        Ok(())
    }

    /// Path of a content-addressed shard on disk (`<root>/blobs/<sha256>`).
    #[must_use]
    pub fn blob_path(&self, sha256: &str) -> PathBuf {
        self.root.join("blobs").join(sha256)
    }

    /// Insert verified bytes into the LRU cache, evicting oldest blobs if over `max_bytes`.
    pub fn put_verified(&self, expected_sha256: &str, bytes: &[u8]) -> Result<PathBuf, String> {
        let got = hex::encode(Sha256::digest(bytes));
        if !got.eq_ignore_ascii_case(expected_sha256) {
            return Err(format!(
                "sha256 mismatch: expected {expected_sha256}, got {got}"
            ));
        }
        let blobs = self.root.join("blobs");
        fs::create_dir_all(&blobs).map_err(|e| format!("mkdir blobs: {e}"))?;
        let dst = blobs.join(expected_sha256);
        let tmp = blobs.join(format!("{expected_sha256}.part"));
        fs::write(&tmp, bytes).map_err(|e| format!("write shard: {e}"))?;
        fs::rename(&tmp, &dst).map_err(|e| format!("rename shard: {e}"))?;
        self.evict_lru();
        Ok(dst)
    }

    /// Evict oldest-modified blobs until total cache size is `<= max_bytes`.
    pub fn evict_lru(&self) {
        let blobs = self.root.join("blobs");
        let Ok(rd) = fs::read_dir(&blobs) else {
            return;
        };
        let mut items: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
        let mut total = 0u64;
        for entry in rd.flatten() {
            let p = entry.path();
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() {
                    let sz = meta.len();
                    total = total.saturating_add(sz);
                    let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
                    items.push((p, sz, mtime));
                }
            }
        }
        if total <= self.max_bytes {
            return;
        }
        items.sort_by_key(|(_, _, t)| *t);
        for (p, sz, _) in items {
            if total <= self.max_bytes {
                break;
            }
            if fs::remove_file(&p).is_ok() {
                total = total.saturating_sub(sz);
            }
        }
    }

    /// Compute SHA-256 hex digest of a local file.
    pub fn sha256_file(path: &Path) -> Result<String, String> {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Ok(hex::encode(Sha256::digest(&bytes)))
    }
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac = HmacSha256::new_from_slice(key).expect("hmac accepts any key size");
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

fn sign_v4(secret: &str, date: &str, region: &str, service: &str, sts: &str) -> String {
    let k_date = hmac_sha256(format!("AWS4{secret}").as_bytes(), date.as_bytes());
    let k_region = hmac_sha256(&k_date, region.as_bytes());
    let k_service = hmac_sha256(&k_region, service.as_bytes());
    let k_signing = hmac_sha256(&k_service, b"aws4_request");
    hex::encode(hmac_sha256(&k_signing, sts.as_bytes()))
}

fn pct_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn format_utc_stamp(secs: u64) -> (String, String) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    // Civil date from days since 1970-01-01 (Howard Hinnant algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    let date = format!("{y:04}{m:02}{d:02}");
    let full = format!("{date}T{hh:02}{mm:02}{ss:02}Z");
    (date, full)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lockbox_upload_is_rejected_and_r2_presign_is_well_formed() {
        assert!(DatasetCache::validate_shard_name("lockbox.tape").is_err());
        assert!(DatasetCache::validate_shard_name("../etc/passwd").is_err());
        assert!(DatasetCache::validate_shard_name("20261201.wt02.zst").is_ok());

        let r2 = R2Config {
            endpoint: "https://acct123.r2.cloudflarestorage.com".into(),
            bucket: "watt-datasets".into(),
            access_key_id: "AKIA_TEST".into(),
            secret_access_key: "SECRET_TEST".into(),
        };
        let url = r2.presign_url("GET", "quant/20261201.wt02.zst", 3600);
        assert!(url.starts_with(
            "https://acct123.r2.cloudflarestorage.com/watt-datasets/quant/20261201.wt02.zst?"
        ));
        assert!(url.contains("X-Amz-Algorithm=AWS4-HMAC-SHA256"));
        assert!(url.contains("X-Amz-Signature="));

        // Manifest PII-scrub + lockbox + append-only daily delta shard enforcement
        let mut manifest = DatasetManifest {
            project: "shreddys".into(),
            version: 1,
            updated_ms: 0,
            pii_scrubbed: false,
            scrub_policy: String::new(),
            shards: Vec::new(),
        };
        assert!(manifest.validate_for_upload().is_err());
        manifest.pii_scrubbed = true;
        manifest.scrub_policy = "no-pii-v1".into();
        assert!(manifest
            .append_shard(
                DatasetShard {
                    name: "lockbox.wt02.zst".into(),
                    sha256: "abc".into(),
                    bytes: 100,
                    r2_key: "shreddys/lockbox.wt02.zst".into(),
                },
                1000
            )
            .is_err());
        manifest
            .append_shard(
                DatasetShard {
                    name: "20261201.wt02.zst".into(),
                    sha256: "deadbeef".into(),
                    bytes: 4096,
                    r2_key: "shreddys/20261201.wt02.zst".into(),
                },
                1000,
            )
            .expect("daily delta shard accepted");
        assert!(manifest.validate_for_upload().is_ok());
        assert_eq!(manifest.shards.len(), 1);
    }
}
