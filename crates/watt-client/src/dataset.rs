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
use std::fmt::Write as _;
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
    /// Load from `WATT_R2_ENDPOINT`, `WATT_R2_BUCKET`, `WATT_R2_ACCESS_KEY_ID`,
    /// `WATT_R2_SECRET_ACCESS_KEY`, automatically falling back to `~/.config/watt/r2.env`
    /// if any env var is unset.
    pub fn from_env() -> Result<Self, String> {
        let env_var = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        let file_map = default_r2_env_path()
            .map(|p| load_r2_env_file(&p))
            .unwrap_or_default();
        let get = |k: &str| {
            env_var(k)
                .or_else(|| {
                    file_map
                        .iter()
                        .find(|(fk, _)| fk == k)
                        .map(|(_, fv)| fv.clone())
                })
                .ok_or_else(|| format!("missing R2 config `{k}` (not in env or r2.env)"))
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
        self.presign_at(
            method,
            object_key,
            expires_secs,
            None,
            unix_now(),
            &mut |_| {},
        )
    }

    /// A presigned `PUT` of `object_key` that signs `x-amz-checksum-sha256` (base64 of the
    /// SHA-256 `sha256_hex`), so R2 verifies the content at write time. The uploader must send
    /// that header, `x-amz-checksum-sha256: <base64>`, with exactly that value.
    ///
    /// # Errors
    /// `sha256_hex` is not 64 hex characters.
    pub fn presign_put_checksum(
        &self,
        object_key: &str,
        sha256_hex: &str,
        expires_secs: u64,
    ) -> Result<String, String> {
        let b64 = sha256_checksum_b64(sha256_hex)?;
        let checksum = std::str::from_utf8(&b64).unwrap_or("");
        Ok(self.presign_at(
            "PUT",
            object_key,
            expires_secs,
            Some(checksum),
            unix_now(),
            &mut |_| {},
        ))
    }

    /// The one SigV4 query presigner: `checksum` (base64 SHA-256) adds `x-amz-checksum-sha256`
    /// as a signed header; `canonical` sees every byte of the canonical request.
    fn presign_at(
        &self,
        method: &str,
        object_key: &str,
        expires_secs: u64,
        checksum: Option<&str>,
        now: u64,
        canonical: &mut dyn FnMut(&[u8]),
    ) -> String {
        let (date_buf, full_buf) = format_utc_stamp_stack(now);
        let date_stamp = std::str::from_utf8(&date_buf).unwrap_or("19700101");
        let amz_date = std::str::from_utf8(&full_buf).unwrap_or("19700101T000000Z");
        let region = "auto";
        let service = "s3";
        let host = self
            .endpoint
            .trim_start_matches("https://")
            .trim_start_matches("http://");
        // S3v4 canonical URI: every key byte except unreserved characters and `/` is
        // percent-encoded, in the signed path AND the request URL (e.g. `@` in lockbox ids).
        let mut clean_key = String::with_capacity(object_key.len() + 8);
        for (i, seg) in object_key.trim_start_matches('/').split('/').enumerate() {
            if i > 0 {
                clean_key.push('/');
            }
            push_pct_encoded(&mut clean_key, seg);
        }
        let expires = expires_secs.clamp(60, 86_400);
        let signed_headers = if checksum.is_some() {
            "host;x-amz-checksum-sha256"
        } else {
            "host"
        };

        // Build canonical_qs once into a single pre-sized buffer.
        let mut canonical_qs = String::with_capacity(192 + self.access_key_id.len());
        canonical_qs.push_str("X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=");
        push_pct_encoded(&mut canonical_qs, &self.access_key_id);
        canonical_qs.push_str("%2F");
        canonical_qs.push_str(date_stamp);
        canonical_qs.push_str("%2Fauto%2Fs3%2Faws4_request&X-Amz-Date=");
        canonical_qs.push_str(amz_date);
        canonical_qs.push_str("&X-Amz-Expires=");
        let _ = write!(&mut canonical_qs, "{expires}");
        canonical_qs.push_str("&X-Amz-SignedHeaders=");
        push_pct_encoded(&mut canonical_qs, signed_headers);

        // Hash canonical request directly without allocating an intermediate String.
        let mut hasher = Sha256::new();
        let mut feed = |b: &[u8]| {
            hasher.update(b);
            canonical(b);
        };
        feed(method.as_bytes());
        feed(b"\n/");
        feed(self.bucket.as_bytes());
        feed(b"/");
        feed(clean_key.as_bytes());
        feed(b"\n");
        feed(canonical_qs.as_bytes());
        feed(b"\nhost:");
        feed(host.as_bytes());
        if let Some(c) = checksum {
            feed(b"\nx-amz-checksum-sha256:");
            feed(c.as_bytes());
        }
        feed(b"\n\n");
        feed(signed_headers.as_bytes());
        feed(b"\nUNSIGNED-PAYLOAD");
        let mut req_hex = [0u8; 64];
        let _ = hex::encode_to_slice(hasher.finalize(), &mut req_hex);

        // Build string-to-sign on the stack (fixed max size: 22 + 16 + 1 + 29 + 1 + 64 = 133 bytes).
        let mut sts = [0u8; 160];
        let mut slen = 0usize;
        let mut push_sts = |b: &[u8]| {
            sts[slen..slen + b.len()].copy_from_slice(b);
            slen += b.len();
        };
        push_sts(b"AWS4-HMAC-SHA256\n");
        push_sts(amz_date.as_bytes());
        push_sts(b"\n");
        push_sts(date_stamp.as_bytes());
        push_sts(b"/auto/s3/aws4_request\n");
        push_sts(&req_hex);

        let sig_bytes = sign_v4_stack(
            &self.secret_access_key,
            date_stamp.as_bytes(),
            region.as_bytes(),
            service.as_bytes(),
            &sts[..slen],
        );
        let mut sig_hex = [0u8; 64];
        let _ = hex::encode_to_slice(sig_bytes, &mut sig_hex);
        let sig = std::str::from_utf8(&sig_hex).unwrap_or("");
        let (endpoint, bucket) = (&self.endpoint, &self.bucket);
        format!("{endpoint}/{bucket}/{clean_key}?{canonical_qs}&X-Amz-Signature={sig}")
    }

    /// Upload `bytes` to `object_key` using an S3v4 presigned `PUT` URL with transient retry
    /// (`429`/`5xx` and transport errors) and full HTTP error body reporting.
    pub fn put_object(
        &self,
        agent: &ureq::Agent,
        object_key: &str,
        bytes: &[u8],
    ) -> Result<(), String> {
        let url = self.presign_url("PUT", object_key, 900);
        put_bytes_with_retry(
            agent,
            &url,
            &format!("R2 PUT {object_key}"),
            "application/octet-stream",
            &[],
            bytes,
        )
    }

    /// Check whether `object_key` already exists in R2 with the exact `expected_bytes` size
    /// via an S3v4 presigned `HEAD` URL.
    pub fn head_object_matches(
        &self,
        agent: &ureq::Agent,
        object_key: &str,
        expected_bytes: u64,
    ) -> bool {
        let url = self.presign_url("HEAD", object_key, 300);
        match agent.head(&url).call() {
            Ok(resp) => resp
                .header("Content-Length")
                .and_then(|s| s.trim().parse::<u64>().ok())
                .is_some_and(|len| len == expected_bytes),
            Err(_) => false,
        }
    }
}

pub(crate) fn is_transient_status(code: u16) -> bool {
    code == 429 || (500..600).contains(&code)
}

/// Run one request (`send`) until it succeeds, sleeping `backoff_ms[i]` before retry `i + 1`
/// on `429`/`5xx` and transport errors. `send`'s outer `Err` (e.g. a body file failed to open
/// or a response failed to read) is returned at once.
pub(crate) fn with_retry<T>(
    ctx: &str,
    backoff_ms: &[u64],
    mut send: impl FnMut() -> Result<Result<T, ureq::Error>, String>,
) -> Result<T, String> {
    let mut attempt = 0usize;
    loop {
        let err = match send()? {
            Ok(v) => return Ok(v),
            Err(err) => err,
        };
        let retryable = match &err {
            ureq::Error::Status(code, _) => is_transient_status(*code),
            ureq::Error::Transport(_) => true,
        };
        if !retryable || attempt == backoff_ms.len() {
            return Err(crate::auth::format_ureq_error(ctx, err));
        }
        std::thread::sleep(std::time::Duration::from_millis(backoff_ms[attempt]));
        attempt += 1;
    }
}

/// Backoff of an R2 `PUT`: 4 attempts.
const PUT_BACKOFF_MS: [u64; 3] = [200, 600, 1500];

/// `PUT bytes` to a presigned `url` with transient retry; `headers` (e.g. ones the URL was
/// signed with) are set after `Content-Type`, so they may override it.
pub(crate) fn put_bytes_with_retry(
    agent: &ureq::Agent,
    url: &str,
    ctx: &str,
    content_type: &str,
    headers: &[(&str, &str)],
    bytes: &[u8],
) -> Result<(), String> {
    with_retry(ctx, &PUT_BACKOFF_MS, || {
        let req = agent.put(url).set("Content-Type", content_type);
        let req = headers.iter().fold(req, |r, (k, v)| r.set(k, v));
        Ok(req.send_bytes(bytes).map(drop))
    })
}

/// Lowercase hex SHA-256 of a serialized manifest and its dataset hash prefix (the first 8
/// digest bytes, little-endian).
pub(crate) fn manifest_digest(bytes: &[u8]) -> (String, u64) {
    let raw: [u8; 32] = Sha256::digest(bytes).into();
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&raw[..8]);
    (hex::encode(raw), u64::from_le_bytes(prefix))
}

fn default_r2_env_path() -> Option<PathBuf> {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()?;
    Some(
        PathBuf::from(home)
            .join(".config")
            .join("watt")
            .join("r2.env"),
    )
}

fn load_r2_env_file(path: &Path) -> Vec<(String, String)> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let body = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim();
        let Some((k, v)) = body.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let mut val = v.trim();
        if val.len() >= 2
            && ((val.starts_with('"') && val.ends_with('"'))
                || (val.starts_with('\'') && val.ends_with('\'')))
        {
            val = &val[1..val.len() - 1];
        }
        if !key.is_empty() && !val.is_empty() {
            out.push((key.to_string(), val.to_string()));
        }
    }
    out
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
    /// projects cannot accidentally upload raw PII.
    #[serde(default)]
    pub pii_scrubbed: bool,
    /// Human-readable audit tag describing the scrubber applied (e.g. `"no-pii-v1"`).
    #[serde(default)]
    pub scrub_policy: String,
    /// Content-addressed daily `.wt02` shards.
    pub shards: Vec<DatasetShard>,
}

impl DatasetManifest {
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
        if name.is_empty()
            || lower.contains("lockbox")
            || name.contains("..")
            || name.starts_with('/')
            || name.contains('\\')
        {
            return Err(format!(
                "refusing shard `{name}`: sealed lockbox or unsafe path is not allowed in shared datasets"
            ));
        }
        Ok(())
    }

    /// The size bound (bytes).
    #[must_use]
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Path of a content-addressed shard on disk (`<root>/blobs/<sha256>`).
    #[must_use]
    pub fn blob_path(&self, sha256: &str) -> PathBuf {
        self.root.join("blobs").join(sha256)
    }

    /// Insert verified bytes into the LRU cache, evicting oldest blobs if over `max_bytes`.
    pub fn put_verified(&self, expected_sha256: &str, bytes: &[u8]) -> Result<PathBuf, String> {
        let got = crate::auth::sha256_hex(bytes);
        if !got.eq_ignore_ascii_case(expected_sha256) {
            return Err(format!(
                "sha256 mismatch: expected {expected_sha256}, got {got}"
            ));
        }
        let dst = self.blob_path(expected_sha256);
        if let Err(e) = crate::auth::atomic_write_bytes(&dst, bytes) {
            // Content-addressed: if another writer beat us to the exact same sha256 blob, succeed.
            if !dst.exists() {
                return Err(format!("write shard: {e}"));
            }
        }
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
            // Never evict in-flight temp/part downloads from concurrent workers.
            if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                if fname.starts_with('.') || fname.ends_with(".tmp") || fname.ends_with(".part") {
                    continue;
                }
            }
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
}

#[inline]
fn hmac_sha256_stack(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(key).expect("hmac accepts any key size");
    mac.update(data);
    mac.finalize().into_bytes().into()
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// `x-amz-checksum-sha256`'s value: the standard base64 (padded) of a 32-byte SHA-256 given
/// as 64 hex characters.
fn sha256_checksum_b64(sha256_hex: &str) -> Result<[u8; 44], String> {
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut raw = [0u8; 33];
    hex::decode_to_slice(sha256_hex, &mut raw[..32])
        .map_err(|_| format!("`{sha256_hex}` is not a sha256 (64 hex characters)"))?;
    let mut out = [b'='; 44];
    for (i, c) in raw.as_chunks::<3>().0.iter().enumerate() {
        let n = u32::from(c[0]) << 16 | u32::from(c[1]) << 8 | u32::from(c[2]);
        for j in 0..4 {
            out[i * 4 + j] = B64[(n >> (18 - 6 * j) & 63) as usize];
        }
    }
    out[43] = b'=';
    Ok(out)
}

fn sign_v4_stack(secret: &str, date: &[u8], region: &[u8], service: &[u8], sts: &[u8]) -> [u8; 32] {
    let sb = secret.as_bytes();
    let k_date = if sb.len() <= 252 {
        let mut key_buf = [0u8; 256];
        key_buf[0..4].copy_from_slice(b"AWS4");
        key_buf[4..4 + sb.len()].copy_from_slice(sb);
        hmac_sha256_stack(&key_buf[..4 + sb.len()], date)
    } else {
        let mut key_vec = Vec::with_capacity(4 + sb.len());
        key_vec.extend_from_slice(b"AWS4");
        key_vec.extend_from_slice(sb);
        hmac_sha256_stack(&key_vec, date)
    };
    let k_region = hmac_sha256_stack(&k_date, region);
    let k_service = hmac_sha256_stack(&k_region, service);
    let k_signing = hmac_sha256_stack(&k_service, b"aws4_request");
    hmac_sha256_stack(&k_signing, sts)
}

pub(crate) fn push_pct_encoded(out: &mut String, s: &str) {
    const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX_UPPER[(b >> 4) as usize] as char);
            out.push(HEX_UPPER[(b & 0x0f) as usize] as char);
        }
    }
}

#[inline]
fn format_utc_stamp_stack(secs: u64) -> ([u8; 8], [u8; 16]) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = (rem / 3600) as u8;
    let mm = ((rem % 3600) / 60) as u8;
    let ss = (rem % 60) as u8;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u8;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u8;
    let y = (if m <= 2 { y + 1 } else { y }) as u32;
    let mut full = *b"00000000T000000Z";
    for (range, v) in [
        (0..4, u64::from(y)),
        (4..6, u64::from(m)),
        (6..8, u64::from(d)),
        (9..11, u64::from(hh)),
        (11..13, u64::from(mm)),
        (13..15, u64::from(ss)),
    ] {
        let mut v = v;
        for b in full[range].iter_mut().rev() {
            *b = b'0' + (v % 10) as u8;
            v /= 10;
        }
    }
    let mut date = [0u8; 8];
    date.copy_from_slice(&full[..8]);
    (date, full)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `presign_put_checksum` and `presign_url` share one signer: the checksum header is in
    /// `X-Amz-SignedHeaders` and in the canonical request, and the signature is SigV4 over it.
    #[test]
    fn presign_put_checksum_signs_the_checksum_header() {
        let r2 = R2Config {
            endpoint: "https://acct123.r2.cloudflarestorage.com".into(),
            bucket: "watt-datasets".into(),
            access_key_id: "AKIA_TEST".into(),
            secret_access_key: "SECRET_TEST".into(),
        };
        // sha256("") and its base64 (`openssl dgst -sha256 -binary | base64`).
        let sha = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let b64 = "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU=";
        assert_eq!(&sha256_checksum_b64(sha).unwrap()[..], b64.as_bytes());
        assert!(sha256_checksum_b64("abc").is_err());
        assert!(r2.presign_put_checksum("k", "zz", 600).is_err());

        let key = "blobs/sha256/".to_string() + sha;
        let url = r2.presign_put_checksum(&key, sha, 600).unwrap();
        assert!(url.starts_with(&format!(
            "https://acct123.r2.cloudflarestorage.com/watt-datasets/{key}?"
        )));
        assert!(url.contains("&X-Amz-SignedHeaders=host%3Bx-amz-checksum-sha256&"));

        // Fixed clock: the exact canonical request and its signature.
        let now = 1_764_892_800; // 2025-12-05T00:00:00Z
        let mut canon = Vec::new();
        let url = r2.presign_at("PUT", &key, 600, Some(b64), now, &mut |b| {
            canon.extend_from_slice(b);
        });
        let qs = "X-Amz-Algorithm=AWS4-HMAC-SHA256\
                  &X-Amz-Credential=AKIA_TEST%2F20251205%2Fauto%2Fs3%2Faws4_request\
                  &X-Amz-Date=20251205T000000Z&X-Amz-Expires=600\
                  &X-Amz-SignedHeaders=host%3Bx-amz-checksum-sha256";
        let want = format!(
            "PUT\n/watt-datasets/{key}\n{qs}\nhost:acct123.r2.cloudflarestorage.com\n\
             x-amz-checksum-sha256:{b64}\n\nhost;x-amz-checksum-sha256\nUNSIGNED-PAYLOAD"
        );
        assert_eq!(String::from_utf8(canon).unwrap(), want);
        let sts = format!(
            "AWS4-HMAC-SHA256\n20251205T000000Z\n20251205/auto/s3/aws4_request\n{}",
            hex::encode(Sha256::digest(want.as_bytes()))
        );
        let sig = hex::encode(sign_v4_stack(
            "SECRET_TEST",
            b"20251205",
            b"auto",
            b"s3",
            sts.as_bytes(),
        ));
        assert_eq!(
            url,
            format!(
                "https://acct123.r2.cloudflarestorage.com/watt-datasets/{key}?{qs}&X-Amz-Signature={sig}"
            )
        );

        // Without a checksum the canonical request is unchanged: host only.
        let mut canon = Vec::new();
        let _ = r2.presign_at("GET", "a b", 60, None, now, &mut |b| {
            canon.extend_from_slice(b)
        });
        let canon = String::from_utf8(canon).unwrap();
        assert!(canon.ends_with(
            "&X-Amz-SignedHeaders=host\nhost:acct123.r2.cloudflarestorage.com\n\nhost\nUNSIGNED-PAYLOAD"
        ));
        assert!(canon.starts_with("GET\n/watt-datasets/a%20b\n"));
    }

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
        let shard = |name: &str| DatasetShard {
            name: name.into(),
            sha256: "deadbeef".into(),
            bytes: 4096,
            r2_key: format!("shreddys/{name}"),
        };
        manifest.shards.push(shard("lockbox.wt02.zst"));
        assert!(manifest.validate_for_upload().is_err());
        manifest.shards[0] = shard("20261201.wt02.zst");
        assert!(manifest.validate_for_upload().is_ok());
        assert_eq!(manifest.shards.len(), 1);
    }

    #[test]
    fn r2_config_parses_env_file_and_head_dedups() {
        let env_path = std::env::temp_dir().join(format!("watt_r2_env_{}.env", std::process::id()));
        fs::write(
            &env_path,
            "# R2 creds\nexport WATT_R2_ENDPOINT=\"https://acct.r2.cloudflarestorage.com/\"\nWATT_R2_BUCKET='watt-rl-datasets'\nWATT_R2_ACCESS_KEY_ID=AKIA123\nWATT_R2_SECRET_ACCESS_KEY=SEC456\n",
        )
        .unwrap();
        let parsed = load_r2_env_file(&env_path);
        assert_eq!(parsed.len(), 4);
        assert_eq!(
            parsed
                .iter()
                .find(|(k, _)| k == "WATT_R2_BUCKET")
                .map(|(_, v)| v.as_str()),
            Some("watt-rl-datasets")
        );
        let _ = fs::remove_file(&env_path);

        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(1) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 2048];
                while let Ok(n) = s.read(&mut chunk) {
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if req_bytes.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                let req = String::from_utf8_lossy(&req_bytes);
                if req.starts_with("HEAD ") {
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 5\r\n\r\n",
                    );
                }
            }
        });
        let r2 = R2Config {
            endpoint: format!("http://{addr}"),
            bucket: "watt-rl-datasets".into(),
            access_key_id: "AKIA".into(),
            secret_access_key: "SEC".into(),
        };
        assert!(r2.head_object_matches(&ureq::Agent::new(), "worth/20261201.wt02", 5));
        let _ = srv.join();
    }

    #[test]
    fn dataset_cache_put_verified_is_safe_under_concurrent_writers() {
        let root =
            std::env::temp_dir().join(format!("watt_cache_race_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let payload = vec![0xABu8; 32 * 1024];
        let sha = hex::encode(Sha256::digest(&payload));

        let mut handles = Vec::new();
        for _ in 0..8 {
            let root = root.clone();
            let payload = payload.clone();
            let sha = sha.clone();
            handles.push(std::thread::spawn(move || {
                let cache = DatasetCache::new(&root, 64 * 1024 * 1024);
                for _ in 0..16 {
                    let p = cache
                        .put_verified(&sha, &payload)
                        .expect("concurrent put_verified");
                    assert!(p.exists());
                }
            }));
        }
        for h in handles {
            h.join().expect("worker thread panicked");
        }
        let _ = fs::remove_dir_all(&root);
    }

    /// The SigV4 date stamps: civil date and time in UTC, zero-padded.
    #[test]
    fn utc_stamps_are_sigv4_dates() {
        for (secs, full) in [
            (0, "19700101T000000Z"),
            (951_782_400, "20000229T000000Z"),
            (1_700_000_000, "20231114T221320Z"),
            (4_102_444_799, "20991231T235959Z"),
        ] {
            let (date, stamp) = format_utc_stamp_stack(secs);
            assert_eq!(std::str::from_utf8(&stamp).unwrap(), full);
            assert_eq!(&date[..], &full.as_bytes()[..8]);
        }
    }
}
