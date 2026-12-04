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
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

static TMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Generate a collision-free sibling temp path (unique across concurrent processes AND threads).
fn unique_tmp_path(dst: &Path, tag: &str) -> PathBuf {
    let name = dst.file_name().and_then(|s| s.to_str()).unwrap_or("shard");
    let pid = std::process::id();
    let seq = TMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    dst.with_file_name(format!(".{name}.{pid}.{seq}.{tag}.tmp"))
}

/// One `ListObjectsV2` page: `(key, size)` pairs and the next continuation token.
pub type ObjectListing = (Vec<(String, u64)>, Option<String>);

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
        Self::from_env_or_file(None)
    }

    /// Load from `WATT_R2_*` env vars, falling back to `env_file` (or `~/.config/watt/r2.env`
    /// when `None`) so services never duplicate `r2.env` parsing boilerplate.
    pub fn from_env_or_file(env_file: Option<&Path>) -> Result<Self, String> {
        let env_var = |k: &str| {
            std::env::var(k)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        };
        let file_map = load_r2_env_file(env_file);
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
        self.presign(method, Some(object_key), "", expires_secs)
    }

    /// One page of `ListObjectsV2` under `prefix` (S3v4 presigned `GET` on the bucket).
    /// Returns `(key, size)` pairs and the continuation token for the next page (`None` when
    /// the listing is complete).
    ///
    /// # Errors
    /// Transport/HTTP errors (with the response body) or an unparseable listing.
    pub fn list_objects(
        &self,
        agent: &ureq::Agent,
        prefix: &str,
        continuation: Option<&str>,
    ) -> Result<ObjectListing, String> {
        let url = self.presign("GET", None, &list_query(prefix, continuation), 300);
        let body = match agent.get(&url).call() {
            Ok(resp) => resp
                .into_string()
                .map_err(|e| format!("R2 list {prefix}: read body: {e}"))?,
            Err(ureq::Error::Status(code, resp)) => {
                let text = resp.into_string().unwrap_or_default();
                return Err(format!("R2 list {prefix}: HTTP {code}: {text}"));
            }
            Err(e) => return Err(format!("R2 list {prefix}: {e}")),
        };
        parse_list_objects_v2(&body)
    }

    /// Every `(key, size)` under `prefix`, following continuation tokens (at most `max_pages`
    /// pages of up to 1000 keys).
    ///
    /// # Errors
    /// See [`Self::list_objects`]; also when more than `max_pages` pages exist.
    pub fn list_all_objects(
        &self,
        agent: &ureq::Agent,
        prefix: &str,
        max_pages: usize,
    ) -> Result<Vec<(String, u64)>, String> {
        let mut out = Vec::new();
        let mut token: Option<String> = None;
        for _ in 0..max_pages {
            let (page, next) = self.list_objects(agent, prefix, token.as_deref())?;
            out.extend(page);
            match next {
                Some(t) => token = Some(t),
                None => return Ok(out),
            }
        }
        Err(format!("R2 list {prefix}: more than {max_pages} pages"))
    }

    /// S3v4 query presigning shared by objects (`object_key: Some`) and bucket-level requests
    /// (`None`, e.g. listing). `extra_qs` is already canonical (sorted, percent-encoded) and
    /// sorts after the `X-Amz-*` parameters (lowercase keys).
    fn presign(
        &self,
        method: &str,
        object_key: Option<&str>,
        extra_qs: &str,
        expires_secs: u64,
    ) -> String {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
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
        let clean_key = object_key.map(|k| {
            let mut e = String::with_capacity(k.len() + 8);
            for seg in k.trim_start_matches('/').split('/').enumerate() {
                if seg.0 > 0 {
                    e.push('/');
                }
                push_pct_encoded(&mut e, seg.1);
            }
            e
        });
        let clean_key = clean_key.as_deref();
        let expires = expires_secs.clamp(60, 86_400);

        // Build canonical_qs once into a single pre-sized buffer.
        let mut canonical_qs = String::with_capacity(160 + self.access_key_id.len());
        canonical_qs.push_str("X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=");
        push_pct_encoded(&mut canonical_qs, &self.access_key_id);
        canonical_qs.push_str("%2F");
        canonical_qs.push_str(date_stamp);
        canonical_qs.push_str("%2Fauto%2Fs3%2Faws4_request&X-Amz-Date=");
        canonical_qs.push_str(amz_date);
        canonical_qs.push_str("&X-Amz-Expires=");
        let _ = write!(&mut canonical_qs, "{expires}");
        canonical_qs.push_str("&X-Amz-SignedHeaders=host");
        if !extra_qs.is_empty() {
            canonical_qs.push('&');
            canonical_qs.push_str(extra_qs);
        }

        // Hash canonical request directly without allocating an intermediate String.
        let mut hasher = Sha256::new();
        hasher.update(method.as_bytes());
        hasher.update(b"\n/");
        hasher.update(self.bucket.as_bytes());
        if let Some(k) = clean_key {
            hasher.update(b"/");
            hasher.update(k.as_bytes());
        }
        hasher.update(b"\n");
        hasher.update(canonical_qs.as_bytes());
        hasher.update(b"\nhost:");
        hasher.update(host.as_bytes());
        hasher.update(b"\n\nhost\nUNSIGNED-PAYLOAD");
        let req_digest: [u8; 32] = hasher.finalize().into();
        let req_hex = hex_encode_32(&req_digest);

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
        let sig_hex = hex_encode_32(&sig_bytes);

        let mut url = String::with_capacity(
            self.endpoint.len()
                + 2
                + self.bucket.len()
                + clean_key.map_or(0, str::len)
                + 1
                + canonical_qs.len()
                + 81,
        );
        url.push_str(&self.endpoint);
        url.push('/');
        url.push_str(&self.bucket);
        if let Some(k) = clean_key {
            url.push('/');
            url.push_str(k);
        }
        url.push('?');
        url.push_str(&canonical_qs);
        url.push_str("&X-Amz-Signature=");
        url.push_str(std::str::from_utf8(&sig_hex).unwrap_or(""));
        url
    }

    /// Upload `bytes` to `object_key` using an S3v4 presigned `PUT` URL with transient retry
    /// (`429`/`500`/`502`/`503`/`504` and transport errors) and full HTTP error body reporting.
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
            bytes,
        )
    }

    /// Check whether `object_key` already exists in R2 with the exact `expected_bytes` size
    /// via an S3v4 presigned `HEAD` URL (used by [`R2Publisher`] for zero-upload dedup).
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

/// Summary returned by [`R2Publisher::publish_shards`].
#[derive(Debug, Clone)]
pub struct R2PublishReport {
    pub manifest_url: String,
    pub dataset_hash_prefix: u64,
    pub shards_uploaded: usize,
    pub shards_deduped: usize,
    pub manifest: DatasetManifest,
}

/// Transport mode for [`R2Publisher`] and [`IncrementalDataset`].
#[derive(Clone)]
pub enum DatasetTransport {
    /// Direct S3v4 signing with local `R2Config` bucket credentials.
    Direct(R2Config),
    /// Keyless upload via `watt-mc` `POST {base_url}/v1/datasets/presign` using `WATT_API_KEY`
    /// (zero R2 credentials distributed to apps; zero bytes proxied through `watt-mc`).
    WattPresign {
        presign_url: String,
        auth_header: String,
    },
}

#[derive(Debug, Clone, Serialize)]
struct PresignObjectReq<'a> {
    key: &'a str,
    sha256: &'a str,
    bytes: u64,
    content_type: &'a str,
    overwrite: bool,
}

#[derive(Debug, Serialize)]
struct PresignBatchReq<'a> {
    project: &'a str,
    objects: &'a [PresignObjectReq<'a>],
}

#[derive(Debug, Deserialize)]
struct PresignObjectResp {
    key: String,
    status: String,
    #[serde(default)]
    put_url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PresignBatchResp {
    #[serde(default)]
    manifest_url: Option<String>,
    objects: Vec<PresignObjectResp>,
}

/// Maximum objects per `POST /v1/datasets/presign` batch (`watt-mc` enforces `1..=256`).
pub const PRESIGN_MAX_BATCH: usize = 256;
/// Default R2 `PUT` timeout in seconds (sized for 50–250 MB shards without premature timeout).
pub const R2_DEFAULT_PUT_TIMEOUT_SECS: u64 = 300;
/// Default bounded concurrent worker threads for multi-shard R2 `PUT` batches.
pub const R2_DEFAULT_MAX_CONCURRENT_PUTS: usize = 8;

fn is_transient_put_status(code: u16) -> bool {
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
    const BACKOFF_MS: [u64; 3] = [200, 600, 1500];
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
                    ureq::Error::Status(code, _) => is_transient_put_status(*code),
                    ureq::Error::Transport(_) => true,
                };
                if retryable && attempt + 1 < MAX_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(BACKOFF_MS[attempt]));
                    attempt += 1;
                    continue;
                }
                return Err(crate::auth::format_ureq_error(ctx, err));
            }
        }
    }
}

/// Stream SHA-256 over a byte range `[offset, offset + len)` of `path` using a 64 KiB
/// stack buffer (`O(1)` RAM even for multi-GB files).
fn stream_sha256_range(path: &Path, offset: u64, len: u64) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    if offset > 0 {
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek {} to {offset}: {e}", path.display()))?;
    }
    let mut limited = file.take(len);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut read_total = 0u64;
    loop {
        let n = limited
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        read_total += n as u64;
    }
    if read_total != len {
        return Err(format!(
            "short read hashing {} (expected {len} bytes at offset {offset}, got {read_total})",
            path.display()
        ));
    }
    let digest: [u8; 32] = hasher.finalize().into();
    let hex_buf = hex_encode_32(&digest);
    Ok(std::str::from_utf8(&hex_buf).unwrap_or("").to_string())
}

/// Stream a byte range `[offset, offset + len)` from `path` directly to a presigned `PUT` URL
/// with `O(1)` RAM, explicit `Content-Length`, and exponential-backoff retry on `429`/`5xx`.
fn put_file_range_with_retry(
    agent: &ureq::Agent,
    url: &str,
    ctx: &str,
    content_type: &str,
    path: &Path,
    offset: u64,
    len: u64,
) -> Result<(), String> {
    const MAX_ATTEMPTS: usize = 4;
    const BACKOFF_MS: [u64; 3] = [200, 600, 1500];
    let len_str = len.to_string();
    let mut attempt = 0usize;
    loop {
        let mut file =
            File::open(path).map_err(|e| format!("{ctx}: open {}: {e}", path.display()))?;
        if offset > 0 {
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("{ctx}: seek {} to {offset}: {e}", path.display()))?;
        }
        let reader = file.take(len);
        match agent
            .put(url)
            .set("Content-Type", content_type)
            .set("Content-Length", &len_str)
            .send(reader)
        {
            Ok(_) => return Ok(()),
            Err(err) => {
                let retryable = match &err {
                    ureq::Error::Status(code, _) => is_transient_put_status(*code),
                    ureq::Error::Transport(_) => true,
                };
                if retryable && attempt + 1 < MAX_ATTEMPTS {
                    std::thread::sleep(std::time::Duration::from_millis(BACKOFF_MS[attempt]));
                    attempt += 1;
                    continue;
                }
                return Err(crate::auth::format_ureq_error(ctx, err));
            }
        }
    }
}

/// Canonical R2 dataset shard publisher supporting BOTH keyless `WATT_API_KEY` uploads
/// (`POST /v1/datasets/presign`) and direct S3v4 `R2Config` uploads.
#[derive(Clone)]
pub struct R2Publisher {
    transport: DatasetTransport,
    agent: ureq::Agent,
    max_concurrency: usize,
}

impl R2Publisher {
    /// Create a direct S3v4 publisher from explicit [`R2Config`] credentials (`300s` PUT timeout).
    #[must_use]
    pub fn new(r2: R2Config) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout(std::time::Duration::from_secs(R2_DEFAULT_PUT_TIMEOUT_SECS))
            .user_agent(crate::auth::USER_AGENT)
            .build();
        Self {
            transport: DatasetTransport::Direct(r2),
            agent,
            max_concurrency: R2_DEFAULT_MAX_CONCURRENT_PUTS,
        }
    }

    #[must_use]
    pub fn with_agent(r2: R2Config, agent: ureq::Agent) -> Self {
        Self {
            transport: DatasetTransport::Direct(r2),
            agent,
            max_concurrency: R2_DEFAULT_MAX_CONCURRENT_PUTS,
        }
    }

    /// Override bounded concurrent PUT worker count (default `8`, clamped to `1..=32`).
    #[must_use]
    pub fn with_max_concurrency(mut self, workers: usize) -> Self {
        self.max_concurrency = workers.clamp(1, 32);
        self
    }

    /// Create a **keyless** publisher using `watt-mc`'s `POST {base_url}/v1/datasets/presign`
    /// broker with only `WATT_API_KEY` (zero `WATT_R2_*` credentials required, `>= 300s` PUT timeout).
    #[must_use]
    pub fn from_watt(base_url: impl AsRef<str>, api_key: impl AsRef<str>) -> Self {
        let cfg = crate::auth::WattConfig::new(base_url.as_ref(), api_key.as_ref());
        Self::from_watt_config(&cfg)
    }

    /// Create a **keyless** publisher directly from a [`crate::auth::WattConfig`]
    /// (ensuring at least a `300s` PUT timeout for large shards).
    #[must_use]
    pub fn from_watt_config(cfg: &crate::auth::WattConfig) -> Self {
        let timeout = cfg
            .timeout
            .max(std::time::Duration::from_secs(R2_DEFAULT_PUT_TIMEOUT_SECS));
        let mut r2_cfg = cfg.clone();
        r2_cfg.timeout = timeout;
        let agent = r2_cfg.agent();
        let base = cfg.base_url.trim_end_matches('/');
        Self {
            transport: DatasetTransport::WattPresign {
                presign_url: format!("{base}/v1/datasets/presign"),
                auth_header: format!("Bearer {}", cfg.api_key),
            },
            agent,
            max_concurrency: R2_DEFAULT_MAX_CONCURRENT_PUTS,
        }
    }

    /// Auto-select transport: prefers keyless [`Self::from_watt`] whenever `WATT_R2_ACCESS_KEY_ID`
    /// is unset in the process environment; falls back to direct `R2Config::from_env()` only if
    /// explicit `WATT_R2_*` env vars are configured.
    #[must_use]
    pub fn auto(base_url: impl AsRef<str>, api_key: impl AsRef<str>) -> Self {
        let has_r2_env = std::env::var("WATT_R2_ACCESS_KEY_ID")
            .ok()
            .is_some_and(|s| !s.trim().is_empty());
        if has_r2_env {
            if let Ok(r2) = R2Config::from_env() {
                return Self::new(r2);
            }
        }
        Self::from_watt(base_url, api_key)
    }

    /// Discover direct R2 credentials via [`R2Config::from_env`] (env vars or `~/.config/watt/r2.env`).
    pub fn from_env() -> Result<Self, String> {
        Ok(Self::new(R2Config::from_env()?))
    }

    /// Returns `true` when using keyless `POST /v1/datasets/presign` transport.
    #[inline]
    #[must_use]
    pub const fn is_keyless(&self) -> bool {
        matches!(self.transport, DatasetTransport::WattPresign { .. })
    }

    fn request_presign(
        &self,
        presign_url: &str,
        auth_header: &str,
        project: &str,
        objects: &[PresignObjectReq<'_>],
    ) -> Result<PresignBatchResp, String> {
        let mut all_objects = Vec::with_capacity(objects.len());
        let mut manifest_url: Option<String> = None;
        for chunk in objects.chunks(PRESIGN_MAX_BATCH) {
            let body = PresignBatchReq {
                project,
                objects: chunk,
            };
            let resp = self
                .agent
                .post(presign_url)
                .set("Authorization", auth_header)
                .set("Content-Type", "application/json")
                .send_json(&body)
                .map_err(|e| crate::auth::format_ureq_error("dataset presign request failed", e))?;
            let batch = resp
                .into_json::<PresignBatchResp>()
                .map_err(|e| format!("dataset presign json decode failed: {e}"))?;
            if let Some(murl) = batch.manifest_url {
                manifest_url = Some(murl);
            }
            all_objects.extend(batch.objects);
        }
        Ok(PresignBatchResp {
            manifest_url,
            objects: all_objects,
        })
    }

    fn put_presigned_url(
        &self,
        put_url: &str,
        key: &str,
        content_type: &str,
        bytes: &[u8],
    ) -> Result<(), String> {
        put_bytes_with_retry(
            &self.agent,
            put_url,
            &format!("R2 presigned PUT {key}"),
            content_type,
            bytes,
        )
    }

    /// Execute a batch of `(put_url, key, content_type, payload)` PUTs using bounded
    /// `std::thread::scope` concurrency (up to `self.max_concurrency` workers for `len > 1`).
    fn put_batch_concurrent(&self, jobs: &[(&str, &str, &str, &[u8])]) -> Result<(), String> {
        if jobs.is_empty() {
            return Ok(());
        }
        if jobs.len() == 1 || self.max_concurrency <= 1 {
            for &(url, key, ct, bytes) in jobs {
                self.put_presigned_url(url, key, ct, bytes)?;
            }
            return Ok(());
        }
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Mutex;

        let next_idx = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let workers = self.max_concurrency.min(jobs.len());

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    let (url, key, ct, bytes) = jobs[idx];
                    if let Err(e) = self.put_presigned_url(url, key, ct, bytes) {
                        failed.store(true, Ordering::Relaxed);
                        if let Ok(mut guard) = first_err.lock() {
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                        }
                        break;
                    }
                });
            }
        });

        if let Some(err) = first_err.into_inner().ok().flatten() {
            return Err(err);
        }
        Ok(())
    }

    /// Execute a batch of streaming file-range `(put_url, key, content_type, path, offset, len)`
    /// PUTs with `O(1)` RAM per worker using bounded `std::thread::scope` concurrency, invoking
    /// `on_complete(job_idx)` as each PUT finishes and returning `(succeeded_indices, first_err)`.
    fn put_file_batch_concurrent_tracked<F>(
        &self,
        jobs: &[(&str, &str, &str, &Path, u64, u64)],
        on_complete: F,
    ) -> (Vec<usize>, Option<String>)
    where
        F: Fn(usize) + Sync,
    {
        if jobs.is_empty() {
            return (Vec::new(), None);
        }
        if jobs.len() == 1 || self.max_concurrency <= 1 {
            let mut succeeded = Vec::with_capacity(jobs.len());
            for (idx, &(url, key, ct, path, offset, len)) in jobs.iter().enumerate() {
                if let Err(e) = put_file_range_with_retry(
                    &self.agent,
                    url,
                    &format!("R2 streaming PUT {key}"),
                    ct,
                    path,
                    offset,
                    len,
                ) {
                    return (succeeded, Some(e));
                }
                succeeded.push(idx);
                on_complete(idx);
            }
            return (succeeded, None);
        }
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Mutex;

        let next_idx = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let succeeded: Mutex<Vec<usize>> = Mutex::new(Vec::with_capacity(jobs.len()));
        let workers = self.max_concurrency.min(jobs.len());

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    let (url, key, ct, path, offset, len) = jobs[idx];
                    if let Err(e) = put_file_range_with_retry(
                        &self.agent,
                        url,
                        &format!("R2 streaming PUT {key}"),
                        ct,
                        path,
                        offset,
                        len,
                    ) {
                        failed.store(true, Ordering::Relaxed);
                        if let Ok(mut guard) = first_err.lock() {
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                        }
                        break;
                    }
                    if let Ok(mut guard) = succeeded.lock() {
                        guard.push(idx);
                    }
                    on_complete(idx);
                });
            }
        });

        let ok_indices = succeeded.into_inner().unwrap_or_default();
        let err = first_err.into_inner().ok().flatten();
        (ok_indices, err)
    }

    /// Publish `(name, bytes)` shards to R2 in one call:
    /// 1. Hard-rejects any `*lockbox*` / unsafe shard name and empty `scrub_policy` BEFORE any HTTP call.
    /// 2. Computes SHA-256 and validates `DatasetManifest` (`pii_scrubbed: true`).
    /// 3. Uploads via keyless `POST /v1/datasets/presign` (`status == "exists"` skipped, `status == "upload"` PUT)
    ///    OR direct S3v4 `HEAD` dedup + `PUT`, and returns [`R2PublishReport`].
    pub fn publish_shards(
        &self,
        project: &str,
        scrub_policy: &str,
        shards: &[(&str, &[u8])],
    ) -> Result<R2PublishReport, String> {
        if project.trim().is_empty() {
            return Err("R2Publisher: project name must not be empty".into());
        }
        if scrub_policy.trim().is_empty() {
            return Err(format!(
                "refusing R2Publisher upload for `{project}`: scrub_policy must be non-empty"
            ));
        }
        if shards.is_empty() {
            return Err(format!(
                "refusing R2Publisher upload for `{project}`: 0 shards provided"
            ));
        }
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);

        let mut manifest = DatasetManifest {
            project: project.to_string(),
            version: 1,
            updated_ms: now_ms,
            pii_scrubbed: true,
            scrub_policy: scrub_policy.to_string(),
            shards: Vec::with_capacity(shards.len()),
        };

        let mut digests: Vec<String> = Vec::with_capacity(shards.len());
        for &(name, bytes) in shards {
            DatasetCache::validate_shard_name(name)?;
            let digest_bytes: [u8; 32] = Sha256::digest(bytes).into();
            let digest_hex = hex_encode_32(&digest_bytes);
            let digest = std::str::from_utf8(&digest_hex).unwrap_or("").to_string();
            let r2_key = format!("{project}/{name}");
            manifest.append_shard(
                DatasetShard {
                    name: name.to_string(),
                    sha256: digest.clone(),
                    bytes: bytes.len() as u64,
                    r2_key,
                },
                now_ms,
            )?;
            digests.push(digest);
        }
        manifest.validate_for_upload()?;

        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|e| format!("serialize dataset manifest: {e}"))?;
        let manifest_digest_raw: [u8; 32] = Sha256::digest(&manifest_bytes).into();
        let manifest_digest_hex = hex_encode_32(&manifest_digest_raw);
        let manifest_sha256 = std::str::from_utf8(&manifest_digest_hex).unwrap_or("");
        let dataset_hash_prefix = u64::from_le_bytes([
            manifest_digest_raw[0],
            manifest_digest_raw[1],
            manifest_digest_raw[2],
            manifest_digest_raw[3],
            manifest_digest_raw[4],
            manifest_digest_raw[5],
            manifest_digest_raw[6],
            manifest_digest_raw[7],
        ]);

        let mut uploaded = 0usize;
        let mut deduped = 0usize;
        let manifest_url = match &self.transport {
            DatasetTransport::Direct(r2) => {
                let mut put_jobs: Vec<(String, &str, &[u8])> = Vec::new();
                for &(name, bytes) in shards {
                    let r2_key = format!("{project}/{name}");
                    if r2.head_object_matches(&self.agent, &r2_key, bytes.len() as u64) {
                        deduped += 1;
                    } else {
                        let url = r2.presign_url("PUT", &r2_key, 900);
                        put_jobs.push((url, name, bytes));
                    }
                }
                let job_refs: Vec<(&str, &str, &str, &[u8])> = put_jobs
                    .iter()
                    .map(|(url, name, bytes)| {
                        (url.as_str(), *name, "application/octet-stream", *bytes)
                    })
                    .collect();
                self.put_batch_concurrent(&job_refs)?;
                uploaded += job_refs.len();
                let manifest_key = format!("{project}/manifest.json");
                r2.put_object(&self.agent, &manifest_key, &manifest_bytes)?;
                format!("r2://{project}/manifest.json")
            }
            DatasetTransport::WattPresign {
                presign_url,
                auth_header,
            } => {
                let mut req_objs = Vec::with_capacity(shards.len() + 1);
                for (i, &(name, bytes)) in shards.iter().enumerate() {
                    req_objs.push(PresignObjectReq {
                        key: name,
                        sha256: &digests[i],
                        bytes: bytes.len() as u64,
                        content_type: "application/octet-stream",
                        overwrite: false,
                    });
                }
                req_objs.push(PresignObjectReq {
                    key: "manifest.json",
                    sha256: manifest_sha256,
                    bytes: manifest_bytes.len() as u64,
                    content_type: "application/json",
                    overwrite: true,
                });

                let resp = self.request_presign(presign_url, auth_header, project, &req_objs)?;
                let mut manifest_put_url: Option<&str> = None;
                let mut shard_jobs: Vec<(&str, &str, &str, &[u8])> = Vec::new();
                for obj in &resp.objects {
                    if obj.key == "manifest.json" {
                        if obj.status == "upload" {
                            let url = obj.put_url.as_deref().ok_or_else(|| {
                                "presign returned status=upload for manifest.json without put_url"
                                    .to_string()
                            })?;
                            manifest_put_url = Some(url);
                        }
                        continue;
                    }
                    if obj.status == "exists" {
                        deduped += 1;
                    } else if obj.status == "upload" {
                        let url = obj.put_url.as_deref().ok_or_else(|| {
                            format!(
                                "presign returned status=upload for `{}` without put_url",
                                obj.key
                            )
                        })?;
                        let (_, payload) = shards
                            .iter()
                            .find(|&&(n, _)| n == obj.key)
                            .ok_or_else(|| format!("presign returned unknown key `{}`", obj.key))?;
                        shard_jobs.push((
                            url,
                            obj.key.as_str(),
                            "application/octet-stream",
                            *payload,
                        ));
                    } else {
                        return Err(format!(
                            "presign returned unexpected status `{}` for `{}`",
                            obj.status, obj.key
                        ));
                    }
                }
                self.put_batch_concurrent(&shard_jobs)?;
                uploaded += shard_jobs.len();
                if let Some(murl) = manifest_put_url {
                    self.put_presigned_url(
                        murl,
                        "manifest.json",
                        "application/json",
                        &manifest_bytes,
                    )?;
                }
                resp.manifest_url
                    .unwrap_or_else(|| format!("r2://{project}/manifest.json"))
            }
        };

        Ok(R2PublishReport {
            manifest_url,
            dataset_hash_prefix,
            shards_uploaded: uploaded,
            shards_deduped: deduped,
            manifest,
        })
    }
}

/// Reference to one dataset partition (e.g. daily `20261201.wt02.zst`, `20261201.qtap.zst`,
/// or individual VOD `<vod_id>.cliptl04.zst`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionRef {
    pub name: String,
    /// `true` once the partition is immutable/closed (never re-read, re-hashed, or `HEAD`-checked
    /// once recorded in `published.json`).
    pub sealed: bool,
}

impl PartitionRef {
    #[must_use]
    pub fn sealed(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            sealed: true,
        }
    }

    #[must_use]
    pub fn open(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            sealed: false,
        }
    }
}

/// One entry persisted in the local `published.json` sealed-partition ledger.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PublishedEntry {
    pub sha256: String,
    pub bytes: u64,
    pub sealed: bool,
}

/// Audit summary returned by [`IncrementalDataset::sync_partitions`].
#[derive(Debug, Clone)]
pub struct IncrementalSyncReport {
    pub manifest_url: String,
    pub dataset_hash_prefix: u64,
    /// Sealed partitions already in `published.json` (0 disk reads, 0 hashes, 0 network calls).
    pub skipped_sealed: usize,
    /// Open partitions whose local SHA-256 + byte length matched `published.json` (0 network calls).
    pub skipped_unchanged_open: usize,
    /// New or modified partitions uploaded to R2 via S3v4 `PUT`.
    pub uploaded: usize,
    /// Partitions deduped against R2 via S3v4 `HEAD`.
    pub deduped_via_head: usize,
    /// Total active shards written into the sorted `manifest.json`.
    pub total_shards: usize,
    pub manifest: DatasetManifest,
}

/// Generalized zero-waste incremental R2 dataset publisher backed by a local atomic
/// Streaming on-disk file partition reference for [`IncrementalDataset::sync_file_partitions`]
/// (`O(1)` RAM hashing and upload; never opened if already sealed in `published.json`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilePartitionRef {
    /// Logical R2 shard name (e.g. `"blackbull/20261101.qtap.zst"` or `"live/20261201.qtap.zst"`).
    pub name: String,
    /// Local path on disk.
    pub path: PathBuf,
    /// `true` once immutable/closed (0 disk opens, 0 hashes, 0 presign calls, 0 PUTs once sealed in ledger).
    pub sealed: bool,
}

impl FilePartitionRef {
    #[must_use]
    pub fn sealed(name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            name: name.into(),
            path: path.into(),
            sealed: true,
        }
    }

    #[must_use]
    pub fn open(name: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            name: name.into(),
            path: path.into(),
            sealed: false,
        }
    }
}

fn format_bytes_human(bytes: u64) -> String {
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;
    if bytes >= MIB {
        if bytes.is_multiple_of(MIB) {
            format!("{} MiB", bytes / MIB)
        } else {
            format!("{:.1} MiB", bytes as f64 / MIB as f64)
        }
    } else if bytes >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

/// Default number of shard chunks presigned & uploaded per wave in [`IncrementalDataset::sync_file_partitions`].
/// Keeping waves small (default `8`) guarantees presigned PUT URLs (`X-Amz-Expires=600`) stay fresh
/// even across multi-gigabyte uploads on slow uplinks, and checkpoints `published.json` after each wave.
pub const DEFAULT_PRESIGN_WAVE_SIZE: usize = 8;

/// `published.json` sealed-partition ledger (`partition_key -> { sha256, bytes, sealed }`).
#[derive(Clone)]
pub struct IncrementalDataset {
    ledger_path: PathBuf,
    publisher: R2Publisher,
    max_chunk_bytes: Option<u64>,
    presign_wave_size: usize,
    stderr_progress: bool,
}

impl IncrementalDataset {
    /// Open (or initialize) an incremental dataset ledger at `ledger_path`.
    ///
    /// - If `ledger_path` ends with `.json` (or is an existing file), uses it directly and rejects
    ///   it immediately if an existing directory occupies that path (catching broken bind mounts).
    /// - Otherwise treats `ledger_path` as a directory and stores `published.json` inside it
    ///   (also rejecting if `published.json` is an existing directory).
    pub fn open(ledger_path: impl AsRef<Path>, publisher: R2Publisher) -> std::io::Result<Self> {
        let p = ledger_path.as_ref();
        let file_path = if p.is_file() || p.extension().is_some_and(|e| e == "json") {
            if p.is_dir() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "IncrementalDataset ledger_path `{}` is an existing directory, expected a file",
                        p.display()
                    ),
                ));
            }
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            p.to_path_buf()
        } else {
            fs::create_dir_all(p)?;
            let fp = p.join("published.json");
            if fp.is_dir() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!(
                        "IncrementalDataset ledger_path `{}` is an existing directory, expected a file",
                        fp.display()
                    ),
                ));
            }
            fp
        };
        Ok(Self {
            ledger_path: file_path,
            publisher,
            max_chunk_bytes: None,
            presign_wave_size: DEFAULT_PRESIGN_WAVE_SIZE,
            stderr_progress: false,
        })
    }

    /// Enable automatic chunking for files larger than `max_bytes` (e.g. `64 * 1024 * 1024`).
    ///
    /// Huge files are split on the fly into `<key>.part0000`, `<key>.part0001`, ... partitions,
    /// each streamed, hashed, and uploaded independently across the 8-thread pool and resumable
    /// per-chunk in `published.json`.
    #[must_use]
    pub fn with_max_chunk_bytes(mut self, max_bytes: u64) -> Self {
        self.max_chunk_bytes = if max_bytes > 0 { Some(max_bytes) } else { None };
        self
    }

    /// Override the number of shard chunks presigned & uploaded per wave in
    /// [`Self::sync_file_partitions`] (default [`DEFAULT_PRESIGN_WAVE_SIZE`] = `8`, clamped `>= 1`).
    #[must_use]
    pub fn with_presign_wave_size(mut self, wave_size: usize) -> Self {
        self.presign_wave_size = wave_size.max(1);
        self
    }

    /// Emit concise per-chunk upload progress lines to `stderr`
    /// (`[watt-client] uploaded chunk k/N (name, 64 MiB)`).
    #[must_use]
    pub fn with_stderr_progress(mut self, enabled: bool) -> Self {
        self.stderr_progress = enabled;
        self
    }

    #[inline]
    #[must_use]
    pub fn ledger_path(&self) -> &Path {
        &self.ledger_path
    }

    /// Load the persisted `published.json` ledger (returns an empty map if not yet created).
    pub fn load_ledger(&self) -> Result<BTreeMap<String, PublishedEntry>, String> {
        let Ok(raw) = fs::read(&self.ledger_path) else {
            return Ok(BTreeMap::new());
        };
        serde_json::from_slice(&raw)
            .map_err(|e| format!("parse {}: {e}", self.ledger_path.display()))
    }

    /// Atomically persist `published.json` via unique temp file + `rename`.
    fn save_ledger(&self, ledger: &BTreeMap<String, PublishedEntry>) -> Result<(), String> {
        let ledger_bytes =
            serde_json::to_vec_pretty(ledger).map_err(|e| format!("serialize ledger: {e}"))?;
        let tmp_path = unique_tmp_path(&self.ledger_path, "ledger");
        if let Err(e) = fs::write(&tmp_path, &ledger_bytes) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("write {}: {e}", tmp_path.display()));
        }
        fs::rename(&tmp_path, &self.ledger_path)
            .map_err(|e| format!("rename {}: {e}", self.ledger_path.display()))
    }

    /// Incrementally sync `partitions` to R2 with zero wasted disk I/O, CPU, or network:
    /// - Partitions already in `published.json` with `sealed: true` are skipped completely
    ///   (`read_bytes_fn` is NEVER called, no SHA-256, no `HEAD` request).
    /// - New or open (`sealed: false`) partitions call `read_bytes_fn(name)`, enforce
    ///   `*lockbox*` rejection + `pii_scrubbed: true`, SHA-256 + `HEAD` dedup + S3v4 `PUT`.
    /// - Atomically updates `published.json` and uploads the full sorted `manifest.json`.
    pub fn sync_partitions<F>(
        &self,
        project: &str,
        scrub_policy: &str,
        partitions: &[PartitionRef],
        mut read_bytes_fn: F,
    ) -> Result<IncrementalSyncReport, String>
    where
        F: FnMut(&str) -> Result<Vec<u8>, String>,
    {
        if project.trim().is_empty() {
            return Err("IncrementalDataset: project name must not be empty".into());
        }
        if scrub_policy.trim().is_empty() {
            return Err(format!(
                "refusing IncrementalDataset sync for `{project}`: scrub_policy must be non-empty"
            ));
        }
        if partitions.is_empty() {
            return Err(format!(
                "refusing IncrementalDataset sync for `{project}`: 0 partitions provided"
            ));
        }
        for p in partitions {
            DatasetCache::validate_shard_name(&p.name)?;
        }

        let mut ledger = self.load_ledger()?;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);

        let mut skipped_sealed = 0usize;
        let mut skipped_unchanged_open = 0usize;
        let mut uploaded = 0usize;
        let mut deduped_via_head = 0usize;
        let mut active_shards: Vec<DatasetShard> = Vec::with_capacity(partitions.len());
        // Staged changed/new partitions: (name, sha256, bytes, overwrite)
        let mut pending_uploads: Vec<(String, String, Vec<u8>, bool)> = Vec::new();

        for p in partitions {
            let r2_key = format!("{project}/{}", p.name);
            if let Some(existing) = ledger.get(&p.name) {
                if existing.sealed {
                    skipped_sealed += 1;
                    active_shards.push(DatasetShard {
                        name: p.name.clone(),
                        sha256: existing.sha256.clone(),
                        bytes: existing.bytes,
                        r2_key,
                    });
                    continue;
                }
            }

            let bytes = read_bytes_fn(&p.name)?;
            let digest_bytes: [u8; 32] = Sha256::digest(&bytes).into();
            let digest_hex = hex_encode_32(&digest_bytes);
            let sha256 = std::str::from_utf8(&digest_hex).unwrap_or("").to_string();
            let nbytes = bytes.len() as u64;

            let unchanged = ledger
                .get(&p.name)
                .is_some_and(|e| e.sha256 == sha256 && e.bytes == nbytes);
            if unchanged {
                skipped_unchanged_open += 1;
            } else {
                pending_uploads.push((p.name.clone(), sha256.clone(), bytes, !p.sealed));
            }

            ledger.insert(
                p.name.clone(),
                PublishedEntry {
                    sha256: sha256.clone(),
                    bytes: nbytes,
                    sealed: p.sealed,
                },
            );
            active_shards.push(DatasetShard {
                name: p.name.clone(),
                sha256,
                bytes: nbytes,
                r2_key,
            });
        }

        // Canonical sorted manifest over all active shards
        active_shards.sort_by(|a, b| a.name.cmp(&b.name));
        let manifest = DatasetManifest {
            project: project.to_string(),
            version: 1,
            updated_ms: now_ms,
            pii_scrubbed: true,
            scrub_policy: scrub_policy.to_string(),
            shards: active_shards,
        };
        manifest.validate_for_upload()?;

        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|e| format!("serialize dataset manifest: {e}"))?;
        let manifest_digest_raw: [u8; 32] = Sha256::digest(&manifest_bytes).into();
        let manifest_digest_hex = hex_encode_32(&manifest_digest_raw);
        let manifest_sha256 = std::str::from_utf8(&manifest_digest_hex).unwrap_or("");
        let dataset_hash_prefix = u64::from_le_bytes([
            manifest_digest_raw[0],
            manifest_digest_raw[1],
            manifest_digest_raw[2],
            manifest_digest_raw[3],
            manifest_digest_raw[4],
            manifest_digest_raw[5],
            manifest_digest_raw[6],
            manifest_digest_raw[7],
        ]);

        let manifest_url = match &self.publisher.transport {
            DatasetTransport::Direct(r2) => {
                let mut put_jobs: Vec<(String, &str, &[u8])> = Vec::new();
                for (name, _sha, bytes, _overwrite) in &pending_uploads {
                    let r2_key = format!("{project}/{name}");
                    if r2.head_object_matches(&self.publisher.agent, &r2_key, bytes.len() as u64) {
                        deduped_via_head += 1;
                    } else {
                        let url = r2.presign_url("PUT", &r2_key, 900);
                        put_jobs.push((url, name.as_str(), bytes.as_slice()));
                    }
                }
                let job_refs: Vec<(&str, &str, &str, &[u8])> = put_jobs
                    .iter()
                    .map(|(url, name, bytes)| {
                        (url.as_str(), *name, "application/octet-stream", *bytes)
                    })
                    .collect();
                self.publisher.put_batch_concurrent(&job_refs)?;
                uploaded += job_refs.len();
                let manifest_key = format!("{project}/manifest.json");
                r2.put_object(&self.publisher.agent, &manifest_key, &manifest_bytes)?;
                format!("r2://{project}/manifest.json")
            }
            DatasetTransport::WattPresign {
                presign_url,
                auth_header,
            } => {
                let mut req_objs = Vec::with_capacity(pending_uploads.len() + 1);
                for (name, sha, bytes, overwrite) in &pending_uploads {
                    req_objs.push(PresignObjectReq {
                        key: name,
                        sha256: sha,
                        bytes: bytes.len() as u64,
                        content_type: "application/octet-stream",
                        overwrite: *overwrite,
                    });
                }
                req_objs.push(PresignObjectReq {
                    key: "manifest.json",
                    sha256: manifest_sha256,
                    bytes: manifest_bytes.len() as u64,
                    content_type: "application/json",
                    overwrite: true,
                });

                let resp =
                    self.publisher
                        .request_presign(presign_url, auth_header, project, &req_objs)?;
                let mut manifest_put_url: Option<&str> = None;
                let mut shard_jobs: Vec<(&str, &str, &str, &[u8])> = Vec::new();
                for obj in &resp.objects {
                    if obj.key == "manifest.json" {
                        if obj.status == "upload" {
                            let url = obj.put_url.as_deref().ok_or_else(|| {
                                "presign returned status=upload for manifest.json without put_url"
                                    .to_string()
                            })?;
                            manifest_put_url = Some(url);
                        }
                        continue;
                    }
                    if obj.status == "exists" {
                        deduped_via_head += 1;
                    } else if obj.status == "upload" {
                        let url = obj.put_url.as_deref().ok_or_else(|| {
                            format!(
                                "presign returned status=upload for `{}` without put_url",
                                obj.key
                            )
                        })?;
                        let (_, _, payload, _) = pending_uploads
                            .iter()
                            .find(|(n, _, _, _)| n == &obj.key)
                            .ok_or_else(|| format!("presign returned unknown key `{}`", obj.key))?;
                        shard_jobs.push((
                            url,
                            obj.key.as_str(),
                            "application/octet-stream",
                            payload.as_slice(),
                        ));
                    } else {
                        return Err(format!(
                            "presign returned unexpected status `{}` for `{}`",
                            obj.status, obj.key
                        ));
                    }
                }
                self.publisher.put_batch_concurrent(&shard_jobs)?;
                uploaded += shard_jobs.len();
                if let Some(murl) = manifest_put_url {
                    self.publisher.put_presigned_url(
                        murl,
                        "manifest.json",
                        "application/json",
                        &manifest_bytes,
                    )?;
                }
                resp.manifest_url
                    .unwrap_or_else(|| format!("r2://{project}/manifest.json"))
            }
        };

        // Atomically persist updated `published.json` ledger (unique tmp -> rename)
        self.save_ledger(&ledger)?;

        let total_shards = manifest.shards.len();
        Ok(IncrementalSyncReport {
            manifest_url,
            dataset_hash_prefix,
            skipped_sealed,
            skipped_unchanged_open,
            uploaded,
            deduped_via_head,
            total_shards,
            manifest,
        })
    }

    /// Streaming `O(1)`-RAM incremental sync for large on-disk file partitions (`500 MB–2 GB+`).
    ///
    /// - Already-sealed files (or all their sealed `.partNNNN` chunks) in `published.json` perform
    ///   **0 disk opens, 0 hashes, 0 presign calls, and 0 PUTs**.
    /// - New or open files stream SHA-256 directly from `std::fs::File` (64 KiB buffer) and stream
    ///   presigned `PUT`s across up to 8 worker threads with `300s` timeout and `429`/`5xx` retries.
    /// - When [`Self::with_max_chunk_bytes`] is set, any file larger than `max_chunk_bytes` is
    ///   transparently split into `<name>.part0000`, `<name>.part0001`, ... shards (resumable per chunk).
    pub fn sync_file_partitions(
        &self,
        project: &str,
        scrub_policy: &str,
        partitions: &[FilePartitionRef],
    ) -> Result<IncrementalSyncReport, String> {
        if project.trim().is_empty() {
            return Err("IncrementalDataset: project name must not be empty".into());
        }
        if scrub_policy.trim().is_empty() {
            return Err(format!(
                "refusing IncrementalDataset file sync for `{project}`: scrub_policy must be non-empty"
            ));
        }
        if partitions.is_empty() {
            return Err(format!(
                "refusing IncrementalDataset file sync for `{project}`: 0 partitions provided"
            ));
        }
        for p in partitions {
            DatasetCache::validate_shard_name(&p.name)?;
        }

        let mut ledger = self.load_ledger()?;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);

        let mut skipped_sealed = 0usize;
        let mut skipped_unchanged_open = 0usize;
        let mut uploaded = 0usize;
        let mut deduped_via_head = 0usize;
        let mut active_shards: Vec<DatasetShard> = Vec::with_capacity(partitions.len());
        // (shard_name, sha256, path, offset, len, overwrite)
        let mut pending_uploads: Vec<(String, String, PathBuf, u64, u64, bool)> = Vec::new();

        for p in partitions {
            // Fast 0-disk-I/O skip for already-sealed whole files.
            if p.sealed {
                if let Some(existing) = ledger.get(&p.name) {
                    if existing.sealed {
                        skipped_sealed += 1;
                        active_shards.push(DatasetShard {
                            name: p.name.clone(),
                            sha256: existing.sha256.clone(),
                            bytes: existing.bytes,
                            r2_key: format!("{project}/{}", p.name),
                        });
                        continue;
                    }
                }
                // Also check if all contiguous `.partNNNN` chunks are already sealed in ledger.
                // Guard against partial-upload checkpoints: if the file still exists on disk,
                // only fast-skip when every expected chunk is present in `ledger`; otherwise
                // fall through so the per-chunk loop skips sealed parts (0 reads) and uploads
                // the remaining chunks!
                let mut sealed_parts: Vec<(String, PublishedEntry)> = Vec::new();
                let mut idx = 0usize;
                loop {
                    let pname = format!("{}.part{:04}", p.name, idx);
                    match ledger.get(&pname) {
                        Some(entry) if entry.sealed => {
                            sealed_parts.push((pname, entry.clone()));
                            idx += 1;
                        }
                        _ => break,
                    }
                }
                if !sealed_parts.is_empty() {
                    let complete = match fs::metadata(&p.path) {
                        Ok(meta) => {
                            let expected_parts = self
                                .max_chunk_bytes
                                .filter(|&c| c > 0 && meta.len() > c)
                                .map_or(1usize, |c| meta.len().div_ceil(c) as usize);
                            sealed_parts.len() == expected_parts
                        }
                        Err(_) => true,
                    };
                    if complete {
                        skipped_sealed += sealed_parts.len();
                        for (pname, entry) in sealed_parts {
                            active_shards.push(DatasetShard {
                                r2_key: format!("{project}/{pname}"),
                                name: pname,
                                sha256: entry.sha256,
                                bytes: entry.bytes,
                            });
                        }
                        continue;
                    }
                }
            }

            let meta =
                fs::metadata(&p.path).map_err(|e| format!("stat {}: {e}", p.path.display()))?;
            let file_len = meta.len();

            if let Some(chunk_sz) = self.max_chunk_bytes.filter(|&c| c > 0 && file_len > c) {
                let num_parts = file_len.div_ceil(chunk_sz);
                for part_idx in 0..num_parts {
                    let offset = part_idx * chunk_sz;
                    let part_len = (file_len - offset).min(chunk_sz);
                    let part_name = format!("{}.part{:04}", p.name, part_idx);
                    let r2_key = format!("{project}/{part_name}");

                    if p.sealed {
                        if let Some(existing) = ledger.get(&part_name) {
                            if existing.sealed && existing.bytes == part_len {
                                skipped_sealed += 1;
                                active_shards.push(DatasetShard {
                                    name: part_name,
                                    sha256: existing.sha256.clone(),
                                    bytes: existing.bytes,
                                    r2_key,
                                });
                                continue;
                            }
                        }
                    }

                    let sha256 = stream_sha256_range(&p.path, offset, part_len)?;
                    let unchanged = ledger
                        .get(&part_name)
                        .is_some_and(|e| e.sha256 == sha256 && e.bytes == part_len);
                    if unchanged {
                        skipped_unchanged_open += 1;
                        ledger.insert(
                            part_name.clone(),
                            PublishedEntry {
                                sha256: sha256.clone(),
                                bytes: part_len,
                                sealed: p.sealed,
                            },
                        );
                    } else {
                        pending_uploads.push((
                            part_name.clone(),
                            sha256.clone(),
                            p.path.clone(),
                            offset,
                            part_len,
                            !p.sealed,
                        ));
                    }
                    active_shards.push(DatasetShard {
                        name: part_name,
                        sha256,
                        bytes: part_len,
                        r2_key,
                    });
                }
            } else {
                let sha256 = stream_sha256_range(&p.path, 0, file_len)?;
                let unchanged = ledger
                    .get(&p.name)
                    .is_some_and(|e| e.sha256 == sha256 && e.bytes == file_len);
                if unchanged {
                    skipped_unchanged_open += 1;
                    ledger.insert(
                        p.name.clone(),
                        PublishedEntry {
                            sha256: sha256.clone(),
                            bytes: file_len,
                            sealed: p.sealed,
                        },
                    );
                } else {
                    pending_uploads.push((
                        p.name.clone(),
                        sha256.clone(),
                        p.path.clone(),
                        0,
                        file_len,
                        !p.sealed,
                    ));
                }
                active_shards.push(DatasetShard {
                    name: p.name.clone(),
                    sha256,
                    bytes: file_len,
                    r2_key: format!("{project}/{}", p.name),
                });
            }
        }

        active_shards.sort_by(|a, b| a.name.cmp(&b.name));
        let manifest = DatasetManifest {
            project: project.to_string(),
            version: 1,
            updated_ms: now_ms,
            pii_scrubbed: true,
            scrub_policy: scrub_policy.to_string(),
            shards: active_shards,
        };
        manifest.validate_for_upload()?;

        let manifest_bytes = serde_json::to_vec(&manifest)
            .map_err(|e| format!("serialize dataset manifest: {e}"))?;
        let manifest_digest_raw: [u8; 32] = Sha256::digest(&manifest_bytes).into();
        let manifest_digest_hex = hex_encode_32(&manifest_digest_raw);
        let manifest_sha256 = std::str::from_utf8(&manifest_digest_hex).unwrap_or("");
        let dataset_hash_prefix = u64::from_le_bytes([
            manifest_digest_raw[0],
            manifest_digest_raw[1],
            manifest_digest_raw[2],
            manifest_digest_raw[3],
            manifest_digest_raw[4],
            manifest_digest_raw[5],
            manifest_digest_raw[6],
            manifest_digest_raw[7],
        ]);

        let wave_size = self.presign_wave_size.max(1);
        let total_pending = pending_uploads.len();
        let progress_done = std::sync::atomic::AtomicUsize::new(0);
        let stderr_progress = self.stderr_progress;

        let manifest_url = match &self.publisher.transport {
            DatasetTransport::Direct(r2) => {
                for wave in pending_uploads.chunks(wave_size) {
                    let mut put_jobs: Vec<(String, usize)> = Vec::new();
                    let mut wave_ledger_dirty = false;
                    for (local_idx, (name, sha, _path, _offset, len, overwrite)) in
                        wave.iter().enumerate()
                    {
                        let r2_key = format!("{project}/{name}");
                        if r2.head_object_matches(&self.publisher.agent, &r2_key, *len) {
                            deduped_via_head += 1;
                            ledger.insert(
                                name.clone(),
                                PublishedEntry {
                                    sha256: sha.clone(),
                                    bytes: *len,
                                    sealed: !*overwrite,
                                },
                            );
                            wave_ledger_dirty = true;
                            let done = progress_done
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                + 1;
                            if stderr_progress {
                                eprintln!(
                                    "[watt-client] deduped chunk {done}/{total_pending} ({name}, {})",
                                    format_bytes_human(*len)
                                );
                            }
                        } else {
                            let url = r2.presign_url("PUT", &r2_key, 900);
                            put_jobs.push((url, local_idx));
                        }
                    }
                    let job_refs: Vec<(&str, &str, &str, &Path, u64, u64)> = put_jobs
                        .iter()
                        .map(|(url, local_idx)| {
                            let (name, _sha, path, off, len, _overwrite) = &wave[*local_idx];
                            (
                                url.as_str(),
                                name.as_str(),
                                "application/octet-stream",
                                path.as_path(),
                                *off,
                                *len,
                            )
                        })
                        .collect();
                    let (ok_jobs, wave_err) = self.publisher.put_file_batch_concurrent_tracked(
                        &job_refs,
                        |job_idx| {
                            let done = progress_done
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                + 1;
                            if stderr_progress {
                                let (_, key, _, _, _, len) = job_refs[job_idx];
                                eprintln!(
                                    "[watt-client] uploaded chunk {done}/{total_pending} ({key}, {})",
                                    format_bytes_human(len)
                                );
                            }
                        },
                    );
                    for job_idx in ok_jobs {
                        let (_, local_idx) = &put_jobs[job_idx];
                        let (name, sha, _path, _off, len, overwrite) = &wave[*local_idx];
                        ledger.insert(
                            name.clone(),
                            PublishedEntry {
                                sha256: sha.clone(),
                                bytes: *len,
                                sealed: !*overwrite,
                            },
                        );
                        uploaded += 1;
                        wave_ledger_dirty = true;
                    }
                    if wave_ledger_dirty {
                        self.save_ledger(&ledger)?;
                    }
                    if let Some(err) = wave_err {
                        return Err(err);
                    }
                }
                let manifest_key = format!("{project}/manifest.json");
                r2.put_object(&self.publisher.agent, &manifest_key, &manifest_bytes)?;
                if stderr_progress {
                    eprintln!(
                        "[watt-client] uploaded manifest.json ({} shards)",
                        manifest.shards.len()
                    );
                }
                format!("r2://{project}/manifest.json")
            }
            DatasetTransport::WattPresign {
                presign_url,
                auth_header,
            } => {
                // 1. Presign & upload shard chunks in small waves so X-Amz-Expires=600 stays fresh
                //    and `published.json` is atomically checkpointed after every wave.
                for wave in pending_uploads.chunks(wave_size) {
                    let mut req_objs = Vec::with_capacity(wave.len());
                    for (name, sha, _path, _off, len, overwrite) in wave {
                        req_objs.push(PresignObjectReq {
                            key: name,
                            sha256: sha,
                            bytes: *len,
                            content_type: "application/octet-stream",
                            overwrite: *overwrite,
                        });
                    }
                    let resp = self.publisher.request_presign(
                        presign_url,
                        auth_header,
                        project,
                        &req_objs,
                    )?;
                    let mut shard_jobs: Vec<(&str, &str, &str, &Path, u64, u64)> = Vec::new();
                    let mut job_local_indices: Vec<usize> = Vec::new();
                    let mut wave_ledger_dirty = false;
                    for obj in &resp.objects {
                        let local_idx = wave
                            .iter()
                            .position(|(n, _, _, _, _, _)| n == &obj.key)
                            .ok_or_else(|| format!("presign returned unknown key `{}`", obj.key))?;
                        let (name, sha, path, offset, len, overwrite) = &wave[local_idx];
                        if obj.status == "exists" {
                            deduped_via_head += 1;
                            ledger.insert(
                                name.clone(),
                                PublishedEntry {
                                    sha256: sha.clone(),
                                    bytes: *len,
                                    sealed: !*overwrite,
                                },
                            );
                            wave_ledger_dirty = true;
                            let done = progress_done
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                + 1;
                            if stderr_progress {
                                eprintln!(
                                    "[watt-client] deduped chunk {done}/{total_pending} ({name}, {})",
                                    format_bytes_human(*len)
                                );
                            }
                        } else if obj.status == "upload" {
                            let url = obj.put_url.as_deref().ok_or_else(|| {
                                format!(
                                    "presign returned status=upload for `{}` without put_url",
                                    obj.key
                                )
                            })?;
                            shard_jobs.push((
                                url,
                                obj.key.as_str(),
                                "application/octet-stream",
                                path.as_path(),
                                *offset,
                                *len,
                            ));
                            job_local_indices.push(local_idx);
                        } else {
                            return Err(format!(
                                "presign returned unexpected status `{}` for `{}`",
                                obj.status, obj.key
                            ));
                        }
                    }
                    let (ok_jobs, wave_err) = self.publisher.put_file_batch_concurrent_tracked(
                        &shard_jobs,
                        |job_idx| {
                            let done = progress_done
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                                + 1;
                            if stderr_progress {
                                let (_, key, _, _, _, len) = shard_jobs[job_idx];
                                eprintln!(
                                    "[watt-client] uploaded chunk {done}/{total_pending} ({key}, {})",
                                    format_bytes_human(len)
                                );
                            }
                        },
                    );
                    for job_idx in ok_jobs {
                        let local_idx = job_local_indices[job_idx];
                        let (name, sha, _path, _off, len, overwrite) = &wave[local_idx];
                        ledger.insert(
                            name.clone(),
                            PublishedEntry {
                                sha256: sha.clone(),
                                bytes: *len,
                                sealed: !*overwrite,
                            },
                        );
                        uploaded += 1;
                        wave_ledger_dirty = true;
                    }
                    if wave_ledger_dirty {
                        self.save_ledger(&ledger)?;
                    }
                    if let Some(err) = wave_err {
                        return Err(err);
                    }
                }

                // 2. Presign & upload `manifest.json` FRESH after all shard waves succeed!
                let manifest_req = [PresignObjectReq {
                    key: "manifest.json",
                    sha256: manifest_sha256,
                    bytes: manifest_bytes.len() as u64,
                    content_type: "application/json",
                    overwrite: true,
                }];
                let m_resp = self.publisher.request_presign(
                    presign_url,
                    auth_header,
                    project,
                    &manifest_req,
                )?;
                let mut manifest_put_url: Option<&str> = None;
                for obj in &m_resp.objects {
                    if obj.key == "manifest.json" && obj.status == "upload" {
                        let url = obj.put_url.as_deref().ok_or_else(|| {
                            "presign returned status=upload for manifest.json without put_url"
                                .to_string()
                        })?;
                        manifest_put_url = Some(url);
                    }
                }
                if let Some(murl) = manifest_put_url {
                    self.publisher.put_presigned_url(
                        murl,
                        "manifest.json",
                        "application/json",
                        &manifest_bytes,
                    )?;
                    if stderr_progress {
                        eprintln!(
                            "[watt-client] uploaded manifest.json ({} shards)",
                            manifest.shards.len()
                        );
                    }
                }
                m_resp
                    .manifest_url
                    .unwrap_or_else(|| format!("r2://{project}/manifest.json"))
            }
        };

        self.save_ledger(&ledger)?;

        let total_shards = manifest.shards.len();
        Ok(IncrementalSyncReport {
            manifest_url,
            dataset_hash_prefix,
            skipped_sealed,
            skipped_unchanged_open,
            uploaded,
            deduped_via_head,
            total_shards,
            manifest,
        })
    }
}

/// Reassemble `<base>.part0000`, `<base>.part0001`, ... chunked shards from a **read-only**
/// `src_dir` (recursing into corpus subdirectories) into a **writable** `dst_dir` using
/// `O(1)`-RAM 64 KiB streaming + atomic rename, without modifying or deleting anything in `src_dir`.
///
/// Ideal for GPU sandboxes where `/datasets/<project>` is bind-mounted read-only.
/// Fails cleanly if any part index is missing (non-contiguous sequence from `0000`).
pub fn reassemble_chunked_shards_to(
    src_dir: impl AsRef<Path>,
    dst_dir: impl AsRef<Path>,
) -> std::io::Result<Vec<PathBuf>> {
    fn collect_parts_rel(
        root: &Path,
        dir: &Path,
        groups: &mut BTreeMap<PathBuf, Vec<(usize, PathBuf)>>,
    ) -> std::io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                collect_parts_rel(root, &path, groups)?;
                continue;
            }
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if let Some((base_name, part_str)) = name.rsplit_once(".part") {
                if !base_name.is_empty()
                    && part_str.len() == 4
                    && part_str.bytes().all(|b| b.is_ascii_digit())
                {
                    if let Ok(idx) = part_str.parse::<usize>() {
                        let rel_base = path
                            .with_file_name(base_name)
                            .strip_prefix(root)
                            .unwrap_or(&path)
                            .to_path_buf();
                        groups.entry(rel_base).or_default().push((idx, path));
                    }
                }
            }
        }
        Ok(())
    }

    let src_root = src_dir.as_ref();
    let dst_root = dst_dir.as_ref();
    let mut groups: BTreeMap<PathBuf, Vec<(usize, PathBuf)>> = BTreeMap::new();
    collect_parts_rel(src_root, src_root, &mut groups)?;

    let mut reassembled = Vec::with_capacity(groups.len());
    let mut buf = [0u8; 64 * 1024];
    for (rel_base, mut parts) in groups {
        parts.sort_by_key(|(idx, _)| *idx);
        for (expected, (got, _)) in parts.iter().enumerate() {
            if expected != *got {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "missing chunk part{:04} for {} (found part{:04})",
                        expected,
                        rel_base.display(),
                        got
                    ),
                ));
            }
        }
        let dst_path = dst_root.join(&rel_base);
        if let Some(parent) = dst_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp_path = unique_tmp_path(&dst_path, "reassemble");
        let write_res = (|| -> std::io::Result<()> {
            let mut out = File::create(&tmp_path)?;
            for (_, part_path) in &parts {
                let mut inp = File::open(part_path)?;
                loop {
                    let n = inp.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    out.write_all(&buf[..n])?;
                }
            }
            out.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        fs::rename(&tmp_path, &dst_path)?;
        reassembled.push(dst_path);
    }
    Ok(reassembled)
}

/// Reassemble `<base>.part0000`, `<base>.part0001`, ... chunked shards inside `dir`
/// (recursing into corpus subdirectories) back into `<base>` using `O(1)`-RAM 64 KiB streaming
/// + atomic rename, removing the `.partNNNN` files once reassembled.
///
/// Fails cleanly if any part index is missing (non-contiguous sequence from `0000`).
pub fn reassemble_chunked_shards(dir: impl AsRef<Path>) -> std::io::Result<Vec<PathBuf>> {
    fn collect_parts(
        dir: &Path,
        groups: &mut BTreeMap<PathBuf, Vec<(usize, PathBuf)>>,
    ) -> std::io::Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                collect_parts(&path, groups)?;
                continue;
            }
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if let Some((base_name, part_str)) = name.rsplit_once(".part") {
                if !base_name.is_empty()
                    && part_str.len() == 4
                    && part_str.bytes().all(|b| b.is_ascii_digit())
                {
                    if let Ok(idx) = part_str.parse::<usize>() {
                        let base_path = path.with_file_name(base_name);
                        groups.entry(base_path).or_default().push((idx, path));
                    }
                }
            }
        }
        Ok(())
    }

    let mut groups: BTreeMap<PathBuf, Vec<(usize, PathBuf)>> = BTreeMap::new();
    collect_parts(dir.as_ref(), &mut groups)?;

    let mut reassembled = Vec::with_capacity(groups.len());
    let mut buf = [0u8; 64 * 1024];
    for (base_path, mut parts) in groups {
        parts.sort_by_key(|(idx, _)| *idx);
        for (expected, (got, _)) in parts.iter().enumerate() {
            if expected != *got {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "missing chunk part{:04} for {} (found part{:04})",
                        expected,
                        base_path.display(),
                        got
                    ),
                ));
            }
        }
        let tmp_path = unique_tmp_path(&base_path, "reassemble");
        let write_res = (|| -> std::io::Result<()> {
            let mut out = File::create(&tmp_path)?;
            for (_, part_path) in &parts {
                let mut inp = File::open(part_path)?;
                loop {
                    let n = inp.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    out.write_all(&buf[..n])?;
                }
            }
            out.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        fs::rename(&tmp_path, &base_path)?;
        for (_, part_path) in parts {
            let _ = fs::remove_file(part_path);
        }
        reassembled.push(base_path);
    }
    Ok(reassembled)
}

/// First-class multi-corpus dataset composition builder (`v0.7.7`).
///
/// Composes multiple named corpora (e.g. historical sealed backfill + rolling live tape +
/// daily `WT02` shards with trailing lockbox holdout) with automatic `*lockbox*` hard-rejection,
/// producing a sorted `Vec<FilePartitionRef>` ready for [`IncrementalDataset::sync_file_partitions`].
#[derive(Debug, Clone, Default)]
pub struct DatasetCorpus {
    partitions: Vec<FilePartitionRef>,
}

impl DatasetCorpus {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            partitions: Vec::new(),
        }
    }

    fn prefixed_name(corpus_name: &str, file_name: &str) -> Result<String, String> {
        let clean = corpus_name.trim().trim_matches('/');
        let full = if clean.is_empty() {
            file_name.to_string()
        } else {
            format!("{clean}/{file_name}")
        };
        DatasetCache::validate_shard_name(&full)?;
        Ok(full)
    }

    /// Add one explicit file partition (hard-rejecting `*lockbox*` or unsafe names).
    pub fn add_file(
        mut self,
        name: impl Into<String>,
        path: impl Into<PathBuf>,
        sealed: bool,
    ) -> Result<Self, String> {
        let name = name.into();
        DatasetCache::validate_shard_name(&name)?;
        self.partitions.push(FilePartitionRef {
            name,
            path: path.into(),
            sealed,
        });
        Ok(self)
    }

    fn add_dir_with_seal(
        mut self,
        corpus_name: &str,
        dir: &Path,
        sealed: bool,
    ) -> Result<Self, String> {
        let rd = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
        let mut entries: Vec<(String, PathBuf)> = Vec::new();
        for entry in rd {
            let entry = entry.map_err(|e| format!("read_dir entry {}: {e}", dir.display()))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if fname.starts_with('.') || fname.ends_with(".tmp") {
                continue;
            }
            let full_name = Self::prefixed_name(corpus_name, fname)?;
            entries.push((full_name, path));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, path) in entries {
            self.partitions
                .push(FilePartitionRef { name, path, sealed });
        }
        Ok(self)
    }

    /// Add all regular files in `dir` under `corpus_name/` as **sealed** (immutable backfill)
    /// partitions, hard-rejecting any `*lockbox*` file or corpus name.
    pub fn add_sealed_dir(
        self,
        corpus_name: impl AsRef<str>,
        dir: impl AsRef<Path>,
    ) -> Result<Self, String> {
        self.add_dir_with_seal(corpus_name.as_ref(), dir.as_ref(), true)
    }

    /// Add all regular files in `dir` under `corpus_name/` as **open** (rolling/growing)
    /// partitions, hard-rejecting any `*lockbox*` file or corpus name.
    pub fn add_open_dir(
        self,
        corpus_name: impl AsRef<str>,
        dir: impl AsRef<Path>,
    ) -> Result<Self, String> {
        self.add_dir_with_seal(corpus_name.as_ref(), dir.as_ref(), false)
    }

    /// Add daily `WT02` shards from `dir` via [`Wt02Partitioner::train_val_partitions`],
    /// structurally holding out the trailing `lockbox_days` and sealing past UTC days.
    pub fn add_wt02_dir(
        mut self,
        corpus_name: impl AsRef<str>,
        dir: impl AsRef<Path>,
        lockbox_days: usize,
    ) -> Result<Self, String> {
        let parts = Wt02Partitioner::train_val_partitions(dir.as_ref(), lockbox_days)
            .map_err(|e| format!("partition wt02 dir {}: {e}", dir.as_ref().display()))?;
        for (pref, path) in parts {
            let full_name = Self::prefixed_name(corpus_name.as_ref(), &pref.name)?;
            self.partitions.push(FilePartitionRef {
                name: full_name,
                path,
                sealed: pref.sealed,
            });
        }
        Ok(self)
    }

    /// Finalize into a deterministically sorted `Vec<FilePartitionRef>` ready for
    /// [`IncrementalDataset::sync_file_partitions`].
    #[must_use]
    pub fn build(mut self) -> Vec<FilePartitionRef> {
        self.partitions.sort_by(|a, b| a.name.cmp(&b.name));
        self.partitions
    }
}

/// Lazy daily `WT02` shard partitioner for [`IncrementalDataset`] (`v0.7.4`).
///
/// Structurally holds out the trailing `lockbox_days` shards locally (via
/// `watt_rl_sdk::tape::split_train_val_and_lockbox_shards`) and marks every past UTC day
/// (`YYYYMMDD < today`) as [`PartitionRef::sealed`] without reading or compressing any file.
pub struct Wt02Partitioner;

impl Wt02Partitioner {
    /// Build a lazy `(PartitionRef, PathBuf)` list for all train+val daily `.wt02` / `.wt02.zst`
    /// shards in `dir`, holding out the trailing `lockbox_days` shards and sealing every past day
    /// relative to the current UTC clock.
    pub fn train_val_partitions(
        dir: impl AsRef<Path>,
        lockbox_days: usize,
    ) -> std::io::Result<Vec<(PartitionRef, PathBuf)>> {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);
        Self::train_val_partitions_at(dir, lockbox_days, now_ms)
    }

    /// Deterministic version of [`Self::train_val_partitions`] taking an explicit UTC `now_ms`.
    pub fn train_val_partitions_at(
        dir: impl AsRef<Path>,
        lockbox_days: usize,
        now_ms: i64,
    ) -> std::io::Result<Vec<(PartitionRef, PathBuf)>> {
        let (train_val, _lockbox) =
            watt_rl_sdk::tape::split_train_val_and_lockbox_shards(dir, lockbox_days)?;
        let today_bytes = watt_rl_sdk::tape::yyyymmdd_from_ts_ms(now_ms);
        let today = std::str::from_utf8(&today_bytes).unwrap_or("99999999");

        let mut out = Vec::with_capacity(train_val.len());
        for path in train_val {
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let prefix = name.get(..8).unwrap_or("");
            let is_valid_day = prefix.len() == 8 && prefix.bytes().all(|b| b.is_ascii_digit());
            let sealed = is_valid_day && prefix < today;
            let pref = if sealed {
                PartitionRef::sealed(name)
            } else {
                PartitionRef::open(name)
            };
            out.push((pref, path));
        }
        Ok(out)
    }
}

fn load_r2_env_file(custom_path: Option<&Path>) -> Vec<(String, String)> {
    let path = match custom_path {
        Some(p) => p.to_path_buf(),
        None => {
            let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) else {
                return Vec::new();
            };
            PathBuf::from(home)
                .join(".config")
                .join("watt")
                .join("r2.env")
        }
    };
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
        let got = hex::encode(Sha256::digest(bytes));
        if !got.eq_ignore_ascii_case(expected_sha256) {
            return Err(format!(
                "sha256 mismatch: expected {expected_sha256}, got {got}"
            ));
        }
        let blobs = self.root.join("blobs");
        fs::create_dir_all(&blobs).map_err(|e| format!("mkdir blobs: {e}"))?;
        let dst = blobs.join(expected_sha256);
        // Collision-free temp path across concurrent processes and threads so parallel GPU jobs
        // sharing one R2 shard cache never race on the same `.part` file.
        let tmp = unique_tmp_path(&dst, "part");
        if let Err(e) = fs::write(&tmp, bytes) {
            let _ = fs::remove_file(&tmp);
            return Err(format!("write shard: {e}"));
        }
        if let Err(e) = fs::rename(&tmp, &dst) {
            let _ = fs::remove_file(&tmp);
            // Content-addressed: if another writer beat us to the exact same sha256 blob, succeed!
            if !dst.exists() {
                return Err(format!("rename shard: {e}"));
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

    /// Compute SHA-256 hex digest of a local file using a streaming 64 KiB stack buffer
    /// (zero full-file heap allocation).
    pub fn sha256_file(path: &Path) -> Result<String, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = f
                .read(&mut buf)
                .map_err(|e| format!("read {}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let digest: [u8; 32] = hasher.finalize().into();
        let hex_buf = hex_encode_32(&digest);
        Ok(std::str::from_utf8(&hex_buf).unwrap_or("").to_string())
    }
}

#[inline]
fn hmac_sha256_stack(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(key).expect("hmac accepts any key size");
    mac.update(data);
    mac.finalize().into_bytes().into()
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

#[inline]
fn hex_encode_32(bytes: &[u8; 32]) -> [u8; 64] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 64];
    for i in 0..32 {
        let b = bytes[i];
        out[i * 2] = HEX[(b >> 4) as usize];
        out[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    out
}

#[inline]
/// Canonical (sorted, encoded) `ListObjectsV2` query: `continuation-token`, `list-type=2`,
/// `prefix`.
fn list_query(prefix: &str, continuation: Option<&str>) -> String {
    let mut qs = String::with_capacity(48 + prefix.len() + continuation.map_or(0, str::len));
    if let Some(t) = continuation {
        qs.push_str("continuation-token=");
        push_pct_encoded(&mut qs, t);
        qs.push('&');
    }
    qs.push_str("list-type=2&prefix=");
    push_pct_encoded(&mut qs, prefix);
    qs
}

fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

fn xml_tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)? + start;
    Some(&xml[start..end])
}

/// Parse a `ListObjectsV2` XML body into `(key, size)` pairs and the next continuation token.
fn parse_list_objects_v2(xml: &str) -> Result<ObjectListing, String> {
    if !xml.contains("<ListBucketResult") {
        return Err(format!(
            "R2 list: unexpected response: {}",
            xml.chars().take(200).collect::<String>()
        ));
    }
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(i) = rest.find("<Contents>") {
        let after = &rest[i + "<Contents>".len()..];
        let end = after
            .find("</Contents>")
            .ok_or_else(|| "R2 list: unterminated <Contents>".to_string())?;
        let item = &after[..end];
        let key =
            xml_tag(item, "Key").ok_or_else(|| "R2 list: <Contents> without <Key>".to_string())?;
        let size = xml_tag(item, "Size")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        out.push((xml_unescape(key), size));
        rest = &after[end..];
    }
    let truncated = xml_tag(xml, "IsTruncated").is_some_and(|v| v.trim() == "true");
    let next = if truncated {
        xml_tag(xml, "NextContinuationToken").map(xml_unescape)
    } else {
        None
    };
    Ok((out, next))
}

fn push_pct_encoded(out: &mut String, s: &str) {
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
    let date = [
        b'0' + ((y / 1000) % 10) as u8,
        b'0' + ((y / 100) % 10) as u8,
        b'0' + ((y / 10) % 10) as u8,
        b'0' + (y % 10) as u8,
        b'0' + (m / 10),
        b'0' + (m % 10),
        b'0' + (d / 10),
        b'0' + (d % 10),
    ];
    let full = [
        date[0],
        date[1],
        date[2],
        date[3],
        date[4],
        date[5],
        date[6],
        date[7],
        b'T',
        b'0' + (hh / 10),
        b'0' + (hh % 10),
        b'0' + (mm / 10),
        b'0' + (mm % 10),
        b'0' + (ss / 10),
        b'0' + (ss % 10),
        b'Z',
    ];
    (date, full)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_objects_v2_query_and_xml_parse() {
        assert_eq!(
            list_query("watt-ledger/", None),
            "list-type=2&prefix=watt-ledger%2F"
        );
        assert_eq!(
            list_query("a b", Some("tok/=")),
            "continuation-token=tok%2F%3D&list-type=2&prefix=a%20b"
        );
        let xml = "<?xml version=\"1.0\"?><ListBucketResult><Name>b</Name><IsTruncated>true</IsTruncated>\
<Contents><Key>watt-ledger/asg&amp;x.jsonl</Key><Size>42</Size></Contents>\
<Contents><Key>watt-ledger/quant.jsonl</Key><LastModified>x</LastModified><Size>7</Size></Contents>\
<NextContinuationToken>abc&amp;d</NextContinuationToken></ListBucketResult>";
        let (items, next) = parse_list_objects_v2(xml).unwrap();
        assert_eq!(
            items,
            vec![
                ("watt-ledger/asg&x.jsonl".to_string(), 42),
                ("watt-ledger/quant.jsonl".to_string(), 7)
            ]
        );
        assert_eq!(next.as_deref(), Some("abc&d"));
        let (_, done) = parse_list_objects_v2(
            "<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>",
        )
        .unwrap();
        assert_eq!(done, None);
        assert!(parse_list_objects_v2("<Error><Code>AccessDenied</Code></Error>").is_err());

        let cfg = R2Config {
            endpoint: "https://acct.r2.cloudflarestorage.com".into(),
            bucket: "watt".into(),
            access_key_id: "AK".into(),
            secret_access_key: "SK".into(),
        };
        let url = cfg.presign("GET", None, &list_query("watt-ledger/", None), 300);
        assert!(
            url.starts_with("https://acct.r2.cloudflarestorage.com/watt?X-Amz-Algorithm="),
            "{url}"
        );
        assert!(url.contains(
            "&X-Amz-SignedHeaders=host&list-type=2&prefix=watt-ledger%2F&X-Amz-Signature="
        ));
        let obj = cfg.presign_url("GET", "/k/v.bin", 300);
        assert!(
            obj.starts_with("https://acct.r2.cloudflarestorage.com/watt/k/v.bin?X-Amz-Algorithm=")
        );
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

    #[test]
    fn r2_config_parses_env_file_and_publisher_dedups_via_head() {
        let env_path = std::env::temp_dir().join(format!("watt_r2_env_{}.env", std::process::id()));
        fs::write(
            &env_path,
            "# R2 creds\nexport WATT_R2_ENDPOINT=\"https://acct.r2.cloudflarestorage.com/\"\nWATT_R2_BUCKET='watt-rl-datasets'\nWATT_R2_ACCESS_KEY_ID=AKIA123\nWATT_R2_SECRET_ACCESS_KEY=SEC456\n",
        )
        .unwrap();
        let parsed = load_r2_env_file(Some(&env_path));
        assert_eq!(parsed.len(), 4);
        assert_eq!(
            parsed
                .iter()
                .find(|(k, _)| k == "WATT_R2_BUCKET")
                .map(|(_, v)| v.as_str()),
            Some("watt-rl-datasets")
        );
        let _ = fs::remove_file(&env_path);

        // Verify HEAD dedup skips PUT on matching Content-Length
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(2) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 2048];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&req_bytes);
                let first = req.lines().next().unwrap_or("");
                if first.starts_with("HEAD ") {
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 5\r\n\r\n",
                    );
                } else if first.starts_with("PUT ") {
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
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
        let pubr = R2Publisher::new(r2);
        let rep = pubr
            .publish_shards("worth", "no-pii-v1", &[("20261201.wt02", b"hello")])
            .expect("publish deduped");
        assert_eq!(rep.shards_deduped, 1);
        assert_eq!(rep.shards_uploaded, 0);
        assert_eq!(rep.manifest_url, "r2://worth/manifest.json");
        let _ = srv.join();
    }

    #[test]
    fn incremental_dataset_skips_sealed_partitions_with_zero_io_or_network() {
        use std::io::Write;
        use std::net::TcpListener;
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let req_count = Arc::new(AtomicUsize::new(0));
        let req_srv = Arc::clone(&req_count);

        // Run 1: HEAD+PUT (day1) + HEAD+PUT (day2) + PUT (manifest) = 5 reqs
        // Run 2: day1 sealed (0 reqs!) + HEAD+PUT (day2 updated) + PUT (manifest) = 3 reqs
        // Total = 8 reqs
        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(8) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 2048];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                req_srv.fetch_add(1, Ordering::Relaxed);
                let req = String::from_utf8_lossy(&req_bytes);
                let first = req.lines().next().unwrap_or("");
                if first.starts_with("HEAD ") {
                    let _ = s.write_all(
                        b"HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                } else {
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                }
            }
        });

        let dir = std::env::temp_dir().join(format!("watt_inc_ds_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let pubr = R2Publisher::new(R2Config {
            endpoint: format!("http://{addr}"),
            bucket: "watt-rl-datasets".into(),
            access_key_id: "AKIA".into(),
            secret_access_key: "SEC".into(),
        });
        let inc = IncrementalDataset::open(&dir, pubr).unwrap();

        // Guard: *lockbox* rejected before reading
        assert!(inc
            .sync_partitions(
                "quant",
                "no-pii-v1",
                &[PartitionRef::sealed("20261201_lockbox.qtap.zst")],
                |_| unreachable!("must reject lockbox before reading"),
            )
            .is_err());

        // Run 1: upload 1 sealed + 1 open partition
        let parts = [
            PartitionRef::sealed("20261130.qtap.zst"),
            PartitionRef::open("20261201.qtap.zst"),
        ];
        let mut read_day1 = 0usize;
        let r1 = inc
            .sync_partitions("quant", "no-pii-v1", &parts, |name| {
                if name == "20261130.qtap.zst" {
                    read_day1 += 1;
                    Ok(b"day1-sealed-bytes".to_vec())
                } else {
                    Ok(b"day2-v1".to_vec())
                }
            })
            .expect("run 1");
        assert_eq!(read_day1, 1);
        assert_eq!(r1.skipped_sealed, 0);
        assert_eq!(r1.uploaded, 2);
        assert_eq!(r1.total_shards, 2);
        assert_eq!(req_count.load(Ordering::Relaxed), 5);

        // Run 2: day1 is sealed -> MUST NOT call read_bytes_fn or send HEAD/PUT!
        let r2 = inc
            .sync_partitions("quant", "no-pii-v1", &parts, |name| {
                if name == "20261130.qtap.zst" {
                    panic!("sealed partition must never be re-read!");
                }
                Ok(b"day2-v2-grown".to_vec())
            })
            .expect("run 2");
        assert_eq!(r2.skipped_sealed, 1);
        assert_eq!(r2.uploaded, 1);
        assert_eq!(r2.total_shards, 2);
        assert_eq!(r2.manifest.shards[0].name, "20261130.qtap.zst");
        assert_eq!(r2.manifest.shards[1].name, "20261201.qtap.zst");
        assert_eq!(req_count.load(Ordering::Relaxed), 8);

        let _ = srv.join();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn keyless_presign_publisher_and_incremental_dataset_honor_wire_contract() {
        use std::io::Write;
        use std::net::TcpListener;
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let presign_calls = Arc::new(AtomicUsize::new(0));
        let put_calls = Arc::new(AtomicUsize::new(0));
        let ps_srv = Arc::clone(&presign_calls);
        let put_srv = Arc::clone(&put_calls);
        let base_srv = base.clone();

        // Expected HTTP requests:
        // Test A (publish_shards with 2 shards: s1=exists, s2=upload, manifest=upload):
        //   1 POST /v1/datasets/presign + 1 PUT s2 + 1 PUT manifest.json = 3 reqs
        // Test B (IncrementalDataset Run 1: day1 sealed=upload, day2 open=upload, manifest=upload):
        //   1 POST /v1/datasets/presign + 3 PUTs = 4 reqs
        // Test C (IncrementalDataset Run 2: day1 sealed=skipped locally, day2 open grown=upload, manifest=upload):
        //   1 POST /v1/datasets/presign (ONLY day2 + manifest!) + 2 PUTs = 3 reqs
        // Total = 10 reqs
        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(10) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let he = header_end.unwrap_or(req_bytes.len());
                let hdr_str = String::from_utf8_lossy(&req_bytes[..he]);
                let first = hdr_str.lines().next().unwrap_or("");
                let body_bytes = &req_bytes[he..];

                if first.starts_with("POST /v1/datasets/presign") {
                    assert!(
                        hdr_str.contains("Bearer watt_test_key"),
                        "missing Bearer auth header"
                    );
                    let call_idx = ps_srv.fetch_add(1, Ordering::Relaxed);
                    let req_json: serde_json::Value =
                        serde_json::from_slice(body_bytes).expect("valid presign JSON");
                    let project = req_json["project"].as_str().unwrap();
                    let objs = req_json["objects"].as_array().unwrap();

                    // Verify manifest.json always has overwrite=true
                    let man = objs
                        .iter()
                        .find(|o| o["key"] == "manifest.json")
                        .expect("manifest.json in presign batch");
                    assert_eq!(man["overwrite"], true);
                    assert_eq!(man["content_type"], "application/json");

                    // In Test C (call_idx == 2), sealed day1 MUST NOT be in the presign request!
                    if call_idx == 2 {
                        assert!(
                            !objs.iter().any(|o| o["key"] == "20261130.wt02"),
                            "sealed partition must not appear in presign request"
                        );
                    }

                    let mut resp_objs = Vec::new();
                    for o in objs {
                        let key = o["key"].as_str().unwrap();
                        if call_idx == 0 && key == "20261129.wt02" {
                            resp_objs.push(serde_json::json!({
                                "key": key,
                                "status": "exists",
                                "put_url": serde_json::Value::Null
                            }));
                        } else {
                            resp_objs.push(serde_json::json!({
                                "key": key,
                                "status": "upload",
                                "put_url": format!("{base_srv}/r2-put/{project}/{key}")
                            }));
                        }
                    }
                    let resp_body = serde_json::json!({
                        "project": project,
                        "manifest_url": format!("r2://{project}/manifest.json"),
                        "expires_in_secs": 600,
                        "objects": resp_objs
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if first.starts_with("PUT /r2-put/") {
                    put_srv.fetch_add(1, Ordering::Relaxed);
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                }
            }
        });

        let pubr = R2Publisher::from_watt(&base, "watt_test_key");
        assert!(pubr.is_keyless());

        // Guard: *lockbox* rejected locally BEFORE any HTTP call!
        assert!(pubr
            .publish_shards("shreddys", "no-pii-v1", &[("lockbox.wt02", b"secret")])
            .is_err());
        assert_eq!(presign_calls.load(Ordering::Relaxed), 0);

        // Test A: keyless publish_shards (1 exists -> skipped, 1 upload -> PUT, manifest -> PUT)
        let rep = pubr
            .publish_shards(
                "shreddys",
                "no-pii-v1",
                &[
                    ("20261129.wt02", b"already-in-r2"),
                    ("20261201.wt02", b"brand-new-shard"),
                ],
            )
            .expect("keyless publish_shards");
        assert_eq!(rep.shards_deduped, 1);
        assert_eq!(rep.shards_uploaded, 1);
        assert_eq!(rep.manifest_url, "r2://shreddys/manifest.json");
        assert_eq!(presign_calls.load(Ordering::Relaxed), 1);
        assert_eq!(put_calls.load(Ordering::Relaxed), 2); // 1 shard + 1 manifest.json

        // Test B & C: keyless IncrementalDataset skips sealed partitions completely
        let dir = std::env::temp_dir().join(format!("watt_inc_keyless_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let inc = IncrementalDataset::open(&dir, pubr).unwrap();
        let parts = [
            PartitionRef::sealed("20261130.wt02"),
            PartitionRef::open("20261201.wt02"),
        ];
        let r1 = inc
            .sync_partitions("shreddys", "no-pii-v1", &parts, |name| {
                Ok(format!("v1-{name}").into_bytes())
            })
            .expect("keyless inc run 1");
        assert_eq!(r1.uploaded, 2);
        assert_eq!(r1.skipped_sealed, 0);

        let r2 = inc
            .sync_partitions("shreddys", "no-pii-v1", &parts, |name| {
                if name == "20261130.wt02" {
                    panic!("sealed partition must not be read in keyless mode!");
                }
                Ok(b"v2-grown-open-shard".to_vec())
            })
            .expect("keyless inc run 2");
        assert_eq!(r2.skipped_sealed, 1);
        assert_eq!(r2.uploaded, 1);
        assert_eq!(r2.total_shards, 2);
        assert_eq!(presign_calls.load(Ordering::Relaxed), 3);
        assert_eq!(put_calls.load(Ordering::Relaxed), 7); // 2 + 3 + 2

        let _ = srv.join();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v074_presign_auto_chunks_256_retries_500_surfaces_4xx_and_validates_ledger_and_partitioner()
    {
        use std::io::Write;
        use std::net::TcpListener;
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        // 1. IncrementalDataset::open rejects an existing directory at `ledger.json`
        let dir = std::env::temp_dir().join(format!("watt_v074_ds_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bad_ledger_dir = dir.join("r2-ledger.json");
        fs::create_dir_all(&bad_ledger_dir).unwrap();
        let dummy_pub = R2Publisher::from_watt("http://127.0.0.1:1", "k");
        let err = IncrementalDataset::open(&bad_ledger_dir, dummy_pub)
            .err()
            .expect("must reject existing directory at ledger.json");
        assert!(err.to_string().contains("existing directory"));

        // 2. Wt02Partitioner holds out lockbox_days and seals past UTC days without reading files
        let wt02_dir = dir.join("wt02");
        fs::create_dir_all(&wt02_dir).unwrap();
        for name in [
            "20261128.wt02",
            "20261129.wt02",
            "20261130.wt02",
            "20261201.wt02",
            "20261202.wt02",
        ] {
            fs::write(wt02_dir.join(name), b"dummy").unwrap();
        }
        // now_ms = 2026-12-01 UTC -> 20261202 held out as lockbox (1 day); 1128/1129/1130 sealed; 1201 open
        let now_20261201_ms = 1_796_083_200_000i64;
        let parts = Wt02Partitioner::train_val_partitions_at(&wt02_dir, 1, now_20261201_ms)
            .expect("partitioner");
        assert_eq!(parts.len(), 4);
        assert!(parts[0].0.sealed && parts[0].0.name == "20261128.wt02");
        assert!(parts[1].0.sealed && parts[1].0.name == "20261129.wt02");
        assert!(parts[2].0.sealed && parts[2].0.name == "20261130.wt02");
        assert!(!parts[3].0.sealed && parts[3].0.name == "20261201.wt02");

        // 3. Auto-chunking 260 shards (+ manifest = 261 objs -> 2 presign POSTs: 256 + 5) +
        //    transient 500 retry on first PUT + 400 error body surfacing!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let presign_batches = Arc::new(AtomicUsize::new(0));
        let retry_hits = Arc::new(AtomicUsize::new(0));
        let pb_srv = Arc::clone(&presign_batches);
        let rh_srv = Arc::clone(&retry_hits);
        let base_srv = base.clone();

        // Expected: 2 presign POSTs (256 + 5), 2 PUTs for shard_0 (first returns 500, second 200),
        // 1 PUT for manifest.json, and 1 failing POST returning 400 with custom JSON error body.
        // Total = 6 requests.
        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(6) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let he = header_end.unwrap_or(req_bytes.len());
                let hdr_str = String::from_utf8_lossy(&req_bytes[..he]);
                let first = hdr_str.lines().next().unwrap_or("");
                let body_bytes = &req_bytes[he..];

                if first.starts_with("POST /v1/datasets/presign") {
                    let req_json: serde_json::Value = serde_json::from_slice(body_bytes).unwrap();
                    let project = req_json["project"].as_str().unwrap();
                    if project == "bad-project" {
                        let err_body = r#"{"error":"project bad-project quota exceeded"}"#;
                        let resp = format!(
                            "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                            err_body.len(),
                            err_body
                        );
                        let _ = s.write_all(resp.as_bytes());
                        continue;
                    }
                    let objs = req_json["objects"].as_array().unwrap();
                    assert!(
                        objs.len() <= PRESIGN_MAX_BATCH,
                        "presign batch exceeded 256: {}",
                        objs.len()
                    );
                    pb_srv.fetch_add(1, Ordering::SeqCst);
                    let mut resp_objs = Vec::with_capacity(objs.len());
                    for o in objs {
                        let key = o["key"].as_str().unwrap();
                        if key == "shard_000.wt02" || key == "manifest.json" {
                            resp_objs.push(serde_json::json!({
                                "key": key,
                                "status": "upload",
                                "put_url": format!("{base_srv}/r2-put/{key}")
                            }));
                        } else {
                            resp_objs.push(serde_json::json!({
                                "key": key,
                                "status": "exists"
                            }));
                        }
                    }
                    let resp_body = serde_json::json!({
                        "project": project,
                        "manifest_url": format!("r2://{project}/manifest.json"),
                        "objects": resp_objs
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if first.starts_with("PUT /r2-put/shard_000.wt02") {
                    let hit = rh_srv.fetch_add(1, Ordering::SeqCst);
                    if hit == 0 {
                        let _ = s.write_all(
                            b"HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\nContent-Length: 14\r\n\r\ntransient-r2-5",
                        );
                    } else {
                        let _ = s.write_all(
                            b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                        );
                    }
                } else if first.starts_with("PUT /r2-put/manifest.json") {
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                }
            }
        });

        let pubr = R2Publisher::from_watt(&base, "watt_test_key").with_max_concurrency(4);
        let owned: Vec<(String, Vec<u8>)> = (0..260)
            .map(|i| {
                (
                    format!("shard_{i:03}.wt02"),
                    format!("payload-{i}").into_bytes(),
                )
            })
            .collect();
        let refs: Vec<(&str, &[u8])> = owned
            .iter()
            .map(|(n, b)| (n.as_str(), b.as_slice()))
            .collect();
        let rep = pubr
            .publish_shards("shreddys", "no-pii-v1", &refs)
            .expect("chunked + retried publish succeeds");
        assert_eq!(presign_batches.load(Ordering::SeqCst), 2);
        assert_eq!(retry_hits.load(Ordering::SeqCst), 2);
        assert_eq!(rep.shards_uploaded, 1);
        assert_eq!(rep.shards_deduped, 259);

        // Verify HTTP 400 response body is surfaced in error string!
        let err_400 = pubr
            .publish_shards("bad-project", "no-pii-v1", &[("a.wt02", b"123")])
            .unwrap_err();
        assert!(
            err_400.contains("HTTP 400") && err_400.contains("quota exceeded"),
            "expected HTTP 400 body surfaced, got: {err_400}"
        );

        let _ = srv.join();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v077_streaming_file_partitions_auto_chunk_reassemble_and_dataset_corpus() {
        use std::net::TcpListener;
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        let root = std::env::temp_dir().join(format!("watt_v077_large_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let bb_dir = root.join("blackbull");
        let live_dir = root.join("live");
        let wt02_dir = root.join("daily");
        let dl_dir = root.join("downloaded");
        let ledger_dir = root.join("ledger");
        fs::create_dir_all(&bb_dir).unwrap();
        fs::create_dir_all(&live_dir).unwrap();
        fs::create_dir_all(&wt02_dir).unwrap();
        fs::create_dir_all(&dl_dir).unwrap();

        // 1. DatasetCorpus hard-rejects *lockbox* files
        let bad_dir = root.join("bad_corpus");
        fs::create_dir_all(&bad_dir).unwrap();
        fs::write(bad_dir.join("20261201_lockbox.qtap.zst"), b"secret").unwrap();
        assert!(DatasetCorpus::new()
            .add_sealed_dir("bad", &bad_dir)
            .is_err());

        // 2. Build multi-corpus files: 2500B sealed file (will chunk into 1024+1024+452),
        //    1 open live file, and 2 daily wt02 files (1 held out as lockbox).
        let big_payload: Vec<u8> = (0..2500usize).map(|i| ((i * 31 + 7) % 251) as u8).collect();
        let big_path = bb_dir.join("big.qtap.zst");
        fs::write(&big_path, &big_payload).unwrap();
        let live_path = live_dir.join("today.qtap.zst");
        fs::write(&live_path, b"live-v1").unwrap();
        fs::write(wt02_dir.join("20250101.wt02"), b"old-day-wt02").unwrap();
        fs::write(wt02_dir.join("20250102.wt02"), b"lockbox-holdout-wt02").unwrap();

        let corpus = DatasetCorpus::new()
            .add_sealed_dir("blackbull", &bb_dir)
            .unwrap()
            .add_open_dir("live", &live_dir)
            .unwrap()
            .add_wt02_dir("daily", &wt02_dir, 1)
            .unwrap()
            .build();
        assert_eq!(corpus.len(), 3);
        assert_eq!(corpus[0].name, "blackbull/big.qtap.zst");
        assert!(corpus[0].sealed);
        assert_eq!(corpus[1].name, "daily/20250101.wt02");
        assert!(corpus[1].sealed);
        assert_eq!(corpus[2].name, "live/today.qtap.zst");
        assert!(!corpus[2].sealed);

        // 3. Mock keyless presign + R2 PUT server that saves uploaded bytes into `dl_dir`
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let presign_calls = Arc::new(AtomicUsize::new(0));
        let put_calls = Arc::new(AtomicUsize::new(0));
        let ps_srv = Arc::clone(&presign_calls);
        let put_srv = Arc::clone(&put_calls);
        let base_srv = base.clone();
        let dl_srv = dl_dir.clone();

        // Run 1: 1 shard-wave presign POST + 5 shard PUTs + 1 fresh manifest presign POST + 1 manifest PUT = 8
        // Run 2: 1 shard-wave presign POST (only live!) + 1 live PUT + 1 fresh manifest presign POST + 1 manifest PUT = 4
        // Total = 12 requests.
        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(12) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let he = header_end.unwrap_or(req_bytes.len());
                let hdr_str = String::from_utf8_lossy(&req_bytes[..he]);
                let first = hdr_str.lines().next().unwrap_or("");
                let body_bytes = &req_bytes[he..he + content_len.min(req_bytes.len() - he)];

                if first.starts_with("POST /v1/datasets/presign") {
                    ps_srv.fetch_add(1, Ordering::SeqCst);
                    let req_json: serde_json::Value = serde_json::from_slice(body_bytes).unwrap();
                    let project = req_json["project"].as_str().unwrap();
                    let objs = req_json["objects"].as_array().unwrap();
                    let mut resp_objs = Vec::with_capacity(objs.len());
                    for o in objs {
                        let key = o["key"].as_str().unwrap();
                        resp_objs.push(serde_json::json!({
                            "key": key,
                            "status": "upload",
                            "put_url": format!("{base_srv}/r2-put/{key}")
                        }));
                    }
                    let resp_body = serde_json::json!({
                        "project": project,
                        "manifest_url": format!("r2://{project}/manifest.json"),
                        "objects": resp_objs
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if let Some(rest) = first.strip_prefix("PUT /r2-put/") {
                    let key = rest.split_whitespace().next().unwrap_or("");
                    put_srv.fetch_add(1, Ordering::SeqCst);
                    let dest = dl_srv.join(key);
                    if let Some(parent) = dest.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    fs::write(&dest, body_bytes).unwrap();
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                }
            }
        });

        let pubr = R2Publisher::from_watt(&base, "watt_test_key").with_max_concurrency(4);
        let inc = IncrementalDataset::open(&ledger_dir, pubr)
            .unwrap()
            .with_max_chunk_bytes(1024);

        // Run 1: uploads 3 chunks of big.qtap.zst + 1 daily + 1 live = 5 shard uploads
        let r1 = inc
            .sync_file_partitions("quant", "no-pii-v1", &corpus)
            .expect("streaming sync run 1");
        assert_eq!(r1.uploaded, 5);
        assert_eq!(r1.skipped_sealed, 0);
        assert_eq!(r1.total_shards, 5);

        // Verify read-only-safe `reassemble_chunked_shards_to(src, dst)` leaves src untouched!
        let ro_out = root.join("reassembled_out");
        let ro_files = reassemble_chunked_shards_to(&dl_dir, &ro_out).expect("reassemble_to");
        assert_eq!(ro_files.len(), 1);
        assert_eq!(ro_files[0], ro_out.join("blackbull").join("big.qtap.zst"));
        assert_eq!(fs::read(&ro_files[0]).unwrap(), big_payload);
        assert!(
            dl_dir
                .join("blackbull")
                .join("big.qtap.zst.part0000")
                .exists(),
            "reassemble_chunked_shards_to must never mutate or delete src_dir"
        );

        // Verify in-place `reassemble_chunked_shards` reconstructs big.qtap.zst byte-for-byte & cleans up parts!
        let reassembled = reassemble_chunked_shards(&dl_dir).expect("reassemble");
        assert_eq!(reassembled.len(), 1);
        assert_eq!(
            reassembled[0],
            dl_dir.join("blackbull").join("big.qtap.zst")
        );
        assert_eq!(fs::read(&reassembled[0]).unwrap(), big_payload);
        assert!(!dl_dir
            .join("blackbull")
            .join("big.qtap.zst.part0000")
            .exists());

        // Run 2: remove sealed files from disk to prove 0 disk opens / 0 hashes / 0 PUTs for sealed chunks!
        fs::remove_file(&big_path).unwrap();
        fs::remove_file(wt02_dir.join("20250101.wt02")).unwrap();
        fs::write(&live_path, b"live-v2-grown").unwrap();

        let r2 = inc
            .sync_file_partitions("quant", "no-pii-v1", &corpus)
            .expect("streaming sync run 2");
        assert_eq!(r2.skipped_sealed, 4); // 3 chunks + 1 daily sealed skipped with 0 disk I/O!
        assert_eq!(r2.uploaded, 1); // only live/today.qtap.zst
        assert_eq!(r2.total_shards, 5);
        assert_eq!(presign_calls.load(Ordering::SeqCst), 4); // 2 shard waves + 2 fresh manifest presigns
        assert_eq!(put_calls.load(Ordering::SeqCst), 8); // 6 + 2

        // Verify reassemble_chunked_shards rejects missing chunk part0001
        let broken_dir = root.join("broken_parts");
        fs::create_dir_all(&broken_dir).unwrap();
        fs::write(broken_dir.join("foo.bin.part0000"), b"aaa").unwrap();
        fs::write(broken_dir.join("foo.bin.part0002"), b"ccc").unwrap();
        assert!(reassemble_chunked_shards(&broken_dir).is_err());

        let _ = srv.join();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn v078_wave_presign_fresh_manifest_and_partial_failure_ledger_checkpoint() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        let root = std::env::temp_dir().join(format!("watt_v078_wave_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let ledger_dir = root.join("ledger");
        fs::create_dir_all(&root).unwrap();

        // 5 sealed chunks via 1024-byte auto-chunking on a 5000-byte file
        let big_path = root.join("tape.qtap.zst");
        let big_payload: Vec<u8> = (0u8..=255).cycle().take(5000).collect();
        fs::write(&big_path, &big_payload).unwrap();
        let partitions = vec![FilePartitionRef::sealed("tape.qtap.zst", &big_path)];

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let events: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let fail_part3 = Arc::new(AtomicBool::new(true));
        let ev_srv = Arc::clone(&events);
        let fail_srv = Arc::clone(&fail_part3);
        let base_srv = base.clone();

        // Run 1 (wave_size=2, concurrency=1):
        //   Wave 1: presign [part0000, part0001] + PUT part0000 + PUT part0001 -> checkpoint! (3 reqs)
        //   Wave 2: presign [part0002, part0003] + PUT part0002 (ok) + PUT part0003 (400 fail!) -> checkpoint part0002! (3 reqs)
        // Run 2 (resume after partial failure):
        //   part0000..=part0002 skipped from published.json!
        //   Wave 1: presign [part0003, part0004] + PUT part0003 (ok) + PUT part0004 (ok) -> checkpoint! (3 reqs)
        //   Manifest: presign [manifest.json] + PUT manifest.json (2 reqs)
        // Total = 11 requests.
        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(11) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let he = header_end.unwrap_or(req_bytes.len());
                let hdr_str = String::from_utf8_lossy(&req_bytes[..he]);
                let first = hdr_str.lines().next().unwrap_or("");
                let body_bytes = &req_bytes[he..he + content_len.min(req_bytes.len() - he)];

                if first.starts_with("POST /v1/datasets/presign") {
                    let req_json: serde_json::Value = serde_json::from_slice(body_bytes).unwrap();
                    let project = req_json["project"].as_str().unwrap();
                    let objs = req_json["objects"].as_array().unwrap();
                    let keys: Vec<&str> = objs.iter().map(|o| o["key"].as_str().unwrap()).collect();
                    ev_srv
                        .lock()
                        .unwrap()
                        .push(format!("presign:{}", keys.join(",")));
                    let mut resp_objs = Vec::with_capacity(objs.len());
                    for key in keys {
                        resp_objs.push(serde_json::json!({
                            "key": key,
                            "status": "upload",
                            "put_url": format!("{base_srv}/r2-put/{key}")
                        }));
                    }
                    let resp_body = serde_json::json!({
                        "project": project,
                        "manifest_url": format!("r2://{project}/manifest.json"),
                        "objects": resp_objs
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if let Some(rest) = first.strip_prefix("PUT /r2-put/") {
                    let key = rest.split_whitespace().next().unwrap_or("");
                    if key.ends_with("part0003") && fail_srv.swap(false, Ordering::SeqCst) {
                        ev_srv.lock().unwrap().push(format!("put-fail:{key}"));
                        let _ = s.write_all(
                            b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 7\r\n\r\nexpired",
                        );
                    } else {
                        ev_srv.lock().unwrap().push(format!("put-ok:{key}"));
                        let _ = s.write_all(
                            b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                        );
                    }
                }
            }
        });

        let pubr = R2Publisher::from_watt(&base, "watt_test_key").with_max_concurrency(1);
        let inc = IncrementalDataset::open(&ledger_dir, pubr)
            .unwrap()
            .with_max_chunk_bytes(1024)
            .with_presign_wave_size(2)
            .with_stderr_progress(true);

        // Run 1 fails on part0003, but published.json MUST already checkpoint part0000..=part0002!
        let err = inc
            .sync_file_partitions("quant", "no-pii-v1", &partitions)
            .expect_err("part0003 should fail on run 1");
        assert!(err.contains("400"), "unexpected error: {err}");

        let ledger_after_partial = inc.load_ledger().unwrap();
        assert_eq!(ledger_after_partial.len(), 3);
        assert!(ledger_after_partial.contains_key("tape.qtap.zst.part0000"));
        assert!(ledger_after_partial.contains_key("tape.qtap.zst.part0001"));
        assert!(ledger_after_partial.contains_key("tape.qtap.zst.part0002"));
        assert!(!ledger_after_partial.contains_key("tape.qtap.zst.part0003"));
        assert!(!ledger_after_partial.contains_key("tape.qtap.zst.part0004"));

        // Run 2 resumes: skips part0000..=part0002, uploads only part0003 & part0004,
        // then presigns fresh manifest.json AFTER all shard PUTs finish!
        let r2 = inc
            .sync_file_partitions("quant", "no-pii-v1", &partitions)
            .expect("resume run 2 should succeed");
        assert_eq!(r2.skipped_sealed, 3);
        assert_eq!(r2.uploaded, 2);
        assert_eq!(r2.total_shards, 5);

        let _ = srv.join();
        let evs = events.lock().unwrap().clone();
        assert_eq!(
            evs,
            vec![
                "presign:tape.qtap.zst.part0000,tape.qtap.zst.part0001",
                "put-ok:tape.qtap.zst.part0000",
                "put-ok:tape.qtap.zst.part0001",
                "presign:tape.qtap.zst.part0002,tape.qtap.zst.part0003",
                "put-ok:tape.qtap.zst.part0002",
                "put-fail:tape.qtap.zst.part0003",
                "presign:tape.qtap.zst.part0003,tape.qtap.zst.part0004",
                "put-ok:tape.qtap.zst.part0003",
                "put-ok:tape.qtap.zst.part0004",
                "presign:manifest.json",
                "put-ok:manifest.json",
            ]
        );
        let _ = fs::remove_dir_all(&root);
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
}
