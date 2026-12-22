//! Cloudflare R2 (S3v4) presigning, retries, dataset manifests, and bounded local LRU cache.

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone)]
pub struct R2Config {
    pub endpoint: String,
    pub bucket: String,
    pub access_key_id: String,
    pub secret_access_key: String,
}

impl R2Config {
    /// Load `WATT_R2_*` from env, falling back to `~/.config/watt/r2.env`.
    pub fn from_env() -> Result<Self, String> {
        let file = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .ok()
            .map(|h| load_r2_env_file(&PathBuf::from(h).join(".config/watt/r2.env")))
            .unwrap_or_default();
        let get = |k: &str| {
            crate::auth::env_var(k)
                .or_else(|| file.iter().find(|(fk, _)| fk == k).map(|(_, v)| v.clone()))
                .ok_or_else(|| format!("missing R2 config `{k}` (not in env or r2.env)"))
        };
        Ok(Self {
            endpoint: get("WATT_R2_ENDPOINT")?.trim_end_matches('/').to_string(),
            bucket: get("WATT_R2_BUCKET")?,
            access_key_id: get("WATT_R2_ACCESS_KEY_ID")?,
            secret_access_key: get("WATT_R2_SECRET_ACCESS_KEY")?,
        })
    }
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
    pub fn presign_put_checksum(
        &self,
        object_key: &str,
        sha256_hex: &str,
        expires_secs: u64,
    ) -> Result<String, String> {
        let b64 = sha256_checksum_b64(sha256_hex)?;
        let cs = std::str::from_utf8(&b64).unwrap_or("");
        Ok(self.presign_at(
            "PUT",
            object_key,
            expires_secs,
            Some(cs),
            unix_now(),
            &mut |_| {},
        ))
    }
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
        let ds = std::str::from_utf8(&date_buf).unwrap_or("19700101");
        let amz = std::str::from_utf8(&full_buf).unwrap_or("19700101T000000Z");
        let host = self
            .endpoint
            .trim_start_matches("https://")
            .trim_start_matches("http://");
        let key = object_key
            .trim_start_matches('/')
            .split('/')
            .map(pct_encoded)
            .collect::<Vec<_>>()
            .join("/");
        let exp = expires_secs.clamp(60, 86_400);
        let hdrs = if checksum.is_some() {
            "host;x-amz-checksum-sha256"
        } else {
            "host"
        };
        let ak = pct_encoded(&self.access_key_id);
        let sh = pct_encoded(hdrs);
        let qs = format!("X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential={ak}%2F{ds}%2Fauto%2Fs3%2Faws4_request&X-Amz-Date={amz}&X-Amz-Expires={exp}&X-Amz-SignedHeaders={sh}");
        let ex = checksum.map_or_else(String::new, |c| format!("\nx-amz-checksum-sha256:{c}"));
        let b = &self.bucket;
        let canon =
            format!("{method}\n/{b}/{key}\n{qs}\nhost:{host}{ex}\n\n{hdrs}\nUNSIGNED-PAYLOAD");
        canonical(canon.as_bytes());
        let rh = hex::encode(Sha256::digest(canon.as_bytes()));
        let sts = format!("AWS4-HMAC-SHA256\n{amz}\n{ds}/auto/s3/aws4_request\n{rh}");
        let sig = hex::encode(sign_v4_stack(
            &self.secret_access_key,
            ds.as_bytes(),
            b"auto",
            b"s3",
            sts.as_bytes(),
        ));
        format!("{}/{b}/{key}?{qs}&X-Amz-Signature={sig}", self.endpoint)
    }
    pub fn put_object(&self, agent: &ureq::Agent, key: &str, bytes: &[u8]) -> Result<(), String> {
        let url = self.presign_url("PUT", key, 900);
        put_bytes_with_retry(
            agent,
            &url,
            &format!("R2 PUT {key}"),
            "application/octet-stream",
            &[],
            bytes,
        )
    }
    pub fn head_object_matches(&self, agent: &ureq::Agent, key: &str, expected_bytes: u64) -> bool {
        let url = self.presign_url("HEAD", key, 300);
        agent.head(&url).call().ok().is_some_and(|r| {
            r.header("Content-Length")
                .and_then(|s| s.trim().parse().ok())
                == Some(expected_bytes)
        })
    }
}

pub(crate) fn is_transient_status(code: u16) -> bool {
    code == 429 || (500..600).contains(&code)
}

pub(crate) fn with_retry<T>(
    ctx: &str,
    backoff_ms: &[u64],
    mut send: impl FnMut() -> Result<Result<T, ureq::Error>, String>,
) -> Result<T, String> {
    for attempt in 0..=backoff_ms.len() {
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
    }
    unreachable!()
}

pub(crate) fn put_bytes_with_retry(
    agent: &ureq::Agent,
    url: &str,
    ctx: &str,
    content_type: &str,
    headers: &[(&str, &str)],
    bytes: &[u8],
) -> Result<(), String> {
    with_retry(ctx, &[200, 600, 1500], || {
        let req = headers.iter().fold(
            agent.put(url).set("Content-Type", content_type),
            |r, (k, v)| r.set(k, v),
        );
        Ok(req.send_bytes(bytes).map(drop))
    })
}

pub(crate) fn manifest_digest(bytes: &[u8]) -> (String, u64) {
    let raw: [u8; 32] = Sha256::digest(bytes).into();
    let prefix = u64::from_le_bytes(raw[..8].try_into().expect("8 bytes"));
    (hex::encode(raw), prefix)
}

fn load_r2_env_file(path: &Path) -> Vec<(String, String)> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| {
            let t = line.trim();
            if t.is_empty() || t.starts_with('#') {
                return None;
            }
            let (k, v) = t
                .strip_prefix("export ")
                .unwrap_or(t)
                .trim()
                .split_once('=')?;
            let (key, mut val) = (k.trim(), v.trim());
            if val.len() >= 2
                && ((val.starts_with('"') && val.ends_with('"'))
                    || (val.starts_with('\'') && val.ends_with('\'')))
            {
                val = &val[1..val.len() - 1];
            }
            (!key.is_empty() && !val.is_empty()).then(|| (key.to_string(), val.to_string()))
        })
        .collect()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetShard {
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
    pub r2_key: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_records: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_ts_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_ts_ms: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DatasetManifest {
    pub project: String,
    pub version: u32,
    pub updated_ms: i64,
    #[serde(default)]
    pub pii_scrubbed: bool,
    #[serde(default)]
    pub scrub_policy: String,
    pub shards: Vec<DatasetShard>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_from_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockbox_from_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockbox_version_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockbox_bucket: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockbox_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockbox_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockbox_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockbox_first_ts_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lockbox_last_ts_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_lockbox: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_entities: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_ms: Option<i64>,
}

impl DatasetManifest {
    pub fn validate_for_upload(&self) -> Result<(), String> {
        if !self.pii_scrubbed {
            return Err(format!(
                "refusing upload for `{}`: pii_scrubbed must be explicitly true before uploading to shared R2",
                self.project
            ));
        }
        self.shards
            .iter()
            .try_for_each(|s| DatasetCache::validate_shard_name(&s.name))
    }
}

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

    pub fn validate_shard_name(name: &str) -> Result<(), String> {
        let low = name.to_ascii_lowercase();
        let bad = name.is_empty()
            || low.contains("lockbox")
            || name.contains("..")
            || name.starts_with('/')
            || name.contains('\\');
        if bad {
            return Err(format!("refusing shard `{name}`: sealed lockbox or unsafe path is not allowed in shared datasets"));
        }
        Ok(())
    }

    #[must_use]
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    #[must_use]
    pub fn blob_path(&self, sha256: &str) -> PathBuf {
        self.root.join("blobs").join(sha256)
    }

    pub fn put_verified(&self, expected_sha256: &str, bytes: &[u8]) -> Result<PathBuf, String> {
        let got = crate::auth::sha256_hex(bytes);
        if !got.eq_ignore_ascii_case(expected_sha256) {
            return Err(format!(
                "sha256 mismatch: expected {expected_sha256}, got {got}"
            ));
        }
        let dst = self.blob_path(expected_sha256);
        if let Err(e) = crate::auth::atomic_write_bytes(&dst, bytes) {
            if !dst.exists() {
                return Err(format!("write shard: {e}"));
            }
        }
        self.evict_lru();
        Ok(dst)
    }

    pub fn evict_lru(&self) {
        let Ok(rd) = fs::read_dir(self.root.join("blobs")) else {
            return;
        };
        let (mut items, mut total) = (Vec::new(), 0u64);
        for entry in rd.flatten() {
            let p = entry.path();
            let tmp = p
                .file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|f| f.starts_with('.') || f.ends_with(".tmp") || f.ends_with(".part"));
            if !tmp {
                if let Some(m) = entry.metadata().ok().filter(fs::Metadata::is_file) {
                    total = total.saturating_add(m.len());
                    items.push((p, m.len(), m.modified().unwrap_or(UNIX_EPOCH)));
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

fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut mac = HmacSha256::new_from_slice(key).expect("hmac accepts any key size");
    mac.update(data);
    mac.finalize().into_bytes().into()
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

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
    let k_date = hmac_sha256(&[b"AWS4", secret.as_bytes()].concat(), date);
    let k_region = hmac_sha256(&k_date, region);
    let k_service = hmac_sha256(&k_region, service);
    hmac_sha256(&hmac_sha256(&k_service, b"aws4_request"), sts)
}

fn pct_encoded(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_pct_encoded(&mut out, s);
    out
}

pub(crate) fn push_pct_encoded(out: &mut String, s: &str) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
}

#[doc(hidden)]
#[must_use]
pub fn civil_ymd(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (
        doy - (153 * mp + 2) / 5 + 1,
        if mp < 10 { mp + 3 } else { mp - 9 },
    );
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

fn format_utc_stamp_stack(secs: u64) -> ([u8; 8], [u8; 16]) {
    let ((y, m, d), rem) = (civil_ymd((secs / 86_400) as i64), secs % 86_400);
    let s = format!(
        "{y:04}{m:02}{d:02}T{:02}{:02}{:02}Z",
        rem / 3600,
        rem / 60 % 60,
        rem % 60
    );
    let full: [u8; 16] = s.as_bytes().try_into().expect("16-byte stamp");
    (full[..8].try_into().expect("8-byte date"), full)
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
            ..DatasetManifest::default()
        };
        assert!(manifest.validate_for_upload().is_err());
        manifest.pii_scrubbed = true;
        manifest.scrub_policy = "no-pii-v1".into();
        let shard = |name: &str| DatasetShard {
            name: name.into(),
            sha256: "deadbeef".into(),
            bytes: 4096,
            r2_key: format!("shreddys/{name}"),
            ..DatasetShard::default()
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
