//! Unified Watt API key & endpoint discovery with Cloudflare-safe `User-Agent`.

use std::path::PathBuf;
use std::time::Duration;

/// Default Watt Mission Control base URL.
pub const DEFAULT_BASE_URL: &str = "https://watt.area21.io";
/// Cloudflare-safe `User-Agent` (avoids 403 challenges on default HTTP clients).
pub const USER_AGENT: &str = "watt-client/0.9.5 (area21.io)";

/// Local Watt state directory (`AREA21_LINEAGE_DIR` if set, else `~/.area21/lineage`): holds
/// the control-plane spool.
#[must_use]
pub fn local_state_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("AREA21_LINEAGE_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map_or_else(|| PathBuf::from("."), PathBuf::from);
    home.join(".area21").join("lineage")
}

/// Atomically write `bytes` to `path` via a sibling temporary file + `fs::rename` (creating
/// parent directories if needed). Never leaves half-written files on disk.
/// Wall-clock milliseconds since the Unix epoch (`0` before 1970).
pub(crate) fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

/// Lowercase hex SHA-256 of `bytes`.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    hex::encode(sha2::Sha256::digest(bytes))
}

pub(crate) fn atomic_write_bytes(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{name}.{}.{seq}.tmp", std::process::id()));
    let res = std::fs::File::create(&tmp).and_then(|mut f| {
        f.write_all(bytes)?;
        f.sync_all()
    });
    if let Err(e) = res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, path)
}

/// Format a `ureq::Error`, surfacing the full HTTP 4xx/5xx response body (truncated to 2 KiB)
/// so callers immediately see server validation messages instead of bare status codes.
pub(crate) fn format_ureq_error(ctx: &str, err: ureq::Error) -> String {
    match err {
        ureq::Error::Status(code, resp) => {
            let body = resp.into_string().unwrap_or_default();
            let trimmed = body.trim();
            if trimmed.is_empty() {
                format!("{ctx}: HTTP {code}")
            } else if trimmed.len() > 2048 {
                let end = trimmed.floor_char_boundary(2048);
                format!("{ctx}: HTTP {code}: {}…", &trimmed[..end])
            } else {
                format!("{ctx}: HTTP {code}: {trimmed}")
            }
        }
        ureq::Error::Transport(t) => format!("{ctx}: {t}"),
    }
}

#[derive(Debug, Clone)]
pub struct WattConfig {
    pub base_url: String,
    pub api_key: String,
    pub timeout: Duration,
    pub max_retries: usize,
    pub service_name: Option<String>,
}

fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    trimmed
        .strip_suffix("/v1")
        .unwrap_or(trimmed)
        .trim_end_matches('/')
        .to_string()
}

impl WattConfig {
    /// Discover a per-service Watt API key strictly in order:
    /// 1. `WATT_API_KEY` env var
    /// 2. `WATT_API_KEY_FILE` env var (file path)
    /// 3. `~/.config/watt/<service_name>.key` (when `service_name` is `Some`)
    /// 4. `~/.config/watt/api.key` (ONLY when `service_name` is `None`)
    ///
    /// Base URL checks `WATT_BASE_URL` then `WATT_MISSION_CONTROL_URL` (stripping trailing `/v1`).
    /// **Never** falls back to `shared-dogfood.key` so per-service token & request
    /// attribution stays clean across all verticals.
    pub fn from_env(service_name: Option<&str>) -> Result<Self, String> {
        let api_key = env_key("WATT_API_KEY")
            .or_else(|| read_key_env_file("WATT_API_KEY_FILE"))
            .or_else(|| read_key_file(service_name))
            .ok_or_else(|| match service_name {
                Some(svc) => format!(
                    "WATT_API_KEY / WATT_API_KEY_FILE not set and ~/.config/watt/{svc}.key not found"
                ),
                None => {
                    "WATT_API_KEY / WATT_API_KEY_FILE not set and ~/.config/watt/api.key not found"
                        .to_string()
                }
            })?;

        Ok(Self::with_key(service_name, api_key))
    }

    /// The operator key, for Mission Control's write routes (start a sweep, try a spec edit,
    /// roll back), strictly in order: `WATT_OPERATOR_KEY`, `WATT_OPERATOR_KEY_FILE` (a path),
    /// `~/.config/watt/operator.key`. Ops mint operator keys. `None` when none is set.
    #[must_use]
    pub fn operator_from_env(service_name: Option<&str>) -> Option<Self> {
        let api_key = env_key("WATT_OPERATOR_KEY")
            .or_else(|| read_key_env_file("WATT_OPERATOR_KEY_FILE"))
            .or_else(|| read_key_file(Some("operator")))?;
        Some(Self::with_key(service_name, api_key))
    }

    fn with_key(service_name: Option<&str>, api_key: String) -> Self {
        let base_url = std::env::var("WATT_BASE_URL")
            .or_else(|_| std::env::var("WATT_MISSION_CONTROL_URL"))
            .ok()
            .map(|s| normalize_base_url(&s))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
        Self {
            base_url,
            api_key,
            timeout: Duration::from_secs(45),
            max_retries: 3,
            service_name: service_name.map(str::to_string),
        }
    }

    #[must_use]
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            base_url: normalize_base_url(&base_url.into()),
            api_key: api_key.into(),
            timeout: Duration::from_secs(45),
            max_retries: 3,
            service_name: None,
        }
    }

    #[must_use]
    pub fn agent(&self) -> ureq::Agent {
        let ua = match &self.service_name {
            Some(svc) if !svc.is_empty() => format!("watt-client/0.9.5 ({svc}; area21.io)"),
            _ => USER_AGENT.to_string(),
        };
        ureq::AgentBuilder::new()
            .timeout(self.timeout)
            .user_agent(&ua)
            .build()
    }
}

fn env_key(var: &str) -> Option<String> {
    std::env::var(var)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_key_env_file(var: &str) -> Option<String> {
    let path = std::env::var(var).ok()?;
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return None;
    }
    let text = std::fs::read_to_string(trimmed).ok()?;
    let key = text.trim();
    if key.is_empty() {
        None
    } else {
        Some(key.to_string())
    }
}

fn read_key_file(service_name: Option<&str>) -> Option<String> {
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()?;
    let dir = PathBuf::from(home).join(".config").join("watt");
    let candidate = match service_name {
        Some(svc) => dir.join(format!("{svc}.key")),
        None => dir.join("api.key"),
    };
    let text = std::fs::read_to_string(candidate).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}
