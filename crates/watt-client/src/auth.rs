//! Watt API key & endpoint discovery, hashing, atomic writes, and HTTP error formatting.

use std::path::{Path, PathBuf};
use std::time::Duration;

pub const DEFAULT_BASE_URL: &str = "https://watt.area21.io";
pub const USER_AGENT: &str = concat!("watt-client/", env!("CARGO_PKG_VERSION"), " (area21.io)");

#[must_use]
pub fn watt_home() -> PathBuf {
    std::env::var_os("WATT_HOME")
        .filter(|v| !v.is_empty())
        .map_or_else(
            || {
                std::env::var_os("HOME")
                    .map_or_else(|| PathBuf::from("."), PathBuf::from)
                    .join(".area21")
                    .join("watt")
            },
            PathBuf::from,
        )
}

pub(crate) fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    hex::encode(sha2::Sha256::digest(bytes))
}

pub(crate) fn env_var(var: &str) -> Option<String> {
    std::env::var(var)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub(crate) fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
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

pub(crate) fn format_ureq_error(ctx: &str, err: ureq::Error) -> String {
    match err {
        ureq::Error::Status(code, resp) => {
            let body = resp.into_string().unwrap_or_default();
            let t = body.trim();
            if t.is_empty() {
                format!("{ctx}: HTTP {code}")
            } else if t.len() > 2048 {
                format!("{ctx}: HTTP {code}: {}…", &t[..t.floor_char_boundary(2048)])
            } else {
                format!("{ctx}: HTTP {code}: {t}")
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
    pub service_name: Option<String>,
}

fn normalize_base_url(raw: &str) -> String {
    let t = raw.trim().trim_end_matches('/');
    t.strip_suffix("/v1")
        .unwrap_or(t)
        .trim_end_matches('/')
        .to_string()
}

fn read_trimmed(path: &Path) -> Option<String> {
    let s = std::fs::read_to_string(path).ok()?;
    let t = s.trim();
    (!t.is_empty()).then(|| t.to_string())
}

impl WattConfig {
    /// Discover API key in order: `WATT_API_KEY`, `WATT_API_KEY_FILE`, `~/.config/watt/<svc>.key`
    /// (or `api.key` when `service_name` is `None`).
    pub fn from_env(service_name: Option<&str>) -> Result<Self, String> {
        let key_file = service_name.map_or("api.key".into(), |s| format!("{s}.key"));
        let api_key = env_var("WATT_API_KEY")
            .or_else(|| env_var("WATT_API_KEY_FILE").and_then(|p| read_trimmed(Path::new(&p))))
            .or_else(|| {
                let dir = PathBuf::from(std::env::var("HOME").ok()?).join(".config/watt");
                read_trimmed(&dir.join(&key_file))
            })
            .ok_or_else(|| {
                format!("WATT_API_KEY / WATT_API_KEY_FILE not set and ~/.config/watt/{key_file} not found")
            })?;
        let base_url = env_var("WATT_BASE_URL")
            .or_else(|| env_var("WATT_MISSION_CONTROL_URL"))
            .map(|s| normalize_base_url(&s))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
        Ok(Self {
            base_url,
            api_key,
            timeout: Duration::from_secs(45),
            service_name: service_name.map(str::to_string),
        })
    }

    #[must_use]
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            base_url: normalize_base_url(&base_url.into()),
            api_key: api_key.into(),
            timeout: Duration::from_secs(45),
            service_name: None,
        }
    }

    #[must_use]
    pub fn agent(&self) -> ureq::Agent {
        let ua = match &self.service_name {
            Some(svc) if !svc.is_empty() => format!(
                "watt-client/{} ({svc}; area21.io)",
                env!("CARGO_PKG_VERSION")
            ),
            _ => USER_AGENT.to_string(),
        };
        ureq::AgentBuilder::new()
            .timeout(self.timeout)
            .user_agent(&ua)
            .build()
    }
}
