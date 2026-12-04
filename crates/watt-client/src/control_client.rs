//! Posts control-plane events to Watt when they happen (never on a timer), with a local
//! offline spool.
//!
//! - Every `post_*` validates the event first. A 4xx means the event is wrong and returns an
//!   error. A transport failure, 429 or 5xx spools the event to `<spool_dir>/events.jsonl` and
//!   returns [`PostOutcome::Spooled`].
//! - [`WattControlClient::flush_spool`] replays spooled events in order.
//! - [`WattControlClient::flush_ledger`] sends the local lineage JSONL (now only an offline
//!   spool) to `/v1/rl/ledger`, idempotent on `row_id`, remembering how far it got.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use watt_rl_sdk::wire::{
    CapabilityManifest, CapabilityModeChanged, ChampionInstalled, EvalReport, LedgerRow,
    PromotionEvent, RunEvent,
};

use crate::auth::WattConfig;

/// What happened to one post.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostOutcome {
    Delivered,
    /// Watt was unreachable or busy; the event is in the spool (`reason`).
    Spooled(String),
}

enum Failure {
    /// Retry later (transport, 429, 5xx).
    Transient(String),
    /// The server rejected the event (4xx); retrying will not help.
    Rejected(String),
}

/// Watt control-plane client.
#[derive(Debug, Clone)]
pub struct WattControlClient {
    agent: ureq::Agent,
    base_url: String,
    auth_header: String,
    spool_dir: PathBuf,
}

/// Rows per `/v1/rl/ledger` batch.
pub const LEDGER_BATCH: usize = 500;

impl WattControlClient {
    /// Client for `cfg`, spooling to `~/.area21/lineage/spool` (or `$AREA21_LINEAGE_DIR/spool`).
    #[must_use]
    pub fn new(cfg: &WattConfig) -> Self {
        Self {
            agent: ureq::AgentBuilder::new().timeout(cfg.timeout).build(),
            base_url: cfg.base_url.clone(),
            auth_header: format!("Bearer {}", cfg.api_key),
            spool_dir: watt_rl_sdk::fleet_lineage_dir().join("spool"),
        }
    }

    #[must_use]
    pub fn with_spool_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.spool_dir = dir.into();
        self
    }

    #[must_use]
    pub fn spool_dir(&self) -> &Path {
        &self.spool_dir
    }

    fn send(&self, endpoint: &str, body: &str) -> Result<(), Failure> {
        let url = format!("{}{endpoint}", self.base_url);
        match self
            .agent
            .post(&url)
            .set("Authorization", &self.auth_header)
            .set("Content-Type", "application/json")
            .send_string(body)
        {
            Ok(_) => Ok(()),
            Err(ureq::Error::Status(code, resp)) => {
                let text = resp.into_string().unwrap_or_default();
                let msg = format!("POST {endpoint}: HTTP {code}: {text}");
                if code == 429 || code >= 500 {
                    Err(Failure::Transient(msg))
                } else {
                    Err(Failure::Rejected(msg))
                }
            }
            Err(e) => Err(Failure::Transient(format!("POST {endpoint}: {e}"))),
        }
    }

    fn spool_path(&self) -> PathBuf {
        self.spool_dir.join("events.jsonl")
    }

    fn spool(&self, endpoint: &str, body: &str) -> Result<(), String> {
        fs::create_dir_all(&self.spool_dir)
            .map_err(|e| format!("create {}: {e}", self.spool_dir.display()))?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.spool_path())
            .map_err(|e| format!("open spool: {e}"))?;
        // Our JSON writer escapes tabs and newlines inside strings, so one event per line.
        writeln!(f, "{endpoint}\t{body}").map_err(|e| format!("write spool: {e}"))
    }

    fn post(&self, endpoint: &str, body: String) -> Result<PostOutcome, String> {
        match self.send(endpoint, &body) {
            Ok(()) => Ok(PostOutcome::Delivered),
            Err(Failure::Rejected(m)) => Err(m),
            Err(Failure::Transient(m)) => {
                self.spool(endpoint, &body)?;
                Ok(PostOutcome::Spooled(m))
            }
        }
    }

    /// # Errors
    /// Invalid manifest, a 4xx from Watt, or a spool write failure.
    pub fn post_manifest(&self, m: &CapabilityManifest) -> Result<PostOutcome, String> {
        m.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/manifest", m.to_json())
    }

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_run(&self, e: &RunEvent) -> Result<PostOutcome, String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/runs", e.to_json())
    }

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_eval(&self, e: &EvalReport) -> Result<PostOutcome, String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/evals", e.to_json())
    }

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_promotion(&self, e: &PromotionEvent) -> Result<PostOutcome, String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/promotions", e.to_json())
    }

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_champion_installed(&self, e: &ChampionInstalled) -> Result<PostOutcome, String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/champions", e.to_json())
    }

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_mode_change(&self, e: &CapabilityModeChanged) -> Result<PostOutcome, String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/capability-modes", e.to_json())
    }

    /// Replay spooled events in order. Stops at the first transient failure and keeps the
    /// rest. Events Watt rejects (4xx) are moved to `events.rejected.jsonl`. Returns how many
    /// were delivered.
    ///
    /// # Errors
    /// Spool I/O failures.
    pub fn flush_spool(&self) -> Result<usize, String> {
        let path = self.spool_path();
        let Ok(contents) = fs::read_to_string(&path) else {
            return Ok(0);
        };
        let lines: Vec<&str> = contents.lines().filter(|l| !l.trim().is_empty()).collect();
        let mut delivered = 0usize;
        let mut rejected: Vec<&str> = Vec::new();
        let mut keep_from = lines.len();
        for (i, line) in lines.iter().enumerate() {
            let Some((endpoint, body)) = line.split_once('\t') else {
                rejected.push(line);
                continue;
            };
            match self.send(endpoint, body) {
                Ok(()) => delivered += 1,
                Err(Failure::Rejected(_)) => rejected.push(line),
                Err(Failure::Transient(_)) => {
                    keep_from = i;
                    break;
                }
            }
        }
        if !rejected.is_empty() {
            let mut f = OpenOptions::new()
                .create(true)
                .append(true)
                .open(self.spool_dir.join("events.rejected.jsonl"))
                .map_err(|e| format!("open rejected spool: {e}"))?;
            for l in &rejected {
                writeln!(f, "{l}").map_err(|e| format!("write rejected spool: {e}"))?;
            }
        }
        let mut rest = String::new();
        for l in &lines[keep_from..] {
            rest.push_str(l);
            rest.push('\n');
        }
        watt_rl_sdk::atomic_write_bytes(&path, rest.as_bytes())
            .map_err(|e| format!("rewrite spool: {e}"))?;
        Ok(delivered)
    }

    fn ledger_offset_path(&self, project: &str) -> PathBuf {
        let slug: String = project
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        self.spool_dir.join(format!("{slug}.ledger.flushed"))
    }

    /// Send the local lineage rows of `project` (from `lineage_dir`) that Watt has not
    /// acknowledged yet, in batches of [`LEDGER_BATCH`], each row carrying its deterministic
    /// `row_id`. Progress is stored next to the spool, so a later call resumes. Returns how
    /// many rows were delivered.
    ///
    /// # Errors
    /// A 4xx from Watt (the batch is wrong), a transient failure (retry later), or I/O.
    pub fn flush_ledger(&self, lineage_dir: &Path, project: &str) -> Result<usize, String> {
        let rows: Vec<LedgerRow> = watt_rl_sdk::read_ledger_rows_from(lineage_dir, project)
            .into_iter()
            .map(LedgerRow::with_row_id)
            .collect();
        let offset_path = self.ledger_offset_path(project);
        let mut done: usize = fs::read_to_string(&offset_path)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        if done > rows.len() {
            done = 0; // the local file was replaced; row_id makes a full resend safe.
        }
        let start = done;
        fs::create_dir_all(&self.spool_dir)
            .map_err(|e| format!("create {}: {e}", self.spool_dir.display()))?;
        for chunk in rows[done..].chunks(LEDGER_BATCH) {
            let mut body = String::with_capacity(chunk.len() * 512 + 2);
            body.push('[');
            for (i, r) in chunk.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                body.push_str(&r.to_json());
            }
            body.push(']');
            match self.send("/v1/rl/ledger", &body) {
                Ok(()) => {
                    done += chunk.len();
                    watt_rl_sdk::atomic_write_bytes(&offset_path, done.to_string().as_bytes())
                        .map_err(|e| format!("write ledger offset: {e}"))?;
                }
                Err(Failure::Rejected(m) | Failure::Transient(m)) => {
                    return Err(format!(
                        "{m} ({} of {} rows sent)",
                        done - start,
                        rows.len() - start
                    ));
                }
            }
        }
        Ok(done - start)
    }
}
