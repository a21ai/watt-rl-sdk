//! Posts control-plane events to Watt when they happen (never on a timer), with a local
//! offline spool.
//!
//! - Every `post_*` validates the event first. A 4xx means the event is wrong and returns an
//!   error. A transport failure, 429, 5xx, or a 400 for an "unknown field" (Watt runs an older
//!   contract than this client) spools the event to `<spool_dir>/events.jsonl` and returns
//!   [`PostOutcome::Spooled`].
//! - [`WattControlClient::flush_spool`] replays spooled events in order.
//! - [`WattControlClient::flush_ledger`] sends the local lineage JSONL (now only an offline
//!   spool) to `/v1/rl/ledger`, idempotent on `row_id`, remembering how far it got.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use watt_rl_sdk::wire::{
    CapabilityManifest, CapabilityModeChanged, ChampionInstalled, DatasetEvent, EvalReport,
    LedgerRow, PromotionEvent, ProposalEvent, ProposalOutcomeEvent, RunEvent,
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
                // A 400 naming an unknown field means Watt runs an older contract than this
                // client: keep the event and replay it once Watt is upgraded (version skew).
                if code == 429 || code >= 500 || (code == 400 && text.contains("unknown field")) {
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

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_proposal(&self, e: &ProposalEvent) -> Result<PostOutcome, String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/proposals", e.to_json())
    }

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_proposal_outcome(&self, e: &ProposalOutcomeEvent) -> Result<PostOutcome, String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/proposal-outcomes", e.to_json())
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

    /// The project's ledger as Watt stores it (`GET /v1/projects/{p}/experiments`), for
    /// `GenerationCandidate::ledger_rows` once the local spool has been pruned.
    ///
    /// # Errors
    /// Transport/HTTP errors or rows that fail the strict contract.
    pub fn fetch_ledger(
        &self,
        project: &str,
        model: Option<&str>,
    ) -> Result<Vec<LedgerRow>, String> {
        let body = self
            .get(&format!("/v1/projects/{project}/experiments"), model)?
            .unwrap_or_else(|| "[]".to_string());
        watt_rl_sdk::wire::parse_ledger_rows(&body).map_err(|e| e.to_string())
    }

    /// Every project model Watt knows (`GET /v1/projects`, one [`ProjectView`] each).
    ///
    /// # Errors
    /// Transport/HTTP errors or views that fail the strict contract.
    ///
    /// [`ProjectView`]: watt_rl_sdk::wire::ProjectView
    pub fn fetch_projects(&self) -> Result<Vec<watt_rl_sdk::wire::ProjectView>, String> {
        use watt_rl_sdk::schema::field::WireObject as _;
        use watt_rl_sdk::schema::json::{parse, Value};
        let body = self
            .get("/v1/projects", None)?
            .unwrap_or_else(|| "[]".to_string());
        let v = parse(&body).map_err(|e| format!("GET /v1/projects: {e}"))?;
        let Value::Arr(items) = &v else {
            return Err("GET /v1/projects: expected a JSON array".into());
        };
        items
            .iter()
            .map(watt_rl_sdk::wire::ProjectView::from_json_value)
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())
    }

    /// The ledgers of every project model ([`Self::fetch_projects`] then
    /// [`Self::fetch_ledger`] each), for fleet-wide meta-learning.
    ///
    /// # Errors
    /// See [`Self::fetch_projects`] and [`Self::fetch_ledger`].
    pub fn fetch_all_ledgers(&self) -> Result<Vec<LedgerRow>, String> {
        let mut rows = Vec::new();
        for p in self.fetch_projects()? {
            rows.extend(self.fetch_ledger(&p.project, Some(&p.model))?);
        }
        Ok(rows)
    }

    /// `GET {path}?model=`: `Ok(None)` on 404.
    fn get(&self, path: &str, model: Option<&str>) -> Result<Option<String>, String> {
        let mut url = format!("{}{path}", self.base_url);
        if let Some(m) = model {
            url.push_str("?model=");
            url.push_str(m);
        }
        match self
            .agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call()
        {
            Ok(resp) => resp
                .into_string()
                .map(Some)
                .map_err(|e| format!("GET {url}: read: {e}")),
            Err(ureq::Error::Status(404, _)) => Ok(None),
            Err(ureq::Error::Status(code, resp)) => Err(format!(
                "GET {url}: HTTP {code}: {}",
                resp.into_string().unwrap_or_default()
            )),
            Err(e) => Err(format!("GET {url}: {e}")),
        }
    }

    /// The ranked candidate jobs (`GET /v1/projects/{p}/plan`); empty when the model has no
    /// incumbent yet (start from `meta::base_job`).
    ///
    /// # Errors
    /// Transport failures or a malformed plan.
    pub fn fetch_plan(
        &self,
        project: &str,
        model: &str,
    ) -> Result<Vec<watt_rl_sdk::planner::PlannedJob>, String> {
        match self.get(&format!("/v1/projects/{project}/plan"), Some(model))? {
            None => Ok(Vec::new()),
            Some(b) if b.trim().is_empty() || b.trim() == "null" => Ok(Vec::new()),
            Some(b) => watt_rl_sdk::planner::parse_plan(&b).map_err(|e| e.to_string()),
        }
    }

    /// The latest sealed dataset of a model (`GET /v1/projects/{p}/datasets/latest`).
    ///
    /// # Errors
    /// Transport failures or a malformed event.
    pub fn latest_dataset(
        &self,
        project: &str,
        model: &str,
    ) -> Result<Option<DatasetEvent>, String> {
        self.get(
            &format!("/v1/projects/{project}/datasets/latest"),
            Some(model),
        )?
        .map(|b| DatasetEvent::from_json(&b).map_err(|e| e.to_string()))
        .transpose()
    }

    /// # Errors
    /// See [`Self::post_manifest`].
    pub fn post_dataset(&self, e: &DatasetEvent) -> Result<PostOutcome, String> {
        e.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/datasets", e.to_json())
    }

    /// Post the project spec (`POST /v1/rl/specs`); Watt stores it by `version_id`.
    ///
    /// # Errors
    /// An invalid spec or a 4xx from Watt.
    pub fn post_spec(
        &self,
        s: &watt_rl_sdk::schema::spec::ProjectSpec,
    ) -> Result<PostOutcome, String> {
        s.validate().map_err(|e| e.to_string())?;
        self.post("/v1/rl/specs", s.to_json())
    }

    /// Send the local lineage rows of `project` (from `lineage_dir`) to `/v1/rl/ledger` in
    /// batches of [`LEDGER_BATCH`], each carrying its deterministic `row_id`, and prune every
    /// acknowledged row from the local file: the local JSONL is only a spool of unsent rows.
    /// After the first prune a `<slug>.pruned` marker is written, and `promote_generation`
    /// then needs `GenerationCandidate::ledger_rows` from [`Self::fetch_ledger`]. Returns how
    /// many rows were delivered.
    ///
    /// # Errors
    /// A 4xx from Watt (the batch is wrong), a transient failure (retry later), or I/O. Rows
    /// already acknowledged stay pruned.
    pub fn flush_ledger(&self, lineage_dir: &Path, project: &str) -> Result<usize, String> {
        let path = lineage_dir.join(format!("{}.jsonl", slug(project)));
        let Ok(contents) = fs::read_to_string(&path) else {
            return Ok(0);
        };
        let pending: Vec<(String, LedgerRow)> = contents
            .lines()
            .filter_map(|l| {
                watt_rl_sdk::ledger_row_from_line(l).map(|r| (l.to_string(), r.with_row_id()))
            })
            .collect();
        let mut delivered = 0usize;
        for chunk in pending.chunks(LEDGER_BATCH) {
            let mut body = String::with_capacity(chunk.len() * 512 + 2);
            body.push('[');
            for (i, (_, r)) in chunk.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                body.push_str(&r.to_json());
            }
            body.push(']');
            match self.send("/v1/rl/ledger", &body) {
                Ok(()) => {
                    let acked: std::collections::HashSet<&str> =
                        chunk.iter().map(|(l, _)| l.as_str()).collect();
                    prune_lines(&path, &acked)?;
                    fs::write(
                        watt_rl_sdk::ledger_pruned_marker(lineage_dir, project),
                        b"local ledger rows acknowledged by Watt were pruned\n",
                    )
                    .map_err(|e| format!("write pruned marker: {e}"))?;
                    delivered += chunk.len();
                }
                Err(Failure::Rejected(m) | Failure::Transient(m)) => {
                    return Err(format!("{m} ({delivered} of {} rows sent)", pending.len()));
                }
            }
        }
        Ok(delivered)
    }
}

fn slug(project: &str) -> String {
    let mut out = String::with_capacity(project.len());
    for ch in project.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if matches!(ch, '-' | '_' | ' ') {
            out.push('-');
        }
    }
    if out.is_empty() {
        "default".to_string()
    } else {
        out
    }
}

/// Rewrite `path` without the `acked` lines. Lines appended while rewriting are kept: the
/// rewrite retries when the file grew in between.
fn prune_lines(path: &Path, acked: &std::collections::HashSet<&str>) -> Result<(), String> {
    for _ in 0..5 {
        let before =
            fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let mut kept = String::with_capacity(before.len());
        for l in before.lines() {
            if !acked.contains(l) {
                kept.push_str(l);
                kept.push('\n');
            }
        }
        let len_now = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        if len_now != before.len() as u64 {
            continue;
        }
        return watt_rl_sdk::atomic_write_bytes(path, kept.as_bytes())
            .map_err(|e| format!("rewrite {}: {e}", path.display()));
    }
    Err(format!(
        "{} kept changing while pruning; retry the flush",
        path.display()
    ))
}
