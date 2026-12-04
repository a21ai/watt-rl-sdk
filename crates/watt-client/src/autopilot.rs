//! Pure-Rust 1-Call Fleet Check (`AutopilotSnapshot`, `v0.9.5`).
//!
//! Replaces duplicated `autopilot_check.py` scripts across all Area21 verticals with one
//! structured snapshot covering git HEAD/dirty state, active Watt training jobs,
//! `champion_meta.json`, last `~/.area21/lineage/<slug>.jsonl` age & verdict,
//! `fleet_learnings.md` presence, and an arbitrary domain health hook closure.
//!
//! **Not a Step-1 monitor.** `AutopilotSnapshot` is fleet hygiene (git, jobs, ledger freshness).
//! It never replaces a project's own Step-1 production monitor (live PnL, error rates, model
//! drift, SLOs). `v0.9.6` adds [`AutopilotCheck`] so projects can attach domain checks, and
//! [`AutopilotReport`] always carries `step1_monitor_required: true` to make that explicit.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use watt_rl_sdk::fleet_lineage_path;

use crate::train::{TrainJobStatus, WattTrainClient};

/// Configuration for [`AutopilotSnapshot::collect`].
#[derive(Debug, Clone)]
pub struct AutopilotCheckConfig {
    pub project: String,
    pub repo_dir: PathBuf,
    pub champion_meta_path: Option<PathBuf>,
    pub fleet_learnings_path: Option<PathBuf>,
    pub lineage_dir: Option<PathBuf>,
    /// How much git state to collect (`v0.9.6`, default [`GitProbe::Full`]).
    pub git_probe: GitProbe,
    /// Reuse a git result for the same `repo_dir` for this long (`v0.9.6`, default `None`).
    pub git_cache_ttl: Option<Duration>,
}

/// Git probing level for [`AutopilotSnapshot::collect`] (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GitProbe {
    /// `rev-parse HEAD` + `status --porcelain` (the `v0.9.5` behavior).
    #[default]
    Full,
    /// `rev-parse HEAD` only; skips the (slow on big repos) `git status`.
    HeadOnly,
    /// No git subprocesses.
    Off,
}

impl AutopilotCheckConfig {
    #[must_use]
    pub fn new(project: impl Into<String>, repo_dir: impl Into<PathBuf>) -> Self {
        Self {
            project: project.into(),
            repo_dir: repo_dir.into(),
            champion_meta_path: None,
            fleet_learnings_path: None,
            lineage_dir: None,
            git_probe: GitProbe::Full,
            git_cache_ttl: None,
        }
    }

    /// Choose how much git state to collect (`v0.9.6`).
    #[must_use]
    pub fn with_git_probe(mut self, probe: GitProbe) -> Self {
        self.git_probe = probe;
        self
    }

    /// Cache git results per `repo_dir` for `ttl` across calls in this process (`v0.9.6`).
    #[must_use]
    pub fn with_git_cache_ttl(mut self, ttl: Duration) -> Self {
        self.git_cache_ttl = Some(ttl);
        self
    }

    #[must_use]
    pub fn with_champion_meta(mut self, path: impl Into<PathBuf>) -> Self {
        self.champion_meta_path = Some(path.into());
        self
    }

    #[must_use]
    pub fn with_fleet_learnings(mut self, path: impl Into<PathBuf>) -> Self {
        self.fleet_learnings_path = Some(path.into());
        self
    }

    #[must_use]
    pub fn with_lineage_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.lineage_dir = Some(dir.into());
        self
    }
}

/// Compact summary of one active Watt training job inside [`AutopilotSnapshot`].
#[derive(Debug, Clone, Serialize)]
pub struct ActiveJobSummary {
    pub id: String,
    pub status: String,
    pub node: Option<String>,
    pub mode: Option<String>,
}

impl From<TrainJobStatus> for ActiveJobSummary {
    fn from(s: TrainJobStatus) -> Self {
        Self {
            id: s.id,
            status: s.status,
            node: s.node,
            mode: s.mode,
        }
    }
}

/// Complete fleet autopilot health snapshot (`v0.9.5`).
#[derive(Debug, Clone, Serialize)]
pub struct AutopilotSnapshot {
    pub ts_ms: i64,
    pub project: String,
    pub git_head: Option<String>,
    pub git_dirty: bool,
    /// `"fresh"`, `"cached"`, `"head_only"`, or `"off"` (`v0.9.6`).
    pub git_probe: &'static str,
    pub active_jobs: Vec<ActiveJobSummary>,
    pub active_jobs_error: Option<String>,
    pub champion_meta: Option<serde_json::Value>,
    pub last_lineage_age_secs: Option<u64>,
    pub last_lineage_verdict: Option<String>,
    pub fleet_learnings_present: bool,
    pub fleet_learnings_bytes: u64,
    pub domain_health: serde_json::Value,
}

impl AutopilotSnapshot {
    /// Collect a complete fleet snapshot in a single call, invoking `domain_health_fn` for
    /// vertical-specific health telemetry.
    pub fn collect<F>(
        cfg: &AutopilotCheckConfig,
        train_client: Option<&WattTrainClient>,
        domain_health_fn: F,
    ) -> Self
    where
        F: FnOnce() -> serde_json::Value,
    {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);

        let (git_head, git_dirty, git_probe) =
            inspect_git_cached(&cfg.repo_dir, cfg.git_probe, cfg.git_cache_ttl);

        let (active_jobs, active_jobs_error) = match train_client {
            Some(client) => match client.list_active() {
                Ok(jobs) => (jobs.into_iter().map(ActiveJobSummary::from).collect(), None),
                Err(e) => (Vec::new(), Some(e)),
            },
            None => (Vec::new(), None),
        };

        let champion_meta = cfg
            .champion_meta_path
            .as_deref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());

        let lineage_path = match &cfg.lineage_dir {
            Some(dir) => {
                let slug = fleet_lineage_path(&cfg.project)
                    .file_name()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("default.jsonl"));
                dir.join(slug)
            }
            None => fleet_lineage_path(&cfg.project),
        };
        let (last_lineage_age_secs, last_lineage_verdict) = inspect_lineage(&lineage_path, now);

        let learnings_path = cfg.fleet_learnings_path.clone().unwrap_or_else(|| {
            let home = std::env::var_os("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let global = home.join(".area21").join("fleet_learnings.md");
            if global.exists() {
                global
            } else {
                cfg.repo_dir.join("fleet_learnings.md")
            }
        });
        let (fleet_learnings_present, fleet_learnings_bytes) = match fs::metadata(&learnings_path) {
            Ok(m) if m.is_file() => (true, m.len()),
            _ => (false, 0),
        };

        Self {
            ts_ms: now,
            project: cfg.project.clone(),
            git_head,
            git_dirty,
            git_probe,
            active_jobs,
            active_jobs_error,
            champion_meta,
            last_lineage_age_secs,
            last_lineage_verdict,
            fleet_learnings_present,
            fleet_learnings_bytes,
            domain_health: domain_health_fn(),
        }
    }

    /// Serialize this snapshot to pretty-printed JSON.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }
}

/// Severity of one [`AutopilotCheck`] result (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Ok,
    Warn,
    Fail,
}

/// Result of one project-specific [`AutopilotCheck`] (`v0.9.6`).
#[derive(Debug, Clone, Serialize)]
pub struct DomainCheckResult {
    pub name: String,
    pub status: CheckStatus,
    pub detail: String,
    pub data: serde_json::Value,
}

impl DomainCheckResult {
    #[must_use]
    pub fn new(name: impl Into<String>, status: CheckStatus, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            status,
            detail: detail.into(),
            data: serde_json::Value::Null,
        }
    }

    #[must_use]
    pub fn with_data(mut self, data: serde_json::Value) -> Self {
        self.data = data;
        self
    }
}

/// Project-specific extension check run by [`AutopilotSnapshot::collect_with_checks`]
/// (`v0.9.6`). Checks see the collected snapshot, so they can combine fleet state with domain
/// state (e.g. "champion older than 7 days while shadow PnL is negative").
///
/// These checks extend fleet hygiene; they are **not** a replacement for the project's Step-1
/// production monitor.
pub trait AutopilotCheck {
    /// Stable check name (e.g. `"quant.recorder_launchd"`).
    fn name(&self) -> &str;
    /// Run the check.
    fn check(&self, snapshot: &AutopilotSnapshot) -> DomainCheckResult;

    /// Run the check seeing the results of the checks that ran before it in the same
    /// [`AutopilotSnapshot::collect_with_checks`] call (`v0.10.0`), e.g. a "live but
    /// disarmed" check reading an earlier process check's PIDs. Defaults to [`Self::check`].
    fn check_with_prior(
        &self,
        snapshot: &AutopilotSnapshot,
        _prior: &[DomainCheckResult],
    ) -> DomainCheckResult {
        self.check(snapshot)
    }
}

impl<F> AutopilotCheck for (&str, F)
where
    F: Fn(&AutopilotSnapshot) -> DomainCheckResult,
{
    fn name(&self) -> &str {
        self.0
    }

    fn check(&self, snapshot: &AutopilotSnapshot) -> DomainCheckResult {
        (self.1)(snapshot)
    }
}

/// Snapshot plus extension-check results (`v0.9.6`).
#[derive(Debug, Clone, Serialize)]
pub struct AutopilotReport {
    pub snapshot: AutopilotSnapshot,
    pub checks: Vec<DomainCheckResult>,
    /// Worst status across `checks` (`Ok` when there are none).
    pub overall: CheckStatus,
    /// Always `true`: this report never replaces the project's Step-1 production monitor.
    pub step1_monitor_required: bool,
}

impl AutopilotReport {
    /// Domain checks as Watt health checks for a `LiveObservation` (replaces serving autopilot JSON from the
    /// project). Bounded by `wire::MAX_CHECKS`.
    #[must_use]
    pub fn health_checks(&self) -> Vec<watt_rl_sdk::wire::HealthCheck> {
        use watt_rl_sdk::wire::{HealthCheck, HealthStatus, MAX_CHECKS};
        self.checks
            .iter()
            .take(MAX_CHECKS)
            .map(|c| HealthCheck {
                name: c.name.clone(),
                status: match c.status {
                    CheckStatus::Ok => HealthStatus::Ok,
                    CheckStatus::Warn => HealthStatus::Warn,
                    CheckStatus::Fail => HealthStatus::Fail,
                },
                detail: c.detail.clone(),
            })
            .collect()
    }

    /// Serialize this report to pretty-printed JSON.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|_| "{}".to_string())
    }
}

impl AutopilotSnapshot {
    /// [`Self::collect`] plus project-specific [`AutopilotCheck`]s (`v0.9.6`). A panicking check
    /// is reported as `Fail` instead of aborting the snapshot.
    pub fn collect_with_checks<F>(
        cfg: &AutopilotCheckConfig,
        train_client: Option<&WattTrainClient>,
        domain_health_fn: F,
        checks: &[&dyn AutopilotCheck],
    ) -> AutopilotReport
    where
        F: FnOnce() -> serde_json::Value,
    {
        let snapshot = Self::collect(cfg, train_client, domain_health_fn);
        let mut results: Vec<DomainCheckResult> = Vec::with_capacity(checks.len());
        for c in checks {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                c.check_with_prior(&snapshot, &results)
            }))
            .unwrap_or_else(|_| {
                DomainCheckResult::new(c.name(), CheckStatus::Fail, "check panicked")
            });
            results.push(r);
        }
        let overall = results
            .iter()
            .map(|r| r.status)
            .max()
            .unwrap_or(CheckStatus::Ok);
        AutopilotReport {
            snapshot,
            checks: results,
            overall,
            step1_monitor_required: true,
        }
    }
}

type GitCache = Mutex<HashMap<(PathBuf, bool), (Instant, Option<String>, bool)>>;

fn inspect_git_cached(
    repo_dir: &Path,
    probe: GitProbe,
    ttl: Option<Duration>,
) -> (Option<String>, bool, &'static str) {
    if probe == GitProbe::Off {
        return (None, false, "off");
    }
    let full = probe == GitProbe::Full;
    static CACHE: OnceLock<GitCache> = OnceLock::new();
    let key = (repo_dir.to_path_buf(), full);
    if let Some(ttl) = ttl {
        if let Some((at, head, dirty)) = CACHE
            .get_or_init(Default::default)
            .lock()
            .ok()
            .and_then(|c| c.get(&key).cloned())
        {
            if at.elapsed() < ttl {
                return (head, dirty, "cached");
            }
        }
    }
    let (head, dirty) = if full {
        inspect_git(repo_dir)
    } else {
        (git_head(repo_dir), false)
    };
    if ttl.is_some() {
        if let Ok(mut c) = CACHE.get_or_init(Default::default).lock() {
            c.insert(key, (Instant::now(), head.clone(), dirty));
        }
    }
    (head, dirty, if full { "fresh" } else { "head_only" })
}

fn git_head(repo_dir: &Path) -> Option<String> {
    Command::new("git")
        .arg("-C")
        .arg(repo_dir)
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Result of a process probe (`v0.9.6`). `ProbeFailed` means the probe itself could not run
/// (e.g. `pgrep` missing or erroring), which is different from the process being down.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum ProcessState {
    Running { pids: Vec<u32> },
    NotRunning,
    ProbeFailed { error: String },
}

impl ProcessState {
    /// The process state a [`ProcessCheck`] recorded in its result data (`v0.10.0`).
    #[must_use]
    pub fn from_check(result: &DomainCheckResult) -> Option<Self> {
        serde_json::from_value(result.data.get("state_detail")?.clone()).ok()
    }
}

/// Details of one running process (`ps`, `v0.10.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProcessInfo {
    pub pid: u32,
    pub uptime_secs: u64,
    pub cpu_pct: f32,
    pub rss_kb: u64,
    pub cmdline: String,
}

/// Parse `ps` elapsed time `[[dd-]hh:]mm:ss`.
fn parse_etime(s: &str) -> Option<u64> {
    let (days, rest) = match s.split_once('-') {
        Some((d, r)) => (d.parse::<u64>().ok()?, r),
        None => (0, s),
    };
    let parts: Vec<u64> = rest
        .split(':')
        .map(|p| p.parse().ok())
        .collect::<Option<_>>()?;
    let (h, m, sec) = match parts.as_slice() {
        [m, sec] => (0, *m, *sec),
        [h, m, sec] => (*h, *m, *sec),
        _ => return None,
    };
    Some(days * 86_400 + h * 3600 + m * 60 + sec)
}

/// Uptime, CPU, RSS and command line for `pids` in one `ps` call (portable `etime` format).
#[must_use]
pub fn process_details(pids: &[u32]) -> Vec<ProcessInfo> {
    if pids.is_empty() {
        return Vec::new();
    }
    let list = pids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let Ok(o) = Command::new("ps")
        .args(["-o", "pid=,etime=,%cpu=,rss=,command=", "-p", &list])
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let pid = it.next()?.parse().ok()?;
            let uptime_secs = parse_etime(it.next()?)?;
            let cpu_pct = it.next()?.parse().ok()?;
            let rss_kb = it.next()?.parse().ok()?;
            let cmdline = it.collect::<Vec<_>>().join(" ");
            Some(ProcessInfo {
                pid,
                uptime_secs,
                cpu_pct,
                rss_kb,
                cmdline,
            })
        })
        .collect()
}

/// Probe whether a process whose full command line contains `pattern` is running
/// (`pgrep -f`, `v0.9.6`).
#[must_use]
pub fn probe_process(pattern: &str) -> ProcessState {
    match Command::new("pgrep").arg("-lf").arg(pattern).output() {
        Err(e) => ProcessState::ProbeFailed {
            error: format!("pgrep: {e}"),
        },
        Ok(o) => match o.status.code() {
            Some(0) => {
                // Skip ourselves and concurrent `pgrep` probes whose argv carries the pattern.
                let pids: Vec<u32> = String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .filter_map(|l| {
                        let (pid, cmd) = l.trim().split_once(' ').unwrap_or((l.trim(), ""));
                        let is_probe = cmd
                            .split_whitespace()
                            .next()
                            .is_some_and(|c| c == "pgrep" || c.ends_with("/pgrep"));
                        (!is_probe).then(|| pid.parse().ok()).flatten()
                    })
                    .filter(|&pid| pid != std::process::id())
                    .collect();
                if pids.is_empty() {
                    ProcessState::NotRunning
                } else {
                    ProcessState::Running { pids }
                }
            }
            Some(1) => ProcessState::NotRunning,
            code => ProcessState::ProbeFailed {
                error: format!(
                    "pgrep exit {code:?}: {}",
                    String::from_utf8_lossy(&o.stderr).trim()
                ),
            },
        },
    }
}

/// Built-in [`AutopilotCheck`]: a process must be running (`v0.9.6`). Running is `Ok`, not
/// running is `Fail`, and a failed probe is `Warn` (state unknown).
#[derive(Debug, Clone)]
pub struct ProcessCheck {
    pub name: String,
    pub pattern: String,
}

impl ProcessCheck {
    #[must_use]
    pub fn new(name: impl Into<String>, pattern: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            pattern: pattern.into(),
        }
    }
}

impl AutopilotCheck for ProcessCheck {
    fn name(&self) -> &str {
        &self.name
    }

    fn check(&self, _snapshot: &AutopilotSnapshot) -> DomainCheckResult {
        let state = probe_process(&self.pattern);
        let (status, detail) = match &state {
            ProcessState::Running { pids } => {
                (CheckStatus::Ok, format!("running ({} pids)", pids.len()))
            }
            ProcessState::NotRunning => (
                CheckStatus::Fail,
                format!("no process matches `{}`", self.pattern),
            ),
            ProcessState::ProbeFailed { error } => {
                (CheckStatus::Warn, format!("probe failed: {error}"))
            }
        };
        let processes = match &state {
            ProcessState::Running { pids } => process_details(pids),
            _ => Vec::new(),
        };
        let mut data = serde_json::to_value(&state).unwrap_or_default();
        if let serde_json::Value::Object(map) = &mut data {
            map.insert(
                "state_detail".into(),
                serde_json::to_value(&state).unwrap_or_default(),
            );
            map.insert(
                "processes".into(),
                serde_json::to_value(&processes).unwrap_or_default(),
            );
        }
        DomainCheckResult::new(&self.name, status, detail).with_data(data)
    }
}

/// Built-in [`AutopilotCheck`]: an HTTP endpoint must answer `2xx` within `timeout`, optionally
/// with a body containing `expect` (`v0.9.6`).
#[derive(Debug, Clone)]
pub struct EndpointCheck {
    pub name: String,
    pub url: String,
    pub timeout: Duration,
    pub expect: Option<String>,
}

impl EndpointCheck {
    #[must_use]
    pub fn new(name: impl Into<String>, url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            url: url.into(),
            timeout: Duration::from_secs(5),
            expect: None,
        }
    }

    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    #[must_use]
    pub fn expecting(mut self, body_contains: impl Into<String>) -> Self {
        self.expect = Some(body_contains.into());
        self
    }
}

impl AutopilotCheck for EndpointCheck {
    fn name(&self) -> &str {
        &self.name
    }

    fn check(&self, _snapshot: &AutopilotSnapshot) -> DomainCheckResult {
        let agent = ureq::AgentBuilder::new()
            .timeout(self.timeout)
            .user_agent(crate::auth::USER_AGENT)
            .build();
        let t0 = Instant::now();
        let res = agent.get(&self.url).call();
        let ms = t0.elapsed().as_millis() as u64;
        let (status, detail, code) = match res {
            Ok(r) => {
                let code = r.status();
                let body = r.into_string().unwrap_or_default();
                match &self.expect {
                    Some(e) if !body.contains(e.as_str()) => (
                        CheckStatus::Fail,
                        format!("{code} but body lacks `{e}`"),
                        Some(code),
                    ),
                    _ => (CheckStatus::Ok, format!("{code} in {ms} ms"), Some(code)),
                }
            }
            Err(ureq::Error::Status(code, _)) => (
                CheckStatus::Fail,
                format!("HTTP {code} in {ms} ms"),
                Some(code),
            ),
            Err(e) => (CheckStatus::Fail, format!("unreachable: {e}"), None),
        };
        DomainCheckResult::new(&self.name, status, detail).with_data(serde_json::json!({
            "url": self.url,
            "http_status": code,
            "latency_ms": ms,
        }))
    }
}

/// Built-in [`AutopilotCheck`]: ledger completeness and zero heuristic deciders (`v0.9.6`).
///
/// `Fail` when a live decision is made by a model with no promoted record in the project
/// ledger, or by a heuristic decider (rule parser, phrase list, hand-tuned blend, side model).
#[derive(Debug, Clone)]
pub struct LedgerCompletenessCheck {
    pub registry: watt_rl_sdk::LiveDecisionRegistry,
    pub lineage_dir: PathBuf,
}

impl LedgerCompletenessCheck {
    #[must_use]
    pub fn new(
        registry: watt_rl_sdk::LiveDecisionRegistry,
        lineage_dir: impl Into<PathBuf>,
    ) -> Self {
        Self {
            registry,
            lineage_dir: lineage_dir.into(),
        }
    }
}

impl AutopilotCheck for LedgerCompletenessCheck {
    fn name(&self) -> &str {
        "ledger_completeness"
    }

    fn check(&self, _snapshot: &AutopilotSnapshot) -> DomainCheckResult {
        let audit = self.registry.audit(&self.lineage_dir);
        let status = if audit.is_clean() {
            CheckStatus::Ok
        } else {
            CheckStatus::Fail
        };
        let detail = format!(
            "{} live decisions; {} live models missing from the ledger; {} heuristic deciders",
            self.registry.decisions.len(),
            audit.missing_from_ledger.len(),
            audit.heuristic_deciders.len()
        );
        DomainCheckResult::new("ledger_completeness", status, detail).with_data(serde_json::json!({
            "missing_from_ledger": audit.missing_from_ledger.iter().map(|(d, m, c)| {
                serde_json::json!({"decision": d, "model": m, "capability": c})
            }).collect::<Vec<_>>(),
            "heuristic_deciders": audit.heuristic_deciders.iter().map(|(d, k, desc)| {
                serde_json::json!({"decision": d, "kind": k, "description": desc})
            }).collect::<Vec<_>>(),
        }))
    }
}

fn inspect_git(repo_dir: &Path) -> (Option<String>, bool) {
    let head = Command::new("git")
        .arg("-C")
        .arg(repo_dir)
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    let dirty = Command::new("git")
        .arg("-C")
        .arg(repo_dir)
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .is_some_and(|o| !o.stdout.is_empty());

    (head, dirty)
}

fn inspect_lineage(path: &Path, now_ms: i64) -> (Option<u64>, Option<String>) {
    let Ok(contents) = fs::read_to_string(path) else {
        return (None, None);
    };
    // v0.9.6: skip append-only correction lines when reporting the last verdict.
    let Some(last_line) = contents
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty() && !l.contains("\"kind\":\"correction\""))
    else {
        return (None, None);
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(last_line) else {
        return (None, None);
    };
    let age_secs = val
        .get("ts_ms")
        .and_then(serde_json::Value::as_i64)
        .map(|ts| ((now_ms - ts).max(0) / 1000) as u64);
    let verdict = val
        .get("verdict")
        .and_then(serde_json::Value::as_str)
        .map(ToString::to_string);
    (age_secs, verdict)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ps_etime_parses_all_forms() {
        assert_eq!(parse_etime("05:07"), Some(307));
        assert_eq!(parse_etime("01:05:07"), Some(3907));
        assert_eq!(parse_etime("2-01:05:07"), Some(2 * 86_400 + 3907));
        assert_eq!(parse_etime("x"), None);
        let me = process_details(&[std::process::id()]);
        assert_eq!(me.len(), 1);
        assert!(me[0].rss_kb > 0 && !me[0].cmdline.is_empty());
    }
    use watt_rl_sdk::{
        append_fleet_experiment_to, ExperimentRecord, ExperimentVerdict, MetricDirection,
    };

    #[test]
    fn autopilot_snapshot_collects_champion_lineage_learnings_and_domain_hook() {
        let dir = std::env::temp_dir().join(format!("watt_autopilot_snap_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let meta_path = dir.join("champion_meta.json");
        fs::write(&meta_path, r#"{"generation":7,"score":0.91}"#).unwrap();
        let learnings_path = dir.join("fleet_learnings.md");
        fs::write(&learnings_path, "# Learnings\n- DeltaNet wins\n").unwrap();

        let rec = ExperimentRecord::new(
            "demo-vertical",
            "main",
            "routing",
            "run-1",
            ExperimentVerdict::Promoted,
            "deltanet",
            0.91,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "auc",
        );
        append_fleet_experiment_to(&dir, &rec).unwrap();

        let cfg = AutopilotCheckConfig::new("demo-vertical", &dir)
            .with_champion_meta(&meta_path)
            .with_fleet_learnings(&learnings_path)
            .with_lineage_dir(&dir);

        let snap = AutopilotSnapshot::collect(
            &cfg,
            None,
            || serde_json::json!({ "db_rows": 4200, "healthy": true }),
        );
        assert_eq!(snap.project, "demo-vertical");
        assert!(snap.champion_meta.is_some());
        assert_eq!(snap.last_lineage_verdict.as_deref(), Some("promoted"));
        assert!(snap.last_lineage_age_secs.is_some());
        assert!(snap.fleet_learnings_present);
        assert!(snap.fleet_learnings_bytes > 0);
        assert_eq!(snap.domain_health["db_rows"], 4200);
        assert!(snap.to_json_pretty().contains("\"demo-vertical\""));

        let _ = fs::remove_dir_all(&dir);
    }
}
