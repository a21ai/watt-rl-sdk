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

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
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
        }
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

        let (git_head, git_dirty) = inspect_git(&cfg.repo_dir);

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
        let results: Vec<DomainCheckResult> = checks
            .iter()
            .map(|c| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| c.check(&snapshot)))
                    .unwrap_or_else(|_| {
                        DomainCheckResult::new(c.name(), CheckStatus::Fail, "check panicked")
                    })
            })
            .collect();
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
