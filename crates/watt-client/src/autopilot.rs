//! Pure-Rust 1-Call Fleet Check (`AutopilotSnapshot`, `v0.9.5`).
//!
//! Replaces duplicated `autopilot_check.py` scripts across all Area21 verticals with one
//! structured snapshot covering git HEAD/dirty state, active Watt training jobs,
//! `champion_meta.json`, last `~/.area21/lineage/<slug>.jsonl` age & verdict,
//! `fleet_learnings.md` presence, and an arbitrary domain health hook closure.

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
    let Some(last_line) = contents.lines().rev().find(|l| !l.trim().is_empty()) else {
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

        let snap = AutopilotSnapshot::collect(&cfg, None, || {
            serde_json::json!({ "db_rows": 4200, "healthy": true })
        });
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
