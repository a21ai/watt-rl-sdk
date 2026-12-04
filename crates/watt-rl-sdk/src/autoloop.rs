//! Autonomous Scheduled Self-Improvement Loop (`watt_rl_sdk::autoloop`).
//!
//! Eliminates external cron / T3 Code agent loops so every business (#1–#100) can
//! continuously export fresh `CF_TAPE` episodes, submit GPU training jobs to Watt
//! Mission Control's official `/sandbox` queue, gate candidates on the sealed lockbox
//! (RL `EvalSummary` and/or custom multi-head AUC / Publish Gate / dual-friction checks),
//! and atomically hot-swap champions (`.wrl6`, `.bin`, `.json`) with zero downtime and
//! instant 1-step rollback — all with **zero external dependencies**.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::embed::push_json_escaped;
use crate::eval::EvalSummary;

/// `true` when the fleet-wide training freeze is on (`v0.9.6`). See
/// [`training_freeze_active_for`] for the per-project form every submission path uses.
#[must_use]
pub fn training_freeze_active() -> bool {
    freeze_with_override(None)
}

/// `true` when training is frozen for `project` (`v0.9.9`): the fleet-wide freeze, or a
/// freeze naming this project.
///
/// - `WATT_TRAINING_FREEZE`: `1`, `true`, `yes`, `on`, `all` or `*` freezes everything; any
///   other value is a comma/space-separated list of project slugs.
/// - `~/.area21/TRAINING_FREEZE` existing freezes everything, whatever it contains (operators
///   write notes in it).
/// - `~/.area21/training_freeze.d/<project-slug>` existing freezes that project (a distinct
///   name: macOS filesystems are case-insensitive, so `training_freeze/` would be the fleet
///   marker).
#[must_use]
pub fn training_freeze_active_for(project: &str) -> bool {
    freeze_with_override(Some(project))
}

fn freeze_with_override(project: Option<&str>) -> bool {
    match FREEZE_OVERRIDE.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    let env = std::env::var_os("WATT_TRAINING_FREEZE");
    let home = std::env::var_os("HOME").map(PathBuf::from);
    training_freeze_for(
        project,
        env.as_deref().and_then(|v| v.to_str()),
        home.as_deref(),
    )
}

static FREEZE_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Process-wide override for the freeze checks: `Some(false)` lets mock-server tests submit
/// while a real freeze marker exists on the host, `Some(true)` forces the freeze, `None`
/// restores env/file detection (`v0.9.6`).
pub fn set_training_freeze_override(value: Option<bool>) {
    let v = match value {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    FREEZE_OVERRIDE.store(v, Ordering::Relaxed);
}

/// Pure form of [`training_freeze_active`] (fleet-wide only).
#[must_use]
pub fn training_freeze_from(env_value: Option<&str>, home: Option<&Path>) -> bool {
    training_freeze_for(None, env_value, home)
}

/// Pure form of [`training_freeze_active_for`]; `project: None` checks only the fleet-wide
/// freeze.
#[must_use]
pub fn training_freeze_for(
    project: Option<&str>,
    env_value: Option<&str>,
    home: Option<&Path>,
) -> bool {
    let slug = project.map(crate::lineage::sanitize_slug);
    let names = |list: &str, slug: &str| {
        list.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|t| !t.is_empty())
            .any(|t| crate::lineage::sanitize_slug(t) == slug)
    };
    if let Some(v) = env_value.map(str::trim).filter(|v| !v.is_empty()) {
        let lower = v.to_ascii_lowercase();
        if matches!(lower.as_str(), "1" | "true" | "yes" | "on" | "all" | "*") {
            return true;
        }
        if slug.as_deref().is_some_and(|s| names(v, s)) {
            return true;
        }
    }
    let Some(home) = home else {
        return false;
    };
    let area = home.join(".area21");
    if area.join("TRAINING_FREEZE").exists() {
        return true;
    }
    slug.is_some_and(|s| area.join("training_freeze.d").join(s).exists())
}

/// Atomically write `bytes` to `path` via a sibling temporary file + `fs::rename`
/// (creating parent directories if needed). Never leaves half-written files on disk.
pub fn atomic_write_bytes(path: impl AsRef<Path>, bytes: &[u8]) -> io::Result<()> {
    let dest = path.as_ref();
    if let Some(parent) = dest.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dest.with_file_name(format!(".{name}.{pid}.{seq}.tmp"));
    let write_res = (|| -> io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    fs::rename(&tmp, dest)
}

/// Deployment stage target for autonomous promotion safety.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TargetStage {
    /// Paper trading / offline simulation.
    Paper,
    /// Passive shadow mode alongside production (default).
    #[default]
    Shadow,
    /// Live capital / live customer actuation (blocked from auto-promotion unless explicitly opted in).
    Live,
}

/// Live tape counters fed into [`RetrainTrigger::should_trigger`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetrainCounts {
    pub total_steps: u64,
    pub total_decisions: u64,
    pub total_events: u64,
    pub total_episodes: u64,
    pub total_delayed_rewards: u64,
}

/// Configuration for a business's autonomous self-improving training loop.
#[derive(Debug, Clone)]
pub struct AutoRetrainConfig {
    /// Stable business / vertical identifier (e.g. `"shreddys"`, `"asg-glass"`, `"quant"`).
    pub vertical_id: String,
    /// Deployment stage (`TargetStage::Live` requires `allow_live_auto_promote = true`).
    pub target_stage: TargetStage,
    /// Safety guard: must be explicitly `true` to allow `ChampionStore` to promote to `Live`.
    pub allow_live_auto_promote: bool,
    /// Champion artifact filename (e.g. `"champion.wrl6"`, `"champion.bin"`, `"champion.json"`).
    pub champion_filename: String,
    /// Minimum newly logged total steps required (`0` disables this threshold).
    pub min_new_steps: u64,
    /// Minimum newly logged `RecordKind::Decision` records (`0` disables).
    pub min_new_decisions: u64,
    /// Minimum newly logged `RecordKind::Event` SSL records (`0` disables).
    pub min_new_events: u64,
    /// Minimum newly completed episodes (prevents 1 noisy spam entity from triggering).
    pub min_new_episodes: u64,
    /// Minimum newly joined delayed rewards (e.g. YouTube 24–72h APV%, closed jobs, shrinkage).
    pub min_new_delayed_rewards: u64,
    /// Minimum wall-clock interval (seconds) between retrains (e.g. `4 * 3600` = 4h).
    pub min_interval_secs: u64,
    /// Optional quiet-hours window `(start_hour_utc, end_hour_utc)` in `0..24` when retrains
    /// are permitted (e.g. `Some((9, 13))` = 2am–6am Mountain). `None` allows any hour.
    pub quiet_hours_utc: Option<(u8, u8)>,
    /// Watt Mission Control base URL (e.g. `"https://watt.area21.io"`).
    pub watt_base_url: String,
    /// Git repository URL cloned by the Watt GPU sandbox.
    pub repo_url: String,
    /// Git branch/ref to train from (e.g. `"main"`).
    pub branch: String,
    /// Training command executed inside the GPU sandbox (defaults to universal `watt_train_v6.py`).
    pub train_cmd: String,
    /// Lockbox promotion gate thresholds for standard RL `EvalSummary`.
    pub min_active_rate: f32,
    pub max_allowed_drawdown: f32,
    /// Minimum improvement in `trimmed_mean_top_k` required to dethrone the current champion.
    pub min_improvement_delta: f32,
}

impl AutoRetrainConfig {
    /// Sensible default for Business #2–#100 using the universal `watt_train_v6.py` trainer.
    #[must_use]
    pub fn default_for(vertical_id: impl Into<String>, repo_url: impl Into<String>) -> Self {
        Self {
            vertical_id: vertical_id.into(),
            target_stage: TargetStage::Shadow,
            allow_live_auto_promote: false,
            champion_filename: "champion.wrl6".into(),
            min_new_steps: 2_500,
            min_new_decisions: 0,
            min_new_events: 0,
            min_new_episodes: 0,
            min_new_delayed_rewards: 0,
            min_interval_secs: 4 * 3600,
            quiet_hours_utc: None,
            watt_base_url: "https://watt.area21.io".into(),
            repo_url: repo_url.into(),
            branch: "main".into(),
            train_cmd: String::new(),
            min_active_rate: 0.25,
            max_allowed_drawdown: 0.20,
            min_improvement_delta: 0.0,
        }
    }

    /// 1-line zero-clone config for canonical `WT02` verticals trained with `watt-puffer train-wt02`
    /// (leaves `repo_url` empty so `SandboxJobSpec::to_json()` omits `"repo"` for zero-clone sandboxes).
    #[must_use]
    pub fn wt02_default(vertical_id: impl Into<String>, stream_id: u16) -> Self {
        let vid = vertical_id.into();
        let train_cmd = format!(
            "watt-puffer train-wt02 --datasets ${{WATT_DATASETS_DIR:-/datasets}}/{vid} --stream {stream_id} --out candidate.wrl6"
        );
        let mut cfg = Self::default_for(vid, "");
        cfg.branch.clear();
        cfg.train_cmd = train_cmd;
        cfg
    }

    /// Preset for event-heavy verticals (e.g. Shreddy's Tacos, ASG Glass, OW API)
    /// that log thousands of SSL events/day with fewer discrete decisions.
    #[must_use]
    pub fn event_driven(
        vertical_id: impl Into<String>,
        repo_url: impl Into<String>,
        min_new_events: u64,
        min_interval_secs: u64,
    ) -> Self {
        let mut cfg = Self::default_for(vertical_id, repo_url);
        cfg.min_new_steps = 0;
        cfg.min_new_decisions = 0;
        cfg.min_new_episodes = 0;
        cfg.min_new_events = min_new_events;
        cfg.min_interval_secs = min_interval_secs;
        cfg
    }
}

/// Persistent cadence tracker deciding when a business should trigger its next GPU retrain.
///
/// Serializes to a fixed 56-byte LE blob for RocksDB `CF_RL_STATE` with `0` heap allocations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetrainTrigger {
    pub last_train_ts_ms: i64,
    pub last_counts: RetrainCounts,
    pub runs_completed: u64,
}

impl RetrainTrigger {
    pub const ENCODED_BYTES: usize = 56;

    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_train_ts_ms: 0,
            last_counts: RetrainCounts {
                total_steps: 0,
                total_decisions: 0,
                total_events: 0,
                total_episodes: 0,
                total_delayed_rewards: 0,
            },
            runs_completed: 0,
        }
    }

    /// Returns `true` when ALL configured count thresholds, `min_interval_secs`, and
    /// `quiet_hours_utc` (if set) are satisfied (`0` allocations).
    #[inline]
    #[must_use]
    pub const fn should_trigger(
        &self,
        cfg: &AutoRetrainConfig,
        counts: RetrainCounts,
        now_ms: i64,
    ) -> bool {
        self.explain_skip(cfg, counts, now_ms).is_none()
    }

    /// Returns `None` if ready to trigger, or a static reason string explaining which
    /// gate blocked the retrain (`0` allocations, ideal for structured telemetry).
    #[inline]
    #[must_use]
    pub const fn explain_skip(
        &self,
        cfg: &AutoRetrainConfig,
        counts: RetrainCounts,
        now_ms: i64,
    ) -> Option<&'static str> {
        if counts
            .total_steps
            .saturating_sub(self.last_counts.total_steps)
            < cfg.min_new_steps
        {
            return Some("min_new_steps_not_met");
        }
        if counts
            .total_decisions
            .saturating_sub(self.last_counts.total_decisions)
            < cfg.min_new_decisions
        {
            return Some("min_new_decisions_not_met");
        }
        if counts
            .total_events
            .saturating_sub(self.last_counts.total_events)
            < cfg.min_new_events
        {
            return Some("min_new_events_not_met");
        }
        if counts
            .total_episodes
            .saturating_sub(self.last_counts.total_episodes)
            < cfg.min_new_episodes
        {
            return Some("min_new_episodes_not_met");
        }
        if counts
            .total_delayed_rewards
            .saturating_sub(self.last_counts.total_delayed_rewards)
            < cfg.min_new_delayed_rewards
        {
            return Some("min_new_delayed_rewards_not_met");
        }
        if let Some((start_h, end_h)) = cfg.quiet_hours_utc {
            let hour = ((now_ms.div_euclid(3_600_000)) % 24) as u8;
            let in_window = if start_h <= end_h {
                hour >= start_h && hour < end_h
            } else {
                hour >= start_h || hour < end_h
            };
            if !in_window {
                return Some("outside_quiet_hours_utc");
            }
        }
        if self.last_train_ts_ms == 0 {
            return None;
        }
        let elapsed_ms = now_ms.saturating_sub(self.last_train_ts_ms);
        if elapsed_ms < (cfg.min_interval_secs as i64).saturating_mul(1_000) {
            return Some("min_interval_not_elapsed");
        }
        None
    }

    /// Record a completed trigger so restarts resume cleanly without double-submitting.
    #[inline]
    pub fn record_triggered(&mut self, counts: RetrainCounts, now_ms: i64) {
        self.last_counts = counts;
        self.last_train_ts_ms = now_ms;
        self.runs_completed = self.runs_completed.saturating_add(1);
    }

    /// Encode trigger state into a fixed 56-byte LE blob for RocksDB `CF_RL_STATE` (`0` allocs).
    #[inline]
    #[must_use]
    pub fn to_bytes(&self) -> [u8; Self::ENCODED_BYTES] {
        let mut out = [0u8; Self::ENCODED_BYTES];
        out[0..8].copy_from_slice(&self.last_train_ts_ms.to_le_bytes());
        out[8..16].copy_from_slice(&self.last_counts.total_steps.to_le_bytes());
        out[16..24].copy_from_slice(&self.last_counts.total_decisions.to_le_bytes());
        out[24..32].copy_from_slice(&self.last_counts.total_events.to_le_bytes());
        out[32..40].copy_from_slice(&self.last_counts.total_episodes.to_le_bytes());
        out[40..48].copy_from_slice(&self.last_counts.total_delayed_rewards.to_le_bytes());
        out[48..56].copy_from_slice(&self.runs_completed.to_le_bytes());
        out
    }

    /// Decode trigger state from a 56-byte LE blob (`0` allocs).
    #[inline]
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::ENCODED_BYTES {
            return None;
        }
        Some(Self {
            last_train_ts_ms: i64::from_le_bytes(bytes[0..8].try_into().ok()?),
            last_counts: RetrainCounts {
                total_steps: u64::from_le_bytes(bytes[8..16].try_into().ok()?),
                total_decisions: u64::from_le_bytes(bytes[16..24].try_into().ok()?),
                total_events: u64::from_le_bytes(bytes[24..32].try_into().ok()?),
                total_episodes: u64::from_le_bytes(bytes[32..40].try_into().ok()?),
                total_delayed_rewards: u64::from_le_bytes(bytes[40..48].try_into().ok()?),
            },
            runs_completed: u64::from_le_bytes(bytes[48..56].try_into().ok()?),
        })
    }
}

/// Official Watt Mission Control `/sandbox` GPU training job payload (zero external deps).
///
/// Supports both k8s HTTP pull/callback (`dataset_url` + `champion_callback_url`) AND
/// local/offline GPU sandbox workflows (`dataset_mount`, `vendor_dir`, `seeds`, `max_preempt_retries`).
#[derive(Debug, Clone)]
pub struct SandboxJobSpec {
    pub vertical_id: String,
    pub repo_url: String,
    pub branch: String,
    /// Sandbox container image name (defaults to `"rust-rl"` for `watt-mc`'s `/v1/sandbox/jobs`).
    pub image: String,
    pub command: String,
    pub gpu: bool,
    pub min_vram_gb: u32,
    pub timeout_secs: u64,
    pub max_preempt_retries: u32,
    pub seeds: Vec<u64>,
    pub dataset_url: Option<String>,
    /// Optional content-addressed R2 `DatasetManifest` URL for automatic read-only
    /// NVMe LRU mounting at `/datasets/<vertical_id>` inside GPU sandboxes.
    pub dataset_manifest_url: Option<String>,
    pub champion_callback_url: Option<String>,
    pub callback_bearer_env: Option<String>,
    pub dataset_mount: Option<String>,
    pub vendor_dir: Option<String>,
    pub artifact_paths: Vec<String>,
}

impl SandboxJobSpec {
    /// Build a `/sandbox` job spec directly from an [`AutoRetrainConfig`].
    #[must_use]
    pub fn from_config(cfg: &AutoRetrainConfig, timeout_secs: u64) -> Self {
        Self {
            vertical_id: cfg.vertical_id.clone(),
            repo_url: cfg.repo_url.clone(),
            branch: cfg.branch.clone(),
            image: "rust-rl".into(),
            command: cfg.train_cmd.clone(),
            gpu: true,
            min_vram_gb: 8,
            timeout_secs,
            max_preempt_retries: 2,
            seeds: vec![42],
            dataset_url: None,
            dataset_manifest_url: None,
            champion_callback_url: None,
            callback_bearer_env: None,
            dataset_mount: None,
            vendor_dir: None,
            artifact_paths: vec!["candidate.wrl6".into(), "eval.json".into()],
        }
    }

    /// Serialize to a compact JSON body ready for `POST {watt_base_url}/sandbox`.
    ///
    /// Omits `"repo"` (and empty `"branch"`) when `repo_url` is empty, enabling zero-clone
    /// GPU sandbox execution (e.g. `watt-puffer train-wt02` or prebuilt `env.so` shards).
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\"name\":\"autoloop-");
        push_json_escaped(&mut out, &self.vertical_id);
        out.push('"');
        if !self.repo_url.trim().is_empty() {
            out.push_str(",\"repo\":\"");
            push_json_escaped(&mut out, &self.repo_url);
            out.push('"');
        }
        if !self.branch.trim().is_empty() {
            out.push_str(",\"branch\":\"");
            push_json_escaped(&mut out, &self.branch);
            out.push('"');
        }
        out.push_str(",\"image\":\"");
        push_json_escaped(&mut out, &self.image);
        out.push_str("\",\"command\":\"");
        push_json_escaped(&mut out, &self.command);
        out.push_str("\",\"gpu\":");
        out.push_str(if self.gpu { "true" } else { "false" });
        out.push_str(",\"min_vram_gb\":");
        out.push_str(&self.min_vram_gb.to_string());
        out.push_str(",\"timeout_secs\":");
        out.push_str(&self.timeout_secs.to_string());
        out.push_str(",\"max_preempt_retries\":");
        out.push_str(&self.max_preempt_retries.to_string());
        out.push_str(",\"seeds\":[");
        for (i, s) in self.seeds.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&s.to_string());
        }
        out.push(']');
        if let Some(u) = &self.dataset_url {
            out.push_str(",\"dataset_url\":\"");
            push_json_escaped(&mut out, u);
            out.push('"');
        }
        if let Some(u) = &self.dataset_manifest_url {
            out.push_str(",\"dataset_manifest_url\":\"");
            push_json_escaped(&mut out, u);
            out.push('"');
        }
        if let Some(u) = &self.champion_callback_url {
            out.push_str(",\"champion_callback_url\":\"");
            push_json_escaped(&mut out, u);
            out.push('"');
        }
        if let Some(e) = &self.callback_bearer_env {
            out.push_str(",\"callback_bearer_env\":\"");
            push_json_escaped(&mut out, e);
            out.push('"');
        }
        if let Some(m) = &self.dataset_mount {
            out.push_str(",\"dataset_mount\":\"");
            push_json_escaped(&mut out, m);
            out.push('"');
        }
        if let Some(v) = &self.vendor_dir {
            out.push_str(",\"vendor_dir\":\"");
            push_json_escaped(&mut out, v);
            out.push('"');
        }
        out.push_str(",\"artifact_paths\":[");
        for (i, p) in self.artifact_paths.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            push_json_escaped(&mut out, p);
            out.push('"');
        }
        out.push_str("]}");
        out
    }
}

/// Result of evaluating a newly trained candidate against the incumbent champion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromoteOutcome {
    /// Candidate passed all gates, beat the incumbent, and was atomically swapped live.
    Promoted { generation: u64 },
    /// Blocked because `target_stage == TargetStage::Live` without `allow_live_auto_promote`.
    RejectedLiveGuard,
    /// Candidate failed `EvalSummary::passes_lockbox_gate` or custom domain gate.
    RejectedLockboxGate,
    /// Candidate passed the gate but did not beat the incumbent by `min_improvement_delta`.
    RejectedDidNotBeatChampion,
    /// Candidate strictly beat the incumbent's scalar score but the paired evidence
    /// (`LcbGate`) was inconclusive: kept as a contender, not promoted (`v0.9.6`).
    Held,
    /// The ledger has a promoted incumbent this store has never seen and no incumbent score was
    /// given, so the candidate cannot be compared. Seed the store
    /// ([`ChampionStore::seed_from_ledger`]) or pass the incumbent's score (`v0.9.6`).
    Unseeded,
}

/// Inputs for [`ChampionStore::promote_if_strictly_better`] /
/// [`ChampionStore::promote_if_lcb_and_strictly_better`] (`v0.9.6`).
///
/// Every score and return series must come from the **current** sealed lockbox: re-score the
/// incumbent on it instead of reusing its historical score.
#[derive(Debug, Clone, Copy)]
pub struct RescoredPromote<'a> {
    pub candidate_bytes: &'a [u8],
    /// Candidate scalar lockbox metric.
    pub candidate_score: f64,
    /// Incumbent re-scored on the same current lockbox (`None` only when no champion exists).
    pub incumbent_score: Option<f64>,
    pub direction: crate::lineage::MetricDirection,
    /// Paired per-sample candidate returns (used only by the LCB variant).
    pub candidate_returns: &'a [f32],
    /// Paired per-sample incumbent returns on the same samples (used only by the LCB variant).
    pub incumbent_returns: &'a [f32],
    /// Ledger counter scope (default per `(project, model, capability)`).
    pub counter_scope: crate::lineage::CounterScope,
}

impl<'a> RescoredPromote<'a> {
    #[must_use]
    pub fn new(
        candidate_bytes: &'a [u8],
        candidate_score: f64,
        incumbent_score: Option<f64>,
        direction: crate::lineage::MetricDirection,
    ) -> Self {
        Self {
            candidate_bytes,
            candidate_score,
            incumbent_score,
            direction,
            candidate_returns: &[],
            incumbent_returns: &[],
            counter_scope: crate::lineage::CounterScope::Capability,
        }
    }

    #[must_use]
    pub const fn with_paired_returns(mut self, candidate: &'a [f32], incumbent: &'a [f32]) -> Self {
        self.candidate_returns = candidate;
        self.incumbent_returns = incumbent;
        self
    }

    #[must_use]
    pub const fn with_counter_scope(mut self, scope: crate::lineage::CounterScope) -> Self {
        self.counter_scope = scope;
        self
    }
}

/// Typed scores stored in `champion_meta.json` (`v0.9.6`).
///
/// `lockbox_score` (sealed-lockbox metric at promotion) and `live_score` (rolling production
/// metric) are separate fields so promote gates and incumbent reads never compare different
/// metrics. `paired_delta_mean` is the mean paired candidate−incumbent delta from an
/// [`crate::metrics::LcbGate`], which is not a score at all.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChampionScores {
    pub lockbox_score: Option<f64>,
    pub live_score: Option<f64>,
    /// Metric label, e.g. `"daily_mape"`, `"roc_auc"` (same string as the ledger `metric_desc`).
    pub metric: Option<String>,
    pub direction: Option<crate::lineage::MetricDirection>,
    pub paired_delta_mean: Option<f64>,
}

impl ChampionScores {
    /// Lockbox score for `metric` in `direction`.
    #[must_use]
    pub fn lockbox(
        score: f64,
        metric: impl Into<String>,
        direction: crate::lineage::MetricDirection,
    ) -> Self {
        Self {
            lockbox_score: Some(score),
            metric: Some(metric.into()),
            direction: Some(direction),
            ..Self::default()
        }
    }
}

/// Parsed `champion_meta.json` (`v0.9.6`, see [`ChampionStore::read_meta`]).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChampionMeta {
    pub generation: u64,
    pub filename: String,
    /// Project slug (`v0.9.6` one-model-per-project).
    pub project: Option<String>,
    /// Generic project model name (e.g. `"Roswell"`); generations read `"<Name> Gen N"`.
    pub model_name: Option<String>,
    /// Architecture metadata (e.g. `"deltanet"`).
    pub arch: Option<String>,
    /// Serving decision-gate thresholds (`v0.9.6`; look up with
    /// [`crate::fleet::DecisionGates::require`], which fails closed).
    pub gates: crate::fleet::DecisionGates,
    pub bytes: u64,
    pub scores: ChampionScores,
    /// Untyped `score` from a pre-`v0.9.6` meta file (lockbox, live, or a paired delta:
    /// unknown). Never used as a lockbox score.
    pub legacy_score: Option<f64>,
    pub live_score_ts_ms: Option<i64>,
    pub rollback: bool,
    pub seeded_from_ledger: bool,
}

impl ChampionMeta {
    /// The stored lockbox score, but only when it was recorded for the same `metric` and
    /// `direction`; otherwise `None` (re-score the incumbent instead).
    #[must_use]
    pub fn comparable_lockbox_score(
        &self,
        metric: &str,
        direction: crate::lineage::MetricDirection,
    ) -> Option<f64> {
        (self.scores.metric.as_deref() == Some(metric) && self.scores.direction == Some(direction))
            .then_some(self.scores.lockbox_score)
            .flatten()
    }

    fn to_json(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(256);
        let _ = write!(out, "{{\"generation\":{},\"filename\":\"", self.generation);
        push_json_escaped(&mut out, &self.filename);
        let _ = write!(out, "\",\"bytes\":{}", self.bytes);
        for (k, v) in [
            ("project", &self.project),
            ("model_name", &self.model_name),
            ("arch", &self.arch),
        ] {
            if let Some(v) = v {
                let _ = write!(out, ",\"{k}\":\"");
                push_json_escaped(&mut out, v);
                out.push('"');
            }
        }
        let num = |out: &mut String, k: &str, v: Option<f64>| match v.filter(|x| x.is_finite()) {
            Some(x) => {
                let _ = write!(out, ",\"{k}\":{x}");
            }
            None => {
                let _ = write!(out, ",\"{k}\":null");
            }
        };
        if !self.gates.is_empty() {
            out.push_str(",\"gates\":");
            out.push_str(&self.gates.to_json_object());
        }
        num(&mut out, "lockbox_score", self.scores.lockbox_score);
        num(&mut out, "live_score", self.scores.live_score);
        if let Some(ts) = self.live_score_ts_ms {
            let _ = write!(out, ",\"live_score_ts_ms\":{ts}");
        }
        num(&mut out, "paired_delta_mean", self.scores.paired_delta_mean);
        out.push_str(",\"metric\":");
        match &self.scores.metric {
            Some(m) => {
                out.push('"');
                push_json_escaped(&mut out, m);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        out.push_str(",\"direction\":");
        match self.scores.direction {
            Some(d) => {
                let _ = write!(out, "\"{}\"", d.as_str());
            }
            None => out.push_str("null"),
        }
        // Legacy readers: `score` only ever carries the lockbox score now.
        if let Some(x) = self.scores.lockbox_score.filter(|x| x.is_finite()) {
            let _ = write!(out, ",\"score\":{x}");
        }
        if self.rollback {
            out.push_str(",\"rollback\":true");
        }
        if self.seeded_from_ledger {
            out.push_str(",\"seeded_from_ledger\":true");
        }
        out.push_str("}\n");
        out
    }

    fn parse(src: &str) -> Self {
        use crate::lineage::{
            extract_f64_field as f, extract_str_field as st, extract_u64_field as u,
        };
        let typed = src.contains("\"lockbox_score\":") || src.contains("\"live_score\":");
        Self {
            generation: u(src, "\"generation\":").unwrap_or(0),
            filename: st(src, "\"filename\":").unwrap_or_default(),
            project: st(src, "\"project\":"),
            model_name: st(src, "\"model_name\":"),
            arch: st(src, "\"arch\":"),
            gates: crate::fleet::DecisionGates::from_json_field(src).unwrap_or_default(),
            bytes: u(src, "\"bytes\":").unwrap_or(0),
            scores: ChampionScores {
                lockbox_score: f(src, "\"lockbox_score\":"),
                live_score: f(src, "\"live_score\":"),
                metric: st(src, "\"metric\":"),
                direction: st(src, "\"direction\":")
                    .map(|d| crate::lineage::MetricDirection::parse_str(&d)),
                paired_delta_mean: f(src, "\"paired_delta_mean\":"),
            },
            legacy_score: if typed { None } else { f(src, "\"score\":") },
            live_score_ts_ms: f(src, "\"live_score_ts_ms\":").map(|v| v as i64),
            rollback: src.contains("\"rollback\":true"),
            seeded_from_ledger: src.contains("\"seeded_from_ledger\":true"),
        }
    }
}

/// Arguments for [`ChampionStore::promote_if_better_with_lineage`] (`v0.9.6`).
#[derive(Debug, Clone, Copy)]
pub struct LineagePromote<'a> {
    pub candidate_bytes: &'a [u8],
    pub candidate_returns: &'a [f32],
    pub incumbent_returns: &'a [f32],
    pub gate: &'a crate::metrics::LcbGate,
    pub experiment: &'a crate::lineage::ExperimentRecord,
    /// Ledger directory (`None` = [`crate::lineage::fleet_lineage_dir`]).
    pub lineage_dir: Option<&'a Path>,
}

/// Result of a strict promotion attempt (`v0.9.6`).
#[derive(Debug, Clone)]
pub struct PromoteDecision {
    pub outcome: PromoteOutcome,
    /// Ledger verdict (`Promoted`, `Held` for live-guarded winners, `Rejected` otherwise).
    pub verdict: crate::lineage::ExperimentVerdict,
    /// Whether the candidate strictly beat the re-scored incumbent.
    pub beat_incumbent: bool,
    /// Paired LCB verdict when an [`crate::metrics::LcbGate`] was applied.
    pub lcb: Option<crate::metrics::LcbGateVerdict>,
    /// Finalized ledger record (persisted when a `lineage_dir` was given).
    pub record: crate::lineage::ExperimentRecord,
}

#[derive(Debug, Default)]
struct PollCache {
    mtime_ns: AtomicU64,
    size: AtomicU64,
    generation: AtomicU64,
}

fn parse_generation_bytes(bytes: &[u8]) -> u64 {
    const NEEDLE: &[u8] = b"\"generation\":";
    let Some(pos) = bytes.windows(NEEDLE.len()).position(|w| w == NEEDLE) else {
        return 0;
    };
    let mut i = pos + NEEDLE.len();
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut val = 0u64;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val
            .saturating_mul(10)
            .saturating_add((bytes[i] - b'0') as u64);
        i += 1;
    }
    val
}

fn read_generation_zero_alloc(path: &Path) -> u64 {
    let Ok(mut f) = File::open(path) else {
        return 0;
    };
    let mut buf = [0u8; 512];
    let Ok(n) = f.read(&mut buf) else {
        return 0;
    };
    parse_generation_bytes(&buf[..n])
}

fn metadata_stamp(path: &Path) -> Option<(u64, u64)> {
    let meta = fs::metadata(path).ok()?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64);
    Some((mtime_ns, meta.len()))
}

/// Format-agnostic atomic on-disk champion checkpoint manager (`champion.{wrl6,bin,json}` +
/// `prev_*` 1-step rollback + monotonic generation counter for zero-downtime hot-reload).
///
/// Safe on `readOnlyRootFilesystem: true` k8s PVCs: writes temp files in the same directory
/// and renames the weights **before** updating `champion_meta.json`.
#[derive(Debug, Clone)]
pub struct ChampionStore {
    dir: PathBuf,
    filename: String,
    champion_path: PathBuf,
    meta_path: PathBuf,
    poll_cache: Arc<PollCache>,
    ledger: Option<Arc<LedgerBinding>>,
}

/// Binds a [`ChampionStore`] to its project ledger so **every** install path (AutoLoop
/// promotion, manual install, `R2ChampionWatcher`) appends a `promoted` row (`v0.9.6`).
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerBinding {
    pub lineage_dir: PathBuf,
    pub model: crate::fleet::ModelId,
    /// Capabilities (heads) of the model; one row is written per capability.
    pub capabilities: Vec<String>,
    /// Lockbox metric label recorded with installs that carry no typed metric.
    pub metric: String,
    pub direction: crate::lineage::MetricDirection,
}

impl ChampionStore {
    /// Open a champion directory using the default `"champion.wrl6"` filename.
    pub fn open(dir: impl AsRef<Path>) -> io::Result<Self> {
        Self::open_with_filename(dir, "champion.wrl6")
    }

    /// Open a champion directory with a custom filename (e.g. `"champion.bin"`, `"champion.json"`).
    pub fn open_with_filename(
        dir: impl AsRef<Path>,
        filename: impl Into<String>,
    ) -> io::Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let filename = filename.into();
        let champion_path = dir.join(&filename);
        let meta_path = dir.join("champion_meta.json");
        Ok(Self {
            dir,
            filename,
            champion_path,
            meta_path,
            poll_cache: Arc::new(PollCache::default()),
            ledger: None,
        })
    }

    /// Append a `promoted` ledger row (per capability) on every install through this store,
    /// unless the ledger already has a promotion for that generation (e.g. written by the
    /// producer before an `R2ChampionWatcher` install) (`v0.9.6`).
    #[must_use]
    pub fn with_ledger(mut self, binding: LedgerBinding) -> Self {
        self.ledger = Some(Arc::new(binding));
        self
    }

    /// The bound ledger, if any.
    #[must_use]
    pub fn ledger(&self) -> Option<&LedgerBinding> {
        self.ledger.as_deref()
    }

    /// Write `promoted` ledger rows for the champion currently on disk if the ledger has no
    /// promotion for its generation (backfill for champions installed outside the ledger,
    /// e.g. Shreddy's Intraday Gen 2, `v0.9.6`). Returns the rows written.
    pub fn backfill_ledger(
        &self,
        run_id: &str,
    ) -> io::Result<Vec<crate::lineage::ExperimentRecord>> {
        if !self.champion_path.exists() {
            return Ok(Vec::new());
        }
        let meta = self.read_meta().unwrap_or_default();
        let generation = self.champion_generation().max(meta.generation).max(1);
        let bytes = fs::read(&self.champion_path)?;
        self.append_install_rows(&bytes, &meta, generation, run_id, true)
    }

    fn append_install_rows(
        &self,
        bytes: &[u8],
        meta: &ChampionMeta,
        generation: u64,
        run_id: &str,
        backfill: bool,
    ) -> io::Result<Vec<crate::lineage::ExperimentRecord>> {
        use crate::lineage::{ExperimentRecord, ExperimentVerdict};
        let Some(b) = self.ledger.as_deref() else {
            return Ok(Vec::new());
        };
        let (_, ledger_gen) = crate::lineage::fleet_counters_in(
            &b.lineage_dir,
            &b.model.project,
            &b.model.name,
            None,
        );
        if ledger_gen >= generation {
            return Ok(Vec::new());
        }
        let arch = meta
            .arch
            .clone()
            .unwrap_or_else(|| crate::meta::detect_arch_label(bytes).to_string());
        let metric = meta
            .scores
            .metric
            .clone()
            .unwrap_or_else(|| b.metric.clone());
        let desc = match (meta.scores.lockbox_score.is_some(), backfill) {
            (_, true) => format!("{metric} (backfill)"),
            (false, false) => format!("{metric} (unscored install)"),
            (true, false) => metric,
        };
        let score = meta.scores.lockbox_score.unwrap_or(f64::NAN);
        let mut out = Vec::with_capacity(b.capabilities.len());
        for cap in &b.capabilities {
            let mut rec = ExperimentRecord::new(
                &b.model.project,
                &b.model.name,
                cap,
                run_id,
                ExperimentVerdict::Promoted,
                &arch,
                score,
                score,
                None,
                meta.scores.direction.unwrap_or(b.direction),
                &desc,
            );
            rec.generation = generation;
            rec.live_baseline = None;
            out.push(crate::lineage::append_fleet_experiment_scoped_to(
                &b.lineage_dir,
                &rec,
                crate::lineage::CounterScope::Model,
            )?);
        }
        Ok(out)
    }

    #[inline]
    #[must_use]
    pub fn champion_path(&self) -> PathBuf {
        self.champion_path.clone()
    }

    /// Directory holding the champion, `prev_*` backup, and `champion_meta.json` (`v0.9.6`).
    #[inline]
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    #[inline]
    #[must_use]
    pub fn prev_champion_path(&self) -> PathBuf {
        self.dir.join(format!("prev_{}", self.filename))
    }

    #[inline]
    #[must_use]
    pub fn meta_path(&self) -> PathBuf {
        self.meta_path.clone()
    }

    /// Read the current monotonic champion generation (`0` if none promoted yet).
    #[must_use]
    pub fn champion_generation(&self) -> u64 {
        let Some((mtime_ns, size)) = metadata_stamp(&self.meta_path) else {
            return 0;
        };
        if mtime_ns != 0
            && self.poll_cache.mtime_ns.load(Ordering::Relaxed) == mtime_ns
            && self.poll_cache.size.load(Ordering::Relaxed) == size
        {
            return self.poll_cache.generation.load(Ordering::Relaxed);
        }
        let gen = read_generation_zero_alloc(&self.meta_path);
        self.poll_cache.generation.store(gen, Ordering::Relaxed);
        self.poll_cache.size.store(size, Ordering::Relaxed);
        self.poll_cache.mtime_ns.store(mtime_ns, Ordering::Release);
        gen
    }

    /// Zero-downtime, zero-allocation hot-reload poll: returns `Some(champion_path)` when a
    /// newer generation has been atomically promoted, updating `last_seen_gen` in place.
    ///
    /// When `champion_meta.json` mtime/size is unchanged, completes in a single `stat()` syscall
    /// with **`0` heap allocations**.
    #[must_use]
    pub fn poll_reload(&self, last_seen_gen: &mut u64) -> Option<PathBuf> {
        let cur = self.champion_generation();
        if cur > *last_seen_gen && self.champion_path.exists() {
            *last_seen_gen = cur;
            Some(self.champion_path.clone())
        } else {
            None
        }
    }

    /// Atomically promote `candidate_bytes` using the standard RL `EvalSummary` lockbox gate.
    pub fn promote_if_better(
        &self,
        cfg: &AutoRetrainConfig,
        candidate_bytes: &[u8],
        candidate_eval: &EvalSummary,
        incumbent_eval: Option<&EvalSummary>,
    ) -> io::Result<PromoteOutcome> {
        if cfg.target_stage == TargetStage::Live && !cfg.allow_live_auto_promote {
            return Ok(PromoteOutcome::RejectedLiveGuard);
        }
        if !candidate_eval.passes_lockbox_gate(cfg.min_active_rate, cfg.max_allowed_drawdown) {
            return Ok(PromoteOutcome::RejectedLockboxGate);
        }
        if let Some(inc) = incumbent_eval {
            // v0.9.6: strict beat. Ties (and NaN) never promote, even with the default
            // `min_improvement_delta = 0.0`.
            let target = inc.trimmed_mean_top_k + cfg.min_improvement_delta;
            if candidate_eval.trimmed_mean_top_k.partial_cmp(&target)
                != Some(std::cmp::Ordering::Greater)
            {
                return Ok(PromoteOutcome::RejectedDidNotBeatChampion);
            }
        }
        let gen = self.atomic_write_champion(
            candidate_bytes,
            &ChampionScores {
                lockbox_score: Some(f64::from(candidate_eval.trimmed_mean_top_k)),
                metric: Some("trimmed_mean_top_k".to_string()),
                direction: Some(crate::lineage::MetricDirection::HigherIsBetter),
                ..ChampionScores::default()
            },
        )?;
        Ok(PromoteOutcome::Promoted { generation: gen })
    }

    /// Atomically promote `candidate_bytes` gated by a custom domain predicate (e.g. ASG multi-head
    /// AUC delta, Clip-RL Publish Gate, Quant dual-friction gate).
    ///
    /// `v0.9.6`: the candidate must also **strictly beat** `incumbent_score` (the incumbent
    /// re-scored on the current lockbox) in `direction`; ties and `NaN` lose. `None` is only valid
    /// when no champion exists on disk.
    pub fn try_promote_with_gate(
        &self,
        cfg: &AutoRetrainConfig,
        candidate_bytes: &[u8],
        score: f32,
        incumbent_score: Option<f32>,
        direction: crate::lineage::MetricDirection,
        domain_gate: impl FnOnce() -> bool,
    ) -> io::Result<PromoteOutcome> {
        if cfg.target_stage == TargetStage::Live && !cfg.allow_live_auto_promote {
            return Ok(PromoteOutcome::RejectedLiveGuard);
        }
        if incumbent_score.is_none() && self.champion_path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a champion exists on disk: pass its score re-evaluated on the current lockbox",
            ));
        }
        if !crate::lineage::strictly_beats(
            f64::from(score),
            incumbent_score.map(f64::from),
            direction,
        ) {
            return Ok(PromoteOutcome::RejectedDidNotBeatChampion);
        }
        if !domain_gate() {
            return Ok(PromoteOutcome::RejectedLockboxGate);
        }
        let gen = self.atomic_write_champion(
            candidate_bytes,
            &ChampionScores {
                lockbox_score: Some(f64::from(score)),
                direction: Some(direction),
                ..ChampionScores::default()
            },
        )?;
        Ok(PromoteOutcome::Promoted { generation: gen })
    }

    /// One-call atomic promotion + Fleet Experiment Ledger logging (`v0.9.5`, args struct in
    /// `v0.9.6`):
    ///
    /// 1. Evaluates paired `(candidate_returns, incumbent_returns)` against `req.gate`.
    /// 2. If promoted (and permitted by `cfg.target_stage`), atomically swaps the champion
    ///    checkpoint (`tmp -> rename`) and updates `champion_meta.json`.
    /// 3. Appends the finalized [`crate::lineage::ExperimentRecord`] (`promoted`, `held` on live
    ///    guard, or `rejected`) to `req.lineage_dir` (default `~/.area21/lineage`).
    ///
    /// Prefer [`Self::promote_if_lcb_and_strictly_better`], which also requires a strict scalar
    /// beat over the incumbent re-scored on the current lockbox.
    pub fn promote_if_better_with_lineage(
        &self,
        cfg: &AutoRetrainConfig,
        req: &LineagePromote<'_>,
    ) -> io::Result<(
        PromoteOutcome,
        crate::metrics::LcbGateVerdict,
        crate::lineage::ExperimentRecord,
    )> {
        let default_dir;
        let lineage_dir = match req.lineage_dir {
            Some(d) => d,
            None => {
                default_dir = crate::lineage::fleet_lineage_dir();
                default_dir.as_path()
            }
        };
        let LineagePromote {
            candidate_bytes,
            candidate_returns,
            incumbent_returns,
            gate,
            experiment,
            ..
        } = *req;
        // v0.9.6: the promoted generation is `max(store, ledger) + 1`, so an unseeded or
        // restored store never writes a generation the ledger has already used.
        let ledger_gen = crate::lineage::fleet_counters_in(
            lineage_dir,
            &experiment.project,
            &experiment.model,
            Some(&experiment.capability),
        )
        .1;
        let incumbent_gen = self.champion_generation().max(ledger_gen);
        let verdict = gate.evaluate_paired(candidate_returns, incumbent_returns);
        let outcome = if cfg.target_stage == TargetStage::Live && !cfg.allow_live_auto_promote {
            PromoteOutcome::RejectedLiveGuard
        } else if !verdict.passed && verdict.mean > 0.0 {
            // Better on average but the paired evidence is inconclusive: a contender, not a loss.
            PromoteOutcome::Held
        } else if !verdict.passed {
            PromoteOutcome::RejectedDidNotBeatChampion
        } else {
            let lockbox = experiment.score;
            let generation = self.install_scored_quiet(
                candidate_bytes,
                &ChampionScores {
                    lockbox_score: lockbox.is_finite().then_some(lockbox),
                    live_score: None,
                    metric: Some(experiment.metric_desc.clone()),
                    direction: Some(experiment.direction),
                    paired_delta_mean: Some(f64::from(verdict.mean)),
                },
                Some(incumbent_gen + 1),
            )?;
            PromoteOutcome::Promoted { generation }
        };
        let mut rec = experiment.clone();
        match outcome {
            PromoteOutcome::Promoted { generation } => {
                rec.verdict = crate::lineage::ExperimentVerdict::Promoted;
                rec.generation = generation;
            }
            PromoteOutcome::RejectedLiveGuard | PromoteOutcome::Held => {
                rec.verdict = crate::lineage::ExperimentVerdict::Held;
                rec.generation = incumbent_gen;
            }
            _ => {
                rec.verdict = crate::lineage::ExperimentVerdict::Rejected;
                rec.generation = incumbent_gen;
            }
        }
        if rec.arch.is_empty() {
            rec.arch = crate::meta::detect_arch_label(candidate_bytes).to_string();
        }
        let persisted = crate::lineage::append_fleet_experiment_to(lineage_dir, &rec)?;
        Ok((outcome, verdict, persisted))
    }

    /// Strict promotion gate against the incumbent **re-scored on the current lockbox**
    /// (`v0.9.6`).
    ///
    /// Promotes only when `req.candidate_score` strictly beats `req.incumbent_score` in
    /// `req.direction` (ties and `NaN` lose; see [`crate::lineage::strictly_beats`]). Never
    /// compares against a historical max or a static baseline.
    ///
    /// - `req.incumbent_score == None` is only accepted when no champion exists on disk yet;
    ///   otherwise returns `ErrorKind::InvalidInput` (re-score the incumbent first).
    /// - Live-guarded candidates are recorded as `held`, losers as `rejected`.
    /// - When `lineage_dir` is `Some`, appends the finalized record to that ledger directory
    ///   (`~/.area21/lineage` via [`crate::lineage::fleet_lineage_dir`] is the usual choice).
    ///   The promoted `generation` is `max(store, ledger) + 1`, so an unseeded store can never
    ///   write a duplicate generation into a ledger that is already ahead.
    pub fn promote_if_strictly_better(
        &self,
        cfg: &AutoRetrainConfig,
        req: &RescoredPromote<'_>,
        experiment: &crate::lineage::ExperimentRecord,
        lineage_dir: Option<&Path>,
    ) -> io::Result<PromoteDecision> {
        self.promote_rescored(cfg, req, None, experiment, lineage_dir)
    }

    /// [`Self::promote_if_strictly_better`] plus the paired [`crate::metrics::LcbGate`] over
    /// `(req.candidate_returns, req.incumbent_returns)` (`v0.9.6`). Both gates must pass; the
    /// paired returns must come from the same current lockbox as the scalar scores.
    pub fn promote_if_lcb_and_strictly_better(
        &self,
        cfg: &AutoRetrainConfig,
        req: &RescoredPromote<'_>,
        gate: &crate::metrics::LcbGate,
        experiment: &crate::lineage::ExperimentRecord,
        lineage_dir: Option<&Path>,
    ) -> io::Result<PromoteDecision> {
        self.promote_rescored(cfg, req, Some(gate), experiment, lineage_dir)
    }

    /// Promote only on a **strict scalar beat over the ledger incumbent** for
    /// `(experiment.project, experiment.model, experiment.capability)` (`v0.9.6`).
    ///
    /// The incumbent score is `req.incumbent_score` when given (the incumbent re-scored on the
    /// current lockbox, preferred) and otherwise the latest valid `promoted` ledger record's
    /// `score` (corrections applied). Ties and `NaN` lose. With `gate`, the paired LCB must
    /// also pass, otherwise the outcome is [`PromoteOutcome::Held`]. A missing local champion
    /// is fine here: the ledger score stands in for it.
    pub fn promote_over_ledger_incumbent(
        &self,
        cfg: &AutoRetrainConfig,
        req: &RescoredPromote<'_>,
        gate: Option<&crate::metrics::LcbGate>,
        experiment: &crate::lineage::ExperimentRecord,
        lineage_dir: &Path,
    ) -> io::Result<PromoteDecision> {
        let ledger = crate::lineage::read_fleet_incumbent_from(
            lineage_dir,
            &experiment.project,
            &experiment.model,
            &experiment.capability,
        );
        let effective = req.incumbent_score.or(ledger.as_ref().map(|r| r.score));
        if effective.is_none() && self.champion_path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a champion exists on disk but the ledger has no incumbent: pass \
                 RescoredPromote::incumbent_score",
            ));
        }
        let mut r = *req;
        r.incumbent_score = effective;
        self.promote_rescored(cfg, &r, gate, experiment, Some(lineage_dir))
    }

    /// Bring this store's generation up to the ledger's latest promoted generation for
    /// `(project, model, capability)` without touching weights (`v0.9.6`). Returns the stored
    /// generation. Use on a fresh pod or volume so its counter never trails the ledger.
    pub fn seed_from_ledger(
        &self,
        lineage_dir: &Path,
        project: &str,
        model: &str,
        capability: &str,
    ) -> io::Result<u64> {
        let ledger_gen =
            crate::lineage::fleet_counters_in(lineage_dir, project, model, Some(capability)).1;
        let cur = self.champion_generation();
        if ledger_gen <= cur {
            return Ok(cur);
        }
        let meta = ChampionMeta {
            generation: ledger_gen,
            filename: self.filename.clone(),
            bytes: fs::metadata(&self.champion_path).map_or(0, |m| m.len()),
            seeded_from_ledger: true,
            ..ChampionMeta::default()
        };
        atomic_write_bytes(self.meta_path(), meta.to_json().as_bytes())?;
        Ok(ledger_gen)
    }

    fn promote_rescored(
        &self,
        cfg: &AutoRetrainConfig,
        req: &RescoredPromote<'_>,
        gate: Option<&crate::metrics::LcbGate>,
        experiment: &crate::lineage::ExperimentRecord,
        lineage_dir: Option<&Path>,
    ) -> io::Result<PromoteDecision> {
        use crate::lineage::{strictly_beats, ExperimentVerdict};

        if req.incumbent_score.is_none() && self.champion_path.exists() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a champion exists on disk: pass its score re-evaluated on the current lockbox \
                 as RescoredPromote::incumbent_score",
            ));
        }
        let lcb = gate.map(|g| g.evaluate_paired(req.candidate_returns, req.incumbent_returns));
        let beats = strictly_beats(req.candidate_score, req.incumbent_score, req.direction);
        let gate_ok = lcb.is_none_or(|v| v.passed);
        // Store has no champion and no incumbent score was given, but the ledger already has a
        // promoted incumbent: never promote blind over it.
        let unseeded = req.incumbent_score.is_none()
            && lineage_dir.is_some_and(|dir| {
                crate::lineage::read_fleet_incumbent_from(
                    dir,
                    &experiment.project,
                    &experiment.model,
                    &experiment.capability,
                )
                .is_some()
            });

        let store_gen = self.champion_generation();
        let ledger_gen = lineage_dir.map_or(0, |dir| {
            let cap = match req.counter_scope {
                crate::lineage::CounterScope::Model => None,
                crate::lineage::CounterScope::Capability => Some(experiment.capability.as_str()),
            };
            crate::lineage::fleet_counters_in(dir, &experiment.project, &experiment.model, cap).1
        });
        let incumbent_gen = store_gen.max(ledger_gen);

        let (outcome, verdict) = if unseeded {
            (PromoteOutcome::Unseeded, ExperimentVerdict::Held)
        } else if !beats {
            (
                PromoteOutcome::RejectedDidNotBeatChampion,
                ExperimentVerdict::Rejected,
            )
        } else if !gate_ok {
            (PromoteOutcome::Held, ExperimentVerdict::Held)
        } else if cfg.target_stage == TargetStage::Live && !cfg.allow_live_auto_promote {
            (PromoteOutcome::RejectedLiveGuard, ExperimentVerdict::Held)
        } else {
            let gen = self.install_scored_quiet(
                req.candidate_bytes,
                &ChampionScores {
                    lockbox_score: Some(req.candidate_score),
                    live_score: None,
                    metric: Some(experiment.metric_desc.clone()),
                    direction: Some(req.direction),
                    paired_delta_mean: lcb.map(|v| f64::from(v.mean)),
                },
                Some(incumbent_gen + 1),
            )?;
            (
                PromoteOutcome::Promoted { generation: gen },
                ExperimentVerdict::Promoted,
            )
        };

        let mut rec = experiment.clone();
        rec.verdict = verdict;
        rec.score = req.candidate_score;
        rec.generation = match outcome {
            PromoteOutcome::Promoted { generation } => generation,
            _ => incumbent_gen,
        };
        if rec.arch.is_empty() {
            rec.arch = crate::meta::detect_arch_label(req.candidate_bytes).to_string();
        }
        let record = match lineage_dir {
            Some(dir) => {
                crate::lineage::append_fleet_experiment_scoped_to(dir, &rec, req.counter_scope)?
            }
            None => rec,
        };
        Ok(PromoteDecision {
            outcome,
            verdict,
            beat_incumbent: beats,
            lcb,
            record,
        })
    }

    /// Atomically install an already-verified champion checkpoint (e.g. downloaded from the
    /// R2 Champion Registry by `R2ChampionWatcher` after `sha256` and `WMD1` `schema_hash`
    /// verification), backing up the previous champion to `prev_*` and bumping the monotonic
    /// generation counter so [`Self::poll_reload`] / `HotPolicy` / `ManagedEngine` hot-reload
    /// immediately with zero downtime.
    ///
    /// When `remote_generation` is `Some(g)`, the stored generation is `max(local + 1, g)` so
    /// the local counter stays strictly monotonic while reflecting the remote generation.
    pub fn install_verified_champion(
        &self,
        bytes: &[u8],
        lockbox_score: Option<f32>,
        remote_generation: Option<u64>,
    ) -> io::Result<u64> {
        let scores = ChampionScores {
            lockbox_score: lockbox_score.map(f64::from),
            ..ChampionScores::default()
        };
        self.install_verified_champion_scored(bytes, &scores, remote_generation)
    }

    /// [`Self::install_verified_champion`] with typed [`ChampionScores`] (`v0.9.6`).
    pub fn install_verified_champion_scored(
        &self,
        bytes: &[u8],
        scores: &ChampionScores,
        remote_generation: Option<u64>,
    ) -> io::Result<u64> {
        let meta = ChampionMeta {
            scores: scores.clone(),
            ..ChampionMeta::default()
        };
        self.install_inner(bytes, meta, remote_generation, true)
    }

    /// Install without the automatic ledger row (callers that write their own rows).
    fn install_scored_quiet(
        &self,
        bytes: &[u8],
        scores: &ChampionScores,
        remote_generation: Option<u64>,
    ) -> io::Result<u64> {
        let meta = ChampionMeta {
            scores: scores.clone(),
            ..ChampionMeta::default()
        };
        self.install_inner(bytes, meta, remote_generation, false)
    }

    /// Install `bytes` and write `meta` without the automatic ledger row (generation, filename
    /// and size are filled in); used by paths that write their own ledger rows.
    pub(crate) fn install_with_meta(
        &self,
        bytes: &[u8],
        meta: ChampionMeta,
        remote_generation: Option<u64>,
    ) -> io::Result<u64> {
        self.install_inner(bytes, meta, remote_generation, false)
    }

    fn install_inner(
        &self,
        bytes: &[u8],
        mut meta: ChampionMeta,
        remote_generation: Option<u64>,
        auto_ledger: bool,
    ) -> io::Result<u64> {
        let champ = self.champion_path();
        if champ.exists() {
            let _ = fs::copy(&champ, self.prev_champion_path());
        }
        atomic_write_bytes(&champ, bytes)?;

        let next_gen = self
            .champion_generation()
            .saturating_add(1)
            .max(remote_generation.unwrap_or(0));
        meta.generation = next_gen;
        meta.filename.clone_from(&self.filename);
        meta.bytes = bytes.len() as u64;
        if let Some(b) = self.ledger.as_deref() {
            meta.project.get_or_insert_with(|| b.model.project.clone());
            meta.model_name.get_or_insert_with(|| b.model.name.clone());
        }
        atomic_write_bytes(self.meta_path(), meta.to_json().as_bytes())?;
        if auto_ledger {
            self.append_install_rows(bytes, &meta, next_gen, "store_install", false)?;
        }
        Ok(next_gen)
    }

    /// Parse `champion_meta.json` (`None` if missing, `v0.9.6`).
    #[must_use]
    pub fn read_meta(&self) -> Option<ChampionMeta> {
        fs::read_to_string(&self.meta_path)
            .ok()
            .map(|s| ChampionMeta::parse(&s))
    }

    /// Record the rolling **live** score for the current champion without touching its lockbox
    /// score or generation (no hot-reload is triggered, `v0.9.6`).
    pub fn record_live_score(&self, live_score: f64) -> io::Result<()> {
        let mut meta = self.read_meta().unwrap_or_else(|| ChampionMeta {
            filename: self.filename.clone(),
            ..ChampionMeta::default()
        });
        meta.generation = meta.generation.max(self.champion_generation());
        meta.scores.live_score = Some(live_score);
        meta.live_score_ts_ms = Some(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_millis() as i64),
        );
        atomic_write_bytes(self.meta_path(), meta.to_json().as_bytes())
    }

    /// Write weights (`tmp -> rename`) strictly BEFORE updating `champion_meta.json` so file-watch
    /// readers never observe a half-written checkpoint.
    fn atomic_write_champion(&self, bytes: &[u8], scores: &ChampionScores) -> io::Result<u64> {
        self.install_verified_champion_scored(bytes, scores, None)
    }

    /// Instantly roll back champion to `prev_*` (`Ok(false)` if no backup exists).
    pub fn rollback(&self) -> io::Result<bool> {
        let prev = self.prev_champion_path();
        if !prev.exists() {
            return Ok(false);
        }
        let prev_bytes = fs::read(&prev)?;
        atomic_write_bytes(self.champion_path(), &prev_bytes)?;
        let next_gen = self.champion_generation().saturating_add(1);
        let meta = ChampionMeta {
            generation: next_gen,
            filename: self.filename.clone(),
            bytes: prev_bytes.len() as u64,
            rollback: true,
            ..ChampionMeta::default()
        };
        atomic_write_bytes(self.meta_path(), meta.to_json().as_bytes())?;
        Ok(true)
    }
}

/// Live telemetry snapshot from an in-process [`AutoLoopScheduler`].
#[derive(Debug, Clone, Default)]
pub struct AutoLoopStats {
    pub runs_submitted: u64,
    pub consecutive_failures: u32,
    pub last_check_ms: i64,
    pub last_submit_ms: i64,
    pub last_job_id: Option<String>,
    pub last_error: Option<String>,
}

/// Cloneable handle allowing HTTP handlers or CLI hooks to immediately trigger a running
/// [`AutoLoopScheduler`] without spawning a separate binary.
#[derive(Debug, Clone)]
pub struct AutoLoopTriggerHandle {
    trigger_now: Arc<AtomicBool>,
}

impl AutoLoopTriggerHandle {
    /// Request an immediate retrain cycle on the background scheduler thread (bypasses
    /// cadence thresholds, `min_interval_secs`, and failure backoff).
    #[inline]
    pub fn trigger_now(&self) {
        self.trigger_now.store(true, Ordering::Release);
    }
}

/// In-process pure-Rust autonomous training scheduler (zero k8s CronJobs, zero T3 Code loops,
/// zero external dependencies).
///
/// Spawns one lightweight background thread that:
/// 1. Polls `counts_fn()` every `poll_interval`.
/// 2. Checks [`RetrainTrigger::should_trigger`] (steps, decisions, episodes, delayed rewards,
///    min interval, and optional `quiet_hours_utc`).
/// 3. Invokes `submit_fn(&SandboxJobSpec)` (transport-agnostic: HTTP POST to `/sandbox`,
///    signed `watt-sandbox` CLI, or in-process queue).
/// 4. Atomically persists `trigger.bin` (`tmp -> rename`) on success, or applies exponential
///    backoff (`60s ..= 3600s`) on failure so transient GPU congestion never spams the queue.
pub struct AutoLoopScheduler {
    stop: Arc<AtomicBool>,
    trigger_now: Arc<AtomicBool>,
    stats: Arc<Mutex<AutoLoopStats>>,
    handle: Option<JoinHandle<()>>,
}

impl AutoLoopScheduler {
    /// Spawn a background autonomous retrain loop for `cfg`, persisting trigger state under
    /// `state_dir/{vertical_id}_trigger.bin`.
    pub fn spawn<C, S>(
        cfg: AutoRetrainConfig,
        state_dir: impl AsRef<Path>,
        poll_interval: Duration,
        job_timeout_secs: u64,
        mut counts_fn: C,
        mut submit_fn: S,
    ) -> io::Result<Self>
    where
        C: FnMut() -> RetrainCounts + Send + 'static,
        S: FnMut(&SandboxJobSpec) -> Result<String, String> + Send + 'static,
    {
        let dir = state_dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let trigger_path = dir.join(format!("{}_trigger.bin", cfg.vertical_id));
        let mut trigger = fs::read(&trigger_path)
            .ok()
            .and_then(|raw| RetrainTrigger::from_bytes(&raw))
            .unwrap_or_else(RetrainTrigger::new);

        let stop = Arc::new(AtomicBool::new(false));
        let trigger_now = Arc::new(AtomicBool::new(false));
        let stats = Arc::new(Mutex::new(AutoLoopStats {
            runs_submitted: trigger.runs_completed,
            ..AutoLoopStats::default()
        }));

        let stop_bg = Arc::clone(&stop);
        let trigger_bg = Arc::clone(&trigger_now);
        let stats_bg = Arc::clone(&stats);
        let thread_name = format!("watt-autoloop-{}", cfg.vertical_id);
        let handle = thread::Builder::new().name(thread_name).spawn(move || {
            let mut next_allowed_ms = 0i64;
            while !stop_bg.load(Ordering::Relaxed) {
                let now_ms = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |d| d.as_millis() as i64);
                if let Ok(mut st) = stats_bg.lock() {
                    st.last_check_ms = now_ms;
                }
                let forced = trigger_bg.swap(false, Ordering::AcqRel);
                if forced || now_ms >= next_allowed_ms {
                    let counts = counts_fn();
                    if training_freeze_active_for(&cfg.vertical_id) {
                        // Training freeze for this project (v0.9.9); check again later.
                        next_allowed_ms = now_ms + 60_000;
                    } else if forced || trigger.should_trigger(&cfg, counts, now_ms) {
                        let spec = SandboxJobSpec::from_config(&cfg, job_timeout_secs);
                        match submit_fn(&spec) {
                            Ok(job_id) => {
                                trigger.record_triggered(counts, now_ms);
                                let _ = atomic_write_bytes(&trigger_path, &trigger.to_bytes());
                                next_allowed_ms = 0;
                                if let Ok(mut st) = stats_bg.lock() {
                                    st.runs_submitted = trigger.runs_completed;
                                    st.consecutive_failures = 0;
                                    st.last_submit_ms = now_ms;
                                    st.last_job_id = Some(job_id);
                                    st.last_error = None;
                                }
                            }
                            Err(err) => {
                                let fails = stats_bg
                                    .lock()
                                    .map(|mut st| {
                                        st.consecutive_failures =
                                            st.consecutive_failures.saturating_add(1);
                                        st.last_error = Some(err);
                                        st.consecutive_failures
                                    })
                                    .unwrap_or(1);
                                let shift = fails.saturating_sub(1).min(6);
                                let backoff_ms = (60_000i64 << shift).min(3_600_000);
                                next_allowed_ms = now_ms.saturating_add(backoff_ms);
                            }
                        }
                    }
                }
                // Sleep in short slices so `stop()` and `trigger_now()` wake promptly.
                let mut slept = Duration::ZERO;
                let step = Duration::from_millis(50).min(poll_interval);
                while slept < poll_interval
                    && !stop_bg.load(Ordering::Relaxed)
                    && !trigger_bg.load(Ordering::Acquire)
                {
                    thread::sleep(step);
                    slept += step;
                }
            }
        })?;

        Ok(Self {
            stop,
            trigger_now,
            stats,
            handle: Some(handle),
        })
    }

    /// Immediately trigger a retrain cycle on the running background scheduler thread.
    #[inline]
    pub fn trigger_now(&self) {
        self.trigger_now.store(true, Ordering::Release);
    }

    /// Obtain a cloneable [`AutoLoopTriggerHandle`] to wire into HTTP endpoints (e.g. `POST /rl/trigger`).
    #[inline]
    #[must_use]
    pub fn trigger_handle(&self) -> AutoLoopTriggerHandle {
        AutoLoopTriggerHandle {
            trigger_now: Arc::clone(&self.trigger_now),
        }
    }

    /// Snapshot live scheduler stats (`runs_submitted`, `last_job_id`, `last_error`, etc.).
    #[must_use]
    pub fn stats(&self) -> AutoLoopStats {
        self.stats.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Signal the background scheduler thread to stop and join it cleanly.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for AutoLoopScheduler {
    fn drop(&mut self) {
        self.stop();
    }
}
