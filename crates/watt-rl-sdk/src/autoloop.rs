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
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::embed::push_json_escaped;
use crate::eval::EvalSummary;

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
        val = val.saturating_mul(10).saturating_add((bytes[i] - b'0') as u64);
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
        })
    }

    #[inline]
    #[must_use]
    pub fn champion_path(&self) -> PathBuf {
        self.champion_path.clone()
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
            if candidate_eval.trimmed_mean_top_k
                < inc.trimmed_mean_top_k + cfg.min_improvement_delta
            {
                return Ok(PromoteOutcome::RejectedDidNotBeatChampion);
            }
        }
        let gen =
            self.atomic_write_champion(candidate_bytes, Some(candidate_eval.trimmed_mean_top_k))?;
        Ok(PromoteOutcome::Promoted { generation: gen })
    }

    /// Atomically promote `candidate_bytes` gated by a custom domain predicate (e.g. ASG multi-head
    /// AUC delta, Clip-RL `SegIoU + viral + dur` Publish Gate, Quant dual-friction `1x+2x+-top3` +
    /// latency-decay gate).
    pub fn try_promote_with_gate(
        &self,
        cfg: &AutoRetrainConfig,
        candidate_bytes: &[u8],
        score: f32,
        domain_gate: impl FnOnce() -> bool,
    ) -> io::Result<PromoteOutcome> {
        if cfg.target_stage == TargetStage::Live && !cfg.allow_live_auto_promote {
            return Ok(PromoteOutcome::RejectedLiveGuard);
        }
        if !domain_gate() {
            return Ok(PromoteOutcome::RejectedLockboxGate);
        }
        let gen = self.atomic_write_champion(candidate_bytes, Some(score))?;
        Ok(PromoteOutcome::Promoted { generation: gen })
    }

    /// Atomically promote `candidate_bytes` using the unified Bitter-Lesson [`crate::metrics::LcbGate`]
    /// over paired `(candidate_returns, incumbent_returns)` (`0` hand-tuned delta heuristics).
    pub fn promote_with_lcb_gate(
        &self,
        cfg: &AutoRetrainConfig,
        candidate_bytes: &[u8],
        candidate_returns: &[f32],
        incumbent_returns: &[f32],
        gate: &crate::metrics::LcbGate,
    ) -> io::Result<(PromoteOutcome, crate::metrics::LcbGateVerdict)> {
        let verdict = gate.evaluate_paired(candidate_returns, incumbent_returns);
        if cfg.target_stage == TargetStage::Live && !cfg.allow_live_auto_promote {
            return Ok((PromoteOutcome::RejectedLiveGuard, verdict));
        }
        if !verdict.passed {
            return Ok((PromoteOutcome::RejectedDidNotBeatChampion, verdict));
        }
        let gen = self.atomic_write_champion(candidate_bytes, Some(verdict.mean))?;
        Ok((PromoteOutcome::Promoted { generation: gen }, verdict))
    }

    /// One-call atomic promotion + Fleet Experiment Ledger logging (`v0.9.5`):
    ///
    /// 1. Evaluates paired `(candidate_returns, incumbent_returns)` against `gate` (`LcbGate`).
    /// 2. If promoted (and permitted by `cfg.target_stage`), atomically swaps the champion
    ///    checkpoint (`tmp -> rename`) and updates `champion_meta.json`.
    /// 3. Appends the finalized [`crate::lineage::ExperimentRecord`] (`promoted`, `held` on live
    ///    guard, or `rejected`) to `~/.area21/lineage/<slug>.jsonl` so Grafana never desyncs.
    #[allow(clippy::too_many_arguments)]
    pub fn promote_if_better_with_lineage(
        &self,
        cfg: &AutoRetrainConfig,
        candidate_bytes: &[u8],
        candidate_returns: &[f32],
        incumbent_returns: &[f32],
        gate: &crate::metrics::LcbGate,
        experiment: &crate::lineage::ExperimentRecord,
    ) -> io::Result<(
        PromoteOutcome,
        crate::metrics::LcbGateVerdict,
        crate::lineage::ExperimentRecord,
    )> {
        let dir = crate::lineage::fleet_lineage_dir();
        self.promote_if_better_with_lineage_in(
            cfg,
            candidate_bytes,
            candidate_returns,
            incumbent_returns,
            gate,
            experiment,
            &dir,
        )
    }

    /// Same as [`Self::promote_if_better_with_lineage`], writing the Fleet Experiment Ledger JSONL into `lineage_dir`.
    #[allow(clippy::too_many_arguments)]
    pub fn promote_if_better_with_lineage_in(
        &self,
        cfg: &AutoRetrainConfig,
        candidate_bytes: &[u8],
        candidate_returns: &[f32],
        incumbent_returns: &[f32],
        gate: &crate::metrics::LcbGate,
        experiment: &crate::lineage::ExperimentRecord,
        lineage_dir: &Path,
    ) -> io::Result<(
        PromoteOutcome,
        crate::metrics::LcbGateVerdict,
        crate::lineage::ExperimentRecord,
    )> {
        let (outcome, verdict) = self.promote_with_lcb_gate(
            cfg,
            candidate_bytes,
            candidate_returns,
            incumbent_returns,
            gate,
        )?;
        let mut rec = experiment.clone();
        match outcome {
            PromoteOutcome::Promoted { generation } => {
                rec.verdict = crate::lineage::ExperimentVerdict::Promoted;
                rec.generation = generation;
            }
            PromoteOutcome::RejectedLiveGuard => {
                rec.verdict = crate::lineage::ExperimentVerdict::Held;
                rec.generation = self.champion_generation();
            }
            _ => {
                rec.verdict = crate::lineage::ExperimentVerdict::Rejected;
                rec.generation = self.champion_generation();
            }
        }
        let persisted = crate::lineage::append_fleet_experiment_to(lineage_dir, &rec)?;
        Ok((outcome, verdict, persisted))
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
        score: Option<f32>,
        remote_generation: Option<u64>,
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
        let meta = format!(
            "{{\"generation\":{},\"filename\":\"{}\",\"bytes\":{},\"score\":{:.6}}}\n",
            next_gen,
            self.filename,
            bytes.len(),
            score.unwrap_or(0.0),
        );
        atomic_write_bytes(self.meta_path(), meta.as_bytes())?;
        Ok(next_gen)
    }

    /// Write weights (`tmp -> rename`) strictly BEFORE updating `champion_meta.json` so file-watch
    /// readers never observe a half-written checkpoint.
    fn atomic_write_champion(&self, bytes: &[u8], score: Option<f32>) -> io::Result<u64> {
        self.install_verified_champion(bytes, score, None)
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
        let meta = format!(
            "{{\"generation\":{},\"filename\":\"{}\",\"rollback\":true}}\n",
            next_gen, self.filename,
        );
        atomic_write_bytes(self.meta_path(), meta.as_bytes())?;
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
                    if forced || trigger.should_trigger(&cfg, counts, now_ms) {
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
