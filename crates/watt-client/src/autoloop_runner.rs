//! Pull-based 5-step Autonomous Self-Improvement Runner (`AutoLoopRunner`).
//!
//! Eliminates bespoke submit/callback/eval/promote loops across all 7 verticals:
//! 1. Run `export_fn` → upload PII-scrubbed shards + `manifest.json` to R2
//!    (`pii_scrubbed: true`, `*lockbox*` hard-rejected).
//! 2. Submit `SandboxJobSpec` (`dataset_manifest_url: Some("r2://<project>/manifest.json")`)
//!    → `wait_until_done` (no submit-then-fetch race!).
//! 3. Pull `candidate.wrl6`/`.bin` via `WattSandboxClient::download_artifact`
//!    (zero inbound callback URLs needed from off-cluster RTX 4090s!).
//! 4. Call `stamp_wmd1_footer` if missing (`schema_hash`, `dataset_hash`, `git_sha`,
//!    `val_score`), then run mandatory local `lockbox_eval_fn(&candidate_bytes) -> EvalSummary`
//!    (impossible to promote without passing a real local sealed-lockbox gate!).
//! 5. Atomically promote into `ChampionStore` so `VerifiedEngine` hot-reloads + auto-warms.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use watt_rl_sdk::{
    sdk_version_tuple, stamp_wmd1_footer, AutoLoopScheduler, AutoLoopStats, AutoLoopTriggerHandle,
    AutoRetrainConfig, ChampionStore, EvalSummary, LineageEntry, LineageLog, MetricDirection,
    MetricSpec, PolicyMetadata, PromoteOutcome, ReplayAuditReport, RetrainCounts, SandboxJobSpec,
    TrainJobSpec,
};

use crate::auth::WattConfig;
use crate::dataset::{
    FilePartitionRef, IncrementalDataset, IncrementalSyncReport, PartitionRef, R2Config,
    R2Publisher,
};
use crate::sandbox::{SandboxJobStatus, WattSandboxClient};
use crate::train::WattTrainClient;

/// Role passed to `lockbox_eval_fn` so evaluators explicitly distinguish candidate vs incumbent
/// evaluations without fragile `RefCell` call-order assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvalRole {
    Candidate,
    Incumbent,
}

/// One PII-scrubbed dataset shard produced by `export_fn` for R2 upload.
#[derive(Debug, Clone)]
pub struct ExportedShard {
    /// Shard filename (e.g. `"20261201.wt02.zst"` or `"obs.bin"`). `*lockbox*` is hard-rejected.
    pub name: String,
    /// Raw shard bytes.
    pub bytes: Vec<u8>,
}

/// Output of `export_fn` passed to [`AutoLoopRunner::run_once`].
#[derive(Debug, Clone)]
pub struct ExportedDataset {
    /// Must be explicitly `true` or the runner refuses to upload.
    pub pii_scrubbed: bool,
    /// Human-readable audit tag describing the scrubber applied (e.g. `"no-pii-v1"`).
    pub scrub_policy: String,
    /// Shards to upload under `<vertical_id>/<name>`.
    pub shards: Vec<ExportedShard>,
}

/// Configuration for [`AutoLoopRunner`].
#[derive(Debug, Clone)]
pub struct AutoLoopRunConfig {
    pub retrain: AutoRetrainConfig,
    /// Artifact name to pull from the completed sandbox job (e.g. `"candidate.wrl6"`).
    pub artifact_name: String,
    /// Expected `FeatureCodec::schema_hash()` stamped onto `WMD1` if missing and verified if present.
    pub schema_hash: u64,
    /// Optional 64-bit git SHA prefix stamped onto `WMD1`.
    pub git_sha_prefix: u64,
    /// Optional explicit policy shape `(obs_dim, hidden_size, num_layers, num_actions)` for raw `.bin` weights.
    pub shape_hint: Option<(u32, u32, u16, u16)>,
    /// Sandbox job timeout in seconds.
    pub job_timeout_secs: u64,
    /// Poll interval while waiting for `wait_until_done`.
    pub poll_interval: Duration,
    /// Maximum wall-clock wait for `wait_until_done`.
    pub max_wait: Duration,
    /// Optional incumbent lockbox evaluation to beat.
    pub incumbent_eval: Option<EvalSummary>,
    /// Optional explicit first-class [`TrainJobSpec`] for `POST /v1/train/jobs`.
    /// When `None`, zero-clone `wt02_default` configs (`repo_url.is_empty()`) are automatically
    /// translated to [`watt_rl_sdk::train_job_from_retrain_config`] and submitted to `/v1/train/jobs`.
    pub train_spec: Option<TrainJobSpec>,
}

impl AutoLoopRunConfig {
    #[must_use]
    pub fn new(retrain: AutoRetrainConfig, schema_hash: u64) -> Self {
        let artifact_name = if retrain.champion_filename.ends_with(".bin") {
            "candidate.bin".to_string()
        } else {
            "candidate.wrl6".to_string()
        };
        Self {
            retrain,
            artifact_name,
            schema_hash,
            git_sha_prefix: 0,
            shape_hint: None,
            job_timeout_secs: 3600,
            poll_interval: Duration::from_secs(10),
            max_wait: Duration::from_secs(3900),
            incumbent_eval: None,
            train_spec: None,
        }
    }

    /// Attach an explicit first-class [`TrainJobSpec`] (`POST /v1/train/jobs`).
    #[must_use]
    pub fn with_train_spec(mut self, spec: TrainJobSpec) -> Self {
        self.train_spec = Some(spec);
        self
    }
}

/// Complete audit trail returned by [`AutoLoopRunner::run_once`] / [`AutoLoopRunner::run_once_audited`].
#[derive(Debug, Clone)]
pub struct AutoLoopRunOutcome {
    pub job_id: String,
    pub manifest_url: String,
    pub dataset_hash_prefix: u64,
    pub candidate_bytes: usize,
    pub meta: PolicyMetadata,
    pub eval: EvalSummary,
    pub replay_audit: Option<ReplayAuditReport>,
    pub promote: PromoteOutcome,
}

/// Canonical pull-based 5-step autonomous self-improvement runner.
///
/// Supports both **keyless `WATT_API_KEY`-only** uploads (`AutoLoopRunner::new_keyless` /
/// `AutoLoopRunner::new_auto`) via `watt-mc`'s `POST /v1/datasets/presign` broker AND
/// direct S3v4 `R2Config` uploads (`AutoLoopRunner::new`).
/// Progress callback invoked on job submission and whenever `(status, node)` changes.
pub type StatusCallback = Box<dyn Fn(&SandboxJobStatus) + Send + Sync>;

pub struct AutoLoopRunner {
    pub config: AutoLoopRunConfig,
    pub r2: Option<R2Config>,
    pub publisher: R2Publisher,
    pub sandbox: WattSandboxClient,
    pub train: WattTrainClient,
    pub store: ChampionStore,
    /// Optional progress callback fired on job submission and whenever `(status, node)` changes.
    pub on_status: Option<StatusCallback>,
}

impl AutoLoopRunner {
    /// Construct a runner with explicit direct `R2Config` credentials (backwards-compatible).
    #[must_use]
    pub fn new(
        config: AutoLoopRunConfig,
        watt_cfg: WattConfig,
        r2: R2Config,
        store: ChampionStore,
    ) -> Self {
        let agent = watt_cfg.agent();
        let publisher = R2Publisher::with_agent(r2.clone(), agent);
        let train = WattTrainClient::new(watt_cfg.clone());
        let sandbox = WattSandboxClient::new(watt_cfg);
        Self {
            config,
            r2: Some(r2),
            publisher,
            sandbox,
            train,
            store,
            on_status: None,
        }
    }

    /// Construct a **keyless** runner using only `WATT_API_KEY` + `WATT_BASE_URL`
    /// (`POST /v1/datasets/presign`, zero `WATT_R2_*` credentials required).
    #[must_use]
    pub fn new_keyless(
        config: AutoLoopRunConfig,
        watt_cfg: WattConfig,
        store: ChampionStore,
    ) -> Self {
        let publisher = R2Publisher::from_watt_config(&watt_cfg);
        let train = WattTrainClient::new(watt_cfg.clone());
        let sandbox = WattSandboxClient::new(watt_cfg);
        Self {
            config,
            r2: None,
            publisher,
            sandbox,
            train,
            store,
            on_status: None,
        }
    }

    /// Construct a runner that auto-selects keyless `POST /v1/datasets/presign` whenever
    /// `WATT_R2_ACCESS_KEY_ID` is unset, or direct R2 if explicitly configured in env.
    #[must_use]
    pub fn new_auto(config: AutoLoopRunConfig, watt_cfg: WattConfig, store: ChampionStore) -> Self {
        let publisher = R2Publisher::auto(&watt_cfg.base_url, &watt_cfg.api_key);
        let train = WattTrainClient::new(watt_cfg.clone());
        let sandbox = WattSandboxClient::new(watt_cfg);
        Self {
            config,
            r2: None,
            publisher,
            sandbox,
            train,
            store,
            on_status: None,
        }
    }

    /// Attach a progress callback invoked on job submission and whenever `status` or `node` changes.
    #[must_use]
    pub fn with_on_status(mut self, f: impl Fn(&SandboxJobStatus) + Send + Sync + 'static) -> Self {
        self.on_status = Some(Box::new(f));
        self
    }

    /// Attach concise `stderr` progress logging (`[autoloop] job_id=... status=... node=...`).
    #[must_use]
    pub fn with_stderr_progress(self) -> Self {
        self.with_on_status(print_stderr_progress)
    }

    /// Execute the full 5-step pull-based self-improvement pipeline once:
    /// 1. Export & validate PII-scrubbed shards (`*lockbox*` hard-rejected) → upload to R2 + `manifest.json`.
    /// 2. Submit `SandboxJobSpec` (`dataset_manifest_url: Some("r2://<project>/manifest.json")`) → `wait_until_done`.
    /// 3. Pull `candidate.wrl6`/`.bin` via `WattSandboxClient::download_artifact`.
    /// 4. Stamp/verify `WMD1` footer (`stamp_wmd1_footer`) → run mandatory local `lockbox_eval_fn`.
    /// 5. Atomically promote into `ChampionStore` (`promote_if_better`).
    pub fn run_once<E, L>(
        &self,
        export_fn: E,
        mut lockbox_eval_fn: L,
    ) -> Result<AutoLoopRunOutcome, String>
    where
        E: FnOnce() -> Result<ExportedDataset, String>,
        L: FnMut(&[u8]) -> Result<EvalSummary, String>,
    {
        self.run_once_audited_with_role(
            export_fn,
            None::<fn(&[u8]) -> Result<ReplayAuditReport, String>>,
            |_role, bytes| lockbox_eval_fn(bytes),
        )
    }

    /// Same as [`Self::run_once`], passing [`EvalRole::Candidate`] / [`EvalRole::Incumbent`]
    /// explicitly to `lockbox_eval_fn`.
    pub fn run_once_with_role<E, L>(
        &self,
        export_fn: E,
        lockbox_eval_fn: L,
    ) -> Result<AutoLoopRunOutcome, String>
    where
        E: FnOnce() -> Result<ExportedDataset, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        self.run_once_audited_with_role(
            export_fn,
            None::<fn(&[u8]) -> Result<ReplayAuditReport, String>>,
            lockbox_eval_fn,
        )
    }

    /// Same as [`Self::run_once`], with an optional pre-flight `verify_replay_determinism`
    /// audit (`replay_audit_fn`) that blocks promotion if `live_logits != replayed_logits`.
    pub fn run_once_audited<E, A, L>(
        &self,
        export_fn: E,
        replay_audit_fn: Option<A>,
        mut lockbox_eval_fn: L,
    ) -> Result<AutoLoopRunOutcome, String>
    where
        E: FnOnce() -> Result<ExportedDataset, String>,
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnMut(&[u8]) -> Result<EvalSummary, String>,
    {
        self.run_once_audited_with_role(export_fn, replay_audit_fn, |_role, bytes| {
            lockbox_eval_fn(bytes)
        })
    }

    /// Same as [`Self::run_once_audited`], passing [`EvalRole::Candidate`] / [`EvalRole::Incumbent`]
    /// explicitly to `lockbox_eval_fn`.
    pub fn run_once_audited_with_role<E, A, L>(
        &self,
        export_fn: E,
        replay_audit_fn: Option<A>,
        lockbox_eval_fn: L,
    ) -> Result<AutoLoopRunOutcome, String>
    where
        E: FnOnce() -> Result<ExportedDataset, String>,
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        validate_train_cmd(&self.config.retrain.train_cmd)?;
        let project = &self.config.retrain.vertical_id;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);

        // Step 1: Run export_fn, enforce PII-scrub + non-empty dataset + no-lockbox, upload via R2Publisher.
        let dataset = export_fn()?;
        if !dataset.pii_scrubbed {
            return Err(format!(
                "refusing AutoLoopRunner upload for `{project}`: pii_scrubbed must be true"
            ));
        }
        let total_bytes: usize = dataset.shards.iter().map(|s| s.bytes.len()).sum();
        if dataset.shards.is_empty() || total_bytes <= 12 {
            return Err(format!(
                "refusing AutoLoopRunner upload for `{project}`: empty dataset ({} shards, {total_bytes} bytes <= 12)",
                dataset.shards.len()
            ));
        }
        let shard_refs: Vec<(&str, &[u8])> = dataset
            .shards
            .iter()
            .map(|s| (s.name.as_str(), s.bytes.as_slice()))
            .collect();
        let publish = self
            .publisher
            .publish_shards(project, &dataset.scrub_policy, &shard_refs)?;
        let dataset_hash_prefix = publish.dataset_hash_prefix;
        let manifest_url = publish.manifest_url;
        let shard_count = u32::try_from(dataset.shards.len()).ok();

        // Step 2..5: Submit -> wait -> pull -> stamp/eval/audit -> promote.
        self.finish_from_manifest(
            manifest_url,
            dataset_hash_prefix,
            shard_count,
            now_ms,
            replay_audit_fn,
            lockbox_eval_fn,
            self.on_status.as_deref(),
        )
    }

    /// Optional incremental export helper backed by [`IncrementalDataset`] (`published.json`
    /// sealed-partition ledger): skips already-sealed partitions with 0 disk I/O, 0 hashes, and
    /// 0 network calls, then runs Steps 2–5 (submit → wait → pull → stamp/eval/audit → promote).
    pub fn run_once_incremental<F, A, L>(
        &self,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[PartitionRef],
        read_bytes_fn: F,
        replay_audit_fn: Option<A>,
        mut lockbox_eval_fn: L,
    ) -> Result<(IncrementalSyncReport, AutoLoopRunOutcome), String>
    where
        F: FnMut(&str) -> Result<Vec<u8>, String>,
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnMut(&[u8]) -> Result<EvalSummary, String>,
    {
        self.run_once_incremental_with_role(
            ledger_path,
            scrub_policy,
            partitions,
            read_bytes_fn,
            replay_audit_fn,
            |_role, bytes| lockbox_eval_fn(bytes),
        )
    }

    /// Same as [`Self::run_once_incremental`], passing [`EvalRole::Candidate`] / [`EvalRole::Incumbent`]
    /// explicitly to `lockbox_eval_fn`.
    pub fn run_once_incremental_with_role<F, A, L>(
        &self,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[PartitionRef],
        read_bytes_fn: F,
        replay_audit_fn: Option<A>,
        lockbox_eval_fn: L,
    ) -> Result<(IncrementalSyncReport, AutoLoopRunOutcome), String>
    where
        F: FnMut(&str) -> Result<Vec<u8>, String>,
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        validate_train_cmd(&self.config.retrain.train_cmd)?;
        if partitions.is_empty() {
            return Err(format!(
                "refusing AutoLoopRunner incremental run for `{}`: 0 partitions provided",
                self.config.retrain.vertical_id
            ));
        }
        let project = &self.config.retrain.vertical_id;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);
        let inc = IncrementalDataset::open(ledger_path, self.publisher.clone())
            .map_err(|e| format!("open incremental ledger: {e}"))?;
        let sync = inc.sync_partitions(project, scrub_policy, partitions, read_bytes_fn)?;
        let total_bytes: u64 = sync.manifest.shards.iter().map(|s| s.bytes).sum();
        if sync.manifest.shards.is_empty() || total_bytes <= 12 {
            return Err(format!(
                "refusing AutoLoopRunner incremental run for `{project}`: empty dataset ({} shards, {total_bytes} bytes <= 12)",
                sync.manifest.shards.len()
            ));
        }
        let outcome = self.finish_from_manifest(
            sync.manifest_url.clone(),
            sync.dataset_hash_prefix,
            u32::try_from(sync.total_shards).ok(),
            now_ms,
            replay_audit_fn,
            lockbox_eval_fn,
            self.on_status.as_deref(),
        )?;
        Ok((sync, outcome))
    }

    /// Streaming `O(1)`-RAM incremental export & training pipeline backed by
    /// [`IncrementalDataset::sync_file_partitions`] and optional auto-chunking
    /// (`max_chunk_bytes`, e.g. `Some(64 * 1024 * 1024)`), passing [`EvalRole`] to `lockbox_eval_fn`.
    pub fn run_once_incremental_files_with_role<A, L>(
        &self,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[FilePartitionRef],
        max_chunk_bytes: Option<u64>,
        replay_audit_fn: Option<A>,
        lockbox_eval_fn: L,
    ) -> Result<(IncrementalSyncReport, AutoLoopRunOutcome), String>
    where
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        self.run_once_incremental_files_inner(
            ledger_path.as_ref(),
            scrub_policy,
            partitions,
            max_chunk_bytes,
            replay_audit_fn,
            lockbox_eval_fn,
            self.on_status.as_deref(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_once_incremental_files_inner<A, L>(
        &self,
        ledger_path: &Path,
        scrub_policy: &str,
        partitions: &[FilePartitionRef],
        max_chunk_bytes: Option<u64>,
        replay_audit_fn: Option<A>,
        lockbox_eval_fn: L,
        progress_cb: Option<&(dyn Fn(&SandboxJobStatus) + Send + Sync)>,
    ) -> Result<(IncrementalSyncReport, AutoLoopRunOutcome), String>
    where
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        validate_train_cmd(&self.config.retrain.train_cmd)?;
        if partitions.is_empty() {
            return Err(format!(
                "refusing AutoLoopRunner streaming incremental run for `{}`: 0 partitions provided",
                self.config.retrain.vertical_id
            ));
        }
        let project = &self.config.retrain.vertical_id;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);
        let mut inc = IncrementalDataset::open(ledger_path, self.publisher.clone())
            .map_err(|e| format!("open incremental ledger: {e}"))?
            .with_stderr_progress(progress_cb.is_some());
        if let Some(chunk_bytes) = max_chunk_bytes {
            inc = inc.with_max_chunk_bytes(chunk_bytes);
        }
        let sync = inc.sync_file_partitions(project, scrub_policy, partitions)?;
        let total_bytes: u64 = sync.manifest.shards.iter().map(|s| s.bytes).sum();
        if sync.manifest.shards.is_empty() || total_bytes <= 12 {
            return Err(format!(
                "refusing AutoLoopRunner streaming incremental run for `{project}`: empty dataset ({} shards, {total_bytes} bytes <= 12)",
                sync.manifest.shards.len()
            ));
        }
        let outcome = self.finish_from_manifest(
            sync.manifest_url.clone(),
            sync.dataset_hash_prefix,
            u32::try_from(sync.total_shards).ok(),
            now_ms,
            replay_audit_fn,
            lockbox_eval_fn,
            progress_cb,
        )?;
        Ok((sync, outcome))
    }

    fn run_once_with_stderr_default<E, L>(
        &self,
        export_fn: E,
        lockbox_eval_fn: L,
    ) -> Result<AutoLoopRunOutcome, String>
    where
        E: FnOnce() -> Result<ExportedDataset, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        if self.on_status.is_some() {
            return self.run_once_with_role(export_fn, lockbox_eval_fn);
        }
        validate_train_cmd(&self.config.retrain.train_cmd)?;
        let project = &self.config.retrain.vertical_id;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);
        let dataset = export_fn()?;
        if !dataset.pii_scrubbed {
            return Err(format!(
                "refusing AutoLoopRunner upload for `{project}`: pii_scrubbed must be true"
            ));
        }
        let total_bytes: usize = dataset.shards.iter().map(|s| s.bytes.len()).sum();
        if dataset.shards.is_empty() || total_bytes <= 12 {
            return Err(format!(
                "refusing AutoLoopRunner upload for `{project}`: empty dataset ({} shards, {total_bytes} bytes <= 12)",
                dataset.shards.len()
            ));
        }
        let shard_refs: Vec<(&str, &[u8])> = dataset
            .shards
            .iter()
            .map(|s| (s.name.as_str(), s.bytes.as_slice()))
            .collect();
        let publish = self
            .publisher
            .publish_shards(project, &dataset.scrub_policy, &shard_refs)?;
        self.finish_from_manifest(
            publish.manifest_url,
            publish.dataset_hash_prefix,
            u32::try_from(dataset.shards.len()).ok(),
            now_ms,
            None::<fn(&[u8]) -> Result<ReplayAuditReport, String>>,
            lockbox_eval_fn,
            Some(&print_stderr_progress),
        )
    }

    fn run_once_incremental_with_stderr_default<F, L>(
        &self,
        ledger_path: &Path,
        scrub_policy: &str,
        partitions: &[PartitionRef],
        read_bytes_fn: F,
        lockbox_eval_fn: L,
    ) -> Result<(IncrementalSyncReport, AutoLoopRunOutcome), String>
    where
        F: FnMut(&str) -> Result<Vec<u8>, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        if self.on_status.is_some() {
            return self.run_once_incremental_with_role(
                ledger_path,
                scrub_policy,
                partitions,
                read_bytes_fn,
                None::<fn(&[u8]) -> Result<ReplayAuditReport, String>>,
                lockbox_eval_fn,
            );
        }
        validate_train_cmd(&self.config.retrain.train_cmd)?;
        if partitions.is_empty() {
            return Err(format!(
                "refusing AutoLoopRunner incremental run for `{}`: 0 partitions provided",
                self.config.retrain.vertical_id
            ));
        }
        let project = &self.config.retrain.vertical_id;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);
        let inc = IncrementalDataset::open(ledger_path, self.publisher.clone())
            .map_err(|e| format!("open incremental ledger: {e}"))?;
        let sync = inc.sync_partitions(project, scrub_policy, partitions, read_bytes_fn)?;
        let total_bytes: u64 = sync.manifest.shards.iter().map(|s| s.bytes).sum();
        if sync.manifest.shards.is_empty() || total_bytes <= 12 {
            return Err(format!(
                "refusing AutoLoopRunner incremental run for `{project}`: empty dataset ({} shards, {total_bytes} bytes <= 12)",
                sync.manifest.shards.len()
            ));
        }
        let outcome = self.finish_from_manifest(
            sync.manifest_url.clone(),
            sync.dataset_hash_prefix,
            u32::try_from(sync.total_shards).ok(),
            now_ms,
            None::<fn(&[u8]) -> Result<ReplayAuditReport, String>>,
            lockbox_eval_fn,
            Some(&print_stderr_progress),
        )?;
        Ok((sync, outcome))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_lineage_outcome(
        &self,
        verdict: &str,
        schema_hash: u64,
        val_score: f32,
        eval: Option<&EvalSummary>,
        incumbent: Option<&EvalSummary>,
        job_id: &str,
        shard_count: Option<u32>,
        duration_secs: u64,
    ) {
        let Ok(log) = LineageLog::for_champion_store(&self.store) else {
            return;
        };
        let existing = log.read_recent(1024).unwrap_or_default();
        let generation = existing
            .last()
            .map_or(1, |e| e.generation.saturating_add(1));
        let lift_vs_gen0_pct = existing.first().and_then(|gen0| {
            if val_score.is_finite() && gen0.val_score.is_finite() && gen0.val_score.abs() > 1e-6 {
                Some(((val_score - gen0.val_score) / gen0.val_score.abs()) * 100.0)
            } else {
                None
            }
        });
        let lift_vs_incumbent_pct = incumbent.and_then(|inc| {
            if val_score.is_finite()
                && inc.trimmed_mean_top_k.is_finite()
                && inc.trimmed_mean_top_k.abs() > 1e-6
            {
                Some(((val_score - inc.trimmed_mean_top_k) / inc.trimmed_mean_top_k.abs()) * 100.0)
            } else {
                None
            }
        });
        let mut metrics = Vec::new();
        if let Some(ev) = eval {
            metrics.push(MetricSpec {
                key: "trimmed_mean_top_k".to_string(),
                label: "Lockbox Top-K".to_string(),
                value: ev.trimmed_mean_top_k,
                prev_value: incumbent.map(|i| i.trimmed_mean_top_k),
                unit: String::new(),
                direction: MetricDirection::HigherIsBetter,
                is_primary: true,
                regime: None,
            });
            metrics.push(MetricSpec {
                key: "mean_return".to_string(),
                label: "Mean Return".to_string(),
                value: ev.mean_return,
                prev_value: incumbent.map(|i| i.mean_return),
                unit: String::new(),
                direction: MetricDirection::HigherIsBetter,
                is_primary: false,
                regime: None,
            });
            metrics.push(MetricSpec {
                key: "median_return".to_string(),
                label: "Median Return".to_string(),
                value: ev.median_return,
                prev_value: incumbent.map(|i| i.median_return),
                unit: String::new(),
                direction: MetricDirection::HigherIsBetter,
                is_primary: false,
                regime: None,
            });
        }
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let entry = LineageEntry {
            generation,
            ts_ms,
            schema_hash,
            verdict: verdict.to_string(),
            val_score: if val_score.is_finite() {
                val_score
            } else {
                0.0
            },
            lift_vs_gen0_pct,
            lift_vs_incumbent_pct,
            metrics,
            job_id: Some(job_id.to_string()),
            shard_count,
            duration_secs: Some(duration_secs),
        };
        let _ = log.append(&entry);
        self.mirror_to_fleet_ledger(verdict, val_score, job_id);
    }

    /// v0.9.6: when the store is bound to the project ledger
    /// ([`watt_rl_sdk::ChampionStore::with_ledger`]), mirror non-promoted outcomes there too
    /// (promotions are written by the store install itself).
    fn mirror_to_fleet_ledger(&self, verdict: &str, val_score: f32, job_id: &str) {
        use watt_rl_sdk::{ExperimentRecord, ExperimentVerdict};
        let Some(b) = self.store.ledger() else {
            return;
        };
        if verdict == "promoted" {
            return;
        }
        let v = if verdict.contains("reject") || verdict.contains("fail") {
            ExperimentVerdict::Rejected
        } else {
            ExperimentVerdict::Held
        };
        let score = f64::from(val_score);
        for cap in &b.capabilities {
            let rec = ExperimentRecord::new(
                &b.model.project,
                &b.model.name,
                cap,
                format!("autoloop-{job_id}"),
                v,
                "",
                score,
                score,
                None,
                b.direction,
                &b.metric,
            )
            .with_job_id(job_id)
            .with_notes(verdict);
            let _ = watt_rl_sdk::append_fleet_experiment_scoped_to(
                &b.lineage_dir,
                &rec,
                watt_rl_sdk::CounterScope::Model,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_from_manifest<A, L>(
        &self,
        manifest_url: String,
        dataset_hash_prefix: u64,
        shard_count: Option<u32>,
        now_ms: i64,
        replay_audit_fn: Option<A>,
        mut lockbox_eval_fn: L,
        progress_cb: Option<&(dyn Fn(&SandboxJobStatus) + Send + Sync)>,
    ) -> Result<AutoLoopRunOutcome, String>
    where
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        let started_at = Instant::now();
        // Step 2 & 3: Prefer first-class `/v1/train/jobs` for native training (`train_spec` or
        // zero-clone `wt02_default` where `repo_url` is empty); keep legacy `/v1/sandbox/jobs`
        // fallback only for explicit custom git-clone sandbox jobs.
        let use_train_api =
            self.config.train_spec.is_some() || self.config.retrain.repo_url.trim().is_empty();

        let (job_id, mut candidate_bytes) = if use_train_api {
            let mut spec = match &self.config.train_spec {
                Some(explicit) => explicit.clone(),
                None => watt_rl_sdk::train_job_from_retrain_config(
                    &self.config.retrain,
                    manifest_url.clone(),
                    &self.config.artifact_name,
                    self.config.job_timeout_secs,
                ),
            };
            spec.dataset_manifest_url = Some(manifest_url.clone());
            if !spec
                .artifact_paths
                .iter()
                .any(|p| p == &self.config.artifact_name)
            {
                spec.artifact_paths.push(self.config.artifact_name.clone());
            }

            let submitted = self.train.submit_train_job(&spec)?;
            if let Some(cb) = progress_cb {
                cb(&submitted.as_progress_status());
            }
            let done = self.train.wait_train_job_until_done_with_progress(
                &submitted.id,
                self.config.poll_interval,
                self.config.max_wait,
                |st| {
                    if let Some(cb) = progress_cb {
                        cb(&st.as_progress_status());
                    }
                },
            )?;
            if !done.is_success() {
                self.record_lineage_outcome(
                    "failed",
                    self.config.schema_hash,
                    0.0,
                    None,
                    None,
                    &done.id,
                    shard_count,
                    started_at.elapsed().as_secs(),
                );
                return Err(format!(
                    "train job {} finished unsuccessfully (status={}, exit_code={:?}, error={:?})",
                    done.id, done.status, done.exit_code, done.error
                ));
            }
            let bytes = self
                .train
                .download_train_artifact(&done.id, &self.config.artifact_name)?;
            (done.id, bytes)
        } else {
            let mut spec =
                SandboxJobSpec::from_config(&self.config.retrain, self.config.job_timeout_secs);
            spec.dataset_manifest_url = Some(manifest_url.clone());
            spec.champion_callback_url = None;
            if !spec
                .artifact_paths
                .iter()
                .any(|p| p == &self.config.artifact_name)
            {
                spec.artifact_paths.push(self.config.artifact_name.clone());
            }

            let submitted = self.sandbox.submit(&spec)?;
            if let Some(cb) = progress_cb {
                cb(&submitted);
            }
            let done = self.sandbox.wait_until_done_with_progress(
                &submitted.id,
                self.config.poll_interval,
                self.config.max_wait,
                |st| {
                    if let Some(cb) = progress_cb {
                        cb(st);
                    }
                },
            )?;
            if !done.is_success() {
                self.record_lineage_outcome(
                    "failed",
                    self.config.schema_hash,
                    0.0,
                    None,
                    None,
                    &done.id,
                    shard_count,
                    started_at.elapsed().as_secs(),
                );
                return Err(format!(
                    "sandbox job {} finished unsuccessfully (status={}, exit_code={:?}, error={:?})",
                    done.id, done.status, done.exit_code, done.error
                ));
            }
            let bytes = self
                .sandbox
                .download_artifact(&done.id, &self.config.artifact_name)?;
            (done.id, bytes)
        };

        if candidate_bytes.is_empty() {
            self.record_lineage_outcome(
                "failed",
                self.config.schema_hash,
                0.0,
                None,
                None,
                &job_id,
                shard_count,
                started_at.elapsed().as_secs(),
            );
            return Err(format!(
                "train/sandbox job {job_id} returned empty artifact `{}`",
                self.config.artifact_name
            ));
        }

        // Step 4: Stamp/verify WMD1 footer if missing, then run mandatory local sealed-lockbox eval.
        let (obs_dim, hidden_size, num_layers, num_actions) =
            self.config.shape_hint.unwrap_or((0, 0, 0, 0));
        let (sdk_major, sdk_minor, sdk_patch) = sdk_version_tuple();
        let base_meta = PolicyMetadata {
            obs_dim,
            hidden_size,
            num_layers,
            num_actions,
            sdk_major,
            sdk_minor,
            sdk_patch,
            flags: 0,
            val_score: 0.0,
            git_sha_prefix: self.config.git_sha_prefix,
            dataset_hash_prefix,
            schema_hash: self.config.schema_hash,
            trained_at_ms: now_ms,
        };
        let mut stamped_meta = stamp_wmd1_footer(&mut candidate_bytes, base_meta)
            .map_err(|e| format!("WMD1 footer stamp/verify failed: {e}"))?;

        let eval = lockbox_eval_fn(EvalRole::Candidate, &candidate_bytes)?;
        if stamped_meta.val_score == 0.0 && eval.trimmed_mean_top_k.is_finite() {
            stamped_meta.val_score = eval.trimmed_mean_top_k;
            // Upgrade val_score in-place via idempotent `stamp_wmd1_footer` (never double-appends!).
            stamped_meta = stamp_wmd1_footer(&mut candidate_bytes, stamped_meta)
                .map_err(|e| format!("WMD1 footer val_score update failed: {e}"))?;
        }

        let replay_audit = if let Some(audit_fn) = replay_audit_fn {
            let report = audit_fn(&candidate_bytes)?;
            if !report.ok {
                self.record_lineage_outcome(
                    "failed",
                    stamped_meta.schema_hash,
                    eval.trimmed_mean_top_k,
                    Some(&eval),
                    None,
                    &job_id,
                    shard_count,
                    started_at.elapsed().as_secs(),
                );
                return Err(format!(
                    "pre-flight replay determinism audit failed: checked={}, action_mismatches={}, max_logit_diff={:.2e}",
                    report.checked, report.action_mismatches, report.max_logit_diff
                ));
            }
            Some(report)
        } else {
            None
        };

        // Always-fresh dynamic incumbent eval from `ChampionStore` on EVERY cycle whenever a
        // champion exists on disk (fixes stale boot incumbent!). Falls back to static
        // `config.incumbent_eval` only if no champion file exists on disk yet.
        let champ_path = self.store.champion_path();
        let fresh_incumbent = if champ_path.exists() {
            let inc_bytes = std::fs::read(&champ_path)
                .map_err(|e| format!("read incumbent champion {}: {e}", champ_path.display()))?;
            Some(
                lockbox_eval_fn(EvalRole::Incumbent, &inc_bytes)
                    .map_err(|e| format!("incumbent lockbox eval failed: {e}"))?,
            )
        } else {
            None
        };
        let incumbent_ref = fresh_incumbent
            .as_ref()
            .or(self.config.incumbent_eval.as_ref());

        // Step 5: Atomically promote into ChampionStore (triggers VerifiedEngine hot-reload + warmup).
        let promote = self
            .store
            .promote_if_better(&self.config.retrain, &candidate_bytes, &eval, incumbent_ref)
            .map_err(|e| format!("ChampionStore promote failed: {e}"))?;

        // v0.9.6: one mapping for local lineage and the fleet ledger. Lost to the incumbent or
        // failed the lockbox gate -> rejected; a winner held back (live guard, inconclusive LCB,
        // unseeded store) -> held.
        let verdict = match &promote {
            PromoteOutcome::Promoted { .. } => "promoted",
            PromoteOutcome::RejectedDidNotBeatChampion | PromoteOutcome::RejectedLockboxGate => {
                "rejected"
            }
            PromoteOutcome::RejectedLiveGuard | PromoteOutcome::Held | PromoteOutcome::Unseeded => {
                "held"
            }
        };
        self.record_lineage_outcome(
            verdict,
            stamped_meta.schema_hash,
            eval.trimmed_mean_top_k,
            Some(&eval),
            incumbent_ref,
            &job_id,
            shard_count,
            started_at.elapsed().as_secs(),
        );

        Ok(AutoLoopRunOutcome {
            job_id,
            manifest_url,
            dataset_hash_prefix,
            candidate_bytes: candidate_bytes.len(),
            meta: stamped_meta,
            eval,
            replay_audit,
            promote,
        })
    }

    /// Zero-boilerplate CLI entrypoint for manual & local triggers (`run-once`, `publish-only`,
    /// `eval-only <path>`, `status`, `--help`). Prints and returns a crisp 1-line summary.
    pub fn run_cli<I, S, E, L>(
        &self,
        args: I,
        export_fn: E,
        mut lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        E: FnOnce() -> Result<ExportedDataset, String>,
        L: FnMut(&[u8]) -> Result<EvalSummary, String>,
    {
        self.run_cli_with_role(args, export_fn, |_role, bytes| lockbox_eval_fn(bytes))
    }

    /// Same as [`Self::run_cli`], passing [`EvalRole::Candidate`] / [`EvalRole::Incumbent`]
    /// explicitly to `lockbox_eval_fn`.
    pub fn run_cli_with_role<I, S, E, L>(
        &self,
        args: I,
        export_fn: E,
        mut lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        E: FnOnce() -> Result<ExportedDataset, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        let cmd = AutoLoopCommand::parse(args)?;
        let out = match cmd {
            AutoLoopCommand::Help => AutoLoopCli::usage("autoloop"),
            AutoLoopCommand::RunOnce => {
                let res = self.run_once_with_stderr_default(export_fn, lockbox_eval_fn)?;
                format_run_once_summary(&res, None)
            }
            AutoLoopCommand::PublishOnly => {
                let project = &self.config.retrain.vertical_id;
                let dataset = export_fn()?;
                if !dataset.pii_scrubbed {
                    return Err(format!(
                        "refusing publish-only upload for `{project}`: pii_scrubbed must be true"
                    ));
                }
                let shard_refs: Vec<(&str, &[u8])> = dataset
                    .shards
                    .iter()
                    .map(|s| (s.name.as_str(), s.bytes.as_slice()))
                    .collect();
                let rep =
                    self.publisher
                        .publish_shards(project, &dataset.scrub_policy, &shard_refs)?;
                serde_json::json!({
                    "cmd": "publish-only",
                    "project": project,
                    "manifest_url": rep.manifest_url,
                    "uploaded": rep.shards_uploaded,
                    "deduped": rep.shards_deduped,
                    "total_shards": rep.manifest.shards.len(),
                })
                .to_string()
            }
            AutoLoopCommand::EvalCandidate(path) => self
                .eval_candidate_readonly(&path, |bytes| {
                    lockbox_eval_fn(EvalRole::Candidate, bytes)
                })?,
            AutoLoopCommand::Status => self.status_summary(None),
        };
        println!("{out}");
        Ok(out)
    }

    /// Zero-boilerplate CLI entrypoint backed by [`IncrementalDataset`] (`published.json`
    /// sealed-partition ledger). Prints and returns a crisp 1-line summary.
    pub fn run_cli_incremental<I, S, F, L>(
        &self,
        args: I,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[PartitionRef],
        read_bytes_fn: F,
        mut lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        F: FnMut(&str) -> Result<Vec<u8>, String>,
        L: FnMut(&[u8]) -> Result<EvalSummary, String>,
    {
        self.run_cli_incremental_with_role(
            args,
            ledger_path,
            scrub_policy,
            partitions,
            read_bytes_fn,
            |_role, bytes| lockbox_eval_fn(bytes),
        )
    }

    /// Same as [`Self::run_cli_incremental`], passing [`EvalRole::Candidate`] / [`EvalRole::Incumbent`]
    /// explicitly to `lockbox_eval_fn`.
    pub fn run_cli_incremental_with_role<I, S, F, L>(
        &self,
        args: I,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[PartitionRef],
        read_bytes_fn: F,
        mut lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        F: FnMut(&str) -> Result<Vec<u8>, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        let cmd = AutoLoopCommand::parse(args)?;
        let ledger_ref = ledger_path.as_ref();
        let out = match cmd {
            AutoLoopCommand::Help => AutoLoopCli::usage("autoloop"),
            AutoLoopCommand::RunOnce => {
                let (sync, res) = self.run_once_incremental_with_stderr_default(
                    ledger_ref,
                    scrub_policy,
                    partitions,
                    read_bytes_fn,
                    lockbox_eval_fn,
                )?;
                format_run_once_summary(&res, Some(&sync))
            }
            AutoLoopCommand::PublishOnly => {
                let project = &self.config.retrain.vertical_id;
                let inc = IncrementalDataset::open(ledger_ref, self.publisher.clone())
                    .map_err(|e| format!("open incremental ledger: {e}"))?;
                let sync = inc.sync_partitions(project, scrub_policy, partitions, read_bytes_fn)?;
                serde_json::json!({
                    "cmd": "publish-only",
                    "project": project,
                    "manifest_url": sync.manifest_url,
                    "uploaded": sync.uploaded,
                    "deduped": sync.deduped_via_head,
                    "skipped_sealed": sync.skipped_sealed,
                    "skipped_unchanged_open": sync.skipped_unchanged_open,
                    "total_shards": sync.total_shards,
                })
                .to_string()
            }
            AutoLoopCommand::EvalCandidate(path) => self
                .eval_candidate_readonly(&path, |bytes| {
                    lockbox_eval_fn(EvalRole::Candidate, bytes)
                })?,
            AutoLoopCommand::Status => self.status_summary(Some(ledger_ref)),
        };
        println!("{out}");
        Ok(out)
    }

    /// Streaming `O(1)`-RAM CLI entrypoint backed by [`FilePartitionRef`] / [`crate::DatasetCorpus`]
    /// and optional auto-chunking (`max_chunk_bytes`, e.g. `Some(64 * 1024 * 1024)`), passing
    /// [`EvalRole`] to `lockbox_eval_fn` and emitting concise `stderr` progress by default.
    pub fn run_cli_incremental_files_with_role<I, S, L>(
        &self,
        args: I,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[FilePartitionRef],
        max_chunk_bytes: Option<u64>,
        mut lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        let cmd = AutoLoopCommand::parse(args)?;
        let ledger_ref = ledger_path.as_ref();
        let out = match cmd {
            AutoLoopCommand::Help => AutoLoopCli::usage("autoloop"),
            AutoLoopCommand::RunOnce => {
                let progress: Option<&(dyn Fn(&SandboxJobStatus) + Send + Sync)> =
                    self.on_status.as_deref().or(Some(&print_stderr_progress));
                let (sync, res) = self.run_once_incremental_files_inner(
                    ledger_ref,
                    scrub_policy,
                    partitions,
                    max_chunk_bytes,
                    None::<fn(&[u8]) -> Result<ReplayAuditReport, String>>,
                    lockbox_eval_fn,
                    progress,
                )?;
                format_run_once_summary(&res, Some(&sync))
            }
            AutoLoopCommand::PublishOnly => {
                let project = &self.config.retrain.vertical_id;
                let mut inc = IncrementalDataset::open(ledger_ref, self.publisher.clone())
                    .map_err(|e| format!("open incremental ledger: {e}"))?
                    .with_stderr_progress(true);
                if let Some(chunk_bytes) = max_chunk_bytes {
                    inc = inc.with_max_chunk_bytes(chunk_bytes);
                }
                let sync = inc.sync_file_partitions(project, scrub_policy, partitions)?;
                serde_json::json!({
                    "cmd": "publish-only",
                    "project": project,
                    "manifest_url": sync.manifest_url,
                    "uploaded": sync.uploaded,
                    "deduped": sync.deduped_via_head,
                    "skipped_sealed": sync.skipped_sealed,
                    "skipped_unchanged_open": sync.skipped_unchanged_open,
                    "total_shards": sync.total_shards,
                })
                .to_string()
            }
            AutoLoopCommand::EvalCandidate(path) => self
                .eval_candidate_readonly(&path, |bytes| {
                    lockbox_eval_fn(EvalRole::Candidate, bytes)
                })?,
            AutoLoopCommand::Status => self.status_summary(Some(ledger_ref)),
        };
        println!("{out}");
        Ok(out)
    }

    fn eval_candidate_readonly<L>(&self, path: &Path, lockbox_eval_fn: L) -> Result<String, String>
    where
        L: FnOnce(&[u8]) -> Result<EvalSummary, String>,
    {
        let mut bytes =
            std::fs::read(path).map_err(|e| format!("read candidate {}: {e}", path.display()))?;
        let (obs_dim, hidden_size, num_layers, num_actions) =
            self.config.shape_hint.unwrap_or((0, 0, 0, 0));
        let base_meta = PolicyMetadata {
            obs_dim,
            hidden_size,
            num_layers,
            num_actions,
            sdk_major: 0,
            sdk_minor: 7,
            sdk_patch: 2,
            flags: 0,
            val_score: 0.0,
            git_sha_prefix: self.config.git_sha_prefix,
            dataset_hash_prefix: 0,
            schema_hash: self.config.schema_hash,
            trained_at_ms: 0,
        };
        let meta = stamp_wmd1_footer(&mut bytes, base_meta)
            .map_err(|e| format!("WMD1 verify/stamp failed: {e}"))?;
        let eval = lockbox_eval_fn(&bytes)?;
        let passes_gate = eval.passes_lockbox_gate(
            self.config.retrain.min_active_rate,
            self.config.retrain.max_allowed_drawdown,
        );
        let beats_incumbent = self.config.incumbent_eval.as_ref().is_none_or(|inc| {
            eval.trimmed_mean_top_k
                > inc.trimmed_mean_top_k + self.config.retrain.min_improvement_delta
        });
        let verdict = if !passes_gate {
            "reject_lockbox_gate"
        } else if !beats_incumbent {
            "reject_did_not_beat_champion"
        } else {
            "would_promote"
        };
        Ok(serde_json::json!({
            "cmd": "eval-only",
            "path": path.display().to_string(),
            "schema_hash": format!("0x{:016x}", meta.schema_hash),
            "episodes": eval.num_episodes,
            "mean_return": eval.mean_return,
            "trimmed_mean_top_k": eval.trimmed_mean_top_k,
            "active_rate": eval.active_rate,
            "max_drawdown": eval.max_drawdown,
            "passes_gate": passes_gate,
            "verdict": verdict,
        })
        .to_string())
    }

    fn status_summary(&self, ledger_path: Option<&Path>) -> String {
        let champ_path = self.store.champion_path();
        let generation = self.store.champion_generation();
        let meta = std::fs::read(&champ_path)
            .ok()
            .and_then(|b| PolicyMetadata::strip_from(&b).map(|(_, m)| m));

        let ledger_json = ledger_path.and_then(|lp| {
            let inc = IncrementalDataset::open(lp, self.publisher.clone()).ok()?;
            let map = inc.load_ledger().ok()?;
            let sealed = map.values().filter(|e| e.sealed).count();
            let open = map.len().saturating_sub(sealed);
            Some(serde_json::json!({
                "path": inc.ledger_path().display().to_string(),
                "total": map.len(),
                "sealed": sealed,
                "open": open,
            }))
        });

        serde_json::json!({
            "cmd": "status",
            "project": self.config.retrain.vertical_id,
            "keyless": self.publisher.is_keyless(),
            "champion_path": champ_path.display().to_string(),
            "champion_exists": champ_path.exists(),
            "generation": generation,
            "schema_hash": meta.map(|m| format!("0x{:016x}", m.schema_hash)),
            "val_score": meta.map(|m| m.val_score),
            "trained_at_ms": meta.map(|m| m.trained_at_ms),
            "published_ledger": ledger_json,
        })
        .to_string()
    }
}

/// Parsed CLI subcommand for [`AutoLoopCli`] / [`AutoLoopRunner::run_cli`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoLoopCommand {
    /// Run full 5-step pipeline (default when no subcommand is given).
    RunOnce,
    /// Export & publish shards + `manifest.json` without submitting a GPU job.
    PublishOnly,
    /// Stamp/verify `WMD1` + run local `lockbox_eval_fn` on a candidate file without promoting.
    EvalCandidate(PathBuf),
    /// Print current champion metadata (`schema_hash`, `val_score`, `trained_at_ms`) + ledger status.
    Status,
    /// Print CLI usage help.
    Help,
}

impl AutoLoopCommand {
    /// Parse subcommand arguments (e.g. `std::env::args().skip(1)`) with zero external deps.
    pub fn parse<I, S>(args: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut iter = args.into_iter();
        let Some(first_raw) = iter.next() else {
            return Ok(Self::RunOnce);
        };
        let first = first_raw.as_ref().trim();
        let cmd = match first {
            "" | "run-once" => Self::RunOnce,
            "publish-only" => Self::PublishOnly,
            "status" => Self::Status,
            "help" | "-h" | "--help" => Self::Help,
            "eval-only" => {
                let Some(path_raw) = iter.next() else {
                    return Err(
                        "eval-only requires <path> (e.g. `eval-only ./candidate.wrl6`)".into(),
                    );
                };
                let p = path_raw.as_ref().trim();
                if p.is_empty() || p.starts_with('-') {
                    return Err(format!("invalid candidate path for eval-only: `{p}`"));
                }
                Self::EvalCandidate(PathBuf::from(p))
            }
            other => {
                return Err(format!(
                    "unknown command or flag `{other}`\n{}",
                    AutoLoopCli::usage("autoloop")
                ));
            }
        };
        if let Some(extra) = iter.next() {
            return Err(format!(
                "unexpected extra argument `{}`\n{}",
                extra.as_ref(),
                AutoLoopCli::usage("autoloop")
            ));
        }
        Ok(cmd)
    }
}

/// Zero-dependency CLI dispatcher namespace for [`AutoLoopRunner`].
pub struct AutoLoopCli;

impl AutoLoopCli {
    #[must_use]
    pub fn usage(bin_name: &str) -> String {
        format!(
            "Usage: {bin_name} [run-once | publish-only | eval-only <path> | status | --help]\n\
             \n\
             Commands:\n\
               run-once           Export, publish to R2, submit & wait, pull, eval, and promote (default)\n\
               publish-only       Export and publish shards + manifest.json without submitting a job\n\
               eval-only <path>   Verify/stamp WMD1 and run local lockbox eval without promoting\n\
               status             Show active champion metadata and incremental ledger status\n\
               --help, -h         Show this help message"
        )
    }

    /// Convenience wrapper delegating to [`AutoLoopRunner::run_cli`].
    pub fn run<I, S, E, L>(
        runner: &AutoLoopRunner,
        args: I,
        export_fn: E,
        lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        E: FnOnce() -> Result<ExportedDataset, String>,
        L: FnMut(&[u8]) -> Result<EvalSummary, String>,
    {
        runner.run_cli(args, export_fn, lockbox_eval_fn)
    }

    /// Convenience wrapper delegating to [`AutoLoopRunner::run_cli_with_role`].
    pub fn run_with_role<I, S, E, L>(
        runner: &AutoLoopRunner,
        args: I,
        export_fn: E,
        lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        E: FnOnce() -> Result<ExportedDataset, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        runner.run_cli_with_role(args, export_fn, lockbox_eval_fn)
    }

    /// Convenience wrapper delegating to [`AutoLoopRunner::run_cli_incremental`].
    pub fn run_incremental<I, S, F, L>(
        runner: &AutoLoopRunner,
        args: I,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[PartitionRef],
        read_bytes_fn: F,
        lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        F: FnMut(&str) -> Result<Vec<u8>, String>,
        L: FnMut(&[u8]) -> Result<EvalSummary, String>,
    {
        runner.run_cli_incremental(
            args,
            ledger_path,
            scrub_policy,
            partitions,
            read_bytes_fn,
            lockbox_eval_fn,
        )
    }

    /// Convenience wrapper delegating to [`AutoLoopRunner::run_cli_incremental_with_role`].
    pub fn run_incremental_with_role<I, S, F, L>(
        runner: &AutoLoopRunner,
        args: I,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[PartitionRef],
        read_bytes_fn: F,
        lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        F: FnMut(&str) -> Result<Vec<u8>, String>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        runner.run_cli_incremental_with_role(
            args,
            ledger_path,
            scrub_policy,
            partitions,
            read_bytes_fn,
            lockbox_eval_fn,
        )
    }

    /// Convenience wrapper delegating to [`AutoLoopRunner::run_cli_incremental_files_with_role`]
    /// for `O(1)`-RAM streaming file partitions + optional auto-chunking.
    pub fn run_incremental_files_with_role<I, S, L>(
        runner: &AutoLoopRunner,
        args: I,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[FilePartitionRef],
        max_chunk_bytes: Option<u64>,
        lockbox_eval_fn: L,
    ) -> Result<String, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String>,
    {
        runner.run_cli_incremental_files_with_role(
            args,
            ledger_path,
            scrub_policy,
            partitions,
            max_chunk_bytes,
            lockbox_eval_fn,
        )
    }
}

/// Long-running in-process autonomous self-improvement daemon (`v0.7.4`).
///
/// Couples [`AutoLoopScheduler`] with [`AutoLoopRunner`] so a service runs periodic
/// cadence-gated retrains AND exposes an immediate [`Self::trigger_now`] / [`Self::trigger_handle`]
/// hook (e.g. `POST /rl/trigger`) without needing a separate binary.
pub struct AutoLoopDaemon {
    scheduler: AutoLoopScheduler,
}

impl AutoLoopDaemon {
    /// Spawn a background daemon driving `runner.run_once_with_role(...)` whenever cadence
    /// thresholds are met OR [`Self::trigger_now`] is called.
    pub fn spawn<C, E, L>(
        runner: AutoLoopRunner,
        state_dir: impl AsRef<Path>,
        poll_interval: Duration,
        counts_fn: C,
        mut export_fn: E,
        mut lockbox_eval_fn: L,
    ) -> std::io::Result<Self>
    where
        C: FnMut() -> RetrainCounts + Send + 'static,
        E: FnMut() -> Result<ExportedDataset, String> + Send + 'static,
        L: FnMut(EvalRole, &[u8]) -> Result<EvalSummary, String> + Send + 'static,
    {
        let cfg = runner.config.retrain.clone();
        let timeout_secs = runner.config.job_timeout_secs;
        let scheduler = AutoLoopScheduler::spawn(
            cfg,
            state_dir,
            poll_interval,
            timeout_secs,
            counts_fn,
            move |_spec| {
                let outcome = runner.run_once_with_role(&mut export_fn, &mut lockbox_eval_fn)?;
                Ok(outcome.job_id)
            },
        )?;
        Ok(Self { scheduler })
    }

    /// Immediately trigger one full autoloop cycle on the background daemon thread.
    #[inline]
    pub fn trigger_now(&self) {
        self.scheduler.trigger_now();
    }

    /// Obtain a cloneable [`AutoLoopTriggerHandle`] to wire into HTTP handlers.
    #[inline]
    #[must_use]
    pub fn trigger_handle(&self) -> AutoLoopTriggerHandle {
        self.scheduler.trigger_handle()
    }

    /// Snapshot live daemon stats (`runs_submitted`, `last_job_id`, `last_error`, etc.).
    #[inline]
    #[must_use]
    pub fn stats(&self) -> AutoLoopStats {
        self.scheduler.stats()
    }

    /// Stop and join the background daemon thread cleanly.
    #[inline]
    pub fn stop(&mut self) {
        self.scheduler.stop();
    }
}

fn print_stderr_progress(st: &SandboxJobStatus) {
    match st.node.as_deref() {
        Some(node) if !node.is_empty() => {
            eprintln!(
                "[autoloop] job_id={} status={} node={node}",
                st.id, st.status
            );
        }
        _ => {
            if st.status.is_empty() || st.status == "queued" {
                eprintln!("[autoloop] submitted job_id={} status={}", st.id, st.status);
            } else {
                eprintln!("[autoloop] job_id={} status={}", st.id, st.status);
            }
        }
    }
}

fn validate_train_cmd(cmd: &str) -> Result<(), String> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() || trimmed.contains("watt_train_v6.py") {
        return Err(
            "AutoLoopRunner: AutoRetrainConfig::train_cmd must be explicitly configured (cannot be empty or placeholder `watt_train_v6.py`)"
                .into(),
        );
    }
    Ok(())
}

fn format_run_once_summary(
    res: &AutoLoopRunOutcome,
    sync: Option<&IncrementalSyncReport>,
) -> String {
    let promote_str = match res.promote {
        PromoteOutcome::Promoted { generation } => format!("promoted:gen={generation}"),
        PromoteOutcome::RejectedLiveGuard => "rejected:live_guard".into(),
        PromoteOutcome::RejectedLockboxGate => "rejected:lockbox_gate".into(),
        PromoteOutcome::RejectedDidNotBeatChampion => "rejected:did_not_beat_champion".into(),
        PromoteOutcome::Held => "held:lcb_inconclusive".into(),
        PromoteOutcome::Unseeded => "held:unseeded".into(),
    };
    serde_json::json!({
        "cmd": "run-once",
        "job_id": res.job_id,
        "manifest_url": res.manifest_url,
        "schema_hash": format!("0x{:016x}", res.meta.schema_hash),
        "trimmed_mean_top_k": res.eval.trimmed_mean_top_k,
        "promote": promote_str,
        "skipped_sealed": sync.map(|s| s.skipped_sealed),
        "uploaded": sync.map(|s| s.uploaded),
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use std::thread;
    use watt_rl_sdk::{
        schema_hash_fields, DecisionHead, HeadKind, MultiHeadPolicy, VerifiedPolicy,
        POLICY_FOOTER_BYTES,
    };

    fn make_raw_wrl6() -> Vec<u8> {
        let pol = MultiHeadPolicy::new(
            4,
            4,
            1,
            vec![0.1; 16],
            vec![0.0; 4],
            vec![vec![0.05; 48]],
            vec![vec![0.0; 12]],
            vec![DecisionHead::with_kind(
                "a",
                HeadKind::Discrete,
                2,
                4,
                vec![0.1; 8],
                vec![0.0; 2],
            )
            .unwrap()],
            vec![],
            0.0,
        )
        .unwrap();
        pol.to_bytes()
    }

    #[test]
    fn autoloop_runner_5_step_pipeline_and_guards() {
        watt_rl_sdk::set_training_freeze_override(Some(false));
        let candidate_raw = Arc::new(make_raw_wrl6());
        let status_polls = Arc::new(AtomicUsize::new(0));
        let r2_puts = Arc::new(AtomicUsize::new(0));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cand_srv = Arc::clone(&candidate_raw);
        let polls_srv = Arc::clone(&status_polls);
        let puts_srv = Arc::clone(&r2_puts);

        let srv = thread::spawn(move || {
            for stream in listener.incoming().take(7) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&req_bytes);
                let first = req.lines().next().unwrap_or("");
                if first.starts_with("HEAD ") {
                    let _ = s.write_all(
                        b"HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                } else if first.starts_with("PUT ") {
                    puts_srv.fetch_add(1, Ordering::Relaxed);
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                } else if first.starts_with("POST /v1/sandbox/jobs") {
                    let body = r#"{"id":"job-42","status":"queued"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if first.starts_with("GET /v1/sandbox/jobs/job-42/artifacts/") {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
                        cand_srv.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(&cand_srv);
                } else if first.starts_with("GET /v1/sandbox/jobs/job-42") {
                    let p = polls_srv.fetch_add(1, Ordering::Relaxed);
                    let body = if p == 0 {
                        r#"{"id":"job-42","status":"running"}"#
                    } else {
                        r#"{"id":"job-42","status":"succeeded","exit_code":0}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = s.write_all(resp.as_bytes());
                }
            }
        });

        let base = format!("http://{addr}");
        let dir = std::env::temp_dir().join(format!("watt_autoloop_runner_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChampionStore::open(&dir).unwrap();
        let schema_hash = schema_hash_fields(1, 4, &["f0", "f1", "f2", "f3"]);
        let mut retrain_cfg =
            AutoRetrainConfig::default_for("quant", "https://github.com/a21ai/quant");
        assert!(retrain_cfg.train_cmd.is_empty());
        // Guard 0: empty train_cmd and placeholder watt_train_v6.py fail fast
        assert!(validate_train_cmd(&retrain_cfg.train_cmd).is_err());
        assert!(validate_train_cmd("python3 watt_train_v6.py --out x").is_err());
        retrain_cfg.train_cmd = "cargo run --release --bin train".into();

        let mut run_cfg = AutoLoopRunConfig::new(retrain_cfg, schema_hash);
        run_cfg.poll_interval = Duration::from_millis(5);
        run_cfg.max_wait = Duration::from_secs(5);

        let runner = AutoLoopRunner::new(
            run_cfg,
            WattConfig::new(&base, "test-key"),
            R2Config {
                endpoint: base,
                bucket: "watt-rl-datasets".into(),
                access_key_id: "AKIA".into(),
                secret_access_key: "SECRET".into(),
            },
            store.clone(),
        );

        // Guard 1: refuses pii_scrubbed == false
        assert!(runner
            .run_once(
                || Ok(ExportedDataset {
                    pii_scrubbed: false,
                    scrub_policy: String::new(),
                    shards: vec![ExportedShard {
                        name: "20261201.wt02".into(),
                        bytes: vec![1, 2, 3],
                    }],
                }),
                |_| unreachable!(),
            )
            .is_err());

        // Guard 2: refuses *lockbox* shard and empty (<= 12 byte) datasets before any HTTP call
        assert!(runner
            .run_once(
                || Ok(ExportedDataset {
                    pii_scrubbed: true,
                    scrub_policy: "no-pii-v1".into(),
                    shards: vec![ExportedShard {
                        name: "20261201.wt02".into(),
                        bytes: vec![0u8; 12],
                    }],
                }),
                |_| unreachable!(),
            )
            .is_err());
        assert!(runner
            .run_once(
                || Ok(ExportedDataset {
                    pii_scrubbed: true,
                    scrub_policy: "no-pii-v1".into(),
                    shards: vec![ExportedShard {
                        name: "sealed_lockbox.wt02".into(),
                        bytes: vec![1u8; 32],
                    }],
                }),
                |_| unreachable!(),
            )
            .is_err());

        // Full 5-step happy path
        let outcome = runner
            .run_once(
                || {
                    Ok(ExportedDataset {
                        pii_scrubbed: true,
                        scrub_policy: "no-pii-v1".into(),
                        shards: vec![ExportedShard {
                            name: "20261201.wt02".into(),
                            bytes: b"shard-payload".to_vec(),
                        }],
                    })
                },
                |cand_bytes| {
                    // Verify WMD1 footer was already stamped before lockbox_eval_fn!
                    let (_, meta) = PolicyMetadata::strip_from(cand_bytes)
                        .expect("WMD1 stamped before lockbox eval");
                    assert_eq!(meta.schema_hash, schema_hash);
                    Ok(EvalSummary {
                        num_episodes: 20,
                        num_active: 16,
                        mean_return: 1.5,
                        median_return: 1.2,
                        median_active_return: 1.3,
                        trimmed_mean_top_k: 1.1,
                        win_rate: 0.75,
                        active_rate: 0.8,
                        max_drawdown: 0.05,
                        worst_episode: -0.2,
                        best_episode: 3.0,
                    })
                },
            )
            .expect("full 5-step pipeline succeeds");

        assert_eq!(outcome.job_id, "job-42");
        assert_eq!(outcome.manifest_url, "r2://quant/manifest.json");
        assert_eq!(outcome.meta.schema_hash, schema_hash);
        assert!((outcome.meta.val_score - 1.1).abs() < 1e-6);
        assert_eq!(outcome.promote, PromoteOutcome::Promoted { generation: 1 });
        assert_eq!(r2_puts.load(Ordering::Relaxed), 2); // shard + manifest.json
        assert!(store.champion_path().exists());

        // Regression guard: promoted file has EXACTLY one 56-byte WMD1 footer and loads via VerifiedPolicy!
        let promoted_bytes = std::fs::read(store.champion_path()).unwrap();
        assert_eq!(
            promoted_bytes.len(),
            candidate_raw.len() + POLICY_FOOTER_BYTES
        );
        let (_pol, verified_meta) =
            VerifiedPolicy::from_bytes_verified(&promoted_bytes, schema_hash, 4)
                .expect("promoted checkpoint passes VerifiedPolicy::from_bytes_verified");
        assert_eq!(verified_meta.schema_hash, schema_hash);
        assert!((verified_meta.val_score - 1.1).abs() < 1e-6);

        // v0.7.9: AutoLoopRunner automatically appends LineageEntry to champions/lineage.jsonl!
        let lineage = LineageLog::for_champion_store(&store)
            .expect("open lineage log")
            .read_recent(16)
            .expect("read lineage entries");
        assert_eq!(lineage.len(), 1);
        assert_eq!(lineage[0].generation, 1);
        assert_eq!(lineage[0].verdict, "promoted");
        assert_eq!(lineage[0].schema_hash, schema_hash);
        assert!((lineage[0].val_score - 1.1).abs() < 1e-6);
        assert_eq!(lineage[0].job_id.as_deref(), Some("job-42"));
        assert_eq!(lineage[0].shard_count, Some(1));
        assert!(lineage[0].duration_secs.is_some());
        assert_eq!(lineage[0].metrics.len(), 3);

        let _ = srv.join();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn autoloop_cli_parses_all_commands_and_dispatches_eval_and_status() {
        // 1. Argument parsing
        assert_eq!(
            AutoLoopCommand::parse(Vec::<String>::new()).unwrap(),
            AutoLoopCommand::RunOnce
        );
        assert_eq!(
            AutoLoopCommand::parse(["run-once"]).unwrap(),
            AutoLoopCommand::RunOnce
        );
        assert_eq!(
            AutoLoopCommand::parse(["publish-only"]).unwrap(),
            AutoLoopCommand::PublishOnly
        );
        assert_eq!(
            AutoLoopCommand::parse(["eval-only", "/tmp/cand.wrl6"]).unwrap(),
            AutoLoopCommand::EvalCandidate(PathBuf::from("/tmp/cand.wrl6"))
        );
        assert_eq!(
            AutoLoopCommand::parse(["status"]).unwrap(),
            AutoLoopCommand::Status
        );
        assert_eq!(
            AutoLoopCommand::parse(["--help"]).unwrap(),
            AutoLoopCommand::Help
        );
        assert!(AutoLoopCommand::parse(["eval-only"]).is_err());
        assert!(AutoLoopCommand::parse(["eval-only", "--bogus"]).is_err());
        assert!(AutoLoopCommand::parse(["--unknown-flag"]).is_err());
        assert!(AutoLoopCommand::parse(["status", "extra"]).is_err());

        // 2. End-to-end eval-only & status dispatch without mutating champion
        let dir = std::env::temp_dir().join(format!("watt_cli_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChampionStore::open(&dir).unwrap();
        let cand_path = dir.join("candidate.wrl6");
        std::fs::write(&cand_path, make_raw_wrl6()).unwrap();

        let schema_hash = schema_hash_fields(1, 4, &["f0", "f1", "f2", "f3"]);
        let run_cfg = AutoLoopRunConfig::new(
            AutoRetrainConfig::default_for("quant", "https://github.com/a21ai/quant"),
            schema_hash,
        );
        let runner = AutoLoopRunner::new_keyless(
            run_cfg,
            WattConfig::new("http://127.0.0.1:1", "k"),
            store.clone(),
        );

        let eval_out = runner
            .run_cli(
                ["eval-only", cand_path.to_str().unwrap()],
                || unreachable!("eval-only must not call export_fn"),
                |bytes| {
                    let (_, m) = PolicyMetadata::strip_from(bytes).expect("WMD1 stamped");
                    assert_eq!(m.schema_hash, schema_hash);
                    Ok(EvalSummary {
                        num_episodes: 10,
                        num_active: 9,
                        mean_return: 1.2,
                        median_return: 1.0,
                        median_active_return: 1.1,
                        trimmed_mean_top_k: 0.9,
                        win_rate: 0.8,
                        active_rate: 0.9,
                        max_drawdown: 0.04,
                        worst_episode: -0.1,
                        best_episode: 2.0,
                    })
                },
            )
            .expect("eval-only succeeds");
        assert!(eval_out.contains("\"verdict\":\"would_promote\""));
        assert!(
            !store.champion_path().exists(),
            "eval-only must not mutate champion"
        );

        let status_out =
            AutoLoopCli::run(&runner, ["status"], || unreachable!(), |_| unreachable!())
                .expect("status succeeds");
        assert!(status_out.contains("\"cmd\":\"status\""));
        assert!(status_out.contains("\"keyless\":true"));
        assert!(status_out.contains("\"champion_exists\":false"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v074_eval_role_dynamic_incumbent_and_sandbox_4xx_body_surfacing() {
        watt_rl_sdk::set_training_freeze_override(Some(false));
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");

        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(1) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let body = r#"{"error":"invalid image tag: no-such-image"}"#;
                let resp = format!(
                    "HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        let client = WattSandboxClient::new(WattConfig::new(&base, "watt_test"));
        let mut cfg = AutoRetrainConfig::default_for("asg", "https://example.com/asg.git");
        cfg.train_cmd = "echo ok".into();
        let spec = SandboxJobSpec::from_config(&cfg, 60);
        let err = client.submit(&spec).unwrap_err();
        assert!(
            err.contains("HTTP 400") && err.contains("invalid image tag: no-such-image"),
            "expected HTTP 400 body in sandbox submit error, got: {err}"
        );
        let _ = srv.join();
    }

    #[test]
    fn v074_wait_until_done_with_progress_emits_status_and_node_changes() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");

        // 4 polls: queued (no node) -> running (aspen-006) -> running (aspen-006, duplicate!) -> succeeded (aspen-006)
        let bodies = [
            r#"{"id":"job-q1","status":"queued"}"#,
            r#"{"id":"job-q1","status":"running","node":"aspen-006"}"#,
            r#"{"id":"job-q1","status":"running","node":"aspen-006"}"#,
            r#"{"id":"job-q1","status":"succeeded","node":"aspen-006","exit_code":0}"#,
        ];
        let srv = std::thread::spawn(move || {
            for body in bodies {
                let mut s = listener.incoming().next().unwrap().unwrap();
                let mut buf = [0u8; 4096];
                let _ = s.read(&mut buf);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });

        let client = WattSandboxClient::new(WattConfig::new(&base, "watt_test"));
        let mut events: Vec<(String, Option<String>)> = Vec::new();
        let done = client
            .wait_until_done_with_progress(
                "job-q1",
                Duration::from_millis(5),
                Duration::from_secs(5),
                |st| events.push((st.status.clone(), st.node.clone())),
            )
            .expect("poll succeeds");
        assert!(done.is_success());
        assert_eq!(done.node.as_deref(), Some("aspen-006"));
        // Duplicate ("running", Some("aspen-006")) poll must be deduplicated -> 3 distinct transitions
        assert_eq!(
            events,
            vec![
                ("queued".to_string(), None),
                ("running".to_string(), Some("aspen-006".to_string())),
                ("succeeded".to_string(), Some("aspen-006".to_string())),
            ]
        );
        let _ = srv.join();
    }

    #[test]
    fn v081_autoloop_runner_uses_first_class_train_jobs_api() {
        watt_rl_sdk::set_training_freeze_override(Some(false));
        use std::io::{Read, Write};
        use std::net::TcpListener;
        use watt_rl_sdk::{DecisionHead, MultiHeadPolicy};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");

        let pol = MultiHeadPolicy::new(
            4,
            8,
            1,
            vec![0.1; 8 * 4],
            vec![0.0; 8],
            vec![vec![0.05; 3 * 8 * 8]],
            vec![vec![0.0; 3 * 8]],
            vec![DecisionHead::new("act", 2, 8, vec![0.1; 16], vec![0.0; 2]).unwrap()],
            vec![0.0; 8],
            0.0,
        )
        .unwrap();
        let cand_raw = pol.to_bytes();
        let cand_srv = cand_raw.clone();
        let base_srv = base.clone();

        // Sequence:
        //   1: POST /v1/datasets/presign (shard)
        //   2: PUT  /r2-put/20261201.wt02
        //   3: POST /v1/datasets/presign (manifest.json)
        //   4: PUT  /r2-put/manifest.json
        //   5: POST /v1/train/jobs -> 202 Accepted (verifies mode="wt02", wt02.stream=2, wt02.loops=1)
        //   6: GET  /v1/train/jobs/tr-99 -> 503 transient (must retry!)
        //   7: GET  /v1/train/jobs/tr-99 -> 200 succeeded
        //   8: GET  /v1/train/jobs/tr-99/artifacts/candidate.wrl6 -> 200 bytes
        let srv = std::thread::spawn(move || {
            let mut poll_n = 0usize;
            for stream in listener.incoming().take(8) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let he = header_end.unwrap_or(req_bytes.len());
                let hdr_str = String::from_utf8_lossy(&req_bytes[..he]);
                let first = hdr_str.lines().next().unwrap_or("");
                let body = &req_bytes[he..he + content_len.min(req_bytes.len() - he)];

                if first.starts_with("POST /v1/datasets/presign") {
                    let v: serde_json::Value = serde_json::from_slice(body).unwrap();
                    let project = v["project"].as_str().unwrap();
                    let objs: Vec<serde_json::Value> = v["objects"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|o| {
                            let key = o["key"].as_str().unwrap();
                            serde_json::json!({
                                "key": key,
                                "status": "upload",
                                "put_url": format!("{base_srv}/r2-put/{key}")
                            })
                        })
                        .collect();
                    let rb = serde_json::json!({
                        "project": project,
                        "manifest_url": format!("r2://{project}/manifest.json"),
                        "objects": objs
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        rb.len(),
                        rb
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if first.starts_with("PUT /r2-put/") {
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                } else if first.starts_with("POST /v1/train/jobs") {
                    let v: serde_json::Value = serde_json::from_slice(body).unwrap();
                    assert_eq!(v["name"], "twetch");
                    assert_eq!(v["mode"], "wt02");
                    assert_eq!(v["dataset_manifest_url"], "r2://twetch/manifest.json");
                    assert_eq!(v["wt02"]["stream"], 2);
                    assert_eq!(v["wt02"]["loops"], 1);
                    let rb = r#"{"id":"tr-99","job_id":"tr-99","run":99,"mode":"wt02","status":"queued"}"#;
                    let resp = format!(
                        "HTTP/1.1 202 Accepted\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        rb.len(),
                        rb
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if first.starts_with("GET /v1/train/jobs/tr-99/artifacts/") {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
                        cand_srv.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(&cand_srv);
                } else if first.starts_with("GET /v1/train/jobs/tr-99") {
                    poll_n += 1;
                    if poll_n == 1 {
                        let _ = s.write_all(
                            b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 3\r\n\r\n503",
                        );
                    } else {
                        let rb = r#"{"id":"tr-99","job_id":"tr-99","run":99,"status":"succeeded","node":"twonknet-004","exit_code":0,"artifacts":["candidate.wrl6"]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                            rb.len(),
                            rb
                        );
                        let _ = s.write_all(resp.as_bytes());
                    }
                }
            }
        });

        let root = std::env::temp_dir().join(format!("watt_v081_train_api_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = ChampionStore::open(root.join("champions")).unwrap();
        let retrain = AutoRetrainConfig::wt02_default("twetch", 2);
        let mut cfg = AutoLoopRunConfig::new(retrain, 0x1234_5678);
        cfg.poll_interval = Duration::from_millis(5);
        cfg.max_wait = Duration::from_secs(5);

        let runner = AutoLoopRunner::new_keyless(cfg, WattConfig::new(&base, "watt_key"), store);
        let shard_file = root.join("20261201.wt02");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&shard_file, b"wt02-training-payload-bytes").unwrap();
        let parts = vec![FilePartitionRef::sealed("20261201.wt02", &shard_file)];

        let (_sync, outcome) = runner
            .run_once_incremental_files_with_role(
                root.join("ledger"),
                "no-pii-v1",
                &parts,
                None,
                None::<fn(&[u8]) -> Result<ReplayAuditReport, String>>,
                |_role, _bytes| {
                    Ok(EvalSummary {
                        num_episodes: 10,
                        num_active: 10,
                        mean_return: 1.4,
                        median_return: 1.3,
                        median_active_return: 1.3,
                        trimmed_mean_top_k: 1.25,
                        win_rate: 0.8,
                        active_rate: 1.0,
                        max_drawdown: 0.02,
                        worst_episode: 0.5,
                        best_episode: 2.0,
                    })
                },
            )
            .expect("first-class /v1/train/jobs run succeeds");
        assert_eq!(outcome.job_id, "tr-99");
        assert_eq!(outcome.promote, PromoteOutcome::Promoted { generation: 1 });

        let _ = srv.join();
        let _ = std::fs::remove_dir_all(&root);
    }
}
