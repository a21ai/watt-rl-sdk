//! Canonical Watt client (`v0.7.0`): replaces per-repo `watt.rs` / `watt_llm.rs` /
//! `watt_sandbox.rs` boilerplate across Twetch, ASG Glass, Shreddy's Tacos, Quant,
//! Clip RL, and Ordinals Wallet.
//!
//! Uses `ureq` (sync, minimal, zero `hyper`/`reqwest` version conflicts with downstream
//! services on `reqwest 0.11` or `0.12`) while keeping `watt-rl-sdk` strictly zero-dep.
//!
//! **Async Tokio callers:** Because `ureq` is blocking, async servers (`shreddys`, `asg`,
//! `worth`, `twetch`, `clip-rl`) should wrap `WattEmbedClient`, `WattLlmClient`, and
//! `WattSandboxClient` calls in `tokio::task::spawn_blocking`.

#![forbid(unsafe_code)]

pub mod auth;
pub mod autoloop_runner;
pub mod autopilot;
pub mod cabi_sign;
pub mod champion_sync;
pub mod control_client;
pub mod dataset;
pub mod dataset_builder;
pub mod embed;
pub mod hot;
pub mod job;
pub mod llm;
pub mod mind_sync;
pub mod pack;
pub mod project;
pub mod r2_store;
pub mod runtime_engine;
pub mod sandbox;
pub mod sweep;
pub mod train;

pub use auth::WattConfig;
pub use autoloop_runner::{
    AutoLoopCli, AutoLoopCommand, AutoLoopDaemon, AutoLoopRunConfig, AutoLoopRunOutcome,
    AutoLoopRunner, EvalRole, ExportedDataset, ExportedShard,
};
pub use autopilot::{
    probe_process, process_details, ActiveJobSummary, AutopilotCheck, AutopilotCheckConfig,
    AutopilotReport, AutopilotSnapshot, CheckStatus, DomainCheckResult, EndpointCheck, GitProbe,
    LedgerCompletenessCheck, ProcessCheck, ProcessInfo, ProcessState,
};
pub use cabi_sign::{
    load_or_generate_signing_key, sign_cabi_library, verify_cabi_library, SignedCabiLib,
};
pub use champion_sync::{
    ChampionPublishReport, ChampionSyncOutcome, ChampionWatchHandle, ChampionWatchStats,
    R2ChampionPublisher, R2ChampionWatcher, DEFAULT_CHAMPION_POLL_INTERVAL_SECS,
    LOCAL_CHAMPION_MANIFEST_FILENAME,
};
pub use control_client::{PostOutcome, WattControlClient, LEDGER_BATCH};
pub use dataset::{
    reassemble_chunked_shards, reassemble_chunked_shards_to, DatasetCache, DatasetCorpus,
    DatasetManifest, DatasetShard, DatasetTransport, FilePartitionRef, IncrementalDataset,
    IncrementalSyncReport, ObjectListing, PartitionRef, PublishedEntry, R2Config, R2PublishReport,
    R2Publisher, Wt02Partitioner, DEFAULT_PRESIGN_WAVE_SIZE, PRESIGN_MAX_BATCH,
    R2_DEFAULT_MAX_CONCURRENT_PUTS, R2_DEFAULT_PUT_TIMEOUT_SECS,
};
pub use dataset_builder::{BuiltDataset, DatasetBuilder};
pub use embed::{EmbedItemResult, EmbedRequest, WattEmbedClient};
pub use hot::HotPolicy;
pub use job::{Job, JobContext, SweepOutcome};
pub use llm::{ChatMessage, WattLlmClient};
pub use pack::{
    pack_wt02_zst_shards, pack_wt02_zst_shards_with_level, BuiltWt02Dataset, PackedWt02Shard,
    RowAction, RowContext, Wt02BuildOptions, Wt02DatasetBuilder, Wt02PackReport, Wt02Row,
    DEFAULT_WT02_ZSTD_LEVEL,
};
pub use project::{Project, ProjectHandle};
pub use r2_store::{ContentStore, MAX_OBJECT_BYTES};
pub use runtime_engine::{RuntimeEngine, RuntimeSpec};
pub use sandbox::{SandboxJobResponse, SandboxJobStatus, WattSandboxClient};
pub use sweep::{
    submit_and_wait_batch, BatchJobOutcome, FleetLineageConfig, PromotePredicate, SweepBatch,
    SweepReport, SweepRunner, TrialArtifact, TrialEval, TrialRecord,
};
pub use train::{
    TrainJobResponse, TrainJobStatus, TrainRunError, TrainRunResult, WattTrainClient,
    DEFAULT_TRAIN_ARTIFACT_ATTEMPTS, DEFAULT_TRAIN_ARTIFACT_TIMEOUT_SECS,
};
