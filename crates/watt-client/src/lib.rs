//! Canonical Watt client: auth, the control plane, R2 datasets and champions, `Project::sync`,
//! the train job API, and the embed and LLM clients (one client for every project).
//!
//! Uses `ureq` (sync, minimal, zero `hyper`/`reqwest` version conflicts with downstream
//! services on `reqwest 0.11` or `0.12`) while keeping `watt-rl-sdk` strictly zero-dep.
//!
//! **Async Tokio callers:** Because `ureq` is blocking, async project servers should wrap
//! `WattEmbedClient` and `WattLlmClient` calls in `tokio::task::spawn_blocking`.

#![forbid(unsafe_code)]

pub mod auth;
pub mod champion_sync;
pub mod control_client;
pub mod dataset;
pub mod embed;
pub mod llm;
pub mod mind_sync;
pub mod project;
pub mod r2_store;
pub mod sim;
pub mod tape_builder;
pub mod train;

pub use auth::WattConfig;
pub use champion_sync::{
    ChampionPublishReport, ChampionStore, ChampionSyncOutcome, ChampionWatchHandle,
    ChampionWatchStats, R2ChampionPublisher, R2ChampionWatcher,
    DEFAULT_CHAMPION_POLL_INTERVAL_SECS, LOCAL_CHAMPION_MANIFEST_FILENAME,
};
pub use control_client::{PostOutcome, WattControlClient};
pub use dataset::{
    reassemble_chunked_shards, reassemble_chunked_shards_to, DatasetCache, DatasetManifest,
    DatasetShard, DatasetTransport, FilePartitionRef, IncrementalDataset, IncrementalSyncReport,
    ObjectListing, PublishedEntry, R2Config, R2PublishReport, R2Publisher,
    DEFAULT_PRESIGN_WAVE_SIZE, PRESIGN_MAX_BATCH, R2_DEFAULT_MAX_CONCURRENT_PUTS,
    R2_DEFAULT_PUT_TIMEOUT_SECS,
};
pub use embed::{EmbedItemResult, EmbedRequest, WattEmbedClient};
pub use llm::{ChatMessage, WattLlmClient};
pub use project::{factor, Global, GlobalEvents, NoGlobal, OutcomeQuery, Project, Synced};
pub use r2_store::{ContentStore, MAX_OBJECT_BYTES};
pub use tape_builder::BuiltTape;
pub use train::{TrainJobResponse, TrainJobStatus, WattTrainClient};
