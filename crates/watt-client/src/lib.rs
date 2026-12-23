//! Canonical Watt client: auth, the control plane, R2 datasets and champions, `Project::sync`,
//! and the train job API (one client for every project).
//!
//! Uses `ureq` (sync, minimal, zero `hyper`/`reqwest` version conflicts with downstream
//! services on `reqwest 0.11` or `0.12`) while keeping `watt-rl-sdk` strictly zero-dep.

#![forbid(unsafe_code)]

mod auth;
pub mod cartridge;
mod champion_sync;
mod control_client;
mod dataset;
mod embed;
mod project;
mod r2_store;
pub mod rows;
pub mod sim;
mod tape_builder;

pub use auth::{watt_home, WattConfig};
pub use champion_sync::{
    ChampionStore, ChampionSyncOutcome, ChampionWatchHandle, ChampionWatcher, R2ChampionWatcher,
    DEFAULT_CHAMPION_POLL_INTERVAL_SECS,
};
pub use control_client::{ProjectSummary, WattControlClient};
pub use dataset::{civil_ymd, DatasetCache, DatasetManifest, DatasetShard, R2Config};
pub use embed::{embed_image, embed_text, quantize_unit_i8, WattEmbedClient, EMBED_MODEL};
pub use project::{factor, Act, FactorPropensity, Outcome, Project, Rank, Synced};
pub use r2_store::{ContentStore, WattTransport, MAX_OBJECT_BYTES};
pub use tape_builder::{
    AppendStats, BuiltTape, DupeKey, HeadMaturity, RefSlotCoverage, ShardSummary, SplitBounds,
    TapeIntegrity, TapeSyncWriter, DAY_MS,
};
