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
pub mod mind_sync;
mod project;
mod r2_store;
pub mod sim;
mod tape_builder;

pub use auth::WattConfig;
pub use champion_sync::{
    ChampionStore, ChampionSyncOutcome, ChampionWatchHandle, ChampionWatchStats, R2ChampionWatcher,
    DEFAULT_CHAMPION_POLL_INTERVAL_SECS,
};
pub use control_client::{PostOutcome, ProjectSummary, WattControlClient};
pub use dataset::{DatasetCache, DatasetShard, R2Config};
pub use project::{
    factor, FactorPropensity, Global, GlobalEvents, NoGlobal, OutcomeQuery, Project, Synced,
};
pub use r2_store::{ContentStore, MAX_OBJECT_BYTES};
pub use tape_builder::{BuiltTape, DupeKey};
