//! Canonical Watt client: auth, the control plane, R2 datasets and champions, `Project::sync`,
//! the train job API, and the embed and LLM clients (one client for every project).
//!
//! Uses `ureq` (sync, minimal, zero `hyper`/`reqwest` version conflicts with downstream
//! services on `reqwest 0.11` or `0.12`) while keeping `watt-rl-sdk` strictly zero-dep.
//!
//! **Async Tokio callers:** Because `ureq` is blocking, async project servers should wrap
//! `WattEmbedClient` and `WattLlmClient` calls in `tokio::task::spawn_blocking`.

#![forbid(unsafe_code)]

mod auth;
pub mod cartridge;
mod champion_sync;
mod control_client;
mod dataset;
mod embed;
pub mod init;
mod llm;
pub mod mind_sync;
mod project;
mod r2_store;
pub mod sim;
mod tape_builder;
pub mod train;

pub use auth::WattConfig;
pub use champion_sync::{
    ChampionStore, ChampionSyncOutcome, ChampionWatchHandle, ChampionWatchStats, R2ChampionWatcher,
    DEFAULT_CHAMPION_POLL_INTERVAL_SECS,
};
pub use control_client::{PostOutcome, WattControlClient};
pub use dataset::{DatasetCache, DatasetShard, R2Config};
pub use embed::{EmbedItemResult, EmbedRequest, WattEmbedClient};
pub use llm::{ChatMessage, WattLlmClient};
pub use project::{
    factor, FactorPropensity, Global, GlobalEvents, NoGlobal, OutcomeQuery, Project, Synced,
};
pub use r2_store::{ContentStore, MAX_OBJECT_BYTES};
pub use tape_builder::{BuiltTape, DupeKey};
