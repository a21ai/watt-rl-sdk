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
pub mod dataset;
pub mod embed;
pub mod hot;
pub mod llm;
pub mod sandbox;

pub use auth::WattConfig;
pub use autoloop_runner::{
    AutoLoopCli, AutoLoopCommand, AutoLoopRunConfig, AutoLoopRunOutcome, AutoLoopRunner,
    ExportedDataset, ExportedShard,
};
pub use dataset::{
    DatasetCache, DatasetManifest, DatasetShard, DatasetTransport, IncrementalDataset,
    IncrementalSyncReport, PartitionRef, PublishedEntry, R2Config, R2PublishReport, R2Publisher,
};
pub use embed::{EmbedItemResult, EmbedRequest, WattEmbedClient};
pub use hot::HotPolicy;
pub use llm::{ChatMessage, WattLlmClient};
pub use sandbox::{SandboxJobResponse, WattSandboxClient};
