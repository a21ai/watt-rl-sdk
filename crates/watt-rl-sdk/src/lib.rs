//! `watt-rl-sdk`: the zero-dependency core of the Watt minimal interface.
//!
//! - [`event`]: `#[derive(watt::Event)]` schema, tokenizer (one fixed slot per event) and the
//!   WT02 tape writer ([`tape`]).
//! - [`mind`]: the one runtime (`Mind`), serving every outcome head through the `MinGRU`
//!   [`MultiHeadPolicy`] and `DeltaNet` inference kernels.
//! - [`capability`]: fail-closed [`OpsCapability`] proposals.
//! - [`embed`]: `int8` Matryoshka text/image embeddings.
//! - [`schema`] (`watt-train-schema`): spec, outcomes, scoring, planner, wire types, lockbox.
//!
//! Training, evaluation, promotion and planning run once, in Watt (`watt-train` + Mission
//! Control). Zero external dependencies and `#![forbid(unsafe_code)]` are permanent invariants.

#![forbid(unsafe_code)]

pub mod capability;
mod champion_registry;
pub mod deltanet;
mod embed;
pub mod event;
mod events;
mod math;
mod meta;
pub mod mind;
mod multihead;
mod policy;
mod runtime;
pub mod tape;
mod ttc;

pub use capability::{
    ActionKnob, CapabilityEvalResult, CapabilityMode, CapabilityRegistry, CtxFamily, OpsCapability,
    OwnedCtx, ProposalOutcome, ProposedAction,
};
pub use champion_registry::{
    champion_artifact_key, champion_artifact_key_with_ext, ChampionManifest, CHAMPION_MANIFEST_KEY,
};
pub use embed::{
    build_embed_request_json, parse_embed_response_quantized, Detection, EmbedInput, QuantizedVec,
    WATT_EMBED_MODEL,
};
pub use meta::PolicyMetadata;
pub use multihead::{DecisionHead, HeadKind, MultiHeadPolicy};
pub use policy::PolicyError;
pub use tape::{
    record_flags, RecordKind, TapeRecordBuilder, TapeRecordRef, Wt02ShardReader, Wt02ShardWriter,
};
/// The shared schema crate (spec, outcomes, scoring, planner, wire types, lockbox).
pub use watt_train_schema as schema;
/// The Watt control-plane wire contract (shared with Mission Control).
pub use watt_train_schema::control as wire;
pub use watt_train_schema::hash::fnv1a_64;
pub use watt_train_schema::lockbox::lockbox_version_id;
/// The meta-optimizer and planner (`/plan`, `Job::sweep`), shared with Mission Control.
pub use watt_train_schema::meta as planner;
