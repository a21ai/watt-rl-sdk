//! Native training job specification (`POST /v1/train/jobs`).
//!
//! The typed schema lives in the shared `watt-train-schema` crate, which Mission Control and
//! `watt-train` use too: one field table per mode drives JSON, strict parsing, CLI args and
//! validation. This module re-exports it.

pub use watt_train_schema::{
    derive_datasets_dir, safe_train_arg, ContinuousHeadSpec, FieldSpec, GrpoTrainConfig,
    LoraSftTrainConfig, PpoCabiTrainConfig, SchemaError, TrainGpuPreference, TrainJobSpec,
    TrainMode, Wt02TrainConfig, WT02_ALL_STREAMS,
};
