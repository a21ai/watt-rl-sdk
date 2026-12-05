//! `watt-rl-sdk` — Canonical zero-dependency Watt RL C-ABI v1 SDK & PufferLib 4.0 `MinGRU` runtime.
//!
//! Shared across all Watt RL projects (trading, media, client ops,
//! Frog Fighter 2, Watt Fleet Scheduler):
//!
//! - [`Env`], [`MultiActionEnv`], [`EnvSpec`], [`EpisodeStats`], [`WattLog`], and [`VecEnv`]
//!   matching `product/fleet/deploy/sandbox/rl/watt_cabi.h` bit-for-bit.
//! - [`export_watt_cabi!`] and [`export_watt_cabi_multi!`] zero-dep macros exporting
//!   `{prefix}_create`, `{prefix}_free`, `{prefix}_reset`, and `{prefix}_step` with zero per-step
//!   heap allocations and `OnceLock`-friendly shared tape patterns.
//! - [`MinGruPolicy`] & [`MinGruState`]: zero-dependency, zero-allocation pure-Rust inference
//!   matching PufferLib 4.0 `src/models.cu` (`mingru_gate`) bit-for-bit (supports both
//!   `puffer4_mingru` v5 JSON and raw `.bin` checkpoints).
//! - [`Rng`] (`Xoshiro256**`) and [`SplitMix64`]: deterministic, `Copy` PRNGs.
//! - [`TapeSplit`] and [`SplitKind`]: chronological `Train / Walk-Forward Val / Sealed Lockbox`
//!   slicer aligned with `param0` (`0=train, 1=val, 2=lockbox, 3=full`).
//!
//! ## Stability & Surface-Area Guardrails (v0.6 Foundation)
//! - **Zero external dependencies** and `#![forbid(unsafe_code)]` are permanent invariants so
//!   every platform (`macos`, `windows`, `linux`, `linux-x86_64`, `--offline` CUDA sandboxes)
//!   builds cleanly in `< 1s`.
//! - **Two-business rule:** Only add new public primitives to `watt-rl-sdk` when at least two
//!   independent verticals need the same abstraction; keep vertical-specific logic in each repo.
//! - **Canonical binary formats first:** Standardize production weights & tapes on compact
//!   little-endian binary (`WRL6` `.wrl6`, PufferLib `.bin`, `WT02`, `WRS1`, `4+D` `int8`
//!   Matryoshka, `obs/act/rew/done.bin`); JSON loaders are kept only as legacy/debug fallbacks.

#![forbid(unsafe_code)]

pub mod autoloop;
pub mod capability;
pub mod champion_registry;
pub mod decision;
pub mod deltanet;
pub mod elo;
pub mod embed;
pub mod engine;
pub mod env;
pub mod eval;
pub mod event;
pub mod events;
pub mod explore;
pub mod export;
pub mod fleet;
pub mod frontier;
pub mod guard;
pub mod index;
pub mod introspect;
mod json;
pub mod leakage;
pub mod lineage;
pub mod managed;
pub mod math;
pub mod meta;
pub mod meta_rank;
pub mod metrics;
pub mod mind;
pub mod monitor;
pub mod multihead;
pub mod policy;
pub mod quant;
pub mod rescore;
/// Derived training recipe (lives in `watt-train-schema` so Mission Control and `watt-train`
/// run the same function).
pub mod recipe {
    pub use watt_train_schema::recipe::*;
}
pub mod report;
pub mod rlvr;
pub mod rng;
pub mod runtime;
pub mod serve;
pub mod shadow;
pub mod split;
pub mod sweep;
pub mod tape;
pub mod text;
pub mod train;
pub mod transformer;
pub mod ttc;

pub use guard::{
    guard_continuous_outputs, schema_hash_fields, FeatureCodec, GuardReport, OutputBound,
    WarmupReport, STREAM_ALL, STREAM_DECISION, STREAM_SSL_EVENT,
};

pub use autoloop::{
    atomic_write_bytes, AutoLoopScheduler, AutoLoopStats, AutoLoopTriggerHandle, AutoRetrainConfig,
    ChampionMeta, ChampionScores, ChampionStore, LedgerBinding, LineagePromote, PromoteDecision,
    PromoteOutcome, RescoredPromote, RetrainCounts, RetrainTrigger, SandboxJobSpec, TargetStage,
};
pub use capability::{
    outcome_pulses, status_views_to_json, ActionKnob, ArmReadiness, ArmReadinessConfig,
    CapabilityEvalResult, CapabilityMode, CapabilityOutcomeLedger, CapabilityOutcomeTracker,
    CapabilityRegistry, CapabilityScores, CapabilityStatusView, CapabilityTelemetry, CtxFamily,
    KnobSpec, MetricPoint, ObservationFrame, OpsCapability, OwnedCtx, ProposalOutcome,
    ProposedAction, SnapshotHeader,
};
pub use champion_registry::{
    champion_artifact_key, champion_artifact_key_with_ext, ChampionManifest, CHAMPION_MANIFEST_KEY,
};
pub use decision::{
    Decider, HardInvariant, InvariantKind, InvariantSet, InvariantVeto, LiveDecision,
    LiveDecisionRegistry, RegistryAudit,
};
pub use deltanet::{
    Conv1dLayer, DeltaNetLayer, DeltaNetPolicy, DeltaNetState, MoeExpert, MoeFfn, MultimodalProj,
    PleLayer, SwaLayer, DELTANET_MAX_ATTN_WINDOW, DELTANET_MAX_CONV_K, DELTANET_MAX_HEAD_DIM,
    DELTANET_MAX_MOE_EXPERTS,
};
pub use elo::{
    append_rebaseline_to, backfill_rebaseline, elo_history, ledger_row_from_line,
    lockbox_hash_named, lockbox_hash_records, lockbox_hash_shards, lockbox_version_id,
    project_elo_history, project_elo_history_from, read_ledger_rows_from,
    record_rebaseline_if_changed, CapabilityChain, CapabilityElo, EloAnnotation, EloAnnotationKind,
    EloHistory, EloPoint, LedgerKind, LedgerRow, LockboxHasher, RebaselineBackfill,
    RebaselineRecord,
};
pub use embed::{
    build_embed_request_json, cosine_i8, cosine_i8_unit, dequantize_into, max_and_mean_cosine_i8,
    parse_embed_response_quantized, quantize_matryoshka_into, top_k_cosine_i8, Detection,
    EmbedInput, QuantizedVec, QuantizedVecRef, DEFAULT_MATRYOSHKA_DIMS,
    DEFAULT_WATT_EMBED_BASE_URL, WATT_AUDIO_MODEL, WATT_EMBED_MODEL,
};
pub use engine::{
    encode_cold_start_wt02, verify_replay_determinism, EpisodeReset, ReplayAuditReport,
    VerifiedEngine, VerifiedPolicy,
};
pub use env::{
    CartridgeEnv, CartridgeEnvAdapter, CartridgeMultiEnv, CartridgeMultiEnvAdapter, CartridgeStep,
    Env, EnvSpec, EpisodeStats, MultiActionEnv, VecEnv, WattLog,
};
pub use eval::{
    binary_prob, latency_decay_ok, score_capabilities, summarize_episodes,
    summarize_episodes_in_place, tenant_stream_entity_key, CapabilityLockboxScore,
    CorrelatedEvalReport, EvalMetric, EvalSummary, HeadBinding, LabelSource, LiveDecisionBaseline,
    PolicyTapeEvaluator, Wt02LockboxEvaluator,
};
pub use events::{
    derive_entity_vocab, dt_features, entity_bucket, EventEmbeddings, EventInput, EventTokenizer,
    EVENT_DT_FEATURES,
};
pub use explore::{
    off_policy_eval, ExplorationPolicy, OffPolicyConfig, OffPolicyReport, EXPLORE_MAX_ACTIONS,
};
pub use export::{EpisodeExporter, ExportError, ExportOptions, ExportSummary};
pub use fleet::{
    ledger_pruned_marker, project_scorecard_from, CapabilityDecision, CapabilityEval,
    CapabilitySpec, DecisionGates, GenerationCandidate, GenerationDecision, LiveBaselineScore,
    ModelId, ProjectModel, ProjectScorecard, ScorecardRow,
};
pub use frontier::{
    elo_expected, plan_rollouts, EntityStates, OpponentPool, PfspWeighting, PoolMember,
    SurpriseGate, VqCodebook, WorldModelEnsembleEnv, WorldModelEnv, WorldModelHeads,
};
pub use index::{CentroidBank, DelayedRewardJoiner, Int8Index, PendingDecision, TapeKvStore};
pub use introspect::{
    DecisionRing, DecisionTrace, FeatureMeta, HeadMeta, HeadSummary, LineageEntry, LineageLog,
    LiveMindSnapshot, MetricDirection, MetricSpec, ModelCard, DEFAULT_DECISION_RING_CAPACITY,
};
pub use leakage::{
    check_lockbox_scores, scan_tape_leakage, scan_tape_targets, scan_target_leakage,
    validate_codec_timing, FieldTiming, LeakFinding, LeakKind, LeakageConfig, LeakageReport,
    TargetRef,
};
pub use lineage::{
    append_fleet_correction, append_fleet_correction_to, append_fleet_experiment,
    append_fleet_experiment_scoped_to, append_fleet_experiment_to, append_project_elo_to,
    compute_intelligence_elo, fleet_counters_in, fleet_lineage_dir, fleet_lineage_path, incumbent,
    parse_record_line, read_fleet_history_from, read_fleet_incumbent, read_fleet_incumbent_from,
    strictly_beats, CounterScope, ExperimentRecord, ExperimentVerdict, FleetCorrection, LiveStatus,
    ProjectEloRecord,
};
pub use managed::{ManagedEngine, ManagedStepResult, RlTelemetrySnapshot};
pub use math::{
    fast_exp_neg_f32, fast_ln_f32, fast_ln_pos_4, fast_ln_pos_f32, fast_tanh_f32, fclamp,
    normalize_obs_f32, symexp, symlog, TwoHot,
};
pub use meta::{
    detect_arch_label, sdk_version_tuple, stamp_wmd1_footer, stamp_wmd1_for_codec,
    stamp_wmd1_for_codec_with_shape, PolicyMetadata, POLICY_FLAG_LOOPS_MASK, POLICY_FOOTER_BYTES,
    POLICY_FOOTER_MAGIC,
};
pub use metrics::{
    best_f_beta, confusion_at_threshold, doubly_robust_estimate, expected_calibration_error,
    fit_temperature, ips_estimate, roc_auc, snips_estimate, trimmed_mean, BestFBeta,
    CausalBaseline, ConfusionMatrix, LcbGate, LcbGateVerdict, OpeEstimate,
    RollingCausalResidualizer,
};
pub use monitor::{
    DriftReport, ObsFingerprint, ObsFingerprintBuilder, ObsMonitor, RewardJoinMonitor,
    RewardJoinReport, SlotStats, OBS_FINGERPRINT_MAGIC,
};
pub use multihead::{
    clamped_continuous, listwise_probs_into, ConstraintMask, DecisionHead, HeadKind,
    MultiHeadPolicy, POLICY_V6_MAGIC,
};
pub use policy::{
    expected_bin_bytes, expected_bin_f32_count, MinGruPolicy, MinGruState, MultiDiscrete,
    PolicyError,
};
pub use quant::{
    dot_i8_simd16, quantize_vec_i8, Q8Matrix, QuantizedSetLayer, QuantizedSetTransformer,
    QuantizedSetTransformerScratch,
};
pub use recipe::{
    derive_backbone, derive_recipe, est_step_us, heads_for, BackboneSpec, CpuProfile, RecipeSpec,
    PARAMS_PER_RECORD,
};
pub use report::{
    attach_live_mind, dashboard_key, decision_samples, drift_check, drift_pulse, model_card_report,
    runtime_metrics, runtime_report,
};
pub use rescore::{champion_rescore, champion_scores, ChampionRescore, HeadPreds};
pub use rlvr::{
    grpo_clipped_surrogate, grpo_group_advantages, grpo_group_advantages_into, grpo_token_loss,
    kl_penalty_k3, token_traj_flags, GrpoConfig, GrpoLossReport, LlmModelCard, LoraAdapterMeta,
    TokenTrajShardReader, TokenTrajShardWriter, TokenTrajectory, TOKEN_TRAJ_MAGIC,
    TOKEN_TRAJ_SHARD_MAGIC, TOKEN_TRAJ_VERSION,
};
pub use rng::{Rng, SplitMix64, Xoshiro256StarStar, GOLDEN_GAMMA};
pub use runtime::{
    AdaptiveStepReport, ComputeBudget, EnsemblePolicy, EnsembleValueSummary, RuntimePolicy,
    RuntimeState,
};
pub use shadow::{
    decode_state_checkpoint, encode_state_checkpoint, CheckpointMeta, LogError, ShadowLogger,
    STATE_CKPT_MAGIC,
};
pub use split::{SplitKind, TapeSplit};
pub use sweep::{
    prune_pareto_indices, ParamDist, ParamSpec, Protein, ProteinConfig, ProteinSpace, TrialConfig,
    TrialObservation,
};
pub use tape::{
    encode_record_slices, encode_record_slices_full, encode_record_slices_magic,
    encode_record_slices_tagged, encode_record_slices_with_logits, export_train_val_only,
    read_recent_wt02_records, read_recent_wt02_records_filtered, record_flags,
    split_train_val_and_lockbox_shards, yyyymmdd_from_ts_ms, DailyWt02Sink, RecordKind,
    SlidingWindowExtractor, TapeError, TapeKey, TapeRecord, TapeRecordBuilder, TapeRecordRef,
    Wt02ShardReader, Wt02ShardStreamReader, Wt02ShardWriter, TAPE_ENVELOPE_MAGIC,
    TAPE_ENVELOPE_VERSION, TAPE_HEADER_BYTES, WT02_SHARD_HEADER_BYTES, WT02_SHARD_MAGIC,
};
pub use text::{fnv1a_64, hash_bag_into, hash_bag_unsigned_into};
pub use train::{
    train_job_from_retrain_config, ContinuousHeadSpec, GrpoTrainConfig, LoraSftTrainConfig,
    PpoCabiTrainConfig, SchemaError, TrainGpuPreference, TrainJobSpec, TrainMode, Wt02TrainConfig,
    WT02_ALL_STREAMS,
};
pub use transformer::{
    SetTransformer, SetTransformerLayer, SetTransformerScratch, MAX_SET_ENTITIES, MAX_SET_LAYERS,
    SET_TRANSFORMER_MAGIC, SET_TRANSFORMER_VERSION,
};
pub use ttc::{
    best_of_k_lookahead, best_of_k_lookahead_with, softmax_sample_with_propensity,
    softmax_top2_margin, CriticVerdict, LookaheadCandidate, LookaheadResult, LookaheadScore,
    LookaheadScratch, LoopedStepConfig, LoopedStepReport, SelfQaGate, MAX_LOOKAHEAD_CANDIDATES,
};
/// The Watt control-plane wire contract (shared with Mission Control).
/// The shared schema crate (spec, outcomes, scoring, planner, wire types).
pub use watt_train_schema as schema;
pub use watt_train_schema::control as wire;
/// The meta-optimizer and planner (`/plan`, `Job::sweep`), shared with Mission Control.
pub use watt_train_schema::meta as planner;

/// Export the 4 legacy PufferLib Watt RL C-ABI v1 symbols (`{prefix}_create`, `{prefix}_free`,
/// `{prefix}_reset`, `{prefix}_step`) for a discrete-action [`Env`] implementation.
///
/// **Note for native `watt-train ppo-cabi`:** Native `watt-train ppo-cabi` uses the slimmer
/// 2-arg `create(seed, param0)` and 5-arg `step(env, *const i32, *mut f32, *mut f32, *mut u8)`
/// ABI — use [`export_watt_ppo_cabi!`] for `watt-train ppo-cabi` `cdylib`s!
///
/// Zero external dependencies and zero per-step heap allocations. Multiple invocations with
/// distinct prefixes can coexist in the same `cdylib` crate without symbol collisions.
///
/// The `factory_fn` signature is `fn(seed: u64, env_id: i32, num_envs: i32, param0: i32) -> EnvType`.
///
/// Note: Because `extern "C"` FFI entry points dereference raw pointers supplied by
/// `watt_cabi.h`, crates invoking this macro should use `#![deny(unsafe_code)]` (not `forbid`)
/// at the crate root; the macro scopes `#[allow(unsafe_code)]` strictly to the generated C-ABI shims.
///
/// # Example
/// ```ignore
/// use std::sync::{Arc, OnceLock};
/// use watt_rl_sdk::{export_watt_cabi, Env, EnvSpec, EpisodeStats, Rng, TapeSplit};
///
/// static DATASET: OnceLock<MyDataset> = OnceLock::new();
///
/// fn make_env(_seed: u64, _env_id: i32, _num_envs: i32, param0: i32) -> MyEnv {
///     let full = DATASET.get_or_init(MyDataset::load);
///     let range = TapeSplit::DEFAULT.bounds_for_param0(full.len(), param0);
///     MyEnv::new(full, range)
/// }
///
/// export_watt_cabi!(my_env, MyEnv, make_env);
/// ```
#[macro_export]
macro_rules! export_watt_cabi {
    ($prefix:ident, $env_ty:ty, $factory:expr $(,)?) => {
        const _: () = {
            pub struct __WattCabiHandle {
                env: $env_ty,
                rng: $crate::Rng,
                obs_dim: usize,
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_create")]
            pub extern "C" fn __watt_cabi_create(
                seed: u64,
                env_id: i32,
                num_envs: i32,
                param0: i32,
            ) -> *mut __WattCabiHandle {
                let env: $env_ty = ($factory)(seed, env_id, num_envs, param0);
                let obs_dim = <$env_ty as $crate::Env>::spec(&env).obs_dim;
                let rng = $crate::Rng::for_env(seed, env_id);
                ::std::boxed::Box::into_raw(::std::boxed::Box::new(__WattCabiHandle {
                    env,
                    rng,
                    obs_dim,
                }))
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_free")]
            pub unsafe extern "C" fn __watt_cabi_free(handle: *mut __WattCabiHandle) {
                if !handle.is_null() {
                    drop(::std::boxed::Box::from_raw(handle));
                }
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_reset")]
            pub unsafe extern "C" fn __watt_cabi_reset(
                handle: *mut __WattCabiHandle,
                obs_out: *mut f32,
            ) {
                if handle.is_null() || obs_out.is_null() {
                    return;
                }
                let h = &mut *handle;
                let obs = ::std::slice::from_raw_parts_mut(obs_out, h.obs_dim);
                <$env_ty as $crate::Env>::reset(&mut h.env, &mut h.rng, obs);
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_step")]
            pub unsafe extern "C" fn __watt_cabi_step(
                handle: *mut __WattCabiHandle,
                actions: *const f32,
                obs_out: *mut f32,
                rew_out: *mut f32,
                term_out: *mut f32,
                log_out: *mut $crate::WattLog,
            ) {
                if handle.is_null()
                    || actions.is_null()
                    || obs_out.is_null()
                    || rew_out.is_null()
                    || term_out.is_null()
                {
                    return;
                }
                let h = &mut *handle;
                let act = (*actions).round() as i32;
                let obs = ::std::slice::from_raw_parts_mut(obs_out, h.obs_dim);
                let (rew, term, trunc) =
                    <$env_ty as $crate::Env>::step(&mut h.env, act, &mut h.rng, obs);
                *rew_out = rew;
                let done = term || trunc;
                *term_out = if done { 1.0 } else { 0.0 };
                if done {
                    if !log_out.is_null() {
                        let st = <$env_ty as $crate::Env>::episode_stats(&h.env);
                        (*log_out).accumulate(&st);
                    }
                    <$env_ty as $crate::Env>::reset(&mut h.env, &mut h.rng, obs);
                }
            }
        };
    };
}

/// Export a safe [`CartridgeEnv`] implementation as a native `watt-train ppo-cabi` `cdylib`
/// cartridge with zero `unsafe extern "C"` boilerplate (`v0.9.5`).
///
/// - `export_cabi_env!(MyWorld);` exports `watt_env_create`, `watt_env_free`, `watt_env_reset`,
///   and `watt_env_step`.
/// - `export_cabi_env!(my_prefix, MyWorld);` exports `{my_prefix}_create`, `{my_prefix}_free`,
///   `{my_prefix}_reset`, and `{my_prefix}_step`.
/// - `v0.9.6` multi-action: `export_cabi_env!(multi MyWorld);` /
///   `export_cabi_env!(multi my_prefix, MyWorld);` export a [`CartridgeMultiEnv`] (one `i32`
///   per action head) through [`export_watt_ppo_cabi_multi!`], the blessed multi-action path.
/// - `v0.9.6` extra constructors: `export_cabi_env!(my_easy, MyWorld, MyWorld::easy);` (and
///   `export_cabi_env!(multi my_hard, MyWorld, MyWorld::hard);`) export a variant built by any
///   `fn(seed: u64, param0: i32) -> MyWorld`, so one type can ship several cartridges under
///   distinct prefixes. Implement `step_ext` to report truncation separately from termination.
#[macro_export]
macro_rules! export_cabi_env {
    (multi $prefix:ident, $env_ty:ty, $ctor:expr $(,)?) => {
        $crate::export_watt_ppo_cabi_multi!(
            $prefix,
            $crate::CartridgeMultiEnvAdapter<$env_ty>,
            |seed: u64, param0: i32| {
                let ctor: fn(u64, i32) -> $env_ty = $ctor;
                $crate::CartridgeMultiEnvAdapter(ctor(seed, param0))
            }
        );
    };
    ($prefix:ident, $env_ty:ty, $ctor:expr $(,)?) => {
        $crate::export_watt_ppo_cabi!(
            $prefix,
            $crate::CartridgeEnvAdapter<$env_ty>,
            |seed: u64, param0: i32| {
                let ctor: fn(u64, i32) -> $env_ty = $ctor;
                $crate::CartridgeEnvAdapter(ctor(seed, param0))
            }
        );
    };
    (multi $prefix:ident, $env_ty:ty $(,)?) => {
        $crate::export_watt_ppo_cabi_multi!(
            $prefix,
            $crate::CartridgeMultiEnvAdapter<$env_ty>,
            |seed: u64, param0: i32| {
                $crate::CartridgeMultiEnvAdapter(
                    <$env_ty as $crate::CartridgeMultiEnv>::create(seed, param0),
                )
            }
        );
    };
    (multi $env_ty:ty $(,)?) => {
        $crate::export_cabi_env!(multi watt_env, $env_ty);
    };
    ($env_ty:ty $(,)?) => {
        $crate::export_cabi_env!(watt_env, $env_ty);
    };
    ($prefix:ident, $env_ty:ty $(,)?) => {
        $crate::export_watt_ppo_cabi!(
            $prefix,
            $crate::CartridgeEnvAdapter<$env_ty>,
            |seed: u64, param0: i32| {
                $crate::CartridgeEnvAdapter(<$env_ty as $crate::CartridgeEnv>::create(seed, param0))
            }
        );
    };
}

/// Export the 4 native `watt-train ppo-cabi` symbols (`{prefix}_create`, `{prefix}_free`,
/// `{prefix}_reset`, `{prefix}_step`) for a discrete-action [`Env`] implementation.
///
/// Matches `watt-train`'s `crates/train/src/ppo_cabi.rs` ABI bit-for-bit:
/// ```ignore
/// extern "C" fn {prefix}_create(seed: u64, param0: i32) -> *mut c_void;
/// extern "C" fn {prefix}_free(env: *mut c_void);
/// extern "C" fn {prefix}_reset(env: *mut c_void, obs_out: *mut f32);
/// extern "C" fn {prefix}_step(env: *mut c_void, actions: *const i32, obs_out: *mut f32, reward_out: *mut f32, done_out: *mut u8);
/// ```
///
/// Zero external dependencies and zero per-step heap allocations. Multiple invocations with
/// distinct prefixes can coexist in the same `cdylib` crate without symbol collisions.
///
/// The `factory_fn` signature is `fn(seed: u64, param0: i32) -> EnvType`.
///
/// Note: Because `extern "C"` FFI entry points dereference raw pointers supplied by
/// `watt-train`, crates invoking this macro should use `#![deny(unsafe_code)]` (not `forbid`)
/// at the crate root; the macro scopes `#[allow(unsafe_code)]` strictly to the generated C-ABI shims.
#[macro_export]
macro_rules! export_watt_ppo_cabi {
    ($prefix:ident, $env_ty:ty, $factory:expr $(,)?) => {
        const _: () = {
            pub struct __WattPpoCabiHandle {
                env: $env_ty,
                rng: $crate::Rng,
                obs_dim: usize,
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_create")]
            pub extern "C" fn __watt_ppo_cabi_create(
                seed: u64,
                param0: i32,
            ) -> *mut ::core::ffi::c_void {
                let env: $env_ty = ($factory)(seed, param0);
                let obs_dim = <$env_ty as $crate::Env>::spec(&env).obs_dim;
                let rng = $crate::Rng::from_seed(seed);
                ::std::boxed::Box::into_raw(::std::boxed::Box::new(__WattPpoCabiHandle {
                    env,
                    rng,
                    obs_dim,
                })) as *mut ::core::ffi::c_void
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_free")]
            pub unsafe extern "C" fn __watt_ppo_cabi_free(handle: *mut ::core::ffi::c_void) {
                if !handle.is_null() {
                    drop(::std::boxed::Box::from_raw(
                        handle as *mut __WattPpoCabiHandle,
                    ));
                }
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_reset")]
            pub unsafe extern "C" fn __watt_ppo_cabi_reset(
                handle: *mut ::core::ffi::c_void,
                obs_out: *mut f32,
            ) {
                if handle.is_null() || obs_out.is_null() {
                    return;
                }
                let h = &mut *(handle as *mut __WattPpoCabiHandle);
                let obs = ::std::slice::from_raw_parts_mut(obs_out, h.obs_dim);
                <$env_ty as $crate::Env>::reset(&mut h.env, &mut h.rng, obs);
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_step")]
            pub unsafe extern "C" fn __watt_ppo_cabi_step(
                handle: *mut ::core::ffi::c_void,
                actions: *const i32,
                obs_out: *mut f32,
                reward_out: *mut f32,
                done_out: *mut u8,
            ) {
                if handle.is_null()
                    || actions.is_null()
                    || obs_out.is_null()
                    || reward_out.is_null()
                    || done_out.is_null()
                {
                    return;
                }
                let h = &mut *(handle as *mut __WattPpoCabiHandle);
                let act = *actions;
                let obs = ::std::slice::from_raw_parts_mut(obs_out, h.obs_dim);
                let (rew, term, trunc) =
                    <$env_ty as $crate::Env>::step(&mut h.env, act, &mut h.rng, obs);
                *reward_out = rew;
                let done = term || trunc;
                *done_out = u8::from(done);
                if done {
                    <$env_ty as $crate::Env>::reset(&mut h.env, &mut h.rng, obs);
                }
            }
        };
    };
}

/// Export the 4 native `watt-train ppo-cabi` symbols (`{prefix}_create`, `{prefix}_free`,
/// `{prefix}_reset`, `{prefix}_step`) for a MultiDiscrete [`MultiActionEnv`] implementation
/// (e.g. `watt-train ppo-cabi --act-sizes 2,2,2,2`).
///
/// Matches `watt-train`'s `crates/train/src/ppo_cabi.rs` ABI bit-for-bit, borrowing `actions`
/// zero-copy as `&[i32]` of length `MultiActionEnv::num_action_heads(&env)` with **zero per-step
/// heap allocations** and no head-count cap:
/// ```ignore
/// extern "C" fn {prefix}_create(seed: u64, param0: i32) -> *mut c_void;
/// extern "C" fn {prefix}_free(env: *mut c_void);
/// extern "C" fn {prefix}_reset(env: *mut c_void, obs_out: *mut f32);
/// extern "C" fn {prefix}_step(env: *mut c_void, actions: *const i32, obs_out: *mut f32, reward_out: *mut f32, done_out: *mut u8);
/// ```
///
/// The `factory_fn` signature is `fn(seed: u64, param0: i32) -> EnvType`.
/// Multiple invocations with distinct prefixes can coexist in the same `cdylib` crate without
/// symbol collisions.
#[macro_export]
macro_rules! export_watt_ppo_cabi_multi {
    ($prefix:ident, $env_ty:ty, $factory:expr $(,)?) => {
        const _: () = {
            pub struct __WattPpoCabiMultiHandle {
                env: $env_ty,
                rng: $crate::Rng,
                obs_dim: usize,
                num_heads: usize,
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_create")]
            pub extern "C" fn __watt_ppo_cabi_multi_create(
                seed: u64,
                param0: i32,
            ) -> *mut ::core::ffi::c_void {
                let env: $env_ty = ($factory)(seed, param0);
                let obs_dim = <$env_ty as $crate::MultiActionEnv>::obs_dim(&env);
                let num_heads = <$env_ty as $crate::MultiActionEnv>::num_action_heads(&env);
                assert!(
                    num_heads >= 1,
                    "export_watt_ppo_cabi_multi! requires num_action_heads >= 1, got {}",
                    num_heads
                );
                let rng = $crate::Rng::from_seed(seed);
                ::std::boxed::Box::into_raw(::std::boxed::Box::new(__WattPpoCabiMultiHandle {
                    env,
                    rng,
                    obs_dim,
                    num_heads,
                })) as *mut ::core::ffi::c_void
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_free")]
            pub unsafe extern "C" fn __watt_ppo_cabi_multi_free(handle: *mut ::core::ffi::c_void) {
                if !handle.is_null() {
                    drop(::std::boxed::Box::from_raw(
                        handle as *mut __WattPpoCabiMultiHandle,
                    ));
                }
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_reset")]
            pub unsafe extern "C" fn __watt_ppo_cabi_multi_reset(
                handle: *mut ::core::ffi::c_void,
                obs_out: *mut f32,
            ) {
                if handle.is_null() || obs_out.is_null() {
                    return;
                }
                let h = &mut *(handle as *mut __WattPpoCabiMultiHandle);
                let obs = ::std::slice::from_raw_parts_mut(obs_out, h.obs_dim);
                <$env_ty as $crate::MultiActionEnv>::reset(&mut h.env, &mut h.rng, obs);
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_step")]
            pub unsafe extern "C" fn __watt_ppo_cabi_multi_step(
                handle: *mut ::core::ffi::c_void,
                actions: *const i32,
                obs_out: *mut f32,
                reward_out: *mut f32,
                done_out: *mut u8,
            ) {
                if handle.is_null()
                    || actions.is_null()
                    || obs_out.is_null()
                    || reward_out.is_null()
                    || done_out.is_null()
                {
                    return;
                }
                let h = &mut *(handle as *mut __WattPpoCabiMultiHandle);
                let acts = ::std::slice::from_raw_parts(actions, h.num_heads);
                let obs = ::std::slice::from_raw_parts_mut(obs_out, h.obs_dim);
                let (rew, term, trunc) =
                    <$env_ty as $crate::MultiActionEnv>::step(&mut h.env, acts, &mut h.rng, obs);
                *reward_out = rew;
                let done = term || trunc;
                *done_out = u8::from(done);
                if done {
                    <$env_ty as $crate::MultiActionEnv>::reset(&mut h.env, &mut h.rng, obs);
                }
            }
        };
    };
}

/// Export the 4 Watt RL C-ABI v1 symbols (`{prefix}_create`, `{prefix}_free`, `{prefix}_reset`,
/// `{prefix}_step`) for a MultiDiscrete [`MultiActionEnv`] implementation (up to 16 action heads,
/// stack-buffered with zero per-step heap allocations).
#[macro_export]
macro_rules! export_watt_cabi_multi {
    ($prefix:ident, $env_ty:ty, $factory:expr $(,)?) => {
        const _: () = {
            pub struct __WattCabiMultiHandle {
                env: $env_ty,
                rng: $crate::Rng,
                obs_dim: usize,
                num_heads: usize,
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_create")]
            pub extern "C" fn __watt_cabi_multi_create(
                seed: u64,
                env_id: i32,
                num_envs: i32,
                param0: i32,
            ) -> *mut __WattCabiMultiHandle {
                let env: $env_ty = ($factory)(seed, env_id, num_envs, param0);
                let obs_dim = <$env_ty as $crate::MultiActionEnv>::obs_dim(&env);
                let num_heads = <$env_ty as $crate::MultiActionEnv>::num_action_heads(&env);
                assert!(
                    (1..=16).contains(&num_heads),
                    "export_watt_cabi_multi! supports 1..=16 action heads, got {}",
                    num_heads
                );
                let rng = $crate::Rng::for_env(seed, env_id);
                ::std::boxed::Box::into_raw(::std::boxed::Box::new(__WattCabiMultiHandle {
                    env,
                    rng,
                    obs_dim,
                    num_heads,
                }))
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_free")]
            pub unsafe extern "C" fn __watt_cabi_multi_free(handle: *mut __WattCabiMultiHandle) {
                if !handle.is_null() {
                    drop(::std::boxed::Box::from_raw(handle));
                }
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_reset")]
            pub unsafe extern "C" fn __watt_cabi_multi_reset(
                handle: *mut __WattCabiMultiHandle,
                obs_out: *mut f32,
            ) {
                if handle.is_null() || obs_out.is_null() {
                    return;
                }
                let h = &mut *handle;
                let obs = ::std::slice::from_raw_parts_mut(obs_out, h.obs_dim);
                <$env_ty as $crate::MultiActionEnv>::reset(&mut h.env, &mut h.rng, obs);
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_step")]
            pub unsafe extern "C" fn __watt_cabi_multi_step(
                handle: *mut __WattCabiMultiHandle,
                actions: *const f32,
                obs_out: *mut f32,
                rew_out: *mut f32,
                term_out: *mut f32,
                log_out: *mut $crate::WattLog,
            ) {
                if handle.is_null()
                    || actions.is_null()
                    || obs_out.is_null()
                    || rew_out.is_null()
                    || term_out.is_null()
                {
                    return;
                }
                let h = &mut *handle;
                let act_f = ::std::slice::from_raw_parts(actions, h.num_heads);
                let mut act_buf = [0i32; 16];
                for i in 0..h.num_heads {
                    act_buf[i] = act_f[i].round() as i32;
                }
                let obs = ::std::slice::from_raw_parts_mut(obs_out, h.obs_dim);
                let (rew, term, trunc) = <$env_ty as $crate::MultiActionEnv>::step(
                    &mut h.env,
                    &act_buf[..h.num_heads],
                    &mut h.rng,
                    obs,
                );
                *rew_out = rew;
                let done = term || trunc;
                *term_out = if done { 1.0 } else { 0.0 };
                if done {
                    if !log_out.is_null() {
                        let st = <$env_ty as $crate::MultiActionEnv>::episode_stats(&h.env);
                        (*log_out).accumulate(&st);
                    }
                    <$env_ty as $crate::MultiActionEnv>::reset(&mut h.env, &mut h.rng, obs);
                }
            }
        };
    };
}
