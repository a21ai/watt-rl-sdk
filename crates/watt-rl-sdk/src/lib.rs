//! `watt-rl-sdk`: the zero-dependency core of the Watt minimal interface.
//!
//! - [`event`]: `#[derive(watt::Event)]` schema, tokenizer (one fixed slot per event) and the
//!   WT02 tape writer ([`tape`]).
//! - [`mind`]: the one runtime (`Mind`), serving every outcome head through the `MinGRU`
//!   [`MultiHeadPolicy`] and `DeltaNet` inference kernels.
//! - [`env`](mod@env) + [`export_cabi_env!`]: simulators as native `watt-train ppo-cabi` cartridges
//!   (the envs behind `ProjectSpec.simulator`).
//! - [`meta_rank`]: the Watt ledger as run records and the Meta champion's shadow ranking of
//!   planner candidates (Mission Control's `/plan`).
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
pub mod env;
pub mod event;
mod events;
mod head_ext;
mod hier;
mod math;
mod meta;
pub mod meta_rank;
pub mod mind;
mod multihead;
mod policy;
pub mod rank;
pub mod rescore;
pub mod rng;
mod runtime;
pub mod tape;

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
pub use env::{
    CartridgeEnv, CartridgeEnvAdapter, CartridgeMultiEnv, CartridgeMultiEnvAdapter, CartridgeStep,
    Env, EnvSpec, EpisodeStats, MultiActionEnv, VecEnv, WattLog,
};
pub use events::EventInput;
pub use math::{binary_prob, symexp};
pub use meta::{
    append_input_trailer, checkpoint_input_schema, split_input_trailer, PolicyMetadata,
};
pub use multihead::{DecisionHead, HeadKind, MultiHeadPolicy};
pub use policy::PolicyError;
pub use rank::{epsilon_greedy, rank_propose};
pub use rescore::{
    act_reward_range, act_sums_by_head, block_labels, champion_rescore, champion_scores,
    exclude_champion_training, live_act_sums, origin_labels, ChampionRescore, HeadPreds,
};
pub use rng::{Rng, SplitMix64, GOLDEN_GAMMA};
pub use runtime::{RuntimePolicy, RuntimeState};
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
