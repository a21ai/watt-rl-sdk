//! `watt-rl-sdk`: zero-dependency, `#![forbid(unsafe_code)]` core of the Watt minimal interface.

#![forbid(unsafe_code)]

mod champion_registry;
pub mod cross_entity;
pub mod deltanet;
pub mod env;
pub mod event;
mod events;
mod head_ext;
mod math;
pub mod meta_rank;
pub mod mhc;
pub mod mind;
mod multihead;
pub mod periodic_time;
mod policy;
pub mod rank;
pub mod rescore;
pub mod rng;
mod runtime;
pub mod tape;
pub mod titans;

pub use champion_registry::{ChampionManifest, CHAMPION_MANIFEST_KEY};
pub use env::{
    CartridgeEnv, CartridgeEnvAdapter, CartridgeMultiEnv, CartridgeMultiEnvAdapter, CartridgeStep,
    Env, EnvSpec, MultiActionEnv,
};
pub use events::{dt_features, entity_bucket, EventEmbeddings, EventInput, EVENT_DT_FEATURES};
pub use math::{binary_prob, symexp};
pub use mind::{
    pack_ensemble, unpack_ensemble, Act, Decision, Head, Mind, MindStats, ENSEMBLE_MAGIC,
    MAX_ENSEMBLE, MAX_MEMBER_THREADS,
};
pub use multihead::{DecisionHead, HeadKind, MultiHeadPolicy};
pub use periodic_time::PeriodicTimeSpec;
pub use policy::PolicyError;
pub use rank::{epsilon_greedy, rank_propose};
pub use rescore::{
    act_reward_range, act_sums_by_head, block_labels, champion_rescore, champion_rescore_with_refs,
    champion_scores, exclude_champion_training, live_act_sums, origin_labels, ChampionRescore,
    HeadPreds,
};
pub use rng::{Rng, SplitMix64, GOLDEN_GAMMA};
pub use runtime::{AdaptiveLoops, RuntimePolicy, RuntimeState};
pub use tape::{
    record_flags, RecordKind, TapeRecordBuilder, TapeRecordRef, Wt02ShardReader, Wt02ShardWriter,
};
pub use watt_train_schema as schema;
pub use watt_train_schema::control as wire;
pub use watt_train_schema::hash::fnv1a_64;
pub use watt_train_schema::input::{
    pool_ref_latent, GLOBAL_ENTITY_ID, MAX_REF_SLOTS, REF_CTX_DIM, REF_LATENT_DIM,
};
pub use watt_train_schema::lockbox::lockbox_version_id;
pub use watt_train_schema::meta as planner;

/// Export a safe [`CartridgeEnv`] or [`CartridgeMultiEnv`] as a `watt-train ppo-cabi` `cdylib`.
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
        $crate::export_cabi_env!(multi $prefix, $env_ty, <$env_ty as $crate::CartridgeMultiEnv>::create);
    };
    (multi $env_ty:ty $(,)?) => {
        $crate::export_cabi_env!(multi watt_env, $env_ty);
    };
    ($env_ty:ty $(,)?) => {
        $crate::export_cabi_env!(watt_env, $env_ty);
    };
    ($prefix:ident, $env_ty:ty $(,)?) => {
        $crate::export_cabi_env!($prefix, $env_ty, <$env_ty as $crate::CartridgeEnv>::create);
    };
}

/// Export `{prefix}_{create,free,reset,step}` C-ABI shims for a discrete [`Env`].
#[macro_export]
macro_rules! export_watt_ppo_cabi {
    ($prefix:ident, $env_ty:ty, $factory:expr $(,)?) => {
        $crate::export_watt_ppo_cabi!(
            @emit $prefix, $env_ty, $factory, $crate::Env,
            |e: &$env_ty| <$env_ty as $crate::Env>::spec(e).obs_dim,
            |_e: &$env_ty| 1usize,
            |actions: *const i32, _n: usize| *actions
        );
    };
    (
        @emit $prefix:ident, $env_ty:ty, $factory:expr, $trait_path:path,
        $obs_dim_fn:expr, $heads_fn:expr, $read_act:expr
    ) => {
        const _: () = {
            pub struct __WattPpoCabiHandle {
                env: $env_ty,
                rng: $crate::Rng,
                obs_dim: usize,
                num_heads: usize,
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_create")]
            pub extern "C" fn __watt_ppo_cabi_create(
                seed: u64,
                param0: i32,
            ) -> *mut ::core::ffi::c_void {
                let env: $env_ty = ($factory)(seed, param0);
                let obs_dim = ($obs_dim_fn)(&env);
                let num_heads = ($heads_fn)(&env);
                assert!(
                    num_heads >= 1,
                    "export_watt_ppo_cabi_multi! requires num_action_heads >= 1, got {num_heads}"
                );
                ::std::boxed::Box::into_raw(::std::boxed::Box::new(__WattPpoCabiHandle {
                    env,
                    rng: $crate::Rng::from_seed(seed),
                    obs_dim,
                    num_heads,
                })) as *mut ::core::ffi::c_void
            }

            #[allow(unsafe_code)]
            #[export_name = concat!(stringify!($prefix), "_free")]
            pub unsafe extern "C" fn __watt_ppo_cabi_free(handle: *mut ::core::ffi::c_void) {
                if !handle.is_null() {
                    drop(::std::boxed::Box::from_raw(handle as *mut __WattPpoCabiHandle));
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
                <$env_ty as $trait_path>::reset(&mut h.env, &mut h.rng, obs);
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
                let act = ($read_act)(actions, h.num_heads);
                let obs = ::std::slice::from_raw_parts_mut(obs_out, h.obs_dim);
                let (rew, term, trunc) =
                    <$env_ty as $trait_path>::step(&mut h.env, act, &mut h.rng, obs);
                *reward_out = rew;
                let done = term || trunc;
                *done_out = u8::from(done);
                if done {
                    <$env_ty as $trait_path>::reset(&mut h.env, &mut h.rng, obs);
                }
            }
        };
    };
}

/// Export `{prefix}_{create,free,reset,step}` C-ABI shims for a [`MultiActionEnv`].
#[macro_export]
macro_rules! export_watt_ppo_cabi_multi {
    ($prefix:ident, $env_ty:ty, $factory:expr $(,)?) => {
        $crate::export_watt_ppo_cabi!(
            @emit $prefix, $env_ty, $factory, $crate::MultiActionEnv,
            <$env_ty as $crate::MultiActionEnv>::obs_dim,
            <$env_ty as $crate::MultiActionEnv>::num_action_heads,
            |actions: *const i32, n: usize| ::std::slice::from_raw_parts(actions, n)
        );
    };
}
