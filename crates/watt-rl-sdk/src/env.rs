//! Core Watt RL environment traits and C-ABI [`WattLog`].

use crate::rng::Rng;

/// Watt RL C-ABI v1 episode log accumulator.
///
/// Layout matches `struct Log` in `product/fleet/deploy/sandbox/rl/watt_cabi.h`
/// bit-for-bit (`8 × f32 = 32 bytes`, `#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WattLog {
    pub score: f32,
    pub episode_return: f32,
    pub episode_length: f32,
    pub metric0: f32,
    pub metric1: f32,
    pub metric2: f32,
    pub metric3: f32,
    pub n: f32,
}

/// Static shape metadata for a discrete-action [`Env`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvSpec {
    pub obs_dim: usize,
    pub num_actions: usize,
}

/// Fast single-action (Discrete) RL simulation environment.
///
/// Implementations must perform **zero heap allocations** in [`Env::reset`] and [`Env::step`].
pub trait Env: Send {
    fn spec(&self) -> EnvSpec;

    /// Reset environment state and write initial observation into `obs` (`len == spec().obs_dim`).
    fn reset(&mut self, rng: &mut Rng, obs: &mut [f32]);

    /// Advance one step given discrete `action`, writing next observation into `obs`.
    /// Returns `(reward, terminated, truncated)`.
    fn step(&mut self, action: i32, rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool);
}

/// Fast multi-head (MultiDiscrete) RL simulation environment (e.g. `[6, 5, 3, 4]` heads).
///
/// Implementations must perform **zero heap allocations** in [`MultiActionEnv::reset`] and
/// [`MultiActionEnv::step`].
pub trait MultiActionEnv: Send {
    fn obs_dim(&self) -> usize;

    /// Number of discrete action heads (must be `1..=16` for stack-buffered C-ABI export).
    fn num_action_heads(&self) -> usize;

    /// Reset environment state and write initial observation into `obs` (`len == obs_dim()`).
    fn reset(&mut self, rng: &mut Rng, obs: &mut [f32]);

    /// Advance one step given `actions` (`len == num_action_heads()`), writing next obs into `obs`.
    /// Returns `(reward, terminated, truncated)`.
    fn step(&mut self, actions: &[i32], rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool);
}

/// Safe, zero-boilerplate Self-Play / World-Model Cartridge trait (`v0.9.5`).
///
/// Implement `CartridgeEnv` in 100% safe Rust and export all 4 `watt-train ppo-cabi` C-ABI
/// symbols with a single `export_cabi_env!(MyWorld);` (or `export_cabi_env!(my_prefix, MyWorld);`)
/// macro call — zero `unsafe extern "C"` boilerplate required!
pub trait CartridgeEnv: Sized + Send + 'static {
    /// Construct a new cartridge environment instance for `(seed, param0)`.
    ///
    /// Optional when every export uses the constructor form
    /// `export_cabi_env!(prefix, MyWorld, my_ctor)` (`v0.10.0`); the plain form calls this and
    /// panics with a clear message if it was not implemented.
    fn create(_seed: u64, _param0: i32) -> Self {
        panic!(
            "CartridgeEnv::create is not implemented for {}: implement it or export with a \
             constructor (`export_cabi_env!(prefix, Type, ctor)`)",
            std::any::type_name::<Self>()
        )
    }

    /// Observation vector width (`obs_out.len()`).
    fn obs_dim(&self) -> usize;

    /// Number of discrete actions.
    fn num_actions(&self) -> usize;

    /// Reset episode state and write initial observation into `obs_out[..obs_dim()]` (`0` allocs).
    fn reset(&mut self, rng: &mut Rng, obs_out: &mut [f32]);

    /// Advance one step with `action`, write next observation into `obs_out`, and return
    /// `(reward, done)` (`0` allocs). Defaults to [`Self::step_ext`] with
    /// `done = terminated || truncated` (`v0.10.0`). **Implement at least one of `step` and
    /// `step_ext`**; each defaults to the other.
    fn step(&mut self, action: i32, rng: &mut Rng, obs_out: &mut [f32]) -> (f32, bool) {
        let s = self.step_ext(action, rng, obs_out);
        (s.reward, s.terminated || s.truncated)
    }

    /// Like [`Self::step`] but distinguishes termination from truncation (time limit, data
    /// end, `v0.9.6`). Defaults to `step` with `truncated = false`. Both end the episode in the
    /// `ppo-cabi` ABI (`done_out = 1`, auto-reset); in-process [`Env`] users see them apart.
    fn step_ext(&mut self, action: i32, rng: &mut Rng, obs_out: &mut [f32]) -> CartridgeStep {
        let (reward, terminated) = self.step(action, rng, obs_out);
        CartridgeStep {
            reward,
            terminated,
            truncated: false,
        }
    }
}

/// Step result for [`CartridgeEnv::step_ext`] / [`CartridgeMultiEnv::step_ext`] (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CartridgeStep {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
}

/// Zero-cost adapter bridging any [`CartridgeEnv`] into the canonical [`Env`] trait.
pub struct CartridgeEnvAdapter<T: CartridgeEnv>(pub T);

impl<T: CartridgeEnv> Env for CartridgeEnvAdapter<T> {
    #[inline]
    fn spec(&self) -> EnvSpec {
        EnvSpec {
            obs_dim: self.0.obs_dim(),
            num_actions: self.0.num_actions(),
        }
    }

    #[inline]
    fn reset(&mut self, rng: &mut Rng, obs_out: &mut [f32]) {
        self.0.reset(rng, obs_out);
    }

    #[inline]
    fn step(&mut self, action: i32, rng: &mut Rng, obs_out: &mut [f32]) -> (f32, bool, bool) {
        let st = self.0.step_ext(action, rng, obs_out);
        (st.reward, st.terminated, st.truncated)
    }
}

/// Safe multi-action (MultiDiscrete) cartridge trait (`v0.9.6`).
///
/// The multi-action counterpart of [`CartridgeEnv`]: implement it in 100% safe Rust and export
/// the 4 `watt-train ppo-cabi` symbols with `export_cabi_env!(multi MyWorld);` (or
/// `export_cabi_env!(multi my_prefix, MyWorld);`). `watt-train` passes one `i32` per action head
/// (`--act-sizes 6,5,3`), borrowed zero-copy as `&[i32]`.
pub trait CartridgeMultiEnv: Sized + Send + 'static {
    /// Construct a new cartridge environment instance for `(seed, param0)`. Optional with the
    /// constructor export form (see [`CartridgeEnv::create`]).
    fn create(_seed: u64, _param0: i32) -> Self {
        panic!(
            "CartridgeMultiEnv::create is not implemented for {}: implement it or export with \
             a constructor (`export_cabi_env!(multi prefix, Type, ctor)`)",
            std::any::type_name::<Self>()
        )
    }

    /// Observation vector width (`obs_out.len()`).
    fn obs_dim(&self) -> usize;

    /// Number of discrete action heads (`>= 1`).
    fn num_action_heads(&self) -> usize;

    /// Reset episode state and write initial observation into `obs_out[..obs_dim()]` (`0` allocs).
    fn reset(&mut self, rng: &mut Rng, obs_out: &mut [f32]);

    /// Advance one step with one action per head, write the next observation into `obs_out`,
    /// and return `(reward, done)` (`0` allocs). Defaults to [`Self::step_ext`]; implement at
    /// least one of the two (`v0.10.0`).
    fn step(&mut self, actions: &[i32], rng: &mut Rng, obs_out: &mut [f32]) -> (f32, bool) {
        let s = self.step_ext(actions, rng, obs_out);
        (s.reward, s.terminated || s.truncated)
    }

    /// Like [`Self::step`] but distinguishes termination from truncation (`v0.9.6`).
    fn step_ext(&mut self, actions: &[i32], rng: &mut Rng, obs_out: &mut [f32]) -> CartridgeStep {
        let (reward, terminated) = self.step(actions, rng, obs_out);
        CartridgeStep {
            reward,
            terminated,
            truncated: false,
        }
    }
}

/// Zero-cost adapter bridging any [`CartridgeMultiEnv`] into [`MultiActionEnv`] (`v0.9.6`).
pub struct CartridgeMultiEnvAdapter<T: CartridgeMultiEnv>(pub T);

impl<T: CartridgeMultiEnv> MultiActionEnv for CartridgeMultiEnvAdapter<T> {
    #[inline]
    fn obs_dim(&self) -> usize {
        self.0.obs_dim()
    }

    #[inline]
    fn num_action_heads(&self) -> usize {
        self.0.num_action_heads()
    }

    #[inline]
    fn reset(&mut self, rng: &mut Rng, obs: &mut [f32]) {
        self.0.reset(rng, obs);
    }

    #[inline]
    fn step(&mut self, actions: &[i32], rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool) {
        let st = self.0.step_ext(actions, rng, obs);
        (st.reward, st.terminated, st.truncated)
    }
}
