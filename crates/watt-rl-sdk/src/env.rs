//! Core Watt RL environment traits and C-ABI [`WattLog`].

use crate::rng::Rng;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EnvSpec {
    pub obs_dim: usize,
    pub num_actions: usize,
}

pub trait Env: Send {
    fn spec(&self) -> EnvSpec;
    fn reset(&mut self, rng: &mut Rng, obs: &mut [f32]);
    fn step(&mut self, action: i32, rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool);
}

pub trait MultiActionEnv: Send {
    fn obs_dim(&self) -> usize;
    fn num_action_heads(&self) -> usize;
    fn reset(&mut self, rng: &mut Rng, obs: &mut [f32]);
    fn step(&mut self, actions: &[i32], rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool);
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CartridgeStep {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
}

pub trait CartridgeEnv: Sized + Send + 'static {
    fn create(_seed: u64, _param0: i32) -> Self {
        panic!(
            "CartridgeEnv::create is not implemented for {}: implement it or export with a \
             constructor (`export_cabi_env!(prefix, Type, ctor)`)",
            std::any::type_name::<Self>()
        )
    }
    fn obs_dim(&self) -> usize;
    fn num_actions(&self) -> usize;
    fn reset(&mut self, rng: &mut Rng, obs_out: &mut [f32]);
    fn step(&mut self, action: i32, rng: &mut Rng, obs_out: &mut [f32]) -> (f32, bool) {
        let s = self.step_ext(action, rng, obs_out);
        (s.reward, s.terminated || s.truncated)
    }
    fn step_ext(&mut self, action: i32, rng: &mut Rng, obs_out: &mut [f32]) -> CartridgeStep {
        let (reward, terminated) = self.step(action, rng, obs_out);
        CartridgeStep {
            reward,
            terminated,
            truncated: false,
        }
    }
}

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

pub trait CartridgeMultiEnv: Sized + Send + 'static {
    fn create(_seed: u64, _param0: i32) -> Self {
        panic!(
            "CartridgeMultiEnv::create is not implemented for {}: implement it or export with \
             a constructor (`export_cabi_env!(multi prefix, Type, ctor)`)",
            std::any::type_name::<Self>()
        )
    }
    fn obs_dim(&self) -> usize;
    fn num_action_heads(&self) -> usize;
    fn reset(&mut self, rng: &mut Rng, obs_out: &mut [f32]);
    fn step(&mut self, actions: &[i32], rng: &mut Rng, obs_out: &mut [f32]) -> (f32, bool) {
        let s = self.step_ext(actions, rng, obs_out);
        (s.reward, s.terminated || s.truncated)
    }
    fn step_ext(&mut self, actions: &[i32], rng: &mut Rng, obs_out: &mut [f32]) -> CartridgeStep {
        let (reward, terminated) = self.step(actions, rng, obs_out);
        CartridgeStep {
            reward,
            terminated,
            truncated: false,
        }
    }
}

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
