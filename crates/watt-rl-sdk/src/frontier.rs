//! Serving and training primitives from the overnight frontier work (`v0.9.6`).
//!
//! - [`EntityStates`]: bounded per-entity recurrent state for live serving (inactivity reset,
//!   LRU eviction, `0` allocations once warm). Replaces per-project `HashMap<u32, (i64, State)>`.
//! - [`OpponentPool`]: frozen-opponent pool for adversarial self-play with Elo and
//!   prioritized fictitious self-play (PFSP) sampling.
//! - [`WorldModelEnv`]: a learned world model served as an [`crate::env::Env`], so a policy can
//!   train in imagination through the `ppo-cabi` cartridge path (Dreamer / MuZero-lite split).

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::env::{Env, EnvSpec};
use crate::rng::Rng;
use crate::runtime::{ComputeBudget, RuntimePolicy, RuntimeState};

// -------------------------------------------------------------------------------------------
// EntityStates
// -------------------------------------------------------------------------------------------

/// Bounded per-entity recurrent state for live serving (`v0.9.6`).
///
/// - A state is reset when its entity has been idle longer than `inactivity_reset_ms`
///   (e.g. Quant's 300 s dormancy reset).
/// - At `capacity`, the least recently used entity's state is reused (reset) for the new one.
/// - After `capacity` entities have been seen, lookups perform **0 heap allocations**.
#[derive(Debug, Clone)]
pub struct EntityStates {
    capacity: usize,
    inactivity_reset_ms: i64,
    slots: HashMap<u64, usize>,
    entries: Vec<(u64, i64, RuntimeState)>,
}

impl EntityStates {
    /// `capacity` entities (`>= 1`); `inactivity_reset_ms <= 0` disables the idle reset.
    #[must_use]
    pub fn new(capacity: usize, inactivity_reset_ms: i64) -> Self {
        let capacity = capacity.max(1);
        Self {
            capacity,
            inactivity_reset_ms,
            slots: HashMap::with_capacity(capacity),
            entries: Vec::with_capacity(capacity),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// State for `entity` at time `ts_ms`, creating, resetting (idle), or evicting (LRU) as
    /// needed. Returns `(state, was_reset)`.
    pub fn get(
        &mut self,
        policy: &RuntimePolicy,
        entity: u64,
        ts_ms: i64,
    ) -> (&mut RuntimeState, bool) {
        if let Some(&i) = self.slots.get(&entity) {
            let e = &mut self.entries[i];
            let idle = self.inactivity_reset_ms > 0
                && ts_ms.saturating_sub(e.1) > self.inactivity_reset_ms;
            if idle {
                e.2.reset();
            }
            e.1 = ts_ms;
            return (&mut e.2, idle);
        }
        let i = if self.entries.len() < self.capacity {
            self.entries.push((entity, ts_ms, policy.new_state(1)));
            self.entries.len() - 1
        } else {
            let (lru, _) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.1)
                .expect("capacity >= 1");
            let old = self.entries[lru].0;
            self.slots.remove(&old);
            let e = &mut self.entries[lru];
            e.0 = entity;
            e.1 = ts_ms;
            e.2.reset();
            lru
        };
        self.slots.insert(entity, i);
        (&mut self.entries[i].2, true)
    }

    /// Reset every state without freeing it.
    pub fn reset_all(&mut self) {
        for e in &mut self.entries {
            e.2.reset();
        }
    }
}

// -------------------------------------------------------------------------------------------
// OpponentPool
// -------------------------------------------------------------------------------------------

/// How [`OpponentPool::sample_pfsp`] weights opponents by the learner's expected win
/// probability `p` against them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PfspWeighting {
    /// `(1 - p)^2`: focus on opponents the learner loses to.
    Hard,
    /// `p * (1 - p)`: focus on even matches.
    Even,
    /// Uniform over the pool (classic fictitious self-play).
    Uniform,
}

/// One frozen opponent.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolMember {
    /// Checkpoint id or path (e.g. `"champions/gen-12.wrl6"`).
    pub id: String,
    pub generation: u64,
    pub elo: f64,
    pub games: u32,
}

/// Frozen-opponent pool for adversarial self-play (`v0.9.6`).
#[derive(Debug, Clone, PartialEq)]
pub struct OpponentPool {
    pub members: Vec<PoolMember>,
    /// Elo K-factor (default `24`).
    pub k_factor: f64,
    /// Maximum pool size; the lowest-Elo member is dropped when full (default `32`).
    pub max_size: usize,
}

impl Default for OpponentPool {
    fn default() -> Self {
        Self {
            members: Vec::new(),
            k_factor: 24.0,
            max_size: 32,
        }
    }
}

/// Logistic Elo win probability of `a` against `b`.
#[inline]
#[must_use]
pub fn elo_expected(a: f64, b: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf((b - a) / 400.0))
}

impl OpponentPool {
    #[must_use]
    pub fn new(max_size: usize) -> Self {
        Self {
            max_size: max_size.max(1),
            ..Self::default()
        }
    }

    /// Add a frozen snapshot at `elo` (the learner's current rating is a good start). Drops the
    /// lowest-rated member when the pool is full. Returns the new member's index.
    pub fn add(&mut self, id: impl Into<String>, generation: u64, elo: f64) -> usize {
        if self.members.len() >= self.max_size {
            if let Some((worst, _)) = self
                .members
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.elo.total_cmp(&b.1.elo))
            {
                self.members.swap_remove(worst);
            }
        }
        self.members.push(PoolMember {
            id: id.into(),
            generation,
            elo,
            games: 0,
        });
        self.members.len() - 1
    }

    /// Sample an opponent index for a learner rated `learner_elo` (`None` if empty).
    pub fn sample_pfsp(
        &self,
        learner_elo: f64,
        weighting: PfspWeighting,
        rng: &mut Rng,
    ) -> Option<usize> {
        if self.members.is_empty() {
            return None;
        }
        let w = |m: &PoolMember| {
            let p = elo_expected(learner_elo, m.elo);
            match weighting {
                PfspWeighting::Hard => (1.0 - p) * (1.0 - p),
                PfspWeighting::Even => p * (1.0 - p),
                PfspWeighting::Uniform => 1.0,
            }
            .max(1e-6)
        };
        let total: f64 = self.members.iter().map(w).sum();
        let mut target = f64::from(rng.next_f32()) * total;
        for (i, m) in self.members.iter().enumerate() {
            target -= w(m);
            if target <= 0.0 {
                return Some(i);
            }
        }
        Some(self.members.len() - 1)
    }

    /// Record a result of the learner (rated `learner_elo`) against member `idx`:
    /// `learner_score` is `1.0` win, `0.5` draw, `0.0` loss. Updates the member's Elo and
    /// returns the learner's updated Elo.
    pub fn record_result(&mut self, learner_elo: f64, idx: usize, learner_score: f64) -> f64 {
        let Some(m) = self.members.get_mut(idx) else {
            return learner_elo;
        };
        let s = learner_score.clamp(0.0, 1.0);
        let e = elo_expected(learner_elo, m.elo);
        m.elo += self.k_factor * ((1.0 - s) - (1.0 - e));
        m.games = m.games.saturating_add(1);
        learner_elo + self.k_factor * (s - e)
    }

    /// One JSON line per member (`{"id","generation","elo","games"}`).
    #[must_use]
    pub fn to_jsonl(&self) -> String {
        let mut out = String::new();
        for m in &self.members {
            let id: String = m.id.chars().filter(|c| *c != '"' && *c != '\\').collect();
            let _ = writeln!(
                out,
                "{{\"id\":\"{id}\",\"generation\":{},\"elo\":{},\"games\":{}}}",
                m.generation, m.elo, m.games
            );
        }
        out
    }

    /// Parse [`Self::to_jsonl`] output (malformed lines are skipped).
    #[must_use]
    pub fn from_jsonl(src: &str, max_size: usize) -> Self {
        use crate::lineage::{
            extract_f64_field as f, extract_str_field as st, extract_u64_field as u,
        };
        let mut pool = Self::new(max_size);
        for line in src.lines() {
            if let (Some(id), Some(elo)) = (st(line, "\"id\":"), f(line, "\"elo\":")) {
                pool.members.push(PoolMember {
                    id,
                    generation: u(line, "\"generation\":").unwrap_or(0),
                    elo,
                    games: u(line, "\"games\":").unwrap_or(0) as u32,
                });
            }
        }
        pool
    }
}

// -------------------------------------------------------------------------------------------
// WorldModelEnv
// -------------------------------------------------------------------------------------------

/// Which heads of a world-model checkpoint predict what.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorldModelHeads {
    /// Continuous head predicting the next observation (`obs_dim` outputs).
    pub next_obs: usize,
    /// Continuous head predicting the reward (1 output).
    pub reward: usize,
    /// Optional head whose output `> 0` (logit) means the episode terminated.
    pub done: Option<usize>,
}

/// A learned world model served as an [`Env`] for training in imagination (`v0.9.6`).
///
/// The model's input is `[obs (obs_dim), one-hot action (num_actions)]`. Each step feeds the
/// current observation and action, reads the next observation, reward and (optional) done from
/// the configured heads, and truncates at `max_steps`. Resets draw a real start observation
/// from `starts` (e.g. lockbox-free training states). `0` heap allocations per step.
#[derive(Debug, Clone)]
pub struct WorldModelEnv {
    model: RuntimePolicy,
    state: RuntimeState,
    heads: WorldModelHeads,
    obs_dim: usize,
    num_actions: usize,
    max_steps: u32,
    t: u32,
    starts: Vec<f32>,
    obs: Vec<f32>,
    input: Vec<f32>,
    out: Vec<f32>,
    episode_return: f32,
    codebook: Option<VqCodebook>,
}

impl WorldModelEnv {
    /// `starts` is a flat `[n_starts * obs_dim]` buffer of real start observations.
    ///
    /// # Errors
    /// When the model's input width is not `obs_dim + num_actions`, a head is missing, the
    /// next-obs head is narrower than `obs_dim`, or `starts` is empty / not a multiple of
    /// `obs_dim`.
    pub fn new(
        model: RuntimePolicy,
        heads: WorldModelHeads,
        obs_dim: usize,
        num_actions: usize,
        max_steps: u32,
        starts: Vec<f32>,
    ) -> Result<Self, String> {
        if model.input_dim() != obs_dim + num_actions {
            return Err(format!(
                "world model input_dim {} != obs_dim {obs_dim} + num_actions {num_actions}",
                model.input_dim()
            ));
        }
        let next_dim = model
            .head_output_dim(heads.next_obs)
            .ok_or("world model has no next_obs head")?;
        if next_dim < obs_dim {
            return Err(format!(
                "next_obs head width {next_dim} < obs_dim {obs_dim}"
            ));
        }
        model
            .head_output_dim(heads.reward)
            .ok_or("world model has no reward head")?;
        if let Some(d) = heads.done {
            model
                .head_output_dim(d)
                .ok_or("world model has no done head")?;
        }
        if obs_dim == 0 || starts.is_empty() || !starts.len().is_multiple_of(obs_dim) {
            return Err("starts must be a non-empty multiple of obs_dim".into());
        }
        let width = (0..model.num_heads())
            .filter_map(|h| model.head_output_dim(h))
            .max()
            .unwrap_or(1)
            .max(obs_dim);
        let state = model.new_state(1);
        Ok(Self {
            model,
            state,
            heads,
            obs_dim,
            num_actions,
            max_steps: max_steps.max(1),
            t: 0,
            starts,
            obs: vec![0.0; obs_dim],
            input: vec![0.0; obs_dim + num_actions],
            out: vec![0.0; width],
            episode_return: 0.0,
            codebook: None,
        })
    }

    /// Snap every predicted next observation to its nearest code (discrete-latent world model):
    /// multi-step imagined rollouts stay on observed states instead of blurring (`v0.9.6`).
    ///
    /// # Errors
    /// When the codebook dimension differs from `obs_dim`.
    pub fn with_codebook(mut self, codebook: VqCodebook) -> Result<Self, String> {
        if codebook.dim != self.obs_dim {
            return Err(format!(
                "codebook dim {} != obs_dim {}",
                codebook.dim, self.obs_dim
            ));
        }
        self.codebook = Some(codebook);
        Ok(self)
    }

    /// Start an imagined episode from a specific observation (for planning, `0` allocations).
    pub fn reset_to(&mut self, start: &[f32]) {
        let n = start.len().min(self.obs_dim);
        self.obs[..n].copy_from_slice(&start[..n]);
        self.obs[n..].fill(0.0);
        self.state.reset();
        self.t = 0;
        self.episode_return = 0.0;
    }

    fn head(&mut self, h: usize) -> &[f32] {
        let d = self
            .model
            .head_output_dim(h)
            .unwrap_or(0)
            .min(self.out.len());
        // Single-head models reject head_logits; head 0 is already in `out` from step_vector.
        let _ = self.model.head_logits(h, &self.state, &mut self.out[..d]);
        &self.out[..d]
    }
}

impl Env for WorldModelEnv {
    fn spec(&self) -> EnvSpec {
        EnvSpec {
            obs_dim: self.obs_dim,
            num_actions: self.num_actions,
        }
    }

    fn reset(&mut self, rng: &mut Rng, obs: &mut [f32]) {
        let n = self.starts.len() / self.obs_dim;
        let k = (rng.next_u64() as usize) % n;
        self.obs
            .copy_from_slice(&self.starts[k * self.obs_dim..(k + 1) * self.obs_dim]);
        self.state.reset();
        self.t = 0;
        self.episode_return = 0.0;
        obs[..self.obs_dim].copy_from_slice(&self.obs);
    }

    fn step(&mut self, action: i32, _rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool) {
        let a = usize::try_from(action)
            .unwrap_or(0)
            .min(self.num_actions.saturating_sub(1));
        self.input[..self.obs_dim].copy_from_slice(&self.obs);
        let onehot = &mut self.input[self.obs_dim..];
        onehot.fill(0.0);
        if let Some(slot) = onehot.get_mut(a) {
            *slot = 1.0;
        }
        let d0 = self.model.output_dim().min(self.out.len());
        if self
            .model
            .step_vector(
                &self.input,
                &mut self.state,
                ComputeBudget::fast(),
                &mut self.out[..d0],
            )
            .is_err()
        {
            return (0.0, true, false);
        }
        let reward = {
            let r = self.head(self.heads.reward);
            r.first().copied().filter(|v| v.is_finite()).unwrap_or(0.0)
        };
        let done = match self.heads.done {
            Some(h) => self.head(h).first().is_some_and(|&v| v > 0.0),
            None => false,
        };
        let od = self.obs_dim;
        let next = self.heads.next_obs;
        let nb = self.head(next).len().min(od);
        self.obs[..nb].copy_from_slice(&self.out[..nb]);
        if let Some(cb) = &self.codebook {
            cb.snap(&mut self.obs);
        }
        obs[..od].copy_from_slice(&self.obs);
        self.t += 1;
        self.episode_return += reward;
        (reward, done, self.t >= self.max_steps)
    }
}

// -------------------------------------------------------------------------------------------
// Discrete latent codebook (VQ)
// -------------------------------------------------------------------------------------------

/// Vector-quantization codebook over observations (`v0.9.6`): `k` codes of width `dim`.
#[derive(Debug, Clone, PartialEq)]
pub struct VqCodebook {
    pub dim: usize,
    /// Row-major `[k, dim]`.
    pub codes: Vec<f32>,
}

impl VqCodebook {
    #[must_use]
    pub fn len(&self) -> usize {
        self.codes.len().checked_div(self.dim).unwrap_or(0)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Index of the nearest code (squared L2, `0` allocations).
    #[must_use]
    pub fn nearest(&self, x: &[f32]) -> usize {
        let mut best = (0usize, f32::INFINITY);
        for (i, c) in self.codes.chunks_exact(self.dim).enumerate() {
            let d: f32 = c.iter().zip(x).map(|(a, b)| (a - b) * (a - b)).sum();
            if d < best.1 {
                best = (i, d);
            }
        }
        best.0
    }

    /// Replace `x` with its nearest code (`0` allocations).
    pub fn snap(&self, x: &mut [f32]) {
        if self.is_empty() {
            return;
        }
        let i = self.nearest(x);
        let n = x.len().min(self.dim);
        x[..n].copy_from_slice(&self.codes[i * self.dim..i * self.dim + n]);
    }

    /// Fit `k` codes to row-major `data` (`[n, dim]`) with k-means++ seeding and `iters` Lloyd
    /// iterations.
    ///
    /// # Errors
    /// When `data` is empty, not a multiple of `dim`, or has fewer rows than `k`.
    pub fn fit_kmeans(
        data: &[f32],
        dim: usize,
        k: usize,
        iters: usize,
        rng: &mut Rng,
    ) -> Result<Self, String> {
        if dim == 0 || data.is_empty() || !data.len().is_multiple_of(dim) {
            return Err("data must be a non-empty multiple of dim".into());
        }
        let n = data.len() / dim;
        if k == 0 || n < k {
            return Err(format!("need at least k={k} rows, got {n}"));
        }
        let row = |i: usize| &data[i * dim..(i + 1) * dim];
        let dist =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum() };
        let mut codes = Vec::with_capacity(k * dim);
        codes.extend_from_slice(row((rng.next_u64() as usize) % n));
        let mut d2 = vec![f32::INFINITY; n];
        while codes.len() < k * dim {
            let last = &codes[codes.len() - dim..];
            let mut total = 0.0f64;
            for (i, d) in d2.iter_mut().enumerate() {
                *d = d.min(dist(row(i), last));
                total += f64::from(*d);
            }
            let mut target = f64::from(rng.next_f32()) * total;
            let mut pick = n - 1;
            for (i, &d) in d2.iter().enumerate() {
                target -= f64::from(d);
                if target <= 0.0 {
                    pick = i;
                    break;
                }
            }
            codes.extend_from_slice(row(pick));
        }
        let mut cb = Self { dim, codes };
        let mut sums = vec![0.0f64; k * dim];
        let mut counts = vec![0usize; k];
        for _ in 0..iters {
            sums.fill(0.0);
            counts.fill(0);
            for i in 0..n {
                let c = cb.nearest(row(i));
                counts[c] += 1;
                for (s, &v) in sums[c * dim..(c + 1) * dim].iter_mut().zip(row(i)) {
                    *s += f64::from(v);
                }
            }
            for c in 0..k {
                if counts[c] > 0 {
                    for j in 0..dim {
                        cb.codes[c * dim + j] = (sums[c * dim + j] / counts[c] as f64) as f32;
                    }
                }
            }
        }
        Ok(cb)
    }
}

// -------------------------------------------------------------------------------------------
// World-model ensemble (LCB reward) + rollout planning
// -------------------------------------------------------------------------------------------

/// `K` frozen world models served as one [`Env`] (`v0.9.6`). Reward is the ensemble LCB
/// `mean - beta * std` (so PPO cannot exploit one model's hallucination); the next observation
/// is the members' mean; the episode ends when a majority predicts `done`.
#[derive(Debug, Clone)]
pub struct WorldModelEnsembleEnv {
    members: Vec<WorldModelEnv>,
    beta: f32,
    obs_dim: usize,
    scratch: Vec<f32>,
    mean_obs: Vec<f32>,
}

impl WorldModelEnsembleEnv {
    /// # Errors
    /// When `members` is empty or their shapes differ.
    pub fn new(members: Vec<WorldModelEnv>, beta: f32) -> Result<Self, String> {
        let first = members
            .first()
            .ok_or("ensemble needs at least one member")?;
        let spec = first.spec();
        if members
            .iter()
            .any(|m| m.spec().obs_dim != spec.obs_dim || m.spec().num_actions != spec.num_actions)
        {
            return Err("ensemble members must share obs_dim and num_actions".into());
        }
        Ok(Self {
            beta,
            obs_dim: spec.obs_dim,
            scratch: vec![0.0; spec.obs_dim],
            mean_obs: vec![0.0; spec.obs_dim],
            members,
        })
    }

    /// Start every member from `start` (planning).
    pub fn reset_to(&mut self, start: &[f32]) {
        for m in &mut self.members {
            m.reset_to(start);
        }
    }
}

impl Env for WorldModelEnsembleEnv {
    fn spec(&self) -> EnvSpec {
        self.members[0].spec()
    }

    fn reset(&mut self, rng: &mut Rng, obs: &mut [f32]) {
        self.members[0].reset(rng, &mut self.scratch);
        let start = &self.scratch;
        for m in &mut self.members {
            m.reset_to(start);
        }
        obs[..self.obs_dim].copy_from_slice(&self.scratch);
    }

    fn step(&mut self, action: i32, rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool) {
        let k = self.members.len() as f32;
        let (mut sum, mut sum_sq, mut dones, mut trunc) = (0.0f32, 0.0f32, 0usize, false);
        self.mean_obs.fill(0.0);
        for m in &mut self.members {
            let (r, d, t) = m.step(action, rng, &mut self.scratch);
            sum += r;
            sum_sq += r * r;
            dones += usize::from(d);
            trunc |= t;
            for (acc, &v) in self.mean_obs.iter_mut().zip(&self.scratch) {
                *acc += v / k;
            }
        }
        let mean = sum / k;
        let std = (sum_sq / k - mean * mean).max(0.0).sqrt();
        // Keep members on the consensus trajectory.
        let mean_obs = &self.mean_obs;
        for m in &mut self.members {
            m.obs.copy_from_slice(mean_obs);
        }
        obs[..self.obs_dim].copy_from_slice(&self.mean_obs);
        (
            self.beta.mul_add(-std, mean),
            2 * dones > self.members.len(),
            trunc,
        )
    }
}

/// Rollout search inside a world-model ensemble (System 2 planning, `v0.9.6`): score each
/// candidate action sequence from `start` by its summed ensemble-LCB reward and return
/// `(best_candidate_index, best_return)`. Returns `None` for no candidates.
pub fn plan_rollouts(
    env: &mut WorldModelEnsembleEnv,
    start: &[f32],
    candidates: &[&[i32]],
    rng: &mut Rng,
) -> Option<(usize, f32)> {
    let mut obs = vec![0.0f32; env.obs_dim];
    let mut best: Option<(usize, f32)> = None;
    for (i, seq) in candidates.iter().enumerate() {
        env.reset_to(start);
        let mut ret = 0.0f32;
        for &a in *seq {
            let (r, done, trunc) = env.step(a, rng, &mut obs);
            ret += r;
            if done || trunc {
                break;
            }
        }
        if best.is_none_or(|(_, b)| ret > b) {
            best = Some((i, ret));
        }
    }
    best
}

// -------------------------------------------------------------------------------------------
// Two-speed System 1 -> System 2 gate
// -------------------------------------------------------------------------------------------

/// Decides when the fast model (System 1) should wake slow deliberation (System 2: rollout
/// search, an LLM/T3 agent, or a human) (`v0.9.6`).
///
/// Wakes when the ensemble disagrees (`std >= std_threshold`) or the conservative value is low
/// (`lcb <= lcb_floor`), at most `max_wakes` per `window_ms` (a budget, so a noisy stream cannot
/// flood System 2). `0` allocations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurpriseGate {
    pub std_threshold: f32,
    pub lcb_floor: f32,
    pub max_wakes: u32,
    pub window_ms: i64,
    window_start_ms: i64,
    wakes_in_window: u32,
}

impl SurpriseGate {
    #[must_use]
    pub const fn new(std_threshold: f32, lcb_floor: f32, max_wakes: u32, window_ms: i64) -> Self {
        Self {
            std_threshold,
            lcb_floor,
            max_wakes,
            window_ms,
            window_start_ms: 0,
            wakes_in_window: 0,
        }
    }

    /// `true` when System 2 should run for this event (and records the wake).
    pub fn should_wake(
        &mut self,
        summary: &crate::runtime::EnsembleValueSummary,
        now_ms: i64,
    ) -> bool {
        let surprising =
            summary.std_value >= self.std_threshold || summary.lcb_value <= self.lcb_floor;
        if !surprising {
            return false;
        }
        if now_ms.saturating_sub(self.window_start_ms) >= self.window_ms {
            self.window_start_ms = now_ms;
            self.wakes_in_window = 0;
        }
        if self.wakes_in_window >= self.max_wakes {
            return false;
        }
        self.wakes_in_window += 1;
        true
    }
}
