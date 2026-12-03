//! Pure-Rust Zero-Dependency **`Protein`** Pareto-Frontier Cost-Aware GP Optimizer (`v0.8.2`).
//!
//! Ported from PufferLib 4.0's `Protein` hyperparameter optimizer with **0 external dependencies**,
//! `#![forbid(unsafe_code)]`, deterministic [`Rng`], and `< 1 ms` Matérn-5/2 Gaussian Process
//! solves for `N <= 256`:
//! - [`ParamDist`]: `Uniform`, `IntUniform`, `UniformPow2`, `LogNormal`, `LogitNormal`, `Choice`.
//! - [`ProteinSpace`]: search-space definition with built-in [`ProteinSpace::wt02_default`] and
//!   [`ProteinSpace::lora_grpo_default`] presets.
//! - [`Protein`]: evaluates baseline/mean config in round 1, maintains `(score, wall_secs)` Pareto
//!   frontier, fits dual Matérn-5/2 GPs (score + log-cost), optimizes cost-normalized Expected
//!   Improvement, supports batch-parallel [`Protein::suggest_batch`] via Kriging Believer + local
//!   penalization, and persists/resumes state cleanly via JSONL.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use crate::autoloop::atomic_write_bytes;
use crate::rng::Rng;
use crate::train::{GrpoTrainConfig, Wt02TrainConfig};

/// Hyperparameter search distribution.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ParamDist {
    /// Continuous uniform in `[min, max]`.
    Uniform { min: f64, max: f64 },
    /// Integer uniform in `[min, max]` (inclusive).
    IntUniform { min: i64, max: i64 },
    /// Powers of 2 in `[min, max]` (e.g. `min=64, max=256` -> `{64, 128, 256}`).
    UniformPow2 { min: u32, max: u32 },
    /// Log-space continuous parameter (e.g. learning rate, weight decay).
    LogNormal {
        min: f64,
        max: f64,
        mean: f64,
        scale: f64,
    },
    /// Logit-space `(0, 1)` parameter (e.g. `gamma`, `awr_beta`, `dropout`).
    LogitNormal {
        min: f64,
        max: f64,
        mean: f64,
        scale: f64,
    },
    /// Discrete ordered choices (e.g. `loops ∈ {1, 2, 3, 4}`).
    Choice(Vec<f64>),
}

impl ParamDist {
    /// Default baseline value for Round 1 evaluation.
    #[must_use]
    pub fn default_baseline(&self) -> f64 {
        match self {
            Self::Uniform { min, max } => 0.5 * (min + max),
            Self::IntUniform { min, max } => ((min + max) / 2) as f64,
            Self::UniformPow2 { min, max } => {
                let lo = (*min).max(1) as f64;
                let hi = (*max).max((*min).max(1)) as f64;
                let mid_exp = 0.5 * (lo.log2() + hi.log2());
                2.0f64.powf(mid_exp.round()).clamp(lo, hi)
            }
            Self::LogNormal {
                min, max, mean, ..
            } => mean.clamp(*min, *max),
            Self::LogitNormal {
                min, max, mean, ..
            } => mean.clamp(*min, *max),
            Self::Choice(vals) => vals.first().copied().unwrap_or(0.0),
        }
    }

    /// Map a concrete parameter value into normalized `[-1.0, 1.0]` GP coordinates.
    #[must_use]
    pub fn to_norm(&self, value: f64) -> f64 {
        match self {
            Self::Uniform { min, max } => linear_to_norm(value, *min, *max),
            Self::IntUniform { min, max } => linear_to_norm(value, *min as f64, *max as f64),
            Self::UniformPow2 { min, max } => {
                let lo = (*min).max(1) as f64;
                let hi = (*max).max((*min).max(1)) as f64;
                let v = value.clamp(lo, hi);
                linear_to_norm(v.log2(), lo.log2(), hi.log2())
            }
            Self::LogNormal { min, max, .. } => {
                let lo = min.max(1e-12);
                let hi = max.max(lo);
                let v = value.clamp(lo, hi);
                linear_to_norm(v.ln(), lo.ln(), hi.ln())
            }
            Self::LogitNormal { min, max, .. } => {
                let lo = min.clamp(1e-6, 1.0 - 1e-6);
                let hi = max.clamp(lo, 1.0 - 1e-6);
                let v = value.clamp(lo, hi);
                linear_to_norm(logit(v), logit(lo), logit(hi))
            }
            Self::Choice(vals) => {
                if vals.len() <= 1 {
                    return 0.0;
                }
                let mut best_i = 0usize;
                let mut best_d = f64::INFINITY;
                for (i, &c) in vals.iter().enumerate() {
                    let d = (c - value).abs();
                    if d < best_d {
                        best_d = d;
                        best_i = i;
                    }
                }
                linear_to_norm(best_i as f64, 0.0, (vals.len() - 1) as f64)
            }
        }
    }

    /// Map a normalized `[-1.0, 1.0]` GP coordinate back to a valid concrete parameter value.
    #[must_use]
    pub fn from_norm(&self, u: f64) -> f64 {
        let u = u.clamp(-1.0, 1.0);
        match self {
            Self::Uniform { min, max } => norm_to_linear(u, *min, *max),
            Self::IntUniform { min, max } => {
                norm_to_linear(u, *min as f64, *max as f64).round().clamp(*min as f64, *max as f64)
            }
            Self::UniformPow2 { min, max } => {
                let lo = (*min).max(1) as f64;
                let hi = (*max).max((*min).max(1)) as f64;
                let exp = norm_to_linear(u, lo.log2(), hi.log2()).round();
                2.0f64.powf(exp).clamp(lo, hi)
            }
            Self::LogNormal { min, max, .. } => {
                let lo = min.max(1e-12);
                let hi = max.max(lo);
                norm_to_linear(u, lo.ln(), hi.ln()).exp().clamp(lo, hi)
            }
            Self::LogitNormal { min, max, .. } => {
                let lo = min.clamp(1e-6, 1.0 - 1e-6);
                let hi = max.clamp(lo, 1.0 - 1e-6);
                inv_logit(norm_to_linear(u, logit(lo), logit(hi))).clamp(lo, hi)
            }
            Self::Choice(vals) => {
                if vals.is_empty() {
                    return 0.0;
                }
                if vals.len() == 1 {
                    return vals[0];
                }
                let idx = norm_to_linear(u, 0.0, (vals.len() - 1) as f64)
                    .round()
                    .clamp(0.0, (vals.len() - 1) as f64) as usize;
                vals[idx]
            }
        }
    }
}

/// One named parameter in a [`ProteinSpace`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ParamSpec {
    pub name: String,
    pub dist: ParamDist,
    pub baseline: f64,
}

impl ParamSpec {
    #[must_use]
    pub fn new(name: impl Into<String>, dist: ParamDist) -> Self {
        let baseline = dist.default_baseline();
        Self {
            name: name.into(),
            dist,
            baseline,
        }
    }

    #[must_use]
    pub fn with_baseline(mut self, baseline: f64) -> Self {
        self.baseline = baseline;
        self
    }
}

/// Concrete hyperparameter assignment suggested by [`Protein`].
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrialConfig {
    pub values: Vec<(String, f64)>,
}

impl TrialConfig {
    #[inline]
    #[must_use]
    pub fn get(&self, name: &str) -> Option<f64> {
        self.values.iter().find(|(k, _)| k == name).map(|(_, v)| *v)
    }

    #[inline]
    #[must_use]
    pub fn get_f32(&self, name: &str, default: f32) -> f32 {
        self.get(name).map_or(default, |v| v as f32)
    }

    #[inline]
    #[must_use]
    pub fn get_u32(&self, name: &str, default: u32) -> u32 {
        self.get(name)
            .map_or(default, |v| v.round().max(0.0) as u32)
    }

    #[inline]
    #[must_use]
    pub fn get_u16(&self, name: &str, default: u16) -> u16 {
        self.get(name)
            .map_or(default, |v| v.round().clamp(0.0, f64::from(u16::MAX)) as u16)
    }

    #[inline]
    #[must_use]
    pub fn get_u8(&self, name: &str, default: u8) -> u8 {
        self.get(name)
            .map_or(default, |v| v.round().clamp(0.0, f64::from(u8::MAX)) as u8)
    }

    /// Apply swept parameters (`hidden`, `layers`, `loops`, `lr`, `epochs`, `batch_size`,
    /// `weight_decay`, `awr_beta`) directly onto a [`Wt02TrainConfig`].
    pub fn apply_to_wt02(&self, cfg: &mut Wt02TrainConfig) {
        if let Some(v) = self.get("hidden") {
            cfg.hidden = v.round().max(8.0) as u32;
        }
        if let Some(v) = self.get("layers") {
            cfg.layers = v.round().clamp(1.0, 8.0) as u32;
        }
        if let Some(v) = self.get("loops") {
            cfg.loops = v.round().clamp(1.0, 4.0) as u8;
        }
        if let Some(v) = self.get("lr") {
            cfg.lr = v as f32;
        }
        if let Some(v) = self.get("epochs") {
            cfg.epochs = v.round().max(1.0) as u32;
        }
        if let Some(v) = self.get("batch_size") {
            cfg.batch_size = v.round().max(1.0) as u32;
        }
        if let Some(v) = self.get("weight_decay") {
            cfg.extra_args.push("--weight-decay".to_string());
            cfg.extra_args.push(format!("{v:.6e}"));
        }
        if let Some(v) = self.get("awr_beta") {
            cfg.extra_args.push("--awr-beta".to_string());
            cfg.extra_args.push(format!("{v:.4}"));
        }
    }

    /// Apply swept parameters (`rank`, `alpha`, `lr`, `epochs`, `group_size`, `kl_beta`)
    /// directly onto a [`GrpoTrainConfig`].
    pub fn apply_to_grpo(&self, cfg: &mut GrpoTrainConfig) {
        if let Some(v) = self.get("rank") {
            cfg.rank = Some(v.round().clamp(1.0, 256.0) as u16);
        }
        if let Some(v) = self.get("alpha") {
            cfg.alpha = Some(v as f32);
        }
        if let Some(v) = self.get("lr") {
            cfg.lr = Some(v as f32);
        }
        if let Some(v) = self.get("epochs") {
            cfg.epochs = Some(v.round().max(1.0) as u32);
        }
        if let Some(v) = self.get("group_size") {
            cfg.group_size = Some(v.round().max(2.0) as u32);
        }
        if let Some(v) = self.get("kl_beta") {
            cfg.extra_args.push("--kl-beta".to_string());
            cfg.extra_args.push(format!("{v:.5}"));
        }
    }

    /// Apply swept parameters (`hidden`, `layers`, `loops`, `lr`, `kl_coef`,
    /// `critic_warmup_updates`) directly onto a [`crate::train::PpoCabiTrainConfig`].
    pub fn apply_to_ppo_cabi(&self, cfg: &mut crate::train::PpoCabiTrainConfig) {
        if let Some(v) = self.get("hidden") {
            cfg.hidden = Some(v.round().max(16.0) as u32);
        }
        if let Some(v) = self.get("layers") {
            cfg.layers = Some(v.round().clamp(1.0, 6.0) as u32);
        }
        if let Some(v) = self.get("loops") {
            cfg.loops = Some(v.round().clamp(1.0, 4.0) as u8);
        }
        if let Some(v) = self.get("lr") {
            cfg.lr = Some(v as f32);
        }
        if let Some(v) = self.get("kl_coef") {
            cfg.kl_coef = Some(v as f32);
        }
        if let Some(v) = self.get("critic_warmup_updates") {
            cfg.critic_warmup_updates = Some(v.round().max(0.0) as u32);
        }
    }
}

/// Ordered hyperparameter search space for [`Protein`].
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProteinSpace {
    pub params: Vec<ParamSpec>,
}

impl ProteinSpace {
    #[must_use]
    pub fn new(params: Vec<ParamSpec>) -> Self {
        Self { params }
    }

    /// Add one parameter to the search space.
    #[must_use]
    pub fn with_param(mut self, spec: ParamSpec) -> Self {
        self.params.push(spec);
        self
    }

    /// Built-in preset matching `watt-train train-wt02`'s accepted first-class flags
    /// (`hidden`, `layers`, `loops`, `lr`, `epochs`, `batch_size`).
    ///
    /// Leaves `extra_args` empty so every suggested [`Wt02TrainConfig`] runs out-of-the-box on the
    /// live `watt-train` fleet without unexpected-flag rejections. Callers targeting custom trainers
    /// that accept `--weight-decay` / `--awr-beta` can append those via [`Self::with_param`].
    #[must_use]
    pub fn wt02_default() -> Self {
        Self::new(vec![
            ParamSpec::new("hidden", ParamDist::UniformPow2 { min: 32, max: 256 })
                .with_baseline(64.0),
            ParamSpec::new("layers", ParamDist::IntUniform { min: 1, max: 3 }).with_baseline(2.0),
            ParamSpec::new("loops", ParamDist::Choice(vec![1.0, 2.0, 3.0, 4.0]))
                .with_baseline(1.0),
            ParamSpec::new(
                "lr",
                ParamDist::LogNormal {
                    min: 5e-5,
                    max: 3e-3,
                    mean: 3e-4,
                    scale: 0.5,
                },
            ),
            ParamSpec::new("epochs", ParamDist::IntUniform { min: 4, max: 24 }).with_baseline(12.0),
            ParamSpec::new(
                "batch_size",
                ParamDist::UniformPow2 { min: 64, max: 512 },
            )
            .with_baseline(256.0),
        ])
    }

    /// Built-in preset for LLM LoRA SFT / GRPO (`Qwen3.5-0.8B` etc.).
    #[must_use]
    pub fn lora_grpo_default() -> Self {
        Self::new(vec![
            ParamSpec::new("rank", ParamDist::UniformPow2 { min: 8, max: 64 }).with_baseline(16.0),
            ParamSpec::new("alpha", ParamDist::UniformPow2 { min: 16, max: 128 })
                .with_baseline(32.0),
            ParamSpec::new(
                "lr",
                ParamDist::LogNormal {
                    min: 1e-6,
                    max: 2e-4,
                    mean: 2e-5,
                    scale: 0.5,
                },
            ),
            ParamSpec::new("epochs", ParamDist::IntUniform { min: 1, max: 4 }).with_baseline(2.0),
            ParamSpec::new("group_size", ParamDist::Choice(vec![4.0, 8.0, 16.0]))
                .with_baseline(8.0),
            ParamSpec::new(
                "kl_beta",
                ParamDist::LogNormal {
                    min: 0.005,
                    max: 0.2,
                    mean: 0.04,
                    scale: 0.5,
                },
            ),
        ])
    }

    /// Built-in preset for Stage-2 native `ppo-cabi` sweeps (`Quant`, `Clip RL`, `ASG Glass`).
    #[must_use]
    pub fn ppo_cabi_default() -> Self {
        Self::new(vec![
            ParamSpec::new("hidden", ParamDist::UniformPow2 { min: 64, max: 384 })
                .with_baseline(128.0),
            ParamSpec::new("layers", ParamDist::IntUniform { min: 1, max: 3 }).with_baseline(2.0),
            ParamSpec::new("loops", ParamDist::Choice(vec![1.0, 2.0, 3.0, 4.0]))
                .with_baseline(1.0),
            ParamSpec::new(
                "lr",
                ParamDist::LogNormal {
                    min: 3e-5,
                    max: 1e-3,
                    mean: 2e-4,
                    scale: 0.5,
                },
            ),
            ParamSpec::new(
                "kl_coef",
                ParamDist::LogNormal {
                    min: 0.005,
                    max: 0.25,
                    mean: 0.04,
                    scale: 0.6,
                },
            ),
            ParamSpec::new(
                "critic_warmup_updates",
                ParamDist::IntUniform { min: 0, max: 16 },
            )
            .with_baseline(4.0),
        ])
    }

    #[inline]
    #[must_use]
    pub fn dims(&self) -> usize {
        self.params.len()
    }

    /// Baseline/mean [`TrialConfig`] evaluated on Round 1.
    #[must_use]
    pub fn baseline_config(&self) -> TrialConfig {
        TrialConfig {
            values: self
                .params
                .iter()
                .map(|p| (p.name.clone(), p.baseline))
                .collect(),
        }
    }

    /// Convert a [`TrialConfig`] to normalized `[-1.0, 1.0]^D`.
    #[must_use]
    pub fn encode(&self, cfg: &TrialConfig) -> Vec<f64> {
        self.params
            .iter()
            .map(|p| p.dist.to_norm(cfg.get(&p.name).unwrap_or(p.baseline)))
            .collect()
    }

    /// Decode a normalized `[-1.0, 1.0]^D` vector into a concrete [`TrialConfig`].
    #[must_use]
    pub fn decode(&self, x_norm: &[f64]) -> TrialConfig {
        TrialConfig {
            values: self
                .params
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let u = x_norm.get(i).copied().unwrap_or(0.0);
                    (p.name.clone(), p.dist.from_norm(u))
                })
                .collect(),
        }
    }

    /// Snap normalized `x_norm` in-place to valid discrete/pow2 grid points (`0` allocations).
    #[inline]
    pub fn snap_norm_in_place(&self, x_norm: &mut [f64]) {
        for (u, p) in x_norm.iter_mut().zip(self.params.iter()) {
            *u = p.dist.to_norm(p.dist.from_norm(*u));
        }
    }
}

/// Configuration for the [`Protein`] Pareto-frontier GP optimizer.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ProteinConfig {
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Optional wall-clock cost ceiling (seconds); candidates predicted to exceed this cost are
    /// penalized/filtered out (default `f64::INFINITY`).
    pub max_suggestion_cost: f64,
    /// Number of candidate points scored per `suggest` call (default `256`).
    pub num_random_samples: usize,
    /// Local Gaussian perturbation radius around Pareto-frontier anchors (default `0.25`).
    pub expansion_rate: f64,
    /// Fraction of proposals sampled globally across `[-1, 1]^D` (default `0.25`).
    pub global_search_prob: f64,
    /// Matérn-5/2 kernel lengthscale in normalized `[-1, 1]^D` space (default `0.5`).
    pub lengthscale: f64,
    /// GP observation noise variance (default `1e-2`).
    pub noise_var: f64,
    /// Maximum history points used in GP Cholesky solve (`<= 256` keeps solves `< 1 ms`).
    pub max_history_for_gp: usize,
    /// Cost exponent in `EI(x) / expected_cost(x)^cost_power` (default `0.5`, `0.0` disables cost weighting).
    pub cost_power: f64,
}

impl Default for ProteinConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            max_suggestion_cost: f64::INFINITY,
            num_random_samples: 256,
            expansion_rate: 0.25,
            global_search_prob: 0.25,
            lengthscale: 0.5,
            noise_var: 1e-2,
            max_history_for_gp: 256,
            cost_power: 0.5,
        }
    }
}

/// One completed trial recorded in [`Protein`]'s history.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrialObservation {
    pub trial_id: u64,
    pub x_norm: Vec<f64>,
    pub config: TrialConfig,
    pub score: f64,
    pub wall_secs: f64,
    pub is_failure: bool,
}

impl TrialObservation {
    fn to_json_line(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            "{{\"trial_id\":{},\"score\":{},\"wall_secs\":{},\"is_failure\":{},\"x_norm\":[",
            self.trial_id,
            if self.score.is_finite() {
                self.score
            } else {
                0.0
            },
            if self.wall_secs.is_finite() {
                self.wall_secs.max(0.0)
            } else {
                0.0
            },
            self.is_failure
        );
        for (i, &u) in self.x_norm.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{:.8}", if u.is_finite() { u } else { 0.0 });
        }
        out.push_str("]}");
        out
    }

    fn from_json_line(line: &str, space: &ProteinSpace) -> Option<Self> {
        let trial_id = parse_json_u64(line, "\"trial_id\":")?;
        let score = parse_json_f64(line, "\"score\":")?;
        let wall_secs = parse_json_f64(line, "\"wall_secs\":")?;
        let is_failure = parse_json_bool(line, "\"is_failure\":").unwrap_or(false);
        let x_norm = parse_json_f64_array(line, "\"x_norm\":[")?;
        let config = space.decode(&x_norm);
        Some(Self {
            trial_id,
            x_norm,
            config,
            score,
            wall_secs,
            is_failure,
        })
    }
}

/// Pure-Rust Pareto-frontier cost-aware GP hyperparameter optimizer (PufferLib 4.0 `Protein` port).
#[derive(Debug, Clone)]
pub struct Protein {
    space: ProteinSpace,
    config: ProteinConfig,
    rng: Rng,
    observations: Vec<TrialObservation>,
    next_trial_id: u64,
}

impl Protein {
    #[must_use]
    pub fn new(space: ProteinSpace, config: ProteinConfig) -> Self {
        let rng = Rng::from_seed(config.seed);
        Self {
            space,
            config,
            rng,
            observations: Vec::new(),
            next_trial_id: 1,
        }
    }

    #[inline]
    #[must_use]
    pub fn space(&self) -> &ProteinSpace {
        &self.space
    }

    #[inline]
    #[must_use]
    pub fn config(&self) -> &ProteinConfig {
        &self.config
    }

    #[inline]
    #[must_use]
    pub fn observations(&self) -> &[TrialObservation] {
        &self.observations
    }

    /// Record a completed trial outcome `(cfg, score, wall_secs, is_failure)`.
    pub fn observe(&mut self, cfg: &TrialConfig, score: f64, wall_secs: f64, is_failure: bool) {
        let x_norm = self.space.encode(cfg);
        let clean_score = if score.is_finite() { score } else { 0.0 };
        let clean_cost = if wall_secs.is_finite() && wall_secs > 0.0 {
            wall_secs
        } else {
            0.1
        };
        let trial_id = self.next_trial_id;
        self.next_trial_id += 1;
        self.observations.push(TrialObservation {
            trial_id,
            x_norm,
            config: cfg.clone(),
            score: clean_score,
            wall_secs: clean_cost,
            is_failure,
        });
    }

    /// Best non-failed observation by `score` descending.
    #[must_use]
    pub fn best(&self) -> Option<&TrialObservation> {
        self.observations
            .iter()
            .filter(|o| !o.is_failure && o.score.is_finite())
            .max_by(|a, b| a.score.total_cmp(&b.score))
    }

    /// Indices into `observations()` forming the `(max score, min wall_secs)` Pareto frontier.
    #[must_use]
    pub fn pareto_indices(&self) -> Vec<usize> {
        prune_pareto_indices(&self.observations)
    }

    /// Non-dominated `(score, wall_secs)` Pareto-frontier observations sorted by `score` descending.
    #[must_use]
    pub fn pareto_frontier(&self) -> Vec<&TrialObservation> {
        self.pareto_indices()
            .into_iter()
            .map(|i| &self.observations[i])
            .collect()
    }

    /// Suggest the next hyperparameter configuration.
    ///
    /// - Round 1 (`observations.is_empty()`): returns the baseline/mean config.
    /// - Subsequent rounds: fits dual Matérn-5/2 GPs (score + log-cost) and picks the proposal
    ///   maximizing cost-normalized Expected Improvement around the Pareto frontier.
    pub fn suggest(&mut self) -> TrialConfig {
        if self.observations.is_empty() {
            return self.space.baseline_config();
        }
        self.suggest_batch(1)
            .into_iter()
            .next()
            .unwrap_or_else(|| self.space.baseline_config())
    }

    /// Suggest `k` distinct, diverse high-value configurations for parallel fleet execution
    /// using Kriging Believer hallucination + local penalization.
    pub fn suggest_batch(&mut self, k: usize) -> Vec<TrialConfig> {
        if k == 0 || self.space.dims() == 0 {
            return Vec::new();
        }
        let mut batch_norm: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut batch_cfgs: Vec<TrialConfig> = Vec::with_capacity(k);

        // Round 1 always includes the baseline config first.
        if self.observations.is_empty() {
            let base = self.space.baseline_config();
            batch_norm.push(self.space.encode(&base));
            batch_cfgs.push(base);
        }

        // Collect recent non-failed observations for GP fitting (capped at max_history_for_gp).
        let valid_obs: Vec<&TrialObservation> = self
            .observations
            .iter()
            .filter(|o| !o.is_failure && o.score.is_finite())
            .collect();
        let failed_xs: Vec<Vec<f64>> = self
            .observations
            .iter()
            .filter(|o| o.is_failure)
            .map(|o| o.x_norm.clone())
            .collect();

        let cap = self.config.max_history_for_gp.max(4);
        let start = valid_obs.len().saturating_sub(cap);
        let gp_slice = &valid_obs[start..];

        let mut xs: Vec<Vec<f64>> = gp_slice.iter().map(|o| o.x_norm.clone()).collect();
        let mut ys: Vec<f64> = gp_slice.iter().map(|o| o.score).collect();
        let mut log_costs: Vec<f64> = gp_slice
            .iter()
            .map(|o| o.wall_secs.max(0.1).ln())
            .collect();

        let pareto_idx = self.pareto_indices();
        let pareto_xs: Vec<Vec<f64>> = pareto_idx
            .iter()
            .map(|&i| self.observations[i].x_norm.clone())
            .collect();

        let d = self.space.dims();
        let n_samples = self.config.num_random_samples.max(32);
        let mut gp_scratch = GpScratch::with_capacity(cap);
        let mut cand_buf = vec![0.0f64; d];
        let mut best_cand = vec![0.0f64; d];

        while batch_cfgs.len() < k {
            // If we have < 2 valid points, sample diverse space-filling points (perturbed around
            // baseline or uniform in [-1, 1]^D) maximizing min-distance to already-picked points.
            if xs.len() < 2 {
                self.sample_global_into(&mut best_cand);
                let mut best_dist = min_sq_dist(&best_cand, &batch_norm, &failed_xs);
                for _ in 0..32 {
                    self.sample_global_into(&mut cand_buf);
                    let dist = min_sq_dist(&cand_buf, &batch_norm, &failed_xs);
                    if dist > best_dist {
                        best_dist = dist;
                        best_cand.copy_from_slice(&cand_buf);
                    }
                }
                self.space.snap_norm_in_place(&mut best_cand);
                let cfg = self.space.decode(&best_cand);
                batch_norm.push(best_cand.clone());
                batch_cfgs.push(cfg);
                continue;
            }

            // Fit shared-Cholesky dual Matérn-5/2 GP (score + log-cost share xs, K, and L!).
            let dual_gp = DualGpSurrogate::fit(
                &xs,
                &ys,
                &log_costs,
                self.config.lengthscale,
                self.config.noise_var,
            );
            let best_y = ys
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);

            self.sample_candidate_into(&pareto_xs, &mut best_cand);
            self.space.snap_norm_in_place(&mut best_cand);
            let mut best_acq = f64::NEG_INFINITY;
            let mut best_pred_y = best_y;
            let mut best_pred_lc = 0.0f64;
            let inv_pen_scale = 1.0 / (0.25 * self.config.lengthscale * self.config.lengthscale);

            // Inner 256-candidate acquisition loop: 0 heap allocations, single shared kernel pass!
            for _ in 0..n_samples {
                self.sample_candidate_into(&pareto_xs, &mut cand_buf);
                self.space.snap_norm_in_place(&mut cand_buf);

                let (mu_y, std_y, mu_lc) = dual_gp.predict_dual_into(&cand_buf, &mut gp_scratch);
                let pred_cost = mu_lc.exp().max(0.1);

                let ei = expected_improvement(mu_y, std_y, best_y);
                let mut acq = if self.config.cost_power > 0.0 {
                    ei / pred_cost.powf(self.config.cost_power)
                } else {
                    ei
                };

                // Cost ceiling penalty
                if pred_cost > self.config.max_suggestion_cost {
                    acq *= 1e-3 * (self.config.max_suggestion_cost / pred_cost);
                }

                // Soft failure avoidance
                for fx in &failed_xs {
                    let d2 = sq_dist(&cand_buf, fx);
                    if d2 < 0.04 {
                        acq *= 0.05;
                    }
                }

                // Local penalization against already-selected batch points to guarantee distinctness
                for bx in &batch_norm {
                    let d2 = sq_dist(&cand_buf, bx);
                    if d2 < 1e-6 {
                        acq = -1.0;
                        break;
                    }
                    let penalty = 1.0 - (-d2 * inv_pen_scale).exp();
                    acq *= penalty.max(1e-4);
                }

                if acq > best_acq {
                    best_acq = acq;
                    best_cand.copy_from_slice(&cand_buf);
                    best_pred_y = mu_y;
                    best_pred_lc = mu_lc;
                }
            }

            let cfg = self.space.decode(&best_cand);
            // Kriging Believer hallucination: add pending point with predicted mean so the next
            // batch member explores a different high-value region!
            if xs.len() < cap {
                xs.push(best_cand.clone());
                ys.push(best_pred_y);
                log_costs.push(best_pred_lc);
            }
            batch_norm.push(best_cand.clone());
            batch_cfgs.push(cfg);
        }

        batch_cfgs
    }

    /// Atomically save observation history as JSONL so sweeps survive restarts.
    pub fn save_jsonl(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let mut buf = String::with_capacity(self.observations.len() * 128);
        for obs in &self.observations {
            buf.push_str(&obs.to_json_line());
            buf.push('\n');
        }
        atomic_write_bytes(path.as_ref(), buf.as_bytes())
    }

    /// Resume a [`Protein`] optimizer from a previously saved JSONL state file.
    pub fn load_jsonl(
        space: ProteinSpace,
        config: ProteinConfig,
        path: impl AsRef<Path>,
    ) -> io::Result<Self> {
        let mut protein = Self::new(space, config);
        let p = path.as_ref();
        if !p.exists() {
            return Ok(protein);
        }
        let text = fs::read_to_string(p)?;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(obs) = TrialObservation::from_json_line(trimmed, &protein.space) {
                protein.next_trial_id = protein.next_trial_id.max(obs.trial_id + 1);
                protein.observations.push(obs);
            }
        }
        Ok(protein)
    }

    #[inline]
    fn sample_global_into(&mut self, out: &mut [f64]) {
        for slot in out.iter_mut() {
            *slot = f64::from(self.rng.next_f32()) * 2.0 - 1.0;
        }
    }

    #[inline]
    fn sample_candidate_into(&mut self, pareto_xs: &[Vec<f64>], out: &mut [f64]) {
        if pareto_xs.is_empty() || f64::from(self.rng.next_f32()) < self.config.global_search_prob {
            self.sample_global_into(out);
            return;
        }
        let anchor_idx = (self.rng.next_u64() as usize) % pareto_xs.len();
        let anchor = &pareto_xs[anchor_idx];
        let sigma = self.config.expansion_rate.max(0.02);
        for (slot, &a) in out.iter_mut().zip(anchor.iter()) {
            let z = self.next_normal();
            *slot = (a + z * sigma).clamp(-1.0, 1.0);
        }
    }

    /// Box-Muller standard normal sample using deterministic [`Rng`].
    fn next_normal(&mut self) -> f64 {
        let u1 = (f64::from(self.rng.next_f32())).clamp(1e-7, 1.0 - 1e-7);
        let u2 = f64::from(self.rng.next_f32());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Prune observations to the `(max score, min wall_secs)` Pareto frontier, sorted by `score` descending.
#[must_use]
pub fn prune_pareto_indices(obs: &[TrialObservation]) -> Vec<usize> {
    let mut valid: Vec<usize> = obs
        .iter()
        .enumerate()
        .filter(|(_, o)| !o.is_failure && o.score.is_finite() && o.wall_secs.is_finite())
        .map(|(i, _)| i)
        .collect();
    // Sort by wall_secs ascending, then score descending.
    valid.sort_by(|&a, &b| {
        obs[a]
            .wall_secs
            .total_cmp(&obs[b].wall_secs)
            .then_with(|| obs[b].score.total_cmp(&obs[a].score))
    });
    let mut frontier = Vec::new();
    let mut best_score = f64::NEG_INFINITY;
    for i in valid {
        if obs[i].score > best_score {
            best_score = obs[i].score;
            frontier.push(i);
        }
    }
    // Return sorted by score descending for convenience.
    frontier.sort_by(|&a, &b| obs[b].score.total_cmp(&obs[a].score));
    frontier
}

/// Pre-allocated scratch buffers so [`GpSurrogate::predict_into`] performs **`0` heap allocations**.
struct GpScratch {
    k_star: Vec<f64>,
    v: Vec<f64>,
}

impl GpScratch {
    fn with_capacity(max_n: usize) -> Self {
        Self {
            k_star: vec![0.0; max_n],
            v: vec![0.0; max_n],
        }
    }
}

/// Shared-Cholesky dual Matérn-5/2 Gaussian Process surrogate for `(score, log_cost)`.
///
/// Since both targets share the exact same inputs `xs`, `lengthscale`, and `noise_var`,
/// building `xs_flat`, kernel matrix `K`, Cholesky factor `L`, and per-candidate `k_star`
/// once eliminates 50% of kernel builds, 50% of `O(N^3)` Cholesky decompositions, and 50%
/// of inner-loop Matérn-5/2 evaluations + triangular solves.
struct DualGpSurrogate {
    xs_flat: Vec<f64>,
    n: usize,
    d: usize,
    l_mat: Vec<f64>,   // N×N lower-triangular Cholesky factor
    alpha_y: Vec<f64>, // K^{-1} (y_norm)
    alpha_c: Vec<f64>, // K^{-1} (c_norm)
    y_mean: f64,
    y_std: f64,
    c_mean: f64,
    c_std: f64,
    inv_ls_sq: f64,
}

impl DualGpSurrogate {
    fn fit(
        xs: &[Vec<f64>],
        ys: &[f64],
        log_costs: &[f64],
        lengthscale: f64,
        noise_var: f64,
    ) -> Self {
        let n = xs.len();
        let d = xs.first().map_or(0, Vec::len);
        let mut xs_flat = Vec::with_capacity(n * d);
        for row in xs {
            xs_flat.extend_from_slice(row);
        }

        let inv_n = 1.0 / (n.max(1) as f64);
        let y_mean = ys.iter().sum::<f64>() * inv_n;
        let y_var = ys.iter().map(|&y| (y - y_mean) * (y - y_mean)).sum::<f64>() * inv_n;
        let y_std = y_var.sqrt().max(1e-6);
        let y_norm: Vec<f64> = ys.iter().map(|&y| (y - y_mean) / y_std).collect();

        let c_mean = log_costs.iter().sum::<f64>() * inv_n;
        let c_var = log_costs
            .iter()
            .map(|&c| (c - c_mean) * (c - c_mean))
            .sum::<f64>()
            * inv_n;
        let c_std = c_var.sqrt().max(1e-6);
        let c_norm: Vec<f64> = log_costs.iter().map(|&c| (c - c_mean) / c_std).collect();

        let ls = lengthscale.max(1e-3);
        let inv_ls_sq = 1.0 / (ls * ls);
        let jitter = noise_var.max(1e-5);
        let mut k_mat = vec![0.0f64; n * n];
        for i in 0..n {
            let xi = &xs_flat[i * d..(i + 1) * d];
            for j in 0..=i {
                let xj = &xs_flat[j * d..(j + 1) * d];
                let val = matern52_inv_ls_sq(xi, xj, inv_ls_sq) + if i == j { jitter } else { 0.0 };
                k_mat[i * n + j] = val;
                k_mat[j * n + i] = val;
            }
        }
        let l_mat = cholesky_lower(&k_mat, n);
        let alpha_y = cholesky_solve(&l_mat, &y_norm, n);
        let alpha_c = cholesky_solve(&l_mat, &c_norm, n);
        Self {
            xs_flat,
            n,
            d,
            l_mat,
            alpha_y,
            alpha_c,
            y_mean,
            y_std,
            c_mean,
            c_std,
            inv_ls_sq,
        }
    }

    /// Predict `(mu_y, std_y, mu_log_cost)` in a single kernel pass (`0` heap allocations).
    #[inline]
    fn predict_dual_into(&self, x: &[f64], scratch: &mut GpScratch) -> (f64, f64, f64) {
        let n = self.n;
        let d = self.d;
        if scratch.k_star.len() < n {
            scratch.k_star.resize(n, 0.0);
            scratch.v.resize(n, 0.0);
        }
        let k_star = &mut scratch.k_star[..n];
        let mut mu_y_norm = 0.0f64;
        let mut mu_c_norm = 0.0f64;
        for (xi, ((&ay, &ac), ks)) in self
            .xs_flat
            .chunks_exact(d)
            .zip(
                self.alpha_y
                    .iter()
                    .zip(self.alpha_c.iter())
                    .zip(k_star.iter_mut()),
            )
        {
            let k_val = matern52_inv_ls_sq(x, xi, self.inv_ls_sq);
            *ks = k_val;
            mu_y_norm = k_val.mul_add(ay, mu_y_norm);
            mu_c_norm = k_val.mul_add(ac, mu_c_norm);
        }
        let v = &mut scratch.v[..n];
        solve_lower_into(&self.l_mat, k_star, v, n);
        let mut v_sq = 0.0f64;
        for &val in v.iter() {
            v_sq = val.mul_add(val, v_sq);
        }
        let var_norm = (1.0 - v_sq).max(1e-9);
        (
            self.y_mean + mu_y_norm * self.y_std,
            var_norm.sqrt() * self.y_std,
            self.c_mean + mu_c_norm * self.c_std,
        )
    }
}

#[inline(always)]
fn matern52_inv_ls_sq(a: &[f64], b: &[f64], inv_ls_sq: f64) -> f64 {
    const SQRT5: f64 = 2.236_067_977_499_79;
    let r2 = sq_dist(a, b) * inv_ls_sq;
    let r = r2.sqrt();
    let s5r = SQRT5 * r;
    (1.0 + s5r + (5.0 / 3.0) * r2) * (-s5r).exp()
}

#[inline]
fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = x - y;
            d * d
        })
        .sum()
}

fn min_sq_dist(cand: &[f64], batch: &[Vec<f64>], failed: &[Vec<f64>]) -> f64 {
    let mut best = f64::INFINITY;
    for b in batch {
        best = best.min(sq_dist(cand, b));
    }
    for f in failed {
        best = best.min(sq_dist(cand, f));
    }
    best
}

fn cholesky_lower(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1e-9).sqrt();
            } else {
                let diag = l[j * n + j];
                l[i * n + j] = if diag > 1e-12 { sum / diag } else { 0.0 };
            }
        }
    }
    l
}

#[inline]
fn solve_lower_into(l: &[f64], b: &[f64], x: &mut [f64], n: usize) {
    for i in 0..n {
        let mut sum = b[i];
        let row = &l[i * n..i * n + i];
        for (&lv, &xv) in row.iter().zip(x[..i].iter()) {
            sum = (-lv).mul_add(xv, sum);
        }
        let diag = l[i * n + i];
        x[i] = if diag > 1e-12 { sum / diag } else { 0.0 };
    }
}

fn solve_lower(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0f64; n];
    solve_lower_into(l, b, &mut x, n);
    x
}

fn cholesky_solve(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let y = solve_lower(l, b, n);
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        let diag = l[i * n + i];
        x[i] = if diag > 1e-12 { sum / diag } else { 0.0 };
    }
    x
}

/// Gaussian Expected Improvement `EI(mu, sigma, best)`.
#[inline]
fn expected_improvement(mu: f64, sigma: f64, best: f64) -> f64 {
    if sigma <= 1e-9 || !sigma.is_finite() {
        return (mu - best).max(0.0);
    }
    let imp = mu - best;
    let z = imp / sigma;
    (imp * normal_cdf(z) + sigma * normal_pdf(z)).max(0.0)
}

#[inline]
fn normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Abramowitz & Stegun 7.1.26 normal CDF (`max_abs_err < 7.5e-8`, 0 deps).
#[inline]
fn normal_cdf(z: f64) -> f64 {
    let x = z / std::f64::consts::SQRT_2;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = sign * (1.0 - poly * (-ax * ax).exp());
    0.5 * (1.0 + erf)
}

#[inline]
fn linear_to_norm(v: f64, lo: f64, hi: f64) -> f64 {
    if (hi - lo).abs() < 1e-12 {
        return 0.0;
    }
    (((v - lo) / (hi - lo)) * 2.0 - 1.0).clamp(-1.0, 1.0)
}

#[inline]
fn norm_to_linear(u: f64, lo: f64, hi: f64) -> f64 {
    lo + 0.5 * (u + 1.0) * (hi - lo)
}

#[inline]
fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

#[inline]
fn inv_logit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn parse_json_u64(line: &str, key: &str) -> Option<u64> {
    let idx = line.find(key)? + key.len();
    let rest = line[idx..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn parse_json_f64(line: &str, key: &str) -> Option<f64> {
    let idx = line.find(key)? + key.len();
    let rest = line[idx..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

fn parse_json_bool(line: &str, key: &str) -> Option<bool> {
    let idx = line.find(key)? + key.len();
    let rest = line[idx..].trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn parse_json_f64_array(line: &str, key: &str) -> Option<Vec<f64>> {
    let idx = line.find(key)? + key.len();
    let rest = &line[idx..];
    let end = rest.find(']')?;
    let body = rest[..end].trim();
    if body.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for tok in body.split(',') {
        out.push(tok.trim().parse::<f64>().ok()?);
    }
    Some(out)
}
