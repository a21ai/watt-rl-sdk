//! Zero-allocation [`EnsembleMind`] over `K = 1..=8` champions: uncertainty-driven exploration
//! (UCB / Thompson sampling with exact logged propensity for SNDR OPE), safe LCB scoring
//! (`mean - beta * std`), and ensemble-LCB latent rollout planning (`plan_lcb`).

use watt_train_schema::spec::{EventSchema, ProjectSpec};

use crate::event::Event;
use crate::mind::{Act, Decision, Head, Mind};
use crate::policy::PolicyError;
use crate::rng::Rng;

/// Maximum ensemble size supported without heap allocation on hot paths.
pub const MAX_ENSEMBLE: usize = 8;

const MAX_STACK_ACTIONS: usize = 64;

/// Uncertainty-aware action selection strategy for [`EnsembleMind::decide`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExploreStrategy {
    /// Conservative lower confidence bound: `argmax_a (mean(a) - beta * std(a))` with optional
    /// uniform exploration floor `eps` (exact propensity).
    Lcb { beta: f32, eps: f64 },
    /// Optimistic upper confidence bound: `argmax_a (mean(a) + beta * std(a))` with optional
    /// uniform exploration floor `eps` (exact propensity).
    Ucb { beta: f32, eps: f64 },
    /// Bootstrapped Thompson sampling: draw member `m ~ Uniform(0..K)` and take `argmax(score_m)`
    /// with optional uniform floor `eps`. Logs the exact analytical propensity
    /// `P(a) = (1 - eps) * (#{m : argmax_m == a} / K) + eps / N` for unbiased SNDR OPE.
    Thompson { eps: f64 },
}

/// Zero-allocation ensemble serving runtime wrapping `K = 1..=8` [`Mind`] champions.
pub struct EnsembleMind {
    minds: Vec<Mind>,
}

impl EnsembleMind {
    /// Open an ensemble of `1..=MAX_ENSEMBLE` self-describing safetensors champions.
    ///
    /// # Errors
    /// Empty or oversized ensemble (`0` or `> MAX_ENSEMBLE`), or any invalid champion checkpoint.
    pub fn open(
        serving: &EventSchema,
        champions: &[&[u8]],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        if champions.is_empty() || champions.len() > MAX_ENSEMBLE {
            return Err(PolicyError::InvalidShape(format!(
                "EnsembleMind expects 1..={MAX_ENSEMBLE} champions, got {}",
                champions.len()
            )));
        }
        let mut minds = Vec::with_capacity(champions.len());
        for bytes in champions {
            minds.push(Mind::open(serving, bytes, max_entities)?);
        }
        Ok(Self { minds })
    }

    /// Convenience wrapper over [`Self::open`] taking a [`ProjectSpec`].
    ///
    /// # Errors
    /// See [`Self::open`].
    pub fn new(
        serving: &ProjectSpec,
        champions: &[&[u8]],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        Self::open(&serving.events, champions, max_entities)
    }

    /// Wrap pre-constructed [`Mind`] instances (`1..=MAX_ENSEMBLE`).
    ///
    /// # Errors
    /// Empty or oversized ensemble (`0` or `> MAX_ENSEMBLE`).
    pub fn from_minds(minds: Vec<Mind>) -> Result<Self, PolicyError> {
        if minds.is_empty() || minds.len() > MAX_ENSEMBLE {
            return Err(PolicyError::InvalidShape(format!(
                "EnsembleMind expects 1..={MAX_ENSEMBLE} minds, got {}",
                minds.len()
            )));
        }
        Ok(Self { minds })
    }

    /// Enable adaptive-depth halting across every ensemble member (`0` allocs).
    #[must_use]
    pub fn with_adaptive_loops(mut self, min_loops: u8, max_loops: u8, delta_eps: f32) -> Self {
        for m in &mut self.minds {
            m.set_adaptive_loops(min_loops, max_loops, delta_eps);
        }
        self
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.minds.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.minds.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn member(&self, idx: usize) -> Option<&Mind> {
        self.minds.get(idx)
    }

    /// Resolve a shared outcome/rank [`Head`] handle (must exist across member 0).
    #[must_use]
    pub fn head(&self, name: &str) -> Option<Head> {
        let h = self.minds.first()?.head(name)?;
        // Ensure all members agree on the handle slot so hot-path lookups take zero allocations.
        self.minds
            .iter()
            .skip(1)
            .all(|m| m.head(name) == Some(h))
            .then_some(h)
    }

    /// Resolve a shared [`Act`] handle (must exist across all members).
    #[must_use]
    pub fn act(&self, name: &str) -> Option<Act> {
        let a = self.minds.first()?.act(name)?;
        self.minds
            .iter()
            .skip(1)
            .all(|m| m.act(name) == Some(a))
            .then_some(a)
    }

    /// Advance every member's entity state by `e` (`0` allocs once warm).
    ///
    /// # Errors
    /// Propagates the first member's [`PolicyError`].
    pub fn observe<E: Event>(&self, e: &E) -> Result<(), PolicyError> {
        for m in &self.minds {
            m.observe(e)?;
        }
        Ok(())
    }

    /// Advance every member over a wave of events using batched GEMM (`0` allocs once warm).
    ///
    /// # Errors
    /// Propagates the first member's [`PolicyError`].
    pub fn observe_wave<E: Event>(&self, events: &[E]) -> Result<(), PolicyError> {
        for m in &self.minds {
            m.observe_wave(events)?;
        }
        Ok(())
    }

    /// Return `(mean, std)` of outcome/rank head prediction across all members (`0` allocs).
    #[must_use]
    pub fn score(&self, head: Head, entity: u64) -> Option<(f32, f32)> {
        let mut vals = [0.0f32; MAX_ENSEMBLE];
        let mut n = 0usize;
        for m in &self.minds {
            let v = m.p(head, entity)?;
            vals[n] = v;
            n += 1;
        }
        mean_std(&vals[..n])
    }

    /// Compute per-action `(mean, std)` across all members for `act` (`0` allocs).
    /// Reads each member's `Q(s, a)` head when present, otherwise falls back to `probs(s, a)`.
    #[must_use]
    pub fn q_stats(
        &self,
        act: Act,
        entity: u64,
        mean_out: &mut [f32],
        std_out: &mut [f32],
    ) -> Option<usize> {
        let (per_member, k, n) = self.member_action_scores(act, entity, None)?;
        let out_n = n.min(mean_out.len()).min(std_out.len());
        aggregate_mean_std(&per_member, k, out_n, mean_out, std_out);
        Some(n)
    }

    /// Safe conservative selection: writes `mean(a) - beta * std(a)` into `out` and returns `argmax` (`0` allocs).
    #[must_use]
    pub fn choose_lcb(&self, act: Act, entity: u64, beta: f32, out: &mut [f32]) -> Option<u16> {
        let (per_member, k, n) = self.member_action_scores(act, entity, None)?;
        let out_n = n.min(out.len());
        let (mut means, mut stds) = ([0.0f32; MAX_STACK_ACTIONS], [0.0f32; MAX_STACK_ACTIONS]);
        aggregate_mean_std(&per_member, k, out_n, &mut means, &mut stds);
        for i in 0..out_n {
            out[i] = means[i] - beta * stds[i];
        }
        argmax_f32(&out[..out_n])
    }

    /// Uncertainty-driven action selection (`LCB` / `UCB` / `Thompson`) returning [`Decision`]
    /// with an **exact logged propensity** for unbiased SNDR Off-Policy Evaluation (`0` allocs).
    ///
    /// Writes per-action selection scores (`mean ± beta * std` for LCB/UCB, or `mean` for Thompson)
    /// into `scores_out` (up to `scores_out.len()`).
    #[must_use]
    pub fn decide(
        &self,
        act: Act,
        entity: u64,
        strategy: ExploreStrategy,
        rng: &mut Rng,
        scores_out: &mut [f32],
    ) -> Option<Decision> {
        let (per_member, k, n) = self.member_action_scores(act, entity, None)?;
        if n == 0 || k == 0 {
            return None;
        }
        let n_eff = n.min(MAX_STACK_ACTIONS);
        let (mut means, mut stds) = ([0.0f32; MAX_STACK_ACTIONS], [0.0f32; MAX_STACK_ACTIONS]);
        aggregate_mean_std(&per_member, k, n_eff, &mut means, &mut stds);

        match strategy {
            ExploreStrategy::Lcb { beta, eps } => {
                let mut scores = [0.0f32; MAX_STACK_ACTIONS];
                for i in 0..n_eff {
                    scores[i] = means[i] - beta * stds[i];
                }
                copy_prefix(&scores[..n_eff], scores_out);
                let best = usize::from(argmax_f32(&scores[..n_eff])?);
                let (index, propensity) = crate::rank::epsilon_greedy(best, n_eff, eps, rng)?;
                Some(Decision { index, propensity })
            }
            ExploreStrategy::Ucb { beta, eps } => {
                let mut scores = [0.0f32; MAX_STACK_ACTIONS];
                for i in 0..n_eff {
                    scores[i] = means[i] + beta * stds[i];
                }
                copy_prefix(&scores[..n_eff], scores_out);
                let best = usize::from(argmax_f32(&scores[..n_eff])?);
                let (index, propensity) = crate::rank::epsilon_greedy(best, n_eff, eps, rng)?;
                Some(Decision { index, propensity })
            }
            ExploreStrategy::Thompson { eps } => {
                copy_prefix(&means[..n_eff], scores_out);
                let eps = if eps.is_finite() {
                    eps.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                // Compute each member's argmax to get exact analytical Thompson propensity.
                let mut member_best = [0usize; MAX_ENSEMBLE];
                for m in 0..k {
                    member_best[m] = usize::from(argmax_f32(&per_member[m][..n_eff])?);
                }
                let index = if eps > 0.0 && f64::from(rng.next_f32()) < eps {
                    rng.next_usize(n_eff)
                } else {
                    let drawn = rng.next_usize(k);
                    member_best[drawn]
                };
                let agree = member_best[..k].iter().filter(|&&b| b == index).count();
                let propensity = (1.0 - eps) * (agree as f64 / k as f64) + eps / (n_eff as f64);
                Some(Decision { index, propensity })
            }
        }
    }

    /// Ensemble-LCB latent world-model rollout planning (`0` allocs once warm).
    ///
    /// Runs `Mind::plan(act, entity, depth, width)` on every member `m ∈ 0..K` and scores each
    /// root action conservatively by `mean(a) - beta * std(a)` so search cannot exploit
    /// single-model dynamics hallucinations. Falls back cleanly to 1-step LCB when `jepa.dyn.*`
    /// is absent or `depth <= 1`.
    #[must_use]
    pub fn plan_lcb(
        &self,
        act: Act,
        entity: u64,
        depth: usize,
        width: usize,
        beta: f32,
        out: &mut [f32],
    ) -> Option<u16> {
        let (per_member, k, n) = self.member_action_scores(act, entity, Some((depth, width)))?;
        let out_n = n.min(out.len()).min(MAX_STACK_ACTIONS);
        let (mut means, mut stds) = ([0.0f32; MAX_STACK_ACTIONS], [0.0f32; MAX_STACK_ACTIONS]);
        aggregate_mean_std(&per_member, k, out_n, &mut means, &mut stds);
        for i in 0..out_n {
            out[i] = means[i] - beta * stds[i];
        }
        argmax_f32(&out[..out_n])
    }

    fn member_action_scores(
        &self,
        act: Act,
        entity: u64,
        plan: Option<(usize, usize)>,
    ) -> Option<([[f32; MAX_STACK_ACTIONS]; MAX_ENSEMBLE], usize, usize)> {
        let mut table = [[f32::NAN; MAX_STACK_ACTIONS]; MAX_ENSEMBLE];
        let mut n_ref = None;
        for (i, m) in self.minds.iter().enumerate() {
            let n = match plan {
                Some((depth, width)) => {
                    m.plan_scores_into(act, entity, depth, width, &mut table[i])?
                }
                None => m
                    .q(act, entity, &mut table[i])
                    .or_else(|| m.probs(act, entity, &mut table[i]))?,
            };
            if let Some(prev) = n_ref {
                if prev != n {
                    return None;
                }
            } else {
                n_ref = Some(n);
            }
        }
        let n = n_ref?;
        if n == 0 || n > MAX_STACK_ACTIONS {
            return None;
        }
        Some((table, self.minds.len(), n))
    }
}

#[inline]
fn mean_std(vals: &[f32]) -> Option<(f32, f32)> {
    if vals.is_empty() || !vals.iter().all(|v| v.is_finite()) {
        return None;
    }
    let k = vals.len() as f32;
    let mean = vals.iter().copied().sum::<f32>() / k;
    let var = vals
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / k;
    Some((mean, var.max(0.0).sqrt()))
}

#[inline]
fn aggregate_mean_std(
    per_member: &[[f32; MAX_STACK_ACTIONS]; MAX_ENSEMBLE],
    k: usize,
    n: usize,
    mean_out: &mut [f32],
    std_out: &mut [f32],
) {
    let kf = k as f32;
    for a in 0..n {
        let mut sum = 0.0f32;
        for row in &per_member[..k] {
            sum += row[a];
        }
        let mean = sum / kf;
        let mut sq = 0.0f32;
        for row in &per_member[..k] {
            let d = row[a] - mean;
            sq = d.mul_add(d, sq);
        }
        mean_out[a] = mean;
        std_out[a] = (sq / kf).max(0.0).sqrt();
    }
}

#[inline]
fn copy_prefix(src: &[f32], dst: &mut [f32]) {
    let k = src.len().min(dst.len());
    dst[..k].copy_from_slice(&src[..k]);
}

#[inline]
fn argmax_f32(scores: &[f32]) -> Option<u16> {
    let best = scores
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))?
        .0;
    u16::try_from(best).ok()
}
