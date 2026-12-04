//! Test-Time Compute (TTC), Adaptive Looped Depth, Best-of-K Critic Lookahead,
//! and Self-QA Gates (`v0.8.0`).
//!
//! Pure Rust, **0 external dependencies**, `#![forbid(unsafe_code)]`, and **0 heap allocations**
//! on every hot-path call:
//! - [`LoopedStepConfig`] + [`LoopedStepReport`]: adaptive looped depth (`1..=4` internal
//!   refinement ticks reusing the exact same recurrent weights until the primary discrete head's
//!   softmax margin exceeds `margin_threshold`).
//! - [`CriticVerdict`] + [`SelfQaGate`]: reusable adversarial hard-negative / self-QA gate
//!   checking expected value, approval probability, risk probability, and action margin.
//! - [`best_of_k_lookahead`]: zero-alloc Best-of-K (`K <= 16`) world-model / critic lookahead
//!   using a reusable [`LookaheadScratch`] so production [`MinGruState`] is never mutated.

use crate::multihead::{HeadKind, MultiHeadPolicy};
use crate::policy::{fast_exp_neg_accurate, sigmoid, MinGruState};

/// Maximum number of candidates evaluated in a single stack-allocated [`best_of_k_lookahead`] call.
pub const MAX_LOOKAHEAD_CANDIDATES: usize = 16;

/// Configuration for adaptive looped depth (`step_looped`).
///
/// Runs at least `min_loops` (clamped `>= 1`) recurrent ticks on the same observation; if the
/// primary discrete head's softmax margin (`top1 - top2`) is below `margin_threshold`, continues
/// refining up to `max_loops` ticks (`0` extra parameters, `0` heap allocations).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LoopedStepConfig {
    /// Minimum number of recurrent ticks per step (default `1`).
    pub min_loops: u8,
    /// Maximum number of recurrent ticks per step (default `4`).
    pub max_loops: u8,
    /// Early-exit confidence margin (`top1_prob - top2_prob`, default `0.15`).
    pub margin_threshold: f32,
    /// Optional slice length for the primary discrete head on flat `MultiDiscrete` `MinGru`
    /// policies (e.g. `Some(7)` on a `7+4+3+3+4+6 = 27` flat logit vector so early-exit margin
    /// is computed over `&logits[..7]` rather than diluted across all 27 logits).
    /// `None` (default) uses the full primary head logits.
    #[cfg_attr(feature = "serde", serde(default))]
    pub primary_head_len: Option<usize>,
}

impl Default for LoopedStepConfig {
    #[inline]
    fn default() -> Self {
        Self {
            min_loops: 1,
            max_loops: 4,
            margin_threshold: 0.15,
            primary_head_len: None,
        }
    }
}

impl LoopedStepConfig {
    #[inline]
    #[must_use]
    pub const fn new(min_loops: u8, max_loops: u8, margin_threshold: f32) -> Self {
        Self {
            min_loops,
            max_loops,
            margin_threshold,
            primary_head_len: None,
        }
    }

    /// Fixed-depth looped configuration running exactly `loops` (`1..=8`) recurrent ticks per step
    /// with no early exit (matches `watt-train --loops <N>` bit-for-bit).
    #[inline]
    #[must_use]
    pub const fn fixed(loops: u8) -> Self {
        let n = if loops < 1 {
            1
        } else if loops > 8 {
            8
        } else {
            loops
        };
        Self {
            min_loops: n,
            max_loops: n,
            margin_threshold: 2.0,
            primary_head_len: None,
        }
    }

    /// Restrict the early-exit softmax margin calculation to `&logits[..len]` (e.g. first sub-head
    /// of a flat `MultiDiscrete` `MinGruPolicy`). Passing `0` clears the override (`None`).
    #[inline]
    #[must_use]
    pub const fn with_primary_head_len(mut self, len: usize) -> Self {
        self.primary_head_len = if len > 0 { Some(len) } else { None };
        self
    }
}

/// Telemetry report returned by `step_looped` (`0` allocations).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LoopedStepReport {
    /// Actual number of recurrent ticks executed (`min_loops..=max_loops`).
    pub loops_used: u8,
    /// Primary discrete head softmax margin (`top1 - top2`) after tick 1.
    pub initial_margin: f32,
    /// Primary discrete head softmax margin (`top1 - top2`) after the final tick.
    pub final_margin: f32,
}

/// Compute softmax `(top1_idx, top1_prob, top1_prob - top2_prob)` from raw `logits` (`0` allocs).
///
/// Returns `(0, 1.0, 1.0)` for empty or 1-element slices.
#[inline]
#[must_use]
pub fn softmax_top2_margin(logits: &[f32]) -> (usize, f32, f32) {
    if logits.is_empty() {
        return (0, 1.0, 1.0);
    }
    if logits.len() == 1 {
        return (0, 1.0, 1.0);
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        let p = 1.0 / logits.len() as f32;
        return (0, p, 0.0);
    }
    let mut sum = 0.0f32;
    let mut top1_idx = 0usize;
    let mut top1_e = -1.0f32;
    let mut top2_e = -1.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let e = if v.is_finite() {
            fast_exp_neg_accurate((max_v - v).max(0.0))
        } else {
            0.0
        };
        sum += e;
        if e > top1_e {
            top2_e = top1_e;
            top1_e = e;
            top1_idx = i;
        } else if e > top2_e {
            top2_e = e;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        let p = 1.0 / logits.len() as f32;
        return (0, p, 0.0);
    }
    let inv = 1.0 / sum;
    let p1 = top1_e.max(0.0) * inv;
    let p2 = top2_e.max(0.0) * inv;
    (top1_idx, p1, (p1 - p2).max(0.0))
}

/// Sample one discrete action from `softmax(logits / temperature)` and return
/// `(action_idx, exact_propensity_prob)` with **`0` heap allocations**.
///
/// Enables exact-propensity exploratory serving so historical `WT02` tapes support unbiased
/// [`crate::metrics::ips_estimate`] / [`crate::metrics::doubly_robust_estimate`] off-policy eval.
#[inline]
#[must_use]
pub fn softmax_sample_with_propensity(
    logits: &[f32],
    temperature: f32,
    rng: &mut crate::rng::Rng,
) -> (usize, f32) {
    if logits.is_empty() {
        return (0, 1.0);
    }
    if logits.len() == 1 {
        return (0, 1.0);
    }
    let inv_t = if temperature.is_finite() && temperature > 1e-6 {
        1.0 / temperature
    } else {
        1.0
    };
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() {
            let s = v * inv_t;
            if s > max_v {
                max_v = s;
            }
        }
    }
    if !max_v.is_finite() {
        let idx = (rng.next_u64() as usize) % logits.len();
        return (idx, 1.0 / logits.len() as f32);
    }
    // Stack-buffered single-pass exp fast path for <= 64 actions (avoids computing exp twice!).
    if logits.len() <= 64 {
        let mut exps = [0.0f32; 64];
        let mut sum = 0.0f32;
        for (dst, &v) in exps[..logits.len()].iter_mut().zip(logits.iter()) {
            let e = if v.is_finite() {
                fast_exp_neg_accurate((max_v - v * inv_t).max(0.0))
            } else {
                0.0
            };
            *dst = e;
            sum += e;
        }
        if sum <= 0.0 || !sum.is_finite() {
            let idx = (rng.next_u64() as usize) % logits.len();
            return (idx, 1.0 / logits.len() as f32);
        }
        let inv_sum = 1.0 / sum;
        let target = rng.next_f32() * sum;
        let mut acc = 0.0f32;
        let mut last_idx = logits.len() - 1;
        let mut last_e = 0.0f32;
        for (i, &e) in exps[..logits.len()].iter().enumerate() {
            if e > 0.0 {
                last_idx = i;
                last_e = e;
            }
            acc += e;
            if acc >= target {
                return (i, (e * inv_sum).clamp(1e-7, 1.0));
            }
        }
        return (last_idx, (last_e * inv_sum).clamp(1e-7, 1.0));
    }

    let mut sum = 0.0f32;
    for &v in logits {
        if v.is_finite() {
            sum += fast_exp_neg_accurate((max_v - v * inv_t).max(0.0));
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        let idx = (rng.next_u64() as usize) % logits.len();
        return (idx, 1.0 / logits.len() as f32);
    }
    let inv_sum = 1.0 / sum;
    let target = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    let mut last_idx = logits.len() - 1;
    let mut last_e = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        let e = if v.is_finite() {
            fast_exp_neg_accurate((max_v - v * inv_t).max(0.0))
        } else {
            0.0
        };
        if e > 0.0 {
            last_idx = i;
            last_e = e;
        }
        acc += e;
        if acc >= target {
            return (i, (e * inv_sum).clamp(1e-7, 1.0));
        }
    }
    (last_idx, (last_e * inv_sum).clamp(1e-7, 1.0))
}

/// Output of a Self-QA / adversarial hard-negative critic evaluation (`0` allocs).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CriticVerdict {
    /// Whether the candidate passed every enabled threshold in [`SelfQaGate`].
    pub approved: bool,
    /// Predicted scalar expected value (from critic value head or continuous head).
    pub expected_value: f32,
    /// Predicted failure/risk probability in `[0.0, 1.0]` (`1.0 - approve_prob`).
    pub risk_prob: f32,
    /// Confidence margin (`top1 - top2` for discrete heads, or `|2p - 1|` for binary sigmoid).
    pub margin: f32,
}

/// Reusable Self-QA & adversarial hard-negative critic gate (`0` allocs).
///
/// Shared across verticals (`Clip RL`, `ASG Glass`, `Worth`, `Quant`) so none of them duplicate
/// approval probability, expected-value, risk-ceiling, or margin gating logic.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SelfQaGate {
    /// Minimum approval probability in `[0.0, 1.0]` (`1.0 - risk_prob >= min_approve_prob`).
    pub min_approve_prob: f32,
    /// Minimum scalar expected value (`expected_value >= min_value`).
    pub min_value: f32,
    /// Maximum tolerated risk/hard-negative probability (`risk_prob <= max_risk_prob`).
    pub max_risk_prob: f32,
    /// Minimum decision confidence margin (`margin >= min_margin`).
    pub min_margin: f32,
}

impl Default for SelfQaGate {
    #[inline]
    fn default() -> Self {
        Self {
            min_approve_prob: 0.5,
            min_value: f32::NEG_INFINITY,
            max_risk_prob: 0.5,
            min_margin: 0.0,
        }
    }
}

impl SelfQaGate {
    /// Construct a gate requiring both `approve_prob >= min_approve_prob` and
    /// `expected_value >= min_value` (with `max_risk_prob = 1.0 - min_approve_prob`).
    #[inline]
    #[must_use]
    pub const fn new(min_approve_prob: f32, min_value: f32) -> Self {
        let clamped = if min_approve_prob < 0.0 {
            0.0
        } else if min_approve_prob > 1.0 {
            1.0
        } else {
            min_approve_prob
        };
        Self {
            min_approve_prob: clamped,
            min_value,
            max_risk_prob: 1.0 - clamped,
            min_margin: 0.0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_max_risk_prob(mut self, max_risk_prob: f32) -> Self {
        self.max_risk_prob = max_risk_prob;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_min_margin(mut self, min_margin: f32) -> Self {
        self.min_margin = min_margin;
        self
    }

    /// Evaluate a candidate's `(expected_value, approve_prob, margin)` against this gate (`0` allocs).
    #[inline]
    #[must_use]
    pub fn evaluate(&self, expected_value: f32, approve_prob: f32, margin: f32) -> CriticVerdict {
        let p = if approve_prob.is_finite() {
            approve_prob.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let risk_prob = (1.0 - p).clamp(0.0, 1.0);
        let val = if expected_value.is_finite() {
            expected_value
        } else {
            f32::NEG_INFINITY
        };
        let m = if margin.is_finite() { margin } else { 0.0 };
        let approved = p >= self.min_approve_prob
            && risk_prob <= self.max_risk_prob
            && val >= self.min_value
            && m >= self.min_margin;
        CriticVerdict {
            approved,
            expected_value: val,
            risk_prob,
            margin: m,
        }
    }

    /// Evaluate raw head logits directly (`BinarySigmoid` uses `sigmoid(logits[0])`; `Discrete`
    /// with `>= 2` actions uses softmax prob of class `1` as approve probability; `Continuous` uses
    /// `sigmoid(logits[0])`).
    #[inline]
    #[must_use]
    pub fn evaluate_logits(
        &self,
        expected_value: f32,
        head_kind: HeadKind,
        logits: &[f32],
    ) -> CriticVerdict {
        let (approve_prob, margin) = extract_approve_and_margin(head_kind, logits);
        self.evaluate(expected_value, approve_prob, margin)
    }
}

/// One candidate observation override for [`best_of_k_lookahead`].
#[derive(Debug, Clone, Copy)]
pub struct LookaheadCandidate<'a> {
    /// Caller-defined identifier (action index, creative ID, route ID, etc.).
    pub candidate_id: u32,
    /// Full observation vector with candidate features/action overrides already encoded.
    pub obs: &'a [f32],
}

/// Per-candidate score produced by [`best_of_k_lookahead`] (`0` allocs).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LookaheadScore {
    pub candidate_id: u32,
    /// Original 0-based index into the input `candidates` slice.
    pub index: u8,
    /// Composite ranking value (critic expected value when finite, else `approve_prob`).
    pub value: f32,
    /// Approval probability in `[0.0, 1.0]`.
    pub approve_prob: f32,
    /// Risk / hard-negative probability in `[0.0, 1.0]` (`1.0 - approve_prob`).
    pub risk_prob: f32,
    /// Confidence margin for this candidate.
    pub margin: f32,
    /// Whether this candidate passed the optional [`SelfQaGate`].
    pub approved: bool,
}

/// Fixed-capacity stack-allocated result of [`best_of_k_lookahead`] (`0` heap allocations).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LookaheadResult {
    /// Original index of the winning candidate (`None` if no candidate passed the Self-QA gate
    /// or `candidates` was empty).
    pub best_index: Option<u8>,
    /// `candidate_id` of the winning candidate.
    pub best_candidate_id: Option<u32>,
    /// Winning candidate's score (`f32::NEG_INFINITY` if none approved).
    pub best_score: f32,
    /// Number of candidates that passed the optional [`SelfQaGate`].
    pub approved_count: u8,
    /// Total candidates evaluated (`min(candidates.len(), MAX_LOOKAHEAD_CANDIDATES)`).
    pub total_evaluated: u8,
    /// Candidates ranked descending (approved candidates first, then by `value` descending).
    /// Only `scores[..total_evaluated as usize]` are populated.
    pub scores: [LookaheadScore; MAX_LOOKAHEAD_CANDIDATES],
}

impl LookaheadResult {
    /// The populated, ranked scores (`&scores[..total_evaluated]`, clamped to
    /// [`MAX_LOOKAHEAD_CANDIDATES`]). Use this instead of slicing `scores` with a count summed
    /// across chunks (`v0.9.6`).
    #[inline]
    #[must_use]
    pub fn scores(&self) -> &[LookaheadScore] {
        &self.scores[..usize::from(self.total_evaluated).min(MAX_LOOKAHEAD_CANDIDATES)]
    }
}

impl Default for LookaheadResult {
    #[inline]
    fn default() -> Self {
        Self {
            best_index: None,
            best_candidate_id: None,
            best_score: f32::NEG_INFINITY,
            approved_count: 0,
            total_evaluated: 0,
            scores: [LookaheadScore::default(); MAX_LOOKAHEAD_CANDIDATES],
        }
    }
}

impl LookaheadResult {
    /// Borrow the active ranked slice (`&self.scores[..self.total_evaluated as usize]`).
    #[inline]
    #[must_use]
    pub fn ranked(&self) -> &[LookaheadScore] {
        &self.scores[..(self.total_evaluated as usize).min(MAX_LOOKAHEAD_CANDIDATES)]
    }
}

/// Reusable scratch buffers for [`best_of_k_lookahead`] so production [`MinGruState`] is never
/// mutated and lookahead performs **`0` heap allocations** (processing 4 candidates per pass via
/// [`MultiHeadPolicy::step_trunk_batch4`]).
#[derive(Debug, Clone)]
pub struct LookaheadScratch {
    states: [MinGruState; 4],
    logits: Vec<f32>,
}

impl LookaheadScratch {
    /// Pre-allocate scratch sized for `critic`.
    #[must_use]
    pub fn for_policy(critic: &MultiHeadPolicy) -> Self {
        let max_act = critic
            .heads
            .iter()
            .map(|h| h.num_actions)
            .max()
            .unwrap_or(1)
            .max(1);
        Self {
            states: [
                critic.new_state(),
                critic.new_state(),
                critic.new_state(),
                critic.new_state(),
            ],
            logits: vec![0.0; max_act],
        }
    }
}

#[inline]
fn extract_approve_and_margin(head_kind: HeadKind, logits: &[f32]) -> (f32, f32) {
    if logits.is_empty() {
        return (1.0, 1.0);
    }
    match head_kind {
        HeadKind::BinarySigmoid => {
            let p = sigmoid(logits[0]);
            (p, (2.0 * p - 1.0).abs())
        }
        HeadKind::Discrete => {
            if logits.len() == 1 {
                let p = sigmoid(logits[0]);
                (p, (2.0 * p - 1.0).abs())
            } else {
                let (top_idx, top_p, margin) = softmax_top2_margin(logits);
                // For 2-class [reject, approve] heads, compute exact P(class 1); for N>2 heads,
                // use the top-1 softmax probability as approval confidence.
                let approve_p = if logits.len() == 2 {
                    let max_v = logits[0].max(logits[1]);
                    let e0 = fast_exp_neg_accurate((max_v - logits[0]).max(0.0));
                    let e1 = fast_exp_neg_accurate((max_v - logits[1]).max(0.0));
                    let sum = e0 + e1;
                    if sum > 0.0 && sum.is_finite() {
                        e1 / sum
                    } else {
                        0.5
                    }
                } else {
                    let _ = top_idx;
                    top_p
                };
                (approve_p, margin)
            }
        }
        HeadKind::Continuous => {
            let p = sigmoid(logits[0]);
            (p, (2.0 * p - 1.0).abs())
        }
        HeadKind::Listwise => {
            let (_, top_p, margin) = softmax_top2_margin(logits);
            (top_p, margin)
        }
    }
}

/// Zero-allocation Best-of-K world-model / critic lookahead (`K <= 16`).
///
/// For each candidate in `candidates[..K]`:
/// 1. Copies `base_state` into `scratch.state` in-place (`0` allocations; `base_state` is untouched).
/// 2. Advances `critic.step_trunk(candidate.obs, &mut scratch.state)`.
/// 3. Reads `critic.value(&scratch.state)` (if present) and head 0's `(approve_prob, margin)`.
/// 4. Applies optional `gate: Option<&SelfQaGate>` (`approved = true` when `gate` is `None`).
/// 5. Insertion-sorts all `K` scores descending (approved first, then higher `value`) and returns
///    the winning candidate + full ranked table on the stack.
#[must_use]
pub fn best_of_k_lookahead(
    critic: &MultiHeadPolicy,
    base_state: &MinGruState,
    candidates: &[LookaheadCandidate<'_>],
    gate: Option<&SelfQaGate>,
    scratch: &mut LookaheadScratch,
) -> LookaheadResult {
    let mut result = LookaheadResult::default();
    let k = candidates.len().min(MAX_LOOKAHEAD_CANDIDATES);
    if k == 0 {
        return result;
    }

    let score_state = |idx: usize,
                       cand_id: u32,
                       st: &MinGruState,
                       logits_buf: &mut [f32],
                       approved_count: &mut u8|
     -> LookaheadScore {
        let (approve_prob, margin) = if let Some(h0) = critic.heads.first() {
            let n = h0.num_actions.min(logits_buf.len());
            let buf = &mut logits_buf[..n];
            critic.head_logits(0, st, buf);
            extract_approve_and_margin(h0.kind, buf)
        } else {
            (1.0, 1.0)
        };

        let raw_val = if !critic.value_w.is_empty() {
            critic.value(st)
        } else if let Some(h0) = critic.heads.first() {
            if h0.kind == HeadKind::Continuous && !logits_buf.is_empty() {
                logits_buf[0]
            } else {
                approve_prob
            }
        } else {
            approve_prob
        };
        let value = if raw_val.is_finite() {
            raw_val
        } else {
            f32::NEG_INFINITY
        };

        let verdict = match gate {
            Some(g) => g.evaluate(value, approve_prob, margin),
            None => CriticVerdict {
                approved: true,
                expected_value: value,
                risk_prob: (1.0 - approve_prob).clamp(0.0, 1.0),
                margin,
            },
        };
        if verdict.approved {
            *approved_count = approved_count.saturating_add(1);
        }

        LookaheadScore {
            candidate_id: cand_id,
            index: idx as u8,
            value: verdict.expected_value,
            approve_prob: (1.0 - verdict.risk_prob).clamp(0.0, 1.0),
            risk_prob: verdict.risk_prob,
            margin: verdict.margin,
            approved: verdict.approved,
        }
    };

    let mut approved_count = 0u8;
    let mut idx = 0usize;
    while idx + 4 <= k {
        let [s0, s1, s2, s3] = &mut scratch.states;
        s0.copy_from(base_state);
        s1.copy_from(base_state);
        s2.copy_from(base_state);
        s3.copy_from(base_state);
        critic.step_trunk_batch4(
            [
                candidates[idx].obs,
                candidates[idx + 1].obs,
                candidates[idx + 2].obs,
                candidates[idx + 3].obs,
            ],
            [s0, s1, s2, s3],
        );
        for (di, st) in scratch.states.iter().enumerate() {
            result.scores[idx + di] = score_state(
                idx + di,
                candidates[idx + di].candidate_id,
                st,
                &mut scratch.logits,
                &mut approved_count,
            );
        }
        idx += 4;
    }
    while idx < k {
        scratch.states[0].copy_from(base_state);
        critic.step_trunk(candidates[idx].obs, &mut scratch.states[0]);
        result.scores[idx] = score_state(
            idx,
            candidates[idx].candidate_id,
            &scratch.states[0],
            &mut scratch.logits,
            &mut approved_count,
        );
        idx += 1;
    }

    // Insertion sort `scores[..k]` descending: approved first, then higher `value`, then higher `approve_prob`.
    for i in 1..k {
        let cur = result.scores[i];
        let mut j = i;
        while j > 0 && lookahead_ranks_before(&cur, &result.scores[j - 1]) {
            result.scores[j] = result.scores[j - 1];
            j -= 1;
        }
        result.scores[j] = cur;
    }

    result.total_evaluated = k as u8;
    result.approved_count = approved_count;
    if result.scores[0].approved {
        result.best_index = Some(result.scores[0].index);
        result.best_candidate_id = Some(result.scores[0].candidate_id);
        result.best_score = result.scores[0].value;
    }
    result
}

/// Zero-allocation Best-of-K world-model / critic lookahead (`K <= 16`) with a custom multi-head
/// scoring hook (`score_fn(critic, stepped_state, candidate) -> (expected_value, approve_prob)`).
///
/// Runs candidates in 4-way batches via [`MultiHeadPolicy::step_trunk_batch4`] without ever
/// mutating `base_state`, letting multi-head world models combine multiple heads (e.g.
/// `pred_apv_pct` + `pred_approve` + candidate prior) directly inside the `0`-alloc pass.
#[must_use]
pub fn best_of_k_lookahead_with<F>(
    critic: &MultiHeadPolicy,
    base_state: &MinGruState,
    candidates: &[LookaheadCandidate<'_>],
    gate: Option<&SelfQaGate>,
    scratch: &mut LookaheadScratch,
    mut score_fn: F,
) -> LookaheadResult
where
    F: FnMut(&MultiHeadPolicy, &MinGruState, &LookaheadCandidate<'_>) -> (f32, f32),
{
    let mut result = LookaheadResult::default();
    let k = candidates.len().min(MAX_LOOKAHEAD_CANDIDATES);
    if k == 0 {
        return result;
    }

    let mut eval_one = |idx: usize,
                        cand: &LookaheadCandidate<'_>,
                        st: &MinGruState,
                        approved_count: &mut u8|
     -> LookaheadScore {
        let (raw_val, raw_approve) = score_fn(critic, st, cand);
        let value = if raw_val.is_finite() {
            raw_val
        } else {
            f32::NEG_INFINITY
        };
        let approve_prob = if raw_approve.is_finite() {
            raw_approve.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let margin = (2.0 * approve_prob - 1.0).abs();

        let verdict = match gate {
            Some(g) => g.evaluate(value, approve_prob, margin),
            None => CriticVerdict {
                approved: true,
                expected_value: value,
                risk_prob: (1.0 - approve_prob).clamp(0.0, 1.0),
                margin,
            },
        };
        if verdict.approved {
            *approved_count = approved_count.saturating_add(1);
        }

        LookaheadScore {
            candidate_id: cand.candidate_id,
            index: idx as u8,
            value: verdict.expected_value,
            approve_prob: (1.0 - verdict.risk_prob).clamp(0.0, 1.0),
            risk_prob: verdict.risk_prob,
            margin: verdict.margin,
            approved: verdict.approved,
        }
    };

    let mut approved_count = 0u8;
    let mut idx = 0usize;
    while idx + 4 <= k {
        let [s0, s1, s2, s3] = &mut scratch.states;
        s0.copy_from(base_state);
        s1.copy_from(base_state);
        s2.copy_from(base_state);
        s3.copy_from(base_state);
        critic.step_trunk_batch4(
            [
                candidates[idx].obs,
                candidates[idx + 1].obs,
                candidates[idx + 2].obs,
                candidates[idx + 3].obs,
            ],
            [s0, s1, s2, s3],
        );
        for (di, st) in scratch.states.iter().enumerate() {
            result.scores[idx + di] =
                eval_one(idx + di, &candidates[idx + di], st, &mut approved_count);
        }
        idx += 4;
    }
    while idx < k {
        scratch.states[0].copy_from(base_state);
        critic.step_trunk(candidates[idx].obs, &mut scratch.states[0]);
        result.scores[idx] = eval_one(
            idx,
            &candidates[idx],
            &scratch.states[0],
            &mut approved_count,
        );
        idx += 1;
    }

    // Insertion sort `scores[..k]` descending: approved first, then higher `value`, then higher `approve_prob`.
    for i in 1..k {
        let cur = result.scores[i];
        let mut j = i;
        while j > 0 && lookahead_ranks_before(&cur, &result.scores[j - 1]) {
            result.scores[j] = result.scores[j - 1];
            j -= 1;
        }
        result.scores[j] = cur;
    }

    result.total_evaluated = k as u8;
    result.approved_count = approved_count;
    if result.scores[0].approved {
        result.best_index = Some(result.scores[0].index);
        result.best_candidate_id = Some(result.scores[0].candidate_id);
        result.best_score = result.scores[0].value;
    }
    result
}

#[inline]
fn lookahead_ranks_before(a: &LookaheadScore, b: &LookaheadScore) -> bool {
    if a.approved != b.approved {
        return a.approved;
    }
    if a.value != b.value {
        return a.value > b.value;
    }
    a.approve_prob > b.approve_prob
}
