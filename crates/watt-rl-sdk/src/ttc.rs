//! Adaptive looped depth: [`LoopedStepConfig`] + [`LoopedStepReport`] (`1..=4` refinement
//! ticks reusing the same recurrent weights until the primary discrete head's softmax margin
//! exceeds `margin_threshold`), and [`softmax_top2_margin`]. `0` heap allocations.

use crate::policy::fast_exp_neg_accurate;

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
