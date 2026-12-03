//! Architecture-agnostic `RuntimePolicy` & First-Class Test-Time Compute (`ComputeBudget`) (`v0.9.0`).
//!
//! Bitter-Lesson runtime abstraction: business verticals bind to [`RuntimePolicy`] +
//! [`RuntimeState`] + [`ComputeBudget`] instead of hard-wiring a specific neural architecture.
//! Upgrading a vertical from a 64-hidden `MinGRU` (`WRL6`) to a looped `Q8 SetTransformer`
//! (`WST1`) becomes a zero-downtime champion swap with **0 heap allocations** on inference.

use crate::meta::PolicyMetadata;
use crate::multihead::{MultiHeadPolicy, POLICY_V6_MAGIC};
use crate::policy::{MinGruPolicy, MinGruState, PolicyError};
use crate::quant::{QuantizedSetTransformer, QuantizedSetTransformerScratch};
use crate::transformer::{SetTransformer, SetTransformerScratch, SET_TRANSFORMER_MAGIC};
use crate::ttc::{softmax_top2_margin, LoopedStepConfig, LoopedStepReport};

/// First-class Test-Time Compute (TTC) scaling budget (`0` allocations).
///
/// Controls both recurrent / universal-transformer refinement depth (`loops`) and
/// optional Best-of-K critic lookahead (`best_of_k`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ComputeBudget {
    /// Adaptive or fixed internal refinement depth (`1..=4`).
    pub loops: LoopedStepConfig,
    /// Optional Best-of-K lookahead width (`1` = direct greedy step, `2..=16` = critic lookahead).
    pub best_of_k: u8,
}

impl Default for ComputeBudget {
    #[inline]
    fn default() -> Self {
        Self::fast()
    }
}

impl ComputeBudget {
    /// Single-tick, zero-overhead budget (`loops = 1`, `best_of_k = 1`).
    #[inline]
    #[must_use]
    pub const fn fast() -> Self {
        Self {
            loops: LoopedStepConfig::fixed(1),
            best_of_k: 1,
        }
    }

    /// Fixed-depth looped refinement budget (`loops` clamped to `1..=8`).
    #[inline]
    #[must_use]
    pub const fn looped(loops: u8) -> Self {
        Self {
            loops: LoopedStepConfig::fixed(loops),
            best_of_k: 1,
        }
    }

    /// Adaptive early-exit looped refinement budget (`min_loops..=max_loops`).
    #[inline]
    #[must_use]
    pub const fn adaptive(min_loops: u8, max_loops: u8, margin_threshold: f32) -> Self {
        Self {
            loops: LoopedStepConfig::new(min_loops, max_loops, margin_threshold),
            best_of_k: 1,
        }
    }

    /// Set Best-of-K critic lookahead width (`1..=16`).
    #[inline]
    #[must_use]
    pub const fn with_best_of_k(mut self, k: u8) -> Self {
        self.best_of_k = if k < 1 {
            1
        } else if k > 16 {
            16
        } else {
            k
        };
        self
    }

    /// Restrict early-exit margin calculation on flat `MultiDiscrete` policies to `&logits[..len]`.
    #[inline]
    #[must_use]
    pub const fn with_primary_head_len(mut self, len: usize) -> Self {
        self.loops = self.loops.with_primary_head_len(len);
        self
    }
}

/// Architecture-agnostic reusable inference state (`0` heap allocations after creation).
#[derive(Debug, Clone)]
pub enum RuntimeState {
    Recurrent(MinGruState),
    SetF32(SetTransformerScratch),
    SetQ8(QuantizedSetTransformerScratch),
}

impl RuntimeState {
    /// Reset recurrent hidden state (no-op for stateless set transformers; `0` allocs).
    #[inline]
    pub fn reset(&mut self) {
        if let Self::Recurrent(st) = self {
            st.reset();
        }
    }
}

/// Architecture-agnostic verified policy runtime supporting recurrent (`WRL6`, `.bin`) and
/// relational (`WST1` `f32` & `Q8` `SetTransformer`) champions behind one uniform interface.
#[derive(Debug, Clone)]
pub enum RuntimePolicy {
    MultiHead(MultiHeadPolicy),
    MinGru(MinGruPolicy),
    SetTransformer(SetTransformer),
    QuantizedSetTransformer(QuantizedSetTransformer),
}

impl RuntimePolicy {
    /// Auto-detect and strictly verify a binary champion (`WRL6`, `WST1`, or `.bin`) carrying
    /// a `WMD1` metadata footer.
    ///
    /// If `quantize_set_transformer` is `true` and the payload is `WST1`, automatically
    /// quantizes weights to per-row symmetric `Q8` (`~4x` smaller, SIMD `sdot` inference).
    pub fn from_bytes_verified(
        bytes: &[u8],
        expected_schema_hash: u64,
        expected_in_dim: usize,
        quantize_set_transformer: bool,
    ) -> Result<(Self, PolicyMetadata), PolicyError> {
        let (payload, meta) = PolicyMetadata::strip_from(bytes).ok_or_else(|| {
            PolicyError::InvalidShape(
                "RuntimePolicy refuses checkpoint without WMD1 metadata footer".into(),
            )
        })?;
        if expected_schema_hash != 0 && meta.schema_hash != expected_schema_hash {
            return Err(PolicyError::InvalidShape(format!(
                "RuntimePolicy schema_hash mismatch: checkpoint=0x{:016x}, expected=0x{:016x}",
                meta.schema_hash, expected_schema_hash
            )));
        }
        let policy = if payload.len() >= 4 && payload[0..4] == SET_TRANSFORMER_MAGIC {
            let st = SetTransformer::from_bytes(payload)?;
            if quantize_set_transformer {
                Self::QuantizedSetTransformer(st.quantize_q8())
            } else {
                Self::SetTransformer(st)
            }
        } else if payload.len() >= 4 && payload[0..4] == POLICY_V6_MAGIC {
            Self::MultiHead(MultiHeadPolicy::from_bytes(payload)?)
        } else {
            Self::MinGru(MinGruPolicy::from_bin_bytes(
                payload,
                meta.obs_dim as usize,
                meta.hidden_size as usize,
                meta.num_layers as usize,
                meta.num_actions as usize,
            )?)
        };
        if expected_in_dim != 0 && policy.input_dim() != expected_in_dim {
            return Err(PolicyError::InvalidShape(format!(
                "RuntimePolicy input_dim mismatch: checkpoint={}, expected={expected_in_dim}",
                policy.input_dim()
            )));
        }
        Ok((policy, meta))
    }

    /// Architecture family label (`"wrl6_multihead"`, `"mingru"`, `"wst1_f32"`, `"wst1_q8"`).
    #[inline]
    #[must_use]
    pub const fn arch_name(&self) -> &'static str {
        match self {
            Self::MultiHead(_) => "wrl6_multihead",
            Self::MinGru(_) => "mingru",
            Self::SetTransformer(_) => "wst1_f32",
            Self::QuantizedSetTransformer(_) => "wst1_q8",
        }
    }

    /// Expected per-step or per-entity input width.
    #[inline]
    #[must_use]
    pub fn input_dim(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.obs_dim,
            Self::MinGru(p) => p.obs_dim,
            Self::SetTransformer(p) => p.in_dim,
            Self::QuantizedSetTransformer(p) => p.in_dim,
        }
    }

    /// Primary output width (head 0 actions for `MultiHead`, `num_actions` for `MinGru`,
    /// `out_dim` per entity for `SetTransformer`).
    #[inline]
    #[must_use]
    pub fn output_dim(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.heads.first().map_or(0, |h| h.num_actions),
            Self::MinGru(p) => p.num_actions,
            Self::SetTransformer(p) => p.out_dim,
            Self::QuantizedSetTransformer(p) => p.out_dim,
        }
    }

    /// Allocate a reusable [`RuntimeState`] sized for up to `max_entities` (ignored for recurrent
    /// policies; `>= 1` for set transformers).
    #[must_use]
    pub fn new_state(&self, max_entities: usize) -> RuntimeState {
        let cap = max_entities.max(1);
        match self {
            Self::MultiHead(p) => RuntimeState::Recurrent(p.new_state()),
            Self::MinGru(p) => RuntimeState::Recurrent(p.new_state()),
            Self::SetTransformer(p) => RuntimeState::SetF32(p.new_scratch(cap)),
            Self::QuantizedSetTransformer(p) => RuntimeState::SetQ8(p.new_scratch(cap)),
        }
    }

    /// Architecture-agnostic single-vector step (`0` heap allocations).
    ///
    /// Writes primary head logits/outputs into `logits_out[..output_dim()]` and returns
    /// `(value_estimate, LoopedStepReport)` honoring `budget.loops`.
    pub fn step_vector(
        &self,
        obs: &[f32],
        state: &mut RuntimeState,
        budget: ComputeBudget,
        logits_out: &mut [f32],
    ) -> Result<(f32, LoopedStepReport), PolicyError> {
        let out_dim = self.output_dim();
        if logits_out.len() < out_dim {
            return Err(PolicyError::InvalidShape(format!(
                "logits_out len {} < output_dim {out_dim}",
                logits_out.len()
            )));
        }
        match (self, state) {
            (Self::MultiHead(p), RuntimeState::Recurrent(st)) => {
                let rep = p.step_looped(obs, st, budget.loops, &mut logits_out[..out_dim]);
                Ok((p.value(st), rep))
            }
            (Self::MinGru(p), RuntimeState::Recurrent(st)) => {
                let min_l = budget.loops.min_loops.clamp(1, 8);
                let max_l = budget.loops.max_loops.clamp(min_l, 8);
                let primary_len = budget
                    .loops
                    .primary_head_len
                    .map_or(out_dim, |n| n.min(out_dim).max(1));
                let mut val = 0.0f32;
                let mut initial_margin = 0.0f32;
                let mut final_margin = 0.0f32;
                let mut used = 0u8;
                for tick in 1..=max_l {
                    let (_act, v) = p.forward_step_with_value(obs, st, &mut logits_out[..out_dim]);
                    val = v;
                    let (_, _, margin) = softmax_top2_margin(&logits_out[..primary_len]);
                    if tick == 1 {
                        initial_margin = margin;
                    }
                    final_margin = margin;
                    used = tick;
                    if tick >= min_l && margin >= budget.loops.margin_threshold {
                        break;
                    }
                }
                Ok((
                    val,
                    LoopedStepReport {
                        loops_used: used,
                        initial_margin,
                        final_margin,
                    },
                ))
            }
            (Self::SetTransformer(p), RuntimeState::SetF32(sc)) => {
                let loops = budget.loops.max_loops.clamp(1, 4);
                p.forward_looped_into(obs, 1, loops, sc, &mut logits_out[..out_dim])?;
                let (_, _, margin) = softmax_top2_margin(&logits_out[..out_dim]);
                Ok((
                    logits_out[0],
                    LoopedStepReport {
                        loops_used: loops,
                        initial_margin: margin,
                        final_margin: margin,
                    },
                ))
            }
            (Self::QuantizedSetTransformer(p), RuntimeState::SetQ8(sc)) => {
                let loops = budget.loops.max_loops.clamp(1, 4);
                p.forward_looped_into(obs, 1, loops, sc, &mut logits_out[..out_dim])?;
                let (_, _, margin) = softmax_top2_margin(&logits_out[..out_dim]);
                Ok((
                    logits_out[0],
                    LoopedStepReport {
                        loops_used: loops,
                        initial_margin: margin,
                        final_margin: margin,
                    },
                ))
            }
            _ => Err(PolicyError::InvalidShape(
                "RuntimeState variant does not match RuntimePolicy architecture".into(),
            )),
        }
    }

    /// Architecture-agnostic variable-length entity-set scoring (`0` heap allocations).
    ///
    /// - For `SetTransformer` / `QuantizedSetTransformer`: runs full multi-head self-attention
    ///   across all `n_entities` with `budget.loops.max_loops` refinement passes.
    /// - For `MultiHead` / `MinGru`: scores each entity row independently (resetting state per
    ///   entity) so callers can seamlessly upgrade from recurrent to set-attention champions.
    pub fn score_entities(
        &self,
        entities: &[f32],
        n_entities: usize,
        state: &mut RuntimeState,
        budget: ComputeBudget,
        scores_out: &mut [f32],
    ) -> Result<(), PolicyError> {
        let in_dim = self.input_dim();
        let out_dim = self.output_dim();
        if n_entities == 0 {
            return Ok(());
        }
        if entities.len() < n_entities * in_dim {
            return Err(PolicyError::InvalidShape(format!(
                "entities len {} < n_entities*in_dim ({})",
                entities.len(),
                n_entities * in_dim
            )));
        }
        if scores_out.len() < n_entities * out_dim {
            return Err(PolicyError::InvalidShape(format!(
                "scores_out len {} < n_entities*out_dim ({})",
                scores_out.len(),
                n_entities * out_dim
            )));
        }
        match (self, state) {
            (Self::SetTransformer(p), RuntimeState::SetF32(sc)) => {
                p.forward_looped_into(entities, n_entities, budget.loops.max_loops, sc, scores_out)
            }
            (Self::QuantizedSetTransformer(p), RuntimeState::SetQ8(sc)) => {
                p.forward_looped_into(entities, n_entities, budget.loops.max_loops, sc, scores_out)
            }
            (Self::MultiHead(p), RuntimeState::Recurrent(st)) => {
                for i in 0..n_entities {
                    st.reset();
                    let row = &entities[i * in_dim..(i + 1) * in_dim];
                    let out = &mut scores_out[i * out_dim..(i + 1) * out_dim];
                    let _ = p.step_looped(row, st, budget.loops, out);
                }
                Ok(())
            }
            (Self::MinGru(p), RuntimeState::Recurrent(st)) => {
                let loops = budget.loops.max_loops.clamp(1, 8);
                for i in 0..n_entities {
                    st.reset();
                    let row = &entities[i * in_dim..(i + 1) * in_dim];
                    let out = &mut scores_out[i * out_dim..(i + 1) * out_dim];
                    for _ in 0..loops {
                        let _ = p.forward_step_with_value(row, st, out);
                    }
                }
                Ok(())
            }
            _ => Err(PolicyError::InvalidShape(
                "RuntimeState variant does not match RuntimePolicy architecture".into(),
            )),
        }
    }

    /// Zero-allocation Best-of-K candidate search (`budget.best_of_k` capped to `1..=16`) over
    /// `n_candidates` row-major `[n_candidates * input_dim]` feature vectors.
    ///
    /// Returns `Ok(Some((best_idx, best_score)))` for the highest-scoring candidate (first output
    /// slot), or `Ok(None)` if `n_candidates == 0`.
    pub fn select_best_candidate(
        &self,
        candidates: &[f32],
        n_candidates: usize,
        state: &mut RuntimeState,
        budget: ComputeBudget,
    ) -> Result<Option<(usize, f32)>, PolicyError> {
        let k = n_candidates.min(usize::from(budget.best_of_k.clamp(1, 16)));
        if k == 0 {
            return Ok(None);
        }
        let out_dim = self.output_dim();
        if out_dim == 0 || out_dim > 16 {
            return Err(PolicyError::InvalidShape(format!(
                "select_best_candidate requires output_dim in 1..=16, got {out_dim}"
            )));
        }
        let mut scores_buf = [0.0f32; 16 * 16];
        self.score_entities(
            candidates,
            k,
            state,
            budget,
            &mut scores_buf[..k * out_dim],
        )?;
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..k {
            let s = scores_buf[i * out_dim];
            if s.is_finite() && s > best_score {
                best_score = s;
                best_idx = i;
            }
        }
        if best_score.is_finite() {
            Ok(Some((best_idx, best_score)))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::stamp_wmd1_footer;
    use crate::multihead::{DecisionHead, HeadKind};

    #[test]
    fn runtime_policy_swaps_wrl6_and_wst1_seamlessly() {
        // 1. WRL6 MultiHead champion
        let mh = MultiHeadPolicy {
            obs_dim: 8,
            hidden: 16,
            num_layers: 1,
            enc_w: vec![0.05; 16 * 8],
            enc_b: vec![0.0; 16],
            layers_interleaved: vec![0.02; 3 * 16 * 16],
            layers_bias: vec![0.0; 3 * 16],
            heads: vec![
                DecisionHead::with_kind("act", HeadKind::Discrete, 4, 16, vec![0.1; 4 * 16], vec![0.0; 4])
                    .unwrap(),
            ],
            value_w: vec![0.05; 16],
            value_b: 0.1,
        };
        let mut wrl6_bytes = mh.to_bytes();
        let meta = PolicyMetadata {
            schema_hash: 0x1234,
            obs_dim: 8,
            hidden_size: 16,
            num_layers: 1,
            num_actions: 4,
            ..PolicyMetadata::default()
        };
        stamp_wmd1_footer(&mut wrl6_bytes, meta).unwrap();

        let (pol1, m1) = RuntimePolicy::from_bytes_verified(&wrl6_bytes, 0x1234, 8, true).unwrap();
        assert_eq!(pol1.arch_name(), "wrl6_multihead");
        assert_eq!(m1.schema_hash, 0x1234);
        let mut st1 = pol1.new_state(4);
        let mut logits = [0.0f32; 4];
        let (_v, rep1) = pol1
            .step_vector(&[0.5; 8], &mut st1, ComputeBudget::looped(2), &mut logits)
            .unwrap();
        assert_eq!(rep1.loops_used, 2);

        // 2. WST1 Q8 SetTransformer champion (same caller code, zero rewrite!)
        let st = SetTransformer::new_deterministic(8, 16, 2, 32, 1, 4, 7).unwrap();
        let mut wst1_bytes = st.to_bytes();
        stamp_wmd1_footer(&mut wst1_bytes, meta).unwrap();

        let (pol2, _m2) = RuntimePolicy::from_bytes_verified(&wst1_bytes, 0x1234, 8, true).unwrap();
        assert_eq!(pol2.arch_name(), "wst1_q8");
        let mut st2 = pol2.new_state(4);
        let (_v2, rep2) = pol2
            .step_vector(&[0.5; 8], &mut st2, ComputeBudget::looped(2), &mut logits)
            .unwrap();
        assert_eq!(rep2.loops_used, 2);

        let mut scores = [0.0f32; 3 * 4];
        pol2.score_entities(&[0.25; 3 * 8], 3, &mut st2, ComputeBudget::looped(2), &mut scores)
            .unwrap();
        assert!(scores.iter().all(|v| v.is_finite()));
    }
}
