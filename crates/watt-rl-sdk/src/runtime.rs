//! Architecture-agnostic `RuntimePolicy` & First-Class Test-Time Compute (`ComputeBudget`) (`v0.9.0`).
//!
//! Bitter-Lesson runtime abstraction: business verticals bind to [`RuntimePolicy`] +
//! [`RuntimeState`] + [`ComputeBudget`] instead of hard-wiring a specific neural architecture.
//! Upgrading a vertical from a 64-hidden `MinGRU` (`WRL6`) to a looped `Q8 SetTransformer`
//! (`WST1`) becomes a zero-downtime champion swap with **0 heap allocations** on inference.

use crate::deltanet::{DeltaNetPolicy, DeltaNetState};
use crate::meta::PolicyMetadata;
use crate::multihead::{HeadKind, MultiHeadPolicy, POLICY_V6_MAGIC};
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

/// `true` for a `watt-train` safetensors payload with `__metadata__.arch == "mingru"`.
fn is_mingru_safetensors(bytes: &[u8]) -> bool {
    bytes.get(8..).is_some_and(|b| b.first() == Some(&b'{'))
        && crate::deltanet::split_safetensors(bytes)
            .is_ok_and(|(p, _)| p.meta.get("arch").map(String::as_str) == Some("mingru"))
}

/// Architecture-agnostic reusable inference state (`0` heap allocations after creation).
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum RuntimeState {
    Recurrent(MinGruState),
    DeltaNet(DeltaNetState),
    SetF32(SetTransformerScratch),
    SetQ8(QuantizedSetTransformerScratch),
}

impl RuntimeState {
    /// Reset recurrent hidden state (no-op for stateless set transformers; `0` allocs).
    #[inline]
    pub fn reset(&mut self) {
        match self {
            Self::Recurrent(st) => st.reset(),
            Self::DeltaNet(st) => st.reset(),
            Self::SetF32(_) | Self::SetQ8(_) => {}
        }
    }
}

/// Architecture-agnostic verified policy runtime supporting recurrent (`WRL6`, `.bin`, `deltanet-safetensors`)
/// and relational (`WST1` `f32` & `Q8` `SetTransformer`) champions behind one uniform interface.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum RuntimePolicy {
    MultiHead(MultiHeadPolicy),
    MinGru(MinGruPolicy),
    DeltaNet(DeltaNetPolicy),
    SetTransformer(SetTransformer),
    QuantizedSetTransformer(QuantizedSetTransformer),
}

impl RuntimePolicy {
    /// Auto-detect and strictly verify a binary champion (`WRL6`, `WST1`, `deltanet-safetensors`,
    /// or `.bin`).
    ///
    /// - `WRL6`, `WST1`, and `.bin` checkpoints require a `WMD1` metadata footer.
    /// - `deltanet-safetensors` checkpoints work both with a `WMD1` footer AND as raw `watt-train`
    ///   SafeTensors files (validating `__metadata__.schema_hash` when present and always enforcing
    ///   `expected_in_dim`).
    /// - If `quantize_set_transformer` is `true` and the payload is `WST1`, automatically
    ///   quantizes weights to per-row symmetric `Q8` (`~4x` smaller, SIMD `sdot` inference).
    pub fn from_bytes_verified(
        bytes: &[u8],
        expected_schema_hash: u64,
        expected_in_dim: usize,
        quantize_set_transformer: bool,
    ) -> Result<(Self, PolicyMetadata), PolicyError> {
        let (policy, meta) = if let Some((payload, meta)) = PolicyMetadata::strip_from(bytes) {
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
            } else if is_mingru_safetensors(payload) {
                Self::MultiHead(MultiHeadPolicy::from_safetensors_bytes(payload)?)
            } else if DeltaNetPolicy::looks_like_safetensors(payload) {
                Self::DeltaNet(DeltaNetPolicy::from_safetensors_bytes(payload)?)
            } else {
                Self::MinGru(MinGruPolicy::from_bin_bytes(
                    payload,
                    meta.obs_dim as usize,
                    meta.hidden_size as usize,
                    meta.num_layers as usize,
                    meta.num_actions as usize,
                )?)
            };
            (policy, meta)
        } else if is_mingru_safetensors(bytes) {
            let mh = MultiHeadPolicy::from_safetensors_bytes(bytes)?;
            let sh = MultiHeadPolicy::safetensors_schema_hash(bytes);
            if expected_schema_hash != 0 && sh != 0 && sh != expected_schema_hash {
                return Err(PolicyError::InvalidShape(format!(
                    "RuntimePolicy MinGRU schema_hash mismatch: checkpoint=0x{sh:016x}, expected=0x{expected_schema_hash:016x}"
                )));
            }
            let meta = PolicyMetadata {
                schema_hash: if sh != 0 { sh } else { expected_schema_hash },
                obs_dim: mh.obs_dim as u32,
                hidden_size: mh.hidden as u32,
                num_layers: mh.num_layers as u16,
                num_actions: mh.heads.first().map_or(0, |h| h.num_actions as u16),
                ..PolicyMetadata::default()
            };
            (Self::MultiHead(mh), meta)
        } else if DeltaNetPolicy::looks_like_safetensors(bytes) {
            let dn = DeltaNetPolicy::from_safetensors_bytes(bytes)?;
            if expected_schema_hash != 0
                && dn.schema_hash != 0
                && dn.schema_hash != expected_schema_hash
            {
                return Err(PolicyError::InvalidShape(format!(
                    "RuntimePolicy DeltaNet schema_hash mismatch: checkpoint=0x{:016x}, expected=0x{:016x}",
                    dn.schema_hash, expected_schema_hash
                )));
            }
            let meta = PolicyMetadata {
                schema_hash: if dn.schema_hash != 0 {
                    dn.schema_hash
                } else {
                    expected_schema_hash
                },
                obs_dim: dn.obs_dim as u32,
                hidden_size: dn.hidden as u32,
                num_layers: dn.num_layers as u16,
                num_actions: dn.heads.first().map_or(0, |h| h.num_actions as u16),
                ..PolicyMetadata::default()
            };
            (Self::DeltaNet(dn), meta)
        } else {
            return Err(PolicyError::InvalidShape(
                "RuntimePolicy refuses checkpoint without WMD1 metadata footer".into(),
            ));
        };
        if expected_in_dim != 0 && policy.input_dim() != expected_in_dim {
            return Err(PolicyError::InvalidShape(format!(
                "RuntimePolicy input_dim mismatch: checkpoint={}, expected={expected_in_dim}",
                policy.input_dim()
            )));
        }
        Ok((policy, meta))
    }

    /// Test-time adaptation by replay (`v0.9.6`): advance `state` through recent observations
    /// so a fresh or restarted state carries recent context (DeltaNet fast weights `S`, MinGRU
    /// `h`). Stateless set transformers are skipped. Observations whose width differs from
    /// [`Self::input_dim`] are skipped. Returns the number of steps replayed (`0` allocations).
    pub fn warmup<'a, I>(&self, state: &mut RuntimeState, recent: I) -> usize
    where
        I: IntoIterator<Item = &'a [f32]>,
    {
        let dim = self.input_dim();
        let mut n = 0usize;
        for obs in recent {
            if obs.len() != dim {
                continue;
            }
            match (self, &mut *state) {
                (Self::MultiHead(p), RuntimeState::Recurrent(st)) => p.step_trunk(obs, st),
                (Self::MinGru(p), RuntimeState::Recurrent(st)) => {
                    let _ = p.forward_step(obs, st);
                }
                (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => p.step_trunk(obs, st),
                _ => return n,
            }
            n += 1;
        }
        n
    }

    /// Architecture family label (`"wrl6_multihead"`, `"mingru"`, `"deltanet"`, `"wst1_f32"`, `"wst1_q8"`).
    #[inline]
    #[must_use]
    pub const fn arch_name(&self) -> &'static str {
        match self {
            Self::MultiHead(_) => "wrl6_multihead",
            Self::MinGru(_) => "mingru",
            Self::DeltaNet(_) => "deltanet",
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
            Self::DeltaNet(p) => p.obs_dim,
            Self::SetTransformer(p) => p.in_dim,
            Self::QuantizedSetTransformer(p) => p.in_dim,
        }
    }

    /// Primary output width (head 0 actions for `MultiHead`/`DeltaNet`, `num_actions` for `MinGru`,
    /// `out_dim` per entity for `SetTransformer`).
    #[inline]
    #[must_use]
    pub fn output_dim(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.heads.first().map_or(0, |h| h.num_actions),
            Self::MinGru(p) => p.num_actions,
            Self::DeltaNet(p) => p.heads.first().map_or(0, |h| h.num_actions),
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
            Self::DeltaNet(p) => RuntimeState::DeltaNet(p.new_state()),
            Self::SetTransformer(p) => RuntimeState::SetF32(p.new_scratch(cap)),
            Self::QuantizedSetTransformer(p) => RuntimeState::SetQ8(p.new_scratch(cap)),
        }
    }

    /// Number of output heads exposed by this policy (`heads.len()` for `MultiHead`/`DeltaNet`, `1` otherwise).
    #[inline]
    #[must_use]
    pub fn num_heads(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.heads.len(),
            Self::DeltaNet(p) => p.heads.len(),
            Self::MinGru(_) | Self::SetTransformer(_) | Self::QuantizedSetTransformer(_) => 1,
        }
    }

    /// Output width for a specific head (`head_idx == 0` matches [`Self::output_dim`]).
    #[inline]
    #[must_use]
    pub fn head_output_dim(&self, head_idx: usize) -> Option<usize> {
        match self {
            Self::MultiHead(p) => p.heads.get(head_idx).map(|h| h.num_actions),
            Self::DeltaNet(p) => p.heads.get(head_idx).map(|h| h.num_actions),
            Self::MinGru(p) => (head_idx == 0).then_some(p.num_actions),
            Self::SetTransformer(p) => (head_idx == 0).then_some(p.out_dim),
            Self::QuantizedSetTransformer(p) => (head_idx == 0).then_some(p.out_dim),
        }
    }

    /// Project logits/outputs for `head_idx` from the current recurrent `state` without advancing
    /// the trunk (`0` heap allocations).
    ///
    /// Useful after a single [`Self::step_vector`] call when a multi-head evaluator needs to read
    /// `head_idx > 0` without re-stepping the shared trunk or matching `RuntimePolicy::MultiHead`
    /// / `RuntimePolicy::DeltaNet`.
    pub fn head_logits(
        &self,
        head_idx: usize,
        state: &RuntimeState,
        logits_out: &mut [f32],
    ) -> Result<usize, PolicyError> {
        match (self, state) {
            (Self::MultiHead(p), RuntimeState::Recurrent(st)) => {
                let Some(head) = p.heads.get(head_idx) else {
                    return Err(PolicyError::InvalidShape(format!(
                        "head_idx {head_idx} out of range (num_heads={})",
                        p.heads.len()
                    )));
                };
                let dim = head.num_actions;
                if logits_out.len() < dim {
                    return Err(PolicyError::InvalidShape(format!(
                        "logits_out len {} < head {head_idx} dim {dim}",
                        logits_out.len()
                    )));
                }
                p.head_logits(head_idx, st, &mut logits_out[..dim]);
                Ok(dim)
            }
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => {
                let Some(head) = p.heads.get(head_idx) else {
                    return Err(PolicyError::InvalidShape(format!(
                        "head_idx {head_idx} out of range (num_heads={})",
                        p.heads.len()
                    )));
                };
                let dim = head.num_actions;
                if logits_out.len() < dim {
                    return Err(PolicyError::InvalidShape(format!(
                        "logits_out len {} < head {head_idx} dim {dim}",
                        logits_out.len()
                    )));
                }
                p.head_logits(head_idx, st, &mut logits_out[..dim]);
                Ok(dim)
            }
            _ => Err(PolicyError::InvalidShape(format!(
                "head_logits requires MultiHead/DeltaNet + matching state (got {})",
                self.arch_name()
            ))),
        }
    }

    /// `true` when the checkpoint carries universal event-token embeddings
    /// ([`crate::events`]); its inputs then need [`Self::step_event`].
    #[must_use]
    pub const fn has_event_tokens(&self) -> bool {
        match self {
            Self::DeltaNet(p) => p.event.is_some(),
            Self::MultiHead(p) => p.event.is_some(),
            _ => false,
        }
    }

    /// Advance `state` by one event and call `f(head_idx, head_output)` for every head
    /// (`scratch` must hold the widest head). Uses the event-token terms when the checkpoint
    /// has them, else the plain [`Self::step_vector`] path (honoring `budget`). Returns the
    /// value estimate. `0` heap allocations.
    ///
    /// # Errors
    /// A state of the wrong architecture or a too-small `scratch`.
    pub fn step_event<F: FnMut(usize, &[f32])>(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut RuntimeState,
        budget: ComputeBudget,
        scratch: &mut [f32],
        mut f: F,
    ) -> Result<f32, PolicyError> {
        let value = match (self, &mut *state) {
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) if p.event.is_some() => {
                p.step_event(obs, ev, st);
                p.value(st)
            }
            (Self::MultiHead(p), RuntimeState::Recurrent(st))
                if p.event.is_some() || p.loops > 1 =>
            {
                p.step_event(obs, ev, st);
                p.value(st)
            }
            _ => self.step_vector(obs, state, budget, scratch)?.0,
        };
        let heads = self.num_heads();
        if heads == 1 && !matches!(self, Self::MultiHead(_) | Self::DeltaNet(_)) {
            let dim = self.output_dim().min(scratch.len());
            f(0, &scratch[..dim]);
            return Ok(value);
        }
        for h in 0..heads {
            let dim = self.head_logits(h, state, scratch)?;
            f(h, &scratch[..dim]);
        }
        Ok(value)
    }

    /// Architecture-agnostic single-vector step with an explicit Per-Layer Lookup Embedding ID
    /// (`ple_id`, e.g. `tenant_id`) for `DeltaNet` policies (`0` heap allocations).
    ///
    /// For non-`DeltaNet` architectures, ignores `ple_id` and delegates directly to
    /// [`Self::step_vector`].
    pub fn step_vector_with_ple(
        &self,
        obs: &[f32],
        ple_id: usize,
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
        if let (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) = (self, &mut *state) {
            let rep =
                p.step_looped_with_ple(obs, ple_id, st, budget.loops, &mut logits_out[..out_dim]);
            return Ok((p.value(st), rep));
        }
        self.step_vector(obs, state, budget, logits_out)
    }

    /// Architecture-agnostic single-vector step (`0` heap allocations).
    ///
    /// Writes primary head (`head_idx = 0`) logits/outputs into `logits_out[..output_dim()]` and
    /// returns `(value_estimate, LoopedStepReport)` honoring `budget.loops`. Works for discrete,
    /// binary-sigmoid, and pure-continuous head-0 policies alike.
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
                // `step_looped` only projects the first discrete head with `num_actions >= 2`;
                // for pure-continuous, binary-sigmoid, or 1-action head-0 policies, project head 0 explicitly.
                if let Some(h0) = p.heads.first() {
                    if h0.kind != HeadKind::Discrete || h0.num_actions < 2 {
                        p.head_logits(0, st, &mut logits_out[..out_dim]);
                    }
                }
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
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => {
                let rep = p.step_looped(obs, st, budget.loops, &mut logits_out[..out_dim]);
                Ok((p.value(st), rep))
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

    /// Architecture-agnostic single-vector step targeting a specific head `head_idx` (`0` heap
    /// allocations).
    ///
    /// - For `head_idx == 0`, behaves identically to [`Self::step_vector`] across all architectures.
    /// - For `head_idx > 0` on `MultiHead`, advances the shared trunk honoring `budget.loops` and
    ///   projects head `head_idx` into `logits_out[..head_dim]`.
    pub fn step_head(
        &self,
        head_idx: usize,
        obs: &[f32],
        state: &mut RuntimeState,
        budget: ComputeBudget,
        logits_out: &mut [f32],
    ) -> Result<(f32, LoopedStepReport), PolicyError> {
        if head_idx == 0 {
            return self.step_vector(obs, state, budget, logits_out);
        }
        match (self, state) {
            (Self::MultiHead(p), RuntimeState::Recurrent(st)) => {
                let Some(head) = p.heads.get(head_idx) else {
                    return Err(PolicyError::InvalidShape(format!(
                        "head_idx {head_idx} out of range (num_heads={})",
                        p.heads.len()
                    )));
                };
                let head_dim = head.num_actions;
                if logits_out.len() < head_dim {
                    return Err(PolicyError::InvalidShape(format!(
                        "logits_out len {} < head {head_idx} dim {head_dim}",
                        logits_out.len()
                    )));
                }
                let primary_dim = p
                    .heads
                    .iter()
                    .find(|h| h.kind == HeadKind::Discrete && h.num_actions >= 2)
                    .map_or(0, |h| h.num_actions);
                let mut stack_scratch = [0.0f32; 64];
                let rep = if primary_dim > 0 && primary_dim <= stack_scratch.len() {
                    p.step_looped(obs, st, budget.loops, &mut stack_scratch[..primary_dim])
                } else if primary_dim > 0 && logits_out.len() >= primary_dim {
                    p.step_looped(obs, st, budget.loops, &mut logits_out[..primary_dim])
                } else {
                    p.step_looped(obs, st, budget.loops, &mut [])
                };
                p.head_logits(head_idx, st, &mut logits_out[..head_dim]);
                Ok((p.value(st), rep))
            }
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => {
                let Some(head) = p.heads.get(head_idx) else {
                    return Err(PolicyError::InvalidShape(format!(
                        "head_idx {head_idx} out of range (num_heads={})",
                        p.heads.len()
                    )));
                };
                let head_dim = head.num_actions;
                if logits_out.len() < head_dim {
                    return Err(PolicyError::InvalidShape(format!(
                        "logits_out len {} < head {head_idx} dim {head_dim}",
                        logits_out.len()
                    )));
                }
                let primary_dim = p.heads.first().map_or(0, |h| h.num_actions);
                let mut stack_scratch = [0.0f32; 64];
                let rep = if primary_dim > 0 && primary_dim <= stack_scratch.len() {
                    p.step_looped(obs, st, budget.loops, &mut stack_scratch[..primary_dim])
                } else if primary_dim > 0 && logits_out.len() >= primary_dim {
                    p.step_looped(obs, st, budget.loops, &mut logits_out[..primary_dim])
                } else {
                    p.step_looped(obs, st, budget.loops, &mut [])
                };
                p.head_logits(head_idx, st, &mut logits_out[..head_dim]);
                Ok((p.value(st), rep))
            }
            (Self::MultiHead(_) | Self::DeltaNet(_), _) => Err(PolicyError::InvalidShape(
                "RuntimeState variant does not match RuntimePolicy architecture".into(),
            )),
            _ => Err(PolicyError::InvalidShape(format!(
                "head_idx {head_idx} out of range for {} (1 head)",
                self.arch_name()
            ))),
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
                let needs_head0_proj = p
                    .heads
                    .first()
                    .is_some_and(|h0| h0.kind != HeadKind::Discrete || h0.num_actions < 2);
                for i in 0..n_entities {
                    st.reset();
                    let row = &entities[i * in_dim..(i + 1) * in_dim];
                    let out = &mut scores_out[i * out_dim..(i + 1) * out_dim];
                    let _ = p.step_looped(row, st, budget.loops, out);
                    if needs_head0_proj {
                        p.head_logits(0, st, out);
                    }
                }
                Ok(())
            }
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => {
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

    /// Zero-allocation adaptive-depth looped recurrence (`v0.9.4`, Early-Exit TTC).
    ///
    /// Runs between `min_loops` and `max_loops` (clamped `1..=8`) refinement passes on the same
    /// observation and exits early once the max absolute output delta across consecutive passes
    /// drops strictly below `delta_threshold`. Works on all existing `WRL6`/`WRL7` (`MultiHead`),
    /// `MinGru`, `DeltaNet`, and `WST1` (`SetTransformer`/`QuantizedSetTransformer`) models with
    /// zero trainer changes and **`0` heap allocations**.
    pub fn step_adaptive(
        &self,
        obs: &[f32],
        state: &mut RuntimeState,
        min_loops: u8,
        max_loops: u8,
        delta_threshold: f32,
        logits_out: &mut [f32],
    ) -> Result<AdaptiveStepReport, PolicyError> {
        let out_dim = self.output_dim();
        if logits_out.len() < out_dim {
            return Err(PolicyError::InvalidShape(format!(
                "logits_out len {} < output_dim {out_dim}",
                logits_out.len()
            )));
        }
        let min_l = min_loops.clamp(1, 8);
        let max_l = max_loops.clamp(min_l, 8);
        let thresh = delta_threshold.max(0.0);
        let cmp_dim = out_dim.min(64);
        let mut prev = [0.0f32; 64];
        let mut value = 0.0f32;
        let mut max_delta = 0.0f32;
        let mut loops_used = 0u8;

        for tick in 1..=max_l {
            let budget = match self {
                Self::SetTransformer(_) | Self::QuantizedSetTransformer(_) => {
                    ComputeBudget::looped(tick.min(4))
                }
                _ => ComputeBudget::fast(),
            };
            let (v, _rep) = self.step_vector(obs, state, budget, &mut logits_out[..out_dim])?;
            value = v;
            loops_used = tick;

            if tick == 1 {
                prev[..cmp_dim].copy_from_slice(&logits_out[..cmp_dim]);
                if max_l == 1 {
                    max_delta = 0.0;
                    break;
                }
            } else {
                let mut d_max = 0.0f32;
                for (&cur, p) in logits_out[..cmp_dim].iter().zip(prev[..cmp_dim].iter_mut()) {
                    let d = (cur - *p).abs();
                    if d > d_max {
                        d_max = d;
                    }
                    *p = cur;
                }
                max_delta = d_max;
                if tick >= min_l && max_delta < thresh {
                    break;
                }
            }
        }

        Ok(AdaptiveStepReport {
            loops_used,
            max_delta,
            value,
        })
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
        self.score_entities(candidates, k, state, budget, &mut scores_buf[..k * out_dim])?;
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

/// Telemetry returned by [`RuntimePolicy::step_adaptive`] (`v0.9.4`, `0` allocations).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AdaptiveStepReport {
    /// Actual number of refinement passes executed (`min_loops..=max_loops`).
    pub loops_used: u8,
    /// Max absolute output delta between the last two passes (`0.0` when `loops_used == 1`).
    pub max_delta: f32,
    /// Critic value estimate from the final pass.
    pub value: f32,
}

/// Ensemble value statistics returned by [`EnsemblePolicy::step_lcb`] / [`EnsemblePolicy::step_head_lcb`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EnsembleValueSummary {
    pub mean_value: f32,
    pub std_value: f32,
    pub lcb_value: f32,
}

/// Zero-allocation World-Model / Policy Ensemble (`v0.9.4`) with conservative LCB (`mean - beta * std`).
///
/// Wraps `K` [`RuntimePolicy`] instances (which may even mix architectures such as `WRL6`,
/// `DeltaNet`, and `WST1`) with preallocated per-member states and Welford scratch buffers so
/// every live step computes per-output `mean`, `std`, and `lcb(beta)` with **`0` heap allocations**.
#[derive(Debug, Clone)]
pub struct EnsemblePolicy {
    policies: Vec<RuntimePolicy>,
    states: Vec<RuntimeState>,
    scratch: Vec<f32>,
    welford_mean: Vec<f32>,
    welford_m2: Vec<f32>,
    input_dim: usize,
    output_dim: usize,
    num_heads: usize,
}

impl EnsemblePolicy {
    /// Build a validated [`EnsemblePolicy`] from `K >= 1` policies sharing `input_dim` and head shapes.
    pub fn new(policies: Vec<RuntimePolicy>, max_entities: usize) -> Result<Self, PolicyError> {
        if policies.is_empty() {
            return Err(PolicyError::InvalidShape(
                "EnsemblePolicy requires at least 1 policy".into(),
            ));
        }
        let input_dim = policies[0].input_dim();
        let output_dim = policies[0].output_dim();
        let num_heads = policies[0].num_heads();
        let mut max_head_dim = output_dim.max(1);
        for h in 0..num_heads {
            if let Some(d) = policies[0].head_output_dim(h) {
                max_head_dim = max_head_dim.max(d);
            }
        }
        for (idx, p) in policies.iter().enumerate().skip(1) {
            if p.input_dim() != input_dim {
                return Err(PolicyError::InvalidShape(format!(
                    "EnsemblePolicy member {idx} input_dim {} != member 0 input_dim {input_dim}",
                    p.input_dim()
                )));
            }
            if p.output_dim() != output_dim {
                return Err(PolicyError::InvalidShape(format!(
                    "EnsemblePolicy member {idx} output_dim {} != member 0 output_dim {output_dim}",
                    p.output_dim()
                )));
            }
            if p.num_heads() != num_heads {
                return Err(PolicyError::InvalidShape(format!(
                    "EnsemblePolicy member {idx} num_heads {} != member 0 num_heads {num_heads}",
                    p.num_heads()
                )));
            }
            for h in 0..num_heads {
                if p.head_output_dim(h) != policies[0].head_output_dim(h) {
                    return Err(PolicyError::InvalidShape(format!(
                        "EnsemblePolicy member {idx} head {h} dim {:?} != member 0 dim {:?}",
                        p.head_output_dim(h),
                        policies[0].head_output_dim(h)
                    )));
                }
            }
        }
        let states = policies.iter().map(|p| p.new_state(max_entities)).collect();
        Ok(Self {
            policies,
            states,
            scratch: vec![0.0f32; max_head_dim],
            welford_mean: vec![0.0f32; max_head_dim],
            welford_m2: vec![0.0f32; max_head_dim],
            input_dim,
            output_dim,
            num_heads,
        })
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.policies.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.policies.is_empty()
    }

    #[inline]
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        self.input_dim
    }

    #[inline]
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        self.output_dim
    }

    #[inline]
    #[must_use]
    pub const fn num_heads(&self) -> usize {
        self.num_heads
    }

    #[inline]
    #[must_use]
    pub fn head_output_dim(&self, head_idx: usize) -> Option<usize> {
        self.policies
            .first()
            .and_then(|p| p.head_output_dim(head_idx))
    }

    /// Reset recurrent state across all `K` ensemble members (`0` heap allocations).
    #[inline]
    pub fn reset(&mut self) {
        for st in &mut self.states {
            st.reset();
        }
    }

    /// Step all `K` ensemble members on primary head `0` and compute per-output `mean`, `std`,
    /// and conservative `lcb = mean - beta * std` with **`0` heap allocations**.
    pub fn step_lcb(
        &mut self,
        obs: &[f32],
        budget: ComputeBudget,
        beta: f32,
        mean_out: &mut [f32],
        std_out: &mut [f32],
        lcb_out: &mut [f32],
    ) -> Result<EnsembleValueSummary, PolicyError> {
        self.step_head_lcb(0, obs, budget, beta, mean_out, std_out, lcb_out)
    }

    /// Step all `K` ensemble members on `head_idx` and compute per-output `mean`, `std`, and
    /// conservative `lcb = mean - beta * std` with **`0` heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn step_head_lcb(
        &mut self,
        head_idx: usize,
        obs: &[f32],
        budget: ComputeBudget,
        beta: f32,
        mean_out: &mut [f32],
        std_out: &mut [f32],
        lcb_out: &mut [f32],
    ) -> Result<EnsembleValueSummary, PolicyError> {
        let Some(dim) = self.head_output_dim(head_idx) else {
            return Err(PolicyError::InvalidShape(format!(
                "EnsemblePolicy head_idx {head_idx} out of range (num_heads={})",
                self.num_heads
            )));
        };
        if mean_out.len() < dim || std_out.len() < dim || lcb_out.len() < dim {
            return Err(PolicyError::InvalidShape(format!(
                "EnsemblePolicy output buffers too small for head {head_idx} dim {dim}"
            )));
        }
        self.welford_mean[..dim].fill(0.0);
        self.welford_m2[..dim].fill(0.0);
        let mut v_mean = 0.0f32;
        let mut v_m2 = 0.0f32;

        let k = self.policies.len();
        for (i, (pol, st)) in self.policies.iter().zip(self.states.iter_mut()).enumerate() {
            let (v, _rep) = pol.step_head(head_idx, obs, st, budget, &mut self.scratch[..dim])?;
            let n = (i + 1) as f32;
            let inv_n = 1.0 / n;
            let dv = v - v_mean;
            v_mean += dv * inv_n;
            v_m2 += dv * (v - v_mean);

            for ((&x, m), m2) in self.scratch[..dim]
                .iter()
                .zip(self.welford_mean[..dim].iter_mut())
                .zip(self.welford_m2[..dim].iter_mut())
            {
                let d = x - *m;
                *m += d * inv_n;
                *m2 += d * (x - *m);
            }
        }

        let inv_k = 1.0 / (k as f32);
        let b = beta.max(0.0);
        for ((((&m, &m2), mo), so), lo) in self.welford_mean[..dim]
            .iter()
            .zip(self.welford_m2[..dim].iter())
            .zip(mean_out[..dim].iter_mut())
            .zip(std_out[..dim].iter_mut())
            .zip(lcb_out[..dim].iter_mut())
        {
            let sd = (m2 * inv_k).max(0.0).sqrt();
            *mo = m;
            *so = sd;
            *lo = m - b * sd;
        }
        let std_value = (v_m2 * inv_k).max(0.0).sqrt();
        Ok(EnsembleValueSummary {
            mean_value: v_mean,
            std_value,
            lcb_value: v_mean - b * std_value,
        })
    }

    /// Project a secondary head `head_idx` across all `K` members from their current states
    /// without re-stepping the trunks (`0` heap allocations).
    pub fn head_lcb(
        &mut self,
        head_idx: usize,
        beta: f32,
        mean_out: &mut [f32],
        std_out: &mut [f32],
        lcb_out: &mut [f32],
    ) -> Result<usize, PolicyError> {
        let Some(dim) = self.head_output_dim(head_idx) else {
            return Err(PolicyError::InvalidShape(format!(
                "EnsemblePolicy head_idx {head_idx} out of range (num_heads={})",
                self.num_heads
            )));
        };
        if mean_out.len() < dim || std_out.len() < dim || lcb_out.len() < dim {
            return Err(PolicyError::InvalidShape(format!(
                "EnsemblePolicy output buffers too small for head {head_idx} dim {dim}"
            )));
        }
        self.welford_mean[..dim].fill(0.0);
        self.welford_m2[..dim].fill(0.0);

        let k = self.policies.len();
        for (i, (pol, st)) in self.policies.iter().zip(self.states.iter()).enumerate() {
            pol.head_logits(head_idx, st, &mut self.scratch[..dim])?;
            let inv_n = 1.0 / ((i + 1) as f32);
            for ((&x, m), m2) in self.scratch[..dim]
                .iter()
                .zip(self.welford_mean[..dim].iter_mut())
                .zip(self.welford_m2[..dim].iter_mut())
            {
                let d = x - *m;
                *m += d * inv_n;
                *m2 += d * (x - *m);
            }
        }

        let inv_k = 1.0 / (k as f32);
        let b = beta.max(0.0);
        for ((((&m, &m2), mo), so), lo) in self.welford_mean[..dim]
            .iter()
            .zip(self.welford_m2[..dim].iter())
            .zip(mean_out[..dim].iter_mut())
            .zip(std_out[..dim].iter_mut())
            .zip(lcb_out[..dim].iter_mut())
        {
            let sd = (m2 * inv_k).max(0.0).sqrt();
            *mo = m;
            *so = sd;
            *lo = m - b * sd;
        }
        Ok(dim)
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
            heads: vec![DecisionHead::with_kind(
                "act",
                HeadKind::Discrete,
                4,
                16,
                vec![0.1; 4 * 16],
                vec![0.0; 4],
            )
            .unwrap()],
            value_w: vec![0.05; 16],
            value_b: 0.1,
            event: None,
            loops: 1,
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
        pol2.score_entities(
            &[0.25; 3 * 8],
            3,
            &mut st2,
            ComputeBudget::looped(2),
            &mut scores,
        )
        .unwrap();
        assert!(scores.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn runtime_policy_pure_continuous_head0_populates_outputs() {
        let mh = MultiHeadPolicy {
            obs_dim: 4,
            hidden: 8,
            num_layers: 1,
            enc_w: vec![0.25; 8 * 4],
            enc_b: vec![0.1; 8],
            layers_interleaved: vec![0.05; 3 * 8 * 8],
            layers_bias: vec![0.0; 3 * 8],
            heads: vec![DecisionHead::with_kind(
                "cont_price",
                HeadKind::Continuous,
                3,
                8,
                vec![0.3; 3 * 8],
                vec![0.5, -0.25, 1.25],
            )
            .unwrap()],
            value_w: vec![0.1; 8],
            value_b: 0.2,
            event: None,
            loops: 1,
        };
        // Reference direct MultiHeadPolicy projection
        let mut ref_st = mh.new_state();
        let obs = [0.5f32, -0.25, 0.75, 1.0];
        mh.step_trunk(&obs, &mut ref_st);
        let mut ref_out = [0.0f32; 3];
        assert!(mh.head_logits(0, &ref_st, &mut ref_out));
        assert!(ref_out.iter().any(|&v| v.abs() > 1e-4));

        let pol = RuntimePolicy::MultiHead(mh);
        let mut st = pol.new_state(1);
        let mut out = [0.0f32; 3];
        let (_v, rep) = pol
            .step_vector(&obs, &mut st, ComputeBudget::fast(), &mut out)
            .unwrap();
        assert_eq!(rep.loops_used, 1);
        for (got, want) in out.iter().zip(ref_out.iter()) {
            assert!(
                (got - want).abs() < 1e-6,
                "pure-continuous step_vector mismatch: got {got}, want {want}"
            );
        }

        // Also verify score_entities populates non-zero outputs for pure-continuous MultiHead
        let mut scores = [0.0f32; 6];
        let entities = [0.5f32, -0.25, 0.75, 1.0, 0.5, -0.25, 0.75, 1.0];
        pol.score_entities(&entities, 2, &mut st, ComputeBudget::fast(), &mut scores)
            .unwrap();
        for (got, want) in scores[..3].iter().zip(ref_out.iter()) {
            assert!((got - want).abs() < 1e-6);
        }
    }

    #[test]
    fn runtime_policy_step_head_and_head_logits_work_for_secondary_heads() {
        let mh = MultiHeadPolicy {
            obs_dim: 4,
            hidden: 8,
            num_layers: 1,
            enc_w: vec![0.15; 8 * 4],
            enc_b: vec![0.05; 8],
            layers_interleaved: vec![0.04; 3 * 8 * 8],
            layers_bias: vec![0.0; 3 * 8],
            heads: vec![
                DecisionHead::with_kind(
                    "act0",
                    HeadKind::Discrete,
                    2,
                    8,
                    vec![0.1; 2 * 8],
                    vec![0.1, -0.1],
                )
                .unwrap(),
                DecisionHead::with_kind(
                    "act1",
                    HeadKind::Discrete,
                    3,
                    8,
                    vec![0.2; 3 * 8],
                    vec![0.25, -0.5, 0.75],
                )
                .unwrap(),
                DecisionHead::with_kind(
                    "reg2",
                    HeadKind::Continuous,
                    1,
                    8,
                    vec![0.4; 8],
                    vec![2.0],
                )
                .unwrap(),
            ],
            value_w: vec![0.05; 8],
            value_b: 0.3,
            event: None,
            loops: 1,
        };
        let mut ref_st = mh.new_state();
        let obs = [0.4f32, 0.2, -0.1, 0.8];
        mh.step_trunk(&obs, &mut ref_st);
        let mut ref_h1 = [0.0f32; 3];
        let mut ref_h2 = [0.0f32; 1];
        mh.head_logits(1, &ref_st, &mut ref_h1);
        mh.head_logits(2, &ref_st, &mut ref_h2);

        let pol = RuntimePolicy::MultiHead(mh);
        assert_eq!(pol.num_heads(), 3);
        assert_eq!(pol.head_output_dim(0), Some(2));
        assert_eq!(pol.head_output_dim(1), Some(3));
        assert_eq!(pol.head_output_dim(2), Some(1));
        assert_eq!(pol.head_output_dim(3), None);

        // 1. step_head(1, ...) steps trunk and projects head 1 directly
        let mut st = pol.new_state(1);
        let mut h1_out = [0.0f32; 3];
        let (_v, rep) = pol
            .step_head(1, &obs, &mut st, ComputeBudget::fast(), &mut h1_out)
            .unwrap();
        assert_eq!(rep.loops_used, 1);
        for (got, want) in h1_out.iter().zip(ref_h1.iter()) {
            assert!((got - want).abs() < 1e-6);
        }

        // 2. head_logits(2, &st, ...) reads head 2 without re-stepping the trunk
        let mut h2_out = [0.0f32; 1];
        let written = pol.head_logits(2, &st, &mut h2_out).unwrap();
        assert_eq!(written, 1);
        assert!((h2_out[0] - ref_h2[0]).abs() < 1e-6);

        // 3. Out-of-range head returns Err
        assert!(pol
            .step_head(3, &obs, &mut st, ComputeBudget::fast(), &mut h1_out)
            .is_err());
        assert!(pol.head_logits(3, &st, &mut h1_out).is_err());
    }

    #[test]
    fn runtime_policy_loads_deltanet_safetensors_raw_and_wmd1_multihead() {
        use crate::deltanet::{DeltaNetLayer, DeltaNetPolicy};

        let obs_dim = 6;
        let hidden = 16;
        let n_heads = 4;
        let pd = 3 * hidden + 2 * n_heads;
        let dn = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 1,
            symlog_critic: false,
            critic_bins: 1,
            schema_hash: 0x55AA,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            moe_shared_expert: false,
            loop_start: 0,
            loop_end: 0,
            loop_count: 1,
            conv_kernel: 0,
            ple_vocab: 0,
            ple_dim: 0,
            mm_dim: 0,
            mm_hidden: 0,
            enc_w: vec![0.1; hidden * obs_dim],
            enc_b: vec![0.05; hidden],
            mm_proj: None,
            layers: vec![DeltaNetLayer {
                w_in: vec![0.05; pd * hidden],
                b_in: vec![0.0; pd],
                w_out: vec![0.05; hidden * hidden],
                b_out: vec![0.0; hidden],
            }],
            swa_layers: Vec::new(),
            moe_layers: Vec::new(),
            conv_layers: Vec::new(),
            ple_layers: Vec::new(),
            heads: vec![
                DecisionHead::with_kind(
                    "act0",
                    HeadKind::Discrete,
                    3,
                    hidden,
                    vec![0.2; 3 * hidden],
                    vec![0.1, -0.1, 0.2],
                )
                .unwrap(),
                DecisionHead::with_kind(
                    "reg1",
                    HeadKind::Continuous,
                    2,
                    hidden,
                    vec![0.15; 2 * hidden],
                    vec![1.0, -0.5],
                )
                .unwrap(),
            ],
            critic_w: vec![0.1; hidden],
            critic_b: vec![0.25],
            event: None,
            halting: None,
            vod: None,
        };

        // 1. Raw watt-train deltanet-safetensors (no WMD1 footer)
        let raw_bytes = dn.to_safetensors_bytes();
        let (pol_raw, meta_raw) =
            RuntimePolicy::from_bytes_verified(&raw_bytes, 0x55AA, obs_dim, false).unwrap();
        assert_eq!(pol_raw.arch_name(), "deltanet");
        assert_eq!(pol_raw.num_heads(), 2);
        assert_eq!(pol_raw.head_output_dim(0), Some(3));
        assert_eq!(pol_raw.head_output_dim(1), Some(2));
        assert_eq!(meta_raw.schema_hash, 0x55AA);

        let mut st = pol_raw.new_state(1);
        let obs = [0.5f32, -0.25, 0.75, 1.0, -0.5, 0.25];
        let mut h0 = [0.0f32; 3];
        let mut h1 = [0.0f32; 2];
        let (_v, rep) = pol_raw
            .step_vector(&obs, &mut st, ComputeBudget::fast(), &mut h0)
            .unwrap();
        assert_eq!(rep.loops_used, 1);
        assert!(h0.iter().any(|&v| v.abs() > 1e-4));
        assert_eq!(pol_raw.head_logits(1, &st, &mut h1).unwrap(), 2);
        assert!(h1.iter().any(|&v| v.abs() > 1e-4));

        let mut h1_step = [0.0f32; 2];
        pol_raw
            .step_head(1, &obs, &mut st, ComputeBudget::fast(), &mut h1_step)
            .unwrap();
        assert!(h1_step.iter().all(|v| v.is_finite()));

        // 2. WMD1-stamped deltanet-safetensors
        let mut stamped = raw_bytes.clone();
        stamp_wmd1_footer(
            &mut stamped,
            PolicyMetadata {
                schema_hash: 0x77BB,
                obs_dim: obs_dim as u32,
                hidden_size: hidden as u32,
                num_layers: 1,
                num_actions: 3,
                ..PolicyMetadata::default()
            },
        )
        .unwrap();
        let (pol_wmd, meta_wmd) =
            RuntimePolicy::from_bytes_verified(&stamped, 0x77BB, obs_dim, false).unwrap();
        assert_eq!(pol_wmd.arch_name(), "deltanet");
        assert_eq!(meta_wmd.schema_hash, 0x77BB);
    }

    #[test]
    fn runtime_policy_step_adaptive_exits_early_when_converged() {
        // Constant-bias head with zero recurrent weights converges immediately on tick 2 (delta == 0.0).
        let mh = MultiHeadPolicy {
            obs_dim: 4,
            hidden: 8,
            num_layers: 1,
            enc_w: vec![0.0; 8 * 4],
            enc_b: vec![0.0; 8],
            layers_interleaved: vec![0.0; 3 * 8 * 8],
            layers_bias: vec![0.0; 3 * 8],
            heads: vec![DecisionHead::with_kind(
                "act",
                HeadKind::Discrete,
                3,
                8,
                vec![0.0; 3 * 8],
                vec![1.0, 2.0, 3.0],
            )
            .unwrap()],
            value_w: vec![0.0; 8],
            value_b: 0.75,
            event: None,
            loops: 1,
        };
        let pol = RuntimePolicy::MultiHead(mh);
        let mut st = pol.new_state(1);
        let mut out = [0.0f32; 3];
        let rep = pol
            .step_adaptive(&[0.5; 4], &mut st, 1, 6, 1e-3, &mut out)
            .unwrap();
        assert_eq!(rep.loops_used, 2, "should exit on tick 2 when delta == 0");
        assert!(rep.max_delta < 1e-6);
        assert!((rep.value - 0.75).abs() < 1e-6);
        assert!((out[2] - 3.0).abs() < 1e-6);

        // With min_loops=4, runs at least 4 passes even when converged.
        let rep_min = pol
            .step_adaptive(&[0.5; 4], &mut st, 4, 6, 1e-3, &mut out)
            .unwrap();
        assert_eq!(rep_min.loops_used, 4);
    }

    #[test]
    fn ensemble_policy_computes_exact_mean_std_and_lcb() {
        // Build 3 deterministic MultiHead policies with known constant outputs:
        // member 0 -> [1.0, 10.0], value = 2.0
        // member 1 -> [3.0, 10.0], value = 4.0
        // member 2 -> [5.0, 10.0], value = 6.0
        // Expected: mean = [3.0, 10.0], std = [sqrt(8/3), 0.0], lcb(beta=2.0) = [3 - 2*sqrt(8/3), 10.0]
        let mk = |b0: f32, b1: f32, vb: f32| {
            RuntimePolicy::MultiHead(MultiHeadPolicy {
                obs_dim: 4,
                hidden: 8,
                num_layers: 1,
                enc_w: vec![0.0; 8 * 4],
                enc_b: vec![0.0; 8],
                layers_interleaved: vec![0.0; 3 * 8 * 8],
                layers_bias: vec![0.0; 3 * 8],
                heads: vec![
                    DecisionHead::with_kind(
                        "h0",
                        HeadKind::Continuous,
                        2,
                        8,
                        vec![0.0; 2 * 8],
                        vec![b0, b1],
                    )
                    .unwrap(),
                    DecisionHead::with_kind(
                        "h1",
                        HeadKind::Continuous,
                        1,
                        8,
                        vec![0.0; 8],
                        vec![b0 * 2.0],
                    )
                    .unwrap(),
                ],
                value_w: vec![0.0; 8],
                value_b: vb,
                event: None,
                loops: 1,
            })
        };
        let mut ens = EnsemblePolicy::new(
            vec![mk(1.0, 10.0, 2.0), mk(3.0, 10.0, 4.0), mk(5.0, 10.0, 6.0)],
            1,
        )
        .unwrap();
        assert_eq!(ens.len(), 3);
        let mut mean = [0.0f32; 2];
        let mut std = [0.0f32; 2];
        let mut lcb = [0.0f32; 2];
        let vs = ens
            .step_lcb(
                &[0.0; 4],
                ComputeBudget::fast(),
                2.0,
                &mut mean,
                &mut std,
                &mut lcb,
            )
            .unwrap();
        let expected_sd = (8.0f32 / 3.0).sqrt();
        assert!((mean[0] - 3.0).abs() < 1e-5);
        assert!((mean[1] - 10.0).abs() < 1e-5);
        assert!((std[0] - expected_sd).abs() < 1e-5);
        assert!(std[1].abs() < 1e-6);
        assert!((lcb[0] - (3.0 - 2.0 * expected_sd)).abs() < 1e-5);
        assert!((lcb[1] - 10.0).abs() < 1e-5);
        assert!((vs.mean_value - 4.0).abs() < 1e-5);
        assert!((vs.std_value - expected_sd).abs() < 1e-5);
        assert!((vs.lcb_value - (4.0 - 2.0 * expected_sd)).abs() < 1e-5);

        // Secondary head projection without re-stepping
        let mut m1 = [0.0f32; 1];
        let mut s1 = [0.0f32; 1];
        let mut l1 = [0.0f32; 1];
        assert_eq!(ens.head_lcb(1, 1.0, &mut m1, &mut s1, &mut l1).unwrap(), 1);
        assert!((m1[0] - 6.0).abs() < 1e-5);
        assert!((s1[0] - 2.0 * expected_sd).abs() < 1e-5);
        assert!((l1[0] - (6.0 - 2.0 * expected_sd)).abs() < 1e-5);
    }
}
