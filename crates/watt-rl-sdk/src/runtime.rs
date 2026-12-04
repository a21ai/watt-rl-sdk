//! Architecture-agnostic [`RuntimePolicy`] (`MinGRU` `WRL6`/safetensors and `DeltaNet`) and
//! test-time compute ([`ComputeBudget`]): one interface the `Mind` serves through, so an
//! architecture change is a champion swap with **0 heap allocations** on inference.

use crate::deltanet::{DeltaNetPolicy, DeltaNetState};
use crate::meta::PolicyMetadata;
use crate::multihead::{HeadKind, MultiHeadPolicy, POLICY_V6_MAGIC};
use crate::policy::{MinGruState, PolicyError};
use crate::ttc::{LoopedStepConfig, LoopedStepReport};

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
}

impl RuntimeState {
    /// Reset recurrent hidden state (`0` allocs).
    #[inline]
    pub fn reset(&mut self) {
        match self {
            Self::Recurrent(st) => st.reset(),
            Self::DeltaNet(st) => st.reset(),
        }
    }
}

/// Architecture-agnostic verified policy runtime (`WRL6`/`mingru` safetensors multi-head
/// `MinGRU`, `deltanet` safetensors) behind one uniform interface.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum RuntimePolicy {
    MultiHead(MultiHeadPolicy),
    DeltaNet(DeltaNetPolicy),
}

impl RuntimePolicy {
    /// Auto-detect and strictly verify a binary champion (`WRL6`, `mingru` or `deltanet`
    /// safetensors).
    ///
    /// - `WRL6` checkpoints require a `WMD1` metadata footer.
    /// - safetensors checkpoints work both with a `WMD1` footer AND as raw `watt-train` files
    ///   (validating `__metadata__.schema_hash` when present and always enforcing
    ///   `expected_in_dim`).
    /// - `_legacy_quantize` is ignored (the set-transformer runtimes were removed); it keeps the
    ///   signature stable for existing callers.
    pub fn from_bytes_verified(
        bytes: &[u8],
        expected_schema_hash: u64,
        expected_in_dim: usize,
        _legacy_quantize: bool,
    ) -> Result<(Self, PolicyMetadata), PolicyError> {
        let (policy, meta) = if let Some((payload, meta)) = PolicyMetadata::strip_from(bytes) {
            if expected_schema_hash != 0 && meta.schema_hash != expected_schema_hash {
                return Err(PolicyError::InvalidShape(format!(
                    "RuntimePolicy schema_hash mismatch: checkpoint=0x{:016x}, expected=0x{:016x}",
                    meta.schema_hash, expected_schema_hash
                )));
            }
            let policy = if payload.len() >= 4 && payload[0..4] == POLICY_V6_MAGIC {
                Self::MultiHead(MultiHeadPolicy::from_bytes(payload)?)
            } else if is_mingru_safetensors(payload) {
                Self::MultiHead(MultiHeadPolicy::from_safetensors_bytes(payload)?)
            } else if DeltaNetPolicy::looks_like_safetensors(payload) {
                Self::DeltaNet(DeltaNetPolicy::from_safetensors_bytes(payload)?)
            } else {
                return Err(PolicyError::InvalidShape(
                    "RuntimePolicy: unsupported checkpoint format (expected WRL6 or safetensors)"
                        .into(),
                ));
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
    /// `h`). Observations whose width differs from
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
                (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => p.step_trunk(obs, st),
                _ => return n,
            }
            n += 1;
        }
        n
    }

    /// Architecture family label (`"wrl6_multihead"`, `"deltanet"`).
    #[inline]
    #[must_use]
    pub const fn arch_name(&self) -> &'static str {
        match self {
            Self::MultiHead(_) => "wrl6_multihead",
            Self::DeltaNet(_) => "deltanet",
        }
    }

    /// Expected per-step or per-entity input width.
    #[inline]
    #[must_use]
    pub fn input_dim(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.obs_dim,
            Self::DeltaNet(p) => p.obs_dim,
        }
    }

    /// Primary output width (head 0 actions).
    #[inline]
    #[must_use]
    pub fn output_dim(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.heads.first().map_or(0, |h| h.num_actions),
            Self::DeltaNet(p) => p.heads.first().map_or(0, |h| h.num_actions),
        }
    }

    /// Allocate a reusable [`RuntimeState`] (`_max_entities` is kept for signature stability;
    /// recurrent policies ignore it).
    #[must_use]
    pub fn new_state(&self, _max_entities: usize) -> RuntimeState {
        match self {
            Self::MultiHead(p) => RuntimeState::Recurrent(p.new_state()),
            Self::DeltaNet(p) => RuntimeState::DeltaNet(p.new_state()),
        }
    }

    /// Number of output heads exposed by this policy.
    #[inline]
    #[must_use]
    pub fn num_heads(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.heads.len(),
            Self::DeltaNet(p) => p.heads.len(),
        }
    }

    /// Output width for a specific head (`head_idx == 0` matches [`Self::output_dim`]).
    #[inline]
    #[must_use]
    pub fn head_output_dim(&self, head_idx: usize) -> Option<usize> {
        match self {
            Self::MultiHead(p) => p.heads.get(head_idx).map(|h| h.num_actions),
            Self::DeltaNet(p) => p.heads.get(head_idx).map(|h| h.num_actions),
        }
    }

    /// Trunk feature width `H` (the input width of every head).
    #[inline]
    #[must_use]
    pub const fn hidden(&self) -> usize {
        match self {
            Self::MultiHead(p) => p.hidden,
            Self::DeltaNet(p) => p.hidden,
        }
    }

    /// The trunk features every head projects from after a step (`[H]`), `None` for a state
    /// of the other architecture (`0` allocations).
    #[inline]
    #[must_use]
    pub fn features<'a>(&self, state: &'a RuntimeState) -> Option<&'a [f32]> {
        match (self, state) {
            (Self::MultiHead(p), RuntimeState::Recurrent(st)) => st.x.get(..p.hidden),
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => st.x.get(..p.hidden),
            _ => None,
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
        for h in 0..heads {
            let dim = self.head_logits(h, state, scratch)?;
            f(h, &scratch[..dim]);
        }
        Ok(value)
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
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => {
                let rep = p.step_looped(obs, st, budget.loops, &mut logits_out[..out_dim]);
                Ok((p.value(st), rep))
            }
            _ => Err(PolicyError::InvalidShape(
                "RuntimeState variant does not match RuntimePolicy architecture".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multihead::{DecisionHead, HeadKind};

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

        // 1. step_vector steps the trunk; head_logits(1, ..) projects head 1
        let mut st = pol.new_state(1);
        let mut h0_out = [0.0f32; 2];
        let (_v, rep) = pol
            .step_vector(&obs, &mut st, ComputeBudget::fast(), &mut h0_out)
            .unwrap();
        assert_eq!(rep.loops_used, 1);
        let mut h1_out = [0.0f32; 3];
        assert_eq!(pol.head_logits(1, &st, &mut h1_out).unwrap(), 3);
        for (got, want) in h1_out.iter().zip(ref_h1.iter()) {
            assert!((got - want).abs() < 1e-6);
        }

        // 2. head_logits(2, &st, ...) reads head 2 without re-stepping the trunk
        let mut h2_out = [0.0f32; 1];
        let written = pol.head_logits(2, &st, &mut h2_out).unwrap();
        assert_eq!(written, 1);
        assert!((h2_out[0] - ref_h2[0]).abs() < 1e-6);

        // 3. Out-of-range head returns Err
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

        // 2. WMD1-stamped deltanet-safetensors
        let mut stamped = raw_bytes.clone();
        PolicyMetadata {
            schema_hash: 0x77BB,
            obs_dim: obs_dim as u32,
            hidden_size: hidden as u32,
            num_layers: 1,
            num_actions: 3,
            ..PolicyMetadata::default()
        }
        .append_to(&mut stamped);
        let (pol_wmd, meta_wmd) =
            RuntimePolicy::from_bytes_verified(&stamped, 0x77BB, obs_dim, false).unwrap();
        assert_eq!(pol_wmd.arch_name(), "deltanet");
        assert_eq!(meta_wmd.schema_hash, 0x77BB);
    }
}
