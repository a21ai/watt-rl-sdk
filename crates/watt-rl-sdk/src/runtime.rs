//! Architecture-agnostic [`RuntimePolicy`] (`MinGRU` and `DeltaNet` safetensors): one
//! interface the `Mind` serves through, so an architecture change is a champion swap with
//! **0 heap allocations** on inference.

use crate::deltanet::{DeltaNetPolicy, DeltaNetState};
use crate::multihead::MultiHeadPolicy;
use crate::policy::{MinGruState, PolicyError};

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

    /// Copy `src`'s recurrent state into `self`, a state of the same policy (`0` allocs); a
    /// variant mismatch resets `self` instead.
    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        match (self, src) {
            (Self::Recurrent(d), Self::Recurrent(s)) => d.copy_from(s),
            (Self::DeltaNet(d), Self::DeltaNet(s)) => d.copy_from(s),
            (d, _) => d.reset(),
        }
    }
}

/// Architecture-agnostic policy runtime (`mingru` or `deltanet` safetensors) behind one
/// uniform interface.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum RuntimePolicy {
    MultiHead(MultiHeadPolicy),
    DeltaNet(DeltaNetPolicy),
}

/// The output width of head `head_idx` (`dim`, `None` = no such head among `heads`) when an
/// `out_len` buffer holds it.
fn head_dim(
    dim: Option<usize>,
    heads: usize,
    head_idx: usize,
    out_len: usize,
) -> Result<usize, PolicyError> {
    let dim = dim.ok_or_else(|| {
        PolicyError::InvalidShape(format!(
            "head_idx {head_idx} out of range (num_heads={heads})"
        ))
    })?;
    if out_len < dim {
        return Err(PolicyError::InvalidShape(format!(
            "logits_out len {out_len} < head {head_idx} dim {dim}"
        )));
    }
    Ok(dim)
}

impl RuntimePolicy {
    /// Load a `watt-train` safetensors champion (`__metadata__.arch` `mingru` gives
    /// [`Self::MultiHead`], `deltanet` [`Self::DeltaNet`]) and its embedded input schema
    /// ([`watt_train_schema::export::INPUT_SCHEMA`]). `expected_in_dim != 0` also checks the
    /// input width.
    ///
    /// # Errors
    /// Not a `mingru`/`deltanet` safetensors file, no embedded `input_schema`, an invalid or
    /// mis-sized schema, an input width other than `expected_in_dim`, or bad tensors.
    pub fn from_bytes(
        bytes: &[u8],
        expected_in_dim: usize,
    ) -> Result<(Self, watt_train_schema::input::InputSchema), PolicyError> {
        let (h, blob) = crate::deltanet::split_safetensors(bytes).map_err(|_| {
            PolicyError::InvalidShape("unsupported checkpoint format: expected safetensors".into())
        })?;
        Self::from_parsed(&h, blob, expected_in_dim)
    }

    /// Parse from an already-split safetensors header and data blob.
    pub(crate) fn from_parsed(
        h: &crate::deltanet::ParsedHeader,
        blob: &[u8],
        expected_in_dim: usize,
    ) -> Result<(Self, watt_train_schema::input::InputSchema), PolicyError> {
        use watt_train_schema::input::InputSchema;
        let bad = |e: String| PolicyError::InvalidShape(format!("checkpoint input_schema: {e}"));
        let arch = h.meta.get("arch").map(String::as_str);
        if !matches!(arch, Some("mingru" | "deltanet")) {
            return Err(PolicyError::InvalidShape(
                "unsupported checkpoint format: expected safetensors".into(),
            ));
        }
        let json = h
            .meta
            .get(watt_train_schema::export::INPUT_SCHEMA)
            .ok_or_else(|| {
                PolicyError::InvalidShape(
                    "checkpoint has no embedded input_schema; re-export it through the trainer"
                        .into(),
                )
            })?;
        let schema = InputSchema::from_json(json).map_err(|e| bad(e.to_string()))?;
        schema.validate().map_err(bad)?;
        let policy = if arch == Some("mingru") {
            Self::MultiHead(MultiHeadPolicy::from_parsed(h, blob)?)
        } else {
            Self::DeltaNet(DeltaNetPolicy::from_parsed(h, blob)?)
        };
        if expected_in_dim != 0 && policy.input_dim() != expected_in_dim {
            return Err(PolicyError::InvalidShape(format!(
                "RuntimePolicy input_dim mismatch: checkpoint={}, expected={expected_in_dim}",
                policy.input_dim()
            )));
        }
        if schema.dim as usize != policy.input_dim() {
            return Err(bad(format!(
                "{} wide, the checkpoint input {}",
                schema.dim,
                policy.input_dim()
            )));
        }
        Ok((policy, schema))
    }

    /// Architecture family label (`"mingru"`, `"deltanet"`).
    #[inline]
    #[must_use]
    pub const fn arch_name(&self) -> &'static str {
        match self {
            Self::MultiHead(_) => "mingru",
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

    /// Allocate a reusable [`RuntimeState`].
    #[must_use]
    pub fn new_state(&self) -> RuntimeState {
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
                let dim = head_dim(
                    p.heads.get(head_idx).map(|h| h.num_actions),
                    p.heads.len(),
                    head_idx,
                    logits_out.len(),
                )?;
                p.head_logits(head_idx, st, &mut logits_out[..dim]);
                Ok(dim)
            }
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => {
                let dim = head_dim(
                    p.heads.get(head_idx).map(|h| h.num_actions),
                    p.heads.len(),
                    head_idx,
                    logits_out.len(),
                )?;
                p.head_logits(head_idx, st, &mut logits_out[..dim]);
                Ok(dim)
            }
            _ => Err(PolicyError::InvalidShape(format!(
                "head_logits requires MultiHead/DeltaNet + matching state (got {})",
                self.arch_name()
            ))),
        }
    }

    /// Advance `state` by one event and call `f(head_idx, head_output)` for every head
    /// (`scratch` must hold the widest head): the event-token terms when the checkpoint has
    /// them, plus `ev.fuse` and `loops` (`MinGRU`); a `DeltaNet` without event tokens runs its
    /// halting schedule ([`DeltaNetPolicy::step_halting`]). `0` heap allocations.
    ///
    /// # Errors
    /// A state of the wrong architecture or a too-small `scratch`.
    pub fn step_event<F: FnMut(usize, &[f32])>(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut RuntimeState,
        scratch: &mut [f32],
        mut f: F,
    ) -> Result<(), PolicyError> {
        match (self, &mut *state) {
            (Self::DeltaNet(p), RuntimeState::DeltaNet(st)) => {
                if p.event.is_some() {
                    p.step_event(obs, ev, st);
                } else {
                    p.step_halting(obs, st);
                }
            }
            (Self::MultiHead(p), RuntimeState::Recurrent(st)) => {
                p.step_event(obs, ev, st);
            }
            _ => {
                return Err(PolicyError::InvalidShape(
                    "RuntimeState variant does not match RuntimePolicy architecture".into(),
                ))
            }
        }
        for h in 0..self.num_heads() {
            let dim = self.head_logits(h, state, scratch)?;
            f(h, &scratch[..dim]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multihead::{DecisionHead, HeadKind};

    /// One plain step through [`RuntimePolicy::step_event`]; head 0's outputs into `out`.
    fn step(pol: &RuntimePolicy, obs: &[f32], st: &mut RuntimeState, out: &mut [f32]) {
        let ev = crate::events::EventInput {
            stream_id: 0,
            tenant_id: 0,
            dt_s: 0.0,
            emb_i8: None,
            fuse: &[],
        };
        let mut scratch = [0.0f32; 8];
        pol.step_event(obs, &ev, st, &mut scratch, |h, o| {
            if h == 0 {
                out.copy_from_slice(&o[..out.len()]);
            }
        })
        .unwrap();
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
        let mut st = pol.new_state();
        let mut out = [0.0f32; 3];
        step(&pol, &obs, &mut st, &mut out);
        for (got, want) in out.iter().zip(ref_out.iter()) {
            assert!(
                (got - want).abs() < 1e-6,
                "pure-continuous step mismatch: got {got}, want {want}"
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

        // 1. step_event steps the trunk; head_logits(1, ..) projects head 1
        let mut st = pol.new_state();
        let mut h0_out = [0.0f32; 2];
        step(&pol, &obs, &mut st, &mut h0_out);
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
    fn runtime_policy_loads_safetensors_with_a_schema_and_refuses_the_rest() {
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
        };

        let schema = crate::deltanet::test_schema(obs_dim);
        let bytes = dn.to_safetensors_bytes(&schema);
        let (pol, got) = RuntimePolicy::from_bytes(&bytes, obs_dim).unwrap();
        assert_eq!(got, schema);
        assert_eq!(pol.arch_name(), "deltanet");
        assert_eq!(pol.num_heads(), 2);
        assert_eq!(pol.head_output_dim(0), Some(3));
        assert_eq!(pol.head_output_dim(1), Some(2));
        assert_eq!(RuntimePolicy::from_bytes(&bytes, 0).unwrap().1, schema);

        let mut st = pol.new_state();
        let obs = [0.5f32, -0.25, 0.75, 1.0, -0.5, 0.25];
        let mut h0 = [0.0f32; 3];
        let mut h1 = [0.0f32; 2];
        step(&pol, &obs, &mut st, &mut h0);
        assert!(h0.iter().any(|&v| v.abs() > 1e-4));
        assert_eq!(pol.head_logits(1, &st, &mut h1).unwrap(), 2);
        assert!(h1.iter().any(|&v| v.abs() > 1e-4));

        let err = |b: &[u8], dim: usize| RuntimePolicy::from_bytes(b, dim).unwrap_err().to_string();
        assert!(err(&bytes, obs_dim + 1).contains("input_dim mismatch"));
        // A file whose schema is not as wide as its input.
        let narrow = dn.to_safetensors_bytes(&crate::deltanet::test_schema(obs_dim - 1));
        assert!(err(&narrow, 0).contains("input_schema"));
        // No embedded schema: the same file with the key renamed (same length, same offsets).
        let key = watt_train_schema::export::INPUT_SCHEMA.as_bytes();
        let at = bytes.windows(key.len()).position(|w| w == key).unwrap();
        let mut bare = bytes.clone();
        bare[at] = b'x';
        assert!(err(&bare, 0)
            .contains("checkpoint has no embedded input_schema; re-export it through the trainer"));
        // Not safetensors (an old binary payload), or safetensors of another arch.
        let unsupported = "unsupported checkpoint format: expected safetensors";
        let mut old = b"WRL6".to_vec();
        old.extend_from_slice(&[0u8; 64]);
        assert!(err(&old, 0).contains(unsupported));
        let arch = bytes.windows(8).position(|w| w == b"deltanet").unwrap();
        let mut other = bytes.clone();
        other[arch] = b'x';
        assert!(err(&other, 0).contains(unsupported));
    }
}
