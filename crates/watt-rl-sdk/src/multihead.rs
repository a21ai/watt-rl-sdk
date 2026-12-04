//! Unified Multi-Head `MinGRU` Policy (`PolicyV6`): one shared recurrent hidden
//! state `h_t` ("low-entropy carrier" of live business state) feeding `K` thin
//! named decision heads in a single zero-allocation pass.
//!
//! Examples across Watt verticals:
//! - **Shreddy's Tacos:** `["staffing", "reorder", "promo", "shrinkage"]`
//! - **ASG Glass:** `["dispatch", "pricing", "followup"]`
//! - **Clip-RL:** `["cut_start", "cut_end", "style", "caption", "audio", "hook"]`
//!
//! Uses the exact same interleaved 8-wide FMA kernels (`dot_f32_fma8`, `dot3_f32_fma8`,
//! `sigmoid`, `lerp`) as [`crate::MinGruPolicy`], running the shared trunk **ONCE** per
//! tick and projecting all `K` heads with `0` heap allocations.

use std::fs;
use std::path::Path;

use crate::policy::{
    align16, dot3_f32_fma8, dot4_f32_fma8, dot_batch4_f32_fma8, dot_f32_fma8, lerp, sigmoid,
    MinGruPolicy, MinGruState, PolicyError,
};

/// Operational safety-floor clamp for continuous policy outputs (`0` allocations).
///
/// Returns `(clamped_value, was_clamped)` so callers can log `record_flags::CLAMPED`
/// whenever a retention floor, OT cap, budget limit, or risk firewall overrides the raw
/// policy output.
#[inline]
#[must_use]
pub fn clamped_continuous(raw: f32, min: f32, max: f32) -> (f32, bool) {
    let clamped = raw.clamp(min, max);
    (clamped, (clamped - raw).abs() > 0.0 || !raw.is_finite())
}

/// Fixed-capacity stack-allocated action mask (`0` allocations) for operational constraints
/// (e.g. Shreddy's minimum staffing floor / OT cap, ASG crew caps, Quant spot no-short mask).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstraintMask<const MAX_ACTIONS: usize> {
    bits: [u8; MAX_ACTIONS],
    len: usize,
}

impl<const MAX_ACTIONS: usize> ConstraintMask<MAX_ACTIONS> {
    /// Start with all `num_actions` allowed (`1`).
    #[inline]
    #[must_use]
    pub const fn allow_all(num_actions: usize) -> Self {
        let len = if num_actions <= MAX_ACTIONS {
            num_actions
        } else {
            MAX_ACTIONS
        };
        Self {
            bits: [1u8; MAX_ACTIONS],
            len,
        }
    }

    /// Block action `idx` (`0`).
    #[inline]
    pub fn forbid(&mut self, idx: usize) {
        if idx < self.len {
            self.bits[idx] = 0;
        }
    }

    /// Allow action `idx` (`1`).
    #[inline]
    pub fn allow(&mut self, idx: usize) {
        if idx < self.len {
            self.bits[idx] = 1;
        }
    }

    /// Returns `true` if action `idx` is allowed.
    #[inline]
    #[must_use]
    pub const fn is_allowed(&self, idx: usize) -> bool {
        idx < self.len && self.bits[idx] != 0
    }

    /// Borrow the active `&[u8]` mask slice for `DecisionHead::argmax_masked` / `softmax_probs`.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.bits[..self.len]
    }
}

/// Binary magic header for `PolicyV6` checkpoints (`"WRL6"`).
pub const POLICY_V6_MAGIC: [u8; 4] = *b"WRL6";

/// Output semantics for a [`DecisionHead`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum HeadKind {
    /// Categorical discrete action head (logits -> argmax / masked softmax).
    #[default]
    Discrete = 0,
    /// Calibrated binary or multi-label probability head (logits -> elementwise sigmoid).
    BinarySigmoid = 1,
    /// Continuous scalar/vector regression head (e.g. Kelly sizing, demand, reorder qty).
    Continuous = 2,
    /// Listwise ranking head (`v0.10.0`): one score per candidate slot, softmax within the
    /// valid candidates of a decision (trained with ListNet cross-entropy). Use
    /// [`listwise_probs_into`] at inference.
    Listwise = 3,
}

/// Softmax over the first `n_valid` listwise scores into `out` (`0` allocations); slots past
/// `n_valid` get probability 0.
pub fn listwise_probs_into(scores: &[f32], n_valid: usize, out: &mut [f32]) {
    let n = n_valid.min(scores.len()).min(out.len());
    for o in out.iter_mut() {
        *o = 0.0;
    }
    if n == 0 {
        return;
    }
    let max = scores[..n]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (o, &v) in out[..n].iter_mut().zip(&scores[..n]) {
        *o = (v - max).exp();
        sum += *o;
    }
    if sum > 0.0 && sum.is_finite() {
        for o in &mut out[..n] {
            *o /= sum;
        }
    }
}

impl HeadKind {
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Discrete),
            1 => Some(Self::BinarySigmoid),
            2 => Some(Self::Continuous),
            3 => Some(Self::Listwise),
            _ => None,
        }
    }
}

/// One thin linear decision head attached to the shared `MinGRU` trunk.
#[derive(Debug, Clone)]
pub struct DecisionHead {
    pub name: String,
    pub kind: HeadKind,
    pub num_actions: usize,
    /// Row-major `[num_actions, hidden]` weight matrix.
    pub weight: Vec<f32>,
    /// Bias vector `[num_actions]`.
    pub bias: Vec<f32>,
}

impl DecisionHead {
    /// Create a validated discrete decision head (backwards-compatible with v0.2).
    pub fn new(
        name: impl Into<String>,
        num_actions: usize,
        hidden: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, PolicyError> {
        Self::with_kind(name, HeadKind::Discrete, num_actions, hidden, weight, bias)
    }

    /// Create a validated decision head with explicit [`HeadKind`] (`Discrete`, `BinarySigmoid`, or `Continuous`).
    pub fn with_kind(
        name: impl Into<String>,
        kind: HeadKind,
        num_actions: usize,
        hidden: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, PolicyError> {
        if num_actions == 0 {
            return Err(PolicyError::InvalidShape(
                "head num_actions must be > 0".into(),
            ));
        }
        if weight.len() != num_actions * hidden {
            return Err(PolicyError::InvalidShape(format!(
                "head weight len {} != {} * {}",
                weight.len(),
                num_actions,
                hidden
            )));
        }
        if bias.len() != num_actions {
            return Err(PolicyError::InvalidShape(format!(
                "head bias len {} != {}",
                bias.len(),
                num_actions
            )));
        }
        Ok(Self {
            name: name.into(),
            kind,
            num_actions,
            weight,
            bias,
        })
    }

    /// Compute raw linear logits / regression outputs for this head from trunk output `x` (`0` allocations).
    #[inline]
    pub fn project(&self, x: &[f32], logits_out: &mut [f32]) {
        let h = x.len();
        let n = self.num_actions;
        debug_assert!(logits_out.len() >= n);
        let mut a = 0usize;
        while a + 4 <= n {
            let b0 = a * h;
            let (d0, d1, d2, d3) = dot4_f32_fma8(
                &self.weight[b0..b0 + h],
                &self.weight[b0 + h..b0 + 2 * h],
                &self.weight[b0 + 2 * h..b0 + 3 * h],
                &self.weight[b0 + 3 * h..b0 + 4 * h],
                x,
            );
            logits_out[a] = d0 + self.bias[a];
            logits_out[a + 1] = d1 + self.bias[a + 1];
            logits_out[a + 2] = d2 + self.bias[a + 2];
            logits_out[a + 3] = d3 + self.bias[a + 3];
            a += 4;
        }
        while a < n {
            let row = &self.weight[a * h..(a + 1) * h];
            logits_out[a] = dot_f32_fma8(row, x) + self.bias[a];
            a += 1;
        }
    }

    /// Greedy argmax action directly from trunk output `x` (`0` allocations, no logit buffer needed).
    #[inline]
    #[must_use]
    pub fn argmax(&self, x: &[f32]) -> usize {
        let h = x.len();
        let n = self.num_actions;
        let mut best_a = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        let mut a = 0usize;
        while a + 4 <= n {
            let b0 = a * h;
            let (d0, d1, d2, d3) = dot4_f32_fma8(
                &self.weight[b0..b0 + h],
                &self.weight[b0 + h..b0 + 2 * h],
                &self.weight[b0 + 2 * h..b0 + 3 * h],
                &self.weight[b0 + 3 * h..b0 + 4 * h],
                x,
            );
            let vals = [
                d0 + self.bias[a],
                d1 + self.bias[a + 1],
                d2 + self.bias[a + 2],
                d3 + self.bias[a + 3],
            ];
            for (k, &v) in vals.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_a = a + k;
                }
            }
            a += 4;
        }
        while a < n {
            let v = dot_f32_fma8(&self.weight[a * h..(a + 1) * h], x) + self.bias[a];
            if v > best_v {
                best_v = v;
                best_a = a;
            }
            a += 1;
        }
        best_a
    }

    /// Action-masked greedy argmax (`mask[a] != 0` means valid; `0` allocations).
    ///
    /// Falls back to unmasked [`Self::argmax`] if every action in `mask` is `0`.
    #[inline]
    #[must_use]
    pub fn argmax_masked(&self, x: &[f32], mask: &[u8]) -> usize {
        let h = x.len();
        let n = self.num_actions.min(mask.len());
        let mut best_a = usize::MAX;
        let mut best_v = f32::NEG_INFINITY;
        let mut a = 0usize;
        while a + 4 <= n {
            let m0 = mask[a];
            let m1 = mask[a + 1];
            let m2 = mask[a + 2];
            let m3 = mask[a + 3];
            if m0 != 0 && m1 != 0 && m2 != 0 && m3 != 0 {
                // Fast 4-row fused path: load `x` ONCE across 4 valid weight rows.
                let b0 = a * h;
                let (d0, d1, d2, d3) = dot4_f32_fma8(
                    &self.weight[b0..b0 + h],
                    &self.weight[b0 + h..b0 + 2 * h],
                    &self.weight[b0 + 2 * h..b0 + 3 * h],
                    &self.weight[b0 + 3 * h..b0 + 4 * h],
                    x,
                );
                let vals = [
                    d0 + self.bias[a],
                    d1 + self.bias[a + 1],
                    d2 + self.bias[a + 2],
                    d3 + self.bias[a + 3],
                ];
                for (k, &v) in vals.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_a = a + k;
                    }
                }
            } else if (m0 | m1 | m2 | m3) != 0 {
                for k in 0..4 {
                    if mask[a + k] != 0 {
                        let idx = a + k;
                        let v =
                            dot_f32_fma8(&self.weight[idx * h..(idx + 1) * h], x) + self.bias[idx];
                        if v > best_v {
                            best_v = v;
                            best_a = idx;
                        }
                    }
                }
            }
            a += 4;
        }
        while a < n {
            if mask[a] != 0 {
                let v = dot_f32_fma8(&self.weight[a * h..(a + 1) * h], x) + self.bias[a];
                if v > best_v {
                    best_v = v;
                    best_a = a;
                }
            }
            a += 1;
        }
        if best_a == usize::MAX {
            self.argmax(x)
        } else {
            best_a
        }
    }

    /// Numerically stable temperature-scaled softmax with optional action mask (`0` allocations).
    #[inline]
    pub fn softmax_probs(
        &self,
        x: &[f32],
        temperature: f32,
        mask: Option<&[u8]>,
        probs_out: &mut [f32],
    ) {
        let inv_t = if temperature > 1e-6 {
            1.0 / temperature
        } else {
            1.0
        };
        let n = self.num_actions;
        debug_assert!(probs_out.len() >= n);
        let out = &mut probs_out[..n];
        self.project(x, out);

        let mut max_v = f32::NEG_INFINITY;
        if let Some(m) = mask {
            for (a, v) in out.iter_mut().enumerate() {
                if m.get(a).copied().unwrap_or(0) != 0 {
                    *v *= inv_t;
                    if *v > max_v {
                        max_v = *v;
                    }
                } else {
                    *v = f32::NEG_INFINITY;
                }
            }
        } else {
            for v in out.iter_mut() {
                *v *= inv_t;
                if *v > max_v {
                    max_v = *v;
                }
            }
        }
        let mut sum = 0.0f32;
        for v in out.iter_mut() {
            if *v == f32::NEG_INFINITY {
                *v = 0.0;
            } else {
                let e = crate::policy::fast_exp_neg_accurate(max_v - *v);
                *v = e;
                sum += e;
            }
        }
        if sum > 0.0 {
            let inv_sum = 1.0 / sum;
            for v in out.iter_mut() {
                *v *= inv_sum;
            }
        }
    }

    /// Elementwise calibrated sigmoid probabilities (`0` allocations).
    ///
    /// Ideal for multi-label classification and binary AUC heads (e.g. ASG Stefan-Voice / Spam).
    #[inline]
    pub fn sigmoid_probs(&self, x: &[f32], probs_out: &mut [f32]) {
        self.project(x, probs_out);
        for out in probs_out.iter_mut().take(self.num_actions) {
            *out = sigmoid(*out);
        }
    }

    /// Continuous regression outputs (`0` allocations; alias for linear projection).
    #[inline]
    pub fn predict_continuous(&self, x: &[f32], out: &mut [f32]) {
        self.project(x, out);
    }
}

/// Shared `MinGRU` trunk + `K` thin decision heads (`PolicyV6`).
#[derive(Debug, Clone)]
pub struct MultiHeadPolicy {
    pub obs_dim: usize,
    pub hidden: usize,
    pub num_layers: usize,
    /// Encoder `[hidden, obs_dim]` + bias `[hidden]`.
    pub enc_w: Vec<f32>,
    pub enc_b: Vec<f32>,
    /// Contiguous interleaved MinGRU weights `[num_layers * 3 * hidden * hidden]`
    /// matching [`crate::MinGruPolicy`] cache layout (`[hidden_row_h, gate_row_h, proj_row_h]`).
    pub layers_interleaved: Vec<f32>,
    /// Contiguous per-layer bias `[num_layers * 3 * hidden]`.
    pub layers_bias: Vec<f32>,
    /// Decision heads sharing the single recurrent state `h_t`.
    pub heads: Vec<DecisionHead>,
    /// Optional scalar value head `[hidden]` + bias.
    pub value_w: Vec<f32>,
    pub value_b: f32,
    /// Universal event-token embeddings ([`crate::events`]), added to the encoder output
    /// before layer 0 ([`Self::step_event`]). Only safetensors checkpoints carry them.
    pub event: Option<crate::events::EventEmbeddings>,
    /// Trunk ticks per event in [`Self::step_event`] (`--loops`; `1` = one pass).
    pub loops: u8,
}

impl MultiHeadPolicy {
    /// Construct a validated `PolicyV6` from raw encoder, MinGRU layers, and heads.
    ///
    /// `layers_w` expects `[num_layers][3 * hidden * hidden]` in standard stacked order
    /// (`[hidden(H*H), gate(H*H), proj(H*H)]`); this constructor interleaves rows once
    /// for optimal sequential L1/L2 prefetching during inference.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        obs_dim: usize,
        hidden: usize,
        num_layers: usize,
        enc_w: Vec<f32>,
        enc_b: Vec<f32>,
        layers_w: Vec<Vec<f32>>,
        layers_bias: Vec<Vec<f32>>,
        heads: Vec<DecisionHead>,
        value_w: Vec<f32>,
        value_b: f32,
    ) -> Result<Self, PolicyError> {
        if obs_dim == 0 || hidden == 0 || num_layers == 0 || heads.is_empty() {
            return Err(PolicyError::InvalidShape(
                "obs_dim, hidden, num_layers, and heads must be non-zero".into(),
            ));
        }
        if enc_w.len() != hidden * obs_dim || enc_b.len() != hidden {
            return Err(PolicyError::InvalidShape("encoder shape mismatch".into()));
        }
        if layers_w.len() != num_layers || layers_bias.len() != num_layers {
            return Err(PolicyError::InvalidShape("layer count mismatch".into()));
        }
        if !value_w.is_empty() && value_w.len() != hidden {
            return Err(PolicyError::InvalidShape("value_w len != hidden".into()));
        }

        let hh = hidden * hidden;
        let mut layers_interleaved = Vec::with_capacity(num_layers * 3 * hh);
        let mut flat_layers_bias = Vec::with_capacity(num_layers * 3 * hidden);
        for (l, (w, b)) in layers_w.into_iter().zip(layers_bias).enumerate() {
            if w.len() != 3 * hh || b.len() != 3 * hidden {
                return Err(PolicyError::InvalidShape(format!(
                    "layer {l} shape mismatch"
                )));
            }
            for row in 0..hidden {
                layers_interleaved.extend_from_slice(&w[row * hidden..(row + 1) * hidden]);
                layers_interleaved
                    .extend_from_slice(&w[hh + row * hidden..hh + (row + 1) * hidden]);
                layers_interleaved
                    .extend_from_slice(&w[2 * hh + row * hidden..2 * hh + (row + 1) * hidden]);
            }
            flat_layers_bias.extend_from_slice(&b);
        }

        Ok(Self {
            obs_dim,
            hidden,
            num_layers,
            enc_w,
            enc_b,
            layers_interleaved,
            layers_bias: flat_layers_bias,
            heads,
            value_w,
            value_b,
            event: None,
            loops: 1,
        })
    }

    /// Allocate a matching [`MinGruState`] sized for this policy's shared trunk + largest head.
    #[must_use]
    pub fn new_state(&self) -> MinGruState {
        let max_act = self.heads.iter().map(|h| h.num_actions).max().unwrap_or(1);
        MinGruState::with_dims(self.num_layers, self.hidden, max_act)
    }

    /// Look up a head index by name (e.g. `"staffing"`, `"dispatch"`).
    #[inline]
    #[must_use]
    pub fn head_index(&self, name: &str) -> Option<usize> {
        self.heads.iter().position(|h| h.name == name)
    }

    /// Advance the shared `MinGRU` trunk by ONE step (`0` heap allocations).
    ///
    /// Matches PufferLib 4.0 `MinGruPolicy::forward_backbone` bit-for-bit when biases are zero:
    /// linear encoder + Feng et al. MinGRU (`g(x) = x + 0.5 if x >= 0 else sigmoid(x)`) +
    /// sigmoid residual output gate (`proj_sig * h_t + (1 - proj_sig) * x_in`).
    ///
    /// After this returns, `state.hidden` holds the updated recurrent carrier `h_t`
    /// and `state.x` holds the trunk output feature vector ready for any/all heads.
    #[inline]
    pub fn step_trunk(&self, obs: &[f32], state: &mut MinGruState) {
        let h_dim = self.hidden;
        let o_dim = self.obs_dim;
        assert!(
            obs.len() >= o_dim,
            "obs len {} < obs_dim {}",
            obs.len(),
            o_dim
        );
        assert!(
            state.hidden.len() >= self.num_layers * h_dim && state.x.len() >= h_dim,
            "state dims smaller than policy dims"
        );
        self.encode(&obs[..o_dim], state);
        self.run_layers(state);
    }

    /// One event (`v0.11`): `loops` ticks of encoder + event-token terms + layers. Without
    /// event embeddings and with `loops == 1` this equals [`Self::step_trunk`]
    /// (`0` heap allocations).
    pub fn step_event(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut MinGruState,
    ) {
        assert!(
            obs.len() >= self.obs_dim,
            "obs len {} < obs_dim {}",
            obs.len(),
            self.obs_dim
        );
        for _ in 0..self.loops.max(1) {
            self.encode(&obs[..self.obs_dim], state);
            if let Some(e) = &self.event {
                e.add_into(&mut state.x, ev);
            }
            self.run_layers(state);
        }
    }

    /// Linear encoder into `state.x`.
    #[inline]
    fn encode(&self, obs: &[f32], state: &mut MinGruState) {
        let h_dim = self.hidden;
        let o_dim = self.obs_dim;
        // 1. Linear encoder: x = obs @ enc_w^T + enc_b (4-row simultaneous 8-wide FMA).
        let mut row = 0usize;
        while row + 4 <= h_dim {
            let b0 = row * o_dim;
            let (d0, d1, d2, d3) = dot4_f32_fma8(
                &self.enc_w[b0..b0 + o_dim],
                &self.enc_w[b0 + o_dim..b0 + 2 * o_dim],
                &self.enc_w[b0 + 2 * o_dim..b0 + 3 * o_dim],
                &self.enc_w[b0 + 3 * o_dim..b0 + 4 * o_dim],
                obs,
            );
            state.x[row] = d0 + self.enc_b[row];
            state.x[row + 1] = d1 + self.enc_b[row + 1];
            state.x[row + 2] = d2 + self.enc_b[row + 2];
            state.x[row + 3] = d3 + self.enc_b[row + 3];
            row += 4;
        }
        while row < h_dim {
            let w_row = &self.enc_w[row * o_dim..(row + 1) * o_dim];
            state.x[row] = dot_f32_fma8(w_row, obs) + self.enc_b[row];
            row += 1;
        }
    }

    /// The stacked MinGRU layers over `state.x`.
    #[inline]
    fn run_layers(&self, state: &mut MinGruState) {
        let h_dim = self.hidden;
        // 2. Stacked fused MinGRU layers: 3-row 16-wide FMA (12 NEON accumulators, zero spills).
        let row_triple = 3 * h_dim;
        let layer_w_stride = h_dim * row_triple;
        for l in 0..self.num_layers {
            let inter = &self.layers_interleaved[l * layer_w_stride..(l + 1) * layer_w_stride];
            let bias = &self.layers_bias[l * row_triple..(l + 1) * row_triple];
            let st_base = l * h_dim;
            let x_slice = &state.x[..h_dim];
            let s_slice = &mut state.hidden[st_base..st_base + h_dim];
            let next_slice = &mut state.next_x[..h_dim];
            let b_h = &bias[..h_dim];
            let b_g = &bias[h_dim..2 * h_dim];
            let b_p = &bias[2 * h_dim..row_triple];

            for ((((w_triple, s_slot), nx_slot), &x_val), ((&bh, &bg), &bp)) in inter
                .chunks_exact(row_triple)
                .zip(s_slice.iter_mut())
                .zip(next_slice.iter_mut())
                .zip(x_slice.iter())
                .zip(b_h.iter().zip(b_g.iter()).zip(b_p.iter()))
            {
                let (dh, dg, dp) = dot3_f32_fma8(
                    &w_triple[..h_dim],
                    &w_triple[h_dim..2 * h_dim],
                    &w_triple[2 * h_dim..row_triple],
                    x_slice,
                );
                let hidden = dh + bh;
                let gate_sig = sigmoid(dg + bg);
                let hidden_tilde = if hidden >= 0.0 {
                    hidden + 0.5
                } else {
                    sigmoid(hidden)
                };
                let mingru_out = lerp(*s_slot, hidden_tilde, gate_sig);
                *s_slot = mingru_out;
                let proj_sig = sigmoid(dp + bp);
                *nx_slot = proj_sig.mul_add(mingru_out, (1.0 - proj_sig) * x_val);
            }
            std::mem::swap(&mut state.x, &mut state.next_x);
        }
    }

    /// Advance 4 independent [`MinGruState`]s simultaneously in a single pass over the shared
    /// weights (`4×` less weight memory bandwidth, `0` heap allocations, bit-for-bit identical
    /// to calling [`Self::step_trunk`] 4 times).
    #[inline]
    pub fn step_trunk_batch4(&self, obs: [&[f32]; 4], states: [&mut MinGruState; 4]) {
        let h_dim = self.hidden;
        let o_dim = self.obs_dim;
        let [o0, o1, o2, o3] = obs;
        let [s0, s1, s2, s3] = states;
        assert!(
            o0.len() >= o_dim && o1.len() >= o_dim && o2.len() >= o_dim && o3.len() >= o_dim,
            "obs len < obs_dim {o_dim}"
        );
        let o0 = &o0[..o_dim];
        let o1 = &o1[..o_dim];
        let o2 = &o2[..o_dim];
        let o3 = &o3[..o_dim];

        // 1. Batched linear encoder: each enc_w row read ONCE for all 4 candidates.
        for (row, (w_row, &b)) in self
            .enc_w
            .chunks_exact(o_dim)
            .zip(self.enc_b.iter())
            .enumerate()
        {
            let (d0, d1, d2, d3) = dot_batch4_f32_fma8(w_row, o0, o1, o2, o3);
            s0.x[row] = d0 + b;
            s1.x[row] = d1 + b;
            s2.x[row] = d2 + b;
            s3.x[row] = d3 + b;
        }

        // 2. Batched MinGRU layers: each interleaved weight triple read ONCE for all 4 candidates.
        let row_triple = 3 * h_dim;
        let layer_w_stride = h_dim * row_triple;
        for l in 0..self.num_layers {
            let inter = &self.layers_interleaved[l * layer_w_stride..(l + 1) * layer_w_stride];
            let bias = &self.layers_bias[l * row_triple..(l + 1) * row_triple];
            let st_base = l * h_dim;
            let b_h = &bias[..h_dim];
            let b_g = &bias[h_dim..2 * h_dim];
            let b_p = &bias[2 * h_dim..row_triple];

            let x0 = &s0.x[..h_dim];
            let x1 = &s1.x[..h_dim];
            let x2 = &s2.x[..h_dim];
            let x3 = &s3.x[..h_dim];

            for (row, w_triple) in inter.chunks_exact(row_triple).enumerate() {
                let wh = &w_triple[..h_dim];
                let wg = &w_triple[h_dim..2 * h_dim];
                let wp = &w_triple[2 * h_dim..row_triple];
                let (dh0, dh1, dh2, dh3) = dot_batch4_f32_fma8(wh, x0, x1, x2, x3);
                let (dg0, dg1, dg2, dg3) = dot_batch4_f32_fma8(wg, x0, x1, x2, x3);
                let (dp0, dp1, dp2, dp3) = dot_batch4_f32_fma8(wp, x0, x1, x2, x3);

                let bh = b_h[row];
                let bg = b_g[row];
                let bp = b_p[row];
                let st_idx = st_base + row;

                #[inline(always)]
                #[allow(clippy::too_many_arguments)]
                fn mingru_cell(
                    dh: f32,
                    dg: f32,
                    dp: f32,
                    bh: f32,
                    bg: f32,
                    bp: f32,
                    prev_h: f32,
                    x_val: f32,
                ) -> (f32, f32) {
                    let hidden = dh + bh;
                    let gate_sig = sigmoid(dg + bg);
                    let hidden_tilde = if hidden >= 0.0 {
                        hidden + 0.5
                    } else {
                        sigmoid(hidden)
                    };
                    let mingru_out = lerp(prev_h, hidden_tilde, gate_sig);
                    let proj_sig = sigmoid(dp + bp);
                    let next_x = proj_sig.mul_add(mingru_out, (1.0 - proj_sig) * x_val);
                    (mingru_out, next_x)
                }

                let (m0, n0) = mingru_cell(dh0, dg0, dp0, bh, bg, bp, s0.hidden[st_idx], x0[row]);
                s0.hidden[st_idx] = m0;
                s0.next_x[row] = n0;

                let (m1, n1) = mingru_cell(dh1, dg1, dp1, bh, bg, bp, s1.hidden[st_idx], x1[row]);
                s1.hidden[st_idx] = m1;
                s1.next_x[row] = n1;

                let (m2, n2) = mingru_cell(dh2, dg2, dp2, bh, bg, bp, s2.hidden[st_idx], x2[row]);
                s2.hidden[st_idx] = m2;
                s2.next_x[row] = n2;

                let (m3, n3) = mingru_cell(dh3, dg3, dp3, bh, bg, bp, s3.hidden[st_idx], x3[row]);
                s3.hidden[st_idx] = m3;
                s3.next_x[row] = n3;
            }
            std::mem::swap(&mut s0.x, &mut s0.next_x);
            std::mem::swap(&mut s1.x, &mut s1.next_x);
            std::mem::swap(&mut s2.x, &mut s2.next_x);
            std::mem::swap(&mut s3.x, &mut s3.next_x);
        }
    }

    /// Advance the shared `MinGRU` trunk with adaptive looped depth (`1..=max_loops` internal
    /// refinement ticks reusing the exact same recurrent weights; `0` extra parameters, `0` allocs).
    ///
    /// Runs tick 1, checks the primary discrete head's softmax margin (`top1 - top2`) using
    /// `logits_scratch`, and continues ticking until either `margin >= cfg.margin_threshold`
    /// (after at least `cfg.min_loops` ticks) or `cfg.max_loops` is reached.
    #[inline]
    pub fn step_looped(
        &self,
        obs: &[f32],
        state: &mut MinGruState,
        cfg: crate::ttc::LoopedStepConfig,
        logits_scratch: &mut [f32],
    ) -> crate::ttc::LoopedStepReport {
        let min_loops = cfg.min_loops.clamp(1, 8);
        let max_loops = cfg.max_loops.clamp(min_loops, 8);
        let primary_discrete = self
            .heads
            .iter()
            .position(|h| h.kind == HeadKind::Discrete && h.num_actions >= 2);

        let compute_margin = |state: &MinGruState, scratch: &mut [f32]| -> f32 {
            let Some(hi) = primary_discrete else {
                return 1.0;
            };
            let n = self.heads[hi].num_actions;
            if scratch.len() < n {
                return 1.0;
            }
            self.heads[hi].project(&state.x[..self.hidden], &mut scratch[..n]);
            let eff_n = cfg
                .primary_head_len
                .filter(|&k| k > 0 && k <= n)
                .unwrap_or(n);
            crate::ttc::softmax_top2_margin(&scratch[..eff_n]).2
        };

        self.step_trunk(obs, state);
        let initial_margin = compute_margin(state, logits_scratch);
        let mut final_margin = initial_margin;
        let mut loops_used = 1u8;

        while loops_used < max_loops
            && (loops_used < min_loops || final_margin < cfg.margin_threshold)
        {
            self.step_trunk(obs, state);
            final_margin = compute_margin(state, logits_scratch);
            loops_used += 1;
        }

        crate::ttc::LoopedStepReport {
            loops_used,
            initial_margin,
            final_margin,
        }
    }

    /// Run the shared trunk ONCE and compute greedy actions for ALL `K` heads (`0` allocations).
    ///
    /// Writes `min(out_actions.len(), self.heads.len())` actions and returns the count written.
    #[inline]
    pub fn forward_all(
        &self,
        obs: &[f32],
        state: &mut MinGruState,
        out_actions: &mut [i32],
    ) -> usize {
        self.step_trunk(obs, state);
        let k = out_actions.len().min(self.heads.len());
        for (head, slot) in self.heads.iter().take(k).zip(out_actions.iter_mut()) {
            *slot = head.argmax(&state.x) as i32;
        }
        k
    }

    /// Project logits for a specific head `head_idx` after [`Self::step_trunk`] (`0` allocations).
    #[inline]
    pub fn head_logits(
        &self,
        head_idx: usize,
        state: &MinGruState,
        logits_out: &mut [f32],
    ) -> bool {
        let Some(head) = self.heads.get(head_idx) else {
            return false;
        };
        head.project(&state.x[..self.hidden], logits_out);
        true
    }

    /// Action-masked greedy argmax for `head_idx` after [`Self::step_trunk`] (`0` allocations).
    #[inline]
    #[must_use]
    pub fn head_argmax_masked(
        &self,
        head_idx: usize,
        state: &MinGruState,
        mask: &[u8],
    ) -> Option<usize> {
        self.heads
            .get(head_idx)
            .map(|h| h.argmax_masked(&state.x[..self.hidden], mask))
    }

    /// Temperature-scaled (optionally masked) softmax probabilities for `head_idx` (`0` allocations).
    #[inline]
    pub fn head_softmax_probs(
        &self,
        head_idx: usize,
        state: &MinGruState,
        temperature: f32,
        mask: Option<&[u8]>,
        probs_out: &mut [f32],
    ) -> bool {
        let Some(head) = self.heads.get(head_idx) else {
            return false;
        };
        head.softmax_probs(&state.x[..self.hidden], temperature, mask, probs_out);
        true
    }

    /// Calibrated elementwise sigmoid probabilities for `head_idx` (`0` allocations).
    #[inline]
    pub fn head_sigmoid_probs(
        &self,
        head_idx: usize,
        state: &MinGruState,
        probs_out: &mut [f32],
    ) -> bool {
        let Some(head) = self.heads.get(head_idx) else {
            return false;
        };
        head.sigmoid_probs(&state.x[..self.hidden], probs_out);
        true
    }

    /// Continuous regression outputs for `head_idx` (`0` allocations).
    #[inline]
    pub fn head_continuous(&self, head_idx: usize, state: &MinGruState, out: &mut [f32]) -> bool {
        let Some(head) = self.heads.get(head_idx) else {
            return false;
        };
        head.predict_continuous(&state.x[..self.hidden], out);
        true
    }

    /// Continuous regression outputs guarded against `NaN`/`Inf` and out-of-range collapse
    /// (`0` allocations). Returns `None` if `head_idx` is out of range.
    #[inline]
    pub fn head_continuous_guarded(
        &self,
        head_idx: usize,
        state: &MinGruState,
        bounds: &[crate::guard::OutputBound],
        out: &mut [f32],
    ) -> Option<crate::guard::GuardReport> {
        if !self.head_continuous(head_idx, state, out) {
            return None;
        }
        Some(crate::guard::guard_continuous_outputs(out, bounds))
    }

    /// Replay historical `(stream_id, obs)` steps into `state` so a freshly started or
    /// restarted pod NEVER serves from a cold all-zero `MinGruState`, while filtering out
    /// unrelated streams (e.g. high-frequency camera SSL ticks) via `stream_mask` (`0` allocs).
    pub fn warmup_from_tape<'a, I>(
        &self,
        state: &mut MinGruState,
        steps: I,
        stream_mask: u64,
        min_warmup_steps: usize,
    ) -> crate::guard::WarmupReport
    where
        I: IntoIterator<Item = (u8, &'a [f32])>,
    {
        let mut replayed = 0usize;
        let mut skipped = 0usize;
        for (stream_id, obs) in steps {
            let bit = if stream_id < 64 { 1u64 << stream_id } else { 0 };
            if (stream_mask & bit) == 0 || obs.len() != self.obs_dim {
                skipped += 1;
                continue;
            }
            self.step_trunk(obs, state);
            replayed += 1;
        }
        crate::guard::WarmupReport {
            steps_replayed: replayed,
            steps_skipped: skipped,
            is_warm: replayed >= min_warmup_steps,
        }
    }

    /// Deserialize a `WRL6` binary and refuse to load if its `WMD1` footer carries a
    /// non-zero `schema_hash` that disagrees with `expected_schema_hash`.
    pub fn from_bytes_verified(
        bytes: &[u8],
        expected_schema_hash: u64,
    ) -> Result<(Self, Option<crate::meta::PolicyMetadata>), PolicyError> {
        let meta = crate::meta::PolicyMetadata::strip_from(bytes).map(|(_, m)| m);
        if let Some(m) = meta {
            if m.schema_hash != 0
                && expected_schema_hash != 0
                && m.schema_hash != expected_schema_hash
            {
                return Err(PolicyError::InvalidShape(format!(
                    "policy schema_hash mismatch: checkpoint=0x{:016x}, runtime=0x{:016x}",
                    m.schema_hash, expected_schema_hash
                )));
            }
        }
        let policy = Self::from_bytes(bytes)?;
        Ok((policy, meta))
    }

    /// Compute the scalar value estimate after [`Self::step_trunk`] (`0` allocations).
    #[inline]
    #[must_use]
    pub fn value(&self, state: &MinGruState) -> f32 {
        if self.value_w.is_empty() {
            0.0
        } else {
            dot_f32_fma8(&self.value_w, &state.x) + self.value_b
        }
    }

    /// The stacked `[hidden, gate, proj]` rows of layer `l` (`[3H, H]`, out × in).
    fn stacked_layer(&self, l: usize) -> Vec<f32> {
        let h = self.hidden;
        let stride = 3 * h;
        let inter = &self.layers_interleaved[l * h * stride..(l + 1) * h * stride];
        let mut out = vec![0.0f32; 3 * h * h];
        for (row, tri) in inter.chunks_exact(stride).enumerate() {
            for b in 0..3 {
                out[(b * h + row) * h..(b * h + row + 1) * h]
                    .copy_from_slice(&tri[b * h..(b + 1) * h]);
            }
        }
        out
    }

    /// `watt-train` safetensors (`arch="mingru"`, `v0.11`): every weight `[in, out]` row-major.
    ///
    /// - `enc.weight [obs_dim, H]`, `enc.bias [H]` (raw features only);
    /// - `layers.{l}.mingru.weight [H, 3H]` (output columns `[hidden | gate | proj]`),
    ///   `layers.{l}.mingru.bias [3H]`;
    /// - `actor.{k}.weight [H, A_k]` + `.bias`, optional `critic.weight [H, 1]` + `.bias`;
    /// - optional `event.*` (as DeltaNet).
    ///
    /// Metadata: `arch`, `obs_dim`, `hidden`, `layers`, `loops`, `head_names`, `head_kinds`,
    /// `schema_hash` (when non-zero), `event_*`.
    #[must_use]
    pub fn to_safetensors_bytes(&self, schema_hash: u64) -> Vec<u8> {
        use crate::deltanet::{
            push_actor_tensors, push_event_meta, push_event_tensors, push_head_meta,
            serialize_safetensors, transpose_2d,
        };
        use std::fmt::Write as _;
        let h = self.hidden;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            (
                "enc.weight".into(),
                vec![self.obs_dim, h],
                transpose_2d(&self.enc_w, h, self.obs_dim),
            ),
            ("enc.bias".into(), vec![h], self.enc_b.clone()),
        ];
        for l in 0..self.num_layers {
            tensors.push((
                format!("layers.{l}.mingru.weight"),
                vec![h, 3 * h],
                transpose_2d(&self.stacked_layer(l), 3 * h, h),
            ));
            tensors.push((
                format!("layers.{l}.mingru.bias"),
                vec![3 * h],
                self.layers_bias[l * 3 * h..(l + 1) * 3 * h].to_vec(),
            ));
        }
        push_actor_tensors(&mut tensors, &self.heads, h);
        if !self.value_w.is_empty() {
            tensors.push(("critic.weight".into(), vec![h, 1], self.value_w.clone()));
            tensors.push(("critic.bias".into(), vec![1], vec![self.value_b]));
        }
        if let Some(ev) = &self.event {
            push_event_tensors(&mut tensors, ev);
        }
        let mut hdr = String::with_capacity(512);
        let _ = write!(
            hdr,
            "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"{}\",\"hidden\":\"{h}\",\"layers\":\"{}\",\"loops\":\"{}\"",
            self.obs_dim,
            self.num_layers,
            self.loops.max(1)
        );
        if schema_hash != 0 {
            let _ = write!(hdr, ",\"schema_hash\":\"0x{schema_hash:016x}\"");
        }
        push_head_meta(&mut hdr, &self.heads);
        if let Some(ev) = &self.event {
            push_event_meta(&mut hdr, ev);
        }
        serialize_safetensors(hdr, &tensors)
    }

    /// Parse [`Self::to_safetensors_bytes`] output (and `watt-train`'s MinGRU export).
    ///
    /// # Errors
    /// Not `arch="mingru"`, missing or mis-shaped tensors.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        use crate::deltanet::{
            parse_meta_usize, read_actor_heads, read_event_tensors, read_f32_tensor,
            split_safetensors, transpose_2d,
        };
        let (parsed, blob) = split_safetensors(bytes)?;
        if parsed.meta.get("arch").map(String::as_str) != Some("mingru") {
            return Err(PolicyError::InvalidShape(format!(
                "safetensors __metadata__.arch is not 'mingru' (got {:?})",
                parsed.meta.get("arch")
            )));
        }
        let obs_dim = parse_meta_usize(&parsed.meta, "obs_dim")?;
        let h = parse_meta_usize(&parsed.meta, "hidden")?;
        let layers = parse_meta_usize(&parsed.meta, "layers")?;
        let loops = parsed
            .meta
            .get("loops")
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(1)
            .max(1);
        let t = &parsed.tensors;
        let enc_w = transpose_2d(
            &read_f32_tensor(t, blob, "enc.weight", &[obs_dim, h])?,
            obs_dim,
            h,
        );
        let enc_b = read_f32_tensor(t, blob, "enc.bias", &[h])?;
        let mut layers_w = Vec::with_capacity(layers);
        let mut layers_b = Vec::with_capacity(layers);
        for l in 0..layers {
            let w = read_f32_tensor(t, blob, &format!("layers.{l}.mingru.weight"), &[h, 3 * h])?;
            layers_w.push(transpose_2d(&w, h, 3 * h));
            layers_b.push(read_f32_tensor(
                t,
                blob,
                &format!("layers.{l}.mingru.bias"),
                &[3 * h],
            )?);
        }
        let heads = read_actor_heads(&parsed, blob, h)?;
        let (value_w, value_b) = if t.contains_key("critic.weight") {
            (
                read_f32_tensor(t, blob, "critic.weight", &[h, 1])?,
                read_f32_tensor(t, blob, "critic.bias", &[1])?[0],
            )
        } else {
            (Vec::new(), 0.0)
        };
        let mut p = Self::new(
            obs_dim, h, layers, enc_w, enc_b, layers_w, layers_b, heads, value_w, value_b,
        )?;
        p.event = read_event_tensors(&parsed, blob, h)?;
        p.loops = loops;
        Ok(p)
    }

    /// `__metadata__.schema_hash` of a MinGRU safetensors payload (`0` when absent).
    #[must_use]
    pub fn safetensors_schema_hash(bytes: &[u8]) -> u64 {
        crate::deltanet::split_safetensors(bytes)
            .ok()
            .and_then(|(p, _)| p.meta.get("schema_hash").cloned())
            .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
            .unwrap_or(0)
    }

    /// Serialize to compact 16-byte-aligned `PolicyV6` binary format (`WRL6`).
    ///
    /// Emits format version `6` when all heads are `Discrete` (100% wire-compatible with v0.2),
    /// or format version `7` when any head uses `BinarySigmoid` or `Continuous`.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let has_typed_heads = self.heads.iter().any(|h| h.kind != HeadKind::Discrete);
        let ver: u32 = if has_typed_heads { 7 } else { 6 };
        let mut out = Vec::new();
        out.extend_from_slice(&POLICY_V6_MAGIC);
        out.extend_from_slice(&ver.to_le_bytes());
        out.extend_from_slice(&(self.obs_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.hidden as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.heads.len() as u32).to_le_bytes());
        out.extend_from_slice(&(if self.value_w.is_empty() { 0u32 } else { 1u32 }).to_le_bytes());
        // Head descriptors: name_len(u16) + num_actions(u16) + [kind(u8) if ver==7] + utf8 name
        for h in &self.heads {
            let nb = h.name.as_bytes();
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&(h.num_actions as u16).to_le_bytes());
            if ver == 7 {
                out.push(h.kind as u8);
            }
            out.extend_from_slice(nb);
        }
        let pad_to_16 = |buf: &mut Vec<u8>| {
            let target = align16(buf.len());
            buf.resize(target, 0);
        };
        let write_f32s = |buf: &mut Vec<u8>, xs: &[f32]| {
            for &x in xs {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        };
        pad_to_16(&mut out);
        write_f32s(&mut out, &self.enc_w);
        write_f32s(&mut out, &self.enc_b);
        let h_dim = self.hidden;
        let stride = 3 * h_dim;
        let layer_w_stride = h_dim * stride;
        for l in 0..self.num_layers {
            pad_to_16(&mut out);
            // Store in canonical stacked order `[hidden, gate, proj]` for Python/CUDA interop.
            let inter = &self.layers_interleaved[l * layer_w_stride..(l + 1) * layer_w_stride];
            for part in 0..3 {
                for row in 0..h_dim {
                    let s = row * stride + part * h_dim;
                    write_f32s(&mut out, &inter[s..s + h_dim]);
                }
            }
            write_f32s(&mut out, &self.layers_bias[l * stride..(l + 1) * stride]);
        }
        for h in &self.heads {
            pad_to_16(&mut out);
            write_f32s(&mut out, &h.weight);
            write_f32s(&mut out, &h.bias);
        }
        if !self.value_w.is_empty() {
            pad_to_16(&mut out);
            write_f32s(&mut out, &self.value_w);
            out.extend_from_slice(&self.value_b.to_le_bytes());
        }
        out
    }

    /// Load a `PolicyV6` binary checkpoint (`WRL6`).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let bytes = crate::meta::PolicyMetadata::strip_from(bytes).map_or(bytes, |(p, _)| p);
        if bytes.len() < 28 || bytes[0..4] != POLICY_V6_MAGIC {
            return Err(PolicyError::Parse(
                "invalid PolicyV6 magic (expected WRL6)".into(),
            ));
        }
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let ver = u32_at(4);
        if ver != 6 && ver != 7 {
            return Err(PolicyError::UnsupportedVersion(ver));
        }
        let obs_dim = u32_at(8) as usize;
        let hidden = u32_at(12) as usize;
        let num_layers = u32_at(16) as usize;
        let num_heads = u32_at(20) as usize;
        let has_value = u32_at(24) != 0;

        let mut pos = 28usize;
        let mut head_meta = Vec::with_capacity(num_heads);
        for _ in 0..num_heads {
            if pos + 4 > bytes.len() {
                return Err(PolicyError::Parse("truncated head table".into()));
            }
            let nlen = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as usize;
            let nact = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
            pos += 4;
            let kind = if ver == 7 {
                if pos >= bytes.len() {
                    return Err(PolicyError::Parse("truncated head kind".into()));
                }
                let k = HeadKind::from_u8(bytes[pos])
                    .ok_or_else(|| PolicyError::Parse("unknown head kind".into()))?;
                pos += 1;
                k
            } else {
                HeadKind::Discrete
            };
            if pos + nlen > bytes.len() {
                return Err(PolicyError::Parse("truncated head name".into()));
            }
            let name = String::from_utf8(bytes[pos..pos + nlen].to_vec())
                .map_err(|_| PolicyError::Parse("non-utf8 head name".into()))?;
            pos += nlen;
            head_meta.push((name, kind, nact));
        }

        if obs_dim == 0 || hidden == 0 || num_layers == 0 || num_heads == 0 {
            return Err(PolicyError::InvalidShape(
                "obs_dim, hidden, num_layers, and heads must be non-zero".into(),
            ));
        }

        let read_f32s = |pos: &mut usize, count: usize| -> Result<Vec<f32>, PolicyError> {
            let need = count * 4;
            if *pos + need > bytes.len() {
                return Err(PolicyError::Parse("truncated PolicyV6 tensor data".into()));
            }
            let (chunks, _) = bytes[*pos..*pos + need].as_chunks::<4>();
            let out: Vec<f32> = chunks.iter().map(|&c| f32::from_le_bytes(c)).collect();
            *pos += need;
            Ok(out)
        };

        pos = align16(pos);
        let enc_w = read_f32s(&mut pos, hidden * obs_dim)?;
        let enc_b = read_f32s(&mut pos, hidden)?;

        // Directly interleave stacked [3*H, H] -> [H, 3, H] from raw bytes (zero intermediate Vecs!).
        let hh = hidden * hidden;
        let block_bytes = hh * 4;
        let row_bytes = hidden * 4;
        let layer_bytes = 3 * block_bytes;
        let bias_bytes = 3 * row_bytes;
        let mut layers_interleaved = Vec::with_capacity(num_layers * 3 * hh);
        let mut layers_bias = Vec::with_capacity(num_layers * 3 * hidden);
        for _ in 0..num_layers {
            pos = align16(pos);
            if pos + layer_bytes + bias_bytes > bytes.len() {
                return Err(PolicyError::Parse("truncated PolicyV6 tensor data".into()));
            }
            let layer_slice = &bytes[pos..pos + layer_bytes];
            for row in 0..hidden {
                let r = row * row_bytes;
                for part in 0..3 {
                    let s = part * block_bytes + r;
                    let (chunks, _) = layer_slice[s..s + row_bytes].as_chunks::<4>();
                    layers_interleaved.extend(chunks.iter().map(|&c| f32::from_le_bytes(c)));
                }
            }
            pos += layer_bytes;
            let (b_chunks, _) = bytes[pos..pos + bias_bytes].as_chunks::<4>();
            layers_bias.extend(b_chunks.iter().map(|&c| f32::from_le_bytes(c)));
            pos += bias_bytes;
        }

        let mut heads = Vec::with_capacity(num_heads);
        for (name, kind, nact) in head_meta {
            pos = align16(pos);
            let w = read_f32s(&mut pos, nact * hidden)?;
            let b = read_f32s(&mut pos, nact)?;
            heads.push(DecisionHead::with_kind(name, kind, nact, hidden, w, b)?);
        }
        let (value_w, value_b) = if has_value {
            pos = align16(pos);
            let vw = read_f32s(&mut pos, hidden)?;
            if pos + 4 > bytes.len() {
                return Err(PolicyError::Parse("truncated PolicyV6 tensor data".into()));
            }
            let vb =
                f32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
            (vw, vb)
        } else {
            (Vec::new(), 0.0)
        };

        Ok(Self {
            obs_dim,
            hidden,
            num_layers,
            enc_w,
            enc_b,
            layers_interleaved,
            layers_bias,
            heads,
            value_w,
            value_b,
            event: None,
            loops: 1,
        })
    }

    /// Load a `PolicyV6` binary file from disk.
    pub fn load_bin(path: impl AsRef<Path>) -> Result<Self, PolicyError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Parse a `PolicyV6` multi-head checkpoint from a PyTorch/CUDA-exported JSON string
    /// (zero external dependencies; parity with [`MinGruPolicy::from_json_str`]).
    pub fn from_json_str(src: &str) -> Result<Self, PolicyError> {
        crate::json::parse_multihead_json(src)
    }

    /// Load a `PolicyV6` multi-head checkpoint from a JSON file on disk.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, PolicyError> {
        let src = fs::read_to_string(path)?;
        Self::from_json_str(&src)
    }

    /// 1-line drop-in conversion from a [`MinGruPolicy`] (e.g. raw PufferLib 4.0 `.bin` or v5 JSON)
    /// into a single-head [`MultiHeadPolicy`] preserving bit-exact inference & critic value head.
    #[must_use]
    pub fn from_mingru_policy(policy: &MinGruPolicy, head_name: impl Into<String>) -> Self {
        let head = DecisionHead {
            name: head_name.into(),
            kind: HeadKind::Discrete,
            num_actions: policy.num_actions,
            weight: policy.w_dec.clone(),
            bias: vec![0.0; policy.num_actions],
        };
        Self {
            obs_dim: policy.obs_dim,
            hidden: policy.hidden,
            num_layers: policy.num_layers,
            enc_w: policy.w_enc.clone(),
            enc_b: vec![0.0; policy.hidden],
            layers_interleaved: policy.w_mingru_interleaved.clone(),
            layers_bias: vec![0.0; policy.num_layers * 3 * policy.hidden],
            heads: vec![head],
            value_w: policy.w_val.clone().unwrap_or_default(),
            value_b: 0.0,
            event: None,
            loops: 1,
        }
    }

    /// Direct loader from a raw 16-byte-aligned PufferLib 4.0 `.bin` multi-head checkpoint
    /// (`encoder [H, obs_dim] | decoder [sum(head_actions) + 1, H] | num_layers * [3H, H]`).
    ///
    /// Splits the stacked decoder rows across `head_specs: &[(&str, usize)]` and keeps the
    /// trailing critic value row in `value_w`, matching `kernels.cu` bit-for-bit.
    pub fn from_puffer4_bin(
        bytes: &[u8],
        obs_dim: usize,
        hidden: usize,
        num_layers: usize,
        head_specs: &[(&str, usize)],
    ) -> Result<Self, PolicyError> {
        if head_specs.is_empty() {
            return Err(PolicyError::InvalidShape(
                "head_specs must be non-empty".into(),
            ));
        }
        let total_actions: usize = head_specs.iter().map(|(_, n)| *n).sum();
        let single =
            MinGruPolicy::from_bin_bytes(bytes, obs_dim, hidden, num_layers, total_actions)?;
        let mut heads = Vec::with_capacity(head_specs.len());
        let mut row_off = 0usize;
        for &(name, n_act) in head_specs {
            let start = row_off * hidden;
            let end = (row_off + n_act) * hidden;
            heads.push(DecisionHead::new(
                name,
                n_act,
                hidden,
                single.w_dec[start..end].to_vec(),
                vec![0.0; n_act],
            )?);
            row_off += n_act;
        }
        Ok(Self {
            obs_dim,
            hidden,
            num_layers,
            enc_w: single.w_enc,
            enc_b: vec![0.0; hidden],
            layers_interleaved: single.w_mingru_interleaved,
            layers_bias: vec![0.0; num_layers * 3 * hidden],
            heads,
            value_w: single.w_val.unwrap_or_default(),
            value_b: 0.0,
            event: None,
            loops: 1,
        })
    }
}

#[cfg(test)]
mod mingru_safetensors_tests {
    use super::*;
    use crate::events::{EventEmbeddings, EventInput, EVENT_DT_FEATURES};

    fn w(n: usize, s: f32, k: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + k * 11) % 17) as f32 / 17.0 - 0.5) * s)
            .collect()
    }

    fn policy(event: bool, loops: u8) -> MultiHeadPolicy {
        let (inp, h) = (5usize, 8usize);
        let heads = vec![
            DecisionHead::new("alert", 2, h, w(2 * h, 0.8, 1), vec![0.0, 0.1]).unwrap(),
            DecisionHead::with_kind(
                "spam",
                HeadKind::BinarySigmoid,
                1,
                h,
                w(h, 0.5, 2),
                vec![0.2],
            )
            .unwrap(),
        ];
        let mut p = MultiHeadPolicy::new(
            inp,
            h,
            2,
            w(h * inp, 0.6, 3),
            w(h, 0.1, 4),
            vec![w(3 * h * h, 0.4, 5), w(3 * h * h, 0.4, 6)],
            vec![w(3 * h, 0.1, 7), w(3 * h, 0.1, 8)],
            heads,
            w(h, 0.3, 9),
            0.05,
        )
        .unwrap();
        p.loops = loops;
        if event {
            p.event = Some(EventEmbeddings {
                hidden: h,
                v_type: 3,
                v_ent: 0,
                txt_dim: 2,
                type_emb: w(3 * h, 0.5, 10),
                ent_emb: Vec::new(),
                dt_w: w(EVENT_DT_FEATURES * h, 0.2, 11),
                dt_b: w(h, 0.1, 12),
                txt_w: w(2 * h, 0.3, 13),
            });
        }
        p
    }

    #[test]
    fn roundtrips_and_steps_like_the_original() {
        let p = policy(true, 2);
        let bytes = p.to_safetensors_bytes(0xABCD);
        let q = MultiHeadPolicy::from_safetensors_bytes(&bytes).unwrap();
        assert_eq!(MultiHeadPolicy::safetensors_schema_hash(&bytes), 0xABCD);
        assert_eq!((q.obs_dim, q.hidden, q.num_layers, q.loops), (5, 8, 2, 2));
        assert_eq!(q.heads.len(), 2);
        assert_eq!(q.heads[1].kind, HeadKind::BinarySigmoid);
        assert_eq!(q.heads[1].name, "spam");
        assert_eq!(q.event, p.event);
        assert_eq!(q.layers_interleaved, p.layers_interleaved);
        assert_eq!(q.enc_w, p.enc_w);

        let obs = [0.3f32, -0.2, 1.0, 0.5, 0.0];
        let q8 = [10u8, 250u8];
        let ev = EventInput {
            stream_id: 1,
            tenant_id: 7,
            dt_s: 42.0,
            emb_i8: Some((0.05, &q8)),
        };
        let (mut a, mut b) = (p.new_state(), q.new_state());
        for _ in 0..3 {
            p.step_event(&obs, &ev, &mut a);
            q.step_event(&obs, &ev, &mut b);
        }
        assert_eq!(a.x, b.x);

        // Through the runtime: detected as MinGRU, steps the event path.
        let (rp, meta) =
            crate::runtime::RuntimePolicy::from_bytes_verified(&bytes, 0xABCD, 5, false).unwrap();
        assert!(rp.has_event_tokens());
        assert_eq!(meta.schema_hash, 0xABCD);
        let mut st = rp.new_state(1);
        let mut scratch = vec![0.0f32; 2];
        let mut seen = Vec::new();
        for _ in 0..3 {
            seen.clear();
            rp.step_event(
                &obs,
                &ev,
                &mut st,
                crate::runtime::ComputeBudget::default(),
                &mut scratch,
                |h, out| {
                    seen.push((h, out.to_vec()));
                },
            )
            .unwrap();
        }
        let mut expect = [0.0f32; 2];
        p.head_logits(0, &a, &mut expect);
        assert_eq!(seen[0].1, expect.to_vec());
        assert_eq!(seen.len(), 2);
    }

    #[test]
    fn without_events_one_loop_equals_step_trunk() {
        let p = policy(false, 1);
        let obs = [0.3f32, -0.2, 1.0, 0.5, 0.0];
        let ev = EventInput {
            stream_id: 0,
            tenant_id: 1,
            dt_s: 0.0,
            emb_i8: None,
        };
        let (mut a, mut b) = (p.new_state(), p.new_state());
        p.step_event(&obs, &ev, &mut a);
        p.step_trunk(&obs, &mut b);
        assert_eq!(a.x, b.x);
        assert!(
            MultiHeadPolicy::from_safetensors_bytes(&policy(false, 1).to_safetensors_bytes(0))
                .unwrap()
                .event
                .is_none()
        );
    }
}
