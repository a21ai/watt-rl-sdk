//! Multi-head `MinGRU` policy: one shared recurrent state feeding `K` linear decision heads
//! with `0` heap allocations per step.

use crate::deltanet::ParsedHeader;
use crate::policy::{
    dot3_batch_fma, dot3_f32_fma8, exp_neg, lerp, matmat_fma4, matmat_weight_fma4, matvec_fma4,
    matvec_weight_fma4, sigmoid, wave_stride, MinGruState, PolicyError, QuantMatrix, WAVE_BATCH,
};
use crate::runtime::{AdaptiveLoops, MinGruStateAccess, WaveBufs};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum HeadKind {
    #[default]
    Discrete = 0,
    BinarySigmoid = 1,
    Continuous = 2,
    Listwise = 3,
    Rank = 4,
}

/// Softmax over the first `n_valid` scores into `out` (`0` allocations).
#[inline]
pub(crate) fn listwise_probs_into(scores: &[f32], n_valid: usize, out: &mut [f32]) {
    let n = n_valid.min(scores.len()).min(out.len());
    out[n..].fill(0.0);
    if n == 0 {
        return;
    }
    if n == 2 {
        let d = scores[0] - scores[1];
        if d.is_finite() {
            let p0 = sigmoid(d);
            out[0] = p0;
            out[1] = 1.0 - p0;
            return;
        }
    }
    let max = scores[..n]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for (o, &v) in out[..n].iter_mut().zip(&scores[..n]) {
        let e = exp_neg(max - v);
        *o = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for o in &mut out[..n] {
            *o *= inv;
        }
    } else {
        out[..n].fill(0.0);
    }
}

#[derive(Debug, Clone)]
pub struct DecisionHead {
    pub name: String,
    pub kind: HeadKind,
    pub num_actions: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

impl DecisionHead {
    pub fn new(
        name: impl Into<String>,
        num_actions: usize,
        hidden: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, PolicyError> {
        Self::with_kind(name, HeadKind::Discrete, num_actions, hidden, weight, bias)
    }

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

    #[inline]
    pub fn project(&self, x: &[f32], logits_out: &mut [f32]) {
        debug_assert!(logits_out.len() >= self.num_actions);
        matvec_fma4(
            &self.weight,
            &self.bias,
            x,
            self.num_actions,
            x.len(),
            logits_out,
        );
    }
}

/// Opt-in quantized storage for bulk [`MultiHeadPolicy`] MinGRU layer matrices (`[3 * H, H]`
/// stacked `(h, gate, proj)`): per-row symmetric 16-row panel-packed `i8` when `H >= 256`
/// (4× smaller than `f32`), 16-row panel-packed `bf16` when `H < 256`.
#[derive(Debug, Clone)]
pub(crate) struct MinGruQuant {
    layers: Vec<QuantMatrix>,
}

#[cfg(test)]
impl MinGruQuant {
    pub(crate) fn byte_len(&self) -> usize {
        self.layers.iter().map(QuantMatrix::byte_len).sum()
    }
}

#[derive(Debug, Clone)]
pub struct MultiHeadPolicy {
    pub obs_dim: usize,
    pub hidden: usize,
    pub num_layers: usize,
    pub enc_w: Vec<f32>,
    pub enc_b: Vec<f32>,
    pub layers_interleaved: Vec<f32>,
    pub layers_bias: Vec<f32>,
    pub heads: Vec<DecisionHead>,
    pub value_w: Vec<f32>,
    pub value_b: f32,
    pub event: Option<crate::events::EventEmbeddings>,
    pub loops: u8,
    /// Optional DeepSeek `mHC` 4-stream Birkhoff Sinkhorn residual parameters (`[num_layers][24]`).
    pub mhc_params: Vec<[f32; crate::mhc::MHC_PARAMS_PER_LAYER]>,
}

impl MultiHeadPolicy {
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
                for g in 0..3 {
                    let base = g * hh + row * hidden;
                    layers_interleaved.extend_from_slice(&w[base..base + hidden]);
                }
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
            mhc_params: Vec::new(),
        })
    }

    #[must_use]
    pub fn new_state(&self) -> MinGruState {
        let mut st = MinGruState::with_dims(self.num_layers, self.hidden);
        if !self.mhc_params.is_empty() {
            st.mhc_buf = vec![0.0; crate::mhc::MHC_STREAMS * self.hidden];
        }
        st
    }

    #[inline]
    pub fn step_trunk(&self, obs: &[f32], state: &mut MinGruState) {
        assert!(
            obs.len() >= self.obs_dim,
            "obs len {} < obs_dim {}",
            obs.len(),
            self.obs_dim
        );
        assert!(
            state.hidden.len() >= self.num_layers * self.hidden && state.x.len() >= self.hidden,
            "state dims smaller than policy dims"
        );
        self.encode(&obs[..self.obs_dim], state);
        self.run_layers_with(state, None);
    }

    pub fn step_event(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut MinGruState,
    ) {
        let _ = self.step_event_adaptive(obs, ev, state, None);
    }

    /// Quantize bulk recurrent layer matrices (`layers_interleaved`) into `[3 * H, H]`
    /// 16-row panel-packed `i8` (for `H >= 256`) or `bf16` (for `H < 256`) and drop `f32` storage.
    pub(crate) fn quantize_bulk(&mut self) -> MinGruQuant {
        let h = self.hidden;
        let layers = (0..self.num_layers)
            .map(|l| {
                let stacked = self.stacked_layer(l);
                QuantMatrix::quantize(&stacked, 3 * h, h)
            })
            .collect();
        self.layers_interleaved = Vec::new();
        MinGruQuant { layers }
    }

    /// Advance the trunk with optional adaptive-depth halting (`0` allocs).
    /// Returns the number of recurrent depth loops executed (`>= 1`).
    pub fn step_event_adaptive(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut MinGruState,
        adaptive: Option<crate::runtime::AdaptiveLoops>,
    ) -> u8 {
        self.step_event_adaptive_with(obs, ev, state, adaptive, None)
    }

    pub(crate) fn step_event_adaptive_with(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        state: &mut MinGruState,
        adaptive: Option<crate::runtime::AdaptiveLoops>,
        quant: Option<&MinGruQuant>,
    ) -> u8 {
        assert!(
            obs.len() >= self.obs_dim,
            "obs len {} < obs_dim {}",
            obs.len(),
            self.obs_dim
        );
        self.encode(&obs[..self.obs_dim], state);
        if let Some(e) = &self.event {
            e.add_into(&mut state.x, ev);
        }
        let (lo, hi, eps) = match adaptive {
            Some(cfg) => {
                let lo = cfg.min_loops.max(1);
                (lo, cfg.max_loops.max(lo), cfg.delta_eps.max(0.0))
            }
            None => {
                let l = self.loops.max(1);
                (l, l, 0.0)
            }
        };
        if hi == 1 {
            self.run_layers_with(state, quant);
            return 1;
        }
        let h = self.hidden;
        state.enc[..h].copy_from_slice(&state.x[..h]);
        self.run_layers_with(state, quant);
        for step in 2..=hi {
            state.prev_x[..h].copy_from_slice(&state.x[..h]);
            state.x[..h].copy_from_slice(&state.enc[..h]);
            self.run_layers_with(state, quant);
            if step >= lo && eps > 0.0 {
                let mut sq = 0.0f32;
                for (&a, &b) in state.x[..h].iter().zip(&state.prev_x[..h]) {
                    let d = a - b;
                    sq = d.mul_add(d, sq);
                }
                if (sq / (h as f32)).sqrt() <= eps {
                    return step;
                }
            }
        }
        hi
    }

    #[inline]
    fn encode(&self, obs: &[f32], state: &mut MinGruState) {
        matvec_fma4(
            &self.enc_w,
            &self.enc_b,
            obs,
            self.hidden,
            self.obs_dim,
            &mut state.x,
        );
    }

    #[inline]
    fn run_layers_with(&self, state: &mut MinGruState, quant: Option<&MinGruQuant>) {
        let h_dim = self.hidden;
        let use_mhc = self.mhc_params.len() == self.num_layers;
        if use_mhc {
            if state.mhc_buf.len() < crate::mhc::MHC_STREAMS * h_dim {
                state.mhc_buf.resize(crate::mhc::MHC_STREAMS * h_dim, 0.0);
            }
            crate::mhc::mhc_broadcast(&state.x[..h_dim], &mut state.mhc_buf[..4 * h_dim]);
        }
        let Some(q) = quant else {
            self.run_layers_inner(state, use_mhc);
            if use_mhc {
                crate::mhc::mhc_readout(&state.mhc_buf[..4 * h_dim], &mut state.x[..h_dim]);
            }
            return;
        };
        let row_triple = 3 * h_dim;
        for l in 0..self.num_layers {
            if use_mhc {
                let (_, hp, _) = crate::mhc::decode_mhc_params(&self.mhc_params[l]);
                crate::mhc::mhc_pre_read(&state.mhc_buf[..4 * h_dim], &hp, &mut state.x[..h_dim]);
            }
            let bias = &self.layers_bias[l * row_triple..(l + 1) * row_triple];
            matvec_weight_fma4::<false>(
                q.layers[l].as_ref(),
                bias,
                &state.x[..h_dim],
                row_triple,
                h_dim,
                &mut state.proj[..row_triple],
            );
            let x_slice = &state.x[..h_dim];
            let s_slice = &mut state.hidden[l * h_dim..(l + 1) * h_dim];
            let next_slice = &mut state.next_x[..h_dim];
            let vh = &state.proj[..h_dim];
            let vg = &state.proj[h_dim..2 * h_dim];
            let vp = &state.proj[2 * h_dim..row_triple];
            for j in 0..h_dim {
                let hidden = vh[j];
                let gate_sig = sigmoid(vg[j]);
                let hidden_tilde = if hidden >= 0.0 {
                    hidden + 0.5
                } else {
                    sigmoid(hidden)
                };
                let s_new = lerp(s_slice[j], hidden_tilde, gate_sig);
                s_slice[j] = s_new;
                let proj_sig = sigmoid(vp[j]);
                next_slice[j] = if use_mhc {
                    proj_sig * (s_new - x_slice[j])
                } else {
                    proj_sig.mul_add(s_new, (1.0 - proj_sig) * x_slice[j])
                };
            }
            if use_mhc {
                let (hr, _, hpost) = crate::mhc::decode_mhc_params(&self.mhc_params[l]);
                crate::mhc::mhc_post_merge_inplace(
                    &mut state.mhc_buf[..4 * h_dim],
                    &state.next_x[..h_dim],
                    &hr,
                    &hpost,
                );
            } else {
                std::mem::swap(&mut state.x, &mut state.next_x);
            }
        }
        if use_mhc {
            crate::mhc::mhc_readout(&state.mhc_buf[..4 * h_dim], &mut state.x[..h_dim]);
        }
    }

    #[inline]
    fn run_layers_inner(&self, state: &mut MinGruState, use_mhc: bool) {
        let h_dim = self.hidden;
        let row_triple = 3 * h_dim;
        let layer_w_stride = h_dim * row_triple;
        for l in 0..self.num_layers {
            if use_mhc {
                let (_, hp, _) = crate::mhc::decode_mhc_params(&self.mhc_params[l]);
                crate::mhc::mhc_pre_read(&state.mhc_buf[..4 * h_dim], &hp, &mut state.x[..h_dim]);
            }
            let inter = &self.layers_interleaved[l * layer_w_stride..(l + 1) * layer_w_stride];
            let bias = &self.layers_bias[l * row_triple..(l + 1) * row_triple];
            let x_slice = &state.x[..h_dim];
            let s_slice = &mut state.hidden[l * h_dim..(l + 1) * h_dim];
            let next_slice = &mut state.next_x[..h_dim];
            let (b_h, rest) = bias.split_at(h_dim);
            let (b_g, b_p) = rest.split_at(h_dim);
            let mut j = 0usize;
            while j + 8 <= h_dim {
                let (mut vh, mut vg, mut vp) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
                for k in 0..8 {
                    let w_tri = &inter[(j + k) * row_triple..(j + k + 1) * row_triple];
                    let (dh, dg, dp) = dot3_f32_fma8(
                        &w_tri[..h_dim],
                        &w_tri[h_dim..2 * h_dim],
                        &w_tri[2 * h_dim..row_triple],
                        x_slice,
                    );
                    vh[k] = dh + b_h[j + k];
                    vg[k] = dg + b_g[j + k];
                    vp[k] = dp + b_p[j + k];
                }
                for k in 0..8 {
                    let hidden = vh[k];
                    let gate_sig = sigmoid(vg[k]);
                    let hidden_sig = sigmoid(hidden);
                    let hidden_tilde = if hidden >= 0.0 {
                        hidden + 0.5
                    } else {
                        hidden_sig
                    };
                    let s_new = lerp(s_slice[j + k], hidden_tilde, gate_sig);
                    s_slice[j + k] = s_new;
                    let proj_sig = sigmoid(vp[k]);
                    next_slice[j + k] = if use_mhc {
                        proj_sig * (s_new - x_slice[j + k])
                    } else {
                        proj_sig.mul_add(s_new, (1.0 - proj_sig) * x_slice[j + k])
                    };
                }
                j += 8;
            }
            while j < h_dim {
                let w_tri = &inter[j * row_triple..(j + 1) * row_triple];
                let (dh, dg, dp) = dot3_f32_fma8(
                    &w_tri[..h_dim],
                    &w_tri[h_dim..2 * h_dim],
                    &w_tri[2 * h_dim..row_triple],
                    x_slice,
                );
                let hidden = dh + b_h[j];
                let gate_sig = sigmoid(dg + b_g[j]);
                let hidden_tilde = if hidden >= 0.0 {
                    hidden + 0.5
                } else {
                    sigmoid(hidden)
                };
                s_slice[j] = lerp(s_slice[j], hidden_tilde, gate_sig);
                let proj_sig = sigmoid(dp + b_p[j]);
                next_slice[j] = if use_mhc {
                    proj_sig * (s_slice[j] - x_slice[j])
                } else {
                    proj_sig.mul_add(s_slice[j], (1.0 - proj_sig) * x_slice[j])
                };
                j += 1;
            }
            if use_mhc {
                let (hr, _, hpost) = crate::mhc::decode_mhc_params(&self.mhc_params[l]);
                crate::mhc::mhc_post_merge_inplace(
                    &mut state.mhc_buf[..4 * h_dim],
                    &state.next_x[..h_dim],
                    &hr,
                    &hpost,
                );
            } else {
                std::mem::swap(&mut state.x, &mut state.next_x);
            }
        }
    }

    fn run_layers_batch_n<const N: usize, S: MinGruStateAccess>(
        &self,
        active: &[usize],
        bufs: &mut WaveBufs,
        states: &mut S,
        quant: Option<&MinGruQuant>,
    ) {
        let h_dim = self.hidden;
        let row_triple = 3 * h_dim;
        let layer_w_stride = h_dim * row_triple;
        let m = active.len();
        let use_mhc = self.mhc_params.len() == self.num_layers;
        let mhc_stride = crate::mhc::MHC_STREAMS * h_dim;
        if use_mhc {
            for &idx in active {
                crate::mhc::mhc_broadcast(
                    &bufs.x_batch[idx * h_dim..(idx + 1) * h_dim],
                    &mut bufs.mhc_buf[idx * mhc_stride..(idx + 1) * mhc_stride],
                );
            }
        }
        for l in 0..self.num_layers {
            if use_mhc {
                let (_, hp, _) = crate::mhc::decode_mhc_params(&self.mhc_params[l]);
                for &idx in active {
                    crate::mhc::mhc_pre_read(
                        &bufs.mhc_buf[idx * mhc_stride..(idx + 1) * mhc_stride],
                        &hp,
                        &mut bufs.x_batch[idx * h_dim..(idx + 1) * h_dim],
                    );
                }
            }
            bufs.x_t[..h_dim * N].fill(0.0);
            for (j, &idx) in active.iter().enumerate() {
                let x = &bufs.x_batch[idx * h_dim..(idx + 1) * h_dim];
                for (k, &v) in x.iter().enumerate() {
                    bufs.x_t[k * N + j] = v;
                }
            }
            let bias = &self.layers_bias[l * row_triple..(l + 1) * row_triple];
            let y_stride = h_dim * N;
            if let Some(q) = quant {
                matmat_weight_fma4::<false>(
                    q.layers[l].as_ref(),
                    bias,
                    &bufs.x_t,
                    row_triple,
                    h_dim,
                    m,
                    &mut bufs.y_t,
                );
            } else {
                let inter = &self.layers_interleaved[l * layer_w_stride..(l + 1) * layer_w_stride];
                let (b_h, rest) = bias.split_at(h_dim);
                let (b_g, b_p) = rest.split_at(h_dim);
                // Project all `3 * h_dim` rows against all `m` active items in one weight pass.
                for row in 0..h_dim {
                    let w_tri = &inter[row * row_triple..(row + 1) * row_triple];
                    let (dh, dg, dp) = dot3_batch_fma::<N>(
                        &w_tri[..h_dim],
                        &w_tri[h_dim..2 * h_dim],
                        &w_tri[2 * h_dim..row_triple],
                        &bufs.x_t,
                        h_dim,
                    );
                    let (bh, bg, bp) = (b_h[row], b_g[row], b_p[row]);
                    let off = row * N;
                    for j in 0..m {
                        bufs.y_t[off + j] = dh[j] + bh;
                        bufs.y_t[y_stride + off + j] = dg[j] + bg;
                        bufs.y_t[2 * y_stride + off + j] = dp[j] + bp;
                    }
                }
            }
            for (j, &idx) in active.iter().enumerate() {
                let x_cur = &mut bufs.x_batch[idx * h_dim..(idx + 1) * h_dim];
                states.with_mingru_slices(idx, |hidden_all, _x| {
                    let s_slice = &mut hidden_all[l * h_dim..(l + 1) * h_dim];
                    for row in 0..h_dim {
                        let off = row * N + j;
                        let hidden = bufs.y_t[off];
                        let gate_sig = sigmoid(bufs.y_t[y_stride + off]);
                        let hidden_tilde = if hidden >= 0.0 {
                            hidden + 0.5
                        } else {
                            sigmoid(hidden)
                        };
                        let s_new = lerp(s_slice[row], hidden_tilde, gate_sig);
                        s_slice[row] = s_new;
                        let proj_sig = sigmoid(bufs.y_t[2 * y_stride + off]);
                        x_cur[row] = if use_mhc {
                            proj_sig * (s_new - x_cur[row])
                        } else {
                            proj_sig.mul_add(s_new, (1.0 - proj_sig) * x_cur[row])
                        };
                    }
                });
            }
            if use_mhc {
                let (hr, _, hpost) = crate::mhc::decode_mhc_params(&self.mhc_params[l]);
                for &idx in active {
                    crate::mhc::mhc_post_merge_inplace(
                        &mut bufs.mhc_buf[idx * mhc_stride..(idx + 1) * mhc_stride],
                        &bufs.x_batch[idx * h_dim..(idx + 1) * h_dim],
                        &hr,
                        &hpost,
                    );
                }
            }
        }
        if use_mhc {
            for &idx in active {
                crate::mhc::mhc_readout(
                    &bufs.mhc_buf[idx * mhc_stride..(idx + 1) * mhc_stride],
                    &mut bufs.x_batch[idx * h_dim..(idx + 1) * h_dim],
                );
            }
        }
    }

    /// Batched wave forward pass over `batch` (`1..=WAVE_BATCH`) independent entities (`0` allocs),
    /// supporting looped trunks and adaptive-depth halting. Returns the last item's loop count.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_events_batch_with<S: MinGruStateAccess>(
        &self,
        batch: usize,
        obs_flat: &[f32],
        evs: &[crate::events::EventInput<'_>],
        adaptive: Option<AdaptiveLoops>,
        quant: Option<&MinGruQuant>,
        bufs: &mut WaveBufs,
        states: &mut S,
    ) -> u8 {
        debug_assert!((1..=WAVE_BATCH).contains(&batch));
        let (h_dim, o_dim) = (self.hidden, self.obs_dim);
        let n = wave_stride(batch);

        bufs.x_t[..o_dim * n].fill(0.0);
        for i in 0..batch {
            let obs = &obs_flat[i * o_dim..(i + 1) * o_dim];
            for (k, &v) in obs.iter().enumerate() {
                bufs.x_t[k * n + i] = v;
            }
        }
        matmat_fma4::<false>(
            &self.enc_w,
            &self.enc_b,
            &bufs.x_t,
            h_dim,
            o_dim,
            batch,
            &mut bufs.y_t,
        );
        for (i, ev) in evs.iter().enumerate().take(batch) {
            let dst = &mut bufs.x_batch[i * h_dim..(i + 1) * h_dim];
            for (r, d_slot) in dst.iter_mut().enumerate() {
                *d_slot = bufs.y_t[r * n + i];
            }
            if let Some(e) = &self.event {
                e.add_into(dst, ev);
            }
        }

        let (lo, hi, eps) = match adaptive {
            Some(cfg) => {
                let lo = cfg.min_loops.max(1);
                (lo, cfg.max_loops.max(lo), cfg.delta_eps.max(0.0))
            }
            None => {
                let l = self.loops.max(1);
                (l, l, 0.0)
            }
        };
        if hi > 1 {
            bufs.z_t[..batch * h_dim].copy_from_slice(&bufs.x_batch[..batch * h_dim]);
        }

        let mut active = [0usize; WAVE_BATCH];
        for (i, slot) in active.iter_mut().enumerate().take(batch) {
            *slot = i;
        }
        let mut m = batch;
        let mut ran = [1u8; WAVE_BATCH];

        for step in 1..=hi {
            if step >= 2 {
                for &idx in &active[..m] {
                    let range = idx * h_dim..(idx + 1) * h_dim;
                    bufs.prev_x[range.clone()].copy_from_slice(&bufs.x_batch[range.clone()]);
                    bufs.x_batch[range.clone()].copy_from_slice(&bufs.z_t[range]);
                }
            }
            if m <= 1 {
                self.run_layers_batch_n::<1, _>(&active[..m], bufs, states, quant);
            } else if m <= 2 {
                self.run_layers_batch_n::<2, _>(&active[..m], bufs, states, quant);
            } else if m <= 4 {
                self.run_layers_batch_n::<4, _>(&active[..m], bufs, states, quant);
            } else if m <= 8 {
                self.run_layers_batch_n::<8, _>(&active[..m], bufs, states, quant);
            } else {
                self.run_layers_batch_n::<WAVE_BATCH, _>(&active[..m], bufs, states, quant);
            }
            for &idx in &active[..m] {
                ran[idx] = step;
            }
            if step >= 2 && step >= lo && eps > 0.0 && step < hi {
                let mut next_m = 0usize;
                for j in 0..m {
                    let idx = active[j];
                    let cur = &bufs.x_batch[idx * h_dim..(idx + 1) * h_dim];
                    let prev = &bufs.prev_x[idx * h_dim..(idx + 1) * h_dim];
                    let mut sq = 0.0f32;
                    for (&a, &b) in cur.iter().zip(prev) {
                        let d = a - b;
                        sq = d.mul_add(d, sq);
                    }
                    if (sq / (h_dim as f32)).sqrt() > eps {
                        active[next_m] = idx;
                        next_m += 1;
                    }
                }
                m = next_m;
                if m == 0 {
                    break;
                }
            }
        }

        for i in 0..batch {
            let src = &bufs.x_batch[i * h_dim..(i + 1) * h_dim];
            states.with_mingru_slices(i, |_hidden, x| x[..h_dim].copy_from_slice(src));
        }
        ran[batch - 1]
    }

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

    #[must_use]
    pub fn to_safetensors_bytes(
        &self,
        input_schema: &watt_train_schema::input::InputSchema,
    ) -> Vec<u8> {
        use crate::deltanet::{
            push_actor_tensors, push_event_meta, push_event_tensors, push_head_meta,
            push_input_schema, push_linear, serialize_safetensors,
        };
        let h = self.hidden;
        let mut tensors = Vec::new();
        push_linear(
            &mut tensors,
            "enc",
            &self.enc_w,
            &self.enc_b,
            h,
            self.obs_dim,
        );
        for l in 0..self.num_layers {
            push_linear(
                &mut tensors,
                &format!("layers.{l}.mingru"),
                &self.stacked_layer(l),
                &self.layers_bias[l * 3 * h..(l + 1) * 3 * h],
                3 * h,
                h,
            );
        }
        push_actor_tensors(&mut tensors, &self.heads, h);
        if !self.value_w.is_empty() {
            tensors.push(("critic.weight".into(), vec![h, 1], self.value_w.clone()));
            tensors.push(("critic.bias".into(), vec![1], vec![self.value_b]));
        }
        if let Some(ev) = &self.event {
            push_event_tensors(&mut tensors, ev);
        }
        if self.mhc_params.len() == self.num_layers {
            for (l, mp) in self.mhc_params.iter().enumerate() {
                tensors.push((
                    format!("mhc.{l}.params"),
                    vec![crate::mhc::MHC_PARAMS_PER_LAYER],
                    mp.to_vec(),
                ));
            }
        }
        let mut hdr = format!(
            "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"{}\",\"hidden\":\"{h}\",\"layers\":\"{}\",\"loops\":\"{}\"",
            self.obs_dim,
            self.num_layers,
            self.loops.max(1)
        );
        if self.mhc_params.len() == self.num_layers {
            use std::fmt::Write as _;
            let _ = write!(hdr, ",\"mhc_streams\":\"{}\"", crate::mhc::MHC_STREAMS);
        }
        push_input_schema(&mut hdr, input_schema);
        push_head_meta(&mut hdr, &self.heads);
        if let Some(ev) = &self.event {
            push_event_meta(&mut hdr, ev);
        }
        serialize_safetensors(hdr, &tensors)
    }

    /// Parse `arch="mingru"` safetensors bytes.
    ///
    /// # Errors
    /// Wrong architecture or missing/mis-shaped tensors.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let (parsed, blob) = crate::deltanet::split_safetensors(bytes)?;
        Self::from_parsed(&parsed, blob)
    }

    pub(crate) fn from_parsed(parsed: &ParsedHeader, blob: &[u8]) -> Result<Self, PolicyError> {
        use crate::deltanet::{
            parse_meta_opt, parse_meta_usize, read_actor_heads, read_event_tensors,
            read_f32_tensor, read_linear,
        };
        if parsed.meta.get("arch").map(String::as_str) != Some("mingru") {
            return Err(PolicyError::InvalidShape(format!(
                "safetensors __metadata__.arch is not 'mingru' (got {:?})",
                parsed.meta.get("arch")
            )));
        }
        let obs_dim = parse_meta_usize(&parsed.meta, "obs_dim")?;
        let h = parse_meta_usize(&parsed.meta, "hidden")?;
        let layers = parse_meta_usize(&parsed.meta, "layers")?;
        let loops = (parse_meta_opt(&parsed.meta, "loops", 1).min(u8::MAX as usize) as u8).max(1);
        let t = &parsed.tensors;
        let (enc_w, enc_b) = read_linear(t, blob, "enc", obs_dim, h)?;
        let (mut layers_w, mut layers_b) = (Vec::with_capacity(layers), Vec::with_capacity(layers));
        for l in 0..layers {
            let (w, b) = read_linear(t, blob, &format!("layers.{l}.mingru"), h, 3 * h)?;
            layers_w.push(w);
            layers_b.push(b);
        }
        let heads = read_actor_heads(parsed, blob, h)?;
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
        p.event = read_event_tensors(parsed, blob, h)?;
        p.loops = loops;
        let mhc_streams = parse_meta_opt(&parsed.meta, "mhc_streams", 1);
        if mhc_streams == crate::mhc::MHC_STREAMS {
            let mut mp = Vec::with_capacity(layers);
            for l in 0..layers {
                let raw = read_f32_tensor(
                    t,
                    blob,
                    &format!("mhc.{l}.params"),
                    &[crate::mhc::MHC_PARAMS_PER_LAYER],
                )?;
                let mut arr = [0.0f32; crate::mhc::MHC_PARAMS_PER_LAYER];
                arr.copy_from_slice(&raw);
                mp.push(arr);
            }
            p.mhc_params = mp;
        }
        Ok(p)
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
                ref_dim: 0,
                type_emb: w(3 * h, 0.5, 10),
                ent_emb: Vec::new(),
                dt_w: w(EVENT_DT_FEATURES * h, 0.2, 11),
                dt_b: w(h, 0.1, 12),
                txt_w: w(2 * h, 0.3, 13),
                ref_w: Vec::new(),
            });
        }
        p
    }

    #[test]
    fn roundtrips_and_steps_like_the_original() {
        let p = policy(true, 2);
        let schema = crate::deltanet::test_schema(5);
        let bytes = p.to_safetensors_bytes(&schema);
        let q = MultiHeadPolicy::from_safetensors_bytes(&bytes).unwrap();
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
            ref_ctx: None,
        };
        let (mut a, mut b) = (p.new_state(), q.new_state());
        for _ in 0..3 {
            p.step_event(&obs, &ev, &mut a);
            q.step_event(&obs, &ev, &mut b);
        }
        assert_eq!(a.x, b.x);

        // Through the runtime: detected as MinGRU, steps the event path.
        let (rp, got) = crate::runtime::RuntimePolicy::from_bytes(&bytes, 5).unwrap();
        assert_eq!((rp.arch_name(), got), ("mingru", schema));
        let mut st = rp.new_state();
        let mut scratch = vec![0.0f32; 2];
        let mut seen = Vec::new();
        for _ in 0..3 {
            seen.clear();
            rp.step_event(&obs, &ev, &mut st, &mut scratch, |h, out| {
                seen.push((h, out.to_vec()));
            })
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
            ref_ctx: None,
        };
        let (mut a, mut b) = (p.new_state(), p.new_state());
        p.step_event(&obs, &ev, &mut a);
        p.step_trunk(&obs, &mut b);
        assert_eq!(a.x, b.x);
        assert!(MultiHeadPolicy::from_safetensors_bytes(
            &policy(false, 1).to_safetensors_bytes(&crate::deltanet::test_schema(5))
        )
        .unwrap()
        .event
        .is_none());
    }
}
