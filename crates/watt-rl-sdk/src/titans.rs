//! Zero-dependency, `#![forbid(unsafe_code)]`, zero-allocation Titans / Miras (`TTT-MLP`)
//! nonlinear fast-weight inference policy and SafeTensors loader/serializer.

use crate::deltanet::{
    parse_meta_opt, parse_meta_usize, push_actor_tensors, push_event_meta, push_event_tensors,
    push_head_meta, push_input_schema, push_linear, read_actor_heads, read_event_tensors,
    read_f32_tensor, read_linear, serialize_safetensors, split_safetensors, ParsedHeader,
};
use crate::multihead::DecisionHead;
use crate::policy::{dot_f32_fma8, matvec_fma4, PolicyError};
use crate::runtime::{AdaptiveLoops, StateAccess, WaveBufs};

pub const TITANS_MAX_HEAD_DIM: usize = 64;
pub const TITANS_MAX_MLP_DIM: usize = 128;
pub const TITANS_THETA_MAX: f32 = 0.25;
pub const TITANS_RMS_EPS: f32 = 1e-6;

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-60.0, 60.0)).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn silu_grad_f32(x: f32) -> f32 {
    let s = sigmoid_f32(x);
    s * (1.0 + x * (1.0 - s))
}

#[inline]
fn rmsnorm_inv(x: &[f32]) -> f32 {
    let n = x.len() as f32;
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs > 1e15 {
        let inv_m = 1.0 / max_abs;
        let mut sum_sq = 0.0f32;
        for &v in x {
            let s = v * inv_m;
            sum_sq = s.mul_add(s, sum_sq);
        }
        inv_m / (sum_sq / n + TITANS_RMS_EPS * inv_m * inv_m).sqrt()
    } else {
        1.0 / (dot_f32_fma8(x, x) / n + TITANS_RMS_EPS).sqrt()
    }
}

#[inline]
fn rmsnorm_row_out(x: &[f32], out: &mut [f32]) {
    let inv = rmsnorm_inv(x);
    for (dst, &v) in out.iter_mut().zip(x) {
        *dst = v * inv;
    }
}

#[inline]
fn rmsnorm_row_inplace(x: &mut [f32]) {
    let inv = rmsnorm_inv(x);
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
fn qk_norm_row(raw: &[f32], out: &mut [f32]) {
    let mut max_abs = 0.0f32;
    for &v in raw {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let inv = if max_abs > 1e15 {
        let inv_m = 1.0 / max_abs;
        let mut sum_sq = 0.0f32;
        for &v in raw {
            let s = v * inv_m;
            sum_sq = s.mul_add(s, sum_sq);
        }
        inv_m / (sum_sq + TITANS_RMS_EPS * inv_m * inv_m).sqrt()
    } else {
        1.0 / (dot_f32_fma8(raw, raw) + TITANS_RMS_EPS).sqrt()
    };
    for (dst, &v) in out.iter_mut().zip(raw) {
        *dst = v * inv;
    }
}

/// Single Titans (`TTT-MLP`) inference layer with pre-transposed `[out_dim, in_dim]` projections.
#[derive(Debug, Clone)]
pub struct TitansLayer {
    pub w_in: Vec<f32>,
    pub b_in: Vec<f32>,
    pub w0: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
}

/// Zero-allocation Titans (`TTT-MLP`) recurrent fast-weight state (`0` allocs on step).
#[derive(Debug, Clone)]
pub struct TitansState {
    pub s: Vec<f32>,
    s_len: usize,
    pub anchor: Vec<f32>,
    anchor_len: usize,
    pub chunk_pos: usize,
    pub x: Vec<f32>,
    pub x_norm: Vec<f32>,
    pub proj: Vec<f32>,
    pub o: Vec<f32>,
    pub enc: Vec<f32>,
    pub prev_x: Vec<f32>,
    q_buf: [f32; TITANS_MAX_HEAD_DIM],
    k_buf: [f32; TITANS_MAX_HEAD_DIM],
    zk_buf: [f32; TITANS_MAX_MLP_DIM],
    ak_buf: [f32; TITANS_MAX_MLP_DIM],
    e_buf: [f32; TITANS_MAX_HEAD_DIM],
    dzk_buf: [f32; TITANS_MAX_MLP_DIM],
    zq_buf: [f32; TITANS_MAX_MLP_DIM],
    aq_buf: [f32; TITANS_MAX_MLP_DIM],
    uq_buf: [f32; TITANS_MAX_HEAD_DIM],
}

impl TitansState {
    #[must_use]
    pub fn for_policy(policy: &TitansPolicy) -> Self {
        Self::for_policy_inner(policy, true)
    }

    #[must_use]
    pub(crate) fn for_policy_compact(policy: &TitansPolicy) -> Self {
        Self::for_policy_inner(policy, false)
    }

    fn for_policy_inner(policy: &TitansPolicy, alloc_now: bool) -> Self {
        let h = policy.hidden;
        let nh = policy.n_heads;
        let d = h.checked_div(nh).unwrap_or(0);
        let dm = policy.mlp_dim;
        let dm_stride = d * dm;
        let s_len = policy.num_layers * nh * 4 * dm_stride;
        let anchor_len = policy.num_layers * nh * 2 * dm_stride;
        let proj_dim = 3 * h + 3 * nh;
        Self {
            s: if alloc_now {
                vec![0.0; s_len]
            } else {
                Vec::new()
            },
            s_len,
            anchor: if alloc_now {
                vec![0.0; anchor_len]
            } else {
                Vec::new()
            },
            anchor_len,
            chunk_pos: 0,
            x: vec![0.0; h],
            x_norm: vec![0.0; h],
            proj: if alloc_now {
                vec![0.0; proj_dim]
            } else {
                Vec::new()
            },
            o: vec![0.0; h],
            enc: if alloc_now { vec![0.0; h] } else { Vec::new() },
            prev_x: if alloc_now { vec![0.0; h] } else { Vec::new() },
            q_buf: [0.0; TITANS_MAX_HEAD_DIM],
            k_buf: [0.0; TITANS_MAX_HEAD_DIM],
            zk_buf: [0.0; TITANS_MAX_MLP_DIM],
            ak_buf: [0.0; TITANS_MAX_MLP_DIM],
            e_buf: [0.0; TITANS_MAX_HEAD_DIM],
            dzk_buf: [0.0; TITANS_MAX_MLP_DIM],
            zq_buf: [0.0; TITANS_MAX_MLP_DIM],
            aq_buf: [0.0; TITANS_MAX_MLP_DIM],
            uq_buf: [0.0; TITANS_MAX_HEAD_DIM],
        }
    }

    #[inline]
    fn ensure_allocated(&mut self, proj_dim: usize, h: usize) {
        if self.s.len() != self.s_len {
            self.s.resize(self.s_len, 0.0);
        }
        if self.anchor.len() != self.anchor_len {
            self.anchor.resize(self.anchor_len, 0.0);
        }
        if self.proj.len() < proj_dim {
            self.proj.resize(proj_dim, 0.0);
        }
        if self.enc.len() < h {
            self.enc.resize(h, 0.0);
        }
        if self.prev_x.len() < h {
            self.prev_x.resize(h, 0.0);
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.s.fill(0.0);
        self.anchor.fill(0.0);
        self.chunk_pos = 0;
        self.x.fill(0.0);
        self.x_norm.fill(0.0);
        self.o.fill(0.0);
    }

    #[inline]
    pub fn release_memory(&mut self) {
        self.s = Vec::new();
        self.anchor = Vec::new();
        self.proj = Vec::new();
        self.enc = Vec::new();
        self.prev_x = Vec::new();
        self.chunk_pos = 0;
        self.x.fill(0.0);
        self.x_norm.fill(0.0);
        self.o.fill(0.0);
    }

    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        if src.s.is_empty() {
            self.reset();
            return;
        }
        if self.s.len() != src.s.len() {
            self.s.resize(src.s.len(), 0.0);
        }
        self.s.copy_from_slice(&src.s);
        if self.anchor.len() != src.anchor.len() {
            self.anchor.resize(src.anchor.len(), 0.0);
        }
        self.anchor.copy_from_slice(&src.anchor);
        self.chunk_pos = src.chunk_pos;
        self.x.copy_from_slice(&src.x);
        self.x_norm.copy_from_slice(&src.x_norm);
        self.o.copy_from_slice(&src.o);
    }
}

/// First-class Titans (`TTT-MLP`) multi-head policy in `watt-rl-sdk`.
#[derive(Debug, Clone)]
pub struct TitansPolicy {
    pub obs_dim: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub mlp_dim: usize,
    pub chunk_size: usize,
    pub num_layers: usize,
    pub loops: u8,
    pub final_norm: bool,
    pub enc_w: Vec<f32>,
    pub enc_b: Vec<f32>,
    pub layers: Vec<TitansLayer>,
    pub heads: Vec<DecisionHead>,
    pub critic_w: Vec<f32>,
    pub critic_b: f32,
    pub event: Option<crate::events::EventEmbeddings>,
}

impl TitansPolicy {
    #[inline]
    #[must_use]
    pub fn proj_dim(&self) -> usize {
        3 * self.hidden + 3 * self.n_heads
    }

    #[must_use]
    pub fn new_state(&self) -> TitansState {
        TitansState::for_policy(self)
    }

    #[must_use]
    pub(crate) fn new_state_compact(&self) -> TitansState {
        TitansState::for_policy_compact(self)
    }

    /// Load a `titans` safetensors checkpoint.
    ///
    /// # Errors
    /// Invalid header, shape mismatch, or missing tensors.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let (parsed, blob) = split_safetensors(bytes)?;
        Self::from_parsed(&parsed, blob)
    }

    pub(crate) fn from_parsed(parsed: &ParsedHeader, blob: &[u8]) -> Result<Self, PolicyError> {
        if parsed.meta.get("arch").map(String::as_str) != Some("titans") {
            return Err(PolicyError::InvalidShape(
                "expected arch=\"titans\" in safetensors metadata".into(),
            ));
        }
        let obs_dim = parse_meta_usize(&parsed.meta, "obs_dim")?;
        let hidden = parse_meta_usize(&parsed.meta, "hidden")?;
        let n_heads = parse_meta_usize(&parsed.meta, "n_heads")?;
        let mlp_dim = parse_meta_usize(&parsed.meta, "mlp_dim")?;
        let chunk_size = parse_meta_opt(&parsed.meta, "chunk_size", 16).max(1);
        let num_layers = parse_meta_usize(&parsed.meta, "layers")
            .or_else(|_| parse_meta_usize(&parsed.meta, "num_layers"))?;
        let loops = (parse_meta_opt(&parsed.meta, "loops", 1).clamp(1, 8)) as u8;
        let final_norm = parse_meta_opt(&parsed.meta, "final_norm", 1) != 0;

        if n_heads == 0 || !hidden.is_multiple_of(n_heads) {
            return Err(PolicyError::InvalidShape(format!(
                "titans hidden ({hidden}) must be divisible by n_heads ({n_heads})"
            )));
        }
        let d = hidden / n_heads;
        if d > TITANS_MAX_HEAD_DIM || mlp_dim == 0 || mlp_dim > TITANS_MAX_MLP_DIM {
            return Err(PolicyError::InvalidShape(format!(
                "titans head_dim={d} (max {TITANS_MAX_HEAD_DIM}) or mlp_dim={mlp_dim} (max {TITANS_MAX_MLP_DIM}) out of bounds"
            )));
        }

        let t = &parsed.tensors;
        let (enc_w, enc_b) = read_linear(t, blob, "enc", obs_dim, hidden)?;
        let pd = 3 * hidden + 3 * n_heads;
        let dm_stride = d * mlp_dim;
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let (w_in, b_in) = read_linear(t, blob, &format!("layers.{l}.in_proj"), hidden, pd)?;
            let w1_all = read_f32_tensor(
                t,
                blob,
                &format!("layers.{l}.mem.w1_init"),
                &[n_heads, d, mlp_dim],
            )?;
            let w2_all = read_f32_tensor(
                t,
                blob,
                &format!("layers.{l}.mem.w2_init"),
                &[n_heads, mlp_dim, d],
            )?;
            let mut w0 = Vec::with_capacity(n_heads * 2 * dm_stride);
            for head in 0..n_heads {
                w0.extend_from_slice(&w1_all[head * dm_stride..(head + 1) * dm_stride]);
                w0.extend_from_slice(&w2_all[head * dm_stride..(head + 1) * dm_stride]);
            }
            let (w_out, b_out) =
                read_linear(t, blob, &format!("layers.{l}.out_proj"), hidden, hidden)?;
            layers.push(TitansLayer {
                w_in,
                b_in,
                w0,
                w_out,
                b_out,
            });
        }
        let heads = read_actor_heads(parsed, blob, hidden)?;
        let (critic_w, critic_b) = if t.contains_key("critic.weight") {
            let (cw, cb) = read_linear(t, blob, "critic", hidden, 1)?;
            (cw, cb[0])
        } else {
            (vec![0.0; hidden], 0.0)
        };
        let event = read_event_tensors(parsed, blob, hidden)?;

        Ok(Self {
            obs_dim,
            hidden,
            n_heads,
            mlp_dim,
            chunk_size,
            num_layers,
            loops,
            final_norm,
            enc_w,
            enc_b,
            layers,
            heads,
            critic_w,
            critic_b,
            event,
        })
    }

    #[must_use]
    pub fn to_safetensors_bytes(
        &self,
        input_schema: &watt_train_schema::input::InputSchema,
    ) -> Vec<u8> {
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        push_linear(
            &mut tensors,
            "enc",
            &self.enc_w,
            &self.enc_b,
            self.hidden,
            self.obs_dim,
        );
        let pd = self.proj_dim();
        let d = self.hidden / self.n_heads;
        let dm_stride = d * self.mlp_dim;
        for (l, layer) in self.layers.iter().enumerate() {
            push_linear(
                &mut tensors,
                &format!("layers.{l}.in_proj"),
                &layer.w_in,
                &layer.b_in,
                pd,
                self.hidden,
            );
            let mut w1_all = Vec::with_capacity(self.n_heads * dm_stride);
            let mut w2_all = Vec::with_capacity(self.n_heads * dm_stride);
            for head in 0..self.n_heads {
                let b = head * 2 * dm_stride;
                w1_all.extend_from_slice(&layer.w0[b..b + dm_stride]);
                w2_all.extend_from_slice(&layer.w0[b + dm_stride..b + 2 * dm_stride]);
            }
            tensors.push((
                format!("layers.{l}.mem.w1_init"),
                vec![self.n_heads, d, self.mlp_dim],
                w1_all,
            ));
            tensors.push((
                format!("layers.{l}.mem.w2_init"),
                vec![self.n_heads, self.mlp_dim, d],
                w2_all,
            ));
            push_linear(
                &mut tensors,
                &format!("layers.{l}.out_proj"),
                &layer.w_out,
                &layer.b_out,
                self.hidden,
                self.hidden,
            );
        }
        push_actor_tensors(&mut tensors, &self.heads, self.hidden);
        if !self.critic_w.is_empty() {
            push_linear(
                &mut tensors,
                "critic",
                &self.critic_w,
                &[self.critic_b],
                1,
                self.hidden,
            );
        }
        if let Some(ev) = &self.event {
            push_event_tensors(&mut tensors, ev);
        }

        let mut hdr = format!(
            "{{\"__metadata__\":{{\"arch\":\"titans\",\"obs_dim\":\"{}\",\"hidden\":\"{}\",\"n_heads\":\"{}\",\"mlp_dim\":\"{}\",\"chunk_size\":\"{}\",\"layers\":\"{}\",\"loops\":\"{}\",\"final_norm\":\"{}\"",
            self.obs_dim,
            self.hidden,
            self.n_heads,
            self.mlp_dim,
            self.chunk_size,
            self.num_layers,
            self.loops.max(1),
            u8::from(self.final_norm),
        );
        push_input_schema(&mut hdr, input_schema);
        push_head_meta(&mut hdr, &self.heads);
        if let Some(ev) = &self.event {
            push_event_meta(&mut hdr, ev);
        }
        serialize_safetensors(hdr, &tensors)
    }

    #[inline]
    fn run_layers_once(&self, state: &mut TitansState) {
        let h_dim = self.hidden;
        let nh = self.n_heads;
        let d = h_dim / nh;
        let dm = self.mlp_dim;
        let dm_stride = d * dm;
        let s_stride = 4 * dm_stride;
        let a_stride = 2 * dm_stride;
        let pd = self.proj_dim();
        let refresh_anchor = state.chunk_pos == 0;

        for l in 0..self.num_layers {
            let layer = &self.layers[l];
            rmsnorm_row_out(&state.x[..h_dim], &mut state.x_norm[..h_dim]);
            matvec_fma4(
                &layer.w_in,
                &layer.b_in,
                &state.x_norm[..h_dim],
                pd,
                h_dim,
                &mut state.proj[..pd],
            );

            for head in 0..nh {
                let s_base = (l * nh + head) * s_stride;
                let a_base = (l * nh + head) * a_stride;
                let w0_base = head * 2 * dm_stride;

                if refresh_anchor {
                    state.anchor[a_base..a_base + dm_stride]
                        .copy_from_slice(&state.s[s_base..s_base + dm_stride]);
                    state.anchor[a_base + dm_stride..a_base + 2 * dm_stride]
                        .copy_from_slice(&state.s[s_base + 2 * dm_stride..s_base + 3 * dm_stride]);
                }

                let q_raw = &state.proj[head * d..(head + 1) * d];
                let k_raw = &state.proj[h_dim + head * d..h_dim + (head + 1) * d];
                let v = &state.proj[2 * h_dim + head * d..2 * h_dim + (head + 1) * d];
                qk_norm_row(q_raw, &mut state.q_buf[..d]);
                qk_norm_row(k_raw, &mut state.k_buf[..d]);

                let eta = sigmoid_f32(state.proj[3 * h_dim + head]);
                let beta = 1.0 - sigmoid_f32(state.proj[3 * h_dim + nh + head]);
                let s_th = sigmoid_f32(state.proj[3 * h_dim + 2 * nh + head]);
                let theta =
                    (TITANS_THETA_MAX / (self.chunk_size.max(1) as f32)) * (1.0 - eta) * s_th;

                let w1_0 = &layer.w0[w0_base..w0_base + dm_stride];
                let w2_0 = &layer.w0[w0_base + dm_stride..w0_base + 2 * dm_stride];
                let w1_anc = &state.anchor[a_base..a_base + dm_stride];
                let w2_anc = &state.anchor[a_base + dm_stride..a_base + 2 * dm_stride];

                for m in 0..dm {
                    let mut acc = 0.0f32;
                    for r in 0..d {
                        acc = state.k_buf[r].mul_add(w1_0[r * dm + m] + w1_anc[r * dm + m], acc);
                    }
                    state.zk_buf[m] = acc;
                    state.ak_buf[m] = silu_f32(acc);
                }
                for j in 0..d {
                    let mut acc = state.k_buf[j] - v[j];
                    for m in 0..dm {
                        acc = state.ak_buf[m].mul_add(w2_0[m * d + j] + w2_anc[m * d + j], acc);
                    }
                    // Miras Pseudo-Huber inner surprise gradient: e = r / sqrt(1 + r^2) in (-1, 1).
                    state.e_buf[j] = acc / (1.0 + acc * acc).sqrt();
                }
                for m in 0..dm {
                    let mut da = 0.0f32;
                    for j in 0..d {
                        da = state.e_buf[j].mul_add(w2_0[m * d + j] + w2_anc[m * d + j], da);
                    }
                    state.dzk_buf[m] = da * silu_grad_f32(state.zk_buf[m]);
                }

                let (w1_slice, rest1) = state.s[s_base..s_base + s_stride].split_at_mut(dm_stride);
                let (s1_slice, rest2) = rest1.split_at_mut(dm_stride);
                let (w2_slice, s2_slice) = rest2.split_at_mut(dm_stride);

                for r in 0..d {
                    let k_th = state.k_buf[r] * theta;
                    let row_off = r * dm;
                    for m in 0..dm {
                        let g1_th = k_th * state.dzk_buf[m];
                        let s_new = eta.mul_add(s1_slice[row_off + m], -g1_th);
                        s1_slice[row_off + m] = s_new;
                        w1_slice[row_off + m] = beta.mul_add(w1_slice[row_off + m], s_new);
                    }
                }
                for m in 0..dm {
                    let ak_th = state.ak_buf[m] * theta;
                    let row_off = m * d;
                    for j in 0..d {
                        let g2_th = ak_th * state.e_buf[j];
                        let s_new = eta.mul_add(s2_slice[row_off + j], -g2_th);
                        s2_slice[row_off + j] = s_new;
                        w2_slice[row_off + j] = beta.mul_add(w2_slice[row_off + j], s_new);
                    }
                }

                for m in 0..dm {
                    let mut acc = 0.0f32;
                    for r in 0..d {
                        acc = state.q_buf[r].mul_add(w1_0[r * dm + m] + w1_slice[r * dm + m], acc);
                    }
                    state.zq_buf[m] = acc;
                    state.aq_buf[m] = silu_f32(acc);
                }
                for j in 0..d {
                    let mut acc = state.q_buf[j];
                    for m in 0..dm {
                        acc = state.aq_buf[m].mul_add(w2_0[m * d + j] + w2_slice[m * d + j], acc);
                    }
                    state.uq_buf[j] = acc;
                }
                rmsnorm_row_inplace(&mut state.uq_buf[..d]);
                state.o[head * d..(head + 1) * d].copy_from_slice(&state.uq_buf[..d]);
            }

            // Residual output projection: state.x += w_out @ state.o + b_out
            matvec_fma4(
                &layer.w_out,
                &layer.b_out,
                &state.o[..h_dim],
                h_dim,
                h_dim,
                &mut state.x_norm[..h_dim],
            );
            for (dst, &delta) in state.x[..h_dim].iter_mut().zip(&state.x_norm[..h_dim]) {
                *dst += delta;
            }
        }

        if self.final_norm {
            rmsnorm_row_inplace(&mut state.x[..h_dim]);
        }

        state.chunk_pos += 1;
        if state.chunk_pos >= self.chunk_size {
            state.chunk_pos = 0;
        }
    }

    /// Advance the Titans trunk for one event with `loops 1..=8` and optional adaptive halting (`0` allocs).
    pub fn step_event_adaptive_with(
        &self,
        obs: &[f32],
        ev: &crate::events::EventInput<'_>,
        adaptive: Option<AdaptiveLoops>,
        state: &mut TitansState,
    ) -> u8 {
        let h_dim = self.hidden;
        let pd = self.proj_dim();
        state.ensure_allocated(pd, h_dim);

        matvec_fma4(
            &self.enc_w,
            &self.enc_b,
            &obs[..self.obs_dim],
            h_dim,
            self.obs_dim,
            &mut state.enc[..h_dim],
        );
        if let Some(emb) = &self.event {
            emb.add_into(&mut state.enc[..h_dim], ev);
        }

        let (min_l, max_l, eps) = match adaptive {
            Some(a) => (
                a.min_loops.max(1),
                a.max_loops.max(a.min_loops.max(1)).min(8),
                a.delta_eps,
            ),
            None => {
                let k = self.loops.clamp(1, 8);
                (k, k, 0.0)
            }
        };

        let mut ran = 0u8;
        for lp in 0..max_l {
            if lp > 0 {
                state.prev_x[..h_dim].copy_from_slice(&state.x[..h_dim]);
            }
            state.x[..h_dim].copy_from_slice(&state.enc[..h_dim]);
            self.run_layers_once(state);
            ran = lp + 1;
            if ran >= min_l && lp > 0 && eps > 0.0 {
                let mut sq = 0.0f32;
                for (&a, &b) in state.x[..h_dim].iter().zip(&state.prev_x[..h_dim]) {
                    let diff = a - b;
                    sq = diff.mul_add(diff, sq);
                }
                if (sq / (h_dim as f32)).sqrt() <= eps {
                    break;
                }
            }
        }
        state.x_norm[..h_dim].copy_from_slice(&state.x[..h_dim]);
        ran
    }

    pub(crate) fn step_events_batch_with<S: StateAccess<TitansState>>(
        &self,
        batch: usize,
        obs_flat: &[f32],
        evs: &[crate::events::EventInput<'_>],
        adaptive: Option<AdaptiveLoops>,
        bufs: &mut WaveBufs,
        states: &mut S,
    ) -> u8 {
        let h_dim = self.hidden;
        let o_dim = self.obs_dim;
        let mut last_ran = 1u8;
        for i in 0..batch {
            let obs = &obs_flat[i * o_dim..(i + 1) * o_dim];
            let dst = &mut bufs.x_batch[i * h_dim..(i + 1) * h_dim];
            states.with_state(i, |st| {
                last_ran = self.step_event_adaptive_with(obs, &evs[i], adaptive, st);
                dst.copy_from_slice(&st.x[..h_dim]);
            });
        }
        last_ran
    }

    #[inline]
    pub fn read_head_logits(&self, head_idx: usize, state: &TitansState, out: &mut [f32]) {
        self.heads[head_idx].project(&state.x[..self.hidden], out);
    }

    #[inline]
    #[must_use]
    pub fn read_value(&self, state: &TitansState) -> f32 {
        dot_f32_fma8(&self.critic_w, &state.x[..self.hidden]) + self.critic_b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multihead::HeadKind;

    #[test]
    fn titans_safetensors_roundtrip_and_zero_alloc_step() {
        let (obs_dim, hidden, n_heads, mlp_dim, layers) = (6usize, 16usize, 2usize, 8usize, 2usize);
        let d = hidden / n_heads;
        let pd = 3 * hidden + 3 * n_heads;
        let mut l_vec = Vec::new();
        for _ in 0..layers {
            l_vec.push(TitansLayer {
                w_in: vec![0.05; pd * hidden],
                b_in: vec![0.0; pd],
                w0: vec![0.03; n_heads * 2 * d * mlp_dim],
                w_out: vec![0.02; hidden * hidden],
                b_out: vec![0.0; hidden],
            });
        }
        let pol = TitansPolicy {
            obs_dim,
            hidden,
            n_heads,
            mlp_dim,
            chunk_size: 4,
            num_layers: layers,
            loops: 2,
            final_norm: true,
            enc_w: vec![0.1; hidden * obs_dim],
            enc_b: vec![0.0; hidden],
            layers: l_vec,
            heads: vec![DecisionHead::with_kind(
                "act",
                HeadKind::Discrete,
                3,
                hidden,
                vec![0.05; 3 * hidden],
                vec![0.0; 3],
            )
            .unwrap()],
            critic_w: vec![0.01; hidden],
            critic_b: 0.0,
            event: None,
        };
        let schema = watt_train_schema::input::InputSchema {
            kinds: Vec::new(),
            fields: Vec::new(),
            dim: obs_dim as u32,
            emb_dim: 0,
            ref_slots: Vec::new(),
        };
        let bytes = pol.to_safetensors_bytes(&schema);
        let loaded = TitansPolicy::from_safetensors_bytes(&bytes).expect("reload");
        assert_eq!(loaded.loops, 2);
        assert_eq!(loaded.mlp_dim, mlp_dim);
        let mut st = loaded.new_state();
        let s_ptr = st.s.as_ptr();
        let obs = vec![0.25f32; obs_dim];
        let ev = crate::events::EventInput::default();
        let ran = loaded.step_event_adaptive_with(&obs, &ev, None, &mut st);
        assert_eq!(ran, 2);
        assert_eq!(st.s.as_ptr(), s_ptr, "zero reallocations on step");
        let mut logits = [0.0f32; 3];
        loaded.read_head_logits(0, &st, &mut logits);
        assert!(logits.iter().all(|v| v.is_finite()));

        // Verify unconditional long-horizon C=16 stability under high eta/theta + shock inputs.
        let mut pol_long = loaded;
        pol_long.chunk_size = 16;
        for layer in &mut pol_long.layers {
            for h in 0..n_heads {
                layer.b_in[3 * hidden + h] = 3.0;
                layer.b_in[3 * hidden + 2 * n_heads + h] = 4.0;
            }
        }
        let mut st_long = pol_long.new_state();
        let s_long_ptr = st_long.s.as_ptr();
        for t in 0..1024usize {
            let shock: Vec<f32> = (0..obs_dim)
                .map(|i| if (i + t) % 3 == 0 { 50.0 } else { -12.0 })
                .collect();
            pol_long.step_event_adaptive_with(&shock, &ev, None, &mut st_long);
        }
        assert_eq!(
            st_long.s.as_ptr(),
            s_long_ptr,
            "zero allocs over 1024 ticks"
        );
        pol_long.read_head_logits(0, &st_long, &mut logits);
        assert!(logits.iter().all(|v| v.is_finite()));

        // Verify L2 QK-Norm produces unit-bounded norm (`||q||_2 <= 1.0`), matching `titans_fwd.wgsl`
        // (not RMSNorm which would scale by `sqrt(d) = 4.0`).
        let raw = [3.0f32; 16];
        let mut qn = [0.0f32; 16];
        qk_norm_row(&raw, &mut qn);
        let l2_sq: f32 = qn.iter().map(|v| v * v).sum();
        assert!(
            (l2_sq - 1.0).abs() < 1e-4,
            "qk_norm_row must be L2 unit-normalized, got ||q||_2^2={l2_sq}"
        );
    }
}
