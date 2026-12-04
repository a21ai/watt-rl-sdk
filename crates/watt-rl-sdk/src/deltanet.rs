//! Zero-dependency, zero-allocation Gated DeltaNet recurrent policy inference & SafeTensors loader (`v0.9.3`).
//!
//! Matches `watt-train`'s `--arch deltanet --deltanet-heads` (`deltanet_ppo.rs` / `deltanet_ppo_scan.wgsl`)
//! forward pass bit-closely (`< 1e-5` max abs diff vs reference) with **`0` heap allocations** per step
//! and `#![forbid(unsafe_code)]`.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::multihead::{DecisionHead, HeadKind};
use crate::policy::{dot4_f32_fma8, dot_f32_fma8, PolicyError};
use crate::ttc::{softmax_top2_margin, LoopedStepConfig, LoopedStepReport};

/// Maximum per-head dimension supported on the stack (`hidden / n_heads <= 64`, matching `watt-train`).
pub const DELTANET_MAX_HEAD_DIM: usize = 64;

#[inline]
fn sigmoid_exact(x: f32) -> f32 {
    let c = x.clamp(-60.0, 60.0);
    1.0 / (1.0 + (-c).exp())
}

#[inline]
fn symexp(y: f32) -> f32 {
    let a = y.abs().min(20.0);
    let mag = a.exp() - 1.0;
    if y < 0.0 {
        -mag
    } else {
        mag
    }
}

/// Single Gated DeltaNet layer stored in inference-optimal row-major `[out_dim, in_dim]` layout.
#[derive(Debug, Clone)]
pub struct DeltaNetLayer {
    /// `[proj_dim, hidden]` row-major where `proj_dim = 3 * hidden + 2 * n_heads`.
    pub w_in: Vec<f32>,
    /// `[proj_dim]`.
    pub b_in: Vec<f32>,
    /// `[hidden, hidden]` row-major.
    pub w_out: Vec<f32>,
    /// `[hidden]`.
    pub b_out: Vec<f32>,
}

/// Reusable zero-allocation recurrent state + scratch buffers for [`DeltaNetPolicy`].
#[derive(Debug, Clone)]
pub struct DeltaNetState {
    /// Associative key-value matrix memory `[num_layers * n_heads * head_dim * head_dim]`.
    pub s: Vec<f32>,
    /// Current trunk hidden vector `[hidden]`.
    pub x: Vec<f32>,
    /// Scratch buffer for `in_proj` `[3 * hidden + 2 * n_heads]`.
    pub proj: Vec<f32>,
    /// Scratch buffer for multi-head attention output `[hidden]`.
    pub o: Vec<f32>,
    pub num_layers: usize,
    pub hidden: usize,
    pub n_heads: usize,
}

impl DeltaNetState {
    /// Allocate a zero-initialized [`DeltaNetState`] sized for `(num_layers, hidden, n_heads)`.
    #[must_use]
    pub fn with_dims(num_layers: usize, hidden: usize, n_heads: usize) -> Self {
        let head_dim = hidden.checked_div(n_heads).unwrap_or(0);
        let proj_dim = 3 * hidden + 2 * n_heads;
        Self {
            s: vec![0.0f32; num_layers * n_heads * head_dim * head_dim],
            x: vec![0.0f32; hidden],
            proj: vec![0.0f32; proj_dim],
            o: vec![0.0f32; hidden],
            num_layers,
            hidden,
            n_heads,
        }
    }

    /// Reset all recurrent matrix states and hidden activations to zero (`0` heap allocations).
    #[inline]
    pub fn reset(&mut self) {
        self.s.fill(0.0);
        self.x.fill(0.0);
    }
}

/// Complete Gated DeltaNet multi-head actor-critic policy (`0` external deps, `0` allocs on step).
#[derive(Debug, Clone)]
pub struct DeltaNetPolicy {
    pub obs_dim: usize,
    pub hidden: usize,
    pub n_heads: usize,
    pub num_layers: usize,
    pub symlog_critic: bool,
    pub critic_bins: usize,
    /// Optional schema hash from SafeTensors `__metadata__` (`0` if absent).
    pub schema_hash: u64,
    /// `[hidden, obs_dim]` row-major.
    pub enc_w: Vec<f32>,
    /// `[hidden]`.
    pub enc_b: Vec<f32>,
    pub layers: Vec<DeltaNetLayer>,
    /// Multi-head actor projections (`[num_actions, hidden]` row-major).
    pub heads: Vec<DecisionHead>,
    /// `[critic_bins, hidden]` row-major.
    pub critic_w: Vec<f32>,
    /// `[critic_bins]`.
    pub critic_b: Vec<f32>,
}

impl DeltaNetPolicy {
    /// Per-head dimension (`hidden / n_heads`).
    #[inline]
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.hidden / self.n_heads
    }

    /// Per-layer projection width (`3 * hidden + 2 * n_heads`).
    #[inline]
    #[must_use]
    pub fn proj_dim(&self) -> usize {
        3 * self.hidden + 2 * self.n_heads
    }

    /// Allocate a matching reusable [`DeltaNetState`].
    #[must_use]
    pub fn new_state(&self) -> DeltaNetState {
        DeltaNetState::with_dims(self.num_layers, self.hidden, self.n_heads)
    }

    /// Quick sniff check for `watt-train` `deltanet-safetensors` payloads (no allocations).
    #[must_use]
    pub fn looks_like_safetensors(bytes: &[u8]) -> bool {
        if bytes.len() < 16 {
            return false;
        }
        let header_len = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) as usize;
        if !(2..=16 * 1024 * 1024).contains(&header_len) {
            return false;
        }
        if 8usize.saturating_add(header_len) > bytes.len() {
            return false;
        }
        let Ok(hdr) = std::str::from_utf8(&bytes[8..8 + header_len]) else {
            return false;
        };
        let trimmed = hdr.trim_start();
        trimmed.starts_with('{')
            && trimmed.contains("\"__metadata__\"")
            && trimmed.contains("\"deltanet\"")
    }

    /// Load a `watt-train` `deltanet-safetensors` checkpoint (`format: "deltanet-safetensors"`).
    ///
    /// Transposes weight matrices from `[in_dim, out_dim]` to `[out_dim, in_dim]` once at load
    /// time so every live inference step runs contiguous 4-row FMA dot products with `0` allocs.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        if bytes.len() < 16 {
            return Err(PolicyError::InvalidShape(
                "deltanet safetensors too short".into(),
            ));
        }
        let header_len = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]) as usize;
        if header_len < 2 || 8usize.saturating_add(header_len) > bytes.len() {
            return Err(PolicyError::InvalidShape(format!(
                "invalid safetensors header_len {header_len} for payload len {}",
                bytes.len()
            )));
        }
        let header_str = std::str::from_utf8(&bytes[8..8 + header_len])
            .map_err(|e| PolicyError::Parse(format!("safetensors header utf8: {e}")))?;
        let data_blob = &bytes[8 + header_len..];

        let parsed = parse_safetensors_header(header_str)?;
        if parsed.meta.get("arch").map(String::as_str) != Some("deltanet") {
            return Err(PolicyError::InvalidShape(format!(
                "safetensors __metadata__.arch is not 'deltanet' (got {:?})",
                parsed.meta.get("arch")
            )));
        }

        let obs_dim = parse_meta_usize(&parsed.meta, "obs_dim")?;
        let hidden = parse_meta_usize(&parsed.meta, "hidden")?;
        let n_heads = parse_meta_usize(&parsed.meta, "n_heads")?;
        let num_layers = parse_meta_usize(&parsed.meta, "layers")?;
        if obs_dim == 0 || hidden == 0 || n_heads == 0 || num_layers == 0 {
            return Err(PolicyError::InvalidShape(
                "deltanet obs_dim, hidden, n_heads, and layers must be > 0".into(),
            ));
        }
        if !hidden.is_multiple_of(n_heads) {
            return Err(PolicyError::InvalidShape(format!(
                "deltanet hidden ({hidden}) must be divisible by n_heads ({n_heads})"
            )));
        }
        let head_dim = hidden / n_heads;
        if head_dim > DELTANET_MAX_HEAD_DIM {
            return Err(PolicyError::InvalidShape(format!(
                "deltanet head_dim ({head_dim}) > max {DELTANET_MAX_HEAD_DIM}"
            )));
        }
        let symlog_critic = parsed
            .meta
            .get("symlog_critic")
            .is_some_and(|v| v == "true");
        let critic_bins = parsed
            .meta
            .get("critic_bins")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if symlog_critic { 41 } else { 1 });
        let schema_hash = parsed
            .meta
            .get("schema_hash")
            .map(|s| parse_hex_or_dec_u64(s))
            .unwrap_or(0);

        let proj_dim = 3 * hidden + 2 * n_heads;

        let enc_w_raw = read_f32_tensor(&parsed.tensors, data_blob, "enc.weight", &[obs_dim, hidden])?;
        let enc_b = read_f32_tensor(&parsed.tensors, data_blob, "enc.bias", &[hidden])?;
        let enc_w = transpose_2d(&enc_w_raw, obs_dim, hidden);

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let w_in_raw = read_f32_tensor(
                &parsed.tensors,
                data_blob,
                &format!("layers.{l}.in_proj.weight"),
                &[hidden, proj_dim],
            )?;
            let b_in = read_f32_tensor(
                &parsed.tensors,
                data_blob,
                &format!("layers.{l}.in_proj.bias"),
                &[proj_dim],
            )?;
            let w_out_raw = read_f32_tensor(
                &parsed.tensors,
                data_blob,
                &format!("layers.{l}.out_proj.weight"),
                &[hidden, hidden],
            )?;
            let b_out = read_f32_tensor(
                &parsed.tensors,
                data_blob,
                &format!("layers.{l}.out_proj.bias"),
                &[hidden],
            )?;
            layers.push(DeltaNetLayer {
                w_in: transpose_2d(&w_in_raw, hidden, proj_dim),
                b_in,
                w_out: transpose_2d(&w_out_raw, hidden, hidden),
                b_out,
            });
        }

        // Discover actor.0, actor.1, ... sequentially
        let head_kinds: Vec<HeadKind> = parsed
            .meta
            .get("head_kinds")
            .map(|csv| {
                csv.split(',')
                    .map(|k| match k.trim().to_ascii_lowercase().as_str() {
                        "continuous" | "cont" | "c" => HeadKind::Continuous,
                        "binary" | "sigmoid" | "b" => HeadKind::BinarySigmoid,
                        _ => HeadKind::Discrete,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let head_names: Vec<String> = parsed
            .meta
            .get("head_names")
            .map(|csv| csv.split(',').map(|s| s.trim().to_string()).collect())
            .unwrap_or_default();

        let mut heads = Vec::new();
        let mut hi = 0usize;
        while let Some(info) = parsed.tensors.get(&format!("actor.{hi}.weight")) {
            if info.shape.len() != 2 || info.shape[0] != hidden {
                return Err(PolicyError::InvalidShape(format!(
                    "actor.{hi}.weight shape {:?} incompatible with hidden={hidden}",
                    info.shape
                )));
            }
            let act_dim = info.shape[1];
            let w_raw = read_f32_tensor(
                &parsed.tensors,
                data_blob,
                &format!("actor.{hi}.weight"),
                &[hidden, act_dim],
            )?;
            let b = read_f32_tensor(
                &parsed.tensors,
                data_blob,
                &format!("actor.{hi}.bias"),
                &[act_dim],
            )?;
            let w_t = transpose_2d(&w_raw, hidden, act_dim);
            let name = head_names
                .get(hi)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("head_{hi}"));
            let kind = head_kinds.get(hi).copied().unwrap_or(HeadKind::Discrete);
            heads.push(DecisionHead::with_kind(name, kind, act_dim, hidden, w_t, b)?);
            hi += 1;
        }
        if heads.is_empty() {
            return Err(PolicyError::InvalidShape(
                "deltanet safetensors missing actor.0.weight".into(),
            ));
        }

        let (critic_w, critic_b) = if parsed.tensors.contains_key("critic.weight") {
            let cw_raw = read_f32_tensor(
                &parsed.tensors,
                data_blob,
                "critic.weight",
                &[hidden, critic_bins],
            )?;
            let cb = read_f32_tensor(&parsed.tensors, data_blob, "critic.bias", &[critic_bins])?;
            (transpose_2d(&cw_raw, hidden, critic_bins), cb)
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(Self {
            obs_dim,
            hidden,
            n_heads,
            num_layers,
            symlog_critic,
            critic_bins,
            schema_hash,
            enc_w,
            enc_b,
            layers,
            heads,
            critic_w,
            critic_b,
        })
    }

    /// Serialize this [`DeltaNetPolicy`] back to canonical `watt-train` `deltanet-safetensors` bytes.
    #[must_use]
    pub fn to_safetensors_bytes(&self) -> Vec<u8> {
        let pd = self.proj_dim();
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        tensors.push((
            "enc.weight".into(),
            vec![self.obs_dim, self.hidden],
            transpose_2d(&self.enc_w, self.hidden, self.obs_dim),
        ));
        tensors.push(("enc.bias".into(), vec![self.hidden], self.enc_b.clone()));
        for (l, blk) in self.layers.iter().enumerate() {
            tensors.push((
                format!("layers.{l}.in_proj.weight"),
                vec![self.hidden, pd],
                transpose_2d(&blk.w_in, pd, self.hidden),
            ));
            tensors.push((format!("layers.{l}.in_proj.bias"), vec![pd], blk.b_in.clone()));
            tensors.push((
                format!("layers.{l}.out_proj.weight"),
                vec![self.hidden, self.hidden],
                transpose_2d(&blk.w_out, self.hidden, self.hidden),
            ));
            tensors.push((
                format!("layers.{l}.out_proj.bias"),
                vec![self.hidden],
                blk.b_out.clone(),
            ));
        }
        for (h, head) in self.heads.iter().enumerate() {
            tensors.push((
                format!("actor.{h}.weight"),
                vec![self.hidden, head.num_actions],
                transpose_2d(&head.weight, head.num_actions, self.hidden),
            ));
            tensors.push((format!("actor.{h}.bias"), vec![head.num_actions], head.bias.clone()));
        }
        if !self.critic_w.is_empty() {
            tensors.push((
                "critic.weight".into(),
                vec![self.hidden, self.critic_bins],
                transpose_2d(&self.critic_w, self.critic_bins, self.hidden),
            ));
            tensors.push((
                "critic.bias".into(),
                vec![self.critic_bins],
                self.critic_b.clone(),
            ));
        }

        let mut hdr = String::with_capacity(512);
        let _ = write!(
            hdr,
            "{{\"__metadata__\":{{\"arch\":\"deltanet\",\"obs_dim\":\"{}\",\"hidden\":\"{}\",\"n_heads\":\"{}\",\"layers\":\"{}\",\"symlog_critic\":\"{}\",\"critic_bins\":\"{}\"",
            self.obs_dim,
            self.hidden,
            self.n_heads,
            self.num_layers,
            self.symlog_critic,
            self.critic_bins
        );
        if self.schema_hash != 0 {
            let _ = write!(hdr, ",\"schema_hash\":\"0x{:016x}\"", self.schema_hash);
        }
        hdr.push('}');

        let mut offset = 0usize;
        for (name, shape, data) in &tensors {
            let nbytes = data.len() * 4;
            let _ = write!(hdr, ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[");
            for (i, d) in shape.iter().enumerate() {
                if i > 0 {
                    hdr.push(',');
                }
                let _ = write!(hdr, "{d}");
            }
            let _ = write!(hdr, "],\"data_offsets\":[{offset},{}]}}", offset + nbytes);
            offset += nbytes;
        }
        hdr.push('}');

        let hdr_bytes = hdr.as_bytes();
        let mut out = Vec::with_capacity(8 + hdr_bytes.len() + offset);
        out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr_bytes);
        for (_, _, data) in &tensors {
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Advance the shared Gated DeltaNet trunk by ONE step (`0` heap allocations).
    #[inline]
    pub fn step_trunk(&self, obs: &[f32], state: &mut DeltaNetState) {
        let h_dim = self.hidden;
        let o_dim = self.obs_dim;
        let n_heads = self.n_heads;
        let d = h_dim / n_heads;
        let pd = self.proj_dim();
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        assert!(
            obs.len() >= o_dim,
            "obs len {} < obs_dim {o_dim}",
            obs.len()
        );
        assert!(
            state.x.len() >= h_dim
                && state.proj.len() >= pd
                && state.o.len() >= h_dim
                && state.s.len() >= self.num_layers * n_heads * d * d,
            "DeltaNetState dims smaller than policy dims"
        );
        let obs = &obs[..o_dim];

        // 1. Linear encoder: x = obs @ W_enc + b_enc (4-row 8-wide FMA).
        matvec_fma4(&self.enc_w, &self.enc_b, obs, h_dim, o_dim, &mut state.x[..h_dim]);

        // 2. Stacked Gated DeltaNet blocks with residual output projection.
        let s_stride = d * d;
        let mut q_buf = [0.0f32; DELTANET_MAX_HEAD_DIM];
        let mut k_buf = [0.0f32; DELTANET_MAX_HEAD_DIM];
        let mut sk_buf = [0.0f32; DELTANET_MAX_HEAD_DIM];
        let mut delta_buf = [0.0f32; DELTANET_MAX_HEAD_DIM];

        for (l, layer) in self.layers.iter().enumerate() {
            matvec_fma4(
                &layer.w_in,
                &layer.b_in,
                &state.x[..h_dim],
                pd,
                h_dim,
                &mut state.proj[..pd],
            );

            for head in 0..n_heads {
                let q_raw = &state.proj[head * d..(head + 1) * d];
                let k_raw = &state.proj[h_dim + head * d..h_dim + (head + 1) * d];
                let v = &state.proj[2 * h_dim + head * d..2 * h_dim + (head + 1) * d];
                let beta = sigmoid_exact(state.proj[3 * h_dim + head]);
                let g = sigmoid_exact(state.proj[3 * h_dim + n_heads + head] + 2.0);

                for i in 0..d {
                    q_buf[i] = q_raw[i] * inv_sqrt_d;
                    k_buf[i] = k_raw[i].tanh() * inv_sqrt_d;
                    sk_buf[i] = 0.0;
                }

                let s_base = (l * n_heads + head) * s_stride;
                let s_mat = &mut state.s[s_base..s_base + s_stride];

                // Pass 1: sk[j] = sum_i (g * S[i, j]) * k[i]
                for (i, &ki) in k_buf[..d].iter().enumerate() {
                    let kg = ki * g;
                    let s_row = &s_mat[i * d..(i + 1) * d];
                    for (sk_j, &s_ij) in sk_buf[..d].iter_mut().zip(s_row.iter()) {
                        *sk_j = s_ij.mul_add(kg, *sk_j);
                    }
                }

                // Pass 2: delta[j] = beta * (v[j] - sk[j])
                for ((dj, &vj), &skj) in delta_buf[..d]
                    .iter_mut()
                    .zip(v.iter())
                    .zip(sk_buf[..d].iter())
                {
                    *dj = beta * (vj - skj);
                }

                // Pass 3: S_new[i, j] = g * S[i, j] + k[i] * delta[j], o[j] = sum_i S_new[i, j] * q[i]
                let o_h = &mut state.o[head * d..(head + 1) * d];
                o_h.fill(0.0);
                for i in 0..d {
                    let ki = k_buf[i];
                    let qi = q_buf[i];
                    let s_row = &mut s_mat[i * d..(i + 1) * d];
                    for ((s_ij, &dj), oj) in s_row
                        .iter_mut()
                        .zip(delta_buf[..d].iter())
                        .zip(o_h.iter_mut())
                    {
                        let s_new = (*s_ij).mul_add(g, ki * dj);
                        *s_ij = s_new;
                        *oj = s_new.mul_add(qi, *oj);
                    }
                }
            }

            // Residual output projection: x += o @ W_out + b_out
            matvec_fma4_add(
                &layer.w_out,
                &layer.b_out,
                &state.o[..h_dim],
                h_dim,
                h_dim,
                &mut state.x[..h_dim],
            );
        }
    }

    /// Project logits/outputs for `head_idx` from the current `state` (`0` heap allocations).
    #[inline]
    pub fn head_logits(
        &self,
        head_idx: usize,
        state: &DeltaNetState,
        logits_out: &mut [f32],
    ) -> bool {
        let Some(head) = self.heads.get(head_idx) else {
            return false;
        };
        head.project(&state.x[..self.hidden], logits_out);
        true
    }

    /// Evaluate the scalar critic value estimate (supporting both scalar and 41-bin Symlog TwoHot
    /// distributional critics with `0` heap allocations).
    #[inline]
    #[must_use]
    pub fn value(&self, state: &DeltaNetState) -> f32 {
        if self.critic_w.is_empty() || self.critic_bins == 0 {
            return 0.0;
        }
        let x = &state.x[..self.hidden];
        if self.critic_bins == 1 {
            return dot_f32_fma8(&self.critic_w[..self.hidden], x) + self.critic_b[0];
        }
        let nb = self.critic_bins.min(64);
        let mut v_logits = [0.0f32; 64];
        matvec_fma4(
            &self.critic_w[..nb * self.hidden],
            &self.critic_b[..nb],
            x,
            nb,
            self.hidden,
            &mut v_logits[..nb],
        );
        let vmax = v_logits[..nb]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut vsum = 0.0f32;
        for v in &mut v_logits[..nb] {
            *v = (*v - vmax).exp();
            vsum += *v;
        }
        let inv_z = 1.0 / vsum.max(1e-30);
        let half_span = 0.5 * ((nb - 1) as f32);
        let mut ey = 0.0f32;
        for (b, &p) in v_logits[..nb].iter().enumerate() {
            ey += p * inv_z * ((b as f32) - half_span);
        }
        symexp(ey)
    }

    /// Advance the DeltaNet trunk with optional adaptive looped refinement (`0` heap allocations),
    /// always projecting head `0` into `logits_out`.
    #[inline]
    pub fn step_looped(
        &self,
        obs: &[f32],
        state: &mut DeltaNetState,
        cfg: LoopedStepConfig,
        logits_out: &mut [f32],
    ) -> LoopedStepReport {
        let min_loops = cfg.min_loops.clamp(1, 8);
        let max_loops = cfg.max_loops.clamp(min_loops, 8);
        let out_dim = self.heads.first().map_or(0, |h| h.num_actions);
        let eff_n = cfg
            .primary_head_len
            .filter(|&k| k > 0 && k <= out_dim)
            .unwrap_or(out_dim);

        let mut initial_margin = 0.0f32;
        let mut final_margin = 0.0f32;
        let mut loops_used = 0u8;

        for tick in 1..=max_loops {
            self.step_trunk(obs, state);
            if out_dim > 0 && logits_out.len() >= out_dim {
                self.heads[0].project(&state.x[..self.hidden], &mut logits_out[..out_dim]);
                let margin = if eff_n >= 2 {
                    softmax_top2_margin(&logits_out[..eff_n]).2
                } else {
                    1.0
                };
                if tick == 1 {
                    initial_margin = margin;
                }
                final_margin = margin;
            }
            loops_used = tick;
            if tick >= min_loops && final_margin >= cfg.margin_threshold {
                break;
            }
        }

        LoopedStepReport {
            loops_used,
            initial_margin,
            final_margin,
        }
    }
}

#[inline]
fn matvec_fma4(w: &[f32], b: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let b0 = r * cols;
        let (d0, d1, d2, d3) = dot4_f32_fma8(
            &w[b0..b0 + cols],
            &w[b0 + cols..b0 + 2 * cols],
            &w[b0 + 2 * cols..b0 + 3 * cols],
            &w[b0 + 3 * cols..b0 + 4 * cols],
            x,
        );
        out[r] = d0 + b[r];
        out[r + 1] = d1 + b[r + 1];
        out[r + 2] = d2 + b[r + 2];
        out[r + 3] = d3 + b[r + 3];
        r += 4;
    }
    while r < rows {
        out[r] = dot_f32_fma8(&w[r * cols..(r + 1) * cols], x) + b[r];
        r += 1;
    }
}

#[inline]
fn matvec_fma4_add(w: &[f32], b: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let b0 = r * cols;
        let (d0, d1, d2, d3) = dot4_f32_fma8(
            &w[b0..b0 + cols],
            &w[b0 + cols..b0 + 2 * cols],
            &w[b0 + 2 * cols..b0 + 3 * cols],
            &w[b0 + 3 * cols..b0 + 4 * cols],
            x,
        );
        out[r] += d0 + b[r];
        out[r + 1] += d1 + b[r + 1];
        out[r + 2] += d2 + b[r + 2];
        out[r + 3] += d3 + b[r + 3];
        r += 4;
    }
    while r < rows {
        out[r] += dot_f32_fma8(&w[r * cols..(r + 1) * cols], x) + b[r];
        r += 1;
    }
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row_base = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[row_base + c];
        }
    }
    dst
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency SafeTensors JSON header parser
// ---------------------------------------------------------------------------

struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    offsets: (usize, usize),
}

struct ParsedHeader {
    meta: HashMap<String, String>,
    tensors: HashMap<String, TensorInfo>,
}

fn parse_meta_usize(meta: &HashMap<String, String>, key: &str) -> Result<usize, PolicyError> {
    let raw = meta
        .get(key)
        .ok_or_else(|| PolicyError::InvalidShape(format!("safetensors missing __metadata__.{key}")))?;
    raw.parse::<usize>()
        .map_err(|e| PolicyError::Parse(format!("invalid __metadata__.{key}='{raw}': {e}")))
}

fn parse_hex_or_dec_u64(s: &str) -> u64 {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).unwrap_or(0)
    } else {
        t.parse::<u64>().unwrap_or(0)
    }
}

fn read_f32_tensor(
    tensors: &HashMap<String, TensorInfo>,
    blob: &[u8],
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>, PolicyError> {
    let info = tensors
        .get(name)
        .ok_or_else(|| PolicyError::InvalidShape(format!("safetensors missing tensor '{name}'")))?;
    if info.dtype != "F32" {
        return Err(PolicyError::InvalidShape(format!(
            "tensor '{name}' expected dtype F32, got '{}'",
            info.dtype
        )));
    }
    if info.shape != expected_shape {
        return Err(PolicyError::InvalidShape(format!(
            "tensor '{name}' shape mismatch: got {:?}, expected {expected_shape:?}",
            info.shape
        )));
    }
    let count: usize = expected_shape.iter().product();
    let expected_bytes = count * 4;
    let (start, end) = info.offsets;
    if start > end || end > blob.len() || (end - start) != expected_bytes {
        return Err(PolicyError::InvalidShape(format!(
            "tensor '{name}' invalid data_offsets [{start}, {end}] (expected {expected_bytes} bytes, blob={})",
            blob.len()
        )));
    }
    let slice = &blob[start..end];
    let mut out = Vec::with_capacity(count);
    for &chunk in slice.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

struct StParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> StParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            src: s.as_bytes(),
            pos: 0,
        }
    }

    fn err(&self, msg: impl Into<String>) -> PolicyError {
        PolicyError::Parse(format!("safetensors json: {} (byte {})", msg.into(), self.pos))
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, b: u8) -> Result<(), PolicyError> {
        self.skip_ws();
        match self.src.get(self.pos) {
            Some(&c) if c == b => {
                self.pos += 1;
                Ok(())
            }
            Some(&c) => Err(self.err(format!("expected '{}', got '{}'", b as char, c as char))),
            None => Err(self.err(format!("unexpected EOF expecting '{}'", b as char))),
        }
    }

    fn parse_string(&mut self) -> Result<String, PolicyError> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self
                        .src
                        .get(self.pos)
                        .ok_or_else(|| self.err("unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => out.push(esc as char),
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_usize(&mut self) -> Result<usize, PolicyError> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.err("expected unsigned integer"));
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| self.err("invalid integer utf8"))?;
        s.parse::<usize>().map_err(|e| self.err(format!("int parse: {e}")))
    }

    fn parse_usize_array(&mut self) -> Result<Vec<usize>, PolicyError> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_usize()?);
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(out);
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn skip_value(&mut self) -> Result<(), PolicyError> {
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected ',' or '}'")),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(self.err("expected ',' or ']'")),
                    }
                }
            }
            Some(_) => {
                while self.pos < self.src.len()
                    && !matches!(
                        self.src[self.pos],
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                    )
                {
                    self.pos += 1;
                }
                Ok(())
            }
            None => Err(self.err("unexpected EOF")),
        }
    }

    fn parse_string_map(&mut self) -> Result<HashMap<String, String>, PolicyError> {
        self.expect(b'{')?;
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            let k = self.parse_string()?;
            self.expect(b':')?;
            let v = self.parse_string()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(map);
                }
                _ => return Err(self.err("expected ',' or '}' in __metadata__")),
            }
        }
    }

    fn parse_tensor_info(&mut self) -> Result<TensorInfo, PolicyError> {
        self.expect(b'{')?;
        let mut dtype = String::new();
        let mut shape = Vec::new();
        let mut offsets = None;
        if self.peek() != Some(b'}') {
            loop {
                let k = self.parse_string()?;
                self.expect(b':')?;
                match k.as_str() {
                    "dtype" => dtype = self.parse_string()?,
                    "shape" => shape = self.parse_usize_array()?,
                    "data_offsets" => {
                        let arr = self.parse_usize_array()?;
                        if arr.len() != 2 {
                            return Err(self.err("data_offsets must have 2 elements"));
                        }
                        offsets = Some((arr[0], arr[1]));
                    }
                    _ => self.skip_value()?,
                }
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => break,
                    _ => return Err(self.err("expected ',' or '}' in tensor entry")),
                }
            }
        }
        self.expect(b'}')?;
        let offsets = offsets.ok_or_else(|| self.err("tensor missing data_offsets"))?;
        Ok(TensorInfo {
            dtype,
            shape,
            offsets,
        })
    }
}

fn parse_safetensors_header(hdr: &str) -> Result<ParsedHeader, PolicyError> {
    let mut p = StParser::new(hdr);
    p.expect(b'{')?;
    let mut meta = HashMap::new();
    let mut tensors = HashMap::new();
    if p.peek() == Some(b'}') {
        return Ok(ParsedHeader { meta, tensors });
    }
    loop {
        let key = p.parse_string()?;
        p.expect(b':')?;
        if key == "__metadata__" {
            meta = p.parse_string_map()?;
        } else {
            let info = p.parse_tensor_info()?;
            tensors.insert(key, info);
        }
        match p.peek() {
            Some(b',') => p.pos += 1,
            Some(b'}') => {
                return Ok(ParsedHeader { meta, tensors });
            }
            _ => return Err(p.err("expected ',' or '}' in header root")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact reference forward pass ported directly from `watt-train`'s `deltanet_ppo.rs`
    /// (`matmul_nt_bias` + `cpu_deltanet_scan_fwd` + residual `out_proj`).
    #[allow(clippy::too_many_arguments)]
    fn reference_deltanet_step(
        obs: &[f32],
        obs_dim: usize,
        hidden: usize,
        n_heads: usize,
        w_enc: &[f32],
        b_enc: &[f32],
        w_in: &[f32],
        b_in: &[f32],
        w_out: &[f32],
        b_out: &[f32],
        w_act: &[f32],
        b_act: &[f32],
        act_dim: usize,
        w_val: &[f32],
        b_val: &[f32],
        s_state: &mut [f32],
    ) -> (Vec<f32>, f32) {
        let pd = 3 * hidden + 2 * n_heads;
        let d = hidden / n_heads;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();

        // x = obs @ w_enc + b_enc
        let mut x = b_enc.to_vec();
        for k in 0..obs_dim {
            for c in 0..hidden {
                x[c] += obs[k] * w_enc[k * hidden + c];
            }
        }

        // proj = x @ w_in + b_in
        let mut proj = b_in.to_vec();
        for k in 0..hidden {
            for c in 0..pd {
                proj[c] += x[k] * w_in[k * pd + c];
            }
        }

        // scan
        let mut o = vec![0.0f32; hidden];
        for h in 0..n_heads {
            let beta = sigmoid_exact(proj[3 * hidden + h]);
            let g = sigmoid_exact(proj[3 * hidden + n_heads + h] + 2.0);
            let s_base = h * d * d;
            for j in 0..d {
                let mut sk = 0.0f32;
                for i in 0..d {
                    let s_dec = s_state[s_base + i * d + j] * g;
                    let k_i = proj[hidden + h * d + i].tanh() * inv_sqrt_d;
                    sk += s_dec * k_i;
                }
                let v_j = proj[2 * hidden + h * d + j];
                let delta_j = beta * (v_j - sk);
                let mut o_j = 0.0f32;
                for i in 0..d {
                    let k_i = proj[hidden + h * d + i].tanh() * inv_sqrt_d;
                    let q_i = proj[h * d + i] * inv_sqrt_d;
                    let s_new = s_state[s_base + i * d + j] * g + k_i * delta_j;
                    s_state[s_base + i * d + j] = s_new;
                    o_j += s_new * q_i;
                }
                o[h * d + j] = o_j;
            }
        }

        // y = x + o @ w_out + b_out
        let mut y = x.clone();
        for c in 0..hidden {
            y[c] += b_out[c];
        }
        for k in 0..hidden {
            for c in 0..hidden {
                y[c] += o[k] * w_out[k * hidden + c];
            }
        }

        // actor + critic
        let mut logits = b_act.to_vec();
        for k in 0..hidden {
            for c in 0..act_dim {
                logits[c] += y[k] * w_act[k * act_dim + c];
            }
        }
        let mut val = b_val[0];
        for k in 0..hidden {
            val += y[k] * w_val[k];
        }
        (logits, val)
    }

    #[test]
    fn deltanet_safetensors_roundtrip_and_bit_close_parity_with_watt_train() {
        let obs_dim = 6;
        let hidden = 16;
        let n_heads = 4;
        let pd = 3 * hidden + 2 * n_heads;
        let act_dim = 3;

        // Deterministic pseudo-random weights in watt-train [in, out] layout
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.4
        };

        let w_enc: Vec<f32> = (0..obs_dim * hidden).map(|_| next_f()).collect();
        let b_enc: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_in: Vec<f32> = (0..hidden * pd).map(|_| next_f()).collect();
        let b_in: Vec<f32> = (0..pd).map(|_| next_f()).collect();
        let w_out: Vec<f32> = (0..hidden * hidden).map(|_| next_f()).collect();
        let b_out: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let w_act: Vec<f32> = (0..hidden * act_dim).map(|_| next_f()).collect();
        let b_act: Vec<f32> = (0..act_dim).map(|_| next_f()).collect();
        let w_val: Vec<f32> = (0..hidden).map(|_| next_f()).collect();
        let b_val: Vec<f32> = vec![0.125];

        let pol = DeltaNetPolicy {
            obs_dim,
            hidden,
            n_heads,
            num_layers: 1,
            symlog_critic: false,
            critic_bins: 1,
            schema_hash: 0xDEAD_BEEF,
            enc_w: transpose_2d(&w_enc, obs_dim, hidden),
            enc_b: b_enc.clone(),
            layers: vec![DeltaNetLayer {
                w_in: transpose_2d(&w_in, hidden, pd),
                b_in: b_in.clone(),
                w_out: transpose_2d(&w_out, hidden, hidden),
                b_out: b_out.clone(),
            }],
            heads: vec![DecisionHead::with_kind(
                "act0",
                HeadKind::Discrete,
                act_dim,
                hidden,
                transpose_2d(&w_act, hidden, act_dim),
                b_act.clone(),
            )
            .unwrap()],
            critic_w: transpose_2d(&w_val, hidden, 1),
            critic_b: b_val.clone(),
        };

        let st_bytes = pol.to_safetensors_bytes();
        assert!(DeltaNetPolicy::looks_like_safetensors(&st_bytes));
        let loaded = DeltaNetPolicy::from_safetensors_bytes(&st_bytes).unwrap();
        assert_eq!(loaded.obs_dim, obs_dim);
        assert_eq!(loaded.hidden, hidden);
        assert_eq!(loaded.n_heads, n_heads);
        assert_eq!(loaded.num_layers, 1);
        assert_eq!(loaded.schema_hash, 0xDEAD_BEEF);

        // Run 5 sequential steps and verify bit-close parity against watt-train reference!
        let mut st_loaded = loaded.new_state();
        let mut s_ref = vec![0.0f32; n_heads * (hidden / n_heads) * (hidden / n_heads)];
        let mut logits_got = [0.0f32; 3];

        for step in 0..5 {
            let obs: Vec<f32> = (0..obs_dim).map(|i| ((step * 7 + i) as f32) * 0.15 - 0.5).collect();
            loaded.step_trunk(&obs, &mut st_loaded);
            assert!(loaded.head_logits(0, &st_loaded, &mut logits_got));
            let v_got = loaded.value(&st_loaded);

            let (logits_ref, v_ref) = reference_deltanet_step(
                &obs, obs_dim, hidden, n_heads, &w_enc, &b_enc, &w_in, &b_in, &w_out, &b_out,
                &w_act, &b_act, act_dim, &w_val, &b_val, &mut s_ref,
            );

            for (g, r) in logits_got.iter().zip(logits_ref.iter()) {
                assert!(
                    (g - r).abs() < 1e-5,
                    "step {step} logit parity mismatch: got {g}, ref {r}"
                );
            }
            assert!(
                (v_got - v_ref).abs() < 1e-5,
                "step {step} value parity mismatch: got {v_got}, ref {v_ref}"
            );
        }
    }
}
