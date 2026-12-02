//! Tiny Zero-Allocation Set / Cross-Entity Transformer (`WST1`, `v0.8.0`).
//!
//! Pure Rust, **0 external dependencies**, `#![forbid(unsafe_code)]`, and **0 heap allocations**
//! on `forward_into` and `forward_looped_into`.
//!
//! Architecture (pre-norm modern transformer tailored for listwise ranking & multi-entity
//! allocation across `K <= 64` candidates/nodes/techs in one shot):
//! - Input linear projection `[in_dim -> d_model]`
//! - `1..=4` layers of:
//!   - `RMSNorm` + multi-head self-attention (`Q, K, V, O`, `n_heads` dividing `d_model`) + residual
//!   - `RMSNorm` + `SwiGLU` FFN (`silu(x @ W_gate^T) * (x @ W_up^T) @ W_down^T`) + residual
//! - Optional **Looped Universal Transformer** mode (`forward_looped_into`, `loops: 1..=4`)
//!   reusing the exact same attention+FFN layers `T` times for multi-step relational reasoning at
//!   zero extra parameter cost.
//! - Final `RMSNorm` + per-entity linear head `[d_model -> out_dim]`.
//!
//! Binary format **`WST1`** supports `to_bytes` / `from_bytes` and `from_bytes_verified` with
//! `WMD1` footer `schema_hash` verification.

use crate::meta::PolicyMetadata;
use crate::policy::{dot4_f32_fma8, dot_f32_fma8, fast_exp_neg_accurate, sigmoid, PolicyError};
use crate::rng::Rng;

/// Binary magic header for [`SetTransformer`] checkpoints (`"WST1"`).
pub const SET_TRANSFORMER_MAGIC: [u8; 4] = *b"WST1";

/// Current `WST1` binary format version.
pub const SET_TRANSFORMER_VERSION: u32 = 1;

/// Maximum supported number of entities per forward pass.
pub const MAX_SET_ENTITIES: usize = 64;

/// Maximum supported layer depth for `SetTransformer`.
pub const MAX_SET_LAYERS: usize = 4;

const WST1_HEADER_BYTES: usize = 32;
const RMS_NORM_EPS: f32 = 1e-6;

/// One pre-norm Transformer block (`RMSNorm + MHA + RMSNorm + SwiGLU FFN`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SetTransformerLayer {
    /// Pre-attention RMSNorm gain `[d_model]`.
    pub norm1_w: Vec<f32>,
    /// Query projection `[d_model, d_model]` row-major.
    pub w_q: Vec<f32>,
    /// Key projection `[d_model, d_model]` row-major.
    pub w_k: Vec<f32>,
    /// Value projection `[d_model, d_model]` row-major.
    pub w_v: Vec<f32>,
    /// Output projection `[d_model, d_model]` row-major.
    pub w_o: Vec<f32>,
    /// Pre-FFN RMSNorm gain `[d_model]`.
    pub norm2_w: Vec<f32>,
    /// SwiGLU gate projection `[d_ff, d_model]` row-major.
    pub w_gate: Vec<f32>,
    /// SwiGLU up projection `[d_ff, d_model]` row-major.
    pub w_up: Vec<f32>,
    /// SwiGLU down projection `[d_model, d_ff]` row-major.
    pub w_down: Vec<f32>,
}

/// Pre-allocated scratch buffers for [`SetTransformer::forward_into`] and
/// [`SetTransformer::forward_looped_into`] (`0` heap allocations on hot path).
#[derive(Debug, Clone)]
pub struct SetTransformerScratch {
    max_entities: usize,
    d_model: usize,
    d_ff: usize,
    /// Current entity representations `[max_entities * d_model]`.
    h: Vec<f32>,
    /// Normalized entity representations `[max_entities * d_model]`.
    norm_buf: Vec<f32>,
    /// Projected queries `[max_entities * d_model]`.
    q: Vec<f32>,
    /// Projected keys `[max_entities * d_model]`.
    k: Vec<f32>,
    /// Projected values `[max_entities * d_model]`.
    v: Vec<f32>,
    /// Single-row attention weights `[max_entities]`.
    attn_probs: Vec<f32>,
    /// Attention output before `w_o` `[max_entities * d_model]`.
    attn_out: Vec<f32>,
    /// SwiGLU gate buffer `[max_entities * d_ff]`.
    ff_gate: Vec<f32>,
    /// SwiGLU up buffer `[max_entities * d_ff]`.
    ff_up: Vec<f32>,
}

impl SetTransformerScratch {
    /// Pre-allocate scratch for up to `max_entities` (clamped to `1..=MAX_SET_ENTITIES`).
    #[must_use]
    pub fn for_model(model: &SetTransformer, max_entities: usize) -> Self {
        let k = max_entities.clamp(1, MAX_SET_ENTITIES);
        let d = model.d_model;
        let f = model.d_ff;
        Self {
            max_entities: k,
            d_model: d,
            d_ff: f,
            h: vec![0.0; k * d],
            norm_buf: vec![0.0; k * d],
            q: vec![0.0; k * d],
            k: vec![0.0; k * d],
            v: vec![0.0; k * d],
            attn_probs: vec![0.0; k],
            attn_out: vec![0.0; k * d],
            ff_gate: vec![0.0; k * f],
            ff_up: vec![0.0; k * f],
        }
    }

    #[inline]
    #[must_use]
    pub const fn max_entities(&self) -> usize {
        self.max_entities
    }
}

/// Pure-Rust zero-alloc Set / Cross-Entity Transformer (`WST1`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SetTransformer {
    pub in_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub out_dim: usize,
    /// Input projection `[d_model, in_dim]` row-major.
    pub in_proj_w: Vec<f32>,
    /// Input bias `[d_model]`.
    pub in_proj_b: Vec<f32>,
    /// `1..=4` transformer layers.
    pub layers: Vec<SetTransformerLayer>,
    /// Final RMSNorm gain `[d_model]`.
    pub final_norm_w: Vec<f32>,
    /// Per-entity output head `[out_dim, d_model]` row-major.
    pub head_w: Vec<f32>,
    /// Per-entity output bias `[out_dim]`.
    pub head_b: Vec<f32>,
}

impl SetTransformer {
    /// Validate and construct a [`SetTransformer`] from explicit weight tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        in_dim: usize,
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        out_dim: usize,
        in_proj_w: Vec<f32>,
        in_proj_b: Vec<f32>,
        layers: Vec<SetTransformerLayer>,
        final_norm_w: Vec<f32>,
        head_w: Vec<f32>,
        head_b: Vec<f32>,
    ) -> Result<Self, PolicyError> {
        if in_dim == 0 || d_model == 0 || n_heads == 0 || d_ff == 0 || out_dim == 0 {
            return Err(PolicyError::InvalidShape(
                "SetTransformer dimensions must all be > 0".into(),
            ));
        }
        if !d_model.is_multiple_of(n_heads) {
            return Err(PolicyError::InvalidShape(format!(
                "SetTransformer d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )));
        }
        if layers.is_empty() || layers.len() > MAX_SET_LAYERS {
            return Err(PolicyError::InvalidShape(format!(
                "SetTransformer layer count {} must be in 1..={MAX_SET_LAYERS}",
                layers.len()
            )));
        }
        if in_proj_w.len() != d_model * in_dim || in_proj_b.len() != d_model {
            return Err(PolicyError::InvalidShape(
                "SetTransformer in_proj shape mismatch".into(),
            ));
        }
        for (idx, l) in layers.iter().enumerate() {
            let dd = d_model * d_model;
            let fd = d_ff * d_model;
            if l.norm1_w.len() != d_model
                || l.w_q.len() != dd
                || l.w_k.len() != dd
                || l.w_v.len() != dd
                || l.w_o.len() != dd
                || l.norm2_w.len() != d_model
                || l.w_gate.len() != fd
                || l.w_up.len() != fd
                || l.w_down.len() != fd
            {
                return Err(PolicyError::InvalidShape(format!(
                    "SetTransformer layer[{idx}] weight shape mismatch"
                )));
            }
        }
        if final_norm_w.len() != d_model
            || head_w.len() != out_dim * d_model
            || head_b.len() != out_dim
        {
            return Err(PolicyError::InvalidShape(
                "SetTransformer final_norm/head shape mismatch".into(),
            ));
        }
        Ok(Self {
            in_dim,
            d_model,
            n_heads,
            d_ff,
            out_dim,
            in_proj_w,
            in_proj_b,
            layers,
            final_norm_w,
            head_w,
            head_b,
        })
    }

    /// Deterministically initialize a `SetTransformer` from `seed` (useful for tests, benchmarks,
    /// and cold-start initialization).
    pub fn new_deterministic(
        in_dim: usize,
        d_model: usize,
        n_heads: usize,
        d_ff: usize,
        n_layers: usize,
        out_dim: usize,
        seed: u64,
    ) -> Result<Self, PolicyError> {
        let mut rng = Rng::from_seed(seed);
        let mut gen_mat = |rows: usize, cols: usize| -> Vec<f32> {
            let scale = (1.0 / (cols as f32).sqrt()).min(0.25);
            (0..rows * cols)
                .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
                .collect()
        };
        let in_proj_w = gen_mat(d_model, in_dim);
        let in_proj_b = vec![0.0; d_model];
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(SetTransformerLayer {
                norm1_w: vec![1.0; d_model],
                w_q: gen_mat(d_model, d_model),
                w_k: gen_mat(d_model, d_model),
                w_v: gen_mat(d_model, d_model),
                w_o: gen_mat(d_model, d_model),
                norm2_w: vec![1.0; d_model],
                w_gate: gen_mat(d_ff, d_model),
                w_up: gen_mat(d_ff, d_model),
                w_down: gen_mat(d_model, d_ff),
            });
        }
        let final_norm_w = vec![1.0; d_model];
        let head_w = gen_mat(out_dim, d_model);
        let head_b = vec![0.0; out_dim];
        Self::from_parts(
            in_dim,
            d_model,
            n_heads,
            d_ff,
            out_dim,
            in_proj_w,
            in_proj_b,
            layers,
            final_norm_w,
            head_w,
            head_b,
        )
    }

    /// Allocate a reusable [`SetTransformerScratch`] sized for up to `max_entities`.
    #[must_use]
    pub fn new_scratch(&self, max_entities: usize) -> SetTransformerScratch {
        SetTransformerScratch::for_model(self, max_entities)
    }

    /// Run a single pass (`loops = 1`) over `n_entities` row-major `[n_entities, in_dim]` entity
    /// vectors, writing `[n_entities * out_dim]` scores into `scores_out` with **`0` heap allocs**.
    #[inline]
    pub fn forward_into(
        &self,
        entities: &[f32],
        n_entities: usize,
        scratch: &mut SetTransformerScratch,
        scores_out: &mut [f32],
    ) -> Result<(), PolicyError> {
        self.forward_looped_into(entities, n_entities, 1, scratch, scores_out)
    }

    /// Looped Universal Transformer forward pass (`loops` clamped to `1..=4`, **`0` heap allocs**).
    ///
    /// Projects `entities` once into `d_model`, then applies the layer stack `loops` times for
    /// multi-step relational reasoning at zero extra parameter cost, followed by `final_norm` and
    /// the per-entity output head.
    pub fn forward_looped_into(
        &self,
        entities: &[f32],
        n_entities: usize,
        loops: u8,
        scratch: &mut SetTransformerScratch,
        scores_out: &mut [f32],
    ) -> Result<(), PolicyError> {
        if n_entities == 0 || n_entities > MAX_SET_ENTITIES {
            return Err(PolicyError::InvalidShape(format!(
                "SetTransformer n_entities ({n_entities}) must be in 1..={MAX_SET_ENTITIES}"
            )));
        }
        if scratch.max_entities < n_entities
            || scratch.d_model != self.d_model
            || scratch.d_ff != self.d_ff
        {
            return Err(PolicyError::InvalidShape(
                "SetTransformerScratch dims smaller than or mismatched with model".into(),
            ));
        }
        if entities.len() < n_entities * self.in_dim {
            return Err(PolicyError::InvalidShape(format!(
                "SetTransformer entities len {} < n_entities*in_dim ({})",
                entities.len(),
                n_entities * self.in_dim
            )));
        }
        if scores_out.len() < n_entities * self.out_dim {
            return Err(PolicyError::InvalidShape(format!(
                "SetTransformer scores_out len {} < n_entities*out_dim ({})",
                scores_out.len(),
                n_entities * self.out_dim
            )));
        }

        let d = self.d_model;
        let head_dim = d / self.n_heads;
        let inv_sqrt_dk = 1.0 / (head_dim as f32).sqrt();
        let n_loops = loops.clamp(1, 4);

        // 1. Input projection: h[i] = entities[i] @ in_proj_w^T + in_proj_b
        for i in 0..n_entities {
            let x = &entities[i * self.in_dim..(i + 1) * self.in_dim];
            let h_row = &mut scratch.h[i * d..(i + 1) * d];
            matvec_add_bias(&self.in_proj_w, &self.in_proj_b, x, h_row);
        }

        // 2. Looped Universal Transformer blocks (1..=4 iterations over the shared layer stack)
        let f = self.d_ff;
        for _ in 0..n_loops {
            for layer in &self.layers {
                // 2a. Pre-attention RMSNorm + batched Q, K, V projections (each weight matrix read ONCE)
                for i in 0..n_entities {
                    let h_row = &scratch.h[i * d..(i + 1) * d];
                    let n_row = &mut scratch.norm_buf[i * d..(i + 1) * d];
                    rms_norm(h_row, &layer.norm1_w, n_row);
                }
                gemm_nt(&layer.w_q, &scratch.norm_buf, n_entities, d, d, &mut scratch.q);
                gemm_nt(&layer.w_k, &scratch.norm_buf, n_entities, d, d, &mut scratch.k);
                gemm_nt(&layer.w_v, &scratch.norm_buf, n_entities, d, d, &mut scratch.v);

                // 2b. Multi-head self-attention across all `n_entities`
                let attn_probs = &mut scratch.attn_probs[..n_entities];
                for i in 0..n_entities {
                    let out_i = &mut scratch.attn_out[i * d..(i + 1) * d];
                    out_i.fill(0.0);
                    for head in 0..self.n_heads {
                        let h_off = head * head_dim;
                        let q_ih = &scratch.q[i * d + h_off..i * d + h_off + head_dim];

                        let mut max_s = f32::NEG_INFINITY;
                        for (j, slot) in attn_probs.iter_mut().enumerate() {
                            let k_jh = &scratch.k[j * d + h_off..j * d + h_off + head_dim];
                            let s = dot_f32_fma8(q_ih, k_jh) * inv_sqrt_dk;
                            *slot = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }

                        let mut sum_e = 0.0f32;
                        for slot in attn_probs.iter_mut() {
                            let e = fast_exp_neg_accurate((max_s - *slot).max(0.0));
                            *slot = e;
                            sum_e += e;
                        }
                        let inv_sum = if sum_e > 0.0 && sum_e.is_finite() {
                            1.0 / sum_e
                        } else {
                            1.0 / n_entities as f32
                        };

                        let out_ih = &mut out_i[h_off..h_off + head_dim];
                        for (j, &e) in attn_probs.iter().enumerate() {
                            let w = e * inv_sum;
                            let v_jh = &scratch.v[j * d + h_off..j * d + h_off + head_dim];
                            for (o, &vv) in out_ih.iter_mut().zip(v_jh.iter()) {
                                *o = w.mul_add(vv, *o);
                            }
                        }
                    }
                }

                // 2c. Batched output projection + residual: h += attn_out @ w_o^T
                gemm_nt_add(&layer.w_o, &scratch.attn_out, n_entities, d, d, &mut scratch.h);

                // 2d. Pre-FFN RMSNorm + batched SwiGLU FFN + residual:
                //     h += (silu(n @ w_gate^T) * (n @ w_up^T)) @ w_down^T
                for i in 0..n_entities {
                    let h_row = &scratch.h[i * d..(i + 1) * d];
                    let n_row = &mut scratch.norm_buf[i * d..(i + 1) * d];
                    rms_norm(h_row, &layer.norm2_w, n_row);
                }
                gemm_nt(&layer.w_gate, &scratch.norm_buf, n_entities, f, d, &mut scratch.ff_gate);
                gemm_nt(&layer.w_up, &scratch.norm_buf, n_entities, f, d, &mut scratch.ff_up);
                let n_ff = n_entities * f;
                for (g, &u) in scratch.ff_gate[..n_ff]
                    .iter_mut()
                    .zip(scratch.ff_up[..n_ff].iter())
                {
                    let silu = *g * sigmoid(*g);
                    *g = silu * u;
                }
                gemm_nt_add(&layer.w_down, &scratch.ff_gate, n_entities, d, f, &mut scratch.h);
            }
        }

        // 3. Final RMSNorm + per-entity linear head -> scores_out
        for i in 0..n_entities {
            let h_row = &scratch.h[i * d..(i + 1) * d];
            let n_row = &mut scratch.norm_buf[i * d..(i + 1) * d];
            rms_norm(h_row, &self.final_norm_w, n_row);
            let out_row = &mut scores_out[i * self.out_dim..(i + 1) * self.out_dim];
            matvec_add_bias(&self.head_w, &self.head_b, n_row, out_row);
        }

        Ok(())
    }

    /// Serialize to compact little-endian `WST1` binary format.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let layer_floats = self.d_model
            + 4 * self.d_model * self.d_model
            + self.d_model
            + 3 * self.d_ff * self.d_model;
        let total_floats = self.d_model * self.in_dim
            + self.d_model
            + self.layers.len() * layer_floats
            + self.d_model
            + self.out_dim * self.d_model
            + self.out_dim;
        let mut out = Vec::with_capacity(WST1_HEADER_BYTES + total_floats * 4);
        out.extend_from_slice(&SET_TRANSFORMER_MAGIC);
        out.extend_from_slice(&SET_TRANSFORMER_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.in_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.d_model as u32).to_le_bytes());
        out.extend_from_slice(&(self.n_heads as u32).to_le_bytes());
        out.extend_from_slice(&(self.d_ff as u32).to_le_bytes());
        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.out_dim as u32).to_le_bytes());

        push_f32s(&mut out, &self.in_proj_w);
        push_f32s(&mut out, &self.in_proj_b);
        for l in &self.layers {
            push_f32s(&mut out, &l.norm1_w);
            push_f32s(&mut out, &l.w_q);
            push_f32s(&mut out, &l.w_k);
            push_f32s(&mut out, &l.w_v);
            push_f32s(&mut out, &l.w_o);
            push_f32s(&mut out, &l.norm2_w);
            push_f32s(&mut out, &l.w_gate);
            push_f32s(&mut out, &l.w_up);
            push_f32s(&mut out, &l.w_down);
        }
        push_f32s(&mut out, &self.final_norm_w);
        push_f32s(&mut out, &self.head_w);
        push_f32s(&mut out, &self.head_b);
        out
    }

    /// Parse a `WST1` checkpoint (automatically stripping an optional trailing `WMD1` footer).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let payload = PolicyMetadata::strip_from(bytes).map_or(bytes, |(p, _)| p);
        Self::from_raw_wst1(payload)
    }

    /// Strictly verify and load a `WST1` checkpoint carrying a `WMD1` footer.
    ///
    /// Refuses to load if the `WMD1` footer is missing or if `expected_schema_hash == 0` or
    /// `meta.schema_hash != expected_schema_hash`.
    pub fn from_bytes_verified(
        bytes: &[u8],
        expected_schema_hash: u64,
    ) -> Result<(Self, PolicyMetadata), PolicyError> {
        let (payload, meta) = PolicyMetadata::strip_from(bytes).ok_or_else(|| {
            PolicyError::InvalidShape(
                "SetTransformer refuses checkpoint without WMD1 metadata footer".into(),
            )
        })?;
        if expected_schema_hash == 0 || meta.schema_hash != expected_schema_hash {
            return Err(PolicyError::InvalidShape(format!(
                "SetTransformer schema_hash mismatch: checkpoint=0x{:016x}, expected=0x{:016x}",
                meta.schema_hash, expected_schema_hash
            )));
        }
        let model = Self::from_raw_wst1(payload)?;
        Ok((model, meta))
    }

    fn from_raw_wst1(bytes: &[u8]) -> Result<Self, PolicyError> {
        if bytes.len() < WST1_HEADER_BYTES {
            return Err(PolicyError::Parse("WST1 buffer shorter than 32-byte header".into()));
        }
        if bytes[0..4] != SET_TRANSFORMER_MAGIC {
            return Err(PolicyError::Parse("invalid WST1 magic header".into()));
        }
        let version = read_u32_le(bytes, 4);
        if version != SET_TRANSFORMER_VERSION {
            return Err(PolicyError::UnsupportedVersion(version));
        }
        let in_dim = read_u32_le(bytes, 8) as usize;
        let d_model = read_u32_le(bytes, 12) as usize;
        let n_heads = read_u32_le(bytes, 16) as usize;
        let d_ff = read_u32_le(bytes, 20) as usize;
        let n_layers = read_u32_le(bytes, 24) as usize;
        let out_dim = read_u32_le(bytes, 28) as usize;

        if n_layers == 0 || n_layers > MAX_SET_LAYERS {
            return Err(PolicyError::InvalidShape(format!(
                "WST1 n_layers ({n_layers}) must be in 1..={MAX_SET_LAYERS}"
            )));
        }

        let mut off = WST1_HEADER_BYTES;
        let in_proj_w = read_f32s(bytes, &mut off, d_model * in_dim)?;
        let in_proj_b = read_f32s(bytes, &mut off, d_model)?;
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(SetTransformerLayer {
                norm1_w: read_f32s(bytes, &mut off, d_model)?,
                w_q: read_f32s(bytes, &mut off, d_model * d_model)?,
                w_k: read_f32s(bytes, &mut off, d_model * d_model)?,
                w_v: read_f32s(bytes, &mut off, d_model * d_model)?,
                w_o: read_f32s(bytes, &mut off, d_model * d_model)?,
                norm2_w: read_f32s(bytes, &mut off, d_model)?,
                w_gate: read_f32s(bytes, &mut off, d_ff * d_model)?,
                w_up: read_f32s(bytes, &mut off, d_ff * d_model)?,
                w_down: read_f32s(bytes, &mut off, d_model * d_ff)?,
            });
        }
        let final_norm_w = read_f32s(bytes, &mut off, d_model)?;
        let head_w = read_f32s(bytes, &mut off, out_dim * d_model)?;
        let head_b = read_f32s(bytes, &mut off, out_dim)?;
        if off != bytes.len() {
            return Err(PolicyError::Parse(format!(
                "WST1 trailing bytes: consumed {off}, total {}",
                bytes.len()
            )));
        }
        Self::from_parts(
            in_dim,
            d_model,
            n_heads,
            d_ff,
            out_dim,
            in_proj_w,
            in_proj_b,
            layers,
            final_norm_w,
            head_w,
            head_b,
        )
    }
}

#[inline(always)]
fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32]) {
    let d = x.len();
    let ss = dot_f32_fma8(x, x);
    let inv = 1.0 / (ss / d as f32 + RMS_NORM_EPS).sqrt();
    for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
        *o = xv * inv * wv;
    }
}

/// 4-entity × 4-row FMA micro-kernel: computes 16 dot products `(x[0..4] · w[0..4])`
/// with 4x data reuse in both `x` and `w` (fits in 24/32 AArch64 NEON registers, 0 spills).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dot4x4_f32_fma4(
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
) -> [[f32; 4]; 4] {
    let n = x0.len();
    let (cw0, rw0) = w0[..n].as_chunks::<4>();
    let (cw1, rw1) = w1[..n].as_chunks::<4>();
    let (cw2, rw2) = w2[..n].as_chunks::<4>();
    let (cw3, rw3) = w3[..n].as_chunks::<4>();
    let (cx0, rx0) = x0[..n].as_chunks::<4>();
    let (cx1, rx1) = x1[..n].as_chunks::<4>();
    let (cx2, rx2) = x2[..n].as_chunks::<4>();
    let (cx3, rx3) = x3[..n].as_chunks::<4>();

    let mut a0 = [[0.0f32; 4]; 4];
    let mut a1 = [[0.0f32; 4]; 4];
    let mut a2 = [[0.0f32; 4]; 4];
    let mut a3 = [[0.0f32; 4]; 4];

    for idx in 0..cw0.len() {
        let vw0 = cw0[idx];
        let vw1 = cw1[idx];
        let vw2 = cw2[idx];
        let vw3 = cw3[idx];
        let vx0 = cx0[idx];
        let vx1 = cx1[idx];
        let vx2 = cx2[idx];
        let vx3 = cx3[idx];
        for k in 0..4 {
            let x0k = vx0[k];
            let x1k = vx1[k];
            let x2k = vx2[k];
            let x3k = vx3[k];
            let w0k = vw0[k];
            let w1k = vw1[k];
            let w2k = vw2[k];
            let w3k = vw3[k];
            a0[0][k] = w0k.mul_add(x0k, a0[0][k]);
            a0[1][k] = w1k.mul_add(x0k, a0[1][k]);
            a0[2][k] = w2k.mul_add(x0k, a0[2][k]);
            a0[3][k] = w3k.mul_add(x0k, a0[3][k]);
            a1[0][k] = w0k.mul_add(x1k, a1[0][k]);
            a1[1][k] = w1k.mul_add(x1k, a1[1][k]);
            a1[2][k] = w2k.mul_add(x1k, a1[2][k]);
            a1[3][k] = w3k.mul_add(x1k, a1[3][k]);
            a2[0][k] = w0k.mul_add(x2k, a2[0][k]);
            a2[1][k] = w1k.mul_add(x2k, a2[1][k]);
            a2[2][k] = w2k.mul_add(x2k, a2[2][k]);
            a2[3][k] = w3k.mul_add(x2k, a2[3][k]);
            a3[0][k] = w0k.mul_add(x3k, a3[0][k]);
            a3[1][k] = w1k.mul_add(x3k, a3[1][k]);
            a3[2][k] = w2k.mul_add(x3k, a3[2][k]);
            a3[3][k] = w3k.mul_add(x3k, a3[3][k]);
        }
    }

    let reduce = |v: [f32; 4]| (v[0] + v[1]) + (v[2] + v[3]);
    let mut out = [
        [reduce(a0[0]), reduce(a0[1]), reduce(a0[2]), reduce(a0[3])],
        [reduce(a1[0]), reduce(a1[1]), reduce(a1[2]), reduce(a1[3])],
        [reduce(a2[0]), reduce(a2[1]), reduce(a2[2]), reduce(a2[3])],
        [reduce(a3[0]), reduce(a3[1]), reduce(a3[2]), reduce(a3[3])],
    ];
    for k in 0..rw0.len() {
        let ws = [rw0[k], rw1[k], rw2[k], rw3[k]];
        let xs = [rx0[k], rx1[k], rx2[k], rx3[k]];
        for i in 0..4 {
            for r in 0..4 {
                out[i][r] = ws[r].mul_add(xs[i], out[i][r]);
            }
        }
    }
    out
}

/// 4×4 register-tiled GEMM `out[i, r] = dot(w[r], x[i])` (`0` allocs).
#[inline(always)]
fn gemm_nt(w: &[f32], x: &[f32], n_entities: usize, rows: usize, cols: usize, out: &mut [f32]) {
    let mut i = 0usize;
    while i + 4 <= n_entities {
        let x0 = &x[i * cols..(i + 1) * cols];
        let x1 = &x[(i + 1) * cols..(i + 2) * cols];
        let x2 = &x[(i + 2) * cols..(i + 3) * cols];
        let x3 = &x[(i + 3) * cols..(i + 4) * cols];
        let mut r = 0usize;
        while r + 4 <= rows {
            let b0 = r * cols;
            let res = dot4x4_f32_fma4(
                &w[b0..b0 + cols],
                &w[b0 + cols..b0 + 2 * cols],
                &w[b0 + 2 * cols..b0 + 3 * cols],
                &w[b0 + 3 * cols..b0 + 4 * cols],
                x0,
                x1,
                x2,
                x3,
            );
            for (di, row_vals) in res.iter().enumerate() {
                let oi = (i + di) * rows + r;
                out[oi..oi + 4].copy_from_slice(row_vals);
            }
            r += 4;
        }
        while r < rows {
            let wr = &w[r * cols..(r + 1) * cols];
            out[i * rows + r] = dot_f32_fma8(wr, x0);
            out[(i + 1) * rows + r] = dot_f32_fma8(wr, x1);
            out[(i + 2) * rows + r] = dot_f32_fma8(wr, x2);
            out[(i + 3) * rows + r] = dot_f32_fma8(wr, x3);
            r += 1;
        }
        i += 4;
    }
    while i < n_entities {
        let xi = &x[i * cols..(i + 1) * cols];
        let oi = &mut out[i * rows..(i + 1) * rows];
        let mut r = 0usize;
        while r + 4 <= rows {
            let b0 = r * cols;
            let (d0, d1, d2, d3) = dot4_f32_fma8(
                &w[b0..b0 + cols],
                &w[b0 + cols..b0 + 2 * cols],
                &w[b0 + 2 * cols..b0 + 3 * cols],
                &w[b0 + 3 * cols..b0 + 4 * cols],
                xi,
            );
            oi[r] = d0;
            oi[r + 1] = d1;
            oi[r + 2] = d2;
            oi[r + 3] = d3;
            r += 4;
        }
        while r < rows {
            oi[r] = dot_f32_fma8(&w[r * cols..(r + 1) * cols], xi);
            r += 1;
        }
        i += 1;
    }
}

/// 4×4 register-tiled GEMM accumulate `out[i, r] += dot(w[r], x[i])` (`0` allocs).
#[inline(always)]
fn gemm_nt_add(w: &[f32], x: &[f32], n_entities: usize, rows: usize, cols: usize, out: &mut [f32]) {
    let mut i = 0usize;
    while i + 4 <= n_entities {
        let x0 = &x[i * cols..(i + 1) * cols];
        let x1 = &x[(i + 1) * cols..(i + 2) * cols];
        let x2 = &x[(i + 2) * cols..(i + 3) * cols];
        let x3 = &x[(i + 3) * cols..(i + 4) * cols];
        let mut r = 0usize;
        while r + 4 <= rows {
            let b0 = r * cols;
            let res = dot4x4_f32_fma4(
                &w[b0..b0 + cols],
                &w[b0 + cols..b0 + 2 * cols],
                &w[b0 + 2 * cols..b0 + 3 * cols],
                &w[b0 + 3 * cols..b0 + 4 * cols],
                x0,
                x1,
                x2,
                x3,
            );
            for (di, row_vals) in res.iter().enumerate() {
                let oi = (i + di) * rows + r;
                for (dst, &v) in out[oi..oi + 4].iter_mut().zip(row_vals.iter()) {
                    *dst += v;
                }
            }
            r += 4;
        }
        while r < rows {
            let wr = &w[r * cols..(r + 1) * cols];
            out[i * rows + r] += dot_f32_fma8(wr, x0);
            out[(i + 1) * rows + r] += dot_f32_fma8(wr, x1);
            out[(i + 2) * rows + r] += dot_f32_fma8(wr, x2);
            out[(i + 3) * rows + r] += dot_f32_fma8(wr, x3);
            r += 1;
        }
        i += 4;
    }
    while i < n_entities {
        let xi = &x[i * cols..(i + 1) * cols];
        let oi = &mut out[i * rows..(i + 1) * rows];
        let mut r = 0usize;
        while r + 4 <= rows {
            let b0 = r * cols;
            let (d0, d1, d2, d3) = dot4_f32_fma8(
                &w[b0..b0 + cols],
                &w[b0 + cols..b0 + 2 * cols],
                &w[b0 + 2 * cols..b0 + 3 * cols],
                &w[b0 + 3 * cols..b0 + 4 * cols],
                xi,
            );
            oi[r] += d0;
            oi[r + 1] += d1;
            oi[r + 2] += d2;
            oi[r + 3] += d3;
            r += 4;
        }
        while r < rows {
            oi[r] += dot_f32_fma8(&w[r * cols..(r + 1) * cols], xi);
            r += 1;
        }
        i += 1;
    }
}

#[inline(always)]
fn matvec_add_bias(w: &[f32], b: &[f32], x: &[f32], out: &mut [f32]) {
    let cols = x.len();
    let rows = out.len();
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
fn push_f32s(out: &mut Vec<u8>, slice: &[f32]) {
    for &v in slice {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_f32s(bytes: &[u8], off: &mut usize, count: usize) -> Result<Vec<f32>, PolicyError> {
    let need = count
        .checked_mul(4)
        .ok_or_else(|| PolicyError::Parse("WST1 tensor size overflow".into()))?;
    if bytes.len().saturating_sub(*off) < need {
        return Err(PolicyError::Parse(format!(
            "WST1 truncated tensor at offset {}: need {need} bytes, have {}",
            *off,
            bytes.len().saturating_sub(*off)
        )));
    }
    let mut out = Vec::with_capacity(count);
    for chunk in bytes[*off..*off + need].as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    *off += need;
    Ok(out)
}
