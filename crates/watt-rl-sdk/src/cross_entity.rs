//! Zero-allocation permutation-equivariant Cross-Entity / Slate Attention layer
//! (`#![forbid(unsafe_code)]`) for simultaneous multi-entity decision slates.

use crate::deltanet::{
    parse_meta_opt, parse_meta_usize, read_f32_tensor, split_safetensors, ParsedHeader,
};
use crate::policy::PolicyError;

pub const CROSS_ENTITY_DEFAULT_EPS: f32 = 1e-6;

#[inline]
fn scale_safe_inv_rms(x: &[f32], eps: f32) -> f32 {
    let n = x.len() as f32;
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs > 1.0 { max_abs } else { 1.0 };
    let inv_s = 1.0 / scale;
    let mut sum_sq = 0.0f32;
    for &v in x {
        let vs = v * inv_s;
        sum_sq = vs.mul_add(vs, sum_sq);
    }
    inv_s / (sum_sq / n + eps * inv_s * inv_s).sqrt()
}

/// Reusable zero-allocation scratch for [`CrossEntityLayer::forward_slate_inplace`].
#[derive(Debug, Clone, Default)]
pub struct CrossEntitySlateScratch {
    pub max_entities: usize,
    pub d_model: usize,
    x_norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    scores: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
}

impl CrossEntitySlateScratch {
    #[must_use]
    pub fn new(max_entities: usize, d_model: usize) -> Self {
        Self {
            max_entities,
            d_model,
            x_norm: vec![0.0; max_entities * d_model],
            q: vec![0.0; max_entities * d_model],
            k: vec![0.0; max_entities * d_model],
            v: vec![0.0; max_entities * d_model],
            scores: vec![0.0; max_entities],
            attn_out: vec![0.0; max_entities * d_model],
            proj: vec![0.0; max_entities * d_model],
        }
    }
}

/// Permutation-equivariant multi-head self-attention across `M` simultaneous entities with
/// Pre-RMSNorm, per-head QK-Norm, and zero-initialized residual gate `gamma`.
#[derive(Debug, Clone)]
pub struct CrossEntityLayer {
    pub d_model: usize,
    pub num_heads: usize,
    pub eps: f32,
    pub norm_w: Vec<f32>,
    pub w_qkv: Vec<f32>,
    pub b_qkv: Vec<f32>,
    pub q_norm_w: Vec<f32>,
    pub k_norm_w: Vec<f32>,
    pub w_out: Vec<f32>,
    pub b_out: Vec<f32>,
    pub gamma: Vec<f32>,
}

impl CrossEntityLayer {
    #[inline]
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.d_model / self.num_heads
    }

    /// Load an optional `cross_entity.*` block embedded inside any `watt-train` checkpoint.
    ///
    /// # Errors
    /// Returns an error if `cross_entity` tensors are present but malformed.
    pub fn from_safetensors_bytes(bytes: &[u8]) -> Result<Option<Self>, PolicyError> {
        let (parsed, blob) = split_safetensors(bytes)?;
        Self::from_parsed_optional(&parsed, blob)
    }

    pub(crate) fn from_parsed_optional(
        parsed: &ParsedHeader,
        blob: &[u8],
    ) -> Result<Option<Self>, PolicyError> {
        if !parsed.tensors.contains_key("cross_entity.norm_w") {
            return Ok(None);
        }
        let d_model = parse_meta_usize(&parsed.meta, "cross_entity_d_model")
            .or_else(|_| parse_meta_usize(&parsed.meta, "hidden"))?;
        let num_heads = parse_meta_opt(&parsed.meta, "cross_entity_heads", 4).max(1);
        if !d_model.is_multiple_of(num_heads) {
            return Err(PolicyError::InvalidShape(format!(
                "cross_entity d_model ({d_model}) not divisible by num_heads ({num_heads})"
            )));
        }
        let hd = d_model / num_heads;
        let eps = parsed
            .meta
            .get("cross_entity_eps")
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(CROSS_ENTITY_DEFAULT_EPS);
        let t = &parsed.tensors;
        Ok(Some(Self {
            d_model,
            num_heads,
            eps,
            norm_w: read_f32_tensor(t, blob, "cross_entity.norm_w", &[d_model])?,
            w_qkv: read_f32_tensor(t, blob, "cross_entity.w_qkv", &[3 * d_model, d_model])?,
            b_qkv: read_f32_tensor(t, blob, "cross_entity.b_qkv", &[3 * d_model])?,
            q_norm_w: read_f32_tensor(t, blob, "cross_entity.q_norm_w", &[hd])?,
            k_norm_w: read_f32_tensor(t, blob, "cross_entity.k_norm_w", &[hd])?,
            w_out: read_f32_tensor(t, blob, "cross_entity.w_out", &[d_model, d_model])?,
            b_out: read_f32_tensor(t, blob, "cross_entity.b_out", &[d_model])?,
            gamma: read_f32_tensor(t, blob, "cross_entity.gamma", &[d_model])?,
        }))
    }

    /// Zero-allocation in-place cross-entity slate attention over `m` entities (`h: [m, d_model]`).
    ///
    /// # Errors
    /// Returns an error if `m > scratch.max_entities` or slice lengths do not match.
    pub fn forward_slate_inplace(
        &self,
        h: &mut [f32],
        m: usize,
        valid_mask: Option<&[u32]>,
        scratch: &mut CrossEntitySlateScratch,
    ) -> Result<(), PolicyError> {
        let d = self.d_model;
        let nh = self.num_heads;
        let hd = self.head_dim();
        if m > scratch.max_entities || scratch.d_model != d || h.len() < m * d {
            return Err(PolicyError::InvalidShape(format!(
                "cross_entity slate shape mismatch: m={m} max={} d={d}",
                scratch.max_entities
            )));
        }
        if m == 0 {
            return Ok(());
        }
        let is_valid = |r: usize| valid_mask.is_none_or(|vm| vm[r] != 0);

        for r in 0..m {
            let src = &h[r * d..(r + 1) * d];
            let eff = scale_safe_inv_rms(src, self.eps);
            let dst = &mut scratch.x_norm[r * d..(r + 1) * d];
            for c in 0..d {
                dst[c] = (src[c] * eff) * self.norm_w[c];
            }
        }

        for r in 0..m {
            let xn = &scratch.x_norm[r * d..(r + 1) * d];
            let q_row = &mut scratch.q[r * d..(r + 1) * d];
            let k_row = &mut scratch.k[r * d..(r + 1) * d];
            let v_row = &mut scratch.v[r * d..(r + 1) * d];
            for out_c in 0..d {
                let wq = &self.w_qkv[out_c * d..(out_c + 1) * d];
                let wk = &self.w_qkv[(d + out_c) * d..(d + out_c + 1) * d];
                let wv = &self.w_qkv[(2 * d + out_c) * d..(2 * d + out_c + 1) * d];
                let (mut aq, mut ak, mut av) = (
                    self.b_qkv[out_c],
                    self.b_qkv[d + out_c],
                    self.b_qkv[2 * d + out_c],
                );
                for c in 0..d {
                    let x = xn[c];
                    aq = wq[c].mul_add(x, aq);
                    ak = wk[c].mul_add(x, ak);
                    av = wv[c].mul_add(x, av);
                }
                q_row[out_c] = aq;
                k_row[out_c] = ak;
                v_row[out_c] = av;
            }
            for head in 0..nh {
                let qh = &mut q_row[head * hd..(head + 1) * hd];
                let eq = scale_safe_inv_rms(qh, self.eps);
                for (el, &w) in qh.iter_mut().zip(&self.q_norm_w) {
                    *el = (*el * eq) * w;
                }
                let kh = &mut k_row[head * hd..(head + 1) * hd];
                let ek = scale_safe_inv_rms(kh, self.eps);
                for (el, &w) in kh.iter_mut().zip(&self.k_norm_w) {
                    *el = (*el * ek) * w;
                }
            }
        }

        scratch.attn_out[..m * d].fill(0.0);
        let scale = 1.0 / (hd as f32).sqrt();
        for i in 0..m {
            if !is_valid(i) {
                continue;
            }
            for head in 0..nh {
                let qi = &scratch.q[i * d + head * hd..i * d + (head + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                let mut any = false;
                for j in 0..m {
                    if !is_valid(j) {
                        continue;
                    }
                    let kj = &scratch.k[j * d + head * hd..j * d + (head + 1) * hd];
                    let mut dot = 0.0f32;
                    for c in 0..hd {
                        dot = qi[c].mul_add(kj[c], dot);
                    }
                    let sc = dot * scale;
                    scratch.scores[j] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                    any = true;
                }
                if !any {
                    continue;
                }
                let mut z = 0.0f32;
                for j in 0..m {
                    if !is_valid(j) {
                        continue;
                    }
                    let w = (scratch.scores[j] - max_s).min(0.0).exp();
                    scratch.scores[j] = w;
                    z += w;
                }
                let inv_z = if z > 0.0 { 1.0 / z } else { 0.0 };
                let out_i = &mut scratch.attn_out[i * d + head * hd..i * d + (head + 1) * hd];
                for j in 0..m {
                    if !is_valid(j) {
                        continue;
                    }
                    let p_ij = scratch.scores[j] * inv_z;
                    let vj = &scratch.v[j * d + head * hd..j * d + (head + 1) * hd];
                    for c in 0..hd {
                        out_i[c] = p_ij.mul_add(vj[c], out_i[c]);
                    }
                }
            }
        }

        for r in 0..m {
            if !is_valid(r) {
                continue;
            }
            let ao = &scratch.attn_out[r * d..(r + 1) * d];
            let pr = &mut scratch.proj[r * d..(r + 1) * d];
            for (out_c, pr_el) in pr.iter_mut().enumerate().take(d) {
                let wo = &self.w_out[out_c * d..(out_c + 1) * d];
                let mut acc = self.b_out[out_c];
                for c in 0..d {
                    acc = wo[c].mul_add(ao[c], acc);
                }
                *pr_el = acc;
            }
            let hr = &mut h[r * d..(r + 1) * d];
            for c in 0..d {
                hr[c] += self.gamma[c] * pr[c];
            }
        }
        Ok(())
    }
}
