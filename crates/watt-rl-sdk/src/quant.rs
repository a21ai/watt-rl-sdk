//! Zero-Allocation Per-Row Symmetric `int8` Quantized Linear & `QuantizedSetTransformer` (`v0.8.1`).
//!
//! Pure Rust, **0 external dependencies**, `#![forbid(unsafe_code)]`, and **0 heap allocations**
//! on hot-path inference:
//! - [`Q8Matrix`]: per-row symmetric `i8` weight matrix (`4×` smaller than `f32`, keeping
//!   larger `d=128+` policies L1/L2 cache-resident).
//! - [`quantize_vec_i8`] + [`dot_i8_simd16`]: 16-wide `as_chunks::<16>()` `i8 × i8 -> i32`
//!   inner loops that LLVM auto-vectorizes to NEON `sdot`/`smlal` / AVX2 `vpmaddubsw`.
//! - [`QuantizedSetTransformer`]: drop-in `int8`-quantized [`crate::SetTransformer`] (`0` allocs
//!   with [`QuantizedSetTransformerScratch`], `~4×` smaller weights, `< 1%` relative error vs `f32`).

use crate::policy::{dot4_f32_fma8, dot_f32_fma8, fast_exp_neg_accurate, sigmoid, PolicyError};
use crate::transformer::{SetTransformer, MAX_SET_ENTITIES};

const RMS_NORM_EPS: f32 = 1e-6;

/// Per-row symmetric `int8` quantized weight matrix (`rows × cols`).
///
/// Each row `r` stores `q[c] = round(w[r, c] / scales[r]).clamp(-127, 127) as i8` where
/// `scales[r] = max_c |w[r, c]| / 127.0` (`4×` smaller than `f32`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Q8Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

impl Q8Matrix {
    /// Quantize a row-major `f32` matrix `[rows, cols]` into symmetric per-row `i8`.
    #[must_use]
    pub fn from_f32_row_major(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols, "Q8Matrix weight len mismatch");
        let mut data = vec![0i8; rows * cols];
        let mut scales = vec![0.0f32; rows];
        for r in 0..rows {
            let src = &w[r * cols..(r + 1) * cols];
            let dst = &mut data[r * cols..(r + 1) * cols];
            scales[r] = quantize_vec_i8(src, dst);
        }
        Self {
            rows,
            cols,
            data,
            scales,
        }
    }

    /// Total weight footprint in bytes (`data` + `scales`).
    #[inline]
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }

    /// Single-vector `out = dequant(W_q8 @ x_q8)` (`0` allocs).
    #[inline]
    pub fn matvec_q8(&self, x_q: &[i8], x_scale: f32, out: &mut [f32]) {
        debug_assert_eq!(x_q.len(), self.cols);
        debug_assert!(out.len() >= self.rows);
        for (r, (w_row, (&w_s, o))) in self
            .data
            .chunks_exact(self.cols)
            .zip(self.scales.iter().zip(out.iter_mut()))
            .enumerate()
        {
            let _ = r;
            let acc = dot_i8_simd16(w_row, x_q);
            *o = (acc as f32) * (w_s * x_scale);
        }
    }

    /// Batched 4-entity × 4-row `int8` GEMM `out[i, r] = dequant(W_q8[r] · X_q8[i])` (`0` allocs).
    #[inline]
    pub fn gemm_nt_q8(&self, x_q: &[i8], x_scales: &[f32], n_entities: usize, out: &mut [f32]) {
        let rows = self.rows;
        let cols = self.cols;
        let mut i = 0usize;
        while i + 4 <= n_entities {
            let x0 = &x_q[i * cols..(i + 1) * cols];
            let x1 = &x_q[(i + 1) * cols..(i + 2) * cols];
            let x2 = &x_q[(i + 2) * cols..(i + 3) * cols];
            let x3 = &x_q[(i + 3) * cols..(i + 4) * cols];
            let xs = [
                x_scales[i],
                x_scales[i + 1],
                x_scales[i + 2],
                x_scales[i + 3],
            ];
            let mut r = 0usize;
            while r + 4 <= rows {
                let b0 = r * cols;
                let res = dot4x4_i8_simd16(
                    &self.data[b0..b0 + cols],
                    &self.data[b0 + cols..b0 + 2 * cols],
                    &self.data[b0 + 2 * cols..b0 + 3 * cols],
                    &self.data[b0 + 3 * cols..b0 + 4 * cols],
                    x0,
                    x1,
                    x2,
                    x3,
                );
                let ws = [
                    self.scales[r],
                    self.scales[r + 1],
                    self.scales[r + 2],
                    self.scales[r + 3],
                ];
                for di in 0..4 {
                    let oi = (i + di) * rows + r;
                    let sx = xs[di];
                    for dr in 0..4 {
                        out[oi + dr] = (res[di][dr] as f32) * (ws[dr] * sx);
                    }
                }
                r += 4;
            }
            while r < rows {
                let wr = &self.data[r * cols..(r + 1) * cols];
                let ws = self.scales[r];
                out[i * rows + r] = (dot_i8_simd16(wr, x0) as f32) * (ws * xs[0]);
                out[(i + 1) * rows + r] = (dot_i8_simd16(wr, x1) as f32) * (ws * xs[1]);
                out[(i + 2) * rows + r] = (dot_i8_simd16(wr, x2) as f32) * (ws * xs[2]);
                out[(i + 3) * rows + r] = (dot_i8_simd16(wr, x3) as f32) * (ws * xs[3]);
                r += 1;
            }
            i += 4;
        }
        while i < n_entities {
            let xi = &x_q[i * cols..(i + 1) * cols];
            let oi = &mut out[i * rows..(i + 1) * rows];
            self.matvec_q8(xi, x_scales[i], oi);
            i += 1;
        }
    }

    /// Batched 4-entity × 4-row `int8` GEMM accumulate `out[i, r] += dequant(W_q8[r] · X_q8[i])` (`0` allocs).
    #[inline]
    pub fn gemm_nt_q8_add(&self, x_q: &[i8], x_scales: &[f32], n_entities: usize, out: &mut [f32]) {
        let rows = self.rows;
        let cols = self.cols;
        let mut i = 0usize;
        while i + 4 <= n_entities {
            let x0 = &x_q[i * cols..(i + 1) * cols];
            let x1 = &x_q[(i + 1) * cols..(i + 2) * cols];
            let x2 = &x_q[(i + 2) * cols..(i + 3) * cols];
            let x3 = &x_q[(i + 3) * cols..(i + 4) * cols];
            let xs = [
                x_scales[i],
                x_scales[i + 1],
                x_scales[i + 2],
                x_scales[i + 3],
            ];
            let mut r = 0usize;
            while r + 4 <= rows {
                let b0 = r * cols;
                let res = dot4x4_i8_simd16(
                    &self.data[b0..b0 + cols],
                    &self.data[b0 + cols..b0 + 2 * cols],
                    &self.data[b0 + 2 * cols..b0 + 3 * cols],
                    &self.data[b0 + 3 * cols..b0 + 4 * cols],
                    x0,
                    x1,
                    x2,
                    x3,
                );
                let ws = [
                    self.scales[r],
                    self.scales[r + 1],
                    self.scales[r + 2],
                    self.scales[r + 3],
                ];
                for di in 0..4 {
                    let oi = (i + di) * rows + r;
                    let sx = xs[di];
                    for dr in 0..4 {
                        out[oi + dr] += (res[di][dr] as f32) * (ws[dr] * sx);
                    }
                }
                r += 4;
            }
            while r < rows {
                let wr = &self.data[r * cols..(r + 1) * cols];
                let ws = self.scales[r];
                out[i * rows + r] += (dot_i8_simd16(wr, x0) as f32) * (ws * xs[0]);
                out[(i + 1) * rows + r] += (dot_i8_simd16(wr, x1) as f32) * (ws * xs[1]);
                out[(i + 2) * rows + r] += (dot_i8_simd16(wr, x2) as f32) * (ws * xs[2]);
                out[(i + 3) * rows + r] += (dot_i8_simd16(wr, x3) as f32) * (ws * xs[3]);
                r += 1;
            }
            i += 4;
        }
        while i < n_entities {
            let xi = &x_q[i * cols..(i + 1) * cols];
            let xs = x_scales[i];
            let oi = &mut out[i * rows..(i + 1) * rows];
            for (w_row, (&w_s, o)) in self
                .data
                .chunks_exact(cols)
                .zip(self.scales.iter().zip(oi.iter_mut()))
            {
                *o += (dot_i8_simd16(w_row, xi) as f32) * (w_s * xs);
            }
            i += 1;
        }
    }

    /// Batched `int8` GEMM writing directly into head-major `[n_heads, n_entities, head_dim]` (`0` allocs).
    #[inline]
    fn gemm_nt_q8_head_major(
        &self,
        x_q: &[i8],
        x_scales: &[f32],
        n_entities: usize,
        n_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        let cols = self.cols;
        let head_stride = n_entities * head_dim;
        let mut i = 0usize;
        while i + 4 <= n_entities {
            let x0 = &x_q[i * cols..(i + 1) * cols];
            let x1 = &x_q[(i + 1) * cols..(i + 2) * cols];
            let x2 = &x_q[(i + 2) * cols..(i + 3) * cols];
            let x3 = &x_q[(i + 3) * cols..(i + 4) * cols];
            let xs = [
                x_scales[i],
                x_scales[i + 1],
                x_scales[i + 2],
                x_scales[i + 3],
            ];
            for head in 0..n_heads {
                let r_base = head * head_dim;
                let o_head = head * head_stride;
                let mut hd = 0usize;
                while hd + 4 <= head_dim {
                    let b0 = (r_base + hd) * cols;
                    let res = dot4x4_i8_simd16(
                        &self.data[b0..b0 + cols],
                        &self.data[b0 + cols..b0 + 2 * cols],
                        &self.data[b0 + 2 * cols..b0 + 3 * cols],
                        &self.data[b0 + 3 * cols..b0 + 4 * cols],
                        x0,
                        x1,
                        x2,
                        x3,
                    );
                    let ws = [
                        self.scales[r_base + hd],
                        self.scales[r_base + hd + 1],
                        self.scales[r_base + hd + 2],
                        self.scales[r_base + hd + 3],
                    ];
                    for di in 0..4 {
                        let oi = o_head + (i + di) * head_dim + hd;
                        let sx = xs[di];
                        for dr in 0..4 {
                            out[oi + dr] = (res[di][dr] as f32) * (ws[dr] * sx);
                        }
                    }
                    hd += 4;
                }
                while hd < head_dim {
                    let r = r_base + hd;
                    let wr = &self.data[r * cols..(r + 1) * cols];
                    let ws = self.scales[r];
                    out[o_head + i * head_dim + hd] = (dot_i8_simd16(wr, x0) as f32) * (ws * xs[0]);
                    out[o_head + (i + 1) * head_dim + hd] =
                        (dot_i8_simd16(wr, x1) as f32) * (ws * xs[1]);
                    out[o_head + (i + 2) * head_dim + hd] =
                        (dot_i8_simd16(wr, x2) as f32) * (ws * xs[2]);
                    out[o_head + (i + 3) * head_dim + hd] =
                        (dot_i8_simd16(wr, x3) as f32) * (ws * xs[3]);
                    hd += 1;
                }
            }
            i += 4;
        }
        while i < n_entities {
            let xi = &x_q[i * cols..(i + 1) * cols];
            let xs = x_scales[i];
            for head in 0..n_heads {
                let r_base = head * head_dim;
                let oi = &mut out
                    [head * head_stride + i * head_dim..head * head_stride + (i + 1) * head_dim];
                for (hd, dst) in oi.iter_mut().enumerate() {
                    let r = r_base + hd;
                    let wr = &self.data[r * cols..(r + 1) * cols];
                    *dst = (dot_i8_simd16(wr, xi) as f32) * (self.scales[r] * xs);
                }
            }
            i += 1;
        }
    }
}

/// Symmetrically quantize `x` into `out` (`[-127, 127]`), returning `scale = max_abs / 127.0` (`0` allocs).
#[inline]
#[must_use]
pub fn quantize_vec_i8(x: &[f32], out: &mut [i8]) -> f32 {
    debug_assert_eq!(x.len(), out.len());
    let mut max_abs = 0.0f32;
    for &v in x {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs <= 1e-12 || !max_abs.is_finite() {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        *dst = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// 16-wide SIMD-friendly `i8 × i8 -> i32` dot product with 4-lane parallel accumulators
/// so LLVM emits NEON `sdot.4s` / `smlal` (`#![forbid(unsafe_code)]`, `0` allocs).
#[inline(always)]
#[must_use]
pub fn dot_i8_simd16(a: &[i8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    let (ca, ra) = a.as_chunks::<16>();
    let (cb, rb) = b.as_chunks::<16>();
    let mut acc = [0i32; 4];
    for (va, vb) in ca.iter().zip(cb.iter()) {
        for g in 0..4 {
            let off = g * 4;
            acc[0] += i32::from(va[off]) * i32::from(vb[off]);
            acc[1] += i32::from(va[off + 1]) * i32::from(vb[off + 1]);
            acc[2] += i32::from(va[off + 2]) * i32::from(vb[off + 2]);
            acc[3] += i32::from(va[off + 3]) * i32::from(vb[off + 3]);
        }
    }
    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        sum += i32::from(x) * i32::from(y);
    }
    sum
}

/// 4-entity × 4-row `i8 × i8 -> i32` SIMD16 micro-kernel (`0` allocs, 0 register spills).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dot4x4_i8_simd16(
    w0: &[i8],
    w1: &[i8],
    w2: &[i8],
    w3: &[i8],
    x0: &[i8],
    x1: &[i8],
    x2: &[i8],
    x3: &[i8],
) -> [[i32; 4]; 4] {
    let n = x0.len();
    let (cw0, rw0) = w0[..n].as_chunks::<16>();
    let (cw1, rw1) = w1[..n].as_chunks::<16>();
    let (cw2, rw2) = w2[..n].as_chunks::<16>();
    let (cw3, rw3) = w3[..n].as_chunks::<16>();
    let (cx0, rx0) = x0[..n].as_chunks::<16>();
    let (cx1, rx1) = x1[..n].as_chunks::<16>();
    let (cx2, rx2) = x2[..n].as_chunks::<16>();
    let (cx3, rx3) = x3[..n].as_chunks::<16>();

    let mut out = [[0i32; 4]; 4];
    for (((((((vw0, vw1), vw2), vw3), vx0), vx1), vx2), vx3) in cw0
        .iter()
        .zip(cw1.iter())
        .zip(cw2.iter())
        .zip(cw3.iter())
        .zip(cx0.iter())
        .zip(cx1.iter())
        .zip(cx2.iter())
        .zip(cx3.iter())
    {
        for k in 0..16 {
            let x0k = i32::from(vx0[k]);
            let x1k = i32::from(vx1[k]);
            let x2k = i32::from(vx2[k]);
            let x3k = i32::from(vx3[k]);
            let w0k = i32::from(vw0[k]);
            let w1k = i32::from(vw1[k]);
            let w2k = i32::from(vw2[k]);
            let w3k = i32::from(vw3[k]);
            out[0][0] += w0k * x0k;
            out[0][1] += w1k * x0k;
            out[0][2] += w2k * x0k;
            out[0][3] += w3k * x0k;
            out[1][0] += w0k * x1k;
            out[1][1] += w1k * x1k;
            out[1][2] += w2k * x1k;
            out[1][3] += w3k * x1k;
            out[2][0] += w0k * x2k;
            out[2][1] += w1k * x2k;
            out[2][2] += w2k * x2k;
            out[2][3] += w3k * x2k;
            out[3][0] += w0k * x3k;
            out[3][1] += w1k * x3k;
            out[3][2] += w2k * x3k;
            out[3][3] += w3k * x3k;
        }
    }
    for k in 0..rw0.len() {
        let ws = [
            i32::from(rw0[k]),
            i32::from(rw1[k]),
            i32::from(rw2[k]),
            i32::from(rw3[k]),
        ];
        let xs = [
            i32::from(rx0[k]),
            i32::from(rx1[k]),
            i32::from(rx2[k]),
            i32::from(rx3[k]),
        ];
        for i in 0..4 {
            for r in 0..4 {
                out[i][r] += ws[r] * xs[i];
            }
        }
    }
    out
}

/// One `int8`-quantized [`crate::SetTransformerLayer`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantizedSetLayer {
    pub norm1_w: Vec<f32>,
    pub w_q: Q8Matrix,
    pub w_k: Q8Matrix,
    pub w_v: Q8Matrix,
    pub w_o: Q8Matrix,
    pub norm2_w: Vec<f32>,
    pub w_gate: Q8Matrix,
    pub w_up: Q8Matrix,
    pub w_down: Q8Matrix,
}

/// Pre-allocated scratch buffers for [`QuantizedSetTransformer`] (`0` heap allocs).
#[derive(Debug, Clone)]
pub struct QuantizedSetTransformerScratch {
    max_entities: usize,
    d_model: usize,
    d_ff: usize,
    h: Vec<f32>,
    norm_buf: Vec<f32>,
    act_q: Vec<i8>,
    act_scales: Vec<f32>,
    q: Vec<f32>,
    k_heads: Vec<f32>,
    v_heads: Vec<f32>,
    attn_probs: Vec<f32>,
    attn_out: Vec<f32>,
    ff_gate: Vec<f32>,
    ff_up: Vec<f32>,
    ff_q: Vec<i8>,
    ff_scales: Vec<f32>,
}

impl QuantizedSetTransformerScratch {
    #[must_use]
    pub fn for_model(model: &QuantizedSetTransformer, max_entities: usize) -> Self {
        let k = max_entities.clamp(1, MAX_SET_ENTITIES);
        let d = model.d_model;
        let f = model.d_ff;
        Self {
            max_entities: k,
            d_model: d,
            d_ff: f,
            h: vec![0.0; k * d],
            norm_buf: vec![0.0; k * d],
            act_q: vec![0i8; k * d],
            act_scales: vec![0.0; k],
            q: vec![0.0; k * d],
            k_heads: vec![0.0; k * d],
            v_heads: vec![0.0; k * d],
            attn_probs: vec![0.0; k],
            attn_out: vec![0.0; k * d],
            ff_gate: vec![0.0; k * f],
            ff_up: vec![0.0; k * f],
            ff_q: vec![0i8; k * f],
            ff_scales: vec![0.0; k],
        }
    }
}

/// Per-row `int8`-quantized [`SetTransformer`] (`~4×` smaller weights, `0` heap allocs).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantizedSetTransformer {
    pub in_dim: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub out_dim: usize,
    pub in_proj_w: Vec<f32>,
    pub in_proj_b: Vec<f32>,
    pub layers: Vec<QuantizedSetLayer>,
    pub final_norm_w: Vec<f32>,
    pub head_w: Vec<f32>,
    pub head_b: Vec<f32>,
}

impl QuantizedSetTransformer {
    /// Quantize an `f32` [`SetTransformer`] into a [`QuantizedSetTransformer`].
    #[must_use]
    pub fn from_f32(model: &SetTransformer) -> Self {
        let d = model.d_model;
        let f = model.d_ff;
        let layers = model
            .layers
            .iter()
            .map(|l| QuantizedSetLayer {
                norm1_w: l.norm1_w.clone(),
                w_q: Q8Matrix::from_f32_row_major(&l.w_q, d, d),
                w_k: Q8Matrix::from_f32_row_major(&l.w_k, d, d),
                w_v: Q8Matrix::from_f32_row_major(&l.w_v, d, d),
                w_o: Q8Matrix::from_f32_row_major(&l.w_o, d, d),
                norm2_w: l.norm2_w.clone(),
                w_gate: Q8Matrix::from_f32_row_major(&l.w_gate, f, d),
                w_up: Q8Matrix::from_f32_row_major(&l.w_up, f, d),
                w_down: Q8Matrix::from_f32_row_major(&l.w_down, d, f),
            })
            .collect();
        Self {
            in_dim: model.in_dim,
            d_model: d,
            n_heads: model.n_heads,
            d_ff: f,
            out_dim: model.out_dim,
            in_proj_w: model.in_proj_w.clone(),
            in_proj_b: model.in_proj_b.clone(),
            layers,
            final_norm_w: model.final_norm_w.clone(),
            head_w: model.head_w.clone(),
            head_b: model.head_b.clone(),
        }
    }

    /// Total weight bytes of the quantized transformer layers.
    #[must_use]
    pub fn layer_weight_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.w_q.memory_bytes()
                    + l.w_k.memory_bytes()
                    + l.w_v.memory_bytes()
                    + l.w_o.memory_bytes()
                    + l.w_gate.memory_bytes()
                    + l.w_up.memory_bytes()
                    + l.w_down.memory_bytes()
            })
            .sum()
    }

    /// Number of quantized transformer layers in this model.
    #[inline]
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    #[must_use]
    pub fn new_scratch(&self, max_entities: usize) -> QuantizedSetTransformerScratch {
        QuantizedSetTransformerScratch::for_model(self, max_entities)
    }

    #[inline]
    pub fn forward_into(
        &self,
        entities: &[f32],
        n_entities: usize,
        scratch: &mut QuantizedSetTransformerScratch,
        scores_out: &mut [f32],
    ) -> Result<(), PolicyError> {
        self.forward_looped_into(entities, n_entities, 1, scratch, scores_out)
    }

    /// Looped `int8` forward pass (`loops` clamped `1..=4`, **`0` heap allocations**).
    pub fn forward_looped_into(
        &self,
        entities: &[f32],
        n_entities: usize,
        loops: u8,
        scratch: &mut QuantizedSetTransformerScratch,
        scores_out: &mut [f32],
    ) -> Result<(), PolicyError> {
        if n_entities == 0 || n_entities > MAX_SET_ENTITIES {
            return Err(PolicyError::InvalidShape(format!(
                "QuantizedSetTransformer n_entities ({n_entities}) must be in 1..={MAX_SET_ENTITIES}"
            )));
        }
        if scratch.max_entities < n_entities
            || scratch.d_model != self.d_model
            || scratch.d_ff != self.d_ff
        {
            return Err(PolicyError::InvalidShape(
                "QuantizedSetTransformerScratch dims mismatched".into(),
            ));
        }
        if entities.len() < n_entities * self.in_dim || scores_out.len() < n_entities * self.out_dim
        {
            return Err(PolicyError::InvalidShape(
                "QuantizedSetTransformer buffer too small".into(),
            ));
        }

        let d = self.d_model;
        let f = self.d_ff;
        let n_heads = self.n_heads;
        let head_dim = d / n_heads;
        let inv_sqrt_dk = 1.0 / (head_dim as f32).sqrt();
        let n_loops = loops.clamp(1, 4);
        let head_stride = n_entities * head_dim;

        // 1. Input projection (4-row register-tiled FMA GEMV)
        for i in 0..n_entities {
            let x = &entities[i * self.in_dim..(i + 1) * self.in_dim];
            let h_row = &mut scratch.h[i * d..(i + 1) * d];
            let mut r = 0usize;
            while r + 4 <= d {
                let b0 = r * self.in_dim;
                let (d0, d1, d2, d3) = dot4_f32_fma8(
                    &self.in_proj_w[b0..b0 + self.in_dim],
                    &self.in_proj_w[b0 + self.in_dim..b0 + 2 * self.in_dim],
                    &self.in_proj_w[b0 + 2 * self.in_dim..b0 + 3 * self.in_dim],
                    &self.in_proj_w[b0 + 3 * self.in_dim..b0 + 4 * self.in_dim],
                    x,
                );
                h_row[r] = d0 + self.in_proj_b[r];
                h_row[r + 1] = d1 + self.in_proj_b[r + 1];
                h_row[r + 2] = d2 + self.in_proj_b[r + 2];
                h_row[r + 3] = d3 + self.in_proj_b[r + 3];
                r += 4;
            }
            while r < d {
                let w_row = &self.in_proj_w[r * self.in_dim..(r + 1) * self.in_dim];
                h_row[r] = dot_f32_fma8(w_row, x) + self.in_proj_b[r];
                r += 1;
            }
        }

        // 2. Quantized transformer blocks
        for _ in 0..n_loops {
            for layer in &self.layers {
                // Pre-attention fused RMSNorm + dynamic activation quantization (single max_abs pass)
                for i in 0..n_entities {
                    let h_row = &scratch.h[i * d..(i + 1) * d];
                    let n_row = &mut scratch.norm_buf[i * d..(i + 1) * d];
                    scratch.act_scales[i] = rms_norm_q_and_quantize(
                        h_row,
                        &layer.norm1_w,
                        n_row,
                        &mut scratch.act_q[i * d..(i + 1) * d],
                    );
                }
                layer.w_q.gemm_nt_q8(
                    &scratch.act_q,
                    &scratch.act_scales,
                    n_entities,
                    &mut scratch.q,
                );
                layer.w_k.gemm_nt_q8_head_major(
                    &scratch.act_q,
                    &scratch.act_scales,
                    n_entities,
                    n_heads,
                    head_dim,
                    &mut scratch.k_heads,
                );
                layer.w_v.gemm_nt_q8_head_major(
                    &scratch.act_q,
                    &scratch.act_scales,
                    n_entities,
                    n_heads,
                    head_dim,
                    &mut scratch.v_heads,
                );

                // Multi-head self-attention (4-key unrolled Q·K + 4-way V accumulation)
                let attn_probs = &mut scratch.attn_probs[..n_entities];
                for i in 0..n_entities {
                    let out_i = &mut scratch.attn_out[i * d..(i + 1) * d];
                    out_i.fill(0.0);
                    let q_i = &scratch.q[i * d..(i + 1) * d];
                    for head in 0..n_heads {
                        let h_off = head * head_dim;
                        let q_ih = &q_i[h_off..h_off + head_dim];
                        let k_head = &scratch.k_heads[head * head_stride..(head + 1) * head_stride];
                        let v_head = &scratch.v_heads[head * head_stride..(head + 1) * head_stride];

                        let mut max_s = f32::NEG_INFINITY;
                        let mut j = 0usize;
                        while j + 4 <= n_entities {
                            let b0 = j * head_dim;
                            let (d0, d1, d2, d3) = dot4_f32_fma8(
                                &k_head[b0..b0 + head_dim],
                                &k_head[b0 + head_dim..b0 + 2 * head_dim],
                                &k_head[b0 + 2 * head_dim..b0 + 3 * head_dim],
                                &k_head[b0 + 3 * head_dim..b0 + 4 * head_dim],
                                q_ih,
                            );
                            let s0 = d0 * inv_sqrt_dk;
                            let s1 = d1 * inv_sqrt_dk;
                            let s2 = d2 * inv_sqrt_dk;
                            let s3 = d3 * inv_sqrt_dk;
                            attn_probs[j] = s0;
                            attn_probs[j + 1] = s1;
                            attn_probs[j + 2] = s2;
                            attn_probs[j + 3] = s3;
                            max_s = max_s.max(s0.max(s1).max(s2.max(s3)));
                            j += 4;
                        }
                        while j < n_entities {
                            let k_jh = &k_head[j * head_dim..(j + 1) * head_dim];
                            let s = dot_f32_fma8(q_ih, k_jh) * inv_sqrt_dk;
                            attn_probs[j] = s;
                            if s > max_s {
                                max_s = s;
                            }
                            j += 1;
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
                        let mut j = 0usize;
                        while j + 4 <= n_entities {
                            let w0 = attn_probs[j] * inv_sum;
                            let w1 = attn_probs[j + 1] * inv_sum;
                            let w2 = attn_probs[j + 2] * inv_sum;
                            let w3 = attn_probs[j + 3] * inv_sum;
                            let b0 = j * head_dim;
                            let v0 = &v_head[b0..b0 + head_dim];
                            let v1 = &v_head[b0 + head_dim..b0 + 2 * head_dim];
                            let v2 = &v_head[b0 + 2 * head_dim..b0 + 3 * head_dim];
                            let v3 = &v_head[b0 + 3 * head_dim..b0 + 4 * head_dim];
                            for ((((o, &x0), &x1), &x2), &x3) in out_ih
                                .iter_mut()
                                .zip(v0.iter())
                                .zip(v1.iter())
                                .zip(v2.iter())
                                .zip(v3.iter())
                            {
                                *o = w0.mul_add(
                                    x0,
                                    w1.mul_add(x1, w2.mul_add(x2, w3.mul_add(x3, *o))),
                                );
                            }
                            j += 4;
                        }
                        while j < n_entities {
                            let w = attn_probs[j] * inv_sum;
                            let v_jh = &v_head[j * head_dim..(j + 1) * head_dim];
                            for (o, &vv) in out_ih.iter_mut().zip(v_jh.iter()) {
                                *o = w.mul_add(vv, *o);
                            }
                            j += 1;
                        }
                    }
                    scratch.act_scales[i] =
                        quantize_vec_i8(out_i, &mut scratch.act_q[i * d..(i + 1) * d]);
                }
                layer.w_o.gemm_nt_q8_add(
                    &scratch.act_q,
                    &scratch.act_scales,
                    n_entities,
                    &mut scratch.h,
                );

                // Pre-FFN fused RMSNorm + quantized SwiGLU + residual
                for i in 0..n_entities {
                    let h_row = &scratch.h[i * d..(i + 1) * d];
                    let n_row = &mut scratch.norm_buf[i * d..(i + 1) * d];
                    scratch.act_scales[i] = rms_norm_q_and_quantize(
                        h_row,
                        &layer.norm2_w,
                        n_row,
                        &mut scratch.act_q[i * d..(i + 1) * d],
                    );
                }
                layer.w_gate.gemm_nt_q8(
                    &scratch.act_q,
                    &scratch.act_scales,
                    n_entities,
                    &mut scratch.ff_gate,
                );
                layer.w_up.gemm_nt_q8(
                    &scratch.act_q,
                    &scratch.act_scales,
                    n_entities,
                    &mut scratch.ff_up,
                );
                for i in 0..n_entities {
                    let g_row = &mut scratch.ff_gate[i * f..(i + 1) * f];
                    let u_row = &scratch.ff_up[i * f..(i + 1) * f];
                    let mut max_abs = 0.0f32;
                    for (g, &u) in g_row.iter_mut().zip(u_row.iter()) {
                        let val = (*g * sigmoid(*g)) * u;
                        *g = val;
                        let a = val.abs();
                        if a > max_abs {
                            max_abs = a;
                        }
                    }
                    scratch.ff_scales[i] = quantize_vec_i8_with_max(
                        g_row,
                        max_abs,
                        &mut scratch.ff_q[i * f..(i + 1) * f],
                    );
                }
                layer.w_down.gemm_nt_q8_add(
                    &scratch.ff_q,
                    &scratch.ff_scales,
                    n_entities,
                    &mut scratch.h,
                );
            }
        }

        // 3. Final RMSNorm + output head
        for i in 0..n_entities {
            let h_row = &scratch.h[i * d..(i + 1) * d];
            let n_row = &mut scratch.norm_buf[i * d..(i + 1) * d];
            rms_norm_q(h_row, &self.final_norm_w, n_row);
            let out_row = &mut scores_out[i * self.out_dim..(i + 1) * self.out_dim];
            for (r, (w_row, &b)) in self
                .head_w
                .chunks_exact(d)
                .zip(self.head_b.iter())
                .enumerate()
            {
                out_row[r] = dot_f32_fma8(w_row, n_row) + b;
            }
        }
        Ok(())
    }
}

#[inline(always)]
fn rms_norm_q(x: &[f32], w: &[f32], out: &mut [f32]) {
    let ss = dot_f32_fma8(x, x);
    let inv = 1.0 / (ss / x.len() as f32 + RMS_NORM_EPS).sqrt();
    for ((o, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(w.iter()) {
        *o = xv * inv * wv;
    }
}

#[inline(always)]
fn quantize_vec_i8_with_max(x: &[f32], max_abs: f32, out: &mut [i8]) -> f32 {
    if max_abs <= 1e-12 || !max_abs.is_finite() {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv = 127.0 / max_abs;
    for (dst, &v) in out.iter_mut().zip(x.iter()) {
        *dst = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

#[inline(always)]
fn rms_norm_q_and_quantize(x: &[f32], w: &[f32], norm_out: &mut [f32], q_out: &mut [i8]) -> f32 {
    let ss = dot_f32_fma8(x, x);
    let inv = 1.0 / (ss / x.len() as f32 + RMS_NORM_EPS).sqrt();
    let mut max_abs = 0.0f32;
    for ((o, &xv), &wv) in norm_out.iter_mut().zip(x.iter()).zip(w.iter()) {
        let v = xv * inv * wv;
        *o = v;
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    quantize_vec_i8_with_max(norm_out, max_abs, q_out)
}
