//! Native Watt Multimodal Embeddings (`qwen3-vl-embedding-2b`) + tiny `int8` Matryoshka
//! representation (`132 bytes` for `128-dim` — 32× smaller than full `2048-dim` `f32`).
//!
//! Shared across all Watt verticals (ASG Glass SMS + shower photos, Shreddy's reviews/cameras,
//! Clip-RL transcripts/thumbnails, Quant news/social) with **zero external dependencies** and
//! **`0` heap allocations** on all quantization, dequantization, and cosine-similarity hot paths.
//!
//! Contract mirrors Twetch & Watt Mission Control's `POST https://watt.area21.io/v1/embeddings`
//! (`qwen3-vl-embedding-2b`, multimodal text + image URLs in one 2048-dim Matryoshka space).

use std::fmt;

use crate::policy::PolicyError;

/// Inline object detection returned by Watt `POST /v1/embeddings` when `"detect": true`
/// (`RT-DETRv2-R50vd`, Apache-2.0, normalized `[x1, y1, x2, y2]` in `0.0..=1.0`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Detection {
    #[cfg_attr(feature = "serde", serde(default))]
    pub class_id: u16,
    pub label: String,
    pub score: f32,
    pub bbox: [f32; 4],
}

/// Canonical Watt multimodal embedding model (`text + images + multi-frame video` in one 2048-d Matryoshka space).
pub const WATT_EMBED_MODEL: &str = "qwen3-vl-embedding-2b";
/// Canonical Watt audio embedding model (`facebook/pe-a-frame-small`, 48 kHz -> 1024-d).
pub const WATT_AUDIO_MODEL: &str = "pe-a-frame-small";
/// Default Watt Mission Control OpenAI-compatible base URL.
pub const DEFAULT_WATT_EMBED_BASE_URL: &str = "https://watt.area21.io/v1";
/// Default compact Matryoshka prefix dimension (`128 int8 + 4B f32 scale = 132 bytes/item`).
pub const DEFAULT_MATRYOSHKA_DIMS: usize = 128;

/// One multimodal item to embed via Watt (`text`, `image_url`, `image_base64`, or combined).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbedInput<'a> {
    pub text: Option<&'a str>,
    pub image_url: Option<&'a str>,
    pub image_base64: Option<&'a str>,
}

impl<'a> EmbedInput<'a> {
    #[inline]
    #[must_use]
    pub const fn text(s: &'a str) -> Self {
        Self {
            text: Some(s),
            image_url: None,
            image_base64: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn image(url: &'a str) -> Self {
        Self {
            text: None,
            image_url: Some(url),
            image_base64: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn image_base64(b64: &'a str) -> Self {
        Self {
            text: None,
            image_url: None,
            image_base64: Some(b64),
        }
    }

    #[inline]
    #[must_use]
    pub const fn multimodal(text: &'a str, image_url: &'a str) -> Self {
        Self {
            text: Some(text),
            image_url: Some(image_url),
            image_base64: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn multimodal_base64(text: &'a str, image_base64: &'a str) -> Self {
        Self {
            text: Some(text),
            image_url: None,
            image_base64: Some(image_base64),
        }
    }
}

/// Owned tiny symmetric `int8` quantized Matryoshka vector (`scale * q[i] ≈ v[i]`).
///
/// Binary layout (`4 + D` bytes, identical to ASG Glass & Twetch):
/// `[scale: f32 LE (4B) | q[0..D]: i8 (D bytes)]` (`132 bytes` for `D = 128`).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedVec {
    pub scale: f32,
    pub q: Vec<i8>,
}

impl QuantizedVec {
    /// Truncate `raw` to its first `dims` Matryoshka prefix dimensions, L2-normalize, and
    /// symmetric-quantize to `int8`.
    #[must_use]
    pub fn quantize_matryoshka(raw: &[f32], dims: usize) -> Self {
        let n = raw.len().min(dims);
        if n == 0 {
            return Self {
                scale: 1.0,
                q: Vec::new(),
            };
        }
        let src = &raw[..n];
        let (scale, inv_s, all_finite) = matryoshka_norm_and_scale(src);
        let mut q = Vec::with_capacity(n);
        if all_finite {
            q.extend(
                src.iter()
                    .map(|&v| crate::math::fclamp((v * inv_s).round(), -127.0, 127.0) as i8),
            );
        } else {
            q.extend(src.iter().map(|&v| {
                if v.is_finite() {
                    crate::math::fclamp((v * inv_s).round(), -127.0, 127.0) as i8
                } else {
                    0i8
                }
            }));
        }
        Self { scale, q }
    }

    /// Alias for [`Self::quantize_matryoshka`] (slice `raw[..target_dim]`, L2-normalize, quantize `i8`).
    #[inline]
    #[must_use]
    pub fn from_f32_matryoshka(raw: &[f32], target_dim: usize) -> Self {
        Self::quantize_matryoshka(raw, target_dim)
    }

    /// Quantize an already-normalized vector `v` without truncation.
    #[must_use]
    pub fn quantize(v: &[f32]) -> Self {
        Self::quantize_matryoshka(v, v.len())
    }

    /// Encode into `4 + dims` compact bytes (`scale LE | q[0..D]`).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + self.q.len());
        self.encode_into(&mut out);
        out
    }

    /// Encode into a reusable caller buffer (`0` allocations once warmed).
    #[inline]
    pub fn encode_into(&self, buf: &mut Vec<u8>) {
        let total = 4 + self.q.len();
        buf.clear();
        if buf.capacity() < total {
            buf.reserve(total - buf.capacity());
        }
        buf.extend_from_slice(&self.scale.to_le_bytes());
        buf.extend(self.q.iter().map(|&b| b as u8));
    }

    /// Decode from compact `4 + D` bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let view = QuantizedVecRef::from_bytes(bytes)?;
        Some(view.to_owned())
    }

    /// Dequantize into an `f32` observation slice (`0` allocations).
    #[inline]
    pub fn dequantize_into(&self, out: &mut [f32]) {
        dequantize_into(self.scale, &self.q, out);
    }

    /// Zero-allocation cosine similarity directly on `int8` quantized vectors.
    #[inline]
    #[must_use]
    pub fn cosine(&self, other: &Self) -> f32 {
        cosine_i8(&self.q, &other.q)
    }
}

/// Zero-copy borrowed view directly over a RocksDB compact embedding blob (`0` allocations).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantizedVecRef<'a> {
    pub scale: f32,
    raw_q: &'a [u8],
}

impl<'a> QuantizedVecRef<'a> {
    /// Borrow-decode from `[scale: f32 LE (4B) | q: i8 (D bytes)]` (`0` allocations).
    #[inline]
    #[must_use]
    pub fn from_bytes(bytes: &'a [u8]) -> Option<Self> {
        if bytes.len() < 5 {
            return None;
        }
        let scale = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        Some(Self {
            scale,
            raw_q: &bytes[4..],
        })
    }

    #[inline]
    #[must_use]
    pub const fn dims(&self) -> usize {
        self.raw_q.len()
    }

    /// Raw packed `int8` payload bytes (length = `dims()`, zero-copy).
    #[inline]
    #[must_use]
    pub const fn raw_q(&self) -> &'a [u8] {
        self.raw_q
    }

    /// Dequantize directly into an `f32` observation slice (`0` allocations).
    #[inline]
    pub fn dequantize_into(&self, out: &mut [f32]) {
        let n = self.raw_q.len().min(out.len());
        for (dst, &b) in out[..n].iter_mut().zip(&self.raw_q[..n]) {
            *dst = (b as i8 as f32) * self.scale;
        }
    }

    /// Zero-allocation 8-wide SIMD-friendly cosine similarity directly between two RocksDB byte blobs.
    #[inline]
    #[must_use]
    pub fn cosine(&self, other: &Self) -> f32 {
        let n = self.raw_q.len().min(other.raw_q.len());
        if n == 0 {
            return 0.0;
        }
        let (ac, ar) = self.raw_q[..n].as_chunks::<8>();
        let (bc, br) = other.raw_q[..n].as_chunks::<8>();
        let mut dot = [0i32; 8];
        let mut na = [0i32; 8];
        let mut nb = [0i32; 8];
        for (x, y) in ac.iter().zip(bc.iter()) {
            for k in 0..8 {
                let xi = (x[k] as i8) as i32;
                let yi = (y[k] as i8) as i32;
                dot[k] += xi * yi;
                na[k] += xi * xi;
                nb[k] += yi * yi;
            }
        }
        let mut d: i64 = dot.iter().map(|&v| v as i64).sum();
        let mut sa: i64 = na.iter().map(|&v| v as i64).sum();
        let mut sb: i64 = nb.iter().map(|&v| v as i64).sum();
        for (&a, &b) in ar.iter().zip(br.iter()) {
            let ai = (a as i8) as i64;
            let bi = (b as i8) as i64;
            d += ai * bi;
            sa += ai * ai;
            sb += bi * bi;
        }
        let denom = ((sa as f64) * (sb as f64)).sqrt();
        if denom > 1e-9 {
            (d as f64 / denom) as f32
        } else {
            0.0
        }
    }

    #[must_use]
    pub fn to_owned(&self) -> QuantizedVec {
        QuantizedVec {
            scale: self.scale,
            q: self.raw_q.iter().map(|&b| b as i8).collect(),
        }
    }
}

/// Single-pass 4-wide SIMD norm + max-abs calculation for Matryoshka L2+int8 quantization.
/// Exploits `max(|v * inv_norm|) == max(|v|) * inv_norm` to avoid a second pass over `src`.
#[inline(always)]
fn matryoshka_norm_and_scale(src: &[f32]) -> (f32, f32, bool) {
    let all_finite = src.iter().all(|v| v.is_finite());
    let (norm_sq, raw_max_abs) = if all_finite {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut m0 = 0.0f32;
        let mut m1 = 0.0f32;
        let mut m2 = 0.0f32;
        let mut m3 = 0.0f32;
        let (chunks, rem) = src.as_chunks::<4>();
        for &[a, b, c, d] in chunks {
            s0 = a.mul_add(a, s0);
            s1 = b.mul_add(b, s1);
            s2 = c.mul_add(c, s2);
            s3 = d.mul_add(d, s3);
            m0 = m0.max(a.abs());
            m1 = m1.max(b.abs());
            m2 = m2.max(c.abs());
            m3 = m3.max(d.abs());
        }
        let mut ns = (s0 + s1) + (s2 + s3);
        let mut ma = m0.max(m1).max(m2.max(m3));
        for &v in rem {
            ns = v.mul_add(v, ns);
            ma = ma.max(v.abs());
        }
        (ns, ma)
    } else {
        let mut ns = 0.0f32;
        let mut ma = 0.0f32;
        for &v in src {
            if v.is_finite() {
                ns = v.mul_add(v, ns);
                ma = ma.max(v.abs());
            }
        }
        (ns, ma)
    };
    let inv_norm = if norm_sq > 1e-12 {
        1.0 / norm_sq.sqrt()
    } else {
        1.0
    };
    let max_abs = raw_max_abs * inv_norm;
    let scale = if max_abs > 1e-9 { max_abs / 127.0 } else { 1.0 };
    (scale, inv_norm / scale, all_finite)
}

/// Zero-allocation Matryoshka slice + L2-normalize + symmetric `int8` quantization into stack array.
///
/// Returns `scale` so `scale * out_q[i] ≈ normalized_prefix[i]`.
#[inline]
pub fn quantize_matryoshka_into<const D: usize>(raw: &[f32], out_q: &mut [i8; D]) -> f32 {
    let n = raw.len().min(D);
    if n < D {
        out_q[n..].fill(0);
    }
    if n == 0 {
        return 1.0;
    }
    let src = &raw[..n];
    let (scale, inv_s, all_finite) = matryoshka_norm_and_scale(src);
    if all_finite {
        for (dst, &v) in out_q[..n].iter_mut().zip(src) {
            *dst = crate::math::fclamp((v * inv_s).round(), -127.0, 127.0) as i8;
        }
    } else {
        for (dst, &v) in out_q[..n].iter_mut().zip(src) {
            *dst = if v.is_finite() {
                crate::math::fclamp((v * inv_s).round(), -127.0, 127.0) as i8
            } else {
                0i8
            };
        }
    }
    scale
}

/// Zero-allocation dequantization from `(scale, q)` directly into a `MinGRU` observation slice.
#[inline]
pub fn dequantize_into(scale: f32, q: &[i8], out: &mut [f32]) {
    let n = q.len().min(out.len());
    for (dst, &qi) in out[..n].iter_mut().zip(&q[..n]) {
        *dst = (qi as f32) * scale;
    }
}

/// Zero-allocation 16-wide SIMD-friendly integer dot product on two `int8` slices.
///
/// Auto-vectorizes cleanly to NEON `smull`/`saddw` / AVX2 `vpmaddubsw` with `#![forbid(unsafe_code)]`.
/// Safe from `i32` overflow up to `n = 131_072` (`128 * 128 * 131_072 < i32::MAX`).
#[inline]
#[must_use]
pub fn dot_i8_simd16(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let (ac, ar) = a[..n].as_chunks::<16>();
    let (bc, br) = b[..n].as_chunks::<16>();
    let mut acc = [0i32; 16];
    for (x, y) in ac.iter().zip(bc.iter()) {
        for k in 0..16 {
            acc[k] += (x[k] as i32) * (y[k] as i32);
        }
    }
    let mut sum = (((acc[0] + acc[1]) + (acc[2] + acc[3]))
        + ((acc[4] + acc[5]) + (acc[6] + acc[7])))
        + (((acc[8] + acc[9]) + (acc[10] + acc[11])) + ((acc[12] + acc[13]) + (acc[14] + acc[15])));
    for (&x, &y) in ar.iter().zip(br.iter()) {
        sum += (x as i32) * (y as i32);
    }
    sum
}

/// 4-vector simultaneous 8-wide SIMD `int8` dot product: loads each `query` chunk ONCE across
/// 4 candidate vectors (`v0..v3`) with contiguous unit-stride lanes so LLVM emits NEON
/// `smull`/`smlal` with zero deinterleaving overhead.
#[inline(always)]
#[must_use]
pub(crate) fn dot4_i8_simd16(
    q: &[i8],
    v0: &[i8],
    v1: &[i8],
    v2: &[i8],
    v3: &[i8],
) -> (i32, i32, i32, i32) {
    let n = q.len();
    let (cq, rq) = q.as_chunks::<8>();
    let (c0, r0) = v0[..n].as_chunks::<8>();
    let (c1, r1) = v1[..n].as_chunks::<8>();
    let (c2, r2) = v2[..n].as_chunks::<8>();
    let (c3, r3) = v3[..n].as_chunks::<8>();

    let mut a0 = [0i32; 8];
    let mut a1 = [0i32; 8];
    let mut a2 = [0i32; 8];
    let mut a3 = [0i32; 8];

    for ((((qv, x0), x1), x2), x3) in cq
        .iter()
        .zip(c0.iter())
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
    {
        for k in 0..8 {
            let qk = i32::from(qv[k]);
            a0[k] += qk * i32::from(x0[k]);
            a1[k] += qk * i32::from(x1[k]);
            a2[k] += qk * i32::from(x2[k]);
            a3[k] += qk * i32::from(x3[k]);
        }
    }

    let mut s0 = ((a0[0] + a0[1]) + (a0[2] + a0[3])) + ((a0[4] + a0[5]) + (a0[6] + a0[7]));
    let mut s1 = ((a1[0] + a1[1]) + (a1[2] + a1[3])) + ((a1[4] + a1[5]) + (a1[6] + a1[7]));
    let mut s2 = ((a2[0] + a2[1]) + (a2[2] + a2[3])) + ((a2[4] + a2[5]) + (a2[6] + a2[7]));
    let mut s3 = ((a3[0] + a3[1]) + (a3[2] + a3[3])) + ((a3[4] + a3[5]) + (a3[6] + a3[7]));
    for ((((&qv, &x0), &x1), &x2), &x3) in rq
        .iter()
        .zip(r0.iter())
        .zip(r1.iter())
        .zip(r2.iter())
        .zip(r3.iter())
    {
        let qk = i32::from(qv);
        s0 += qk * i32::from(x0);
        s1 += qk * i32::from(x1);
        s2 += qk * i32::from(x2);
        s3 += qk * i32::from(x3);
    }
    (s0, s1, s2, s3)
}

/// 4-vector simultaneous 8-wide SIMD `int8` dot product directly over raw RocksDB `&[u8]` blobs.
#[inline(always)]
#[must_use]
fn dot4_u8_as_i8_simd16(
    q: &[u8],
    v0: &[u8],
    v1: &[u8],
    v2: &[u8],
    v3: &[u8],
) -> (i32, i32, i32, i32) {
    let n = q.len();
    let (cq, rq) = q.as_chunks::<8>();
    let (c0, r0) = v0[..n].as_chunks::<8>();
    let (c1, r1) = v1[..n].as_chunks::<8>();
    let (c2, r2) = v2[..n].as_chunks::<8>();
    let (c3, r3) = v3[..n].as_chunks::<8>();

    let mut a0 = [0i32; 8];
    let mut a1 = [0i32; 8];
    let mut a2 = [0i32; 8];
    let mut a3 = [0i32; 8];

    for ((((qv, x0), x1), x2), x3) in cq
        .iter()
        .zip(c0.iter())
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
    {
        for k in 0..8 {
            let qk = i32::from(qv[k] as i8);
            a0[k] += qk * i32::from(x0[k] as i8);
            a1[k] += qk * i32::from(x1[k] as i8);
            a2[k] += qk * i32::from(x2[k] as i8);
            a3[k] += qk * i32::from(x3[k] as i8);
        }
    }

    let mut s0 = ((a0[0] + a0[1]) + (a0[2] + a0[3])) + ((a0[4] + a0[5]) + (a0[6] + a0[7]));
    let mut s1 = ((a1[0] + a1[1]) + (a1[2] + a1[3])) + ((a1[4] + a1[5]) + (a1[6] + a1[7]));
    let mut s2 = ((a2[0] + a2[1]) + (a2[2] + a2[3])) + ((a2[4] + a2[5]) + (a2[6] + a2[7]));
    let mut s3 = ((a3[0] + a3[1]) + (a3[2] + a3[3])) + ((a3[4] + a3[5]) + (a3[6] + a3[7]));
    for ((((&qv, &x0), &x1), &x2), &x3) in rq
        .iter()
        .zip(r0.iter())
        .zip(r1.iter())
        .zip(r2.iter())
        .zip(r3.iter())
    {
        let qk = i32::from(qv as i8);
        s0 += qk * i32::from(x0 as i8);
        s1 += qk * i32::from(x1 as i8);
        s2 += qk * i32::from(x2 as i8);
        s3 += qk * i32::from(x3 as i8);
    }
    (s0, s1, s2, s3)
}

/// Precompute `1.0 / ||v||_2` for an `int8` vector so repeated cosine queries pay
/// 1 integer MAC/dim instead of 3 (`0` allocations).
#[inline]
#[must_use]
pub fn inv_norm_i8(v: &[i8]) -> f32 {
    let n2 = dot_i8_simd16(v, v) as f32;
    if n2 > 1e-9 {
        1.0 / n2.sqrt()
    } else {
        0.0
    }
}

/// Ultra-fast pre-normalized `int8` cosine similarity (`< 7 ns` for 128-dim, `0` allocs).
#[inline(always)]
#[must_use]
pub fn cosine_i8_pre(a: &[i8], inv_a: f32, b: &[i8], inv_b: f32) -> f32 {
    (dot_i8_simd16(a, b) as f32) * (inv_a * inv_b)
}

/// Zero-allocation 4-way batched flat-bank top-`k` cosine scan over a contiguous `[N * dim]`
/// `i8` slab with precomputed `inv_norms[N]` (ideal for Twetch, Worth, and OW API's 4K–175K catalogs).
///
/// Writes descending `(index, score)` pairs into `out` and returns the count written (`<= out.len()`).
pub fn top_k_cosine_i8_pre_flat(
    query: &[i8],
    inv_q: f32,
    inv_norms: &[f32],
    q_flat: &[i8],
    dim: usize,
    exclude_idx: Option<usize>,
    out: &mut [(usize, f32)],
) -> usize {
    let k = out.len();
    if k == 0 || dim == 0 || query.len() != dim || inv_q == 0.0 {
        return 0;
    }
    let n = inv_norms.len().min(q_flat.len() / dim);
    let mut count = 0usize;
    let mut min_raw = f32::NEG_INFINITY;

    #[inline(never)]
    fn insert_top_k(
        idx: usize,
        raw_score: f32,
        out: &mut [(usize, f32)],
        count: &mut usize,
        min_raw: &mut f32,
    ) {
        let k = out.len();
        if *count < k {
            let mut pos = *count;
            while pos > 0 && out[pos - 1].1 < raw_score {
                out[pos] = out[pos - 1];
                pos -= 1;
            }
            out[pos] = (idx, raw_score);
            *count += 1;
            if *count == k {
                *min_raw = out[k - 1].1;
            }
        } else if raw_score > *min_raw {
            let mut pos = k - 1;
            while pos > 0 && out[pos - 1].1 < raw_score {
                out[pos] = out[pos - 1];
                pos -= 1;
            }
            out[pos] = (idx, raw_score);
            *min_raw = out[k - 1].1;
        }
    }

    let mut scan_range = |start: usize, end: usize| {
        let mut i = start;
        while i + 4 <= end {
            let b0 = i * dim;
            let (d0, d1, d2, d3) = dot4_i8_simd16(
                query,
                &q_flat[b0..b0 + dim],
                &q_flat[b0 + dim..b0 + 2 * dim],
                &q_flat[b0 + 2 * dim..b0 + 3 * dim],
                &q_flat[b0 + 3 * dim..b0 + 4 * dim],
            );
            let r0 = (d0 as f32) * inv_norms[i];
            let r1 = (d1 as f32) * inv_norms[i + 1];
            let r2 = (d2 as f32) * inv_norms[i + 2];
            let r3 = (d3 as f32) * inv_norms[i + 3];
            if count < k || r0.max(r1).max(r2.max(r3)) > min_raw {
                if count < k || r0 > min_raw {
                    insert_top_k(i, r0, out, &mut count, &mut min_raw);
                }
                if count < k || r1 > min_raw {
                    insert_top_k(i + 1, r1, out, &mut count, &mut min_raw);
                }
                if count < k || r2 > min_raw {
                    insert_top_k(i + 2, r2, out, &mut count, &mut min_raw);
                }
                if count < k || r3 > min_raw {
                    insert_top_k(i + 3, r3, out, &mut count, &mut min_raw);
                }
            }
            i += 4;
        }
        while i < end {
            let vec = &q_flat[i * dim..(i + 1) * dim];
            let r = (dot_i8_simd16(query, vec) as f32) * inv_norms[i];
            if count < k || r > min_raw {
                insert_top_k(i, r, out, &mut count, &mut min_raw);
            }
            i += 1;
        }
    };

    match exclude_idx {
        Some(ex) if ex < n => {
            scan_range(0, ex);
            scan_range(ex + 1, n);
        }
        _ => scan_range(0, n),
    }
    for slot in out.iter_mut().take(count) {
        slot.1 *= inv_q;
    }
    count
}

/// Zero-allocation 8-wide SIMD-friendly cosine similarity directly on two `int8` quantized slices.
#[inline]
#[must_use]
pub fn cosine_i8(a: &[i8], b: &[i8]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let (ac, ar) = a[..n].as_chunks::<8>();
    let (bc, br) = b[..n].as_chunks::<8>();
    let mut dot = [0i32; 8];
    let mut na = [0i32; 8];
    let mut nb = [0i32; 8];
    for (x, y) in ac.iter().zip(bc.iter()) {
        for k in 0..8 {
            let xi = x[k] as i32;
            let yi = y[k] as i32;
            dot[k] += xi * yi;
            na[k] += xi * xi;
            nb[k] += yi * yi;
        }
    }
    let mut d: i64 = dot.iter().map(|&v| v as i64).sum();
    let mut sa: i64 = na.iter().map(|&v| v as i64).sum();
    let mut sb: i64 = nb.iter().map(|&v| v as i64).sum();
    for (&x, &y) in ar.iter().zip(br.iter()) {
        let xi = x as i64;
        let yi = y as i64;
        d += xi * yi;
        sa += xi * xi;
        sb += yi * yi;
    }
    let denom = ((sa as f64) * (sb as f64)).sqrt();
    if denom > 1e-9 {
        (d as f64 / denom) as f32
    } else {
        0.0
    }
}

/// Fast 8-wide SIMD-friendly `sqrt`-free cosine similarity for two pre-L2-normalized Matryoshka
/// `int8` vectors (`dot(a, b) * scale_a * scale_b`, `0` allocations).
#[inline]
#[must_use]
pub fn cosine_i8_unit(scale_a: f32, a: &[u8], scale_b: f32, b: &[u8]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let (ac, ar) = a[..n].as_chunks::<8>();
    let (bc, br) = b[..n].as_chunks::<8>();
    let mut acc = [0i32; 8];
    for (x, y) in ac.iter().zip(bc.iter()) {
        for k in 0..8 {
            acc[k] += ((x[k] as i8) as i32) * ((y[k] as i8) as i32);
        }
    }
    let mut dot = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&x, &y) in ar.iter().zip(br.iter()) {
        dot += ((x as i8) as i32) * ((y as i8) as i32);
    }
    (dot as f32) * scale_a * scale_b
}

/// Zero-allocation 4-way batched bank scan returning `(max_cosine, mean_cosine)` of `query`
/// against `bank` (`query` loaded once per 4 bank entries, `query.scale` hoisted out of loop;
/// ideal for narrative novelty, copycat detection, and semantic nearest-neighbor features).
#[inline]
#[must_use]
pub fn max_and_mean_cosine_i8(
    query: QuantizedVecRef<'_>,
    bank: &[QuantizedVecRef<'_>],
) -> (f32, f32) {
    if bank.is_empty() {
        return (0.0, 0.0);
    }
    let q_len = query.raw_q.len();
    let mut max_raw = f32::NEG_INFINITY;
    let mut sum_raw = 0.0f32;
    let mut i = 0usize;
    let n = bank.len();
    while i + 4 <= n {
        let b0 = bank[i];
        let b1 = bank[i + 1];
        let b2 = bank[i + 2];
        let b3 = bank[i + 3];
        if b0.raw_q.len() == q_len
            && b1.raw_q.len() == q_len
            && b2.raw_q.len() == q_len
            && b3.raw_q.len() == q_len
            && q_len > 0
        {
            let (d0, d1, d2, d3) =
                dot4_u8_as_i8_simd16(query.raw_q, b0.raw_q, b1.raw_q, b2.raw_q, b3.raw_q);
            let r0 = (d0 as f32) * b0.scale;
            let r1 = (d1 as f32) * b1.scale;
            let r2 = (d2 as f32) * b2.scale;
            let r3 = (d3 as f32) * b3.scale;
            max_raw = max_raw.max(r0.max(r1).max(r2.max(r3)));
            sum_raw += (r0 + r1) + (r2 + r3);
        } else {
            for item in [b0, b1, b2, b3] {
                let c = cosine_i8_unit(1.0, query.raw_q, item.scale, item.raw_q);
                if c > max_raw {
                    max_raw = c;
                }
                sum_raw += c;
            }
        }
        i += 4;
    }
    while i < n {
        let item = bank[i];
        let c = cosine_i8_unit(1.0, query.raw_q, item.scale, item.raw_q);
        if c > max_raw {
            max_raw = c;
        }
        sum_raw += c;
        i += 1;
    }
    let qs = query.scale;
    (max_raw * qs, (sum_raw * qs) / (n as f32))
}

/// Zero-allocation 4-way batched top-`K` nearest-neighbor scan over `QuantizedVecRef` slices
/// (`query` loaded once per 4 bank entries, `query.scale` hoisted out of loop, fast-reject on
/// `max(r0..r3) <= min_raw`).
///
/// Writes up to `out.len()` `(bank_index, cosine_similarity)` pairs sorted descending
/// into `out` with **`0` heap allocations** and returns the number written.
#[inline]
pub fn top_k_cosine_i8(
    query: QuantizedVecRef<'_>,
    bank: &[QuantizedVecRef<'_>],
    out: &mut [(usize, f32)],
) -> usize {
    let k = out.len();
    if k == 0 || bank.is_empty() {
        return 0;
    }

    #[inline(never)]
    fn insert_top_k(
        idx: usize,
        raw_score: f32,
        out: &mut [(usize, f32)],
        filled: &mut usize,
        min_raw: &mut f32,
    ) {
        let k = out.len();
        if *filled < k {
            let mut pos = *filled;
            while pos > 0 && out[pos - 1].1 < raw_score {
                out[pos] = out[pos - 1];
                pos -= 1;
            }
            out[pos] = (idx, raw_score);
            *filled += 1;
            if *filled == k {
                *min_raw = out[k - 1].1;
            }
        } else if raw_score > *min_raw {
            let mut pos = k - 1;
            while pos > 0 && out[pos - 1].1 < raw_score {
                out[pos] = out[pos - 1];
                pos -= 1;
            }
            out[pos] = (idx, raw_score);
            *min_raw = out[k - 1].1;
        }
    }

    let q_len = query.raw_q.len();
    let qs = query.scale;
    // If query.scale is negative, keep sign-safe unhoisted path.
    let hoist_scale = qs >= 0.0;
    let mut filled = 0usize;
    let mut min_raw = f32::NEG_INFINITY;
    let mut i = 0usize;
    let n = bank.len();
    while hoist_scale && i + 4 <= n {
        let b0 = bank[i];
        let b1 = bank[i + 1];
        let b2 = bank[i + 2];
        let b3 = bank[i + 3];
        if b0.raw_q.len() == q_len
            && b1.raw_q.len() == q_len
            && b2.raw_q.len() == q_len
            && b3.raw_q.len() == q_len
            && q_len > 0
        {
            let (d0, d1, d2, d3) =
                dot4_u8_as_i8_simd16(query.raw_q, b0.raw_q, b1.raw_q, b2.raw_q, b3.raw_q);
            let r0 = (d0 as f32) * b0.scale;
            let r1 = (d1 as f32) * b1.scale;
            let r2 = (d2 as f32) * b2.scale;
            let r3 = (d3 as f32) * b3.scale;
            if filled < k || r0.max(r1).max(r2.max(r3)) > min_raw {
                if filled < k || r0 > min_raw {
                    insert_top_k(i, r0, out, &mut filled, &mut min_raw);
                }
                if filled < k || r1 > min_raw {
                    insert_top_k(i + 1, r1, out, &mut filled, &mut min_raw);
                }
                if filled < k || r2 > min_raw {
                    insert_top_k(i + 2, r2, out, &mut filled, &mut min_raw);
                }
                if filled < k || r3 > min_raw {
                    insert_top_k(i + 3, r3, out, &mut filled, &mut min_raw);
                }
            }
        } else {
            for (off, item) in [b0, b1, b2, b3].into_iter().enumerate() {
                let r = cosine_i8_unit(1.0, query.raw_q, item.scale, item.raw_q);
                if filled < k || r > min_raw {
                    insert_top_k(i + off, r, out, &mut filled, &mut min_raw);
                }
            }
        }
        i += 4;
    }
    while i < n {
        let item = bank[i];
        let s = if hoist_scale { 1.0 } else { qs };
        let r = cosine_i8_unit(s, query.raw_q, item.scale, item.raw_q);
        if filled < k || r > min_raw {
            insert_top_k(i, r, out, &mut filled, &mut min_raw);
        }
        i += 1;
    }
    if hoist_scale {
        for slot in out.iter_mut().take(filled) {
            slot.1 *= qs;
        }
    }
    filled
}

/// Build an OpenAI-compatible JSON request body for Watt's `POST /v1/embeddings`
/// (`qwen3-vl-embedding-2b`, text and/or multimodal image URLs, zero external dependencies).
#[must_use]
pub fn build_embed_request_json(
    model: &str,
    items: &[EmbedInput<'_>],
    dimensions: usize,
    instruction: Option<&str>,
) -> String {
    let mut out = String::with_capacity(128 + items.len() * 64);
    out.push_str("{\"model\":\"");
    push_json_escaped(&mut out, model);
    out.push_str("\",\"dimensions\":");
    out.push_str(&dimensions.to_string());
    if let Some(inst) = instruction {
        out.push_str(",\"instruction\":\"");
        push_json_escaped(&mut out, inst);
        out.push('"');
    }
    out.push_str(",\"input\":[");
    for (idx, it) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        match (it.text, it.image_url, it.image_base64) {
            (Some(t), None, None) => {
                out.push('"');
                push_json_escaped(&mut out, t);
                out.push('"');
            }
            (t, img_url, img_b64) => {
                out.push('{');
                let mut need_comma = false;
                if let Some(t) = t {
                    out.push_str("\"text\":\"");
                    push_json_escaped(&mut out, t);
                    out.push('"');
                    need_comma = true;
                }
                if let Some(u) = img_url {
                    if need_comma {
                        out.push(',');
                    }
                    out.push_str("\"image\":\"");
                    push_json_escaped(&mut out, u);
                    out.push('"');
                    need_comma = true;
                }
                if let Some(b64) = img_b64 {
                    if need_comma {
                        out.push(',');
                    }
                    out.push_str("\"image\":\"");
                    if !b64.starts_with("data:") {
                        out.push_str("data:image/jpeg;base64,");
                    }
                    push_json_escaped(&mut out, b64);
                    out.push('"');
                }
                out.push('}');
            }
        }
    }
    out.push_str("]}");
    out
}

/// Parse an OpenAI-compatible `POST /v1/embeddings` JSON response and immediately quantize
/// each returned embedding into a compact `dims`-dim `int8` [`QuantizedVec`] (`0` external deps).
pub fn parse_embed_response_quantized(
    response_json: &str,
    dims: usize,
) -> Result<Vec<QuantizedVec>, PolicyError> {
    let raw_vecs = crate::json::parse_embeddings_response_json(response_json)?;
    Ok(raw_vecs
        .into_iter()
        .map(|v| QuantizedVec::quantize_matryoshka(&v, dims))
        .collect())
}

pub(crate) fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = fmt::Write::write_fmt(out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
}
