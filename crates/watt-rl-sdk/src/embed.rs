//! Native Watt Multimodal Embeddings (`qwen3-vl-embedding-2b`) + tiny `int8` Matryoshka
//! representation (`132 bytes` for `128-dim` — 32× smaller than full `2048-dim` `f32`).
//!
//! Shared across all Watt projects with **zero external dependencies** and
//! **`0` heap allocations** on quantization math.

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

/// Owned tiny symmetric `int8` quantized Matryoshka vector (`scale * q[i] ≈ v[i]`).
///
/// Binary layout (`4 + D` bytes, identical across projects):
/// `[scale: f32 LE (4B) | q[0..D]: i8 (D bytes)]` (`132 bytes` for `D = 128`).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantizedVec {
    pub scale: f32,
    pub q: Vec<i8>,
}

impl QuantizedVec {
    /// L2-normalize and symmetric-quantize `v` to `int8`.
    #[must_use]
    pub fn quantize(v: &[f32]) -> Self {
        if v.is_empty() {
            return Self {
                scale: 1.0,
                q: Vec::new(),
            };
        }
        let (scale, inv_s, all_finite) = matryoshka_norm_and_scale(v);
        let mut q = Vec::with_capacity(v.len());
        if all_finite {
            q.extend(
                v.iter()
                    .map(|&x| crate::math::fclamp((x * inv_s).round(), -127.0, 127.0) as i8),
            );
        } else {
            q.extend(v.iter().map(|&x| {
                if x.is_finite() {
                    crate::math::fclamp((x * inv_s).round(), -127.0, 127.0) as i8
                } else {
                    0i8
                }
            }));
        }
        Self { scale, q }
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
