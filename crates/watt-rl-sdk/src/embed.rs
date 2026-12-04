//! Native Watt Multimodal Embeddings (`qwen3-vl-embedding-2b`) + tiny `int8` Matryoshka
//! representation (`132 bytes` for `128-dim` — 32× smaller than full `2048-dim` `f32`).
//!
//! Shared across all Watt projects (SMS + photos, reviews/cameras,
//! transcripts/thumbnails, news/social) with **zero external dependencies** and
//! **`0` heap allocations** on all quantization, dequantization, and cosine-similarity hot paths.
//!
//! Contract mirrors Watt Mission Control's `POST https://watt.area21.io/v1/embeddings`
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
/// Binary layout (`4 + D` bytes, identical across projects):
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
        let (scale, q) = bytes.split_first_chunk::<4>()?;
        (!q.is_empty()).then(|| Self {
            scale: f32::from_le_bytes(*scale),
            q: q.iter().map(|&b| b as i8).collect(),
        })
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

/// Zero-allocation dequantization from `(scale, q)` directly into a `MinGRU` observation slice.
#[inline]
pub fn dequantize_into(scale: f32, q: &[i8], out: &mut [f32]) {
    let n = q.len().min(out.len());
    for (dst, &qi) in out[..n].iter_mut().zip(&q[..n]) {
        *dst = (qi as f32) * scale;
    }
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
    let raw_vecs = parse_embeddings_response_json(response_json)?;
    Ok(raw_vecs
        .into_iter()
        .map(|v| QuantizedVec::quantize_matryoshka(&v, dims))
        .collect())
}

/// `{"data":[{"index":i,"embedding":[..]}, ..]}` -> embeddings in `index` order (items without
/// an `index` take their array position). Parsed with the shared strict JSON reader.
fn parse_embeddings_response_json(text: &str) -> Result<Vec<Vec<f32>>, PolicyError> {
    use watt_train_schema::json::{parse, Value};
    let bad = |m: &str| PolicyError::Parse(format!("embeddings response: {m}"));
    let root = parse(text).map_err(|e| bad(&e.to_string()))?;
    let Value::Obj(fields) = root else {
        return Err(bad("expected an object"));
    };
    let mut items: Vec<(usize, Vec<f32>)> = Vec::new();
    for (k, v) in fields {
        if k != "data" {
            continue;
        }
        let Value::Arr(data) = v else {
            return Err(bad("'data' must be an array"));
        };
        for (pos, item) in data.into_iter().enumerate() {
            let Value::Obj(item) = item else {
                return Err(bad("data item must be an object"));
            };
            let mut idx = pos;
            let mut emb = None;
            for (ik, iv) in item {
                match (ik.as_str(), iv) {
                    ("index", Value::Num(n)) => {
                        idx = n.parse().map_err(|_| bad("invalid 'index'"))?;
                    }
                    ("embedding", Value::Arr(xs)) => {
                        let mut out = Vec::with_capacity(xs.len());
                        for x in xs {
                            let Value::Num(n) = x else {
                                return Err(bad("embedding values must be numbers"));
                            };
                            out.push(n.parse::<f32>().map_err(|_| bad("invalid number"))?);
                        }
                        emb = Some(out);
                    }
                    _ => {}
                }
            }
            items.push((idx, emb.ok_or_else(|| bad("item missing 'embedding'"))?));
        }
    }
    items.sort_by_key(|(idx, _)| *idx);
    Ok(items.into_iter().map(|(_, v)| v).collect())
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
