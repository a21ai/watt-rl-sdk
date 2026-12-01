//! Zero-allocation text feature encoders for CRM, SMS, support, and review verticals.
//!
//! Uses standard 64-bit FNV-1a (`offset = 0xcbf29ce484222325`, `prime = 0x100000001b3`)
//! over ASCII-lowercased alphanumeric word unigrams and adjacent word bigrams, with L2
//! normalization — trivial to mirror bit-for-bit in Python (`~10` lines) with **`0` heap
//! allocations** in Rust.

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

/// Standard 64-bit FNV-1a hash of a raw byte slice (`const fn`, `0` allocations).
#[inline]
#[must_use]
pub const fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(FNV_PRIME);
        i += 1;
    }
    h
}

/// FNV-1a hash of an ASCII-lowercased byte slice (`0` allocations).
#[inline]
#[must_use]
fn fnv1a_lower(bytes: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in bytes {
        h ^= b.to_ascii_lowercase() as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Combine two token hashes into a bigram hash (`prev_hash || b' ' || cur_bytes`, `0` allocations).
#[inline]
#[must_use]
fn fnv1a_bigram(prev_hash: u64, cur: &[u8]) -> u64 {
    let mut h = (prev_hash ^ (b' ' as u64)).wrapping_mul(FNV_PRIME);
    for &b in cur {
        h ^= b.to_ascii_lowercase() as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Zero-allocation FNV-1a word + bigram L2-normalized bag-of-hashes into `out` (`0` allocations).
///
/// Uses signed feature hashing (`+1.0` if `(h >> 63) == 0`, `-1.0` otherwise) to cancel
/// hash collisions unbiasedly, then L2-normalizes `out` in-place (leaving all zeros if
/// `text` contains no alphanumeric tokens).
///
/// Matches this 12-line Python reference bit-for-bit:
/// ```python
/// FNV_OFFSET, FNV_PRIME, MASK = 0xcbf29ce484222325, 0x100000001b3, (1 << 64) - 1
/// def fnv_lower(tok: bytes, h: int = FNV_OFFSET) -> int:
///     for b in tok.lower(): h = ((h ^ b) * FNV_PRIME) & MASK
///     return h
/// ```
#[inline]
pub fn hash_bag_into<const D: usize>(text: &str, out: &mut [f32; D]) {
    out.fill(0.0);
    if D == 0 || text.is_empty() {
        return;
    }
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut prev_hash: Option<u64> = None;

    while i < bytes.len() {
        while i < bytes.len() && !bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        if i == start {
            break;
        }
        let tok = &bytes[start..i];
        let h1 = fnv1a_lower(tok);
        let idx1 = (h1 as usize) % D;
        let sign1 = if (h1 >> 63) == 0 { 1.0f32 } else { -1.0f32 };
        out[idx1] += sign1;

        if let Some(ph) = prev_hash {
            let h2 = fnv1a_bigram(ph, tok);
            let idx2 = (h2 as usize) % D;
            let sign2 = if (h2 >> 63) == 0 { 1.0f32 } else { -1.0f32 };
            out[idx2] += sign2;
        }
        prev_hash = Some(h1);
    }

    let mut norm_sq = 0.0f32;
    for &v in out.iter() {
        norm_sq = v.mul_add(v, norm_sq);
    }
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in out.iter_mut() {
            *v *= inv;
        }
    }
}

/// Unsigned (positive-count) variant of [`hash_bag_into`] (`0` allocations).
///
/// Accumulates `+1.0` per unigram/bigram into `out[h % D]` and L2-normalizes in-place.
#[inline]
pub fn hash_bag_unsigned_into<const D: usize>(text: &str, out: &mut [f32; D]) {
    out.fill(0.0);
    if D == 0 || text.is_empty() {
        return;
    }
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut prev_hash: Option<u64> = None;

    while i < bytes.len() {
        while i < bytes.len() && !bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
            i += 1;
        }
        if i == start {
            break;
        }
        let tok = &bytes[start..i];
        let h1 = fnv1a_lower(tok);
        out[(h1 as usize) % D] += 1.0;

        if let Some(ph) = prev_hash {
            let h2 = fnv1a_bigram(ph, tok);
            out[(h2 as usize) % D] += 1.0;
        }
        prev_hash = Some(h1);
    }

    let mut norm_sq = 0.0f32;
    for &v in out.iter() {
        norm_sq = v.mul_add(v, norm_sq);
    }
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in out.iter_mut() {
            *v *= inv;
        }
    }
}
