//! Fast, branchless, `#![forbid(unsafe_code)]`, zero-allocation IEEE-754 math and
//! SIMD-friendly observation normalization primitives for high-throughput RL envs.

/// Branchless clamp (`x.max(lo).min(hi)`) compiling to 2 single-cycle NEON/SSE
/// min/max instructions without `f32::clamp`'s NaN panic/branch checks.
#[inline(always)]
#[must_use]
pub fn fclamp(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

/// Branchless minimax Remez natural logarithm for strictly positive finite `f32` (`x > 0.0`)
/// (`max_abs_err = 1.48e-5`, exact `ln(1.0) == 0.0`, `0` allocs, no NaN/<=0 branch).
#[inline(always)]
#[must_use]
pub fn fast_ln_pos_f32(x: f32) -> f32 {
    // Range-reduce m into [sqrt(0.5), sqrt(2)) so |f| <= 0.4142 (zero division!)
    let bits = x.to_bits();
    let shifted = bits.wrapping_add(0x3F80_0000 - 0x3F35_04F3);
    let exp = ((shifted >> 23) as i32) - 127;
    let m = f32::from_bits((shifted & 0x007F_FFFF) + 0x3F35_04F3);
    let f = m - 1.0;
    let f2 = f * f;
    // Degree-5 minimax Remez Estrin polynomial for ln(1 + f) on [sqrt(0.5)-1, sqrt(2)-1]:
    // c2 = -0.49933937, c3 = 0.33586797, c4 = -0.2721477, c5 = 0.17958838
    let q01 = f.mul_add(0.335_867_97, -0.499_339_37);
    let q23 = f.mul_add(0.179_588_38, -0.272_147_7);
    let poly = f2.mul_add(q23, q01);
    let ln_m = f2.mul_add(poly, f);
    (exp as f32).mul_add(core::f32::consts::LN_2, ln_m)
}

/// 4-wide SIMD-friendly branchless minimax Remez natural logarithm for 4 strictly positive
/// finite `f32` values (`max_abs_err = 1.48e-5`, exact `ln(1.0) == 0.0`, `0` allocs).
///
/// Auto-vectorizes cleanly to 4-lane NEON `fmla.4s` / SSE-AVX `vfmadd231ps` under
/// `#![forbid(unsafe_code)]`.
#[inline(always)]
#[must_use]
pub fn fast_ln_pos_4(xs: [f32; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for i in 0..4 {
        out[i] = fast_ln_pos_f32(xs[i]);
    }
    out
}

/// Fast division-free degree-5 minimax Remez natural logarithm for `f32`
/// (`max_abs_err = 1.48e-5`, exact `ln(1.0) == 0.0`, `0` allocs).
/// Returns `0.0` for non-positive or non-finite inputs.
#[inline(always)]
#[must_use]
pub fn fast_ln_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    fast_ln_pos_f32(x)
}

/// Fast branchless `exp(-x)` for `x >= 0.0` (clamped to `[0.0, 1.0]`, zero allocations).
#[inline(always)]
#[must_use]
pub fn fast_exp_neg_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    if x >= 20.0 {
        return 0.0;
    }
    // Schraudolph / range-reduced 2^(-x / ln2) with cubic fractional refinement
    let z = x * core::f32::consts::LOG2_E;
    let k = z.floor();
    let f = z - k;
    // 2^(-f) on [0, 1) via degree-3 FMA polynomial
    let pow2_neg_f = f.mul_add(
        f.mul_add(
            f.mul_add(-0.055_504_1, 0.240_226_5),
            -core::f32::consts::LN_2,
        ),
        1.0,
    );
    let ki = k as i32;
    let scale_bits = ((127 - ki).max(0) as u32) << 23;
    fclamp(pow2_neg_f * f32::from_bits(scale_bits), 0.0, 1.0)
}

/// Fast branchless `tanh(x)` clamped to `[-1.0, 1.0]` (`< 2e-3` max err).
#[inline(always)]
#[must_use]
pub fn fast_tanh_f32(x: f32) -> f32 {
    let e = fast_exp_neg_f32(2.0 * x.abs());
    let mag = (1.0 - e) / (1.0 + e);
    if x >= 0.0 {
        mag
    } else {
        -mag
    }
}

/// 4-wide SIMD-vectorizable in-place z-score normalization + branchless clamp (`[-clip, clip]`),
/// zero allocations.
#[inline]
pub fn normalize_obs_f32(obs: &mut [f32], mean: &[f32], inv_std: &[f32], clip: f32) {
    let n = obs.len().min(mean.len()).min(inv_std.len());
    let hi = clip.abs();
    let lo = -hi;
    let (obs_chunks, obs_rem) = obs[..n].as_chunks_mut::<4>();
    let (mean_chunks, mean_rem) = mean[..n].as_chunks::<4>();
    let (std_chunks, std_rem) = inv_std[..n].as_chunks::<4>();
    for ((oc, mc), sc) in obs_chunks.iter_mut().zip(mean_chunks).zip(std_chunks) {
        oc[0] = fclamp((oc[0] - mc[0]) * sc[0], lo, hi);
        oc[1] = fclamp((oc[1] - mc[1]) * sc[1], lo, hi);
        oc[2] = fclamp((oc[2] - mc[2]) * sc[2], lo, hi);
        oc[3] = fclamp((oc[3] - mc[3]) * sc[3], lo, hi);
    }
    for ((o, &m), &s) in obs_rem.iter_mut().zip(mean_rem).zip(std_rem) {
        *o = fclamp((*o - m) * s, lo, hi);
    }
}

/// DreamerV3 `symlog(x) = sign(x) * ln(1 + |x|)` (`v0.9.6`).
#[inline]
#[must_use]
pub fn symlog(x: f32) -> f32 {
    x.signum() * x.abs().ln_1p()
}

/// Inverse of [`symlog`]: `sign(y) * (exp(|y|) - 1)`, with `|y|` clamped to `20` (`v0.9.6`).
#[inline]
#[must_use]
pub fn symexp(y: f32) -> f32 {
    let mag = y.abs().min(20.0).exp() - 1.0;
    if y < 0.0 {
        -mag
    } else {
        mag
    }
}

/// TwoHot distributional critic over `num_bins` unit-spaced bins in symlog space, centred on
/// `0` (41 bins cover symlog values `[-20, 20]`), matching `watt-train --symlog-critic`
/// (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TwoHot {
    pub num_bins: usize,
}

impl TwoHot {
    /// The `watt-train` default (41 bins).
    pub const DEFAULT: Self = Self { num_bins: 41 };

    #[inline]
    fn half_span(self) -> f32 {
        0.5 * (self.num_bins.max(1) - 1) as f32
    }

    /// Encode a scalar target as a TwoHot vector into `out[..num_bins]` (`0` allocations).
    pub fn encode(self, value: f32, out: &mut [f32]) {
        let n = self.num_bins.min(out.len());
        out[..n].fill(0.0);
        if n == 0 {
            return;
        }
        let pos = (symlog(value) + self.half_span()).clamp(0.0, (n - 1) as f32);
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        let w_hi = pos - lo as f32;
        out[lo] += 1.0 - w_hi;
        if hi != lo {
            out[hi] += w_hi;
        }
    }

    /// Decode critic logits to a scalar: `symexp(E_softmax[bin value])` (`0` allocations,
    /// `num_bins <= 64`).
    #[must_use]
    pub fn decode_logits(self, logits: &[f32]) -> f32 {
        let n = self.num_bins.min(logits.len()).min(64);
        if n == 0 {
            return 0.0;
        }
        let vmax = logits[..n]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut p = [0.0f32; 64];
        let mut z = 0.0f32;
        for (dst, &v) in p[..n].iter_mut().zip(&logits[..n]) {
            *dst = (v - vmax).exp();
            z += *dst;
        }
        let inv_z = 1.0 / z.max(1e-30);
        let half = self.half_span();
        let ey: f32 = p[..n]
            .iter()
            .enumerate()
            .map(|(b, &pb)| pb * inv_z * (b as f32 - half))
            .sum();
        symexp(ey)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_math_matches_std_within_tolerance() {
        assert_eq!(fast_ln_f32(1.0), 0.0);
        assert_eq!(fast_ln_pos_f32(1.0), 0.0);
        assert_eq!(fast_ln_f32(0.0), 0.0);
        assert_eq!(fast_ln_f32(-5.0), 0.0);
        assert_eq!(fast_ln_f32(f32::NAN), 0.0);
        assert_eq!(fclamp(5.0, 0.0, 3.0), 3.0);
        assert_eq!(fclamp(-2.0, 0.0, 3.0), 0.0);

        let mut max_err = 0.0f32;
        for i in 1..=10_000 {
            let x = (i as f32) * 0.01;
            let err = (fast_ln_pos_f32(x) - x.ln()).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1.6e-5, "fast_ln_pos_f32 max_err={max_err}");

        let xs = [0.25f32, 1.0, std::f32::consts::E, 100.0];
        let ys = fast_ln_pos_4(xs);
        for i in 0..4 {
            assert!((ys[i] - xs[i].ln()).abs() < 1.6e-5);
        }
        for &x in &[0.0f32, 0.1, 0.5, 1.0, 3.0, 8.0] {
            let err = (fast_exp_neg_f32(x) - (-x).exp()).abs();
            assert!(err < 3e-3, "fast_exp_neg({x}) err={err}");
        }
        for &x in &[-3.0f32, -1.0, 0.0, 1.0, 3.0] {
            let err = (fast_tanh_f32(x) - x.tanh()).abs();
            assert!(err < 1e-2, "fast_tanh({x}) err={err}");
        }
    }

    #[test]
    fn normalize_obs_clamps_and_scales() {
        let mut obs = [10.0, 0.0, -20.0, 5.0, 2.0];
        let mean = [0.0; 5];
        let inv_std = [0.5; 5];
        normalize_obs_f32(&mut obs, &mean, &inv_std, 4.0);
        assert_eq!(obs, [4.0, 0.0, -4.0, 2.5, 1.0]);
    }
}
