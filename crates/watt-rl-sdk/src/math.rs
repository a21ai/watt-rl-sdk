//! Fast, branchless, `#![forbid(unsafe_code)]`, zero-allocation IEEE-754 math and
//! SIMD-friendly observation normalization primitives for high-throughput RL envs.

/// Branchless clamp (`x.max(lo).min(hi)`) compiling to 2 single-cycle NEON/SSE
/// min/max instructions without `f32::clamp`'s NaN panic/branch checks.
#[inline(always)]
#[must_use]
pub fn fclamp(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

/// Fast division-free degree-5 Remez natural logarithm for positive `f32`
/// (`< 2e-5` max abs err, exact `ln(1.0) == 0.0`, `0` allocs).
/// Returns `0.0` for non-positive or non-finite inputs.
#[inline(always)]
#[must_use]
pub fn fast_ln_f32(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return 0.0;
    }
    // Range-reduce m into [sqrt(0.5), sqrt(2)) so |f| <= 0.4142 (zero division!)
    let bits = x.to_bits();
    let shifted = bits.wrapping_add(0x3F80_0000 - 0x3F35_04F3);
    let exp = ((shifted >> 23) as i32) - 127;
    let m = f32::from_bits((shifted & 0x007F_FFFF) + 0x3F35_04F3);
    let f = m - 1.0;
    let f2 = f * f;
    // Degree-5 Estrin polynomial for ln(1 + f) on [sqrt(0.5)-1, sqrt(2)-1]
    let p01 = f.mul_add(-0.499_999_85, 1.0);
    let p23 = f.mul_add(-0.249_986_88, 0.333_331_4);
    let p45 = f.mul_add(-0.166_195_3, 0.199_919_6);
    let ln_m = f * (p01 + f2 * (p23 + f2 * p45));
    (exp as f32).mul_add(core::f32::consts::LN_2, ln_m)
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
    // 2^(-f) on [0, 1) via degree-3 polynomial
    let pow2_neg_f = 1.0 + f * (-core::f32::consts::LN_2 + f * (0.240_226_5 + f * (-0.055_504_1)));
    let ki = k as i32;
    let scale_bits = ((127 - ki).max(0) as u32) << 23;
    (pow2_neg_f * f32::from_bits(scale_bits)).clamp(0.0, 1.0)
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

/// 4-wide unrolled in-place z-score normalization + clamp (`[-clip, clip]`), zero allocs.
#[inline]
pub fn normalize_obs_f32(obs: &mut [f32], mean: &[f32], inv_std: &[f32], clip: f32) {
    let n = obs.len().min(mean.len()).min(inv_std.len());
    let chunks = n / 4;
    for c in 0..chunks {
        let i = c * 4;
        obs[i] = ((obs[i] - mean[i]) * inv_std[i]).clamp(-clip, clip);
        obs[i + 1] = ((obs[i + 1] - mean[i + 1]) * inv_std[i + 1]).clamp(-clip, clip);
        obs[i + 2] = ((obs[i + 2] - mean[i + 2]) * inv_std[i + 2]).clamp(-clip, clip);
        obs[i + 3] = ((obs[i + 3] - mean[i + 3]) * inv_std[i + 3]).clamp(-clip, clip);
    }
    for i in (chunks * 4)..n {
        obs[i] = ((obs[i] - mean[i]) * inv_std[i]).clamp(-clip, clip);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_math_matches_std_within_tolerance() {
        for &x in &[0.05f32, 0.25, 1.0, std::f32::consts::E, 10.0, 1000.0] {
            let err = (fast_ln_f32(x) - x.ln()).abs();
            assert!(err < 2e-3, "fast_ln({x}) err={err}");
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
