//! Small zero-allocation math helpers: branchless clamp, binary head probability,
//! symlog/symexp and the `TwoHot` critic decoder.

/// Branchless clamp (`x.max(lo).min(hi)`) compiling to 2 single-cycle NEON/SSE
/// min/max instructions without `f32::clamp`'s NaN panic/branch checks.
#[inline(always)]
#[must_use]
pub fn fclamp(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

/// Probability of class 1 from a head's raw output: softmax over 2 logits, sigmoid of 1.
#[inline]
#[must_use]
pub fn binary_prob(out: &[f32]) -> f32 {
    match out {
        [z] => 1.0 / (1.0 + (-z).exp()),
        [a, b, ..] => 1.0 / (1.0 + (a - b).exp()),
        [] => f32::NAN,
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
