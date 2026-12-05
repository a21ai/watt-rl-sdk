//! Small zero-allocation math helpers: branchless clamp, binary head probability,
//! and symlog/symexp.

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
