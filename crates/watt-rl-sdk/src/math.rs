//! Small zero-allocation math helpers: binary head probability and symlog/symexp.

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

/// Inverse of symlog: `sign(y) * (exp(|y|) - 1)`, with `|y|` clamped to `20` (`v0.9.6`).
/// Non-finite inputs (`NaN` / `±Inf`) return `f32::NAN` so exploded members never poison averages
/// with `exp(20) - 1`.
#[inline]
#[must_use]
pub fn symexp(y: f32) -> f32 {
    if !y.is_finite() {
        return f32::NAN;
    }
    let mag = y.abs().min(20.0).exp() - 1.0;
    if y < 0.0 {
        -mag
    } else {
        mag
    }
}
