//! Production inference guards: single-source `FeatureCodec` schema hashing,
//! stream-masked `MinGruState` warm-up rollout, and zero-alloc `ContinuousHeadGuard`.
//!
//! Designed directly from real production lessons (train/serve skew, cold `MinGruState`
//! on pod restart, multi-rate SSL stream contamination, and silent continuous head
//! collapse). Strictly zero external dependencies and `#![forbid(unsafe_code)]`.

/// Stream bitmask for `RecordKind::Decision` (stream_id 0).
pub const STREAM_DECISION: u64 = 1u64 << 0;
/// Stream bitmask for high-frequency `RecordKind::Event` / SSL ticks (stream_id 1).
pub const STREAM_SSL_EVENT: u64 = 1u64 << 1;
/// Accept every stream ID (`0..64`).
pub const STREAM_ALL: u64 = u64::MAX;

/// Compute a deterministic 64-bit FNV-1a schema hash over `(schema_version, obs_dim, field_names)`.
///
/// Store this in `PolicyMetadata::schema_hash` (`WMD1` footer) at train time and verify it
/// via `MultiHeadPolicy::from_bytes_verified` at serve time so feature-layout drift is
/// caught immediately instead of silently serving garbage.
#[must_use]
pub const fn schema_hash_fields(schema_version: u32, obs_dim: usize, fields: &[&str]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let prime: u64 = 0x0000_0100_0000_01b3;

    let vb = schema_version.to_le_bytes();
    let mut i = 0;
    while i < 4 {
        h ^= vb[i] as u64;
        h = h.wrapping_mul(prime);
        i += 1;
    }

    let db = (obs_dim as u64).to_le_bytes();
    i = 0;
    while i < 8 {
        h ^= db[i] as u64;
        h = h.wrapping_mul(prime);
        i += 1;
    }

    let mut f = 0;
    while f < fields.len() {
        let bytes = fields[f].as_bytes();
        let mut b = 0;
        while b < bytes.len() {
            h ^= bytes[b] as u64;
            h = h.wrapping_mul(prime);
            b += 1;
        }
        // Field delimiter so ["ab", "c"] != ["a", "bc"]
        h ^= 0xff;
        h = h.wrapping_mul(prime);
        f += 1;
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Single-source train/serve observation encoder.
///
/// Implement once in Rust and call from both `EpisodeExporter` (offline training) and
/// live inference so train/serve feature skew is impossible.
pub trait FeatureCodec<Ctx> {
    /// Fixed observation width written into `out[..OBS_DIM]`.
    const OBS_DIM: usize;
    /// Monotonic schema version bumped whenever feature semantics change.
    const SCHEMA_VERSION: u32;
    /// Deterministic 64-bit schema hash embedded into `PolicyMetadata::schema_hash`.
    fn schema_hash() -> u64;
    /// Encode `ctx` into `out[..Self::OBS_DIM]` (`0` allocations).
    fn encode(&self, ctx: &Ctx, out: &mut [f32]);
    /// Optional per-slot names, for leakage reports (`v0.9.6`).
    const SLOT_NAMES: &'static [&'static str] = &[];
    /// Per-slot timing (`v0.9.6`). Any slot marked [`crate::leakage::FieldTiming::OutcomeTime`]
    /// is known only after the outcome and is rejected as a model input by
    /// [`crate::leakage::validate_codec_timing`].
    const SLOT_TIMING: &'static [crate::leakage::FieldTiming] = &[];
}

/// Summary returned by `MultiHeadPolicy::warmup_from_tape`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WarmupReport {
    /// Historical steps that matched `stream_mask` and were replayed into `MinGruState`.
    pub steps_replayed: usize,
    /// Historical steps skipped because their `stream_id` was excluded by `stream_mask`
    /// or their `obs.len() != policy.obs_dim()`.
    pub steps_skipped: usize,
    /// `true` when `steps_replayed >= min_warmup_steps`.
    pub is_warm: bool,
}

/// Hard safety bounds for one continuous regression head output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutputBound {
    pub min: f32,
    pub max: f32,
    /// Value substituted when the raw prediction is `NaN` or `±Inf`.
    pub fallback: f32,
}

impl OutputBound {
    #[must_use]
    pub const fn new(min: f32, max: f32, fallback: f32) -> Self {
        Self { min, max, fallback }
    }
}

/// Result of applying [`guard_continuous_outputs`] (`0` allocations).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GuardReport {
    /// Bit `i` is set if output `i` (`i < 64`) was NaN/Inf or clamped outside `[min, max]`.
    pub tripped_mask: u64,
    /// `true` if any output was `NaN` or `±Inf` and replaced with `fallback`.
    pub any_nan: bool,
    /// `true` if any finite output fell outside `[min, max]` and was clamped.
    pub any_clamped: bool,
}

impl GuardReport {
    #[inline]
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        !self.any_nan && !self.any_clamped
    }
}

/// Guard continuous regression outputs in-place against `NaN`/`Inf` and out-of-range
/// collapse (`0` allocations).
#[inline]
pub fn guard_continuous_outputs(out: &mut [f32], bounds: &[OutputBound]) -> GuardReport {
    // Fast branchless healthy check: 99.99% of live steps have finite, in-bounds outputs.
    // Avoids 3 dependent branches and all stores on the clean path.
    let n = out.len().min(bounds.len());
    let mut all_ok = true;
    for (&v, b) in out[..n].iter().zip(&bounds[..n]) {
        all_ok &= v.is_finite() & (v >= b.min) & (v <= b.max);
    }
    if all_ok {
        return GuardReport::default();
    }

    let mut report = GuardReport::default();
    for (i, (val, b)) in out[..n].iter_mut().zip(&bounds[..n]).enumerate() {
        let v = *val;
        if !v.is_finite() {
            *val = b.fallback.clamp(b.min, b.max);
            report.any_nan = true;
            if i < 64 {
                report.tripped_mask |= 1u64 << i;
            }
        } else if v < b.min {
            *val = b.min;
            report.any_clamped = true;
            if i < 64 {
                report.tripped_mask |= 1u64 << i;
            }
        } else if v > b.max {
            *val = b.max;
            report.any_clamped = true;
            if i < 64 {
                report.tripped_mask |= 1u64 << i;
            }
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_hash_is_deterministic_and_sensitive_to_order() {
        let h1 = schema_hash_fields(1, 3, &["net_sales", "dow_sin", "dow_cos"]);
        let h2 = schema_hash_fields(1, 3, &["net_sales", "dow_sin", "dow_cos"]);
        let h3 = schema_hash_fields(1, 3, &["dow_sin", "net_sales", "dow_cos"]);
        let h4 = schema_hash_fields(2, 3, &["net_sales", "dow_sin", "dow_cos"]);
        assert_eq!(h1, h2);
        assert_ne!(h1, 0);
        assert_ne!(h1, h3);
        assert_ne!(h1, h4);
    }

    #[test]
    fn continuous_guard_clamps_collapse_and_replaces_nan() {
        let bounds = [
            OutputBound::new(800.0, 5000.0, 1800.0),
            OutputBound::new(0.0, 0.45, 0.18),
        ];
        let mut preds = [545.0, f32::NAN];
        let rep = guard_continuous_outputs(&mut preds, &bounds);
        assert!(!rep.is_clean());
        assert!(rep.any_clamped);
        assert!(rep.any_nan);
        assert_eq!(rep.tripped_mask, 0b11);
        assert_eq!(preds[0], 800.0);
        assert_eq!(preds[1], 0.18);
    }
}
