//! Stage 4A-2: Nyquist-Guarded Multi-Scale Periodic Time Embeddings.
//!
//! Encodes wall-clock millisecond timestamps into multi-scale `(sin, cos)` phase pairs across
//! 10 canonical stationary physical, human, and market cycles (`1s` through `7d`).
//!
//! Design properties:
//! - **Zero calendar overfitting (Nyquist guard):** [`PeriodicTimeSpec::from_time_span`] only
//!   activates period `P` when the observed dataset spans at least `min_cycles * P` (default 5
//!   full cycles) and `min_ts_ms > 0` (rejecting synthetic or zero-based clocks).
//! - **Exact `f64` phase reduction:** computes `rem_ms = ts_ms.rem_euclid(P)` in `i64` before
//!   converting to `f64` radians, preserving sub-millisecond phase accuracy even on 2027+
//!   epoch timestamps (`~1.8e12 ms`) where `f32` would lose over 100 seconds of precision.
//! - **Zero hot-path allocations & `< 1 µs` latency:** pure `std`, `#![forbid(unsafe_code)]`,
//!   ready to copy verbatim into `watt-rl-sdk`.
//! - **Stable `--init-trunk` feature names:** every active period emits deterministic
//!   `__pt_sin_<label>` / `__pt_cos_<label>` column names so name-matched `obs_proj` transfers
//!   work automatically across models with different active masks.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::f64::consts::TAU;

/// Number of canonical periodic time scales.
pub const NUM_CANONICAL_PERIODS: usize = 10;

/// Bitmask with all 10 canonical periods enabled (`0x3FF`).
pub const ALL_PERIODS_MASK: u32 = (1u32 << NUM_CANONICAL_PERIODS) - 1;

/// Default minimum number of complete cycles required by the Nyquist guard to activate a period.
pub const DEFAULT_MIN_CYCLES: u64 = 5;

/// Safetensors checkpoint `__metadata__` key storing the active period bitmask.
pub const METADATA_KEY: &str = "periodic_time_mask";

/// Canonical stationary cycle periods in milliseconds:
/// `1s`, `10s`, `1m`, `5m`, `15m`, `1h`, `4h`, `8h` (funding), `24h` (circadian), `7d` (weekly).
pub const CANONICAL_PERIODS_MS: [u64; NUM_CANONICAL_PERIODS] = [
    1_000,       // 1s
    10_000,      // 10s
    60_000,      // 1m
    300_000,     // 5m
    900_000,     // 15m
    3_600_000,   // 1h
    14_400_000,  // 4h
    28_800_000,  // 8h (funding)
    86_400_000,  // 24h (circadian)
    604_800_000, // 7d (weekly)
];

/// Metadata describing one canonical periodic time scale and its `input_schema` feature names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PeriodDescriptor {
    /// Bit index in [`PeriodicTimeSpec::mask`] (`0..10`).
    pub bit: u8,
    /// Short human-readable period label (e.g. `"1h"`, `"24h"`, `"7d"`).
    pub label: &'static str,
    /// Period duration in milliseconds.
    pub period_ms: u64,
    /// Canonical `input_schema` feature name for the sine phase channel.
    pub sin_feature: &'static str,
    /// Canonical `input_schema` feature name for the cosine phase channel.
    pub cos_feature: &'static str,
}

/// Canonical table of all 10 periodic time scales and their stable `input_schema` feature names.
pub const CANONICAL_PERIODS: [PeriodDescriptor; NUM_CANONICAL_PERIODS] = [
    PeriodDescriptor {
        bit: 0,
        label: "1s",
        period_ms: CANONICAL_PERIODS_MS[0],
        sin_feature: "__pt_sin_1s",
        cos_feature: "__pt_cos_1s",
    },
    PeriodDescriptor {
        bit: 1,
        label: "10s",
        period_ms: CANONICAL_PERIODS_MS[1],
        sin_feature: "__pt_sin_10s",
        cos_feature: "__pt_cos_10s",
    },
    PeriodDescriptor {
        bit: 2,
        label: "1m",
        period_ms: CANONICAL_PERIODS_MS[2],
        sin_feature: "__pt_sin_1m",
        cos_feature: "__pt_cos_1m",
    },
    PeriodDescriptor {
        bit: 3,
        label: "5m",
        period_ms: CANONICAL_PERIODS_MS[3],
        sin_feature: "__pt_sin_5m",
        cos_feature: "__pt_cos_5m",
    },
    PeriodDescriptor {
        bit: 4,
        label: "15m",
        period_ms: CANONICAL_PERIODS_MS[4],
        sin_feature: "__pt_sin_15m",
        cos_feature: "__pt_cos_15m",
    },
    PeriodDescriptor {
        bit: 5,
        label: "1h",
        period_ms: CANONICAL_PERIODS_MS[5],
        sin_feature: "__pt_sin_1h",
        cos_feature: "__pt_cos_1h",
    },
    PeriodDescriptor {
        bit: 6,
        label: "4h",
        period_ms: CANONICAL_PERIODS_MS[6],
        sin_feature: "__pt_sin_4h",
        cos_feature: "__pt_cos_4h",
    },
    PeriodDescriptor {
        bit: 7,
        label: "8h",
        period_ms: CANONICAL_PERIODS_MS[7],
        sin_feature: "__pt_sin_8h",
        cos_feature: "__pt_cos_8h",
    },
    PeriodDescriptor {
        bit: 8,
        label: "24h",
        period_ms: CANONICAL_PERIODS_MS[8],
        sin_feature: "__pt_sin_24h",
        cos_feature: "__pt_cos_24h",
    },
    PeriodDescriptor {
        bit: 9,
        label: "7d",
        period_ms: CANONICAL_PERIODS_MS[9],
        sin_feature: "__pt_sin_7d",
        cos_feature: "__pt_cos_7d",
    },
];

/// Precomputed `2 * PI / period_ms` in `f64` to avoid a division per period on the hot path.
const INV_PERIOD_TAU: [f64; NUM_CANONICAL_PERIODS] = [
    TAU / (CANONICAL_PERIODS_MS[0] as f64),
    TAU / (CANONICAL_PERIODS_MS[1] as f64),
    TAU / (CANONICAL_PERIODS_MS[2] as f64),
    TAU / (CANONICAL_PERIODS_MS[3] as f64),
    TAU / (CANONICAL_PERIODS_MS[4] as f64),
    TAU / (CANONICAL_PERIODS_MS[5] as f64),
    TAU / (CANONICAL_PERIODS_MS[6] as f64),
    TAU / (CANONICAL_PERIODS_MS[7] as f64),
    TAU / (CANONICAL_PERIODS_MS[8] as f64),
    TAU / (CANONICAL_PERIODS_MS[9] as f64),
];

/// Specification of active multi-scale periodic time embeddings.
///
/// Bit `k` (`0..10`) in `mask` enables [`CANONICAL_PERIODS_MS`]`[k]` as a `(sin, cos)` pair.
/// Active periods are always emitted in ascending bit order (`1s` .. `7d`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PeriodicTimeSpec {
    mask: u32,
}

impl PeriodicTimeSpec {
    /// Disabled specification (`mask == 0`, `dim() == 0`).
    #[must_use]
    pub const fn disabled() -> Self {
        Self { mask: 0 }
    }

    /// Construct from a raw bitmask (e.g. restored from checkpoint metadata
    /// `"periodic_time_mask"`). Any undefined high bits above bit 9 are masked off.
    #[must_use]
    pub const fn from_mask(mask: u32) -> Self {
        Self {
            mask: mask & ALL_PERIODS_MASK,
        }
    }

    /// Strict Nyquist guard: activates bit `k` if and only if:
    /// 1. `min_ts_ms > 0` (guards synthetic, zero, or negative clocks),
    /// 2. `max_ts_ms > min_ts_ms`,
    /// 3. `min_cycles > 0`, and
    /// 4. `(max_ts_ms - min_ts_ms) >= min_cycles * CANONICAL_PERIODS_MS[k]`.
    #[must_use]
    pub const fn from_time_span(min_ts_ms: i64, max_ts_ms: i64, min_cycles: u64) -> Self {
        if min_ts_ms <= 0 || max_ts_ms <= min_ts_ms || min_cycles == 0 {
            return Self::disabled();
        }
        let span_ms = (max_ts_ms as u64) - (min_ts_ms as u64);
        let mut mask = 0u32;
        let mut k = 0usize;
        while k < NUM_CANONICAL_PERIODS {
            if let Some(required_ms) = min_cycles.checked_mul(CANONICAL_PERIODS_MS[k]) {
                if span_ms >= required_ms {
                    mask |= 1u32 << k;
                }
            }
            k += 1;
        }
        Self { mask }
    }

    /// Convenience wrapper over [`Self::from_time_span`] using [`DEFAULT_MIN_CYCLES`] (`5`).
    #[must_use]
    pub const fn from_time_span_default(min_ts_ms: i64, max_ts_ms: i64) -> Self {
        Self::from_time_span(min_ts_ms, max_ts_ms, DEFAULT_MIN_CYCLES)
    }

    /// Derive a Nyquist-guarded spec directly from a slice of millisecond timestamps.
    ///
    /// Returns [`Self::disabled`] if `ts_ms` is empty or contains any timestamp `<= 0`.
    #[must_use]
    pub fn from_timestamps(ts_ms: &[i64], min_cycles: u64) -> Self {
        let Some((&first, rest)) = ts_ms.split_first() else {
            return Self::disabled();
        };
        let mut min_ts = first;
        let mut max_ts = first;
        for &ts in rest {
            if ts < min_ts {
                min_ts = ts;
            }
            if ts > max_ts {
                max_ts = ts;
            }
        }
        Self::from_time_span(min_ts, max_ts, min_cycles)
    }

    /// Active canonical period bitmask (`0..=0x3FF`).
    #[must_use]
    pub const fn mask(&self) -> u32 {
        self.mask
    }

    /// Number of active periodic scales (`0..=10`).
    #[must_use]
    pub const fn num_periods(&self) -> usize {
        self.mask.count_ones() as usize
    }

    /// Number of output `f32` features (`2 * mask.count_ones()`).
    #[must_use]
    pub const fn dim(&self) -> usize {
        2 * (self.mask.count_ones() as usize)
    }

    /// Returns `true` when no periodic scales are active (`mask == 0`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.mask == 0
    }

    /// Returns `true` when at least one periodic scale is active.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.mask != 0
    }

    /// Returns `true` if canonical period index `idx` (`0..10`) is active.
    #[must_use]
    pub const fn has_period(&self, idx: usize) -> bool {
        idx < NUM_CANONICAL_PERIODS && ((self.mask >> idx) & 1) != 0
    }

    /// Stable `input_schema` feature names for every active period in emission order
    /// (e.g. `["__pt_sin_1s", "__pt_cos_1s", ..., "__pt_sin_1h", "__pt_cos_1h", ...]`).
    #[must_use]
    pub fn feature_names(&self) -> Vec<String> {
        let mut names = Vec::with_capacity(self.dim());
        let mut bits = self.mask;
        while bits != 0 {
            let k = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let desc = CANONICAL_PERIODS[k];
            names.push(desc.sin_feature.to_string());
            names.push(desc.cos_feature.to_string());
        }
        names
    }

    /// Static `&'static str` view of active `input_schema` feature names in emission order.
    #[must_use]
    pub fn feature_name_strs(&self) -> Vec<&'static str> {
        let mut names = Vec::with_capacity(self.dim());
        let mut bits = self.mask;
        while bits != 0 {
            let k = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let desc = CANONICAL_PERIODS[k];
            names.push(desc.sin_feature);
            names.push(desc.cos_feature);
        }
        names
    }

    /// Encode a single millisecond timestamp into `out[..self.dim()]` with zero heap allocations.
    ///
    /// Returns the number of `f32` values written (`self.dim()`).
    /// Non-positive timestamps (`ts_ms <= 0`) cleanly emit `0.0`s (never `NaN`).
    ///
    /// # Panics
    /// Panics if `out.len() < self.dim()`.
    #[inline]
    pub fn encode_into(&self, ts_ms: i64, out: &mut [f32]) -> usize {
        let d = self.dim();
        if d == 0 {
            return 0;
        }
        assert!(
            out.len() >= d,
            "PeriodicTimeSpec::encode_into: output slice len {} < required dim {}",
            out.len(),
            d
        );
        let dst = &mut out[..d];
        if ts_ms <= 0 {
            dst.fill(0.0);
            return d;
        }

        let mut bits = self.mask;
        let mut offset = 0usize;
        while bits != 0 {
            let k = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let period_ms = CANONICAL_PERIODS_MS[k] as i64;
            let rem_ms = ts_ms.rem_euclid(period_ms);
            let theta = (rem_ms as f64) * INV_PERIOD_TAU[k];
            let (s, c) = theta.sin_cos();
            dst[offset] = s as f32;
            dst[offset + 1] = c as f32;
            offset += 2;
        }
        offset
    }

    /// Encode a batch of `N` millisecond timestamps into row-major `out[..N * self.dim()]`
    /// with zero heap allocations.
    ///
    /// Returns the total number of `f32` values written (`ts_ms.len() * self.dim()`).
    ///
    /// # Panics
    /// Panics if `out.len() < ts_ms.len() * self.dim()`.
    pub fn encode_batch_into(&self, ts_ms: &[i64], out: &mut [f32]) -> usize {
        let d = self.dim();
        if d == 0 || ts_ms.is_empty() {
            return 0;
        }
        let total = ts_ms
            .len()
            .checked_mul(d)
            .expect("PeriodicTimeSpec::encode_batch_into: output size overflow");
        assert!(
            out.len() >= total,
            "PeriodicTimeSpec::encode_batch_into: output slice len {} < required {}",
            out.len(),
            total
        );
        for (&ts, row) in ts_ms.iter().zip(out[..total].chunks_exact_mut(d)) {
            self.encode_into(ts, row);
        }
        total
    }

    /// Safetensors checkpoint metadata entry `("periodic_time_mask", "<decimal>")`,
    /// or `None` when disabled (`mask == 0`).
    #[must_use]
    pub fn metadata_kv(&self) -> Option<(&'static str, String)> {
        if self.mask == 0 {
            None
        } else {
            Some((METADATA_KEY, self.mask.to_string()))
        }
    }

    /// Restore a [`PeriodicTimeSpec`] from checkpoint metadata (`"periodic_time_mask"`).
    ///
    /// Accepts decimal (e.g. `"127"`) or `0x`-prefixed hex (e.g. `"0x7f"`).
    /// Missing or unparseable entries cleanly return [`Self::disabled`].
    #[must_use]
    pub fn from_metadata(meta: &HashMap<String, String>) -> Self {
        Self::from_metadata_value(meta.get(METADATA_KEY).map(String::as_str))
    }

    /// Restore a [`PeriodicTimeSpec`] from a raw optional metadata string value.
    #[must_use]
    pub fn from_metadata_value(raw: Option<&str>) -> Self {
        let Some(s) = raw.map(str::trim) else {
            return Self::disabled();
        };
        let parsed = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            u32::from_str_radix(hex, 16).ok()
        } else {
            s.parse::<u32>().ok()
        };
        parsed.map_or_else(Self::disabled, Self::from_mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::hint::black_box;
    use std::time::Instant;

    const DAY_MS: i64 = 86_400_000;
    const TS_2027_MS: i64 = 1_798_915_200_000; // 2027-01-02T16:00:00Z

    #[test]
    fn canonical_periods_table_matches_spec() {
        assert_eq!(
            CANONICAL_PERIODS_MS,
            [
                1_000,
                10_000,
                60_000,
                300_000,
                900_000,
                3_600_000,
                14_400_000,
                28_800_000,
                86_400_000,
                604_800_000,
            ]
        );
        for (k, desc) in CANONICAL_PERIODS.iter().enumerate() {
            assert_eq!(desc.bit as usize, k);
            assert_eq!(desc.period_ms, CANONICAL_PERIODS_MS[k]);
            assert_eq!(desc.sin_feature, format!("__pt_sin_{}", desc.label));
            assert_eq!(desc.cos_feature, format!("__pt_cos_{}", desc.label));
        }
    }

    #[test]
    fn exact_phase_precision_and_periodicity_at_2027_timestamps() {
        let spec = PeriodicTimeSpec::from_mask(ALL_PERIODS_MASK);
        assert_eq!(spec.dim(), 20);

        let offsets_ms = [0i64, 1, 137, 250, 500, 750, 999, 41_999, 123_456_789];
        let mut buf = [0.0f32; 20];
        let mut buf_shifted = [0.0f32; 20];

        // 1. Unit circle invariant `sin^2 + cos^2 == 1.0` (< 1e-6) across all periods & offsets.
        for &off in &offsets_ms {
            let ts = TS_2027_MS + off;
            let written = spec.encode_into(ts, &mut buf);
            assert_eq!(written, 20);
            for k in 0..NUM_CANONICAL_PERIODS {
                let s = buf[2 * k];
                let c = buf[2 * k + 1];
                assert!(s.is_finite() && c.is_finite());
                let norm_sq = s * s + c * c;
                assert!(
                    (norm_sq - 1.0).abs() < 1e-6,
                    "period {} at ts={ts}: sin^2+cos^2={norm_sq} (s={s}, c={c})",
                    CANONICAL_PERIODS[k].label
                );
            }
        }

        // 2. Exact periodicity `encode(t) == encode(t + m * P)` (< 1e-6) for EVERY period,
        //    explicitly including `1s` where f32 epoch precision would collapse completely!
        let base_ts = TS_2027_MS + 371;
        spec.encode_into(base_ts, &mut buf);
        for k in 0..NUM_CANONICAL_PERIODS {
            let p = CANONICAL_PERIODS_MS[k] as i64;
            for &mult in &[1i64, 2, 7, 1_000, 1_000_000] {
                let shifted_ts = base_ts + mult * p;
                spec.encode_into(shifted_ts, &mut buf_shifted);
                let ds = (buf[2 * k] - buf_shifted[2 * k]).abs();
                let dc = (buf[2 * k + 1] - buf_shifted[2 * k + 1]).abs();
                assert!(
                    ds < 1e-6 && dc < 1e-6,
                    "period {} (mult={mult}) drifted: ds={ds}, dc={dc}",
                    CANONICAL_PERIODS[k].label
                );
            }
        }

        // 3. Exact quarter-cycle phase values at 2027 epoch for `1s` period (bit 0).
        //    `TS_2027_MS` is an exact multiple of 1_000 ms (phase = 0).
        let quarters = [
            (0i64, 0.0f32, 1.0f32),
            (250, 1.0, 0.0),
            (500, 0.0, -1.0),
            (750, -1.0, 0.0),
        ];
        for (q_ms, exp_s, exp_c) in quarters {
            spec.encode_into(TS_2027_MS + q_ms, &mut buf);
            assert!(
                (buf[0] - exp_s).abs() < 1e-6 && (buf[1] - exp_c).abs() < 1e-6,
                "1s quarter {q_ms}ms: got ({}, {}), expected ({exp_s}, {exp_c})",
                buf[0],
                buf[1]
            );
        }

        // 4. Non-positive timestamps emit exact zeros (never NaN) and `i64::MAX` stays finite.
        for &bad_ts in &[0i64, -1, -TS_2027_MS, i64::MIN] {
            buf.fill(f32::NAN);
            let written = spec.encode_into(bad_ts, &mut buf);
            assert_eq!(written, 20);
            assert!(
                buf.iter().all(|&v| v == 0.0),
                "ts={bad_ts} must emit exact zeros, got {buf:?}"
            );
        }

        spec.encode_into(i64::MAX, &mut buf);
        for k in 0..NUM_CANONICAL_PERIODS {
            let s = buf[2 * k];
            let c = buf[2 * k + 1];
            assert!(s.is_finite() && c.is_finite());
            assert!((s * s + c * c - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn nyquist_guard_span_rules() {
        // 1-day span with min_cycles=5: activates 1s..4h (7 periods, mask 0x7F, dim 14),
        // excludes 8h (needs 40h), 24h (needs 5d), and 7d (needs 35d).
        let one_day = PeriodicTimeSpec::from_time_span(TS_2027_MS, TS_2027_MS + DAY_MS, 5);
        assert_eq!(one_day.mask(), 0x7F);
        assert_eq!(one_day.num_periods(), 7);
        assert_eq!(one_day.dim(), 14);
        for idx in 0..=6 {
            assert!(one_day.has_period(idx), "expected bit {idx} active");
        }
        for idx in 7..10 {
            assert!(!one_day.has_period(idx), "expected bit {idx} inactive");
        }

        // 40-day span with min_cycles=5: activates all 10 including 7d (needs 35d).
        let forty_days = PeriodicTimeSpec::from_time_span(TS_2027_MS, TS_2027_MS + 40 * DAY_MS, 5);
        assert_eq!(forty_days.mask(), ALL_PERIODS_MASK);
        assert_eq!(forty_days.num_periods(), 10);
        assert_eq!(forty_days.dim(), 20);
        assert!(forty_days.has_period(9));

        // Exact 35-day boundary for 7d period (`5 * 604_800_000`).
        let below_7d =
            PeriodicTimeSpec::from_time_span(TS_2027_MS, TS_2027_MS + 35 * DAY_MS - 1, 5);
        assert_eq!(below_7d.mask(), 0x1FF);
        assert!(!below_7d.has_period(9));
        let exact_7d = PeriodicTimeSpec::from_time_span(TS_2027_MS, TS_2027_MS + 35 * DAY_MS, 5);
        assert_eq!(exact_7d.mask(), ALL_PERIODS_MASK);
        assert!(exact_7d.has_period(9));

        // Zero span, negative span, synthetic zero/negative min_ts_ms, and zero/overflow cycles
        // must all return disabled (mask == 0, dim == 0).
        let guarded_cases = [
            PeriodicTimeSpec::from_time_span(TS_2027_MS, TS_2027_MS, 5),
            PeriodicTimeSpec::from_time_span(TS_2027_MS, TS_2027_MS - DAY_MS, 5),
            PeriodicTimeSpec::from_time_span(0, 40 * DAY_MS, 5),
            PeriodicTimeSpec::from_time_span(-1_000, 40 * DAY_MS, 5),
            PeriodicTimeSpec::from_time_span(TS_2027_MS, TS_2027_MS + 40 * DAY_MS, 0),
            PeriodicTimeSpec::from_time_span(TS_2027_MS, TS_2027_MS + 40 * DAY_MS, u64::MAX),
            PeriodicTimeSpec::from_timestamps(&[], 5),
            PeriodicTimeSpec::from_timestamps(&[0, TS_2027_MS, TS_2027_MS + 40 * DAY_MS], 5),
        ];
        for (i, spec) in guarded_cases.iter().enumerate() {
            assert_eq!(spec.mask(), 0, "guarded case {i} must disable all periods");
            assert_eq!(spec.dim(), 0);
            assert!(spec.is_empty());
        }

        // `from_timestamps` works on unsorted positive timestamps.
        let from_ts = PeriodicTimeSpec::from_timestamps(
            &[TS_2027_MS + DAY_MS, TS_2027_MS, TS_2027_MS + 10_000],
            DEFAULT_MIN_CYCLES,
        );
        assert_eq!(from_ts, one_day);
    }

    #[test]
    fn metadata_roundtrip_and_init_trunk_feature_name_stability() {
        // Disabled spec emits no metadata and restores cleanly from empty metadata.
        let disabled = PeriodicTimeSpec::disabled();
        assert_eq!(disabled.metadata_kv(), None);
        let empty_meta: HashMap<String, String> = HashMap::new();
        assert_eq!(PeriodicTimeSpec::from_metadata(&empty_meta), disabled);

        // Round-trip across representative masks.
        for &mask in &[0x1u32, 0x7F, 0x1FF, ALL_PERIODS_MASK, 0b10_0100_0001] {
            let spec = PeriodicTimeSpec::from_mask(mask);
            let (k, v) = spec.metadata_kv().expect("non-empty metadata");
            assert_eq!(k, "periodic_time_mask");
            let mut meta = HashMap::new();
            meta.insert(k.to_string(), v);
            assert_eq!(PeriodicTimeSpec::from_metadata(&meta), spec);
        }

        // Hex parsing, high-bit sanitization, and invalid value fallback.
        let mut hex_meta = HashMap::new();
        hex_meta.insert(METADATA_KEY.to_string(), "0x007f".to_string());
        assert_eq!(PeriodicTimeSpec::from_metadata(&hex_meta).mask(), 0x7F);

        let high_bits = PeriodicTimeSpec::from_mask(u32::MAX);
        assert_eq!(high_bits.mask(), ALL_PERIODS_MASK);
        assert_eq!(high_bits.dim(), 20);

        let mut bad_meta = HashMap::new();
        bad_meta.insert(METADATA_KEY.to_string(), "not-a-mask".to_string());
        assert_eq!(PeriodicTimeSpec::from_metadata(&bad_meta), disabled);

        // Exact stability & uniqueness of all 20 canonical feature names.
        let all = PeriodicTimeSpec::from_mask(ALL_PERIODS_MASK);
        let names = all.feature_names();
        assert_eq!(names.len(), all.dim());
        let expected = vec![
            "__pt_sin_1s",
            "__pt_cos_1s",
            "__pt_sin_10s",
            "__pt_cos_10s",
            "__pt_sin_1m",
            "__pt_cos_1m",
            "__pt_sin_5m",
            "__pt_cos_5m",
            "__pt_sin_15m",
            "__pt_cos_15m",
            "__pt_sin_1h",
            "__pt_cos_1h",
            "__pt_sin_4h",
            "__pt_cos_4h",
            "__pt_sin_8h",
            "__pt_cos_8h",
            "__pt_sin_24h",
            "__pt_cos_24h",
            "__pt_sin_7d",
            "__pt_cos_7d",
        ];
        assert_eq!(names, expected);
        assert_eq!(all.feature_name_strs(), expected);
        let unique: HashSet<&str> = names.iter().map(String::as_str).collect();
        assert_eq!(unique.len(), 20);

        // `--init-trunk` name-matching invariant: any feature name shared between two specs with
        // different active masks produces the exact same encoded value at any timestamp.
        let sparse = PeriodicTimeSpec::from_mask((1 << 5) | (1 << 8)); // 1h + 24h
        let sparse_names = sparse.feature_names();
        assert_eq!(
            sparse_names,
            vec!["__pt_sin_1h", "__pt_cos_1h", "__pt_sin_24h", "__pt_cos_24h"]
        );
        let ts = TS_2027_MS + 9_876_543;
        let mut all_out = [0.0f32; 20];
        let mut sparse_out = [0.0f32; 4];
        all.encode_into(ts, &mut all_out);
        sparse.encode_into(ts, &mut sparse_out);
        for (si, name) in sparse_names.iter().enumerate() {
            let ai = names
                .iter()
                .position(|n| n == name)
                .expect("shared feature must exist in full mask");
            assert_eq!(
                sparse_out[si], all_out[ai],
                "name-matched column {name} must encode identically across masks"
            );
        }
    }

    #[test]
    fn batch_encode_matches_single_tick_exact() {
        let spec = PeriodicTimeSpec::from_mask(0b11_0101_0101);
        let d = spec.dim();
        let timestamps = [
            0i64,
            -42,
            TS_2027_MS,
            TS_2027_MS + 123,
            TS_2027_MS + 99_999_999,
            i64::MAX,
        ];
        let mut batch_out = vec![f32::NAN; timestamps.len() * d];
        let written = spec.encode_batch_into(&timestamps, &mut batch_out);
        assert_eq!(written, timestamps.len() * d);

        let mut single_out = vec![0.0f32; d];
        for (i, &ts) in timestamps.iter().enumerate() {
            spec.encode_into(ts, &mut single_out);
            assert_eq!(
                &batch_out[i * d..(i + 1) * d],
                &single_out[..],
                "batch row {i} (ts={ts}) mismatch"
            );
        }

        // Disabled spec writes 0 elements cleanly without touching output.
        let disabled = PeriodicTimeSpec::disabled();
        assert_eq!(disabled.encode_batch_into(&timestamps, &mut []), 0);
    }

    #[test]
    fn latency_under_500ns_per_tick() {
        let spec = PeriodicTimeSpec::from_mask(ALL_PERIODS_MASK);
        let mut out = [0.0f32; 20];

        // Warmup.
        for i in 0..2_000i64 {
            spec.encode_into(TS_2027_MS + i * 37, &mut out);
            black_box(&out);
        }

        let iters = 100_000usize;
        let start = Instant::now();
        let mut ts = TS_2027_MS;
        for _ in 0..iters {
            spec.encode_into(black_box(ts), black_box(&mut out));
            ts = ts.wrapping_add(137);
        }
        let elapsed = start.elapsed();
        let ns_per_tick = elapsed.as_nanos() as f64 / (iters as f64);
        eprintln!(
            "periodic_time::encode_into (all 10 periods / 20 dims): {ns_per_tick:.1} ns/tick ({iters} ticks in {elapsed:?})"
        );
        assert!(
            ns_per_tick < 500.0,
            "expected < 500 ns/tick for all 10 periods, got {ns_per_tick:.1} ns/tick"
        );
    }
}
