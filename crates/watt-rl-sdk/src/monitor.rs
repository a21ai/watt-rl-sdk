//! Structural production reliability invariants (`v0.7.3`):
//!
//! 1. [`ObsFingerprint`] & [`ObsMonitor`]: per-feature training distribution fingerprint
//!    (`[mean, std, nonzero_rate]`) and zero-alloc live rolling drift alarm catching silent
//!    upstream dropouts (`train > 5% -> live == 0%`), unexpected activations (`train == 0% ->
//!    live > 5%`), `> 5σ` distribution shift, and `NaN`/`Inf` emissions.
//! 2. [`RewardJoinMonitor`]: lock-free `0`-alloc delayed-reward join rate tracker exposing
//!    `decisions_logged`, `rewards_joined`, `joined_rate`, and `is_stalled(min_rate, min_decisions)`
//!    so services immediately detect silent feedback-loop stalls.
//!
//! Strictly zero external dependencies, `#![forbid(unsafe_code)]`, and `0` heap allocations
//! on all live observation/monitoring hot paths.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::tape::{RecordKind, TapeError, Wt02ShardReader};

/// 4-byte binary magic header for serialized [`ObsFingerprint`] blobs (`"WFP1"`).
pub const OBS_FINGERPRINT_MAGIC: [u8; 4] = *b"WFP1";
const OBS_FINGERPRINT_HEADER_BYTES: usize = 26;

/// Per-feature training distribution summary (`[mean, std, nonzero_rate]`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SlotStats {
    pub mean: f32,
    pub std: f32,
    pub nonzero_rate: f32,
}

/// Compact per-slot observation distribution fingerprint computed over training `WT02` shards.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ObsFingerprint {
    pub obs_dim: usize,
    pub schema_hash: u64,
    pub samples: u64,
    pub slots: Vec<SlotStats>,
}

impl ObsFingerprint {
    /// Compute an [`ObsFingerprint`] directly over one or more framed `WTS1` (`WT02`) shards,
    /// optionally filtering by `stream_id` and `schema_hash`.
    pub fn from_wt02_shards<'a, I>(
        obs_dim: usize,
        stream_id: Option<u16>,
        schema_hash: Option<u64>,
        shards: I,
    ) -> Result<Self, TapeError>
    where
        I: IntoIterator<Item = &'a [u8]>,
    {
        let mut builder = ObsFingerprintBuilder::new(obs_dim, schema_hash.unwrap_or(0));
        let mut obs_buf = vec![0.0f32; obs_dim];
        for shard in shards {
            let mut reader = Wt02ShardReader::new(shard)?;
            while let Some(res) = reader.next_record() {
                let rec = res?;
                if rec.kind != RecordKind::Decision && rec.kind != RecordKind::Event {
                    continue;
                }
                if let Some(sid) = stream_id {
                    if rec.stream_id != sid {
                        continue;
                    }
                }
                if let Some(sh) = schema_hash {
                    if rec.schema_hash() != 0 && rec.schema_hash() != sh {
                        continue;
                    }
                }
                if rec.num_features() != obs_dim {
                    continue;
                }
                rec.copy_features_into(&mut obs_buf);
                builder.push(&obs_buf);
            }
        }
        Ok(builder.finish())
    }

    /// Serialize to compact little-endian binary (`WFP1` + 12 bytes per slot).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let total = OBS_FINGERPRINT_HEADER_BYTES + self.slots.len() * 12;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&OBS_FINGERPRINT_MAGIC);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&(self.obs_dim as u32).to_le_bytes());
        out.extend_from_slice(&self.schema_hash.to_le_bytes());
        out.extend_from_slice(&self.samples.to_le_bytes());
        for s in &self.slots {
            out.extend_from_slice(&s.mean.to_le_bytes());
            out.extend_from_slice(&s.std.to_le_bytes());
            out.extend_from_slice(&s.nonzero_rate.to_le_bytes());
        }
        out
    }

    /// Deserialize from compact `WFP1` binary bytes.
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < OBS_FINGERPRINT_HEADER_BYTES || bytes[0..4] != OBS_FINGERPRINT_MAGIC {
            return None;
        }
        let ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if ver != 1 {
            return None;
        }
        let obs_dim = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]) as usize;
        let schema_hash = u64::from_le_bytes([
            bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17],
        ]);
        let samples = u64::from_le_bytes([
            bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25],
        ]);
        let need = OBS_FINGERPRINT_HEADER_BYTES + obs_dim * 12;
        if bytes.len() < need {
            return None;
        }
        let mut slots = Vec::with_capacity(obs_dim);
        let data = &bytes[OBS_FINGERPRINT_HEADER_BYTES..need];
        for chunk in data.as_chunks::<12>().0 {
            slots.push(SlotStats {
                mean: f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                std: f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                nonzero_rate: f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]),
            });
        }
        Some(Self {
            obs_dim,
            schema_hash,
            samples,
            slots,
        })
    }
}

/// Incremental numerically stable Welford accumulator for building an [`ObsFingerprint`]
/// (`0` heap allocations per [`Self::push`]).
#[derive(Debug, Clone)]
pub struct ObsFingerprintBuilder {
    obs_dim: usize,
    schema_hash: u64,
    samples: u64,
    mean: Vec<f64>,
    m2: Vec<f64>,
    nonzero: Vec<u64>,
}

impl ObsFingerprintBuilder {
    #[must_use]
    pub fn new(obs_dim: usize, schema_hash: u64) -> Self {
        Self {
            obs_dim,
            schema_hash,
            samples: 0,
            mean: vec![0.0; obs_dim],
            m2: vec![0.0; obs_dim],
            nonzero: vec![0; obs_dim],
        }
    }

    /// Accumulate one observation slice (`0` heap allocations).
    #[inline]
    pub fn push(&mut self, obs: &[f32]) {
        let d = self.obs_dim;
        if obs.len() < d {
            return;
        }
        self.samples += 1;
        let inv_n = 1.0 / (self.samples as f64);
        let obs = &obs[..d];
        let mean = &mut self.mean[..d];
        let m2 = &mut self.m2[..d];
        let nonzero = &mut self.nonzero[..d];

        if obs.iter().all(|v| v.is_finite()) {
            // Branchless fast path (99.999% of training observations): zero bounds checks,
            // auto-vectorizable FMA Welford update.
            for (((&v, m), s2), nz) in obs
                .iter()
                .zip(mean.iter_mut())
                .zip(m2.iter_mut())
                .zip(nonzero.iter_mut())
            {
                *nz += u64::from(v.abs() > 1e-9);
                let x = f64::from(v);
                let delta = x - *m;
                let new_m = delta.mul_add(inv_n, *m);
                *m = new_m;
                *s2 = delta.mul_add(x - new_m, *s2);
            }
        } else {
            for (((&v, m), s2), nz) in obs
                .iter()
                .zip(mean.iter_mut())
                .zip(m2.iter_mut())
                .zip(nonzero.iter_mut())
            {
                if !v.is_finite() {
                    continue;
                }
                *nz += u64::from(v.abs() > 1e-9);
                let x = f64::from(v);
                let delta = x - *m;
                let new_m = delta.mul_add(inv_n, *m);
                *m = new_m;
                *s2 = delta.mul_add(x - new_m, *s2);
            }
        }
    }

    /// Finalize into a compact [`ObsFingerprint`].
    #[must_use]
    pub fn finish(self) -> ObsFingerprint {
        let n = self.samples.max(1) as f64;
        let denom = if self.samples > 1 {
            (self.samples - 1) as f64
        } else {
            1.0
        };
        let mut slots = Vec::with_capacity(self.obs_dim);
        for i in 0..self.obs_dim {
            let var = (self.m2[i] / denom).max(0.0);
            slots.push(SlotStats {
                mean: self.mean[i] as f32,
                std: var.sqrt() as f32,
                nonzero_rate: (self.nonzero[i] as f64 / n) as f32,
            });
        }
        ObsFingerprint {
            obs_dim: self.obs_dim,
            schema_hash: self.schema_hash,
            samples: self.samples,
            slots,
        }
    }
}

#[cfg(feature = "serde")]
mod serde_worst_slot {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(val: &u32, s: S) -> Result<S::Ok, S::Error> {
        if *val == u32::MAX {
            s.serialize_none()
        } else {
            s.serialize_some(val)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
        Ok(Option::<u32>::deserialize(d)?.unwrap_or(u32::MAX))
    }
}

/// Live feature-drift alarm report emitted by [`ObsMonitor`] (`0` allocations, `Copy`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DriftReport {
    pub samples_observed: u64,
    /// Slots that emitted `NaN` or `±Inf` (fires immediately on step 1).
    pub nan_or_inf_slots: u32,
    /// Slots where `train nonzero_rate > 0.05` but live rolling `nonzero_rate == 0.0` (upstream dropout).
    pub dropout_slots: u32,
    /// Slots where `train nonzero_rate == 0.0` but live rolling `nonzero_rate > 0.05`.
    pub unexpected_active_slots: u32,
    /// Slots whose live rolling mean drifted `> sigma_threshold` (default `5.0σ`) from training `[mean, std]`.
    pub sigma_drift_slots: u32,
    /// Worst `|live_mean - train_mean| / train_std` across all slots.
    pub max_z_score: f32,
    /// Index of the worst/first offending slot (`u32::MAX` when clean; serializes as `null` under `serde`).
    #[cfg_attr(feature = "serde", serde(with = "serde_worst_slot"))]
    pub worst_slot: u32,
    /// Bitmask of tripped slots for indices `< 64`.
    pub tripped_mask: u64,
}

impl Default for DriftReport {
    fn default() -> Self {
        Self {
            samples_observed: 0,
            nan_or_inf_slots: 0,
            dropout_slots: 0,
            unexpected_active_slots: 0,
            sigma_drift_slots: 0,
            max_z_score: 0.0,
            worst_slot: u32::MAX,
            tripped_mask: 0,
        }
    }
}

impl DriftReport {
    #[inline]
    #[must_use]
    pub const fn is_clean(&self) -> bool {
        self.nan_or_inf_slots == 0
            && self.dropout_slots == 0
            && self.unexpected_active_slots == 0
            && self.sigma_drift_slots == 0
    }

    #[inline]
    #[must_use]
    pub const fn has_alarm(&self) -> bool {
        !self.is_clean()
    }
}

/// Zero-allocation rolling live observation drift monitor attached to `VerifiedEngine::step`.
///
/// Tracks an exponential moving average of each feature slot's mean and non-zero rate
/// (default equivalent window = 256 steps) and compares against the training [`ObsFingerprint`].
#[derive(Debug, Clone)]
pub struct ObsMonitor {
    fingerprint: ObsFingerprint,
    alpha: f32,
    sigma_threshold: f32,
    min_samples: u64,
    samples: u64,
    has_any_nan: bool,
    /// Precomputed pure-`f32` SoA training stats for fused branchless SIMD live drift checks.
    train_mean: Vec<f32>,
    train_inv_std: Vec<f32>,
    /// Dropout threshold (`0.0` when `train_nz > 0.05`, else `-1.0` so `live_nz <= min` never trips).
    train_nz_min: Vec<f32>,
    /// Unexpected-active threshold (`0.05` when `train_nz == 0.0`, else `2.0` so `live_nz > max` never trips).
    train_nz_max: Vec<f32>,
    live_mean: Vec<f32>,
    live_nonzero_rate: Vec<f32>,
    live_nan_seen: Vec<u8>,
}

impl ObsMonitor {
    /// Create a monitor with a 256-step EMA window, `5.0σ` drift threshold, and `32`-sample
    /// minimum warmup before dropout/sigma alarms fire (`NaN`/`Inf` always fires immediately).
    #[must_use]
    pub fn new(fingerprint: ObsFingerprint) -> Self {
        let d = fingerprint.obs_dim;
        let mut train_mean = Vec::with_capacity(d);
        let mut train_inv_std = Vec::with_capacity(d);
        let mut train_nz_min = Vec::with_capacity(d);
        let mut train_nz_max = Vec::with_capacity(d);
        for s in &fingerprint.slots {
            train_mean.push(s.mean);
            let denom = if s.std > 1e-6 { s.std } else { 1e-6 };
            train_inv_std.push(1.0 / denom);
            if s.nonzero_rate > 0.05 {
                train_nz_min.push(0.0);
                train_nz_max.push(2.0);
            } else if s.nonzero_rate == 0.0 {
                train_nz_min.push(-1.0);
                train_nz_max.push(0.05);
            } else {
                train_nz_min.push(-1.0);
                train_nz_max.push(2.0);
            }
        }
        Self {
            fingerprint,
            alpha: 2.0 / 257.0,
            sigma_threshold: 5.0,
            min_samples: 32,
            samples: 0,
            has_any_nan: false,
            train_mean,
            train_inv_std,
            train_nz_min,
            train_nz_max,
            live_mean: vec![0.0; d],
            live_nonzero_rate: vec![0.0; d],
            live_nan_seen: vec![0; d],
        }
    }

    /// Override the EMA window length in steps (e.g. `256` → `alpha = 2 / (256 + 1)`).
    #[inline]
    #[must_use]
    pub fn with_window_steps(mut self, window_steps: usize) -> Self {
        let w = window_steps.max(1) as f32;
        self.alpha = 2.0 / (w + 1.0);
        self
    }

    /// Override the sigma drift threshold (default `5.0`).
    #[inline]
    #[must_use]
    pub fn with_sigma_threshold(mut self, sigma: f32) -> Self {
        self.sigma_threshold = sigma.max(0.5);
        self
    }

    /// Override minimum live samples required before dropout/sigma alarms fire (default `32`).
    #[inline]
    #[must_use]
    pub const fn with_min_samples(mut self, min_samples: u64) -> Self {
        self.min_samples = min_samples;
        self
    }

    /// Reset rolling live statistics (`0` allocations).
    #[inline]
    pub fn reset(&mut self) {
        self.samples = 0;
        self.has_any_nan = false;
        self.live_mean.fill(0.0);
        self.live_nonzero_rate.fill(0.0);
        self.live_nan_seen.fill(0);
    }

    /// Ingest one live observation vector and return the updated [`DriftReport`] (`0` allocs).
    #[inline]
    pub fn observe(&mut self, obs: &[f32]) -> DriftReport {
        let obs_dim = self.fingerprint.obs_dim;
        let d = obs_dim.min(obs.len());
        let first = self.samples == 0;
        let a = self.alpha;
        let inv_a = 1.0 - a;
        self.samples += 1;

        // Fused single-pass pure-f32 auto-vectorizable fast path: full-width obs, warmed up, no prior NaNs.
        if d == obs_dim && !first && !self.has_any_nan && self.samples >= self.min_samples {
            let obs_s = &obs[..d];
            if obs_s.iter().all(|v| v.is_finite()) {
                let sigma_th = self.sigma_threshold;
                let lm = &mut self.live_mean[..d];
                let lnz = &mut self.live_nonzero_rate[..d];
                let tm = &self.train_mean[..d];
                let tinv = &self.train_inv_std[..d];
                let nmin = &self.train_nz_min[..d];
                let nmax = &self.train_nz_max[..d];

                let mut max_z = 0.0f32;
                let mut any_alarm = 0u32;
                for i in 0..d {
                    let v = obs_s[i];
                    let nz = if v.abs() > 1e-9 { 1.0f32 } else { 0.0f32 };
                    let new_m = a.mul_add(v, inv_a * lm[i]);
                    let new_nz = a.mul_add(nz, inv_a * lnz[i]);
                    lm[i] = new_m;
                    lnz[i] = new_nz;

                    let z = (new_m - tm[i]).abs() * tinv[i];
                    max_z = max_z.max(z);
                    let bad = (z > sigma_th) | (new_nz <= nmin[i]) | (new_nz > nmax[i]);
                    any_alarm |= u32::from(bad);
                }

                if any_alarm == 0 {
                    return DriftReport {
                        samples_observed: self.samples,
                        max_z_score: max_z,
                        ..DriftReport::default()
                    };
                }
                return self.report();
            }
        }

        // General path (first sample, truncated obs, or prior NaNs already recorded).
        for (i, &v) in obs.iter().enumerate().take(d) {
            if !v.is_finite() {
                self.live_nan_seen[i] = 1;
                self.has_any_nan = true;
                continue;
            }
            let nz = if v.abs() > 1e-9 { 1.0f32 } else { 0.0f32 };
            if first {
                self.live_mean[i] = v;
                self.live_nonzero_rate[i] = nz;
            } else {
                self.live_mean[i] = a.mul_add(v, inv_a * self.live_mean[i]);
                self.live_nonzero_rate[i] = a.mul_add(nz, inv_a * self.live_nonzero_rate[i]);
            }
        }
        self.report()
    }

    /// Compute the current [`DriftReport`] without mutating state (`0` allocations).
    #[inline]
    #[must_use]
    pub fn report(&self) -> DriftReport {
        let mut rep = DriftReport {
            samples_observed: self.samples,
            ..DriftReport::default()
        };
        let check_dist = self.samples >= self.min_samples;
        let sigma_th = self.sigma_threshold;
        let d = self.train_mean.len();

        for i in 0..d {
            let mut tripped = false;
            if self.live_nan_seen[i] != 0 {
                rep.nan_or_inf_slots += 1;
                tripped = true;
                if rep.worst_slot == u32::MAX {
                    rep.worst_slot = i as u32;
                }
            } else if check_dist {
                let live_nz = self.live_nonzero_rate[i];
                if live_nz <= self.train_nz_min[i] {
                    rep.dropout_slots += 1;
                    tripped = true;
                } else if live_nz > self.train_nz_max[i] {
                    rep.unexpected_active_slots += 1;
                    tripped = true;
                }
                let z = (self.live_mean[i] - self.train_mean[i]).abs() * self.train_inv_std[i];
                if z > rep.max_z_score {
                    rep.max_z_score = z;
                    if z > sigma_th {
                        rep.worst_slot = i as u32;
                    }
                }
                if z > sigma_th {
                    rep.sigma_drift_slots += 1;
                    tripped = true;
                }
            }
            if tripped {
                if i < 64 {
                    rep.tripped_mask |= 1u64 << i;
                }
                if rep.worst_slot == u32::MAX {
                    rep.worst_slot = i as u32;
                }
            }
        }
        rep
    }

    #[inline]
    #[must_use]
    pub fn fingerprint(&self) -> &ObsFingerprint {
        &self.fingerprint
    }

    /// Fused single-pass `observe` + `top_drivers` (`0` allocations): updates live EMA stats,
    /// computes the top-5 `(slot, value, signed_z_score)` drivers in the same loop over `obs`,
    /// and returns `(DriftReport, top_drivers)`.
    #[inline]
    #[must_use]
    pub fn observe_with_drivers(&mut self, obs: &[f32]) -> (DriftReport, [(u16, f32, f32); 5]) {
        self.samples = self.samples.saturating_add(1);
        let first = self.samples == 1;
        let a = self.alpha;
        let inv_a = 1.0 - a;
        let obs_dim = self.train_mean.len();
        let d = obs_dim.min(obs.len());
        let mut top = [(u16::MAX, 0.0f32, 0.0f32); 5];
        let mut top_abs = [-1.0f32; 5];

        // Fused single-pass healthy fast path: full-width obs, warmed up, no prior NaNs.
        // Computes EMA, drift alarms, and top-5 drivers in ONE loop and skips `self.report()`
        // completely when no alarm trips.
        if d == obs_dim
            && d <= u16::MAX as usize
            && !first
            && !self.has_any_nan
            && self.samples >= self.min_samples
        {
            let obs_s = &obs[..d];
            if obs_s.iter().all(|v| v.is_finite()) {
                let sigma_th = self.sigma_threshold;
                let lm = &mut self.live_mean[..d];
                let lnz = &mut self.live_nonzero_rate[..d];
                let tm = &self.train_mean[..d];
                let tinv = &self.train_inv_std[..d];
                let nmin = &self.train_nz_min[..d];
                let nmax = &self.train_nz_max[..d];

                let mut max_z = 0.0f32;
                let mut any_alarm = 0u32;
                for i in 0..d {
                    let v = obs_s[i];
                    let nz = if v.abs() > 1e-12 { 1.0f32 } else { 0.0f32 };
                    let new_m = a.mul_add(v, inv_a * lm[i]);
                    let new_nz = a.mul_add(nz, inv_a * lnz[i]);
                    lm[i] = new_m;
                    lnz[i] = new_nz;

                    let mean_i = tm[i];
                    let inv_std_i = tinv[i];
                    let drift_z = (new_m - mean_i).abs() * inv_std_i;
                    max_z = max_z.max(drift_z);
                    let bad =
                        (drift_z > sigma_th) | (new_nz <= nmin[i]) | (new_nz > nmax[i]);
                    any_alarm |= u32::from(bad);

                    let z = (v - mean_i) * inv_std_i;
                    let az = z.abs();
                    if az > top_abs[4] {
                        let mut pos = 4usize;
                        while pos > 0 && az > top_abs[pos - 1] {
                            top_abs[pos] = top_abs[pos - 1];
                            top[pos] = top[pos - 1];
                            pos -= 1;
                        }
                        top_abs[pos] = az;
                        top[pos] = (i as u16, v, z);
                    }
                }

                if any_alarm == 0 {
                    return (
                        DriftReport {
                            samples_observed: self.samples,
                            max_z_score: max_z,
                            ..DriftReport::default()
                        },
                        top,
                    );
                }
                return (self.report(), top);
            }
        }

        for (i, &v) in obs.iter().enumerate().take(d) {
            if !v.is_finite() {
                self.live_nan_seen[i] = 1;
                self.has_any_nan = true;
                continue;
            }
            let nz = if v.abs() > 1e-12 { 1.0f32 } else { 0.0f32 };
            if first {
                self.live_mean[i] = v;
                self.live_nonzero_rate[i] = nz;
            } else {
                self.live_mean[i] = a.mul_add(v, inv_a * self.live_mean[i]);
                self.live_nonzero_rate[i] = a.mul_add(nz, inv_a * self.live_nonzero_rate[i]);
            }
            if i < u16::MAX as usize {
                let z = (v - self.train_mean[i]) * self.train_inv_std[i];
                let az = z.abs();
                if az > top_abs[4] {
                    let mut pos = 4usize;
                    while pos > 0 && az > top_abs[pos - 1] {
                        top_abs[pos] = top_abs[pos - 1];
                        top[pos] = top[pos - 1];
                        pos -= 1;
                    }
                    top_abs[pos] = az;
                    top[pos] = (i as u16, v, z);
                }
            }
        }
        (self.report(), top)
    }

    /// Compute the top-5 feature drivers `(slot, value, signed_z_score)` ranked by `|z_score|`
    /// descending in `O(D)` directly from precomputed `(train_mean, train_inv_std)` (`0` allocs).
    #[inline]
    #[must_use]
    pub fn top_drivers(&self, obs: &[f32]) -> [(u16, f32, f32); 5] {
        let mut top = [(u16::MAX, 0.0f32, 0.0f32); 5];
        let mut top_abs = [-1.0f32; 5];
        let d = self.train_mean.len().min(obs.len()).min(u16::MAX as usize);
        for (i, &v) in obs.iter().enumerate().take(d) {
            if !v.is_finite() {
                continue;
            }
            let z = (v - self.train_mean[i]) * self.train_inv_std[i];
            let az = z.abs();
            if az > top_abs[4] {
                let mut pos = 4usize;
                while pos > 0 && az > top_abs[pos - 1] {
                    top_abs[pos] = top_abs[pos - 1];
                    top[pos] = top[pos - 1];
                    pos -= 1;
                }
                top_abs[pos] = az;
                top[pos] = (i as u16, v, z);
            }
        }
        top
    }
}

/// Snapshot of delayed-reward feedback-loop health returned by [`RewardJoinMonitor::report`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RewardJoinReport {
    pub decisions_logged: u64,
    pub rewards_joined: u64,
    /// `rewards_joined / decisions_logged` clamped to `[0.0, 1.0]` (`0.0` if no decisions).
    pub joined_rate: f32,
}

impl RewardJoinReport {
    /// Returns `true` when at least `min_decisions` have been logged AND `joined_rate < min_rate`
    /// (indicating delayed rewards stopped arriving / feedback loop stalled).
    #[inline]
    #[must_use]
    pub fn is_stalled(&self, min_rate: f32, min_decisions: u64) -> bool {
        self.decisions_logged >= min_decisions && self.joined_rate < min_rate
    }
}

/// Lock-free, zero-allocation monitor tracking delayed-reward join health for `/metrics` alerts.
#[derive(Debug, Default)]
pub struct RewardJoinMonitor {
    decisions_logged: AtomicU64,
    rewards_joined: AtomicU64,
}

impl RewardJoinMonitor {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            decisions_logged: AtomicU64::new(0),
            rewards_joined: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn record_decision(&self) {
        self.decisions_logged.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_decisions(&self, n: u64) {
        self.decisions_logged.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_reward_joined(&self) {
        self.rewards_joined.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn record_rewards_joined(&self, n: u64) {
        self.rewards_joined.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub fn reset(&self) {
        self.decisions_logged.store(0, Ordering::Relaxed);
        self.rewards_joined.store(0, Ordering::Relaxed);
    }

    /// Snapshot current join counts and rate (`0` heap allocations).
    #[inline]
    #[must_use]
    pub fn report(&self) -> RewardJoinReport {
        let decisions = self.decisions_logged.load(Ordering::Relaxed);
        let joined = self.rewards_joined.load(Ordering::Relaxed);
        let rate = if decisions == 0 {
            0.0
        } else {
            ((joined as f64) / (decisions as f64)).clamp(0.0, 1.0) as f32
        };
        RewardJoinReport {
            decisions_logged: decisions,
            rewards_joined: joined,
            joined_rate: rate,
        }
    }

    /// Convenience check for `/healthz` or `/metrics` stall alarms (`0` heap allocations).
    #[inline]
    #[must_use]
    pub fn is_stalled(&self, min_rate: f32, min_decisions: u64) -> bool {
        self.report().is_stalled(min_rate, min_decisions)
    }
}
