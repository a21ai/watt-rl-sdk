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
        if obs.len() < self.obs_dim {
            return;
        }
        self.samples += 1;
        let inv_n = 1.0 / (self.samples as f64);
        for (i, &v) in obs.iter().enumerate().take(self.obs_dim) {
            if !v.is_finite() {
                continue;
            }
            if v.abs() > 1e-9 {
                self.nonzero[i] += 1;
            }
            let x = f64::from(v);
            let delta = x - self.mean[i];
            self.mean[i] += delta * inv_n;
            let delta2 = x - self.mean[i];
            self.m2[i] += delta * delta2;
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
    /// Index of the worst/first offending slot (`u32::MAX` when clean).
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
        Self {
            fingerprint,
            alpha: 2.0 / 257.0,
            sigma_threshold: 5.0,
            min_samples: 32,
            samples: 0,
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
        self.live_mean.fill(0.0);
        self.live_nonzero_rate.fill(0.0);
        self.live_nan_seen.fill(0);
    }

    /// Ingest one live observation vector and return the updated [`DriftReport`] (`0` allocs).
    #[inline]
    pub fn observe(&mut self, obs: &[f32]) -> DriftReport {
        let d = self.fingerprint.obs_dim.min(obs.len());
        let first = self.samples == 0;
        let a = self.alpha;
        let inv_a = 1.0 - a;

        for (i, &v) in obs.iter().enumerate().take(d) {
            if !v.is_finite() {
                self.live_nan_seen[i] = 1;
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
        self.samples += 1;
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

        for (i, train) in self.fingerprint.slots.iter().enumerate() {
            let mut tripped = false;
            if self.live_nan_seen[i] != 0 {
                rep.nan_or_inf_slots += 1;
                tripped = true;
                if rep.worst_slot == u32::MAX {
                    rep.worst_slot = i as u32;
                }
            } else if check_dist {
                let live_nz = self.live_nonzero_rate[i];
                if train.nonzero_rate > 0.05 && live_nz == 0.0 {
                    rep.dropout_slots += 1;
                    tripped = true;
                } else if train.nonzero_rate == 0.0 && live_nz > 0.05 {
                    rep.unexpected_active_slots += 1;
                    tripped = true;
                }
                let denom = if train.std > 1e-6 { train.std } else { 1e-6 };
                let z = (self.live_mean[i] - train.mean).abs() / denom;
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
