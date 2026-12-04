//! Universal event tokens (Bitter-Lesson pilot, Phase A).
//!
//! One input path for every project. Each tape record becomes
//! `x = enc(features) + type_emb[stream_id] + ent_emb[bucket(tenant)] + dt9·W_dt + b_dt +
//! deq(emb_i8)·W_txt`. Hand features (day of week, pace, residuals, phrase lists) are eval
//! baselines only, never inputs. `watt-train` writes the matching tensors, and the formulas
//! here are the bit-exact contract:
//!
//! - `dt_s` = (ts_ms − the previous ts_ms of the same `tenant_id`) / 1000, ≥ 0; 0 at a
//!   tenant's first record ([`EventTokenizer`]).
//! - `dt9` = `[l, sin l, cos l, sin 2l, cos 2l, sin 4l, cos 4l, sin 8l, cos 8l]`, with
//!   `l = ln(1 + dt_s)` ([`dt_features`]).
//! - Entity bucket = `fnv1a_64(tenant_id.to_le_bytes()) % V_ent` ([`entity_bucket`]).
//! - A `stream_id ≥ V_type` contributes nothing.
//!
//! Safetensors keys (`[in, out]` like `enc.weight`): `event.type_emb [V_type,H]`,
//! `event.ent_emb [V_ent,H]` (absent when `V_ent = 0`, the entity term off), `event.dt.weight [9,H]`, `event.dt.bias [H]`, and optionally
//! `event.txt.weight [E,H]`. Metadata: `event_tokens="1"`, `event_v_type`, `event_v_ent`,
//! `event_txt_dim`, `event_dt_scales="4"`.

use std::collections::HashMap;

use crate::tape::TapeRecordRef;
use crate::text::fnv1a_64;

/// Width of the `dt` feature vector.
pub const EVENT_DT_FEATURES: usize = 9;
/// Largest derived entity vocabulary.
pub const MAX_ENTITY_VOCAB: usize = 4096;
/// Smallest derived entity vocabulary.
pub const MIN_ENTITY_VOCAB: usize = 16;

/// `dt9` features of a gap of `dt_s` seconds (see the module docs).
#[inline]
#[must_use]
pub fn dt_features(dt_s: f32) -> [f32; EVENT_DT_FEATURES] {
    let l = dt_s.max(0.0).ln_1p();
    let mut out = [0.0f32; EVENT_DT_FEATURES];
    out[0] = l;
    for (k, w) in [1.0f32, 2.0, 4.0, 8.0].into_iter().enumerate() {
        out[1 + 2 * k] = (l * w).sin();
        out[2 + 2 * k] = (l * w).cos();
    }
    out
}

/// Entity embedding row for `tenant_id`.
#[inline]
#[must_use]
pub const fn entity_bucket(tenant_id: u32, v_ent: usize) -> usize {
    if v_ent == 0 {
        return 0;
    }
    (fnv1a_64(&tenant_id.to_le_bytes()) % v_ent as u64) as usize
}

/// Derived entity vocabulary: `clamp(next_pow2(2 × distinct tenants), 16, 4096)`.
#[must_use]
pub fn derive_entity_vocab(distinct_tenants: usize) -> usize {
    distinct_tenants
        .saturating_mul(2)
        .next_power_of_two()
        .clamp(MIN_ENTITY_VOCAB, MAX_ENTITY_VOCAB)
}

/// One event's non-feature inputs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventInput<'a> {
    pub stream_id: u16,
    pub tenant_id: u32,
    pub dt_s: f32,
    /// Compact `int8` text embedding `(scale, q)` when the record carries one.
    pub emb_i8: Option<(f32, &'a [u8])>,
}

/// Learned event embeddings of a policy (all `[in, out]`, row-major).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EventEmbeddings {
    pub hidden: usize,
    pub v_type: usize,
    /// Entity vocabulary; `0` turns the entity term off. That is the default at depth 1, where
    /// the tenant (e.g. a conversation) is already the recurrence unit and per-tenant
    /// embeddings memorize. Entities pay off for higher Phase B levels that recur.
    pub v_ent: usize,
    /// Text embedding width (`0` = no text term).
    pub txt_dim: usize,
    /// `[v_type, hidden]`.
    pub type_emb: Vec<f32>,
    /// `[v_ent, hidden]`.
    pub ent_emb: Vec<f32>,
    /// `[9, hidden]`.
    pub dt_w: Vec<f32>,
    /// `[hidden]`.
    pub dt_b: Vec<f32>,
    /// `[txt_dim, hidden]` (empty when `txt_dim == 0`).
    pub txt_w: Vec<f32>,
}

impl EventEmbeddings {
    /// Check tensor sizes against the declared dims.
    ///
    /// # Errors
    /// A size mismatch, naming the tensor.
    pub fn validate(&self) -> Result<(), String> {
        let h = self.hidden;
        for (name, got, want) in [
            ("event.type_emb", self.type_emb.len(), self.v_type * h),
            ("event.ent_emb", self.ent_emb.len(), self.v_ent * h),
            ("event.dt.weight", self.dt_w.len(), EVENT_DT_FEATURES * h),
            ("event.dt.bias", self.dt_b.len(), h),
            ("event.txt.weight", self.txt_w.len(), self.txt_dim * h),
        ] {
            if got != want {
                return Err(format!("{name}: {got} values, expected {want}"));
            }
        }
        if self.v_type == 0 {
            return Err("event type vocabulary must be non-empty".into());
        }
        Ok(())
    }

    /// Add the event terms for `ev` into `x[..hidden]` (`0` allocations).
    #[inline]
    pub fn add_into(&self, x: &mut [f32], ev: &EventInput<'_>) {
        let h = self.hidden;
        let x = &mut x[..h];
        let sid = usize::from(ev.stream_id);
        if sid < self.v_type {
            for (xi, e) in x.iter_mut().zip(&self.type_emb[sid * h..(sid + 1) * h]) {
                *xi += *e;
            }
        }
        if self.v_ent > 0 {
            let b = entity_bucket(ev.tenant_id, self.v_ent);
            for (xi, e) in x.iter_mut().zip(&self.ent_emb[b * h..(b + 1) * h]) {
                *xi += *e;
            }
        }
        let dt = dt_features(ev.dt_s);
        for (xi, bias) in x.iter_mut().zip(&self.dt_b) {
            *xi += *bias;
        }
        for (i, &f) in dt.iter().enumerate() {
            for (xi, w) in x.iter_mut().zip(&self.dt_w[i * h..(i + 1) * h]) {
                *xi += f * *w;
            }
        }
        if self.txt_dim > 0 {
            if let Some((scale, q)) = ev.emb_i8 {
                for (i, &qb) in q.iter().take(self.txt_dim).enumerate() {
                    let f = f32::from(qb as i8) * scale;
                    for (xi, w) in x.iter_mut().zip(&self.txt_w[i * h..(i + 1) * h]) {
                        *xi += f * *w;
                    }
                }
            }
        }
    }
}

/// Turns tape records into [`EventInput`]s, tracking each tenant's previous timestamp.
/// The map is bounded: when it reaches `max_tenants` it is cleared (gaps then restart at 0).
#[derive(Debug, Clone)]
pub struct EventTokenizer {
    last_ts_ms: HashMap<u32, i64>,
    max_tenants: usize,
}

impl Default for EventTokenizer {
    fn default() -> Self {
        Self::new(1 << 16)
    }
}

impl EventTokenizer {
    #[must_use]
    pub fn new(max_tenants: usize) -> Self {
        Self {
            last_ts_ms: HashMap::with_capacity(max_tenants.min(1024)),
            max_tenants: max_tenants.max(1),
        }
    }

    /// The event inputs of `rec` (updates the tenant's last timestamp).
    pub fn input<'a>(&mut self, rec: &TapeRecordRef<'a>) -> EventInput<'a> {
        if self.last_ts_ms.len() >= self.max_tenants
            && !self.last_ts_ms.contains_key(&rec.tenant_id)
        {
            self.last_ts_ms.clear();
        }
        let prev = self.last_ts_ms.insert(rec.tenant_id, rec.ts_ms);
        let dt_s = prev.map_or(0.0, |p| {
            (rec.ts_ms.saturating_sub(p)).max(0) as f32 / 1000.0
        });
        EventInput {
            stream_id: rec.stream_id,
            tenant_id: rec.tenant_id,
            dt_s,
            emb_i8: rec.emb_i8_raw(),
        }
    }

    /// Forget all tenants (e.g. between replay passes).
    pub fn reset(&mut self) {
        self.last_ts_ms.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dt_features_match_the_contract() {
        let f = dt_features(0.0);
        assert_eq!(f[0], 0.0);
        assert_eq!(f[2], 1.0, "cos(0)");
        let l = 59.0f32.ln_1p();
        let g = dt_features(59.0);
        assert_eq!(g[0], l);
        assert_eq!(g[7], (l * 8.0).sin());
        assert_eq!(
            dt_features(-5.0),
            dt_features(0.0),
            "negative gaps clamp to 0"
        );
    }

    #[test]
    fn vocab_and_buckets_are_derived_deterministically() {
        assert_eq!(derive_entity_vocab(0), 16);
        assert_eq!(derive_entity_vocab(300), 1024);
        assert_eq!(derive_entity_vocab(1_000_000), 4096);
        assert_eq!(entity_bucket(7, 1024), entity_bucket(7, 1024));
        assert!(entity_bucket(7, 1024) < 1024);
    }

    #[test]
    fn add_into_sums_all_terms_and_skips_unknown_types() {
        let h = 2;
        let e = EventEmbeddings {
            hidden: h,
            v_type: 2,
            v_ent: 16,
            txt_dim: 1,
            type_emb: vec![1.0, 1.0, 2.0, 2.0],
            ent_emb: vec![0.5; 16 * h],
            dt_w: vec![0.0; EVENT_DT_FEATURES * h],
            dt_b: vec![0.25, 0.25],
            txt_w: vec![1.0, -1.0],
        };
        e.validate().unwrap();
        let mut x = [0.0f32; 2];
        let q = [10u8];
        e.add_into(
            &mut x,
            &EventInput {
                stream_id: 1,
                tenant_id: 3,
                dt_s: 0.0,
                emb_i8: Some((0.1, &q)),
            },
        );
        assert!((x[0] - (2.0 + 0.5 + 0.25 + 1.0)).abs() < 1e-6, "{x:?}");
        assert!((x[1] - (2.0 + 0.5 + 0.25 - 1.0)).abs() < 1e-6, "{x:?}");
        let mut y = [0.0f32; 2];
        e.add_into(
            &mut y,
            &EventInput {
                stream_id: 9,
                tenant_id: 3,
                dt_s: 0.0,
                emb_i8: None,
            },
        );
        assert!(
            (y[0] - 0.75).abs() < 1e-6,
            "unknown stream adds no type term"
        );
    }
}
