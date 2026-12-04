//! The one event-stepping path, shared by live serving (`watt_client::RuntimeEngine`) and the
//! lockbox Evaluator ([`score_lockbox`]), so eval scores exactly what production runs.
//!
//! - One recurrent state per entity (`tenant_id`; all streams of an entity share it), bounded:
//!   past `max_entities` the least recently seen entity's slot is reset and reused.
//! - `dt` is the gap to the entity's previous event ([`crate::events`]); event-token terms are
//!   added when the checkpoint has them ([`RuntimePolicy::step_event`]).
//! - Outputs are per-head probabilities of class 1 ([`crate::eval::binary_prob`]).

use std::collections::HashMap;

use crate::eval::{binary_prob, CapabilityLockboxScore};
use crate::events::EventInput;
use crate::policy::PolicyError;
use crate::project::{EventRecord, HeadSpec};
use crate::runtime::{ComputeBudget, RuntimePolicy, RuntimeState};
use crate::tape::TapeRecordRef;

/// Default entity bound of an [`EventEngine`].
pub const DEFAULT_MAX_ENTITIES: usize = 1 << 16;

/// Steps a champion over events, one recurrent state per entity.
pub struct EventEngine {
    policy: RuntimePolicy,
    budget: ComputeBudget,
    max_entities: usize,
    slots: HashMap<u32, usize>,
    states: Vec<RuntimeState>,
    tenants: Vec<u32>,
    last_ts: Vec<i64>,
    obs: Vec<f32>,
    emb: Vec<u8>,
    scratch: Vec<f32>,
    probs: Vec<f32>,
}

impl EventEngine {
    #[must_use]
    pub fn new(policy: RuntimePolicy, budget: ComputeBudget, max_entities: usize) -> Self {
        let width = (0..policy.num_heads())
            .filter_map(|h| policy.head_output_dim(h))
            .max()
            .unwrap_or(1)
            .max(policy.output_dim())
            .max(1);
        Self {
            obs: vec![0.0; policy.input_dim()],
            probs: vec![f32::NAN; policy.num_heads().max(1)],
            scratch: vec![0.0; width],
            policy,
            budget,
            max_entities: max_entities.max(1),
            slots: HashMap::new(),
            states: Vec::new(),
            tenants: Vec::new(),
            last_ts: Vec::new(),
            emb: Vec::new(),
        }
    }

    /// Parse and verify a champion checkpoint ([`RuntimePolicy::from_bytes_verified`]).
    ///
    /// # Errors
    /// A bad checkpoint, schema hash or input width.
    pub fn from_bytes(
        bytes: &[u8],
        schema_hash: u64,
        obs_dim: usize,
        budget: ComputeBudget,
    ) -> Result<Self, PolicyError> {
        let (policy, _) = RuntimePolicy::from_bytes_verified(bytes, schema_hash, obs_dim, false)?;
        Ok(Self::new(policy, budget, DEFAULT_MAX_ENTITIES))
    }

    /// Trunk ticks per event for a MinGRU champion whose loop count lives in its champion
    /// manifest rather than the checkpoint (WRL6, e.g. Gen 7's `loops: 2`). No-op for other
    /// architectures.
    #[must_use]
    pub fn with_loops(mut self, loops: Option<u8>) -> Self {
        if let (RuntimePolicy::MultiHead(p), Some(n)) = (&mut self.policy, loops) {
            p.loops = n.max(1);
        }
        self
    }

    #[must_use]
    pub const fn policy(&self) -> &RuntimePolicy {
        &self.policy
    }

    /// Entities currently holding a state.
    #[must_use]
    pub fn entities(&self) -> usize {
        self.states.len()
    }

    /// Forget every entity (states are kept allocated).
    pub fn reset(&mut self) {
        self.slots.clear();
        self.states.clear();
        self.tenants.clear();
        self.last_ts.clear();
    }

    fn slot(&mut self, tenant: u32, ts_ms: i64) -> (usize, f32) {
        if let Some(&s) = self.slots.get(&tenant) {
            let dt = (ts_ms.saturating_sub(self.last_ts[s])).max(0) as f32 / 1000.0;
            self.last_ts[s] = ts_ms;
            return (s, dt);
        }
        let s = if self.states.len() < self.max_entities {
            self.states.push(self.policy.new_state(1));
            self.tenants.push(tenant);
            self.last_ts.push(ts_ms);
            self.states.len() - 1
        } else {
            let lru = self
                .last_ts
                .iter()
                .enumerate()
                .min_by_key(|(_, t)| **t)
                .map_or(0, |(i, _)| i);
            self.slots.remove(&self.tenants[lru]);
            self.states[lru].reset();
            self.tenants[lru] = tenant;
            self.last_ts[lru] = ts_ms;
            lru
        };
        self.slots.insert(tenant, s);
        (s, 0.0)
    }

    /// Step one event; returns per-head P(class 1).
    ///
    /// # Errors
    /// A policy step failure.
    pub fn step(
        &mut self,
        tenant_id: u32,
        stream_id: u16,
        ts_ms: i64,
        obs: &[f32],
        emb_i8: Option<(f32, &[u8])>,
    ) -> Result<&[f32], PolicyError> {
        let n = obs.len().min(self.obs.len());
        self.obs[..n].copy_from_slice(&obs[..n]);
        self.obs[n..].fill(0.0);
        self.step_loaded(tenant_id, stream_id, ts_ms, emb_i8)
    }

    /// Step with the features already in `self.obs`.
    fn step_loaded(
        &mut self,
        tenant_id: u32,
        stream_id: u16,
        ts_ms: i64,
        emb_i8: Option<(f32, &[u8])>,
    ) -> Result<&[f32], PolicyError> {
        let (slot, dt_s) = self.slot(tenant_id, ts_ms);
        let ev = EventInput {
            stream_id,
            tenant_id,
            dt_s,
            emb_i8,
        };
        let probs = &mut self.probs;
        self.policy.step_event(
            &self.obs,
            &ev,
            &mut self.states[slot],
            self.budget,
            &mut self.scratch,
            |h, out| {
                if let Some(p) = probs.get_mut(h) {
                    *p = binary_prob(out);
                }
            },
        )?;
        Ok(&self.probs)
    }

    /// Step a project event.
    ///
    /// # Errors
    /// See [`Self::step`].
    pub fn step_event(&mut self, ev: &EventRecord) -> Result<&[f32], PolicyError> {
        let mut emb = std::mem::take(&mut self.emb);
        emb.clear();
        let e = ev.emb.as_ref().map(|(s, q)| {
            emb.extend(q.iter().map(|b| b.to_le_bytes()[0]));
            *s
        });
        let r = self
            .step(
                ev.tenant_id,
                ev.stream_id,
                ev.ts_ms,
                &ev.obs,
                e.map(|s| (s, emb.as_slice())),
            )
            .map(<[f32]>::len);
        self.emb = emb;
        r.map(|n| &self.probs[..n])
    }

    /// Score one entity's whole event sequence from a fresh state, without touching the
    /// per-entity states (`dt` from consecutive events). For callers that re-score histories or
    /// prefixes of them; returns per-head P(class 1) after the last event (`NaN` when empty).
    ///
    /// # Errors
    /// See [`Self::step`].
    pub fn score_sequence(&mut self, events: &[EventRecord]) -> Result<&[f32], PolicyError> {
        let mut state = self.policy.new_state(1);
        self.probs.fill(f32::NAN);
        let mut prev: Option<i64> = None;
        let mut emb = std::mem::take(&mut self.emb);
        let mut res = Ok(());
        for ev in events {
            let n = ev.obs.len().min(self.obs.len());
            self.obs[..n].copy_from_slice(&ev.obs[..n]);
            self.obs[n..].fill(0.0);
            emb.clear();
            let scale = ev.emb.as_ref().map(|(s, q)| {
                emb.extend(q.iter().map(|b| b.to_le_bytes()[0]));
                *s
            });
            let dt_s = prev.map_or(0.0, |p| (ev.ts_ms.saturating_sub(p)).max(0) as f32 / 1000.0);
            prev = Some(ev.ts_ms);
            let input = EventInput {
                stream_id: ev.stream_id,
                tenant_id: ev.tenant_id,
                dt_s,
                emb_i8: scale.map(|s| (s, emb.as_slice())),
            };
            let probs = &mut self.probs;
            if let Err(e) = self.policy.step_event(
                &self.obs,
                &input,
                &mut state,
                self.budget,
                &mut self.scratch,
                |h, out| {
                    if let Some(p) = probs.get_mut(h) {
                        *p = binary_prob(out);
                    }
                },
            ) {
                res = Err(e);
                break;
            }
        }
        self.emb = emb;
        res.map(|()| self.probs.as_slice())
    }

    /// Step a tape record (the Evaluator's path).
    ///
    /// # Errors
    /// See [`Self::step`].
    pub fn step_record(&mut self, rec: &TapeRecordRef<'_>) -> Result<&[f32], PolicyError> {
        let n = rec.copy_features_into(&mut self.obs);
        self.obs[n..].fill(0.0);
        self.step_loaded(rec.tenant_id, rec.stream_id, rec.ts_ms, rec.emb_i8_raw())
    }
}

/// Score every head on lockbox records (shards in day order, records in file order) with the
/// same stepping path as production. Head `i` of `heads` is model head `i` and dataset label
/// slot `i` (WT02 action; `-1` = masked). Every record steps the model; only labeled ones
/// count.
#[must_use]
pub fn score_lockbox(
    engine: &mut EventEngine,
    records: &[&[u8]],
    heads: &[HeadSpec<'_>],
) -> Vec<CapabilityLockboxScore> {
    let k = heads.len();
    let mut preds: Vec<Vec<f32>> = vec![Vec::new(); k];
    let mut labels: Vec<Vec<f32>> = vec![Vec::new(); k];
    let mut ents: Vec<Vec<u64>> = vec![Vec::new(); k];
    let mut content = crate::elo::LockboxHasher::new();
    for raw in records {
        content.record(raw);
        let Ok(rec) = TapeRecordRef::decode(raw) else {
            continue;
        };
        let Ok(p) = engine.step_record(&rec) else {
            continue;
        };
        for i in 0..k {
            let Some(y) = rec.action(i).filter(|a| *a >= 0) else {
                continue;
            };
            preds[i].push(p.get(i).copied().unwrap_or(f32::NAN));
            labels[i].push(y as f32);
            ents[i].push(u64::from(rec.tenant_id));
        }
    }
    let lc = crate::leakage::LeakageConfig::default();
    heads
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let candidate = h.metric.compute_grouped(&preds[i], &labels[i], &ents[i]);
            let rows = labels[i].len();
            CapabilityLockboxScore {
                capability: h.capability.to_string(),
                metric: h.metric,
                rows,
                candidate,
                live_baseline: None,
                leak_suspected: rows >= lc.min_rows && h.metric.is_implausible(candidate, &lc),
                lockbox_hash: {
                    let mut c = content;
                    c.split_def(&format!("{}|head={i}|{:?}", h.capability, h.metric));
                    c.finish()
                },
            }
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::multihead::{DecisionHead, MultiHeadPolicy};

    /// A 3-input, 8-hidden, one-layer MinGRU with one 2-way head.
    pub(crate) fn tiny_policy() -> RuntimePolicy {
        let (inp, hidden) = (3usize, 8usize);
        let w = |n: usize, s: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * 37 % 17) as f32 / 17.0 - 0.5) * s)
                .collect()
        };
        let head =
            DecisionHead::new("alert", 2, hidden, w(2 * hidden, 0.8), vec![0.0, 0.1]).unwrap();
        RuntimePolicy::MultiHead(
            MultiHeadPolicy::new(
                inp,
                hidden,
                1,
                w(hidden * inp, 0.6),
                vec![0.0; hidden],
                vec![w(3 * hidden * hidden, 0.4)],
                vec![vec![0.0; 3 * hidden]],
                vec![head],
                Vec::new(),
                0.0,
            )
            .unwrap(),
        )
    }

    #[test]
    fn state_is_per_tenant_and_bounded() {
        let mut e = EventEngine::new(tiny_policy(), ComputeBudget::default(), 2);
        let x = [1.0, 0.5, 0.25];
        let fresh = e.step(1, 0, 0, &x, None).unwrap()[0];
        let again = e.step(1, 0, 1000, &x, None).unwrap()[0];
        assert!(
            fresh.is_finite() && (fresh - again).abs() > 1e-6,
            "recurrent"
        );
        let other = e.step(2, 0, 2000, &x, None).unwrap()[0];
        assert!((other - fresh).abs() < 1e-6, "a new tenant starts fresh");
        // A third tenant evicts the least recently seen one (tenant 1).
        e.step(3, 0, 3000, &x, None).unwrap();
        assert_eq!(e.entities(), 2);
        let back = e.step(1, 0, 4000, &x, None).unwrap()[0];
        assert!((back - fresh).abs() < 1e-6, "evicted tenant restarts fresh");

        // A whole-sequence score equals stepping a fresh tenant, and leaves states alone.
        let evs: Vec<EventRecord> = (0..3)
            .map(|i| EventRecord {
                tenant_id: 9,
                ts_ms: i * 1000,
                obs: x.to_vec(),
                ..EventRecord::default()
            })
            .collect();
        let before = e.entities();
        let seq = e.score_sequence(&evs).unwrap()[0];
        assert_eq!(e.entities(), before);
        let mut f = EventEngine::new(tiny_policy(), ComputeBudget::default(), 4);
        let mut last = 0.0;
        for ev in &evs {
            last = f.step_event(ev).unwrap()[0];
        }
        assert!((seq - last).abs() < 1e-6);
    }
}
