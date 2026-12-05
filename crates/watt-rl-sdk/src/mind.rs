//! `Mind`: the one runtime. A project resolves handles once, then per event:
//!
//! ```ignore
//! let mind = Mind::new(&spec, &champion_spec, &champion_bytes, 65_536)?;
//! let alert = mind.head("measure_alert").unwrap();
//! mind.observe(&row)?;                         // one step, every head cached
//! let p = mind.p(alert, row.entity());         // cache read
//! let a = mind.choose(reply, entity, &mut buf); // argmax of cached per-choice scores
//! ```
//!
//! Hot path (`observe` / `p` / `choose`): 0 heap allocations once the entity slab is warm, no
//! string hashing (entities are `u64`), O(1) per event. State lives in 16 shards, each a
//! preallocated bounded slab with CLOCK eviction; the champion sits behind an
//! `RwLock<Arc<_>>` that readers clone (no allocation) and [`Mind::install`] swaps. Decision
//! samples go to a bounded ring that [`Mind::drain`] empties off the hot path.
//!
//! Head extensions switch on when the champion export carries them
//! ([`watt_train_schema::export`]); a champion without them behaves exactly as before:
//! - quantile heads: [`Mind::quantile`], [`Mind::interval`], [`Mind::quantiles`] (`p` = the
//!   median);
//! - action-conditioned Q + V: [`Mind::choose`] takes `argmax Q`, [`Mind::value`],
//!   [`Mind::advantage`];
//! - calibration temperature: logits / `T` before sigmoid ([`Mind::p`]) or softmax
//!   ([`Mind::probs`]);
//! - hierarchical memory (`memory = "hier"`): a group tier per group id and an optional global
//!   tier ([`Mind::observe_global`]) whose last outputs are fused into the entity trunk's input;
//!   every head still reads the entity state;
//! - act mask (`act_mask = "decision"`): on an entity event of an act's decision kind, that
//!   act's own choice columns are zeroed before anything reads the input.
//!
//! Tape layout vs model input (docs/INPUT_LAYOUT.md): events are encoded in the *serving*
//! spec's tape layout, then gathered by field name into the champion's input layout
//! ([`ColumnMap`], built once per champion from the spec the champion trained on), so a
//! champion keeps serving while later specs add, drop or reorder fields. Target-only fields
//! (`#[watt(target)]`) have no input column.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use watt_train_schema::export as key;
use watt_train_schema::input::{ColumnMap, InputSchema, ObsMask};
use watt_train_schema::outcome::{Query, ValueType};
use watt_train_schema::spec::{EventSchema, ProjectSpec};

use crate::deltanet::split_safetensors;
use crate::event::Event;
use crate::events::EventInput;
use crate::head_ext::{self, Monotone};
use crate::hier::{self, Hier, Tier};
use crate::math::binary_prob;
use crate::math::symexp;
use crate::meta::PolicyMetadata;
use crate::multihead::{DecisionHead, POLICY_V6_MAGIC};
use crate::policy::{MinGruState, PolicyError};
use crate::runtime::{RuntimePolicy, RuntimeState};

/// Number of state shards.
pub const SHARDS: usize = 16;
/// Decision samples kept for reporting.
pub const RING: usize = 4096;

/// An outcome head (from [`Mind::head`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Head(pub u16);

/// An act head (from [`Mind::act`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Act(pub u16);

/// The recurrence unit id the tape and the model use for an entity.
#[inline]
#[must_use]
pub const fn tenant_id(entity: u64) -> u32 {
    (entity ^ (entity >> 32)) as u32
}

/// A synthetic `watt-train` MinGRU champion for `spec` (deterministic weights, hidden 8): obs
/// dim from the spec's model input ([`ProjectSpec::input_schema`]), one `actor.{k}` per head in spec order (bool 2, number
/// `max(1, quantiles)`, act its width, rank 1), its input schema
/// ([`watt_train_schema::export::INPUT_SCHEMA`]), plus `extra` metadata such as `scope.{k}`
/// (an empty `input_schema` entry writes none: a checkpoint from before the key). `memory =
/// hier` in `extra` adds a group tier (hidden 4, no global tier). `event_tokens = 1` in
/// `extra` adds event tokens (`event.*`: type, `dt` and, for a spec with a text field, text
/// terms; no entity term; not with `memory = hier`).
/// For latency checks (`watt-rl bench --random`) and tests; its predictions mean nothing.
#[must_use]
pub fn synthetic_champion(spec: &ProjectSpec, extra: &[(String, String)]) -> Vec<u8> {
    use std::fmt::Write as _;
    const HID: usize = 8;
    let obs = spec.input_schema().dim as usize;
    let w = |n: usize, scale: f32, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 11) % 17) as f32 / 17.0 - 0.5) * scale)
            .collect()
    };
    let outcomes =
        spec.outcomes
            .iter()
            .map(|o| match Query::parse(&o.query).map(|q| q.value_type()) {
                Ok(ValueType::Bool) => (2, "binary"),
                _ => (o.quantiles.len().max(1), "continuous"),
            });
    let heads: Vec<(usize, &str)> = outcomes
        .chain(spec.acts.iter().map(|a| (a.width(), "discrete")))
        .chain(spec.ranks.iter().map(|_| (1, "continuous")))
        .collect();
    // A tensor of `shape` with `w`'s weights.
    let t = |name: String, shape: Vec<usize>, scale: f32, seed: usize| {
        let n = shape.iter().product();
        (name, shape, w(n, scale, seed))
    };
    let mut tensors = vec![
        t("enc.weight".into(), vec![obs, HID], 0.8, 1),
        t("enc.bias".into(), vec![HID], 0.2, 2),
        t("layers.0.mingru.weight".into(), vec![HID, 3 * HID], 0.5, 3),
        t("layers.0.mingru.bias".into(), vec![3 * HID], 0.1, 4),
    ];
    for (k, (width, _)) in heads.iter().enumerate() {
        tensors.push(t(key::actor_weight(k), vec![HID, *width], 1.5, 5 + k));
        tensors.push(t(key::actor_bias(k), vec![*width], 0.3, 9 + k));
    }
    let mut tiers = String::new();
    if extra.iter().any(|(k, v)| k == "event_tokens" && v == "1") {
        let txt = spec.events.emb_dim as usize;
        let types = spec.events.kinds.len().max(1);
        tensors.extend([
            t("event.type_emb".into(), vec![types, HID], 0.4, 40),
            t("event.dt.weight".into(), vec![9, HID], 0.2, 41),
            t("event.dt.bias".into(), vec![HID], 0.1, 42),
        ]);
        if txt > 0 {
            tensors.push(t("event.txt.weight".into(), vec![txt, HID], 2.0, 43));
        }
        let _ = write!(
            tiers,
            ",\"event_v_type\":\"{types}\",\"event_v_ent\":\"0\",\"event_txt_dim\":\"{txt}\",\
             \"event_dt_scales\":\"4\""
        );
    }
    if extra
        .iter()
        .any(|(k, v)| k == key::MEMORY && v == key::MEMORY_HIER)
    {
        const TIER: usize = 4;
        let g = key::GROUP;
        tensors.extend([
            t(key::tier_enc_weight(g), vec![obs, TIER], 0.8, 30),
            t(key::tier_enc_bias(g), vec![TIER], 0.2, 31),
            t(key::tier_mingru_weight(g), vec![TIER, 3 * TIER], 0.5, 32),
            t(key::tier_mingru_bias(g), vec![3 * TIER], 0.1, 33),
            t(key::fuse_weight(g), vec![TIER, HID], 1.0, 34),
        ]);
        let _ = write!(
            tiers,
            ",\"{}\":\"{TIER}\",\"{}\":\"1\"",
            key::tier_hidden(g),
            key::tier_layers(g)
        );
    }
    let kinds: Vec<&str> = heads.iter().map(|h| h.1).collect();
    let mut hdr = format!(
        "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"{obs}\",\"hidden\":\"{HID}\",\
         \"layers\":\"1\",\"loops\":\"1\",\"head_names\":\"{}\",\"head_kinds\":\"{}\"",
        spec.head_names().join(","),
        kinds.join(",")
    );
    let legacy = extra
        .iter()
        .any(|(k, v)| k == key::INPUT_SCHEMA && v.is_empty());
    if !legacy {
        hdr.push_str(",\"");
        hdr.push_str(key::INPUT_SCHEMA);
        hdr.push_str("\":\"");
        watt_train_schema::json::push_esc(&mut hdr, &spec.input_schema().to_json());
        hdr.push('"');
    }
    for (k, v) in extra.iter().filter(|(k, _)| k != key::INPUT_SCHEMA) {
        let _ = write!(hdr, ",\"{k}\":\"{v}\"");
    }
    hdr.push_str(&tiers);
    crate::deltanet::serialize_safetensors(hdr, &tensors)
}

/// How a head's raw output becomes cached values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Out {
    /// P(class 1).
    Bool,
    /// `symexp` of the (median) prediction.
    Number,
    /// Per-choice scores.
    Choices(u16),
    /// A raw score (rank heads: a candidate's relevance score).
    Score,
}

/// A head as the spec declares it.
#[derive(Debug, Clone, PartialEq)]
struct HeadMeta {
    name: String,
    out: Out,
    /// Number outcomes: the spec's quantile levels (empty = median only).
    levels: Vec<f64>,
}

/// A head as one champion serves it: where it sits in an entity's cache and which export
/// extensions it carries.
#[derive(Debug)]
struct Plan {
    /// Offset into a slot's cache. Layout: bool / score / plain number `[v]`; quantile number
    /// `[q_0..q_n]`; act `[logits/T ..n]`, then with Q `[Q ..n][V]`.
    off: usize,
    /// Calibration temperature (logits are divided by it).
    temp: Option<f32>,
    /// Quantile head: the monotone transform (levels from the spec).
    quant: Option<Monotone>,
    q: Option<DecisionHead>,
    v: Option<DecisionHead>,
}

impl Plan {
    /// Cache the head's outputs from its raw `out` (`0` allocations).
    #[inline]
    fn write(&self, m: &HeadMeta, out: &[f32], cache: &mut [f32]) {
        let o = self.off;
        match m.out {
            Out::Bool => {
                cache[o] = match self.temp {
                    None => binary_prob(out),
                    Some(t) => binary_prob_t(out, t),
                };
            }
            Out::Number => match self.quant {
                None => {
                    let mid = out.get(out.len() / 2).copied().unwrap_or(f32::NAN);
                    cache[o] = symexp(mid);
                }
                Some(mono) => {
                    let n = m.levels.len().min(out.len());
                    let dst = &mut cache[o..o + n];
                    mono.apply(&out[..n], dst);
                    for v in dst {
                        *v = symexp(*v);
                    }
                }
            },
            Out::Score => cache[o] = out.first().copied().unwrap_or(f32::NAN),
            Out::Choices(n) => {
                let n = usize::from(n).min(out.len());
                let dst = &mut cache[o..o + n];
                match self.temp {
                    None => dst.copy_from_slice(&out[..n]),
                    Some(t) => {
                        for (d, &v) in dst.iter_mut().zip(&out[..n]) {
                            *d = v / t;
                        }
                    }
                }
            }
        }
    }

    /// Cache Q(s, ·) and V(s) from the trunk features `x` (act heads with Q; `0` allocations).
    #[inline]
    fn write_qv(&self, m: &HeadMeta, x: &[f32], cache: &mut [f32]) {
        let (Out::Choices(n), Some(q)) = (m.out, &self.q) else {
            return;
        };
        let n = usize::from(n);
        let (logits, rest) = cache[self.off..self.off + 2 * n + 1].split_at_mut(n);
        let (qs, v) = rest.split_at_mut(n);
        q.project(x, qs);
        v[0] = match &self.v {
            Some(vh) => {
                let mut o = [0.0f32];
                vh.project(x, &mut o);
                o[0]
            }
            None => policy_mean(logits, qs),
        };
    }

    /// The head's cached value behind [`Mind::p`] (the median for quantile heads).
    #[inline]
    fn primary(&self, m: &HeadMeta, cache: &[f32]) -> f32 {
        match (m.out, self.quant) {
            (Out::Number, Some(_)) => interp(&m.levels, self.quantile_values(m, cache), 0.5),
            _ => cache[self.off],
        }
    }

    #[inline]
    fn quantile_values<'a>(&self, m: &HeadMeta, cache: &'a [f32]) -> &'a [f32] {
        &cache[self.off..self.off + m.levels.len()]
    }
}

/// [`binary_prob`] of `out / t`.
#[inline]
fn binary_prob_t(out: &[f32], t: f32) -> f32 {
    match out {
        [z] => binary_prob(&[z / t]),
        [a, b, ..] => binary_prob(&[a / t, b / t]),
        [] => f32::NAN,
    }
}

/// `Σ softmax(logits) · q` (`0` allocations).
#[inline]
fn policy_mean(logits: &[f32], q: &[f32]) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut num, mut den) = (0.0f32, 0.0f32);
    for (&l, &qv) in logits.iter().zip(q) {
        let w = (l - max).exp();
        num += w * qv;
        den += w;
    }
    num / den
}

/// Linear interpolation of quantile values `vals` at level `q` (clamped to the end levels).
/// Levels compare in `f32`, so `q = 0.9` hits the level `0.9` exactly.
#[inline]
fn interp(levels: &[f64], vals: &[f32], q: f32) -> f32 {
    let n = levels.len().min(vals.len());
    if n == 0 {
        return f32::NAN;
    }
    let lv = |i: usize| levels[i] as f32;
    if q <= lv(0) {
        return vals[0];
    }
    if q >= lv(n - 1) {
        return vals[n - 1];
    }
    let i = (1..n).find(|&i| lv(i) > q).unwrap_or(n - 1);
    let w = (q - lv(i - 1)) / (lv(i) - lv(i - 1));
    vals[i - 1] + w * (vals[i] - vals[i - 1])
}

/// Index of the largest finite value.
#[inline]
fn argmax(scores: &[f32]) -> Option<u16> {
    let best = scores
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .max_by(|a, b| a.1.total_cmp(b.1))?
        .0;
    u16::try_from(best).ok()
}

/// One decision sample for reporting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sample {
    pub entity: u64,
    pub ts_ms: i64,
    /// The first head's cached value after the event.
    pub value: f32,
    pub generation: u64,
}

struct Champion {
    policy: RuntimePolicy,
    generation: u64,
    plans: Vec<Plan>,
    cache_width: usize,
    /// Any head carries Q (step the Q/V projections).
    qv: bool,
    /// `memory = "hier"`: the group / global tiers.
    hier: Option<Hier>,
    /// `act_mask = "decision"`: zero [`ObsMask::decision`] on entity events.
    act_mask: bool,
    /// Serving tape slots → this champion's input columns, by field name.
    map: ColumnMap,
    /// The act mask on this champion's input layout.
    mask: ObsMask,
    /// Serving tape slot width (the scratch an event is encoded into before [`Self::map`]).
    tape_dim: usize,
}

impl Champion {
    /// The champion's kind index of serving kind `k`.
    #[inline]
    fn kind(&self, k: u16) -> Result<u16, PolicyError> {
        self.map.kind(k).ok_or_else(|| {
            PolicyError::InvalidShape(format!("event kind {k} is not one the champion knows"))
        })
    }

    /// The tape's text embedding when the champion reads it.
    #[inline]
    fn text<'e, E: Event>(&self, e: &'e E) -> Option<(f32, &'e [i8])> {
        if self.map.text() {
            e.text()
        } else {
            None
        }
    }

    /// Encode `e` in the serving tape layout into `tape`, gather the champion's input into
    /// `obs` and apply its act mask; returns the champion's kind index (`0` allocations).
    #[inline]
    fn input<E: Event>(
        &self,
        e: &E,
        tape: &mut [f32],
        obs: &mut [f32],
        global: bool,
    ) -> Result<u16, PolicyError> {
        let kind = self.kind(e.kind())?;
        let n = E::OBS_DIM.min(tape.len());
        e.encode(&mut tape[..n]);
        tape[n..].fill(0.0);
        self.map.gather(tape, obs);
        self.mask.apply(obs, kind, global, self.act_mask);
        Ok(kind)
    }
}

/// The champion's `act_mask` metadata: `true` for `"decision"`, `false` when absent.
fn act_mask(bytes: &[u8]) -> Result<bool, PolicyError> {
    let payload = PolicyMetadata::strip_from(bytes).map_or(bytes, |(p, _)| p);
    if payload.starts_with(&POLICY_V6_MAGIC) {
        return Ok(false);
    }
    let (h, _) = split_safetensors(payload)?;
    match h.meta.get(key::ACT_MASK).map(String::as_str) {
        None => Ok(false),
        Some(key::ACT_MASK_DECISION) => Ok(true),
        Some(o) => Err(PolicyError::InvalidShape(format!("unknown act_mask `{o}`"))),
    }
}

/// FNV-style hasher for `u64` keys (no SipHash on the hot path).
#[derive(Default)]
struct U64Hasher(u64);

impl Hasher for U64Hasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (n ^ (n >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
}

type Slots = HashMap<u64, usize, BuildHasherDefault<U64Hasher>>;

/// A bounded `u64 → slot` map with CLOCK eviction (preallocated, `0` allocations per lookup).
struct Clock {
    slots: Slots,
    keys: Vec<u64>,
    referenced: Vec<bool>,
    hand: usize,
}

impl Clock {
    fn new(cap: usize) -> Self {
        Self {
            // 2× so eviction tombstones are always rehashed in place, never by a resize.
            slots: Slots::with_capacity_and_hasher(2 * cap, BuildHasherDefault::default()),
            keys: vec![0; cap],
            referenced: vec![false; cap],
            hand: 0,
        }
    }

    #[inline]
    fn get(&self, key: u64) -> Option<usize> {
        self.slots.get(&key).copied()
    }

    /// Slot of `key`, taking one (CLOCK: skip recently referenced slots once) when absent;
    /// `true` when the slot is fresh.
    fn slot(&mut self, key: u64) -> (usize, bool) {
        if let Some(&s) = self.slots.get(&key) {
            self.referenced[s] = true;
            return (s, false);
        }
        let cap = self.keys.len();
        let s = if self.slots.len() < cap {
            self.slots.len()
        } else {
            loop {
                let h = self.hand;
                self.hand = (self.hand + 1) % cap;
                if self.referenced[h] {
                    self.referenced[h] = false;
                } else {
                    self.slots.remove(&self.keys[h]);
                    break h;
                }
            }
        };
        self.slots.insert(key, s);
        self.keys[s] = key;
        self.referenced[s] = true;
        (s, true)
    }
}

/// A bounded slab of entity states keyed by `u64`.
struct Shard {
    generation: u64,
    /// The champion the slab was built for (its plans give the cache layout).
    ch: Option<Arc<Champion>>,
    cap: usize,
    cw: usize,
    clock: Clock,
    states: Vec<RuntimeState>,
    last_ts: Vec<i64>,
    /// `cap × cw` head outputs.
    cache: Vec<f32>,
    /// The event in the serving tape layout, then the champion's input ([`Champion::map`]).
    tape: Vec<f32>,
    obs: Vec<f32>,
    emb: Vec<u8>,
    scratch: Vec<f32>,
    /// The hierarchical-memory term added to the trunk input (`[H]`; empty without tiers).
    fuse: Vec<f32>,
    /// [`Mind::score_candidates`]' scratch: a state copied from the entity's per candidate
    /// (one element once built) and its head cache (`[cw]`).
    cand: Vec<RuntimeState>,
    cand_cache: Vec<f32>,
}

impl Shard {
    fn empty(cap: usize) -> Self {
        Self {
            generation: u64::MAX,
            ch: None,
            cap,
            cw: 1,
            clock: Clock::new(0),
            states: Vec::new(),
            last_ts: Vec::new(),
            cache: Vec::new(),
            tape: Vec::new(),
            obs: Vec::new(),
            emb: Vec::new(),
            scratch: Vec::new(),
            fuse: Vec::new(),
            cand: Vec::new(),
            cand_cache: Vec::new(),
        }
    }

    /// (Re)build for a champion unless built for it: preallocate every slot so the hot path
    /// never allocates.
    fn ensure(&mut self, ch: &Arc<Champion>, emb_dim: usize) {
        if self.generation == ch.generation {
            return;
        }
        let p = &ch.policy;
        let cap = self.cap;
        let width = (0..p.num_heads())
            .filter_map(|h| p.head_output_dim(h))
            .max()
            .unwrap_or(1)
            .max(p.output_dim())
            .max(1);
        self.generation = ch.generation;
        self.ch = Some(Arc::clone(ch));
        self.cw = ch.cache_width;
        self.clock = Clock::new(cap);
        self.states = (0..cap).map(|_| p.new_state(1)).collect();
        self.last_ts = vec![0; cap];
        self.cache = vec![f32::NAN; cap * self.cw];
        self.tape = vec![0.0; ch.tape_dim];
        self.obs = vec![0.0; p.input_dim()];
        self.emb = Vec::with_capacity(emb_dim);
        self.scratch = vec![0.0; width];
        self.fuse = vec![0.0; if ch.hier.is_some() { p.hidden() } else { 0 }];
        self.cand = vec![p.new_state(1)];
        self.cand_cache = vec![f32::NAN; self.cw];
    }

    /// Slot of `key` and the seconds since its previous event (`0` when new).
    fn slot(&mut self, key: u64, ts_ms: i64) -> (usize, f32) {
        let (s, fresh) = self.clock.slot(key);
        let dt = if fresh {
            self.states[s].reset();
            let cw = self.cw;
            self.cache[s * cw..(s + 1) * cw].fill(f32::NAN);
            0.0
        } else {
            gap_s(self.last_ts[s], ts_ms)
        };
        self.last_ts[s] = ts_ms;
        (s, dt)
    }

    /// The cache of slot `s`.
    #[inline]
    fn cache_of(&self, s: usize) -> &[f32] {
        &self.cache[s * self.cw..(s + 1) * self.cw]
    }
}

/// A shard's step buffers and the step's recurrence unit and gap ([`Mind::step_state`]).
struct StepIo<'a> {
    tape: &'a mut [f32],
    obs: &'a mut [f32],
    emb: &'a mut Vec<u8>,
    scratch: &'a mut [f32],
    fuse: &'a [f32],
    tenant: u32,
    dt_s: f32,
}

/// Seconds from `prev_ms` to `ts_ms` (`≥ 0`).
#[inline]
fn gap_s(prev_ms: i64, ts_ms: i64) -> f32 {
    ts_ms.saturating_sub(prev_ms).max(0) as f32 / 1000.0
}

/// Tier states of one champion: group states keyed by group id, or the one global state.
struct TierShard {
    generation: u64,
    cap: usize,
    clock: Clock,
    states: Vec<MinGruState>,
    /// The tier input `x` ([`hier::Aug`]) of the record being stepped.
    x: Vec<f32>,
    /// The record in the serving tape layout (global tier only).
    tape: Vec<f32>,
    /// The global tier's previous record time (its `dt` chain).
    last_ts: Option<i64>,
}

impl TierShard {
    const fn empty(cap: usize) -> Self {
        Self {
            generation: u64::MAX,
            cap,
            clock: Clock {
                slots: HashMap::with_hasher(BuildHasherDefault::new()),
                keys: Vec::new(),
                referenced: Vec::new(),
                hand: 0,
            },
            states: Vec::new(),
            x: Vec::new(),
            tape: Vec::new(),
            last_ts: None,
        }
    }

    /// (Re)build for `tier` of champion `ch` (every state restarts at zeros).
    fn ensure(&mut self, ch: &Champion, tier: &Tier) {
        if self.generation != ch.generation {
            self.generation = ch.generation;
            self.clock = Clock::new(self.cap);
            self.states = (0..self.cap).map(|_| tier.new_state()).collect();
            self.x = vec![0.0; tier.cell.obs_dim];
            self.tape = vec![0.0; ch.tape_dim];
            self.last_ts = None;
        }
    }

    /// Step `key`'s tier state on `self.x` (a fresh slot starts at zeros).
    fn step(&mut self, tier: &Tier, key: u64) {
        let (s, fresh) = self.clock.slot(key);
        let st = &mut self.states[s];
        if fresh {
            st.reset();
        }
        tier.step(&self.x, st);
    }

    /// `out += y_key · fuse` when `key` has a state (else the term is zero).
    fn fuse_into(&self, tier: &Tier, key: u64, out: &mut [f32]) {
        if let Some(s) = self.clock.get(key) {
            tier.fuse_into(&self.states[s], out);
        }
    }
}

struct Ring {
    buf: Vec<Sample>,
    next: usize,
    len: usize,
}

#[inline]
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The global tier's key in its one-slot slab.
const GLOBAL_KEY: u64 = 0;

/// The one runtime (see the module docs).
pub struct Mind {
    heads: Vec<HeadMeta>,
    /// The serving spec's event schema: the tape layout events are encoded in.
    tape: EventSchema,
    emb_dim: usize,
    champion: RwLock<Arc<Champion>>,
    shards: Vec<Mutex<Shard>>,
    /// Group tier states (built only for a `memory = "hier"` champion).
    groups: Vec<Mutex<TierShard>>,
    /// The global tier state (built only for a champion with a global tier).
    global: Mutex<TierShard>,
    ring: Mutex<Ring>,
}

impl Mind {
    /// A runtime fed events of `serving` (the spec whose tape layout events are encoded in:
    /// the project's current one) serving `champion` (SDK safetensors or WRL6) trained on
    /// `champion_spec` (the spec of its `spec_version`; the heads come from it), holding at
    /// most `max_entities` entity states (and as many group tier states). Each event is
    /// gathered into the champion's input by field name ([`ColumnMap`]); an event of a kind
    /// the champion does not know is refused by [`Self::observe`].
    ///
    /// # Errors
    /// A bad checkpoint, or one whose heads or input width do not match `champion_spec`.
    pub fn new(
        serving: &ProjectSpec,
        champion_spec: &ProjectSpec,
        champion: &[u8],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        let heads = Self::heads_of(champion_spec)?;
        let tape = serving.events.clone();
        let mut first = Self::build(&heads, champion_spec, &tape, champion, None)?;
        first.generation = 1;
        let cap = max_entities.div_ceil(SHARDS).max(1);
        Ok(Self {
            heads,
            emb_dim: tape.emb_dim as usize,
            tape,
            champion: RwLock::new(Arc::new(first)),
            shards: (0..SHARDS).map(|_| Mutex::new(Shard::empty(cap))).collect(),
            groups: (0..SHARDS)
                .map(|_| Mutex::new(TierShard::empty(cap)))
                .collect(),
            global: Mutex::new(TierShard::empty(1)),
            ring: Mutex::new(Ring {
                buf: Vec::with_capacity(RING),
                next: 0,
                len: 0,
            }),
        })
    }

    /// The heads `spec` declares, in model order.
    fn heads_of(spec: &ProjectSpec) -> Result<Vec<HeadMeta>, PolicyError> {
        let bad = |m: String| PolicyError::InvalidShape(m);
        let mut heads = Vec::new();
        for o in &spec.outcomes {
            let t = Query::parse(&o.query).map_err(bad)?.value_type();
            let out = match t {
                ValueType::Bool => Out::Bool,
                ValueType::Number => Out::Number,
            };
            heads.push(HeadMeta {
                name: o.name.clone(),
                out,
                levels: o.quantiles.clone(),
            });
        }
        for a in &spec.acts {
            // Factored acts: every factor's choices, concatenated.
            let n = u16::try_from(a.width()).map_err(|_| bad("too many choices".into()))?;
            heads.push(HeadMeta {
                name: a.name.clone(),
                out: Out::Choices(n),
                levels: Vec::new(),
            });
        }
        for r in &spec.ranks {
            heads.push(HeadMeta {
                name: r.name.clone(),
                out: Out::Score,
                levels: Vec::new(),
            });
        }
        Ok(heads)
    }

    fn load(bytes: &[u8], loops: Option<u8>) -> Result<RuntimePolicy, PolicyError> {
        let (mut p, _) = RuntimePolicy::from_bytes_verified(bytes, 0, 0, false)?;
        if let (RuntimePolicy::MultiHead(m), Some(n)) = (&mut p, loops) {
            m.loops = n.max(1);
        }
        Ok(p)
    }

    /// Load, check against the heads and input layout of `spec` (the champion's own), map the
    /// serving `tape` onto its input and plan a champion (generation `0`).
    fn build(
        heads: &[HeadMeta],
        spec: &ProjectSpec,
        tape: &EventSchema,
        bytes: &[u8],
        loops: Option<u8>,
    ) -> Result<Champion, PolicyError> {
        let policy = Self::load(bytes, loops)?;
        Self::check(heads, &policy)?;
        let input = Self::input_schema(spec, bytes, policy.input_dim())?;
        let widths: Vec<usize> = (0..heads.len())
            .map(|h| policy.head_output_dim(h).unwrap_or(0))
            .collect();
        let ext = head_ext::parse(bytes, policy.hidden(), &widths)?;
        let trunk = match &policy {
            RuntimePolicy::MultiHead(m) => Some(m),
            RuntimePolicy::DeltaNet(_) => None,
        };
        let hier = hier::parse(bytes, trunk)?;
        let mut plans = Vec::with_capacity(heads.len());
        let mut off = 0usize;
        for (k, (m, e)) in heads.iter().zip(ext).enumerate() {
            let bad = |what: &str| {
                PolicyError::InvalidShape(format!("champion head {k} (`{}`): {what}", m.name))
            };
            let act = matches!(m.out, Out::Choices(_));
            if e.temperature.is_some() && !(act || m.out == Out::Bool) {
                return Err(bad("temperature needs a bool or act head"));
            }
            if (e.q.is_some() || e.v.is_some()) && !act {
                return Err(bad("q/v need an act head"));
            }
            if e.v.is_some() && e.q.is_none() {
                return Err(bad("v without q"));
            }
            let quant = match e.quantiles {
                None => None,
                Some((levels, mono)) => {
                    let same = levels.len() == m.levels.len()
                        && levels
                            .iter()
                            .zip(&m.levels)
                            .all(|(a, b)| (a - b).abs() < 1e-9);
                    if m.out != Out::Number || !same {
                        return Err(bad("exported quantiles do not match the spec's"));
                    }
                    if widths[k] != levels.len() {
                        return Err(bad("quantile head width != number of levels"));
                    }
                    Some(mono)
                }
            };
            let width = match m.out {
                Out::Bool | Out::Score => 1,
                Out::Number => quant.map_or(1, |_| m.levels.len()),
                Out::Choices(n) => {
                    let n = usize::from(n);
                    if e.q.is_some() {
                        2 * n + 1
                    } else {
                        n
                    }
                }
            };
            plans.push(Plan {
                off,
                temp: e.temperature,
                quant,
                q: e.q,
                v: e.v,
            });
            off += width;
        }
        Ok(Champion {
            map: ColumnMap::new(&input, tape),
            mask: spec.obs_mask(&input),
            tape_dim: tape.obs_dim as usize,
            act_mask: act_mask(bytes)?,
            qv: plans.iter().any(|p| p.q.is_some()),
            hier,
            policy,
            generation: 0,
            plans,
            cache_width: off.max(1),
        })
    }

    /// The champion's input layout: the schema its checkpoint carries, else (a checkpoint
    /// written before) its own spec's ([`EventSchema::input_schema_for`]).
    fn input_schema(
        spec: &ProjectSpec,
        bytes: &[u8],
        input_dim: usize,
    ) -> Result<InputSchema, PolicyError> {
        let bad = PolicyError::InvalidShape;
        match crate::meta::checkpoint_input_schema(bytes)? {
            Some(s) if s.dim as usize == input_dim => Ok(s),
            Some(s) => Err(bad(format!(
                "checkpoint input_schema is {} wide, its input {input_dim}",
                s.dim
            ))),
            None => spec.events.input_schema_for(input_dim).map_err(bad),
        }
    }

    fn check(heads: &[HeadMeta], p: &RuntimePolicy) -> Result<(), PolicyError> {
        if p.num_heads() != heads.len() {
            return Err(PolicyError::InvalidShape(format!(
                "champion has {} heads, spec declares {}",
                p.num_heads(),
                heads.len()
            )));
        }
        for (i, h) in heads.iter().enumerate() {
            if let Out::Choices(n) = h.out {
                if p.head_output_dim(i) != Some(usize::from(n)) {
                    return Err(PolicyError::InvalidShape(format!(
                        "act `{}` needs {n} outputs, champion head {i} has {:?}",
                        h.name,
                        p.head_output_dim(i)
                    )));
                }
            }
        }
        Ok(())
    }

    fn current(&self) -> Arc<Champion> {
        Arc::clone(
            &self
                .champion
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    /// Swap in a new champion trained on `champion_spec` (every entity state restarts; replay
    /// recent events with [`Self::warm`]). Its input layout may differ from the serving
    /// champion's (it is gathered by name); its heads must be the same. `loops` is the champion
    /// manifest's loop count for WRL6 checkpoints.
    ///
    /// # Errors
    /// A bad checkpoint, one that does not match `champion_spec`, or a changed head set (build
    /// a new `Mind` for that).
    pub fn install(
        &self,
        champion_spec: &ProjectSpec,
        bytes: &[u8],
        loops: Option<u8>,
    ) -> Result<u64, PolicyError> {
        if Self::heads_of(champion_spec)? != self.heads {
            return Err(PolicyError::InvalidShape(
                "the new champion's heads differ from the serving ones: build a new Mind".into(),
            ));
        }
        let mut ch = Self::build(&self.heads, champion_spec, &self.tape, bytes, loops)?;
        let mut w = self
            .champion
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        ch.generation = w.generation + 1;
        let generation = ch.generation;
        *w = Arc::new(ch);
        Ok(generation)
    }

    /// Generation serving now (bumps on every [`Self::install`]).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.current().generation
    }

    /// Resolve an outcome head by name (once, at startup).
    #[must_use]
    pub fn head(&self, name: &str) -> Option<Head> {
        self.heads
            .iter()
            .position(|h| h.name == name && !matches!(h.out, Out::Choices(_)))
            .and_then(|i| u16::try_from(i).ok())
            .map(Head)
    }

    /// Resolve an act by name (once, at startup).
    #[must_use]
    pub fn act(&self, name: &str) -> Option<Act> {
        self.heads
            .iter()
            .position(|h| h.name == name && matches!(h.out, Out::Choices(_)))
            .and_then(|i| u16::try_from(i).ok())
            .map(Act)
    }

    #[inline]
    fn shard_of(key: u64) -> usize {
        ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize) % SHARDS
    }

    /// Step `key`'s state in `sh` (built for `ch`) with `e` as recurrence unit `tenant`, adding
    /// `sh.fuse` to the trunk input, and cache every head; returns the slot and `dt` (seconds
    /// since `key`'s previous event; `0` allocations).
    fn step<E: Event>(
        &self,
        ch: &Arc<Champion>,
        sh: &mut Shard,
        key: u64,
        tenant: u32,
        e: &E,
    ) -> Result<(usize, f32), PolicyError> {
        let (s, dt_s) = sh.slot(key, e.ts_ms());
        let Shard {
            tape,
            obs,
            emb,
            states,
            cache,
            scratch,
            cw,
            fuse,
            ..
        } = sh;
        let cw = *cw;
        let io = StepIo {
            tape,
            obs,
            emb,
            scratch,
            fuse,
            tenant,
            dt_s,
        };
        self.step_state(ch, io, &mut states[s], &mut cache[s * cw..(s + 1) * cw], e)?;
        Ok((s, dt_s))
    }

    /// Step `state` with `e` (as recurrence unit `io.tenant`, `io.dt_s` seconds after its
    /// previous event), adding `io.fuse` to the trunk input, and cache every head into `cache`
    /// (`0` allocations).
    fn step_state<E: Event>(
        &self,
        ch: &Champion,
        io: StepIo<'_>,
        state: &mut RuntimeState,
        cache: &mut [f32],
        e: &E,
    ) -> Result<(), PolicyError> {
        let StepIo {
            tape,
            obs,
            emb,
            scratch,
            fuse,
            tenant,
            dt_s,
        } = io;
        let kind = ch.input(e, tape, obs, false)?;
        emb.clear();
        let scale = ch.text(e).map(|(scale, q)| {
            emb.extend(q.iter().map(|b| b.to_le_bytes()[0]));
            scale
        });
        let ev = EventInput {
            stream_id: kind,
            tenant_id: tenant,
            dt_s,
            emb_i8: scale.map(|sc| (sc, emb.as_slice())),
            fuse,
        };
        let heads = &self.heads;
        let plans = &ch.plans;
        ch.policy.step_event(obs, &ev, state, scratch, |h, out| {
            if let (Some(m), Some(p)) = (heads.get(h), plans.get(h)) {
                p.write(m, out, cache);
            }
        })?;
        if ch.qv {
            if let Some(x) = ch.policy.features(state) {
                for (m, p) in heads.iter().zip(plans) {
                    p.write_qv(m, x, cache);
                }
            }
        }
        Ok(())
    }

    /// Step the event's entity once; every head's output is cached for [`Self::p`] /
    /// [`Self::choose`]. A global event ([`Event::global`]) goes to [`Self::observe_global`].
    /// With hierarchical memory the entity step reads the previous group / global tier
    /// outputs, then the event's group tier steps on its [`hier::Aug`] input (the entity's
    /// bucket and `dt`). With `act_mask = "decision"` the features it reads (trunk and group
    /// tier) have the event kind's act choice slots zeroed. 0 allocations once built.
    ///
    /// # Errors
    /// A policy step failure.
    pub fn observe<E: Event>(&self, e: &E) -> Result<(), PolicyError> {
        if e.global() {
            return self.observe_global(e);
        }
        let ch = self.current();
        // Refuse an unknown kind before any state moves.
        let kind = ch.kind(e.kind())?;
        let entity = e.entity();
        let ts = e.ts_ms();
        let first = {
            // Lock order everywhere: entity shard, group shard, global.
            let mut guard = lock(&self.shards[Self::shard_of(entity)]);
            let sh = &mut *guard;
            sh.ensure(&ch, self.emb_dim);
            let mut grp = match (&ch.hier, e.group()) {
                (Some(h), Some(g)) => {
                    let mut gs = lock(&self.groups[Self::shard_of(g)]);
                    gs.ensure(&ch, &h.group);
                    Some((h, g, gs))
                }
                _ => None,
            };
            if let Some(h) = &ch.hier {
                sh.fuse.fill(0.0);
                if let Some((_, g, gs)) = &grp {
                    gs.fuse_into(&h.group, *g, &mut sh.fuse);
                }
                if let Some(t) = &h.global {
                    let mut gl = lock(&self.global);
                    gl.ensure(&ch, t);
                    gl.fuse_into(t, GLOBAL_KEY, &mut sh.fuse);
                }
            }
            let tenant = tenant_id(entity);
            let (s, dt) = self.step(&ch, sh, entity, tenant, e)?;
            if let Some((h, g, gs)) = &mut grp {
                let n = h.aug.obs;
                gs.x[..n].copy_from_slice(&sh.obs[..n]);
                h.aug.write_tail(&mut gs.x, kind, tenant, dt, ch.text(e));
                gs.step(&h.group, *g);
            }
            let cache = sh.cache_of(s);
            match (self.heads.first(), ch.plans.first()) {
                (Some(m), Some(p)) => p.primary(m, cache),
                _ => cache[0],
            }
        };
        if let Ok(mut r) = self.ring.try_lock() {
            let sample = Sample {
                entity,
                ts_ms: ts,
                value: first,
                generation: ch.generation,
            };
            let next = r.next;
            if r.buf.len() < RING {
                r.buf.push(sample);
            } else {
                r.buf[next] = sample;
            }
            r.next = (next + 1) % RING;
            r.len = (r.len + 1).min(RING);
        }
        Ok(())
    }

    /// Step the global tier with `e` (no entity, no heads) on its [`hier::Aug`] input
    /// (`entity_bucket(0)`, `dt` since the previous global record); a no-op unless the
    /// champion has a global tier (`global.hidden > 0`). 0 allocations once built.
    ///
    /// # Errors
    /// An event kind the champion does not know.
    pub fn observe_global<E: Event>(&self, e: &E) -> Result<(), PolicyError> {
        let ch = self.current();
        let Some((h, t)) = ch.hier.as_ref().and_then(|h| Some((h, h.global.as_ref()?))) else {
            return Ok(());
        };
        let kind = ch.kind(e.kind())?;
        let mut gl = lock(&self.global);
        gl.ensure(&ch, t);
        let ts = e.ts_ms();
        let dt = gl.last_ts.map_or(0.0, |p| gap_s(p, ts));
        gl.last_ts = Some(ts);
        let TierShard { tape, x, .. } = &mut *gl;
        ch.input(e, tape, &mut x[..h.aug.obs], true)?;
        h.aug.write_tail(x, kind, 0, dt, ch.text(e));
        gl.step(t, GLOBAL_KEY);
        Ok(())
    }

    /// Score `candidates` for `entity` without advancing its state: each candidate is stepped
    /// from the entity's current state (a fresh one before its first event) on a scratch copy,
    /// as the entity's next event, and `head`'s value as [`Self::p`] reads it goes to `out[k]`
    /// (NaN when not finite). The entity's state and cache, the sample ring and every tier
    /// are untouched: with hierarchical memory each candidate reads its group's and the global
    /// tier's current outputs (exactly what [`Self::observe`] of it would read) and no tier
    /// steps. A candidate's own `entity()` and `global()` are ignored. Returns how many were
    /// scored, `min(candidates.len(), out.len())`. 0 allocations once built.
    ///
    /// # Errors
    /// `head` is not an outcome or rank head, or a policy step fails.
    pub fn score_candidates<E: Event>(
        &self,
        entity: u64,
        candidates: &[E],
        head: Head,
        out: &mut [f32],
    ) -> Result<usize, PolicyError> {
        let h = usize::from(head.0);
        let Some(m) = self
            .heads
            .get(h)
            .filter(|m| !matches!(m.out, Out::Choices(_)))
        else {
            return Err(PolicyError::InvalidShape(format!(
                "head {h} is not an outcome or rank head"
            )));
        };
        let ch = self.current();
        let Some(plan) = ch.plans.get(h) else {
            return Err(PolicyError::InvalidShape(format!("no plan for head {h}")));
        };
        let mut guard = lock(&self.shards[Self::shard_of(entity)]);
        let sh = &mut *guard;
        sh.ensure(&ch, self.emb_dim);
        let slot = sh.clock.get(entity);
        let Shard {
            tape,
            obs,
            emb,
            states,
            last_ts,
            scratch,
            fuse,
            cand,
            cand_cache,
            ..
        } = sh;
        let Some(state) = cand.first_mut() else {
            return Ok(0);
        };
        let tenant = tenant_id(entity);
        let k = candidates.len().min(out.len());
        for (c, o) in candidates[..k].iter().zip(out.iter_mut()) {
            let dt_s = match slot {
                Some(s) => {
                    state.copy_from(&states[s]);
                    gap_s(last_ts[s], c.ts_ms())
                }
                None => {
                    state.reset();
                    0.0
                }
            };
            if let Some(hr) = &ch.hier {
                // Lock order everywhere: entity shard, group shard, global.
                fuse.fill(0.0);
                if let Some(g) = c.group() {
                    let mut gs = lock(&self.groups[Self::shard_of(g)]);
                    gs.ensure(&ch, &hr.group);
                    gs.fuse_into(&hr.group, g, fuse);
                }
                if let Some(t) = &hr.global {
                    let mut gl = lock(&self.global);
                    gl.ensure(&ch, t);
                    gl.fuse_into(t, GLOBAL_KEY, fuse);
                }
            }
            cand_cache.fill(f32::NAN);
            if ch.map.kind(c.kind()).is_none() {
                *o = f32::NAN;
                continue;
            }
            let io = StepIo {
                tape: &mut tape[..],
                obs: &mut obs[..],
                emb: &mut *emb,
                scratch: &mut scratch[..],
                fuse: &fuse[..],
                tenant,
                dt_s,
            };
            self.step_state(&ch, io, state, cand_cache, c)?;
            let v = plan.primary(m, cand_cache);
            *o = if v.is_finite() { v } else { f32::NAN };
        }
        Ok(k)
    }

    /// Replay events (e.g. after [`Self::install`]); failures are skipped and counted.
    pub fn warm<'a, E: Event + 'a>(&self, events: impl IntoIterator<Item = &'a E>) -> usize {
        events
            .into_iter()
            .filter(|e| self.observe(*e).is_err())
            .count()
    }

    /// Run `f` on `entity`'s cache with the plan of the champion that cache was built for.
    /// `None` before the entity's first event.
    #[inline]
    fn read<R>(
        &self,
        head: usize,
        entity: u64,
        f: impl FnOnce(&HeadMeta, &Plan, &[f32]) -> Option<R>,
    ) -> Option<R> {
        let m = self.heads.get(head)?;
        let sh = lock(&self.shards[Self::shard_of(entity)]);
        let s = sh.clock.get(entity)?;
        let p = sh.ch.as_ref()?.plans.get(head)?;
        f(m, p, sh.cache_of(s))
    }

    /// The cached value of an outcome head for `entity` (P(true) for bool outcomes, the
    /// prediction for numbers: the median of a quantile head); `None` before the entity's
    /// first event.
    #[must_use]
    pub fn p(&self, head: Head, entity: u64) -> Option<f32> {
        self.read(usize::from(head.0), entity, |m, p, c| {
            let v = p.primary(m, c);
            v.is_finite().then_some(v)
        })
    }

    /// The quantile levels the current champion exports for `head` (equal to the spec's,
    /// checked at load); `None` when it exports none.
    #[must_use]
    pub fn levels(&self, head: Head) -> Option<Vec<f64>> {
        let m = self.heads.get(usize::from(head.0))?;
        let ch = self.current();
        ch.plans.get(usize::from(head.0))?.quant?;
        Some(m.levels.clone())
    }

    /// The level-`q` quantile of a quantile head (linear between the exported levels, clamped
    /// to the outer ones); `None` unless the champion exports the head's quantiles.
    #[must_use]
    pub fn quantile(&self, head: Head, entity: u64, q: f32) -> Option<f32> {
        self.read(usize::from(head.0), entity, |m, p, c| {
            p.quant?;
            let v = interp(&m.levels, p.quantile_values(m, c), q);
            v.is_finite().then_some(v)
        })
    }

    /// The `[lo, hi]` quantile interval of a quantile head (see [`Self::quantile`]).
    #[must_use]
    pub fn interval(&self, head: Head, entity: u64, lo: f32, hi: f32) -> Option<(f32, f32)> {
        self.read(usize::from(head.0), entity, |m, p, c| {
            p.quant?;
            let vals = p.quantile_values(m, c);
            let (a, b) = (interp(&m.levels, vals, lo), interp(&m.levels, vals, hi));
            (a.is_finite() && b.is_finite()).then_some((a, b))
        })
    }

    /// Copy a quantile head's values (one per spec level, non-decreasing) into `out`; returns
    /// how many levels the head has.
    #[must_use]
    pub fn quantiles(&self, head: Head, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read(usize::from(head.0), entity, |m, p, c| {
            p.quant?;
            let vals = p.quantile_values(m, c);
            let k = vals.len().min(out.len());
            out[..k].copy_from_slice(&vals[..k]);
            Some(vals.len())
        })
    }

    /// Score every choice of `act` for `entity` into `out` and return the best index: Q(s, a)
    /// when the champion exports Q for the act, else the policy logits.
    #[must_use]
    pub fn choose(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<u16> {
        self.read(usize::from(act.0), entity, |m, p, c| {
            let Out::Choices(n) = m.out else { return None };
            let n = usize::from(n);
            let base = if p.q.is_some() { p.off + n } else { p.off };
            let scores = &c[base..base + n];
            let k = n.min(out.len());
            out[..k].copy_from_slice(&scores[..k]);
            argmax(scores)
        })
    }

    /// The policy logits `/ T` of `act` for `entity` into `out` (with or without Q); returns
    /// the number of choices. A factored act's are every factor's, concatenated: each factor's
    /// policy is the softmax of its own slice.
    #[must_use]
    pub fn logits(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read(usize::from(act.0), entity, |m, p, c| {
            let Out::Choices(n) = m.out else { return None };
            let n = usize::from(n);
            let k = n.min(out.len());
            out[..k].copy_from_slice(&c[p.off..p.off + k]);
            Some(n)
        })
    }

    /// The policy `softmax(logits / T)` of `act` for `entity` into `out`; returns the number
    /// of choices.
    #[must_use]
    pub fn probs(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read(usize::from(act.0), entity, |m, p, c| {
            let Out::Choices(n) = m.out else { return None };
            let n = usize::from(n);
            let logits = &c[p.off..p.off + n];
            crate::multihead::listwise_probs_into(logits, n, out);
            Some(n)
        })
    }

    /// V(s) of `act` for `entity`; `None` unless the champion exports Q for the act.
    #[must_use]
    pub fn value(&self, act: Act, entity: u64) -> Option<f32> {
        self.read(usize::from(act.0), entity, |m, p, c| {
            let Out::Choices(n) = m.out else { return None };
            p.q.as_ref()?;
            let v = c[p.off + 2 * usize::from(n)];
            v.is_finite().then_some(v)
        })
    }

    /// The advantage `Q(s, a) - V(s)` of every choice of `act` into `out`; returns V(s).
    /// `None` unless the champion exports Q for the act.
    #[must_use]
    pub fn advantage(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<f32> {
        self.read(usize::from(act.0), entity, |m, p, c| {
            let Out::Choices(n) = m.out else { return None };
            p.q.as_ref()?;
            let n = usize::from(n);
            let (qs, v) = (&c[p.off + n..p.off + 2 * n], c[p.off + 2 * n]);
            for (o, &q) in out.iter_mut().zip(qs) {
                *o = q - v;
            }
            v.is_finite().then_some(v)
        })
    }

    /// Take the buffered decision samples (oldest first) for reporting.
    pub fn drain(&self, out: &mut Vec<Sample>) {
        let mut r = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let len = r.len;
        let start = (r.next + RING - len) % RING;
        for i in 0..len {
            let idx = (start + i) % RING;
            if let Some(s) = r.buf.get(idx) {
                out.push(*s);
            }
        }
        r.len = 0;
    }
}
