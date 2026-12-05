//! `Mind`: the one runtime. A project resolves handles once, then per event:
//!
//! ```ignore
//! let mind = Mind::open(&schema, &champion_bytes, 65_536)?;
//! let alert = mind.head("measure_alert").unwrap();
//! mind.observe(&row)?;                                         // one step, every head cached
//! let p = mind.p(alert, row.entity());                         // cache read
//! let d = mind.decide(reply, entity, eps, &mut rng, &mut p);   // action + probs + propensity
//! ```
//!
//! Hot path (`observe` / `p` / `choose` / `decide` / `probs`): 0 heap allocations once the
//! entity slab is warm, no string hashing (entities are `u64`), O(1) per event. State lives in
//! 16 shards, each a preallocated bounded slab with CLOCK eviction; the champion sits behind an
//! `RwLock<Arc<_>>` that readers clone (no allocation) and [`Mind::install`] /
//! [`Mind::install_with_warmup`] swaps. Runtime counters are lock-free atomics ([`Mind::stats`]).
//!
//! Every checkpoint is self-describing: `Mind` reads `input_schema`, `head_names`, `head_kinds`
//! (`binary`, `continuous`, `discrete`, `rank`), head widths, head extensions (`quantiles.*`,
//! `q.*`, `v.*`, `temperature.*`), and `act_mask` + `obs_mask` directly from the safetensors
//! header. Heads can be added, removed, or reordered across hot reloads with zero downtime:
//! [`Head`] / [`Act`] handles stay pinned to head names and map O(1) to the serving champion.
//!
//! Tape layout vs model input (docs/INPUT_LAYOUT.md): events are encoded in the *serving*
//! [`EventSchema`] tape layout, then gathered by field name into the champion's input layout
//! ([`ColumnMap`]), so a champion keeps serving while later specs add, drop or reorder fields.
//! Target-only fields (`#[watt(target)]`) have no input column.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use watt_train_schema::export as key;
use watt_train_schema::input::{ColumnMap, ObsMask};
use watt_train_schema::outcome::{Query, ValueType};
use watt_train_schema::spec::{EventSchema, ProjectSpec, RowFormat};

use crate::deltanet::{split_safetensors, ParsedHeader};
use crate::event::Event;
use crate::events::EventInput;
use crate::head_ext::{self, Monotone};
use crate::math::{binary_prob, symexp};
use crate::multihead::{DecisionHead, HeadKind};
use crate::policy::PolicyError;
use crate::rng::Rng;
use crate::runtime::{RuntimePolicy, RuntimeState};

/// Number of state shards.
pub const SHARDS: usize = 16;

/// An outcome or rank head handle (from [`Mind::head`]), stably keyed by head name across
/// hot reloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Head(pub u16);

/// An act head handle (from [`Mind::act`]), stably keyed by head name across hot reloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Act(pub u16);

/// One act decision from [`Mind::decide`]: the chosen index and its exact logging propensity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decision {
    pub index: usize,
    pub propensity: f64,
}

/// Lock-free runtime counters returned by [`Mind::stats`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MindStats {
    pub generation: u64,
    pub events_observed: u64,
    pub install_ok: u64,
    pub install_err: u64,
    pub last_install_ms: u64,
}

/// The recurrence unit id the tape and the model use for an entity.
#[inline]
#[must_use]
pub const fn tenant_id(entity: u64) -> u32 {
    (entity ^ (entity >> 32)) as u32
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// A synthetic `watt-train` MinGRU champion for `spec` (deterministic weights, hidden 8): obs
/// dim from the spec's model input ([`ProjectSpec::input_schema`]), one `actor.{k}` per head in
/// spec order (bool 2 `"binary"`, number `max(1, quantiles)` `"continuous"`, act its width
/// `"discrete"`, rank 1 `"rank"`), its input schema ([`watt_train_schema::export::INPUT_SCHEMA`]),
/// `obs_mask` whenever `act_mask = "decision"` is in `extra`, plus `extra` metadata.
/// `event_tokens = 1` in `extra` adds event tokens (`event.*`: type, `dt` and, for a spec with a
/// text field, text terms; no entity term).
/// For latency checks (`watt-rl bench --random`) and tests; its predictions mean nothing.
#[must_use]
pub fn synthetic_champion(spec: &ProjectSpec, extra: &[(String, String)]) -> Vec<u8> {
    use std::fmt::Write as _;
    const HID: usize = 8;
    let input = spec.input_schema();
    let obs = input.dim as usize;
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
        .chain(spec.ranks.iter().map(|_| (1, "rank")))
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
    let mut extra_meta = String::new();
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
            extra_meta,
            ",\"event_v_type\":\"{types}\",\"event_v_ent\":\"0\",\"event_txt_dim\":\"{txt}\",\
             \"event_dt_scales\":\"4\""
        );
    }
    let kinds: Vec<&str> = heads.iter().map(|h| h.1).collect();
    let mut hdr = format!(
        "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"{obs}\",\"hidden\":\"{HID}\",\
         \"layers\":\"1\",\"loops\":\"1\",\"head_names\":\"{}\",\"head_kinds\":\"{}\"",
        spec.head_names().join(","),
        kinds.join(",")
    );
    crate::deltanet::push_input_schema(&mut hdr, &input);
    let has_act_mask = extra
        .iter()
        .any(|(k, v)| k == key::ACT_MASK && v == key::ACT_MASK_DECISION);
    let has_obs_mask = extra.iter().any(|(k, _)| k == key::OBS_MASK);
    if has_act_mask && !has_obs_mask {
        let mask = spec.obs_mask(&input).to_json();
        let _ = write!(hdr, ",\"{}\":\"{mask}\"", key::OBS_MASK);
    }
    for (k, v) in extra {
        let _ = write!(hdr, ",\"{k}\":\"{v}\"");
    }
    hdr.push_str(&extra_meta);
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

/// A head as one champion serves it: its semantics, where it sits in an entity's cache, and
/// which export extensions it carries.
#[derive(Debug)]
struct Plan {
    out: Out,
    /// Number outcomes: the exported quantile levels (empty = median only).
    levels: Vec<f64>,
    /// Offset into a slot's cache. Layout: bool / score / plain number `[v]`; quantile number
    /// `[q_0..q_n]`; act `[logits/T ..n]`, then with Q `[Q ..n][V]`.
    off: usize,
    /// Calibration temperature (logits are divided by it).
    temp: Option<f32>,
    /// Quantile head: the monotone transform.
    quant: Option<Monotone>,
    q: Option<DecisionHead>,
    v: Option<DecisionHead>,
}

impl Plan {
    /// Cache the head's outputs from its raw `out` (`0` allocations).
    #[inline]
    fn write(&self, out: &[f32], cache: &mut [f32]) {
        let o = self.off;
        match self.out {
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
                    let n = self.levels.len().min(out.len());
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
    fn write_qv(&self, x: &[f32], cache: &mut [f32]) {
        let (Out::Choices(n), Some(q)) = (self.out, &self.q) else {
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
    fn primary(&self, cache: &[f32]) -> f32 {
        match (self.out, self.quant) {
            (Out::Number, Some(_)) => interp(&self.levels, self.quantile_values(cache), 0.5),
            _ => cache[self.off],
        }
    }

    #[inline]
    fn quantile_values<'a>(&self, cache: &'a [f32]) -> &'a [f32] {
        &cache[self.off..self.off + self.levels.len()]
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

struct Champion {
    policy: RuntimePolicy,
    generation: u64,
    plans: Vec<Plan>,
    /// Stable `handle_idx -> plan_idx` lookup (O(1), 0 allocs on the hot path).
    handle_map: Vec<Option<usize>>,
    cache_width: usize,
    /// Any head carries Q (step the Q/V projections).
    qv: bool,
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

    /// Look up the serving [`Plan`] for a stable handle index (`0` allocations).
    #[inline]
    fn plan(&self, handle: usize) -> Option<&Plan> {
        let idx = (*self.handle_map.get(handle)?)?;
        self.plans.get(idx)
    }
}

/// Validate `head_kinds` metadata when present so unknown strings fail closed.
fn check_head_kinds(h: &ParsedHeader) -> Result<(), PolicyError> {
    let Some(csv) = h.meta.get("head_kinds") else {
        return Ok(());
    };
    for raw in csv.split(',').filter(|s| !s.trim().is_empty()) {
        match raw.trim().to_ascii_lowercase().as_str() {
            "binary" | "sigmoid" | "b" | "continuous" | "cont" | "c" | "discrete" | "d"
            | "listwise" | "l" | "rank" | "r" => {}
            other => {
                return Err(PolicyError::InvalidShape(format!(
                    "unknown head kind `{other}`"
                )));
            }
        }
    }
    Ok(())
}

/// Parse `act_mask` + mandatory `obs_mask` (fail closed if `act_mask = "decision"` without a
/// valid `obs_mask`).
fn parse_mask(h: &ParsedHeader) -> Result<(bool, ObsMask), PolicyError> {
    match h.meta.get(key::ACT_MASK).map(String::as_str) {
        None => Ok((false, ObsMask::default())),
        Some(key::ACT_MASK_DECISION) => {
            let raw = h.meta.get(key::OBS_MASK).ok_or_else(|| {
                PolicyError::InvalidShape(
                    "act_mask `decision` requires embedded obs_mask metadata".into(),
                )
            })?;
            let mask = ObsMask::from_json(raw).map_err(PolicyError::InvalidShape)?;
            Ok((true, mask))
        }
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
    /// [`Mind::score_candidates`]' scratch: a state copied from the entity's per candidate
    /// (one element once built) and its head cache (`[cw]`).
    cand: Vec<RuntimeState>,
    cand_cache: Vec<f32>,
}

impl Shard {
    fn empty(cap: usize) -> Self {
        Self {
            generation: 0,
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
        self.states = (0..cap).map(|_| p.new_state()).collect();
        self.last_ts = vec![0; cap];
        self.cache = vec![f32::NAN; cap * self.cw];
        self.tape = vec![0.0; ch.tape_dim];
        self.obs = vec![0.0; p.input_dim()];
        self.emb = Vec::with_capacity(emb_dim);
        self.scratch = vec![0.0; width];
        self.cand = vec![p.new_state()];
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
    tenant: u32,
    dt_s: f32,
}

/// Seconds from `prev_ms` to `ts_ms` (`≥ 0`).
#[inline]
fn gap_s(prev_ms: i64, ts_ms: i64) -> f32 {
    ts_ms.saturating_sub(prev_ms).max(0) as f32 / 1000.0
}

#[inline]
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The one runtime (see the module docs).
pub struct Mind {
    /// The serving spec's event schema: the tape layout events are encoded in.
    tape: EventSchema,
    emb_dim: usize,
    shard_cap: usize,
    /// Stable handle index → head name (append-only across installs).
    registry: RwLock<Vec<String>>,
    champion: RwLock<Arc<Champion>>,
    shards: Vec<Mutex<Shard>>,
    install_lock: Mutex<()>,
    generation: AtomicU64,
    events_observed: AtomicU64,
    install_ok: AtomicU64,
    install_err: AtomicU64,
    last_install_ms: AtomicU64,
}

impl Mind {
    /// Open a runtime fed events encoded in `serving` (the serving tape [`EventSchema`]) serving
    /// self-describing safetensors `champion`, holding at most `max_entities` entity states. Each
    /// event is gathered into the champion's embedded `input_schema` by field name
    /// ([`ColumnMap`]); an event of a kind the champion does not know is refused by
    /// [`Self::observe`].
    ///
    /// # Errors
    /// A bad or non-self-describing checkpoint.
    pub fn open(
        serving: &EventSchema,
        champion: &[u8],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        let tape = serving.clone();
        let mut first = Self::build(&tape, champion)?;
        let mut reg = Vec::with_capacity(first.policy.num_heads());
        for h in first.policy.heads() {
            if !reg.iter().any(|n| n == &h.name) {
                reg.push(h.name.clone());
            }
        }
        first.handle_map = build_handle_map(&reg, first.policy.heads());
        first.generation = 1;
        let cap = max_entities.div_ceil(SHARDS).max(1);
        Ok(Self {
            emb_dim: tape.emb_dim as usize,
            tape,
            shard_cap: cap,
            registry: RwLock::new(reg),
            champion: RwLock::new(Arc::new(first)),
            shards: (0..SHARDS).map(|_| Mutex::new(Shard::empty(cap))).collect(),
            install_lock: Mutex::new(()),
            generation: AtomicU64::new(1),
            events_observed: AtomicU64::new(0),
            install_ok: AtomicU64::new(0),
            install_err: AtomicU64::new(0),
            last_install_ms: AtomicU64::new(0),
        })
    }

    /// Convenience wrapper over [`Self::open`] taking a [`ProjectSpec`].
    ///
    /// # Errors
    /// See [`Self::open`].
    pub fn new(
        serving: &ProjectSpec,
        champion: &[u8],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        Self::open(&serving.events, champion, max_entities)
    }

    /// Load a self-describing safetensors checkpoint, map the serving `tape` onto its embedded
    /// `input_schema`, and plan every head directly from its metadata and tensors (generation `0`).
    fn build(tape: &EventSchema, bytes: &[u8]) -> Result<Champion, PolicyError> {
        let (parsed, blob) = split_safetensors(bytes).map_err(|_| {
            PolicyError::InvalidShape("unsupported checkpoint format: expected safetensors".into())
        })?;
        check_head_kinds(&parsed)?;
        let (act_mask, mask) = parse_mask(&parsed)?;
        let (policy, input) = RuntimePolicy::from_parsed(&parsed, blob, 0)?;
        let heads = policy.heads();
        let widths: Vec<usize> = heads.iter().map(|h| h.num_actions).collect();
        let ext = head_ext::parse(&parsed, blob, policy.hidden(), &widths)?;
        let mut plans = Vec::with_capacity(heads.len());
        let mut off = 0usize;
        for (k, (h, e)) in heads.iter().zip(ext).enumerate() {
            let bad = |what: &str| {
                PolicyError::InvalidShape(format!("champion head {k} (`{}`): {what}", h.name))
            };
            let out = match h.kind {
                HeadKind::BinarySigmoid => Out::Bool,
                HeadKind::Continuous => Out::Number,
                HeadKind::Rank => Out::Score,
                HeadKind::Discrete | HeadKind::Listwise => {
                    let n = u16::try_from(h.num_actions).map_err(|_| bad("too many choices"))?;
                    Out::Choices(n)
                }
            };
            let act = matches!(out, Out::Choices(_));
            if e.temperature.is_some() && !(act || out == Out::Bool) {
                return Err(bad("temperature needs a bool or act head"));
            }
            if (e.q.is_some() || e.v.is_some()) && !act {
                return Err(bad("q/v need an act head"));
            }
            if e.v.is_some() && e.q.is_none() {
                return Err(bad("v without q"));
            }
            let mut levels = Vec::new();
            let quant = match e.quantiles {
                None => None,
                Some((lv, mono)) => {
                    if out != Out::Number {
                        return Err(bad("quantiles need a continuous head"));
                    }
                    if lv.is_empty() || widths[k] != lv.len() {
                        return Err(bad("quantile head width != number of levels"));
                    }
                    if !lv.iter().all(|q| q.is_finite() && *q > 0.0 && *q < 1.0)
                        || !lv.windows(2).all(|w| w[0] < w[1])
                    {
                        return Err(bad("quantile levels must be strictly increasing in (0, 1)"));
                    }
                    levels = lv;
                    Some(mono)
                }
            };
            let width = match out {
                Out::Bool | Out::Score => 1,
                Out::Number => quant.map_or(1, |_| levels.len()),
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
                out,
                levels,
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
            mask,
            tape_dim: tape.obs_dim as usize,
            act_mask,
            qv: plans.iter().any(|p| p.q.is_some()),
            policy,
            generation: 0,
            plans,
            handle_map: Vec::new(),
            cache_width: off.max(1),
        })
    }

    fn current(&self) -> Arc<Champion> {
        Arc::clone(
            &self
                .champion
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    /// Finalize `ch`'s handle map against the registry and assign the next generation.
    fn prepare_install(&self, mut ch: Champion) -> Arc<Champion> {
        let mut reg = self
            .registry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for h in ch.policy.heads() {
            if !reg.iter().any(|n| n == &h.name) {
                reg.push(h.name.clone());
            }
        }
        ch.handle_map = build_handle_map(&reg, ch.policy.heads());
        let next = self.generation.load(Ordering::Relaxed) + 1;
        ch.generation = next;
        Arc::new(ch)
    }

    /// Hot-reload a new self-describing champion (every entity state restarts; replay recent
    /// events with [`Self::warm`] or use [`Self::install_with_warmup`]). Input layout and head
    /// set may add, remove, or reorder fields and heads with zero downtime: existing [`Head`] /
    /// [`Act`] handles continue resolving by name.
    ///
    /// # Errors
    /// A bad checkpoint; the currently serving champion stays live and [`MindStats::install_err`]
    /// increments.
    pub fn install(&self, champion: &[u8]) -> Result<u64, PolicyError> {
        let ch = match Self::build(&self.tape, champion) {
            Ok(c) => c,
            Err(e) => {
                self.install_err.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
        let _guard = lock(&self.install_lock);
        let arc_ch = self.prepare_install(ch);
        let generation = arc_ch.generation;
        {
            let mut w = self
                .champion
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *w = arc_ch;
        }
        self.generation.store(generation, Ordering::Relaxed);
        self.install_ok.fetch_add(1, Ordering::Relaxed);
        self.last_install_ms.store(now_ms(), Ordering::Relaxed);
        Ok(generation)
    }

    /// Hot-reload `champion` with pre-warmed shard state: replays `recent` into staged shards
    /// off the hot path (live traffic keeps reading the current champion without blocking), then
    /// atomically swaps the champion and all shards so live traffic immediately reads warmed
    /// predictions.
    ///
    /// # Errors
    /// A bad checkpoint; the currently serving champion stays live and [`MindStats::install_err`]
    /// increments.
    pub fn install_with_warmup<E: Event>(
        &self,
        champion: &[u8],
        recent: &[E],
    ) -> Result<u64, PolicyError> {
        let ch = match Self::build(&self.tape, champion) {
            Ok(c) => c,
            Err(e) => {
                self.install_err.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
        let _guard = lock(&self.install_lock);
        let arc_ch = self.prepare_install(ch);
        let generation = arc_ch.generation;
        let mut staged: Vec<Shard> = (0..SHARDS)
            .map(|_| {
                let mut sh = Shard::empty(self.shard_cap);
                sh.ensure(&arc_ch, self.emb_dim);
                sh
            })
            .collect();
        for e in recent {
            if e.global() || arc_ch.kind(e.kind()).is_err() {
                continue;
            }
            let entity = e.entity();
            let sh = &mut staged[Self::shard_of(entity)];
            let _ = Self::step(&arc_ch, sh, entity, tenant_id(entity), e);
        }
        {
            let mut w = self
                .champion
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *w = arc_ch;
            for (dst, src) in self.shards.iter().zip(staged) {
                *lock(dst) = src;
            }
        }
        self.generation.store(generation, Ordering::Relaxed);
        self.install_ok.fetch_add(1, Ordering::Relaxed);
        self.last_install_ms.store(now_ms(), Ordering::Relaxed);
        Ok(generation)
    }

    /// Generation serving now (bumps on every [`Self::install`] / [`Self::install_with_warmup`]).
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

    /// Lock-free runtime statistics snapshot.
    #[must_use]
    pub fn stats(&self) -> MindStats {
        MindStats {
            generation: self.generation.load(Ordering::Relaxed),
            events_observed: self.events_observed.load(Ordering::Relaxed),
            install_ok: self.install_ok.load(Ordering::Relaxed),
            install_err: self.install_err.load(Ordering::Relaxed),
            last_install_ms: self.last_install_ms.load(Ordering::Relaxed),
        }
    }

    /// Resolve an outcome or rank head by name (stable across hot reloads).
    #[must_use]
    pub fn head(&self, name: &str) -> Option<Head> {
        let ch = self.current();
        let plan_idx = ch.policy.heads().iter().position(|h| h.name == name)?;
        if matches!(ch.plans.get(plan_idx)?.out, Out::Choices(_)) {
            return None;
        }
        let reg = self
            .registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let idx = reg.iter().position(|n| n == name)?;
        u16::try_from(idx).ok().map(Head)
    }

    /// Resolve an act head by name (stable across hot reloads).
    #[must_use]
    pub fn act(&self, name: &str) -> Option<Act> {
        let ch = self.current();
        let plan_idx = ch.policy.heads().iter().position(|h| h.name == name)?;
        if !matches!(ch.plans.get(plan_idx)?.out, Out::Choices(_)) {
            return None;
        }
        let reg = self
            .registry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let idx = reg.iter().position(|n| n == name)?;
        u16::try_from(idx).ok().map(Act)
    }

    #[inline]
    fn shard_of(key: u64) -> usize {
        ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize) % SHARDS
    }

    /// Step `key`'s state in `sh` (built for `ch`) with `e` as recurrence unit `tenant`, and
    /// cache every head; returns the slot and `dt` (seconds since `key`'s previous event; `0`
    /// allocations).
    fn step<E: Event>(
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
            ..
        } = sh;
        let cw = *cw;
        let io = StepIo {
            tape,
            obs,
            emb,
            scratch,
            tenant,
            dt_s,
        };
        Self::step_state(ch, io, &mut states[s], &mut cache[s * cw..(s + 1) * cw], e)?;
        Ok((s, dt_s))
    }

    /// Step `state` with `e` (as recurrence unit `io.tenant`, `io.dt_s` seconds after its
    /// previous event), and cache every head into `cache` (`0` allocations).
    fn step_state<E: Event>(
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
        };
        let plans = &ch.plans;
        ch.policy.step_event(obs, &ev, state, scratch, |h, out| {
            if let Some(p) = plans.get(h) {
                p.write(out, cache);
            }
        })?;
        if ch.qv {
            if let Some(x) = ch.policy.features(state) {
                for p in plans {
                    p.write_qv(x, cache);
                }
            }
        }
        Ok(())
    }

    /// Step the event's entity once; every head's output is cached for [`Self::p`] /
    /// [`Self::choose`] / [`Self::decide`]. A global event ([`Event::global`]) is a clean no-op.
    /// With `act_mask = "decision"` the features it reads have the event kind's act choice slots
    /// zeroed. 0 allocations once built.
    ///
    /// # Errors
    /// A policy step failure or an event kind the champion does not know.
    pub fn observe<E: Event>(&self, e: &E) -> Result<(), PolicyError> {
        if e.global() {
            return Ok(());
        }
        let ch = self.current();
        // Refuse an unknown kind before any state moves.
        ch.kind(e.kind())?;
        let entity = e.entity();
        {
            let mut guard = lock(&self.shards[Self::shard_of(entity)]);
            let sh = &mut *guard;
            sh.ensure(&ch, self.emb_dim);
            let tenant = tenant_id(entity);
            Self::step(&ch, sh, entity, tenant, e)?;
        }
        self.events_observed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Parse one JSONL row in `fmt` against this runtime's serving [`EventSchema`] and observe
    /// it ([`crate::event::parse_row`] + [`Self::observe`]).
    ///
    /// # Errors
    /// A bad row, unknown kind/variant, wrong field type, or a policy step failure.
    pub fn observe_json(&self, fmt: &RowFormat, line: &str) -> Result<(), String> {
        let ev = crate::event::parse_row(&self.tape, fmt, line)?;
        self.observe(&ev).map_err(|e| e.to_string())
    }

    /// Score `candidates` for `entity` without advancing its state: each candidate is stepped
    /// from the entity's current state (a fresh one before its first event) on a scratch copy,
    /// as the entity's next event, and `head`'s value as [`Self::p`] reads it goes to `out[k]`
    /// (NaN when not finite). The entity's state and cache are untouched.
    /// A candidate's own `entity()` and `global()` are ignored. Returns how many were
    /// scored, `min(candidates.len(), out.len())`. 0 allocations once built.
    ///
    /// # Errors
    /// `head` is not an outcome or rank head in the serving champion, or a policy step fails.
    pub fn score_candidates<E: Event>(
        &self,
        entity: u64,
        candidates: &[E],
        head: Head,
        out: &mut [f32],
    ) -> Result<usize, PolicyError> {
        let h = usize::from(head.0);
        let ch = self.current();
        let Some(plan) = ch.plan(h).filter(|p| !matches!(p.out, Out::Choices(_))) else {
            return Err(PolicyError::InvalidShape(format!(
                "head {h} is not an outcome or rank head"
            )));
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
                tenant,
                dt_s,
            };
            Self::step_state(&ch, io, state, cand_cache, c)?;
            let v = plan.primary(cand_cache);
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
    /// `None` before the entity's first event, or when the handle is absent from that champion.
    #[inline]
    fn read<R>(
        &self,
        handle: usize,
        entity: u64,
        f: impl FnOnce(&Plan, &[f32]) -> Option<R>,
    ) -> Option<R> {
        let sh = lock(&self.shards[Self::shard_of(entity)]);
        let s = sh.clock.get(entity)?;
        let p = sh.ch.as_ref()?.plan(handle)?;
        f(p, sh.cache_of(s))
    }

    /// The cached value of an outcome or rank head for `entity` (P(true) for bool outcomes, the
    /// prediction for numbers: the median of a quantile head, raw score for rank heads); `None`
    /// before the entity's first event or if the head is absent from the serving champion.
    #[must_use]
    pub fn p(&self, head: Head, entity: u64) -> Option<f32> {
        self.read(usize::from(head.0), entity, |p, c| {
            if matches!(p.out, Out::Choices(_)) {
                return None;
            }
            let v = p.primary(c);
            v.is_finite().then_some(v)
        })
    }

    /// The quantile levels the current champion exports for `head`; `None` when it exports none.
    #[must_use]
    pub fn levels(&self, head: Head) -> Option<Vec<f64>> {
        let ch = self.current();
        let p = ch.plan(usize::from(head.0))?;
        p.quant?;
        Some(p.levels.clone())
    }

    /// The level-`q` quantile of a quantile head (linear between the exported levels, clamped
    /// to the outer ones); `None` unless the champion exports the head's quantiles.
    #[must_use]
    pub fn quantile(&self, head: Head, entity: u64, q: f32) -> Option<f32> {
        self.read(usize::from(head.0), entity, |p, c| {
            p.quant?;
            let v = interp(&p.levels, p.quantile_values(c), q);
            v.is_finite().then_some(v)
        })
    }

    /// The `[lo, hi]` quantile interval of a quantile head (see [`Self::quantile`]).
    #[must_use]
    pub fn interval(&self, head: Head, entity: u64, lo: f32, hi: f32) -> Option<(f32, f32)> {
        self.read(usize::from(head.0), entity, |p, c| {
            p.quant?;
            let vals = p.quantile_values(c);
            let (a, b) = (interp(&p.levels, vals, lo), interp(&p.levels, vals, hi));
            (a.is_finite() && b.is_finite()).then_some((a, b))
        })
    }

    /// Copy a quantile head's values (one per exported level, non-decreasing) into `out`;
    /// returns how many levels the head has.
    #[must_use]
    pub fn quantiles(&self, head: Head, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read(usize::from(head.0), entity, |p, c| {
            p.quant?;
            let vals = p.quantile_values(c);
            let k = vals.len().min(out.len());
            out[..k].copy_from_slice(&vals[..k]);
            Some(vals.len())
        })
    }

    /// Score every choice of `act` for `entity` into `out` and return the best index: Q(s, a)
    /// when the champion exports Q for the act, else the policy logits.
    #[must_use]
    pub fn choose(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<u16> {
        self.read(usize::from(act.0), entity, |p, c| {
            let Out::Choices(n) = p.out else { return None };
            let n = usize::from(n);
            let base = if p.q.is_some() { p.off + n } else { p.off };
            let scores = &c[base..base + n];
            let k = n.min(out.len());
            out[..k].copy_from_slice(&scores[..k]);
            argmax(scores)
        })
    }

    /// Pick a choice of `act` for `entity` in one shard lock with 0 heap allocations: when
    /// `probs_out` is non-empty, writes the policy `softmax(logits / T)` into `probs_out`; takes
    /// the best choice (Q-argmax if Q is exported, else logit-argmax), applies
    /// [`crate::rank::epsilon_greedy`] at `eps`, and returns [`Decision`].
    #[must_use]
    pub fn decide(
        &self,
        act: Act,
        entity: u64,
        eps: f64,
        rng: &mut Rng,
        probs_out: &mut [f32],
    ) -> Option<Decision> {
        let (best, n) = self.read(usize::from(act.0), entity, |p, c| {
            let Out::Choices(n) = p.out else { return None };
            let n = usize::from(n);
            if !probs_out.is_empty() {
                let logits = &c[p.off..p.off + n];
                crate::multihead::listwise_probs_into(logits, n, probs_out);
            }
            let base = if p.q.is_some() { p.off + n } else { p.off };
            let scores = &c[base..base + n];
            let best = usize::from(argmax(scores)?);
            Some((best, n))
        })?;
        let (index, propensity) = crate::rank::epsilon_greedy(best, n, eps, rng)?;
        Some(Decision { index, propensity })
    }

    /// Propose one of `offers` with rank `head` at exploration rate `eps` (delegates to
    /// [`crate::rank::rank_propose`]).
    ///
    /// # Errors
    /// `head` is not an outcome or rank head, or a policy step fails.
    pub fn rank<E: Event>(
        &self,
        head: Head,
        want: Option<&E>,
        offers: &[E],
        eps: f64,
        rng: &mut Rng,
    ) -> Result<Option<(usize, f64)>, PolicyError> {
        crate::rank::rank_propose(self, want, offers, head, eps, rng)
    }

    /// The policy logits `/ T` of `act` for `entity` into `out` (with or without Q); returns
    /// the number of choices. A factored act's are every factor's, concatenated: each factor's
    /// policy is the softmax of its own slice.
    #[must_use]
    pub fn logits(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read(usize::from(act.0), entity, |p, c| {
            let Out::Choices(n) = p.out else { return None };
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
        self.read(usize::from(act.0), entity, |p, c| {
            let Out::Choices(n) = p.out else { return None };
            let n = usize::from(n);
            let logits = &c[p.off..p.off + n];
            crate::multihead::listwise_probs_into(logits, n, out);
            Some(n)
        })
    }

    /// V(s) of `act` for `entity`; `None` unless the champion exports Q for the act.
    #[must_use]
    pub fn value(&self, act: Act, entity: u64) -> Option<f32> {
        self.read(usize::from(act.0), entity, |p, c| {
            let Out::Choices(n) = p.out else { return None };
            p.q.as_ref()?;
            let v = c[p.off + 2 * usize::from(n)];
            v.is_finite().then_some(v)
        })
    }

    /// The advantage `Q(s, a) - V(s)` of every choice of `act` into `out`; returns V(s).
    /// `None` unless the champion exports Q for the act.
    #[must_use]
    pub fn advantage(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<f32> {
        self.read(usize::from(act.0), entity, |p, c| {
            let Out::Choices(n) = p.out else { return None };
            p.q.as_ref()?;
            let n = usize::from(n);
            let (qs, v) = (&c[p.off + n..p.off + 2 * n], c[p.off + 2 * n]);
            for (o, &q) in out.iter_mut().zip(qs) {
                *o = q - v;
            }
            v.is_finite().then_some(v)
        })
    }
}

fn build_handle_map(reg: &[String], heads: &[DecisionHead]) -> Vec<Option<usize>> {
    reg.iter()
        .map(|name| heads.iter().position(|h| &h.name == name))
        .collect()
}
