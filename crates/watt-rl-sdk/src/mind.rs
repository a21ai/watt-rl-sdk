//! `Mind`: zero-allocation serving runtime over 16 CLOCK-evicted entity shards and a hot-swappable
//! self-describing safetensors champion (`MinGRU` or `DeltaNet`).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use watt_train_schema::export as key;
use watt_train_schema::input::{
    pool_ref_latent, ColumnMap, ObsMask, GLOBAL_ENTITY_ID, MAX_REF_SLOTS, REF_CTX_DIM,
};
use watt_train_schema::outcome::{Query, ValueType};
use watt_train_schema::spec::{EventSchema, ProjectSpec, RowFormat};

use crate::deltanet::{split_safetensors, DeltaNetState, ParsedHeader};
use crate::event::Event;
use crate::events::EventInput;
use crate::head_ext::{self, JepaDynamics, Monotone};
use crate::math::{binary_prob, symexp};
use crate::multihead::{DecisionHead, HeadKind};
use crate::policy::{MinGruState, PolicyError, WAVE_BATCH};
use crate::rng::Rng;
use crate::runtime::{AdaptiveLoops, RuntimePolicy, RuntimeState, StateAccess, WaveBufs};

pub const SHARDS: usize = 16;
const MAX_PLAN_DEPTH: usize = 4;
const MAX_PLAN_ACTIONS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Head(pub u16);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Act(pub u16);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decision {
    pub index: usize,
    pub propensity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MindStats {
    pub generation: u64,
    pub events_observed: u64,
    pub install_ok: u64,
    pub install_err: u64,
    pub last_install_ms: u64,
}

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

/// Deterministic synthetic MinGRU champion for `spec` (hidden 8), for latency checks and tests.
#[must_use]
pub fn synthetic_champion(spec: &ProjectSpec, extra: &[(String, String)]) -> Vec<u8> {
    use std::fmt::Write as _;
    const HID: usize = 8;
    let input = spec.input_schema();
    let obs = input.dim as usize;
    let t = |name: String, shape: Vec<usize>, scale: f32, seed: usize| {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| (((i * 37 + seed * 11) % 17) as f32 / 17.0 - 0.5) * scale)
            .collect();
        (name, shape, data)
    };
    let heads: Vec<(usize, &str)> = spec
        .outcomes
        .iter()
        .map(|o| match Query::parse(&o.query).map(|q| q.value_type()) {
            Ok(ValueType::Bool) => (2, "binary"),
            _ => (o.quantiles.len().max(1), "continuous"),
        })
        .chain(spec.acts.iter().map(|a| (a.width(), "discrete")))
        .chain(spec.ranks.iter().map(|_| (1, "rank")))
        .collect();
    let mut tensors = vec![
        t("enc.weight".into(), vec![obs, HID], 0.8, 1),
        t("enc.bias".into(), vec![HID], 0.2, 2),
        t("layers.0.mingru.weight".into(), vec![HID, 3 * HID], 0.5, 3),
        t("layers.0.mingru.bias".into(), vec![3 * HID], 0.1, 4),
    ];
    for (k, &(width, _)) in heads.iter().enumerate() {
        tensors.push(t(key::actor_weight(k), vec![HID, width], 1.5, 5 + k));
        tensors.push(t(key::actor_bias(k), vec![width], 0.3, 9 + k));
    }
    let mut extra_meta = String::new();
    let has_ev = extra.iter().any(|(k, v)| k == "event_tokens" && v == "1");
    let ref_dim = spec.events.ref_slots.len() * REF_CTX_DIM;
    if has_ev || ref_dim > 0 {
        let (txt, types) = (spec.events.emb_dim as usize, spec.events.kinds.len().max(1));
        tensors.extend([
            t("event.type_emb".into(), vec![types, HID], 0.4, 40),
            t("event.dt.weight".into(), vec![9, HID], 0.2, 41),
            t("event.dt.bias".into(), vec![HID], 0.1, 42),
        ]);
        if txt > 0 {
            tensors.push(t("event.txt.weight".into(), vec![txt, HID], 2.0, 43));
        }
        if ref_dim > 0 {
            tensors.push(t(key::EVENT_REF_WEIGHT.into(), vec![ref_dim, HID], 1.2, 44));
        }
        if !has_ev {
            extra_meta.push_str(",\"event_tokens\":\"1\"");
        }
        let _ = write!(
            extra_meta,
            ",\"event_v_type\":\"{types}\",\"event_v_ent\":\"0\",\"event_txt_dim\":\"{txt}\",\
             \"event_dt_scales\":\"4\""
        );
        if ref_dim > 0 {
            let _ = write!(
                extra_meta,
                ",\"{}\":\"{ref_dim}\",\"{}\":\"{REF_CTX_DIM}\"",
                key::EVENT_REF_DIM,
                key::EVENT_REF_CTX_DIM
            );
        }
    }
    let kinds: Vec<&str> = heads.iter().map(|h| h.1).collect();
    let mut hdr = format!(
        "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"{obs}\",\"hidden\":\"{HID}\",\
         \"layers\":\"1\",\"loops\":\"1\",\"head_names\":\"{}\",\"head_kinds\":\"{}\"",
        spec.head_names().join(","),
        kinds.join(",")
    );
    crate::deltanet::push_input_schema(&mut hdr, &input);
    if extra
        .iter()
        .any(|(k, v)| k == key::ACT_MASK && v == key::ACT_MASK_DECISION)
        && !extra.iter().any(|(k, _)| k == key::OBS_MASK)
    {
        let _ = write!(
            hdr,
            ",\"{}\":\"{}\"",
            key::OBS_MASK,
            spec.obs_mask(&input).to_json()
        );
    }
    for (k, v) in extra {
        let _ = write!(hdr, ",\"{k}\":\"{v}\"");
    }
    hdr.push_str(&extra_meta);
    crate::deltanet::serialize_safetensors(hdr, &tensors)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Out {
    Bool,
    Number,
    Choices(u16),
    Score,
}

#[derive(Debug)]
struct Plan {
    out: Out,
    levels: Vec<f64>,
    off: usize,
    temp: Option<f32>,
    quant: Option<Monotone>,
    q: Option<DecisionHead>,
    v: Option<DecisionHead>,
    dyn_model: Option<JepaDynamics>,
}

impl Plan {
    #[inline]
    fn write(&self, out: &[f32], cache: &mut [f32]) {
        let o = self.off;
        match self.out {
            Out::Bool => {
                cache[o] = match (self.temp, out) {
                    (None, _) => binary_prob(out),
                    (Some(t), [z]) => binary_prob(&[z / t]),
                    (Some(t), [a, b, ..]) => binary_prob(&[a / t, b / t]),
                    (Some(_), []) => f32::NAN,
                };
            }
            Out::Number => match self.quant {
                None => cache[o] = symexp(out.get(out.len() / 2).copied().unwrap_or(f32::NAN)),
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
            None => {
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let (mut num, mut den) = (0.0f32, 0.0f32);
                for (&l, &qv) in logits.iter().zip(qs.iter()) {
                    let w = (l - max).exp();
                    num += w * qv;
                    den += w;
                }
                num / den
            }
        };
    }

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

    #[inline]
    fn choice_scores<'a>(&self, cache: &'a [f32], n: usize) -> &'a [f32] {
        &cache[self.off..self.off + n]
    }
}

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
    vals[i - 1] + (q - lv(i - 1)) / (lv(i) - lv(i - 1)) * (vals[i] - vals[i - 1])
}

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
    handle_map: Vec<Option<usize>>,
    cache_width: usize,
    qv: bool,
    act_mask: bool,
    map: ColumnMap,
    mask: ObsMask,
    tape_dim: usize,
    model_ref_slots: usize,
}

impl Champion {
    #[inline]
    fn kind(&self, k: u16) -> Result<u16, PolicyError> {
        self.map.kind(k).ok_or_else(|| {
            PolicyError::InvalidShape(format!("event kind {k} is not one the champion knows"))
        })
    }

    #[inline]
    fn input<E: Event>(
        &self,
        e: &E,
        tape: &mut [f32],
        obs: &mut [f32],
    ) -> Result<u16, PolicyError> {
        let kind = self.kind(e.kind())?;
        if self.map.is_identity() && self.map.dim() == obs.len() && self.tape_dim == obs.len() {
            let n = E::OBS_DIM.min(obs.len());
            e.encode(&mut obs[..n]);
            obs[n..].fill(0.0);
        } else {
            let n = E::OBS_DIM.min(tape.len());
            e.encode(&mut tape[..n]);
            tape[n..].fill(0.0);
            self.map.gather(tape, obs);
        }
        self.mask.apply(obs, kind, false, self.act_mask);
        Ok(kind)
    }

    #[inline]
    fn plan_idx(&self, handle: usize) -> Option<(usize, &Plan)> {
        let idx = (*self.handle_map.get(handle)?)?;
        Some((idx, self.plans.get(idx)?))
    }

    #[inline]
    fn plan(&self, handle: usize) -> Option<&Plan> {
        self.plan_idx(handle).map(|(_, p)| p)
    }
}

fn parse_mask(h: &ParsedHeader) -> Result<(bool, ObsMask), PolicyError> {
    match h.meta.get(key::ACT_MASK).map(String::as_str) {
        None => Ok((false, ObsMask::default())),
        Some(key::ACT_MASK_DECISION) => {
            let raw = h.meta.get(key::OBS_MASK).ok_or_else(|| {
                PolicyError::InvalidShape(
                    "act_mask `decision` requires embedded obs_mask metadata".into(),
                )
            })?;
            Ok((
                true,
                ObsMask::from_json(raw).map_err(PolicyError::InvalidShape)?,
            ))
        }
        Some(o) => Err(PolicyError::InvalidShape(format!("unknown act_mask `{o}`"))),
    }
}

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

#[derive(Default)]
struct Clock {
    slots: Slots,
    keys: Vec<u64>,
    referenced: Vec<bool>,
    hand: usize,
}

impl Clock {
    fn new(cap: usize) -> Self {
        Self {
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

#[derive(Default)]
struct Shard {
    generation: u64,
    ch: Option<Arc<Champion>>,
    cap: usize,
    cw: usize,
    clock: Clock,
    states: Vec<RuntimeState>,
    last_ts: Vec<i64>,
    cache: Vec<f32>,
    ctx_cur: Vec<f32>,
    ctx_cur_ts: Vec<i64>,
    ctx_prev: Vec<f32>,
    ctx_prev_ts: Vec<i64>,
    tape: Vec<f32>,
    obs: Vec<f32>,
    emb: Vec<u8>,
    scratch: Vec<f32>,
    cand: Vec<RuntimeState>,
    cand_cache: Vec<f32>,
    plan_h: Vec<f32>,
    plan_u: Vec<f32>,
}

impl Shard {
    fn empty(cap: usize) -> Self {
        Self {
            cap,
            cw: 1,
            ..Self::default()
        }
    }

    fn ensure(&mut self, ch: &Arc<Champion>, emb_dim: usize) {
        if self.generation == ch.generation {
            return;
        }
        let (p, cap) = (&ch.policy, self.cap);
        let width = (0..p.num_heads())
            .filter_map(|h| p.head_output_dim(h))
            .max()
            .unwrap_or(1)
            .max(1);
        self.generation = ch.generation;
        self.ch = Some(Arc::clone(ch));
        self.cw = ch.cache_width;
        self.clock = Clock::new(cap);
        self.states = (0..cap).map(|_| p.new_state()).collect();
        self.last_ts = vec![0; cap];
        self.cache = vec![f32::NAN; cap * self.cw];
        if ch.model_ref_slots > 0 {
            self.ctx_cur = vec![0.0; cap * REF_CTX_DIM];
            self.ctx_cur_ts = vec![i64::MIN; cap];
            self.ctx_prev = vec![0.0; cap * REF_CTX_DIM];
            self.ctx_prev_ts = vec![i64::MIN; cap];
        } else {
            self.ctx_cur.clear();
            self.ctx_cur_ts.clear();
            self.ctx_prev.clear();
            self.ctx_prev_ts.clear();
        }
        self.tape = vec![0.0; ch.tape_dim];
        self.obs = vec![0.0; p.input_dim()];
        self.emb = Vec::with_capacity(emb_dim);
        self.scratch = vec![0.0; width];
        self.cand = vec![p.new_state()];
        self.cand_cache = vec![f32::NAN; self.cw];
        let max_dyn_h = ch
            .plans
            .iter()
            .filter_map(|pl| pl.dyn_model.as_ref().map(|d| d.dyn_h))
            .max()
            .unwrap_or(0);
        if max_dyn_h > 0 {
            self.plan_h = vec![0.0; MAX_PLAN_DEPTH * p.hidden()];
            self.plan_u = vec![0.0; max_dyn_h];
        } else {
            self.plan_h.clear();
            self.plan_u.clear();
        }
    }

    fn slot(&mut self, key: u64, ts_ms: i64) -> (usize, f32) {
        let (s, fresh) = self.clock.slot(key);
        let dt = if fresh {
            self.states[s].reset();
            let cw = self.cw;
            self.cache[s * cw..(s + 1) * cw].fill(f32::NAN);
            if !self.ctx_cur_ts.is_empty() {
                self.ctx_cur_ts[s] = i64::MIN;
                self.ctx_prev_ts[s] = i64::MIN;
                self.ctx_cur[s * REF_CTX_DIM..(s + 1) * REF_CTX_DIM].fill(0.0);
                self.ctx_prev[s * REF_CTX_DIM..(s + 1) * REF_CTX_DIM].fill(0.0);
            }
            0.0
        } else {
            gap_s(self.last_ts[s], ts_ms)
        };
        self.last_ts[s] = ts_ms;
        (s, dt)
    }

    #[inline]
    fn read_ref_ctx(&self, key: u64, query_ts: i64, dst: &mut [f32]) {
        if self.ctx_cur_ts.is_empty() {
            return;
        }
        let Some(s) = self.clock.get(key) else {
            return;
        };
        let off = s * REF_CTX_DIM;
        if self.ctx_cur_ts[s] != i64::MIN && self.ctx_cur_ts[s] < query_ts {
            dst.copy_from_slice(&self.ctx_cur[off..off + REF_CTX_DIM]);
        } else if self.ctx_prev_ts[s] != i64::MIN && self.ctx_prev_ts[s] < query_ts {
            dst.copy_from_slice(&self.ctx_prev[off..off + REF_CTX_DIM]);
        }
    }

    #[inline]
    fn write_ref_ctx(&mut self, s: usize, ts_ms: i64, z: &[f32; REF_CTX_DIM]) {
        if self.ctx_cur_ts.is_empty() {
            return;
        }
        let off = s * REF_CTX_DIM;
        if self.ctx_cur_ts[s] != i64::MIN && self.ctx_cur_ts[s] < ts_ms {
            self.ctx_prev_ts[s] = self.ctx_cur_ts[s];
            self.ctx_prev[off..off + REF_CTX_DIM]
                .copy_from_slice(&self.ctx_cur[off..off + REF_CTX_DIM]);
        }
        self.ctx_cur_ts[s] = ts_ms;
        self.ctx_cur[off..off + REF_CTX_DIM].copy_from_slice(z);
    }

    #[inline]
    fn cache_of(&self, s: usize) -> &[f32] {
        &self.cache[s * self.cw..(s + 1) * self.cw]
    }
}

struct StepIo<'a> {
    tape: &'a mut [f32],
    obs: &'a mut [f32],
    emb: &'a mut Vec<u8>,
    scratch: &'a mut [f32],
    ref_ctx: Option<&'a [f32]>,
    tenant: u32,
    dt_s: f32,
}

struct WaveScratch {
    generation: u64,
    bufs: WaveBufs,
    tape: Vec<f32>,
    obs: Vec<f32>,
    emb: Vec<u8>,
    ref_buf: Box<[[f32; MAX_REF_SLOTS * REF_CTX_DIM]; WAVE_BATCH]>,
    head_out: Vec<f32>,
}

impl WaveScratch {
    fn new() -> Self {
        Self {
            generation: 0,
            bufs: WaveBufs::default(),
            tape: Vec::new(),
            obs: Vec::new(),
            emb: Vec::new(),
            ref_buf: Box::new([[0.0; MAX_REF_SLOTS * REF_CTX_DIM]; WAVE_BATCH]),
            head_out: Vec::new(),
        }
    }

    fn ensure(&mut self, ch: &Champion, emb_dim: usize) {
        if self.generation == ch.generation {
            return;
        }
        self.generation = ch.generation;
        self.bufs.ensure(&ch.policy);
        let obs_len = WAVE_BATCH * ch.policy.input_dim();
        if self.tape.len() < ch.tape_dim {
            self.tape.resize(ch.tape_dim, 0.0);
        }
        if self.obs.len() < obs_len {
            self.obs.resize(obs_len, 0.0);
        }
        let emb_cap = WAVE_BATCH * emb_dim;
        if self.emb.capacity() < emb_cap {
            self.emb.reserve(emb_cap - self.emb.len());
        }
        let max_head = ch
            .policy
            .heads()
            .iter()
            .map(|h| h.num_actions)
            .max()
            .unwrap_or(1);
        if self.head_out.len() < max_head {
            self.head_out.resize(max_head, 0.0);
        }
    }
}

struct MindShardAccess<'a> {
    mind: &'a Mind,
    gen: u64,
    ents: [u64; WAVE_BATCH],
    slots: [usize; WAVE_BATCH],
}

impl MindShardAccess<'_> {
    #[inline]
    fn resolve_slot(sh: &Shard, ent: u64, cached: &mut usize) -> Option<usize> {
        let s = sh.clock.get(ent)?;
        *cached = s;
        Some(s)
    }
}

impl StateAccess<DeltaNetState> for MindShardAccess<'_> {
    #[inline]
    fn with_state(&mut self, idx: usize, f: impl FnOnce(&mut DeltaNetState)) {
        let ent = self.ents[idx];
        let mut g = lock(&self.mind.shards[Mind::shard_of(ent)]);
        if g.generation != self.gen {
            return;
        }
        let Some(slot) = Self::resolve_slot(&g, ent, &mut self.slots[idx]) else {
            return;
        };
        if let RuntimeState::DeltaNet(st) = &mut g.states[slot] {
            f(st);
        }
    }
}

impl StateAccess<MinGruState> for MindShardAccess<'_> {
    #[inline]
    fn with_state(&mut self, idx: usize, f: impl FnOnce(&mut MinGruState)) {
        let ent = self.ents[idx];
        let mut g = lock(&self.mind.shards[Mind::shard_of(ent)]);
        if g.generation != self.gen {
            return;
        }
        let Some(slot) = Self::resolve_slot(&g, ent, &mut self.slots[idx]) else {
            return;
        };
        if let RuntimeState::Recurrent(st) = &mut g.states[slot] {
            f(st);
        }
    }
}

#[inline]
fn gap_s(prev_ms: i64, ts_ms: i64) -> f32 {
    ts_ms.saturating_sub(prev_ms).max(0) as f32 / 1000.0
}

#[inline]
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}
#[inline]
fn rlock<T>(m: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    m.read().unwrap_or_else(PoisonError::into_inner)
}
#[inline]
fn wlock<T>(m: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    m.write().unwrap_or_else(PoisonError::into_inner)
}

/// Zero-allocation serving runtime over 16 entity shards and a hot-swappable champion.
pub struct Mind {
    tape: EventSchema,
    emb_dim: usize,
    shard_cap: usize,
    registry: RwLock<Vec<String>>,
    champion: RwLock<Option<Arc<Champion>>>,
    shards: Vec<Mutex<Shard>>,
    wave_pool: Vec<Mutex<WaveScratch>>,
    install_lock: Mutex<()>,
    generation: AtomicU64,
    ref_slots_active: AtomicUsize,
    ref_slot_map: [AtomicU8; MAX_REF_SLOTS],
    adaptive_min: AtomicU8,
    adaptive_max: AtomicU8,
    adaptive_eps_bits: AtomicU32,
    last_loops: AtomicU8,
    events_observed: AtomicU64,
    install_ok: AtomicU64,
    install_err: AtomicU64,
    last_install_ms: AtomicU64,
}

impl Mind {
    /// Cold-start runtime with no champion loaded yet (`generation == 0`): `observe` is a
    /// zero-alloc no-op, `p`/`decide`/`rank`/`head`/`act` return `None`, and [`Self::install`] /
    /// `ChampionWatcher::attach` hot-swaps in Gen 1 seamlessly with zero downtime.
    #[must_use]
    pub fn empty(serving: &EventSchema, max_entities: usize) -> Self {
        let tape = serving.clone();
        let cap = max_entities.div_ceil(SHARDS).max(1);
        Self {
            emb_dim: tape.emb_dim as usize,
            tape,
            shard_cap: cap,
            registry: RwLock::new(Vec::new()),
            champion: RwLock::new(None),
            shards: (0..SHARDS).map(|_| Mutex::new(Shard::empty(cap))).collect(),
            wave_pool: (0..SHARDS)
                .map(|_| Mutex::new(WaveScratch::new()))
                .collect(),
            install_lock: Mutex::new(()),
            generation: AtomicU64::new(0),
            ref_slots_active: AtomicUsize::new(0),
            ref_slot_map: std::array::from_fn(|_| AtomicU8::new(u8::MAX)),
            adaptive_min: AtomicU8::new(0),
            adaptive_max: AtomicU8::new(0),
            adaptive_eps_bits: AtomicU32::new(0),
            last_loops: AtomicU8::new(0),
            events_observed: AtomicU64::new(0),
            install_ok: AtomicU64::new(0),
            install_err: AtomicU64::new(0),
            last_install_ms: AtomicU64::new(0),
        }
    }

    /// Enable adaptive-depth halting on looped trunks (`loops > 1`, `0` heap allocs): runs at
    /// least `min_loops` and halts early up to `max_loops` once the RMS latent delta between
    /// consecutive depth loops drops `<= delta_eps`. Passing `max_loops == 0` disables halting.
    #[must_use]
    pub fn with_adaptive_loops(self, min_loops: u8, max_loops: u8, delta_eps: f32) -> Self {
        self.set_adaptive_loops(min_loops, max_loops, delta_eps);
        self
    }

    /// Update adaptive-depth halting parameters atomically at runtime (`0` locks, `0` allocs).
    pub fn set_adaptive_loops(&self, min_loops: u8, max_loops: u8, delta_eps: f32) {
        let eps = if delta_eps.is_finite() && delta_eps > 0.0 {
            delta_eps
        } else {
            0.0
        };
        self.adaptive_min.store(min_loops, Ordering::Relaxed);
        self.adaptive_eps_bits
            .store(eps.to_bits(), Ordering::Relaxed);
        self.adaptive_max.store(max_loops, Ordering::Release);
    }

    #[inline]
    fn adaptive_cfg(&self) -> Option<AdaptiveLoops> {
        let max_loops = self.adaptive_max.load(Ordering::Acquire);
        (max_loops > 0).then(|| AdaptiveLoops {
            min_loops: self.adaptive_min.load(Ordering::Relaxed),
            max_loops,
            delta_eps: f32::from_bits(self.adaptive_eps_bits.load(Ordering::Relaxed)),
        })
    }

    /// Number of depth loops executed by the most recent [`Self::observe`] call.
    #[inline]
    #[must_use]
    pub fn last_loops(&self) -> u8 {
        self.last_loops.load(Ordering::Relaxed)
    }

    fn publish_ref_meta(&self, ch: &Champion) {
        for (i, slot) in self.ref_slot_map.iter().enumerate() {
            let mapped = ch.map.ref_slot(i as u8).unwrap_or(u8::MAX);
            slot.store(mapped, Ordering::Relaxed);
        }
        self.ref_slots_active
            .store(ch.model_ref_slots, Ordering::Release);
    }

    /// Open a runtime for serving `EventSchema` and self-describing safetensors `champion`.
    ///
    /// # Errors
    /// A bad or non-self-describing checkpoint.
    pub fn open(
        serving: &EventSchema,
        champion: &[u8],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        let mind = Self::empty(serving, max_entities);
        let mut first = Self::build(&mind.tape, champion)?;
        {
            let mut reg = wlock(&mind.registry);
            register_heads(&mut reg, first.policy.heads());
            first.handle_map = build_handle_map(&reg, first.policy.heads());
        }
        first.generation = 1;
        mind.publish_ref_meta(&first);
        *wlock(&mind.champion) = Some(Arc::new(first));
        mind.generation.store(1, Ordering::Release);
        Ok(mind)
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

    fn build(tape: &EventSchema, bytes: &[u8]) -> Result<Champion, PolicyError> {
        let (parsed, blob) = split_safetensors(bytes).map_err(|_| {
            PolicyError::InvalidShape("unsupported checkpoint format: expected safetensors".into())
        })?;
        let (act_mask, mask) = parse_mask(&parsed)?;
        let (policy, input) = RuntimePolicy::from_parsed(&parsed, blob, 0)?;
        let heads = policy.heads();
        let widths: Vec<usize> = heads.iter().map(|h| h.num_actions).collect();
        let ext = head_ext::parse(&parsed, blob, policy.hidden(), &widths)?;
        let (mut plans, mut off) = (Vec::with_capacity(heads.len()), 0usize);
        for (k, (h, e)) in heads.iter().zip(ext).enumerate() {
            let bad = |what: &str| {
                PolicyError::InvalidShape(format!("champion head {k} (`{}`): {what}", h.name))
            };
            let out = match h.kind {
                HeadKind::BinarySigmoid => Out::Bool,
                HeadKind::Continuous => Out::Number,
                HeadKind::Rank => Out::Score,
                HeadKind::Discrete | HeadKind::Listwise => {
                    Out::Choices(u16::try_from(h.num_actions).map_err(|_| bad("too many choices"))?)
                }
            };
            let act = matches!(out, Out::Choices(_));
            if e.temperature.is_some() && !(act || out == Out::Bool) {
                return Err(bad("temperature needs a bool or act head"));
            }
            if (e.q.is_some() || e.v.is_some() || e.dyn_model.is_some()) && !act {
                return Err(bad("q/v/jepa.dyn need an act head"));
            }
            if e.v.is_some() && e.q.is_none() {
                return Err(bad("v without q"));
            }
            let (levels, quant) = match e.quantiles {
                None => (Vec::new(), None),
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
                    (lv, Some(mono))
                }
            };
            let width = match out {
                Out::Bool | Out::Score => 1,
                Out::Number => quant.map_or(1, |_| levels.len()),
                Out::Choices(n) => {
                    usize::from(n) * if e.q.is_some() { 2 } else { 1 } + usize::from(e.q.is_some())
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
                dyn_model: e.dyn_model,
            });
            off += width;
        }
        let map = ColumnMap::new(&input, tape);
        let model_ref_slots = map.model_ref_slots();
        Ok(Champion {
            map,
            mask,
            tape_dim: tape.obs_dim as usize,
            model_ref_slots,
            act_mask,
            qv: plans.iter().any(|p| p.q.is_some()),
            policy,
            generation: 0,
            plans,
            handle_map: Vec::new(),
            cache_width: off.max(1),
        })
    }

    fn current(&self) -> Option<Arc<Champion>> {
        rlock(&self.champion).clone()
    }

    fn install_inner<E: Event>(
        &self,
        champion: &[u8],
        recent: Option<&[E]>,
    ) -> Result<u64, PolicyError> {
        let mut ch = match Self::build(&self.tape, champion) {
            Ok(c) => c,
            Err(e) => {
                self.install_err.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
        let _guard = lock(&self.install_lock);
        {
            let mut reg = wlock(&self.registry);
            register_heads(&mut reg, ch.policy.heads());
            ch.handle_map = build_handle_map(&reg, ch.policy.heads());
        }
        let generation = self.generation.load(Ordering::Relaxed) + 1;
        ch.generation = generation;
        let arc_ch = Arc::new(ch);
        let staged = recent.map(|events| {
            let mut shards: Vec<Shard> = (0..SHARDS)
                .map(|_| {
                    let mut sh = Shard::empty(self.shard_cap);
                    sh.ensure(&arc_ch, self.emb_dim);
                    sh
                })
                .collect();
            let ref_k = arc_ch.model_ref_slots;
            let mut ref_buf = [0.0f32; MAX_REF_SLOTS * REF_CTX_DIM];
            for e in events {
                if (e.global() && ref_k == 0) || arc_ch.kind(e.kind()).is_err() {
                    continue;
                }
                let entity = if e.global() {
                    u64::from(GLOBAL_ENTITY_ID)
                } else {
                    e.entity()
                };
                let ref_ctx = if ref_k > 0 {
                    let slice = &mut ref_buf[..ref_k * REF_CTX_DIM];
                    slice.fill(0.0);
                    for (tslot, opt_ref) in e.refs().iter().enumerate().take(MAX_REF_SLOTS) {
                        let Some(ref_ent) = *opt_ref else { continue };
                        let Some(mslot) = arc_ch.map.ref_slot(tslot as u8) else {
                            continue;
                        };
                        let m = usize::from(mslot);
                        if m < ref_k {
                            shards[Self::shard_of(ref_ent)].read_ref_ctx(
                                ref_ent,
                                e.ts_ms(),
                                &mut slice[m * REF_CTX_DIM..(m + 1) * REF_CTX_DIM],
                            );
                        }
                    }
                    Some(&*slice)
                } else {
                    None
                };
                let _ = Self::step_shard(
                    &mut shards[Self::shard_of(entity)],
                    entity,
                    e,
                    ref_ctx,
                    self.adaptive_cfg(),
                );
            }
            shards
        });
        {
            let mut w = wlock(&self.champion);
            self.publish_ref_meta(&arc_ch);
            *w = Some(arc_ch);
            if let Some(staged) = staged {
                for (dst, src) in self.shards.iter().zip(staged) {
                    *lock(dst) = src;
                }
            }
        }
        self.generation.store(generation, Ordering::Release);
        self.install_ok.fetch_add(1, Ordering::Relaxed);
        self.last_install_ms.store(now_ms(), Ordering::Relaxed);
        Ok(generation)
    }

    /// Hot-reload a new self-describing champion (entity states restart on next event).
    ///
    /// # Errors
    /// A bad checkpoint; the currently serving champion stays live.
    pub fn install(&self, champion: &[u8]) -> Result<u64, PolicyError> {
        self.install_inner::<crate::event::DynEvent>(champion, None)
    }

    /// Hot-reload `champion` after replaying `recent` into staged shards off the hot path.
    ///
    /// # Errors
    /// A bad checkpoint; the currently serving champion stays live.
    pub fn install_with_warmup<E: Event>(
        &self,
        champion: &[u8],
        recent: &[E],
    ) -> Result<u64, PolicyError> {
        self.install_inner(champion, Some(recent))
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Relaxed)
    }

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

    fn resolve(&self, name: &str, want_act: bool) -> Option<u16> {
        let ch = self.current()?;
        let plan_idx = ch.policy.heads().iter().position(|h| h.name == name)?;
        if matches!(ch.plans.get(plan_idx)?.out, Out::Choices(_)) != want_act {
            return None;
        }
        u16::try_from(rlock(&self.registry).iter().position(|n| n == name)?).ok()
    }

    #[must_use]
    pub fn head(&self, name: &str) -> Option<Head> {
        self.resolve(name, false).map(Head)
    }

    #[must_use]
    pub fn act(&self, name: &str) -> Option<Act> {
        self.resolve(name, true).map(Act)
    }

    #[inline]
    fn shard_of(key: u64) -> usize {
        ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize) % SHARDS
    }

    #[inline]
    fn gather_ref_ctx<E: Event>(
        &self,
        gen: u64,
        ref_k: usize,
        e: &E,
        buf: &mut [f32; MAX_REF_SLOTS * REF_CTX_DIM],
    ) {
        let refs = e.refs();
        if ref_k == 0 || refs.is_empty() {
            return;
        }
        for (tslot, opt_ref) in refs.iter().enumerate().take(MAX_REF_SLOTS) {
            let Some(ref_ent) = *opt_ref else { continue };
            let mslot = usize::from(self.ref_slot_map[tslot].load(Ordering::Relaxed));
            if mslot >= ref_k {
                continue;
            }
            let rsh = lock(&self.shards[Self::shard_of(ref_ent)]);
            if rsh.generation == gen {
                rsh.read_ref_ctx(
                    ref_ent,
                    e.ts_ms(),
                    &mut buf[mslot * REF_CTX_DIM..(mslot + 1) * REF_CTX_DIM],
                );
            }
        }
    }

    #[inline]
    fn step_shard<E: Event>(
        sh: &mut Shard,
        entity: u64,
        e: &E,
        ref_ctx: Option<&[f32]>,
        adaptive: Option<AdaptiveLoops>,
    ) -> Result<u8, PolicyError> {
        if let Some(ch) = sh.ch.as_deref() {
            ch.kind(e.kind())?;
        }
        let (s, dt_s) = sh.slot(entity, e.ts_ms());
        let Shard {
            ch,
            tape,
            obs,
            emb,
            states,
            cache,
            scratch,
            cw,
            ..
        } = sh;
        let ch = ch.as_deref().expect("shard ensured");
        let cw = *cw;
        let io = StepIo {
            tape,
            obs,
            emb,
            scratch,
            ref_ctx,
            tenant: tenant_id(entity),
            dt_s,
        };
        let ran = Self::step_state(
            ch,
            io,
            &mut states[s],
            &mut cache[s * cw..(s + 1) * cw],
            e,
            adaptive,
        )?;
        if ch.model_ref_slots > 0 {
            let mut z = [0.0f32; REF_CTX_DIM];
            if let Some(x) = ch.policy.features(&states[s]) {
                pool_ref_latent(x, &mut z);
            }
            sh.write_ref_ctx(s, e.ts_ms(), &z);
        }
        Ok(ran)
    }

    #[inline]
    fn encode_ev<'a, E: Event>(
        ch: &Champion,
        tape: &mut [f32],
        obs: &mut [f32],
        emb: &'a mut Vec<u8>,
        ref_ctx: Option<&'a [f32]>,
        (tenant, dt_s): (u32, f32),
        e: &E,
    ) -> Result<EventInput<'a>, PolicyError> {
        let kind = ch.input(e, tape, obs)?;
        emb.clear();
        let scale = ch.map.text().then(|| e.text()).flatten().map(|(scale, q)| {
            emb.extend(q.iter().map(|&b| b as u8));
            scale
        });
        Ok(EventInput {
            stream_id: kind,
            tenant_id: tenant,
            dt_s,
            emb_i8: scale.map(|sc| (sc, emb.as_slice())),
            ref_ctx,
        })
    }

    fn step_state<E: Event>(
        ch: &Champion,
        io: StepIo<'_>,
        state: &mut RuntimeState,
        cache: &mut [f32],
        e: &E,
        adaptive: Option<AdaptiveLoops>,
    ) -> Result<u8, PolicyError> {
        let ev = Self::encode_ev(
            ch,
            io.tape,
            io.obs,
            io.emb,
            io.ref_ctx,
            (io.tenant, io.dt_s),
            e,
        )?;
        let ran =
            ch.policy
                .step_event_adaptive(io.obs, &ev, state, io.scratch, adaptive, |h, out| {
                    if let Some(p) = ch.plans.get(h) {
                        p.write(out, cache);
                    }
                })?;
        if ch.qv {
            if let Some(x) = ch.policy.features(state) {
                for p in &ch.plans {
                    p.write_qv(x, cache);
                }
            }
        }
        Ok(ran)
    }

    /// Advance `e.entity()` by one step and cache every head output (`0` allocs once warm).
    ///
    /// # Errors
    /// A policy step failure or an unknown event kind.
    pub fn observe<E: Event>(&self, e: &E) -> Result<(), PolicyError> {
        let gen = self.generation.load(Ordering::Acquire);
        if gen == 0 {
            return Ok(());
        }
        let ref_k = self.ref_slots_active.load(Ordering::Acquire);
        if e.global() && ref_k == 0 {
            return Ok(());
        }
        let mut ref_buf = [0.0f32; MAX_REF_SLOTS * REF_CTX_DIM];
        if ref_k > 0 {
            self.gather_ref_ctx(gen, ref_k, e, &mut ref_buf);
        }
        let ref_ctx = (ref_k > 0).then_some(&ref_buf[..ref_k * REF_CTX_DIM]);
        let entity = if e.global() {
            u64::from(GLOBAL_ENTITY_ID)
        } else {
            e.entity()
        };
        let adaptive = self.adaptive_cfg();
        let ran = {
            let mut guard = lock(&self.shards[Self::shard_of(entity)]);
            let sh = &mut *guard;
            if sh.generation != gen {
                let Some(ch) = self.current() else {
                    return Ok(());
                };
                sh.ensure(&ch, self.emb_dim);
            }
            Self::step_shard(sh, entity, e, ref_ctx, adaptive)?
        };
        self.last_loops.store(ran, Ordering::Relaxed);
        self.events_observed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn acquire_wave_scratch(&self, hint: usize) -> MutexGuard<'_, WaveScratch> {
        for off in 0..SHARDS {
            let slot = (hint + off) % SHARDS;
            if let Ok(g) = self.wave_pool[slot].try_lock() {
                return g;
            }
        }
        lock(&self.wave_pool[hint % SHARDS])
    }

    /// Advance a slice of events in causal waves using register-tiled batched GEMM (`0` allocs
    /// once warm, `#![forbid(unsafe_code)]`, 0 external deps).
    ///
    /// Automatically partitions `events` into conflict-free sub-waves of up to 16 distinct
    /// entities (splitting on duplicate entities or intra-wave `ref_slots` read-after-write
    /// hazards), so the result matches sequential [`Self::observe`] across every head and
    /// `ref_slots` context while streaming trunk weights once per wave (~4–8× higher throughput
    /// on Apple Silicon and Linux x86-64). Safe to call concurrently from multiple threads.
    ///
    /// # Errors
    /// A policy step failure or an unknown event kind.
    pub fn observe_wave<E: Event>(&self, events: &[E]) -> Result<(), PolicyError> {
        if events.is_empty() {
            return Ok(());
        }
        let gen = self.generation.load(Ordering::Acquire);
        if gen == 0 {
            return Ok(());
        }
        let ref_k = self.ref_slots_active.load(Ordering::Acquire);
        let mut pos = 0usize;
        let mut idxs = [0usize; WAVE_BATCH];
        let mut ents = [0u64; WAVE_BATCH];
        while pos < events.len() {
            let mut len = 0usize;
            while pos < events.len() && len < WAVE_BATCH {
                let e = &events[pos];
                if e.global() && ref_k == 0 {
                    pos += 1;
                    continue;
                }
                let ent = if e.global() {
                    u64::from(GLOBAL_ENTITY_ID)
                } else {
                    e.entity()
                };
                if ents[..len].contains(&ent) {
                    break;
                }
                if ref_k > 0
                    && e.refs()
                        .iter()
                        .take(MAX_REF_SLOTS)
                        .flatten()
                        .any(|r| ents[..len].contains(r))
                {
                    break;
                }
                idxs[len] = pos;
                ents[len] = ent;
                len += 1;
                pos += 1;
            }
            if len == 0 {
                continue;
            }
            if len == 1 {
                self.observe(&events[idxs[0]])?;
            } else {
                self.observe_wave_chunk(events, &idxs[..len], &ents[..len])?;
            }
        }
        Ok(())
    }

    fn observe_wave_chunk<E: Event>(
        &self,
        events: &[E],
        idxs: &[usize],
        ents: &[u64],
    ) -> Result<(), PolicyError> {
        let batch = idxs.len();
        let Some(ch) = self.current() else {
            return Ok(());
        };
        let gen = ch.generation;
        let ref_k = self.ref_slots_active.load(Ordering::Acquire);
        let adaptive = self.adaptive_cfg();
        let mut ws_guard = self.acquire_wave_scratch(Self::shard_of(ents[0]));
        let ws = &mut *ws_guard;
        ws.ensure(&ch, self.emb_dim);

        // 1. Validate kinds up front and gather pre-wave `ref_ctx` (one shard lock at a time).
        for i in 0..batch {
            let e = &events[idxs[i]];
            ch.kind(e.kind())?;
            if ref_k > 0 {
                ws.ref_buf[i].fill(0.0);
                self.gather_ref_ctx(gen, ref_k, e, &mut ws.ref_buf[i]);
            }
        }

        // 2. Advance each entity's slot under a brief single-shard lock and encode inputs into
        //    `WaveScratch` so all batched GEMMs execute with zero shard locks held.
        let obs_dim = ch.policy.input_dim();
        let use_text = ch.map.text();
        ws.emb.clear();
        let mut ents_arr = [0u64; WAVE_BATCH];
        let mut slots = [0usize; WAVE_BATCH];
        let mut dts = [0.0f32; WAVE_BATCH];
        let mut emb_meta = [(0usize, 0usize, 0.0f32); WAVE_BATCH];
        let mut has_emb = [false; WAVE_BATCH];
        let mut kinds = [0u16; WAVE_BATCH];
        for i in 0..batch {
            let e = &events[idxs[i]];
            ents_arr[i] = ents[i];
            let (slot, dt_s) = {
                let mut sh = lock(&self.shards[Self::shard_of(ents[i])]);
                if sh.generation != gen {
                    sh.ensure(&ch, self.emb_dim);
                }
                sh.slot(ents[i], e.ts_ms())
            };
            slots[i] = slot;
            dts[i] = dt_s;
            let obs_dst = &mut ws.obs[i * obs_dim..(i + 1) * obs_dim];
            kinds[i] = ch.input(e, &mut ws.tape, obs_dst)?;
            if use_text {
                if let Some((scale, q)) = e.text() {
                    let off = ws.emb.len();
                    ws.emb.extend(q.iter().map(|&b| b as u8));
                    emb_meta[i] = (off, ws.emb.len() - off, scale);
                    has_emb[i] = true;
                }
            }
        }

        let mut ev_inputs = [EventInput::default(); WAVE_BATCH];
        for i in 0..batch {
            let (off, elen, scale) = emb_meta[i];
            ev_inputs[i] = EventInput {
                stream_id: kinds[i],
                tenant_id: tenant_id(ents[i]),
                dt_s: dts[i],
                emb_i8: has_emb[i].then_some((scale, &ws.emb[off..off + elen])),
                ref_ctx: (ref_k > 0).then_some(&ws.ref_buf[i][..ref_k * REF_CTX_DIM]),
            };
        }

        // 3. Batched trunk forward pass (zero shard locks during GEMMs; brief per-entity locks
        //    only for state recurrence so concurrent threads scale across all CPU cores).
        let mut access = MindShardAccess {
            mind: self,
            gen,
            ents: ents_arr,
            slots,
        };
        let ran = match &ch.policy {
            RuntimePolicy::DeltaNet(p) => {
                p.step_events_batch(
                    batch,
                    &ws.obs[..batch * obs_dim],
                    &ev_inputs[..batch],
                    &mut ws.bufs,
                    &mut access,
                );
                1
            }
            RuntimePolicy::MultiHead(p) => p.step_events_batch(
                batch,
                &ws.obs[..batch * obs_dim],
                &ev_inputs[..batch],
                adaptive,
                &mut ws.bufs,
                &mut access,
            ),
        };

        // 4. Project decision heads, optional Q/V critics, and write post-step `ref_ctx`.
        let h_dim = ch.policy.hidden();
        let heads = ch.policy.heads();
        let cw = ch.cache_width;
        for i in 0..batch {
            let x = &ws.bufs.x_batch[i * h_dim..(i + 1) * h_dim];
            let ent = ents_arr[i];
            let mut sh = lock(&self.shards[Self::shard_of(ent)]);
            if sh.generation != gen {
                continue;
            }
            let Some(slot) = sh.clock.get(ent) else {
                continue;
            };
            let cache = &mut sh.cache[slot * cw..(slot + 1) * cw];
            for (h_idx, head) in heads.iter().enumerate() {
                let dim = head.num_actions;
                let out = &mut ws.head_out[..dim];
                head.project(x, out);
                if let Some(p) = ch.plans.get(h_idx) {
                    p.write(out, cache);
                }
            }
            if ch.qv {
                for p in &ch.plans {
                    p.write_qv(x, cache);
                }
            }
            if ch.model_ref_slots > 0 {
                let mut z = [0.0f32; REF_CTX_DIM];
                pool_ref_latent(x, &mut z);
                sh.write_ref_ctx(slot, events[idxs[i]].ts_ms(), &z);
            }
        }

        self.last_loops.store(ran, Ordering::Relaxed);
        self.events_observed
            .fetch_add(batch as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Step `e` using an explicit pre-gathered `ref_ctx` (used by 2-pass DAG `champion_rescore`)
    /// and return its post-step `pool_ref_latent(h_last)` summary when `ref_slots` are active.
    pub(crate) fn observe_with_ref_ctx<E: Event>(
        &self,
        e: &E,
        ref_ctx: Option<&[f32]>,
    ) -> Result<Option<[f32; REF_CTX_DIM]>, PolicyError> {
        let gen = self.generation.load(Ordering::Acquire);
        if gen == 0 {
            return Ok(None);
        }
        let ref_k = self.ref_slots_active.load(Ordering::Acquire);
        if e.global() && ref_k == 0 {
            return Ok(None);
        }
        let entity = if e.global() {
            u64::from(GLOBAL_ENTITY_ID)
        } else {
            e.entity()
        };
        let z_out = {
            let mut guard = lock(&self.shards[Self::shard_of(entity)]);
            let sh = &mut *guard;
            if sh.generation != gen {
                let Some(ch) = self.current() else {
                    return Ok(None);
                };
                sh.ensure(&ch, self.emb_dim);
            }
            if let Some(ch) = sh.ch.as_deref() {
                ch.kind(e.kind())?;
            }
            let (s, dt_s) = sh.slot(entity, e.ts_ms());
            let Shard {
                ch,
                tape,
                obs,
                emb,
                states,
                cache,
                scratch,
                cw,
                ..
            } = sh;
            let ch = ch.as_deref().expect("shard ensured");
            let cw = *cw;
            let io = StepIo {
                tape,
                obs,
                emb,
                scratch,
                ref_ctx,
                tenant: tenant_id(entity),
                dt_s,
            };
            Self::step_state(
                ch,
                io,
                &mut states[s],
                &mut cache[s * cw..(s + 1) * cw],
                e,
                self.adaptive_cfg(),
            )?;
            if ch.model_ref_slots > 0 {
                let mut z = [0.0f32; REF_CTX_DIM];
                if let Some(x) = ch.policy.features(&states[s]) {
                    pool_ref_latent(x, &mut z);
                }
                sh.write_ref_ctx(s, e.ts_ms(), &z);
                Some(z)
            } else {
                None
            }
        };
        self.events_observed.fetch_add(1, Ordering::Relaxed);
        Ok(z_out)
    }

    pub(crate) fn ref_slots_active(&self) -> usize {
        self.ref_slots_active.load(Ordering::Acquire)
    }

    pub(crate) fn ref_slot_of(&self, tape_slot: u8) -> Option<u8> {
        let m = self
            .ref_slot_map
            .get(usize::from(tape_slot))?
            .load(Ordering::Relaxed);
        (usize::from(m) < self.ref_slots_active()).then_some(m)
    }

    /// Parse one JSONL row in `fmt` and observe it.
    ///
    /// # Errors
    /// Parse failure or policy step failure.
    pub fn observe_json(&self, fmt: &RowFormat, line: &str) -> Result<(), String> {
        let ev = crate::event::parse_row(&self.tape, fmt, line)?;
        self.observe(&ev).map_err(|e| e.to_string())
    }

    /// Score `candidates` for `entity` without mutating its state (`0` allocs once warm).
    ///
    /// # Errors
    /// If `head` is not an outcome/rank head or a policy step fails.
    pub fn score_candidates<E: Event>(
        &self,
        entity: u64,
        candidates: &[E],
        head: Head,
        out: &mut [f32],
    ) -> Result<usize, PolicyError> {
        let gen = self.generation.load(Ordering::Acquire);
        if gen == 0 {
            let k = candidates.len().min(out.len());
            out[..k].fill(f32::NAN);
            return Ok(0);
        }
        let h = usize::from(head.0);
        let ref_k = self.ref_slots_active.load(Ordering::Acquire);
        let (tenant, k) = (tenant_id(entity), candidates.len().min(out.len()));
        if ref_k == 0 {
            let mut guard = lock(&self.shards[Self::shard_of(entity)]);
            let sh = &mut *guard;
            if sh.generation != gen {
                let Some(ch) = self.current() else {
                    out[..k].fill(f32::NAN);
                    return Ok(0);
                };
                sh.ensure(&ch, self.emb_dim);
            }
            let slot = sh.clock.get(entity);
            let Shard {
                ch,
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
            let ch = ch.as_deref().expect("shard ensured");
            let Some((plan_idx, plan)) = ch
                .plan_idx(h)
                .filter(|(_, p)| !matches!(p.out, Out::Choices(_)))
            else {
                return Err(PolicyError::InvalidShape(format!(
                    "head {h} is not an outcome or rank head"
                )));
            };
            let Some(state) = cand.first_mut() else {
                return Ok(0);
            };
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
                if ch.map.kind(c.kind()).is_none() {
                    *o = f32::NAN;
                    continue;
                }
                let ev = Self::encode_ev(ch, tape, obs, emb, None, (tenant, dt_s), c)?;
                ch.policy.step_trunk_event(obs, &ev, state)?;
                let dim = ch.policy.head_logits(plan_idx, state, scratch)?;
                plan.write(&scratch[..dim], cand_cache);
                let v = plan.primary(cand_cache);
                *o = if v.is_finite() { v } else { f32::NAN };
            }
            return Ok(k);
        }
        let mut ref_buf = [0.0f32; MAX_REF_SLOTS * REF_CTX_DIM];
        for (c, o) in candidates[..k].iter().zip(out.iter_mut()) {
            ref_buf[..ref_k * REF_CTX_DIM].fill(0.0);
            self.gather_ref_ctx(gen, ref_k, c, &mut ref_buf);
            let ref_ctx = Some(&ref_buf[..ref_k * REF_CTX_DIM]);
            let mut guard = lock(&self.shards[Self::shard_of(entity)]);
            let sh = &mut *guard;
            if sh.generation != gen {
                let Some(ch) = self.current() else {
                    out[..k].fill(f32::NAN);
                    return Ok(0);
                };
                sh.ensure(&ch, self.emb_dim);
            }
            let slot = sh.clock.get(entity);
            let Shard {
                ch,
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
            let ch = ch.as_deref().expect("shard ensured");
            let Some((plan_idx, plan)) = ch
                .plan_idx(h)
                .filter(|(_, p)| !matches!(p.out, Out::Choices(_)))
            else {
                return Err(PolicyError::InvalidShape(format!(
                    "head {h} is not an outcome or rank head"
                )));
            };
            let Some(state) = cand.first_mut() else {
                return Ok(0);
            };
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
            if ch.map.kind(c.kind()).is_none() {
                *o = f32::NAN;
                continue;
            }
            let ev = Self::encode_ev(ch, tape, obs, emb, ref_ctx, (tenant, dt_s), c)?;
            ch.policy.step_trunk_event(obs, &ev, state)?;
            let dim = ch.policy.head_logits(plan_idx, state, scratch)?;
            plan.write(&scratch[..dim], cand_cache);
            let v = plan.primary(cand_cache);
            *o = if v.is_finite() { v } else { f32::NAN };
        }
        Ok(k)
    }

    #[inline]
    fn read<R>(
        &self,
        handle: usize,
        entity: u64,
        f: impl FnOnce(&Plan, &[f32]) -> Option<R>,
    ) -> Option<R> {
        if self.generation.load(Ordering::Acquire) == 0 {
            return None;
        }
        let sh = lock(&self.shards[Self::shard_of(entity)]);
        let s = sh.clock.get(entity)?;
        f(sh.ch.as_ref()?.plan(handle)?, sh.cache_of(s))
    }

    #[inline]
    fn read_act<R>(
        &self,
        act: Act,
        entity: u64,
        f: impl FnOnce(&Plan, &[f32], usize) -> Option<R>,
    ) -> Option<R> {
        self.read(usize::from(act.0), entity, |p, c| {
            let Out::Choices(n) = p.out else { return None };
            f(p, c, usize::from(n))
        })
    }

    #[must_use]
    pub fn p(&self, head: Head, entity: u64) -> Option<f32> {
        self.read(usize::from(head.0), entity, |p, c| {
            (!matches!(p.out, Out::Choices(_)))
                .then(|| p.primary(c))
                .filter(|v| v.is_finite())
        })
    }

    #[must_use]
    pub fn levels(&self, head: Head) -> Option<Vec<f64>> {
        let ch = self.current()?;
        let p = ch.plan(usize::from(head.0))?;
        p.quant?;
        Some(p.levels.clone())
    }

    #[must_use]
    pub fn quantile(&self, head: Head, entity: u64, q: f32) -> Option<f32> {
        self.read(usize::from(head.0), entity, |p, c| {
            p.quant?;
            Some(interp(&p.levels, p.quantile_values(c), q)).filter(|v| v.is_finite())
        })
    }

    #[must_use]
    pub fn interval(&self, head: Head, entity: u64, lo: f32, hi: f32) -> Option<(f32, f32)> {
        self.read(usize::from(head.0), entity, |p, c| {
            p.quant?;
            let vals = p.quantile_values(c);
            let (a, b) = (interp(&p.levels, vals, lo), interp(&p.levels, vals, hi));
            (a.is_finite() && b.is_finite()).then_some((a, b))
        })
    }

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

    #[must_use]
    pub fn choose(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<u16> {
        self.read_act(act, entity, |p, c, n| {
            let scores = p.choice_scores(c, n);
            let k = n.min(out.len());
            out[..k].copy_from_slice(&scores[..k]);
            argmax(scores)
        })
    }

    #[must_use]
    pub fn decide(
        &self,
        act: Act,
        entity: u64,
        eps: f64,
        rng: &mut Rng,
        probs_out: &mut [f32],
    ) -> Option<Decision> {
        let (best, n) = self.read_act(act, entity, |p, c, n| {
            if !probs_out.is_empty() {
                crate::multihead::listwise_probs_into(&c[p.off..p.off + n], n, probs_out);
            }
            Some((usize::from(argmax(p.choice_scores(c, n))?), n))
        })?;
        let (index, propensity) = crate::rank::epsilon_greedy(best, n, eps, rng)?;
        Some(Decision { index, propensity })
    }

    /// Propose one of `offers` with rank `head` at exploration rate `eps`.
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

    #[must_use]
    pub fn logits(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read_act(act, entity, |p, c, n| {
            let k = n.min(out.len());
            out[..k].copy_from_slice(&c[p.off..p.off + k]);
            Some(n)
        })
    }

    #[must_use]
    pub fn probs(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read_act(act, entity, |p, c, n| {
            crate::multihead::listwise_probs_into(&c[p.off..p.off + n], n, out);
            Some(n)
        })
    }

    #[must_use]
    pub fn q(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read_act(act, entity, |p, c, n| {
            p.q.as_ref()?;
            let k = n.min(out.len());
            out[..k].copy_from_slice(&c[p.off + n..p.off + n + k]);
            Some(n)
        })
    }

    #[must_use]
    pub fn value(&self, act: Act, entity: u64) -> Option<f32> {
        self.read_act(act, entity, |p, c, n| {
            p.q.as_ref()?;
            Some(c[p.off + 2 * n]).filter(|v| v.is_finite())
        })
    }

    #[must_use]
    pub fn advantage(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<f32> {
        self.read_act(act, entity, |p, c, n| {
            p.q.as_ref()?;
            let (qs, v) = (&c[p.off + n..p.off + 2 * n], c[p.off + 2 * n]);
            for (o, &q) in out.iter_mut().zip(qs) {
                *o = q - v;
            }
            v.is_finite().then_some(v)
        })
    }

    /// Multi-step latent world-model rollout planning (`0` heap allocs once warm).
    ///
    /// When the champion exports optional `jepa.dyn.{k}.*` weights for `act` and `depth >= 2`,
    /// expands each root action `a ∈ 0..n` through `depth` latent rollout steps (branching
    /// `width` top actions at deeper levels, capped at `depth <= 4`), scoring each leaf with
    /// `V(h_D)` (or `max_a Q(h_D, a)`). Gracefully falls back to 1-step `Q` (or `pi` logits)
    /// when `jepa.dyn.*` is absent or `depth <= 1`. Writes per-action values into `out` and
    /// returns `argmax(out)`.
    #[must_use]
    pub fn plan(
        &self,
        act: Act,
        entity: u64,
        depth: usize,
        width: usize,
        out: &mut [f32],
    ) -> Option<u16> {
        let n = self.plan_scores_into(act, entity, depth, width, out)?;
        argmax(&out[..n.min(out.len())])
    }

    /// Internal zero-alloc helper writing all action rollout values into `out` and returning `n`.
    pub(crate) fn plan_scores_into(
        &self,
        act: Act,
        entity: u64,
        depth: usize,
        width: usize,
        out: &mut [f32],
    ) -> Option<usize> {
        if self.generation.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut guard = lock(&self.shards[Self::shard_of(entity)]);
        let sh = &mut *guard;
        let s = sh.clock.get(entity)?;
        let Shard {
            ch,
            states,
            cache,
            cw,
            scratch,
            plan_h,
            plan_u,
            ..
        } = sh;
        let ch = ch.as_deref()?;
        let (plan_idx, plan) = ch.plan_idx(usize::from(act.0))?;
        let Out::Choices(n_u16) = plan.out else {
            return None;
        };
        let n = usize::from(n_u16);
        let k = n.min(out.len());
        let c = &cache[s * *cw..(s + 1) * *cw];
        let Some(dyn_m) = plan.dyn_model.as_ref().filter(|_| depth >= 2) else {
            let src = if plan.q.is_some() {
                &c[plan.off + n..plan.off + 2 * n]
            } else {
                plan.choice_scores(c, n)
            };
            out[..k].copy_from_slice(&src[..k]);
            return Some(n);
        };
        let h0 = ch.policy.features(&states[s])?;
        let hid = dyn_m.hidden;
        let depth = depth.clamp(2, MAX_PLAN_DEPTH);
        let width = width.clamp(1, n.min(MAX_PLAN_ACTIONS));
        let actor = &ch.policy.heads()[plan_idx];
        for (a0, slot_out) in out[..k].iter_mut().enumerate() {
            let (h1, rest_h) = plan_h.split_at_mut(hid);
            let r0 = dyn_m.step_into(h0, a0, plan_u, h1);
            let tail = rollout_value(
                dyn_m,
                plan,
                actor,
                h1,
                rest_h,
                plan_u,
                scratch,
                depth - 1,
                width,
                n,
            );
            *slot_out = r0 + dyn_m.gamma * tail;
        }
        Some(n)
    }

    /// True when the loaded champion carries `jepa.dyn.*` weights for `act`.
    #[must_use]
    pub fn has_dynamics(&self, act: Act) -> bool {
        self.current()
            .and_then(|ch| ch.plan(usize::from(act.0)).map(|p| p.dyn_model.is_some()))
            .unwrap_or(false)
    }
}

#[allow(clippy::too_many_arguments)]
fn rollout_value(
    dyn_m: &JepaDynamics,
    plan: &Plan,
    actor: &DecisionHead,
    h: &[f32],
    rest_h: &mut [f32],
    plan_u: &mut [f32],
    scratch: &mut [f32],
    rem: usize,
    width: usize,
    n: usize,
) -> f32 {
    if rem == 0 {
        if let Some(vh) = &plan.v {
            let mut o = [0.0f32];
            vh.project(h, &mut o);
            return o[0];
        }
        if let Some(qh) = &plan.q {
            qh.project(h, &mut scratch[..n]);
            return scratch[..n]
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .fold(f32::NEG_INFINITY, f32::max);
        }
        return 0.0;
    }
    if let Some(qh) = &plan.q {
        qh.project(h, &mut scratch[..n]);
    } else {
        actor.project(h, &mut scratch[..n]);
    }
    // Select top-`width` action indices without heap allocation.
    let mut top = [(f32::NEG_INFINITY, 0usize); MAX_PLAN_ACTIONS];
    let mut count = 0usize;
    for (a, &sc) in scratch[..n].iter().enumerate() {
        let s = if sc.is_finite() {
            sc
        } else {
            f32::NEG_INFINITY
        };
        if count < width {
            top[count] = (s, a);
            count += 1;
            let mut i = count - 1;
            while i > 0 && top[i].0 > top[i - 1].0 {
                top.swap(i, i - 1);
                i -= 1;
            }
        } else if s > top[width - 1].0 {
            top[width - 1] = (s, a);
            let mut i = width - 1;
            while i > 0 && top[i].0 > top[i - 1].0 {
                top.swap(i, i - 1);
                i -= 1;
            }
        }
    }
    let hid = dyn_m.hidden;
    let mut best = f32::NEG_INFINITY;
    for &(_, a) in &top[..count] {
        let (h_next, next_rest) = rest_h.split_at_mut(hid);
        let r = dyn_m.step_into(h, a, plan_u, h_next);
        let child = rollout_value(
            dyn_m,
            plan,
            actor,
            h_next,
            next_rest,
            plan_u,
            scratch,
            rem - 1,
            width,
            n,
        );
        let val = r + dyn_m.gamma * child;
        if val > best {
            best = val;
        }
    }
    if best.is_finite() {
        best
    } else {
        0.0
    }
}

fn register_heads(reg: &mut Vec<String>, heads: &[DecisionHead]) {
    for h in heads {
        if !reg.iter().any(|n| n == &h.name) {
            reg.push(h.name.clone());
        }
    }
}

fn build_handle_map(reg: &[String], heads: &[DecisionHead]) -> Vec<Option<usize>> {
    reg.iter()
        .map(|name| heads.iter().position(|h| &h.name == name))
        .collect()
}
