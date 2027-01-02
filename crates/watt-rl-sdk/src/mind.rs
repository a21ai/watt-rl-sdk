//! `Mind`: zero-allocation serving runtime over 16 CLOCK-evicted entity shards and one or more
//! hot-swappable self-describing safetensors champions (`MinGRU` or `DeltaNet`).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{
    Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError, RwLock, RwLockReadGuard,
    RwLockWriteGuard,
};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use watt_train_schema::export as key;
pub use watt_train_schema::input::GLOBAL_ENTITY_ID;
use watt_train_schema::input::{pool_ref_latent, ColumnMap, ObsMask, MAX_REF_SLOTS, REF_CTX_DIM};
use watt_train_schema::outcome::{Query, ValueType};
use watt_train_schema::spec::{EventSchema, ProjectSpec, RowFormat};

use crate::deltanet::{
    split_safetensors, AssistOp, DeltaNetBf16, DeltaNetPolicy, DeltaNetState, MatvecRunner,
    ParsedHeader, SerialMatvec,
};
use crate::event::Event;
use crate::events::EventInput;
use crate::head_ext::{self, JepaDynamics, Monotone};
use crate::math::{binary_prob, symexp};
use crate::multihead::{DecisionHead, HeadKind};
use crate::policy::{matvec_weight_fma4, PolicyError, WeightRef, WAVE_BATCH};
use crate::rng::Rng;
use crate::runtime::{
    AdaptiveLoops, BulkQuant, MinGruStateAccess, RuntimePolicy, RuntimeState, StateAccess,
    StepScratch, WaveBufs,
};

pub const SHARDS: usize = 16;
/// Maximum number of ensemble members supported on ONE [`Mind`] with zero hot-path allocations.
pub const MAX_ENSEMBLE: usize = 8;
/// Maximum number of persistent worker threads supported by [`Mind::with_member_threads`].
pub const MAX_MEMBER_THREADS: usize = 32;
/// Binary bundle magic for multi-member champion bundles (`WTENS01\0` + `count:u8` + `[0;3]` +
/// `count` length-prefixed safetensors blobs). Transparently loaded by [`Mind::open`] and [`Mind::install`].
pub const ENSEMBLE_MAGIC: &[u8; 8] = b"WTENS01\0";
const MAX_PLAN_DEPTH: usize = 4;
const MAX_PLAN_ACTIONS: usize = 64;
const MAX_ACT_HANDLES: usize = 64;
const MAX_QUANTILES: usize = 64;
const STAGE_CAP: usize = 64;
const MAX_POOL_TASKS: usize = MAX_ENSEMBLE * (STAGE_CAP / 2);
/// Short spin-wait iterations before parking on `Condvar` (avoids ~30µs Linux futex wake stalls
/// during sustained bursts while keeping 0% idle CPU during quiet periods).
const POOL_SPIN_ITERS: usize = 256;
/// Lock-free row-parallel `B = 1` matvec assist buffer bounds (allocated once per `MemberPool`:
/// 24 KiB, zero hot-path allocs, `#![forbid(unsafe_code)]`, 0-ULP bit-identical with `matvec_fma4`).
const MAX_ASSIST_IN: usize = 2048;
const MAX_ASSIST_OUT: usize = 4096;
const ASSIST_STRIP: usize = 64; // multiple of 4 => exact 4-row block match with `matvec_fma4`
const ASSIST_MIN_FLOPS: usize = 32_768;

/// Pack `1..=MAX_ENSEMBLE` self-describing safetensors champions into a single `WTENS01` bundle
/// (for `K == 1`, returns the raw safetensors bytes unchanged).
///
/// # Errors
/// Empty or oversized member slice (`0` or `> MAX_ENSEMBLE`), or member exceeding `u32::MAX` bytes.
pub fn pack_ensemble(members: &[&[u8]]) -> Result<Vec<u8>, PolicyError> {
    if members.is_empty() || members.len() > MAX_ENSEMBLE {
        return Err(PolicyError::InvalidShape(format!(
            "pack_ensemble expects 1..={MAX_ENSEMBLE} members, got {}",
            members.len()
        )));
    }
    if members.len() == 1 {
        return Ok(members[0].to_vec());
    }
    let total: usize = 12 + members.iter().map(|m| 4 + m.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(ENSEMBLE_MAGIC);
    out.push(members.len() as u8);
    out.extend_from_slice(&[0u8; 3]);
    for m in members {
        let len = u32::try_from(m.len())
            .map_err(|_| PolicyError::InvalidShape("ensemble member exceeds 4 GiB".into()))?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(m);
    }
    Ok(out)
}

/// Unpack either a single safetensors champion (`vec![bytes]`) or a `WTENS01` multi-member bundle.
///
/// # Errors
/// Truncated, malformed, empty, or oversized `WTENS01` bundle.
pub fn unpack_ensemble(bytes: &[u8]) -> Result<Vec<&[u8]>, PolicyError> {
    if bytes.len() < ENSEMBLE_MAGIC.len() || &bytes[..ENSEMBLE_MAGIC.len()] != ENSEMBLE_MAGIC {
        return Ok(vec![bytes]);
    }
    if bytes.len() < 12 {
        return Err(PolicyError::InvalidShape(
            "truncated WTENS01 bundle header".into(),
        ));
    }
    let count = usize::from(bytes[8]);
    if count == 0 || count > MAX_ENSEMBLE {
        return Err(PolicyError::InvalidShape(format!(
            "WTENS01 bundle count {count} out of range 1..={MAX_ENSEMBLE}"
        )));
    }
    let mut off = 12usize;
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        if off + 4 > bytes.len() {
            return Err(PolicyError::InvalidShape(format!(
                "truncated WTENS01 length for member {idx}"
            )));
        }
        let len = u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as usize;
        off += 4;
        if off + len > bytes.len() {
            return Err(PolicyError::InvalidShape(format!(
                "truncated WTENS01 payload for member {idx}"
            )));
        }
        out.push(&bytes[off..off + len]);
        off += len;
    }
    if off != bytes.len() {
        return Err(PolicyError::InvalidShape(format!(
            "trailing {} bytes in WTENS01 bundle",
            bytes.len() - off
        )));
    }
    Ok(out)
}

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
        let (txt, types) = (spec.events.emb_dim as usize, input.kinds.len().max(1));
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

#[inline(always)]
fn softplus(z: f32) -> f32 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

#[derive(Debug)]
struct Plan {
    out: Out,
    levels: Vec<f64>,
    off: usize,
    temp: Option<f32>,
    quant: Option<Monotone>,
    q: Option<DecisionHead>,
    q_std: Option<DecisionHead>,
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
        if let Some(q_std_head) = &self.q_std {
            let q_stds = &mut cache[self.off + 2 * n + 1..self.off + 3 * n + 1];
            q_std_head.project(x, q_stds);
            for s in q_stds.iter_mut() {
                *s = softplus(*s);
            }
        }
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
    cross_entity: Option<crate::cross_entity::CrossEntityLayer>,
    quant: Option<BulkQuant>,
    compute_cost: u64,
    generation: u64,
    plans: Vec<Plan>,
    handle_map: Vec<Option<usize>>,
    cache_width: usize,
    qv: bool,
    act_mask: bool,
    map: ColumnMap,
    mask: ObsMask,
    periodic_time: crate::periodic_time::PeriodicTimeSpec,
    periodic_time_col: usize,
    tape_dim: usize,
    model_ref_slots: usize,
}

fn policy_compute_cost(p: &RuntimePolicy) -> u64 {
    match p {
        RuntimePolicy::DeltaNet(dn) => {
            let h = dn.hidden as u64;
            let l = dn.num_layers.max(1) as u64;
            let loops = dn.loops.max(1) as u64;
            let base = 4 * h * h;
            let moe = if dn.moe_experts > 0 && dn.moe_top_k > 0 {
                // Batched MoE streams up to `min(moe_experts, 4 * top_k)` active experts per wave.
                let eff_experts = (dn.moe_experts as u64).min(4 * (dn.moe_top_k as u64));
                eff_experts * 2 * h * (dn.moe_ff as u64)
            } else {
                0
            };
            (loops * l * (base + moe)).max(1)
        }
        RuntimePolicy::MultiHead(mh) => {
            let h = mh.hidden as u64;
            let l = mh.num_layers.max(1) as u64;
            let loops = mh.loops.max(1) as u64;
            (loops * l * 3 * h * h).max(1)
        }
        RuntimePolicy::Titans(tp) => {
            let h = tp.hidden as u64;
            let l = tp.num_layers.max(1) as u64;
            let loops = tp.loops.max(1) as u64;
            (loops * l * 6 * h * h).max(1)
        }
    }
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
        if !self.periodic_time.is_enabled()
            && self.map.is_identity()
            && self.map.dim() == obs.len()
            && self.tape_dim == obs.len()
        {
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
        if self.periodic_time.is_enabled() {
            let pt_dim = self.periodic_time.dim();
            let start = self.periodic_time_col;
            self.periodic_time
                .encode_into(e.ts_ms(), &mut obs[start..start + pt_dim]);
        }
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
    referenced: Vec<AtomicBool>,
    free_slots: Vec<usize>,
    hand: usize,
}

impl Clock {
    fn new(cap: usize) -> Self {
        Self {
            slots: Slots::with_capacity_and_hasher(2 * cap, BuildHasherDefault::default()),
            keys: vec![0; cap],
            referenced: (0..cap).map(|_| AtomicBool::new(false)).collect(),
            free_slots: Vec::new(),
            hand: 0,
        }
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.keys.fill(0);
        for r in &self.referenced {
            r.store(false, Ordering::Relaxed);
        }
        self.free_slots.clear();
        self.hand = 0;
    }

    #[inline]
    fn evict(&mut self, key: u64) -> Option<usize> {
        let s = self.slots.remove(&key)?;
        self.keys[s] = 0;
        self.referenced[s].store(false, Ordering::Relaxed);
        self.free_slots.push(s);
        Some(s)
    }

    #[inline]
    fn get(&self, key: u64) -> Option<usize> {
        self.slots.get(&key).copied()
    }

    /// Look up `key` and lock-freely refresh its CLOCK recency bit (`0` allocs, no lock upgrade).
    #[inline]
    fn touch(&self, key: u64) -> Option<usize> {
        let s = self.slots.get(&key).copied()?;
        self.referenced[s].store(true, Ordering::Relaxed);
        Some(s)
    }

    fn slot(&mut self, key: u64, pinned: &[u64]) -> (usize, bool) {
        if let Some(&s) = self.slots.get(&key) {
            self.referenced[s].store(true, Ordering::Relaxed);
            return (s, false);
        }
        let cap = self.keys.len();
        let s = if let Some(reused) = self.free_slots.pop() {
            reused
        } else if self.slots.len() < cap {
            self.slots.len()
        } else {
            // Bounded 2-pass scan guarantees finding an unpinned victim whenever `pinned.len() < cap`
            // (pass 1 clears `referenced`, pass 2 evicts), with a defensive fallback so CLOCK can
            // never infinite-loop even for `cap == 1`.
            let mut victim = None;
            for _ in 0..2 * cap {
                let h = self.hand;
                self.hand = (self.hand + 1) % cap;
                if cap > 1 && pinned.contains(&self.keys[h]) {
                    continue;
                }
                if self.referenced[h].swap(false, Ordering::Relaxed) {
                    continue;
                }
                victim = Some(h);
                break;
            }
            let h = victim.unwrap_or_else(|| {
                let h = self.hand;
                self.hand = (self.hand + 1) % cap;
                h
            });
            self.slots.remove(&self.keys[h]);
            h
        };
        self.slots.insert(key, s);
        self.keys[s] = key;
        self.referenced[s].store(true, Ordering::Relaxed);
        (s, true)
    }
}

/// Zero-paged contiguous state backing per shard:
/// - `MinGRU`: ONE flat zero-initialized `calloc`/`mmap` slab `[cap, (L + 1) * H]` storing only
///   persistent `hidden` + `x` (`-55%` RAM per live entity, `0` physical RSS for untouched slots
///   via OS demand paging, `0` heap allocs on `observe(new entity)`!).
/// - `DeltaNet`: compact per-entity states omitting transient `proj`/`moe_*` scratch (`-20 KB`
///   per entity; `s` is already `>= 128 KB` and individually zero-paged by `calloc`/`mmap`).
#[derive(Default)]
enum ShardStates {
    #[default]
    Empty,
    MinGru {
        slab: Vec<f32>,
        hidden_len: usize,
        x_len: usize,
    },
    DeltaNet(Vec<DeltaNetState>),
    Titans(Vec<crate::titans::TitansState>),
}

impl ShardStates {
    fn new_for(policy: &RuntimePolicy, cap: usize) -> Self {
        match policy {
            RuntimePolicy::MultiHead(p) => {
                let hidden_len = p.num_layers * p.hidden;
                let x_len = p.hidden;
                let stride = hidden_len + x_len;
                Self::MinGru {
                    slab: vec![0.0; cap * stride],
                    hidden_len,
                    x_len,
                }
            }
            RuntimePolicy::DeltaNet(p) => {
                Self::DeltaNet((0..cap).map(|_| p.new_state_compact()).collect())
            }
            RuntimePolicy::Titans(p) => {
                Self::Titans((0..cap).map(|_| p.new_state_compact()).collect())
            }
        }
    }

    fn reset_all(&mut self) {
        match self {
            Self::Empty => {}
            Self::MinGru { slab, .. } => slab.fill(0.0),
            Self::DeltaNet(v) => {
                for st in v {
                    st.release_memory();
                }
            }
            Self::Titans(v) => {
                for st in v {
                    st.release_memory();
                }
            }
        }
    }

    #[inline]
    fn reset_slot(&mut self, s: usize) {
        match self {
            Self::Empty => {}
            Self::MinGru {
                slab,
                hidden_len,
                x_len,
            } => {
                let stride = *hidden_len + *x_len;
                slab[s * stride..(s + 1) * stride].fill(0.0);
            }
            Self::DeltaNet(v) => v[s].reset(),
            Self::Titans(v) => v[s].reset(),
        }
    }

    #[inline]
    fn release_slot(&mut self, s: usize) {
        match self {
            Self::Empty => {}
            Self::MinGru {
                slab,
                hidden_len,
                x_len,
            } => {
                let stride = *hidden_len + *x_len;
                slab[s * stride..(s + 1) * stride].fill(0.0);
            }
            Self::DeltaNet(v) => v[s].release_memory(),
            Self::Titans(v) => v[s].release_memory(),
        }
    }

    #[inline]
    fn is_finite_fast(&self, s: usize) -> bool {
        match self {
            Self::Empty => true,
            Self::MinGru {
                slab,
                hidden_len,
                x_len,
            } => {
                let stride = *hidden_len + *x_len;
                slab[s * stride..(s + 1) * stride]
                    .iter()
                    .all(|v| v.is_finite())
            }
            Self::DeltaNet(v) => {
                let st = &v[s];
                st.x.iter().all(|v| v.is_finite()) && st.o.iter().all(|v| v.is_finite())
            }
            Self::Titans(v) => {
                let st = &v[s];
                st.x.iter().all(|v| v.is_finite()) && st.o.iter().all(|v| v.is_finite())
            }
        }
    }

    #[inline]
    fn features(&self, s: usize, hidden: usize) -> Option<&[f32]> {
        match self {
            Self::Empty => None,
            Self::MinGru {
                slab,
                hidden_len,
                x_len,
            } => {
                let base = s * (*hidden_len + *x_len) + *hidden_len;
                slab.get(base..base + hidden)
            }
            Self::DeltaNet(v) => v.get(s)?.x.get(..hidden),
            Self::Titans(v) => v.get(s)?.x.get(..hidden),
        }
    }

    #[inline]
    fn copy_into(&self, s: usize, dst: &mut RuntimeState) {
        match (self, dst) {
            (
                Self::MinGru {
                    slab,
                    hidden_len,
                    x_len,
                },
                RuntimeState::Recurrent(st),
            ) => {
                let base = s * (*hidden_len + *x_len);
                st.hidden.copy_from_slice(&slab[base..base + *hidden_len]);
                st.x.copy_from_slice(&slab[base + *hidden_len..base + *hidden_len + *x_len]);
            }
            (Self::DeltaNet(v), RuntimeState::DeltaNet(st)) => st.copy_from(&v[s]),
            (Self::Titans(v), RuntimeState::Titans(st)) => st.copy_from(&v[s]),
            (_, d) => d.reset(),
        }
    }

    #[inline]
    fn store_mingru(&mut self, s: usize, src: &RuntimeState) {
        if let (
            Self::MinGru {
                slab,
                hidden_len,
                x_len,
            },
            RuntimeState::Recurrent(st),
        ) = (self, src)
        {
            let base = s * (*hidden_len + *x_len);
            slab[base..base + *hidden_len].copy_from_slice(&st.hidden);
            slab[base + *hidden_len..base + *hidden_len + *x_len].copy_from_slice(&st.x);
        }
    }

    #[inline]
    fn mingru_slices_mut(&mut self, s: usize) -> Option<(&mut [f32], &mut [f32])> {
        match self {
            Self::MinGru {
                slab,
                hidden_len,
                x_len,
            } => {
                let base = s * (*hidden_len + *x_len);
                let (h, x) = slab[base..base + *hidden_len + *x_len].split_at_mut(*hidden_len);
                Some((h, x))
            }
            _ => None,
        }
    }

    #[inline]
    fn deltanet_mut(&mut self, s: usize) -> Option<&mut DeltaNetState> {
        match self {
            Self::DeltaNet(v) => Some(&mut v[s]),
            _ => None,
        }
    }
}

#[derive(Default)]
struct Shard {
    generation: u64,
    ch: Option<Arc<Champion>>,
    cap: usize,
    cw: usize,
    has_ref_ctx: bool,
    is_global_shard: bool,
    pinned: Vec<u64>,
    clock: Clock,
    states: ShardStates,
    last_ts: Vec<i64>,
    cache: Vec<f32>,
    ctx_cur: Vec<f32>,
    ctx_cur_ts: Vec<i64>,
    ctx_prev: Vec<f32>,
    ctx_prev_ts: Vec<i64>,
    ctx_flags: Vec<u8>,
    step_scratch: StepScratch,
    tape: Vec<f32>,
    obs: Vec<f32>,
    emb: Vec<u8>,
    scratch: Vec<f32>,
    cand: Vec<RuntimeState>,
    cand_cache: Vec<f32>,
    plan_h: Vec<f32>,
    plan_u: Vec<f32>,
    ce_h: Vec<f32>,
    ce_valid: Vec<u32>,
    ce_scratch: crate::cross_entity::CrossEntitySlateScratch,
}

impl Shard {
    fn empty(cap: usize, is_global_shard: bool) -> Self {
        Self {
            cap,
            cw: 1,
            is_global_shard,
            ..Self::default()
        }
    }

    fn pin(&mut self, key: u64) -> bool {
        if self.pinned.contains(&key) {
            return true;
        }
        if self.pinned.len() >= self.cap.saturating_sub(1) {
            return false;
        }
        self.pinned.push(key);
        true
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
        self.has_ref_ctx = ch.model_ref_slots > 0;
        self.clock = Clock::new(cap);
        if self.is_global_shard && ch.model_ref_slots > 0 && cap > 1 {
            self.pin(u64::from(GLOBAL_ENTITY_ID));
        }
        // Allocate flat zero-initialized `calloc` slabs so untouched slots stay on the OS zero
        // page (`0` physical RSS until written) while preserving strictly `0` hot-path allocs on
        // `observe(new entity)` and CLOCK eviction.
        self.states = ShardStates::new_for(p, cap);
        self.last_ts = vec![0; cap];
        self.cache = vec![0.0; cap * self.cw];
        if ch.model_ref_slots > 0 {
            self.ctx_cur = vec![0.0; cap * REF_CTX_DIM];
            self.ctx_cur_ts = vec![0; cap];
            self.ctx_prev = vec![0.0; cap * REF_CTX_DIM];
            self.ctx_prev_ts = vec![0; cap];
            self.ctx_flags = vec![0; cap];
        } else {
            self.ctx_cur.clear();
            self.ctx_cur_ts.clear();
            self.ctx_prev.clear();
            self.ctx_prev_ts.clear();
            self.ctx_flags.clear();
        }
        self.step_scratch.ensure(p);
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
        if let Some(ce) = &ch.cross_entity {
            const CE_CAND_CAP: usize = 64;
            self.ce_h = vec![0.0; CE_CAND_CAP * ce.d_model];
            self.ce_valid = vec![0; CE_CAND_CAP];
            self.ce_scratch =
                crate::cross_entity::CrossEntitySlateScratch::new(CE_CAND_CAP, ce.d_model);
        } else {
            self.ce_h.clear();
            self.ce_valid.clear();
            self.ce_scratch = crate::cross_entity::CrossEntitySlateScratch::default();
        }
    }

    fn reset_all(&mut self) {
        self.clock.clear();
        self.states.reset_all();
        self.last_ts.fill(0);
        self.cache.fill(0.0);
        self.ctx_cur.fill(0.0);
        self.ctx_cur_ts.fill(0);
        self.ctx_prev.fill(0.0);
        self.ctx_prev_ts.fill(0);
        self.ctx_flags.fill(0);
    }

    fn evict(&mut self, key: u64) -> bool {
        let Some(s) = self.clock.evict(key) else {
            return false;
        };
        self.pinned.retain(|&k| k != key);
        self.heal_slot(s);
        self.states.release_slot(s);
        true
    }

    #[inline]
    fn heal_slot(&mut self, s: usize) {
        self.states.reset_slot(s);
        let cw = self.cw;
        self.cache[s * cw..(s + 1) * cw].fill(f32::NAN);
        if self.has_ref_ctx {
            self.ctx_flags[s] = 0;
            self.ctx_cur_ts[s] = 0;
            self.ctx_prev_ts[s] = 0;
            self.ctx_cur[s * REF_CTX_DIM..(s + 1) * REF_CTX_DIM].fill(0.0);
            self.ctx_prev[s * REF_CTX_DIM..(s + 1) * REF_CTX_DIM].fill(0.0);
        }
    }

    fn slot(&mut self, key: u64, ts_ms: i64) -> (usize, f32) {
        let (s, fresh) = self.clock.slot(key, &self.pinned);
        let dt = if fresh {
            self.heal_slot(s);
            self.last_ts[s] = ts_ms;
            0.0
        } else {
            let dt = gap_s(self.last_ts[s], ts_ms);
            // Keep `last_ts` monotonic so an out-of-order late event never rewinds the clock.
            if ts_ms > self.last_ts[s] {
                self.last_ts[s] = ts_ms;
            }
            dt
        };
        (s, dt)
    }

    #[inline]
    fn read_ref_ctx(&self, key: u64, query_ts: i64, dst: &mut [f32]) {
        if !self.has_ref_ctx {
            return;
        }
        let Some(s) = self.clock.touch(key) else {
            return;
        };
        let fl = self.ctx_flags[s];
        if fl == 0 {
            return;
        }
        let off = s * REF_CTX_DIM;
        if self.ctx_cur_ts[s] < query_ts {
            dst.copy_from_slice(&self.ctx_cur[off..off + REF_CTX_DIM]);
        } else if fl >= 2 && self.ctx_prev_ts[s] < query_ts {
            dst.copy_from_slice(&self.ctx_prev[off..off + REF_CTX_DIM]);
        }
    }

    #[inline]
    fn write_ref_ctx(&mut self, s: usize, ts_ms: i64, z: &[f32; REF_CTX_DIM]) {
        if !self.has_ref_ctx {
            return;
        }
        let off = s * REF_CTX_DIM;
        let fl = self.ctx_flags[s];
        if fl == 0 || ts_ms > self.ctx_cur_ts[s] {
            if fl != 0 {
                self.ctx_prev_ts[s] = self.ctx_cur_ts[s];
                self.ctx_prev[off..off + REF_CTX_DIM]
                    .copy_from_slice(&self.ctx_cur[off..off + REF_CTX_DIM]);
                self.ctx_flags[s] = 2;
            } else {
                self.ctx_flags[s] = 1;
            }
            self.ctx_cur_ts[s] = ts_ms;
            self.ctx_cur[off..off + REF_CTX_DIM].copy_from_slice(z);
        } else {
            // Same-ms or out-of-order late event: update `ctx_cur` in place without rewinding
            // `ctx_cur_ts` or corrupting `ctx_prev`, preserving strict `ctx_prev_ts < ctx_cur_ts`.
            self.ctx_cur[off..off + REF_CTX_DIM].copy_from_slice(z);
        }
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
    ref_buf: Vec<[f32; MAX_REF_SLOTS * REF_CTX_DIM]>,
    head_out: Vec<f32>,
    ce_h: Vec<f32>,
    ce_scratch: crate::cross_entity::CrossEntitySlateScratch,
}

impl WaveScratch {
    fn new() -> Self {
        Self {
            generation: 0,
            bufs: WaveBufs::default(),
            tape: Vec::new(),
            obs: Vec::new(),
            emb: Vec::new(),
            ref_buf: Vec::new(),
            head_out: Vec::new(),
            ce_h: Vec::new(),
            ce_scratch: crate::cross_entity::CrossEntitySlateScratch::default(),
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
        if ch.model_ref_slots > 0 {
            if self.ref_buf.len() < WAVE_BATCH {
                self.ref_buf
                    .resize(WAVE_BATCH, [0.0; MAX_REF_SLOTS * REF_CTX_DIM]);
            }
        } else {
            self.ref_buf.clear();
            self.ref_buf.shrink_to_fit();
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
        if let Some(ce) = &ch.cross_entity {
            if self.ce_h.len() < WAVE_BATCH * ce.d_model {
                self.ce_h.resize(WAVE_BATCH * ce.d_model, 0.0);
            }
            if self.ce_scratch.max_entities < WAVE_BATCH || self.ce_scratch.d_model != ce.d_model {
                self.ce_scratch =
                    crate::cross_entity::CrossEntitySlateScratch::new(WAVE_BATCH, ce.d_model);
            }
        }
    }
}

struct MindShardAccess<'a> {
    core: &'a MemberCore,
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
        let mut g = lock(&self.core.shards[self.core.shard_of(ent)]);
        if g.generation != self.gen {
            return;
        }
        let Some(slot) = Self::resolve_slot(&g, ent, &mut self.slots[idx]) else {
            return;
        };
        if let Some(st) = g.states.deltanet_mut(slot) {
            f(st);
        }
    }
}

impl StateAccess<crate::titans::TitansState> for MindShardAccess<'_> {
    #[inline]
    fn with_state(&mut self, idx: usize, f: impl FnOnce(&mut crate::titans::TitansState)) {
        let ent = self.ents[idx];
        let mut g = lock(&self.core.shards[self.core.shard_of(ent)]);
        if g.generation != self.gen {
            return;
        }
        let Some(slot) = Self::resolve_slot(&g, ent, &mut self.slots[idx]) else {
            return;
        };
        if let ShardStates::Titans(v) = &mut g.states {
            if let Some(st) = v.get_mut(slot) {
                f(st);
            }
        }
    }
}

impl MinGruStateAccess for MindShardAccess<'_> {
    #[inline]
    fn with_mingru_slices(&mut self, idx: usize, f: impl FnOnce(&mut [f32], &mut [f32])) {
        let ent = self.ents[idx];
        let mut g = lock(&self.core.shards[self.core.shard_of(ent)]);
        if g.generation != self.gen {
            return;
        }
        let Some(slot) = Self::resolve_slot(&g, ent, &mut self.slots[idx]) else {
            return;
        };
        if let Some((h, x)) = g.states.mingru_slices_mut(slot) {
            f(h, x);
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

type PeerSlots = Arc<[OnceLock<Arc<Mind>>; MAX_ENSEMBLE - 1]>;

#[derive(Clone, Copy)]
struct StagedMeta {
    entity: u64,
    ts_ms: i64,
    kind: u16,
    global: bool,
    group: Option<u64>,
    refs: [Option<u64>; MAX_REF_SLOTS],
    refs_len: u8,
    tape_off: usize,
    emb_off: usize,
    emb_len: usize,
    emb_scale: f32,
    has_emb: bool,
}

#[derive(Clone, Copy, Default)]
struct WaveTask {
    member: u8,
    start: u8,
    /// `0` = run full `StagedWave` via `run_staged_core`; `> 0` = run slice `start..start+len`.
    len: u8,
    /// Bit 0: isolated `w_len == 1` event (`observe_self` for 0-ULP parity with `threads = 1`).
    /// Bit 1: enable lock-free `RowAssist` on this `B = 1` anchor task.
    flags: u8,
}

const TASK_SINGLE_STEP: u8 = 1;
const TASK_ROW_ASSIST: u8 = 2;

struct StagedWave {
    tape_dim: usize,
    items: Vec<StagedMeta>,
    tape: Vec<f32>,
    emb: Vec<i8>,
    tasks: [WaveTask; MAX_POOL_TASKS],
    n_tasks: usize,
}

impl StagedWave {
    fn new(tape_dim: usize, emb_dim: usize) -> Self {
        Self {
            tape_dim,
            items: Vec::with_capacity(STAGE_CAP),
            tape: vec![0.0; STAGE_CAP * tape_dim],
            emb: Vec::with_capacity(STAGE_CAP * emb_dim),
            tasks: [WaveTask::default(); MAX_POOL_TASKS],
            n_tasks: 0,
        }
    }

    fn stage<E: Event>(&mut self, events: &[E], target_kinds: &[bool]) -> usize {
        self.items.clear();
        self.emb.clear();
        let tape_dim = self.tape_dim;
        let enc_n = E::OBS_DIM.min(tape_dim);
        for e in events {
            if target_kinds
                .get(usize::from(e.kind()))
                .copied()
                .unwrap_or(false)
            {
                continue;
            }
            let idx = self.items.len();
            let tape_off = idx * tape_dim;
            let dst = &mut self.tape[tape_off..tape_off + tape_dim];
            e.encode(&mut dst[..enc_n]);
            dst[enc_n..].fill(0.0);
            let mut refs = [None; MAX_REF_SLOTS];
            let src_refs = e.refs();
            let refs_len = src_refs.len().min(MAX_REF_SLOTS);
            refs[..refs_len].copy_from_slice(&src_refs[..refs_len]);
            let (emb_off, emb_len, emb_scale, has_emb) = if let Some((sc, q)) = e.text() {
                let off = self.emb.len();
                self.emb.extend_from_slice(q);
                (off, q.len(), sc, true)
            } else {
                (0, 0, 0.0, false)
            };
            self.items.push(StagedMeta {
                entity: e.entity(),
                ts_ms: e.ts_ms(),
                kind: e.kind(),
                global: e.global(),
                group: e.group(),
                refs,
                refs_len: refs_len as u8,
                tape_off,
                emb_off,
                emb_len,
                emb_scale,
                has_emb,
            });
        }
        self.items.len()
    }

    fn stage_all<E: Event>(
        tape_dim: usize,
        emb_dim: usize,
        events: &[E],
        target_kinds: &[bool],
    ) -> Self {
        let mut w = Self {
            tape_dim,
            items: Vec::with_capacity(events.len()),
            tape: vec![0.0; events.len() * tape_dim],
            emb: Vec::with_capacity(events.len() * emb_dim),
            tasks: [WaveTask::default(); MAX_POOL_TASKS],
            n_tasks: 0,
        };
        w.stage(events, target_kinds);
        w
    }
}

#[derive(Clone, Copy)]
struct StagedRef<'a> {
    wave: &'a StagedWave,
    idx: usize,
}

impl Event for StagedRef<'_> {
    const FIELDS: &'static [crate::event::FieldDesc] = &[];
    const KINDS: &'static [&'static str] = &[];
    const OBS_DIM: usize = usize::MAX;
    #[inline]
    fn entity(&self) -> u64 {
        self.wave.items[self.idx].entity
    }
    #[inline]
    fn ts_ms(&self) -> i64 {
        self.wave.items[self.idx].ts_ms
    }
    #[inline]
    fn kind(&self) -> u16 {
        self.wave.items[self.idx].kind
    }
    #[inline]
    fn encode(&self, slot: &mut [f32]) {
        let off = self.wave.items[self.idx].tape_off;
        let src = &self.wave.tape[off..off + self.wave.tape_dim];
        let n = src.len().min(slot.len());
        slot[..n].copy_from_slice(&src[..n]);
        slot[n..].fill(0.0);
    }
    #[inline]
    fn text(&self) -> Option<(f32, &[i8])> {
        let m = &self.wave.items[self.idx];
        m.has_emb.then(|| {
            (
                m.emb_scale,
                &self.wave.emb[m.emb_off..m.emb_off + m.emb_len],
            )
        })
    }
    #[inline]
    fn group(&self) -> Option<u64> {
        self.wave.items[self.idx].group
    }
    #[inline]
    fn global(&self) -> bool {
        self.wave.items[self.idx].global
    }
    #[inline]
    fn refs(&self) -> &[Option<u64>] {
        let m = &self.wave.items[self.idx];
        &m.refs[..usize::from(m.refs_len)]
    }
}

fn run_staged_core(core: &MemberCore, stage: &StagedWave) -> Result<(), PolicyError> {
    let n = stage.items.len();
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        return core.observe_self(&StagedRef {
            wave: stage,
            idx: 0,
        });
    }
    let mut refs = [StagedRef {
        wave: stage,
        idx: 0,
    }; STAGE_CAP];
    for (i, r) in refs[..n].iter_mut().enumerate() {
        r.idx = i;
    }
    core.observe_wave_self(&refs[..n])
}

#[inline]
fn pool_member_core(shared: &PoolShared, member: u8) -> Option<&MemberCore> {
    if member == 0 {
        Some(&shared.root)
    } else {
        shared
            .peers
            .get(usize::from(member - 1))?
            .get()
            .map(|p| &*p.core)
    }
}

/// Lock-free, ABA-free, zero-`unsafe`, zero-alloc 64-row parallel matvec assistant for a single
/// heavy `DeltaNet` anchor on `B = 1` steps. At most one anchor task (`TASK_ROW_ASSIST`) publishes
/// ops per wave; all idle pool workers + the publisher execute `matvec_fma4` on disjoint 64-row
/// strips (0-ULP bit-exact with single-threaded `matvec_fma4`, zero redundant weight reads).
struct RowAssist {
    /// Packed `(seq: u32 << 32) | next_row: u32`. `0` = parked (no active op).
    cursor: AtomicU64,
    done_rows: AtomicU32,
    layer: AtomicU32,
    op_tag: AtomicU8,
    op_arg: AtomicU8,
    rows: AtomicU32,
    cols: AtomicU32,
    seq_counter: AtomicU32,
    x_in: Box<[AtomicU32]>,
    y_out: Box<[AtomicU32]>,
}

impl RowAssist {
    fn new() -> Self {
        Self {
            cursor: AtomicU64::new(0),
            done_rows: AtomicU32::new(0),
            layer: AtomicU32::new(0),
            op_tag: AtomicU8::new(0),
            op_arg: AtomicU8::new(0),
            rows: AtomicU32::new(0),
            cols: AtomicU32::new(0),
            seq_counter: AtomicU32::new(0),
            x_in: (0..MAX_ASSIST_IN)
                .map(|_| AtomicU32::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            y_out: (0..MAX_ASSIST_OUT)
                .map(|_| AtomicU32::new(0))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        }
    }

    #[inline]
    fn encode_op(op: AssistOp) -> (u8, u8) {
        match op {
            AssistOp::SwaQkv => (0, 0),
            AssistOp::SwaOut => (1, 0),
            AssistOp::InProj => (2, 0),
            AssistOp::OutProj => (3, 0),
            AssistOp::MoeW1(e) => (4, e),
            AssistOp::MoeW2(e) => (5, e),
        }
    }

    #[inline]
    fn decode_op(tag: u8, arg: u8) -> Option<AssistOp> {
        match tag {
            0 => Some(AssistOp::SwaQkv),
            1 => Some(AssistOp::SwaOut),
            2 => Some(AssistOp::InProj),
            3 => Some(AssistOp::OutProj),
            4 => Some(AssistOp::MoeW1(arg)),
            5 => Some(AssistOp::MoeW2(arg)),
            _ => None,
        }
    }

    #[inline]
    fn claim_strip(&self) -> Option<(u32, usize, usize)> {
        loop {
            let cur = self.cursor.load(Ordering::Acquire);
            let seq = (cur >> 32) as u32;
            if seq == 0 {
                return None;
            }
            let r0 = cur as u32;
            let rows = self.rows.load(Ordering::Relaxed);
            if r0 >= rows {
                return None;
            }
            let r1 = r0.saturating_add(ASSIST_STRIP as u32).min(rows);
            let next = (u64::from(seq) << 32) | u64::from(r1);
            if self
                .cursor
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some((seq, r0 as usize, r1 as usize));
            }
        }
    }

    /// Help execute strips of any active op on `dn`, reusing caller's stack buffers (`0` allocs).
    fn help_active(
        &self,
        dn: &DeltaNetPolicy,
        bf16: Option<&DeltaNetBf16>,
        last_seq: &mut u32,
        x_local: &mut [f32; MAX_ASSIST_IN],
        y_local: &mut [f32; ASSIST_STRIP],
    ) -> bool {
        let mut did_work = false;
        while let Some((seq, r0, r1)) = self.claim_strip() {
            did_work = true;
            let layer = self.layer.load(Ordering::Relaxed) as usize;
            let cols = self.cols.load(Ordering::Relaxed) as usize;
            if *last_seq != seq {
                for (dst, src) in x_local[..cols].iter_mut().zip(&self.x_in[..cols]) {
                    *dst = f32::from_bits(src.load(Ordering::Relaxed));
                }
                *last_seq = seq;
            }
            if let Some(op) = Self::decode_op(
                self.op_tag.load(Ordering::Relaxed),
                self.op_arg.load(Ordering::Relaxed),
            ) {
                if let Some((w, b, _, w_cols)) = dn.assist_weights(layer, op, bf16) {
                    if w_cols == cols {
                        let strip = r1 - r0;
                        matvec_weight_fma4::<false>(
                            w.slice_rows(r0, r1, cols),
                            &b[r0..r1],
                            &x_local[..cols],
                            strip,
                            cols,
                            &mut y_local[..strip],
                        );
                        for (dst, &v) in self.y_out[r0..r1].iter().zip(&y_local[..strip]) {
                            dst.store(v.to_bits(), Ordering::Relaxed);
                        }
                    }
                }
            }
            self.done_rows
                .fetch_add((r1 - r0) as u32, Ordering::Release);
        }
        did_work
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_and_run<const ADD: bool>(
        &self,
        layer: usize,
        op: AssistOp,
        w: WeightRef<'_>,
        b: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
    ) {
        if rows * cols < ASSIST_MIN_FLOPS
            || cols > MAX_ASSIST_IN
            || rows > MAX_ASSIST_OUT
            || rows <= ASSIST_STRIP
        {
            matvec_weight_fma4::<ADD>(w, b, x, rows, cols, out);
            return;
        }
        // Populate immutable op metadata + input vector while `cursor == 0` (parked).
        for (dst, &v) in self.x_in[..cols].iter().zip(&x[..cols]) {
            dst.store(v.to_bits(), Ordering::Relaxed);
        }
        let (tag, arg) = Self::encode_op(op);
        self.layer.store(layer as u32, Ordering::Relaxed);
        self.op_tag.store(tag, Ordering::Relaxed);
        self.op_arg.store(arg, Ordering::Relaxed);
        self.rows.store(rows as u32, Ordering::Relaxed);
        self.cols.store(cols as u32, Ordering::Relaxed);
        self.done_rows.store(0, Ordering::Relaxed);
        let mut seq = self.seq_counter.load(Ordering::Relaxed).wrapping_add(1);
        if seq == 0 {
            seq = 1;
        }
        self.seq_counter.store(seq, Ordering::Relaxed);
        self.cursor.store(u64::from(seq) << 32, Ordering::Release);

        // Publisher steals strips directly onto `out` (zero extra copy for publisher's own rows),
        // while idle helpers fill their claimed strips into `y_out`!
        let mut y_local = [0.0f32; ASSIST_STRIP];
        let mut own_done = 0u32;
        while let Some((_, r0, r1)) = self.claim_strip() {
            let strip = r1 - r0;
            matvec_weight_fma4::<false>(
                w.slice_rows(r0, r1, cols),
                &b[r0..r1],
                &x[..cols],
                strip,
                cols,
                &mut y_local[..strip],
            );
            for (dst, &v) in self.y_out[r0..r1].iter().zip(&y_local[..strip]) {
                dst.store(v.to_bits(), Ordering::Relaxed);
            }
            own_done += strip as u32;
        }
        if own_done > 0 {
            self.done_rows.fetch_add(own_done, Ordering::Release);
        }
        while self.done_rows.load(Ordering::Acquire) < rows as u32 {
            std::hint::spin_loop();
        }
        self.cursor.store(0, Ordering::Release);
        if ADD {
            for (dst, src) in out[..rows].iter_mut().zip(&self.y_out[..rows]) {
                *dst += f32::from_bits(src.load(Ordering::Relaxed));
            }
        } else {
            for (dst, src) in out[..rows].iter_mut().zip(&self.y_out[..rows]) {
                *dst = f32::from_bits(src.load(Ordering::Relaxed));
            }
        }
    }
}

struct AssistRunner<'a>(&'a RowAssist);

impl MatvecRunner for AssistRunner<'_> {
    #[inline]
    fn matvec(
        &self,
        layer: usize,
        op: AssistOp,
        w: WeightRef<'_>,
        b: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
    ) {
        self.0
            .publish_and_run::<false>(layer, op, w, b, x, rows, cols, out);
    }

    #[inline]
    fn matvec_add(
        &self,
        layer: usize,
        op: AssistOp,
        w: WeightRef<'_>,
        b: &[f32],
        x: &[f32],
        rows: usize,
        cols: usize,
        out: &mut [f32],
    ) {
        self.0
            .publish_and_run::<true>(layer, op, w, b, x, rows, cols, out);
    }
}

struct ActiveTaskGuard<'a>(&'a AtomicUsize);

impl Drop for ActiveTaskGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[inline]
fn exec_pool_task(
    shared: &PoolShared,
    stage: &StagedWave,
    task: WaveTask,
) -> Result<(), PolicyError> {
    let _active = ActiveTaskGuard(&shared.active_tasks);
    let Some(core) = pool_member_core(shared, task.member) else {
        return Ok(());
    };
    if task.len == 0 {
        run_staged_core(core, stage)
    } else if (task.flags & TASK_SINGLE_STEP) != 0 {
        let start = usize::from(task.start);
        let end = start + usize::from(task.len);
        let ref_k = core.ref_slots_active.load(Ordering::Acquire);
        let use_assist = (task.flags & TASK_ROW_ASSIST) != 0;
        for idx in start..end {
            let item = &stage.items[idx];
            if item.global && ref_k == 0 {
                continue;
            }
            let sr = StagedRef { wave: stage, idx };
            if use_assist {
                core.observe_self_with(&sr, &AssistRunner(&shared.assist))?;
            } else {
                core.observe_self(&sr)?;
            }
        }
        Ok(())
    } else {
        core.observe_staged_subwave(stage, usize::from(task.start), usize::from(task.len))
    }
}

struct PoolCoord {
    first_err: Option<PolicyError>,
    shutdown: bool,
}

struct PoolShared {
    root: Arc<MemberCore>,
    peers: PeerSlots,
    stage: RwLock<StagedWave>,
    coord: Mutex<PoolCoord>,
    wake_workers: Condvar,
    wake_caller: Condvar,
    epoch_atomic: AtomicU64,
    shutdown_atomic: AtomicBool,
    n_tasks_atomic: AtomicUsize,
    next_task: AtomicUsize,
    active_tasks: AtomicUsize,
    assist_member: AtomicU8,
    parked_workers: AtomicUsize,
    workers_done_atomic: AtomicUsize,
    caller_parked: AtomicBool,
    has_err: AtomicBool,
    assist: RowAssist,
    n_workers: usize,
}

struct MemberPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl MemberPool {
    fn new(
        n_workers: usize,
        root: Arc<MemberCore>,
        peers: PeerSlots,
        tape_dim: usize,
        emb_dim: usize,
    ) -> Self {
        let shared = Arc::new(PoolShared {
            root,
            peers,
            stage: RwLock::new(StagedWave::new(tape_dim, emb_dim)),
            coord: Mutex::new(PoolCoord {
                first_err: None,
                shutdown: false,
            }),
            wake_workers: Condvar::new(),
            wake_caller: Condvar::new(),
            epoch_atomic: AtomicU64::new(0),
            shutdown_atomic: AtomicBool::new(false),
            n_tasks_atomic: AtomicUsize::new(0),
            next_task: AtomicUsize::new(0),
            active_tasks: AtomicUsize::new(0),
            assist_member: AtomicU8::new(u8::MAX),
            parked_workers: AtomicUsize::new(0),
            workers_done_atomic: AtomicUsize::new(0),
            caller_parked: AtomicBool::new(false),
            has_err: AtomicBool::new(false),
            assist: RowAssist::new(),
            n_workers,
        });
        let mut workers = Vec::with_capacity(n_workers);
        for w in 0..n_workers {
            let s = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("watt-mind-{w}"))
                .spawn(move || Self::worker_loop(&s))
                .expect("spawn watt-mind member worker");
            workers.push(handle);
        }
        Self { shared, workers }
    }

    fn help_until_done(
        shared: &PoolShared,
        assist_member: u8,
        x_local: &mut [f32; MAX_ASSIST_IN],
        y_local: &mut [f32; ASSIST_STRIP],
    ) {
        if assist_member == u8::MAX || shared.active_tasks.load(Ordering::Acquire) == 0 {
            return;
        }
        let Some(ch) = pool_member_core(shared, assist_member).and_then(MemberCore::current) else {
            return;
        };
        let RuntimePolicy::DeltaNet(dn) = &ch.policy else {
            return;
        };
        let bf16 = ch.quant.as_ref().and_then(BulkQuant::as_deltanet);
        let mut last_seq = 0u32;
        while shared.active_tasks.load(Ordering::Acquire) > 0 {
            if !shared
                .assist
                .help_active(dn, bf16, &mut last_seq, x_local, y_local)
            {
                std::hint::spin_loop();
            }
        }
    }

    fn worker_loop(shared: &PoolShared) {
        let mut seen_epoch = 0u64;
        let mut x_local = [0.0f32; MAX_ASSIST_IN];
        let mut y_local = [0.0f32; ASSIST_STRIP];
        loop {
            // Hybrid short spin-wait before parking on Condvar (eliminates futex wake stalls
            // during bursts while keeping 0% idle CPU when quiet).
            let mut ep = shared.epoch_atomic.load(Ordering::Acquire);
            if ep == seen_epoch && !shared.shutdown_atomic.load(Ordering::Acquire) {
                for _ in 0..POOL_SPIN_ITERS {
                    std::hint::spin_loop();
                    ep = shared.epoch_atomic.load(Ordering::Acquire);
                    if ep != seen_epoch || shared.shutdown_atomic.load(Ordering::Acquire) {
                        break;
                    }
                }
            }
            if ep == seen_epoch {
                let mut g = lock(&shared.coord);
                loop {
                    if g.shutdown || shared.shutdown_atomic.load(Ordering::SeqCst) {
                        return;
                    }
                    ep = shared.epoch_atomic.load(Ordering::SeqCst);
                    if ep != seen_epoch {
                        break;
                    }
                    shared.parked_workers.fetch_add(1, Ordering::SeqCst);
                    // Re-check after publishing parked_workers (Dekker SeqCst barrier: zero lost wakeups).
                    ep = shared.epoch_atomic.load(Ordering::SeqCst);
                    if ep == seen_epoch && !g.shutdown {
                        g = shared
                            .wake_workers
                            .wait(g)
                            .unwrap_or_else(PoisonError::into_inner);
                    }
                    shared.parked_workers.fetch_sub(1, Ordering::SeqCst);
                }
            }
            if shared.shutdown_atomic.load(Ordering::Acquire) {
                break;
            }
            seen_epoch = ep;
            let n_tasks = shared.n_tasks_atomic.load(Ordering::Acquire);
            let assist_m = shared.assist_member.load(Ordering::Acquire);
            let mut err = None;
            if shared.next_task.load(Ordering::Acquire) < n_tasks {
                let stage_guard = rlock(&shared.stage);
                loop {
                    let t = shared.next_task.fetch_add(1, Ordering::AcqRel);
                    if t >= n_tasks {
                        break;
                    }
                    if let Err(e) = exec_pool_task(shared, &stage_guard, stage_guard.tasks[t]) {
                        if err.is_none() {
                            err = Some(e);
                        }
                    }
                }
            }
            Self::help_until_done(shared, assist_m, &mut x_local, &mut y_local);
            if let Some(e) = err {
                let mut g = lock(&shared.coord);
                if g.first_err.is_none() {
                    g.first_err = Some(e);
                }
                shared.has_err.store(true, Ordering::Release);
            }
            let done = shared.workers_done_atomic.fetch_add(1, Ordering::SeqCst) + 1;
            if done == shared.n_workers && shared.caller_parked.load(Ordering::SeqCst) {
                let _g = lock(&shared.coord);
                shared.wake_caller.notify_one();
            }
        }
    }

    fn run_queued(&self, n_tasks: usize, assist_member: u8) -> Result<(), PolicyError> {
        if n_tasks == 0 {
            return Ok(());
        }
        if n_tasks == 1 && assist_member == u8::MAX {
            self.shared.active_tasks.store(1, Ordering::Release);
            let stage_guard = rlock(&self.shared.stage);
            return exec_pool_task(&self.shared, &stage_guard, stage_guard.tasks[0]);
        }
        self.shared.n_tasks_atomic.store(n_tasks, Ordering::Release);
        self.shared.active_tasks.store(n_tasks, Ordering::Release);
        self.shared
            .assist_member
            .store(assist_member, Ordering::Release);
        self.shared.next_task.store(0, Ordering::Release);
        self.shared.workers_done_atomic.store(0, Ordering::Release);
        self.shared.has_err.store(false, Ordering::Relaxed);
        let next_epoch = self
            .shared
            .epoch_atomic
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        self.shared.epoch_atomic.store(next_epoch, Ordering::SeqCst);
        if self.shared.parked_workers.load(Ordering::SeqCst) > 0 {
            let _g = lock(&self.shared.coord);
            self.shared.wake_workers.notify_all();
        }
        let local_err = {
            let stage_guard = rlock(&self.shared.stage);
            let mut local_err = None;
            loop {
                let t = self.shared.next_task.fetch_add(1, Ordering::AcqRel);
                if t >= n_tasks {
                    break;
                }
                if let Err(e) = exec_pool_task(&self.shared, &stage_guard, stage_guard.tasks[t]) {
                    if local_err.is_none() {
                        local_err = Some(e);
                    }
                }
            }
            local_err
        };
        if assist_member != u8::MAX && self.shared.active_tasks.load(Ordering::Acquire) > 0 {
            let mut x_local = [0.0f32; MAX_ASSIST_IN];
            let mut y_local = [0.0f32; ASSIST_STRIP];
            Self::help_until_done(&self.shared, assist_member, &mut x_local, &mut y_local);
        }
        // Short spin-wait for workers to finish before parking on Condvar.
        if self.shared.workers_done_atomic.load(Ordering::Acquire) < self.shared.n_workers {
            for _ in 0..POOL_SPIN_ITERS {
                std::hint::spin_loop();
                if self.shared.workers_done_atomic.load(Ordering::Acquire) >= self.shared.n_workers
                {
                    break;
                }
            }
        }
        if self.shared.workers_done_atomic.load(Ordering::SeqCst) < self.shared.n_workers {
            let mut g = lock(&self.shared.coord);
            self.shared.caller_parked.store(true, Ordering::SeqCst);
            while self.shared.workers_done_atomic.load(Ordering::SeqCst) < self.shared.n_workers {
                g = self
                    .shared
                    .wake_caller
                    .wait(g)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            self.shared.caller_parked.store(false, Ordering::SeqCst);
        }
        let worker_err = if self.shared.has_err.load(Ordering::Acquire) {
            let mut g = lock(&self.shared.coord);
            g.first_err.take()
        } else {
            None
        };
        if let Some(e) = local_err.or(worker_err) {
            return Err(e);
        }
        Ok(())
    }

    fn dispatch<E: Event>(
        &self,
        root: &Mind,
        n_peers: usize,
        events: &[E],
    ) -> Result<(), PolicyError> {
        self.dispatch_masked(root, n_peers, events, u64::MAX)
    }

    fn dispatch_masked<E: Event>(
        &self,
        root: &Mind,
        n_peers: usize,
        events: &[E],
        member_mask: u64,
    ) -> Result<(), PolicyError> {
        let n_members = (1 + n_peers).min(MAX_ENSEMBLE);
        let n_threads = 1 + self.shared.n_workers;
        let mut costs = [1u64; MAX_ENSEMBLE];
        let mut order = [0u8; MAX_ENSEMBLE];
        let mut active_len = 0usize;
        let mut total_cost = 0u128;
        let mut max_cost = 1u64;
        let mut min_cost = u64::MAX;
        let mut ref_k_max = 0usize;
        for (m, cost_slot) in costs.iter_mut().enumerate().take(n_members) {
            if (member_mask >> m) & 1 == 0 {
                continue;
            }
            order[active_len] = m as u8;
            active_len += 1;
            if let Some(core) = pool_member_core(&self.shared, m as u8) {
                let c = core.compute_cost.load(Ordering::Relaxed).max(1);
                *cost_slot = c;
                max_cost = max_cost.max(c);
                min_cost = min_cost.min(c);
                total_cost += u128::from(c);
                ref_k_max = ref_k_max.max(core.ref_slots_active.load(Ordering::Acquire));
            } else {
                min_cost = min_cost.min(1);
                total_cost += 1;
            }
        }
        if active_len == 0 {
            return Ok(());
        }
        total_cost = total_cost.max(1);
        // LPT order: schedule heaviest active members first so long-pole anchors start immediately.
        for i in 1..active_len {
            let key = order[i];
            let key_cost = costs[usize::from(key)];
            let mut j = i;
            while j > 0 && costs[usize::from(order[j - 1])] < key_cost {
                order[j] = order[j - 1];
                j -= 1;
            }
            order[j] = key;
        }
        let max_share =
            ((u128::from(n_threads as u64) * u128::from(max_cost)).div_ceil(total_cost)) as usize;
        // Enable lock-free row-parallel `B = 1` assist on the heaviest anchor whenever it is large
        // enough to amortize synchronization AND extra threads are (or will become) idle.
        let assist_on_single = max_cost >= ASSIST_MIN_FLOPS as u64
            && n_threads >= 2
            && (n_threads > active_len || active_len == 1 || max_cost >= 2 * min_cost);

        for chunk in events.chunks(STAGE_CAP) {
            let staged = wlock(&self.shared.stage).stage(chunk, &root.core.target_kinds);
            if staged == 0 {
                continue;
            }
            // Fast path for single-event dispatch (e.g. `observe(&e)`): 1 task per active member +
            // optional lock-free `RowAssist` on the heaviest anchor!
            if staged == 1 {
                let am = if assist_on_single { order[0] } else { u8::MAX };
                {
                    let mut st = wlock(&self.shared.stage);
                    for (t, &m) in order[..active_len].iter().enumerate() {
                        let flags = TASK_SINGLE_STEP
                            | if assist_on_single && t == 0 {
                                TASK_ROW_ASSIST
                            } else {
                                0
                            };
                        st.tasks[t] = WaveTask {
                            member: m,
                            start: 0,
                            len: 1,
                            flags,
                        };
                    }
                    st.n_tasks = active_len;
                }
                self.run_queued(active_len, am)?;
                continue;
            }
            // Fast path for balanced homogeneous ensemble where `T <= K_active` (no intra-member split needed).
            if active_len >= 2 && max_share <= 1 {
                {
                    let mut st = wlock(&self.shared.stage);
                    for (t, &m) in order[..active_len].iter().enumerate() {
                        st.tasks[t] = WaveTask {
                            member: m,
                            start: 0,
                            len: 0,
                            flags: 0,
                        };
                    }
                    st.n_tasks = active_len;
                }
                self.run_queued(active_len, u8::MAX)?;
                continue;
            }

            // Work-stealing sub-wave path: partition staged slice into maximal strictly
            // conflict-free (WAW + RAW + WAR-free) waves, then split each wave across threads
            // proportionally to each member's compute cost in LPT order.
            let mut pos = 0usize;
            while pos < staged {
                let (w_start, w_len) = {
                    let st = rlock(&self.shared.stage);
                    while pos < staged && st.items[pos].global && ref_k_max == 0 {
                        pos += 1;
                    }
                    let start = pos;
                    let mut len = 0usize;
                    let mut ents = [0u64; STAGE_CAP];
                    let mut refs_seen = [0u64; STAGE_CAP * MAX_REF_SLOTS];
                    let mut n_refs = 0usize;
                    while pos < staged {
                        let item = &st.items[pos];
                        if item.global && ref_k_max == 0 {
                            break;
                        }
                        let ent = if item.global {
                            u64::from(GLOBAL_ENTITY_ID)
                        } else {
                            item.entity
                        };
                        if ents[..len].contains(&ent) {
                            break;
                        }
                        if ref_k_max > 0 {
                            let raw_conflict = item.refs[..usize::from(item.refs_len)]
                                .iter()
                                .flatten()
                                .any(|r| ents[..len].contains(r));
                            let war_conflict = refs_seen[..n_refs].contains(&ent);
                            if raw_conflict || war_conflict {
                                break;
                            }
                            for &r in item.refs[..usize::from(item.refs_len)].iter().flatten() {
                                if !refs_seen[..n_refs].contains(&r) {
                                    refs_seen[n_refs] = r;
                                    n_refs += 1;
                                }
                            }
                        }
                        ents[len] = ent;
                        len += 1;
                        pos += 1;
                    }
                    (start, len)
                };
                if w_len == 0 {
                    continue;
                }
                let (n_tasks, am) = {
                    let mut st = wlock(&self.shared.stage);
                    let mut nt = 0usize;
                    if w_len == 1 {
                        let am = if assist_on_single { order[0] } else { u8::MAX };
                        for (t, &m) in order[..active_len].iter().enumerate() {
                            let flags = TASK_SINGLE_STEP
                                | if assist_on_single && t == 0 {
                                    TASK_ROW_ASSIST
                                } else {
                                    0
                                };
                            st.tasks[nt] = WaveTask {
                                member: m,
                                start: w_start as u8,
                                len: 1,
                                flags,
                            };
                            nt += 1;
                        }
                        st.n_tasks = nt;
                        (nt, am)
                    } else if w_len < 4 {
                        // Short burst waves (`w_len = 2, 3`): `matvec_fma4` (`dot4_f32_fma8` 8-way
                        // k-SIMD) is 2.5-3.5x faster than narrow `N = 1, 2` matmat tiles AND 0-ULP
                        // bit-identical with `observe_wave_self`'s `< 4` path. Split heavy members
                        // (`share >= 2`) into 1 event per thread in LPT order!
                        for &m in &order[..active_len] {
                            let share = ((u128::from(n_threads as u64)
                                * u128::from(costs[usize::from(m)]))
                            .div_ceil(total_cost)) as usize;
                            let chunks = share.clamp(1, w_len);
                            let base = w_len / chunks;
                            let rem = w_len % chunks;
                            let mut off = w_start;
                            for c in 0..chunks {
                                let clen = base + usize::from(c < rem);
                                st.tasks[nt] = WaveTask {
                                    member: m,
                                    start: off as u8,
                                    len: clen as u8,
                                    flags: TASK_SINGLE_STEP,
                                };
                                nt += 1;
                                off += clen;
                            }
                        }
                        st.n_tasks = nt;
                        (nt, u8::MAX)
                    } else {
                        let min_chunks = w_len.div_ceil(WAVE_BATCH);
                        for &m in &order[..active_len] {
                            let share = ((u128::from(n_threads as u64)
                                * u128::from(costs[usize::from(m)]))
                            .div_ceil(total_cost)) as usize;
                            let min_chunk = if w_len >= 12 { 4 } else { 2 };
                            let max_chunks = (w_len / min_chunk).max(1);
                            let chunks = (min_chunks + share.saturating_sub(1))
                                .clamp(min_chunks, max_chunks);
                            let base = w_len / chunks;
                            let rem = w_len % chunks;
                            let mut off = w_start;
                            for c in 0..chunks {
                                let clen = base + usize::from(c < rem);
                                st.tasks[nt] = WaveTask {
                                    member: m,
                                    start: off as u8,
                                    len: clen as u8,
                                    flags: 0,
                                };
                                nt += 1;
                                off += clen;
                            }
                        }
                        st.n_tasks = nt;
                        (nt, u8::MAX)
                    }
                };
                self.run_queued(n_tasks, am)?;
            }
        }
        Ok(())
    }
}

impl Drop for MemberPool {
    fn drop(&mut self) {
        self.shared.shutdown_atomic.store(true, Ordering::SeqCst);
        {
            let mut g = lock(&self.shared.coord);
            g.shutdown = true;
            self.shared.wake_workers.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// Per-member serving state shared via `Arc` between a [`Mind`] and its persistent
/// [`MemberPool`] workers (so every worker can steal sub-wave chunks on ANY member `0..K`,
/// including member `0` and single-model `K = 1` serving, with zero reference cycles and
/// zero `unsafe`).
struct MemberCore {
    target_kinds: Vec<bool>,
    emb_dim: usize,
    dedicated_global: bool,
    champion: RwLock<Option<Arc<Champion>>>,
    shards: Vec<Mutex<Shard>>,
    wave_pool: Vec<Mutex<WaveScratch>>,
    generation: AtomicU64,
    compute_cost: AtomicU64,
    ref_slots_active: AtomicUsize,
    ref_slot_map: [AtomicU8; MAX_REF_SLOTS],
    adaptive_min: AtomicU8,
    adaptive_max: AtomicU8,
    adaptive_eps_bits: AtomicU32,
    last_loops: AtomicU8,
    events_observed: AtomicU64,
    state_resets: AtomicU64,
}

impl MemberCore {
    fn new(target_kinds: Vec<bool>, emb_dim: usize, cap: usize, has_ref_slots: bool) -> Self {
        // Shards 0..SHARDS hold regular entities; when `ref_slots` is declared, shard `SHARDS`
        // is dedicated exclusively to `GLOBAL_ENTITY_ID = 0` (1 slot) so global state is never
        // evicted by high-cardinality bursts and `gather_ref_ctx(0)` never contends with Shard 0.
        let n_shards = SHARDS + usize::from(has_ref_slots);
        let shards = (0..n_shards)
            .map(|i| {
                let sh_cap = if has_ref_slots && i == SHARDS { 1 } else { cap };
                Mutex::new(Shard::empty(sh_cap, i == 0 || i == SHARDS))
            })
            .collect();
        Self {
            target_kinds,
            emb_dim,
            dedicated_global: has_ref_slots,
            champion: RwLock::new(None),
            shards,
            wave_pool: (0..SHARDS)
                .map(|_| Mutex::new(WaveScratch::new()))
                .collect(),
            generation: AtomicU64::new(0),
            compute_cost: AtomicU64::new(1),
            ref_slots_active: AtomicUsize::new(0),
            ref_slot_map: std::array::from_fn(|_| AtomicU8::new(u8::MAX)),
            adaptive_min: AtomicU8::new(0),
            adaptive_max: AtomicU8::new(0),
            adaptive_eps_bits: AtomicU32::new(0),
            last_loops: AtomicU8::new(0),
            events_observed: AtomicU64::new(0),
            state_resets: AtomicU64::new(0),
        }
    }

    fn pin_entity(&self, entity: u64) -> bool {
        lock(&self.shards[self.shard_of(entity)]).pin(entity)
    }

    fn evict_entity(&self, entity: u64) -> bool {
        lock(&self.shards[self.shard_of(entity)]).evict(entity)
    }

    #[inline]
    fn shard_of(&self, key: u64) -> usize {
        if self.dedicated_global && key == u64::from(GLOBAL_ENTITY_ID) {
            SHARDS
        } else {
            ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize) % SHARDS
        }
    }

    #[inline]
    fn is_target_kind(&self, kind: u16) -> bool {
        self.target_kinds
            .get(usize::from(kind))
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    fn current(&self) -> Option<Arc<Champion>> {
        rlock(&self.champion).clone()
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
            let rsh = lock(&self.shards[self.shard_of(ref_ent)]);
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

    fn step_state_with<E: Event, R: MatvecRunner>(
        ch: &Champion,
        io: StepIo<'_>,
        state: &mut RuntimeState,
        cache: &mut [f32],
        e: &E,
        adaptive: Option<AdaptiveLoops>,
        runner: &R,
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
        let ran = ch.policy.step_event_adaptive_with(
            io.obs,
            &ev,
            state,
            io.scratch,
            adaptive,
            ch.quant.as_ref(),
            runner,
            |h, out| {
                if let Some(p) = ch.plans.get(h) {
                    p.write(out, cache);
                }
            },
        )?;
        if ch.qv {
            if let Some(x) = ch.policy.features(state) {
                for p in &ch.plans {
                    p.write_qv(x, cache);
                }
            }
        }
        Ok(ran)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_slot_with<E: Event, R: MatvecRunner>(
        ch: &Champion,
        io: StepIo<'_>,
        states: &mut ShardStates,
        step_scratch: &mut StepScratch,
        cand: &mut [RuntimeState],
        s: usize,
        cache: &mut [f32],
        e: &E,
        adaptive: Option<AdaptiveLoops>,
        runner: &R,
    ) -> Result<u8, PolicyError> {
        match states {
            ShardStates::MinGru { .. } => {
                let work = &mut cand[0];
                states.copy_into(s, work);
                let r = Self::step_state_with(ch, io, work, cache, e, adaptive, runner)?;
                states.store_mingru(s, work);
                Ok(r)
            }
            ShardStates::DeltaNet(v) => {
                let mut attached = step_scratch.attach_deltanet(&mut v[s]);
                let ev = Self::encode_ev(
                    ch,
                    io.tape,
                    io.obs,
                    io.emb,
                    io.ref_ctx,
                    (io.tenant, io.dt_s),
                    e,
                )?;
                let st = attached.state_mut();
                let mut ran = 1u8;
                if let RuntimePolicy::DeltaNet(p) = &ch.policy {
                    ran = p.step_event_adaptive_with(
                        io.obs,
                        &ev,
                        st,
                        adaptive,
                        ch.quant.as_ref().and_then(BulkQuant::as_deltanet),
                        runner,
                    );
                    for (h_idx, plan) in ch.plans.iter().enumerate() {
                        if let Some(dim) = p.heads.get(h_idx).map(|h| h.num_actions) {
                            if p.head_logits(h_idx, st, &mut io.scratch[..dim]) {
                                plan.write(&io.scratch[..dim], cache);
                            }
                        }
                    }
                    if ch.qv {
                        let x = &st.x[..p.hidden];
                        for plan in &ch.plans {
                            plan.write_qv(x, cache);
                        }
                    }
                }
                Ok(ran)
            }
            ShardStates::Titans(v) => {
                let ev = Self::encode_ev(
                    ch,
                    io.tape,
                    io.obs,
                    io.emb,
                    io.ref_ctx,
                    (io.tenant, io.dt_s),
                    e,
                )?;
                let st = &mut v[s];
                let mut ran = 1u8;
                if let RuntimePolicy::Titans(p) = &ch.policy {
                    ran = p.step_event_adaptive_with(io.obs, &ev, adaptive, st);
                    for (h_idx, plan) in ch.plans.iter().enumerate() {
                        if let Some(dim) = p.heads.get(h_idx).map(|h| h.num_actions) {
                            p.read_head_logits(h_idx, st, &mut io.scratch[..dim]);
                            plan.write(&io.scratch[..dim], cache);
                        }
                    }
                    if ch.qv {
                        let x = &st.x[..p.hidden];
                        for plan in &ch.plans {
                            plan.write_qv(x, cache);
                        }
                    }
                }
                Ok(ran)
            }
            ShardStates::Empty => Ok(0),
        }
    }

    #[inline]
    fn step_shard<E: Event>(
        sh: &mut Shard,
        entity: u64,
        e: &E,
        ref_ctx: Option<&[f32]>,
        adaptive: Option<AdaptiveLoops>,
    ) -> Result<(u8, bool), PolicyError> {
        Self::step_shard_with(sh, entity, e, ref_ctx, adaptive, &SerialMatvec)
    }

    #[inline]
    fn step_shard_with<E: Event, R: MatvecRunner>(
        sh: &mut Shard,
        entity: u64,
        e: &E,
        ref_ctx: Option<&[f32]>,
        adaptive: Option<AdaptiveLoops>,
        runner: &R,
    ) -> Result<(u8, bool), PolicyError> {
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
            step_scratch,
            cand,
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
        let ran = Self::step_slot_with(
            ch,
            io,
            states,
            step_scratch,
            cand,
            s,
            &mut cache[s * cw..(s + 1) * cw],
            e,
            adaptive,
            runner,
        )?;
        let state_ok = states.is_finite_fast(s);
        let cache_ok =
            ch.plans.is_empty() || cache[s * cw..(s + 1) * cw].iter().all(|v| v.is_finite());
        if !(state_ok && cache_ok) {
            sh.heal_slot(s);
            return Ok((ran, true));
        }
        if ch.model_ref_slots > 0 {
            let mut z = [0.0f32; REF_CTX_DIM];
            if let Some(x) = states.features(s, ch.policy.hidden()) {
                pool_ref_latent(x, &mut z);
            }
            if !z.iter().all(|v| v.is_finite()) {
                sh.heal_slot(s);
                return Ok((ran, true));
            }
            sh.write_ref_ctx(s, e.ts_ms(), &z);
        }
        Ok((ran, false))
    }

    fn observe_self<E: Event>(&self, e: &E) -> Result<(), PolicyError> {
        self.observe_self_with(e, &SerialMatvec)
    }

    fn observe_self_with<E: Event, R: MatvecRunner>(
        &self,
        e: &E,
        runner: &R,
    ) -> Result<(), PolicyError> {
        let gen = self.generation.load(Ordering::Acquire);
        if gen == 0 || self.is_target_kind(e.kind()) {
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
        let (ran, healed) = {
            let mut guard = lock(&self.shards[self.shard_of(entity)]);
            let sh = &mut *guard;
            if sh.generation != gen {
                let Some(ch) = self.current() else {
                    return Ok(());
                };
                sh.ensure(&ch, self.emb_dim);
            }
            Self::step_shard_with(sh, entity, e, ref_ctx, adaptive, runner)?
        };
        if healed {
            self.state_resets.fetch_add(1, Ordering::Relaxed);
        }
        self.last_loops.store(ran, Ordering::Relaxed);
        self.events_observed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Acquire the lowest free `WaveScratch` slot so active scratch buffers stay L1/L2 hot
    /// and never drift across unused slots when entity IDs change between waves.
    fn acquire_wave_scratch(&self) -> MutexGuard<'_, WaveScratch> {
        for slot in &self.wave_pool {
            if let Ok(g) = slot.try_lock() {
                return g;
            }
        }
        lock(&self.wave_pool[0])
    }

    fn observe_staged_subwave(
        &self,
        stage: &StagedWave,
        start: usize,
        len: usize,
    ) -> Result<(), PolicyError> {
        debug_assert!(len <= WAVE_BATCH);
        if self.generation.load(Ordering::Acquire) == 0 {
            return Ok(());
        }
        let ref_k = self.ref_slots_active.load(Ordering::Acquire);
        let mut refs = [StagedRef {
            wave: stage,
            idx: 0,
        }; WAVE_BATCH];
        let mut idxs = [0usize; WAVE_BATCH];
        let mut ents = [0u64; WAVE_BATCH];
        let mut kept = 0usize;
        for i in start..start + len {
            let item = &stage.items[i];
            if item.global && ref_k == 0 {
                continue;
            }
            refs[kept].idx = i;
            idxs[kept] = kept;
            ents[kept] = if item.global {
                u64::from(GLOBAL_ENTITY_ID)
            } else {
                item.entity
            };
            kept += 1;
        }
        if kept == 0 {
            return Ok(());
        }
        // Always execute via `observe_wave_chunk` (even when `kept == 1` from a `min_chunk = 1`
        // sub-split of a `w_len >= 2` wave) so `N = 1` stays 0-ULP bit-identical with `N = 2..16`!
        self.observe_wave_chunk(&refs[..kept], &idxs[..kept], &ents[..kept])
    }

    fn observe_wave_self<E: Event>(&self, events: &[E]) -> Result<(), PolicyError> {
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
        let mut refs_seen = [0u64; WAVE_BATCH * MAX_REF_SLOTS];
        while pos < events.len() {
            let mut len = 0usize;
            let mut n_refs = 0usize;
            while pos < events.len() && len < WAVE_BATCH {
                let e = &events[pos];
                if self.is_target_kind(e.kind()) || (e.global() && ref_k == 0) {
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
                if ref_k > 0 {
                    let raw = e
                        .refs()
                        .iter()
                        .take(MAX_REF_SLOTS)
                        .flatten()
                        .any(|r| ents[..len].contains(r));
                    let war = refs_seen[..n_refs].contains(&ent);
                    if raw || war {
                        break;
                    }
                    for &r in e.refs().iter().take(MAX_REF_SLOTS).flatten() {
                        if !refs_seen[..n_refs].contains(&r) {
                            refs_seen[n_refs] = r;
                            n_refs += 1;
                        }
                    }
                }
                idxs[len] = pos;
                ents[len] = ent;
                len += 1;
                pos += 1;
            }
            if len == 0 {
                continue;
            }
            if len < 4 {
                for &idx in &idxs[..len] {
                    self.observe_self(&events[idx])?;
                }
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
        let mut ws_guard = self.acquire_wave_scratch();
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
                let mut sh = lock(&self.shards[self.shard_of(ents[i])]);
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
                ref_ctx: (ref_k > 0).then(|| &ws.ref_buf[i][..ref_k * REF_CTX_DIM]),
            };
        }

        // 3. Batched trunk forward pass (zero shard locks during GEMMs; brief per-entity locks
        //    only for state recurrence so concurrent threads scale across all CPU cores).
        let mut access = MindShardAccess {
            core: self,
            gen,
            ents: ents_arr,
            slots,
        };
        let ran = match &ch.policy {
            RuntimePolicy::DeltaNet(p) => p.step_events_batch_with(
                batch,
                &ws.obs[..batch * obs_dim],
                &ev_inputs[..batch],
                adaptive,
                ch.quant.as_ref().and_then(BulkQuant::as_deltanet),
                &mut ws.bufs,
                &mut access,
            ),
            RuntimePolicy::MultiHead(p) => p.step_events_batch_with(
                batch,
                &ws.obs[..batch * obs_dim],
                &ev_inputs[..batch],
                adaptive,
                ch.quant.as_ref().and_then(BulkQuant::as_mingru),
                &mut ws.bufs,
                &mut access,
            ),
            RuntimePolicy::Titans(p) => p.step_events_batch_with(
                batch,
                &ws.obs[..batch * obs_dim],
                &ev_inputs[..batch],
                adaptive,
                &mut ws.bufs,
                &mut access,
            ),
        };

        // 3b. Optional zero-alloc Cross-Entity / Slate Attention across simultaneous same-group
        //     wave items (`group == Some(g)` with `m >= 2`) before projecting decision heads.
        let h_dim = ch.policy.hidden();
        if let Some(ce) = &ch.cross_entity {
            let mut visited = [false; WAVE_BATCH];
            let mut grp_pos = [0usize; WAVE_BATCH];
            for i in 0..batch {
                if visited[i] {
                    continue;
                }
                let Some(gid) = events[idxs[i]].group() else {
                    continue;
                };
                let mut m = 0usize;
                for j in i..batch {
                    if !visited[j] && events[idxs[j]].group() == Some(gid) {
                        visited[j] = true;
                        grp_pos[m] = j;
                        m += 1;
                    }
                }
                if m >= 2 {
                    for (slot, &pos) in grp_pos[..m].iter().enumerate() {
                        ws.ce_h[slot * h_dim..(slot + 1) * h_dim]
                            .copy_from_slice(&ws.bufs.x_batch[pos * h_dim..(pos + 1) * h_dim]);
                    }
                    if ce
                        .forward_slate_inplace(
                            &mut ws.ce_h[..m * h_dim],
                            m,
                            None,
                            &mut ws.ce_scratch,
                        )
                        .is_ok()
                    {
                        for (slot, &pos) in grp_pos[..m].iter().enumerate() {
                            ws.bufs.x_batch[pos * h_dim..(pos + 1) * h_dim]
                                .copy_from_slice(&ws.ce_h[slot * h_dim..(slot + 1) * h_dim]);
                        }
                    }
                }
            }
        }

        // 4. Project decision heads, optional Q/V critics, and write post-step `ref_ctx`.
        let heads = ch.policy.heads();
        let cw = ch.cache_width;
        for i in 0..batch {
            let x = &ws.bufs.x_batch[i * h_dim..(i + 1) * h_dim];
            let ent = ents_arr[i];
            let mut sh = lock(&self.shards[self.shard_of(ent)]);
            if sh.generation != gen {
                continue;
            }
            let Some(slot) = sh.clock.get(ent) else {
                continue;
            };
            if !(x.iter().all(|v| v.is_finite()) && sh.states.is_finite_fast(slot)) {
                sh.heal_slot(slot);
                self.state_resets.fetch_add(1, Ordering::Relaxed);
                continue;
            }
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
            if !ch.plans.is_empty() && !cache.iter().all(|v| v.is_finite()) {
                sh.heal_slot(slot);
                self.state_resets.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if ch.model_ref_slots > 0 {
                let mut z = [0.0f32; REF_CTX_DIM];
                pool_ref_latent(x, &mut z);
                if !z.iter().all(|v| v.is_finite()) {
                    sh.heal_slot(slot);
                    self.state_resets.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                sh.write_ref_ctx(slot, events[idxs[i]].ts_ms(), &z);
            }
        }

        self.last_loops.store(ran, Ordering::Relaxed);
        self.events_observed
            .fetch_add(batch as u64, Ordering::Relaxed);
        Ok(())
    }
}

/// Zero-allocation serving runtime over 16 entity shards and `1..=MAX_ENSEMBLE` champions.
///
/// A single `Mind` seamlessly covers both single-champion serving (`K = 1`, zero extra overhead)
/// and multi-champion ensembles (`K = 2..=8`), with composable runtime options for adaptive-depth
/// halting, uncertainty-weighted LCB/UCB scoring, bootstrapped Thompson sampling (with exact
/// analytical SNDR propensities), latent world-model rollout planning (`jepa.dyn.*`), and
/// persistent zero-alloc parallel work-stealing execution ([`Self::with_member_threads`]).
pub struct Mind {
    core: Arc<MemberCore>,
    tape: EventSchema,
    max_entities: usize,
    shard_cap: usize,
    registry: Arc<RwLock<Vec<String>>>,
    peers: PeerSlots,
    active_peers: AtomicUsize,
    member_threads: AtomicUsize,
    pool: Mutex<Option<MemberPool>>,
    install_lock: Mutex<()>,
    pinned_entities: RwLock<Vec<u64>>,
    bf16_weights: AtomicBool,
    spec_beta_bits: AtomicU32,
    uncertainty_beta_bits: AtomicU32,
    act_spec_betas: RwLock<Vec<(String, f32)>>,
    handle_beta_bits: [AtomicU32; MAX_ACT_HANDLES],
    thompson: AtomicBool,
    plan_depth: AtomicU8,
    plan_width: AtomicU8,
    install_ok: AtomicU64,
    install_err: AtomicU64,
    last_install_ms: AtomicU64,
}

impl Mind {
    /// Cold-start runtime with no champion loaded yet (`generation == 0`): `observe` is a
    /// zero-alloc no-op, `p`/`score`/`decide`/`rank`/`head`/`act` return `None`, and
    /// [`Self::install`] / `ChampionWatcher::attach` hot-swaps in Gen 1 (or a `WTENS01`
    /// multi-member ensemble bundle) seamlessly with zero downtime.
    #[must_use]
    pub fn empty(serving: &EventSchema, max_entities: usize) -> Self {
        Self::empty_with_registry(serving, max_entities, Arc::new(RwLock::new(Vec::new())))
    }

    fn empty_with_registry(
        serving: &EventSchema,
        max_entities: usize,
        registry: Arc<RwLock<Vec<String>>>,
    ) -> Self {
        let tape = serving.clone();
        let target_kinds = tape.kinds.iter().map(|k| tape.is_target_kind(k)).collect();
        let emb_dim = tape.emb_dim as usize;
        let has_ref_slots = !tape.ref_slots.is_empty();
        let cap = max_entities.div_ceil(SHARDS).max(1);
        Self {
            core: Arc::new(MemberCore::new(target_kinds, emb_dim, cap, has_ref_slots)),
            tape,
            max_entities,
            shard_cap: cap,
            registry,
            peers: Arc::new(std::array::from_fn(|_| OnceLock::new())),
            active_peers: AtomicUsize::new(0),
            member_threads: AtomicUsize::new(1),
            pool: Mutex::new(None),
            install_lock: Mutex::new(()),
            pinned_entities: RwLock::new(Vec::new()),
            bf16_weights: AtomicBool::new(false),
            spec_beta_bits: AtomicU32::new(f32::NAN.to_bits()),
            uncertainty_beta_bits: AtomicU32::new(f32::NAN.to_bits()),
            act_spec_betas: RwLock::new(Vec::new()),
            handle_beta_bits: std::array::from_fn(|_| AtomicU32::new(f32::NAN.to_bits())),
            thompson: AtomicBool::new(false),
            plan_depth: AtomicU8::new(0),
            plan_width: AtomicU8::new(0),
            install_ok: AtomicU64::new(0),
            install_err: AtomicU64::new(0),
            last_install_ms: AtomicU64::new(0),
        }
    }

    /// Pin `entity` in its shard across all ensemble members so CLOCK eviction skips it during
    /// high-cardinality bursts (e.g. long-lived `ref_slots` entities such as hashed global or
    /// geo-zone state). Up to `shard_cap - 1` entities may be pinned per shard so at least one
    /// slot remains evictable; returns `false` if the shard is already at its pin limit (including
    /// `shard_cap == 1`). `GLOBAL_ENTITY_ID` (`0`) is pinned automatically when `ref_slots` is
    /// non-empty and `shard_cap > 1`. Pins survive [`Self::reset_all`] and hot-reloads.
    pub fn pin_entity(&self, entity: u64) -> bool {
        if !self.core.pin_entity(entity) {
            return false;
        }
        {
            let mut pins = wlock(&self.pinned_entities);
            if !pins.contains(&entity) {
                pins.push(entity);
            }
        }
        for p in self.active_peers() {
            p.pin_entity(entity);
        }
        true
    }

    /// Explicitly evict `entity` across all ensemble members and immediately reclaim its
    /// recurrent (`DeltaNet S`) and SWA KV-cache memory back to the OS allocator.
    ///
    /// Intended for long-running live traders to drop idle `ref_slots` entities (e.g. one-off
    /// wallet addresses) without restarting or disturbing active entities. Returns `true` if
    /// `entity` was present in at least one member.
    pub fn evict(&self, entity: u64) -> bool {
        let mut evicted = self.core.evict_entity(entity);
        {
            let mut pins = wlock(&self.pinned_entities);
            pins.retain(|&k| k != entity);
        }
        for p in self.active_peers() {
            evicted |= p.evict(entity);
        }
        evicted
    }

    /// Cold-start runtime constructed from a [`ProjectSpec`] (`generation == 0`), automatically
    /// applying `serving.ensemble_beta` and per-act `ActDef.ensemble_beta` overrides so
    /// `ChampionWatcher::attach` picks up calibrated LCB immediately when a `WTENS01` champion
    /// hot-reloads.
    #[must_use]
    pub fn from_spec(serving: &ProjectSpec, max_entities: usize) -> Self {
        let mind = Self::empty(&serving.events, max_entities);
        mind.apply_spec_betas(serving);
        mind
    }

    fn apply_spec_betas(&self, serving: &ProjectSpec) {
        if let Some(beta) = serving.ensemble_beta.filter(|b| b.is_finite()) {
            self.spec_beta_bits.store(beta.to_bits(), Ordering::Release);
        }
        let act_betas: Vec<(String, f32)> = serving
            .acts
            .iter()
            .filter_map(|a| {
                a.ensemble_beta
                    .filter(|b| b.is_finite())
                    .map(|b| (a.name.clone(), b))
            })
            .collect();
        if !act_betas.is_empty() {
            *wlock(&self.act_spec_betas) = act_betas;
            let reg = rlock(&self.registry);
            self.sync_handle_betas(&reg);
        }
    }

    fn sync_handle_betas(&self, reg: &[String]) {
        let betas = rlock(&self.act_spec_betas);
        if betas.is_empty() {
            return;
        }
        for (idx, name) in reg.iter().enumerate().take(MAX_ACT_HANDLES) {
            if let Some(&(_, b)) = betas.iter().find(|(n, _)| n == name) {
                let slot = &self.handle_beta_bits[idx];
                // Preserve any explicit runtime override; populate unset handle slots from spec.
                let _ = slot.compare_exchange(
                    f32::NAN.to_bits(),
                    b.to_bits(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
            }
        }
    }

    #[inline]
    pub(crate) fn is_target_kind(&self, kind: u16) -> bool {
        self.core.is_target_kind(kind)
    }

    #[inline]
    fn active_peer_count(&self) -> usize {
        self.active_peers.load(Ordering::Acquire)
    }

    #[inline]
    fn active_peers(&self) -> impl Iterator<Item = &Mind> {
        let n = self.active_peer_count();
        self.peers[..n].iter().filter_map(|p| p.get().map(|b| &**b))
    }

    /// Configure persistent zero-alloc parallel work-stealing execution across ensemble members
    /// and conflict-free sub-waves (`1..=MAX_MEMBER_THREADS`; default `1` spawns zero threads and
    /// adds zero overhead).
    ///
    /// When `threads > 1`, spawns `threads - 1` persistent worker threads once (joined cleanly on
    /// `Drop`) while the calling thread participates as worker `0`, parallelizing [`Self::observe`],
    /// [`Self::observe_wave`] (including intra-member sub-wave stealing on heavy heterogeneous
    /// anchors or single-model `K = 1` waves), and [`Self::install_with_warmup`] with 0-ULP
    /// bit-exact parity and 0 hot-path heap allocations.
    #[must_use]
    pub fn with_member_threads(self, threads: usize) -> Self {
        self.set_member_threads(threads);
        self
    }

    /// Update the persistent worker thread count at runtime (`1..=MAX_MEMBER_THREADS`).
    /// Setting `1` stops and joins any background workers.
    pub fn set_member_threads(&self, threads: usize) {
        let clamped = threads.clamp(1, MAX_MEMBER_THREADS);
        let want_workers = clamped - 1;
        let mut g = lock(&self.pool);
        let cur_workers = g.as_ref().map_or(0, |p| p.shared.n_workers);
        if cur_workers != want_workers {
            *g = (want_workers > 0).then(|| {
                MemberPool::new(
                    want_workers,
                    Arc::clone(&self.core),
                    Arc::clone(&self.peers),
                    self.tape.obs_dim as usize,
                    self.core.emb_dim,
                )
            });
        }
        self.member_threads.store(clamped, Ordering::Release);
    }

    /// Configured persistent worker thread count (`1..=MAX_MEMBER_THREADS`, default `1`).
    #[inline]
    #[must_use]
    pub fn member_threads(&self) -> usize {
        self.member_threads.load(Ordering::Acquire)
    }

    /// Enable or disable opt-in compressed storage for bulk trunk/MoE weight matrices (default
    /// `false`: exact `f32` weights).
    ///
    /// Wide trunk/MoE projections (`in >= 256 && out >= 256`) on both `DeltaNet+MoE` and `MinGRU`
    /// are quantized at load time to per-row symmetric 16-row panel-packed `i8` (`~1.008 B/weight`,
    /// 4× smaller than `f32` / 2× smaller than `bf16`), while narrower bulk projections use
    /// 16-row panel-packed `bf16` (`2 B/weight`). Precision-critical encoder, router, heads
    /// (`actor.*`, `q.*`, `q_std.*`, `v.*`, outcomes), critic, event embeddings, biases, norms,
    /// and DeltaNet recurrent state `S_t` always remain in `f32`. Any `parity_probe` in
    /// safetensors metadata is validated in `f32` before quantization. When enabled on an
    /// already-loaded [`Mind`], quantizes all active members in-place and frees bulk `f32` buffers.
    #[must_use]
    pub fn with_bf16_weights(self, enable: bool) -> Self {
        self.set_bf16_weights(enable);
        self
    }

    /// Update opt-in compressed bulk weight storage at runtime (`false` by default).
    pub fn set_bf16_weights(&self, enable: bool) {
        self.bf16_weights.store(enable, Ordering::Release);
        if enable {
            self.quantize_loaded_bf16();
        }
        for p in self.active_peers() {
            p.set_bf16_weights(enable);
        }
    }

    /// Whether opt-in compressed bulk weight storage is enabled (`false` by default).
    #[inline]
    #[must_use]
    pub fn bf16_weights(&self) -> bool {
        self.bf16_weights.load(Ordering::Acquire)
    }

    fn quantize_loaded_bf16(&self) {
        let _guard = lock(&self.install_lock);
        let mut w = wlock(&self.core.champion);
        let Some(cur) = w.take() else {
            return;
        };
        if cur.quant.is_some() {
            *w = Some(cur);
            return;
        }
        let mut touched = [false; SHARDS + 1];
        for (i, sh_m) in self.core.shards.iter().enumerate() {
            let mut sh = lock(sh_m);
            if sh.ch.is_some() {
                sh.ch = None;
                touched[i] = true;
            }
        }
        let next = match Arc::try_unwrap(cur) {
            Ok(mut ch) => {
                ch.quant = Some(match &mut ch.policy {
                    RuntimePolicy::DeltaNet(dn) => BulkQuant::DeltaNet(dn.quantize_bulk_bf16()),
                    RuntimePolicy::MultiHead(mh) => BulkQuant::MinGru(mh.quantize_bulk()),
                    RuntimePolicy::Titans(_) => BulkQuant::None,
                });
                Arc::new(ch)
            }
            Err(shared) => shared,
        };
        for (i, sh_m) in self.core.shards.iter().enumerate() {
            if touched[i] {
                lock(sh_m).ch = Some(Arc::clone(&next));
            }
        }
        *w = Some(next);
    }

    /// Clear all per-entity recurrent states, cached predictions, and `ref_slots` latents across
    /// every shard and active ensemble member (`0` heap allocs).
    pub fn reset_all(&self) {
        for sh in &self.core.shards {
            lock(sh).reset_all();
        }
        for p in self.active_peers() {
            p.reset_all();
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
        self.core.adaptive_min.store(min_loops, Ordering::Relaxed);
        self.core
            .adaptive_eps_bits
            .store(eps.to_bits(), Ordering::Relaxed);
        self.core.adaptive_max.store(max_loops, Ordering::Release);
        for p in self.active_peers() {
            p.set_adaptive_loops(min_loops, max_loops, delta_eps);
        }
    }

    /// Set the uncertainty weight `beta` applied across ensemble members for action selection
    /// (`mean - beta * std`, `0` allocs): `beta > 0.0` = conservative LCB, `beta < 0.0` =
    /// optimistic UCB, `0.0` = mean. Does NOT affect outcome/forecast heads ([`Self::p`]).
    #[must_use]
    pub fn with_uncertainty_beta(self, beta: f32) -> Self {
        self.set_uncertainty_beta(beta);
        self
    }

    /// Update the runtime uncertainty weight `beta` override atomically (`0` locks, `0` allocs).
    /// Takes precedence over `ProjectSpec.ensemble_beta`, while per-act `ActDef.ensemble_beta`
    /// (or [`Self::set_act_ensemble_beta`]) takes precedence over this default.
    pub fn set_uncertainty_beta(&self, beta: f32) {
        let b = if beta.is_finite() { beta } else { 0.0 };
        self.uncertainty_beta_bits
            .store(b.to_bits(), Ordering::Release);
    }

    /// Builder alias for [`Self::with_uncertainty_beta`].
    #[must_use]
    pub fn with_ensemble_beta(self, beta: f32) -> Self {
        self.with_uncertainty_beta(beta)
    }

    /// Runtime alias for [`Self::set_uncertainty_beta`].
    pub fn set_ensemble_beta(&self, beta: f32) {
        self.set_uncertainty_beta(beta);
    }

    /// Set or clear a per-act LCB/UCB uncertainty weight atomically at runtime (`0` locks, `0` allocs).
    pub fn set_act_ensemble_beta(&self, act: Act, beta: Option<f32>) {
        if let Some(slot) = self.handle_beta_bits.get(usize::from(act.0)) {
            let bits = beta
                .filter(|b| b.is_finite())
                .map_or(f32::NAN.to_bits(), f32::to_bits);
            slot.store(bits, Ordering::Release);
        }
    }

    /// Effective LCB/UCB uncertainty weight `beta` for action head `act` (`0` locks, `0` allocs):
    /// `act.ensemble_beta.or(runtime_override).or(spec.ensemble_beta).unwrap_or(0.0)`.
    #[inline]
    #[must_use]
    pub fn act_ensemble_beta(&self, act: Act) -> f32 {
        if let Some(slot) = self.handle_beta_bits.get(usize::from(act.0)) {
            let b = f32::from_bits(slot.load(Ordering::Acquire));
            if b.is_finite() {
                return b;
            }
        }
        self.uncertainty_beta()
    }

    /// Current default LCB/UCB uncertainty weight `beta` (`0` locks, `0` allocs):
    /// `runtime_override.or(spec.ensemble_beta).unwrap_or(0.0)`.
    #[inline]
    #[must_use]
    pub fn ensemble_beta(&self) -> f32 {
        self.uncertainty_beta()
    }

    #[inline]
    fn uncertainty_beta(&self) -> f32 {
        let ov = f32::from_bits(self.uncertainty_beta_bits.load(Ordering::Acquire));
        if ov.is_finite() {
            return ov;
        }
        let sp = f32::from_bits(self.spec_beta_bits.load(Ordering::Acquire));
        if sp.is_finite() {
            return sp;
        }
        0.0
    }

    /// Enable bootstrapped Thompson sampling in [`Self::decide`] when `members() >= 2` (`0` allocs):
    /// draws member `m ~ Uniform(0..K)` and logs exact analytical SNDR propensity
    /// `P(a) = (1 - eps) * (#{m : argmax_m == a} / K) + eps / N`.
    #[must_use]
    pub fn with_thompson(self, enabled: bool) -> Self {
        self.set_thompson(enabled);
        self
    }

    /// Toggle bootstrapped Thompson sampling atomically at runtime (`0` locks, `0` allocs).
    pub fn set_thompson(&self, enabled: bool) {
        self.thompson.store(enabled, Ordering::Release);
    }

    /// Enable multi-step latent world-model rollout planning (`jepa.dyn.*`, `0` allocs) inside
    /// [`Self::choose`] and [`Self::decide`]. Passing `depth <= 1` disables rollout planning;
    /// models without `jepa.dyn.*` fall back transparently to standard 1-step scoring.
    #[must_use]
    pub fn with_planning(self, depth: u8, width: u8) -> Self {
        self.set_planning(depth, width);
        self
    }

    /// Update rollout planning depth and beam width atomically at runtime (`0` locks, `0` allocs).
    pub fn set_planning(&self, depth: u8, width: u8) {
        self.plan_width.store(width, Ordering::Relaxed);
        self.plan_depth.store(depth, Ordering::Release);
    }

    #[inline]
    fn planning_cfg(&self) -> Option<(usize, usize)> {
        let d = self.plan_depth.load(Ordering::Acquire);
        (d >= 2).then(|| {
            let w = self.plan_width.load(Ordering::Relaxed).max(1);
            (usize::from(d), usize::from(w))
        })
    }

    #[inline]
    fn adaptive_cfg(&self) -> Option<AdaptiveLoops> {
        self.core.adaptive_cfg()
    }

    /// Number of depth loops executed by the most recent [`Self::observe`] call.
    #[inline]
    #[must_use]
    pub fn last_loops(&self) -> u8 {
        self.core.last_loops.load(Ordering::Relaxed)
    }

    /// Number of champion members backing this [`Mind`] (`1..=MAX_ENSEMBLE`).
    #[inline]
    #[must_use]
    pub fn members(&self) -> usize {
        1 + self.active_peer_count()
    }

    /// Borrow member `idx` (`0` = primary, `1..members()` = ensemble peers).
    #[inline]
    #[must_use]
    pub fn member(&self, idx: usize) -> Option<&Mind> {
        if idx == 0 {
            Some(self)
        } else if idx <= self.active_peer_count() {
            self.peers.get(idx - 1)?.get().map(|b| &**b)
        } else {
            None
        }
    }

    fn publish_ref_meta(&self, ch: &Champion) {
        for (i, slot) in self.core.ref_slot_map.iter().enumerate() {
            let mapped = ch.map.ref_slot(i as u8).unwrap_or(u8::MAX);
            slot.store(mapped, Ordering::Relaxed);
        }
        self.core
            .ref_slots_active
            .store(ch.model_ref_slots, Ordering::Release);
    }

    fn open_single(
        serving: &EventSchema,
        champion: &[u8],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        Self::open_single_with_registry(
            serving,
            champion,
            max_entities,
            Arc::new(RwLock::new(Vec::new())),
        )
    }

    fn open_single_with_registry(
        serving: &EventSchema,
        champion: &[u8],
        max_entities: usize,
        registry: Arc<RwLock<Vec<String>>>,
    ) -> Result<Self, PolicyError> {
        let mind = Self::empty_with_registry(serving, max_entities, registry);
        let mut first = Self::build(&mind.tape, champion, false)?;
        {
            let mut reg = wlock(&mind.registry);
            register_heads(&mut reg, first.policy.heads());
            first.handle_map = build_handle_map(&reg, first.policy.heads());
        }
        first.generation = 1;
        let cost = first.compute_cost;
        mind.publish_ref_meta(&first);
        *wlock(&mind.core.champion) = Some(Arc::new(first));
        mind.core.compute_cost.store(cost, Ordering::Relaxed);
        mind.core.generation.store(1, Ordering::Release);
        Ok(mind)
    }

    fn rebuild_champion_handles(&self) {
        let _guard = lock(&self.install_lock);
        let mut w = wlock(&self.core.champion);
        let Some(cur) = w.take() else {
            return;
        };
        let mut touched = [false; SHARDS + 1];
        for (i, sh_m) in self.core.shards.iter().enumerate() {
            let mut sh = lock(sh_m);
            if sh.ch.is_some() {
                sh.ch = None;
                touched[i] = true;
            }
        }
        let next = match Arc::try_unwrap(cur) {
            Ok(mut ch) => {
                {
                    let mut reg = wlock(&self.registry);
                    register_heads(&mut reg, ch.policy.heads());
                    ch.handle_map = build_handle_map(&reg, ch.policy.heads());
                }
                Arc::new(ch)
            }
            Err(shared) => shared,
        };
        for (i, sh_m) in self.core.shards.iter().enumerate() {
            if touched[i] {
                lock(sh_m).ch = Some(Arc::clone(&next));
            }
        }
        *w = Some(next);
    }

    /// Open a runtime for serving `EventSchema` and either a single self-describing safetensors
    /// `champion` or a `WTENS01` multi-member ensemble bundle.
    ///
    /// # Errors
    /// A bad or non-self-describing checkpoint, or a malformed `WTENS01` bundle.
    pub fn open(
        serving: &EventSchema,
        champion: &[u8],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        let parts = unpack_ensemble(champion)?;
        if parts.len() == 1 {
            return Self::open_single(serving, parts[0], max_entities);
        }
        Self::open_members(serving, &parts, max_entities)
    }

    /// Convenience wrapper over [`Self::open`] taking a [`ProjectSpec`]. Automatically wires
    /// `serving.ensemble_beta` and per-act `ActDef.ensemble_beta` overrides.
    ///
    /// # Errors
    /// See [`Self::open`].
    pub fn new(
        serving: &ProjectSpec,
        champion: &[u8],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        let mind = Self::open(&serving.events, champion, max_entities)?;
        mind.apply_spec_betas(serving);
        Ok(mind)
    }

    /// Open ONE unified [`Mind`] backed by `1..=MAX_ENSEMBLE` self-describing safetensors champions.
    ///
    /// # Errors
    /// Empty or oversized slice (`0` or `> MAX_ENSEMBLE`), or any invalid champion checkpoint.
    pub fn open_members(
        serving: &EventSchema,
        champions: &[&[u8]],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        if champions.is_empty() || champions.len() > MAX_ENSEMBLE {
            return Err(PolicyError::InvalidShape(format!(
                "Mind expects 1..={MAX_ENSEMBLE} champions, got {}",
                champions.len()
            )));
        }
        let root = Self::open_single(serving, champions[0], max_entities)?;
        for (i, bytes) in champions[1..].iter().enumerate() {
            let peer = Self::open_single_with_registry(
                serving,
                bytes,
                max_entities,
                Arc::clone(&root.registry),
            )?;
            let _ = root.peers[i].set(Arc::new(peer));
        }
        root.active_peers
            .store(champions.len() - 1, Ordering::Release);
        Ok(root)
    }

    /// Convenience wrapper over [`Self::open_members`] taking a [`ProjectSpec`]. Automatically
    /// wires `serving.ensemble_beta` and per-act `ActDef.ensemble_beta` overrides.
    ///
    /// # Errors
    /// See [`Self::open_members`].
    pub fn new_members(
        serving: &ProjectSpec,
        champions: &[&[u8]],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        let mind = Self::open_members(&serving.events, champions, max_entities)?;
        mind.apply_spec_betas(serving);
        Ok(mind)
    }

    /// Combine `1..=MAX_ENSEMBLE` pre-constructed [`Mind`] instances into ONE [`Mind`].
    ///
    /// # Errors
    /// Empty or oversized total member count (`0` or `> MAX_ENSEMBLE`).
    pub fn from_members(members: Vec<Mind>) -> Result<Self, PolicyError> {
        let mut iter = members.into_iter();
        let Some(root) = iter.next() else {
            return Err(PolicyError::InvalidShape(format!(
                "Mind expects 1..={MAX_ENSEMBLE} members, got 0"
            )));
        };
        let mut n_peers = root.active_peers.load(Ordering::Acquire);
        for mut m in iter {
            let sub_n = m.active_peers.swap(0, Ordering::AcqRel);
            *lock(&m.pool) = None;
            m.member_threads.store(1, Ordering::Release);
            let sub_peers = Arc::clone(&m.peers);
            let total = 1 + n_peers + 1 + sub_n;
            if total > MAX_ENSEMBLE {
                return Err(PolicyError::InvalidShape(format!(
                    "Mind expects 1..={MAX_ENSEMBLE} members, got {total}"
                )));
            }
            m.registry = Arc::clone(&root.registry);
            m.rebuild_champion_handles();
            let _ = root.peers[n_peers].set(Arc::new(m));
            n_peers += 1;
            for slot in &sub_peers[..sub_n] {
                if let Some(p) = slot.get() {
                    if !Arc::ptr_eq(&p.registry, &root.registry) {
                        let names: Vec<String> = p
                            .current()
                            .map(|ch| ch.policy.heads().iter().map(|h| h.name.clone()).collect())
                            .unwrap_or_default();
                        {
                            let mut rreg = wlock(&root.registry);
                            for name in &names {
                                if !rreg.iter().any(|n| n == name) {
                                    rreg.push(name.clone());
                                }
                            }
                            *wlock(&p.registry) = rreg.clone();
                        }
                        p.rebuild_champion_handles();
                    }
                    let _ = root.peers[n_peers].set(Arc::clone(p));
                    n_peers += 1;
                }
            }
        }
        root.active_peers.store(n_peers, Ordering::Release);
        {
            let reg = rlock(&root.registry);
            root.sync_handle_betas(&reg);
        }
        Ok(root)
    }

    fn build(tape: &EventSchema, bytes: &[u8], bf16: bool) -> Result<Champion, PolicyError> {
        let (parsed, blob) = split_safetensors(bytes).map_err(|_| {
            PolicyError::InvalidShape("unsupported checkpoint format: expected safetensors".into())
        })?;
        let (act_mask, mask) = parse_mask(&parsed)?;
        let (mut policy, input) = RuntimePolicy::from_parsed(&parsed, blob, 0)?;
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
            if (e.q.is_some() || e.q_std.is_some() || e.v.is_some() || e.dyn_model.is_some())
                && !act
            {
                return Err(bad("q/q_std/v/jepa.dyn need an act head"));
            }
            if e.q_std.is_some() && e.q.is_none() {
                return Err(bad("q_std without q"));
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
                    let n = usize::from(n);
                    n + if e.q.is_some() { n + 1 } else { 0 }
                        + if e.q_std.is_some() { n } else { 0 }
                }
            };
            plans.push(Plan {
                out,
                levels,
                off,
                temp: e.temperature,
                quant,
                q: e.q,
                q_std: e.q_std,
                v: e.v,
                dyn_model: e.dyn_model,
            });
            off += width;
        }
        let cross_entity =
            crate::cross_entity::CrossEntityLayer::from_parsed_optional(&parsed, blob)?;
        if let Some(ce) = &cross_entity {
            if ce.d_model != policy.hidden() {
                return Err(PolicyError::InvalidShape(format!(
                    "cross_entity d_model ({}) != policy hidden ({})",
                    ce.d_model,
                    policy.hidden()
                )));
            }
        }
        let periodic_time = crate::periodic_time::PeriodicTimeSpec::from_metadata(&parsed.meta);
        let periodic_time_col = if periodic_time.is_enabled() {
            let pt_dim = periodic_time.dim();
            if pt_dim > policy.input_dim() {
                return Err(PolicyError::InvalidShape(format!(
                    "periodic_time dim ({pt_dim}) > policy input_dim ({})",
                    policy.input_dim()
                )));
            }
            let names = periodic_time.feature_name_strs();
            let named_start = input
                .fields
                .iter()
                .find(|f| f.name == names[0])
                .map(|f| f.col as usize)
                .filter(|&start| {
                    start + pt_dim <= policy.input_dim()
                        && names.iter().enumerate().all(|(idx, &nm)| {
                            input
                                .fields
                                .iter()
                                .any(|f| f.name == nm && f.col as usize == start + idx)
                        })
                });
            named_start.unwrap_or_else(|| policy.input_dim() - pt_dim)
        } else {
            0
        };
        let map = ColumnMap::new(&input, tape);
        let model_ref_slots = map.model_ref_slots();
        let compute_cost = policy_compute_cost(&policy);
        let quant = if bf16 {
            Some(match &mut policy {
                RuntimePolicy::DeltaNet(dn) => BulkQuant::DeltaNet(dn.quantize_bulk_bf16()),
                RuntimePolicy::MultiHead(mh) => BulkQuant::MinGru(mh.quantize_bulk()),
                RuntimePolicy::Titans(_) => BulkQuant::None,
            })
        } else {
            None
        };
        Ok(Champion {
            map,
            mask,
            periodic_time,
            periodic_time_col,
            tape_dim: tape.obs_dim as usize,
            model_ref_slots,
            act_mask,
            qv: plans.iter().any(|p| p.q.is_some()),
            cross_entity,
            quant,
            compute_cost,
            policy,
            generation: 0,
            plans,
            handle_map: Vec::new(),
            cache_width: off.max(1),
        })
    }

    fn current(&self) -> Option<Arc<Champion>> {
        self.core.current()
    }

    fn install_built<E: Event>(&self, mut ch: Champion, recent: Option<&[E]>) -> u64 {
        {
            let mut reg = wlock(&self.registry);
            register_heads(&mut reg, ch.policy.heads());
            ch.handle_map = build_handle_map(&reg, ch.policy.heads());
            self.sync_handle_betas(&reg);
        }
        let generation = self.core.generation.load(Ordering::Relaxed) + 1;
        ch.generation = generation;
        let cost = ch.compute_cost;
        let arc_ch = Arc::new(ch);
        let staged = recent.map(|events| {
            let n_shards = self.core.shards.len();
            let mut shards: Vec<Shard> = (0..n_shards)
                .map(|i| {
                    let sh_cap = if self.core.dedicated_global && i == SHARDS {
                        1
                    } else {
                        self.shard_cap
                    };
                    let mut sh = Shard::empty(sh_cap, i == 0 || i == SHARDS);
                    sh.pinned.clone_from(&lock(&self.core.shards[i]).pinned);
                    sh.ensure(&arc_ch, self.core.emb_dim);
                    sh
                })
                .collect();
            let ref_k = arc_ch.model_ref_slots;
            let mut ref_buf = [0.0f32; MAX_REF_SLOTS * REF_CTX_DIM];
            for e in events {
                if self.is_target_kind(e.kind())
                    || (e.global() && ref_k == 0)
                    || arc_ch.kind(e.kind()).is_err()
                {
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
                            shards[self.core.shard_of(ref_ent)].read_ref_ctx(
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
                if let Ok((_, true)) = MemberCore::step_shard(
                    &mut shards[self.core.shard_of(entity)],
                    entity,
                    e,
                    ref_ctx,
                    self.adaptive_cfg(),
                ) {
                    self.core.state_resets.fetch_add(1, Ordering::Relaxed);
                }
            }
            shards
        });
        {
            let mut w = wlock(&self.core.champion);
            self.publish_ref_meta(&arc_ch);
            *w = Some(arc_ch);
            if let Some(staged) = staged {
                for (dst, src) in self.core.shards.iter().zip(staged) {
                    *lock(dst) = src;
                }
            }
        }
        self.core.compute_cost.store(cost, Ordering::Relaxed);
        self.core.generation.store(generation, Ordering::Release);
        self.install_ok.fetch_add(1, Ordering::Relaxed);
        self.last_install_ms.store(now_ms(), Ordering::Relaxed);
        generation
    }

    fn install_inner<E: Event>(
        &self,
        champion: &[u8],
        recent: Option<&[E]>,
    ) -> Result<u64, PolicyError> {
        let parts = match unpack_ensemble(champion) {
            Ok(p) => p,
            Err(e) => {
                self.install_err.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
        let use_bf16 = self.bf16_weights();
        let mut built = Vec::with_capacity(parts.len());
        for bytes in parts {
            match Self::build(&self.tape, bytes, use_bf16) {
                Ok(c) => built.push(c),
                Err(e) => {
                    self.install_err.fetch_add(1, Ordering::Relaxed);
                    return Err(e);
                }
            }
        }
        let _guard = lock(&self.install_lock);
        let mut iter = built.into_iter();
        let first = iter.next().expect("non-empty");
        let n_peers = iter.len();
        let adaptive = self.adaptive_cfg();
        let pins = rlock(&self.pinned_entities).clone();
        let peer_chs: Vec<(Arc<Mind>, Champion)> = iter
            .enumerate()
            .map(|(i, peer_ch)| {
                let peer = Arc::clone(self.peers[i].get_or_init(|| {
                    Arc::new(Self::empty_with_registry(
                        &self.tape,
                        self.max_entities,
                        Arc::clone(&self.registry),
                    ))
                }));
                peer.bf16_weights.store(use_bf16, Ordering::Release);
                if let Some(a) = adaptive {
                    peer.set_adaptive_loops(a.min_loops, a.max_loops, a.delta_eps);
                }
                for &ent in &pins {
                    peer.pin_entity(ent);
                }
                (peer, peer_ch)
            })
            .collect();
        let generation =
            if let Some(events) = recent.filter(|_| n_peers > 0 && self.member_threads() > 1) {
                let staged = StagedWave::stage_all(
                    self.tape.obs_dim as usize,
                    self.core.emb_dim,
                    events,
                    &self.core.target_kinds,
                );
                let refs: Vec<StagedRef<'_>> = (0..staged.items.len())
                    .map(|idx| StagedRef { wave: &staged, idx })
                    .collect();
                let refs_slice = refs.as_slice();
                thread::scope(|sc| {
                    for (peer, peer_ch) in peer_chs {
                        sc.spawn(move || {
                            let _peer_guard = lock(&peer.install_lock);
                            peer.install_built(peer_ch, Some(refs_slice));
                        });
                    }
                    self.install_built(first, Some(refs_slice))
                })
            } else {
                for (peer, peer_ch) in peer_chs {
                    let _peer_guard = lock(&peer.install_lock);
                    peer.install_built(peer_ch, recent);
                }
                self.install_built(first, recent)
            };
        self.active_peers.store(n_peers, Ordering::Release);
        {
            let reg = rlock(&self.registry);
            self.sync_handle_betas(&reg);
        }
        Ok(generation)
    }

    /// Hot-reload a single safetensors champion or `WTENS01` multi-member ensemble bundle
    /// atomically (entity states restart on next event).
    ///
    /// # Errors
    /// A bad checkpoint or bundle; the currently serving champion(s) stay live.
    pub fn install(&self, champion: &[u8]) -> Result<u64, PolicyError> {
        self.install_inner::<crate::event::DynEvent>(champion, None)
    }

    /// Hot-reload `champion` (single or `WTENS01` bundle) after replaying `recent` off the hot path.
    ///
    /// # Errors
    /// A bad checkpoint or bundle; the currently serving champion(s) stay live.
    pub fn install_with_warmup<E: Event>(
        &self,
        champion: &[u8],
        recent: &[E],
    ) -> Result<u64, PolicyError> {
        self.install_inner(champion, Some(recent))
    }

    /// Hot-reload a single ensemble member `idx` (`0` = primary, `1..members()` = peers).
    ///
    /// # Errors
    /// Invalid member index or bad checkpoint.
    pub fn install_member(&self, idx: usize, champion: &[u8]) -> Result<u64, PolicyError> {
        let Some(m) = self.member(idx) else {
            return Err(PolicyError::InvalidShape(format!(
                "ensemble member {idx} out of range (members={})",
                self.members()
            )));
        };
        let ch = match Self::build(&m.tape, champion, m.bf16_weights()) {
            Ok(c) => c,
            Err(e) => {
                m.install_err.fetch_add(1, Ordering::Relaxed);
                return Err(e);
            }
        };
        let _guard = lock(&m.install_lock);
        Ok(m.install_built::<crate::event::DynEvent>(ch, None))
    }

    #[must_use]
    pub fn generation(&self) -> u64 {
        self.core.generation.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn stats(&self) -> MindStats {
        MindStats {
            generation: self.core.generation.load(Ordering::Relaxed),
            events_observed: self.core.events_observed.load(Ordering::Relaxed),
            install_ok: self.install_ok.load(Ordering::Relaxed),
            install_err: self.install_err.load(Ordering::Relaxed),
            last_install_ms: self.last_install_ms.load(Ordering::Relaxed),
        }
    }

    /// Total number of per-entity non-finite state self-heals across all ensemble members
    /// since this [`Mind`] was created (`0` locks, `0` allocs).
    #[inline]
    #[must_use]
    pub fn state_resets(&self) -> u64 {
        let mut total = self.core.state_resets.load(Ordering::Relaxed);
        for p in self.active_peers() {
            total += p.core.state_resets.load(Ordering::Relaxed);
        }
        total
    }

    fn resolve_kind_match(&self, name: &str, want_act: bool) -> Option<bool> {
        let ch = self.current()?;
        let plan_idx = ch.policy.heads().iter().position(|h| h.name == name)?;
        Some(matches!(ch.plans.get(plan_idx)?.out, Out::Choices(_)) == want_act)
    }

    fn resolve_ensemble(&self, name: &str, want_act: bool) -> Option<u16> {
        let mut any_match = false;
        for m in std::iter::once(self).chain(self.active_peers()) {
            match m.resolve_kind_match(name, want_act) {
                Some(true) => any_match = true,
                Some(false) => return None,
                None => {}
            }
        }
        if !any_match {
            return None;
        }
        u16::try_from(rlock(&self.registry).iter().position(|n| n == name)?).ok()
    }

    #[must_use]
    pub fn head(&self, name: &str) -> Option<Head> {
        self.resolve_ensemble(name, false).map(Head)
    }

    #[must_use]
    pub fn act(&self, name: &str) -> Option<Act> {
        self.resolve_ensemble(name, true).map(Act)
    }

    /// Advance `e.entity()` by one step across all members and cache every head output (`0` allocs once warm).
    ///
    /// # Errors
    /// A policy step failure or an unknown event kind.
    pub fn observe<E: Event>(&self, e: &E) -> Result<(), PolicyError> {
        let n_peers = self.active_peer_count();
        if (n_peers > 0
            || self.core.compute_cost.load(Ordering::Relaxed) >= ASSIST_MIN_FLOPS as u64)
            && self.member_threads.load(Ordering::Acquire) > 1
            && self.core.generation.load(Ordering::Acquire) > 0
            && !self.is_target_kind(e.kind())
        {
            if let Some(pool) = lock(&self.pool).as_ref() {
                return pool.dispatch(self, n_peers, std::slice::from_ref(e));
            }
        }
        self.core.observe_self(e)?;
        for p in self.active_peers() {
            p.core.observe_self(e)?;
        }
        Ok(())
    }

    /// Advance a slice of events in causal waves across all members using register-tiled batched
    /// GEMM (`0` allocs once warm, `#![forbid(unsafe_code)]`, 0 external deps).
    ///
    /// Automatically partitions `events` into conflict-free sub-waves of up to 16 distinct
    /// entities (splitting on duplicate entities or intra-wave `ref_slots` read-after-write /
    /// write-after-read hazards), so the result matches sequential [`Self::observe`] across every
    /// head and `ref_slots` context while streaming trunk weights once per wave (~4–8× higher
    /// throughput on Apple Silicon and Linux x86-64). When [`Self::with_member_threads`] is `> 1`,
    /// work-steals `(member, sub_wave)` tasks in cost-weighted LPT order across all members
    /// (including heavy heterogeneous anchors and single-model `K = 1` waves) with 0-ULP parity.
    ///
    /// # Errors
    /// A policy step failure or an unknown event kind.
    pub fn observe_wave<E: Event>(&self, events: &[E]) -> Result<(), PolicyError> {
        self.observe_wave_masked(events, u64::MAX)
    }

    /// Advance a slice of events in causal waves across ONLY the active ensemble members selected
    /// by `member_mask` (bit `m` set => member `m` runs; masked-out members are skipped completely
    /// with zero state/cache mutation and zero LPT tasks scheduled, `0` allocs once warm).
    ///
    /// Frees worker threads from skipped members (e.g. skipping `--no-ref-slots` members on
    /// `ref_slots`-only entity waves) so remaining active heavy members finish faster with 0-ULP
    /// parity vs [`Self::observe_wave`].
    ///
    /// # Errors
    /// A policy step failure or an unknown event kind.
    pub fn observe_wave_masked<E: Event>(
        &self,
        events: &[E],
        member_mask: u64,
    ) -> Result<(), PolicyError> {
        let n_peers = self.active_peer_count().min(MAX_ENSEMBLE - 1);
        let n_members = 1 + n_peers;
        let active_mask = member_mask & ((1u64 << n_members) - 1);
        if events.is_empty() || active_mask == 0 {
            return Ok(());
        }
        if self.member_threads.load(Ordering::Acquire) > 1
            && self.core.generation.load(Ordering::Acquire) > 0
        {
            let active_count = active_mask.count_ones() as usize;
            let heavy_single = if active_count == 1 && events.len() == 1 {
                let m = active_mask.trailing_zeros() as usize;
                let cost = if m == 0 {
                    self.core.compute_cost.load(Ordering::Relaxed)
                } else {
                    self.peers[m - 1]
                        .get()
                        .map_or(0, |p| p.core.compute_cost.load(Ordering::Relaxed))
                };
                cost >= ASSIST_MIN_FLOPS as u64
            } else {
                false
            };
            if active_count > 1 || events.len() >= 2 || heavy_single {
                if let Some(pool) = lock(&self.pool).as_ref() {
                    return pool.dispatch_masked(self, n_peers, events, active_mask);
                }
            }
        }
        if (active_mask & 1) != 0 {
            self.core.observe_wave_self(events)?;
        }
        for (i, slot) in self.peers[..n_peers].iter().enumerate() {
            if (active_mask >> (i + 1)) & 1 != 0 {
                if let Some(p) = slot.get() {
                    p.core.observe_wave_self(events)?;
                }
            }
        }
        Ok(())
    }

    /// Bitmask of currently loaded ensemble members that have `ref_slots` active (`0` locks,
    /// `0` allocs). Pass directly to [`Self::observe_wave_masked`] on ref-entity waves so
    /// `--no-ref-slots` members in a mixed ensemble are skipped cleanly across hot-reloads.
    #[inline]
    #[must_use]
    pub fn ref_slots_mask(&self) -> u64 {
        let mut mask = u64::from(self.core.ref_slots_active.load(Ordering::Acquire) > 0);
        let n_peers = self.active_peer_count().min(MAX_ENSEMBLE - 1);
        for (i, slot) in self.peers[..n_peers].iter().enumerate() {
            if let Some(p) = slot.get() {
                if p.core.ref_slots_active.load(Ordering::Acquire) > 0 {
                    mask |= 1u64 << (i + 1);
                }
            }
        }
        mask
    }

    /// Step `e` using an explicit pre-gathered `ref_ctx` (used by 2-pass DAG `champion_rescore`)
    /// and return its post-step `pool_ref_latent(h_last)` summary when `ref_slots` are active.
    pub(crate) fn observe_with_ref_ctx<E: Event>(
        &self,
        e: &E,
        ref_ctx: Option<&[f32]>,
    ) -> Result<Option<[f32; REF_CTX_DIM]>, PolicyError> {
        let gen = self.core.generation.load(Ordering::Acquire);
        if gen == 0 || self.is_target_kind(e.kind()) {
            return Ok(None);
        }
        let ref_k = self.core.ref_slots_active.load(Ordering::Acquire);
        if e.global() && ref_k == 0 {
            return Ok(None);
        }
        let entity = if e.global() {
            u64::from(GLOBAL_ENTITY_ID)
        } else {
            e.entity()
        };
        let z_out = {
            let mut guard = lock(&self.core.shards[self.core.shard_of(entity)]);
            let sh = &mut *guard;
            if sh.generation != gen {
                let Some(ch) = self.current() else {
                    return Ok(None);
                };
                sh.ensure(&ch, self.core.emb_dim);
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
                step_scratch,
                cand,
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
            MemberCore::step_slot_with(
                ch,
                io,
                states,
                step_scratch,
                cand,
                s,
                &mut cache[s * cw..(s + 1) * cw],
                e,
                self.adaptive_cfg(),
                &SerialMatvec,
            )?;
            let state_ok = states.is_finite_fast(s);
            let cache_ok =
                ch.plans.is_empty() || cache[s * cw..(s + 1) * cw].iter().all(|v| v.is_finite());
            if !(state_ok && cache_ok) {
                sh.heal_slot(s);
                self.core.state_resets.fetch_add(1, Ordering::Relaxed);
                None
            } else if ch.model_ref_slots > 0 {
                let mut z = [0.0f32; REF_CTX_DIM];
                if let Some(x) = states.features(s, ch.policy.hidden()) {
                    pool_ref_latent(x, &mut z);
                }
                if !z.iter().all(|v| v.is_finite()) {
                    sh.heal_slot(s);
                    self.core.state_resets.fetch_add(1, Ordering::Relaxed);
                    None
                } else {
                    sh.write_ref_ctx(s, e.ts_ms(), &z);
                    Some(z)
                }
            } else {
                None
            }
        };
        self.core.events_observed.fetch_add(1, Ordering::Relaxed);
        Ok(z_out)
    }

    pub(crate) fn ref_slots_active(&self) -> usize {
        self.core.ref_slots_active.load(Ordering::Acquire)
    }

    pub(crate) fn ref_slot_of(&self, tape_slot: u8) -> Option<u8> {
        let m = self
            .core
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
        if self.active_peer_count() == 0 {
            return self.score_candidates_self(entity, candidates, head, out);
        }
        let k = self.score_candidates_self(entity, candidates, head, out)?;
        if k == 0 {
            return Ok(0);
        }
        let mut one = [0.0f32; 1];
        for (i, c) in candidates[..k].iter().enumerate() {
            let (mut sum, mut n_fin) = if out[i].is_finite() {
                (out[i], 1usize)
            } else {
                (0.0f32, 0usize)
            };
            for p in self.active_peers() {
                p.score_candidates_self(entity, std::slice::from_ref(c), head, &mut one)?;
                if one[0].is_finite() {
                    sum += one[0];
                    n_fin += 1;
                }
            }
            out[i] = if n_fin > 0 {
                sum / n_fin as f32
            } else {
                f32::NAN
            };
        }
        Ok(k)
    }

    fn score_candidates_self<E: Event>(
        &self,
        entity: u64,
        candidates: &[E],
        head: Head,
        out: &mut [f32],
    ) -> Result<usize, PolicyError> {
        let gen = self.core.generation.load(Ordering::Acquire);
        if gen == 0 {
            let k = candidates.len().min(out.len());
            out[..k].fill(f32::NAN);
            return Ok(0);
        }
        let h = usize::from(head.0);
        let ref_k = self.core.ref_slots_active.load(Ordering::Acquire);
        let (tenant, k) = (tenant_id(entity), candidates.len().min(out.len()));
        if ref_k == 0 {
            let mut guard = lock(&self.core.shards[self.core.shard_of(entity)]);
            let sh = &mut *guard;
            if sh.generation != gen {
                let Some(ch) = self.current() else {
                    out[..k].fill(f32::NAN);
                    return Ok(0);
                };
                sh.ensure(&ch, self.core.emb_dim);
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
                ce_h,
                ce_valid,
                ce_scratch,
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
            if let Some(ce) = ch.cross_entity.as_ref().filter(|_| k >= 2) {
                let h_dim = ch.policy.hidden();
                if ce_h.len() < k * h_dim {
                    ce_h.resize(k * h_dim, 0.0);
                }
                if ce_valid.len() < k {
                    ce_valid.resize(k, 0);
                }
                if ce_scratch.max_entities < k || ce_scratch.d_model != h_dim {
                    *ce_scratch = crate::cross_entity::CrossEntitySlateScratch::new(k, h_dim);
                }
                for (ci, c) in candidates[..k].iter().enumerate() {
                    let dt_s = match slot {
                        Some(s) => {
                            states.copy_into(s, state);
                            gap_s(last_ts[s], c.ts_ms())
                        }
                        None => {
                            state.reset();
                            0.0
                        }
                    };
                    if ch.map.kind(c.kind()).is_none() {
                        ce_valid[ci] = 0;
                        ce_h[ci * h_dim..(ci + 1) * h_dim].fill(0.0);
                        continue;
                    }
                    let ev = MemberCore::encode_ev(ch, tape, obs, emb, None, (tenant, dt_s), c)?;
                    ch.policy.step_trunk_event_adaptive_with(
                        obs,
                        &ev,
                        state,
                        None,
                        ch.quant.as_ref(),
                        &SerialMatvec,
                    )?;
                    if let Some(x) = ch.policy.features(state) {
                        ce_h[ci * h_dim..(ci + 1) * h_dim].copy_from_slice(&x[..h_dim]);
                        ce_valid[ci] = 1;
                    } else {
                        ce_valid[ci] = 0;
                    }
                }
                ce.forward_slate_inplace(
                    &mut ce_h[..k * h_dim],
                    k,
                    Some(&ce_valid[..k]),
                    ce_scratch,
                )?;
                let head_ref = &ch.policy.heads()[plan_idx];
                let dim = head_ref.num_actions;
                for (ci, o) in out[..k].iter_mut().enumerate() {
                    if ce_valid[ci] == 0 {
                        *o = f32::NAN;
                        continue;
                    }
                    head_ref.project(&ce_h[ci * h_dim..(ci + 1) * h_dim], &mut scratch[..dim]);
                    plan.write(&scratch[..dim], cand_cache);
                    let v = plan.primary(cand_cache);
                    *o = if v.is_finite() { v } else { f32::NAN };
                }
                return Ok(k);
            }
            for (c, o) in candidates[..k].iter().zip(out.iter_mut()) {
                let dt_s = match slot {
                    Some(s) => {
                        states.copy_into(s, state);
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
                let ev = MemberCore::encode_ev(ch, tape, obs, emb, None, (tenant, dt_s), c)?;
                ch.policy.step_trunk_event_adaptive_with(
                    obs,
                    &ev,
                    state,
                    None,
                    ch.quant.as_ref(),
                    &SerialMatvec,
                )?;
                let dim = ch.policy.head_logits(plan_idx, state, scratch)?;
                plan.write(&scratch[..dim], cand_cache);
                let v = plan.primary(cand_cache);
                *o = if v.is_finite() { v } else { f32::NAN };
            }
            return Ok(k);
        }
        let mut ref_buf = [0.0f32; MAX_REF_SLOTS * REF_CTX_DIM];
        let has_ce = k >= 2 && self.current().is_some_and(|ch| ch.cross_entity.is_some());
        if has_ce {
            for (ci, c) in candidates[..k].iter().enumerate() {
                ref_buf[..ref_k * REF_CTX_DIM].fill(0.0);
                self.core.gather_ref_ctx(gen, ref_k, c, &mut ref_buf);
                let ref_ctx = Some(&ref_buf[..ref_k * REF_CTX_DIM]);
                let mut guard = lock(&self.core.shards[self.core.shard_of(entity)]);
                let sh = &mut *guard;
                if sh.generation != gen {
                    let Some(ch) = self.current() else {
                        out[..k].fill(f32::NAN);
                        return Ok(0);
                    };
                    sh.ensure(&ch, self.core.emb_dim);
                }
                let slot = sh.clock.get(entity);
                let Shard {
                    ch,
                    tape,
                    obs,
                    emb,
                    states,
                    last_ts,
                    cand,
                    ce_h,
                    ce_valid,
                    ce_scratch,
                    ..
                } = sh;
                let ch = ch.as_deref().expect("shard ensured");
                let h_dim = ch.policy.hidden();
                if ce_h.len() < k * h_dim {
                    ce_h.resize(k * h_dim, 0.0);
                }
                if ce_valid.len() < k {
                    ce_valid.resize(k, 0);
                }
                if ce_scratch.max_entities < k || ce_scratch.d_model != h_dim {
                    *ce_scratch = crate::cross_entity::CrossEntitySlateScratch::new(k, h_dim);
                }
                let Some(state) = cand.first_mut() else {
                    return Ok(0);
                };
                let dt_s = match slot {
                    Some(s) => {
                        states.copy_into(s, state);
                        gap_s(last_ts[s], c.ts_ms())
                    }
                    None => {
                        state.reset();
                        0.0
                    }
                };
                if ch.map.kind(c.kind()).is_none() {
                    ce_valid[ci] = 0;
                    ce_h[ci * h_dim..(ci + 1) * h_dim].fill(0.0);
                    continue;
                }
                let ev = MemberCore::encode_ev(ch, tape, obs, emb, ref_ctx, (tenant, dt_s), c)?;
                ch.policy.step_trunk_event_adaptive_with(
                    obs,
                    &ev,
                    state,
                    None,
                    ch.quant.as_ref(),
                    &SerialMatvec,
                )?;
                if let Some(x) = ch.policy.features(state) {
                    ce_h[ci * h_dim..(ci + 1) * h_dim].copy_from_slice(&x[..h_dim]);
                    ce_valid[ci] = 1;
                } else {
                    ce_valid[ci] = 0;
                }
            }
            let mut guard = lock(&self.core.shards[self.core.shard_of(entity)]);
            let sh = &mut *guard;
            if sh.generation != gen {
                out[..k].fill(f32::NAN);
                return Ok(0);
            }
            let Shard {
                ch,
                scratch,
                cand_cache,
                ce_h,
                ce_valid,
                ce_scratch,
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
            let h_dim = ch.policy.hidden();
            if let Some(ce) = &ch.cross_entity {
                ce.forward_slate_inplace(
                    &mut ce_h[..k * h_dim],
                    k,
                    Some(&ce_valid[..k]),
                    ce_scratch,
                )?;
            }
            let head_ref = &ch.policy.heads()[plan_idx];
            let dim = head_ref.num_actions;
            for (ci, o) in out[..k].iter_mut().enumerate() {
                if ce_valid[ci] == 0 {
                    *o = f32::NAN;
                    continue;
                }
                head_ref.project(&ce_h[ci * h_dim..(ci + 1) * h_dim], &mut scratch[..dim]);
                plan.write(&scratch[..dim], cand_cache);
                let v = plan.primary(cand_cache);
                *o = if v.is_finite() { v } else { f32::NAN };
            }
            return Ok(k);
        }
        for (c, o) in candidates[..k].iter().zip(out.iter_mut()) {
            ref_buf[..ref_k * REF_CTX_DIM].fill(0.0);
            self.core.gather_ref_ctx(gen, ref_k, c, &mut ref_buf);
            let ref_ctx = Some(&ref_buf[..ref_k * REF_CTX_DIM]);
            let mut guard = lock(&self.core.shards[self.core.shard_of(entity)]);
            let sh = &mut *guard;
            if sh.generation != gen {
                let Some(ch) = self.current() else {
                    out[..k].fill(f32::NAN);
                    return Ok(0);
                };
                sh.ensure(&ch, self.core.emb_dim);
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
                    states.copy_into(s, state);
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
            let ev = MemberCore::encode_ev(ch, tape, obs, emb, ref_ctx, (tenant, dt_s), c)?;
            ch.policy.step_trunk_event_adaptive_with(
                obs,
                &ev,
                state,
                None,
                ch.quant.as_ref(),
                &SerialMatvec,
            )?;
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
        let gen = self.core.generation.load(Ordering::Acquire);
        if gen == 0 {
            return None;
        }
        let sh = lock(&self.core.shards[self.core.shard_of(entity)]);
        if sh.generation != gen {
            return None;
        }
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

    #[inline]
    fn p_self(&self, head: Head, entity: u64) -> Option<f32> {
        self.read(usize::from(head.0), entity, |p, c| {
            (!matches!(p.out, Out::Choices(_)))
                .then(|| p.primary(c))
                .filter(|v| v.is_finite())
        })
    }

    /// Calibrated mean outcome/rank prediction across all finite members (`0` allocs).
    ///
    /// `ensemble_beta` applies strictly to action selection ([`Self::choose`] / [`Self::decide`]),
    /// never to forecast/outcome heads. Use [`Self::score`] to inspect `(mean, std)`.
    #[must_use]
    pub fn p(&self, head: Head, entity: u64) -> Option<f32> {
        if self.active_peer_count() == 0 {
            return self.p_self(head, entity);
        }
        self.score(head, entity).map(|(mean, _)| mean)
    }

    /// Return `(mean, std)` of outcome/rank prediction across all finite members (`0` allocs;
    /// returns `(p, 0.0)` when only 1 finite member is present, and `None` only when all members
    /// are non-finite or unobserved).
    #[must_use]
    pub fn score(&self, head: Head, entity: u64) -> Option<(f32, f32)> {
        if self.active_peer_count() == 0 {
            return self.p_self(head, entity).map(|v| (v, 0.0));
        }
        let mut vals = [0.0f32; MAX_ENSEMBLE];
        let mut k = 0usize;
        if let Some(v0) = self.p_self(head, entity) {
            vals[k] = v0;
            k += 1;
        }
        for p in self.active_peers() {
            if let Some(vp) = p.p_self(head, entity) {
                vals[k] = vp;
                k += 1;
            }
        }
        (k > 0).then(|| mean_std(&vals[..k])).flatten()
    }

    #[must_use]
    pub fn levels(&self, head: Head) -> Option<Vec<f64>> {
        std::iter::once(self)
            .chain(self.active_peers())
            .find_map(|m| {
                let ch = m.current()?;
                let p = ch.plan(usize::from(head.0))?;
                p.quant?;
                Some(p.levels.clone())
            })
    }

    #[inline]
    fn quantiles_self(&self, head: Head, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read(usize::from(head.0), entity, |p, c| {
            p.quant?;
            let vals = p.quantile_values(c);
            let k = vals.len().min(out.len());
            out[..k].copy_from_slice(&vals[..k]);
            Some(vals.len())
        })
    }

    fn quantiles_ensemble(
        &self,
        head: Head,
        entity: u64,
        out: &mut [f32],
    ) -> Option<(usize, usize)> {
        let mut acc = [0.0f32; MAX_QUANTILES];
        let mut tmp = [0.0f32; MAX_QUANTILES];
        let mut total_levels = None;
        let mut n_fin = 0usize;
        for m in std::iter::once(self).chain(self.active_peers()) {
            let Some(tot) = m.quantiles_self(head, entity, &mut tmp) else {
                continue;
            };
            let cap = tot.min(MAX_QUANTILES);
            if !tmp[..cap].iter().all(|v| v.is_finite()) {
                continue;
            }
            if let Some(prev) = total_levels {
                if prev != tot {
                    continue;
                }
            } else {
                total_levels = Some(tot);
            }
            for i in 0..cap {
                acc[i] += tmp[i];
            }
            n_fin += 1;
        }
        let tot = total_levels?;
        if n_fin == 0 {
            return None;
        }
        let cap = tot.min(MAX_QUANTILES);
        let inv = 1.0 / (n_fin as f32);
        for v in &mut acc[..cap] {
            *v *= inv;
        }
        // Preserve non-decreasing monotonicity defensively against FP rounding.
        for i in 1..cap {
            if acc[i] < acc[i - 1] {
                acc[i] = acc[i - 1];
            }
        }
        let k = cap.min(out.len());
        out[..k].copy_from_slice(&acc[..k]);
        Some((tot, k))
    }

    #[must_use]
    pub fn quantile(&self, head: Head, entity: u64, q: f32) -> Option<f32> {
        if self.active_peer_count() == 0 {
            return self.read(usize::from(head.0), entity, |p, c| {
                p.quant?;
                Some(interp(&p.levels, p.quantile_values(c), q)).filter(|v| v.is_finite())
            });
        }
        let mut vals = [0.0f32; MAX_QUANTILES];
        let (_, k) = self.quantiles_ensemble(head, entity, &mut vals)?;
        std::iter::once(self)
            .chain(self.active_peers())
            .find_map(|m| {
                m.read(usize::from(head.0), entity, |p, _| {
                    p.quant?;
                    Some(interp(&p.levels, &vals[..k], q)).filter(|v| v.is_finite())
                })
            })
    }

    #[must_use]
    pub fn interval(&self, head: Head, entity: u64, lo: f32, hi: f32) -> Option<(f32, f32)> {
        if self.active_peer_count() == 0 {
            return self.read(usize::from(head.0), entity, |p, c| {
                p.quant?;
                let vals = p.quantile_values(c);
                let (a, b) = (interp(&p.levels, vals, lo), interp(&p.levels, vals, hi));
                (a.is_finite() && b.is_finite()).then_some((a, b))
            });
        }
        let mut vals = [0.0f32; MAX_QUANTILES];
        let (_, k) = self.quantiles_ensemble(head, entity, &mut vals)?;
        std::iter::once(self)
            .chain(self.active_peers())
            .find_map(|m| {
                m.read(usize::from(head.0), entity, |p, _| {
                    p.quant?;
                    let (a, b) = (
                        interp(&p.levels, &vals[..k], lo),
                        interp(&p.levels, &vals[..k], hi),
                    );
                    (a.is_finite() && b.is_finite()).then_some((a, b))
                })
            })
    }

    /// Ensemble-mean quantiles across all finite members (`0` allocs, maintaining sorted
    /// monotonicity). Returns `None` only when no finite member has quantile predictions.
    #[must_use]
    pub fn quantiles(&self, head: Head, entity: u64, out: &mut [f32]) -> Option<usize> {
        if self.active_peer_count() == 0 {
            let n = self.quantiles_self(head, entity, out)?;
            let k = n.min(out.len());
            return out[..k].iter().all(|v| v.is_finite()).then_some(n);
        }
        self.quantiles_ensemble(head, entity, out)
            .map(|(tot, _)| tot)
    }

    /// Select the best action for `act` (`0` allocs once warm).
    ///
    /// - Single champion (`members() == 1`): uses `jepa.dyn.*` multi-step rollout scores when
    ///   enabled via [`Self::with_planning`], else distilled epistemic LCB `q(a) - beta * q_std(a)`
    ///   when `q_std.{k}` is present, else policy `pi` logits (matching `watt-train eval`).
    /// - Ensemble (`members() >= 2`): aggregates per-member scores (rollout values when planning
    ///   is enabled and `has_dynamics(act)`, else `Q` falling back to `probs`) via
    ///   `mean(a) - beta * sigma_total(a)` using the exact Law of Total Variance
    ///   `sigma_total(a) = sqrt(Var_m(q_m(a)) + Mean_m(q_std_m(a)^2))`.
    #[must_use]
    pub fn choose(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<u16> {
        let plan_cfg = self.planning_cfg();
        if self.active_peer_count() == 0 {
            if let Some((depth, width)) = plan_cfg {
                let mut scores = [f32::NAN; MAX_PLAN_ACTIONS];
                if let Some(n) = self.plan_scores_into(act, entity, depth, width, &mut scores) {
                    let n_eff = n.min(MAX_PLAN_ACTIONS);
                    copy_prefix(&scores[..n_eff], out);
                    return argmax(&scores[..n_eff]);
                }
            }
            let beta = self.act_ensemble_beta(act);
            return self.read_act(act, entity, |p, c, n| {
                if p.q.is_some() && p.q_std.is_some() && n <= MAX_PLAN_ACTIONS {
                    let qs = &c[p.off + n..p.off + 2 * n];
                    let q_stds = &c[p.off + 2 * n + 1..p.off + 3 * n + 1];
                    let mut scores = [0.0f32; MAX_PLAN_ACTIONS];
                    for i in 0..n {
                        scores[i] = qs[i] - beta * q_stds[i];
                    }
                    copy_prefix(&scores[..n], out);
                    return argmax(&scores[..n]);
                }
                let scores = p.choice_scores(c, n);
                copy_prefix(scores, out);
                argmax(scores)
            });
        }
        let (per_member, per_member_std, k, n) =
            self.member_action_scores(act, entity, plan_cfg)?;
        let (mut means, mut stds) = ([0.0f32; MAX_PLAN_ACTIONS], [0.0f32; MAX_PLAN_ACTIONS]);
        aggregate_mean_std(&per_member, &per_member_std, k, n, &mut means, &mut stds);
        let beta = self.act_ensemble_beta(act);
        let mut scores = [0.0f32; MAX_PLAN_ACTIONS];
        for i in 0..n {
            scores[i] = means[i] - beta * stds[i];
        }
        copy_prefix(&scores[..n], out);
        argmax(&scores[..n])
    }

    /// Select an action with exact logged propensity for unbiased SNDR OPE (`0` allocs once warm).
    ///
    /// - Single champion (`members() == 1`): epsilon-greedy over `jepa.dyn.*` rollout values when
    ///   enabled, else distilled epistemic LCB `q(a) - beta * q_std(a)` when `q_std.{k}` is
    ///   present, else policy `pi`.
    /// - Ensemble (`members() >= 2`): bootstrapped Thompson sampling when [`Self::with_thompson`]
    ///   is enabled (exact propensity `(1 - eps) * (agree / K) + eps / N`), otherwise
    ///   epsilon-greedy over `mean(a) - beta * sigma_total(a)` using exact Law of Total Variance.
    #[must_use]
    pub fn decide(
        &self,
        act: Act,
        entity: u64,
        eps: f64,
        rng: &mut Rng,
        scores_out: &mut [f32],
    ) -> Option<Decision> {
        let plan_cfg = self.planning_cfg();
        if self.active_peer_count() == 0 {
            if let Some((depth, width)) = plan_cfg {
                let mut scores = [f32::NAN; MAX_PLAN_ACTIONS];
                if let Some(n) = self.plan_scores_into(act, entity, depth, width, &mut scores) {
                    let n_eff = n.min(MAX_PLAN_ACTIONS);
                    copy_prefix(&scores[..n_eff], scores_out);
                    let best = usize::from(argmax(&scores[..n_eff])?);
                    let (index, propensity) = crate::rank::epsilon_greedy(best, n_eff, eps, rng)?;
                    return Some(Decision { index, propensity });
                }
            }
            let beta = self.act_ensemble_beta(act);
            let (best, n) = self.read_act(act, entity, |p, c, n| {
                if p.q.is_some() && p.q_std.is_some() && n <= MAX_PLAN_ACTIONS {
                    let qs = &c[p.off + n..p.off + 2 * n];
                    let q_stds = &c[p.off + 2 * n + 1..p.off + 3 * n + 1];
                    let mut scores = [0.0f32; MAX_PLAN_ACTIONS];
                    for i in 0..n {
                        scores[i] = qs[i] - beta * q_stds[i];
                    }
                    copy_prefix(&scores[..n], scores_out);
                    return Some((usize::from(argmax(&scores[..n])?), n));
                }
                if !scores_out.is_empty() {
                    crate::multihead::listwise_probs_into(&c[p.off..p.off + n], n, scores_out);
                }
                Some((usize::from(argmax(p.choice_scores(c, n))?), n))
            })?;
            let (index, propensity) = crate::rank::epsilon_greedy(best, n, eps, rng)?;
            return Some(Decision { index, propensity });
        }
        let (per_member, per_member_std, k, n) =
            self.member_action_scores(act, entity, plan_cfg)?;
        let (mut means, mut stds) = ([0.0f32; MAX_PLAN_ACTIONS], [0.0f32; MAX_PLAN_ACTIONS]);
        aggregate_mean_std(&per_member, &per_member_std, k, n, &mut means, &mut stds);
        if self.thompson.load(Ordering::Acquire) {
            copy_prefix(&means[..n], scores_out);
            let eps = if eps.is_finite() {
                eps.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut member_best = [0usize; MAX_ENSEMBLE];
            for m in 0..k {
                member_best[m] = usize::from(argmax(&per_member[m][..n])?);
            }
            let index = if eps > 0.0 && f64::from(rng.next_f32()) < eps {
                rng.next_usize(n)
            } else {
                member_best[rng.next_usize(k)]
            };
            let agree = member_best[..k].iter().filter(|&&b| b == index).count();
            let propensity = (1.0 - eps) * (agree as f64 / k as f64) + eps / (n as f64);
            return Some(Decision { index, propensity });
        }
        let beta = self.act_ensemble_beta(act);
        let mut scores = [0.0f32; MAX_PLAN_ACTIONS];
        for i in 0..n {
            scores[i] = means[i] - beta * stds[i];
        }
        copy_prefix(&scores[..n], scores_out);
        let best = usize::from(argmax(&scores[..n])?);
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

    /// Distilled per-action epistemic standard deviation (`softplus(q_std.{k}) >= 0`, `0` allocs).
    /// Returns `None` when the champion does not export `q_std.{k}` for `act`.
    #[must_use]
    pub fn q_std(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<usize> {
        self.read_act(act, entity, |p, c, n| {
            p.q_std.as_ref()?;
            let k = n.min(out.len());
            let base = p.off + 2 * n + 1;
            out[..k].copy_from_slice(&c[base..base + k]);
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

    #[allow(clippy::type_complexity)]
    fn member_action_scores(
        &self,
        act: Act,
        entity: u64,
        plan_cfg: Option<(usize, usize)>,
    ) -> Option<(
        [[f32; MAX_PLAN_ACTIONS]; MAX_ENSEMBLE],
        [[f32; MAX_PLAN_ACTIONS]; MAX_ENSEMBLE],
        usize,
        usize,
    )> {
        let use_plan = plan_cfg.filter(|_| self.has_dynamics(act));
        let mut table = [[f32::NAN; MAX_PLAN_ACTIONS]; MAX_ENSEMBLE];
        let mut std_table = [[0.0f32; MAX_PLAN_ACTIONS]; MAX_ENSEMBLE];
        let mut n_ref = None;
        let mut k = 0usize;
        for m in std::iter::once(self).chain(self.active_peers()) {
            let (n, used_q) = match use_plan {
                Some((depth, width)) => {
                    let Some(n) = m.plan_scores_into(act, entity, depth, width, &mut table[k])
                    else {
                        continue;
                    };
                    (n, false)
                }
                None => match m.q(act, entity, &mut table[k]) {
                    Some(n) => (n, true),
                    None => match m.probs(act, entity, &mut table[k]) {
                        Some(n) => (n, false),
                        None => continue,
                    },
                },
            };
            if n == 0 || n > MAX_PLAN_ACTIONS {
                continue;
            }
            if !table[k][..n].iter().all(|v| v.is_finite()) {
                continue;
            }
            if let Some(prev) = n_ref {
                if prev != n {
                    return None;
                }
            } else {
                n_ref = Some(n);
            }
            if used_q {
                if let Some(ns) = m.q_std(act, entity, &mut std_table[k][..n]) {
                    if ns != n || !std_table[k][..n].iter().all(|v| v.is_finite() && *v >= 0.0) {
                        std_table[k][..n].fill(0.0);
                    }
                } else {
                    std_table[k][..n].fill(0.0);
                }
            } else {
                std_table[k][..n].fill(0.0);
            }
            k += 1;
        }
        let n = n_ref?;
        (k > 0).then_some((table, std_table, k, n))
    }

    /// Internal zero-alloc helper writing `jepa.dyn.*` rollout values into `out` and returning
    /// `Some(n)` when `depth >= 2` and the member exports `jepa.dyn.*` for `act`, else `None`.
    fn plan_scores_into(
        &self,
        act: Act,
        entity: u64,
        depth: usize,
        width: usize,
        out: &mut [f32],
    ) -> Option<usize> {
        let gen = self.core.generation.load(Ordering::Acquire);
        if gen == 0 || depth < 2 {
            return None;
        }
        let mut guard = lock(&self.core.shards[self.core.shard_of(entity)]);
        let sh = &mut *guard;
        if sh.generation != gen {
            return None;
        }
        let s = sh.clock.get(entity)?;
        let Shard {
            ch,
            states,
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
        let dyn_m = plan.dyn_model.as_ref()?;
        let n = usize::from(n_u16);
        let k = n.min(out.len());
        let h0 = states.features(s, ch.policy.hidden())?;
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

    #[inline]
    fn has_dynamics_self(&self, act: Act) -> bool {
        self.current()
            .and_then(|ch| ch.plan(usize::from(act.0)).map(|p| p.dyn_model.is_some()))
            .unwrap_or(false)
    }

    /// True when every loaded champion member carries `jepa.dyn.*` weights for `act`.
    #[must_use]
    pub fn has_dynamics(&self, act: Act) -> bool {
        self.has_dynamics_self(act) && self.active_peers().all(|p| p.has_dynamics_self(act))
    }
}

#[inline]
fn mean_std(vals: &[f32]) -> Option<(f32, f32)> {
    if vals.is_empty() || !vals.iter().all(|v| v.is_finite()) {
        return None;
    }
    let k = vals.len() as f32;
    let mean = vals.iter().copied().sum::<f32>() / k;
    let var = vals
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / k;
    Some((mean, var.max(0.0).sqrt()))
}

/// Aggregate per-member action scores and optional per-member epistemic `q_std` via exact
/// Law of Total Variance: `sigma_total = sqrt(Var_m(q_m) + Mean_m(q_std_m^2))`.
#[inline]
fn aggregate_mean_std(
    per_member: &[[f32; MAX_PLAN_ACTIONS]; MAX_ENSEMBLE],
    per_member_std: &[[f32; MAX_PLAN_ACTIONS]; MAX_ENSEMBLE],
    k: usize,
    n: usize,
    mean_out: &mut [f32],
    std_out: &mut [f32],
) {
    for a in 0..n {
        let mut sum = 0.0f32;
        let mut n_fin = 0usize;
        for row in &per_member[..k] {
            let v = row[a];
            if v.is_finite() {
                sum += v;
                n_fin += 1;
            }
        }
        if n_fin == 0 {
            mean_out[a] = f32::NAN;
            std_out[a] = f32::NAN;
            continue;
        }
        let kf = n_fin as f32;
        let mean = sum / kf;
        let mut sq = 0.0f32;
        let mut within_sq = 0.0f32;
        for (row, srow) in per_member[..k].iter().zip(&per_member_std[..k]) {
            let v = row[a];
            if v.is_finite() {
                let d = v - mean;
                sq = d.mul_add(d, sq);
                let s = srow[a];
                if s > 0.0 {
                    within_sq = s.mul_add(s, within_sq);
                }
            }
        }
        mean_out[a] = mean;
        std_out[a] = ((sq + within_sq) / kf).max(0.0).sqrt();
    }
}

#[inline]
fn copy_prefix(src: &[f32], dst: &mut [f32]) {
    let k = src.len().min(dst.len());
    dst[..k].copy_from_slice(&src[..k]);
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
