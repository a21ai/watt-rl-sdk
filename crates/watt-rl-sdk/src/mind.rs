//! `Mind`: the one runtime. A project resolves handles once, then per event:
//!
//! ```ignore
//! let mind = Mind::new(&spec, &champion_bytes, 65_536)?;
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

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex, RwLock};

use watt_train_schema::outcome::{Query, ValueType};
use watt_train_schema::spec::ProjectSpec;

use crate::event::Event;
use crate::events::EventInput;
use crate::math::binary_prob;
use crate::math::symexp;
use crate::policy::PolicyError;
use crate::runtime::{ComputeBudget, RuntimePolicy, RuntimeState};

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

#[derive(Debug, Clone)]
struct HeadMeta {
    name: String,
    out: Out,
    /// Offset into an entity's cache.
    off: usize,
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

struct Shard {
    generation: u64,
    slots: Slots,
    keys: Vec<u64>,
    states: Vec<RuntimeState>,
    last_ts: Vec<i64>,
    referenced: Vec<bool>,
    /// `cap × cache_width` head outputs.
    cache: Vec<f32>,
    hand: usize,
    obs: Vec<f32>,
    emb: Vec<u8>,
    scratch: Vec<f32>,
}

impl Shard {
    fn empty() -> Self {
        Self {
            generation: u64::MAX,
            slots: Slots::default(),
            keys: Vec::new(),
            states: Vec::new(),
            last_ts: Vec::new(),
            referenced: Vec::new(),
            cache: Vec::new(),
            hand: 0,
            obs: Vec::new(),
            emb: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// (Re)build for a champion: preallocate every slot so the hot path never allocates.
    fn reset(&mut self, ch: &Champion, cap: usize, cache_width: usize, emb_dim: usize) {
        let p = &ch.policy;
        let width = (0..p.num_heads())
            .filter_map(|h| p.head_output_dim(h))
            .max()
            .unwrap_or(1)
            .max(p.output_dim())
            .max(1);
        self.generation = ch.generation;
        self.slots = Slots::with_capacity_and_hasher(cap, BuildHasherDefault::default());
        self.keys = vec![0; cap];
        self.states = (0..cap).map(|_| p.new_state(1)).collect();
        self.last_ts = vec![0; cap];
        self.referenced = vec![false; cap];
        self.cache = vec![f32::NAN; cap * cache_width];
        self.hand = 0;
        self.obs = vec![0.0; p.input_dim()];
        self.emb = Vec::with_capacity(emb_dim);
        self.scratch = vec![0.0; width];
    }

    /// Slot of `entity` and the seconds since its previous event (`0` when new).
    fn slot(&mut self, entity: u64, ts_ms: i64, cache_width: usize) -> (usize, f32) {
        if let Some(&s) = self.slots.get(&entity) {
            let dt = ts_ms.saturating_sub(self.last_ts[s]).max(0) as f32 / 1000.0;
            self.last_ts[s] = ts_ms;
            self.referenced[s] = true;
            return (s, dt);
        }
        let cap = self.keys.len();
        let s = if self.slots.len() < cap {
            self.slots.len()
        } else {
            // CLOCK: skip recently referenced slots once.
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
        self.slots.insert(entity, s);
        self.keys[s] = entity;
        self.states[s].reset();
        self.last_ts[s] = ts_ms;
        self.referenced[s] = true;
        self.cache[s * cache_width..(s + 1) * cache_width].fill(f32::NAN);
        (s, 0.0)
    }
}

struct Ring {
    buf: Vec<Sample>,
    next: usize,
    len: usize,
}

/// The one runtime (see the module docs).
pub struct Mind {
    heads: Vec<HeadMeta>,
    cache_width: usize,
    obs_dim: usize,
    emb_dim: usize,
    cap: usize,
    budget: ComputeBudget,
    champion: RwLock<Arc<Champion>>,
    shards: Vec<Mutex<Shard>>,
    ring: Mutex<Ring>,
}

impl Mind {
    /// A runtime for `spec` serving `champion` (SDK safetensors or WRL6), holding at most
    /// `max_entities` entity states.
    ///
    /// # Errors
    /// A bad checkpoint or one whose heads/input do not match the spec.
    pub fn new(
        spec: &ProjectSpec,
        champion: &[u8],
        max_entities: usize,
    ) -> Result<Self, PolicyError> {
        let bad = |m: String| PolicyError::InvalidShape(m);
        let mut heads = Vec::new();
        let mut off = 0usize;
        for o in &spec.outcomes {
            let t = Query::parse(&o.query).map_err(bad)?.value_type();
            let out = match t {
                ValueType::Bool => Out::Bool,
                ValueType::Number => Out::Number,
            };
            heads.push(HeadMeta {
                name: o.name.clone(),
                out,
                off,
            });
            off += 1;
        }
        for a in &spec.acts {
            // Factored acts: every factor's choices, concatenated.
            let n = u16::try_from(a.width()).map_err(|_| bad("too many choices".into()))?;
            heads.push(HeadMeta {
                name: a.name.clone(),
                out: Out::Choices(n),
                off,
            });
            off += usize::from(n);
        }
        for r in &spec.ranks {
            heads.push(HeadMeta {
                name: r.name.clone(),
                out: Out::Score,
                off,
            });
            off += 1;
        }
        let shards = SHARDS;
        let cap = max_entities.div_ceil(shards).max(1);
        let mind = Self {
            heads,
            cache_width: off.max(1),
            obs_dim: spec.events.obs_dim as usize,
            emb_dim: spec.events.emb_dim as usize,
            cap,
            budget: ComputeBudget::default(),
            champion: RwLock::new(Arc::new(Champion {
                policy: Self::load(champion, spec.events.obs_dim as usize, None)?,
                generation: 1,
            })),
            shards: (0..shards).map(|_| Mutex::new(Shard::empty())).collect(),
            ring: Mutex::new(Ring {
                buf: Vec::with_capacity(RING),
                next: 0,
                len: 0,
            }),
        };
        mind.check(&mind.current().policy)?;
        Ok(mind)
    }

    fn load(bytes: &[u8], obs_dim: usize, loops: Option<u8>) -> Result<RuntimePolicy, PolicyError> {
        let (mut p, _) = RuntimePolicy::from_bytes_verified(bytes, 0, obs_dim, false)?;
        if let (RuntimePolicy::MultiHead(m), Some(n)) = (&mut p, loops) {
            m.loops = n.max(1);
        }
        Ok(p)
    }

    fn check(&self, p: &RuntimePolicy) -> Result<(), PolicyError> {
        if p.num_heads() != self.heads.len() {
            return Err(PolicyError::InvalidShape(format!(
                "champion has {} heads, spec declares {}",
                p.num_heads(),
                self.heads.len()
            )));
        }
        for (i, h) in self.heads.iter().enumerate() {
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

    /// Swap in a new champion (every entity state restarts; replay recent events with
    /// [`Self::warm`]). `loops` is the champion manifest's loop count for WRL6 checkpoints.
    ///
    /// # Errors
    /// A bad checkpoint or one that does not match the spec.
    pub fn install(&self, bytes: &[u8], loops: Option<u8>) -> Result<u64, PolicyError> {
        let policy = Self::load(bytes, self.obs_dim, loops)?;
        self.check(&policy)?;
        let mut w = self
            .champion
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let generation = w.generation + 1;
        *w = Arc::new(Champion { policy, generation });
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
    fn shard_of(entity: u64) -> usize {
        ((entity.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize) % SHARDS
    }

    /// Step the event's entity once; every head's output is cached for [`Self::p`] /
    /// [`Self::choose`]. 0 allocations once the entity's shard is built.
    ///
    /// # Errors
    /// A policy step failure.
    pub fn observe<E: Event>(&self, e: &E) -> Result<(), PolicyError> {
        let ch = self.current();
        let entity = e.entity();
        let ts = e.ts_ms();
        let first;
        {
            let mut guard = self.shards[Self::shard_of(entity)]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sh = &mut *guard;
            if sh.generation != ch.generation {
                sh.reset(&ch, self.cap, self.cache_width, self.emb_dim);
            }
            let (s, dt_s) = sh.slot(entity, ts, self.cache_width);
            let n = E::OBS_DIM.min(sh.obs.len());
            e.encode(&mut sh.obs[..n]);
            sh.emb.clear();
            let scale = e.text().map(|(scale, q)| {
                sh.emb.extend(q.iter().map(|b| b.to_le_bytes()[0]));
                scale
            });
            let ev = EventInput {
                stream_id: e.kind(),
                tenant_id: tenant_id(entity),
                dt_s,
                emb_i8: scale.map(|sc| (sc, sh.emb.as_slice())),
            };
            let cw = self.cache_width;
            let cache = &mut sh.cache[s * cw..(s + 1) * cw];
            let heads = &self.heads;
            ch.policy.step_event(
                &sh.obs,
                &ev,
                &mut sh.states[s],
                self.budget,
                &mut sh.scratch,
                |h, out| {
                    let Some(m) = heads.get(h) else { return };
                    match m.out {
                        Out::Bool => cache[m.off] = binary_prob(out),
                        Out::Number => {
                            let mid = out.get(out.len() / 2).copied().unwrap_or(f32::NAN);
                            cache[m.off] = symexp(mid);
                        }
                        Out::Score => cache[m.off] = out.first().copied().unwrap_or(f32::NAN),
                        Out::Choices(n) => {
                            let n = usize::from(n).min(out.len());
                            cache[m.off..m.off + n].copy_from_slice(&out[..n]);
                        }
                    }
                },
            )?;
            first = cache[0];
        }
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

    /// Replay events (e.g. after [`Self::install`]); failures are skipped and counted.
    pub fn warm<'a, E: Event + 'a>(&self, events: impl IntoIterator<Item = &'a E>) -> usize {
        events
            .into_iter()
            .filter(|e| self.observe(*e).is_err())
            .count()
    }

    /// The cached value of an outcome head for `entity` (P(true) for bool outcomes, the
    /// prediction for numbers); `None` before the entity's first event.
    #[must_use]
    pub fn p(&self, head: Head, entity: u64) -> Option<f32> {
        let m = self.heads.get(usize::from(head.0))?;
        let sh = self.shards[Self::shard_of(entity)]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = *sh.slots.get(&entity)?;
        let v = sh.cache[s * self.cache_width + m.off];
        v.is_finite().then_some(v)
    }

    /// Score every choice of `act` for `entity` into `out` and return the best index.
    #[must_use]
    pub fn choose(&self, act: Act, entity: u64, out: &mut [f32]) -> Option<u16> {
        let m = self.heads.get(usize::from(act.0))?;
        let Out::Choices(n) = m.out else { return None };
        let n = usize::from(n);
        let sh = self.shards[Self::shard_of(entity)]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = *sh.slots.get(&entity)?;
        let scores = &sh.cache[s * self.cache_width + m.off..][..n];
        let k = n.min(out.len());
        out[..k].copy_from_slice(&scores[..k]);
        let best = scores
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .max_by(|a, b| a.1.total_cmp(b.1))?
            .0;
        u16::try_from(best).ok()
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
