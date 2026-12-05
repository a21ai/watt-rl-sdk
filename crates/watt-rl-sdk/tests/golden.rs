//! Golden parity fixtures shared with the trainer team (`fixtures/golden/`, see its README).
//!
//! - [`golden_fixtures_are_current`] is the generator: it rebuilds every case in memory (the
//!   spec, deterministic champion weights, the events, and the expected outputs of an
//!   independent `f64` reference forward pass written here from the export contract) and
//!   byte-compares them with the committed files. `WATT_GOLDEN_REGEN=1` rewrites them instead.
//! - [`mind_matches_golden`] loads every committed case through the public API (`Mind::new`,
//!   `observe`, which routes global events to `observe_global`, the accessors) and compares
//!   with `expected.json` within [`TOL`], plus the `rank` case's per-group orderings.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use watt_rl_sdk::event::{schema_of, write_category, Category, Event, EventField, FieldDesc};
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::mind::{Act, Mind};
use watt_train_schema::export as key;
use watt_train_schema::json::{self, Value};
use watt_train_schema::spec::{ActDef, FieldType, OutcomeDef, ProjectSpec, RankDef, Scope};

#[path = "support/champion.rs"]
mod support;
use support::{safetensors, Tensor};

/// Absolute tolerance of every compared output.
const TOL: f32 = 1e-5;
const OBS: usize = 5;
const H: usize = 12;
const CHOICES: usize = 3;
const LEVELS: [f64; 3] = [0.1, 0.5, 0.9];
/// The entities every step reads (all of them).
const ENTITIES: [u64; 3] = [1, 2, 3];
/// The `rank` case's entities: decision makers and candidates.
const RANK_ENTITIES: [u64; 6] = [1, 2, 3, 4, 5, 6];
/// The `rank` case's events: `(entity, group, kind)`, kind `A` = decision, `B` = candidate.
const RANK_EVENTS: [(u64, u64, u16); 12] = [
    (1, 10, 0),
    (2, 10, 1),
    (3, 10, 1),
    (4, 10, 1),
    (5, 11, 0),
    (6, 11, 1),
    (2, 11, 1),
    (3, 11, 1),
    (1, 10, 0),
    (4, 10, 1),
    (6, 10, 1),
    (2, 10, 1),
];
/// Smallest gap between neighbouring candidate scores of a ranking (orders stable under `TOL`).
const RANK_GAP: f64 = 1e-3;
const KINDS: [&str; 2] = ["A", "B"];
/// `memory = hier` cases carry event tokens: `V_type = KINDS`, `V_ent` buckets, no text.
const V_ENT: usize = 4;
/// The tier input width `obs_aug` = features + onehot(stream) + onehot(bucket) + dt9.
const AUG: usize = OBS + KINDS.len() + V_ENT + 9;
const REGEN: &str = "WATT_GOLDEN_REGEN";
/// Committed by `watt-train`, not this generator (`tests/memory_hier_trainer.rs` checks it).
const TRAINER_CASE: &str = "memory_hier_trainer";

fn fixtures_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden")
}

// ---------------------------------------------------------------------------------------------
// The event type: `amount` (number), `urgent` (bool), `channel` (category x / y / z).

#[derive(Clone, Copy)]
struct Channel(u16);
impl Category for Channel {
    const VARIANTS: &'static [&'static str] = &["x", "y", "z"];
    fn index(self) -> u16 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Ev {
    entity: u64,
    group: Option<u64>,
    /// `true`: a global record (`Mind::observe` routes it to `Mind::observe_global`).
    global: bool,
    ts: i64,
    kind: u16,
    amount: f32,
    urgent: bool,
    channel: u16,
}

impl Event for Ev {
    const FIELDS: &'static [FieldDesc] = &[
        FieldDesc {
            name: "amount",
            ty: FieldType::Number,
            width: 1,
            variants: <f32 as EventField>::variants,
            target: false,
        },
        FieldDesc {
            name: "urgent",
            ty: FieldType::Bool,
            width: 1,
            variants: <bool as EventField>::variants,
            target: false,
        },
        FieldDesc {
            name: "channel",
            ty: FieldType::Category,
            width: CHOICES,
            variants: || Channel::VARIANTS,
            target: false,
        },
    ];
    const KINDS: &'static [&'static str] = &KINDS;
    const OBS_DIM: usize = OBS;
    fn entity(&self) -> u64 {
        self.entity
    }
    fn ts_ms(&self) -> i64 {
        self.ts
    }
    fn kind(&self) -> u16 {
        self.kind
    }
    fn encode(&self, slot: &mut [f32]) {
        self.amount.write(&mut slot[0..1]);
        self.urgent.write(&mut slot[1..2]);
        write_category(Channel(self.channel), &mut slot[2..OBS]);
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        None
    }
    fn group(&self) -> Option<u64> {
        self.group
    }
    fn global(&self) -> bool {
        self.global
    }
}

fn obs_of(e: &Ev) -> [f32; OBS] {
    let mut o = [0.0f32; OBS];
    e.encode(&mut o);
    o
}

// ---------------------------------------------------------------------------------------------
// Cases.

struct Case {
    name: &'static str,
    about: &'static str,
    /// Spec quantile levels of `amount` (empty = a plain number head).
    levels: &'static [f64],
    /// `quantile_monotone.1` (with `levels`).
    mono: Option<&'static str>,
    q: bool,
    v: bool,
    /// `temperature.0` (alert) and `temperature.2` (reply).
    temp: Option<(f32, f32)>,
    /// `memory = "hier"` with `(group.hidden, global.hidden)`.
    hier: Option<(usize, usize)>,
    /// `act_mask = "decision"`.
    mask: bool,
    /// A rank head `pick` (`actor.3`, decision `A`, candidate `B`) and [`RANK_EVENTS`].
    rank: bool,
}

const fn case(name: &'static str, about: &'static str) -> Case {
    Case {
        name,
        about,
        levels: &[],
        mono: None,
        q: false,
        v: false,
        temp: None,
        hier: None,
        mask: false,
        rank: false,
    }
}

/// The entities every step of `c` reads.
const fn entities(c: &Case) -> &'static [u64] {
    if c.rank {
        &RANK_ENTITIES
    } else {
        &ENTITIES
    }
}

fn cases() -> Vec<Case> {
    vec![
        case(
            "baseline",
            "A plain champion with no head extensions: a bool outcome (`alert`, 2 logits, P = \
             sigmoid(z1 - z0)), a number outcome (`amount`, one symlog output, value = symexp) \
             and an act (`reply`, 3 logits, probs = softmax, choose = argmax logits). It pins \
             the MinGRU trunk, the event encoding and the plain head math every other case \
             builds on.",
        ),
        Case {
            levels: &LEVELS,
            mono: Some(key::MONOTONE_SORT),
            ..case(
                "quantile_sort",
                "`amount` is a quantile head (levels 0.1, 0.5, 0.9; metadata `quantiles.1`) \
                 with `quantile_monotone.1 = sort`: the 3 raw symlog outputs are sorted \
                 ascending, then symexp'd; p = the 0.5 quantile. The events include steps \
                 where the raw outputs cross, so the sort matters.",
            )
        },
        Case {
            levels: &LEVELS,
            mono: Some(key::MONOTONE_CUMSOFTPLUS),
            ..case(
                "quantile_cumsoftplus",
                "`amount` is a quantile head (levels 0.1, 0.5, 0.9) with \
                 `quantile_monotone.1 = cumsoftplus`: q0 = r0, qi = q(i-1) + softplus(ri) in \
                 symlog space, then symexp; p = the 0.5 quantile.",
            )
        },
        Case {
            q: true,
            v: true,
            ..case(
                "qv",
                "`reply` exports Q and V (`q.2.weight [H,3]`, `q.2.bias [3]`, `v.2.weight \
                 [H,1]`, `v.2.bias [1]`) read from the trunk features after the step: \
                 choose = argmax Q (it differs from argmax of the policy logits at some \
                 steps), advantage = Q - V; probs stay softmax(logits).",
            )
        },
        Case {
            q: true,
            ..case(
                "q_only",
                "`reply` exports Q without V: V = sum_a softmax(logits)_a * Q_a, \
                 advantage = Q - V, choose = argmax Q.",
            )
        },
        Case {
            temp: Some((1.7, 0.6)),
            ..case(
                "temperature",
                "Calibration temperatures `temperature.0 = 1.7` (bool `alert`: P = \
                 sigmoid((z1 - z0) / 1.7)) and `temperature.2 = 0.6` (act `reply`: probs = \
                 softmax(logits / 0.6)). The number head has no temperature.",
            )
        },
        Case {
            hier: Some((6, 0)),
            ..case(
                "memory_hier_group",
                "`memory = hier` with a group tier only (`group.hidden = 6`, `global.hidden = \
                 0`) and event tokens (`event.type_emb [2,H]`, `event.ent_emb [4,H]`, \
                 `event.dt.*`; no text): a one-layer MinGRU per group id (`group.enc.*`, \
                 `group.layers.0.mingru.*`, the entity trunk's cell) whose last output y_grp \
                 (zeros before the group's first step) is fused into the entity trunk input: \
                 x_in = enc(obs) + type_emb[kind] + ent_emb[bucket(entity)] + dt9 · \
                 event.dt.weight + event.dt.bias + y_grp[g] · fuse.group.weight (no bias). \
                 An entity event fuses the previous y_grp of its group, steps the entity \
                 trunk and the heads, then steps the group tier on group.enc(x), x = \
                 [obs | onehot(kind) | onehot(bucket(entity)) | dt9] (obs_aug = 20; dt since \
                 the entity's previous event). Events without a group (1, 7) add no group \
                 term and step no group. Every head reads the entity state.",
            )
        },
        Case {
            hier: Some((6, 4)),
            ..case(
                "memory_hier_group_global",
                "`memory = hier` with a group tier (`group.hidden = 6`) and a global tier \
                 (`global.hidden = 4`): as `memory_hier_group`, plus y_glb · \
                 fuse.global.weight in every entity step's x_in (zeros before the first global \
                 event). Events with `global: true` step only the global tier on \
                 global.enc(x), x = [obs | onehot(kind) | onehot(bucket(0)) | dt9] with dt \
                 since the previous global event: no entity, no group, no heads, and they stay \
                 out of the entities' dt chains.",
            )
        },
        Case {
            hier: Some((6, 4)),
            mask: true,
            ..case(
                "act_mask",
                "`act_mask = decision` on `memory_hier_group_global`'s champion shape: on every \
                 non-global event of kind `A` (the decision kind of act `reply`, field \
                 `channel`), the `channel` slots (obs[2..5]) are zeroed before anything reads \
                 the features: the entity encoder and the group tier's augmented input both \
                 see the masked obs. `amount` and `urgent` are untouched. Global records are \
                 never masked (events 2, 6 and 10 are global kind-`A` records and keep their \
                 channel). Kind `B` events are not masked. `events.json` `obs` is the unmasked \
                 encoding; apply the mask yourself.",
            )
        },
        Case {
            rank: true,
            ..case(
                "rank",
                "A rank head `pick` (decision `A`, candidate `B`, head 3 = after the 2 outcomes \
                 and 1 act): `actor.3.weight [H,1]`, `actor.3.bias [1]`, `head_kinds` \
                 `continuous`; its raw output is the candidate's score (`reads[].pick.score`, \
                 `Mind::p`). Entities 1..6; groups 10 and 11 carry candidate sets (no memory \
                 tiers: the group does not enter the trunk). `expected.json` `rankings`: per \
                 decision event, the candidate events of its group up to that group's next \
                 decision, each candidate's score read right after its own event, and `order` \
                 = the candidate events sorted by score descending (neighbouring scores differ \
                 by more than 1e-3, so the order is stable under the tolerance).",
            )
        },
    ]
}

/// The event sequence of `c` (integer arithmetic only, so bytes never depend on libm).
fn events(c: &Case) -> Vec<Ev> {
    if c.rank {
        return RANK_EVENTS
            .iter()
            .enumerate()
            .map(|(i, &(entity, g, kind))| Ev {
                entity,
                group: Some(g),
                global: false,
                ts: 1_700_000_000_000 + i as i64 * 90_000,
                kind,
                amount: ((i * 29 % 37) as f32 - 18.0) / 4.0,
                urgent: i % 3 == 2,
                channel: (i % 3) as u16,
            })
            .collect();
    }
    const ORDER: [u64; 12] = [1, 2, 1, 3, 2, 2, 1, 3, 3, 1, 2, 1];
    (0..ORDER.len())
        .map(|i| {
            let n = i as i64;
            let group = match c.hier {
                // Groups move over time; events 1 (entity 2 before any group) and 7 carry none.
                Some(_) if i != 1 && i != 7 => Some(10 + ((i / 3) % 2) as u64),
                _ => None,
            };
            Ev {
                entity: ORDER[i],
                group,
                global: c.hier.is_some_and(|(_, hb)| hb > 0) && i % 4 == 2,
                ts: 1_700_000_000_000 + n * 60_000 + n * n * 1000,
                kind: u16::from(i % 4 == 3),
                amount: ((i * 37 % 41) as f32 - 20.0) / 4.0,
                urgent: i % 3 == 1,
                channel: (i * 2 % 3) as u16,
            }
        })
        .collect()
}

fn spec(c: &Case) -> ProjectSpec {
    let mut events = schema_of::<Ev>(0);
    events.kinds = KINDS.iter().map(|s| (*s).to_string()).collect();
    ProjectSpec {
        schema: 1,
        project: format!("golden-{}", c.name.replace('_', "-")),
        model: "Gen".into(),
        events,
        outcomes: vec![
            OutcomeDef {
                name: "alert".into(),
                query: "occurs(B).within(7d)".into(),
                quantiles: Vec::new(),
                live: None,
                scope: None,
            },
            OutcomeDef {
                name: "amount".into(),
                query: "value(amount).sum().over(1d)".into(),
                quantiles: c.levels.to_vec(),
                live: None,
                scope: None,
            },
        ],
        acts: vec![ActDef {
            name: "reply".into(),
            kind: "A".into(),
            field: "channel".into(),
            choices: Channel::VARIANTS.iter().map(|s| (*s).to_string()).collect(),
            factors: Vec::new(),
            reward: "occurs(B).within(1d)".into(),
            scope: Scope::Entity,
            propensity: None,
        }],
        ranks: if c.rank {
            vec![RankDef {
                name: "pick".into(),
                decision: "A".into(),
                candidate: "B".into(),
                relevance: "value(amount).sum().over(1d)".into(),
                chosen: None,
                propensity: None,
            }]
        } else {
            Vec::new()
        },
        simulator: None,
        latency_us: None,
        rows: None,
        explore_eps: None,
    }
}

// ---------------------------------------------------------------------------------------------
// Champion: deterministic weights per tensor name (SplitMix64 seeded by FNV-1a of the name).

fn weights(name: &str, n: usize, scale: f32) -> Vec<f32> {
    let mut s = fnv1a_64(name.as_bytes());
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            // 24 random bits → [-0.5, 0.5) · scale, exact in f32.
            ((z >> 40) as f32 / 16_777_216.0 - 0.5) * scale
        })
        .collect()
}

fn tensor(name: String, shape: Vec<usize>, scale: f32) -> Tensor {
    let n = shape.iter().product();
    let data = weights(&name, n, scale);
    (name, shape, data)
}

fn amount_width(c: &Case) -> usize {
    c.levels.len().max(1)
}

fn tensors(c: &Case) -> Vec<Tensor> {
    let mut t = vec![
        tensor("enc.weight".into(), vec![OBS, H], 1.2),
        tensor("enc.bias".into(), vec![H], 0.4),
        tensor("layers.0.mingru.weight".into(), vec![H, 3 * H], 1.0),
        tensor("layers.0.mingru.bias".into(), vec![3 * H], 0.4),
    ];
    for (k, (width, scale)) in [(2, 2.0), (amount_width(c), 1.0), (CHOICES, 2.0)]
        .into_iter()
        .enumerate()
    {
        t.push(tensor(key::actor_weight(k), vec![H, width], scale));
        t.push(tensor(key::actor_bias(k), vec![width], 0.5));
    }
    if c.rank {
        t.push(tensor(key::actor_weight(3), vec![H, 1], 2.0));
        t.push(tensor(key::actor_bias(3), vec![1], 0.5));
    }
    if c.q {
        t.push(tensor(key::q_weight(2), vec![H, CHOICES], 3.0));
        t.push(tensor(key::q_bias(2), vec![CHOICES], 0.5));
    }
    if c.v {
        t.push(tensor(key::v_weight(2), vec![H, 1], 2.0));
        t.push(tensor(key::v_bias(2), vec![1], 0.5));
    }
    if let Some((ta, tr)) = c.temp {
        t.push((key::temperature(0), vec![1], vec![ta]));
        t.push((key::temperature(2), vec![1], vec![tr]));
    }
    if c.hier.is_some() {
        t.push(tensor("event.type_emb".into(), vec![KINDS.len(), H], 0.8));
        t.push(tensor("event.ent_emb".into(), vec![V_ENT, H], 0.8));
        t.push(tensor("event.dt.weight".into(), vec![9, H], 0.6));
        t.push(tensor("event.dt.bias".into(), vec![H], 0.4));
    }
    for (tier, n) in tiers(c) {
        t.push(tensor(key::tier_enc_weight(tier), vec![AUG, n], 1.2));
        t.push(tensor(key::tier_enc_bias(tier), vec![n], 0.4));
        t.push(tensor(key::tier_mingru_weight(tier), vec![n, 3 * n], 1.0));
        t.push(tensor(key::tier_mingru_bias(tier), vec![3 * n], 0.4));
        t.push(tensor(key::fuse_weight(tier), vec![n, H], 0.8));
    }
    t
}

/// The tiers of `c` with their widths (none without `memory = "hier"`).
fn tiers(c: &Case) -> Vec<(&'static str, usize)> {
    let (hg, hb) = c.hier.unwrap_or_default();
    [(key::GROUP, hg), (key::GLOBAL, hb)]
        .into_iter()
        .filter(|t| t.1 > 0)
        .collect()
}

/// `s` for the `rank` case, else nothing.
const fn rank_suffix(c: &Case, s: &'static str) -> &'static str {
    if c.rank {
        s
    } else {
        ""
    }
}

fn metadata(c: &Case) -> Vec<(String, String)> {
    let mut m: Vec<(String, String)> = [
        ("arch", "mingru".to_string()),
        ("obs_dim", OBS.to_string()),
        ("hidden", H.to_string()),
        ("layers", "1".into()),
        ("loops", "1".into()),
        (
            "head_names",
            format!("alert,amount,reply{}", rank_suffix(c, ",pick")),
        ),
        (
            "head_kinds",
            format!(
                "binary,continuous,discrete{}",
                rank_suffix(c, ",continuous")
            ),
        ),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let mut schema = String::new();
    json::push_esc(&mut schema, &spec(c).input_schema().to_json());
    m.push((key::INPUT_SCHEMA.into(), schema));
    if c.mask {
        m.push((key::ACT_MASK.into(), key::ACT_MASK_DECISION.into()));
    }
    if let Some(mono) = c.mono {
        let csv: Vec<String> = c.levels.iter().map(ToString::to_string).collect();
        m.push((key::quantiles(1), csv.join(",")));
        m.push((key::quantile_monotone(1), mono.to_string()));
    }
    if let Some((hg, hb)) = c.hier {
        m.push((key::MEMORY.into(), key::MEMORY_HIER.into()));
        m.push((key::tier_hidden(key::GROUP), hg.to_string()));
        m.push((key::tier_hidden(key::GLOBAL), hb.to_string()));
        for (tier, _) in tiers(c) {
            m.push((key::tier_layers(tier), "1".into()));
        }
        for (k, v) in [
            ("event_tokens", "1".to_string()),
            ("event_v_type", KINDS.len().to_string()),
            ("event_v_ent", V_ENT.to_string()),
            ("event_txt_dim", "0".into()),
            ("event_dt_scales", "4".into()),
        ] {
            m.push((k.into(), v));
        }
    }
    m
}

// ---------------------------------------------------------------------------------------------
// The reference forward pass, in f64, from the tensors alone (what a trainer re-implements).

fn get<'a>(t: &'a [Tensor], name: &str) -> Option<&'a [f32]> {
    t.iter().find(|x| x.0 == name).map(|x| x.2.as_slice())
}

/// `y = x · W + b` with `W` row-major `[in, out]`.
fn linear(x: &[f64], w: &[f32], b: &[f32]) -> Vec<f64> {
    let n = b.len();
    (0..n)
        .map(|j| {
            f64::from(b[j])
                + x.iter()
                    .enumerate()
                    .map(|(i, xi)| xi * f64::from(w[i * n + j]))
                    .sum::<f64>()
        })
        .collect()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn symexp(y: f64) -> f64 {
    y.signum() * (y.abs().min(20.0).exp() - 1.0)
}

fn softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn argmax(v: &[f64]) -> usize {
    (0..v.len())
        .max_by(|&a, &b| v[a].total_cmp(&v[b]))
        .unwrap_or(0)
}

/// Linear between levels, clamped to the outer ones.
fn interp(levels: &[f64], vals: &[f64], q: f64) -> f64 {
    let n = levels.len();
    if q <= levels[0] {
        return vals[0];
    }
    if q >= levels[n - 1] {
        return vals[n - 1];
    }
    let i = (1..n).find(|&i| levels[i] > q).unwrap_or(n - 1);
    let w = (q - levels[i - 1]) / (levels[i] - levels[i - 1]);
    vals[i - 1] + w * (vals[i] - vals[i - 1])
}

/// Every head's outputs read from one trunk state.
#[derive(Clone, Debug)]
struct Outputs {
    alert_p: f64,
    amount_p: f64,
    quantiles: Option<Vec<f64>>,
    probs: Vec<f64>,
    q: Option<Vec<f64>>,
    v: Option<f64>,
    choose: usize,
    /// The rank head's score (`rank` case).
    score: Option<f64>,
    /// Raw outputs, for the generator's coverage checks.
    raw_amount: Vec<f64>,
    logit_best: usize,
}

struct Reference<'a> {
    c: &'a Case,
    t: &'a [Tensor],
    /// MinGRU state per stream: `(0, entity)` trunk, `(1, group)` / `(2, 0)` tiers.
    hidden: HashMap<(u8, u64), Vec<f64>>,
    /// Last output y of each tier stream.
    y: HashMap<(u8, u64), Vec<f64>>,
    out: HashMap<u64, Outputs>,
    /// Previous event time per entity (`u64::MAX`: the global chain).
    last_ts: HashMap<u64, i64>,
}

/// `fnv1a_64(tenant.to_le_bytes()) % V_ENT`.
fn bucket(tenant: u64) -> usize {
    (fnv1a_64(&(tenant as u32).to_le_bytes()) % V_ENT as u64) as usize
}

/// `[l, sin l, cos l, sin 2l, cos 2l, sin 4l, cos 4l, sin 8l, cos 8l]`, `l = ln(1 + dt_s)`.
fn dt9(dt_s: f64) -> Vec<f64> {
    let l = dt_s.max(0.0).ln_1p();
    let mut v = vec![l];
    for w in [1.0, 2.0, 4.0, 8.0] {
        v.extend([(l * w).sin(), (l * w).cos()]);
    }
    v
}

impl<'a> Reference<'a> {
    fn new(c: &'a Case, t: &'a [Tensor]) -> Self {
        Self {
            c,
            t,
            hidden: HashMap::new(),
            y: HashMap::new(),
            out: HashMap::new(),
            last_ts: HashMap::new(),
        }
    }

    /// Seconds since chain `key`'s previous event (`0` at its first); records `ts`.
    fn dt(&mut self, key: u64, ts: i64) -> f64 {
        let prev = self.last_ts.insert(key, ts);
        prev.map_or(0.0, |p| (ts - p).max(0) as f64 / 1000.0)
    }

    /// The tier input `[obs | onehot(kind) | onehot(bucket(tenant)) | dt9]`.
    fn aug(obs: &[f64], kind: u16, tenant: u64, dt: f64) -> Vec<f64> {
        let mut x = obs.to_vec();
        x.extend((0..KINDS.len()).map(|k| f64::from(u8::from(k == usize::from(kind)))));
        x.extend((0..V_ENT).map(|b| f64::from(u8::from(b == bucket(tenant)))));
        x.extend(dt9(dt));
        x
    }

    /// `x += type_emb[kind] + ent_emb[bucket(entity)] + dt9 · event.dt.weight + event.dt.bias`.
    fn event_terms(&self, x: &mut [f64], kind: u16, entity: u64, dt: f64) {
        let (k, b) = (usize::from(kind), bucket(entity));
        let ty = &self.w("event.type_emb")[k * H..(k + 1) * H];
        let ent = &self.w("event.ent_emb")[b * H..(b + 1) * H];
        let d = linear(&dt9(dt), self.w("event.dt.weight"), self.w("event.dt.bias"));
        for (j, xj) in x.iter_mut().enumerate() {
            *xj += f64::from(ty[j]) + f64::from(ent[j]) + d[j];
        }
    }

    fn w(&self, name: &str) -> &'a [f32] {
        get(self.t, name).unwrap_or_else(|| panic!("tensor {name}"))
    }

    /// `obs · {prefix}enc.weight + {prefix}enc.bias`.
    fn enc(&self, prefix: &str, obs: &[f64]) -> Vec<f64> {
        let (w, b) = (format!("{prefix}enc.weight"), format!("{prefix}enc.bias"));
        linear(obs, self.w(&w), self.w(&b))
    }

    /// One MinGRU step of stream `key` (weights `{prefix}layers.0.mingru.*`) on `x_in`;
    /// returns the output `y = σ(a_p)·s + (1 − σ(a_p))·x_in`.
    fn cell(&mut self, key: (u8, u64), prefix: &str, x_in: &[f64]) -> Vec<f64> {
        let n = x_in.len();
        let pre = linear(
            x_in,
            self.w(&format!("{prefix}layers.0.mingru.weight")),
            self.w(&format!("{prefix}layers.0.mingru.bias")),
        );
        let s = self.hidden.entry(key).or_insert_with(|| vec![0.0; n]);
        (0..n)
            .map(|j| {
                let (h, g, p) = (pre[j], sigmoid(pre[n + j]), sigmoid(pre[2 * n + j]));
                let h_tilde = if h >= 0.0 { h + 0.5 } else { sigmoid(h) };
                s[j] += g * (h_tilde - s[j]);
                p * s[j] + (1.0 - p) * x_in[j]
            })
            .collect()
    }

    /// `x += y_key · fuse.{tier}.weight` when tier stream `key` has an output.
    fn fuse(&self, key: (u8, u64), tier: &str, x: &mut [f64]) -> bool {
        let Some(y) = self.y.get(&key) else {
            return false;
        };
        let f = linear(y, self.w(&key::fuse_weight(tier)), &[0.0; H]);
        x.iter_mut().zip(f).for_each(|(a, b)| *a += b);
        true
    }

    /// Step `e`; returns `(group term fused, global term fused)`.
    fn observe(&mut self, e: &Ev) -> (bool, bool) {
        let mut obs: Vec<f64> = obs_of(e).iter().map(|&v| f64::from(v)).collect();
        // The act mask: `reply` decides at kind `A` (index 0) on `channel` (slots 2..5).
        if self.c.mask && !e.global && e.kind == 0 {
            obs[2..OBS].fill(0.0);
        }
        let (hier, global) = (self.c.hier.is_some(), self.c.hier.is_some_and(|t| t.1 > 0));
        if e.global {
            assert!(global, "global events need a global tier");
            let dt = self.dt(u64::MAX, e.ts);
            let x = self.enc("global.", &Self::aug(&obs, e.kind, 0, dt));
            let y = self.cell((2, 0), "global.", &x);
            self.y.insert((2, 0), y);
            return (false, false);
        }
        let mut x_in = self.enc("", &obs);
        let dt = if hier { self.dt(e.entity, e.ts) } else { 0.0 };
        if hier {
            self.event_terms(&mut x_in, e.kind, e.entity, dt);
        }
        let grp = hier
            && e.group
                .is_some_and(|g| self.fuse((1, g), key::GROUP, &mut x_in));
        let glb = global && self.fuse((2, 0), key::GLOBAL, &mut x_in);
        let x = self.cell((0, e.entity), "", &x_in);
        let o = self.heads(&x);
        self.out.insert(e.entity, o);
        if let (true, Some(g)) = (hier, e.group) {
            let xg = self.enc("group.", &Self::aug(&obs, e.kind, e.entity, dt));
            let y = self.cell((1, g), "group.", &xg);
            self.y.insert((1, g), y);
        }
        (grp, glb)
    }

    fn heads(&self, x: &[f64]) -> Outputs {
        let c = self.c;
        let head = |k: usize| {
            linear(
                x,
                self.w(&key::actor_weight(k)),
                self.w(&key::actor_bias(k)),
            )
        };
        let (ta, tr) = c
            .temp
            .map_or((1.0, 1.0), |(a, r)| (f64::from(a), f64::from(r)));
        let z = head(0);
        let alert_p = sigmoid((z[1] - z[0]) / ta);
        let raw_amount = head(1);
        let (amount_p, quantiles) = match c.mono {
            None => (symexp(raw_amount[raw_amount.len() / 2]), None),
            Some(mono) => {
                let mut q = raw_amount.clone();
                if mono == key::MONOTONE_SORT {
                    q.sort_by(f64::total_cmp);
                } else {
                    for i in 1..q.len() {
                        q[i] = q[i - 1] + softplus(raw_amount[i]);
                    }
                }
                let q: Vec<f64> = q.into_iter().map(symexp).collect();
                (interp(c.levels, &q, 0.5), Some(q))
            }
        };
        let logits: Vec<f64> = head(2).iter().map(|v| v / tr).collect();
        let probs = softmax(&logits);
        let q =
            c.q.then(|| linear(x, self.w(&key::q_weight(2)), self.w(&key::q_bias(2))));
        let v = q.as_ref().map(|q| {
            if c.v {
                linear(x, self.w(&key::v_weight(2)), self.w(&key::v_bias(2)))[0]
            } else {
                probs.iter().zip(q).map(|(p, q)| p * q).sum()
            }
        });
        Outputs {
            score: c.rank.then(|| {
                linear(
                    x,
                    self.w(&key::actor_weight(3)),
                    self.w(&key::actor_bias(3)),
                )[0]
            }),
            alert_p,
            amount_p,
            quantiles,
            choose: argmax(q.as_ref().unwrap_or(&logits)),
            logit_best: argmax(&logits),
            probs,
            q,
            v,
            raw_amount,
        }
    }

    /// Every head's outputs for `entity`; `None` before its first event.
    fn read(&self, entity: u64) -> Option<&Outputs> {
        self.out.get(&entity)
    }
}

// ---------------------------------------------------------------------------------------------
// JSON writers (f32 `Display` = the shortest text that round-trips the f32 exactly).

fn f(v: f64) -> String {
    let x = v as f32;
    assert!(x.is_finite(), "non-finite expected value");
    x.to_string()
}

fn list(v: &[f64]) -> String {
    let parts: Vec<String> = v.iter().map(|x| f(*x)).collect();
    format!("[{}]", parts.join(", "))
}

fn opt<T>(v: Option<T>, g: impl FnOnce(T) -> String) -> String {
    v.map_or_else(|| "null".into(), g)
}

fn events_json(evs: &[Ev]) -> String {
    let mut s = String::from("[\n");
    for (i, e) in evs.iter().enumerate() {
        let obs: Vec<f64> = obs_of(e).iter().map(|&v| f64::from(v)).collect();
        let _ = writeln!(
            s,
            "  {{\"entity\": {}, \"group\": {}, \"global\": {}, \"ts\": {}, \"kind\": \"{}\", \
             \"fields\": {{\"amount\": {}, \"urgent\": {}, \"channel\": \"{}\"}}, \"obs\": {}}}{}",
            e.entity,
            opt(e.group, |g| g.to_string()),
            e.global,
            e.ts,
            KINDS[usize::from(e.kind)],
            e.amount,
            e.urgent,
            Channel::VARIANTS[usize::from(e.channel)],
            list(&obs),
            if i + 1 == evs.len() { "" } else { "," }
        );
    }
    s.push_str("]\n");
    s
}

fn read_json(entity: u64, r: Option<&Outputs>, rank: bool) -> String {
    let pick = |v: String| {
        if rank {
            format!(", \"pick\": {v}")
        } else {
            String::new()
        }
    };
    let Some(own) = r else {
        return format!(
            "{{\"entity\": {entity}, \"alert\": null, \"amount\": null, \"reply\": null{}}}",
            pick("null".into())
        );
    };
    let reply = opt(Some(own), |o| {
        let adv = o.q.as_ref().zip(o.v).map(|(q, v)| {
            let a: Vec<f64> = q.iter().map(|qa| qa - v).collect();
            list(&a)
        });
        format!(
            "{{\"probs\": {}, \"q\": {}, \"v\": {}, \"advantage\": {}, \"choose\": {}}}",
            list(&o.probs),
            opt(o.q.as_deref(), list),
            opt(o.v, f),
            adv.unwrap_or_else(|| "null".into()),
            o.choose
        )
    });
    format!(
        "{{\"entity\": {entity}, \"alert\": {{\"p\": {}}}, \"amount\": {{\"p\": {}, \
         \"quantiles\": {}}}, \"reply\": {reply}{}}}",
        f(own.alert_p),
        f(own.amount_p),
        opt(own.quantiles.as_deref(), list),
        pick(opt(own.score, |v| format!("{{\"score\": {}}}", f(v))))
    )
}

/// The expected outputs plus the generator's coverage checks (each case must exercise what
/// it is named after).
fn expected_json(c: &Case, t: &[Tensor], evs: &[Ev]) -> String {
    let mut r = Reference::new(c, t);
    let mut s = format!(
        "{{\n\"tolerance\": {TOL:e},\n\"heads\": [\"alert\", \"amount\", \"reply\"{}],\n\"steps\": [\n",
        rank_suffix(c, ", \"pick\"")
    );
    // Score of each event's entity right after the event (`rank` case).
    let mut scores = Vec::new();
    let (mut crossed, mut q_differs) = (false, false);
    // Entity steps with / without a fused group term and with / without a global term.
    let mut fused = [[false; 2]; 2];
    for (i, e) in evs.iter().enumerate() {
        let (grp, glb) = r.observe(e);
        scores.push(r.read(e.entity).and_then(|o| o.score));
        if !e.global {
            fused[0][usize::from(grp)] = true;
            fused[1][usize::from(glb)] = true;
        }
        let _ = writeln!(s, "  {{\"event\": {i}, \"reads\": [");
        let ents = entities(c);
        for (j, &ent) in ents.iter().enumerate() {
            let read = r.read(ent);
            if let Some(own) = read {
                assert!(
                    own.raw_amount.iter().all(|v| v.abs() < 3.0),
                    "{}: keep symlog outputs small so 1e-5 abs holds after symexp",
                    c.name
                );
                crossed |= own.raw_amount.windows(2).any(|p| p[0] > p[1]);
                q_differs |= own.q.is_some() && own.choose != own.logit_best;
            }
            let sep = if j + 1 == ents.len() { "" } else { "," };
            let _ = writeln!(s, "    {}{sep}", read_json(ent, read, c.rank));
        }
        let sep = if i + 1 == evs.len() { "" } else { "," };
        let _ = writeln!(s, "  ]}}{sep}");
    }
    if c.rank {
        s.push_str("],\n\"rankings\": [\n");
        let sets = rank_sets(evs);
        for (n, (d, cands)) in sets.iter().enumerate() {
            let sc: Vec<f64> = cands.iter().map(|&i| scores[i].unwrap()).collect();
            let mut order = cands.clone();
            order.sort_by(|&a, &b| scores[b].unwrap().total_cmp(&scores[a].unwrap()));
            let gap = order
                .windows(2)
                .map(|w| scores[w[0]].unwrap() - scores[w[1]].unwrap())
                .fold(f64::INFINITY, f64::min);
            assert!(
                gap > RANK_GAP,
                "rank: ranking {n} order unstable (gap {gap})"
            );
            let idx = |v: &[usize]| format!("{v:?}");
            let _ = writeln!(
                s,
                "  {{\"group\": {}, \"decision\": {d}, \"candidates\": {}, \"scores\": {}, \
                 \"order\": {}}}{}",
                evs[*d].group.unwrap(),
                idx(cands),
                list(&sc),
                idx(&order),
                if n + 1 == sets.len() { "" } else { "," }
            );
        }
        assert!(sets.len() >= 3 && sets.iter().all(|s| s.1.len() >= 3));
    }
    s.push_str("]\n}\n");
    if c.mask {
        let masked = |g: bool| evs.iter().any(|e| e.global == g && e.kind == 0);
        assert!(
            masked(false) && masked(true),
            "act_mask: masked and global A events"
        );
    }
    if c.mono.is_some() {
        assert!(crossed, "{}: raw quantile outputs must cross", c.name);
    }
    if c.q {
        assert!(q_differs, "{}: argmax Q must differ from argmax pi", c.name);
    }
    if let Some((_, hb)) = c.hier {
        assert!(
            fused[0] == [true; 2],
            "{}: steps with and without y_grp",
            c.name
        );
        let glb = if hb > 0 { [true; 2] } else { [true, false] };
        assert!(fused[1] == glb, "{}: steps with and without y_glb", c.name);
    }
    s
}

/// Ranking sets of the `rank` case: each decision event (kind `A`) with the candidate events
/// (kind `B`) of its group up to that group's next decision.
fn rank_sets(evs: &[Ev]) -> Vec<(usize, Vec<usize>)> {
    let mut sets: Vec<(usize, Vec<usize>)> = Vec::new();
    for (i, e) in evs.iter().enumerate() {
        if e.kind == 0 {
            sets.push((i, Vec::new()));
        } else if let Some(set) = sets.iter_mut().rev().find(|s| evs[s.0].group == e.group) {
            set.1.push(i);
        }
    }
    sets
}

fn readme(c: &Case) -> String {
    format!(
        "# Golden case `{}`\n\n{} Load `champion.safetensors` with `spec.json`, feed \
         `events.json` in order and, after every event, compare each head's outputs for \
         entities {:?} with `expected.json` within {TOL:e} absolute. Generated by \
         `crates/watt-rl-sdk/tests/golden.rs`; do not edit.\n",
        c.name,
        c.about,
        entities(c)
    )
}

/// Every file of every case, as committed.
fn generate() -> Vec<(PathBuf, Vec<u8>)> {
    let dir = fixtures_dir();
    let mut files = Vec::new();
    for c in cases() {
        let sp = spec(&c);
        sp.validate().unwrap_or_else(|e| panic!("{}: {e}", c.name));
        let t = tensors(&c);
        let evs = events(&c);
        let d = dir.join(c.name);
        files.push((
            d.join("spec.json"),
            format!("{}\n", sp.to_json()).into_bytes(),
        ));
        files.push((
            d.join("champion.safetensors"),
            safetensors(&metadata(&c), &t),
        ));
        files.push((d.join("events.json"), events_json(&evs).into_bytes()));
        files.push((
            d.join("expected.json"),
            expected_json(&c, &t, &evs).into_bytes(),
        ));
        files.push((d.join("README.md"), readme(&c).into_bytes()));
    }
    files
}

#[test]
fn golden_fixtures_are_current() {
    let regen = std::env::var_os(REGEN).is_some_and(|v| v == "1");
    let files = generate();
    let mut stale = Vec::new();
    for (path, bytes) in &files {
        if regen {
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        } else if std::fs::read(path).ok().as_deref() != Some(bytes.as_slice()) {
            stale.push(path.display().to_string());
        }
    }
    let names: Vec<&str> = cases().iter().map(|c| c.name).collect();
    for entry in std::fs::read_dir(fixtures_dir()).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.path().is_dir() && !names.contains(&name.as_str()) && name != TRAINER_CASE {
            stale.push(format!("{name}/ (no such case in the generator)"));
        }
    }
    assert!(
        stale.is_empty(),
        "golden fixtures differ from the generator; run `{REGEN}=1 cargo test -p watt-rl-sdk \
         --test golden` and commit:\n{}",
        stale.join("\n")
    );
}

// ---------------------------------------------------------------------------------------------
// The parity test: committed files → public API → expected.json.

fn field<'v>(v: &'v Value, k: &str) -> &'v Value {
    match v {
        Value::Obj(kv) => kv
            .iter()
            .find(|(n, _)| n == k)
            .map_or_else(|| panic!("missing `{k}`"), |(_, x)| x),
        _ => panic!("`{k}`: not an object"),
    }
}

fn items(v: &Value) -> &[Value] {
    match v {
        Value::Arr(a) => a,
        _ => panic!("not an array: {v:?}"),
    }
}

fn num<T: std::str::FromStr>(v: &Value) -> T {
    match v {
        Value::Num(s) => s.parse().unwrap_or_else(|_| panic!("bad number {s}")),
        _ => panic!("not a number: {v:?}"),
    }
}

fn text(v: &Value) -> &str {
    match v {
        Value::Str(s) => s,
        _ => panic!("not a string: {v:?}"),
    }
}

fn index(names: &[&str], s: &str) -> u16 {
    let i = names.iter().position(|n| *n == s).unwrap();
    u16::try_from(i).unwrap()
}

fn parse_event(v: &Value) -> Ev {
    let fields = field(v, "fields");
    let e = Ev {
        entity: num(field(v, "entity")),
        group: match field(v, "group") {
            Value::Null => None,
            g => Some(num(g)),
        },
        global: field(v, "global") == &Value::Bool(true),
        ts: num(field(v, "ts")),
        kind: index(&KINDS, text(field(v, "kind"))),
        amount: num(field(fields, "amount")),
        urgent: field(fields, "urgent") == &Value::Bool(true),
        channel: index(Channel::VARIANTS, text(field(fields, "channel"))),
    };
    let obs: Vec<f32> = items(field(v, "obs")).iter().map(num).collect();
    assert_eq!(obs, obs_of(&e), "the committed obs is the event's encoding");
    e
}

struct Check {
    case: String,
    worst: f32,
}

impl Check {
    fn near(&mut self, what: &str, got: f32, want: &Value) {
        let want: f32 = num(want);
        let d = (got - want).abs();
        self.worst = self.worst.max(d);
        assert!(d <= TOL, "{}: {what}: got {got}, want {want}", self.case);
    }

    fn all(&mut self, what: &str, got: &[f32], want: &Value) {
        let want = items(want);
        assert_eq!(got.len(), want.len(), "{}: {what} length", self.case);
        for (g, w) in got.iter().zip(want) {
            self.near(what, *g, w);
        }
    }

    /// `want` is `null` exactly when `got` is `None`.
    fn some<T>(&self, what: &str, got: Option<T>, want: &Value) -> Option<T> {
        assert_eq!(
            got.is_some(),
            want != &Value::Null,
            "{}: {what} presence",
            self.case
        );
        got
    }
}

fn check_case(dir: &Path) -> f32 {
    let read = |f: &str| std::fs::read(dir.join(f)).unwrap();
    let utf8 = |f: &str| String::from_utf8(read(f)).unwrap();
    let spec = ProjectSpec::from_json(&utf8("spec.json")).unwrap();
    let mind = Mind::new(&spec, &spec, &read("champion.safetensors"), 64).unwrap();
    let events: Vec<Ev> = items(&json::parse(&utf8("events.json")).unwrap())
        .iter()
        .map(parse_event)
        .collect();
    let expected = json::parse(&utf8("expected.json")).unwrap();
    let tol: f32 = num(field(&expected, "tolerance"));
    assert!((tol - TOL).abs() < f32::EPSILON);
    let steps = items(field(&expected, "steps"));
    assert_eq!(steps.len(), events.len());
    let mut ck = Check {
        case: dir.display().to_string(),
        worst: 0.0,
    };
    let mut buf = [0.0f32; 16];
    let pick = spec.ranks.first().map(|r| mind.head(&r.name).unwrap());
    let mut scores = Vec::new();
    for (e, step) in events.iter().zip(steps) {
        mind.observe(e).unwrap();
        scores.push(pick.and_then(|h| mind.p(h, e.entity)));
        for r in items(field(step, "reads")) {
            let ent: u64 = num(field(r, "entity"));
            for o in &spec.outcomes {
                let h = mind.head(&o.name).unwrap();
                let want = field(r, &o.name);
                if ck.some(&o.name, mind.p(h, ent), want).is_none() {
                    continue;
                }
                ck.near("p", mind.p(h, ent).unwrap(), field(want, "p"));
                match opt_field(want, "quantiles") {
                    Some(q) if q != &Value::Null => {
                        let n = mind.quantiles(h, ent, &mut buf).unwrap();
                        ck.all("quantiles", &buf[..n], q);
                    }
                    _ => assert!(mind.quantiles(h, ent, &mut buf).is_none()),
                }
            }
            for a in &spec.acts {
                let act = mind.act(&a.name).unwrap();
                check_act(&mind, &mut ck, act, ent, field(r, &a.name));
            }
            for rk in &spec.ranks {
                let want = field(r, &rk.name);
                let got = ck.some("score", mind.p(mind.head(&rk.name).unwrap(), ent), want);
                if let Some(v) = got {
                    ck.near("score", v, field(want, "score"));
                }
            }
        }
    }
    if let Some(sets) = opt_field(&expected, "rankings") {
        for set in items(sets) {
            let idx = |k: &str| -> Vec<usize> { items(field(set, k)).iter().map(num).collect() };
            let mut cands = idx("candidates");
            let got: Vec<f32> = cands.iter().map(|&i| scores[i].unwrap()).collect();
            ck.all("ranking scores", &got, field(set, "scores"));
            cands.sort_by(|&a, &b| scores[b].unwrap().total_cmp(&scores[a].unwrap()));
            assert_eq!(cands, idx("order"), "{}: ranking order", ck.case);
        }
    }
    ck.worst
}

fn opt_field<'v>(v: &'v Value, k: &str) -> Option<&'v Value> {
    match v {
        Value::Obj(kv) => kv.iter().find(|(n, _)| n == k).map(|(_, x)| x),
        _ => None,
    }
}

fn check_act(mind: &Mind, ck: &mut Check, act: Act, ent: u64, want: &Value) {
    let mut out = [0.0f32; 16];
    let Some(n) = ck.some("probs", mind.probs(act, ent, &mut out), want) else {
        return;
    };
    ck.all("probs", &out[..n], field(want, "probs"));
    let best = mind.choose(act, ent, &mut out).unwrap();
    assert_eq!(
        u64::from(best),
        num::<u64>(field(want, "choose")),
        "{}: choose",
        ck.case
    );
    let q = field(want, "q");
    if ck
        .some("v", mind.value(act, ent), field(want, "v"))
        .is_some()
    {
        ck.all("q", &out[..n], q);
        ck.near("v", mind.value(act, ent).unwrap(), field(want, "v"));
        let v = mind.advantage(act, ent, &mut out).unwrap();
        ck.near("v", v, field(want, "v"));
        ck.all("advantage", &out[..n], field(want, "advantage"));
    } else {
        assert_eq!(q, &Value::Null, "{}: q without v", ck.case);
        assert!(mind.advantage(act, ent, &mut out).is_none());
    }
}

#[test]
fn mind_matches_golden() {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(fixtures_dir())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_dir() && !p.ends_with(TRAINER_CASE))
        .collect();
    dirs.sort();
    assert!(dirs.len() >= 10, "missing golden cases: {dirs:?}");
    for d in &dirs {
        let worst = check_case(d);
        let name = d.file_name().unwrap().to_string_lossy();
        eprintln!("{name}: max |Mind - expected| = {worst:e}");
    }
}
