//! Golden parity fixtures shared with the trainer team (`fixtures/golden/`, see its README).
//!
//! - [`golden_fixtures_are_current`] is the generator: it rebuilds every case in memory (the
//!   spec, deterministic champion weights, the events, and the expected outputs of an
//!   independent `f64` reference forward pass written here from the export contract) and
//!   byte-compares them with the committed files. `WATT_GOLDEN_REGEN=1` rewrites them instead.
//! - [`mind_matches_golden`] loads every committed case through the public API (`Mind::new`,
//!   `observe` / `observe_global`, the accessors) and compares with `expected.json` within
//!   [`TOL`].

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use watt_rl_sdk::event::{schema_of, write_category, Category, Event, EventField, FieldDesc};
use watt_rl_sdk::fnv1a_64;
use watt_rl_sdk::mind::{Act, Mind};
use watt_train_schema::export as key;
use watt_train_schema::json::{self, Value};
use watt_train_schema::spec::{ActDef, FieldType, OutcomeDef, ProjectSpec, Scope};

#[path = "support/champion.rs"]
mod support;
use support::{safetensors, Tensor};

/// Absolute tolerance of every compared output.
const TOL: f32 = 1e-5;
const OBS: usize = 5;
const H: usize = 12;
const CHOICES: usize = 3;
const LEVELS: [f64; 3] = [0.1, 0.5, 0.9];
/// The entities every step reads (all of them, so group / global sharing shows).
const ENTITIES: [u64; 3] = [1, 2, 3];
const KINDS: [&str; 2] = ["A", "B"];
const REGEN: &str = "WATT_GOLDEN_REGEN";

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
    /// `true`: fed to `Mind::observe_global` (the global stream), else `Mind::observe`.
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
        },
        FieldDesc {
            name: "urgent",
            ty: FieldType::Bool,
            width: 1,
            variants: <bool as EventField>::variants,
        },
        FieldDesc {
            name: "channel",
            ty: FieldType::Category,
            width: CHOICES,
            variants: || Channel::VARIANTS,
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
    scope: Scope,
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
        scope: Scope::Entity,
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
            scope: Scope::Group,
            ..case(
                "scope_group",
                "`reply` has `scope.2 = group` (spec `ActDef.scope = group`): one extra \
                 MinGRU state per group id, stepped by every event carrying that group, and \
                 `reply` for an entity reads the state of the group of that entity's latest \
                 event with a group (null before it has one). `alert` / `amount` still read \
                 the entity's own state. Events without a group step only the entity.",
            )
        },
        Case {
            scope: Scope::Global,
            ..case(
                "scope_global",
                "`reply` has `scope.2 = global`: events with `global: true` step only the one \
                 project-wide state (`Mind::observe_global`; they touch no entity), the others \
                 step only their entity. `reply` for any entity already seen reads the global \
                 state (null before the first global event); `alert` / `amount` read the \
                 entity's own state.",
            )
        },
    ]
}

/// The event sequence of `c` (integer arithmetic only, so bytes never depend on libm).
fn events(c: &Case) -> Vec<Ev> {
    const ORDER: [u64; 12] = [1, 2, 1, 3, 2, 2, 1, 3, 3, 1, 2, 1];
    (0..ORDER.len())
        .map(|i| {
            let n = i as i64;
            let group = match c.scope {
                // Groups move over time; events 1 (entity 2 before any group) and 7 carry none.
                Scope::Group if i != 1 && i != 7 => Some(10 + ((i / 3) % 2) as u64),
                _ => None,
            };
            Ev {
                entity: ORDER[i],
                group,
                global: c.scope == Scope::Global && i % 4 == 2,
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
            },
            OutcomeDef {
                name: "amount".into(),
                query: "value(amount).sum().over(1d)".into(),
                quantiles: c.levels.to_vec(),
            },
        ],
        acts: vec![ActDef {
            name: "reply".into(),
            kind: "A".into(),
            field: "channel".into(),
            choices: Channel::VARIANTS.iter().map(|s| (*s).to_string()).collect(),
            factors: Vec::new(),
            reward: "occurs(B).within(1d)".into(),
            scope: c.scope,
            propensity: None,
        }],
        ranks: Vec::new(),
        simulator: None,
        latency_us: None,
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
    t
}

fn metadata(c: &Case) -> Vec<(String, String)> {
    let mut m: Vec<(String, String)> = [
        ("arch", "mingru".to_string()),
        ("obs_dim", OBS.to_string()),
        ("hidden", H.to_string()),
        ("layers", "1".into()),
        ("loops", "1".into()),
        ("head_names", "alert,amount,reply".into()),
        ("head_kinds", "binary,continuous,discrete".into()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    if let Some(mono) = c.mono {
        let csv: Vec<String> = c.levels.iter().map(ToString::to_string).collect();
        m.push((key::quantiles(1), csv.join(",")));
        m.push((key::quantile_monotone(1), mono.to_string()));
    }
    if c.scope != Scope::Entity {
        m.push((key::scope(2), c.scope.as_str().to_string()));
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
    /// Raw outputs, for the generator's coverage checks.
    raw_amount: Vec<f64>,
    logit_best: usize,
}

struct Reference<'a> {
    c: &'a Case,
    t: &'a [Tensor],
    /// MinGRU hidden state per stream: `(0, entity)`, `(1, group)`, `(2, 0)` global.
    hidden: HashMap<(u8, u64), Vec<f64>>,
    out: HashMap<(u8, u64), Outputs>,
    entity_group: HashMap<u64, u64>,
}

impl<'a> Reference<'a> {
    fn new(c: &'a Case, t: &'a [Tensor]) -> Self {
        Self {
            c,
            t,
            hidden: HashMap::new(),
            out: HashMap::new(),
            entity_group: HashMap::new(),
        }
    }

    fn w(&self, name: &str) -> &'a [f32] {
        get(self.t, name).unwrap_or_else(|| panic!("tensor {name}"))
    }

    /// One MinGRU step of stream `key` on `obs`; caches every head's outputs.
    fn step(&mut self, key: (u8, u64), obs: &[f32]) {
        let obs: Vec<f64> = obs.iter().map(|&v| f64::from(v)).collect();
        let x_in = linear(&obs, self.w("enc.weight"), self.w("enc.bias"));
        let pre = linear(
            &x_in,
            self.w("layers.0.mingru.weight"),
            self.w("layers.0.mingru.bias"),
        );
        let s = self.hidden.entry(key).or_insert_with(|| vec![0.0; H]);
        let mut x = vec![0.0; H];
        for j in 0..H {
            let (h, g, p) = (pre[j], sigmoid(pre[H + j]), sigmoid(pre[2 * H + j]));
            let h_tilde = if h >= 0.0 { h + 0.5 } else { sigmoid(h) };
            s[j] += g * (h_tilde - s[j]);
            x[j] = p * s[j] + (1.0 - p) * x_in[j];
        }
        let o = self.heads(&x);
        self.out.insert(key, o);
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

    fn observe(&mut self, e: &Ev) {
        let obs = obs_of(e);
        if e.global {
            assert_eq!(
                self.c.scope,
                Scope::Global,
                "global events need a global head"
            );
            self.step((2, 0), &obs);
            return;
        }
        self.step((0, e.entity), &obs);
        if let Some(g) = e.group {
            self.entity_group.insert(e.entity, g);
            if self.c.scope == Scope::Group {
                self.step((1, g), &obs);
            }
        }
    }

    /// `(entity outputs, reply outputs)` for `entity`; `None` before its first event.
    fn read(&self, entity: u64) -> Option<(&Outputs, Option<&Outputs>)> {
        let own = self.out.get(&(0, entity))?;
        let reply = match self.c.scope {
            Scope::Entity => Some(own),
            Scope::Group => self
                .entity_group
                .get(&entity)
                .and_then(|g| self.out.get(&(1, *g))),
            Scope::Global => self.out.get(&(2, 0)),
        };
        Some((own, reply))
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

fn read_json(entity: u64, r: Option<(&Outputs, Option<&Outputs>)>) -> String {
    let Some((own, reply)) = r else {
        return format!(
            "{{\"entity\": {entity}, \"alert\": null, \"amount\": null, \"reply\": null}}"
        );
    };
    let reply = opt(reply, |o| {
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
         \"quantiles\": {}}}, \"reply\": {reply}}}",
        f(own.alert_p),
        f(own.amount_p),
        opt(own.quantiles.as_deref(), list)
    )
}

/// The expected outputs plus the generator's coverage checks (each case must exercise what
/// it is named after).
fn expected_json(c: &Case, t: &[Tensor], evs: &[Ev]) -> String {
    let mut r = Reference::new(c, t);
    let mut s = format!(
        "{{\n\"tolerance\": {TOL:e},\n\"heads\": [\"alert\", \"amount\", \"reply\"],\n\"steps\": [\n"
    );
    let (mut crossed, mut q_differs, mut shared, mut split, mut null_before) =
        (false, false, false, false, false);
    for (i, e) in evs.iter().enumerate() {
        r.observe(e);
        let _ = writeln!(s, "  {{\"event\": {i}, \"reads\": [");
        for (j, &ent) in ENTITIES.iter().enumerate() {
            let read = r.read(ent);
            if let Some((own, reply)) = read {
                assert!(
                    own.raw_amount.iter().all(|v| v.abs() < 3.0),
                    "{}: keep symlog outputs small so 1e-5 abs holds after symexp",
                    c.name
                );
                crossed |= own.raw_amount.windows(2).any(|p| p[0] > p[1]);
                match reply {
                    Some(o) => q_differs |= o.q.is_some() && o.choose != o.logit_best,
                    None => null_before = true,
                }
            }
            let sep = if j + 1 == ENTITIES.len() { "" } else { "," };
            let _ = writeln!(s, "    {}{sep}", read_json(ent, read));
        }
        if c.scope == Scope::Group {
            let probs: Vec<_> = ENTITIES
                .iter()
                .filter_map(|&e| r.read(e).and_then(|x| x.1).map(|o| o.probs.clone()))
                .collect();
            for (a, b) in probs.iter().zip(probs.iter().skip(1)) {
                shared |= a == b;
                split |= a != b;
            }
        }
        let sep = if i + 1 == evs.len() { "" } else { "," };
        let _ = writeln!(s, "  ]}}{sep}");
    }
    s.push_str("]\n}\n");
    if c.mono.is_some() {
        assert!(crossed, "{}: raw quantile outputs must cross", c.name);
    }
    if c.q {
        assert!(q_differs, "{}: argmax Q must differ from argmax pi", c.name);
    }
    if c.scope == Scope::Group {
        assert!(shared && split, "{}: groups must share and split", c.name);
    }
    if c.scope != Scope::Entity {
        assert!(
            null_before,
            "{}: a read before the shared state exists",
            c.name
        );
    }
    s
}

fn readme(c: &Case) -> String {
    format!(
        "# Golden case `{}`\n\n{} Load `champion.safetensors` with `spec.json`, feed \
         `events.json` in order and, after every event, compare each head's outputs for \
         entities {:?} with `expected.json` within {TOL:e} absolute. Generated by \
         `crates/watt-rl-sdk/tests/golden.rs`; do not edit.\n",
        c.name, c.about, ENTITIES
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
        if entry.path().is_dir() && !names.contains(&name.as_str()) {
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
    let mind = Mind::new(&spec, &read("champion.safetensors"), 64).unwrap();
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
    for (e, step) in events.iter().zip(steps) {
        if e.global {
            mind.observe_global(e).unwrap();
        } else {
            mind.observe(e).unwrap();
        }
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
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    assert!(dirs.len() >= 8, "missing golden cases: {dirs:?}");
    for d in &dirs {
        let worst = check_case(d);
        let name = d.file_name().unwrap().to_string_lossy();
        eprintln!("{name}: max |Mind - expected| = {worst:e}");
    }
}
