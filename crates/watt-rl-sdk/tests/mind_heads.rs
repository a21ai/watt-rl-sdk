//! `Mind` head extensions on synthetic champions ([`watt_train_schema::export`] keys):
//! quantile heads, action-conditioned Q + V, calibration temperature and hierarchical memory.
//! Each is checked against a reference computed here from the same trunk features, plus: absent
//! keys are byte-identical to the plain path, malformed memory is rejected, and the hot path
//! stays allocation-free with every extension on. The exact tier math is pinned by the golden
//! fixtures (`golden.rs`).

use std::alloc::System;
use std::collections::HashMap;

use watt_alloc_count::{assert_installed, count as count_allocs, Counting};
use watt_rl_sdk::event::{Category, Event, EventField, FieldDesc};
use watt_rl_sdk::mind::{tenant_id, Act, Head, Mind};
use watt_rl_sdk::{
    binary_prob, epsilon_greedy, rank_propose, symexp, EventInput, Rng, RuntimePolicy, RuntimeState,
};
use watt_train_schema::export as key;
use watt_train_schema::spec::{ActDef, FieldType, OutcomeDef, ProjectSpec, Scope};

#[path = "support/champion.rs"]
mod support;
use support::{safetensors, Tensor};

#[global_allocator]
static ALLOC: Counting<System> = Counting(System);

const OBS: usize = 3;
const H: usize = 8;
const CHOICES: usize = 3;
const LEVELS: [f64; 3] = [0.1, 0.5, 0.9];
const TOL: f32 = 1e-6;

#[derive(Clone, Copy)]
enum Kind {
    A,
    B,
}
impl Category for Kind {
    const VARIANTS: &'static [&'static str] = &["A", "B"];
    fn index(self) -> u16 {
        self as u16
    }
}

#[derive(Clone, Copy)]
struct Row {
    entity: u64,
    group: Option<u64>,
    global: bool,
    ts: i64,
    kind: Kind,
    x: [f32; OBS],
}

const fn num(name: &'static str) -> FieldDesc {
    FieldDesc {
        name,
        ty: FieldType::Number,
        width: 1,
        variants: <f32 as EventField>::variants,
        target: false,
    }
}

impl Event for Row {
    const FIELDS: &'static [FieldDesc] = &[num("a"), num("b"), num("c")];
    const KINDS: &'static [&'static str] = Kind::VARIANTS;
    const OBS_DIM: usize = OBS;
    fn entity(&self) -> u64 {
        self.entity
    }
    fn ts_ms(&self) -> i64 {
        self.ts
    }
    fn kind(&self) -> u16 {
        self.kind.index()
    }
    fn encode(&self, slot: &mut [f32]) {
        slot[..OBS].copy_from_slice(&self.x);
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

/// Heads: 0 `alert` (bool, 2), 1 `amount` (number, 3 = quantile levels), 2 `reply` (act, 3).
fn spec(levels: &[f64], scope: Scope) -> ProjectSpec {
    let mut events = watt_rl_sdk::event::schema_of::<Row>(0);
    events.kinds = Kind::VARIANTS.iter().map(|s| (*s).to_string()).collect();
    ProjectSpec {
        schema: 1,
        project: "heads".into(),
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
                query: "value(a).sum().over(1d)".into(),
                quantiles: levels.to_vec(),
                live: None,
                scope: None,
            },
        ],
        acts: vec![ActDef {
            name: "reply".into(),
            kind: "A".into(),
            field: "b".into(),
            choices: vec!["x".into(), "y".into(), "z".into()],
            factors: Vec::new(),
            reward: "occurs(B).within(1d)".into(),
            scope,
            propensity: None,
        }],
        ranks: Vec::new(),
        simulator: None,
        latency_us: None,
        rows: None,
        explore_eps: None,
    }
}

fn w(n: usize, scale: f32, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + seed * 11) % 17) as f32 / 17.0 - 0.5) * scale)
        .collect()
}

/// A `watt-train` MinGRU safetensors champion with `extra` tensors and metadata.
fn champion(extra: &[Tensor], meta: &[(String, String)]) -> Vec<u8> {
    let mut tensors: Vec<Tensor> = vec![
        ("enc.weight".into(), vec![OBS, H], w(OBS * H, 0.8, 1)),
        ("enc.bias".into(), vec![H], w(H, 0.2, 2)),
        (
            "layers.0.mingru.weight".into(),
            vec![H, 3 * H],
            w(3 * H * H, 0.5, 3),
        ),
        ("layers.0.mingru.bias".into(), vec![3 * H], w(3 * H, 0.1, 4)),
    ];
    for (k, width) in [2usize, LEVELS.len(), CHOICES].into_iter().enumerate() {
        tensors.push((
            key::actor_weight(k),
            vec![H, width],
            w(H * width, 1.5, 5 + k),
        ));
        tensors.push((key::actor_bias(k), vec![width], w(width, 0.3, 9 + k)));
    }
    tensors.extend(extra.iter().cloned());
    let mut all: Vec<(String, String)> = [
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
    // The input schema does not depend on the heads: every test spec shares these events.
    let mut schema = String::new();
    watt_train_schema::json::push_esc(
        &mut schema,
        &spec(&LEVELS, Scope::Entity).input_schema().to_json(),
    );
    all.push((key::INPUT_SCHEMA.into(), schema));
    all.extend(meta.iter().cloned());
    safetensors(&all, &tensors)
}

fn q_tensors(with_v: bool) -> Vec<Tensor> {
    let mut t = vec![
        (key::q_weight(2), vec![H, CHOICES], w(H * CHOICES, 2.0, 21)),
        (key::q_bias(2), vec![CHOICES], vec![0.1, -0.2, 0.05]),
    ];
    if with_v {
        t.push((key::v_weight(2), vec![H, 1], w(H, 1.0, 23)));
        t.push((key::v_bias(2), vec![1], vec![0.25]));
    }
    t
}

fn quantile_meta(mono: &str) -> Vec<(String, String)> {
    vec![
        (key::quantiles(1), "0.1,0.5,0.9".into()),
        (key::quantile_monotone(1), mono.into()),
    ]
}

fn row(i: i64) -> Row {
    let f = i as f32;
    Row {
        entity: (i as u64) % 5,
        group: Some((i as u64) % 2 + 100),
        global: false,
        ts: i * 1000,
        kind: if i % 3 == 0 { Kind::B } else { Kind::A },
        x: [(f * 0.7).sin(), (f * 1.3).cos() * 2.0, (i % 4) as f32 - 1.5],
    }
}

/// The reference: one recurrent state per stream key, stepped exactly as the trunk is,
/// returning every head's raw output and the trunk features after the step.
struct Reference {
    policy: RuntimePolicy,
    states: HashMap<u64, (RuntimeState, i64)>,
}

struct Step {
    raw: Vec<Vec<f32>>,
    x: Vec<f32>,
}

impl Reference {
    fn new(bytes: &[u8]) -> Self {
        let (policy, _) = RuntimePolicy::from_bytes(bytes, OBS).unwrap();
        Self {
            policy,
            states: HashMap::new(),
        }
    }

    fn step(&mut self, key: u64, tenant: u32, r: &Row) -> Step {
        let fresh = self.policy.new_state();
        let (state, last) = self.states.entry(key).or_insert((fresh, r.ts));
        let dt_s = (r.ts - *last).max(0) as f32 / 1000.0;
        *last = r.ts;
        let ev = EventInput {
            stream_id: r.kind.index(),
            tenant_id: tenant,
            dt_s,
            emb_i8: None,
            fuse: &[],
        };
        let mut scratch = vec![0.0f32; 8];
        let mut raw = Vec::new();
        self.policy
            .step_event(&r.x, &ev, state, &mut scratch, |_, o| {
                raw.push(o.to_vec());
            })
            .unwrap();
        let x = self.policy.features(state).unwrap().to_vec();
        Step { raw, x }
    }
}

fn dot(wt: &[f32], cols: usize, col: usize, x: &[f32]) -> f32 {
    x.iter()
        .enumerate()
        .map(|(i, xi)| wt[i * cols + col] * xi)
        .sum()
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= TOL * (1.0 + b.abs())
}

fn softmax(z: &[f32]) -> Vec<f32> {
    let m = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

const ALERT: Head = Head(0);
const AMOUNT: Head = Head(1);
const REPLY: Act = Act(2);

#[test]
fn absent_keys_are_byte_identical_to_the_plain_path() {
    let bytes = champion(&[], &[]);
    // The spec declares quantiles and a group scope, but the export carries neither.
    let mind = Mind::new(
        &spec(&LEVELS, Scope::Group),
        &spec(&LEVELS, Scope::Group),
        &bytes,
        64,
    )
    .unwrap();
    let mut reference = Reference::new(&bytes);
    let mut out = [0.0f32; CHOICES];
    for i in 0..40 {
        let r = row(i);
        mind.observe(&r).unwrap();
        let s = reference.step(r.entity, tenant_id(r.entity), &r);
        assert_eq!(
            mind.p(ALERT, r.entity).unwrap().to_bits(),
            binary_prob(&s.raw[0]).to_bits()
        );
        assert_eq!(
            mind.p(AMOUNT, r.entity).unwrap().to_bits(),
            symexp(s.raw[1][1]).to_bits()
        );
        let best = mind.choose(REPLY, r.entity, &mut out).unwrap();
        for (a, b) in out.iter().zip(&s.raw[2]) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let want = (0..CHOICES)
            .max_by(|&a, &b| s.raw[2][a].total_cmp(&s.raw[2][b]))
            .unwrap();
        assert_eq!(usize::from(best), want);
        assert!(mind.quantile(AMOUNT, r.entity, 0.5).is_none());
        assert!(mind.value(REPLY, r.entity).is_none());
        assert!(mind.advantage(REPLY, r.entity, &mut out).is_none());
    }
}

#[test]
fn quantile_heads_match_the_reference_and_are_monotone() {
    for mono in [key::MONOTONE_SORT, key::MONOTONE_CUMSOFTPLUS] {
        let bytes = champion(&[], &quantile_meta(mono));
        let mind = Mind::new(
            &spec(&LEVELS, Scope::Entity),
            &spec(&LEVELS, Scope::Entity),
            &bytes,
            64,
        )
        .unwrap();
        let mut reference = Reference::new(&bytes);
        let mut unsorted_seen = false;
        for i in 0..60 {
            let r = row(i);
            mind.observe(&r).unwrap();
            let raw = &reference.step(r.entity, tenant_id(r.entity), &r).raw[1];
            unsorted_seen |= raw.windows(2).any(|p| p[0] > p[1]);
            let mut want: Vec<f32> = if mono == key::MONOTONE_SORT {
                let mut v = raw.clone();
                v.sort_by(f32::total_cmp);
                v
            } else {
                let mut acc = raw[0];
                let mut v = vec![acc];
                for &x in &raw[1..] {
                    acc += softplus(x);
                    v.push(acc);
                }
                v
            };
            want.iter_mut().for_each(|v| *v = symexp(*v));
            let mut got = [0.0f32; 3];
            assert_eq!(mind.quantiles(AMOUNT, r.entity, &mut got), Some(3));
            for (g, e) in got.iter().zip(&want) {
                assert!(close(*g, *e), "{mono}: {got:?} vs {want:?}");
            }
            assert!(got.windows(2).all(|p| p[0] <= p[1]), "{mono}: {got:?}");
            // p = the median level; between levels the quantile interpolates linearly.
            assert_eq!(mind.p(AMOUNT, r.entity), Some(got[1]));
            let q3 = mind.quantile(AMOUNT, r.entity, 0.3).unwrap();
            assert!(close(q3, got[0] + 0.5 * (got[1] - got[0])));
            assert_eq!(
                mind.interval(AMOUNT, r.entity, 0.1, 0.9),
                Some((got[0], got[2]))
            );
            assert_eq!(mind.quantile(AMOUNT, r.entity, 0.01), Some(got[0]));
            assert_eq!(mind.quantile(AMOUNT, r.entity, 0.99), Some(got[2]));
        }
        assert!(
            unsorted_seen,
            "fixture must exercise the monotone transform"
        );
    }
    // Exported levels must equal the spec's.
    let bytes = champion(&[], &quantile_meta(key::MONOTONE_SORT));
    assert!(Mind::new(
        &spec(&[0.2, 0.5, 0.8], Scope::Entity),
        &spec(&[0.2, 0.5, 0.8], Scope::Entity),
        &bytes,
        8
    )
    .is_err());
    assert!(Mind::new(
        &spec(&[], Scope::Entity),
        &spec(&[], Scope::Entity),
        &bytes,
        8
    )
    .is_err());
}

#[test]
fn q_and_v_heads_match_the_reference() {
    for with_v in [true, false] {
        let extra = q_tensors(with_v);
        let bytes = champion(&extra, &[]);
        let mind = Mind::new(
            &spec(&[], Scope::Entity),
            &spec(&[], Scope::Entity),
            &bytes,
            64,
        )
        .unwrap();
        let mut reference = Reference::new(&bytes);
        let (qw, qb) = (&extra[0].2, &extra[1].2);
        let mut out = [0.0f32; CHOICES];
        let mut adv = [0.0f32; CHOICES];
        let mut policy_disagrees = false;
        for i in 0..40 {
            let r = row(i);
            mind.observe(&r).unwrap();
            let s = reference.step(r.entity, tenant_id(r.entity), &r);
            let q: Vec<f32> = (0..CHOICES)
                .map(|a| dot(qw, CHOICES, a, &s.x) + qb[a])
                .collect();
            let v = if with_v {
                dot(&extra[2].2, 1, 0, &s.x) + extra[3].2[0]
            } else {
                softmax(&s.raw[2]).iter().zip(&q).map(|(p, q)| p * q).sum()
            };
            let best = mind.choose(REPLY, r.entity, &mut out).unwrap();
            for (g, e) in out.iter().zip(&q) {
                assert!(close(*g, *e), "Q {out:?} vs {q:?}");
            }
            let want = (0..CHOICES).max_by(|&a, &b| q[a].total_cmp(&q[b])).unwrap();
            assert_eq!(usize::from(best), want, "argmax Q");
            let logit_best = (0..CHOICES)
                .max_by(|&a, &b| s.raw[2][a].total_cmp(&s.raw[2][b]))
                .unwrap();
            policy_disagrees |= logit_best != want;
            assert!(close(mind.value(REPLY, r.entity).unwrap(), v));
            let got_v = mind.advantage(REPLY, r.entity, &mut adv).unwrap();
            assert!(close(got_v, v));
            for (a, qa) in adv.iter().zip(&q) {
                assert!(close(*a, qa - v), "advantage");
            }
            // The policy is still served (softmax of the logits).
            let mut probs = [0.0f32; CHOICES];
            assert_eq!(mind.probs(REPLY, r.entity, &mut probs), Some(CHOICES));
            for (g, e) in probs.iter().zip(softmax(&s.raw[2])) {
                assert!(close(*g, e));
            }
        }
        assert!(
            policy_disagrees,
            "fixture must make argmax Q differ from argmax π"
        );
    }
    // Q only on act heads, V only with Q.
    let mut bad = q_tensors(true);
    bad.drain(..2);
    assert!(Mind::new(
        &spec(&[], Scope::Entity),
        &spec(&[], Scope::Entity),
        &champion(&bad, &[]),
        8
    )
    .is_err());
}

#[test]
fn temperature_one_equals_none_and_scales_logits() {
    let temp = |t: f32| {
        vec![
            (key::temperature(0), vec![1], vec![t]),
            (key::temperature(2), vec![1], vec![t]),
        ]
    };
    let plain = Mind::new(
        &spec(&[], Scope::Entity),
        &spec(&[], Scope::Entity),
        &champion(&[], &[]),
        64,
    )
    .unwrap();
    let one = Mind::new(
        &spec(&[], Scope::Entity),
        &spec(&[], Scope::Entity),
        &champion(&temp(1.0), &[]),
        64,
    )
    .unwrap();
    let bytes = champion(&temp(2.5), &[]);
    let hot = Mind::new(
        &spec(&[], Scope::Entity),
        &spec(&[], Scope::Entity),
        &bytes,
        64,
    )
    .unwrap();
    let mut reference = Reference::new(&bytes);
    let (mut a, mut b, mut c) = ([0.0f32; CHOICES], [0.0f32; CHOICES], [0.0f32; CHOICES]);
    for i in 0..40 {
        let r = row(i);
        plain.observe(&r).unwrap();
        one.observe(&r).unwrap();
        hot.observe(&r).unwrap();
        let s = reference.step(r.entity, tenant_id(r.entity), &r);
        let e = r.entity;
        assert_eq!(
            plain.p(ALERT, e).unwrap().to_bits(),
            one.p(ALERT, e).unwrap().to_bits()
        );
        assert_eq!(plain.choose(REPLY, e, &mut a), one.choose(REPLY, e, &mut b));
        assert_eq!(plain.probs(REPLY, e, &mut a), one.probs(REPLY, e, &mut b));
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
        // T = 2.5: sigmoid / softmax of logits / T.
        let z = &s.raw[0];
        let want = 1.0 / (1.0 + ((z[0] - z[1]) / 2.5).exp());
        assert!(close(hot.p(ALERT, e).unwrap(), want));
        let scaled: Vec<f32> = s.raw[2].iter().map(|v| v / 2.5).collect();
        hot.probs(REPLY, e, &mut c).unwrap();
        for (g, w) in c.iter().zip(softmax(&scaled)) {
            assert!(close(*g, w));
        }
    }
    // Number heads have no logits to scale.
    let bad = vec![(key::temperature(1), vec![1], vec![2.0])];
    assert!(Mind::new(
        &spec(&[], Scope::Entity),
        &spec(&[], Scope::Entity),
        &champion(&bad, &[]),
        8
    )
    .is_err());
    let zero = temp(0.0);
    assert!(Mind::new(
        &spec(&[], Scope::Entity),
        &spec(&[], Scope::Entity),
        &champion(&zero, &[]),
        8
    )
    .is_err());
}

/// `memory = "hier"` tensors and metadata: a group tier of width `hg`, a global tier of width
/// `hb` (`0` = none), fusion weights scaled by `fuse`.
fn hier(hg: usize, hb: usize, fuse: f32) -> (Vec<Tensor>, Vec<(String, String)>) {
    let mut t = Vec::new();
    let mut m = vec![(key::MEMORY.to_string(), key::MEMORY_HIER.to_string())];
    for (tier, n, seed) in [(key::GROUP, hg, 30), (key::GLOBAL, hb, 40)] {
        m.push((key::tier_hidden(tier), n.to_string()));
        if n == 0 {
            continue;
        }
        m.push((key::tier_layers(tier), "1".into()));
        t.push((
            key::tier_enc_weight(tier),
            vec![OBS, n],
            w(OBS * n, 0.8, seed),
        ));
        t.push((key::tier_enc_bias(tier), vec![n], w(n, 0.2, seed + 1)));
        let mw = w(3 * n * n, 0.5, seed + 2);
        t.push((key::tier_mingru_weight(tier), vec![n, 3 * n], mw));
        t.push((
            key::tier_mingru_bias(tier),
            vec![3 * n],
            w(3 * n, 0.1, seed + 3),
        ));
        t.push((key::fuse_weight(tier), vec![n, H], w(n * H, fuse, seed + 4)));
    }
    (t, m)
}

/// Every head's cached outputs for `e` (alert P, amount, reply scores) as bits.
fn bits(mind: &Mind, e: u64) -> Option<Vec<u32>> {
    let mut out = [0.0f32; CHOICES];
    mind.choose(REPLY, e, &mut out)?;
    let mut v = vec![mind.p(ALERT, e)?.to_bits(), mind.p(AMOUNT, e)?.to_bits()];
    v.extend(out.map(f32::to_bits));
    Some(v)
}

#[test]
fn hierarchical_memory_fuses_previous_tier_outputs() {
    let sp = spec(&[], Scope::Entity);
    let plain = Mind::new(&sp, &sp, &champion(&[], &[]), 64).unwrap();
    // `memory = "entity"` is the default spelled out.
    let entity_meta = [(key::MEMORY.to_string(), key::MEMORY_ENTITY.to_string())];
    let entity = Mind::new(&sp, &sp, &champion(&[], &entity_meta), 64).unwrap();
    // Zero fusion weights: tiers step but add nothing, so every output is the plain one.
    let (t0, m0) = hier(4, 3, 0.0);
    let zero = Mind::new(&sp, &sp, &champion(&t0, &m0), 64).unwrap();
    let (t, m) = hier(4, 3, 1.5);
    let hier = Mind::new(&sp, &sp, &champion(&t, &m), 64).unwrap();
    let (tg, mg) = hier_group_only();
    let group_only = Mind::new(&sp, &sp, &champion(&tg, &mg), 64).unwrap();
    let mut differs = 0;
    for i in 0..60 {
        let mut r = row(i);
        r.global = i % 6 == 5;
        r.group = (i % 7 != 3).then_some(r.group.unwrap());
        for m in [&plain, &entity, &zero, &hier, &group_only] {
            m.observe(&r).unwrap();
        }
        if r.global {
            // Global events step only the global tier: no entity state appears.
            assert!(hier.p(ALERT, 1000).is_none());
            continue;
        }
        let e = r.entity;
        let want = bits(&plain, e).unwrap();
        assert_eq!(bits(&entity, e).unwrap(), want, "memory=entity at {i}");
        assert_eq!(bits(&zero, e).unwrap(), want, "zero fusion at {i}");
        if i == 0 {
            // The first event: no group or global output yet, so the fused terms are zero.
            assert_eq!(bits(&hier, e).unwrap(), want);
            assert_eq!(bits(&group_only, e).unwrap(), want);
        }
        differs += usize::from(bits(&hier, e).unwrap() != want);
    }
    assert!(differs > 40, "fusion moved {differs} reads");
    // Without a global tier, observe_global (and a global event through observe) is a no-op.
    let before = bits(&group_only, 0).unwrap();
    let mut g = row(0);
    group_only.observe_global(&g).unwrap();
    g.global = true;
    group_only.observe(&g).unwrap();
    plain.observe_global(&g).unwrap();
    assert_eq!(bits(&group_only, 0).unwrap(), before);
}

/// `score_candidates` equals observing each candidate on a fresh replay of the entity's
/// history, and leaves every state as it was (entity, group and global tiers): plain and
/// hierarchical champions.
#[test]
fn score_candidates_steps_a_scratch_copy() {
    let sp = spec(&[], Scope::Entity);
    let (t, m) = hier(4, 3, 1.5);
    for bytes in [champion(&[], &[]), champion(&t, &m)] {
        let history: Vec<Row> = (0..40)
            .map(|i| Row {
                global: i % 6 == 5,
                ..row(i)
            })
            .collect();
        let replay = || {
            let m = Mind::new(&sp, &sp, &bytes, 64).unwrap();
            for r in &history {
                m.observe(r).unwrap();
            }
            m
        };
        let (scored, untouched) = (replay(), replay());
        let e = 2u64;
        // A candidate's own entity is ignored: it is stepped as `e`'s next event.
        let cands: Vec<Row> = (0..4u64)
            .map(|k| Row {
                entity: 999,
                group: Some(100 + k % 2),
                ts: 50_000 + k as i64,
                x: [k as f32, -1.0, 0.5],
                ..row(0)
            })
            .collect();
        let mut out = [0.0f32; 4];
        assert_eq!(
            scored.score_candidates(e, &cands, ALERT, &mut out).unwrap(),
            4
        );
        for (k, c) in cands.iter().enumerate() {
            let copy = replay();
            copy.observe(&Row { entity: e, ..*c }).unwrap();
            assert_eq!(copy.p(ALERT, e).unwrap().to_bits(), out[k].to_bits(), "{k}");
        }
        // An unseen entity scores from a fresh state, and no state is created for it.
        let mut one = [0.0f32];
        scored
            .score_candidates(77, &cands[..1], AMOUNT, &mut one)
            .unwrap();
        let fresh = replay();
        fresh
            .observe(&Row {
                entity: 77,
                ..cands[0]
            })
            .unwrap();
        assert_eq!(fresh.p(AMOUNT, 77).unwrap().to_bits(), one[0].to_bits());
        assert!(
            scored.p(ALERT, 77).is_none(),
            "no state for an unseen entity"
        );
        // An act head is refused.
        assert!(scored
            .score_candidates(e, &cands, Head(2), &mut out)
            .is_err());
        // Nothing moved: every later read equals a Mind that never scored.
        for r in (40..80).map(row) {
            scored.observe(&r).unwrap();
            untouched.observe(&r).unwrap();
            assert_eq!(bits(&scored, r.entity), bits(&untouched, r.entity));
        }
    }
}

/// `rank_propose` picks the argmax of each offer scored from its own entity's state (ties to
/// the first), returns the ε-greedy propensity exactly, observes the want, moves nothing
/// else, and allocates nothing.
#[test]
fn rank_propose_scores_each_offer_on_its_own_stream() {
    assert_installed();
    let sp = spec(&[], Scope::Entity);
    let bytes = champion(&[], &[]);
    let replay = || {
        let m = Mind::new(&sp, &sp, &bytes, 64).unwrap();
        for r in (0..30).map(row) {
            m.observe(&r).unwrap();
        }
        m
    };
    let (mind, check) = (replay(), replay());
    let want = Row {
        entity: 1,
        ts: 40_000,
        ..row(0)
    };
    let offers: Vec<Row> = (0..5u64)
        .map(|k| Row {
            entity: k,
            ts: 40_001,
            x: [k as f32 * 0.7 - 1.0, 0.3, -0.2],
            ..row(0)
        })
        .collect();
    check.observe(&want).unwrap();
    let scores: Vec<f32> = offers
        .iter()
        .map(|o| {
            let mut s = [0.0f32];
            check
                .score_candidates(o.entity, std::slice::from_ref(o), ALERT, &mut s)
                .unwrap();
            s[0]
        })
        .collect();
    let best = (0..scores.len()).fold(0, |b, k| if scores[k] > scores[b] { k } else { b });
    let mut rng = Rng::from_seed(3);
    let (got, allocs) =
        count_allocs(|| rank_propose(&mind, Some(&want), &offers, ALERT, 0.0, &mut rng).unwrap());
    assert_eq!(got, Some((best, 1.0)));
    assert_eq!(allocs, 0, "rank_propose allocates");
    // The want was observed (both Minds now read the same), the offers' states never moved.
    for e in 0..5u64 {
        assert_eq!(bits(&mind, e), bits(&check, e), "entity {e}");
    }
    // With exploration the propensity is the ε-greedy probability of the returned index.
    let (eps, mut a, mut b) = (0.3, Rng::from_seed(9), Rng::from_seed(9));
    for _ in 0..50 {
        let got = rank_propose::<Row>(&mind, None, &offers, ALERT, eps, &mut a).unwrap();
        assert_eq!(got, epsilon_greedy(best, offers.len(), eps, &mut b));
    }
    assert_eq!(
        rank_propose::<Row>(&mind, None, &[], ALERT, eps, &mut a).unwrap(),
        None
    );
    assert!(rank_propose::<Row>(&mind, None, &offers, Head(2), eps, &mut a).is_err());
}

fn hier_group_only() -> (Vec<Tensor>, Vec<(String, String)>) {
    hier(4, 0, 1.5)
}

#[test]
fn malformed_memory_is_rejected() {
    let sp = spec(&[], Scope::Entity);
    let load = |t: &[Tensor], m: &[(String, String)]| Mind::new(&sp, &sp, &champion(t, m), 8);
    let (t, m) = hier(4, 3, 1.0);
    assert!(load(&t, &m).is_ok());
    let set = |m: &[(String, String)], k: String, v: &str| {
        let mut m = m.to_vec();
        m.retain(|x| x.0 != k);
        m.push((k, v.to_string()));
        m
    };
    let err = |t: &[Tensor], m: &[(String, String)]| match load(t, m) {
        Ok(_) => panic!("accepted"),
        Err(e) => e.to_string(),
    };
    // The retired per-head scope, with or without hier.
    let e = err(&t, &set(&m, key::RETIRED_SCOPE.to_string() + "2", "global"));
    assert!(e.contains("retired"), "{e}");
    assert!(err(
        &[],
        &[(key::RETIRED_SCOPE.to_string() + "2", "group".into())]
    )
    .contains("retired"));
    // Bad shapes.
    let mut bad = t.clone();
    bad[0] = (
        key::tier_enc_weight(key::GROUP),
        vec![OBS + 1, 4],
        w((OBS + 1) * 4, 1.0, 1),
    );
    err(&bad, &m);
    let mut bad = t.clone();
    let i = bad
        .iter()
        .position(|x| x.0 == key::fuse_weight(key::GLOBAL))
        .unwrap();
    bad[i] = (
        key::fuse_weight(key::GLOBAL),
        vec![3, H + 1],
        w(3 * (H + 1), 1.0, 1),
    );
    err(&bad, &m);
    // global.hidden = 0 with global tensors left over.
    let e = err(&t, &set(&m, key::tier_hidden(key::GLOBAL), "0"));
    assert!(e.contains("no global tier"), "{e}");
    let (tg, mg) = hier_group_only();
    let mut stray = tg.clone();
    stray.push((key::fuse_weight(key::GLOBAL), vec![3, H], w(3 * H, 1.0, 1)));
    err(&stray, &mg);
    // Layers other than 1, missing group tier, unknown memory, tier keys without hier.
    err(&t, &set(&m, key::tier_layers(key::GROUP), "2"));
    err(&t, &set(&m, key::tier_layers(key::GLOBAL), "2"));
    err(&t, &set(&m, key::tier_hidden(key::GROUP), "0"));
    err(&t, &set(&m, key::MEMORY.to_string(), "flat"));
    err(&t, &set(&m, key::MEMORY.to_string(), key::MEMORY_ENTITY));
    err(&tg[..1], &[]);
}

#[test]
fn hot_path_with_every_extension_does_not_allocate() {
    assert_installed();
    let mut extra = q_tensors(true);
    extra.push((key::temperature(0), vec![1], vec![1.7]));
    extra.push((key::temperature(2), vec![1], vec![0.8]));
    let mut meta = quantile_meta(key::MONOTONE_CUMSOFTPLUS);
    let (t, m) = hier(4, 3, 1.0);
    extra.extend(t);
    meta.extend(m);
    // 64 states: 4 group slots per shard against 997 group ids, so the group map churns.
    let mind = Mind::new(
        &spec(&LEVELS, Scope::Group),
        &spec(&LEVELS, Scope::Group),
        &champion(&extra, &meta),
        64,
    )
    .unwrap();
    let row = |i: i64| Row {
        group: Some((i as u64 * 7919) % 997),
        global: i % 7 == 3,
        ..row(i)
    };
    for i in 0..2000 {
        mind.observe(&row(i)).unwrap();
    }
    let mut out = [0.0f32; CHOICES];
    let mut qs = [0.0f32; 3];
    let cands: Vec<Row> = (0..5).map(row).collect();
    let mut scores = [0.0f32; 5];
    let mut i = 2000;
    let ((), allocs) = count_allocs(|| {
        for _ in 0..2000 {
            let r = row(i);
            mind.observe(&r).unwrap();
            let _ = mind.score_candidates(r.entity, &cands, AMOUNT, &mut scores);
            let _ = mind.p(ALERT, r.entity);
            let _ = mind.p(AMOUNT, r.entity);
            let _ = mind.quantile(AMOUNT, r.entity, 0.3);
            let _ = mind.quantiles(AMOUNT, r.entity, &mut qs);
            let _ = mind.choose(REPLY, r.entity, &mut out);
            let _ = mind.advantage(REPLY, r.entity, &mut out);
            let _ = mind.probs(REPLY, r.entity, &mut out);
            i += 1;
        }
    });
    assert_eq!(allocs, 0, "hot path allocated");
}

/// `act_mask = "decision"` metadata.
fn mask_meta() -> Vec<(String, String)> {
    vec![(key::ACT_MASK.into(), key::ACT_MASK_DECISION.into())]
}

/// `row(i)` with the act's choice field `b` (slot 1) set to `b`.
fn with_choice(i: i64, b: f32) -> Row {
    let mut r = row(i);
    r.x[1] = b;
    r
}

#[test]
fn act_mask_on_vs_off_differs_on_decision_events() {
    let sp = spec(&[], Scope::Entity);
    let off = Mind::new(&sp, &sp, &champion(&[], &[]), 64).unwrap();
    let on = Mind::new(&sp, &sp, &champion(&[], &mask_meta()), 64).unwrap();
    // Row 1 is kind A (`reply`'s decision kind) with a non-zero `b`.
    let r = row(1);
    assert!(matches!(r.kind, Kind::A) && r.x[1] != 0.0);
    off.observe(&r).unwrap();
    on.observe(&r).unwrap();
    assert_ne!(bits(&off, r.entity), bits(&on, r.entity));
    // Masking == zeroing `b` by hand on the unmasked champion.
    let zeroed = Mind::new(&sp, &sp, &champion(&[], &[]), 64).unwrap();
    zeroed.observe(&with_choice(1, 0.0)).unwrap();
    assert_eq!(bits(&zeroed, r.entity), bits(&on, r.entity));
}

#[test]
fn act_mask_makes_decision_outputs_independent_of_the_choice() {
    let sp = spec(&[], Scope::Entity);
    let bytes = champion(&[], &mask_meta());
    let run = |b: f32, i: i64| {
        let m = Mind::new(&sp, &sp, &bytes, 64).unwrap();
        m.observe(&with_choice(i, b)).unwrap();
        bits(&m, row(i).entity)
    };
    // Decision kind A: the choice slot never reaches the model.
    assert!(matches!(row(1).kind, Kind::A));
    assert_eq!(run(-2.0, 1), run(3.5, 1));
    // Kind B is no decision event of any act: `b` is read as usual.
    assert!(matches!(row(3).kind, Kind::B));
    assert_ne!(run(-2.0, 3), run(3.5, 3));
}

#[test]
fn act_mask_skips_global_records_and_feeds_the_group_tier() {
    let sp = spec(&[], Scope::Entity);
    let (t, mut m) = hier(5, 4, 1.0);
    m.extend(mask_meta());
    let bytes = champion(&t, &m);
    let after = |first: Row| {
        let mind = Mind::new(&sp, &sp, &bytes, 64).unwrap();
        mind.observe(&first).unwrap();
        let r = Row {
            entity: 9,
            ..row(3)
        };
        mind.observe(&r).unwrap();
        bits(&mind, 9)
    };
    // A global kind-A record is not masked: its `b` changes what later entities read.
    let global = |b| Row {
        global: true,
        ..with_choice(1, b)
    };
    assert_ne!(after(global(-2.0)), after(global(3.5)));
    // An entity's kind-A record is masked everywhere, its group tier input included.
    let ent = |b| with_choice(1, b);
    assert_eq!(after(ent(-2.0)), after(ent(3.5)));
}

#[test]
fn act_mask_absent_is_byte_identical_and_bad_values_are_rejected() {
    let sp = spec(&[], Scope::Entity);
    let bytes = champion(&[], &[]);
    let mind = Mind::new(&sp, &sp, &bytes, 64).unwrap();
    let mut reference = Reference::new(&bytes);
    for i in 0..20 {
        let r = row(i);
        mind.observe(&r).unwrap();
        let s = reference.step(r.entity, tenant_id(r.entity), &r);
        let p = mind.p(ALERT, r.entity).unwrap();
        assert_eq!(p.to_bits(), binary_prob(&s.raw[0]).to_bits());
    }
    let bad = [(key::ACT_MASK.to_string(), "choice".to_string())];
    let err = Mind::new(&sp, &sp, &champion(&[], &bad), 8).err().unwrap();
    assert!(err.to_string().contains("act_mask `choice`"), "{err}");
}
