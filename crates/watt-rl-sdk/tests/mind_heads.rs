//! `Mind` head extensions on synthetic champions ([`watt_train_schema::export`] keys):
//! quantile heads, action-conditioned Q + V, calibration temperature and group / global
//! memory. Each is checked against a reference computed here from the same trunk features,
//! plus: absent keys are byte-identical to the plain path, and the hot path stays
//! allocation-free with every extension on.

use std::alloc::System;
use std::collections::HashMap;
use std::fmt::Write as _;

use watt_alloc_count::{assert_installed, count as count_allocs, Counting};
use watt_rl_sdk::event::{Category, Event, EventField, FieldDesc};
use watt_rl_sdk::mind::{tenant_id, Act, Head, Mind};
use watt_rl_sdk::{binary_prob, symexp, ComputeBudget, EventInput, RuntimePolicy, RuntimeState};
use watt_train_schema::export as key;
use watt_train_schema::spec::{ActDef, FieldType, OutcomeDef, ProjectSpec, Scope};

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
            },
            OutcomeDef {
                name: "amount".into(),
                query: "value(a).sum().over(1d)".into(),
                quantiles: levels.to_vec(),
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
    }
}

type Tensor = (String, Vec<usize>, Vec<f32>);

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
    let mut hdr = format!(
        "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"{OBS}\",\"hidden\":\"{H}\",\"layers\":\"1\",\"loops\":\"1\",\"head_names\":\"alert,amount,reply\",\"head_kinds\":\"binary,continuous,discrete\""
    );
    for (k, v) in meta {
        let _ = write!(hdr, ",\"{k}\":\"{v}\"");
    }
    hdr.push('}');
    let mut offset = 0usize;
    for (name, shape, data) in &tensors {
        let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
        let end = offset + data.len() * 4;
        let _ = write!(
            hdr,
            ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
            dims.join(",")
        );
        offset = end;
    }
    hdr.push('}');
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(hdr.as_bytes());
    for (_, _, data) in &tensors {
        for v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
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
        let (policy, _) = RuntimePolicy::from_bytes_verified(bytes, 0, OBS, false).unwrap();
        Self {
            policy,
            states: HashMap::new(),
        }
    }

    fn step(&mut self, key: u64, tenant: u32, r: &Row) -> Step {
        let fresh = self.policy.new_state(1);
        let (state, last) = self.states.entry(key).or_insert((fresh, r.ts));
        let dt_s = (r.ts - *last).max(0) as f32 / 1000.0;
        *last = r.ts;
        let ev = EventInput {
            stream_id: r.kind.index(),
            tenant_id: tenant,
            dt_s,
            emb_i8: None,
        };
        let mut scratch = vec![0.0f32; 8];
        let mut raw = Vec::new();
        self.policy
            .step_event(
                &r.x,
                &ev,
                state,
                ComputeBudget::default(),
                &mut scratch,
                |_, o| {
                    raw.push(o.to_vec());
                },
            )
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
    let mind = Mind::new(&spec(&LEVELS, Scope::Group), &bytes, 64).unwrap();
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
        let mind = Mind::new(&spec(&LEVELS, Scope::Entity), &bytes, 64).unwrap();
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
    assert!(Mind::new(&spec(&[0.2, 0.5, 0.8], Scope::Entity), &bytes, 8).is_err());
    assert!(Mind::new(&spec(&[], Scope::Entity), &bytes, 8).is_err());
}

#[test]
fn q_and_v_heads_match_the_reference() {
    for with_v in [true, false] {
        let extra = q_tensors(with_v);
        let bytes = champion(&extra, &[]);
        let mind = Mind::new(&spec(&[], Scope::Entity), &bytes, 64).unwrap();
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
    assert!(Mind::new(&spec(&[], Scope::Entity), &champion(&bad, &[]), 8).is_err());
}

#[test]
fn temperature_one_equals_none_and_scales_logits() {
    let temp = |t: f32| {
        vec![
            (key::temperature(0), vec![1], vec![t]),
            (key::temperature(2), vec![1], vec![t]),
        ]
    };
    let plain = Mind::new(&spec(&[], Scope::Entity), &champion(&[], &[]), 64).unwrap();
    let one = Mind::new(&spec(&[], Scope::Entity), &champion(&temp(1.0), &[]), 64).unwrap();
    let bytes = champion(&temp(2.5), &[]);
    let hot = Mind::new(&spec(&[], Scope::Entity), &bytes, 64).unwrap();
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
    assert!(Mind::new(&spec(&[], Scope::Entity), &champion(&bad, &[]), 8).is_err());
    let zero = temp(0.0);
    assert!(Mind::new(&spec(&[], Scope::Entity), &champion(&zero, &[]), 8).is_err());
}

#[test]
fn group_and_global_state_are_shared_within_and_isolated_across() {
    let scope_meta = |s: &str| vec![(key::scope(2), s.to_string())];
    // The export's scope must equal the spec's.
    let bytes = champion(&[], &scope_meta("group"));
    assert!(Mind::new(&spec(&[], Scope::Entity), &bytes, 64).is_err());

    // Group: entities 0..5, groups 100/101 by event parity; reply reads the group's state.
    let mind = Mind::new(&spec(&[], Scope::Group), &bytes, 64).unwrap();
    let mut reference = Reference::new(&bytes);
    let mut out = [0.0f32; CHOICES];
    let mut other = [0.0f32; CHOICES];
    for i in 0..40 {
        let r = row(i);
        mind.observe(&r).unwrap();
        let own = reference.step(r.entity, tenant_id(r.entity), &r);
        let g = r.group.unwrap();
        let grp = reference.step((1 << 40) | g, tenant_id(g), &r);
        // Entity-scoped heads read the entity's own state.
        assert!(close(
            mind.p(ALERT, r.entity).unwrap(),
            binary_prob(&own.raw[0])
        ));
        // The act reads the group's state: every member of the group sees the same scores.
        mind.choose(REPLY, r.entity, &mut out).unwrap();
        for (a, b) in out.iter().zip(&grp.raw[2]) {
            assert!(close(*a, *b), "group scores {out:?} vs {:?}", grp.raw[2]);
        }
        for e in 0..5u64 {
            if e != r.entity && i >= 10 {
                // Entity e's last event was in group (e + k·5) % 2 + 100; same group → same.
                mind.choose(REPLY, e, &mut other).unwrap();
                let eg = (i - (i - e as i64).rem_euclid(5)) as u64 % 2 + 100;
                assert_eq!(out == other, eg == g, "entity {e} at event {i}");
            }
        }
    }

    // Global: only `observe_global` moves the global state; every entity reads it.
    let bytes = champion(&[], &scope_meta("global"));
    let mind = Mind::new(&spec(&[], Scope::Global), &bytes, 64).unwrap();
    let mut reference = Reference::new(&bytes);
    for i in 0..5 {
        mind.observe(&row(i)).unwrap();
    }
    assert!(
        mind.choose(REPLY, 0, &mut out).is_none(),
        "no global event yet"
    );
    let mut last = Vec::new();
    for i in 0..30 {
        let r = row(i);
        if i % 4 == 0 {
            mind.observe_global(&r).unwrap();
            last = reference.step(u64::MAX, 0, &r).raw[2].clone();
        } else {
            mind.observe(&r).unwrap();
        }
        for e in 0..5u64 {
            mind.choose(REPLY, e, &mut out).unwrap();
            for (a, b) in out.iter().zip(&last) {
                assert!(close(*a, *b), "global scores");
            }
        }
    }
    // Without a global-scoped head, observe_global is a no-op.
    let plain = Mind::new(&spec(&[], Scope::Entity), &champion(&[], &[]), 8).unwrap();
    plain.observe_global(&row(0)).unwrap();
    assert!(plain.p(ALERT, 0).is_none());
}

#[test]
fn hot_path_with_every_extension_does_not_allocate() {
    assert_installed();
    let mut extra = q_tensors(true);
    extra.push((key::temperature(0), vec![1], vec![1.7]));
    extra.push((key::temperature(2), vec![1], vec![0.8]));
    let mut meta = quantile_meta(key::MONOTONE_CUMSOFTPLUS);
    meta.push((key::scope(2), "group".into()));
    let mind = Mind::new(&spec(&LEVELS, Scope::Group), &champion(&extra, &meta), 1024).unwrap();
    for i in 0..200 {
        mind.observe(&row(i)).unwrap();
    }
    let mut out = [0.0f32; CHOICES];
    let mut qs = [0.0f32; 3];
    let mut i = 200;
    let ((), allocs) = count_allocs(|| {
        for _ in 0..2000 {
            let r = row(i);
            mind.observe(&r).unwrap();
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
