//! Zero-alloc integration tests for Bitter-Lesson Levers 3, 4, and 5B:
//! - Lever 5B: `Mind::with_adaptive_loops` early halting + bit-identical fallback (`0` allocs)
//! - Lever 3: `EnsembleMind` UCB / Thompson / LCB + exact logged propensities (`0` allocs)
//! - Lever 4: `Mind::plan` / `EnsembleMind::plan_lcb` with `jepa.dyn.{k}.*` + graceful fallback (`0` allocs)

use std::alloc::System;
use std::fmt::Write as _;

use watt_alloc_count::{assert_installed, count, Counting};
use watt_rl_sdk::event::{Event, FieldDesc};
use watt_rl_sdk::schema::export as key;
use watt_rl_sdk::schema::spec::{
    ActDef, EventSchema, FieldSpec, FieldType, OutcomeDef, ProjectSpec, Scope,
};
use watt_rl_sdk::{EnsembleMind, ExploreStrategy, Mind, Rng};

fn encode_safetensors(mut hdr: String, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
    hdr.push('}');
    let mut off = 0usize;
    let mut data = Vec::new();
    for (name, shape, vals) in tensors {
        let bytes = vals.len() * 4;
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        let _ = write!(
            hdr,
            ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{off},{}]}}",
            sh.join(","),
            off + bytes
        );
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        off += bytes;
    }
    hdr.push('}');
    let hb = hdr.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(hb);
    out.extend_from_slice(&data);
    out
}

#[global_allocator]
static ALLOC: Counting<System> = Counting(System);

struct Row {
    entity: u64,
    ts_ms: i64,
    x: f32,
}

impl Event for Row {
    const KINDS: &'static [&'static str] = &["Tick"];
    const FIELDS: &'static [FieldDesc] = &[FieldDesc {
        name: "x",
        ty: FieldType::Number,
        width: 1,
        variants: || &[],
        target: false,
    }];
    const OBS_DIM: usize = 1;
    fn entity(&self) -> u64 {
        self.entity
    }
    fn ts_ms(&self) -> i64 {
        self.ts_ms
    }
    fn kind(&self) -> u16 {
        0
    }
    fn encode(&self, out: &mut [f32]) {
        out[0] = self.x;
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        None
    }
}

fn test_spec() -> ProjectSpec {
    let events = EventSchema {
        kinds: vec!["Tick".into()],
        fields: vec![FieldSpec {
            name: "x".into(),
            ty: FieldType::Number,
            slot: 0,
            width: 1,
            variants: vec![],
            target_only: None,
        }],
        obs_dim: 1,
        emb_dim: 0,
        emb_model: None,
        schema_hash: "0000000000000001".into(),
        ref_slots: vec![],
    };
    ProjectSpec {
        schema: 1,
        project: "toy".into(),
        model: "M".into(),
        events,
        outcomes: vec![OutcomeDef {
            name: "win".into(),
            query: "occurs(Tick).within(1h)".into(),
            scope: None,
            quantiles: vec![],
            live: None,
        }],
        acts: vec![ActDef {
            name: "act".into(),
            kind: "Tick".into(),
            field: "x".into(),
            choices: vec!["a0".into(), "a1".into(), "a2".into()],
            factors: vec![],
            reward: "value(x).sum().within(1h)".into(),
            scope: Scope::Entity,
            propensity: None,
        }],
        ranks: vec![],
        simulator: None,
        latency_us: None,
        rows: None,
        explore_eps: None,
    }
}

struct DynWeights {
    dyn_h: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    rew_w: Vec<f32>,
    rew_b: f32,
    gamma: f32,
}

#[allow(clippy::too_many_arguments)]
fn build_checkpoint(
    spec: &ProjectSpec,
    loops: u8,
    q_bias: [f32; 3],
    v_weight: [f32; 4],
    v_bias: f32,
    outcome_bias: f32,
    dyn_w: Option<&DynWeights>,
) -> Vec<u8> {
    const HID: usize = 4;
    let input = spec.input_schema();
    // head 0 = outcome "win" (width 2), head 1 = act "act" (width 3)
    let mut tensors = vec![
        ("enc.weight".into(), vec![1, HID], vec![0.5, -0.3, 0.2, 0.4]),
        ("enc.bias".into(), vec![HID], vec![0.1, 0.2, -0.1, 0.3]),
        (
            "layers.0.mingru.weight".into(),
            vec![HID, 3 * HID],
            vec![0.15; HID * 3 * HID],
        ),
        (
            "layers.0.mingru.bias".into(),
            vec![3 * HID],
            vec![0.05; 3 * HID],
        ),
        (key::actor_weight(0), vec![HID, 2], vec![0.0; HID * 2]),
        (key::actor_bias(0), vec![2], vec![0.0, outcome_bias]),
        (key::actor_weight(1), vec![HID, 3], vec![0.0; HID * 3]),
        (key::actor_bias(1), vec![3], vec![0.1, 0.2, 0.0]),
        (key::q_weight(1), vec![HID, 3], vec![0.0; HID * 3]),
        (key::q_bias(1), vec![3], q_bias.to_vec()),
        (key::v_weight(1), vec![HID, 1], v_weight.to_vec()),
        (key::v_bias(1), vec![1], vec![v_bias]),
    ];
    let mut extra = String::new();
    if let Some(d) = dyn_w {
        tensors.push((key::jepa_dyn_w1(1), vec![d.dyn_h, HID + 3], d.w1.clone()));
        tensors.push((key::jepa_dyn_b1(1), vec![d.dyn_h], d.b1.clone()));
        tensors.push((key::jepa_dyn_w2(1), vec![HID, d.dyn_h], d.w2.clone()));
        tensors.push((key::jepa_dyn_b2(1), vec![HID], d.b2.clone()));
        tensors.push((key::jepa_dyn_rew_w(1), vec![1, d.dyn_h], d.rew_w.clone()));
        tensors.push((key::jepa_dyn_rew_b(1), vec![1], vec![d.rew_b]));
        extra = format!(",\"{}\":\"{}\"", key::JEPA_GAMMA, d.gamma);
    }
    let schema_esc = input.to_json().replace('\\', "\\\\").replace('"', "\\\"");
    let hdr = format!(
        "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"1\",\"hidden\":\"{HID}\",\
         \"layers\":\"1\",\"loops\":\"{loops}\",\"head_names\":\"win,act\",\
         \"head_kinds\":\"binary,discrete\",\"{}\":\"{schema_esc}\"{extra}",
        key::INPUT_SCHEMA
    );
    encode_safetensors(hdr, &tensors)
}

#[test]
fn adaptive_loops_halts_early_and_is_zero_alloc() {
    assert_installed();
    let spec = test_spec();
    let ckpt = build_checkpoint(&spec, 4, [1.0, 0.5, 0.0], [0.0; 4], 0.0, 0.2, None);

    let fixed = Mind::new(&spec, &ckpt, 16).unwrap();
    let tight = Mind::new(&spec, &ckpt, 16)
        .unwrap()
        .with_adaptive_loops(2, 4, 1e-9);
    let early = Mind::new(&spec, &ckpt, 16)
        .unwrap()
        .with_adaptive_loops(1, 4, 10.0);

    let act_f = fixed.act("act").unwrap();
    let act_t = tight.act("act").unwrap();

    // Warm up shard slots once.
    let warm = Row {
        entity: 7,
        ts_ms: 1_000,
        x: 1.0,
    };
    fixed.observe(&warm).unwrap();
    tight.observe(&warm).unwrap();
    early.observe(&warm).unwrap();
    assert_eq!(fixed.last_loops(), 4);
    assert_eq!(tight.last_loops(), 4);
    assert_eq!(early.last_loops(), 2);

    // Tight threshold matches fixed loops=4 bit-for-bit and allocates 0 bytes.
    for i in 1..64i64 {
        let r = Row {
            entity: 7,
            ts_ms: 1_000 + i * 100,
            x: (i as f32) * 0.1,
        };
        let (r1, a1) = count(|| fixed.observe(&r));
        let (r2, a2) = count(|| tight.observe(&r));
        let (r3, a3) = count(|| early.observe(&r));
        r1.unwrap();
        r2.unwrap();
        r3.unwrap();
        assert_eq!((a1, a2, a3), (0, 0, 0), "adaptive observe must be 0-alloc");
        assert_eq!(early.last_loops(), 2);
        let (mut s1, mut s2) = ([0.0f32; 3], [0.0f32; 3]);
        assert_eq!(
            fixed.choose(act_f, 7, &mut s1),
            tight.choose(act_t, 7, &mut s2)
        );
        assert_eq!(s1, s2);
    }

    // Disabling adaptive halting restores fixed checkpoint loops.
    early.set_adaptive_loops(0, 0, 0.0);
    early
        .observe(&Row {
            entity: 7,
            ts_ms: 99_000,
            x: 0.5,
        })
        .unwrap();
    assert_eq!(early.last_loops(), 4);
}

#[test]
fn ensemble_mind_ucb_thompson_lcb_propensities_and_zero_alloc() {
    assert_installed();
    let spec = test_spec();
    // 3 members:
    //   action 0: Q = [2.0, 2.0, 2.0] -> mean=2.0, std=0.0  (safe)
    //   action 1: Q = [0.0, 0.0, 5.4] -> mean=1.8, std=2.5456 (uncertain!)
    //   action 2: Q = [-1.0, -1.0, -1.0] -> mean=-1.0, std=0.0
    // Member argmaxes: m0 -> 0, m1 -> 0, m2 -> 1.
    let c0 = build_checkpoint(&spec, 1, [2.0, 0.0, -1.0], [0.0; 4], 0.0, 0.0, None);
    let c1 = build_checkpoint(&spec, 1, [2.0, 0.0, -1.0], [0.0; 4], 0.0, 1.0, None);
    let c2 = build_checkpoint(&spec, 1, [2.0, 5.4, -1.0], [0.0; 4], 0.0, -1.0, None);

    let ens = EnsembleMind::new(&spec, &[&c0, &c1, &c2], 16).unwrap();
    let head = ens.head("win").unwrap();
    let act = ens.act("act").unwrap();

    // Warm up entity 42.
    ens.observe(&Row {
        entity: 42,
        ts_ms: 1_000,
        x: 1.0,
    })
    .unwrap();

    // Zero-alloc observe, score, q_stats, choose_lcb, decide(Lcb/Ucb/Thompson).
    let (res, a_obs) = count(|| {
        ens.observe(&Row {
            entity: 42,
            ts_ms: 2_000,
            x: 1.5,
        })
    });
    res.unwrap();
    assert_eq!(a_obs, 0);

    let (sc, a_sc) = count(|| ens.score(head, 42));
    assert_eq!(a_sc, 0);
    let (p_mean, p_std) = sc.unwrap();
    assert!((p_mean - 0.5).abs() < 1e-4, "p_mean={p_mean}");
    assert!(p_std > 0.15, "p_std={p_std}");

    let (mut means, mut stds) = ([0.0f32; 3], [0.0f32; 3]);
    let (qn, a_q) = count(|| ens.q_stats(act, 42, &mut means, &mut stds));
    assert_eq!(a_q, 0);
    assert_eq!(qn, Some(3));
    assert!((means[0] - 2.0).abs() < 1e-5 && stds[0].abs() < 1e-5);
    assert!((means[1] - 1.8).abs() < 1e-4 && (stds[1] - 2.545_584_4).abs() < 1e-3);

    // LCB (beta=1.0) strongly prefers safe action 0.
    let mut lcb_scores = [0.0f32; 3];
    let (lcb_pick, a_lcb) = count(|| ens.choose_lcb(act, 42, 1.0, &mut lcb_scores));
    assert_eq!(a_lcb, 0);
    assert_eq!(lcb_pick, Some(0));
    assert!(lcb_scores[0] > lcb_scores[1]);

    // UCB (beta=1.0, eps=0.0) picks uncertain action 1 (1.8 + 2.5456 = 4.3456 > 2.0).
    let mut rng = Rng::from_seed(12345);
    let mut ucb_scores = [0.0f32; 3];
    let (ucb_dec, a_ucb) = count(|| {
        ens.decide(
            act,
            42,
            ExploreStrategy::Ucb {
                beta: 1.0,
                eps: 0.0,
            },
            &mut rng,
            &mut ucb_scores,
        )
    });
    assert_eq!(a_ucb, 0);
    let ucb_dec = ucb_dec.unwrap();
    assert_eq!(ucb_dec.index, 1);
    assert!((ucb_dec.propensity - 1.0).abs() < 1e-12);

    // Thompson (eps=0.15): exact analytical propensities:
    //   P(0) = 0.85 * (2/3) + 0.15 / 3 = 0.616667
    //   P(1) = 0.85 * (1/3) + 0.15 / 3 = 0.333333
    //   P(2) = 0.85 * (0/3) + 0.15 / 3 = 0.050000
    let mut counts = [0u64; 3];
    let mut out = [0.0f32; 3];
    for _ in 0..12_000 {
        let (d, allocs) = count(|| {
            ens.decide(
                act,
                42,
                ExploreStrategy::Thompson { eps: 0.15 },
                &mut rng,
                &mut out,
            )
        });
        assert_eq!(allocs, 0);
        let d = d.unwrap();
        let expected_p = match d.index {
            0 => 0.85 * (2.0 / 3.0) + 0.05,
            1 => 0.85 * (1.0 / 3.0) + 0.05,
            2 => 0.05,
            _ => unreachable!(),
        };
        assert!(
            (d.propensity - expected_p).abs() < 1e-12,
            "idx={} p={} want={expected_p}",
            d.index,
            d.propensity
        );
        counts[d.index] += 1;
    }
    let f0 = counts[0] as f64 / 12_000.0;
    let f1 = counts[1] as f64 / 12_000.0;
    let f2 = counts[2] as f64 / 12_000.0;
    assert!((f0 - 0.6167).abs() < 0.02, "f0={f0}");
    assert!((f1 - 0.3333).abs() < 0.02, "f1={f1}");
    assert!((f2 - 0.0500).abs() < 0.01, "f2={f2}");
}

#[test]
fn jepa_latent_dynamics_plan_and_ensemble_plan_lcb_zero_alloc() {
    assert_installed();
    let spec = test_spec();
    // Dynamics: dyn_h = 2, in_dim = H(4) + A(3) = 7.
    // Action 1 activates neuron 0 strongly (rew = +5.0, pushes h_next[0] high where V = +4.0).
    // Action 0 has higher 1-step Q (3.0 vs 1.0), so depth=1 picks 0, depth>=2 picks 1!
    let make_dyn = |a2_rew: f32| DynWeights {
        dyn_h: 2,
        // row 0 triggered by action 1 (col 4+1=5); row 1 triggered by action 2 (col 4+2=6)
        w1: vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, // neuron 0: action 1
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, // neuron 1: action 2
        ],
        b1: vec![-1.0, -1.0],
        w2: vec![
            2.0, 0.0, // h[0] boosted by neuron 0
            0.0, 2.0, // h[1] boosted by neuron 1
            0.0, 0.0, // h[2]
            0.0, 0.0, // h[3]
        ],
        b2: vec![0.0; 4],
        rew_w: vec![1.5, a2_rew],
        rew_b: 0.0,
        gamma: 0.9,
    };

    let d_true = make_dyn(0.1);
    let d_halluc = make_dyn(12.0); // Member 2 hallucinates huge reward for action 2!

    let ckpt_no_dyn = build_checkpoint(
        &spec,
        1,
        [3.0, 1.0, 0.5],
        [2.0, 0.0, 0.0, 0.0],
        0.0,
        0.0,
        None,
    );
    let c0 = build_checkpoint(
        &spec,
        1,
        [3.0, 1.0, 0.5],
        [2.0, 0.0, 0.0, 0.0],
        0.0,
        0.0,
        Some(&d_true),
    );
    let c1 = build_checkpoint(
        &spec,
        1,
        [3.0, 1.0, 0.5],
        [2.0, 0.0, 0.0, 0.0],
        0.0,
        0.0,
        Some(&d_true),
    );
    let c2 = build_checkpoint(
        &spec,
        1,
        [3.0, 1.0, 0.5],
        [2.0, 0.0, 0.0, 0.0],
        0.0,
        0.0,
        Some(&d_halluc),
    );

    // Graceful fallback when jepa.dyn.* absent.
    let plain = Mind::new(&spec, &ckpt_no_dyn, 16).unwrap();
    let act_p = plain.act("act").unwrap();
    assert!(!plain.has_dynamics(act_p));
    plain
        .observe(&Row {
            entity: 1,
            ts_ms: 1_000,
            x: 0.5,
        })
        .unwrap();
    let mut out = [0.0f32; 3];
    let (pick_fb, a_fb) = count(|| plain.plan(act_p, 1, 3, 2, &mut out));
    assert_eq!(a_fb, 0);
    assert_eq!(pick_fb, Some(0));
    assert!((out[0] - 3.0).abs() < 1e-5 && (out[1] - 1.0).abs() < 1e-5);

    // With jepa.dyn.*: depth=1 uses 1-step Q (picks 0); depth=3 rolls out dynamics (picks 1), 0 allocs!
    let m0 = Mind::new(&spec, &c0, 16).unwrap();
    let act0 = m0.act("act").unwrap();
    assert!(m0.has_dynamics(act0));
    m0.observe(&Row {
        entity: 1,
        ts_ms: 1_000,
        x: 0.5,
    })
    .unwrap();
    let (p1, a1) = count(|| m0.plan(act0, 1, 1, 2, &mut out));
    assert_eq!(a1, 0);
    assert_eq!(p1, Some(0));
    let (p3, a3) = count(|| m0.plan(act0, 1, 3, 2, &mut out));
    assert_eq!(a3, 0);
    assert_eq!(p3, Some(1), "3-step rollout should pick action 1: {out:?}");
    assert!(out[1] > out[0] + 2.0, "out={out:?}");

    // EnsembleMind::plan_lcb suppresses single-member dynamics hallucination on action 2 (0 allocs!).
    let ens = EnsembleMind::new(&spec, &[&c0, &c1, &c2], 16).unwrap();
    let act_e = ens.act("act").unwrap();
    ens.observe(&Row {
        entity: 1,
        ts_ms: 1_000,
        x: 0.5,
    })
    .unwrap();
    let mut opt_out = [0.0f32; 3];
    let mut lcb_out = [0.0f32; 3];
    // beta=0 (mean only) gets fooled by member 2's hallucination on action 2:
    let (pick_mean, a_m) = count(|| ens.plan_lcb(act_e, 1, 3, 2, 0.0, &mut opt_out));
    // beta=1.5 (LCB) penalizes member 2's huge std and safely picks action 1:
    let (pick_lcb, a_l) = count(|| ens.plan_lcb(act_e, 1, 3, 2, 1.5, &mut lcb_out));
    assert_eq!((a_m, a_l), (0, 0), "EnsembleMind::plan_lcb must be 0-alloc");
    assert_eq!(
        pick_mean,
        Some(2),
        "mean fooled by hallucination: {opt_out:?}"
    );
    assert_eq!(
        pick_lcb,
        Some(1),
        "LCB suppresses hallucination: {lcb_out:?}"
    );
}
