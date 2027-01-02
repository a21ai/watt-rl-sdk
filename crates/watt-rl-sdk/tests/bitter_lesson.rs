//! Zero-alloc integration tests for ONE unified `Mind` across Bitter-Lesson Levers 3, 4, and 5B:
//! - Lever 5B: `Mind::with_adaptive_loops` early halting + bit-identical fallback (`0` allocs)
//! - Lever 3: `Mind::new_ensemble` + `with_uncertainty_beta` / `with_thompson` + exact propensities (`0` allocs)
//! - Lever 4: `Mind::with_planning` (`jepa.dyn.{k}.*`) for `K = 1` & `K = 3` LCB + graceful `pi` fallback (`0` allocs)

use std::alloc::System;
use std::fmt::Write as _;

use watt_alloc_count::{assert_installed, count, Counting};
use watt_rl_sdk::event::{Event, FieldDesc};
use watt_rl_sdk::schema::export as key;
use watt_rl_sdk::schema::spec::{
    ActDef, EventSchema, FieldSpec, FieldType, OutcomeDef, ProjectSpec, Scope,
};
use watt_rl_sdk::{pack_ensemble, unpack_ensemble, Mind, PolicyError, Rng, GLOBAL_ENTITY_ID};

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
        target_only_kinds: vec![],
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
            critical: None,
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
            critical: None,
            counterfactual_rewards: Vec::new(),
            ensemble_beta: None,
        }],
        ranks: vec![],
        simulator: None,
        latency_us: None,
        rows: None,
        explore_eps: None,
        ensemble_k: None,
        ensemble_beta: None,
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
        (key::actor_bias(1), vec![3], vec![0.2, 0.1, 0.0]),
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
fn unified_mind_ensemble_ucb_thompson_lcb_propensities_and_zero_alloc() {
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

    let mind = Mind::new_members(&spec, &[&c0, &c1, &c2], 16).unwrap();
    assert_eq!(mind.members(), 3);
    assert!(mind.member(0).is_some() && mind.member(2).is_some() && mind.member(3).is_none());
    let head = mind.head("win").unwrap();
    let act = mind.act("act").unwrap();

    // Warm up entity 42.
    mind.observe(&Row {
        entity: 42,
        ts_ms: 1_000,
        x: 1.0,
    })
    .unwrap();

    // Zero-alloc observe, p, score, choose (LCB/mean/UCB), decide (UCB/Thompson).
    let (res, a_obs) = count(|| {
        mind.observe(&Row {
            entity: 42,
            ts_ms: 2_000,
            x: 1.5,
        })
    });
    res.unwrap();
    assert_eq!(a_obs, 0);

    let (p_val, a_p) = count(|| mind.p(head, 42));
    let (sc, a_sc) = count(|| mind.score(head, 42));
    assert_eq!((a_p, a_sc), (0, 0));
    let (p_mean, p_std) = sc.unwrap();
    assert!((p_val.unwrap() - p_mean).abs() < 1e-6);
    assert!((p_mean - 0.5).abs() < 1e-4, "p_mean={p_mean}");
    assert!(p_std > 0.15, "p_std={p_std}");

    // LCB (beta = +1.0) strongly prefers safe action 0.
    mind.set_uncertainty_beta(1.0);
    let mut lcb_scores = [0.0f32; 3];
    let (lcb_pick, a_lcb) = count(|| mind.choose(act, 42, &mut lcb_scores));
    assert_eq!(a_lcb, 0);
    assert_eq!(lcb_pick, Some(0));
    assert!((lcb_scores[0] - 2.0).abs() < 1e-4);
    assert!(lcb_scores[0] > lcb_scores[1]);

    // UCB (beta = -1.0, eps = 0.0) picks uncertain action 1 (1.8 + 2.5456 = 4.3456 > 2.0).
    mind.set_uncertainty_beta(-1.0);
    let mut rng = Rng::from_seed(12345);
    let mut ucb_scores = [0.0f32; 3];
    let (ucb_dec, a_ucb) = count(|| mind.decide(act, 42, 0.0, &mut rng, &mut ucb_scores));
    assert_eq!(a_ucb, 0);
    let ucb_dec = ucb_dec.unwrap();
    assert_eq!(ucb_dec.index, 1);
    assert!((ucb_dec.propensity - 1.0).abs() < 1e-12);
    assert!((ucb_scores[1] - (1.8 + 2.545_584_4)).abs() < 1e-3);

    // Thompson (eps = 0.15): exact analytical propensities:
    //   P(0) = 0.85 * (2/3) + 0.15 / 3 = 0.616667
    //   P(1) = 0.85 * (1/3) + 0.15 / 3 = 0.333333
    //   P(2) = 0.85 * (0/3) + 0.15 / 3 = 0.050000
    mind.set_thompson(true);
    let mut counts = [0u64; 3];
    let mut out = [0.0f32; 3];
    for _ in 0..12_000 {
        let (d, allocs) = count(|| mind.decide(act, 42, 0.15, &mut rng, &mut out));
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
fn jepa_latent_dynamics_planning_k1_and_ensemble_lcb_zero_alloc() {
    assert_installed();
    let spec = test_spec();
    // Dynamics: dyn_h = 2, in_dim = H(4) + A(3) = 7.
    // Action 1 activates neuron 0 strongly (rew = +5.0, pushes h_next[0] high where V = +4.0).
    // Without planning, pi logits [0.2, 0.1, 0.0] pick action 0; with planning (depth=3), picks 1!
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

    // Graceful fallback to `pi` logits (never raw Q!) when jepa.dyn.* is absent on K=1.
    let plain = Mind::new(&spec, &ckpt_no_dyn, 16)
        .unwrap()
        .with_planning(3, 2);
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
    let (pick_fb, a_fb) = count(|| plain.choose(act_p, 1, &mut out));
    assert_eq!(a_fb, 0);
    assert_eq!(pick_fb, Some(0));
    assert!((out[0] - 0.2).abs() < 1e-5 && (out[1] - 0.1).abs() < 1e-5);

    // With jepa.dyn.* on K=1: depth=0 uses pi (picks 0); depth=3 rolls out dynamics (picks 1), 0 allocs!
    let m0 = Mind::new(&spec, &c0, 16).unwrap();
    let act0 = m0.act("act").unwrap();
    assert!(m0.has_dynamics(act0));
    m0.observe(&Row {
        entity: 1,
        ts_ms: 1_000,
        x: 0.5,
    })
    .unwrap();
    let (p1, a1) = count(|| m0.choose(act0, 1, &mut out));
    assert_eq!(a1, 0);
    assert_eq!(p1, Some(0));
    m0.set_planning(3, 2);
    let (p3, a3) = count(|| m0.choose(act0, 1, &mut out));
    assert_eq!(a3, 0);
    assert_eq!(p3, Some(1), "3-step rollout should pick action 1: {out:?}");
    assert!(out[1] > out[0] + 2.0, "out={out:?}");

    // Unified Mind ensemble + planning + LCB suppresses single-member dynamics hallucination (0 allocs!).
    let ens = Mind::new_members(&spec, &[&c0, &c1, &c2], 16)
        .unwrap()
        .with_planning(3, 2);
    let act_e = ens.act("act").unwrap();
    assert!(ens.has_dynamics(act_e));
    ens.observe(&Row {
        entity: 1,
        ts_ms: 1_000,
        x: 0.5,
    })
    .unwrap();
    let mut opt_out = [0.0f32; 3];
    let mut lcb_out = [0.0f32; 3];
    // beta=0 (default mean) gets fooled by member 2's hallucination on action 2:
    let (pick_mean, a_m) = count(|| ens.choose(act_e, 1, &mut opt_out));
    // beta=1.5 (LCB) penalizes member 2's huge std and safely picks action 1:
    ens.set_uncertainty_beta(1.5);
    let (pick_lcb, a_l) = count(|| ens.choose(act_e, 1, &mut lcb_out));
    assert_eq!(
        (a_m, a_l),
        (0, 0),
        "ensemble planning choose must be 0-alloc"
    );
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

#[test]
fn wtens01_bundle_hot_reload_reset_all_and_parity_probe() {
    assert_installed();
    let spec = test_spec();
    let c0 = build_checkpoint(&spec, 1, [2.0, 0.0, -1.0], [0.0; 4], 0.0, 0.0, None);
    let c1 = build_checkpoint(&spec, 1, [2.0, 0.0, -1.0], [0.0; 4], 0.0, 1.0, None);
    let c2 = build_checkpoint(&spec, 1, [2.0, 5.4, -1.0], [0.0; 4], 0.0, -1.0, None);

    // 1. WTENS01 bundle opens transparently via Mind::new AND hot-reloads K=1 -> K=3 -> K=1!
    let bundle = pack_ensemble(&[&c0, &c1, &c2]).unwrap();
    assert_eq!(unpack_ensemble(&bundle).unwrap().len(), 3);
    let from_bundle = Mind::new(&spec, &bundle, 16).unwrap();
    assert_eq!(from_bundle.members(), 3);
    let head = from_bundle.head("win").unwrap();
    from_bundle
        .observe(&Row {
            entity: 9,
            ts_ms: 1_000,
            x: 1.0,
        })
        .unwrap();
    let (m_b, s_b) = from_bundle.score(head, 9).unwrap();
    assert!((m_b - 0.5).abs() < 1e-4 && s_b > 0.15);

    // Live Mind starts at K=1, hot-reloads WTENS01 K=3 bundle with zero client changes.
    let live = Mind::new(&spec, &c0, 16).unwrap();
    assert_eq!(live.members(), 1);
    let h_live = live.head("win").unwrap();
    live.observe(&Row {
        entity: 9,
        ts_ms: 1_000,
        x: 1.0,
    })
    .unwrap();
    assert!(live.p(h_live, 9).is_some());
    live.install(&bundle).unwrap();
    assert_eq!(live.members(), 3);
    // Reload hygiene: stale pre-reload shard cache MUST NOT be served before next observe!
    assert_eq!(live.p(h_live, 9), None);
    live.observe(&Row {
        entity: 9,
        ts_ms: 1_000,
        x: 1.0,
    })
    .unwrap();
    let (m_l, s_l) = live.score(h_live, 9).unwrap();
    assert!((m_l - m_b).abs() < 1e-6 && (s_l - s_b).abs() < 1e-6);

    // Mind::reset_all is 0-alloc once shards are warm and clears all shards & peers cleanly.
    live.reset_all();
    assert_eq!(live.p(h_live, 9), None);
    live.observe(&Row {
        entity: 9,
        ts_ms: 1_000,
        x: 1.0,
    })
    .unwrap();
    assert!(live.p(h_live, 9).is_some());
    let (_, allocs_reset) = count(|| live.reset_all());
    assert_eq!(allocs_reset, 0, "Mind::reset_all must be 0-alloc once warm");
    assert_eq!(live.p(h_live, 9), None);

    // Hot-reload back to K=1 seamlessly.
    live.install(&c1).unwrap();
    assert_eq!(live.members(), 1);
    assert_eq!(live.p(h_live, 9), None);
    live.observe(&Row {
        entity: 9,
        ts_ms: 2_000,
        x: 1.0,
    })
    .unwrap();
    let (m1, s1) = live.score(h_live, 9).unwrap();
    assert!(m1 > 0.7 && s1 == 0.0, "m1={m1} s1={s1}");

    // 2. Golden parity_probe self-check: passes on exact outputs, rejects tampered outputs.
    let (pol, _) = watt_rl_sdk::RuntimePolicy::from_bytes(&c0, 0).unwrap();
    let mut st = pol.new_state();
    let mut scratch = [0.0f32; 4];
    let mut h0 = [0.0f32; 2];
    let mut h1 = [0.0f32; 3];
    let ev = watt_rl_sdk::EventInput {
        stream_id: 0,
        tenant_id: 7,
        dt_s: 0.0,
        emb_i8: None,
        ref_ctx: None,
    };
    pol.step_event(&[0.5], &ev, &mut st, &mut scratch, |idx, out| {
        if idx == 0 {
            h0.copy_from_slice(out);
        } else {
            h1.copy_from_slice(out);
        }
    })
    .unwrap();

    let with_probe = |bad_bias: f32| -> Vec<u8> {
        let probe = format!(
            "{{\"tol\":0.001,\"steps\":[{{\"obs\":[0.5],\"stream_id\":0,\"tenant_id\":7,\
             \"dt_s\":0.0,\"heads\":[[{},{}],[{},{},{}]]}}]}}",
            h0[0],
            h0[1] + bad_bias,
            h1[0],
            h1[1],
            h1[2]
        );
        let probe_esc = probe.replace('\\', "\\\\").replace('"', "\\\"");
        let input = spec.input_schema();
        let schema_esc = input.to_json().replace('\\', "\\\\").replace('"', "\\\"");
        let tensors = vec![
            ("enc.weight".into(), vec![1, 4], vec![0.5, -0.3, 0.2, 0.4]),
            ("enc.bias".into(), vec![4], vec![0.1, 0.2, -0.1, 0.3]),
            ("layers.0.mingru.weight".into(), vec![4, 12], vec![0.15; 48]),
            ("layers.0.mingru.bias".into(), vec![12], vec![0.05; 12]),
            (key::actor_weight(0), vec![4, 2], vec![0.0; 8]),
            (key::actor_bias(0), vec![2], vec![0.0, 0.0]),
            (key::actor_weight(1), vec![4, 3], vec![0.0; 12]),
            (key::actor_bias(1), vec![3], vec![0.2, 0.1, 0.0]),
        ];
        let hdr = format!(
            "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"1\",\"hidden\":\"4\",\
             \"layers\":\"1\",\"loops\":\"1\",\"head_names\":\"win,act\",\
             \"head_kinds\":\"binary,discrete\",\"{}\":\"{schema_esc}\",\"{}\":\"{probe_esc}\"",
            key::INPUT_SCHEMA,
            key::PARITY_PROBE
        );
        encode_safetensors(hdr, &tensors)
    };

    assert!(Mind::new(&spec, &with_probe(0.0), 16).is_ok());
    let err = Mind::new(&spec, &with_probe(0.05), 16)
        .err()
        .expect("tampered parity_probe must fail");
    assert!(
        matches!(
            err,
            PolicyError::ParityMismatch {
                step: 0,
                head: 0,
                ..
            }
        ),
        "expected ParityMismatch, got {err:?}"
    );
    assert_eq!(GLOBAL_ENTITY_ID, 0);
}

#[test]
fn project_spec_ensemble_beta_auto_wiring_and_k1_k4_wtens01_hotswap() {
    assert_installed();
    let spec = test_spec().ensemble(4, 1.0);
    let c0 = build_checkpoint(&spec, 1, [2.0, 0.0, -1.0], [0.0; 4], 0.0, 0.0, None);
    let c1 = build_checkpoint(&spec, 1, [2.0, 0.0, -1.0], [0.0; 4], 0.0, 1.0, None);
    let c2 = build_checkpoint(&spec, 1, [2.0, 5.4, -1.0], [0.0; 4], 0.0, -1.0, None);
    let c3 = build_checkpoint(&spec, 1, [2.0, 0.0, -1.0], [0.0; 4], 0.0, 0.5, None);
    let bundle_k4 = pack_ensemble(&[&c0, &c1, &c2, &c3]).unwrap();

    // 1. Mind::new & Mind::new_members auto-apply `spec.ensemble_beta`.
    let m_new = Mind::new(&spec, &bundle_k4, 16).unwrap();
    assert_eq!(m_new.members(), 4);
    assert!((m_new.ensemble_beta() - 1.0).abs() < 1e-6);
    let m_mem = Mind::new_members(&spec, &[&c0, &c1, &c2, &c3], 16).unwrap();
    assert_eq!(m_mem.members(), 4);
    assert!((m_mem.ensemble_beta() - 1.0).abs() < 1e-6);

    // 2. Cold-start Mind::from_spec auto-wires `ensemble_beta` and preserves it across
    //    K=0 -> K=1 -> K=4 WTENS01 -> K=1 -> K=4 hot-swaps with 0 hot-path allocs!
    let live = Mind::from_spec(&spec, 16);
    assert_eq!(live.generation(), 0);
    assert!((live.ensemble_beta() - 1.0).abs() < 1e-6);

    // Install K=1 first.
    live.install(&c0).unwrap();
    assert_eq!(live.members(), 1);
    let head = live.head("win").unwrap();
    let act = live.act("act").unwrap();
    live.observe(&Row {
        entity: 77,
        ts_ms: 1_000,
        x: 1.0,
    })
    .unwrap();
    let (m1, s1) = live.score(head, 77).unwrap();
    assert_eq!(s1, 0.0);
    assert!((live.p(head, 77).unwrap() - m1).abs() < 1e-6);

    // Hot-swap K=1 -> K=4 WTENS01.
    live.install(&bundle_k4).unwrap();
    assert_eq!(live.members(), 4);
    assert!((live.ensemble_beta() - 1.0).abs() < 1e-6);
    assert_eq!(live.p(head, 77), None);

    // Warm shard slot, then assert 0 allocs on observe, p, score, choose, decide!
    live.observe(&Row {
        entity: 77,
        ts_ms: 2_000,
        x: 1.0,
    })
    .unwrap();
    let (obs_res, a_obs) = count(|| {
        live.observe(&Row {
            entity: 77,
            ts_ms: 3_000,
            x: 1.0,
        })
    });
    obs_res.unwrap();
    let (sc, a_sc) = count(|| live.score(head, 77));
    let (p_lcb, a_p) = count(|| live.p(head, 77));
    let mut act_scores = [0.0f32; 3];
    let (pick, a_ch) = count(|| live.choose(act, 77, &mut act_scores));
    let mut rng = Rng::from_seed(7);
    let (dec, a_dec) = count(|| live.decide(act, 77, 0.0, &mut rng, &mut act_scores));
    assert_eq!((a_obs, a_sc, a_p, a_ch, a_dec), (0, 0, 0, 0, 0));

    let (mean, std) = sc.unwrap();
    assert!(std > 0.1, "expected nonzero ensemble std, got {std}");
    // P0 #1: Mind::p MUST return calibrated ensemble mean even when ensemble_beta > 0!
    assert!(
        (p_lcb.unwrap() - mean).abs() < 1e-6,
        "p={} must equal calibrated mean={mean} (std={std})",
        p_lcb.unwrap()
    );
    assert_eq!(pick, Some(0));
    assert_eq!(dec.unwrap().index, 0);

    // Hot-swap K=4 -> K=1 -> K=4 seamlessly.
    live.install(&c1).unwrap();
    assert_eq!(live.members(), 1);
    live.install(&bundle_k4).unwrap();
    assert_eq!(live.members(), 4);
    assert!((live.ensemble_beta() - 1.0).abs() < 1e-6);
}

#[test]
fn member_threads_persistent_pool_bit_exact_zero_alloc_k4_and_k8() {
    assert_installed();
    let spec = test_spec().ensemble(8, 0.75);
    let ckpts: Vec<Vec<u8>> = (0..8usize)
        .map(|m| {
            let b = (m as f32 - 3.5) * 0.35;
            let q = [1.5 + 0.1 * m as f32, 0.2 * (m as f32 - 2.0), -0.8];
            build_checkpoint(&spec, 1, q, [0.0; 4], 0.0, b, None)
        })
        .collect();
    let refs4: Vec<&[u8]> = ckpts[..4].iter().map(Vec::as_slice).collect();
    let refs8: Vec<&[u8]> = ckpts.iter().map(Vec::as_slice).collect();
    let b4 = pack_ensemble(&refs4).unwrap();
    let b8 = pack_ensemble(&refs8).unwrap();

    // Build 96 events (> STAGE_CAP = 64) across 16 entities so both single-chunk and multi-chunk
    // dispatches are exercised!
    let wave: Vec<Row> = (0..96u64)
        .map(|i| Row {
            entity: (i % 16) + 1,
            ts_ms: 1_000 + (i as i64) * 500,
            x: ((i % 7) as f32 - 3.0) * 0.4,
        })
        .collect();

    for (k, bundle) in [(4usize, &b4), (8usize, &b8)] {
        let seq = Mind::new(&spec, bundle, 64).unwrap();
        let par = Mind::new(&spec, bundle, 64).unwrap().with_member_threads(4);
        assert_eq!(seq.members(), k);
        assert_eq!(par.members(), k);
        assert_eq!(seq.member_threads(), 1);
        assert_eq!(par.member_threads(), 4);

        let h_seq = seq.head("win").unwrap();
        let h_par = par.head("win").unwrap();
        let a_seq = seq.act("act").unwrap();
        let a_par = par.act("act").unwrap();

        // 1. Single-event observe parity (first 16 events warm every shard + WaveScratch).
        for e in &wave[..16] {
            seq.observe(e).unwrap();
            par.observe(e).unwrap();
        }
        // 2. Multi-chunk observe_wave parity (all 96 events).
        seq.observe_wave(&wave).unwrap();
        par.observe_wave(&wave).unwrap();

        // 3. 0-ULP bit-exact parity across p, score, choose, decide on every entity.
        for ent in 1..=16u64 {
            assert_eq!(
                par.p(h_par, ent).map(f32::to_bits),
                seq.p(h_seq, ent).map(f32::to_bits),
                "K={k} ent={ent} p mismatch"
            );
            let (pm, ps) = par.score(h_par, ent).unwrap();
            let (sm, ss) = seq.score(h_seq, ent).unwrap();
            assert_eq!(
                (pm.to_bits(), ps.to_bits()),
                (sm.to_bits(), ss.to_bits()),
                "K={k} ent={ent} score mismatch"
            );
            let (mut ps_arr, mut ss_arr) = ([0.0f32; 3], [0.0f32; 3]);
            assert_eq!(
                par.choose(a_par, ent, &mut ps_arr),
                seq.choose(a_seq, ent, &mut ss_arr)
            );
            assert_eq!(
                ps_arr.map(f32::to_bits),
                ss_arr.map(f32::to_bits),
                "K={k} ent={ent} choose scores mismatch"
            );
            let (mut pr, mut sr) = (Rng::from_seed(99 + ent), Rng::from_seed(99 + ent));
            let dp = par.decide(a_par, ent, 0.1, &mut pr, &mut ps_arr).unwrap();
            let ds = seq.decide(a_seq, ent, 0.1, &mut sr, &mut ss_arr).unwrap();
            assert_eq!(dp.index, ds.index);
            assert_eq!(dp.propensity.to_bits(), ds.propensity.to_bits());
        }

        // 4. Zero hot-path heap allocations across caller + all persistent workers!
        let single = Row {
            entity: 1,
            ts_ms: 100_000,
            x: 0.75,
        };
        let (r_obs, a_obs) = count(|| par.observe(&single));
        r_obs.unwrap();
        let (r_wave, a_wave) = count(|| par.observe_wave(&wave[..16]));
        r_wave.unwrap();
        let (_, a_p) = count(|| par.p(h_par, 1));
        let (_, a_sc) = count(|| par.score(h_par, 1));
        let mut sc_buf = [0.0f32; 3];
        let (_, a_ch) = count(|| par.choose(a_par, 1, &mut sc_buf));
        let mut rng = Rng::from_seed(7);
        let (_, a_dec) = count(|| par.decide(a_par, 1, 0.0, &mut rng, &mut sc_buf));
        assert_eq!(
            (a_obs, a_wave, a_p, a_sc, a_ch, a_dec),
            (0, 0, 0, 0, 0, 0),
            "K={k} parallel hot path must allocate 0 bytes"
        );

        // 5. Parallel install_with_warmup matches sequential warmup bit-for-bit!
        let seq_w = Mind::from_spec(&spec, 64);
        let par_w = Mind::from_spec(&spec, 64).with_member_threads(4);
        seq_w.install_with_warmup(bundle, &wave[..32]).unwrap();
        par_w.install_with_warmup(bundle, &wave[..32]).unwrap();
        let hw = seq_w.head("win").unwrap();
        let hwp = par_w.head("win").unwrap();
        for ent in 1..=16u64 {
            assert_eq!(
                par_w.p(hwp, ent).map(f32::to_bits),
                seq_w.p(hw, ent).map(f32::to_bits)
            );
        }

        // 6. Runtime toggle back to 1 stops workers cleanly and stays bit-exact.
        par.set_member_threads(1);
        assert_eq!(par.member_threads(), 1);
        par.observe_wave(&wave[..16]).unwrap();
    }
}

/// P0 #1, #2, #3 regression test (`v0.12.6`):
/// 1. `Mind::p` returns calibrated ensemble `mean` even with `ensemble_beta = 2.5` (never LCB).
/// 2. Per-act `ActDef.ensemble_beta` overrides runtime override & `ProjectSpec.ensemble_beta`
///    (`act.ensemble_beta.or(override).or(spec.ensemble_beta).unwrap_or(0.0)`), surviving hot-reload.
/// 3. Finite-only member aggregation across `p`, `score`, `quantiles`, `quantile`, `interval`,
///    `choose`, `decide` ignores a NaN-exploding member (`n_fin >= 1`), and `Mind::quantiles`
///    averages all finite `K` members while preserving sorted monotonicity (`0` allocs).
#[test]
fn ensemble_p0_calibrated_p_per_act_beta_finite_only_and_quantiles() {
    assert_installed();
    let mut spec = test_spec().ensemble(4, 2.5);
    // Add a quantile outcome head (`q_ret`, levels [0.1, 0.5, 0.9]) and a second act (`act_sell`)
    // that overrides `ensemble_beta = 0.0` while `act` inherits `spec.ensemble_beta = 2.5`.
    spec.outcomes.push(OutcomeDef {
        name: "q_ret".into(),
        query: "value(x).sum().within(1h)".into(),
        quantiles: vec![0.1, 0.5, 0.9],
        live: None,
        scope: None,
        critical: None,
    });
    let mut act_sell = spec.acts[0].clone();
    act_sell.name = "act_sell".into();
    act_sell.ensemble_beta = Some(0.0);
    spec.acts.push(act_sell);

    // Helper building a 4-head checkpoint (win, q_ret, act, act_sell).
    // On both acts: action 0 has Q = [2.0, 2.0, 2.0] (mean=2.0, std=0.0);
    // action 1 has Q = [1.0, 1.0, 5.5] (mean=2.5, std=2.1213).
    // - With beta=0.0 (`act_sell`): action 1 wins (2.5 > 2.0)!
    // - With beta=2.5 (`act`): action 0 wins (2.0 > 2.5 - 2.5*2.1213 = -2.80)!
    let make_ckpt = |q_vals: [f32; 3], win_bias: f32, quant_bias: [f32; 3]| -> Vec<u8> {
        let input = spec.input_schema();
        let schema_esc = input.to_json().replace('\\', "\\\\").replace('"', "\\\"");
        let tensors = vec![
            ("enc.weight".into(), vec![1, 4], vec![0.5, -0.3, 0.2, 0.4]),
            ("enc.bias".into(), vec![4], vec![0.1, 0.2, -0.1, 0.3]),
            ("layers.0.mingru.weight".into(), vec![4, 12], vec![0.15; 48]),
            ("layers.0.mingru.bias".into(), vec![12], vec![0.05; 12]),
            // Head 0: binary `win`
            (key::actor_weight(0), vec![4, 2], vec![0.0; 8]),
            (key::actor_bias(0), vec![2], vec![0.0, win_bias]),
            // Head 1: continuous quantile `q_ret` (3 levels, raw symlog outputs)
            (key::actor_weight(1), vec![4, 3], vec![0.0; 12]),
            (key::actor_bias(1), vec![3], quant_bias.to_vec()),
            // Head 2: act `act` (beta inherited = 2.5)
            (key::actor_weight(2), vec![4, 3], vec![0.0; 12]),
            (key::actor_bias(2), vec![3], vec![0.0, 0.0, 0.0]),
            (key::q_weight(2), vec![4, 3], vec![0.0; 12]),
            (key::q_bias(2), vec![3], q_vals.to_vec()),
            // Head 3: act `act_sell` (per-act beta = 0.0)
            (key::actor_weight(3), vec![4, 3], vec![0.0; 12]),
            (key::actor_bias(3), vec![3], vec![0.0, 0.0, 0.0]),
            (key::q_weight(3), vec![4, 3], vec![0.0; 12]),
            (key::q_bias(3), vec![3], q_vals.to_vec()),
        ];
        let hdr = format!(
            "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"1\",\"hidden\":\"4\",\
             \"layers\":\"1\",\"loops\":\"1\",\"head_names\":\"win,q_ret,act,act_sell\",\
             \"head_kinds\":\"binary,continuous,discrete,discrete\",\
             \"quantiles.1\":\"0.1,0.5,0.9\",\"quantiles.1.monotone\":\"sort\",\
             \"{}\":\"{schema_esc}\"",
            key::INPUT_SCHEMA
        );
        encode_safetensors(hdr, &tensors)
    };

    let c0 = make_ckpt([2.0, 1.0, -1.0], -2.0, [0.0, 0.5, 1.0]);
    let c1 = make_ckpt([2.0, 1.0, -1.0], 0.0, [0.2, 0.7, 1.4]);
    let c2 = make_ckpt([2.0, 5.5, -1.0], 2.0, [0.4, 0.9, 1.8]);
    // Member 3: NaN-exploding member (simulates diverged L=8 DeltaNet)!
    let c_nan = make_ckpt([f32::NAN; 3], f32::NAN, [f32::NAN; 3]);

    let healthy_bundle = pack_ensemble(&[&c0, &c1, &c2]).unwrap();
    let poisoned_bundle = pack_ensemble(&[&c_nan, &c0, &c1, &c2]).unwrap();
    let all_nan_bundle = pack_ensemble(&[&c_nan, &c_nan]).unwrap();

    // Test BOTH cold-start hot-reload (`from_spec` + `install`) AND `Mind::new`!
    let healthy = Mind::new(&spec, &healthy_bundle, 16).unwrap();
    let poisoned = Mind::from_spec(&spec, 16);
    poisoned.install(&poisoned_bundle).unwrap();
    let all_nan = Mind::new(&spec, &all_nan_bundle, 16).unwrap();

    let ev = Row {
        entity: 5,
        ts_ms: 1_000,
        x: 1.0,
    };
    healthy.observe(&ev).unwrap();
    poisoned.observe(&ev).unwrap();
    all_nan.observe(&ev).unwrap();

    let h_win = poisoned.head("win").unwrap();
    let h_q = poisoned.head("q_ret").unwrap();
    let a_buy = poisoned.act("act").unwrap();
    let a_sell = poisoned.act("act_sell").unwrap();

    // Check P0 #2 effective beta precedence.
    assert!((poisoned.act_ensemble_beta(a_buy) - 2.5).abs() < 1e-6);
    assert!((poisoned.act_ensemble_beta(a_sell) - 0.0).abs() < 1e-6);

    // Warm up then assert 0 allocs across all ensemble reads even with a NaN member present!
    let mut q_buf = [0.0f32; 3];
    let mut buy_scores = [0.0f32; 3];
    let mut sell_scores = [0.0f32; 3];
    let mut rng = Rng::from_seed(42);
    let (p_val, a0) = count(|| poisoned.p(h_win, 5));
    let (sc_val, a1) = count(|| poisoned.score(h_win, 5));
    let (q_n, a2) = count(|| poisoned.quantiles(h_q, 5, &mut q_buf));
    let (q50, a3) = count(|| poisoned.quantile(h_q, 5, 0.5));
    let (q_int, a4) = count(|| poisoned.interval(h_q, 5, 0.1, 0.9));
    let (buy_pick, a5) = count(|| poisoned.choose(a_buy, 5, &mut buy_scores));
    let (sell_pick, a6) = count(|| poisoned.choose(a_sell, 5, &mut sell_scores));
    let (buy_dec, a7) = count(|| poisoned.decide(a_buy, 5, 0.0, &mut rng, &mut buy_scores));
    let (sell_dec, a8) = count(|| poisoned.decide(a_sell, 5, 0.0, &mut rng, &mut sell_scores));
    assert_eq!(
        (a0, a1, a2, a3, a4, a5, a6, a7, a8),
        (0, 0, 0, 0, 0, 0, 0, 0, 0)
    );

    // P0 #1 + #3: Poisoned (member 0 = NaN!) MUST match 3-member healthy ensemble bit-for-bit,
    // and `p` MUST equal calibrated `mean` (0.5), NEVER clamped LCB (`0.0`)!
    let (h_mean, h_std) = healthy.score(healthy.head("win").unwrap(), 5).unwrap();
    let (p_mean, p_std) = sc_val.unwrap();
    assert!((p_mean - h_mean).abs() < 1e-6 && (p_std - h_std).abs() < 1e-6);
    assert!(
        (p_val.unwrap() - p_mean).abs() < 1e-6 && (p_mean - 0.5).abs() < 1e-4,
        "p={} mean={p_mean} std={p_std} (beta=2.5 must NOT crush p to 0.0)",
        p_val.unwrap()
    );

    // P0 #2: `act` (beta=2.5) picks safe action 0; `act_sell` (beta=0.0) picks mean-best action 1!
    assert_eq!(buy_pick, Some(0));
    assert_eq!(buy_dec.unwrap().index, 0);
    assert_eq!(sell_pick, Some(1));
    assert_eq!(sell_dec.unwrap().index, 1);
    assert!((sell_scores[1] - 2.5).abs() < 1e-4);
    assert!(buy_scores[0] > buy_scores[1]);

    // Runtime override beats spec default (`act`) while per-act spec beta (`act_sell`) still wins!
    poisoned.set_ensemble_beta(0.0);
    assert!((poisoned.act_ensemble_beta(a_buy) - 0.0).abs() < 1e-6);
    assert!((poisoned.act_ensemble_beta(a_sell) - 0.0).abs() < 1e-6);
    assert_eq!(poisoned.choose(a_buy, 5, &mut buy_scores), Some(1));
    poisoned.set_act_ensemble_beta(a_sell, Some(2.5));
    assert_eq!(poisoned.choose(a_sell, 5, &mut sell_scores), Some(0));

    // P0 #3: `Mind::quantiles` averages all 3 healthy members (NOT member 0 only!), monotonic!
    assert_eq!(q_n, Some(3));
    let symexp = |v: f32| v.signum() * (v.abs().exp() - 1.0);
    let want_q = [
        (symexp(0.0) + symexp(0.2) + symexp(0.4)) / 3.0,
        (symexp(0.5) + symexp(0.7) + symexp(0.9)) / 3.0,
        (symexp(1.0) + symexp(1.4) + symexp(1.8)) / 3.0,
    ];
    for i in 0..3 {
        assert!(
            (q_buf[i] - want_q[i]).abs() < 1e-4,
            "q[{i}]={} want={}",
            q_buf[i],
            want_q[i]
        );
    }
    assert!(q_buf[0] <= q_buf[1] && q_buf[1] <= q_buf[2]);
    assert!((q50.unwrap() - want_q[1]).abs() < 1e-4);
    let (lo, hi) = q_int.unwrap();
    assert!((lo - want_q[0]).abs() < 1e-4 && (hi - want_q[2]).abs() < 1e-4);

    // When ALL members are NaN, every accessor cleanly returns None!
    assert_eq!(all_nan.p(all_nan.head("win").unwrap(), 5), None);
    assert_eq!(all_nan.score(all_nan.head("win").unwrap(), 5), None);
    assert_eq!(
        all_nan.quantiles(all_nan.head("q_ret").unwrap(), 5, &mut q_buf),
        None
    );
    assert_eq!(
        all_nan.choose(all_nan.act("act").unwrap(), 5, &mut buy_scores),
        None
    );
}

/// P0 24/7 streaming self-healing (`v0.12.7`):
/// When an entity (including non-evicted `GLOBAL_ENTITY_ID = 0` feeding `ref_slots`) overflows to
/// `NaN`/`Inf` in DeltaNet `S_t`/hidden state on one member, `Mind::observe` and
/// `Mind::observe_wave` immediately reset ONLY that entity's slot on that member (`0` allocs),
/// increment `Mind::state_resets()`, prevent `NaN` from lodging in `GLOBAL` or propagating via
/// `ref_slots`, and recover cleanly on the very next tick!
#[test]
fn non_finite_state_self_heals_without_poisoning_global_ref_slots_zero_alloc() {
    assert_installed();
    #[derive(Clone)]
    struct RefRow {
        entity: u64,
        ts_ms: i64,
        x: f32,
        global: bool,
        refs: [Option<u64>; 1],
    }
    impl Event for RefRow {
        const FIELDS: &'static [FieldDesc] = &[FieldDesc {
            name: "x",
            ty: FieldType::Number,
            width: 1,
            variants: || &[],
            target: false,
        }];
        const KINDS: &'static [&'static str] = &["Tick"];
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
        fn encode(&self, slot: &mut [f32]) {
            slot[0] = self.x;
        }
        fn text(&self) -> Option<(f32, &[i8])> {
            None
        }
        fn global(&self) -> bool {
            self.global
        }
        fn refs(&self) -> &[Option<u64>] {
            if self.global {
                &[]
            } else {
                &self.refs
            }
        }
    }

    let mut spec = test_spec();
    spec.events.ref_slots = vec!["global".into()];
    spec.acts.clear();
    let input = spec.input_schema();
    let schema_esc = input.to_json().replace('\\', "\\\\").replace('"', "\\\"");

    // Build a 1-layer H=4 DeltaNet checkpoint with `ref_slots=["global"]`.
    // `enc_scale = 1e38` explodes to `Inf`/`NaN` ONLY when `x != 0`, staying finite at `x == 0`.
    let make_dn = |enc_scale: f32, win_bias: f32| -> Vec<u8> {
        let (h, nh) = (4usize, 2usize);
        let pd = 3 * h + 2 * nh; // 16
        let ref_dim = watt_rl_sdk::REF_CTX_DIM;
        let tensors = vec![
            ("enc.weight".into(), vec![1, h], vec![enc_scale; h]),
            ("enc.bias".into(), vec![h], vec![0.1, -0.1, 0.2, -0.2]),
            ("event.type_emb".into(), vec![1, h], vec![0.05; h]),
            ("event.dt.weight".into(), vec![9, h], vec![0.01; 9 * h]),
            ("event.dt.bias".into(), vec![h], vec![0.0; h]),
            (
                key::EVENT_REF_WEIGHT.into(),
                vec![ref_dim, h],
                vec![0.25; ref_dim * h],
            ),
            (
                "layers.0.in_proj.weight".into(),
                vec![h, pd],
                vec![0.1; h * pd],
            ),
            ("layers.0.in_proj.bias".into(), vec![pd], vec![0.05; pd]),
            (
                "layers.0.out_proj.weight".into(),
                vec![h, h],
                vec![0.1; h * h],
            ),
            ("layers.0.out_proj.bias".into(), vec![h], vec![0.0; h]),
            (key::actor_weight(0), vec![h, 2], vec![0.2; h * 2]),
            (key::actor_bias(0), vec![2], vec![0.0, win_bias]),
        ];
        let hdr = format!(
            "{{\"__metadata__\":{{\"arch\":\"deltanet\",\"obs_dim\":\"1\",\"hidden\":\"{h}\",\
             \"layers\":\"1\",\"n_heads\":\"{nh}\",\"loops\":\"1\",\"head_names\":\"win\",\
             \"head_kinds\":\"binary\",\"event_tokens\":\"1\",\"event_v_type\":\"1\",\
             \"event_v_ent\":\"0\",\"event_txt_dim\":\"0\",\"event_dt_scales\":\"4\",\
             \"{}\":\"{ref_dim}\",\"{}\":\"{ref_dim}\",\"{}\":\"{schema_esc}\"",
            key::EVENT_REF_DIM,
            key::EVENT_REF_CTX_DIM,
            key::INPUT_SCHEMA
        );
        encode_safetensors(hdr, &tensors)
    };

    let c_healthy = make_dn(0.5, 0.4);
    let c_exploding = make_dn(1e38, -0.4);
    let bundle = pack_ensemble(&[&c_healthy, &c_exploding]).unwrap();

    // 1. Sequential `Mind::observe` path: spike on GLOBAL_ENTITY_ID = 0 self-heals member 1
    //    with 0 allocs, never poisons downstream token via ref_slots, and recovers next tick!
    let mind = Mind::new(&spec, &bundle, 32).unwrap();
    let head = mind.head("win").unwrap();
    let g_ok = |ts: i64| RefRow {
        entity: 0,
        ts_ms: ts,
        x: 0.0,
        global: true,
        refs: [None],
    };
    let g_spike = |ts: i64| RefRow {
        entity: 0,
        ts_ms: ts,
        x: 10.0,
        global: true,
        refs: [None],
    };
    let tok = |ent: u64, ts: i64| RefRow {
        entity: ent,
        ts_ms: ts,
        x: 0.0,
        global: false,
        refs: [Some(u64::from(GLOBAL_ENTITY_ID))],
    };

    // Warm up GLOBAL + token 101 so shard slots are allocated.
    mind.observe(&g_ok(1_000)).unwrap();
    mind.observe(&tok(101, 2_000)).unwrap();
    assert_eq!(mind.state_resets(), 0);
    assert!(mind.member(0).unwrap().p(head, 101).is_some());
    assert!(mind.member(1).unwrap().p(head, 101).is_some());

    // Spike on GLOBAL_ENTITY_ID = 0: member 1 overflows -> self-heals immediately with 0 allocs!
    let (res, allocs) = count(|| mind.observe(&g_spike(3_000)));
    res.unwrap();
    assert_eq!(allocs, 0, "post-step state self-heal must be 0-alloc");
    assert_eq!(mind.state_resets(), 1);
    assert_eq!(mind.member(0).unwrap().state_resets(), 1); // root aggregates peers
    assert_eq!(mind.member(1).unwrap().state_resets(), 1);
    // Member 0 stayed healthy on GLOBAL while member 1 healed its GLOBAL slot cleanly.
    assert!(mind.p(head, u64::from(GLOBAL_ENTITY_ID)).is_some());
    assert_eq!(
        mind.member(1).unwrap().p(head, u64::from(GLOBAL_ENTITY_ID)),
        None
    );

    // Downstream token referencing GLOBAL MUST NOT receive a NaN ref_ctx!
    let (res_tok, allocs_tok) = count(|| mind.observe(&tok(101, 4_000)));
    res_tok.unwrap();
    assert_eq!(allocs_tok, 0);
    assert_eq!(mind.state_resets(), 1);
    assert!(mind.member(0).unwrap().p(head, 101).unwrap().is_finite());
    assert!(mind.member(1).unwrap().p(head, 101).unwrap().is_finite());

    // Very next normal tick on GLOBAL: member 1 recovers completely from zero state!
    let (res_rec, allocs_rec) = count(|| mind.observe(&g_ok(5_000)));
    res_rec.unwrap();
    assert_eq!(allocs_rec, 0);
    assert_eq!(mind.state_resets(), 1);
    assert!(mind
        .member(1)
        .unwrap()
        .p(head, u64::from(GLOBAL_ENTITY_ID))
        .unwrap()
        .is_finite());
    let (mean, std) = mind.score(head, u64::from(GLOBAL_ENTITY_ID)).unwrap();
    assert!(
        mean.is_finite() && std > 0.0,
        "both members must be live again: mean={mean} std={std}"
    );

    // 2. Parallel `Mind::observe_wave` path (`member_threads = 2`): same guarantee, 0 allocs!
    let wmind = Mind::new(&spec, &bundle, 32)
        .unwrap()
        .with_member_threads(2);
    let whead = wmind.head("win").unwrap();
    // Warm both shard hints (`shard_of(0)` and `shard_of(202)`) before zero-alloc assertions.
    wmind
        .observe_wave(&[g_ok(1_000), tok(201, 2_000), tok(202, 2_000)])
        .unwrap();
    wmind.observe_wave(&[tok(202, 2_500), g_ok(2_500)]).unwrap();
    assert_eq!(wmind.state_resets(), 0);

    // Wave containing exploding GLOBAL + healthy token 201 simultaneously.
    let spike_wave = [g_spike(3_000), tok(201, 3_000)];
    let (wres, wallocs) = count(|| wmind.observe_wave(&spike_wave));
    wres.unwrap();
    assert_eq!(wallocs, 0, "wave self-heal must be 0-alloc");
    assert_eq!(wmind.state_resets(), 1);
    assert!(wmind.member(1).unwrap().p(whead, 201).unwrap().is_finite());

    // Subsequent wave: token 202 references GLOBAL (no NaN leak!) and GLOBAL recovers!
    let rec_wave = [tok(202, 4_000), g_ok(5_000)];
    let (wres2, wallocs2) = count(|| wmind.observe_wave(&rec_wave));
    wres2.unwrap();
    assert_eq!(wallocs2, 0);
    assert_eq!(wmind.state_resets(), 1);
    assert!(wmind.member(1).unwrap().p(whead, 202).unwrap().is_finite());
    assert!(wmind
        .member(1)
        .unwrap()
        .p(whead, u64::from(GLOBAL_ENTITY_ID))
        .unwrap()
        .is_finite());
}

#[test]
fn work_stealing_heterogeneous_k4_and_k1_bit_exact_and_zero_alloc() {
    assert_installed();
    let spec = test_spec().ensemble(4, 0.5);
    // Heavy member 0 (loops = 4 -> 4x compute cost) + 3 light peers (loops = 1).
    let heavy = build_checkpoint(&spec, 4, [1.2, -0.4, 0.3], [0.0; 4], 0.0, 0.25, None);
    let lights: Vec<Vec<u8>> = (1..=3usize)
        .map(|m| {
            build_checkpoint(
                &spec,
                1,
                [0.8 + 0.1 * m as f32, -0.2, 0.5],
                [0.0; 4],
                0.0,
                -0.1 * m as f32,
                None,
            )
        })
        .collect();
    let refs: Vec<&[u8]> = std::iter::once(heavy.as_slice())
        .chain(lights.iter().map(Vec::as_slice))
        .collect();
    let bundle = pack_ensemble(&refs).unwrap();

    let wave16: Vec<Row> = (1..=16u64)
        .map(|ent| Row {
            entity: ent,
            ts_ms: 5_000,
            x: (ent as f32 - 8.5) * 0.2,
        })
        .collect();

    // 1. Heterogeneous K=4 with 12 threads (> MAX_ENSEMBLE = 8!) -> intra-member work-stealing,
    //    0-ULP bit-exact with threads=1, and 0 hot-path heap allocs!
    let seq4 = Mind::new(&spec, &bundle, 64).unwrap();
    let par12 = Mind::new(&spec, &bundle, 64)
        .unwrap()
        .with_member_threads(12);
    assert_eq!(par12.member_threads(), 12);

    // Warm up entity slots & WaveScratch slots across concurrent chunks.
    for _ in 0..3 {
        seq4.observe_wave(&wave16).unwrap();
        par12.observe_wave(&wave16).unwrap();
    }
    let (r4, a4) = count(|| par12.observe_wave(&wave16));
    r4.unwrap();
    seq4.observe_wave(&wave16).unwrap();
    assert_eq!(
        a4, 0,
        "heterogeneous K=4 t=12 observe_wave must allocate 0 bytes"
    );

    let (hs4, hp12) = (seq4.head("win").unwrap(), par12.head("win").unwrap());
    for ent in 1..=16u64 {
        assert_eq!(
            par12.p(hp12, ent).map(f32::to_bits),
            seq4.p(hs4, ent).map(f32::to_bits),
            "hetero K=4 t=12 ent={ent} mismatch"
        );
    }

    // 2. Single-model K=1 with 4 threads -> intra-member sub-wave work-stealing, 0-ULP + 0 allocs!
    let seq1 = Mind::new(&spec, &heavy, 64).unwrap();
    let par1 = Mind::new(&spec, &heavy, 64).unwrap().with_member_threads(4);
    for _ in 0..3 {
        seq1.observe_wave(&wave16).unwrap();
        par1.observe_wave(&wave16).unwrap();
    }
    let (r1, a1) = count(|| par1.observe_wave(&wave16));
    r1.unwrap();
    seq1.observe_wave(&wave16).unwrap();
    assert_eq!(a1, 0, "K=1 t=4 observe_wave must allocate 0 bytes");

    let (hs1, hp1) = (seq1.head("win").unwrap(), par1.head("win").unwrap());
    for ent in 1..=16u64 {
        assert_eq!(
            par1.p(hp1, ent).map(f32::to_bits),
            seq1.p(hs1, ent).map(f32::to_bits),
            "K=1 t=4 ent={ent} mismatch"
        );
    }

    // 3. Short burst waves (B=1, B=2, B=3) on K=4 t=12 stay 0-ULP bit-exact and 0-alloc!
    for b_len in [1usize, 2, 3] {
        let (rb, ab) = count(|| par12.observe_wave(&wave16[..b_len]));
        rb.unwrap();
        seq4.observe_wave(&wave16[..b_len]).unwrap();
        assert_eq!(ab, 0, "hetero K=4 t=12 B={b_len} must allocate 0 bytes");
        for ent in 1..=b_len as u64 {
            assert_eq!(
                par12.p(hp12, ent).map(f32::to_bits),
                seq4.p(hs4, ent).map(f32::to_bits),
                "hetero K=4 t=12 B={b_len} ent={ent} mismatch"
            );
        }
    }

    // 4. DeltaNet B=1 RowAssist (H=128 L=2 > ASSIST_MIN_FLOPS) is 0-ULP bit-exact and 0-alloc!
    let dn_spec = test_spec();
    let (h, nh, layers) = (128usize, 4usize, 2usize);
    let pd = 3 * h + 2 * nh;
    let dn = watt_rl_sdk::deltanet::DeltaNetPolicy {
        obs_dim: 1,
        hidden: h,
        n_heads: nh,
        num_layers: layers,
        loops: 1,
        attn_every: 0,
        attn_window: 0,
        moe_experts: 0,
        moe_top_k: 0,
        moe_ff: 0,
        moe_pre_norm: false,
        final_norm: false,
        g_logit_cap: None,
        qk_norm: false,
        mhc_params: Vec::new(),
        enc_w: vec![0.05; h],
        enc_b: vec![0.01; h],
        layers: (0..layers)
            .map(|l| watt_rl_sdk::deltanet::DeltaNetLayer {
                w_in: (0..pd * h)
                    .map(|i| (((i + l * 17) % 13) as f32 - 6.0) * 0.01)
                    .collect(),
                b_in: vec![0.02; pd],
                w_out: (0..h * h)
                    .map(|i| (((i + l * 31) % 11) as f32 - 5.0) * 0.01)
                    .collect(),
                b_out: vec![-0.01; h],
            })
            .collect(),
        swa_layers: vec![None; layers],
        moe_layers: vec![None; layers],
        heads: vec![
            watt_rl_sdk::DecisionHead::with_kind(
                "win",
                watt_rl_sdk::HeadKind::BinarySigmoid,
                2,
                h,
                vec![0.02; 2 * h],
                vec![0.0, 0.1],
            )
            .unwrap(),
            watt_rl_sdk::DecisionHead::with_kind(
                "act",
                watt_rl_sdk::HeadKind::Discrete,
                3,
                h,
                vec![0.03; 3 * h],
                vec![0.1, -0.1, 0.2],
            )
            .unwrap(),
        ],
        critic_w: Vec::new(),
        critic_b: Vec::new(),
        event: None,
    };
    let dn_bytes = dn.to_safetensors_bytes(&dn_spec.input_schema());
    let dn_seq = Mind::new(&dn_spec, &dn_bytes, 64).unwrap();
    let dn_par = Mind::new(&dn_spec, &dn_bytes, 64)
        .unwrap()
        .with_member_threads(4);
    let ev_dn = Row {
        entity: 7,
        ts_ms: 1_000,
        x: 0.42,
    };
    dn_seq.observe(&ev_dn).unwrap();
    dn_par.observe(&ev_dn).unwrap();
    let ev_dn2 = Row {
        entity: 7,
        ts_ms: 2_000,
        x: -0.31,
    };
    let (rdn, adn) = count(|| dn_par.observe(&ev_dn2));
    rdn.unwrap();
    dn_seq.observe(&ev_dn2).unwrap();
    assert_eq!(adn, 0, "DeltaNet K=1 B=1 RowAssist must allocate 0 bytes");
    assert_eq!(
        dn_par.p(dn_par.head("win").unwrap(), 7).map(f32::to_bits),
        dn_seq.p(dn_seq.head("win").unwrap(), 7).map(f32::to_bits),
        "DeltaNet K=1 B=1 RowAssist must be 0-ULP bit-exact"
    );
}

#[test]
fn bf16_weights_parity_probe_zero_alloc_and_row_assist_bit_exact() {
    assert_installed();
    let spec = test_spec();
    let (h, nh, layers, experts, top_k, moe_ff) =
        (128usize, 4usize, 2usize, 4usize, 2usize, 64usize);
    let pd = 3 * h + 2 * nh;
    let dn = watt_rl_sdk::deltanet::DeltaNetPolicy {
        obs_dim: 1,
        hidden: h,
        n_heads: nh,
        num_layers: layers,
        loops: 1,
        attn_every: 0,
        attn_window: 0,
        moe_experts: experts,
        moe_top_k: top_k,
        moe_ff,
        moe_pre_norm: true,
        final_norm: true,
        g_logit_cap: Some(12.0),
        qk_norm: false,
        mhc_params: Vec::new(),
        enc_w: (0..h).map(|i| ((i % 9) as f32 - 4.0) * 0.02).collect(),
        enc_b: vec![0.01; h],
        layers: (0..layers)
            .map(|l| watt_rl_sdk::deltanet::DeltaNetLayer {
                w_in: (0..pd * h)
                    .map(|i| (((i + l * 17) % 13) as f32 - 6.0) * 0.012)
                    .collect(),
                b_in: vec![0.02; pd],
                w_out: (0..h * h)
                    .map(|i| (((i + l * 31) % 11) as f32 - 5.0) * 0.012)
                    .collect(),
                b_out: vec![-0.01; h],
            })
            .collect(),
        swa_layers: vec![None; layers],
        moe_layers: (0..layers)
            .map(|l| {
                Some(watt_rl_sdk::deltanet::MoeFfn {
                    router_w: (0..experts * h)
                        .map(|i| (((i + l * 7) % 11) as f32 - 5.0) * 0.02)
                        .collect(),
                    router_b: vec![0.0; experts],
                    top_k,
                    moe_ff,
                    experts: (0..experts)
                        .map(|e| watt_rl_sdk::deltanet::MoeExpert {
                            w1: (0..moe_ff * h)
                                .map(|i| (((i + e * 13 + l * 5) % 15) as f32 - 7.0) * 0.01)
                                .collect(),
                            b1: vec![0.01; moe_ff],
                            w2: (0..h * moe_ff)
                                .map(|i| (((i + e * 19 + l * 3) % 15) as f32 - 7.0) * 0.01)
                                .collect(),
                            b2: vec![-0.005; h],
                        })
                        .collect(),
                })
            })
            .collect(),
        heads: vec![
            watt_rl_sdk::DecisionHead::with_kind(
                "win",
                watt_rl_sdk::HeadKind::BinarySigmoid,
                2,
                h,
                (0..2 * h).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect(),
                vec![0.0, 0.1],
            )
            .unwrap(),
            watt_rl_sdk::DecisionHead::with_kind(
                "act",
                watt_rl_sdk::HeadKind::Discrete,
                3,
                h,
                (0..3 * h).map(|i| ((i % 5) as f32 - 2.0) * 0.02).collect(),
                vec![0.1, -0.1, 0.2],
            )
            .unwrap(),
        ],
        critic_w: Vec::new(),
        critic_b: Vec::new(),
        event: None,
    };
    let raw_bytes = dn.to_safetensors_bytes(&spec.input_schema());

    // Inject a golden `parity_probe` computed from exact `f32` outputs into safetensors header!
    let (pol, _) = watt_rl_sdk::RuntimePolicy::from_bytes(&raw_bytes, 0).unwrap();
    let mut st = pol.new_state();
    let mut scratch = [0.0f32; 4];
    let mut h0 = [0.0f32; 2];
    let mut h1 = [0.0f32; 3];
    let ev_probe = watt_rl_sdk::EventInput {
        stream_id: 0,
        tenant_id: 1,
        dt_s: 0.0,
        emb_i8: None,
        ref_ctx: None,
    };
    pol.step_event(&[0.5], &ev_probe, &mut st, &mut scratch, |idx, out| {
        if idx == 0 {
            h0.copy_from_slice(out);
        } else {
            h1.copy_from_slice(out);
        }
    })
    .unwrap();
    let inject_probe = |bad_bias: f32| -> Vec<u8> {
        let hdr_len = u64::from_le_bytes(raw_bytes[..8].try_into().unwrap()) as usize;
        let hdr_str = std::str::from_utf8(&raw_bytes[8..8 + hdr_len]).unwrap();
        let probe = format!(
            "{{\"tol\":0.001,\"steps\":[{{\"obs\":[0.5],\"stream_id\":0,\"tenant_id\":1,\
             \"dt_s\":0.0,\"heads\":[[{},{}],[{},{},{}]]}}]}}",
            h0[0],
            h0[1] + bad_bias,
            h1[0],
            h1[1],
            h1[2]
        );
        let probe_esc = probe.replace('\\', "\\\\").replace('"', "\\\"");
        let needle = "\"__metadata__\":{";
        let pos = hdr_str.find(needle).unwrap() + needle.len();
        let mut new_hdr = String::with_capacity(hdr_str.len() + probe_esc.len() + 32);
        new_hdr.push_str(&hdr_str[..pos]);
        new_hdr.push_str(&format!("\"{}\":\"{}\",", key::PARITY_PROBE, probe_esc));
        new_hdr.push_str(&hdr_str[pos..]);
        let mut out = Vec::with_capacity(8 + new_hdr.len() + (raw_bytes.len() - 8 - hdr_len));
        out.extend_from_slice(&(new_hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(new_hdr.as_bytes());
        out.extend_from_slice(&raw_bytes[8 + hdr_len..]);
        out
    };
    let bytes_valid = inject_probe(0.0);
    let bytes_tampered = inject_probe(0.05);

    // 1. parity_probe validates in f32 BEFORE bf16 quantization: valid passes, tampered fails loud!
    let bf16_install = Mind::from_spec(&spec, 64).with_bf16_weights(true);
    assert!(bf16_install.bf16_weights());
    bf16_install.install(&bytes_valid).unwrap();
    let err = bf16_install
        .install(&bytes_tampered)
        .expect_err("tampered parity_probe must still fail under bf16_weights");
    assert!(matches!(err, PolicyError::ParityMismatch { .. }));

    // 2. Post-load in-place quantization (`Mind::new(...).with_bf16_weights(true)`) is 0-ULP
    //    identical to `from_spec().with_bf16_weights(true)` + `install()`, and close to `f32`.
    let f32_mind = Mind::new(&spec, &bytes_valid, 64).unwrap();
    assert!(!f32_mind.bf16_weights());
    let bf16_seq = Mind::new(&spec, &bytes_valid, 64)
        .unwrap()
        .with_bf16_weights(true);
    let bf16_par = Mind::new(&spec, &bytes_valid, 64)
        .unwrap()
        .with_bf16_weights(true)
        .with_member_threads(4);

    let wave16: Vec<Row> = (1..=16u64)
        .map(|ent| Row {
            entity: ent,
            ts_ms: 5_000,
            x: (ent as f32 - 8.5) * 0.25,
        })
        .collect();

    // Warm entity slots + WaveScratch.
    for _ in 0..2 {
        f32_mind.observe_wave(&wave16).unwrap();
        bf16_install.observe_wave(&wave16).unwrap();
        bf16_seq.observe_wave(&wave16).unwrap();
        bf16_par.observe_wave(&wave16).unwrap();
    }

    let (hf, hi, hs, hp) = (
        f32_mind.head("win").unwrap(),
        bf16_install.head("win").unwrap(),
        bf16_seq.head("win").unwrap(),
        bf16_par.head("win").unwrap(),
    );
    let mut max_diff = 0.0f32;
    for ent in 1..=16u64 {
        let pf = f32_mind.p(hf, ent).unwrap();
        let pi = bf16_install.p(hi, ent).unwrap();
        let ps = bf16_seq.p(hs, ent).unwrap();
        let pp = bf16_par.p(hp, ent).unwrap();
        assert_eq!(
            pi.to_bits(),
            ps.to_bits(),
            "install vs in-place bf16 mismatch"
        );
        assert_eq!(pp.to_bits(), ps.to_bits(), "bf16 t=4 vs t=1 wave mismatch");
        max_diff = max_diff.max((pf - ps).abs());
    }
    assert!(
        max_diff < 5e-3,
        "bf16 vs f32 max probability diff too large: {max_diff}"
    );

    // 3. Zero hot-path allocations + 0-ULP parity on B=1 (RowAssist), B=2, B=3, B=16!
    let ev1 = Row {
        entity: 7,
        ts_ms: 9_000,
        x: 0.37,
    };
    let (r_obs, a_obs) = count(|| bf16_par.observe(&ev1));
    r_obs.unwrap();
    bf16_seq.observe(&ev1).unwrap();
    assert_eq!(a_obs, 0, "bf16 RowAssist observe must allocate 0 bytes");
    assert_eq!(
        bf16_par.p(hp, 7).map(f32::to_bits),
        bf16_seq.p(hs, 7).map(f32::to_bits),
        "bf16 RowAssist B=1 must be 0-ULP bit-exact"
    );

    for b_len in [2usize, 3, 16] {
        let (rw, aw) = count(|| bf16_par.observe_wave(&wave16[..b_len]));
        rw.unwrap();
        bf16_seq.observe_wave(&wave16[..b_len]).unwrap();
        assert_eq!(aw, 0, "bf16 observe_wave B={b_len} must allocate 0 bytes");
        for ent in 1..=b_len as u64 {
            assert_eq!(
                bf16_par.p(hp, ent).map(f32::to_bits),
                bf16_seq.p(hs, ent).map(f32::to_bits),
                "bf16 observe_wave B={b_len} ent={ent} 0-ULP mismatch"
            );
        }
    }
    let act_s = bf16_seq.act("act").unwrap();
    let act_p = bf16_par.act("act").unwrap();
    let (mut ss, mut sp) = ([0.0f32; 3], [0.0f32; 3]);
    let (cp, a_ch) = count(|| bf16_par.choose(act_p, 7, &mut sp));
    let cs = bf16_seq.choose(act_s, 7, &mut ss);
    assert_eq!(a_ch, 0);
    assert_eq!(cp, cs);
    assert_eq!(sp.map(f32::to_bits), ss.map(f32::to_bits));

    // 4. install_with_warmup under bf16 matches sequential bf16 bit-for-bit!
    let w_seq = Mind::from_spec(&spec, 64).with_bf16_weights(true);
    let w_par = Mind::from_spec(&spec, 64)
        .with_bf16_weights(true)
        .with_member_threads(4);
    w_seq.install_with_warmup(&bytes_valid, &wave16).unwrap();
    w_par.install_with_warmup(&bytes_valid, &wave16).unwrap();
    let (hws, hwp) = (w_seq.head("win").unwrap(), w_par.head("win").unwrap());
    for ent in 1..=16u64 {
        assert_eq!(
            w_par.p(hwp, ent).map(f32::to_bits),
            w_seq.p(hws, ent).map(f32::to_bits),
            "bf16 install_with_warmup ent={ent} 0-ULP mismatch"
        );
    }
}

#[test]
fn observe_wave_masked_zero_alloc_bit_exact_and_skips_unmasked_members() {
    assert_installed();
    // Mixed K=4 ensemble: members 0,1,2 have `ref_slots = ["market"]`, member 3 has NO ref_slots.
    let mut spec_refs = test_spec();
    spec_refs.events.ref_slots = vec!["market".into()];
    let spec_noref = test_spec();

    let build_dn = |with_ref: bool, seed: usize| -> Vec<u8> {
        let (h, nh, layers) = (128usize, 4usize, 2usize);
        let pd = 3 * h + 2 * nh;
        let ev_enc = if with_ref {
            Some(watt_rl_sdk::EventEmbeddings {
                hidden: h,
                v_type: 1,
                v_ent: 0,
                txt_dim: 0,
                ref_dim: watt_rl_sdk::REF_CTX_DIM,
                type_emb: vec![0.01; h],
                ent_emb: Vec::new(),
                dt_w: vec![0.01; 9 * h],
                dt_b: vec![0.0; h],
                txt_w: Vec::new(),
                ref_w: vec![0.02; watt_rl_sdk::REF_CTX_DIM * h],
            })
        } else {
            None
        };
        let dn = watt_rl_sdk::deltanet::DeltaNetPolicy {
            obs_dim: 1,
            hidden: h,
            n_heads: nh,
            num_layers: layers,
            loops: 1,
            attn_every: 0,
            attn_window: 0,
            moe_experts: 0,
            moe_top_k: 0,
            moe_ff: 0,
            moe_pre_norm: false,
            final_norm: false,
            g_logit_cap: None,
            qk_norm: false,
            mhc_params: Vec::new(),
            enc_w: (0..h)
                .map(|i| (((i + seed) % 9) as f32 - 4.0) * 0.02)
                .collect(),
            enc_b: vec![0.01; h],
            layers: (0..layers)
                .map(|l| watt_rl_sdk::deltanet::DeltaNetLayer {
                    w_in: (0..pd * h)
                        .map(|i| (((i + l * 17 + seed) % 13) as f32 - 6.0) * 0.01)
                        .collect(),
                    b_in: vec![0.02; pd],
                    w_out: (0..h * h)
                        .map(|i| (((i + l * 31 + seed) % 11) as f32 - 5.0) * 0.01)
                        .collect(),
                    b_out: vec![-0.01; h],
                })
                .collect(),
            swa_layers: vec![None; layers],
            moe_layers: vec![None; layers],
            heads: vec![
                watt_rl_sdk::DecisionHead::with_kind(
                    "win",
                    watt_rl_sdk::HeadKind::BinarySigmoid,
                    2,
                    h,
                    (0..2 * h)
                        .map(|i| (((i + seed) % 7) as f32 - 3.0) * 0.02)
                        .collect(),
                    vec![0.0, 0.1],
                )
                .unwrap(),
                watt_rl_sdk::DecisionHead::with_kind(
                    "act",
                    watt_rl_sdk::HeadKind::Discrete,
                    3,
                    h,
                    (0..3 * h)
                        .map(|i| (((i + seed) % 5) as f32 - 2.0) * 0.02)
                        .collect(),
                    vec![0.1, -0.1, 0.2],
                )
                .unwrap(),
            ],
            critic_w: Vec::new(),
            critic_b: Vec::new(),
            event: ev_enc,
        };
        let input = if with_ref {
            spec_refs.input_schema()
        } else {
            spec_noref.input_schema()
        };
        dn.to_safetensors_bytes(&input)
    };

    let c0 = build_dn(true, 1);
    let c1 = build_dn(true, 2);
    let c2 = build_dn(true, 3);
    let c3 = build_dn(false, 4); // `--no-ref-slots` peer at index 3!
    let bundle = pack_ensemble(&[&c0, &c1, &c2, &c3]).unwrap();
    let bundle3 = pack_ensemble(&[&c0, &c1, &c2]).unwrap();

    let base_wave: Vec<Row> = (1..=16u64)
        .map(|ent| Row {
            entity: ent,
            ts_ms: 1_000,
            x: (ent as f32 - 8.5) * 0.2,
        })
        .collect();
    let ref_wave: Vec<Row> = (101..=116u64)
        .map(|ent| Row {
            entity: ent,
            ts_ms: 2_000,
            x: (ent as f32 - 108.5) * 0.15,
        })
        .collect();

    for (use_bf16, threads) in [(false, 1usize), (false, 8), (true, 1), (true, 8)] {
        let full = Mind::from_spec(&spec_refs, 256)
            .with_bf16_weights(use_bf16)
            .with_member_threads(threads);
        full.install(&bundle).unwrap();
        let full3 = Mind::from_spec(&spec_refs, 256)
            .with_bf16_weights(use_bf16)
            .with_member_threads(threads);
        full3.install(&bundle3).unwrap();
        let masked = Mind::from_spec(&spec_refs, 256)
            .with_bf16_weights(use_bf16)
            .with_member_threads(threads);
        masked.install(&bundle).unwrap();

        let (rmask, a_mask) = count(|| masked.ref_slots_mask());
        assert_eq!(a_mask, 0);
        assert_eq!(
            rmask, 0b0111,
            "members 0,1,2 have ref_slots; member 3 does not"
        );

        // 1. All-bits mask is 0-ULP bit-exact with `observe_wave` across every member!
        full.observe_wave(&base_wave).unwrap();
        full3.observe_wave(&base_wave).unwrap();
        masked.observe_wave_masked(&base_wave, u64::MAX).unwrap();
        for m in 0..4 {
            let mf = full.member(m).unwrap();
            let mm = masked.member(m).unwrap();
            let (hf, hm) = (mf.head("win").unwrap(), mm.head("win").unwrap());
            for ent in 1..=16u64 {
                assert_eq!(
                    mm.p(hm, ent).map(f32::to_bits),
                    mf.p(hf, ent).map(f32::to_bits),
                    "bf16={use_bf16} t={threads} m={m} ent={ent} full-mask mismatch"
                );
            }
        }

        // Snapshot member 3's predictions & stats BEFORE masked ref-entity wave.
        let m3 = masked.member(3).unwrap();
        let h3 = m3.head("win").unwrap();
        let m3_obs_before = m3.stats().events_observed;
        let m3_p1_before = m3.p(h3, 1).unwrap().to_bits();

        // 2. Masked ref-entity wave advances members 0,1,2 0-ULP identically to full `observe_wave`
        //    (matching 3-member `full3` ensemble AND peers 1,2 bit-for-bit) while member 3 stays
        //    100% untouched!
        full.observe_wave(&ref_wave).unwrap();
        full3.observe_wave(&ref_wave).unwrap();
        masked.observe_wave_masked(&ref_wave, rmask).unwrap();
        let (hf3, hm_root) = (full3.head("win").unwrap(), masked.head("win").unwrap());
        for ent in 101..=116u64 {
            assert_eq!(
                masked.p(hm_root, ent).map(f32::to_bits),
                full3.p(hf3, ent).map(f32::to_bits),
                "bf16={use_bf16} t={threads} ent={ent} masked 3-of-4 ensemble mismatch"
            );
        }
        for m in 1..3 {
            let mf = full.member(m).unwrap();
            let mm = masked.member(m).unwrap();
            let (hf, hm) = (mf.head("win").unwrap(), mm.head("win").unwrap());
            for ent in 101..=116u64 {
                assert_eq!(
                    mm.p(hm, ent).map(f32::to_bits),
                    mf.p(hf, ent).map(f32::to_bits),
                    "bf16={use_bf16} t={threads} m={m} ent={ent} masked-ref peer mismatch"
                );
            }
        }
        assert_eq!(m3.stats().events_observed, m3_obs_before);
        assert_eq!(m3.p(h3, 1).unwrap().to_bits(), m3_p1_before);
        assert_eq!(
            m3.p(h3, 101),
            None,
            "masked-out member 3 must not see ref entity 101"
        );

        // 3. Zero-mask is a 0-alloc no-op, and warm masked waves (B=1, B=2, B=16, single-peer 1<<2)
        //    allocate 0 bytes!
        let m2_before = masked.member(2).unwrap().stats().events_observed;
        let (r0, a0) = count(|| masked.observe_wave_masked(&ref_wave, 0));
        r0.unwrap();
        assert_eq!(a0, 0);
        assert_eq!(masked.member(2).unwrap().stats().events_observed, m2_before);

        // Warm WaveScratch slots across all concurrent chunks for both masks, then assert 0 allocs!
        for _ in 0..3 {
            masked.observe_wave_masked(&ref_wave, rmask).unwrap();
            masked.observe_wave_masked(&ref_wave, 1 << 2).unwrap();
        }
        masked.observe_wave_masked(&ref_wave[..1], 1 << 2).unwrap();
        for (b_len, mask) in [
            (1usize, rmask),
            (2, rmask),
            (16, rmask),
            (1, 1 << 2),
            (16, 1 << 2),
        ] {
            let (res, allocs) = count(|| masked.observe_wave_masked(&ref_wave[..b_len], mask));
            res.unwrap();
            assert_eq!(
                allocs, 0,
                "bf16={use_bf16} t={threads} B={b_len} mask={mask:#x} must allocate 0 bytes"
            );
        }
        // Member 3 STILL completely untouched after all masked waves!
        assert_eq!(m3.stats().events_observed, m3_obs_before);
        assert_eq!(m3.p(h3, 101), None);
    }
}

#[test]
fn int8_wide_deltanet_and_mingru_q_parity_zero_alloc_and_bit_exact() {
    assert_installed();
    let spec = test_spec();
    let h = 256usize;
    let (nh, layers, experts, top_k, moe_ff) = (8usize, 2usize, 4usize, 2usize, 256usize);
    let pd = 3 * h + 2 * nh;
    let dn = watt_rl_sdk::deltanet::DeltaNetPolicy {
        obs_dim: 1,
        hidden: h,
        n_heads: nh,
        num_layers: layers,
        loops: 1,
        attn_every: 0,
        attn_window: 0,
        moe_experts: experts,
        moe_top_k: top_k,
        moe_ff,
        moe_pre_norm: true,
        final_norm: true,
        g_logit_cap: Some(12.0),
        qk_norm: false,
        mhc_params: Vec::new(),
        enc_w: (0..h).map(|i| ((i % 9) as f32 - 4.0) * 0.015).collect(),
        enc_b: vec![0.01; h],
        layers: (0..layers)
            .map(|l| watt_rl_sdk::deltanet::DeltaNetLayer {
                w_in: (0..pd * h)
                    .map(|i| (((i + l * 17) % 13) as f32 - 6.0) * 0.008)
                    .collect(),
                b_in: vec![0.02; pd],
                w_out: (0..h * h)
                    .map(|i| (((i + l * 31) % 11) as f32 - 5.0) * 0.008)
                    .collect(),
                b_out: vec![-0.01; h],
            })
            .collect(),
        swa_layers: vec![None; layers],
        moe_layers: (0..layers)
            .map(|l| {
                Some(watt_rl_sdk::deltanet::MoeFfn {
                    router_w: (0..experts * h)
                        .map(|i| (((i + l * 7) % 11) as f32 - 5.0) * 0.015)
                        .collect(),
                    router_b: vec![0.0; experts],
                    top_k,
                    moe_ff,
                    experts: (0..experts)
                        .map(|e| watt_rl_sdk::deltanet::MoeExpert {
                            w1: (0..moe_ff * h)
                                .map(|i| (((i + e * 13 + l * 5) % 15) as f32 - 7.0) * 0.007)
                                .collect(),
                            b1: vec![0.01; moe_ff],
                            w2: (0..h * moe_ff)
                                .map(|i| (((i + e * 19 + l * 3) % 15) as f32 - 7.0) * 0.007)
                                .collect(),
                            b2: vec![-0.005; h],
                        })
                        .collect(),
                })
            })
            .collect(),
        heads: vec![
            watt_rl_sdk::DecisionHead::with_kind(
                "win",
                watt_rl_sdk::HeadKind::BinarySigmoid,
                2,
                h,
                (0..2 * h).map(|i| ((i % 7) as f32 - 3.0) * 0.015).collect(),
                vec![0.0, 0.1],
            )
            .unwrap(),
            watt_rl_sdk::DecisionHead::with_kind(
                "act",
                watt_rl_sdk::HeadKind::Discrete,
                3,
                h,
                (0..3 * h).map(|i| ((i % 5) as f32 - 2.0) * 0.015).collect(),
                vec![0.1, -0.1, 0.2],
            )
            .unwrap(),
        ],
        critic_w: Vec::new(),
        critic_b: Vec::new(),
        event: None,
    };
    let mut mg = watt_rl_sdk::MultiHeadPolicy::new(
        1,
        h,
        layers,
        (0..h).map(|i| ((i % 9) as f32 - 4.0) * 0.015).collect(),
        vec![0.01; h],
        (0..layers)
            .map(|l| {
                (0..3 * h * h)
                    .map(|i| (((i + l * 23) % 13) as f32 - 6.0) * 0.008)
                    .collect()
            })
            .collect(),
        vec![vec![0.01; 3 * h]; layers],
        dn.heads.clone(),
        Vec::new(),
        0.0,
    )
    .unwrap();
    mg.loops = 2;

    // Attach Q-head (`q.1.{weight,bias}`) to both checkpoints to verify tight Q-head parity.
    let attach_q = |raw: Vec<u8>| -> Vec<u8> {
        let hdr_len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let hdr_str = std::str::from_utf8(&raw[8..8 + hdr_len]).unwrap();
        let data = &raw[8 + hdr_len..];
        let qw: Vec<f32> = (0..h * 3)
            .map(|i| (((i * 19 + 5) % 17) as f32 - 8.0) * 0.012)
            .collect();
        let qb = [0.05f32, -0.02, 0.08];
        let qw_off = data.len();
        let qw_end = qw_off + qw.len() * 4;
        let qb_off = qw_end;
        let qb_end = qb_off + qb.len() * 4;
        let inject = format!(
            ",\"{}\":{{\"dtype\":\"F32\",\"shape\":[{h},3],\"data_offsets\":[{qw_off},{qw_end}]}},\
             \"{}\":{{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[{qb_off},{qb_end}]}}}}",
            key::q_weight(1),
            key::q_bias(1)
        );
        let new_hdr = format!("{}{inject}", &hdr_str[..hdr_str.len() - 1]);
        let mut out = Vec::with_capacity(8 + new_hdr.len() + qb_end);
        out.extend_from_slice(&(new_hdr.len() as u64).to_le_bytes());
        out.extend_from_slice(new_hdr.as_bytes());
        out.extend_from_slice(data);
        for v in qw.iter().chain(&qb) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    };
    let dn_bytes = attach_q(dn.to_safetensors_bytes(&spec.input_schema()));
    let mg_bytes = attach_q(mg.to_safetensors_bytes(&spec.input_schema()));

    let wave16: Vec<Row> = (1..=16u64)
        .map(|ent| Row {
            entity: ent,
            ts_ms: 5_000,
            x: (ent as f32 - 8.5) * 0.25,
        })
        .collect();

    for (label, bytes) in [
        ("DeltaNet+MoE H=256", &dn_bytes),
        ("MinGRU H=256 L=2 loops=2", &mg_bytes),
    ] {
        let f32_m = Mind::new(&spec, bytes, 64).unwrap();
        let q_seq = Mind::from_spec(&spec, 64).with_bf16_weights(true);
        q_seq.install(bytes).unwrap();
        let q_in_place = Mind::new(&spec, bytes, 64).unwrap().with_bf16_weights(true);
        let q_par = Mind::new(&spec, bytes, 64)
            .unwrap()
            .with_bf16_weights(true)
            .with_member_threads(4);

        // Warm slots & scratch buffers across 2 waves.
        for _ in 0..2 {
            f32_m.observe_wave(&wave16).unwrap();
            q_seq.observe_wave(&wave16).unwrap();
            q_in_place.observe_wave(&wave16).unwrap();
            q_par.observe_wave(&wave16).unwrap();
        }

        let (hf, hs, hi, hp) = (
            f32_m.head("win").unwrap(),
            q_seq.head("win").unwrap(),
            q_in_place.head("win").unwrap(),
            q_par.head("win").unwrap(),
        );
        let (af, as_, ai, ap) = (
            f32_m.act("act").unwrap(),
            q_seq.act("act").unwrap(),
            q_in_place.act("act").unwrap(),
            q_par.act("act").unwrap(),
        );
        let (mut max_p, mut max_q, mut max_l) = (0.0f32, 0.0f32, 0.0f32);
        for ent in 1..=16u64 {
            let pf = f32_m.p(hf, ent).unwrap();
            let ps = q_seq.p(hs, ent).unwrap();
            let pi = q_in_place.p(hi, ent).unwrap();
            let pp = q_par.p(hp, ent).unwrap();
            assert_eq!(
                pi.to_bits(),
                ps.to_bits(),
                "{label}: install vs in-place mismatch"
            );
            assert_eq!(pp.to_bits(), ps.to_bits(), "{label}: t=4 vs t=1 mismatch");
            max_p = max_p.max((pf - ps).abs());

            let (mut qf, mut qs, mut qp) = ([0.0f32; 3], [0.0f32; 3], [0.0f32; 3]);
            f32_m.q(af, ent, &mut qf).unwrap();
            q_seq.q(as_, ent, &mut qs).unwrap();
            q_par.q(ap, ent, &mut qp).unwrap();
            assert_eq!(
                qp.map(f32::to_bits),
                qs.map(f32::to_bits),
                "{label}: Q t=4 vs t=1"
            );
            for k in 0..3 {
                max_q = max_q.max((qf[k] - qs[k]).abs());
            }

            let (mut lf, mut ls, mut li) = ([0.0f32; 3], [0.0f32; 3], [0.0f32; 3]);
            f32_m.logits(af, ent, &mut lf).unwrap();
            q_seq.logits(as_, ent, &mut ls).unwrap();
            q_in_place.logits(ai, ent, &mut li).unwrap();
            assert_eq!(li.map(f32::to_bits), ls.map(f32::to_bits));
            for k in 0..3 {
                max_l = max_l.max((lf[k] - ls[k]).abs());
            }
        }
        assert!(
            max_p < 5e-3 && max_q < 1e-2 && max_l < 1.5e-2,
            "{label} INT8 parity too loose: max_p={max_p}, max_q={max_q}, max_l={max_l}"
        );

        // Zero hot-path allocs + 0-ULP parity on B=1 (RowAssist) and B=2, 3, 16 waves!
        let ev1 = Row {
            entity: 7,
            ts_ms: 9_000,
            x: 0.42,
        };
        let (r1, a1) = count(|| q_par.observe(&ev1));
        r1.unwrap();
        q_seq.observe(&ev1).unwrap();
        assert_eq!(a1, 0, "{label}: B=1 observe must allocate 0 bytes");
        assert_eq!(
            q_par.p(hp, 7).map(f32::to_bits),
            q_seq.p(hs, 7).map(f32::to_bits),
            "{label}: B=1 RowAssist 0-ULP mismatch"
        );
        for b_len in [2usize, 3, 16] {
            let (rw, aw) = count(|| q_par.observe_wave(&wave16[..b_len]));
            rw.unwrap();
            q_seq.observe_wave(&wave16[..b_len]).unwrap();
            assert_eq!(aw, 0, "{label}: B={b_len} wave must allocate 0 bytes");
            for ent in 1..=b_len as u64 {
                assert_eq!(
                    q_par.p(hp, ent).map(f32::to_bits),
                    q_seq.p(hs, ent).map(f32::to_bits),
                    "{label}: B={b_len} ent={ent} 0-ULP mismatch"
                );
            }
        }
    }
}

#[test]
fn q_std_epistemic_lcb_single_and_law_of_total_variance_ensemble() {
    assert_installed();
    let spec = test_spec();
    let h = 8usize;
    let sp = |z: f32| z.max(0.0) + (-z.abs()).exp().ln_1p();

    let input = spec.input_schema();
    let schema_esc = input.to_json().replace('\\', "\\\\").replace('"', "\\\"");
    let build_st = |tensors: &[(String, Vec<usize>, Vec<f32>)]| -> Vec<u8> {
        let hdr = format!(
            "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"1\",\"hidden\":\"{h}\",\
             \"layers\":\"1\",\"loops\":\"1\",\"head_names\":\"win,act\",\
             \"head_kinds\":\"binary,discrete\",\"{}\":\"{schema_esc}\"",
            key::INPUT_SCHEMA
        );
        encode_safetensors(hdr, tensors)
    };

    // Helper: build MinGRU champion with constant Q and optional constant q_std (via zero weights + bias).
    let make_mingru =
        |q_b: Option<[f32; 3]>, q_std_b: Option<[f32; 3]>, act_b: [f32; 3]| -> Vec<u8> {
            let mut t = vec![
                ("enc.weight".into(), vec![1, h], vec![0.1; h]),
                ("enc.bias".into(), vec![h], vec![0.05; h]),
                (
                    "layers.0.mingru.weight".into(),
                    vec![h, 3 * h],
                    vec![0.02; 3 * h * h],
                ),
                ("layers.0.mingru.bias".into(), vec![3 * h], vec![0.0; 3 * h]),
                (key::actor_weight(0), vec![h, 2], vec![0.1; 2 * h]),
                (key::actor_bias(0), vec![2], vec![0.0, 0.2]),
                (key::actor_weight(1), vec![h, 3], vec![0.0; 3 * h]),
                (key::actor_bias(1), vec![3], act_b.to_vec()),
            ];
            if let Some(qb) = q_b {
                t.push((key::q_weight(1), vec![h, 3], vec![0.0; 3 * h]));
                t.push((key::q_bias(1), vec![3], qb.to_vec()));
            }
            if let Some(sb) = q_std_b {
                t.push((key::q_std_weight(1), vec![h, 3], vec![0.0; 3 * h]));
                t.push((key::q_std_bias(1), vec![3], sb.to_vec()));
            }
            build_st(&t)
        };

    // 1. Validation: q_std without q fails loud; q_std on non-act head fails loud.
    let bad_no_q = make_mingru(None, Some([0.0, 0.0, 0.0]), [0.0, 0.0, 0.0]);
    assert!(Mind::new(&spec, &bad_no_q, 16)
        .err()
        .expect("q_std without q must fail")
        .to_string()
        .contains("q_std without q"));

    let bad_non_act_t = vec![
        ("enc.weight".into(), vec![1, h], vec![0.1; h]),
        ("enc.bias".into(), vec![h], vec![0.05; h]),
        (
            "layers.0.mingru.weight".into(),
            vec![h, 3 * h],
            vec![0.02; 3 * h * h],
        ),
        ("layers.0.mingru.bias".into(), vec![3 * h], vec![0.0; 3 * h]),
        (key::actor_weight(0), vec![h, 2], vec![0.1; 2 * h]),
        (key::actor_bias(0), vec![2], vec![0.0, 0.2]),
        (key::q_std_weight(0), vec![h, 2], vec![0.0; 2 * h]),
        (key::q_std_bias(0), vec![2], vec![0.0, 0.0]),
        (key::actor_weight(1), vec![h, 3], vec![0.0; 3 * h]),
        (key::actor_bias(1), vec![3], vec![0.0, 0.0, 0.0]),
    ];
    let bad_non_act = build_st(&bad_non_act_t);
    assert!(Mind::new(&spec, &bad_non_act, 16)
        .err()
        .expect("q_std on non-act head must fail")
        .to_string()
        .contains("q_std"));

    // 2. Backwards compatibility: single model without q_std uses actor logits and returns q_std=None.
    let plain_bytes = make_mingru(Some([0.2, 0.9, -0.1]), None, [3.0, 1.0, 0.0]);
    let plain = Mind::new(&spec, &plain_bytes, 16)
        .unwrap()
        .with_ensemble_beta(2.0);
    let act_p = plain.act("act").unwrap();
    let ev = Row {
        entity: 1,
        ts_ms: 1_000,
        x: 0.5,
    };
    plain.observe(&ev).unwrap();
    let mut buf = [0.0f32; 3];
    assert_eq!(plain.q_std(act_p, 1, &mut buf), None);
    assert_eq!(plain.choose(act_p, 1, &mut buf), Some(0));
    assert!((buf[0] - 3.0).abs() < 1e-6 && (buf[1] - 1.0).abs() < 1e-6);

    // 3. Single model WITH q_std: LCB = q - beta * softplus(q_std), zero allocs on hot path!
    // Action 1 has higher mean Q (0.8 vs 0.5) but much higher epistemic uncertainty!
    let raw_std = [-4.0f32, 0.5, -2.0];
    let s_exp = [sp(raw_std[0]), sp(raw_std[1]), sp(raw_std[2])];
    let q0 = [0.5f32, 0.8, 0.1];
    let single_bytes = make_mingru(Some(q0), Some(raw_std), [0.0, 0.0, 5.0]);
    let single = Mind::new(&spec, &single_bytes, 16)
        .unwrap()
        .with_ensemble_beta(0.0);
    let act_s = single.act("act").unwrap();
    single.observe(&ev).unwrap();
    // Warm & check 0-alloc q_std + choose + decide.
    let (res_qs, allocs_qs) = count(|| single.q_std(act_s, 1, &mut buf));
    assert_eq!(res_qs, Some(3));
    assert_eq!(allocs_qs, 0);
    for a in 0..3 {
        assert!((buf[a] - s_exp[a]).abs() < 1e-6 && buf[a] >= 0.0);
    }
    // At beta=0.0, action 1 wins (0.8 > 0.5).
    let (ch0, allocs_ch) = count(|| single.choose(act_s, 1, &mut buf));
    assert_eq!(allocs_ch, 0);
    assert_eq!(ch0, Some(1));
    for a in 0..3 {
        assert!((buf[a] - q0[a]).abs() < 1e-6);
    }
    // At beta=1.0, LCB[1] = 0.8 - sp(0.5) ≈ -0.174 < LCB[0] = 0.5 - sp(-4.0) ≈ 0.482 -> action 0 wins!
    single.set_ensemble_beta(1.0);
    assert_eq!(single.choose(act_s, 1, &mut buf), Some(0));
    for a in 0..3 {
        let want = q0[a] - 1.0 * s_exp[a];
        assert!(
            (buf[a] - want).abs() < 1e-6,
            "a={a}: got {} want {want}",
            buf[a]
        );
    }
    let mut rng = watt_rl_sdk::Rng::from_seed(7);
    let (dec, allocs_dec) = count(|| single.decide(act_s, 1, 0.0, &mut rng, &mut buf));
    assert_eq!(allocs_dec, 0);
    assert_eq!(dec.unwrap().index, 0);
    for a in 0..3 {
        assert!((buf[a] - (q0[a] - s_exp[a])).abs() < 1e-6);
    }

    // 4. WTENS01 multi-member ensemble: exact Law of Total Variance!
    //    sigma_total = sqrt(Var_m(q_m) + Mean_m(q_std_m^2)).
    let q_m0 = [0.4f32, 1.0, 0.2];
    let q_m1 = [0.6f32, 0.6, 0.2];
    let raw_s0 = [-2.0f32, 0.2, -3.0];
    let raw_s1 = [-1.0f32, 0.8, -3.0];
    let m0 = make_mingru(Some(q_m0), Some(raw_s0), [0.0; 3]);
    let m1 = make_mingru(Some(q_m1), Some(raw_s1), [0.0; 3]);
    let bundle = watt_rl_sdk::pack_ensemble(&[&m0, &m1]).unwrap();
    let beta = 1.25f32;
    let ens = Mind::new(&spec, &bundle, 16)
        .unwrap()
        .with_ensemble_beta(beta);
    let act_e = ens.act("act").unwrap();
    ens.observe_wave(std::slice::from_ref(&ev)).unwrap();
    let mut ens_scores = [0.0f32; 3];
    let (ens_choice, allocs_ens) = count(|| ens.choose(act_e, 1, &mut ens_scores));
    assert_eq!(allocs_ens, 0);
    for a in 0..3 {
        let mu = 0.5 * (q_m0[a] + q_m1[a]);
        let var_between = 0.5 * ((q_m0[a] - mu).powi(2) + (q_m1[a] - mu).powi(2));
        let var_within = 0.5 * (sp(raw_s0[a]).powi(2) + sp(raw_s1[a]).powi(2));
        let sigma_total = (var_between + var_within).sqrt();
        let want_lcb = mu - beta * sigma_total;
        assert!(
            (ens_scores[a] - want_lcb).abs() < 1e-5,
            "WTENS01 LTV a={a}: got {} want {want_lcb}",
            ens_scores[a]
        );
    }
    // Action 2 has Var_between == 0 (q_m0 == q_m1 == 0.2) yet STILL gets penalized by q_std!
    assert!(ens_scores[2] < 0.2 - 1e-3);
    assert_eq!(ens_choice, Some(0));

    // 5. Mixed ensemble (member 0 has q_std, member 1 lacks q_std -> sigma_1 = 0).
    let m1_plain = make_mingru(Some(q_m1), None, [0.0; 3]);
    let mixed_bundle = watt_rl_sdk::pack_ensemble(&[&m0, &m1_plain]).unwrap();
    let mixed = Mind::new(&spec, &mixed_bundle, 16)
        .unwrap()
        .with_ensemble_beta(beta);
    let act_mx = mixed.act("act").unwrap();
    mixed.observe(&ev).unwrap();
    mixed.choose(act_mx, 1, &mut ens_scores).unwrap();
    for a in 0..3 {
        let mu = 0.5 * (q_m0[a] + q_m1[a]);
        let var_between = 0.5 * ((q_m0[a] - mu).powi(2) + (q_m1[a] - mu).powi(2));
        let var_within = 0.5 * sp(raw_s0[a]).powi(2);
        let want_lcb = mu - beta * (var_between + var_within).sqrt();
        assert!(
            (ens_scores[a] - want_lcb).abs() < 1e-5,
            "Mixed WTENS01 LTV a={a}: got {} want {want_lcb}",
            ens_scores[a]
        );
    }

    // 6. DeltaNet with q_std via observe_wave + bf16/INT8 weights!
    let dn = watt_rl_sdk::deltanet::DeltaNetPolicy {
        obs_dim: 1,
        hidden: 16,
        n_heads: 4,
        num_layers: 1,
        loops: 1,
        attn_every: 0,
        attn_window: 0,
        moe_experts: 0,
        moe_top_k: 0,
        moe_ff: 0,
        moe_pre_norm: false,
        final_norm: true,
        g_logit_cap: None,
        qk_norm: false,
        mhc_params: Vec::new(),
        enc_w: vec![0.05; 16],
        enc_b: vec![0.01; 16],
        layers: vec![watt_rl_sdk::deltanet::DeltaNetLayer {
            w_in: vec![0.02; (3 * 16 + 8) * 16],
            b_in: vec![0.0; 3 * 16 + 8],
            w_out: vec![0.02; 16 * 16],
            b_out: vec![0.0; 16],
        }],
        swa_layers: Vec::new(),
        moe_layers: Vec::new(),
        heads: vec![
            watt_rl_sdk::DecisionHead::with_kind(
                "win",
                watt_rl_sdk::HeadKind::BinarySigmoid,
                2,
                16,
                vec![0.05; 32],
                vec![0.0, 0.1],
            )
            .unwrap(),
            watt_rl_sdk::DecisionHead::with_kind(
                "act",
                watt_rl_sdk::HeadKind::Discrete,
                3,
                16,
                vec![0.0; 48],
                vec![0.0, 0.0, 5.0],
            )
            .unwrap(),
        ],
        critic_w: Vec::new(),
        critic_b: Vec::new(),
        event: None,
    };
    let raw_dn = dn.to_safetensors_bytes(&spec.input_schema());
    let hdr_len = u64::from_le_bytes(raw_dn[..8].try_into().unwrap()) as usize;
    let hdr_str = std::str::from_utf8(&raw_dn[8..8 + hdr_len]).unwrap();
    let data = &raw_dn[8 + hdr_len..];
    let qw = [0.0f32; 16 * 3];
    let qb = q0;
    let sw = [0.0f32; 16 * 3];
    let sb = raw_std;
    let mut off = data.len();
    let mut next_off = |n: usize| {
        let a = off;
        off += n * 4;
        (a, off)
    };
    let (qw0, qw1) = next_off(qw.len());
    let (qb0, qb1) = next_off(qb.len());
    let (sw0, sw1) = next_off(sw.len());
    let (sb0, sb1) = next_off(sb.len());
    let inject = format!(
        ",\"{}\":{{\"dtype\":\"F32\",\"shape\":[16,3],\"data_offsets\":[{qw0},{qw1}]}},\
         \"{}\":{{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[{qb0},{qb1}]}},\
         \"{}\":{{\"dtype\":\"F32\",\"shape\":[16,3],\"data_offsets\":[{sw0},{sw1}]}},\
         \"{}\":{{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[{sb0},{sb1}]}}}}",
        key::q_weight(1),
        key::q_bias(1),
        key::q_std_weight(1),
        key::q_std_bias(1)
    );
    let new_hdr = format!("{}{inject}", &hdr_str[..hdr_str.len() - 1]);
    let mut dn_bytes = Vec::with_capacity(8 + new_hdr.len() + off);
    dn_bytes.extend_from_slice(&(new_hdr.len() as u64).to_le_bytes());
    dn_bytes.extend_from_slice(new_hdr.as_bytes());
    dn_bytes.extend_from_slice(data);
    for v in qw.iter().chain(&qb).chain(&sw).chain(&sb) {
        dn_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let dn_mind = Mind::new(&spec, &dn_bytes, 16)
        .unwrap()
        .with_bf16_weights(true)
        .with_ensemble_beta(1.0);
    let act_dn = dn_mind.act("act").unwrap();
    let wave4: Vec<Row> = (1..=4u64)
        .map(|ent| Row {
            entity: ent,
            ts_ms: 2_000,
            x: 0.25 * ent as f32,
        })
        .collect();
    dn_mind.observe_wave(&wave4).unwrap();
    for ent in 1..=4u64 {
        assert_eq!(dn_mind.choose(act_dn, ent, &mut buf), Some(0));
        for a in 0..3 {
            assert!((buf[a] - (q0[a] - s_exp[a])).abs() < 1e-6);
        }
    }
}

#[test]
fn wtens01_mixed_schema_head_resolution_by_name_11_and_18_heads_zero_alloc() {
    assert_installed();
    let spec = test_spec();
    let input = spec.input_schema();
    let schema_esc = input.to_json().replace('\\', "\\\\").replace('"', "\\\"");
    let h = 8usize;
    let sp = |z: f32| z.max(0.0) + (-z.abs()).exp().ln_1p();

    // Build a MinGRU checkpoint with `n_outcomes` binary heads (`o0..o{n_outcomes-1}`) followed by
    // `"trade"` (at index `n_outcomes`) and `"trade_sell"` (at index `n_outcomes + 1`), plus
    // calibrated `q` and `q_std` on `"trade"`.
    let build_member = |n_outcomes: usize,
                        o0_bias: f32,
                        o12_bias: f32,
                        trade_q: [f32; 3],
                        trade_q_std: Option<[f32; 3]>|
     -> Vec<u8> {
        let mut tensors = vec![
            ("enc.weight".into(), vec![1, h], vec![0.1; h]),
            ("enc.bias".into(), vec![h], vec![0.05; h]),
            (
                "layers.0.mingru.weight".into(),
                vec![h, 3 * h],
                vec![0.02; 3 * h * h],
            ),
            ("layers.0.mingru.bias".into(), vec![3 * h], vec![0.0; 3 * h]),
        ];
        let mut names = Vec::with_capacity(n_outcomes + 2);
        let mut kinds = Vec::with_capacity(n_outcomes + 2);
        for k in 0..n_outcomes {
            names.push(format!("o{k}"));
            kinds.push("binary");
            let b1 = if k == 0 {
                o0_bias
            } else if k == 12 {
                o12_bias
            } else {
                0.0
            };
            tensors.push((key::actor_weight(k), vec![h, 2], vec![0.0; 2 * h]));
            tensors.push((key::actor_bias(k), vec![2], vec![0.0, b1]));
        }
        let trade_idx = n_outcomes;
        let sell_idx = n_outcomes + 1;
        names.push("trade".into());
        kinds.push("discrete");
        tensors.push((key::actor_weight(trade_idx), vec![h, 3], vec![0.0; 3 * h]));
        tensors.push((key::actor_bias(trade_idx), vec![3], vec![0.0; 3]));
        tensors.push((key::q_weight(trade_idx), vec![h, 3], vec![0.0; 3 * h]));
        tensors.push((key::q_bias(trade_idx), vec![3], trade_q.to_vec()));
        if let Some(sb) = trade_q_std {
            tensors.push((key::q_std_weight(trade_idx), vec![h, 3], vec![0.0; 3 * h]));
            tensors.push((key::q_std_bias(trade_idx), vec![3], sb.to_vec()));
        }
        names.push("trade_sell".into());
        kinds.push("discrete");
        tensors.push((key::actor_weight(sell_idx), vec![h, 2], vec![0.0; 2 * h]));
        tensors.push((key::actor_bias(sell_idx), vec![2], vec![0.1, 0.5]));

        let hdr = format!(
            "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"1\",\"hidden\":\"{h}\",\
             \"layers\":\"1\",\"loops\":\"1\",\"head_names\":\"{}\",\"head_kinds\":\"{}\",\
             \"{}\":\"{schema_esc}\"",
            names.join(","),
            kinds.join(","),
            key::INPUT_SCHEMA
        );
        encode_safetensors(hdr, &tensors)
    };

    // v15-shaped 11-head member (`trade` at idx 9) + v17-shaped 18-head member (`trade` at idx 16).
    let q_v15 = [0.4f32, 0.9, 0.1];
    let q_v17 = [0.6f32, 0.5, 0.1];
    let s_v17 = [-2.0f32, 0.4, -3.0];
    let m_v15 = build_member(9, 0.0, 0.0, q_v15, None);
    let m_v17 = build_member(16, 1.0, 2.0, q_v17, Some(s_v17));

    let beta = 1.25f32;
    let ev = Row {
        entity: 42,
        ts_ms: 1_000,
        x: 0.5,
    };

    // Verify BOTH member orderings (`[v15, v17]` and `[v17, v15]`) across WTENS01 bundle open,
    // hot-reload install, and Mind::from_members!
    for (label, first, second, v15_slot, v17_slot) in [
        ("v15_first", &m_v15, &m_v17, 0usize, 1usize),
        ("v17_first", &m_v17, &m_v15, 1usize, 0usize),
    ] {
        let bundle = watt_rl_sdk::pack_ensemble(&[first.as_slice(), second.as_slice()]).unwrap();
        let m_open = Mind::new(&spec, &bundle, 16)
            .unwrap()
            .with_ensemble_beta(beta);
        let m_install = Mind::from_spec(&spec, 16).with_ensemble_beta(beta);
        m_install.install(&bundle).unwrap();
        let m_combined = Mind::from_members(vec![
            Mind::new(&spec, first, 16).unwrap(),
            Mind::new(&spec, second, 16).unwrap(),
        ])
        .unwrap()
        .with_ensemble_beta(beta);

        for mind in [&m_open, &m_install, &m_combined] {
            let trade = mind.act("trade").unwrap_or_else(|| {
                panic!("{label}: Mind::act(\"trade\") must resolve across 11+18 heads")
            });
            let sell = mind
                .act("trade_sell")
                .unwrap_or_else(|| panic!("{label}: Mind::act(\"trade_sell\") must resolve"));
            let h_o0 = mind.head("o0").expect("shared outcome o0 must resolve");
            let h_o12 = mind
                .head("o12")
                .expect("additive outcome o12 (only in 18-head member) must resolve");
            assert_eq!(
                mind.head("trade"),
                None,
                "act head must not resolve as outcome"
            );
            assert_eq!(mind.act("o0"), None, "outcome head must not resolve as act");

            mind.observe(&ev).unwrap();

            // Per-member Q and q_std work with the single unified `trade` handle!
            let (mut qb15, mut qb17, mut sb17) = ([0.0f32; 3], [0.0f32; 3], [0.0f32; 3]);
            assert_eq!(
                mind.member(v15_slot).unwrap().q(trade, 42, &mut qb15),
                Some(3)
            );
            assert_eq!(
                mind.member(v17_slot).unwrap().q(trade, 42, &mut qb17),
                Some(3)
            );
            assert_eq!(
                mind.member(v15_slot).unwrap().q_std(trade, 42, &mut sb17),
                None
            );
            assert_eq!(
                mind.member(v17_slot).unwrap().q_std(trade, 42, &mut sb17),
                Some(3)
            );
            for a in 0..3 {
                assert!((qb15[a] - q_v15[a]).abs() < 1e-6);
                assert!((qb17[a] - q_v17[a]).abs() < 1e-6);
                assert!((sb17[a] - sp(s_v17[a])).abs() < 1e-6);
            }

            // Ensemble choose + Law of Total Variance LCB with 0 hot-path allocs!
            let mut scores = [0.0f32; 3];
            let (choice, allocs_ch) = count(|| mind.choose(trade, 42, &mut scores));
            assert_eq!(allocs_ch, 0, "{label}: mixed-schema choose must be 0-alloc");
            for a in 0..3 {
                let mu = 0.5 * (q_v15[a] + q_v17[a]);
                let var_between = 0.5 * ((q_v15[a] - mu).powi(2) + (q_v17[a] - mu).powi(2));
                let var_within = 0.5 * sp(s_v17[a]).powi(2);
                let want = mu - beta * (var_between + var_within).sqrt();
                assert!(
                    (scores[a] - want).abs() < 1e-5,
                    "{label} a={a}: got {} want {want}",
                    scores[a]
                );
            }
            assert_eq!(choice, Some(0));

            let mut sell_scores = [0.0f32; 2];
            assert_eq!(mind.choose(sell, 42, &mut sell_scores), Some(1));

            // Shared outcome o0 averages both members (sigmoid(0)=0.5 and sigmoid(1)≈0.7310586).
            let (p0, allocs_p0) = count(|| mind.p(h_o0, 42));
            assert_eq!(allocs_p0, 0);
            let want_p0 = 0.5 * (0.5 + 1.0 / (1.0 + (-1.0f32).exp()));
            assert!((p0.unwrap() - want_p0).abs() < 1e-5);

            // Additive-only outcome o12 cleanly scores from the 18-head member (sigmoid(2)≈0.880797).
            let (p12, allocs_p12) = count(|| mind.p(h_o12, 42));
            assert_eq!(allocs_p12, 0);
            let want_p12 = 1.0 / (1.0 + (-2.0f32).exp());
            assert!((p12.unwrap() - want_p12).abs() < 1e-5);
        }
    }
}

#[test]
fn zero_paged_flat_mingru_slab_k8_large_capacity_zero_alloc_and_bit_exact() {
    use watt_rl_sdk::{DecisionHead, HeadKind, MultiHeadPolicy};
    assert_installed();
    let spec = test_spec();
    let input = spec.input_schema();
    // Build a K=8 MinGRU (H=256, L=4) WTENS01 with `max_entities = 16_384` (1,024 slots/shard).
    // Before flat zero-paged `ShardStates::MinGru`, `Shard::ensure` faulted 6 * 16_384 * 8 = 786k
    // small `Vec`s (`~1.6 GiB` RSS even with 16 active entities); with one contiguous `calloc`/`mmap`
    // slab per shard (`(L+1)*H` only, `-55%` per live slot) + zero-paged `cache`/`ctx_*`, untouched
    // slots stay on the OS zero page while `observe(new entity)` and `observe_wave` stay 0-alloc.
    let (h, layers) = (256usize, 4usize);
    let heads = vec![
        DecisionHead::with_kind(
            "win",
            HeadKind::BinarySigmoid,
            1,
            h,
            vec![0.01; h],
            vec![0.1],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "act",
            HeadKind::Discrete,
            3,
            h,
            vec![0.01; 3 * h],
            vec![0.0; 3],
        )
        .unwrap(),
    ];
    let mg = MultiHeadPolicy::new(
        1,
        h,
        layers,
        vec![0.02; h],
        vec![0.0; h],
        vec![vec![0.005; 3 * h * h]; layers],
        vec![vec![0.01; 3 * h]; layers],
        heads,
        Vec::new(),
        0.0,
    )
    .unwrap();
    let single = mg.to_safetensors_bytes(&input);
    let members: Vec<&[u8]> = vec![single.as_slice(); 8];
    let wtens = pack_ensemble(&members).expect("pack K=8 WTENS01");

    let mind = Mind::new(&spec, &wtens, 16_384).expect("install K=8 WTENS01");
    let ref_m = Mind::new(&spec, &single, 512).expect("install K=1 ref");
    let h_ens = mind.head("win").unwrap();
    let h_ref = ref_m.head("win").unwrap();

    // Warm up 128 entities so all 16 shards are initialized, then verify unseen entity + wave
    // stay strictly 0-alloc and 0-ULP bit-exact.
    for e in 1..=128u64 {
        let ev = Row {
            entity: e,
            ts_ms: 1_000,
            x: (e as f32) * 0.01,
        };
        mind.observe(&ev).unwrap();
        ref_m.observe(&ev).unwrap();
    }
    let unseen = Row {
        entity: 999_999,
        ts_ms: 2_000,
        x: 0.37,
    };
    let (res, allocs_new) = count(|| mind.observe(&unseen));
    res.unwrap();
    ref_m.observe(&unseen).unwrap();
    assert_eq!(allocs_new, 0, "observe(new entity) must stay 0-alloc");
    assert_eq!(
        mind.member(1).unwrap().p(h_ens, 999_999).map(f32::to_bits),
        ref_m.p(h_ref, 999_999).map(f32::to_bits),
        "K=8 peer 1 flat-slab MinGRU must match K=1 reference bit-for-bit"
    );
    assert!(
        (mind.p(h_ens, 999_999).unwrap() - ref_m.p(h_ref, 999_999).unwrap()).abs() < 1e-6,
        "K=8 ensemble average must match K=1 reference"
    );

    let wave: Vec<Row> = (1..=16u64)
        .map(|e| Row {
            entity: e,
            ts_ms: 3_000,
            x: -0.25 + (e as f32) * 0.03,
        })
        .collect();
    // First wave warms WaveScratch; second wave must be strictly 0-alloc and 0-ULP bit-exact.
    mind.observe_wave(&wave).unwrap();
    ref_m.observe_wave(&wave).unwrap();
    let wave2: Vec<Row> = (1..=16u64)
        .map(|e| Row {
            entity: e,
            ts_ms: 4_000,
            x: 0.15 - (e as f32) * 0.02,
        })
        .collect();
    let (rw, allocs_wave) = count(|| mind.observe_wave(&wave2));
    rw.unwrap();
    ref_m.observe_wave(&wave2).unwrap();
    assert_eq!(allocs_wave, 0, "warm K=8 observe_wave must stay 0-alloc");
    for e in 1..=16u64 {
        assert_eq!(
            mind.member(1).unwrap().p(h_ens, e).map(f32::to_bits),
            ref_m.p(h_ref, e).map(f32::to_bits),
            "wave entity {e} peer 1 must match K=1 reference bit-for-bit"
        );
        assert!(
            (mind.p(h_ens, e).unwrap() - ref_m.p(h_ref, e).unwrap()).abs() < 1e-6,
            "wave entity {e} ensemble average must match K=1 reference"
        );
    }
}

/// `v0.12.17`: Lazy geometric `bf16` SWA KV-cache (`0 -> 4 -> 16 -> 64 -> window`), `f32`
/// DeltaNet `S` long-horizon stability (1,000 steps), CLOCK shrink-on-reset, and `Mind::evict`.
#[test]
fn deltanet_swa_lazy_bf16_kv_growth_evict_and_long_horizon_parity() {
    use watt_rl_sdk::deltanet::{DeltaNetLayer, DeltaNetPolicy, DeltaNetState, SwaLayer};
    use watt_rl_sdk::{DecisionHead, HeadKind};
    assert_installed();

    let (obs_dim, h, n_heads, layers, attn_every, attn_window) =
        (4usize, 64usize, 4usize, 4usize, 2usize, 256usize);
    let d = h / n_heads;
    let w_in_dim = 3 * h + 2 * n_heads;
    let mut dn_layers = Vec::with_capacity(layers);
    let mut swa_layers = Vec::with_capacity(layers);
    for l in 0..layers {
        let s = (l + 1) as f32;
        if (l + 1) % attn_every == 0 {
            dn_layers.push(DeltaNetLayer::default());
            let qkv_w: Vec<f32> = (0..3 * h * h)
                .map(|i| ((i as f32 * 0.017 + s) * 0.7).sin() * 0.08)
                .collect();
            let w_out: Vec<f32> = (0..h * h)
                .map(|i| ((i as f32 * 0.023 + s) * 0.9).cos() * 0.08)
                .collect();
            swa_layers.push(Some(SwaLayer {
                qkv_w,
                qkv_b: vec![0.01; 3 * h],
                w_out,
                b_out: vec![0.0; h],
            }));
        } else {
            let w_in: Vec<f32> = (0..w_in_dim * h)
                .map(|i| ((i as f32 * 0.013 + s) * 0.5).sin() * 0.08)
                .collect();
            let mut b_in = vec![0.0f32; w_in_dim];
            // Push decay gate g = sigmoid(g_logit + 2.0) close to 0.985 so long-horizon S matters.
            for g in &mut b_in[3 * h + n_heads..] {
                *g = 2.2;
            }
            let w_out: Vec<f32> = (0..h * h)
                .map(|i| ((i as f32 * 0.019 + s) * 0.6).cos() * 0.08)
                .collect();
            dn_layers.push(DeltaNetLayer {
                w_in,
                b_in,
                w_out,
                b_out: vec![0.0; h],
            });
            swa_layers.push(None);
        }
    }
    let pol = DeltaNetPolicy {
        obs_dim,
        hidden: h,
        n_heads,
        num_layers: layers,
        loops: 1,
        attn_every,
        attn_window,
        moe_experts: 0,
        moe_top_k: 0,
        moe_ff: 0,
        moe_pre_norm: false,
        final_norm: false,
        g_logit_cap: None,
        qk_norm: false,
        mhc_params: Vec::new(),
        enc_w: (0..h * obs_dim)
            .map(|i| ((i as f32) * 0.29).sin() * 0.2)
            .collect(),
        enc_b: vec![0.0; h],
        layers: dn_layers,
        swa_layers,
        moe_layers: vec![None; layers],
        heads: vec![
            DecisionHead::with_kind(
                "win",
                HeadKind::BinarySigmoid,
                1,
                h,
                (0..h).map(|i| ((i as f32) * 0.11).cos() * 0.25).collect(),
                vec![0.05],
            )
            .unwrap(),
            DecisionHead::with_kind(
                "act",
                HeadKind::Discrete,
                3,
                h,
                (0..3 * h)
                    .map(|i| ((i as f32) * 0.13).sin() * 0.2)
                    .collect(),
                vec![0.0; 3],
            )
            .unwrap(),
        ],
        critic_w: Vec::new(),
        critic_b: Vec::new(),
        event: None,
    };

    // 1. Verify exact lazy geometric SWA KV growth (`0 -> 4 -> 16 -> 64 -> 256`) and reset shrink!
    let mut st = DeltaNetState::for_policy(&pol);
    assert_eq!(st.swa_cap, 0);
    assert_eq!(st.swa_k.capacity(), 0);
    assert_eq!(st.swa_v.capacity(), 0);

    let num_swa = 2usize;
    let eager_f32_kv_bytes = 2 * num_swa * attn_window * h * std::mem::size_of::<f32>();
    for step in 1..=270usize {
        let obs = [
            (step as f32 * 0.07).sin(),
            (step as f32 * 0.11).cos(),
            (step as f32 * 0.03).sin() * 0.5,
            0.25,
        ];
        pol.step_trunk(&obs, &mut st);
        let expected_cap = match step {
            1..=4 => 4,
            5..=16 => 16,
            17..=64 => 64,
            _ => 256,
        };
        assert_eq!(st.swa_cap, expected_cap, "step {step} swa_cap mismatch");
        assert_eq!(st.swa_len[0], step.min(attn_window));
        if step == 1 {
            let kv_bytes = (st.swa_k.capacity() + st.swa_v.capacity()) * std::mem::size_of::<u16>();
            // 256 -> 4 (64x) * f32 -> bf16 (2x) = 128x smaller SWA KV on event #1!
            assert_eq!(kv_bytes * 128, eager_f32_kv_bytes);
        }
        if step == 256 {
            let kv_bytes = (st.swa_k.capacity() + st.swa_v.capacity()) * std::mem::size_of::<u16>();
            // At full window=256, bf16 SWA KV is exactly 2x smaller than f32.
            assert_eq!(kv_bytes * 2, eager_f32_kv_bytes);
        }
    }
    // `reset()` (used on CLOCK eviction) shrinks SWA KV back to 0 so 256-slot slabs aren't pinned!
    st.reset();
    assert_eq!(st.swa_cap, 0);
    assert_eq!(st.swa_k.capacity(), 0);
    assert_eq!(st.swa_v.capacity(), 0);

    // 2. Long-horizon (1,000-step) DeltaNet `f32 S` vs `bf16 S` drift check:
    //    Verify `f32 S + bf16 SWA KV` stays finite and tightly calibrated over 1,000 steps, while
    //    quantizing recurrent `S` to `bf16` each step accumulates measurable drift under g ≈ 0.985.
    let mut st_f32_s = DeltaNetState::for_policy(&pol);
    let mut st_bf16_s = DeltaNetState::for_policy(&pol);
    let mut max_s_drift = 0.0f32;
    let to_bf16_rt = |x: f32| -> f32 {
        let bits = x.to_bits();
        let round = 0x7fffu32 + ((bits >> 16) & 1);
        let b = (bits.wrapping_add(round) >> 16) as u16;
        f32::from_bits(u32::from(b) << 16)
    };
    for step in 0..1_000usize {
        let obs = [
            (step as f32 * 0.031).sin(),
            (step as f32 * 0.019).cos(),
            (step as f32 * 0.007).sin() * 0.4,
            0.15,
        ];
        pol.step_trunk(&obs, &mut st_f32_s);
        pol.step_trunk(&obs, &mut st_bf16_s);
        // Simulate storing S in bf16 at the end of each recurrent step.
        for v in &mut st_bf16_s.s {
            *v = to_bf16_rt(*v);
        }
        assert!(st_f32_s.x.iter().all(|v| v.is_finite()));
        for (a, b) in st_f32_s.x.iter().zip(&st_bf16_s.x) {
            max_s_drift = max_s_drift.max((a - b).abs());
        }
    }
    assert!(
        st_f32_s.s.len() == 2 * n_heads * d * d && st_f32_s.s.iter().all(|v| v.is_finite()),
        "1000-step f32 DeltaNet S must stay finite"
    );
    assert!(
        max_s_drift > 1e-5,
        "expected measurable 1000-step bf16 S accumulation drift (got {max_s_drift}), confirming f32 S is kept for exact long-horizon recurrence"
    );

    // 3. `Mind::evict(entity)` across K=4 DeltaNet+SWA ensemble: drops evicted entity, reclaims
    //    memory, preserves active entities bit-for-bit, and reuses freed slot cleanly!
    let spec = test_spec();
    let input = spec.input_schema();
    // Build a 1-obs DeltaNet+SWA policy matching `test_spec()`.
    let pol1 = DeltaNetPolicy {
        obs_dim: 1,
        enc_w: vec![0.15; h],
        enc_b: vec![0.0; h],
        ..pol.clone()
    };
    let single = pol1.to_safetensors_bytes(&input);
    let wtens = pack_ensemble(&[&single, &single, &single, &single]).expect("pack K=4");
    let mind = Mind::new(&spec, &wtens, 512).expect("install K=4 DeltaNet+SWA");
    let h_win = mind.head("win").unwrap();

    // Observe 1 active entity (20 events) + 64 one-off wallet entities (1 event each).
    for t in 0..20i64 {
        mind.observe(&Row {
            entity: 1,
            ts_ms: 1_000 + t * 100,
            x: (t as f32) * 0.05,
        })
        .unwrap();
    }
    let active_p_before = mind.p(h_win, 1).unwrap();
    for w in 100..164u64 {
        mind.observe(&Row {
            entity: w,
            ts_ms: 5_000 + w as i64,
            x: 0.2,
        })
        .unwrap();
        assert!(mind.p(h_win, w).is_some());
    }
    // Evict all 64 one-off wallet entities.
    for w in 100..164u64 {
        assert!(mind.evict(w), "first evict({w}) must return true");
        assert!(!mind.evict(w), "second evict({w}) must return false");
        assert!(
            mind.p(h_win, w).is_none(),
            "evicted entity {w} must be gone"
        );
    }
    // Active entity 1 is untouched bit-for-bit!
    assert_eq!(
        mind.p(h_win, 1).unwrap().to_bits(),
        active_p_before.to_bits()
    );
    // Re-observing a previously evicted entity starts fresh on a reused slot cleanly.
    mind.observe(&Row {
        entity: 100,
        ts_ms: 9_000,
        x: 0.2,
    })
    .unwrap();
    assert!(mind.p(h_win, 100).is_some());
}
