//! Frontier primitives: symlog/TwoHot critics, per-entity serving state, opponent pools with
//! PFSP, and a learned world model served as an `Env` (imagination training).

use std::alloc::System;

use watt_alloc_count::{assert_installed, count as count_allocs, Counting};
use watt_rl_sdk::{
    elo_expected, symexp, symlog, DecisionHead, EntityStates, Env, HeadKind, MultiHeadPolicy,
    OpponentPool, PfspWeighting, Rng, RuntimePolicy, TwoHot, VecEnv, WorldModelEnv,
    WorldModelHeads,
};

#[global_allocator]
static ALLOC: Counting<System> = Counting(System);

fn wm_policy(obs: usize, actions: usize, hidden: usize) -> RuntimePolicy {
    wm_policy_seeded(obs, actions, hidden, 1.0)
}

fn wm_policy_seeded(obs: usize, actions: usize, hidden: usize, seed: f32) -> RuntimePolicy {
    let w = |n: usize, k: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((((i * 7919) % 97) as f32) / 97.0 - 0.5) * k * seed)
            .collect()
    };
    let s = 1.0 / (hidden as f32).sqrt();
    let inp = obs + actions;
    let heads = vec![
        DecisionHead::with_kind(
            "next_obs",
            HeadKind::Continuous,
            obs,
            hidden,
            w(obs * hidden, s),
            vec![0.0; obs],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "reward",
            HeadKind::Continuous,
            1,
            hidden,
            w(hidden, s),
            vec![0.1],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "done",
            HeadKind::BinarySigmoid,
            1,
            hidden,
            w(hidden, s),
            vec![-50.0],
        )
        .unwrap(),
    ];
    RuntimePolicy::MultiHead(
        MultiHeadPolicy::new(
            inp,
            hidden,
            1,
            w(hidden * inp, 1.0 / (inp as f32).sqrt()),
            vec![0.0; hidden],
            vec![w(3 * hidden * hidden, s)],
            vec![vec![0.0; 3 * hidden]],
            heads,
            Vec::new(),
            0.0,
        )
        .unwrap(),
    )
}

#[test]
fn symlog_twohot_round_trip_and_match_critic_convention() {
    for &x in &[0.0f32, 1.0, -3.5, 120.0, -0.01] {
        assert!(
            (symexp(symlog(x)) - x).abs() <= 1e-3 * x.abs().max(1.0),
            "{x}"
        );
    }
    let th = TwoHot::DEFAULT;
    let mut enc = [0.0f32; 41];
    th.encode(7.25, &mut enc);
    assert!((enc.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(enc.iter().filter(|&&v| v > 0.0).count() <= 2);
    // Decoding near-one-hot logits recovers the encoded value.
    let logits: Vec<f32> = enc
        .iter()
        .map(|&p| if p > 0.0 { 30.0 + p.ln() } else { -30.0 })
        .collect();
    assert!((th.decode_logits(&logits) - 7.25).abs() < 0.05);
}

#[test]
fn entity_states_reset_idle_entities_and_evict_lru_without_allocating_when_warm() {
    assert_installed();
    let pol = wm_policy(4, 2, 8);
    let mut bank = EntityStates::new(3, 300_000);
    let (_, fresh) = bank.get(&pol, 1, 0);
    assert!(fresh);
    let (_, reset) = bank.get(&pol, 1, 100_000);
    assert!(!reset, "within the idle window");
    let (_, reset) = bank.get(&pol, 1, 500_000);
    assert!(reset, "idle > 300 s resets (Quant dormancy)");
    bank.get(&pol, 2, 500_001);
    bank.get(&pol, 3, 500_002);
    assert_eq!(bank.len(), 3);
    // Entity 4 evicts the least recently used (1); 2 and 3 survive.
    bank.get(&pol, 4, 500_003);
    assert_eq!(bank.len(), 3);
    let (_, reset2) = bank.get(&pol, 2, 500_004);
    assert!(!reset2);
    let ((), allocs) = count_allocs(|| {
        for t in 0..1000i64 {
            let _ = bank.get(&pol, 2 + (t % 3) as u64, 600_000 + t);
        }
    });
    assert_eq!(allocs, 0, "warm EntityStates lookups must not allocate");
}

#[test]
fn opponent_pool_pfsp_prefers_hard_opponents_and_updates_elo() {
    let mut pool = OpponentPool::new(3);
    pool.add("gen-1", 1, 900.0);
    pool.add("gen-5", 5, 1000.0);
    pool.add("gen-9", 9, 1300.0);
    let mut rng = Rng::from_seed(11);
    let mut hits = [0usize; 3];
    for _ in 0..5000 {
        hits[pool
            .sample_pfsp(1000.0, PfspWeighting::Hard, &mut rng)
            .unwrap()] += 1;
    }
    assert!(hits[2] > hits[1] && hits[1] > hits[0], "{hits:?}");

    let learner = pool.record_result(1000.0, 2, 1.0);
    assert!(learner > 1000.0 && pool.members[2].elo < 1300.0);
    assert!((elo_expected(1000.0, 1000.0) - 0.5).abs() < 1e-12);

    // Full pool drops the weakest member.
    pool.add("gen-12", 12, 1100.0);
    assert_eq!(pool.members.len(), 3);
    assert!(pool.members.iter().all(|m| m.id != "gen-1"));
    let back = OpponentPool::from_jsonl(&pool.to_jsonl(), 3);
    assert_eq!(back.members, pool.members);
}

#[test]
fn world_model_env_steps_in_imagination_truncates_and_is_zero_alloc() {
    assert_installed();
    let (obs, actions) = (4usize, 3usize);
    let starts: Vec<f32> = (0..obs * 5).map(|i| (i % 7) as f32 / 7.0).collect();
    let heads = WorldModelHeads {
        next_obs: 0,
        reward: 1,
        done: Some(2),
    };
    assert!(WorldModelEnv::new(
        wm_policy(obs, actions, 8),
        heads,
        obs,
        actions + 1,
        10,
        starts.clone()
    )
    .is_err());
    let mut env = WorldModelEnv::new(
        wm_policy(obs, actions, 8),
        heads,
        obs,
        actions,
        6,
        starts.clone(),
    )
    .unwrap();
    assert_eq!(env.spec().obs_dim, obs);
    let mut rng = Rng::from_seed(5);
    let mut o = vec![0.0f32; obs];
    env.reset(&mut rng, &mut o);
    assert!(starts.chunks(obs).any(|s| s == o.as_slice()));
    let mut last = (0.0, false, false);
    let ((), allocs) = count_allocs(|| {
        for t in 0..6 {
            last = env.step(t % 3, &mut rng, &mut o);
        }
    });
    assert_eq!(allocs, 0, "imagination steps must not allocate");
    assert!(o.iter().all(|v| v.is_finite()));
    assert!(last.0.is_finite());
    assert!(!last.1, "done head bias -50 never fires");
    assert!(last.2, "truncated at max_steps");

    // Deterministic: same start + actions -> same trajectory.
    let mut env2 = WorldModelEnv::new(
        wm_policy(obs, actions, 8),
        heads,
        obs,
        actions,
        6,
        starts.clone(),
    )
    .unwrap();
    let (mut r1, mut r2) = (Rng::from_seed(9), Rng::from_seed(9));
    let (mut a, mut b) = (vec![0.0; obs], vec![0.0; obs]);
    env.reset(&mut r1, &mut a);
    env2.reset(&mut r2, &mut b);
    for t in 0..4 {
        let x = env.step(t, &mut r1, &mut a);
        let y = env2.step(t, &mut r2, &mut b);
        assert_eq!(x, y);
        assert_eq!(a, b);
    }

    // Plugs into the vectorized runner used by ppo-cabi cartridges.
    let envs = (0..4)
        .map(|_| {
            WorldModelEnv::new(
                wm_policy(obs, actions, 8),
                heads,
                obs,
                actions,
                6,
                starts.clone(),
            )
            .unwrap()
        })
        .collect();
    let mut venv = VecEnv::new(envs, 7);
    venv.reset_all();
    venv.step_all(&[0, 1, 2, 0]);
    assert!(venv.rewards.iter().all(|r| r.is_finite()));
}

#[test]
fn guide_structures_warmup_surprise_gate_vq_ensemble_and_planning() {
    use watt_rl_sdk::{
        plan_rollouts, EnsembleValueSummary, SurpriseGate, VqCodebook, WorldModelEnsembleEnv,
    };
    assert_installed();
    let (obs, actions) = (4usize, 3usize);

    // Fast-weight / recurrent TTA: replay recent history into a fresh state.
    let pol = wm_policy(obs, actions, 8);
    let mut warm = pol.new_state(1);
    let hist: Vec<Vec<f32>> = (0..20)
        .map(|i| vec![i as f32 / 20.0; obs + actions])
        .collect();
    let ((), allocs) = count_allocs(|| {
        assert_eq!(pol.warmup(&mut warm, hist.iter().map(Vec::as_slice)), 20);
    });
    assert_eq!(allocs, 0);
    let wrong = [vec![0.0f32; 2]];
    assert_eq!(pol.warmup(&mut warm, wrong.iter().map(Vec::as_slice)), 0);

    // Two-speed gate: wakes on disagreement / low LCB, within a budget.
    let mut gate = SurpriseGate::new(0.3, -1.0, 2, 60_000);
    let calm = EnsembleValueSummary {
        mean_value: 1.0,
        std_value: 0.05,
        lcb_value: 0.9,
    };
    let spike = EnsembleValueSummary {
        mean_value: 1.0,
        std_value: 0.8,
        lcb_value: -0.6,
    };
    assert!(!gate.should_wake(&calm, 0));
    assert!(gate.should_wake(&spike, 1));
    assert!(gate.should_wake(&spike, 2));
    assert!(!gate.should_wake(&spike, 3), "budget of 2 per window");
    assert!(gate.should_wake(&spike, 70_000), "new window");

    // VQ codebook: two clusters -> two codes; snapping lands on a code.
    let mut rng = Rng::from_seed(3);
    let data: Vec<f32> = (0..200)
        .flat_map(|i| if i % 2 == 0 { [0.0f32; 4] } else { [1.0f32; 4] })
        .collect();
    let cb = VqCodebook::fit_kmeans(&data, obs, 2, 5, &mut rng).unwrap();
    assert_eq!(cb.len(), 2);
    let mut x = [0.9f32, 1.1, 0.95, 1.0];
    cb.snap(&mut x);
    assert_eq!(x, [1.0; 4]);

    // Discrete-latent world model: every imagined obs is a code.
    let starts: Vec<f32> = (0..obs * 4).map(|i| (i % 2) as f32).collect();
    let heads = WorldModelHeads {
        next_obs: 0,
        reward: 1,
        done: Some(2),
    };
    let mut env = WorldModelEnv::new(
        wm_policy(obs, actions, 8),
        heads,
        obs,
        actions,
        8,
        starts.clone(),
    )
    .unwrap()
    .with_codebook(cb.clone())
    .unwrap();
    let mut o = vec![0.0f32; obs];
    env.reset(&mut rng, &mut o);
    for t in 0..5 {
        env.step(t % 3, &mut rng, &mut o);
        assert!(o == [0.0; 4] || o == [1.0; 4], "{o:?}");
    }

    // Ensemble env: identical members -> std 0 -> reward = mean; diverse members don't allocate.
    let mk = |seed: f32| {
        WorldModelEnv::new(
            wm_policy_seeded(obs, actions, 8, seed),
            heads,
            obs,
            actions,
            8,
            starts.clone(),
        )
        .unwrap()
    };
    let mut same = WorldModelEnsembleEnv::new(vec![mk(1.0), mk(1.0), mk(1.0)], 1.0).unwrap();
    let mut single = mk(1.0);
    let start = [0.5f32; 4];
    same.reset_to(&start);
    single.reset_to(&start);
    let (r_ens, _, _) = same.step(1, &mut rng, &mut o);
    let (r_one, _, _) = single.step(1, &mut rng, &mut o);
    assert!((r_ens - r_one).abs() < 1e-5);
    let mut diverse = WorldModelEnsembleEnv::new(vec![mk(1.0), mk(-1.0), mk(0.5)], 1.0).unwrap();
    diverse.reset_to(&start);
    let ((), allocs) = count_allocs(|| {
        let _ = diverse.step(1, &mut rng, &mut o);
    });
    assert_eq!(allocs, 0, "ensemble imagination step must not allocate");

    // Rollout planning picks the candidate with the best summed LCB return.
    let cands: [&[i32]; 3] = [&[0, 0, 0], &[1, 1, 1], &[2, 2, 2]];
    let (best, ret) = plan_rollouts(&mut diverse, &start, &cands, &mut rng).unwrap();
    let mut rets = Vec::new();
    for c in cands {
        let (_, r) = plan_rollouts(&mut diverse, &start, &[c], &mut rng).unwrap();
        rets.push(r);
    }
    assert!((ret - rets.iter().copied().fold(f32::NEG_INFINITY, f32::max)).abs() < 1e-5);
    assert!((rets[best] - ret).abs() < 1e-5);
    assert!(plan_rollouts(&mut diverse, &start, &[], &mut rng).is_none());
}

#[test]
fn cartridge_needs_only_step_ext_and_no_create_with_a_ctor() {
    use watt_rl_sdk::{CartridgeEnv, CartridgeEnvAdapter, CartridgeStep, Env, Rng};
    struct Counter(u32);
    impl CartridgeEnv for Counter {
        fn obs_dim(&self) -> usize {
            1
        }
        fn num_actions(&self) -> usize {
            2
        }
        fn reset(&mut self, _rng: &mut Rng, obs: &mut [f32]) {
            self.0 = 0;
            obs[0] = 0.0;
        }
        fn step_ext(&mut self, action: i32, _rng: &mut Rng, obs: &mut [f32]) -> CartridgeStep {
            self.0 += 1;
            obs[0] = self.0 as f32;
            CartridgeStep {
                reward: action as f32,
                terminated: false,
                truncated: self.0 >= 2,
            }
        }
    }
    let mut env = Counter(0);
    let mut rng = Rng::from_seed(1);
    let mut obs = [0.0f32; 1];
    env.reset(&mut rng, &mut obs);
    assert_eq!(
        env.step(1, &mut rng, &mut obs),
        (1.0, false),
        "default step from step_ext"
    );
    assert_eq!(
        env.step(0, &mut rng, &mut obs),
        (0.0, true),
        "truncation ends the episode"
    );
    let mut adapted = CartridgeEnvAdapter(Counter(0));
    adapted.reset(&mut rng, &mut obs);
    assert_eq!(adapted.step(1, &mut rng, &mut obs), (1.0, false, false));
}

#[test]
fn listwise_head_softmaxes_only_valid_candidates() {
    use watt_rl_sdk::{listwise_probs_into, HeadKind};
    assert_eq!(HeadKind::from_u8(3), Some(HeadKind::Listwise));
    let mut p = [9.0f32; 4];
    listwise_probs_into(&[1.0, 1.0, 50.0, 50.0], 2, &mut p);
    assert!((p[0] - 0.5).abs() < 1e-6 && (p[1] - 0.5).abs() < 1e-6);
    assert_eq!(&p[2..], &[0.0, 0.0], "slots past n_valid get 0");
}
