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
    let w = |n: usize, k: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((((i * 7919) % 97) as f32) / 97.0 - 0.5) * k)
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
