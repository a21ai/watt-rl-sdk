//! v0.8.0 Test-Time Compute (`step_looped`, `best_of_k_lookahead`, `SelfQaGate`)
//! and Zero-Alloc `SetTransformer` (`WST1` + `WMD1`) verification & `--release` benchmarks.

use std::time::Instant;

use watt_alloc_count::Counting;
use watt_rl_sdk::{
    best_of_k_lookahead, schema_hash_fields, stamp_wmd1_footer, stamp_wmd1_for_codec,
    ChampionStore, DecisionHead, EpisodeReset, FeatureCodec, HeadKind, LookaheadCandidate,
    LookaheadScratch, LoopedStepConfig, ManagedEngine, MultiHeadPolicy, PolicyMetadata,
    SelfQaGate, SetTransformer, VerifiedEngine,
};

#[global_allocator]
static ALLOC: Counting = Counting::SYSTEM;

#[derive(Clone, Copy, Default)]
struct TestCodec;

impl FeatureCodec<[f32; 8]> for TestCodec {
    const OBS_DIM: usize = 8;
    const SCHEMA_VERSION: u32 = 1;

    fn schema_hash() -> u64 {
        schema_hash_fields(
            Self::SCHEMA_VERSION,
            Self::OBS_DIM,
            &["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7"],
        )
    }

    fn encode(&self, ctx: &[f32; 8], out: &mut [f32]) {
        out[..8].copy_from_slice(ctx);
    }
}

fn build_test_multihead(
    obs_dim: usize,
    hidden: usize,
    num_layers: usize,
    seed: u64,
) -> MultiHeadPolicy {
    let mut rng = watt_rl_sdk::Rng::from_seed(seed);
    let mut gen = |n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| (rng.next_f32() * 2.0 - 1.0) * scale).collect()
    };
    let enc_w = gen(hidden * obs_dim, 0.2);
    let enc_b = vec![0.0; hidden];
    let mut layers_w = Vec::with_capacity(num_layers);
    let mut layers_b = Vec::with_capacity(num_layers);
    for _ in 0..num_layers {
        layers_w.push(gen(3 * hidden * hidden, 0.15));
        layers_b.push(vec![0.0; 3 * hidden]);
    }
    let h_act = DecisionHead::with_kind(
        "action",
        HeadKind::Discrete,
        4,
        hidden,
        gen(4 * hidden, 0.2),
        vec![0.0; 4],
    )
    .unwrap();
    let h_qa = DecisionHead::with_kind(
        "qa",
        HeadKind::BinarySigmoid,
        1,
        hidden,
        gen(hidden, 0.2),
        vec![0.0],
    )
    .unwrap();
    let value_w = gen(hidden, 0.25);
    let value_b = 0.25;
    MultiHeadPolicy::new(
        obs_dim,
        hidden,
        num_layers,
        enc_w,
        enc_b,
        layers_w,
        layers_b,
        vec![h_act, h_qa],
        value_w,
        value_b,
    )
    .unwrap()
}

#[test]
fn v080_step_looped_zero_alloc_on_multihead_verified_and_managed_engine() {
    let pol = build_test_multihead(8, 32, 2, 42);
    let mut state = pol.new_state();
    let mut logits_scratch = vec![0.0f32; 8];
    let obs = [0.25f32, -0.5, 0.1, 0.8, -0.2, 0.3, 0.0, 0.6];

    // Force multiple refinement ticks by setting margin_threshold = 0.99
    let cfg = LoopedStepConfig::new(1, 4, 0.99);
    let (rep, allocs) = watt_alloc_count::count(|| {
        pol.step_looped(&obs, &mut state, cfg, &mut logits_scratch)
    });
    assert_eq!(allocs, 0, "MultiHeadPolicy::step_looped must be 0-alloc");
    assert!(rep.loops_used >= 1 && rep.loops_used <= 4);
    assert!(rep.initial_margin.is_finite() && rep.final_margin.is_finite());

    // Early-exit check: margin_threshold = 0.0 stops after min_loops = 1
    let early_cfg = LoopedStepConfig::new(1, 4, 0.0);
    let (early_rep, early_allocs) = watt_alloc_count::count(|| {
        pol.step_looped(&obs, &mut state, early_cfg, &mut logits_scratch)
    });
    assert_eq!(early_allocs, 0);
    assert_eq!(early_rep.loops_used, 1);

    // VerifiedEngine::step_looped 0-alloc check
    let mut bytes = pol.to_bytes();
    stamp_wmd1_for_codec::<TestCodec, _>(&mut bytes, 1.0).unwrap();
    let mut verified = VerifiedEngine::load_and_warmup(
        &bytes,
        TestCodec,
        vec![],
        0,
        EpisodeReset::Continuous,
        std::iter::empty::<(u8, &[f32])>(),
        0,
    )
    .unwrap();
    let ((_, v_rep), v_allocs) = watt_alloc_count::count(|| {
        verified.step_looped(&obs, 1_700_000_001_000, Some(7), cfg)
    });
    assert_eq!(v_allocs, 0, "VerifiedEngine::step_looped must be 0-alloc");
    assert!(v_rep.loops_used >= 1 && v_rep.loops_used <= 4);

    // ManagedEngine::step_looped 0-alloc check (with DecisionRing enabled!)
    let root = std::env::temp_dir().join(format!("watt_v080_managed_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let store = ChampionStore::open(root.join("champions")).unwrap();
    let mut managed = ManagedEngine::new(
        store,
        TestCodec,
        vec![],
        0,
        EpisodeReset::Continuous,
    )
    .with_default_decision_ring();
    managed.seed_if_missing(&bytes).unwrap();
    assert!(managed.poll_reload_wt02(&root, 16).unwrap());

    let mut actions = [0i32; 4];
    let ((m_res, m_rep), m_allocs) = watt_alloc_count::count(|| {
        managed.step_looped(&obs, 1_700_000_002_000, 7, cfg, &mut actions)
    });
    assert_eq!(m_allocs, 0, "ManagedEngine::step_looped must be 0-alloc");
    assert!(!m_res.cold_start);
    assert!(m_rep.is_some());
    assert_eq!(managed.decision_ring().unwrap().len(), 1);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn v080_best_of_k_lookahead_zero_alloc_stateless_and_self_qa_gate() {
    let critic = build_test_multihead(8, 32, 2, 1337);
    let mut base_state = critic.new_state();
    critic.step_trunk(&[0.1; 8], &mut base_state);
    let hidden_before = base_state.hidden.clone();

    let mut scratch = LookaheadScratch::for_policy(&critic);
    let obs_pool: [[f32; 8]; 8] = [
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        [-0.8, -0.4, 0.2, 0.9, -0.1, 0.3, 0.5, -0.2],
        [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
        [-0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5],
        [1.2, -0.9, 0.4, -0.2, 0.8, -0.3, 0.1, 0.6],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.4, 0.4, -0.7, 0.2, 0.9, 0.1, -0.8, 0.3],
        [-0.3, 0.7, 0.1, -0.6, 0.2, 0.8, -0.4, 0.9],
    ];
    let cands: Vec<LookaheadCandidate<'_>> = obs_pool
        .iter()
        .enumerate()
        .map(|(i, o)| LookaheadCandidate {
            candidate_id: 100 + i as u32,
            obs: o,
        })
        .collect();

    let gate = SelfQaGate::new(0.1, -10.0).with_max_risk_prob(0.95);
    let (res, allocs) = watt_alloc_count::count(|| {
        best_of_k_lookahead(&critic, &base_state, &cands, Some(&gate), &mut scratch)
    });
    assert_eq!(allocs, 0, "best_of_k_lookahead must be 0-alloc");
    assert_eq!(
        base_state.hidden, hidden_before,
        "best_of_k_lookahead must NEVER mutate prod MinGruState"
    );
    assert_eq!(res.total_evaluated, 8);
    assert!(res.best_index.is_some());
    assert!(res.best_candidate_id.is_some());
    let ranked = res.ranked();
    assert_eq!(ranked.len(), 8);
    // Verify descending order among approved candidates
    for w in ranked.windows(2) {
        if w[0].approved && w[1].approved {
            assert!(w[0].value >= w[1].value);
        }
    }

    // Strict SelfQaGate that rejects everything -> best_index == None
    let strict_gate = SelfQaGate::new(0.9999, 1000.0);
    let (rej, rej_allocs) = watt_alloc_count::count(|| {
        best_of_k_lookahead(&critic, &base_state, &cands, Some(&strict_gate), &mut scratch)
    });
    assert_eq!(rej_allocs, 0);
    assert_eq!(rej.approved_count, 0);
    assert_eq!(rej.best_index, None);
    assert_eq!(rej.best_candidate_id, None);
}

#[test]
fn v080_set_transformer_zero_alloc_wst1_wmd1_and_release_benchmark() {
    // 1. Build K=32, d_model=64, n_heads=4, d_ff=128, n_layers=2 SetTransformer
    let model = SetTransformer::new_deterministic(16, 64, 4, 128, 2, 1, 2026).unwrap();
    let mut scratch = model.new_scratch(32);
    let mut entities = vec![0.0f32; 32 * 16];
    for (i, slot) in entities.iter_mut().enumerate() {
        *slot = ((i % 19) as f32 - 9.0) * 0.11;
    }
    let mut scores_l1 = vec![0.0f32; 32];
    let mut scores_l2 = vec![0.0f32; 32];

    // 2. 0-alloc guard on forward_into (K=32, d=64, H=4, L=2) & forward_looped_into (loops=2)
    let (r1, a1) = watt_alloc_count::count(|| {
        model.forward_into(&entities, 32, &mut scratch, &mut scores_l1)
    });
    r1.expect("forward_into succeeds");
    assert_eq!(a1, 0, "SetTransformer::forward_into must be 0-alloc");

    let (r2, a2) = watt_alloc_count::count(|| {
        model.forward_looped_into(&entities, 32, 2, &mut scratch, &mut scores_l2)
    });
    r2.expect("forward_looped_into succeeds");
    assert_eq!(
        a2, 0,
        "SetTransformer::forward_looped_into must be 0-alloc"
    );
    assert!(scores_l1.iter().all(|v| v.is_finite()));
    assert!(scores_l2.iter().all(|v| v.is_finite()));
    // Looped depth=2 should produce distinct refined scores from depth=1
    assert!(
        scores_l1
            .iter()
            .zip(scores_l2.iter())
            .any(|(a, b)| (a - b).abs() > 1e-6),
        "looped universal transformer pass should refine entity scores"
    );

    // 3. Permutation equivariance sanity check: swapping entity 0 and entity 1 swaps their scores!
    let mut swapped_entities = entities.clone();
    for c in 0..16 {
        swapped_entities.swap(c, 16 + c);
    }
    let mut scores_swapped = vec![0.0f32; 32];
    model
        .forward_into(&swapped_entities, 32, &mut scratch, &mut scores_swapped)
        .unwrap();
    assert!(
        (scores_swapped[0] - scores_l1[1]).abs() < 1e-5
            && (scores_swapped[1] - scores_l1[0]).abs() < 1e-5,
        "SetTransformer must be permutation-equivariant: ({}, {}) vs ({}, {})",
        scores_swapped[0],
        scores_swapped[1],
        scores_l1[1],
        scores_l1[0]
    );

    // 4. WST1 + WMD1 schema_hash roundtrip & mismatch rejection
    let raw_bytes = model.to_bytes();
    assert_eq!(&raw_bytes[0..4], b"WST1");
    let parsed = SetTransformer::from_bytes(&raw_bytes).expect("WST1 roundtrip");
    assert_eq!(parsed, model);

    // Missing WMD1 footer must be rejected by from_bytes_verified
    let expected_schema = schema_hash_fields(1, 16, &["cand_a", "cand_b", "cand_c"]);
    assert!(SetTransformer::from_bytes_verified(&raw_bytes, expected_schema).is_err());

    let mut stamped = raw_bytes.clone();
    let meta = PolicyMetadata {
        obs_dim: 16,
        hidden_size: 64,
        num_layers: 2,
        num_actions: 1,
        sdk_major: 0,
        sdk_minor: 8,
        sdk_patch: 0,
        flags: 0,
        val_score: 0.92,
        git_sha_prefix: 0xdeadbeef,
        dataset_hash_prefix: 0xcafebabe,
        schema_hash: expected_schema,
        trained_at_ms: 1_700_000_000_000,
    };
    stamp_wmd1_footer(&mut stamped, meta).unwrap();

    // Wrong schema_hash must be rejected
    assert!(SetTransformer::from_bytes_verified(&stamped, expected_schema ^ 1).is_err());
    // Correct schema_hash passes and reproduces identical outputs
    let (verified_model, verified_meta) =
        SetTransformer::from_bytes_verified(&stamped, expected_schema)
            .expect("WST1 + WMD1 verified load");
    assert_eq!(verified_meta.schema_hash, expected_schema);
    let mut scores_verified = vec![0.0f32; 32];
    verified_model
        .forward_into(&entities, 32, &mut scratch, &mut scores_verified)
        .unwrap();
    assert_eq!(scores_verified, scores_l1);

    // 5. Latency print (`SetTransformer` K=24, d=64, H=4, L=2 & `best_of_k_lookahead` K=8)
    let iters = if cfg!(debug_assertions) { 20 } else { 500 };
    let mut bench_scores = vec![0.0f32; 24];
    let t0 = Instant::now();
    for _ in 0..iters {
        model
            .forward_into(&entities[..24 * 16], 24, &mut scratch, &mut bench_scores)
            .unwrap();
    }
    let st_l1_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let t1 = Instant::now();
    for _ in 0..iters {
        model
            .forward_looped_into(&entities[..24 * 16], 24, 2, &mut scratch, &mut bench_scores)
            .unwrap();
    }
    let st_l2_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

    let critic = build_test_multihead(16, 64, 2, 99);
    let base_state = critic.new_state();
    let mut la_scratch = LookaheadScratch::for_policy(&critic);
    let la_cands: Vec<LookaheadCandidate<'_>> = (0..8)
        .map(|i| LookaheadCandidate {
            candidate_id: i as u32,
            obs: &entities[i * 16..(i + 1) * 16],
        })
        .collect();
    let gate = SelfQaGate::new(0.2, -5.0);
    let t2 = Instant::now();
    for _ in 0..iters {
        let _ = best_of_k_lookahead(&critic, &base_state, &la_cands, Some(&gate), &mut la_scratch);
    }
    let la_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

    eprintln!(
        "[v0.8.0 bench ({})] SetTransformer(K=24,d=64,H=4,L=2,loops=1)={:.1} us | loops=2={:.1} us | best_of_k_lookahead(K=8,d=64,L=2)={:.1} us",
        if cfg!(debug_assertions) { "debug" } else { "release" },
        st_l1_us,
        st_l2_us,
        la_us
    );
}
