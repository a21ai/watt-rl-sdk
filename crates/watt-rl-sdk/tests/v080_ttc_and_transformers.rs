//! v0.8.0 Test-Time Compute (`step_looped`, `best_of_k_lookahead`, `SelfQaGate`)
//! and Zero-Alloc `SetTransformer` (`WST1` + `WMD1`) verification & `--release` benchmarks.

use std::time::Instant;

use watt_alloc_count::Counting;
use watt_rl_sdk::{
    best_of_k_lookahead, schema_hash_fields, stamp_wmd1_footer, stamp_wmd1_for_codec,
    ChampionStore, DecisionHead, EpisodeReset, FeatureCodec, HeadKind, LookaheadCandidate,
    LookaheadScratch, LoopedStepConfig, ManagedEngine, MultiHeadPolicy, PolicyMetadata, SelfQaGate,
    SetTransformer, VerifiedEngine,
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
        (0..n)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * scale)
            .collect()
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
    let (rep, allocs) =
        watt_alloc_count::count(|| pol.step_looped(&obs, &mut state, cfg, &mut logits_scratch));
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
    let ((_, v_rep), v_allocs) =
        watt_alloc_count::count(|| verified.step_looped(&obs, 1_700_000_001_000, Some(7), cfg));
    assert_eq!(v_allocs, 0, "VerifiedEngine::step_looped must be 0-alloc");
    assert!(v_rep.loops_used >= 1 && v_rep.loops_used <= 4);

    // ManagedEngine::step_looped 0-alloc check (with DecisionRing enabled!)
    let root = std::env::temp_dir().join(format!("watt_v080_managed_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let store = ChampionStore::open(root.join("champions")).unwrap();
    let mut managed = ManagedEngine::new(store, TestCodec, vec![], 0, EpisodeReset::Continuous)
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
        best_of_k_lookahead(
            &critic,
            &base_state,
            &cands,
            Some(&strict_gate),
            &mut scratch,
        )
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
    let (r1, a1) =
        watt_alloc_count::count(|| model.forward_into(&entities, 32, &mut scratch, &mut scores_l1));
    r1.expect("forward_into succeeds");
    assert_eq!(a1, 0, "SetTransformer::forward_into must be 0-alloc");

    let (r2, a2) = watt_alloc_count::count(|| {
        model.forward_looped_into(&entities, 32, 2, &mut scratch, &mut scores_l2)
    });
    r2.expect("forward_looped_into succeeds");
    assert_eq!(a2, 0, "SetTransformer::forward_looped_into must be 0-alloc");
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
        let _ = best_of_k_lookahead(
            &critic,
            &base_state,
            &la_cands,
            Some(&gate),
            &mut la_scratch,
        );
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

#[test]
fn v081_quantized_set_transformer_batch4_parity_and_fused_monitor() {
    // 1. step_trunk_batch4 exact parity + 0-alloc guard
    let pol = build_test_multihead(16, 64, 2, 777);
    let obs_arr: [[f32; 16]; 4] = [[0.1; 16], [-0.2; 16], [0.35; 16], [-0.45; 16]];
    let mut seq_states = [
        pol.new_state(),
        pol.new_state(),
        pol.new_state(),
        pol.new_state(),
    ];
    for i in 0..4 {
        pol.step_trunk(&obs_arr[i], &mut seq_states[i]);
    }
    let mut b_states = [
        pol.new_state(),
        pol.new_state(),
        pol.new_state(),
        pol.new_state(),
    ];
    let (_, b_allocs) = watt_alloc_count::count(|| {
        let [s0, s1, s2, s3] = &mut b_states;
        pol.step_trunk_batch4(
            [&obs_arr[0], &obs_arr[1], &obs_arr[2], &obs_arr[3]],
            [s0, s1, s2, s3],
        );
    });
    assert_eq!(b_allocs, 0, "step_trunk_batch4 must be 0-alloc");
    for i in 0..4 {
        for (a, b) in seq_states[i].hidden.iter().zip(b_states[i].hidden.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "step_trunk_batch4 parity mismatch: seq={a} vs batch4={b}"
            );
        }
    }

    // 2. QuantizedSetTransformer (Q8): 4x smaller weights, 0-alloc, >0.99 cosine vs f32
    let model = SetTransformer::new_deterministic(16, 64, 4, 128, 2, 1, 2026).unwrap();
    let q_model = model.quantize_q8();
    let f32_layer_bytes = 2 * (4 * 64 * 64 + 3 * 128 * 64) * 4;
    let q8_layer_bytes = q_model.layer_weight_bytes();
    assert!(
        q8_layer_bytes * 3 < f32_layer_bytes,
        "Q8 layer weights ({q8_layer_bytes} B) should be >3x smaller than f32 ({f32_layer_bytes} B)"
    );

    let mut entities = vec![0.0f32; 32 * 16];
    for (i, slot) in entities.iter_mut().enumerate() {
        *slot = ((i % 19) as f32 - 9.0) * 0.11;
    }
    let mut f_scratch = model.new_scratch(32);
    let mut q_scratch = q_model.new_scratch(32);
    let mut f_scores = vec![0.0f32; 32];
    let mut q_scores = vec![0.0f32; 32];
    model
        .forward_into(&entities, 32, &mut f_scratch, &mut f_scores)
        .unwrap();
    let (qr, q_allocs) = watt_alloc_count::count(|| {
        q_model.forward_into(&entities, 32, &mut q_scratch, &mut q_scores)
    });
    qr.unwrap();
    assert_eq!(
        q_allocs, 0,
        "QuantizedSetTransformer::forward_into must be 0-alloc"
    );

    let dot: f32 = f_scores
        .iter()
        .zip(q_scores.iter())
        .map(|(a, b)| a * b)
        .sum();
    let nf: f32 = f_scores.iter().map(|a| a * a).sum::<f32>().sqrt();
    let nq: f32 = q_scores.iter().map(|a| a * a).sum::<f32>().sqrt();
    let cos = dot / (nf * nq).max(1e-12);
    assert!(cos > 0.98, "Q8 SetTransformer cosine vs f32 too low: {cos}");

    // 3. Fused ObsMonitor::observe_with_drivers parity + 0-alloc
    let mut fp_builder = watt_rl_sdk::ObsFingerprintBuilder::new(8, 0x1234);
    for step in 0..32 {
        let base = step as f32 * 0.05;
        fp_builder.push(&[base, base + 1.0, -base, 0.5, 1.0, -1.0, 0.25, 0.75]);
    }
    let fp = fp_builder.finish();
    let mut mon_a = watt_rl_sdk::ObsMonitor::new(fp.clone());
    let mut mon_b = watt_rl_sdk::ObsMonitor::new(fp);
    let sample = [5.0f32, 1.0, -0.5, 0.5, 1.0, -1.0, 0.25, 0.75];
    let rep_a = mon_a.observe(&sample);
    let drv_a = mon_a.top_drivers(&sample);
    let ((rep_b, drv_b), m_allocs) =
        watt_alloc_count::count(|| mon_b.observe_with_drivers(&sample));
    assert_eq!(m_allocs, 0, "observe_with_drivers must be 0-alloc");
    assert_eq!(rep_a, rep_b);
    assert_eq!(drv_a, drv_b);

    // 4. Release latency comparison: f32 vs Q8 SetTransformer (K=24, d=64 & d=128)
    let iters = if cfg!(debug_assertions) { 10 } else { 500 };
    let mut bench_scores = vec![0.0f32; 24];
    let t0 = Instant::now();
    for _ in 0..iters {
        q_model
            .forward_into(&entities[..24 * 16], 24, &mut q_scratch, &mut bench_scores)
            .unwrap();
    }
    let q8_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    eprintln!(
        "[v0.8.1 bench ({})] Q8 SetTransformer(K=24,d=64,H=4,L=2)={:.1} us | weights={} B vs f32={} B ({:.2}x smaller) | cos={:.4}",
        if cfg!(debug_assertions) { "debug" } else { "release" },
        q8_us,
        q8_layer_bytes,
        f32_layer_bytes,
        f32_layer_bytes as f64 / q8_layer_bytes as f64,
        cos
    );
}

#[test]
fn v081_rlvr_token_trajectory_grpo_advantages_and_lora_meta() {
    use watt_rl_sdk::{
        grpo_clipped_surrogate, grpo_group_advantages_into, grpo_token_loss, kl_penalty_k3,
        token_traj_flags, GrpoConfig, LineageEntry, LineageLog, LlmModelCard, LoraAdapterMeta,
        ModelCard, TokenTrajShardReader, TokenTrajShardWriter, TokenTrajectory,
    };

    // 1. TokenTrajectory WTR1 binary roundtrip + WTSR streaming shard roundtrip
    let t1 = TokenTrajectory {
        ts_ms: 1_700_000_000_001,
        group_id: 42,
        schema_hash: 0xfeed_face_cafe_babe,
        reward: 1.0,
        flags: token_traj_flags::VERIFIED_PASS,
        prompt_tokens: vec![151644, 8948, 198, 2610, 525],
        completion_tokens: vec![200, 300, 400, 500],
        old_logprobs: vec![-0.4, -0.8, -0.2, -0.1],
        tags: vec![
            ("task_id".into(), "rust_evolve_001".into()),
            ("verifier".into(), "cargo_test".into()),
        ],
    };
    let t2 = TokenTrajectory {
        ts_ms: 1_700_000_000_002,
        group_id: 42,
        schema_hash: 0xfeed_face_cafe_babe,
        reward: 0.0,
        flags: token_traj_flags::TRUNCATED,
        prompt_tokens: vec![151644, 8948, 198],
        completion_tokens: vec![201, 301],
        old_logprobs: vec![],
        tags: vec![],
    };

    let raw1 = t1.to_bytes().expect("encode WTR1");
    assert_eq!(&raw1[0..4], b"WTR1");
    assert_eq!(TokenTrajectory::decode(&raw1).expect("decode WTR1"), t1);

    let mut shard_bytes = Vec::new();
    {
        let mut w = TokenTrajShardWriter::new(&mut shard_bytes).unwrap();
        w.append(&t1).unwrap();
        w.append(&t2).unwrap();
        assert_eq!(w.records_written(), 2);
        w.flush().unwrap();
    }
    assert_eq!(&shard_bytes[0..4], b"WTSR");
    let mut r = TokenTrajShardReader::new(shard_bytes.as_slice()).unwrap();
    assert_eq!(r.next_record().unwrap().as_ref(), Some(&t1));
    assert_eq!(r.next_record().unwrap().as_ref(), Some(&t2));
    assert_eq!(r.next_record().unwrap(), None);

    // 2. Zero-alloc GRPO group advantage normalization + zero-variance handling
    // Group 10: [0.0, 1.0, 0.0, 1.0] -> mean=0.5, std=0.5 -> [-1, +1, -1, +1]
    // Group 20: [1.0, 1.0, 1.0]      -> zero variance -> [0, 0, 0]
    let gids = [10u64, 20, 10, 20, 10, 20, 10];
    let rews = [0.0f32, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    let mut advs = [0.0f32; 7];
    let cfg = GrpoConfig::default();
    let (written, allocs) =
        watt_alloc_count::count(|| grpo_group_advantages_into(&gids, &rews, cfg, &mut advs));
    assert_eq!(allocs, 0, "grpo_group_advantages_into must be 0-alloc");
    assert_eq!(written, 7);
    assert!((advs[0] - (-1.0)).abs() < 1e-5);
    assert!((advs[2] - 1.0).abs() < 1e-5);
    assert!((advs[4] - (-1.0)).abs() < 1e-5);
    assert!((advs[6] - 1.0).abs() < 1e-5);
    assert_eq!(advs[1], 0.0);
    assert_eq!(advs[3], 0.0);
    assert_eq!(advs[5], 0.0);

    // Clipped surrogate, k3 KL, and 0-alloc token loss
    let (obj, ratio) = grpo_clipped_surrogate(-0.5, -0.5, 1.0, 0.2);
    assert!((ratio - 1.0).abs() < 1e-6);
    assert!((obj - 1.0).abs() < 1e-6);
    assert!(kl_penalty_k3(-0.5, -0.5).abs() < 1e-6);
    assert!(kl_penalty_k3(-0.5, -1.0) > 0.0);

    let new_lps = [-0.35f32, -0.85, -0.15, -0.10];
    let old_lps = [-0.40f32, -0.80, -0.20, -0.10];
    let ref_lps = [-0.50f32, -0.75, -0.25, -0.15];
    let (loss_rep, loss_allocs) =
        watt_alloc_count::count(|| grpo_token_loss(&new_lps, &old_lps, Some(&ref_lps), 1.0, cfg));
    assert_eq!(loss_allocs, 0, "grpo_token_loss must be 0-alloc");
    assert_eq!(loss_rep.tokens, 4);
    assert!(loss_rep.loss.is_finite());
    assert!(loss_rep.mean_kl >= 0.0);

    // 3. LoraAdapterMeta + ChampionStore sidecar + LineageLog + LlmModelCard
    let root = std::env::temp_dir().join(format!("watt_v081_lora_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let store = ChampionStore::open(root.join("champions")).unwrap();
    let lora = LoraAdapterMeta {
        base_model_id: "Qwen/Qwen3.5-0.8B".into(),
        base_model_hash: "sha256:abcdef0123456789".into(),
        rank: 16,
        alpha: 32.0,
        dropout: 0.0,
        target_modules: vec![
            "q_proj".into(),
            "k_proj".into(),
            "v_proj".into(),
            "o_proj".into(),
        ],
        adapter_format: "safetensors".into(),
        max_seq_len: 4096,
        tokenizer_hash: 0x1122_3344_5566_7788,
    };
    let sidecar = lora.write_for_champion_store(&store).unwrap();
    let sidecar_json = std::fs::read_to_string(&sidecar).unwrap();
    assert!(sidecar_json.contains("\"base_model_id\":\"Qwen/Qwen3.5-0.8B\""));
    assert!(sidecar_json.contains("\"rank\":16"));

    let lineage = LineageLog::for_champion_store(&store).unwrap();
    lineage
        .append(&LineageEntry {
            generation: 1,
            ts_ms: 1_700_000_000_000,
            schema_hash: 0xfeed_face_cafe_babe,
            verdict: "promoted".into(),
            val_score: 0.72,
            lift_vs_gen0_pct: None,
            lift_vs_incumbent_pct: Some(12.5),
            metrics: lora.to_lineage_metrics(),
            job_id: Some("job-grpo-1".into()),
            shard_count: Some(4),
            duration_secs: Some(180),
        })
        .unwrap();
    let recent = lineage.read_recent(8).unwrap();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0].metrics.len(), 2);

    let llm_card = LlmModelCard {
        card: ModelCard {
            vertical_id: "rust-evolve".into(),
            title: "Rust Evolve Qwen3.5-0.8B LoRA".into(),
            description: "GRPO RLVR code-evolution policy".into(),
            features: vec![],
            heads: vec![],
        },
        lora,
    };
    let llm_json = llm_card.to_json();
    assert!(llm_json.contains("\"base_model_id\":\"Qwen/Qwen3.5-0.8B\""));
    assert!(llm_json.contains("\"vertical_id\":\"rust-evolve\""));

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn v082_primary_head_len_and_best_of_k_lookahead_with() {
    use watt_rl_sdk::{best_of_k_lookahead_with, MinGruPolicy, VerifiedPolicy};

    // 1. Flat MultiDiscrete MinGruPolicy (27 logits: 7+4+3+3+4+6):
    //    Put a sharp winner in head 0 (slot 0 vs slots 1..7) and high competing logits in slots 7..27
    //    so full-27 softmax dilutes the margin while `with_primary_head_len(7)` stays sharp!
    let obs_dim = 8usize;
    let hidden = 8usize;
    let num_actions = 27usize;
    let mut w_enc = vec![0.0f32; hidden * obs_dim];
    for i in 0..hidden {
        w_enc[i * obs_dim + i] = 1.0;
    }
    let w_mingru = vec![vec![0.0f32; 3 * hidden * hidden]];
    let mut w_dec = vec![0.0f32; num_actions * hidden];
    w_dec[0] = 4.0; // primary head winner (slot 0)
    for a in 7..27 {
        w_dec[a * hidden] = 4.0; // other sub-heads' winners dilute full-27 softmax!
    }
    let mg = MinGruPolicy::from_weights(obs_dim, hidden, 1, num_actions, w_enc, w_mingru, w_dec)
        .unwrap();
    let vp = VerifiedPolicy::MinGru(mg);
    let obs = [1.0f32; 8];
    let mut scratch_logits = [0.0f32; 32];

    let mut st_full = vp.new_state();
    let cfg_full = LoopedStepConfig::new(1, 4, 0.5);
    let (rep_full, allocs_full) = watt_alloc_count::count(|| {
        vp.step_looped(&obs, &mut st_full, cfg_full, &mut scratch_logits)
    });
    assert_eq!(allocs_full, 0);

    let mut st_sub = vp.new_state();
    let cfg_sub = LoopedStepConfig::new(1, 4, 0.5).with_primary_head_len(7);
    let (rep_sub, allocs_sub) =
        watt_alloc_count::count(|| vp.step_looped(&obs, &mut st_sub, cfg_sub, &mut scratch_logits));
    assert_eq!(
        allocs_sub, 0,
        "step_looped with primary_head_len must be 0-alloc"
    );
    assert!(
        rep_sub.initial_margin > rep_full.initial_margin + 0.3,
        "primary_head_len(7) margin ({}) should be much sharper than diluted 27-logit margin ({})",
        rep_sub.initial_margin,
        rep_full.initial_margin
    );
    assert_eq!(
        rep_sub.loops_used, 1,
        "sharp primary head should early-exit at 1 loop"
    );
    assert_eq!(
        rep_full.loops_used, 4,
        "diluted full-27 margin should run all 4 loops"
    );

    // 2. best_of_k_lookahead_with: combine heads[0] + heads[1] (qa) + candidate prior with 0 allocs!
    let critic = build_test_multihead(8, 32, 2, 2027);
    let base_state = critic.new_state();
    let hidden_before = base_state.hidden.clone();
    let mut la_scratch = LookaheadScratch::for_policy(&critic);
    let obs_pool: [[f32; 8]; 6] = [[0.1; 8], [0.5; 8], [-0.3; 8], [0.9; 8], [-0.7; 8], [0.2; 8]];
    let priors = [0.1f32, 0.2, 0.05, 0.9, 0.0, 0.3];
    let cands: Vec<LookaheadCandidate<'_>> = obs_pool
        .iter()
        .enumerate()
        .map(|(i, o)| LookaheadCandidate {
            candidate_id: i as u32,
            obs: o,
        })
        .collect();
    let gate = SelfQaGate::new(0.2, -10.0).with_max_risk_prob(0.95);

    let (res, la_allocs) = watt_alloc_count::count(|| {
        best_of_k_lookahead_with(
            &critic,
            &base_state,
            &cands,
            Some(&gate),
            &mut la_scratch,
            |pol, st, cand| {
                let mut h0 = [0.0f32; 4];
                let mut qa_p = [0.0f32; 1];
                pol.head_logits(0, st, &mut h0);
                pol.head_sigmoid_probs(1, st, &mut qa_p);
                let prior = priors[cand.candidate_id as usize];
                let combined_val = pol.value(st) + 0.5 * prior + 0.1 * h0[0];
                (combined_val, qa_p[0])
            },
        )
    });
    assert_eq!(la_allocs, 0, "best_of_k_lookahead_with must be 0-alloc");
    assert_eq!(
        base_state.hidden, hidden_before,
        "prod MinGruState must not be mutated"
    );
    assert_eq!(res.total_evaluated, 6);
    assert!(res.best_index.is_some());
}

#[test]
fn v082_protein_convergence_beats_random_batch_diversity_and_jsonl_resume() {
    use watt_rl_sdk::{
        GrpoTrainConfig, ParamDist, ParamSpec, Protein, ProteinConfig, ProteinSpace, Rng,
        Wt02TrainConfig,
    };

    // 1. Verify built-in presets map cleanly onto Wt02TrainConfig & GrpoTrainConfig
    let wt02_space = ProteinSpace::wt02_default();
    let mut wt02_cfg = Wt02TrainConfig::default();
    wt02_space.baseline_config().apply_to_wt02(&mut wt02_cfg);
    assert_eq!(wt02_cfg.hidden, Some(64));
    assert_eq!(wt02_cfg.layers, Some(2));
    assert_eq!(wt02_cfg.loops, Some(1));
    assert_eq!(wt02_cfg.batch_size, Some(256));
    assert!(
        wt02_cfg.extra_args.is_empty(),
        "wt02_default() must only emit first-class watt-train flags, got extra_args={:?}",
        wt02_cfg.extra_args
    );

    let grpo_space = ProteinSpace::lora_grpo_default();
    let mut grpo_cfg = GrpoTrainConfig {
        base_model: "Qwen/Qwen3.5-0.8B".into(),
        ..GrpoTrainConfig::default()
    };
    grpo_space.baseline_config().apply_to_grpo(&mut grpo_cfg);
    assert_eq!(grpo_cfg.rank, Some(16));
    assert_eq!(grpo_cfg.group_size, Some(8));

    // 2. Multimodal + cost-weighted synthetic benchmark:
    //    Global peak at x = (0.65, -0.55) with low cost (~10s),
    //    local distractor at (-0.6, 0.6) with high cost (~80s).
    let space = ProteinSpace::new(vec![
        ParamSpec::new(
            "x",
            ParamDist::Uniform {
                min: -1.0,
                max: 1.0,
            },
        )
        .with_baseline(0.0),
        ParamSpec::new(
            "y",
            ParamDist::Uniform {
                min: -1.0,
                max: 1.0,
            },
        )
        .with_baseline(0.0),
        ParamSpec::new("hidden", ParamDist::UniformPow2 { min: 32, max: 256 }).with_baseline(64.0),
    ]);
    let eval_synthetic = |cfg: &watt_rl_sdk::TrialConfig| -> (f64, f64) {
        let x = cfg.get("x").unwrap();
        let y = cfg.get("y").unwrap();
        let h = cfg.get("hidden").unwrap();
        let d_global = (x - 0.65).powi(2) + (y + 0.55).powi(2);
        let d_local = (x + 0.6).powi(2) + (y - 0.6).powi(2);
        let h_bonus = if (h - 128.0).abs() < 1.0 { 0.4 } else { 0.0 };
        let score = 2.0 * (-4.0 * d_global).exp() + 0.9 * (-3.0 * d_local).exp() + h_bonus;
        let cost = 5.0 + 0.25 * h + 40.0 * (-2.0 * d_local).exp();
        (score, cost)
    };

    // Run Protein for 24 trials (Round 1 MUST be baseline!)
    let mut protein = Protein::new(space.clone(), ProteinConfig::default());
    let first = protein.suggest();
    assert_eq!(first, space.baseline_config());
    let (s0, c0) = eval_synthetic(&first);
    protein.observe(&first, s0, c0, false);

    for _ in 1..24 {
        let cand = protein.suggest();
        let (s, c) = eval_synthetic(&cand);
        protein.observe(&cand, s, c, false);
    }
    let protein_best = protein.best().unwrap().score;

    // Average random search over 10 seeds (24 trials each)
    let mut rand_best_sum = 0.0f64;
    for seed in 100u64..110 {
        let mut rng = Rng::from_seed(seed);
        let mut best = f64::NEG_INFINITY;
        for _ in 0..24 {
            let u = [
                f64::from(rng.next_f32()) * 2.0 - 1.0,
                f64::from(rng.next_f32()) * 2.0 - 1.0,
                f64::from(rng.next_f32()) * 2.0 - 1.0,
            ];
            let cfg = space.decode(&u);
            let (s, _) = eval_synthetic(&cfg);
            if s > best {
                best = s;
            }
        }
        rand_best_sum += best;
    }
    let rand_avg_best = rand_best_sum / 10.0;
    assert!(
        protein_best > rand_avg_best,
        "Protein ({protein_best:.4}) should beat random search avg ({rand_avg_best:.4})"
    );
    assert!(!protein.pareto_frontier().is_empty());

    // 3. Batch-parallel suggest_batch(4) must return 4 distinct candidates!
    let batch = protein.suggest_batch(4);
    assert_eq!(batch.len(), 4);
    for i in 0..4 {
        for j in (i + 1)..4 {
            assert_ne!(
                batch[i], batch[j],
                "suggest_batch(4) must produce distinct candidates (dup at {i} and {j})"
            );
        }
    }

    // 4. JSONL save & resume roundtrip
    let path = std::env::temp_dir().join(format!("watt_v082_protein_{}.jsonl", std::process::id()));
    protein.save_jsonl(&path).unwrap();
    let resumed = Protein::load_jsonl(space, ProteinConfig::default(), &path).unwrap();
    assert_eq!(resumed.observations().len(), 24);
    assert!((resumed.best().unwrap().score - protein_best).abs() < 1e-6);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn v083_init_adapter_url_serialization_on_lora_sft_and_grpo() {
    use watt_rl_sdk::{GrpoTrainConfig, LoraSftTrainConfig, TrainJobSpec};

    // None -> omitted from JSON
    let sft_none = TrainJobSpec::lora_sft(
        "rust-evolve-sft",
        "r2://rust-evolve/sft/manifest.json",
        LoraSftTrainConfig {
            base_model: "Qwen/Qwen3.5-0.8B".into(),
            rank: Some(16),
            ..LoraSftTrainConfig::default()
        },
    );
    let sft_none_json = sft_none.to_json();
    assert!(!sft_none_json.contains("init_adapter_url"));
    assert!(!sft_none_json.contains("max_steps"));

    // Some(...) -> serialized in JSON for SFT warm-start + max_steps cap
    let sft_some = TrainJobSpec::lora_sft(
        "rust-evolve-sft-gen2",
        "r2://rust-evolve/sft/manifest.json",
        LoraSftTrainConfig {
            base_model: "Qwen/Qwen3.5-0.8B".into(),
            rank: Some(16),
            max_steps: Some(250),
            init_adapter_url: Some("r2://rust-evolve/adapters/sft-gen1.safetensors".into()),
            ..LoraSftTrainConfig::default()
        },
    );
    let sft_some_json = sft_some.to_json();
    assert!(sft_some_json.contains("\"max_steps\":250"));
    assert!(sft_some_json
        .contains("\"init_adapter_url\":\"r2://rust-evolve/adapters/sft-gen1.safetensors\""));

    // GRPO None -> omitted; Some(...) -> serialized for SFT -> GRPO or Gen-N -> Gen-N+1 chaining
    let grpo_none = TrainJobSpec::grpo(
        "rust-evolve-grpo",
        "r2://rust-evolve/grpo/manifest.json",
        GrpoTrainConfig {
            base_model: "Qwen/Qwen3.5-0.8B".into(),
            group_size: Some(8),
            ..GrpoTrainConfig::default()
        },
    );
    let grpo_none_json = grpo_none.to_json();
    assert!(!grpo_none_json.contains("init_adapter_url"));
    assert!(!grpo_none_json.contains("max_steps"));

    let grpo_some = TrainJobSpec::grpo(
        "rust-evolve-grpo-gen2",
        "r2://rust-evolve/grpo/manifest.json",
        GrpoTrainConfig {
            base_model: "Qwen/Qwen3.5-0.8B".into(),
            rank: Some(16),
            group_size: Some(8),
            max_steps: Some(100),
            init_adapter_url: Some("https://cdn.area21.io/adapters/gen1.safetensors".into()),
            ..GrpoTrainConfig::default()
        },
    );
    let grpo_some_json = grpo_some.to_json();
    assert!(grpo_some_json.contains("\"max_steps\":100"));
    assert!(grpo_some_json
        .contains("\"init_adapter_url\":\"https://cdn.area21.io/adapters/gen1.safetensors\""));
}
