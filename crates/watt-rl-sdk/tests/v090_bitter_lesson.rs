//! Strict `0`-allocation verification for all `v0.9.0` Bitter-Lesson hot paths.

use std::alloc::System;

use watt_alloc_count::{count as count_allocs, Counting};
use watt_rl_sdk::{
    confusion_at_threshold, doubly_robust_estimate, expected_calibration_error, fit_temperature,
    ips_estimate, snips_estimate, softmax_sample_with_propensity, CapabilityMode,
    CapabilityRegistry, ComputeBudget, Conv1dLayer, CtxFamily, DecisionHead, DeltaNetLayer,
    DeltaNetPolicy, EnsemblePolicy, HeadKind, LcbGate, MoeExpert, MoeFfn, MultiHeadPolicy,
    MultimodalProj, ObservationFrame, OpsCapability, PleLayer, ProposedAction, RecordKind, Rng,
    RuntimePolicy, SetTransformer, SwaLayer, TapeRecordBuilder, TapeRecordRef,
};

#[global_allocator]
static ALLOC: Counting<System> = Counting(System);

#[test]
fn v090_bitter_lesson_hot_paths_are_strictly_zero_alloc() {
    // 1. RuntimePolicy (WRL6 + WST1 Q8) step_vector & select_best_candidate
    let mh = MultiHeadPolicy {
        obs_dim: 8,
        hidden: 16,
        num_layers: 1,
        enc_w: vec![0.05; 16 * 8],
        enc_b: vec![0.0; 16],
        layers_interleaved: vec![0.02; 3 * 16 * 16],
        layers_bias: vec![0.0; 3 * 16],
        heads: vec![
            DecisionHead::with_kind(
                "act",
                HeadKind::Discrete,
                4,
                16,
                vec![0.1; 4 * 16],
                vec![0.0; 4],
            )
            .unwrap(),
            DecisionHead::with_kind(
                "aux",
                HeadKind::Continuous,
                2,
                16,
                vec![0.2; 2 * 16],
                vec![0.5, -0.5],
            )
            .unwrap(),
        ],
        value_w: vec![0.05; 16],
        value_b: 0.1,
        event: None,
        loops: 1,
    };
    let pol_wrl6 = RuntimePolicy::MultiHead(mh);
    let mut st_wrl6 = pol_wrl6.new_state(4);
    let st_model = SetTransformer::new_deterministic(8, 16, 2, 32, 1, 4, 7).unwrap();
    let pol_q8 = RuntimePolicy::QuantizedSetTransformer(st_model.quantize_q8());
    let mut st_q8 = pol_q8.new_state(4);
    let dn_pd = 3 * 16 + 2 * 4;
    let mk_exp = || MoeExpert {
        w1: vec![0.03; 16 * 16],
        b1: vec![0.0; 16],
        w2: vec![0.03; 16 * 16],
        b2: vec![0.0; 16],
    };
    let mk_moe = || MoeFfn {
        router_w: vec![0.05; 4 * 16],
        router_b: vec![0.0; 4],
        experts: (0..4).map(|_| mk_exp()).collect(),
        shared: Some(mk_exp()),
        moe_ff: 16,
        top_k: 2,
    };
    let mk_conv = || Conv1dLayer {
        weight: vec![0.05; 3 * 16],
        bias: vec![0.0; 16],
        kernel: 3,
    };
    let mk_ple = || PleLayer {
        table: vec![0.1; 8 * 4],
        proj_w: vec![0.05; 16 * 4],
        proj_b: vec![0.0; 16],
        vocab: 8,
        dim: 4,
    };
    let pol_dn = RuntimePolicy::DeltaNet(DeltaNetPolicy {
        obs_dim: 8,
        hidden: 16,
        n_heads: 4,
        num_layers: 2,
        symlog_critic: false,
        critic_bins: 1,
        schema_hash: 0,
        attn_every: 2,
        attn_window: 8,
        moe_experts: 4,
        moe_top_k: 2,
        moe_ff: 16,
        moe_shared_expert: true,
        loop_start: 0,
        loop_end: 2,
        loop_count: 2,
        conv_kernel: 3,
        ple_vocab: 8,
        ple_dim: 4,
        mm_dim: 2,
        mm_hidden: 16,
        enc_w: vec![0.05; 16 * 6],
        enc_b: vec![0.0; 16],
        mm_proj: Some(MultimodalProj {
            mm_dim: 2,
            mm_hidden: 16,
            w1: vec![0.05; 16 * 2],
            b1: vec![0.0; 16],
            w2: vec![0.05; 16 * 16],
            b2: vec![0.0; 16],
        }),
        layers: vec![
            DeltaNetLayer {
                w_in: vec![0.02; dn_pd * 16],
                b_in: vec![0.0; dn_pd],
                w_out: vec![0.02; 16 * 16],
                b_out: vec![0.0; 16],
            },
            DeltaNetLayer::default(),
        ],
        swa_layers: vec![
            None,
            Some(SwaLayer {
                qkv_w: vec![0.02; 3 * 16 * 16],
                qkv_b: vec![0.0; 3 * 16],
                w_out: vec![0.02; 16 * 16],
                b_out: vec![0.0; 16],
            }),
        ],
        moe_layers: vec![Some(mk_moe()), Some(mk_moe())],
        conv_layers: vec![Some(mk_conv()), Some(mk_conv())],
        ple_layers: vec![Some(mk_ple()), Some(mk_ple())],
        heads: vec![
            DecisionHead::with_kind(
                "act",
                HeadKind::Discrete,
                4,
                16,
                vec![0.1; 4 * 16],
                vec![0.0; 4],
            )
            .unwrap(),
            DecisionHead::with_kind(
                "aux",
                HeadKind::Continuous,
                2,
                16,
                vec![0.2; 2 * 16],
                vec![0.5, -0.5],
            )
            .unwrap(),
        ],
        critic_w: vec![0.05; 16],
        critic_b: vec![0.1],
        event: None,
        halting: None,
        vod: None,
    });
    let mut st_dn = pol_dn.new_state(4);
    let mut ensemble = EnsemblePolicy::new(vec![pol_wrl6.clone(), pol_dn.clone()], 4).unwrap();
    let mut ens_mean = [0.0f32; 4];
    let mut ens_std = [0.0f32; 4];
    let mut ens_lcb = [0.0f32; 4];

    let obs = [0.5f32; 8];
    let cands = [0.25f32; 4 * 8];
    let mut logits = [0.0f32; 4];
    let mut aux_out = [0.0f32; 2];

    let (_, allocs_runtime) = count_allocs(|| {
        pol_wrl6
            .step_vector(&obs, &mut st_wrl6, ComputeBudget::looped(2), &mut logits)
            .unwrap();
        pol_wrl6
            .step_adaptive(&obs, &mut st_wrl6, 1, 4, 1e-3, &mut logits)
            .unwrap();
        pol_wrl6.head_logits(1, &st_wrl6, &mut aux_out).unwrap();
        pol_wrl6
            .step_head(
                1,
                &obs,
                &mut st_wrl6,
                ComputeBudget::looped(2),
                &mut aux_out,
            )
            .unwrap();
        pol_dn
            .step_vector(&obs, &mut st_dn, ComputeBudget::fast(), &mut logits)
            .unwrap();
        pol_dn.head_logits(1, &st_dn, &mut aux_out).unwrap();
        pol_dn
            .step_head(1, &obs, &mut st_dn, ComputeBudget::fast(), &mut aux_out)
            .unwrap();
        ensemble
            .step_lcb(
                &obs,
                ComputeBudget::fast(),
                1.96,
                &mut ens_mean,
                &mut ens_std,
                &mut ens_lcb,
            )
            .unwrap();
        ensemble
            .head_lcb(1, 1.96, &mut aux_out, &mut ens_std[..2], &mut ens_lcb[..2])
            .unwrap();
        pol_q8
            .step_vector(&obs, &mut st_q8, ComputeBudget::looped(2), &mut logits)
            .unwrap();
        let best = pol_q8
            .select_best_candidate(
                &cands,
                4,
                &mut st_q8,
                ComputeBudget::looped(2).with_best_of_k(4),
            )
            .unwrap();
        assert!(best.is_some());
    });
    assert_eq!(allocs_runtime, 0, "RuntimePolicy hot paths must be 0-alloc");

    // 2. ObservationFrame::encode_entity_tokens_into + TapeRecordBuilder cont_targets roundtrip
    let frame = ObservationFrame::new("node-1", 1_760_000_010_000)
        .with_fact("late_min", 15.0, "min")
        .with_fact("margin_usd", 320.0, "usd")
        .with_knob("discount_pct", 10.0, "%");
    let mut tokens = [0.0f32; 4 * 8];
    let mut tape_buf = Vec::with_capacity(256);
    let mut cont_dst = [0.0f32; 3];
    let (_, allocs_tape) = count_allocs(|| {
        let n_tok = frame.encode_entity_tokens_into(4, 8, &mut tokens);
        assert_eq!(n_tok, 3);
        TapeRecordBuilder::new(RecordKind::Decision, 1_760_000_010_000)
            .stream(1)
            .schema_hash(0xABCD)
            .features(&obs)
            .actions(&[1, 0])
            .decision_seq(42)
            .cont_targets(&[100.0, 200.0, 300.0])
            .reward(1.25)
            .encode_into(&mut tape_buf)
            .unwrap();
        let view = TapeRecordRef::decode(&tape_buf).unwrap();
        assert_eq!(view.copy_cont_targets_into(&mut cont_dst), 3);
    });
    assert_eq!(
        allocs_tape, 0,
        "ObservationFrame tokens + TapeRecordBuilder cont_targets must be 0-alloc"
    );

    // 3. Metrics + OPE + Calibration + Propensity sampling
    let rews = [1.0f32, 2.0, 1.5, 2.5, 1.0, 2.0, 1.5, 2.5, 1.8, 2.2];
    let inc = [0.9f32; 10];
    let pi = [0.5f32; 10];
    let mu = [0.5f32; 10];
    let probs = [0.8f32, 0.2, 0.9, 0.1, 0.7, 0.3, 0.85, 0.15, 0.6, 0.4];
    let labels = [
        true, false, true, false, true, false, true, false, true, false,
    ];
    let gate = LcbGate::new(5, 1.96, 0.05);
    let mut rng = Rng::from_seed(123);

    let (_, allocs_metrics) = count_allocs(|| {
        let v = gate.evaluate_paired(&rews, &inc);
        assert!(v.passed);
        let _ = ips_estimate(&rews, &pi, &mu, 10.0, 1.96);
        let _ = snips_estimate(&rews, &pi, &mu, 10.0, 1.96);
        let _ = doubly_robust_estimate(&rews, &pi, &mu, &inc, &inc, 10.0, 1.96);
        let _ = confusion_at_threshold(&probs, &labels, 0.5);
        let _ = expected_calibration_error(&probs, &labels, 8);
        let _ = fit_temperature(&[2.0, -2.0, 3.0, -3.0], &[true, false, true, false]);
        let (act, prop) = softmax_sample_with_propensity(&[0.5, 1.2, -0.3, 0.8], 1.0, &mut rng);
        assert!(act < 4 && prop > 0.0 && prop <= 1.0);
    });
    assert_eq!(
        allocs_metrics, 0,
        "LcbGate / OPE / calibration / propensity sampling must be 0-alloc"
    );

    // 3b. RollingCausalResidualizer is strictly 0-alloc after creation
    let mut rez = watt_rl_sdk::RollingCausalResidualizer::new(8);
    let mut rez_out = [0.0f32; 10];
    let (_, allocs_rez) = count_allocs(|| {
        assert_eq!(rez.residualize_slice_into(&rews, &mut rez_out), 10);
    });
    assert_eq!(allocs_rez, 0, "RollingCausalResidualizer must be 0-alloc");

    // 3c. ChampionStore::promote_if_better_in atomically updates champion + lineage JSONL
    let tmp_dir = std::env::temp_dir().join(format!("watt_v095_promote_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let store = watt_rl_sdk::ChampionStore::open_with_filename(&tmp_dir, "champion.wrl6").unwrap();
    let cfg = watt_rl_sdk::AutoRetrainConfig::wt02_default("demo-promote", 1);
    let exp = watt_rl_sdk::ExperimentRecord::new(
        "demo-promote",
        "main",
        "routing",
        "run-promote-1",
        watt_rl_sdk::ExperimentVerdict::Held,
        "deltanet",
        1.8,
        0.9,
        None,
        watt_rl_sdk::MetricDirection::HigherIsBetter,
        "return",
    );
    let (outcome, verdict, persisted) = store
        .promote_if_better_with_lineage(
            &cfg,
            &watt_rl_sdk::LineagePromote {
                candidate_bytes: b"WRL6-BYTES",
                candidate_returns: &rews,
                incumbent_returns: &inc,
                gate: &gate,
                experiment: &exp,
                lineage_dir: Some(&tmp_dir),
            },
        )
        .unwrap();
    assert!(verdict.passed);
    assert!(matches!(
        outcome,
        watt_rl_sdk::PromoteOutcome::Promoted { generation: 1 }
    ));
    assert_eq!(persisted.verdict, watt_rl_sdk::ExperimentVerdict::Promoted);
    assert_eq!(persisted.generation, 1);
    assert_eq!(persisted.experiment_seq, 1);
    assert!(tmp_dir.join("demo-promote.jsonl").exists());
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // 4. Unified GAT CapabilityRegistry zero-copy borrowed pass
    struct BorrowedTape<'a> {
        vals: &'a [f32],
    }
    struct BorrowedFamily;
    impl CtxFamily for BorrowedFamily {
        type Ctx<'a> = BorrowedTape<'a>;
    }
    struct NoOpCap;
    impl OpsCapability<BorrowedFamily, ()> for NoOpCap {
        fn id(&self) -> &'static str {
            "noop"
        }
        fn write_flag(&self) -> &'static str {
            "ENABLE_NOOP"
        }
        fn propose<'a>(&self, ctx: &BorrowedTape<'a>) -> Option<ProposedAction<String>> {
            let _ = ctx.vals.len();
            None
        }
    }
    let reg: CapabilityRegistry<BorrowedFamily, ()> =
        CapabilityRegistry::new().with_capability(NoOpCap);
    let mut eval_out = Vec::with_capacity(2);
    let (_, allocs_cap) = count_allocs(|| {
        let ctx = BorrowedTape { vals: &obs };
        reg.run_shadow_pass_into(
            &(),
            &ctx,
            |_c, _a, m| m == CapabilityMode::Armed,
            &mut eval_out,
        );
    });
    assert_eq!(
        allocs_cap, 0,
        "GAT CapabilityRegistry::run_shadow_pass_into must be 0-alloc"
    );
}
