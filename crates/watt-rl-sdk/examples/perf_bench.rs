//! Comprehensive `--release` microbenchmark suite for every hot path in `watt-rl-sdk`.
//!
//! Run with:
//! `cargo run --release -p watt-rl-sdk --example perf_bench`

use std::hint::black_box;
use std::time::Instant;

use watt_rl_sdk::embed::{
    cosine_i8, dot_i8_simd16, max_and_mean_cosine_i8, quantize_matryoshka_into, QuantizedVec,
    QuantizedVecRef,
};
use watt_rl_sdk::eval::{summarize_episodes_in_place, Wt02LockboxEvaluator};
use watt_rl_sdk::guard::{guard_continuous_outputs, OutputBound, STREAM_DECISION};
use watt_rl_sdk::index::{CentroidBank, Int8Index};
use watt_rl_sdk::math::{fast_exp_neg_f32, fast_ln_f32, fast_tanh_f32, normalize_obs_f32};
use watt_rl_sdk::monitor::{ObsFingerprint, ObsMonitor, SlotStats};
use watt_rl_sdk::multihead::{DecisionHead, HeadKind, MultiHeadPolicy};
use watt_rl_sdk::policy::MinGruPolicy;
use watt_rl_sdk::rlvr::{grpo_group_advantages_into, grpo_token_loss, GrpoConfig};
use watt_rl_sdk::rng::Rng;
use watt_rl_sdk::sweep::{Protein, ProteinConfig, ProteinSpace};
use watt_rl_sdk::tape::{
    encode_record_slices_full, record_flags, RecordKind, SlidingWindowExtractor, TapeKey,
    TapeRecordRef,
};
use watt_rl_sdk::text::hash_bag_into;
use watt_rl_sdk::transformer::SetTransformer;

fn bench<F: FnMut()>(name: &str, iters: usize, mut f: F) {
    if let Some(filter) = std::env::args().nth(1) {
        if !name
            .to_ascii_lowercase()
            .contains(&filter.to_ascii_lowercase())
        {
            return;
        }
    }
    for _ in 0..(iters / 10).max(5) {
        f();
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    let dt = t0.elapsed();
    let ns = dt.as_secs_f64() * 1e9 / (iters as f64);
    if ns >= 1_000_000.0 {
        println!("{name:<54} {:8.3} ms/op  ({iters} iters)", ns / 1e6);
    } else if ns >= 1_000.0 {
        println!("{name:<54} {:8.2} us/op  ({iters} iters)", ns / 1e3);
    } else {
        println!("{name:<54} {:8.1} ns/op  ({iters} iters)", ns);
    }
}

fn rand_bin(
    rng: &mut Rng,
    obs_dim: usize,
    hidden: usize,
    layers: usize,
    actions: usize,
) -> MinGruPolicy {
    let n_bytes = watt_rl_sdk::expected_bin_bytes(obs_dim, hidden, layers, actions);
    let mut raw_bin = vec![0u8; n_bytes];
    for chunk in raw_bin.as_chunks_mut::<4>().0 {
        let v = (rng.next_f32() - 0.5) * 0.1;
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    MinGruPolicy::from_bin_bytes(&raw_bin, obs_dim, hidden, layers, actions).expect("mingru")
}

fn main() {
    let mut rng = Rng::from_seed(0xA21_0700_BEEF);

    // 1. MinGruPolicy H=256x2 (Quant shape) & H=384x2 (Clip RL / ASG shape)
    let mg256 = rand_bin(&mut rng, 48, 256, 2, 8);
    let mut st256 = mg256.new_state();
    let obs48: Vec<f32> = (0..48).map(|_| rng.next_f32() - 0.5).collect();
    let mut logits8 = [0.0f32; 8];
    bench(
        "MinGruPolicy::forward_step_with_value (48->256x2->8)",
        10_000,
        || {
            black_box(mg256.forward_step_with_value(black_box(&obs48), &mut st256, &mut logits8));
        },
    );

    let mg384 = rand_bin(&mut rng, 172, 384, 2, 8);
    let mut st384 = mg384.new_state();
    let obs172: Vec<f32> = (0..172).map(|_| rng.next_f32() - 0.5).collect();
    bench("MinGruPolicy::forward_step (172->384x2->8)", 5_000, || {
        black_box(mg384.forward_step(black_box(&obs172), &mut st384));
    });

    // 2. MultiHeadPolicy step_trunk + 3 heads (Shreddy's/ASG shape: 152 -> 128 x 2)
    let mh_obs_dim = 152;
    let mh_h = 128;
    let mh_layers = 2;
    let mh = MultiHeadPolicy {
        obs_dim: mh_obs_dim,
        hidden: mh_h,
        num_layers: mh_layers,
        enc_w: (0..mh_h * mh_obs_dim)
            .map(|_| (rng.next_f32() - 0.5) * 0.1)
            .collect(),
        enc_b: vec![0.0; mh_h],
        layers_interleaved: (0..mh_layers * 3 * mh_h * mh_h)
            .map(|_| (rng.next_f32() - 0.5) * 0.1)
            .collect(),
        layers_bias: vec![0.0; mh_layers * 3 * mh_h],
        heads: vec![
            DecisionHead::with_kind(
                "disc",
                HeadKind::Discrete,
                8,
                mh_h,
                vec![0.02; 8 * mh_h],
                vec![0.0; 8],
            )
            .unwrap(),
            DecisionHead::with_kind(
                "bin",
                HeadKind::BinarySigmoid,
                4,
                mh_h,
                vec![0.02; 4 * mh_h],
                vec![0.0; 4],
            )
            .unwrap(),
            DecisionHead::with_kind(
                "cont",
                HeadKind::Continuous,
                4,
                mh_h,
                vec![0.02; 4 * mh_h],
                vec![0.0; 4],
            )
            .unwrap(),
        ],
        value_w: vec![0.01; mh_h],
        value_b: 0.0,
        event: None,
        loops: 1,
    };
    let mut mh_state = mh.new_state();
    let obs152: Vec<f32> = (0..mh_obs_dim).map(|_| rng.next_f32() - 0.5).collect();
    let bounds = [OutputBound::new(-10.0, 10.0, 0.0); 4];
    let mut out_bin = [0.0f32; 4];
    let mut out_cont = [0.0f32; 4];
    let mask8 = [1u8; 8];
    bench("MultiHeadPolicy::step+3heads (152->128x2)", 20_000, || {
        mh.step_trunk(black_box(&obs152), &mut mh_state);
        black_box(mh.head_argmax_masked(0, &mh_state, &mask8));
        mh.head_sigmoid_probs(1, &mh_state, &mut out_bin);
        black_box(mh.head_continuous_guarded(2, &mh_state, &bounds, &mut out_cont));
    });

    // 3. warmup_from_tape (128 steps, 50% filtered SSL)
    let warmup_steps: Vec<(u8, &[f32])> = (0..128)
        .map(|i| ((i % 2) as u8, obs152.as_slice()))
        .collect();
    bench(
        "MultiHeadPolicy::warmup_from_tape (128/64 kept)",
        200,
        || {
            mh_state.reset();
            black_box(mh.warmup_from_tape(
                &mut mh_state,
                warmup_steps.iter().copied(),
                STREAM_DECISION,
                64,
            ));
        },
    );

    // 4. SIMD int8 kernels
    let qa: Vec<i8> = (0..128)
        .map(|_| ((rng.next_f32() * 254.0) - 127.0) as i8)
        .collect();
    let qb: Vec<i8> = (0..128)
        .map(|_| ((rng.next_f32() * 254.0) - 127.0) as i8)
        .collect();
    bench("dot_i8_simd16 (128-dim)", 2_000_000, || {
        black_box(dot_i8_simd16(black_box(&qa), black_box(&qb)));
    });
    bench("cosine_i8 (128-dim)", 1_000_000, || {
        black_box(cosine_i8(black_box(&qa), black_box(&qb)));
    });

    // 5. Int8Index::top_k_into (50,000 x 128-dim, k=16 — OW API catalog size)
    let mut idx = Int8Index::new(128);
    let mut raw128 = [0.0f32; 128];
    for id in 0..50_000u64 {
        for x in &mut raw128 {
            *x = rng.next_f32() - 0.5;
        }
        idx.upsert(id, &QuantizedVec::quantize(&raw128));
    }
    let query = QuantizedVec::quantize(&raw128);
    let mut top = [(0u64, 0.0f32); 16];
    bench("Int8Index::top_k_into (50,000 x 128d, k=16)", 200, || {
        black_box(idx.top_k_into(black_box(&query.q), &mut top));
    });

    // 6. Matryoshka bank scan (256 x 64-dim)
    let blobs: Vec<Vec<u8>> = (0..256)
        .map(|_| {
            let v: Vec<f32> = (0..64).map(|_| rng.next_f32() - 0.5).collect();
            QuantizedVec::quantize_matryoshka(&v, 64).to_bytes()
        })
        .collect();
    let bank: Vec<QuantizedVecRef<'_>> = blobs
        .iter()
        .map(|b| QuantizedVecRef::from_bytes(b).unwrap())
        .collect();
    bench("max_and_mean_cosine_i8 (256 x 64-dim)", 50_000, || {
        black_box(max_and_mean_cosine_i8(black_box(bank[0]), black_box(&bank)));
    });

    // 7. CentroidBank update (128-dim)
    let mut cbank = CentroidBank::new(128, 0.15);
    bench("CentroidBank::update_i8 (128-dim)", 1_000_000, || {
        cbank.update_i8(42, black_box(&query));
    });

    // 8. Branchless math (128 elements)
    let mut buf128 = raw128;
    let means = [0.0f32; 128];
    let inv_stds = [1.0f32; 128];
    bench("normalize_obs_f32 (128-dim)", 1_000_000, || {
        normalize_obs_f32(&mut buf128, black_box(&means), black_box(&inv_stds), 5.0);
        black_box(&buf128);
    });
    bench("fast_ln + fast_exp_neg + fast_tanh (x128)", 200_000, || {
        let mut s = 0.0f32;
        for &x in &raw128 {
            s += fast_ln_f32(x.abs() + 0.1) + fast_exp_neg_f32(x.abs()) + fast_tanh_f32(x);
        }
        black_box(s);
    });

    // 9. WT02 Tape encode + decode (152-dim obs, 4 actions)
    let mut enc_buf = Vec::with_capacity(2048);
    let rec = watt_rl_sdk::tape::TapeRecord {
        kind: RecordKind::Decision,
        flags: 0,
        ts_ms: 1_796_136_000,
        tenant_id: 1,
        stream_id: 0,
        features: obs152.clone(),
        actions: vec![1i32, 0, 2, 1],
        hidden: vec![0.0f32; 128],
        cont_targets: Vec::new(),
        group_id: None,
        reward: 0.5,
    };
    bench(
        "WT02 TapeRecord encode_into+decode (152f+128h)",
        500_000,
        || {
            enc_buf.clear();
            rec.encode_into(&mut enc_buf).unwrap();
            black_box(TapeRecordRef::decode(&enc_buf).unwrap().feature(0));
        },
    );

    // 10. ContinuousHeadGuard (16 outputs)
    let mut g_out = [1.0f32; 16];
    let g_bounds = [OutputBound::new(0.0, 10.0, 1.0); 16];
    bench("guard_continuous_outputs (16 outputs)", 2_000_000, || {
        black_box(guard_continuous_outputs(
            black_box(&mut g_out),
            black_box(&g_bounds),
        ));
    });

    // 11. GRPO group advantages (512 = 64 prompts x 8 completions, monotonic & interleaved)
    let grpo_gids_mono: Vec<u64> = (0..512u64).map(|i| i / 8).collect();
    let grpo_gids_inter: Vec<u64> = (0..512u64).map(|i| i % 64).collect();
    let grpo_rewards: Vec<f32> = (0..512).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let mut grpo_adv = vec![0.0f32; 512];
    let grpo_cfg = GrpoConfig::default();
    bench(
        "[v086] grpo_group_advantages_into (512 mono)",
        5_000,
        || {
            black_box(grpo_group_advantages_into(
                black_box(&grpo_gids_mono),
                black_box(&grpo_rewards),
                grpo_cfg,
                &mut grpo_adv,
            ));
            black_box(&grpo_adv);
        },
    );
    bench(
        "[v086] grpo_group_advantages_into (512 inter)",
        5_000,
        || {
            black_box(grpo_group_advantages_into(
                black_box(&grpo_gids_inter),
                black_box(&grpo_rewards),
                grpo_cfg,
                &mut grpo_adv,
            ));
            black_box(&grpo_adv);
        },
    );

    // 12. GRPO token loss (256 tokens with ref_logprobs)
    let new_lps: Vec<f32> = (0..256).map(|_| -rng.next_f32() * 3.0).collect();
    let old_lps: Vec<f32> = new_lps.iter().map(|&x| x + 0.05).collect();
    let ref_lps: Vec<f32> = new_lps.iter().map(|&x| x - 0.08).collect();
    bench("[v086] grpo_token_loss (256 tok + ref)", 100_000, || {
        black_box(grpo_token_loss(
            black_box(&new_lps),
            black_box(&old_lps),
            Some(black_box(&ref_lps)),
            0.75,
            grpo_cfg,
        ));
    });

    // 13. Protein GP suggest_batch (32 observations, k=4)
    let mut protein = Protein::new(ProteinSpace::wt02_default(), ProteinConfig::default());
    for i in 0..32usize {
        let cfg = protein.suggest();
        let score = 0.5 + 0.01 * (i as f64) + f64::from(rng.next_f32()) * 0.1;
        protein.observe(&cfg, score, 10.0 + (i as f64) * 0.5, false);
    }
    bench("[v086] Protein::suggest_batch (32 obs, k=4)", 200, || {
        let mut p = protein.clone();
        black_box(p.suggest_batch(4));
    });

    // 14. ObsMonitor::observe_with_drivers (152-dim healthy steady-state)
    let fp = ObsFingerprint {
        obs_dim: 152,
        schema_hash: 0,
        samples: 1000,
        slots: vec![
            SlotStats {
                mean: 0.0,
                std: 0.3,
                nonzero_rate: 1.0,
            };
            152
        ],
    };
    let mut mon = ObsMonitor::new(fp);
    for _ in 0..40 {
        let _ = mon.observe(&obs152);
    }
    bench(
        "[v086] ObsMonitor::observe_with_drivers (152d)",
        500_000,
        || {
            black_box(mon.observe_with_drivers(black_box(&obs152)));
        },
    );

    // 15. text::hash_bag_into (64-dim realistic CRM/SMS text)
    let sample_text = "Customer requested emergency commercial storefront glass replacement for double-pane tempered door in Denver CO before 4pm rush";
    let mut bag64 = [0.0f32; 64];
    bench("[v086] text::hash_bag_into (64d, 127B)", 200_000, || {
        hash_bag_into(black_box(sample_text), &mut bag64);
        black_box(&bag64);
    });

    // 16. TapeRecordRef::copy_features_into (152-dim)
    enc_buf.clear();
    rec.encode_into(&mut enc_buf).unwrap();
    let view = TapeRecordRef::decode(&enc_buf).unwrap();
    let mut feat_dst = [0.0f32; 152];
    bench(
        "[v086] TapeRecordRef::copy_features_into (152d)",
        1_000_000,
        || {
            black_box(view.copy_features_into(&mut feat_dst));
            black_box(&feat_dst);
        },
    );

    // 17. SlidingWindowExtractor::push (64-dim x W=16 steady-state)
    let mut swe = SlidingWindowExtractor::<64, 16>::new(0.2);
    let obs64: Vec<f32> = (0..64).map(|_| rng.next_f32() - 0.5).collect();
    for t in 0..32i64 {
        swe.push(t * 1000, &obs64);
    }
    let mut swe_ts = 32_000i64;
    bench(
        "[v086] SlidingWindowExtractor::push (64d x 16)",
        1_000_000,
        || {
            swe_ts += 1000;
            swe.push(swe_ts, black_box(&obs64));
            black_box(swe.last_ts_ms());
        },
    );

    // 18. normalize_obs_f32 (128-dim) alias under [v086]
    bench("[v086] normalize_obs_f32 (128-dim)", 1_000_000, || {
        normalize_obs_f32(&mut buf128, black_box(&means), black_box(&inv_stds), 5.0);
        black_box(&buf128);
    });

    // --- Round 2 [r2] benchmarks ---
    bench("[r2] CentroidBank::update_i8 (128-dim)", 1_000_000, || {
        cbank.update_i8(42, black_box(&query));
    });

    let mut q_stack = [0i8; 128];
    bench("[r2] quantize_matryoshka_into (128-dim)", 1_000_000, || {
        black_box(quantize_matryoshka_into(black_box(&raw128), &mut q_stack));
        black_box(&q_stack);
    });

    let ep_returns_src: Vec<f32> = (0..1024)
        .map(|i| {
            if i % 5 == 0 {
                0.0
            } else {
                rng.next_f32() * 4.0 - 1.5
            }
        })
        .collect();
    let mut ep_buf = ep_returns_src.clone();
    bench(
        "[r2] summarize_episodes_in_place (1024 eps)",
        20_000,
        || {
            ep_buf.copy_from_slice(&ep_returns_src);
            black_box(summarize_episodes_in_place(black_box(&mut ep_buf), 5));
        },
    );

    let mut eval_blobs: Vec<(TapeKey, Vec<u8>)> = Vec::with_capacity(512);
    for seq in 0..256u64 {
        let mut b = Vec::new();
        encode_record_slices_full(
            RecordKind::Decision,
            0,
            1_700_000_000 + (seq as i64) * 1000,
            1,
            0,
            0,
            &obs64,
            None,
            &[1i32],
            &[],
            0.0,
            &mut b,
        )
        .unwrap();
        eval_blobs.push((TapeKey::new(*b"20261202", seq), b));
        let mut rb = Vec::new();
        let seq_words = [(seq & 0xFFFF_FFFF) as i32, (seq >> 32) as i32];
        encode_record_slices_full(
            RecordKind::Reward,
            record_flags::HAS_REWARD,
            1_700_000_500 + (seq as i64) * 1000,
            1,
            0,
            0,
            &[],
            None,
            &seq_words,
            &[],
            ((seq % 7) as f32) - 2.0,
            &mut rb,
        )
        .unwrap();
        eval_blobs.push((TapeKey::new(*b"20261202", 10_000 + seq), rb));
    }
    let eval_entries: Vec<(TapeKey, &[u8])> =
        eval_blobs.iter().map(|(k, b)| (*k, b.as_slice())).collect();
    bench("[r2] Wt02LockboxEvaluator (512 recs)", 5_000, || {
        black_box(Wt02LockboxEvaluator::evaluate_keyed_correlated(
            black_box(&eval_entries),
            3,
            |_rec, rew| rew,
        ));
    });

    bench(
        "[r2] guard_continuous_outputs (16 clean)",
        2_000_000,
        || {
            black_box(guard_continuous_outputs(
                black_box(&mut g_out),
                black_box(&g_bounds),
            ));
        },
    );

    let head32 = DecisionHead::with_kind(
        "disc32",
        HeadKind::Discrete,
        32,
        128,
        (0..32 * 128).map(|_| rng.next_f32() - 0.5).collect(),
        vec![0.0; 32],
    )
    .unwrap();
    let mask32 = [1u8; 32];
    let x128: Vec<f32> = (0..128).map(|_| rng.next_f32() - 0.5).collect();
    bench("[r2] DecisionHead::argmax_masked (32x128)", 500_000, || {
        black_box(head32.argmax_masked(black_box(&x128), black_box(&mask32)));
    });

    let st = SetTransformer::new_deterministic(32, 64, 4, 128, 2, 4, 42).unwrap();
    let mut st_scratch = st.new_scratch(32);
    let st_entities: Vec<f32> = (0..32 * 32).map(|_| rng.next_f32() - 0.5).collect();
    let mut st_scores = vec![0.0f32; 32 * 4];
    bench(
        "[r2] SetTransformer::forward_into (32x32->64x2)",
        1_000,
        || {
            st.forward_into(black_box(&st_entities), 32, &mut st_scratch, &mut st_scores)
                .unwrap();
            black_box(&st_scores);
        },
    );
}
