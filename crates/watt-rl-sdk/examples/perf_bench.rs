//! Comprehensive `--release` microbenchmark suite for every hot path in `watt-rl-sdk`.
//!
//! Run with:
//! `cargo run --release -p watt-rl-sdk --example perf_bench`

use std::hint::black_box;
use std::time::Instant;

use watt_rl_sdk::embed::{
    cosine_i8, dot_i8_simd16, max_and_mean_cosine_i8, QuantizedVec, QuantizedVecRef,
};
use watt_rl_sdk::guard::{guard_continuous_outputs, OutputBound, STREAM_DECISION};
use watt_rl_sdk::index::{CentroidBank, Int8Index};
use watt_rl_sdk::math::{fast_exp_neg_f32, fast_ln_f32, fast_tanh_f32, normalize_obs_f32};
use watt_rl_sdk::multihead::{DecisionHead, HeadKind, MultiHeadPolicy};
use watt_rl_sdk::policy::MinGruPolicy;
use watt_rl_sdk::rng::Rng;
use watt_rl_sdk::tape::{RecordKind, TapeRecordRef};

fn bench<F: FnMut()>(name: &str, iters: usize, mut f: F) {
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
}
