//! Comprehensive full-SDK `--release` benchmark & `watt-alloc-count` suite covering
//! ALL 4 crates (`watt-rl-sdk`, `watt-client`, `watt-store`, `watt-alloc-count`):
//! both hot paths AND cold/bulk/I/O paths.
//!
//! Run with:
//! `cargo run --release -p watt-client --example full_sdk_bench`

use std::hint::black_box;
use std::time::Instant;

use watt_client::{DatasetCache, R2Config};
use watt_rl_sdk::embed::{cosine_i8_pre, dot_i8_simd16, inv_norm_i8, QuantizedVec};
use watt_rl_sdk::index::{Int8Index, TapeKvStore};
use watt_rl_sdk::math::fast_ln_pos_4;
use watt_rl_sdk::multihead::{DecisionHead, HeadKind, MultiHeadPolicy};
use watt_rl_sdk::policy::MinGruPolicy;
use watt_rl_sdk::rng::Rng;
use watt_rl_sdk::tape::{
    encode_record_slices_tagged, DailyWt02Sink, RecordKind, TapeKey, TapeRecordRef,
    Wt02ShardReader, Wt02ShardWriter,
};
use watt_rl_sdk::{
    expected_bin_bytes, schema_hash_fields, stamp_wmd1_footer, AutoRetrainConfig, ChampionStore,
    EpisodeExporter, EpisodeReset, EvalSummary, FeatureCodec, ObsFingerprintBuilder, ObsMonitor,
    OutputBound, PolicyMetadata, RewardJoinMonitor, ShadowLogger, VerifiedEngine,
};
use watt_store::MemoryKvStore;

#[global_allocator]
static ALLOC: watt_alloc_count::Counting = watt_alloc_count::Counting::SYSTEM;

struct BenchCtx([f32; 48]);
struct BenchCodec;

impl FeatureCodec<BenchCtx> for BenchCodec {
    const OBS_DIM: usize = 48;
    const SCHEMA_VERSION: u32 = 1;
    fn schema_hash() -> u64 {
        schema_hash_fields(1, 48, &["bench_obs_48"])
    }
    fn encode(&self, ctx: &BenchCtx, out: &mut [f32]) {
        out[..48].copy_from_slice(&ctx.0);
    }
}

fn bench<F: FnMut()>(name: &str, iters: usize, mut f: F) {
    for _ in 0..(iters / 10).max(3) {
        f();
    }
    let ((), one_allocs) = watt_alloc_count::count(&mut f);
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    let dt = t0.elapsed();
    let ns = dt.as_secs_f64() * 1e9 / (iters as f64);
    if ns >= 1_000_000.0 {
        println!(
            "{name:<52} {:8.3} ms/op  allocs={one_allocs:<4} ({iters} iters)",
            ns / 1e6
        );
    } else if ns >= 1_000.0 {
        println!(
            "{name:<52} {:8.2} us/op  allocs={one_allocs:<4} ({iters} iters)",
            ns / 1e3
        );
    } else {
        println!(
            "{name:<52} {:8.1} ns/op  allocs={one_allocs:<4} ({iters} iters)",
            ns
        );
    }
}

fn rand_bin_bytes(
    rng: &mut Rng,
    obs_dim: usize,
    hidden: usize,
    layers: usize,
    actions: usize,
) -> Vec<u8> {
    let n_bytes = expected_bin_bytes(obs_dim, hidden, layers, actions);
    let mut raw_bin = vec![0u8; n_bytes];
    for chunk in raw_bin.as_chunks_mut::<4>().0 {
        let v = (rng.next_f32() - 0.5) * 0.1;
        chunk.copy_from_slice(&v.to_le_bytes());
    }
    raw_bin
}

fn rand_multihead(
    rng: &mut Rng,
    obs_dim: usize,
    hidden: usize,
    layers: usize,
    num_heads: usize,
) -> MultiHeadPolicy {
    let heads = (0..num_heads)
        .map(|i| {
            let kind = match i % 3 {
                0 => HeadKind::Discrete,
                1 => HeadKind::BinarySigmoid,
                _ => HeadKind::Continuous,
            };
            DecisionHead::with_kind(
                format!("h{i}"),
                kind,
                8,
                hidden,
                (0..8 * hidden)
                    .map(|_| (rng.next_f32() - 0.5) * 0.1)
                    .collect(),
                vec![0.0; 8],
            )
            .unwrap()
        })
        .collect();
    MultiHeadPolicy::new(
        obs_dim,
        hidden,
        layers,
        (0..hidden * obs_dim)
            .map(|_| (rng.next_f32() - 0.5) * 0.1)
            .collect(),
        vec![0.0; hidden],
        (0..layers)
            .map(|_| {
                (0..3 * hidden * hidden)
                    .map(|_| (rng.next_f32() - 0.5) * 0.1)
                    .collect()
            })
            .collect(),
        (0..layers).map(|_| vec![0.0; 3 * hidden]).collect(),
        heads,
        vec![0.01; hidden],
        0.0,
    )
    .unwrap()
}

fn main() {
    watt_alloc_count::assert_installed();
    let mut rng = Rng::from_seed(0xA21_0702_CAFE);

    println!("=== HOT PATHS: MinGRU / MultiHead / VerifiedEngine ===");

    // 1. MinGruPolicy::forward_step (H=128, H=256, H=384, L=2)
    let raw128 = rand_bin_bytes(&mut rng, 48, 128, 2, 8);
    let mg128 = MinGruPolicy::from_bin_bytes(&raw128, 48, 128, 2, 8).unwrap();
    let mut st128 = mg128.new_state();
    let obs48: Vec<f32> = (0..48).map(|_| rng.next_f32() - 0.5).collect();
    bench("MinGru::forward_step (48->128x2->8)", 20_000, || {
        black_box(mg128.forward_step(black_box(&obs48), &mut st128));
    });

    let raw256 = rand_bin_bytes(&mut rng, 48, 256, 2, 8);
    let mg256 = MinGruPolicy::from_bin_bytes(&raw256, 48, 256, 2, 8).unwrap();
    let mut st256 = mg256.new_state();
    bench("MinGru::forward_step (48->256x2->8)", 10_000, || {
        black_box(mg256.forward_step(black_box(&obs48), &mut st256));
    });

    let raw384 = rand_bin_bytes(&mut rng, 172, 384, 2, 8);
    let mg384 = MinGruPolicy::from_bin_bytes(&raw384, 172, 384, 2, 8).unwrap();
    let mut st384 = mg384.new_state();
    let obs172: Vec<f32> = (0..172).map(|_| rng.next_f32() - 0.5).collect();
    bench("MinGru::forward_step (172->384x2->8)", 5_000, || {
        black_box(mg384.forward_step(black_box(&obs172), &mut st384));
    });

    // 2. MinGruPolicy::forward_batch_4 (H=256, H=384)
    let mut s256_0 = mg256.new_state();
    let mut s256_1 = mg256.new_state();
    let mut s256_2 = mg256.new_state();
    let mut s256_3 = mg256.new_state();
    bench("MinGru::forward_batch_4 (48->256x2->8)", 5_000, || {
        black_box(mg256.forward_batch_4(
            [
                black_box(&obs48),
                black_box(&obs48),
                black_box(&obs48),
                black_box(&obs48),
            ],
            [&mut s256_0, &mut s256_1, &mut s256_2, &mut s256_3],
        ));
    });

    let mut s384_0 = mg384.new_state();
    let mut s384_1 = mg384.new_state();
    let mut s384_2 = mg384.new_state();
    let mut s384_3 = mg384.new_state();
    bench("MinGru::forward_batch_4 (172->384x2->8)", 2_000, || {
        black_box(mg384.forward_batch_4(
            [
                black_box(&obs172),
                black_box(&obs172),
                black_box(&obs172),
                black_box(&obs172),
            ],
            [&mut s384_0, &mut s384_1, &mut s384_2, &mut s384_3],
        ));
    });

    // 3. MultiHeadPolicy::step_trunk + 6 heads (H=128, H=256)
    let mh128 = rand_multihead(&mut rng, 152, 128, 2, 6);
    let mut mh128_st = mh128.new_state();
    let obs152: Vec<f32> = (0..152).map(|_| rng.next_f32() - 0.5).collect();
    let mut head_out = [0.0f32; 8];
    let bounds8 = [OutputBound::new(-10.0, 10.0, 0.0); 8];
    let mask8 = [1u8; 8];
    bench("MultiHead::step+6heads (152->128x2)", 10_000, || {
        mh128.step_trunk(black_box(&obs152), &mut mh128_st);
        for h in 0..6 {
            match h % 3 {
                0 => {
                    black_box(mh128.head_argmax_masked(h, &mh128_st, &mask8));
                }
                1 => {
                    mh128.head_sigmoid_probs(h, &mh128_st, &mut head_out);
                }
                _ => {
                    black_box(mh128.head_continuous_guarded(h, &mh128_st, &bounds8, &mut head_out));
                }
            }
        }
    });

    let mh256 = rand_multihead(&mut rng, 152, 256, 2, 6);
    let mut mh256_st = mh256.new_state();
    bench("MultiHead::step+6heads (152->256x2)", 5_000, || {
        mh256.step_trunk(black_box(&obs152), &mut mh256_st);
        for h in 0..6 {
            match h % 3 {
                0 => {
                    black_box(mh256.head_argmax_masked(h, &mh256_st, &mask8));
                }
                1 => {
                    mh256.head_sigmoid_probs(h, &mh256_st, &mut head_out);
                }
                _ => {
                    black_box(mh256.head_continuous_guarded(h, &mh256_st, &bounds8, &mut head_out));
                }
            }
        }
    });

    // 4. VerifiedEngine::step (48->128x2->8 .bin)
    let mut stamped128 = raw128.clone();
    stamp_wmd1_footer(
        &mut stamped128,
        PolicyMetadata {
            obs_dim: 48,
            hidden_size: 128,
            num_layers: 2,
            num_actions: 8,
            schema_hash: BenchCodec::schema_hash(),
            ..PolicyMetadata::default()
        },
    )
    .unwrap();
    let mut v_eng = VerifiedEngine::load_and_warmup(
        &stamped128,
        BenchCodec,
        vec![],
        0,
        EpisodeReset::InactivitySecs(300),
        core::iter::empty::<(u8, &[f32])>(),
        0,
    )
    .unwrap();
    let mut ctx_arr = [0.0f32; 48];
    ctx_arr.copy_from_slice(&obs48);
    let bctx = BenchCtx(ctx_arr);
    let mut ts_cursor = 1_000_000i64;
    bench("VerifiedEngine::step (48->128x2->8)", 20_000, || {
        ts_cursor += 1000;
        black_box(v_eng.step(black_box(&bctx), ts_cursor, Some(1)));
    });

    // 4b. v0.7.3 ObsMonitor + ObsFingerprintBuilder + RewardJoinMonitor
    let mut fp_b48 = ObsFingerprintBuilder::new(48, BenchCodec::schema_hash());
    for _ in 0..64 {
        fp_b48.push(&obs48);
    }
    let fp48 = fp_b48.finish();
    let mut v_eng_mon = VerifiedEngine::load_and_warmup(
        &stamped128,
        BenchCodec,
        vec![],
        0,
        EpisodeReset::InactivitySecs(300),
        core::iter::empty::<(u8, &[f32])>(),
        0,
    )
    .unwrap()
    .with_obs_monitor(ObsMonitor::new(fp48));
    bench(
        "VerifiedEngine::step + ObsMonitor (48->128x2)",
        20_000,
        || {
            ts_cursor += 1000;
            black_box(v_eng_mon.step(black_box(&bctx), ts_cursor, Some(1)));
        },
    );

    let mut fp_b152 = ObsFingerprintBuilder::new(152, 0xABCD);
    for _ in 0..64 {
        fp_b152.push(&obs152);
    }
    let fp152 = fp_b152.finish();
    let mut mon152 = ObsMonitor::new(fp152);
    for _ in 0..64 {
        mon152.observe(&obs152);
    }
    bench("v0.7.3 ObsMonitor::observe (152d, warm)", 500_000, || {
        black_box(mon152.observe(black_box(&obs152)));
    });
    let mut fp_live = ObsFingerprintBuilder::new(152, 0xABCD);
    bench("v0.7.3 ObsFingerprintBuilder::push (152d)", 500_000, || {
        fp_live.push(black_box(&obs152));
    });
    let rj_mon = RewardJoinMonitor::new();
    bench("v0.7.3 RewardJoinMonitor::record+report", 2_000_000, || {
        rj_mon.record_decision();
        black_box(rj_mon.report());
    });

    println!("\n=== HOT PATHS: Int8Index / SIMD / Math / WT02 / Poll ===");

    // 5. Int8Index::top_k_into_excluding (4K, 60K, 175K x 128d, k=16)
    let mut raw128_v = [0.0f32; 128];
    for &n_vecs in &[4_000u64, 60_000, 175_000] {
        let mut idx = Int8Index::new(128);
        for id in 0..n_vecs {
            for x in &mut raw128_v {
                *x = rng.next_f32() - 0.5;
            }
            idx.upsert(id, &QuantizedVec::quantize(&raw128_v));
        }
        let q = QuantizedVec::quantize(&raw128_v);
        let mut top = [(0u64, 0.0f32); 16];
        let iters = match n_vecs {
            4_000 => 1_000,
            60_000 => 100,
            _ => 30,
        };
        let label = format!("Int8Index::top_k_excl ({n_vecs} x 128d, k=16)");
        bench(&label, iters, || {
            black_box(idx.top_k_into_excluding(black_box(&q.q), Some(0), &mut top));
        });
    }

    // 6. dot_i8_simd16, cosine_i8_pre, fast_ln_pos_4
    let qa: Vec<i8> = (0..128)
        .map(|_| ((rng.next_f32() * 254.0) - 127.0) as i8)
        .collect();
    let qb: Vec<i8> = (0..128)
        .map(|_| ((rng.next_f32() * 254.0) - 127.0) as i8)
        .collect();
    let inv_a = inv_norm_i8(&qa);
    let inv_b = inv_norm_i8(&qb);
    bench("dot_i8_simd16 (128d)", 2_000_000, || {
        black_box(dot_i8_simd16(black_box(&qa), black_box(&qb)));
    });
    bench("cosine_i8_pre (128d)", 2_000_000, || {
        black_box(cosine_i8_pre(black_box(&qa), inv_a, black_box(&qb), inv_b));
    });
    let xs4 = [0.25f32, 1.0, std::f32::consts::E, 123.45];
    bench("fast_ln_pos_4 (4 lanes)", 5_000_000, || {
        black_box(fast_ln_pos_4(black_box(xs4)));
    });

    // 7. WT02 encode_tagged + decode
    let mut wt_buf = Vec::with_capacity(2048);
    let acts4 = [1i32, 0, 2, 1];
    let hid128 = vec![0.1f32; 128];
    bench("WT02 encode_tagged+decode (152f+128h)", 500_000, || {
        encode_record_slices_tagged(
            RecordKind::Decision,
            0,
            1_796_136_000,
            1,
            0,
            0x1234_5678,
            black_box(&obs152),
            &acts4,
            &hid128,
            0.5,
            &mut wt_buf,
        )
        .unwrap();
        black_box(TapeRecordRef::decode(&wt_buf).unwrap().schema_hash());
    });

    // 8. ChampionStore::poll_reload (unchanged mtime)
    let champ_dir = std::env::temp_dir().join(format!("watt_bench_champ_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&champ_dir);
    let store = ChampionStore::open(&champ_dir).unwrap();
    let cfg = AutoRetrainConfig::default_for("bench", "https://example.com/repo");
    let eval_ok = EvalSummary {
        num_episodes: 10,
        num_active: 10,
        mean_return: 1.0,
        median_return: 1.0,
        median_active_return: 1.0,
        trimmed_mean_top_k: 1.0,
        win_rate: 1.0,
        active_rate: 1.0,
        max_drawdown: 0.0,
        worst_episode: 1.0,
        best_episode: 1.0,
    };
    store
        .promote_if_better(&cfg, &stamped128, &eval_ok, None)
        .unwrap();
    let mut last_gen = store.champion_generation();
    bench("ChampionStore::poll_reload (unchanged)", 100_000, || {
        black_box(store.poll_reload(&mut last_gen));
    });

    println!("\n=== COLD / BULK / I/O PATHS (ALL 4 CRATES) ===");

    // 9. Weight loading (.bin H=384x2 & .wrl6 H=256x2)
    let wrl6_256 = mh256.to_bytes();
    bench("MinGruPolicy::from_bin_bytes (172->384x2)", 200, || {
        black_box(MinGruPolicy::from_bin_bytes(black_box(&raw384), 172, 384, 2, 8).unwrap());
    });
    bench(
        "MultiHeadPolicy::from_bytes (.wrl6 152->256x2)",
        200,
        || {
            black_box(MultiHeadPolicy::from_bytes(black_box(&wrl6_256)).unwrap());
        },
    );

    // 10. Bulk WT02 shard write + read (1,000 records)
    let mut shard_buf = Vec::with_capacity(2 * 1024 * 1024);
    bench("Wt02ShardWriter (1000 recs, 152f+128i8)", 50, || {
        shard_buf.clear();
        let mut w = Wt02ShardWriter::new(&mut shard_buf).unwrap();
        for i in 0..1000i64 {
            w.write_record(
                RecordKind::Decision,
                0,
                1_796_136_000 + i,
                1,
                0,
                0xABCD,
                &obs152,
                Some((0.01, &qa)),
                &acts4,
                &[],
                0.5,
            )
            .unwrap();
        }
        let _ = w.finish().unwrap();
    });
    bench("Wt02ShardReader (1000 recs zero-copy)", 2_000, || {
        let mut r = Wt02ShardReader::new(black_box(&shard_buf)).unwrap();
        let mut sum = 0u64;
        while let Some(rec) = r.next_record() {
            sum += rec.unwrap().schema_hash();
        }
        black_box(sum);
    });
    let daily_dir = std::env::temp_dir().join(format!("watt_bench_daily_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&daily_dir);
    let mut dsink = DailyWt02Sink::open(&daily_dir).unwrap();
    dsink.append_raw(1_796_136_000_000, &wt_buf).unwrap();
    bench("v0.7.3 DailyWt02Sink::append_raw (1 rec)", 200_000, || {
        dsink
            .append_raw(1_796_136_000_000, black_box(&wt_buf))
            .unwrap();
    });
    let _ = std::fs::remove_dir_all(&daily_dir);

    // 11. EpisodeExporter + ShadowLogger bulk (1,000 steps)
    let exp_dir = std::env::temp_dir().join(format!("watt_bench_exp_{}", std::process::id()));
    let mut slog = ShadowLogger::new(1, 0, 1, 2048).with_schema_hash(0xABCD);
    bench(
        "ShadowLogger::log_decision (152f+4a, no sink IO)",
        200_000,
        || {
            let _ = slog.log_decision(
                1_796_136_000,
                &obs152,
                &acts4,
                &[],
                0.5,
                false,
                false,
                |k, v| {
                    black_box((k, v.len()));
                    Ok::<(), ()>(())
                },
            );
        },
    );
    bench("EpisodeExporter::push_step (1000x152f)", 50, || {
        let mut exp = EpisodeExporter::create(&exp_dir, 152, 4).unwrap();
        for _ in 0..1000 {
            exp.push_step(20261201, &obs152, &acts4, 0.5, false)
                .unwrap();
        }
        black_box(exp.finish().unwrap());
    });

    // 12. watt-client: R2Config::presign_url + DatasetCache::sha256_file (1 MiB)
    let r2 = R2Config {
        endpoint: "https://acct123.r2.cloudflarestorage.com".into(),
        bucket: "watt-rl-datasets".into(),
        access_key_id: "AKIA_BENCH".into(),
        secret_access_key: "SECRET_BENCH_KEY_0123456789".into(),
    };
    bench("watt-client: R2Config::presign_url (S3v4)", 50_000, || {
        black_box(r2.presign_url("PUT", "quant/20261201.wt02.zst", 900));
    });
    let sha_file = std::env::temp_dir().join(format!("watt_bench_1m_{}.bin", std::process::id()));
    std::fs::write(&sha_file, vec![0x5Au8; 1024 * 1024]).unwrap();
    bench(
        "watt-client: DatasetCache::sha256_file (1 MiB)",
        200,
        || {
            black_box(DatasetCache::sha256_file(&sha_file).unwrap());
        },
    );

    // 13. watt-store: MemoryKvStore prefix scan (500 keys) + put
    let kv = MemoryKvStore::new();
    for i in 0..500u64 {
        let k = TapeKey::from_ts_ms(1_796_136_000_000, i);
        kv.put(k.as_bytes(), &wt_buf).unwrap();
    }
    let day_prefix = TapeKey::from_ts_ms(1_796_136_000_000, 0).day_prefix();
    bench(
        "watt-store: MemoryKvStore::scan_prefix (500 keys)",
        2_000,
        || {
            black_box(kv.scan_prefix(&day_prefix, 500).unwrap());
        },
    );
    bench(
        "watt-store: MemoryKvStore::scan_prefix_with (500)",
        20_000,
        || {
            let mut total_bytes = 0usize;
            black_box(
                kv.scan_prefix_with(&day_prefix, 500, |_k, v| {
                    total_bytes += v.len();
                    true
                })
                .unwrap(),
            );
            black_box(total_bytes);
        },
    );

    let _ = std::fs::remove_dir_all(&champ_dir);
    let _ = std::fs::remove_dir_all(&exp_dir);
    let _ = std::fs::remove_file(&sha_file);
}
