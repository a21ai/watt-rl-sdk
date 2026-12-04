//! Integration tests for `watt-rl-sdk v0.7.2` Pit-of-Success containers:
//! - `VerifiedEngine<C, Ctx>` (schema refusal, auto-warmup on boot & `poll_reload`,
//!   `EpisodeReset::{PerEntity, InactivitySecs, FixedSteps, Continuous}`, zero-alloc `step`)
//! - Stream & schema-tagged `WT02` + `EpisodeExporter` `(stream_id, schema_hash)` filtering
//! - `stamp_wmd1_footer` idempotency

use watt_rl_sdk::{
    encode_record_slices_tagged, expected_bin_bytes, schema_hash_fields, stamp_wmd1_footer,
    AutoRetrainConfig, ChampionStore, DecisionHead, EpisodeExporter, EpisodeReset, EvalSummary,
    FeatureCodec, HeadKind, MultiHeadPolicy, OutputBound, PolicyMetadata, RecordKind, Rng,
    ShadowLogger, TapeKey, TapeRecordRef, VerifiedEngine,
};

#[global_allocator]
static ALLOC: watt_alloc_count::Counting = watt_alloc_count::Counting::SYSTEM;

struct TestCtx {
    x0: f32,
    x1: f32,
    x2: f32,
    x3: f32,
}

struct TestCodec;

impl FeatureCodec<TestCtx> for TestCodec {
    const OBS_DIM: usize = 4;
    const SCHEMA_VERSION: u32 = 1;

    fn schema_hash() -> u64 {
        schema_hash_fields(
            Self::SCHEMA_VERSION,
            Self::OBS_DIM,
            &["x0", "x1", "x2", "x3"],
        )
    }

    fn encode(&self, ctx: &TestCtx, out: &mut [f32]) {
        out[0] = ctx.x0;
        out[1] = ctx.x1;
        out[2] = ctx.x2;
        out[3] = ctx.x3;
    }
}

fn make_wrl6_bytes(seed: u64, schema_hash: u64) -> Vec<u8> {
    let mut rng = Rng::from_seed(seed);
    let obs_dim = 4;
    let hidden = 8;
    let layers = 1;
    let pol = MultiHeadPolicy::new(
        obs_dim,
        hidden,
        layers,
        (0..hidden * obs_dim)
            .map(|_| (rng.next_f32() - 0.5) * 0.2)
            .collect(),
        vec![0.0; hidden],
        vec![(0..3 * hidden * hidden)
            .map(|_| (rng.next_f32() - 0.5) * 0.2)
            .collect()],
        vec![vec![0.0; 3 * hidden]],
        vec![
            DecisionHead::with_kind(
                "disc",
                HeadKind::Discrete,
                3,
                hidden,
                vec![0.05; 3 * hidden],
                vec![0.0; 3],
            )
            .unwrap(),
            DecisionHead::with_kind(
                "cont",
                HeadKind::Continuous,
                2,
                hidden,
                vec![0.5; 2 * hidden],
                vec![0.0; 2],
            )
            .unwrap(),
        ],
        vec![0.01; hidden],
        0.0,
    )
    .unwrap();
    let mut bytes = pol.to_bytes();
    if schema_hash != 0 {
        let meta = PolicyMetadata {
            schema_hash,
            ..PolicyMetadata::default()
        };
        stamp_wmd1_footer(&mut bytes, meta).unwrap();
    }
    bytes
}

fn make_bin_bytes(seed: u64, schema_hash: u64) -> Vec<u8> {
    let mut rng = Rng::from_seed(seed);
    let n = expected_bin_bytes(4, 8, 1, 3);
    let mut bytes = vec![0u8; n];
    for c in bytes.as_chunks_mut::<4>().0 {
        c.copy_from_slice(&((rng.next_f32() - 0.5) * 0.2).to_le_bytes());
    }
    let meta = PolicyMetadata {
        obs_dim: 4,
        hidden_size: 8,
        num_layers: 1,
        num_actions: 3,
        schema_hash,
        ..PolicyMetadata::default()
    };
    stamp_wmd1_footer(&mut bytes, meta).unwrap();
    bytes
}

#[test]
fn verified_engine_refuses_schema_mismatch_and_zero_alloc_steps() {
    watt_alloc_count::assert_installed();
    let good_hash = TestCodec::schema_hash();

    // 1. Refuse missing WMD1 footer and mismatched schema_hash
    let no_footer = make_wrl6_bytes(1, 0);
    assert!(VerifiedEngine::load_and_warmup(
        &no_footer,
        TestCodec,
        vec![],
        0,
        EpisodeReset::Continuous,
        core::iter::empty::<(u8, &[f32])>(),
        0,
    )
    .is_err());

    let wrong_hash = make_wrl6_bytes(1, good_hash ^ 0xdead);
    assert!(VerifiedEngine::load_and_warmup(
        &wrong_hash,
        TestCodec,
        vec![],
        0,
        EpisodeReset::Continuous,
        core::iter::empty::<(u8, &[f32])>(),
        0,
    )
    .is_err());

    // 2. Load valid .wrl6 with warmup filtered by stream_id
    let good_wrl6 = make_wrl6_bytes(42, good_hash);
    let obs_hist = [0.5f32, -0.2, 0.3, 0.1];
    let tape: [(u8, &[f32]); 6] = [
        (0, &obs_hist),
        (1, &obs_hist), // other stream -> skipped
        (0, &obs_hist),
        (2, &obs_hist), // other stream -> skipped
        (0, &obs_hist),
        (0, &obs_hist),
    ];
    let mut engine = VerifiedEngine::load_and_warmup(
        &good_wrl6,
        TestCodec,
        vec![
            OutputBound::new(-1.0, 1.0, 0.0),
            OutputBound::new(0.0, 10.0, 1.0),
        ],
        0,
        EpisodeReset::InactivitySecs(300),
        tape.iter().copied(),
        4,
    )
    .expect("valid verified engine");
    assert!(engine.last_warmup().is_warm);
    assert_eq!(engine.last_warmup().steps_replayed, 4);
    assert_eq!(engine.last_warmup().steps_skipped, 2);
    assert!(engine.state().hidden.iter().any(|&v| v.abs() > 1e-6));

    // 3. Zero-alloc step + inactivity reset + WT02 encode
    let ctx = TestCtx {
        x0: 0.2,
        x1: 0.4,
        x2: -0.3,
        x3: 0.8,
    };
    let mut cont_out = [0.0f32; 2];
    let ((), allocs) = watt_alloc_count::count(|| {
        let r1 = engine.step(&ctx, 1_000_000, Some(7));
        assert!(!r1);
        let r2 = engine.step(&ctx, 1_100_000, Some(7)); // +100s < 300s
        assert!(!r2);
        let r3 = engine.step(&ctx, 1_500_000, Some(7)); // +400s >= 300s -> resets!
        assert!(r3);
        let _ = engine.argmax();
        let _ = engine.head_continuous_guarded(1, &mut cont_out);
        let raw = engine
            .encode_last_step_wt02(RecordKind::Decision, 0, 1_500_000, 1, &[1], true, 0.5)
            .unwrap();
        let decoded = TapeRecordRef::decode(raw).unwrap();
        assert_eq!(decoded.stream_id, 0);
        assert_eq!(decoded.schema_hash(), good_hash);
    });
    assert_eq!(
        allocs, 0,
        "VerifiedEngine::step + WT02 encode must be 0 allocs"
    );

    // 4. Test FixedSteps(8) reset (Worth) and PerEntity reset
    let mut worth_engine = VerifiedEngine::load_and_warmup(
        &make_bin_bytes(7, good_hash),
        TestCodec,
        vec![],
        0,
        EpisodeReset::FixedSteps(8),
        core::iter::empty::<(u8, &[f32])>(),
        0,
    )
    .expect("valid .bin verified engine");
    for i in 0..8 {
        assert!(!worth_engine.step(&ctx, i * 1000, Some(1)));
    }
    assert!(worth_engine.step(&ctx, 8000, Some(1))); // 9th step triggers FixedSteps(8) reset!

    let mut entity_engine = VerifiedEngine::load_and_warmup(
        &good_wrl6,
        TestCodec,
        vec![],
        0,
        EpisodeReset::PerEntity,
        core::iter::empty::<(u8, &[f32])>(),
        0,
    )
    .unwrap();
    assert!(!entity_engine.step(&ctx, 1000, Some(10)));
    assert!(!entity_engine.step(&ctx, 2000, Some(10)));
    assert!(entity_engine.step(&ctx, 3000, Some(11))); // entity changed -> reset!
}

#[test]
fn verified_engine_hot_reload_auto_warms_and_exporter_filters_stream_schema() {
    let good_hash = TestCodec::schema_hash();
    let other_hash = schema_hash_fields(2, 4, &["a", "b", "c", "d"]);
    let dir = std::env::temp_dir().join(format!("watt_v072_hot_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = ChampionStore::open(&dir).unwrap();
    let cfg = AutoRetrainConfig::default_for("test-vert", "https://example.com/repo");
    let eval_ok = EvalSummary {
        num_episodes: 10,
        num_active: 8,
        mean_return: 1.2,
        median_return: 1.0,
        median_active_return: 1.1,
        trimmed_mean_top_k: 0.9,
        win_rate: 0.7,
        active_rate: 0.8,
        max_drawdown: 0.05,
        worst_episode: -0.1,
        best_episode: 2.0,
    };

    let v1 = make_wrl6_bytes(10, good_hash);
    store.promote_if_better(&cfg, &v1, &eval_ok, None).unwrap();

    let obs_hist = [0.25f32, 0.5, -0.25, 0.75];
    let tape: [(u8, &[f32]); 4] = [(0, &obs_hist); 4];
    let mut engine = VerifiedEngine::load_from_store_and_warmup(
        &store,
        TestCodec,
        vec![],
        0,
        EpisodeReset::Continuous,
        tape.iter().copied(),
        4,
    )
    .unwrap();
    assert!(engine
        .poll_reload(&store, tape.iter().copied(), 4)
        .unwrap()
        .is_none());

    // Promote v2 and verify poll_reload hot-swaps AND auto-warms MinGruState
    let v2 = make_wrl6_bytes(99, good_hash);
    store.promote_if_better(&cfg, &v2, &eval_ok, None).unwrap();
    let rep = engine
        .poll_reload(&store, tape.iter().copied(), 4)
        .unwrap()
        .expect("should reload v2");
    assert!(rep.is_warm);
    assert_eq!(rep.steps_replayed, 4);
    assert!(engine.state().hidden.iter().any(|&v| v.abs() > 1e-6));

    // Stream & schema filtering on EpisodeExporter
    let exp_dir = std::env::temp_dir().join(format!("watt_v072_exp_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&exp_dir);
    let mut exporter = EpisodeExporter::create(&exp_dir, 4, 1)
        .unwrap()
        .with_stream_and_schema(0, good_hash);

    let mut buf = Vec::with_capacity(256);
    let ts = 1_796_136_000_000i64;
    // Matching (stream=0, schema=good_hash)
    encode_record_slices_tagged(
        RecordKind::Decision,
        0,
        ts,
        1,
        0,
        good_hash,
        &obs_hist,
        &[1],
        &[],
        1.0,
        &mut buf,
    )
    .unwrap();
    assert!(exporter
        .push_record_bytes(TapeKey::from_ts_ms(ts, 1), &buf)
        .unwrap());

    // Wrong stream (stream=1, schema=good_hash) -> skipped
    encode_record_slices_tagged(
        RecordKind::Decision,
        0,
        ts,
        1,
        1,
        good_hash,
        &obs_hist,
        &[1],
        &[],
        1.0,
        &mut buf,
    )
    .unwrap();
    assert!(!exporter
        .push_record_bytes(TapeKey::from_ts_ms(ts, 2), &buf)
        .unwrap());

    // Wrong schema (stream=0, schema=other_hash) -> skipped
    encode_record_slices_tagged(
        RecordKind::Decision,
        0,
        ts,
        1,
        0,
        other_hash,
        &obs_hist,
        &[1],
        &[],
        1.0,
        &mut buf,
    )
    .unwrap();
    assert!(!exporter
        .push_record_bytes(TapeKey::from_ts_ms(ts, 3), &buf)
        .unwrap());

    // ShadowLogger with schema_hash also matches
    let mut logger = ShadowLogger::new(1, 0, 10, 256).with_schema_hash(good_hash);
    logger
        .log_decision(ts, &obs_hist, &[2], &[], 0.5, true, false, |k, v| {
            exporter.push_record_bytes(k, v).map(|_| ())
        })
        .unwrap();

    assert_eq!(exporter.skipped_filtered(), 2);
    let summary = exporter.finish().unwrap();
    assert_eq!(summary.num_steps, 2);
    assert_eq!(summary.num_episodes, 1);

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&exp_dir);
}

#[test]
fn wt02_shard_writer_reader_roundtrip_with_emb_and_zero_allocs() {
    use watt_rl_sdk::{Wt02ShardReader, Wt02ShardStreamReader, Wt02ShardWriter};
    watt_alloc_count::assert_installed();

    let schema = TestCodec::schema_hash();
    let obs = [0.1f32, 0.2, 0.3, 0.4];
    let emb = [10i8, -20, 30, -40, 50, -60, 70, -80];
    let acts = [2i32];

    let mut out = Vec::with_capacity(4096);
    {
        let mut w = Wt02ShardWriter::new(&mut out).unwrap();
        // Warmup once
        w.write_record(
            RecordKind::Decision,
            0,
            1_796_136_000_000,
            1,
            0,
            schema,
            &obs,
            Some((0.01, &emb)),
            &acts,
            &[],
            1.25,
        )
        .unwrap();
        let ((), allocs) = watt_alloc_count::count(|| {
            for i in 1..10i64 {
                w.write_record(
                    RecordKind::Decision,
                    0,
                    1_796_136_000_000 + i * 1000,
                    1,
                    0,
                    schema,
                    &obs,
                    Some((0.01, &emb)),
                    &acts,
                    &[],
                    1.25,
                )
                .unwrap();
            }
        });
        assert_eq!(allocs, 0, "Wt02ShardWriter::write_record must be 0 allocs");
        assert_eq!(w.records_written(), 10);
        let _ = w.finish().unwrap();
    }

    // Zero-copy slice reader (0 allocs)
    let mut count = 0usize;
    let ((), read_allocs) = watt_alloc_count::count(|| {
        let mut r = Wt02ShardReader::new(&out).unwrap();
        while let Some(rec) = r.next_record() {
            let rec = rec.unwrap();
            assert_eq!(rec.stream_id, 0);
            assert_eq!(rec.schema_hash(), schema);
            assert_eq!(rec.num_features(), 4);
            let (scale, raw_emb) = rec.emb_i8_raw().expect("emb_i8 present");
            assert!((scale - 0.01).abs() < 1e-6);
            assert_eq!(raw_emb.len(), 8);
            assert_eq!(raw_emb[0] as i8, 10);
            assert_eq!(raw_emb[7] as i8, -80);
            count += 1;
        }
    });
    assert_eq!(read_allocs, 0, "Wt02ShardReader must be 0 allocs");
    assert_eq!(count, 10);

    // Streaming reader over &[u8]
    let mut sr = Wt02ShardStreamReader::new(out.as_slice()).unwrap();
    let mut scount = 0usize;
    while let Some(rec) = sr.next_record().unwrap() {
        assert_eq!(rec.schema_hash(), schema);
        scount += 1;
    }
    assert_eq!(scount, 10);
}
