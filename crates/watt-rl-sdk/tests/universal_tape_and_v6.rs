//! Strict 0-allocation, round-trip, and performance verification for `watt-rl-sdk` v0.2:
//! - Universal Event Tape (`TapeKey`, `TapeRecord`, zero-copy `TapeRecordRef`, `SlidingWindowExtractor`)
//! - Unified Multi-Head `PolicyV6` (`MultiHeadPolicy`, single shared MinGRU trunk + K heads)
//! - Closed-Loop `ShadowLogger` & `MinGruState` Checkpoints (`WRS1`)
//! - Universal Binary `EpisodeExporter` (`obs.bin`, `act.bin`, `rew.bin`, `done.bin`, `meta.json`)

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use watt_rl_sdk::{
    decode_state_checkpoint, encode_state_checkpoint, yyyymmdd_from_ts_ms, DecisionHead,
    EpisodeExporter, MultiHeadPolicy, RecordKind, Rng, ShadowLogger, SlidingWindowExtractor,
    TapeKey, TapeRecord, TapeRecordRef,
};

struct CountingAlloc;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.with(Cell::get) {
            ALLOCS.with(|c| c.set(c.get() + 1));
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ARMED.with(Cell::get) {
            ALLOCS.with(|c| c.set(c.get() + 1));
        }
        System.realloc(ptr, layout, new_size)
    }
}

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, u64) {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let out = f();
    ARMED.with(|a| a.set(false));
    let n = ALLOCS.with(Cell::get);
    (out, n)
}

#[test]
fn tape_key_ordering_and_zero_alloc_codec_roundtrip() {
    // 2024-02-29T12:00:00Z (leap day) = 1709208000000 ms
    assert_eq!(&yyyymmdd_from_ts_ms(1_709_208_000_000), b"20240229");
    // 2026-11-30T00:00:00Z = 1796006400000 ms
    let ts = 1_796_006_400_000i64;
    let k1 = TapeKey::from_ts_ms(ts, 1);
    let k2 = TapeKey::from_ts_ms(ts, 2);
    let k3 = TapeKey::from_ts_ms(ts + 86_400_000, 0);
    assert_eq!(&k1.day_prefix(), b"20261130");
    assert_eq!(k1.day_u32(), 20_261_130);
    assert_eq!(k1.seq(), 1);
    assert!(k1 < k2 && k2 < k3);
    assert_eq!(TapeKey::from_slice(k2.as_bytes()), Some(k2));

    let rec = TapeRecord {
        kind: RecordKind::Decision,
        flags: watt_rl_sdk::record_flags::SHADOW | watt_rl_sdk::record_flags::HAS_REWARD,
        ts_ms: ts,
        tenant_id: 42,
        stream_id: 7,
        features: vec![1.0, -2.5, 0.25, 4.0],
        actions: vec![2, 0, 3, 1],
        hidden: vec![0.1, 0.2, 0.3, 0.4],
        cont_targets: Vec::new(),
        group_id: None,
        reward: 1.75,
    };

    // Also verify native f32 continuous targets (HAS_CONT_TARGETS) round-trip + 0-alloc decode!
    let mut cont_buf = Vec::with_capacity(256);
    watt_rl_sdk::TapeRecordBuilder::new(RecordKind::Decision, ts)
        .stream(2)
        .schema_hash(0xCAFE_BABE)
        .features(&[1.0, 2.0])
        .actions(&[0])
        .decision_seq(777)
        .cont_targets(&[1425.5, 0.185, 312.0])
        .reward(2.5)
        .encode_into(&mut cont_buf)
        .unwrap();
    let cont_view = TapeRecordRef::decode(&cont_buf).unwrap();
    assert_eq!(cont_view.decision_seq(), Some(777));
    assert_eq!(cont_view.num_cont_targets(), 3);
    assert_eq!(cont_view.cont_target(0), Some(1425.5));
    assert_eq!(cont_view.cont_target(1), Some(0.185));
    assert_eq!(cont_view.cont_target(2), Some(312.0));
    let mut dst_cont = [0.0f32; 3];
    assert_eq!(cont_view.copy_cont_targets_into(&mut dst_cont), 3);
    assert_eq!(dst_cont, [1425.5, 0.185, 312.0]);
    let owned_cont = TapeRecord::decode(&cont_buf).unwrap();
    assert_eq!(owned_cont.cont_targets, vec![1425.5, 0.185, 312.0]);

    let mut buf = Vec::with_capacity(256);
    rec.encode_into(&mut buf).unwrap();

    // Hot path: encode_into (warmed buffer) + zero-copy TapeRecordRef::decode must do 0 allocs!
    let (decoded_ok, allocs) = count_allocs(|| {
        rec.encode_into(&mut buf).unwrap();
        let view = TapeRecordRef::decode(&buf).unwrap();
        let mut f_out = [0.0f32; 4];
        let mut a_out = [0i32; 4];
        view.copy_features_into(&mut f_out);
        view.copy_actions_into(&mut a_out);
        view.tenant_id == 42 && f_out[1] == -2.5 && a_out[2] == 3 && view.is_shadow()
    });
    assert!(decoded_ok);
    assert_eq!(
        allocs, 0,
        "TapeRecord encode/decode allocated {allocs} times"
    );

    let owned = TapeRecord::decode(&buf).unwrap();
    assert_eq!(owned, rec);
}

#[test]
fn sliding_window_extractor_is_zero_alloc_and_accurate() {
    let mut ext = SlidingWindowExtractor::<8, 4>::new(0.5);
    let mut obs = [0.0f32; 8];
    let feat = [2.0, 4.0, 6.0, 8.0, 1.0, 3.0, 5.0, 7.0];

    let (_, allocs) = count_allocs(|| {
        for step in 0..16 {
            ext.push(1_700_000_000_000 + step * 1000, &feat);
            ext.extract_mean(&mut obs);
        }
    });
    assert_eq!(allocs, 0, "SlidingWindowExtractor allocated {allocs} times");
    assert_eq!(ext.len(), 4);
    assert!((obs[0] - 2.0).abs() < 1e-6);
    assert!((ext.ema()[3] - 8.0).abs() < 1e-6);
}

#[test]
fn policy_v6_multihead_roundtrip_zero_alloc_and_fast() {
    let obs_dim = 16;
    let hidden = 64;
    let num_layers = 1;
    let mut rng = Rng::from_seed(0xA21_0001);
    let mut rand_vec =
        |n: usize| -> Vec<f32> { (0..n).map(|_| (rng.next_f32() - 0.5) * 0.2).collect() };

    let heads = vec![
        DecisionHead::new("staffing", 5, hidden, rand_vec(5 * hidden), rand_vec(5)).unwrap(),
        DecisionHead::new("reorder", 4, hidden, rand_vec(4 * hidden), rand_vec(4)).unwrap(),
        DecisionHead::new("promo", 3, hidden, rand_vec(3 * hidden), rand_vec(3)).unwrap(),
        DecisionHead::new("shrinkage", 2, hidden, rand_vec(2 * hidden), rand_vec(2)).unwrap(),
    ];

    let policy = MultiHeadPolicy::new(
        obs_dim,
        hidden,
        num_layers,
        rand_vec(hidden * obs_dim),
        rand_vec(hidden),
        vec![rand_vec(3 * hidden * hidden)],
        vec![rand_vec(3 * hidden)],
        heads,
        rand_vec(hidden),
        0.1,
    )
    .unwrap();

    // Binary WRL6 round-trip
    let bin = policy.to_bytes();
    let loaded = MultiHeadPolicy::from_bytes(&bin).unwrap();
    assert_eq!(loaded.head_index("promo"), Some(2));
    assert_eq!(loaded.heads.len(), 4);

    let mut st_a = policy.new_state();
    let mut st_b = loaded.new_state();
    let obs = [0.25f32; 16];
    let mut act_a = [0i32; 4];
    let mut act_b = [0i32; 4];
    let mut logits = [0.0f32; 5];

    // Bit-exact match between original and WRL6-reloaded PolicyV6
    policy.forward_all(&obs, &mut st_a, &mut act_a);
    loaded.forward_all(&obs, &mut st_b, &mut act_b);
    assert_eq!(act_a, act_b);
    assert_eq!(st_a.hidden, st_b.hidden);

    // Zero-alloc inference guard + perf sanity (1000 steps)
    let t0 = Instant::now();
    let (_, allocs) = count_allocs(|| {
        for _ in 0..1000 {
            loaded.forward_all(&obs, &mut st_b, &mut act_b);
            loaded.head_logits(0, &st_b, &mut logits);
            let _v = loaded.value(&st_b);
        }
    });
    let us_per_step = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;
    assert_eq!(
        allocs, 0,
        "MultiHeadPolicy::forward_all allocated {allocs} times"
    );
    eprintln!("[perf] PolicyV6 (16->64, 4 heads): {us_per_step:.2} us/step (0 allocs)");
}

#[test]
fn shadow_logger_state_checkpoint_and_binary_exporter_are_zero_alloc() {
    let mut st = watt_rl_sdk::MinGruState::with_dims(1, 32, 4);
    for (i, h) in st.hidden.iter_mut().enumerate() {
        *h = (i as f32) * 0.05;
    }
    let mut ckpt_buf = Vec::with_capacity(256);
    encode_state_checkpoint(&st, 1_796_006_400_000, 99, 0xCAFE_BABE, &mut ckpt_buf);

    let mut restored = watt_rl_sdk::MinGruState::with_dims(1, 32, 4);
    let (meta, ckpt_allocs) = count_allocs(|| {
        encode_state_checkpoint(&st, 1_796_006_400_000, 99, 0xCAFE_BABE, &mut ckpt_buf);
        decode_state_checkpoint(&ckpt_buf, &mut restored).unwrap()
    });
    assert_eq!(ckpt_allocs, 0);
    assert_eq!(meta.step, 99);
    assert_eq!(meta.policy_hash, 0xCAFE_BABE);
    assert_eq!(restored.hidden, st.hidden);

    // End-to-end closed-loop ShadowLogger -> EpisodeExporter with 0 per-record allocs!
    let tmp = std::env::temp_dir().join(format!("watt_rl_sdk_export_test_{}", std::process::id()));
    let mut exporter = EpisodeExporter::create(&tmp, 8, 4).unwrap();
    let mut logger = ShadowLogger::new(101, 1, 0, 512);
    let obs = [0.5f32; 8];
    let acts = [1i32, 2, 0, 3];

    let (_, loop_allocs) = count_allocs(|| {
        for step in 0..20 {
            let done = step % 10 == 9;
            logger
                .log_decision(
                    1_796_006_400_000 + step * 5_000,
                    &obs,
                    &acts,
                    &st.hidden,
                    1.25,
                    done,
                    true,
                    |key, bytes| exporter.push_record_bytes(key, bytes).map(|_| ()),
                )
                .unwrap();
        }
    });
    assert_eq!(
        loop_allocs, 0,
        "ShadowLogger -> EpisodeExporter allocated {loop_allocs} times"
    );

    let summary = exporter.finish().unwrap();
    assert_eq!(summary.num_steps, 20);
    assert_eq!(summary.num_episodes, 2);
    assert_eq!(summary.day_min, 20_261_130);
    assert_eq!(
        std::fs::metadata(tmp.join("obs.bin")).unwrap().len(),
        20 * 8 * 4
    );
    assert_eq!(
        std::fs::metadata(tmp.join("act.bin")).unwrap().len(),
        20 * 4 * 4
    );
    assert_eq!(
        std::fs::metadata(tmp.join("rew.bin")).unwrap().len(),
        20 * 4
    );
    assert_eq!(std::fs::metadata(tmp.join("done.bin")).unwrap().len(), 20);
    let meta_json = std::fs::read_to_string(tmp.join("meta.json")).unwrap();
    assert!(meta_json.contains("\"num_steps\":20"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn policy_v6_matches_mingru_policy_bit_for_bit() {
    let obs_dim = 16;
    let hidden = 32;
    let num_layers = 2;
    let num_actions = 5;
    let mut rng = Rng::from_seed(0xA21_BEEF);
    let mut rand_vec =
        |n: usize| -> Vec<f32> { (0..n).map(|_| (rng.next_f32() - 0.5) * 0.2).collect() };

    let w_enc = rand_vec(hidden * obs_dim);
    let w_layers = vec![rand_vec(3 * hidden * hidden), rand_vec(3 * hidden * hidden)];
    let w_dec = rand_vec(num_actions * hidden);

    let single = watt_rl_sdk::MinGruPolicy::from_weights(
        obs_dim,
        hidden,
        num_layers,
        num_actions,
        w_enc.clone(),
        w_layers.clone(),
        w_dec.clone(),
    )
    .unwrap();

    let head = DecisionHead::new(
        "primary",
        num_actions,
        hidden,
        w_dec,
        vec![0.0; num_actions],
    )
    .unwrap();
    let multi = MultiHeadPolicy::new(
        obs_dim,
        hidden,
        num_layers,
        w_enc,
        vec![0.0; hidden],
        w_layers,
        vec![vec![0.0; 3 * hidden]; num_layers],
        vec![head],
        vec![],
        0.0,
    )
    .unwrap();

    let mut st_single = single.new_state();
    let mut st_multi = multi.new_state();
    let mut logits_single = [0.0f32; 5];
    let mut logits_multi = [0.0f32; 5];

    for step in 0..25 {
        let obs: Vec<f32> = (0..obs_dim)
            .map(|j| ((step * obs_dim + j) as f32 * 0.07).sin())
            .collect();
        let (a_single, _) =
            single.forward_step_with_value(&obs, &mut st_single, &mut logits_single);
        let mut a_multi = [0i32; 1];
        multi.forward_all(&obs, &mut st_multi, &mut a_multi);
        multi.head_logits(0, &st_multi, &mut logits_multi);

        assert_eq!(
            a_single as i32, a_multi[0],
            "action mismatch at step {step}"
        );
        assert_eq!(
            st_single.hidden, st_multi.hidden,
            "hidden mismatch at step {step}"
        );
        for (x, y) in logits_single.iter().zip(logits_multi.iter()) {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "logit bit mismatch at step {step}"
            );
        }
    }
}

#[test]
fn v03_typed_heads_masked_softmax_sigmoid_and_continuous_are_zero_alloc() {
    let obs_dim = 8;
    let hidden = 16;
    let mut rng = Rng::from_seed(0xA21_0300);
    let mut rv = |n: usize| -> Vec<f32> { (0..n).map(|_| (rng.next_f32() - 0.5) * 0.4).collect() };

    let heads = vec![
        DecisionHead::with_kind(
            "dispatch",
            watt_rl_sdk::HeadKind::Discrete,
            4,
            hidden,
            rv(4 * hidden),
            vec![0.1, 2.0, 1.0, -0.5],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "voice_auc",
            watt_rl_sdk::HeadKind::BinarySigmoid,
            3,
            hidden,
            rv(3 * hidden),
            vec![0.0, 1.0, -1.0],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "kelly_size",
            watt_rl_sdk::HeadKind::Continuous,
            2,
            hidden,
            rv(2 * hidden),
            vec![0.25, -0.1],
        )
        .unwrap(),
    ];

    let policy = MultiHeadPolicy::new(
        obs_dim,
        hidden,
        1,
        rv(hidden * obs_dim),
        rv(hidden),
        vec![rv(3 * hidden * hidden)],
        vec![rv(3 * hidden)],
        heads,
        rv(hidden),
        0.0,
    )
    .unwrap();

    // Round-trip WRL6 v7 typed heads
    let bytes = policy.to_bytes();
    let loaded = MultiHeadPolicy::from_bytes(&bytes).unwrap();
    assert_eq!(loaded.heads[0].kind, watt_rl_sdk::HeadKind::Discrete);
    assert_eq!(loaded.heads[1].kind, watt_rl_sdk::HeadKind::BinarySigmoid);
    assert_eq!(loaded.heads[2].kind, watt_rl_sdk::HeadKind::Continuous);

    let mut st = loaded.new_state();
    let obs = [0.3f32; 8];
    let mask = [1u8, 0, 1, 1]; // block action 1 (highest bias)
    let mut probs = [0.0f32; 4];
    let mut sigs = [0.0f32; 3];
    let mut cont = [0.0f32; 2];

    let (masked_act, allocs) = count_allocs(|| {
        loaded.step_trunk(&obs, &mut st);
        let a = loaded.head_argmax_masked(0, &st, &mask).unwrap();
        loaded.head_softmax_probs(0, &st, 0.5, Some(&mask), &mut probs);
        loaded.head_sigmoid_probs(1, &st, &mut sigs);
        loaded.head_continuous(2, &st, &mut cont);
        a
    });
    assert_eq!(allocs, 0, "typed head inference allocated {allocs} times");
    assert_ne!(masked_act, 1, "masked-out action 1 must not be chosen");
    assert_eq!(probs[1], 0.0, "masked-out action probability must be 0.0");
    assert!((probs.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    for &p in &sigs {
        assert!((0.0..=1.0).contains(&p));
    }
    assert!(cont.iter().all(|v| v.is_finite()));
}

#[test]
fn v03_dt_tracking_ssl_event_export_and_delayed_reward_join() {
    // 1. Irregular dt tracking in SlidingWindowExtractor (0 allocs)
    let mut ext = SlidingWindowExtractor::<4, 4>::new(0.5);
    let (_, dt_allocs) = count_allocs(|| {
        ext.push(1_796_006_400_000, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(ext.dt_s(), 0.0);
        ext.push(1_796_006_410_000, &[2.0, 3.0, 4.0, 5.0]); // +10s
    });
    assert_eq!(dt_allocs, 0);
    assert!((ext.dt_s() - 10.0).abs() < 1e-5);
    assert!((ext.log1p_dt() - 10.0f32.ln_1p()).abs() < 1e-5);

    // 2. Mixed Event (SSL) + Decision + delayed correlated Reward -> EpisodeExporter join
    let tmp = std::env::temp_dir().join(format!("watt_rl_sdk_v03_ssl_join_{}", std::process::id()));
    let mut exporter = EpisodeExporter::create_with_options(
        &tmp,
        4,
        2,
        watt_rl_sdk::ExportOptions {
            include_ssl_events: true,
            join_delayed_rewards: true,
            allow_obs_resize: false,
        },
    )
    .unwrap();

    let mut logger = ShadowLogger::new(7, 1, 100, 512);
    let mut ev_buf = Vec::with_capacity(128);
    let ts0 = 1_796_006_400_000i64;

    // Raw unlabeled Event tick (for next-event SSL pretraining)
    watt_rl_sdk::encode_record_slices(
        RecordKind::Event,
        0,
        ts0,
        7,
        1,
        &[1.0, 2.0, 3.0, 4.0],
        &[],
        &[],
        0.0,
        &mut ev_buf,
    )
    .unwrap();
    exporter
        .push_record_bytes(TapeKey::from_ts_ms(ts0, 99), &ev_buf)
        .unwrap();

    // Decision step with immediate reward 0.5
    let dec_key = logger
        .log_decision(
            ts0 + 5_000,
            &[4.0, 3.0, 2.0, 1.0],
            &[1, 0],
            &[0.1; 8],
            0.5,
            true,
            false,
            |k, b| exporter.push_record_bytes(k, b).map(|_| ()),
        )
        .unwrap();

    // Delayed real-world reward (+2.5) arriving 48h later correlated to `dec_key.seq()`
    logger
        .log_correlated_reward(ts0 + 48 * 3_600_000, dec_key.seq(), 2.5, false, |k, b| {
            exporter.push_record_bytes(k, b).map(|_| ())
        })
        .unwrap();

    let summary = exporter.finish().unwrap();
    assert_eq!(summary.num_steps, 2); // 1 SSL event + 1 Decision
    assert_eq!(summary.num_ssl_events, 1);
    assert_eq!(summary.delayed_rewards_joined, 1);
    assert_eq!(summary.num_episodes, 1);

    // Verify rew.bin has [0.0 (event), 3.0 (0.5 immediate + 2.5 delayed)]
    let rew_bytes = std::fs::read(tmp.join("rew.bin")).unwrap();
    assert_eq!(rew_bytes.len(), 8);
    let r0 = f32::from_le_bytes(rew_bytes[0..4].try_into().unwrap());
    let r1 = f32::from_le_bytes(rew_bytes[4..8].try_into().unwrap());
    assert_eq!(r0, 0.0);
    assert!(
        (r1 - 3.0).abs() < 1e-6,
        "expected joined reward 3.0, got {r1}"
    );

    // Verify is_decision.bin = [0, 1] and ts_ms.bin has 2 i64 timestamps
    assert_eq!(
        std::fs::read(tmp.join("is_decision.bin")).unwrap(),
        vec![0u8, 1u8]
    );
    assert_eq!(std::fs::metadata(tmp.join("ts_ms.bin")).unwrap().len(), 16);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn v04_text_hash_bag_magic_envelope_business_day_and_constraints_are_zero_alloc() {
    // 1. ASG Glass: zero-alloc FNV-1a word + bigram L2 text hash bag
    let mut bag_a = [0.0f32; 32];
    let mut bag_b = [0.0f32; 32];
    let (_, text_allocs) = count_allocs(|| {
        watt_rl_sdk::hash_bag_into(
            "Hi Stefan, need a frameless shower glass quote!",
            &mut bag_a,
        );
        watt_rl_sdk::hash_bag_into("hi stefan need a frameless shower glass quote", &mut bag_b);
    });
    assert_eq!(text_allocs, 0);
    assert_eq!(
        bag_a, bag_b,
        "hash_bag_into must be case/punctuation invariant"
    );
    let l2: f32 = bag_a.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((l2 - 1.0).abs() < 1e-5, "expected unit L2 norm, got {l2}");

    // 2. Shreddy's Tacos: collision-free WT02 magic + local 2am business-day TapeKey
    // 2026-11-30 08:30:00 UTC = 2026-11-30 01:30:00 America/Denver (UTC-7) -> business day 20261129!
    let ts_0130_denver_ms = 1_796_027_400_000i64;
    let k_utc = TapeKey::from_ts_ms(ts_0130_denver_ms, 7);
    let k_biz = TapeKey::from_ts_ms_offset(ts_0130_denver_ms, -7 * 3600, 2, 7);
    assert_eq!(&k_utc.day_prefix(), b"20261130");
    assert_eq!(&k_biz.day_prefix(), b"20261129");

    let mut magic_buf = Vec::with_capacity(128);
    watt_rl_sdk::encode_record_slices_magic(
        RecordKind::Decision,
        watt_rl_sdk::record_flags::CLAMPED,
        ts_0130_denver_ms,
        1,
        2,
        &[1.0, 2.0],
        &[0],
        &[],
        0.5,
        &mut magic_buf,
    )
    .unwrap();
    let (decoded, magic_allocs) = count_allocs(|| {
        assert!(TapeRecordRef::matches_magic(&magic_buf));
        TapeRecordRef::decode(&magic_buf).unwrap()
    });
    assert_eq!(magic_allocs, 0);
    assert!(decoded.is_clamped());
    assert_eq!(decoded.num_features(), 2);

    // 3. Operational ConstraintMask + clamped_continuous
    let mut cm = watt_rl_sdk::ConstraintMask::<8>::allow_all(4);
    cm.forbid(2);
    assert!(!cm.is_allowed(2));
    assert_eq!(cm.as_slice(), &[1, 1, 0, 1]);
    assert_eq!(watt_rl_sdk::clamped_continuous(12.5, 4.0, 8.0), (8.0, true));
    assert_eq!(watt_rl_sdk::clamped_continuous(6.0, 4.0, 8.0), (6.0, false));
}

#[test]
fn v04_quant_burst_entity_lock_eval_harness_and_json_mingru_loaders() {
    // 1. Quant: same-slot burst + primary_entity_id lock (0 allocs)
    let mut ext = SlidingWindowExtractor::<2, 4>::new(0.5).with_primary_entity(42);
    let (_, ext_allocs) = count_allocs(|| {
        assert!(ext.push_for_entity(1_000, 42, &[10.0, 1.0]));
        assert!(ext.push_for_entity(1_000, 42, &[10.0, 2.0])); // same slot!
        assert!(!ext.push_for_entity(1_000, 999, &[999.0, 999.0])); // secondary pool ignored!
    });
    assert_eq!(ext_allocs, 0);
    assert_eq!(ext.same_slot_burst(), 2);
    assert_eq!(ext.secondary_event_count(), 1);
    let mut obs = [0.0f32; 2];
    ext.extract_mean(&mut obs);
    assert!(
        (obs[0] - 10.0).abs() < 1e-6,
        "secondary pool polluted primary price!"
    );

    // 2. Quant: zero-alloc anti-gaming eval harness + latency decay check
    let mut returns = [0.01f32, 0.02, -0.005, 0.015, 0.50, 0.0, 0.01];
    let (summary, eval_allocs) =
        count_allocs(|| watt_rl_sdk::summarize_episodes_in_place(&mut returns, 1));
    assert_eq!(eval_allocs, 0);
    assert!(summary.passes_lockbox_gate(0.5, 0.05));
    assert!(summary.trimmed_mean_top_k < summary.mean_return);
    assert!(watt_rl_sdk::latency_decay_ok(
        &[(0, 0.25), (1, 0.15), (2, 0.08), (4, -0.01)],
        2
    ));
    assert!(!watt_rl_sdk::latency_decay_ok(&[(0, 0.25), (1, -0.02)], 1));

    // 3. ASG + Quant: MultiHeadPolicy::from_json_str + from_mingru_policy parity
    let json = r#"{
        "obs_dim": 2, "hidden": 2, "num_layers": 1,
        "enc_w": [0.5, -0.5, 0.25, 0.25],
        "layers_w": [[0.1,0.0, 0.0,0.1, 0.2,0.0, 0.0,0.2, 0.3,0.0, 0.0,0.3]],
        "heads": [
            {"name": "voice", "kind": "binary_sigmoid", "num_actions": 1, "weight": [0.5, -0.5], "bias": [0.1]}
        ]
    }"#;
    let p_json = MultiHeadPolicy::from_json_str(json).unwrap();
    assert_eq!(p_json.heads[0].kind, watt_rl_sdk::HeadKind::BinarySigmoid);
    let mut st = p_json.new_state();
    p_json.step_trunk(&[1.0, 0.5], &mut st);
    let mut sig = [0.0f32; 1];
    assert!(p_json.head_sigmoid_probs(0, &st, &mut sig));
    assert!((0.0..=1.0).contains(&sig[0]));

    let single = watt_rl_sdk::MinGruPolicy::from_weights(
        2,
        2,
        1,
        3,
        vec![0.5, -0.5, 0.25, 0.25],
        vec![vec![0.1; 12]],
        vec![0.2, -0.1, 0.0, 0.3, -0.2, 0.4],
    )
    .unwrap();
    let converted = MultiHeadPolicy::from_mingru_policy(&single, "trade");
    let mut st_s = single.new_state();
    let mut st_m = converted.new_state();
    let mut ls = [0.0f32; 3];
    let mut lm = [0.0f32; 3];
    let (a_s, _) = single.forward_step_with_value(&[0.7, -0.3], &mut st_s, &mut ls);
    let mut a_m = [0i32; 1];
    converted.forward_all(&[0.7, -0.3], &mut st_m, &mut a_m);
    converted.head_logits(0, &st_m, &mut lm);
    assert_eq!(a_s as i32, a_m[0]);
    assert_eq!(ls, lm);
}

#[test]
fn v05_embed_matryoshka_bank_scan_and_multimodal_json_are_zero_alloc() {
    // 1. Build multimodal OpenAI-compatible request JSON (text + image_url + image_base64)
    let req = watt_rl_sdk::build_embed_request_json(
        watt_rl_sdk::WATT_EMBED_MODEL,
        &[
            watt_rl_sdk::EmbedInput::text("frameless shower quote"),
            watt_rl_sdk::EmbedInput::multimodal("photo", "https://example.com/a.jpg"),
            watt_rl_sdk::EmbedInput::multimodal_base64("thumb", "AAAA"),
        ],
        64,
        Some("cluster leads"),
    );
    assert!(req.contains("\"qwen3-vl-embedding-2b\""));
    assert!(req.contains("data:image/jpeg;base64,AAAA"));

    // 2. Parse response JSON and quantize Matryoshka prefix
    let resp = r#"{"data":[{"index":1,"embedding":[0.0,1.0,0.0,0.0,9.0]},{"index":0,"embedding":[1.0,0.0,0.0,0.0,9.0]}]}"#;
    let qvecs = watt_rl_sdk::parse_embed_response_quantized(resp, 4).unwrap();
    assert_eq!(qvecs.len(), 2);
    assert_eq!(qvecs[0].q.len(), 4);
    assert!(qvecs[0].cosine(&qvecs[0]) > 0.99);
    assert!(qvecs[0].cosine(&qvecs[1]).abs() < 0.05);

    // 3. Zero-alloc quantize_matryoshka_into, dequantize_into, max_and_mean_cosine_i8, top_k_cosine_i8
    let b0 = qvecs[0].to_bytes();
    let b1 = qvecs[1].to_bytes();
    let r0 = watt_rl_sdk::QuantizedVecRef::from_bytes(&b0).unwrap();
    let r1 = watt_rl_sdk::QuantizedVecRef::from_bytes(&b1).unwrap();
    let bank = [r0, r1];
    let mut stack_q = [0i8; 4];
    let mut obs_out = [0.0f32; 4];
    let mut top = [(0usize, 0.0f32); 2];

    let ((max_c, mean_c, n_top), allocs) = count_allocs(|| {
        let s = watt_rl_sdk::quantize_matryoshka_into(&[1.0, 0.0, 0.0, 0.0, 9.0], &mut stack_q);
        watt_rl_sdk::dequantize_into(s, &stack_q, &mut obs_out);
        let (mx, mn) = watt_rl_sdk::max_and_mean_cosine_i8(r0, &bank);
        let nt = watt_rl_sdk::top_k_cosine_i8(r0, &bank, &mut top);
        (mx, mn, nt)
    });
    assert_eq!(allocs, 0, "embed hot path allocated {allocs} times");
    assert!((obs_out[0] - 1.0).abs() < 0.02);
    assert!(max_c > 0.98 && mean_c > 0.45 && n_top == 2);
    assert_eq!(top[0].0, 0);
}

#[test]
fn v05_autoloop_trigger_sandbox_spec_champion_store_and_puffer4_multihead_bin() {
    // 1. RetrainTrigger with multi-counter thresholds + quiet hours + 56B persistence (0 allocs)
    let mut cfg = watt_rl_sdk::AutoRetrainConfig::default_for(
        "shreddys",
        "https://github.com/a21ai/shreddys-boulder",
    );
    cfg.min_new_steps = 100;
    cfg.min_new_decisions = 10;
    cfg.min_new_episodes = 2;
    cfg.min_new_delayed_rewards = 3;
    cfg.quiet_hours_utc = Some((9, 13)); // 09:00..13:00 UTC

    let mut trig = watt_rl_sdk::RetrainTrigger::new();
    let counts = watt_rl_sdk::RetrainCounts {
        total_steps: 150,
        total_decisions: 12,
        total_events: 138,
        total_episodes: 4,
        total_delayed_rewards: 5,
    };
    let ts_10am_utc = 10 * 3_600_000i64;
    let ts_15pm_utc = 15 * 3_600_000i64;
    let (_, trig_allocs) = count_allocs(|| {
        assert!(!trig.should_trigger(&cfg, counts, ts_15pm_utc)); // outside quiet hours
        assert!(trig.should_trigger(&cfg, counts, ts_10am_utc));
        trig.record_triggered(counts, ts_10am_utc);
        let raw = trig.to_bytes();
        assert_eq!(watt_rl_sdk::RetrainTrigger::from_bytes(&raw), Some(trig));
    });
    assert_eq!(trig_allocs, 0);

    // 2. SandboxJobSpec JSON includes k8s HTTP callback + offline vendor + seeds
    let mut job = watt_rl_sdk::SandboxJobSpec::from_config(&cfg, 900);
    job.dataset_url = Some("https://shreddys.internal/rl/episodes".into());
    job.champion_callback_url = Some("https://shreddys.internal/rl/champion".into());
    job.seeds = vec![42, 7];
    let job_json = job.to_json();
    assert!(job_json.contains("\"dataset_url\":\"https://shreddys.internal/rl/episodes\""));
    assert!(job_json.contains("\"seeds\":[42,7]"));

    // 3. ChampionStore: Live guard, custom domain gate, generation poll_reload, atomic rollback
    let tmp = std::env::temp_dir().join(format!("watt_rl_sdk_v05_champ_{}", std::process::id()));
    let store = watt_rl_sdk::ChampionStore::open_with_filename(&tmp, "champion.bin").unwrap();
    let mut live_cfg = cfg.clone();
    live_cfg.target_stage = watt_rl_sdk::TargetStage::Live;
    assert_eq!(
        store
            .try_promote_with_gate(
                &live_cfg,
                b"v1",
                0.9,
                None,
                watt_rl_sdk::MetricDirection::HigherIsBetter,
                || true
            )
            .unwrap(),
        watt_rl_sdk::PromoteOutcome::RejectedLiveGuard
    );

    let mut seen_gen = 0u64;
    assert_eq!(
        store
            .try_promote_with_gate(
                &cfg,
                b"weights_v1",
                0.88,
                None,
                watt_rl_sdk::MetricDirection::HigherIsBetter,
                || true
            )
            .unwrap(),
        watt_rl_sdk::PromoteOutcome::Promoted { generation: 1 }
    );
    assert!(store.poll_reload(&mut seen_gen).is_some());
    assert_eq!(seen_gen, 1);
    assert!(store.poll_reload(&mut seen_gen).is_none());

    assert_eq!(
        store
            .try_promote_with_gate(
                &cfg,
                b"weights_v2",
                0.93,
                Some(0.88),
                watt_rl_sdk::MetricDirection::HigherIsBetter,
                || true
            )
            .unwrap(),
        watt_rl_sdk::PromoteOutcome::Promoted { generation: 2 }
    );
    assert_eq!(std::fs::read(store.champion_path()).unwrap(), b"weights_v2");
    assert!(store.rollback().unwrap());
    assert_eq!(std::fs::read(store.champion_path()).unwrap(), b"weights_v1");
    let _ = std::fs::remove_dir_all(&tmp);

    // 4. MultiHeadPolicy::from_puffer4_bin (Clip-RL direct multi-head raw .bin loader)
    let obs_dim = 4;
    let hidden = 8;
    let num_layers = 1;
    let n_bytes = watt_rl_sdk::expected_bin_bytes(obs_dim, hidden, num_layers, 5);
    let raw_bin = vec![0u8; n_bytes];
    let mh = MultiHeadPolicy::from_puffer4_bin(
        &raw_bin,
        obs_dim,
        hidden,
        num_layers,
        &[("cut", 3), ("style", 2)],
    )
    .unwrap();
    assert_eq!(mh.heads.len(), 2);
    assert_eq!(mh.heads[0].num_actions, 3);
    assert_eq!(mh.heads[1].num_actions, 2);
    assert_eq!(mh.value_w.len(), hidden);
}

#[test]
fn v06_autoloop_scheduler_and_simd_256_bank_scan_perf() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    // 1. AutoLoopScheduler triggers in-process in pure Rust and persists trigger.bin
    let tmp = std::env::temp_dir().join(format!("watt_rl_sdk_v06_sched_{}", std::process::id()));
    let mut cfg =
        watt_rl_sdk::AutoRetrainConfig::default_for("test-vert", "https://github.com/a21ai/watt");
    cfg.min_new_steps = 5;
    cfg.min_interval_secs = 3600;
    assert!(!cfg.schedule_enabled(), "off by default (v0.10.0)");
    cfg.schedule_secs = Some(3600);
    let submitted = Arc::new(AtomicU64::new(0));
    let sub_bg = Arc::clone(&submitted);
    let mut sched = watt_rl_sdk::AutoLoopScheduler::spawn(
        cfg,
        &tmp,
        Duration::from_millis(20),
        300,
        || watt_rl_sdk::RetrainCounts {
            total_steps: 10,
            total_decisions: 10,
            total_events: 0,
            total_episodes: 1,
            total_delayed_rewards: 0,
        },
        move |_spec| {
            sub_bg.fetch_add(1, Ordering::Relaxed);
            Ok("job-123".into())
        },
    )
    .unwrap();

    for _ in 0..50 {
        if submitted.load(Ordering::Relaxed) >= 1 {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    sched.stop();
    let stats = sched.stats();
    assert_eq!(submitted.load(Ordering::Relaxed), 1);
    assert_eq!(stats.runs_submitted, 1);
    assert_eq!(stats.last_job_id.as_deref(), Some("job-123"));
    assert!(tmp.join("test-vert_trigger.bin").exists());
    let _ = std::fs::remove_dir_all(&tmp);

    // 2. Release SIMD benchmark: 256 x 64-dim int8 Matryoshka bank scan (0 allocs)
    let mut rng = Rng::from_seed(0xA21_0600);
    let blobs: Vec<Vec<u8>> = (0..256)
        .map(|_| {
            let raw: Vec<f32> = (0..64).map(|_| rng.next_f32() - 0.5).collect();
            watt_rl_sdk::QuantizedVec::quantize_matryoshka(&raw, 64).to_bytes()
        })
        .collect();
    let bank: Vec<watt_rl_sdk::QuantizedVecRef<'_>> = blobs
        .iter()
        .map(|b| watt_rl_sdk::QuantizedVecRef::from_bytes(b).unwrap())
        .collect();
    let q = bank[0];
    let t0 = Instant::now();
    let ((mx, _mn), allocs) = count_allocs(|| {
        let mut out = (0.0f32, 0.0f32);
        for _ in 0..1000 {
            out = watt_rl_sdk::max_and_mean_cosine_i8(q, &bank);
        }
        out
    });
    let us_per_scan = t0.elapsed().as_secs_f64() * 1e6 / 1000.0;
    assert_eq!(allocs, 0);
    assert!(mx > 0.98);
    eprintln!("[perf] max_and_mean_cosine_i8 (256 x 64-dim): {us_per_scan:.2} us/scan (0 allocs)");
}

#[test]
fn v07_guard_primitives_and_int8_index_zero_alloc_perf() {
    use watt_rl_sdk::guard::{OutputBound, STREAM_DECISION};
    use watt_rl_sdk::index::Int8Index;
    use watt_rl_sdk::meta::PolicyMetadata;
    use watt_rl_sdk::schema_hash_fields;

    // 1. MultiHeadPolicy::from_bytes_verified + WMD1 schema_hash + warmup_from_tape + head_continuous_guarded (0 allocs)
    let schema = schema_hash_fields(1, 4, &["net_sales", "dow_sin", "dow_cos", "temp"]);
    let head = DecisionHead::with_kind(
        "forecast",
        watt_rl_sdk::HeadKind::Continuous,
        2,
        8,
        vec![0.1; 16],
        vec![545.0, f32::NAN],
    )
    .unwrap();
    let policy = MultiHeadPolicy {
        obs_dim: 4,
        hidden: 8,
        num_layers: 1,
        enc_w: vec![0.05; 32],
        enc_b: vec![0.0; 8],
        layers_interleaved: vec![0.01; 24 * 8],
        layers_bias: vec![0.0; 24],
        heads: vec![head],
        value_w: vec![],
        value_b: 0.0,
        event: None,
        loops: 1,
    };
    let mut raw = policy.to_bytes();
    let meta = PolicyMetadata {
        obs_dim: 4,
        hidden_size: 8,
        num_layers: 1,
        num_actions: 2,
        sdk_major: 0,
        sdk_minor: 7,
        sdk_patch: 0,
        flags: 0,
        val_score: 0.91,
        git_sha_prefix: 0x200e_4436,
        dataset_hash_prefix: 0xcafe_babe,
        schema_hash: schema,
        trained_at_ms: 1_796_136_000,
    };
    meta.append_to(&mut raw);
    assert!(MultiHeadPolicy::from_bytes_verified(&raw, schema ^ 1).is_err());
    let (loaded, parsed_meta) = MultiHeadPolicy::from_bytes_verified(&raw, schema).unwrap();
    assert_eq!(parsed_meta.unwrap().schema_hash, schema);

    let mut state = loaded.new_state();
    let decision_obs = [1.0f32, 0.5, -0.5, 0.2];
    let ssl_obs = [0.0f32, 0.0, 0.0, 9.9];
    let steps = [
        (0u8, decision_obs.as_slice()),
        (1u8, ssl_obs.as_slice()),
        (0u8, decision_obs.as_slice()),
        (1u8, ssl_obs.as_slice()),
    ];
    let bounds = [
        OutputBound::new(800.0, 5000.0, 1800.0),
        OutputBound::new(0.0, 0.45, 0.18),
    ];
    let mut out = [0.0f32; 2];
    let ((warm, guard), allocs) = count_allocs(|| {
        let w = loaded.warmup_from_tape(&mut state, steps, STREAM_DECISION, 2);
        let g = loaded
            .head_continuous_guarded(0, &state, &bounds, &mut out)
            .unwrap();
        (w, g)
    });
    assert_eq!(allocs, 0);
    assert!(warm.is_warm);
    assert_eq!(warm.steps_replayed, 2);
    assert_eq!(warm.steps_skipped, 2);
    assert!(guard.any_clamped && guard.any_nan);
    assert_eq!(out[0], 800.0);
    assert_eq!(out[1], 0.18);

    // 2. Release SIMD benchmark: Int8Index::top_k_into on 50,000 x 128-dim catalog (0 allocs!)
    let mut rng = Rng::from_seed(0xA21_0700);
    let mut idx = Int8Index::new(128);
    let mut raw_vec = [0.0f32; 128];
    for id in 0..50_000u64 {
        for x in &mut raw_vec {
            *x = rng.next_f32() - 0.5;
        }
        let qv = watt_rl_sdk::QuantizedVec::quantize(&raw_vec);
        idx.upsert(id, &qv);
    }
    let query = watt_rl_sdk::QuantizedVec::quantize(&raw_vec);
    let mut top = [(0u64, 0.0f32); 16];
    let t0 = Instant::now();
    let (n_found, scan_allocs) = count_allocs(|| idx.top_k_into(&query.q, &mut top));
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(scan_allocs, 0);
    assert_eq!(n_found, 16);
    assert_eq!(top[0].0, 49_999);
    assert!(top[0].1 > 0.99);
    eprintln!(
        "[perf] Int8Index::top_k_into (50,000 x 128-dim, k=16): {ms:.2} ms (0 allocs, top1={:.4})",
        top[0].1
    );

    // 3. MinGruPolicy::forward_batch_4 bit-exact parity + 0 allocs
    let n_bytes = watt_rl_sdk::expected_bin_bytes(8, 16, 2, 4);
    let mut raw_bin = vec![0u8; n_bytes];
    for c in raw_bin.as_chunks_mut::<4>().0 {
        c.copy_from_slice(&((rng.next_f32() - 0.5) * 0.2).to_le_bytes());
    }
    let mg = watt_rl_sdk::MinGruPolicy::from_bin_bytes(&raw_bin, 8, 16, 2, 4).unwrap();
    let o0 = [0.1f32; 8];
    let o1 = [-0.2f32; 8];
    let o2 = [0.3f32; 8];
    let o3 = [-0.4f32; 8];
    let mut s_ref = [
        mg.new_state(),
        mg.new_state(),
        mg.new_state(),
        mg.new_state(),
    ];
    let mut s_bat = [
        mg.new_state(),
        mg.new_state(),
        mg.new_state(),
        mg.new_state(),
    ];
    let mut ref_a = [0usize; 4];
    for (i, o) in [o0, o1, o2, o3].iter().enumerate() {
        let logits = mg.forward_step(o, &mut s_ref[i]);
        ref_a[i] = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
    }
    let [b0, b1, b2, b3] = &mut s_bat;
    let (bat_a, bat_allocs) =
        count_allocs(|| mg.forward_batch_4([&o0, &o1, &o2, &o3], [b0, b1, b2, b3]));
    assert_eq!(bat_allocs, 0);
    assert_eq!(bat_a, ref_a);
    for i in 0..4 {
        for (a, b) in s_ref[i].logits().iter().zip(s_bat[i].logits().iter()) {
            assert!((a - b).abs() < 1e-5, "batch4 mismatch: {a} vs {b}");
        }
    }
}
