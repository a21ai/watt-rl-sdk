//! Strict 0-allocation, round-trip, and performance verification for `watt-rl-sdk` v0.2:
//! - Universal Event Tape (`TapeKey`, `TapeRecord`, zero-copy `TapeRecordRef`)
//! - Unified Multi-Head `PolicyV6` (`MultiHeadPolicy`, single shared MinGRU trunk + K heads)

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::Instant;

use watt_rl_sdk::{
    yyyymmdd_from_ts_ms, DecisionHead, MultiHeadPolicy, RecordKind, Rng, TapeKey, TapeRecord,
    TapeRecordRef,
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
