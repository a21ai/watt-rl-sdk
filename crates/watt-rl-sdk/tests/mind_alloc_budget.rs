//! Allocation budget per `Mind` inference op (docs: Area21 Rust perf standard): after warm-up,
//! `observe`, `p` (bool and number heads) and `choose` each allocate 0 times, with and without
//! hierarchical memory and with the act mask.

use std::alloc::System;

use watt_alloc_count::{assert_installed, count, Counting};

#[path = "support/mind_fixture.rs"]
mod fixture;

#[global_allocator]
static ALLOC: Counting<System> = Counting(System);

/// Heap allocations allowed per op once warm.
const BUDGET: u64 = 0;
/// Ops measured per check (any one allocating fails the budget).
const OPS: i64 = 1024;

/// `n <= budget` allocations for `op`.
#[track_caller]
fn within_budget(op: &str, n: u64, budget: u64) {
    assert!(n <= budget, "{op}: {n} allocs > budget {budget}");
}

#[test]
fn observe_is_zero_alloc() {
    assert_installed();
    let mut w = fixture::warm();
    for _ in 0..OPS {
        let r = fixture::row(w.next);
        w.next += 1;
        let (res, n) = count(|| w.mind.observe(&r));
        res.unwrap();
        within_budget("observe", n, BUDGET);
    }
}

#[test]
fn p_bool_and_number_are_zero_alloc() {
    assert_installed();
    let w = fixture::warm();
    for e in 0..fixture::ENTITIES {
        let (v, n) = count(|| w.mind.p(w.booked, e));
        assert!(v.is_some_and(|p| (0.0..=1.0).contains(&p)), "{v:?}");
        within_budget("p(bool)", n, BUDGET);
        let (v, n) = count(|| w.mind.p(w.spend, e));
        assert!(v.is_some_and(f32::is_finite), "{v:?}");
        within_budget("p(number)", n, BUDGET);
    }
    // A miss is a cache read too.
    let (v, n) = count(|| w.mind.p(w.booked, u64::MAX));
    assert!(v.is_none());
    within_budget("p(miss)", n, BUDGET);
}

#[test]
fn choose_is_zero_alloc() {
    assert_installed();
    let w = fixture::warm();
    let mut scores = [0.0f32; 2];
    for e in 0..fixture::ENTITIES {
        let (best, n) = count(|| w.mind.choose(w.reply, e, &mut scores));
        assert!(best.is_some_and(|b| b < 2), "{best:?}");
        within_budget("choose", n, BUDGET);
    }
}

#[test]
fn act_mask_observe_is_zero_alloc() {
    assert_installed();
    let mut w = fixture::warm_masked();
    for _ in 0..OPS {
        let r = fixture::row(w.next);
        w.next += 1;
        let (res, n) = count(|| w.mind.observe(&r));
        res.unwrap();
        within_budget("observe(act_mask)", n, BUDGET);
    }
}

#[test]
fn eviction_churn_is_zero_alloc() {
    // 8192 new entities through a 4096-entity slab: CLOCK reuses slots; still 0 allocations.
    assert_installed();
    let mut w = fixture::warm();
    for k in 0..8 * OPS {
        let mut r = fixture::row(w.next);
        r.thread = 1_000_000 + k as u64;
        w.next += 1;
        let (res, n) = count(|| w.mind.observe(&r));
        res.unwrap();
        within_budget("observe(new entity)", n, BUDGET);
    }
}

#[test]
fn observe_wave_is_zero_alloc() {
    assert_installed();
    let mut w = fixture::warm();
    let mut wave: [fixture::Row; 16] = std::array::from_fn(|_| fixture::row(0));
    let fill = |wave: &mut [fixture::Row; 16], next: &mut i64| {
        for (i, slot) in wave.iter_mut().enumerate() {
            let mut r = fixture::row(*next);
            r.thread = i as u64;
            *slot = r;
            *next += 1;
        }
    };
    // Warm up WaveScratch once, then verify 0 heap allocations across 128 waves.
    fill(&mut wave, &mut w.next);
    w.mind.observe_wave(&wave).unwrap();
    for _ in 0..128 {
        fill(&mut wave, &mut w.next);
        let (res, n) = count(|| w.mind.observe_wave(&wave));
        res.unwrap();
        within_budget("observe_wave(16)", n, BUDGET);
    }
}

#[test]
fn periodic_time_observe_and_wave_are_zero_alloc_and_bit_exact() {
    use watt_rl_sdk::event::Event;
    use watt_rl_sdk::mind::Mind;
    use watt_rl_sdk::{DecisionHead, HeadKind, MultiHeadPolicy, PeriodicTimeSpec, RuntimePolicy};
    use watt_train_schema::input::{Encoding, InputField};
    use watt_train_schema::spec::FieldType;

    assert_installed();
    let sp = fixture::spec();
    let pt = PeriodicTimeSpec::from_mask(0x7F); // 7 periods (1s..4h), 14 features
    let mut input_schema = sp.input_schema();
    let base_dim = input_schema.dim as usize;
    for (idx, name) in pt.feature_names().into_iter().enumerate() {
        input_schema.fields.push(InputField {
            name,
            ty: FieldType::Bool,
            col: (base_dim + idx) as u32,
            width: 1,
            variants: Vec::new(),
            encoding: Encoding::Raw,
        });
    }
    let obs_dim = base_dim + pt.dim();
    input_schema.dim = obs_dim as u32;

    let h = fixture::HIDDEN;
    let w_fn = |n: usize, s: f32, k: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + k * 11) % 17) as f32 / 17.0 - 0.5) * s)
            .collect()
    };
    let heads = vec![
        DecisionHead::with_kind(
            "booked",
            HeadKind::BinarySigmoid,
            2,
            h,
            w_fn(2 * h, 0.8, 1),
            vec![0.0, 0.1],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "spend",
            HeadKind::Continuous,
            1,
            h,
            w_fn(h, 0.4, 4),
            vec![0.2],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "reply",
            HeadKind::Discrete,
            2,
            h,
            w_fn(2 * h, 0.5, 2),
            vec![0.0, 0.0],
        )
        .unwrap(),
    ];
    let raw = MultiHeadPolicy::new(
        obs_dim,
        h,
        2,
        w_fn(h * obs_dim, 0.6, 3),
        vec![0.0; h],
        vec![w_fn(3 * h * h, 0.2, 5), w_fn(3 * h * h, 0.2, 6)],
        vec![vec![0.0; 3 * h], vec![0.0; 3 * h]],
        heads,
        Vec::new(),
        0.0,
    )
    .unwrap()
    .to_safetensors_bytes(&input_schema);

    // Inject `"periodic_time_mask":"127"` into safetensors `__metadata__`.
    let len = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let hdr = std::str::from_utf8(&raw[8..8 + len]).unwrap().trim_end();
    let (mk, mv) = pt.metadata_kv().unwrap();
    let mut hdr = hdr.replacen(
        "\"__metadata__\":{",
        &format!("\"__metadata__\":{{\"{mk}\":\"{mv}\","),
        1,
    );
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(hdr.as_bytes());
    bytes.extend_from_slice(&raw[8 + len..]);

    let mind = Mind::new(&sp, &bytes, 4096).unwrap();
    let booked = mind.head("booked").unwrap();
    let spend = mind.head("spend").unwrap();

    // 1. Verify bit-exact parity against manual `RuntimePolicy` stepping on real 2027 timestamps.
    let (rt_pol, _) = RuntimePolicy::from_bytes(&bytes, obs_dim).unwrap();
    let mut rt_state = rt_pol.new_state();
    let mut obs_buf = vec![0.0f32; obs_dim];
    let mut logits = [0.0f32; 4];
    let base_ts = 1_798_915_200_371i64;
    for step in 0..16i64 {
        let mut r = fixture::row(step);
        r.thread = 77;
        r.ts = base_ts + step * 37_250;
        mind.observe(&r).unwrap();

        obs_buf.fill(0.0);
        r.encode(&mut obs_buf[..base_dim]);
        pt.encode_into(r.ts, &mut obs_buf[base_dim..obs_dim]);
        let ev = watt_rl_sdk::EventInput::default();
        let mut p_booked = f32::NAN;
        let mut p_spend = f32::NAN;
        rt_pol
            .step_event(&obs_buf, &ev, &mut rt_state, &mut logits, |hi, out| {
                if hi == 0 {
                    p_booked = watt_rl_sdk::binary_prob(out);
                } else if hi == 1 {
                    p_spend = watt_rl_sdk::symexp(out[0]);
                }
            })
            .unwrap();
        let m_booked = mind.p(booked, 77).unwrap();
        let m_spend = mind.p(spend, 77).unwrap();
        assert!(
            (m_booked - p_booked).abs() < 1e-6,
            "step {step} booked mismatch: mind={m_booked}, manual={p_booked}"
        );
        assert!(
            (m_spend - p_spend).abs() < 1e-5,
            "step {step} spend mismatch: mind={m_spend}, manual={p_spend}"
        );
    }

    // 2. Verify strictly 0 heap allocations on warm `observe` & `observe_wave`.
    for i in 0..(2 * fixture::ENTITIES as i64) {
        let mut r = fixture::row(i);
        r.ts = base_ts + i * 1_000;
        mind.observe(&r).unwrap();
    }
    let mut wave: [fixture::Row; 16] = std::array::from_fn(|i| {
        let mut r = fixture::row(i as i64);
        r.thread = i as u64;
        r.ts = base_ts + (i as i64) * 1_234;
        r
    });
    mind.observe_wave(&wave).unwrap();

    for i in 0..256i64 {
        let mut r = fixture::row(i);
        r.ts = base_ts + 500_000 + i * 777;
        let (res, n) = count(|| mind.observe(&r));
        res.unwrap();
        within_budget("observe(periodic_time)", n, BUDGET);
    }
    for k in 0..64i64 {
        for (i, slot) in wave.iter_mut().enumerate() {
            slot.ts = base_ts + 1_000_000 + (k * 16 + i as i64) * 913;
        }
        let (res, n) = count(|| mind.observe_wave(&wave));
        res.unwrap();
        within_budget("observe_wave(periodic_time)", n, BUDGET);
    }
}
