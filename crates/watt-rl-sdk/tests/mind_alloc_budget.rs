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
