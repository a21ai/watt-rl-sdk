//! `Mind` inference benches: criterion for `observe`, `p` (bool + number heads) and `choose`
//! on the shared synthetic champion, then a p50/p99 pass against the latency budgets.
//!
//! ```text
//! cargo bench -p watt-rl-sdk --bench mind                  # full criterion run + percentiles
//! cargo bench -p watt-rl-sdk --bench mind -- --quick       # CI smoke
//! WATT_BENCH_P99_US=50 cargo bench ... -- --quick          # fail when any op's p99 > 50µs
//! ```
//!
//! Percentiles: `observe` is timed per op; `p` / `choose` take tens of nanoseconds, below the
//! clock's resolution, so they are timed in batches of [`BATCH`] and reported per op.

use std::hint::black_box;
use std::time::{Duration, Instant};

use criterion::{criterion_group, Criterion};

#[path = "../tests/support/mind_fixture.rs"]
mod fixture;

/// Ops per timed sample for the sub-microsecond reads.
const BATCH: u32 = 64;
/// Timed samples per op in the percentile pass.
const SAMPLES: usize = 20_000;
/// watt-meta's declared project budget (`latency(ms(50))`).
const PROJECT_BUDGET: Duration = Duration::from_millis(50);
/// The tight per-op budget.
const TIGHT_BUDGET: Duration = Duration::from_micros(50);

fn benches(c: &mut Criterion) {
    let mut w = fixture::warm();
    let mut g = c.benchmark_group("mind");
    g.bench_function("observe", |b| {
        b.iter(|| {
            let r = fixture::row(w.next);
            w.next += 1;
            w.mind.observe(black_box(&r)).unwrap();
        });
    });
    let (booked, spend, reply) = (w.booked, w.spend, w.reply);
    let mut e = 0u64;
    g.bench_function("p_bool", |b| {
        b.iter(|| {
            e = (e + 1) % fixture::ENTITIES;
            black_box(w.mind.p(booked, black_box(e)))
        });
    });
    g.bench_function("p_number", |b| {
        b.iter(|| {
            e = (e + 1) % fixture::ENTITIES;
            black_box(w.mind.p(spend, black_box(e)))
        });
    });
    let mut scores = [0.0f32; 2];
    g.bench_function("choose", |b| {
        b.iter(|| {
            e = (e + 1) % fixture::ENTITIES;
            black_box(w.mind.choose(reply, black_box(e), &mut scores))
        });
    });
    let mut probs = [0.0f32; 2];
    let mut rng = watt_rl_sdk::Rng::from_seed(42);
    g.bench_function("decide", |b| {
        b.iter(|| {
            e = (e + 1) % fixture::ENTITIES;
            black_box(
                w.mind
                    .decide(reply, black_box(e), 0.1, &mut rng, &mut probs),
            )
        });
    });
    let offers: Vec<_> = (0..8i64).map(fixture::row).collect();
    g.bench_function("rank_8", |b| {
        b.iter(|| {
            black_box(
                w.mind
                    .rank(booked, None, black_box(&offers), 0.1, &mut rng)
                    .unwrap(),
            )
        });
    });
    let mut mw = fixture::warm_masked();
    g.bench_function("observe_act_mask", |b| {
        b.iter(|| {
            let r = fixture::row(mw.next);
            mw.next += 1;
            mw.mind.observe(black_box(&r)).unwrap();
        });
    });
    g.finish();
}

criterion_group!(mind, benches);

/// p50 and p99 of `samples` (sorted in place).
fn pct(samples: &mut [Duration]) -> (Duration, Duration) {
    samples.sort_unstable();
    let at = |q: usize| samples[(samples.len() * q / 100).min(samples.len() - 1)];
    (at(50), at(99))
}

/// Per-op p50/p99 of `op`, timed in batches of `batch`.
fn measure(batch: u32, mut op: impl FnMut()) -> (Duration, Duration) {
    let mut s = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let t = Instant::now();
        for _ in 0..batch {
            op();
        }
        s.push(t.elapsed() / batch);
    }
    pct(&mut s)
}

fn percentiles() -> bool {
    let mut w = fixture::warm();
    let (booked, spend, reply) = (w.booked, w.spend, w.reply);
    let mut e = 0u64;
    let mut scores = [0.0f32; 2];
    let mut probs = [0.0f32; 2];
    let mut rng = watt_rl_sdk::Rng::from_seed(42);
    let offers: Vec<_> = (0..8i64).map(fixture::row).collect();
    let mut next = w.next;
    let rows = [
        (
            "observe",
            measure(1, || {
                w.mind.observe(black_box(&fixture::row(next))).unwrap();
                next += 1;
            }),
        ),
        (
            "p_bool",
            measure(BATCH, || {
                e = (e + 1) % fixture::ENTITIES;
                black_box(w.mind.p(booked, black_box(e)));
            }),
        ),
        (
            "p_number",
            measure(BATCH, || {
                e = (e + 1) % fixture::ENTITIES;
                black_box(w.mind.p(spend, black_box(e)));
            }),
        ),
        (
            "choose",
            measure(BATCH, || {
                e = (e + 1) % fixture::ENTITIES;
                black_box(w.mind.choose(reply, black_box(e), &mut scores));
            }),
        ),
        (
            "decide",
            measure(BATCH, || {
                e = (e + 1) % fixture::ENTITIES;
                black_box(
                    w.mind
                        .decide(reply, black_box(e), 0.1, &mut rng, &mut probs),
                );
            }),
        ),
        (
            "rank_8",
            measure(1, || {
                black_box(
                    w.mind
                        .rank(booked, None, black_box(&offers), 0.1, &mut rng)
                        .unwrap(),
                );
            }),
        ),
    ];
    w.next = next;
    let gate = std::env::var("WATT_BENCH_P99_US")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .map(Duration::from_micros);
    println!(
        "\nmind H{} percentiles (per op)\n{:<20} {:>10} {:>10} {:>12} {:>12}",
        fixture::HIDDEN,
        "op",
        "p50",
        "p99",
        "p99<50ms",
        "p99<50µs"
    );
    let mut ok = true;
    for (name, (p50, p99)) in rows {
        let mark = |b: Duration| if p99 < b { "ok" } else { "OVER" };
        println!(
            "{name:<20} {:>10} {:>10} {:>12} {:>12}",
            format!("{p50:.2?}"),
            format!("{p99:.2?}"),
            mark(PROJECT_BUDGET),
            mark(TIGHT_BUDGET)
        );
        if let Some(g) = gate.filter(|g| p99 >= *g) {
            eprintln!("REGRESSION: {name} p99 {p99:.2?} >= {g:?}");
            ok = false;
        }
    }
    ok
}

fn main() {
    mind();
    Criterion::default().configure_from_args().final_summary();
    // `cargo test --benches` runs this binary without `--bench`: skip the timing pass.
    if std::env::args().any(|a| a == "--bench") && !percentiles() {
        std::process::exit(1);
    }
}
