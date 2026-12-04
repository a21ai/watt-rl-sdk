//! Shape 2: a number outcome with quantiles (Shreddy's-shaped: sales in the next 6 hours, as
//! a 10/50/90 band), plus a plain number outcome to the till close.

use watt::{hours, ms, value, Category, Event, Project};
use watt_rl_sdk::schema::score::neg_pinball;

use crate::common::{
    assert_labels_match, counts, outcome, project_loc, read_tape, reference, tape_labels, tmp, Rng,
    Table, H,
};

// ---- project code
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Till {
    Sale,
    Close,
}
#[derive(Event)]
struct Sale {
    #[watt(entity)]
    store: u32,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: Till,
    amount: f64,
}
fn sales_project(rows: &[Sale]) -> Project<&[Sale]> {
    Project::new("toy-tacos", "Salsa")
        .events(rows)
        .outcome(
            "sales_6h",
            value("amount")
                .sum()
                .over(hours(6))
                .quantiles(&[0.1, 0.5, 0.9]),
        )
        .outcome("sales_to_close", value("amount").sum().until(Till::Close))
        .latency(ms(2))
}
// ---- end project code

/// 8 stores × 8 days, a sale every hour and a till close every 12. Each store-day is busy or
/// quiet (a coin flip): busy sales are 8-10, quiet 1-3, so the current sale predicts the band
/// of the next 6 hours.
fn rows() -> Vec<Sale> {
    let mut rng = Rng::new(2);
    let mut rows = Vec::new();
    for store in 0..8u32 {
        let mut busy = false;
        for h in 0..(24 * 8) {
            if h % 24 == 0 {
                busy = rng.below(2) == 0;
            }
            let close = h % 12 == 11;
            rows.push(Sale {
                store,
                ts_ms: h * H,
                kind: if close { Till::Close } else { Till::Sale },
                amount: if close {
                    0.0
                } else {
                    (rng.below(3) + if busy { 8 } else { 1 }) as f64
                },
            });
        }
    }
    rows
}

#[test]
fn toy_quantile() {
    let loc = project_loc("toy_quantile", include_str!("quantile.rs"));
    let rows = rows();
    let dir = tmp("quantile");
    let (spec, tape) = sales_project(&rows).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.events.obs_dim, 1);
    assert_eq!(spec.head_names(), vec!["sales_6h", "sales_to_close"]);
    let levels = spec.outcomes[0].quantiles.clone();
    assert_eq!(levels, vec![0.1, 0.5, 0.9]);

    let recs = read_tape(&spec, &tape);
    assert_eq!(recs.len(), rows.len());
    let labels = tape_labels(&spec, &recs, tape.last_ts_ms);
    let mut n = Vec::new();
    for (k, o) in spec.outcomes.iter().enumerate() {
        let l = outcome(&labels[k]);
        assert_labels_match(l, &recs, &reference(&rows, &o.query, tape.last_ts_ms));
        // Every event is a decision point; only the tail (no full window / no close) is unlabelled.
        let (labelled, none) = counts(l);
        assert!(
            labelled > rows.len() * 9 / 10 && none >= 8,
            "{}: {labelled}",
            o.name
        );
        assert!(l.iter().flatten().all(|y| (0.0..=10.0 * 12.0).contains(y)));
        n.push(labelled);
    }

    // Fit: per-level pinball loss of the lookup table's quantiles vs the global quantile.
    let sales = outcome(&labels[0]);
    let mut table = Table::default();
    let mut lockbox = Vec::new();
    for (r, l) in recs.iter().zip(sales) {
        match (l, r.lockbox) {
            (Some(y), false) => table.add(&r.feats, *y),
            (Some(y), true) => lockbox.push((r, *y)),
            (None, _) => {}
        }
    }
    let ys: Vec<f32> = lockbox.iter().map(|(_, y)| *y).collect();
    let mut report = Vec::new();
    for &q in &levels {
        let fit: Vec<f32> = lockbox
            .iter()
            .map(|(r, _)| table.quantile(&r.feats, q))
            .collect();
        let fit = neg_pinball(&fit, &ys, q);
        let base = neg_pinball(&vec![table.global_quantile(q); ys.len()], &ys, q);
        report.push(format!("q{q} {fit:.2} vs {base:.2}"));
        assert!(fit > base * 0.7, "q{q}: pinball {fit} vs {base}");
    }
    println!(
        "toy_quantile: loc {loc}, labels sales_6h {} sales_to_close {}, lockbox {} rows, \
         -pinball fit vs baseline: {}",
        n[0],
        n[1],
        ys.len(),
        report.join(", ")
    );
    let _ = std::fs::remove_dir_all(&dir);
}
