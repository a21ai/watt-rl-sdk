//! Calibration of watt-meta's heuristic live baselines on a real ledger snapshot.
//!
//! `WATT_META_LEDGER=<rows.json> cargo test -p watt-rl-sdk --test meta_calibration -- \
//! --ignored --nocapture` prints, per head, the mean live prediction against the mean label
//! (and AUC for `beats_incumbent`) over every run and over the lockbox (the newest 15% of
//! runs by `RunStarted` time). Labels follow watt-meta's heads: `beats_incumbent` = a `Beat`
//! record before the model's next `RunStarted`, `elo_gain` = the sum of `elo_delta` there.

use watt_rl_sdk::meta_rank::{records, RunRecord, RUN_STARTED};
use watt_rl_sdk::wire::parse_ledger_rows;

/// One run: its `RunStarted` record and its two labels.
struct Labelled<'a> {
    started: &'a RunRecord,
    beat: bool,
    promoted: bool,
    elo: f64,
}

fn labelled(recs: &[RunRecord]) -> Vec<Labelled<'_>> {
    let mut out: Vec<Labelled<'_>> = Vec::new();
    // Each model's open run (index into `out`).
    let mut open: Vec<(&str, usize)> = Vec::new();
    for r in recs {
        let slot = open.iter().position(|(m, _)| *m == r.model);
        if r.kind == RUN_STARTED {
            let i = out.len();
            out.push(Labelled {
                started: r,
                beat: false,
                promoted: false,
                elo: 0.0,
            });
            match slot {
                Some(s) => open[s].1 = i,
                None => open.push((r.model.as_str(), i)),
            }
        } else if let Some(s) = slot {
            let run = &mut out[open[s].1];
            run.beat |= r.kind == "Beat";
            run.promoted |= r.kind == "Promoted";
            run.elo += r.elo_delta.unwrap_or(0.0);
        }
    }
    out
}

fn mean(xs: impl Iterator<Item = f64>) -> (f64, usize) {
    let (s, n) = xs.fold((0.0, 0), |(s, n), x| (s + x, n + 1));
    (if n == 0 { f64::NAN } else { s / n as f64 }, n)
}

/// Mann-Whitney AUC of `p` against `y` (ties count half).
fn auc(pairs: &[(f64, bool)]) -> f64 {
    let pos: Vec<f64> = pairs.iter().filter(|p| p.1).map(|p| p.0).collect();
    let neg: Vec<f64> = pairs.iter().filter(|p| !p.1).map(|p| p.0).collect();
    if pos.is_empty() || neg.is_empty() {
        return f64::NAN;
    }
    let mut s = 0.0;
    for a in &pos {
        for b in &neg {
            s += if a > b {
                1.0
            } else if a == b {
                0.5
            } else {
                0.0
            };
        }
    }
    s / (pos.len() * neg.len()) as f64
}

fn report(name: &str, runs: &[Labelled<'_>]) {
    let beats = |r: &Labelled<'_>| r.started.heuristic_p_beats;
    let promo = |r: &Labelled<'_>| r.started.heuristic_p_beat;
    let (rate, n) = mean(runs.iter().map(|r| f64::from(u8::from(r.beat))));
    let pos = runs.iter().filter(|r| r.beat).count();
    println!("[{name}] runs {n}: beats_incumbent label rate {rate:.4} ({pos}/{n})");
    let promoted = runs.iter().filter(|r| r.promoted).count();
    println!("  promoted (job-level) {promoted}/{n}");
    for (field, live) in [
        (
            "heuristic_p_beats",
            &beats as &dyn Fn(&Labelled<'_>) -> Option<f64>,
        ),
        ("heuristic_p_beat", &promo),
    ] {
        let pairs: Vec<(f64, bool)> = runs
            .iter()
            .filter_map(|r| Some((live(r)?, r.beat)))
            .collect();
        let (p, m) = mean(pairs.iter().map(|p| p.0));
        let (y, _) = mean(pairs.iter().map(|p| f64::from(u8::from(p.1))));
        let brier = mean(
            pairs
                .iter()
                .map(|(p, b)| (p - f64::from(u8::from(*b))).powi(2)),
        )
        .0;
        println!(
            "  {field}: mean predicted {p:.4} vs observed {y:.4} over {m}; brier {brier:.4}, auc {:.3}",
            auc(&pairs)
        );
    }
    let pairs: Vec<(f64, f64)> = runs
        .iter()
        .filter_map(|r| Some((r.started.heuristic_elo_gain?, r.elo)))
        .collect();
    let (p, m) = mean(pairs.iter().map(|p| p.0));
    let (y, _) = mean(pairs.iter().map(|p| p.1));
    let nz = pairs.iter().filter(|p| p.1 != 0.0).count();
    let mae = mean(pairs.iter().map(|(p, y)| (p - y).abs())).0;
    println!(
        "  heuristic_elo_gain: mean predicted {p:.3} vs realized elo_gain {y:.3} over {m}; nonzero labels {nz}/{m}; mae {mae:.3}"
    );
}

#[test]
#[ignore = "needs WATT_META_LEDGER=<ledger rows json>"]
fn heuristic_calibration_on_snapshot() {
    let path = std::env::var("WATT_META_LEDGER").expect("WATT_META_LEDGER");
    let text = std::fs::read_to_string(&path).expect("read ledger");
    let rows = parse_ledger_rows(&text).expect("ledger rows");
    let recs = records(&rows);
    let mut runs = labelled(&recs);
    runs.sort_by_key(|r| r.started.ts_ms);
    let cut = runs.len() - runs.len() * 15 / 100;
    println!("rows {}, records {}", rows.len(), recs.len());
    report("all", &runs);
    report("lockbox (newest 15%)", &runs[cut..]);
}
