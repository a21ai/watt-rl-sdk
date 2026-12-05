//! Replays real ledgers (Watt: Volta and Ampere, with the Gen 8 -> 9 head-set migration;
//! watt-meta: every promotion, rebaseline and rollback plus every 12th other run) through the
//! one Elo fold. `elo_replay.golden` is what the pre-`view` timeline and `elo_history` (each
//! with its own replay, the timeline re-deriving the gate) wrote for these rows: the view, the
//! chain and the timeline must reproduce it to the last digit.

use std::collections::HashMap;

use watt_train_schema::control::{elo_history, elo_timeline, parse_ledger_rows, LedgerRow};
use watt_train_schema::view::{project_view, ProjectView};

fn rows() -> Vec<LedgerRow> {
    parse_ledger_rows(include_str!("fixtures/elo_replay.json")).unwrap()
}

fn models(rows: &[LedgerRow]) -> Vec<(String, String)> {
    let mut pm: Vec<(String, String)> = rows
        .iter()
        .map(|r| (r.project.clone(), r.model.clone()))
        .collect();
    pm.sort();
    pm.dedup();
    pm
}

#[test]
fn the_view_reproduces_the_old_timeline_and_chain_exactly() {
    let rows = rows();
    let golden: Vec<&str> = include_str!("fixtures/elo_replay.golden").lines().collect();
    let pm = models(&rows);
    assert_eq!(golden.len(), 2 * pm.len());
    for (i, (p, m)) in pm.iter().enumerate() {
        let t = elo_timeline(p, m, &rows, None, 9_999_999_999_999);
        assert_eq!(t.to_json(), golden[2 * i], "{p}/{m} timeline");
        let h = elo_history(p, m, &rows);
        assert_eq!(h.to_json(), golden[2 * i + 1], "{p}/{m} elo_history");

        let v = project_view(p, m, &rows, None);
        assert_eq!(v.history, h, "{p}/{m}: the view's chain is elo_history");
        assert_eq!(v.elo, h.latest().map(|x| x.elo));
        assert_eq!(ProjectView::from_json(&v.to_json()).unwrap(), v);
        // Every judged row's gate entry carries its timeline dot, bit for bit.
        let gate_elo: Vec<f64> = v
            .gates
            .iter()
            .flat_map(|g| &g.heads)
            .filter_map(|h| h.chained_elo)
            .collect();
        let dots: Vec<f64> = t.experiments.iter().map(|e| e.chained_elo).collect();
        assert_eq!(gate_elo, dots, "{p}/{m} gate Elo vs timeline dots");
        for head in &v.heads {
            assert_eq!(
                head.chained_elo,
                h.chain(&head.head).map(|c| c.chained_elo),
                "{p}/{m}/{}",
                head.head
            );
        }
    }
}

/// The values themselves (as the live CLI printed them on 2026-12-05): project Elo per
/// promoted generation.
#[test]
fn replayed_project_elo_per_generation_is_pinned() {
    let rows = rows();
    let by: HashMap<&str, Vec<(u64, f64)>> = [
        (
            "Ampere",
            vec![
                (5, 1000.0),
                (6, 1061.2676),
                (7, 1098.8042),
                (8, 1393.4296),
                (9, 1470.5405),
            ],
        ),
        (
            "Volta",
            vec![
                (1, 1000.0),
                (2, 1077.5085),
                (3, 1205.2715),
                (4, 1274.2116),
                (5, 1765.9833),
            ],
        ),
        (
            "Meta",
            vec![
                (1, 1067.1674),
                (2, 1145.6506),
                (3, 1292.5427),
                (4, 1292.5427),
                (5, 1427.524),
            ],
        ),
    ]
    .into_iter()
    .collect();
    for (p, m) in models(&rows) {
        let v = project_view(&p, &m, &rows, None);
        let got: Vec<(u64, f64)> = v
            .history
            .points
            .iter()
            .map(|x| (x.generation, (x.elo * 1e4).round() / 1e4))
            .collect();
        assert_eq!(got, by[m.as_str()], "{p}/{m}");
        assert_eq!(v.generation, got.last().unwrap().0);
    }
}
