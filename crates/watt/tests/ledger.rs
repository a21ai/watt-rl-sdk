//! The ledger as an event stream, end to end on the synthetic ledger: events, a project over
//! runs (spec, tape, labels), and the `--local` CLI helper.

use std::path::PathBuf;

use watt::ledger::{runs, synthetic, Arch, Hardware, Kind, NextConfig, Run};
use watt::{ms, occurs, value, HeadLabels, Project};
use watt_rl_sdk::wire::{parse_ledger_rows, LedgerRow};

/// A project over training runs: one window per run (until the model's next run).
fn per_run(runs: &[Run]) -> Project<&[Run]> {
    use NextConfig::{Bigger, MoeOn, SameMoreEpochs, Smaller, SwaOff};
    Project::new("runs-test", "Runs")
        .events(runs)
        .outcome(
            "promoted",
            occurs(Kind::Promoted)
                .until(Kind::RunStarted)
                .at(Kind::RunStarted),
        )
        .outcome(
            "elo_gain",
            value("elo_delta")
                .sum()
                .until(Kind::RunStarted)
                .at(Kind::RunStarted),
        )
        .act(
            "next_config",
            Kind::RunStarted,
            "next",
            &[Bigger, Smaller, SameMoreEpochs, MoeOn, SwaOff],
            value("elo_per_gpu_min").sum().until(Kind::RunStarted),
        )
        .latency(ms(50))
}

fn ledger_json(rows: &[LedgerRow]) -> String {
    let items: Vec<String> = rows.iter().map(LedgerRow::to_json).collect();
    format!("[{}]", items.join(","))
}

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("watt_ledger_{name}_{}", std::process::id()))
}

#[test]
fn ledger_to_events() {
    use NextConfig::{Bigger, SameMoreEpochs, Smaller};
    let rows = parse_ledger_rows(&ledger_json(&synthetic())).unwrap();
    let ev = runs(&rows);
    assert_eq!(ev.len(), 2 * 120);
    assert!(ev.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms));
    let started: Vec<&Run> = ev.iter().filter(|e| e.kind == Kind::RunStarted).collect();
    assert_eq!(started.len(), 120);
    assert!(started.iter().all(|e| e.hidden.is_some() && e.lr.is_some()));
    for next in [Bigger, Smaller, SameMoreEpochs] {
        assert!(started.iter().any(|e| e.next == Some(next)), "{next:?}");
    }
    let promoted: Vec<&Run> = ev.iter().filter(|e| e.kind == Kind::Promoted).collect();
    assert!(!promoted.is_empty());
    assert!(promoted
        .iter()
        .all(|e| e.elo_delta.is_some_and(|d| d > 0.0)));
    assert!(ev.iter().any(|e| e.kind == Kind::RunFailed));
    assert!(ev.iter().any(|e| e.hardware == Hardware::M3Max));
    assert!(ev.iter().any(|e| e.arch == Arch::DeltaNet));
}

#[test]
fn build_local_spec_and_labels() {
    let ev = runs(&synthetic());
    let dir = tmp("build");
    let (spec, tape) = per_run(&ev).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.latency_us, Some(50_000));
    assert_eq!(spec.head_names(), ["promoted", "elo_gain", "next_config"]);
    assert_eq!(tape.n_entities, 3);
    assert_eq!(tape.n_records(), 240);

    let labels = watt::labels(&spec, &ev, tape.last_ts_ms).unwrap();
    assert_eq!(labels.len(), 3);
    let (mut pos, mut neg, mut acts, mut elo) = (0, 0, 0, 0);
    for (entity, heads) in &labels {
        let kinds: Vec<&Kind> = ev
            .iter()
            .filter(|e| watt::Event::entity(*e) == *entity)
            .map(|e| &e.kind)
            .collect();
        let HeadLabels::Outcome(promoted) = &heads[0] else {
            panic!("outcome head")
        };
        assert_eq!(promoted.len(), kinds.len());
        for (k, l) in kinds.iter().zip(promoted) {
            if **k != Kind::RunStarted {
                assert_eq!(*l, None, "only RunStarted is a decision point");
            }
        }
        pos += promoted.iter().filter(|l| **l == Some(1.0)).count();
        neg += promoted.iter().filter(|l| **l == Some(0.0)).count();
        let HeadLabels::Outcome(gain) = &heads[1] else {
            panic!("outcome head")
        };
        elo += gain.iter().filter(|l| l.is_some_and(|g| g > 0.0)).count();
        let HeadLabels::Act(a) = &heads[2] else {
            panic!("act head")
        };
        acts += a.iter().flatten().count();
    }
    assert!(
        pos > 0 && neg > 0,
        "promoted positives {pos}, negatives {neg}"
    );
    let promotions = ev.iter().filter(|e| e.kind == Kind::Promoted).count();
    assert_eq!(
        pos, promotions,
        "each promotion is in exactly one run's window"
    );
    assert!(elo > 0, "Elo gained before the next run");
    assert!(
        acts > 0,
        "next_config labelled at runs with a config change"
    );
    let counts = watt::label_counts(&spec, &ev, tape.last_ts_ms).unwrap();
    assert_eq!(counts[0], pos + neg);
    assert_eq!(counts[2], acts);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_local_builds_from_a_ledger_file() {
    let dir = tmp("cli");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("ledger.json");
    std::fs::write(&file, ledger_json(&synthetic())).unwrap();
    let args = [
        "--local",
        file.to_str().unwrap(),
        dir.join("tape").to_str().unwrap(),
    ]
    .map(String::from);
    let no_fetch = || Err("offline".to_string());
    let out = watt::cli(&args, per_run, no_fetch, watt::ledger::from_file).unwrap();
    let (spec, _) = per_run(&runs(&synthetic()))
        .build_local(&dir.join("tape2"))
        .unwrap();
    assert_eq!(out, format!("240 records, spec {}", spec.version_id()));
    let written = std::fs::read_to_string(dir.join("tape").join("spec.json")).unwrap();
    assert_eq!(
        written,
        spec.to_json(),
        "--local writes the spec for watt-rl"
    );
    // Anything else syncs (here: the fetch fails offline).
    assert_eq!(
        watt::cli(&[], per_run, no_fetch, watt::ledger::from_file),
        Err("offline".into())
    );
    let _ = std::fs::remove_dir_all(&dir);
}
