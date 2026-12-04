//! watt-meta on a small synthetic ledger: events, spec, tape, labels, and the `--local` CLI.

use std::collections::BTreeMap;
use std::path::PathBuf;

use watt::ledger::{runs, Kind, NextConfig, Run};
use watt::Event;
use watt_meta::project;
use watt_rl_sdk::schema::score::{HeadLabels, SlotEvent};
use watt_rl_sdk::schema::TrainJobSpec;
use watt_rl_sdk::wire::{parse_ledger_rows, Direction, LedgerKind, LedgerRow, Verdict};

const DAY: i64 = 86_400_000;

/// Three models, one run a day for 40 days. A run that grows the model is promoted; a run
/// that shrinks it is rejected; every 9th run fails; the rest are held.
fn ledger() -> Vec<LedgerRow> {
    let mut rows = Vec::new();
    for (m, (project, model)) in [("p-a", "Alpha"), ("p-b", "Beta"), ("p-c", "Gamma")]
        .into_iter()
        .enumerate()
    {
        let mut hidden = 64u32;
        for d in 0..40i64 {
            let step = (d + m as i64) % 4;
            let (next_hidden, verdict) = match step {
                0 => (hidden * 2, Verdict::Promoted),
                1 => (hidden / 2, Verdict::Rejected),
                _ => (hidden, Verdict::Held),
            };
            let verdict = if d % 9 == 8 { Verdict::Failed } else { verdict };
            hidden = next_hidden.clamp(32, 512);
            let mut job = TrainJobSpec::wt02_default(project, 0);
            let w = job.wt02.as_mut().unwrap();
            w.hidden = Some(hidden);
            w.layers = Some(4);
            w.epochs = Some(8 + u32::try_from(step).unwrap());
            w.lr = Some(1.8e-3);
            w.arch = Some(if m == 1 { "deltanet" } else { "mingru" }.to_string());
            let mut r = LedgerRow::new(LedgerKind::Experiment, project, model, "main");
            r.ts_ms = 1_780_000_000_000 + d * DAY + m as i64 * 3_600_000;
            r.generation = Some(u64::try_from(d).unwrap());
            r.experiment_seq = Some(u64::try_from(d).unwrap());
            r.verdict = Some(verdict);
            r.baseline = Some(0.70);
            r.direction = Some(Direction::HigherIsBetter);
            if verdict == Verdict::Failed {
                r.reason = Some("oom".into());
            } else {
                r.score = Some(
                    0.70 + if verdict == Verdict::Promoted {
                        0.02
                    } else {
                        -0.01
                    },
                );
                r.incumbent_score = Some(0.70);
            }
            r.job_spec = Some(job.to_json());
            r.hardware = Some(if m == 2 { "m3-max" } else { "rtx4090" }.into());
            r.gpu_minutes = Some(f64::from(hidden) / 16.0);
            r.rows = Some(90_000);
            rows.push(r);
        }
    }
    rows.reverse(); // any order in, stream order out
    rows
}

fn ledger_json(rows: &[LedgerRow]) -> String {
    let items: Vec<String> = rows.iter().map(LedgerRow::to_json).collect();
    format!("[{}]", items.join(","))
}

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("watt_meta_{name}_{}", std::process::id()))
}

#[test]
fn ledger_to_events() {
    let rows = parse_ledger_rows(&ledger_json(&ledger())).unwrap();
    let ev = runs(&rows);
    assert_eq!(ev.len(), 2 * 120);
    assert!(ev.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms));
    let started: Vec<&Run> = ev.iter().filter(|e| e.kind == Kind::RunStarted).collect();
    assert_eq!(started.len(), 120);
    assert!(started.iter().all(|e| e.hidden.is_some() && e.lr.is_some()));
    assert!(started.iter().any(|e| e.next == Some(NextConfig::Bigger)));
    assert!(started.iter().any(|e| e.next == Some(NextConfig::Smaller)));
    assert!(started
        .iter()
        .any(|e| e.next == Some(NextConfig::SameMoreEpochs)));
    let promoted: Vec<&Run> = ev.iter().filter(|e| e.kind == Kind::Promoted).collect();
    assert!(!promoted.is_empty());
    assert!(promoted
        .iter()
        .all(|e| e.elo_delta.is_some_and(|d| d > 0.0)));
    assert!(ev.iter().any(|e| e.kind == Kind::RunFailed));
    assert!(ev
        .iter()
        .any(|e| e.hardware == watt::ledger::Hardware::M3Max));
    assert!(ev.iter().any(|e| e.arch == watt::ledger::Arch::DeltaNet));
}

#[test]
fn build_local_spec_and_labels() {
    let ev = runs(&ledger());
    let dir = tmp("build");
    let (spec, tape) = project(&ev).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.latency_us, Some(50_000));
    assert_eq!(
        spec.head_names(),
        vec!["promoted_7d", "elo_7d", "next_config"]
    );
    assert_eq!(tape.n_entities, 3);
    assert_eq!(tape.n_records(), 240);

    // Labels exactly as watt-train computes them: per model, in stream order.
    let compiled = spec.compile().unwrap();
    let mut by: BTreeMap<u64, Vec<(u16, i64, Vec<f32>)>> = BTreeMap::new();
    for e in &ev {
        let mut slot = vec![0.0f32; Run::OBS_DIM];
        e.encode(&mut slot);
        by.entry(e.entity())
            .or_default()
            .push((e.kind(), e.ts_ms(), slot));
    }
    let (mut pos, mut neg, mut acts, mut elo) = (0, 0, 0, 0);
    for evs in by.values() {
        let slots: Vec<SlotEvent<'_>> = evs
            .iter()
            .map(|(k, ts, f)| SlotEvent {
                schema: &spec.events,
                kind: *k,
                ts_ms: *ts,
                features: f,
            })
            .collect();
        let heads = compiled.labels(&slots, tape.last_ts_ms);
        let HeadLabels::Outcome(promoted) = &heads[0] else {
            panic!("outcome head")
        };
        for ((k, _, _), l) in evs.iter().zip(promoted) {
            if *k != 0 {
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
    assert!(
        pos > neg,
        "a promotion every 4 days: most runs see one within 7 days"
    );
    assert!(elo > 0, "Elo gained within 7 days");
    assert!(
        acts > 0,
        "next_config labelled at runs with a config change"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn local_cli_builds_from_a_ledger_file() {
    let dir = tmp("cli");
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("ledger.json");
    std::fs::write(&file, ledger_json(&ledger())).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_watt-meta"))
        .arg("--local")
        .arg(&file)
        .arg(dir.join("tape"))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(stdout.contains("records, spec "), "{stdout}");
    let _ = std::fs::remove_dir_all(&dir);
}
