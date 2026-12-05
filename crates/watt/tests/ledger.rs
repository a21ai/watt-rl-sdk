//! The ledger as an event stream, end to end on the synthetic ledger: events, a project over
//! runs (spec, tape, labels), and the `--local` CLI helper.

use std::path::PathBuf;

use watt::ledger::{runs, Arch, Hardware, Kind, PickArch, Run};
use watt::{ms, occurs, value, HeadLabels, Project};
use watt_rl_sdk::wire::{parse_ledger_rows, LedgerRow};

fn synthetic() -> Vec<LedgerRow> {
    use watt_rl_sdk::schema::TrainJobSpec;
    use watt_rl_sdk::wire::{intelligence_elo, Direction, LedgerKind, Verdict};
    let mut rows = Vec::new();
    for (m, (project, model)) in (0i64..).zip([("p-a", "Alpha"), ("p-b", "Beta"), ("p-c", "Gamma")])
    {
        let mut hidden = 64u32;
        let mut chain = 1000.0;
        for d in 0..40i64 {
            let step = (d + m) % 4;
            let (next_hidden, verdict) = match step {
                0 => (hidden * 2, Verdict::Promoted),
                1 => (hidden / 2, Verdict::Rejected),
                _ => (hidden, Verdict::Held),
            };
            let verdict = if d % 9 == 8 { Verdict::Failed } else { verdict };
            hidden = next_hidden.clamp(32, 512);
            let mut job = TrainJobSpec::wt02_default(project, 0);
            if let Some(w) = job.wt02.as_mut() {
                w.hidden = Some(hidden);
                w.layers = Some(4);
                w.epochs = u32::try_from(8 + step).ok();
                w.lr = Some(1.8e-3);
                w.arch = Some(if m == 1 { "deltanet" } else { "mingru" }.to_string());
            }
            let mut r = LedgerRow::new(LedgerKind::Experiment, project, model, "main");
            r.ts_ms = 1_780_000_000_000 + d * 86_400_000 + m * 3_600_000;
            r.generation = u64::try_from(d).ok();
            r.job_id = Some(format!("{project}-j{d}"));
            r.experiment_seq = r.generation;
            r.verdict = Some(verdict);
            r.baseline = Some(0.70);
            r.direction = Some(Direction::HigherIsBetter);
            if verdict == Verdict::Failed {
                r.reason = Some("oom".into());
            } else {
                let score = if verdict == Verdict::Promoted {
                    0.71 + 0.01 * f64::from(u8::try_from(d % 3).unwrap_or(0))
                } else {
                    0.69
                };
                let elo = |s| intelligence_elo(s, 0.70, None, Direction::HigherIsBetter);
                let candidate = chain + elo(score) - elo(0.70);
                if verdict == Verdict::Promoted {
                    chain = candidate;
                }
                r.score = Some(score);
                r.incumbent_score = Some(0.70);
                r.intelligence_elo = Some(candidate);
            }
            if let Some(score) = r.score {
                let epochs = 8 + u32::try_from(step).unwrap_or(0);
                r.curve = (1..=epochs)
                    .map(|e| {
                        let left = f64::from(epochs - e);
                        watt_rl_sdk::wire::CurvePoint {
                            epoch: e,
                            train_loss: 0.5 + 0.1 * left,
                            val_metric: Some(score - 0.01 * left),
                            wall_secs: (d % 2 == 0).then_some(60.0 * f64::from(e)),
                        }
                    })
                    .collect();
            }
            r.job_spec = Some(job.to_json());
            r.hardware = Some(if m == 2 { "m3-max" } else { "rtx4090" }.into());
            r.gpu_minutes = Some(f64::from(hidden) / 16.0);
            r.rows = Some(90_000);
            r.propensity = (d % 2 == 1).then_some(if step == 0 { 0.5 } else { 0.25 });
            rows.push(r);
        }
    }
    rows.reverse();
    rows
}

/// A project over training runs: one window per run (until its own `RunEnded`).
fn per_run(runs: &[Run]) -> Project<&[Run]> {
    use PickArch::{Auto, DeltaNet, MinGru};
    Project::new("runs-test", "Runs")
        .events(runs)
        .outcome(
            "beats_incumbent",
            occurs(Kind::Beat)
                .until(Kind::RunEnded)
                .at(Kind::RunStarted)
                .live("heuristic_p_beats"),
        )
        .outcome(
            "elo_gain",
            value("elo_delta")
                .sum()
                .until(Kind::RunEnded)
                .at(Kind::RunStarted)
                .live("heuristic_elo_gain"),
        )
        .act(
            "next_config",
            Kind::RunStarted,
            "pick_arch",
            &[MinGru, DeltaNet, Auto],
            value("elo_per_gpu_min").sum().until(Kind::RunEnded),
        )
        .propensity("propensity")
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
    let rows = parse_ledger_rows(&ledger_json(&synthetic())).unwrap();
    let ev = runs(&rows);
    // In the synthetic ledger exactly the promoted runs score above the incumbent.
    let beats = ev.iter().filter(|e| e.kind == Kind::Beat).count();
    assert_eq!(
        beats,
        ev.iter().filter(|e| e.kind == Kind::Promoted).count()
    );
    // One EpochEnd per curve point of each (non-failed) run.
    let epochs: usize = rows
        .iter()
        .filter(|r| r.capability == "main")
        .map(|r| r.curve.len())
        .sum();
    assert!(epochs > 0);
    // Per run: RunProposed, RunStarted, its curve, its verdict, its Beat (if any), its
    // RunEnded.
    assert_eq!(ev.len(), 4 * 120 + beats + epochs);
    assert!(ev.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms));
    // Each Beat right after its verdict, at the same timestamp, adding no Elo.
    for (i, e) in ev.iter().enumerate().filter(|(_, e)| e.kind == Kind::Beat) {
        assert_eq!((ev[i - 1].kind, ev[i - 1].ts_ms), (Kind::Promoted, e.ts_ms));
        assert_eq!((e.elo_delta, e.elo_per_gpu_min), (None, None));
    }
    // Each RunEnded right after its run's verdict (or that verdict's Beat), at the verdict's
    // timestamp, on the same entity, carrying no label value.
    let ended: Vec<usize> = (0..ev.len())
        .filter(|&i| ev[i].kind == Kind::RunEnded)
        .collect();
    assert_eq!(ended.len(), 120);
    for i in ended {
        let (e, p) = (&ev[i], &ev[i - 1]);
        assert!(!matches!(
            p.kind,
            Kind::RunProposed | Kind::RunStarted | Kind::EpochEnd | Kind::RunEnded
        ));
        assert_eq!((p.entity.as_str(), p.ts_ms), (e.entity.as_str(), e.ts_ms));
        assert_eq!(
            (e.elo_delta, e.elo_per_gpu_min, e.score, e.margin),
            (None, None, None, None)
        );
    }
    let started: Vec<&Run> = ev.iter().filter(|e| e.kind == Kind::RunStarted).collect();
    assert_eq!(started.len(), 120);
    assert!(started.iter().all(|e| e.hidden.is_some() && e.lr.is_some()));
    // Each run's act decision point right before its RunStarted (same entity and timestamp):
    // the chosen bins and the propensity, no raw knob, change, cost or heuristic field.
    let proposed: Vec<usize> = (0..ev.len())
        .filter(|&i| ev[i].kind == Kind::RunProposed)
        .collect();
    assert_eq!(proposed.len(), 120);
    for i in proposed {
        let (p, s) = (&ev[i], &ev[i + 1]);
        assert_eq!(s.kind, Kind::RunStarted);
        assert_eq!((p.entity.as_str(), p.ts_ms), (s.entity.as_str(), s.ts_ms));
        assert_eq!(
            (
                p.hidden,
                p.layers,
                p.lr,
                p.epochs,
                p.moe_experts,
                p.attn_every
            ),
            (None, None, None, None, None, None)
        );
        assert_eq!((p.arch, p.sim, p.gpu_minutes), (Arch::Other, false, None));
        assert_eq!((p.heuristic_p_beats, p.heuristic_margin), (None, None));
        assert_eq!((p.pick_hidden, p.pick_lr), (s.pick_hidden, s.pick_lr));
        assert!(p.pick_hidden.is_some());
        assert_eq!(p.propensity, s.propensity);
        assert_eq!(
            (&p.node, p.context.clone(), p.hardware),
            (&s.node, s.context.clone(), s.hardware)
        );
    }
    // The config reaches the model raw (its knobs and `pick_<knob>` bins), never as a derived
    // change from the previous run: `Run` has no such field.
    let mut hidden: Vec<_> = started.iter().filter_map(|e| e.pick_hidden).collect();
    hidden.dedup();
    assert!(hidden.len() > 1, "{hidden:?}");
    let promoted: Vec<&Run> = ev.iter().filter(|e| e.kind == Kind::Promoted).collect();
    assert!(!promoted.is_empty());
    // Chained Intelligence-Elo: each model's first promotion gains 0, every later one > 0.
    for model in ["p-a/Alpha", "p-b/Beta", "p-c/Gamma"] {
        let gains: Vec<f64> = promoted
            .iter()
            .filter(|e| e.model == model)
            .map(|e| e.elo_delta.unwrap())
            .collect();
        assert!(gains.len() > 1 && gains[0] == 0.0, "{model}: {gains:?}");
        assert!(gains[1..].iter().all(|g| *g > 0.0), "{model}: {gains:?}");
    }
    assert!(ev
        .iter()
        .filter(|e| e.kind != Kind::Promoted)
        .all(|e| e.elo_delta.is_none()));
    assert!(ev.iter().any(|e| e.kind == Kind::RunFailed));
    assert!(ev.iter().any(|e| e.hardware == Hardware::M3Max));
    assert!(ev.iter().any(|e| e.arch == Arch::DeltaNet));
}

/// `elo_delta` (the `elo_gain` label) is in the heuristic's units: per job it equals
/// `outcomes_from_rows`' `elo_delta`, the history `heuristic_elo_gain` is estimated from.
#[test]
fn elo_delta_is_chained_intelligence_elo_like_the_heuristic() {
    use watt_rl_sdk::planner::outcomes_from_rows;
    let rows = synthetic();
    let ev = runs(&rows);
    let outcomes = outcomes_from_rows(&rows);
    let done: Vec<&Run> = ev
        .iter()
        .filter(|e| {
            !matches!(
                e.kind,
                Kind::RunProposed | Kind::RunStarted | Kind::Beat | Kind::EpochEnd | Kind::RunEnded
            )
        })
        .collect();
    assert_eq!(done.len(), outcomes.len(), "one job per row");
    let mut by_ts: Vec<&LedgerRow> = rows.iter().collect();
    by_ts.sort_by_key(|r| r.ts_ms);
    for (r, e) in by_ts.iter().zip(&done) {
        // At its row, or just past it when its curve's epochs needed the room.
        assert_eq!(e.ts_ms.max(r.ts_ms + r.curve.len() as i64), e.ts_ms);
        assert!(e.ts_ms - r.ts_ms <= r.curve.len() as i64);
        let job = r.job_id.as_deref().unwrap();
        let o = outcomes.iter().find(|o| o.run_id == job).unwrap();
        assert_eq!(e.elo_delta.unwrap_or(0.0), o.elo_delta, "{job}");
    }
    // Not the lockbox score gain (0.71..0.73 - 0.70): Elo points (200·log2 of the ratio).
    let max = done.iter().filter_map(|e| e.elo_delta).fold(0.0, f64::max);
    assert!(max > 5.0, "{max}");
}

#[test]
fn build_local_spec_and_labels() {
    let ev = runs(&synthetic());
    let dir = tmp("build");
    let (spec, tape) = per_run(&ev).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.latency_us, Some(50_000));
    assert_eq!(
        spec.head_names(),
        ["beats_incumbent", "elo_gain", "next_config"]
    );
    assert_eq!(tape.n_entities, 3);
    assert_eq!(tape.n_records(), ev.len() as u64);
    let beats = ev.iter().filter(|e| e.kind == Kind::Beat).count();

    let labels = watt::labels(&spec, &ev, tape.last_ts_ms).unwrap();
    assert_eq!(labels.len(), 3);
    let (mut pos, mut neg, mut acts, mut elo, mut explored) = (0, 0, 0, 0, 0);
    for (entity, heads) in &labels {
        let kinds: Vec<&Kind> = ev
            .iter()
            .filter(|e| watt::Event::entity(*e) == *entity)
            .map(|e| &e.kind)
            .collect();
        let HeadLabels::Outcome(beat) = &heads[0] else {
            panic!("outcome head")
        };
        assert_eq!(beat.len(), kinds.len());
        for (k, l) in kinds.iter().zip(beat) {
            if **k != Kind::RunStarted {
                assert_eq!(*l, None, "only RunStarted is a decision point");
            }
        }
        pos += beat.iter().filter(|l| **l == Some(1.0)).count();
        neg += beat.iter().filter(|l| **l == Some(0.0)).count();
        let HeadLabels::Outcome(gain) = &heads[1] else {
            panic!("outcome head")
        };
        elo += gain.iter().filter(|l| l.is_some_and(|g| g > 0.0)).count();
        let HeadLabels::Act(a) = &heads[2] else {
            panic!("act head")
        };
        acts += a.iter().flatten().count();
        explored += a.iter().flatten().filter(|l| l.propensity > 0.0).count();
    }
    assert!(
        pos > 0 && neg > 0,
        "beats_incumbent positives {pos}, negatives {neg}"
    );
    assert_eq!(pos, beats, "each Beat is in exactly one run's window");
    assert!(elo > 0, "Elo gained before the next run");
    assert!(
        acts > 0,
        "next_config labelled at runs with a config change"
    );
    assert!(
        explored > 0 && explored < acts,
        "IPS-defined on the explored runs only: {explored} of {acts}"
    );
    let live: Vec<Option<&str>> = spec.outcomes.iter().map(|o| o.live.as_deref()).collect();
    assert_eq!(
        live,
        [Some("heuristic_p_beats"), Some("heuristic_elo_gain")]
    );
    assert_eq!(spec.acts[0].propensity.as_deref(), Some("propensity"));
    let counts: Vec<usize> = watt::label_summary(&spec, &ev, tape.last_ts_ms)
        .unwrap()
        .into_iter()
        .map(|s| s.labelled)
        .collect();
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
    assert_eq!(
        out,
        format!(
            "{} records, spec {}",
            runs(&synthetic()).len(),
            spec.version_id()
        )
    );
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

/// The `Beat` margin: `score − incumbent_score`, else `− baseline` (a first model), signed by
/// `direction`; a job beats only when every judged (scored, not failed, not tied) row of it
/// beats, and a packed job's candidates are judged apart.
#[test]
fn beat_is_every_judged_row_over_the_incumbent() {
    use watt_rl_sdk::wire::{Direction, LedgerKind, Verdict};
    let row = |job: &str, cap: &str, t: i64, score: Option<f64>, inc: Option<f64>| {
        let mut r = LedgerRow::new(LedgerKind::Experiment, "p", "M", cap);
        (r.ts_ms, r.job_id) = (1_000 + t, Some(job.to_string()));
        (r.score, r.incumbent_score, r.baseline) = (score, inc, Some(0.5));
        r.direction = Some(Direction::HigherIsBetter);
        r.verdict = Some(Verdict::Held);
        r
    };
    let mut lower = row("lower", "main", 6, Some(0.4), Some(0.45));
    lower.direction = Some(Direction::LowerIsBetter);
    let mut lower_worse = row("lower-worse", "main", 7, Some(0.5), Some(0.45));
    lower_worse.direction = Some(Direction::LowerIsBetter);
    let mut failed = row("failed", "main", 8, Some(0.9), Some(0.1));
    failed.verdict = Some(Verdict::Failed);
    let mut packed_a = row("packed", "main", 9, Some(0.8), Some(0.7));
    packed_a.candidate = Some("a".into());
    let mut packed_b = row("packed", "main", 9, Some(0.6), Some(0.7));
    packed_b.candidate = Some("b".into());
    let rows = vec![
        // First model: no incumbent, judged against the baseline (0.5).
        row("first", "main", 0, Some(0.6), None),
        // Held, not promoted, but above the rescored incumbent.
        row("held", "main", 1, Some(0.75), Some(0.7)),
        // Above the baseline, below the incumbent.
        row("below", "main", 2, Some(0.6), Some(0.7)),
        // Two heads: one wins, one loses.
        row("mixed", "a", 3, Some(0.8), Some(0.7)),
        row("mixed", "b", 3, Some(0.6), Some(0.7)),
        // Two heads, both win; an unscored row and an exact tie are not judged.
        row("both", "a", 4, Some(0.8), Some(0.7)),
        row("both", "b", 4, Some(0.75), Some(0.7)),
        row("both", "c", 4, None, Some(0.7)),
        row("both", "d", 4, Some(0.0), Some(0.0)),
        // Only ties: nothing judged, no beat.
        row("tie", "a", 5, Some(0.5), Some(0.5)),
        row("unscored", "main", 5, None, None),
        lower,
        lower_worse,
        failed,
        packed_a,
        packed_b,
    ];
    let ev = runs(&rows);
    let beat_after = |i: usize| ev.get(i + 1).is_some_and(|e| e.kind == Kind::Beat);
    let verdicts: Vec<(i64, Option<f64>, bool)> = ev
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            !matches!(
                e.kind,
                Kind::RunProposed | Kind::RunStarted | Kind::Beat | Kind::RunEnded
            )
        })
        .map(|(i, e)| (e.ts_ms - 1_000, e.score, beat_after(i)))
        .collect();
    let beat: Vec<(i64, Option<f64>)> = verdicts
        .iter()
        .filter(|v| v.2)
        .map(|v| (v.0, v.1))
        .collect();
    assert_eq!(
        beat,
        [
            (0, Some(0.6)),
            (1, Some(0.75)),
            // `both` is one run: one verdict (its first held row's score), one Beat.
            (4, Some(0.8)),
            (6, Some(0.4)),
            (9, Some(0.8)),
        ],
        "{verdicts:?}"
    );
}

/// One run per job: a job's rows (one per capability) share one `RunStarted`, its completion
/// is one job-level verdict (`Promoted` > `Held` > `Rejected` > `Evaluated` > `RunFailed`)
/// with the job's summed chained Elo, and every head labels the whole job; a packed job's
/// candidates are separate runs (entities `<model>#<candidate>`, the model their group),
/// decided at once: both `RunStarted`s precede either verdict, and each window keeps its own
/// verdict, though they share their rows' timestamp.
#[test]
fn one_run_per_job() {
    use watt_rl_sdk::planner::outcomes_from_rows;
    use watt_rl_sdk::wire::{Direction, LedgerKind, Verdict};
    let row = |job: &str, cap: &str, t: i64, v: Verdict, score: f64, elo: Option<f64>| {
        let mut r = LedgerRow::new(LedgerKind::Experiment, "p", "M", cap);
        (r.ts_ms, r.job_id, r.verdict) = (1_000 + t, Some(job.to_string()), Some(v));
        (r.score, r.incumbent_score) = (Some(score), Some(0.7));
        r.direction = Some(Direction::HigherIsBetter);
        r.intelligence_elo = elo;
        r.experiment_seq = u64::try_from(t).ok();
        // A backfilled arch label: `outcomes_from_rows` reads it as the job's config.
        r.arch = Some("mingru-h128-l4".into());
        r
    };
    let mut x = row("packed", "a", 30, Verdict::Held, 0.8, None);
    x.candidate = Some("x".into());
    let mut y = row("packed", "a", 30, Verdict::Held, 0.9, None);
    y.candidate = Some("y".into());
    let mut rows = vec![
        // First promotions: chained gain 0.
        row("j0", "a", 0, Verdict::Promoted, 0.8, Some(1000.0)),
        row("j0", "b", 0, Verdict::Promoted, 0.8, Some(1000.0)),
        // Head `b` lands later and loses: the job holds no beat, but `a` promoted: +20, its
        // chain lift from the scores (0.8 over the incumbent's 0.7), whatever the stamp says.
        row("j1", "a", 10, Verdict::Promoted, 0.8, Some(1010.0)),
        row("j1", "b", 12, Verdict::Rejected, 0.6, Some(990.0)),
        // Both heads win, neither promotes: Held, beats.
        row("j2", "a", 20, Verdict::Rejected, 0.75, None),
        row("j2", "b", 20, Verdict::Held, 0.75, None),
        x,
        y,
        row("j4", "a", 40, Verdict::Failed, 0.0, None),
        row("j4", "b", 40, Verdict::Failed, 0.0, None),
        row("j5", "a", 50, Verdict::Rejected, 0.6, None),
    ];
    rows[9].score = None;
    rows[8].score = None;
    let ev = runs(&rows);
    let started: Vec<&Run> = ev.iter().filter(|e| e.kind == Kind::RunStarted).collect();
    assert_eq!(
        started.len(),
        7,
        "one RunStarted per job (and per candidate)"
    );
    assert!(ev.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms), "monotonic");
    let kinds: Vec<Kind> = ev.iter().map(|e| e.kind).collect();
    use Kind::{
        Beat, Held, Promoted, Rejected, RunEnded as E, RunFailed, RunProposed as P, RunStarted as S,
    };
    assert_eq!(
        kinds,
        [
            P, S, Promoted, Beat, E, P, S, Promoted, E, P, S, Held, Beat, E, P, S, P, S, Held,
            Beat, E, Held, Beat, E, P, S, RunFailed, E, P, S, Rejected, E
        ]
    );
    // The completion is at the job's last row; a packed job's candidates both start 1 ms
    // before their rows, before either verdict; each run closes at its verdict's timestamp.
    let ts: Vec<i64> = ev.iter().map(|e| e.ts_ms - 1_000).collect();
    assert_eq!(
        ts,
        [
            -1, -1, 0, 0, 0, 9, 9, 12, 12, 19, 19, 20, 20, 20, 29, 29, 29, 29, 30, 30, 30, 30, 30,
            30, 39, 39, 40, 40, 49, 49, 50, 50
        ]
    );
    let entities: Vec<&str> = ev.iter().map(|e| e.entity.as_str()).collect();
    assert_eq!(
        &entities[14..24],
        [
            "p/M#x", "p/M#x", "p/M#y", "p/M#y", "p/M#x", "p/M#x", "p/M#x", "p/M#y", "p/M#y",
            "p/M#y"
        ]
    );
    assert!(
        ev.iter().all(|e| e.model == "p/M"),
        "the model is every run's group"
    );
    // elo_delta: the job's chained Elo, summed over its rows like `outcomes_from_rows`.
    let outcomes = outcomes_from_rows(&rows);
    for e in ev.iter().filter(|e| e.kind == Promoted) {
        let job = if e.ts_ms == 1_000 { "j0" } else { "j1" };
        let o = outcomes.iter().find(|o| o.run_id == job).unwrap();
        assert_eq!(e.elo_delta, Some(o.elo_delta), "{job}");
    }
    assert_eq!(ev[7].elo_delta, Some(20.0));
    let lift = watt_rl_sdk::schema::view::promotion_lifts(&rows)
        .into_iter()
        .find(|(r, _, _)| r.job_id.as_deref() == Some("j1") && r.capability == "a")
        .map(|(_, _, l)| l);
    assert_eq!(lift, Some(20.0));
    assert_eq!((ev[7].score, ev[11].score), (Some(0.8), Some(0.75)));
    // Labels: per job (the spec of the same project over the synthetic ledger).
    let dir = tmp("per_job");
    let (spec, _) = per_run(&runs(&synthetic())).build_local(&dir).unwrap();
    let labels = watt::labels(&spec, &ev, ev[ev.len() - 1].ts_ms).unwrap();
    assert_eq!(labels.len(), 3, "the model and its two candidates");
    let at_started = |head: usize| -> Vec<Option<f32>> {
        aligned(&labels, &ev, head)
            .into_iter()
            .zip(&kinds)
            .filter(|(_, k)| **k == S)
            .map(|(l, _)| l)
            .collect()
    };
    // Every run is finished, so every window is closed by its own RunEnded: j5 (the model's
    // last run) and x, y (candidate names that never recur) are labelled from their own
    // outcomes too.
    assert_eq!(
        at_started(0),
        [
            Some(1.0),
            Some(0.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(0.0),
            Some(0.0)
        ]
    );
    // The encoded slot rounds the f32 gain; compare at 1e-3.
    let gain: Vec<Option<f32>> = at_started(1)
        .iter()
        .map(|g| g.map(|g| (g * 1e3).round() / 1e3))
        .collect();
    let zero = Some(0.0);
    assert_eq!(gain, [zero, Some(20.0), zero, zero, zero, zero, zero]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn heuristic_fields_are_causal() {
    use watt_rl_sdk::planner::{
        expected_label, fit_prior, outcomes_from_rows, p_label, ExperimentOutcome, Prior,
    };
    use watt_rl_sdk::schema::view::intelligence_elo;
    use watt_rl_sdk::wire::{run_key, Direction, Verdict};
    let rows = synthetic();
    let ev = runs(&rows);
    let started = |ev: &[Run]| -> Vec<Run> {
        ev.iter()
            .filter(|e| e.kind == Kind::RunStarted)
            .cloned()
            .collect()
    };
    let a = started(&ev);
    assert!(a.iter().all(|e| e.heuristic_p_beat.is_none()
        && e.heuristic_elo_gain.is_none()
        && e.heuristic_p_beats.is_some()
        && e.heuristic_margin.is_some()));
    // The first run has no history: the vague prior (Beta(1, 1), the only fixed one: an
    // empty ledger has nothing to fit), no expected margin.
    assert_eq!(a[0].heuristic_p_beats, Some(0.5));
    assert_eq!(a[0].heuristic_margin, Some(0.0));
    // Holding every promotion (same scores, so the same beats) leaves P(beat) alone.
    let mut held = rows.clone();
    for r in held
        .iter_mut()
        .filter(|r| r.verdict == Some(Verdict::Promoted))
    {
        r.verdict = Some(Verdict::Held);
    }
    let h = started(&runs(&held));
    assert!(a
        .iter()
        .zip(&h)
        .all(|(x, y)| x.heuristic_p_beats == y.heuristic_p_beats));
    // Recomputed by hand for one mid run: earlier rows only.
    let mid = &a[60];
    let verdict_of = |ev: &[Run], start: &Run| -> usize {
        let at = ev
            .iter()
            .position(|e| e.kind == Kind::RunStarted && e.ts_ms == start.ts_ms)
            .unwrap();
        at + 1
            + ev[at + 1..]
                .iter()
                .position(|e| e.kind != Kind::EpochEnd)
                .unwrap()
    };
    let row_ts = mid.ts_ms + 1;
    let earlier: Vec<LedgerRow> = rows.iter().filter(|r| r.ts_ms < row_ts).cloned().collect();
    let row = rows.iter().find(|r| r.ts_ms == row_ts).unwrap();
    let job =
        watt_rl_sdk::schema::TrainJobSpec::from_json(row.job_spec.as_deref().unwrap()).unwrap();
    let f = watt_rl_sdk::planner::features_from_job(&job, row.rows);
    let history = outcomes_from_rows(&earlier);
    // P(beat): the same estimator over the same jobs, labelled by the Beat rule on the
    // earlier rows (every judged row's margin over the incumbent, else the baseline, > 0).
    let mut beat_jobs: Vec<(String, bool)> = Vec::new();
    // And each job's margin: the min over those rows.
    let mut margins: Vec<(String, f64)> = Vec::new();
    // In Elo points on the row's own anchor (#64), the project view's scale-free conversion.
    let elo = |x: f64, r: &LedgerRow| {
        intelligence_elo(
            x,
            r.baseline.unwrap_or(0.0),
            r.ceiling,
            r.direction.unwrap_or(Direction::HigherIsBetter),
        )
    };
    for r in &earlier {
        let Some(m) = r
            .score
            .zip(r.incumbent_score.or(r.baseline))
            .map(|(s, b)| elo(s, r) - elo(b, r))
        else {
            continue;
        };
        if r.verdict == Some(Verdict::Failed) || m == 0.0 || run_key(r).is_empty() {
            continue;
        }
        match beat_jobs.iter_mut().find(|(k, _)| *k == run_key(r)) {
            Some(slot) => slot.1 &= m > 0.0,
            None => beat_jobs.push((run_key(r), m > 0.0)),
        }
        match margins.iter_mut().find(|(k, _)| *k == run_key(r)) {
            Some(slot) => slot.1 = slot.1.min(m),
            None => margins.push((run_key(r), m)),
        }
    }
    let beats = |o: &ExperimentOutcome| beat_jobs.iter().any(|(k, b)| *b && *k == o.run_id);
    assert!(history.iter().any(beats) && !history.iter().all(beats));
    assert_eq!(mid.heuristic_p_beats, Some(p_label(&history, &f, beats).0));
    // E[margin]: the same estimator over the same jobs (0 without a margin, as the head's
    // label), prior fitted on them (empirical Bayes).
    let margin_of = |o: &ExperimentOutcome| margins.iter().find(|(k, _)| *k == o.run_id);
    assert!(
        history.iter().any(|o| margin_of(o).is_none()),
        "failed jobs carry no margin"
    );
    let label = |o: &ExperimentOutcome| margin_of(o).map_or(0.0, |m| m.1);
    let prior = fit_prior(&history, Prior::vague(0.0), |o| Some(label(o)));
    assert_eq!(
        mid.heuristic_margin,
        Some(expected_label(&history, &f, prior, label).0)
    );
    // The job's own rows are not its history: rescoring them moves its realized margin, not
    // its prediction.
    let mut own = rows.clone();
    for r in own.iter_mut().filter(|r| r.ts_ms == row_ts) {
        r.score = Some(0.99);
    }
    let o = runs(&own);
    let at = o
        .iter()
        .position(|e| e.kind == Kind::RunStarted && e.ts_ms == mid.ts_ms)
        .unwrap();
    assert_eq!(o[at].heuristic_margin, mid.heuristic_margin);
    let done = verdict_of(&o, mid);
    // Elo of 0.99 over the incumbent on the row's anchor: moved from 290_000 (0.99 - 0.70 in
    // raw score) by #64.
    let inc = row.incumbent_score.or(row.baseline).unwrap();
    let want = (elo(0.99, row) - elo(inc, row)) * 1e6;
    assert_eq!(
        o[done].margin.map(|m| (m * 1e6).round()),
        Some(want.round())
    );
    assert_eq!(want.round(), 100_014_721.0);
    // Rewriting every later verdict moves no earlier run's prediction, only later ones.
    let cut = mid.ts_ms;
    let mut flipped = rows.clone();
    for r in flipped.iter_mut().filter(|r| r.ts_ms > cut) {
        r.verdict = Some(Verdict::Promoted);
        r.score = r.score.map(|s| s + 0.05);
    }
    let b = started(&runs(&flipped));
    let (mut same, mut moved) = (0, 0);
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.ts_ms, y.ts_ms);
        if x.ts_ms <= cut {
            assert_eq!(
                (x.heuristic_p_beats, x.heuristic_margin),
                (y.heuristic_p_beats, y.heuristic_margin),
                "no peeking at later rows (run at {})",
                x.ts_ms
            );
            same += 1;
        } else if x.heuristic_p_beats != y.heuristic_p_beats
            && x.heuristic_margin != y.heuristic_margin
        {
            moved += 1;
        }
    }
    assert!(same > 0 && moved > 0, "{same} unchanged, {moved} moved");
}

/// The `margin` on a job's verdict is the `Beat` rule's number: a `Beat` follows exactly when
/// it is positive; it is the min over the job's judged rows; only verdicts carry it.
#[test]
fn margin_is_positive_exactly_when_the_job_beats() {
    use watt_rl_sdk::wire::{Direction, Verdict};
    let check = |ev: &[Run]| {
        for (i, e) in ev.iter().enumerate() {
            let beat_next = ev.get(i + 1).is_some_and(|n| n.kind == Kind::Beat);
            match e.kind {
                Kind::RunStarted | Kind::Beat | Kind::EpochEnd | Kind::RunEnded => {
                    assert_eq!(e.margin, None, "{e:?}");
                }
                Kind::RunFailed => assert_eq!(e.margin, None, "a failed job is unlabelled"),
                _ => assert_eq!(e.margin.is_some_and(|m| m > 0.0), beat_next, "{e:?}"),
            }
        }
    };
    let rows = synthetic();
    let ev = runs(&rows);
    check(&ev);
    let positive = ev.iter().filter(|e| e.margin.is_some_and(|m| m > 0.0));
    assert_eq!(
        positive.count(),
        ev.iter().filter(|e| e.kind == Kind::Beat).count()
    );
    // A two-capability job that wins one head (0.73 over 0.70) and loses the other (0.68): no
    // `Beat`, margin = the loss. Both winning (0.73, 0.75): the smaller win. Each in Elo points
    // on the row's anchor (#64; were the raw -0.02 and +0.03).
    let promoted = rows
        .iter()
        .find(|r| r.verdict == Some(Verdict::Promoted))
        .unwrap();
    let inc = promoted.incumbent_score.or(promoted.baseline).unwrap();
    assert!((inc - 0.70).abs() < 1e-12, "{inc}");
    let at = |x: f64| {
        watt_rl_sdk::schema::view::intelligence_elo(
            x,
            promoted.baseline.unwrap_or(0.0),
            promoted.ceiling,
            promoted.direction.unwrap_or(Direction::HigherIsBetter),
        )
    };
    let elo = |x: f64| at(x) - at(inc);
    for (second, want, pin) in [
        (0.68, elo(0.68), -8_364_035.0),
        (0.75, elo(0.73), 12_108_308.0),
    ] {
        assert_eq!((want * 1e6).round(), pin);
        let mut a = promoted.clone();
        a.score = Some(0.73);
        let mut b = a.clone();
        b.capability = "other".into();
        b.score = Some(second);
        b.ts_ms += 1;
        let ev = runs(&[a, b]);
        check(&ev);
        let done = ev.iter().find(|e| e.margin.is_some()).unwrap();
        assert!((done.margin.unwrap() - want).abs() < 1e-9, "{done:?}");
        assert_eq!(ev.iter().any(|e| e.kind == Kind::Beat), want > 0.0);
    }
}

/// #64: `margin` is in Elo points on each row's own anchor, so heads scoring in different units
/// share one scale. An AUC head (0.62 over 0.60) and a summed-dollar act head ($240 over $239)
/// land within an order of magnitude of each other (raw: 0.02 against 1.0, the dollars 50x),
/// and the larger relative gain (the AUC's) is the larger margin. A lower-is-better head beats
/// exactly when its score drops; a job's margin is the min over its heads, so one losing head
/// is the job's loss even when another head wins by more in raw units.
#[test]
fn margin_is_one_elo_scale_across_head_units() {
    use watt_rl_sdk::wire::{Direction, Verdict};
    let template = synthetic()
        .into_iter()
        .find(|r| r.verdict == Some(Verdict::Promoted))
        .unwrap();
    let head = |cap: &str, dir: Direction, base: f64, inc: f64, score: f64| {
        let mut r = template.clone();
        r.capability = cap.into();
        r.direction = Some(dir);
        r.ceiling = None;
        r.baseline = Some(base);
        r.incumbent_score = Some(inc);
        r.score = Some(score);
        r
    };
    let auc = |score| head("auc", Direction::HigherIsBetter, 0.55, 0.60, score);
    let usd = |score| head("act_value", Direction::HigherIsBetter, 200.0, 239.0, score);
    let rmse = |score| head("rmse", Direction::LowerIsBetter, 0.40, 0.32, score);
    // One job's margin and whether it beat.
    let job = |heads: Vec<LedgerRow>| {
        let rows: Vec<LedgerRow> = heads
            .into_iter()
            .enumerate()
            .map(|(i, mut r)| {
                r.ts_ms += i as i64;
                r
            })
            .collect();
        let ev = runs(&rows);
        let m = ev.iter().find_map(|e| e.margin).unwrap();
        (m, ev.iter().any(|e| e.kind == Kind::Beat))
    };
    let (m_auc, beat_auc) = job(vec![auc(0.62)]);
    let (m_usd, beat_usd) = job(vec![usd(240.0)]);
    assert!(beat_auc && beat_usd && m_auc > 0.0 && m_usd > 0.0);
    assert!(
        m_usd < m_auc,
        "the dollar head dominates: {m_usd} vs {m_auc}"
    );
    assert!(m_auc < 10.0 * m_usd, "not one scale: {m_auc} vs {m_usd}");
    // 200·log2(0.62/0.60) and 200·log2(240/239).
    assert!(
        (m_auc - 200.0 * (0.62f64 / 0.60).log2()).abs() < 1e-9,
        "{m_auc}"
    );
    assert!(
        (m_usd - 200.0 * (240f64 / 239.0).log2()).abs() < 1e-9,
        "{m_usd}"
    );
    // Lower is better: a drop beats, a rise loses.
    let (m, beat) = job(vec![rmse(0.30)]);
    assert!(beat && m > 0.0, "{m}");
    let (m, beat) = job(vec![rmse(0.34)]);
    assert!(!beat && m < 0.0, "{m}");
    // The min over a job's heads: the AUC wins, the dollars lose by $1: the job lost, by the
    // dollar head's Elo loss; both winning, the smaller Elo win (the dollars').
    let (m_lost, _) = job(vec![usd(238.0)]);
    let (m, beat) = job(vec![auc(0.62), usd(238.0)]);
    assert!(
        !beat && m < 0.0 && (m - m_lost).abs() < 1e-12,
        "{m} vs {m_lost}"
    );
    let (m, beat) = job(vec![auc(0.62), usd(240.0)]);
    assert!(beat && (m - m_usd).abs() < 1e-12, "{m} vs {m_usd}");
    // ... and a losing lower-is-better head sinks a job whose dollar head won.
    let (m_rmse, _) = job(vec![rmse(0.34)]);
    let (m, beat) = job(vec![usd(240.0), rmse(0.34)]);
    assert!(!beat && (m - m_rmse).abs() < 1e-12, "{m} vs {m_rmse}");
}

#[test]
fn ledger_rows_carry_propensity_and_candidate_set() {
    let rows = synthetic();
    let logged: Vec<&LedgerRow> = rows.iter().filter(|r| r.propensity.is_some()).collect();
    assert!(!logged.is_empty() && logged.len() < rows.len());
    // Unset: omitted on the wire; set: round-trips.
    let plain = rows.iter().find(|r| r.propensity.is_none()).unwrap();
    assert!(!plain.to_json().contains("propensity") && !plain.to_json().contains("candidate_set"));
    let mut r = logged[0].clone();
    r.candidate_set = Some("[{\"name\":\"c1\"}]".into());
    let back = LedgerRow::from_json(&r.to_json()).unwrap();
    assert_eq!(back, r);
    assert_eq!(back.propensity, logged[0].propensity);
    // The events carry it on RunStarted.
    let ev = runs(&rows);
    let with: Vec<&Run> = ev
        .iter()
        .filter(|e| e.kind == Kind::RunStarted && e.propensity.is_some())
        .collect();
    assert_eq!(with.len(), logged.len());
}

/// The factored config act's per-factor propensities (`pick_<knob>_p`): Meta's logged
/// `LedgerRow::propensities`, a deterministic slot's 1s, and for a heuristic-sampled run the
/// marginal of its sweep's draw over the candidates sharing its bin; nothing otherwise.
#[test]
fn per_factor_propensities_from_meta_or_the_heuristic_candidate_set() {
    use watt_rl_sdk::planner::features_from_job;
    use watt_rl_sdk::schema::TrainJobSpec;
    let base = synthetic();
    // Odd days log a joint propensity (0.5 or 0.25); pick three of them.
    let odd: Vec<usize> = (0..base.len())
        .filter(|&i| base[i].propensity.is_some())
        .take(3)
        .collect();
    let (heur, meta, later) = (odd[0], odd[1], odd[2]);
    let fixed = (0..base.len())
        .find(|&i| base[i].propensity.is_none())
        .unwrap();
    let mut rows = base.clone();
    let p = rows[heur].propensity.unwrap();
    let own = features_from_job(
        &TrainJobSpec::from_json(rows[heur].job_spec.as_deref().unwrap()).unwrap(),
        rows[heur].rows,
    );
    let (mut wider, mut faster) = (own.clone(), own.clone());
    wider.hidden = own.hidden.map(|h| h * 2);
    faster.lr = own.lr.map(|l| l * 2.0);
    let (q_wider, q_faster) = (0.3, 0.7 - p);
    let set_of = |own: &watt_rl_sdk::planner::ConfigFeatures, own_q: f64| {
        format!(
            "[{{\"name\":\"own\",\"features\":{},\"selected\":true,\"propensity\":{own_q}}},\
             {{\"name\":\"wider\",\"features\":{},\"selected\":false,\"propensity\":{q_wider}}},\
             {{\"name\":\"faster\",\"features\":{},\"selected\":false,\"propensity\":{q_faster}}},\
             {{\"name\":\"top\",\"features\":{},\"selected\":true}}]",
            own.to_json(),
            wider.to_json(),
            faster.to_json(),
            wider.to_json()
        )
    };
    let set = |own_q: f64| set_of(&own, own_q);
    rows[heur].candidate_set = Some(set(p));
    // A run that filled a later slot (its draw probability is not the logged first draw's).
    rows[later].candidate_set = Some(set(p / 2.0));
    let logged = vec![0.9, 0.5, 0.8, 1.0, 0.7, 1.0, 1.0, 1.0, 0.6];
    rows[meta].propensities = Some(logged.clone());
    rows[fixed].propensity = Some(1.0);
    // The wire: omitted when unset, round-trips when set.
    assert!(!base[meta].to_json().contains("propensities"));
    assert_eq!(
        LedgerRow::from_json(&rows[meta].to_json()).unwrap(),
        rows[meta]
    );

    let ev = runs(&rows);
    let decided: Vec<&Run> = ev
        .iter()
        .filter(|e| e.kind == Kind::RunProposed && e.pick_hidden_p.is_some())
        .collect();
    assert_eq!(decided.len(), 3, "the heuristic, Meta and the fixed run");
    let props = |e: &Run| {
        [
            e.pick_arch_p,
            e.pick_hidden_p,
            e.pick_layers_p,
            e.pick_epochs_p,
            e.pick_lr_p,
            e.pick_moe_experts_p,
            e.pick_attn_every_p,
            e.pick_distill_p,
            e.pick_sim_p,
            e.pick_act_teacher_p,
        ]
        .map(Option::unwrap)
    };
    let at = |row: usize| {
        decided
            .iter()
            .find(|e| e.ts_ms == rows[row].ts_ms - 1)
            .map(|e| props(e))
            .unwrap()
    };
    // The heuristic run: hidden shared with `faster`, lr with `wider`, every other knob with
    // both (the deterministic `top` slot carries no draw probability).
    let h = at(heur);
    let close = |a: f64, b: f64| (a - b).abs() < 1e-12;
    assert!(close(h[1], p + q_faster), "{h:?}");
    assert!(close(h[4], p + q_wider), "{h:?}");
    for k in [0, 2, 3, 5, 6, 7, 8, 9] {
        assert!(close(h[k], 1.0), "{k}: {h:?}");
    }
    // Meta's 9 logged knobs predate `act_teacher` (`meta_rank::LOGGED_KNOBS`): it reads 1.
    assert_eq!(at(meta).to_vec(), [&logged[..], &[1.0]].concat());
    assert_eq!(at(fixed), [1.0; 10]);
    // A candidate set logged before `act_teacher` (its own candidate without the knob, the
    // others with it): still the run's slot, the same marginals.
    let mut unrecorded = own.clone();
    unrecorded.act_teacher = None;
    assert_ne!(unrecorded.to_json(), own.to_json());
    rows[heur].candidate_set = Some(set_of(&unrecorded, p));
    let ev = runs(&rows);
    let again = ev
        .iter()
        .find(|e| e.kind == Kind::RunProposed && e.ts_ms == rows[heur].ts_ms - 1)
        .map(props)
        .unwrap();
    assert_eq!(again, h);
}

/// The planner grid around a mid-size `mingru` base (the shadow-ranking tests' candidates).
fn grid() -> Vec<watt_rl_sdk::planner::ConfigFeatures> {
    use watt_rl_sdk::planner::{plan_grid, ConfigFeatures};
    let mut base = ConfigFeatures::unknown("wt02", Some(90_000));
    (base.arch, base.hidden, base.layers, base.lr, base.epochs) = (
        Some("mingru".into()),
        Some(128),
        Some(4),
        Some(1.8e-3),
        Some(8),
    );
    plan_grid(&base, None)
}

fn fnv_bits(h: u64, bits: impl IntoIterator<Item = u64>) -> u64 {
    bits.into_iter()
        .fold(h, |h, b| (h ^ b).wrapping_mul(0x0100_0000_01b3))
}
const FNV: u64 = 0xcbf2_9ce4_8422_2325;
/// Slots of the `pick_*` choice fields appended last to `Run` (the factored `next_config`
/// act's bins: 3 + 7 + 5 + 3 + 3 + 5 + 3 + 2 + 2).
const PICK_SLOTS: usize = 33;
/// Slots of the `pick_<knob>_p` per-factor propensity fields appended after them (one number
/// per knob, targets).
const PICK_P_SLOTS: usize = 9;
/// Slots of the `pick_act_teacher` choice (2) and its `pick_act_teacher_p` propensity (1),
/// appended after every field above.
const ACT_TEACHER_SLOTS: usize = 3;

#[test]
fn meta_scores_rank_candidates_with_a_champion() {
    let rows = synthetic();
    let ev = runs(&rows);
    let dir = tmp("meta_scores");
    let (spec, _) = per_run(&ev).build_local(&dir).unwrap();
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &[]);
    let candidates = grid();
    let alpha = "p-a/Alpha";
    let s = watt::ledger::meta_scores(&spec, &spec, &champion, &rows, alpha, &candidates).unwrap();
    assert_eq!(s.len(), candidates.len());
    assert!(s.iter().all(|v| v.is_finite()), "{s:?}");
    assert!(
        s.iter().any(|v| *v != s[0]),
        "candidates score differently: {s:?}"
    );
    // Isolated and repeatable: same answer again, and one candidate alone scores the same.
    let again =
        watt::ledger::meta_scores(&spec, &spec, &champion, &rows, alpha, &candidates).unwrap();
    assert_eq!(again, s);
    let alone = watt::ledger::meta_scores(&spec, &spec, &champion, &rows, alpha, &candidates[3..4])
        .unwrap();
    assert!((alone[0] - s[3]).abs() < 1e-6, "{} vs {}", alone[0], s[3]);
    // No history (an unknown model, or no rows): NaN (a Ranker ranks it last).
    for (rows, model) in [(&rows[..], "p-x/None"), (&[][..], alpha)] {
        let none =
            watt::ledger::meta_scores(&spec, &spec, &champion, rows, model, &candidates).unwrap();
        assert!(none.iter().all(|v| v.is_nan()));
    }
    // A champion that does not load is an error, not NaN.
    assert!(watt::ledger::meta_scores(&spec, &spec, b"junk", &rows, alpha, &candidates).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Score identity with the facade implementation this replaced (`meta_scores` over derived
/// `Run`s, `history` = the model's runs, `outcomes` = `outcomes_from_rows(rows)`): pinned bits
/// of all 42 scores (3 models x 14 candidates) captured from it on the synthetic ledger with
/// `synthetic_champion`. The ranker gives the same scores and plugs into `plan_with`.
/// Re-pinned when the history gained `Beat` events (the champion replays them): with them
/// suppressed the old pin (first bits 13_844_148_736_889_978_880.., fnv 0xbc2a_3a04_a3cf_f60d)
/// still holds, so the new `Kind` variant and head name move no score by themselves. Re-pinned
/// again (from first bits 13_844_149_792_915_062_784.., fnv 0x992c_59c3_83cf_f60d) by the
/// heuristic baselines: the new `heuristic_p_beats` input (a new slot, so a new champion from
/// `synthetic_champion`) and `heuristic_elo_gain` replacing `heuristic_elo` (E[label], a new
/// value on every run). Re-pinned again (from first bits 13_844_159_370_155_261_952.., fnv
/// 0xdf53_8f57_23cf_f60d) by the `margin` and `heuristic_margin` slots appended to `Run` (a
/// wider event, so a new champion from `synthetic_champion`). Re-pinned again (from first bits
/// 13_844_158_527_267_930_112.., fnv 0xdc9d_25fd_23cf_f60d) by the `EpochEnd` kind and its
/// four appended slots (`epoch`, `train_loss`, `val_metric`, `wall_ms`: a wider event, a new
/// champion) and the synthetic ledger's curves (EpochEnd events in every history). Re-pinned
/// again (from first bits 13_844_172_921_313_951_744.., fnv 0xc848_518a_43cf_f60d) by the
/// label / live-path / propensity fields of `Run` becoming `#[watt(target)]`: the model input
/// shrinks from 35 to 27 columns (docs/INPUT_LAYOUT.md), so a new champion from
/// `synthetic_champion`. Re-pinned again (from first bits 13_846_885_670_439_616_512.., fnv
/// 0x5870_9342_c3cf_f60d) by `heuristic_p_beat` becoming `#[watt(target)]` too (no heuristic
/// field is a model input: 27 to 26 columns, a new champion). The per-candidate entities with
/// the model as group (one decision point per job) move no score by themselves: with
/// `heuristic_p_beat` still an input the old pin holds (the synthetic ledger has no packed job,
/// so every run is its model's entity, as before).
/// Re-pinned again (from first bits 13_848_445_587_529_138_176.., fnv 0x9cc5_3796_a3cf_f60d) by
/// the `RunEnded` kind (a tenth kind, so a new champion from `synthetic_champion`) and its
/// event closing every run in the replayed history. Re-pinned again (from first bits
/// 13_848_402_822_539_771_904.., fnv 0xcfb2_d022_83cf_f60d) by the `sim` slot and the appended
/// `pick_*` choice slots of the factored `next_config` act (a wider event, a new champion).
/// Re-pinned again (from first bits 13_834_976_795_574_665_216.., fnv 0xab67_8400_63cf_f60d)
/// by the `RunProposed` kind (an eleventh kind, so a new champion from `synthetic_champion`)
/// and its event before every `RunStarted` in the replayed history. Re-pinned again (from first
/// bits 13_834_979_330_679_111_680.., fnv 0x2357_fc13_23cf_f60d) by the appended
/// `pick_act_teacher` choice slots (a wider event, so a new champion from `synthetic_champion`).
/// Re-pinned again (from fnv 0x5c05_153a_a3cf_f60d over 42 scores) by `plan_grid` planning the
/// halting arm on a `mingru` base too (it trains as DeltaNet with loops 2, `REQUIRES`): one more
/// candidate per model, the first four scores unchanged.
/// Re-pinned again (from first bits 13_834_487_068_371_189_760.., fnv 0x4ef7_4211_3bc5_40af) by
/// removing `next` from `Run` (5 input slots fewer, so a new champion from `synthetic_champion`;
/// this test project's menu act moved to `pick_arch`, the factored act's arch bins).
#[test]
fn meta_scores_are_bit_identical_to_the_facade_ones() {
    use watt_rl_sdk::planner::{outcomes_from_rows, plan_with, PlanInputs, Ranker};
    let rows = synthetic();
    let ev = runs(&rows);
    let dir = tmp("meta_scores_identity");
    let (spec, _) = per_run(&ev).build_local(&dir).unwrap();
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &[]);
    let candidates = grid();
    let mut bits = Vec::new();
    for m in ["p-a/Alpha", "p-b/Beta", "p-c/Gamma"] {
        let s = watt::ledger::meta_scores(&spec, &spec, &champion, &rows, m, &candidates).unwrap();
        let f = watt::ledger::ranker(&spec, &spec, &champion, &rows, m).unwrap();
        assert_eq!(f(&candidates), s, "{m}: ranker == meta_scores");
        bits.extend(s.iter().map(|v| v.to_bits()));
    }
    assert_eq!(bits.len(), 45);
    // Re-pinned after Shadow::scores preferred `beats_incumbent` over retired `elo_gain`.
    assert_eq!(
        &bits[..4],
        [
            4_606_643_784_267_071_488,
            4_606_639_131_206_877_184,
            4_606_436_163_400_499_200,
            4_605_952_916_765_802_496
        ]
    );
    assert_eq!(fnv_bits(FNV, bits), 10_863_568_112_918_544_559);
    // Plugged into the planner: the order is the Meta champion's.
    let f = watt::ledger::ranker(&spec, &spec, &champion, &rows, "p-a/Alpha").unwrap();
    let mut base = watt_rl_sdk::schema::TrainJobSpec::wt02_default("p-a", 0);
    if let Some(w) = base.wt02.as_mut() {
        (w.hidden, w.layers) = (Some(128), Some(4));
    }
    let inputs = PlanInputs {
        ranker: Some(Ranker(&f)),
        ..PlanInputs::default()
    };
    let planned = plan_with(&base, &outcomes_from_rows(&rows), None, inputs);
    assert!(planned.len() > 1);
    assert!(planned
        .windows(2)
        .all(|w| w[0].score.score >= w[1].score.score));
    let _ = std::fs::remove_dir_all(&dir);
}

/// `RunRecord::event` (a spec-driven `DynEvent`) encodes bit-identically to the derived `Run`
/// built from the same record: every event of the synthetic ledger (every kind, every field,
/// `None`s included) and every candidate event; `runs()` itself is pinned to the slots of the
/// facade conversion this replaced.
#[test]
fn dyn_events_encode_bit_identically_to_the_derived_run() {
    use watt::Event as _;
    use watt_rl_sdk::meta_rank::{self, records, RunRecord};
    let rows = synthetic();
    let recs = records(&rows);
    let ev = runs(&rows);
    let dir = tmp("dyn_events");
    let (spec, _) = per_run(&ev).build_local(&dir).unwrap();
    // The `text` field is the run context, always CONTEXT_DIM wide (the synthetic ledger has
    // none: every block 0).
    assert_eq!(
        spec.events,
        watt_rl_sdk::event::schema_of::<Run>(meta_rank::CONTEXT_DIM)
    );
    // The category lists are the derived enums'.
    use watt::Category;
    assert_eq!(Kind::VARIANTS, meta_rank::KINDS);
    assert_eq!(Arch::VARIANTS, meta_rank::ARCHS);
    assert_eq!(watt::ledger::Mode::VARIANTS, meta_rank::MODES);
    assert_eq!(Hardware::VARIANTS, meta_rank::HARDWARE);
    // Candidate records (no history fields, several hidden bins) on top of the ledger's.
    let mut all: Vec<RunRecord> = recs.clone();
    for c in grid() {
        let mut r = RunRecord::started("p-a/Alpha#shadow0", 1, &c);
        r.heuristic_p_beat = Some(0.25);
        all.push(RunRecord::proposed(&r));
        all.push(r);
    }
    let mut seen_kinds = vec![false; Kind::VARIANTS.len()];
    let mut seen_hidden = vec![false; watt::ledger::PickHidden::VARIANTS.len()];
    for r in &all {
        let d = r.event(&spec.events).unwrap();
        let run = Run::from(r);
        let mut slot = vec![f32::NAN; Run::OBS_DIM];
        run.encode(&mut slot);
        let mut dyn_slot = vec![f32::NAN; Run::OBS_DIM];
        d.encode(&mut dyn_slot);
        let b = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(b(&dyn_slot), b(&slot), "{r:?}");
        assert_eq!(d.text(), run.text(), "{r:?}");
        assert_eq!(
            (d.entity, d.ts_ms, d.kind),
            (run.entity(), run.ts_ms(), run.kind())
        );
        seen_kinds[usize::from(run.kind())] = true;
        if let Some(n) = run.pick_hidden {
            seen_hidden[usize::from(n.index())] = true;
        }
    }
    let kinds: Vec<_> = Kind::VARIANTS.iter().zip(&seen_kinds).collect();
    // The synthetic ledger has no RunFinished/Evaluated rows; every other kind is covered.
    assert!(
        kinds
            .iter()
            .all(|(k, s)| **s || ["RunFinished", "Evaluated"].contains(*k)),
        "{kinds:?}"
    );
    assert!(
        seen_hidden.iter().filter(|s| **s).count() >= 2,
        "{seen_hidden:?}"
    );
    // runs() pinned: slots, entities, timestamps and kinds (re-pinned when elo_delta moved to
    // chained intelligence-Elo units, the heuristic's units; then for the 27 appended `Beat`
    // events: the 240 others still hash to 0x7b26_0660_7bd9_e61c); then from
    // 0x7491_6952_fb21_2342 by the heuristic baselines: the `heuristic_p_beats` slot and
    // `heuristic_elo_gain` (E[label]) replacing `heuristic_elo` (p_beat · E[gain | win]); then
    // from 0xf291_7cb5_1bbf_da16 by the appended `margin` (on verdicts) and `heuristic_margin`
    // slots; then from 0xf887_6904_e777_e892 by the synthetic ledger's curves (1026 `EpochEnd`
    // events, verdicts up to `points + 1` ms later) and the 4 appended `EpochEnd` slots: with
    // the curves cleared and those 4 slots dropped the old pin still holds; then from
    // (1293, 0x397a_3c83_8aee_6b63) by the 120 appended `RunEnded` events (one per run, after
    // its verdict / `Beat`, at the verdict's timestamp): without them the old pin still holds.
    // Then from (1413, 0x8291_5188_0954_44f2) by the appended `dataset_span_ms` slot (0 here:
    // the synthetic ledger has no run context); with it dropped the old pin still holds.
    // Then from (1413, 0xf667_5e2f_3626_31f2) by the appended `sim` bool slot (false here: no
    // synthetic job trains with `--sim`); with it dropped the old pin still holds. Then from
    // (1413, 0xe59d_489d_26ab_42b2) by the appended `pick_*` choice slots of the factored
    // `next_config` act (PICK_SLOTS wide): with them dropped the old pins still hold. Then
    // from (1413, 0xb3da_ba11_b1fb_8d72) by the 120 appended `RunProposed` events (the act's
    // decision point, one per run right before its `RunStarted`): without them every old pin
    // still holds (no other event moved). Then from (1533, 0xdc3a_b028_88e6_8c72) by the 9
    // appended `pick_<knob>_p` per-factor propensity slots (missing here: the synthetic ledger
    // logs no per-factor propensity and no joint propensity of 1): with them dropped every old
    // pin still holds. Then from (1533, 0x7967_0e3b_7a18_bb96) by the empirical-Bayes heuristic
    // (`meta::fit_prior`, replacing PRIOR_WEIGHT 4 / Beta(1, 3)): the target-only heuristic
    // slots (`heuristic_p_beat`, `heuristic_p_beats`, `heuristic_elo_gain`, `heuristic_margin`)
    // carry new values (the model input columns are the same fields as before). They sit in
    // every event, so each pin below moved with them (its old value is the one named in this
    // chain); what each drop recovers is unchanged. Then from (1533, 0xdbf1_124b_22c7_22b1) by
    // the appended `pick_act_teacher` choice and `pick_act_teacher_p` slots
    // (ACT_TEACHER_SLOTS): with them dropped every old pin still holds. Then by #64: `margin`
    // and `heuristic_margin` are Elo points on the row's anchor, not raw score differences.
    // Those slots sit in every event (not at the tail), so every pin below moved: from
    // (1533, 0xddcc_8fc2_7c00_2fff), (1533, 0xdbf1_124b_22c7_22b1), (1533, 0x7e01_7290_4a60_49cf),
    // (1413, 0xa5cd_02b3_bce4_226d), (1413, 0xa4e5_648e_cc4a_90a9 / 0x9d97_f2c7_2fb1_93bd /
    // 0x7b01_af78_6535_40f9), (1293, 0x7ded_bc9e_5def_1705) and (267, 0x2bac_4298_935e_7ce9),
    // in order. What each drop recovers is unchanged. Then by removing `next` (the hand-derived
    // change from the model's previous run, 5 category slots after `propensity`, not at the
    // tail), so every pin below moved: from (1533, 0xded8_4fa8_a948_e3c0),
    // (1533, 0x5375_80dc_2ff6_5342), (1533, 0x1195_56c4_2c73_ed30), (1413, 0x3f86_499f_458b_9308),
    // (1413, 0x715c_ee6c_e9b1_2242 / 0xedd8_40a9_c69d_2fd0 / 0x44de_087d_d777_7bba),
    // (1293, 0x42b1_e7bc_b497_c0be) and (267, 0xe838_fd90_ac96_0e2a), in order. What each drop
    // recovers is unchanged.
    let pin = |ev: &[Run], drop: usize| {
        ev.iter().fold(FNV, |h, e| {
            let mut s = vec![0f32; Run::OBS_DIM];
            e.encode(&mut s);
            let tail = [e.entity(), e.ts_ms().cast_unsigned(), u64::from(e.kind())];
            let s = &s[..Run::OBS_DIM - drop];
            fnv_bits(h, s.iter().map(|x| u64::from(x.to_bits())).chain(tail))
        })
    };
    // Re-pinned after retiring `heuristic_p_beat` / `heuristic_elo_gain` (kept `None`).
    assert_eq!((ev.len(), pin(&ev, 0)), (1533, 6_853_962_104_701_341_436));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Each run's `(RunStarted, events up to its verdict)` per model, from a stream.
/// Each event's label from head `head`: the per-entity label streams of [`watt::labels`] back
/// in `ev` order.
fn aligned(labels: &[(u64, Vec<HeadLabels>)], ev: &[Run], head: usize) -> Vec<Option<f32>> {
    let mut next: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    ev.iter()
        .map(|e| {
            let id = watt::Event::entity(e);
            let (_, heads) = labels.iter().find(|(x, _)| *x == id).unwrap();
            let HeadLabels::Outcome(l) = &heads[head] else {
                panic!("outcome head")
            };
            let i = next.entry(id).or_insert(0);
            *i += 1;
            l[*i - 1]
        })
        .collect()
}

fn run_spans(ev: &[Run]) -> Vec<(&Run, Vec<&Run>, &Run)> {
    let mut open: Vec<(&str, &Run, Vec<&Run>)> = Vec::new();
    let mut out = Vec::new();
    for e in ev {
        match e.kind {
            Kind::RunStarted => open.push((e.entity.as_str(), e, Vec::new())),
            Kind::RunProposed | Kind::Beat | Kind::RunEnded => {}
            k => {
                let i = open.iter().position(|o| o.0 == e.entity).unwrap();
                if k == Kind::EpochEnd {
                    open[i].2.push(e);
                } else {
                    let (_, s, epochs) = open.remove(i);
                    out.push((s, epochs, e));
                }
            }
        }
    }
    assert!(open.is_empty());
    out
}

/// One `EpochEnd` per curve point of each run, in epoch order, strictly between the run's
/// `RunStarted` and its verdict (and so before its `Beat`); runs without a curve (failed) emit
/// none; the curve fields are only on `EpochEnd`s and they carry no label field.
#[test]
fn epoch_ends_are_each_runs_curve_strictly_inside_it() {
    let rows = synthetic();
    let ev = runs(&rows);
    let (mut with, mut without, mut walled) = (0, 0, 0);
    for (s, epochs, done) in run_spans(&ev) {
        let row = rows
            .iter()
            .find(|r| r.ts_ms == s.ts_ms + 1 && format!("{}/{}", r.project, r.model) == s.model)
            .unwrap();
        let want: Vec<(Option<u32>, Option<f64>, Option<f64>)> = row
            .curve
            .iter()
            .map(|p| (Some(p.epoch), Some(p.train_loss), p.val_metric))
            .collect();
        let got: Vec<_> = epochs
            .iter()
            .map(|e| (e.epoch, e.train_loss, e.val_metric))
            .collect();
        assert_eq!(got, want, "{}", s.ts_ms);
        let mut ts = vec![s.ts_ms];
        ts.extend(epochs.iter().map(|e| e.ts_ms));
        ts.push(done.ts_ms);
        assert!(
            ts.windows(2).all(|w| w[0] < w[1]),
            "strictly inside: {ts:?}"
        );
        for e in &epochs {
            assert_eq!((e.margin, e.score, e.elo_delta), (None, None, None));
            // The config and the heuristic: what the decision point knew.
            assert_eq!(
                (e.hidden, e.heuristic_p_beats),
                (s.hidden, s.heuristic_p_beats)
            );
        }
        if epochs.is_empty() {
            assert_eq!(done.kind, Kind::RunFailed);
            without += 1;
        } else {
            with += 1;
            walled += usize::from(epochs[0].wall_ms.is_some());
        }
        assert!([s, done].iter().all(|e| e.epoch.is_none()
            && e.train_loss.is_none()
            && e.val_metric.is_none()
            && e.wall_ms.is_none()));
    }
    assert!(
        with > 0 && without > 0,
        "{with} with a curve, {without} without"
    );
    assert!(
        walled > 0 && walled < with,
        "wall-time and epoch-index placement"
    );
    // Tape size: O(epochs) per run.
    assert!(rows
        .iter()
        .all(|r| r.curve.len() <= watt_rl_sdk::wire::MAX_CURVE_POINTS));
}

/// A job's rows (one per capability) share one curve: emitted once, a repeated epoch once; a
/// packed job's candidates each emit their own curve inside their own run, though they share
/// their rows' timestamp; wall times place epochs by their share of the run's span.
#[test]
fn a_jobs_curve_is_emitted_once_per_run() {
    use watt_rl_sdk::wire::{CurvePoint, LedgerKind, Verdict};
    let point = |epoch: u32, loss: f64, wall: Option<f64>| CurvePoint {
        epoch,
        train_loss: loss,
        val_metric: Some(1.0 - loss),
        wall_secs: wall,
    };
    let row = |job: &str, cap: &str, t: i64, loss: f64| {
        let mut r = LedgerRow::new(LedgerKind::Experiment, "p", "M", cap);
        (r.ts_ms, r.job_id, r.verdict) = (t, Some(job.to_string()), Some(Verdict::Held));
        r.curve = (1..=3)
            .map(|e| point(e, loss / f64::from(e), None))
            .collect();
        r
    };
    let mut b = row("j0", "b", 1_000, 0.9);
    b.curve.insert(1, point(1, 0.0, None)); // a repeated epoch
    let mut walled = row("j1", "a", 10_000, 0.6);
    walled.curve = vec![point(1, 0.6, Some(1.0)), point(2, 0.5, Some(9.0))];
    let mut x = row("packed", "a", 20_000, 0.8);
    x.candidate = Some("x".into());
    let mut y = row("packed", "a", 20_000, 0.4);
    y.candidate = Some("y".into());
    let mut bare = row("j3", "a", 30_000, 0.5);
    bare.curve.clear();
    // `walled` lands 2 s after its first row (a second capability): the span to share.
    let mut walled_b = row("j1", "b", 12_000, 0.6);
    walled_b.curve = walled.curve.clone();
    let rows = vec![row("j0", "a", 1_000, 0.9), b, walled, walled_b, x, y, bare];
    let ev = runs(&rows);
    let spans = run_spans(&ev);
    let losses: Vec<Vec<f64>> = spans
        .iter()
        .map(|(_, e, _)| e.iter().map(|e| e.train_loss.unwrap()).collect())
        .collect();
    assert_eq!(
        losses,
        [
            vec![0.9, 0.45, 0.3],
            vec![0.6, 0.5],
            vec![0.8, 0.4, 0.8 / 3.0],
            vec![0.4, 0.2, 0.4 / 3.0],
            vec![]
        ]
    );
    for (s, epochs, done) in &spans {
        assert!(epochs
            .iter()
            .all(|e| s.ts_ms < e.ts_ms && e.ts_ms < done.ts_ms));
    }
    // Wall shares of the 2001 ms span (9_999 → 12_000): 1/9 and 9/9 (clamped inside).
    let walled_ts: Vec<i64> = spans[1].1.iter().map(|e| e.ts_ms).collect();
    assert_eq!(walled_ts, [9_999 + 222, 11_999]);
    assert_eq!(spans[1].2.ts_ms, 12_000);
    // Both candidates start before either one's epochs (decided at once); each verdict moves
    // past the rows to make room for its epochs, and the two runs interleave in time.
    let packed: Vec<(Kind, i64)> = ev
        .iter()
        .filter(|e| (19_999..=20_010).contains(&e.ts_ms))
        .map(|e| (e.kind, e.ts_ms))
        .collect();
    use Kind::{EpochEnd as E, Held, RunEnded, RunProposed as P, RunStarted as S};
    assert_eq!(
        packed,
        [
            (P, 19_999),
            (S, 19_999),
            (P, 19_999),
            (S, 19_999),
            (E, 20_000),
            (E, 20_000),
            (E, 20_001),
            (E, 20_001),
            (E, 20_002),
            (E, 20_002),
            (Held, 20_003),
            (RunEnded, 20_003),
            (Held, 20_003),
            (RunEnded, 20_003)
        ]
    );
}

/// Leak safety: a run's own curve comes after its decision point. Every event up to and
/// including a run's `RunStarted` (timestamps included: the Mind reads `dt`) is the same
/// whatever its curve is, so `next_config` and every head at that `RunStarted` never see it;
/// past runs' curves are earlier events of the model's stream.
#[test]
fn a_runs_curve_is_never_seen_at_its_own_decision() {
    let rows = synthetic();
    let ev = runs(&rows);
    let mid = ev
        .iter()
        .filter(|e| e.kind == Kind::RunStarted)
        .nth(60)
        .unwrap()
        .clone();
    let own = |r: &LedgerRow| r.ts_ms == mid.ts_ms + 1;
    assert!(rows.iter().any(|r| own(r) && !r.curve.is_empty()));
    let at = |ev: &[Run]| {
        ev.iter()
            .position(|e| e.kind == Kind::RunStarted && e.ts_ms == mid.ts_ms)
            .unwrap()
    };
    let prefix = |ev: &[Run]| -> Vec<String> {
        ev[..=at(ev)]
            .iter()
            .filter(|e| e.model == mid.model)
            .map(|e| format!("{e:?}"))
            .collect()
    };
    for perturb in [
        |r: &mut LedgerRow| r.curve.clear(),
        |r: &mut LedgerRow| r.curve.truncate(2),
        |r: &mut LedgerRow| {
            for p in &mut r.curve {
                p.train_loss *= 10.0;
                p.val_metric = Some(0.0);
                p.wall_secs = Some(1e6);
            }
        },
    ] {
        let mut changed = rows.clone();
        changed.iter_mut().filter(|r| own(r)).for_each(perturb);
        let other = runs(&changed);
        assert_eq!(prefix(&other), prefix(&ev));
        assert_ne!(
            format!("{:?}", &other[at(&other)..]),
            format!("{:?}", &ev[at(&ev)..])
        );
    }
    // Stream positions: every model's EpochEnds sit after their own RunStarted, and the
    // decision point's history holds the earlier runs' curves.
    let i = at(&ev);
    let seen = ev[..i]
        .iter()
        .filter(|e| e.model == mid.model && e.kind == Kind::EpochEnd)
        .count();
    assert!(seen > 0, "past runs' curves are history");
    for (s, epochs, _) in run_spans(&ev) {
        let pos = |x: &Run| ev.iter().position(|e| std::ptr::eq(e, x)).unwrap();
        assert!(epochs.iter().all(|e| pos(e) > pos(s)));
    }
}

/// The watt-meta heads (`crates/watt-meta`), over these events.
fn meta_like(runs: &[Run]) -> Project<&[Run]> {
    use PickArch::{Auto, DeltaNet, MinGru};
    let until = |v: watt::Outcome| v.until(Kind::RunEnded);
    Project::new("meta-like", "Meta")
        .events(runs)
        .outcome(
            "beats_incumbent",
            occurs(Kind::Beat)
                .until(Kind::RunEnded)
                .at(Kind::RunStarted)
                .live("heuristic_p_beats"),
        )
        .outcome(
            "beats_incumbent_in_flight",
            occurs(Kind::Beat)
                .until(Kind::RunEnded)
                .at(Kind::EpochEnd)
                .live("heuristic_p_beats"),
        )
        .outcome(
            "margin",
            until(value("margin").sum())
                .at(Kind::RunStarted)
                .live("heuristic_margin"),
        )
        .act(
            "next_config",
            Kind::RunStarted,
            "pick_arch",
            &[MinGru, DeltaNet, Auto],
            value("elo_per_gpu_min").sum().until(Kind::RunEnded),
        )
        .propensity("propensity")
        .latency(ms(1000))
}

/// The synthetic ledger plus packed jobs, live-shaped: on every 5th day (not failed) Alpha and
/// Gamma run a 3-candidate job instead (`c0` = the day's row, `c1` a bigger config that beats
/// the incumbent and holds, `c2` a smaller one that loses with a shorter curve): one job id and
/// timestamp, distinct configs, verdicts, margins and curves. Beta stays unpacked.
fn packed_synthetic() -> Vec<LedgerRow> {
    use watt_rl_sdk::schema::TrainJobSpec;
    use watt_rl_sdk::wire::Verdict;
    let mut rows = synthetic();
    let packed = |r: &LedgerRow| {
        r.model != "Beta"
            && r.generation.is_some_and(|d| d % 5 == 2)
            && r.verdict != Some(Verdict::Failed)
    };
    let mut extra = Vec::new();
    for r in rows.iter_mut().filter(|r| packed(r)) {
        r.candidate = Some("c0".into());
        for (k, hidden, score, verdict) in
            [(1, 2, 0.74, Verdict::Held), (2, 0, 0.62, Verdict::Rejected)]
        {
            let mut c = r.clone();
            c.candidate = Some(format!("c{k}"));
            (c.score, c.verdict) = (Some(score), Some(verdict));
            let mut job = TrainJobSpec::from_json(r.job_spec.as_deref().unwrap()).unwrap();
            if let Some(w) = job.wt02.as_mut() {
                w.hidden = w
                    .hidden
                    .map(|h| if hidden == 0 { h / 2 } else { h * hidden });
            }
            c.job_spec = Some(job.to_json());
            for p in &mut c.curve {
                p.val_metric = p.val_metric.map(|v| v + score - 0.7);
                p.train_loss *= f64::from(k);
            }
            if k == 2 {
                c.curve.truncate(3);
            }
            extra.push(c);
        }
    }
    rows.extend(extra);
    rows
}

/// One decision point per job: on the packed fixture every candidate's `RunProposed` and
/// `RunStarted` (in that order, per candidate) precede every sibling's `EpochEnd`, verdict and
/// `Beat` (in each model's stream, which is the group stream); each candidate is its own entity
/// `<model>#<candidate>` with the model as group.
#[test]
fn a_packed_jobs_decision_points_precede_every_siblings_outcome() {
    let ev = runs(&packed_synthetic());
    let mut jobs = 0;
    for model in ["p-a/Alpha", "p-c/Gamma"] {
        let stream: Vec<&Run> = ev.iter().filter(|e| e.model == model).collect();
        assert!(stream.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms));
        // Runs of one job: consecutive decision points at one timestamp.
        let decision = |e: &&Run| matches!(e.kind, Kind::RunProposed | Kind::RunStarted);
        let mut i = 0;
        while i < stream.len() {
            let n = stream[i..]
                .iter()
                .take_while(|e| decision(e) && e.ts_ms == stream[i].ts_ms)
                .count()
                .max(1);
            if n > 2 {
                jobs += 1;
                let kinds: Vec<Kind> = stream[i..i + n].iter().map(|e| e.kind).collect();
                use Kind::{RunProposed as P, RunStarted as S};
                assert_eq!(kinds, [P, S, P, S, P, S]);
                let mine: Vec<&str> = stream[i..i + n]
                    .iter()
                    .step_by(2)
                    .map(|e| e.entity.as_str())
                    .collect();
                assert_eq!(mine, ["#c0", "#c1", "#c2"].map(|c| format!("{model}{c}")));
                assert!(stream[i..i + n]
                    .chunks(2)
                    .all(|w| w[0].entity == w[1].entity));
                // The job's completions follow, before the model's next decision point.
                let rest = &stream[i + n..];
                let done = rest.iter().position(decision).unwrap_or(rest.len());
                let outcomes = &rest[..done];
                assert!(outcomes.iter().all(|e| mine.contains(&e.entity.as_str())));
                // c1 always beats (c0 when the day promoted), c2 never.
                let beat = |e: &&&Run| e.kind == Kind::Beat;
                assert!(outcomes.iter().filter(beat).any(|e| e.entity == mine[1]));
                assert!(!outcomes.iter().filter(beat).any(|e| e.entity == mine[2]));
            }
            i += n;
        }
    }
    assert_eq!(jobs, 14, "packed jobs");
}

/// Dagny's leak test. Perturbing a sibling's verdict, margin (its score) or curve leaves
/// candidate B's state at its decision point bit-identical: every event up to and including
/// B's `RunStarted`, in B's entity stream and in its group's (the model's) stream, and every
/// head and act output of a `memory = hier` Mind (group tier on) stepped through the tape up
/// to it; later events do change.
#[test]
fn a_siblings_outcome_never_reaches_a_candidates_decision() {
    use watt_rl_sdk::mind::{synthetic_champion, Mind};
    use watt_rl_sdk::schema::export as key;
    use watt_rl_sdk::wire::Verdict;
    let rows = packed_synthetic();
    let ev = runs(&rows);
    let dir = tmp("leak");
    let (spec, _) = meta_like(&ev).build_local(&dir).unwrap();
    let hier = [(key::MEMORY.to_string(), key::MEMORY_HIER.to_string())];
    let champion = synthetic_champion(&spec, &hier);
    // B: the last candidate of Alpha's third packed job; its siblings: c0 and c1.
    let b = ev
        .iter()
        .filter(|e| e.kind == Kind::RunStarted && e.entity == "p-a/Alpha#c2")
        .nth(2)
        .unwrap()
        .clone();
    let sibling = |r: &LedgerRow| {
        r.ts_ms == b.ts_ms + 1 && r.model == "Alpha" && r.candidate.as_deref() != Some("c2")
    };
    assert_eq!(rows.iter().filter(|r| sibling(r)).count(), 2);
    let at = |ev: &[Run]| {
        ev.iter()
            .position(|e| e.entity == b.entity && e.kind == Kind::RunStarted && e.ts_ms == b.ts_ms)
            .unwrap()
    };
    let prefix = |ev: &[Run], keep: &dyn Fn(&Run) -> bool| -> Vec<String> {
        ev[..=at(ev)]
            .iter()
            .filter(|e| keep(e))
            .map(|e| format!("{e:?}"))
            .collect()
    };
    let own = |e: &Run| e.entity == b.entity;
    let group = |e: &Run| e.model == b.model;
    // B's entity's next decision point (the next packed job's c2).
    let next = |ev: &[Run]| {
        let i = at(ev);
        i + 1
            + ev[i + 1..]
                .iter()
                .position(|e| own(e) && e.kind == Kind::RunStarted)
                .unwrap()
    };
    // Every head and act output for B at event `upto` (its decision point), the tape replayed
    // in tape order.
    let state_at = |ev: &[Run], upto: usize| -> Vec<u32> {
        let mind = Mind::new(&spec, &spec, &champion, 1024).unwrap();
        let mut tape: Vec<&Run> = ev[..=upto].iter().collect();
        tape.sort_by_key(|e| e.ts_ms);
        for e in tape {
            mind.observe(e).unwrap();
        }
        let id = watt::Event::entity(&b);
        let mut out: Vec<u32> = ["beats_incumbent", "beats_incumbent_in_flight", "margin"]
            .iter()
            .map(|h| mind.p(mind.head(h).unwrap(), id).unwrap().to_bits())
            .collect();
        let mut q = [0.0f32; 5];
        mind.choose(mind.act("next_config").unwrap(), id, &mut q)
            .unwrap();
        out.extend(q.map(f32::to_bits));
        out
    };
    let state = |ev: &[Run]| state_at(ev, at(ev));
    let base = (prefix(&ev, &own), prefix(&ev, &group), state(&ev));
    assert!(base.0.len() > 1, "B's entity has history");
    let perturbations: [fn(&mut LedgerRow); 4] = [
        |r| r.verdict = Some(Verdict::Promoted),
        |r| r.score = Some(0.99),
        |r| r.curve.truncate(1),
        |r| {
            for p in &mut r.curve {
                (p.train_loss, p.val_metric, p.wall_secs) = (9.0, Some(0.0), Some(1e6));
            }
        },
    ];
    let mut seen = 0;
    for perturb in perturbations {
        let mut changed = rows.clone();
        changed.iter_mut().filter(|r| sibling(r)).for_each(perturb);
        let other = runs(&changed);
        assert_eq!(prefix(&other, &own), base.0);
        assert_eq!(prefix(&other, &group), base.1);
        assert_eq!(state(&other), base.2);
        // Teeth: B's entity's next decision does see the siblings' outcomes, only through
        // the group tier (they are other entities' events). This champion's tier input is
        // the model input alone (no stream one-hot), so a verdict kind or a target field is
        // invisible to it; a curve or an extra `Beat` event is not.
        seen += usize::from(state_at(&other, next(&other)) != state_at(&ev, next(&ev)));
        assert_ne!(
            format!("{:?}", &other[at(&other)..]),
            format!("{:?}", &ev[at(&ev)..]),
            "the perturbation shows up after B's decision"
        );
    }
    assert!(seen >= 2, "the group tier carries siblings' curves: {seen}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Per-candidate labels are the per-run labels the serialized stream gave (one window per
/// run, holding only its own events): on the packed fixture every labelled decision point's
/// `beats_incumbent` is whether its own run beat, its `margin` its own verdict's margin (0 when
/// failed), every `EpochEnd` carries its own run's beat, and `next_config`'s reward is its own
/// run's Elo per GPU-minute. Every finished run is labelled (its window closes at its own
/// `RunEnded`), a model's and a candidate's last run included.
#[test]
fn per_candidate_labels_are_their_own_runs() {
    per_candidate_labels(&packed_synthetic(), 0, "per_candidate_labels");
}

/// The same with candidate names that never recur (each packed job's own `c<k>-d<day>`): each
/// candidate entity has exactly one run, and every one of them is labelled.
#[test]
fn non_recurring_candidates_are_labelled() {
    let mut rows = packed_synthetic();
    for r in &mut rows {
        if let Some(c) = r.candidate.take() {
            r.candidate = Some(format!("{c}-d{}", r.generation.unwrap()));
        }
    }
    per_candidate_labels(&rows, 0, "non_recurring_labels");
}

/// The per-run label checks over `rows`' stream; `open` runs (no `RunEnded`) unlabelled.
fn per_candidate_labels(rows: &[LedgerRow], want_open: usize, name: &str) {
    let ev = runs(rows);
    let dir = tmp(name);
    let (spec, tape) = meta_like(&ev).build_local(&dir).unwrap();
    let labels = watt::labels(&spec, &ev, tape.last_ts_ms).unwrap();
    let [beats, flight, margin] = [0, 1, 2].map(|h| aligned(&labels, &ev, h));
    let act: Vec<Option<f32>> = {
        let mut next: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
        ev.iter()
            .map(|e| {
                let id = watt::Event::entity(e);
                let (_, heads) = labels.iter().find(|(x, _)| *x == id).unwrap();
                let HeadLabels::Act(l) = &heads[3] else {
                    panic!("act head")
                };
                let i = next.entry(id).or_insert(0);
                *i += 1;
                l[*i - 1].as_ref().map(|a| a.reward)
            })
            .collect()
    };
    let (mut labelled, mut open, mut rewarded) = (0, 0, 0);
    for (s, epochs, done) in run_spans(&ev) {
        let pos = |x: &Run| ev.iter().position(|e| std::ptr::eq(e, x)).unwrap();
        let i = pos(s);
        let closed = ev[pos(done)..]
            .iter()
            .any(|e| e.entity == s.entity && e.kind == Kind::RunEnded);
        let beat = ev[pos(done)..]
            .iter()
            .take_while(|e| e.entity != s.entity || e.kind != Kind::RunEnded)
            .any(|e| e.entity == s.entity && e.kind == Kind::Beat);
        let b = Some(f32::from(u8::from(beat)));
        if !closed {
            open += 1;
            assert_eq!(margin[i], None);
            continue;
        }
        labelled += 1;
        assert_eq!(beats[i], b);
        // (The encoded slot rounds to f32, relative to the margin's size: Elo points, #64,
        // -35.017341.. reads back as -35.017345.)
        let m = done.margin.unwrap_or(0.0);
        assert!(
            (f64::from(margin[i].unwrap()) - m).abs() < 1e-6 * m.abs().max(1.0),
            "{:?} vs {m}",
            margin[i]
        );
        assert!(epochs.iter().all(|e| flight[pos(e)] == b));
        // (The act labels only decisions with a logged choice.)
        if let Some(a) = act[i] {
            let r = done.elo_per_gpu_min.unwrap_or(0.0);
            assert!(
                (f64::from(a) - r).abs() < 1e-4 * r.abs().max(1.0),
                "{a} vs {r}"
            );
            rewarded += 1;
        }
    }
    assert!(rewarded > 20, "{rewarded}");
    println!("{labelled} labelled runs, {open} open");
    assert!(labelled > 100, "{labelled}");
    assert_eq!(open, want_open);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The label count at `RunStarted` before `RunEnded`: the same heads closing at the entity's
/// next `RunStarted` (on the same stream; `RunEnded` carries no value, so only the closing
/// event differs).
fn meta_like_next_start(runs: &[Run]) -> Project<&[Run]> {
    Project::new("meta-like", "Meta")
        .events(runs)
        .outcome(
            "margin",
            value("margin")
                .sum()
                .until(Kind::RunStarted)
                .at(Kind::RunStarted)
                .live("heuristic_margin"),
        )
        .latency(ms(1000))
}

/// On the live-shaped packed fixture `RunEnded` labels exactly the runs the next-`RunStarted`
/// window left open (each model's last unpacked run, 3, and Alpha's and Gamma's last packed
/// job's 3 candidates each: no later packed job of theirs), and moves no label it already had.
#[test]
fn run_ended_labels_exactly_the_previously_open_runs() {
    let ev = runs(&packed_synthetic());
    let dir = tmp("run_ended_counts");
    let (spec, tape) = meta_like(&ev).build_local(&dir).unwrap();
    let (old, _) = meta_like_next_start(&ev)
        .build_local(&dir.join("old"))
        .unwrap();
    let now = aligned(&watt::labels(&spec, &ev, tape.last_ts_ms).unwrap(), &ev, 2);
    let was = aligned(&watt::labels(&old, &ev, tape.last_ts_ms).unwrap(), &ev, 0);
    let runs_n = ev.iter().filter(|e| e.kind == Kind::RunStarted).count();
    let (before, after) = (was.iter().flatten().count(), now.iter().flatten().count());
    println!("margin-labelled runs: {before} before, {after} after, of {runs_n}");
    assert_eq!(after, runs_n, "every finished run is labelled");
    assert_eq!(after - before, 3 + 2 * 3);
    for (n, w) in now.iter().zip(&was) {
        if w.is_some() {
            assert_eq!(n, w, "a label the old window had is unchanged");
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A run whose verdict is not in yet (its stream cut before its `RunEnded`: in progress) is
/// unlabelled by every head (censored), and no other run's label moves.
#[test]
fn an_in_progress_run_stays_unlabelled() {
    let full = runs(&packed_synthetic());
    // In progress: Alpha's last packed job's c1, cut after its first `EpochEnd`.
    let target = "p-a/Alpha#c1";
    let start = full
        .iter()
        .rposition(|e| e.entity == target && e.kind == Kind::RunStarted)
        .unwrap();
    let cut = start
        + full[start..]
            .iter()
            .position(|e| e.entity == target && e.kind == Kind::EpochEnd)
            .unwrap();
    let ev: Vec<Run> = full
        .iter()
        .enumerate()
        .filter(|(i, e)| *i <= cut || e.entity != target)
        .map(|(_, e)| e.clone())
        .collect();
    assert!(!ev[cut + 1..].iter().any(|e| e.entity == target));
    let dir = tmp("in_progress");
    let (spec, tape) = meta_like(&ev).build_local(&dir).unwrap();
    let labels = watt::labels(&spec, &ev, tape.last_ts_ms).unwrap();
    let [beats, flight, margin] = [0, 1, 2].map(|h| aligned(&labels, &ev, h));
    // Its decision point and its in-flight epoch: no label (no `Beat` yet, so `occurs` is
    // undecided, and a sum needs the closed window).
    assert_eq!(
        (beats[start], margin[start], flight[cut]),
        (None, None, None)
    );
    // Every other run is still fully labelled.
    let others = (0..ev.len())
        .filter(|&i| ev[i].kind == Kind::RunStarted && i != start)
        .count();
    assert_eq!(margin.iter().flatten().count(), others);
    assert_eq!(beats.iter().flatten().count(), others);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The shadow ranker on a packed history (the model's last job packed): it replays the history
/// in the stream's layout (each run its entity, the model their group) and scores candidates
/// as the next decision of the last job's first candidate, group tier on.
#[test]
fn meta_scores_read_a_packed_history() {
    use watt_rl_sdk::schema::export as key;
    let mut rows = packed_synthetic();
    let last = rows
        .iter()
        .filter(|r| r.model == "Alpha" && r.candidate.is_some())
        .map(|r| r.ts_ms)
        .max()
        .unwrap();
    rows.retain(|r| r.ts_ms <= last);
    let ev = runs(&rows);
    let dir = tmp("packed_scores");
    let (spec, _) = meta_like(&ev).build_local(&dir).unwrap();
    let hier = [(key::MEMORY.to_string(), key::MEMORY_HIER.to_string())];
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &hier);
    let candidates = grid();
    let alpha = "p-a/Alpha";
    let s = watt::ledger::meta_scores(&spec, &spec, &champion, &rows, alpha, &candidates).unwrap();
    assert!(s.iter().all(|v| v.is_finite()), "{s:?}");
    assert!(s.iter().any(|v| *v != s[0]), "{s:?}");
    let f = watt::ledger::ranker(&spec, &spec, &champion, &rows, alpha).unwrap();
    assert_eq!(f(&candidates), s);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The run context: raw identifiers from the job's rows reach every event of the run as the
/// `text` embedding (a hashed code per identifier, no embedder call) and `dataset_span_ms` as
/// a slot. Identical identifiers encode identically, a changed `trainer_build` or
/// `spec_version` changes exactly its block at the next `RunStarted`, absent ones encode as
/// missing (`0`), and the rest of the stream is what it was without them.
#[test]
fn run_context_is_a_hashed_text_embedding() {
    use watt::Event as _;
    use watt_rl_sdk::meta_rank::{
        context_embedding, records, CONTEXT_BLOCK, CONTEXT_DIM, CONTEXT_KEYS, CONTEXT_SCALE,
    };
    // The code itself: deterministic, trimmed, one block per key, absent / empty = 0.
    let ids = [
        Some("aspen-005"),
        Some("cuda RTX 4090"),
        Some("836b1d2c503b895c"),
        Some("b1"),
        Some("watt_fleet_sim@1a2b3c4"),
    ];
    let e = context_embedding(ids);
    assert_eq!(e.len(), CONTEXT_DIM);
    assert_eq!(e, context_embedding(ids));
    assert!(e.iter().all(|q| q.abs() == 127));
    let mut padded = ids;
    padded[0] = Some(" aspen-005 ");
    assert_eq!(context_embedding(padded), e);
    assert!(context_embedding([None; 5]).iter().all(|q| *q == 0));
    let mut empty = ids;
    empty[1] = Some("");
    let blank = context_embedding(empty);
    assert!(blank[CONTEXT_BLOCK..2 * CONTEXT_BLOCK]
        .iter()
        .all(|q| *q == 0));
    assert_eq!(blank[..CONTEXT_BLOCK], e[..CONTEXT_BLOCK]);
    // The same value under another key is another code (the key is hashed in).
    let mut swapped = [None; 5];
    swapped[1] = ids[0];
    assert_ne!(
        context_embedding(swapped)[CONTEXT_BLOCK..2 * CONTEXT_BLOCK],
        e[..CONTEXT_BLOCK]
    );
    let block = |v: &[i8], key: &str| {
        let k = CONTEXT_KEYS.iter().position(|x| *x == key).unwrap();
        v[k * CONTEXT_BLOCK..(k + 1) * CONTEXT_BLOCK].to_vec()
    };

    // Alpha: full context, trainer build `b1` then `b2` from day 20. Beta: its spec version
    // changes at day 10. Gamma: none (old history).
    let base = synthetic();
    let mut rows = base.clone();
    for r in &mut rows {
        let day = r.generation.unwrap();
        match r.model.as_str() {
            "Alpha" => {
                r.node = Some("aspen-005".into());
                r.device = Some("cuda RTX 4090".into());
                r.spec_version = Some("s1".into());
                r.trainer_build = Some(if day < 20 { "b1" } else { "b2" }.into());
                r.simulator = Some("watt_fleet_sim@1a2b3c4".into());
                r.dataset_span_ms = Some(30 * 86_400_000);
            }
            "Beta" => r.spec_version = Some(if day < 10 { "s1" } else { "s2" }.into()),
            _ => {}
        }
    }
    // The wire: omitted when unset, round-trips when set.
    assert!(!base[0].to_json().contains("\"node\""));
    let alpha = rows.iter().find(|r| r.model == "Alpha").unwrap();
    let back = parse_ledger_rows(&ledger_json(std::slice::from_ref(alpha))).unwrap();
    assert_eq!(back[0], *alpha);
    assert_eq!(back[0].dataset_span_ms, Some(30 * 86_400_000));

    let (before, ev) = (runs(&base), runs(&rows));
    assert_eq!(before.len(), ev.len());
    // The `dataset_span_ms` slot: before the appended `sim` bool, `pick_*` choice,
    // `pick_*_p` propensity and act-teacher slots.
    const SPAN: usize = Run::OBS_DIM - 2 - PICK_SLOTS - PICK_P_SLOTS - ACT_TEACHER_SLOTS;
    let slot = |e: &Run| {
        let mut s = vec![0f32; Run::OBS_DIM];
        e.encode(&mut s);
        s
    };
    for (a, b) in before.iter().zip(&ev) {
        // Absent context is missing: a zero code, no span.
        assert_eq!(a.context, (CONTEXT_SCALE, vec![0; CONTEXT_DIM]));
        assert_eq!(a.dataset_span_ms, None);
        // Everything but the context is what it was.
        assert_eq!(
            (a.entity.as_str(), a.ts_ms, a.kind),
            (b.entity.as_str(), b.ts_ms, b.kind)
        );
        let (sa, sb) = (slot(a), slot(b));
        let span = SPAN;
        assert_eq!(sa[..span], sb[..span]);
        assert_eq!(sa[span + 1..], sb[span + 1..]);
        match b.model.as_str() {
            "p-a/Alpha" => {
                assert_eq!(b.dataset_span_ms, Some(30 * 86_400_000));
                assert!(sb[span] > 0.0);
                assert_eq!(b.node.as_deref(), Some("aspen-005"));
                assert_eq!(b.text().unwrap().1.len(), CONTEXT_DIM);
            }
            "p-b/Beta" => {
                assert_eq!(sb[span], 0.0);
                // Only its spec_version block is set.
                let c = &b.context.1;
                assert!(block(c, "spec_version").iter().all(|q| *q != 0));
                assert!(block(c, "node").iter().all(|q| *q == 0));
            }
            _ => assert_eq!(b.context, a.context),
        }
    }
    // Per model, each RunStarted against the previous: the code changes exactly when (and
    // only in the block where) an identifier changed.
    let started = |m: &str| -> Vec<&Run> {
        ev.iter()
            .filter(|e| e.kind == Kind::RunStarted && e.model == m)
            .collect()
    };
    for (m, key, at) in [
        ("p-a/Alpha", "trainer_build", "b2"),
        ("p-b/Beta", "spec_version", "s2"),
    ] {
        let s = started(m);
        let mut changes = 0;
        for w in s.windows(2) {
            let (p, n) = (&w[0].context.1, &w[1].context.1);
            let changed = (w[0].trainer_build.as_deref(), w[0].spec_version.as_deref())
                != (w[1].trainer_build.as_deref(), w[1].spec_version.as_deref());
            assert_eq!(p != n, changed, "{m}");
            if changed {
                changes += 1;
                assert_ne!(block(p, key), block(n, key));
                for other in CONTEXT_KEYS.iter().filter(|k| **k != key) {
                    assert_eq!(block(p, other), block(n, other), "{m} {other}");
                }
                let now = if key == "trainer_build" {
                    w[1].trainer_build.as_deref()
                } else {
                    w[1].spec_version.as_deref()
                };
                assert_eq!(now, Some(at));
            }
        }
        assert_eq!(changes, 1, "{m}");
    }
    // Identical identifiers encode identically, across models too.
    let a0 = started("p-a/Alpha")[0];
    let b0 = started("p-b/Beta")[0];
    assert_eq!(
        block(&a0.context.1, "spec_version"),
        block(&b0.context.1, "spec_version")
    );
    // The spec's event encoding carries the same code as the derive.
    let dir = tmp("context");
    let (spec, tape) = per_run(&ev).build_local(&dir).unwrap();
    assert_eq!(spec.events.emb_dim as usize, CONTEXT_DIM);
    assert_eq!(tape.n_records(), ev.len() as u64);
    for (r, e) in records(&rows).iter().zip(&ev) {
        assert_eq!(r.event(&spec.events).unwrap().text(), e.text());
    }
    // One spec with or without context in the history (the text width is fixed).
    let (plain, _) = per_run(&before).build_local(&dir.join("plain")).unwrap();
    assert_eq!(plain.version_id(), spec.version_id());
    let _ = std::fs::remove_dir_all(&dir);
}
