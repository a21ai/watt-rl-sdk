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
            "beats_incumbent",
            occurs(Kind::Beat)
                .until(Kind::RunStarted)
                .at(Kind::RunStarted)
                .live("heuristic_p_beats"),
        )
        .outcome(
            "elo_gain",
            value("elo_delta")
                .sum()
                .until(Kind::RunStarted)
                .at(Kind::RunStarted)
                .live("heuristic_elo_gain"),
        )
        .act(
            "next_config",
            Kind::RunStarted,
            "next",
            &[Bigger, Smaller, SameMoreEpochs, MoeOn, SwaOff],
            value("elo_per_gpu_min").sum().until(Kind::RunStarted),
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
    use NextConfig::{Bigger, SameMoreEpochs, Smaller};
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
    assert_eq!(ev.len(), 2 * 120 + beats + epochs);
    assert!(ev.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms));
    // Each Beat right after its verdict, at the same timestamp, adding no Elo.
    for (i, e) in ev.iter().enumerate().filter(|(_, e)| e.kind == Kind::Beat) {
        assert_eq!((ev[i - 1].kind, ev[i - 1].ts_ms), (Kind::Promoted, e.ts_ms));
        assert_eq!((e.elo_delta, e.elo_per_gpu_min), (None, None));
    }
    let started: Vec<&Run> = ev.iter().filter(|e| e.kind == Kind::RunStarted).collect();
    assert_eq!(started.len(), 120);
    assert!(started.iter().all(|e| e.hidden.is_some() && e.lr.is_some()));
    for next in [Bigger, Smaller, SameMoreEpochs] {
        assert!(started.iter().any(|e| e.next == Some(next)), "{next:?}");
    }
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
        .filter(|e| !matches!(e.kind, Kind::RunStarted | Kind::Beat | Kind::EpochEnd))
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
        .filter(|(_, e)| !matches!(e.kind, Kind::RunStarted | Kind::Beat))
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
/// candidates are separate runs whose windows each keep their own verdict, though they share
/// their rows' timestamp.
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
        // Head `b` lands later and loses: the job holds no beat, but `a` promoted (+10).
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
    use Kind::{Beat, Held, Promoted, Rejected, RunFailed, RunStarted as S};
    assert_eq!(
        kinds,
        [
            S, Promoted, Beat, S, Promoted, S, Held, Beat, S, Held, Beat, S, Held, Beat, S,
            RunFailed, S, Rejected
        ]
    );
    // The completion is at the job's last row; the next candidate starts at its sibling's
    // verdict (not 1 ms before it), so the sibling's window keeps its verdict.
    let ts: Vec<i64> = ev.iter().map(|e| e.ts_ms - 1_000).collect();
    assert_eq!(
        ts,
        [-1, 0, 0, 9, 12, 19, 20, 20, 29, 30, 30, 30, 30, 30, 39, 40, 49, 50]
    );
    // elo_delta: the job's chained Elo, summed over its rows like `outcomes_from_rows`.
    let outcomes = outcomes_from_rows(&rows);
    for e in ev.iter().filter(|e| e.kind == Promoted) {
        let job = if e.ts_ms == 1_000 { "j0" } else { "j1" };
        let o = outcomes.iter().find(|o| o.run_id == job).unwrap();
        assert_eq!(e.elo_delta, Some(o.elo_delta), "{job}");
    }
    assert_eq!(ev[4].elo_delta, Some(10.0));
    assert_eq!((ev[4].score, ev[6].score), (Some(0.8), Some(0.75)));
    // Labels: per job (the spec of the same project over the synthetic ledger).
    let dir = tmp("per_job");
    let (spec, _) = per_run(&runs(&synthetic())).build_local(&dir).unwrap();
    let labels = watt::labels(&spec, &ev, ev[ev.len() - 1].ts_ms).unwrap();
    let [(_, heads)] = &labels[..] else {
        panic!("one model")
    };
    let at_started = |h: &HeadLabels| -> Vec<Option<f32>> {
        let HeadLabels::Outcome(l) = h else {
            panic!("outcome head")
        };
        kinds
            .iter()
            .zip(l)
            .filter(|(k, _)| **k == S)
            .map(|(_, l)| *l)
            .collect()
    };
    let last_open = None; // j5: no later run, no Beat: its window is still open.
    assert_eq!(
        at_started(&heads[0]),
        [
            Some(1.0),
            Some(0.0),
            Some(1.0),
            Some(1.0),
            Some(1.0),
            Some(0.0),
            last_open
        ]
    );
    // The encoded slot rounds 10 to 10.000001.
    let gain: Vec<Option<f32>> = at_started(&heads[1])
        .iter()
        .map(|g| g.map(|g| (g * 1e3).round() / 1e3))
        .collect();
    let zero = Some(0.0);
    assert_eq!(gain, [zero, Some(10.0), zero, zero, zero, zero, None]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn heuristic_fields_are_causal() {
    use watt_rl_sdk::planner::{
        expected_elo_gain, expected_label, outcomes_from_rows, p_label, rank_candidates,
        ExperimentOutcome,
    };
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
    assert!(a.iter().all(|e| e.heuristic_p_beat.is_some()
        && e.heuristic_p_beats.is_some()
        && e.heuristic_elo_gain.is_some()
        && e.heuristic_margin.is_some()));
    // The first run has no history: the heuristic's Beta(1, 3) prior, no expected gain or
    // margin.
    assert_eq!(a[0].heuristic_p_beat, Some(0.25));
    assert_eq!(a[0].heuristic_p_beats, Some(0.25));
    assert_eq!(a[0].heuristic_elo_gain, Some(0.0));
    assert_eq!(a[0].heuristic_margin, Some(0.0));
    // The beat baseline is not the promotion one: holding every promotion (same scores, so the
    // same beats) moves P(promotion) and leaves P(beat) alone.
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
    assert!(a
        .iter()
        .zip(&h)
        .any(|(x, y)| x.heuristic_p_beat != y.heuristic_p_beat));
    assert!(h.iter().any(|e| e.heuristic_p_beats > e.heuristic_p_beat));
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
    let s = rank_candidates(&history, std::slice::from_ref(&f))[0].clone();
    assert_eq!(mid.heuristic_p_beat, Some(s.p_beat));
    assert_eq!(
        mid.heuristic_elo_gain,
        Some(expected_elo_gain(&history, &f))
    );
    // P(beat): the same estimator over the same jobs, labelled by the Beat rule on the
    // earlier rows (every judged row's margin over the incumbent, else the baseline, > 0).
    let mut beat_jobs: Vec<(String, bool)> = Vec::new();
    // And each job's margin: the min over those rows.
    let mut margins: Vec<(String, f64)> = Vec::new();
    for r in &earlier {
        let sign = if r.direction == Some(Direction::LowerIsBetter) {
            -1.0
        } else {
            1.0
        };
        let Some(m) = r
            .score
            .zip(r.incumbent_score.or(r.baseline))
            .map(|(s, b)| sign * (s - b))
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
    // label), prior their mean.
    let margin_of = |o: &ExperimentOutcome| margins.iter().find(|(k, _)| *k == o.run_id);
    assert!(
        history.iter().any(|o| margin_of(o).is_none()),
        "failed jobs carry no margin"
    );
    let label = |o: &ExperimentOutcome| margin_of(o).map_or(0.0, |m| m.1);
    let prior = history.iter().map(label).sum::<f64>() / history.len() as f64;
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
    let at = o.iter().position(|e| e.ts_ms == mid.ts_ms).unwrap();
    assert_eq!(o[at].heuristic_margin, mid.heuristic_margin);
    let done = verdict_of(&o, mid);
    assert_eq!(o[done].margin.map(|m| (m * 1e6).round()), Some(290_000.0));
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
                (
                    x.heuristic_p_beat,
                    x.heuristic_p_beats,
                    x.heuristic_elo_gain,
                    x.heuristic_margin
                ),
                (
                    y.heuristic_p_beat,
                    y.heuristic_p_beats,
                    y.heuristic_elo_gain,
                    y.heuristic_margin
                ),
                "no peeking at later rows (run at {})",
                x.ts_ms
            );
            same += 1;
        } else if x.heuristic_p_beat != y.heuristic_p_beat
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
    use watt_rl_sdk::wire::Verdict;
    let check = |ev: &[Run]| {
        for (i, e) in ev.iter().enumerate() {
            let beat_next = ev.get(i + 1).is_some_and(|n| n.kind == Kind::Beat);
            match e.kind {
                Kind::RunStarted | Kind::Beat | Kind::EpochEnd => {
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
    // A two-capability job that wins one head (+0.03) and loses the other (-0.02): no `Beat`,
    // margin = the loss. Both winning: the smaller win.
    let promoted = rows
        .iter()
        .find(|r| r.verdict == Some(Verdict::Promoted))
        .unwrap();
    for (second, want) in [(0.68, -0.02), (0.75, 0.03)] {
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
/// `synthetic_champion`.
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
    assert_eq!(bits.len(), 42);
    assert_eq!(
        &bits[..4],
        [
            13_846_885_670_439_616_512,
            13_846_798_509_983_924_224,
            13_847_390_061_198_311_424,
            13_846_873_672_985_346_048
        ]
    );
    assert_eq!(fnv_bits(FNV, bits), 0x5870_9342_c3cf_f60d);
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
    assert_eq!(spec.events, watt_rl_sdk::event::schema_of::<Run>(0));
    // The category lists are the derived enums'.
    use watt::Category;
    assert_eq!(Kind::VARIANTS, meta_rank::KINDS);
    assert_eq!(Arch::VARIANTS, meta_rank::ARCHS);
    assert_eq!(watt::ledger::Mode::VARIANTS, meta_rank::MODES);
    assert_eq!(Hardware::VARIANTS, meta_rank::HARDWARE);
    assert_eq!(NextConfig::VARIANTS, meta_rank::NEXT_CONFIGS);
    // Candidate records (no history fields, every change kind) on top of the ledger's.
    let mut all: Vec<RunRecord> = recs.clone();
    let prev = recs[0].features();
    for c in grid() {
        let mut r = RunRecord::started("p-a/Alpha#shadow0", 1, &c, Some(&prev));
        r.heuristic_p_beat = Some(0.25);
        all.push(r);
    }
    let mut seen_kinds = vec![false; Kind::VARIANTS.len()];
    let mut seen_next = vec![false; NextConfig::VARIANTS.len()];
    for r in &all {
        let d = r.event(&spec.events).unwrap();
        let run = Run::from(r);
        let mut slot = vec![f32::NAN; Run::OBS_DIM];
        run.encode(&mut slot);
        let mut dyn_slot = vec![f32::NAN; Run::OBS_DIM];
        d.encode(&mut dyn_slot);
        let b = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(b(&dyn_slot), b(&slot), "{r:?}");
        assert_eq!(
            (d.entity, d.ts_ms, d.kind),
            (run.entity(), run.ts_ms(), run.kind())
        );
        seen_kinds[usize::from(run.kind())] = true;
        if let Some(n) = run.next {
            seen_next[usize::from(n.index())] = true;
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
        seen_next.iter().filter(|s| **s).count() >= 2,
        "{seen_next:?}"
    );
    // runs() pinned: slots, entities, timestamps and kinds (re-pinned when elo_delta moved to
    // chained intelligence-Elo units, the heuristic's units; then for the 27 appended `Beat`
    // events: the 240 others still hash to 0x7b26_0660_7bd9_e61c); then from
    // 0x7491_6952_fb21_2342 by the heuristic baselines: the `heuristic_p_beats` slot and
    // `heuristic_elo_gain` (E[label]) replacing `heuristic_elo` (p_beat · E[gain | win]); then
    // from 0xf291_7cb5_1bbf_da16 by the appended `margin` (on verdicts) and `heuristic_margin`
    // slots; then from 0xf887_6904_e777_e892 by the synthetic ledger's curves (1026 `EpochEnd`
    // events, verdicts up to `points + 1` ms later) and the 4 appended `EpochEnd` slots: with
    // the curves cleared and those 4 slots dropped the old pin still holds.
    let pin = |ev: &[Run], drop: usize| {
        ev.iter().fold(FNV, |h, e| {
            let mut s = vec![0f32; Run::OBS_DIM];
            e.encode(&mut s);
            let tail = [e.entity(), e.ts_ms().cast_unsigned(), u64::from(e.kind())];
            let s = &s[..Run::OBS_DIM - drop];
            fnv_bits(h, s.iter().map(|x| u64::from(x.to_bits())).chain(tail))
        })
    };
    assert_eq!((ev.len(), pin(&ev, 0)), (1293, 0x397a_3c83_8aee_6b63));
    let mut flat = rows.clone();
    flat.iter_mut().for_each(|r| r.curve.clear());
    let old = runs(&flat);
    assert_eq!((old.len(), pin(&old, 4)), (267, 0xf887_6904_e777_e892));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Each run's `(RunStarted, events up to its verdict)` per model, from a stream.
fn run_spans(ev: &[Run]) -> Vec<(&Run, Vec<&Run>, &Run)> {
    let mut open: Vec<(&str, &Run, Vec<&Run>)> = Vec::new();
    let mut out = Vec::new();
    for e in ev {
        match e.kind {
            Kind::RunStarted => open.push((e.model.as_str(), e, Vec::new())),
            Kind::Beat => {}
            k => {
                let i = open.iter().position(|o| o.0 == e.model).unwrap();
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
            assert_eq!(
                (e.margin, e.score, e.elo_delta, e.next),
                (None, None, None, None)
            );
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
    // The second candidate starts at its sibling's verdict; its verdict moves past the rows
    // to make room for its epochs.
    let packed: Vec<(Kind, i64)> = ev
        .iter()
        .filter(|e| (19_999..=20_010).contains(&e.ts_ms))
        .map(|e| (e.kind, e.ts_ms))
        .collect();
    use Kind::{EpochEnd as E, Held, RunStarted as S};
    assert_eq!(
        packed,
        [
            (S, 19_999),
            (E, 20_000),
            (E, 20_001),
            (E, 20_002),
            (Held, 20_003),
            (S, 20_003),
            (E, 20_004),
            (E, 20_005),
            (E, 20_006),
            (Held, 20_007)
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
