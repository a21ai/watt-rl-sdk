//! watt-meta builds from the synthetic ledger, every head labels, and each outcome's live path
//! is the heuristic planner.
use watt::ledger::{runs, synthetic, Kind, Run};
use watt::{value, HeadLabels, Project};

#[test]
fn builds_and_every_head_labels() {
    let ev = runs(&synthetic());
    let dir = std::env::temp_dir().join(format!("watt_meta_{}", std::process::id()));
    let (spec, tape) = watt_meta::project(&ev).build_local(&dir).unwrap();
    assert_eq!(
        spec.head_names(),
        ["beats_incumbent", "margin", "next_config"]
    );
    // Pinned: grammar additions must not move existing specs. Moved from b052b2f40c42c4e7 by
    // the heuristic live fields, `propensity` and the re-added `next_config` act; then from
    // bca2e5af17d33873 by `beats_incumbent` (replacing `promoted`) and the `Beat` event kind;
    // then from 9c9283c202dfe0bd by the fair baselines: the `heuristic_p_beats` event field
    // (`beats_incumbent`'s live path, was `heuristic_p_beat`) and `heuristic_elo_gain`
    // (`elo_gain`'s, E[label], replacing `heuristic_elo`); then from 8ee1e89403d84de8 by the
    // 1 s latency budget (was 50 ms: every full model was a teacher, only students promoted);
    // then from f34c93dca1f1f654 by the dense `margin` head (replacing `elo_gain`, ~always 0
    // so never judged: friction #42) and the `margin` / `heuristic_margin` event fields
    // (appended after `next`: the other slots never move).
    assert_eq!(spec.version_id(), "e5a08da8ee35f729");
    let live: Vec<Option<&str>> = spec.outcomes.iter().map(|o| o.live.as_deref()).collect();
    assert_eq!(live, [Some("heuristic_p_beats"), Some("heuristic_margin")]);
    assert_eq!(spec.acts[0].propensity.as_deref(), Some("propensity"));
    let counts = watt::label_counts(&spec, &ev, tape.last_ts_ms).unwrap();
    assert!(
        counts.iter().all(|n| *n > 0),
        "labelled per head: {counts:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Labels off the most common value (`score::off_mode`'s count), over every entity.
fn off_mode(labels: &[(u64, Vec<HeadLabels>)], head: usize) -> (usize, usize) {
    let mut all: Vec<u32> = Vec::new();
    for (_, heads) in labels {
        let HeadLabels::Outcome(l) = &heads[head] else {
            panic!("outcome head")
        };
        all.extend(l.iter().flatten().map(|v| v.to_bits()));
    }
    all.sort_unstable();
    let mode = all
        .chunk_by(|a, b| a == b)
        .map(<[u32]>::len)
        .max()
        .unwrap_or(0);
    (all.len() - mode, all.len())
}

/// The old `elo_gain` head next to `margin`, on the same events.
fn both(runs: &[Run]) -> Project<&[Run]> {
    let until = |v: watt::Outcome| v.until(Kind::RunStarted).at(Kind::RunStarted);
    Project::new("meta-both", "Both")
        .events(runs)
        .outcome(
            "elo_gain",
            until(value("elo_delta").sum()).live("heuristic_elo_gain"),
        )
        .outcome(
            "margin",
            until(value("margin").sum()).live("heuristic_margin"),
        )
}

#[test]
fn margin_is_dense_where_elo_gain_is_not() {
    let ev = runs(&synthetic());
    let dir = std::env::temp_dir().join(format!("watt_meta_dense_{}", std::process::id()));
    let (spec, tape) = both(&ev).build_local(&dir).unwrap();
    let labels = watt::labels(&spec, &ev, tape.last_ts_ms).unwrap();
    let (elo_off, elo_n) = off_mode(&labels, 0);
    let (margin_off, margin_n) = off_mode(&labels, 1);
    println!("elo_gain {elo_off}/{elo_n} off the mode, margin {margin_off}/{margin_n}");
    assert!(margin_off >= 30, "margin: {margin_off} of {margin_n}");
    assert!(
        margin_off > elo_off,
        "elo_gain {elo_off}, margin {margin_off}"
    );
    // The label is the verdict's margin: positive exactly for the runs whose job beat (the
    // `Beat` after the verdict reads as 0 and adds nothing).
    let positive: usize = labels
        .iter()
        .map(|(_, heads)| match &heads[1] {
            HeadLabels::Outcome(l) => l.iter().flatten().filter(|v| **v > 0.0).count(),
            _ => 0,
        })
        .sum();
    // (A model's last run has no next run: its window never closes, so it is unlabelled.)
    let closed = |i: usize| {
        ev[i + 1..]
            .iter()
            .any(|n| n.model == ev[i].model && n.kind == Kind::RunStarted)
    };
    let beats = (0..ev.len())
        .filter(|&i| ev[i].kind == Kind::Beat && closed(i))
        .count();
    assert!(beats > 0);
    assert_eq!(positive, beats);
    let _ = std::fs::remove_dir_all(&dir);
}
