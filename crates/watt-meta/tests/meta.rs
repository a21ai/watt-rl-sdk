//! watt-meta builds from the synthetic ledger, every head labels, and each outcome's live path
//! is the heuristic planner.
use watt::ledger::{runs, synthetic};

#[test]
fn builds_and_every_head_labels() {
    let ev = runs(&synthetic());
    let dir = std::env::temp_dir().join(format!("watt_meta_{}", std::process::id()));
    let (spec, tape) = watt_meta::project(&ev).build_local(&dir).unwrap();
    assert_eq!(
        spec.head_names(),
        ["beats_incumbent", "elo_gain", "next_config"]
    );
    // Pinned: grammar additions must not move existing specs. Moved from b052b2f40c42c4e7 by
    // the heuristic live fields, `propensity` and the re-added `next_config` act; then from
    // bca2e5af17d33873 by `beats_incumbent` (replacing `promoted`) and the `Beat` event kind;
    // then from 9c9283c202dfe0bd by the fair baselines: the `heuristic_p_beats` event field
    // (`beats_incumbent`'s live path, was `heuristic_p_beat`) and `heuristic_elo_gain`
    // (`elo_gain`'s, E[label], replacing `heuristic_elo`); then from 8ee1e89403d84de8 by the
    // 1 s latency budget (was 50 ms: every full model was a teacher, only students promoted).
    assert_eq!(spec.version_id(), "f34c93dca1f1f654");
    let live: Vec<Option<&str>> = spec.outcomes.iter().map(|o| o.live.as_deref()).collect();
    assert_eq!(
        live,
        [Some("heuristic_p_beats"), Some("heuristic_elo_gain")]
    );
    assert_eq!(spec.acts[0].propensity.as_deref(), Some("propensity"));
    let counts = watt::label_counts(&spec, &ev, tape.last_ts_ms).unwrap();
    assert!(
        counts.iter().all(|n| *n > 0),
        "labelled per head: {counts:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
