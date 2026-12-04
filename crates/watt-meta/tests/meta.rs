//! watt-meta builds from the synthetic ledger and every head labels.
use watt::ledger::{runs, synthetic};

#[test]
fn builds_and_every_head_labels() {
    let ev = runs(&synthetic());
    let dir = std::env::temp_dir().join(format!("watt_meta_{}", std::process::id()));
    let (spec, tape) = watt_meta::project(&ev).build_local(&dir).unwrap();
    assert_eq!(spec.head_names(), ["promoted", "elo_gain", "next_config"]);
    // Pinned: grammar additions (`value(f).on(K)`) must not move existing specs.
    assert_eq!(spec.version_id(), "cbb79dbf92297ce9");
    let counts = watt::label_counts(&spec, &ev, tape.last_ts_ms).unwrap();
    assert!(
        counts.iter().all(|n| *n > 0),
        "labelled per head: {counts:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
