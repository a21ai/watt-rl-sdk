//! Source-level Bitter-Lesson invariant gates (run by `scripts/invariants.sh`):
//! - #2 no hand knobs: the facade's `Project` has no lr / hidden / epochs / arch / sweep
//!   methods (Watt accepts only planner-built jobs).

const PROJECT_SRC: &str = include_str!("../../watt-client/src/project.rs");
const FACADE_SRC: &str = include_str!("../src/lib.rs");

/// Hyperparameter / search-space words a project must never be able to set.
const KNOBS: &[&str] = &[
    "lr",
    "learning_rate",
    "hidden",
    "layers",
    "epochs",
    "batch_size",
    "arch",
    "sweep",
    "loss_weight",
    "head_weights",
    "seed",
];

/// Names of the `fn`s declared in `src` (any visibility).
fn fn_names(src: &str) -> Vec<&str> {
    src.split("fn ")
        .skip(1)
        .filter_map(|rest| {
            let end = rest.find(|c: char| !(c.is_alphanumeric() || c == '_'))?;
            (end > 0).then(|| &rest[..end])
        })
        .collect()
}

#[test]
fn invariant_2_project_has_no_hand_knobs() {
    for (file, src) in [("project.rs", PROJECT_SRC), ("watt/src/lib.rs", FACADE_SRC)] {
        for f in fn_names(src) {
            let lower = f.to_ascii_lowercase();
            for k in KNOBS {
                assert!(
                    !lower.split('_').any(|w| w == *k) && lower != *k,
                    "invariant #2: {file} declares `fn {f}` (a hand knob `{k}`); job specs \
                     come only from the planner"
                );
            }
        }
    }
    // The checker itself sees the methods that do exist.
    let names = fn_names(PROJECT_SRC);
    for m in ["outcome", "act", "latency_ms", "sync", "build_local"] {
        assert!(names.contains(&m), "fn {m} not found in project.rs");
    }
}
