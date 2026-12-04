//! Source-level Bitter-Lesson invariant gates (run by `scripts/invariants.sh`):
//! - #2 no hand knobs: the facade's `Project` has no lr / hidden / epochs / arch / sweep
//!   methods (Watt accepts only planner-built jobs).
//! - #3 Outcome is the only label path: `OpsCapability` has no `label`/`labels` hook.

const PROJECT_SRC: &str = include_str!("../../watt-client/src/project.rs");
const FACADE_SRC: &str = include_str!("../src/lib.rs");
const CAPABILITY_SRC: &str = include_str!("../../watt-rl-sdk/src/capability.rs");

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

/// The body of `pub trait <name>` up to its closing brace at column 0.
fn trait_body<'a>(src: &'a str, name: &str) -> &'a str {
    let start = src
        .find(&format!("pub trait {name}"))
        .unwrap_or_else(|| panic!("pub trait {name} not found"));
    let len = src[start..].find("\n}\n").expect("trait end");
    &src[start..start + len]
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
    for m in ["outcome", "act", "latency", "sync", "build_local"] {
        assert!(names.contains(&m), "fn {m} not found in project.rs");
    }
}

#[test]
fn invariant_3_outcome_is_the_only_label_path() {
    let body = trait_body(CAPABILITY_SRC, "OpsCapability");
    let names = fn_names(body);
    assert!(names.contains(&"propose"), "parsed the OpsCapability trait");
    for f in names {
        assert!(
            f != "label" && f != "labels" && !f.starts_with("label_"),
            "invariant #3: OpsCapability declares `fn {f}`; labels come only from outcome \
             queries over future events"
        );
    }
}
