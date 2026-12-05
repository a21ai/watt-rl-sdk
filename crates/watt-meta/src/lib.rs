//! The meta-optimizer as a Watt-RL project over the Watt ledger (`watt::ledger`).
//!
//! Live path = the heuristic planner: each head declares the field holding the heuristic's
//! causal prediction for the run (`heuristic_p_beat`, `heuristic_elo`), so promotion needs a
//! strict lockbox beat over it. Those fields are also model inputs (every `Run` field is):
//! stacking on the heuristic is allowed, since a model that beats the heuristic with its
//! prediction as an input still beats it on the same rows.

use watt::ledger::{Kind, NextConfig, Run};
use watt::{ms, occurs, value, Project};

/// Per run (its window ends at the model's next run): did its candidate beat the incumbent on
/// the lockbox, Elo gained, and which config change to try next. The act is scored off-policy
/// (IPS) on the runs an exploring planner logged a `propensity` for; the others carry no
/// propensity and add nothing to its value.
///
/// `beats_incumbent` replaced `promoted` (about 1 run in 60 promotes, so its lockbox held no
/// positive and the head could not be judged). A job beats when every judged (not failed, not
/// exactly tied) row's lockbox `score` minus the rescored incumbent (else the baseline, for a
/// first model), direction-signed, is positive (`Kind::Beat`); a promotion also needs the
/// gate. A new name, not `promoted` redefined: head-set tracking (`head_map`) then sees a new
/// head with its own Elo row, instead of comparing champions whose `promoted` heads learnt a
/// different label.
#[must_use]
pub fn project(runs: &[Run]) -> Project<&[Run]> {
    use NextConfig::{Bigger, MoeOn, SameMoreEpochs, Smaller, SwaOff};
    Project::new("watt-meta", "Meta")
        .events(runs)
        .outcome(
            "beats_incumbent",
            occurs(Kind::Beat)
                .until(Kind::RunStarted)
                .at(Kind::RunStarted)
                .live("heuristic_p_beat"),
        )
        .outcome(
            "elo_gain",
            value("elo_delta")
                .sum()
                .until(Kind::RunStarted)
                .at(Kind::RunStarted)
                .live("heuristic_elo"),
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
