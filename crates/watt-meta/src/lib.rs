//! The meta-optimizer as a Watt-RL project over the Watt ledger (`watt::ledger`).
//!
//! Live path = the heuristic planner: each head declares the field holding the heuristic's
//! causal prediction for the run (`heuristic_p_beat`, `heuristic_elo`), so promotion needs a
//! strict lockbox beat over it. Those fields are also model inputs (every `Run` field is):
//! stacking on the heuristic is allowed, since a model that beats the heuristic with its
//! prediction as an input still beats it on the same rows.

use watt::ledger::{Kind, NextConfig, Run};
use watt::{ms, occurs, value, Project};

/// Per run (its window ends at the model's next run): promoted?, Elo gained, and which config
/// change to try next. The act is scored off-policy (IPS) on the runs an exploring planner
/// logged a `propensity` for; the others carry no propensity and add nothing to its value.
#[must_use]
pub fn project(runs: &[Run]) -> Project<&[Run]> {
    use NextConfig::{Bigger, MoeOn, SameMoreEpochs, Smaller, SwaOff};
    Project::new("watt-meta", "Meta")
        .events(runs)
        .outcome(
            "promoted",
            occurs(Kind::Promoted)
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
