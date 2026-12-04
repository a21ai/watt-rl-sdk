//! The meta-optimizer as a Watt-RL project over the Watt ledger (`watt::ledger`).

use watt::ledger::{Kind, NextConfig, Run};
use watt::{days, ms, occurs, value, Project};

/// P(promoted within 7 days of a run), Elo gained, and which config change to try next.
#[must_use]
pub fn project(runs: &[Run]) -> Project<&[Run]> {
    use NextConfig::{Bigger, MoeOn, SameMoreEpochs, Smaller, SwaOff};
    Project::new("watt-meta", "Meta")
        .events(runs)
        .outcome(
            "promoted_7d",
            occurs(Kind::Promoted).within(days(7)).at(Kind::RunStarted),
        )
        .outcome(
            "elo_7d",
            value("elo_delta")
                .sum()
                .within(days(7))
                .at(Kind::RunStarted),
        )
        .act(
            "next_config",
            Kind::RunStarted,
            "next",
            &[Bigger, Smaller, SameMoreEpochs, MoeOn, SwaOff],
            value("elo_per_gpu_min").sum().within(days(7)),
        )
        .latency(ms(50))
}
