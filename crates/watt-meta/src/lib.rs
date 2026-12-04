//! The meta-optimizer as a Watt-RL project over the Watt ledger (`watt::ledger`).

use watt::ledger::{Kind, Run};
use watt::{ms, occurs, value, Project};

/// Per run (its window ends at the model's next run): promoted?, Elo gained. The
/// which-config-next act waits until the ledger logs the planner's candidate set and
/// propensities (off-policy value is undefined for a deterministic planner's single choice).
#[must_use]
pub fn project(runs: &[Run]) -> Project<&[Run]> {
    Project::new("watt-meta", "Meta")
        .events(runs)
        .outcome(
            "promoted",
            occurs(Kind::Promoted)
                .until(Kind::RunStarted)
                .at(Kind::RunStarted),
        )
        .outcome(
            "elo_gain",
            value("elo_delta")
                .sum()
                .until(Kind::RunStarted)
                .at(Kind::RunStarted),
        )
        .latency(ms(50))
}
