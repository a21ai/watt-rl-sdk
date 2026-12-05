//! The meta-optimizer as a Watt-RL project over the Watt ledger (`watt::ledger`).
//!
//! Live path = the heuristic: each head declares the field holding the heuristic's causal
//! prediction of that head's own label for the run (`heuristic_p_beats`: P(beat the incumbent),
//! `heuristic_margin`: E[lockbox margin]; the field name is the baseline's identity), so
//! promotion needs a strict lockbox beat over it. `heuristic_p_beat` (the planner's
//! P(promotion)) is a rarer event than a beat and is no head's baseline; like every heuristic
//! field, the verdict results (labels) and the planner's `propensity`, it is `#[watt(target)]`
//! (`watt::ledger::Run`): on the tape, never a model input, so adding one never widens the
//! model (docs/INPUT_LAYOUT.md).
//!
//! Each run is its own entity (a packed job's candidates are `<model>#<candidate>`, the model
//! the group) and all of a job's decision points precede its candidates' outcomes. The windows
//! below close at the run's own `RunEnded` (right after its verdict and `Beat`), so every
//! finished run is labelled from its own outcome alone (a candidate name that never recurs and
//! a model's last run included), and its decision point has seen no sibling's verdict, margin,
//! `Beat` or curve. A run whose verdict is not in yet has no `RunEnded`: unlabelled (censored).

use watt::ledger::{Kind, NextConfig, Run};
use watt::{ms, occurs, value, Project};

/// Per run (its window ends at its own `RunEnded`): did its candidate beat the incumbent on
/// the lockbox, by what margin, and which config change to try next. The act is scored off-policy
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
///
/// `margin` replaced `elo_gain`: `elo_delta` is non-zero only on promotions, so `elo_gain` was
/// ~always 0 and its lockbox had no label off the mode (never judged). `margin` is dense: the
/// job's lockbox margin over the incumbent (the min over its judged rows, the `Beat` rule's
/// number, so `margin > 0` ⇔ `Beat`), on its verdict. `sum`, not `last`: the tape reads a
/// missing number as 0, so `last` would read the `Beat` after a winning verdict as 0; a
/// failed job (no margin) labels 0, as its live path counts it.
///
/// `beats_incumbent_in_flight` is the same label judged at every `EpochEnd` of the run (each
/// point of its training curve, raw): whether early epochs predict the final beat is the
/// model's to learn, with no stop rule or curve feature written here. Its live path is the
/// curve-blind heuristic, copied onto each `EpochEnd`.
///
/// `explore(0.3)`: the planner's sweep epsilon, read from the spec (`explore_eps`).
#[must_use]
pub fn project(runs: &[Run]) -> Project<&[Run]> {
    use NextConfig::{Bigger, MoeOn, SameMoreEpochs, Smaller, SwaOff};
    Project::new("watt-meta", "Meta")
        .events(runs)
        .outcome(
            "beats_incumbent",
            occurs(Kind::Beat)
                .until(Kind::RunEnded)
                .at(Kind::RunStarted)
                .live("heuristic_p_beats"),
        )
        .outcome(
            "beats_incumbent_in_flight",
            occurs(Kind::Beat)
                .until(Kind::RunEnded)
                .at(Kind::EpochEnd)
                .live("heuristic_p_beats"),
        )
        .outcome(
            "margin",
            value("margin")
                .sum()
                .until(Kind::RunEnded)
                .at(Kind::RunStarted)
                .live("heuristic_margin"),
        )
        .act(
            "next_config",
            Kind::RunStarted,
            "next",
            &[Bigger, Smaller, SameMoreEpochs, MoeOn, SwaOff],
            value("elo_per_gpu_min").sum().until(Kind::RunEnded),
        )
        .propensity("propensity")
        .latency(ms(1000))
        .explore(0.3)
}
