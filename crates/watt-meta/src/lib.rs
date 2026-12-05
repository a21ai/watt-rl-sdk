//! The meta-optimizer as a Watt-RL project over the Watt ledger (`watt::ledger`).
//!
//! Live path = the heuristic: each head declares the field holding the heuristic's causal
//! prediction of that head's own label for the run (`heuristic_p_beats`: P(beat the incumbent),
//! `heuristic_margin`: E[lockbox margin]; the field name is the baseline's identity), so
//! promotion needs a positive posterior expected improvement over it on the lockbox's evidence
//! blocks (`rolling::decide`). `heuristic_p_beat` (the planner's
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

use watt::ledger::{
    Kind, PickActTeacher, PickArch, PickDistill, PickEpochs, PickHidden, PickLayers, PickLr,
    PickMoe, PickSim, PickSwa, Run,
};
use watt::{factor, occurs, value, Act, Category, FactorPropensity, Project};

/// Per run (its window ends at its own `RunEnded`): did its candidate beat the incumbent on
/// the lockbox, by what margin, and which config to train next.
///
/// `next_config` is a factored act over the raw config knobs, one factor each (arch, hidden,
/// layers, epochs, lr, MoE experts, SWA, distill, simulator training, act teacher), so Meta learns which combinations win
/// instead of picking from a 5-way change menu. The choices are the `watt::ledger::Pick*`
/// bins (carried in the spec as data; each run's `pick_<knob>` is its own knob's nearest bin)
/// and the reward is the run's lockbox `margin` (closed at its `RunEnded`). It is scored
/// off-policy by per-factor SNIPS (`watt_rl_sdk::schema::score::factored_value`: each knob set
/// by the model, the others as logged) with each factor's logged propensity `pick_<knob>_p`;
/// `watt_rl_sdk::meta_rank::Proposer` samples it for the planner and returns them (a
/// heuristic-planned run's come from its sweep's candidate set).
/// It decides at `RunProposed` (right before the run's `RunStarted`), which carries the run
/// context but no raw config knob: the head never reads the choice it is labelled with. The
/// outcome heads decide at `RunStarted` / `EpochEnd`, given the config.
///
/// `beats_incumbent` replaced `promoted` (about 1 run in 60 promotes, so its lockbox held
/// almost no positive: every model scored the same AUC, no evidence either way). A job beats when every judged (not failed, not
/// exactly tied) row's lockbox `score` minus the rescored incumbent (else the baseline, for a
/// first model), direction-signed, is positive (`Kind::Beat`); a promotion also needs the
/// gate. A new name, not `promoted` redefined: head-set tracking (`head_map`) then sees a new
/// head with its own Elo row, instead of comparing champions whose `promoted` heads learnt a
/// different label.
///
/// `margin` replaced `elo_gain`: `elo_delta` is non-zero only on promotions, so `elo_gain` was
/// ~always 0: a constant lockbox gives zero-variance deltas, never a proper posterior
/// (`rolling::decide`), so the head was never judged. `margin` is dense: the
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
/// No `explore`: Meta's proposals are draws from its own policy (`Proposer`: each factor's
/// choice with its probability under the act head), so the spec carries no exploration
/// constant for them.
#[must_use]
pub fn project(runs: &[Run]) -> Project<'_, Run> {
    fn all<C: Category>() -> Vec<C> {
        (0..C::VARIANTS.len())
            .filter_map(|i| C::from_index(u16::try_from(i).ok()?))
            .collect()
    }
    // `arch` first: `Proposer` samples in this order and MoE / SWA collapse under `auto`.
    let factors = [
        factor("pick_arch", &all::<PickArch>()),
        factor("pick_hidden", &all::<PickHidden>()),
        factor("pick_layers", &all::<PickLayers>()),
        factor("pick_epochs", &all::<PickEpochs>()),
        factor("pick_lr", &all::<PickLr>()),
        factor("pick_moe_experts", &all::<PickMoe>()),
        factor("pick_attn_every", &all::<PickSwa>()),
        factor("pick_distill", &all::<PickDistill>()),
        factor("pick_sim", &all::<PickSim>()),
        factor("pick_act_teacher", &all::<PickActTeacher>()),
    ]
    // Each factor's propensity is its `pick_<knob>_p` field (per-factor IPS).
    .map(|f| {
        let p = format!("{}_p", f.field);
        f.propensity(&p)
    });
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
            Act::factored(
                Kind::RunProposed,
                &factors,
                value("margin").sum().until(Kind::RunEnded),
            )
            .propensity("propensity"),
        )
        .latency_ms(1000)
}
