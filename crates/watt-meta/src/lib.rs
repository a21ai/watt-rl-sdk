//! The meta-optimizer as a Watt-RL project over the Watt ledger (`watt::ledger`).
//!
//! Dense continuous ground-truth heads (`elo_delta`, `elo_eff`, `margin`) plus the factored
//! `next_config` act rewarded by `elo_per_gpu_min` with `explore_eps = 0.15` so off-policy
//! evaluation gets real ESS/support. Each run is its own entity (`<model>#<candidate>`, model
//! as group), windows close at `RunEnded`, and `#[watt(target)]` fields stay tape-only.

use watt::ledger::{
    Kind, PickActTeacher, PickArch, PickDistill, PickEpochs, PickHidden, PickLayers, PickLr,
    PickMoe, PickSim, PickSwa, Run,
};
use watt::{factor, value, Act, Category, FactorPropensity, Project};

/// Canonical `watt-meta` project spec:
/// - `elo_delta`: continuous lockbox Elo delta per run (`RunStarted..RunEnded`).
/// - `elo_eff`: continuous `elo_per_gpu_min` compute-efficiency per run (`RunStarted..RunEnded`).
/// - `margin`: dense continuous Elo margin over incumbent (`live = heuristic_margin`).
/// - `next_config`: factored act at `RunProposed` rewarded by `elo_per_gpu_min`, with
///   `explore_eps = 0.15`.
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
            "elo_delta",
            value("elo_delta")
                .sum()
                .until(Kind::RunEnded)
                .at(Kind::RunStarted),
        )
        .outcome(
            "elo_eff",
            value("elo_per_gpu_min")
                .sum()
                .until(Kind::RunEnded)
                .at(Kind::RunStarted),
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
                value("elo_per_gpu_min").sum().until(Kind::RunEnded),
            )
            .propensity("propensity"),
        )
        .explore(0.15)
        .latency_ms(1000)
}
