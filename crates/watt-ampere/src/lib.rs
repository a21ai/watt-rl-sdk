//! Ampere, the edge agent's Inner Loop on the fleet tape (`docs/WATT_SELF_HOSTING.md` §3).
//! `action` is Gen 8's head (`agent_policy.bin` WRL6 head `action`, 8 profiles in `PROFILES`
//! order). Live path: each `AgentStep` logs the applied `profile` with the live model's
//! `propensity` (its pick and per-profile probabilities ride along as `live_profile`/`p_*`); no
//! outcome has a live prediction to declare. Simulator: fleet-sim `AgentEnv` (`agent_cabi`).
//!
//! `.explore(0.05)`: the edge agent's act epsilon, read from the spec (`explore_eps`).
//! `.text(TEXT_DIM, TEXT_MODEL)`: `JobEnded.text`, the redacted end reason's embedding, and
//! the model that writes it (`watt_fleet` docs).
//! `.rows(..)`: the fleet row format, so Mission Control syncs this spec as data
//! (`watt::sync_rows_with_stored_spec`) without linking this crate.
use watt::{minutes, occurs, value, Act, Project};
use watt_fleet::{FleetEvent, Kind, PROFILES, TEXT_DIM, TEXT_MODEL};

#[must_use]
pub fn project<'a>(fleet: &'a [FleetEvent], ticks: &'a [FleetEvent]) -> Project<'a, FleetEvent> {
    let trip = occurs(Kind::ThermalTrip).within(minutes(10));
    let stop = occurs(Kind::OwnerStop).within(minutes(30));
    let earn = value("usd_hr").on(Kind::NodeSample).mean().over(minutes(5));
    Project::new("Watt", "Ampere")
        .events(fleet)
        .global(ticks)
        .outcome("thermal_trip", trip.at(Kind::AgentStep))
        .outcome("owner_stop", stop.at(Kind::AgentStep))
        .outcome("earn", earn.at(Kind::AgentStep).quantiles(&[0.1, 0.5, 0.9]))
        .act(
            "action",
            Act::new(
                Kind::AgentStep,
                "profile",
                &PROFILES,
                value("net_usd").sum().over(minutes(5)),
            )
            .propensity("propensity"),
        )
        .simulator("watt_fleet_sim:agent_cabi")
        .latency_ms(1)
        .rows(&["node", "job", "pair"])
        .text(TEXT_DIM, TEXT_MODEL)
        .explore(0.05)
}
