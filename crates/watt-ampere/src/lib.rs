//! Ampere, the edge agent's Inner Loop on the fleet tape (`docs/WATT_SELF_HOSTING.md` §3).
//! Live path: `edge_alloc` logs the live agent MinGRU's applied profile with its propensity
//! (shield firings: `applied = false`, propensity 1); no outcome has a live prediction to
//! declare. Simulator: fleet-sim `AgentEnv` (`libwatt_fleet_sim`, prefix `agent_cabi`).
use watt::{minutes, ms, occurs, value, Global, Project};
use watt_fleet::{FleetEvent, Kind, PROFILES};

type Fleet<'a> = &'a [FleetEvent];

#[must_use]
pub fn project<'a>(fleet: Fleet<'a>, ticks: Fleet<'a>) -> Project<Fleet<'a>, Global<Fleet<'a>>> {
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
            "edge_alloc",
            Kind::AgentStep,
            "profile",
            &PROFILES,
            value("net_usd").sum().over(minutes(5)),
        )
        .propensity("propensity")
        .simulator("watt_fleet_sim:agent_cabi")
        .latency(ms(1))
}
