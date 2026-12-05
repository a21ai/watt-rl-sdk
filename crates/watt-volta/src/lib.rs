//! Volta, the fleet's Outer Loop on the fleet tape (`docs/WATT_SELF_HOSTING.md` §3). Live
//! paths: `node_role` logs the live placer's applied role, `place_job` the hand rule's handed
//! job (`chosen`), each with its propensity; no outcome has a live prediction to declare.
use watt::{hours, minutes, ms, occurs, value, Global, Project, Scope};
use watt_fleet::{End, FleetEvent as E, Kind as K, ROLES};

/// TODO(OutcomeDef.scope): fleet-wide outcome heads once outcome scope lands (entity-scoped now).
#[must_use]
pub fn project<'a>(fleet: &'a [E], ticks: &'a [E]) -> Project<&'a [E], Global<&'a [E]>> {
    let ok = occurs(K::JobEnded).where_("end", End::Done);
    let wait = value("wait_ms").on(K::JobHanded).sum().within(hours(12));
    let queue_wait = wait.at(K::JobQueued).quantiles(&[0.1, 0.5, 0.9]);
    let usd = value("job_usd").on(K::JobEnded).sum().within(hours(12));
    let drop = occurs(K::NodeOffline).within(minutes(15));
    let net_usd = value("net_usd").sum().over(minutes(15));
    Project::new("Watt", "Volta")
        .events(fleet)
        .global(ticks)
        .outcome("job_ok", ok.within(hours(12)).at(K::JobHanded))
        .outcome("queue_wait", queue_wait)
        .outcome("node_drop", drop.at(K::RoleStep))
        .rank("place_job", K::JobWanted, K::JobOffer, usd)
        .chosen("chosen")
        .propensity("propensity")
        .act("node_role", K::RoleStep, "role", &ROLES, net_usd)
        .scope(Scope::Global)
        .propensity("propensity")
        .simulator("watt_fleet_sim:node_cabi")
        .latency(ms(20))
}
