//! Volta, the fleet's Outer Loop on the fleet tape (`docs/WATT_SELF_HOSTING.md` §3). Live
//! paths: `node_role` (Gen 4's head: same name, roles and order) logs the applied role with its
//! propensity, and the live model's pick and probabilities (`live_role`, `p_*`) ride on the
//! tape (acts take no `.live(..)`); `place_job` logs the handed job (`chosen`, `propensity`).
//! No outcome has a live prediction to declare. Placement heads read the pair's stream
//! (`JobHanded` and the mirrored `JobEnded` are keyed `job@node`); `place_job`'s relevance is
//! `job_ok` (the job finished `Done` within 12h: 1, else 0), one unit for paid and training jobs.
//!
//! `.explore(0.05)`: the placer's act epsilon, read from the spec (`explore_eps`).
//! `.text(TEXT_DIM, TEXT_MODEL)`: `JobEnded.text`, the redacted end reason's embedding, and
//! the model that writes it (`watt_fleet` docs).
//! `.rows(..)`: the fleet row format, so Mission Control syncs this spec as data
//! (`watt::sync_rows_with_stored_spec`) without linking this crate.
use watt::{hours, minutes, occurs, value, Act, Project, Rank, Scope};
use watt_fleet::{End, FleetEvent as E, Kind as K, ROLES, TEXT_DIM, TEXT_MODEL};

/// Volta's spec over the fleet tape (`fleet`) and Mission Control's fleet ticks (`ticks`).
#[must_use]
pub fn project<'a>(fleet: &'a [E], ticks: &'a [E]) -> Project<'a, E> {
    let ok = occurs(K::JobEnded).where_("end", End::Done);
    let wait = value("wait_ms").on(K::JobHanded).sum().within(hours(12));
    let queue_wait = wait.at(K::JobQueued).quantiles(&[0.1, 0.5, 0.9]);
    let drop = occurs(K::NodeOffline).within(minutes(15));
    let net_usd = value("net_usd").sum().over(minutes(15));
    Project::new("Watt", "Volta")
        .events(fleet)
        .global(ticks)
        .outcome("job_ok", ok.within(hours(12)).at(K::JobHanded))
        .outcome("queue_wait", queue_wait)
        .outcome("node_drop", drop.at(K::RoleStep))
        .rank(
            "place_job",
            Rank::new(K::JobWanted, K::JobOffer, ok.within(hours(12)))
                .chosen("chosen")
                .propensity("propensity"),
        )
        .act(
            "node_role",
            Act::new(K::RoleStep, "role", &ROLES, net_usd)
                .scope(Scope::Global)
                .propensity("propensity"),
        )
        .simulator("watt_fleet_sim:node_cabi")
        .latency_ms(20)
        .rows(&["node", "job", "pair"])
        .ref_slots(&["global", "node", "job"])
        .text(TEXT_DIM, TEXT_MODEL)
        .explore(0.05)
}
