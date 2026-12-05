//! The fleet tape (`docs/WATT_SELF_HOSTING.md` §2–§3): one raw event type shared by the fleet's
//! Outer Loop (Mission Control) and Inner Loop (edge agent) projects, so each model learns from
//! the whole tape. Raw values only, no hand normalisation: the derive encodes them.
//!
//! The entity is a namespaced id ([`node`], [`job`], [`pair`]), so node, job and (job, node)
//! pair events coexist; global records (`FleetTick`) go on the project's `.global(..)` stream.

use watt::__private::EventEntity;
use watt::{Category, Event};

/// What happened.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Category)]
pub enum Kind {
    /// Raw node telemetry (`pod.*`, `work.*.rate`, `usd_hr`, hid, jitter, `on_ac`).
    #[default]
    NodeSample,
    NodeOnline,
    NodeOffline,
    ThermalTrip,
    OwnerStop,
    ShieldFired,
    /// An edge agent decision: `profile`, `applied`, `propensity`, `net_usd`.
    AgentStep,
    /// A Mission Control role decision for one node: `role`, `applied`, `propensity`.
    RoleStep,
    /// A job entered the queue: `ask_memory_mib`, `ask_disk_gib`, `gpu_want`, `yields`.
    JobQueued,
    /// A node asked for work (a `place_job` decision; group = the want).
    JobWanted,
    /// One feasible job offered at a want (candidate; group = the want; entity = the pair).
    JobOffer,
    JobHanded,
    JobRefused,
    /// A job finished: `end`, `run_ms`, `wait_ms`, `job_usd`.
    JobEnded,
    /// Fleet-wide state once per Mission Control tick (global stream).
    FleetTick,
}

/// A node's GPU backend (or a job's GPU ask).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum Gpu {
    None,
    Cuda,
    Vulkan,
    Metal,
}

/// A node's Outer Loop role, in the Gen 4 placer's action order (`node_role` head:
/// mine, embed, decide, both_ai, sandbox).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum Role {
    Mine,
    Embed,
    Decide,
    BothAi,
    Sandbox,
}

/// Every [`Role`], in choice order.
pub const ROLES: [Role; 5] = [
    Role::Mine,
    Role::Embed,
    Role::Decide,
    Role::BothAi,
    Role::Sandbox,
];

/// An edge agent's Inner Loop profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum Profile {
    FullMine,
    Balanced,
    ServeFirst,
    Efficiency70,
    Stealth35,
    BatteryEco,
    AutonomousDisconnect,
    EmergencyShed,
}

/// Every [`Profile`], in choice order.
pub const PROFILES: [Profile; 8] = [
    Profile::FullMine,
    Profile::Balanced,
    Profile::ServeFirst,
    Profile::Efficiency70,
    Profile::Stealth35,
    Profile::BatteryEco,
    Profile::AutonomousDisconnect,
    Profile::EmergencyShed,
];

/// How a job ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum End {
    Done,
    NoChange,
    Failed,
    Preempted,
    Canceled,
}

/// One fleet tape row. Every field is optional: each kind sets the ones it carries.
#[derive(Clone, Debug, Default, Event)]
pub struct FleetEvent {
    #[watt(entity)]
    pub id: u64,
    #[watt(ts)]
    pub ts_ms: i64,
    #[watt(kind)]
    pub kind: Kind,
    /// The `want` id: the candidate set of one `place_job` decision.
    #[watt(group)]
    pub want: Option<u64>,
    // Node telemetry.
    pub gpu: Option<Gpu>,
    pub gpu_temp_c: Option<f32>,
    pub gpu_util_pct: Option<f32>,
    pub vram_used_pct: Option<f32>,
    pub vram_mb: Option<f32>,
    pub mem_mb: Option<f32>,
    pub power_w: Option<f32>,
    pub owner_load: Option<f32>,
    pub hid: Option<f32>,
    pub jitter_ms: Option<f32>,
    pub on_ac: Option<bool>,
    pub usd_hr: Option<f32>,
    pub pearl_rate: Option<f32>,
    pub rx_rate: Option<f32>,
    pub embed_rate: Option<f32>,
    pub decide_rate: Option<f32>,
    pub chat_tok_s: Option<f32>,
    // Jobs.
    pub ask_memory_mib: Option<f32>,
    pub ask_disk_gib: Option<f32>,
    pub gpu_want: Option<Gpu>,
    pub yields: Option<bool>,
    pub dataset_warm: Option<bool>,
    pub wait_ms: Option<f32>,
    pub run_ms: Option<f32>,
    pub end: Option<End>,
    pub job_usd: Option<f32>,
    // Decisions: the applied choice (`applied = false` when a shield vetoed the pick), the
    // logging policy's probability of it, and (on a `JobOffer`) whether it was the one handed.
    pub role: Option<Role>,
    pub profile: Option<Profile>,
    pub applied: Option<bool>,
    pub chosen: Option<bool>,
    pub propensity: Option<f32>,
    // The current live model's logged outputs (facts, not heuristics): its pick (before
    // shields) and `p_<choice>` per choice (snake_case of the variant, in choice order; the
    // probability trailer). Roles on a `RoleStep`; profiles on an `AgentStep`, where `profile`
    // is the applied one and `propensity` the live model's probability of it.
    pub live_role: Option<Role>,
    pub p_mine: Option<f32>,
    pub p_embed: Option<f32>,
    pub p_decide: Option<f32>,
    pub p_both_ai: Option<f32>,
    pub p_sandbox: Option<f32>,
    pub live_profile: Option<Profile>,
    pub p_full_mine: Option<f32>,
    pub p_balanced: Option<f32>,
    pub p_serve_first: Option<f32>,
    pub p_efficiency70: Option<f32>,
    pub p_stealth35: Option<f32>,
    pub p_battery_eco: Option<f32>,
    pub p_autonomous_disconnect: Option<f32>,
    pub p_emergency_shed: Option<f32>,
    // Fleet tick (global): raw counts and money.
    pub online_nodes: Option<f32>,
    pub embed_queue: Option<f32>,
    pub decide_queue: Option<f32>,
    pub embed_wait_ms: Option<f32>,
    pub decide_wait_ms: Option<f32>,
    pub sandbox_gpu_queue: Option<f32>,
    /// Revenue minus power cost minus the SLA wait price over the tick, in USD.
    pub net_usd: Option<f32>,
}

/// Entity id of node `id`.
#[must_use]
pub fn node(id: &str) -> u64 {
    EventEntity::entity_id(&format!("node:{id}"))
}

/// Entity id of job `id`.
#[must_use]
pub fn job(id: &str) -> u64 {
    EventEntity::entity_id(&format!("job:{id}"))
}

/// Entity id of the (job, node) pair of a `JobOffer`.
#[must_use]
pub fn pair(job: &str, node: &str) -> u64 {
    EventEntity::entity_id(&format!("pair:{job}@{node}"))
}
