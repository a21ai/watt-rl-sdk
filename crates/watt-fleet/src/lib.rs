//! Shared fleet event tape (`docs/WATT_SELF_HOSTING.md` §2–§3) for Mission Control (Outer Loop)
//! and the edge agent (Inner Loop). Raw values only; the derive encodes them.
//!
//! Entities are namespaced (`node:<id>`, `job:<id>`, `pair:<job>@<node>`) with group `want` and
//! global stream `FleetTick`, ingested from JSONL via `watt::RowFormat` (`watt::sync_rows`).
//! `JobEnded.text` carries 128 L2-normalized `i8` values from [`TEXT_MODEL`].

/// Width of [`FleetEvent::text`] (`i8` values per row).
pub const TEXT_DIM: usize = 128;

/// The embedding model that writes [`FleetEvent::text`], pinned in each fleet project's spec
/// (`events.emb_model`): a new model is a new spec version. The model Mission Control's
/// embeddings endpoint serves (`dimensions` 128 of its 2048).
pub const TEXT_MODEL: &str = "qwen3-vl-embedding-2b";

/// What happened.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, watt::Category)]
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
    /// The job handed to the node (entity = the pair): `wait_ms`.
    JobHanded,
    JobRefused,
    /// A job finished: `end`, `reason_class`, `text`, `run_ms`, `wait_ms`, `job_usd`;
    /// written on the job and mirrored on the pair that ran it.
    JobEnded,
    /// Fleet-wide state once per Mission Control tick (global stream).
    FleetTick,
}

/// A node's GPU backend (or a job's GPU ask).
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category)]
pub enum Gpu {
    None,
    Cuda,
    Vulkan,
    Metal,
}

/// A node's Outer Loop role, in the Gen 4 placer's action order (`node_role` head:
/// mine, embed, decide, both_ai, sandbox).
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category)]
pub enum End {
    Done,
    NoChange,
    Failed,
    Preempted,
    Canceled,
}

/// A native training job's model architecture (the names of `watt::ledger::Arch`, plus `Auto`:
/// the trainer picks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category)]
pub enum Arch {
    MinGru,
    DeltaNet,
    Auto,
    Other,
}

/// The class of a job's end reason (raw: Mission Control maps its end reason to one class).
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category)]
pub enum ReasonClass {
    /// The node or runtime: watchdog kill, OOM, node lost, driver/disk fault.
    Infra,
    /// The job's dataset (missing, corrupt, empty).
    Data,
    /// The job itself (diverged, bad config, code error).
    Model,
    Cancelled,
    Unknown,
    champion_does_not_load,
    champion_unresolved,
    no_champion_served,
    no_choice,
}

/// One fleet tape row. Every field is optional: each kind sets the ones it carries.
#[derive(Clone, Debug, Default, watt::Event)]
pub struct FleetEvent {
    #[watt(entity)]
    pub id: u64,
    #[watt(ts)]
    pub ts_ms: i64,
    #[watt(kind)]
    pub kind: Kind,
    /// The `want` id: the candidate set of one `place_job` decision (hashed by the derive).
    #[watt(group)]
    pub want: Option<String>,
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
    /// A native training job (not a paid customer job).
    pub native: Option<bool>,
    /// A native training job's architecture.
    pub arch: Option<Arch>,
    /// A native training job's hidden width (`wt02.hidden`).
    pub hidden: Option<f32>,
    /// A native training job's layer count (`wt02.layers`).
    pub layers: Option<f32>,
    /// A native training job's size: `watt_train_schema::meta::params_of(
    /// &meta::features_from_job(job, None))` (`12·layers·hidden²`).
    pub params: Option<f32>,
    // The wanting node's GPU (on a `JobWanted`; the group's memory carries it to every offer of
    // the want). Raw board facts, no model name: a free-text name would be a `#[watt(text)]`
    // embedding (not a plain row value) and a model `Category` a hand-kept list whose unknown
    // names refuse the row.
    /// The GPU's total memory in MB (on unified memory, the memory it shares).
    pub gpu_vram_mb: Option<f32>,
    /// A display is attached to and driven by that GPU (its OS watchdog kills long kernels).
    pub display: Option<bool>,
    /// The GPU shares system memory (no dedicated VRAM).
    pub unified_memory: Option<bool>,
    /// The node is serving traffic (on a `JobOffer`: the offered node's state).
    pub serving: Option<bool>,
    /// The class of the end reason (on a `JobEnded`): kept for the human readout and as a label,
    /// never a model input (`#[watt(target)]`). The model reads the raw reason as [`Self::text`].
    #[watt(target)]
    pub reason_class: Option<ReasonClass>,
    /// The redacted end reason as a text embedding (on a `JobEnded`, the job's row and the
    /// mirrored pair row): `"text":[i8 × 128]`. Mission Control redacts the reason, embeds it
    /// with [`TEXT_MODEL`] (`POST /v1/embeddings`, `dimensions: 128`), L2-normalizes it to
    /// unit length and writes each value as `round(x · 127)` clamped to `[-127, 127]` (scale
    /// `1/127`). A project reading it declares `.text(TEXT_DIM, TEXT_MODEL)`.
    #[watt(text)]
    pub text: Option<Vec<i8>>,
    // Decisions: the applied choice (`applied = false` when a shield vetoed the pick), the
    // logging policy's probability of it, and (on a `JobOffer`) whether it was the one handed.
    // `#[watt(target)]`: logged facts of the live policy are labels (act teacher, IPS
    // propensity, rank `chosen`), on the tape but never model inputs (a model deciding at serve
    // time has none of them).
    pub role: Option<Role>,
    pub profile: Option<Profile>,
    #[watt(target)]
    pub applied: Option<bool>,
    #[watt(target)]
    pub chosen: Option<bool>,
    #[watt(target)]
    pub propensity: Option<f32>,
    // The current live model's logged outputs (facts, not heuristics): its pick (before
    // shields) and `p_<choice>` per choice (snake_case of the variant, in choice order; the
    // probability trailer). Roles on a `RoleStep`; profiles on an `AgentStep`, where `profile`
    // is the applied one and `propensity` the live model's probability of it.
    #[watt(target)]
    pub live_role: Option<Role>,
    #[watt(target)]
    pub p_mine: Option<f32>,
    #[watt(target)]
    pub p_embed: Option<f32>,
    #[watt(target)]
    pub p_decide: Option<f32>,
    #[watt(target)]
    pub p_both_ai: Option<f32>,
    #[watt(target)]
    pub p_sandbox: Option<f32>,
    #[watt(target)]
    pub live_profile: Option<Profile>,
    #[watt(target)]
    pub p_full_mine: Option<f32>,
    #[watt(target)]
    pub p_balanced: Option<f32>,
    #[watt(target)]
    pub p_serve_first: Option<f32>,
    #[watt(target)]
    pub p_efficiency70: Option<f32>,
    #[watt(target)]
    pub p_stealth35: Option<f32>,
    #[watt(target)]
    pub p_battery_eco: Option<f32>,
    #[watt(target)]
    pub p_autonomous_disconnect: Option<f32>,
    #[watt(target)]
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
    // Money over the tick (raw facts in USD; on a `NodeSample` the node's, on a `FleetTick`
    // the fleet's sum).
    /// Everything earned over the tick, in USD (includes `serve_revenue_usd`).
    pub revenue_usd: Option<f32>,
    /// Power cost over the tick, in USD.
    pub energy_usd: Option<f32>,
    /// Paid serving revenue over the tick (decide / embed / x402 at billed prices), in USD;
    /// also counted in `revenue_usd`.
    pub serve_revenue_usd: Option<f32>,
}
