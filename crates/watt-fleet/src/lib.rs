//! The fleet tape (`docs/WATT_SELF_HOSTING.md` §2–§3): one raw event type shared by the fleet's
//! Outer Loop (Mission Control) and Inner Loop (edge agent) projects, so each model learns from
//! the whole tape. Raw values only, no hand normalisation: the derive encodes them.
//!
//! The entity is a namespaced id ([`node`], [`job`], [`pair`]), so node, job and (job, node)
//! pair events coexist; global records (`FleetTick`) go on the project's `.global(..)` stream.
//!
//! # Rows (JSON Lines)
//!
//! The fleet never links this SDK: Mission Control writes raw rows, one JSON object per line,
//! into `*.jsonl` files, and a project's sync binary ([`load_jsonl`], `watt::rows_main`) turns
//! them into the tape. A row has:
//!
//! - `kind` (required): a [`Kind`] variant name, e.g. `"AgentStep"`;
//! - `ts_ms` (required): integer Unix milliseconds;
//! - the entity, exactly one of `"node":"<id>"`, `"job":"<id>"`, `"pair":"<job>@<node>"`
//!   (hashed by [`node`], [`job`], [`pair`]); a `FleetTick` row has none (global stream);
//! - `want` (optional): the string id of a `place_job` candidate set (the group);
//! - any [`FleetEvent`] field by its name; enums as variant names (`"gpu":"Cuda"`,
//!   `"profile":"Balanced"`, `"role":"BothAi"`, `"end":"NoChange"`); absent or `null` = `None`.
//!
//! Unknown fields are ignored (an exporter may run ahead of the SDK); blank lines are skipped.
//! This is the generic `watt::RowFormat` with entity keys `node`, `job`, `pair` and group
//! `want`, so a project spec declaring `.rows(&["node", "job", "pair"])` syncs these rows as
//! data (`watt::sync_rows`), bit-identically to [`load_jsonl`], without linking this crate.
//! A directory means its `*.jsonl` files sorted by name, so name files by time
//! (`2026-12-04T10.jsonl`). Rows load in file order; keep each entity's rows in time order.
//! One example per kind:
//!
//! ```text
//! {"kind":"NodeOnline","ts_ms":1780000000000,"node":"n1","gpu":"Cuda","vram_mb":24576,"mem_mb":65536}
//! {"kind":"NodeSample","ts_ms":1780000001000,"node":"n1","gpu":"Cuda","gpu_temp_c":64.5,"gpu_util_pct":91,"vram_used_pct":70,"vram_mb":24576,"mem_mb":65536,"power_w":310,"owner_load":0.05,"hid":0,"jitter_ms":1.2,"on_ac":true,"usd_hr":0.42,"pearl_rate":1.1,"rx_rate":0,"embed_rate":120,"decide_rate":0,"chat_tok_s":0,"revenue_usd":0.0012,"energy_usd":0.0004,"serve_revenue_usd":0.0009}
//! {"kind":"AgentStep","ts_ms":1780000002000,"node":"n1","profile":"Balanced","applied":true,"propensity":0.62,"net_usd":0.0031,"live_profile":"Balanced","p_full_mine":0.1,"p_balanced":0.62,"p_serve_first":0.08,"p_efficiency70":0.05,"p_stealth35":0.05,"p_battery_eco":0.04,"p_autonomous_disconnect":0.03,"p_emergency_shed":0.03}
//! {"kind":"RoleStep","ts_ms":1780000003000,"node":"n1","role":"Embed","applied":true,"propensity":0.7,"live_role":"Embed","p_mine":0.1,"p_embed":0.7,"p_decide":0.1,"p_both_ai":0.05,"p_sandbox":0.05}
//! {"kind":"JobQueued","ts_ms":1780000004000,"job":"j1","ask_memory_mib":2048,"ask_disk_gib":10,"gpu_want":"Cuda","yields":true,"native":true,"arch":"MinGru"}
//! {"kind":"JobWanted","ts_ms":1780000005000,"node":"n1","want":"n1#7","gpu_vram_mb":24576,"display":false,"unified_memory":false}
//! {"kind":"JobOffer","ts_ms":1780000005000,"pair":"j1@n1","want":"n1#7","chosen":true,"propensity":0.8,"dataset_warm":true,"native":true,"arch":"MinGru","hidden":224,"layers":4,"params":2408448,"ask_memory_mib":2048,"gpu_want":"Cuda","gpu":"Cuda","serving":false}
//! {"kind":"JobOffer","ts_ms":1780000005000,"pair":"j2@n1","want":"n1#7","chosen":false,"propensity":0.2,"dataset_warm":false,"native":false,"gpu":"Cuda","serving":true}
//! {"kind":"JobHanded","ts_ms":1780000006000,"pair":"j1@n1","wait_ms":2000}
//! {"kind":"JobRefused","ts_ms":1780000006500,"job":"j2"}
//! {"kind":"ShieldFired","ts_ms":1780000007000,"node":"n1"}
//! {"kind":"ThermalTrip","ts_ms":1780000008000,"node":"n1","gpu_temp_c":91}
//! {"kind":"OwnerStop","ts_ms":1780000009000,"node":"n1","owner_load":0.8}
//! {"kind":"JobEnded","ts_ms":1780000010000,"job":"j1","end":"Failed","run_ms":4000,"wait_ms":2000,"reason_class":"Infra","text":[12,-3,0,…128 values]}
//! {"kind":"JobEnded","ts_ms":1780000010000,"pair":"j1@n1","end":"Failed","run_ms":4000,"wait_ms":2000,"reason_class":"Infra","text":[12,-3,0,…128 values]}
//! {"kind":"NodeOffline","ts_ms":1780000011000,"node":"n1"}
//! {"kind":"FleetTick","ts_ms":1780000012000,"online_nodes":1,"embed_queue":3,"decide_queue":0,"embed_wait_ms":1500,"decide_wait_ms":0,"sandbox_gpu_queue":0,"net_usd":0.004,"revenue_usd":0.006,"energy_usd":0.0015,"serve_revenue_usd":0.0045,"some_future_field":"ignored"}
//! ```
//!
//! # Job placement rows
//!
//! - `JobOffer` (entity = the pair, group = the want) carries the job's and the node's facts
//!   as of the offer, so the rank head scores each pair from its own row: the job's
//!   `ask_memory_mib`, `ask_disk_gib`, `gpu_want`, `yields`, `native` (a native training job),
//!   `arch` ([`Arch`]), `hidden`, `layers`, `params`, `dataset_warm`; the node's `gpu` and
//!   `serving` (it is serving traffic).
//! - `JobWanted` (entity = the node, group = the want) carries the wanting node's GPU board:
//!   `gpu_vram_mb`, `display` (it drives a display), `unified_memory`. The want's group memory
//!   hands them to every offer of the want.
//!   `chosen` and `propensity` are the logging policy's facts (`(1-ε)·[its pick] + ε/n`), never
//!   model inputs.
//! - `JobHanded` goes on the pair handed (`"pair":"j1@n1"`, `wait_ms`).
//! - `JobEnded` is written twice: once on the job (`"job":"j1"`) and once mirrored on the pair
//!   that ran it (`"pair":"j1@n1"`, same `ts_ms` and fields), because a query reads one
//!   entity's own stream: the pair's `JobHanded`/`JobOffer` see the end only on the pair.
//!   Both carry `end` ([`End`]), `reason_class` ([`ReasonClass`], the failure's class from the
//!   raw end reason: a target for the readout, not a model input), `run_ms`, `wait_ms`,
//!   `job_usd` (paid jobs) and `text`, the redacted end reason's embedding (below).
//!
//! # Text (`JobEnded.text`)
//!
//! `text` is a flat array of 128 `i8` values, the same key for [`load_jsonl`] and
//! `watt::sync_rows`. Mission Control's recipe per end reason:
//!
//! 1. redact the reason (no ids, paths, hosts or secrets);
//! 2. embed it with [`TEXT_MODEL`]: `POST /v1/embeddings` with
//!    `{"model": TEXT_MODEL, "input": <redacted>, "dimensions": 128}`;
//! 3. L2-normalize the vector to unit length;
//! 4. write each value `x` as the `i8` `round(x · 127)` clamped to `[-127, 127]` (scale `1/127`).
//!
//! Absent or `null` = no text (the row encodes none); another width is refused.

mod jsonl;
pub use jsonl::load_jsonl;

/// Width of [`FleetEvent::text`] (`i8` values per row).
pub const TEXT_DIM: usize = 128;

/// The embedding model that writes [`FleetEvent::text`], pinned in each fleet project's spec
/// (`events.emb_model`): a new model is a new spec version. Placeholder until ops names the
/// model Mission Control's embeddings endpoint serves.
pub const TEXT_MODEL: &str = "placeholder-text-embedding-128";

/// What happened.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, watt::Category, serde::Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category, serde::Deserialize)]
pub enum Gpu {
    None,
    Cuda,
    Vulkan,
    Metal,
}

/// A node's Outer Loop role, in the Gen 4 placer's action order (`node_role` head:
/// mine, embed, decide, both_ai, sandbox).
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category, serde::Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category, serde::Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category, serde::Deserialize)]
pub enum End {
    Done,
    NoChange,
    Failed,
    Preempted,
    Canceled,
}

/// A native training job's model architecture (the names of `watt::ledger::Arch`, plus `Auto`:
/// the trainer picks).
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category, serde::Deserialize)]
pub enum Arch {
    MinGru,
    DeltaNet,
    Auto,
    Other,
}

/// The class of a job's end reason (raw: Mission Control maps its end reason to one class).
#[derive(Clone, Copy, Debug, PartialEq, Eq, watt::Category, serde::Deserialize)]
pub enum ReasonClass {
    /// The node or runtime: watchdog kill, OOM, node lost, driver/disk fault.
    Infra,
    /// The job's dataset (missing, corrupt, empty).
    Data,
    /// The job itself (diverged, bad config, code error).
    Model,
    Cancelled,
    Unknown,
}

/// One fleet tape row. Every field is optional: each kind sets the ones it carries.
#[derive(Clone, Debug, Default, watt::Event, serde::Deserialize)]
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
    /// The class of the end reason (on a `JobEnded`): a pattern match over the reason text
    /// (`classify_failure`), kept for the human readout and as a label, never a model input
    /// (`#[watt(target)]`). The model reads the raw reason as [`Self::text`].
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

/// Entity id of node `id`.
#[must_use]
pub fn node(id: &str) -> u64 {
    watt::__private::EventEntity::entity_id(&format!("node:{id}"))
}

/// Entity id of job `id`.
#[must_use]
pub fn job(id: &str) -> u64 {
    watt::__private::EventEntity::entity_id(&format!("job:{id}"))
}

/// Entity id of the (job, node) pair of a `JobOffer`.
#[must_use]
pub fn pair(job: &str, node: &str) -> u64 {
    watt::__private::EventEntity::entity_id(&format!("pair:{job}@{node}"))
}
