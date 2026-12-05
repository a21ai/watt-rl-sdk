//! Watt training control plane wire contract (SDK ⇄ Mission Control), schema version 1.
//!
//! Everything here is strict: unknown keys are errors, required keys must be present, enums
//! are closed. The SDK writes these; Mission Control stores them append-only and answers reads
//! with the pure functions at the bottom ([`elo_history`], [`project_view`],
//! [`render_metrics`]), so there is one implementation of every rule.
//!
//! | Message | Direction | Endpoint (Mission Control) |
//! |---|---|---|
//! | [`CapabilityManifest`] | SDK → MC | `POST /v1/rl/manifest`, and inline on every train job as `capability_manifest` |
//! | [`RunEvent`] | SDK → MC | `POST /v1/rl/runs` |
//! | [`EvalReport`] (lockbox eval or rebaseline, plus live observations since the last report) | SDK → MC | `POST /v1/rl/evals` |
//! | [`PromotionEvent`] | SDK → MC | `POST /v1/rl/promotions` |
//! | [`ChampionInstalled`] | SDK champion watcher → MC | `POST /v1/rl/champions` |
//! | [`CapabilityModeChanged`] | SDK → MC | `POST /v1/rl/capability-modes` |
//! | [`LedgerRow`] (corrections, backfill) | SDK → MC | `POST /v1/rl/ledger` (one row or an array; idempotent on `row_id`) |
//!
//! Event-driven only: every message is posted when something happens. Nothing is posted on a
//! timer.
//! | [`ProjectView`] | MC → Grafana / SDK | `GET /v1/projects`, `GET /v1/projects/{p}` |
//! | [`EloHistory`] | MC → Grafana / SDK | `GET /v1/projects/{p}/elo?model=` |
//! | [`LedgerRow`] list | MC → SDK | `GET /v1/projects/{p}/experiments?model=&since_ms=` |
//! | Prometheus text | MC → VictoriaMetrics | `GET /metrics` ([`render_metrics`]) |

use std::fmt::Write as _;

use crate::field::{wire_enum, wire_object};

/// Contract version carried by every message (`schema`).
pub const WIRE_SCHEMA_VERSION: u32 = 1;

wire_enum! {
    /// Metric direction.
    pub enum Direction {
        HigherIsBetter = "higher_is_better",
        LowerIsBetter = "lower_is_better",
    }
}

wire_enum! {
    /// Experiment verdict.
    pub enum Verdict {
        Promoted = "promoted",
        Held = "held",
        Rejected = "rejected",
        Baseline = "baseline",
        /// An eval-only run (`watt-eval run`): scored, no promotion attempted.
        Evaluated = "evaluated",
        /// A job that produced no scorable model (training, download or eval failed,
        /// canceled). No score; `reason` says why. Never part of an Elo chain.
        Failed = "failed",
    }
}

wire_enum! {
    /// Why a `failed` job failed, coarsely ([`LedgerRow::reason_class`], [`classify_failure`]).
    pub enum ReasonClass {
        /// The machine or the plumbing: no GPU, out of memory, download / network / timeout,
        /// preempted, node lost, disk full. Retrying elsewhere may succeed.
        Infra = "infra",
        /// The inputs: dataset or spec mismatch, tape width, manifest, missing lockbox.
        Data = "data",
        /// The model: diverged, NaN / inf loss, eval error, champion load or shape.
        Model = "model",
        /// Stopped on purpose (an operator cancel, a stopped sweep, a test job): not a failure,
        /// left out of failure rates.
        Cancelled = "cancelled",
        /// None of the above.
        Unknown = "unknown",
    }
}

/// Case-insensitive patterns of each [`ReasonClass`], checked in this order (the first class
/// with a matching pattern wins: a download timeout while fetching a dataset is `infra`). A
/// pattern in `<>` matches as a whole word only (`<oom>` is not in `room`, `<nan>` not in
/// `financial`).
const FAILURE_PATTERNS: &[(ReasonClass, &[&str])] = &[
    // First: a cancel is never a failure, whatever else the text mentions.
    (
        ReasonClass::Cancelled,
        &[
            "cancelled",
            "canceled",
            "cancel by",
            "stopped by operator",
            "aborted by operator",
        ],
    ),
    (
        ReasonClass::Infra,
        &[
            "cuda_error_no_device",
            "no cuda device",
            "no device",
            "no gpu",
            "out of memory",
            "<oom>",
            "oom-kill",
            "oomkilled",
            "download",
            "<r2>",
            "presign",
            "network",
            "connection reset",
            "connection refused",
            "timeout",
            "timed out",
            "preempt",
            "node lost",
            "lost node",
            "agent lost",
            "lost agent",
            "disk full",
            "no space left",
            "cloudflarestorage",
            "fetch champion",
            "no such file or directory",
            "os error 2)",
        ],
    ),
    (
        ReasonClass::Data,
        &[
            "dataset",
            "spec mismatch",
            "obs_dim",
            "schema_hash",
            "schema hash",
            "tape width",
            "tape feature width",
            "manifest",
            "lockbox missing",
            "missing lockbox",
            "no lockbox",
            // A trainer flag conflict (`--arch auto sizes SWA and MoE itself: drop --moe-..`).
            "--arch",
            // A spec the deployed trainer cannot parse (a newer key or op: deploy order).
            "schemaerror",
            "unknown field",
            "parse --spec",
        ],
    ),
    (
        ReasonClass::Model,
        &[
            "diverge",
            "<nan>",
            "non-finite",
            "inf loss",
            "loss is inf",
            "loss inf",
            "loss=inf",
            "eval error",
            "eval failed",
            "champion",
            "shape",
        ],
    ),
];

/// Where a URL or a query value ends inside free text.
fn url_end(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'`' | b'"' | b'\'' | b')' | b'>' | b']' | b'}')
}

/// `reason` with presigned-URL secrets removed, for storing or printing a failed row's text:
/// an `http(s)://..?..` URL whose query has an `X-Amz-` parameter loses its whole query
/// (`?<redacted>`), and any other `X-Amz-Signature=` / `X-Amz-Credential=` value becomes
/// `<redacted>`. Borrowed when nothing matched.
#[must_use]
pub fn redact_reason(reason: &str) -> std::borrow::Cow<'_, str> {
    const MARK: &str = "<redacted>";
    let lower = reason.to_ascii_lowercase();
    if !lower.contains("x-amz-") {
        return std::borrow::Cow::Borrowed(reason);
    }
    let (b, lb) = (reason.as_bytes(), lower.as_bytes());
    let mut out = String::with_capacity(reason.len());
    let mut i = 0;
    while i < b.len() {
        // A presigned URL: keep scheme, host and path, drop the query.
        if lb[i..].starts_with(b"http://") || lb[i..].starts_with(b"https://") {
            let end = (i..b.len()).find(|&j| url_end(b[j])).unwrap_or(b.len());
            let url = &reason[i..end];
            match url.find('?') {
                Some(q) if lower[i + q..end].contains("x-amz-") => {
                    out.push_str(&url[..=q]);
                    out.push_str(MARK);
                }
                _ => out.push_str(url),
            }
            i = end;
            continue;
        }
        // A bare signature or credential parameter outside a URL.
        let key = [&b"x-amz-signature="[..], &b"x-amz-credential="[..]]
            .into_iter()
            .find(|k| lb[i..].starts_with(k));
        if let Some(k) = key {
            out.push_str(&reason[i..i + k.len()]);
            out.push_str(MARK);
            i += k.len();
            while i < b.len() && b[i] != b'&' && !url_end(b[i]) {
                i += 1;
            }
            continue;
        }
        let n = reason[i..].chars().next().map_or(1, char::len_utf8);
        out.push_str(&reason[i..i + n]);
        i += n;
    }
    std::borrow::Cow::Owned(out)
}

/// Whether lowercase `hay` contains `word` with no ASCII letter or digit on either side.
fn has_word(hay: &str, word: &str) -> bool {
    let alnum = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    hay.match_indices(word).any(|(i, _)| {
        !alnum(hay[..i].chars().next_back()) && !alnum(hay[i + word.len()..].chars().next())
    })
}

/// The class of a failed job's `reason` ([`FAILURE_PATTERNS`]): the one classifier the CLI and
/// Mission Control share, so a row's [`LedgerRow::reason_class`] and an old row's computed
/// class agree.
#[must_use]
pub fn classify_failure(text: &str) -> ReasonClass {
    let hay = text.to_ascii_lowercase();
    FAILURE_PATTERNS
        .iter()
        .find(|(_, pats)| {
            pats.iter().any(
                |p| match p.strip_prefix('<').and_then(|p| p.strip_suffix('>')) {
                    Some(word) => has_word(&hay, word),
                    None => hay.contains(p),
                },
            )
        })
        .map_or(ReasonClass::Unknown, |(class, _)| *class)
}

wire_enum! {
    /// Where a capability's decisions go.
    pub enum LiveStatus {
        Live = "live",
        Shadow = "shadow",
        LoggedOnly = "logged_only",
    }
}

wire_enum! {
    /// Runtime mode of a capability.
    pub enum CapabilityMode {
        Shadow = "shadow",
        Armed = "armed",
    }
}

wire_enum! {
    /// Ledger row kind.
    pub enum LedgerKind {
        Experiment = "experiment",
        Rebaseline = "rebaseline",
        Correction = "correction",
        /// An operator moved the model's champion back to `generation`
        /// (`POST /v1/projects/{p}/rollback`, operator key only).
        Rollback = "rollback",
    }
}

wire_enum! {
    /// Outcome of a generation promotion decision.
    pub enum PromotionOutcome {
        Promoted = "promoted",
        RejectedDidNotBeatChampion = "rejected_did_not_beat_champion",
        RejectedLockboxGate = "rejected_lockbox_gate",
        RejectedLiveGuard = "rejected_live_guard",
        Held = "held",
        Unseeded = "unseeded",
    }
}

wire_enum! {
    /// Why the Elo reference moved.
    pub enum AnnotationKind {
        LockboxUpgraded = "lockbox_upgraded",
        CapabilityAdded = "capability_added",
        ArchChanged = "arch_changed",
        /// A head left the project's head set: its chain stopped counting
        /// ([`HeadSetChange::Dropped`]).
        CapabilityDropped = "capability_dropped",
    }
}

wire_enum! {
    /// How the spec's head set changed for one capability ([`LedgerRow::head_set`] on a
    /// [`LedgerKind::Rebaseline`] row, written by Mission Control when a new spec version's
    /// `spec::head_map` against the champion's spec lists the head as added or dropped).
    pub enum HeadSetChange {
        /// The head is new (or changed type): any old chain of that name stops; its chain
        /// starts at its first promotion, at the current project Elo.
        Added = "added",
        /// The head left the spec (or changed type): its chain stops counting toward project
        /// Elo from this row on; project Elo does not move.
        Dropped = "dropped",
    }
}

wire_object! {
    /// One capability of the project's model, as declared by the project's `OpsCapability`
    /// registry.
    pub struct CapabilityEntry ("capability") {
        id: String,
        kind: String,
        /// Env/config flag that arms it (e.g. `ENABLE_LATE_ORDER_SMS`).
        write_flag: String,
        /// Model head backing it (`None` = not model-backed yet).
        head: Option<String>,
        /// Lockbox metric label (e.g. `turn_roc_auc`).
        metric: Option<String>,
        direction: Direction,
        /// Elo anchor (score worth 1000).
        anchor: f64,
        ceiling: Option<f64>,
        primary: bool,
        /// What decides it live when the model head is not armed (e.g. `parser OR old 6-head`).
        decided_by: Option<String>,
        mode: CapabilityMode,
        live_status: Option<LiveStatus>,
    }
}

wire_object! {
    /// The project's one business outcome (Bitter-Lesson pilot): the reward the model is
    /// trained to move, learned from joined future outcomes with no hand shaping. Capability
    /// heads are auxiliaries. Example for a field-services project: `booked_measures`, revenue per lead.
    pub struct OutcomeSpec ("manifest.outcome") {
        name: String,
        metric: String,
        direction: Direction,
        unit: String,
        /// How long after a decision the outcome is known (join window).
        horizon_secs: u64,
    }
}

wire_object! {
    /// The project's one model and its capabilities. Mission Control upserts project + model +
    /// capabilities from it.
    pub struct CapabilityManifest ("manifest") {
        schema: u32,
        project: String,
        /// The one named model (e.g. `Glassy`).
        model: String,
        display_name: Option<String>,
        sdk_version: String,
        capabilities: Vec<CapabilityEntry>,
        /// The project-level reward (`None` until declared).
        outcome: Option<OutcomeSpec>,
    }
}

wire_enum! {
    /// Health of one check.
    pub enum HealthStatus {
        Ok = "ok",
        Warn = "warn",
        Fail = "fail",
        Skip = "skip",
    }
}

wire_object! {
    /// Observation drift of the live feature stream (was `/rl/mind` `last_drift`).
    pub struct DriftPulse ("observation.runtime.drift") {
        samples_observed: u64,
        nan_or_inf_slots: u32,
        dropout_slots: u32,
        unexpected_active_slots: u32,
        sigma_drift_slots: u32,
        max_z_score: f64,
        worst_slot: u32,
        /// Bitmask of tripped slots (low 64).
        tripped_mask: u64,
        /// The runtime's drift alarm is raised: any slot tripped or carrying NaN/Inf.
        alarm: bool,
    }
}

wire_object! {
    /// Decision/reward join health (was `/rl/mind` `reward_join`).
    pub struct RewardJoinPulse ("observation.runtime.reward_join") {
        decisions_logged: u64,
        rewards_joined: u64,
        joined_rate: f64,
    }
}

wire_object! {
    /// Serving runtime telemetry (was `/rl/mind` `telemetry`).
    pub struct RuntimeReport ("observation.runtime") {
        sdk_version: String,
        loaded: bool,
        champion_generation: u64,
        /// Feature schema hash, `0x`-prefixed hex.
        schema_hash: String,
        obs_dim: u64,
        total_steps: u64,
        active_entities: u64,
        reloads: u64,
        val_score: Option<f64>,
        drift: Option<DriftPulse>,
        reward_join: Option<RewardJoinPulse>,
    }
}

wire_object! {
    pub struct HeadCard ("observation.model_card.head") {
        index: u64,
        name: String,
        continuous: bool,
        unit: String,
        action_labels: Vec<String>,
    }
}

wire_object! {
    pub struct FeatureCard ("observation.model_card.feature") {
        slot: u64,
        name: String,
        label: String,
        unit: String,
        min: Option<f64>,
        max: Option<f64>,
    }
}

wire_object! {
    /// What the model reads and decides (was `/rl/mind` `model_card`).
    pub struct ModelCardReport ("observation.model_card") {
        title: String,
        description: String,
        heads: Vec<HeadCard>,
        features: Vec<FeatureCard>,
    }
}

wire_object! {
    pub struct HeadChoice ("observation.decision.head") {
        head: u64,
        chosen_action: i64,
        continuous_value: Option<f64>,
        confidence: Option<f64>,
        margin: Option<f64>,
        runner_up: Option<i64>,
    }
}

wire_object! {
    pub struct DriverAttribution ("observation.decision.driver") {
        slot: u64,
        value: f64,
        attribution: f64,
    }
}

wire_object! {
    /// One recent live decision (was `/rl/mind` `recent_traces`).
    pub struct DecisionSample ("observation.decision") {
        ts_ms: i64,
        decision_seq: u64,
        entity_id: Option<u64>,
        heads: Vec<HeadChoice>,
        top_drivers: Vec<DriverAttribution>,
        state_delta: Option<f64>,
        outcome: Option<f64>,
    }
}

wire_object! {
    /// A project metric worth watching: KPIs, monitoring forecasts (was scorecard and
    /// `/rl/mind` metric cards).
    pub struct RuntimeMetric ("observation.metric") {
        key: String,
        label: String,
        value: f64,
        prev_value: Option<f64>,
        unit: String,
        direction: Direction,
        primary: bool,
        regime: Option<String>,
    }
}

wire_object! {
    /// One health check: drift alarms, autopilot domain checks, process and endpoint probes.
    pub struct HealthCheck ("observation.check") {
        name: String,
        status: HealthStatus,
        detail: String,
    }
}

wire_object! {
    /// Runtime state of one capability.
    pub struct CapabilityPulse ("observation.capability") {
        id: String,
        mode: CapabilityMode,
        armed: bool,
        recent_proposals: u64,
        outcome_count: u64,
        mean_reward: Option<f64>,
        reward_lcb: Option<f64>,
        arm_ready: bool,
        /// `0` = never proposed.
        last_proposed_ms: u64,
        /// Summary of the last proposal.
        last_proposal: Option<String>,
    }
}

wire_enum! {
    /// What an [`ArtifactRef`] points at.
    pub enum ArtifactKind {
        /// A model checkpoint (candidate or champion).
        Model = "model",
        /// A sealed lockbox manifest ([`LockboxManifest`]).
        Lockbox = "lockbox",
        /// One sealed lockbox shard.
        LockboxShard = "lockbox_shard",
        /// Eval output (scores, predictions, reports).
        EvalOutput = "eval_output",
        Dataset = "dataset",
        Other = "other",
    }
}

wire_object! {
    /// An object in R2, the source of truth. Events reference artifacts only this way, never
    /// by local path. Content-addressed objects live at [`blob_key`]; sealed lockbox manifests
    /// at [`lockbox_manifest_key`].
    pub struct ArtifactRef ("artifact") {
        /// R2 bucket (`None` = the fleet default bucket). Lets an event point at bytes that
        /// already live in a project bucket (e.g. a published champion) without re-uploading.
        bucket: Option<String>,
        /// R2 object key (no bucket, no scheme, no leading `/`).
        key: String,
        /// Lowercase hex SHA-256 of the object bytes.
        sha256: String,
        bytes: u64,
        kind: ArtifactKind,
    }
}

wire_object! {
    /// One shard of a sealed lockbox.
    pub struct LockboxShard ("lockbox.shard") {
        /// Shard file name (hashed into the lockbox version).
        name: String,
        artifact: ArtifactRef,
    }
}

wire_object! {
    /// A sealed lockbox, stored once at [`lockbox_manifest_key`] of its version id. Any eval is
    /// reproducible by fetching it by version id.
    pub struct LockboxManifest ("lockbox") {
        schema: u32,
        /// `<project>/<capability>@<hash8>`.
        version_id: String,
        project: String,
        capability: String,
        split_def: String,
        sealed_ms: i64,
        shards: Vec<LockboxShard>,
    }
}

/// Most points a ledger row's training curve keeps.
pub const MAX_CURVE_POINTS: usize = 40;

wire_object! {
    /// One epoch of a training curve.
    pub struct CurvePoint ("curve.point") {
        epoch: u32,
        train_loss: f64,
        /// Mean derived val metric over heads (higher is better).
        val_metric: Option<f64>,
        wall_secs: Option<f64>,
    }
}

/// Keep at most [`MAX_CURVE_POINTS`] evenly spaced points (always the first and last).
#[must_use]
pub fn thin_curve(points: &[CurvePoint]) -> Vec<CurvePoint> {
    let n = points.len();
    if n <= MAX_CURVE_POINTS {
        return points.to_vec();
    }
    (0..MAX_CURVE_POINTS)
        .map(|i| points[i * (n - 1) / (MAX_CURVE_POINTS - 1)].clone())
        .collect()
}

/// Content-addressed R2 key for an object with this SHA-256: `blobs/sha256/<sha256>`.
#[must_use]
pub fn blob_key(sha256: &str) -> String {
    format!("blobs/sha256/{sha256}")
}

/// R2 key of a sealed lockbox manifest: `lockboxes/<version_id>/manifest.json`.
#[must_use]
pub fn lockbox_manifest_key(version_id: &str) -> String {
    format!("lockboxes/{version_id}/manifest.json")
}

wire_enum! {
    /// Phase of a training/sweep/eval run.
    pub enum RunPhase {
        Started = "started",
        Finished = "finished",
        Failed = "failed",
        Canceled = "canceled",
    }
}

wire_enum! {
    /// What an [`EvalReport`] reports.
    pub enum EvalKind {
        /// A lockbox eval (candidate and/or re-scored incumbent).
        Lockbox = "lockbox",
        /// The incumbent re-scored on a new lockbox version.
        Rebaseline = "rebaseline",
    }
}

wire_object! {
    /// A run started or ended (training job, sweep trial, local eval run).
    pub struct RunEvent ("run") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        run_id: String,
        phase: RunPhase,
        /// `train`, `sweep`, `eval`, ...
        kind: String,
        job_id: Option<String>,
        /// Training mode for train runs (`wt02`, `ppo-cabi`, ...).
        mode: Option<String>,
        duration_secs: Option<u64>,
        /// Run config: the canonical `TrainJobSpec` JSON for train runs (checked by
        /// [`RunEvent::validate`]), free-form JSON for others.
        config: Option<String>,
        /// Produced artifacts in R2 (models, eval outputs).
        artifacts: Vec<ArtifactRef>,
        /// Result metrics (val score, loss, ...).
        result: Vec<RuntimeMetric>,
        detail: Option<String>,
        /// The sweep this run belongs to (`Job::sweep`).
        sweep_id: Option<String>,
        /// The [`DatasetEvent::version_id`] it trained on.
        dataset_version: Option<String>,
        /// The project's capability manifest (attached by the SDK).
        manifest: Option<CapabilityManifest>,
    }
}

wire_object! {
    /// A dataset version was built and its lockbox sealed (posted by the SDK Dataset builder).
    /// Watt keeps the latest per model (`GET /v1/projects/{p}/datasets/latest`) and `/plan`
    /// reads `n_records` and `manifest_url` from it.
    pub struct DatasetEvent ("dataset") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        /// Content id of the train/val manifest (`sha256[..16]`).
        version_id: String,
        /// `r2://<bucket>/<key>` that `TrainJobSpec.dataset_manifest_url` points at.
        manifest_url: String,
        manifest: ArtifactRef,
        /// Sealed lockbox version ([`lockbox_manifest_key`]); never readable by training.
        lockbox_version_id: String,
        /// The sealed lockbox manifest in R2.
        lockbox: ArtifactRef,
        n_records: u64,
        n_train: u64,
        n_val: u64,
        n_lockbox: u64,
        /// Validation is the published records with `ts_ms >= val_from_ms`
        /// (`Wt02TrainConfig::val_from_ms`).
        val_from_ms: i64,
        /// Distinct entities (tenants).
        n_entities: u64,
        /// Head names in label order (one per capability with an outcome).
        heads: Vec<String>,
        /// Observation width.
        obs_dim: u32,
        /// Text embedding width (`0` = none).
        emb_dim: u32,
        /// Tape codec schema hash (hex).
        schema_hash: String,
        /// First and last event timestamps.
        first_ts_ms: i64,
        last_ts_ms: i64,
        capability_manifest: Option<CapabilityManifest>,
        /// [`crate::spec::ProjectSpec::version_id`] the tape was built for (labels, heads).
        spec_version: Option<String>,
        /// The spec JSON in R2 (`r2://blobs/sha256/<sha>`), staged for `watt-train --spec`.
        spec_ref: Option<String>,
    }
}

wire_object! {
    /// Live behaviour observed since the previous report: what `/rl/mind`, scorecards, drift
    /// alarms and autopilot JSON used to serve. Rides on [`EvalReport`] and
    /// [`ChampionInstalled`].
    pub struct LiveObservation ("observation") {
        /// Start of the observed window (`None` = since process start).
        since_ms: Option<i64>,
        capabilities: Vec<CapabilityPulse>,
        runtime: Option<RuntimeReport>,
        model_card: Option<ModelCardReport>,
        /// At most [`MAX_RECENT_DECISIONS`].
        recent_decisions: Vec<DecisionSample>,
        /// At most [`MAX_METRICS`].
        metrics: Vec<RuntimeMetric>,
        /// At most [`MAX_CHECKS`].
        checks: Vec<HealthCheck>,
    }
}

/// Bound on [`LiveObservation::recent_decisions`].
pub const MAX_RECENT_DECISIONS: usize = 64;
/// Bound on [`LiveObservation::metrics`].
pub const MAX_METRICS: usize = 256;
/// Bound on [`LiveObservation::checks`].
pub const MAX_CHECKS: usize = 128;

wire_object! {
    /// A project-run lockbox eval or rebaseline: its ledger rows, plus live observations since
    /// the last report.
    pub struct EvalReport ("eval") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        run_id: String,
        kind: EvalKind,
        /// Experiment rows (one per capability scored) and/or rebaseline rows. Mission Control
        /// appends them to the ledger (idempotent on `row_id`).
        rows: Vec<LedgerRow>,
        /// The sealed lockbox manifest the eval pulled (by version id).
        lockbox: Option<ArtifactRef>,
        /// The candidate model scored.
        candidate: Option<ArtifactRef>,
        /// Eval outputs (scores, predictions, reports).
        outputs: Vec<ArtifactRef>,
        observed: Option<LiveObservation>,
        /// The project's capability manifest (attached by the SDK).
        manifest: Option<CapabilityManifest>,
    }
}

wire_object! {
    /// Production actually loaded a champion (posted by the champion watcher).
    pub struct ChampionInstalled ("champion") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        generation: u64,
        /// SHA-256 of the bytes production loaded.
        sha256: String,
        /// The champion artifact in R2 (its `sha256` must equal `sha256`).
        artifact: Option<ArtifactRef>,
        arch: Option<String>,
        host: Option<String>,
        previous_generation: Option<u64>,
        previous_sha256: Option<String>,
        /// Where it came from (champion manifest URL, `local`, ...).
        source: Option<String>,
        observed: Option<LiveObservation>,
    }
}

/// Largest `payload` of a [`ProposalEvent`] (bytes).
pub const MAX_PROPOSAL_PAYLOAD: usize = 16 * 1024;

wire_object! {
    /// One proposed action of a capability (posted when proposed). Watt serves the review
    /// queue from these (`GET /v1/projects/{p}/capabilities/{id}/proposals`).
    pub struct ProposalEvent ("proposal") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        capability: String,
        /// Stable id (the capability's dedupe key).
        proposal_id: String,
        /// What the proposal is about (e.g. a conversation or customer id).
        entity_ref: Option<String>,
        summary: String,
        /// The proposal payload as compact JSON, at most [`MAX_PROPOSAL_PAYLOAD`] bytes.
        payload: Option<String>,
        policy_score: Option<f64>,
        decision_seq: Option<u64>,
        mode: CapabilityMode,
    }
}

wire_object! {
    /// A proposal was labeled or its outcome/reward joined (posted when that happens).
    pub struct ProposalOutcomeEvent ("proposal_outcome") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        capability: String,
        proposal_id: String,
        /// Reviewer label (e.g. `approve`, `reject`, `wrong_customer`).
        label: Option<String>,
        reward: Option<f64>,
        reviewer: Option<String>,
    }
}

wire_object! {
    /// One row of a per-entity eval output: the line format of an `EvalReport.outputs`
    /// artifact (kind `eval_output`, JSONL in R2). Use it for per-thread alert evals and the
    /// like, instead of inlining rows in events.
    pub struct EvalSample ("eval_sample") {
        capability: String,
        /// The thing scored (e.g. a conversation id).
        entity_ref: String,
        /// Customer / tenant label for display.
        customer: Option<String>,
        prediction: f64,
        label: Option<f64>,
        /// The live decision path's prediction on the same row.
        baseline: Option<f64>,
        /// `match`, `model_only`, `baseline_only`, ... (free-form comparison bucket).
        comparison: Option<String>,
        review_url: Option<String>,
    }
}

wire_object! {
    /// A capability's write flag flipped or its mode changed.
    pub struct CapabilityModeChanged ("capability_mode") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        capability: String,
        write_flag: Option<String>,
        from_mode: Option<CapabilityMode>,
        to_mode: CapabilityMode,
        armed: bool,
        /// Shadow / live flips of where the capability's decisions go.
        from_live_status: Option<LiveStatus>,
        to_live_status: Option<LiveStatus>,
        /// Who or what flipped it (operator, deploy, autopilot).
        actor: Option<String>,
        reason: Option<String>,
    }
}

wire_object! {
    /// One append-only ledger v2 row. Which fields are required depends on `kind`
    /// ([`LedgerRow::validate`]).
    pub struct LedgerRow ("ledger_row") {
        schema: u32,
        kind: LedgerKind,
        /// Idempotency key ([`LedgerRow::compute_row_id`]); Mission Control fills it when absent.
        row_id: Option<String>,
        ts_ms: i64,
        project: String,
        model: String,
        capability: String,
        // experiment
        run_id: Option<String>,
        generation: Option<u64>,
        experiment_seq: Option<u64>,
        verdict: Option<Verdict>,
        arch: Option<String>,
        score: Option<f64>,
        baseline: Option<f64>,
        ceiling: Option<f64>,
        direction: Option<Direction>,
        metric_desc: Option<String>,
        job_id: Option<String>,
        live_baseline: Option<f64>,
        live_status: Option<LiveStatus>,
        notes: Option<String>,
        /// `<project>/<capability>@<hash8>`.
        lockbox: Option<String>,
        intelligence_elo: Option<f64>,
        /// Lockbox metric label (e.g. `turn_roc_auc`).
        metric: Option<String>,
        /// Labelled lockbox rows scored.
        rows: Option<u64>,
        /// The leak guard flagged an implausibly perfect score.
        leak_suspected: Option<bool>,
        /// What the live decision path is (e.g. `parser OR old 6-head`).
        live_baseline_name: Option<String>,
        /// The incumbent re-scored on the same lockbox in this eval.
        incumbent_score: Option<f64>,
        /// Paired lower confidence bound vs the incumbent, when a gate ran.
        lcb: Option<f64>,
        // rebaseline
        old_lockbox: Option<String>,
        new_lockbox: Option<String>,
        incumbent_generation: Option<u64>,
        incumbent_score_old: Option<f64>,
        incumbent_score_new: Option<f64>,
        /// Backfill: apply just before the promoted row with this `experiment_seq`.
        applies_before_seq: Option<u64>,
        /// `auto` or `backfill`.
        source: Option<String>,
        // correction
        corrects_experiment_seq: Option<u64>,
        /// Narrow a correction to the row with this `run_id` (seq may repeat).
        corrects_run_id: Option<String>,
        corrected_verdict: Option<Verdict>,
        reason: Option<String>,
        /// Reproducibility (invariant 12): dataset, spec, seed and model of the job.
        dataset_version: Option<String>,
        spec_version: Option<String>,
        seed: Option<u64>,
        model_sha256: Option<String>,
        /// The planner-built job (canonical `TrainJobSpec` JSON), for the meta-optimizer.
        job_spec: Option<String>,
        /// Hardware the job ran on (e.g. `rtx4090`, `m3-max`).
        hardware: Option<String>,
        gpu_minutes: Option<f64>,
        /// Per-epoch train/val curve, at most [`MAX_CURVE_POINTS`].
        curve: Vec<CurvePoint>,
        /// The packed candidate the row scores ([`crate::spec::JobEval::candidate`]); omitted
        /// for a single-model job.
        candidate: Option<String>,
        /// The planner's probability of picking this job's config for its slot
        /// (`PlannedJob::propensity`, an exploring [`crate::meta::select_logged`]); `1` for a
        /// deterministic slot. Omitted when the sweep did not explore.
        propensity: Option<f64>,
        /// The sweep's full candidate set ([`crate::meta::candidate_set_json`]) the job was
        /// picked from; omitted when not logged.
        candidate_set: Option<String>,
        /// Rebaseline only: the spec's head set changed for `capability` ([`HeadSetChange`]);
        /// `reason` (e.g. `outcome set changed`) is required, the lockbox fields are not.
        /// Omitted when unset.
        head_set: Option<HeadSetChange>,
        /// `failed` rows only: the class of `reason` ([`classify_failure`]). Omitted when unset
        /// (every other row, and failed rows written before it existed).
        reason_class: Option<ReasonClass>,
        /// The job's auxiliary training target ([`crate::spec::JobEval::teacher`], e.g.
        /// `live`). Omitted when unset.
        teacher: Option<String>,
        /// Positive labels among `rows` (bool heads; [`crate::spec::OutcomeEval::positives`]).
        /// Omitted when unset.
        positives: Option<u64>,
        /// Labels off the most common value (number heads;
        /// [`crate::spec::OutcomeEval::off_mode`]). Omitted when unset.
        off_mode: Option<u64>,
        /// Run context (raw identifiers, never hand factors): the machine the job ran on
        /// (e.g. `aspen-005`). Omitted when unset.
        node: Option<String>,
        /// The compute device, free-form (e.g. `cuda RTX 4090`, `metal M1`). Omitted when unset.
        device: Option<String>,
        /// The trainer build that ran the job (e.g. a git sha). Omitted when unset.
        trainer_build: Option<String>,
        /// The simulator the job trained against, `<id>@<sha>` (e.g. `watt_fleet_sim@1a2b3c4`).
        /// Omitted when unset.
        simulator: Option<String>,
        /// The training dataset's time span, last event minus first, in ms. Omitted when unset.
        dataset_span_ms: Option<i64>,
        /// Which policy chose this candidate in a sweep's A/B split: `meta` (the champion's
        /// `propose`) or `heuristic` (the planner's ranking); with [`Self::propensity`] it makes
        /// Meta vs heuristic a paired comparison inside one job. Omitted when unset.
        chooser: Option<String>,
        /// Per factor of the factored config act, the chooser's probability of that factor's
        /// choice (given the factors drawn before it), in the planner's knob order
        /// (`watt_rl_sdk::meta_rank::KNOBS`; `1` for a knob it does not choose): what
        /// `meta_rank::propose` returns as `Proposal::propensities`. The per-factor IPS of
        /// the config act reads it ([`crate::score::factored_value`]); a heuristic-planned
        /// job derives its per-factor propensities from [`Self::candidate_set`] instead.
        /// Omitted when unset.
        propensities: Option<Vec<f64>>,
    }
}

wire_object! {
    /// `POST /v1/projects/{project}/rollback` (operator key only): point `model`'s champion back
    /// to `to_generation`. Mission Control ledgers it as a [`LedgerKind::Rollback`] row
    /// (`generation` = `to_generation`, `reason`); [`incumbents`] folds it.
    pub struct RollbackRequest ("rollback") {
        schema: u32,
        model: String,
        to_generation: u64,
        reason: String,
    }
}

impl RollbackRequest {
    #[must_use]
    pub fn new(model: &str, to_generation: u64, reason: &str) -> Self {
        Self {
            schema: WIRE_SCHEMA_VERSION,
            model: model.to_string(),
            to_generation,
            reason: reason.to_string(),
        }
    }

    /// # Errors
    /// A wrong schema version or an empty model or reason.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        const C: &str = "rollback";
        check_schema(C, self.schema)?;
        non_empty(C, "model", &self.model)?;
        non_empty(C, "reason", &self.reason)
    }
}

wire_object! {
    /// Per-capability part of a [`PromotionEvent`].
    pub struct PromotionCapability ("promotion.capability") {
        capability: String,
        /// Score to beat (better of re-scored incumbent and live path).
        bar: Option<f64>,
        candidate: f64,
        beat: bool,
        regressed: bool,
        lockbox: Option<String>,
        /// Paired LCB when a gate ran.
        lcb: Option<f64>,
    }
}

wire_object! {
    /// A `promote_generation` decision.
    pub struct PromotionEvent ("promotion") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        run_id: String,
        job_id: Option<String>,
        outcome: PromotionOutcome,
        verdict: Verdict,
        /// New generation when promoted, else the incumbent's.
        generation: u64,
        display_name: String,
        arch: String,
        /// Chained project Elo after the decision.
        project_elo: f64,
        /// The champion artifact in R2 (promoted generations).
        champion: Option<ArtifactRef>,
        capabilities: Vec<PromotionCapability>,
        /// Chained Elo per capability after the decision.
        capability_elos: Vec<CapabilityElo>,
        /// The project's capability manifest (attached by the SDK).
        manifest: Option<CapabilityManifest>,
    }
}

wire_object! {
    pub struct CapabilityElo ("elo.capability") {
        capability: String,
        elo: f64,
    }
}

wire_object! {
    /// One point of the project Elo line (one per promoted generation).
    pub struct EloPoint ("elo.point") {
        generation: u64,
        ts_ms: i64,
        /// `<Model> Gen N`.
        display_name: String,
        arch: String,
        /// Mean of the capability chains.
        elo: f64,
        capabilities: Vec<CapabilityElo>,
    }
}

wire_object! {
    /// Why the reference moved. Fields used per kind: `lockbox_upgraded` (capability,
    /// old_lockbox, new_lockbox, linked), `capability_added` (capability, entry_elo),
    /// `arch_changed` (from, to).
    pub struct EloAnnotation ("elo.annotation") {
        ts_ms: i64,
        generation: u64,
        kind: AnnotationKind,
        capability: Option<String>,
        old_lockbox: Option<String>,
        new_lockbox: Option<String>,
        linked: Option<bool>,
        entry_elo: Option<f64>,
        from: Option<String>,
        to: Option<String>,
    }
}

wire_object! {
    /// Where one capability's chain stands.
    pub struct CapabilityChain ("elo.chain") {
        capability: String,
        chained_elo: f64,
        incumbent_score: f64,
        lockbox: Option<String>,
        generation: u64,
    }
}

wire_object! {
    /// Chain-linked Elo history of one project model ([`elo_history`]).
    pub struct EloHistory ("elo") {
        project: String,
        model: String,
        points: Vec<EloPoint>,
        annotations: Vec<EloAnnotation>,
        chains: Vec<CapabilityChain>,
    }
}

wire_object! {
    /// One capability in a [`ProjectView`].
    pub struct CapabilityView ("project.capability") {
        id: String,
        kind: String,
        write_flag: String,
        head: Option<String>,
        metric: Option<String>,
        direction: Direction,
        primary: bool,
        decided_by: Option<String>,
        live_status: Option<LiveStatus>,
        mode: CapabilityMode,
        armed: bool,
        /// Champion's lockbox score.
        lockbox_score: Option<f64>,
        lockbox: Option<String>,
        live_baseline: Option<f64>,
        beats_live_path: Option<bool>,
        generation: Option<u64>,
        chained_elo: Option<f64>,
        outcome_count: u64,
        mean_reward: Option<f64>,
        reward_lcb: Option<f64>,
        arm_ready: bool,
        last_proposed_ms: u64,
        /// Proposals in the latest observation window.
        recent_proposals: u64,
    }
}

wire_object! {
    /// Everything Grafana shows for one project model ([`project_view`]).
    pub struct ProjectView ("project") {
        project: String,
        model: String,
        display_name: Option<String>,
        generation: u64,
        /// `<Model> Gen N`.
        generation_name: String,
        arch: Option<String>,
        elo: Option<f64>,
        /// Generation production actually loaded (latest [`ChampionInstalled`]).
        serving_generation: Option<u64>,
        champion_sha256: Option<String>,
        champion_installed_ms: Option<i64>,
        host: Option<String>,
        last_eval_ms: Option<i64>,
        /// Experiment **ledger rows** (one per judged head per job, plus failed-job rows); not
        /// jobs, see `runs`. Wire name kept for compatibility.
        experiments: u64,
        /// Distinct jobs ([`run_key`]; a row with no id counts alone). `None` from a Mission
        /// Control that predates it.
        runs: Option<u64>,
        /// Distinct live promotions: one per (generation, job), not one per judged head.
        promoted: u64,
        capabilities: Vec<CapabilityView>,
        /// From the latest live observation (eval report or champion install).
        runtime: Option<RuntimeReport>,
        metrics: Vec<RuntimeMetric>,
        checks: Vec<HealthCheck>,
    }
}

impl EloHistory {
    /// The latest point.
    #[must_use]
    pub fn latest(&self) -> Option<&EloPoint> {
        self.points.last()
    }

    /// The chain of one capability.
    #[must_use]
    pub fn chain(&self, capability: &str) -> Option<&CapabilityChain> {
        self.chains.iter().find(|c| c.capability == capability)
    }
}

// ---------------------------------------------------------------------------------------------
// Validation and ids
// ---------------------------------------------------------------------------------------------

fn need<T>(v: Option<&T>, ctx: &'static str, field: &str) -> Result<(), crate::SchemaError> {
    if v.is_some() {
        Ok(())
    } else {
        Err(crate::SchemaError::new(
            ctx,
            field,
            "required for this kind",
        ))
    }
}

fn check_schema(ctx: &'static str, v: u32) -> Result<(), crate::SchemaError> {
    if v == WIRE_SCHEMA_VERSION {
        Ok(())
    } else {
        Err(crate::SchemaError::new(
            ctx,
            "schema",
            format!("unsupported version {v}"),
        ))
    }
}

fn non_empty(ctx: &'static str, field: &str, v: &str) -> Result<(), crate::SchemaError> {
    if v.trim().is_empty() {
        Err(crate::SchemaError::new(ctx, field, "must not be empty"))
    } else {
        Ok(())
    }
}

impl LedgerRow {
    /// An empty row of `kind` (all optional fields unset).
    #[must_use]
    pub fn new(kind: LedgerKind, project: &str, model: &str, capability: &str) -> Self {
        Self {
            schema: WIRE_SCHEMA_VERSION,
            kind,
            row_id: None,
            ts_ms: 0,
            project: project.to_string(),
            model: model.to_string(),
            capability: capability.to_string(),
            run_id: None,
            generation: None,
            experiment_seq: None,
            verdict: None,
            arch: None,
            score: None,
            baseline: None,
            ceiling: None,
            direction: None,
            metric_desc: None,
            job_id: None,
            live_baseline: None,
            live_status: None,
            notes: None,
            lockbox: None,
            intelligence_elo: None,
            metric: None,
            rows: None,
            leak_suspected: None,
            live_baseline_name: None,
            incumbent_score: None,
            lcb: None,
            old_lockbox: None,
            new_lockbox: None,
            incumbent_generation: None,
            incumbent_score_old: None,
            incumbent_score_new: None,
            applies_before_seq: None,
            source: None,
            corrects_experiment_seq: None,
            corrects_run_id: None,
            corrected_verdict: None,
            reason: None,
            dataset_version: None,
            spec_version: None,
            seed: None,
            model_sha256: None,
            job_spec: None,
            hardware: None,
            gpu_minutes: None,
            curve: Vec::new(),
            candidate: None,
            propensity: None,
            candidate_set: None,
            head_set: None,
            reason_class: None,
            teacher: None,
            positives: None,
            off_mode: None,
            node: None,
            device: None,
            trainer_build: None,
            simulator: None,
            dataset_span_ms: None,
            chooser: None,
            propensities: None,
        }
    }

    /// Per-kind required fields.
    ///
    /// # Errors
    /// The first missing or invalid field.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        const C: &str = "ledger_row";
        check_schema(C, self.schema)?;
        non_empty(C, "project", &self.project)?;
        non_empty(C, "model", &self.model)?;
        if self.curve.len() > MAX_CURVE_POINTS {
            return Err(crate::SchemaError::new(
                C,
                "curve",
                format!("at most {MAX_CURVE_POINTS} points (thin_curve)"),
            ));
        }
        let failed = self.kind == LedgerKind::Experiment && self.verdict == Some(Verdict::Failed);
        if self.reason_class.is_some() && !failed {
            return Err(crate::SchemaError::new(
                C,
                "reason_class",
                "set only on failed experiment rows",
            ));
        }
        match self.kind {
            LedgerKind::Experiment => {
                need(self.generation.as_ref(), C, "generation")?;
                need(self.experiment_seq.as_ref(), C, "experiment_seq")?;
                need(self.verdict.as_ref(), C, "verdict")?;
                if self.verdict == Some(Verdict::Failed) {
                    need(self.reason.as_ref(), C, "reason")?;
                } else {
                    need(self.score.as_ref(), C, "score")?;
                }
                need(self.baseline.as_ref(), C, "baseline")?;
                need(self.direction.as_ref(), C, "direction")?;
            }
            LedgerKind::Rebaseline if self.head_set.is_some() => {
                need(self.reason.as_ref(), C, "reason")?;
                if self.applies_before_seq.is_some() {
                    return Err(crate::SchemaError::new(
                        C,
                        "applies_before_seq",
                        "a head-set change applies where it is written (no backfill)",
                    ));
                }
            }
            LedgerKind::Rebaseline => {
                need(self.new_lockbox.as_ref(), C, "new_lockbox")?;
                need(self.incumbent_score_new.as_ref(), C, "incumbent_score_new")?;
                if !self.incumbent_score_new.is_some_and(f64::is_finite) {
                    return Err(crate::SchemaError::new(
                        C,
                        "incumbent_score_new",
                        "must be finite",
                    ));
                }
            }
            LedgerKind::Rollback => {
                need(self.generation.as_ref(), C, "generation")?;
                need(self.reason.as_ref(), C, "reason")?;
            }
            LedgerKind::Correction => {
                need(
                    self.corrects_experiment_seq.as_ref(),
                    C,
                    "corrects_experiment_seq",
                )?;
                need(self.corrected_verdict.as_ref(), C, "corrected_verdict")?;
            }
        }
        Ok(())
    }

    /// Deterministic idempotency key: FNV-1a 64 of the row's JSON without `row_id`, as 16 hex
    /// digits. A spooled row replayed twice gets the same id.
    #[must_use]
    pub fn compute_row_id(&self) -> String {
        let mut r = self.clone();
        r.row_id = None;
        format!("{:016x}", crate::hash::fnv1a_64(r.to_json().as_bytes()))
    }

    /// Set `row_id` when unset.
    #[must_use]
    pub fn with_row_id(mut self) -> Self {
        if self.row_id.is_none() {
            self.row_id = Some(self.compute_row_id());
        }
        self
    }
}

impl CapabilityManifest {
    /// # Errors
    /// Wrong schema version, empty project/model, duplicate capability ids, or more than one
    /// primary capability.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        const C: &str = "manifest";
        check_schema(C, self.schema)?;
        non_empty(C, "project", &self.project)?;
        non_empty(C, "model", &self.model)?;
        for (i, c) in self.capabilities.iter().enumerate() {
            non_empty(C, "capabilities.id", &c.id)?;
            if self.capabilities[..i].iter().any(|o| o.id == c.id) {
                return Err(crate::SchemaError::new(
                    C,
                    "capabilities",
                    format!("duplicate id `{}`", c.id),
                ));
            }
        }
        if let Some(o) = &self.outcome {
            non_empty(C, "outcome.name", &o.name)?;
            if o.horizon_secs == 0 {
                return Err(crate::SchemaError::new(
                    C,
                    "outcome.horizon_secs",
                    "must be > 0",
                ));
            }
        }
        if self.capabilities.iter().filter(|c| c.primary).count() > 1 {
            return Err(crate::SchemaError::new(
                C,
                "capabilities",
                "more than one primary",
            ));
        }
        Ok(())
    }
}

/// `true` for a dashboard key `<scope>.<name>[.<more>]`: two or more dot-separated segments
/// of lowercase ASCII letters, digits and `_` (e.g. `measure_alert.would_alert_rate`,
/// `llm.health`). Scope is the capability id for capability metrics, else the subsystem.
#[must_use]
pub fn is_dashboard_key(s: &str) -> bool {
    let mut n = 0usize;
    for seg in s.split('.') {
        if seg.is_empty()
            || !seg
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        {
            return false;
        }
        n += 1;
    }
    n >= 2 && s.len() <= 96
}

impl LiveObservation {
    /// An empty observation window starting at `since_ms`.
    #[must_use]
    pub const fn new(since_ms: Option<i64>) -> Self {
        Self {
            since_ms,
            capabilities: Vec::new(),
            runtime: None,
            model_card: None,
            recent_decisions: Vec::new(),
            metrics: Vec::new(),
            checks: Vec::new(),
        }
    }

    /// # Errors
    /// A list over its bound.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        for (field, len, max) in [
            (
                "recent_decisions",
                self.recent_decisions.len(),
                MAX_RECENT_DECISIONS,
            ),
            ("metrics", self.metrics.len(), MAX_METRICS),
            ("checks", self.checks.len(), MAX_CHECKS),
        ] {
            if len > max {
                return Err(crate::SchemaError::new(
                    "observation",
                    field,
                    format!("{len} entries, at most {max}"),
                ));
            }
        }
        for m in &self.metrics {
            if !is_dashboard_key(&m.key) {
                return Err(crate::SchemaError::new(
                    "observation",
                    "metrics.key",
                    format!(
                        "`{}` is not `<scope>.<name>` (lowercase, digits, `_`)",
                        m.key
                    ),
                ));
            }
        }
        for c in &self.checks {
            if !is_dashboard_key(&c.name) {
                return Err(crate::SchemaError::new(
                    "observation",
                    "checks.name",
                    format!(
                        "`{}` is not `<subsystem>.<check>` (lowercase, digits, `_`)",
                        c.name
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// `true` for 64 lowercase hex digits.
#[must_use]
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl ArtifactRef {
    /// # Errors
    /// A bad SHA-256, or a key that looks like a local path or URL (leading `/`, `~`, `..`,
    /// `\\`, a scheme), or is empty.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        const C: &str = "artifact";
        if !is_sha256_hex(&self.sha256) {
            return Err(crate::SchemaError::new(
                C,
                "sha256",
                "must be 64 lowercase hex digits",
            ));
        }
        let k = self.key.as_str();
        if k.is_empty()
            || k.starts_with('/')
            || k.starts_with('~')
            || k.contains("..")
            || k.contains('\\')
            || k.contains("://")
            || k.bytes().any(|b| b < 0x20)
        {
            return Err(crate::SchemaError::new(
                C,
                "key",
                format!("`{k}` is not an R2 object key"),
            ));
        }
        if let Some(b) = &self.bucket {
            if b.is_empty()
                || !b
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'.')
            {
                return Err(crate::SchemaError::new(
                    C,
                    "bucket",
                    format!("`{b}` is not an R2 bucket name"),
                ));
            }
        }
        Ok(())
    }
}

impl LockboxManifest {
    /// # Errors
    /// Wrong schema, empty ids, no shards, a version id not of the form
    /// `<project>/<capability>@<hash8>`, duplicate shard names or a bad shard ref.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        const C: &str = "lockbox";
        check_schema(C, self.schema)?;
        non_empty(C, "project", &self.project)?;
        non_empty(C, "capability", &self.capability)?;
        let prefix = format!("{}/{}@", self.project, self.capability);
        let hash8 = self.version_id.strip_prefix(&prefix).unwrap_or("");
        if hash8.len() != 8
            || !hash8
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(crate::SchemaError::new(
                C,
                "version_id",
                format!("expected `{prefix}<hash8>`"),
            ));
        }
        if self.shards.is_empty() {
            return Err(crate::SchemaError::new(
                C,
                "shards",
                "a sealed lockbox has at least one shard",
            ));
        }
        for (i, sh) in self.shards.iter().enumerate() {
            non_empty(C, "shards.name", &sh.name)?;
            if self.shards[..i].iter().any(|o| o.name == sh.name) {
                return Err(crate::SchemaError::new(
                    C,
                    "shards",
                    format!("duplicate shard `{}`", sh.name),
                ));
            }
            sh.artifact.validate()?;
        }
        Ok(())
    }

    /// The lockbox cutoff: the first timestamp of the lockbox, so the dataset it was sealed
    /// with trained (train + val) on exactly the records with `ts_ms <` this. For a promoted
    /// model this is its **training cutoff** (`JobEval::champion_cutoff_ms` of a later eval).
    /// Read from `split_def`'s `lockbox_from=<ms>` (tape builder, since the powered split),
    /// else the earliest shard name of the tape builder's `<start_ms:015>.wt02` form; `None`
    /// when neither is present (callers fall back to a conservative upper bound, such as the
    /// model's promotion time).
    #[must_use]
    pub fn lockbox_from_ms(&self) -> Option<i64> {
        let from_def = self.split_def.split('|').find_map(|part| {
            let v = part.strip_prefix("lockbox_from=")?;
            v.split(':').next()?.parse::<i64>().ok()
        });
        from_def.or_else(|| {
            self.shards
                .iter()
                .filter_map(|sh| {
                    let stem = sh.name.split('.').next()?;
                    (stem.len() == 15 && stem.bytes().all(|b| b.is_ascii_digit()))
                        .then(|| stem.parse::<i64>().ok())?
                })
                .min()
        })
    }
}

fn check_refs<'a>(
    refs: impl IntoIterator<Item = &'a ArtifactRef>,
) -> Result<(), crate::SchemaError> {
    refs.into_iter().try_for_each(ArtifactRef::validate)
}

fn header(
    ctx: &'static str,
    schema: u32,
    project: &str,
    model: &str,
) -> Result<(), crate::SchemaError> {
    check_schema(ctx, schema)?;
    non_empty(ctx, "project", project)?;
    non_empty(ctx, "model", model)
}

impl RunEvent {
    #[must_use]
    pub fn new(
        project: &str,
        model: &str,
        run_id: &str,
        phase: RunPhase,
        kind: &str,
        ts_ms: i64,
    ) -> Self {
        Self {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms,
            project: project.to_string(),
            model: model.to_string(),
            run_id: run_id.to_string(),
            phase,
            kind: kind.to_string(),
            job_id: None,
            mode: None,
            duration_secs: None,
            config: None,
            artifacts: Vec::new(),
            result: Vec::new(),
            detail: None,
            sweep_id: None,
            dataset_version: None,
            manifest: None,
        }
    }

    /// # Errors
    /// Wrong schema version or empty project/model/run_id.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        header("run", self.schema, &self.project, &self.model)?;
        non_empty("run", "run_id", &self.run_id)?;
        if self.kind == "train" {
            if let Some(cfg) = &self.config {
                crate::TrainJobSpec::from_json(cfg)?;
            }
        }
        check_refs(&self.artifacts)?;
        if self.result.len() > MAX_METRICS {
            return Err(crate::SchemaError::new(
                "run",
                "result",
                format!("at most {MAX_METRICS} metrics"),
            ));
        }
        self.manifest
            .as_ref()
            .map_or(Ok(()), CapabilityManifest::validate)
    }
}

impl DatasetEvent {
    /// # Errors
    /// Wrong header, empty ids, counts that do not add up, or bad artifact refs.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        header("dataset", self.schema, &self.project, &self.model)?;
        non_empty("dataset", "version_id", &self.version_id)?;
        non_empty("dataset", "lockbox_version_id", &self.lockbox_version_id)?;
        if !self.manifest_url.starts_with("r2://") {
            return Err(crate::SchemaError::new(
                "dataset",
                "manifest_url",
                "must be an r2:// URL",
            ));
        }
        if self.n_train + self.n_val + self.n_lockbox != self.n_records {
            return Err(crate::SchemaError::new(
                "dataset",
                "n_records",
                "must equal n_train + n_val + n_lockbox",
            ));
        }
        if self.n_lockbox == 0 || self.heads.is_empty() {
            return Err(crate::SchemaError::new(
                "dataset",
                "heads",
                "a dataset needs heads and a non-empty lockbox",
            ));
        }
        check_refs(std::slice::from_ref(&self.manifest))?;
        check_refs(std::slice::from_ref(&self.lockbox))?;
        self.capability_manifest
            .as_ref()
            .map_or(Ok(()), CapabilityManifest::validate)
    }
}

impl EvalReport {
    #[must_use]
    pub fn new(project: &str, model: &str, run_id: &str, kind: EvalKind, ts_ms: i64) -> Self {
        Self {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms,
            project: project.to_string(),
            model: model.to_string(),
            run_id: run_id.to_string(),
            kind,
            rows: Vec::new(),
            lockbox: None,
            candidate: None,
            outputs: Vec::new(),
            observed: None,
            manifest: None,
        }
    }

    /// # Errors
    /// Wrong header, a row for another project/model, an invalid row, a row of the wrong kind
    /// (corrections go to `/v1/rl/ledger`), or an observation over its bounds.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        header("eval", self.schema, &self.project, &self.model)?;
        for r in &self.rows {
            if r.project != self.project || r.model != self.model {
                return Err(crate::SchemaError::new(
                    "eval",
                    "rows",
                    "row for another project/model",
                ));
            }
            if r.kind == LedgerKind::Correction {
                return Err(crate::SchemaError::new(
                    "eval",
                    "rows",
                    "corrections go to /v1/rl/ledger",
                ));
            }
            r.validate()?;
        }
        if let Some(m) = &self.manifest {
            m.validate()?;
        }
        check_refs(
            self.lockbox
                .iter()
                .chain(&self.candidate)
                .chain(&self.outputs),
        )?;
        self.observed
            .as_ref()
            .map_or(Ok(()), LiveObservation::validate)
    }
}

impl ChampionInstalled {
    #[must_use]
    pub fn new(project: &str, model: &str, generation: u64, sha256: &str, ts_ms: i64) -> Self {
        Self {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms,
            project: project.to_string(),
            model: model.to_string(),
            generation,
            sha256: sha256.to_string(),
            artifact: None,
            arch: None,
            host: None,
            previous_generation: None,
            previous_sha256: None,
            source: None,
            observed: None,
        }
    }

    /// # Errors
    /// Wrong header, empty sha256, or an observation over its bounds.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        header("champion", self.schema, &self.project, &self.model)?;
        if !is_sha256_hex(&self.sha256) {
            return Err(crate::SchemaError::new(
                "champion",
                "sha256",
                "must be 64 lowercase hex digits",
            ));
        }
        if let Some(a) = &self.artifact {
            a.validate()?;
            if a.sha256 != self.sha256 {
                return Err(crate::SchemaError::new(
                    "champion",
                    "artifact",
                    "sha256 differs from the loaded bytes",
                ));
            }
        }
        self.observed
            .as_ref()
            .map_or(Ok(()), LiveObservation::validate)
    }
}

impl ProposalEvent {
    /// # Errors
    /// Wrong header, empty ids, or an oversized payload.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        header("proposal", self.schema, &self.project, &self.model)?;
        non_empty("proposal", "capability", &self.capability)?;
        non_empty("proposal", "proposal_id", &self.proposal_id)?;
        if self
            .payload
            .as_ref()
            .is_some_and(|p| p.len() > MAX_PROPOSAL_PAYLOAD)
        {
            return Err(crate::SchemaError::new(
                "proposal",
                "payload",
                format!("larger than {MAX_PROPOSAL_PAYLOAD} bytes; store it in R2 instead"),
            ));
        }
        Ok(())
    }
}

impl ProposalOutcomeEvent {
    /// # Errors
    /// Wrong header or empty ids.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        header("proposal_outcome", self.schema, &self.project, &self.model)?;
        non_empty("proposal_outcome", "capability", &self.capability)?;
        non_empty("proposal_outcome", "proposal_id", &self.proposal_id)
    }
}

impl CapabilityModeChanged {
    /// # Errors
    /// Wrong header or empty capability.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        header("capability_mode", self.schema, &self.project, &self.model)?;
        non_empty("capability_mode", "capability", &self.capability)
    }
}

impl PromotionEvent {
    /// # Errors
    /// Wrong schema version or empty project/model.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        check_schema("promotion", self.schema)?;
        non_empty("promotion", "project", &self.project)?;
        non_empty("promotion", "model", &self.model)?;
        check_refs(&self.champion)?;
        self.manifest
            .as_ref()
            .map_or(Ok(()), CapabilityManifest::validate)
    }
}

/// Parse one ledger row or an array of rows (the `POST /v1/rl/ledger` body), validating each.
///
/// # Errors
/// The first syntax, schema or validation error.
pub fn parse_ledger_rows(text: &str) -> Result<Vec<LedgerRow>, crate::SchemaError> {
    use crate::field::WireObject;
    let v = crate::json::parse(text)
        .map_err(|e| crate::SchemaError::new("ledger_row", "", e.to_string()))?;
    let rows = match &v {
        crate::json::Value::Arr(items) => items
            .iter()
            .map(LedgerRow::from_json_value)
            .collect::<Result<Vec<_>, _>>()?,
        _ => vec![LedgerRow::from_json_value(&v)?],
    };
    for r in &rows {
        r.validate()?;
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------------------------
// Elo
// ---------------------------------------------------------------------------------------------

/// Standardized Intelligence Elo (`1000.0` = `baseline`).
///
/// - With a finite `ceiling`: `1000 + 200·log2(gap(baseline) / gap(score))`, so halving the
///   remaining gap to the ceiling adds 200.
/// - Without: `1000 + 200·log2(score/baseline)` (inverted for lower-is-better).
///
/// Clamped to `0..=4000`; non-finite inputs give `1000`.
#[must_use]
pub fn intelligence_elo(
    score: f64,
    baseline: f64,
    ceiling: Option<f64>,
    direction: Direction,
) -> f64 {
    const EPS: f64 = 1e-9;
    if !score.is_finite() || !baseline.is_finite() || (score - baseline).abs() <= 1e-12 {
        return 1000.0;
    }
    if let Some(ceil) = ceiling.filter(|c| c.is_finite()) {
        let (base_gap, score_gap) = match direction {
            Direction::HigherIsBetter => (ceil - baseline, ceil - score),
            Direction::LowerIsBetter => (baseline - ceil, score - ceil),
        };
        if base_gap > EPS {
            return (1000.0 + 200.0 * (base_gap / score_gap.max(EPS)).log2()).clamp(0.0, 4000.0);
        }
    }
    let ratio = match direction {
        Direction::HigherIsBetter if baseline > EPS && score > EPS => score / baseline,
        Direction::LowerIsBetter if baseline > EPS && score > EPS => baseline / score,
        Direction::HigherIsBetter => {
            return (1000.0 + 200.0 * ((score - baseline) / baseline.abs().max(1.0)))
                .clamp(0.0, 4000.0)
        }
        Direction::LowerIsBetter => {
            return (1000.0 + 200.0 * ((baseline - score) / baseline.abs().max(1.0)))
                .clamp(0.0, 4000.0)
        }
    };
    (1000.0 + 200.0 * ratio.max(EPS).log2()).clamp(0.0, 4000.0)
}

pub(crate) fn row_elo(score: f64, anchor: &LedgerRow) -> f64 {
    intelligence_elo(
        score,
        anchor.baseline.unwrap_or(0.0),
        anchor.ceiling,
        anchor.direction.unwrap_or(Direction::HigherIsBetter),
    )
}

pub(crate) type DemotedKey = (String, u64, Option<String>);

/// Corrections in force: `(capability, seq, optional run_id)`.
pub(crate) fn demoted_keys(rows: &[&LedgerRow]) -> Vec<DemotedKey> {
    let mut demoted: Vec<DemotedKey> = Vec::new();
    for r in rows.iter().filter(|r| r.kind == LedgerKind::Correction) {
        let Some(seq) = r.corrects_experiment_seq else {
            continue;
        };
        let key = (r.capability.clone(), seq, r.corrects_run_id.clone());
        if r.corrected_verdict == Some(Verdict::Promoted) {
            demoted.retain(|d| *d != key);
        } else {
            demoted.push(key);
        }
    }
    demoted
}

pub(crate) fn is_live_promotion(r: &LedgerRow, demoted: &[DemotedKey]) -> bool {
    r.kind == LedgerKind::Experiment
        && r.verdict == Some(Verdict::Promoted)
        && r.score.is_some()
        && !demoted.iter().any(|(c, s, run)| {
            *c == r.capability
                && Some(*s) == r.experiment_seq
                && run
                    .as_deref()
                    .is_none_or(|x| r.run_id.as_deref() == Some(x))
        })
}

/// Replay ledger rows (append order) into the chain-linked Elo history of `(project, model)`.
///
/// A capability's Elo at a new generation is its chained Elo plus `Elo(candidate) -
/// Elo(incumbent)`, both against the candidate row's anchor and on the same lockbox (a
/// rebaseline row re-scores the incumbent on a new lockbox without moving Elo). Project Elo is
/// the mean of the chains; a capability first promoted after the project has a line enters at
/// the current project level. Corrections demote promoted rows. Rows of other projects or
/// models are ignored.
///
/// Head-set changes ([`LedgerRow::head_set`] rebaseline rows): the capability's chain is
/// removed and an offset is re-solved so the project Elo does not move (project Elo = mean of
/// the chains + offset, offset `0` until a chain is removed); a later new chain enters at the
/// last point's Elo minus the offset, so neither a drop nor an add moves the project line.
#[must_use]
pub fn elo_history(project: &str, model: &str, rows: &[LedgerRow]) -> EloHistory {
    let mine: Vec<&LedgerRow> = rows
        .iter()
        .filter(|r| r.project == project && r.model == model)
        .collect();
    let demoted = demoted_keys(&mine);
    let mut h = EloHistory {
        project: project.to_string(),
        model: model.to_string(),
        points: Vec::new(),
        annotations: Vec::new(),
        chains: Vec::new(),
    };
    // (generation, ts_ms, arch) of the open group.
    let mut group: Option<(u64, i64, String)> = None;
    let mut offset = 0.0f64;
    for r in &mine {
        match r.kind {
            LedgerKind::Rebaseline if r.head_set.is_some() => {
                // The previous generation's point first: its chains are what this drops.
                if group.as_ref().is_some_and(|g| Some(g.0) != r.generation) {
                    close_group(&mut h, group.take(), offset);
                }
                head_set_changed(&mut h, r, r.ts_ms, &mut offset);
            }
            LedgerKind::Rebaseline if r.applies_before_seq.is_none() => {
                rebaseline(&mut h, r, r.ts_ms)
            }
            LedgerKind::Experiment if is_live_promotion(r, &demoted) => {
                for b in mine.iter().filter(|b| {
                    b.kind == LedgerKind::Rebaseline
                        && b.capability == r.capability
                        && b.applies_before_seq.is_some()
                        && b.applies_before_seq == r.experiment_seq
                }) {
                    // A backfill is annotated where the change happened, not when written.
                    rebaseline(&mut h, b, r.ts_ms);
                }
                let gen = r.generation.unwrap_or(0);
                if group.as_ref().is_some_and(|g| g.0 != gen) {
                    close_group(&mut h, group.take(), offset);
                }
                let g =
                    group.get_or_insert_with(|| (gen, r.ts_ms, r.arch.clone().unwrap_or_default()));
                g.1 = g.1.max(r.ts_ms);
                promote(&mut h, r, offset);
            }
            _ => {}
        }
    }
    close_group(&mut h, group.take(), offset);
    h
}

pub(crate) fn chain_mean(h: &EloHistory) -> Option<f64> {
    (!h.chains.is_empty())
        .then(|| h.chains.iter().map(|c| c.chained_elo).sum::<f64>() / h.chains.len() as f64)
}

/// A head-set change row: remove the capability's chain (annotated
/// [`AnnotationKind::CapabilityDropped`]) and re-solve `offset` so the project Elo stays put.
pub(crate) fn head_set_changed(h: &mut EloHistory, r: &LedgerRow, ts_ms: i64, offset: &mut f64) {
    let Some(i) = h.chains.iter().position(|c| c.capability == r.capability) else {
        return;
    };
    let before = chain_mean(h).map(|m| m + *offset);
    let st = h.chains.remove(i);
    *offset = match (before, chain_mean(h)) {
        (Some(b), Some(m)) => b - m,
        _ => 0.0,
    };
    h.annotations.push(EloAnnotation {
        ts_ms,
        generation: st.generation,
        kind: AnnotationKind::CapabilityDropped,
        capability: Some(st.capability),
        old_lockbox: st.lockbox,
        new_lockbox: None,
        linked: None,
        entry_elo: None,
        from: None,
        to: None,
    });
}

pub(crate) fn rebaseline(h: &mut EloHistory, r: &LedgerRow, ts_ms: i64) {
    let (Some(new), Some(score)) = (&r.new_lockbox, r.incumbent_score_new) else {
        return;
    };
    let Some(st) = h.chains.iter_mut().find(|c| c.capability == r.capability) else {
        return;
    };
    h.annotations.push(EloAnnotation {
        ts_ms,
        generation: st.generation,
        kind: AnnotationKind::LockboxUpgraded,
        capability: Some(r.capability.clone()),
        old_lockbox: st.lockbox.clone().or_else(|| r.old_lockbox.clone()),
        new_lockbox: Some(new.clone()),
        linked: Some(true),
        entry_elo: None,
        from: None,
        to: None,
    });
    st.incumbent_score = score;
    st.lockbox = Some(new.clone());
}

/// `offset`: the project Elo's offset over the chain mean (see [`elo_history`]).
pub(crate) fn promote(h: &mut EloHistory, r: &LedgerRow, offset: f64) {
    let score = r.score.unwrap_or(0.0);
    let gen = r.generation.unwrap_or(0);
    let cand = row_elo(score, r);
    if let Some(st) = h.chains.iter_mut().find(|c| c.capability == r.capability) {
        if let (Some(old), Some(new)) = (&st.lockbox, &r.lockbox) {
            if old != new {
                h.annotations.push(EloAnnotation {
                    ts_ms: r.ts_ms,
                    generation: gen,
                    kind: AnnotationKind::LockboxUpgraded,
                    capability: Some(r.capability.clone()),
                    old_lockbox: Some(old.clone()),
                    new_lockbox: Some(new.clone()),
                    linked: Some(false),
                    entry_elo: None,
                    from: None,
                    to: None,
                });
            }
        }
        // Lift on one lockbox: vs the incumbent rescored in this eval, else the chain's score
        // when the lockbox is unchanged; an unlinked lockbox change alone moves nothing. A
        // promotion never lowers a chain: a promoted head that scores below its incumbent
        // was not judged (a strict beat on every judged head promotes), so it adds no Elo.
        let same_lockbox = match (&st.lockbox, &r.lockbox) {
            (Some(old), Some(new)) => old == new,
            _ => true,
        };
        let lift = match r.incumbent_score {
            Some(inc) => cand - row_elo(inc, r),
            None if same_lockbox => cand - row_elo(st.incumbent_score, r),
            None => 0.0,
        };
        st.chained_elo += lift.max(0.0);
        st.incumbent_score = score;
        if r.lockbox.is_some() {
            st.lockbox.clone_from(&r.lockbox);
        }
        st.generation = gen;
        return;
    }
    let chained_elo = match h.points.last() {
        Some(p) => {
            h.annotations.push(EloAnnotation {
                ts_ms: r.ts_ms,
                generation: gen,
                kind: AnnotationKind::CapabilityAdded,
                capability: Some(r.capability.clone()),
                old_lockbox: None,
                new_lockbox: None,
                linked: None,
                entry_elo: Some(p.elo),
                from: None,
                to: None,
            });
            // A new head enters at the project level and steps up by its strict lift over its
            // live baseline on the same lockbox (never down: a promotion never lowers a chain).
            let lift = r.live_baseline.map_or(0.0, |live| cand - row_elo(live, r));
            p.elo - offset + lift.max(0.0)
        }
        None => cand,
    };
    h.chains.push(CapabilityChain {
        capability: r.capability.clone(),
        chained_elo,
        incumbent_score: score,
        lockbox: r.lockbox.clone(),
        generation: gen,
    });
}

pub(crate) fn close_group(h: &mut EloHistory, group: Option<(u64, i64, String)>, offset: f64) {
    let Some((generation, ts_ms, arch)) = group else {
        return;
    };
    if h.chains.is_empty() {
        return;
    }
    if let Some(prev) = h.points.last() {
        if prev.arch != arch {
            h.annotations.push(EloAnnotation {
                ts_ms,
                generation,
                kind: AnnotationKind::ArchChanged,
                capability: None,
                old_lockbox: None,
                new_lockbox: None,
                linked: None,
                entry_elo: None,
                from: Some(prev.arch.clone()),
                to: Some(arch.clone()),
            });
        }
    }
    let elo = chain_mean(h).unwrap_or(0.0) + offset;
    h.points.push(EloPoint {
        generation,
        ts_ms,
        display_name: format!("{} Gen {generation}", h.model),
        arch,
        elo,
        capabilities: h
            .chains
            .iter()
            .map(|c| CapabilityElo {
                capability: c.capability.clone(),
                elo: c.chained_elo,
            })
            .collect(),
    });
}

/// Current incumbent row per capability (latest non-demoted promotion by generation, then seq).
#[must_use]
pub fn incumbents<'a>(project: &str, model: &str, rows: &'a [LedgerRow]) -> Vec<&'a LedgerRow> {
    let mine: Vec<&LedgerRow> = rows
        .iter()
        .filter(|r| r.project == project && r.model == model)
        .collect();
    let demoted = demoted_keys(&mine);
    let mut out: Vec<&LedgerRow> = Vec::new();
    for (i, r) in mine.iter().enumerate() {
        if r.kind == LedgerKind::Rollback {
            // Every capability goes back to its best live promotion at or below the target.
            let to = r.generation;
            out.clear();
            for p in mine[..i]
                .iter()
                .filter(|p| is_live_promotion(p, &demoted) && p.generation <= to)
            {
                take_newer(&mut out, p);
            }
        } else if is_live_promotion(r, &demoted) {
            take_newer(&mut out, r);
        }
    }
    out
}

fn take_newer<'a>(out: &mut Vec<&'a LedgerRow>, r: &'a LedgerRow) {
    let key = (r.generation, r.experiment_seq);
    match out.iter_mut().find(|o| o.capability == r.capability) {
        Some(o) if (o.generation, o.experiment_seq) <= key => *o = r,
        Some(_) => {}
        None => out.push(r),
    }
}

// ---------------------------------------------------------------------------------------------
// Read models
// ---------------------------------------------------------------------------------------------

fn better_than(a: f64, b: f64, d: Direction) -> bool {
    match d {
        Direction::HigherIsBetter => a > b,
        Direction::LowerIsBetter => a < b,
    }
}

/// Inputs to [`project_view`]: the latest stored event of each kind plus the ledger.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProjectInputs<'a> {
    pub manifest: Option<&'a CapabilityManifest>,
    /// Latest eval report (its `observed` window feeds runtime, metrics and checks).
    pub last_eval: Option<&'a EvalReport>,
    /// Latest champion install.
    pub champion: Option<&'a ChampionInstalled>,
    /// Mode changes in arrival order (the latest per capability wins).
    pub mode_changes: &'a [CapabilityModeChanged],
    pub rows: &'a [LedgerRow],
}

/// Fold the latest manifest, eval report, champion install, mode changes and the ledger rows
/// into the project view. Capabilities come from the manifest; ones only seen in the ledger are
/// listed after them. Live observations come from whichever of the last eval report and the
/// last champion install is newer.
#[must_use]
pub fn project_view(project: &str, model: &str, inputs: &ProjectInputs<'_>) -> ProjectView {
    let ProjectInputs {
        manifest,
        last_eval,
        champion,
        mode_changes,
        rows,
    } = *inputs;
    let observed: Option<&LiveObservation> = match (last_eval, champion) {
        (Some(e), Some(c)) if c.ts_ms > e.ts_ms && c.observed.is_some() => c.observed.as_ref(),
        (Some(e), _) if e.observed.is_some() => e.observed.as_ref(),
        (_, Some(c)) => c.observed.as_ref(),
        _ => None,
    };
    let hist = elo_history(project, model, rows);
    let inc = incumbents(project, model, rows);
    let generation = inc.iter().filter_map(|r| r.generation).max().unwrap_or(0);
    let arch = inc
        .iter()
        .filter(|r| r.generation == Some(generation))
        .find_map(|r| r.arch.clone());
    let mine = || {
        rows.iter()
            .filter(|r| r.project == project && r.model == model)
    };
    let mut caps: Vec<CapabilityView> = Vec::new();
    let mut add = |id: &str, entry: Option<&CapabilityEntry>| {
        let row = inc.iter().find(|r| r.capability == id);
        let pulse = observed.and_then(|o| o.capabilities.iter().find(|p| p.id == id));
        let flip = mode_changes
            .iter()
            .filter(|m| m.project == project && m.model == model && m.capability == id)
            .max_by_key(|m| m.ts_ms);
        let direction = entry
            .map(|e| e.direction)
            .or_else(|| row.and_then(|r| r.direction))
            .unwrap_or(Direction::HigherIsBetter);
        let lockbox_score = row.and_then(|r| r.score);
        let live_baseline = row.and_then(|r| r.live_baseline);
        caps.push(CapabilityView {
            id: id.to_string(),
            kind: entry.map_or_else(|| "model".to_string(), |e| e.kind.clone()),
            write_flag: entry.map(|e| e.write_flag.clone()).unwrap_or_default(),
            head: entry.and_then(|e| e.head.clone()),
            metric: entry.and_then(|e| e.metric.clone()),
            direction,
            primary: entry.is_some_and(|e| e.primary),
            decided_by: entry.and_then(|e| e.decided_by.clone()),
            live_status: entry
                .and_then(|e| e.live_status)
                .or_else(|| row.and_then(|r| r.live_status)),
            mode: flip.map_or_else(
                || {
                    pulse.map_or_else(
                        || entry.map_or(CapabilityMode::Shadow, |e| e.mode),
                        |p| p.mode,
                    )
                },
                |m| m.to_mode,
            ),
            armed: flip.map_or_else(
                || {
                    pulse.map_or_else(
                        || entry.is_some_and(|e| e.mode == CapabilityMode::Armed),
                        |p| p.armed,
                    )
                },
                |m| m.armed,
            ),
            lockbox_score,
            lockbox: hist
                .chains
                .iter()
                .find(|c| c.capability == id)
                .and_then(|c| c.lockbox.clone()),
            live_baseline,
            beats_live_path: match (lockbox_score, live_baseline) {
                (Some(s), Some(b)) => Some(better_than(s, b, direction)),
                _ => None,
            },
            generation: row.and_then(|r| r.generation),
            chained_elo: hist
                .chains
                .iter()
                .find(|c| c.capability == id)
                .map(|c| c.chained_elo),
            outcome_count: pulse.map_or(0, |p| p.outcome_count),
            recent_proposals: pulse.map_or(0, |p| p.recent_proposals),
            mean_reward: pulse.and_then(|p| p.mean_reward),
            reward_lcb: pulse.and_then(|p| p.reward_lcb),
            arm_ready: pulse.is_some_and(|p| p.arm_ready),
            last_proposed_ms: pulse.map_or(0, |p| p.last_proposed_ms),
        });
    };
    if let Some(m) = manifest {
        for e in &m.capabilities {
            add(&e.id, Some(e));
        }
    }
    let mut ledger_caps: Vec<&str> = Vec::new();
    for r in mine().filter(|r| r.kind == LedgerKind::Experiment) {
        let known = manifest.is_some_and(|m| m.capabilities.iter().any(|c| c.id == r.capability));
        if !known && !ledger_caps.contains(&r.capability.as_str()) {
            ledger_caps.push(&r.capability);
        }
    }
    for id in ledger_caps {
        add(id, None);
    }
    ProjectView {
        project: project.to_string(),
        model: model.to_string(),
        display_name: manifest.and_then(|m| m.display_name.clone()),
        generation,
        generation_name: format!("{model} Gen {generation}"),
        arch,
        elo: hist.points.last().map(|p| p.elo),
        serving_generation: champion.map(|c| c.generation),
        champion_sha256: champion.map(|c| c.sha256.clone()),
        champion_installed_ms: champion.map(|c| c.ts_ms),
        host: champion.and_then(|c| c.host.clone()),
        last_eval_ms: last_eval.map(|e| e.ts_ms),
        experiments: mine().filter(|r| r.kind == LedgerKind::Experiment).count() as u64,
        runs: Some(distinct_runs(
            mine().filter(|r| r.kind == LedgerKind::Experiment),
        )),
        promoted: {
            let demoted = demoted_keys(&mine().collect::<Vec<_>>());
            let mut gens: Vec<(Option<u64>, String)> = mine()
                .filter(|r| is_live_promotion(r, &demoted))
                .map(|r| (r.generation, run_key(r)))
                .collect();
            gens.sort_unstable();
            gens.dedup();
            gens.len() as u64
        },
        capabilities: caps,
        runtime: observed.and_then(|o| o.runtime.clone()),
        metrics: observed.map(|o| o.metrics.clone()).unwrap_or_default(),
        checks: observed.map(|o| o.checks.clone()).unwrap_or_default(),
    }
}

/// One run's key across its ledger rows: `job_id`, else `run_id` without a `job-` prefix (failed
/// rows carry `run_id: "job-<id>"`, eval rows `job_id: "<id>"`), else `""`. A packed job's
/// candidate is its own run: `<job>#<candidate>`.
#[must_use]
pub fn run_key(r: &LedgerRow) -> String {
    let job = r
        .job_id
        .as_deref()
        .or_else(|| {
            r.run_id
                .as_deref()
                .map(|id| id.strip_prefix("job-").unwrap_or(id))
        })
        .unwrap_or_default();
    match r.candidate.as_deref() {
        Some(c) if !job.is_empty() => format!("{job}#{c}"),
        _ => job.to_string(),
    }
}

/// Distinct jobs among `rows` by [`run_key`]; a row with no id counts alone.
fn distinct_runs<'a>(rows: impl Iterator<Item = &'a LedgerRow>) -> u64 {
    let mut keys: Vec<String> = Vec::new();
    let mut anonymous = 0u64;
    for k in rows.map(run_key) {
        if k.is_empty() {
            anonymous += 1;
        } else if !keys.contains(&k) {
            keys.push(k);
        }
    }
    keys.len() as u64 + anonymous
}

// ---------------------------------------------------------------------------------------------
// Prometheus
// ---------------------------------------------------------------------------------------------

fn label(out: &mut String, k: &str, v: &str) {
    out.push_str(k);
    out.push_str("=\"");
    for ch in v.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn sample(out: &mut String, name: &str, labels: &[(&str, &str)], v: f64) {
    if !v.is_finite() {
        return;
    }
    out.push_str(name);
    out.push('{');
    for (i, (k, val)) in labels.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        label(out, k, val);
    }
    let _ = writeln!(out, "}} {v}");
}

/// Prometheus text exposition for `GET /metrics` (VictoriaMetrics scrapes it).
///
/// Series (labels `project`, `model`, and `capability` where per-capability):
/// `watt_rl_project_elo`, `watt_rl_champion_generation`, `watt_rl_ledger_rows_total`, `watt_rl_runs_total`,
/// `watt_rl_promotions_total`, `watt_rl_serving_generation`,
/// `watt_rl_champion_installed_timestamp_seconds`, `watt_rl_last_eval_timestamp_seconds`,
/// `watt_rl_capability_elo`, `watt_rl_capability_lockbox_score`,
/// `watt_rl_capability_live_baseline`, `watt_rl_capability_beats_live_path`,
/// `watt_rl_capability_armed`, `watt_rl_capability_arm_ready`, `watt_rl_capability_outcomes`,
/// `watt_rl_capability_mean_reward`, `watt_rl_capability_reward_lcb`,
/// `watt_rl_capability_last_proposed_timestamp_seconds`.
#[must_use]
pub fn render_metrics(views: &[ProjectView]) -> String {
    let mut out = String::with_capacity(512 + views.len() * 1024);
    let help: &[(&str, &str, &str)] = &[
        (
            "watt_rl_project_elo",
            "gauge",
            "Chain-linked project Elo of the current generation.",
        ),
        (
            "watt_rl_champion_generation",
            "gauge",
            "Current champion generation.",
        ),
        (
            "watt_rl_ledger_rows_total",
            "counter",
            "Experiment ledger rows (one per judged head per job).",
        ),
        (
            "watt_rl_runs_total",
            "counter",
            "Distinct training jobs in the ledger.",
        ),
        (
            "watt_rl_promotions_total",
            "counter",
            "Promoted experiment rows in the ledger.",
        ),
        (
            "watt_rl_serving_generation",
            "gauge",
            "Generation production actually loaded.",
        ),
        (
            "watt_rl_champion_installed_timestamp_seconds",
            "gauge",
            "Unix time production last loaded a champion.",
        ),
        (
            "watt_rl_last_eval_timestamp_seconds",
            "gauge",
            "Unix time of the last eval report.",
        ),
        (
            "watt_rl_capability_elo",
            "gauge",
            "Chained Elo of the capability's champion.",
        ),
        (
            "watt_rl_capability_lockbox_score",
            "gauge",
            "Champion lockbox score.",
        ),
        (
            "watt_rl_capability_live_baseline",
            "gauge",
            "Shipping decision path on the same lockbox.",
        ),
        (
            "watt_rl_capability_beats_live_path",
            "gauge",
            "1 when the champion beats the live path.",
        ),
        (
            "watt_rl_capability_recent_proposals",
            "gauge",
            "Proposals in the latest observation window.",
        ),
        (
            "watt_rl_capability_armed",
            "gauge",
            "1 when the capability's write flag is armed.",
        ),
        (
            "watt_rl_capability_arm_ready",
            "gauge",
            "1 when outcomes clear the arm-readiness gate.",
        ),
        (
            "watt_rl_capability_outcomes",
            "gauge",
            "Resolved proposal outcomes.",
        ),
        (
            "watt_rl_capability_mean_reward",
            "gauge",
            "Mean observed reward.",
        ),
        (
            "watt_rl_capability_reward_lcb",
            "gauge",
            "Reward lower confidence bound.",
        ),
        (
            "watt_rl_capability_last_proposed_timestamp_seconds",
            "gauge",
            "Unix time of the last proposal.",
        ),
        (
            "watt_rl_runtime_loaded",
            "gauge",
            "1 when the serving runtime has a champion loaded.",
        ),
        (
            "watt_rl_runtime_total_steps",
            "counter",
            "Decisions stepped by the serving runtime.",
        ),
        (
            "watt_rl_runtime_active_entities",
            "gauge",
            "Entities with live recurrent state.",
        ),
        (
            "watt_rl_runtime_reloads",
            "counter",
            "Champion hot reloads.",
        ),
        (
            "watt_rl_runtime_val_score",
            "gauge",
            "Validation score of the loaded champion.",
        ),
        (
            "watt_rl_drift_max_z",
            "gauge",
            "Largest feature z-score drift.",
        ),
        (
            "watt_rl_drift_tripped_slots",
            "gauge",
            "Feature slots past the drift threshold.",
        ),
        (
            "watt_rl_reward_join_rate",
            "gauge",
            "Share of logged decisions with a joined reward.",
        ),
        (
            "watt_rl_metric",
            "gauge",
            "Project metric from the latest live observation (label key).",
        ),
        (
            "watt_rl_check_status",
            "gauge",
            "Health check: 0 ok, 1 warn, 2 fail, -1 skip (label check).",
        ),
    ];
    for (name, ty, text) in help {
        let _ = writeln!(out, "# HELP {name} {text}\n# TYPE {name} {ty}");
    }
    for v in views {
        let pm = [("project", v.project.as_str()), ("model", v.model.as_str())];
        if let Some(e) = v.elo {
            sample(&mut out, "watt_rl_project_elo", &pm, e);
        }
        sample(
            &mut out,
            "watt_rl_champion_generation",
            &pm,
            v.generation as f64,
        );
        sample(
            &mut out,
            "watt_rl_ledger_rows_total",
            &pm,
            v.experiments as f64,
        );
        if let Some(n) = v.runs {
            sample(&mut out, "watt_rl_runs_total", &pm, n as f64);
        }
        sample(&mut out, "watt_rl_promotions_total", &pm, v.promoted as f64);
        if let Some(g) = v.serving_generation {
            sample(&mut out, "watt_rl_serving_generation", &pm, g as f64);
        }
        if let Some(ts) = v.champion_installed_ms {
            sample(
                &mut out,
                "watt_rl_champion_installed_timestamp_seconds",
                &pm,
                ts as f64 / 1000.0,
            );
        }
        if let Some(ts) = v.last_eval_ms {
            sample(
                &mut out,
                "watt_rl_last_eval_timestamp_seconds",
                &pm,
                ts as f64 / 1000.0,
            );
        }
        if let Some(rt) = &v.runtime {
            sample(
                &mut out,
                "watt_rl_runtime_loaded",
                &pm,
                if rt.loaded { 1.0 } else { 0.0 },
            );
            sample(
                &mut out,
                "watt_rl_runtime_total_steps",
                &pm,
                rt.total_steps as f64,
            );
            sample(
                &mut out,
                "watt_rl_runtime_active_entities",
                &pm,
                rt.active_entities as f64,
            );
            sample(&mut out, "watt_rl_runtime_reloads", &pm, rt.reloads as f64);
            if let Some(s) = rt.val_score {
                sample(&mut out, "watt_rl_runtime_val_score", &pm, s);
            }
            if let Some(d) = &rt.drift {
                sample(&mut out, "watt_rl_drift_max_z", &pm, d.max_z_score);
                sample(
                    &mut out,
                    "watt_rl_drift_tripped_slots",
                    &pm,
                    f64::from(d.tripped_mask.count_ones()),
                );
            }
            if let Some(j) = &rt.reward_join {
                sample(&mut out, "watt_rl_reward_join_rate", &pm, j.joined_rate);
            }
        }
        for m in &v.metrics {
            let l = [
                ("project", v.project.as_str()),
                ("model", v.model.as_str()),
                ("key", m.key.as_str()),
            ];
            sample(&mut out, "watt_rl_metric", &l, m.value);
        }
        for c in &v.checks {
            let l = [
                ("project", v.project.as_str()),
                ("model", v.model.as_str()),
                ("check", c.name.as_str()),
            ];
            let code = match c.status {
                HealthStatus::Ok => 0.0,
                HealthStatus::Warn => 1.0,
                HealthStatus::Fail => 2.0,
                HealthStatus::Skip => -1.0,
            };
            sample(&mut out, "watt_rl_check_status", &l, code);
        }
        for c in &v.capabilities {
            let l = [
                ("project", v.project.as_str()),
                ("model", v.model.as_str()),
                ("capability", c.id.as_str()),
            ];
            let b = |x: bool| if x { 1.0 } else { 0.0 };
            if let Some(e) = c.chained_elo {
                sample(&mut out, "watt_rl_capability_elo", &l, e);
            }
            if let Some(s) = c.lockbox_score {
                sample(&mut out, "watt_rl_capability_lockbox_score", &l, s);
            }
            if let Some(s) = c.live_baseline {
                sample(&mut out, "watt_rl_capability_live_baseline", &l, s);
            }
            if let Some(x) = c.beats_live_path {
                sample(&mut out, "watt_rl_capability_beats_live_path", &l, b(x));
            }
            sample(&mut out, "watt_rl_capability_armed", &l, b(c.armed));
            sample(
                &mut out,
                "watt_rl_capability_recent_proposals",
                &l,
                c.recent_proposals as f64,
            );
            sample(&mut out, "watt_rl_capability_arm_ready", &l, b(c.arm_ready));
            sample(
                &mut out,
                "watt_rl_capability_outcomes",
                &l,
                c.outcome_count as f64,
            );
            if let Some(r) = c.mean_reward {
                sample(&mut out, "watt_rl_capability_mean_reward", &l, r);
            }
            if let Some(r) = c.reward_lcb {
                sample(&mut out, "watt_rl_capability_reward_lcb", &l, r);
            }
            if c.last_proposed_ms > 0 {
                sample(
                    &mut out,
                    "watt_rl_capability_last_proposed_timestamp_seconds",
                    &l,
                    c.last_proposed_ms as f64 / 1000.0,
                );
            }
        }
    }
    out
}

/// JSON-escape helper for callers building envelopes around these messages.
pub use crate::json::push_str as push_json_str;

pub use crate::timeline::{
    elo_timeline, ChampionStep, EloTimeline, LockboxUpgrade, TimelineExperiment,
};
