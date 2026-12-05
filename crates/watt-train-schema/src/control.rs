//! Watt training control plane wire contract (SDK ⇄ Mission Control), schema version 1.
//!
//! Everything here is strict: unknown keys are errors, required keys must be present, enums
//! are closed. The SDK writes these; Mission Control stores them append-only and answers reads
//! through [`crate::view::project_view`] and [`elo_history`], so there is one implementation
//! of every rule.
//!
//! | Message | Direction | Endpoint (Mission Control) |
//! |---|---|---|
//! | [`CapabilityManifest`] | SDK → MC | `POST /v1/rl/manifest`, and inline on every train job as `capability_manifest` |
//! | [`DatasetEvent`] | SDK → MC | `POST /v1/rl/datasets` |
//! | [`ChampionInstalled`] | SDK champion watcher → MC | `POST /v1/rl/champions` |
//! | [`LedgerRow`] (corrections, backfill) | SDK → MC | `POST /v1/rl/ledger` (one row or an array; idempotent on `row_id`) |
//! | [`EloHistory`] | MC → Grafana / SDK | `GET /v1/projects/{p}/elo?model=` |
//! | [`LedgerRow`] list | MC → SDK | `GET /v1/projects/{p}/experiments?model=&since_ms=` |

use crate::field::{wire_enum, wire_object};
use crate::{fail, SchemaError};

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
    /// Why a `failed` job failed, coarsely ([`LedgerRow::reason_class`]).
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
        /// Not judged: the lockbox was too thin or underpowered to judge any head
        /// ([`crate::spec::decide`] holds). No evidence yet, not a failure: such a job belongs
        /// in `held`, and is left out of failure rates.
        NotJudged = "not_judged",
        /// None of the above.
        Unknown = "unknown",
    }
}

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

wire_enum! {
    /// Runtime mode of a capability.
    pub enum CapabilityMode {
        Shadow = "shadow",
        Armed = "armed",
    }
}

wire_enum! {
    /// Ledger row kind.
    #[derive(Default)]
    pub enum LedgerKind {
        #[default]
        Experiment = "experiment",
        Rebaseline = "rebaseline",
        Correction = "correction",
        /// An operator moved the model's champion back to `generation`
        /// (`POST /v1/projects/{p}/rollback`, operator key only).
        Rollback = "rollback",
    }
}

wire_enum! {
    /// Why the Elo reference moved.
    #[derive(Default)]
    pub enum AnnotationKind {
        #[default]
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
        primary: bool,
        mode: CapabilityMode,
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
    /// Production actually loaded a champion (posted by the champion watcher).
    #[derive(Default)]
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
    }
}

wire_object! {
    /// One append-only ledger v2 row. Which fields are required depends on `kind`
    /// ([`LedgerRow::validate`]).
    #[derive(Default)]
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
        notes: Option<String>,
        /// `<project>/<capability>@<hash8>`.
        lockbox: Option<String>,
        intelligence_elo: Option<f64>,
        /// Lockbox metric label (e.g. `turn_roc_auc`).
        metric: Option<String>,
        /// Labelled lockbox rows scored.
        rows: Option<u64>,
        /// What the live decision path is (e.g. `parser OR old 6-head`).
        live_baseline_name: Option<String>,
        /// The incumbent re-scored on the same lockbox in this eval.
        incumbent_score: Option<f64>,
        /// Act heads: the candidate's effective sample size on the lockbox, the binding
        /// (smallest) factor's (`OutcomeEval::ess`).
        ess: Option<f64>,
        /// Act heads: the candidate's support on the lockbox, the binding factor's
        /// (`OutcomeEval::support`).
        support: Option<f64>,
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
        /// The planner's probability that a uniformly chosen slot of the sweep holds this job's
        /// config (`PlannedJob::propensity`, [`crate::meta::select_logged`]'s Thompson draw).
        /// Omitted when not logged.
        propensity: Option<f64>,
        /// The sweep's full candidate set ([`crate::meta::candidate_set_json`]) the job was
        /// picked from; omitted when not logged.
        candidate_set: Option<String>,
        /// Rebaseline only: the spec's head set changed for `capability` ([`HeadSetChange`]);
        /// `reason` (e.g. `outcome set changed`) is required, the lockbox fields are not.
        /// Omitted when unset.
        head_set: Option<HeadSetChange>,
        /// `failed` rows only: the coarse failure class. Omitted when unset (every other row,
        /// and failed rows written before it existed).
        reason_class: Option<ReasonClass>,
        /// The job's auxiliary training target ([`crate::spec::JobEval::teacher`], e.g.
        /// `live`). Omitted when unset.
        teacher: Option<String>,
        /// Positive labels among `rows` (bool heads; [`crate::spec::OutcomeEval::positives`]).
        /// Omitted when unset.
        positives: Option<u64>,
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
        /// `meta_rank::Proposer::draw` returns as `Proposal::propensities`. The per-factor IPS of
        /// the config act reads it ([`crate::score::factored_value`]); a heuristic-planned
        /// job derives its per-factor propensities from [`Self::candidate_set`] instead.
        /// Omitted when unset.
        propensities: Option<Vec<f64>>,
        /// The model identity (a model name or champion sha256) of the teacher the job
        /// distilled from ([`crate::spec::JobEval::teacher_model`]; [`Self::teacher`] is the
        /// training target, e.g. `live`, not a model): a lineage parent for
        /// [`crate::rolling::lineage_cutoff_ms`]. Omitted when unset.
        teacher_model: Option<String>,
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
    pub fn validate(&self) -> Result<(), SchemaError> {
        const C: &str = "rollback";
        check_schema(C, self.schema)?;
        non_empty(C, "model", &self.model)?;
        non_empty(C, "reason", &self.reason)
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
    #[derive(Default)]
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

fn check_schema(ctx: &'static str, v: u32) -> Result<(), SchemaError> {
    if v == WIRE_SCHEMA_VERSION {
        return Ok(());
    }
    fail(ctx, "schema", format!("unsupported version {v}"))
}

fn non_empty(ctx: &'static str, field: &str, v: &str) -> Result<(), SchemaError> {
    if v.trim().is_empty() {
        return fail(ctx, field, "must not be empty");
    }
    Ok(())
}

impl LedgerRow {
    /// An empty row of `kind` (all optional fields unset).
    #[must_use]
    pub fn new(kind: LedgerKind, project: &str, model: &str, capability: &str) -> Self {
        Self {
            schema: WIRE_SCHEMA_VERSION,
            kind,
            project: project.to_string(),
            model: model.to_string(),
            capability: capability.to_string(),
            ..Self::default()
        }
    }

    /// Per-kind required fields.
    ///
    /// # Errors
    /// The first missing or invalid field.
    pub fn validate(&self) -> Result<(), SchemaError> {
        const C: &str = "ledger_row";
        macro_rules! need {
            ($($f:ident),+) => {$(
                if self.$f.is_none() {
                    return fail(C, stringify!($f), "required for this kind");
                }
            )+};
        }
        check_schema(C, self.schema)?;
        non_empty(C, "project", &self.project)?;
        non_empty(C, "model", &self.model)?;
        if self.curve.len() > MAX_CURVE_POINTS {
            return fail(
                C,
                "curve",
                format!("at most {MAX_CURVE_POINTS} points (thin_curve)"),
            );
        }
        let failed = self.kind == LedgerKind::Experiment && self.verdict == Some(Verdict::Failed);
        // An eval that could judge no outcome (a thin lockbox): held with no score, not a
        // failure and not a point on the Elo chain.
        let not_judged = self.kind == LedgerKind::Experiment
            && self.verdict == Some(Verdict::Held)
            && self.reason_class == Some(ReasonClass::NotJudged);
        if self.reason_class.is_some() && !failed && !not_judged {
            return fail(
                C,
                "reason_class",
                "set only on failed experiment rows (or `not_judged` on a held one)",
            );
        }
        match self.kind {
            LedgerKind::Experiment => {
                need!(generation, experiment_seq, verdict);
                if failed || not_judged {
                    need!(reason);
                } else {
                    need!(score);
                }
                need!(baseline, direction);
            }
            LedgerKind::Rebaseline if self.head_set.is_some() => {
                need!(reason);
                if self.applies_before_seq.is_some() {
                    return fail(
                        C,
                        "applies_before_seq",
                        "a head-set change applies where it is written (no backfill)",
                    );
                }
            }
            LedgerKind::Rebaseline => {
                need!(new_lockbox, incumbent_score_new);
                if !self.incumbent_score_new.is_some_and(f64::is_finite) {
                    return fail(C, "incumbent_score_new", "must be finite");
                }
            }
            LedgerKind::Rollback => {
                need!(generation, reason);
            }
            LedgerKind::Correction => {
                need!(corrects_experiment_seq, corrected_verdict);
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
    pub fn validate(&self) -> Result<(), SchemaError> {
        const C: &str = "manifest";
        check_schema(C, self.schema)?;
        non_empty(C, "project", &self.project)?;
        non_empty(C, "model", &self.model)?;
        for (i, c) in self.capabilities.iter().enumerate() {
            non_empty(C, "capabilities.id", &c.id)?;
            if self.capabilities[..i].iter().any(|o| o.id == c.id) {
                return fail(C, "capabilities", format!("duplicate id `{}`", c.id));
            }
        }
        if self.capabilities.iter().filter(|c| c.primary).count() > 1 {
            return fail(C, "capabilities", "more than one primary");
        }
        Ok(())
    }
}

/// `true` for 64 lowercase hex digits.
#[must_use]
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && is_lower_hex(s)
}

fn is_lower_hex(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl ArtifactRef {
    /// # Errors
    /// A bad SHA-256, or a key that looks like a local path or URL (leading `/`, `~`, `..`,
    /// `\\`, a scheme), or is empty.
    pub fn validate(&self) -> Result<(), SchemaError> {
        const C: &str = "artifact";
        if !is_sha256_hex(&self.sha256) {
            return fail(C, "sha256", "must be 64 lowercase hex digits");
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
            return fail(C, "key", format!("`{k}` is not an R2 object key"));
        }
        if let Some(b) = &self.bucket {
            if b.is_empty()
                || !b
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'.')
            {
                return fail(C, "bucket", format!("`{b}` is not an R2 bucket name"));
            }
        }
        Ok(())
    }
}

impl LockboxManifest {
    /// # Errors
    /// Wrong schema, empty ids, no shards, a version id not of the form
    /// `<project>/<capability>@<hash8>`, duplicate shard names or a bad shard ref.
    pub fn validate(&self) -> Result<(), SchemaError> {
        const C: &str = "lockbox";
        check_schema(C, self.schema)?;
        non_empty(C, "project", &self.project)?;
        non_empty(C, "capability", &self.capability)?;
        let prefix = format!("{}/{}@", self.project, self.capability);
        let hash8 = self.version_id.strip_prefix(&prefix).unwrap_or("");
        if hash8.len() != 8 || !is_lower_hex(hash8) {
            return fail(C, "version_id", format!("expected `{prefix}<hash8>`"));
        }
        if self.shards.is_empty() {
            return fail(C, "shards", "a sealed lockbox has at least one shard");
        }
        for (i, sh) in self.shards.iter().enumerate() {
            non_empty(C, "shards.name", &sh.name)?;
            if self.shards[..i].iter().any(|o| o.name == sh.name) {
                return fail(C, "shards", format!("duplicate shard `{}`", sh.name));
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

fn check_refs<'a>(refs: impl IntoIterator<Item = &'a ArtifactRef>) -> Result<(), SchemaError> {
    refs.into_iter().try_for_each(ArtifactRef::validate)
}

fn header(ctx: &'static str, schema: u32, project: &str, model: &str) -> Result<(), SchemaError> {
    check_schema(ctx, schema)?;
    non_empty(ctx, "project", project)?;
    non_empty(ctx, "model", model)
}

impl DatasetEvent {
    /// # Errors
    /// Wrong header, empty ids, counts that do not add up, or bad artifact refs.
    pub fn validate(&self) -> Result<(), SchemaError> {
        const C: &str = "dataset";
        header(C, self.schema, &self.project, &self.model)?;
        non_empty(C, "version_id", &self.version_id)?;
        non_empty(C, "lockbox_version_id", &self.lockbox_version_id)?;
        if !self.manifest_url.starts_with("r2://") {
            return fail(C, "manifest_url", "must be an r2:// URL");
        }
        if self.n_train + self.n_val + self.n_lockbox != self.n_records {
            return fail(C, "n_records", "must equal n_train + n_val + n_lockbox");
        }
        if self.n_lockbox == 0 || self.heads.is_empty() {
            return fail(C, "heads", "a dataset needs heads and a non-empty lockbox");
        }
        check_refs([&self.manifest, &self.lockbox])?;
        self.capability_manifest
            .as_ref()
            .map_or(Ok(()), CapabilityManifest::validate)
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
            ..Self::default()
        }
    }

    /// # Errors
    /// Wrong header, empty sha256, or mismatched artifact sha256.
    pub fn validate(&self) -> Result<(), SchemaError> {
        header("champion", self.schema, &self.project, &self.model)?;
        if !is_sha256_hex(&self.sha256) {
            return fail("champion", "sha256", "must be 64 lowercase hex digits");
        }
        if let Some(a) = &self.artifact {
            a.validate()?;
            if a.sha256 != self.sha256 {
                return fail(
                    "champion",
                    "artifact",
                    "sha256 differs from the loaded bytes",
                );
            }
        }
        Ok(())
    }
}

/// Parse one ledger row or an array of rows (the `POST /v1/rl/ledger` body), validating each.
///
/// # Errors
/// The first syntax, schema or validation error.
pub fn parse_ledger_rows(text: &str) -> Result<Vec<LedgerRow>, SchemaError> {
    use crate::field::WireObject;
    let v =
        crate::json::parse(text).map_err(|e| SchemaError::new("ledger_row", "", e.to_string()))?;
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

pub use crate::view::{elo_history, incumbents, intelligence_elo};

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

/// JSON-escape helper for callers building envelopes around these messages.
pub use crate::json::push_str as push_json_str;

// ---------------------------------------------------------------------------------------------
// The wire contract: which keys this build reads (readers roll out first, #78)
// ---------------------------------------------------------------------------------------------

/// `&[(T::WIRE, T::KEYS), ..]` of wire object types.
macro_rules! wire_objects {
    ($($t:ty),* $(,)?) => { &[$((<$t>::WIRE, <$t>::KEYS)),*] };
}

/// Every strict wire object of this crate (one `wire_object!` each) as `(path, keys)`: the
/// path a reader's errors name it by and the keys this build accepts there, both generated by
/// the macro. A test checks every `wire_object!` in the crate is listed.
pub const WIRE_OBJECTS: &[(&str, &[&str])] = wire_objects![
    CapabilityEntry,
    CapabilityManifest,
    ArtifactRef,
    LockboxShard,
    LockboxManifest,
    CurvePoint,
    DatasetEvent,
    ChampionInstalled,
    LedgerRow,
    RollbackRequest,
    CapabilityElo,
    EloPoint,
    EloAnnotation,
    CapabilityChain,
    EloHistory,
    crate::input::InputField,
    crate::input::InputSchema,
    crate::meta::ConfigFeatures,
    crate::meta::ExperimentOutcome,
    crate::meta::CandidateScore,
    crate::meta::PlannedJob,
    crate::spec::FieldSpec,
    crate::spec::EventSchema,
    crate::spec::OutcomeDef,
    crate::spec::FactorDef,
    crate::spec::ActDef,
    crate::spec::RankDef,
    crate::spec::ParamPrior,
    crate::spec::SimulatorDef,
    crate::spec::RowFormat,
    crate::spec::ProjectSpec,
    crate::spec::OutcomeEval,
    crate::spec::ImportanceSums,
    crate::spec::RollingOrigin,
    crate::spec::JobEval,
    crate::spec::DisagreementRow,
    crate::spec::EvalDisagreements,
    crate::spec::JobDisagreements,
    crate::Wt02Overrides,
    crate::view::VsLive,
    crate::view::HeadView,
    crate::view::GateHead,
    crate::view::RunGate,
    crate::view::AbReadout,
    crate::view::ProjectView,
];

/// The wire keys this build accepts, per wire object ([`WIRE_OBJECTS`]), as JSON:
/// `{"eval.rolling_origin":["origin_ms",..],"ledger_row":[..],..}` (`watt-rl schema fields`).
/// A reader serving it and a writer printing it can be compared with [`wire_compat`] before a
/// writer ships.
#[must_use]
pub fn wire_fields_json() -> String {
    let mut out = String::with_capacity(8 * 1024);
    out.push('{');
    for (i, (path, keys)) in WIRE_OBJECTS.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(&mut out, path);
        out.push_str(":[");
        for (j, k) in keys.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            push_json_str(&mut out, k);
        }
        out.push(']');
    }
    out.push('}');
    out
}

/// [`WIRE_OBJECTS`] flat, one `<path>.<key>` per key (`eval.rolling_origin.candidate_is`, the
/// path a strict reader's error names): the capability stamp's `wire_fields`
/// ([`crate::spec::capabilities_json`]), a list of strings so an older stamp parser that reads
/// every stamp key as a string list still reads it.
#[must_use]
pub fn wire_paths() -> Vec<String> {
    WIRE_OBJECTS
        .iter()
        .flat_map(|(path, keys)| keys.iter().map(move |k| format!("{path}.{k}")))
        .collect()
}

/// `(path, keys)` per wire object of one side of [`wire_compat`].
type WireFields = Vec<(String, Vec<String>)>;

/// The wire fields in `doc`: a [`wire_fields_json`] object, or a capability stamp (bare or
/// under `spec_schema`) carrying `wire_fields` ([`wire_paths`] or a [`wire_fields_json`]
/// object). A stamp without `wire_fields` is an older build: unknown.
fn wire_fields_of(side: &str, doc: &str) -> Result<WireFields, String> {
    let v = crate::json::parse(doc).map_err(|e| format!("{side}: {e}"))?;
    wire_fields_value(side, &v)
}

fn wire_fields_value(side: &str, v: &crate::json::Value) -> Result<WireFields, String> {
    use crate::json::Value;
    let strings = |at: &str, v: &Value| match v {
        Value::Arr(items) => items
            .iter()
            .map(|x| match x {
                Value::Str(s) => Ok(s.clone()),
                o => Err(format!("{side}: {at}: expected strings, got {}", o.kind())),
            })
            .collect::<Result<Vec<_>, _>>(),
        o => Err(format!("{side}: {at}: expected array, got {}", o.kind())),
    };
    let grouped = |v: &Value| match v {
        Value::Obj(fields) => fields
            .iter()
            .map(|(k, v)| Ok((k.clone(), strings(k, v)?)))
            .collect::<Result<WireFields, String>>(),
        o => Err(format!("{side}: expected object, got {}", o.kind())),
    };
    let Value::Obj(fields) = v else {
        return Err(format!("{side}: expected object, got {}", v.kind()));
    };
    let get = |k: &str| fields.iter().find(|(f, _)| f == k).map(|(_, v)| v);
    if let Some(inner @ Value::Obj(_)) = get("spec_schema") {
        return wire_fields_value(side, inner);
    }
    match get("wire_fields") {
        Some(list @ Value::Arr(_)) => {
            let mut out: WireFields = Vec::new();
            for p in strings("wire_fields", list)? {
                let (path, key) = p
                    .rsplit_once('.')
                    .ok_or_else(|| format!("{side}: wire_fields: `{p}` is not <path>.<key>"))?;
                match out.iter_mut().find(|(o, _)| o == path) {
                    Some((_, keys)) => keys.push(key.to_string()),
                    None => out.push((path.to_string(), vec![key.to_string()])),
                }
            }
            Ok(out)
        }
        Some(o) => grouped(o),
        None if ["query_ops", "features", "build", "trainer"]
            .iter()
            .any(|k| get(k).is_some()) =>
        {
            Err(format!(
                "{side}: a stamp without wire_fields (an older build): unknown, check by build"
            ))
        }
        None => grouped(v),
    }
}

/// Whether a reader accepts everything a writer writes (#78: readers roll out first, then
/// writers). `writer` and `reader` are each a [`wire_fields_json`] document or a capability
/// stamp carrying `wire_fields`. `Ok` when every wire object and key of the writer is one the
/// reader accepts (a reader ahead of the writer is fine); else every difference, in the
/// writer's order: `<path>.<key>` for a key the reader rejects, `<path> (object)` for a wire
/// object the reader has no parser for. A document that can't be read (or a stamp without
/// `wire_fields`: unknown) is one `Err` entry naming its side; ship-all refuses on any `Err`.
///
/// # Errors
/// The differences, or why a side could not be read.
pub fn wire_compat(writer: &str, reader: &str) -> Result<(), Vec<String>> {
    let w = wire_fields_of("writer", writer).map_err(|e| vec![e])?;
    let r = wire_fields_of("reader", reader).map_err(|e| vec![e])?;
    let mut missing = Vec::new();
    for (path, keys) in &w {
        match r.iter().find(|(p, _)| p == path) {
            None => missing.push(format!("{path} (object)")),
            Some((_, accepted)) => missing.extend(
                keys.iter()
                    .filter(|k| !accepted.contains(k))
                    .map(|k| format!("{path}.{k}")),
            ),
        }
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}
