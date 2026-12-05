//! Watt training control plane wire contract (SDK <-> Mission Control), schema version 1.

use crate::field::{wire_enum, wire_object};
use crate::{fail, SchemaError};

pub const WIRE_SCHEMA_VERSION: u32 = 1;

wire_enum! {
    pub enum Direction {
        HigherIsBetter = "higher_is_better",
        LowerIsBetter = "lower_is_better",
    }
}

wire_enum! {
    pub enum Verdict {
        Promoted = "promoted",
        Held = "held",
        Rejected = "rejected",
        Baseline = "baseline",
        Evaluated = "evaluated",
        Failed = "failed",
    }
}

wire_enum! {
    pub enum ReasonClass {
        Infra = "infra",
        Data = "data",
        Model = "model",
        Cancelled = "cancelled",
        NotJudged = "not_judged",
        Unknown = "unknown",
    }
}

fn url_end(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'`' | b'"' | b'\'' | b')' | b'>' | b']' | b'}')
}

/// Remove presigned-URL query strings and bare `X-Amz-Signature`/`X-Amz-Credential` values.
#[must_use]
pub fn redact_reason(reason: &str) -> std::borrow::Cow<'_, str> {
    const MARK: &str = "<redacted>";
    let lower = reason.to_ascii_lowercase();
    if !lower.contains("x-amz-") {
        return std::borrow::Cow::Borrowed(reason);
    }
    let (b, lb) = (reason.as_bytes(), lower.as_bytes());
    let (mut out, mut i) = (String::with_capacity(reason.len()), 0);
    while i < b.len() {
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
        } else if let Some(k) = [&b"x-amz-signature="[..], &b"x-amz-credential="[..]]
            .into_iter()
            .find(|k| lb[i..].starts_with(k))
        {
            out.push_str(&reason[i..i + k.len()]);
            out.push_str(MARK);
            i += k.len();
            while i < b.len() && b[i] != b'&' && !url_end(b[i]) {
                i += 1;
            }
        } else {
            let n = reason[i..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&reason[i..i + n]);
            i += n;
        }
    }
    std::borrow::Cow::Owned(out)
}

wire_enum! {
    pub enum CapabilityMode {
        Shadow = "shadow",
        Armed = "armed",
    }
}

wire_enum! {
    #[derive(Default)]
    pub enum LedgerKind {
        #[default]
        Experiment = "experiment",
        Rebaseline = "rebaseline",
        Correction = "correction",
        Rollback = "rollback",
    }
}

wire_enum! {
    #[derive(Default)]
    pub enum AnnotationKind {
        #[default]
        LockboxUpgraded = "lockbox_upgraded",
        CapabilityAdded = "capability_added",
        ArchChanged = "arch_changed",
        CapabilityDropped = "capability_dropped",
    }
}

wire_enum! {
    pub enum HeadSetChange {
        Added = "added",
        Dropped = "dropped",
    }
}

wire_object! {
    pub struct CapabilityEntry ("capability") {
        id: String,
        kind: String,
        write_flag: String,
        head: Option<String>,
        metric: Option<String>,
        direction: Direction,
        anchor: f64,
        primary: bool,
        mode: CapabilityMode,
    }
}

wire_object! {
    pub struct CapabilityManifest ("manifest") {
        schema: u32,
        project: String,
        model: String,
        display_name: Option<String>,
        sdk_version: String,
        capabilities: Vec<CapabilityEntry>,
    }
}

wire_enum! {
    pub enum ArtifactKind {
        Model = "model",
        Lockbox = "lockbox",
        LockboxShard = "lockbox_shard",
        EvalOutput = "eval_output",
        Dataset = "dataset",
        Other = "other",
    }
}

wire_object! {
    pub struct ArtifactRef ("artifact") {
        bucket: Option<String>,
        key: String,
        sha256: String,
        bytes: u64,
        kind: ArtifactKind,
    }
}

wire_object! {
    pub struct LockboxShard ("lockbox.shard") {
        name: String,
        artifact: ArtifactRef,
    }
}

wire_object! {
    pub struct LockboxManifest ("lockbox") {
        schema: u32,
        version_id: String,
        project: String,
        capability: String,
        split_def: String,
        sealed_ms: i64,
        shards: Vec<LockboxShard>,
    }
}

pub const MAX_CURVE_POINTS: usize = 40;

wire_object! {
    pub struct CurvePoint ("curve.point") {
        epoch: u32,
        train_loss: f64,
        val_metric: Option<f64>,
        wall_secs: Option<f64>,
    }
}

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

#[must_use]
pub fn blob_key(sha256: &str) -> String {
    format!("blobs/sha256/{sha256}")
}

#[must_use]
pub fn lockbox_manifest_key(version_id: &str) -> String {
    format!("lockboxes/{version_id}/manifest.json")
}

wire_object! {
    pub struct DatasetEvent ("dataset") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        version_id: String,
        manifest_url: String,
        manifest: ArtifactRef,
        lockbox_version_id: String,
        lockbox: ArtifactRef,
        n_records: u64,
        n_train: u64,
        n_val: u64,
        n_lockbox: u64,
        val_from_ms: i64,
        n_entities: u64,
        heads: Vec<String>,
        obs_dim: u32,
        emb_dim: u32,
        schema_hash: String,
        first_ts_ms: i64,
        last_ts_ms: i64,
        capability_manifest: Option<CapabilityManifest>,
        spec_version: Option<String>,
        spec_ref: Option<String>,
    }
}

wire_object! {
    #[derive(Default)]
    pub struct ChampionInstalled ("champion") {
        schema: u32,
        ts_ms: i64,
        project: String,
        model: String,
        generation: u64,
        sha256: String,
        artifact: Option<ArtifactRef>,
        arch: Option<String>,
        host: Option<String>,
        previous_generation: Option<u64>,
        previous_sha256: Option<String>,
        source: Option<String>,
    }
}

wire_object! {
    #[derive(Default)]
    pub struct LedgerRow ("ledger_row") {
        schema: u32,
        kind: LedgerKind,
        row_id: Option<String>,
        ts_ms: i64,
        project: String,
        model: String,
        capability: String,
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
        lockbox: Option<String>,
        intelligence_elo: Option<f64>,
        metric: Option<String>,
        rows: Option<u64>,
        live_baseline_name: Option<String>,
        incumbent_score: Option<f64>,
        ess: Option<f64>,
        support: Option<f64>,
        old_lockbox: Option<String>,
        new_lockbox: Option<String>,
        incumbent_generation: Option<u64>,
        incumbent_score_old: Option<f64>,
        incumbent_score_new: Option<f64>,
        applies_before_seq: Option<u64>,
        source: Option<String>,
        corrects_experiment_seq: Option<u64>,
        corrects_run_id: Option<String>,
        corrected_verdict: Option<Verdict>,
        reason: Option<String>,
        dataset_version: Option<String>,
        spec_version: Option<String>,
        seed: Option<u64>,
        model_sha256: Option<String>,
        job_spec: Option<String>,
        hardware: Option<String>,
        gpu_minutes: Option<f64>,
        curve: Vec<CurvePoint>,
        candidate: Option<String>,
        propensity: Option<f64>,
        candidate_set: Option<String>,
        head_set: Option<HeadSetChange>,
        reason_class: Option<ReasonClass>,
        teacher: Option<String>,
        positives: Option<u64>,
        node: Option<String>,
        device: Option<String>,
        trainer_build: Option<String>,
        simulator: Option<String>,
        dataset_span_ms: Option<i64>,
        chooser: Option<String>,
        propensities: Option<Vec<f64>>,
        teacher_model: Option<String>,
    }
}

wire_object! {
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

    pub fn validate(&self) -> Result<(), SchemaError> {
        check_schema("rollback", self.schema)?;
        non_empty("rollback", "model", &self.model)?;
        non_empty("rollback", "reason", &self.reason)
    }
}

wire_object! {
    pub struct CapabilityElo ("elo.capability") {
        capability: String,
        elo: f64,
    }
}

wire_object! {
    pub struct EloPoint ("elo.point") {
        generation: u64,
        ts_ms: i64,
        display_name: String,
        arch: String,
        elo: f64,
        capabilities: Vec<CapabilityElo>,
    }
}

wire_object! {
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
    pub struct CapabilityChain ("elo.chain") {
        capability: String,
        chained_elo: f64,
        incumbent_score: f64,
        lockbox: Option<String>,
        generation: u64,
    }
}

wire_object! {
    pub struct EloHistory ("elo") {
        project: String,
        model: String,
        points: Vec<EloPoint>,
        annotations: Vec<EloAnnotation>,
        chains: Vec<CapabilityChain>,
    }
}

impl EloHistory {
    #[must_use]
    pub fn latest(&self) -> Option<&EloPoint> {
        self.points.last()
    }

    #[must_use]
    pub fn chain(&self, capability: &str) -> Option<&CapabilityChain> {
        self.chains.iter().find(|c| c.capability == capability)
    }
}

fn check_schema(ctx: &'static str, v: u32) -> Result<(), SchemaError> {
    if v == WIRE_SCHEMA_VERSION {
        Ok(())
    } else {
        fail(ctx, "schema", format!("unsupported version {v}"))
    }
}

fn non_empty(ctx: &'static str, field: &str, v: &str) -> Result<(), SchemaError> {
    if v.trim().is_empty() {
        fail(ctx, field, "must not be empty")
    } else {
        Ok(())
    }
}

fn header(ctx: &'static str, schema: u32, project: &str, model: &str) -> Result<(), SchemaError> {
    check_schema(ctx, schema)?;
    non_empty(ctx, "project", project)?;
    non_empty(ctx, "model", model)
}

impl LedgerRow {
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

    pub fn validate(&self) -> Result<(), SchemaError> {
        const C: &str = "ledger_row";
        macro_rules! need {
            ($($f:ident),+) => {{$(
                if self.$f.is_none() { return fail(C, stringify!($f), "required for this kind"); }
            )+}};
        }
        header(C, self.schema, &self.project, &self.model)?;
        if self.curve.len() > MAX_CURVE_POINTS {
            return fail(
                C,
                "curve",
                format!("at most {MAX_CURVE_POINTS} points (thin_curve)"),
            );
        }
        let failed = self.kind == LedgerKind::Experiment && self.verdict == Some(Verdict::Failed);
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
            LedgerKind::Rollback => need!(generation, reason),
            LedgerKind::Correction => need!(corrects_experiment_seq, corrected_verdict),
        }
        Ok(())
    }

    #[must_use]
    pub fn compute_row_id(&self) -> String {
        let mut r = self.clone();
        r.row_id = None;
        format!("{:016x}", crate::hash::fnv1a_64(r.to_json().as_bytes()))
    }

    #[must_use]
    pub fn with_row_id(mut self) -> Self {
        if self.row_id.is_none() {
            self.row_id = Some(self.compute_row_id());
        }
        self
    }
}

impl CapabilityManifest {
    pub fn validate(&self) -> Result<(), SchemaError> {
        const C: &str = "manifest";
        header(C, self.schema, &self.project, &self.model)?;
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

#[must_use]
pub fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && is_lower_hex(s)
}

fn is_lower_hex(s: &str) -> bool {
    s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl ArtifactRef {
    pub fn validate(&self) -> Result<(), SchemaError> {
        const C: &str = "artifact";
        if !is_sha256_hex(&self.sha256) {
            return fail(C, "sha256", "must be 64 lowercase hex digits");
        }
        let k = self.key.as_str();
        if k.is_empty()
            || k.starts_with(['/', '~'])
            || k.contains("..")
            || k.contains('\\')
            || k.contains("://")
            || k.bytes().any(|b| b < 0x20)
        {
            return fail(C, "key", format!("`{k}` is not an R2 object key"));
        }
        if let Some(b) = &self.bucket {
            let ok = !b.is_empty()
                && b.bytes().all(|c| {
                    c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'-' | b'.')
                });
            if !ok {
                return fail(C, "bucket", format!("`{b}` is not an R2 bucket name"));
            }
        }
        Ok(())
    }
}

impl LockboxManifest {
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

    #[must_use]
    pub fn lockbox_from_ms(&self) -> Option<i64> {
        self.split_def
            .split('|')
            .find_map(|p| {
                p.strip_prefix("lockbox_from=")?
                    .split(':')
                    .next()?
                    .parse()
                    .ok()
            })
            .or_else(|| {
                self.shards
                    .iter()
                    .filter_map(|sh| {
                        let s = sh.name.split('.').next()?;
                        (s.len() == 15 && s.bytes().all(|b| b.is_ascii_digit()))
                            .then(|| s.parse().ok())?
                    })
                    .min()
            })
    }
}

impl DatasetEvent {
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
        self.manifest.validate()?;
        self.lockbox.validate()?;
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

pub fn parse_ledger_rows(text: &str) -> Result<Vec<LedgerRow>, SchemaError> {
    use crate::field::WireObject;
    let v =
        crate::json::parse(text).map_err(|e| SchemaError::new("ledger_row", "", e.to_string()))?;
    let rows = match &v {
        crate::json::Value::Arr(items) => items
            .iter()
            .map(LedgerRow::from_json_value)
            .collect::<Result<_, _>>()?,
        _ => vec![LedgerRow::from_json_value(&v)?],
    };
    rows.iter().try_for_each(LedgerRow::validate)?;
    Ok(rows)
}

pub use crate::view::{elo_history, incumbents, intelligence_elo};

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

pub use crate::json::push_str as push_json_str;

macro_rules! wire_objects {
    ($($t:ty),* $(,)?) => { &[$((<$t>::WIRE, <$t>::KEYS)),*] };
}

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

#[must_use]
pub fn wire_paths() -> Vec<String> {
    WIRE_OBJECTS
        .iter()
        .flat_map(|(path, keys)| keys.iter().map(move |k| format!("{path}.{k}")))
        .collect()
}

type WireFields = Vec<(String, Vec<String>)>;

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
        Value::Obj(fs) => fs
            .iter()
            .map(|(k, v)| Ok((k.clone(), strings(k, v)?)))
            .collect(),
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
                if let Some((_, keys)) = out.iter_mut().find(|(o, _)| o == path) {
                    keys.push(key.to_string());
                } else {
                    out.push((path.to_string(), vec![key.to_string()]));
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

pub fn wire_compat(writer: &str, reader: &str) -> Result<(), Vec<String>> {
    let parse = |side: &str, doc: &str| {
        crate::json::parse(doc)
            .map_err(|e| vec![format!("{side}: {e}")])
            .and_then(|v| wire_fields_value(side, &v).map_err(|e| vec![e]))
    };
    let (w, r) = (parse("writer", writer)?, parse("reader", reader)?);
    let mut missing = Vec::new();
    for (path, keys) in &w {
        match r.iter().find(|(p, _)| p == path) {
            None => missing.push(format!("{path} (object)")),
            Some((_, acc)) => {
                missing.extend(
                    keys.iter()
                        .filter(|k| !acc.contains(k))
                        .map(|k| format!("{path}.{k}")),
                );
            }
        }
    }
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}
