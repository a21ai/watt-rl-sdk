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
//! | [`CapabilityHeartbeat`] | SDK runtime → MC | `POST /v1/rl/heartbeat` |
//! | [`LedgerRow`] (experiment, rebaseline, correction) | SDK → MC | `POST /v1/rl/ledger` (one row or an array; idempotent on `row_id`) |
//! | [`PromotionEvent`] | SDK → MC | `POST /v1/rl/promotions` |
//! | [`ProjectView`] | MC → Grafana / SDK | `GET /v1/projects`, `GET /v1/projects/{p}` |
//! | [`EloHistory`] | MC → Grafana / SDK | `GET /v1/projects/{p}/elo?model=` |
//! | [`LedgerRow`] list | MC → SDK | `GET /v1/projects/{p}/experiments?model=&since_ms=` |
//! | Prometheus text | MC → VictoriaMetrics | `GET /metrics` ([`render_metrics`]) |

use std::fmt::Write as _;

use crate::field::{wire_enum, wire_object};
use crate::json::push_esc;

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
    }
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
    /// The project's one model and its capabilities. Mission Control upserts project + model +
    /// capabilities from it.
    pub struct CapabilityManifest ("manifest") {
        schema: u32,
        project: String,
        /// The one named model (e.g. `Squeegee`).
        model: String,
        display_name: Option<String>,
        sdk_version: String,
        capabilities: Vec<CapabilityEntry>,
    }
}

wire_object! {
    /// Runtime state of one capability.
    pub struct CapabilityPulse ("heartbeat.capability") {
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

wire_object! {
    /// Periodic runtime heartbeat (replaces `/api/v1/capabilities`, `/rl/mind` scraping and
    /// `~/.area21/capabilities/*.json`).
    pub struct CapabilityHeartbeat ("heartbeat") {
        schema: u32,
        project: String,
        model: String,
        ts_ms: i64,
        host: Option<String>,
        champion_generation: Option<u64>,
        champion_sha256: Option<String>,
        capabilities: Vec<CapabilityPulse>,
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
        corrected_verdict: Option<Verdict>,
        reason: Option<String>,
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
        champion_sha256: Option<String>,
        capabilities: Vec<PromotionCapability>,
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
        champion_sha256: Option<String>,
        last_heartbeat_ms: Option<i64>,
        host: Option<String>,
        experiments: u64,
        promoted: u64,
        capabilities: Vec<CapabilityView>,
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
            old_lockbox: None,
            new_lockbox: None,
            incumbent_generation: None,
            incumbent_score_old: None,
            incumbent_score_new: None,
            applies_before_seq: None,
            source: None,
            corrects_experiment_seq: None,
            corrected_verdict: None,
            reason: None,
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
        match self.kind {
            LedgerKind::Experiment => {
                need(self.generation.as_ref(), C, "generation")?;
                need(self.experiment_seq.as_ref(), C, "experiment_seq")?;
                need(self.verdict.as_ref(), C, "verdict")?;
                need(self.score.as_ref(), C, "score")?;
                need(self.baseline.as_ref(), C, "baseline")?;
                need(self.direction.as_ref(), C, "direction")?;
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
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in r.to_json().bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        format!("{h:016x}")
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

impl CapabilityHeartbeat {
    /// # Errors
    /// Wrong schema version or empty project/model.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        check_schema("heartbeat", self.schema)?;
        non_empty("heartbeat", "project", &self.project)?;
        non_empty("heartbeat", "model", &self.model)
    }
}

impl PromotionEvent {
    /// # Errors
    /// Wrong schema version or empty project/model.
    pub fn validate(&self) -> Result<(), crate::SchemaError> {
        check_schema("promotion", self.schema)?;
        non_empty("promotion", "project", &self.project)?;
        non_empty("promotion", "model", &self.model)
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

fn row_elo(score: f64, anchor: &LedgerRow) -> f64 {
    intelligence_elo(
        score,
        anchor.baseline.unwrap_or(0.0),
        anchor.ceiling,
        anchor.direction.unwrap_or(Direction::HigherIsBetter),
    )
}

/// Promoted experiment rows not demoted by a later correction (per capability + seq).
fn demoted_keys(rows: &[&LedgerRow]) -> Vec<(String, u64)> {
    let mut demoted: Vec<(String, u64)> = Vec::new();
    for r in rows.iter().filter(|r| r.kind == LedgerKind::Correction) {
        let Some(seq) = r.corrects_experiment_seq else {
            continue;
        };
        let key = (r.capability.clone(), seq);
        if r.corrected_verdict == Some(Verdict::Promoted) {
            demoted.retain(|d| *d != key);
        } else {
            demoted.push(key);
        }
    }
    demoted
}

fn is_live_promotion(r: &LedgerRow, demoted: &[(String, u64)]) -> bool {
    r.kind == LedgerKind::Experiment
        && r.verdict == Some(Verdict::Promoted)
        && r.score.is_some()
        && !demoted
            .iter()
            .any(|(c, s)| *c == r.capability && Some(*s) == r.experiment_seq)
}

/// Replay ledger rows (append order) into the chain-linked Elo history of `(project, model)`.
///
/// A capability's Elo at a new generation is its chained Elo plus `Elo(candidate) -
/// Elo(incumbent)`, both against the candidate row's anchor and on the same lockbox (a
/// rebaseline row re-scores the incumbent on a new lockbox without moving Elo). Project Elo is
/// the mean of the chains; a capability first promoted after the project has a line enters at
/// the current project level. Corrections demote promoted rows. Rows of other projects or
/// models are ignored.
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
    for r in &mine {
        match r.kind {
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
                    close_group(&mut h, group.take());
                }
                let g =
                    group.get_or_insert_with(|| (gen, r.ts_ms, r.arch.clone().unwrap_or_default()));
                g.1 = g.1.max(r.ts_ms);
                promote(&mut h, r);
            }
            _ => {}
        }
    }
    close_group(&mut h, group.take());
    h
}

fn rebaseline(h: &mut EloHistory, r: &LedgerRow, ts_ms: i64) {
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

fn promote(h: &mut EloHistory, r: &LedgerRow) {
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
        st.chained_elo += cand - row_elo(st.incumbent_score, r);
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
            p.elo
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

fn close_group(h: &mut EloHistory, group: Option<(u64, i64, String)>) {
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
    let elo = h.chains.iter().map(|c| c.chained_elo).sum::<f64>() / h.chains.len() as f64;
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
    for r in mine.into_iter().filter(|r| is_live_promotion(r, &demoted)) {
        let key = (r.generation, r.experiment_seq);
        match out.iter_mut().find(|o| o.capability == r.capability) {
            Some(o) if (o.generation, o.experiment_seq) <= key => *o = r,
            Some(_) => {}
            None => out.push(r),
        }
    }
    out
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

/// Fold the latest manifest, latest heartbeat and the ledger rows into the project view.
/// Capabilities come from the manifest; ones only seen in the ledger are listed after them.
#[must_use]
pub fn project_view(
    project: &str,
    model: &str,
    manifest: Option<&CapabilityManifest>,
    heartbeat: Option<&CapabilityHeartbeat>,
    rows: &[LedgerRow],
) -> ProjectView {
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
        let pulse = heartbeat.and_then(|hb| hb.capabilities.iter().find(|p| p.id == id));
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
            mode: pulse.map_or_else(
                || entry.map_or(CapabilityMode::Shadow, |e| e.mode),
                |p| p.mode,
            ),
            armed: pulse.is_some_and(|p| p.armed),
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
        champion_sha256: heartbeat.and_then(|h| h.champion_sha256.clone()),
        last_heartbeat_ms: heartbeat.map(|h| h.ts_ms),
        host: heartbeat.and_then(|h| h.host.clone()),
        experiments: mine().filter(|r| r.kind == LedgerKind::Experiment).count() as u64,
        promoted: mine()
            .filter(|r| r.kind == LedgerKind::Experiment && r.verdict == Some(Verdict::Promoted))
            .count() as u64,
        capabilities: caps,
    }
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
/// `watt_rl_project_elo`, `watt_rl_champion_generation`, `watt_rl_experiments_total`,
/// `watt_rl_promotions_total`, `watt_rl_heartbeat_timestamp_seconds`,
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
            "watt_rl_experiments_total",
            "counter",
            "Experiment rows in the ledger.",
        ),
        (
            "watt_rl_promotions_total",
            "counter",
            "Promoted experiment rows in the ledger.",
        ),
        (
            "watt_rl_heartbeat_timestamp_seconds",
            "gauge",
            "Unix time of the last runtime heartbeat.",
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
            "watt_rl_experiments_total",
            &pm,
            v.experiments as f64,
        );
        sample(&mut out, "watt_rl_promotions_total", &pm, v.promoted as f64);
        if let Some(ts) = v.last_heartbeat_ms {
            sample(
                &mut out,
                "watt_rl_heartbeat_timestamp_seconds",
                &pm,
                ts as f64 / 1000.0,
            );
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
pub fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    push_esc(out, s);
    out.push('"');
}
