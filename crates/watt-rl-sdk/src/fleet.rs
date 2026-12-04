//! One named model per project (`v0.9.6`, Harrison's fleet direction).
//!
//! - **One model per project.** Every capability is a head/task on that model; the lineage
//!   (generation counter, Elo) belongs to the project, not the architecture.
//! - **Named models.** [`ModelId`] is `(project, name)` with a fun generic name (`"Roswell"`,
//!   `"Hookshot"`, `"Ribbit"`); generations are `"<Name> Gen N"`; the architecture is metadata.
//! - **Live-path baseline.** Every capability eval carries the score of whatever decides in
//!   production today ([`LiveBaselineScore`]); promotion must not lose to it.
//! - **Project Elo + scorecard.** [`ProjectScorecard`] ("what the current gen can do") and
//!   [`crate::lineage::ProjectEloRecord`] (one Grafana line per project).
//!
//! Promotion: [`crate::autoloop::ChampionStore::promote_generation`].

use std::io;
use std::path::Path;

use crate::autoloop::{AutoRetrainConfig, ChampionStore, PromoteOutcome, TargetStage};
use crate::lineage::{
    compute_intelligence_elo, strictly_beats, ExperimentRecord, ExperimentVerdict, LiveStatus,
    MetricDirection,
};
use crate::metrics::{LcbGate, LcbGateVerdict};

/// Decision-gate thresholds that ship **with the champion** (`v0.9.6`, Quant).
///
/// The same thresholds the lockbox eval used (e.g. `min_prob = 0.50`, `min_value = 0.0`) are
/// stored in the champion manifest and `champion_meta.json`, so serving can never fall back to
/// an env default that differs from what was evaluated. Lookups **fail closed**: a missing gate
/// is an error, never a default.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecisionGates {
    entries: Vec<(String, f64)>,
}

impl DecisionGates {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set (or replace) gate `name` (non-finite values are rejected at lookup).
    #[must_use]
    pub fn with(mut self, name: impl Into<String>, value: f64) -> Self {
        let name = name.into();
        if let Some(e) = self.entries.iter_mut().find(|(n, _)| *n == name) {
            e.1 = value;
        } else {
            self.entries.push((name, value));
        }
        self
    }

    /// The gate value, or an error if it is missing or non-finite (fail closed).
    pub fn require(&self, name: &str) -> Result<f64, String> {
        match self.entries.iter().find(|(n, _)| n == name) {
            Some((_, v)) if v.is_finite() => Ok(*v),
            Some((_, v)) => Err(format!("decision gate `{name}` is not finite ({v})")),
            None => Err(format!(
                "decision gate `{name}` missing from champion metadata: refusing to act (fail closed)"
            )),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// `(name, value)` pairs in insertion order.
    #[must_use]
    pub fn entries(&self) -> &[(String, f64)] {
        &self.entries
    }

    /// `{"name":value,...}` JSON object.
    #[must_use]
    pub fn to_json_object(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::from("{");
        for (i, (n, v)) in self.entries.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('"');
            for ch in n.chars().filter(|c| *c != '"' && *c != '\\') {
                out.push(ch);
            }
            let _ = write!(out, "\":{}", if v.is_finite() { *v } else { 0.0 });
        }
        out.push('}');
        out
    }

    /// Parse the object written by [`Self::to_json_object`] from a `"gates":{...}` field inside
    /// `src` (`None` if absent).
    #[must_use]
    pub fn from_json_field(src: &str) -> Option<Self> {
        let start = src.find("\"gates\":{")? + "\"gates\":{".len();
        let end = start + src[start..].find('}')?;
        let mut g = Self::new();
        for pair in src[start..end].split(',').filter(|p| !p.trim().is_empty()) {
            let (k, v) = pair.split_once(':')?;
            let k = k.trim().trim_matches('"');
            let v: f64 = v.trim().parse().ok()?;
            g = g.with(k, v);
        }
        Some(g)
    }
}

/// A project's single model: `(project, name)` (`v0.9.6`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ModelId {
    pub project: String,
    /// Generic model name, never an architecture (e.g. `"Roswell"`).
    pub name: String,
}

impl ModelId {
    #[must_use]
    pub fn new(project: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            project: project.into(),
            name: name.into(),
        }
    }

    /// `"<Name> Gen N"`.
    #[must_use]
    pub fn display(&self, generation: u64) -> String {
        format!("{} Gen {generation}", self.name)
    }
}

/// One capability (head/task) of a project model.
#[derive(Debug, Clone, PartialEq)]
pub struct CapabilitySpec {
    pub name: String,
    /// Lockbox metric label (e.g. `"roc_auc"`, `"mae"`).
    pub metric: String,
    pub direction: MetricDirection,
    /// Where this head's output goes today.
    pub status: LiveStatus,
    /// Fixed Elo anchor (score worth Elo 1000), kept constant across generations and
    /// architectures so the project Elo line is comparable (e.g. the first live-path baseline).
    pub anchor: f64,
    /// Optional theoretical ceiling (e.g. `1.0` for AUC, `0.0` for MAE).
    pub ceiling: Option<f64>,
}

impl CapabilitySpec {
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        metric: impl Into<String>,
        direction: MetricDirection,
        status: LiveStatus,
        anchor: f64,
    ) -> Self {
        Self {
            name: name.into(),
            metric: metric.into(),
            direction,
            status,
            anchor,
            ceiling: None,
        }
    }

    #[must_use]
    pub const fn with_ceiling(mut self, ceiling: f64) -> Self {
        self.ceiling = Some(ceiling);
        self
    }
}

/// A project's single model and its capabilities.
///
/// Promotion rule (`v0.9.6`, Harrison): the **primary** capability must strictly beat its bar,
/// and no other capability may regress against its bar. The primary defaults to the first
/// capability ([`Self::with_primary`] to change it).
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectModel {
    pub id: ModelId,
    pub capabilities: Vec<CapabilitySpec>,
    /// Name of the primary capability.
    pub primary: String,
}

impl ProjectModel {
    #[must_use]
    pub fn new(id: ModelId, capabilities: Vec<CapabilitySpec>) -> Self {
        let primary = capabilities
            .first()
            .map(|c| c.name.clone())
            .unwrap_or_default();
        Self {
            id,
            capabilities,
            primary,
        }
    }

    /// Choose the primary capability (must be one of `capabilities`).
    #[must_use]
    pub fn with_primary(mut self, capability: impl Into<String>) -> Self {
        self.primary = capability.into();
        self
    }

    #[must_use]
    pub fn capability(&self, name: &str) -> Option<&CapabilitySpec> {
        self.capabilities.iter().find(|c| c.name == name)
    }
}

/// Score of the decision path that ships today, on the same lockbox and metric.
#[derive(Debug, Clone, PartialEq)]
pub struct LiveBaselineScore {
    /// What it is (e.g. `"rule_parser_v3"`, `"unified_brain_gen4"`).
    pub name: String,
    pub score: f64,
}

/// Lockbox results for one capability of a candidate generation.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CapabilityEval {
    pub capability: String,
    /// Candidate score on the current lockbox.
    pub candidate: f64,
    /// Incumbent re-scored on the current lockbox (falls back to the ledger incumbent's score).
    pub incumbent: Option<f64>,
    /// Live decision path scored on the same lockbox. Required for `LiveStatus::Live` heads.
    pub live_baseline: Option<LiveBaselineScore>,
    /// Optional paired per-sample returns for the LCB gate.
    pub candidate_returns: Vec<f32>,
    pub incumbent_returns: Vec<f32>,
    /// Set by the leakage guard for implausibly perfect scores; `promote_generation` refuses
    /// the generation while any eval carries it (`v0.9.6`).
    pub leak_suspected: bool,
    /// Content hash of the lockbox this eval ran on (ledger v2). `score_capabilities` sets it;
    /// `promote_generation` turns it into the row's lockbox version id and writes a
    /// re-baseline when the incumbent was last scored on another lockbox.
    pub lockbox_hash: Option<u64>,
}

impl CapabilityEval {
    /// Set the lockbox content hash (see [`crate::elo::lockbox_hash_records`]).
    #[must_use]
    pub const fn with_lockbox_hash(mut self, hash: u64) -> Self {
        self.lockbox_hash = Some(hash);
        self
    }

    /// Audited explicit allow for a flagged-but-genuine score (`v0.9.6`).
    #[must_use]
    pub fn with_leak_allowed(mut self) -> Self {
        self.leak_suspected = false;
        self
    }

    #[must_use]
    pub fn new(capability: impl Into<String>, candidate: f64) -> Self {
        Self {
            capability: capability.into(),
            candidate,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn with_incumbent(mut self, score: f64) -> Self {
        self.incumbent = Some(score);
        self
    }

    #[must_use]
    pub fn with_live_baseline(mut self, name: impl Into<String>, score: f64) -> Self {
        self.live_baseline = Some(LiveBaselineScore {
            name: name.into(),
            score,
        });
        self
    }

    #[must_use]
    pub fn with_paired_returns(mut self, candidate: Vec<f32>, incumbent: Vec<f32>) -> Self {
        self.candidate_returns = candidate;
        self.incumbent_returns = incumbent;
        self
    }
}

/// Everything [`ChampionStore::promote_generation`] needs.
#[derive(Debug, Clone, Copy)]
pub struct GenerationCandidate<'a> {
    pub model: &'a ProjectModel,
    pub bytes: &'a [u8],
    /// Architecture metadata (`None` = detect from the checkpoint bytes).
    pub arch: Option<&'a str>,
    pub run_id: &'a str,
    pub job_id: Option<&'a str>,
    pub evals: &'a [CapabilityEval],
    /// Optional paired LCB gate applied to capabilities that carry paired returns.
    pub gate: Option<&'a LcbGate>,
    pub lineage_dir: &'a Path,
    /// Serving thresholds the lockbox eval used; stored with the champion on promotion.
    pub decision_gates: Option<&'a DecisionGates>,
    /// The project's ledger as stored by Watt (`WattControlClient::fetch_ledger`). Unacked
    /// local rows in `lineage_dir` are merged in (deduplicated by `row_id`). `None` reads
    /// only the local spool, which is refused once it has been pruned after a flush (the
    /// history then lives only in Watt/R2).
    pub ledger_rows: Option<&'a [crate::wire::LedgerRow]>,
}

/// Marker written next to a project's local ledger spool once acknowledged rows were pruned
/// (`<slug>.pruned`): from then on the full history is only in Watt.
#[must_use]
pub fn ledger_pruned_marker(lineage_dir: &Path, project: &str) -> std::path::PathBuf {
    lineage_dir.join(format!("{}.pruned", crate::lineage::sanitize_slug(project)))
}

/// The ledger rows `promote_generation` decides on: Watt's rows plus unacked local rows.
fn decision_rows(cand: &GenerationCandidate<'_>) -> io::Result<Vec<crate::wire::LedgerRow>> {
    let project = &cand.model.id.project;
    let local = crate::elo::read_ledger_rows_from(cand.lineage_dir, project);
    let Some(remote) = cand.ledger_rows else {
        if ledger_pruned_marker(cand.lineage_dir, project).exists() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the local ledger spool was pruned after flushing to Watt: pass \
                 GenerationCandidate::ledger_rows from WattControlClient::fetch_ledger",
            ));
        }
        return Ok(local);
    };
    let mut seen: std::collections::HashSet<String> = remote
        .iter()
        .map(|r| r.row_id.clone().unwrap_or_else(|| r.compute_row_id()))
        .collect();
    let mut rows = remote.to_vec();
    for r in local {
        if seen.insert(r.compute_row_id()) {
            rows.push(r);
        }
    }
    Ok(rows)
}

/// Per-capability outcome inside a [`GenerationDecision`].
#[derive(Debug, Clone, PartialEq)]
pub struct CapabilityDecision {
    pub capability: String,
    /// The score to beat: the better of the incumbent and the live-path baseline.
    pub bar: Option<f64>,
    pub candidate: f64,
    pub beat: bool,
    pub regressed: bool,
    pub lcb: Option<LcbGateVerdict>,
    pub elo: f64,
}

/// Result of [`ChampionStore::promote_generation`].
#[derive(Debug, Clone)]
pub struct GenerationDecision {
    pub outcome: PromoteOutcome,
    pub verdict: ExperimentVerdict,
    /// Generation written to the ledger (the new one when promoted, else the incumbent's).
    pub generation: u64,
    /// `"<Name> Gen N"` for `generation`.
    pub display_name: String,
    pub arch: String,
    /// Chain-linked project Elo after this decision (the incumbent's when not promoted;
    /// see [`crate::elo`]). `1000.0` when the project has no promoted generation yet.
    pub project_elo: f64,
    pub capabilities: Vec<CapabilityDecision>,
    /// Ledger rows written (one per capability).
    pub records: Vec<ExperimentRecord>,
}

fn better(a: f64, b: f64, dir: MetricDirection) -> f64 {
    match dir {
        MetricDirection::HigherIsBetter => a.max(b),
        MetricDirection::LowerIsBetter => a.min(b),
    }
}

impl ChampionStore {
    /// Promote a whole generation of a project's single model (`v0.9.6`).
    ///
    /// For every capability the bar is the better of (a) the incumbent re-scored on the
    /// current lockbox (or the ledger incumbent's score) and (b) the live decision path's score
    /// on the same lockbox. Ties and `NaN` lose. [`PromotionRule`] combines capabilities;
    /// an inconclusive paired LCB on a passing generation gives [`PromoteOutcome::Held`].
    ///
    /// Writes one ledger row per capability, all sharing one `experiment_seq` and generation,
    /// to the local spool in `lineage_dir` (flushed to Watt by `WattControlClient`).
    ///
    /// # Errors
    /// `InvalidInput` when a capability of the model has no eval, or a `Live` capability has
    /// no live-path baseline (the decision path that ships must always be scored).
    pub fn promote_generation(
        &self,
        cfg: &AutoRetrainConfig,
        cand: &GenerationCandidate<'_>,
    ) -> io::Result<GenerationDecision> {
        let model = cand.model;
        let id = &model.id;
        for spec in &model.capabilities {
            let Some(ev) = cand.evals.iter().find(|e| e.capability == spec.name) else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("no lockbox eval for capability `{}`", spec.name),
                ));
            };
            if spec.status == LiveStatus::Live && ev.live_baseline.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "capability `{}` is live: score the shipping decision path as \
                         CapabilityEval::live_baseline",
                        spec.name
                    ),
                ));
            }
        }

        let flagged: Vec<&str> = cand
            .evals
            .iter()
            .filter(|e| e.leak_suspected)
            .map(|e| e.capability.as_str())
            .collect();
        if !flagged.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "label leakage guard: implausibly perfect lockbox score for {flagged:?}; fix the \
                     feature/label or allow explicitly with CapabilityEval::with_leak_allowed()"
                ),
            ));
        }
        // Ledger v2: lockbox version per capability, and re-baselines for lockbox changes.
        let mut rows = decision_rows(cand)?;
        let hist = crate::elo::elo_history(&id.project, &id.name, &rows);
        let incumbent_rows = crate::wire::incumbents(&id.project, &id.name, &rows);
        let mut lockboxes: Vec<Option<String>> = Vec::with_capacity(model.capabilities.len());
        let mut rebaselines: Vec<crate::elo::RebaselineRecord> = Vec::new();
        for spec in &model.capabilities {
            let ev = cand
                .evals
                .iter()
                .find(|e| e.capability == spec.name)
                .expect("validated above");
            let lb = ev
                .lockbox_hash
                .map(|h| crate::elo::lockbox_version_id(&id.project, &spec.name, h));
            if let (Some(new), Some(chain)) = (&lb, hist.chain(&spec.name)) {
                if chain.lockbox.as_deref() != Some(new.as_str()) {
                    let rescored = ev.incumbent.filter(|v| v.is_finite());
                    match (rescored, &chain.lockbox) {
                        (None, Some(old)) => {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidInput,
                                format!(
                                    "capability `{}`: lockbox changed ({old} -> {new}); re-score \
                                     the incumbent on the new lockbox as CapabilityEval::incumbent",
                                    spec.name
                                ),
                            ));
                        }
                        (None, None) => {}
                        (Some(score_new), _) => rebaselines.push(crate::elo::RebaselineRecord {
                            ts_ms: 0,
                            project: id.project.clone(),
                            model: id.name.clone(),
                            capability: spec.name.clone(),
                            old_lockbox: chain.lockbox.clone(),
                            new_lockbox: new.clone(),
                            incumbent_generation: chain.generation,
                            incumbent_score_old: Some(chain.incumbent_score),
                            incumbent_score_new: score_new,
                            applies_before_seq: None,
                            source: "auto".to_string(),
                            notes: None,
                        }),
                    }
                }
            }
            lockboxes.push(lb);
        }

        let arch = cand.arch.map_or_else(
            || crate::meta::detect_arch_label(cand.bytes).to_string(),
            str::to_string,
        );
        let mut decisions = Vec::with_capacity(model.capabilities.len());
        let mut lcb_inconclusive = false;
        for spec in &model.capabilities {
            let ev = cand
                .evals
                .iter()
                .find(|e| e.capability == spec.name)
                .expect("validated above");
            let incumbent = ev.incumbent.or_else(|| {
                incumbent_rows
                    .iter()
                    .find(|r| r.capability == spec.name)
                    .and_then(|r| r.score)
            });
            let baseline = ev.live_baseline.as_ref().map(|b| b.score);
            let bar = match (
                incumbent.filter(|v| v.is_finite()),
                baseline.filter(|v| v.is_finite()),
            ) {
                (Some(a), Some(b)) => Some(better(a, b, spec.direction)),
                (a, b) => a.or(b),
            };
            let beat = strictly_beats(ev.candidate, bar, spec.direction);
            let regressed = !ev.candidate.is_finite()
                || bar.is_some_and(|b| strictly_beats(b, Some(ev.candidate), spec.direction));
            let lcb = match cand.gate {
                Some(g) if !ev.candidate_returns.is_empty() => {
                    let v = g.evaluate_paired(&ev.candidate_returns, &ev.incumbent_returns);
                    if !v.passed {
                        lcb_inconclusive = true;
                    }
                    Some(v)
                }
                _ => None,
            };
            decisions.push(CapabilityDecision {
                capability: spec.name.clone(),
                bar,
                candidate: ev.candidate,
                beat,
                regressed,
                lcb,
                elo: compute_intelligence_elo(
                    ev.candidate,
                    spec.anchor,
                    spec.ceiling,
                    spec.direction,
                ),
            });
        }

        if !model.capabilities.iter().any(|c| c.name == model.primary) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "primary capability `{}` is not one of the model's capabilities",
                    model.primary
                ),
            ));
        }
        let rule_ok = decisions
            .iter()
            .any(|d| d.capability == model.primary && d.beat)
            && decisions
                .iter()
                .all(|d| d.capability == model.primary || !d.regressed);

        let mine = || {
            rows.iter().filter(|r| {
                r.project == id.project
                    && r.model == id.name
                    && r.kind == crate::wire::LedgerKind::Experiment
            })
        };
        let max_seq = mine().filter_map(|r| r.experiment_seq).max().unwrap_or(0);
        let ledger_gen = mine()
            .filter(|r| r.verdict == Some(crate::wire::Verdict::Promoted))
            .filter_map(|r| r.generation)
            .max()
            .unwrap_or(0);
        let incumbent_gen = self.champion_generation().max(ledger_gen);
        let (outcome, verdict) = if !rule_ok {
            (
                PromoteOutcome::RejectedDidNotBeatChampion,
                ExperimentVerdict::Rejected,
            )
        } else if lcb_inconclusive {
            (PromoteOutcome::Held, ExperimentVerdict::Held)
        } else if cfg.target_stage == TargetStage::Live && !cfg.allow_live_auto_promote {
            (PromoteOutcome::RejectedLiveGuard, ExperimentVerdict::Held)
        } else {
            let primary = model.capabilities.first();
            let meta = crate::autoloop::ChampionMeta {
                gates: cand.decision_gates.cloned().unwrap_or_default(),
                project: Some(id.project.clone()),
                model_name: Some(id.name.clone()),
                arch: Some(arch.clone()),
                scores: crate::autoloop::ChampionScores {
                    lockbox_score: primary
                        .and_then(|p| decisions.iter().find(|d| d.capability == p.name))
                        .map(|d| d.candidate),
                    metric: primary.map(|p| p.metric.clone()),
                    direction: primary.map(|p| p.direction),
                    ..Default::default()
                },
                ..Default::default()
            };
            let gen = self.install_with_meta(cand.bytes, meta, Some(incumbent_gen + 1))?;
            (
                PromoteOutcome::Promoted { generation: gen },
                ExperimentVerdict::Promoted,
            )
        };
        let generation = match outcome {
            PromoteOutcome::Promoted { generation } => generation,
            _ => incumbent_gen,
        };

        for r in &rebaselines {
            rows.push(crate::elo::append_rebaseline_to(cand.lineage_dir, r)?.to_ledger_row());
        }
        let seq = max_seq + 1;
        let mut records = Vec::with_capacity(decisions.len());
        for ((spec, d), lockbox) in model.capabilities.iter().zip(&decisions).zip(&lockboxes) {
            let ev = cand.evals.iter().find(|e| e.capability == spec.name);
            let mut rec = ExperimentRecord::new(
                &id.project,
                &id.name,
                &spec.name,
                cand.run_id,
                verdict,
                &arch,
                d.candidate,
                spec.anchor,
                spec.ceiling,
                spec.direction,
                &spec.metric,
            )
            .with_job_id_opt(cand.job_id)
            .with_experiment_seq(seq)
            .with_lockbox(lockbox.clone());
            rec.generation = generation;
            rec.live_status = Some(spec.status);
            rec.live_baseline = ev.and_then(|e| e.live_baseline.as_ref()).map(|b| b.score);
            let written = crate::lineage::append_fleet_experiment_scoped_to(
                cand.lineage_dir,
                &rec,
                crate::lineage::CounterScope::Model,
            )?;
            rows.push(written.to_ledger_row());
            records.push(written);
        }
        // Elo is derived from the ledger (Watt serves the same replay); no local Elo cache.
        let project_elo = crate::elo::elo_history(&id.project, &id.name, &rows)
            .latest()
            .map_or(1000.0, |p| p.elo);
        Ok(GenerationDecision {
            outcome,
            verdict,
            generation,
            display_name: id.display(generation),
            arch,
            project_elo,
            capabilities: decisions,
            records,
        })
    }
}

/// One row of "what the current gen can do".
#[derive(Debug, Clone, PartialEq)]
pub struct ScorecardRow {
    pub capability: String,
    pub metric: String,
    pub direction: MetricDirection,
    pub status: LiveStatus,
    /// Lockbox score of the current champion (`None` if never promoted).
    pub lockbox_score: Option<f64>,
    /// Live decision path score recorded with that promotion.
    pub live_baseline: Option<f64>,
    /// `Some(true)` when the champion strictly beats the live path.
    pub beats_live_path: Option<bool>,
    pub generation: Option<u64>,
}

/// Project scorecard: current generation, Elo, and per-capability table (`v0.9.6`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectScorecard {
    pub model: ModelId,
    pub generation: u64,
    pub display_name: String,
    pub arch: String,
    pub elo: Option<f64>,
    pub rows: Vec<ScorecardRow>,
    /// Chain-linked project Elo history (one point per promoted generation, plus
    /// annotations).
    pub elo_history: crate::elo::EloHistory,
}

/// Build the [`ProjectScorecard`] for `model` from the ledger in `lineage_dir`.
#[must_use]
pub fn project_scorecard_from(lineage_dir: &Path, model: &ProjectModel) -> ProjectScorecard {
    let id = &model.id;
    let mut generation = 0u64;
    let mut arch = String::new();
    let rows = model
        .capabilities
        .iter()
        .map(|spec| {
            let inc = crate::lineage::read_fleet_incumbent_from(
                lineage_dir,
                &id.project,
                &id.name,
                &spec.name,
            );
            if let Some(r) = &inc {
                if r.generation >= generation {
                    generation = r.generation;
                    arch.clone_from(&r.arch);
                }
            }
            let lockbox_score = inc.as_ref().map(|r| r.score);
            let live_baseline = inc.as_ref().and_then(|r| r.live_baseline);
            ScorecardRow {
                capability: spec.name.clone(),
                metric: spec.metric.clone(),
                direction: spec.direction,
                status: spec.status,
                lockbox_score,
                live_baseline,
                beats_live_path: match (lockbox_score, live_baseline) {
                    (Some(s), Some(b)) => Some(strictly_beats(s, Some(b), spec.direction)),
                    _ => None,
                },
                generation: inc.map(|r| r.generation),
            }
        })
        .collect();
    let elo_history = crate::elo::project_elo_history_from(lineage_dir, &id.project, &id.name);
    let elo = elo_history
        .points
        .iter()
        .rev()
        .find(|e| e.generation == generation)
        .map(|e| e.elo);
    ProjectScorecard {
        model: id.clone(),
        generation,
        display_name: id.display(generation),
        arch,
        elo,
        rows,
        elo_history,
    }
}
