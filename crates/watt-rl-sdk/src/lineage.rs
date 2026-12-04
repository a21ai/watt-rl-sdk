//! Official Fleet Experiment Ledger (`ExperimentRecord`, `compute_intelligence_elo`,
//! `append_fleet_experiment` -> `~/.area21/lineage/<slug>.jsonl`, `v0.9.3`).
//!
//! Zero-dependency, `#![forbid(unsafe_code)]` append-only JSONL ledger so every promoted win,
//! held candidate, and rejected research run across all Area21 verticals auto-registers into
//! the live RL Command Center Grafana dashboard with uniform generation semantics:
//!
//! - `generation: u64` — **ONLY increments when `verdict == Promoted`** (held/rejected runs
//!   record the `incumbent_generation` they tried to beat).
//! - `experiment_seq: u64` — **auto-increments on EVERY recorded experiment** (`promoted`,
//!   `held`, or `rejected`) per `(project, model)`.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub use crate::introspect::MetricDirection;

/// Verdict of a sealed lockbox evaluation run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ExperimentVerdict {
    #[cfg_attr(feature = "serde", serde(rename = "promoted"))]
    Promoted,
    #[cfg_attr(feature = "serde", serde(rename = "held"))]
    Held,
    #[cfg_attr(feature = "serde", serde(rename = "rejected"))]
    Rejected,
    #[cfg_attr(feature = "serde", serde(rename = "baseline"))]
    Baseline,
    /// An eval-only run: scored, no promotion attempted (`v0.9.8`).
    #[cfg_attr(feature = "serde", serde(rename = "evaluated"))]
    Evaluated,
    /// A job that produced no scorable model (no score, never in an Elo chain).
    #[cfg_attr(feature = "serde", serde(rename = "failed"))]
    Failed,
}

impl std::str::FromStr for ExperimentVerdict {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "promoted" => Ok(Self::Promoted),
            "held" => Ok(Self::Held),
            "rejected" => Ok(Self::Rejected),
            "baseline" => Ok(Self::Baseline),
            "evaluated" => Ok(Self::Evaluated),
            "failed" => Ok(Self::Failed),
            other => Err(format!("unknown verdict `{other}`")),
        }
    }
}

impl ExperimentVerdict {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Promoted => "promoted",
            Self::Held => "held",
            Self::Rejected => "rejected",
            Self::Baseline => "baseline",
            Self::Evaluated => "evaluated",
            Self::Failed => "failed",
        }
    }
}

/// Where a capability's decisions currently go (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LiveStatus {
    /// The model's output makes the production decision.
    #[cfg_attr(feature = "serde", serde(rename = "live"))]
    Live,
    /// The model runs next to production and is compared, but does not decide.
    #[cfg_attr(feature = "serde", serde(rename = "shadow"))]
    Shadow,
    /// The model's output is only logged.
    #[cfg_attr(feature = "serde", serde(rename = "logged_only"))]
    LoggedOnly,
}

impl LiveStatus {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Shadow => "shadow",
            Self::LoggedOnly => "logged_only",
        }
    }

    #[must_use]
    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "live" => Some(Self::Live),
            "shadow" => Some(Self::Shadow),
            "logged_only" => Some(Self::LoggedOnly),
            _ => None,
        }
    }
}

/// Canonical Area21 Fleet Experiment Ledger record (`~/.area21/lineage/<slug>.jsonl`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExperimentRecord {
    /// UTC epoch milliseconds (auto-populated if `0` in [`append_fleet_experiment`]).
    pub ts_ms: i64,
    /// Project slug (e.g. `"shreddys-tacos"`, `"asg-glass"`, `"quant"`).
    pub project: String,
    /// Model identifier within the project (e.g. `"unified-110"`, `"daily-152"`).
    pub model: String,
    /// Capability or head label (e.g. `"revenue_forecast"`, `"call_routing"`).
    pub capability: String,
    /// Unique run identifier.
    pub run_id: String,
    /// Monotonic champion generation: **ONLY increments when `verdict == Promoted`**
    /// (held/rejected runs record the `incumbent_generation` they tried to beat).
    /// Set to `0` to let [`append_fleet_experiment`] auto-resolve from the ledger.
    pub generation: u64,
    /// Monotonic experiment sequence counter per `(project, model)`: auto-increments on
    /// **EVERY** recorded experiment (`promoted`, `held`, or `rejected`).
    /// Set to `0` to let [`append_fleet_experiment`] auto-increment from the ledger.
    pub experiment_seq: u64,
    pub verdict: ExperimentVerdict,
    /// Architecture label (e.g. `"mingru"`, `"deltanet"`, `"wst1_q8"`).
    pub arch: String,
    pub score: f64,
    pub baseline: f64,
    /// Optional theoretical ceiling (e.g. `Some(1.0)` for accuracy / ROC-AUC, `Some(0.0)` for MAE).
    pub ceiling: Option<f64>,
    pub direction: MetricDirection,
    pub metric_desc: String,
    pub job_id: Option<String>,
    /// Score of the decision path that ships today (rule, parser, or old model) on the same
    /// lockbox, in this record's metric (`v0.9.6`).
    pub live_baseline: Option<f64>,
    /// Live status of this capability when the record was written (`v0.9.6`).
    pub live_status: Option<LiveStatus>,
    /// Free-text note (e.g. `"invalid: eval zero-fill + loops ignored"`, `v0.9.6`).
    pub notes: Option<String>,
    /// Lockbox version the score was measured on (`"<project>/<capability>@<hash8>"`, ledger
    /// v2). Computed by the SDK from the lockbox content; see [`crate::elo::lockbox_version_id`].
    pub lockbox: Option<String>,
    /// Standardized Intelligence Elo (`1000.0` = baseline; auto-computed if `0.0` or non-finite).
    pub intelligence_elo: f64,
}

impl ExperimentRecord {
    /// Construct a new [`ExperimentRecord`] with current UTC timestamp and auto-computed
    /// `intelligence_elo`, leaving `generation` and `experiment_seq` at `0` for automatic
    /// monotonic resolution in [`append_fleet_experiment`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        project: impl Into<String>,
        model: impl Into<String>,
        capability: impl Into<String>,
        run_id: impl Into<String>,
        verdict: ExperimentVerdict,
        arch: impl Into<String>,
        score: f64,
        baseline: f64,
        ceiling: Option<f64>,
        direction: MetricDirection,
        metric_desc: impl Into<String>,
    ) -> Self {
        let intelligence_elo = compute_intelligence_elo(score, baseline, ceiling, direction);
        Self {
            ts_ms: now_ms(),
            project: project.into(),
            model: model.into(),
            capability: capability.into(),
            run_id: run_id.into(),
            generation: 0,
            experiment_seq: 0,
            verdict,
            arch: arch.into(),
            score,
            baseline,
            ceiling,
            direction,
            metric_desc: metric_desc.into(),
            job_id: None,
            live_baseline: None,
            live_status: None,
            notes: None,
            lockbox: None,
            intelligence_elo,
        }
    }

    #[inline]
    #[must_use]
    pub fn with_job_id(mut self, job_id: impl Into<String>) -> Self {
        self.job_id = Some(job_id.into());
        self
    }

    /// Set or clear the Watt training `job_id` (`v0.9.6`).
    #[inline]
    #[must_use]
    pub fn with_job_id_opt(mut self, job_id: Option<impl Into<String>>) -> Self {
        self.job_id = job_id.map(Into::into);
        self
    }

    /// Override the architecture label (e.g. `"wrl7_multihead"`, `"deltanet"`, `v0.9.6`).
    #[inline]
    #[must_use]
    pub fn with_arch(mut self, arch: impl Into<String>) -> Self {
        self.arch = arch.into();
        self
    }

    /// Attach a free-text note (`v0.9.6`).
    #[inline]
    #[must_use]
    pub fn with_notes(mut self, notes: impl Into<String>) -> Self {
        self.notes = Some(notes.into());
        self
    }

    /// Set the lockbox version id (ledger v2).
    #[inline]
    #[must_use]
    pub fn with_lockbox(mut self, lockbox: Option<String>) -> Self {
        self.lockbox = lockbox;
        self
    }

    /// Override the verdict (`v0.9.6`).
    #[inline]
    #[must_use]
    pub const fn with_verdict(mut self, verdict: ExperimentVerdict) -> Self {
        self.verdict = verdict;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_generation(mut self, generation: u64) -> Self {
        self.generation = generation;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_experiment_seq(mut self, experiment_seq: u64) -> Self {
        self.experiment_seq = experiment_seq;
        self
    }

    /// Zero-dependency single-line JSONL serialization matching the Grafana / `dagny_watchdog.py` schema.
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let mut out = String::with_capacity(320);
        let _ = write!(out, "{{\"ts_ms\":{},\"project\":\"", self.ts_ms);
        push_json_esc(&mut out, &self.project);
        out.push_str("\",\"model\":\"");
        push_json_esc(&mut out, &self.model);
        out.push_str("\",\"capability\":\"");
        push_json_esc(&mut out, &self.capability);
        out.push_str("\",\"run_id\":\"");
        push_json_esc(&mut out, &self.run_id);
        let _ = write!(
            out,
            "\",\"generation\":{},\"experiment_seq\":{},\"verdict\":\"{}\",\"arch\":\"",
            self.generation,
            self.experiment_seq,
            self.verdict.as_str(),
        );
        push_json_esc(&mut out, &self.arch);
        let _ = write!(
            out,
            "\",\"score\":{},\"baseline\":{},\"ceiling\":",
            finite_or_zero(self.score),
            finite_or_zero(self.baseline),
        );
        match self.ceiling {
            Some(c) if c.is_finite() => {
                let _ = write!(out, "{c}");
            }
            _ => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"direction\":\"{}\",\"metric_desc\":\"",
            self.direction.as_str()
        );
        push_json_esc(&mut out, &self.metric_desc);
        out.push_str("\",\"live_baseline\":");
        match self.live_baseline {
            Some(v) if v.is_finite() => {
                let _ = write!(out, "{v}");
            }
            _ => out.push_str("null"),
        }
        out.push_str(",\"live_status\":");
        match self.live_status {
            Some(st) => {
                let _ = write!(out, "\"{}\"", st.as_str());
            }
            None => out.push_str("null"),
        }
        if let Some(ref n) = self.notes {
            out.push_str(",\"notes\":\"");
            push_json_esc(&mut out, n);
            out.push('"');
        }
        if let Some(ref lb) = self.lockbox {
            out.push_str(",\"lockbox\":\"");
            push_json_esc(&mut out, lb);
            out.push('"');
        }
        out.push_str(",\"job_id\":");
        match &self.job_id {
            Some(jid) => {
                out.push('"');
                push_json_esc(&mut out, jid);
                out.push('"');
            }
            None => out.push_str("null"),
        }
        let _ = write!(
            out,
            ",\"intelligence_elo\":{}}}",
            finite_or_zero(self.intelligence_elo)
        );
        out
    }
}

/// Pure standardized Intelligence Elo helper (`1000.0` = baseline):
/// - Bounded ceiling metrics (`ceiling: Some(c)`):
///   `1000.0 + 200.0 * log2((ceiling - baseline) / (ceiling - score))` (flipped sign for `LowerIsBetter`),
///   so halving the remaining gap to `ceiling` adds exactly `+200.0` Elo.
/// - Unbounded ratio/MAE metrics (`ceiling: None`):
///   `1000.0 + 200.0 * log2(ratio)` (`score / baseline` for `HigherIsBetter`, `baseline / score`
///   for `LowerIsBetter`).
#[must_use]
pub fn compute_intelligence_elo(
    score: f64,
    baseline: f64,
    ceiling: Option<f64>,
    direction: MetricDirection,
) -> f64 {
    watt_train_schema::control::intelligence_elo(score, baseline, ceiling, direction.into())
}

/// Resolve the fleet lineage directory (`AREA21_LINEAGE_DIR` if set, else `~/.area21/lineage`).
#[must_use]
pub fn fleet_lineage_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("AREA21_LINEAGE_DIR") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    home.join(".area21").join("lineage")
}

/// Resolve the canonical JSONL path for `project` (`<lineage_dir>/<slug>.jsonl`).
#[must_use]
pub fn fleet_lineage_path(project: &str) -> PathBuf {
    fleet_lineage_dir().join(format!("{}.jsonl", sanitize_slug(project)))
}

/// Append `record` atomically to `~/.area21/lineage/<slug>.jsonl` (overridable via
/// `AREA21_LINEAGE_DIR`, creating the directory if missing).
///
/// Automatically resolves:
/// - `experiment_seq`: increments monotonically per `(project, model, capability)` across ALL
///   verdicts when `0` (per `(project, model)` before `v0.9.6`; see [`CounterScope`]).
/// - `generation`: increments **ONLY** when `verdict == ExperimentVerdict::Promoted` (held/rejected
///   runs keep the current incumbent generation) when `0`.
/// - `intelligence_elo`: auto-computed via [`compute_intelligence_elo`] when `0.0` or non-finite.
/// - `ts_ms`: current UTC epoch milliseconds when `0`.
pub fn append_fleet_experiment(record: &ExperimentRecord) -> io::Result<ExperimentRecord> {
    let dir = fleet_lineage_dir();
    append_fleet_experiment_to(&dir, record)
}

/// Same as [`append_fleet_experiment`], writing into an explicit directory `dir`.
pub fn append_fleet_experiment_to(
    dir: &Path,
    record: &ExperimentRecord,
) -> io::Result<ExperimentRecord> {
    append_fleet_experiment_scoped_to(dir, record, CounterScope::Capability)
}

/// Which ledger records share one `generation` / `experiment_seq` counter (`v0.9.6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CounterScope {
    /// One counter per `(project, model)` (the `v0.9.3`–`v0.9.5` behavior).
    Model,
    /// One counter per `(project, model, capability)` (default since `v0.9.6`), so heads of a
    /// unified multi-head model (e.g. `nft_true_value` vs `feed_ranker`) never interleave
    /// generations. Identical to `Model` for single-capability models.
    #[default]
    Capability,
}

/// Current incumbent for `(project, model, capability)` from `~/.area21/lineage` (alias of
/// [`read_fleet_incumbent`], `v0.9.6`).
#[must_use]
pub fn incumbent(project: &str, model: &str, capability: &str) -> Option<ExperimentRecord> {
    read_fleet_incumbent(project, model, capability)
}

/// Same as [`append_fleet_experiment_to`] with an explicit [`CounterScope`] (`v0.9.6`).
pub fn append_fleet_experiment_scoped_to(
    dir: &Path,
    record: &ExperimentRecord,
    scope: CounterScope,
) -> io::Result<ExperimentRecord> {
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.jsonl", sanitize_slug(&record.project)));

    let cap = match scope {
        CounterScope::Model => None,
        CounterScope::Capability => Some(record.capability.as_str()),
    };
    let (max_seq, max_promoted_gen) = scan_counters(&path, &record.project, &record.model, cap);

    let mut finalized = record.clone();
    if finalized.ts_ms == 0 {
        finalized.ts_ms = now_ms();
    }
    if finalized.experiment_seq == 0 {
        finalized.experiment_seq = max_seq + 1;
    }
    if finalized.generation == 0 {
        finalized.generation = match finalized.verdict {
            ExperimentVerdict::Promoted => max_promoted_gen + 1,
            ExperimentVerdict::Held
            | ExperimentVerdict::Rejected
            | ExperimentVerdict::Baseline
            | ExperimentVerdict::Evaluated
            | ExperimentVerdict::Failed => max_promoted_gen,
        };
    }
    if !finalized.intelligence_elo.is_finite() || finalized.intelligence_elo == 0.0 {
        finalized.intelligence_elo = compute_intelligence_elo(
            finalized.score,
            finalized.baseline,
            finalized.ceiling,
            finalized.direction,
        );
    }

    let mut line = finalized.to_json_line();
    line.push('\n');

    let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
    file.write_all(line.as_bytes())?;
    file.flush()?;
    Ok(finalized)
}

/// Read `(max_experiment_seq, max_promoted_generation)` for `(project, model)` — or for
/// `(project, model, capability)` when `capability` is `Some` — from the ledger in `dir`
/// (`v0.9.6`). Correction lines are ignored.
#[must_use]
pub fn fleet_counters_in(
    dir: &Path,
    project: &str,
    model: &str,
    capability: Option<&str>,
) -> (u64, u64) {
    let path = dir.join(format!("{}.jsonl", sanitize_slug(project)));
    scan_counters(&path, project, model, capability)
}

fn scan_counters(path: &Path, project: &str, model: &str, capability: Option<&str>) -> (u64, u64) {
    let Ok(contents) = fs::read_to_string(path) else {
        return (0, 0);
    };
    let mut max_seq = 0u64;
    let mut max_promoted_gen = 0u64;
    let proj_needle = format!("\"project\":\"{}\"", escape_json(project));
    let model_needle = format!("\"model\":\"{}\"", escape_json(model));
    let cap_needle = capability.map(|c| format!("\"capability\":\"{}\"", escape_json(c)));

    for line in contents.lines() {
        if !line.contains(&proj_needle) || !line.contains(&model_needle) {
            continue;
        }
        if line.contains(AUX_KIND_NEEDLE) {
            continue;
        }
        if let Some(ref cn) = cap_needle {
            if !line.contains(cn.as_str()) {
                continue;
            }
        }
        if let Some(seq) = extract_u64_field(line, "\"experiment_seq\":") {
            max_seq = max_seq.max(seq);
        } else {
            // Backfill legacy lines without experiment_seq by counting occurrences.
            max_seq += 1;
        }
        if line.contains("\"verdict\":\"promoted\"") {
            if let Some(gen) = extract_u64_field(line, "\"generation\":") {
                max_promoted_gen = max_promoted_gen.max(gen);
            }
        }
    }
    (max_seq, max_promoted_gen)
}

pub(crate) const CORRECTION_KIND_NEEDLE: &str = "\"kind\":\"correction\"";
/// Any non-experiment ledger line (corrections, project Elo rows) carries a `"kind"` key.
pub(crate) const AUX_KIND_NEEDLE: &str = "\"kind\":\"";

/// Strict scalar beat in the metric's direction (`v0.9.6`).
///
/// - Ties lose (`candidate == incumbent` is **not** a beat).
/// - A non-finite candidate always loses, and so does any candidate against a non-finite
///   incumbent (`v0.10.0`, fail closed: a NaN incumbent score is a broken measurement, not
///   "no incumbent").
/// - `incumbent == None` (no incumbent exists yet) is beaten by any finite candidate.
#[inline]
#[must_use]
pub fn strictly_beats(candidate: f64, incumbent: Option<f64>, direction: MetricDirection) -> bool {
    if !candidate.is_finite() {
        return false;
    }
    let Some(inc) = incumbent else {
        return true;
    };
    if !inc.is_finite() {
        return false;
    }
    match direction {
        MetricDirection::HigherIsBetter => candidate > inc,
        MetricDirection::LowerIsBetter => candidate < inc,
    }
}

/// Append-only correction of an earlier ledger record (`v0.9.6`).
///
/// Lets operators fix false `promoted` rows (e.g. regressions promoted by a gate that only
/// compared against a static baseline) without rewriting history. Readers such as
/// [`read_fleet_incumbent_from`] apply corrections; counters ignore correction lines.
#[derive(Debug, Clone, PartialEq)]
pub struct FleetCorrection {
    /// UTC epoch milliseconds (auto-populated if `0`).
    pub ts_ms: i64,
    pub project: String,
    pub model: String,
    pub capability: String,
    /// `experiment_seq` of the record being corrected.
    pub corrects_experiment_seq: u64,
    /// Verdict the corrected record should have carried (usually `Rejected` or `Held`).
    pub corrected_verdict: ExperimentVerdict,
    /// Human-readable reason (e.g. `"regression: MAE 0.385 -> 0.445 vs incumbent"`).
    pub reason: String,
    /// Narrow the correction to the row with this `run_id` (`v0.10.0`). Ledgers where
    /// `experiment_seq` restarted have several rows with one seq; without a run id a correction
    /// applies to all of them.
    pub corrects_run_id: Option<String>,
}

impl FleetCorrection {
    /// Target only the row with this `run_id` (see [`Self::corrects_run_id`]).
    #[must_use]
    pub fn with_run_id(mut self, run_id: impl Into<String>) -> Self {
        self.corrects_run_id = Some(run_id.into());
        self
    }

    /// `true` when this correction applies to the row `(experiment_seq, run_id)`.
    #[must_use]
    pub fn targets(&self, experiment_seq: u64, run_id: &str) -> bool {
        self.corrects_experiment_seq == experiment_seq
            && self.corrects_run_id.as_deref().is_none_or(|r| r == run_id)
    }

    #[must_use]
    pub fn new(
        project: impl Into<String>,
        model: impl Into<String>,
        capability: impl Into<String>,
        corrects_experiment_seq: u64,
        corrected_verdict: ExperimentVerdict,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            ts_ms: now_ms(),
            project: project.into(),
            model: model.into(),
            capability: capability.into(),
            corrects_experiment_seq,
            corrected_verdict,
            reason: reason.into(),
            corrects_run_id: None,
        }
    }

    /// Single-line JSONL form (`"kind":"correction"`; deliberately carries no `verdict` or
    /// `experiment_seq` key so older readers never count it as an experiment or promotion).
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            "{{\"ts_ms\":{},\"kind\":\"correction\",\"project\":\"",
            self.ts_ms
        );
        push_json_esc(&mut out, &self.project);
        out.push_str("\",\"model\":\"");
        push_json_esc(&mut out, &self.model);
        out.push_str("\",\"capability\":\"");
        push_json_esc(&mut out, &self.capability);
        let _ = write!(
            out,
            "\",\"corrects_experiment_seq\":{},\"corrected_verdict\":\"{}\",\"reason\":\"",
            self.corrects_experiment_seq,
            self.corrected_verdict.as_str()
        );
        push_json_esc(&mut out, &self.reason);
        out.push('"');
        if let Some(run) = &self.corrects_run_id {
            out.push_str(",\"corrects_run_id\":\"");
            push_json_esc(&mut out, run);
            out.push('"');
        }
        out.push('}');
        out
    }
}

/// Append a [`FleetCorrection`] to `~/.area21/lineage/<slug>.jsonl` (`v0.9.6`).
pub fn append_fleet_correction(correction: &FleetCorrection) -> io::Result<FleetCorrection> {
    append_fleet_correction_to(&fleet_lineage_dir(), correction)
}

/// Same as [`append_fleet_correction`], writing into an explicit directory `dir`.
pub fn append_fleet_correction_to(
    dir: &Path,
    correction: &FleetCorrection,
) -> io::Result<FleetCorrection> {
    if correction.corrects_experiment_seq == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "FleetCorrection.corrects_experiment_seq must be >= 1",
        ));
    }
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.jsonl", sanitize_slug(&correction.project)));
    let mut finalized = correction.clone();
    if finalized.ts_ms == 0 {
        finalized.ts_ms = now_ms();
    }
    let mut line = finalized.to_json_line();
    line.push('\n');
    let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
    file.write_all(line.as_bytes())?;
    file.flush()?;
    Ok(finalized)
}

/// Read the current incumbent for `(project, model, capability)` from `~/.area21/lineage`
/// (`v0.9.6`). See [`read_fleet_incumbent_from`].
#[must_use]
pub fn read_fleet_incumbent(
    project: &str,
    model: &str,
    capability: &str,
) -> Option<ExperimentRecord> {
    read_fleet_incumbent_from(&fleet_lineage_dir(), project, model, capability)
}

/// Read the latest `promoted` record for `(project, model, capability)` from the ledger in
/// `dir`, skipping any record whose `experiment_seq` was later demoted by a
/// [`FleetCorrection`] (`v0.9.6`). Returns `None` when no valid promotion exists.
#[must_use]
pub fn read_fleet_incumbent_from(
    dir: &Path,
    project: &str,
    model: &str,
    capability: &str,
) -> Option<ExperimentRecord> {
    let path = dir.join(format!("{}.jsonl", sanitize_slug(project)));
    let contents = fs::read_to_string(path).ok()?;
    let mut demoted: Vec<(u64, Option<String>)> = Vec::new();
    let mut promoted: Vec<ExperimentRecord> = Vec::new();
    for line in contents.lines() {
        if extract_str_field(line, "\"project\":").as_deref() != Some(project)
            || extract_str_field(line, "\"model\":").as_deref() != Some(model)
            || extract_str_field(line, "\"capability\":").as_deref() != Some(capability)
        {
            continue;
        }
        if line.contains(CORRECTION_KIND_NEEDLE) {
            if let Some(seq) = extract_u64_field(line, "\"corrects_experiment_seq\":") {
                let key = (seq, extract_str_field(line, "\"corrects_run_id\":"));
                if extract_str_field(line, "\"corrected_verdict\":").as_deref() == Some("promoted")
                {
                    demoted.retain(|d| *d != key);
                } else {
                    demoted.push(key);
                }
            }
            continue;
        }
        if line.contains(AUX_KIND_NEEDLE) {
            continue;
        }
        if line.contains("\"verdict\":\"promoted\"") {
            if let Some(rec) = parse_record_line(line) {
                promoted.push(rec);
            }
        }
    }
    promoted
        .into_iter()
        .filter(|r| {
            !demoted.iter().any(|(seq, run)| {
                *seq == r.experiment_seq && run.as_deref().is_none_or(|x| x == r.run_id)
            })
        })
        .max_by(|a, b| {
            a.generation
                .cmp(&b.generation)
                .then(a.experiment_seq.cmp(&b.experiment_seq))
        })
}

/// Parse one ledger JSONL line written by [`ExperimentRecord::to_json_line`] (`v0.9.6`).
#[must_use]
pub fn parse_record_line(line: &str) -> Option<ExperimentRecord> {
    if line.contains(AUX_KIND_NEEDLE) {
        return None;
    }
    let verdict = match extract_str_field(line, "\"verdict\":")?.as_str() {
        "promoted" => ExperimentVerdict::Promoted,
        "held" => ExperimentVerdict::Held,
        "rejected" => ExperimentVerdict::Rejected,
        "baseline" => ExperimentVerdict::Baseline,
        "evaluated" => ExperimentVerdict::Evaluated,
        _ => return None,
    };
    Some(ExperimentRecord {
        ts_ms: extract_f64_field(line, "\"ts_ms\":").map_or(0, |v| v as i64),
        project: extract_str_field(line, "\"project\":")?,
        model: extract_str_field(line, "\"model\":")?,
        capability: extract_str_field(line, "\"capability\":").unwrap_or_default(),
        run_id: extract_str_field(line, "\"run_id\":").unwrap_or_default(),
        generation: extract_u64_field(line, "\"generation\":").unwrap_or(0),
        experiment_seq: extract_u64_field(line, "\"experiment_seq\":").unwrap_or(0),
        verdict,
        arch: extract_str_field(line, "\"arch\":").unwrap_or_default(),
        score: extract_f64_field(line, "\"score\":").unwrap_or(0.0),
        baseline: extract_f64_field(line, "\"baseline\":").unwrap_or(0.0),
        ceiling: extract_f64_field(line, "\"ceiling\":"),
        direction: MetricDirection::parse_str(
            &extract_str_field(line, "\"direction\":").unwrap_or_default(),
        ),
        metric_desc: extract_str_field(line, "\"metric_desc\":").unwrap_or_default(),
        job_id: extract_str_field(line, "\"job_id\":"),
        live_baseline: extract_f64_field(line, "\"live_baseline\":"),
        notes: extract_str_field(line, "\"notes\":"),
        lockbox: extract_str_field(line, "\"lockbox\":"),
        live_status: extract_str_field(line, "\"live_status\":")
            .as_deref()
            .and_then(LiveStatus::parse_str),
        intelligence_elo: extract_f64_field(line, "\"intelligence_elo\":").unwrap_or(1000.0),
    })
}

/// Project-level Intelligence Elo for one generation of a project's model (`v0.9.6`).
///
/// One row per promoted generation; Grafana draws one line per project from these rows
/// regardless of architecture.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectEloRecord {
    pub ts_ms: i64,
    pub project: String,
    /// Generic project model name (e.g. `"Roswell"`).
    pub model: String,
    pub generation: u64,
    /// Architecture metadata only (e.g. `"deltanet"`).
    pub arch: String,
    /// Chained project Elo at this generation (ledger v2; see [`crate::elo`]).
    pub elo: f64,
    /// `"<Name> Gen N"`.
    pub display_name: String,
    pub capabilities: u32,
}

impl ProjectEloRecord {
    /// Single-line JSONL form (`"kind":"project_elo"`).
    #[must_use]
    pub fn to_json_line(&self) -> String {
        let mut out = String::with_capacity(224);
        let _ = write!(
            out,
            "{{\"ts_ms\":{},\"kind\":\"project_elo\",\"project\":\"",
            self.ts_ms
        );
        push_json_esc(&mut out, &self.project);
        out.push_str("\",\"model\":\"");
        push_json_esc(&mut out, &self.model);
        let _ = write!(out, "\",\"generation\":{},\"arch\":\"", self.generation);
        push_json_esc(&mut out, &self.arch);
        let _ = write!(
            out,
            "\",\"elo\":{},\"display_name\":\"",
            finite_or_zero(self.elo)
        );
        push_json_esc(&mut out, &self.display_name);
        let _ = write!(out, "\",\"capabilities\":{}}}", self.capabilities);
        out
    }
}

/// Append a [`ProjectEloRecord`] to the project ledger in `dir` (`v0.9.6`).
pub fn append_project_elo_to(dir: &Path, rec: &ProjectEloRecord) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let path = dir.join(format!("{}.jsonl", sanitize_slug(&rec.project)));
    let mut r = rec.clone();
    if r.ts_ms == 0 {
        r.ts_ms = now_ms();
    }
    let mut line = r.to_json_line();
    line.push('\n');
    let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
    file.write_all(line.as_bytes())?;
    file.flush()
}

/// Every record (all verdicts, corrections not applied) for `(project, model)` from the ledger
/// in `dir`, oldest first (`v0.9.6`).
#[must_use]
pub fn read_fleet_history_from(dir: &Path, project: &str, model: &str) -> Vec<ExperimentRecord> {
    let path = dir.join(format!("{}.jsonl", sanitize_slug(project)));
    let Ok(contents) = fs::read_to_string(path) else {
        return Vec::new();
    };
    contents
        .lines()
        .filter_map(parse_record_line)
        .filter(|r| r.project == project && r.model == model)
        .collect()
}

/// Find `key` at a JSON key position (preceded by `{` or `,`), so `"experiment_seq":` never
/// matches inside `"corrects_experiment_seq":`.
fn find_key(line: &str, key: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = line[from..].find(key) {
        let idx = from + rel;
        if idx == 0 || matches!(bytes[idx - 1], b'{' | b',' | b' ') {
            return Some(idx + key.len());
        }
        from = idx + 1;
    }
    None
}

pub(crate) fn extract_str_field(line: &str, key: &str) -> Option<String> {
    let start = find_key(line, key)?;
    let rest = line[start..].trim_start();
    let mut chars = rest.strip_prefix('"')?.chars();
    let mut out = String::new();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let hex: String = chars.by_ref().take(4).collect();
                    let cp = u32::from_str_radix(&hex, 16).ok()?;
                    out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

pub(crate) fn extract_f64_field(line: &str, key: &str) -> Option<f64> {
    let start = find_key(line, key)?;
    let rest = line[start..].trim_start();
    let end = rest
        .bytes()
        .position(|b| !(b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E')))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<f64>().ok()
}

pub(crate) fn extract_u64_field(line: &str, key: &str) -> Option<u64> {
    let start = find_key(line, key)?;
    let rest = line[start..].trim_start();
    let end = rest
        .bytes()
        .position(|b| !b.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<u64>().ok()
}

pub(crate) fn sanitize_slug(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if ch == '-' || ch == '_' || ch == ' ' {
            out.push('-');
        }
    }
    if out.is_empty() {
        "default".to_string()
    } else {
        out
    }
}

pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[inline]
fn finite_or_zero(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_esc(&mut out, s);
    out
}

pub(crate) fn push_json_esc(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Ledger v2 wire rows (`watt_train_schema::control`)
// ---------------------------------------------------------------------------------------------

use watt_train_schema::control as wire;

impl From<MetricDirection> for wire::Direction {
    fn from(d: MetricDirection) -> Self {
        match d {
            MetricDirection::HigherIsBetter => Self::HigherIsBetter,
            MetricDirection::LowerIsBetter => Self::LowerIsBetter,
        }
    }
}

impl From<wire::Direction> for MetricDirection {
    fn from(d: wire::Direction) -> Self {
        match d {
            wire::Direction::HigherIsBetter => Self::HigherIsBetter,
            wire::Direction::LowerIsBetter => Self::LowerIsBetter,
        }
    }
}

impl From<ExperimentVerdict> for wire::Verdict {
    fn from(v: ExperimentVerdict) -> Self {
        match v {
            ExperimentVerdict::Promoted => Self::Promoted,
            ExperimentVerdict::Held => Self::Held,
            ExperimentVerdict::Rejected => Self::Rejected,
            ExperimentVerdict::Baseline => Self::Baseline,
            ExperimentVerdict::Evaluated => Self::Evaluated,
            ExperimentVerdict::Failed => Self::Failed,
        }
    }
}

impl From<wire::Verdict> for ExperimentVerdict {
    fn from(v: wire::Verdict) -> Self {
        match v {
            wire::Verdict::Promoted => Self::Promoted,
            wire::Verdict::Held => Self::Held,
            wire::Verdict::Rejected => Self::Rejected,
            wire::Verdict::Baseline => Self::Baseline,
            wire::Verdict::Evaluated => Self::Evaluated,
            wire::Verdict::Failed => Self::Failed,
        }
    }
}

impl From<LiveStatus> for wire::LiveStatus {
    fn from(v: LiveStatus) -> Self {
        match v {
            LiveStatus::Live => Self::Live,
            LiveStatus::Shadow => Self::Shadow,
            LiveStatus::LoggedOnly => Self::LoggedOnly,
        }
    }
}

impl From<wire::LiveStatus> for LiveStatus {
    fn from(v: wire::LiveStatus) -> Self {
        match v {
            wire::LiveStatus::Live => Self::Live,
            wire::LiveStatus::Shadow => Self::Shadow,
            wire::LiveStatus::LoggedOnly => Self::LoggedOnly,
        }
    }
}

impl ExperimentRecord {
    /// As a ledger v2 wire row (`kind: experiment`).
    #[must_use]
    pub fn to_ledger_row(&self) -> wire::LedgerRow {
        let mut r = wire::LedgerRow::new(
            wire::LedgerKind::Experiment,
            &self.project,
            &self.model,
            &self.capability,
        );
        r.ts_ms = self.ts_ms;
        r.run_id = Some(self.run_id.clone());
        r.generation = Some(self.generation);
        r.experiment_seq = Some(self.experiment_seq);
        r.verdict = Some(self.verdict.into());
        r.arch = Some(self.arch.clone());
        r.score = Some(self.score);
        r.baseline = Some(self.baseline);
        r.ceiling = self.ceiling;
        r.direction = Some(self.direction.into());
        r.metric_desc = Some(self.metric_desc.clone());
        r.job_id.clone_from(&self.job_id);
        r.live_baseline = self.live_baseline;
        r.live_status = self.live_status.map(Into::into);
        r.notes.clone_from(&self.notes);
        r.lockbox.clone_from(&self.lockbox);
        r.intelligence_elo = Some(self.intelligence_elo);
        r
    }

    /// From a ledger v2 wire row (`None` unless it is a complete experiment row).
    #[must_use]
    pub fn from_ledger_row(r: &wire::LedgerRow) -> Option<Self> {
        if r.kind != wire::LedgerKind::Experiment {
            return None;
        }
        let direction: MetricDirection = r.direction?.into();
        let (score, baseline) = (r.score?, r.baseline?);
        Some(Self {
            ts_ms: r.ts_ms,
            project: r.project.clone(),
            model: r.model.clone(),
            capability: r.capability.clone(),
            run_id: r.run_id.clone().unwrap_or_default(),
            generation: r.generation?,
            experiment_seq: r.experiment_seq?,
            verdict: r.verdict?.into(),
            arch: r.arch.clone().unwrap_or_default(),
            score,
            baseline,
            ceiling: r.ceiling,
            direction,
            metric_desc: r.metric_desc.clone().unwrap_or_default(),
            job_id: r.job_id.clone(),
            live_baseline: r.live_baseline,
            live_status: r.live_status.map(Into::into),
            notes: r.notes.clone(),
            lockbox: r.lockbox.clone(),
            intelligence_elo: r
                .intelligence_elo
                .unwrap_or_else(|| compute_intelligence_elo(score, baseline, r.ceiling, direction)),
        })
    }
}

impl FleetCorrection {
    /// As a ledger v2 wire row (`kind: correction`).
    #[must_use]
    pub fn to_ledger_row(&self) -> wire::LedgerRow {
        let mut r = wire::LedgerRow::new(
            wire::LedgerKind::Correction,
            &self.project,
            &self.model,
            &self.capability,
        );
        r.ts_ms = self.ts_ms;
        r.corrects_experiment_seq = Some(self.corrects_experiment_seq);
        r.corrected_verdict = Some(self.corrected_verdict.into());
        r.reason = Some(self.reason.clone());
        r.corrects_run_id.clone_from(&self.corrects_run_id);
        r
    }

    /// Parse a line written by [`Self::to_json_line`].
    #[must_use]
    pub fn parse_line(line: &str) -> Option<Self> {
        if !line.contains(CORRECTION_KIND_NEEDLE) {
            return None;
        }
        let verdict = match extract_str_field(line, "\"corrected_verdict\":")?.as_str() {
            "promoted" => ExperimentVerdict::Promoted,
            "held" => ExperimentVerdict::Held,
            "rejected" => ExperimentVerdict::Rejected,
            "baseline" => ExperimentVerdict::Baseline,
            "evaluated" => ExperimentVerdict::Evaluated,
            _ => return None,
        };
        Some(Self {
            ts_ms: extract_f64_field(line, "\"ts_ms\":").map_or(0, |v| v as i64),
            project: extract_str_field(line, "\"project\":")?,
            model: extract_str_field(line, "\"model\":")?,
            capability: extract_str_field(line, "\"capability\":").unwrap_or_default(),
            corrects_experiment_seq: extract_u64_field(line, "\"corrects_experiment_seq\":")?,
            corrected_verdict: verdict,
            reason: extract_str_field(line, "\"reason\":").unwrap_or_default(),
            corrects_run_id: extract_str_field(line, "\"corrects_run_id\":"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intelligence_elo_matches_bounded_and_unbounded_specs() {
        // Baseline == 1000.0
        assert!(
            (compute_intelligence_elo(0.80, 0.80, Some(1.0), MetricDirection::HigherIsBetter)
                - 1000.0)
                .abs()
                < 1e-9
        );
        // Halving error to ceiling (0.80 -> 0.90 toward 1.0) == +200.0 Elo
        assert!(
            (compute_intelligence_elo(0.90, 0.80, Some(1.0), MetricDirection::HigherIsBetter)
                - 1200.0)
                .abs()
                < 1e-6
        );
        // Unbounded MAE halved (10.0 -> 5.0, LowerIsBetter) == +200.0 Elo
        assert!(
            (compute_intelligence_elo(5.0, 10.0, None, MetricDirection::LowerIsBetter) - 1200.0)
                .abs()
                < 1e-6
        );
        // Unbounded PnL doubled (2.0 -> 4.0, HigherIsBetter) == +200.0 Elo
        assert!(
            (compute_intelligence_elo(4.0, 2.0, None, MetricDirection::HigherIsBetter) - 1200.0)
                .abs()
                < 1e-6
        );
    }

    #[test]
    fn append_fleet_experiment_enforces_distinct_generation_and_experiment_seq() {
        let dir =
            std::env::temp_dir().join(format!("watt_fleet_lineage_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        // 1. First promoted run -> experiment_seq = 1, generation = 1
        let r1 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-001",
            ExperimentVerdict::Promoted,
            "mingru",
            0.85,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        )
        .with_job_id("job-1");
        let w1 = append_fleet_experiment_to(&dir, &r1).unwrap();
        assert_eq!(w1.experiment_seq, 1);
        assert_eq!(w1.generation, 1);
        assert!(w1.intelligence_elo > 1080.0);

        // 2. Rejected run -> experiment_seq = 2, generation stays 1 (incumbent_generation)
        let r2 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-002",
            ExperimentVerdict::Rejected,
            "deltanet",
            0.79,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        );
        let w2 = append_fleet_experiment_to(&dir, &r2).unwrap();
        assert_eq!(w2.experiment_seq, 2);
        assert_eq!(w2.generation, 1);

        // 3. Held run -> experiment_seq = 3, generation stays 1
        let r3 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-003",
            ExperimentVerdict::Held,
            "deltanet",
            0.855,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        );
        let w3 = append_fleet_experiment_to(&dir, &r3).unwrap();
        assert_eq!(w3.experiment_seq, 3);
        assert_eq!(w3.generation, 1);

        // 4. Second promoted run -> experiment_seq = 4, generation = 2
        let r4 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-004",
            ExperimentVerdict::Promoted,
            "deltanet",
            0.90,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        );
        let w4 = append_fleet_experiment_to(&dir, &r4).unwrap();
        assert_eq!(w4.experiment_seq, 4);
        assert_eq!(w4.generation, 2);
        assert!((w4.intelligence_elo - 1200.0).abs() < 1e-6);

        let contents = fs::read_to_string(dir.join("shreddys-tacos.jsonl")).unwrap();
        let lines: Vec<&str> = contents.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(
            lines[0].contains("\"verdict\":\"promoted\"")
                && lines[0].contains("\"generation\":1")
                && lines[0].contains("\"experiment_seq\":1")
        );
        assert!(
            lines[1].contains("\"verdict\":\"rejected\"")
                && lines[1].contains("\"generation\":1")
                && lines[1].contains("\"experiment_seq\":2")
        );
        assert!(
            lines[3].contains("\"verdict\":\"promoted\"")
                && lines[3].contains("\"generation\":2")
                && lines[3].contains("\"experiment_seq\":4")
        );

        // 5. Baseline verdict -> experiment_seq = 5, generation stays 2
        let r5 = ExperimentRecord::new(
            "Shreddy's Tacos",
            "unified-110",
            "revenue",
            "run-000-baseline",
            ExperimentVerdict::Baseline,
            "heuristic",
            0.80,
            0.80,
            Some(1.0),
            MetricDirection::HigherIsBetter,
            "lockbox_r2",
        );
        let w5 = append_fleet_experiment_to(&dir, &r5).unwrap();
        assert_eq!(w5.experiment_seq, 5);
        assert_eq!(w5.generation, 2);
        assert_eq!(w5.verdict.as_str(), "baseline");
        assert!(w5.to_json_line().contains("\"verdict\":\"baseline\""));

        let _ = fs::remove_dir_all(&dir);
    }
}
