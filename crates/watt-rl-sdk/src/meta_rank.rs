//! The Watt ledger as run records, and the Meta champion's shadow ranking of planner
//! candidates ([`meta_scores`], [`ranker`]), for callers without the `watt` facade (Mission
//! Control).
//!
//! A finished job has one ledger row per capability (each judged head; a packed job's
//! candidates are separate runs by [`run_key`] `<job>#<candidate>`: separate models), and
//! is one run: one `RunStarted` record (the config, the decision point) 1 ms before its first
//! row, then its completion: one job-level verdict record and, when the job beat the
//! incumbent, a `Beat` ([`records`] has the rules). One run per row would end every row's
//! outcome window at its sibling row's `RunStarted`, so only a job's last row would see the
//! job's verdict, `Beat` and Elo. Every `RunStarted` also carries the heuristic's causal
//! predictions for its config, from the outcomes of rows strictly before the job (the live
//! paths a Meta model must beat; the field name is the baseline's identity), and the planner's
//! logged `propensity`:
//! - `heuristic_p_beats`: P(the job beats the incumbent) ([`p_label`] over those jobs, each
//!   labelled by the `Beat` rule on those rows): `beats_incumbent`'s live path;
//! - `heuristic_elo_gain`: E[chained Elo gain] ([`expected_elo_gain`]);
//! - `heuristic_margin`: E[the job's lockbox margin] ([`expected_label`] over those jobs'
//!   [`job_margins`], 0 for a job without one, prior their mean): `margin`'s;
//! - `heuristic_p_beat`: the planner's `p_beat` ([`rank_candidates`]), P(live promotion). No
//!   head's live path: it predicts a rarer event than a beat (a held job can beat the
//!   incumbent), so as `beats_incumbent`'s baseline it under-predicted and flattered Meta. It
//!   stays an input, being what the planner ranks by.
//!
//! A run whose job beat the incumbent on its lockbox (every judged, non-tied row's margin
//! over the rescored incumbent, else the baseline, is positive) gets its `Beat` record at its
//! verdict's timestamp, right after the verdict: the `beats_incumbent` head's event. The
//! verdict record carries that `margin` (the min over the judged rows, so `margin > 0` exactly
//! when the `Beat` is emitted): the dense label of the `margin` head.
//!
//! [`RunRecord`] is plain data: categories are names from [`KINDS`], [`ARCHS`], [`MODES`],
//! [`HARDWARE`] and [`NEXT_CONFIGS`]. The facade's `watt::ledger::Run` (a derived event with
//! those variants, in that order) is built from it, and [`RunRecord::event`] encodes it through
//! a spec's event schema exactly as the derive encodes the `Run`.

use crate::event::{variant_index, DynEvent, Event, EventEntity, Value};
use crate::mind::{Mind, SHARDS};
use std::collections::HashMap;
use watt_train_schema::control::{run_key, thin_curve, CurvePoint, LedgerRow, Verdict};
use watt_train_schema::meta::{
    expected_elo_gain, expected_label, ledger_runs, outcomes_from_rows, p_label, params_of,
    rank_candidates, ConfigFeatures, ExperimentOutcome, LedgerRun,
};
use watt_train_schema::spec::{EventSchema, ProjectSpec};

/// Event kinds of the ledger stream.
pub const KINDS: &[&str] = &[
    "RunStarted",
    "RunFinished",
    "RunFailed",
    "Promoted",
    "Rejected",
    "Held",
    "Evaluated",
    // Appended: the indices of the kinds above never move.
    "Beat",
    "EpochEnd",
];
/// Model architectures.
pub const ARCHS: &[&str] = &["MinGru", "DeltaNet", "Other"];
/// Training modes.
pub const MODES: &[&str] = &["Wt02", "PpoCabi", "Other"];
/// Training hardware.
pub const HARDWARE: &[&str] = &["Rtx4090", "M3Max", "Other"];
/// Config changes from a model's previous run (the `next_config` act's choices).
pub const NEXT_CONFIGS: &[&str] = &["Bigger", "Smaller", "SameMoreEpochs", "MoeOn", "SwaOff"];

/// The decision-point kind.
pub const RUN_STARTED: &str = "RunStarted";
const OTHER: &str = "Other";

/// The variant of `list` named `name` ([`variant_index`]'s matching rule).
fn pick(list: &'static [&'static str], name: &str) -> Option<&'static str> {
    list.get(usize::from(variant_index(list, name)?)).copied()
}

/// One event of the ledger stream, as plain data (the fields of `watt::ledger::Run`).
#[derive(Debug, Clone, PartialEq)]
pub struct RunRecord {
    /// `<project>/<model>` (the entity).
    pub model: String,
    pub ts_ms: i64,
    /// One of [`KINDS`].
    pub kind: &'static str,
    pub n_records: Option<u64>,
    pub hidden: Option<u32>,
    pub layers: Option<u32>,
    pub lr: Option<f64>,
    pub epochs: Option<u32>,
    pub gpu_minutes: Option<f64>,
    pub elo_delta: Option<f64>,
    pub elo_per_gpu_min: Option<f64>,
    pub score: Option<f64>,
    /// One of [`ARCHS`].
    pub arch: &'static str,
    /// One of [`MODES`].
    pub mode: &'static str,
    /// One of [`HARDWARE`].
    pub hardware: &'static str,
    pub moe_experts: Option<u32>,
    pub attn_every: Option<u32>,
    /// The heuristic planner's `p_beat` for this run's config (P(live promotion)), from
    /// strictly earlier rows. An input only: no head's live path (see the module docs).
    pub heuristic_p_beat: Option<f64>,
    /// The heuristic's P(the job beats the incumbent on its lockbox) for this run's config:
    /// [`p_label`] over the outcomes of strictly earlier rows, each labelled by [`job_margins`]
    /// on those rows (the `beats_incumbent` head's rule and live path).
    pub heuristic_p_beats: Option<f64>,
    /// The heuristic's expected chained-Elo gain for this run's config ([`expected_elo_gain`]:
    /// 0 unless promoted, as the label), from strictly earlier rows (an input; the live path of
    /// an `elo_gain` head).
    pub heuristic_elo_gain: Option<f64>,
    /// The planner's probability of picking this config (`LedgerRow::propensity`).
    pub propensity: Option<f64>,
    /// The config change from the model's previous run, one of [`NEXT_CONFIGS`].
    pub next: Option<&'static str>,
    /// On the job's verdict record only: its lockbox margin over the incumbent, the min over
    /// its judged rows of [`LedgerRun::gain`] ([`job_margins`]), so `> 0` exactly when the job
    /// beat the incumbent (a `Beat` follows). `None` on every other record and when no row was
    /// judged (a failed job).
    pub margin: Option<f64>,
    /// The heuristic's expected `margin` for this run's config: [`expected_label`] over the
    /// strictly earlier jobs (0 for a job without a margin: the label a slot reads for a
    /// missing value), shrunk toward their mean (0 for none): the `margin` head's live path.
    pub heuristic_margin: Option<f64>,
    /// On an `EpochEnd` record only (one per point of the run's training curve,
    /// `LedgerRow::curve`): the epoch, its train loss, its mean derived val metric over heads
    /// (higher is better) and its wall time since training started, in ms. Raw signal: the
    /// curve's shape is the model's to learn, no slopes or stop rules are derived here.
    pub epoch: Option<u32>,
    pub train_loss: Option<f64>,
    pub val_metric: Option<f64>,
    pub wall_ms: Option<f64>,
}

impl RunRecord {
    /// The config knobs a record carries, as [`ConfigFeatures`] (enough for the change from
    /// it).
    #[must_use]
    pub fn features(&self) -> ConfigFeatures {
        let mut f = ConfigFeatures::unknown("", None);
        (f.hidden, f.layers, f.lr, f.epochs) = (self.hidden, self.layers, self.lr, self.epochs);
        (f.moe_experts, f.attn_every) = (self.moe_experts, self.attn_every);
        f
    }

    /// The `RunStarted` record of config `f` for `model` at `ts_ms` (no heuristic, propensity
    /// or cost yet), with the change from `prev`.
    #[must_use]
    pub fn started(
        model: &str,
        ts_ms: i64,
        f: &ConfigFeatures,
        prev: Option<&ConfigFeatures>,
    ) -> Self {
        Self {
            model: model.to_string(),
            ts_ms,
            kind: RUN_STARTED,
            n_records: f.n_records,
            hidden: f.hidden,
            layers: f.layers,
            lr: f.lr,
            epochs: f.epochs,
            gpu_minutes: None,
            elo_delta: None,
            elo_per_gpu_min: None,
            score: None,
            arch: f
                .arch
                .as_deref()
                .and_then(|a| pick(ARCHS, a))
                .unwrap_or(OTHER),
            mode: pick(MODES, &f.mode).unwrap_or(OTHER),
            hardware: OTHER,
            moe_experts: f.moe_experts,
            attn_every: f.attn_every,
            heuristic_p_beat: None,
            heuristic_p_beats: None,
            heuristic_elo_gain: None,
            propensity: None,
            next: prev.and_then(|p| change(f, p)),
            margin: None,
            heuristic_margin: None,
            epoch: None,
            train_loss: None,
            val_metric: None,
            wall_ms: None,
        }
    }

    /// The field values by name, in the facade `Run`'s field order.
    #[must_use]
    pub fn values(&self) -> [(&'static str, Value<'static>); 25] {
        let n = |x: Option<f64>| x.map_or(Value::Missing, Value::Number);
        let u = |x: Option<u32>| n(x.map(f64::from));
        [
            // The derive's `*self as f64`.
            ("n_records", n(self.n_records.map(|x| x as f64))),
            ("hidden", u(self.hidden)),
            ("layers", u(self.layers)),
            ("lr", n(self.lr)),
            ("epochs", u(self.epochs)),
            ("gpu_minutes", n(self.gpu_minutes)),
            ("elo_delta", n(self.elo_delta)),
            ("elo_per_gpu_min", n(self.elo_per_gpu_min)),
            ("score", n(self.score)),
            ("arch", Value::Category(self.arch)),
            ("mode", Value::Category(self.mode)),
            ("hardware", Value::Category(self.hardware)),
            ("moe_experts", u(self.moe_experts)),
            ("attn_every", u(self.attn_every)),
            ("heuristic_p_beat", n(self.heuristic_p_beat)),
            ("heuristic_p_beats", n(self.heuristic_p_beats)),
            ("heuristic_elo_gain", n(self.heuristic_elo_gain)),
            ("propensity", n(self.propensity)),
            ("next", self.next.map_or(Value::Missing, Value::Category)),
            ("margin", n(self.margin)),
            ("heuristic_margin", n(self.heuristic_margin)),
            ("epoch", u(self.epoch)),
            ("train_loss", n(self.train_loss)),
            ("val_metric", n(self.val_metric)),
            ("wall_ms", n(self.wall_ms)),
        ]
    }

    /// The record as an event of a spec built from `watt::ledger::Run` (its `events` schema),
    /// encoded as the derive encodes the `Run`.
    ///
    /// # Errors
    /// A schema that is not the ledger stream's (see [`DynEvent::new`]).
    pub fn event(&self, schema: &EventSchema) -> Result<DynEvent, String> {
        DynEvent::new(
            schema,
            self.model.entity_id(),
            self.ts_ms,
            self.kind,
            &self.values(),
        )
    }
}

fn change(f: &ConfigFeatures, p: &ConfigFeatures) -> Option<&'static str> {
    Some(match (params_of(f)?, params_of(p)?) {
        _ if f.moe_experts.is_some() && p.moe_experts.is_none() => "MoeOn",
        _ if f.attn_every.is_none() && p.attn_every.is_some() => "SwaOff",
        (a, b) if a > b => "Bigger",
        (a, b) if a < b => "Smaller",
        _ if f.epochs? > p.epochs? => "SameMoreEpochs",
        _ => return None,
    })
}

/// The heuristic's live predictions for one config.
struct Heuristic {
    /// [`rank_candidates`]' `p_beat`: P(live promotion).
    p_beat: f64,
    /// P(the job beats the incumbent) ([`p_label`] with [`job_margins`]' `> 0`).
    p_beats: f64,
    /// Expected chained-Elo gain ([`expected_elo_gain`]).
    elo: f64,
    /// Expected lockbox margin over the incumbent.
    margin: f64,
}

impl Heuristic {
    /// Fill `r`'s heuristic fields (finite values only).
    fn fill(&self, r: &mut RunRecord) {
        let ok = |v: f64| Some(v).filter(|v| v.is_finite());
        r.heuristic_p_beat = ok(self.p_beat);
        r.heuristic_p_beats = ok(self.p_beats);
        r.heuristic_elo_gain = ok(self.elo);
        r.heuristic_margin = ok(self.margin);
    }
}

/// The heuristic for config `f` over `history`, whose jobs (by `run_id` = [`run_key`]) have
/// the lockbox margins `margins` ([`job_margins`] over the same rows; beat = margin `> 0`).
///
/// The expected margin is the one estimator ([`expected_label`]) of the job's margin, 0 for a
/// job without one (a failed job: its `margin` head label is 0, as the tape reads a missing
/// number), shrunk toward the history's mean (0 for none), as `heuristic_elo_gain` is toward
/// the mean Elo gain.
fn heuristic(
    history: &[ExperimentOutcome],
    margins: &HashMap<String, f64>,
    f: &ConfigFeatures,
) -> Heuristic {
    let (p_beat, _) = p_label(history, f, |h| h.beat);
    let (p_beats, _) = p_label(history, f, |h| {
        margins.get(&h.run_id).is_some_and(|m| *m > 0.0)
    });
    let label = |h: &ExperimentOutcome| margins.get(&h.run_id).copied().unwrap_or(0.0);
    let prior = if history.is_empty() {
        0.0
    } else {
        history.iter().map(label).sum::<f64>() / history.len() as f64
    };
    Heuristic {
        p_beat,
        p_beats,
        elo: expected_elo_gain(history, f),
        margin: expected_label(history, f, prior, label).0,
    }
}

/// Each job's lockbox margin over the incumbent (by [`run_key`]: a packed job's candidates
/// are separate), for the jobs with a judged row; the job beat the incumbent iff it is `> 0`.
///
/// A row's margin is [`LedgerRun::gain`]: `score − incumbent_score` (the champion rescored on
/// the same lockbox), else `score − baseline` (a first model), sign-flipped when lower is
/// better. A row is judged when it did not fail and has a finite, non-zero margin: an exact
/// tie (a constant or one-class head scoring the incumbent's value, e.g. `0 vs 0`) says
/// nothing either way, and counting it as a loss would veto every beat of a job carrying one.
/// A job's margin is the min over its judged rows (one per capability), so it beats exactly
/// when it has at least one judged row and every one has a margin `> 0`: a candidate that wins
/// one head and loses another did not beat the incumbent (and its margin is the loss). A row
/// without a job key is its own job ([`job_margin`]).
fn job_margins(runs: &[LedgerRun<'_>]) -> HashMap<String, f64> {
    let mut jobs: HashMap<String, f64> = HashMap::with_capacity(runs.len());
    for r in runs {
        let Some(gain) = margin(r) else {
            continue;
        };
        let key = run_key(r.row);
        if key.is_empty() {
            continue;
        }
        let m = jobs.entry(key).or_insert(gain);
        *m = m.min(gain);
    }
    jobs
}

/// A judged row's margin ([`job_margins`]).
fn margin(r: &LedgerRun<'_>) -> Option<f64> {
    let judged = r.row.verdict != Some(Verdict::Failed);
    r.gain.filter(|g| judged && g.is_finite() && *g != 0.0)
}

/// `r`'s job's margin ([`job_margins`]; a row without a job key: its own).
fn job_margin(jobs: &HashMap<String, f64>, r: &LedgerRun<'_>) -> Option<f64> {
    let key = run_key(r.row);
    if key.is_empty() {
        return margin(r);
    }
    jobs.get(&key).copied()
}

/// A row's verdict as a kind of [`KINDS`].
fn row_kind(row: &LedgerRow) -> &'static str {
    match row.verdict {
        Some(Verdict::Failed) => "RunFailed",
        v => v
            .and_then(|v| pick(KINDS, v.as_str()))
            .unwrap_or("Evaluated"),
    }
}

/// The job-level verdict kinds, strongest first: a job is `Promoted` when any of its rows
/// promoted, else `Held` when any held, else `Rejected` when any was rejected, else
/// `Evaluated` (scored without a promotion attempt, or a verdict with no kind of its own),
/// else `RunFailed` (every row failed).
const JOB_KINDS: &[&str] = &["Promoted", "Held", "Rejected", "Evaluated", "RunFailed"];

/// The rank of a row kind in [`JOB_KINDS`] (lower is stronger).
fn strength(kind: &str) -> usize {
    JOB_KINDS
        .iter()
        .position(|k| *k == kind)
        .unwrap_or(JOB_KINDS.len())
}

/// Ledger rows (any order) as records in stream order: one run per job ([`run_key`], per
/// model; a row without a job key is its own job, and a packed job's candidates are separate
/// runs: separate models).
///
/// A job has one row per capability (each judged head) but is one decision: one `RunStarted`
/// 1 ms before its first row, with the config of its first row that has a parseable job (else
/// its first row), the first logged `propensity` and `hardware`, and the job's `gpu_minutes`
/// (the max over its rows, as [`outcomes_from_rows`]). Its completion follows at its last
/// row's timestamp: one verdict record of the job-level kind ([`JOB_KINDS`]: `Promoted` if any
/// row promoted, else `Held`, else `Rejected`, else `Evaluated`, else `RunFailed`) carrying the
/// `score` of the first row with that verdict, and, when `Promoted`, `elo_delta` = the job's
/// chained Elo gain summed over its rows (exactly [`outcomes_from_rows`]' per-job
/// `elo_delta`); then `Beat` when the job beat the incumbent. So every outcome window (until
/// the model's next `RunStarted`) holds its whole job's verdict, instead of only the job's
/// last row seeing it. The verdict record also carries the job's `margin` ([`job_margins`]).
///
/// A run with a training curve (`LedgerRow::curve`, from the first of its rows that has one:
/// they share it) has one `EpochEnd` record per point (a repeated epoch once, at most 40),
/// carrying the `RunStarted`'s config and heuristic plus the point's raw `epoch`,
/// `train_loss`, `val_metric` and `wall_ms`, at strictly increasing timestamps strictly
/// between its `RunStarted` and its verdict, placed by the point's share of the run's wall
/// time (else of its epoch count). The `RunStarted` never moves for them (the Mind reads its
/// `dt`, which must not depend on its own run's curve): the verdict (and `Beat`) moves up to
/// `points + 1` ms past the last row instead. So no decision point sees its own run's curve,
/// and every later one of the model sees it as history.
///
/// The heuristic fields are causal: each run's come from [`outcomes_from_rows`] over the rows
/// strictly before its job's first row (all kinds, so corrections count only once they
/// happened), minus rows of its own job. One pass over the history per distinct timestamp:
/// O(n · history).
///
/// Runs are emitted in the order of their first rows, and each model's stream is monotonic in
/// time: a run's `RunStarted` is at its first row − 1, or at the model's last emitted
/// timestamp when that is later, and its completion at its last row, or its `RunStarted` when
/// that is later. Without the clamp, runs of one model that overlap in time (a packed job's
/// candidates share their rows' timestamp) would put a later run's `RunStarted` before an
/// earlier run's verdict in time, and an `until` window, which also stops at the stop event's
/// timestamp, would drop that verdict. Overlapping runs are still sequential in the stream:
/// a later candidate's decision point follows its sibling's verdict.
#[must_use]
pub fn records(rows: &[LedgerRow]) -> Vec<RunRecord> {
    records_of(rows, None)
}

/// [`records`] of one model (`<project>/<model>`) only; the heuristic still reads every row.
fn records_of(rows: &[LedgerRow], model: Option<&str>) -> Vec<RunRecord> {
    let mut all = rows.to_vec();
    all.sort_by_key(|r| r.ts_ms);
    let runs = ledger_runs(rows);
    let margins = job_margins(&runs);
    // Each job's rows (indices into `runs`, time order), jobs in first-row order.
    let mut jobs: Vec<Vec<usize>> = Vec::new();
    let mut index: HashMap<(&str, String), usize> = HashMap::with_capacity(runs.len());
    for (i, r) in runs.iter().enumerate() {
        if model.is_some_and(|m| m != r.model) {
            continue;
        }
        let key = run_key(r.row);
        if key.is_empty() {
            jobs.push(vec![i]);
            continue;
        }
        match index.entry((r.model.as_str(), key)) {
            std::collections::hash_map::Entry::Occupied(e) => jobs[*e.get()].push(i),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(jobs.len());
                jobs.push(vec![i]);
            }
        }
    }
    let mut out = Vec::with_capacity(jobs.len() * 3);
    // Each model's last emitted timestamp.
    let mut cursor: HashMap<&str, i64> = HashMap::new();
    // The outcomes of the rows before an index, and their jobs' margins (judged on those rows
    // only: a job's later rows are not known yet).
    let mut history: (usize, Vec<ExperimentOutcome>, HashMap<String, f64>) =
        (0, outcomes_from_rows(&[]), HashMap::new());
    for job in &jobs {
        let first = &runs[job[0]];
        let lead = job
            .iter()
            .map(|&i| &runs[i])
            .find(|r| !r.features.mode.is_empty())
            .unwrap_or(first);
        let last = &runs[job[job.len() - 1]];
        let before = all.partition_point(|x| x.ts_ms < first.row.ts_ms);
        if before != history.0 {
            // `runs` is the experiment rows in time order: its prefix before this job.
            let judged = runs.partition_point(|r| r.row.ts_ms < first.row.ts_ms);
            history = (
                before,
                outcomes_from_rows(&all[..before]),
                job_margins(&runs[..judged]),
            );
        }
        let key = run_key(first.row);
        let mine: Vec<ExperimentOutcome>;
        let hist = if !key.is_empty() && history.1.iter().any(|o| o.run_id == key) {
            mine = history
                .1
                .iter()
                .filter(|o| o.run_id != key)
                .cloned()
                .collect();
            &mine
        } else {
            &history.1
        };
        // Score the config as the planner sees it: the job, else the backfilled arch label.
        let label = lead
            .features
            .mode
            .is_empty()
            .then(|| ConfigFeatures::from_arch_label(lead.row.arch.as_deref()?, lead.row.rows))
            .flatten();
        let h = heuristic(hist, &history.2, label.as_ref().unwrap_or(&lead.features));
        let rows_of = || job.iter().map(|&i| runs[i].row);
        let curve = curve_of(rows_of());
        let n = curve.len() as i64;
        let at = cursor.entry(first.model.as_str()).or_insert(i64::MIN);
        let start_ts = (first.row.ts_ms - 1).max(*at);
        // The epochs need room strictly inside the run: the verdict moves, never the decision
        // point (its timestamp, read through `dt`, must not depend on its own run's curve).
        let done_ts = last.row.ts_ms.max(start_ts + if n > 0 { n + 1 } else { 0 });
        *at = done_ts;
        let gpu_minutes = rows_of().filter_map(|r| r.gpu_minutes).reduce(f64::max);
        let mut started = RunRecord {
            gpu_minutes,
            hardware: rows_of()
                .find_map(|r| r.hardware.as_deref())
                .and_then(|h| pick(HARDWARE, h))
                .unwrap_or(OTHER),
            propensity: rows_of().find_map(|r| r.propensity),
            ..RunRecord::started(&first.model, start_ts, &lead.features, first.prev.as_ref())
        };
        h.fill(&mut started);
        let decider = rows_of()
            .min_by_key(|r| strength(row_kind(r)))
            .unwrap_or(first.row);
        let kind = row_kind(decider);
        let elo_delta =
            (kind == "Promoted").then(|| job.iter().map(|&i| runs[i].elo_gain).sum::<f64>());
        let per_min = elo_delta.map(|g| g / gpu_minutes.unwrap_or(1.0).max(1.0));
        // The margin is only known once the job is scored: at the verdict, never earlier.
        let margin = job_margin(&margins, first);
        let done = RunRecord {
            ts_ms: done_ts,
            kind,
            elo_delta,
            elo_per_gpu_min: per_min,
            score: decider.score,
            next: None,
            margin,
            ..started.clone()
        };
        // It adds no Elo and no margin (their heads aggregate over the window).
        let beat = margin.is_some_and(|m| m > 0.0).then(|| RunRecord {
            kind: "Beat",
            elo_delta: None,
            elo_per_gpu_min: None,
            margin: None,
            ..done.clone()
        });
        let epochs = epoch_times(&curve, start_ts, done_ts);
        let epoch_ends = curve.iter().zip(epochs).map(|(p, ts_ms)| RunRecord {
            ts_ms,
            kind: EPOCH_END,
            next: None,
            epoch: Some(p.epoch),
            train_loss: Some(p.train_loss).filter(|v| v.is_finite()),
            val_metric: p.val_metric.filter(|v| v.is_finite()),
            wall_ms: p.wall_secs.map(|w| w * 1e3).filter(|v| v.is_finite()),
            ..started.clone()
        });
        out.push(started.clone());
        out.extend(epoch_ends);
        out.push(done);
        out.extend(beat);
    }
    out
}

/// The in-flight kind: one per point of a run's training curve.
pub const EPOCH_END: &str = "EpochEnd";

/// A run's training curve: the first of its rows' curves that has a point (a job's rows, one
/// per capability, share it), one point per epoch (the first of a repeated epoch), at most
/// [`watt_train_schema::control::MAX_CURVE_POINTS`] ([`thin_curve`]).
fn curve_of<'a>(rows: impl Iterator<Item = &'a LedgerRow>) -> Vec<CurvePoint> {
    let mut rows = rows;
    let Some(row) = rows.find(|r| !r.curve.is_empty()) else {
        return Vec::new();
    };
    let mut points = row.curve.clone();
    points.dedup_by_key(|p| p.epoch);
    thin_curve(&points)
}

/// The timestamps of `curve`'s epochs, strictly increasing and strictly between `start` and
/// `done` (which are at least `curve.len() + 1` ms apart): placed at each epoch's share of the
/// run's wall time (its `wall_secs` over the last point's), else of its epoch count.
fn epoch_times(curve: &[CurvePoint], start: i64, done: i64) -> Vec<i64> {
    let n = curve.len();
    let total = curve.last().and_then(|p| p.wall_secs).filter(|w| *w > 0.0);
    let span = (done - start) as f64;
    let mut prev = start;
    (0..n)
        .map(|i| {
            let share = match (total, curve[i].wall_secs) {
                (Some(t), Some(w)) if w.is_finite() => (w / t).clamp(0.0, 1.0),
                _ => (i + 1) as f64 / (n + 1) as f64,
            };
            let ts = (start + (share * span).round() as i64)
                .max(prev + 1)
                .min(done - (n - i) as i64);
            prev = ts;
            ts
        })
        .collect()
}

/// The Meta champion's score per candidate config for `/plan` in shadow (and, after the
/// handover, as [`watt_train_schema::meta::Ranker`] through [`ranker`]): its expected
/// `elo_gain` for a run of that config next by `model` (`<project>/<model>`). The `elo_gain`
/// label is unconditional (0 unless promoted), so this is already `P(promoted) · E[gain |
/// promoted]`; without an `elo_gain` head, its expected lockbox `margin` (the same order:
/// higher is better), else `promoted`'s P. NaN when it
/// cannot score (no run of `model` in `ledger`, no such heads), which a `Ranker` ranks last (the
/// heuristic order stays).
///
/// `ledger`: the rows the heuristic plans from (any order, every model): `model`'s records
/// ([`records`]) are its history, and the candidate events carry the heuristic's fields
/// ([`rank_candidates`] over [`outcomes_from_rows`]`(ledger)`), its hardware and the change from
/// its last run.
///
/// `spec` is the ledger stream's current spec (events are encoded in its layout);
/// `champion_spec` the spec the champion trained on (its `spec_version`): the champion reads
/// the events by field name ([`Mind::new`]), so fields added since it trained never break it.
///
/// State isolation: this builds its own `Mind` from the specs and the champion bytes (never the
/// serving one), replays the history once on a shadow entity (`<model>#shadow0`) and scores
/// every candidate from that state with [`Mind::score_candidates`] (a scratch copy per
/// candidate): candidates never see each other, repeated calls agree, and serving state is
/// untouched. O(history + candidates) steps.
///
/// # Errors
/// A champion that does not load for `champion_spec`, or a spec whose event schema is not the
/// ledger stream's (watt-meta's).
pub fn meta_scores(
    spec: &ProjectSpec,
    champion_spec: &ProjectSpec,
    champion: &[u8],
    ledger: &[LedgerRow],
    model: &str,
    candidates: &[ConfigFeatures],
) -> Result<Vec<f64>, String> {
    Shadow::new(spec, champion_spec, champion, ledger, model)?.scores(candidates)
}

/// [`meta_scores`] as a planner ranker: `ledger` and `model` are read once; each call scores
/// its candidates on a fresh `Mind` (NaN for every candidate if that fails). Plug it into
/// `plan_with` as `PlanInputs { ranker: Some(Ranker(&f)), .. }`.
///
/// # Errors
/// As [`meta_scores`], checked once here.
pub fn ranker<'a>(
    spec: &'a ProjectSpec,
    champion_spec: &'a ProjectSpec,
    champion: &'a [u8],
    ledger: &[LedgerRow],
    model: &str,
) -> Result<impl Fn(&[ConfigFeatures]) -> Vec<f64> + 'a, String> {
    let shadow = Shadow::new(spec, champion_spec, champion, ledger, model)?;
    Ok(move |c: &[ConfigFeatures]| shadow.scores(c).unwrap_or_else(|_| vec![f64::NAN; c.len()]))
}

/// A planned model's history, encoded once, and the heuristic's outcomes.
struct Shadow<'a> {
    spec: &'a ProjectSpec,
    champion_spec: &'a ProjectSpec,
    champion: &'a [u8],
    /// The last `RunStarted` record and the history's last timestamp.
    last: Option<(RunRecord, i64)>,
    history: Vec<DynEvent>,
    outcomes: Vec<ExperimentOutcome>,
    /// `outcomes`' jobs' margins ([`job_margins`]).
    margins: HashMap<String, f64>,
}

impl<'a> Shadow<'a> {
    fn new(
        spec: &'a ProjectSpec,
        champion_spec: &'a ProjectSpec,
        champion: &'a [u8],
        ledger: &[LedgerRow],
        model: &str,
    ) -> Result<Self, String> {
        // Fail early on a champion that does not load.
        Mind::new(spec, champion_spec, champion, SHARDS).map_err(|e| e.to_string())?;
        let records = records_of(ledger, Some(model));
        let history = records
            .iter()
            .map(|r| r.event(&spec.events))
            .collect::<Result<Vec<_>, _>>()?;
        let last = records
            .iter()
            .rev()
            .find(|r| r.kind == RUN_STARTED)
            .map(|l| {
                let ts = records.iter().map(|r| r.ts_ms).max().unwrap_or(l.ts_ms);
                (l.clone(), ts)
            });
        Ok(Self {
            spec,
            champion_spec,
            champion,
            last,
            history,
            outcomes: outcomes_from_rows(ledger),
            margins: job_margins(&ledger_runs(ledger)),
        })
    }

    fn scores(&self, candidates: &[ConfigFeatures]) -> Result<Vec<f64>, String> {
        // One entity: a slot per shard is enough.
        let mind = Mind::new(self.spec, self.champion_spec, self.champion, SHARDS)
            .map_err(|e| e.to_string())?;
        let head = ["elo_gain", "margin", "promoted"]
            .into_iter()
            .find_map(|h| mind.head(h));
        let (Some(head), Some((last, last_ts))) = (head, &self.last) else {
            return Ok(vec![f64::NAN; candidates.len()]);
        };
        let prev = last.features();
        let scored = rank_candidates(&self.outcomes, candidates);
        // The history once on one shadow entity, then every candidate from its state. Events
        // the champion cannot read (a kind added after it trained) are skipped, as in rescore.
        let name = format!("{}#shadow0", last.model);
        let entity = name.entity_id();
        for e in &self.history {
            let _ = mind.observe(&Rekeyed(e, entity));
        }
        let events: Vec<Option<DynEvent>> = candidates
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let s = scored.iter().find(|s| s.index == k as u64);
                let mut r = RunRecord::started(&name, last_ts + 1, c, Some(&prev));
                r.hardware = last.hardware;
                r.gpu_minutes = s.map(|s| s.gpu_minutes);
                heuristic(&self.outcomes, &self.margins, c).fill(&mut r);
                r.event(&self.spec.events).ok()
            })
            .collect();
        // A candidate whose event does not encode scores NaN.
        let refs: Vec<Rekeyed<'_>> = events
            .iter()
            .flatten()
            .map(|e| Rekeyed(e, entity))
            .collect();
        let mut out = vec![f32::NAN; refs.len()];
        if mind
            .score_candidates(entity, &refs, head, &mut out)
            .is_err()
        {
            return Ok(vec![f64::NAN; candidates.len()]);
        }
        let mut it = out.into_iter().map(f64::from);
        Ok(events
            .iter()
            .map(|e| e.as_ref().and_then(|_| it.next()).unwrap_or(f64::NAN))
            .collect())
    }
}

/// A history event replayed on another entity.
struct Rekeyed<'a>(&'a DynEvent, u64);

impl Event for Rekeyed<'_> {
    const FIELDS: &'static [crate::event::FieldDesc] = &[];
    const KINDS: &'static [&'static str] = &[];
    const OBS_DIM: usize = usize::MAX;
    fn entity(&self) -> u64 {
        self.1
    }
    fn ts_ms(&self) -> i64 {
        self.0.ts_ms()
    }
    fn kind(&self) -> u16 {
        self.0.kind()
    }
    fn encode(&self, slot: &mut [f32]) {
        self.0.encode(slot);
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        self.0.text()
    }
    fn group(&self) -> Option<u64> {
        self.0.group()
    }
    fn global(&self) -> bool {
        self.0.global()
    }
}
