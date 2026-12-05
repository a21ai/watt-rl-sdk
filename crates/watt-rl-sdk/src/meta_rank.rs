//! The Watt ledger as run records, and the Meta champion's shadow ranking of planner
//! candidates ([`meta_scores`], [`ranker`]), for callers without the `watt` facade (Mission
//! Control).
//!
//! A ledger row has one row per finished job, so it becomes a `RunStarted` record (the config,
//! the decision point) 1 ms before its verdict record. Every `RunStarted` also carries the
//! heuristic planner's prediction for its config (`heuristic_p_beat`, `heuristic_elo`:
//! [`rank_candidates`] over the outcomes of strictly earlier rows), the live path a Meta model
//! must beat, and the planner's logged `propensity`.
//!
//! A run whose job beat the incumbent on its lockbox (every judged, non-tied row's margin
//! over the rescored incumbent, else the baseline, is positive) also gets a `Beat` record
//! at its verdict's timestamp, right after the verdict: the `beats_incumbent` head's event.
//!
//! [`RunRecord`] is plain data: categories are names from [`KINDS`], [`ARCHS`], [`MODES`],
//! [`HARDWARE`] and [`NEXT_CONFIGS`]. The facade's `watt::ledger::Run` (a derived event with
//! those variants, in that order) is built from it, and [`RunRecord::event`] encodes it through
//! a spec's event schema exactly as the derive encodes the `Run`.

use crate::event::{variant_index, DynEvent, Event, EventEntity, Value};
use crate::mind::{Mind, SHARDS};
use std::collections::HashMap;
use watt_train_schema::control::{run_key, LedgerRow, Verdict};
use watt_train_schema::meta::{
    ledger_runs, outcomes_from_rows, params_of, rank_candidates, ConfigFeatures, ExperimentOutcome,
    LedgerRun,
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
    /// The heuristic planner's `p_beat` for this run's config, from strictly earlier rows
    /// (the `beats_incumbent` head's live path).
    pub heuristic_p_beat: Option<f64>,
    /// The heuristic's expected gain `p_beat · E[gain | beat]` (the `elo_gain` head's live
    /// path), from strictly earlier rows.
    pub heuristic_elo: Option<f64>,
    /// The planner's probability of picking this config (`LedgerRow::propensity`).
    pub propensity: Option<f64>,
    /// The config change from the model's previous run, one of [`NEXT_CONFIGS`].
    pub next: Option<&'static str>,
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
            heuristic_elo: None,
            propensity: None,
            next: prev.and_then(|p| change(f, p)),
        }
    }

    /// The field values by name, in the facade `Run`'s field order.
    #[must_use]
    pub fn values(&self) -> [(&'static str, Value<'static>); 18] {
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
            ("heuristic_elo", n(self.heuristic_elo)),
            ("propensity", n(self.propensity)),
            ("next", self.next.map_or(Value::Missing, Value::Category)),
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

/// `(p_beat, p_beat · E[gain | beat])` of the heuristic for config `f`.
fn heuristic(history: &[ExperimentOutcome], f: &ConfigFeatures) -> (f64, f64) {
    rank_candidates(history, std::slice::from_ref(f))
        .first()
        .map_or((f64::NAN, f64::NAN), |s| {
            (s.p_beat, s.p_beat * s.expected_elo_gain)
        })
}

/// Which jobs (by [`run_key`]: a packed job's candidates are separate) beat the incumbent.
///
/// A row's margin is [`LedgerRun::gain`]: `score − incumbent_score` (the champion rescored on
/// the same lockbox), else `score − baseline` (a first model), sign-flipped when lower is
/// better. A row is judged when it did not fail and has a finite, non-zero margin: an exact
/// tie (a constant or one-class head scoring the incumbent's value, e.g. `0 vs 0`) says
/// nothing either way, and counting it as a loss would veto every beat of a job carrying one.
/// A job beats when it has at least one judged row and every judged row (one per capability)
/// has a margin `> 0`: a candidate that wins one head and loses another did not beat the
/// incumbent. A row without a job key is its own job.
fn job_beats(runs: &[LedgerRun<'_>]) -> HashMap<String, bool> {
    let mut jobs: HashMap<String, bool> = HashMap::with_capacity(runs.len());
    for r in runs {
        let Some(gain) = margin(r) else {
            continue;
        };
        let key = run_key(r.row);
        if key.is_empty() {
            continue;
        }
        let beat = jobs.entry(key).or_insert(true);
        *beat &= gain > 0.0;
    }
    jobs
}

/// A judged row's margin ([`job_beats`]).
fn margin(r: &LedgerRun<'_>) -> Option<f64> {
    let judged = r.row.verdict != Some(Verdict::Failed);
    r.gain.filter(|g| judged && g.is_finite() && *g != 0.0)
}

/// Whether `r`'s job beat the incumbent ([`job_beats`]).
fn beats(jobs: &HashMap<String, bool>, r: &LedgerRun<'_>) -> bool {
    let key = run_key(r.row);
    if key.is_empty() {
        return margin(r).is_some_and(|g| g > 0.0);
    }
    jobs.get(&key).copied().unwrap_or(false)
}

/// Ledger rows (any order) as records in stream order.
///
/// The heuristic fields are causal: each run's come from [`outcomes_from_rows`] over the rows
/// strictly before it (all kinds, so corrections count only once they happened), minus rows
/// of its own job. One pass over the history per distinct timestamp: O(n · history).
#[must_use]
pub fn records(rows: &[LedgerRow]) -> Vec<RunRecord> {
    records_of(rows, None)
}

/// [`records`] of one model (`<project>/<model>`) only; the heuristic still reads every row.
fn records_of(rows: &[LedgerRow], model: Option<&str>) -> Vec<RunRecord> {
    let mut all = rows.to_vec();
    all.sort_by_key(|r| r.ts_ms);
    let mut out = Vec::with_capacity(rows.len() * 2);
    let mut history: (usize, Vec<ExperimentOutcome>) = (0, outcomes_from_rows(&[]));
    let runs = ledger_runs(rows);
    let jobs = job_beats(&runs);
    for r in &runs {
        if model.is_some_and(|m| m != r.model) {
            continue;
        }
        let (f, row) = (&r.features, r.row);
        let before = all.partition_point(|x| x.ts_ms < row.ts_ms);
        if before != history.0 {
            history = (before, outcomes_from_rows(&all[..before]));
        }
        let job = run_key(row);
        let mine: Vec<ExperimentOutcome>;
        let hist = if !job.is_empty() && history.1.iter().any(|o| o.run_id == job) {
            mine = history
                .1
                .iter()
                .filter(|o| o.run_id != job)
                .cloned()
                .collect();
            &mine
        } else {
            &history.1
        };
        // Score the config as the planner sees it: the job, else the backfilled arch label.
        let label = f
            .mode
            .is_empty()
            .then(|| ConfigFeatures::from_arch_label(row.arch.as_deref()?, row.rows))
            .flatten();
        let (p_beat, elo) = heuristic(hist, label.as_ref().unwrap_or(f));
        let started = RunRecord {
            gpu_minutes: row.gpu_minutes,
            hardware: row
                .hardware
                .as_deref()
                .and_then(|h| pick(HARDWARE, h))
                .unwrap_or(OTHER),
            heuristic_p_beat: Some(p_beat).filter(|v| v.is_finite()),
            heuristic_elo: Some(elo).filter(|v| v.is_finite()),
            propensity: row.propensity,
            ..RunRecord::started(&r.model, row.ts_ms - 1, f, r.prev.as_ref())
        };
        let kind = match row.verdict {
            Some(Verdict::Failed) => "RunFailed",
            v => v
                .and_then(|v| pick(KINDS, v.as_str()))
                .unwrap_or("Evaluated"),
        };
        let elo_delta = (kind == "Promoted").then_some(r.elo_gain);
        let per_min = elo_delta.map(|g| g / row.gpu_minutes.unwrap_or(1.0).max(1.0));
        let done = RunRecord {
            ts_ms: row.ts_ms,
            kind,
            elo_delta,
            elo_per_gpu_min: per_min,
            score: row.score,
            next: None,
            ..started.clone()
        };
        // The margin is only known once the job is scored: at the verdict, never earlier. It
        // adds no Elo (`elo_gain` sums `elo_delta` over the window).
        let beat = beats(&jobs, r).then(|| RunRecord {
            kind: "Beat",
            elo_delta: None,
            elo_per_gpu_min: None,
            ..done.clone()
        });
        out.extend([started, done]);
        out.extend(beat);
    }
    out
}

/// The Meta champion's score per candidate config for `/plan` in shadow (and, after the
/// handover, as [`watt_train_schema::meta::Ranker`] through [`ranker`]): its expected
/// `elo_gain` for a run of that config next by `model` (`<project>/<model>`). The `elo_gain`
/// label is unconditional (0 unless promoted), so this is already `P(promoted) · E[gain |
/// promoted]`; `promoted`'s P is used when the champion has no `elo_gain` head. NaN when it
/// cannot score (no run of `model` in `ledger`, no such heads), which a `Ranker` ranks last (the
/// heuristic order stays).
///
/// `ledger`: the rows the heuristic plans from (any order, every model): `model`'s records
/// ([`records`]) are its history, and the candidate events carry the heuristic's fields
/// ([`rank_candidates`] over [`outcomes_from_rows`]`(ledger)`), its hardware and the change from
/// its last run.
///
/// State isolation: a `Mind` cannot rewind an entity, so this builds its own from `spec` and
/// the champion bytes (never the serving one) and replays the history once per candidate on
/// that candidate's own entity (`<model>#shadow<k>`), one at a time: candidates never see each
/// other, repeated calls agree, and serving state is untouched. O(candidates · history) steps.
///
/// # Errors
/// A champion that does not load for `spec`, or a spec whose event schema is not the ledger
/// stream's (watt-meta's).
pub fn meta_scores(
    spec: &ProjectSpec,
    champion: &[u8],
    ledger: &[LedgerRow],
    model: &str,
    candidates: &[ConfigFeatures],
) -> Result<Vec<f64>, String> {
    Shadow::new(spec, champion, ledger, model)?.scores(candidates)
}

/// [`meta_scores`] as a planner ranker: `ledger` and `model` are read once; each call scores
/// its candidates on a fresh `Mind` (NaN for every candidate if that fails). Plug it into
/// `plan_with` as `PlanInputs { ranker: Some(Ranker(&f)), .. }`.
///
/// # Errors
/// As [`meta_scores`], checked once here.
pub fn ranker<'a>(
    spec: &'a ProjectSpec,
    champion: &'a [u8],
    ledger: &[LedgerRow],
    model: &str,
) -> Result<impl Fn(&[ConfigFeatures]) -> Vec<f64> + 'a, String> {
    let shadow = Shadow::new(spec, champion, ledger, model)?;
    Ok(move |c: &[ConfigFeatures]| shadow.scores(c).unwrap_or_else(|_| vec![f64::NAN; c.len()]))
}

/// A planned model's history, encoded once, and the heuristic's outcomes.
struct Shadow<'a> {
    spec: &'a ProjectSpec,
    champion: &'a [u8],
    /// The last `RunStarted` record and the history's last timestamp.
    last: Option<(RunRecord, i64)>,
    history: Vec<DynEvent>,
    outcomes: Vec<ExperimentOutcome>,
}

impl<'a> Shadow<'a> {
    fn new(
        spec: &'a ProjectSpec,
        champion: &'a [u8],
        ledger: &[LedgerRow],
        model: &str,
    ) -> Result<Self, String> {
        // Fail early on a champion that does not load.
        Mind::new(spec, champion, SHARDS).map_err(|e| e.to_string())?;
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
            champion,
            last,
            history,
            outcomes: outcomes_from_rows(ledger),
        })
    }

    fn scores(&self, candidates: &[ConfigFeatures]) -> Result<Vec<f64>, String> {
        // One entity at a time: a slot per shard is enough.
        let mind = Mind::new(self.spec, self.champion, SHARDS).map_err(|e| e.to_string())?;
        let head = mind.head("elo_gain").or_else(|| mind.head("promoted"));
        let (Some(head), Some((last, last_ts))) = (head, &self.last) else {
            return Ok(vec![f64::NAN; candidates.len()]);
        };
        let prev = last.features();
        let scored = rank_candidates(&self.outcomes, candidates);
        Ok(candidates
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let name = format!("{}#shadow{k}", last.model);
                let entity = name.entity_id();
                for e in &self.history {
                    if mind.observe(&Rekeyed(e, entity)).is_err() {
                        return f64::NAN;
                    }
                }
                let s = scored.iter().find(|s| s.index == k as u64);
                let mut r = RunRecord::started(&name, last_ts + 1, c, Some(&prev));
                r.hardware = last.hardware;
                r.gpu_minutes = s.map(|s| s.gpu_minutes);
                r.heuristic_p_beat = s.map(|s| s.p_beat);
                r.heuristic_elo = s.map(|s| s.p_beat * s.expected_elo_gain);
                match r.event(&self.spec.events).map(|e| mind.observe(&e)) {
                    Ok(Ok(())) => mind.p(head, entity).map_or(f64::NAN, f64::from),
                    _ => f64::NAN,
                }
            })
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
