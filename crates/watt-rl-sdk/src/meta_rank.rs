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
//! [`RunRecord`] is plain data: categories are names from [`KINDS`], [`ARCHS`], [`MODES`],
//! [`HARDWARE`] and [`NEXT_CONFIGS`]. wip/next's facade `watt::ledger::Run` (a derived event
//! with those variants, in that order; not on this pin) is built from it, and
//! [`RunRecord::event`] encodes it through a spec's event schema exactly as the derive encodes
//! the `Run`.

use crate::event::{variant_index, DynEvent, Event, EventEntity, Value};
use crate::mind::{Mind, SHARDS};
use watt_train_schema::control::{run_key, LedgerRow, Verdict};
use watt_train_schema::meta::{
    ledger_runs, outcomes_from_rows, params_of, rank_candidates, ConfigFeatures, ExperimentOutcome,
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
    /// The heuristic planner's P(promoted) for this run's config, from strictly earlier rows
    /// (the `promoted` head's live path).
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
    for r in ledger_runs(rows) {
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
        out.extend([started, done]);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::event::{schema_of, EventField, FieldDesc};
    use crate::{DecisionHead, MultiHeadPolicy};
    use watt_train_schema::control::{intelligence_elo, Direction, LedgerKind};
    use watt_train_schema::spec::{ActDef, FieldType, OutcomeDef, Scope};
    use watt_train_schema::TrainJobSpec;

    /// What `#[derive(Event)]` generates for wip/next's `watt::ledger::Run` (watt-meta's
    /// event), field for field, written by hand over a [`RunRecord`].
    struct HandRun<'a>(&'a RunRecord);

    const fn num(name: &'static str) -> FieldDesc {
        FieldDesc {
            name,
            ty: <f64 as EventField>::TYPE,
            width: 1,
            variants: <f64 as EventField>::variants,
        }
    }

    impl Event for HandRun<'_> {
        const FIELDS: &'static [FieldDesc] = &[
            num("n_records"),
            num("hidden"),
            num("layers"),
            num("lr"),
            num("epochs"),
            num("gpu_minutes"),
            num("elo_delta"),
            num("elo_per_gpu_min"),
            num("score"),
            FieldDesc {
                name: "arch",
                ty: FieldType::Category,
                width: 3,
                variants: || ARCHS,
            },
            FieldDesc {
                name: "mode",
                ty: FieldType::Category,
                width: 3,
                variants: || MODES,
            },
            FieldDesc {
                name: "hardware",
                ty: FieldType::Category,
                width: 3,
                variants: || HARDWARE,
            },
            num("moe_experts"),
            num("attn_every"),
            num("heuristic_p_beat"),
            num("heuristic_elo"),
            num("propensity"),
            FieldDesc {
                name: "next",
                ty: FieldType::Category,
                width: 5,
                variants: || NEXT_CONFIGS,
            },
        ];
        const KINDS: &'static [&'static str] = KINDS;
        const OBS_DIM: usize = 28;
        fn entity(&self) -> u64 {
            self.0.model.entity_id()
        }
        fn ts_ms(&self) -> i64 {
            self.0.ts_ms
        }
        fn kind(&self) -> u16 {
            variant_index(KINDS, self.0.kind).unwrap_or(u16::MAX)
        }
        fn encode(&self, slot: &mut [f32]) {
            let r = self.0;
            let one_hot = |list: &[&str], name: Option<&str>, out: &mut [f32]| {
                out.fill(0.0);
                if let Some(i) = name.and_then(|n| list.iter().position(|v| *v == n)) {
                    out[i] = 1.0;
                }
            };
            r.n_records.write(&mut slot[0..1]);
            r.hidden.write(&mut slot[1..2]);
            r.layers.write(&mut slot[2..3]);
            r.lr.write(&mut slot[3..4]);
            r.epochs.write(&mut slot[4..5]);
            r.gpu_minutes.write(&mut slot[5..6]);
            r.elo_delta.write(&mut slot[6..7]);
            r.elo_per_gpu_min.write(&mut slot[7..8]);
            r.score.write(&mut slot[8..9]);
            one_hot(ARCHS, Some(r.arch), &mut slot[9..12]);
            one_hot(MODES, Some(r.mode), &mut slot[12..15]);
            one_hot(HARDWARE, Some(r.hardware), &mut slot[15..18]);
            r.moe_experts.write(&mut slot[18..19]);
            r.attn_every.write(&mut slot[19..20]);
            r.heuristic_p_beat.write(&mut slot[20..21]);
            r.heuristic_elo.write(&mut slot[21..22]);
            r.propensity.write(&mut slot[22..23]);
            one_hot(NEXT_CONFIGS, r.next, &mut slot[23..28]);
        }
        fn text(&self) -> Option<(f32, &[i8])> {
            None
        }
    }

    /// wip/next's synthetic ledger (`watt::ledger::synthetic`): 3 models x 40 runs.
    fn synthetic() -> Vec<LedgerRow> {
        let mut rows = Vec::new();
        for (m, (project, model)) in
            (0i64..).zip([("p-a", "Alpha"), ("p-b", "Beta"), ("p-c", "Gamma")])
        {
            let mut hidden = 64u32;
            let mut chain = 1000.0;
            for d in 0..40i64 {
                let step = (d + m) % 4;
                let (next_hidden, verdict) = match step {
                    0 => (hidden * 2, Verdict::Promoted),
                    1 => (hidden / 2, Verdict::Rejected),
                    _ => (hidden, Verdict::Held),
                };
                let verdict = if d % 9 == 8 { Verdict::Failed } else { verdict };
                hidden = next_hidden.clamp(32, 512);
                let mut job = TrainJobSpec::wt02_default(project, 0);
                if let Some(w) = job.wt02.as_mut() {
                    w.hidden = Some(hidden);
                    w.layers = Some(4);
                    w.epochs = u32::try_from(8 + step).ok();
                    w.lr = Some(1.8e-3);
                    w.arch = Some(if m == 1 { "deltanet" } else { "mingru" }.to_string());
                }
                let mut r = LedgerRow::new(LedgerKind::Experiment, project, model, "main");
                r.ts_ms = 1_780_000_000_000 + d * 86_400_000 + m * 3_600_000;
                r.generation = u64::try_from(d).ok();
                r.job_id = Some(format!("{project}-j{d}"));
                r.experiment_seq = r.generation;
                r.verdict = Some(verdict);
                r.baseline = Some(0.70);
                r.direction = Some(Direction::HigherIsBetter);
                if verdict == Verdict::Failed {
                    r.reason = Some("oom".into());
                } else {
                    let score = if verdict == Verdict::Promoted {
                        0.71 + 0.01 * f64::from(u8::try_from(d % 3).unwrap_or(0))
                    } else {
                        0.69
                    };
                    let elo = |s| intelligence_elo(s, 0.70, None, Direction::HigherIsBetter);
                    let candidate = chain + elo(score) - elo(0.70);
                    if verdict == Verdict::Promoted {
                        chain = candidate;
                    }
                    r.score = Some(score);
                    r.incumbent_score = Some(0.70);
                    r.intelligence_elo = Some(candidate);
                }
                r.job_spec = Some(job.to_json());
                r.hardware = Some(if m == 2 { "m3-max" } else { "rtx4090" }.into());
                r.gpu_minutes = Some(f64::from(hidden) / 16.0);
                r.rows = Some(90_000);
                r.propensity = (d % 2 == 1).then_some(if step == 0 { 0.5 } else { 0.25 });
                rows.push(r);
            }
        }
        rows.reverse();
        rows
    }

    /// watt-meta's spec shape: the ledger stream, `promoted` + `elo_gain` heads, `next_config`.
    fn spec() -> ProjectSpec {
        let until = ".until(RunStarted).at(RunStarted)";
        let outcome = |name: &str, q: &str, live: &str| OutcomeDef {
            name: name.into(),
            query: format!("{q}{until}"),
            quantiles: Vec::new(),
            live: Some(live.into()),
        };
        ProjectSpec {
            schema: 1,
            project: "watt-meta".into(),
            model: "Meta".into(),
            events: schema_of::<HandRun<'_>>(0),
            outcomes: vec![
                outcome("promoted", "occurs(Promoted)", "heuristic_p_beat"),
                outcome("elo_gain", "value(elo_delta).sum()", "heuristic_elo"),
            ],
            acts: vec![ActDef {
                name: "next_config".into(),
                kind: RUN_STARTED.into(),
                field: "next".into(),
                choices: NEXT_CONFIGS.iter().map(|s| (*s).to_string()).collect(),
                factors: Vec::new(),
                reward: "value(elo_per_gpu_min).sum().until(RunStarted)".into(),
                scope: Scope::Entity,
                propensity: Some("propensity".into()),
            }],
            ranks: Vec::new(),
            simulator: None,
            latency_us: Some(50_000),
        }
    }

    /// A deterministic MinGRU champion for [`spec`] (hidden 8; its predictions mean nothing).
    fn champion(obs: usize) -> Vec<u8> {
        const HID: usize = 8;
        let w = |n: usize, s: f32, k: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 37 + k * 11) % 17) as f32 / 17.0 - 0.5) * s)
                .collect()
        };
        let heads = vec![
            DecisionHead::new("promoted", 2, HID, w(2 * HID, 1.5, 5), w(2, 0.3, 9)).unwrap(),
            DecisionHead::with_kind(
                "elo_gain",
                crate::multihead::HeadKind::Continuous,
                1,
                HID,
                w(HID, 1.5, 6),
                w(1, 0.3, 10),
            )
            .unwrap(),
            DecisionHead::new("next_config", 5, HID, w(5 * HID, 1.5, 7), w(5, 0.3, 11)).unwrap(),
        ];
        MultiHeadPolicy::new(
            obs,
            HID,
            1,
            w(obs * HID, 0.8, 1),
            w(HID, 0.2, 2),
            vec![w(3 * HID * HID, 0.5, 3)],
            vec![w(3 * HID, 0.1, 4)],
            heads,
            Vec::new(),
            0.0,
        )
        .unwrap()
        .to_safetensors_bytes(0)
    }

    fn grid() -> Vec<ConfigFeatures> {
        let mut out = Vec::new();
        for hidden in [32u32, 64, 128, 256, 512] {
            for (epochs, moe) in [(8u32, None), (12, None), (8, Some(4u32))] {
                let mut f = ConfigFeatures::unknown("wt02", Some(90_000));
                (f.hidden, f.layers, f.lr, f.epochs) =
                    (Some(hidden), Some(4), Some(1.8e-3), Some(epochs));
                f.arch = Some("mingru".into());
                f.moe_experts = moe;
                out.push(f);
            }
        }
        out
    }

    #[test]
    fn records_encode_like_the_derived_ledger_event() {
        let s = spec();
        assert_eq!(s.events.obs_dim, 28);
        assert!(s.events.fields.iter().all(|f| f.ty != FieldType::Bool));
        let recs = records(&synthetic());
        assert_eq!(recs.len(), 240);
        assert!(recs.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms));
        assert!(recs
            .iter()
            .any(|r| r.next.is_some() && r.heuristic_p_beat.is_some()));
        assert!(recs
            .iter()
            .any(|r| r.kind == "Promoted" && r.elo_delta > Some(0.0)));
        for r in &recs {
            let h = HandRun(r);
            let mut want = [7.0f32; 28];
            h.encode(&mut want);
            let d = r.event(&s.events).unwrap();
            let mut got = [7.0f32; 28];
            d.encode(&mut got);
            assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{r:?}");
            assert_eq!(
                (d.entity(), d.ts_ms(), d.kind()),
                (h.entity(), h.ts_ms(), h.kind())
            );
        }
    }

    #[test]
    fn meta_scores_are_finite_isolated_and_deterministic() {
        let rows = synthetic();
        let s = spec();
        let champion = champion(s.events.obs_dim as usize);
        let candidates = grid();
        let alpha = "p-a/Alpha";
        let sc = meta_scores(&s, &champion, &rows, alpha, &candidates).unwrap();
        assert_eq!(sc.len(), candidates.len());
        assert!(sc.iter().all(|v| v.is_finite()), "{sc:?}");
        assert!(sc.iter().any(|v| *v != sc[0]), "{sc:?}");
        let again = meta_scores(&s, &champion, &rows, alpha, &candidates).unwrap();
        assert_eq!(
            again.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sc.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let alone = meta_scores(&s, &champion, &rows, alpha, &candidates[3..4]).unwrap();
        assert!((alone[0] - sc[3]).abs() < 1e-6, "{} vs {}", alone[0], sc[3]);
        // The ranker agrees with meta_scores.
        let rank = ranker(&s, &champion, &rows, alpha).unwrap();
        assert_eq!(rank(&candidates), sc);
        // No history: NaN (a Ranker ranks it last).
        for (rows, model) in [(&rows[..], "p-x/None"), (&[][..], alpha)] {
            let none = meta_scores(&s, &champion, rows, model, &candidates).unwrap();
            assert!(none.iter().all(|v| v.is_nan()));
        }
        // A champion that does not load is an error, not NaN.
        assert!(meta_scores(&s, b"junk", &rows, alpha, &candidates).is_err());
        assert!(ranker(&s, b"junk", &rows, alpha).is_err());
    }
}
