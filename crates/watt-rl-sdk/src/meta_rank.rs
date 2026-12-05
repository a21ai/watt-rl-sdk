//! The Watt ledger as run records, and the Meta champion's shadow ranking of planner
//! candidates ([`meta_scores`], [`ranker`]), for callers without the `watt` facade (Mission
//! Control).
//!
//! A finished job has one ledger row per capability (each judged head) and is one decision; a
//! packed job's candidates are separate runs by [`run_key`] `<job>#<candidate>`, each its own
//! entity `<model>#<candidate>` with the model as group. A run is one `RunStarted` record (the
//! config, the decision point) 1 ms before its job's first row, then its completion: one
//! run-level verdict record, when the run beat the incumbent a `Beat`, and its close, a
//! `RunEnded` (where outcome windows end; [`records`] has the rules); all of a job's
//! `RunStarted`s precede its candidates' completions. One run per
//! row would end every row's outcome window at its sibling row's `RunStarted`, so only a job's
//! last row would see the job's verdict, `Beat` and Elo. Every `RunStarted` also carries the heuristic's causal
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
//!   incumbent), so as `beats_incumbent`'s baseline it under-predicted and flattered Meta. Like
//!   every heuristic field it is no model input (`#[watt(target)]` on `watt::ledger::Run`).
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
//!
//! Run context. Every record also carries its run's raw context from the job's rows
//! (`LedgerRow::node`, `device`, `spec_version`, `trainer_build`, `simulator`: the first row
//! that has each) and `dataset_span_ms` (a number slot). No hand factor and no "changed" flag:
//! the identifiers reach the model as the event's `text` embedding ([`context_embedding`]), a
//! deterministic hashed code computed here with no embedder call, so identical identifiers
//! share an embedding and a change of any one of them is visible at the next `RunStarted`.

use crate::event::{variant_index, DynEvent, EventEntity, EventGroup, Value};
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
    "RunEnded",
];
/// Model architectures.
pub const ARCHS: &[&str] = &["MinGru", "DeltaNet", "Other"];
/// Training modes.
pub const MODES: &[&str] = &["Wt02", "PpoCabi", "Other"];
/// Training hardware.
pub const HARDWARE: &[&str] = &["Rtx4090", "M3Max", "Other"];
/// Config changes from a model's previous run (the `next_config` act's choices).
pub const NEXT_CONFIGS: &[&str] = &["Bigger", "Smaller", "SameMoreEpochs", "MoeOn", "SwaOff"];

/// The run-context identifiers, in [`context_embedding`]'s block order.
pub const CONTEXT_KEYS: [&str; 5] = [
    "node",
    "device",
    "spec_version",
    "trainer_build",
    "simulator",
];
/// Embedding dims per context identifier (one ±1 sign per hash bit).
pub const CONTEXT_BLOCK: usize = 32;
/// The `text` width of the ledger stream: one block per [`CONTEXT_KEYS`] entry.
pub const CONTEXT_DIM: usize = CONTEXT_KEYS.len() * CONTEXT_BLOCK;
/// The embedding's dequantization scale: a set dim reads `±127 · scale = ±1`.
pub const CONTEXT_SCALE: f32 = 1.0 / 127.0;

/// The run-context identifiers (in [`CONTEXT_KEYS`] order) as the `text` embedding:
/// [`CONTEXT_DIM`] `i8` values, dequantized by [`CONTEXT_SCALE`].
///
/// Each identifier owns one [`CONTEXT_BLOCK`]-wide block: `h = mix(fnv1a_64("<key>=<value>"))`
/// (the value trimmed; `mix` the splitmix64 finalizer, so every bit depends on every byte), dim
/// `j` of the block `+127` when bit `j` of `h` is set, else `-127`. An absent (or empty)
/// identifier leaves its block `0`: no contribution through the model's linear text
/// projection (`deq(emb)·W_txt`), exactly a missing value, as a missing slot reads `0`.
///
/// Why hashed and not a text embedder: the embedder is a Watt service call, and a sync (and
/// the shadow ranker's replay) must encode the same rows to the same bytes offline. A random
/// ±1 code per distinct identifier is what a learned per-identifier vector needs: equal
/// strings share it, two different ones are near-orthogonal (expected cosine 0, sd
/// `1/√32`), so the projection can learn each node's, build's or simulator's effect (and, from
/// the stream, the effect of a change) with no hand factor. Why one block per key, not one
/// string of `key=value` lines: the event has one `text` field, and hashing the joined string
/// would give every combination an unrelated code; per-key blocks keep a node's code the same
/// across builds. Why always [`CONTEXT_DIM`] wide (all `0` when every identifier is absent):
/// the spec's `text` width is fixed, so history without context and history with it build
/// the same spec.
#[must_use]
pub fn context_embedding(ids: [Option<&str>; 5]) -> Vec<i8> {
    use watt_train_schema::hash::{fnv1a_extend, FNV_OFFSET};
    let mut out = vec![0i8; CONTEXT_DIM];
    for ((key, id), block) in CONTEXT_KEYS
        .iter()
        .zip(ids)
        .zip(out.as_chunks_mut::<CONTEXT_BLOCK>().0)
    {
        let Some(id) = id.map(str::trim).filter(|v| !v.is_empty()) else {
            continue;
        };
        let h = fnv1a_extend(fnv1a_extend(FNV_OFFSET, key.as_bytes()), b"=");
        let mut h = fnv1a_extend(h, id.as_bytes());
        // splitmix64's finalizer.
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        for (j, q) in block.iter_mut().enumerate() {
            *q = if (h >> j) & 1 == 1 { 127 } else { -127 };
        }
    }
    out
}

/// The decision-point kind.
pub const RUN_STARTED: &str = "RunStarted";
/// The run-close kind: one per finished run, on its own entity, right after its last own
/// record (its verdict, else its `Beat`), at the verdict's timestamp. Outcome windows close
/// here (`until(RunEnded)`), so every finished run is labelled from its own outcome alone,
/// whether or not its entity ever runs again; a run with no verdict yet has none (censored).
pub const RUN_ENDED: &str = "RunEnded";
const OTHER: &str = "Other";

/// The variant of `list` named `name` ([`variant_index`]'s matching rule).
fn pick(list: &'static [&'static str], name: &str) -> Option<&'static str> {
    list.get(usize::from(variant_index(list, name)?)).copied()
}

/// One event of the ledger stream, as plain data (the fields of `watt::ledger::Run`).
#[derive(Debug, Clone, PartialEq)]
pub struct RunRecord {
    /// The decision's entity: the model (`<project>/<model>`) for an unpacked job, the model's
    /// candidate `<model>#<candidate>` for a packed job's candidate ([`records`]).
    pub entity: String,
    /// `<project>/<model>`: the `#[watt(group)]` id, so a packed job's candidates share the
    /// model's history through group scope / hierarchical memory.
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
    /// The training dataset's time span in ms (`LedgerRow::dataset_span_ms`, the first of the
    /// job's rows that has one): a number slot, appended after `wall_ms`.
    pub dataset_span_ms: Option<i64>,
    /// The run trained with simulator training (`ConfigFeatures::sim`, `--sim`): a bool slot,
    /// appended after `dataset_span_ms`, so the model can learn the simulator's effect.
    pub sim: bool,
    /// Run context, raw (the first of the job's rows that has each; module docs): the
    /// machine, the compute device, the spec version, the trainer build and the simulator
    /// (`<id>@<sha>`). No slots: they reach the model as the `text` embedding
    /// ([`Self::context_embedding`]).
    pub node: Option<String>,
    pub device: Option<String>,
    pub spec_version: Option<String>,
    pub trainer_build: Option<String>,
    pub simulator: Option<String>,
}

impl RunRecord {
    /// The run-context identifiers, in [`CONTEXT_KEYS`] order.
    #[must_use]
    pub fn context(&self) -> [Option<&str>; 5] {
        [
            self.node.as_deref(),
            self.device.as_deref(),
            self.spec_version.as_deref(),
            self.trainer_build.as_deref(),
            self.simulator.as_deref(),
        ]
    }

    /// The record's `text` embedding ([`context_embedding`] of [`Self::context`]).
    #[must_use]
    pub fn context_embedding(&self) -> Vec<i8> {
        context_embedding(self.context())
    }

    /// Copy `other`'s run context (the identifiers and `dataset_span_ms`).
    pub fn set_context(&mut self, other: &Self) {
        self.dataset_span_ms = other.dataset_span_ms;
        self.node.clone_from(&other.node);
        self.device.clone_from(&other.device);
        self.spec_version.clone_from(&other.spec_version);
        self.trainer_build.clone_from(&other.trainer_build);
        self.simulator.clone_from(&other.simulator);
    }

    /// The config knobs a record carries, as [`ConfigFeatures`] (enough for the change from
    /// it).
    #[must_use]
    pub fn features(&self) -> ConfigFeatures {
        let mut f = ConfigFeatures::unknown("", None);
        (f.hidden, f.layers, f.lr, f.epochs) = (self.hidden, self.layers, self.lr, self.epochs);
        (f.moe_experts, f.attn_every) = (self.moe_experts, self.attn_every);
        f.sim = self.sim;
        f
    }

    /// The `RunStarted` record of config `f` for `model` at `ts_ms` (no heuristic, propensity
    /// or cost yet), with the change from `prev`, on the model's own entity (an unpacked job).
    #[must_use]
    pub fn started(
        model: &str,
        ts_ms: i64,
        f: &ConfigFeatures,
        prev: Option<&ConfigFeatures>,
    ) -> Self {
        Self {
            entity: model.to_string(),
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
            dataset_span_ms: None,
            sim: f.sim,
            node: None,
            device: None,
            spec_version: None,
            trainer_build: None,
            simulator: None,
        }
    }

    /// The field values by name, in the facade `Run`'s field order.
    #[must_use]
    pub fn values(&self) -> [(&'static str, Value<'static>); 27] {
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
            ("dataset_span_ms", n(self.dataset_span_ms.map(|x| x as f64))),
            ("sim", Value::Bool(self.sim)),
        ]
    }

    /// The record as an event of a spec built from `watt::ledger::Run` (its `events` schema),
    /// encoded as the derive encodes the `Run`, its run context as the `text` embedding.
    ///
    /// # Errors
    /// A schema that is not the ledger stream's (see [`DynEvent::new`]).
    pub fn event(&self, schema: &EventSchema) -> Result<DynEvent, String> {
        let mut e = DynEvent::new(
            schema,
            self.entity.entity_id(),
            self.ts_ms,
            self.kind,
            &self.values(),
        )?;
        e.group = self.model.group_id();
        Ok(e.with_text(CONTEXT_SCALE, &self.context_embedding()))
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

/// Ledger rows (any order) as records in stream order: one run per [`run_key`] (per model; a
/// row without a job key is its own job), one decision point per job (a packed job's
/// candidates are separate runs, decided at once).
///
/// A run has one row per capability (each judged head) but is one decision: one `RunStarted`
/// with the config of its first row that has a parseable job (else its first row), the first
/// logged `propensity`, `hardware` and run context (each identifier and `dataset_span_ms`
/// from the first row that has it), and the run's `gpu_minutes` (the max over its rows, as
/// [`outcomes_from_rows`]). Its completion follows at its last row's timestamp: one verdict
/// record of the run-level kind ([`JOB_KINDS`]: `Promoted` if any row promoted, else `Held`,
/// else `Rejected`, else `Evaluated`, else `RunFailed`) carrying the `score` of the first row
/// with that verdict, and, when `Promoted`, `elo_delta` = the run's chained Elo gain summed
/// over its rows (exactly [`outcomes_from_rows`]' per-job `elo_delta`); then `Beat` when the
/// run beat the incumbent; then its close, a [`RUN_ENDED`] record at the verdict's timestamp
/// (no Elo, score or margin). So every outcome window (until the run's own `RunEnded`) holds
/// its whole run's verdict, instead of only the run's last row seeing it. The verdict record
/// also carries the run's `margin` ([`job_margins`]).
///
/// Entities and the decision point. Each run is its own entity: the model (`<project>/<model>`)
/// for an unpacked job, `<model>#<candidate>` for a packed job's candidate, and every record
/// carries the model as its `#[watt(group)]` id (the model's history reaches a candidate
/// through group scope / hierarchical memory). A job's candidates are decided at once, so all
/// of their `RunStarted` records come first, at one timestamp (the job's first row − 1, or the
/// model's last emitted timestamp when that is later), before any sibling's curve, verdict or
/// `Beat`: no decision point, in its entity's stream or its group's, has seen a sibling's
/// outcome. Each candidate's window closes at its own run's `RunEnded`, so its labels are its
/// own run's, also for a candidate name that never recurs and for a model's last run. (One stream per model serialized the candidates: a later
/// candidate's decision point followed its sibling's verdict, a leak.) An unpacked model's
/// stream is exactly one entity, as before.
///
/// A run with a training curve (`LedgerRow::curve`, from the first of its rows that has one:
/// they share it) has one `EpochEnd` record per point (a repeated epoch once, at most 40),
/// carrying the `RunStarted`'s config and heuristic plus the point's raw `epoch`,
/// `train_loss`, `val_metric` and `wall_ms`, at strictly increasing timestamps strictly
/// between its `RunStarted` and its verdict, placed by the point's share of the run's wall
/// time (else of its epoch count). The `RunStarted` never moves for them (the Mind reads its
/// `dt`, which must not depend on its own run's curve, nor a sibling's): the verdict (and
/// `Beat`) moves up to `points + 1` ms past the last row instead. So no decision point sees
/// its own run's curve, and every later one of the model sees it as history.
///
/// The heuristic fields are causal: each run's come from [`outcomes_from_rows`] over the rows
/// strictly before its job's first row (all kinds, so corrections count only once they
/// happened), minus rows of its own job. One pass over the history per distinct timestamp:
/// O(n · history).
///
/// Jobs are emitted in the order of their first rows, and each model's stream is monotonic in
/// time: a job's completions (its candidates' interleaved in time order) are at their last
/// rows, or past its `RunStarted` when that is later, and the next job of the model starts no
/// earlier than the last of them.
#[must_use]
pub fn records(rows: &[LedgerRow]) -> Vec<RunRecord> {
    records_of(rows, None)
}

/// The job of a row ([`run_key`] without the packed candidate) and its candidate.
fn job_of(row: &LedgerRow) -> (String, Option<&str>) {
    let key = run_key(row);
    match row.candidate.as_deref() {
        Some(c) if key.len() > c.len() => (key[..key.len() - c.len() - 1].to_string(), Some(c)),
        _ => (key, None),
    }
}

/// [`records`] of one model (`<project>/<model>`) only; the heuristic still reads every row.
fn records_of(rows: &[LedgerRow], model: Option<&str>) -> Vec<RunRecord> {
    use std::collections::hash_map::Entry;
    let mut all = rows.to_vec();
    all.sort_by_key(|r| r.ts_ms);
    let runs = ledger_runs(rows);
    let margins = job_margins(&runs);
    // Each run's rows (indices into `runs`, time order), and each job's runs (indices into
    // `run_rows`: its packed candidates, else one), jobs in first-row order.
    let mut run_rows: Vec<Vec<usize>> = Vec::new();
    let mut jobs: Vec<Vec<usize>> = Vec::new();
    let mut run_index: HashMap<(&str, String), usize> = HashMap::with_capacity(runs.len());
    let mut job_index: HashMap<(&str, String), usize> = HashMap::with_capacity(runs.len());
    for (i, r) in runs.iter().enumerate() {
        if model.is_some_and(|m| m != r.model) {
            continue;
        }
        let key = run_key(r.row);
        if key.is_empty() {
            jobs.push(vec![run_rows.len()]);
            run_rows.push(vec![i]);
            continue;
        }
        match run_index.entry((r.model.as_str(), key)) {
            Entry::Occupied(e) => run_rows[*e.get()].push(i),
            Entry::Vacant(e) => {
                let run = run_rows.len();
                e.insert(run);
                run_rows.push(vec![i]);
                match job_index.entry((r.model.as_str(), job_of(r.row).0)) {
                    Entry::Occupied(j) => jobs[*j.get()].push(run),
                    Entry::Vacant(j) => {
                        j.insert(jobs.len());
                        jobs.push(vec![run]);
                    }
                }
            }
        }
    }
    let mut out = Vec::with_capacity(runs.len() * 3);
    // Each model's last emitted timestamp.
    let mut cursor: HashMap<&str, i64> = HashMap::new();
    // The outcomes of the rows before an index, and their jobs' margins (judged on those rows
    // only: a job's later rows are not known yet).
    let mut history: (usize, Vec<ExperimentOutcome>, HashMap<String, f64>) =
        (0, outcomes_from_rows(&[]), HashMap::new());
    let mut completions: Vec<RunRecord> = Vec::new();
    for job in &jobs {
        // The job's first row (its first run was created at it).
        let head = &runs[run_rows[job[0]][0]];
        let job_ts = head.row.ts_ms;
        let before = all.partition_point(|x| x.ts_ms < job_ts);
        if before != history.0 {
            // `runs` is the experiment rows in time order: its prefix before this job.
            let judged = runs.partition_point(|r| r.row.ts_ms < job_ts);
            history = (
                before,
                outcomes_from_rows(&all[..before]),
                job_margins(&runs[..judged]),
            );
        }
        // Rows of the job itself (any candidate) are not its history.
        let (job_key, _) = job_of(head.row);
        let ours = |id: &str| {
            !job_key.is_empty()
                && id
                    .strip_prefix(job_key.as_str())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with('#'))
        };
        let mine: Vec<ExperimentOutcome>;
        let hist = if history.1.iter().any(|o| ours(&o.run_id)) {
            mine = history
                .1
                .iter()
                .filter(|o| !ours(&o.run_id))
                .cloned()
                .collect();
            &mine
        } else {
            &history.1
        };
        let start_ts =
            (job_ts - 1).max(cursor.get(head.model.as_str()).copied().unwrap_or(i64::MIN));
        let mut end_ts = start_ts;
        completions.clear();
        for &run in job {
            let rr = &run_rows[run];
            let first = &runs[rr[0]];
            let lead = rr
                .iter()
                .map(|&i| &runs[i])
                .find(|r| !r.features.mode.is_empty())
                .unwrap_or(first);
            let last = &runs[rr[rr.len() - 1]];
            // Score the config as the planner sees it: the job, else the backfilled arch label.
            let label = lead
                .features
                .mode
                .is_empty()
                .then(|| ConfigFeatures::from_arch_label(lead.row.arch.as_deref()?, lead.row.rows))
                .flatten();
            let h = heuristic(hist, &history.2, label.as_ref().unwrap_or(&lead.features));
            let rows_of = || rr.iter().map(|&i| runs[i].row);
            let curve = curve_of(rows_of());
            let n = curve.len() as i64;
            // The epochs need room strictly inside the run: the verdict moves, never the
            // decision point (its timestamp, read through `dt`, must not depend on any curve).
            let done_ts = last.row.ts_ms.max(start_ts + if n > 0 { n + 1 } else { 0 });
            end_ts = end_ts.max(done_ts);
            let gpu_minutes = rows_of().filter_map(|r| r.gpu_minutes).reduce(f64::max);
            let mut started = RunRecord {
                gpu_minutes,
                hardware: rows_of()
                    .find_map(|r| r.hardware.as_deref())
                    .and_then(|h| pick(HARDWARE, h))
                    .unwrap_or(OTHER),
                propensity: rows_of().find_map(|r| r.propensity),
                dataset_span_ms: rows_of().find_map(|r| r.dataset_span_ms),
                node: rows_of().find_map(|r| r.node.clone()),
                device: rows_of().find_map(|r| r.device.clone()),
                spec_version: rows_of().find_map(|r| r.spec_version.clone()),
                trainer_build: rows_of().find_map(|r| r.trainer_build.clone()),
                simulator: rows_of().find_map(|r| r.simulator.clone()),
                ..RunRecord::started(&first.model, start_ts, &lead.features, first.prev.as_ref())
            };
            if let Some(c) = job_of(first.row).1 {
                started.entity = format!("{}#{c}", first.model);
            }
            h.fill(&mut started);
            let decider = rows_of()
                .min_by_key(|r| strength(row_kind(r)))
                .unwrap_or(first.row);
            let kind = row_kind(decider);
            let elo_delta =
                (kind == "Promoted").then(|| rr.iter().map(|&i| runs[i].elo_gain).sum::<f64>());
            let per_min = elo_delta.map(|g| g / gpu_minutes.unwrap_or(1.0).max(1.0));
            // The margin is only known once the run is scored: at the verdict, never earlier.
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
            completions.extend(curve.iter().zip(epochs).map(|(p, ts_ms)| RunRecord {
                ts_ms,
                kind: EPOCH_END,
                next: None,
                epoch: Some(p.epoch),
                train_loss: Some(p.train_loss).filter(|v| v.is_finite()),
                val_metric: p.val_metric.filter(|v| v.is_finite()),
                wall_ms: p.wall_secs.map(|w| w * 1e3).filter(|v| v.is_finite()),
                ..started.clone()
            }));
            // The run's close, after its last own record (stable sort below keeps it there).
            let ended = RunRecord {
                kind: RUN_ENDED,
                elo_delta: None,
                elo_per_gpu_min: None,
                score: None,
                margin: None,
                ..done.clone()
            };
            completions.push(done);
            completions.extend(beat);
            completions.push(ended);
            // Every decision point of the job before any of its completions.
            out.push(started);
        }
        // In time order (stable: a verdict keeps its `Beat` right after it), as the tape is.
        completions.sort_by_key(|r| r.ts_ms);
        out.append(&mut completions);
        cursor.insert(head.model.as_str(), end_ts);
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
/// ([`rank_candidates`] over [`outcomes_from_rows`]`(ledger)`), its hardware, run context and the change from
/// its last run.
///
/// `spec` is the ledger stream's current spec (events are encoded in its layout);
/// `champion_spec` the spec the champion trained on (its `spec_version`): the champion reads
/// the events by field name ([`Mind::new`]), so fields added since it trained never break it.
///
/// State isolation: this builds its own `Mind` from the specs and the champion bytes (never the
/// serving one), replays the history once in the stream's layout ([`records`]: each run on its
/// entity, the model as their group) and scores every candidate with
/// [`Mind::score_candidates`] (a scratch copy per candidate) as the next decision of the entity
/// the model's last job decided on (the model for an unpacked job, else its first candidate),
/// with the model's group state: candidates never see each other, repeated calls agree, and
/// serving state is untouched. O(history + candidates) steps.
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
    /// The `RunStarted` record of the model's last job's first run (the scoring entity) and
    /// the history's last timestamp.
    last: Option<(RunRecord, i64)>,
    history: Vec<DynEvent>,
    /// Distinct entities in `history` (the Mind's capacity).
    entities: usize,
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
        let mut ids: Vec<u64> = history.iter().map(|e| e.entity).collect();
        ids.sort_unstable();
        ids.dedup();
        // A job's decision points are contiguous at one timestamp: the last job's first one.
        let last = records
            .iter()
            .rposition(|r| r.kind == RUN_STARTED)
            .map(|mut i| {
                while i > 0
                    && records[i - 1].kind == RUN_STARTED
                    && records[i - 1].ts_ms == records[i].ts_ms
                {
                    i -= 1;
                }
                let ts = records
                    .iter()
                    .map(|r| r.ts_ms)
                    .max()
                    .unwrap_or(records[i].ts_ms);
                (records[i].clone(), ts)
            });
        Ok(Self {
            spec,
            champion_spec,
            champion,
            last,
            history,
            entities: ids.len(),
            outcomes: outcomes_from_rows(ledger),
            margins: job_margins(&ledger_runs(ledger)),
        })
    }

    fn scores(&self, candidates: &[ConfigFeatures]) -> Result<Vec<f64>, String> {
        // Every history entity fits in any one shard: no eviction.
        let cap = (self.entities + 1) * SHARDS;
        let mind = Mind::new(self.spec, self.champion_spec, self.champion, cap)
            .map_err(|e| e.to_string())?;
        let head = ["elo_gain", "margin", "promoted"]
            .into_iter()
            .find_map(|h| mind.head(h));
        let (Some(head), Some((last, last_ts))) = (head, &self.last) else {
            return Ok(vec![f64::NAN; candidates.len()]);
        };
        let prev = last.features();
        let scored = rank_candidates(&self.outcomes, candidates);
        // The history once in its own layout (each run's entity, the model as group), then
        // every candidate from the state of the entity the model's last job decided on. Events
        // the champion cannot read (a kind added after it trained) are skipped, as in rescore.
        for e in &self.history {
            let _ = mind.observe(e);
        }
        let entity = last.entity.entity_id();
        let events: Vec<Option<DynEvent>> = candidates
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let s = scored.iter().find(|s| s.index == k as u64);
                let mut r = RunRecord::started(&last.model, last_ts + 1, c, Some(&prev));
                r.entity.clone_from(&last.entity);
                r.hardware = last.hardware;
                // The candidate runs where the model last ran: the best guess of its context.
                r.set_context(last);
                r.gpu_minutes = s.map(|s| s.gpu_minutes);
                heuristic(&self.outcomes, &self.margins, c).fill(&mut r);
                r.event(&self.spec.events).ok()
            })
            .collect();
        // A candidate whose event does not encode scores NaN.
        let ok: Vec<bool> = events.iter().map(Option::is_some).collect();
        let events: Vec<DynEvent> = events.into_iter().flatten().collect();
        let mut out = vec![f32::NAN; events.len()];
        if mind
            .score_candidates(entity, &events, head, &mut out)
            .is_err()
        {
            return Ok(vec![f64::NAN; candidates.len()]);
        }
        let mut it = out.into_iter().map(f64::from);
        Ok(ok
            .iter()
            .map(|&k| if k { it.next() } else { None }.unwrap_or(f64::NAN))
            .collect())
    }
}
