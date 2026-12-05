//! The Watt ledger as run records, and the Meta champion's shadow ranking of planner
//! candidates ([`meta_scores`], [`ranker`]), for callers without the `watt` facade (Mission
//! Control).
//!
//! A finished job has one ledger row per capability (each judged head) and is one decision; a
//! packed job's candidates are separate runs by [`run_key`] `<job>#<candidate>`, each its own
//! entity `<model>#<candidate>` with the model as group. A run is one `RunProposed` record (the
//! config act's decision point: no config, [`RUN_PROPOSED`]) and one `RunStarted` record (the
//! config, the outcome heads' decision point), both 1 ms before its job's first row, then its completion: one
//! run-level verdict record, when the run beat the incumbent a `Beat`, and its close, a
//! `RunEnded` (where outcome windows end; [`records`] has the rules); all of a job's
//! `RunProposed`s and `RunStarted`s precede its candidates' completions. One run per
//! row would end every row's outcome window at its sibling row's `RunStarted`, so only a job's
//! last row would see the job's verdict, `Beat` and Elo. Every `RunStarted` also carries the heuristic's causal
//! predictions for its config, from the outcomes of rows strictly before the job (the live
//! paths a Meta model must beat; the field name is the baseline's identity), and the planner's
//! logged `propensity`:
//! - `heuristic_p_beats`: P(the job beats the incumbent) ([`p_label`](watt_train_schema::meta::p_label) over those jobs, each
//!   labelled by the `Beat` rule on those rows): `beats_incumbent`'s live path;
//! - `heuristic_elo_gain`: E[chained Elo gain] ([`expected_elo_gain`](watt_train_schema::meta::expected_elo_gain));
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
//!
//! The factored config act. Every record also carries its run's config knobs as the choices of
//! a factored act: a category field `pick_<knob>` ([`PICK_PREFIX`]) holds the bin of the run's
//! `<knob>` (`arch`, `hidden`, `layers`, `epochs`, `lr`, `moe_experts`, `attn_every`,
//! `distill`, `sim`, `act_teacher`). The bins are data: the field's variants in the spec (declared once, in the
//! project), each naming its value ([`choice_value`]: `H64` is 64, `Lr18e4` is 1.8e-3, `Moe0`
//! is off, `Off`/`On`; an arch is its name), and a knob takes the nearest bin ([`bin_knob`]).
//! The act decides at `RunProposed`, which carries the chosen bins (its choice fields, masked
//! at the decision) but no raw knob ([`RunRecord::input`]), so it never reads its own choice.
//! [`propose`] runs the champion's factored act head at the model's next `RunProposed`,
//! samples each factor and decodes the chosen bins back into knobs ([`set_knob`]).

use crate::event::{variant_index, DynEvent, EventEntity, EventGroup, Value};
use crate::mind::{Mind, SHARDS};
use crate::rng::Rng;
use std::collections::HashMap;
use watt_train_schema::control::{run_key, thin_curve, CurvePoint, LedgerRow, Verdict};
use watt_train_schema::meta::{
    features_from_job, job_from_features, ledger_runs, outcomes_from_rows, outcomes_from_rows_with,
    params_of, rank_candidates, row_features, ConfigFeatures, ExperimentOutcome, LabelPrior,
    LedgerRun, LooSums, Prior, Similarity,
};
use watt_train_schema::spec::{EventSchema, FieldType, ProjectSpec};
use watt_train_schema::TrainJobSpec;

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
    "RunProposed",
];
/// Model architectures.
pub const ARCHS: &[&str] = &["MinGru", "DeltaNet", "Other"];
/// Training modes.
pub const MODES: &[&str] = &["Wt02", "PpoCabi", "Other"];
/// Training hardware.
pub const HARDWARE: &[&str] = &["Rtx4090", "M3Max", "Other"];
/// Config changes from a model's previous run (an input kept for history: the old menu act's
/// choices; the config act is factored over the `pick_<knob>` fields now).
pub const NEXT_CONFIGS: &[&str] = &["Bigger", "Smaller", "SameMoreEpochs", "MoeOn", "SwaOff"];

/// The config knobs a factored config act can choose (`pick_<knob>`, [`bin_knob`],
/// [`set_knob`]), in the planner's order: the order of `LedgerRow::propensities` and of
/// [`RunRecord::pick_propensities`]. Knobs are only ever appended: the first
/// [`LOGGED_KNOBS`] are the ones every logged propensity vector and candidate set carries.
pub const KNOBS: [&str; 10] = [
    "arch",
    "hidden",
    "layers",
    "epochs",
    "lr",
    "moe_experts",
    "attn_every",
    "distill",
    "sim",
    "act_teacher",
];

/// The knobs of the first logged `LedgerRow::propensities` and candidate sets (`KNOBS[..9]`).
/// A knob appended after them (`act_teacher`) was never chosen by a run that logged fewer:
/// its config kept the base's value, so its probability is 1 there ([`RunRecord::pick_propensity`]).
pub const LOGGED_KNOBS: usize = 9;

/// Suffix of a factor's propensity field: `pick_<knob>_p` holds the chooser's probability of
/// the run's `pick_<knob>` choice (the factor's `FactorDef::propensity`, a target field).
pub const PROPENSITY_SUFFIX: &str = "_p";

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

/// The run's start: its config, where the outcome heads decide (`beats_incumbent`, `margin`:
/// an outcome given the config).
pub const RUN_STARTED: &str = "RunStarted";
/// The config act's decision point: one per run, right before its [`RUN_STARTED`] on the same
/// entity at the same timestamp, carrying what the planner knows before choosing (the run
/// context, hardware, dataset size, mode, the logged `propensity`) and the chosen `pick_<knob>`
/// bins as the act's choice fields (masked out of the input at the decision), but none of the
/// raw config knobs ([`RunRecord::input`]): the act head never reads its own choice, and at
/// serve time ([`propose`]) the same event carries no config either.
pub const RUN_PROPOSED: &str = "RunProposed";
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
#[derive(Debug, Clone, PartialEq, Default)]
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
    /// [`p_label`](watt_train_schema::meta::p_label) over the outcomes of strictly earlier rows, each labelled by [`job_margins`]
    /// on those rows (the `beats_incumbent` head's rule and live path).
    pub heuristic_p_beats: Option<f64>,
    /// The heuristic's expected chained-Elo gain for this run's config ([`expected_elo_gain`](watt_train_schema::meta::expected_elo_gain):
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
    /// The job's `arch` as the trainer names it (`auto` included, which [`ARCHS`] reads as
    /// `Other`) and whether it distilled from a teacher: with the number knobs above, what the
    /// `pick_<knob>` choice fields bin ([`Self::features`], [`bin_knob`]). No slots of their own.
    pub arch_name: Option<String>,
    pub distill: Option<bool>,
    /// Whether a `wt02` job trained with the act teacher (`ConfigFeatures::act_teacher`): what
    /// `pick_act_teacher` bins. No slot of its own.
    pub act_teacher: Option<bool>,
    /// Per knob ([`KNOBS`] order), the chooser's probability of the run's `pick_<knob>` choice
    /// (given the knobs drawn before it): the factored config act's per-factor propensities,
    /// encoded as the `pick_<knob>_p` fields ([`Self::pick_propensity`]; [`records`] has the
    /// sources). `None` when not logged.
    pub pick_propensities: Option<Vec<f64>>,
    /// A heuristic-planned run's draw distribution over its sweep's candidates (probability,
    /// config), from `LedgerRow::candidate_set`, when the run filled the sampled slot it
    /// describes: a knob's propensity is the summed probability of the candidates whose knob
    /// takes the run's bin ([`Self::pick_propensity`]). `None` without one.
    pub candidate_draw: Option<std::sync::Arc<[(f64, ConfigFeatures)]>>,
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
        let mut f = ConfigFeatures::unknown(self.mode_name(), None);
        (f.hidden, f.layers, f.lr, f.epochs) = (self.hidden, self.layers, self.lr, self.epochs);
        (f.moe_experts, f.attn_every) = (self.moe_experts, self.attn_every);
        f.sim = self.sim;
        f.arch.clone_from(&self.arch_name);
        f.distill = self.distill;
        f.act_teacher = self.act_teacher;
        f
    }

    /// `""` for a record without a parsed job (no knob is known), else its mode's name.
    fn mode_name(&self) -> &'static str {
        if self.arch_name.is_none() && self.distill.is_none() && self.hidden.is_none() {
            ""
        } else {
            self.mode
        }
    }

    /// The `pick_<knob>` choice fields of `schema` ([`PICK_PREFIX`]) with this record's bins
    /// ([`bin_knob`] over each field's variants); a knob it does not know is missing.
    #[must_use]
    pub fn picks<'s>(&self, schema: &'s EventSchema) -> Vec<(&'s str, Value<'s>)> {
        let f = self.features();
        pick_fields(schema)
            .map(|(field, knob)| {
                let v = bin_knob(&field.variants, &f, knob)
                    .map_or(Value::Missing, |i| Value::Category(&field.variants[i]));
                (field.name.as_str(), v)
            })
            .collect()
    }

    /// The chooser's probability of this run's `pick_<knob>` choice among `variants` (the
    /// knob's bins): its logged [`Self::pick_propensities`] entry, else from its
    /// [`Self::candidate_draw`] the summed probability of the candidates whose `knob` bins to
    /// the run's own bin (the marginal of the planner's draw). `None` without either, for an
    /// unknown knob, or for a non-positive probability.
    #[must_use]
    pub fn pick_propensity<S: AsRef<str>>(&self, knob: &str, variants: &[S]) -> Option<f64> {
        let ok = |p: &f64| p.is_finite() && *p > 0.0;
        if let Some(p) = &self.pick_propensities {
            return p
                .get(KNOBS.iter().position(|k| *k == knob)?)
                .copied()
                .filter(ok);
        }
        let draw = self.candidate_draw.as_ref()?;
        let own = bin_knob(variants, &self.features(), knob)?;
        let p: f64 = draw
            .iter()
            .filter(|(_, c)| bin_knob(variants, c, knob) == Some(own) || unrecorded(c, knob))
            .map(|(q, _)| q)
            .sum();
        Some(p.min(1.0)).filter(ok)
    }

    /// The `pick_<knob>_p` number fields of `schema` ([`PROPENSITY_SUFFIX`]) with this record's
    /// [`Self::pick_propensity`] over the `pick_<knob>` field's variants; missing when unknown.
    #[must_use]
    pub fn pick_propensity_values<'s>(&self, schema: &'s EventSchema) -> Vec<(&'s str, Value<'s>)> {
        pick_fields(schema)
            .filter_map(|(choice, knob)| {
                let name = format!("{}{PROPENSITY_SUFFIX}", choice.name);
                let f = schema
                    .fields
                    .iter()
                    .find(|f| f.ty == FieldType::Number && f.name == name)?;
                let v = self
                    .pick_propensity(knob, &choice.variants)
                    .map_or(Value::Missing, Value::Number);
                Some((f.name.as_str(), v))
            })
            .collect()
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
            arch: f
                .arch
                .as_deref()
                .and_then(|a| pick(ARCHS, a))
                .unwrap_or(OTHER),
            mode: pick(MODES, &f.mode).unwrap_or(OTHER),
            hardware: OTHER,
            moe_experts: f.moe_experts,
            attn_every: f.attn_every,
            next: prev.and_then(|p| change(f, p)),
            sim: f.sim,
            arch_name: f.arch.clone(),
            distill: f.distill,
            act_teacher: f.act_teacher,
            ..Self::default()
        }
    }

    /// The record as it reaches the model's input fields: itself, except a [`RUN_PROPOSED`]
    /// record, whose raw config knobs (`hidden`, `layers`, `lr`, `epochs`, `moe_experts`,
    /// `attn_every`, `arch` (read as `Other`), `sim`, the change `next`) and the run's
    /// `gpu_minutes` (a cost of the chosen config) are cleared: the config is the act's choice
    /// there and reaches the event only as its `pick_<knob>` fields ([`Self::picks`], from the
    /// record itself). One implementation for [`Self::values`] and the facade `Run`.
    #[must_use]
    pub fn input(&self) -> std::borrow::Cow<'_, Self> {
        use std::borrow::Cow;
        if self.kind != RUN_PROPOSED {
            return Cow::Borrowed(self);
        }
        let mut r = self.clone();
        (r.hidden, r.layers, r.lr, r.epochs) = (None, None, None, None);
        (r.moe_experts, r.attn_every, r.gpu_minutes) = (None, None, None);
        (r.arch, r.sim, r.next) = (OTHER, false, None);
        Cow::Owned(r)
    }

    /// The [`RUN_PROPOSED`] record of the run `started` decides (its config kept for
    /// [`Self::picks`], hidden from the input by [`Self::input`]), without the heuristic's
    /// predictions for the chosen config.
    #[must_use]
    pub fn proposed(started: &Self) -> Self {
        Self {
            kind: RUN_PROPOSED,
            heuristic_p_beat: None,
            heuristic_p_beats: None,
            heuristic_elo_gain: None,
            heuristic_margin: None,
            ..started.clone()
        }
    }

    /// The field values by name, in the facade `Run`'s field order ([`Self::input`]).
    #[must_use]
    pub fn values(&self) -> [(&'static str, Value<'static>); 27] {
        let input = self.input();
        let s: &Self = &input;
        let n = |x: Option<f64>| x.map_or(Value::Missing, Value::Number);
        let u = |x: Option<u32>| n(x.map(f64::from));
        [
            // The derive's `*self as f64`.
            ("n_records", n(s.n_records.map(|x| x as f64))),
            ("hidden", u(s.hidden)),
            ("layers", u(s.layers)),
            ("lr", n(s.lr)),
            ("epochs", u(s.epochs)),
            ("gpu_minutes", n(s.gpu_minutes)),
            ("elo_delta", n(s.elo_delta)),
            ("elo_per_gpu_min", n(s.elo_per_gpu_min)),
            ("score", n(s.score)),
            ("arch", Value::Category(s.arch)),
            ("mode", Value::Category(s.mode)),
            ("hardware", Value::Category(s.hardware)),
            ("moe_experts", u(s.moe_experts)),
            ("attn_every", u(s.attn_every)),
            ("heuristic_p_beat", n(s.heuristic_p_beat)),
            ("heuristic_p_beats", n(s.heuristic_p_beats)),
            ("heuristic_elo_gain", n(s.heuristic_elo_gain)),
            ("propensity", n(s.propensity)),
            ("next", s.next.map_or(Value::Missing, Value::Category)),
            ("margin", n(s.margin)),
            ("heuristic_margin", n(s.heuristic_margin)),
            ("epoch", u(s.epoch)),
            ("train_loss", n(s.train_loss)),
            ("val_metric", n(s.val_metric)),
            ("wall_ms", n(s.wall_ms)),
            ("dataset_span_ms", n(s.dataset_span_ms.map(|x| x as f64))),
            ("sim", Value::Bool(s.sim)),
        ]
    }

    /// The record as an event of a spec built from `watt::ledger::Run` (its `events` schema),
    /// encoded as the derive encodes the `Run`, its run context as the `text` embedding.
    ///
    /// # Errors
    /// A schema that is not the ledger stream's (see [`DynEvent::new`]).
    pub fn event(&self, schema: &EventSchema) -> Result<DynEvent, String> {
        self.event_with(schema, true)
    }

    /// [`Self::event`], with the `pick_<knob>` choice fields ([`Self::picks`]) or without them
    /// (missing: a decision not taken yet, [`propose`]).
    fn event_with(&self, schema: &EventSchema, picks: bool) -> Result<DynEvent, String> {
        let mut values = self.values().to_vec();
        if picks {
            values.extend(self.picks(schema));
            values.extend(self.pick_propensity_values(schema));
        }
        let mut e = DynEvent::new(
            schema,
            self.entity.entity_id(),
            self.ts_ms,
            self.kind,
            &values,
        )?;
        e.group = self.model.group_id();
        Ok(e.with_text(CONTEXT_SCALE, &self.context_embedding()))
    }
}

/// Prefix of a factored config act's choice fields: `pick_<knob>` holds the bin of the run's
/// `<knob>` ([`bin_knob`], [`set_knob`]).
pub const PICK_PREFIX: &str = "pick_";

/// Whether candidate config `c` predates `knob` ([`LOGGED_KNOBS`]): an appended knob it does not
/// record, so its planner never varied it and the candidate stands for the run's own bin.
fn unrecorded(c: &ConfigFeatures, knob: &str) -> bool {
    KNOBS
        .iter()
        .position(|k| *k == knob)
        .is_some_and(|i| i >= LOGGED_KNOBS)
        && knob_value(c, knob).is_none()
}

/// The category fields of `schema` named `pick_<knob>`, with their knob.
fn pick_fields(
    schema: &EventSchema,
) -> impl Iterator<Item = (&watt_train_schema::spec::FieldSpec, &str)> {
    schema.fields.iter().filter_map(|f| {
        let knob = f.name.strip_prefix(PICK_PREFIX)?;
        (f.ty == FieldType::Category).then_some((f, knob))
    })
}

/// The knob value a choice names: `Off` is 0 and `On` 1; else `<letters><digits>[e<k>]` reads
/// the digits, `e<k>` scaling them by `10^-k` (`H64` = 64, `Moe0` = 0, `Lr18e4` = 1.8e-3).
/// `None` for a name without digits (an arch: matched by name).
#[must_use]
pub fn choice_value(name: &str) -> Option<f64> {
    match name {
        "Off" => return Some(0.0),
        "On" => return Some(1.0),
        _ => {}
    }
    let digits = name.trim_start_matches(|c: char| c.is_ascii_alphabetic());
    let (m, k) = digits.split_once('e').unwrap_or((digits, "0"));
    let (m, k) = (m.parse::<u32>().ok()?, k.parse::<i32>().ok()?);
    Some(f64::from(m) * 10f64.powi(-k))
}

/// A knob of `f` as a factor reads it: the arch by name, `distill`, `sim` and `act_teacher` as 0/1, an unset MoE or SWA
/// as 0 (off), the rest as numbers. `None` for an unknown knob, an unset one, and every knob of
/// a config without a parsed job (empty `mode`).
fn knob_value<'a>(f: &'a ConfigFeatures, knob: &str) -> Option<Result<&'a str, f64>> {
    if f.mode.is_empty() {
        return None;
    }
    let n = |x: Option<u32>| x.map(|v| Err(f64::from(v)));
    match knob {
        "arch" => f.arch.as_deref().map(Ok),
        "hidden" => n(f.hidden),
        "layers" => n(f.layers),
        "epochs" => n(f.epochs),
        "lr" => f.lr.map(Err),
        "moe_experts" => Some(Err(f.moe_experts.map_or(0.0, f64::from))),
        "attn_every" => Some(Err(f.attn_every.map_or(0.0, f64::from))),
        "distill" => f.distill.map(|d| Err(if d { 1.0 } else { 0.0 })),
        "sim" => Some(Err(if f.sim { 1.0 } else { 0.0 })),
        "act_teacher" => f.act_teacher.map(|t| Err(if t { 1.0 } else { 0.0 })),
        _ => None,
    }
}

/// The index of the choice in `variants` that `f`'s `knob` bins to: an arch by name
/// ([`variant_index`]'s rule); a number to the choice of value 0 when it is 0 (off), else to the
/// nearest positive choice in log scale (ties: the first). `None` when the knob is unknown or
/// unset, or no choice fits.
#[must_use]
pub fn bin_knob<S: AsRef<str>>(variants: &[S], f: &ConfigFeatures, knob: &str) -> Option<usize> {
    let values = || {
        variants
            .iter()
            .enumerate()
            .filter_map(|(i, v)| Some((i, choice_value(v.as_ref())?)))
    };
    match knob_value(f, knob)? {
        Ok(name) => {
            let names: Vec<&str> = variants.iter().map(AsRef::as_ref).collect();
            variant_index(&names, name).map(usize::from)
        }
        Err(x) if !x.is_finite() => None,
        Err(x) if x <= 0.0 => values().find(|(_, v)| *v == 0.0).map(|(i, _)| i),
        Err(x) => values()
            .filter(|(_, v)| *v > 0.0)
            .map(|(i, v)| (i, (v.ln() - x.ln()).abs()))
            .fold(None, |best: Option<(usize, f64)>, c| match best {
                Some(b) if b.1 <= c.1 => Some(b),
                _ => Some(c),
            })
            .map(|(i, _)| i),
    }
}

/// Write the knob a choice names into `f` (the inverse of [`bin_knob`]): the arch as the
/// trainer names it (the choice lower-cased: `DeltaNet` is `deltanet`), a 0 MoE or SWA as unset,
/// `distill` and `act_teacher` as `Some(on)`, `sim` as on. `false` (nothing written) for an unknown knob or a choice that
/// names no value.
pub fn set_knob(f: &mut ConfigFeatures, knob: &str, choice: &str) -> bool {
    if knob == "arch" {
        f.arch = Some(choice.to_ascii_lowercase());
        return true;
    }
    let Some(v) = choice_value(choice) else {
        return false;
    };
    // Bins are small whole numbers except `lr`.
    let u = (v >= 0.0 && v <= f64::from(u32::MAX)).then(|| v.round() as u32);
    match knob {
        "hidden" => f.hidden = u,
        "layers" => f.layers = u,
        "epochs" => f.epochs = u,
        "lr" => f.lr = Some(v),
        "moe_experts" => f.moe_experts = u.filter(|n| *n > 0),
        "attn_every" => f.attn_every = u.filter(|n| *n > 0),
        "distill" => f.distill = Some(v > 0.0),
        "sim" => f.sim = v > 0.0,
        "act_teacher" => f.act_teacher = Some(v > 0.0),
        _ => return false,
    }
    true
}

/// Sample a factored act ε-greedily, one factor at a time, with its exact probability.
///
/// Factor `j` (`widths[j]` choices, `scores[j]` the head's outputs for them) takes its argmax
/// with probability `1 − eps` and a uniform choice with probability `eps`, so choice `c` has
/// `p(c) = (1 − eps)·[c = argmax] + eps / n`. `effective(j, c, picked)` maps a raw choice to the
/// one the job actually trains as, given the factors already picked (e.g. MoE off under `auto`);
/// the factor's probability is the sum of `p` over every raw choice with the same effective
/// choice. Returns the effective choices, their joint probability (the product over factors:
/// the propensity to log) and each factor's probability given the factors before it (the
/// per-factor propensities to log, for the per-factor IPS). `eps` is clamped to `0..=1`.
pub fn sample_factored(
    scores: &[&[f32]],
    eps: f64,
    rng: &mut Rng,
    mut effective: impl FnMut(usize, usize, &[usize]) -> usize,
) -> FactoredDraw {
    let eps = if eps.is_finite() {
        eps.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut picked = Vec::with_capacity(scores.len());
    let mut propensities = Vec::with_capacity(scores.len());
    let mut joint = 1.0;
    for (j, s) in scores.iter().enumerate() {
        let n = s.len();
        if n == 0 {
            picked.push(0);
            propensities.push(1.0);
            continue;
        }
        let greedy = argmax(s);
        let raw = if f64::from(rng.next_f32()) < eps {
            rng.next_usize(n)
        } else {
            greedy
        };
        let p = |c: usize| (1.0 - eps) * f64::from(u8::from(c == greedy)) + eps / n as f64;
        let eff = effective(j, raw, &picked);
        let pf = (0..n)
            .filter(|&c| effective(j, c, &picked) == eff)
            .map(p)
            .sum::<f64>();
        joint *= pf;
        propensities.push(pf);
        picked.push(eff);
    }
    FactoredDraw {
        choices: picked,
        propensity: joint,
        propensities,
    }
}

/// [`sample_factored`]'s draw.
#[derive(Debug, Clone, PartialEq)]
pub struct FactoredDraw {
    /// The effective choice per factor.
    pub choices: Vec<usize>,
    /// The joint probability of `choices` (the product of `propensities`).
    pub propensity: f64,
    /// Per factor, the probability of its choice given the factors drawn before it.
    pub propensities: Vec<f64>,
}

/// [`propose`]'s config and what to log with it.
#[derive(Debug, Clone, PartialEq)]
pub struct Proposal {
    /// The config to train ([`job_from_features`]`(base, ..)` turns it into the job).
    pub features: ConfigFeatures,
    /// The joint probability of its choices: `LedgerRow::propensity`.
    pub propensity: f64,
    /// Per knob in [`KNOBS`] order, the probability of its choice given the knobs drawn before
    /// it (`1` for a knob the act does not choose): `LedgerRow::propensities`.
    pub propensities: Vec<f64>,
}

/// The first index of the largest finite score (0 when none is finite).
fn argmax(s: &[f32]) -> usize {
    s.iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .fold(None, |best: Option<(usize, f32)>, (i, &v)| match best {
            Some(b) if b.1 >= v => Some(b),
            _ => Some((i, v)),
        })
        .map_or(0, |(i, _)| i)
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
    /// P(the job beats the incumbent) ([`p_label`](watt_train_schema::meta::p_label) with [`job_margins`]' `> 0`).
    p_beats: f64,
    /// Expected chained-Elo gain ([`expected_elo_gain`](watt_train_schema::meta::expected_elo_gain)).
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

/// The heuristic over `history`, whose jobs (by `run_id` = [`run_key`]) have the lockbox
/// margins `margins` ([`job_margins`] over the same rows; beat = margin `> 0`): its priors
/// fitted once ([`HeuristicFit::predict`] reads them for every config of the same history).
///
/// The expected margin is the one estimator ([`expected_label`]) of the job's margin, 0 for a
/// job without one (a failed job: its `margin` head label is 0, as the tape reads a missing
/// number), shrunk toward its empirical-Bayes prior ([`fit_prior`], vague: 0), as
/// `heuristic_elo_gain` is.
///
/// [`expected_label`]: watt_train_schema::meta::expected_label
/// [`fit_prior`]: watt_train_schema::meta::fit_prior
struct HeuristicFit<'h> {
    sim: Similarity<'h>,
    margins: &'h HashMap<String, f64>,
    /// P(live promotion), P(beat), Elo gain, margin.
    priors: [Prior; 4],
}

impl<'h> HeuristicFit<'h> {
    /// Fitted over `history`, reusing `sums` (the previous history's, [`LooSums`]).
    fn new(
        history: &'h [ExperimentOutcome],
        margins: &'h HashMap<String, f64>,
        sums: &mut LooSums,
    ) -> Self {
        let sim = Similarity::new(history);
        let one = |b: bool| f64::from(u8::from(b));
        let beats = |h: &ExperimentOutcome| margins.get(&h.run_id).is_some_and(|m| *m > 0.0);
        let label = |h: &ExperimentOutcome| margins.get(&h.run_id).copied().unwrap_or(0.0);
        let (beat_l, beats_l) = (
            |h: &ExperimentOutcome| Some(one(h.beat)),
            |h: &ExperimentOutcome| Some(one(beats(h))),
        );
        let (elo_l, margin_l) = (
            |h: &ExperimentOutcome| Some(h.elo_delta),
            |h: &ExperimentOutcome| Some(label(h)),
        );
        // One kernel pass for the four priors (the same fits as `p_label` / `expected_elo_gain`).
        let labels: [LabelPrior<'_>; 4] = [
            (Prior::UNIFORM, &beat_l),
            (Prior::UNIFORM, &beats_l),
            (Prior::vague(0.0), &elo_l),
            (Prior::vague(0.0), &margin_l),
        ];
        let [p1, p2, p3, p4] = sim.fit_priors_from(&labels, sums)[..] else {
            unreachable!("four labels, four priors")
        };
        Self {
            sim,
            margins,
            priors: [p1, p2, p3, p4],
        }
    }

    /// The heuristic for config `f`.
    fn predict(&self, f: &ConfigFeatures) -> Heuristic {
        let margins = self.margins;
        let one = |b: bool| f64::from(u8::from(b));
        let beats = |h: &ExperimentOutcome| margins.get(&h.run_id).is_some_and(|m| *m > 0.0);
        let label = |h: &ExperimentOutcome| margins.get(&h.run_id).copied().unwrap_or(0.0);
        let e =
            |prior, l: &dyn Fn(&ExperimentOutcome) -> f64| self.sim.expected_label(f, prior, l).0;
        let [p1, p2, p3, p4] = self.priors;
        Heuristic {
            p_beat: e(p1, &|h| one(h.beat)),
            p_beats: e(p2, &|h| one(beats(h))),
            elo: e(p3, &|h| h.elo_delta),
            margin: e(p4, &label),
        }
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
/// A run has one row per capability (each judged head) but is one decision: one
/// [`RUN_PROPOSED`] (the config act's decision point: the `RunStarted` below with its config
/// hidden from the input and no heuristic field, [`RunRecord::proposed`]) right before one
/// `RunStarted`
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
/// of their decision records (each run's `RunProposed`, then its `RunStarted`) come first, at one timestamp (the job's first row − 1, or the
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
    records_of(rows, None).0
}

/// A run's logged per-knob propensities ([`RunRecord::pick_propensities`]): the first row's
/// `LedgerRow::propensities` with one probability in `(0, 1]` per [`KNOBS`] entry (Meta's
/// [`propose`]; a vector of at least [`LOGGED_KNOBS`], logged before the knobs after it, reads
/// 1 for each of them: that propose kept the base's value), else every knob `1` when its logged joint `propensity` is 1 (a deterministic
/// slot: every factor's probability is 1). `None` otherwise (an exploring heuristic slot reads
/// [`candidate_draw`]; a run that logged nothing is not judged).
fn logged_pick_propensities<'r>(
    rows: impl Iterator<Item = &'r LedgerRow> + Clone,
) -> Option<Vec<f64>> {
    let valid = |p: &Vec<f64>| {
        (LOGGED_KNOBS..=KNOBS.len()).contains(&p.len())
            && p.iter().all(|x| x.is_finite() && *x > 0.0 && *x <= 1.0)
    };
    rows.clone()
        .find_map(|r| r.propensities.clone().filter(valid))
        .map(|mut p| {
            p.resize(KNOBS.len(), 1.0);
            p
        })
        .or_else(|| {
            let p = rows.clone().find_map(|r| r.propensity)?;
            ((p - 1.0).abs() < 1e-12).then(|| vec![1.0; KNOBS.len()])
        })
}

/// A heuristic-planned run's draw distribution ([`RunRecord::candidate_draw`]) from `row`'s
/// `candidate_set` ([`watt_train_schema::meta::candidate_set_json`]): the candidates carrying
/// a draw `propensity` (the sweep's first sampled slot) with their configs, when one of them
/// is the run's own (selected, the same config knobs as `f`, and its draw probability is the
/// row's logged `propensity`: the run filled that slot). `None` otherwise (a later slot, whose
/// distribution was not logged, or no candidate set).
fn candidate_draw(
    row: &LedgerRow,
    f: &ConfigFeatures,
) -> Option<std::sync::Arc<[(f64, ConfigFeatures)]>> {
    use watt_train_schema::json::{parse, Value};
    let p = row.propensity.filter(|p| p.is_finite() && *p > 0.0)?;
    let Value::Arr(items) = parse(row.candidate_set.as_deref()?).ok()? else {
        return None;
    };
    let mut draw = Vec::with_capacity(items.len());
    let mut own = false;
    for it in &items {
        let Value::Obj(kv) = it else { continue };
        let get = |k: &str| kv.iter().find(|(n, _)| n == k).map(|(_, v)| v);
        let Some(Value::Num(q)) = get("propensity") else {
            continue;
        };
        let Some(q) = q.parse::<f64>().ok().filter(|q| q.is_finite() && *q > 0.0) else {
            continue;
        };
        let Some(c) = get("features").and_then(|v| {
            <ConfigFeatures as watt_train_schema::field::WireObject>::from_json_value(v).ok()
        }) else {
            continue;
        };
        if matches!(get("selected"), Some(Value::Bool(true)))
            && (q - p).abs() <= 1e-9
            && KNOBS
                .iter()
                .all(|k| knob_value(&c, k) == knob_value(f, k) || unrecorded(&c, k))
        {
            own = true;
        }
        draw.push((q, c));
    }
    own.then(|| draw.into())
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
/// With every row's outcomes ([`outcomes_from_rows`]) and their jobs' margins
/// ([`job_margins`]), parsed on the way.
fn records_of(
    rows: &[LedgerRow],
    model: Option<&str>,
) -> (Vec<RunRecord>, Vec<ExperimentOutcome>, HashMap<String, f64>) {
    use std::collections::hash_map::Entry;
    let mut all = rows.to_vec();
    all.sort_by_key(|r| r.ts_ms);
    // Every row's config parsed once: each job's history is a prefix of `all`.
    let parsed: HashMap<*const LedgerRow, Option<ConfigFeatures>> = all
        .iter()
        .map(|r| (std::ptr::from_ref(r), row_features(r)))
        .collect();
    let features_of = |r: &LedgerRow| parsed.get(&std::ptr::from_ref(r)).cloned().flatten();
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
    // The heuristic's leave-one-out sums, carried from each job's history to the next.
    let mut sums = LooSums::default();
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
                outcomes_from_rows_with(&all[..before], features_of),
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
        // The job's runs share its history: the heuristic's priors are fitted once per job.
        let fit = HeuristicFit::new(hist, &history.2, &mut sums);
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
            let h = fit.predict(label.as_ref().unwrap_or(&lead.features));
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
            started.pick_propensities = logged_pick_propensities(rows_of());
            if started.pick_propensities.is_none() {
                started.candidate_draw = rows_of().find_map(|r| candidate_draw(r, &lead.features));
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
            // Every decision point of the job before any of its completions: the act's
            // (`RunProposed`, no config) right before the run's `RunStarted` (its config).
            out.push(RunRecord::proposed(&started));
            out.push(started);
        }
        // In time order (stable: a verdict keeps its `Beat` right after it), as the tape is.
        completions.sort_by_key(|r| r.ts_ms);
        out.append(&mut completions);
        cursor.insert(head.model.as_str(), end_ts);
    }
    let outcomes = outcomes_from_rows_with(&all, features_of);
    (out, outcomes, margins)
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

/// The Meta champion's next config for `model` (`<project>/<model>`): its factored act head
/// (the champion spec's first act with factors) at the model's next decision point, sampled
/// ε-greedily per factor with `spec.explore_eps` (0 when unset: greedy; [`sample_factored`]),
/// decoded onto `base`'s knobs ([`set_knob`]; every knob no factor carries stays `base`'s).
/// Returns the [`Proposal`]: the config, which [`job_from_features`]`(base, ..)` turns into the
/// job to train, the joint probability of its choices (the `propensity` to log on the job's
/// ledger rows) and each knob's probability given the knobs before it (the `propensities` to
/// log: the per-factor IPS of the config act needs them).
///
/// Raw choices whose jobs are the same canonical config collapse to one, and its probability
/// is summed over them (so the logged propensity is exactly the draw frequency of the config
/// that runs): [`job_from_features`] drops every knob the chosen backbone does not read
/// (`watt_train_schema::BACKBONES`: MoE and SWA under `mingru`; hidden, layers, MoE and SWA
/// under `auto`, whose recipe sets them) or a `REQUIRES` rule disables, and turns `distill`
/// off without a teacher in `base` (one is never invented). Factors are sampled in the spec's order, `arch` first.
///
/// The decision point is the next [`RUN_PROPOSED`] of the entity the model's last job decided
/// on (as [`meta_scores`]), exactly as the act decided in training: the model's last hardware,
/// run context, dataset size and `base`'s mode, no config knob ([`RunRecord::input`]: `base`'s
/// knobs are only the defaults the choices are decoded onto), no heuristic field and no
/// `pick_*` choice (not taken yet).
///
/// `None` when the champion does not load for `champion_spec`, it has no factored act, the
/// model has no run in `ledger`, or the decision event does not encode.
#[must_use]
pub fn propose(
    spec: &ProjectSpec,
    champion_spec: &ProjectSpec,
    champion: &[u8],
    ledger: &[LedgerRow],
    model: &str,
    base: &TrainJobSpec,
    rng: &mut Rng,
) -> Option<Proposal> {
    Some(Proposer::new(spec, champion_spec, champion, ledger, model, base)?.draw(rng))
}

/// [`propose`] for many draws: the ledger replayed and the champion's factored act read once
/// at the model's next decision point ([`Self::new`]), then each [`Self::draw`] samples it.
/// `Proposer::new(..)?.draw(rng)` is [`propose`]: the same draws from the same `rng`.
pub struct Proposer<'a> {
    act_def: &'a watt_train_schema::spec::ActDef,
    base: &'a TrainJobSpec,
    /// The base's config at the decision point: every knob no factor carries.
    start: ConfigFeatures,
    /// The act's outputs, factor after factor.
    out: Vec<f32>,
    eps: f64,
}

impl<'a> Proposer<'a> {
    /// The champion's act outputs for `model`'s next decision ([`propose`]); `None` as
    /// [`propose`].
    #[must_use]
    pub fn new(
        spec: &ProjectSpec,
        champion_spec: &'a ProjectSpec,
        champion: &[u8],
        ledger: &[LedgerRow],
        model: &str,
        base: &'a TrainJobSpec,
    ) -> Option<Self> {
        let shadow = Shadow::new(spec, champion_spec, champion, ledger, model).ok()?;
        let act_def = champion_spec.acts.iter().find(|a| !a.factors.is_empty())?;
        let (last, last_ts) = shadow.last.as_ref()?;
        let cap = (shadow.entities + 1) * SHARDS;
        let mind = Mind::new(spec, champion_spec, champion, cap).ok()?;
        let act = mind.act(&act_def.name)?;
        for e in &shadow.history {
            let _ = mind.observe(e);
        }
        let start = features_from_job(base, last.n_records);
        let mut r =
            RunRecord::proposed(&RunRecord::started(&last.model, last_ts + 1, &start, None));
        r.entity.clone_from(&last.entity);
        r.hardware = last.hardware;
        r.set_context(last);
        let entity = last.entity.entity_id();
        mind.observe(&r.event_with(&spec.events, false).ok()?)
            .ok()?;
        let mut out = vec![f32::NAN; act_def.width()];
        mind.choose(act, entity, &mut out)?;
        Some(Self {
            act_def,
            base,
            start,
            out,
            eps: spec.explore_eps.unwrap_or(0.0),
        })
    }

    /// One proposal: the act sampled ε-greedily per factor ([`sample_factored`]), decoded onto
    /// the base.
    pub fn draw(&self, rng: &mut Rng) -> Proposal {
        let (act_def, base, start) = (self.act_def, self.base, &self.start);
        let mut at = 0;
        let scores: Vec<&[f32]> = act_def
            .factors
            .iter()
            .map(|f| {
                let s = self.out.get(at..at + f.choices.len()).unwrap_or(&[]);
                at += f.choices.len();
                s
            })
            .collect();
        // The config with factors `0..j` as picked and factor `j` as choice `c`, as it trains.
        let decode = |picked: &[usize], j: usize, c: usize| {
            let mut f = start.clone();
            for (k, def) in act_def.factors.iter().enumerate().take(j + 1) {
                let choice = if k == j { c } else { picked[k] };
                if let (Some(knob), Some(name)) =
                    (def.field.strip_prefix(PICK_PREFIX), def.choices.get(choice))
                {
                    set_knob(&mut f, knob, name);
                }
            }
            features_from_job(&job_from_features(base, &f), start.n_records)
        };
        // Raw choice `c` trains as the first choice whose job is the same canonical config (the
        // job's backbone and `REQUIRES` canonicaliser, `job_from_features`): a knob the job drops
        // (hidden under `auto`, MoE under `mingru`, ...) collapses every choice into one. Per
        // factor, the configs are decoded once (the factors before `j` are fixed while it draws).
        let mut classes: Option<(usize, Vec<usize>)> = None;
        let effective = |j: usize, c: usize, picked: &[usize]| {
            if classes.as_ref().is_none_or(|(k, _)| *k != j) {
                let configs: Vec<String> = (0..act_def.factors[j].choices.len())
                    .map(|c| decode(picked, j, c).to_json())
                    .collect();
                let first = configs
                    .iter()
                    .map(|x| configs.iter().position(|y| y == x).unwrap_or(0))
                    .collect();
                classes = Some((j, first));
            }
            classes
                .as_ref()
                .and_then(|(_, first)| first.get(c).copied())
                .unwrap_or(c)
        };
        let draw = sample_factored(&scores, self.eps, rng, effective);
        let picked = &draw.choices;
        let n = act_def.factors.len();
        let features = if n == 0 {
            start.clone()
        } else {
            decode(picked, n - 1, picked[n - 1])
        };
        let propensities = KNOBS
            .iter()
            .map(|knob| {
                act_def
                    .factors
                    .iter()
                    .position(|f| f.field.strip_prefix(PICK_PREFIX) == Some(*knob))
                    .map_or(1.0, |j| draw.propensities[j])
            })
            .collect();
        Proposal {
            features,
            propensity: draw.propensity,
            propensities,
        }
    }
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
        let (records, outcomes, margins) = records_of(ledger, Some(model));
        let history = records
            .iter()
            .map(|r| r.event(&spec.events))
            .collect::<Result<Vec<_>, _>>()?;
        let mut ids: Vec<u64> = history.iter().map(|e| e.entity).collect();
        ids.sort_unstable();
        ids.dedup();
        // A job's decision points (each run's `RunProposed`, then its `RunStarted`) are
        // contiguous at one timestamp: the last job's first `RunStarted`.
        let decision = |r: &RunRecord| r.kind == RUN_STARTED || r.kind == RUN_PROPOSED;
        let last = records
            .iter()
            .rposition(|r| r.kind == RUN_STARTED)
            .map(|mut i| {
                while i > 0 && decision(&records[i - 1]) && records[i - 1].ts_ms == records[i].ts_ms
                {
                    i -= 1;
                }
                while records[i].kind != RUN_STARTED {
                    i += 1;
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
            outcomes,
            margins,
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
        let fit = HeuristicFit::new(&self.outcomes, &self.margins, &mut LooSums::default());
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
                fit.predict(c).fill(&mut r);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_name_their_values_and_knobs_bin_to_the_nearest() {
        assert_eq!(choice_value("H64"), Some(64.0));
        assert_eq!(choice_value("Moe0"), Some(0.0));
        assert_eq!(choice_value("Off"), Some(0.0));
        assert_eq!(choice_value("On"), Some(1.0));
        assert!((choice_value("Lr18e4").unwrap() - 1.8e-3).abs() < 1e-15);
        assert_eq!(choice_value("DeltaNet"), None);
        let hidden = ["H64", "H96", "H128", "H192", "H256", "H384", "H512"];
        let lr = ["Lr9e4", "Lr18e4", "Lr36e4"];
        let moe = ["Moe0", "Moe2", "Moe4", "Moe8", "Moe16"];
        let arch = ["MinGru", "DeltaNet", "Auto"];
        let mut f = ConfigFeatures::unknown("wt02", None);
        (f.hidden, f.lr, f.arch) = (Some(352), Some(2.0e-3), Some("auto".into()));
        assert_eq!(
            bin_knob(&hidden, &f, "hidden"),
            Some(5),
            "352 is nearer 384 in log scale"
        );
        assert_eq!(bin_knob(&lr, &f, "lr"), Some(1));
        assert_eq!(
            bin_knob(&moe, &f, "moe_experts"),
            Some(0),
            "unset MoE is off"
        );
        assert_eq!(bin_knob(&arch, &f, "arch"), Some(2));
        assert_eq!(bin_knob(&arch, &f, "no_such_knob"), None);
        // A config without a parsed job has no bins.
        let unknown = ConfigFeatures::unknown("", None);
        assert_eq!(bin_knob(&hidden, &unknown, "hidden"), None);
        // Decoding is the inverse on every bin.
        for (knob, list) in [
            ("hidden", &hidden[..]),
            ("lr", &lr),
            ("moe_experts", &moe),
            ("arch", &arch),
        ] {
            for (i, c) in list.iter().enumerate() {
                let mut g = f.clone();
                assert!(set_knob(&mut g, knob, c));
                assert_eq!(bin_knob(list, &g, knob), Some(i), "{knob} {c}");
            }
        }
    }

    /// `act_teacher` bins and decodes as `Off`/`On` (unset off a non-wt02 config); a logged
    /// propensity vector predating it ([`LOGGED_KNOBS`]) reads 1 for it, and a candidate that
    /// does not record it stands for the run's own bin.
    #[test]
    fn act_teacher_is_an_appended_knob() {
        let bins = ["Off", "On"];
        let mut f = ConfigFeatures::unknown("wt02", None);
        assert_eq!(bin_knob(&bins, &f, "act_teacher"), None, "unknown");
        for (i, c) in bins.iter().enumerate() {
            assert!(set_knob(&mut f, "act_teacher", c));
            assert_eq!(f.act_teacher, Some(i == 1));
            assert_eq!(bin_knob(&bins, &f, "act_teacher"), Some(i));
        }
        assert_eq!(KNOBS[LOGGED_KNOBS..], ["act_teacher"]);
        // Logged propensities: 10 as they are, 9 padded with 1, fewer not per-knob.
        let row = |p: Vec<f64>| {
            let mut r = LedgerRow::new(
                watt_train_schema::control::LedgerKind::Experiment,
                "p",
                "m",
                "c",
            );
            r.propensities = Some(p);
            r
        };
        let ten: Vec<f64> = (1..=10).map(|i| f64::from(i) / 10.0).collect();
        let got = |p: Vec<f64>| logged_pick_propensities(std::iter::once(&row(p)));
        assert_eq!(got(ten.clone()), Some(ten.clone()));
        let mut nine = ten[..9].to_vec();
        assert_eq!(got(nine.clone()), Some([&nine[..], &[1.0]].concat()));
        nine.pop();
        assert_eq!(got(nine), None);
        // A candidate set before the knob: the candidate stands for the run's own bin.
        let mut own = f.clone();
        (own.act_teacher, own.hidden) = (Some(false), Some(128));
        let mut old = own.clone();
        old.act_teacher = None;
        assert!(unrecorded(&old, "act_teacher") && !unrecorded(&own, "act_teacher"));
        assert!(
            !unrecorded(&old, "distill"),
            "a first-logged knob is always recorded"
        );
        let mut r = RunRecord::started("p/m", 0, &own, None);
        r.candidate_draw = Some(vec![(0.25, old), (0.5, own.clone())].into());
        assert_eq!(r.pick_propensity("act_teacher", &bins), Some(0.75));
        let mut on = own;
        on.act_teacher = Some(true);
        r.candidate_draw = Some(vec![(0.25, on)].into());
        assert_eq!(
            r.pick_propensity("act_teacher", &bins),
            None,
            "no candidate shares it"
        );
    }

    #[test]
    fn sampled_factors_report_their_exact_probability() {
        // Factor 1 collapses to choice 0 whenever factor 0 picked 2 (as MoE under `auto`).
        let (a, b) = ([0.0f32, 3.0, 1.0], [2.0f32, 0.0]);
        let scores: [&[f32]; 2] = [&a, &b];
        let eff =
            |j: usize, c: usize, picked: &[usize]| if j == 1 && picked[0] == 2 { 0 } else { c };
        let mut rng = Rng::from_seed(3);
        let n = 200_000;
        let mut seen: HashMap<Vec<usize>, (usize, f64)> = HashMap::new();
        for _ in 0..n {
            let d = sample_factored(&scores, 0.4, &mut rng, eff);
            let (c, p) = (d.choices, d.propensity);
            seen.entry(c).or_insert((0, p)).0 += 1;
        }
        // (0,1), (1,1) and (2,1) never run: (2, *) collapses to (2, 0).
        assert_eq!(seen.len(), 5);
        let total: f64 = seen.values().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() < 1e-12, "{total}");
        for (c, (k, p)) in &seen {
            let freq = *k as f64 / f64::from(n);
            assert!(
                (freq - p).abs() < 4.0 * (p * (1.0 - p) / f64::from(n)).sqrt(),
                "{c:?}: {freq} vs {p}"
            );
        }
    }
}
