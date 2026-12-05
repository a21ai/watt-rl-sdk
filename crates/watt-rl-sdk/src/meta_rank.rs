//! The Watt ledger as run records, and the Meta champion's shadow ranking of planner
//! candidates ([`meta_scores`], [`ranker`]) and config proposals ([`Proposer`]), for callers
//! without the `watt` facade (Mission Control).
//!
//! A job is one decision; a packed job's candidates are separate runs by [`run_key`]
//! (`<job>#<candidate>`), each its own entity `<model>#<candidate>` with the model as group. A
//! run is a `RunProposed` record (the config act's decision point, no config) and a
//! `RunStarted` record (the config: the outcome heads' decision point), then its completion: a
//! verdict record, a `Beat` when it beat the incumbent, and a `RunEnded` close where outcome
//! windows end. [`records`] has the ordering rules. Every `RunStarted` carries the heuristic's
//! causal predictions from rows strictly before the job (the live paths a Meta model must beat;
//! none is a model input, `#[watt(target)]` on `watt::ledger::Run`):
//! - `heuristic_p_beats`: P(the job beats the incumbent), `beats_incumbent`'s live path;
//! - `heuristic_elo_gain`: E[chained Elo gain];
//! - `heuristic_margin`: E[the job's lockbox margin] (0 for a job without one), `margin`'s;
//! - `heuristic_p_beat`: the planner's `p_beat`, P(live promotion). No head's live path: a held
//!   job can beat the incumbent, so as `beats_incumbent`'s baseline it flattered Meta.
//!
//! A job beat the incumbent when every judged, non-tied row's margin over the rescored
//! incumbent (else the baseline) is positive ([`job_margins`]); its verdict record carries that
//! `margin` (the min over judged rows, so `margin > 0` exactly when the `Beat` is emitted).
//!
//! [`RunRecord`] is plain data with categories named from [`KINDS`], [`ARCHS`], [`MODES`],
//! and [`HARDWARE`]; [`RunRecord::event`] encodes it exactly as the derive
//! encodes the facade's `watt::ledger::Run`. The run context (node, device, spec version,
//! trainer build, simulator) reaches the model as the `text` embedding ([`context_embedding`]),
//! a deterministic hash computed offline.
//!
//! The factored config act: a category field `pick_<knob>` ([`PICK_PREFIX`]) holds the bin of
//! each [`KNOBS`] entry. The bins are the field's variants in the spec, each naming its value
//! ([`choice_value`]); a knob takes the nearest bin ([`bin_knob`]). The act decides at
//! `RunProposed`, which carries the chosen bins but no raw knob ([`RunRecord::input`]), so it
//! never reads its own choice; [`Proposer`] samples it and decodes the bins ([`set_knob`]).

use crate::event::{variant_index, DynEvent, EventEntity, EventGroup, Value};
use crate::mind::{Mind, SHARDS};
use crate::rng::Rng;

mod mixture;
pub use mixture::{mixture_sweep, Chooser, FailedSlot, MixturePick, MixtureSweep};
use std::collections::HashMap;
use watt_train_schema::control::{
    run_key, thin_curve, CurvePoint, LedgerRow, ReasonClass, Verdict,
};
pub use watt_train_schema::meta::Available;
use watt_train_schema::meta::{
    features_from_job, job_from_features, ledger_runs, outcomes_from_rows, outcomes_from_rows_with,
    rank_candidates, row_features, ConfigFeatures, ExperimentOutcome, LabelPrior, LedgerRun,
    LooSums, Prior, Similarity,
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
/// Each identifier owns one [`CONTEXT_BLOCK`]-wide block: `h = splitmix64(fnv1a_64("<key>=<value>"))`
/// (the value trimmed), dim `j` `+127` when bit `j` of `h` is set, else `-127`; an absent or empty
/// identifier leaves its block `0` (a missing value). Hashed rather than embedded so a sync and
/// the shadow replay encode the same rows to the same bytes offline: equal strings share a code,
/// different ones are near-orthogonal. One block per key keeps a node's code stable across
/// builds; the width is fixed so history with and without context builds the same spec.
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
/// entity and timestamp, with the chosen `pick_<knob>` bins as the act's choice fields but no
/// raw config knob ([`RunRecord::input`]): the act head never reads its own choice.
pub const RUN_PROPOSED: &str = "RunProposed";
/// The run-close kind: one per finished run, after its last own record. Outcome windows close
/// here (`until(RunEnded)`); a run with no verdict yet has none (censored).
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
    /// The heuristic planner's `p_beat` (P(live promotion)) for this run's config, from strictly
    /// earlier rows. An input only: no head's live path (module docs).
    pub heuristic_p_beat: Option<f64>,
    /// The heuristic's P(the job beats the incumbent) from strictly earlier rows (the
    /// `beats_incumbent` head's live path).
    pub heuristic_p_beats: Option<f64>,
    /// The heuristic's expected chained-Elo gain (0 unless promoted) from strictly earlier rows.
    pub heuristic_elo_gain: Option<f64>,
    /// The planner's probability of picking this config (`LedgerRow::propensity`).
    pub propensity: Option<f64>,
    /// On the job's verdict record only: its lockbox margin ([`job_margins`]), `> 0` exactly
    /// when a `Beat` follows. `None` elsewhere and when no row was judged.
    pub margin: Option<f64>,
    /// The heuristic's expected `margin` from strictly earlier jobs: the `margin` head's live path.
    pub heuristic_margin: Option<f64>,
    /// On an `EpochEnd` record only (one per training-curve point): the epoch, its train loss,
    /// its mean derived val metric (higher is better) and its wall time since training started.
    pub epoch: Option<u32>,
    pub train_loss: Option<f64>,
    pub val_metric: Option<f64>,
    pub wall_ms: Option<f64>,
    /// The training dataset's time span in ms (the first of the job's rows that has one).
    pub dataset_span_ms: Option<i64>,
    /// The run trained with simulator training (`ConfigFeatures::sim`).
    pub sim: bool,
    /// Run context, raw (the first of the job's rows that has each): no slots, they reach the
    /// model as the `text` embedding ([`Self::context_embedding`]).
    pub node: Option<String>,
    pub device: Option<String>,
    pub spec_version: Option<String>,
    pub trainer_build: Option<String>,
    pub simulator: Option<String>,
    /// The job's `arch` as the trainer names it (`auto` included), whether it distilled, and
    /// whether a `wt02` job used the act teacher: what the `pick_<knob>` fields bin. No slots.
    pub arch_name: Option<String>,
    pub distill: Option<bool>,
    pub act_teacher: Option<bool>,
    /// Per knob ([`KNOBS`] order), the chooser's probability of the run's `pick_<knob>` choice
    /// given the knobs drawn before it (the `pick_<knob>_p` fields). `None` when not logged.
    pub pick_propensities: Option<Vec<f64>>,
    /// A heuristic-planned run's draw distribution over its sweep's candidates (probability,
    /// config), from `LedgerRow::candidate_set` ([`Self::pick_propensity`]).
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

    /// The chooser's probability of this run's `pick_<knob>` choice among `variants`: its
    /// logged [`Self::pick_propensities`] entry, else the marginal of its
    /// [`Self::candidate_draw`] on the run's bin. `None` without either or when non-positive.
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
    /// or cost yet), on the model's own entity (an unpacked job).
    #[must_use]
    pub fn started(model: &str, ts_ms: i64, f: &ConfigFeatures) -> Self {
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
            sim: f.sim,
            arch_name: f.arch.clone(),
            distill: f.distill,
            act_teacher: f.act_teacher,
            ..Self::default()
        }
    }

    /// The record as it reaches the model's input fields: itself, except a [`RUN_PROPOSED`]
    /// record, whose raw config knobs and `gpu_minutes` are cleared (the config reaches
    /// it only as its `pick_<knob>` fields). One implementation for [`Self::values`] and `Run`.
    #[must_use]
    pub fn input(&self) -> std::borrow::Cow<'_, Self> {
        use std::borrow::Cow;
        if self.kind != RUN_PROPOSED {
            return Cow::Borrowed(self);
        }
        let mut r = self.clone();
        (r.hidden, r.layers, r.lr, r.epochs) = (None, None, None, None);
        (r.moe_experts, r.attn_every, r.gpu_minutes) = (None, None, None);
        (r.arch, r.sim) = (OTHER, false);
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
    pub fn values(&self) -> [(&'static str, Value<'static>); 26] {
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
    /// (missing: a decision not taken yet, [`Proposer`]).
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
/// Factor `j` takes its argmax with probability `1 − eps` and a uniform choice with probability
/// `eps`: `p(c) = (1 − eps)·[c = argmax] + eps / n` ([`sample_factored_from`] with that
/// distribution). `effective(j, c, picked)` maps a raw choice to the one the job trains as,
/// given the factors already picked; a factor's probability sums `p` over the raw choices with
/// the same effective choice. Returns the effective choices, their joint probability and each
/// factor's given those before it. `eps` is clamped to `0..=1`.
pub fn sample_factored(
    scores: &[&[f32]],
    eps: f64,
    rng: &mut Rng,
    effective: impl FnMut(usize, usize, &[usize]) -> usize,
) -> FactoredDraw {
    let eps = if eps.is_finite() {
        eps.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let dists: Vec<Vec<f64>> = scores
        .iter()
        .map(|s| {
            let (n, greedy) = (s.len(), argmax(s));
            (0..n)
                .map(|c| (1.0 - eps) * f64::from(u8::from(c == greedy)) + eps / n as f64)
                .collect()
        })
        .collect();
    sample_factored_from(&dists, rng, effective)
}

/// Sample a factored act from per-factor distributions, one factor at a time, with its exact
/// probability: factor `j` draws raw choice `c` with probability `dists[j][c]` (one uniform
/// draw, inverse CDF), and `effective(j, c, picked)` maps it to the choice the job trains as
/// given the factors already picked; the factor's probability sums `dists[j]` over the raw
/// choices with the same effective choice. An empty factor picks 0 with probability 1.
pub fn sample_factored_from<D: AsRef<[f64]>>(
    dists: &[D],
    rng: &mut Rng,
    mut effective: impl FnMut(usize, usize, &[usize]) -> usize,
) -> FactoredDraw {
    let mut picked = Vec::with_capacity(dists.len());
    let mut propensities = Vec::with_capacity(dists.len());
    let mut joint = 1.0;
    for (j, d) in dists.iter().enumerate() {
        let d = d.as_ref();
        if d.is_empty() {
            picked.push(0);
            propensities.push(1.0);
            continue;
        }
        let raw = inverse_cdf(d, unit_f64(rng));
        let eff = effective(j, raw, &picked);
        let classes: Vec<usize> = (0..d.len()).map(|c| effective(j, c, &picked)).collect();
        let pf = class_mass(d, &classes, eff);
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

/// The probability of effective choice `eff` under `d` (raw choice `c` trains as
/// `classes[c]`): its raw choices' mass over the whole (exactly 1 when every choice collapses
/// into it).
fn class_mass(d: &[f64], classes: &[usize], eff: usize) -> f64 {
    if classes.iter().all(|&c| c == eff) {
        return 1.0;
    }
    let (mut hit, mut all) = (0.0, 0.0);
    for (&p, &c) in d.iter().zip(classes) {
        all += p;
        if c == eff {
            hit += p;
        }
    }
    hit / all
}

/// A uniform draw in `[0, 1)` (53 bits).
fn unit_f64(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

/// The choice whose CDF interval holds `u`: the first `c` with `Σ_{i≤c} d[i] > u·Σ d`; the last
/// choice with mass when rounding leaves `u` past the end.
fn inverse_cdf(d: &[f64], u: f64) -> usize {
    let total: f64 = d.iter().sum();
    let target = u * total;
    let mut acc = 0.0;
    for (c, &p) in d.iter().enumerate() {
        acc += p;
        if p > 0.0 && acc > target {
            return c;
        }
    }
    d.iter().rposition(|&p| p > 0.0).unwrap_or(0)
}

/// A factor's policy: the softmax of its logits slice (`f64`). A non-finite logit has no mass;
/// a factor with none finite has no preference (uniform).
fn factor_policy(logits: &[f32]) -> Vec<f64> {
    let max = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return vec![1.0 / logits.len() as f64; logits.len()];
    }
    let w: Vec<f64> = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (f64::from(v) - f64::from(max)).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f64 = w.iter().sum();
    w.into_iter().map(|x| x / sum).collect()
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

/// [`Proposer`]'s config and what to log with it.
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

/// The heuristic's live predictions for one config.
struct Heuristic {
    /// P(the job beats the incumbent) ([`p_label`](watt_train_schema::meta::p_label) with [`job_margins`]' `> 0`).
    p_beats: f64,
    /// Expected lockbox margin over the incumbent.
    margin: f64,
}

impl Heuristic {
    /// Fill `r`'s live-path heuristic fields (finite values only); retired `heuristic_p_beat` and
    /// `heuristic_elo_gain` stay `None`.
    fn fill(&self, r: &mut RunRecord) {
        let ok = |v: f64| Some(v).filter(|v| v.is_finite());
        r.heuristic_p_beats = ok(self.p_beats);
        r.heuristic_margin = ok(self.margin);
    }
}

/// The heuristic over `history`, whose jobs have the lockbox margins `margins` ([`job_margins`]
/// over the same rows), its two live empirical-Bayes priors fitted once; [`HeuristicFit::predict`]
/// reads them for every config. A job without a margin (a failed one) has margin label 0, as
/// the tape reads a missing number.
struct HeuristicFit<'h> {
    sim: Similarity<'h>,
    margins: &'h HashMap<String, f64>,
    /// P(beat), margin.
    priors: [Prior; 2],
}

impl<'h> HeuristicFit<'h> {
    /// Fitted over `history`, reusing `sums` (the previous history's, [`LooSums`]).
    fn new(
        history: &'h [ExperimentOutcome],
        margins: &'h HashMap<String, f64>,
        sums: &mut LooSums,
    ) -> Self {
        let sim = Similarity::new(history);
        let ls = [0, 1].map(|i| move |h: &ExperimentOutcome| Some(label(margins, i, h)));
        // One kernel pass for the two live priors (beat and margin).
        let labels: [LabelPrior<'_>; 2] = [(Prior::UNIFORM, &ls[0]), (Prior::vague(0.0), &ls[1])];
        let [p1, p2] = sim.fit_priors_from(&labels, sums)[..] else {
            unreachable!("two labels, two priors")
        };
        Self {
            sim,
            margins,
            priors: [p1, p2],
        }
    }

    /// The heuristic for config `f`.
    fn predict(&self, f: &ConfigFeatures) -> Heuristic {
        let e = |i: usize| {
            let l = |h: &ExperimentOutcome| label(self.margins, i, h);
            self.sim.expected_label(f, self.priors[i], l).0
        };
        Heuristic {
            p_beats: e(0),
            margin: e(1),
        }
    }
}

/// [`HeuristicFit`]'s label `i` of outcome `h`: beat (margin `> 0`), margin (0 without one).
fn label(margins: &HashMap<String, f64>, i: usize, h: &ExperimentOutcome) -> f64 {
    let m = margins.get(&h.run_id).copied();
    match i {
        0 => f64::from(u8::from(m.is_some_and(|m| m > 0.0))),
        _ => m.unwrap_or(0.0),
    }
}

/// Each job's lockbox margin over the incumbent (by [`run_key`]), for jobs with a judged row;
/// the job beat the incumbent iff it is `> 0`. A row's margin is [`LedgerRun::gain`] (over the
/// rescored incumbent, else the baseline; sign-flipped when lower is better). A row is judged
/// when it did not fail and its margin is finite and non-zero: an exact tie says nothing, and
/// counting it as a loss would veto every beat of a job carrying one. A job's margin is the min
/// over its judged rows, so a candidate that wins one head and loses another did not beat it.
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

/// The job-level verdict kinds, strongest first: the strongest kind among a job's rows.
const JOB_KINDS: &[&str] = &["Promoted", "Held", "Rejected", "Evaluated", "RunFailed"];

/// Ledger rows (any order) as records in stream order: one run per [`run_key`] per model (a
/// row without a job key is its own job), one decision point per job.
///
/// A run (one row per capability) is one [`RUN_PROPOSED`] ([`RunRecord::proposed`]) right
/// before one `RunStarted`: the config of its first row with a parseable job, the first logged
/// `propensity`, `hardware` and run context, and the max `gpu_minutes` over its rows (as
/// [`outcomes_from_rows`]). Its completion follows at its last row's timestamp: one verdict
/// record of the run-level kind ([`JOB_KINDS`]) with the `score` of the first row with that
/// verdict, its `margin` ([`job_margins`]) and, when `Promoted`, `elo_delta` = the chained Elo
/// gain summed over its rows (as [`outcomes_from_rows`]); then `Beat` when it beat the
/// incumbent; then a [`RUN_ENDED`] at the verdict's timestamp. So every outcome window holds
/// its whole run's verdict.
///
/// A job's candidates are decided at once: all their decision records come first, at one
/// timestamp (the job's first row − 1, or the model's last emitted timestamp when later), before
/// any sibling's curve, verdict or `Beat`, so no decision point has seen a sibling's outcome.
///
/// A run with a training curve (`LedgerRow::curve`) has one `EpochEnd` per point (at most
/// 40) with the point's raw `epoch`, `train_loss`, `val_metric` and `wall_ms`, strictly between
/// its `RunStarted` and its verdict, placed by its share of the wall time (else of the epochs).
/// The `RunStarted` never moves for them (its `dt` must not depend on any curve): the verdict
/// moves up to `points + 1` ms past the last row instead.
///
/// The heuristic fields are causal: [`outcomes_from_rows`] over the rows strictly before the
/// job's first row, minus its own job's rows. Jobs are emitted in first-row order and each
/// model's stream is monotonic in time.
#[must_use]
pub fn records(rows: &[LedgerRow]) -> Vec<RunRecord> {
    records_of(rows, None).0
}

/// A run's logged per-knob propensities ([`RunRecord::pick_propensities`]): the first row's
/// `LedgerRow::propensities` with at least [`LOGGED_KNOBS`] entries in `(0, 1]` (padded with 1:
/// a knob appended later kept the base's value), else all `1` when its joint `propensity` is 1
/// (a deterministic slot). `None` otherwise ([`candidate_draw`] covers exploring heuristic slots).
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
/// `candidate_set`: the candidates carrying a draw `propensity`, when one of them is the run's
/// own (selected, `f`'s knobs, its probability the row's logged `propensity`). `None` otherwise
/// (a later slot, whose distribution was not logged, or no candidate set).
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
    let parsed: Vec<Option<ConfigFeatures>> = all.iter().map(row_features).collect();
    let base = all.as_ptr() as usize;
    let stride = std::mem::size_of::<LedgerRow>();
    let features_of = |r: &LedgerRow| {
        let off = (std::ptr::from_ref(r) as usize).checked_sub(base)?;
        (off % stride == 0)
            .then(|| parsed.get(off / stride).cloned().flatten())
            .flatten()
    };
    let runs = ledger_runs(&all);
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
                ..RunRecord::started(&first.model, start_ts, &lead.features)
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
                .min_by_key(|r| {
                    let rank = JOB_KINDS.iter().position(|k| *k == row_kind(r));
                    rank.unwrap_or(JOB_KINDS.len())
                })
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
/// `elo_gain` for a run of that config next by `model` (`<project>/<model>`), already
/// `P(promoted) · E[gain | promoted]`; without that head its expected `margin`, else
/// `promoted`'s P. NaN when it cannot score (no run of `model`, no such heads): a `Ranker`
/// ranks it last.
///
/// `ledger` holds every model's rows: `model`'s [`records`] are its history, and the candidate
/// events carry the heuristic's fields, its hardware, run context and the change from its last
/// run. `spec` is the stream's current spec (the event layout), `champion_spec` the one the
/// champion trained on: the champion reads fields by name, so fields added since never break it.
///
/// State isolation: a fresh `Mind` replays the history once and scores every candidate with
/// [`Mind::score_candidates`] as the next decision of the entity the model's last job decided
/// on: candidates never see each other, repeated calls agree, serving state is untouched.
///
/// # Errors
/// A champion that does not load for `champion_spec`, or a spec whose event schema is not the
/// ledger stream's.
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

/// Proposals of the Meta champion's next config for `model` (`<project>/<model>`): its factored act head
/// (the champion spec's first act with factors) at the model's next decision point, sampled
/// from the champion's own policy, factor by factor (Thompson / probability matching: each
/// factor's choice drawn with its probability under the act head's `softmax(logits / T)` over
/// that factor's slice, `T` the champion's calibration temperature; [`sample_factored_from`]),
/// decoded onto `base`'s knobs ([`set_knob`]). No exploration constant: how much Meta explores
/// is how unsure its policy is. The [`Proposal`] carries the config, the joint probability of
/// its choices (`propensity`) and each knob's given the knobs before it (`propensities`, for
/// the per-factor IPS).
///
/// The policy head, not the Q head: the softmax is the head's own predictive distribution over
/// choices, so a draw from it is a posterior-matching draw with an exact propensity; Q values
/// are point estimates with no spread of their own, and turning them into a distribution
/// would need a temperature the model does not provide.
///
/// Raw choices whose jobs are the same canonical config ([`job_from_features`]: knobs the
/// backbone does not read or constraint enforcement disables are dropped, `distill` is off without a
/// teacher in `base`, a knob `available` lacks is off: `sim` without a simulator) collapse to
/// one, its probability summed, so the logged propensity is the draw frequency of the config
/// that runs. Factors are sampled in the spec's order.
///
/// The decision point is the next [`RUN_PROPOSED`] of the entity the model's last job decided
/// on (as [`meta_scores`]): its last hardware, run context, dataset size and `base`'s mode, no
/// config knob, no heuristic field and no `pick_*` choice.
///
/// [`Self::new`] replays the ledger and reads the champion's act once at the model's next
/// decision point ([`ProposeError`] when it cannot); each [`Self::draw`] samples it.
/// A sweep that mixes Meta's draws with the heuristic's logs [`mixture_sweep`]'s propensities.
pub struct Proposer<'a> {
    act_def: &'a watt_train_schema::spec::ActDef,
    base: &'a TrainJobSpec,
    /// The base's config at the decision point: every knob no factor carries.
    start: ConfigFeatures,
    /// Per factor, the act head's policy over its choices ([`factor_policy`]).
    dists: Vec<Vec<f64>>,
    /// What the planned project can train against (Mission Control's [`Available`]).
    available: Available,
    /// Per prefix of effective choices (factors `0..j`), factor `j`'s raw choice → effective
    /// choice (decoded once per prefix).
    classes: std::sync::Mutex<HashMap<Vec<usize>, std::sync::Arc<[usize]>>>,
}

/// Where a config sits in a [`Proposer`]'s act: its effective choice per factor and the
/// probability of each prefix of them (factors `0..=j`) under the act's draw.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Located {
    pub(crate) choices: Vec<usize>,
    pub(crate) prefix: Vec<f64>,
    /// The probability that a draw is this config (`0` when no choice decodes to it).
    pub(crate) full: f64,
}

/// Why [`Proposer::new`] has no proposal. Never a silent fallback: [`mixture_sweep`] returns
/// Meta's slots as [`FailedSlot`]s carrying its `Display` and [`Self::class`], and Mission
/// Control ledgers each as a `failed` row; the heuristic fills only its own share.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProposeError {
    /// The champion does not load, or a ledger record does not encode in the serving spec.
    Replay(String),
    /// The champion spec has no factored act.
    NoFactoredAct,
    /// The champion has no head for the factored act (named).
    NoActHead(String),
    /// The model has no run in the ledger: no decision point to read.
    NoHistory,
    /// The decision event does not encode, or the champion refuses it.
    Decision(String),
    /// The champion's act gives no output at the decision.
    NoOutput,
}

impl std::fmt::Display for ProposeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Replay(e) => write!(f, "ledger replay failed: {e}"),
            Self::NoFactoredAct => f.write_str("champion spec has no factored act"),
            Self::NoActHead(a) => write!(f, "champion has no head for act `{a}`"),
            Self::NoHistory => f.write_str("model has no run in the ledger"),
            Self::Decision(e) => write!(f, "decision event refused: {e}"),
            Self::NoOutput => f.write_str("champion gave no act output"),
        }
    }
}

impl std::error::Error for ProposeError {}

impl ProposeError {
    /// The failed slot's `LedgerRow::reason_class`, from the error kind (never from its text).
    /// None is `infra`: reading the act is a pure function of the champion, its spec and the
    /// ledger, so retrying elsewhere gives the same error.
    /// - `model`: the champion is at fault: it does not load or replay ([`Self::Replay`]), its
    ///   spec has no factored act ([`Self::NoFactoredAct`]), it has no head for it
    ///   ([`Self::NoActHead`]) or gives no output ([`Self::NoOutput`]).
    /// - `data`: the inputs are: the model has no run to decide from ([`Self::NoHistory`]) or
    ///   the decision event does not encode in, or is refused by, the serving spec
    ///   ([`Self::Decision`]).
    #[must_use]
    pub const fn class(&self) -> ReasonClass {
        match self {
            Self::Replay(_) | Self::NoFactoredAct | Self::NoActHead(_) | Self::NoOutput => {
                ReasonClass::Model
            }
            Self::NoHistory | Self::Decision(_) => ReasonClass::Data,
        }
    }
}

impl<'a> Proposer<'a> {
    /// The champion's act outputs for `model`'s next decision ([`Proposer`]).
    /// `spec.explore_eps` is not read: the draw is the champion's own policy.
    ///
    /// # Errors
    /// [`ProposeError`]: why there is no proposal.
    pub fn new(
        spec: &ProjectSpec,
        champion_spec: &'a ProjectSpec,
        champion: &[u8],
        ledger: &[LedgerRow],
        model: &str,
        base: &'a TrainJobSpec,
        available: Available,
    ) -> Result<Self, ProposeError> {
        use ProposeError as E;
        let shadow =
            Shadow::new(spec, champion_spec, champion, ledger, model).map_err(E::Replay)?;
        let act_def = (champion_spec.acts.iter())
            .find(|a| !a.factors.is_empty())
            .ok_or(E::NoFactoredAct)?;
        let (last, last_ts) = shadow.last.as_ref().ok_or(E::NoHistory)?;
        let mind = &shadow.mind;
        let act = mind
            .act(&act_def.name)
            .ok_or_else(|| E::NoActHead(act_def.name.clone()))?;
        let start = features_from_job(base, last.n_records);
        let r = RunRecord::proposed(&next_run(last, last_ts + 1, &start));
        let entity = last.entity.entity_id();
        let ev = r.event_with(&spec.events, false).map_err(E::Decision)?;
        mind.observe(&ev).map_err(|e| E::Decision(e.to_string()))?;
        let mut out = vec![f32::NAN; act_def.width()];
        let n = mind.logits(act, entity, &mut out).ok_or(E::NoOutput)?;
        let dists = factor_dists(&act_def.factors, &out[..n.min(out.len())])?;
        Ok(Self {
            act_def,
            base,
            start,
            dists,
            available,
            classes: std::sync::Mutex::new(HashMap::new()),
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test(
        act_def: &'a watt_train_schema::spec::ActDef,
        base: &'a TrainJobSpec,
        dists: Vec<Vec<f64>>,
        available: Available,
    ) -> Self {
        Self {
            act_def,
            base,
            start: features_from_job(base, None),
            dists,
            available,
            classes: std::sync::Mutex::new(HashMap::new()),
        }
    }

    /// The config with factors `0..j` as `picked` and factor `j` as choice `c`, as it trains.
    fn decode(&self, picked: &[usize], j: usize, c: usize) -> ConfigFeatures {
        let mut f = self.start.clone();
        for (k, def) in self.act_def.factors.iter().enumerate().take(j + 1) {
            let choice = if k == j { c } else { picked[k] };
            if let (Some(knob), Some(name)) =
                (def.field.strip_prefix(PICK_PREFIX), def.choices.get(choice))
            {
                set_knob(&mut f, knob, name);
            }
        }
        features_from_job(
            &job_from_features(self.base, &f, self.available),
            self.start.n_records,
        )
    }

    /// Factor `j`'s raw choice → effective choice given the factors `picked` before it: raw
    /// choice `c` trains as the first choice whose job is the same canonical config (the job's
    /// backbone and constraint canonicaliser, `job_from_features`): a knob the job drops
    /// (hidden under `auto`, MoE under `mingru`, ...) collapses every choice into one.
    fn classes(&self, picked: &[usize]) -> std::sync::Arc<[usize]> {
        let j = picked.len();
        if let Some(c) = self
            .classes
            .lock()
            .ok()
            .and_then(|m| m.get(picked).cloned())
        {
            return c;
        }
        let configs: Vec<ConfigFeatures> = (0..self.act_def.factors[j].choices.len())
            .map(|c| self.decode(picked, j, c))
            .collect();
        let first: std::sync::Arc<[usize]> = configs
            .iter()
            .map(|x| configs.iter().position(|y| y == x).unwrap_or(0))
            .collect();
        if let Ok(mut m) = self.classes.lock() {
            m.insert(picked.to_vec(), first.clone());
        }
        first
    }

    /// The decoded config of a full choice vector (`start` for an act without factors).
    fn config(&self, picked: &[usize]) -> ConfigFeatures {
        match picked.len() {
            0 => self.start.clone(),
            n => self.decode(picked, n - 1, picked[n - 1]),
        }
    }

    /// The number of factors.
    pub(crate) fn factors(&self) -> usize {
        self.act_def.factors.len()
    }

    /// The job a proposed config trains as.
    pub(crate) fn job(&self, f: &ConfigFeatures) -> TrainJobSpec {
        job_from_features(self.base, f, self.available)
    }

    /// Per knob in [`KNOBS`] order, factor `per_factor[j]` for the knob factor `j` chooses
    /// (`1` for a knob the act does not choose).
    pub(crate) fn per_knob(&self, per_factor: &[f64]) -> Vec<f64> {
        KNOBS
            .iter()
            .map(|&knob| {
                let mut f = self.act_def.factors.iter();
                f.position(|f| f.field.strip_prefix(PICK_PREFIX) == Some(knob))
                    .map_or(1.0, |j| per_factor[j])
            })
            .collect()
    }

    /// One proposal: the act sampled from the champion's policy factor by factor
    /// ([`Proposer`], [`sample_factored_from`]), decoded onto the base.
    pub fn draw(&self, rng: &mut Rng) -> Proposal {
        self.draw_located(rng).0
    }

    /// [`Self::draw`] and where the draw sits in the act.
    pub(crate) fn draw_located(&self, rng: &mut Rng) -> (Proposal, Located) {
        let effective = |j: usize, c: usize, picked: &[usize]| {
            debug_assert_eq!(picked.len(), j);
            self.classes(picked).get(c).copied().unwrap_or(c)
        };
        let draw = sample_factored_from(&self.dists, rng, effective);
        let features = self.config(&draw.choices);
        let prefix = draw
            .propensities
            .iter()
            .scan(1.0, |acc, p| {
                *acc *= p;
                Some(*acc)
            })
            .collect();
        let proposal = Proposal {
            features,
            propensity: draw.propensity,
            propensities: self.per_knob(&draw.propensities),
        };
        let located = Located {
            choices: draw.choices,
            prefix,
            full: draw.propensity,
        };
        (proposal, located)
    }

    /// Where `f` sits in the act ([`Located`]): per factor, the bin of `f`'s knob (else the
    /// base's) taken through the same collapse as [`Self::draw`]. Returns `None` when any factor
    /// names an unknown knob or neither `f` nor `base` bins to a choice. `full` is the
    /// probability of drawing `f` itself: the prefix product when the choices decode to `f`
    /// ([`same_config`]), else 0.
    pub(crate) fn locate(&self, f: &ConfigFeatures) -> Option<Located> {
        let mut picked = Vec::with_capacity(self.factors());
        let mut prefix = Vec::with_capacity(self.factors());
        let mut cum = 1.0;
        for (j, def) in self.act_def.factors.iter().enumerate() {
            let d = &self.dists[j];
            if d.is_empty() {
                return None;
            }
            let knob = def.field.strip_prefix(PICK_PREFIX)?;
            let raw = bin_knob(&def.choices, f, knob)
                .or_else(|| bin_knob(&def.choices, &self.start, knob))?;
            let classes = self.classes(&picked);
            let eff = classes.get(raw).copied().unwrap_or(raw);
            let classes: Vec<usize> = (0..d.len())
                .map(|c| classes.get(c).copied().unwrap_or(c))
                .collect();
            cum *= class_mass(d, &classes, eff);
            prefix.push(cum);
            picked.push(eff);
        }
        let full = if same_config(&self.config(&picked), f) {
            cum
        } else {
            0.0
        };
        Some(Located {
            choices: picked,
            prefix,
            full,
        })
    }
}

/// Slice a factored act's concatenated logits into per-factor policies; `Err(NoOutput)` if any
/// factor is empty or its slice is missing/truncated.
fn factor_dists(
    factors: &[watt_train_schema::spec::FactorDef],
    logits: &[f32],
) -> Result<Vec<Vec<f64>>, ProposeError> {
    let mut at: usize = 0;
    factors
        .iter()
        .map(|f| {
            let end = at
                .checked_add(f.choices.len())
                .ok_or(ProposeError::NoOutput)?;
            let s = logits
                .get(at..end)
                .filter(|s| !s.is_empty())
                .ok_or(ProposeError::NoOutput)?;
            at = end;
            Ok(factor_policy(s))
        })
        .collect()
}

/// Whether two configs are the same job's config: equal but for the dataset size (Meta decodes
/// onto the ledger's last size, the heuristic onto the dataset's).
pub(crate) fn same_config(a: &ConfigFeatures, b: &ConfigFeatures) -> bool {
    let strip = |f: &ConfigFeatures| ConfigFeatures {
        n_records: None,
        ..f.clone()
    };
    strip(a) == strip(b)
}

/// The `RunStarted` of config `c` at `ts_ms` on `last`'s entity, hardware and run context
/// (where the model last ran: the best guess of the next run's).
fn next_run(last: &RunRecord, ts_ms: i64, c: &ConfigFeatures) -> RunRecord {
    let mut r = RunRecord::started(&last.model, ts_ms, c);
    r.entity.clone_from(&last.entity);
    r.hardware = last.hardware;
    r.set_context(last);
    r
}

/// A planned model's replayed `Mind`, last decision point, and the heuristic's outcomes.
struct Shadow<'a> {
    spec: &'a ProjectSpec,
    /// Loaded and warmed once with the model's history.
    mind: Mind,
    /// The `RunStarted` record of the model's last job's first run (the scoring entity) and
    /// the history's last timestamp.
    last: Option<(RunRecord, i64)>,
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
        let (records, outcomes, margins) = records_of(ledger, Some(model));
        let history = records
            .iter()
            .map(|r| r.event(&spec.events))
            .collect::<Result<Vec<_>, _>>()?;
        let mut ids: Vec<u64> = history.iter().map(|e| e.entity).collect();
        ids.sort_unstable();
        ids.dedup();
        // Every history entity fits in any one shard: no eviction.
        let cap = (ids.len() + 1) * SHARDS;
        let mind = Mind::new(spec, champion_spec, champion, cap).map_err(|e| e.to_string())?;
        for e in &history {
            let _ = mind.observe(e);
        }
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
            mind,
            last,
            outcomes,
            margins,
        })
    }

    fn scores(&self, candidates: &[ConfigFeatures]) -> Result<Vec<f64>, String> {
        let head = ["margin", "beats_incumbent", "elo_gain", "promoted"]
            .into_iter()
            .find_map(|h| self.mind.head(h));
        let (Some(head), Some((last, last_ts))) = (head, &self.last) else {
            return Ok(vec![f64::NAN; candidates.len()]);
        };
        let scored = rank_candidates(&self.outcomes, candidates);
        // Every candidate from the state of the entity the model's last job decided on.
        let entity = last.entity.entity_id();
        let fit = HeuristicFit::new(&self.outcomes, &self.margins, &mut LooSums::default());
        let events: Vec<Option<DynEvent>> = candidates
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let s = scored.iter().find(|s| s.index == k as u64);
                let mut r = next_run(last, last_ts + 1, c);
                r.gpu_minutes = s.map(|s| s.gpu_minutes);
                fit.predict(c).fill(&mut r);
                r.event(&self.spec.events).ok()
            })
            .collect();
        // A candidate whose event does not encode scores NaN.
        let ok: Vec<bool> = events.iter().map(Option::is_some).collect();
        let events: Vec<DynEvent> = events.into_iter().flatten().collect();
        let mut out = vec![f32::NAN; events.len()];
        if self
            .mind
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
        let mut r = RunRecord::started("p/m", 0, &own);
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

    #[test]
    fn factor_dists_rejects_short_or_empty_logit_slices() {
        use watt_train_schema::spec::FactorDef;
        let factors = vec![
            FactorDef {
                field: "pick_arch".into(),
                choices: vec!["MinGru".into(), "DeltaNet".into()],
                propensity: None,
            },
            FactorDef {
                field: "pick_hidden".into(),
                choices: vec!["H64".into(), "H128".into(), "H256".into()],
                propensity: None,
            },
        ];
        assert_eq!(
            factor_dists(&factors, &[0.0, 1.0]),
            Err(ProposeError::NoOutput)
        );
        assert_eq!(
            factor_dists(&factors, &[0.0, 1.0, 0.2, 0.3]),
            Err(ProposeError::NoOutput)
        );
        let ok = factor_dists(&factors, &[0.0, 1.0, 0.2, 0.3, 0.4]).unwrap();
        assert_eq!(ok.len(), 2);
        assert_eq!((ok[0].len(), ok[1].len()), (2, 3));
        let empty = vec![FactorDef {
            field: "pick_arch".into(),
            choices: vec![],
            propensity: None,
        }];
        assert_eq!(factor_dists(&empty, &[]), Err(ProposeError::NoOutput));
    }

    #[test]
    fn proposer_locate_returns_none_for_unknown_or_unmatched_knob() {
        use watt_train_schema::spec::{ActDef, FactorDef, Scope};
        let mut base = TrainJobSpec::wt02_default("p", 0);
        if let Some(w) = base.wt02.as_mut() {
            (w.arch, w.hidden) = (Some("mingru".into()), Some(128));
        }
        let unknown_act = ActDef {
            name: "next_config".into(),
            kind: RUN_PROPOSED.into(),
            field: String::new(),
            choices: vec![],
            factors: vec![FactorDef {
                field: "pick_nonexistent_knob".into(),
                choices: vec!["Off".into(), "On".into()],
                propensity: None,
            }],
            reward: "sum(margin) until RunEnded".into(),
            scope: Scope::Entity,
            propensity: None,
        };
        let p = Proposer::for_test(
            &unknown_act,
            &base,
            vec![vec![0.5, 0.5]],
            Available::default(),
        );
        assert_eq!(p.locate(&features_from_job(&base, None)), None);

        // Known knob whose choice list cannot bin either `f` or `start`.
        let unmatched_act = ActDef {
            factors: vec![FactorDef {
                field: "pick_arch".into(),
                choices: vec!["UnknownArch".into()],
                propensity: None,
            }],
            ..unknown_act
        };
        let p = Proposer::for_test(&unmatched_act, &base, vec![vec![1.0]], Available::default());
        assert_eq!(p.locate(&features_from_job(&base, None)), None);
    }
}
