//! Watt ledger as run records, shadow ranking ([`meta_scores`], [`ranker`]), and factored config
//! proposals ([`Proposer`]) for callers without the `watt` facade.

use crate::event::{variant_index, DynEvent, EventEntity, EventGroup, Value};
use crate::mind::{Mind, SHARDS};
use crate::rng::Rng;
use std::borrow::Cow;
use std::collections::{hash_map::Entry, HashMap};
use std::sync::{Arc, Mutex};
use watt_train_schema::control::{
    run_key, thin_curve, CurvePoint, LedgerRow, ReasonClass, Verdict,
};
pub use watt_train_schema::meta::Available;
use watt_train_schema::meta::{
    features_from_job, job_from_features, ledger_runs, outcomes_from_rows, outcomes_from_rows_with,
    rank_candidates, row_features, ConfigFeatures, ExperimentOutcome, LabelPrior, LedgerRun,
    LooSums, Prior, Similarity,
};
use watt_train_schema::spec::{ActDef, EventSchema, FactorDef, FieldSpec, FieldType, ProjectSpec};
use watt_train_schema::TrainJobSpec;

mod mixture;
pub use mixture::{mixture_sweep, Chooser, FailedSlot, MixturePick, MixtureSweep};

pub const KINDS: &[&str] = &[
    "RunStarted",
    "RunFinished",
    "RunFailed",
    "Promoted",
    "Rejected",
    "Held",
    "Evaluated",
    "Beat",
    "EpochEnd",
    "RunEnded",
    "RunProposed",
];
pub const ARCHS: &[&str] = &["MinGru", "DeltaNet", "Other"];
pub const MODES: &[&str] = &["Wt02", "PpoCabi", "Other"];
pub const HARDWARE: &[&str] = &["Rtx4090", "M3Max", "Other"];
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
pub const LOGGED_KNOBS: usize = 9;
pub const CONTEXT_KEYS: [&str; 5] = [
    "node",
    "device",
    "spec_version",
    "trainer_build",
    "simulator",
];
pub const CONTEXT_BLOCK: usize = 32;
pub const CONTEXT_DIM: usize = CONTEXT_KEYS.len() * CONTEXT_BLOCK;
pub const CONTEXT_SCALE: f32 = 1.0 / 127.0;
pub const RUN_STARTED: &str = "RunStarted";
pub const RUN_PROPOSED: &str = "RunProposed";
pub const RUN_ENDED: &str = "RunEnded";
pub const EPOCH_END: &str = "EpochEnd";
pub const PICK_PREFIX: &str = "pick_";
const OTHER: &str = "Other";
const JOB_KINDS: &[&str] = &["Promoted", "Held", "Rejected", "Evaluated", "RunFailed"];

/// Hash run-context identifiers (in [`CONTEXT_KEYS`] order) into a deterministic [`CONTEXT_DIM`]
/// `i8` embedding (splitmix64 of FNV-1a `"<key>=<value>"`, `±127` per bit; absent = `0`).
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
        let mut h = fnv1a_extend(
            fnv1a_extend(fnv1a_extend(FNV_OFFSET, key.as_bytes()), b"="),
            id.as_bytes(),
        );
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        for (j, q) in block.iter_mut().enumerate() {
            *q = if (h >> j) & 1 == 1 { 127 } else { -127 };
        }
    }
    out
}

fn pick(list: &'static [&'static str], name: &str) -> Option<&'static str> {
    list.get(usize::from(variant_index(list, name)?)).copied()
}

/// One event of the ledger stream, as plain data (matching `watt::ledger::Run`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RunRecord {
    pub entity: String,
    pub model: String,
    pub ts_ms: i64,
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
    pub arch: &'static str,
    pub mode: &'static str,
    pub hardware: &'static str,
    pub moe_experts: Option<u32>,
    pub attn_every: Option<u32>,
    pub heuristic_p_beat: Option<f64>,
    pub heuristic_p_beats: Option<f64>,
    pub heuristic_elo_gain: Option<f64>,
    pub propensity: Option<f64>,
    pub margin: Option<f64>,
    pub heuristic_margin: Option<f64>,
    pub epoch: Option<u32>,
    pub train_loss: Option<f64>,
    pub val_metric: Option<f64>,
    pub wall_ms: Option<f64>,
    pub dataset_span_ms: Option<i64>,
    pub sim: bool,
    pub node: Option<String>,
    pub device: Option<String>,
    pub spec_version: Option<String>,
    pub trainer_build: Option<String>,
    pub simulator: Option<String>,
    pub arch_name: Option<String>,
    pub distill: Option<bool>,
    pub act_teacher: Option<bool>,
    pub pick_propensities: Option<Vec<f64>>,
    pub candidate_draw: Option<Arc<[(f64, ConfigFeatures)]>>,
}

impl RunRecord {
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

    #[must_use]
    pub fn context_embedding(&self) -> Vec<i8> {
        context_embedding(self.context())
    }

    pub fn set_context(&mut self, other: &Self) {
        self.dataset_span_ms = other.dataset_span_ms;
        self.node.clone_from(&other.node);
        self.device.clone_from(&other.device);
        self.spec_version.clone_from(&other.spec_version);
        self.trainer_build.clone_from(&other.trainer_build);
        self.simulator.clone_from(&other.simulator);
    }

    #[must_use]
    pub fn features(&self) -> ConfigFeatures {
        let mode = if self.arch_name.is_none() && self.distill.is_none() && self.hidden.is_none() {
            ""
        } else {
            self.mode
        };
        let mut f = ConfigFeatures::unknown(mode, None);
        (f.hidden, f.layers, f.lr, f.epochs) = (self.hidden, self.layers, self.lr, self.epochs);
        (f.moe_experts, f.attn_every, f.sim) = (self.moe_experts, self.attn_every, self.sim);
        (f.arch, f.distill, f.act_teacher) =
            (self.arch_name.clone(), self.distill, self.act_teacher);
        f
    }

    /// `pick_<knob>` choice fields of `schema` with this record's bins.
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

    /// Chooser probability of this run's `pick_<knob>` choice among `variants`.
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

    /// `pick_<knob>_p` propensity fields of `schema`.
    #[must_use]
    pub fn pick_propensity_values<'s>(&self, schema: &'s EventSchema) -> Vec<(&'s str, Value<'s>)> {
        pick_fields(schema)
            .filter_map(|(choice, knob)| {
                let name = format!("{}_p", choice.name);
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

    /// `RunStarted` record of config `f` for `model` at `ts_ms`.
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

    /// Record as it reaches model input fields: clears raw config knobs on [`RUN_PROPOSED`].
    #[must_use]
    pub fn input(&self) -> Cow<'_, Self> {
        if self.kind != RUN_PROPOSED {
            return Cow::Borrowed(self);
        }
        let mut r = self.clone();
        (r.hidden, r.layers, r.lr, r.epochs) = (None, None, None, None);
        (r.moe_experts, r.attn_every, r.gpu_minutes) = (None, None, None);
        (r.arch, r.sim) = (OTHER, false);
        Cow::Owned(r)
    }

    /// [`RUN_PROPOSED`] record for `started` (clears heuristic predictions for the chosen config).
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

    /// Field values by name in `watt::ledger::Run` field order.
    #[must_use]
    pub fn values(&self) -> [(&'static str, Value<'static>); 26] {
        let input = self.input();
        let s: &Self = &input;
        let n = |x: Option<f64>| x.map_or(Value::Missing, Value::Number);
        let u = |x: Option<u32>| n(x.map(f64::from));
        [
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

    /// Encode this record as a [`DynEvent`] matching `watt::ledger::Run`.
    ///
    /// # Errors
    /// If `schema` does not match the ledger stream.
    pub fn event(&self, schema: &EventSchema) -> Result<DynEvent, String> {
        self.event_with(schema, true)
    }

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

fn unrecorded(c: &ConfigFeatures, knob: &str) -> bool {
    KNOBS
        .iter()
        .position(|k| *k == knob)
        .is_some_and(|i| i >= LOGGED_KNOBS)
        && knob_value(c, knob).is_none()
}

fn pick_fields(schema: &EventSchema) -> impl Iterator<Item = (&FieldSpec, &str)> {
    schema.fields.iter().filter_map(|f| {
        let knob = f.name.strip_prefix(PICK_PREFIX)?;
        (f.ty == FieldType::Category).then_some((f, knob))
    })
}

/// Decode a bin variant's numeric value (`Off`=0, `On`=1, `<letters><digits>[e<k>]`=`m*10^-k`).
#[must_use]
pub fn choice_value(name: &str) -> Option<f64> {
    match name {
        "Off" => return Some(0.0),
        "On" => return Some(1.0),
        _ => {}
    }
    let digits = name.trim_start_matches(|c: char| c.is_ascii_alphabetic());
    let (m, k) = digits.split_once('e').unwrap_or((digits, "0"));
    Some(f64::from(m.parse::<u32>().ok()?) * 10f64.powi(-k.parse::<i32>().ok()?))
}

fn knob_value<'a>(f: &'a ConfigFeatures, knob: &str) -> Option<Result<&'a str, f64>> {
    if f.mode.is_empty() {
        return None;
    }
    let n = |x: Option<u32>| x.map(|v| Err(f64::from(v)));
    let b = |x: bool| Err(if x { 1.0 } else { 0.0 });
    match knob {
        "arch" => f.arch.as_deref().map(Ok),
        "hidden" => n(f.hidden),
        "layers" => n(f.layers),
        "epochs" => n(f.epochs),
        "lr" => f.lr.map(Err),
        "moe_experts" => Some(Err(f.moe_experts.map_or(0.0, f64::from))),
        "attn_every" => Some(Err(f.attn_every.map_or(0.0, f64::from))),
        "distill" => f.distill.map(b),
        "sim" => Some(b(f.sim)),
        "act_teacher" => f.act_teacher.map(b),
        _ => None,
    }
}

/// Nearest bin index in `variants` for `f`'s `knob` (exact name for arch, log-nearest for >0).
#[must_use]
pub fn bin_knob<S: AsRef<str>>(variants: &[S], f: &ConfigFeatures, knob: &str) -> Option<usize> {
    let vals = || {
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
        Err(x) if x <= 0.0 => vals().find(|(_, v)| *v == 0.0).map(|(i, _)| i),
        Err(x) => vals()
            .filter(|(_, v)| *v > 0.0)
            .map(|(i, v)| (i, (v.ln() - x.ln()).abs()))
            .fold(None, |best: Option<(usize, f64)>, c| match best {
                Some(b) if b.1 <= c.1 => Some(b),
                _ => Some(c),
            })
            .map(|(i, _)| i),
    }
}

/// Write `choice` for `knob` into `f` (inverse of [`bin_knob`]).
pub fn set_knob(f: &mut ConfigFeatures, knob: &str, choice: &str) -> bool {
    if knob == "arch" {
        f.arch = Some(choice.to_ascii_lowercase());
        return true;
    }
    let Some(v) = choice_value(choice) else {
        return false;
    };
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

/// Sample a factored act factor-by-factor, collapsing equivalent effective choices and summing
/// their probability mass.
pub fn sample_factored_from<D: AsRef<[f64]>>(
    dists: &[D],
    rng: &mut Rng,
    mut effective: impl FnMut(usize, usize, &[usize]) -> usize,
) -> FactoredDraw {
    let (mut picked, mut propensities, mut joint) = (
        Vec::with_capacity(dists.len()),
        Vec::with_capacity(dists.len()),
        1.0,
    );
    for (j, d) in dists.iter().enumerate() {
        let d = d.as_ref();
        if d.is_empty() {
            picked.push(0);
            propensities.push(1.0);
            continue;
        }
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let total: f64 = d.iter().sum();
        let target = u * total;
        let mut acc = 0.0;
        let raw = d
            .iter()
            .enumerate()
            .find_map(|(c, &p)| {
                acc += p;
                (p > 0.0 && acc > target).then_some(c)
            })
            .or_else(|| d.iter().rposition(|&p| p > 0.0))
            .unwrap_or(0);
        let eff = effective(j, raw, &picked);
        let classes: Vec<usize> = (0..d.len()).map(|c| effective(j, c, &picked)).collect();
        let pf = if classes.iter().all(|&c| c == eff) {
            1.0
        } else {
            let hit: f64 = d
                .iter()
                .zip(&classes)
                .filter_map(|(&p, &c)| (c == eff).then_some(p))
                .sum();
            hit / total
        };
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

#[derive(Debug, Clone, PartialEq)]
pub struct FactoredDraw {
    pub choices: Vec<usize>,
    pub propensity: f64,
    pub propensities: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Proposal {
    pub features: ConfigFeatures,
    pub propensity: f64,
    pub propensities: Vec<f64>,
}

struct HeuristicFit<'h> {
    sim: Similarity<'h>,
    margins: &'h HashMap<String, f64>,
    priors: [Prior; 2],
}

impl<'h> HeuristicFit<'h> {
    fn new(
        history: &'h [ExperimentOutcome],
        margins: &'h HashMap<String, f64>,
        sums: &mut LooSums,
    ) -> Self {
        let sim = Similarity::new(history);
        let l0 = |h: &ExperimentOutcome| {
            Some(f64::from(u8::from(
                margins.get(&h.run_id).is_some_and(|m| *m > 0.0),
            )))
        };
        let l1 = |h: &ExperimentOutcome| Some(margins.get(&h.run_id).copied().unwrap_or(0.0));
        let labels: [LabelPrior<'_>; 2] = [(Prior::UNIFORM, &l0), (Prior::vague(0.0), &l1)];
        let p = sim.fit_priors_from(&labels, sums);
        Self {
            sim,
            margins,
            priors: [p[0], p[1]],
        }
    }

    fn fill(&self, f: &ConfigFeatures, r: &mut RunRecord) {
        let ok = |v: f64| Some(v).filter(|v| v.is_finite());
        let p_beats = self
            .sim
            .expected_label(f, self.priors[0], |h| {
                f64::from(u8::from(
                    self.margins.get(&h.run_id).is_some_and(|m| *m > 0.0),
                ))
            })
            .0;
        let margin = self
            .sim
            .expected_label(f, self.priors[1], |h| {
                self.margins.get(&h.run_id).copied().unwrap_or(0.0)
            })
            .0;
        r.heuristic_p_beats = ok(p_beats);
        r.heuristic_margin = ok(margin);
    }
}

fn margin(r: &LedgerRun<'_>) -> Option<f64> {
    r.gain
        .filter(|g| r.row.verdict != Some(Verdict::Failed) && g.is_finite() && *g != 0.0)
}

fn job_margins(runs: &[LedgerRun<'_>]) -> HashMap<String, f64> {
    let mut jobs: HashMap<String, f64> = HashMap::with_capacity(runs.len());
    for r in runs {
        let (Some(gain), key) = (margin(r), run_key(r.row)) else {
            continue;
        };
        if !key.is_empty() {
            jobs.entry(key)
                .and_modify(|m| *m = m.min(gain))
                .or_insert(gain);
        }
    }
    jobs
}

fn row_kind(row: &LedgerRow) -> &'static str {
    match row.verdict {
        Some(Verdict::Failed) => "RunFailed",
        v => v
            .and_then(|v| pick(KINDS, v.as_str()))
            .unwrap_or("Evaluated"),
    }
}

/// Ledger rows (any order) as causal run records in stream order.
#[must_use]
pub fn records(rows: &[LedgerRow]) -> Vec<RunRecord> {
    records_of(rows, None).0
}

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

fn candidate_draw(row: &LedgerRow, f: &ConfigFeatures) -> Option<Arc<[(f64, ConfigFeatures)]>> {
    use watt_train_schema::field::WireObject;
    use watt_train_schema::json::{parse, Value};
    let p = row.propensity.filter(|p| p.is_finite() && *p > 0.0)?;
    let Value::Arr(items) = parse(row.candidate_set.as_deref()?).ok()? else {
        return None;
    };
    let (mut draw, mut own) = (Vec::with_capacity(items.len()), false);
    for it in &items {
        let Value::Obj(kv) = it else { continue };
        let get = |k: &str| kv.iter().find(|(n, _)| n == k).map(|(_, v)| v);
        let Some(q) = get("propensity").and_then(|v| match v {
            Value::Num(n) => n.parse::<f64>().ok().filter(|q| q.is_finite() && *q > 0.0),
            _ => None,
        }) else {
            continue;
        };
        let Some(c) = get("features").and_then(|v| ConfigFeatures::from_json_value(v).ok()) else {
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

fn job_of(row: &LedgerRow) -> (String, Option<&str>) {
    let key = run_key(row);
    match row.candidate.as_deref() {
        Some(c) if key.len() > c.len() => (key[..key.len() - c.len() - 1].to_string(), Some(c)),
        _ => (key, None),
    }
}

fn records_of(
    rows: &[LedgerRow],
    model: Option<&str>,
) -> (Vec<RunRecord>, Vec<ExperimentOutcome>, HashMap<String, f64>) {
    let mut all = rows.to_vec();
    all.sort_by_key(|r| r.ts_ms);
    let parsed: Vec<Option<ConfigFeatures>> = all.iter().map(row_features).collect();
    let (base, stride) = (all.as_ptr() as usize, std::mem::size_of::<LedgerRow>());
    let features_of = |r: &LedgerRow| {
        let off = (std::ptr::from_ref(r) as usize).checked_sub(base)?;
        (off % stride == 0)
            .then(|| parsed.get(off / stride).cloned().flatten())
            .flatten()
    };
    let runs = ledger_runs(&all);
    let margins = job_margins(&runs);
    let (mut run_rows, mut jobs): (Vec<Vec<usize>>, Vec<Vec<usize>>) = (Vec::new(), Vec::new());
    let mut run_idx: HashMap<(&str, String), usize> = HashMap::with_capacity(runs.len());
    let mut job_idx: HashMap<(&str, String), usize> = HashMap::with_capacity(runs.len());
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
        match run_idx.entry((r.model.as_str(), key)) {
            Entry::Occupied(e) => run_rows[*e.get()].push(i),
            Entry::Vacant(e) => {
                let run = *e.insert(run_rows.len());
                run_rows.push(vec![i]);
                match job_idx.entry((r.model.as_str(), job_of(r.row).0)) {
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
    let mut cursor: HashMap<&str, i64> = HashMap::new();
    let mut history = (0usize, outcomes_from_rows(&[]), HashMap::new());
    let mut completions = Vec::new();
    let mut sums = LooSums::default();
    for job in &jobs {
        let head = &runs[run_rows[job[0]][0]];
        let job_ts = head.row.ts_ms;
        let before = all.partition_point(|x| x.ts_ms < job_ts);
        if before != history.0 {
            let judged = runs.partition_point(|r| r.row.ts_ms < job_ts);
            history = (
                before,
                outcomes_from_rows_with(&all[..before], features_of),
                job_margins(&runs[..judged]),
            );
        }
        let job_key = job_of(head.row).0;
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
        let fit = HeuristicFit::new(hist, &history.2, &mut sums);
        let start_ts =
            (job_ts - 1).max(cursor.get(head.model.as_str()).copied().unwrap_or(i64::MIN));
        let mut end_ts = start_ts;
        completions.clear();
        for &run in job {
            let rr = &run_rows[run];
            let (first, last) = (&runs[rr[0]], &runs[rr[rr.len() - 1]]);
            let lead = rr
                .iter()
                .map(|&i| &runs[i])
                .find(|r| !r.features.mode.is_empty())
                .unwrap_or(first);
            let label = lead
                .features
                .mode
                .is_empty()
                .then(|| ConfigFeatures::from_arch_label(lead.row.arch.as_deref()?, lead.row.rows))
                .flatten();
            let rows_of = || rr.iter().map(|&i| runs[i].row);
            let curve = curve_of(rows_of());
            let n = curve.len() as i64;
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
            fit.fill(label.as_ref().unwrap_or(&lead.features), &mut started);
            let decider = rows_of()
                .min_by_key(|r| {
                    JOB_KINDS
                        .iter()
                        .position(|k| *k == row_kind(r))
                        .unwrap_or(JOB_KINDS.len())
                })
                .unwrap_or(first.row);
            let kind = row_kind(decider);
            let elo_delta =
                (kind == "Promoted").then(|| rr.iter().map(|&i| runs[i].elo_gain).sum::<f64>());
            let key = run_key(first.row);
            let job_m = if key.is_empty() {
                margin(first)
            } else {
                margins.get(&key).copied()
            };
            let done = RunRecord {
                ts_ms: done_ts,
                kind,
                elo_delta,
                elo_per_gpu_min: elo_delta.map(|g| g / gpu_minutes.unwrap_or(1.0).max(1.0)),
                score: decider.score,
                margin: job_m,
                ..started.clone()
            };
            completions.extend(
                curve
                    .iter()
                    .zip(epoch_times(&curve, start_ts, done_ts))
                    .map(|(p, ts_ms)| RunRecord {
                        ts_ms,
                        kind: EPOCH_END,
                        epoch: Some(p.epoch),
                        train_loss: Some(p.train_loss).filter(|v| v.is_finite()),
                        val_metric: p.val_metric.filter(|v| v.is_finite()),
                        wall_ms: p.wall_secs.map(|w| w * 1e3).filter(|v| v.is_finite()),
                        ..started.clone()
                    }),
            );
            let beat = job_m.is_some_and(|m| m > 0.0).then(|| RunRecord {
                kind: "Beat",
                elo_delta: None,
                elo_per_gpu_min: None,
                margin: None,
                ..done.clone()
            });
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
            out.push(RunRecord::proposed(&started));
            out.push(started);
        }
        completions.sort_by_key(|r| r.ts_ms);
        out.append(&mut completions);
        cursor.insert(head.model.as_str(), end_ts);
    }
    (out, outcomes_from_rows_with(&all, features_of), margins)
}

fn curve_of<'a>(mut rows: impl Iterator<Item = &'a LedgerRow>) -> Vec<CurvePoint> {
    let Some(row) = rows.find(|r| !r.curve.is_empty()) else {
        return Vec::new();
    };
    let mut points = row.curve.clone();
    points.dedup_by_key(|p| p.epoch);
    thin_curve(&points)
}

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
            prev = (start + (share * span).round() as i64)
                .max(prev + 1)
                .min(done - (n - i) as i64);
            prev
        })
        .collect()
}

/// Score candidate configs for `model` by replaying its ledger history on a fresh `Mind`.
///
/// # Errors
/// If the champion fails to load or the spec schema does not match the ledger stream.
pub fn meta_scores(
    spec: &ProjectSpec,
    _champion_spec: &ProjectSpec,
    champion: &[u8],
    ledger: &[LedgerRow],
    model: &str,
    candidates: &[ConfigFeatures],
) -> Result<Vec<f64>, String> {
    Shadow::new(spec, champion, ledger, model)?.scores(candidates)
}

/// [`meta_scores`] as a reusable planner ranker closure.
///
/// # Errors
/// As [`meta_scores`].
pub fn ranker<'a>(
    spec: &'a ProjectSpec,
    _champion_spec: &'a ProjectSpec,
    champion: &'a [u8],
    ledger: &[LedgerRow],
    model: &str,
) -> Result<impl Fn(&[ConfigFeatures]) -> Vec<f64> + 'a, String> {
    let shadow = Shadow::new(spec, champion, ledger, model)?;
    Ok(move |c: &[ConfigFeatures]| shadow.scores(c).unwrap_or_else(|_| vec![f64::NAN; c.len()]))
}

/// Factored config proposer sampling from the Meta champion's act head policy.
pub struct Proposer<'a> {
    act_def: &'a ActDef,
    base: &'a TrainJobSpec,
    start: ConfigFeatures,
    dists: Vec<Vec<f64>>,
    available: Available,
    classes: Mutex<HashMap<Vec<usize>, Arc<[usize]>>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProposeError {
    Replay(String),
    NoFactoredAct,
    NoActHead(String),
    NoHistory,
    Decision(String),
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
    /// Replay `ledger` and extract per-factor distributions for `model`'s next decision.
    ///
    /// # Errors
    /// [`ProposeError`] if the champion or history cannot produce a proposal.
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
        let shadow = Shadow::new(spec, champion, ledger, model).map_err(E::Replay)?;
        let act_def = champion_spec
            .acts
            .iter()
            .find(|a| !a.factors.is_empty())
            .ok_or(E::NoFactoredAct)?;
        let (last, last_ts) = shadow.last.as_ref().ok_or(E::NoHistory)?;
        let act = shadow
            .mind
            .act(&act_def.name)
            .ok_or_else(|| E::NoActHead(act_def.name.clone()))?;
        let start = features_from_job(base, last.n_records);
        let r = RunRecord::proposed(&next_run(last, last_ts + 1, &start));
        let ev = r.event_with(&spec.events, false).map_err(E::Decision)?;
        shadow
            .mind
            .observe(&ev)
            .map_err(|e| E::Decision(e.to_string()))?;
        let mut out = vec![f32::NAN; act_def.width()];
        let n = shadow
            .mind
            .logits(act, last.entity.entity_id(), &mut out)
            .ok_or(E::NoOutput)?;
        let dists = factor_dists(&act_def.factors, &out[..n.min(out.len())])?;
        Ok(Self {
            act_def,
            base,
            start,
            dists,
            available,
            classes: Mutex::new(HashMap::new()),
        })
    }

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

    fn classes(&self, picked: &[usize]) -> Arc<[usize]> {
        if let Some(c) = self
            .classes
            .lock()
            .ok()
            .and_then(|m| m.get(picked).cloned())
        {
            return c;
        }
        let j = picked.len();
        let configs: Vec<_> = (0..self.act_def.factors[j].choices.len())
            .map(|c| self.decode(picked, j, c))
            .collect();
        let first: Arc<[usize]> = configs
            .iter()
            .map(|x| configs.iter().position(|y| y == x).unwrap_or(0))
            .collect();
        if let Ok(mut m) = self.classes.lock() {
            m.insert(picked.to_vec(), first.clone());
        }
        first
    }

    pub(crate) fn job(&self, f: &ConfigFeatures) -> TrainJobSpec {
        job_from_features(self.base, f, self.available)
    }

    /// Sample one proposal factor-by-factor from the champion's policy.
    pub fn draw(&self, rng: &mut Rng) -> Proposal {
        let draw = sample_factored_from(&self.dists, rng, |j, c, picked| {
            debug_assert_eq!(picked.len(), j);
            self.classes(picked).get(c).copied().unwrap_or(c)
        });
        let features = match draw.choices.len() {
            0 => self.start.clone(),
            n => self.decode(&draw.choices, n - 1, draw.choices[n - 1]),
        };
        let propensities = KNOBS
            .iter()
            .map(|&knob| {
                self.act_def
                    .factors
                    .iter()
                    .position(|f| f.field.strip_prefix(PICK_PREFIX) == Some(knob))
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

fn factor_dists(factors: &[FactorDef], logits: &[f32]) -> Result<Vec<Vec<f64>>, ProposeError> {
    let mut at = 0usize;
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

pub(crate) fn same_config(a: &ConfigFeatures, b: &ConfigFeatures) -> bool {
    let strip = |f: &ConfigFeatures| ConfigFeatures {
        n_records: None,
        ..f.clone()
    };
    strip(a) == strip(b)
}

fn next_run(last: &RunRecord, ts_ms: i64, c: &ConfigFeatures) -> RunRecord {
    let mut r = RunRecord::started(&last.model, ts_ms, c);
    r.entity.clone_from(&last.entity);
    r.hardware = last.hardware;
    r.set_context(last);
    r
}

struct Shadow<'a> {
    spec: &'a ProjectSpec,
    mind: Mind,
    last: Option<(RunRecord, i64)>,
    outcomes: Vec<ExperimentOutcome>,
    margins: HashMap<String, f64>,
}

impl<'a> Shadow<'a> {
    fn new(
        spec: &'a ProjectSpec,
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
        let mind =
            Mind::new(spec, champion, (ids.len() + 1) * SHARDS).map_err(|e| e.to_string())?;
        for e in &history {
            let _ = mind.observe(e);
        }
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
        let fit = HeuristicFit::new(&self.outcomes, &self.margins, &mut LooSums::default());
        let events: Vec<Option<DynEvent>> = candidates
            .iter()
            .enumerate()
            .map(|(k, c)| {
                let mut r = next_run(last, last_ts + 1, c);
                r.gpu_minutes = scored
                    .iter()
                    .find(|s| s.index == k as u64)
                    .map(|s| s.gpu_minutes);
                fit.fill(c, &mut r);
                r.event(&self.spec.events).ok()
            })
            .collect();
        let ok: Vec<bool> = events.iter().map(Option::is_some).collect();
        let flat: Vec<DynEvent> = events.into_iter().flatten().collect();
        let mut out = vec![f32::NAN; flat.len()];
        if self
            .mind
            .score_candidates(last.entity.entity_id(), &flat, head, &mut out)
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
impl<'a> Proposer<'a> {
    pub(crate) fn for_test(
        act_def: &'a ActDef,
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
            classes: Mutex::new(HashMap::new()),
        }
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
        let dists: Vec<Vec<f64>> =
            vec![vec![0.4 / 3.0, 0.6 + 0.4 / 3.0, 0.4 / 3.0], vec![0.8, 0.2]];
        let eff =
            |j: usize, c: usize, picked: &[usize]| if j == 1 && picked[0] == 2 { 0 } else { c };
        let mut rng = Rng::from_seed(3);
        let n = 200_000;
        let mut seen: HashMap<Vec<usize>, (usize, f64)> = HashMap::new();
        for _ in 0..n {
            let d = sample_factored_from(&dists, &mut rng, eff);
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
}
