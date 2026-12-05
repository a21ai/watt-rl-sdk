//! Meta-optimizer over the Watt ledger: predicts, for candidate training configs, the
//! probability of beating the champion and the expected chained-Elo gain per GPU-minute, and
//! ranks them. It replaces hand "lever lists". The function is pure: Mission Control runs it
//! server-side over stored events, and the SDK can run it locally.
//!
//! - Inputs: [`ConfigFeatures`] from `RunEvent.config` (the canonical `TrainJobSpec`, see
//!   [`features_from_job`]); outcomes from finished `RunEvent`s joined with `PromotionEvent`s
//!   on `run_id` ([`outcomes_from_events`]).
//! - Model (baseline): a Gaussian kernel over normalized config features, within the same
//!   training mode, gives each past experiment a weight. Then:
//!   - `P(beat)`, `E[gain | beat]` (over past wins) and GPU minutes are kernel-weighted means
//!     shrunk toward an empirical-Bayes prior fitted on the ledger itself ([`fit_prior`]);
//!
//!   `score = P(beat) · E[gain | beat] / max(GPU minutes, 1)`.

use crate::control::{
    DatasetEvent, LedgerRow, PromotionEvent, PromotionOutcome, RunEvent, RunPhase,
};
use crate::field::wire_object;
use crate::TrainJobSpec;

wire_object! {
    /// Numeric/categorical description of one training config.
    #[derive(Default)]
    pub struct ConfigFeatures ("meta.features") {
        mode: String,
        arch: Option<String>,
        hidden: Option<u32>,
        layers: Option<u32>,
        lr: Option<f64>,
        batch_size: Option<u32>,
        epochs: Option<u32>,
        loops: Option<u8>,
        moe_experts: Option<u32>,
        attn_every: Option<u32>,
        seq_len: Option<u32>,
        event_tokens: bool,
        /// PonderNet halting + VoD head (DeltaNet).
        halting: bool,
        /// Training records (dataset size), when known.
        n_records: Option<u64>,
        /// Simulator training (`wt02.sim`, `--sim`): PPO on the act heads against the spec's
        /// published cartridge after the supervised pass (Meta's `pick_sim` knob).
        sim: bool,
        /// A `wt02` job distilled from a teacher checkpoint (`distill_from` set); `None` for
        /// other modes or when unknown. [`apply_features`]: `Some(false)` clears the job's
        /// teacher, `Some(true)` keeps it (a teacher is never invented). Appended last and
        /// omitted when `None`.
        distill: Option<bool>,
        /// A `wt02` job trained with the act teacher (imitating the logged policy:
        /// `wt02.no_act_teacher` off); `None` for other modes or when unknown. Appended last and
        /// omitted when `None`.
        act_teacher: Option<bool>,
    }
}

wire_object! {
    /// One past experiment.
    pub struct ExperimentOutcome ("meta.outcome") {
        run_id: String,
        features: ConfigFeatures,
        /// The run produced a promoted generation.
        beat: bool,
        /// Chained project Elo gained by the promotion (0 when not promoted).
        elo_delta: f64,
        gpu_minutes: f64,
    }
}

wire_object! {
    /// A ranked candidate.
    pub struct CandidateScore ("meta.score") {
        /// Index into the candidates slice.
        index: u64,
        p_beat: f64,
        expected_elo_gain: f64,
        gpu_minutes: f64,
        /// `p_beat · expected_elo_gain / max(gpu_minutes, 1)`.
        score: f64,
        /// Effective number of similar past experiments (`Σ w`).
        evidence: f64,
        /// The fitted prior's weight of `p_beat` ([`fit_prior`]), so `p_beat`'s posterior is
        /// `Beta(p·n, (1 - p)·n)` with `n` = it plus `evidence`. Appended last.
        prior_weight: Option<f64>,
    }
}

impl ConfigFeatures {
    /// Only the mode (and dataset size) known: every knob absent.
    #[must_use]
    pub fn unknown(mode: &str, n_records: Option<u64>) -> Self {
        Self {
            mode: mode.to_string(),
            n_records,
            ..Self::default()
        }
    }

    /// Features from a ledger `arch` label, the backfilled history's only config record:
    /// `mingru-h384-l2-loops2-dt-ppo-obs204`, `deltanet-h256-l2-dh4`, or `wrl6_multihead (..,
    /// MinGRU H=128 L=2)`. Tokens: the arch (`wrl6_*` is the MinGRU runtime), `h<hidden>`,
    /// `l<layers>`, `loops<n>`, `e<epochs>`, `lr<rate>`, `moe<experts>`, `attn<every>`,
    /// `seq<len>`, `ppo` (mode `ppo_cabi`); `H=`/`L=` inside the parentheses; anything else
    /// (`dt`, `obs204`, `dh6`: derived or not a knob) is skipped. `None` without an arch.
    #[must_use]
    pub fn from_arch_label(label: &str, n_records: Option<u64>) -> Option<Self> {
        let (base, note) = label.split_once(" (").unwrap_or((label, ""));
        let mut parts = base.trim().split('-');
        // An arch name, not a knob like `h384`: at least two letters before any digit.
        let arch = parts
            .next()
            .filter(|a| a.chars().take_while(char::is_ascii_alphabetic).count() >= 2)?;
        let mut f = Self::unknown("wt02", n_records);
        f.arch = Some(
            if arch.starts_with("wrl6") {
                "mingru"
            } else {
                arch
            }
            .to_string(),
        );
        let mut set = |k: &str, v: &str| {
            let n = || v.parse::<u32>().ok();
            match k {
                "h" | "H=" => f.hidden = n(),
                "l" | "L=" => f.layers = n(),
                "loops" => f.loops = v.parse().ok(),
                "e" | "epochs" => f.epochs = n(),
                "lr" => f.lr = v.parse().ok(),
                "moe" => f.moe_experts = n(),
                "attn" => f.attn_every = n(),
                "seq" => f.seq_len = n(),
                "ppo" => f.mode = "ppo_cabi".to_string(),
                _ => {}
            }
        };
        for p in parts.chain(note.split([' ', ',', ')'])) {
            let split = p
                .find(|c: char| c.is_ascii_digit() || c == '.')
                .unwrap_or(p.len());
            let (k, v) = p.split_at(split);
            set(k, v);
        }
        Some(f)
    }
}

/// Features of a train job (`n_records` from the dataset manifest when known).
#[must_use]
pub fn features_from_job(job: &TrainJobSpec, n_records: Option<u64>) -> ConfigFeatures {
    let mut f = ConfigFeatures::unknown(job.mode.as_str(), n_records);
    if let Some(c) = &job.wt02 {
        f.arch.clone_from(&c.arch);
        f.hidden = c.hidden;
        f.layers = c.layers;
        f.lr = c.lr.map(f64::from);
        f.batch_size = c.batch_size;
        f.epochs = c.epochs;
        f.loops = c.loops;
        f.moe_experts = c.moe_experts;
        f.attn_every = c.attn_every;
        f.seq_len = c.seq_len;
        f.event_tokens = c.event_tokens;
        f.halting = c.halting.is_some();
        f.sim = c.sim == Some(true);
        f.distill = Some(c.distill_from.is_some());
        f.act_teacher = Some(!c.no_act_teacher);
    } else if let Some(c) = &job.ppo_cabi {
        f.arch.clone_from(&c.arch);
        f.hidden = c.hidden;
        f.layers = c.layers;
        f.lr = c.lr.map(f64::from);
        f.loops = c.loops;
        f.moe_experts = c.moe_experts;
        f.attn_every = c.attn_every;
        f.event_tokens = c.event_tokens;
    } else if let Some(c) = &job.lora_sft {
        f.lr = c.lr.map(f64::from);
        f.epochs = c.epochs;
    } else if let Some(c) = &job.grpo {
        f.lr = c.lr.map(f64::from);
        f.epochs = c.epochs;
    }
    f
}

/// One experiment row of the Watt ledger, flattened for meta-learning ([`ledger_runs`]).
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerRun<'a> {
    pub row: &'a LedgerRow,
    /// `<project>/<model>`.
    pub model: String,
    /// From the row's `job_spec` (`n_records` = labelled lockbox `rows`);
    /// [`ConfigFeatures::unknown`] with an empty mode when the row has no parseable job.
    pub features: ConfigFeatures,
    /// The lockbox margin over the re-scored incumbent (else `baseline`) in Elo points on the
    /// row's own anchor ([`crate::view::intelligence_elo`]), positive = better. Elo, not raw
    /// score: heads score in their own units (an AUC near 0.6, a summed act value in the
    /// hundreds), and a label mixing them is dominated by the largest unit (#64).
    pub gain: Option<f64>,
    /// Elo gained by this row ([`crate::view::promotion_lifts`], the units of
    /// [`outcomes_from_rows`] and the heuristic's `expected_elo_gain`): a live promotion's chain
    /// lift in the project view's fold, else 0.
    pub elo_gain: f64,
}

/// Experiment rows (any order) as [`LedgerRun`]s in time order; rebaselines and corrections
/// are skipped.
#[must_use]
pub fn ledger_runs(rows: &[LedgerRow]) -> Vec<LedgerRun<'_>> {
    crate::view::promotion_lifts(rows)
        .into_iter()
        .map(|(row, _, elo_gain)| {
            let model = format!("{}/{}", row.project, row.model);
            let features = row
                .job_spec
                .as_deref()
                .and_then(|j| TrainJobSpec::from_json(j).ok())
                .map(|j| features_from_job(&j, row.rows));
            let features = features.unwrap_or_else(|| ConfigFeatures::unknown("", row.rows));
            let gain = row
                .score
                .zip(row.incumbent_score.or(row.baseline))
                .map(|(s, b)| crate::view::row_elo(s, row) - crate::view::row_elo(b, row));
            LedgerRun {
                row,
                model,
                features,
                gain,
                elo_gain,
            }
        })
        .collect()
}

/// Join finished train runs (with a parseable `config`) to promotions by `run_id`. The Elo
/// delta of a promotion is its `project_elo` minus the previous promotion's for the same
/// model (promotions in time order). GPU minutes come from `duration_secs`.
#[must_use]
pub fn outcomes_from_events(
    runs: &[RunEvent],
    promotions: &[PromotionEvent],
) -> Vec<ExperimentOutcome> {
    let mut proms: Vec<&PromotionEvent> = promotions.iter().collect();
    proms.sort_by_key(|p| p.ts_ms);
    let mut deltas: Vec<(&str, bool, f64)> = Vec::with_capacity(proms.len());
    let mut last_elo: Vec<(String, f64)> = Vec::new();
    for p in proms {
        let key = format!("{}/{}", p.project, p.model);
        let promoted = p.outcome == PromotionOutcome::Promoted;
        let prev = last_elo.iter().find(|(k, _)| *k == key).map(|(_, e)| *e);
        let delta = if promoted {
            prev.map_or(0.0, |e| p.project_elo - e)
        } else {
            0.0
        };
        if promoted {
            match last_elo.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = p.project_elo,
                None => last_elo.push((key, p.project_elo)),
            }
        }
        deltas.push((p.run_id.as_str(), promoted, delta));
    }
    runs.iter()
        .filter(|r| r.kind == "train" && r.phase == RunPhase::Finished)
        .filter_map(|r| {
            let job = TrainJobSpec::from_json(r.config.as_deref()?).ok()?;
            let (beat, elo_delta) = deltas
                .iter()
                .find(|(id, _, _)| *id == r.run_id)
                .map_or((false, 0.0), |(_, b, d)| (*b, *d));
            Some(ExperimentOutcome {
                run_id: r.run_id.clone(),
                features: features_from_job(&job, None),
                beat,
                elo_delta,
                gpu_minutes: r.duration_secs.map_or(0.0, |s| s as f64 / 60.0),
            })
        })
        .collect()
}

/// [`ExperimentOutcome`]s from Mission Control's own ledger rows (experiment rows with a
/// `job_spec`), one per job: `beat` when any of the job's rows is a live (uncorrected)
/// promotion, `elo_delta` the sum over those rows of their chain lifts
/// ([`crate::view::promotion_lifts`]), `gpu_minutes` from the rows.
/// Rows without a parseable `job_spec` are skipped. Order: the job's first row in time.
#[must_use]
pub fn outcomes_from_rows(rows: &[LedgerRow]) -> Vec<ExperimentOutcome> {
    outcomes_from_rows_with(rows, row_features)
}

/// The config a ledger row trained ([`outcomes_from_rows`]'): its job when recorded, else the
/// arch label backfilled rows carry (`mingru-h384-l3-loops2`).
#[must_use]
pub fn row_features(r: &LedgerRow) -> Option<ConfigFeatures> {
    r.job_spec
        .as_deref()
        .and_then(|j| TrainJobSpec::from_json(j).ok())
        .map(|job| features_from_job(&job, r.rows))
        .or_else(|| ConfigFeatures::from_arch_label(r.arch.as_deref()?, r.rows))
}

/// [`outcomes_from_rows`] with each row's config from `features` (e.g. [`row_features`] parsed
/// once, for many prefixes of one ledger).
#[must_use]
pub fn outcomes_from_rows_with(
    rows: &[LedgerRow],
    features: impl Fn(&LedgerRow) -> Option<ConfigFeatures>,
) -> Vec<ExperimentOutcome> {
    let mut out: Vec<ExperimentOutcome> = Vec::new();
    let mut index: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (r, live, delta) in crate::view::promotion_lifts(rows) {
        let Some(features) = features(r) else {
            continue;
        };
        let id = crate::control::run_key(r);
        let gpu = r.gpu_minutes.unwrap_or(0.0);
        match index.get(&id) {
            Some(&i) => {
                let o = &mut out[i];
                o.beat |= live;
                o.elo_delta += delta;
                o.gpu_minutes = o.gpu_minutes.max(gpu);
            }
            None => {
                index.insert(id.clone(), out.len());
                out.push(ExperimentOutcome {
                    run_id: id,
                    features,
                    beat: live,
                    elo_delta: delta,
                    gpu_minutes: gpu,
                });
            }
        }
    }
    out
}

fn lg(v: Option<f64>) -> Option<f64> {
    v.filter(|x| *x > 0.0).map(f64::log2)
}

/// Normalized numeric vector (absent values are skipped in distances).
fn vector(f: &ConfigFeatures) -> [Option<f64>; 13] {
    [
        lg(f.hidden.map(f64::from)),
        f.layers.map(f64::from),
        f.lr.filter(|x| *x > 0.0).map(|x| x.log10() * 2.0),
        lg(f.batch_size.map(f64::from)),
        f.epochs.map(|e| f64::from(e) / 4.0),
        f.loops.map(f64::from),
        f.moe_experts.map(|m| f64::from(m) / 2.0),
        f.attn_every.map(|a| f64::from(a.min(1))),
        lg(f.seq_len.map(f64::from)),
        Some(if f.event_tokens { 2.0 } else { 0.0 }),
        f.n_records.filter(|n| *n > 0).map(|n| (n as f64).log10()),
        Some(if f.sim { 2.0 } else { 0.0 }),
        f.act_teacher.map(|t| if t { 2.0 } else { 0.0 }),
    ]
}

/// A config's kernel coordinates ([`vector`], mode, arch), computed once per config: the
/// O(n²) fits evaluate the kernel over pairs, never a config's logs per pair.
struct Point<'f> {
    mode: &'f str,
    arch: Option<&'f str>,
    v: [Option<f64>; 13],
}

impl<'f> Point<'f> {
    fn of(f: &'f ConfigFeatures) -> Self {
        Self {
            mode: &f.mode,
            arch: f.arch.as_deref(),
            v: vector(f),
        }
    }

    /// The config kernel.
    fn kernel(&self, b: &Point<'_>) -> f64 {
        if self.mode != b.mode {
            return 0.0;
        }
        let mut d2 = 0.0;
        for (x, y) in self.v.iter().zip(&b.v) {
            if let (Some(x), Some(y)) = (x, y) {
                d2 += (x - y) * (x - y);
            }
        }
        if self.arch.is_some() && b.arch.is_some() && self.arch != b.arch {
            d2 += 1.0;
        }
        (-d2 / 2.0).exp()
    }
}

/// A history with its configs' kernel coordinates, computed once: every fit and estimate over
/// the same history (a ranking's candidates, a ledger job's runs) reads them instead of
/// recomputing each config's per pair. Bit-identical to [`fit_priors`] / [`expected_label`].
pub struct Similarity<'h> {
    history: &'h [ExperimentOutcome],
    points: Vec<Point<'h>>,
}

impl<'h> Similarity<'h> {
    #[must_use]
    pub fn new(history: &'h [ExperimentOutcome]) -> Self {
        Self {
            history,
            points: history.iter().map(|h| Point::of(&h.features)).collect(),
        }
    }

    /// `history` items with their similarity to `candidate` (the config kernel), skipping the
    /// negligible ones (`w < 1e-6`).
    fn similar<'s>(
        &'s self,
        candidate: &'s ConfigFeatures,
    ) -> impl Iterator<Item = (f64, &'h ExperimentOutcome)> + 's {
        let c = Point::of(candidate);
        self.points
            .iter()
            .zip(self.history)
            .map(move |(p, h)| (c.kernel(p), h))
            .filter(|(w, _)| *w >= 1e-6)
    }
}

/// The heuristic's prior for one label: the mean of its pseudo-observations and their weight
/// ([`fit_prior`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prior {
    pub mean: f64,
    pub weight: f64,
}

impl Prior {
    /// The vague prior of a 0/1 label, `Beta(1, 1)` (uniform): only for an empty ledger.
    pub const UNIFORM: Self = Self {
        mean: 0.5,
        weight: 2.0,
    };

    /// The vague prior of a number label: one pseudo-observation at `mean`. Only for an empty
    /// ledger: zero for a gain (no evidence of any), one for a gain or cost no run measured
    /// yet (a constant, so the score ranks by the other factors).
    #[must_use]
    pub const fn vague(mean: f64) -> Self {
        Self { mean, weight: 1.0 }
    }
}

impl CandidateScore {
    /// `α + β` of the candidate's Beta posterior of `p_beat`: the fitted prior weight plus the
    /// evidence (`0` + evidence for a score without a prior).
    #[must_use]
    pub fn concentration(&self) -> f64 {
        self.prior_weight.unwrap_or(0.0) + self.evidence
    }
}

/// The empirical-Bayes (hierarchical) prior of `label` on the project's own ledger: each
/// candidate's estimate ([`expected_label`]) shrinks toward the ledger's pooled mean of the
/// label, by the weight that best predicts every past outcome from the others (leave-one-out
/// squared error, minimized by golden-section search over `t = w / (1 + w)` in `(0, 1)` to
/// machine precision). The pooled mean is itself shrunk toward `vague` (its weight in
/// pseudo-observations: the hyperprior). Outcomes whose label is `None` or not finite do not
/// count; with none left, `vague` is the prior (the only use of a fixed value). O(n²) kernel
/// evaluations.
#[must_use]
pub fn fit_prior(
    history: &[ExperimentOutcome],
    vague: Prior,
    label: impl Fn(&ExperimentOutcome) -> Option<f64>,
) -> Prior {
    fit_priors(history, &[(vague, &label)])[0]
}

/// A label for [`fit_priors`]: its vague prior and the label (`None`: the outcome does not
/// count).
pub type LabelPrior<'a> = (Prior, &'a dyn Fn(&ExperimentOutcome) -> Option<f64>);

/// [`fit_prior`] of several labels over one pass of pairwise kernel evaluations.
#[must_use]
pub fn fit_priors(history: &[ExperimentOutcome], labels: &[LabelPrior<'_>]) -> Vec<Prior> {
    Similarity::new(history).fit_priors(labels)
}

/// [`Similarity::fit_priors_from`]'s leave-one-out sums, carried from one history to the
/// next: a ledger replay fits every job's history, each the previous one plus the outcomes
/// logged since.
#[derive(Debug, Default)]
pub struct LooSums {
    ids: Vec<String>,
    features: Vec<ConfigFeatures>,
    /// Per label, each outcome's label.
    ys: Vec<Vec<Option<f64>>>,
    /// Per label, each outcome's kernel mass and weighted label sum of the others.
    loo: Vec<Vec<(f64, f64)>>,
}

impl Similarity<'_> {
    /// [`fit_priors`] over this history.
    #[must_use]
    pub fn fit_priors(&self, labels: &[LabelPrior<'_>]) -> Vec<Prior> {
        self.fit_priors_from(labels, &mut LooSums::default())
    }

    /// [`Self::fit_priors`], reusing `sums` (left by the previous fit) when that history is
    /// this one's prefix with the same configs and labels: only the pairs with a new outcome
    /// are evaluated. Each outcome's sums add the others in index order either way, so the fit
    /// is bit-identical; `sums` is then this history's.
    pub fn fit_priors_from(&self, labels: &[LabelPrior<'_>], sums: &mut LooSums) -> Vec<Prior> {
        let (history, n) = (self.history, self.history.len());
        let ys: Vec<Vec<Option<f64>>> = labels
            .iter()
            .map(|(_, l)| {
                history
                    .iter()
                    .map(|h| l(h).filter(|y| y.is_finite()))
                    .collect()
            })
            .collect();
        let m = sums.ids.len();
        let bits = |v: &[Option<f64>]| v.iter().map(|y| y.map(f64::to_bits)).collect::<Vec<_>>();
        let prefix = m <= n
            && sums.ys.len() == labels.len()
            && history
                .iter()
                .zip(sums.ids.iter().zip(&sums.features))
                .all(|(h, (id, f))| h.run_id == *id && h.features == *f)
            && ys
                .iter()
                .zip(&sums.ys)
                .all(|(y, old)| bits(&y[..m]) == bits(old));
        let start = if prefix {
            m
        } else {
            sums.ids.clear();
            sums.features.clear();
            sums.loo = vec![Vec::with_capacity(n); labels.len()];
            0
        };
        for acc in &mut sums.loo {
            acc.resize(n, (0.0, 0.0));
        }
        // Per label and outcome: the kernel mass and weighted label sum of the others, each
        // added in index order (outcome `j`'s pairs with every earlier one).
        let loo = &mut sums.loo;
        for j in start..n {
            for i in 0..j {
                let k = self.points[i].kernel(&self.points[j]);
                if k < 1e-6 {
                    continue;
                }
                for (y, acc) in ys.iter().zip(loo.iter_mut()) {
                    if let (Some(yi), Some(yj)) = (y[i], y[j]) {
                        acc[i].0 += k;
                        acc[i].1 += k * yj;
                        acc[j].0 += k;
                        acc[j].1 += k * yi;
                    }
                }
            }
        }
        for h in &history[start..] {
            sums.ids.push(h.run_id.clone());
            sums.features.push(h.features.clone());
        }
        let priors = labels
            .iter()
            .zip(&ys)
            .zip(&sums.loo)
            .map(|(((vague, _), y), acc)| {
                let pts: Vec<(f64, f64, f64)> = y
                    .iter()
                    .zip(acc)
                    .filter_map(|(y, (w, s))| Some((*w, *s, (*y)?)))
                    .collect();
                fit_weight(*vague, &pts)
            })
            .collect();
        sums.ys = ys;
        priors
    }
}

/// [`fit_priors`]' fit of one label from its leave-one-out sums `(Σw, Σw·y, y)`.
fn fit_weight(vague: Prior, loo: &[(f64, f64, f64)]) -> Prior {
    if loo.is_empty() {
        return vague;
    }
    let sum: f64 = loo.iter().map(|(_, _, y)| y).sum();
    let mean = (vague.weight * vague.mean + sum) / (vague.weight + loo.len() as f64);
    let weight = |t: f64| t / (1.0 - t);
    let err = |t: f64| {
        let pw = weight(t);
        loo.iter()
            .map(|(w, s, y)| {
                let d = pw + w;
                let p = if d > 0.0 { (pw * mean + s) / d } else { mean };
                (y - p) * (y - p)
            })
            .sum::<f64>()
    };
    let g = (5f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (0.0f64, 1.0f64);
    let (mut c, mut d) = (b - g * (b - a), a + g * (b - a));
    let (mut fc, mut fd) = (err(c), err(d));
    while b - a > f64::EPSILON {
        if fc <= fd {
            (b, d, fd) = (d, c, fc);
            c = b - g * (b - a);
            fc = err(c);
        } else {
            (a, c, fc) = (c, d, fd);
            d = a + g * (b - a);
            fd = err(d);
        }
    }
    Prior {
        mean,
        weight: weight((a + b) / 2.0),
    }
}

/// The heuristic's one estimator: the expected `label` of a job of config `candidate`, the
/// similarity-weighted mean of the label over `history` (`w` = the config kernel) shrunk
/// toward `prior`, `(prior.weight · prior.mean + Σ w·label) / (prior.weight + Σ w)`; and the
/// evidence `Σ w`. With a 0/1 label it is the Beta posterior mean ([`p_label`]).
#[must_use]
pub fn expected_label(
    history: &[ExperimentOutcome],
    candidate: &ConfigFeatures,
    prior: Prior,
    label: impl Fn(&ExperimentOutcome) -> f64,
) -> (f64, f64) {
    Similarity::new(history).expected_label(candidate, prior, label)
}

impl Similarity<'_> {
    /// [`expected_label`] over this history.
    #[must_use]
    pub fn expected_label(
        &self,
        candidate: &ConfigFeatures,
        prior: Prior,
        label: impl Fn(&ExperimentOutcome) -> f64,
    ) -> (f64, f64) {
        self.estimate(candidate, prior, |h| Some(label(h)))
    }

    /// [`Self::expected_label`] over the outcomes whose label is `Some`.
    fn estimate(
        &self,
        candidate: &ConfigFeatures,
        prior: Prior,
        label: impl Fn(&ExperimentOutcome) -> Option<f64>,
    ) -> (f64, f64) {
        let (sw, sy) = self
            .similar(candidate)
            .filter_map(|(w, h)| Some((w, label(h).filter(|y| y.is_finite())?)))
            .fold((0.0, 0.0), |(sw, sy), (w, y)| (sw + w, sy + w * y));
        let d = prior.weight + sw;
        let mean = if d > 0.0 {
            (prior.weight * prior.mean + sy) / d
        } else {
            prior.mean
        };
        (mean, sw)
    }
}

/// A 0/1 label as a number.
fn indicator(b: bool) -> f64 {
    f64::from(u8::from(b))
}

/// The heuristic's P(`label`) for `candidate`: [`expected_label`] of the 0/1 label under its
/// [`fit_prior`] (vague [`Prior::UNIFORM`]), and the evidence. [`rank_candidates`]' `p_beat`
/// (label: live promotion, `beat`) and any other binary outcome of past jobs (e.g. watt-meta's
/// `heuristic_p_beats`: the job beat the incumbent on its lockbox).
#[must_use]
pub fn p_label(
    history: &[ExperimentOutcome],
    candidate: &ConfigFeatures,
    label: impl Fn(&ExperimentOutcome) -> bool,
) -> (f64, f64) {
    let prior = fit_prior(history, Prior::UNIFORM, |h| Some(indicator(label(h))));
    expected_label(history, candidate, prior, |h| indicator(label(h)))
}

/// The heuristic's expected chained-Elo gain of a job of config `candidate`, unconditionally
/// (the label is 0 unless the job promoted): [`expected_label`] of `elo_delta` under its
/// [`fit_prior`] (vague: zero gain). An estimate of the very label `outcomes_from_rows` gives
/// every job, so its mean over jobs tracks the realized mean.
///
/// Not [`rank_candidates`]' `p_beat · expected_elo_gain`: that multiplies P(live promotion)
/// by `E[gain | positive gain]` (only wins with `elo_delta > 0`).
#[must_use]
pub fn expected_elo_gain(history: &[ExperimentOutcome], candidate: &ConfigFeatures) -> f64 {
    let prior = fit_prior(history, Prior::vague(0.0), |h| Some(h.elo_delta));
    expected_label(history, candidate, prior, |h| h.elo_delta).0
}

/// Rank `candidates` by expected chained-Elo gain per GPU-minute (best first). Every
/// estimate's prior is fitted on `history` ([`fit_prior`]): P(beat) (vague `Beta(1, 1)`), the
/// gain of a win (over wins with `elo_delta > 0`; vague: a constant 1 until a win is measured,
/// so the score ranks P(beat) / minutes) and GPU minutes (vague: a constant 1 until a cost is
/// logged).
#[must_use]
pub fn rank_candidates(
    history: &[ExperimentOutcome],
    candidates: &[ConfigFeatures],
) -> Vec<CandidateScore> {
    let beat = |h: &ExperimentOutcome| Some(indicator(h.beat));
    let win = |h: &ExperimentOutcome| (h.beat && h.elo_delta > 0.0).then_some(h.elo_delta);
    let cost = |h: &ExperimentOutcome| (h.gpu_minutes > 0.0).then_some(h.gpu_minutes);
    let sim = Similarity::new(history);
    let [p_prior, win_prior, cost_prior] = sim.fit_priors(&[
        (Prior::UNIFORM, &beat),
        (Prior::vague(1.0), &win),
        (Prior::vague(1.0), &cost),
    ])[..] else {
        unreachable!("three labels, three priors")
    };
    let mut out: Vec<CandidateScore> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (p_beat, evidence) = sim.estimate(c, p_prior, beat);
            let expected_elo_gain = sim.estimate(c, win_prior, win).0;
            let gpu_minutes = sim.estimate(c, cost_prior, cost).0;
            CandidateScore {
                index: i as u64,
                p_beat,
                expected_elo_gain,
                gpu_minutes,
                score: p_beat * expected_elo_gain / gpu_minutes.max(1.0),
                evidence,
                prior_weight: Some(p_prior.weight),
            }
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

// ---------------------------------------------------------------------------------------------
// Plan: candidate jobs around the incumbent, ranked (`GET /v1/projects/{p}/plan`, `Job::sweep`)
// ---------------------------------------------------------------------------------------------

/// Whether `watt-train` implements the `wt02` field `key`.
#[must_use]
pub fn wt02_supports(key: &str) -> bool {
    crate::Wt02TrainConfig::FIELDS
        .iter()
        .any(|f| f.key == key && f.support == crate::Support::Trainer)
}

/// The first job for a project with no incumbent: everything derived from the dataset
/// ([`crate::recipe::derive_recipe`]) and the latency budget. No per-project knobs.
///
/// Turns on every Bitter-Lesson training feature `watt-train` implements: event tokens (entity
/// term off), SSL next-event, uncertainty loss weighting. Optional blocks (halting, MoE, SWA) are
/// planner on/off candidates.
#[must_use]
pub fn base_job(dataset: &DatasetEvent, latency_budget_us: Option<u32>) -> TrainJobSpec {
    let r = crate::recipe::derive_recipe(
        dataset.n_records,
        latency_budget_us.map(f64::from),
        crate::recipe::CpuProfile::default(),
    );
    let b = r.backbone;
    let mut job = TrainJobSpec::wt02_default(&dataset.project, crate::WT02_ALL_STREAMS);
    job.name = format!("{}-{}", dataset.project, dataset.version_id);
    job.dataset_manifest_url = Some(dataset.manifest_url.clone());
    if let Some(c) = job.wt02.as_mut() {
        c.datasets_dir = None;
        c.arch = Some("deltanet".to_string());
        c.hidden = u32::try_from(b.hidden).ok();
        c.layers = u32::try_from(b.layers).ok();
        c.deltanet_heads = u32::try_from(b.n_heads).ok();
        c.attn_every = u32::try_from(b.attn_every).ok();
        c.attn_window = u32::try_from(b.attn_window).ok();
        if b.moe_experts > 0 {
            c.moe_experts = u32::try_from(b.moe_experts).ok();
            c.moe_top_k = u32::try_from(b.moe_top_k).ok();
        }
        c.lr = Some(r.lr as f32);
        c.epochs = Some(r.epochs);
        c.obs_dim = Some(dataset.obs_dim);
        c.head_names = Some(dataset.heads.join(","));
        c.act_dim = Some(vec!["2"; dataset.heads.len()].join(","));
        // `--schema-hash` takes a decimal u64; the DatasetEvent carries hex.
        c.schema_hash = u64::from_str_radix(dataset.schema_hash.trim_start_matches("0x"), 16)
            .ok()
            .map(|h| h.to_string());
        c.group_by_tenant = Some(true);
        c.latency_budget_us = latency_budget_us;
        c.val_from_ms = Some(dataset.val_from_ms);
        c.spec.clone_from(&dataset.spec_ref);
        c.event_tokens = wt02_supports("event_tokens");
        c.ssl_next_event = wt02_supports("ssl_next_event");
        if wt02_supports("loss_weighting") {
            c.loss_weighting = Some("uncertainty".to_string());
        }
        // PonderNet + VoD start off (no gain on the pilot); the planner tries them on.
    }
    job
}

/// `base` with `f`'s knobs ([`apply_features`]): the job a decoded config trains as (e.g.
/// `watt_rl_sdk::meta_rank::Proposer`'s), keeping the base's name, dataset and every field
/// `f` does not carry. `f`'s arch is binding ([`ArchIs::Binding`]); a knob `available` lacks
/// is off.
#[must_use]
pub fn job_from_features(
    base: &TrainJobSpec,
    f: &ConfigFeatures,
    available: Available,
) -> TrainJobSpec {
    let mut job = base.clone();
    apply_features(&mut job, f, available);
    job
}

/// `base` with a [`plan_with`] arm's knobs: the arm is the intent, so its prerequisites turn
/// on at their minimum, the arch included ([`ArchIs::Free`]: the halting arm on a `mingru`
/// base trains as `deltanet` with loops 2). `None` when the arm conflicts with the base (its
/// needs and another set knob's on one field do not intersect: halting on a `sim` base).
#[must_use]
pub fn job_from_arm(
    base: &TrainJobSpec,
    f: &ConfigFeatures,
    available: Available,
) -> Option<TrainJobSpec> {
    let mut job = base.clone();
    write_features(&mut job, f);
    canonicalise(&mut job, ArchIs::Free, available).ok()?;
    Some(job)
}

/// Write `f`'s knobs into `job`, canonical ([`canonicalise`], `f`'s arch binding): every field
/// the job's backbone does not read dropped, every [`crate::REQUIRES`] need turned on at its
/// minimum, so two feature sets that differ only in a knob the arch ignores build the same
/// job. DeltaNet heads follow `hidden`; MoE top-k and the SWA window follow their block.
/// A knob `available` lacks is off.
pub fn apply_features(job: &mut TrainJobSpec, f: &ConfigFeatures, available: Available) {
    write_features(job, f);
    let _ = canonicalise(job, ArchIs::Binding, available);
}

fn write_features(job: &mut TrainJobSpec, f: &ConfigFeatures) {
    if let Some(c) = job.wt02.as_mut() {
        if f.distill == Some(false) {
            c.distill_from = None;
        }
        c.arch.clone_from(&f.arch);
        c.hidden = f.hidden;
        c.layers = f.layers;
        c.lr = f.lr.map(|v| v as f32);
        c.batch_size = f.batch_size;
        c.epochs = f.epochs;
        c.loops = f.loops;
        c.moe_experts = f.moe_experts;
        c.attn_every = f.attn_every;
        c.seq_len = f.seq_len;
        c.event_tokens = f.event_tokens;
        c.sim = f.sim.then_some(true);
        if let Some(t) = f.act_teacher {
            c.no_act_teacher = !t;
        }
        c.halting = f.halting.then(|| "pondernet".to_string());
        c.vod_head = f.halting;
        c.deltanet_heads = f
            .hidden
            .map(|h| crate::recipe::heads_for(h as usize) as u32);
        if c.moe_experts.is_none() {
            c.moe_top_k = None;
        } else if c.moe_top_k.is_none() {
            c.moe_top_k = Some(2);
        }
        if c.attn_every.is_none() {
            c.attn_window = None;
        }
    } else if let Some(c) = job.ppo_cabi.as_mut() {
        c.arch.clone_from(&f.arch);
        c.hidden = f.hidden;
        c.layers = f.layers;
        c.lr = f.lr.map(|v| v as f32);
        c.loops = f.loops;
        c.moe_experts = f.moe_experts;
        c.attn_every = f.attn_every;
        c.event_tokens = f.event_tokens;
    }
}

/// How [`canonicalise`] meets a [`crate::REQUIRES`] need on the arch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchIs {
    /// A [`plan_with`] arm's: the arm is the intent, so an arch need moves the arch to the
    /// first arch the rule allows ([`job_from_arm`]).
    Free,
    /// Chosen (a Meta factor, the base): binding, so a knob whose arch need it does not meet
    /// is dropped, with every knob that needs it ([`job_from_features`]).
    Binding,
}

/// What the project can train against, as Mission Control decides it ([`PlanInputs::available`]:
/// the spec names a simulator and its cartridge is published and fits): [`canonicalise`] turns
/// off every knob that needs what is absent, on every planner path.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Available {
    /// `sim` can train ([`PlanInputs::simulator_available`]); without it `sim` is off.
    pub simulator: bool,
}

/// The one canonicaliser every planner path ends in: turn off every knob `available` lacks
/// (`sim` without a simulator), meet every [`crate::REQUIRES`] rule by turning its needs on at
/// their minimum (never lowering a value that meets one; an arch need as `arch` says), then
/// drop every field the job's backbone does not read (its mode's `BACKBONES`:
/// [`crate::BACKBONES`], [`crate::PPO_CABI_BACKBONES`]).
///
/// # Errors
/// The rule that conflicts with another set knob on one field ([`crate::Requires::resolve`]);
/// `job` is then partly resolved and is to be discarded.
pub fn canonicalise(
    job: &mut TrainJobSpec,
    arch: ArchIs,
    available: Available,
) -> Result<(), &'static crate::Requires> {
    let fixed: &[&str] = match arch {
        ArchIs::Free => &[],
        ArchIs::Binding => &["arch"],
    };
    if let Some(c) = job.wt02.as_mut() {
        if !available.simulator {
            c.sim = None;
        }
        crate::Requires::resolve(c, fixed)?;
        let a = c.arch.clone();
        c.drop_unread(a.as_deref());
    }
    if let Some(c) = job.ppo_cabi.as_mut() {
        crate::Requires::resolve(c, fixed)?;
        let a = c.arch.clone();
        c.drop_unread(a.as_deref());
    }
    Ok(())
}

/// [`canonicalise`] with the job's arch binding, every knob it has kept (no [`Available`]
/// gate: the job's own knobs, e.g. a base [`refresh_base`] already gated). A binding arch never
/// conflicts: a knob it cannot carry is dropped instead.
pub fn drop_unread(job: &mut TrainJobSpec) {
    let _ = canonicalise(job, ArchIs::Binding, Available { simulator: true });
}

fn round32(h: f64) -> u32 {
    ((h / 32.0).round() as u32 * 32).clamp(
        crate::recipe::MIN_HIDDEN as u32,
        crate::recipe::MAX_HIDDEN as u32,
    )
}

/// The candidates `/plan` scores: the incumbent, it with one knob one step either way (hidden
/// ×√2 rounded to 32, depth ±1, lr ×2/÷2, batch ×2/÷2, epochs ±50%, loops ±1, seq ×2/÷2), and
/// the derived recipe for `n_records` when known.
#[must_use]
pub fn plan_grid(base: &ConfigFeatures, latency_budget_us: Option<u32>) -> Vec<ConfigFeatures> {
    let mut out = vec![base.clone()];
    let mut push = |c: ConfigFeatures| {
        if !out.contains(&c) {
            out.push(c);
        }
    };
    for up in [true, false] {
        let twice = |v: u32| if up { v * 2 } else { (v / 2).max(1) };
        let one = |v: u32| {
            if up {
                v + 1
            } else {
                v.saturating_sub(1).max(1)
            }
        };
        let half = |v: u32| {
            if up {
                v + v.div_ceil(2)
            } else {
                (v / 2).max(1)
            }
        };
        let s = if up { 2f64.sqrt() } else { 0.5f64.sqrt() };
        let with = |f: &dyn Fn(&mut ConfigFeatures)| {
            let mut c = base.clone();
            f(&mut c);
            c
        };
        let steps = [
            base.hidden
                .map(|h| with(&|c| c.hidden = Some(round32(f64::from(h) * s)))),
            base.layers.map(|l| with(&|c| c.layers = Some(one(l)))),
            base.lr
                .map(|v| with(&|c| c.lr = Some(if up { v * 2.0 } else { v / 2.0 }))),
            base.batch_size
                .map(|b| with(&|c| c.batch_size = Some(twice(b)))),
            base.epochs.map(|e| with(&|c| c.epochs = Some(half(e)))),
            base.loops.map(|l| {
                with(&|c| c.loops = u8::try_from(one(u32::from(l))).ok().or(Some(u8::MAX)))
            }),
            base.seq_len.map(|q| with(&|c| c.seq_len = Some(twice(q)))),
        ];
        steps.into_iter().flatten().for_each(&mut push);
    }
    // Optional blocks on/off: the recipe's choices are prior centers, not rules.
    let mut t = moe_on(base);
    if base.moe_experts.is_some() {
        t = base.clone();
        t.moe_experts = None;
    }
    push(t);
    let mut t = base.clone();
    t.attn_every = if base.attn_every.is_some() {
        None
    } else {
        base.layers
    };
    push(t);
    let mut t = base.clone();
    t.loops = Some(if base.loops.unwrap_or(1) > 1 { 1 } else { 2 });
    push(t);
    // Halting on/off: on turns its prerequisites on at their minimum ([`crate::REQUIRES`],
    // [`job_from_arm`]: loops 2, a DeltaNet arch on a `mingru` base).
    let mut t = base.clone();
    t.halting = !base.halting;
    push(t);
    if let Some(n) = base.n_records {
        let r = crate::recipe::derive_recipe(
            n,
            latency_budget_us.map(f64::from),
            crate::recipe::CpuProfile::default(),
        );
        let mut c = base.clone();
        c.arch = Some("deltanet".to_string());
        c.hidden = u32::try_from(r.backbone.hidden).ok();
        c.layers = u32::try_from(r.backbone.layers).ok();
        c.moe_experts = (r.backbone.moe_experts > 0)
            .then(|| u32::try_from(r.backbone.moe_experts).ok())
            .flatten();
        c.attn_every = u32::try_from(r.backbone.attn_every).ok();
        c.lr = Some(r.lr);
        c.epochs = Some(r.epochs);
        push(c.clone());
        // The recurrent alternative at about the same parameter count: MinGRU, 2 layers,
        // looped twice, hidden ×√3 (at the pilot's 90k records: H384 L2 ×2, the Gen 7 backbone).
        let mut m = c;
        m.arch = Some("mingru".to_string());
        m.hidden = Some(round32(r.backbone.hidden as f64 * 3f64.sqrt()));
        m.layers = Some(2);
        m.loops = Some(2);
        m.moe_experts = None;
        m.attn_every = None;
        push(m);
    }
    out
}

/// `f` with sparse MoE on (4 experts unless set): explicit MoE needs `arch: "deltanet"` in
/// `watt-train` (`auto` sizes MoE itself and refuses the flags), so any other arch becomes
/// `"deltanet"`.
fn moe_on(f: &ConfigFeatures) -> ConfigFeatures {
    let mut t = f.clone();
    t.arch = Some("deltanet".to_string());
    t.moe_experts = Some(f.moe_experts.unwrap_or(4));
    t
}

wire_object! {
    /// One ranked candidate job.
    pub struct PlannedJob ("plan") {
        job: TrainJobSpec,
        features: ConfigFeatures,
        score: CandidateScore,
        /// The probability that a slot of the sweep, chosen uniformly, holds this job
        /// ([`select_logged`]). `None` from [`plan_with`]. Mission Control writes it to the
        /// job's `LedgerRow::propensity`.
        propensity: Option<f64>,
    }
}

/// A feature [`plan_with`] always emits a candidate for (it competes for a slot like any
/// other). Tagged on the wire by the job-name suffix `-{suffix}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    /// The latency-bound student distilled from the champion ([`student_of`]).
    Distill,
    /// Sparse MoE (4 experts, top-2) on a DeltaNet/`auto` backbone.
    Moe,
    /// DeltaNet at twice the incumbent's hidden width (explicit: `auto`'s recipe sets its own
    /// width and ignores `hidden`, [`crate::BACKBONES`]).
    Larger,
}

impl Feature {
    pub const ALL: [Self; 3] = [Self::Distill, Self::Moe, Self::Larger];

    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Distill => "distill",
            Self::Moe => "moe",
            Self::Larger => "larger",
        }
    }

    /// The feature `job` exercises, from its name suffix.
    #[must_use]
    pub fn of(job: &TrainJobSpec) -> Option<Self> {
        Self::of_name(&job.name)
    }

    /// The feature a job or packed-candidate name (`c13-moe`, `<job>#c13-moe`) exercises.
    #[must_use]
    pub fn of_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| {
            name.strip_suffix(f.suffix())
                .is_some_and(|n| n.ends_with('-'))
        })
    }
}

/// Optional [`plan_with`] inputs (all `None` / `false` by default).
#[derive(Debug, Clone, Copy, Default)]
pub struct PlanInputs<'a> {
    /// The champion's checkpoint (`r2://...`): adds its distilled student ([`Feature::Distill`]).
    pub teacher_checkpoint: Option<&'a str>,
    /// The teacher's event schema hash (decimal, as [`base_job`] writes it). When it is not the
    /// dataset's, no student is planned: a teacher on another event schema cannot run on this tape.
    pub teacher_schema_hash: Option<&'a str>,
    /// The student's per-step latency budget; `None` = the base job's `latency_budget_us`. With
    /// neither (or unknown `n_records`), no student is planned: [`student_of`] needs a budget.
    pub latency_budget_us: Option<u32>,
    /// Rank with this scorer instead of [`rank_candidates`]' score (the heuristic stays the
    /// default). `p_beat`, `evidence` and `gpu_minutes` stay the heuristic's, so [`select`]'s
    /// posterior draw keeps the heuristic's spread around the ranker's score.
    pub ranker: Option<Ranker<'a>>,
    /// The spec's simulator cartridge can be trained against: every sweep plans both arms, the
    /// base with `sim` as it is and flipped, so the lockbox decides; neither arm is a default.
    /// Without it `sim` is off on every candidate ([`Available`], [`refresh_base`] strips it
    /// from the base).
    pub simulator_available: bool,
    /// The project spec has an act teacher ([`crate::spec::ProjectSpec::has_act_teacher`]):
    /// every sweep plans both arms, the base config with the teacher as it is and flipped
    /// (`--no-act-teacher`), so the lockbox decides; neither arm is a default.
    pub act_teacher: bool,
}

impl PlanInputs<'_> {
    /// What the project can train against ([`canonicalise`]'s gate), from these inputs.
    #[must_use]
    pub const fn available(&self) -> Available {
        Available {
            simulator: self.simulator_available,
        }
    }
}

/// An external candidate scorer for [`PlanInputs::ranker`] (e.g. the Meta model through
/// `watt_rl_sdk::meta_rank::ranker`): one score per candidate, in the candidates' order,
/// higher is better. A missing or non-finite score ranks last.
#[derive(Clone, Copy)]
pub struct Ranker<'a>(pub &'a dyn Fn(&[ConfigFeatures]) -> Vec<f64>);

impl std::fmt::Debug for Ranker<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Ranker(..)")
    }
}

/// Candidate jobs around `base` (the incumbent's job, or [`base_job`]), ranked best first.
/// `dataset` (the latest [`DatasetEvent`]) retargets every candidate at the newest data.
#[must_use]
pub fn plan(
    base: &TrainJobSpec,
    history: &[ExperimentOutcome],
    dataset: Option<&DatasetEvent>,
) -> Vec<PlannedJob> {
    plan_with(base, history, dataset, PlanInputs::default())
}

/// The base every candidate of a sweep is built on (by [`plan_with`] and by Meta's proposals,
/// `meta_rank::Proposer` + [`job_from_features`]): the incumbent's job with everything the
/// latest `dataset` decides refreshed (manifest url, `val_from_ms`, `obs_dim`, heads,
/// `act_dim`, `schema_hash`, spec: an older champion's job carries its own, possibly narrower
/// schema), and `sim` stripped unless a simulator is available (an incumbent trained with
/// `--sim` cannot pass it on without a published cartridge).
#[must_use]
pub fn refresh_base(
    base: &TrainJobSpec,
    dataset: Option<&DatasetEvent>,
    simulator_available: bool,
) -> TrainJobSpec {
    let mut base = base.clone();
    if let Some(d) = dataset {
        base.dataset_manifest_url = Some(d.manifest_url.clone());
        if let Some(c) = base.wt02.as_mut() {
            let fresh = base_job(d, c.latency_budget_us);
            if let Some(f) = fresh.wt02 {
                c.val_from_ms = f.val_from_ms;
                c.obs_dim = f.obs_dim;
                c.head_names = f.head_names;
                c.act_dim = f.act_dim;
                c.schema_hash = f.schema_hash;
                c.spec = f.spec;
            }
        }
    }
    if !simulator_available {
        if let Some(c) = base.wt02.as_mut() {
            c.sim = None;
        }
    }
    base
}

/// [`plan`] with [`PlanInputs`], plus one candidate per [`Feature`] it can build, named
/// `{base}-c{i}-{suffix}`: MoE always, larger when the base has a hidden width, distill for a
/// `wt02` base given a teacher checkpoint, `n_records` and a latency budget.
#[must_use]
pub fn plan_with(
    base: &TrainJobSpec,
    history: &[ExperimentOutcome],
    dataset: Option<&DatasetEvent>,
    inputs: PlanInputs<'_>,
) -> Vec<PlannedJob> {
    // The base canonical first (its arch binding): an arm builds on what the base trains as.
    let available = inputs.available();
    let mut base = refresh_base(base, dataset, inputs.simulator_available);
    let _ = canonicalise(&mut base, ArchIs::Binding, available);
    let latency = base.wt02.as_ref().and_then(|c| c.latency_budget_us);
    let feats = features_from_job(&base, dataset.map(|d| d.n_records));
    let mut candidates = plan_grid(&feats, latency);
    let mut tags: Vec<Option<Feature>> = vec![None; candidates.len()];
    let mut add = |c: ConfigFeatures, tag: Option<Feature>| {
        let i = candidates.iter().position(|x| *x == c).unwrap_or_else(|| {
            candidates.push(c);
            tags.push(None);
            candidates.len() - 1
        });
        tags[i] = tag.or(tags[i]);
    };
    add(moe_on(&feats), Some(Feature::Moe));
    if let Some(h) = feats.hidden {
        let mut c = feats.clone();
        c.arch = Some("deltanet".to_string());
        c.hidden = Some(round32(f64::from(h) * 2.0));
        add(c, Some(Feature::Larger));
    }
    if inputs.act_teacher {
        if let Some(t) = feats.act_teacher {
            add(
                ConfigFeatures {
                    act_teacher: Some(!t),
                    ..feats.clone()
                },
                None,
            );
        }
    }
    // With a simulator every sweep plans both arms, the base with `sim` as it is and flipped,
    // neither favoured. A sim arm trains with its prerequisites ([`job_from_arm`]: MinGRU on a
    // DeltaNet base); one that conflicts with the base collapses to it and dedupes.
    if inputs.simulator_available {
        add(
            ConfigFeatures {
                sim: !feats.sim,
                ..feats.clone()
            },
            None,
        );
    }
    let lat = inputs.latency_budget_us.or(latency);
    let same_schema = match (inputs.teacher_schema_hash, dataset) {
        (Some(t), Some(d)) => {
            t.trim().parse::<u64>().ok()
                == u64::from_str_radix(d.schema_hash.trim().trim_start_matches("0x"), 16).ok()
        }
        _ => true,
    };
    let teacher = base
        .wt02
        .as_ref()
        .and(inputs.teacher_checkpoint)
        .filter(|_| same_schema);
    let student = match (teacher, feats.n_records, lat) {
        (Some(ckpt), Some(n), Some(lat)) => {
            let s = student_of(&base, ckpt, n, lat, available);
            candidates.push(features_from_job(&s, Some(n)));
            tags.push(Some(Feature::Distill));
            Some((candidates.len() - 1, s))
        }
        _ => None,
    };
    // Canonical candidates: each as the job it trains ([`canonicalise`]). Candidates that train
    // the same job are one (the first, with the first tag any carries): a sweep never spends two
    // slots on one config, and [`select_logged`]'s propensity is over this deduplicated set.
    let mut jobs: Vec<TrainJobSpec> = Vec::with_capacity(candidates.len());
    let mut canon: Vec<ConfigFeatures> = Vec::with_capacity(candidates.len());
    let mut canon_tags: Vec<Option<Feature>> = Vec::with_capacity(candidates.len());
    // An arm trains with its prerequisites on ([`job_from_arm`]); one that conflicts with
    // the base (halting on a `sim` base) collapses to the base.
    let canon_base = job_from_features(&base, &feats, available);
    for (i, (f, tag)) in candidates.iter().zip(&tags).enumerate() {
        let job = match &student {
            Some((si, s)) if *si == i => s.clone(),
            _ if *f == feats => canon_base.clone(),
            _ => job_from_arm(&base, f, available).unwrap_or_else(|| canon_base.clone()),
        };
        if let Some(k) = jobs.iter().position(|j| trains_as(j, &job)) {
            canon_tags[k] = canon_tags[k].or(*tag);
        } else {
            canon.push(features_from_job(&job, feats.n_records));
            jobs.push(job);
            canon_tags.push(*tag);
        }
    }
    let mut ranked = rank_candidates(history, &canon);
    if let Some(Ranker(score_of)) = inputs.ranker {
        let ext = score_of(&canon);
        for s in &mut ranked {
            s.score = usize::try_from(s.index)
                .ok()
                .and_then(|i| ext.get(i))
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(f64::NEG_INFINITY);
        }
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
    // Named by its config, never its lineage: the root of the base's name.
    let root = root_name(&base.name);
    ranked
        .into_iter()
        .filter_map(|score| {
            let i = usize::try_from(score.index).ok()?;
            let mut job = jobs.get(i)?.clone();
            job.name = match canon_tags[i] {
                Some(t) => format!("{root}-c{i}-{}", t.suffix()),
                None => format!("{root}-c{i}"),
            };
            Some(PlannedJob {
                job,
                features: canon[i].clone(),
                score,
                propensity: None,
            })
        })
        .collect()
}

/// Estimated CPU microseconds per decision step of `job`'s model
/// ([`crate::recipe::est_step_us`]): its `hidden` / `layers` / `attn_window`, with sizes the job
/// leaves to the trainer (`--arch auto`) taken from the recipe derived for `n_records`. `None`
/// for a non-wt02 job, or unset sizes without `n_records`.
#[must_use]
pub fn job_step_us(job: &TrainJobSpec, n_records: Option<u64>) -> Option<f64> {
    let c = job.wt02.as_ref()?;
    let derived = n_records.map(|n| {
        crate::recipe::derive_recipe(n, None, crate::recipe::CpuProfile::default()).backbone
    });
    let hidden = c
        .hidden
        .map(|h| h as usize)
        .or(derived.as_ref().map(|b| b.hidden))?;
    let layers = c
        .layers
        .map(|l| l as usize)
        .or(derived.as_ref().map(|b| b.layers))?;
    let window = c
        .attn_window
        .map(|w| w as usize)
        .or(derived.as_ref().map(|b| b.attn_window))
        .unwrap_or(0);
    Some(crate::recipe::est_step_us(
        hidden,
        layers,
        window,
        crate::recipe::CpuProfile::default(),
    ))
}

/// Whether `job`'s model is estimated over the per-step `budget_us` ([`job_step_us`]), so only
/// a distilled student of it can promote. Unknown size counts as over (needs a student). Mission
/// Control holds a full model as a teacher only when this is true, not for any budget.
#[must_use]
pub fn over_budget(job: &TrainJobSpec, n_records: Option<u64>, budget_us: u32) -> bool {
    job_step_us(job, n_records).is_none_or(|us| us > f64::from(budget_us))
}

/// How many jobs one sweep runs (fleet capacity, not a per-project knob) and the sweep's seed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SweepBudget {
    /// `K`: the sweep's slots.
    pub max_jobs: usize,
    /// Vary per sweep (and log it): the same seed and candidates give the same picks.
    pub seed: u64,
}

impl Default for SweepBudget {
    fn default() -> Self {
        Self {
            max_jobs: 4,
            seed: 0,
        }
    }
}

/// splitmix64 (the deterministic generator [`crate::score::paired_lcb`] uses too).
pub(crate) fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A uniform draw in `(0, 1)`.
fn unit(state: &mut u64) -> f64 {
    ((splitmix(state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// A `Gamma(shape, 1)` draw (Marsaglia–Tsang; `shape < 1` through `G(shape + 1) · U^(1/shape)`).
fn gamma(shape: f64, state: &mut u64) -> f64 {
    if shape < 1.0 {
        return gamma(shape + 1.0, state) * unit(state).powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = (9.0 * d).sqrt().recip();
    loop {
        let z = (-2.0 * unit(state).ln()).sqrt() * (std::f64::consts::TAU * unit(state)).cos();
        let v = (1.0 + c * z).powi(3);
        if v > 0.0 && unit(state).ln() < 0.5 * z * z + d - d * v + d * v.ln() {
            return d * v;
        }
    }
}

/// One draw of `p`'s value from the planner's posterior: its `p_beat` drawn from its Beta
/// posterior `Beta(p·n, (1 - p)·n)` (`n` = [`CandidateScore::concentration`]: prior weight plus
/// evidence), the score scaled by the draw's ratio to the mean. With the heuristic's score
/// (`p_beat · gain / minutes`) that is exactly `θ · gain / minutes`; with an external ranker
/// ([`PlanInputs::ranker`]) its score is the mean and the evidence its relative spread. A
/// non-finite score never wins a slot a finite one can fill.
fn draw_value(p: &PlannedJob, state: &mut u64) -> f64 {
    let s = p.score.score;
    if !s.is_finite() {
        return f64::NEG_INFINITY;
    }
    let (q, n) = (p.score.p_beat, p.score.concentration());
    let (a, b) = (q * n, (1.0 - q) * n);
    if !(a > 0.0 && b > 0.0 && a.is_finite() && b.is_finite()) {
        return s;
    }
    let (x, y) = (gamma(a, state), gamma(b, state));
    let v = s + s.abs() * (x / (x + y) / q - 1.0);
    if v.is_finite() {
        v
    } else {
        s
    }
}

/// Monte-Carlo draws for [`pick`]'s propensities: at `p0 = K / n` (the uniform inclusion rate
/// of `K` slots over `n` distinct candidates) the estimate's relative standard error
/// `sqrt((1 - p0) / (M · p0))` equals `p0`, so `M = ⌈(1 - p0) / p0³⌉`, `1` when every candidate
/// runs (then exact). Derived from the sweep's own shape, not tuned: a sweep that leaves more
/// out gets more draws (`K = 4`: `n = 20` → 100, `n = 40` → 900).
#[must_use]
pub fn draw_count(k: usize, n: usize) -> usize {
    if k >= n {
        return 1;
    }
    let p0 = k as f64 / n as f64;
    ((1.0 - p0) / p0.powi(3)).ceil() as usize
}

/// The jobs one sweep runs: Thompson sampling. Each candidate's value is drawn from the
/// planner's posterior ([`draw_value`], per GPU-minute: the cost model), and the `K` =
/// [`SweepBudget::max_jobs`] best distinct ones run (candidates whose jobs train the same model,
/// equal but for names and artifacts, are one: the first of them runs, with their summed
/// probability). No slot is reserved, no
/// candidate filtered by a threshold and no spend capped: a weak or costly candidate is drawn
/// less often, never excluded. In `planned` order.
#[must_use]
pub fn select(planned: &[PlannedJob], budget: SweepBudget) -> Vec<&PlannedJob> {
    pick(planned, budget)
        .picks
        .into_iter()
        .map(|(i, _)| &planned[i])
        .collect()
}

/// [`select`]'s jobs with [`PlannedJob::propensity`] set: the probability that one of the
/// sweep's slots, chosen uniformly, holds the job (`E[1{job ∈ S} / |S|]` over the posterior
/// draws of the picked set `S`; it sums to 1 over the candidates, so a knob's marginal is a
/// probability). Estimated by [`draw_count`] draws from the same posterior, the realized one
/// included (so a picked job's is `> 0`); exact when every candidate runs.
#[must_use]
pub fn select_logged(planned: &[PlannedJob], budget: SweepBudget) -> Vec<PlannedJob> {
    pick(planned, budget)
        .picks
        .into_iter()
        .map(|(i, p)| PlannedJob {
            propensity: Some(p),
            ..planned[i].clone()
        })
        .collect()
}

/// The sweep's whole candidate set for `LedgerRow::candidate_set`, in `planned` order:
/// `[{"name","features","score","selected","propensity"}, ..]`, `propensity` being each
/// candidate's slot probability ([`select_logged`]; 0 for one never drawn), summing to 1.
#[must_use]
pub fn candidate_set_json(planned: &[PlannedJob], budget: SweepBudget) -> String {
    set_json(planned, &pick(planned, budget))
}

/// Per pick (its job name), the candidate set its slot was drawn from: every slot is sampled
/// from the same posterior, so each carries the [`candidate_set_json`] document. Same seed,
/// same picks as [`select_logged`].
#[must_use]
pub fn candidate_sets_json(planned: &[PlannedJob], budget: SweepBudget) -> Vec<(String, String)> {
    let picked = pick(planned, budget);
    let doc = set_json(planned, &picked);
    picked
        .picks
        .iter()
        .map(|&(i, _)| (planned[i].job.name.clone(), doc.clone()))
        .collect()
}

fn set_json(planned: &[PlannedJob], picked: &Picked) -> String {
    use crate::field::WireObject;
    let mut out = String::from("[");
    for (i, p) in planned.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        crate::json::push_str(&mut out, &p.job.name);
        out.push_str(",\"features\":");
        p.features.write_json(&mut out);
        out.push_str(",\"score\":");
        p.score.write_json(&mut out);
        out.push_str(",\"selected\":");
        let selected = picked.picks.iter().any(|(q, _)| *q == i);
        out.push_str(if selected { "true" } else { "false" });
        out.push_str(&format!(",\"propensity\":{}}}", picked.slot[i]));
    }
    out.push(']');
    out
}

/// What [`pick`] chose.
struct Picked {
    /// `(index, slot probability)` in index order.
    picks: Vec<(usize, f64)>,
    /// Every candidate's slot probability.
    slot: Vec<f64>,
}

/// Per candidate, its class's first member: candidates whose jobs train the same model
/// ([`trains_as`]) are one class, one slot per class ([`select`]).
#[must_use]
pub fn sweep_classes(planned: &[PlannedJob]) -> Vec<usize> {
    (0..planned.len())
        .map(|i| {
            (0..i)
                .find(|&j| trains_as(&planned[j].job, &planned[i].job))
                .unwrap_or(i)
        })
        .collect()
}

/// One posterior draw of the heuristic's picks ([`select`]'s Thompson draw): every
/// candidate's value drawn from `state` ([`draw_value`], in `planned` order), then the best
/// `slots` distinct classes (`class` from [`sweep_classes`]) whose class `skip` does not name.
/// Returns the winning members (index order of the draw, not sorted). [`select_logged`]'s
/// draws are these with `skip` naming none; a mixture sweep skips the configs another
/// component already placed.
pub fn thompson_draw(
    planned: &[PlannedJob],
    class: &[usize],
    slots: usize,
    skip: &dyn Fn(usize) -> bool,
    state: &mut u64,
) -> Vec<usize> {
    let values: Vec<f64> = planned.iter().map(|p| draw_value(p, state)).collect();
    let mut order: Vec<usize> = (0..planned.len()).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let mut chosen: Vec<usize> = Vec::with_capacity(slots);
    for i in order {
        if chosen.len() == slots {
            break;
        }
        if !skip(class[i]) && !chosen.iter().any(|&q| class[q] == class[i]) {
            chosen.push(i);
        }
    }
    chosen
}

fn pick(planned: &[PlannedJob], budget: SweepBudget) -> Picked {
    let n = planned.len();
    // Candidates that train the same model share a class, one slot per class, named by its
    // first member: whichever member's draw wins, the class's job runs, so the class's slot
    // probability is the sum over its members and is credited to the first (the others log 0).
    let class = sweep_classes(planned);
    let classes = class.iter().enumerate().filter(|(i, c)| i == *c).count();
    let k = budget.max_jobs.min(classes);
    let mut slot = vec![0.0; n];
    if k == 0 {
        return Picked {
            picks: Vec::new(),
            slot,
        };
    }
    let m = draw_count(k, classes);
    let mut state = budget.seed;
    let mut realized = Vec::new();
    for draw in 0..m {
        let chosen = thompson_draw(planned, &class, k, &|_| false, &mut state);
        for &i in &chosen {
            slot[class[i]] += 1.0 / k as f64;
        }
        if draw == 0 {
            realized.extend(chosen.iter().map(|&i| class[i]));
        }
    }
    for s in &mut slot {
        *s /= m as f64;
    }
    realized.sort_unstable();
    Picked {
        picks: realized.into_iter().map(|i| (i, slot[i])).collect(),
        slot,
    }
}

// ---------------------------------------------------------------------------------------------
// Packed sweep: K candidates in one job over the same loaded shards
// ---------------------------------------------------------------------------------------------

/// Below this many dataset records Mission Control submits a sweep as one packed job
/// ([`pack`]). A candidate trains about `14 · sqrt(90k · n)` record-steps (the recipe's epochs
/// rule): about 1.9M at 200k records, minutes on one GPU, the same order as a job's fixed cost
/// (scheduling, image start, shard staging, lockbox release). Below it that fixed cost dominates
/// and is paid once instead of K times; above it candidates gain more from running in parallel
/// on K nodes than packing saves.
pub const PACK_BELOW_RECORDS: u64 = 200_000;

/// Whether Mission Control packs `dataset`'s sweep: fewer than [`PACK_BELOW_RECORDS`] records
/// and a `watt-train` that implements `--candidates` (the `candidates` row of the wt02 field
/// table is `Trainer`).
#[must_use]
pub fn should_pack(dataset: &DatasetEvent) -> bool {
    dataset.n_records < PACK_BELOW_RECORDS && wt02_supports("candidates")
}

/// `(job, candidate)` of a planner name `<job>-c<i>[-<feature>]`; `(name, None)` otherwise.
fn split_candidate(name: &str) -> (&str, Option<&str>) {
    let tail_ok = |t: &str| {
        let rest = t.trim_start_matches(|c: char| c.is_ascii_digit());
        rest.len() < t.len() && (rest.is_empty() || rest.starts_with('-'))
    };
    match name.rfind("-c") {
        Some(i) if tail_ok(&name[i + 2..]) => (&name[..i], Some(&name[i + 1..])),
        _ => (name, None),
    }
}

/// A job name's root: before any `#candidate`, with the planner's suffixes (`-packed`,
/// `-student`, `-try`, `-c<i>[-feature]`) stripped repeatedly, so a candidate is named by its
/// config and promotions never nest (`x-c17-student-packed#c16-larger-packed-try` → `x`).
pub(crate) fn root_name(name: &str) -> &str {
    let mut n = name.split('#').next().unwrap_or(name);
    loop {
        let before = n;
        for s in ["-packed", "-student", "-try"] {
            n = n.strip_suffix(s).unwrap_or(n);
        }
        // `-c<digits>` or `-c<digits>-<feature>` at the end.
        if let Some(i) = n.rfind("-c") {
            let tail = &n[i + 2..];
            let digits = tail.split('-').next().unwrap_or("");
            let rest = tail.get(digits.len()..).unwrap_or("");
            // Any lowercase tag, not only today's [`Feature`]s: old names keep their root.
            let feature = rest.strip_prefix('-');
            let known =
                feature.is_none_or(|f| !f.is_empty() && f.bytes().all(|b| b.is_ascii_lowercase()));
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && known {
                n = &n[..i];
            }
        }
        if n == before {
            return n;
        }
    }
}

/// `a` and `b` train the same model: equal but for names, artifacts and timeout.
pub(crate) fn trains_as(a: &TrainJobSpec, b: &TrainJobSpec) -> bool {
    let norm = |j: &TrainJobSpec| {
        let mut j = j.clone();
        j.name.clear();
        j.artifact_paths.clear();
        j.timeout_secs = 1;
        if let Some(w) = j.wt02.as_mut() {
            (w.out, w.eval_out) = (None, None);
        }
        j.to_json()
    };
    norm(a) == norm(b)
}

/// Fold selected jobs (e.g. [`select`]'s) into one packed job `<job>-packed`: the first is the
/// base, every job becomes a candidate (its overrides against the base; the first has none, so
/// the base trains as itself) named by its planner suffix (`c0`, `c13-moe`, else `c<k>`), and
/// the timeout is the sum. `None` when they cannot be packed: fewer than 2 or more than
/// [`crate::MAX_PACKED_CANDIDATES`], a non-wt02 job, a difference overrides cannot carry, an
/// invalid candidate, or a student whose teacher is not an existing `r2://` checkpoint (a
/// sibling's output does not exist until the job ends). A student of the current champion
/// packs: its teacher checkpoint already exists.
#[must_use]
pub fn pack(planned: &[&PlannedJob]) -> Option<TrainJobSpec> {
    let k = planned.len();
    if !(2..=crate::MAX_PACKED_CANDIDATES).contains(&k) {
        return None;
    }
    // The base is the first job that distills from nothing: overrides can set `distill_from`
    // but never clear it, so a student as the base would make every candidate distill.
    let lead = planned
        .iter()
        .position(|p| {
            p.job
                .wt02
                .as_ref()
                .is_some_and(|c| c.distill_from.is_none())
        })
        .unwrap_or(0);
    let mut order: Vec<&PlannedJob> = Vec::with_capacity(k);
    order.push(planned[lead]);
    order.extend(
        planned
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != lead)
            .map(|(_, p)| *p),
    );
    let planned = order.as_slice();
    let first = &planned.first()?.job;
    let base = first.wt02.as_ref()?;
    let mut candidates = Vec::with_capacity(k);
    let mut timeout = 0u64;
    for (i, p) in planned.iter().enumerate() {
        let c = p.job.wt02.as_ref()?;
        if c.distill_from
            .as_deref()
            .is_some_and(|t| !t.starts_with("r2://"))
        {
            return None;
        }
        let name = split_candidate(&p.job.name)
            .1
            .map_or_else(|| format!("c{i}"), str::to_string);
        candidates.push(crate::Wt02Overrides::diff(&name, base, c));
        timeout = timeout.saturating_add(p.job.timeout_secs);
    }
    let mut job = first.clone();
    job.name = format!("{}-packed", root_name(&first.name));
    job.timeout_secs = timeout;
    job.artifact_paths = Vec::new();
    let w = job.wt02.as_mut()?;
    (w.out, w.eval_out, w.candidates) = (None, None, candidates);
    job.artifact_paths = job.artifacts();
    job.check_candidates(job.wt02.as_ref()?).ok()?;
    job.candidate_jobs()
        .iter()
        .zip(planned)
        .all(|(c, p)| trains_as(c, &p.job))
        .then_some(job)
}

/// `[{"job":{..},"features":{..},"score":{..}}, ..]`: the `/plan` response.
#[must_use]
pub fn plan_to_json(planned: &[PlannedJob]) -> String {
    let items: Vec<String> = planned.iter().map(PlannedJob::to_json).collect();
    format!("[{}]", items.join(","))
}

/// Strict parse of [`plan_to_json`] output.
///
/// # Errors
/// Malformed JSON, unknown keys, or an invalid job.
pub fn parse_plan(text: &str) -> Result<Vec<PlannedJob>, crate::SchemaError> {
    let err = |m: String| crate::SchemaError::new("plan", "", m);
    let v = crate::json::parse(text).map_err(|e| err(e.to_string()))?;
    <Vec<PlannedJob> as crate::field::FieldValue>::parse(&v).map_err(err)
}

/// Recipe units of a config's size (`None` without hidden and layers).
#[must_use]
pub fn params_of(f: &ConfigFeatures) -> Option<f64> {
    let (h, l) = (f64::from(f.hidden?), f64::from(f.layers?));
    Some(12.0 * l * h * h)
}

/// The latency-bound student of a teacher job (distillation): the derived recipe under the
/// budget, trained from the teacher's checkpoint (`distill_from`). Only students are
/// promotion candidates when a budget exists. A knob `available` lacks is off.
#[must_use]
pub fn student_of(
    teacher: &TrainJobSpec,
    teacher_checkpoint: &str,
    n_records: u64,
    latency_budget_us: u32,
    available: Available,
) -> TrainJobSpec {
    let r = crate::recipe::derive_recipe(
        n_records,
        Some(f64::from(latency_budget_us)),
        crate::recipe::CpuProfile::default(),
    );
    let mut s = teacher.clone();
    s.name = format!("{}-student", root_name(&teacher.name));
    if let Some(c) = s.wt02.as_mut() {
        c.hidden = u32::try_from(r.backbone.hidden).ok();
        c.layers = u32::try_from(r.backbone.layers).ok();
        c.deltanet_heads = u32::try_from(r.backbone.n_heads).ok();
        c.latency_budget_us = Some(latency_budget_us);
        c.distill_from = Some(teacher_checkpoint.to_string());
    }
    let _ = canonicalise(&mut s, ArchIs::Binding, available);
    s
}
