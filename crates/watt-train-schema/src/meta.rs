//! Meta-optimizer over the Watt ledger: ranks candidate training configs by expected
//! chained-Elo gain per GPU-minute using a Gaussian kernel + empirical-Bayes priors.

use crate::control::{DatasetEvent, LedgerRow};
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
        n_records: Option<u64>,
        sim: bool,
        distill: Option<bool>,
        act_teacher: Option<bool>,
        jepa_weight: Option<f64>,
        optimizer: Option<String>,
        no_ref_slots: Option<bool>,
        ref_dropout: Option<f64>,
    }
}

wire_object! {
    /// One past experiment.
    pub struct ExperimentOutcome ("meta.outcome") {
        run_id: String,
        features: ConfigFeatures,
        beat: bool,
        elo_delta: f64,
        gpu_minutes: f64,
    }
}

wire_object! {
    /// A ranked candidate.
    pub struct CandidateScore ("meta.score") {
        index: u64,
        p_beat: f64,
        expected_elo_gain: f64,
        gpu_minutes: f64,
        score: f64,
        evidence: f64,
        prior_weight: Option<f64>,
    }
}

impl ConfigFeatures {
    #[must_use]
    pub fn unknown(mode: &str, n_records: Option<u64>) -> Self {
        Self {
            mode: mode.to_string(),
            n_records,
            ..Self::default()
        }
    }

    /// Parse backfilled ledger `arch` label (e.g. `mingru-h384-l2-loops2-ppo`).
    #[must_use]
    pub fn from_arch_label(label: &str, n_records: Option<u64>) -> Option<Self> {
        let (base, note) = label.split_once(" (").unwrap_or((label, ""));
        let mut parts = base.trim().split('-');
        let arch = parts
            .next()
            .filter(|a| a.chars().take_while(char::is_ascii_alphabetic).count() >= 2)?;
        let mut f = Self::unknown("wt02", n_records);
        f.arch = Some(arch.to_string());
        for p in parts.chain(note.split([' ', ',', ')'])) {
            let (k, v) = p.split_at(
                p.find(|c: char| c.is_ascii_digit() || c == '.')
                    .unwrap_or(p.len()),
            );
            match k {
                "h" | "H=" => f.hidden = v.parse().ok(),
                "l" | "L=" => f.layers = v.parse().ok(),
                "loops" => f.loops = v.parse().ok(),
                "e" | "epochs" => f.epochs = v.parse().ok(),
                "lr" => f.lr = v.parse().ok(),
                "moe" => f.moe_experts = v.parse().ok(),
                "attn" => f.attn_every = v.parse().ok(),
                "seq" => f.seq_len = v.parse().ok(),
                "jepa" => f.jepa_weight = v.parse().ok(),
                "muon" => f.optimizer = Some("muon".to_string()),
                "adamw" => f.optimizer = Some("adamw".to_string()),
                "ppo" => f.mode = "ppo_cabi".to_string(),
                _ => {}
            }
        }
        Some(f)
    }
}

#[must_use]
pub fn features_from_job(job: &TrainJobSpec, n_records: Option<u64>) -> ConfigFeatures {
    let mut f = ConfigFeatures::unknown(job.mode.as_str(), n_records);
    if let Some(c) = &job.wt02 {
        f.arch.clone_from(&c.arch);
        (f.hidden, f.layers, f.lr, f.batch_size, f.epochs, f.loops) = (
            c.hidden,
            c.layers,
            c.lr.map(f64::from),
            c.batch_size,
            c.epochs,
            c.loops,
        );
        (f.moe_experts, f.attn_every, f.seq_len) = (c.moe_experts, c.attn_every, c.seq_len);
        f.sim = c.sim == Some(true);
        f.distill = Some(c.distill_from.is_some());
        f.act_teacher = Some(!c.no_act_teacher);
        f.jepa_weight = c.jepa_weight.filter(|&w| w > 0.0).map(f64::from);
        f.optimizer = c
            .optimizer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("adamw"))
            .map(str::to_ascii_lowercase);
        f.no_ref_slots = (c.no_ref_slots == Some(true)).then_some(true);
        f.ref_dropout = if f.no_ref_slots == Some(true) {
            None
        } else {
            c.ref_dropout.filter(|&d| d > 0.0).map(f64::from)
        };
    } else if let Some(c) = &job.ppo_cabi {
        f.arch.clone_from(&c.arch);
        (f.hidden, f.layers, f.lr, f.loops, f.moe_experts) = (
            c.hidden,
            c.layers,
            c.lr.map(f64::from),
            c.loops,
            c.moe_experts,
        );
    }
    f
}

/// One experiment row of the Watt ledger, flattened for meta-learning.
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerRun<'a> {
    pub row: &'a LedgerRow,
    pub model: String,
    pub features: ConfigFeatures,
    pub gain: Option<f64>,
    pub elo_gain: f64,
}

#[must_use]
pub fn ledger_runs(rows: &[LedgerRow]) -> Vec<LedgerRun<'_>> {
    crate::view::promotion_lifts(rows)
        .into_iter()
        .map(|(row, _, elo_gain)| {
            let features = row
                .job_spec
                .as_deref()
                .and_then(|j| TrainJobSpec::from_json(j).ok())
                .map_or_else(
                    || ConfigFeatures::unknown("", row.rows),
                    |j| features_from_job(&j, row.rows),
                );
            let gain = row
                .score
                .zip(row.incumbent_score.or(row.baseline))
                .map(|(s, b)| crate::view::row_elo(s, row) - crate::view::row_elo(b, row));
            LedgerRun {
                row,
                model: format!("{}/{}", row.project, row.model),
                features,
                gain,
                elo_gain,
            }
        })
        .collect()
}

#[must_use]
pub fn outcomes_from_rows(rows: &[LedgerRow]) -> Vec<ExperimentOutcome> {
    outcomes_from_rows_with(rows, row_features)
}

#[must_use]
pub fn row_features(r: &LedgerRow) -> Option<ConfigFeatures> {
    r.job_spec
        .as_deref()
        .and_then(|j| TrainJobSpec::from_json(j).ok())
        .map(|job| features_from_job(&job, r.rows))
        .or_else(|| ConfigFeatures::from_arch_label(r.arch.as_deref()?, r.rows))
}

#[must_use]
pub fn outcomes_from_rows_with(
    rows: &[LedgerRow],
    features: impl Fn(&LedgerRow) -> Option<ConfigFeatures>,
) -> Vec<ExperimentOutcome> {
    let mut out: Vec<ExperimentOutcome> = Vec::new();
    let mut index = std::collections::HashMap::<String, usize>::new();
    for (r, live, delta) in crate::view::promotion_lifts(rows) {
        let Some(features) = features(r) else {
            continue;
        };
        let id = crate::control::run_key(r);
        let gpu = r.gpu_minutes.unwrap_or(0.0);
        if let Some(&i) = index.get(&id) {
            out[i].beat |= live;
            out[i].elo_delta += delta;
            out[i].gpu_minutes = out[i].gpu_minutes.max(gpu);
        } else {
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
    out
}

fn lg(v: Option<f64>) -> Option<f64> {
    v.filter(|x| *x > 0.0).map(f64::log2)
}

fn vector(f: &ConfigFeatures) -> [Option<f64>; 16] {
    let flag = |b: bool| if b { 2.0 } else { 0.0 };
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
        f.n_records.filter(|n| *n > 0).map(|n| (n as f64).log10()),
        Some(flag(f.sim)),
        f.distill.map(flag),
        f.act_teacher.map(flag),
        Some(flag(f.jepa_weight.is_some_and(|w| w > 0.0))),
        Some(flag(
            f.optimizer
                .as_deref()
                .is_some_and(|o| o.eq_ignore_ascii_case("muon")),
        )),
        Some(flag(f.no_ref_slots == Some(true))),
    ]
}

struct Point<'f> {
    mode: &'f str,
    arch: Option<&'f str>,
    v: [Option<f64>; 16],
}

impl<'f> Point<'f> {
    fn of(f: &'f ConfigFeatures) -> Self {
        Self {
            mode: &f.mode,
            arch: f.arch.as_deref(),
            v: vector(f),
        }
    }

    fn kernel(&self, b: &Point<'_>) -> f64 {
        if self.mode != b.mode {
            return 0.0;
        }
        let mut d2: f64 = self
            .v
            .iter()
            .zip(&b.v)
            .filter_map(|(x, y)| Some(((*x)? - (*y)?).powi(2)))
            .sum();
        if self.arch.is_some() && b.arch.is_some() && self.arch != b.arch {
            d2 += 1.0;
        }
        (-d2 / 2.0).exp()
    }
}

/// Precomputed kernel coordinates for a history of experiments.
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
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prior {
    pub mean: f64,
    pub weight: f64,
}

impl Prior {
    pub const UNIFORM: Self = Self {
        mean: 0.5,
        weight: 2.0,
    };

    #[must_use]
    pub const fn vague(mean: f64) -> Self {
        Self { mean, weight: 1.0 }
    }
}

#[must_use]
pub fn fit_prior(
    history: &[ExperimentOutcome],
    vague: Prior,
    label: impl Fn(&ExperimentOutcome) -> Option<f64>,
) -> Prior {
    Similarity::new(history).fit_priors(&[(vague, &label)])[0]
}

pub type LabelPrior<'a> = (Prior, &'a dyn Fn(&ExperimentOutcome) -> Option<f64>);

/// Reusable leave-one-out kernel sums across growing prefixes of a ledger.
#[derive(Debug, Default)]
pub struct LooSums {
    ids: Vec<String>,
    features: Vec<ConfigFeatures>,
    ys: Vec<Vec<Option<f64>>>,
    loo: Vec<Vec<(f64, f64)>>,
}

impl Similarity<'_> {
    #[must_use]
    pub fn fit_priors(&self, labels: &[LabelPrior<'_>]) -> Vec<Prior> {
        self.fit_priors_from(labels, &mut LooSums::default())
    }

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
        let prefix = m <= n
            && sums.ys.len() == labels.len()
            && history
                .iter()
                .zip(sums.ids.iter().zip(&sums.features))
                .all(|(h, (id, f))| h.run_id == *id && h.features == *f)
            && ys.iter().zip(&sums.ys).all(|(y, old)| {
                y[..m]
                    .iter()
                    .zip(old)
                    .all(|(a, b)| a.map(f64::to_bits) == b.map(f64::to_bits))
            });
        let start = if prefix {
            m
        } else {
            sums.ids.clear();
            sums.features.clear();
            sums.loo = vec![Vec::with_capacity(n); labels.len()];
            0
        };
        sums.loo
            .iter_mut()
            .for_each(|acc| acc.resize(n, (0.0, 0.0)));
        for j in start..n {
            for i in 0..j {
                let k = self.points[i].kernel(&self.points[j]);
                if k < 1e-6 {
                    continue;
                }
                for (y, acc) in ys.iter().zip(&mut sums.loo) {
                    if let (Some(yi), Some(yj)) = (y[i], y[j]) {
                        (acc[i].0, acc[i].1) = (acc[i].0 + k, acc[i].1 + k * yj);
                        (acc[j].0, acc[j].1) = (acc[j].0 + k, acc[j].1 + k * yi);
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
                let pts: Vec<_> = y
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

    #[must_use]
    pub fn expected_label(
        &self,
        candidate: &ConfigFeatures,
        prior: Prior,
        label: impl Fn(&ExperimentOutcome) -> f64,
    ) -> (f64, f64) {
        self.estimate(candidate, prior, |h| Some(label(h)))
    }

    fn estimate(
        &self,
        candidate: &ConfigFeatures,
        prior: Prior,
        label: impl Fn(&ExperimentOutcome) -> Option<f64>,
    ) -> (f64, f64) {
        let c = Point::of(candidate);
        let (sw, sy) = self
            .points
            .iter()
            .zip(self.history)
            .filter_map(|(p, h)| {
                let w = c.kernel(p);
                (w >= 1e-6).then_some(())?;
                Some((w, label(h).filter(|y| y.is_finite())?))
            })
            .fold((0.0, 0.0), |(sw, sy), (w, y)| (sw + w, sy + w * y));
        let d = prior.weight + sw;
        (
            if d > 0.0 {
                (prior.weight * prior.mean + sy) / d
            } else {
                prior.mean
            },
            sw,
        )
    }
}

fn fit_weight(vague: Prior, loo: &[(f64, f64, f64)]) -> Prior {
    if loo.is_empty() {
        return vague;
    }
    let sum: f64 = loo.iter().map(|(_, _, y)| y).sum();
    let mean = (vague.weight * vague.mean + sum) / (vague.weight + loo.len() as f64);
    let weight = |t: f64| t / (1.0 - t);
    let err = |t: f64| -> f64 {
        let pw = weight(t);
        loo.iter()
            .map(|(w, s, y)| {
                let p = if pw + w > 0.0 {
                    (pw * mean + s) / (pw + w)
                } else {
                    mean
                };
                (y - p).powi(2)
            })
            .sum()
    };
    let g = (5f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (0.0f64, 1.0f64);
    let (mut c, mut d) = (b - g, a + g);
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

#[must_use]
pub fn expected_label(
    history: &[ExperimentOutcome],
    candidate: &ConfigFeatures,
    prior: Prior,
    label: impl Fn(&ExperimentOutcome) -> f64,
) -> (f64, f64) {
    Similarity::new(history).expected_label(candidate, prior, label)
}

#[must_use]
pub fn p_label(
    history: &[ExperimentOutcome],
    candidate: &ConfigFeatures,
    label: impl Fn(&ExperimentOutcome) -> bool,
) -> (f64, f64) {
    let f = |h: &ExperimentOutcome| f64::from(u8::from(label(h)));
    let sim = Similarity::new(history);
    let prior = sim.fit_priors(&[(Prior::UNIFORM, &|h| Some(f(h)))])[0];
    sim.expected_label(candidate, prior, f)
}

#[must_use]
pub fn rank_candidates(
    history: &[ExperimentOutcome],
    candidates: &[ConfigFeatures],
) -> Vec<CandidateScore> {
    let beat = |h: &ExperimentOutcome| Some(f64::from(u8::from(h.beat)));
    let win = |h: &ExperimentOutcome| (h.beat && h.elo_delta > 0.0).then_some(h.elo_delta);
    let cost = |h: &ExperimentOutcome| (h.gpu_minutes > 0.0).then_some(h.gpu_minutes);
    let sim = Similarity::new(history);
    let [p_prior, win_prior, cost_prior] = sim.fit_priors(&[
        (Prior::UNIFORM, &beat),
        (Prior::vague(1.0), &win),
        (Prior::vague(1.0), &cost),
    ])[..] else {
        unreachable!()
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
                score: p_beat * expected_elo_gain,
                evidence,
                prior_weight: Some(p_prior.weight),
            }
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

/// First job for a project with no incumbent, derived from dataset size and latency budget.
#[must_use]
pub fn base_job(dataset: &DatasetEvent, latency_budget_us: Option<u32>) -> TrainJobSpec {
    let r = crate::recipe::derive_recipe(
        dataset.n_records,
        latency_budget_us.map(f64::from),
        crate::recipe::CpuProfile::default(),
    );
    let b = r.backbone;
    let mut job = TrainJobSpec::wt02_default(&dataset.project);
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
        c.group_by_tenant = Some(true);
        c.latency_budget_us = latency_budget_us;
        c.val_from_ms = Some(dataset.val_from_ms);
        c.spec.clone_from(&dataset.spec_ref);
    }
    job
}

#[must_use]
pub fn job_from_features(
    base: &TrainJobSpec,
    f: &ConfigFeatures,
    available: Available,
) -> TrainJobSpec {
    let mut job = base.clone();
    write_features(&mut job, f);
    canonicalise(&mut job, true, available);
    job
}

fn write_features(job: &mut TrainJobSpec, f: &ConfigFeatures) {
    if let Some(c) = job.wt02.as_mut() {
        if f.distill == Some(false) {
            c.distill_from = None;
        }
        c.arch.clone_from(&f.arch);
        (c.hidden, c.layers, c.lr, c.batch_size, c.epochs, c.loops) = (
            f.hidden,
            f.layers,
            f.lr.map(|v| v as f32),
            f.batch_size,
            f.epochs,
            f.loops,
        );
        (c.moe_experts, c.attn_every, c.seq_len) = (f.moe_experts, f.attn_every, f.seq_len);
        c.sim = f.sim.then_some(true);
        if let Some(t) = f.act_teacher {
            c.no_act_teacher = !t;
        }
        c.jepa_weight = f.jepa_weight.filter(|&w| w > 0.0).map(|w| w as f32);
        c.optimizer.clone_from(&f.optimizer);
        if !c
            .optimizer
            .as_deref()
            .is_some_and(|o| o.eq_ignore_ascii_case("muon"))
        {
            c.muon_lr = None;
        }
        c.no_ref_slots = (f.no_ref_slots == Some(true)).then_some(true);
        c.ref_dropout = if c.no_ref_slots == Some(true) {
            None
        } else {
            f.ref_dropout.filter(|&d| d > 0.0).map(|d| d as f32)
        };
        c.deltanet_heads = f
            .hidden
            .map(|h| crate::recipe::heads_for(h as usize) as u32);
        c.moe_top_k = c.moe_experts.and(c.moe_top_k.or(Some(2)));
        if c.attn_every.is_none() {
            c.attn_window = None;
        }
    } else if let Some(c) = job.ppo_cabi.as_mut() {
        c.arch.clone_from(&f.arch);
        (c.hidden, c.layers, c.lr, c.loops, c.moe_experts) = (
            f.hidden,
            f.layers,
            f.lr.map(|v| v as f32),
            f.loops,
            f.moe_experts,
        );
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Available {
    pub simulator: bool,
    pub muon: bool,
    pub refs: bool,
}

pub(crate) fn canonicalise(job: &mut TrainJobSpec, binding_arch: bool, available: Available) {
    if let Some(c) = job.wt02.as_mut() {
        if !available.simulator {
            c.sim = None;
            c.sim_acts = None;
        } else if c.sim != Some(true) {
            c.sim_acts = None;
        }
        if !available.muon {
            c.optimizer = None;
            c.muon_lr = None;
        } else if let Some(opt) = c.optimizer.as_deref() {
            let opt = opt.trim();
            if opt.is_empty() || opt.eq_ignore_ascii_case("adamw") {
                c.optimizer = None;
                c.muon_lr = None;
            } else {
                c.optimizer = Some(opt.to_ascii_lowercase());
            }
        }
        if !available.refs {
            c.no_ref_slots = None;
            c.ref_dropout = None;
        } else {
            if c.no_ref_slots == Some(false) {
                c.no_ref_slots = None;
            }
            if c.no_ref_slots == Some(true) {
                c.ref_dropout = None;
            }
        }
        c.enforce_constraints(binding_arch);
        let a = c.arch.clone();
        c.drop_unread(a.as_deref());
    }
    if let Some(c) = job.ppo_cabi.as_mut() {
        let a = c.arch.clone();
        c.drop_unread(a.as_deref());
    }
}

fn round32(h: f64) -> u32 {
    ((h / 32.0).round() as u32 * 32).clamp(
        crate::recipe::MIN_HIDDEN as u32,
        crate::recipe::MAX_HIDDEN as u32,
    )
}

#[must_use]
pub fn plan_grid(base: &ConfigFeatures, latency_budget_us: Option<u32>) -> Vec<ConfigFeatures> {
    let mut out = vec![base.clone()];
    let mut push = |c: ConfigFeatures| {
        if !out.contains(&c) {
            out.push(c);
        }
    };
    let with = |f: &dyn Fn(&mut ConfigFeatures)| {
        let mut c = base.clone();
        f(&mut c);
        c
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
        [
            base.hidden
                .map(|h| with(&|c| c.hidden = Some(round32(f64::from(h) * s)))),
            base.layers.map(|l| with(&|c| c.layers = Some(one(l)))),
            base.lr
                .map(|v| with(&|c| c.lr = Some(if up { v * 2.0 } else { v / 2.0 }))),
            base.batch_size.map(|b| {
                with(&|c| {
                    c.batch_size = Some(twice(b));
                    if let Some(lr) = c.lr {
                        c.lr = Some((lr * s).min(crate::recipe::MAX_LR));
                    }
                })
            }),
            base.epochs.map(|e| with(&|c| c.epochs = Some(half(e)))),
            base.loops.map(|l| {
                with(&|c| c.loops = u8::try_from(one(u32::from(l))).ok().or(Some(u8::MAX)))
            }),
            base.seq_len.map(|q| with(&|c| c.seq_len = Some(twice(q)))),
        ]
        .into_iter()
        .flatten()
        .for_each(&mut push);
    }
    push(if base.moe_experts.is_some() {
        with(&|c| c.moe_experts = None)
    } else {
        moe_on(base)
    });
    push(with(&|c| {
        c.attn_every = if base.attn_every.is_some() {
            None
        } else {
            base.layers
        }
    }));
    push(with(&|c| {
        c.loops = Some(if base.loops.unwrap_or(1) > 1 { 1 } else { 2 })
    }));
    push(jepa_toggle(base));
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
        c.no_ref_slots = None;
        (c.lr, c.epochs) = (Some(r.lr), Some(r.epochs));
        push(c.clone());
        let mut m = c;
        m.arch = Some("mingru".to_string());
        m.hidden = Some(round32(r.backbone.hidden as f64 * 3f64.sqrt()));
        (m.layers, m.loops, m.moe_experts, m.attn_every) = (Some(2), Some(2), None, None);
        push(m);
    }
    out
}

fn moe_on(f: &ConfigFeatures) -> ConfigFeatures {
    ConfigFeatures {
        arch: Some("deltanet".to_string()),
        moe_experts: Some(f.moe_experts.unwrap_or(4)),
        ..f.clone()
    }
}

fn jepa_toggle(f: &ConfigFeatures) -> ConfigFeatures {
    ConfigFeatures {
        jepa_weight: if f.jepa_weight.is_some_and(|w| w > 0.0) {
            None
        } else {
            Some(0.1)
        },
        ..f.clone()
    }
}

fn muon_toggle(f: &ConfigFeatures) -> ConfigFeatures {
    let is_muon = f
        .optimizer
        .as_deref()
        .is_some_and(|o| o.eq_ignore_ascii_case("muon"));
    ConfigFeatures {
        optimizer: if is_muon {
            None
        } else {
            Some("muon".to_string())
        },
        ..f.clone()
    }
}

fn refs_toggle(f: &ConfigFeatures) -> ConfigFeatures {
    let refs_off = f.no_ref_slots == Some(true);
    ConfigFeatures {
        no_ref_slots: if refs_off { None } else { Some(true) },
        ref_dropout: if refs_off { f.ref_dropout } else { None },
        ..f.clone()
    }
}

fn ref_dropout_toggle(f: &ConfigFeatures) -> ConfigFeatures {
    ConfigFeatures {
        ref_dropout: if f.ref_dropout.is_some_and(|d| d > 0.0) {
            None
        } else {
            Some(0.25)
        },
        ..f.clone()
    }
}

wire_object! {
    /// One ranked candidate job.
    pub struct PlannedJob ("plan") {
        job: TrainJobSpec,
        features: ConfigFeatures,
        score: CandidateScore,
        propensity: Option<f64>,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    Distill,
    Moe,
    Larger,
    Jepa,
    Muon,
    Refs,
    Sim,
}

impl Feature {
    pub const ALL: [Self; 7] = [
        Self::Distill,
        Self::Moe,
        Self::Larger,
        Self::Jepa,
        Self::Muon,
        Self::Refs,
        Self::Sim,
    ];

    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Distill => "distill",
            Self::Moe => "moe",
            Self::Larger => "larger",
            Self::Jepa => "jepa",
            Self::Muon => "muon",
            Self::Refs => "refs",
            Self::Sim => "sim",
        }
    }

    #[must_use]
    pub fn of(job: &TrainJobSpec) -> Option<Self> {
        Self::of_name(&job.name)
    }

    #[must_use]
    pub fn of_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| {
            name.strip_suffix(f.suffix())
                .is_some_and(|n| n.ends_with('-'))
        })
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PlanInputs<'a> {
    pub teacher_checkpoint: Option<&'a str>,
    pub teacher_schema_hash: Option<&'a str>,
    /// `Some(false)` when shared head/`Act` reward semantics or lockbox changed so distilling
    /// from the old champion would transfer stale targets. `None` = compatible.
    pub teacher_semantics_compat: Option<bool>,
    /// `Some(false)` when the incumbent champion is unhealthy (e.g. negative OPE or below
    /// baseline on its primary head). `None` = healthy.
    pub teacher_healthy: Option<bool>,
    /// Configs already evaluated on the current `(spec_version, dataset_version)` so repeat
    /// sweeps avoid wasting GPU budget re-running identical losing candidates.
    pub tried_on_dataset: &'a [ConfigFeatures],
    pub latency_budget_us: Option<u32>,
    pub ranker: Option<Ranker<'a>>,
    pub simulator_available: bool,
    pub act_teacher: bool,
    /// Enable `Feature::Muon` (`--optimizer muon`) A/B candidates when the deployed trainer
    /// capability stamp advertises `wt02.optimizer`. Defaults to `false` for pre-Muon trainers.
    pub muon_available: bool,
    /// Enable `Feature::Refs` (`--no-ref-slots` A/B toggle) when the project spec declares
    /// `ref_slots` and the trainer supports `--no-ref-slots` / `--ref-dropout`.
    pub refs_available: bool,
}

impl PlanInputs<'_> {
    #[must_use]
    pub const fn available(&self) -> Available {
        Available {
            simulator: self.simulator_available,
            muon: self.muon_available,
            refs: self.refs_available,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Ranker<'a>(pub &'a dyn Fn(&[ConfigFeatures]) -> Vec<f64>);

impl std::fmt::Debug for Ranker<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Ranker(..)")
    }
}

#[must_use]
pub fn plan(
    base: &TrainJobSpec,
    history: &[ExperimentOutcome],
    dataset: Option<&DatasetEvent>,
) -> Vec<PlannedJob> {
    plan_with(base, history, dataset, PlanInputs::default())
}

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
            if let Some(f) = base_job(d, c.latency_budget_us).wt02 {
                (c.val_from_ms, c.spec) = (f.val_from_ms, f.spec);
                if let (Some(cur_ep), Some(fresh_ep)) = (c.epochs, f.epochs) {
                    if cur_ep < fresh_ep / 2 {
                        c.epochs = Some(fresh_ep);
                        let target_lr = c
                            .hidden
                            .map(|h| crate::recipe::lr_for(h as usize) as f32)
                            .or(f.lr);
                        if let (Some(cur_lr), Some(lr)) = (c.lr, target_lr) {
                            if cur_lr < lr * 0.5 {
                                c.lr = Some(lr);
                            }
                        }
                    }
                }
            }
        }
    }
    if !simulator_available {
        if let Some(c) = base.wt02.as_mut() {
            c.sim = None;
            c.sim_acts = None;
        }
    }
    base
}

#[must_use]
pub fn plan_with(
    base: &TrainJobSpec,
    history: &[ExperimentOutcome],
    dataset: Option<&DatasetEvent>,
    inputs: PlanInputs<'_>,
) -> Vec<PlannedJob> {
    let available = inputs.available();
    let mut base = refresh_base(base, dataset, inputs.simulator_available);
    canonicalise(&mut base, true, available);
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
    add(jepa_toggle(&feats), Some(Feature::Jepa));
    if let Some(h) = feats.hidden {
        let new_h = round32(f64::from(h) * 2.0);
        let scaled_lr = feats.lr.map(|lr| {
            let ratio = crate::recipe::lr_for(new_h as usize) / crate::recipe::lr_for(h as usize);
            (lr * ratio).min(crate::recipe::MAX_LR)
        });
        add(
            ConfigFeatures {
                arch: Some("deltanet".to_string()),
                hidden: Some(new_h),
                lr: scaled_lr,
                ..feats.clone()
            },
            Some(Feature::Larger),
        );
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
    if inputs.simulator_available {
        add(
            ConfigFeatures {
                sim: !feats.sim,
                ..feats.clone()
            },
            Some(Feature::Sim),
        );
    }
    if inputs.muon_available {
        add(muon_toggle(&feats), Some(Feature::Muon));
    }
    if inputs.refs_available {
        add(refs_toggle(&feats), Some(Feature::Refs));
        if feats.no_ref_slots != Some(true) {
            add(ref_dropout_toggle(&feats), None);
        }
    }
    let same_schema = match (inputs.teacher_schema_hash, dataset) {
        (Some(t), Some(d)) => {
            t.trim().parse::<u64>().ok()
                == u64::from_str_radix(d.schema_hash.trim().trim_start_matches("0x"), 16).ok()
        }
        _ => true,
    };
    let teacher_ok = same_schema
        && inputs.teacher_semantics_compat != Some(false)
        && inputs.teacher_healthy != Some(false);
    let teacher = base
        .wt02
        .as_ref()
        .and(inputs.teacher_checkpoint)
        .filter(|_| teacher_ok);
    let mut fixed: Vec<(usize, TrainJobSpec)> = Vec::new();
    let mut distill_ft_job: Option<TrainJobSpec> = None;
    if let Some(ckpt) = teacher {
        let full = distill_of(&base, ckpt, available);
        candidates.push(features_from_job(&full, feats.n_records));
        tags.push(Some(Feature::Distill));
        fixed.push((candidates.len() - 1, full));
        let ft = distill_ft_of(&base, ckpt, available);
        candidates.push(features_from_job(&ft, feats.n_records));
        tags.push(None);
        distill_ft_job = Some(ft.clone());
        fixed.push((candidates.len() - 1, ft));
        if let (Some(n), Some(lat)) = (feats.n_records, inputs.latency_budget_us.or(latency)) {
            let s = student_of(&base, ckpt, n, lat, available);
            candidates.push(features_from_job(&s, Some(n)));
            tags.push(Some(Feature::Distill));
            fixed.push((candidates.len() - 1, s));
        }
        if inputs.simulator_available {
            let ba = distill_sim_of(&base, ckpt, available);
            candidates.push(features_from_job(&ba, feats.n_records));
            tags.push(None);
            fixed.push((candidates.len() - 1, ba));
        }
    }
    let mut entries: Vec<(TrainJobSpec, ConfigFeatures, Option<Feature>)> =
        Vec::with_capacity(candidates.len());
    let canon_base = job_from_features(&base, &feats, available);
    for (i, (f, tag)) in candidates.iter().zip(&tags).enumerate() {
        let job = match fixed.iter().find(|(fi, _)| *fi == i) {
            Some((_, s)) => s.clone(),
            None if *f == feats => canon_base.clone(),
            None => {
                let mut j = base.clone();
                write_features(&mut j, f);
                canonicalise(&mut j, false, available);
                j
            }
        };
        if let Some(e) = entries.iter_mut().find(|(j, _, _)| trains_as(j, &job)) {
            e.2 = e.2.or(*tag);
        } else {
            entries.push((job.clone(), features_from_job(&job, feats.n_records), *tag));
        }
    }
    if !inputs.tried_on_dataset.is_empty() && entries.len() > 1 {
        let untried: Vec<_> = entries
            .iter()
            .filter(|(_, f, _)| !inputs.tried_on_dataset.contains(f))
            .cloned()
            .collect();
        if !untried.is_empty() {
            entries = untried;
        }
    }
    let canon: Vec<ConfigFeatures> = entries.iter().map(|(_, f, _)| f.clone()).collect();
    let mut ranked = rank_candidates(history, &canon);
    if let Some(Ranker(score_of)) = inputs.ranker {
        let ext = score_of(&canon);
        for s in &mut ranked {
            s.score = usize::try_from(s.index)
                .ok()
                .and_then(|i| ext.get(i).copied())
                .filter(|v| v.is_finite())
                .unwrap_or(f64::NEG_INFINITY);
        }
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
    let mut next_slot = 1usize;
    if let Some(ft) = distill_ft_job.as_ref() {
        if let Some(pos) = ranked.iter().position(|s| {
            usize::try_from(s.index)
                .ok()
                .and_then(|i| entries.get(i))
                .is_some_and(|(j, _, _)| trains_as(j, ft))
        }) {
            if pos > 1 {
                let s_top = ranked[0].score;
                let mut item = ranked.remove(pos);
                if s_top.is_finite() && item.score < s_top {
                    item.score = s_top;
                }
                let dst = next_slot.min(ranked.len());
                ranked.insert(dst, item);
                next_slot += 1;
            } else if pos == 1 {
                let s_top = ranked[0].score;
                if s_top.is_finite() && ranked[1].score < s_top {
                    ranked[1].score = s_top;
                }
                next_slot += 1;
            }
        }
    }
    promote_untried_frontiers(&mut ranked, &entries, &feats, &inputs, next_slot);
    let root = root_name(&base.name);
    ranked
        .into_iter()
        .filter_map(|score| {
            let i = usize::try_from(score.index).ok()?;
            let (job, features, tag) = entries.get(i)?;
            let mut job = job.clone();
            job.name = match tag {
                Some(t) => format!("{root}-c{i}-{}", t.suffix()),
                None => format!("{root}-c{i}"),
            };
            Some(PlannedJob {
                job,
                features: features.clone(),
                score,
                propensity: None,
            })
        })
        .collect()
}

/// Guarantee untried frontier toggles (`JEPA`, `Muon` when `muon_available`, and `sim=true` when
/// `simulator_available`) land in slots `1..=4` (right after `#0`) with score lifted to `#0`'s
/// floor whenever the current dataset has zero tried runs for that frontier, so standard 8–9
/// candidate sweeps always test them instead of burying them at `#18/23`.
fn promote_untried_frontiers(
    ranked: &mut Vec<CandidateScore>,
    entries: &[(TrainJobSpec, ConfigFeatures, Option<Feature>)],
    base: &ConfigFeatures,
    inputs: &PlanInputs<'_>,
    start_slot: usize,
) {
    if ranked.len() <= 1 {
        return;
    }
    let has_jepa = |f: &ConfigFeatures| f.jepa_weight.is_some_and(|w| w > 0.0);
    let has_muon = |f: &ConfigFeatures| {
        f.optimizer
            .as_deref()
            .is_some_and(|o| o.eq_ignore_ascii_case("muon"))
    };
    let untried_jepa = !has_jepa(base) && !inputs.tried_on_dataset.iter().any(has_jepa);
    let untried_muon =
        inputs.muon_available && !has_muon(base) && !inputs.tried_on_dataset.iter().any(has_muon);
    let untried_sim =
        inputs.simulator_available && !base.sim && !inputs.tried_on_dataset.iter().any(|f| f.sim);
    let base_refs_off = base.no_ref_slots == Some(true);
    let untried_refs = inputs.refs_available
        && !inputs
            .tried_on_dataset
            .iter()
            .any(|f| (f.no_ref_slots == Some(true)) != base_refs_off);

    type FrontierMatch = fn(&ConfigFeatures, Option<Feature>) -> bool;
    let s_top = ranked[0].score;
    let mut next_slot = start_slot;
    let max_slot = start_slot + 3;
    let checks: [(bool, FrontierMatch); 4] = [
        (untried_jepa, |f, tag| {
            tag == Some(Feature::Jepa) && f.jepa_weight.is_some_and(|w| w > 0.0)
        }),
        (untried_muon, |f, tag| {
            tag == Some(Feature::Muon)
                && f.optimizer
                    .as_deref()
                    .is_some_and(|o| o.eq_ignore_ascii_case("muon"))
        }),
        (untried_sim, |f, tag| tag == Some(Feature::Sim) && f.sim),
        (untried_refs, |_, tag| tag == Some(Feature::Refs)),
    ];
    for (needed, matches) in checks {
        if !needed || next_slot >= ranked.len() || next_slot > max_slot {
            continue;
        }
        let pos = ranked.iter().position(|s| {
            usize::try_from(s.index)
                .ok()
                .and_then(|i| entries.get(i))
                .is_some_and(|(_, f, tag)| matches(f, *tag))
        });
        let Some(pos) = pos else {
            continue;
        };
        if pos == 0 {
            continue;
        }
        let mut item = ranked.remove(pos);
        if s_top.is_finite() && item.score < s_top {
            item.score = s_top;
        }
        let dst = next_slot.min(ranked.len());
        ranked.insert(dst, item);
        next_slot += 1;
    }
}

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

#[must_use]
pub fn over_budget(job: &TrainJobSpec, n_records: Option<u64>, budget_us: u32) -> bool {
    job_step_us(job, n_records).is_none_or(|us| us > f64::from(budget_us))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SweepBudget {
    pub max_jobs: usize,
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

pub(crate) fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn unit(state: &mut u64) -> f64 {
    ((splitmix(state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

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

fn draw_value(p: &PlannedJob, state: &mut u64) -> f64 {
    let s = p.score.score;
    if !s.is_finite() {
        return f64::NEG_INFINITY;
    }
    let (q, n) = (
        p.score.p_beat,
        p.score.prior_weight.unwrap_or(0.0) + p.score.evidence,
    );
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

/// Thompson-sampled sweep picks with per-slot propensities.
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

#[must_use]
pub fn candidate_set_json(planned: &[PlannedJob], budget: SweepBudget) -> String {
    set_json(planned, &pick(planned, budget))
}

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
        let selected = picked.picks.iter().any(|(q, _)| *q == i);
        out.push_str(&format!(
            ",\"selected\":{selected},\"propensity\":{}}}",
            picked.slot[i]
        ));
    }
    out.push(']');
    out
}

struct Picked {
    picks: Vec<(usize, f64)>,
    slot: Vec<f64>,
}

fn pick(planned: &[PlannedJob], budget: SweepBudget) -> Picked {
    let n = planned.len();
    let class: Vec<usize> = (0..n)
        .map(|i| {
            (0..i)
                .find(|&j| trains_as(&planned[j].job, &planned[i].job))
                .unwrap_or(i)
        })
        .collect();
    let classes = class.iter().enumerate().filter(|(i, c)| i == *c).count();
    let k = budget.max_jobs.min(classes);
    let mut slot = vec![0.0; n];
    if k == 0 {
        return Picked {
            picks: Vec::new(),
            slot,
        };
    }
    let m = if k >= classes {
        1
    } else {
        let p0 = k as f64 / classes as f64;
        ((1.0 - p0) / p0.powi(3)).ceil() as usize
    };
    let mut state = budget.seed;
    let mut realized = Vec::new();
    for draw in 0..m {
        let values: Vec<f64> = planned.iter().map(|p| draw_value(p, &mut state)).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        let mut chosen = Vec::with_capacity(k);
        for i in order {
            if chosen.len() == k {
                break;
            }
            if !chosen.iter().any(|&q| class[q] == class[i]) {
                chosen.push(i);
                slot[class[i]] += 1.0 / k as f64;
            }
        }
        if draw == 0 {
            realized.extend(chosen.iter().map(|&i| class[i]));
        }
    }
    slot.iter_mut().for_each(|s| *s /= m as f64);
    realized.sort_unstable();
    Picked {
        picks: realized.into_iter().map(|i| (i, slot[i])).collect(),
        slot,
    }
}

pub const PACK_BELOW_RECORDS: u64 = 200_000;

#[must_use]
pub fn should_pack(dataset: &DatasetEvent) -> bool {
    dataset.n_records < PACK_BELOW_RECORDS
}

pub(crate) fn root_name(name: &str) -> &str {
    let mut n = name.split('#').next().unwrap_or(name);
    loop {
        let before = n;
        for s in ["-packed", "-student", "-try"] {
            n = n.strip_suffix(s).unwrap_or(n);
        }
        if let Some(i) = n.rfind("-c") {
            let tail = &n[i + 2..];
            let (digits, rest) = tail
                .split_once('-')
                .map_or((tail, None), |(d, f)| (d, Some(f)));
            let tag_ok =
                rest.is_none_or(|f| !f.is_empty() && f.bytes().all(|b| b.is_ascii_lowercase()));
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && tag_ok {
                n = &n[..i];
            }
        }
        if n == before {
            return n;
        }
    }
}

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

/// Fold selected wt02 jobs into one packed job `<root>-packed`.
#[must_use]
pub fn pack(planned: &[&PlannedJob]) -> Option<TrainJobSpec> {
    let k = planned.len();
    if !(2..=crate::MAX_PACKED_CANDIDATES).contains(&k) {
        return None;
    }
    let lead = planned
        .iter()
        .position(|p| {
            p.job
                .wt02
                .as_ref()
                .is_some_and(|c| c.distill_from.is_none())
        })
        .unwrap_or(0);
    let mut order = Vec::with_capacity(k);
    order.push(planned[lead]);
    order.extend(
        planned
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != lead)
            .map(|(_, p)| *p),
    );
    let first = &order.first()?.job;
    let base = first.wt02.as_ref()?;
    let (mut candidates, mut timeout) = (Vec::with_capacity(k), 0u64);
    for (i, p) in order.iter().enumerate() {
        let c = p.job.wt02.as_ref()?;
        if c.distill_from
            .as_deref()
            .is_some_and(|t| !t.starts_with("r2://"))
        {
            return None;
        }
        let name = p
            .job
            .name
            .rfind("-c")
            .map(|idx| &p.job.name[idx + 1..])
            .filter(|t| {
                let r = t[1..].trim_start_matches(|ch: char| ch.is_ascii_digit());
                r.len() < t.len() - 1 && (r.is_empty() || r.starts_with('-'))
            })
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
        .zip(&order)
        .all(|(c, p)| trains_as(c, &p.job))
        .then_some(job)
}

#[must_use]
pub fn plan_to_json(planned: &[PlannedJob]) -> String {
    format!(
        "[{}]",
        planned
            .iter()
            .map(PlannedJob::to_json)
            .collect::<Vec<_>>()
            .join(",")
    )
}

pub fn parse_plan(text: &str) -> Result<Vec<PlannedJob>, crate::SchemaError> {
    let err = |m: String| crate::SchemaError::new("plan", "", m);
    let v = crate::json::parse(text).map_err(|e| err(e.to_string()))?;
    <Vec<PlannedJob> as crate::field::FieldValue>::parse(&v).map_err(err)
}

#[must_use]
pub fn params_of(f: &ConfigFeatures) -> Option<f64> {
    let (h, l) = (f64::from(f.hidden?), f64::from(f.layers?));
    Some(12.0 * l * h * h)
}

/// Champion-width distillation candidate: keeps `base`'s architecture and capacity while
/// distilling from `teacher_checkpoint` (e.g. across additive schema changes where cold-start
/// cannot warm-start weights and a latency-shrunk student would drop capacity).
#[must_use]
pub fn distill_of(
    base: &TrainJobSpec,
    teacher_checkpoint: &str,
    available: Available,
) -> TrainJobSpec {
    let mut s = base.clone();
    s.name = format!("{}-student", root_name(&base.name));
    if let Some(c) = s.wt02.as_mut() {
        c.distill_from = Some(teacher_checkpoint.to_string());
    }
    canonicalise(&mut s, true, available);
    s
}

/// Low-LR, data-scaled fine-tune distillation candidate: keeps `base`'s architecture and
/// capacity while gently distilling from `teacher_checkpoint` (`lr = base.lr * 0.4`,
/// `epochs = (base.epochs / 2).clamp(2, 8)`), scaling cleanly from small to multi-million-row
/// corpora instead of hardcoding fixed epochs/LR.
#[must_use]
pub fn distill_ft_of(
    base: &TrainJobSpec,
    teacher_checkpoint: &str,
    available: Available,
) -> TrainJobSpec {
    let mut s = distill_of(base, teacher_checkpoint, available);
    if let Some(c) = s.wt02.as_mut() {
        if let Some(lr) = c.lr {
            c.lr = Some(lr * 0.4);
        }
        if let Some(muon_lr) = c.muon_lr {
            c.muon_lr = Some(muon_lr * 0.4);
        }
        if let Some(ep) = c.epochs {
            c.epochs = Some((ep / 2).clamp(2, 8));
        }
    }
    canonicalise(&mut s, true, available);
    s
}

/// Born-Again Closed-Loop RL candidate: distills from `teacher_checkpoint` (e.g. a Gen N
/// `WTENS01` ensemble) and runs closed-loop simulator PPO (`sim = Some(true)`) in one job.
#[must_use]
pub fn distill_sim_of(
    base: &TrainJobSpec,
    teacher_checkpoint: &str,
    available: Available,
) -> TrainJobSpec {
    let mut s = distill_of(base, teacher_checkpoint, available);
    if let Some(c) = s.wt02.as_mut() {
        c.sim = Some(true);
    }
    canonicalise(&mut s, true, available);
    s
}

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
    canonicalise(&mut s, true, available);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_distinguishes_distill() {
        let mut base = ConfigFeatures::unknown("wt02", Some(10_000));
        base.arch = Some("deltanet".into());
        base.hidden = Some(128);
        base.layers = Some(2);
        base.loops = Some(2);
        base.distill = Some(false);

        let mut distilled = base.clone();
        distilled.distill = Some(true);
        let k_distill = Point::of(&base).kernel(&Point::of(&distilled));
        assert!(
            k_distill < 1.0 && (k_distill - (-2.0_f64).exp()).abs() < 1e-12,
            "distill must separate configs: {k_distill}"
        );

        let history = vec![
            ExperimentOutcome {
                run_id: "d-win".into(),
                features: distilled.clone(),
                beat: true,
                elo_delta: 40.0,
                gpu_minutes: 5.0,
            },
            ExperimentOutcome {
                run_id: "b-lose".into(),
                features: base.clone(),
                beat: false,
                elo_delta: 0.0,
                gpu_minutes: 5.0,
            },
        ];
        let ranked = rank_candidates(&history, &[base.clone(), distilled]);
        assert_eq!(ranked[0].index, 1);
        assert!(ranked[0].p_beat > ranked[1].p_beat);
    }
}
