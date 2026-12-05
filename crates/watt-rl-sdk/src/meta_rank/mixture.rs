//! A sweep whose slots two policies fill, and each trained config's exact propensity under
//! that mixture ([`mixture_sweep`]).
//!
//! The sweep has `K` slots ([`SweepBudget::max_jobs`]). Meta takes `k_m` iid draws from its
//! act ([`Proposer::draw`]); a config drawn twice trains once, so Meta places the distinct set
//! `M`. The heuristic fills the other `K − |M|` slots with its Thompson draw
//! ([`thompson_draw`]), skipping the configs Meta placed, so no slot is wasted on a duplicate
//! and every config trains at most once: the trained set is `S = M ∪ H`.
//!
//! A config's logged propensity is `ρ(c) = P(c ∈ S) / E|S|`: the probability that a uniformly
//! chosen trained slot holds it, summing to 1 over configs (as [`select_logged`]'s). It reduces
//! to each component alone: with no Meta slot it is [`select_logged`]'s slot probability
//! (the same draws, seed for seed), and with one Meta slot and no heuristic it is the draw's
//! own propensity. Its per-factor propensities, in the act's factor order, are the
//! conditionals of the same mixture: `ρ(c_j | c_{<j}) = m(c_{≤j}) / m(c_{<j})`, `m(A)` the
//! expected number of trained configs whose effective choices on factors `0..=j` equal `c`'s
//! (the last level: `c` itself), so their product is `ρ(c)`; they reduce to the draw's own
//! conditionals for a lone Meta slot.
//!
//! `m(A) = E[|M ∩ A|] + E[|H ∩ A|]`. Meta's term is Rao-Blackwellized: a config is placed
//! unless all `k_m` draws miss it, so `E[|M ∩ A|] = Σ_{c∈A} (1 − (1 − q_c)^k_m)`, `q_c` the
//! draw's exact probability of `c`: exact for a config itself, and `q(A)` (the exact product
//! of the act's conditionals) times the mean dedupe factor over the replicates' draws in `A`
//! for a wider prefix (exactly 1 for one Meta slot). The heuristic's term is averaged over
//! posterior replicates of the whole sweep (Meta's draws and the heuristic's, the realized
//! sweep the first, so a trained config's is `> 0`). The replicate count is [`draw_count`]
//! over the sweep's own shape, as [`select_logged`]'s: `K` slots over the candidates the
//! sweep draws from (the heuristic's classes plus Meta's `k_m` draws), fixed before any draw.
//!
//! When the planner is Meta but its act cannot be read ([`ProposeError`]), Meta's `k_m` slots
//! come back as failed slots ([`MixtureSweep::failed`]), never filled by the heuristic: the
//! heuristic draws its own `K − k_m` slots, and the mixture is the heuristic alone over them
//! ([`select_logged`] with `K − k_m` jobs), so its propensities stay exact.

#[cfg(doc)]
use super::KNOBS;
use super::{same_config, Located, ProposeError, Proposer};
use crate::rng::Rng;
use watt_train_schema::control::ReasonClass;
#[cfg(doc)]
use watt_train_schema::meta::select_logged;
use watt_train_schema::meta::{
    draw_count, sweep_classes, thompson_draw, CandidateScore, ConfigFeatures, PlannedJob,
    SweepBudget,
};
use watt_train_schema::TrainJobSpec;

/// Who placed a sweep's config (`LedgerRow::chooser`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chooser {
    /// The Meta champion's act ([`Proposer`]).
    Meta,
    /// The heuristic planner's Thompson draw.
    Heuristic,
}

impl Chooser {
    /// The `LedgerRow::chooser` value: `meta` or `heuristic`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Meta => "meta",
            Self::Heuristic => "heuristic",
        }
    }
}

/// One trained config of a [`mixture_sweep`].
#[derive(Debug, Clone, PartialEq)]
pub struct MixturePick {
    /// The job; [`PlannedJob::propensity`] is the mixture propensity `ρ` (`LedgerRow::propensity`).
    /// A Meta pick's job is the proposal decoded onto the base, named `<base>-m<i>`, with an
    /// unscored [`CandidateScore`] (NaN: the heuristic's predictions do not apply).
    pub job: PlannedJob,
    pub chooser: Chooser,
    /// Per knob in [`KNOBS`] order, the mixture's probability of this config's choice given
    /// the factors before it (`1` for a knob the act does not choose): `LedgerRow::propensities`.
    /// `None` without a Meta act to factor by (a heuristic-only sweep logs its candidate set).
    pub propensities: Option<Vec<f64>>,
}

/// A Meta slot of a [`mixture_sweep`] that has no config: [`Proposer::new`] failed. Mission
/// Control ledgers it as a `failed` experiment row (`chooser` = `meta`, `reason`,
/// `reason_class`), so a sweep whose Meta could not propose is a recorded failure per slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailedSlot {
    /// The Meta slot, `0..k_m`.
    pub slot: usize,
    /// The [`ProposeError`] as text (`LedgerRow::reason`).
    pub reason: String,
    /// [`ProposeError::class`] (`LedgerRow::reason_class`).
    pub class: ReasonClass,
}

/// What [`mixture_sweep`] trains and the replicates its propensities come from.
pub struct MixtureSweep<'a> {
    /// Meta's distinct draws in draw order, then the heuristic's picks in `planned` order.
    pub picks: Vec<MixturePick>,
    /// Meta's slots when its act could not be read, in slot order; empty otherwise.
    pub failed: Vec<FailedSlot>,
    source: Option<&'a dyn Source>,
    meta_slots: usize,
    /// Per planned candidate, its config and (with a Meta act) where it sits in the act.
    features: Vec<ConfigFeatures>,
    located: Vec<Option<Located>>,
    reps: Vec<Rep>,
}

/// One replicate sweep: Meta's draws (with repeats; effective choices and the draw's
/// probability) and the heuristic's picks (class first members).
struct Rep {
    meta: Vec<(Vec<usize>, f64)>,
    heuristic: Vec<usize>,
}

/// Meta's side of a sweep: [`Proposer`], or a toy act in tests.
pub(crate) trait Source {
    fn draw(&self, rng: &mut Rng) -> (ConfigFeatures, Located);
    fn locate(&self, f: &ConfigFeatures) -> Located;
    fn factors(&self) -> usize;
    /// Per-factor values in [`KNOBS`] order (`1` for a knob no factor chooses).
    fn per_knob(&self, per_factor: &[f64]) -> Vec<f64>;
    fn job(&self, f: &ConfigFeatures) -> TrainJobSpec;
}

impl Source for Proposer<'_> {
    fn draw(&self, rng: &mut Rng) -> (ConfigFeatures, Located) {
        let (p, l) = self.draw_located(rng);
        (p.features, l)
    }
    fn locate(&self, f: &ConfigFeatures) -> Located {
        Proposer::locate(self, f)
    }
    fn factors(&self) -> usize {
        Proposer::factors(self)
    }
    fn per_knob(&self, per_factor: &[f64]) -> Vec<f64> {
        Proposer::per_knob(self, per_factor)
    }
    fn job(&self, f: &ConfigFeatures) -> TrainJobSpec {
        Proposer::job(self, f)
    }
}

/// The sweep of `budget.max_jobs` slots. `meta = Some((Ok(proposer), k_m))` gives Meta `k_m`
/// iid draws (at most `K`), the heuristic's Thompson draw over `planned` (`budget.seed`, as
/// [`select_logged`]) fills the rest, skipping Meta's configs; each trained config carries its
/// exact mixture propensity and per-knob propensities (module docs). `rng` drives Meta's draws
/// (the realized ones first, then the replicates'). `meta = Some((Err(e), k_m))` ([`Proposer::new`]
/// failed) returns Meta's `k_m` slots (at most `K`) as [`MixtureSweep::failed`] and the
/// heuristic's draw of the other `K − k_m` with [`select_logged`]'s propensities for that many
/// jobs. `meta = None` (or `k_m = 0`) is a heuristic-only sweep of `K` slots.
#[must_use]
pub fn mixture_sweep<'a>(
    meta: Option<(Result<&'a Proposer<'a>, &ProposeError>, usize)>,
    planned: &[PlannedJob],
    budget: SweepBudget,
    rng: &mut Rng,
) -> MixtureSweep<'a> {
    match meta {
        None => compose(None, planned, budget, rng),
        Some((Ok(p), k_m)) => compose(Some((p as &dyn Source, k_m)), planned, budget, rng),
        Some((Err(e), k_m)) => failed_meta(e, k_m, planned, budget, rng),
    }
}

/// [`mixture_sweep`] with Meta's act unreadable: `k_m` failed slots, the heuristic alone over
/// the rest.
fn failed_meta<'a>(
    e: &ProposeError,
    k_m: usize,
    planned: &[PlannedJob],
    budget: SweepBudget,
    rng: &mut Rng,
) -> MixtureSweep<'a> {
    let k_m = k_m.min(budget.max_jobs);
    let own = SweepBudget {
        max_jobs: budget.max_jobs - k_m,
        ..budget
    };
    let mut sweep = compose(None, planned, own, rng);
    let (reason, class) = (e.to_string(), e.class());
    sweep.failed = (0..k_m)
        .map(|slot| FailedSlot {
            slot,
            reason: reason.clone(),
            class,
        })
        .collect();
    sweep
}

/// The distinct configs of `draws`, first occurrence kept, in order.
fn distinct<T>(draws: &[(ConfigFeatures, T)]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::with_capacity(draws.len());
    for (i, (f, _)) in draws.iter().enumerate() {
        if !out.iter().any(|&j| same_config(&draws[j].0, f)) {
            out.push(i);
        }
    }
    out
}

pub(crate) fn compose<'a>(
    meta: Option<(&'a dyn Source, usize)>,
    planned: &[PlannedJob],
    budget: SweepBudget,
    rng: &mut Rng,
) -> MixtureSweep<'a> {
    let k = budget.max_jobs;
    let source = meta.map(|(s, _)| s);
    let k_m = meta.map_or(0, |(_, m)| m.min(k));
    let class = sweep_classes(planned);
    let firsts: Vec<usize> = (0..planned.len()).filter(|&i| class[i] == i).collect();
    let features: Vec<ConfigFeatures> = planned.iter().map(|p| p.features.clone()).collect();
    let located: Vec<Option<Located>> = features
        .iter()
        .map(|f| source.map(|s| s.locate(f)))
        .collect();
    let draw_meta = |rng: &mut Rng| -> Vec<(ConfigFeatures, Located)> {
        source.map_or_else(Vec::new, |s| (0..k_m).map(|_| s.draw(rng)).collect())
    };
    let meta0 = draw_meta(rng);
    // The realized sweep is replicate 0; Meta's picks keep their draws' own `Located`.
    let realized_meta = meta0.clone();
    // The sweep's shape, never its realization (a replicate count that depended on the
    // realized draw would weight it unevenly): the heuristic's classes and Meta's draws.
    let n = firsts.len() + k_m;
    let k_eff = k.min(n);
    let mut sweep = MixtureSweep {
        picks: Vec::new(),
        failed: Vec::new(),
        source,
        meta_slots: k_m,
        features,
        located,
        reps: Vec::new(),
    };
    if k_eff == 0 {
        return sweep;
    }
    let reps = draw_count(k_eff, n);
    let mut state = budget.seed;
    let mut first_meta = Some(meta0);
    for _ in 0..reps {
        let draws = first_meta.take().unwrap_or_else(|| draw_meta(rng));
        let placed = distinct(&draws);
        // A class is skipped when Meta placed its config.
        let mut skip = vec![false; planned.len()];
        for &i in &firsts {
            skip[i] = placed
                .iter()
                .any(|&d| same_config(&sweep.features[i], &draws[d].0));
        }
        let slots = k.saturating_sub(placed.len());
        let heuristic = thompson_draw(planned, &class, slots, &|c| skip[c], &mut state)
            .into_iter()
            .map(|i| class[i])
            .collect();
        sweep.reps.push(Rep {
            meta: draws
                .into_iter()
                .map(|(_, l)| (l.choices, l.full))
                .collect(),
            heuristic,
        });
    }
    let mut picks = Vec::new();
    for (i, &d) in distinct(&realized_meta).iter().enumerate() {
        let Some(s) = source else { break };
        let (f, l) = &realized_meta[d];
        let (rho, per_factor) = sweep.estimate(f, Some(l));
        let mut job = s.job(f);
        job.name = format!("{}-m{i}", job.name);
        picks.push(MixturePick {
            job: PlannedJob {
                job,
                features: f.clone(),
                score: CandidateScore {
                    index: 0,
                    p_beat: f64::NAN,
                    expected_elo_gain: f64::NAN,
                    gpu_minutes: f64::NAN,
                    score: f64::NAN,
                    evidence: 0.0,
                    prior_weight: None,
                },
                propensity: Some(rho),
            },
            chooser: Chooser::Meta,
            propensities: per_factor.map(|p| s.per_knob(&p)),
        });
    }
    let mut heuristic = sweep.reps[0].heuristic.clone();
    heuristic.sort_unstable();
    for i in heuristic {
        let (rho, per_factor) = sweep.estimate(&sweep.features[i], sweep.located[i].as_ref());
        picks.push(MixturePick {
            job: PlannedJob {
                propensity: Some(rho),
                ..planned[i].clone()
            },
            chooser: Chooser::Heuristic,
            propensities: source.zip(per_factor).map(|(s, p)| s.per_knob(&p)),
        });
    }
    sweep.picks = picks;
    sweep
}

impl MixtureSweep<'_> {
    /// `f`'s mixture propensity `ρ(f)` and, with a Meta act, its per-knob propensities in
    /// [`KNOBS`] order (module docs); any config, trained or not.
    #[must_use]
    pub fn propensity(&self, f: &ConfigFeatures) -> (f64, Option<Vec<f64>>) {
        let loc = self.source.map(|s| s.locate(f));
        let (rho, per_factor) = self.estimate(f, loc.as_ref());
        let per_knob = self.source.zip(per_factor).map(|(s, p)| s.per_knob(&p));
        (rho, per_knob)
    }

    /// `ρ(f)` and the per-factor conditionals (factor order) given where `f` sits.
    fn estimate(&self, f: &ConfigFeatures, loc: Option<&Located>) -> (f64, Option<Vec<f64>>) {
        let (levels, total) = self.masses(f, loc);
        let rho = levels.last().copied().unwrap_or(0.0) / total;
        let per_factor = (self.source.is_some() && levels.len() == self.factors()).then(|| {
            let mut prev = total;
            levels
                .iter()
                .map(|&m| {
                    let c = m / prev;
                    prev = m;
                    c
                })
                .collect()
        });
        (rho, per_factor)
    }

    fn factors(&self) -> usize {
        self.source.map_or(0, Source::factors)
    }

    /// The expected number of trained configs per level (factor prefixes `0..=j` for `j`
    /// below the last factor, then `f` itself) and of trained configs in all (`E|S|`).
    ///
    /// Meta's part of a level `A`: `E[distinct draws in A] = Σ_{c∈A} q_c·g(q_c)`, `g(q) = (1 −
    /// (1 − q)^k_m) / q` (a config is placed unless all `k_m` draws miss it), so `q(A)·ḡ_A`
    /// with `ḡ_A` the `q`-weighted mean of `g` over `A`: exactly `g(q_f)` for `f` itself and `1`
    /// for one Meta slot; for a wider prefix, the mean of `g` over the replicates' draws in `A`
    /// (each draw lands in `A` with its own probability, so they sample `A` by `q`), and its
    /// least value `g(q(A))` when no draw landed there. Never negative, `≥ q(A)`. The
    /// heuristic's part: the replicates' mean count of its picks in `A`.
    fn masses(&self, f: &ConfigFeatures, loc: Option<&Located>) -> (Vec<f64>, f64) {
        let reps = self.reps.len().max(1) as f64;
        let k_m = self.meta_slots;
        let g = |q: f64| -> f64 {
            match k_m {
                0 => 0.0,
                1 => 1.0,
                _ if q <= 0.0 => k_m as f64,
                _ => (1.0 - (1.0 - q).powi(i32::try_from(k_m).unwrap_or(i32::MAX))) / q,
            }
        };
        let levels = self.factors().max(1);
        let mut out = Vec::with_capacity(levels);
        for level in 0..levels {
            let full = level + 1 == levels;
            let prefix_eq = |ch: &[usize]| {
                loc.is_some_and(|l| {
                    ch.len() > level
                        && l.choices.len() > level
                        && ch[..=level] == l.choices[..=level]
                })
            };
            let (mut g_sum, mut g_n, mut heuristic) = (0.0f64, 0usize, 0usize);
            for r in &self.reps {
                for (ch, q) in &r.meta {
                    if !full && prefix_eq(ch) {
                        g_sum += g(*q);
                        g_n += 1;
                    }
                }
                heuristic += r
                    .heuristic
                    .iter()
                    .filter(|&&i| {
                        if full {
                            same_config(&self.features[i], f)
                        } else {
                            self.located[i]
                                .as_ref()
                                .is_some_and(|l| prefix_eq(&l.choices))
                        }
                    })
                    .count();
            }
            let meta = match loc {
                None => 0.0,
                Some(l) if full => l.full * g(l.full),
                Some(l) => {
                    let q = l.prefix.get(level).copied().unwrap_or(0.0);
                    let g_bar = if g_n > 0 { g_sum / g_n as f64 } else { g(q) };
                    q * g_bar
                }
            };
            out.push(if k_m == 0 { 0.0 } else { meta } + heuristic as f64 / reps);
        }
        // Every draw is in the whole space: `E|M| = E[g(q_x)]` over Meta's draws.
        let (mut g_sum, mut g_n, mut placed) = (0.0f64, 0usize, 0usize);
        for r in &self.reps {
            for (_, q) in &r.meta {
                g_sum += g(*q);
                g_n += 1;
            }
            placed += r.heuristic.len();
        }
        let meta = if g_n > 0 { g_sum / g_n as f64 } else { 0.0 };
        (out, meta + placed as f64 / reps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta_rank::sample_factored_from;
    use watt_train_schema::meta::select_logged;

    impl MixtureSweep<'_> {
        /// `P(f ∈ S)`: the probability that the sweep trains `f` (module docs).
        fn inclusion(&self, f: &ConfigFeatures) -> f64 {
            let loc = self.source.map(|s| s.locate(f));
            let (levels, _) = self.masses(f, loc.as_ref());
            levels.last().copied().unwrap_or(0.0)
        }
    }

    /// A two-factor act: hidden ∈ {64, 128, 256} then layers ∈ {2, 4}; layers collapses to 2
    /// under hidden 256 (as MoE under `auto`).
    struct Toy {
        dists: [Vec<f64>; 2],
    }

    const HIDDEN: [u32; 3] = [64, 128, 256];
    const LAYERS: [u32; 2] = [2, 4];

    fn config(h: u32, l: u32) -> ConfigFeatures {
        let mut f = ConfigFeatures::unknown("wt02", None);
        (f.hidden, f.layers) = (Some(h), Some(l));
        f
    }

    fn eff(j: usize, c: usize, picked: &[usize]) -> usize {
        if j == 1 && picked[0] == 2 {
            0
        } else {
            c
        }
    }

    impl Toy {
        fn located(&self, choices: Vec<usize>, f: &ConfigFeatures) -> Located {
            let mut cum = 1.0;
            let mut prefix = Vec::new();
            for (j, d) in self.dists.iter().enumerate() {
                let e = choices[j];
                cum *= (0..d.len())
                    .filter(|&c| eff(j, c, &choices[..j]) == e)
                    .map(|c| d[c])
                    .sum::<f64>();
                prefix.push(cum);
            }
            let decoded = config(HIDDEN[choices[0]], LAYERS[choices[1]]);
            let full = if same_config(&decoded, f) { cum } else { 0.0 };
            Located {
                choices,
                prefix,
                full,
            }
        }
    }

    impl Source for Toy {
        fn draw(&self, rng: &mut Rng) -> (ConfigFeatures, Located) {
            let d = sample_factored_from(&self.dists, rng, eff);
            let f = config(HIDDEN[d.choices[0]], LAYERS[d.choices[1]]);
            let l = self.located(d.choices, &f);
            assert!((l.full - d.propensity).abs() < 1e-12);
            (f, l)
        }
        fn locate(&self, f: &ConfigFeatures) -> Located {
            let h = HIDDEN
                .iter()
                .position(|&h| Some(h) == f.hidden)
                .unwrap_or(0);
            let l = LAYERS
                .iter()
                .position(|&l| Some(l) == f.layers)
                .unwrap_or(0);
            let l = eff(1, l, &[h]);
            self.located(vec![h, l], f)
        }
        fn factors(&self) -> usize {
            2
        }
        fn per_knob(&self, per_factor: &[f64]) -> Vec<f64> {
            per_factor.to_vec()
        }
        fn job(&self, f: &ConfigFeatures) -> TrainJobSpec {
            job_of(f)
        }
    }

    fn job_of(f: &ConfigFeatures) -> TrainJobSpec {
        let mut j = TrainJobSpec::wt02_default("p", 0);
        if let Some(w) = j.wt02.as_mut() {
            (w.hidden, w.layers) = (f.hidden, f.layers);
        }
        j
    }

    fn toy() -> Toy {
        Toy {
            dists: [vec![0.5, 0.3, 0.2], vec![0.6, 0.4]],
        }
    }

    /// Heuristic candidates: two that Meta can also draw, one it cannot (hidden 512) and one
    /// duplicate of the first's job (one class).
    fn planned() -> Vec<PlannedJob> {
        let mk = |h: u32, l: u32, p_beat: f64, score: f64| PlannedJob {
            job: job_of(&config(h, l)),
            features: config(h, l),
            score: CandidateScore {
                index: 0,
                p_beat,
                expected_elo_gain: 1.0,
                gpu_minutes: 1.0,
                score,
                evidence: 3.0,
                prior_weight: Some(2.0),
            },
            propensity: None,
        };
        vec![
            mk(64, 2, 0.4, 0.4),
            mk(128, 4, 0.3, 0.3),
            mk(512, 2, 0.2, 0.2),
            mk(64, 2, 0.35, 0.35),
            mk(256, 2, 0.25, 0.25),
        ]
    }

    #[test]
    fn heuristic_only_is_select_logged() {
        let planned = planned();
        for seed in 0..20 {
            let budget = SweepBudget { max_jobs: 2, seed };
            let want = select_logged(&planned, budget);
            for meta in [None, Some((&toy() as &dyn Source, 0))] {
                let got = compose(meta, &planned, budget, &mut Rng::from_seed(seed));
                assert_eq!(got.picks.len(), want.len());
                for (g, w) in got.picks.iter().zip(&want) {
                    assert_eq!(g.chooser, Chooser::Heuristic);
                    assert_eq!(g.job.job.name, w.job.name);
                    let (a, b) = (g.job.propensity.unwrap(), w.propensity.unwrap());
                    assert!((a - b).abs() < 1e-12, "seed {seed}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn one_meta_slot_alone_is_the_draws_own_propensity() {
        let t = toy();
        for seed in 0..50 {
            let budget = SweepBudget { max_jobs: 1, seed };
            let got = compose(Some((&t, 1)), &[], budget, &mut Rng::from_seed(seed));
            let (f, l) = t.draw(&mut Rng::from_seed(seed));
            assert_eq!(got.picks.len(), 1);
            let p = &got.picks[0];
            assert_eq!((p.chooser, &p.job.features), (Chooser::Meta, &f));
            assert!((p.job.propensity.unwrap() - l.full).abs() < 1e-12);
            let per = p.propensities.as_ref().unwrap();
            let own = [l.prefix[0], l.prefix[1] / l.prefix[0]];
            for (a, b) in per.iter().zip(own) {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
    }

    /// Meta's act unreadable: exactly `min(k_m, K)` failed slots carrying the error, and the
    /// heuristic draws only its own `K − k_m` slots with [`select_logged`]'s picks and
    /// propensities for that many jobs (the mixture with Meta absent), seed for seed.
    #[test]
    fn failed_meta_is_failed_slots_plus_the_heuristic_alone() {
        let planned = planned();
        let err = ProposeError::NoHistory;
        for seed in 0..20 {
            for (k, k_m) in [(3, 1), (3, 2), (4, 2), (4, 4), (2, 5)] {
                let budget = SweepBudget { max_jobs: k, seed };
                let got = mixture_sweep(
                    Some((Err(&err), k_m)),
                    &planned,
                    budget,
                    &mut Rng::from_seed(seed),
                );
                let failed = k_m.min(k);
                assert_eq!(got.failed.len(), failed);
                for (i, f) in got.failed.iter().enumerate() {
                    let want = FailedSlot {
                        slot: i,
                        reason: "model has no run in the ledger".into(),
                        class: ReasonClass::Data,
                    };
                    assert_eq!(f, &want);
                }
                let own = SweepBudget {
                    max_jobs: k - failed,
                    seed,
                };
                let want = select_logged(&planned, own);
                assert_eq!(got.picks.len(), want.len().min(k - failed));
                assert!(got.picks.len() + got.failed.len() <= k);
                for (g, w) in got.picks.iter().zip(&want) {
                    assert_eq!(g.chooser, Chooser::Heuristic);
                    assert_eq!(g.propensities, None);
                    assert_eq!(g.job.job.name, w.job.name);
                    let (a, b) = (g.job.propensity.unwrap(), w.propensity.unwrap());
                    assert!(
                        (a - b).abs() < 1e-12,
                        "seed {seed} K {k} k_m {k_m}: {a} vs {b}"
                    );
                }
            }
        }
    }

    /// Over many sweeps, each config's estimated inclusion `P(c ∈ S)` matches how often the
    /// sweep trains it (within 4σ), the per-factor conditionals multiply to `ρ`, and `ρ`
    /// sums to 1 over the configs the sweep can place, in expectation (within 4σ).
    #[test]
    fn mixture_inclusion_matches_the_simulated_frequency() {
        let (t, planned) = (toy(), planned());
        let mut configs: Vec<ConfigFeatures> = Vec::new();
        for (h, l) in [(64, 2), (64, 4), (128, 2), (128, 4), (256, 2), (512, 2)] {
            configs.push(config(h, l));
        }
        let n = 3000u32;
        // Per config: Σ (indicator − estimate), Σ of its square, Σ indicator.
        let mut acc = vec![(0.0f64, 0.0f64, 0.0f64); configs.len()];
        let (mut sum_dev, mut sum_dev2) = (0.0f64, 0.0f64);
        for seed in 0..u64::from(n) {
            let budget = SweepBudget { max_jobs: 3, seed };
            let s = compose(
                Some((&t, 2)),
                &planned,
                budget,
                &mut Rng::from_seed(seed ^ 0xA5),
            );
            assert!(s.picks.len() <= 3);
            let mut rho_sum = 0.0;
            for (c, a) in configs.iter().zip(&mut acc) {
                let hit = s
                    .picks
                    .iter()
                    .filter(|p| same_config(&p.job.features, c))
                    .count();
                assert!(hit <= 1, "a config trains once");
                let d = hit as f64 - s.inclusion(c);
                (a.0, a.1, a.2) = (a.0 + d, a.1 + d * d, a.2 + hit as f64);
                let (rho, per) = s.propensity(c);
                rho_sum += rho;
                let prod: f64 = per.unwrap().iter().product();
                assert!((prod - rho).abs() < 1e-9, "{prod} vs {rho}");
            }
            (sum_dev, sum_dev2) = (sum_dev + rho_sum - 1.0, sum_dev2 + (rho_sum - 1.0).powi(2));
            for p in &s.picks {
                assert!(
                    p.job.propensity.unwrap() > 0.0,
                    "a trained config is drawable: {:?} {:?} {:?} {:?}",
                    p.chooser,
                    p.job.features.hidden,
                    p.job.features.layers,
                    p.job.propensity
                );
            }
        }
        let nf = f64::from(n);
        let mean = sum_dev / nf;
        let sigma = ((sum_dev2 / nf - mean * mean) / nf).sqrt();
        assert!(
            mean.abs() <= 4.0 * sigma.max(1e-12),
            "Σρ − 1: {mean} (σ {sigma})"
        );
        for (c, (sd, sd2, hits)) in configs.iter().zip(acc) {
            let mean = sd / nf;
            let sigma = ((sd2 / nf - mean * mean) / nf).sqrt();
            assert!(
                mean.abs() <= 4.0 * sigma.max(1e-12),
                "{:?}/{:?}: freq {} vs estimate {} (σ {sigma})",
                c.hidden,
                c.layers,
                hits / nf,
                hits / nf - mean
            );
        }
    }
}
