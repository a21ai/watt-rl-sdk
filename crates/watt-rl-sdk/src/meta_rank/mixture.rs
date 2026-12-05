//! A sweep whose slots two policies fill, with conditional-on-chooser IPS propensities
//! ([`mixture_sweep`]).
//!
//! The sweep has `K` slots ([`SweepBudget::max_jobs`]). Meta takes `k_m` iid draws from its
//! act ([`Proposer::draw`]); duplicate configs train once, each Meta pick recording its own
//! exact draw propensity and per-knob propensities. The heuristic fills the remaining
//! `K − |M|` slots via [`select_logged`] over the planned candidates not already picked by Meta,
//! each heuristic pick recording its exact [`select_logged`] propensity conditional on the
//! remaining pool.
//!
//! When the planner is Meta but its act cannot be read ([`ProposeError`]), Meta's `k_m` slots
//! come back as failed slots ([`MixtureSweep::failed`]), never filled by the heuristic: the
//! heuristic draws its own `K − k_m` slots via [`select_logged`].

#[cfg(doc)]
use super::KNOBS;
use super::{same_config, ProposeError, Proposer};
use crate::rng::Rng;
use watt_train_schema::control::ReasonClass;
use watt_train_schema::meta::{select_logged, CandidateScore, PlannedJob, SweepBudget};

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
    /// The job; [`PlannedJob::propensity`] is the chooser's exact logging propensity
    /// (`LedgerRow::propensity`). A Meta pick's job is the proposal decoded onto the base, named
    /// `<base>-m<i>`, with an unscored [`CandidateScore`] (NaN: heuristic predictions do not apply).
    pub job: PlannedJob,
    pub chooser: Chooser,
    /// Per knob in [`KNOBS`] order, Meta's conditional factor propensities (`LedgerRow::propensities`).
    /// `None` for heuristic picks (which log their candidate set instead).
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

/// What [`mixture_sweep`] trains and any failed Meta slots.
#[derive(Debug, Clone, PartialEq)]
pub struct MixtureSweep {
    /// Meta's distinct draws in draw order, then the heuristic's picks in `planned` order.
    pub picks: Vec<MixturePick>,
    /// Meta's slots when its act could not be read, in slot order; empty otherwise.
    pub failed: Vec<FailedSlot>,
}

fn heuristic_pick(job: PlannedJob) -> MixturePick {
    MixturePick {
        job,
        chooser: Chooser::Heuristic,
        propensities: None,
    }
}

fn unscored() -> CandidateScore {
    CandidateScore {
        index: 0,
        p_beat: f64::NAN,
        expected_elo_gain: f64::NAN,
        gpu_minutes: f64::NAN,
        score: f64::NAN,
        evidence: 0.0,
        prior_weight: None,
    }
}

/// Plan a sweep of `budget.max_jobs` slots with conditional-on-chooser IPS propensities
/// (see the module docs).
#[must_use]
pub fn mixture_sweep(
    meta: Option<(Result<&Proposer<'_>, &ProposeError>, usize)>,
    planned: &[PlannedJob],
    budget: SweepBudget,
    rng: &mut Rng,
) -> MixtureSweep {
    let k = budget.max_jobs;
    match meta {
        Some((Err(e), k_m)) => {
            let k_m = k_m.min(k);
            let own = SweepBudget {
                max_jobs: k - k_m,
                ..budget
            };
            let (reason, class) = (e.to_string(), e.class());
            MixtureSweep {
                picks: select_logged(planned, own)
                    .into_iter()
                    .map(heuristic_pick)
                    .collect(),
                failed: (0..k_m)
                    .map(|slot| FailedSlot {
                        slot,
                        reason: reason.clone(),
                        class,
                    })
                    .collect(),
            }
        }
        None | Some((Ok(_), 0)) => MixtureSweep {
            picks: select_logged(planned, budget)
                .into_iter()
                .map(heuristic_pick)
                .collect(),
            failed: Vec::new(),
        },
        Some((Ok(proposer), k_m)) => {
            let k_m = k_m.min(k);
            let mut picks: Vec<MixturePick> = Vec::with_capacity(k);
            for _ in 0..k_m {
                let prop = proposer.draw(rng);
                if picks
                    .iter()
                    .any(|p| same_config(&p.job.features, &prop.features))
                {
                    continue;
                }
                let mut job = proposer.job(&prop.features);
                job.name = format!("{}-m{}", job.name, picks.len());
                picks.push(MixturePick {
                    job: PlannedJob {
                        job,
                        features: prop.features,
                        score: unscored(),
                        propensity: Some(prop.propensity),
                    },
                    chooser: Chooser::Meta,
                    propensities: Some(prop.propensities),
                });
            }
            let slots = k.saturating_sub(picks.len());
            if slots > 0 {
                let remaining: Vec<PlannedJob> = planned
                    .iter()
                    .filter(|j| {
                        !picks
                            .iter()
                            .any(|m| same_config(&m.job.features, &j.features))
                    })
                    .cloned()
                    .collect();
                let own = SweepBudget {
                    max_jobs: slots,
                    ..budget
                };
                picks.extend(
                    select_logged(&remaining, own)
                        .into_iter()
                        .map(heuristic_pick),
                );
            }
            MixtureSweep {
                picks,
                failed: Vec::new(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta_rank::RUN_PROPOSED;
    use watt_train_schema::meta::{features_from_job, select_logged, Available};
    use watt_train_schema::spec::{ActDef, FactorDef, Scope};
    use watt_train_schema::TrainJobSpec;

    fn act_def() -> ActDef {
        ActDef {
            name: "next_config".into(),
            kind: RUN_PROPOSED.into(),
            field: String::new(),
            choices: vec![],
            factors: vec![
                FactorDef {
                    field: "pick_arch".into(),
                    choices: vec!["MinGru".into(), "DeltaNet".into(), "Auto".into()],
                    propensity: None,
                },
                FactorDef {
                    field: "pick_moe_experts".into(),
                    choices: vec!["Moe0".into(), "Moe4".into()],
                    propensity: None,
                },
            ],
            reward: "sum(margin) until RunEnded".into(),
            scope: Scope::Entity,
            propensity: None,
        }
    }

    fn base_job() -> TrainJobSpec {
        let mut j = TrainJobSpec::wt02_default("p", 0);
        if let Some(w) = j.wt02.as_mut() {
            (w.arch, w.hidden, w.layers) = (Some("mingru".into()), Some(128), Some(4));
        }
        j
    }

    fn job_of(arch: &str, moe: Option<u32>, hidden: Option<u32>) -> TrainJobSpec {
        let mut j = base_job();
        if let Some(w) = j.wt02.as_mut() {
            w.arch = Some(arch.into());
            w.moe_experts = moe;
            if let Some(h) = hidden {
                w.hidden = Some(h);
            }
            if arch == "auto" {
                (w.hidden, w.layers, w.moe_experts) = (None, None, None);
            }
        }
        j
    }

    fn proposer<'a>(act: &'a ActDef, base: &'a TrainJobSpec) -> Proposer<'a> {
        Proposer::for_test(
            act,
            base,
            vec![vec![0.5, 0.3, 0.2], vec![0.6, 0.4]],
            Available::default(),
        )
    }

    fn planned() -> Vec<PlannedJob> {
        let mk = |arch: &str, moe: Option<u32>, hidden: Option<u32>, p_beat: f64, score: f64| {
            let job = job_of(arch, moe, hidden);
            let features = features_from_job(&job, None);
            PlannedJob {
                job,
                features,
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
            }
        };
        vec![
            mk("mingru", None, None, 0.4, 0.4),
            mk("deltanet", Some(4), None, 0.3, 0.3),
            mk("mingru", None, Some(512), 0.2, 0.2),
            mk("mingru", None, None, 0.35, 0.35),
            mk("auto", None, None, 0.25, 0.25),
        ]
    }

    #[test]
    fn heuristic_only_is_select_logged() {
        let (act, base, planned) = (act_def(), base_job(), planned());
        let p = proposer(&act, &base);
        for seed in 0..20 {
            let budget = SweepBudget { max_jobs: 2, seed };
            let want = select_logged(&planned, budget);
            for meta in [None, Some((Ok(&p), 0))] {
                let got = mixture_sweep(meta, &planned, budget, &mut Rng::from_seed(seed));
                assert_eq!(got.picks.len(), want.len());
                for (g, w) in got.picks.iter().zip(&want) {
                    assert_eq!(g.chooser, Chooser::Heuristic);
                    assert_eq!(g.propensities, None);
                    assert_eq!(g.job.job.name, w.job.name);
                    let (a, b) = (g.job.propensity.unwrap(), w.propensity.unwrap());
                    assert!((a - b).abs() < 1e-12, "seed {seed}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn one_meta_slot_alone_is_the_draws_own_propensity() {
        let (act, base) = (act_def(), base_job());
        let t = proposer(&act, &base);
        for seed in 0..50 {
            let budget = SweepBudget { max_jobs: 1, seed };
            let got = mixture_sweep(Some((Ok(&t), 1)), &[], budget, &mut Rng::from_seed(seed));
            let own = t.draw(&mut Rng::from_seed(seed));
            assert_eq!(got.picks.len(), 1);
            let p = &got.picks[0];
            assert_eq!((p.chooser, &p.job.features), (Chooser::Meta, &own.features));
            assert!((p.job.propensity.unwrap() - own.propensity).abs() < 1e-12);
            let per = p.propensities.as_ref().unwrap();
            for (a, b) in per.iter().zip(&own.propensities) {
                assert!((a - b).abs() < 1e-12, "{a} vs {b}");
            }
        }
    }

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

    #[test]
    fn mixed_sweep_deduplicates_and_logs_conditional_propensities() {
        let (act, base, planned) = (act_def(), base_job(), planned());
        let t = proposer(&act, &base);
        for seed in 0..100u64 {
            let budget = SweepBudget { max_jobs: 3, seed };
            let s = mixture_sweep(
                Some((Ok(&t), 2)),
                &planned,
                budget,
                &mut Rng::from_seed(seed ^ 0xA5),
            );
            assert!(s.failed.is_empty());
            assert!(s.picks.len() <= 3 && !s.picks.is_empty());
            for (i, p) in s.picks.iter().enumerate() {
                let rho = p.job.propensity.unwrap();
                assert!(rho > 0.0 && rho <= 1.0, "seed {seed}: {rho}");
                if p.chooser == Chooser::Meta {
                    let prod: f64 = p.propensities.as_ref().unwrap().iter().product();
                    assert!((prod - rho).abs() < 1e-12, "{prod} vs {rho}");
                } else {
                    assert_eq!(p.propensities, None);
                }
                for q in &s.picks[..i] {
                    assert!(!same_config(&q.job.features, &p.job.features));
                }
            }
        }
    }
}
