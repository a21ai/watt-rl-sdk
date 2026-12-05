//! One evaluation invariant (`docs/FACTOR_DOWN.md` §2), in shadow next to [`decide`].
//!
//! **Rolling-origin, score-before-train.** A model is scored only on rows after its lineage
//! cutoff ([`lineage_cutoff_ms`]: the max training cutoff over itself, its teachers and its
//! champion, inherited through theirs), on every origin window since that cutoff
//! ([`rolling_origins`], [`RollingOrigin`]).
//!
//! **One decision rule** ([`decide_posterior`]). Per head the bar is the best scorable
//! incumbent: `max(champion, live)` on a head the champion has, `live` on a head it does not (a
//! head-set migration), nothing without either (bootstrap: an empty bar). The evidence is the
//! paired per-origin delta `candidate - bar`; an origin where the bar is unscorable gives none.
//! Promote iff the posterior expected paired improvement is `> 0` on the judged heads (and, when
//! the champion shares heads, on one of those). No floor, cap or p-threshold: a thin head has
//! too few origins for a proper posterior and neither wins nor loses.
//!
//! **The posterior.** Normal deltas with unknown mean and variance under the Jeffreys prior
//! `p(μ, σ) ∝ 1/σ` (no prior constant: it is the scale-invariant reference prior, so a metric's
//! units do not matter). The marginal posterior of the mean delta is Student-t with `n - 1`
//! degrees of freedom, centre `mean(d)`, scale `sd(d)/√n`. It is proper only with `n ≥ 2`
//! deltas that are not all equal, and has a mean only with `n ≥ 3`; otherwise the head has no
//! evidence. Zero-variance deltas (a constant lockbox, one-class windows: every model scores
//! the same) are improper, so "no win" falls out instead of an off-mode rule. Chosen over a
//! Bayesian bootstrap because the bootstrap's posterior mean exists at `n = 1`: one origin
//! would decide a head.
//!
//! [`decide`]: crate::spec::decide

use crate::spec::{Decision, DecisionKind, JobEval, OutcomeEval};

/// The posterior of a head's mean paired delta over its rolling origins ([`origin_posterior`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OriginPosterior {
    /// Paired origins (deltas).
    pub origins: usize,
    /// Posterior expected improvement `E[μ]` (= the mean delta).
    pub mean: f64,
    /// Posterior standard deviation of `μ` (infinite at 3 origins: t with 2 degrees of freedom).
    pub sd: f64,
}

/// The Jeffreys-prior posterior of the mean of `deltas` (module docs); `None` when it is
/// improper or has no mean (fewer than 3 finite deltas, or all equal).
#[must_use]
pub fn origin_posterior(deltas: &[f64]) -> Option<OriginPosterior> {
    let d: Vec<f64> = deltas.iter().copied().filter(|x| x.is_finite()).collect();
    let n = d.len();
    if n < 3 {
        return None;
    }
    let nf = n as f64;
    let mean = d.iter().sum::<f64>() / nf;
    let ss = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
    if ss <= 0.0 {
        return None;
    }
    let nu = nf - 1.0;
    let sd = if nu > 2.0 {
        (ss / nu / nf * nu / (nu - 2.0)).sqrt()
    } else {
        f64::INFINITY
    };
    Some(OriginPosterior {
        origins: n,
        mean,
        sd,
    })
}

/// The rolling origins since `lineage_cutoff_ms`: the cutoff itself, then every later dataset
/// cutoff in `cutoffs` (sorted, deduplicated). No cutoff known: `cutoffs` from the first one.
#[must_use]
pub fn rolling_origins(lineage_cutoff_ms: Option<i64>, cutoffs: &[i64]) -> Vec<i64> {
    let mut o: Vec<i64> = cutoffs
        .iter()
        .copied()
        .filter(|c| lineage_cutoff_ms.is_none_or(|l| *c > l))
        .chain(lineage_cutoff_ms)
        .collect();
    o.sort_unstable();
    o.dedup();
    o
}

/// The rolling-origin lineage cutoff of `model`: the max training cutoff over `model` and every
/// model reachable through `parents` (its teachers and the champion it was judged against, and
/// theirs, transitively). `cutoff(m)`: `m`'s own training cutoff (its dataset's
/// `lockbox_from_ms`), `None` when unknown. Cycles are visited once.
pub fn lineage_cutoff_ms<C, P, I>(model: &str, mut cutoff: C, mut parents: P) -> Option<i64>
where
    C: FnMut(&str) -> Option<i64>,
    P: FnMut(&str) -> I,
    I: IntoIterator<Item = String>,
{
    let mut seen: Vec<String> = Vec::new();
    let mut stack = vec![model.to_string()];
    let mut best = None;
    while let Some(m) = stack.pop() {
        if seen.contains(&m) {
            continue;
        }
        best = best.max(cutoff(&m));
        stack.extend(parents(&m));
        seen.push(m);
    }
    best
}

/// A head's paired per-origin deltas against its bar, `None` when the head has no bar at all
/// (no champion head and no live score anywhere). The second value: whether the bar includes
/// the champion (the champion has the head).
fn head_deltas(eval: &JobEval, o: &OutcomeEval) -> Option<(Vec<f64>, bool)> {
    let shared = eval.champion_sha256.is_some()
        && eval
            .champion_heads
            .as_ref()
            .is_none_or(|h| h.contains(&o.name));
    if shared {
        let d = o
            .origins
            .iter()
            .filter_map(|r| Some(r.candidate - r.champion?.max(r.live.unwrap_or(f64::MIN))))
            .collect();
        return Some((d, true));
    }
    let live = o.live.is_some() || o.origins.iter().any(|r| r.live.is_some());
    live.then(|| {
        let d = o
            .origins
            .iter()
            .filter_map(|r| Some(r.candidate - r.live?))
            .collect();
        (d, false)
    })
}

/// The evaluation invariant's verdict on `eval` (module docs), from its
/// [`OutcomeEval::origins`]. **Promote** when no judged head's expected improvement is `<= 0`,
/// one is `> 0`, and (if the champion has any of the heads) one of the champion's heads is;
/// **Hold** when nothing loses but the evidence is not there yet (more origins accumulate it);
/// **Reject** on a loss, a leak, a non-finite score, or a champion with no head to judge. With
/// no champion and no live score on any head the bar is empty: any finite candidate promotes
/// (bootstrap; [`one_promotion_by_posterior`] keeps the best).
#[must_use]
pub fn decide_posterior(eval: &JobEval) -> Decision {
    let mut reasons = Vec::new();
    let mut notes = Vec::new();
    let (mut wins, mut shared_wins, mut shared_heads, mut judged) = (0, 0, 0, 0);
    if eval.outcomes.is_empty() {
        reasons.push("no outcomes scored".to_string());
    }
    for o in &eval.outcomes {
        if o.leak_suspected {
            reasons.push(format!("{}: leak suspected", o.name));
            continue;
        }
        if !o.candidate.is_finite() {
            reasons.push(format!("{}: no finite score", o.name));
            continue;
        }
        let Some((deltas, shared)) = head_deltas(eval, o) else {
            notes.push(format!(
                "{}: no bar (no champion head, no live score)",
                o.name
            ));
            continue;
        };
        judged += 1;
        shared_heads += usize::from(shared);
        let bar = if shared {
            "max(champion, live)"
        } else {
            "live"
        };
        match origin_posterior(&deltas) {
            None => notes.push(format!(
                "{}: no rolling-origin evidence vs {bar} ({} paired origins)",
                o.name,
                deltas.len()
            )),
            Some(p) if p.mean <= 0.0 => reasons.push(format!(
                "{}: E[Δ] {:+.4} ± {:.4} vs {bar} over {} origins is not > 0",
                o.name, p.mean, p.sd, p.origins
            )),
            Some(p) => {
                wins += 1;
                shared_wins += usize::from(shared);
                notes.push(format!(
                    "{}: E[Δ] {:+.4} ± {:.4} vs {bar} over {} origins",
                    o.name, p.mean, p.sd, p.origins
                ));
            }
        }
    }
    let kind = if !reasons.is_empty() {
        DecisionKind::Reject
    } else if judged == 0 {
        if eval.champion_sha256.is_some() {
            reasons.push("no head has a bar against the champion".to_string());
            DecisionKind::Reject
        } else {
            DecisionKind::Promote
        }
    } else if wins > 0 && (shared_heads == 0 || shared_wins > 0) {
        DecisionKind::Promote
    } else {
        DecisionKind::Hold
    };
    reasons.extend(notes);
    Decision { kind, reasons }
}

/// One promotion per sweep under [`decide_posterior`]: of the `Promote`s, the best posterior
/// promotes: the highest expected improvement on the primary head (the spec's first outcome);
/// with an empty bar (bootstrap), the highest mean primary score over its origins (else its
/// aggregate score). Ties: the smaller `job_id`, then `candidate`. Every other `Promote`
/// becomes `Hold` with [`crate::spec::SWEEP_RUNNER_UP_REASON`]. Returns the winner's index.
pub fn one_promotion_by_posterior(evals: &[JobEval], decisions: &mut [Decision]) -> Option<usize> {
    let key = |e: &JobEval| {
        let Some(o) = e.outcomes.first() else {
            return f64::NEG_INFINITY;
        };
        match head_deltas(e, o) {
            Some((d, _)) => origin_posterior(&d).map_or(f64::NEG_INFINITY, |p| p.mean),
            None if o.origins.is_empty() => o.candidate,
            None => o.origins.iter().map(|r| r.candidate).sum::<f64>() / o.origins.len() as f64,
        }
    };
    let winner = (0..evals.len().min(decisions.len()))
        .filter(|&i| decisions[i].kind == DecisionKind::Promote)
        .max_by(|&i, &j| {
            key(&evals[i])
                .total_cmp(&key(&evals[j]))
                .then_with(|| evals[j].job_id.cmp(&evals[i].job_id))
                .then_with(|| evals[j].candidate.cmp(&evals[i].candidate))
        })?;
    for (i, d) in decisions.iter_mut().enumerate() {
        if i != winner && d.kind == DecisionKind::Promote {
            d.kind = DecisionKind::Hold;
            d.reasons
                .push(crate::spec::SWEEP_RUNNER_UP_REASON.to_string());
        }
    }
    Some(winner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::RollingOrigin;

    fn origins(c: &[f64], ch: Option<&[f64]>, live: Option<&[f64]>) -> Vec<RollingOrigin> {
        (0..c.len())
            .map(|i| RollingOrigin {
                origin_ms: i as i64,
                rows: 10,
                candidate: c[i],
                champion: ch.map(|v| v[i]),
                live: live.map(|v| v[i]),
            })
            .collect()
    }

    fn eval(champion: bool, heads: Option<&[&str]>, outcomes: Vec<OutcomeEval>) -> JobEval {
        let mut e = crate::spec::tests::eval_with(champion.then_some("c"), outcomes);
        e.champion_heads = heads.map(|h| h.iter().map(|s| (*s).to_string()).collect());
        e
    }

    fn head(name: &str, o: Vec<RollingOrigin>) -> OutcomeEval {
        let mut h = crate::spec::tests::head(name, 0.7, None, None);
        h.live = o.iter().find_map(|r| r.live);
        h.champion = o.iter().find_map(|r| r.champion);
        h.origins = o;
        h
    }

    #[test]
    fn the_posterior_needs_three_unequal_deltas() {
        assert_eq!(origin_posterior(&[0.1, 0.2]), None);
        assert_eq!(
            origin_posterior(&[0.0, 0.0, 0.0, 0.0]),
            None,
            "constant: improper"
        );
        let p = origin_posterior(&[0.1, 0.2, 0.3]).unwrap();
        assert!((p.mean - 0.2).abs() < 1e-12 && p.sd.is_infinite());
        let p = origin_posterior(&[0.1, 0.2, 0.3, 0.4, f64::NAN]).unwrap();
        assert_eq!(p.origins, 4);
        // t_3 at scale s/√n: var = s²/n · 3/1.
        let s2 = (0.15f64.powi(2) + 0.05f64.powi(2)) * 2.0 / 3.0;
        assert!((p.sd - (s2 / 4.0 * 3.0).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn origins_start_at_the_lineage_cutoff() {
        assert_eq!(
            rolling_origins(Some(50), &[90, 10, 50, 70, 90]),
            vec![50, 70, 90]
        );
        assert_eq!(rolling_origins(None, &[3, 1, 2]), vec![1, 2, 3]);
    }

    #[test]
    fn the_lineage_cutoff_is_inherited_through_teachers_and_champions() {
        // student <- teacher (cutoff 90) <- its champion (cutoff 120); the student's own is 100.
        let cut = |m: &str| match m {
            "student" => Some(100),
            "teacher" => Some(90),
            "old-champion" => Some(120),
            _ => None,
        };
        let parents = |m: &str| -> Vec<String> {
            match m {
                "student" => vec!["teacher".into()],
                "teacher" => vec!["old-champion".into(), "student".into()],
                _ => vec![],
            }
        };
        assert_eq!(lineage_cutoff_ms("student", cut, parents), Some(120));
        assert_eq!(lineage_cutoff_ms("nobody", cut, |_| Vec::new()), None);
    }

    #[test]
    fn decide_posterior_on_each_bar() {
        let up = [0.70, 0.72, 0.75, 0.71];
        let base = [0.60, 0.65, 0.62, 0.66];
        // Shared head, beats max(champion, live) at every origin: promote.
        let e = eval(
            true,
            Some(&["a"]),
            vec![head("a", origins(&up, Some(&base), Some(&base)))],
        );
        assert_eq!(decide_posterior(&e).kind, DecisionKind::Promote);
        // Loses on average: reject.
        let e = eval(
            true,
            Some(&["a"]),
            vec![head("a", origins(&base, Some(&up), None))],
        );
        assert_eq!(decide_posterior(&e).kind, DecisionKind::Reject);
        // Champion unscorable on its head (no champion score at any origin), the new head beats
        // live: no paired delta vs the champion, so hold, never a migration.
        let e = eval(
            true,
            Some(&["a"]),
            vec![
                head("a", origins(&up, None, Some(&base))),
                head("b", origins(&up, None, Some(&base))),
            ],
        );
        assert_eq!(decide_posterior(&e).kind, DecisionKind::Hold);
        // Head-set migration (no head in common): the bar is live.
        let e = eval(
            true,
            Some(&["old"]),
            vec![head("b", origins(&up, None, Some(&base)))],
        );
        assert_eq!(decide_posterior(&e).kind, DecisionKind::Promote);
        // A thin head (two origins) neither wins nor loses; the other head decides.
        let e = eval(
            true,
            Some(&["a", "thin"]),
            vec![
                head("a", origins(&up, Some(&base), None)),
                head("thin", origins(&[0.1, 0.2], Some(&[0.9, 0.9]), None)),
            ],
        );
        assert_eq!(decide_posterior(&e).kind, DecisionKind::Promote);
        // A constant lockbox (every model scores the same): no evidence, hold.
        let e = eval(
            true,
            Some(&["a"]),
            vec![head("a", origins(&base, Some(&base), None))],
        );
        assert_eq!(decide_posterior(&e).kind, DecisionKind::Hold);
        // No origins at all (a pre-rolling eval): hold.
        let e = eval(true, Some(&["a"]), vec![head("a", Vec::new())]);
        assert_eq!(decide_posterior(&e).kind, DecisionKind::Hold);
        // Bootstrap: no champion and no live anywhere, an empty bar.
        let e = eval(false, None, vec![head("a", origins(&up, None, None))]);
        assert_eq!(decide_posterior(&e).kind, DecisionKind::Promote);
        // A champion with no head to judge (no shared head, no live): reject.
        let e = eval(
            true,
            Some(&["old"]),
            vec![head("b", origins(&up, None, None))],
        );
        assert_eq!(decide_posterior(&e).kind, DecisionKind::Reject);
    }

    #[test]
    fn the_best_posterior_promotes_once_per_sweep() {
        let base = [0.60, 0.65, 0.62, 0.66];
        let small = [0.61, 0.67, 0.62, 0.68];
        let big = [0.70, 0.72, 0.75, 0.71];
        let mut a = eval(
            true,
            Some(&["a"]),
            vec![head("a", origins(&small, Some(&base), None))],
        );
        let mut b = eval(
            true,
            Some(&["a"]),
            vec![head("a", origins(&big, Some(&base), None))],
        );
        a.job_id = "A".into();
        b.job_id = "B".into();
        let evals = [a, b];
        let mut d: Vec<Decision> = evals.iter().map(decide_posterior).collect();
        assert!(d.iter().all(|d| d.kind == DecisionKind::Promote));
        assert_eq!(one_promotion_by_posterior(&evals, &mut d), Some(1));
        assert_eq!(d[0].kind, DecisionKind::Hold);
    }
}
