//! One evaluation invariant (`docs/FACTOR_DOWN.md` §2): the promotion rule [`decide`]
//! (re-exported as `crate::spec::decide`).
//!
//! **Score-before-train, block evidence.** A model is scored only on rows after its lineage
//! cutoff ([`lineage_cutoff_ms`]: the max training cutoff over itself, its teachers and its
//! champion, inherited through theirs), per evidence block: the head's labelled lockbox rows
//! after the cutoff in contiguous time blocks of `⌊√n⌋` rows ([`evidence_blocks`],
//! [`RollingOrigin`]).
//!
//! **One decision rule** ([`decide`]). Per head the bar is every scorable incumbent, each
//! judged on its own: the champion on a head it has, live wherever live is scored, so live alone
//! on a head the champion lacks (a head-set migration), nothing without either (bootstrap: an
//! empty bar). The evidence against one incumbent is the paired per-origin delta
//! `candidate - incumbent` over the origins where both are scored. A head wins iff the posterior
//! expected paired improvement is `> 0` against every incumbent (the binding one: the smallest);
//! it loses on `<= 0` against any. Never a per-origin `max(champion, live)`: the max of two noisy
//! estimates biases the bar upward. Promote iff a judged head wins and none loses (and, when the
//! champion shares heads, one of those wins). No floor, cap or p-threshold: a head too thin for
//! a proper posterior against an incumbent neither wins nor loses.
//!
//! **The posterior.** Normal deltas with unknown mean and variance under the Jeffreys prior
//! `p(μ, σ) ∝ 1/σ` (no prior constant: it is the scale-invariant reference prior, so a metric's
//! units do not matter). The marginal posterior of the mean delta is Student-t with `n - 1`
//! degrees of freedom, centre `mean(d)`, scale `sd(d)/√n`. It is proper only with `n ≥ 2`
//! deltas that are not all equal, and has a mean only with `n ≥ 3`; otherwise the head has no
//! evidence. Zero-variance deltas (a constant lockbox: every model scores the same) are
//! improper, so "no win" falls out instead of an off-mode rule. A block whose labels cannot
//! rank models (one class on a bool head's ROC-AUC) is no unit at all: its writer omits it
//! ([`crate::score::ranks_models`], [`RollingOrigin`]), so it adds no zero delta. Chosen over a
//! Bayesian bootstrap because the bootstrap's posterior mean exists at `n = 1`: one origin
//! would decide a head.
//!
//! **Evals without blocks.** An eval from a writer that predates blocks carries one origin per
//! dataset sync ([`rolling_origins`]), usually one or two: too few for a posterior, so its
//! heads are not judged and the job holds until its trainer emits blocks. `decide` cannot cut
//! blocks itself: an eval carries no per-row scores.
//!
//! [`RollingOrigin`]: crate::spec::RollingOrigin

use crate::spec::{Decision, DecisionKind, JobEval, OutcomeEval, SWEEP_RUNNER_UP_REASON};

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

/// The evidence blocks of one head (`docs/FACTOR_DOWN.md` §2): its labelled rows strictly
/// after `lineage_cutoff_ms` (all of them when `None`), sorted by time and cut into contiguous
/// blocks of `⌊√n⌋` rows (`n`: those rows), the standard block-bootstrap length: the block
/// count and the rows per block both grow with the evidence, with no constant. A block never
/// splits rows with the same timestamp (it runs on to the last of them), and a remainder short
/// of `⌊√n⌋` rows joins the last block. Each block is `[start_ms, end_ms)`: `start_ms` its first
/// row's time, `end_ms` the next block's `start_ms` (the last: its last row's time + 1), so the
/// blocks tile time from the first row on and `watt_rl_sdk::origin_labels` with the starts
/// cuts the labels block by block. One [`crate::spec::RollingOrigin`] per block.
#[must_use]
pub fn evidence_blocks(lineage_cutoff_ms: Option<i64>, labelled_row_ts: &[i64]) -> Vec<(i64, i64)> {
    let mut ts: Vec<i64> = labelled_row_ts
        .iter()
        .copied()
        .filter(|t| lineage_cutoff_ms.is_none_or(|c| *t > c))
        .collect();
    ts.sort_unstable();
    let k = ts.len().isqrt();
    let mut starts: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < ts.len() {
        starts.push(i);
        i += k;
        while i < ts.len() && ts[i] == ts[i - 1] {
            i += 1;
        }
    }
    if starts.len() > 1 && ts.len() - starts[starts.len() - 1] < k {
        starts.pop();
    }
    (0..starts.len())
        .map(|b| {
            let end = starts.get(b + 1).map_or(ts[ts.len() - 1] + 1, |&j| ts[j]);
            (ts[starts[b]], end)
        })
        .collect()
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

/// A head's bar: one `(incumbent, paired per-origin deltas)` per incumbent it must beat, each
/// over the origins where both sides are scored. The champion on a head it has (`shared`), live
/// wherever live is scored; empty when the head has no bar at all (no champion head, no live).
/// Each incumbent is judged on its own: a per-origin `max(champion, live)` would bias the bar
/// upward (`E[max(X, Y)] ≥ max(E[X], E[Y])`, more so the noisier the blocks).
fn head_bars(eval: &JobEval, o: &OutcomeEval) -> (Vec<(&'static str, Vec<f64>)>, bool) {
    let scored = o.champion.is_some() || o.origins.iter().any(|r| r.champion.is_some());
    let shared = scored
        || (eval.champion_sha256.is_some()
            && eval
                .champion_heads
                .as_ref()
                .is_none_or(|h| h.contains(&o.name)));
    let paired = |side: fn(&crate::spec::RollingOrigin) -> Option<f64>| {
        o.origins
            .iter()
            .filter_map(|r| Some(r.candidate - side(r)?))
            .collect()
    };
    let mut bars = Vec::new();
    if shared {
        bars.push(("champion", paired(|r| r.champion)));
    }
    if o.live.is_some() || o.origins.iter().any(|r| r.live.is_some()) {
        bars.push(("live", paired(|r| r.live)));
    }
    (bars, shared)
}

/// A head's verdict against its bar ([`head_bars`]).
enum HeadVerdict {
    /// Every incumbent's posterior is proper with `E[Δ] > 0`; the binding (smallest) `E[Δ]`.
    Win(f64),
    /// A proper `E[Δ] <= 0` against some incumbent.
    Loss,
    /// No loss, but some incumbent's evidence is too thin for a posterior.
    Thin,
}

/// [`HeadVerdict`] of a head, and its evidence per incumbent for the reason: what decided first
/// (on a loss or a win the binding incumbent, else the thin one).
fn judge(bars: &[(&'static str, Vec<f64>)]) -> (HeadVerdict, String) {
    let mut proper = Vec::new();
    let mut thin = Vec::new();
    for (who, d) in bars {
        match origin_posterior(d) {
            Some(p) => proper.push((who, p)),
            None => thin.push(format!("{} paired evidence blocks vs {who}", d.len())),
        }
    }
    proper.sort_by(|a, b| a.1.mean.total_cmp(&b.1.mean));
    let v = match proper.first() {
        Some((_, p)) if p.mean <= 0.0 => HeadVerdict::Loss,
        _ if !thin.is_empty() => HeadVerdict::Thin,
        Some((_, p)) => HeadVerdict::Win(p.mean),
        None => HeadVerdict::Thin,
    };
    let mut parts: Vec<String> = proper
        .iter()
        .map(|(who, p)| {
            format!(
                "E[Δ] {:+.4} ± {:.4} vs {who} over {} origins",
                p.mean, p.sd, p.origins
            )
        })
        .collect();
    // What decided first: the binding loss, else the thin evidence.
    if matches!(v, HeadVerdict::Loss) {
        parts.extend(thin);
    } else {
        parts.splice(0..0, thin);
    }
    (v, parts.join(", "))
}

/// The evaluation invariant's verdict on `eval` (module docs), from its
/// [`OutcomeEval::origins`]. **Promote** when no judged head loses to an incumbent, one beats
/// every incumbent it has, and (if the champion has any of the heads) one of the champion's
/// heads does; **Hold** when nothing loses but the evidence is not there yet (more origins
/// accumulate it); **Reject** on a loss, a leak, or a champion with no head to judge. A head with
/// no candidate score has no paired delta (no evidence), like an unscorable incumbent. With
/// no champion and no live score on any head the bar is empty: any finite candidate promotes
/// (bootstrap; [`one_promotion_per_sweep`] keeps the best).
#[must_use]
pub fn decide(eval: &JobEval) -> Decision {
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
        if !o.candidate.is_finite() && o.origins.is_empty() {
            notes.push(format!("{}: no candidate score", o.name));
            continue;
        }
        let (bars, shared) = head_bars(eval, o);
        if bars.is_empty() {
            notes.push(format!(
                "{}: no bar (no champion head, no live score)",
                o.name
            ));
            continue;
        }
        judged += 1;
        shared_heads += usize::from(shared);
        match judge(&bars) {
            (HeadVerdict::Thin, why) => notes.push(format!(
                "{}: not judged: {why}, too few for a posterior",
                o.name
            )),
            (HeadVerdict::Loss, why) => {
                reasons.push(format!("{}: {why} is not > 0 on every bar", o.name))
            }
            (HeadVerdict::Win(_), why) => {
                wins += 1;
                shared_wins += usize::from(shared);
                notes.push(format!("{}: {why}", o.name));
            }
        }
    }
    let kind = if !reasons.is_empty() {
        DecisionKind::Reject
    } else if judged == 0 {
        if eval.champion_sha256.is_some() {
            reasons.push("no head has a bar against the champion".to_string());
            DecisionKind::Reject
        } else if eval.outcomes.iter().any(|o| o.candidate.is_finite()) {
            DecisionKind::Promote
        } else {
            reasons.push("no finite score".to_string());
            DecisionKind::Reject
        }
    } else if wins > 0 && (shared_heads == 0 || shared_wins > 0) {
        DecisionKind::Promote
    } else {
        reasons.push(if wins == 0 {
            "not judged: no head has evidence of a win yet".to_string()
        } else {
            "not judged: no head the champion has shows a win yet".to_string()
        });
        DecisionKind::Hold
    };
    reasons.extend(notes);
    Decision { kind, reasons }
}

/// One promotion per sweep under [`decide`]: of the `Promote`s, the best posterior
/// promotes: the highest binding expected improvement (the smallest over its incumbents) on the
/// primary head (the spec's first outcome);
/// with an empty bar (bootstrap), the highest mean primary score over its origins (else its
/// aggregate score). Ties: the smaller `job_id`, then `candidate`. Every other `Promote`
/// becomes `Hold` with [`crate::spec::SWEEP_RUNNER_UP_REASON`]. Returns the winner's index.
pub fn one_promotion_per_sweep(evals: &[JobEval], decisions: &mut [Decision]) -> Option<usize> {
    let key = |e: &JobEval| {
        let Some(o) = e.outcomes.first() else {
            return f64::NEG_INFINITY;
        };
        let (bars, _) = head_bars(e, o);
        if !bars.is_empty() {
            return match judge(&bars).0 {
                HeadVerdict::Win(m) => m,
                HeadVerdict::Loss | HeadVerdict::Thin => f64::NEG_INFINITY,
            };
        }
        if o.origins.is_empty() {
            o.candidate
        } else {
            o.origins.iter().map(|r| r.candidate).sum::<f64>() / o.origins.len() as f64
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
            d.reasons.push(SWEEP_RUNNER_UP_REASON.to_string());
        }
    }
    Some(winner)
}

#[cfg(test)]
pub(crate) mod tests;
