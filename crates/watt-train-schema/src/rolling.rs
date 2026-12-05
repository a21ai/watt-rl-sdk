//! One evaluation invariant (`docs/FACTOR_DOWN.md` §2): the promotion rule [`decide`]
//! (re-exported as `crate::spec::decide`).
//!
//! **Score-before-train, block evidence.** A model is scored only on rows after its lineage
//! cutoff ([`lineage_cutoff_ms`]: the max training cutoff over itself, its teachers and its
//! champion, inherited through theirs), per evidence block: the head's labelled lockbox rows
//! after the cutoff in contiguous time blocks of `⌊√n⌋` rows, on a bool head
//! `min(⌊√n⌋, n_minority)` equal blocks so each expects both classes ([`evidence_blocks`],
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
//! **Act heads: one pooled SNIPS, its own variance, its support.** An act head's value is the
//! self-normalised IPS (SNIPS) estimate `V = Σ w·r / Σ w`, `w = π(a_logged|x) / μ(a_logged|x)`
//! (`crate::score::act_value`). A ratio is not additive: the mean of per-block ratios is not the
//! ratio of the union, and a block that misses a policy's rare, heavy-weight decisions scores
//! only the decisions it shares with the logger (the self-normaliser `Σ w` shrinks and
//! re-scales them), so a mean of per-block SNIPS deltas leans toward the logger's value
//! exactly when the policy's mass sits on rarely logged choices. With the per-block sums
//! ([`crate::spec::ImportanceSums`] in `RollingOrigin::{candidate,champion,live}_is`) `decide`
//! judges one SNIPS over all `k` blocks instead, with blocks as the paired units of its
//! variance:
//!
//! - per factor `f` (a plain act has one) and scorer, `V_f = Σ_b swr_bf / Σ_b sw_bf`, and per
//!   block the linearised (influence-function) pseudo-value
//!   `P_bf = V_f + (swr_bf - V_f·sw_bf) / (Σ_b sw_bf / k)`; a factored act's `P_b` is the mean
//!   over factors (`crate::score::factored_value`). The live path's weights are all `1`.
//! - the paired delta against an incumbent is `d_b = P_b(candidate) - P_b(incumbent)`, into
//!   the same Jeffreys posterior as every head. `mean(d) = V(candidate) - V(incumbent)`
//!   exactly (the residuals sum to 0), and `sd(d)² / k` is the delta-method variance of the
//!   SNIPS difference, `Σ_b (Σ_{i∈b} w_i (r_i - V) / W̄)² / k²` (`W̄ = Σ w / k`): the per-row
//!   estimator variance `Σ w² (r - V)² / (Σ w)²` plus the between-block covariance (a
//!   cluster-robust, random-effects variance). Nothing is tuned: low-ESS evidence (a few heavy
//!   weights, Kish ESS `(Σw)² / Σw²`) lands in a few blocks' residuals and widens the posterior
//!   by itself, and a block where the policy matched nothing still counts (its residual is 0).
//!   `k ≥ 3` blocks with unequal `d_b` make it proper, as everywhere.
//!
//! **Support.** SNIPS identifies the value of a policy's choices only where the logger could
//! have made them: `E_μ[w] = Σ_{a: μ(a|x) > 0} π(a|x)`. A decision whose logged propensity is
//! `1` (the logger was deterministic there) and whose policy choice differs is a choice with
//! no logged support ([`crate::spec::ImportanceSums::unsupported`]); a randomised decision
//! (`propensity < 1`) supports every choice. The support of a scorer is `s = 1 - u`, `u` the
//! unsupported share of its judged decisions. SNIPS (`w = 0` there) estimates the value on the
//! supported share only; the rest is not identified by the log, so the policy's value is the
//! identified set `(1 - u)·V + u·[r_min, r_max]` (`r_min`/`r_max`: the smallest and largest
//! reward judged, `RollingOrigin::reward_min/max`; unbounded without them). The delta posterior
//! is taken at both ends (the candidate's lower end against the incumbent's upper end, and the
//! reverse): a **win** needs the lower posterior proper with `E[Δ] > 0`, a **loss** the upper one
//! proper with `E[Δ] ≤ 0`; a set that straddles 0, or an unbounded one, is no evidence and the
//! head is not judged. With full support (`u = 0`) both ends are the SNIPS delta: no change.
//! Rows of rarely logged choices are support, not unsupported mass: their thinness shows in the
//! ESS and the posterior's width, not in `s`.
//!
//! An act head (one whose blocks carry the candidate's sums) needs the sums of every scorer it
//! is judged against on every block where that scorer is scored: a block without them leaves
//! the head not judged, naming the scorer and the blocks ([`decide`]); never a per-block
//! fallback. A head without sums on any block (not an act head, a rank with a logged choice) is
//! judged on its per-block deltas.
//!
//! [`RollingOrigin`]: crate::spec::RollingOrigin

use crate::spec::{
    Decision, DecisionKind, ImportanceSums, JobEval, OutcomeEval, RollingOrigin,
    SWEEP_RUNNER_UP_REASON,
};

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

/// The evidence blocks of one head (`docs/FACTOR_DOWN.md` §2): its labelled rows strictly
/// after `lineage_cutoff_ms` (all of them when `None`), sorted by time and cut into contiguous
/// blocks of equal row counts. `n`: those rows.
///
/// - Any head but a bool one (`class: None`): `⌊√n⌋` rows per block, the standard
///   block-bootstrap length: the block count and the rows per block both grow with the
///   evidence, with no constant.
/// - A bool head (ROC-AUC; `class: Some(c)`, `c[i]` the class of row `labelled_row_ts[i]`,
///   the same length): `min(⌊√n⌋, n_minority)` blocks of `⌊n / blocks⌋` rows (`n_minority`:
///   the rarer class's rows among the `n`), so each block expects at least one row of each
///   class (a one-class block ranks nothing). A balanced head gets `⌊√n⌋` blocks; one class
///   only, no blocks.
///
/// A block never splits rows with the same timestamp (it runs on to the last of them), and a
/// remainder short of a block's rows joins the last block. Each block is `[start_ms, end_ms)`:
/// `start_ms` its first row's time, `end_ms` the next block's `start_ms` (the last: its last
/// row's time + 1), so the blocks tile time from the first row on and
/// `watt_rl_sdk::origin_labels` with the starts cuts the labels block by block. One
/// [`crate::spec::RollingOrigin`] per block.
#[must_use]
pub fn evidence_blocks(
    lineage_cutoff_ms: Option<i64>,
    labelled_row_ts: &[i64],
    class: Option<&[bool]>,
) -> Vec<(i64, i64)> {
    let after = |t: &i64| lineage_cutoff_ms.is_none_or(|c| *t > c);
    let mut ts: Vec<i64> = labelled_row_ts.iter().copied().filter(after).collect();
    ts.sort_unstable();
    let n = ts.len();
    let k = match class {
        None => n.isqrt(),
        Some(c) => {
            let pos = labelled_row_ts
                .iter()
                .zip(c)
                .filter(|(t, y)| after(t) && **y)
                .count();
            match n.isqrt().min(pos.min(n - pos)) {
                0 => return Vec::new(),
                blocks => n / blocks,
            }
        }
    };
    let mut starts: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < n {
        starts.push(i);
        i += k;
        while i < n && ts[i] == ts[i - 1] {
            i += 1;
        }
    }
    if starts.len() > 1 && n - starts[starts.len() - 1] < k {
        starts.pop();
    }
    (0..starts.len())
        .map(|b| {
            let end = starts.get(b + 1).map_or(ts[n - 1] + 1, |&j| ts[j]);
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

/// Why a head with bounds straddling 0 is not judged.
const OPEN: &str = "choices the logger never made leave its sign open";

/// One incumbent a head must beat, and the paired per-origin deltas against it: `lower` and
/// `upper` bound the delta (equal unless the candidate or champion made choices the logger
/// never would: module docs, act heads).
struct Bar {
    who: &'static str,
    /// The head's evidence blocks (its origins), paired or not: a block where either side
    /// has no finite score adds no delta.
    blocks: usize,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

/// One scorer's per-block pooled-SNIPS pseudo-values, lower and upper (module docs, act
/// heads): `blocks[b]` its [`ImportanceSums`] per factor in block `b` (empty: not scored
/// there). `None` when no factor has a matched or unsupported decision.
fn pseudo_values(blocks: &[&[ImportanceSums]], rmin: f64, rmax: f64) -> Option<[Vec<f64>; 2]> {
    let k = blocks.len() as f64;
    let mut out = [vec![0.0; blocks.len()], vec![0.0; blocks.len()]];
    let mut used = 0.0;
    for (f, t) in factor_totals(blocks.iter().copied())
        .into_iter()
        .enumerate()
    {
        let at = |b: &[ImportanceSums]| b.get(f).cloned().unwrap_or_default();
        if t.n == 0 {
            continue;
        }
        if t.sw <= 0.0 {
            if t.unsupported > 0 {
                used += 1.0;
                for x in &mut out[0] {
                    *x += rmin;
                }
                for x in &mut out[1] {
                    *x += rmax;
                }
            }
            continue;
        }
        used += 1.0;
        let (v, scale) = (t.swr / t.sw, t.sw / k);
        let u = t.unsupported as f64 / t.n as f64;
        for (b, sums) in blocks.iter().enumerate() {
            let x = at(sums);
            let p = v + (x.swr - v * x.sw) / scale;
            // An unsupported share `u` of the choices is worth anything in the reward range.
            let bound = |r: f64| if u > 0.0 { (1.0 - u) * p + u * r } else { p };
            out[0][b] += bound(rmin);
            out[1][b] += bound(rmax);
        }
    }
    (used > 0.0).then(|| out.map(|v| v.into_iter().map(|x| x / used).collect()))
}

/// The per-origin paired deltas `candidate - side` over the origins where both are scored.
fn paired_bar(o: &OutcomeEval, who: &'static str, side: fn(&RollingOrigin) -> Option<f64>) -> Bar {
    let d: Vec<f64> = o
        .origins
        .iter()
        .filter_map(|r| Some(r.candidate - side(r)?))
        .collect();
    Bar {
        who,
        blocks: o.origins.len(),
        lower: d.clone(),
        upper: d,
    }
}

/// A head's bar: one [`Bar`] per incumbent it must beat. The champion on a head it has
/// (`shared`), live wherever live is scored; empty when the head has no bar at all (no
/// champion head, no live). Each incumbent is judged on its own: a per-origin
/// `max(champion, live)` would bias the bar upward (`E[max(X, Y)] ≥ max(E[X], E[Y])`, more so
/// the noisier the blocks). An act head (any origin carries the candidate's [`ImportanceSums`])
/// is judged on the pooled SNIPS (module docs), and `Err` names the scorer and blocks missing
/// their sums; any other head per origin.
fn head_bars(eval: &JobEval, o: &OutcomeEval) -> (Result<Vec<Bar>, String>, bool) {
    let r = &o.origins;
    let scored = o.champion.is_some() || r.iter().any(|r| r.champion.is_some());
    let shared = scored
        || (eval.champion_sha256.is_some()
            && eval
                .champion_heads
                .as_ref()
                .is_none_or(|h| h.contains(&o.name)));
    let lo = r
        .iter()
        .filter_map(|x| x.reward_min)
        .fold(f64::INFINITY, f64::min);
    let hi = r
        .iter()
        .filter_map(|x| x.reward_max)
        .fold(f64::NEG_INFINITY, f64::max);
    let (lo, hi) = if lo <= hi {
        (lo, hi)
    } else {
        (f64::NEG_INFINITY, f64::INFINITY)
    };
    let side = |f: fn(&RollingOrigin) -> &[ImportanceSums]| {
        let b: Vec<&[ImportanceSums]> = r.iter().map(f).collect();
        pseudo_values(&b, lo, hi)
    };
    let act = r.iter().any(|x| !x.candidate_is.is_empty());
    let live_scored = o.live.is_some() || r.iter().any(|x| x.live.is_some());
    if act {
        let missing = |who: &str, lacks: &dyn Fn(&RollingOrigin) -> bool| {
            let k = r.iter().filter(|x| lacks(x)).count();
            (k > 0).then(|| {
                format!(
                    "act head without {who} importance sums on {k} of {} blocks",
                    r.len()
                )
            })
        };
        let cause = missing("candidate", &|x| x.candidate_is.is_empty())
            .or_else(|| {
                shared
                    .then(|| {
                        missing("champion", &|x| {
                            x.champion.is_some() && x.champion_is.is_empty()
                        })
                    })
                    .flatten()
            })
            .or_else(|| missing("live", &|x| x.live.is_some() && x.live_is.is_empty()));
        if let Some(cause) = cause {
            return (Err(cause), shared);
        }
    }
    let cand = act.then(|| side(|x| &x.candidate_is)).flatten();
    let vs = |cand: &[Vec<f64>; 2], who, inc: Option<[Vec<f64>; 2]>| {
        let [il, iu] = inc.unwrap_or_else(|| [Vec::new(), Vec::new()]);
        let d = |c: &[f64], i: &[f64]| c.iter().zip(i).map(|(c, i)| c - i).collect();
        Bar {
            who,
            blocks: r.len(),
            lower: d(&cand[0], &iu),
            upper: d(&cand[1], &il),
        }
    };
    let mut bars = Vec::new();
    if shared {
        bars.push(match &cand {
            Some(c) => vs(c, "champion", side(|x| &x.champion_is)),
            None => paired_bar(o, "champion", |x| x.champion),
        });
    }
    if live_scored {
        bars.push(match &cand {
            Some(c) => vs(c, "live", side(|x| &x.live_is)),
            None => paired_bar(o, "live", |x| x.live),
        });
    }
    (Ok(bars), shared)
}

/// A head's verdict against its bar ([`head_bars`]).
enum HeadVerdict {
    /// Every incumbent's lower posterior is proper with `E[Δ] > 0`.
    Win,
    /// A proper upper `E[Δ] <= 0` against some incumbent.
    Loss,
    /// No loss, but some incumbent's evidence is too thin for a posterior, or its bounds
    /// leave the sign open.
    Thin,
}

/// [`HeadVerdict`] of a head, and its evidence per incumbent for the reason: what decided first
/// (on a loss or a win the binding incumbent, else the thin one).
fn judge(bars: &[Bar]) -> (HeadVerdict, String) {
    let mut proper = Vec::new();
    let mut thin = Vec::new();
    for b in bars {
        let (who, n) = (b.who, b.lower.len());
        let txt = |op: &str, p: OriginPosterior| {
            let (m, sd, k) = (p.mean, p.sd, p.origins);
            (
                m,
                format!("E[Δ] {op}{m:+.4} ± {sd:.4} vs {who} over {k} origins"),
            )
        };
        match (origin_posterior(&b.lower), origin_posterior(&b.upper)) {
            (Some(l), Some(u)) if l == u => proper.push(txt("", l)),
            (Some(l), Some(u)) if 0.0 < l.mean && l.mean <= u.mean => proper.push(txt("≥ ", l)),
            (l, Some(u)) if u.mean <= 0.0 && l.is_none_or(|l| l.mean <= u.mean) => {
                proper.push(txt("≤ ", u));
            }
            (Some(l), Some(u)) => thin.push(format!(
                "E[Δ] in [{:+.4}, {:+.4}] vs {who} over {n} origins: {OPEN}",
                l.mean, u.mean
            )),
            (l, _) => thin.push(no_posterior(
                who,
                b.blocks,
                if l.is_none() { &b.lower } else { &b.upper },
            )),
        }
    }
    proper.sort_by(|a, b| a.0.total_cmp(&b.0));
    let v = match proper.first() {
        Some((m, _)) if *m <= 0.0 => HeadVerdict::Loss,
        _ if !thin.is_empty() => HeadVerdict::Thin,
        Some(_) => HeadVerdict::Win,
        None => HeadVerdict::Thin,
    };
    let mut parts: Vec<String> = proper.into_iter().map(|(_, t)| t).collect();
    // What decided first: the binding loss, else the thin evidence.
    if matches!(v, HeadVerdict::Loss) {
        parts.extend(thin);
    } else {
        parts.splice(0..0, thin);
    }
    (v, parts.join(", "))
}

/// Why `deltas` (one bar's paired per-block deltas) have no posterior ([`origin_posterior`]),
/// from the data: they don't vary, too few of the head's `blocks` carry a finite paired delta
/// (either side unscored or non-finite there), or there are too few blocks.
fn no_posterior(who: &str, blocks: usize, deltas: &[f64]) -> String {
    let n = blocks.max(deltas.len());
    let k = deltas.iter().filter(|x| x.is_finite()).count();
    if k >= 3 {
        format!("{n} blocks vs {who}, but their paired deltas don't vary (no posterior)")
    } else if k < n {
        format!(
            "only {k} of {n} blocks vs {who} carry finite paired scores, too few for a posterior"
        )
    } else {
        format!("{n} paired evidence blocks vs {who}, too few for a posterior")
    }
}

/// Per factor, one scorer's [`ImportanceSums`] pooled over `blocks` (each: one entry per factor).
fn factor_totals<'a>(blocks: impl Iterator<Item = &'a [ImportanceSums]>) -> Vec<ImportanceSums> {
    let mut t: Vec<ImportanceSums> = Vec::new();
    for b in blocks {
        if t.len() < b.len() {
            t.resize(b.len(), ImportanceSums::default());
        }
        for (a, x) in t.iter_mut().zip(b) {
            *a = a.add(x);
        }
    }
    t
}

/// An act head's candidate support statistics over its evidence blocks, for the reason:
/// per factor ESS and support, the binding (smallest) of each.
fn support_note(o: &OutcomeEval) -> Option<String> {
    let t = factor_totals(o.origins.iter().map(|r| r.candidate_is.as_slice()));
    let min = |f: fn(&ImportanceSums) -> f64| t.iter().map(f).fold(f64::INFINITY, f64::min);
    (!t.is_empty()).then(|| {
        format!(
            "candidate ESS {:.1} of {} decisions, support {:.3}",
            min(ImportanceSums::ess),
            t.iter().map(|x| x.n).max().unwrap_or(0),
            min(ImportanceSums::support)
        )
    })
}

/// The evaluation invariant's verdict on `eval` (module docs), from its
/// [`OutcomeEval::origins`]. **Promote** when no judged head loses to an incumbent, one beats
/// every incumbent it has, and (if the champion has any of the heads) one of the champion's
/// heads does; **Hold** when nothing loses but the evidence is not there yet (more origins
/// accumulate it); **Reject** on a loss or a champion with no head to judge. A head with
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
        if !o.candidate.is_finite() && o.origins.is_empty() {
            notes.push(format!("{}: no candidate score", o.name));
            continue;
        }
        let (bars, shared) = head_bars(eval, o);
        let bars = match bars {
            Ok(b) => b,
            Err(cause) => {
                judged += 1;
                shared_heads += usize::from(shared);
                notes.push(format!("{}: not judged: {cause}", o.name));
                continue;
            }
        };
        if bars.is_empty() {
            notes.push(format!(
                "{}: no bar (no champion head, no live score)",
                o.name
            ));
            continue;
        }
        judged += 1;
        shared_heads += usize::from(shared);
        let (v, why) = judge(&bars);
        let note = support_note(o).map_or_else(String::new, |n| format!("; {n}"));
        match v {
            HeadVerdict::Thin => notes.push(format!("{}: not judged: {why}{note}", o.name)),
            HeadVerdict::Loss => {
                reasons.push(format!("{}: {why} is not > 0 on every bar{note}", o.name));
            }
            HeadVerdict::Win => {
                wins += 1;
                shared_wins += usize::from(shared);
                notes.push(format!("{}: {why}{note}", o.name));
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

/// A head's standing for [`one_promotion_per_sweep`].
#[derive(Clone, Copy)]
enum Standing {
    /// Judged: a proper posterior against every incumbent; the binding (smallest) `E[Δ]`.
    Judged(f64),
    /// An empty bar (bootstrap): the mean candidate score over its origins (else its aggregate).
    Bootstrap(f64),
    /// Not judged: some incumbent's evidence is too thin, or no candidate score.
    Unjudged,
}

fn standing(e: &JobEval, o: &OutcomeEval) -> Standing {
    let Ok(bars) = head_bars(e, o).0 else {
        return Standing::Unjudged;
    };
    if bars.is_empty() {
        let s = if o.origins.is_empty() {
            o.candidate
        } else {
            o.origins.iter().map(|r| r.candidate).sum::<f64>() / o.origins.len() as f64
        };
        return if s.is_finite() {
            Standing::Bootstrap(s)
        } else {
            Standing::Unjudged
        };
    }
    bars.iter()
        .map(|b| origin_posterior(&b.lower).map(|p| p.mean))
        .try_fold(f64::INFINITY, |m, x| Some(m.min(x?)))
        .map_or(Standing::Unjudged, Standing::Judged)
}

/// One promotion per sweep under [`decide`]: of the `Promote`s, the best promotes, compared
/// head by head in spec order (the outcome order of the evals, first seen first). On each head:
///
/// - judged for both (a proper posterior against every incumbent): the higher binding `E[Δ]`
///   (the smallest over its incumbents) wins;
/// - judged for one only: that one wins iff its binding `E[Δ] > 0` (evidence of a win beats
///   no evidence); otherwise the head is skipped;
/// - an empty bar for both (bootstrap): the higher mean candidate score over its origins
///   (else its aggregate score) wins;
/// - anything else (unjudged for both, or a bar for one and none for the other): skipped.
///
/// A tie moves on to the next head. Only when every head ties or is skipped: the smaller
/// `job_id`, then `candidate`. Every other `Promote` becomes `Hold` with
/// [`crate::spec::SWEEP_RUNNER_UP_REASON`]. Returns the winner's index.
pub fn one_promotion_per_sweep(evals: &[JobEval], decisions: &mut [Decision]) -> Option<usize> {
    use std::cmp::Ordering;
    let promotes: Vec<usize> = (0..evals.len().min(decisions.len()))
        .filter(|&i| decisions[i].kind == DecisionKind::Promote)
        .collect();
    let mut heads: Vec<&str> = Vec::new();
    for o in promotes.iter().flat_map(|&i| &evals[i].outcomes) {
        if !heads.contains(&o.name.as_str()) {
            heads.push(&o.name);
        }
    }
    let at = |e: &JobEval, h: &str| {
        e.outcomes
            .iter()
            .find(|o| o.name == h)
            .map_or(Standing::Unjudged, |o| standing(e, o))
    };
    let better = |a: &JobEval, b: &JobEval| {
        heads
            .iter()
            .map(|h| match (at(a, h), at(b, h)) {
                (Standing::Judged(x), Standing::Judged(y))
                | (Standing::Bootstrap(x), Standing::Bootstrap(y)) => x.total_cmp(&y),
                (Standing::Judged(x), _) if x > 0.0 => Ordering::Greater,
                (_, Standing::Judged(y)) if y > 0.0 => Ordering::Less,
                _ => Ordering::Equal,
            })
            .find(|c| c.is_ne())
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.job_id.cmp(&a.job_id))
            .then_with(|| b.candidate.cmp(&a.candidate))
    };
    let winner = promotes
        .iter()
        .copied()
        .max_by(|&i, &j| better(&evals[i], &evals[j]))?;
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
