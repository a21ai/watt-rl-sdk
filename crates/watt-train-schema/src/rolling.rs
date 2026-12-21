//! Score-before-train block evidence and the promotion rule [`decide`].

use crate::spec::{
    Decision, DecisionKind, ImportanceSums, JobEval, OutcomeEval, RollingOrigin,
    SWEEP_RUNNER_UP_REASON,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OriginPosterior {
    pub origins: usize,
    pub mean: f64,
    pub sd: f64,
}

/// Jeffreys-prior posterior of the mean of `deltas`; `None` when fewer than 3 finite or zero variance.
#[must_use]
pub fn origin_posterior(deltas: &[f64]) -> Option<OriginPosterior> {
    let d: Vec<f64> = deltas.iter().copied().filter(|x| x.is_finite()).collect();
    let n = d.len();
    if n < 3 {
        return None;
    }
    let nf = n as f64;
    let mean = d.iter().sum::<f64>() / nf;
    let ss: f64 = d.iter().map(|x| (x - mean).powi(2)).sum();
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

/// Upper bound on chronological evidence blocks: keeps blocks large enough to remain
/// weakly dependent on autocorrelated time-series (e.g. 64 blocks of ~9.4k rows on a 603k
/// lockbox instead of 776 tiny blocks) and caps per-block scoring overhead.
pub const MAX_EVIDENCE_BLOCKS: usize = 64;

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
        None => {
            let root = n.isqrt();
            if root <= MAX_EVIDENCE_BLOCKS {
                root
            } else {
                n / MAX_EVIDENCE_BLOCKS
            }
        }
        Some(c) => {
            let pos = labelled_row_ts
                .iter()
                .zip(c)
                .filter(|(t, y)| after(t) && **y)
                .count();
            match n.isqrt().min(MAX_EVIDENCE_BLOCKS).min(pos.min(n - pos)) {
                0 => return Vec::new(),
                blocks => n / blocks,
            }
        }
    };
    let (mut starts, mut i) = (Vec::new(), 0);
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
            (
                ts[starts[b]],
                starts.get(b + 1).map_or(ts[n - 1] + 1, |&j| ts[j]),
            )
        })
        .collect()
}

pub fn lineage_cutoff_ms<C, P, I>(model: &str, mut cutoff: C, mut parents: P) -> Option<i64>
where
    C: FnMut(&str) -> Option<i64>,
    P: FnMut(&str) -> I,
    I: IntoIterator<Item = String>,
{
    let (mut seen, mut stack, mut best) = (Vec::new(), vec![model.to_string()], None);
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

const OPEN: &str = "choices the logger never made leave its sign open";

struct Bar {
    who: &'static str,
    blocks: usize,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

fn pseudo_values(blocks: &[&[ImportanceSums]], rmin: f64, rmax: f64) -> Option<[Vec<f64>; 2]> {
    let k = blocks.len() as f64;
    let (mut out, mut used) = ([vec![0.0; blocks.len()], vec![0.0; blocks.len()]], 0.0);
    for (f, t) in factor_totals(blocks.iter().copied())
        .into_iter()
        .enumerate()
    {
        if t.n == 0 {
            continue;
        }
        if t.sw <= 0.0 {
            if t.unsupported > 0 {
                used += 1.0;
                out[0].iter_mut().for_each(|x| *x += rmin);
                out[1].iter_mut().for_each(|x| *x += rmax);
            }
            continue;
        }
        used += 1.0;
        let dr = t.dm_sum.zip(t.sw_res);
        let (v, scale, u) = (t.swr / t.sw, t.sw / k, t.unsupported as f64 / t.n as f64);
        let n_scale = t.n as f64 / k;
        for (b, sums) in blocks.iter().enumerate() {
            let x = sums.get(f).cloned().unwrap_or_default();
            let p = match dr {
                Some((dm_tot, res_tot)) if t.n > 0 => {
                    let mu_dm = dm_tot / t.n as f64;
                    let mu_res = res_tot / t.sw;
                    let x_dm = x.dm_sum.unwrap_or(0.0);
                    let x_res = x.sw_res.unwrap_or(0.0);
                    mu_dm
                        + (x_dm - mu_dm * x.n as f64) / n_scale
                        + mu_res
                        + (x_res - mu_res * x.sw) / scale
                }
                _ => v + (x.swr - v * x.sw) / scale,
            };
            let bound = |r: f64| if u > 0.0 { (1.0 - u) * p + u * r } else { p };
            out[0][b] += bound(rmin);
            out[1][b] += bound(rmax);
        }
    }
    (used > 0.0).then(|| out.map(|v| v.into_iter().map(|x| x / used).collect()))
}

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

fn head_bars(eval: &JobEval, o: &OutcomeEval) -> (Result<Vec<Bar>, String>, bool) {
    let r = &o.origins;
    let shared = o.champion.is_some()
        || r.iter().any(|r| r.champion.is_some())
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
        pseudo_values(&r.iter().map(f).collect::<Vec<_>>(), lo, hi)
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

enum HeadVerdict {
    Win,
    Loss,
    Thin,
}

fn judge(bars: &[Bar]) -> (HeadVerdict, String) {
    let (mut proper, mut thin) = (Vec::new(), Vec::new());
    for b in bars {
        let (who, n) = (b.who, b.lower.len());
        let txt = |op: &str, p: OriginPosterior| {
            (
                p.mean,
                format!(
                    "E[Δ] {op}{:+.4} ± {:.4} vs {who} over {} origins",
                    p.mean, p.sd, p.origins
                ),
            )
        };
        match (origin_posterior(&b.lower), origin_posterior(&b.upper)) {
            (Some(l), Some(u)) if l == u => proper.push(txt("", l)),
            (Some(l), Some(u)) if 0.0 < l.mean && l.mean <= u.mean => proper.push(txt("≥ ", l)),
            (l, Some(u)) if u.mean <= 0.0 && l.is_none_or(|l| l.mean <= u.mean) => {
                proper.push(txt("≤ ", u))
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
    if matches!(v, HeadVerdict::Loss) {
        parts.extend(thin);
    } else {
        parts.splice(0..0, thin);
    }
    (v, parts.join(", "))
}

fn no_posterior(who: &str, blocks: usize, deltas: &[f64]) -> String {
    let (n, k) = (
        blocks.max(deltas.len()),
        deltas.iter().filter(|x| x.is_finite()).count(),
    );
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

#[must_use]
pub fn decide(eval: &JobEval) -> Decision {
    let (mut reasons, mut notes) = (Vec::new(), Vec::new());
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
                reasons.push(format!("{}: {why} is not > 0 on every bar{note}", o.name))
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

#[derive(Clone, Copy)]
enum Standing {
    Judged(f64),
    Bootstrap(f64),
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
