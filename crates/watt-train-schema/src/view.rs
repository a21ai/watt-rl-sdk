//! One computed project view: [`project_view`] folds a project model's ledger rows and its
//! current spec into a [`ProjectView`] (incumbents and live paths per head, the gate per run,
//! the Elo chain, the status summary and the planner's A/B input). Mission Control serves it,
//! the `watt-rl` CLI prints it and Grafana plots it; none of them recompute a part of it.
//!
//! Elo is one fold over the ledger's decisions ([`replay`]): a promoted row moves its head's
//! chain, every other judged row is placed against the line it was judged under, and a run's
//! rows share one decision. [`elo_history`] (the chain) and [`crate::timeline::elo_timeline`]
//! (the same fold on a time axis) are views of it; nothing re-derives the gate.
//!
//! Wire: [`ProjectView::to_json`] / [`ProjectView::from_json`] (strict, like every wire object
//! here); keys are the field names below, omitted when `None` or empty.

use std::collections::HashMap;

use crate::control::{
    run_key, AnnotationKind, CapabilityChain, CapabilityElo, Direction, EloAnnotation, EloHistory,
    EloPoint, LedgerKind, LedgerRow, Verdict,
};
use crate::field::wire_object;
use crate::spec::ProjectSpec;

wire_object! {
    /// A lockbox score vs the live decision path's on the same rows, from the latest judged
    /// row of a head under the current spec that has a live baseline.
    pub struct VsLive ("view.vs_live") {
        score: f64,
        live: f64,
        /// Unset since the posterior rule (`docs/FACTOR_DOWN.md` §2); kept for older readers.
        power: Option<String>,
    }
}

wire_object! {
    /// One head: its incumbent (the champion's live promotion) and its live decision path.
    pub struct HeadView ("view.head") {
        head: String,
        /// The live path's name: the spec's `OutcomeDef.live`, else the latest row's
        /// `live_baseline_name`. `None` = unnamed (renderers say "heuristic").
        live_name: Option<String>,
        /// The incumbent's generation, lockbox score and live baseline; `None` without one.
        generation: Option<u64>,
        score: Option<f64>,
        live_baseline: Option<f64>,
        /// Where the head's Elo chain stands.
        lockbox: Option<String>,
        chained_elo: Option<f64>,
        /// The serving champion vs live: the champion's score on that row (its own `score` on
        /// its promotion, else the row's `incumbent_score`). The planner gate ("Meta beats the
        /// heuristic") reads this.
        champion_vs_live: Option<VsLive>,
        /// The latest judged candidate (the row's own `score`) vs live: that run's readout.
        candidate_vs_live: Option<VsLive>,
    }
}

wire_object! {
    /// One head of a run's gate: what the ledger recorded for it ([`crate::spec::decide`]'s
    /// output as Mission Control wrote it) and where the Elo fold placed it.
    pub struct GateHead ("view.gate.head") {
        head: String,
        /// After corrections.
        verdict: Option<Verdict>,
        score: Option<f64>,
        /// The incumbent rescored on the same lockbox.
        champion: Option<f64>,
        live: Option<f64>,
        /// The row's live baseline name.
        live_name: Option<String>,
        lcb: Option<f64>,
        rows: Option<u64>,
        /// Act heads: the row's `ess` and `support` ([`LedgerRow::ess`], [`LedgerRow::support`]).
        ess: Option<f64>,
        support: Option<f64>,
        metric: Option<String>,
        power: Option<String>,
        reason: Option<String>,
        /// The row's chain-linked Elo ([`replay`]); `None` when not judged.
        chained_elo: Option<f64>,
    }
}

wire_object! {
    /// One run's gate ([`run_key`]: a job, or a packed job's candidate), heads in ledger order.
    pub struct RunGate ("view.gate") {
        run: String,
        run_id: Option<String>,
        job_id: Option<String>,
        candidate: Option<String>,
        seq: Option<u64>,
        generation: Option<u64>,
        ts_ms: i64,
        /// The spec the run was judged under.
        spec_version: Option<String>,
        heads: Vec<GateHead>,
    }
}

wire_object! {
    /// Meta vs the heuristic inside one sweep ([`LedgerRow::chooser`]): per sweep
    /// ([`ab_readout`]), the mean `head` lockbox score of Meta's picks minus the heuristic's,
    /// over the last [`AB_JOBS`] sweeps (by latest row) whose rows carry both choosers and a
    /// score; the mean of those paired differences and its 95% t-interval (`lo`/`hi` null with
    /// one sweep). `jobs` counts paired sweeps.
    pub struct AbReadout ("view.ab") {
        head: String,
        delta: f64,
        lo: f64,
        hi: f64,
        jobs: u64,
    }
}

wire_object! {
    /// Everything known about one project model from its ledger and current spec
    /// ([`project_view`]).
    pub struct ProjectView ("view") {
        project: String,
        model: String,
        /// The current spec's `version_id`; `None` without a spec.
        spec_version: Option<String>,
        /// The champion: the newest incumbent generation, `<Model> Gen N`, its arch.
        generation: u64,
        generation_name: String,
        arch: Option<String>,
        /// Project Elo: the chain's latest point.
        elo: Option<f64>,
        /// Experiment ledger rows (one per judged head per job, plus failed-job rows).
        experiments: u64,
        /// Distinct runs ([`run_key`]; a row with no id counts alone).
        runs: u64,
        /// Distinct live promotions: one per (generation, run).
        promoted: u64,
        /// The spec's heads in order, then every other head with ledger rows.
        heads: Vec<HeadView>,
        /// One per run, in ledger order.
        gates: Vec<RunGate>,
        history: EloHistory,
        /// The planner's A/B input on the spec's primary head (current-spec rows).
        ab: Option<AbReadout>,
    }
}

/// How many of the latest sweeps with both choosers [`AbReadout`] pairs.
pub const AB_JOBS: usize = 20;

/// `(project, model)`'s rows in append order.
fn of<'a>(project: &str, model: &str, rows: &'a [LedgerRow]) -> Vec<&'a LedgerRow> {
    rows.iter()
        .filter(|r| r.project == project && r.model == model)
        .collect()
}

/// Fold `(project, model)`'s `rows` (append order; other models' rows are ignored) and its
/// current `spec` into its [`ProjectView`]. Without a spec every row counts as current and
/// heads come from the ledger alone.
#[must_use]
pub fn project_view(
    project: &str,
    model: &str,
    rows: &[LedgerRow],
    spec: Option<&ProjectSpec>,
) -> ProjectView {
    let mine = of(project, model, rows);
    let ts: Vec<i64> = mine.iter().map(|r| r.ts_ms).collect();
    let Replay { history, dots } = replay(project, model, &mine, &ts);
    let inc = incumbents(project, model, rows);
    let generation = inc.iter().filter_map(|r| r.generation).max().unwrap_or(0);
    let current = spec.map(ProjectSpec::version_id);
    let in_spec = |r: &LedgerRow| {
        current
            .as_deref()
            .is_none_or(|v| r.spec_version.as_deref() == Some(v))
    };
    let experiments: Vec<&LedgerRow> = mine
        .iter()
        .copied()
        .filter(|r| r.kind == LedgerKind::Experiment)
        .collect();
    let mut names: Vec<&str> = spec
        .map(|s| {
            s.outcomes
                .iter()
                .map(|o| o.name.as_str())
                .chain(s.acts.iter().map(|a| a.name.as_str()))
                .collect()
        })
        .unwrap_or_default();
    for r in &experiments {
        if !names.contains(&r.capability.as_str()) {
            names.push(&r.capability);
        }
    }
    let heads = names
        .iter()
        .map(|&head| {
            let champion = inc.iter().find(|r| r.capability == head);
            let chain = history.chain(head);
            let live_name = spec
                .and_then(|s| s.outcomes.iter().find(|o| o.name == head))
                .and_then(|o| o.live.clone())
                .or_else(|| {
                    mine.iter()
                        .rev()
                        .filter(|r| r.capability == head && r.live_baseline_name.is_some())
                        .max_by_key(|r| r.ts_ms)
                        .and_then(|r| r.live_baseline_name.clone())
                });
            let vs_live = |pick: &dyn Fn(&LedgerRow) -> Option<f64>| {
                experiments
                    .iter()
                    .filter(|r| r.capability == head && in_spec(r))
                    .filter(|r| {
                        matches!(
                            r.verdict,
                            Some(Verdict::Promoted | Verdict::Rejected | Verdict::Held)
                        )
                    })
                    .filter_map(|r| Some((r, pick(r)?, r.live_baseline?)))
                    .max_by_key(|(r, ..)| r.ts_ms)
                    .map(|(_, score, live)| VsLive {
                        score,
                        live,
                        power: None,
                    })
            };
            // A corrected promotion is not the incumbent: it reports the score it was judged
            // against, like any other non-incumbent row.
            let champion_vs_live = vs_live(&|r| {
                let own = champion.is_some_and(|c| {
                    c.ts_ms == r.ts_ms
                        && c.experiment_seq == r.experiment_seq
                        && c.run_id == r.run_id
                });
                if own {
                    r.score
                } else {
                    r.incumbent_score
                }
            });
            let candidate_vs_live = vs_live(&|r| r.score);
            HeadView {
                head: head.to_string(),
                live_name,
                generation: champion.and_then(|r| r.generation),
                score: champion.and_then(|r| r.score),
                live_baseline: champion.and_then(|r| r.live_baseline),
                lockbox: chain.and_then(|c| c.lockbox.clone()),
                chained_elo: chain.map(|c| c.chained_elo),
                champion_vs_live,
                candidate_vs_live,
            }
        })
        .collect();
    let placed: HashMap<*const LedgerRow, &Dot<'_>> = dots
        .iter()
        .map(|d| (std::ptr::from_ref(d.row), d))
        .collect();
    let mut gates: Vec<RunGate> = Vec::new();
    for r in &experiments {
        let run = run_key(r);
        let dot = placed.get(&std::ptr::from_ref(*r));
        let head = GateHead {
            head: r.capability.clone(),
            verdict: dot.map(|d| d.verdict).or(r.verdict),
            score: r.score,
            champion: r.incumbent_score,
            live: r.live_baseline,
            live_name: r.live_baseline_name.clone(),
            lcb: r.lcb,
            rows: r.rows,
            ess: r.ess,
            support: r.support,
            metric: r.metric.clone(),
            power: None,
            reason: r.reason.clone(),
            chained_elo: dot.map(|d| d.chained_elo),
        };
        // A row with no run id is a run of its own.
        match gates.iter_mut().find(|g| !run.is_empty() && g.run == run) {
            Some(g) => g.heads.push(head),
            None => gates.push(RunGate {
                run,
                run_id: r.run_id.clone(),
                job_id: r.job_id.clone(),
                candidate: r.candidate.clone(),
                seq: r.experiment_seq,
                generation: r.generation,
                ts_ms: r.ts_ms,
                spec_version: r.spec_version.clone(),
                heads: vec![head],
            }),
        }
    }
    let demoted = demoted_keys(&mine);
    let mut promoted: Vec<(Option<u64>, String)> = experiments
        .iter()
        .filter(|r| is_live_promotion(r, &demoted))
        .map(|r| (r.generation, run_key(r)))
        .collect();
    promoted.sort_unstable();
    promoted.dedup();
    let ab = spec.and_then(|s| s.outcomes.first()).and_then(|o| {
        let current: Vec<&LedgerRow> = experiments.iter().copied().filter(|r| in_spec(r)).collect();
        ab_readout(&current, &o.name, AB_JOBS)
    });
    ProjectView {
        project: project.to_string(),
        model: model.to_string(),
        spec_version: current,
        generation,
        generation_name: format!("{model} Gen {generation}"),
        arch: inc
            .iter()
            .filter(|r| r.generation == Some(generation))
            .find_map(|r| r.arch.clone()),
        elo: history.latest().map(|p| p.elo),
        experiments: experiments.len() as u64,
        runs: gates.len() as u64,
        promoted: promoted.len() as u64,
        heads,
        gates,
        history,
        ab,
    }
}

impl ProjectView {
    /// The head named `head`.
    #[must_use]
    pub fn head(&self, head: &str) -> Option<&HeadView> {
        self.heads.iter().find(|h| h.head == head)
    }

    /// The first gate entry (ledger order) of run `seq` on `head`, with its run.
    #[must_use]
    pub fn gate(&self, seq: u64, head: &str) -> Option<(&RunGate, &GateHead)> {
        self.gates
            .iter()
            .filter(|g| g.seq == Some(seq))
            .find_map(|g| Some((g, g.heads.iter().find(|h| h.head == head)?)))
    }
}

/// [`AbReadout`] of `rows` on `head` (rows of other heads, kinds, or without a finite score or
/// a `meta`/`heuristic` chooser are skipped), over the last `last` sweeps. A sweep is its
/// [`LedgerRow::candidate_set`] (every job planned in one sweep carries the same set, and an
/// A/B sweep gives each pick its own `job_id`), else its `job_id`, else its `experiment_seq`.
/// `None` without a sweep carrying both choosers.
#[must_use]
pub fn ab_readout(rows: &[&LedgerRow], head: &str, last: usize) -> Option<AbReadout> {
    #[derive(PartialEq)]
    enum Sweep<'a> {
        Set(&'a str),
        Job(&'a str),
        Seq(u64),
    }
    // (sweep, latest ts, [meta sum, n], [heuristic sum, n]).
    let mut jobs: Vec<(Sweep, i64, [f64; 2], [f64; 2])> = Vec::new();
    for r in rows {
        if r.kind != LedgerKind::Experiment || r.capability != head {
            continue;
        }
        let Some(score) = r.score.filter(|x| x.is_finite()) else {
            continue;
        };
        let meta = match r.chooser.as_deref() {
            Some("meta") => true,
            Some("heuristic") => false,
            _ => continue,
        };
        let Some(job) = r
            .candidate_set
            .as_deref()
            .map(Sweep::Set)
            .or_else(|| r.job_id.as_deref().map(Sweep::Job))
            .or_else(|| r.experiment_seq.map(Sweep::Seq))
        else {
            continue;
        };
        let i = jobs.iter().position(|j| j.0 == job).unwrap_or_else(|| {
            jobs.push((job, r.ts_ms, [0.0; 2], [0.0; 2]));
            jobs.len() - 1
        });
        let j = &mut jobs[i];
        j.1 = j.1.max(r.ts_ms);
        let side = if meta { &mut j.2 } else { &mut j.3 };
        side[0] += score;
        side[1] += 1.0;
    }
    jobs.retain(|j| j.2[1] > 0.0 && j.3[1] > 0.0);
    jobs.sort_by_key(|j| std::cmp::Reverse(j.1));
    jobs.truncate(last);
    let diffs: Vec<f64> = jobs
        .iter()
        .map(|j| j.2[0] / j.2[1] - j.3[0] / j.3[1])
        .collect();
    let n = diffs.len();
    if n == 0 {
        return None;
    }
    let nf = n as f64;
    let delta = diffs.iter().sum::<f64>() / nf;
    let (lo, hi) = if n < 2 {
        (f64::NAN, f64::NAN)
    } else {
        let var = diffs.iter().map(|d| (d - delta).powi(2)).sum::<f64>() / (nf - 1.0);
        let half = t95(n - 1) * (var / nf).sqrt();
        (delta - half, delta + half)
    };
    Some(AbReadout {
        head: head.to_string(),
        delta,
        lo,
        hi,
        jobs: n as u64,
    })
}

/// The two-sided 95% Student-t critical value for `df` degrees of freedom (exact table to 30,
/// then the normal value plus its first-order correction).
fn t95(df: usize) -> f64 {
    const T: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
        2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042,
    ];
    match df {
        0 => f64::NAN,
        1..=30 => T[df - 1],
        _ => 1.96 + 2.4 / df as f64,
    }
}

// ---------------------------------------------------------------------------------------------
// The Elo fold
// ---------------------------------------------------------------------------------------------

/// One experiment row as [`replay`] placed it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Dot<'a> {
    pub row: &'a LedgerRow,
    pub ts_ms: i64,
    /// After corrections.
    pub verdict: Verdict,
    pub chained_elo: f64,
    /// A live promotion's chain lift: its capability's chained Elo after it minus before (`0`
    /// for the capability's first promotion and for every other row).
    pub lift: f64,
}

/// [`replay`]'s output.
pub(crate) struct Replay<'a> {
    pub history: EloHistory,
    pub dots: Vec<Dot<'a>>,
}

/// The one Elo fold over `(project, model)`'s rows `mine` (append order; `ts[i]` is row `i`'s
/// time, which only labels points): the chain ([`elo_history`]) and one [`Dot`] per experiment
/// row with a verdict that is a live promotion (on its head's chain) or carries a score.
///
/// A judged row that did not promote sits at the line it was judged under plus its lift over
/// the incumbent on the same lockbox (the incumbent rescored on that row, else the chain's
/// score), only on heads the chain has, never above the line unless promoted. The ledger's
/// decision is per run: a run's rows all sit at its worst judged head's lift.
///
/// A rollback row ([`LedgerKind::Rollback`], `generation` = the target) puts the chains back
/// where they stood when the newest generation at or below the target last served, and adds a
/// point for it at the rollback's time; a later rollback forward (a restore) puts back the
/// state the rollback left, so the line, the chains and every later dot follow the serving
/// generation. A rollback to the serving generation moves nothing.
pub(crate) fn replay<'a>(
    project: &str,
    model: &str,
    mine: &[&'a LedgerRow],
    ts: &[i64],
) -> Replay<'a> {
    let demoted = demoted_keys(mine);
    let corrected = |r: &LedgerRow| -> Option<Verdict> {
        mine.iter()
            .rfind(|c| {
                c.kind == LedgerKind::Correction
                    && c.capability == r.capability
                    && c.corrects_experiment_seq == r.experiment_seq
                    && c.corrects_run_id
                        .as_deref()
                        .is_none_or(|x| r.run_id.as_deref() == Some(x))
            })
            .and_then(|c| c.corrected_verdict)
    };
    let mut h = EloHistory {
        project: project.to_string(),
        model: model.to_string(),
        points: Vec::new(),
        annotations: Vec::new(),
        chains: Vec::new(),
    };
    let mut dots: Vec<Dot<'a>> = Vec::new();
    // (index into `dots`, lift over the incumbent when the head has a chain).
    let mut judged: Vec<(usize, Option<f64>)> = Vec::new();
    // (generation, ts_ms, arch) of the open group.
    let mut group: Option<(u64, i64, String)> = None;
    let mut offset = 0.0f64;
    // The serving generation, and the fold's state as each generation last served.
    let mut serving: Option<u64> = None;
    let mut served: Vec<Served> = Vec::new();
    for (&r, &t) in mine.iter().zip(ts) {
        match r.kind {
            LedgerKind::Rollback => {
                let (Some(to), Some(from)) = (r.generation, serving) else {
                    continue;
                };
                if to == from {
                    continue;
                }
                close_group(&mut h, group.take(), offset);
                keep_served(&mut served, from, &h, offset);
                let Some(s) = served
                    .iter()
                    .filter(|s| s.generation <= to)
                    .max_by_key(|s| s.generation)
                else {
                    continue;
                };
                h.chains.clone_from(&s.chains);
                offset = s.offset;
                serving = Some(s.generation);
                let arch = s.arch.clone();
                push_point(&mut h, s.generation, t, arch, offset);
            }
            LedgerKind::Rebaseline if r.head_set.is_some() => {
                // The previous generation's point first: its chains are what this drops.
                if group.as_ref().is_some_and(|g| Some(g.0) != r.generation) {
                    close_group(&mut h, group.take(), offset);
                }
                head_set_changed(&mut h, r, t, &mut offset);
            }
            LedgerKind::Rebaseline if r.applies_before_seq.is_none() => rebaseline(&mut h, r, t),
            LedgerKind::Experiment => {
                let Some(verdict) = corrected(r).or(r.verdict) else {
                    continue;
                };
                if is_live_promotion(r, &demoted) {
                    for b in mine.iter().filter(|b| {
                        b.kind == LedgerKind::Rebaseline
                            && b.capability == r.capability
                            && b.applies_before_seq.is_some()
                            && b.applies_before_seq == r.experiment_seq
                    }) {
                        // A backfill is annotated where the change happened, not when written.
                        rebaseline(&mut h, b, t);
                    }
                    let gen = r.generation.unwrap_or(0);
                    if group.as_ref().is_some_and(|g| g.0 != gen) {
                        close_group(&mut h, group.take(), offset);
                    }
                    if serving != Some(gen) {
                        if let Some(from) = serving {
                            keep_served(&mut served, from, &h, offset);
                        }
                        serving = Some(gen);
                    }
                    let g =
                        group.get_or_insert_with(|| (gen, t, r.arch.clone().unwrap_or_default()));
                    g.1 = g.1.max(t);
                    let before = h.chain(&r.capability).map(|c| c.chained_elo);
                    promote(&mut h, r, t, offset);
                    let chained_elo = h.chain(&r.capability).map_or(1000.0, |c| c.chained_elo);
                    dots.push(Dot {
                        row: r,
                        ts_ms: t,
                        verdict,
                        chained_elo,
                        lift: before.map_or(0.0, |b| chained_elo - b),
                    });
                } else if let Some(score) = r.score {
                    let line = chain_mean(&h).map_or(0.0, |m| m + offset);
                    let lift = h.chain(&r.capability).map(|c| {
                        let inc = r.incumbent_score.unwrap_or(c.incumbent_score);
                        let l = row_elo(score, r) - row_elo(inc, r);
                        if verdict == Verdict::Promoted {
                            l
                        } else {
                            l.min(0.0)
                        }
                    });
                    judged.push((dots.len(), lift));
                    dots.push(Dot {
                        row: r,
                        ts_ms: t,
                        verdict,
                        chained_elo: line + lift.unwrap_or(0.0),
                        lift: 0.0,
                    });
                }
            }
            _ => {}
        }
    }
    close_group(&mut h, group.take(), offset);
    let mut worst: HashMap<&str, f64> = HashMap::new();
    for (i, lift) in &judged {
        if let (Some(run), Some(l)) = (dots[*i].row.run_id.as_deref(), lift) {
            let w = worst.entry(run).or_insert(*l);
            *w = w.min(*l);
        }
    }
    for (i, l) in &judged {
        if let Some(w) = dots[*i]
            .row
            .run_id
            .as_deref()
            .and_then(|run| worst.get(run))
        {
            dots[*i].chained_elo += w - l.unwrap_or(0.0);
        }
    }
    Replay { history: h, dots }
}

// ---------------------------------------------------------------------------------------------
// Elo chain
// ---------------------------------------------------------------------------------------------

/// Standardized Intelligence Elo (`1000.0` = `baseline`).
///
/// - With a finite `ceiling`: `1000 + 200·log2(gap(baseline) / gap(score))`, so halving the
///   remaining gap to the ceiling adds 200.
/// - Without: `1000 + 200·log2(score/baseline)` (inverted for lower-is-better).
///
/// Clamped to `0..=4000`; non-finite inputs give `1000`.
#[must_use]
pub fn intelligence_elo(
    score: f64,
    baseline: f64,
    ceiling: Option<f64>,
    direction: Direction,
) -> f64 {
    const EPS: f64 = 1e-9;
    if !score.is_finite() || !baseline.is_finite() || (score - baseline).abs() <= 1e-12 {
        return 1000.0;
    }
    if let Some(ceil) = ceiling.filter(|c| c.is_finite()) {
        let (base_gap, score_gap) = match direction {
            Direction::HigherIsBetter => (ceil - baseline, ceil - score),
            Direction::LowerIsBetter => (baseline - ceil, score - ceil),
        };
        if base_gap > EPS {
            return (1000.0 + 200.0 * (base_gap / score_gap.max(EPS)).log2()).clamp(0.0, 4000.0);
        }
    }
    // (the better, the worse) of score and baseline when score is better.
    let (hi, lo) = match direction {
        Direction::HigherIsBetter => (score, baseline),
        Direction::LowerIsBetter => (baseline, score),
    };
    let steps = if baseline > EPS && score > EPS {
        (hi / lo).max(EPS).log2()
    } else {
        (hi - lo) / baseline.abs().max(1.0)
    };
    (1000.0 + 200.0 * steps).clamp(0.0, 4000.0)
}

pub(crate) fn row_elo(score: f64, anchor: &LedgerRow) -> f64 {
    intelligence_elo(
        score,
        anchor.baseline.unwrap_or(0.0),
        anchor.ceiling,
        anchor.direction.unwrap_or(Direction::HigherIsBetter),
    )
}

pub(crate) type DemotedKey = (String, u64, Option<String>);

/// Corrections in force: `(capability, seq, optional run_id)`.
pub(crate) fn demoted_keys(rows: &[&LedgerRow]) -> Vec<DemotedKey> {
    let mut demoted: Vec<DemotedKey> = Vec::new();
    for r in rows.iter().filter(|r| r.kind == LedgerKind::Correction) {
        let Some(seq) = r.corrects_experiment_seq else {
            continue;
        };
        let key = (r.capability.clone(), seq, r.corrects_run_id.clone());
        if r.corrected_verdict == Some(Verdict::Promoted) {
            demoted.retain(|d| *d != key);
        } else {
            demoted.push(key);
        }
    }
    demoted
}

pub(crate) fn is_live_promotion(r: &LedgerRow, demoted: &[DemotedKey]) -> bool {
    r.kind == LedgerKind::Experiment
        && r.verdict == Some(Verdict::Promoted)
        && r.score.is_some()
        && !demoted.iter().any(|(c, s, run)| {
            *c == r.capability
                && Some(*s) == r.experiment_seq
                && run
                    .as_deref()
                    .is_none_or(|x| r.run_id.as_deref() == Some(x))
        })
}

/// Experiment rows (any order) in time order (stable), each with whether it is a live
/// (uncorrected) promotion and the Elo it gained: for a live promotion its chain lift from the
/// fold over the rows in time order ([`replay`]: its capability's chained Elo after it minus before, from the scores, so a
/// row without an `intelligence_elo` stamp gains what its scores say), `0` for every other row
/// and a capability's first promotion. The one definition of a run's Elo gain: the planner's
/// `elo_delta` target (`meta::outcomes_from_rows`, `meta::ledger_runs`).
#[must_use]
pub fn promotion_lifts(rows: &[LedgerRow]) -> Vec<(&LedgerRow, bool, f64)> {
    // Time order (stable): a ledger listed newest first folds as it was appended.
    let mut all: Vec<&LedgerRow> = rows.iter().collect();
    all.sort_by_key(|r| r.ts_ms);
    let demoted = demoted_keys(&all);
    let mut lifts: HashMap<*const LedgerRow, f64> = HashMap::new();
    let mut models: Vec<(&str, &str)> = all
        .iter()
        .map(|r| (r.project.as_str(), r.model.as_str()))
        .collect();
    models.sort_unstable();
    models.dedup();
    for (project, model) in models {
        let mine: Vec<&LedgerRow> = all
            .iter()
            .copied()
            .filter(|r| r.project == project && r.model == model)
            .collect();
        let ts: Vec<i64> = mine.iter().map(|r| r.ts_ms).collect();
        for d in replay(project, model, &mine, &ts).dots {
            lifts.insert(std::ptr::from_ref(d.row), d.lift);
        }
    }
    all.into_iter()
        .filter(|r| r.kind == LedgerKind::Experiment)
        .map(|r| {
            let live = is_live_promotion(r, &demoted);
            let lift = if live {
                lifts.get(&std::ptr::from_ref(r)).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            (r, live, lift)
        })
        .collect()
}

/// Replay ledger rows (append order) into the chain-linked Elo history of `(project, model)`.
///
/// A capability's Elo at a new generation is its chained Elo plus `Elo(candidate) -
/// Elo(incumbent)`, both against the candidate row's anchor and on the same lockbox (a
/// rebaseline row re-scores the incumbent on a new lockbox without moving Elo). Project Elo is
/// the mean of the chains; a capability first promoted after the project has a line enters at
/// the current project level. Corrections demote promoted rows. Rows of other projects or
/// models are ignored.
///
/// Head-set changes ([`LedgerRow::head_set`] rebaseline rows): the capability's chain is
/// removed and an offset is re-solved so the project Elo does not move (project Elo = mean of
/// the chains + offset, offset `0` until a chain is removed); a later new chain enters at the
/// last point's Elo minus the offset, so neither a drop nor an add moves the project line.
#[must_use]
pub fn elo_history(project: &str, model: &str, rows: &[LedgerRow]) -> EloHistory {
    let mine = of(project, model, rows);
    let ts: Vec<i64> = mine.iter().map(|r| r.ts_ms).collect();
    replay(project, model, &mine, &ts).history
}

fn chain_mean(h: &EloHistory) -> Option<f64> {
    (!h.chains.is_empty())
        .then(|| h.chains.iter().map(|c| c.chained_elo).sum::<f64>() / h.chains.len() as f64)
}

/// A head-set change row: remove the capability's chain (annotated
/// [`AnnotationKind::CapabilityDropped`]) and re-solve `offset` so the project Elo stays put.
fn head_set_changed(h: &mut EloHistory, r: &LedgerRow, ts_ms: i64, offset: &mut f64) {
    let Some(i) = h.chains.iter().position(|c| c.capability == r.capability) else {
        return;
    };
    let before = chain_mean(h).map(|m| m + *offset);
    let st = h.chains.remove(i);
    *offset = match (before, chain_mean(h)) {
        (Some(b), Some(m)) => b - m,
        _ => 0.0,
    };
    h.annotations.push(EloAnnotation {
        capability: Some(st.capability),
        old_lockbox: st.lockbox,
        ..note(ts_ms, st.generation, AnnotationKind::CapabilityDropped)
    });
}

/// An annotation of `kind` with every optional field unset.
fn note(ts_ms: i64, generation: u64, kind: AnnotationKind) -> EloAnnotation {
    EloAnnotation {
        ts_ms,
        generation,
        kind,
        ..EloAnnotation::default()
    }
}

fn rebaseline(h: &mut EloHistory, r: &LedgerRow, ts_ms: i64) {
    let (Some(new), Some(score)) = (&r.new_lockbox, r.incumbent_score_new) else {
        return;
    };
    let Some(st) = h.chains.iter_mut().find(|c| c.capability == r.capability) else {
        return;
    };
    h.annotations.push(EloAnnotation {
        capability: Some(r.capability.clone()),
        old_lockbox: st.lockbox.clone().or_else(|| r.old_lockbox.clone()),
        new_lockbox: Some(new.clone()),
        linked: Some(true),
        ..note(ts_ms, st.generation, AnnotationKind::LockboxUpgraded)
    });
    st.incumbent_score = score;
    st.lockbox = Some(new.clone());
}

/// `offset`: the project Elo's offset over the chain mean (see [`elo_history`]).
fn promote(h: &mut EloHistory, r: &LedgerRow, ts_ms: i64, offset: f64) {
    let score = r.score.unwrap_or(0.0);
    let gen = r.generation.unwrap_or(0);
    let cand = row_elo(score, r);
    if let Some(st) = h.chains.iter_mut().find(|c| c.capability == r.capability) {
        if let (Some(old), Some(new)) = (&st.lockbox, &r.lockbox) {
            if old != new {
                h.annotations.push(EloAnnotation {
                    capability: Some(r.capability.clone()),
                    old_lockbox: Some(old.clone()),
                    new_lockbox: Some(new.clone()),
                    linked: Some(false),
                    ..note(ts_ms, gen, AnnotationKind::LockboxUpgraded)
                });
            }
        }
        // Lift on one lockbox: vs the incumbent rescored in this eval, else the chain's score
        // when the lockbox is unchanged; an unlinked lockbox change alone moves nothing. A
        // promotion never lowers a chain: a promoted head that scores below its incumbent
        // was not judged (a strict beat on every judged head promotes), so it adds no Elo.
        let same_lockbox = match (&st.lockbox, &r.lockbox) {
            (Some(old), Some(new)) => old == new,
            _ => true,
        };
        let lift = match r.incumbent_score {
            Some(inc) => cand - row_elo(inc, r),
            None if same_lockbox => cand - row_elo(st.incumbent_score, r),
            None => 0.0,
        };
        st.chained_elo += lift.max(0.0);
        st.incumbent_score = score;
        if r.lockbox.is_some() {
            st.lockbox.clone_from(&r.lockbox);
        }
        st.generation = gen;
        return;
    }
    let chained_elo = match h.points.last() {
        Some(p) => {
            h.annotations.push(EloAnnotation {
                capability: Some(r.capability.clone()),
                entry_elo: Some(p.elo),
                ..note(ts_ms, gen, AnnotationKind::CapabilityAdded)
            });
            // A new head enters at the project level and steps up by its strict lift over its
            // live baseline on the same lockbox (never down: a promotion never lowers a chain).
            let lift = r.live_baseline.map_or(0.0, |live| cand - row_elo(live, r));
            p.elo - offset + lift.max(0.0)
        }
        None => cand,
    };
    h.chains.push(CapabilityChain {
        capability: r.capability.clone(),
        chained_elo,
        incumbent_score: score,
        lockbox: r.lockbox.clone(),
        generation: gen,
    });
}

fn close_group(h: &mut EloHistory, group: Option<(u64, i64, String)>, offset: f64) {
    let Some((generation, ts_ms, arch)) = group else {
        return;
    };
    if h.chains.is_empty() {
        return;
    }
    if let Some(prev) = h.points.last() {
        if prev.arch != arch {
            h.annotations.push(EloAnnotation {
                from: Some(prev.arch.clone()),
                to: Some(arch.clone()),
                ..note(ts_ms, generation, AnnotationKind::ArchChanged)
            });
        }
    }
    push_point(h, generation, ts_ms, arch, offset);
}

/// A point at the chains' current mean plus `offset`.
fn push_point(h: &mut EloHistory, generation: u64, ts_ms: i64, arch: String, offset: f64) {
    let elo = chain_mean(h).unwrap_or(0.0) + offset;
    h.points.push(EloPoint {
        generation,
        ts_ms,
        display_name: format!("{} Gen {generation}", h.model),
        arch,
        elo,
        capabilities: h
            .chains
            .iter()
            .map(|c| CapabilityElo {
                capability: c.capability.clone(),
                elo: c.chained_elo,
            })
            .collect(),
    });
}

/// The fold's state as one generation last served ([`replay`]'s rollbacks).
struct Served {
    generation: u64,
    chains: Vec<CapabilityChain>,
    offset: f64,
    arch: String,
}

/// Keep the current state as `generation`'s (replacing an older one).
fn keep_served(served: &mut Vec<Served>, generation: u64, h: &EloHistory, offset: f64) {
    let s = Served {
        generation,
        chains: h.chains.clone(),
        offset,
        arch: h.points.last().map(|p| p.arch.clone()).unwrap_or_default(),
    };
    match served.iter_mut().find(|x| x.generation == generation) {
        Some(x) => *x = s,
        None => served.push(s),
    }
}

/// Current incumbent row per capability (latest non-demoted promotion by generation, then seq).
#[must_use]
pub fn incumbents<'a>(project: &str, model: &str, rows: &'a [LedgerRow]) -> Vec<&'a LedgerRow> {
    let mine = of(project, model, rows);
    let demoted = demoted_keys(&mine);
    let mut out: Vec<&LedgerRow> = Vec::new();
    for (i, r) in mine.iter().enumerate() {
        if r.kind == LedgerKind::Rollback {
            // Every capability goes back to its best live promotion at or below the target.
            let to = r.generation;
            out.clear();
            for p in mine[..i]
                .iter()
                .filter(|p| is_live_promotion(p, &demoted) && p.generation <= to)
            {
                take_newer(&mut out, p);
            }
        } else if is_live_promotion(r, &demoted) {
            take_newer(&mut out, r);
        }
    }
    out
}

fn take_newer<'a>(out: &mut Vec<&'a LedgerRow>, r: &'a LedgerRow) {
    let key = (r.generation, r.experiment_seq);
    match out.iter_mut().find(|o| o.capability == r.capability) {
        Some(o) if (o.generation, o.experiment_seq) <= key => *o = r,
        Some(_) => {}
        None => out.push(r),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exp(seq: u64, cap: &str, verdict: Verdict, score: Option<f64>, run: &str) -> LedgerRow {
        let mut r = LedgerRow::new(LedgerKind::Experiment, "acme", "Gen", cap);
        r.ts_ms = i64::try_from(seq).unwrap() * 100;
        r.experiment_seq = Some(seq);
        r.generation = Some(1);
        r.verdict = Some(verdict);
        r.score = score;
        r.baseline = Some(0.5);
        r.direction = Some(Direction::HigherIsBetter);
        r.run_id = Some(run.into());
        r.lockbox = Some("acme/turn@00000001".into());
        r
    }

    /// Promotions to Gen 6 (`spend` new at 6), a rescore and a lockbox upgrade under Gen 6,
    /// then a rollback to Gen 5 and a restore to Gen 6, rows shaped as Mission Control writes
    /// them (#77).
    #[test]
    fn rollback_follows_the_serving_generation_and_a_restore_changes_nothing_but_the_history() {
        let mut rows = Vec::new();
        for gen in 1..=6u64 {
            let mut r = exp(
                gen,
                "turn",
                Verdict::Promoted,
                Some(0.5 + 0.05 * gen as f64),
                "j",
            );
            r.run_id = Some(format!("j{gen}"));
            r.generation = Some(gen);
            r.live_baseline = Some(0.55);
            r.arch = Some(if gen < 6 { "mlp" } else { "moe" }.into());
            rows.push(r);
        }
        let mut spend = exp(6, "spend", Verdict::Promoted, Some(0.4), "j6");
        spend.generation = Some(6);
        spend.live_baseline = Some(0.3);
        rows.push(spend);
        let mut rescore = exp(7, "turn", Verdict::Rejected, Some(0.7), "j7");
        rescore.generation = Some(6);
        rescore.incumbent_score = Some(0.78);
        rescore.live_baseline = Some(0.6);
        rows.push(rescore);
        let mut up = LedgerRow::new(LedgerKind::Rebaseline, "acme", "Gen", "turn");
        up.ts_ms = 750;
        up.new_lockbox = Some("acme/turn@00000002".into());
        up.incumbent_score_new = Some(0.77);
        rows.push(up);
        let rollback = |to: u64, ts_ms: i64| {
            let mut r = LedgerRow::new(LedgerKind::Rollback, "acme", "Gen", "");
            r.ts_ms = ts_ms;
            r.generation = Some(to);
            r.reason = Some("operator test".into());
            r.validate().unwrap();
            r
        };
        let before = project_view("acme", "Gen", &rows, None);
        let gen5 = before
            .history
            .points
            .iter()
            .find(|p| p.generation == 5)
            .unwrap()
            .clone();
        let gen6 = before.history.latest().unwrap().clone();
        assert!(gen6.elo > gen5.elo, "{gen5:?} {gen6:?}");

        rows.push(rollback(5, 800));
        let during = project_view("acme", "Gen", &rows, None);
        assert_eq!(during.generation, 5);
        assert_eq!(during.elo, Some(gen5.elo), "the serving generation's Elo");
        let p = during.history.latest().unwrap();
        assert_eq!((p.generation, p.ts_ms, p.arch.as_str()), (5, 800, "mlp"));
        assert_eq!(p.capabilities, gen5.capabilities);
        let turn5 = gen5
            .capabilities
            .iter()
            .find(|c| c.capability == "turn")
            .unwrap();
        assert_eq!(during.head("turn").unwrap().chained_elo, Some(turn5.elo));
        assert_eq!(during.head("turn").unwrap().generation, Some(5));
        assert_eq!(
            during.head("spend").unwrap().chained_elo,
            None,
            "no chain at Gen 5"
        );
        assert_eq!(during.head("spend").unwrap().generation, None);

        rows.push(rollback(6, 900));
        let mut after = project_view("acme", "Gen", &rows, None);
        let added: Vec<(u64, i64, f64)> = after.history.points[before.history.points.len()..]
            .iter()
            .map(|p| (p.generation, p.ts_ms, p.elo))
            .collect();
        assert_eq!(added, [(5, 800, gen5.elo), (6, 900, gen6.elo)]);
        after.history.points.truncate(before.history.points.len());
        assert_eq!(after, before, "the restore is the view before the rollback");
        assert_eq!(
            after.head("turn").unwrap().lockbox.as_deref(),
            Some("acme/turn@00000002")
        );
        // A rollback to the serving generation moves nothing.
        rows.push(rollback(6, 1000));
        assert_eq!(
            project_view("acme", "Gen", &rows, None)
                .history
                .points
                .len(),
            added.len() + before.history.points.len()
        );
    }

    #[test]
    fn the_view_folds_incumbents_gates_and_counts_from_the_ledger() {
        let mut shared = exp(2, "turn", Verdict::Rejected, Some(0.6), "j2");
        shared.incumbent_score = Some(0.8);
        shared.live_baseline = Some(0.55);
        shared.live_baseline_name = Some("rules".into());
        let mut corrected = exp(3, "turn", Verdict::Promoted, Some(0.9), "j3");
        corrected.generation = Some(2);
        let mut c = LedgerRow::new(LedgerKind::Correction, "acme", "Gen", "turn");
        c.corrects_experiment_seq = Some(3);
        c.corrected_verdict = Some(Verdict::Rejected);
        c.reason = Some("leak".into());
        let mut failed = exp(4, "turn", Verdict::Failed, None, "job-j4");
        failed.job_id = Some("j4".into());
        let rows = vec![
            exp(1, "turn", Verdict::Promoted, Some(0.8), "j1"),
            shared,
            exp(2, "spend", Verdict::Rejected, Some(0.1), "j2"),
            corrected,
            c,
            failed,
        ];
        let v = project_view("acme", "Gen", &rows, None);
        assert_eq!((v.generation, v.generation_name.as_str()), (1, "Gen Gen 1"));
        assert_eq!((v.experiments, v.runs, v.promoted), (5, 4, 1));
        assert_eq!(
            v.elo,
            elo_history("acme", "Gen", &rows).latest().map(|p| p.elo)
        );
        // Heads in ledger order; the corrected promotion is not the incumbent.
        let turn = v.head("turn").unwrap();
        assert_eq!((turn.generation, turn.score), (Some(1), Some(0.8)));
        assert_eq!(turn.live_name.as_deref(), Some("rules"));
        let cand = turn.candidate_vs_live.as_ref().unwrap();
        assert_eq!(
            (cand.score, cand.live),
            (0.6, 0.55),
            "the rejected run's own readout"
        );
        let vs = turn.champion_vs_live.as_ref().unwrap();
        assert_eq!(
            (vs.score, vs.live),
            (0.8, 0.55),
            "the champion (0.8) vs live, not the rejected 0.6"
        );
        assert_eq!(v.head("spend").unwrap().chained_elo, None);
        // One gate per run; a packed run's heads together; the correction applies.
        let runs: Vec<&str> = v.gates.iter().map(|g| g.run.as_str()).collect();
        assert_eq!(runs, ["j1", "j2", "j3", "j4"]);
        let (g, h) = v.gate(2, "spend").unwrap();
        assert_eq!((g.heads.len(), h.verdict), (2, Some(Verdict::Rejected)));
        // The run sits at its worst judged head, never above the line (#46).
        let line = v.history.points[0].elo;
        let lift = row_elo(0.6, &rows[1]) - row_elo(0.8, &rows[1]);
        for h in &g.heads {
            assert!(
                (h.chained_elo.unwrap() - (line + lift)).abs() < 1e-9,
                "{h:?}"
            );
        }
        assert_eq!(
            v.gate(3, "turn").unwrap().1.verdict,
            Some(Verdict::Rejected)
        );
        assert_eq!(
            v.gate(4, "turn").unwrap().1.chained_elo,
            None,
            "failed: not judged"
        );
        assert_eq!(ProjectView::from_json(&v.to_json()).unwrap(), v);
    }

    #[test]
    fn spec_heads_come_first_and_only_current_spec_rows_count_as_current() {
        let spec_json = r#"{"schema":1,"project":"acme","model":"Gen","events":{"kinds":[],"fields":[],"obs_dim":0,"emb_dim":0,"schema_hash":""},"outcomes":[{"name":"spend","query":"occurs(A).until(B).at(C)","live":"budget"}],"acts":[],"ranks":[]}"#;
        let spec = ProjectSpec::from_json(spec_json).unwrap();
        let mut r = exp(1, "turn", Verdict::Rejected, Some(0.7), "j1");
        r.live_baseline = Some(0.6);
        r.incumbent_score = Some(0.65);
        r.chooser = Some("meta".into());
        let v = project_view("acme", "Gen", &[r.clone()], Some(&spec));
        let heads: Vec<&str> = v.heads.iter().map(|h| h.head.as_str()).collect();
        assert_eq!(heads, ["spend", "turn"]);
        assert_eq!(v.heads[0].live_name.as_deref(), Some("budget"));
        assert_eq!(v.spec_version, Some(spec.version_id()));
        assert!(
            v.heads[1].champion_vs_live.is_none(),
            "a row of another spec is history"
        );
        r.spec_version = Some(spec.version_id());
        let v = project_view("acme", "Gen", &[r], Some(&spec));
        assert!(v.heads[1].champion_vs_live.is_some());
        assert_eq!(v.ab, None, "no job with both choosers");
    }

    /// The row shape Mission Control writes for an A/B sweep: every pick is its own job
    /// (`<sweep ms><k>` job ids, no `candidate`), all carrying the sweep's `candidate_set`;
    /// failed picks have no chooser or score. Scores are a real sweep's primary head.
    #[test]
    fn ab_readout_pairs_the_choosers_of_one_sweep_across_its_jobs() {
        let pick = |seq: u64, job: &str, set: &str, chooser: Option<&str>, score: Option<f64>| {
            let mut r = exp(seq, "beats", Verdict::Rejected, score, job);
            r.job_id = Some(job.into());
            r.candidate_set = Some(set.into());
            r.chooser = chooser.map(String::from);
            r
        };
        let a = r#"[{"name":"m-c3","selected":true}]"#;
        let b = r#"[{"name":"m-c4","selected":true}]"#;
        let mut rows = vec![pick(642, "1001", a, None, None)];
        for (i, x) in [0.3178, 0.6740, 0.0294, 0.3325, 0.6148]
            .into_iter()
            .enumerate()
        {
            rows.push(pick(
                645 + i as u64,
                &format!("100{}", i + 2),
                a,
                Some("meta"),
                Some(x),
            ));
        }
        rows.push(pick(650, "1009", a, Some("heuristic"), Some(0.4183)));
        rows.push(pick(651, "1010", a, Some("heuristic"), Some(0.1895)));
        let refs: Vec<&LedgerRow> = rows.iter().collect();
        let one = ab_readout(&refs, "beats", AB_JOBS).expect("one sweep, both choosers");
        let want = (0.3178 + 0.6740 + 0.0294 + 0.3325 + 0.6148) / 5.0 - (0.4183 + 0.1895) / 2.0;
        assert_eq!(one.jobs, 1);
        assert!((one.delta - want).abs() < 1e-12, "{one:?}");
        assert!(one.lo.is_nan() && one.hi.is_nan(), "one sweep: no interval");
        // A second sweep, same job-id shape: two paired sweeps and a 95% t-interval.
        rows.push(pick(700, "2001", b, Some("meta"), Some(0.6)));
        rows.push(pick(701, "2002", b, Some("heuristic"), Some(0.5)));
        let refs: Vec<&LedgerRow> = rows.iter().collect();
        let two = ab_readout(&refs, "beats", AB_JOBS).unwrap();
        assert_eq!(two.jobs, 2);
        let (d1, d2) = (want, 0.1);
        let mean = f64::midpoint(d1, d2);
        let half = 12.706 * ((d1 - mean).powi(2) + (d2 - mean).powi(2)).sqrt() / 2.0_f64.sqrt();
        assert!((two.delta - mean).abs() < 1e-12, "{two:?}");
        assert!((two.lo - (mean - half)).abs() < 1e-9 && (two.hi - (mean + half)).abs() < 1e-9);
    }

    #[test]
    fn vs_live_is_the_champions_score_and_act_heads_are_listed() {
        let spec_json = r#"{"schema":1,"project":"acme","model":"Gen","events":{"kinds":[],"fields":[],"obs_dim":0,"emb_dim":0,"schema_hash":""},"outcomes":[],"acts":[{"name":"pick","kind":"K","field":"f","choices":["a","b"]}],"ranks":[]}"#;
        let spec = ProjectSpec::from_json(spec_json);
        let mut champ = exp(1, "pick", Verdict::Promoted, Some(0.8), "j1");
        champ.live_baseline = Some(0.5);
        let mut lost = exp(2, "pick", Verdict::Rejected, Some(0.3), "j2");
        lost.live_baseline = Some(0.55);
        lost.incumbent_score = Some(0.8);
        let only_champ = project_view("acme", "Gen", &[champ.clone()], None);
        let vs = only_champ
            .head("pick")
            .unwrap()
            .champion_vs_live
            .as_ref()
            .unwrap();
        assert_eq!((vs.score, vs.live), (0.8, 0.5), "its own promotion");
        let v = project_view("acme", "Gen", &[champ, lost], None);
        let pick = v.head("pick").unwrap();
        let vs = pick.champion_vs_live.as_ref().unwrap();
        assert_eq!(
            (vs.score, vs.live),
            (0.8, 0.55),
            "a losing candidate's row reports the champion, not the candidate"
        );
        let cand = pick.candidate_vs_live.as_ref().unwrap();
        assert_eq!(
            (cand.score, cand.live),
            (0.3, 0.55),
            "the candidate's own readout"
        );
        if let Ok(spec) = spec {
            let v = project_view("acme", "Gen", &[], Some(&spec));
            assert!(v.head("pick").is_some(), "act heads of the spec are listed");
        }
    }
}
