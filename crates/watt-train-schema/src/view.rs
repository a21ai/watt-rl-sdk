//! Computed project view: folds a model's ledger rows and current spec into a [`ProjectView`].

use std::collections::HashMap;

use crate::control::{
    run_key, AnnotationKind, CapabilityChain, CapabilityElo, Direction, EloAnnotation, EloHistory,
    EloPoint, LedgerKind, LedgerRow, Verdict,
};
use crate::field::wire_object;
use crate::spec::ProjectSpec;

wire_object! {
    pub struct VsLive ("view.vs_live") {
        score: f64,
        live: f64,
    }
}

wire_object! {
    pub struct HeadView ("view.head") {
        head: String,
        live_name: Option<String>,
        generation: Option<u64>,
        score: Option<f64>,
        live_baseline: Option<f64>,
        lockbox: Option<String>,
        chained_elo: Option<f64>,
        champion_vs_live: Option<VsLive>,
        candidate_vs_live: Option<VsLive>,
    }
}

wire_object! {
    pub struct GateHead ("view.gate.head") {
        head: String,
        verdict: Option<Verdict>,
        score: Option<f64>,
        champion: Option<f64>,
        live: Option<f64>,
        live_name: Option<String>,
        rows: Option<u64>,
        ess: Option<f64>,
        support: Option<f64>,
        metric: Option<String>,
        reason: Option<String>,
        chained_elo: Option<f64>,
    }
}

wire_object! {
    pub struct RunGate ("view.gate") {
        run: String,
        run_id: Option<String>,
        job_id: Option<String>,
        candidate: Option<String>,
        seq: Option<u64>,
        generation: Option<u64>,
        ts_ms: i64,
        spec_version: Option<String>,
        heads: Vec<GateHead>,
    }
}

wire_object! {
    pub struct AbReadout ("view.ab") {
        head: String,
        delta: f64,
        lo: f64,
        hi: f64,
        jobs: u64,
    }
}

wire_object! {
    pub struct ProjectView ("view") {
        project: String,
        model: String,
        spec_version: Option<String>,
        generation: u64,
        generation_name: String,
        arch: Option<String>,
        elo: Option<f64>,
        experiments: u64,
        runs: u64,
        promoted: u64,
        heads: Vec<HeadView>,
        gates: Vec<RunGate>,
        history: EloHistory,
        ab: Option<AbReadout>,
    }
}

pub const AB_JOBS: usize = 20;

fn of<'a>(project: &str, model: &str, rows: &'a [LedgerRow]) -> Vec<&'a LedgerRow> {
    rows.iter()
        .filter(|r| r.project == project && r.model == model)
        .collect()
}

#[must_use]
pub fn project_view(
    project: &str,
    model: &str,
    rows: &[LedgerRow],
    spec: Option<&ProjectSpec>,
) -> ProjectView {
    let mine = of(project, model, rows);
    let Replay {
        history,
        dots,
        incumbents: inc,
        live_promotions,
    } = replay(project, model, &mine);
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
                    .filter(|r| {
                        r.capability == head
                            && in_spec(r)
                            && matches!(
                                r.verdict,
                                Some(Verdict::Promoted | Verdict::Rejected | Verdict::Held)
                            )
                    })
                    .filter_map(|r| Some((r.ts_ms, pick(r)?, r.live_baseline?)))
                    .max_by_key(|(t, ..)| *t)
                    .map(|(_, score, live)| VsLive { score, live })
            };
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
            HeadView {
                head: head.to_string(),
                live_name,
                generation: champion.and_then(|r| r.generation),
                score: champion.and_then(|r| r.score),
                live_baseline: champion.and_then(|r| r.live_baseline),
                lockbox: chain.and_then(|c| c.lockbox.clone()),
                chained_elo: chain.map(|c| c.chained_elo),
                champion_vs_live,
                candidate_vs_live: vs_live(&|r| r.score),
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
            rows: r.rows,
            ess: r.ess,
            support: r.support,
            metric: r.metric.clone(),
            reason: r.reason.clone(),
            chained_elo: dot.map(|d| d.chained_elo),
        };
        if let Some(g) = gates.iter_mut().find(|g| !run.is_empty() && g.run == run) {
            g.heads.push(head);
        } else {
            gates.push(RunGate {
                run,
                run_id: r.run_id.clone(),
                job_id: r.job_id.clone(),
                candidate: r.candidate.clone(),
                seq: r.experiment_seq,
                generation: r.generation,
                ts_ms: r.ts_ms,
                spec_version: r.spec_version.clone(),
                heads: vec![head],
            });
        }
    }
    let mut promoted: Vec<_> = live_promotions
        .iter()
        .map(|r| (r.generation, run_key(r)))
        .collect();
    promoted.sort_unstable();
    promoted.dedup();
    let ab = spec.and_then(|s| s.outcomes.first()).and_then(|o| {
        let cur: Vec<&LedgerRow> = experiments.iter().copied().filter(|r| in_spec(r)).collect();
        ab_readout(&cur, &o.name, AB_JOBS)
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
    #[must_use]
    pub fn head(&self, head: &str) -> Option<&HeadView> {
        self.heads.iter().find(|h| h.head == head)
    }

    #[must_use]
    pub fn gate(&self, seq: u64, head: &str) -> Option<(&RunGate, &GateHead)> {
        self.gates
            .iter()
            .filter(|g| g.seq == Some(seq))
            .find_map(|g| Some((g, g.heads.iter().find(|h| h.head == head)?)))
    }
}

#[must_use]
pub fn ab_readout(rows: &[&LedgerRow], head: &str, last: usize) -> Option<AbReadout> {
    #[derive(PartialEq)]
    enum Sweep<'a> {
        Set(&'a str),
        Job(&'a str),
        Seq(u64),
    }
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
        jobs[i].1 = jobs[i].1.max(r.ts_ms);
        let side = if meta { &mut jobs[i].2 } else { &mut jobs[i].3 };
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

#[derive(Debug, Clone, Copy)]
struct Dot<'a> {
    row: &'a LedgerRow,
    verdict: Verdict,
    chained_elo: f64,
    lift: f64,
}

struct Replay<'a> {
    history: EloHistory,
    dots: Vec<Dot<'a>>,
    incumbents: Vec<&'a LedgerRow>,
    live_promotions: Vec<&'a LedgerRow>,
}

fn replay<'a>(project: &str, model: &str, mine: &[&'a LedgerRow]) -> Replay<'a> {
    let demoted = demoted_keys(mine);
    let corrected = |r: &LedgerRow| {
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
    let (mut dots, mut incumbents, mut live_promotions) =
        (Vec::new(), Vec::new(), Vec::<&'a LedgerRow>::new());
    let mut judged: Vec<(usize, Option<f64>)> = Vec::new();
    let mut group: Option<(u64, i64, String)> = None;
    let (mut offset, mut serving, mut served) = (0.0f64, None::<u64>, Vec::<Served>::new());
    for &r in mine {
        let t = r.ts_ms;
        match r.kind {
            LedgerKind::Rollback => {
                incumbents.clear();
                for &p in live_promotions
                    .iter()
                    .filter(|p| p.generation <= r.generation)
                {
                    take_newer(&mut incumbents, p);
                }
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
                push_point(&mut h, s.generation, t, s.arch.clone(), offset);
            }
            LedgerKind::Rebaseline if r.head_set.is_some() => {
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
                    live_promotions.push(r);
                    take_newer(&mut incumbents, r);
                    for b in mine.iter().filter(|b| {
                        b.kind == LedgerKind::Rebaseline
                            && b.capability == r.capability
                            && b.applies_before_seq.is_some()
                            && b.applies_before_seq == r.experiment_seq
                    }) {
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
                        verdict,
                        chained_elo,
                        lift: before.map_or(0.0, |b| chained_elo - b),
                    });
                } else if let Some(score) = r.score {
                    let line = chain_mean(&h).map_or(0.0, |m| m + offset);
                    let lift = h.chain(&r.capability).map(|c| {
                        let l = row_elo(score, r)
                            - row_elo(r.incumbent_score.unwrap_or(c.incumbent_score), r);
                        if verdict == Verdict::Promoted {
                            l
                        } else {
                            l.min(0.0)
                        }
                    });
                    judged.push((dots.len(), lift));
                    dots.push(Dot {
                        row: r,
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
            worst
                .entry(run)
                .and_modify(|w| *w = w.min(*l))
                .or_insert(*l);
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
    Replay {
        history: h,
        dots,
        incumbents,
        live_promotions,
    }
}

/// Standardized Intelligence Elo (`1000.0` = `baseline`), clamped to `0..=4000`.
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

type DemotedKey = (String, u64, Option<String>);

fn demoted_keys(rows: &[&LedgerRow]) -> Vec<DemotedKey> {
    let mut demoted = Vec::new();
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

fn is_live_promotion(r: &LedgerRow, demoted: &[DemotedKey]) -> bool {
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

#[must_use]
pub fn promotion_lifts(rows: &[LedgerRow]) -> Vec<(&LedgerRow, bool, f64)> {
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
        for d in replay(project, model, &mine).dots {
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

#[must_use]
pub fn elo_history(project: &str, model: &str, rows: &[LedgerRow]) -> EloHistory {
    replay(project, model, &of(project, model, rows)).history
}

fn chain_mean(h: &EloHistory) -> Option<f64> {
    (!h.chains.is_empty())
        .then(|| h.chains.iter().map(|c| c.chained_elo).sum::<f64>() / h.chains.len() as f64)
}

fn head_set_changed(h: &mut EloHistory, r: &LedgerRow, ts_ms: i64, offset: &mut f64) {
    let Some(i) = h.chains.iter().position(|c| c.capability == r.capability) else {
        return;
    };
    let before = chain_mean(h).map(|m| m + *offset);
    let st = h.chains.remove(i);
    *offset = before.zip(chain_mean(h)).map_or(0.0, |(b, m)| b - m);
    h.annotations.push(EloAnnotation {
        capability: Some(st.capability),
        old_lockbox: st.lockbox,
        ..note(ts_ms, st.generation, AnnotationKind::CapabilityDropped)
    });
}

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

fn promote(h: &mut EloHistory, r: &LedgerRow, ts_ms: i64, offset: f64) {
    let (score, gen) = (r.score.unwrap_or(0.0), r.generation.unwrap_or(0));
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
        let same_lockbox = st
            .lockbox
            .as_ref()
            .zip(r.lockbox.as_ref())
            .is_none_or(|(a, b)| a == b);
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
    if let Some(prev) = h.points.last().filter(|p| p.arch != arch) {
        h.annotations.push(EloAnnotation {
            from: Some(prev.arch.clone()),
            to: Some(arch.clone()),
            ..note(ts_ms, generation, AnnotationKind::ArchChanged)
        });
    }
    push_point(h, generation, ts_ms, arch, offset);
}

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

struct Served {
    generation: u64,
    chains: Vec<CapabilityChain>,
    offset: f64,
    arch: String,
}

fn keep_served(served: &mut Vec<Served>, generation: u64, h: &EloHistory, offset: f64) {
    let s = Served {
        generation,
        chains: h.chains.clone(),
        offset,
        arch: h.points.last().map(|p| p.arch.clone()).unwrap_or_default(),
    };
    if let Some(x) = served.iter_mut().find(|x| x.generation == generation) {
        *x = s;
    } else {
        served.push(s);
    }
}

#[must_use]
pub fn incumbents<'a>(project: &str, model: &str, rows: &'a [LedgerRow]) -> Vec<&'a LedgerRow> {
    replay(project, model, &of(project, model, rows)).incumbents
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
