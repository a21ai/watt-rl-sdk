//! Elo on a time axis (`control::elo_timeline`): every experiment as a dot at its
//! chain-linked Elo, the champion line as steps, lockbox upgrades as markers. Same replay as
//! [`crate::control::elo_history`], so promoted dots sit exactly on the line.

use crate::control::{
    chain_mean, close_group, demoted_keys, head_set_changed, is_live_promotion, promote,
    rebaseline, row_elo, AnnotationKind, EloHistory, LedgerKind, LedgerRow, Verdict,
};
use crate::field::wire_object;

wire_object! {
    /// One experiment row placed on the timeline.
    pub struct TimelineExperiment ("timeline.experiment") {
        ts_ms: i64,
        /// The row's generation (the new one for promotions, else the incumbent's).
        generation: u64,
        /// After corrections.
        verdict: Verdict,
        run_id: Option<String>,
        capability: String,
        /// Chain-linked: the incumbent's chained Elo + `Elo(score) - Elo(incumbent score)` on
        /// the same anchor; equals the chain for promotions.
        chained_elo: f64,
    }
}

wire_object! {
    /// A corner of the champion step line (two per generation).
    pub struct ChampionStep ("timeline.step") {
        generation: u64,
        ts_ms: i64,
        chained_elo: f64,
    }
}

wire_object! {
    pub struct LockboxUpgrade ("timeline.lockbox") {
        capability: String,
        from: Option<String>,
        to: String,
        ts_ms: i64,
        generation: u64,
    }
}

wire_object! {
    /// [`elo_timeline`] output.
    pub struct EloTimeline ("timeline") {
        experiments: Vec<TimelineExperiment>,
        champion_steps: Vec<ChampionStep>,
        lockbox_upgrades: Vec<LockboxUpgrade>,
    }
}

const DAY_MS: i64 = 86_400_000;

/// Effective timestamps: rows at or before `backfill_until_ms` (no real run time) get one day
/// per generation, ending at `backfill_until_ms`, spread in ledger order inside their day.
fn effective_ts(rows: &[&LedgerRow], backfill_until_ms: Option<i64>) -> Vec<i64> {
    let mut ts: Vec<i64> = rows.iter().map(|r| r.ts_ms).collect();
    let Some(until) = backfill_until_ms else {
        return ts;
    };
    let mut gens: Vec<u64> = rows
        .iter()
        .filter(|r| r.ts_ms <= until)
        .map(|r| r.generation.unwrap_or(0))
        .collect();
    gens.sort_unstable();
    gens.dedup();
    let k = gens.len() as i64;
    for (j, g) in gens.iter().enumerate() {
        let day_start = until - (k - j as i64) * DAY_MS;
        let members: Vec<usize> = rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.ts_ms <= until && r.generation.unwrap_or(0) == *g)
            .map(|(i, _)| i)
            .collect();
        let n = members.len() as i64;
        for (idx, &i) in members.iter().enumerate() {
            ts[i] = day_start + (idx as i64 + 1) * DAY_MS / (n + 1);
        }
    }
    ts
}

/// The timeline of `(project, model)`; `now_ms` ends the last champion step.
#[must_use]
pub fn elo_timeline(
    project: &str,
    model: &str,
    rows: &[LedgerRow],
    backfill_until_ms: Option<i64>,
    now_ms: i64,
) -> EloTimeline {
    let mine: Vec<&LedgerRow> = rows
        .iter()
        .filter(|r| r.project == project && r.model == model)
        .collect();
    let ts = effective_ts(&mine, backfill_until_ms);
    let demoted = demoted_keys(&mine);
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
    let mut experiments = Vec::new();
    // (index into `experiments`, lift over the champion when the head has a champion score).
    let mut judged: Vec<(usize, Option<f64>)> = Vec::new();
    let mut group: Option<(u64, i64, String)> = None;
    let mut offset = 0.0f64;
    for (r, &t) in mine.iter().zip(&ts) {
        let mut row = (*r).clone();
        row.ts_ms = t;
        match row.kind {
            LedgerKind::Rebaseline if row.head_set.is_some() => {
                // The previous generation's point first: its chains are what this drops.
                if group.as_ref().is_some_and(|g| Some(g.0) != row.generation) {
                    close_group(&mut h, group.take(), offset);
                }
                head_set_changed(&mut h, &row, t, &mut offset);
            }
            LedgerKind::Rebaseline if row.applies_before_seq.is_none() => {
                rebaseline(&mut h, &row, t);
            }
            LedgerKind::Experiment => {
                let Some(verdict) = corrected(&row).or(row.verdict) else {
                    continue;
                };
                if is_live_promotion(&row, &demoted) {
                    for (b, &bt) in mine.iter().zip(&ts) {
                        if b.kind == LedgerKind::Rebaseline
                            && b.capability == row.capability
                            && b.applies_before_seq.is_some()
                            && b.applies_before_seq == row.experiment_seq
                        {
                            let mut b = (*b).clone();
                            b.ts_ms = bt;
                            rebaseline(&mut h, &b, t);
                        }
                    }
                    let gen = row.generation.unwrap_or(0);
                    if group.as_ref().is_some_and(|g| g.0 != gen) {
                        close_group(&mut h, group.take(), offset);
                    }
                    let g =
                        group.get_or_insert_with(|| (gen, t, row.arch.clone().unwrap_or_default()));
                    g.1 = g.1.max(t);
                    promote(&mut h, &row, offset);
                    let elo = h
                        .chains
                        .iter()
                        .find(|c| c.capability == row.capability)
                        .map_or(1000.0, |c| c.chained_elo);
                    experiments.push(TimelineExperiment {
                        ts_ms: t,
                        generation: gen,
                        verdict,
                        run_id: row.run_id.clone(),
                        capability: row.capability.clone(),
                        chained_elo: elo,
                    });
                } else if let Some(score) = row.score {
                    // Follows the gate: the lift over the champion on the same lockbox (its
                    // rescored score on this row, else the chain's), only on heads the
                    // champion has; a head without a champion score (judged vs live only)
                    // adds nothing. Not promoted ⇒ never above the champion line. A job's
                    // rows then share its worst judged head's lift (below).
                    let line = chain_mean(&h).map_or(0.0, |m| m + offset);
                    let lift = h
                        .chains
                        .iter()
                        .find(|c| c.capability == row.capability)
                        .map(|c| {
                            let inc = row.incumbent_score.unwrap_or(c.incumbent_score);
                            row_elo(score, &row) - row_elo(inc, &row)
                        });
                    let lift = lift.map(|l| {
                        if verdict == Verdict::Promoted {
                            l
                        } else {
                            l.min(0.0)
                        }
                    });
                    judged.push((experiments.len(), lift));
                    let chained_elo = line + lift.unwrap_or(0.0);
                    experiments.push(TimelineExperiment {
                        ts_ms: t,
                        generation: row.generation.unwrap_or(0),
                        verdict,
                        run_id: row.run_id.clone(),
                        capability: row.capability.clone(),
                        chained_elo,
                    });
                }
            }
            _ => {}
        }
    }
    // A job's dots sit at its worst judged head (as `decide`: a strict beat on every one).
    let mut worst: std::collections::HashMap<&str, f64> = std::collections::HashMap::new();
    for (i, lift) in &judged {
        if let (Some(run), Some(l)) = (experiments[*i].run_id.as_deref(), lift) {
            let w = worst.entry(run).or_insert(*l);
            *w = w.min(*l);
        }
    }
    let worst: Vec<(usize, f64)> = judged
        .iter()
        .filter_map(|(i, l)| {
            let run = experiments[*i].run_id.as_deref()?;
            Some((*i, worst.get(run)? - l.unwrap_or(0.0)))
        })
        .collect();
    for (i, d) in worst {
        experiments[i].chained_elo += d;
    }
    close_group(&mut h, group.take(), offset);
    let mut champion_steps = Vec::with_capacity(2 * h.points.len());
    for (i, p) in h.points.iter().enumerate() {
        let end = h
            .points
            .get(i + 1)
            .map_or(now_ms, |n| n.ts_ms - 1)
            .max(p.ts_ms);
        champion_steps.push(ChampionStep {
            generation: p.generation,
            ts_ms: p.ts_ms,
            chained_elo: p.elo,
        });
        champion_steps.push(ChampionStep {
            generation: p.generation,
            ts_ms: end,
            chained_elo: p.elo,
        });
    }
    let lockbox_upgrades = h
        .annotations
        .iter()
        .filter(|a| a.kind == AnnotationKind::LockboxUpgraded)
        .filter_map(|a| {
            Some(LockboxUpgrade {
                capability: a.capability.clone()?,
                from: a.old_lockbox.clone(),
                to: a.new_lockbox.clone()?,
                ts_ms: a.ts_ms,
                generation: a.generation,
            })
        })
        .collect();
    EloTimeline {
        experiments,
        champion_steps,
        lockbox_upgrades,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::{elo_history, Direction, LedgerKind, LedgerRow};

    fn exp(seq: u64, gen: u64, verdict: Verdict, score: f64, ts: i64, run: &str) -> LedgerRow {
        let mut r = LedgerRow::new(LedgerKind::Experiment, "asg-glass", "Squeegee", "alert");
        r.ts_ms = ts;
        r.experiment_seq = Some(seq);
        r.generation = Some(gen);
        r.verdict = Some(verdict);
        r.score = Some(score);
        r.baseline = Some(0.5);
        r.direction = Some(Direction::HigherIsBetter);
        r.run_id = Some(run.into());
        r.lockbox = Some("asg-glass/alert@00000001".into());
        r
    }

    #[test]
    fn dots_are_chain_linked_and_steps_run_to_now() {
        let rows = vec![
            exp(1, 1, Verdict::Promoted, 0.80, 100, "a"),
            exp(2, 1, Verdict::Rejected, 0.78, 200, "b"),
            exp(3, 2, Verdict::Promoted, 0.85, 300, "c"),
            exp(4, 2, Verdict::Rejected, 0.90, 400, "d"),
        ];
        let t = elo_timeline("asg-glass", "Squeegee", &rows, None, 1_000);
        let h = elo_history("asg-glass", "Squeegee", &rows);
        assert_eq!(t.experiments.len(), 4);
        assert!((t.experiments[0].chained_elo - h.points[0].elo).abs() < 1e-9);
        assert!((t.experiments[2].chained_elo - h.points[1].elo).abs() < 1e-9);
        // Rejected under gen 1: gen-1 chain + Elo(0.78) - Elo(0.80) (below the line).
        let d = row_elo(0.78, &rows[1]) - row_elo(0.80, &rows[1]);
        assert!((t.experiments[1].chained_elo - (h.points[0].elo + d)).abs() < 1e-9);
        assert!(t.experiments[1].chained_elo < h.points[0].elo);
        // Better on this head but rejected (another gate failed): never above the line (#46).
        assert!((t.experiments[3].chained_elo - h.points[1].elo).abs() < 1e-9);
        let steps: Vec<(u64, i64)> = t
            .champion_steps
            .iter()
            .map(|s| (s.generation, s.ts_ms))
            .collect();
        assert_eq!(steps, vec![(1, 100), (1, 299), (2, 300), (2, 1_000)]);
        assert_eq!(EloTimeline::from_json(&t.to_json()).unwrap(), t);
    }

    #[test]
    fn a_rejected_job_never_plots_above_the_champion_line() {
        // #46: a job beats live hugely on a head the champion lacks (judged vs live only) and
        // loses on the shared head. Its dots sit at its worst judged head, below the line.
        let mut rows = vec![exp(1, 1, Verdict::Promoted, 0.645, 100, "g")];
        let mut shared = exp(2, 1, Verdict::Rejected, 0.51, 200, "j#c10");
        shared.incumbent_score = Some(0.645);
        let mut new_head = exp(2, 1, Verdict::Rejected, 0.99, 200, "j#c10");
        new_head.capability = "margin".into();
        new_head.live_baseline = Some(0.01);
        rows.extend([shared, new_head]);
        let t = elo_timeline("asg-glass", "Squeegee", &rows, None, 1_000);
        let line = elo_history("asg-glass", "Squeegee", &rows).points[0].elo;
        for e in &t.experiments[1..] {
            assert!(
                e.chained_elo < line,
                "{} plots at {} above {line}",
                e.capability,
                e.chained_elo
            );
        }
        assert!((t.experiments[1].chained_elo - t.experiments[2].chained_elo).abs() < 1e-9);
    }

    #[test]
    fn backfilled_rows_get_one_day_per_generation() {
        let until = 10 * DAY_MS;
        let rows = vec![
            exp(1, 1, Verdict::Promoted, 0.80, 5, "a"),
            exp(2, 1, Verdict::Rejected, 0.78, 5, "b"),
            exp(3, 2, Verdict::Promoted, 0.85, 5, "c"),
            exp(4, 2, Verdict::Rejected, 0.70, until + 50, "real"),
        ];
        let t = elo_timeline("asg-glass", "Squeegee", &rows, Some(until), until + 100);
        let ts: Vec<i64> = t.experiments.iter().map(|e| e.ts_ms).collect();
        // Gen 1 day = [until-2d, until-1d), gen 2 day = [until-1d, until).
        assert!(ts[0] >= until - 2 * DAY_MS && ts[1] < until - DAY_MS && ts[0] < ts[1]);
        assert!(ts[2] >= until - DAY_MS && ts[2] < until);
        assert_eq!(ts[3], until + 50, "real timestamps after the backfill");
    }
}
