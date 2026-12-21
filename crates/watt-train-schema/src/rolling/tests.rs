use super::*;
use crate::spec::RollingOrigin;

pub(crate) fn origins(c: &[f64], ch: Option<&[f64]>, live: Option<&[f64]>) -> Vec<RollingOrigin> {
    (0..c.len())
        .map(|i| RollingOrigin {
            origin_ms: i as i64,
            rows: 10,
            candidate: c[i],
            champion: ch.map(|v| v[i]),
            live: live.map(|v| v[i]),
            ..RollingOrigin::default()
        })
        .collect()
}

pub(crate) fn eval(champion: bool, heads: Option<&[&str]>, outcomes: Vec<OutcomeEval>) -> JobEval {
    let mut e = crate::spec::tests::eval_with(champion.then_some("c"), outcomes);
    e.champion_heads = heads.map(|h| h.iter().map(|s| (*s).to_string()).collect());
    e
}

pub(crate) fn head(name: &str, o: Vec<RollingOrigin>) -> OutcomeEval {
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
fn evidence_blocks_are_root_n_rows_after_the_cutoff() {
    // 10 rows after the cutoff (and 2 at or before it): blocks of ⌊√10⌋ = 3, the remainder
    // (1 row) joins the last block.
    let ts: Vec<i64> = (0..12).rev().collect();
    let b = evidence_blocks(Some(1), &ts, None);
    assert_eq!(b, vec![(2, 5), (5, 8), (8, 12)]);
    // No cutoff: every row; 16 rows, blocks of 4.
    let ts: Vec<i64> = (0..16).collect();
    assert_eq!(evidence_blocks(None, &ts, None).len(), 4);
    // Ties never split: a block runs on to the last row of its timestamp.
    assert_eq!(
        evidence_blocks(None, &[1, 1, 1, 1, 2, 3, 4, 5, 6], None),
        vec![(1, 2), (2, 7)]
    );
    // A remainder that is a whole block stays one: 4 rows, blocks of 2.
    assert_eq!(
        evidence_blocks(None, &[1, 2, 3, 4], None),
        vec![(1, 3), (3, 5)]
    );
    assert!(evidence_blocks(Some(10), &[1, 10], None).is_empty());
    // Every row after the cutoff is in exactly one block.
    let ts: Vec<i64> = (0..500).map(|i| (i * 7919) % 1000).collect();
    let b = evidence_blocks(Some(100), &ts, None);
    let n = ts.iter().filter(|t| **t > 100).count();
    let inside: usize = b
        .iter()
        .map(|(s, e)| ts.iter().filter(|t| (*s..*e).contains(*t)).count())
        .sum();
    assert_eq!(inside, n);
    assert!(b.windows(2).all(|w| w[0].1 == w[1].0));
}

/// A bool head's blocks expect both classes: `min(⌊√n⌋, n_minority)` equal blocks. 3%
/// positives over 900 rows: 27 blocks of 33 rows, each holding a positive; the `⌊√n⌋ = 30`-row
/// cut leaves blocks with one class (no ranking information).
#[test]
fn bool_head_blocks_expect_both_classes() {
    let ts: Vec<i64> = (0..900).collect();
    let class: Vec<bool> = (0..900).map(|i| i % 33 == 16 && i < 33 * 27).collect();
    assert_eq!(class.iter().filter(|c| **c).count(), 27);
    let classes = |b: &[(i64, i64)]| -> Vec<usize> {
        b.iter()
            .map(|(s, e)| (*s..*e).filter(|&t| class[t as usize]).count())
            .collect()
    };
    let b = evidence_blocks(None, &ts, Some(&class));
    assert_eq!(b.len(), 27);
    assert!(classes(&b).iter().all(|&p| p >= 1), "{:?}", classes(&b));
    let old = evidence_blocks(None, &ts, None);
    assert_eq!(old.len(), 30);
    assert!(classes(&old).iter().filter(|&&p| p == 0).count() >= 3);
    // Balanced: ⌊√n⌋ blocks, the same cut as ⌊√n⌋ rows when n is a square.
    let half: Vec<bool> = (0..900).map(|i| i % 2 == 0).collect();
    assert_eq!(evidence_blocks(None, &ts, Some(&half)), old);
    // One class: no block can rank models.
    assert!(evidence_blocks(None, &ts, Some(&[false; 900])).is_empty());
    // Only rows after the cutoff count, classes included: 2 positives after it, 2 blocks.
    let late: Vec<bool> = (0..900).map(|i| i < 50 || i == 600 || i == 800).collect();
    assert_eq!(evidence_blocks(Some(99), &ts, Some(&late)).len(), 2);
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

/// `teacher_model` (the teacher's model identity, not the `teacher` training target) rides on
/// `JobEval` and `LedgerRow`, omitted when unset, and is the lineage parent a caller follows.
#[test]
fn teacher_model_round_trips_and_is_a_lineage_parent() {
    use crate::control::{LedgerKind, LedgerRow};
    let mut e = eval(false, None, Vec::new());
    assert!(!e.to_json().contains("teacher_model"));
    e.teacher = Some(crate::score::TEACHER_LIVE.into());
    e.teacher_model = Some("p/teacher".into());
    assert_eq!(JobEval::from_json(&e.to_json()).unwrap(), e);
    let mut r = LedgerRow::new(LedgerKind::Experiment, "p", "student", "h");
    assert!(!r.to_json().contains("teacher_model"));
    r.teacher_model.clone_from(&e.teacher_model);
    let back = LedgerRow::from_json(&r.to_json()).unwrap();
    assert_eq!(back, r);
    let rows = [back];
    let parents = |m: &str| -> Vec<String> {
        rows.iter()
            .filter(|r| r.model == m)
            .filter_map(|r| r.teacher_model.clone())
            .collect()
    };
    let cut = |m: &str| match m {
        "student" => Some(100),
        "p/teacher" => Some(150),
        _ => None,
    };
    assert_eq!(lineage_cutoff_ms("student", cut, parents), Some(150));
}

#[test]
fn decide_on_each_bar() {
    let up = [0.70, 0.72, 0.75, 0.71];
    let base = [0.60, 0.65, 0.62, 0.66];
    // Shared head, beats the champion and live at every origin: promote.
    let e = eval(
        true,
        Some(&["a"]),
        vec![head("a", origins(&up, Some(&base), Some(&base)))],
    );
    assert_eq!(decide(&e).kind, DecisionKind::Promote);
    // Loses on average: reject.
    let e = eval(
        true,
        Some(&["a"]),
        vec![head("a", origins(&base, Some(&up), None))],
    );
    assert_eq!(decide(&e).kind, DecisionKind::Reject);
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
    assert_eq!(decide(&e).kind, DecisionKind::Hold);
    // Head-set migration (no head in common): the bar is live.
    let e = eval(
        true,
        Some(&["old"]),
        vec![head("b", origins(&up, None, Some(&base)))],
    );
    assert_eq!(decide(&e).kind, DecisionKind::Promote);
    // A thin head (two origins) neither wins nor loses; the other head decides.
    let e = eval(
        true,
        Some(&["a", "thin"]),
        vec![
            head("a", origins(&up, Some(&base), None)),
            head("thin", origins(&[0.1, 0.2], Some(&[0.9, 0.9]), None)),
        ],
    );
    assert_eq!(decide(&e).kind, DecisionKind::Promote);
    // A constant lockbox (every model scores the same): no evidence, hold.
    let e = eval(
        true,
        Some(&["a"]),
        vec![head("a", origins(&base, Some(&base), None))],
    );
    assert_eq!(decide(&e).kind, DecisionKind::Hold);
    // No origins at all (a pre-rolling eval): hold.
    let e = eval(true, Some(&["a"]), vec![head("a", Vec::new())]);
    assert_eq!(decide(&e).kind, DecisionKind::Hold);
    // Bootstrap: no champion and no live anywhere, an empty bar.
    let e = eval(false, None, vec![head("a", origins(&up, None, None))]);
    assert_eq!(decide(&e).kind, DecisionKind::Promote);
    // A champion with no head to judge (no shared head, no live): reject.
    let e = eval(
        true,
        Some(&["old"]),
        vec![head("b", origins(&up, None, None))],
    );
    assert_eq!(decide(&e).kind, DecisionKind::Reject);
}

/// Post-cutoff evidence only: no block holds a row at or before the lineage cutoff (the
/// candidate's training rows), on any head kind, so a model is never scored on what it saw.
#[test]
fn post_cutoff_evidence_only() {
    let ts: Vec<i64> = (0..2000).map(|i| (i * 7919) % 1000).collect();
    let class: Vec<bool> = ts.iter().map(|t| t % 3 == 0).collect();
    for cutoff in [0, 1, 250, 499, 500, 900] {
        for c in [None, Some(class.as_slice())] {
            let b = evidence_blocks(Some(cutoff), &ts, c);
            assert!(!b.is_empty(), "cutoff {cutoff}");
            assert!(b.iter().all(|(s, _)| *s > cutoff), "cutoff {cutoff}: {b:?}");
            let seen = ts
                .iter()
                .filter(|t| **t <= cutoff && b.iter().any(|(s, e)| (*s..*e).contains(*t)))
                .count();
            assert_eq!(seen, 0, "cutoff {cutoff}: a training row in a block");
        }
    }
    assert!(
        evidence_blocks(Some(999), &ts, None).is_empty(),
        "nothing after it"
    );
}

/// A near-perfect score on post-cutoff blocks is judged by the posterior like any other: a
/// consistent margin promotes and a zero-variance one is no evidence. A hold (#68) is not judged, never a failure; a judged loss
/// on any head rejects although another head is thin.
#[test]
fn a_near_perfect_score_is_judged_by_the_posterior_and_a_hold_is_not_judged() {
    let up = [0.70, 0.72, 0.75, 0.71];
    let base = [0.60, 0.65, 0.62, 0.66];
    let perfect = [0.999, 0.998, 1.0, 0.999];
    let flagged = head("a", origins(&perfect, Some(&base), None));
    let d = decide(&eval(true, Some(&["a"]), vec![flagged]));
    assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
    assert!(
        d.reasons.iter().all(|r| !r.contains("leak")),
        "{:?}",
        d.reasons
    );
    let tied = head("a", origins(&[1.0; 4], Some(&[0.9; 4]), None));
    let d = decide(&eval(true, Some(&["a"]), vec![tied]));
    assert_eq!(d.kind, DecisionKind::Hold, "zero variance: {:?}", d.reasons);
    assert!(
        d.reasons.contains(
            &"a: not judged: 4 blocks vs champion, but their paired deltas don't vary (no posterior)"
                .to_string()
        ),
        "{:?}",
        d.reasons
    );
    let worse = head("a", origins(&[0.999, 0.5, 0.55, 0.52], Some(&up), None));
    assert_eq!(
        decide(&eval(true, Some(&["a"]), vec![worse])).kind,
        DecisionKind::Reject
    );
    let thin = || head("thin", origins(&[0.9, 0.8], Some(&[0.5, 0.5]), None));
    let d = decide(&eval(true, Some(&["thin"]), vec![thin()]));
    assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
    assert!(
        d.reasons.contains(
            &"thin: not judged: 2 paired evidence blocks vs champion, too few for a posterior"
                .to_string()
        ),
        "{:?}",
        d.reasons
    );
    let d = decide(&eval(
        true,
        Some(&["thin", "a"]),
        vec![thin(), head("a", origins(&base, Some(&up), None))],
    ));
    assert_eq!(d.kind, DecisionKind::Reject, "{:?}", d.reasons);
    assert_eq!(
        decide(&eval(true, None, Vec::new())).kind,
        DecisionKind::Reject
    );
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
    let mut d: Vec<Decision> = evals.iter().map(decide).collect();
    assert!(d.iter().all(|d| d.kind == DecisionKind::Promote));
    assert_eq!(one_promotion_per_sweep(&evals, &mut d), Some(1));
    assert_eq!(d[0].kind, DecisionKind::Hold);
}

/// The sweep ranks head by head in spec order over judged heads: a primary head unjudged for
/// every candidate passes to the next judged head, not to the name; a head judged for one
/// candidate only counts for it when its `E[Δ] > 0`; a full tie falls back to the name.
#[test]
fn the_sweep_ranks_by_the_first_judged_head() {
    let base = [0.60, 0.65, 0.62, 0.66];
    let small = [0.61, 0.67, 0.62, 0.68];
    let big = [0.70, 0.72, 0.75, 0.71];
    let thin = || head("p", origins(&[0.9, 0.8], Some(&[0.5, 0.5]), None));
    let job = |id: &str, heads: Vec<OutcomeEval>| {
        let mut e = eval(true, Some(&["p", "s"]), heads);
        e.job_id = id.into();
        e
    };
    let sweep = |evals: &[JobEval]| {
        let mut d: Vec<Decision> = evals.iter().map(decide).collect();
        assert!(d.iter().all(|d| d.kind == DecisionKind::Promote), "{d:?}");
        let w = one_promotion_per_sweep(evals, &mut d);
        assert_eq!(
            d.iter().filter(|d| d.kind == DecisionKind::Promote).count(),
            1
        );
        w
    };
    // Primary unjudged for both: the second head decides (B has the bigger E[Δ]).
    let a = job(
        "A",
        vec![thin(), head("s", origins(&small, Some(&base), None))],
    );
    let b = job(
        "B",
        vec![thin(), head("s", origins(&big, Some(&base), None))],
    );
    assert_eq!(sweep(&[a.clone(), b.clone()]), Some(1));
    // Primary judged (a win) for C only: C wins on it, whatever the second head says.
    let c = job(
        "C",
        vec![
            head("p", origins(&small, Some(&base), None)),
            head("s", origins(&[0.9, 0.8], Some(&[0.5, 0.5]), None)),
        ],
    );
    assert_eq!(sweep(&[b.clone(), c]), Some(1));
    // Every judged head ties: the name (smaller job_id).
    let b2 = job("A2", b.outcomes.clone());
    assert_eq!(sweep(&[b, b2]), Some(1));
}

/// The bar is each incumbent on its own, never a per-block `max(champion, live)`: noisy blocks
/// where the candidate beats the champion and live in expectation, but the per-block max of
/// the two beats it at every block (the biased bar gave E[Δ] -0.098 and rejected).
#[test]
fn each_incumbent_is_a_bar_of_its_own() {
    let cand: Vec<f64> = (0..12u32)
        .map(|i| 0.60 + 0.002 * f64::from(i % 3))
        .collect();
    let ch: Vec<f64> = (0..12)
        .map(|i| if i % 2 == 0 { 0.70 } else { 0.45 })
        .collect();
    let live: Vec<f64> = (0..12)
        .map(|i| if i % 2 == 0 { 0.45 } else { 0.70 })
        .collect();
    assert!((0..12).all(|i| cand[i] < ch[i].max(live[i])));
    let e = eval(
        true,
        Some(&["a"]),
        vec![head("a", origins(&cand, Some(&ch), Some(&live)))],
    );
    let d = decide(&e);
    assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
    assert!(
        d.reasons
            .iter()
            .any(|r| r.contains("vs champion") && r.contains("vs live")),
        "{:?}",
        d.reasons
    );
    // Beats the champion but not live: reject, naming live (the binding incumbent) first.
    let up = [0.70, 0.72, 0.75, 0.71];
    let base = [0.60, 0.65, 0.62, 0.66];
    let above = [0.80, 0.81, 0.79, 0.83];
    let d = decide(&eval(
        true,
        Some(&["a"]),
        vec![head("a", origins(&up, Some(&base), Some(&above)))],
    ));
    assert_eq!(d.kind, DecisionKind::Reject, "{:?}", d.reasons);
    assert!(d.reasons[0].starts_with("a: E[Δ] -"), "{:?}", d.reasons);
    assert!(d.reasons[0].contains("vs live"), "{:?}", d.reasons);
    // Beats both, but live is scored on two blocks only: not judged.
    let mut o = origins(&up, Some(&base), Some(&base));
    o[2].live = None;
    o[3].live = None;
    let d = decide(&eval(true, Some(&["a"]), vec![head("a", o)]));
    assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
    assert!(
        d.reasons.iter().any(|r| r.starts_with(
            "a: not judged: only 2 of 4 blocks vs live carry finite paired scores, too few for a posterior"
        )),
        "{:?}",
        d.reasons
    );
    // Many blocks, but the champion's score is non-finite on all but two: the same cause.
    let mut o = origins(&up, Some(&base), None);
    for x in &mut o[2..] {
        x.champion = Some(f64::NAN);
    }
    let d = decide(&eval(true, Some(&["a"]), vec![head("a", o)]));
    assert!(
        d.reasons
            .iter()
            .any(|r| r.contains("only 2 of 4 blocks vs champion")),
        "{:?}",
        d.reasons
    );
}

/// A logged act: per decision `(context, logged choice, propensity, reward)`, drawn from
/// `logger(context) -> per-choice probabilities` and `reward(context, choice)` with a
/// deterministic generator; context alternates 0, 1.
fn logged_act(
    n: usize,
    logger: impl Fn(usize) -> [f32; 4],
    reward: impl Fn(usize, u16) -> f32,
) -> Vec<(usize, crate::score::ActLabel)> {
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut u = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|i| {
            let ctx = i % 2;
            let p = logger(ctx);
            let draw = u();
            let mut acc = 0.0;
            let choice = (0..4u16)
                .find(|&a| {
                    acc += f64::from(p[a as usize]);
                    draw < acc
                })
                .unwrap_or(0);
            let noise = (u() as f32 - 0.5) * 0.4;
            let label = crate::score::ActLabel {
                choice,
                reward: reward(ctx, choice) + noise,
                propensity: p[choice as usize],
            };
            (ctx, label)
        })
        .collect()
}

/// One act head's eval against live, cut into evidence blocks as a writer cuts them: per
/// block the candidate's SNIPS and live's mean reward (`with_sums`: and their
/// [`ImportanceSums`]).
fn act_eval(
    log: &[(usize, crate::score::ActLabel)],
    policy: impl Fn(usize) -> u16,
    with_sums: bool,
) -> JobEval {
    use crate::score::{act_live_sums, act_sums, act_value};
    let ts: Vec<i64> = (0..log.len() as i64).collect();
    let blocks = evidence_blocks(None, &ts, None);
    let origins: Vec<RollingOrigin> = blocks
        .iter()
        .filter_map(|&(lo, hi)| {
            let rows: Vec<_> = log[lo as usize..hi as usize].to_vec();
            let ls: Vec<_> = rows.iter().map(|r| r.1).collect();
            let cs: Vec<u16> = rows.iter().map(|r| policy(r.0)).collect();
            let c = act_value(&cs, &ls);
            let live = ls.iter().map(|l| f64::from(l.reward)).sum::<f64>() / ls.len() as f64;
            let r = |f: fn(f64, f64) -> f64| ls.iter().map(|l| f64::from(l.reward)).reduce(f);
            c.is_finite().then(|| RollingOrigin {
                origin_ms: lo,
                rows: ls.len() as u64,
                candidate: c,
                live: Some(live),
                candidate_is: if with_sums {
                    vec![act_sums(&cs, &ls)]
                } else {
                    Vec::new()
                },
                live_is: if with_sums {
                    vec![act_live_sums(&ls)]
                } else {
                    Vec::new()
                },
                reward_min: r(f64::min).filter(|_| with_sums),
                reward_max: r(f64::max).filter(|_| with_sums),
                ..RollingOrigin::default()
            })
        })
        .collect();
    eval(false, None, vec![head("role", origins)])
}

fn summary(
    log: &[(usize, crate::score::ActLabel)],
    policy: impl Fn(usize) -> u16,
) -> ImportanceSums {
    let ls: Vec<_> = log.iter().map(|r| r.1).collect();
    let cs: Vec<u16> = log.iter().map(|r| policy(r.0)).collect();
    crate::score::act_sums(&cs, &ls)
}

/// The live failure, rebuilt: a logger 95% greedy on choice 0 and 5% uniform over 4 choices;
/// a candidate that keeps choice 0 on context 0 and moves context 1 to choice 1, which the
/// logger almost never takes there (p = 0.0125) and which is worse there (1.0 vs 2.0). Per-block
/// SNIPS mostly sees only the context-0 rows the candidate shares with the logger (worth 3.0),
/// so the old per-block deltas call it a win; the pooled SNIPS with its own variance does not.
#[test]
fn a_candidate_on_rarely_logged_choices_does_not_promote() {
    let greedy = |_: usize| [0.9625, 0.0125, 0.0125, 0.0125];
    let reward = |ctx: usize, a: u16| match (ctx, a) {
        (0, 0) => 3.0,
        (0, _) => 2.0,
        (_, 0) => 2.0,
        (_, 1) => 1.0,
        _ => 1.5,
    };
    let log = logged_act(1600, greedy, reward);
    let policy = |ctx: usize| u16::from(ctx == 1);
    let old = decide(&act_eval(&log, policy, false));
    assert_eq!(old.kind, DecisionKind::Promote, "{:?}", old.reasons);
    let new = decide(&act_eval(&log, policy, true));
    assert_ne!(new.kind, DecisionKind::Promote, "{:?}", new.reasons);
    let s = summary(&log, policy);
    // Support is full (every choice has p > 0), the evidence is thin: ESS ≪ n.
    assert!((s.support() - 1.0).abs() < 1e-12);
    assert!(s.ess() < 0.6 * s.n as f64, "ess {}", s.ess());
    eprintln!(
        "reconstruction: old {:?} | new {:?} {:?} | ESS {:.1} of {}, support {:.3}",
        old.kind,
        new.kind,
        new.reasons,
        s.ess(),
        s.n,
        s.support()
    );
}

/// An act head missing a scorer's sums on some block is not judged (no per-block fallback): the
/// reason names the scorer and the blocks, the job holds, and the head has no standing.
#[test]
fn an_act_head_without_every_blocks_sums_is_not_judged() {
    let mixed = |ctx: usize| {
        if ctx == 0 {
            [0.9625, 0.0125, 0.0125, 0.0125]
        } else {
            [0.5, 0.45, 0.025, 0.025]
        }
    };
    let reward = |ctx: usize, a: u16| match (ctx, a) {
        (1, 1) => 2.5,
        (_, 0) => 2.0,
        _ => 1.0,
    };
    let log = logged_act(1600, mixed, reward);
    let policy = |ctx: usize| u16::from(ctx == 1);
    let full = act_eval(&log, policy, true);
    assert_eq!(decide(&full).kind, DecisionKind::Promote);
    let n = full.outcomes[0].origins.len();
    for (who, strip) in [
        (
            "live",
            (|o: &mut RollingOrigin| o.live_is.clear()) as fn(&mut RollingOrigin),
        ),
        ("candidate", |o: &mut RollingOrigin| o.candidate_is.clear()),
    ] {
        let mut e = full.clone();
        strip(&mut e.outcomes[0].origins[1]);
        let d = decide(&e);
        assert_eq!(d.kind, DecisionKind::Hold, "{who}: {:?}", d.reasons);
        let want =
            format!("role: not judged: act head without {who} importance sums on 1 of {n} blocks");
        assert!(d.reasons.contains(&want), "{:?}", d.reasons);
    }
}

/// A candidate on frequently logged choices that is truly better is still judged and promotes.
#[test]
fn a_well_supported_better_candidate_promotes() {
    let mixed = |ctx: usize| {
        if ctx == 0 {
            [0.9625, 0.0125, 0.0125, 0.0125]
        } else {
            [0.5, 0.45, 0.025, 0.025]
        }
    };
    let reward = |ctx: usize, a: u16| match (ctx, a) {
        (1, 1) => 2.5,
        (_, 0) => 2.0,
        _ => 1.0,
    };
    let log = logged_act(1600, mixed, reward);
    let policy = |ctx: usize| u16::from(ctx == 1);
    let d = decide(&act_eval(&log, policy, true));
    assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
    assert!(
        d.reasons.iter().any(|r| r.contains("ESS")),
        "{:?}",
        d.reasons
    );
}

/// A candidate whose choices a deterministic logger never makes (propensity 1 on choice 0 in
/// context 1) has no support there: the old per-block SNIPS judges it on the shared rows only;
/// the identified set straddles 0, so the head is not judged.
#[test]
fn unsupported_choices_are_not_judged() {
    let logger = |ctx: usize| {
        if ctx == 0 {
            [0.9625, 0.0125, 0.0125, 0.0125]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        }
    };
    let reward = |ctx: usize, a: u16| match (ctx, a) {
        (0, 0) => 3.0,
        (1, 0) => 2.0,
        _ => 1.0,
    };
    let log = logged_act(1600, logger, reward);
    let policy = |ctx: usize| u16::from(ctx == 1);
    assert_eq!(
        decide(&act_eval(&log, policy, false)).kind,
        DecisionKind::Promote
    );
    let d = decide(&act_eval(&log, policy, true));
    assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
    assert!(
        d.reasons.iter().any(|r| r.contains("sign open")),
        "{:?}",
        d.reasons
    );
    let s = summary(&log, policy);
    assert!((s.support() - 0.5).abs() < 1e-12, "{}", s.support());
}

/// Pseudo-values pool exactly: their mean is the SNIPS of the union of the blocks.
#[test]
fn pooled_pseudo_values_average_to_the_union_snips() {
    let s = |sw: f64, swr: f64| ImportanceSums {
        n: 10,
        sw,
        sw2: sw * sw,
        swr,
        unsupported: 0,
        ..ImportanceSums::default()
    };
    let blocks = [vec![s(2.0, 1.0)], vec![s(0.0, 0.0)], vec![s(8.0, 16.0)]];
    let b: Vec<&[ImportanceSums]> = blocks.iter().map(Vec::as_slice).collect();
    let [lo, hi] = pseudo_values(&b, 0.0, 1.0).unwrap();
    assert_eq!(lo, hi);
    let mean = lo.iter().sum::<f64>() / 3.0;
    assert!((mean - 17.0 / 10.0).abs() < 1e-12, "{mean}");
    assert!(
        (lo[1] - 1.7).abs() < 1e-12,
        "an unmatched block's residual is 0"
    );
}

/// A multi-factor act where one factor is 100% unsupported (`sw == 0`, `unsupported > 0`) must
/// bound that factor with `[rmin, rmax]` rather than silently dropping it from the factor average;
/// otherwise a candidate that beats live on factor 0 promotes despite zero support on factor 1.
#[test]
fn multi_factor_act_with_fully_unsupported_factor_does_not_promote() {
    let f0_cand = [
        ImportanceSums {
            n: 10,
            sw: 10.0,
            sw2: 10.0,
            swr: 30.0,
            unsupported: 0,
            ..ImportanceSums::default()
        },
        ImportanceSums {
            n: 10,
            sw: 10.0,
            sw2: 10.0,
            swr: 28.0,
            unsupported: 0,
            ..ImportanceSums::default()
        },
        ImportanceSums {
            n: 10,
            sw: 10.0,
            sw2: 10.0,
            swr: 32.0,
            unsupported: 0,
            ..ImportanceSums::default()
        },
        ImportanceSums {
            n: 10,
            sw: 10.0,
            sw2: 10.0,
            swr: 29.0,
            unsupported: 0,
            ..ImportanceSums::default()
        },
    ];
    let f1_unsupported = ImportanceSums {
        n: 10,
        sw: 0.0,
        sw2: 0.0,
        swr: 0.0,
        unsupported: 10,
        ..ImportanceSums::default()
    };
    let live_sums = [
        ImportanceSums {
            n: 10,
            sw: 10.0,
            sw2: 10.0,
            swr: 20.0,
            unsupported: 0,
            ..ImportanceSums::default()
        },
        ImportanceSums {
            n: 10,
            sw: 10.0,
            sw2: 10.0,
            swr: 19.0,
            unsupported: 0,
            ..ImportanceSums::default()
        },
        ImportanceSums {
            n: 10,
            sw: 10.0,
            sw2: 10.0,
            swr: 21.0,
            unsupported: 0,
            ..ImportanceSums::default()
        },
        ImportanceSums {
            n: 10,
            sw: 10.0,
            sw2: 10.0,
            swr: 20.0,
            unsupported: 0,
            ..ImportanceSums::default()
        },
    ];
    let cand_blocks: Vec<Vec<ImportanceSums>> = f0_cand
        .iter()
        .map(|f0| vec![f0.clone(), f1_unsupported.clone()])
        .collect();
    let cand_refs: Vec<&[ImportanceSums]> = cand_blocks.iter().map(Vec::as_slice).collect();
    let [lo, hi] = pseudo_values(&cand_refs, 0.0, 3.2).unwrap();
    // Factor 0 mean is 2.975, factor 1 is bounded by [0.0, 3.2]: average is [1.4875, 3.0875].
    let lo_mean = lo.iter().sum::<f64>() / 4.0;
    let hi_mean = hi.iter().sum::<f64>() / 4.0;
    assert!((lo_mean - (2.975 + 0.0) / 2.0).abs() < 1e-12, "{lo_mean}");
    assert!((hi_mean - (2.975 + 3.2) / 2.0).abs() < 1e-12, "{hi_mean}");

    let origins: Vec<RollingOrigin> = (0..4)
        .map(|i| RollingOrigin {
            origin_ms: i as i64,
            rows: 10,
            candidate: f0_cand[i].swr / f0_cand[i].sw,
            live: Some(live_sums[i].swr / live_sums[i].sw),
            candidate_is: vec![f0_cand[i].clone(), f1_unsupported.clone()],
            live_is: vec![live_sums[i].clone(), live_sums[i].clone()],
            reward_min: Some(0.0),
            reward_max: Some(3.2),
            ..RollingOrigin::default()
        })
        .collect();
    let d = decide(&eval(false, None, vec![head("act", origins)]));
    assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
    assert!(
        d.reasons.iter().any(|r| r.contains("sign open")),
        "{:?}",
        d.reasons
    );
}

#[test]
fn evidence_blocks_caps_at_max_blocks_on_large_lockboxes() {
    let ts: Vec<i64> = (0..10_000).collect();
    let b = evidence_blocks(None, &ts, None);
    assert_eq!(b.len(), MAX_EVIDENCE_BLOCKS);
    let inside: usize = b
        .iter()
        .map(|(s, e)| ts.iter().filter(|t| (*s..*e).contains(*t)).count())
        .sum();
    assert_eq!(inside, ts.len());
    let cls: Vec<bool> = (0..10_000).map(|i| i % 2 == 0).collect();
    let bc = evidence_blocks(None, &ts, Some(&cls));
    assert_eq!(bc.len(), MAX_EVIDENCE_BLOCKS);
}

#[test]
fn doubly_robust_pseudo_values_pool_and_eliminate_perfect_critic_variance() {
    use crate::score::{act_sums_dr, act_value_dr, ActLabel};
    let mut blocks = Vec::new();
    let (mut all_c, mut all_l, mut all_qp, mut all_ql) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for b in 0..4usize {
        let (mut c, mut l, mut qp, mut ql) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..20usize {
            let r_take = 10.0 + (b * 20 + i) as f32 * 0.5;
            let logged_a = (i % 2) as u16;
            c.push(1);
            l.push(ActLabel {
                choice: logged_a,
                reward: if logged_a == 1 { r_take } else { -5.0 },
                propensity: 0.5,
            });
            qp.push(r_take);
            ql.push(if logged_a == 1 { r_take } else { -5.0 });
        }
        blocks.push(vec![act_sums_dr(&c, &l, &qp, &ql)]);
        all_c.extend(c);
        all_l.extend(l);
        all_qp.extend(qp);
        all_ql.extend(ql);
    }
    let b_refs: Vec<&[ImportanceSums]> = blocks.iter().map(Vec::as_slice).collect();
    let [lo, hi] = pseudo_values(&b_refs, -10.0, 100.0).unwrap();
    assert_eq!(lo, hi);
    let mean = lo.iter().sum::<f64>() / 4.0;
    let union = act_value_dr(&all_c, &all_l, &all_qp, &all_ql);
    assert!((mean - union).abs() < 1e-10, "mean={mean} union={union}");
    let const_q = vec![3.5f32; all_c.len()];
    let dr_const = act_value_dr(&all_c, &all_l, &const_q, &const_q);
    let snips = crate::score::act_value(&all_c, &all_l);
    assert!((dr_const - snips).abs() < 1e-10, "{dr_const} vs {snips}");
}
