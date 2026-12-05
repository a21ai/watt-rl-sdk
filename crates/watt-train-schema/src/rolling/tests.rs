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
fn origins_start_at_the_lineage_cutoff() {
    assert_eq!(
        rolling_origins(Some(50), &[90, 10, 50, 70, 90]),
        vec![50, 70, 90]
    );
    assert_eq!(rolling_origins(None, &[3, 1, 2]), vec![1, 2, 3]);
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

/// A leak rejects whatever the evidence; a hold (#68) is not judged, never a failure; a judged
/// loss on any head rejects although another head is thin.
#[test]
fn a_leak_rejects_and_a_hold_is_not_judged() {
    use crate::control::{classify_failure, ReasonClass};
    let up = [0.70, 0.72, 0.75, 0.71];
    let base = [0.60, 0.65, 0.62, 0.66];
    let mut leaky = head("a", origins(&up, Some(&base), None));
    leaky.leak_suspected = true;
    let d = decide(&eval(true, Some(&["a"]), vec![leaky]));
    assert_eq!(d.kind, DecisionKind::Reject);
    assert!(d.reasons[0].contains("leak"));
    let thin = || head("thin", origins(&[0.9, 0.8], Some(&[0.5, 0.5]), None));
    let d = decide(&eval(true, Some(&["thin"]), vec![thin()]));
    assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
    for r in &d.reasons {
        assert_eq!(classify_failure(r), ReasonClass::NotJudged, "{r}");
    }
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
}
