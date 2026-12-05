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
fn evidence_blocks_are_root_n_rows_after_the_cutoff() {
    // 10 rows after the cutoff (and 2 at or before it): blocks of ⌊√10⌋ = 3, the remainder
    // (1 row) joins the last block.
    let ts: Vec<i64> = (0..12).rev().collect();
    let b = evidence_blocks(Some(1), &ts);
    assert_eq!(b, vec![(2, 5), (5, 8), (8, 12)]);
    // No cutoff: every row; 16 rows, blocks of 4.
    let ts: Vec<i64> = (0..16).collect();
    assert_eq!(evidence_blocks(None, &ts).len(), 4);
    // Ties never split: a block runs on to the last row of its timestamp.
    assert_eq!(
        evidence_blocks(None, &[1, 1, 1, 1, 2, 3, 4, 5, 6]),
        vec![(1, 2), (2, 7)]
    );
    // A remainder that is a whole block stays one: 4 rows, blocks of 2.
    assert_eq!(evidence_blocks(None, &[1, 2, 3, 4]), vec![(1, 3), (3, 5)]);
    assert!(evidence_blocks(Some(10), &[1, 10]).is_empty());
    // Every row after the cutoff is in exactly one block.
    let ts: Vec<i64> = (0..500).map(|i| (i * 7919) % 1000).collect();
    let b = evidence_blocks(Some(100), &ts);
    let n = ts.iter().filter(|t| **t > 100).count();
    let inside: usize = b
        .iter()
        .map(|(s, e)| ts.iter().filter(|t| (*s..*e).contains(*t)).count())
        .sum();
    assert_eq!(inside, n);
    assert!(b.windows(2).all(|w| w[0].1 == w[1].0));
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

// ---------------------------------------------------------------------------------------------
// Shadow: both rules on every `decide` call in this crate's tests, and on recorded ledgers.
// ---------------------------------------------------------------------------------------------

/// A pre-rolling eval as rolling-origin evidence equal to its aggregate: three origins whose
/// paired deltas average exactly the recorded `candidate - bar` (a fixture spread around it,
/// so the posterior is proper). It assumes every head has enough origins: it isolates the rule
/// (bars, no floors) from the evidence, which pre-rolling evals do not carry.
pub(crate) fn saturated(eval: &JobEval) -> JobEval {
    let mut e = eval.clone();
    for o in &mut e.outcomes {
        if !o.candidate.is_finite() {
            continue;
        }
        o.origins = [-1.0, 0.0, 1.0]
            .iter()
            .enumerate()
            .map(|(i, j)| RollingOrigin {
                origin_ms: i as i64,
                rows: o.rows,
                candidate: o.candidate + j * 1e-3,
                champion: o.champion,
                live: o.live,
            })
            .collect();
    }
    e
}

fn promotes(k: DecisionKind) -> bool {
    k == DecisionKind::Promote
}

/// A head the old rule skipped (thin, underpowered, trained on the lockbox, unjudged new head).
fn old_skipped(d: &Decision) -> bool {
    d.reasons.iter().any(|r| {
        r.contains("not judged")
            || r.contains("underpowered")
            || r.contains("labelled lockbox rows")
    })
}

/// The cases where the two rules must agree, asserted on every [`crate::spec::decide`] call
/// made by this crate's tests (`spec.rs` hooks it). With `WATT_SHADOW_LOG=<file>` set, every
/// call also appends `test, old, new, old reasons, new reasons` (tab-separated).
pub(crate) fn shadow(eval: &JobEval, old: &Decision) {
    let new = decide_posterior(&saturated(eval));
    let (op, np) = (promotes(old.kind), promotes(new.kind));
    let ctx = || format!("old {old:?}\nnew {new:?}\neval {eval:?}");
    // A leak never promotes.
    if eval.outcomes.iter().any(|o| o.leak_suspected) {
        assert!(!op && !np, "leak: {}", ctx());
    }
    // An unscorable champion is never bypassed (#51).
    if old
        .reasons
        .iter()
        .any(|r| r.starts_with(crate::spec::CHAMPION_UNSCORABLE))
    {
        assert!(!np, "unscorable champion: {}", ctx());
    }
    // A loss against the same bar (the champion was scored on the head) rejects under both.
    for o in &eval.outcomes {
        let lost = old
            .reasons
            .iter()
            .any(|r| r.starts_with(&format!("{}: ", o.name)) && r.contains("does not beat"));
        if lost && o.champion.is_some() {
            assert_eq!(new.kind, DecisionKind::Reject, "same-bar loss: {}", ctx());
        }
    }
    // A promotion with every head judged promotes under both.
    if op && !old_skipped(old) {
        assert!(np, "old promotes, every head judged: {}", ctx());
    }
    if let Some(path) = std::env::var_os("WATT_SHADOW_LOG") {
        use std::io::Write as _;
        let name = std::thread::current().name().unwrap_or("?").to_string();
        let line = format!(
            "{name}\t{:?}\t{:?}\t{}\t{}\n",
            old.kind,
            new.kind,
            old.reasons.join(" | "),
            new.reasons.join(" | ")
        );
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

/// The sweep a ledger job belongs to: its planned job name without the `-c<k>` candidate
/// suffix (the planner names every job of a sweep `<sweep>-c<k>`), else its job id.
fn sweep_of(r: &crate::control::LedgerRow) -> String {
    let name = r
        .job_spec
        .as_deref()
        .and_then(|j| crate::json::parse(j).ok())
        .and_then(|v| match v {
            crate::json::Value::Obj(f) => f.into_iter().find(|(k, _)| k == "name").map(|x| x.1),
            _ => None,
        })
        .and_then(|v| match v {
            crate::json::Value::Str(s) => Some(s),
            _ => None,
        });
    match name {
        Some(n) => n
            .rsplit_once("-c")
            .filter(|(_, k)| k.chars().all(|c| c.is_ascii_digit()))
            .map_or(n.clone(), |(s, _)| s.to_string()),
        None => r.job_id.clone().unwrap_or_default(),
    }
}

/// A recorded experiment row's head as an `OutcomeEval` (no origins: the ledger has none).
fn head_of(r: &crate::control::LedgerRow) -> OutcomeEval {
    OutcomeEval {
        name: r.capability.clone(),
        metric: r.metric.clone().unwrap_or_default(),
        rows: r.rows.unwrap_or(0),
        positives: r.positives,
        off_mode: r.off_mode,
        candidate: r.score.unwrap_or(f64::NAN),
        champion: r.incumbent_score,
        live: r.live_baseline,
        lcb: r.lcb,
        leak_suspected: r.leak_suspected.unwrap_or(false),
        trained_rows: None,
        origins: Vec::new(),
    }
}

/// Every evaluated ledger job (`watt-rl runs <project> --model <m> --json`, one file per
/// project model in `WATT_SHADOW_LEDGERS`) back into a `JobEval`, sweep by sweep in time order:
/// the recorded verdict; `decide` replayed (with `bootstrap` before the first champion and
/// `one_promotion_per_sweep`); [`decide_posterior`] on the saturated eval (with
/// [`one_promotion_by_posterior`]); and [`decide_posterior`] as recorded (no origins).
/// `cargo test -p watt-train-schema shadow_ledgers -- --ignored --nocapture`.
#[test]
#[ignore = "needs WATT_SHADOW_LEDGERS (ledgers from watt-rl runs --json)"]
fn shadow_ledgers() {
    use crate::control::{parse_ledger_rows, LedgerKind, LedgerRow, Verdict};
    use crate::spec::{bootstrap, decide, one_promotion_per_sweep};
    use std::collections::BTreeMap;
    let dir = std::env::var("WATT_SHADOW_LEDGERS").expect("WATT_SHADOW_LEDGERS");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    files.sort();
    let mut table: BTreeMap<(String, String, String, String), usize> = BTreeMap::new();
    let mut total = [0usize; 7];
    for f in files {
        let rows = parse_ledger_rows(&std::fs::read_to_string(&f).unwrap()).unwrap();
        let label = f.file_stem().unwrap().to_string_lossy().to_string();
        // Sweep (first ts, key) -> job (job id, candidate) -> head rows.
        type Jobs<'a> = BTreeMap<(String, String), Vec<&'a LedgerRow>>;
        let mut sweeps: BTreeMap<String, (i64, Jobs)> = BTreeMap::new();
        for r in rows.iter().filter(|r| {
            // Eval-era rows only (a JobEval wrote them): backfills carry no rows or metric.
            r.kind == LedgerKind::Experiment
                && r.score.is_some()
                && r.rows.is_some()
                && r.metric.is_some()
                && r.job_id.is_some()
                && matches!(
                    r.verdict,
                    Some(Verdict::Promoted | Verdict::Rejected | Verdict::Held)
                )
        }) {
            let s = sweeps
                .entry(sweep_of(r))
                .or_insert((r.ts_ms, BTreeMap::new()));
            s.0 = s.0.min(r.ts_ms);
            let job = (
                r.job_id.clone().unwrap_or_default(),
                r.candidate.clone().unwrap_or_default(),
            );
            // One head per capability: a re-recorded head keeps its latest row.
            let heads = s.1.entry(job).or_default();
            heads.retain(|h| h.capability != r.capability);
            heads.push(r);
        }
        let mut order: Vec<_> = sweeps.into_values().collect();
        order.sort_by_key(|s| s.0);
        let mut champion = false;
        // jobs, recorded==replayed, old==new promote, old==new kind, promotes: rec, new, as-rec.
        let mut c = [0usize; 7];
        for (_, jobs) in order {
            let recorded: Vec<bool> = jobs
                .values()
                .map(|h| h[0].verdict == Some(Verdict::Promoted))
                .collect();
            let evals: Vec<JobEval> = jobs
                .iter()
                .map(|((job, cand), heads)| {
                    let mut e = crate::spec::tests::eval_with(
                        champion.then_some("c"),
                        heads.iter().map(|r| head_of(r)).collect(),
                    );
                    e.job_id.clone_from(job);
                    e.candidate = (!cand.is_empty()).then(|| cand.clone());
                    e
                })
                .collect();
            let mut old: Vec<Decision> = evals.iter().map(decide).collect();
            if let Some((i, d)) = (!champion).then(|| bootstrap(&evals)).flatten() {
                old[i] = d;
            }
            one_promotion_per_sweep(&evals, &mut old);
            let sat: Vec<JobEval> = evals.iter().map(saturated).collect();
            let mut new: Vec<Decision> = sat.iter().map(decide_posterior).collect();
            one_promotion_by_posterior(&sat, &mut new);
            let mut as_rec: Vec<Decision> = evals.iter().map(decide_posterior).collect();
            one_promotion_by_posterior(&evals, &mut as_rec);
            for i in 0..evals.len() {
                let (o, n) = (&old[i], &new[i]);
                c[0] += 1;
                c[1] += usize::from(recorded[i] == promotes(o.kind));
                c[2] += usize::from(promotes(o.kind) == promotes(n.kind));
                c[3] += usize::from(o.kind == n.kind);
                c[4] += usize::from(recorded[i]);
                c[5] += usize::from(promotes(n.kind));
                c[6] += usize::from(promotes(as_rec[i].kind));
                if o.kind != n.kind {
                    if std::env::var_os("WATT_SHADOW_VERBOSE").is_some() {
                        println!("DIFF {label} {}\n  old {o:?}\n  new {n:?}", evals[i].job_id);
                    }
                    let why = |d: &Decision| {
                        d.reasons
                            .first()
                            .map(|r| {
                                let r = r.split_once(": ").map_or(r.as_str(), |x| x.1);
                                r.chars()
                                    .map(|c| if c.is_ascii_digit() { '#' } else { c })
                                    .take(80)
                                    .collect::<String>()
                            })
                            .unwrap_or_default()
                    };
                    *table
                        .entry((
                            format!("{:?}", o.kind),
                            format!("{:?}", n.kind),
                            why(o),
                            why(n),
                        ))
                        .or_default() += 1;
                }
            }
            champion |= recorded.iter().any(|p| *p);
        }
        println!(
            "{label}: {} jobs | recorded = replayed decide {} | decide vs posterior: promote-agree {}, \
             kind-agree {} | promotes: recorded {}, posterior {}, posterior as recorded {}",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6]
        );
        for k in 0..7 {
            total[k] += c[k];
        }
    }
    println!("TOTAL {total:?}");
    println!("\nkind diffs (old kind -> new kind | old reason | new reason): count");
    for ((o, nk, wo, wn), n) in &table {
        println!("{n:>4}  {o} -> {nk} | old: {wo} | new: {wn}");
    }
}

/// Real-origin evals (`GET /v1/train/jobs/<id>/eval?candidate=<c>`, one `JobEval` JSON per
/// file in `WATT_SHADOW_EVALS`, named `<model>-<job>-<candidate>.json`), sweep by sweep (job id
/// without its last three digits): `decide` (with `one_promotion_per_sweep`) against
/// [`decide_posterior`] (with [`one_promotion_by_posterior`]) on the evals as recorded, and the
/// recorded verdict from `WATT_SHADOW_LEDGERS` (`<project>-<model>.json`) when given. Evals
/// without `lineage_cutoff_ms` are skipped.
/// `cargo test -p watt-train-schema shadow_evals -- --ignored --nocapture`.
#[test]
#[ignore = "needs WATT_SHADOW_EVALS (eval JSONs from Mission Control)"]
fn shadow_evals() {
    use crate::control::{parse_ledger_rows, LedgerKind, Verdict};
    use crate::spec::{decide, one_promotion_per_sweep};
    use std::collections::{BTreeMap, BTreeSet};
    let dir = std::env::var("WATT_SHADOW_EVALS").expect("WATT_SHADOW_EVALS");
    // (model, job, candidate) -> recorded verdict.
    let mut recorded: BTreeMap<(String, String, String), Verdict> = BTreeMap::new();
    if let Some(ld) = std::env::var_os("WATT_SHADOW_LEDGERS") {
        for f in std::fs::read_dir(ld).unwrap() {
            let rows =
                parse_ledger_rows(&std::fs::read_to_string(f.unwrap().path()).unwrap()).unwrap();
            for r in rows.iter().filter(|r| r.kind == LedgerKind::Experiment) {
                if let (Some(j), Some(v)) = (r.job_id.clone(), r.verdict) {
                    let c = r.candidate.clone().unwrap_or_default();
                    recorded.insert((r.model.clone(), j, c), v);
                }
            }
        }
    }
    // model -> sweep -> evals.
    let mut models: BTreeMap<String, BTreeMap<String, Vec<JobEval>>> = BTreeMap::new();
    let mut skipped = 0usize;
    for f in std::fs::read_dir(&dir).unwrap() {
        let p = f.unwrap().path();
        let Ok(e) = JobEval::from_json(&std::fs::read_to_string(&p).unwrap()) else {
            skipped += 1;
            continue;
        };
        if e.lineage_cutoff_ms.is_none() {
            skipped += 1;
            continue;
        }
        let sweep = e.job_id[..e.job_id.len().saturating_sub(3)].to_string();
        models
            .entry(e.model.clone())
            .or_default()
            .entry(sweep)
            .or_default()
            .push(e);
    }
    println!("skipped (unparseable or no lineage_cutoff_ms): {skipped}");
    let mut diffs: BTreeSet<String> = BTreeSet::new();
    for (model, sweeps) in &models {
        // jobs, promote-agree, kind-agree, promotes: recorded, old, new; heads by origins.
        let mut c = [0usize; 6];
        let mut by_origins: BTreeMap<usize, usize> = BTreeMap::new();
        // leak promotes, unscorable promotes (new), same-bar losses with a proper posterior, of
        // them not rejected (new), all-judged old wins, of them not promoted (new), nothing
        // judged, of them not held (new).
        let mut must = [0usize; 8];
        for evals in sweeps.values() {
            let mut old: Vec<Decision> = evals.iter().map(decide).collect();
            one_promotion_per_sweep(evals, &mut old);
            let mut new: Vec<Decision> = evals.iter().map(decide_posterior).collect();
            one_promotion_by_posterior(evals, &mut new);
            for (i, e) in evals.iter().enumerate() {
                for o in &e.outcomes {
                    *by_origins.entry(o.origins.len()).or_default() += 1;
                }
                let (o, n) = (&old[i], &new[i]);
                let rec = recorded.get(&(
                    model.clone(),
                    e.job_id.clone(),
                    e.candidate.clone().unwrap_or_default(),
                ));
                c[0] += 1;
                c[1] += usize::from(promotes(o.kind) == promotes(n.kind));
                c[2] += usize::from(o.kind == n.kind);
                c[3] += usize::from(rec == Some(&Verdict::Promoted));
                c[4] += usize::from(promotes(o.kind));
                c[5] += usize::from(promotes(n.kind));
                // The must-agree cases, on the real evidence.
                let leak = e.outcomes.iter().any(|h| h.leak_suspected);
                must[0] += usize::from(leak && (promotes(o.kind) || promotes(n.kind)));
                let unscorable = o
                    .reasons
                    .iter()
                    .any(|r| r.starts_with(crate::spec::CHAMPION_UNSCORABLE));
                must[1] += usize::from(unscorable && promotes(n.kind));
                // A loss to the same bar on a head with a proper posterior (enough blocks).
                let same_bar_loss = e.outcomes.iter().any(|h| {
                    h.champion.is_some()
                        && head_deltas(e, h).is_some_and(|(d, _)| origin_posterior(&d).is_some())
                        && o.reasons.iter().any(|r| {
                            r.starts_with(&format!("{}: ", h.name)) && r.contains("does not beat")
                        })
                });
                must[2] += usize::from(same_bar_loss);
                must[3] += usize::from(same_bar_loss && n.kind != DecisionKind::Reject);
                if same_bar_loss && n.kind != DecisionKind::Reject {
                    diffs.insert(format!(
                        "LOSS-NOT-REJECTED {model} {} {}: old [{}], new {:?} [{}]",
                        e.job_id,
                        e.candidate.as_deref().unwrap_or("-"),
                        o.reasons.join(" | "),
                        n.kind,
                        n.reasons.join(" | ")
                    ));
                }
                let all_judged_win = promotes(o.kind) && !old_skipped(o);
                must[4] += usize::from(all_judged_win);
                must[5] += usize::from(all_judged_win && !promotes(n.kind));
                // Nothing judged: no head has a proper posterior and nothing rejects outright.
                let none_judged = !leak
                    && e.outcomes.iter().all(|h| {
                        head_deltas(e, h).is_none_or(|(d, _)| origin_posterior(&d).is_none())
                    });
                must[6] += usize::from(none_judged);
                must[7] += usize::from(none_judged && n.kind != DecisionKind::Hold);
                if promotes(o.kind) != promotes(n.kind) {
                    diffs.insert(format!(
                        "{model} {} {}: recorded {rec:?}, old {:?} [{}], new {:?} [{}]",
                        e.job_id,
                        e.candidate.as_deref().unwrap_or("-"),
                        o.kind,
                        o.reasons.join(" | "),
                        n.kind,
                        n.reasons.join(" | ")
                    ));
                }
            }
        }
        println!(
            "{model}: {} jobs | promote-agree {} | kind-agree {} | promotes: recorded {}, \
             old {}, new {} | heads by origin count {by_origins:?}\n  must-agree: leak promotes \
             {}, unscorable champion promotes {}, same-bar losses {} (new does not reject {}), \
             all-judged old wins {} (new does not promote {}), nothing judged (new not Hold) {}/{}",
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            must[0],
            must[1],
            must[2],
            must[3],
            must[4],
            must[5],
            must[6],
            must[7]
        );
    }
    println!("\npromote disagreements:");
    for d in &diffs {
        println!("{d}");
    }
}
