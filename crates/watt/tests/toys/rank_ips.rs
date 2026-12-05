//! Shape 3b: a ranking with a logged choice, `.rank(..).chosen(..).propensity(..)` (a node
//! takes one of the jobs offered to it; only the taken job's pay is ever observed).
//!
//! The logging policy prefers the worst job. Plain NDCG labels every candidate (untaken jobs
//! read as pay 0), so it rewards a model that copies the logger; the IPS policy value of a
//! logged-choice rank recovers what a better policy would actually earn.
//!
//! The logged `p` and `taken` are `#[watt(target)]`: on the tape (the labels and the IPS value
//! read them) but never model inputs, so a model cannot copy the logger's pick.

use std::collections::HashMap;

use watt::{hours, ms, value, Category, Event, Mind, Project};
use watt_rl_sdk::schema::outcome::EventAccess;
use watt_rl_sdk::schema::score::ndcg;

use crate::common::{champion, counts, outcome, project_loc, read_tape, tape_events, tmp, Rng, H};

// ---- project code
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Node {
    Free,
    Job,
    Done,
}
#[derive(Event)]
struct Ev {
    #[watt(entity)]
    id: u64,
    #[watt(group)]
    node: Option<u64>,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: Node,
    quality: f32,
    #[watt(target)]
    p: f32,
    #[watt(target)]
    taken: bool,
    pay: f32,
}
fn jobs_project(rows: &[Ev]) -> Project<&[Ev]> {
    Project::new("toy-jobs", "Taker")
        .events(rows)
        .rank(
            "take",
            Node::Free,
            Node::Job,
            value("pay").sum().over(hours(6)),
        )
        .chosen("taken")
        .propensity("p")
        .latency(ms(5))
}
// ---- end project code

/// Jobs per offer, and the logger's probability of taking the worst one (the rest share the
/// remainder equally).
const K: usize = 3;
const WORST: f32 = 0.6;

/// 8 nodes × 10 days: every hour each free node is offered `K` fresh jobs of quality 0-4; the
/// logger takes one (the worst with probability `WORST`), which pays its quality an hour later.
fn rows() -> Vec<Ev> {
    let mut rng = Rng::new(7);
    let mut rows = Vec::new();
    let mut next_id = 1_000u64;
    let ev = |id, node, ts_ms, kind| Ev {
        id,
        node,
        ts_ms,
        kind,
        quality: 0.0,
        p: 0.0,
        taken: false,
        pay: 0.0,
    };
    for h in 0..(24 * 10) {
        for n in 1..=8u64 {
            let ts = h * H;
            rows.push(ev(n, Some(n), ts, Node::Free));
            let q: Vec<u64> = (0..K).map(|_| rng.below(5)).collect();
            let worst = (0..K).min_by_key(|&i| q[i]).unwrap_or(0);
            let prob = |i: usize| {
                if i == worst {
                    WORST
                } else {
                    (1.0 - WORST) / (K - 1) as f32
                }
            };
            let (mut u, mut pick) = (rng.unit(), K - 1);
            for i in 0..K {
                if u < prob(i) {
                    pick = i;
                    break;
                }
                u -= prob(i);
            }
            for (i, &qi) in q.iter().enumerate() {
                let id = next_id;
                next_id += 1;
                rows.push(Ev {
                    quality: qi as f32,
                    p: prob(i),
                    taken: i == pick,
                    ..ev(id, Some(n), ts, Node::Job)
                });
                if i == pick {
                    rows.push(Ev {
                        pay: qi as f32,
                        ..ev(id, None, ts + H, Node::Done)
                    });
                }
            }
        }
    }
    rows
}

#[test]
fn toy_rank_ips() {
    let loc = project_loc("toy_rank_ips", include_str!("rank_ips.rs"));
    let rows = rows();
    let dir = tmp("rank_ips");
    let (spec, tape) = jobs_project(&rows).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.ranks[0].chosen.as_deref(), Some("taken"));
    assert_eq!(spec.ranks[0].propensity.as_deref(), Some("p"));
    assert_eq!(spec.ranks[0].metric(), "act_value");
    let recs = read_tape(&spec, &tape);
    // Target-only fields keep their values on the tape.
    let slot = |f: &str| {
        spec.events
            .fields
            .iter()
            .find(|x| x.name == f)
            .unwrap()
            .slot as usize
    };
    assert!(recs.iter().any(|r| r.feats[slot("p")] > 0.0));
    assert!(recs.iter().any(|r| r.feats[slot("taken")] > 0.5));
    let tev = tape_events(&spec, &recs);
    let compiled = spec.compile().unwrap();
    let labels = compiled.tape_labels(&tev, tape.last_ts_ms);
    let y = outcome(&labels[0]);
    let sets = compiled.rank_sets(0, &tev);

    // Only the taken job of a set is labelled, with its pay.
    let num = |i: usize, f: &str| tev[i].event.number(f).unwrap_or(f64::NAN) as f32;
    let mut per_set: HashMap<usize, (usize, f32, f32)> = HashMap::new(); // labels, max q, worst q
    for (i, s) in sets.iter().enumerate() {
        let Some(d) = s else { continue };
        let e = per_set.entry(*d).or_insert((0, f32::MIN, f32::MAX));
        let q = num(i, "quality");
        (e.1, e.2) = (e.1.max(q), e.2.min(q));
        if let Some(pay) = y[i] {
            assert!(num(i, "taken") > 0.5, "an untaken job is labelled");
            assert!((pay - q).abs() < 1e-3, "pay {pay} vs quality {q}");
            e.0 += 1;
        }
    }
    let judged: Vec<&(usize, f32, f32)> = per_set.values().filter(|s| s.0 == 1).collect();
    assert!(per_set.values().all(|s| s.0 <= 1));
    let (labelled, _) = counts(y);
    assert_eq!(labelled, judged.len());
    assert!(judged.len() > 8 * 24 * 9, "{} judged sets", judged.len());

    // Two fixed policies, as per-position scores: "best" ranks by quality, "copy" by the
    // logger's own probability (it copies the logger's favourite pick).
    let score = |f: &str| -> Vec<f32> {
        (0..tev.len())
            .map(|i| {
                if sets[i].is_some() {
                    num(i, f)
                } else {
                    f32::NAN
                }
            })
            .collect()
    };
    let (best, copy) = (score("quality"), score("p"));
    let (ips_best, rows_best) = compiled.rank_value(0, &tev, y, &best);
    let (ips_copy, rows_copy) = compiled.rank_value(0, &tev, y, &copy);
    let n = judged.len() as f64;
    let true_best = judged.iter().map(|s| f64::from(s.1)).sum::<f64>() / n;
    let true_copy = judged.iter().map(|s| f64::from(s.2)).sum::<f64>() / n;
    let logger = y.iter().flatten().map(|v| f64::from(*v)).sum::<f64>() / n;

    // Plain NDCG over the same sets (no `chosen`: every candidate labelled, untaken = 0).
    let mut plain = spec.clone();
    plain.ranks[0].chosen = None;
    plain.ranks[0].propensity = None;
    let plain = plain.compile().unwrap();
    let all = outcome(&plain.tape_labels(&tev, tape.last_ts_ms)[0]).to_vec();
    let judged_rows: Vec<(usize, f32, u64)> = (0..tev.len())
        .filter_map(|i| Some((i, all[i]?, sets[i]? as u64)))
        .collect();
    let rel: Vec<f32> = judged_rows.iter().map(|r| r.1).collect();
    let groups: Vec<u64> = judged_rows.iter().map(|r| r.2).collect();
    let ndcg_of = |s: &[f32]| {
        let p: Vec<f32> = judged_rows.iter().map(|r| s[r.0]).collect();
        ndcg(&p, &rel, &groups, 0)
    };
    let (ndcg_best, ndcg_copy) = (ndcg_of(&best), ndcg_of(&copy));
    println!(
        "toy_rank_ips: loc {loc}, {} judged sets, logger mean pay {logger:.3}; IPS best \
         {ips_best:.3} (true {true_best:.3}, {rows_best} matched) vs copy {ips_copy:.3} (true \
         {true_copy:.3}, {rows_copy} matched); plain NDCG best {ndcg_best:.3} vs copy \
         {ndcg_copy:.3}",
        judged.len()
    );
    // IPS recovers the better policy's value and ranks it above copying the logger ...
    assert!(
        (ips_best - true_best).abs() < 0.1 * true_best,
        "IPS {ips_best} vs true {true_best}"
    );
    assert!(
        (ips_copy - true_copy).abs() < 0.1 * true_best,
        "IPS {ips_copy} vs true {true_copy}"
    );
    assert!(ips_best > ips_copy + 1.0 && ips_best > logger + 1.0);
    // ... while plain NDCG prefers the copy, which earns far less.
    assert!(
        ndcg_copy > ndcg_best,
        "ndcg copy {ndcg_copy} vs best {ndcg_best}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// `p` and `taken` are not model inputs: the spec marks them target-only (and warns about
/// neither), the observation mask zeroes them on every kind, and the served model's outputs
/// are bit-identical whether they are filled or zeroed (while zeroing an input changes them).
#[test]
fn toy_rank_ips_targets_are_not_inputs() {
    let rows = rows();
    let spec = jobs_project(&rows).spec::<Ev>(0).unwrap();
    let field = |f: &str| spec.events.fields.iter().find(|x| x.name == f).unwrap();
    assert!(field("p").is_target() && field("taken").is_target());
    assert!(!field("quality").is_target() && field("quality").target_only.is_none());
    assert!(
        spec.target_warnings().is_empty(),
        "{:?}",
        spec.target_warnings()
    );
    assert!(spec.to_json().contains("\"target_only\":true"));

    // Unmarked, the same spec warns about both label fields.
    let mut unmarked = spec.clone();
    for f in &mut unmarked.events.fields {
        f.target_only = None;
    }
    let w = unmarked.target_warnings();
    assert_eq!(w.len(), 2, "{w:?}");
    assert!(w[0].contains("`taken`") && w[1].contains("`p`"), "{w:?}");

    // Targets take no input column: the model input is `quality` (and the other inputs) only,
    // gathered by name from the tape, which keeps every field.
    let input = spec.input_schema();
    assert!(input
        .fields
        .iter()
        .all(|f| f.name != "p" && f.name != "taken"));
    assert!(input.fields.iter().any(|f| f.name == "quality"));
    let map = watt_rl_sdk::schema::input::ColumnMap::new(&input, &spec.events);
    let job = rows.iter().find(|r| r.taken).unwrap();
    let mut x = vec![0.0f32; spec.events.obs_dim as usize];
    job.encode(&mut x);
    assert!(x[field("p").slot as usize] > 0.0 && x[field("taken").slot as usize] == 1.0);
    let mut cols = vec![9.0f32; input.dim as usize];
    map.gather(&x, &mut cols);
    let q = input.fields.iter().find(|f| f.name == "quality").unwrap();
    assert_eq!(cols[q.col as usize], x[field("quality").slot as usize]);
    assert_eq!(input.dim + 2, spec.events.obs_dim);

    // Served: identical with the targets filled or zeroed, different with an input zeroed.
    let bytes = champion(&spec, None);
    let run = |edit: &dyn Fn(&Ev) -> Ev| -> Vec<u32> {
        let mind = Mind::new(&spec, &spec, &bytes, 1024).unwrap();
        let head = mind.head("take").unwrap();
        rows.iter()
            .take(2000)
            .map(|r| {
                let e = edit(r);
                mind.observe(&e).unwrap();
                mind.p(head, e.entity()).unwrap_or(f32::NAN).to_bits()
            })
            .collect()
    };
    let copy = |r: &Ev| Ev { node: r.node, ..*r };
    let filled = run(&copy);
    let zeroed = run(&|r: &Ev| Ev {
        p: 0.0,
        taken: false,
        ..copy(r)
    });
    assert_eq!(
        filled, zeroed,
        "a target-only field moved the model's output"
    );
    let input_zeroed = run(&|r: &Ev| Ev {
        quality: 0.0,
        ..copy(r)
    });
    assert_ne!(filled, input_zeroed, "the check cannot see an input change");
}
