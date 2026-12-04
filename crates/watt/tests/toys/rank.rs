//! Shape 3: a ranking, `.rank(..)` (Prism-shaped: clips shown in a channel's slot, ranked by
//! the views they collect).

use watt::{hours, ms, value, Category, Event, Project};
use watt_rl_sdk::schema::score::ndcg;

use crate::common::{
    assert_labels_match, counts, outcome, project_loc, read_tape, reference, tape_events, tmp, Rng,
    Table, H,
};

// ---- project code
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Feed {
    Slot,
    Shown,
    View,
}
#[derive(Event)]
struct Clip {
    #[watt(entity)]
    id: u64,
    #[watt(group)]
    channel: Option<u64>,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: Feed,
    buzz: f32,
    views: f32,
}
fn clips_project(rows: &[Clip]) -> Project<&[Clip]> {
    Project::new("toy-prism", "Clips")
        .events(rows)
        .rank(
            "next_clip",
            Feed::Slot,
            Feed::Shown,
            value("views").sum().over(hours(6)),
        )
        .latency(ms(5))
}
// ---- end project code

/// 3 channels × 5 days: every hour each channel opens a slot showing 4 fresh clips. A clip's
/// buzz (0-4, on the Shown event) sets how many view events it collects in the next hours.
fn rows() -> Vec<Clip> {
    let mut rng = Rng::new(3);
    let mut rows = Vec::new();
    let mut next_id = 100u64;
    for h in 0..(24 * 5) {
        for ch in 1..=3u64 {
            let ts_ms = h * H;
            let clip = |id, channel, ts_ms, kind| Clip {
                id,
                channel,
                ts_ms,
                kind,
                buzz: 0.0,
                views: 0.0,
            };
            rows.push(clip(ch, Some(ch), ts_ms, Feed::Slot));
            for _ in 0..4 {
                let id = next_id;
                next_id += 1;
                let buzz = rng.below(5);
                rows.push(Clip {
                    buzz: buzz as f32,
                    ..clip(id, Some(ch), ts_ms, Feed::Shown)
                });
                for v in 1..=(buzz + rng.below(2)) as i64 {
                    rows.push(Clip {
                        views: (1 + rng.below(3)) as f32,
                        ..clip(id, None, ts_ms + v * H, Feed::View)
                    });
                }
            }
        }
    }
    rows
}

#[test]
fn toy_rank() {
    let loc = project_loc("toy_rank", include_str!("rank.rs"));
    let rows = rows();
    let dir = tmp("rank");
    let (spec, tape) = clips_project(&rows).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.head_names(), vec!["next_clip"]);
    let recs = read_tape(&spec, &tape);
    assert_eq!(recs.len(), rows.len());
    assert!(
        recs.iter()
            .all(|r| r.group.is_some() == (r.kind != Feed::View.index())),
        "group ids"
    );
    let tev = tape_events(&spec, &recs);
    let compiled = spec.compile().unwrap();
    let labels = compiled.tape_labels(&tev, tape.last_ts_ms);
    let rel = outcome(&labels[0]);

    // Relevance only at candidates, equal to the raw-row query at the candidate.
    let mut want = reference(&rows, &spec.ranks[0].relevance, tape.last_ts_ms);
    for r in &recs {
        if r.kind != Feed::Shown.index() {
            want.insert((r.tenant, r.ts, r.kind), None);
        }
    }
    assert_labels_match(rel, &recs, &want);
    let n_shown = rows.iter().filter(|r| r.kind == Feed::Shown).count();
    let (labelled, _) = counts(rel);
    assert!(
        labelled <= n_shown && labelled + 6 * 3 * 4 >= n_shown,
        "{labelled}/{n_shown}"
    );

    // Candidate sets: each Shown belongs to its channel's slot opened at the same hour.
    let sets = compiled.rank_sets(0, &tev);
    for (r, s) in recs.iter().zip(&sets) {
        if r.kind == Feed::Shown.index() {
            let d = &recs[s.expect("a candidate has a decision")];
            assert_eq!((d.kind, d.group, d.ts), (Feed::Slot.index(), r.group, r.ts));
        } else {
            assert!(s.is_none());
        }
    }

    // Fit: NDCG of the lookup table on lockbox slots vs random scores (chance) and the oracle.
    let mut table = Table::default();
    let mut rng = Rng::new(33);
    let (mut fit, mut chance, mut ys, mut groups) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for ((r, l), s) in recs.iter().zip(rel).zip(&sets) {
        match (l, s, r.lockbox) {
            (Some(y), Some(_), false) => table.add(&r.feats, *y),
            (Some(y), Some(d), true) => {
                fit.push(table.mean(&r.feats));
                chance.push(rng.unit());
                ys.push(*y);
                groups.push(*d as u64);
            }
            _ => {}
        }
    }
    let oracle = ndcg(&ys, &ys, &groups, 0);
    let fit = ndcg(&fit, &ys, &groups, 0);
    let chance = ndcg(&chance, &ys, &groups, 0);
    println!(
        "toy_rank: loc {loc}, labels next_clip {labelled} of {n_shown} candidates, lockbox {} \
         rows, ndcg fit {fit:.3} vs chance {chance:.3} (oracle {oracle:.3})",
        ys.len()
    );
    assert!((oracle - 1.0).abs() < 1e-9);
    assert!(fit > chance + 0.05, "ndcg {fit} vs {chance}");
    let _ = std::fs::remove_dir_all(&dir);
}
