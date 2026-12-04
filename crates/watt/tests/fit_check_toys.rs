//! Fleet-fit-check toys, written exactly as a project would, then checked end to end:
//! derive → spec → label-free tape (groups, global stream) → labels from the tape
//! (`CompiledSpec::tape_labels`, what `watt-train` does) equal labels from the raw rows.

use std::collections::HashMap;
use std::path::PathBuf;

use watt::{factor, hours, minutes, ms, occurs, value, Category, Event, Global, Project, Scope};
use watt_rl_sdk::mind::tenant_id;
use watt_rl_sdk::schema::outcome::Query;
use watt_rl_sdk::schema::score::{ndcg, HeadLabels, SlotEvent, TapeEvent};
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::tape::{TapeRecordRef, Wt02ShardReader};

// ---- toy 3: a ranking (Prism-shaped: clips in a channel, ranked by future views) - project code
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
    views: f32,
}
fn prism_project(rows: &[Clip]) -> Project<&[Clip]> {
    Project::new("toy-prism", "Clips")
        .events(rows)
        .rank(
            "next_clip",
            Feed::Slot,
            Feed::Shown,
            value("views").sum().over(hours(6)),
        )
        .outcome(
            "views_1d",
            value("views")
                .sum()
                .over(hours(24))
                .at(Feed::Shown)
                .quantiles(&[0.1, 0.5, 0.9]),
        )
        .latency(ms(5))
}
// ---- end project code (toy 3: 37 lines) ---------------------------------------------------

// ---- toy 4: act + simulator + global stream (Kestrel-shaped) ---------------------- project code
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Mk {
    Tick,
    Trade,
}
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Side {
    Buy,
    Sell,
    Flat,
}
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Size {
    Small,
    Large,
}
#[derive(Event)]
struct Mkt {
    #[watt(entity)]
    trader: u64,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: Mk,
    side: Side,
    size: Size,
    ret: f32,
}
fn kestrel_project<'a>(
    trades: &'a [Mkt],
    ticks: &'a [Mkt],
) -> Project<&'a [Mkt], Global<&'a [Mkt]>> {
    Project::new("toy-kestrel", "Trader")
        .events(trades)
        .global(ticks)
        .factored_act(
            "trade",
            Mk::Trade,
            &[
                factor("side", &[Side::Buy, Side::Sell, Side::Flat]),
                factor("size", &[Size::Small, Size::Large]),
            ],
            value("ret").sum().over(minutes(5)),
        )
        .scope(Scope::Global)
        .simulator("kestrel-amm")
        .reward_terms(&["pnl", "fees"])
        .curriculum("vol", 0.02, 0.005, 0.08)
        .latency(ms(2))
}
// ---- end project code (toy 4: 50 lines) ---------------------------------------------------

const MIN: i64 = 60_000;
const H: i64 = 60 * MIN;

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("watt_fit_{name}_{}", std::process::id()))
}

/// A decoded tape record: tenant, group, global, kind, ts, features.
type Rec = (u32, Option<u64>, bool, u16, i64, Vec<f32>);

/// What `watt-train` does: read every shard in tape order.
fn read_tape(spec: &ProjectSpec, tape: &watt::BuiltTape) -> Vec<Rec> {
    let mut files: Vec<PathBuf> = tape
        .train
        .iter()
        .chain(&tape.val)
        .chain(&tape.lockbox)
        .cloned()
        .collect();
    files.sort();
    let mut out = Vec::new();
    for f in files {
        let bytes = std::fs::read(&f).unwrap();
        let mut r = Wt02ShardReader::new(&bytes).unwrap();
        while let Some(Ok(raw)) = r.next_raw() {
            let rec = TapeRecordRef::decode(raw).unwrap();
            let mut feats = vec![0.0f32; spec.events.obs_dim as usize];
            rec.copy_features_into(&mut feats);
            assert_eq!(rec.action(0), None, "the tape carries no labels");
            out.push((
                rec.tenant_id,
                rec.group_id(),
                rec.is_global(),
                rec.stream_id,
                rec.ts_ms,
                feats,
            ));
        }
    }
    out
}

fn tape_events<'a>(spec: &'a ProjectSpec, recs: &'a [Rec]) -> Vec<TapeEvent<'a>> {
    recs.iter()
        .map(|(tenant, group, global, kind, ts, f)| TapeEvent {
            tenant: *tenant,
            group: *group,
            global: *global,
            event: SlotEvent {
                schema: &spec.events,
                kind: *kind,
                ts_ms: *ts,
                features: f,
            },
        })
        .collect()
}

/// Reference relevance from the raw rows: the views of the same clip in `(t, t + d]`.
fn raw_views(rows: &[Clip], i: usize, d: i64, end: i64) -> Option<f32> {
    let r = &rows[i];
    (end >= r.ts_ms + d).then(|| {
        rows.iter()
            .filter(|x| x.id == r.id && x.ts_ms > r.ts_ms && x.ts_ms <= r.ts_ms + d)
            .map(|x| x.views)
            .sum()
    })
}

#[test]
fn rank_project_end_to_end() {
    // Every hour each channel opens a slot (a decision) showing 4 fresh clips; each clip then
    // collects views over the next hours.
    let mut rows = Vec::new();
    let mut next_clip = 100u64;
    for h in 0..(24 * 5) {
        for ch in 1..=3u64 {
            let t = h * H;
            rows.push(Clip {
                id: ch,
                channel: Some(ch),
                ts_ms: t,
                kind: Feed::Slot,
                views: 0.0,
            });
            for k in 0..4u64 {
                let id = next_clip;
                next_clip += 1;
                rows.push(Clip {
                    id,
                    channel: Some(ch),
                    ts_ms: t,
                    kind: Feed::Shown,
                    views: 0.0,
                });
                for v in 1..=((id * 7 + k) % 5) as i64 {
                    let views = ((id + ch) % 9) as f32 + 1.0;
                    rows.push(Clip {
                        id,
                        channel: None,
                        ts_ms: t + v * H,
                        kind: Feed::View,
                        views,
                    });
                }
            }
        }
    }
    let dir = tmp("prism");
    let (spec, tape) = prism_project(&rows).build_local(&dir).unwrap();
    assert_eq!(spec.head_names(), vec!["views_1d", "next_clip"]);
    assert_eq!(spec.outcomes[0].quantiles, vec![0.1, 0.5, 0.9]);
    let recs = read_tape(&spec, &tape);
    assert!(
        recs.iter()
            .all(|r| r.1.is_some() == (r.3 != Feed::View.index())),
        "group ids"
    );
    let tev = tape_events(&spec, &recs);
    let compiled = spec.compile().unwrap();
    let labels = compiled.tape_labels(&tev, tape.last_ts_ms);
    let HeadLabels::Rank(rel) = &labels[1] else {
        panic!("rank head")
    };
    let HeadLabels::Outcome(views_1d) = &labels[0] else {
        panic!("outcome head")
    };
    // Reference labels from the raw rows, keyed by (tenant, ts, kind).
    let key = |tenant: u32, ts: i64, kind: u16| (tenant, ts, kind);
    let mut want = HashMap::new();
    for (i, r) in rows.iter().enumerate() {
        let shown = r.kind == Feed::Shown;
        let w = (
            shown
                .then(|| raw_views(&rows, i, 6 * H, tape.last_ts_ms))
                .flatten(),
            shown
                .then(|| raw_views(&rows, i, 24 * H, tape.last_ts_ms))
                .flatten(),
        );
        want.insert(key(tenant_id(r.id), r.ts_ms, r.kind()), w);
    }
    assert_eq!(recs.len(), rows.len());
    for (k, rec) in recs.iter().enumerate() {
        let (r6, r24) = want[&key(rec.0, rec.4, rec.3)];
        for (got, want) in [(rel[k], r6), (views_1d[k], r24)] {
            match (got, want) {
                (Some(a), Some(b)) => assert!((a - b).abs() < 1e-2 * b.max(1.0), "{a} {b}"),
                (None, None) => {}
                other => panic!("record {k}: {other:?}"),
            }
        }
    }
    // Candidate sets: each Shown belongs to its channel's slot opened at the same hour.
    let sets = compiled.rank_sets(0, &tev);
    for (k, s) in sets.iter().enumerate() {
        if recs[k].3 == Feed::Shown.index() {
            let d = s.expect("a candidate has a decision");
            assert_eq!(
                (recs[d].3, recs[d].1, recs[d].4),
                (Feed::Slot.index(), recs[k].1, recs[k].4)
            );
        } else {
            assert!(s.is_none());
        }
    }
    // NDCG over the sets: an oracle ranks perfectly, a reversed oracle does not.
    let rows_of: Vec<usize> = (0..recs.len())
        .filter(|&k| rel[k].is_some() && sets[k].is_some())
        .collect();
    let r: Vec<f32> = rows_of.iter().map(|&k| rel[k].unwrap_or(0.0)).collect();
    let g: Vec<u64> = rows_of
        .iter()
        .map(|&k| sets[k].unwrap_or(0) as u64)
        .collect();
    let neg: Vec<f32> = r.iter().map(|x| -x).collect();
    assert!((ndcg(&r, &r, &g, 10) - 1.0).abs() < 1e-9);
    assert!(ndcg(&neg, &r, &g, 10) < 0.95);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn act_sim_global_project_end_to_end() {
    // Global market ticks every minute; 3 traders decide every 30 minutes.
    let tick = |t: i64| Mkt {
        trader: 0,
        ts_ms: t,
        kind: Mk::Tick,
        side: Side::Flat,
        size: Size::Small,
        ret: ((t / MIN) % 7) as f32 - 3.0,
    };
    let ticks: Vec<Mkt> = (0..(24 * 60 * 4)).map(|m| tick(m * MIN)).collect();
    let mut trades = Vec::new();
    for tr in 1..=3u64 {
        for k in 0..(24 * 2 * 4) {
            let t = k * 30 * MIN + (tr as i64) * MIN;
            let side = [Side::Buy, Side::Sell, Side::Flat][(k as usize + tr as usize) % 3];
            let size = if (k + tr as i64) % 2 == 0 {
                Size::Small
            } else {
                Size::Large
            };
            trades.push(Mkt {
                trader: tr,
                ts_ms: t,
                kind: Mk::Trade,
                side,
                size,
                ret: 0.0,
            });
        }
    }
    let dir = tmp("kestrel");
    let (spec, tape) = kestrel_project(&trades, &ticks).build_local(&dir).unwrap();
    assert_eq!(spec.acts[0].scope, Scope::Global);
    assert_eq!(spec.acts[0].width(), 5);
    assert_eq!(
        spec.simulator.as_ref().map(|s| s.reward_terms.len()),
        Some(2)
    );
    assert_eq!(tape.n_entities, 3);
    let recs = read_tape(&spec, &tape);
    assert_eq!(recs.len(), trades.len() + ticks.len());
    assert!(
        recs.iter().all(|r| r.2 == (r.3 == Mk::Tick.index())),
        "ticks are global"
    );
    assert!(
        recs.windows(2).all(|w| w[0].4 <= w[1].4),
        "tape is in time order"
    );
    let tev = tape_events(&spec, &recs);
    let labels = spec.compile().unwrap().tape_labels(&tev, tape.last_ts_ms);
    let HeadLabels::FactoredAct(got) = &labels[0] else {
        panic!("factored act head")
    };
    // Reference from the raw rows: the joint choice, and the sum of tick returns in (t, t+5m]
    // (ticks at the decision's millisecond come after it on the tape).
    let mut want = HashMap::new();
    for t in &trades {
        let w = (tape.last_ts_ms >= t.ts_ms + 5 * MIN).then(|| {
            let r: f32 = ticks
                .iter()
                .filter(|x| x.ts_ms >= t.ts_ms && x.ts_ms <= t.ts_ms + 5 * MIN)
                .map(|x| x.ret)
                .sum();
            (vec![t.side.index(), t.size.index()], r)
        });
        want.insert((tenant_id(t.trader), t.ts_ms), w);
    }
    let mut n = 0;
    for (k, rec) in recs.iter().enumerate() {
        if rec.2 {
            assert!(got[k].is_none(), "ticks are not decisions");
            continue;
        }
        let g = got[k].as_ref().map(|l| (l.choices.clone(), l.reward));
        match (g, &want[&(rec.0, rec.4)]) {
            (Some((c, r)), Some((wc, wr))) => {
                assert_eq!(&c, wc);
                assert!((r - wr).abs() < 1e-3 * wr.abs().max(1.0), "{r} {wr}");
                n += 1;
            }
            (None, None) => {}
            other => panic!("record {k}: {other:?}"),
        }
    }
    assert!(n > 500);
    // The same query over the entity's own stream (no ticks) would read nothing: scope matters.
    let q = Query::parse(&spec.acts[0].reward).unwrap();
    let own: Vec<SlotEvent<'_>> = tev
        .iter()
        .filter(|t| !t.global && t.tenant == tenant_id(1))
        .map(|t| t.event)
        .collect();
    assert_eq!(q.label_at(&own[0], &own[1..], tape.last_ts_ms), Some(0.0));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_fit_check_declarations_fail_at_spec_time() {
    let rows: Vec<Mkt> = Vec::new();
    let base = || Project::new("toy", "X").events(&rows[..]);
    let err = |p: Project<&[Mkt]>| p.spec::<Mkt>(0).unwrap_err();
    assert!(
        err(base().outcome("q", occurs(Mk::Trade).within(hours(1)).quantiles(&[0.5])))
            .contains("number outcome")
    );
    assert!(err(base().outcome(
        "q",
        value("ret").sum().over(hours(1)).quantiles(&[0.9, 0.1])
    ))
    .contains("increasing"));
    let act = || {
        base().act(
            "a",
            Mk::Trade,
            "side",
            &[Side::Buy],
            value("ret").sum().over(hours(1)),
        )
    };
    assert!(err(act().simulator("")).contains("needs a name"));
    assert!(err(act().simulator("s").curriculum("vol", 2.0, 0.0, 1.0)).contains("lo <= center"));
    assert!(err(base().simulator("s").rank(
        "r",
        Mk::Trade,
        Mk::Tick,
        value("ret").sum().over(hours(1))
    ))
    .contains("responds to acts"));
    assert!(err(base().factored_act(
        "f",
        Mk::Trade,
        &[factor("kind", &[Mk::Tick])],
        value("ret").sum().over(hours(1))
    ))
    .contains("variants"));
}
