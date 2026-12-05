//! Shape 4: an act policy with a simulator, `.act(..).scope(Scope::Global).simulator(..)
//! .reward_terms(..).curriculum(..)` (Kestrel-shaped: a trader picks a side; the reward is the
//! P&L the global market stream books in the next 5 minutes).

use std::collections::HashMap;

use watt::{minutes, ms, value, Category, Event, Global, Project, Scope};
use watt_rl_sdk::mind::tenant_id;
use watt_rl_sdk::schema::outcome::Query;
use watt_rl_sdk::schema::score::{act_value, HeadLabels, SlotEvent};

use crate::common::{counts, project_loc, read_tape, tape_events, tmp, Rng, Table, MIN};

// ---- project code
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
#[derive(Event)]
struct Mkt {
    #[watt(entity)]
    trader: u64,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: Mk,
    momentum: f32,
    side: Side,
    pnl: f32,
}
fn trader_project<'a>(
    trades: &'a [Mkt],
    ticks: &'a [Mkt],
) -> Project<&'a [Mkt], Global<&'a [Mkt]>> {
    let pnl = value("pnl").sum().over(minutes(5));
    Project::new("toy-kestrel", "Trader")
        .events(trades)
        .global(ticks)
        .act("side", Mk::Trade, "side", &SIDES, pnl)
        .scope(Scope::Global)
        .simulator("kestrel-amm")
        .reward_terms(&["pnl", "fees"])
        .curriculum("vol", 0.02, 0.005, 0.08)
        .latency(ms(2))
}
const SIDES: [Side; 3] = [Side::Buy, Side::Sell, Side::Flat];
// ---- end project code

/// 3 traders × 4 days, a decision every 30 minutes (traders 7 minutes apart, so reward windows
/// never overlap). Each decision sees a momentum of ±1; the logging policy picks a side
/// uniformly; the market books `±momentum` per minute for 5 minutes on the global stream
/// (+ for Buy, − for Sell, 0 for Flat) plus noise.
fn rows() -> (Vec<Mkt>, Vec<Mkt>) {
    let mut rng = Rng::new(4);
    let mkt = |trader, ts_ms, kind, side, pnl| Mkt {
        trader,
        ts_ms,
        kind,
        momentum: 0.0,
        side,
        pnl,
    };
    let mut book: HashMap<i64, f32> = HashMap::new();
    let mut trades = Vec::new();
    for tr in 1..=3u64 {
        for k in 0..(2 * 24 * 4) {
            let ts = k * 30 * MIN + tr as i64 * 7 * MIN;
            let momentum = if rng.below(2) == 0 { 1.0 } else { -1.0 };
            let side = SIDES[rng.below(3) as usize];
            let dir = [1.0, -1.0, 0.0][usize::from(side.index())];
            for m in 1..=5 {
                *book.entry(ts + m * MIN).or_default() += dir * momentum;
            }
            trades.push(Mkt {
                momentum,
                ..mkt(tr, ts, Mk::Trade, side, 0.0)
            });
        }
    }
    let ticks = (0..(24 * 60 * 4))
        .map(|m| {
            let ts = m * MIN;
            let noise = (rng.unit() - 0.5) * 0.2;
            mkt(
                0,
                ts,
                Mk::Tick,
                Side::Flat,
                book.get(&ts).copied().unwrap_or(0.0) + noise,
            )
        })
        .collect();
    (trades, ticks)
}

#[test]
fn toy_act_sim_global() {
    let loc = project_loc("toy_act_sim_global", include_str!("act_sim_global.rs"));
    let (trades, ticks) = rows();
    let dir = tmp("act");
    let (spec, tape) = trader_project(&trades, &ticks).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.head_names(), vec!["side"]);
    assert_eq!(spec.acts[0].scope, Scope::Global);
    assert_eq!(spec.acts[0].width(), 3);
    let sim = spec.simulator.as_ref().expect("simulator");
    assert_eq!((sim.reward_terms.len(), sim.curriculum.len()), (2, 1));
    assert_eq!(tape.n_entities, 3);

    let recs = read_tape(&spec, &tape);
    assert_eq!(recs.len(), trades.len() + ticks.len());
    assert!(
        recs.iter()
            .all(|r| r.global == (r.kind == Mk::Tick.index())),
        "ticks are global"
    );
    assert!(
        recs.windows(2).all(|w| w[0].ts <= w[1].ts),
        "tape is in time order"
    );
    let tev = tape_events(&spec, &recs);
    let labels = spec.compile().unwrap().tape_labels(&tev, tape.last_ts_ms);
    let HeadLabels::Act(got) = &labels[0] else {
        panic!("act head")
    };

    // Reference from the raw rows: the side taken, and the global pnl in [t, t + 5m] (ticks at
    // the decision's millisecond come after it on the tape).
    let mut want = HashMap::new();
    for t in &trades {
        let w = (tape.last_ts_ms >= t.ts_ms + 5 * MIN).then(|| {
            let r: f32 = ticks
                .iter()
                .filter(|x| x.ts_ms >= t.ts_ms && x.ts_ms <= t.ts_ms + 5 * MIN)
                .map(|x| x.pnl)
                .sum();
            (t.side.index(), r)
        });
        want.insert((tenant_id(t.trader), t.ts_ms), w);
    }
    for (r, g) in recs.iter().zip(got) {
        if r.global {
            assert!(g.is_none(), "ticks are not decisions");
            continue;
        }
        match (g, &want[&(r.tenant, r.ts)]) {
            (Some(g), Some((c, w))) => {
                assert_eq!(g.choice, *c);
                assert!(
                    (g.reward - w).abs() < 1e-3 * w.abs().max(1.0),
                    "{} {w}",
                    g.reward
                );
            }
            (None, None) => {}
            other => panic!("record at {}: {other:?}", r.ts),
        }
    }
    let (labelled, _) = counts(got);
    assert!(
        labelled + 3 >= trades.len() && labelled <= trades.len(),
        "{labelled}"
    );
    // The same query over the entity's own stream (no ticks) reads nothing: scope matters.
    let q = Query::parse(&spec.acts[0].reward).unwrap();
    let own: Vec<SlotEvent<'_>> = tev
        .iter()
        .filter(|t| !t.global && t.tenant == tenant_id(1))
        .map(|t| t.event)
        .collect();
    assert_eq!(q.label_at(&own[0], &own[1..], tape.last_ts_ms), Some(0.0));

    // Fit: per momentum, the side with the best mean training reward; its off-policy (IPS)
    // value on the lockbox vs the best constant side. The policy never sees the side taken.
    let mut table: Vec<Table> = (0..3).map(|_| Table::default()).collect();
    let mut lockbox = Vec::new();
    for (r, g) in recs.iter().zip(got) {
        if let Some(g) = g {
            let state = &r.feats[..1];
            if r.lockbox {
                lockbox.push((state, *g));
            } else {
                table[usize::from(g.choice)].add(state, g.reward);
            }
        }
    }
    let logged: Vec<_> = lockbox.iter().map(|(_, g)| *g).collect();
    let policy: Vec<u16> = lockbox
        .iter()
        .map(|(s, _)| {
            (0..3u16)
                .max_by(|a, b| {
                    table[*a as usize]
                        .mean(s)
                        .total_cmp(&table[*b as usize].mean(s))
                })
                .unwrap_or(2)
        })
        .collect();
    let fit = act_value(&policy, &logged);
    let base = (0..3u16)
        .map(|c| act_value(&vec![c; logged.len()], &logged))
        .fold(f64::MIN, f64::max);
    println!(
        "toy_act_sim_global: loc {loc}, labels side {labelled} of {} decisions, lockbox {} \
         decisions, ips value fit {fit:.3} vs best constant side {base:.3}",
        trades.len(),
        logged.len()
    );
    assert!(fit > base + 0.5, "value {fit} vs {base}");
    let _ = std::fs::remove_dir_all(&dir);
}
