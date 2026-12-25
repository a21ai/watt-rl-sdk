//! `Mind` hot path gates: 0 allocations per `observe` / `p` / `choose` after warm-up, and
//! p99 latency under the declared budget for a small model.

use std::alloc::System;
use std::time::Instant;

use watt_alloc_count::{assert_installed, count as count_allocs, Counting};
use watt_rl_sdk::event::{write_category, Category, Event, EventField, FieldDesc};
use watt_rl_sdk::mind::Mind;
use watt_rl_sdk::{DecisionHead, HeadKind, MultiHeadPolicy, Rng};
use watt_train_schema::spec::{ActDef, FieldType, OutcomeDef, ProjectSpec, Scope};

#[global_allocator]
static ALLOC: Counting<System> = Counting(System);

#[derive(Clone, Copy)]
enum Kind {
    Inbound,
    Outbound,
    JobBooked,
}
impl Category for Kind {
    const VARIANTS: &'static [&'static str] = &["Inbound", "Outbound", "JobBooked"];
    fn index(self) -> u16 {
        self as u16
    }
}
#[derive(Clone, Copy)]
enum Channel {
    Sms,
    Call,
}
impl Category for Channel {
    const VARIANTS: &'static [&'static str] = &["Sms", "Call"];
    fn index(self) -> u16 {
        self as u16
    }
}

struct Row {
    thread: u64,
    ts: i64,
    kind: Kind,
    amount: f32,
    channel: Channel,
}
impl Event for Row {
    const FIELDS: &'static [FieldDesc] = &[
        FieldDesc {
            name: "amount",
            ty: FieldType::Number,
            width: 1,
            variants: <f32 as EventField>::variants,
            target: false,
        },
        FieldDesc {
            name: "channel",
            ty: FieldType::Category,
            width: 2,
            variants: || Channel::VARIANTS,
            target: false,
        },
    ];
    const KINDS: &'static [&'static str] = Kind::VARIANTS;
    const OBS_DIM: usize = 3;
    fn entity(&self) -> u64 {
        self.thread
    }
    fn ts_ms(&self) -> i64 {
        self.ts
    }
    fn kind(&self) -> u16 {
        self.kind.index()
    }
    fn encode(&self, slot: &mut [f32]) {
        self.amount.write(&mut slot[0..1]);
        write_category(self.channel, &mut slot[1..3]);
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        None
    }
}

fn spec() -> ProjectSpec {
    let mut events = watt_rl_sdk::event::schema_of::<Row>(0);
    events.kinds = Kind::VARIANTS.iter().map(|s| (*s).to_string()).collect();
    ProjectSpec {
        schema: 1,
        project: "toy".into(),
        model: "Gen".into(),
        events,
        outcomes: vec![OutcomeDef {
            name: "alert".into(),
            query: "occurs(JobBooked).within(7d).at(Inbound)".into(),
            quantiles: Vec::new(),
            live: None,
            scope: None,
            critical: None,
        }],
        acts: vec![ActDef {
            name: "reply".into(),
            kind: "Outbound".into(),
            field: "channel".into(),
            choices: vec!["Sms".into(), "Call".into()],
            factors: Vec::new(),
            reward: "occurs(JobBooked).within(1d)".into(),
            scope: Scope::Entity,
            propensity: None,
            critical: None,
            counterfactual_rewards: Vec::new(),
            ensemble_beta: None,
        }],
        ranks: Vec::new(),
        simulator: None,
        latency_us: Some(1000),
        rows: None,
        explore_eps: None,
        ensemble_k: None,
        ensemble_beta: None,
    }
}

fn champion_with_heads(hidden: usize, heads: Vec<DecisionHead>) -> Vec<u8> {
    let w = |n: usize, s: f32, k: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + k * 11) % 17) as f32 / 17.0 - 0.5) * s)
            .collect()
    };
    MultiHeadPolicy::new(
        3,
        hidden,
        2,
        w(hidden * 3, 0.6, 3),
        vec![0.0; hidden],
        vec![
            w(3 * hidden * hidden, 0.2, 5),
            w(3 * hidden * hidden, 0.2, 6),
        ],
        vec![vec![0.0; 3 * hidden], vec![0.0; 3 * hidden]],
        heads,
        Vec::new(),
        0.0,
    )
    .unwrap()
    .to_safetensors_bytes(&spec().input_schema())
}

fn champion(hidden: usize, scale: f32) -> Vec<u8> {
    let w = |n: usize, s: f32, k: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + k * 11) % 17) as f32 / 17.0 - 0.5) * s)
            .collect()
    };
    let heads = vec![
        DecisionHead::with_kind(
            "alert",
            HeadKind::BinarySigmoid,
            2,
            hidden,
            w(2 * hidden, scale, 1),
            vec![0.0, 0.1],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "reply",
            HeadKind::Discrete,
            2,
            hidden,
            w(2 * hidden, 0.5, 2),
            vec![0.0, 0.0],
        )
        .unwrap(),
    ];
    champion_with_heads(hidden, heads)
}

fn row(i: i64, entities: u64) -> Row {
    Row {
        thread: (i as u64) % entities,
        ts: i * 1000,
        kind: match i % 5 {
            0 => Kind::Outbound,
            4 => Kind::JobBooked,
            _ => Kind::Inbound,
        },
        amount: (i % 7) as f32,
        channel: if i % 2 == 0 {
            Channel::Sms
        } else {
            Channel::Call
        },
    }
}

#[test]
fn handles_heads_hot_swap_and_stats() {
    let mind = Mind::new(&spec(), &champion(8, 0.8), 64).unwrap();
    let alert = mind.head("alert").unwrap();
    let reply = mind.act("reply").unwrap();
    assert!(mind.head("reply").is_none() && mind.act("alert").is_none());
    assert_eq!(mind.p(alert, 1), None, "unknown entity");
    mind.observe(&row(1, 10)).unwrap();
    let p1 = mind.p(alert, 1).unwrap();
    assert!((0.0..=1.0).contains(&p1));
    let mut scores = [0.0f32; 2];
    assert!(mind.choose(reply, 1, &mut scores).is_some());
    // Recurrent: the same event again moves the prediction.
    let mut r = row(1, 10);
    r.ts = 2000;
    mind.observe(&r).unwrap();
    assert!((mind.p(alert, 1).unwrap() - p1).abs() > 1e-7);
    // Hot swap restarts state.
    let g = mind.install(&champion(8, -0.8)).unwrap();
    assert_eq!(mind.generation(), g);
    mind.observe(&row(1, 10)).unwrap();
    assert!(mind.p(alert, 2).is_none(), "states restart on install");
    // Bad checkpoint is refused and increments install_err.
    assert!(mind.install(b"junk").is_err());
    assert!(Mind::new(&spec(), b"junk", 64).is_err());
    let stats = mind.stats();
    assert_eq!(stats.generation, g);
    assert_eq!(stats.events_observed, 3);
    assert_eq!(stats.install_ok, 1);
    assert_eq!(stats.install_err, 1);
    assert!(stats.last_install_ms > 0);
}

#[test]
fn hot_reload_adds_removes_and_reorders_heads_with_zero_downtime() {
    let h = 8;
    let w = |n: usize, s: f32, k: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + k * 11) % 17) as f32 / 17.0 - 0.5) * s)
            .collect()
    };
    let head_alert = |scale: f32| {
        DecisionHead::with_kind(
            "alert",
            HeadKind::BinarySigmoid,
            2,
            h,
            w(2 * h, scale, 1),
            vec![0.0, 0.1],
        )
        .unwrap()
    };
    let head_reply = || {
        DecisionHead::with_kind(
            "reply",
            HeadKind::Discrete,
            2,
            h,
            w(2 * h, 0.5, 2),
            vec![0.0, 0.0],
        )
        .unwrap()
    };
    let head_rank = || {
        DecisionHead::with_kind("score", HeadKind::Rank, 1, h, w(h, 0.9, 7), vec![0.25]).unwrap()
    };

    // Gen 1: [alert, reply]
    let mind = Mind::open(&spec().events, &champion(h, 0.8), 64).unwrap();
    let alert = mind.head("alert").unwrap();
    let reply = mind.act("reply").unwrap();
    assert!(mind.head("score").is_none());
    mind.observe(&row(1, 10)).unwrap();
    assert!(mind.p(alert, 1).is_some());

    // Gen 2: reordered + added head [reply, score, alert] via install_with_warmup
    let gen2_bytes = champion_with_heads(h, vec![head_reply(), head_rank(), head_alert(-0.8)]);
    let recent = [row(1, 10), row(2, 10)];
    let g2 = mind.install_with_warmup(&gen2_bytes, &recent).unwrap();
    assert_eq!(g2, 2);
    // Pre-warmed: immediately readable without observing another live event!
    let score = mind.head("score").unwrap();
    assert_eq!(mind.head("alert"), Some(alert), "stable handle index");
    assert_eq!(mind.act("reply"), Some(reply), "stable handle index");
    assert!(mind.p(alert, 1).is_some());
    assert!(mind.p(score, 1).is_some());
    assert!(mind.choose(reply, 2, &mut [0.0; 2]).is_some());

    // Gen 3: drop `alert`, keep [score, reply]
    let gen3_bytes = champion_with_heads(h, vec![head_rank(), head_reply()]);
    let g3 = mind.install(&gen3_bytes).unwrap();
    assert_eq!(g3, 3);
    assert!(mind.head("alert").is_none());
    assert_eq!(mind.head("score"), Some(score));
    assert_eq!(mind.act("reply"), Some(reply));
    mind.observe(&row(1, 10)).unwrap();
    assert!(mind.p(alert, 1).is_none(), "dropped head reads None");
    assert!(mind.p(score, 1).is_some());
    assert!(mind.choose(reply, 1, &mut [0.0; 2]).is_some());
}

#[test]
fn bounded_slab_evicts() {
    // 16 shards × 1 slot.
    let mind = Mind::new(&spec(), &champion(8, 0.8), 16).unwrap();
    let alert = mind.head("alert").unwrap();
    for i in 0..1000 {
        mind.observe(&row(i, 1000)).unwrap();
    }
    let live = (0..1000u64).filter(|e| mind.p(alert, *e).is_some()).count();
    assert!(live <= 16, "{live}");
}

#[test]
fn zero_allocations_and_latency_after_warmup() {
    assert_installed();
    let hidden = 64;
    let mind = Mind::new(&spec(), &champion(hidden, 0.8), 4096).unwrap();
    let alert = mind.head("alert").unwrap();
    let reply = mind.act("reply").unwrap();
    let entities = 256u64;
    for i in 0..4 * entities as i64 {
        mind.observe(&row(i, entities)).unwrap();
    }
    let mut scores = [0.0f32; 2];
    let mut probs = [0.0f32; 2];
    let mut rng = Rng::from_seed(42);
    let cands: Vec<Row> = (0..8).map(|k| row(k, entities)).collect();
    let mut cand_scores = [0.0f32; 8];
    let mut i = 4 * entities as i64;
    let ((), allocs) = count_allocs(|| {
        for _ in 0..2000 {
            let r = row(i, entities);
            mind.observe(&r).unwrap();
            let _ = mind.p(alert, r.thread);
            let _ = mind.choose(reply, r.thread, &mut scores);
            let _ = mind.decide(reply, r.thread, 0.1, &mut rng, &mut probs);
            let n = mind.score_candidates(r.thread, &cands, alert, &mut cand_scores);
            assert_eq!(n.ok(), Some(8));
            i += 1;
        }
    });
    assert_eq!(allocs, 0, "hot path allocated");

    let mut lat: Vec<u128> = Vec::with_capacity(2000);
    for _ in 0..2000 {
        let r = row(i, entities);
        let t = Instant::now();
        mind.observe(&r).unwrap();
        let _ = mind.p(alert, r.thread);
        lat.push(t.elapsed().as_micros());
        i += 1;
    }
    lat.sort_unstable();
    let p50 = lat[lat.len() / 2];
    let p99 = lat[lat.len() * 99 / 100];
    // H=64 MinGRU L2: well under 200µs optimized; debug builds get 10×.
    let budget = if cfg!(debug_assertions) { 2000 } else { 200 };
    eprintln!("mind H{hidden}: p50 {p50}µs p99 {p99}µs");
    assert!(p99 < budget, "p99 {p99}µs >= {budget}µs");
}

#[test]
fn empty_cold_start_is_zero_alloc_and_installs_gen1() {
    assert_installed();
    let mind = Mind::empty(&spec().events, 64);
    assert_eq!(mind.generation(), 0);
    assert!(mind.head("alert").is_none());
    assert!(mind.act("reply").is_none());
    // Grab handles from a dummy champion just to prove even pre-held handles return None safely.
    let probe = Mind::new(&spec(), &champion(8, 0.8), 16).unwrap();
    let alert = probe.head("alert").unwrap();
    let reply = probe.act("reply").unwrap();

    let mut scores = [0.0f32; 2];
    let mut probs = [0.0f32; 2];
    let mut rng = Rng::from_seed(7);
    let offers = [row(1, 10), row(2, 10)];
    let ((), allocs) = count_allocs(|| {
        for i in 0..100 {
            let r = row(i, 10);
            mind.observe(&r).unwrap();
            assert!(mind.p(alert, r.thread).is_none());
            assert!(mind.choose(reply, r.thread, &mut scores).is_none());
            assert!(mind
                .decide(reply, r.thread, 0.1, &mut rng, &mut probs)
                .is_none());
            assert_eq!(
                mind.rank(alert, None, &offers, 0.1, &mut rng).unwrap(),
                None
            );
        }
    });
    assert_eq!(allocs, 0, "empty cold-start hot path allocated");
    assert_eq!(mind.stats().events_observed, 0);

    // Hot-swap Gen 1 seamlessly with zero downtime (as ChampionWatcher::attach does).
    let g1 = mind.install(&champion(8, 0.8)).unwrap();
    assert_eq!(g1, 1);
    assert_eq!(mind.stats().install_ok, 1);
    let alert = mind.head("alert").unwrap();
    let reply = mind.act("reply").unwrap();
    mind.observe(&row(1, 10)).unwrap();
    assert!(mind.p(alert, 1).is_some());
    assert!(mind.decide(reply, 1, 0.1, &mut rng, &mut probs).is_some());
    assert!(mind
        .rank(alert, None, &offers, 0.1, &mut rng)
        .unwrap()
        .is_some());
}
