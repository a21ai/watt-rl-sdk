//! `Mind` hot path gates: 0 allocations per `observe` / `p` / `choose` after warm-up, and
//! p99 latency under the declared budget for a small model.

use std::alloc::System;
use std::time::Instant;

use watt_alloc_count::{assert_installed, count as count_allocs, Counting};
use watt_rl_sdk::event::{write_category, Category, Event, EventField, FieldDesc};
use watt_rl_sdk::mind::Mind;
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
        },
        FieldDesc {
            name: "channel",
            ty: FieldType::Category,
            width: 2,
            variants: || Channel::VARIANTS,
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
        }],
        ranks: Vec::new(),
        simulator: None,
        latency_us: Some(1000),
    }
}

fn champion(hidden: usize, scale: f32) -> Vec<u8> {
    let w = |n: usize, s: f32, k: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + k * 11) % 17) as f32 / 17.0 - 0.5) * s)
            .collect()
    };
    mingru(
        3,
        hidden,
        w(hidden * 3, 0.6, 3),
        vec![
            w(3 * hidden * hidden, 0.2, 5),
            w(3 * hidden * hidden, 0.2, 6),
        ],
        vec![
            ("alert", w(2 * hidden, scale, 1), vec![0.0, 0.1]),
            ("reply", w(2 * hidden, 0.5, 2), vec![0.0, 0.0]),
        ],
    )
}

/// A `watt-train` MinGRU safetensors champion (every weight `[in, out]`, no critic): `obs`
/// inputs, trunk width `h`, one `layers.{l}` per entry of `layers` and one discrete
/// `actor.{k}` per `(name, weight, bias)` head.
fn mingru(
    obs: usize,
    h: usize,
    enc: Vec<f32>,
    layers: Vec<Vec<f32>>,
    heads: Vec<(&str, Vec<f32>, Vec<f32>)>,
) -> Vec<u8> {
    use std::fmt::Write as _;
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("enc.weight".into(), vec![obs, h], enc),
        ("enc.bias".into(), vec![h], vec![0.0; h]),
    ];
    let n_layers = layers.len();
    for (l, lw) in layers.into_iter().enumerate() {
        tensors.push((format!("layers.{l}.mingru.weight"), vec![h, 3 * h], lw));
        tensors.push((
            format!("layers.{l}.mingru.bias"),
            vec![3 * h],
            vec![0.0; 3 * h],
        ));
    }
    let names: Vec<&str> = heads.iter().map(|x| x.0).collect();
    let kinds = vec!["discrete"; heads.len()].join(",");
    for (k, (_, wt, b)) in heads.into_iter().enumerate() {
        tensors.push((format!("actor.{k}.weight"), vec![h, b.len()], wt));
        tensors.push((format!("actor.{k}.bias"), vec![b.len()], b));
    }
    let mut hdr = format!(
        "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"{obs}\",\"hidden\":\"{h}\",\"layers\":\"{n_layers}\",\"loops\":\"1\",\"head_names\":\"{}\",\"head_kinds\":\"{kinds}\"}}",
        names.join(",")
    );
    let mut off = 0usize;
    for (name, shape, data) in &tensors {
        let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
        let end = off + 4 * data.len();
        let _ = write!(
            hdr,
            ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
            dims.join(",")
        );
        off = end;
    }
    hdr.push('}');
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(hdr.as_bytes());
    for (_, _, data) in &tensors {
        out.extend(data.iter().flat_map(|v| v.to_le_bytes()));
    }
    out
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
fn handles_heads_hot_swap_and_ring() {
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
    let g = mind.install(&champion(8, -0.8), None).unwrap();
    assert_eq!(mind.generation(), g);
    mind.observe(&row(1, 10)).unwrap();
    assert!(mind.p(alert, 2).is_none(), "states restart on install");
    // A champion whose heads do not match the spec is refused.
    let mut bad = spec();
    bad.acts.clear();
    assert!(Mind::new(&bad, &champion(8, 0.8), 64).is_err());
    let mut samples = Vec::new();
    mind.drain(&mut samples);
    assert_eq!(samples.len(), 3);
    assert_eq!(samples[2].generation, g);
    samples.clear();
    mind.drain(&mut samples);
    assert!(samples.is_empty());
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
    let cands: Vec<Row> = (0..8).map(|k| row(k, entities)).collect();
    let mut cand_scores = [0.0f32; 8];
    let mut i = 4 * entities as i64;
    let ((), allocs) = count_allocs(|| {
        for _ in 0..2000 {
            let r = row(i, entities);
            mind.observe(&r).unwrap();
            let _ = mind.p(alert, r.thread);
            let _ = mind.choose(reply, r.thread, &mut scores);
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
