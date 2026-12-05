//! Synthetic `Mind` champion shared by the allocation-budget test and the criterion bench:
//! a bool outcome head, a number outcome head and an act head over a 2-layer `MinGRU` trunk,
//! plain or with hierarchical memory (groups of 4 threads, a global tier).

use watt_rl_sdk::event::{write_category, Category, Event, EventField, FieldDesc};
use watt_rl_sdk::mind::{Act, Head, Mind};
use watt_train_schema::export as key;
use watt_train_schema::spec::{ActDef, FieldType, OutcomeDef, ProjectSpec, Scope};

/// Trunk width of the fixture champion.
pub const HIDDEN: usize = 64;
/// Distinct entities the fixture cycles through.
pub const ENTITIES: u64 = 256;

#[derive(Clone, Copy)]
pub enum Kind {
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
pub enum Channel {
    Sms,
    Call,
}
impl Category for Channel {
    const VARIANTS: &'static [&'static str] = &["Sms", "Call"];
    fn index(self) -> u16 {
        self as u16
    }
}

pub struct Row {
    pub thread: u64,
    pub ts: i64,
    pub kind: Kind,
    pub amount: f32,
    pub channel: Channel,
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
    fn group(&self) -> Option<u64> {
        Some(self.thread / 4)
    }
}

/// Outcomes `booked` (bool) and `spend` (number), act `reply` (2 choices).
#[must_use]
pub fn spec() -> ProjectSpec {
    let mut events = watt_rl_sdk::event::schema_of::<Row>(0);
    events.kinds = Kind::VARIANTS.iter().map(|s| (*s).to_string()).collect();
    ProjectSpec {
        schema: 1,
        project: "fixture".into(),
        model: "Gen".into(),
        events,
        outcomes: vec![
            OutcomeDef {
                name: "booked".into(),
                query: "occurs(JobBooked).within(7d).at(Inbound)".into(),
                quantiles: Vec::new(),
                live: None,
                scope: None,
            },
            OutcomeDef {
                name: "spend".into(),
                query: "value(amount).sum().within(1d)".into(),
                quantiles: Vec::new(),
                live: None,
                scope: None,
            },
        ],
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
        latency_us: Some(50),
    }
}

fn w(n: usize, s: f32, k: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + k * 11) % 17) as f32 / 17.0 - 0.5) * s)
        .collect()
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

/// Deterministic SDK safetensors champion matching [`spec`].
#[must_use]
pub fn champion() -> Vec<u8> {
    let h = HIDDEN;
    mingru(
        3,
        h,
        w(h * 3, 0.6, 3),
        vec![w(3 * h * h, 0.2, 5), w(3 * h * h, 0.2, 6)],
        vec![
            ("booked", w(2 * h, 0.8, 1), vec![0.0, 0.1]),
            ("spend", w(h, 0.4, 4), vec![0.2]),
            ("reply", w(2 * h, 0.5, 2), vec![0.0, 0.0]),
        ],
    )
}

/// [`champion`] with `memory = hier`: a group tier (`Hg = 32`) and a global tier (`Hb = 16`).
#[must_use]
pub fn champion_hier() -> Vec<u8> {
    let bytes = champion();
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let hdr = std::str::from_utf8(&bytes[8..8 + len]).unwrap().trim_end();
    let mut data = bytes[8 + len..].to_vec();
    let mut meta = format!("\"{}\":\"{}\"", key::MEMORY, key::MEMORY_HIER);
    let mut tensors = String::new();
    for (t, n, k) in [(key::GROUP, 32, 7), (key::GLOBAL, 16, 8)] {
        meta += &format!(
            ",\"{}\":\"{n}\",\"{}\":\"1\"",
            key::tier_hidden(t),
            key::tier_layers(t)
        );
        for (name, shape, s) in [
            (key::tier_enc_weight(t), vec![3, n], 0.6),
            (key::tier_enc_bias(t), vec![n], 0.1),
            (key::tier_mingru_weight(t), vec![n, 3 * n], 0.2),
            (key::tier_mingru_bias(t), vec![3 * n], 0.1),
            (key::fuse_weight(t), vec![n, HIDDEN], 0.2),
        ] {
            let start = data.len();
            data.extend(
                w(shape.iter().product(), s, k)
                    .iter()
                    .flat_map(|v| v.to_le_bytes()),
            );
            let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
            tensors += &format!(
                ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{start},{}]}}",
                dims.join(","),
                data.len()
            );
        }
    }
    let hdr = hdr.replacen(
        "\"__metadata__\":{",
        &format!("\"__metadata__\":{{{meta},"),
        1,
    );
    let hdr = format!("{}{tensors}}}", &hdr[..hdr.len() - 1]);
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(&data);
    out
}

/// The `i`-th event of the fixture stream.
#[must_use]
pub fn row(i: i64) -> Row {
    Row {
        thread: (i as u64) % ENTITIES,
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

/// A runtime over the fixture with every entity's shard built and cache filled.
pub struct Warm {
    pub mind: Mind,
    pub booked: Head,
    pub spend: Head,
    pub reply: Act,
    /// Index of the next event in the stream.
    pub next: i64,
}

#[must_use]
pub fn warm() -> Warm {
    warm_with(&champion())
}

/// [`warm`] on [`champion_hier`], every group and the global tier stepped too.
#[must_use]
pub fn warm_hier() -> Warm {
    let w = warm_with(&champion_hier());
    w.mind.observe_global(&row(0)).unwrap();
    w
}

/// [`warm`] on [`champion`] with `act_mask = "decision"` (`channel` zeroed on `Outbound`).
#[must_use]
pub fn warm_masked() -> Warm {
    let bytes = champion();
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let hdr = std::str::from_utf8(&bytes[8..8 + len]).unwrap().trim_end();
    let meta = format!("\"{}\":\"{}\",", key::ACT_MASK, key::ACT_MASK_DECISION);
    let hdr = hdr.replacen(
        "\"__metadata__\":{",
        &format!("\"__metadata__\":{{{meta}"),
        1,
    );
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(hdr.as_bytes());
    out.extend_from_slice(&bytes[8 + len..]);
    warm_with(&out)
}

fn warm_with(bytes: &[u8]) -> Warm {
    let mind = Mind::new(&spec(), bytes, 4096).unwrap();
    let booked = mind.head("booked").unwrap();
    let spend = mind.head("spend").unwrap();
    let reply = mind.act("reply").unwrap();
    let next = 4 * ENTITIES as i64;
    for i in 0..next {
        mind.observe(&row(i)).unwrap();
    }
    Warm {
        mind,
        booked,
        spend,
        reply,
        next,
    }
}
