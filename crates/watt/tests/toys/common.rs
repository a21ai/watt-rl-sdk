//! What every toy shares: read the tape back the way `watt-train` does, label it, compare
//! with labels from the raw rows, and a lookup-table "fit" over the tape's features (trained on
//! train + val shards, scored on the lockbox) to show the signal is learnable.

use std::collections::HashMap;
use std::path::PathBuf;

use watt::Event;
use watt_rl_sdk::mind::tenant_id;
use watt_rl_sdk::schema::outcome::{EventAccess, Query};
use watt_rl_sdk::schema::score::{HeadLabels, SlotEvent, TapeEvent};
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::tape::{TapeRecordRef, Wt02ShardReader};

pub const MIN: i64 = 60_000;
pub const H: i64 = 60 * MIN;
/// The ASG-size budget for a toy's project code (non-blank lines).
pub const PROJECT_LOC_BUDGET: usize = 40;

/// Non-blank lines between `// ---- project code` and `// ---- end project code` in `src`,
/// printed and checked against [`PROJECT_LOC_BUDGET`].
pub fn project_loc(toy: &str, src: &str) -> usize {
    let n = src
        .lines()
        .skip_while(|l| !l.starts_with("// ---- project code"))
        .skip(1)
        .take_while(|l| !l.starts_with("// ---- end project code"))
        .filter(|l| !l.trim().is_empty())
        .count();
    println!("{toy}: project code {n} lines");
    assert!(n > 0 && n <= PROJECT_LOC_BUDGET, "{toy}: {n} project LOC");
    n
}

/// Deterministic `SplitMix64` for synthetic data.
pub struct Rng(u64);
impl Rng {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.word() % n
    }
    /// Uniform in `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.word() >> 40) as f32 / (1u64 << 24) as f32
    }
}

pub fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("watt_toy_{name}_{}", std::process::id()))
}

/// One decoded tape record.
pub struct Rec {
    pub tenant: u32,
    pub group: Option<u64>,
    pub global: bool,
    pub kind: u16,
    pub ts: i64,
    pub feats: Vec<f32>,
    /// From a lockbox shard (held out from the fit).
    pub lockbox: bool,
}

/// What `watt-train` does: read every shard in tape order. Checks the record counts.
pub fn read_tape(spec: &ProjectSpec, tape: &watt::BuiltTape) -> Vec<Rec> {
    let mut files: Vec<(PathBuf, bool)> = tape
        .train
        .iter()
        .chain(&tape.val)
        .map(|f| (f.clone(), false))
        .chain(tape.lockbox.iter().map(|f| (f.clone(), true)))
        .collect();
    files.sort();
    let mut out = Vec::new();
    for (f, lockbox) in files {
        let bytes = std::fs::read(&f).unwrap();
        let mut r = Wt02ShardReader::new(&bytes).unwrap();
        while let Some(Ok(raw)) = r.next_raw() {
            let rec = TapeRecordRef::decode(raw).unwrap();
            let mut feats = vec![0.0f32; spec.events.obs_dim as usize];
            rec.copy_features_into(&mut feats);
            assert_eq!(rec.action(0), None, "the tape carries no labels");
            out.push(Rec {
                tenant: rec.tenant_id,
                group: rec.group_id(),
                global: rec.is_global(),
                kind: rec.stream_id,
                ts: rec.ts_ms,
                feats,
                lockbox,
            });
        }
    }
    assert_eq!(out.len() as u64, tape.n_train + tape.n_val + tape.n_lockbox);
    assert!(tape.n_lockbox > 0 && out.iter().any(|r| r.lockbox));
    out
}

pub fn tape_events<'a>(spec: &'a ProjectSpec, recs: &'a [Rec]) -> Vec<TapeEvent<'a>> {
    recs.iter()
        .map(|r| TapeEvent {
            tenant: r.tenant,
            group: r.group,
            global: r.global,
            event: SlotEvent {
                schema: &spec.events,
                kind: r.kind,
                ts_ms: r.ts,
                features: &r.feats,
            },
        })
        .collect()
}

/// Per-head labels of the tape, per record (`CompiledSpec::tape_labels`, what `watt-train` does).
pub fn tape_labels(spec: &ProjectSpec, recs: &[Rec], end: i64) -> Vec<HeadLabels> {
    spec.compile()
        .unwrap()
        .tape_labels(&tape_events(spec, recs), end)
}

pub fn outcome(h: &HeadLabels) -> &[Option<f32>] {
    match h {
        HeadLabels::Outcome(l) | HeadLabels::Rank(l) => l,
        other => panic!("not an outcome/rank head: {other:?}"),
    }
}

/// Raw-row view for the reference labels.
struct Raw<'a, E: Event>(&'a E);
impl<E: Event> EventAccess for Raw<'_, E> {
    fn kind(&self) -> &str {
        E::KINDS[usize::from(self.0.kind())]
    }
    fn ts_ms(&self) -> i64 {
        self.0.ts_ms()
    }
    fn category(&self, _f: &str) -> Option<&str> {
        None
    }
    fn number(&self, f: &str) -> Option<f64> {
        let mut slot = vec![0.0f32; E::OBS_DIM];
        self.0.encode(&mut slot);
        let mut off = 0usize;
        for d in E::FIELDS {
            if d.name == f {
                let y = f64::from(slot[off]);
                return Some(y.signum() * (y.abs().exp() - 1.0));
            }
            off += d.width;
        }
        None
    }
}

/// `(tenant, ts, kind)`: unique per record in every toy.
pub type Key = (u32, i64, u16);

/// Reference labels of `q` from the raw rows (each entity's rows in time order).
pub fn reference<E: Event>(rows: &[E], q: &str, end: i64) -> HashMap<Key, Option<f32>> {
    let q = Query::parse(q).unwrap();
    let mut by: HashMap<u64, Vec<&E>> = HashMap::new();
    for r in rows {
        by.entry(r.entity()).or_default().push(r);
    }
    let mut out = HashMap::new();
    for (e, rs) in by {
        let evs: Vec<Raw<'_, E>> = rs.iter().map(|r| Raw(*r)).collect();
        let mut l = vec![None; evs.len()];
        q.evaluate(&evs, end, &mut l);
        for (r, l) in rs.iter().zip(l) {
            let dup = out.insert((tenant_id(e), r.ts_ms(), r.kind()), l);
            assert!(dup.is_none(), "toy keys are unique");
        }
    }
    out
}

/// Tape labels equal the reference labels (relative tolerance for number outcomes).
pub fn assert_labels_match(got: &[Option<f32>], recs: &[Rec], want: &HashMap<Key, Option<f32>>) {
    assert_eq!(got.len(), recs.len());
    for (g, r) in got.iter().zip(recs) {
        let w = want[&(r.tenant, r.ts, r.kind)];
        match (*g, w) {
            (Some(a), Some(b)) => assert!((a - b).abs() < 1e-2 * b.abs().max(1.0), "{a} {b}"),
            (None, None) => {}
            other => panic!("record at {}: {other:?}", r.ts),
        }
    }
}

/// `(labelled, unlabelled)` counts.
pub fn counts<T>(l: &[Option<T>]) -> (usize, usize) {
    let n = l.iter().filter(|x| x.is_some()).count();
    (n, l.len() - n)
}

/// The simplest local fit: a lookup table from the event's (rounded) features to the labels
/// seen there in training; unseen cells fall back to all training labels.
#[derive(Default)]
pub struct Table {
    cells: HashMap<Vec<i32>, Vec<f32>>,
    all: Vec<f32>,
}
impl Table {
    pub fn key(f: &[f32]) -> Vec<i32> {
        f.iter().map(|x| (x * 1000.0).round() as i32).collect()
    }
    pub fn add(&mut self, f: &[f32], y: f32) {
        self.cells.entry(Self::key(f)).or_default().push(y);
        self.all.push(y);
    }
    fn cell(&self, f: &[f32]) -> &[f32] {
        self.cells.get(&Self::key(f)).map_or(&self.all, |c| c)
    }
    pub fn mean(&self, f: &[f32]) -> f32 {
        mean(self.cell(f))
    }
    /// Empirical `q`-quantile of the cell.
    pub fn quantile(&self, f: &[f32], q: f64) -> f32 {
        quantile(self.cell(f), q)
    }
    /// The constant baseline: the `q`-quantile of all training labels.
    pub fn global_quantile(&self, q: f64) -> f32 {
        quantile(&self.all, q)
    }
}

pub fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len().max(1) as f32
}

fn quantile(v: &[f32], q: f64) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(f32::total_cmp);
    s[((s.len() - 1) as f64 * q).round() as usize]
}

/// A synthetic `watt-train` MinGRU safetensors champion for `spec` (the `mind_heads.rs` shape):
/// obs dim from the spec's slot, one `actor.{k}` per head in spec order (bool 2, number
/// `max(1, quantiles)`, act its width, rank 1) and, with `hier = Some((Hg, Hb))`, the
/// `memory = hier` group tier (and global tier when `Hb > 0`).
pub fn champion(spec: &ProjectSpec, hier: Option<(usize, usize)>) -> Vec<u8> {
    use std::fmt::Write as _;
    use watt_rl_sdk::schema::export as key;
    use watt_rl_sdk::schema::outcome::ValueType;
    const HID: usize = 8;
    let obs = spec.input_schema().dim as usize;
    let w = |n: usize, scale: f32, seed: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 37 + seed * 11) % 17) as f32 / 17.0 - 0.5) * scale)
            .collect()
    };
    let heads = spec
        .outcomes
        .iter()
        .map(|o| match Query::parse(&o.query).unwrap().value_type() {
            ValueType::Bool => (2, "binary"),
            ValueType::Number => (o.quantiles.len().max(1), "continuous"),
        });
    let heads: Vec<(usize, &str)> = heads
        .chain(spec.acts.iter().map(|a| (a.width(), "discrete")))
        .chain(spec.ranks.iter().map(|_| (1, "continuous")))
        .collect();
    let mut tensors = vec![
        (
            "enc.weight".to_string(),
            vec![obs, HID],
            w(obs * HID, 0.8, 1),
        ),
        ("enc.bias".into(), vec![HID], w(HID, 0.2, 2)),
        (
            "layers.0.mingru.weight".into(),
            vec![HID, 3 * HID],
            w(3 * HID * HID, 0.5, 3),
        ),
        (
            "layers.0.mingru.bias".into(),
            vec![3 * HID],
            w(3 * HID, 0.1, 4),
        ),
    ];
    for (k, (width, _)) in heads.iter().enumerate() {
        tensors.push((
            key::actor_weight(k),
            vec![HID, *width],
            w(HID * width, 1.5, 5 + k),
        ));
        tensors.push((key::actor_bias(k), vec![*width], w(*width, 0.3, 9 + k)));
    }
    let mut schema = String::new();
    watt_rl_sdk::schema::json::push_esc(&mut schema, &spec.input_schema().to_json());
    let mut extra = vec![(key::INPUT_SCHEMA.to_string(), schema)];
    if let Some((hg, hb)) = hier {
        extra.push((key::MEMORY.to_string(), key::MEMORY_HIER.to_string()));
        for (t, n, seed) in [(key::GROUP, hg, 30), (key::GLOBAL, hb, 40)] {
            extra.push((key::tier_hidden(t), n.to_string()));
            if n == 0 {
                continue;
            }
            extra.push((key::tier_layers(t), "1".into()));
            tensors.push((key::tier_enc_weight(t), vec![obs, n], w(obs * n, 0.8, seed)));
            tensors.push((key::tier_enc_bias(t), vec![n], w(n, 0.2, seed + 1)));
            let mw = w(3 * n * n, 0.5, seed + 2);
            tensors.push((key::tier_mingru_weight(t), vec![n, 3 * n], mw));
            tensors.push((
                key::tier_mingru_bias(t),
                vec![3 * n],
                w(3 * n, 0.1, seed + 3),
            ));
            tensors.push((key::fuse_weight(t), vec![n, HID], w(n * HID, 1.5, seed + 4)));
        }
    }
    let kinds: Vec<&str> = heads.iter().map(|h| h.1).collect();
    let mut hdr = format!(
        "{{\"__metadata__\":{{\"arch\":\"mingru\",\"obs_dim\":\"{obs}\",\"hidden\":\"{HID}\",\
         \"layers\":\"1\",\"loops\":\"1\",\"head_names\":\"{}\",\"head_kinds\":\"{}\"",
        spec.head_names().join(","),
        kinds.join(",")
    );
    for (k, v) in &extra {
        let _ = write!(hdr, ",\"{k}\":\"{v}\"");
    }
    hdr.push('}');
    let mut offset = 0usize;
    for (name, shape, data) in &tensors {
        let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
        let end = offset + data.len() * 4;
        let _ = write!(
            hdr,
            ",\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
            dims.join(",")
        );
        offset = end;
    }
    hdr.push('}');
    let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(hdr.as_bytes());
    for v in tensors.iter().flat_map(|t| &t.2) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
