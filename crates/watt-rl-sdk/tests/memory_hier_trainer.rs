//! `memory = hier` parity with `watt-train`'s own forward: the trainer exported
//! `fixtures/golden/memory_hier_trainer/trainer_fixture.json` (MinGRU, 2 layers, `loops = 2`,
//! event tokens, group + global tiers on the augmented tier input). The test builds the
//! champion from its `metadata` + `tensors`, replays its `records` through [`Mind::observe`]
//! (global records route to `observe_global`) and checks every head's logits after each
//! non-global record within the fixture's tolerance.

use std::path::Path;

use watt_rl_sdk::event::{Event, FieldDesc};
use watt_rl_sdk::mind::Mind;
use watt_train_schema::json::{self, Value};
use watt_train_schema::spec::{ActDef, EventSchema, FieldSpec, FieldType, ProjectSpec, Scope};

#[path = "support/champion.rs"]
mod support;
use support::{safetensors, Tensor};

const OBS: usize = 3;

struct Rec {
    tenant: u64,
    group: Option<u64>,
    global: bool,
    ts: i64,
    stream: u16,
    features: [f32; OBS],
    emb: (f32, Vec<i8>),
}

impl Event for Rec {
    const FIELDS: &'static [FieldDesc] = &[];
    const KINDS: &'static [&'static str] = &["s0", "s1", "s2"];
    const OBS_DIM: usize = OBS;
    fn entity(&self) -> u64 {
        self.tenant
    }
    fn ts_ms(&self) -> i64 {
        self.ts
    }
    fn kind(&self) -> u16 {
        self.stream
    }
    fn encode(&self, slot: &mut [f32]) {
        slot[..OBS].copy_from_slice(&self.features);
    }
    fn text(&self) -> Option<(f32, &[i8])> {
        Some((self.emb.0, &self.emb.1))
    }
    fn group(&self) -> Option<u64> {
        self.group
    }
    fn global(&self) -> bool {
        self.global
    }
}

fn field<'v>(v: &'v Value, k: &str) -> &'v Value {
    match v {
        Value::Obj(kv) => kv.iter().find(|(n, _)| n == k).map(|(_, x)| x),
        _ => None,
    }
    .unwrap_or_else(|| panic!("missing `{k}`"))
}

fn items(v: &Value) -> &[Value] {
    match v {
        Value::Arr(a) => a,
        _ => panic!("not an array: {v:?}"),
    }
}

fn num<T: std::str::FromStr>(v: &Value) -> T {
    match v {
        Value::Num(s) => s.parse().unwrap_or_else(|_| panic!("bad number {s}")),
        _ => panic!("not a number: {v:?}"),
    }
}

fn nums<T: std::str::FromStr>(v: &Value) -> Vec<T> {
    items(v).iter().map(num).collect()
}

fn text(v: &Value) -> &str {
    match v {
        Value::Str(s) => s,
        _ => panic!("not a string: {v:?}"),
    }
}

fn spec(meta: &[(String, String)]) -> ProjectSpec {
    let m = |k: &str| &meta.iter().find(|(n, _)| n == k).unwrap().1;
    let act = |name: &str, n: usize| ActDef {
        name: name.into(),
        kind: "s0".into(),
        field: String::new(),
        choices: (0..n).map(|i| format!("c{i}")).collect(),
        factors: Vec::new(),
        reward: "occurs(s1).within(1d)".into(),
        scope: Scope::Entity,
        propensity: None,
    };
    let names: Vec<&str> = m("head_names").split(',').collect();
    assert_eq!(names, ["alert", "kind"]);
    ProjectSpec {
        schema: 1,
        project: "memory-hier-trainer".into(),
        model: "Gen".into(),
        events: EventSchema {
            kinds: Rec::KINDS.iter().map(|s| (*s).to_string()).collect(),
            // One number field per slot: the model reads its input by field name.
            fields: (0..m("obs_dim").parse::<u32>().unwrap())
                .map(|i| FieldSpec {
                    name: format!("f{i}"),
                    ty: FieldType::Number,
                    slot: i,
                    width: 1,
                    variants: Vec::new(),
                    target_only: None,
                })
                .collect(),
            obs_dim: m("obs_dim").parse().unwrap(),
            emb_dim: m("event_txt_dim").parse().unwrap(),
            emb_model: None,
            schema_hash: String::new(),
        },
        outcomes: Vec::new(),
        acts: vec![act("alert", 2), act("kind", 3)],
        ranks: Vec::new(),
        simulator: None,
        latency_us: None,
        rows: None,
        explore_eps: None,
    }
}

#[test]
fn mind_matches_the_trainer_hier_fixture() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/golden/memory_hier_trainer/trainer_fixture.json");
    let fx = json::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
    let tol: f32 = num(field(&fx, "tolerance"));
    let Value::Obj(meta) = field(&fx, "metadata") else {
        panic!("metadata")
    };
    let meta: Vec<(String, String)> = meta
        .iter()
        .map(|(k, v)| (k.clone(), text(v).to_string()))
        .collect();
    let Value::Obj(ts) = field(&fx, "tensors") else {
        panic!("tensors")
    };
    let tensors: Vec<Tensor> = ts
        .iter()
        .map(|(k, v)| (k.clone(), nums(field(v, "shape")), nums(field(v, "data"))))
        .collect();
    let sp = spec(&meta);
    // The fixture predates the embedded input schema: add it as a current export writes it.
    let mut meta = meta;
    let mut schema = String::new();
    json::push_esc(&mut schema, &sp.input_schema().to_json());
    meta.push((watt_train_schema::export::INPUT_SCHEMA.into(), schema));
    let mind = Mind::new(&sp, &sp, &safetensors(&meta, &tensors), 64).unwrap();
    let acts = [mind.act("alert").unwrap(), mind.act("kind").unwrap()];
    let (mut worst, mut checked, mut globals) = (0.0f32, 0, 0);
    let mut out = [0.0f32; 4];
    for (i, r) in items(field(&fx, "records")).iter().enumerate() {
        let rec = Rec {
            tenant: num(field(r, "tenant_id")),
            group: match field(r, "group_id") {
                Value::Null => None,
                g => Some(num(g)),
            },
            global: field(r, "global") == &Value::Bool(true),
            ts: num(field(r, "ts_ms")),
            stream: num(field(r, "stream_id")),
            features: nums(field(r, "features")).try_into().unwrap(),
            emb: (num(field(r, "emb_i8_scale")), nums(field(r, "emb_i8"))),
        };
        mind.observe(&rec).unwrap();
        let want = field(r, "expected");
        if rec.global {
            assert_eq!(
                want,
                &Value::Null,
                "record {i}: a global record has no output"
            );
            globals += 1;
            continue;
        }
        for (h, z) in acts.iter().zip(items(field(want, "logits"))) {
            let z: Vec<f32> = nums(z);
            mind.choose(*h, rec.tenant, &mut out).unwrap();
            for (g, w) in out.iter().zip(&z) {
                let d = (g - w).abs();
                worst = worst.max(d);
                assert!(
                    d <= tol,
                    "record {i}: logits {:?}, want {z:?}",
                    &out[..z.len()]
                );
            }
        }
        checked += 1;
    }
    assert_eq!((checked, globals), (11, 3));
    println!("trainer hier fixture: {checked} records within {tol:e}, max abs error {worst:e}");
}
