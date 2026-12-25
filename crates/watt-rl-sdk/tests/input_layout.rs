//! Tape layout vs model input (docs/INPUT_LAYOUT.md): a champion reads events by field name,
//! so spec changes after it trained (a label field, a new input, a removed field, reordered
//! slots) never break it, and its outputs stay bit-identical on the fields it knows.

use watt_rl_sdk::event::{DynEvent, Value};
use watt_rl_sdk::mind::{synthetic_champion, Mind};
use watt_rl_sdk::rescore::{champion_rescore, HeadPreds};
use watt_rl_sdk::schema::export as key;
use watt_rl_sdk::schema::input::ColumnMap;
use watt_rl_sdk::schema::score::{SlotEvent, TapeEvent};
use watt_rl_sdk::schema::spec::{
    ActDef, EventSchema, FieldSpec, FieldType, OutcomeDef, ProjectSpec, Scope,
};
use watt_rl_sdk::RuntimePolicy;

/// `(name, type, variants, target)`.
type F = (&'static str, FieldType, &'static [&'static str], bool);

const X: F = ("x", FieldType::Number, &[], false);
const C: F = ("c", FieldType::Category, &["Lo", "Hi"], false);
const FLAG: F = ("flag", FieldType::Bool, &[], false);

fn spec(kinds: &[&str], fields: &[F], outcomes: &[(&str, &str)]) -> ProjectSpec {
    let mut slot = 0u32;
    let fields = fields
        .iter()
        .map(|(name, ty, variants, target)| {
            let width = if *ty == FieldType::Category {
                variants.len() as u32
            } else {
                1
            };
            let f = FieldSpec {
                name: (*name).into(),
                ty: *ty,
                slot,
                width,
                variants: variants.iter().map(|v| (*v).to_string()).collect(),
                target_only: target.then_some(true),
            };
            slot += width;
            f
        })
        .collect();
    ProjectSpec {
        schema: 1,
        project: "input-layout".into(),
        model: "Gen".into(),
        events: EventSchema {
            kinds: kinds.iter().map(|k| (*k).to_string()).collect(),
            fields,
            obs_dim: slot,
            emb_dim: 0,
            emb_model: None,
            schema_hash: String::new(),
            ref_slots: Vec::new(),
            target_only_kinds: Vec::new(),
        },
        outcomes: outcomes
            .iter()
            .map(|(name, query)| OutcomeDef {
                name: (*name).into(),
                query: (*query).into(),
                quantiles: Vec::new(),
                live: None,
                scope: None,
                critical: None,
            })
            .collect(),
        acts: vec![ActDef {
            name: "pick".into(),
            kind: "Open".into(),
            field: "c".into(),
            choices: vec!["Lo".into(), "Hi".into()],
            factors: Vec::new(),
            reward: "occurs(Close).within(1d)".into(),
            scope: Scope::Entity,
            propensity: None,
            critical: None,
            counterfactual_rewards: Vec::new(),
            ensemble_beta: None,
        }],
        ranks: Vec::new(),
        simulator: None,
        latency_us: None,
        rows: None,
        explore_eps: None,
        ensemble_k: None,
        ensemble_beta: None,
    }
}

const O1: (&str, &str) = ("closes", "occurs(Close).within(1d)");

/// The spec the champion trained on: `x`, `c`, `flag`; one outcome and one act.
fn base() -> ProjectSpec {
    spec(&["Open", "Close"], &[X, C, FLAG], &[O1])
}

/// One event: `(entity, ts, kind, fields by name)`; every field the stream has.
struct Ev {
    entity: u64,
    ts: i64,
    kind: &'static str,
    x: f64,
    hi: bool,
    flag: bool,
    /// The label field (`y`) and the new input (`z`).
    y: f64,
    z: f64,
}

fn stream() -> Vec<Ev> {
    (0..60u32)
        .map(|i| Ev {
            entity: u64::from(i % 5),
            ts: i64::from(i) * 60_000,
            kind: if i % 3 == 2 { "Close" } else { "Open" },
            x: f64::from(i % 7) * 1.5 - 3.0,
            hi: i % 2 == 0,
            flag: i % 4 == 1,
            y: f64::from(i) * 10.0,
            z: f64::from(i % 11) * 4.0 - 20.0,
        })
        .collect()
}

/// `e` in `schema`'s layout (fields it lacks are dropped; `drop` names fields read as missing).
fn encode(schema: &EventSchema, e: &Ev, drop: &[&str]) -> DynEvent {
    let all = [
        ("x", Value::Number(e.x)),
        ("c", Value::Category(if e.hi { "Hi" } else { "Lo" })),
        ("flag", Value::Bool(e.flag)),
        ("y", Value::Number(e.y)),
        ("z", Value::Number(e.z)),
    ];
    let values: Vec<(&str, Value<'_>)> =
        all.into_iter().filter(|(n, _)| !drop.contains(n)).collect();
    DynEvent::new(schema, e.entity, e.ts, e.kind, &values).unwrap()
}

/// Every output bit after every event: `closes`'s P and `pick`'s two scores.
fn serve(serving: &ProjectSpec, bytes: &[u8], evs: &[DynEvent]) -> Vec<u32> {
    let mind = Mind::new(serving, bytes, 64).unwrap();
    let (head, act) = (mind.head("closes").unwrap(), mind.act("pick").unwrap());
    let mut out = Vec::new();
    let mut scores = [0.0f32; 2];
    for e in evs {
        mind.observe(e).unwrap();
        out.push(mind.p(head, e.entity).unwrap().to_bits());
        mind.choose(act, e.entity, &mut scores).unwrap();
        out.extend(scores.map(f32::to_bits));
    }
    out
}

fn events(s: &ProjectSpec, drop: &[&str]) -> Vec<DynEvent> {
    stream()
        .iter()
        .map(|e| encode(&s.events, e, drop))
        .collect()
}

/// The champion under test: its input schema embedded, with the act mask (by field name on
/// its own input layout).
fn champion(s: &ProjectSpec) -> Vec<u8> {
    let mask = (
        key::ACT_MASK.to_string(),
        key::ACT_MASK_DECISION.to_string(),
    );
    let bytes = synthetic_champion(s, &[mask]);
    assert_eq!(
        RuntimePolicy::from_bytes(&bytes, 0).unwrap().1,
        s.input_schema()
    );
    bytes
}

/// The champion's `closes` value per lockbox event, rescored on `candidate`'s tape.
fn rescored(
    champion: &ProjectSpec,
    bytes: &[u8],
    candidate: &ProjectSpec,
    evs: &[DynEvent],
) -> Vec<u32> {
    let lockbox: Vec<TapeEvent<'_>> = evs
        .iter()
        .map(|e| TapeEvent {
            tenant: u32::try_from(e.entity).unwrap(),
            group: None,
            global: false,
            event: SlotEvent {
                schema: &candidate.events,
                kind: e.kind,
                ts_ms: e.ts_ms,
                features: e.features(),
            },
        })
        .collect();
    let r = champion_rescore(champion, bytes, candidate, &lockbox, &[]).unwrap();
    assert_eq!(r.unread, 0);
    let Some(HeadPreds::Value(v)) = &r.heads[0] else {
        panic!("closes is shared")
    };
    v.iter().map(|p| p.to_bits()).collect()
}

/// Every third bit of [`serve`] is `closes`'s P.
fn closes(bits: &[u32]) -> Vec<u32> {
    bits.iter().step_by(3).copied().collect()
}

/// (a) An outcome and its label field (a target, inserted before every input so every tape
/// slot moves) under a live champion: it loads, serves and rescores bit-identically.
#[test]
fn a_label_field_and_its_outcome_leave_the_champion_bit_identical() {
    let a = base();
    let y = ("y", FieldType::Number, &[][..], true);
    let b = spec(
        &["Open", "Close"],
        &[y, X, C, FLAG],
        &[O1, ("total", "value(y).sum().within(1d)")],
    );
    assert_eq!(
        b.input_schema().dim,
        a.input_schema().dim,
        "a target is no input"
    );
    assert_ne!(b.events.obs_dim, a.events.obs_dim);
    let bytes = champion(&a);
    let before = serve(&a, &bytes, &events(&a, &[]));
    let after = serve(&b, &bytes, &events(&b, &[]));
    assert_eq!(before, after);
    let r = rescored(&a, &bytes, &b, &events(&b, &[]));
    assert_eq!(r, closes(&before));
}

/// (b) A new input field (in the middle of the slot) and a new kind: the old champion ignores
/// the field (bit-identical, whatever its value), refuses the kind without moving any state,
/// rescores, and gathers the same teacher input from either tape; a champion trained on the
/// new spec reads the field.
#[test]
fn a_new_input_is_ignored_by_the_old_champion_and_read_by_a_new_one() {
    let a = base();
    let z = ("z", FieldType::Number, &[][..], false);
    let c = spec(&["Open", "New", "Close"], &[X, z, C, FLAG], &[O1]);
    let bytes = champion(&a);
    let before = serve(&a, &bytes, &events(&a, &[]));
    assert_eq!(serve(&c, &bytes, &events(&c, &[])), before);
    assert_eq!(rescored(&a, &bytes, &c, &events(&c, &[])), closes(&before));
    // Teacher input: the champion's input gathered from the new tape equals the old tape's.
    let input = RuntimePolicy::from_bytes(&bytes, 0).unwrap().1;
    let (from_new, from_old) = (
        ColumnMap::new(&input, &c.events),
        ColumnMap::new(&input, &a.events),
    );
    let (mut x, mut y) = (vec![0.0; 4], vec![1.0; 4]);
    for (n, o) in events(&c, &[]).iter().zip(events(&a, &[])) {
        from_new.gather(n.features(), &mut x);
        from_old.gather(o.features(), &mut y);
        assert_eq!(x, y);
    }
    // An unknown kind is refused before any state moves.
    let mind = Mind::new(&c, &bytes, 64).unwrap();
    let head = mind.head("closes").unwrap();
    let evs = events(&c, &[]);
    mind.observe(&evs[0]).unwrap();
    let p = mind.p(head, evs[0].entity);
    let mut new = evs[3].clone();
    new.entity = evs[0].entity;
    new.kind = 1;
    assert!(mind.observe(&new).unwrap_err().to_string().contains("kind"));
    assert_eq!(mind.p(head, evs[0].entity), p);
    // A champion trained on the new spec reads `z`.
    let fresh = synthetic_champion(&c, &[]);
    let zeroed = events(&c, &["z"]);
    assert_ne!(
        serve(&c, &fresh, &events(&c, &[])),
        serve(&c, &fresh, &zeroed)
    );
}

/// (c) A field the champion knew is removed from the spec: it reads as missing (0), no error.
#[test]
fn a_removed_field_reads_as_missing() {
    let a = base();
    let d = spec(&["Open", "Close"], &[C, FLAG], &[O1]);
    let bytes = champion(&a);
    let missing = serve(&a, &bytes, &events(&a, &["x"]));
    assert_eq!(serve(&d, &bytes, &events(&d, &[])), missing);
    assert_eq!(rescored(&a, &bytes, &d, &events(&d, &[])), closes(&missing));
    assert_ne!(missing, serve(&a, &bytes, &events(&a, &[])));
}

/// A checkpoint without an embedded input schema, or not safetensors, is refused.
#[test]
fn a_checkpoint_without_its_schema_or_not_safetensors_is_refused() {
    let a = base();
    let mut bare = champion(&a);
    let k = key::INPUT_SCHEMA.as_bytes();
    let at = bare.windows(k.len()).position(|w| w == k).unwrap();
    bare[at] = b'x';
    let err = |b: &[u8]| Mind::new(&a, b, 8).err().unwrap().to_string();
    assert!(
        err(&bare).contains("no embedded input_schema; re-export it through the trainer"),
        "{}",
        err(&bare)
    );
    let mut old = b"WRL6".to_vec();
    old.extend_from_slice(&[0u8; 64]);
    assert!(err(&old).contains("unsupported checkpoint format: expected safetensors"));
}

/// `EventSchema.target_only_kinds` (`observe: false` event kinds) MUST be skipped by
/// `Mind::observe`, `Mind::observe_wave`, `Mind::install_with_warmup`, and `champion_rescore`
/// with bit-identical states/predictions, unchanged `dt_s`, and 0 `unread` errors.
#[test]
fn target_only_kinds_are_skipped_without_moving_state_or_dt_s() {
    let mut sp = spec(&["Open", "Close", "ActFeedback"], &[X, C, FLAG], &[O1]);
    sp.events.target_only_kinds = vec!["ActFeedback".into()];
    sp.validate().unwrap();
    let inp = sp.input_schema();
    assert_eq!(inp.kinds, vec!["Open", "Close"]);

    // Enable `event_tokens=1` so any `dt_s` or type_emb change immediately alters outputs!
    let bytes = synthetic_champion(&sp, &[("event_tokens".into(), "1".into())]);
    let clean = events(&sp, &[]);
    // Interleave `ActFeedback` (kind=2) events between real events at intermediate timestamps.
    let mut mixed = Vec::with_capacity(clean.len() * 2);
    for (idx, ev) in clean.iter().enumerate() {
        mixed.push(ev.clone());
        let mut fb = ev.clone();
        fb.kind = 2; // ActFeedback
        fb.ts_ms += 1_000 + (idx as i64 % 5) * 100;
        mixed.push(fb);
    }

    // 1. Sequential Mind::observe: bit-identical outputs + events_observed ignores target_only_kinds.
    let mind_clean = Mind::new(&sp, &bytes, 64).unwrap();
    let mind_mixed = Mind::new(&sp, &bytes, 64).unwrap();
    let head = mind_clean.head("closes").unwrap();
    let act = mind_clean.act("pick").unwrap();
    for ev in &clean {
        mind_clean.observe(ev).unwrap();
    }
    for ev in &mixed {
        mind_mixed.observe(ev).unwrap();
    }
    assert_eq!(
        mind_mixed.stats().events_observed,
        mind_clean.stats().events_observed
    );
    for entity in [1u64, 2, 3, 4] {
        assert_eq!(mind_mixed.p(head, entity), mind_clean.p(head, entity));
        let (mut a, mut b) = ([0.0f32; 2], [0.0f32; 2]);
        assert_eq!(
            mind_mixed.choose(act, entity, &mut a),
            mind_clean.choose(act, entity, &mut b)
        );
        assert_eq!(a, b);
    }

    // 2. Batched Mind::observe_wave: bit-identical to clean sequential Mind::observe.
    let mind_wave = Mind::new(&sp, &bytes, 64).unwrap();
    mind_wave.observe_wave(&mixed).unwrap();
    assert_eq!(
        mind_wave.stats().events_observed,
        mind_clean.stats().events_observed
    );
    for entity in [1u64, 2, 3, 4] {
        assert_eq!(mind_wave.p(head, entity), mind_clean.p(head, entity));
    }

    // 3. champion_rescore: 0 unread, target_only_kinds rows produce NaN, observable rows bit-identical.
    fn to_tape<'a>(sp: &'a ProjectSpec, evs: &'a [DynEvent]) -> Vec<TapeEvent<'a>> {
        evs.iter()
            .map(|e| TapeEvent {
                tenant: e.entity as u32,
                group: None,
                global: false,
                event: SlotEvent {
                    schema: &sp.events,
                    kind: e.kind,
                    ts_ms: e.ts_ms,
                    features: e.features(),
                },
            })
            .collect()
    }
    let clean_tape = to_tape(&sp, &clean);
    let mixed_tape = to_tape(&sp, &mixed);
    let r_clean = champion_rescore(&sp, &bytes, &sp, &clean_tape, &[]).unwrap();
    let r_mixed = champion_rescore(&sp, &bytes, &sp, &mixed_tape, &[]).unwrap();
    assert_eq!(r_clean.unread, 0);
    assert_eq!(r_mixed.unread, 0);
    let Some(HeadPreds::Value(ref vc)) = r_clean.heads[0] else {
        panic!("expected value preds");
    };
    let Some(HeadPreds::Value(ref vm)) = r_mixed.heads[0] else {
        panic!("expected value preds");
    };
    assert_eq!(vm.len(), clean.len() * 2);
    for (i, &want) in vc.iter().enumerate() {
        assert_eq!(vm[2 * i], want);
        assert!(vm[2 * i + 1].is_nan(), "target_only row must stay NaN");
    }
}
