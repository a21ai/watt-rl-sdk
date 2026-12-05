//! Head-set changes after Gen 1 (backport of wip/next `toy_head_changes`): eval in the job
//! rescores the champion on the candidate's spec. Gen 1 is a deterministic champion of a 3-head spec (bool + number + act); each candidate
//! spec changes the head set, and the eval path (`head_map` → `champion_rescore` →
//! `champion_scores` → `JobEval` → `decide`) completes with the right per-head notes, never a
//! head-count mismatch.

use watt_rl_sdk::event::{DynEvent, Value};
use watt_rl_sdk::mind::Mind;
use watt_rl_sdk::schema::outcome::{Query, ValueType};
use watt_rl_sdk::schema::score::{live_score, HeadLabels, SlotEvent, TapeEvent};
use watt_rl_sdk::schema::spec::{
    decide, derived_metric, ActDef, DecisionKind, EventSchema, FieldSpec, FieldType, JobEval,
    OutcomeDef, OutcomeEval, ProjectSpec, Scope, NEW_HEAD_UNJUDGED, NEW_HEAD_VS_LIVE,
};
use watt_rl_sdk::{
    champion_rescore, champion_scores, DecisionHead, HeadKind, HeadPreds, MultiHeadPolicy,
};

const H: i64 = 3_600_000;

/// A small deterministic LCG (the pin has no toy harness).
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from(self.0 >> 40).unwrap()
    }
    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }
    fn unit(&mut self) -> f32 {
        f32::from(u16::try_from(self.next() >> 8).unwrap()) / 65_536.0
    }
}

/// A deterministic champion for `spec` the way the pin's tests build one: a 1-layer `MinGRU`
/// with fixed weights; a bool outcome is a 2-way head, a number outcome one continuous output,
/// an act its width, a rank one continuous output.
fn champion(spec: &ProjectSpec) -> Vec<u8> {
    const HID: usize = 8;
    let obs = spec.events.obs_dim as usize;
    let w = |n: usize, s: f32, k: usize| -> Vec<f32> {
        (0..n)
            .map(|i| f32::from(u8::try_from((i * 37 + k * 11) % 17).unwrap()) / 17.0 - 0.5)
            .map(|x| x * s)
            .collect()
    };
    let mut heads = Vec::new();
    for (k, o) in spec.outcomes.iter().enumerate() {
        let (kind, n) = match Query::parse(&o.query).unwrap().value_type() {
            ValueType::Bool => (HeadKind::Discrete, 2),
            ValueType::Number => (HeadKind::Continuous, 1),
        };
        heads.push(
            DecisionHead::with_kind(
                &o.name,
                kind,
                n,
                HID,
                w(n * HID, 1.5, 5 + k),
                w(n, 0.3, 9 + k),
            )
            .unwrap(),
        );
    }
    for (k, a) in spec.acts.iter().enumerate() {
        let n = a.width();
        heads.push(
            DecisionHead::new(&a.name, n, HID, w(n * HID, 1.5, 20 + k), w(n, 0.3, 30 + k)).unwrap(),
        );
    }
    for (k, r) in spec.ranks.iter().enumerate() {
        heads.push(
            DecisionHead::with_kind(
                &r.name,
                HeadKind::Continuous,
                1,
                HID,
                w(HID, 1.5, 40 + k),
                w(1, 0.3, 50 + k),
            )
            .unwrap(),
        );
    }
    MultiHeadPolicy::new(
        obs,
        HID,
        1,
        w(obs * HID, 0.8, 1),
        w(HID, 0.2, 2),
        vec![w(3 * HID * HID, 0.5, 3)],
        vec![w(3 * HID, 0.1, 4)],
        heads,
        Vec::new(),
        0.0,
    )
    .unwrap()
    .to_safetensors_bytes(0)
}

fn field(name: &str, ty: FieldType, slot: u32, width: u32, variants: &[&str]) -> FieldSpec {
    FieldSpec {
        name: name.into(),
        ty,
        slot,
        width,
        variants: variants.iter().map(|s| (*s).to_string()).collect(),
        target_only: None,
    }
}

fn outcome(name: &str, query: &str, live: Option<&str>) -> OutcomeDef {
    OutcomeDef {
        name: name.into(),
        query: query.into(),
        quantiles: Vec::new(),
        live: live.map(str::to_string),
    }
}

/// Gen 1's spec: `booked` (bool), `spend` (number), `reply_channel` (act).
fn gen1() -> ProjectSpec {
    ProjectSpec {
        schema: 1,
        project: "toy-heads".into(),
        model: "Model".into(),
        events: EventSchema {
            kinds: ["Lead", "Booked", "Offer", "Reply"]
                .map(String::from)
                .to_vec(),
            fields: vec![
                field("channel", FieldType::Category, 0, 2, &["Sms", "Call"]),
                field("amount", FieldType::Number, 2, 1, &[]),
                field("urgent", FieldType::Bool, 3, 1, &[]),
            ],
            obs_dim: 4,
            emb_dim: 0,
            schema_hash: "0001".into(),
        },
        outcomes: vec![
            outcome("booked", "occurs(Booked).within(7d)", None),
            outcome("spend", "value(amount).sum().within(1d)", None),
        ],
        acts: vec![ActDef {
            name: "reply_channel".into(),
            kind: "Offer".into(),
            field: "channel".into(),
            choices: vec!["Sms".into(), "Call".into()],
            factors: Vec::new(),
            reward: "occurs(Reply).within(2h)".into(),
            scope: Scope::Entity,
            propensity: None,
        }],
        ranks: Vec::new(),
        simulator: None,
        latency_us: None,
    }
}

/// One synthetic lockbox event: kind, entity, ts and named values.
struct Raw {
    tenant: u32,
    ts: i64,
    kind: &'static str,
    channel: &'static str,
    amount: f64,
    urgent: bool,
    guess: f64,
}

/// 40 entities over ~10 days; a third of them book; offers draw a reply within 2h half the
/// time. Tape order (time, then entity).
fn lockbox() -> Vec<Raw> {
    let mut rng = Rng::new(7);
    let mut out = Vec::new();
    for e in 0..40u32 {
        let books = e % 3 == 0;
        let mut ts = i64::from(e) * 60_000;
        for _ in 0..60 {
            ts += 4 * H;
            let kind = match rng.below(10) {
                0 if books => "Booked",
                0..=3 => "Offer",
                _ => "Lead",
            };
            let raw = |kind, ts, rng: &mut Rng| Raw {
                tenant: e,
                ts,
                kind,
                channel: if rng.below(2) == 0 { "Sms" } else { "Call" },
                amount: f64::from(rng.unit()) * 100.0,
                urgent: rng.below(4) == 0,
                guess: f64::from(rng.unit()) * if books { 1.0 } else { 0.5 },
            };
            out.push(raw(kind, ts, &mut rng));
            if kind == "Offer" && rng.below(2) == 0 {
                out.push(raw("Reply", ts + H, &mut rng));
            }
        }
    }
    out.sort_by_key(|r| (r.ts, r.tenant));
    out
}

/// The lockbox encoded with `spec`'s schema, as the tape carries it (features per event).
fn encode(spec: &ProjectSpec, raws: &[Raw]) -> Vec<Vec<f32>> {
    raws.iter()
        .map(|r| {
            let values = [
                ("channel", Value::Category(r.channel)),
                ("amount", Value::Number(r.amount)),
                ("urgent", Value::Bool(r.urgent)),
                ("guess", Value::Number(r.guess)),
            ];
            DynEvent::new(&spec.events, u64::from(r.tenant), r.ts, r.kind, &values)
                .unwrap()
                .features()
                .to_vec()
        })
        .collect()
}

fn tape<'a>(spec: &'a ProjectSpec, raws: &[Raw], feats: &'a [Vec<f32>]) -> Vec<TapeEvent<'a>> {
    raws.iter()
        .zip(feats)
        .map(|(r, f)| TapeEvent {
            tenant: r.tenant,
            group: None,
            global: false,
            event: SlotEvent {
                schema: &spec.events,
                kind: u16::try_from(spec.events.kinds.iter().position(|k| k == r.kind).unwrap())
                    .unwrap(),
                ts_ms: r.ts,
                features: f,
            },
        })
        .collect()
}

/// What eval in the job does for `candidate` against the Gen 1 champion: rescore, score, build
/// the `JobEval` (the candidate beats every bar by 0.01) and decide.
struct Eval {
    preds: Vec<Option<HeadPreds>>,
    champion: Vec<Option<f64>>,
    eval: JobEval,
}

fn eval_in_job(champ_spec: &ProjectSpec, champ: &[u8], candidate: &ProjectSpec) -> Eval {
    let raws = lockbox();
    let feats = encode(candidate, &raws);
    let lb = tape(candidate, &raws, &feats);
    let end = raws.last().unwrap().ts;
    let compiled = candidate.compile().unwrap();
    let labels = compiled.tape_labels(&lb, end);
    let r = champion_rescore(champ_spec, champ, candidate, &lb, &[]).unwrap();
    assert_eq!(r.unread, 0);
    assert_eq!(r.heads.len(), candidate.head_names().len());
    let scores = champion_scores(&compiled, &r, &lb, &labels);
    let types = compiled.outcome_types();
    let slots: Vec<SlotEvent<'_>> = lb.iter().map(|t| t.event).collect();
    let outcomes = candidate
        .head_names()
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let (rows, pos) = labels[k].counts();
            let live = match &labels[k] {
                HeadLabels::Outcome(y) if k < types.len() => live_score(&compiled, k, &slots, y),
                _ => None,
            };
            let metric = types.get(k).map_or("act_value", |t| derived_metric(*t));
            let bar = match (scores[k], live) {
                (Some(a), Some(b)) => a.max(b),
                (a, b) => a.or(b).unwrap_or(0.5),
            };
            OutcomeEval {
                name: (*name).to_string(),
                metric: metric.into(),
                rows: rows as u64,
                positives: (types.get(k) == Some(&ValueType::Bool)).then_some(pos as u64),
                off_mode: match (&labels[k], types.get(k)) {
                    (HeadLabels::Outcome(y), Some(&ValueType::Number)) => {
                        Some(watt_rl_sdk::schema::score::off_mode(y) as u64)
                    }
                    _ => None,
                },
                candidate: bar + 0.01,
                champion: scores[k],
                live,
                lcb: None,
                leak_suspected: false,
            }
        })
        .collect();
    let eval = JobEval {
        schema: 1,
        project: candidate.project.clone(),
        model: candidate.model.clone(),
        job_id: "job-2".into(),
        run_id: "run-2".into(),
        spec_version: candidate.version_id(),
        dataset_version: "d".into(),
        seed: 1,
        model_sha256: "b".repeat(64),
        champion_sha256: Some("a".repeat(64)),
        lockbox_version_id: "toy-heads/Model@0000".into(),
        outcomes,
        disagreements: None,
        hardware: None,
        gpu_minutes: None,
        curve: Vec::new(),
        candidate: None,
        teacher: None,
    };
    Eval {
        preds: r.heads,
        champion: scores,
        eval,
    }
}

#[test]
fn toy_head_changes() {
    let champ_spec = gen1();
    champ_spec.validate().unwrap();
    let champ = champion(&champ_spec);
    let same = eval_in_job(&champ_spec, &champ, &champ_spec);
    assert!(
        same.champion.iter().all(Option::is_some),
        "{:?}",
        same.champion
    );
    assert_eq!(decide(&same.eval).kind, DecisionKind::Promote);

    // (a) `spend` dropped: the old failure was loading the champion with this spec.
    let mut a = gen1();
    a.outcomes.remove(1);
    let err = Mind::new(&a, &champ, 64).err().unwrap().to_string();
    assert!(
        err.contains("champion has 3 heads, spec declares 2"),
        "{err}"
    );
    let ev = eval_in_job(&champ_spec, &champ, &a);
    assert_eq!(ev.champion.len(), 2);
    assert!(ev.champion.iter().all(Option::is_some));
    assert_eq!(
        ev.preds[0], same.preds[0],
        "booked: same champion, same predictions"
    );
    assert_eq!(
        ev.preds[1], same.preds[2],
        "reply_channel moved from head 2 to 1"
    );
    let d = decide(&ev.eval);
    assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
    assert!(d.reasons.is_empty(), "{:?}", d.reasons);

    // (b) two outcomes added, one with a live path (a field the champion never saw).
    let mut b = gen1();
    b.events
        .fields
        .push(field("guess", FieldType::Number, 4, 1, &[]));
    b.events.obs_dim = 5;
    b.outcomes.push(outcome(
        "booked_2d",
        "occurs(Booked).within(2d)",
        Some("guess"),
    ));
    b.outcomes
        .push(outcome("replied", "occurs(Reply).within(1d)", None));
    b.validate().unwrap();
    let ev = eval_in_job(&champ_spec, &champ, &b);
    assert_eq!(
        ev.champion.iter().map(Option::is_some).collect::<Vec<_>>(),
        [true, true, false, false, true]
    );
    assert!(ev.preds[2].is_none() && ev.preds[3].is_none());
    assert_eq!(ev.preds[0], same.preds[0], "the unknown field is skipped");
    assert_eq!(ev.preds[1], same.preds[1]);
    assert_eq!(ev.preds[4], same.preds[2]);
    assert!(ev.eval.outcomes[2].live.is_some());
    let d = decide(&ev.eval);
    assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
    assert_eq!(
        d.reasons,
        [
            format!("booked_2d: {NEW_HEAD_VS_LIVE}"),
            format!("replied: {NEW_HEAD_UNJUDGED} (not judged)"),
        ]
    );

    // (c) a changed query on a shared head: rescored on the candidate's labels.
    let mut c = gen1();
    c.outcomes[0].query = "occurs(Booked).within(3d)".into();
    let ev = eval_in_job(&champ_spec, &champ, &c);
    assert!(ev.champion.iter().all(Option::is_some));
    assert_eq!(
        ev.preds, same.preds,
        "same champion, same lockbox: same predictions"
    );
    assert_ne!(
        ev.eval.outcomes[0].rows, same.eval.outcomes[0].rows,
        "the candidate's labels"
    );
    let d = decide(&ev.eval);
    assert_eq!(d.kind, DecisionKind::Promote, "{:?}", d.reasons);
    assert!(d.reasons.is_empty(), "{:?}", d.reasons);
}

#[test]
fn global_lockbox_event_is_an_explicit_error_on_this_mind() {
    let spec = gen1();
    let champ = champion(&spec);
    let raws = lockbox();
    let feats = encode(&spec, &raws);
    let mut lb = tape(&spec, &raws, &feats);
    lb[3].global = true;
    let err = champion_rescore(&spec, &champ, &spec, &lb, &[]).unwrap_err();
    assert!(err.contains("global"), "{err}");
}
