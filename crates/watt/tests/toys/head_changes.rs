//! Head-set changes after Gen 1: eval in the job rescores the champion on the candidate's
//! spec. Gen 1 is a synthetic champion of a 3-head spec (bool + number + act); each candidate
//! spec changes the head set, and the eval path (`head_map` → `champion_rescore` →
//! `champion_scores` → `JobEval` → `decide`) completes with the right per-head notes, never a
//! head-count mismatch.

use watt_rl_sdk::event::{DynEvent, Value};
use watt_rl_sdk::mind::{synthetic_champion, Mind};
use watt_rl_sdk::schema::outcome::ValueType;
use watt_rl_sdk::schema::rolling::evidence_blocks;
use watt_rl_sdk::schema::score::{live_score, HeadLabels, SlotEvent, TapeEvent};
use watt_rl_sdk::schema::spec::{
    decide, derived_metric, ActDef, DecisionKind, EventSchema, FieldSpec, FieldType, JobEval,
    OutcomeDef, OutcomeEval, ProjectSpec, RollingOrigin, Scope,
};
use watt_rl_sdk::{
    block_labels, champion_rescore, champion_scores, exclude_champion_training, origin_labels,
    ChampionRescore, HeadPreds,
};

use crate::common::{Rng, H};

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
        scope: None,
        critical: None,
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
            emb_model: None,
            schema_hash: "0001".into(),
            ref_slots: Vec::new(),
            target_only_kinds: Vec::new(),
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
/// the `JobEval` with one `RollingOrigin` per evidence block (`block_labels`; the candidate
/// beats every block's bar by 0.01 or 0.02) and decide.
struct Eval {
    preds: Vec<Option<HeadPreds>>,
    champion: Vec<Option<f64>>,
    eval: JobEval,
}

fn eval_in_job(champ_spec: &ProjectSpec, champ: &[u8], candidate: &ProjectSpec) -> Eval {
    eval_in_job_cut(champ_spec, champ, candidate, None)
}

/// [`eval_in_job`] with the champion's training cutoff: every scorer sees only the lockbox
/// rows at or after it.
fn eval_in_job_cut(
    champ_spec: &ProjectSpec,
    champ: &[u8],
    candidate: &ProjectSpec,
    cutoff: Option<i64>,
) -> Eval {
    let raws = lockbox();
    let feats = encode(candidate, &raws);
    let lb = tape(candidate, &raws, &feats);
    let end = raws.last().unwrap().ts;
    let compiled = candidate.compile().unwrap();
    let mut labels = compiled.tape_labels(&lb, end);
    exclude_champion_training(&lb, &mut labels, cutoff);
    let r = champion_rescore(champ_spec, champ, candidate, &lb, &[]).unwrap();
    assert_eq!(r.unread, 0);
    assert_eq!(r.heads.len(), candidate.head_names().len());
    let scores = champion_scores(&compiled, &r, &lb, &labels, cutoff);
    let types = compiled.outcome_types();
    let slots: Vec<SlotEvent<'_>> = lb.iter().map(|t| t.event).collect();
    let bar = |c: Option<f64>, l: Option<f64>| match (c, l) {
        (Some(a), Some(b)) => a.max(b),
        (a, b) => a.or(b).unwrap_or(0.5),
    };
    let live_of = |k: usize, l: &[HeadLabels]| match &l[k] {
        HeadLabels::Outcome(y) if k < types.len() => live_score(&compiled, k, &slots, y),
        _ => None,
    };
    let outcomes = candidate
        .head_names()
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let (rows, pos) = labels[k].counts();
            let live = live_of(k, &labels);
            let metric = types.get(k).map_or("act_value", |t| derived_metric(*t));
            let origins = block_labels(&compiled, &lb, &labels, k, cutoff)
                .into_iter()
                .enumerate()
                .map(|(b, ((start, _), l))| {
                    let ch = champion_scores(&compiled, &r, &lb, &l, cutoff)[k];
                    let lv = live_of(k, &l);
                    RollingOrigin {
                        origin_ms: start,
                        rows: l[k].counts().0 as u64,
                        candidate: bar(ch, lv) + 0.01 * (1 + b % 2) as f64,
                        champion: ch,
                        live: lv,
                        ..RollingOrigin::default()
                    }
                })
                .collect();
            OutcomeEval {
                name: (*name).to_string(),
                metric: metric.into(),
                rows: rows as u64,
                positives: (types.get(k) == Some(&watt_rl_sdk::schema::outcome::ValueType::Bool))
                    .then_some(pos as u64),
                candidate: bar(scores[k], live) + 0.01,
                champion: scores[k],
                live,
                origins,
                ..OutcomeEval::default()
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
        champion_cutoff_ms: cutoff,
        champion_heads: Some(
            champ_spec
                .head_names()
                .iter()
                .map(|h| (*h).to_string())
                .collect(),
        ),
        lineage_cutoff_ms: cutoff,
        teacher_model: None,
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
    let champ = synthetic_champion(&champ_spec, &[]);
    let same = eval_in_job(&champ_spec, &champ, &champ_spec);
    assert!(
        same.champion.iter().all(Option::is_some),
        "{:?}",
        same.champion
    );
    assert_eq!(decide(&same.eval).kind, DecisionKind::Promote);

    // (a) `spend` dropped: self-describing Mind loads the 3-head champion directly on the
    // serving spec `a` without needing the champion's old spec.
    let mut a = gen1();
    a.outcomes.remove(1);
    let m = Mind::new(&a, &champ, 64).unwrap();
    assert!(m.head("booked").is_some() && m.act("reply_channel").is_some());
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
    // The new head with a live path is judged against live; the one without has no bar.
    assert!(
        d.reasons
            .iter()
            .any(|r| r.starts_with("booked_2d: E[Δ]") && r.contains("vs live")),
        "{:?}",
        d.reasons
    );
    assert!(
        d.reasons.iter().any(|r| r.starts_with("replied: no bar")),
        "{:?}",
        d.reasons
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
}

/// A quantile head the champion exports at the candidate's levels is scored by mean pinball
/// over every level (the candidate's own metric), not by its median alone.
#[test]
fn quantile_heads_rescore_on_every_level() {
    let mut spec = gen1();
    spec.outcomes[1].quantiles = vec![0.1, 0.5, 0.9];
    spec.validate().unwrap();
    let champ = synthetic_champion(
        &spec,
        &[("quantiles.1".to_string(), "0.1,0.5,0.9".to_string())],
    );
    let e = eval_in_job(&spec, &champ, &spec);
    match &e.preds[1] {
        Some(HeadPreds::Quantiles { levels, values }) => {
            assert_eq!(levels, &[0.1, 0.5, 0.9]);
            assert!(values.iter().any(|v| v.is_finite()));
        }
        other => panic!("expected quantile predictions, got {other:?}"),
    }
    assert!(
        e.champion[1].is_some_and(f64::is_finite),
        "{:?}",
        e.champion
    );
    // Without the champion's quantile export the head falls back to its value (neg MAE).
    let plain = synthetic_champion(&spec, &[]);
    let p = eval_in_job(&spec, &plain, &spec);
    assert!(matches!(p.preds[1], Some(HeadPreds::Value(_))));
}

/// A later lockbox can start before the champion's training cutoff (the tape builder moves the
/// lockbox cutoff back to power it). The champion is never scored on the rows it trained on,
/// the candidate and live are scored on the same remaining rows, and a head left too thin is
/// "not judged: champion trained on the lockbox", never a free win.
#[test]
fn champion_never_scored_on_its_training_rows() {
    let spec = gen1();
    let champ = synthetic_champion(&spec, &[]);
    let raws = lockbox();
    let feats = encode(&spec, &raws);
    let lb = tape(&spec, &raws, &feats);
    let end = raws.last().unwrap().ts;
    let compiled = spec.compile().unwrap();
    let full = compiled.tape_labels(&lb, end);
    // The champion trained on the first half of the lockbox's span.
    let cut = (raws[0].ts + end) / 2;

    let mut clean = full.clone();
    let trained = exclude_champion_training(&lb, &mut clean, Some(cut));
    for (k, (f, c)) in full.iter().zip(&clean).enumerate() {
        let HeadLabels::Outcome(f) = f else { continue };
        let HeadLabels::Outcome(c) = c else { continue };
        let before = (0..lb.len())
            .filter(|&i| f[i].is_some() && lb[i].event.ts_ms < cut)
            .count();
        assert!(
            before > 0,
            "the fixture overlaps the champion's training window"
        );
        assert_eq!(
            trained[k], before as u64,
            "head {k}: every trained row dropped"
        );
        for i in 0..lb.len() {
            let want = if lb[i].event.ts_ms < cut { None } else { f[i] };
            assert_eq!(c[i], want, "head {k} row {i}");
        }
    }
    assert_eq!(
        exclude_champion_training(&lb, &mut full.clone(), None),
        vec![0; full.len()]
    );

    // Rolling origins since that cutoff: the windows partition the rows after it, each label
    // lands in exactly the window holding its event, and none before the cutoff survives.
    let mid = (cut + end) / 2;
    let windows = origin_labels(&lb, &full, &[cut, mid]);
    assert_eq!(windows.len(), 2);
    for (k, f) in full.iter().enumerate() {
        let HeadLabels::Outcome(f) = f else { continue };
        for i in 0..lb.len() {
            let ts = lb[i].event.ts_ms;
            let got: Vec<Option<f32>> = windows
                .iter()
                .map(|w| match &w[k] {
                    HeadLabels::Outcome(v) => v[i],
                    _ => None,
                })
                .collect();
            let want = match ts {
                t if t < cut => [None, None],
                t if t < mid => [f[i], None],
                _ => [None, f[i]],
            };
            assert_eq!(got, want, "head {k} row {i}");
        }
    }

    // Evidence blocks since that cutoff: each head's labelled rows strictly after it, in
    // ⌊√n⌋-row blocks (a bool head: min(⌊√n⌋, n_minority) blocks); every such label lands in exactly one block, none at or before the
    // cutoff, and the blocks returned are those whose labels rank models (both classes on
    // the bool head).
    let types = compiled.outcome_types();
    for (k, f) in full.iter().enumerate() {
        let HeadLabels::Outcome(f) = f else { continue };
        let rows: Vec<usize> = (0..lb.len()).filter(|&i| f[i].is_some()).collect();
        let ts: Vec<i64> = rows.iter().map(|&i| lb[i].event.ts_ms).collect();
        let class: Vec<bool> = rows.iter().map(|&i| f[i] >= Some(0.5)).collect();
        let bool_head = types.get(k) == Some(&ValueType::Bool);
        let cut_blocks = evidence_blocks(Some(cut), &ts, bool_head.then_some(&class[..]));
        let n = ts.iter().filter(|&&t| t > cut).count();
        let pos = rows
            .iter()
            .filter(|&&i| lb[i].event.ts_ms > cut && f[i] >= Some(0.5))
            .count();
        if bool_head && (pos == 0 || pos == n) {
            // One class after the cutoff: no block can rank models, so none is cut.
            assert!(cut_blocks.is_empty(), "head {k}: one class, no blocks");
            assert!(block_labels(&compiled, &lb, &full, k, Some(cut)).is_empty());
            continue;
        }
        assert!(n >= 9 && cut_blocks.len() >= 3, "head {k}: three blocks");
        let blocks = block_labels(&compiled, &lb, &full, k, Some(cut));
        let block_of = |t: i64| cut_blocks.iter().find(|b| (b.0..b.1).contains(&t));
        for (i, y) in f.iter().enumerate() {
            let t = lb[i].event.ts_ms;
            let Some(b) = y.and(block_of(t)) else {
                assert!(y.is_none() || t <= cut, "head {k} row {i}");
                continue;
            };
            let both = (0..lb.len())
                .filter(|&j| (b.0..b.1).contains(&lb[j].event.ts_ms))
                .filter_map(|j| f[j])
                .fold((false, false), |(p, q), v| (p || v >= 0.5, q || v < 0.5));
            let ranks = types.get(k) != Some(&ValueType::Bool) || both == (true, true);
            let got = blocks
                .iter()
                .filter(|(_, w)| matches!(&w[k], HeadLabels::Outcome(v) if v[i].is_some()))
                .count();
            assert_eq!(got, usize::from(ranks), "head {k} row {i}");
        }
        for (_, w) in &blocks {
            assert!(
                w[k].counts().0 >= n.isqrt(),
                "head {k}: ⌊√n⌋ rows per block"
            );
        }
    }

    // A champion that memorized its training rows (perfect there, a coin flip after) gets no
    // credit for them: scored on the clean rows only, whatever labels it is handed.
    let r = champion_rescore(&spec, &champ, &spec, &lb, &[]).unwrap();
    let HeadLabels::Outcome(y) = &full[0] else {
        panic!("booked is an outcome")
    };
    let memorized: Vec<f32> = (0..lb.len())
        .map(|i| match y[i] {
            Some(v) if lb[i].event.ts_ms < cut => v,
            _ => 0.5,
        })
        .collect();
    let mut heads = r.heads.clone();
    heads[0] = Some(HeadPreds::Value(memorized));
    let cheat = ChampionRescore {
        map: r.map.clone(),
        heads,
        unread: 0,
    };
    let leaky = champion_scores(&compiled, &cheat, &lb, &full, None)[0].unwrap();
    assert!(
        leaky > 0.7,
        "scored on its training rows the cheat wins: {leaky}"
    );
    let guarded = champion_scores(&compiled, &cheat, &lb, &full, Some(cut))[0];
    assert_eq!(
        guarded,
        champion_scores(&compiled, &cheat, &lb, &clean, None)[0]
    );
    assert!(
        guarded.is_none_or(|s| (s - 0.5).abs() < 1e-9),
        "a constant on the clean rows ranks nothing: {guarded:?}"
    );

    // The eval: same rows for every scorer, the cutoff recorded, the decision on clean rows.
    let ev = eval_in_job_cut(&spec, &champ, &spec, Some(cut));
    assert_eq!(ev.eval.champion_cutoff_ms, Some(cut));
    for (k, o) in ev.eval.outcomes.iter().enumerate() {
        assert_eq!(
            o.rows,
            clean[k].counts().0 as u64,
            "{}: rows after the cutoff",
            o.name
        );
    }
    assert_eq!(
        ev.champion,
        champion_scores(&compiled, &r, &lb, &clean, None),
        "champion scored on the candidate's rows"
    );

    // A cutoff that leaves too few rows for three blocks: not judged, and with every head
    // skipped nothing was judged: the job holds (no evidence, #68).
    let late = end - 5 * 60_000;
    let ev = eval_in_job_cut(&spec, &champ, &spec, Some(late));
    assert!(ev.eval.outcomes.iter().all(|o| o.origins.len() < 3));
    let d = decide(&ev.eval);
    assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
    assert!(
        d.reasons
            .iter()
            .filter(|r| r.contains("not judged"))
            .count()
            >= 2,
        "{:?}",
        d.reasons
    );

    // Rows excluded and no champion score left: never judged vs live alone.
    let mut e = eval_in_job_cut(&spec, &champ, &spec, Some(cut)).eval;
    e.outcomes.truncate(1);
    e.outcomes[0].champion = None;
    e.outcomes[0].live = Some(0.0);
    for o in &mut e.outcomes[0].origins {
        (o.champion, o.live) = (None, Some(0.0));
    }
    let d = decide(&e);
    assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
    assert!(
        d.reasons
            .iter()
            .any(|r| r.starts_with("booked: not judged: 0 paired evidence blocks")),
        "{:?}",
        d.reasons
    );
}

/// A bool head's block whose labels hold one class has no ranking information (every model
/// scores 0.5 there): `block_labels` returns no such block, so it adds no paired unit and the
/// verdict is the one on the other blocks alone; a head with only such blocks is not judged.
#[test]
fn single_class_blocks_are_no_paired_unit() {
    let spec = gen1();
    let champ = synthetic_champion(&spec, &[]);
    let raws = lockbox();
    let feats = encode(&spec, &raws);
    let lb = tape(&spec, &raws, &feats);
    let compiled = spec.compile().unwrap();
    let full = compiled.tape_labels(&lb, raws.last().unwrap().ts);
    let r = champion_rescore(&spec, &champ, &spec, &lb, &[]).unwrap();
    let booked = 0;
    let base = block_labels(&compiled, &lb, &full, booked, None);
    assert!(base.len() >= 6, "{} blocks", base.len());
    // Blocks 1 and 3 become one class (every label negative); the cut is unchanged.
    let mut one = full.clone();
    let HeadLabels::Outcome(y) = &mut one[booked] else {
        panic!("booked is an outcome")
    };
    let gone = [base[1].0, base[3].0];
    for (i, v) in y.iter_mut().enumerate() {
        let t = lb[i].event.ts_ms;
        if v.is_some() && gone.iter().any(|&(a, b)| (a..b).contains(&t)) {
            *v = Some(0.0);
        }
    }
    // Scored per block as eval in the job does; the candidate's edge depends on the block only.
    let origins = |blocks: Vec<((i64, i64), Vec<HeadLabels>)>| -> Vec<RollingOrigin> {
        blocks
            .into_iter()
            .map(|((start, _), l)| {
                let ch = champion_scores(&compiled, &r, &lb, &l, None)[booked];
                RollingOrigin {
                    origin_ms: start,
                    rows: l[booked].counts().0 as u64,
                    candidate: ch.unwrap() + 0.01 * (1 + (start / 60_000) % 3) as f64 - 0.015,
                    champion: ch,
                    live: None,
                    ..RollingOrigin::default()
                }
            })
            .collect()
    };
    let with = origins(block_labels(&compiled, &lb, &one, booked, None));
    let removed = origins(
        base.iter()
            .filter(|(b, _)| !gone.contains(b))
            .cloned()
            .collect(),
    );
    assert_eq!(with.len(), base.len() - 2, "no paired unit from them");
    assert_eq!(with, removed);
    let mut ev = eval_in_job(&spec, &champ, &spec).eval;
    ev.outcomes.truncate(1);
    ev.outcomes[0].origins = with;
    let d = decide(&ev);
    ev.outcomes[0].origins = removed;
    assert_eq!(d, decide(&ev), "same verdict as with the blocks removed");

    // Every block one class: no unit at all, not judged, the job holds.
    let mut all = full.clone();
    let HeadLabels::Outcome(y) = &mut all[booked] else {
        unreachable!()
    };
    y.iter_mut().flatten().for_each(|v| *v = 1.0);
    let none = block_labels(&compiled, &lb, &all, booked, None);
    assert!(none.is_empty());
    ev.outcomes[0].origins = origins(none);
    let d = decide(&ev);
    assert_eq!(d.kind, DecisionKind::Hold, "{:?}", d.reasons);
    assert!(
        d.reasons.iter().any(|r| r.contains("not judged")),
        "{:?}",
        d.reasons
    );
}

/// A balanced bool head (`n_minority ≥ ⌊√n⌋`) gets `⌊√n⌋` blocks: the verdict on them is the
/// verdict on the `⌊√n⌋`-row cut, for a candidate ahead of the champion and one behind it.
#[test]
fn balanced_bool_head_verdict_is_unchanged() {
    use watt_rl_sdk::schema::score::ranks_models;
    let spec = gen1();
    let champ = synthetic_champion(&spec, &[]);
    let raws = lockbox();
    let feats = encode(&spec, &raws);
    let lb = tape(&spec, &raws, &feats);
    let compiled = spec.compile().unwrap();
    let full = compiled.tape_labels(&lb, raws.last().unwrap().ts);
    let r = champion_rescore(&spec, &champ, &spec, &lb, &[]).unwrap();
    let booked = 0;
    let HeadLabels::Outcome(y) = &full[booked] else {
        panic!("booked is an outcome")
    };
    let rows: Vec<usize> = (0..lb.len()).filter(|&i| y[i].is_some()).collect();
    let pos = rows.iter().filter(|&&i| y[i] >= Some(0.5)).count();
    assert!(pos.min(rows.len() - pos) >= rows.len().isqrt(), "balanced");
    // The ⌊√n⌋-row cut (the rule before bool sizing), cut and filtered as block_labels does.
    let ts: Vec<i64> = rows.iter().map(|&i| lb[i].event.ts_ms).collect();
    let old = evidence_blocks(None, &ts, None);
    let mut starts: Vec<i64> = old.iter().map(|b| b.0).collect();
    starts.push(old.last().unwrap().1);
    let mut cut = origin_labels(&lb, &full, &starts);
    cut.pop();
    let t = compiled.outcome_types().get(booked).copied();
    let old: Vec<_> = old
        .into_iter()
        .zip(cut)
        .filter(|(_, l)| ranks_models(t, &l[booked]))
        .collect();
    let new = block_labels(&compiled, &lb, &full, booked, None);
    let mut ev = eval_in_job(&spec, &champ, &spec).eval;
    ev.outcomes.truncate(1);
    let mut kinds = Vec::new();
    for edge in [0.01, -0.01] {
        let origins = |blocks: &[((i64, i64), Vec<HeadLabels>)]| -> Vec<RollingOrigin> {
            blocks
                .iter()
                .map(|((start, _), l)| {
                    let ch = champion_scores(&compiled, &r, &lb, l, None)[booked];
                    RollingOrigin {
                        origin_ms: *start,
                        rows: l[booked].counts().0 as u64,
                        candidate: ch.unwrap() + edge * (1 + (start / 60_000) % 3) as f64,
                        champion: ch,
                        live: None,
                        ..RollingOrigin::default()
                    }
                })
                .collect()
        };
        ev.outcomes[0].origins = origins(&old);
        let before = decide(&ev).kind;
        ev.outcomes[0].origins = origins(&new);
        assert_eq!(decide(&ev).kind, before, "edge {edge}");
        kinds.push(before);
    }
    assert_eq!(kinds, [DecisionKind::Promote, DecisionKind::Reject]);
}
