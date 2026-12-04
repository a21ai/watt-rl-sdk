//! Shape 1: a bool outcome, `occurs(..).within(..)` (ASG-shaped: did an inbound message lead
//! to a booked job?).

use watt::{hours, ms, occurs, Category, Event, Project};
use watt_rl_sdk::schema::score::roc_auc;
use watt_rl_sdk::schema::spec::{FieldType, ProjectSpec};

use crate::common::{
    assert_labels_match, counts, outcome, project_loc, read_tape, reference, tape_labels, tmp, Rng,
    Table, H, MIN,
};

// ---- project code
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Kind {
    Inbound,
    Outbound,
    JobBooked,
}
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Channel {
    Sms,
    Call,
}
#[derive(Event)]
struct Msg<'a> {
    #[watt(entity)]
    thread: u64,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: Kind,
    amount: f32,
    channel: Channel,
    urgent: Option<bool>,
    #[watt(text)]
    emb: &'a [i8],
    #[watt(skip)]
    _note: &'a str,
}
fn alert_project<'a>(rows: &'a [Msg<'a>]) -> Project<&'a [Msg<'a>]> {
    Project::new("toy-glass", "Alert")
        .events(rows)
        .outcome(
            "alert",
            occurs(Kind::JobBooked)
                .within(hours(4))
                .at(Kind::Inbound)
                .unless(Kind::Outbound),
        )
        .latency(ms(5))
}
// ---- end project code

/// 16 threads × 10 days; an inbound message every 6 hours. Urgent inbounds book a job within
/// 20 minutes 80% of the time, the rest 15%; 10% of inbounds get an outbound reply first (the
/// veto). The amount and channel are noise.
fn rows(emb: &[i8]) -> Vec<Msg<'_>> {
    let mut rng = Rng::new(1);
    let mut rows = Vec::new();
    for thread in 0..16u64 {
        for k in 0..(4 * 10) {
            let ts = k * 6 * H + thread as i64 * MIN;
            let urgent = [Some(true), Some(false), None][rng.below(3) as usize];
            let msg = |kind, ts_ms| Msg {
                thread,
                ts_ms,
                kind,
                amount: 0.0,
                channel: Channel::Sms,
                urgent: None,
                emb,
                _note: "",
            };
            rows.push(Msg {
                amount: rng.below(3) as f32,
                channel: [Channel::Sms, Channel::Call][rng.below(2) as usize],
                urgent,
                ..msg(Kind::Inbound, ts)
            });
            if rng.unit() < 0.1 {
                rows.push(msg(Kind::Outbound, ts + 10 * MIN));
            }
            if rng.unit() < if urgent == Some(true) { 0.8 } else { 0.15 } {
                rows.push(msg(Kind::JobBooked, ts + 20 * MIN));
            }
        }
    }
    rows
}

#[test]
fn toy_bool() {
    let loc = project_loc("toy_bool", include_str!("bool_outcome.rs"));
    let emb = [3i8, -4, 5];
    let mut rows = rows(&emb);
    let n_rows = rows.len();
    let n_inbound = rows.iter().filter(|r| r.kind == Kind::Inbound).count();
    rows.push(Msg {
        _note: "dup",
        ..rows[3]
    });
    let dir = tmp("bool");
    let (spec, tape) = alert_project(&rows).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.events.kinds, vec!["Inbound", "Outbound", "JobBooked"]);
    assert_eq!(spec.events.obs_dim, 1 + 2 + 1);
    assert_eq!(spec.events.emb_dim, 3);
    assert_eq!((tape.n_duplicates, tape.n_entities), (1, 16));
    assert_eq!(spec.head_names(), vec!["alert"]);

    // A bool field is its own spec type: one raw 0/1 slot, `"ty":"bool"` on the wire.
    let urgent = spec
        .events
        .fields
        .iter()
        .find(|f| f.name == "urgent")
        .unwrap();
    assert_eq!(
        (urgent.ty, urgent.slot, urgent.width),
        (FieldType::Bool, 3, 1)
    );
    let json = spec.to_json();
    assert!(json.contains(r#""name":"urgent","ty":"bool""#), "{json}");
    assert_eq!(ProjectSpec::from_json(&json).unwrap(), spec);

    // Tape round trip: every row once, labels from the tape == labels from the raw rows.
    let recs = read_tape(&spec, &tape);
    assert_eq!(recs.len(), n_rows);
    let labels = tape_labels(&spec, &recs, tape.last_ts_ms);
    let alert = outcome(&labels[0]);
    let want = reference(&rows[..n_rows], &spec.outcomes[0].query, tape.last_ts_ms);
    assert_labels_match(alert, &recs, &want);

    // The bool slot holds exactly 0.0 / 1.0 (no symlog), and both values occur.
    let slots: Vec<f32> = recs.iter().map(|r| r.feats[3]).collect();
    assert!(slots.iter().all(|v| *v == 0.0 || *v == 1.0));
    assert!(slots.contains(&0.0) && slots.contains(&1.0));
    // `watt-rl export` prints the bool as true/false.
    let shard = std::fs::read(&tape.train[0]).unwrap();
    let out = watt_rl_sdk::event::shard_json(&shard, &spec.events, usize::MAX).unwrap();
    assert!(
        out.contains(r#""urgent":true"#) && out.contains(r#""urgent":false"#),
        "{out}"
    );

    // Label counts: only inbounds are labelled, all but the last few hours' are, both classes.
    let (labelled, _) = counts(alert);
    let pos = alert.iter().filter(|l| **l == Some(1.0)).count();
    for (l, r) in alert.iter().zip(&recs) {
        assert!(l.is_none() || r.kind == Kind::Inbound.index());
    }
    assert!(
        labelled <= n_inbound && labelled + 16 >= n_inbound,
        "{labelled}/{n_inbound}"
    );
    assert!(pos > 30 && labelled - pos > 30, "pos {pos} of {labelled}");

    // Fit: AUC of the lookup table on the lockbox vs chance (a constant scores 0.5).
    let mut table = Table::default();
    let (mut preds, mut ys) = (Vec::new(), Vec::new());
    for (r, l) in recs.iter().zip(alert) {
        match (l, r.lockbox) {
            (Some(y), false) => table.add(&r.feats, *y),
            (Some(y), true) => {
                preds.push(table.mean(&r.feats));
                ys.push(*y >= 0.5);
            }
            (None, _) => {}
        }
    }
    let base = roc_auc(&vec![0.5; ys.len()], &ys);
    let fit = roc_auc(&preds, &ys);
    println!(
        "toy_bool: loc {loc}, labels alert {labelled} ({pos} pos), lockbox {} rows, \
         auc fit {fit:.3} vs baseline {base:.3}",
        ys.len()
    );
    assert!(fit > base + 0.15, "auc {fit} vs {base}");
    let _ = std::fs::remove_dir_all(&dir);
}
