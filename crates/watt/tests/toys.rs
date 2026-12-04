//! One toy project per outcome shape, each written exactly as a project would, then checked
//! end to end: derive → spec → label-free tape → labels from the tape (what `watt-train`
//! does) equal labels from the raw rows.

use std::collections::HashMap;
use std::path::PathBuf;

use watt::{hours, ms, occurs, value, Category, Event, Project};
use watt_rl_sdk::schema::outcome::{EventAccess, Query};
use watt_rl_sdk::schema::score::{HeadLabels, SlotEvent};
use watt_rl_sdk::schema::spec::ProjectSpec;
use watt_rl_sdk::tape::{TapeRecordRef, Wt02ShardReader};

// ---- toy 1: a bool outcome (ASG-shaped) ------------------------------------------- project code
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
// ---- end project code (toy 1: 38 lines) ---------------------------------------------------

// ---- toy 2: a number outcome (Shreddy's-shaped) ----------------------------------- project code
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Till {
    Sale,
    Close,
}
#[derive(Event)]
struct Sale {
    #[watt(entity)]
    store: u32,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: Till,
    amount: f64,
}
fn sales_project(rows: &[Sale]) -> Project<&[Sale]> {
    Project::new("toy-tacos", "Salsa")
        .events(rows)
        .outcome("sales_6h", value("amount").sum().over(hours(6)))
        .outcome("sales_to_close", value("amount").sum().until(Till::Close))
        .latency(ms(2))
}
// ---- end project code (toy 2: 22 lines) ---------------------------------------------------

const H: i64 = 3_600_000;

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("watt_toy_{name}_{}", std::process::id()))
}

/// What `watt-train` does: read the shards, group by entity in stream order, label.
fn tape_labels(spec: &ProjectSpec, tape: &watt::BuiltTape) -> Vec<Vec<HeadLabels>> {
    let mut files: Vec<PathBuf> = tape
        .train
        .iter()
        .chain(&tape.val)
        .chain(&tape.lockbox)
        .cloned()
        .collect();
    files.sort();
    let mut order: Vec<u32> = Vec::new();
    let mut by: HashMap<u32, Vec<(u16, i64, Vec<f32>)>> = HashMap::new();
    for f in files {
        let bytes = std::fs::read(&f).unwrap();
        let mut r = Wt02ShardReader::new(&bytes).unwrap();
        while let Some(Ok(raw)) = r.next_raw() {
            let rec = TapeRecordRef::decode(raw).unwrap();
            let mut feats = vec![0.0f32; spec.events.obs_dim as usize];
            rec.copy_features_into(&mut feats);
            assert_eq!(rec.action(0), None, "the tape carries no labels");
            by.entry(rec.tenant_id)
                .or_insert_with(|| {
                    order.push(rec.tenant_id);
                    Vec::new()
                })
                .push((rec.stream_id, rec.ts_ms, feats));
        }
    }
    let compiled = spec.compile().unwrap();
    order
        .iter()
        .map(|t| {
            let evs: Vec<SlotEvent<'_>> = by[t]
                .iter()
                .map(|(k, ts, f)| SlotEvent {
                    schema: &spec.events,
                    kind: *k,
                    ts_ms: *ts,
                    features: f,
                })
                .collect();
            compiled.labels(&evs, tape.last_ts_ms)
        })
        .collect()
}

/// Raw-row view for the reference labels.
struct Raw<'a, E: Event>(&'a E, &'a [&'static str]);
impl<E: Event> EventAccess for Raw<'_, E> {
    fn kind(&self) -> &str {
        self.1[usize::from(self.0.kind())]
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

fn reference<E: Event>(rows: &[E], q: &str, end: i64) -> Vec<Vec<Option<f32>>> {
    let q = Query::parse(q).unwrap();
    let mut order: Vec<u64> = Vec::new();
    let mut by: HashMap<u64, Vec<&E>> = HashMap::new();
    for r in rows {
        by.entry(r.entity())
            .or_insert_with(|| {
                order.push(r.entity());
                Vec::new()
            })
            .push(r);
    }
    order
        .iter()
        .map(|e| {
            let evs: Vec<Raw<'_, E>> = by[e].iter().map(|r| Raw(*r, E::KINDS)).collect();
            let mut out = vec![None; evs.len()];
            q.evaluate(&evs, end, &mut out);
            out
        })
        .collect()
}

#[test]
fn bool_outcome_project_end_to_end() {
    let emb = [3i8, -4, 5];
    let mut rows = Vec::new();
    for t in 0..6u64 {
        for h in 0..(24 * 8) {
            let kind = match (h + t as i64) % 9 {
                0 => Kind::JobBooked,
                1 | 4 => Kind::Outbound,
                _ => Kind::Inbound,
            };
            rows.push(Msg {
                thread: t,
                ts_ms: h * H,
                kind,
                amount: (h % 7) as f32,
                channel: if h % 2 == 0 {
                    Channel::Sms
                } else {
                    Channel::Call
                },
                urgent: (h % 5 == 0).then_some(true),
                emb: &emb,
                _note: "",
            });
        }
    }
    let dup = Msg {
        _note: "dup",
        ..rows[3]
    };
    rows.push(dup);
    let dir = tmp("alert");
    let (spec, tape) = alert_project(&rows).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.events.kinds, vec!["Inbound", "Outbound", "JobBooked"]);
    assert_eq!(spec.events.obs_dim, 1 + 2 + 1);
    assert_eq!(spec.events.emb_dim, 3);
    assert_eq!((tape.n_duplicates, tape.n_entities), (1, 6));
    assert_eq!(spec.head_names(), vec!["alert"]);
    let got = tape_labels(&spec, &tape);
    let want = reference(
        &rows[..rows.len() - 1],
        &spec.outcomes[0].query,
        tape.last_ts_ms,
    );
    let got: Vec<Vec<Option<f32>>> = got
        .into_iter()
        .map(|mut h| match h.remove(0) {
            HeadLabels::Outcome(l) => l,
            HeadLabels::Act(_) => panic!("outcome head"),
        })
        .collect();
    assert_eq!(got, want);
    assert!(got.iter().flatten().any(|l| *l == Some(1.0)));
    assert!(got.iter().flatten().any(|l| *l == Some(0.0)));
    assert!(got.iter().flatten().any(Option::is_none));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn number_outcome_project_end_to_end() {
    let mut rows = Vec::new();
    for s in 0..3u32 {
        for h in 0..(24 * 6) {
            rows.push(Sale {
                store: s,
                ts_ms: h * H,
                kind: if h % 12 == 11 {
                    Till::Close
                } else {
                    Till::Sale
                },
                amount: f64::from((h % 5) as u32) * 2.5 + f64::from(s),
            });
        }
    }
    let dir = tmp("sales");
    let (spec, tape) = sales_project(&rows).build_local(&dir).unwrap();
    assert_eq!(spec.events.obs_dim, 1);
    let got = tape_labels(&spec, &tape);
    for (k, o) in spec.outcomes.iter().enumerate() {
        let want = reference(&rows, &o.query, tape.last_ts_ms);
        for (g, w) in got.iter().zip(&want) {
            let HeadLabels::Outcome(g) = &g[k] else {
                panic!("outcome head")
            };
            assert_eq!(g.len(), w.len());
            for (a, b) in g.iter().zip(w) {
                match (a, b) {
                    (Some(a), Some(b)) => {
                        assert!((a - b).abs() < 1e-2 * b.abs().max(1.0), "{a} {b}")
                    }
                    (None, None) => {}
                    other => panic!("{}: {other:?}", o.name),
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_outcomes_fail_at_spec_time() {
    let rows: Vec<Sale> = Vec::new();
    let p = Project::new("toy", "X")
        .events(&rows[..])
        .outcome("bad", value("nope").sum().over(hours(1)));
    assert!(p
        .spec::<Sale>(0)
        .unwrap_err()
        .contains("not a number field"));
}

#[test]
fn categories_map_from_external_names() {
    assert_eq!(Kind::from_name("job-booked"), Some(Kind::JobBooked));
    assert_eq!(Kind::from_name("INBOUND"), Some(Kind::Inbound));
    assert_eq!(Kind::from_name("nope"), None);
    assert_eq!(Channel::from_index(1), Some(Channel::Call));
    assert_eq!(Channel::from_index(2), None);
}
