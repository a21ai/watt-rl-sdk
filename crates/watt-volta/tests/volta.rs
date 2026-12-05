//! Volta's spec is valid and pinned, `spec.json` is current, and a synthetic fleet tape builds
//! with every outcome head labelled.
use watt::HeadLabels;
use watt_fleet::{job, node, pair, End, FleetEvent, Kind, ReasonClass, ROLES};

const MIN: i64 = 60_000;

/// 6 nodes × 2 days: a role step and a want every 15 minutes per node (two offers, the first
/// handed), its job ending on the job and mirrored on the pair (every third fails), a node dropping every 4 hours, and a fleet
/// tick per step on the global stream.
fn fleet() -> (Vec<FleetEvent>, Vec<FleetEvent>) {
    let (mut rows, mut ticks) = (Vec::new(), Vec::new());
    for step in 0..(4 * 24 * 2) {
        let ts = step * 15 * MIN;
        ticks.push(FleetEvent {
            ts_ms: ts,
            kind: Kind::FleetTick,
            net_usd: Some((step % 7) as f32 - 3.0),
            online_nodes: Some(6.0),
            ..FleetEvent::default()
        });
        for n in 0..6i64 {
            let (nid, ts) = (format!("n{n}"), ts + n * MIN);
            let ev = |id, ts_ms, kind| FleetEvent {
                id,
                ts_ms,
                kind,
                ..FleetEvent::default()
            };
            rows.push(FleetEvent {
                role: Some(ROLES[((step + n) % 5) as usize]),
                applied: Some(true),
                propensity: Some(0.8),
                power_w: Some(120.0 + n as f32),
                ..ev(node(&nid), ts, Kind::RoleStep)
            });
            if (step + n) % 16 == 0 {
                rows.push(ev(node(&nid), ts + 5 * MIN, Kind::NodeOffline));
            }
            let want = Some(format!("{nid}.{step}"));
            rows.push(FleetEvent {
                want: want.clone(),
                ..ev(node(&nid), ts, Kind::JobWanted)
            });
            for k in 0..2 {
                let jid = format!("j{step}.{n}.{k}");
                let handed = k == 0;
                rows.push(FleetEvent {
                    want: want.clone(),
                    chosen: Some(handed),
                    propensity: Some(if handed { 0.7 } else { 0.3 }),
                    dataset_warm: Some(k == 1),
                    ..ev(pair(&jid, &nid), ts, Kind::JobOffer)
                });
                rows.push(FleetEvent {
                    ask_memory_mib: Some(2048.0),
                    ..ev(job(&jid), ts - 2 * MIN, Kind::JobQueued)
                });
                if handed {
                    let ended = FleetEvent {
                        end: Some(if step % 3 == 0 {
                            End::Failed
                        } else {
                            End::Done
                        }),
                        job_usd: Some((step % 5) as f32 * 0.01),
                        run_ms: Some(600_000.0),
                        ..ev(job(&jid), ts + 10 * MIN, Kind::JobEnded)
                    };
                    rows.push(FleetEvent {
                        wait_ms: Some(120_000.0),
                        ..ev(pair(&jid, &nid), ts, Kind::JobHanded)
                    });
                    rows.push(FleetEvent {
                        id: pair(&jid, &nid),
                        ..ended.clone()
                    });
                    rows.push(ended);
                }
            }
        }
    }
    rows.sort_by_key(|e| e.ts_ms);
    (rows, ticks)
}

#[test]
fn spec_is_pinned_and_spec_json_current() {
    let spec = watt_volta::project(&[], &[]).spec::<FleetEvent>(0).unwrap();
    assert_eq!(
        spec.head_names(),
        [
            "job_ok",
            "queue_wait",
            "node_drop",
            "node_role",
            "place_job"
        ]
    );
    // Moved from aef76df4db64c758 by `target_only` on the live policy's logged fields; then
    // from c4660af2badd7372 by `.rows(..)` (the fleet row format, so the spec alone syncs the
    // rows) and `.explore(0.05)` (the act epsilon as data); then from db47affb3f1632ab by the
    // placement fields (`native`, `arch`, `serving`, `reason_class`) and `place_job`'s
    // relevance moving from `job_usd` to completion (`job_ok`: one unit for every job).
    assert_eq!(spec.version_id(), "eabab99dd13a68d0");
    assert_eq!(spec.target_warnings(), Vec::<String>::new());
    let file = include_str!("../spec.json");
    assert_eq!(
        file.trim_end(),
        spec.to_json(),
        "regenerate: cargo run -q -p watt-volta -- --print-spec > crates/watt-volta/spec.json"
    );
}

#[test]
fn synthetic_fleet_builds_and_outcomes_label() {
    let (rows, ticks) = fleet();
    let dir = std::env::temp_dir().join(format!("watt_volta_{}", std::process::id()));
    let (spec, tape) = watt_volta::project(&rows, &ticks)
        .build_local(&dir)
        .unwrap();
    let summary = watt::label_summary(&spec, &rows, tape.last_ts_ms).unwrap();
    for s in summary.iter().take(3) {
        assert!(s.labelled > 0 && s.warning.is_none(), "{s:?}");
    }
    // The act (IPS propensity) and the rank (logged `chosen` + propensity) still label from
    // target-only fields: on the tape, only masked out of the model's input.
    for s in &summary[3..] {
        assert!(s.labelled > 0, "{s:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One placement on pair `j@n` at `ts`: the offer (handed), the hand-out and the end mirrored
/// on the pair, as Mission Control writes them.
fn placement(j: &str, n: &str, ts: i64, end: End, class: ReasonClass) -> Vec<FleetEvent> {
    let p = pair(j, n);
    let ev = |ts_ms, kind| FleetEvent {
        id: p,
        ts_ms,
        kind,
        ..FleetEvent::default()
    };
    vec![
        FleetEvent {
            want: Some(format!("{n}.{ts}")),
            chosen: Some(true),
            propensity: Some(0.95),
            native: Some(true),
            ..ev(ts, Kind::JobOffer)
        },
        FleetEvent {
            wait_ms: Some(1_000.0),
            ..ev(ts + 1_000, Kind::JobHanded)
        },
        FleetEvent {
            end: Some(end),
            reason_class: Some(class),
            run_ms: Some(600_000.0),
            ..ev(ts + 10 * MIN, Kind::JobEnded)
        },
    ]
}

/// `job_ok` labels the pair's `JobHanded` from the `JobEnded` mirrored on the pair, and
/// `place_job`'s relevance is the same completion: a native training job killed by infra
/// scores 0, a clean one 1 (training jobs earn no `job_usd`, so the old relevance scored both 0).
#[test]
fn placement_labels_read_the_pair_stream() {
    let spec = watt_volta::project(&[], &[]).spec::<FleetEvent>(0).unwrap();
    let names = spec.head_names();
    let (ok, place) = (
        names.iter().position(|h| *h == "job_ok").unwrap(),
        names.iter().position(|h| *h == "place_job").unwrap(),
    );
    let mut rows = placement("good", "n1", 0, End::Done, ReasonClass::Unknown);
    rows.extend(placement("bad", "n1", MIN, End::Failed, ReasonClass::Infra));
    let labels = watt::labels(&spec, &rows, 13 * 60 * MIN).unwrap();
    let of = |p: u64| &labels.iter().find(|(e, _)| *e == p).unwrap().1;
    for (p, done, reward) in [
        (pair("good", "n1"), 1.0, 1.0),
        (pair("bad", "n1"), 0.0, 0.0),
    ] {
        let heads = of(p);
        let HeadLabels::Outcome(job_ok) = &heads[ok] else {
            panic!("job_ok is an outcome")
        };
        assert_eq!(job_ok[1], Some(done), "job_ok at the pair's JobHanded");
        let HeadLabels::Rank(rel) = &heads[place] else {
            panic!("place_job is a rank")
        };
        assert_eq!(
            rel[0],
            Some(reward),
            "place_job relevance at the handed offer"
        );
    }
}
