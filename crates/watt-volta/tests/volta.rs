//! Volta's spec is valid and pinned, `spec.json` is current, and a synthetic fleet tape builds
//! with every outcome head labelled.
use watt_fleet::{job, node, pair, End, FleetEvent, Kind, ROLES};

const MIN: i64 = 60_000;

/// 6 nodes × 2 days: a role step and a want every 15 minutes per node (two offers, the first
/// handed), its job ending (every third fails), a node dropping every 4 hours, and a fleet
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
                        ..ev(job(&jid), ts, Kind::JobHanded)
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
    // rows) and `.explore(0.05)` (the act epsilon as data). Tape and heads unchanged.
    assert_eq!(spec.version_id(), "db47affb3f1632ab");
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
