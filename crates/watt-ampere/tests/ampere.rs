//! Ampere builds over a synthetic fleet tape, every head labels both ways, and the committed
//! `spec.json` is the spec `watt-ampere` prints.
use watt_fleet::{node, FleetEvent, Kind, Profile, PROFILES};

fn ev(id: u64, ts_ms: i64, kind: Kind) -> FleetEvent {
    FleetEvent {
        id,
        ts_ms,
        kind,
        ..FleetEvent::default()
    }
}

/// Two nodes, 2 h each: a sample and an agent step every 2 s; one thermal trip and one owner
/// stop per node per 40 min, so both bool heads see both classes.
fn tape() -> Vec<FleetEvent> {
    let mut out = Vec::new();
    for (n, name) in ["a", "b"].iter().enumerate() {
        let id = node(name);
        for i in 0..3600i64 {
            let ts = i * 2_000 + n as i64;
            let mut s = ev(id, ts, Kind::NodeSample);
            s.usd_hr = Some(0.2 + (i % 50) as f32 / 100.0);
            s.gpu_temp_c = Some(60.0 + (i % 40) as f32 / 2.0);
            out.push(s);
            let mut a = ev(id, ts + 1, Kind::AgentStep);
            a.profile = Some(PROFILES[(i as usize + n) % PROFILES.len()]);
            a.applied = Some(true);
            a.propensity = Some(1.0);
            a.net_usd = Some(0.001 * (i % 7) as f32);
            out.push(a);
            if i % 1200 == 600 {
                out.push(ev(id, ts + 1_500, Kind::ThermalTrip));
            }
            if i % 1200 == 900 {
                out.push(ev(id, ts + 1_500, Kind::OwnerStop));
            }
        }
    }
    out.sort_by_key(|e| e.ts_ms);
    out
}

#[test]
fn builds_and_every_head_labels() {
    let ev = tape();
    let dir = std::env::temp_dir().join(format!("watt_ampere_{}", std::process::id()));
    let (spec, tape) = watt_ampere::project(&ev, &[]).build_local(&dir).unwrap();
    assert_eq!(
        spec.head_names(),
        ["thermal_trip", "owner_stop", "earn", "action"]
    );
    assert_eq!(spec.acts[0].choices.len(), 8);
    assert_eq!(
        spec.acts[0].choices[7],
        format!("{:?}", Profile::EmergencyShed)
    );
    assert_eq!(spec.acts[0].propensity.as_deref(), Some("propensity"));
    // Moved from 708fe726fd77a099: the shared FleetEvent's `p_<choice>` names follow the Watt
    // Training convention (`p_efficiency70`, `p_stealth35`) and the role outputs joined it.
    assert_eq!(spec.version_id(), "d6f4a7c190317b72");
    for h in watt::label_summary(&spec, &ev, tape.last_ts_ms).unwrap() {
        assert!(h.labelled > 0 && h.warning.is_none(), "{h:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn committed_spec_json_is_current() {
    let spec = watt_ampere::project(&[], &[])
        .spec::<FleetEvent>(0)
        .unwrap();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/spec.json");
    let committed = std::fs::read_to_string(path).unwrap();
    assert_eq!(
        committed.trim_end(),
        spec.to_json(),
        "regenerate: cargo run -p watt-ampere > {path}"
    );
}
