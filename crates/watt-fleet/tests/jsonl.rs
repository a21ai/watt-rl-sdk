//! The fixture (every kind, the crate docs' row format) loads with the right entities, groups
//! and the global split; a bad row names its file and line.
use std::path::PathBuf;
use watt_fleet::{job, load_jsonl, node, pair, End, FleetEvent, Gpu, Kind, Profile, Role};

fn fixture() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/fleet.jsonl"
    ))
}

#[test]
fn every_kind_round_trips() {
    let (ev, ticks) = load_jsonl(&[fixture()]).unwrap();
    let kinds: Vec<Kind> = ev.iter().map(|e| e.kind).collect();
    use Kind::*;
    assert_eq!(
        kinds,
        [
            NodeOnline,
            NodeSample,
            AgentStep,
            RoleStep,
            JobQueued,
            JobWanted,
            JobOffer,
            JobOffer,
            JobHanded,
            JobRefused,
            ShieldFired,
            ThermalTrip,
            OwnerStop,
            JobEnded,
            NodeOffline
        ]
    );
    let ids: Vec<u64> = ev.iter().map(|e| e.id).collect();
    let (n1, j1, j2) = (node("n1"), job("j1"), job("j2"));
    let (o1, o2) = (pair("j1", "n1"), pair("j2", "n1"));
    assert_eq!(
        ids,
        [n1, n1, n1, n1, j1, n1, o1, o2, j1, j2, n1, n1, n1, j1, n1]
    );
    let want = Some("n1#7".to_string());
    assert!(ev[5..8].iter().all(|e| e.want == want));
    assert!(ev
        .iter()
        .filter(|e| e.kind != JobWanted && e.kind != JobOffer)
        .all(|e| e.want.is_none()));
    let s = &ev[1];
    assert_eq!(
        (s.gpu, s.usd_hr, s.on_ac, s.power_w),
        (Some(Gpu::Cuda), Some(0.42), Some(true), Some(310.0))
    );
    let a = &ev[2];
    assert_eq!(
        (a.profile, a.live_profile, a.p_balanced),
        (Some(Profile::Balanced), Some(Profile::Balanced), Some(0.62))
    );
    assert_eq!(
        (ev[3].role, ev[3].p_both_ai),
        (Some(Role::Embed), Some(0.05))
    );
    assert_eq!((ev[6].chosen, ev[7].chosen), (Some(true), Some(false)));
    assert_eq!((ev[13].end, ev[13].job_usd), (Some(End::Done), Some(0.012)));
    assert!(ev.windows(2).all(|w| w[0].ts_ms <= w[1].ts_ms));
    let [t]: [FleetEvent; 1] = ticks.try_into().unwrap();
    assert_eq!(
        (t.kind, t.id, t.net_usd, t.embed_queue),
        (FleetTick, 0, Some(0.004), Some(3.0))
    );
}

#[test]
fn bad_row_names_file_and_line() {
    let dir = std::env::temp_dir().join(format!("watt_fleet_bad_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("rows.jsonl");
    let good = std::fs::read_to_string(fixture()).unwrap();
    std::fs::write(&bad, format!("{good}\n{{\"kind\":\"AgentStep\",\"ts_ms\":1,\"node\":\"n1\",\"profile\":\"Turbo\"}}\n")).unwrap();
    let e = load_jsonl(std::slice::from_ref(&bad)).unwrap_err();
    assert!(
        e.starts_with(&format!("{}:18: unknown variant `Turbo`", bad.display())),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
