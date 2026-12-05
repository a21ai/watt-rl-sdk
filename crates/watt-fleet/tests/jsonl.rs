//! The fixture (every kind, the crate docs' row format) loads through `watt::rows::load_rows`
//! with the right entities, groups, text embeddings, global split, and bit-identical encoding to
//! derived [`FleetEvent`]s; a bad row names its file and line.
use std::path::PathBuf;
use watt::{Category, Event};
use watt_fleet::{Arch, End, FleetEvent, Gpu, Kind, Profile, ReasonClass, Role};

fn fixture() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/fleet.jsonl"
    ))
}

fn entity_id(key: &str) -> u64 {
    watt::__private::EventEntity::entity_id(&key)
}

fn spec() -> watt::ProjectSpec {
    watt_volta::project(&[], &[]).spec::<FleetEvent>(0).unwrap()
}

fn bits(ev: &impl Event, width: usize) -> Vec<u32> {
    let mut x = vec![0.0f32; width];
    ev.encode(&mut x);
    x.into_iter().map(f32::to_bits).collect()
}

#[test]
fn every_kind_round_trips_and_matches_fleet_event_encoding() {
    let sp = spec();
    let (ev, ticks) = watt::load_rows(&sp, &[fixture()]).unwrap();
    let kinds: Vec<u16> = ev.iter().map(Event::kind).collect();
    use Kind::*;
    let want_kinds: Vec<u16> = [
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
        JobEnded,
        NodeOffline,
    ]
    .into_iter()
    .map(Category::index)
    .collect();
    assert_eq!(kinds, want_kinds);

    let ids: Vec<u64> = ev.iter().map(Event::entity).collect();
    let (n1, j1, j2) = (
        entity_id("node:n1"),
        entity_id("job:j1"),
        entity_id("job:j2"),
    );
    let (o1, o2) = (entity_id("pair:j1@n1"), entity_id("pair:j2@n1"));
    assert_eq!(
        ids,
        [n1, n1, n1, n1, j1, n1, o1, o2, o1, j2, n1, n1, n1, j1, o1, n1]
    );

    let want_group = Some(entity_id("n1#7"));
    assert!(ev[5..8].iter().all(|e| e.group() == want_group));
    assert!(ev
        .iter()
        .filter(|e| e.kind() != JobWanted.index() && e.kind() != JobOffer.index())
        .all(|e| e.group().is_none()));

    // Bit-identical encoding parity against derived FleetEvent on representative rows.
    let w = sp.events.obs_dim as usize;
    let sample = FleetEvent {
        id: n1,
        ts_ms: ev[1].ts_ms(),
        kind: NodeSample,
        gpu: Some(Gpu::Cuda),
        gpu_temp_c: Some(64.5),
        gpu_util_pct: Some(91.0),
        vram_used_pct: Some(70.0),
        vram_mb: Some(24576.0),
        mem_mb: Some(65536.0),
        power_w: Some(310.0),
        owner_load: Some(0.05),
        hid: Some(0.0),
        jitter_ms: Some(1.2),
        on_ac: Some(true),
        usd_hr: Some(0.42),
        pearl_rate: Some(1.1),
        rx_rate: Some(0.0),
        embed_rate: Some(120.0),
        decide_rate: Some(0.0),
        chat_tok_s: Some(0.0),
        revenue_usd: Some(0.0012),
        energy_usd: Some(0.0004),
        serve_revenue_usd: Some(0.0009),
        ..FleetEvent::default()
    };
    assert_eq!(bits(&ev[1], w), bits(&sample, w));

    let offer = FleetEvent {
        id: o1,
        ts_ms: ev[6].ts_ms(),
        kind: JobOffer,
        want: Some("n1#7".into()),
        chosen: Some(true),
        propensity: Some(0.8),
        dataset_warm: Some(true),
        native: Some(true),
        arch: Some(Arch::MinGru),
        hidden: Some(224.0),
        layers: Some(4.0),
        params: Some(2_408_448.0),
        ask_memory_mib: Some(2048.0),
        gpu_want: Some(Gpu::Cuda),
        gpu: Some(Gpu::Cuda),
        serving: Some(false),
        ..FleetEvent::default()
    };
    assert_eq!(bits(&ev[6], w), bits(&offer, w));

    let agent = FleetEvent {
        id: n1,
        ts_ms: ev[2].ts_ms(),
        kind: AgentStep,
        profile: Some(Profile::Balanced),
        applied: Some(true),
        propensity: Some(0.62),
        net_usd: Some(0.0031),
        live_profile: Some(Profile::Balanced),
        p_full_mine: Some(0.1),
        p_balanced: Some(0.62),
        p_serve_first: Some(0.08),
        p_efficiency70: Some(0.05),
        p_stealth35: Some(0.05),
        p_battery_eco: Some(0.04),
        p_autonomous_disconnect: Some(0.03),
        p_emergency_shed: Some(0.03),
        ..FleetEvent::default()
    };
    assert_eq!(bits(&ev[2], w), bits(&agent, w));

    let role = FleetEvent {
        id: n1,
        ts_ms: ev[3].ts_ms(),
        kind: RoleStep,
        role: Some(Role::Embed),
        applied: Some(true),
        propensity: Some(0.7),
        live_role: Some(Role::Embed),
        p_mine: Some(0.1),
        p_embed: Some(0.7),
        p_decide: Some(0.1),
        p_both_ai: Some(0.05),
        p_sandbox: Some(0.05),
        ..FleetEvent::default()
    };
    assert_eq!(bits(&ev[3], w), bits(&role, w));

    // JobEnded mirrored on job and pair, with 128-wide i8 text embedding.
    let (ej, ep) = (&ev[13], &ev[14]);
    let ended = FleetEvent {
        id: j1,
        ts_ms: ej.ts_ms(),
        kind: JobEnded,
        end: Some(End::Done),
        run_ms: Some(4000.0),
        wait_ms: Some(2000.0),
        job_usd: Some(0.012),
        reason_class: Some(ReasonClass::Unknown),
        ..FleetEvent::default()
    };
    assert_eq!(bits(ej, w), bits(&ended, w));
    assert_eq!(bits(ep, w), bits(ej, w));
    let (scale, text) = ej.text().unwrap();
    assert!((scale - 1.0 / 127.0).abs() < 1e-7);
    assert_eq!((text.len(), text[0], text[1]), (128, -127, -90));
    assert_eq!(ep.text(), ej.text());
    assert!(ev
        .iter()
        .filter(|e| e.kind() != JobEnded.index())
        .all(|e| e.text().is_none()));
    assert!(ev.windows(2).all(|w| w[0].ts_ms() <= w[1].ts_ms()));

    // Global FleetTick event.
    assert_eq!(ticks.len(), 1);
    assert_eq!(
        (ticks[0].kind(), ticks[0].entity(), ticks[0].global()),
        (FleetTick.index(), 0, true)
    );
}

#[test]
fn bad_row_names_file_and_line() {
    let dir = std::env::temp_dir().join(format!("watt_fleet_bad_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let bad = dir.join("rows.jsonl");
    let good = std::fs::read_to_string(fixture()).unwrap();
    std::fs::write(
        &bad,
        format!(
            "{good}\n{{\"kind\":\"AgentStep\",\"ts_ms\":1,\"node\":\"n1\",\"profile\":\"Turbo\"}}\n"
        ),
    )
    .unwrap();
    let e = watt::load_rows(&spec(), std::slice::from_ref(&bad)).unwrap_err();
    assert!(
        e.starts_with(&format!("{}:19:", bad.display())) && e.contains("Turbo"),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
