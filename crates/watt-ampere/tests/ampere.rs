//! Ampere builds over a synthetic fleet tape, every head labels both ways, and the committed
//! `spec.json` is the spec `watt-ampere` prints.
use watt_fleet::{FleetEvent, Kind, Profile, PROFILES};

fn node(id: &str) -> u64 {
    watt::__private::EventEntity::entity_id(&format!("node:{id}"))
}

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
    // Training convention (`p_efficiency70`, `p_stealth35`) and the role outputs joined it;
    // then from d6f4a7c190317b72 by `target_only` on the live policy's logged fields; then
    // from 760f3a2166821524 by `.rows(..)` (the fleet row format, so the spec alone syncs the
    // rows) and `.explore(0.05)` (the act epsilon as data); then from 0da92c99468812dd by the
    // shared FleetEvent's placement fields (`native`, `arch`, `serving`, `reason_class`); then
    // from b00bc66b77daff55 by its dollar fields (`revenue_usd`, `energy_usd`,
    // `serve_revenue_usd`); then from c9140b0d3205ac5c by its raw GPU and job size facts
    // (`hidden`, `layers`, `params`, `gpu_vram_mb`, `display`, `unified_memory`); then from
    // e6a95294a3d732c1 by `reason_class` becoming `#[watt(target)]` (a pattern-matched class,
    // no model input column); then from e03c706aeb629621 by `.text(TEXT_DIM, TEXT_MODEL)`
    // (`JobEnded.text`, the redacted end reason's 128-wide embedding); then from
    // 8de102189f071676 by `TEXT_MODEL` = the served model `qwen3-vl-embedding-2b` (was a
    // placeholder); then from 39eccfb864f7aa65 by the 4 live `ReasonClass` serving variants.
    assert_eq!(spec.version_id(), "216e269696cd1994");
    assert_eq!(
        (spec.events.emb_dim, spec.events.emb_model.as_deref()),
        (128, Some(watt_fleet::TEXT_MODEL))
    );
    let reason = spec.events.fields.iter().find(|f| f.name == "reason_class");
    assert!(reason.unwrap().is_target());
    assert!(spec
        .input_schema()
        .fields
        .iter()
        .all(|f| f.name != "reason_class"));
    assert_eq!(spec.target_warnings(), Vec::<String>::new());
    for h in watt::label_summary(&spec, &ev, tape.last_ts_ms).unwrap() {
        assert!(h.labelled > 0 && h.warning.is_none(), "{h:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn committed_spec_json_is_current() {
    let spec = watt_ampere::project(&[], &[]).spec(0).unwrap();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/spec.json");
    let committed = std::fs::read_to_string(path).unwrap();
    assert_eq!(
        committed.trim_end(),
        spec.to_json(),
        "regenerate: cargo run -q -p watt-ampere -- --print-spec > {path}"
    );
}

fn local(rows: &[String], dir: &std::path::Path) -> Result<String, String> {
    let spec = watt_ampere::project(&[], &[]).spec(0)?;
    let paths: Vec<std::path::PathBuf> = rows.iter().map(Into::into).collect();
    let (spec, tape) = watt::build_rows_local(&spec, &paths, dir)?;
    let spec_path = dir.join("spec.json");
    std::fs::write(&spec_path, spec.to_json())
        .map_err(|e| format!("{}: {e}", spec_path.display()))?;
    Ok(format!(
        "{} records, spec {}",
        tape.n_records(),
        spec.version_id()
    ))
}

/// The synthetic tape as Mission Control's JSON Lines rows builds through `--local` with every
/// head labelled (no warning line) and Ampere's pinned spec.
#[test]
fn local_from_jsonl_rows_labels_every_head() {
    let dir = std::env::temp_dir().join(format!("watt_ampere_rows_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut text = String::new();
    for e in tape() {
        let name = if e.id == node("a") { "a" } else { "b" };
        text += &format!(
            r#"{{"kind":"{:?}","ts_ms":{},"node":"{name}""#,
            e.kind, e.ts_ms
        );
        let fields = [("usd_hr", e.usd_hr), ("gpu_temp_c", e.gpu_temp_c)];
        for (k, v) in fields
            .iter()
            .chain(&[("propensity", e.propensity), ("net_usd", e.net_usd)])
        {
            if let Some(v) = v {
                text += &format!(r#","{k}":{v}"#);
            }
        }
        if let (Some(p), Some(a)) = (e.profile, e.applied) {
            text += &format!(r#","profile":"{p:?}","applied":{a}"#);
        }
        text += "}\n";
    }
    let rows = dir.join("rows.jsonl");
    std::fs::write(&rows, text).unwrap();
    let out = local(&[rows.display().to_string()], &dir.join("tape")).unwrap();
    assert_eq!(
        out,
        format!("{} records, spec 216e269696cd1994", tape().len())
    );
    assert!(dir.join("tape/spec.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The every-kind fixture (a directory argument) loads, and is refused with the reason: its 16
/// rows are too few for a train/val/lockbox split.
#[test]
fn local_from_fixture_dir_says_why() {
    let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/../watt-fleet/tests/fixtures");
    let dir = std::env::temp_dir().join(format!("watt_ampere_fixture_{}", std::process::id()));
    let e = local(&[fixtures.to_string()], &dir).unwrap_err();
    assert!(e.contains("need at least 3 (train, val, lockbox)"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}
