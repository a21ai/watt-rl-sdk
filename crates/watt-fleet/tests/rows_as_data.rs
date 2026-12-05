//! A project's committed `spec.json` as data syncs the fleet rows identically to its compiled
//! crate's spec: over the same rows, `watt::build_rows_local(<committed spec.json>)` builds the
//! same spec version and a byte-identical tape as `watt::build_rows_local(<compiled spec>)`.
use std::path::{Path, PathBuf};
use watt::{Global, Project, ProjectSpec};
use watt_fleet::FleetEvent;

const DAY_MS: i64 = 86_400_000;

/// The every-kind fixture repeated over 6 days (enough days for train / val / lockbox shards).
fn rows(dir: &Path) -> PathBuf {
    let fixture = include_str!("fixtures/fleet.jsonl");
    let mut text = String::new();
    for day in 0..6 {
        for line in fixture.lines().filter(|l| !l.trim().is_empty()) {
            let (head, rest) = line.split_once("\"ts_ms\":").unwrap();
            let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap();
            let ts: i64 = rest[..end].parse().unwrap();
            text += &format!("{head}\"ts_ms\":{}{}\n", ts + day * DAY_MS, &rest[end..]);
        }
    }
    let path = dir.join("rows.jsonl");
    std::fs::write(&path, text).unwrap();
    path
}

/// Every file under `dir` by name, with its bytes.
fn files(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut out: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.is_file())
        .map(|p| {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            (name, std::fs::read(&p).unwrap())
        })
        .collect();
    out.sort();
    out
}

fn same_tape(
    name: &str,
    committed_spec: &str,
    project: impl for<'a> Fn(
        &'a [FleetEvent],
        &'a [FleetEvent],
    ) -> Project<&'a [FleetEvent], Global<&'a [FleetEvent]>>,
) {
    let dir = std::env::temp_dir().join(format!("watt_rows_as_data_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rows = rows(&dir);
    let compiled = project(&[], &[]).spec::<FleetEvent>(0).unwrap();
    let (spec_c, tape_c) = watt::build_rows_local(
        &compiled,
        std::slice::from_ref(&rows),
        &dir.join("compiled"),
    )
    .unwrap();

    let stored = ProjectSpec::from_json(committed_spec).unwrap();
    let (spec_g, tape_g) =
        watt::build_rows_local(&stored, std::slice::from_ref(&rows), &dir.join("generic")).unwrap();

    assert_eq!(spec_g, spec_c, "{name}: spec");
    assert_eq!(
        spec_g.version_id(),
        spec_c.version_id(),
        "{name}: spec version"
    );
    assert_eq!(spec_g.events.schema_hash, spec_c.events.schema_hash);
    assert_eq!(tape_g.n_records(), tape_c.n_records(), "{name}: records");
    let (fc, fg) = (files(&dir.join("compiled")), files(&dir.join("generic")));
    assert!(fc.len() >= 3, "{name}: {} tape files", fc.len());
    assert_eq!(
        fg.iter().map(|f| &f.0).collect::<Vec<_>>(),
        fc.iter().map(|f| &f.0).collect::<Vec<_>>()
    );
    for ((n, c), (_, g)) in fc.iter().zip(&fg) {
        assert!(c == g, "{name}: {n} differs");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn volta_spec_as_data_builds_the_compiled_tape() {
    same_tape(
        "volta",
        include_str!("../../watt-volta/spec.json"),
        watt_volta::project,
    );
}

#[test]
fn ampere_spec_as_data_builds_the_compiled_tape() {
    same_tape(
        "ampere",
        include_str!("../../watt-ampere/spec.json"),
        watt_ampere::project,
    );
}
