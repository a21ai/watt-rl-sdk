//! `watt-ampere`: Ampere over Mission Control's fleet rows (JSON Lines):
//! `--local <rows..> <out_dir>`, `--sync [<rows..>]` (default `$WATT_FLEET_ROWS`),
//! `--print-spec` (`crates/watt-ampere/spec.json`).
use std::path::{Path, PathBuf};

fn main() -> Result<(), String> {
    let spec = watt_ampere::project(&[], &[]).spec::<watt_fleet::FleetEvent>(0)?;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let paths = |xs: &[String]| xs.iter().map(PathBuf::from).collect::<Vec<_>>();
    let usage = "usage: --local <rows.jsonl|dir>.. <out_dir> | --sync [<rows.jsonl|dir>..] (default $WATT_FLEET_ROWS) | --print-spec";
    let line = match (
        args.first().map(String::as_str),
        args.get(1..).unwrap_or_default(),
    ) {
        (Some("--print-spec"), []) => spec.to_json(),
        (Some("--local"), [rows @ .., dir]) if !rows.is_empty() => {
            let (spec, tape) = watt::build_rows_local(&spec, &paths(rows), Path::new(dir))?;
            let spec_path = Path::new(dir).join("spec.json");
            std::fs::write(&spec_path, spec.to_json())
                .map_err(|e| format!("{}: {e}", spec_path.display()))?;
            format!("{} records, spec {}", tape.n_records(), spec.version_id())
        }
        (None | Some("--sync"), rows) => {
            let rows = if rows.is_empty() {
                std::env::var("WATT_FLEET_ROWS")
                    .map_err(|_| format!("no rows: pass paths or set $WATT_FLEET_ROWS\n{usage}"))?
                    .split(':')
                    .filter(|p| !p.is_empty())
                    .map(PathBuf::from)
                    .collect()
            } else {
                paths(rows)
            };
            let synced = watt::sync_rows(&spec, &rows)?;
            format!("dataset {}", synced.dataset.version_id)
        }
        _ => return Err(usage.into()),
    };
    println!("{line}");
    Ok(())
}
