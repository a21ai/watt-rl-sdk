//! `watt-meta`: fetch every project's ledger from Watt and sync the meta project.
//! `watt-meta --local <ledger.json> [out_dir]`: build the tape and spec offline.

use std::path::PathBuf;

use watt_client::{WattConfig, WattControlClient};

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--local") {
        let file = args
            .get(1)
            .ok_or("usage: watt-meta --local <ledger.json> [out_dir]")?;
        let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
        let rows = watt_rl_sdk::wire::parse_ledger_rows(&text).map_err(|e| e.to_string())?;
        let runs = watt_meta::runs(&rows);
        let dir = args
            .get(2)
            .map_or_else(|| std::env::temp_dir().join("watt-meta"), PathBuf::from);
        let (spec, tape) = watt_meta::project(&runs).build_local(&dir)?;
        println!(
            "{} events, {} records, spec {}",
            runs.len(),
            tape.n_records(),
            spec.version_id()
        );
        return Ok(());
    }
    let control = WattControlClient::new(&WattConfig::from_env(Some("watt-meta"))?);
    let runs = watt_meta::runs(&control.fetch_all_ledgers()?);
    let synced = watt_meta::project(&runs).sync()?;
    println!(
        "synced {} events, dataset {}",
        runs.len(),
        synced.dataset.version_id
    );
    Ok(())
}
