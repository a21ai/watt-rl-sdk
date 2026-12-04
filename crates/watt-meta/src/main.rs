//! `watt-meta [--local <ledger.json> <out_dir>]`: sync the meta project (or build it offline).

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [flag, file, dir] = args.as_slice() {
        if flag == "--local" {
            let (spec, tape) =
                watt_meta::project(&watt::ledger::from_file(file)?).build_local(dir.as_ref())?;
            println!("{} records, spec {}", tape.n_records(), spec.version_id());
            return Ok(());
        }
    }
    let synced = watt_meta::project(&watt::ledger::fetch()?).sync()?;
    println!("dataset {}", synced.dataset.version_id);
    Ok(())
}
