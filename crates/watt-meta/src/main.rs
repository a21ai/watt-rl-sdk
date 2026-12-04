//! `watt-meta [--local <ledger.json> <out_dir>]`: sync the meta project (or build it offline).
fn main() -> Result<(), String> {
    watt::ledger::main(watt_meta::project)
}
