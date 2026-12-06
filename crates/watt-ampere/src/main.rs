//! `watt-ampere`: Ampere over Mission Control's fleet rows (`--local`, `--sync`, `--print-spec`).
fn main() -> Result<(), String> {
    watt::rows::main(&watt_ampere::project(&[], &[]).spec(0)?, "WATT_FLEET_ROWS")
}
