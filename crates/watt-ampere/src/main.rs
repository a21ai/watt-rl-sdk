//! `watt-ampere`: Ampere over Mission Control's fleet rows (JSON Lines, the `watt_fleet` row
//! format): `--local <rows..> <out_dir>`, `--sync [<rows..>]` (default `$WATT_FLEET_ROWS`),
//! `--print-spec` (`crates/watt-ampere/spec.json`). See [`watt::rows_cli`].
fn main() -> Result<(), String> {
    watt::rows_main(
        watt_ampere::project,
        watt_fleet::load_jsonl,
        "WATT_FLEET_ROWS",
    )
}
