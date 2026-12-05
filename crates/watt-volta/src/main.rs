//! `watt-volta`: Volta over Mission Control's fleet rows (JSON Lines, the `watt_fleet` row
//! format): `--local <rows..> <out_dir>`, `--sync [<rows..>]` (default `$WATT_FLEET_ROWS`),
//! `--print-spec` (`crates/watt-volta/spec.json`). See [`watt::rows_cli`].
fn main() -> Result<(), String> {
    watt::rows_main(
        watt_volta::project,
        watt_fleet::load_jsonl,
        "WATT_FLEET_ROWS",
    )
}
