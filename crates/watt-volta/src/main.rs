//! `watt-volta --print-spec`: print Volta's spec JSON (`crates/watt-volta/spec.json`).
fn main() -> Result<(), String> {
    let spec = watt_volta::project(&[], &[]).spec::<watt_fleet::FleetEvent>(0)?;
    println!("{}", spec.to_json());
    Ok(())
}
