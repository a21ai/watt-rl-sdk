//! `watt-ampere`: print Ampere's spec JSON (`crates/watt-ampere/spec.json`).
fn main() -> Result<(), String> {
    let spec = watt_ampere::project(&[], &[]).spec::<watt_fleet::FleetEvent>(0)?;
    println!("{}", spec.to_json());
    Ok(())
}
