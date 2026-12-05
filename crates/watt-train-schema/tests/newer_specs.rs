//! The pin line reads and versions specs written by the newer SDK line: fields it does not
//! use yet (`target_only`, a rank's `chosen` / `propensity`) are accepted and hashed.
use watt_train_schema::spec::ProjectSpec;

#[test]
fn newer_fleet_specs_parse_with_the_same_version_id() {
    for (file, version) in [
        (include_str!("fixtures/volta.json"), "c4660af2badd7372"),
        (include_str!("fixtures/ampere.json"), "760f3a2166821524"),
    ] {
        let spec = ProjectSpec::from_json(file).unwrap();
        assert_eq!(spec.version_id(), version);
        assert_eq!(ProjectSpec::from_json(&spec.to_json()).unwrap(), spec);
    }
}
