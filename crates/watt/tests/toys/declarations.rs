//! Bad declarations fail at spec time; categories map from external names.

use watt::{factor, hours, occurs, value, Category, Event, Project};

#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Mk {
    Tick,
    Trade,
}
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Side {
    Buy,
    JobBooked,
}
#[derive(Event)]
struct Row {
    #[watt(entity)]
    id: u64,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: Mk,
    side: Side,
    ret: f32,
}

#[test]
fn bad_declarations_fail_at_spec_time() {
    let rows: Vec<Row> = Vec::new();
    let base = || Project::new("toy", "X").events(&rows[..]);
    let err = |p: Project<&[Row]>| p.spec::<Row>(0).unwrap_err();
    assert!(
        err(base().outcome("bad", value("nope").sum().over(hours(1))))
            .contains("not a number field")
    );
    assert!(
        err(base().outcome("q", occurs(Mk::Trade).within(hours(1)).quantiles(&[0.5])))
            .contains("number outcome")
    );
    assert!(err(base().outcome(
        "q",
        value("ret").sum().over(hours(1)).quantiles(&[0.9, 0.1])
    ))
    .contains("increasing"));
    let act = || {
        base().act(
            "a",
            Mk::Trade,
            "side",
            &[Side::Buy],
            value("ret").sum().over(hours(1)),
        )
    };
    assert!(err(act().simulator("")).contains("needs a name"));
    assert!(err(act().simulator("s").curriculum("vol", 2.0, 0.0, 1.0)).contains("lo <= center"));
    assert!(err(base().simulator("s").rank(
        "r",
        Mk::Trade,
        Mk::Tick,
        value("ret").sum().over(hours(1))
    ))
    .contains("responds to acts"));
    assert!(err(base().factored_act(
        "f",
        Mk::Trade,
        &[factor("kind", &[Mk::Tick])],
        value("ret").sum().over(hours(1))
    ))
    .contains("variants"));
}

#[test]
fn categories_map_from_external_names() {
    assert_eq!(Side::from_name("job-booked"), Some(Side::JobBooked));
    assert_eq!(Mk::from_name("TICK"), Some(Mk::Tick));
    assert_eq!(Mk::from_name("nope"), None);
    assert_eq!(Side::from_index(1), Some(Side::JobBooked));
    assert_eq!(Side::from_index(2), None);
}
