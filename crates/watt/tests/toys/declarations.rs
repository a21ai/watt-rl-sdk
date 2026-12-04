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
    vip: bool,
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
    // Bool filters: `where_(f, true)`; a numeric compare on a bool names the call to use.
    let vip = occurs(Mk::Trade)
        .where_("vip", true)
        .where_("side", Side::Buy);
    let spec = base()
        .outcome("v", vip.within(hours(1)))
        .spec::<Row>(0)
        .unwrap();
    assert!(
        spec.outcomes[0].query.contains("vip==true,side==Buy"),
        "{spec:?}"
    );
    let e = err(base().outcome("v", occurs(Mk::Trade).where_gt("vip", 0.5).within(hours(1))));
    assert!(e.contains(r#"`.where_("vip", true)`"#), "{e}");
}

#[test]
fn label_summary_flags_constant_bool_heads() {
    let row = |id, ts_ms, kind| Row {
        id,
        ts_ms,
        kind,
        side: Side::Buy,
        ret: 1.0,
        vip: false,
    };
    let mut rows = Vec::new();
    for id in 0..4u64 {
        rows.push(row(id, 0, Mk::Trade));
        if id % 2 == 0 {
            rows.push(row(id, hours(1), Mk::Tick));
        }
    }
    let tick = occurs(Mk::Tick).within(hours(2)).at(Mk::Trade);
    let spec = Project::new("toy", "X")
        .events(&rows[..])
        .outcome("tick", tick.clone())
        .outcome("vetoed", tick.unless(Mk::Tick))
        .spec::<Row>(0)
        .unwrap();
    let s = watt::label_summary(&spec, &rows, hours(10)).unwrap();
    assert_eq!(
        (s[0].labelled, s[0].positives, &s[0].warning),
        (4, Some(2), &None)
    );
    let w = s[1].warning.as_deref().unwrap();
    assert!(
        w.contains("0 positives in 4") && w.contains("use `.until(Tick)`"),
        "{w}"
    );
    assert_eq!(
        watt::label_counts(&spec, &rows, hours(10)).unwrap(),
        vec![4, 4]
    );
}

#[test]
fn categories_map_from_external_names() {
    assert_eq!(Side::from_name("job-booked"), Some(Side::JobBooked));
    assert_eq!(Mk::from_name("TICK"), Some(Mk::Tick));
    assert_eq!(Mk::from_name("nope"), None);
    assert_eq!(Side::from_index(1), Some(Side::JobBooked));
    assert_eq!(Side::from_index(2), None);
}
