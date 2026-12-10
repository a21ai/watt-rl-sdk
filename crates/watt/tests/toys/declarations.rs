//! Bad declarations fail at spec time; categories map from external names.

use watt::{factor, hours, occurs, value, Act, Category, Event, Project, Rank};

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
    let err = |p: Project<'_, Row>| p.spec(0).unwrap_err();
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
            Act::new(
                Mk::Trade,
                "side",
                &[Side::Buy],
                value("ret").sum().over(hours(1)),
            ),
        )
    };
    assert!(err(act().simulator("")).contains("needs a name"));
    assert_eq!(
        act()
            .simulator_at("s:prefix", Mk::Trade)
            .spec(0)
            .unwrap()
            .simulator
            .and_then(|s| s.kind),
        Some("Trade".into())
    );
    assert!(err(act().simulator_at("s:prefix", Mk::Tick)).contains("has no act deciding at it"));
    assert!(err(base().simulator("s").rank(
        "r",
        Rank::new(Mk::Trade, Mk::Tick, value("ret").sum().over(hours(1)))
    ))
    .contains("responds to acts"));
    assert!(err(base().act(
        "f",
        Act::factored(
            Mk::Trade,
            &[factor("kind", &[Mk::Tick])],
            value("ret").sum().over(hours(1))
        )
    ))
    .contains("variants"));
    // Bool filters: `where_(f, true)`; a numeric compare on a bool names the call to use.
    let vip = occurs(Mk::Trade)
        .where_("vip", true)
        .where_("side", Side::Buy);
    let spec = base().outcome("v", vip.within(hours(1))).spec(0).unwrap();
    assert!(
        spec.outcomes[0].query.contains("vip==true,side==Buy"),
        "{spec:?}"
    );
    let e = err(base().outcome("v", occurs(Mk::Trade).where_gt("vip", 0.5).within(hours(1))));
    assert!(e.contains(r#"`.where_("vip", true)`"#), "{e}");
    // The mirror case: a bool literal on a number field. The error names the head.
    let e = err(base()
        .outcome("ok", occurs(Mk::Trade).within(hours(1)))
        .outcome("p", occurs(Mk::Trade).where_("ret", true).within(hours(1))));
    assert!(
        e.starts_with("spec.outcomes[p]: `ret` is a number field"),
        "{e}"
    );
}

#[test]
fn value_narrows_by_kind_and_filter() {
    let row = |ts_ms, kind, vip| Row {
        id: 1,
        ts_ms,
        kind,
        side: Side::Buy,
        ret: 2.0,
        vip,
    };
    let rows = [
        row(0, Mk::Trade, false),
        row(1, Mk::Tick, false),
        row(2, Mk::Trade, true),
        row(3, Mk::Trade, false),
    ];
    let sum = || value("ret").sum().over(hours(1));
    let spec = Project::new("toy", "X")
        .events(&rows[..])
        .outcome("all", sum())
        .outcome("trades", sum().on(Mk::Trade))
        .outcome("vip_trades", sum().on(Mk::Trade).where_("vip", true))
        .outcome("big", sum().where_gt("ret", 5.0))
        .spec(0)
        .unwrap();
    let labels = watt::labels(&spec, &rows, hours(2)).unwrap();
    let first: Vec<_> = labels[0]
        .1
        .iter()
        .map(|h| match h {
            watt::HeadLabels::Outcome(v) => v[0].map(f32::round),
            _ => None,
        })
        .collect();
    assert_eq!(first, [Some(6.0), Some(4.0), Some(2.0), Some(0.0)]);
}

/// A cartridge needs only `watt` (the `cdylib` would export `toy_env_*`).
struct Flip;
impl watt::CartridgeEnv for Flip {
    fn obs_dim(&self) -> usize {
        1
    }
    fn num_actions(&self) -> usize {
        2
    }
    fn reset(&mut self, _: &mut watt::Rng, obs: &mut [f32]) {
        obs.fill(0.0);
    }
}
watt::export_cabi_env!(toy_env, Flip);

#[test]
fn local_builds_print_label_warnings() {
    fn load(_: &str) -> Result<Vec<Row>, String> {
        Ok((0..4)
            .map(|i| Row {
                id: i,
                ts_ms: hours(i64::try_from(i).unwrap()),
                kind: Mk::Trade,
                side: Side::Buy,
                ret: 1.0,
                vip: false,
            })
            .collect())
    }
    fn project(rows: &[Row]) -> Project<'_, Row> {
        Project::new("toy", "X")
            .events(rows)
            .outcome("never", occurs(Mk::Tick).within(hours(1)))
    }
    let dir = std::env::temp_dir().join(format!("watt_local_warn_{}", std::process::id()));
    let args = [
        "--local".to_string(),
        "rows".into(),
        dir.display().to_string(),
    ];
    let out = watt::cli(&args, project, || Err("offline".into()), load).unwrap();
    assert!(
        out.contains(" records, spec ")
            && out.contains("\nwarning: never: constant label: 0 positives"),
        "{out}"
    );
    let _ = std::fs::remove_dir_all(dir);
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
        .spec(0)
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
    assert_eq!(s.iter().map(|h| h.labelled).collect::<Vec<_>>(), vec![4, 4]);
}

#[test]
fn categories_map_from_external_names() {
    assert_eq!(Side::from_name("job-booked"), Some(Side::JobBooked));
    assert_eq!(Mk::from_name("TICK"), Some(Mk::Tick));
    assert_eq!(Mk::from_name("nope"), None);
    assert_eq!(Side::from_index(1), Some(Side::JobBooked));
    assert_eq!(Side::from_index(2), None);
}
