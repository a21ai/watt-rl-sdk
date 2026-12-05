//! `Mind` serving JSONL rows directly (`Mind::open`, `observe_json`, `decide`, `rank`, `install`,
//! `stats`) on a checked-in project spec and the fleet row fixture, plus `#[watt(global)]` derive
//! verification.
use watt::rows::parse_row;
use watt::{Category, Event, Mind, ProjectSpec, Rng};
use watt_rl_sdk::mind::synthetic_champion;
use watt_rl_sdk::{epsilon_greedy, rank_propose};

const SPEC: &str = include_str!("../../watt-volta/spec.json");
const ROWS: &str = include_str!("../../watt-fleet/tests/fixtures/fleet.jsonl");
const ACT: &str = "node_role";
const RANK: &str = "place_job";

fn is(line: &str, kind: &str) -> bool {
    line.contains(&format!("\"kind\":\"{kind}\""))
}

/// Two `Mind`s over the same spec and champion: one fed via `observe_json`, one via `parse_row` +
/// `observe`.
fn setup(spec_json: &str) -> (ProjectSpec, Mind, Mind, u64) {
    let spec = ProjectSpec::from_json(spec_json).unwrap();
    let champion = synthetic_champion(&spec, &[]);
    let json_mind = Mind::open(&spec.events, &champion, 1 << 16).unwrap();
    let typed_mind = Mind::new(&spec, &champion, 1 << 16).unwrap();
    let fmt = spec.rows.clone().unwrap();
    let mut node = 0;
    for line in ROWS
        .lines()
        .filter(|l| !is(l, "JobWanted") && !is(l, "JobOffer"))
    {
        let ev = parse_row(&spec, &fmt, line).unwrap();
        if is(line, "RoleStep") {
            node = ev.entity;
        }
        assert_eq!(
            json_mind.observe_json(&fmt, line).is_ok(),
            typed_mind.observe(&ev).is_ok(),
            "{line}"
        );
    }
    (spec, json_mind, typed_mind, node)
}

#[test]
fn decide_and_rank_match_manual_calls() {
    let (spec, json_mind, typed_mind, node) = setup(SPEC);
    let eps = spec.explore_eps.unwrap();
    let width = spec.acts.iter().find(|a| a.name == ACT).unwrap().width();
    let act_j = json_mind.act(ACT).unwrap();
    let act_t = typed_mind.act(ACT).unwrap();
    let (mut a, mut b) = (Rng::from_seed(3), Rng::from_seed(3));
    let (mut ps, mut pm) = (vec![0.0; width], vec![0.0; width]);
    for _ in 0..1000 {
        let d = json_mind.decide(act_j, node, eps, &mut a, &mut ps).unwrap();
        let best = usize::from(typed_mind.choose(act_t, node, &mut []).unwrap());
        let (k, p) = epsilon_greedy(best, width, eps, &mut b).unwrap();
        assert_eq!((d.index, d.propensity.to_bits()), (k, p.to_bits()));
    }
    assert_eq!(typed_mind.probs(act_t, node, &mut pm), Some(width));
    assert_eq!(ps, pm);

    let fmt = spec.rows.clone().unwrap();
    let want = parse_row(
        &spec,
        &fmt,
        ROWS.lines().find(|l| is(l, "JobWanted")).unwrap(),
    )
    .unwrap();
    let offers: Vec<_> = ROWS
        .lines()
        .filter(|l| is(l, "JobOffer"))
        .map(|l| parse_row(&spec, &fmt, l).unwrap())
        .collect();
    let head_j = json_mind.head(RANK).unwrap();
    let head_t = typed_mind.head(RANK).unwrap();
    for i in 0..200 {
        let w = (i == 0).then_some(&want);
        let got = json_mind.rank(head_j, w, &offers, eps, &mut a).unwrap();
        let exp = rank_propose(&typed_mind, w, &offers, head_t, eps, &mut b).unwrap();
        assert_eq!(got, exp);
        assert!(got.is_some());
    }
}

#[test]
fn propensities_are_the_empirical_frequencies() {
    let (spec, mind, _, node) = setup(SPEC);
    let eps = spec.explore_eps.unwrap();
    let fmt = spec.rows.clone().unwrap();
    let offers: Vec<_> = ROWS
        .lines()
        .filter(|l| is(l, "JobOffer"))
        .map(|l| parse_row(&spec, &fmt, l).unwrap())
        .collect();
    let act = mind.act(ACT).unwrap();
    let rank = mind.head(RANK).unwrap();
    let mut rng = Rng::from_seed(11);
    let draws = 200_000u32;
    let (mut hits, mut prop) = ([0u32; 8], [0.0f64; 8]);
    let (mut rhits, mut rprop) = ([0u32; 2], [0.0f64; 2]);
    for _ in 0..draws {
        let d = mind.decide(act, node, eps, &mut rng, &mut []).unwrap();
        hits[d.index] += 1;
        prop[d.index] = d.propensity;
        let (k, p) = mind
            .rank(rank, None, &offers, eps, &mut rng)
            .unwrap()
            .unwrap();
        rhits[k] += 1;
        rprop[k] = p;
    }
    for (h, p) in hits.iter().zip(prop).chain(rhits.iter().zip(rprop)) {
        let freq = f64::from(*h) / f64::from(draws);
        assert!((freq - p).abs() < 0.005, "{freq} vs {p}");
    }
}

#[test]
fn unknown_names_hot_reload_and_stats() {
    let (spec, mind, _, node) = setup(SPEC);
    let mut rng = Rng::from_seed(1);
    assert!(mind.act("no_such_act").is_none());
    assert!(mind.act(RANK).is_none());
    assert!(mind.head("no_such_head").is_none());
    assert!(mind.head(ACT).is_none());
    let rank = mind.head(RANK).unwrap();
    assert_eq!(
        mind.rank::<watt_rl_sdk::event::DynEvent>(rank, None, &[], 0.1, &mut rng)
            .unwrap(),
        None
    );

    let before = mind.stats();
    assert_eq!(before.generation, 1);
    assert!(before.events_observed > 0);
    assert_eq!((before.install_ok, before.install_err), (0, 0));

    assert_eq!(mind.install(&synthetic_champion(&spec, &[])).unwrap(), 2);
    assert!(mind.install(b"junk").is_err());
    assert!(Mind::open(&spec.events, b"junk", 64).is_err());
    let after = mind.stats();
    assert_eq!(after.generation, 2);
    assert_eq!((after.install_ok, after.install_err), (1, 1));
    assert!(after.last_install_ms > 0);

    // Hot-reload with warmup pre-populates entity state immediately.
    let fmt = spec.rows.clone().unwrap();
    let recent: Vec<_> = ROWS
        .lines()
        .filter(|l| !is(l, "JobWanted") && !is(l, "JobOffer"))
        .map(|l| parse_row(&spec, &fmt, l).unwrap())
        .collect();
    assert_eq!(
        mind.install_with_warmup(&synthetic_champion(&spec, &[]), &recent)
            .unwrap(),
        3
    );
    let act = mind.act(ACT).unwrap();
    let mut probs = [0.0f32; 8];
    assert!(mind.decide(act, node, 0.0, &mut rng, &mut probs).is_some());
}

#[derive(Clone, Copy, Category)]
enum TickKind {
    Node,
    Fleet,
}

#[derive(Event)]
struct MixedEvent {
    #[watt(entity)]
    id: u64,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: TickKind,
    #[watt(global)]
    is_global: bool,
    load: f32,
}

#[test]
fn watt_global_derive_routes_global_events_without_consuming_slot() {
    assert_eq!(MixedEvent::OBS_DIM, 1);
    assert_eq!(MixedEvent::FIELDS.len(), 1);
    assert_eq!(MixedEvent::FIELDS[0].name, "load");

    let normal = MixedEvent {
        id: 7,
        ts_ms: 1000,
        kind: TickKind::Node,
        is_global: false,
        load: 0.5,
    };
    let global = MixedEvent {
        id: 7,
        ts_ms: 2000,
        kind: TickKind::Fleet,
        is_global: true,
        load: 9.0,
    };
    assert!(!normal.global());
    assert!(global.global());

    let spec = watt::Project::<MixedEvent>::new("p", "m")
        .outcome("ok", watt::occurs(TickKind::Node).within(1000))
        .spec(0)
        .unwrap();
    let mind = Mind::new(&spec, &synthetic_champion(&spec, &[]), 16).unwrap();
    let ok = mind.head("ok").unwrap();
    mind.observe(&normal).unwrap();
    let p_before = mind.p(ok, 7).unwrap().to_bits();
    mind.observe(&global).unwrap();
    assert_eq!(mind.p(ok, 7).unwrap().to_bits(), p_before);
    assert_eq!(mind.stats().events_observed, 1);
}
