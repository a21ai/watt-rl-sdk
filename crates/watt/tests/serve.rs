//! `watt::serve::Server` on a checked-in project spec and the fleet row fixture: its picks are
//! exactly `Mind` + `parse_row` + `epsilon_greedy` / `rank_propose` / `sample_factored` called by
//! hand, and its propensities are the sampling probabilities.
use watt::rows::parse_row;
use watt::serve::{Server, DEFAULT_MAX_ENTITIES};
use watt::{Mind, ProjectSpec, Rng};
use watt_rl_sdk::meta_rank::sample_factored;
use watt_rl_sdk::mind::synthetic_champion;
use watt_rl_sdk::{epsilon_greedy, rank_propose};

const SPEC: &str = include_str!("../../watt-volta/spec.json");
const ROWS: &str = include_str!("../../watt-fleet/tests/fixtures/fleet.jsonl");
const ACT: &str = "node_role";
const RANK: &str = "place_job";

fn is(line: &str, kind: &str) -> bool {
    line.contains(&format!("\"kind\":\"{kind}\""))
}

/// The server and a hand-built `Mind` over the same spec and champion, both fed every row
/// except the placement decision and its offers.
fn setup(spec_json: &str) -> (ProjectSpec, Server, Mind, u64) {
    let spec = ProjectSpec::from_json(spec_json).unwrap();
    let champion = synthetic_champion(&spec, &[]);
    let server = Server::new(spec_json, &champion).unwrap();
    let mind = Mind::new(&spec, &spec, &champion, DEFAULT_MAX_ENTITIES).unwrap();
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
            server.observe_row(line).is_ok(),
            if ev.global {
                mind.observe_global(&ev)
            } else {
                mind.observe(&ev)
            }
            .is_ok(),
            "{line}"
        );
    }
    (spec, server, mind, node)
}

#[test]
fn choose_and_rank_match_the_mind_called_by_hand() {
    let (spec, server, mind, node) = setup(SPEC);
    let eps = spec.explore_eps.unwrap();
    let width = spec.acts.iter().find(|a| a.name == ACT).unwrap().width();
    let act = mind.act(ACT).unwrap();
    let (mut a, mut b) = (Rng::from_seed(3), Rng::from_seed(3));
    for _ in 0..1000 {
        let c = server.choose(ACT, node, &mut a).unwrap();
        let best = usize::from(mind.choose(act, node, &mut []).unwrap());
        let (k, p) = epsilon_greedy(best, width, eps, &mut b).unwrap();
        assert_eq!((c.index, c.propensity.to_bits()), (k, p.to_bits()));
    }
    let (mut ps, mut pm) = (vec![0.0; width], vec![0.0; width]);
    assert_eq!(server.probs(ACT, node, &mut ps), Some(width));
    assert_eq!(mind.probs(act, node, &mut pm), Some(width));
    assert_eq!(ps, pm);

    let fmt = spec.rows.clone().unwrap();
    let want = ROWS.lines().find(|l| is(l, "JobWanted")).unwrap();
    let offers: Vec<&str> = ROWS.lines().filter(|l| is(l, "JobOffer")).collect();
    let evs: Vec<_> = offers
        .iter()
        .map(|l| parse_row(&spec, &fmt, l).unwrap())
        .collect();
    let w = parse_row(&spec, &fmt, want).unwrap();
    let head = mind.head(RANK).unwrap();
    for i in 0..200 {
        let want = (i == 0).then_some(want);
        let got = server.rank(RANK, want, &offers, &mut a).unwrap();
        let w = (i == 0).then_some(&w);
        let exp = rank_propose(&mind, w, &evs, head, eps, &mut b).unwrap();
        assert_eq!(got, exp);
        assert!(got.is_some());
    }
}

#[test]
fn propensities_are_the_empirical_frequencies() {
    let (_, server, _, node) = setup(SPEC);
    let offers: Vec<&str> = ROWS.lines().filter(|l| is(l, "JobOffer")).collect();
    let mut rng = Rng::from_seed(11);
    let draws = 200_000u32;
    let (mut hits, mut prop) = ([0u32; 8], [0.0f64; 8]);
    let (mut rhits, mut rprop) = ([0u32; 2], [0.0f64; 2]);
    for _ in 0..draws {
        let c = server.choose(ACT, node, &mut rng).unwrap();
        hits[c.index] += 1;
        prop[c.index] = c.propensity;
        let (k, p) = server.rank(RANK, None, &offers, &mut rng).unwrap().unwrap();
        rhits[k] += 1;
        rprop[k] = p;
    }
    for (h, p) in hits.iter().zip(prop).chain(rhits.iter().zip(rprop)) {
        let freq = f64::from(*h) / f64::from(draws);
        assert!((freq - p).abs() < 0.005, "{freq} vs {p}");
    }
}

#[test]
fn unknown_names_and_hot_reload() {
    let (spec, server, _, node) = setup(SPEC);
    let mut rng = Rng::from_seed(1);
    assert!(server.choose("no_such_act", node, &mut rng).is_none());
    assert!(server.choose(RANK, node, &mut rng).is_none());
    assert!(server.choose_factored(ACT, node, &mut rng).is_none());
    assert!(server.probs("no_such_act", node, &mut [0.0; 8]).is_none());
    assert_eq!(server.rank("no_such_head", None, &[], &mut rng), Ok(None));
    assert_eq!(server.rank(RANK, None, &[], &mut rng), Ok(None));
    assert_eq!(server.install(&synthetic_champion(&spec, &[])), Ok(2));
    assert!(server.install(b"junk").is_err());
    assert!(Server::new(SPEC, b"junk").is_err());
}

/// The same act declared as two factors: per-factor picks are `sample_factored` over the
/// champion's per-factor scores, and each factor's propensity matches its frequency.
#[test]
fn factored_acts_sample_per_factor() {
    let single = ProjectSpec::from_json(SPEC).unwrap();
    let def = single.acts.iter().find(|a| a.name == ACT).unwrap();
    let choices = json_list(&def.choices);
    let factored = SPEC.replacen(
        &format!("\"field\":\"role\",\"choices\":{choices},"),
        &format!(
            "\"field\":\"\",\"choices\":[],\"factors\":[{{\"field\":\"role\",\"choices\":{choices}}},\
             {{\"field\":\"live_role\",\"choices\":{choices}}}],"
        ),
        1,
    );
    assert!(factored != SPEC, "the act's JSON shape changed");
    let (spec, server, mind, node) = setup(&factored);
    let eps = spec.explore_eps.unwrap();
    let n = def.choices.len();
    let mut scores = vec![0.0; 2 * n];
    mind.choose(mind.act(ACT).unwrap(), node, &mut scores)
        .unwrap();
    let (mut a, mut b) = (Rng::from_seed(5), Rng::from_seed(5));
    assert!(server.choose(ACT, node, &mut a).is_none());
    let draws = 100_000u32;
    let mut hits = vec![[0u32; 2]; n];
    let mut prop = vec![[0.0f64; 2]; n];
    for _ in 0..draws {
        let d = server.choose_factored(ACT, node, &mut a).unwrap();
        let e = sample_factored(&[&scores[..n], &scores[n..]], eps, &mut b, |_, c, _| c);
        assert_eq!(d, e);
        for f in 0..2 {
            hits[d.choices[f]][f] += 1;
            prop[d.choices[f]][f] = d.propensities[f];
        }
    }
    for (h, p) in hits.iter().zip(&prop) {
        for f in 0..2 {
            let freq = f64::from(h[f]) / f64::from(draws);
            assert!((freq - p[f]).abs() < 0.005, "{freq} vs {}", p[f]);
        }
    }
}

fn json_list(xs: &[String]) -> String {
    let quoted: Vec<String> = xs.iter().map(|x| format!("\"{x}\"")).collect();
    format!("[{}]", quoted.join(","))
}
