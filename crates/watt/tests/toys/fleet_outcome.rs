//! Shape 5: a fleet-wide outcome head, `value(..).sum().over(..).at(..).global()`: at each
//! node's `RoleStep`, predict the fleet's `net_usd` (the global stream) over the next 15 minutes.
//! The decision point is the node's event; the label reads only the global stream, strictly
//! after the decision's millisecond.

use std::collections::HashMap;

use watt::{minutes, ms, value, Category, Event, Global, Project, Scope};
use watt_rl_sdk::mind::tenant_id;
use watt_rl_sdk::schema::spec::head_map;

use crate::common::{outcome, project_loc, read_tape, tape_labels, tmp, MIN};

// ---- project code
#[derive(Clone, Copy, Debug, PartialEq, Category)]
enum Node {
    RoleStep,
    Spend,
    Fleet,
}
#[derive(Event)]
struct Row {
    #[watt(entity)]
    node: u64,
    #[watt(ts)]
    ts_ms: i64,
    #[watt(kind)]
    kind: Node,
    net_usd: f32,
}
fn fleet_project<'a>(nodes: &'a [Row], fleet: &'a [Row]) -> Project<&'a [Row], Global<&'a [Row]>> {
    let net = || value("net_usd").sum().over(minutes(15)).at(Node::RoleStep);
    Project::new("toy-fleet", "Fleet")
        .events(nodes)
        .global(fleet)
        .outcome("fleet_net", net().global())
        .outcome("node_net", net())
        .latency(ms(2))
}
// ---- end project code

/// 4 nodes × 1 day: a `RoleStep` every 20 minutes (nodes 3 minutes apart), each followed a
/// minute later by the node's own `Spend` (`net_usd` 100, entity stream). The fleet books
/// `net_usd = m` at every minute `m` on the global stream, so a tick lands at every decision's
/// exact millisecond (it must not count) and every window's sum is distinct.
fn rows() -> (Vec<Row>, Vec<Row>) {
    let row = |node, ts_ms, kind, net_usd| Row {
        node,
        ts_ms,
        kind,
        net_usd,
    };
    let mut nodes = Vec::new();
    for n in 1..=4u64 {
        for k in 0..(3 * 24) {
            let ts = k * 20 * MIN + n as i64 * 3 * MIN;
            nodes.push(row(n, ts, Node::RoleStep, 0.0));
            nodes.push(row(n, ts + MIN, Node::Spend, 100.0));
        }
    }
    nodes.sort_by_key(|r| r.ts_ms);
    let fleet = (0..(24 * 60 + 30))
        .map(|m| row(0, m * MIN, Node::Fleet, m as f32))
        .collect();
    (nodes, fleet)
}

#[test]
fn toy_fleet_outcome() {
    project_loc("toy_fleet_outcome", include_str!("fleet_outcome.rs"));
    let (nodes, fleet) = rows();
    let dir = tmp("fleet");
    let (spec, tape) = fleet_project(&nodes, &fleet).build_local(&dir).unwrap();
    spec.validate().unwrap();
    assert_eq!(spec.head_names(), vec!["fleet_net", "node_net"]);
    assert_eq!(spec.outcomes[0].scope, Some(Scope::Global));
    assert_eq!(spec.outcomes[1].scope, None);
    let json = spec.to_json();
    assert_eq!(json.matches("\"scope\":\"global\"").count(), 1, "{json}");

    // The same head over the entity's stream is another estimand.
    let mut entity = spec.clone();
    entity.outcomes[0].scope = None;
    let m = head_map(&entity, &spec);
    assert_eq!(m.added, vec!["fleet_net".to_string()]);
    assert_eq!(m.shared[1], Some(1));

    let recs = read_tape(&spec, &tape);
    let labels = tape_labels(&spec, &recs, tape.last_ts_ms);
    let (fleet_l, node_l) = (outcome(&labels[0]), outcome(&labels[1]));

    // Reference from the raw rows: the global ticks in (t, t + 15m], nothing else.
    let mut want: HashMap<(u32, i64), Option<f32>> = HashMap::new();
    for r in nodes.iter().filter(|r| r.kind == Node::RoleStep) {
        let hi = r.ts_ms + 15 * MIN;
        let w = (tape.last_ts_ms >= hi).then(|| {
            fleet
                .iter()
                .filter(|x| x.ts_ms > r.ts_ms && x.ts_ms <= hi)
                .map(|x| x.net_usd)
                .sum()
        });
        want.insert((tenant_id(r.node), r.ts_ms), w);
    }
    let mut judged = 0;
    for (i, r) in recs.iter().enumerate() {
        if r.global || r.kind != Node::RoleStep.index() {
            assert_eq!(fleet_l[i], None, "only RoleSteps are decision points");
            continue;
        }
        // Features go through symlog on the tape: compare with a relative tolerance.
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-3 * b.abs().max(1.0);
        match (fleet_l[i], want[&(r.tenant, r.ts)]) {
            (Some(g), Some(w)) => {
                assert!(close(g, w), "fleet label at {}: {g} vs {w}", r.ts);
                judged += 1;
                // The node's own stream sees its one Spend (100), never the fleet.
                assert!(
                    node_l[i].is_some_and(|v| close(v, 100.0)),
                    "{:?}",
                    node_l[i]
                );
                assert!(!close(g, 100.0));
            }
            (None, None) => {}
            other => panic!("record at {}: {other:?}", r.ts),
        }
    }
    assert!(judged + 4 >= nodes.len() / 2, "{judged}");
    std::fs::remove_dir_all(&dir).ok();
}
