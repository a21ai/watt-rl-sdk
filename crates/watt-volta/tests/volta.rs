//! Volta's spec is valid and pinned, `spec.json` is current, and a synthetic fleet tape builds
//! with every outcome head labelled.
use watt::HeadLabels;
use watt_fleet::{End, FleetEvent, Kind, ReasonClass, ROLES};

fn node(id: &str) -> u64 {
    watt::__private::EventEntity::entity_id(&format!("node:{id}"))
}

fn job(id: &str) -> u64 {
    watt::__private::EventEntity::entity_id(&format!("job:{id}"))
}

fn pair(job: &str, node: &str) -> u64 {
    watt::__private::EventEntity::entity_id(&format!("pair:{job}@{node}"))
}

const MIN: i64 = 60_000;

/// 6 nodes × 2 days: a role step and a want every 15 minutes per node (two offers, the first
/// handed), its job ending on the job and mirrored on the pair (every third fails), a node dropping every 4 hours, and a fleet
/// tick per step on the global stream.
fn fleet() -> (Vec<FleetEvent>, Vec<FleetEvent>) {
    let (mut rows, mut ticks) = (Vec::new(), Vec::new());
    for step in 0..(4 * 24 * 2) {
        let ts = step * 15 * MIN;
        ticks.push(FleetEvent {
            ts_ms: ts,
            kind: Kind::FleetTick,
            net_usd: Some((step % 7) as f32 - 3.0),
            online_nodes: Some(6.0),
            ..FleetEvent::default()
        });
        for n in 0..6i64 {
            let (nid, ts) = (format!("n{n}"), ts + n * MIN);
            let ev = |id, ts_ms, kind| FleetEvent {
                id,
                ts_ms,
                kind,
                ..FleetEvent::default()
            };
            rows.push(FleetEvent {
                role: Some(ROLES[((step + n) % 5) as usize]),
                applied: Some(true),
                propensity: Some(0.8),
                power_w: Some(120.0 + n as f32),
                ..ev(node(&nid), ts, Kind::RoleStep)
            });
            if (step + n) % 16 == 0 {
                rows.push(ev(node(&nid), ts + 5 * MIN, Kind::NodeOffline));
            }
            let want = Some(format!("{nid}.{step}"));
            rows.push(FleetEvent {
                want: want.clone(),
                ..ev(node(&nid), ts, Kind::JobWanted)
            });
            for k in 0..2 {
                let jid = format!("j{step}.{n}.{k}");
                let handed = k == 0;
                rows.push(FleetEvent {
                    want: want.clone(),
                    chosen: Some(handed),
                    propensity: Some(if handed { 0.7 } else { 0.3 }),
                    dataset_warm: Some(k == 1),
                    ..ev(pair(&jid, &nid), ts, Kind::JobOffer)
                });
                rows.push(FleetEvent {
                    ask_memory_mib: Some(2048.0),
                    ..ev(job(&jid), ts - 2 * MIN, Kind::JobQueued)
                });
                if handed {
                    let ended = FleetEvent {
                        end: Some(if step % 3 == 0 {
                            End::Failed
                        } else {
                            End::Done
                        }),
                        job_usd: Some((step % 5) as f32 * 0.01),
                        run_ms: Some(600_000.0),
                        ..ev(job(&jid), ts + 10 * MIN, Kind::JobEnded)
                    };
                    rows.push(FleetEvent {
                        wait_ms: Some(120_000.0),
                        ..ev(pair(&jid, &nid), ts, Kind::JobHanded)
                    });
                    rows.push(FleetEvent {
                        id: pair(&jid, &nid),
                        ..ended.clone()
                    });
                    rows.push(ended);
                }
            }
        }
    }
    rows.sort_by_key(|e| e.ts_ms);
    (rows, ticks)
}

#[test]
fn spec_is_pinned_and_spec_json_current() {
    let spec = watt_volta::project(&[], &[]).spec(0).unwrap();
    assert_eq!(
        spec.head_names(),
        [
            "job_ok",
            "queue_wait",
            "node_drop",
            "node_role",
            "place_job"
        ]
    );
    // Moved from aef76df4db64c758 by `target_only` on the live policy's logged fields; then
    // from c4660af2badd7372 by `.rows(..)` (the fleet row format, so the spec alone syncs the
    // rows) and `.explore(0.05)` (the act epsilon as data); then from db47affb3f1632ab by the
    // placement fields (`native`, `arch`, `serving`, `reason_class`) and `place_job`'s
    // relevance moving from `job_usd` to completion (`job_ok`: one unit for every job); then
    // from eabab99dd13a68d0 by the shared FleetEvent's dollar fields (`revenue_usd`,
    // `energy_usd`, `serve_revenue_usd`); then from 9637b130efff3573 by its raw GPU and job
    // size facts (`hidden`, `layers`, `params`, `gpu_vram_mb`, `display`, `unified_memory`);
    // then from 91293652ed96e814 by `reason_class` becoming `#[watt(target)]` (a
    // pattern-matched class: on the tape for the readout, no model input column); then from
    // a04f2262b947bf84 by `.text(TEXT_DIM, TEXT_MODEL)` (`JobEnded.text`, the redacted end
    // reason's 128-wide embedding: `emb_dim` 128 and `emb_model` pinned in the spec); then from
    // 9fecc89e63d8ca85 by `TEXT_MODEL` = the served model `qwen3-vl-embedding-2b`; then from
    // e95cc103c040e5e4 by `.ref_slots(&["global", "node", "job"])` (Watt-Native Ontology);
    // then from 99a8c4e36173c60b by the 4 live `ReasonClass` serving variants.
    assert_eq!(spec.version_id(), "d53b6a48e61c83a4");
    assert_eq!(spec.events.ref_slots, ["global", "node", "job"]);
    assert_eq!(
        (spec.events.emb_dim, spec.events.emb_model.as_deref()),
        (128, Some(watt_fleet::TEXT_MODEL))
    );
    let reason = spec.events.fields.iter().find(|f| f.name == "reason_class");
    assert!(reason.unwrap().is_target());
    assert!(spec
        .input_schema()
        .fields
        .iter()
        .all(|f| f.name != "reason_class"));
    assert_eq!(spec.target_warnings(), Vec::<String>::new());
    let file = include_str!("../spec.json");
    assert_eq!(
        file.trim_end(),
        spec.to_json(),
        "regenerate: cargo run -q -p watt-volta -- --print-spec > crates/watt-volta/spec.json"
    );
}

#[test]
fn synthetic_fleet_builds_and_outcomes_label() {
    let (rows, ticks) = fleet();
    let dir = std::env::temp_dir().join(format!("watt_volta_{}", std::process::id()));
    let (spec, tape) = watt_volta::project(&rows, &ticks)
        .build_local(&dir)
        .unwrap();
    let summary = watt::label_summary(&spec, &rows, tape.last_ts_ms).unwrap();
    for s in summary.iter().take(3) {
        assert!(s.labelled > 0 && s.warning.is_none(), "{s:?}");
    }
    // The act (IPS propensity) and the rank (logged `chosen` + propensity) still label from
    // target-only fields: on the tape, only masked out of the model's input.
    for s in &summary[3..] {
        assert!(s.labelled > 0, "{s:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// One placement on pair `j@n` at `ts`: the offer (handed), the hand-out and the end mirrored
/// on the pair, as Mission Control writes them.
fn placement(j: &str, n: &str, ts: i64, end: End, class: ReasonClass) -> Vec<FleetEvent> {
    let p = pair(j, n);
    let ev = |ts_ms, kind| FleetEvent {
        id: p,
        ts_ms,
        kind,
        ..FleetEvent::default()
    };
    vec![
        FleetEvent {
            want: Some(format!("{n}.{ts}")),
            chosen: Some(true),
            propensity: Some(0.95),
            native: Some(true),
            ..ev(ts, Kind::JobOffer)
        },
        FleetEvent {
            wait_ms: Some(1_000.0),
            ..ev(ts + 1_000, Kind::JobHanded)
        },
        FleetEvent {
            end: Some(end),
            reason_class: Some(class),
            run_ms: Some(600_000.0),
            ..ev(ts + 10 * MIN, Kind::JobEnded)
        },
    ]
}

/// `job_ok` labels the pair's `JobHanded` from the `JobEnded` mirrored on the pair, and
/// `place_job`'s relevance is the same completion: a native training job killed by infra
/// scores 0, a clean one 1 (training jobs earn no `job_usd`, so the old relevance scored both 0).
#[test]
fn placement_labels_read_the_pair_stream() {
    let spec = watt_volta::project(&[], &[]).spec(0).unwrap();
    let names = spec.head_names();
    let (ok, place) = (
        names.iter().position(|h| *h == "job_ok").unwrap(),
        names.iter().position(|h| *h == "place_job").unwrap(),
    );
    let mut rows = placement("good", "n1", 0, End::Done, ReasonClass::Unknown);
    rows.extend(placement("bad", "n1", MIN, End::Failed, ReasonClass::Infra));
    let labels = watt::labels(&spec, &rows, 13 * 60 * MIN).unwrap();
    let of = |p: u64| &labels.iter().find(|(e, _)| *e == p).unwrap().1;
    for (p, done, reward) in [
        (pair("good", "n1"), 1.0, 1.0),
        (pair("bad", "n1"), 0.0, 0.0),
    ] {
        let heads = of(p);
        let HeadLabels::Outcome(job_ok) = &heads[ok] else {
            panic!("job_ok is an outcome")
        };
        assert_eq!(job_ok[1], Some(done), "job_ok at the pair's JobHanded");
        let HeadLabels::Rank(rel) = &heads[place] else {
            panic!("place_job is a rank")
        };
        assert_eq!(
            rel[0],
            Some(reward),
            "place_job relevance at the handed offer"
        );
    }
}

/// `node_role` never reads what the live policy logged at the decision. Perturbing a
/// `RoleStep`'s logged choice and everything the logging policy wrote with it (`role`,
/// `applied`, `propensity`, `live_role`, every `p_*`) leaves the model input at that
/// decision and every head's output there bit-identical under the champion's act mask
/// (`role` is the act's choice field, masked; the rest are `#[watt(target)]`, no input
/// column). Without the mask `role` is an input and the act's outputs move: the test has teeth.
#[test]
fn node_role_never_reads_the_logged_choice_or_propensity() {
    use watt::Event;
    use watt_fleet::Role;
    use watt_rl_sdk::mind::{synthetic_champion, Mind};
    use watt_rl_sdk::schema::export as key;
    let (mut rows, ticks) = fleet();
    // Live-shaped logging: the live model's pick and probabilities ride on every RoleStep.
    for r in rows.iter_mut().filter(|r| r.kind == Kind::RoleStep) {
        r.live_role = r.role;
        (r.p_mine, r.p_embed, r.p_decide, r.p_both_ai, r.p_sandbox) =
            (Some(0.8), Some(0.05), Some(0.05), Some(0.05), Some(0.05));
    }
    let spec = watt_volta::project(&rows, &ticks).spec(0).unwrap();
    let at = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.kind == Kind::RoleStep)
        .nth(100)
        .unwrap()
        .0;
    let mut perturbed = rows.clone();
    let p = &mut perturbed[at];
    assert_ne!(p.role, Some(Role::Sandbox));
    p.role = Some(Role::Sandbox);
    p.live_role = Some(Role::Sandbox);
    p.applied = p.applied.map(|a| !a);
    p.propensity = Some(0.006);
    (p.p_mine, p.p_embed, p.p_decide, p.p_both_ai, p.p_sandbox) = (
        Some(0.006),
        Some(0.006),
        Some(0.006),
        Some(0.006),
        Some(0.976),
    );

    // The tape slots differ (the labels see the perturbation), only in the perturbed fields.
    let slots = |e: &FleetEvent| {
        let mut x = vec![0f32; spec.events.obs_dim as usize];
        e.encode(&mut x);
        x
    };
    let logged: Vec<std::ops::Range<usize>> = spec
        .events
        .fields
        .iter()
        .filter(|f| f.name == "role" || f.is_target())
        .map(|f| f.slot as usize..(f.slot + f.width) as usize)
        .collect();
    let outside = |x: &[f32]| -> Vec<u32> {
        (0..x.len())
            .filter(|i| !logged.iter().any(|r| r.contains(i)))
            .map(|i| x[i].to_bits())
            .collect()
    };
    let (xa, xb) = (slots(&rows[at]), slots(&perturbed[at]));
    assert_ne!(xa, xb, "the perturbation reaches the tape");
    assert_eq!(outside(&xa), outside(&xb));

    // The model input at the decision: no target field has a column, `role` is masked.
    let input = spec.input_schema();
    assert!(input.fields.iter().all(|f| !matches!(
        f.name.as_str(),
        "applied" | "chosen" | "propensity" | "live_role"
    ) && !f.name.starts_with("p_")));
    let mask = spec.obs_mask(&input);
    let kind = input.kinds.iter().position(|k| k == "RoleStep").unwrap();
    let model_input = |x: &[f32]| {
        let mut obs = vec![0f32; input.dim as usize];
        watt_rl_sdk::schema::input::ColumnMap::new(&input, &spec.events).gather(x, &mut obs);
        mask.apply(&mut obs, kind as u16, false, true);
        obs.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    assert_eq!(model_input(&xa), model_input(&xb), "input at the decision");

    // Every head's output at the decision, with and without the act mask.
    let entity = rows[at].entity();
    let outputs = |ev: &[FleetEvent], extra: &[(String, String)]| {
        let champion = synthetic_champion(&spec, extra);
        let mind = Mind::new(&spec, &champion, 64).unwrap();
        let mut ticks = ticks.iter().peekable();
        for e in &ev[..=at] {
            while let Some(t) = ticks.next_if(|t| t.ts_ms <= e.ts_ms) {
                mind.observe(t).unwrap();
            }
            mind.observe(e).unwrap();
        }
        let act = mind.act("node_role").unwrap();
        let (mut q, mut pi) = ([f32::NAN; 5], [f32::NAN; 5]);
        assert!(mind.choose(act, entity, &mut q).is_some());
        assert_eq!(mind.probs(act, entity, &mut pi), Some(5));
        let heads = ["job_ok", "queue_wait", "node_drop", "place_job"]
            .map(|h| mind.p(mind.head(h).unwrap(), entity).map(f32::to_bits));
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        (bits(&q), bits(&pi), heads)
    };
    let masked = [(
        key::ACT_MASK.to_string(),
        key::ACT_MASK_DECISION.to_string(),
    )];
    let a = outputs(&rows, &masked);
    assert!(a.0.iter().all(|x| f32::from_bits(*x).is_finite()));
    assert_eq!(a, outputs(&perturbed, &masked), "outputs at the decision");
    assert_ne!(
        outputs(&rows, &[]).0,
        outputs(&perturbed, &[]).0,
        "unmasked, the logged role would leak"
    );
}

#[test]
fn jsonl_refs_match_fleet_entity_tenant_ids() {
    use watt::Event;
    use watt_rl_sdk::event::parse_row;
    use watt_rl_sdk::mind::tenant_id;

    let spec = watt_volta::project(&[], &[]).spec(0).unwrap();
    let fmt = spec.rows.as_ref().unwrap();
    let tick = parse_row(&spec.events, fmt, r#"{"kind":"FleetTick","ts_ms":1000}"#).unwrap();
    let node_row = parse_row(
        &spec.events,
        fmt,
        r#"{"kind":"NodeSample","ts_ms":1000,"node":"n1"}"#,
    )
    .unwrap();
    let job_row = parse_row(
        &spec.events,
        fmt,
        r#"{"kind":"JobQueued","ts_ms":1000,"job":"j1"}"#,
    )
    .unwrap();
    let offer = parse_row(
        &spec.events,
        fmt,
        r#"{"kind":"JobOffer","ts_ms":2000,"pair":"j1@n1","want":"w1","refs":{"global":0,"node":"node:n1","job":"job:j1"}}"#,
    )
    .unwrap();
    let role_step = parse_row(
        &spec.events,
        fmt,
        r#"{"kind":"RoleStep","ts_ms":2000,"node":"n1","role":"Mine","refs":{"global":0}}"#,
    )
    .unwrap();

    assert!(tick.global());
    assert_eq!(tenant_id(tick.entity()), 0);
    assert_eq!(
        offer.refs(),
        &[Some(0), Some(node_row.entity()), Some(job_row.entity())]
    );
    assert_eq!(role_step.refs(), &[Some(0), None, None]);
}
