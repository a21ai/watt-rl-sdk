//! Harrison's fleet direction as SDK primitives: one named model per project, live-path
//! baselines, project Elo + scorecard, ledger completeness, typed invariants.

use std::path::PathBuf;

use watt_rl_sdk::{
    project_scorecard_from, read_fleet_history_from, score_capabilities, stamp_wmd1_footer,
    AutoRetrainConfig, CapabilityEval, CapabilitySpec, ChampionStore, ComputeBudget, Decider,
    DecisionHead, EvalMetric, ExperimentVerdict, GenerationCandidate, HeadBinding, HeadKind,
    InvariantKind, InvariantSet, LabelSource, LiveDecisionBaseline, LiveDecisionRegistry,
    LiveStatus, MetricDirection, ModelId, MultiHeadPolicy, PolicyMetadata, PolicyTapeEvaluator,
    ProjectModel, PromoteOutcome, RecordKind, TapeRecordBuilder, TapeRecordRef,
};

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("watt_v096_dir_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn policy_bytes(obs: usize, hidden: usize, seed: f32) -> Vec<u8> {
    let w = |n: usize, k: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((((i * 7919) % 97) as f32) / 97.0 - 0.5) * k * seed)
            .collect()
    };
    let s = 1.0 / (hidden as f32).sqrt();
    let heads = vec![
        DecisionHead::with_kind(
            "alert",
            HeadKind::Discrete,
            2,
            hidden,
            w(2 * hidden, s),
            vec![0.0; 2],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "revenue",
            HeadKind::Continuous,
            1,
            hidden,
            w(hidden, s),
            vec![0.0],
        )
        .unwrap(),
    ];
    let p = MultiHeadPolicy::new(
        obs,
        hidden,
        1,
        w(hidden * obs, 1.0 / (obs as f32).sqrt()),
        vec![0.0; hidden],
        vec![w(3 * hidden * hidden, s)],
        vec![vec![0.0; 3 * hidden]],
        heads,
        Vec::new(),
        0.0,
    )
    .unwrap();
    let mut bytes = p.to_bytes();
    stamp_wmd1_footer(
        &mut bytes,
        PolicyMetadata {
            obs_dim: obs as u32,
            hidden_size: hidden as u32,
            num_layers: 1,
            num_actions: 2,
            schema_hash: 0x51,
            ..PolicyMetadata::default()
        },
    )
    .unwrap();
    bytes
}

fn glass() -> ProjectModel {
    ProjectModel::new(
        ModelId::new("asg", "Glass"),
        vec![
            CapabilitySpec::new(
                "measure_alert",
                "roc_auc",
                MetricDirection::HigherIsBetter,
                LiveStatus::Live,
                0.70,
            )
            .with_ceiling(1.0),
            CapabilitySpec::new(
                "revenue",
                "mae",
                MetricDirection::LowerIsBetter,
                LiveStatus::Shadow,
                10.0,
            )
            .with_ceiling(0.0),
        ],
    )
}

fn candidate<'a>(
    model: &'a ProjectModel,
    bytes: &'a [u8],
    arch: &'a str,
    evals: &'a [CapabilityEval],
    dir: &'a std::path::Path,
) -> GenerationCandidate<'a> {
    GenerationCandidate {
        model,
        bytes,
        arch: Some(arch),
        run_id: "run",
        job_id: Some("job-1"),
        evals,
        gate: None,
        lineage_dir: dir,
        decision_gates: None,
        ledger_rows: None,
    }
}

#[test]
fn one_named_model_generations_survive_arch_changes_and_must_beat_the_live_path() {
    let dir = tmp_dir("gen");
    let lineage = dir.join("lineage");
    let store = ChampionStore::open(dir.join("champ")).unwrap();
    let cfg = AutoRetrainConfig::default_for("asg", "repo");
    let model = glass();
    let bytes = policy_bytes(8, 16, 1.0);

    // A live head without a scored live decision path is refused.
    let no_base = [
        CapabilityEval::new("measure_alert", 0.82),
        CapabilityEval::new("revenue", 8.0),
    ];
    let err = store
        .promote_generation(
            &cfg,
            &candidate(&model, &bytes, "mingru", &no_base, &lineage),
        )
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    // Gen 1 (MinGRU): beats the rule parser on the live head, revenue has no bar yet.
    let g1 = [
        CapabilityEval::new("measure_alert", 0.82).with_live_baseline("rule_parser_or_gen4", 0.75),
        CapabilityEval::new("revenue", 8.0),
    ];
    let d1 = store
        .promote_generation(&cfg, &candidate(&model, &bytes, "mingru", &g1, &lineage))
        .unwrap();
    assert_eq!(d1.outcome, PromoteOutcome::Promoted { generation: 1 });
    assert_eq!(d1.display_name, "Glass Gen 1");
    assert_eq!(d1.records.len(), 2);
    assert!(d1
        .records
        .iter()
        .all(|r| r.generation == 1 && r.experiment_seq == 1));
    assert_eq!(d1.records[0].live_baseline, Some(0.75));
    assert_eq!(d1.records[0].live_status, Some(LiveStatus::Live));
    assert_eq!(d1.records[0].model, "Glass");
    let meta = store.read_meta().unwrap();
    assert_eq!(meta.model_name.as_deref(), Some("Glass"));
    assert_eq!(meta.arch.as_deref(), Some("mingru"));

    // Beats the incumbent (0.82) but loses to a stronger live path (0.90) -> rejected.
    let lose_live = [
        CapabilityEval::new("measure_alert", 0.85).with_live_baseline("rule_parser_or_gen4", 0.90),
        CapabilityEval::new("revenue", 7.0),
    ];
    let d = store
        .promote_generation(
            &cfg,
            &candidate(&model, &bytes, "deltanet", &lose_live, &lineage),
        )
        .unwrap();
    assert_eq!(d.outcome, PromoteOutcome::RejectedDidNotBeatChampion);
    assert!(d.capabilities[0].regressed);
    assert_eq!(d.generation, 1);

    // Better alert, worse revenue: default rule (no regression) rejects...
    let mixed = [
        CapabilityEval::new("measure_alert", 0.88).with_live_baseline("rule_parser_or_gen4", 0.75),
        CapabilityEval::new("revenue", 9.0),
    ];
    let d = store
        .promote_generation(
            &cfg,
            &candidate(&model, &bytes, "deltanet", &mixed, &lineage),
        )
        .unwrap();
    assert_eq!(d.verdict, ExperimentVerdict::Rejected);
    // ...and with revenue as the primary, the revenue regression still rejects.
    let primary = glass().with_primary("revenue");
    let d = store
        .promote_generation(
            &cfg,
            &candidate(&primary, &bytes, "deltanet", &mixed, &lineage),
        )
        .unwrap();
    assert_eq!(d.verdict, ExperimentVerdict::Rejected);

    // Gen 2 switches architecture (DeltaNet) and beats every bar: lineage continues.
    let g2 = [
        CapabilityEval::new("measure_alert", 0.88).with_live_baseline("rule_parser_or_gen4", 0.75),
        CapabilityEval::new("revenue", 6.5),
    ];
    let d2 = store
        .promote_generation(&cfg, &candidate(&model, &bytes, "deltanet", &g2, &lineage))
        .unwrap();
    assert_eq!(d2.outcome, PromoteOutcome::Promoted { generation: 2 });
    assert_eq!(d2.display_name, "Glass Gen 2");
    assert!(d2.project_elo > d1.project_elo);

    // The primary (measure_alert) must strictly win: improving only revenue is not enough.
    let only_secondary = [
        CapabilityEval::new("measure_alert", 0.88).with_live_baseline("rule_parser_or_gen4", 0.75),
        CapabilityEval::new("revenue", 6.0),
    ];
    let d = store
        .promote_generation(
            &cfg,
            &candidate(&model, &bytes, "deltanet", &only_secondary, &lineage),
        )
        .unwrap();
    assert_eq!(d.verdict, ExperimentVerdict::Rejected);
    let bad_primary = glass().with_primary("nope");
    assert!(store
        .promote_generation(
            &cfg,
            &candidate(&bad_primary, &bytes, "deltanet", &only_secondary, &lineage)
        )
        .is_err());

    // Ties lose, even against a matching live path.
    let tie = [
        CapabilityEval::new("measure_alert", 0.88).with_live_baseline("rule_parser_or_gen4", 0.88),
        CapabilityEval::new("revenue", 6.5),
    ];
    let d = store
        .promote_generation(&cfg, &candidate(&model, &bytes, "deltanet", &tie, &lineage))
        .unwrap();
    assert_eq!(d.verdict, ExperimentVerdict::Rejected);

    // Scorecard: "what the current gen can do", plus one Elo line across both archs.
    let card = project_scorecard_from(&lineage, &model);
    assert_eq!(card.display_name, "Glass Gen 2");
    assert_eq!(card.arch, "deltanet");
    assert_eq!(card.elo_history.points.len(), 2);
    assert_eq!(card.elo_history.points[0].arch, "mingru");
    assert_eq!(card.elo, Some(d2.project_elo));
    let alert = &card.rows[0];
    assert_eq!(
        (alert.lockbox_score, alert.live_baseline),
        (Some(0.88), Some(0.75))
    );
    assert_eq!(alert.beats_live_path, Some(true));
    assert_eq!(alert.status, LiveStatus::Live);
    assert_eq!(card.rows[1].lockbox_score, Some(6.5));

    // Every attempt is in the ledger (2 capabilities x 7 attempts), one seq per attempt.
    let hist = read_fleet_history_from(&lineage, "asg", "Glass");
    assert_eq!(hist.len(), 14);
    let seqs: std::collections::BTreeSet<u64> = hist.iter().map(|r| r.experiment_seq).collect();
    assert_eq!(seqs.len(), 7);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn registry_flags_unledgered_models_and_heuristic_deciders() {
    let dir = tmp_dir("reg");
    let lineage = dir.join("lineage");
    let store = ChampionStore::open(dir.join("champ")).unwrap();
    let cfg = AutoRetrainConfig::default_for("asg", "repo");
    let model = glass();
    let bytes = policy_bytes(8, 16, 1.0);
    let id = model.id.clone();

    let reg = LiveDecisionRegistry::new("asg")
        .register_live_decision_model("measure_alert_sms", &id, "measure_alert")
        .guarded_by(vec![
            ("kill_switch".into(), InvariantKind::KillSwitch),
            ("already_alerted_today".into(), InvariantKind::Dedupe),
        ])
        .register_decision(
            "lead_priority",
            Decider::PhraseList {
                description: "urgent/asap keyword list".into(),
            },
        );
    let audit = reg.audit(&lineage);
    assert_eq!(audit.missing_from_ledger.len(), 1, "Glass not promoted yet");
    assert_eq!(audit.heuristic_deciders.len(), 1);
    assert_eq!(audit.heuristic_deciders[0].1, "phrase_list");

    let evals = [
        CapabilityEval::new("measure_alert", 0.8).with_live_baseline("rule_parser", 0.7),
        CapabilityEval::new("revenue", 9.0),
    ];
    store
        .promote_generation(&cfg, &candidate(&model, &bytes, "mingru", &evals, &lineage))
        .unwrap();
    let audit = reg.audit(&lineage);
    assert!(audit.missing_from_ledger.is_empty());
    assert!(
        !audit.is_clean(),
        "the phrase list is still a heuristic decider"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn invariants_only_veto_and_are_typed() {
    struct Ctx {
        booked: bool,
        kill: bool,
    }
    let not_booked = ("already_booked", InvariantKind::FactJoin, |c: &Ctx| {
        !c.booked
    });
    let kill = ("kill_switch", InvariantKind::KillSwitch, |c: &Ctx| !c.kill);
    let set = InvariantSet::new().with(&kill).with(&not_booked);
    assert!(set
        .check(&Ctx {
            booked: false,
            kill: false
        })
        .is_ok());
    let veto = set
        .check(&Ctx {
            booked: true,
            kill: false,
        })
        .unwrap_err();
    assert_eq!(
        (veto.name.as_str(), veto.kind),
        ("already_booked", InvariantKind::FactJoin)
    );
    assert_eq!(set.describe().len(), 2);
}

struct RuleParser;

impl LiveDecisionBaseline for RuleParser {
    fn name(&self) -> &str {
        "rule_parser_v3"
    }
    fn predict(&mut self, capability: &str, rec: &TapeRecordRef<'_>) -> Option<f32> {
        // The shipping rule: alert when feature 0 is positive; revenue = feature 1.
        match capability {
            "measure_alert" => rec.feature(0).map(|f| if f > 0.0 { 1.0 } else { 0.0 }),
            "revenue" => rec.feature(1),
            _ => None,
        }
    }
}

#[test]
fn score_capabilities_scores_every_head_and_the_live_path_on_the_same_rows() {
    let obs = 8;
    let bytes = policy_bytes(obs, 16, 1.0);
    let mut tape = Vec::new();
    for i in 0..400usize {
        let f0 = if i % 3 == 0 { 0.5 } else { -0.5 };
        let feats: Vec<f32> = (0..obs)
            .map(|j| {
                if j == 0 {
                    f0
                } else {
                    ((i * 7 + j) % 11) as f32 / 11.0
                }
            })
            .collect();
        let mut buf = Vec::new();
        TapeRecordBuilder::new(RecordKind::Decision, 1_760_000_000_000 + i as i64)
            .tenant((i % 4) as u32)
            .features(&feats)
            .cont_targets(&[if f0 > 0.0 { 1.0 } else { 0.0 }, 2.0 * feats[1]])
            .encode_into(&mut buf)
            .unwrap();
        tape.push(buf);
    }
    let refs: Vec<&[u8]> = tape.iter().map(Vec::as_slice).collect();
    let heads = [
        HeadBinding {
            capability: "measure_alert".into(),
            head_idx: 0,
            metric: EvalMetric::RocAuc,
            label: LabelSource::Fn(|r| r.cont_target(0)),
            pred: |o| o[1] - o[0],
        },
        HeadBinding {
            capability: "revenue".into(),
            head_idx: 1,
            metric: EvalMetric::Mae,
            label: LabelSource::Fn(|r| r.cont_target(1)),
            pred: |o| o[0],
        },
    ];
    let mut ev =
        PolicyTapeEvaluator::from_bytes_verified(&bytes, 0x51, obs, ComputeBudget::fast()).unwrap();
    let mut rule = RuleParser;
    let scores = score_capabilities(&mut ev, &refs, &heads, Some(&mut rule));
    assert_eq!(scores.len(), 2);
    assert_eq!(scores[0].rows, 400);
    assert_eq!(
        scores[0].metric.direction(),
        MetricDirection::HigherIsBetter
    );
    // The shipping rule is the label generator here: perfect AUC, and the scorer reports it.
    let (name, base_auc) = scores[0].live_baseline.clone().unwrap();
    assert_eq!(name, "rule_parser_v3");
    assert!((base_auc - 1.0).abs() < 1e-9);
    assert!(scores[0].candidate.is_finite() && scores[0].candidate < 0.999);
    assert!(!scores[0].leak_suspected);
    // Revenue baseline = feature 1, label = 2 * feature 1 -> MAE = mean(feature 1).
    assert!(scores[1].live_baseline.as_ref().unwrap().1 > 0.0);
    let ce = scores[0].to_capability_eval();
    assert_eq!(ce.live_baseline.unwrap().score, base_auc);
    // Leak detector thresholds.
    assert!(EvalMetric::RocAuc.compute(&[0.1, 0.9, 0.2, 0.8], &[0.0, 1.0, 0.0, 1.0]) >= 0.999);
}

#[test]
fn decision_gates_ship_with_the_champion_and_fail_closed() {
    use watt_rl_sdk::{ChampionManifest, DecisionGates};
    let dir = tmp_dir("gates");
    let lineage = dir.join("lineage");
    let store = ChampionStore::open(dir.join("champ")).unwrap();
    let cfg = AutoRetrainConfig::default_for("quant", "repo");
    let model = ProjectModel::new(
        ModelId::new("quant", "Pumpkin"),
        vec![CapabilitySpec::new(
            "pnl",
            "trimmed_mean",
            MetricDirection::HigherIsBetter,
            LiveStatus::Shadow,
            0.0008,
        )],
    );
    let bytes = policy_bytes(8, 16, 1.0);
    let gates = DecisionGates::new()
        .with("min_prob", 0.50)
        .with("min_value", 0.0);
    let evals = [CapabilityEval::new("pnl", 0.0039)];
    let mut c = candidate(&model, &bytes, "mingru", &evals, &lineage);
    c.decision_gates = Some(&gates);
    let d = store.promote_generation(&cfg, &c).unwrap();
    assert_eq!(d.display_name, "Pumpkin Gen 1");

    // Serving reads the evaluated thresholds from the champion, never an env default.
    let meta = store.read_meta().unwrap();
    assert_eq!(meta.gates.require("min_prob"), Ok(0.50));
    assert_eq!(meta.gates.require("min_value"), Ok(0.0));
    assert!(
        meta.gates.require("max_entry_impact").is_err(),
        "missing gate must fail closed"
    );

    // Manifest round trip (R2 registry -> watcher -> last_manifest()).
    let m = ChampionManifest {
        generation: 11,
        sha256: "a".repeat(64),
        artifact_key: "champion/gen-11-aaaaaaaa.wrl6".into(),
        gates: gates.clone(),
        ..ChampionManifest::default()
    };
    let back = ChampionManifest::from_json(&m.to_json()).unwrap();
    assert_eq!(back.gates, gates);
    assert!(ChampionManifest::default()
        .gates
        .require("min_prob")
        .is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_install_path_writes_the_project_ledger_once_and_backfill_covers_old_champions() {
    use watt_rl_sdk::{ChampionScores, LedgerBinding, LineagePromote};
    let dir = tmp_dir("bind");
    let lineage = dir.join("lineage");
    let binding = LedgerBinding {
        lineage_dir: lineage.clone(),
        model: ModelId::new("shreddys", "Shredder"),
        capabilities: vec!["tomorrow".into(), "next_7d".into()],
        metric: "lockbox_r2".into(),
        direction: MetricDirection::HigherIsBetter,
    };
    let bytes = policy_bytes(8, 16, 1.0);

    // Backfill: a champion installed before the binding (Intraday Gen 2 case).
    let raw = ChampionStore::open(dir.join("intraday")).unwrap();
    raw.install_verified_champion_scored(
        &bytes,
        &ChampionScores::lockbox(0.888321, "lockbox_r2", MetricDirection::HigherIsBetter),
        Some(2),
    )
    .unwrap();
    let bound = raw.clone().with_ledger(binding.clone());
    let rows = bound.backfill_ledger("backfill-intraday-gen2").unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows
        .iter()
        .all(|r| r.verdict == ExperimentVerdict::Promoted && r.generation == 2));
    assert!(rows[0].metric_desc.contains("backfill"));
    assert!(
        bound.backfill_ledger("again").unwrap().is_empty(),
        "idempotent"
    );

    // A manual / watcher install appends gen 3 automatically, exactly once.
    let g = bound
        .install_verified_champion_scored(
            &bytes,
            &ChampionScores::lockbox(0.9, "lockbox_r2", MetricDirection::HigherIsBetter),
            None,
        )
        .unwrap();
    assert_eq!(g, 3);
    let hist = read_fleet_history_from(&lineage, "shreddys", "Shredder");
    assert_eq!(hist.iter().filter(|r| r.generation == 3).count(), 2);

    // A second pod's watcher installing the same remote gen 3 does not duplicate rows.
    let pod2 = ChampionStore::open(dir.join("pod2"))
        .unwrap()
        .with_ledger(binding);
    pod2.install_verified_champion(&bytes, Some(0.9), Some(3))
        .unwrap();
    let hist = read_fleet_history_from(&lineage, "shreddys", "Shredder");
    assert_eq!(hist.iter().filter(|r| r.generation == 3).count(), 2);
    assert_eq!(
        pod2.read_meta().unwrap().model_name.as_deref(),
        Some("Shredder")
    );

    // Paths that write their own rows (lineage promote) don't get a second automatic row.
    let cfg = AutoRetrainConfig::default_for("shreddys", "repo");
    let exp = watt_rl_sdk::ExperimentRecord::new(
        "shreddys",
        "Shredder",
        "tomorrow",
        "u8_10",
        ExperimentVerdict::Held,
        "",
        0.858590,
        0.8,
        None,
        MetricDirection::HigherIsBetter,
        "lockbox_r2",
    );
    // Shreddy's u8_10: +0.00017 on average but the paired LCB is inconclusive -> Held.
    let cand_r: Vec<f32> = (0..40)
        .map(|i| if i % 2 == 0 { 0.01 } else { -0.0093 })
        .collect();
    let inc_r = vec![0.0f32; 40];
    let (out, v, rec) = bound
        .promote_if_better_with_lineage(
            &cfg,
            &LineagePromote {
                candidate_bytes: &bytes,
                candidate_returns: &cand_r,
                incumbent_returns: &inc_r,
                gate: &watt_rl_sdk::LcbGate::default(),
                experiment: &exp,
                lineage_dir: Some(&lineage),
            },
        )
        .unwrap();
    assert!(!v.passed && v.mean > 0.0);
    assert_eq!(out, PromoteOutcome::Held);
    assert_eq!(rec.verdict, ExperimentVerdict::Held);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn exploration_policy_propensities_are_exact_and_ope_recovers_the_target_value() {
    use watt_rl_sdk::{off_policy_eval, ExplorationPolicy, OffPolicyConfig, Rng};
    // Exact propensities.
    let eg = ExplorationPolicy::epsilon_greedy(0.15);
    let l = [0.1f32, 2.0, -1.0];
    assert!((eg.propensity(&l, 1) - (0.85 + 0.05)).abs() < 1e-6);
    assert!((eg.propensity(&l, 0) - 0.05).abs() < 1e-6);
    let sm = ExplorationPolicy::new(0.5, 0.1);
    let mut p = [0.0f32; 3];
    sm.probs_into(&l, &mut p);
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    // Sampling frequencies match propensities.
    let mut rng = Rng::from_seed(7);
    let mut hits = [0usize; 3];
    for _ in 0..20_000 {
        let (a, pa) = eg.sample(&l, &mut rng);
        assert!((pa - eg.propensity(&l, a)).abs() < 1e-6);
        hits[a] += 1;
    }
    assert!((hits[1] as f32 / 20_000.0 - 0.90).abs() < 0.01);

    // OPE: behavior = softmax(T=1) + 20% uniform over logged logits; reward 1 iff action 1.
    let obs = 8;
    let bytes = policy_bytes(obs, 16, 1.0);
    let behavior = ExplorationPolicy::new(1.0, 0.2);
    let mut tape = Vec::new();
    for i in 0..6000usize {
        let feats: Vec<f32> = (0..obs)
            .map(|j| (((i * 13 + j * 7) % 17) as f32 / 17.0) - 0.5)
            .collect();
        let logged = [0.3f32 * ((i % 5) as f32 - 2.0), 0.0];
        let (a, _) = behavior.sample(&logged, &mut rng);
        let seq = i as u64 + 1;
        let mut d = Vec::new();
        TapeRecordBuilder::new(RecordKind::Decision, 1_760_000_000_000 + i as i64)
            .tenant((i % 3) as u32)
            .features(&feats)
            .actions(&[a as i32])
            .logits(&logged)
            .decision_seq(seq)
            .encode_into(&mut d)
            .unwrap();
        tape.push(d);
        let mut r = Vec::new();
        TapeRecordBuilder::new(RecordKind::Reward, 1_760_000_000_000 + i as i64)
            .actions(&[seq as u32 as i32, (seq >> 32) as u32 as i32])
            .reward(if a == 1 { 1.0 } else { 0.0 })
            .encode_into(&mut r)
            .unwrap();
        tape.push(r);
    }
    let refs: Vec<&[u8]> = tape.iter().map(Vec::as_slice).collect();

    // Ground truth: how often the greedy candidate picks action 1 (stepping in tape order).
    let mut truth_ev =
        PolicyTapeEvaluator::from_bytes_verified(&bytes, 0x51, obs, ComputeBudget::fast()).unwrap();
    let (mut ones, mut n) = (0usize, 0usize);
    for raw in &refs {
        let r = TapeRecordRef::decode(raw).unwrap();
        if r.kind != RecordKind::Decision {
            continue;
        }
        truth_ev
            .step_record_heads(&r, |h, out| {
                if h == 0 {
                    n += 1;
                    if out[1] > out[0] {
                        ones += 1;
                    }
                }
            })
            .unwrap();
    }
    let truth = ones as f32 / n as f32;

    let mut cand =
        PolicyTapeEvaluator::from_bytes_verified(&bytes, 0x51, obs, ComputeBudget::fast()).unwrap();
    let rep = off_policy_eval(
        &mut cand,
        &refs,
        &OffPolicyConfig::new(behavior, ExplorationPolicy::greedy()),
    );
    assert_eq!(rep.usable, 6000);
    assert_eq!(rep.missing_logs, 0);
    assert!(
        (rep.snips.estimate - truth).abs() < 0.05,
        "snips {} vs truth {truth}",
        rep.snips.estimate
    );
    assert!(rep.snips.lcb <= rep.snips.estimate);
}

#[test]
fn spearman_metric_for_rank_heads() {
    assert!(
        (EvalMetric::Spearman.compute(&[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]) - 1.0)
            .abs()
            < 1e-12
    );
    assert!(
        (EvalMetric::Spearman.compute(&[1.0, 2.0, 3.0, 4.0], &[4.0, 3.0, 2.0, 1.0]) + 1.0).abs()
            < 1e-12
    );
    assert_eq!(
        EvalMetric::Spearman.direction(),
        MetricDirection::HigherIsBetter
    );
}
