//! Leakage guard (Area21 OS head-0 case) and OpsCapability as the one capability concept.

use std::path::PathBuf;

use watt_rl_sdk::{
    check_lockbox_scores, scan_tape_targets, validate_codec_timing, AutoRetrainConfig,
    CapabilityEval, CapabilityLockboxScore, CapabilityRegistry, CapabilityTelemetry, ChampionStore,
    CtxFamily, EvalMetric, FeatureCodec, FieldTiming, GenerationCandidate, LeakKind, LeakageConfig,
    LiveStatus, MetricDirection, ModelId, OpsCapability, PromoteOutcome, ProposedAction,
    RecordKind, SnapshotHeader, TapeRecordBuilder, TargetRef,
};

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("watt_v096_lc_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Area21 OS-shaped tape: 36 features, obs[28] = is_error_flag; head 0 label
/// `immediate_success = 1 - is_error_flag` (the leak), head 1 a genuine noisy label.
fn agentd_tape(n: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut f: Vec<f32> = (0..36)
            .map(|j| (((i * 31 + j * 17) % 29) as f32) / 29.0)
            .collect();
        let is_error = if (i * 7919) % 5 < 2 { 1.0 } else { 0.0 };
        f[28] = is_error;
        f[5] = ((i * 13) % 97) as f32 / 97.0;
        let immediate_success = 1.0 - is_error;
        let future_error = if (i * 104_729) % 7 < 3 { 1.0 } else { 0.0 };
        let step_label = if f[5] > 0.3 { 1.0 } else { 0.0 };
        let mut b = Vec::new();
        TapeRecordBuilder::new(RecordKind::Decision, 1_760_000_000_000 + i as i64)
            .features(&f)
            .cont_targets(&[immediate_success, future_error, step_label])
            .encode_into(&mut b)
            .unwrap();
        out.push(b);
    }
    out
}

#[test]
fn guard_catches_the_agentd_immediate_success_leak_and_a_threshold_stump() {
    let tape = agentd_tape(800);
    let refs: Vec<&[u8]> = tape.iter().map(Vec::as_slice).collect();
    let targets = vec![
        ("immediate_success".to_string(), TargetRef::ContTarget(0)),
        ("future_error_1h".to_string(), TargetRef::ContTarget(1)),
        ("threshold_label".to_string(), TargetRef::ContTarget(2)),
    ];
    let rep = scan_tape_targets(&refs, 36, &targets, &LeakageConfig::default());
    let leak = rep
        .findings
        .iter()
        .find(|f| f.capability == "immediate_success")
        .expect("agentd leak must be flagged");
    match leak.kind {
        LeakKind::SingleFeatureCorrelation { feature, corr } => {
            assert_eq!(feature, 28);
            assert!(corr < -0.999);
        }
        ref k => panic!("unexpected {k:?}"),
    }
    // A label that is a threshold of one feature is caught by the stump check.
    assert!(rep
        .findings
        .iter()
        .any(|f| f.capability == "threshold_label"
            && matches!(f.kind, LeakKind::SingleFeatureStump { feature: 5, .. })));
    // The genuine label is clean.
    assert!(!rep
        .findings
        .iter()
        .any(|f| f.capability == "future_error_1h"));
    let err = rep.clone().into_result().unwrap_err();
    assert!(err.contains("immediate_success") && err.contains("allowing"));

    // An audited allow silences only that capability.
    let cfg = LeakageConfig::default()
        .allowing("immediate_success")
        .allowing("threshold_label");
    assert!(scan_tape_targets(&refs, 36, &targets, &cfg).is_clean());
}

#[test]
fn implausible_lockbox_scores_need_an_explicit_allow_and_block_promotion() {
    let s = |cap: &str, metric, v| CapabilityLockboxScore {
        capability: cap.into(),
        metric,
        rows: 83_424,
        candidate: v,
        live_baseline: None,
        leak_suspected: false,
        lockbox_hash: 0,
    };
    let scores = [
        s("immediate_success", EvalMetric::RocAuc, 1.0),
        s("future_error_1h", EvalMetric::RocAuc, 0.7512),
        s("activity_delta", EvalMetric::Mae, 0.0),
    ];
    let rep = check_lockbox_scores(&scores, &LeakageConfig::default());
    assert_eq!(rep.findings.len(), 2);
    assert!(check_lockbox_scores(
        &scores,
        &LeakageConfig::default()
            .allowing("immediate_success")
            .allowing("activity_delta")
    )
    .is_clean());

    // promote_generation refuses a flagged eval unless explicitly allowed.
    let dir = tmp("leakpromote");
    let store = ChampionStore::open(dir.join("champ")).unwrap();
    let model = watt_rl_sdk::ProjectModel::new(
        ModelId::new("area21-os", "Roswell"),
        vec![watt_rl_sdk::CapabilitySpec::new(
            "immediate_success",
            "roc_auc",
            MetricDirection::HigherIsBetter,
            LiveStatus::Shadow,
            0.5,
        )],
    );
    let mut ev = CapabilityEval::new("immediate_success", 1.0);
    ev.leak_suspected = true;
    let evals = [ev.clone()];
    let cand = GenerationCandidate {
        model: &model,
        bytes: b"WRL6-ROSWELL",
        arch: Some("deltanet"),
        run_id: "gen2",
        job_id: None,
        evals: &evals,
        gate: None,
        lineage_dir: &dir.join("lineage"),
        decision_gates: None,
        ledger_rows: None,
    };
    let cfg = AutoRetrainConfig::default_for("area21-os", "repo");
    let err = store.promote_generation(&cfg, &cand).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    let allowed = [ev.with_leak_allowed()];
    let ok = store
        .promote_generation(
            &cfg,
            &GenerationCandidate {
                evals: &allowed,
                ..cand
            },
        )
        .unwrap();
    assert!(matches!(ok.outcome, PromoteOutcome::Promoted { .. }));
    let _ = std::fs::remove_dir_all(&dir);
}

struct AgentdCodec;
impl FeatureCodec<()> for AgentdCodec {
    const OBS_DIM: usize = 36;
    const SCHEMA_VERSION: u32 = 2;
    fn schema_hash() -> u64 {
        0xA21
    }
    fn encode(&self, _ctx: &(), out: &mut [f32]) {
        out[..36].fill(0.0);
    }
    const SLOT_NAMES: &'static [&'static str] = &[""; 36];
    const SLOT_TIMING: &'static [FieldTiming] = &{
        let mut t = [FieldTiming::DecisionTime; 36];
        t[28] = FieldTiming::OutcomeTime; // is_error_flag is set by the event's outcome
        t
    };
}

struct CleanCodec;
impl FeatureCodec<()> for CleanCodec {
    const OBS_DIM: usize = 4;
    const SCHEMA_VERSION: u32 = 1;
    fn schema_hash() -> u64 {
        1
    }
    fn encode(&self, _ctx: &(), out: &mut [f32]) {
        out[..4].fill(0.0);
    }
}

#[test]
fn outcome_time_codec_slots_are_rejected_as_inputs() {
    let err = validate_codec_timing::<AgentdCodec, ()>().unwrap_err();
    assert!(err.contains("feature: 28"), "{err}");
    assert!(validate_codec_timing::<CleanCodec, ()>().is_ok());
}

// --- OpsCapability is the capability -----------------------------------------------------

struct Fam;
impl CtxFamily for Fam {
    type Ctx<'a> = ();
}
struct Armed(bool);

struct MeasureAlert;
impl OpsCapability<Fam, Armed> for MeasureAlert {
    fn id(&self) -> &'static str {
        "measure_alert"
    }
    fn write_flag(&self) -> &'static str {
        "ENABLE_MEASURE_ALERT_SMS"
    }
    fn is_armed(&self, s: &Armed) -> bool {
        s.0
    }
    fn propose<'a>(&self, _ctx: &()) -> Option<ProposedAction<String>> {
        None
    }
    fn head(&self) -> Option<&'static str> {
        Some("alert")
    }
    fn metric(&self) -> Option<&'static str> {
        Some("turn_roc_auc")
    }
    fn anchor(&self) -> f64 {
        0.5
    }
    fn ceiling(&self) -> Option<f64> {
        Some(1.0)
    }
    fn decided_by(&self) -> Option<&'static str> {
        Some("parser OR old 6-head")
    }
}

struct QuoteFollowup;
impl OpsCapability<Fam, Armed> for QuoteFollowup {
    fn id(&self) -> &'static str {
        "quote_followup"
    }
    fn write_flag(&self) -> &'static str {
        "ENABLE_QUOTE_FOLLOWUP"
    }
    fn propose<'a>(&self, _ctx: &()) -> Option<ProposedAction<String>> {
        None
    }
    fn decided_by(&self) -> Option<&'static str> {
        Some("rule: 48h no reply")
    }
}

#[test]
fn ops_capability_registry_derives_model_ledger_registry_and_grafana_snapshot() {
    let dir = tmp("caps");
    let lineage = dir.join("lineage");
    let reg: CapabilityRegistry<Fam, Armed> = CapabilityRegistry::new()
        .with_capability(MeasureAlert)
        .with_capability(QuoteFollowup);
    let squeegee = ModelId::new("asg-glass", "Squeegee");
    let shadow = Armed(false);

    // One registry -> the one project model (model-backed capabilities only).
    let model = reg.project_model(squeegee.clone(), &shadow);
    assert_eq!(model.capabilities.len(), 1);
    let spec = &model.capabilities[0];
    assert_eq!(
        (spec.name.as_str(), spec.metric.as_str()),
        ("measure_alert", "turn_roc_auc")
    );
    assert_eq!(spec.status, LiveStatus::Shadow);
    assert_eq!(spec.ceiling, Some(1.0));

    // Promote Squeegee: ledger rows are keyed by OpsCapability::id().
    let store = ChampionStore::open(dir.join("champ")).unwrap();
    let evals = [CapabilityEval::new("measure_alert", 0.9606)
        .with_live_baseline("parser OR old 6-head", 0.71)];
    let d = store
        .promote_generation(
            &AutoRetrainConfig::default_for("asg-glass", "repo"),
            &GenerationCandidate {
                model: &model,
                bytes: b"WRL6-SQUEEGEE",
                arch: Some("mingru"),
                run_id: "gen7",
                job_id: Some("job-7"),
                evals: &evals,
                gate: None,
                lineage_dir: &lineage,
                decision_gates: None,
                ledger_rows: None,
            },
        )
        .unwrap();
    assert_eq!(d.display_name, "Squeegee Gen 1");
    assert_eq!(d.records[0].capability, "measure_alert");

    // Live-decision registry from the same capabilities: nothing armed -> both heuristic.
    let audit = reg
        .live_decision_registry(&squeegee, &shadow)
        .audit(&lineage);
    assert_eq!(audit.heuristic_deciders.len(), 2);
    // Arming the model-backed capability makes the head the decider.
    let armed_audit = reg
        .live_decision_registry(&squeegee, &Armed(true))
        .audit(&lineage);
    assert_eq!(armed_audit.heuristic_deciders.len(), 1);
    assert!(armed_audit.missing_from_ledger.is_empty());

    // Grafana snapshot (SCHEMA.md) from the ledger, every capability seeded.
    let path = dir.join("asg-glass.json");
    reg.write_snapshot_from_ledger(&path, "ASG Glass", &squeegee, &lineage, &shadow, |_| {
        CapabilityTelemetry::default()
    })
    .unwrap();
    let snap = std::fs::read_to_string(&path).unwrap();
    for needle in [
        "\"project\":\"ASG Glass\"",
        "\"model\":\"Squeegee\"",
        "\"generation\":1",
        "\"id\":\"measure_alert\"",
        "\"kind\":\"ops\"",
        "\"write_flag\":\"ENABLE_MEASURE_ALERT_SMS\"",
        "\"mode\":\"shadow\"",
        "\"armed\":false",
        "\"head\":\"alert\"",
        "\"decided_by\":\"parser OR old 6-head\"",
        "\"metric\":\"turn_roc_auc\"",
        "\"direction\":\"higher_is_better\"",
        "\"lockbox_score\":0.9606",
        "\"baseline\":0.5",
        "\"live_path_baseline\":0.71",
        "\"id\":\"quote_followup\"",
        "\"head\":null",
        "\"decided_by\":\"rule: 48h no reply\"",
        "\"lockbox_score\":null",
        "\"arm_ready\":false",
    ] {
        assert!(snap.contains(needle), "missing {needle} in {snap}");
    }
    // Explicit header form + armed: decided_by becomes the champion.
    reg.write_snapshot(
        &path,
        &SnapshotHeader {
            project_display: "ASG Glass",
            model: &squeegee,
            generation: 7,
        },
        &Armed(true),
        |_| CapabilityTelemetry::default(),
        |_| watt_rl_sdk::CapabilityScores::default(),
    )
    .unwrap();
    let snap = std::fs::read_to_string(&path).unwrap();
    assert!(
        snap.contains("\"decided_by\":\"Squeegee Gen 7\"") && snap.contains("\"mode\":\"live\"")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn registry_writes_the_watt_manifest_events_and_ledger_rows() {
    use watt_rl_sdk::{outcome_pulses, read_ledger_rows_from, wire, ExperimentRecord};
    let reg: CapabilityRegistry<Fam, Armed> = CapabilityRegistry::new()
        .with_capability(MeasureAlert)
        .with_capability(QuoteFollowup);
    let squeegee = ModelId::new("asg-glass", "Squeegee");

    let m = reg.manifest(&squeegee, Some("ASG Glass"), &Armed(true));
    m.validate().unwrap();
    assert_eq!(
        (m.project.as_str(), m.model.as_str()),
        ("asg-glass", "Squeegee")
    );
    let alert = &m.capabilities[0];
    assert!(alert.primary, "first model-backed capability is primary");
    assert_eq!(alert.mode, wire::CapabilityMode::Armed);
    assert_eq!(alert.live_status, Some(wire::LiveStatus::Live));
    let quote = &m.capabilities[1];
    assert!(!quote.primary && quote.head.is_none() && quote.live_status.is_none());
    assert_eq!(quote.decided_by.as_deref(), Some("rule: 48h no reply"));
    assert_eq!(
        wire::CapabilityManifest::from_json(&m.to_json()).unwrap(),
        m
    );

    let views = reg.status_views(&Armed(false), |_| 3);
    let mut obs = wire::LiveObservation::new(None);
    obs.capabilities = outcome_pulses(&views);
    assert_eq!(obs.capabilities.len(), 2);
    assert_eq!(obs.capabilities[0].recent_proposals, 3);
    let mut eval = wire::EvalReport::new(
        "asg-glass",
        "Squeegee",
        "eval-1",
        wire::EvalKind::Lockbox,
        1,
    );
    eval.observed = Some(obs);
    eval.validate().unwrap();

    // Flipping a write flag yields one mode-change event; no flip, no event.
    let flips = reg.mode_changes(&squeegee, &Armed(false), &Armed(true), Some("operator"));
    assert_eq!(
        flips.len(),
        1,
        "only the capability whose armed state changed"
    );
    assert_eq!(flips[0].capability, "measure_alert");
    assert_eq!(flips[0].to_mode, wire::CapabilityMode::Armed);
    assert_eq!(flips[0].to_live_status, Some(wire::LiveStatus::Live));
    flips[0].validate().unwrap();
    assert!(reg
        .mode_changes(&squeegee, &Armed(true), &Armed(true), None)
        .is_empty());

    // Local ledger rows convert losslessly to wire rows and back.
    let dir = tmp("wire_rows");
    let rec = ExperimentRecord::new(
        "asg-glass",
        "Squeegee",
        "measure_alert",
        "gen1",
        watt_rl_sdk::ExperimentVerdict::Promoted,
        "mingru",
        0.9606,
        0.5,
        Some(1.0),
        watt_rl_sdk::MetricDirection::HigherIsBetter,
        "turn_roc_auc",
    )
    .with_lockbox(Some("asg-glass/measure_alert@aaaaaaaa".into()));
    let written = watt_rl_sdk::append_fleet_experiment_to(&dir, &rec).unwrap();
    let rows = read_ledger_rows_from(&dir, "asg-glass");
    assert_eq!(rows.len(), 1);
    rows[0].validate().unwrap();
    assert_eq!(
        ExperimentRecord::from_ledger_row(&rows[0]).unwrap(),
        written
    );
}
