//! Ledger v2: lockbox versions, automatic re-baselines and chain-linked Elo (Harrison).

use std::path::{Path, PathBuf};

use watt_rl_sdk::{
    append_fleet_experiment_to, backfill_rebaseline, compute_intelligence_elo,
    lockbox_hash_records, lockbox_version_id, project_elo_history_from, AutoRetrainConfig,
    CapabilityEval, CapabilitySpec, ChampionStore, EloAnnotationKind, ExperimentRecord,
    ExperimentVerdict, GenerationCandidate, LiveStatus, MetricDirection, ModelId, ProjectModel,
    PromoteOutcome, RebaselineBackfill,
};

const HI: MetricDirection = MetricDirection::HigherIsBetter;
const LOCKBOX_A: u64 = 0xaaaa_aaaa_0000_0001;
const LOCKBOX_B: u64 = 0xbbbb_bbbb_0000_0002;

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("watt_v096_elo_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn e(score: f64) -> f64 {
    compute_intelligence_elo(score, 0.70, Some(1.0), HI)
}

fn spec(name: &str) -> CapabilitySpec {
    CapabilitySpec::new(name, "roc_auc", HI, LiveStatus::Shadow, 0.70).with_ceiling(1.0)
}

fn model(caps: &[&str]) -> ProjectModel {
    ProjectModel::new(
        ModelId::new("p", "Line"),
        caps.iter().map(|c| spec(c)).collect(),
    )
}

struct Rig {
    dir: PathBuf,
    store: ChampionStore,
    cfg: AutoRetrainConfig,
}

impl Rig {
    fn new(tag: &str) -> Self {
        let dir = tmp_dir(tag);
        Self {
            store: ChampionStore::open(dir.join("champ")).unwrap(),
            cfg: AutoRetrainConfig::default_for("p", "repo"),
            dir,
        }
    }

    fn lineage(&self) -> PathBuf {
        self.dir.join("lineage")
    }

    fn gen(
        &self,
        model: &ProjectModel,
        arch: &str,
        evals: &[CapabilityEval],
    ) -> std::io::Result<watt_rl_sdk::GenerationDecision> {
        let lineage = self.lineage();
        self.store.promote_generation(
            &self.cfg,
            &GenerationCandidate {
                model,
                bytes: b"ckpt",
                arch: Some(arch),
                run_id: "run",
                job_id: None,
                evals,
                gate: None,
                lineage_dir: &lineage,
                decision_gates: None,
                ledger_rows: None,
            },
        )
    }
}

fn ev(cap: &str, score: f64, lockbox: u64) -> CapabilityEval {
    CapabilityEval::new(cap, score).with_lockbox_hash(lockbox)
}

fn assert_close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

#[test]
fn lockbox_version_ids_are_content_hashes() {
    let a: [&[u8]; 2] = [b"rec1", b"rec2"];
    let b: [&[u8]; 2] = [b"rec1", b"rec3"];
    let joined: [&[u8]; 1] = [b"rec1rec2"];
    assert_eq!(
        lockbox_hash_records(&a, "14d"),
        lockbox_hash_records(&a, "14d")
    );
    assert_ne!(
        lockbox_hash_records(&a, "14d"),
        lockbox_hash_records(&b, "14d")
    );
    assert_ne!(
        lockbox_hash_records(&a, "14d"),
        lockbox_hash_records(&a, "7d")
    );
    assert_ne!(
        lockbox_hash_records(&a, "14d"),
        lockbox_hash_records(&joined, "14d")
    );
    let id = lockbox_version_id("asg-glass", "measure_alert", 0x1234_5678_9abc_def0);
    assert_eq!(id, "asg-glass/measure_alert@12345678");
}

#[test]
fn harder_lockbox_causes_no_fake_dip() {
    let rig = Rig::new("harder");
    let m = model(&["alert"]);
    rig.gen(&m, "mingru", &[ev("alert", 0.80, LOCKBOX_A)])
        .unwrap();

    // New, harder lockbox: the incumbent re-scores 0.80 -> 0.70; the candidate gets 0.74.
    let d = rig
        .gen(
            &m,
            "mingru",
            &[ev("alert", 0.74, LOCKBOX_B).with_incumbent(0.70)],
        )
        .unwrap();
    assert_eq!(d.outcome, PromoteOutcome::Promoted { generation: 2 });

    let h = project_elo_history_from(&rig.lineage(), "p", "Line");
    assert_eq!(h.points.len(), 2);
    assert_close(h.points[0].elo, e(0.80));
    assert_close(h.points[1].elo, e(0.80) + e(0.74) - e(0.70));
    assert!(
        h.points[1].elo > h.points[0].elo,
        "raw 0.74 < 0.80 must not dip"
    );
    assert_close(d.project_elo, h.points[1].elo);

    // Rebaseline row written automatically; row carries the SDK-computed lockbox id.
    let ledger = std::fs::read_to_string(rig.lineage().join("p.jsonl")).unwrap();
    let rb: Vec<_> = ledger
        .lines()
        .filter(|l| l.contains("\"kind\":\"rebaseline\""))
        .collect();
    assert_eq!(rb.len(), 1);
    assert!(
        rb[0].contains("\"new_lockbox\":\"p/alert@bbbbbbbb\""),
        "{}",
        rb[0]
    );
    assert!(rb[0].contains("\"incumbent_score_new\":0.7"));
    assert_eq!(d.records[0].lockbox.as_deref(), Some("p/alert@bbbbbbbb"));
    assert!(h
        .annotations
        .iter()
        .any(|a| a.kind == EloAnnotationKind::LockboxUpgraded
            && a.linked == Some(true)
            && a.new_lockbox.as_deref() == Some("p/alert@bbbbbbbb")));
    assert_eq!(
        h.chain("alert").unwrap().lockbox.as_deref(),
        Some("p/alert@bbbbbbbb")
    );

    // A re-scored eval on the same lockbox writes no further rebaseline.
    rig.gen(
        &m,
        "mingru",
        &[ev("alert", 0.73, LOCKBOX_B).with_incumbent(0.74)],
    )
    .unwrap();
    let ledger = std::fs::read_to_string(rig.lineage().join("p.jsonl")).unwrap();
    assert_eq!(ledger.matches("\"kind\":\"rebaseline\"").count(), 1);
}

#[test]
fn easier_lockbox_causes_no_fake_jump() {
    let rig = Rig::new("easier");
    let m = model(&["alert"]);
    rig.gen(&m, "mingru", &[ev("alert", 0.80, LOCKBOX_A)])
        .unwrap();
    rig.gen(
        &m,
        "mingru",
        &[ev("alert", 0.91, LOCKBOX_B).with_incumbent(0.90)],
    )
    .unwrap();
    let h = project_elo_history_from(&rig.lineage(), "p", "Line");
    let chained = e(0.80) + e(0.91) - e(0.90);
    assert_close(h.points[1].elo, chained);
    assert!(e(0.91) - chained > 100.0, "an unchained line would jump");
}

#[test]
fn lockbox_change_without_rescored_incumbent_is_refused() {
    let rig = Rig::new("norescore");
    let m = model(&["alert"]);
    rig.gen(&m, "mingru", &[ev("alert", 0.80, LOCKBOX_A)])
        .unwrap();
    let err = rig
        .gen(&m, "mingru", &[ev("alert", 0.85, LOCKBOX_B)])
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    assert!(err.to_string().contains("re-score the incumbent"), "{err}");
}

#[test]
fn capability_added_mid_history_enters_at_the_project_level() {
    let rig = Rig::new("added");
    let one = model(&["alert"]);
    rig.gen(&one, "mingru", &[ev("alert", 0.80, LOCKBOX_A)])
        .unwrap();
    rig.gen(&one, "mingru", &[ev("alert", 0.84, LOCKBOX_A)])
        .unwrap();
    let level = e(0.80) + e(0.84) - e(0.80);

    // Gen 3 adds `revenue` with a low raw score: the line does not drop.
    let two = model(&["alert", "revenue"]);
    rig.gen(
        &two,
        "mingru",
        &[ev("alert", 0.85, LOCKBOX_A), ev("revenue", 0.71, LOCKBOX_A)],
    )
    .unwrap();
    let h = project_elo_history_from(&rig.lineage(), "p", "Line");
    assert_close(h.chain("revenue").unwrap().chained_elo, level);
    assert!(h.points[2].elo > h.points[1].elo);
    assert!(h
        .annotations
        .iter()
        .any(|a| a.kind == EloAnnotationKind::CapabilityAdded
            && a.capability.as_deref() == Some("revenue")
            && a.entry_elo.is_some_and(|e| (e - level).abs() < 1e-9)));

    // Gen 4: only revenue improves; the line moves because it improved.
    let two = two.with_primary("revenue");
    rig.gen(
        &two,
        "mingru",
        &[ev("alert", 0.85, LOCKBOX_A), ev("revenue", 0.75, LOCKBOX_A)],
    )
    .unwrap();
    let h = project_elo_history_from(&rig.lineage(), "p", "Line");
    assert_close(
        h.chain("revenue").unwrap().chained_elo,
        level + e(0.75) - e(0.71),
    );
    assert!(h.points[3].elo > h.points[2].elo);
}

#[test]
fn arch_change_keeps_the_same_line() {
    let rig = Rig::new("arch");
    let m = model(&["alert"]);
    rig.gen(&m, "mingru", &[ev("alert", 0.80, LOCKBOX_A)])
        .unwrap();
    let d = rig
        .gen(&m, "deltanet", &[ev("alert", 0.82, LOCKBOX_A)])
        .unwrap();
    assert_eq!(d.display_name, "Line Gen 2");
    let h = project_elo_history_from(&rig.lineage(), "p", "Line");
    assert_eq!(h.points.len(), 2);
    assert_close(h.points[1].elo, e(0.82));
    assert_eq!(h.points[1].arch, "deltanet");
    assert!(h
        .annotations
        .iter()
        .any(|a| a.kind == EloAnnotationKind::ArchChanged
            && a.from.as_deref() == Some("mingru")
            && a.to.as_deref() == Some("deltanet")));
    let json = h.to_json();
    assert!(json.contains("\"kind\":\"arch_changed\""), "{json}");
    assert!(json.contains("\"display_name\":\"Line Gen 2\""), "{json}");
}

fn legacy(dir: &Path, gen: u64, seq: u64, score: f64, arch: &str) {
    let rec = ExperimentRecord::new(
        "asg-glass",
        "unified-4head",
        "4head_mean_f2",
        format!("gen{gen}"),
        ExperimentVerdict::Promoted,
        arch,
        score,
        0.3955,
        Some(1.0),
        HI,
        "14d_lockbox_4head_mean_f2",
    )
    .with_generation(gen)
    .with_experiment_seq(seq);
    append_fleet_experiment_to(dir, &rec).unwrap();
}

#[test]
fn backfilled_rebaseline_chains_asg_gen6_to_gen7() {
    let dir = tmp_dir("backfill");
    legacy(&dir, 6, 8, 0.649, "mingru-h384-l2");
    legacy(&dir, 7, 40, 0.6459, "mingru-h384-l2-loops2-dt-ppo-obs204");
    let elo = |s: f64| compute_intelligence_elo(s, 0.3955, Some(1.0), HI);

    let before = project_elo_history_from(&dir, "asg-glass", "unified-4head");
    // A promotion never lowers the chain (#26): no fake dip even before the backfill.
    assert!(
        before.points[1].elo >= before.points[0].elo,
        "no dip before backfill"
    );

    let b = RebaselineBackfill {
        project: "asg-glass",
        model: "unified-4head",
        capability: "4head_mean_f2",
        first_generation_on_new: 7,
        old_lockbox: "asg-glass/4head_mean_f2@v5b",
        new_lockbox: "asg-glass/4head_mean_f2@v5c",
        incumbent_score_new: 0.6363,
        notes: "gen6 re-scored on the v5c lockbox",
    };
    let row = backfill_rebaseline(&dir, &b).unwrap().expect("written");
    assert_eq!(row.applies_before_seq, Some(40));
    assert_eq!(row.incumbent_generation, 6);
    assert!(
        backfill_rebaseline(&dir, &b).unwrap().is_none(),
        "idempotent"
    );

    let after = project_elo_history_from(&dir, "asg-glass", "unified-4head");
    assert_close(after.points[0].elo, before.points[0].elo);
    assert_close(after.points[1].elo, elo(0.649) + elo(0.6459) - elo(0.6363));
    assert!(after.points[1].elo > after.points[0].elo);
    let upgrade = after
        .annotations
        .iter()
        .find(|a| a.kind == EloAnnotationKind::LockboxUpgraded && a.linked == Some(true))
        .expect("lockbox annotation");
    assert_eq!(
        upgrade.ts_ms, after.points[1].ts_ms,
        "placed at gen 7, not at write time"
    );
}

#[test]
fn pruned_spool_decides_from_watt_rows_never_from_a_partial_local_file() {
    let rig = Rig::new("pruned");
    let m = model(&["alert"]);
    rig.gen(&m, "mingru", &[ev("alert", 0.80, LOCKBOX_A)])
        .unwrap();
    // Simulate a flush: Watt now holds the rows; the local spool is pruned.
    let watt_rows = watt_rl_sdk::read_ledger_rows_from(&rig.lineage(), "p");
    std::fs::write(rig.lineage().join("p.jsonl"), b"").unwrap();
    std::fs::write(watt_rl_sdk::ledger_pruned_marker(&rig.lineage(), "p"), b"").unwrap();

    // Without Watt's rows the decision is refused (the local file no longer has the incumbent).
    let err = rig
        .gen(&m, "mingru", &[ev("alert", 0.79, LOCKBOX_A)])
        .unwrap_err();
    assert!(err.to_string().contains("ledger_rows"), "{err}");

    // With them, the incumbent (0.80) is known: 0.79 is rejected, generation stays 1.
    let lineage = rig.lineage();
    let evals = [ev("alert", 0.79, LOCKBOX_A)];
    let d = rig
        .store
        .promote_generation(
            &rig.cfg,
            &GenerationCandidate {
                model: &m,
                bytes: b"ckpt",
                arch: Some("mingru"),
                run_id: "run2",
                job_id: None,
                evals: &evals,
                gate: None,
                lineage_dir: &lineage,
                decision_gates: None,
                ledger_rows: Some(&watt_rows),
            },
        )
        .unwrap();
    assert_eq!(d.outcome, PromoteOutcome::RejectedDidNotBeatChampion);
    assert_eq!(d.generation, 1);
    assert_eq!(
        d.records[0].experiment_seq, 2,
        "seq continues from Watt's rows"
    );
}
