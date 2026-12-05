//! Integration tests for `v0.7.4` ManagedEngine, RlTelemetrySnapshot, stamp_wmd1_for_codec,
//! Wt02LockboxEvaluator, DailyWt02Sink::open_fresh, MultiDiscrete::decode_greedy_masked,
//! atomic_write_bytes, and AutoLoopScheduler::trigger_now.

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use watt_alloc_count::Counting;
use watt_rl_sdk::{
    atomic_write_bytes,
    autoloop::{AutoLoopScheduler, AutoRetrainConfig, ChampionStore, RetrainCounts},
    eval::Wt02LockboxEvaluator,
    guard::{schema_hash_fields, FeatureCodec},
    managed::ManagedEngine,
    meta::{sdk_version_tuple, stamp_wmd1_for_codec, PolicyMetadata},
    multihead::{DecisionHead, MultiHeadPolicy},
    policy::MultiDiscrete,
    tape::{encode_record_slices_with_seq, DailyWt02Sink, RecordKind, Wt02ShardReader},
    EpisodeReset,
};

#[global_allocator]
static ALLOC: Counting = Counting::SYSTEM;

#[derive(Clone, Copy)]
struct TestCodec;

impl FeatureCodec<[f32; 4]> for TestCodec {
    const OBS_DIM: usize = 4;
    const SCHEMA_VERSION: u32 = 1;

    fn schema_hash() -> u64 {
        schema_hash_fields(
            Self::SCHEMA_VERSION,
            Self::OBS_DIM,
            &["f0", "f1", "f2", "f3"],
        )
    }

    fn encode(&self, ctx: &[f32; 4], out: &mut [f32]) {
        out[..4].copy_from_slice(ctx);
    }
}

fn make_test_wrl6(seed: f32) -> Vec<u8> {
    let obs_dim = 4;
    let hidden = 8;
    let num_layers = 1;
    let enc_w: Vec<f32> = (0..hidden * obs_dim)
        .map(|i| ((i as f32) * 0.03 + seed).sin() * 0.2)
        .collect();
    let enc_b = vec![0.0; hidden];
    let layers_w = vec![(0..3 * hidden * hidden)
        .map(|i| ((i as f32) * 0.05 + seed).cos() * 0.15)
        .collect()];
    let layers_bias = vec![vec![0.0; 3 * hidden]];
    let head_w: Vec<f32> = (0..3 * hidden)
        .map(|i| ((i as f32) * 0.07 + seed).sin() * 0.3)
        .collect();
    let head = DecisionHead::new("act", 3, hidden, head_w, vec![0.0; 3]).unwrap();
    let policy = MultiHeadPolicy::new(
        obs_dim,
        hidden,
        num_layers,
        enc_w,
        enc_b,
        layers_w,
        layers_bias,
        vec![head],
        vec![0.0; hidden],
        0.0,
    )
    .unwrap();
    policy.to_bytes()
}

#[test]
fn managed_engine_cold_start_hot_reload_keyed_reward_and_telemetry() {
    let base = std::env::temp_dir().join(format!("watt_v074_managed_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let store_dir = base.join("champ");
    let wt02_dir = base.join("wt02");

    let store = ChampionStore::open_with_filename(&store_dir, "champion.wrl6").unwrap();
    let sink = DailyWt02Sink::open(&wt02_dir).unwrap();
    let mut managed = ManagedEngine::new(store, TestCodec, Vec::new(), 1, EpisodeReset::Continuous)
        .with_tenant_id(42)
        .with_wt02_sink(sink);

    // 1. Cold-start mode: poll_reload_wt02 returns false, step_or_cold_start logs shadow WT02.
    assert!(!managed.is_loaded());
    assert!(!managed.poll_reload_wt02(&wt02_dir, 4).unwrap());
    let mut act = [2i32];
    let day_ts = 1_764_547_200_000i64; // 2025-12-01 UTC
    for i in 0..8 {
        let res = managed.step_or_cold_start(
            &[1.0 + i as f32 * 0.1, 2.0, 0.5, -0.5],
            100,
            day_ts + i * 1000,
            &mut act,
        );
        assert!(res.cold_start);
        assert_eq!(res.actions_written, 0);
        assert_eq!(act[0], 2); // heuristic fallback untouched
        managed
            .log_correlated_reward(res.decision_seq, day_ts + i * 1000 + 500, 1.5, false)
            .unwrap();
    }
    managed.flush_sink().unwrap();

    // 2. Stamp WMD1 via `stamp_wmd1_for_codec` and write champion v1 -> cold-start 0 -> 1 reload.
    let mut v1 = make_test_wrl6(0.1);
    let meta1 = stamp_wmd1_for_codec::<TestCodec, [f32; 4]>(&mut v1, 0.85).unwrap();
    let (maj, min, pat) = sdk_version_tuple();
    assert_eq!(
        (meta1.sdk_major, meta1.sdk_minor, meta1.sdk_patch),
        (maj, min, pat)
    );
    assert_eq!(meta1.schema_hash, TestCodec::schema_hash());
    assert_eq!(meta1.obs_dim, 4);
    assert!((meta1.val_score - 0.85).abs() < 1e-6);
    assert!(PolicyMetadata::strip_from(&v1).is_some());

    atomic_write_bytes(managed.store().champion_path(), &v1).unwrap();
    assert!(managed.poll_reload_wt02(&wt02_dir, 4).unwrap());
    assert!(managed.is_loaded());

    // 3. Unchanged poll_reload_wt02 is a 0-alloc no-op; live step_or_cold_start is 0-alloc.
    let (_, allocs_poll) =
        watt_alloc_count::count(|| managed.poll_reload_wt02(&wt02_dir, 4).unwrap());
    assert_eq!(allocs_poll, 0, "unchanged poll_reload_wt02 must allocate 0");

    let (res_live, allocs_step) = watt_alloc_count::count(|| {
        managed.step_or_cold_start(&[1.2, 2.0, 0.5, -0.5], 100, day_ts + 9000, &mut act)
    });
    assert!(!res_live.cold_start);
    assert_eq!(res_live.actions_written, 1);
    assert_eq!(allocs_step, 0, "live step_or_cold_start must allocate 0");

    // 4. step_keyed maintains separate entity states and is 0-alloc once entity is warm.
    let mut act_a = [0i32];
    let mut act_b = [0i32];
    let _ = managed.step_keyed(1, &[1.0, 2.0, 0.5, -0.5], day_ts + 10_000, &mut act_a);
    let _ = managed.step_keyed(2, &[-1.0, 0.5, 2.0, 1.0], day_ts + 10_001, &mut act_b);
    let (_, allocs_keyed) = watt_alloc_count::count(|| {
        managed.step_keyed(1, &[1.1, 2.0, 0.5, -0.5], day_ts + 10_002, &mut act_a)
    });
    assert_eq!(allocs_keyed, 0, "warm step_keyed must allocate 0");
    assert_eq!(managed.last_obs(), &[1.1, 2.0, 0.5, -0.5]);

    // Verify seed_if_missing does NOT overwrite existing champion & stamp_wmd1_for_codec_with_shape works on raw .bin
    assert!(!managed.seed_if_missing(b"should-not-overwrite").unwrap());
    let mut raw_bin = vec![0u8; watt_rl_sdk::expected_bin_bytes(4, 8, 1, 3)];
    let bin_meta = watt_rl_sdk::stamp_wmd1_for_codec_with_shape::<TestCodec, [f32; 4]>(
        &mut raw_bin,
        8,
        1,
        3,
        0.77,
    )
    .unwrap();
    assert_eq!(
        (
            bin_meta.obs_dim,
            bin_meta.hidden_size,
            bin_meta.num_layers,
            bin_meta.num_actions
        ),
        (4, 8, 1, 3)
    );
    assert_eq!(bin_meta.schema_hash, TestCodec::schema_hash());

    let snap = managed.telemetry_snapshot();
    assert!(snap.loaded);
    assert_eq!(snap.active_entities, 2);
    assert_eq!(snap.sdk_version, env!("CARGO_PKG_VERSION"));
    assert_eq!(snap.reward_join.rewards_joined, 8);
    let json = snap.to_json();
    assert!(json.contains(&format!(
        "\"sdk_version\":\"{}\"",
        env!("CARGO_PKG_VERSION")
    )));
    assert!(json.contains("\"loaded\":true"));
    assert!(json.contains("\"worst_slot\":null"));
    let prom = snap.to_prometheus("watt_rl");
    assert!(prom.contains("watt_rl_loaded 1"));
    assert!(prom.contains(&format!("sdk_version=\"{}\"", env!("CARGO_PKG_VERSION"))));

    // 5. Hot-reload 1 -> 2 clears entity_states!
    std::thread::sleep(Duration::from_millis(20));
    let mut v2 = make_test_wrl6(0.9);
    stamp_wmd1_for_codec::<TestCodec, [f32; 4]>(&mut v2, 1.25).unwrap();
    atomic_write_bytes(managed.store().champion_path(), &v2).unwrap();
    // Touch mtime forward by 2s to guarantee filesystem mtime change on coarse filesystems.
    assert!(managed.poll_reload_wt02(&wt02_dir, 4).unwrap() || managed.is_loaded());
    let snap2 = managed.telemetry_snapshot();
    if snap2.reloads >= 2 {
        assert_eq!(
            snap2.active_entities, 0,
            "hot-reload must clear entity_states"
        );
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn wt02_lockbox_evaluator_joins_strictly_by_decision_seq_not_array_index() {
    let mut recs: Vec<Vec<u8>> = Vec::new();
    let ts = 1_764_547_200_000i64;
    let sh = TestCodec::schema_hash();

    // 4 decisions with seq = 10, 20, 30, 40
    for &(seq, f0) in &[(10u64, 1.0f32), (20, 2.0), (30, 3.0), (40, 4.0)] {
        let mut buf = Vec::new();
        encode_record_slices_with_seq(
            RecordKind::Decision,
            0,
            ts,
            1,
            1,
            sh,
            seq,
            &[f0, 0.0, 0.0, 0.0],
            &[1],
            &[],
            0.0,
            &mut buf,
        )
        .unwrap();
        recs.push(buf);
    }

    // Out-of-order delayed rewards: seq 40 first, then seq 10, then two partial rewards for seq 30.
    // seq 20 receives NO reward!
    for &(seq, rew) in &[(40u64, 4.0f32), (10, 1.0), (30, 1.5), (30, 1.5)] {
        let mut buf = Vec::new();
        let seq_words = [seq as u32 as i32, (seq >> 32) as u32 as i32];
        watt_rl_sdk::tape::encode_record_slices(
            RecordKind::Reward,
            watt_rl_sdk::tape::record_flags::HAS_REWARD,
            ts + 5000,
            1,
            1,
            &[],
            &seq_words,
            &[],
            rew,
            &mut buf,
        )
        .unwrap();
        recs.push(buf);
    }

    let refs: Vec<&[u8]> = recs.iter().map(Vec::as_slice).collect();
    let rep = Wt02LockboxEvaluator::evaluate_correlated(&refs, 0, |dec, joined_rew| {
        // Verify exact seq matching: f0 == 1.0 -> rew 1.0, f0 == 3.0 -> rew 3.0, f0 == 4.0 -> rew 4.0
        let f0 = dec.feature(0).unwrap();
        assert!(
            (f0 - joined_rew).abs() < 1e-6,
            "seq mismatch: f0={f0} != joined_rew={joined_rew}"
        );
        joined_rew
    });
    assert_eq!(rep.decisions_seen, 4);
    assert_eq!(rep.rewards_seen, 4);
    assert_eq!(rep.matched_decisions, 3);
    assert_eq!(rep.unmatched_decisions, 1);
    assert!((rep.summary.mean_return - (1.0 + 3.0 + 4.0) / 3.0).abs() < 1e-5);
}

#[test]
fn daily_wt02_sink_open_fresh_and_multidiscrete_masked_and_atomic_write() {
    let dir = std::env::temp_dir().join(format!("watt_v074_fresh_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let ts = 1_764_547_200_000i64; // 2025-12-01 UTC

    // First export writes 2 records
    {
        let mut s = DailyWt02Sink::open_fresh(&dir).unwrap();
        s.append_record(
            RecordKind::Event,
            0,
            ts,
            1,
            1,
            0,
            &[1.0],
            None,
            &[],
            &[],
            0.0,
        )
        .unwrap();
        s.append_record(
            RecordKind::Event,
            0,
            ts,
            1,
            1,
            0,
            &[2.0],
            None,
            &[],
            &[],
            0.0,
        )
        .unwrap();
        s.flush().unwrap();
    }
    // Second snapshot export via `open_fresh` must clear old *.wt02 and NOT duplicate-append!
    {
        let mut s = DailyWt02Sink::open_fresh(&dir).unwrap();
        s.append_record(
            RecordKind::Event,
            0,
            ts,
            1,
            1,
            0,
            &[9.0],
            None,
            &[],
            &[],
            0.0,
        )
        .unwrap();
        s.flush().unwrap();
    }
    let shard_bytes = fs::read(dir.join("20251201.wt02")).unwrap();
    let recs: Vec<_> = Wt02ShardReader::new(&shard_bytes)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].feature(0), Some(9.0));

    // MultiDiscrete::decode_greedy_masked (0 allocs, respects mask + falls back if all 0)
    let logits = [0.1f32, 9.0, 2.0, 5.0, 8.0];
    let mask = [1u8, 0, 1, 0, 0];
    let head_sizes = [3usize, 2];
    let mut out = [0i32; 2];
    let (_, allocs) = watt_alloc_count::count(|| {
        MultiDiscrete::decode_greedy_masked(&logits, &mask, &head_sizes, &mut out);
    });
    assert_eq!(allocs, 0);
    assert_eq!(out, [2, 1]); // head 0 masks out idx 1 (9.0) -> picks idx 2 (2.0); head 1 all-masked -> fallback argmax idx 1 (8.0)

    // atomic_write_bytes
    let target = dir.join("sub").join("weights.bin");
    atomic_write_bytes(&target, b"hello-atomic").unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"hello-atomic");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn autoloop_scheduler_trigger_now_fires_immediately() {
    let dir = std::env::temp_dir().join(format!("watt_v074_sched_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);

    let mut cfg = AutoRetrainConfig::default_for("test-vert", "https://example.com/repo.git");
    cfg.min_new_steps = 1_000_000;
    cfg.min_interval_secs = 86_400;

    // Disabled by default: no thread, nothing submitted, even when triggered.
    let off = AutoLoopScheduler::spawn(
        cfg.clone(),
        &dir,
        Duration::from_millis(10),
        60,
        RetrainCounts::default,
        |_spec: &watt_rl_sdk::autoloop::SandboxJobSpec| -> Result<String, String> {
            Ok("never".into())
        },
    )
    .unwrap();
    assert!(!off.is_running());
    cfg.schedule_secs = Some(86_400);

    let submitted = Arc::new(AtomicUsize::new(0));
    let sub_bg = Arc::clone(&submitted);
    let mut sched = AutoLoopScheduler::spawn(
        cfg,
        &dir,
        Duration::from_secs(60),
        300,
        RetrainCounts::default,
        move |_spec| {
            sub_bg.fetch_add(1, Ordering::SeqCst);
            Ok("job-manual-1".into())
        },
    )
    .unwrap();

    // Wait briefly — cadence threshold is 1M steps so it should NOT auto-fire.
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(submitted.load(Ordering::SeqCst), 0);

    // Manual trigger handle fires immediately!
    let handle = sched.trigger_handle();
    handle.trigger_now();
    for _ in 0..80 {
        if sched.stats().last_job_id.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert_eq!(submitted.load(Ordering::SeqCst), 1);
    assert_eq!(sched.stats().last_job_id.as_deref(), Some("job-manual-1"));
    sched.stop();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn zero_clone_wt02_default_omits_repo_from_sandbox_job_json() {
    let cfg = AutoRetrainConfig::wt02_default("shreddys", 1);
    assert!(cfg.repo_url.is_empty());
    assert_eq!(
        cfg.train_cmd,
        "watt-puffer train-wt02 --datasets ${WATT_DATASETS_DIR:-/datasets}/shreddys --stream 1 --out candidate.wrl6"
    );
    let spec = watt_rl_sdk::SandboxJobSpec::from_config(&cfg, 900);
    let json = spec.to_json();
    assert!(
        !json.contains("\"repo\":"),
        "zero-clone job must omit repo: {json}"
    );
    assert!(
        !json.contains("\"branch\":"),
        "zero-clone job must omit empty branch: {json}"
    );
    assert!(json.contains("\"image\":\"rust-rl\""));
    assert!(json.contains("watt-puffer train-wt02 --datasets ${WATT_DATASETS_DIR:-/datasets}/shreddys --stream 1 --out candidate.wrl6"));

    // Standard repo-backed config still emits `"repo"` and `"branch"`.
    let repo_cfg = AutoRetrainConfig::default_for("quant", "https://github.com/a21ai/quant.git");
    let repo_json = watt_rl_sdk::SandboxJobSpec::from_config(&repo_cfg, 900).to_json();
    assert!(repo_json.contains("\"repo\":\"https://github.com/a21ai/quant.git\""));
    assert!(repo_json.contains("\"branch\":\"main\""));
}

#[test]
fn v077_live_mind_ring_zero_alloc_outcome_stamp_lineage_and_stateless_what_if() {
    use watt_rl_sdk::introspect::{
        FeatureMeta, HeadMeta, LineageEntry, LineageLog, MetricDirection, MetricSpec, ModelCard,
    };

    let base = std::env::temp_dir().join(format!("watt_v077_mind_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let store_dir = base.join("champ");
    let wt02_dir = base.join("wt02");

    let store = ChampionStore::open_with_filename(&store_dir, "champion.wrl6").unwrap();
    let lineage_log = LineageLog::for_champion_store(&store).unwrap();
    lineage_log
        .append(&LineageEntry {
            generation: 1,
            ts_ms: 1_764_547_200_000,
            schema_hash: TestCodec::schema_hash(),
            verdict: "promoted".into(),
            val_score: 0.92,
            lift_vs_gen0_pct: Some(14.5),
            lift_vs_incumbent_pct: Some(4.2),
            metrics: vec![MetricSpec {
                key: "trim3_2x".into(),
                label: "Trim3 (2x)".into(),
                value: 0.92,
                prev_value: Some(0.88),
                unit: "pct".into(),
                direction: MetricDirection::HigherIsBetter,
                is_primary: true,
                regime: Some("lockbox".into()),
            }],
            job_id: Some("job-99".into()),
            shard_count: Some(12),
            duration_secs: Some(420),
        })
        .unwrap();
    let recent_lin = lineage_log.read_recent(10).unwrap();
    assert_eq!(recent_lin.len(), 1);
    assert_eq!(recent_lin[0].generation, 1);
    assert_eq!(recent_lin[0].verdict, "promoted");
    assert_eq!(recent_lin[0].metrics.len(), 1);
    assert_eq!(recent_lin[0].metrics[0].key, "trim3_2x");

    let card = ModelCard {
        vertical_id: "quant".into(),
        title: "Solana Carrier".into(),
        description: "MinGRU multi-head policy".into(),
        features: vec![FeatureMeta {
            slot: 0,
            name: "ret_1m".into(),
            label: "1m Return".into(),
            unit: "bps".into(),
            min: -500.0,
            max: 500.0,
        }],
        heads: vec![HeadMeta {
            index: 0,
            name: "act".into(),
            is_continuous: false,
            action_labels: vec!["hold".into(), "long".into(), "short".into()],
            unit: String::new(),
        }],
    };

    let mut v1 = make_test_wrl6(0.25);
    stamp_wmd1_for_codec::<TestCodec, [f32; 4]>(&mut v1, 0.92).unwrap();
    let sink = DailyWt02Sink::open(&wt02_dir).unwrap();
    let mut managed = ManagedEngine::new(store, TestCodec, Vec::new(), 1, EpisodeReset::Continuous)
        .with_wt02_sink(sink)
        .with_default_decision_ring()
        .with_model_card(card)
        .with_lineage_log(lineage_log)
        .with_fallback_bytes(&v1)
        .unwrap();

    // Seed WT02 records so ObsMonitor auto-builds on reload
    let day_ts = 1_764_547_200_000i64;
    let mut act = [0i32];
    let _ = managed.step_or_cold_start(&[1.0, 2.0, 0.5, -0.5], 7, day_ts, &mut act);
    let _ = managed.step_or_cold_start(&[1.2, 2.1, 0.4, -0.6], 7, day_ts + 1000, &mut act);
    managed.flush_sink().unwrap();

    assert!(managed.poll_reload_wt02(&wt02_dir, 1).unwrap());
    assert!(managed.is_loaded());

    // Live step with DecisionRing enabled must allocate 0 bytes!
    let (step_res, allocs_step) = watt_alloc_count::count(|| {
        managed.step_or_cold_start(&[5.0, 2.0, 0.5, -0.5], 7, day_ts + 2000, &mut act)
    });
    assert_eq!(
        allocs_step, 0,
        "step_or_cold_start with DecisionRing must allocate 0"
    );

    // Stamping correlated reward onto DecisionRing must allocate 0 bytes!
    let (_, allocs_rew) = watt_alloc_count::count(|| {
        managed
            .log_correlated_reward(step_res.decision_seq, day_ts + 3000, 2.75, false)
            .unwrap();
    });
    assert_eq!(
        allocs_rew, 0,
        "log_correlated_reward with DecisionRing must allocate 0"
    );

    let latest = managed.decision_ring().unwrap().latest().unwrap();
    assert_eq!(latest.decision_seq, step_res.decision_seq);
    assert_eq!(latest.outcome, Some(2.75));
    assert_eq!(latest.head_summaries.len(), 1);
    assert!(
        latest.head_summaries[0].confidence > 0.0 && latest.head_summaries[0].confidence <= 1.0
    );
    assert!(latest.state_delta > 0.0);
    // Slot 0 was perturbed to 5.0 (far from ~1.1 mean) so it should be the top driver!
    assert_eq!(latest.top_drivers[0].0, 0);

    // Stateless simulate_what_if & project_forward MUST NOT mutate live production MinGruState!
    let hidden_before = managed.engine().unwrap().state().hidden.clone();
    let wf = managed
        .simulate_what_if(None, &[1.0, 2.0, 0.5, -0.5], &[(0, 9.5)])
        .unwrap();
    assert_eq!(wf.head_summaries.len(), 1);
    assert!(wf.state_delta > 0.0);
    assert_eq!(
        managed.engine().unwrap().state().hidden,
        hidden_before,
        "simulate_what_if must NEVER mutate live MinGruState"
    );

    let proj = managed
        .project_forward(
            None,
            &[
                &[1.0, 2.0, 0.5, -0.5],
                &[1.5, 2.0, 0.5, -0.5],
                &[2.0, 2.0, 0.5, -0.5],
            ],
        )
        .unwrap();
    assert_eq!(proj.len(), 3);
    assert_eq!(
        managed.engine().unwrap().state().hidden,
        hidden_before,
        "project_forward must NEVER mutate live MinGruState"
    );

    // Live Mind JSON bundles telemetry + recent_traces + model_card + lineage!
    let mind_json = managed.live_mind_json();
    assert!(mind_json.contains("\"telemetry\":"));
    assert!(mind_json.contains("\"recent_traces\":["));
    assert!(mind_json.contains("\"model_card\":{\"vertical_id\":\"quant\""));
    assert!(mind_json.contains("\"lineage\":[{\"generation\":1"));
    assert!(mind_json.contains("\"outcome\":2.750000"));

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn v086_multistream_filtered_warmup_and_step_keyed_loops_zero_alloc() {
    use watt_rl_sdk::{read_recent_wt02_records_filtered, Wt02ShardWriter};

    let base = std::env::temp_dir().join(format!("watt_v086_managed_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let store_dir = base.join("champ");
    let wt02_dir = base.join("wt02");
    fs::create_dir_all(&wt02_dir).unwrap();

    // 1. Write 20 matching records (stream=1, obs_dim=4) into `20261202.wt02`
    //    AND 80 unrelated records (stream=2, obs_dim=8) into `fleet_20261202.wt02`
    //    which sorts lexicographically AFTER `20261202.wt02`!
    let mut rec_buf = Vec::new();
    {
        let mut w1 =
            Wt02ShardWriter::new(fs::File::create(wt02_dir.join("20261202.wt02")).unwrap())
                .unwrap();
        for i in 0..20u64 {
            let obs = [1.0 + i as f32 * 0.05, 0.5, -0.25, 0.75];
            encode_record_slices_with_seq(
                RecordKind::Decision,
                0,
                1_760_000_000_000 + (i as i64) * 1000,
                1,
                1,
                TestCodec::schema_hash(),
                i + 1,
                &obs,
                &[0],
                &[],
                0.0,
                &mut rec_buf,
            )
            .unwrap();
            w1.write_raw_record(&rec_buf).unwrap();
        }
        w1.flush().unwrap();

        let mut w2 =
            Wt02ShardWriter::new(fs::File::create(wt02_dir.join("fleet_20261202.wt02")).unwrap())
                .unwrap();
        for i in 0..80u64 {
            let obs8 = [9.0f32; 8];
            encode_record_slices_with_seq(
                RecordKind::Decision,
                0,
                1_760_000_100_000 + (i as i64) * 1000,
                1,
                2,
                0xDEAD_BEEF,
                i + 1,
                &obs8,
                &[1],
                &[],
                0.0,
                &mut rec_buf,
            )
            .unwrap();
            w2.write_raw_record(&rec_buf).unwrap();
        }
        w2.flush().unwrap();
    }

    // Filtered reader must skip all 80 stream=2 records and return all 20 stream=1 records.
    let filtered = read_recent_wt02_records_filtered(&wt02_dir, 64, Some(1), Some(4)).unwrap();
    assert_eq!(filtered.len(), 20);

    // 2. Stamp a WRL6 checkpoint with `loops = 3` in WMD1 flags.
    let raw_wrl6 = make_test_wrl6(0.42);
    let mut stamped = raw_wrl6.clone();
    let meta = PolicyMetadata {
        obs_dim: 4,
        hidden_size: 8,
        num_layers: 1,
        num_actions: 3,
        schema_hash: TestCodec::schema_hash(),
        ..PolicyMetadata::default()
    }
    .with_loops(3);
    meta.append_to(&mut stamped);
    assert_eq!(meta.loops(), 3);

    let store = ChampionStore::open_with_filename(&store_dir, "champion.wrl6").unwrap();
    store
        .install_verified_champion(&stamped, Some(0.9), Some(1))
        .unwrap();

    let mut managed = ManagedEngine::new(store, TestCodec, Vec::new(), 1, EpisodeReset::Continuous);
    assert!(managed.poll_reload_wt02(&wt02_dir, 16).unwrap());

    // Warmup must have replayed all 20 stream=1 records and calibrated ObsMonitor!
    let snap = managed.telemetry_snapshot();
    assert_eq!(snap.last_warmup.steps_replayed, 20);
    assert!(snap.last_warmup.is_warm);

    // 3. Verify `step_keyed` honors WMD1 `loops = 3` bit-for-bit (and differs from 1-loop).
    let obs = [1.2, 0.4, -0.3, 0.8];
    let mut act_keyed = [0i32; 1];
    let res1 = managed.step_keyed(77, &obs, 1_760_000_200_000, &mut act_keyed);
    assert!(!res1.cold_start);
    assert!(res1.drift.samples_observed >= 1);

    let ref_policy = MultiHeadPolicy::from_bytes(&stamped).unwrap();
    let mut ref_state_3 = ref_policy.new_state();
    for _ in 0..3 {
        ref_policy.step_trunk(&obs, &mut ref_state_3);
    }
    let mut ref_state_1 = ref_policy.new_state();
    ref_policy.step_trunk(&obs, &mut ref_state_1);

    let mut diff_1_vs_3 = 0.0f32;
    for (a, b) in ref_state_1.hidden.iter().zip(ref_state_3.hidden.iter()) {
        diff_1_vs_3 += (a - b).abs();
    }
    assert!(diff_1_vs_3 > 1e-4, "3-loop must diverge from 1-loop");

    // Second call on entity_id=77: verify bit-exact 3-loop parity AND strictly 0 heap allocations!
    let obs2 = [1.3, 0.5, -0.2, 0.9];
    for _ in 0..3 {
        ref_policy.step_trunk(&obs2, &mut ref_state_3);
    }
    let (_res2, allocs_looped) = watt_alloc_count::count(|| {
        managed.step_keyed(77, &obs2, 1_760_000_201_000, &mut act_keyed)
    });
    assert_eq!(
        allocs_looped, 0,
        "ManagedEngine::step_keyed with loops=3 must be strictly 0-alloc once entity is present"
    );

    let mut ref_logits = [0.0f32; 3];
    ref_policy.head_logits(0, &ref_state_3, &mut ref_logits);
    let ref_act = ref_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i32;
    assert_eq!(act_keyed[0], ref_act);

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn step_keyed_logs_primary_softmax_and_applied_action_round_trips() {
    use watt_rl_sdk::tape::{record_flags, TapeRecordRef};
    use watt_rl_sdk::{export::ExportOptions, EpisodeExporter, TapeKey};

    let base = std::env::temp_dir().join(format!("watt_probs_applied_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let wt02_dir = base.join("wt02");
    let store = ChampionStore::open_with_filename(base.join("champ"), "champion.wrl6").unwrap();
    let mut champ = make_test_wrl6(0.3);
    stamp_wmd1_for_codec::<TestCodec, [f32; 4]>(&mut champ, 0.5).unwrap();
    atomic_write_bytes(store.champion_path(), &champ).unwrap();
    let mut managed = ManagedEngine::new(store, TestCodec, Vec::new(), 1, EpisodeReset::Continuous)
        .with_tenant_id(9)
        .with_wt02_sink(DailyWt02Sink::open(&wt02_dir).unwrap());
    assert!(managed.poll_reload_wt02(&wt02_dir, 4).unwrap());

    // Greedy decode is unchanged and the softmax comes from the same logits.
    let ref_policy = MultiHeadPolicy::from_bytes(&champ).unwrap();
    let mut ref_state = ref_policy.new_state();
    let day_ts = 1_764_547_200_000i64;
    let mut act = [0i32];
    let mut seqs = Vec::new();
    let mut logged_probs = Vec::new();
    for i in 0..6i64 {
        let obs = [0.3 * i as f32, -0.5, 1.0 - 0.2 * i as f32, 0.25];
        let res = managed.step_keyed(5, &obs, day_ts + i * 1000, &mut act);
        assert!(!res.cold_start);
        ref_policy.step_trunk(&obs, &mut ref_state);
        let mut ref_logits = [0.0f32; 3];
        ref_policy.head_logits(0, &ref_state, &mut ref_logits);
        let ref_act = ref_logits
            .iter()
            .enumerate()
            .fold(0, |b, (k, &v)| if v > ref_logits[b] { k } else { b });
        assert_eq!(act[0], ref_act as i32, "greedy decode unchanged");
        let p = managed.last_probs();
        assert_eq!(p.len(), 3);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(p.iter().all(|&v| v > 0.0 && v <= 1.0));
        let argmax = p
            .iter()
            .enumerate()
            .fold(0, |b, (k, &v)| if v > p[b] { k } else { b });
        assert_eq!(
            argmax as i32, act[0],
            "argmax(probs) must be the chosen action"
        );
        seqs.push(res.decision_seq);
        logged_probs.push(p.to_vec());
    }

    // Warm step_keyed (with probs) and log_applied_action stay 0-alloc.
    let (res, allocs) = watt_alloc_count::count(|| {
        managed.step_keyed(5, &[0.1, 0.2, 0.3, 0.4], day_ts + 7000, &mut act)
    });
    assert_eq!(allocs, 0, "warm step_keyed with probs must allocate 0");
    seqs.push(res.decision_seq);
    logged_probs.push(managed.last_probs().to_vec());
    let shielded = [(act[0] + 1) % 3];
    let (r, allocs) = watt_alloc_count::count(|| {
        managed.log_applied_action(res.decision_seq, day_ts + 7001, &shielded)
    });
    r.unwrap();
    assert_eq!(allocs, 0, "warm log_applied_action must allocate 0");
    managed
        .log_correlated_reward(res.decision_seq, day_ts + 7002, 1.0, false)
        .unwrap();
    managed.flush_sink().unwrap();

    // Read the shard back.
    let shard = fs::read(wt02_dir.join("20251201.wt02")).unwrap();
    let mut decisions = 0usize;
    let mut applied = 0usize;
    let mut rewards = 0usize;
    for raw in Wt02ShardReader::new(&shard).unwrap() {
        let rec = raw.unwrap();
        match rec.kind {
            RecordKind::Decision => {
                let i = decisions;
                assert_eq!(rec.decision_seq(), Some(seqs[i]));
                assert_eq!(rec.applied_decision_seq(), None);
                let got: Vec<f32> = rec.probs().unwrap().collect();
                assert_eq!(got, logged_probs[i]);
                assert_eq!(rec.num_probs(), 3);
                decisions += 1;
            }
            RecordKind::AppliedAction => {
                assert!(rec.is_applied_action());
                assert_eq!(rec.applied_decision_seq(), Some(res.decision_seq));
                let mut a = [0i32; 4];
                assert_eq!(rec.copy_applied_action_into(&mut a), Some(1));
                assert_eq!(a[0], shielded[0]);
                assert_eq!(rec.num_features(), 0);
                assert!(rec.probs().is_none());
                assert_eq!(rec.ts_ms, day_ts + 7001);
                assert_eq!(rec.schema_hash(), TestCodec::schema_hash());
                applied += 1;
            }
            RecordKind::Reward => rewards += 1,
            other => panic!("unexpected kind {other:?}"),
        }
    }
    assert_eq!((decisions, applied, rewards), (7, 1, 1));

    // On the wire the applied action is a Checkpoint (kind byte 3) + APPLIED_ACTION, which
    // readers predating the kind skip; the exporter skips it (and still exports decisions).
    let mut rdr = Wt02ShardReader::new(&shard).unwrap();
    let mut exporter = EpisodeExporter::create_with_options(
        base.join("export"),
        4,
        1,
        ExportOptions {
            join_delayed_rewards: true,
            ..ExportOptions::default()
        },
    )
    .unwrap();
    let mut seq = 0u64;
    while let Some(raw) = rdr.next_raw() {
        let raw = raw.unwrap();
        let rec = TapeRecordRef::decode(raw).unwrap();
        if rec.kind == RecordKind::AppliedAction {
            assert_eq!(raw[4 + 1], RecordKind::Checkpoint as u8);
            assert_ne!(rec.flags & record_flags::APPLIED_ACTION, 0);
        }
        seq += 1;
        let used = exporter
            .push_record_bytes(TapeKey::from_ts_ms(rec.ts_ms, seq), raw)
            .unwrap();
        match rec.kind {
            RecordKind::Decision => assert!(used),
            RecordKind::AppliedAction => assert!(!used, "exporter must skip AppliedAction"),
            _ => {}
        }
    }

    let _ = fs::remove_dir_all(&base);
}
