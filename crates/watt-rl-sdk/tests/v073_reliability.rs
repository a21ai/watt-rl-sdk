//! Integration & zero-alloc tests for `watt-rl-sdk v0.7.3` structural reliability invariants:
//! 1. `ObsFingerprint` + `ObsMonitor` + `DriftReport` attached to `VerifiedEngine::step` (`0` allocs).
//! 2. `verify_replay_determinism` catching warmup / `EpisodeReset` / hidden-state divergence.
//! 3. `RewardJoinMonitor` (`0` allocs) catching silent delayed-reward feedback stalls.

use watt_rl_sdk::{
    expected_bin_bytes, schema_hash_fields, stamp_wmd1_footer, verify_replay_determinism,
    EpisodeReset, FeatureCodec, ObsFingerprint, ObsMonitor, PolicyMetadata, RecordKind,
    RewardJoinMonitor, Rng, VerifiedEngine, Wt02ShardWriter,
};

#[global_allocator]
static ALLOC: watt_alloc_count::Counting = watt_alloc_count::Counting::SYSTEM;

struct RelCtx([f32; 4]);
struct RelCodec;

impl FeatureCodec<RelCtx> for RelCodec {
    const OBS_DIM: usize = 4;
    const SCHEMA_VERSION: u32 = 1;

    fn schema_hash() -> u64 {
        schema_hash_fields(1, 4, &["f_active", "f_zero", "f_gauss", "f_scale"])
    }

    fn encode(&self, ctx: &RelCtx, out: &mut [f32]) {
        out[..4].copy_from_slice(&ctx.0);
    }
}

fn make_stamped_bin(seed: u64) -> Vec<u8> {
    let mut rng = Rng::from_seed(seed);
    let n = expected_bin_bytes(4, 8, 1, 3);
    let mut bytes = vec![0u8; n];
    for c in bytes.as_chunks_mut::<4>().0 {
        c.copy_from_slice(&((rng.next_f32() - 0.5) * 0.35).to_le_bytes());
    }
    let meta = PolicyMetadata {
        obs_dim: 4,
        hidden_size: 8,
        num_layers: 1,
        num_actions: 3,
        schema_hash: RelCodec::schema_hash(),
        ..PolicyMetadata::default()
    };
    stamp_wmd1_footer(&mut bytes, meta).unwrap();
    bytes
}

#[test]
fn obs_fingerprint_and_monitor_catch_dropouts_drift_nan_with_zero_allocs() {
    watt_alloc_count::assert_installed();
    let schema = RelCodec::schema_hash();

    // Build a training WT02 shard with 100 observations:
    // slot 0: active (~1.0 +/- 0.1)
    // slot 1: always 0.0 in training
    // slot 2: gaussian-like around 2.0 +/- 0.2
    // slot 3: active (~0.5 +/- 0.05)
    let mut shard = Vec::new();
    {
        let mut w = Wt02ShardWriter::new(&mut shard).unwrap();
        let mut rng = Rng::from_seed(123);
        for i in 0..100i64 {
            let obs = [
                1.0 + (rng.next_f32() - 0.5) * 0.2,
                0.0,
                2.0 + (rng.next_f32() - 0.5) * 0.4,
                0.5 + (rng.next_f32() - 0.5) * 0.1,
            ];
            w.write_record(
                RecordKind::Decision,
                0,
                1_796_136_000_000 + i * 1000,
                1,
                0,
                schema,
                &obs,
                None,
                &[0],
                &[],
                0.0,
            )
            .unwrap();
        }
        let _ = w.finish().unwrap();
    }

    // Build fingerprint from WT02 shard and verify WFP1 binary roundtrip
    let fp = ObsFingerprint::from_wt02_shards(4, Some(0), Some(schema), [shard.as_slice()])
        .expect("fingerprint from shard");
    assert_eq!(fp.samples, 100);
    assert!(fp.slots[0].nonzero_rate > 0.99);
    assert_eq!(fp.slots[1].nonzero_rate, 0.0);

    let fp_bytes = fp.to_bytes();
    let fp_rt = ObsFingerprint::from_bytes(&fp_bytes).expect("WFP1 roundtrip");
    assert_eq!(fp, fp_rt);

    // Attach ObsMonitor to VerifiedEngine and verify 0 allocs on live step()
    let pol_bytes = make_stamped_bin(7);
    let monitor = ObsMonitor::new(fp.clone())
        .with_window_steps(32)
        .with_min_samples(8);
    let mut engine = VerifiedEngine::load_and_warmup(
        &pol_bytes,
        RelCodec,
        vec![],
        0,
        EpisodeReset::Continuous,
        core::iter::empty::<(u8, &[f32])>(),
        0,
    )
    .unwrap()
    .with_obs_monitor(monitor);

    let clean_ctx = RelCtx([1.0, 0.0, 2.0, 0.5]);
    let ((), allocs) = watt_alloc_count::count(|| {
        for i in 0..20i64 {
            engine.step(&clean_ctx, i * 1000, Some(1));
        }
    });
    assert_eq!(
        allocs, 0,
        "VerifiedEngine::step with ObsMonitor attached must perform 0 heap allocs"
    );
    assert!(engine.last_drift().is_clean());

    // 1. Upstream dropout on slot 0 (train > 0.05, live == 0.0)
    let mut mon_drop = ObsMonitor::new(fp.clone()).with_min_samples(4);
    for _ in 0..10 {
        mon_drop.observe(&[0.0, 0.0, 2.0, 0.5]);
    }
    let rep_drop = mon_drop.report();
    assert!(rep_drop.has_alarm());
    assert_eq!(rep_drop.dropout_slots, 1);
    assert_ne!(rep_drop.tripped_mask & 0b0001, 0);

    // 2. Unexpected active flip on slot 1 (train == 0.0, live > 0.05)
    let mut mon_act = ObsMonitor::new(fp.clone()).with_min_samples(4);
    for _ in 0..10 {
        mon_act.observe(&[1.0, 1.0, 2.0, 0.5]);
    }
    let rep_act = mon_act.report();
    assert!(rep_act.has_alarm());
    assert_eq!(rep_act.unexpected_active_slots, 1);
    assert_ne!(rep_act.tripped_mask & 0b0010, 0);

    // 3. > 5-sigma distribution drift on slot 2
    let mut mon_sig = ObsMonitor::new(fp.clone()).with_min_samples(4);
    for _ in 0..10 {
        mon_sig.observe(&[1.0, 0.0, 25.0, 0.5]);
    }
    let rep_sig = mon_sig.report();
    assert!(rep_sig.has_alarm());
    assert!(rep_sig.sigma_drift_slots >= 1);
    assert!(rep_sig.max_z_score > 5.0);

    // 4. NaN fires immediately on step 1
    let mut mon_nan = ObsMonitor::new(fp).with_min_samples(32);
    let rep_nan = mon_nan.observe(&[1.0, 0.0, 2.0, f32::NAN]);
    assert!(rep_nan.has_alarm());
    assert_eq!(rep_nan.nan_or_inf_slots, 1);
    assert_eq!(rep_nan.worst_slot, 3);
}

#[test]
fn verify_replay_determinism_passes_on_exact_match_and_catches_reset_bug() {
    let pol_bytes = make_stamped_bin(99);
    let mut live = VerifiedEngine::load_and_warmup(
        &pol_bytes,
        RelCodec,
        vec![],
        0,
        EpisodeReset::InactivitySecs(300),
        core::iter::empty::<(u8, &[f32])>(),
        0,
    )
    .unwrap();

    // Run 20 live steps with a 400s inactivity gap at step 10 (triggers InactivitySecs(300) reset)
    let mut shard = Vec::new();
    {
        let mut w = Wt02ShardWriter::new(&mut shard).unwrap();
        let mut ts = 1_796_136_000_000i64;
        let mut logits_copy = [0.0f32; 3];
        for i in 0..20usize {
            if i == 10 {
                ts += 400_000; // +400s dormancy -> resets live hidden state
            } else if i > 0 {
                ts += 5_000;
            }
            let ctx = RelCtx([
                (i as f32 * 0.3).sin(),
                (i as f32 * 0.7).cos(),
                0.25 * ((i % 5) as f32),
                -0.1 * ((i % 3) as f32),
            ]);
            live.step(&ctx, ts, Some(1));
            let act = live.argmax() as i32;
            logits_copy.copy_from_slice(live.logits());
            let raw = live
                .encode_last_step_wt02_with_logits(
                    RecordKind::Decision,
                    0,
                    ts,
                    1,
                    &[act],
                    &logits_copy,
                    false,
                    0.0,
                )
                .unwrap();
            w.write_raw_record(raw).unwrap();
        }
        let _ = w.finish().unwrap();
    }

    // Exact matching reset policy -> bit-exact replay!
    let ok_rep = verify_replay_determinism(
        &pol_bytes,
        RelCodec,
        0,
        EpisodeReset::InactivitySecs(300),
        &shard,
        10,
        1e-5,
    )
    .expect("replay audit runs");
    assert!(ok_rep.ok, "expected exact replay match, got {ok_rep:?}");
    assert_eq!(ok_rep.checked, 10);
    assert_eq!(ok_rep.action_mismatches, 0);
    assert!(ok_rep.max_logit_diff < 1e-6);

    // Wrong reset policy (Continuous instead of InactivitySecs(300)) -> caught!
    let bad_rep = verify_replay_determinism(
        &pol_bytes,
        RelCodec,
        0,
        EpisodeReset::Continuous,
        &shard,
        10,
        1e-5,
    )
    .expect("replay audit runs");
    assert!(
        !bad_rep.ok,
        "missing inactivity reset must be caught by replay audit, got {bad_rep:?}"
    );
    assert!(bad_rep.max_logit_diff > 1e-4);
}

#[test]
fn reward_join_monitor_is_zero_alloc_and_detects_stalls() {
    watt_alloc_count::assert_installed();
    let mon = RewardJoinMonitor::new();

    let (rep, allocs) = watt_alloc_count::count(|| {
        for _ in 0..100 {
            mon.record_decision();
        }
        for _ in 0..85 {
            mon.record_reward_joined();
        }
        mon.report()
    });
    assert_eq!(allocs, 0, "RewardJoinMonitor must perform 0 heap allocs");
    assert_eq!(rep.decisions_logged, 100);
    assert_eq!(rep.rewards_joined, 85);
    assert!((rep.joined_rate - 0.85).abs() < 1e-6);
    assert!(!rep.is_stalled(0.50, 50));

    // Simulate delayed rewards stopping for 500 more decisions -> joined_rate drops to 85/600 = 14.2%
    mon.record_decisions(500);
    assert!(mon.is_stalled(0.50, 50));
    assert!(!mon.is_stalled(0.50, 1000)); // below min_decisions threshold
}
