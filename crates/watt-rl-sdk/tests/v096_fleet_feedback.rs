//! `v0.9.6` fleet-feedback batch: strict promotion + ledger, configurable residual baselines,
//! multi-action cartridges, and the load-once `PolicyTapeEvaluator` (alloc budget + bench).

use std::alloc::System;
use std::path::PathBuf;
use std::time::Instant;

use watt_alloc_count::{assert_installed, count as count_allocs, Counting};
use watt_rl_sdk::{
    append_fleet_correction_to, append_fleet_experiment_scoped_to, append_fleet_experiment_to,
    detect_arch_label, fleet_counters_in, parse_record_line, read_fleet_incumbent_from,
    stamp_wmd1_footer, strictly_beats, AutoRetrainConfig, CartridgeMultiEnv, CausalBaseline,
    ChampionStore, ComputeBudget, CounterScope, DecisionHead, EvalSummary, ExperimentRecord,
    ExperimentVerdict, FleetCorrection, HeadKind, MetricDirection, MultiHeadPolicy, PolicyMetadata,
    PolicyTapeEvaluator, PromoteOutcome, RecordKind, RescoredPromote, Rng,
    RollingCausalResidualizer, RuntimePolicy, TapeRecordBuilder, TapeRecordRef, TargetStage,
};

#[global_allocator]
static ALLOC: Counting<System> = Counting(System);

fn tmp_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("watt_v096_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn rec(project: &str, cap: &str, verdict: ExperimentVerdict, score: f64) -> ExperimentRecord {
    ExperimentRecord::new(
        project,
        "unified",
        cap,
        "run",
        verdict,
        "",
        score,
        0.5,
        None,
        MetricDirection::LowerIsBetter,
        "mae",
    )
}

// ---------------------------------------------------------------------------------------------
// 1. Lineage / strict promotion
// ---------------------------------------------------------------------------------------------

#[test]
fn strictly_beats_ties_and_nan_lose() {
    use MetricDirection::{HigherIsBetter as Hi, LowerIsBetter as Lo};
    assert!(strictly_beats(0.9, Some(0.8), Hi));
    assert!(!strictly_beats(0.8, Some(0.8), Hi));
    assert!(!strictly_beats(0.7, Some(0.8), Hi));
    assert!(strictly_beats(0.3, Some(0.4), Lo));
    assert!(!strictly_beats(0.445, Some(0.385), Lo));
    assert!(!strictly_beats(f64::NAN, Some(0.1), Hi));
    assert!(strictly_beats(0.1, Some(f64::NAN), Hi));
    assert!(strictly_beats(0.1, None, Hi));
    assert!(!strictly_beats(f64::INFINITY, None, Hi));
}

#[test]
fn ledger_round_trip_corrections_incumbent_and_capability_counters() {
    let dir = tmp_dir("ledger");
    let p = "twetch-rl";

    // Interleaved capabilities with per-capability counters.
    let a1 = append_fleet_experiment_scoped_to(
        &dir,
        &rec(p, "nft_true_value", ExperimentVerdict::Promoted, 0.385)
            .with_job_id("job-1")
            .with_arch("wrl7_multihead"),
        CounterScope::Capability,
    )
    .unwrap();
    let b1 = append_fleet_experiment_scoped_to(
        &dir,
        &rec(p, "feed_ranker", ExperimentVerdict::Promoted, 0.2),
        CounterScope::Capability,
    )
    .unwrap();
    let a2 = append_fleet_experiment_scoped_to(
        &dir,
        &rec(p, "nft_true_value", ExperimentVerdict::Promoted, 0.445),
        CounterScope::Capability,
    )
    .unwrap();
    assert_eq!((a1.generation, a1.experiment_seq), (1, 1));
    assert_eq!((b1.generation, b1.experiment_seq), (1, 1));
    assert_eq!((a2.generation, a2.experiment_seq), (2, 2));
    assert_eq!(
        fleet_counters_in(&dir, p, "unified", Some("nft_true_value")),
        (2, 2)
    );
    assert_eq!(fleet_counters_in(&dir, p, "unified", None), (2, 2));

    // Parse round trip (job_id + arch survive).
    let line = std::fs::read_to_string(dir.join("twetch-rl.jsonl")).unwrap();
    let first = parse_record_line(line.lines().next().unwrap()).unwrap();
    assert_eq!(first.job_id.as_deref(), Some("job-1"));
    assert_eq!(first.arch, "wrl7_multihead");
    assert_eq!(first.verdict, ExperimentVerdict::Promoted);
    assert!((first.score - 0.385).abs() < 1e-12);
    assert_eq!(first.direction, MetricDirection::LowerIsBetter);

    // Incumbent = latest promoted (gen 2, the regression)...
    let inc = read_fleet_incumbent_from(&dir, p, "unified", "nft_true_value").unwrap();
    assert_eq!(inc.generation, 2);

    // ...until an append-only correction demotes it; then gen 1 is the incumbent again.
    append_fleet_correction_to(
        &dir,
        &FleetCorrection::new(
            p,
            "unified",
            "nft_true_value",
            a2.experiment_seq,
            ExperimentVerdict::Rejected,
            "regression: MAE 0.385 -> 0.445",
        ),
    )
    .unwrap();
    let inc = read_fleet_incumbent_from(&dir, p, "unified", "nft_true_value").unwrap();
    assert_eq!((inc.generation, inc.experiment_seq), (1, 1));
    // Correction lines never count as experiments.
    assert_eq!(
        fleet_counters_in(&dir, p, "unified", Some("nft_true_value")),
        (2, 2)
    );
    let next = append_fleet_experiment_scoped_to(
        &dir,
        &rec(p, "nft_true_value", ExperimentVerdict::Held, 0.39),
        CounterScope::Capability,
    )
    .unwrap();
    assert_eq!((next.generation, next.experiment_seq), (2, 3));
    assert!(read_fleet_incumbent_from(&dir, p, "unified", "missing").is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

fn wrl7_bytes(obs: usize, hidden: usize, layers: usize, seed: f32) -> Vec<u8> {
    let w = |n: usize, k: f32| -> Vec<f32> {
        (0..n)
            .map(|i| ((((i * 7919) % 97) as f32) / 97.0 - 0.5) * k * seed)
            .collect()
    };
    let scale = 1.0 / (hidden as f32).sqrt();
    let heads = vec![
        DecisionHead::with_kind(
            "action",
            HeadKind::Discrete,
            6,
            hidden,
            w(6 * hidden, scale),
            vec![0.0; 6],
        )
        .unwrap(),
        DecisionHead::with_kind(
            "size",
            HeadKind::Continuous,
            1,
            hidden,
            w(hidden, scale),
            vec![0.0],
        )
        .unwrap(),
    ];
    let p = MultiHeadPolicy::new(
        obs,
        hidden,
        layers,
        w(hidden * obs, 1.0 / (obs as f32).sqrt()),
        vec![0.0; hidden],
        (0..layers).map(|_| w(3 * hidden * hidden, scale)).collect(),
        (0..layers).map(|_| vec![0.0; 3 * hidden]).collect(),
        heads,
        w(hidden, scale),
        0.0,
    )
    .unwrap();
    let mut bytes = p.to_bytes();
    let meta = PolicyMetadata {
        obs_dim: obs as u32,
        hidden_size: hidden as u32,
        num_layers: layers as u16,
        num_actions: 6,
        schema_hash: 0xA5A5,
        ..PolicyMetadata::default()
    };
    stamp_wmd1_footer(&mut bytes, meta).unwrap();
    bytes
}

#[test]
fn promote_if_strictly_better_uses_rescored_incumbent_and_ledger_generation() {
    let dir = tmp_dir("promote");
    let lineage = dir.join("lineage");
    let store = ChampionStore::open(dir.join("champ")).unwrap();
    let cfg = AutoRetrainConfig::default_for("asg", "repo");
    let cand = wrl7_bytes(8, 16, 1, 1.0);
    assert_eq!(detect_arch_label(&cand), "wrl7_multihead");

    // Ledger is already at gen 8 (store unseeded). Promoting blind is refused (Unseeded)...
    for _ in 0..8 {
        append_fleet_experiment_to(
            &lineage,
            &rec("asg", "alerts", ExperimentVerdict::Promoted, 0.5),
        )
        .unwrap();
    }
    let exp = rec("asg", "alerts", ExperimentVerdict::Held, 0.0);
    let blind = store
        .promote_if_strictly_better(
            &cfg,
            &RescoredPromote::new(&cand, 0.40, None, MetricDirection::LowerIsBetter),
            &exp,
            Some(&lineage),
        )
        .unwrap();
    assert_eq!(blind.outcome, PromoteOutcome::Unseeded);
    assert_eq!(blind.verdict, ExperimentVerdict::Held);
    assert_eq!(store.champion_generation(), 0);

    // ...seeding brings the store to the ledger generation without weights...
    assert_eq!(
        store
            .seed_from_ledger(&lineage, "asg", "unified", "alerts")
            .unwrap(),
        8
    );
    assert_eq!(store.champion_generation(), 8);

    // ...and the ledger incumbent's score (0.5) is the bar: 0.40 strictly beats it -> gen 9.
    let d = store
        .promote_over_ledger_incumbent(
            &cfg,
            &RescoredPromote::new(&cand, 0.40, None, MetricDirection::LowerIsBetter),
            None,
            &exp,
            &lineage,
        )
        .unwrap();
    assert_eq!(d.outcome, PromoteOutcome::Promoted { generation: 9 });
    assert_eq!(d.record.generation, 9);
    assert_eq!(d.record.arch, "wrl7_multihead");
    assert_eq!(store.champion_generation(), 9);

    // A champion now exists: omitting the re-scored incumbent is an error.
    let err = store
        .promote_if_strictly_better(
            &cfg,
            &RescoredPromote::new(&cand, 0.1, None, MetricDirection::LowerIsBetter),
            &exp,
            Some(&lineage),
        )
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    // Tie on the current lockbox -> rejected, generation unchanged.
    let tie = store
        .promote_if_strictly_better(
            &cfg,
            &RescoredPromote::new(&cand, 0.40, Some(0.40), MetricDirection::LowerIsBetter),
            &exp,
            Some(&lineage),
        )
        .unwrap();
    assert_eq!(tie.outcome, PromoteOutcome::RejectedDidNotBeatChampion);
    assert_eq!(tie.verdict, ExperimentVerdict::Rejected);
    assert_eq!(tie.record.generation, 9);
    assert_eq!(store.champion_generation(), 9);

    // LCB variant: strict scalar beat but paired gate fails -> rejected.
    let cand_r = vec![0.0f32; 40];
    let inc_r = vec![0.0f32; 40];
    let lcb = store
        .promote_if_lcb_and_strictly_better(
            &cfg,
            &RescoredPromote::new(&cand, 0.30, Some(0.40), MetricDirection::LowerIsBetter)
                .with_paired_returns(&cand_r, &inc_r),
            &watt_rl_sdk::LcbGate::new(30, 1.96, 0.0001),
            &exp,
            Some(&lineage),
        )
        .unwrap();
    assert!(!lcb.lcb.unwrap().passed);
    assert_eq!(lcb.outcome, PromoteOutcome::Held);
    assert_eq!(lcb.verdict, ExperimentVerdict::Held);

    // Live guard -> held.
    let mut live = cfg.clone();
    live.target_stage = TargetStage::Live;
    let held = store
        .promote_if_strictly_better(
            &live,
            &RescoredPromote::new(&cand, 0.30, Some(0.40), MetricDirection::LowerIsBetter),
            &exp,
            Some(&lineage),
        )
        .unwrap();
    assert_eq!(held.verdict, ExperimentVerdict::Held);
    assert_eq!(held.outcome, PromoteOutcome::RejectedLiveGuard);

    // Strict beat -> gen 10.
    let win = store
        .promote_if_strictly_better(
            &cfg,
            &RescoredPromote::new(&cand, 0.30, Some(0.40), MetricDirection::LowerIsBetter),
            &exp,
            Some(&lineage),
        )
        .unwrap();
    assert_eq!(win.outcome, PromoteOutcome::Promoted { generation: 10 });
    let inc = read_fleet_incumbent_from(&lineage, "asg", "unified", "alerts").unwrap();
    assert_eq!(inc.generation, 10);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn twetch_regression_is_rejected_even_when_lcb_vs_static_baseline_passes() {
    let dir = tmp_dir("twetch");
    let lineage = dir.join("lineage");
    let store = ChampionStore::open(dir.join("champ")).unwrap();
    let cfg = AutoRetrainConfig::default_for("twetch", "repo");
    let cand = wrl7_bytes(8, 16, 1, 1.0);
    // Incumbent NFT model: MAE 0.385 promoted.
    append_fleet_experiment_to(
        &lineage,
        &rec(
            "twetch",
            "nft_true_value",
            ExperimentVerdict::Promoted,
            0.385,
        ),
    )
    .unwrap();
    // Candidate MAE 0.445 beats a static baseline by a wide paired margin...
    let cand_r = vec![1.0f32; 64];
    let baseline_r = vec![0.0f32; 64];
    let exp = rec("twetch", "nft_true_value", ExperimentVerdict::Held, 0.0);
    let d = store
        .promote_over_ledger_incumbent(
            &cfg,
            &RescoredPromote::new(&cand, 0.445, None, MetricDirection::LowerIsBetter)
                .with_paired_returns(&cand_r, &baseline_r),
            Some(&watt_rl_sdk::LcbGate::default()),
            &exp,
            &lineage,
        )
        .unwrap();
    assert!(d.lcb.unwrap().passed);
    // ...but it is worse than the ledger incumbent, so it is rejected, not promoted.
    assert_eq!(d.outcome, PromoteOutcome::RejectedDidNotBeatChampion);
    assert_eq!(d.verdict, ExperimentVerdict::Rejected);
    assert_eq!(d.record.generation, 1);
    assert!(!store.champion_path().exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn promote_if_better_rejects_ties_with_default_delta() {
    let dir = tmp_dir("tie");
    let store = ChampionStore::open(&dir).unwrap();
    let cfg = AutoRetrainConfig::default_for("asg", "repo");
    assert_eq!(cfg.min_improvement_delta, 0.0);
    let ev = EvalSummary {
        num_episodes: 100,
        num_active: 100,
        mean_return: 11.59377,
        median_return: 11.59377,
        median_active_return: 11.59377,
        trimmed_mean_top_k: 11.59377,
        win_rate: 0.9,
        active_rate: 1.0,
        max_drawdown: 0.0,
        worst_episode: 0.0,
        best_episode: 20.0,
    };
    let out = store
        .promote_if_better(&cfg, b"WRL6-tie", &ev, Some(&ev))
        .unwrap();
    assert_eq!(out, PromoteOutcome::RejectedDidNotBeatChampion);
    // NaN candidate never promotes either.
    let mut nan = ev;
    nan.trimmed_mean_top_k = f32::NAN;
    let out = store
        .promote_if_better(&cfg, b"WRL6-nan", &nan, Some(&ev))
        .unwrap();
    assert!(!matches!(out, PromoteOutcome::Promoted { .. }), "{out:?}");
    // NaN incumbent comparison is also rejected by the strict beat itself.
    let mut nan_inc = ev;
    nan_inc.trimmed_mean_top_k = f32::NAN;
    let out = store
        .promote_if_better(&cfg, b"WRL6-nan-inc", &ev, Some(&nan_inc))
        .unwrap();
    assert_eq!(out, PromoteOutcome::RejectedDidNotBeatChampion);
    // A strict beat still promotes.
    let mut better = ev;
    better.trimmed_mean_top_k = 11.6;
    let out = store
        .promote_if_better(&cfg, b"WRL6-better", &better, Some(&ev))
        .unwrap();
    assert!(matches!(out, PromoteOutcome::Promoted { .. }));
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// 2. Residual baselines
// ---------------------------------------------------------------------------------------------

#[test]
fn residualizer_baselines_are_causal_and_zero_alloc() {
    assert_installed();
    let series = [10.0f32, 20.0, 30.0, 100.0, 40.0, 50.0, 60.0, 70.0];

    let mut med = RollingCausalResidualizer::with_baseline(3, CausalBaseline::RollingMedian);
    let bases: Vec<f32> = series
        .iter()
        .map(|&t| med.residualize_and_observe(t).1)
        .collect();
    // median of [10]=10, [10,20]=15, [10,20,30]=20, [20,30,100]=30, [30,100,40]=40 ...
    assert_eq!(&bases[..6], &[0.0, 10.0, 15.0, 20.0, 30.0, 40.0]);

    let mut last = RollingCausalResidualizer::with_baseline(1, CausalBaseline::LastValue);
    let (r, b) = last.residualize_and_observe(5.0);
    assert_eq!((r, b), (5.0, 0.0));
    assert_eq!(last.residualize_and_observe(8.0), (3.0, 5.0));

    let mut ew = RollingCausalResidualizer::with_baseline(1, CausalBaseline::Ewma { alpha: 0.5 });
    ew.residualize_and_observe(10.0);
    assert_eq!(ew.residualize_and_observe(20.0).1, 10.0);
    assert_eq!(ew.residualize_and_observe(0.0).1, 15.0);

    let mut seas =
        RollingCausalResidualizer::with_baseline(2, CausalBaseline::SeasonalLag { lag: 7 });
    assert_eq!(seas.window(), 7);
    for d in 0..7 {
        seas.residualize_and_observe(d as f32);
    }
    // Day 7 is compared against day 0 (lag 7), day 8 against day 1.
    assert_eq!(seas.residualize_and_observe(100.0).1, 0.0);
    assert_eq!(seas.residualize_and_observe(100.0).1, 1.0);

    let mut fixed = RollingCausalResidualizer::with_baseline(4, CausalBaseline::Fixed(2.5));
    assert_eq!(fixed.residualize_and_observe(3.0), (0.5, 2.5));

    // Default stays the v0.9.5 rolling mean.
    let mut mean = RollingCausalResidualizer::new(3);
    assert_eq!(mean.baseline_kind(), CausalBaseline::RollingMean);
    mean.residualize_and_observe(10.0);
    assert_eq!(mean.residualize_and_observe(20.0).1, 10.0);

    let ((), allocs) = count_allocs(|| {
        for _ in 0..1000 {
            for &t in &series {
                let _ = med.residualize_and_observe(t);
                let _ = seas.residualize_and_observe(t);
                let _ = ew.residualize_and_observe(t);
            }
        }
    });
    assert_eq!(
        allocs, 0,
        "residualize_and_observe must stay 0-alloc for every baseline"
    );
}

// ---------------------------------------------------------------------------------------------
// 3. Multi-action cartridge export
// ---------------------------------------------------------------------------------------------

struct ThreeHeadWorld {
    t: u32,
}

impl CartridgeMultiEnv for ThreeHeadWorld {
    fn create(_seed: u64, _param0: i32) -> Self {
        Self { t: 0 }
    }
    fn obs_dim(&self) -> usize {
        2
    }
    fn num_action_heads(&self) -> usize {
        3
    }
    fn reset(&mut self, _rng: &mut Rng, obs_out: &mut [f32]) {
        self.t = 0;
        obs_out.fill(0.0);
    }
    fn step(&mut self, actions: &[i32], _rng: &mut Rng, obs_out: &mut [f32]) -> (f32, bool) {
        self.t += 1;
        obs_out[0] = actions.iter().sum::<i32>() as f32;
        obs_out[1] = self.t as f32;
        (actions[2] as f32, self.t >= 4)
    }
}

watt_rl_sdk::export_cabi_env!(multi sdk_v096_multi, ThreeHeadWorld);

#[allow(unsafe_code)]
extern "C" {
    fn sdk_v096_multi_create(seed: u64, param0: i32) -> *mut core::ffi::c_void;
    fn sdk_v096_multi_free(env: *mut core::ffi::c_void);
    fn sdk_v096_multi_reset(env: *mut core::ffi::c_void, obs_out: *mut f32);
    fn sdk_v096_multi_step(
        env: *mut core::ffi::c_void,
        actions: *const i32,
        obs_out: *mut f32,
        reward_out: *mut f32,
        done_out: *mut u8,
    );
}

#[test]
#[allow(unsafe_code)]
fn export_cabi_env_multi_passes_every_action_head() {
    let mut obs = [0.0f32; 2];
    let mut rew = 0.0f32;
    let mut done = 0u8;
    let acts = [1i32, 2, 3];
    // SAFETY: exercising the exported C ABI with valid, correctly sized buffers.
    unsafe {
        let env = sdk_v096_multi_create(7, 0);
        sdk_v096_multi_reset(env, obs.as_mut_ptr());
        sdk_v096_multi_step(env, acts.as_ptr(), obs.as_mut_ptr(), &mut rew, &mut done);
        assert_eq!((obs[0], obs[1], rew, done), (6.0, 1.0, 3.0, 0));
        for _ in 0..3 {
            sdk_v096_multi_step(env, acts.as_ptr(), obs.as_mut_ptr(), &mut rew, &mut done);
        }
        assert_eq!(done, 1);
        assert_eq!(obs, [0.0, 0.0], "auto-reset after done");
        sdk_v096_multi_free(env);
    }
}

// ---------------------------------------------------------------------------------------------
// 4. PolicyTapeEvaluator: correctness, alloc budget, before/after throughput
// ---------------------------------------------------------------------------------------------

/// Interleaved decisions for `entities` entities + correlated delayed rewards.
fn lockbox_tape(n_decisions: usize, entities: u32, obs: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(n_decisions * 2);
    let mut feats = vec![0.0f32; obs];
    for i in 0..n_decisions {
        let seq = i as u64 + 1;
        for (j, f) in feats.iter_mut().enumerate() {
            *f = (((i * 31 + j * 17) % 23) as f32) / 23.0 - 0.5;
        }
        let mut buf = Vec::new();
        TapeRecordBuilder::new(RecordKind::Decision, 1_760_000_000_000 + i as i64)
            .tenant(i as u32 % entities)
            .stream(1)
            .schema_hash(0xA5A5)
            .features(&feats)
            .actions(&[(i % 6) as i32])
            .decision_seq(seq)
            .encode_into(&mut buf)
            .unwrap();
        out.push(buf);
        let mut rbuf = Vec::new();
        TapeRecordBuilder::new(RecordKind::Reward, 1_760_000_000_000 + i as i64)
            .tenant(i as u32 % entities)
            .stream(1)
            .actions(&[seq as u32 as i32, (seq >> 32) as u32 as i32])
            .reward(if i % 3 == 0 { 1.0 } else { -0.25 })
            .encode_into(&mut rbuf)
            .unwrap();
        out.push(rbuf);
    }
    out
}

fn score(_rec: &TapeRecordRef<'_>, logits: &[f32], _value: f32, reward: f32) -> f32 {
    let mut best = 0usize;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    if best.is_multiple_of(2) {
        reward
    } else {
        -reward
    }
}

#[test]
fn policy_tape_evaluator_matches_manual_stepping_and_is_zero_alloc_on_repeat() {
    assert_installed();
    let bytes = wrl7_bytes(16, 32, 2, 1.0);
    let tape = lockbox_tape(600, 5, 16);
    let refs: Vec<&[u8]> = tape.iter().map(Vec::as_slice).collect();

    let mut ev =
        PolicyTapeEvaluator::from_bytes_verified(&bytes, 0xA5A5, 16, ComputeBudget::fast())
            .unwrap()
            .with_capacity(8, 1024);
    let rep = ev.evaluate_correlated(&refs, 0, score);
    assert_eq!(rep.decisions_seen, 600);
    assert_eq!(rep.rewards_seen, 600);
    assert_eq!(rep.matched_decisions, 600);
    assert_eq!(ev.entities(), 5);

    // Manual reference: one policy, one state per tenant, step every decision in order.
    let (pol, _) = RuntimePolicy::from_bytes_verified(&bytes, 0xA5A5, 16, false).unwrap();
    let mut states: Vec<_> = (0..5).map(|_| pol.new_state(1)).collect();
    let mut obs = [0.0f32; 16];
    let mut logits = [0.0f32; 6];
    let mut manual = Vec::new();
    for raw in &refs {
        let r = TapeRecordRef::decode(raw).unwrap();
        if r.kind != RecordKind::Decision {
            continue;
        }
        r.copy_features_into(&mut obs);
        let (v, _) = pol
            .step_vector(
                &obs,
                &mut states[r.tenant_id as usize],
                ComputeBudget::fast(),
                &mut logits,
            )
            .unwrap();
        let i = r.decision_seq().unwrap() - 1;
        let reward = if i % 3 == 0 { 1.0 } else { -0.25 };
        manual.push(score(&r, &logits, v, reward));
    }
    let manual_sum = watt_rl_sdk::summarize_episodes(&manual, 0);
    assert!((rep.summary.mean_return - manual_sum.mean_return).abs() < 1e-6);

    // Allocation budget: a repeat evaluation (same entities) performs 0 heap allocations.
    ev.reset_states();
    let (rep2, allocs) = count_allocs(|| ev.evaluate_correlated(&refs, 0, score));
    assert_eq!(
        allocs, 0,
        "repeat PolicyTapeEvaluator::evaluate_correlated must be 0-alloc"
    );
    assert!((rep2.summary.mean_return - rep.summary.mean_return).abs() < 1e-6);
}

/// `cargo test --release -p watt-rl-sdk --test v096_fleet_feedback -- --ignored --nocapture`
#[test]
#[ignore = "release-mode throughput bench"]
fn bench_wrl7_lockbox_eval_before_after() {
    for &(obs, hidden) in &[(32usize, 128usize), (64, 256)] {
        let bytes = wrl7_bytes(obs, hidden, 2, 1.0);
        let n_big = 20_000usize;
        let tape = lockbox_tape(n_big, 64, obs);
        let refs: Vec<&[u8]> = tape.iter().map(Vec::as_slice).collect();

        // Baseline-only: decode + join, no model.
        let t0 = Instant::now();
        let base = watt_rl_sdk::Wt02LockboxEvaluator::evaluate_correlated(&refs, 0, |_, r| r);
        let base_rps = base.matched_decisions as f64 / t0.elapsed().as_secs_f64();

        // BEFORE (per-record model load + fresh state, the pattern found in fleet eval code).
        let n_small = 400usize;
        let small: Vec<&[u8]> = refs[..n_small * 2].to_vec();
        let mut obs_buf = vec![0.0f32; obs];
        let mut logits = vec![0.0f32; 6];
        let t0 = Instant::now();
        let (before, before_allocs) = count_allocs(|| {
            watt_rl_sdk::Wt02LockboxEvaluator::evaluate_correlated(&small, 0, |r, reward| {
                let (pol, _) =
                    RuntimePolicy::from_bytes_verified(&bytes, 0xA5A5, obs, false).unwrap();
                let mut st = pol.new_state(1);
                r.copy_features_into(&mut obs_buf);
                let (v, _) = pol
                    .step_vector(&obs_buf, &mut st, ComputeBudget::fast(), &mut logits)
                    .unwrap();
                score(r, &logits, v, reward)
            })
        });
        let before_rps = before.matched_decisions as f64 / t0.elapsed().as_secs_f64();

        // BEFORE-2 (shared model, but replays the entity's full history per decision).
        let t0 = Instant::now();
        let (pol, _) = RuntimePolicy::from_bytes_verified(&bytes, 0xA5A5, obs, false).unwrap();
        let decisions: Vec<TapeRecordRef<'_>> = small
            .iter()
            .filter_map(|b| TapeRecordRef::decode(b).ok())
            .filter(|r| r.kind == RecordKind::Decision)
            .collect();
        let mut st = pol.new_state(1);
        let mut replay_n = 0usize;
        for (i, d) in decisions.iter().enumerate() {
            st.reset();
            for prev in decisions[..=i]
                .iter()
                .filter(|p| p.tenant_id == d.tenant_id)
            {
                prev.copy_features_into(&mut obs_buf);
                let _ = pol
                    .step_vector(&obs_buf, &mut st, ComputeBudget::fast(), &mut logits)
                    .unwrap();
            }
            replay_n += 1;
        }
        let replay_rps = replay_n as f64 / t0.elapsed().as_secs_f64();

        // AFTER: PolicyTapeEvaluator (load once, per-entity state, one pass).
        let mut ev =
            PolicyTapeEvaluator::from_bytes_verified(&bytes, 0xA5A5, obs, ComputeBudget::fast())
                .unwrap()
                .with_capacity(64, n_big);
        let _ = ev.evaluate_correlated(&refs, 0, score); // warm (allocates entity states once)
        let mut lat = Vec::with_capacity(5);
        let mut after_allocs = 0;
        let mut matched = 0usize;
        for _ in 0..5 {
            ev.reset_states();
            let t0 = Instant::now();
            let (rep, a) = count_allocs(|| ev.evaluate_correlated(&refs, 0, score));
            lat.push(t0.elapsed().as_secs_f64());
            after_allocs += a;
            matched = rep.matched_decisions;
        }
        lat.sort_by(f64::total_cmp);
        let after_rps = matched as f64 / lat[lat.len() / 2];
        let per_rec_ns_p50 = lat[lat.len() / 2] * 1e9 / matched as f64;
        let per_rec_ns_max = lat[lat.len() - 1] * 1e9 / matched as f64;
        eprintln!(
            "[bench v0.9.6] WRL7 obs={obs} H={hidden} L=2 heads=2 | baseline-only {base_rps:.0} rec/s | \
             before(per-record load) {before_rps:.0} rec/s, {:.1} allocs/rec | \
             before(history replay, n={n_small}) {replay_rps:.0} rec/s | \
             after PolicyTapeEvaluator {after_rps:.0} rec/s (p50 {per_rec_ns_p50:.0} ns/rec, max-of-5 {per_rec_ns_max:.0} ns/rec), {} allocs over 5 passes | speedup {:.0}x",
            before_allocs as f64 / before.matched_decisions as f64,
            after_allocs,
            after_rps / before_rps,
        );
        assert_eq!(after_allocs, 0);
    }
}

// ---------------------------------------------------------------------------------------------
// 5. Cartridge extra constructors + truncation (item 13)
// ---------------------------------------------------------------------------------------------

struct TruncWorld {
    t: u32,
    limit: u32,
}

impl TruncWorld {
    fn easy(_seed: u64, _param0: i32) -> Self {
        Self { t: 0, limit: 2 }
    }
}

impl watt_rl_sdk::CartridgeEnv for TruncWorld {
    fn create(_seed: u64, _param0: i32) -> Self {
        Self { t: 0, limit: 5 }
    }
    fn obs_dim(&self) -> usize {
        1
    }
    fn num_actions(&self) -> usize {
        2
    }
    fn reset(&mut self, _rng: &mut Rng, obs_out: &mut [f32]) {
        self.t = 0;
        obs_out[0] = 0.0;
    }
    fn step(&mut self, _action: i32, _rng: &mut Rng, obs_out: &mut [f32]) -> (f32, bool) {
        self.t += 1;
        obs_out[0] = self.t as f32;
        (1.0, false)
    }
    fn step_ext(
        &mut self,
        action: i32,
        rng: &mut Rng,
        obs_out: &mut [f32],
    ) -> watt_rl_sdk::CartridgeStep {
        let (reward, terminated) = self.step(action, rng, obs_out);
        watt_rl_sdk::CartridgeStep {
            reward,
            terminated,
            truncated: self.t >= self.limit,
        }
    }
}

watt_rl_sdk::export_cabi_env!(sdk_v096_trunc_default, TruncWorld);
watt_rl_sdk::export_cabi_env!(sdk_v096_trunc_easy, TruncWorld, TruncWorld::easy);

#[allow(unsafe_code)]
extern "C" {
    fn sdk_v096_trunc_default_create(seed: u64, param0: i32) -> *mut core::ffi::c_void;
    fn sdk_v096_trunc_easy_create(seed: u64, param0: i32) -> *mut core::ffi::c_void;
    fn sdk_v096_trunc_easy_step(
        env: *mut core::ffi::c_void,
        actions: *const i32,
        obs_out: *mut f32,
        reward_out: *mut f32,
        done_out: *mut u8,
    );
    fn sdk_v096_trunc_easy_free(env: *mut core::ffi::c_void);
    fn sdk_v096_trunc_default_free(env: *mut core::ffi::c_void);
}

#[test]
#[allow(unsafe_code)]
fn export_cabi_env_extra_constructor_and_truncation() {
    use watt_rl_sdk::Env;
    // In-process adapter reports truncation separately.
    let mut env = watt_rl_sdk::CartridgeEnvAdapter(TruncWorld::easy(0, 0));
    let mut rng = Rng::from_seed(1);
    let mut obs = [0.0f32];
    assert_eq!(env.step(0, &mut rng, &mut obs), (1.0, false, false));
    assert_eq!(env.step(0, &mut rng, &mut obs), (1.0, false, true));

    // C ABI: the `easy` constructor truncates after 2 steps -> done=1 + auto-reset.
    let (mut rew, mut done) = (0.0f32, 0u8);
    let act = [0i32];
    // SAFETY: valid, correctly sized buffers for the exported C ABI.
    unsafe {
        let d = sdk_v096_trunc_default_create(0, 0);
        assert!(!d.is_null());
        sdk_v096_trunc_default_free(d);
        let e = sdk_v096_trunc_easy_create(0, 0);
        sdk_v096_trunc_easy_step(e, act.as_ptr(), obs.as_mut_ptr(), &mut rew, &mut done);
        assert_eq!(done, 0);
        sdk_v096_trunc_easy_step(e, act.as_ptr(), obs.as_mut_ptr(), &mut rew, &mut done);
        assert_eq!((done, obs[0]), (1, 0.0));
        sdk_v096_trunc_easy_free(e);
    }
}

/// `WATT_BENCH_MODEL=/path/model cargo test --release -p watt-rl-sdk --test v096_fleet_feedback bench_real_checkpoint -- --ignored --nocapture`
#[test]
#[ignore = "needs WATT_BENCH_MODEL"]
fn bench_real_checkpoint_step() {
    let Ok(path) = std::env::var("WATT_BENCH_MODEL") else {
        return;
    };
    let bytes = std::fs::read(&path).unwrap();
    let t0 = Instant::now();
    let (pol, _) = RuntimePolicy::from_bytes_verified(&bytes, 0, 0, false).unwrap();
    eprintln!(
        "[real] load {:?} arch={} in_dim={} heads={}",
        t0.elapsed(),
        pol.arch_name(),
        pol.input_dim(),
        pol.num_heads()
    );
    let mut st = pol.new_state(1);
    let obs = vec![0.1f32; pol.input_dim()];
    let mut buf = vec![0.0f32; 16];
    for loops in [1u8, 2] {
        let budget = ComputeBudget::looped(loops);
        let n = 2000;
        let t0 = Instant::now();
        let ((), allocs) = count_allocs(|| {
            for _ in 0..n {
                pol.step_vector(&obs, &mut st, budget, &mut buf).unwrap();
                for h in 1..pol.num_heads() {
                    let d = pol.head_output_dim(h).unwrap();
                    pol.head_logits(h, &st, &mut buf[..d]).unwrap();
                }
            }
        });
        let ns = t0.elapsed().as_nanos() as f64 / n as f64;
        eprintln!(
            "[real] loops={loops}: {ns:.0} ns/rec ({:.0} rec/s), allocs/rec={:.2}",
            1e9 / ns,
            allocs as f64 / n as f64
        );
        let t0 = Instant::now();
        for _ in 0..200 {
            let _ = pol.new_state(1);
        }
        eprintln!(
            "[real] new_state: {:.0} ns",
            t0.elapsed().as_nanos() as f64 / 200.0
        );
    }
}

#[test]
fn champion_meta_keeps_lockbox_and_live_scores_separate() {
    use watt_rl_sdk::{ChampionScores, LcbGate, LineagePromote};
    let dir = tmp_dir("meta");
    let store = ChampionStore::open(dir.join("champ")).unwrap();
    let cfg = AutoRetrainConfig::default_for("shreddys", "repo");
    let cand = wrl7_bytes(8, 16, 1, 1.0);
    let exp = ExperimentRecord::new(
        "shreddys",
        "daily",
        "revenue",
        "r1",
        ExperimentVerdict::Held,
        "",
        0.829941,
        0.8,
        Some(1.0),
        MetricDirection::HigherIsBetter,
        "lockbox_r2",
    );
    let cand_r = vec![1.0f32; 64];
    let inc_r = vec![0.0f32; 64];
    let (out, _, _) = store
        .promote_if_better_with_lineage(
            &cfg,
            &LineagePromote {
                candidate_bytes: &cand,
                candidate_returns: &cand_r,
                incumbent_returns: &inc_r,
                gate: &LcbGate::default(),
                experiment: &exp,
                lineage_dir: Some(&dir.join("lineage")),
            },
        )
        .unwrap();
    assert!(matches!(out, PromoteOutcome::Promoted { .. }));
    let m = store.read_meta().unwrap();
    assert_eq!(m.scores.lockbox_score, Some(0.829941));
    assert_eq!(m.scores.paired_delta_mean, Some(1.0));
    assert_eq!(m.scores.live_score, None);
    assert_eq!(
        m.comparable_lockbox_score("lockbox_r2", MetricDirection::HigherIsBetter),
        Some(0.829941)
    );
    assert_eq!(
        m.comparable_lockbox_score("rolling_live_r2", MetricDirection::HigherIsBetter),
        None
    );
    assert_eq!(
        m.comparable_lockbox_score("lockbox_r2", MetricDirection::LowerIsBetter),
        None
    );

    // A rolling live score lands in its own field; lockbox score and generation are untouched.
    let gen = store.champion_generation();
    store.record_live_score(0.817673).unwrap();
    let m2 = store.read_meta().unwrap();
    assert_eq!(m2.scores.live_score, Some(0.817673));
    assert_eq!(m2.scores.lockbox_score, Some(0.829941));
    assert!(m2.live_score_ts_ms.is_some());
    assert_eq!(store.champion_generation(), gen);
    let mut seen = gen;
    assert!(
        store.poll_reload(&mut seen).is_none(),
        "live-score updates must not hot-reload"
    );

    // Legacy meta: an untyped `score` is never treated as a lockbox score.
    std::fs::write(
        store.meta_path(),
        r#"{"generation":3,"filename":"champion.wrl6","bytes":10,"score":0.817673}"#,
    )
    .unwrap();
    let legacy = store.read_meta().unwrap();
    assert_eq!(legacy.legacy_score, Some(0.817673));
    assert_eq!(legacy.scores.lockbox_score, None);

    // Typed install via ChampionScores::lockbox.
    store
        .install_verified_champion_scored(
            &cand,
            &ChampionScores::lockbox(0.9, "lockbox_r2", MetricDirection::HigherIsBetter),
            None,
        )
        .unwrap();
    assert_eq!(
        store.read_meta().unwrap().scores.metric.as_deref(),
        Some("lockbox_r2")
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn exploration_sample_and_propensity_are_zero_alloc() {
    assert_installed();
    let eg = watt_rl_sdk::ExplorationPolicy::new(0.7, 0.15);
    let logits = [0.2f32, -1.0, 1.5, 0.0, 0.3, 2.2];
    let mut rng = Rng::from_seed(3);
    let ((), allocs) = count_allocs(|| {
        for _ in 0..1000 {
            let (a, p) = eg.sample(&logits, &mut rng);
            assert!(p > 0.0 && (eg.propensity(&logits, a) - p).abs() < 1e-6);
        }
    });
    assert_eq!(allocs, 0);
}

#[test]
fn clip_feedback_freeze_flag_strict_gate_scores_accessor_and_notes() {
    use watt_rl_sdk::{training_freeze_from, LookaheadResult};
    // Freeze switch.
    let home = tmp_dir("freeze_home");
    assert!(!training_freeze_from(None, Some(&home)));
    assert!(training_freeze_from(Some("1"), Some(&home)));
    assert!(training_freeze_from(Some(" TRUE "), None));
    assert!(!training_freeze_from(Some("0"), Some(&home)));
    std::fs::create_dir_all(home.join(".area21")).unwrap();
    // Per-project freeze (v0.9.9): env list or ~/.area21/training_freeze.d/<slug>.
    use watt_rl_sdk::training_freeze_for;
    assert!(training_freeze_for(
        Some("asg-glass"),
        Some("quant, asg-glass"),
        Some(&home)
    ));
    assert!(!training_freeze_for(
        Some("clip-rl"),
        Some("quant, asg-glass"),
        Some(&home)
    ));
    assert!(
        !training_freeze_from(Some("quant"), Some(&home)),
        "a project list is not fleet-wide"
    );
    std::fs::create_dir_all(home.join(".area21/training_freeze.d")).unwrap();
    std::fs::write(home.join(".area21/training_freeze.d/quant"), b"").unwrap();
    assert!(training_freeze_for(Some("Quant"), None, Some(&home)));
    assert!(!training_freeze_for(Some("asg-glass"), None, Some(&home)));
    assert!(!training_freeze_from(None, Some(&home)));
    // The fleet marker freezes everything, notes and all.
    std::fs::write(home.join(".area21/TRAINING_FREEZE"), b"harrison 2026-12-04").unwrap();
    assert!(training_freeze_from(None, Some(&home)));
    assert!(training_freeze_for(Some("asg-glass"), None, Some(&home)));

    // try_promote_with_gate now requires a strict beat over the re-scored incumbent.
    let dir = tmp_dir("gate_strict");
    let store = ChampionStore::open(&dir).unwrap();
    let cfg = AutoRetrainConfig::default_for("clip", "repo");
    let up = MetricDirection::HigherIsBetter;
    assert!(matches!(
        store
            .try_promote_with_gate(&cfg, b"g24", 0.8877, None, up, || true)
            .unwrap(),
        PromoteOutcome::Promoted { .. }
    ));
    // Clip WM gen 25 (0.8756) < gen 24 (0.8877): rejected even though the domain gate passes.
    assert_eq!(
        store
            .try_promote_with_gate(&cfg, b"g25", 0.8756, Some(0.8877), up, || true)
            .unwrap(),
        PromoteOutcome::RejectedDidNotBeatChampion
    );
    assert!(store
        .try_promote_with_gate(&cfg, b"g25", 0.9, None, up, || true)
        .is_err());

    // LookaheadResult::scores() is clamped to what was evaluated.
    let r = LookaheadResult::default();
    assert!(r.scores().is_empty());

    // Free-text notes round-trip through the ledger.
    let rec = rec("clip", "world_model", ExperimentVerdict::Rejected, 0.5)
        .with_job_id("1796358492940007")
        .with_arch("deltanet")
        .with_notes("invalid: eval zero-fill + loops ignored");
    let back = parse_record_line(&rec.to_json_line()).unwrap();
    assert_eq!(
        back.notes.as_deref(),
        Some("invalid: eval zero-fill + loops ignored")
    );
    assert_eq!(back.job_id.as_deref(), Some("1796358492940007"));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&home);
}
