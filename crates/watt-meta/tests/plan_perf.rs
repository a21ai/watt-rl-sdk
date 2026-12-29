//! Sweep planning cost (#73): Mission Control plans one sweep from the heuristic's plan
//! (`plan_with`, `select_logged`, `candidate_sets_json`), Meta's shadow scores (`meta_scores`)
//! and Meta's factored proposals (`Proposer`, a few draws per Meta slot), all over the whole
//! ledger. The planned sweep is pinned bit for bit, and the work per sweep is bounded.
mod support;
use support::synthetic;
use watt_alloc_count::{assert_installed, count, Counting};
use watt_rl_sdk::meta_rank::Available;
use watt_rl_sdk::meta_rank::{meta_scores, records, Proposer};

/// Every knob available: the draws as before availability gated them.
const SIM: Available = Available {
    simulator: true,
    muon: false,
    refs: false,
};
use watt_rl_sdk::planner::{self as meta, PlanInputs, SweepBudget};
use watt_rl_sdk::rng::Rng;
use watt_rl_sdk::schema::TrainJobSpec;
use watt_rl_sdk::wire::{LedgerRow, Verdict};

#[global_allocator]
static A: Counting = Counting::SYSTEM;

/// `copies` of the synthetic ledger as separate projects (`p-a-3`, ...), interleaved in time;
/// every odd copy's jobs are packed (four candidates per job, as Mission Control packs small
/// sweeps).
fn scaled(copies: usize) -> Vec<LedgerRow> {
    let base = synthetic();
    let mut rows = Vec::with_capacity(base.len() * copies * 4);
    for i in 0..copies {
        for r in &base {
            let mut r = r.clone();
            r.project = format!("{}-{i}", r.project);
            r.job_id = r.job_id.map(|j| format!("{j}-{i}"));
            r.ts_ms += i64::try_from(i).unwrap_or(0);
            if i % 2 == 1 {
                for c in 0..4 {
                    let mut p = r.clone();
                    p.candidate = Some(format!("c{c}"));
                    rows.push(p);
                }
            } else {
                rows.push(r);
            }
        }
    }
    rows
}

/// One sweep of `model` as Mission Control plans it (K = 4, half of them Meta's): every output
/// a sweep logs, as one string (floats by their bits).
fn sweep(rows: &[LedgerRow], model: &str, seed: u64) -> String {
    let (project, name) = model.split_once('/').unwrap();
    let mine: Vec<LedgerRow> = rows
        .iter()
        .filter(|r| r.project == project && r.model == name)
        .cloned()
        .collect();
    let history = meta::outcomes_from_rows(&mine);
    let base = mine
        .iter()
        .filter(|r| r.verdict == Some(Verdict::Promoted))
        .max_by_key(|r| r.ts_ms)
        .and_then(|r| TrainJobSpec::from_json(r.job_spec.as_deref()?).ok())
        .unwrap();
    let inputs = PlanInputs {
        act_teacher: true,
        ..PlanInputs::default()
    };
    let planned = meta::plan_with(&base, &history, None, inputs);
    let base = meta::refresh_base(&base, None, false);
    let (spec, champion) = meta_model(rows);
    let mut out = String::new();
    let mut rng = Rng::from_seed(seed);
    let proposer = Proposer::new(&spec, &spec, &champion, rows, model, &base, SIM).unwrap();
    for _ in 0..3 {
        let p = proposer.draw(&mut rng);
        out.push_str(&p.features.to_json());
        out.push_str(&format!("{:x}", p.propensity.to_bits()));
        for q in &p.propensities {
            out.push_str(&format!(",{:x}", q.to_bits()));
        }
    }
    let budget = SweepBudget { max_jobs: 2, seed };
    for p in meta::select_logged(&planned, budget) {
        out.push_str(&p.to_json());
    }
    for (name, set) in meta::candidate_sets_json(&planned, budget) {
        out.push_str(&name);
        out.push_str(&set);
    }
    let features: Vec<_> = planned.iter().map(|p| p.features.clone()).collect();
    for s in meta_scores(&spec, &spec, &champion, rows, model, &features).unwrap() {
        out.push_str(&format!(",{:x}", s.to_bits()));
    }
    for p in &planned {
        out.push_str(&p.to_json());
    }
    out
}

/// watt-meta's spec built from `rows` and a synthetic champion of its shape.
fn meta_model(rows: &[LedgerRow]) -> (watt::ProjectSpec, Vec<u8>) {
    let ev = watt::ledger::runs(rows);
    let dir = std::env::temp_dir().join(format!("watt_meta_plan_perf_{}", std::process::id()));
    let (spec, _) = watt_meta::project(&ev).build_local(&dir).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let champion = watt_rl_sdk::mind::synthetic_champion(&spec, &[]);
    (spec, champion)
}

/// The planned sweep, the ledger stream it replays and Meta's draws are the ones the planner
/// gave before #73's speed-up (pinned: same seed, same bits). Re-pinned from
/// (0xf57b_9b8f_d711_9d14, 0x330e_6f91_645a_2121) by removing `RunRecord::next` (the stream's
/// `Debug` text loses the field; the spec loses its slots, so a new synthetic champion scores).
/// Then from 3869b0fe43d2de58 the sweep moved only by Meta's draws: sampled from the
/// champion's own policy (each factor by its softmax), was ε-greedy at the spec's
/// `explore_eps` (0.3); the stream is unchanged. Then from 62f3c257a6937529 the stream moved
/// only because retired `heuristic_p_beat` / `heuristic_elo_gain` stay `None` (the sweep is
/// unchanged). Then from 4ce4789b3e460714 the sweep moved only because `halting` was removed
/// from `ConfigFeatures` / `plan_grid` (the stream hash is unchanged). Then from 25c620807c88cf2e
/// the sweep moved only because default model artifacts switched from `.wrl6` to `.safetensors`
/// and retired `Wt02TrainConfig` fields were dropped from `base_job` (stream hash unchanged).
/// Then from ec96bb1840202182 the sweep moved only because `plan_grid` couples `lr` with
/// `Feature::Larger` and `batch_size` ×2/÷2 and adds `distill_ft_of` (stream hash unchanged).
/// Then from b3aaf051246b92d4 the sweep moved only because `wt02.sim` now allows pure `deltanet`
/// (`attn_every == 0`) alongside `mingru` (stream hash unchanged).
/// Then from 99e0aa49e02d5240 the sweep moved only because `plan_grid` adds the `Feature::Jepa`
/// toggle arm (`jepa_weight = 0.1`, stream hash unchanged).
/// Then from a0da59a0fc65235d the sweep moved only because `plan_with` adds the Born-Again
/// Closed-Loop RL candidate (`distill_sim_of`: `distill_from + sim=true`) when both
/// `simulator_available` and `teacher_checkpoint` are present (stream hash unchanged).
#[test]
fn a_planned_sweep_is_pinned() {
    let rows = scaled(2);
    let stream = format!("{:?}", records(&rows));
    let got = (
        watt_rl_sdk::fnv1a_64(stream.as_bytes()),
        watt_rl_sdk::fnv1a_64(sweep(&rows, "p-a-1/Alpha", 7).as_bytes()),
    );
    assert_eq!(
        got,
        (0xe040_b02a_bffb_5ef1, 0xad9b_4bfb_bc40_d263),
        "{got:x?}"
    );
}

/// Replaying the ledger parses each row once and fits the heuristic's priors once per job, not
/// per run or per history prefix (#73: re-parsing every job spec for every job and refitting
/// per run made one `propose` take 5 s on the live ledger).
#[test]
fn replaying_the_ledger_stays_within_its_allocation_budget() {
    let rows = scaled(2);
    assert_installed();
    let n = count(|| records(&rows)).1;
    // Measured 648,519 (4,553,872 before #73).
    const BUDGET: u64 = 700_000;
    assert!(n <= BUDGET, "{n} allocations > {BUDGET}");
}

/// The cost of planning one sweep on a live-sized ledger (4 copies: 1,200 rows and outcomes
/// across 12 models, half of them packed; the live one has 1,922 rows and 962 outcomes), with
/// Mission Control's largest K (16: 8 Meta slots, up to 24 draws). `cargo test --release -p watt-meta --test plan_perf -- --ignored`.
#[test]
#[ignore = "timing: run in release"]
fn planning_a_sweep_is_cheap() {
    let rows = scaled(4);
    let model = "p-a-1/Alpha";
    let (spec, champion) = meta_model(&rows);
    let base = TrainJobSpec::from_json(rows[0].job_spec.as_deref().unwrap()).unwrap();
    let mut ms = Vec::new();
    for seed in 0..5 {
        let t = std::time::Instant::now();
        let _ = sweep(&rows, model, seed);
        let proposer = Proposer::new(&spec, &spec, &champion, &rows, model, &base, SIM).unwrap();
        let mut rng = Rng::from_seed(seed);
        for _ in 0..24 {
            let _ = proposer.draw(&mut rng);
        }
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(f64::total_cmp);
    let p50 = ms[ms.len() / 2];
    // Baseline p50 640 ms (release, Apple M-series); 76 s before #73 (24 proposer calls, each replaying the ledger).
    const BUDGET_MS: f64 = 3.0 * 640.0;
    eprintln!("p50 {p50:.0} ms");
    assert!(p50 <= BUDGET_MS, "p50 {p50:.0} ms > {BUDGET_MS:.0} ms");
}
