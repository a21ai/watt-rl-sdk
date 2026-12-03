//! Integration tests for `watt-rl-sdk`:
//! 1. `export_watt_cabi!` and `export_watt_cabi_multi!` FFI symbol export & runtime behavior.
//! 2. Bit-exact `MinGruPolicy` parity (v5 JSON, flat/nested JSON, raw `.bin`, multi-layer recurrent).
//! 3. Strict 0-allocation hot-path verification via a thread-local counting `#[global_allocator]`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use watt_rl_sdk::{
    expected_bin_f32_count, export_watt_cabi, export_watt_cabi_multi, export_watt_ppo_cabi,
    export_watt_ppo_cabi_multi, Env, EnvSpec, EpisodeStats, MinGruPolicy, MinGruState,
    MultiActionEnv, Rng, SplitKind, TapeSplit, VecEnv, WattLog,
};

// ---------------------------------------------------------------------------
// Zero-dependency thread-local counting global allocator for hot-path tests
// ---------------------------------------------------------------------------

struct CountingAlloc;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ARMED.with(Cell::get) {
            ALLOCS.with(|c| c.set(c.get() + 1));
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ARMED.with(Cell::get) {
            ALLOCS.with(|c| c.set(c.get() + 1));
        }
        System.realloc(ptr, layout, new_size)
    }
}

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, u64) {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let out = f();
    ARMED.with(|a| a.set(false));
    let n = ALLOCS.with(Cell::get);
    (out, n)
}

// ---------------------------------------------------------------------------
// Sample discrete Env + OnceLock shared tape + export_watt_cabi!
// ---------------------------------------------------------------------------

static SHARED_TAPE: OnceLock<Arc<Vec<f32>>> = OnceLock::new();

struct CounterEnv {
    tape: Arc<Vec<f32>>,
    start: usize,
    end: usize,
    step_idx: usize,
    ep_ret: f32,
}

impl Env for CounterEnv {
    fn spec(&self) -> EnvSpec {
        EnvSpec {
            obs_dim: 4,
            num_actions: 3,
        }
    }

    fn reset(&mut self, rng: &mut Rng, obs: &mut [f32]) {
        self.step_idx = 0;
        self.ep_ret = 0.0;
        let len = (self.end - self.start).max(1);
        let idx = self.start + rng.next_usize(len);
        obs[0] = self.tape[idx];
        obs[1] = 0.0;
        obs[2] = self.start as f32;
        obs[3] = self.end as f32;
    }

    fn step(&mut self, action: i32, _rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool) {
        self.step_idx += 1;
        let rew = (action as f32) * 0.5;
        self.ep_ret += rew;
        obs[0] = self.tape[self.start + (self.step_idx % (self.end - self.start).max(1))];
        obs[1] = self.step_idx as f32;
        obs[2] = action as f32;
        obs[3] = self.ep_ret;
        let done = self.step_idx >= 5;
        (rew, done, false)
    }

    fn episode_stats(&self) -> EpisodeStats {
        EpisodeStats::with_score(
            self.ep_ret * 2.0,
            self.ep_ret,
            self.step_idx as u32,
            [1.0, 2.0, 3.0, 4.0],
        )
    }
}

fn make_counter_env(_seed: u64, _env_id: i32, _num_envs: i32, param0: i32) -> CounterEnv {
    let tape = SHARED_TAPE
        .get_or_init(|| Arc::new((0..100).map(|i| i as f32 * 0.01).collect()))
        .clone();
    let range = TapeSplit::DEFAULT.bounds_for_param0(tape.len(), param0);
    CounterEnv {
        tape,
        start: range.start,
        end: range.end,
        step_idx: 0,
        ep_ret: 0.0,
    }
}

export_watt_cabi!(sdk_test_env, CounterEnv, make_counter_env);

// ---------------------------------------------------------------------------
// Sample MultiDiscrete Env + export_watt_cabi_multi!
// ---------------------------------------------------------------------------

struct MultiHeadEnv {
    step_idx: u32,
    ep_ret: f32,
}

impl MultiActionEnv for MultiHeadEnv {
    fn obs_dim(&self) -> usize {
        6
    }

    fn num_action_heads(&self) -> usize {
        4
    }

    fn reset(&mut self, _rng: &mut Rng, obs: &mut [f32]) {
        self.step_idx = 0;
        self.ep_ret = 0.0;
        obs.fill(0.25);
    }

    fn step(&mut self, actions: &[i32], _rng: &mut Rng, obs: &mut [f32]) -> (f32, bool, bool) {
        self.step_idx += 1;
        let sum: i32 = actions.iter().sum();
        let rew = sum as f32 * 0.1;
        self.ep_ret += rew;
        for (i, slot) in obs.iter_mut().enumerate() {
            *slot = if i < actions.len() {
                actions[i] as f32
            } else {
                self.ep_ret
            };
        }
        (rew, self.step_idx >= 3, false)
    }

    fn episode_stats(&self) -> EpisodeStats {
        EpisodeStats::from_return(self.ep_ret, self.step_idx, [0.5, 1.5, 2.5, 3.5])
    }
}

fn make_multi_env(_seed: u64, _env_id: i32, _num_envs: i32, _param0: i32) -> MultiHeadEnv {
    MultiHeadEnv {
        step_idx: 0,
        ep_ret: 0.0,
    }
}

export_watt_cabi_multi!(sdk_multi_env, MultiHeadEnv, make_multi_env);

fn make_ppo_counter_env(seed: u64, param0: i32) -> CounterEnv {
    make_counter_env(seed, 0, 1, param0)
}

export_watt_ppo_cabi!(sdk_ppo_env, CounterEnv, make_ppo_counter_env);

fn make_ppo_multi_env(seed: u64, param0: i32) -> MultiHeadEnv {
    make_multi_env(seed, 0, 1, param0)
}

export_watt_ppo_cabi_multi!(sdk_ppo_multi_env, MultiHeadEnv, make_ppo_multi_env);

extern "C" {
    fn sdk_test_env_create(seed: u64, env_id: i32, num_envs: i32, param0: i32) -> *mut c_void;
    fn sdk_test_env_free(handle: *mut c_void);
    fn sdk_test_env_reset(handle: *mut c_void, obs_out: *mut f32);
    fn sdk_test_env_step(
        handle: *mut c_void,
        actions: *const f32,
        obs_out: *mut f32,
        rew_out: *mut f32,
        term_out: *mut f32,
        log_out: *mut WattLog,
    );

    fn sdk_multi_env_create(seed: u64, env_id: i32, num_envs: i32, param0: i32) -> *mut c_void;
    fn sdk_multi_env_free(handle: *mut c_void);
    fn sdk_multi_env_reset(handle: *mut c_void, obs_out: *mut f32);
    fn sdk_multi_env_step(
        handle: *mut c_void,
        actions: *const f32,
        obs_out: *mut f32,
        rew_out: *mut f32,
        term_out: *mut f32,
        log_out: *mut WattLog,
    );

    // Exact native `watt-train ppo-cabi` (`crates/train/src/ppo_cabi.rs:188-191`) ABI:
    fn sdk_ppo_env_create(seed: u64, param0: i32) -> *mut c_void;
    fn sdk_ppo_env_free(env: *mut c_void);
    fn sdk_ppo_env_reset(env: *mut c_void, obs_out: *mut f32);
    fn sdk_ppo_env_step(
        env: *mut c_void,
        actions: *const i32,
        obs_out: *mut f32,
        reward_out: *mut f32,
        done_out: *mut u8,
    );

    // MultiDiscrete `watt-train ppo-cabi --act-sizes 2,2,2,2` ABI:
    fn sdk_ppo_multi_env_create(seed: u64, param0: i32) -> *mut c_void;
    fn sdk_ppo_multi_env_free(env: *mut c_void);
    fn sdk_ppo_multi_env_reset(env: *mut c_void, obs_out: *mut f32);
    fn sdk_ppo_multi_env_step(
        env: *mut c_void,
        actions: *const i32,
        obs_out: *mut f32,
        reward_out: *mut f32,
        done_out: *mut u8,
    );
}

#[test]
fn ppo_cabi_multi_export_matches_watt_train_abi_and_is_zero_alloc() {
    type CreateFn = unsafe extern "C" fn(u64, i32) -> *mut c_void;
    type FreeFn = unsafe extern "C" fn(*mut c_void);
    type ResetFn = unsafe extern "C" fn(*mut c_void, *mut f32);
    type StepFn = unsafe extern "C" fn(*mut c_void, *const i32, *mut f32, *mut f32, *mut u8);

    let create: CreateFn = sdk_ppo_multi_env_create;
    let free: FreeFn = sdk_ppo_multi_env_free;
    let reset: ResetFn = sdk_ppo_multi_env_reset;
    let step: StepFn = sdk_ppo_multi_env_step;

    unsafe {
        let env = create(99, SplitKind::Train.as_param0());
        assert!(!env.is_null());

        let mut obs = [0.0f32; 6];
        let mut reward = 0.0f32;
        let mut done = 0u8;
        let actions = [1i32, 0, 1, 1]; // sum = 3.0

        let ((), allocs) = count_allocs(|| {
            reset(env, obs.as_mut_ptr());
            assert_eq!(obs, [0.25; 6]);

            // MultiHeadEnv terminates on step 3 and auto-resets.
            for s in 1..=3 {
                step(
                    env,
                    actions.as_ptr(),
                    obs.as_mut_ptr(),
                    &mut reward as *mut f32,
                    &mut done as *mut u8,
                );
                assert!((reward - 0.3).abs() < 1e-6);
                if s < 3 {
                    assert_eq!(done, 0);
                    assert_eq!(obs[0], 1.0);
                    assert_eq!(obs[1], 0.0);
                    assert_eq!(obs[2], 1.0);
                    assert_eq!(obs[3], 1.0);
                } else {
                    assert_eq!(done, 1);
                    // Auto-reset fills obs back to 0.25.
                    assert_eq!(obs, [0.25; 6]);
                }
            }
        });
        assert_eq!(
            allocs, 0,
            "export_watt_ppo_cabi_multi! hot path must perform 0 heap allocs"
        );
        free(env);
    }
}

#[test]
fn ppo_cabi_export_matches_watt_train_abi_and_is_zero_alloc() {
    // Explicit function-pointer casts matching `watt-train` `crates/train/src/ppo_cabi.rs:188-191`.
    type CreateFn = unsafe extern "C" fn(u64, i32) -> *mut c_void;
    type FreeFn = unsafe extern "C" fn(*mut c_void);
    type ResetFn = unsafe extern "C" fn(*mut c_void, *mut f32);
    type StepFn = unsafe extern "C" fn(*mut c_void, *const i32, *mut f32, *mut f32, *mut u8);

    let create: CreateFn = sdk_ppo_env_create;
    let free: FreeFn = sdk_ppo_env_free;
    let reset: ResetFn = sdk_ppo_env_reset;
    let step: StepFn = sdk_ppo_env_step;

    unsafe {
        let env = create(42, SplitKind::Val.as_param0());
        assert!(!env.is_null());

        let mut obs = [0.0f32; 4];
        let mut reward = 0.0f32;
        let mut done = 0u8;
        let action: i32 = 2;

        let ((), allocs) = count_allocs(|| {
            reset(env, obs.as_mut_ptr());
            assert_eq!(obs[2], 60.0);
            assert_eq!(obs[3], 80.0);

            // CounterEnv terminates on step 5 and auto-resets.
            for s in 1..=5 {
                step(
                    env,
                    &action as *const i32,
                    obs.as_mut_ptr(),
                    &mut reward as *mut f32,
                    &mut done as *mut u8,
                );
                assert!((reward - 1.0).abs() < 1e-6);
                if s < 5 {
                    assert_eq!(done, 0);
                } else {
                    assert_eq!(done, 1);
                    // Auto-reset must have reset step_idx (obs[1] == 0.0)
                    assert_eq!(obs[1], 0.0);
                }
            }
        });
        assert_eq!(allocs, 0, "export_watt_ppo_cabi! hot path must be 0-alloc");
        free(env);
    }
}

#[test]
fn counting_allocator_is_active() {
    let (_v, n) = count_allocs(|| Vec::<u8>::with_capacity(64));
    assert!(n >= 1, "counting allocator must observe heap allocations");
}

#[test]
fn cabi_discrete_and_multi_export_zero_alloc_hot_path() {
    unsafe {
        // Test param0=1 (Val split: 60..80)
        let h = sdk_test_env_create(42, 0, 1, SplitKind::Val.as_param0());
        assert!(!h.is_null());

        let mut obs = [0.0f32; 4];
        let mut rew = 0.0f32;
        let mut term = 0.0f32;
        let mut log = WattLog::default();
        let act = 2.0f32;

        let ((), allocs) = count_allocs(|| {
            sdk_test_env_reset(h, obs.as_mut_ptr());
            assert_eq!(obs[2], 60.0);
            assert_eq!(obs[3], 80.0);
            for _ in 0..10 {
                sdk_test_env_step(h, &act, obs.as_mut_ptr(), &mut rew, &mut term, &mut log);
            }
        });
        assert_eq!(allocs, 0, "C-ABI discrete reset/step must perform 0 allocs");
        assert_eq!(log.n, 2.0);
        assert!((log.episode_return - 10.0).abs() < 1e-5);
        assert!((log.score - 20.0).abs() < 1e-5);
        assert_eq!(log.episode_length, 10.0);
        assert_eq!(log.metric0, 2.0);
        assert_eq!(log.metric3, 8.0);
        sdk_test_env_free(h);

        // Test MultiDiscrete export
        let hm = sdk_multi_env_create(7, 1, 4, 0);
        assert!(!hm.is_null());
        let mut mobs = [0.0f32; 6];
        let mut mlog = WattLog::default();
        let macts = [1.0f32, 2.0, 0.0, 3.0];

        let ((), mallocs) = count_allocs(|| {
            sdk_multi_env_reset(hm, mobs.as_mut_ptr());
            for _ in 0..6 {
                sdk_multi_env_step(
                    hm,
                    macts.as_ptr(),
                    mobs.as_mut_ptr(),
                    &mut rew,
                    &mut term,
                    &mut mlog,
                );
            }
        });
        assert_eq!(mallocs, 0, "C-ABI multi reset/step must perform 0 allocs");
        assert_eq!(mlog.n, 2.0);
        assert!((mlog.episode_return - 3.6).abs() < 1e-5);
        assert!((mlog.score - 3.6).abs() < 1e-5);
        sdk_multi_env_free(hm);
    }
}

#[test]
fn vec_env_step_all_is_zero_alloc() {
    let envs = (0..8)
        .map(|i| make_counter_env(99, i, 8, 0))
        .collect::<Vec<_>>();
    let mut vec_env = VecEnv::new(envs, 99);
    let actions = [1i32; 8];

    let ((), allocs) = count_allocs(|| {
        for _ in 0..20 {
            vec_env.step_all(&actions);
        }
    });
    assert_eq!(allocs, 0, "VecEnv::step_all must perform 0 heap allocs");
    assert_eq!(vec_env.completed_episodes, 32);
}

#[test]
fn mingru_bin_json_parity_and_zero_alloc_hot_path() {
    let obs_dim = 6usize;
    let hidden = 8usize;
    let num_layers = 2usize;
    let num_actions = 18usize; // e.g. [6, 5, 3, 4]
    let head_sizes = [6usize, 5, 3, 4];

    let mut rng = Rng::from_seed(2026);
    let total_f32 = expected_bin_f32_count(obs_dim, hidden, num_layers, num_actions);
    let raw: Vec<f32> = (0..total_f32)
        .map(|_| (rng.next_f32() - 0.5) * 0.6)
        .collect();
    let bytes: Vec<u8> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();

    let pol_bin = MinGruPolicy::from_bin_bytes(&bytes, obs_dim, hidden, num_layers, num_actions)
        .expect("load .bin");

    // Build equivalent v5 JSON string and verify identical inference.
    let fmt_vec = |xs: &[f32]| -> String {
        let inner: Vec<String> = xs.iter().map(|v| format!("{v:.9}")).collect();
        format!("[{}]", inner.join(","))
    };
    let n_enc = hidden * obs_dim;
    let n_dec = num_actions * hidden;
    let n_layer = 3 * hidden * hidden;
    let w_enc = &raw[0..n_enc];
    let w_dec = &raw[n_enc..n_enc + n_dec];
    let mingru_start = n_enc + n_dec + hidden;
    let l0 = &raw[mingru_start..mingru_start + n_layer];
    let l1 = &raw[mingru_start + n_layer..mingru_start + 2 * n_layer];
    let json_text = format!(
        r#"{{"version":5,"arch":"puffer4_mingru","frames_seen":123456,"unified":{{"arch":"puffer4_mingru","obs_dim":{obs_dim},"hidden":{hidden},"num_layers":{num_layers},"num_actions":{num_actions},"w_enc":{},"w_mingru":[{},{}],"w_dec":{}}}}}"#,
        fmt_vec(w_enc),
        fmt_vec(l0),
        fmt_vec(l1),
        fmt_vec(w_dec),
    );
    let pol_json = MinGruPolicy::from_json_str(&json_text).expect("load v5 json");
    assert_eq!(pol_json.frames_seen, 123_456);

    let mut st_bin = MinGruState::new(&pol_bin);
    let mut st_json = MinGruState::new(&pol_json);
    let mut obs = [0.0f32; 6];
    let mut sample_rng = Rng::from_seed(77);

    let ((), allocs) = count_allocs(|| {
        for step in 0..16 {
            for (j, slot) in obs.iter_mut().enumerate() {
                *slot = ((step * 7 + j * 3) as f32).sin() * 0.8;
            }
            let logits_b = pol_bin.forward_step(&obs, &mut st_bin);
            let logits_j = pol_json.forward_step(&obs, &mut st_json);
            for k in 0..num_actions {
                assert!(
                    (logits_b[k] - logits_j[k]).abs() < 1e-6,
                    "step {step} logit {k}: bin={} json={}",
                    logits_b[k],
                    logits_j[k]
                );
            }
            assert!(pol_bin.value(&st_bin).is_some());
            assert!(pol_json.value(&st_json).is_none());

            let _ = pol_bin.act_greedy(&obs, &mut st_bin);
            let _ = pol_json.act_greedy(&obs, &mut st_json);
            let a_bin = pol_bin.act_multi_greedy(&obs, &head_sizes, &mut st_bin);
            let a_json = pol_json.act_multi_greedy(&obs, &head_sizes, &mut st_json);
            assert_eq!(a_bin, a_json);

            let (best_b, probs_b) = pol_bin.predict_probs(&obs, &mut st_bin);
            let (best_j, probs_j) = pol_json.predict_probs(&obs, &mut st_json);
            assert_eq!(best_b, best_j);
            let sum: f32 = probs_b.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
            for k in 0..num_actions {
                assert!((probs_b[k] - probs_j[k]).abs() < 1e-6);
            }
            let sampled = pol_bin.sample(&obs, &mut sample_rng, 0.8, &mut st_bin);
            assert!(sampled < num_actions);
            let _ = pol_json.sample(&obs, &mut Rng::from_seed(77), 0.8, &mut st_json);
            // Keep both states synchronized after sample() steps
            st_bin.reset();
            st_json.reset();
        }
    });
    assert_eq!(
        allocs, 0,
        "MinGruPolicy hot path (forward/act/multi/probs/sample) must perform 0 allocs"
    );
}

#[test]
fn mingru_reference_golden_values_for_cross_lang_parity() {
    // Deterministic small network (obs=3, H=4, L=2, A=3) matching `test_watt_rl_mingru.mjs`.
    let obs_dim = 3;
    let hidden = 4;
    let num_layers = 2;
    let num_actions = 3;

    let w_enc: Vec<f32> = (0..hidden * obs_dim)
        .map(|i| ((i as f32 * 0.37).sin()) * 0.5)
        .collect();
    let w_mingru: Vec<Vec<f32>> = (0..num_layers)
        .map(|l| {
            (0..3 * hidden * hidden)
                .map(|i| (((l * 100 + i) as f32 * 0.29).cos()) * 0.35)
                .collect()
        })
        .collect();
    let w_dec: Vec<f32> = (0..num_actions * hidden)
        .map(|i| ((i as f32 * 0.53).sin()) * 0.6)
        .collect();

    let policy = MinGruPolicy::from_weights(
        obs_dim,
        hidden,
        num_layers,
        num_actions,
        w_enc,
        w_mingru,
        w_dec,
    )
    .expect("valid weights");
    let mut state = policy.new_state();

    // Run 4 recurrent steps and verify bit-exact parity against `watt-rl-mingru.mjs`
    // (`test_watt_rl_mingru.mjs` -> step4Logits=[0.6424230, 0.0686189, -0.7140623]).
    let mut last_logits = [0.0f32; 3];
    for t in 0..4 {
        let obs = [
            0.25 * (t as f32 + 1.0),
            -0.4 * (t as f32) + 0.1,
            ((t as f32) * 0.7).cos(),
        ];
        let logits = policy.forward_step(&obs, &mut state);
        last_logits.copy_from_slice(logits);
    }
    let expected_js = [0.642_423_f32, 0.068_618_9, -0.714_062_3];
    for (k, (&r, &j)) in last_logits.iter().zip(expected_js.iter()).enumerate() {
        assert!(
            (r - j).abs() < 1e-6,
            "Rust vs JS parity mismatch at logit[{k}]: rust={r:.7} js={j:.7}"
        );
    }
}

#[test]
fn mingru_quant_shape_parity_zero_alloc_and_latency_bench() {
    use std::time::Instant;
    use watt_rl_sdk::expected_bin_bytes;

    // Exact same architecture & synthetic weights as `quant-core/src/mingru.rs` benchmark!
    let bytes = expected_bin_bytes(32, 128, 2, 7);
    assert_eq!(bytes, (128 * 32 + 8 * 128 + 2 * 3 * 128 * 128) * 4);

    let mut buf = vec![0u8; bytes];
    for (i, chunk) in buf.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let v = (((i % 17) as f32) - 8.0) * 0.01;
        *chunk = v.to_le_bytes();
    }
    let pol = MinGruPolicy::from_bin_bytes(&buf, 32, 128, 2, 7).expect("parse mingru");
    let mut st = pol.new_state();
    let obs = [0.25f32; 32];
    let mut logits = [0.0f32; 7];

    // Warmup + verify 0 heap allocs
    let ((), allocs) = count_allocs(|| {
        for _ in 0..100 {
            let _ = pol.forward_step_with_value(&obs, &mut st, &mut logits);
        }
    });
    assert_eq!(allocs, 0, "forward_step_with_value must perform 0 allocs");

    let iters = 10_000u32;
    let t0 = Instant::now();
    let mut last_act = 0usize;
    let mut last_val = 0.0f32;
    for _ in 0..iters {
        let (a, v) = pol.forward_step_with_value(&obs, &mut st, &mut logits);
        last_act = a;
        last_val = v;
    }
    let ns_per_step = t0.elapsed().as_nanos() as f64 / f64::from(iters);
    eprintln!(
        "[bench] watt-rl-sdk MinGruPolicy(obs=32,H=128,L=2,A=7) forward_step_with_value: {:.0} ns/step ({:.2} us/step, act={last_act}, val={last_val:.4})",
        ns_per_step,
        ns_per_step / 1000.0
    );
    // Must match Quant's exact output (`act=1, val=0.0155`) bit-for-bit!
    assert_eq!(last_act, 1);
    assert!((last_val - 0.0155).abs() < 1e-4, "val={last_val}");
    assert!(logits.iter().all(|v| v.is_finite()));
}
