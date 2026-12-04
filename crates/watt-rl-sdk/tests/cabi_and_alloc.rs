//! `export_watt_ppo_cabi!` / `export_watt_ppo_cabi_multi!` (the `watt-train ppo-cabi` ABI) and
//! `VecEnv`, with 0-allocation hot paths checked by a thread-local counting allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

use watt_rl_sdk::{
    export_watt_ppo_cabi, export_watt_ppo_cabi_multi, Env, EnvSpec, EpisodeStats, MultiActionEnv,
    Rng, VecEnv,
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
    // Chronological 60/20/20 split by `param0` (0 = train, 1 = val, 2 = lockbox, 3 = full).
    let (lo, hi) = match param0 {
        1 => (60, 80),
        2 => (80, 100),
        3 => (0, 100),
        _ => (0, 60),
    };
    let range = (tape.len() * lo / 100)..(tape.len() * hi / 100);
    CounterEnv {
        tape,
        start: range.start,
        end: range.end,
        step_idx: 0,
        ep_ret: 0.0,
    }
}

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

fn make_ppo_counter_env(seed: u64, param0: i32) -> CounterEnv {
    make_counter_env(seed, 0, 1, param0)
}

export_watt_ppo_cabi!(sdk_ppo_env, CounterEnv, make_ppo_counter_env);

fn make_ppo_multi_env(seed: u64, param0: i32) -> MultiHeadEnv {
    make_multi_env(seed, 0, 1, param0)
}

export_watt_ppo_cabi_multi!(sdk_ppo_multi_env, MultiHeadEnv, make_ppo_multi_env);

extern "C" {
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
        let env = create(99, 0);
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
        let env = create(42, 1);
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
