//! Local simulator rollouts (`watt-rl sim`): episodes of a project's simulator under a
//! uniform-random policy and their reward statistics. A smoke check of the env, not training:
//! training runs only in Watt.

use watt_rl_sdk::env::MultiActionEnv;
use watt_rl_sdk::rng::Rng;

/// Episode returns and lengths of one rollout.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Rollout {
    pub returns: Vec<f64>,
    pub lengths: Vec<u32>,
    /// Episodes cut at `max_steps` (no terminal from the env).
    pub cut: u32,
}

/// Run `episodes` episodes of `env`, choosing each action head's value uniformly from
/// `0..act_sizes[h]`, at most `max_steps` steps per episode. Deterministic in `seed`.
pub fn rollout<E: MultiActionEnv>(
    env: &mut E,
    act_sizes: &[i32],
    episodes: u32,
    max_steps: u32,
    seed: u64,
) -> Rollout {
    let mut rng = Rng::from_seed(seed);
    let mut obs = vec![0.0f32; env.obs_dim()];
    let mut actions = vec![0i32; act_sizes.len()];
    let mut out = Rollout {
        returns: Vec::with_capacity(episodes as usize),
        lengths: Vec::with_capacity(episodes as usize),
        cut: 0,
    };
    for _ in 0..episodes {
        env.reset(&mut rng, &mut obs);
        let (mut ret, mut len, mut done) = (0.0f64, 0u32, false);
        while !done && len < max_steps {
            for (a, n) in actions.iter_mut().zip(act_sizes) {
                *a = i32::try_from(rng.next_usize(usize::try_from(*n).unwrap_or(1).max(1)))
                    .unwrap_or(0);
            }
            let (r, term, trunc) = env.step(&actions, &mut rng, &mut obs);
            ret += f64::from(r);
            len += 1;
            done = term || trunc;
        }
        if !done {
            out.cut += 1;
        }
        out.returns.push(ret);
        out.lengths.push(len);
    }
    out
}

/// Summary statistics of a [`Rollout`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RewardStats {
    pub episodes: usize,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub p50: f64,
    pub max: f64,
    pub mean_length: f64,
}

impl Rollout {
    /// Mean, population std, min, median and max return, and mean episode length (`NaN`s for
    /// an empty rollout).
    #[must_use]
    pub fn stats(&self) -> RewardStats {
        let n = self.returns.len();
        let mut sorted = self.returns.clone();
        sorted.sort_by(f64::total_cmp);
        let nf = n.max(1) as f64;
        let mean = if n == 0 {
            f64::NAN
        } else {
            sorted.iter().sum::<f64>() / nf
        };
        let var = sorted.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / nf;
        RewardStats {
            episodes: n,
            mean,
            std: var.sqrt(),
            min: sorted.first().copied().unwrap_or(f64::NAN),
            p50: sorted.get(n / 2).copied().unwrap_or(f64::NAN),
            max: sorted.last().copied().unwrap_or(f64::NAN),
            mean_length: self.lengths.iter().map(|l| f64::from(*l)).sum::<f64>() / nf,
        }
    }
}
