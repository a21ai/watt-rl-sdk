//! Cartridge checks (`watt-rl cartridge check`): shape, NaN, action-size and determinism checks
//! of a cartridge env.

use watt_rl_sdk::env::MultiActionEnv;
use watt_rl_sdk::rng::Rng;

/// One row of `watt-rl cartridge check`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    pub name: String,
    pub ok: bool,
    pub detail: String,
}

impl Check {
    fn new(name: &str, ok: bool, detail: String) -> Self {
        Self {
            name: name.into(),
            ok,
            detail,
        }
    }
}

/// What [`check`] holds a cartridge to.
#[derive(Debug, Clone, Default)]
pub struct CheckPlan {
    /// Choices per action head (the spec's acts); empty: one head, always action 0.
    pub act_sizes: Vec<i32>,
    /// The observation width the cartridge must write (the spec's, or `--obs-dim`).
    pub obs_dim: Option<usize>,
    /// `param0` levels to create the env at (curriculum levels; `[0]` without one).
    pub levels: Vec<i32>,
    /// Random steps per level.
    pub steps: u32,
    pub seed: u64,
}

/// Unwritten observation slots hold this NaN payload, so the written width is visible.
const SENTINEL: u32 = 0x7fa5_a5a5;

fn written(obs: &[f32]) -> usize {
    obs.iter()
        .rposition(|x| x.to_bits() != SENTINEL)
        .map_or(0, |i| i + 1)
}

/// The first non-finite value among `obs[..width]`, as `(slot, value)`.
fn non_finite(obs: &[f32]) -> Option<(usize, f32)> {
    obs.iter()
        .enumerate()
        .find(|(_, x)| !x.is_finite())
        .map(|(i, x)| (i, *x))
}

/// Uniform random actions over `sizes` (all `0` without sizes).
fn draw(rng: &mut Rng, sizes: &[i32], actions: &mut [i32]) {
    for (a, n) in actions.iter_mut().zip(sizes) {
        *a = i32::try_from(rng.next_usize(usize::try_from(*n).unwrap_or(1).max(1))).unwrap_or(0);
    }
}

/// `steps` random steps after a reset: the observation trace (each step's `obs[..width]`),
/// rewards and done flags, bit for bit.
type Trace = (Vec<u32>, Vec<u32>, Vec<bool>);

fn run<E: MultiActionEnv>(env: &mut E, plan: &CheckPlan, width: usize, seed: u64) -> Trace {
    let mut rng = Rng::from_seed(seed);
    let mut obs = vec![f32::from_bits(SENTINEL); env.obs_dim()];
    let mut actions = vec![0i32; plan.act_sizes.len().max(1)];
    env.reset(&mut rng, &mut obs);
    let mut trace: Trace = (Vec::new(), Vec::new(), Vec::new());
    trace.0.extend(obs[..width].iter().map(|x| x.to_bits()));
    for _ in 0..plan.steps {
        draw(&mut rng, &plan.act_sizes, &mut actions);
        let (r, term, trunc) = env.step(&actions, &mut rng, &mut obs);
        trace.0.extend(obs[..width].iter().map(|x| x.to_bits()));
        trace.1.push(r.to_bits());
        trace.2.push(term || trunc);
    }
    trace
}

/// Check a cartridge env: per level it is created (`open(seed, param0)`), reset (the written
/// observation width, finite, equal to `plan.obs_dim` when given), stepped `plan.steps` times
/// with random actions (finite rewards and observations, nothing written past the width), and
/// stepped once at every head's largest action (`act_sizes[h] - 1`: an env with fewer choices
/// than the spec indexes out of range and aborts); then two fresh envs on the same seed must
/// replay the same trajectory bit for bit. Each row goes to `report` as soon as it is decided,
/// so a caller that isolates an aborting cartridge knows how far it got. A failed `open` or
/// `reset` ends the check at that row. Returns the observation width the last reset wrote (0
/// when no env was created): what `cartridge publish --spec` records as the prefix's width.
pub fn check<E: MultiActionEnv>(
    mut open: impl FnMut(u64, i32) -> Result<E, String>,
    plan: &CheckPlan,
    mut report: impl FnMut(Check),
) -> usize {
    let levels: &[i32] = if plan.levels.is_empty() {
        &[0]
    } else {
        &plan.levels
    };
    let mut width = 0;
    for &level in levels {
        let at = format!("param0 {level}");
        let mut env = match open(plan.seed, level) {
            Ok(e) => e,
            Err(e) => {
                report(Check::new("create", false, format!("{at}: {e}")));
                return width;
            }
        };
        let mut rng = Rng::from_seed(plan.seed);
        let mut obs = vec![f32::from_bits(SENTINEL); env.obs_dim()];
        env.reset(&mut rng, &mut obs);
        width = written(&obs);
        let reset = match (non_finite(&obs[..width]), plan.obs_dim) {
            _ if width == 0 => Check::new("reset", false, format!("{at}: wrote no observation")),
            (Some((i, x)), _) if x.to_bits() == SENTINEL => Check::new(
                "reset",
                false,
                format!("{at}: obs[{i}] left unwritten (width {width})"),
            ),
            (Some((i, x)), _) => Check::new("reset", false, format!("{at}: obs[{i}] = {x}")),
            (None, Some(d)) if d != width => Check::new(
                "reset",
                false,
                format!("{at}: wrote {width} observation values, the spec's width is {d}"),
            ),
            (None, _) => Check::new("reset", true, format!("{at}: obs width {width}, finite")),
        };
        let failed = !reset.ok;
        report(reset);
        if failed {
            return width;
        }
        let mut actions = vec![0i32; plan.act_sizes.len().max(1)];
        let (mut ends, mut bad) = (0u32, None);
        for t in 0..plan.steps {
            draw(&mut rng, &plan.act_sizes, &mut actions);
            let (r, term, trunc) = env.step(&actions, &mut rng, &mut obs);
            ends += u32::from(term || trunc);
            bad = if !r.is_finite() {
                Some(format!("step {t}: reward {r}"))
            } else if let Some((i, x)) = non_finite(&obs[..width]) {
                Some(format!("step {t}: obs[{i}] = {x}"))
            } else if written(&obs) > width {
                Some(format!(
                    "step {t}: wrote {} observation values, reset wrote {width}",
                    written(&obs)
                ))
            } else {
                None
            };
            if bad.is_some() {
                break;
            }
        }
        report(match bad {
            Some(b) => Check::new("step", false, format!("{at}: {b}")),
            None => Check::new(
                "step",
                true,
                format!(
                    "{at}: {} random steps, {ends} episode ends, finite",
                    plan.steps
                ),
            ),
        });
        if !plan.act_sizes.is_empty() {
            let top: Vec<i32> = plan.act_sizes.iter().map(|n| (n - 1).max(0)).collect();
            let (r, ..) = env.step(&top, &mut rng, &mut obs);
            let ok = r.is_finite() && non_finite(&obs[..width]).is_none();
            report(Check::new(
                "act sizes",
                ok,
                format!(
                    "{at}: actions {top:?} (each head's last choice) {}",
                    if ok {
                        "step cleanly"
                    } else {
                        "give non-finite values"
                    }
                ),
            ));
        }
    }
    let level = levels[0];
    let mut traces = Vec::with_capacity(3);
    for seed in [plan.seed, plan.seed, plan.seed.wrapping_add(1)] {
        match open(seed, level) {
            Ok(mut e) => traces.push(run(&mut e, plan, width, seed)),
            Err(e) => {
                report(Check::new("determinism", false, e));
                return width;
            }
        }
    }
    let same = traces[0] == traces[1];
    let other = if traces[0] == traces[2] {
        "; seed+1 replays it too (the env ignores the seed?)"
    } else {
        ""
    };
    report(Check::new(
        "determinism",
        same,
        if same {
            format!(
                "seed {} twice: same trajectory bit for bit{other}",
                plan.seed
            )
        } else {
            format!(
                "seed {} twice: trajectories differ (draw randomness only from the rng)",
                plan.seed
            )
        },
    ));
    width
}
