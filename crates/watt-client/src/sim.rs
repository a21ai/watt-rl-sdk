//! Cartridge checks (`watt-rl cartridge check`): shape, NaN, action-size, and determinism checks.

use watt_rl_sdk::env::MultiActionEnv;
use watt_rl_sdk::rng::Rng;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    pub name: String,
    pub ok: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Default)]
pub struct CheckPlan {
    pub act_sizes: Vec<i32>,
    pub obs_dim: Option<usize>,
    pub levels: Vec<i32>,
    pub steps: u32,
    pub seed: u64,
}

const SENTINEL: u32 = 0x7fa5_a5a5;

fn written(obs: &[f32]) -> usize {
    obs.iter()
        .rposition(|x| x.to_bits() != SENTINEL)
        .map_or(0, |i| i + 1)
}

fn non_finite(obs: &[f32]) -> Option<(usize, f32)> {
    obs.iter()
        .enumerate()
        .find(|(_, x)| !x.is_finite())
        .map(|(i, x)| (i, *x))
}

fn draw(rng: &mut Rng, sizes: &[i32], actions: &mut [i32]) {
    for (a, n) in actions.iter_mut().zip(sizes) {
        *a = i32::try_from(rng.next_usize(usize::try_from(*n).unwrap_or(1).max(1))).unwrap_or(0);
    }
}

type Trace = (Vec<u32>, Vec<u32>, Vec<bool>);

fn run<E: MultiActionEnv>(env: &mut E, plan: &CheckPlan, width: usize, seed: u64) -> Trace {
    let mut rng = Rng::from_seed(seed);
    let mut obs = vec![f32::from_bits(SENTINEL); env.obs_dim()];
    let mut actions = vec![0i32; plan.act_sizes.len().max(1)];
    env.reset(&mut rng, &mut obs);
    let mut trace: Trace = (
        obs[..width].iter().map(|x| x.to_bits()).collect(),
        Vec::new(),
        Vec::new(),
    );
    for _ in 0..plan.steps {
        draw(&mut rng, &plan.act_sizes, &mut actions);
        let (r, term, trunc) = env.step(&actions, &mut rng, &mut obs);
        trace.0.extend(obs[..width].iter().map(|x| x.to_bits()));
        trace.1.push(r.to_bits());
        trace.2.push(term || trunc);
    }
    trace
}

pub fn check<E: MultiActionEnv>(
    mut open: impl FnMut(u64, i32) -> Result<E, String>,
    plan: &CheckPlan,
    mut report: impl FnMut(Check),
) -> usize {
    let mut emit = |name: &str, ok: bool, detail: String| {
        report(Check {
            name: name.into(),
            ok,
            detail,
        });
    };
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
                emit("create", false, format!("{at}: {e}"));
                return width;
            }
        };
        let mut rng = Rng::from_seed(plan.seed);
        let mut obs = vec![f32::from_bits(SENTINEL); env.obs_dim()];
        env.reset(&mut rng, &mut obs);
        width = written(&obs);
        let (ok, detail) = match (non_finite(&obs[..width]), plan.obs_dim) {
            _ if width == 0 => (false, format!("{at}: wrote no observation")),
            (Some((i, x)), _) if x.to_bits() == SENTINEL => (
                false,
                format!("{at}: obs[{i}] left unwritten (width {width})"),
            ),
            (Some((i, x)), _) => (false, format!("{at}: obs[{i}] = {x}")),
            (None, Some(d)) if d != width => (
                false,
                format!("{at}: wrote {width} observation values, the spec's width is {d}"),
            ),
            (None, _) => (true, format!("{at}: obs width {width}, finite")),
        };
        emit("reset", ok, detail);
        if !ok {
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
        match bad {
            Some(b) => emit("step", false, format!("{at}: {b}")),
            None => emit(
                "step",
                true,
                format!(
                    "{at}: {} random steps, {ends} episode ends, finite",
                    plan.steps
                ),
            ),
        }
        if !plan.act_sizes.is_empty() {
            let top: Vec<i32> = plan.act_sizes.iter().map(|n| (n - 1).max(0)).collect();
            let (r, ..) = env.step(&top, &mut rng, &mut obs);
            let ok = r.is_finite() && non_finite(&obs[..width]).is_none();
            let msg = if ok {
                "step cleanly"
            } else {
                "give non-finite values"
            };
            emit(
                "act sizes",
                ok,
                format!("{at}: actions {top:?} (each head's last choice) {msg}"),
            );
        }
    }
    let mut traces = Vec::with_capacity(3);
    for seed in [plan.seed, plan.seed, plan.seed.wrapping_add(1)] {
        match open(seed, levels[0]) {
            Ok(mut e) => traces.push(run(&mut e, plan, width, seed)),
            Err(e) => {
                emit("determinism", false, e);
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
    let detail = if same {
        format!(
            "seed {} twice: same trajectory bit for bit{other}",
            plan.seed
        )
    } else {
        format!(
            "seed {} twice: trajectories differ (draw randomness only from the rng)",
            plan.seed
        )
    };
    emit("determinism", same, detail);
    width
}
