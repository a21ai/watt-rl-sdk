//! The Watt ledger as an event stream (a built-in data source): every training run of every
//! model is an event of that model (`<project>/<model>`). A ledger row has one row per finished
//! job, so it becomes a `RunStarted` (the config, the decision point) 1 ms before its verdict.
//! `watt-meta` and any project that learns from training runs declare outcomes over it.

use crate::{Category, Event};
use watt_rl_sdk::planner::{ledger_runs, params_of, ConfigFeatures};
use watt_rl_sdk::wire::{LedgerRow, Verdict};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum Kind {
    RunStarted,
    RunFinished,
    RunFailed,
    Promoted,
    Rejected,
    Held,
    Evaluated,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum Arch {
    MinGru,
    DeltaNet,
    Other,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum Mode {
    Wt02,
    PpoCabi,
    Other,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum Hardware {
    Rtx4090,
    M3Max,
    Other,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum NextConfig {
    Bigger,
    Smaller,
    SameMoreEpochs,
    MoeOn,
    SwaOff,
}

#[derive(Debug, Clone, Event)]
pub struct Run {
    #[watt(entity)]
    pub model: String,
    #[watt(ts)]
    pub ts_ms: i64,
    #[watt(kind)]
    pub kind: Kind,
    pub n_records: Option<u64>,
    pub hidden: Option<u32>,
    pub layers: Option<u32>,
    pub lr: Option<f64>,
    pub epochs: Option<u32>,
    pub gpu_minutes: Option<f64>,
    pub elo_delta: Option<f64>,
    pub elo_per_gpu_min: Option<f64>,
    pub score: Option<f64>,
    pub arch: Arch,
    pub mode: Mode,
    pub hardware: Hardware,
    pub next: Option<NextConfig>,
}

fn change(f: &ConfigFeatures, p: &ConfigFeatures) -> Option<NextConfig> {
    Some(match (params_of(f)?, params_of(p)?) {
        _ if f.moe_experts.is_some() && p.moe_experts.is_none() => NextConfig::MoeOn,
        _ if f.attn_every.is_none() && p.attn_every.is_some() => NextConfig::SwaOff,
        (a, b) if a > b => NextConfig::Bigger,
        (a, b) if a < b => NextConfig::Smaller,
        _ if f.epochs? > p.epochs? => NextConfig::SameMoreEpochs,
        _ => return None,
    })
}

/// Ledger rows (any order) as events in stream order.
#[must_use]
pub fn runs(rows: &[LedgerRow]) -> Vec<Run> {
    let mut out = Vec::with_capacity(rows.len() * 2);
    for r in ledger_runs(rows) {
        let (f, row) = (&r.features, r.row);
        let started = Run {
            model: r.model.clone(),
            ts_ms: row.ts_ms - 1,
            kind: Kind::RunStarted,
            n_records: f.n_records,
            hidden: f.hidden,
            layers: f.layers,
            lr: f.lr,
            epochs: f.epochs,
            gpu_minutes: row.gpu_minutes,
            elo_delta: None,
            elo_per_gpu_min: None,
            score: None,
            arch: f
                .arch
                .as_deref()
                .and_then(Arch::from_name)
                .unwrap_or(Arch::Other),
            mode: Mode::from_name(&f.mode).unwrap_or(Mode::Other),
            hardware: row
                .hardware
                .as_deref()
                .and_then(Hardware::from_name)
                .unwrap_or(Hardware::Other),
            next: r.prev.as_ref().and_then(|p| change(f, p)),
        };
        let kind = match row.verdict {
            Some(Verdict::Failed) => Kind::RunFailed,
            v => v
                .and_then(|v| Kind::from_name(v.as_str()))
                .unwrap_or(Kind::Evaluated),
        };
        let elo_delta = r.gain.filter(|_| kind == Kind::Promoted);
        let per_min = elo_delta.map(|g| g / row.gpu_minutes.unwrap_or(1.0).max(1.0));
        let done = Run {
            ts_ms: row.ts_ms,
            kind,
            elo_delta,
            elo_per_gpu_min: per_min,
            score: row.score,
            next: None,
            ..started.clone()
        };
        out.extend([started, done]);
    }
    out
}

/// Every model's runs from Watt (`GET /v1/projects`, then each ledger).
///
/// # Errors
/// Missing `WATT_*` configuration or transport failures.
pub fn fetch() -> Result<Vec<Run>, String> {
    let control = watt_client::WattControlClient::new(&watt_client::WattConfig::from_env(Some(
        "watt-ledger",
    ))?);
    Ok(runs(&control.fetch_all_ledgers()?))
}

/// Runs from a ledger JSON file (offline).
///
/// # Errors
/// An unreadable or malformed file.
pub fn from_file(path: &str) -> Result<Vec<Run>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(runs(
        &watt_rl_sdk::wire::parse_ledger_rows(&text).map_err(|e| e.to_string())?,
    ))
}

/// A ledger project's whole `main` (`<bin> [--local <ledger.json> <out_dir>]`): see
/// [`crate::main`], over [`fetch`] and [`from_file`].
///
/// # Errors
/// See [`crate::cli`].
pub fn main(
    project: impl for<'a> Fn(&'a [Run]) -> crate::Project<&'a [Run]>,
) -> Result<(), String> {
    crate::main(project, fetch, from_file)
}

/// A synthetic ledger for examples, tests and `--local` dry runs: three models (one of them
/// `deltanet`, one on `m3-max`), one run a day for 40 days, in reverse order. A run that grows
/// the model is promoted, one that shrinks it is rejected, every 9th run fails (`oom`), the
/// rest are held.
#[must_use]
pub fn synthetic() -> Vec<LedgerRow> {
    use watt_rl_sdk::schema::TrainJobSpec;
    use watt_rl_sdk::wire::{Direction, LedgerKind};
    let mut rows = Vec::new();
    for (m, (project, model)) in (0i64..).zip([("p-a", "Alpha"), ("p-b", "Beta"), ("p-c", "Gamma")])
    {
        let mut hidden = 64u32;
        for d in 0..40i64 {
            let step = (d + m) % 4;
            let (next_hidden, verdict) = match step {
                0 => (hidden * 2, Verdict::Promoted),
                1 => (hidden / 2, Verdict::Rejected),
                _ => (hidden, Verdict::Held),
            };
            let verdict = if d % 9 == 8 { Verdict::Failed } else { verdict };
            hidden = next_hidden.clamp(32, 512);
            let mut job = TrainJobSpec::wt02_default(project, 0);
            if let Some(w) = job.wt02.as_mut() {
                w.hidden = Some(hidden);
                w.layers = Some(4);
                w.epochs = u32::try_from(8 + step).ok();
                w.lr = Some(1.8e-3);
                w.arch = Some(if m == 1 { "deltanet" } else { "mingru" }.to_string());
            }
            let mut r = LedgerRow::new(LedgerKind::Experiment, project, model, "main");
            r.ts_ms = 1_780_000_000_000 + d * 86_400_000 + m * 3_600_000;
            r.generation = u64::try_from(d).ok();
            r.experiment_seq = r.generation;
            r.verdict = Some(verdict);
            r.baseline = Some(0.70);
            r.direction = Some(Direction::HigherIsBetter);
            if verdict == Verdict::Failed {
                r.reason = Some("oom".into());
            } else {
                r.score = Some(if verdict == Verdict::Promoted {
                    0.72
                } else {
                    0.69
                });
                r.incumbent_score = Some(0.70);
            }
            r.job_spec = Some(job.to_json());
            r.hardware = Some(if m == 2 { "m3-max" } else { "rtx4090" }.into());
            r.gpu_minutes = Some(f64::from(hidden) / 16.0);
            r.rows = Some(90_000);
            rows.push(r);
        }
    }
    rows.reverse(); // any order in, stream order out
    rows
}
