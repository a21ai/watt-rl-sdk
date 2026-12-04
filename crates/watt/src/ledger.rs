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
