//! The Watt ledger as an event stream (a built-in data source): every training run of every
//! model is an event of that model (`<project>/<model>`). A finished job (one ledger row per
//! capability; a packed job's candidates are separate runs) is one run: one `RunStarted` (the
//! config, the decision point) 1 ms before its first row, then one job-level verdict.
//! `watt-meta` and any project that learns from training runs declare outcomes over it.
//!
//! Every `RunStarted` also carries the heuristic's causal predictions for its config, from the
//! outcomes of rows strictly before the job: `heuristic_p_beats` (P(beat the incumbent)),
//! `heuristic_margin` (E[lockbox margin over the incumbent]) and `heuristic_elo_gain`
//! (E[chained Elo gain]), the live paths a Meta model must beat, and `heuristic_p_beat` (the
//! planner's P(promotion), an input only); and the planner's logged `propensity`.
//! A job's verdict carries its lockbox `margin`; when it is positive (the job beat the
//! incumbent) a [`Kind::Beat`] event follows right after the verdict.
//!
//! The conversion and the Meta shadow ranking live in [`watt_rl_sdk::meta_rank`] (so Mission
//! Control needs no facade); [`Run`] is its [`RunRecord`] as a derived event.

use crate::{Category, Event};
pub use watt_rl_sdk::meta_rank::{meta_scores, ranker};
use watt_rl_sdk::meta_rank::{records, RunRecord};
use watt_rl_sdk::wire::LedgerRow;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum Kind {
    RunStarted,
    RunFinished,
    RunFailed,
    Promoted,
    Rejected,
    Held,
    Evaluated,
    /// The run's job beat the incumbent on its lockbox (at its verdict, after it): every
    /// judged (not failed, not tied) row's `score` minus the rescored incumbent (else the
    /// baseline, for a first model), direction-signed, is positive. Appended last: the other
    /// indices never move.
    Beat,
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
    /// On a `Promoted` event, the chained Intelligence-Elo the promotion gained: the row's
    /// `intelligence_elo` minus the same capability's previous live promotion (0 for the first
    /// and for corrected promotions), the units of `heuristic_elo_gain` (one implementation:
    /// [`watt_rl_sdk::planner::chained_elo_gains`]). `None` on every other event.
    pub elo_delta: Option<f64>,
    pub elo_per_gpu_min: Option<f64>,
    pub score: Option<f64>,
    pub arch: Arch,
    pub mode: Mode,
    pub hardware: Hardware,
    pub moe_experts: Option<u32>,
    pub attn_every: Option<u32>,
    /// The heuristic planner's `p_beat` for this run's config (P(live promotion)), from
    /// strictly earlier rows. The planner's own estimate; no head's live path.
    pub heuristic_p_beat: Option<f64>,
    /// The heuristic's P(the job beats the incumbent on its lockbox), the same similarity-
    /// weighted estimate over strictly earlier jobs labelled by the `Beat` rule: the
    /// `beats_incumbent` head's live path.
    pub heuristic_p_beats: Option<f64>,
    /// The heuristic's expected chained-Elo gain (0 unless promoted, as `elo_delta`), from
    /// strictly earlier rows: the live path of an `elo_gain` head.
    pub heuristic_elo_gain: Option<f64>,
    /// The planner's probability of picking this config (`LedgerRow::propensity`).
    pub propensity: Option<f64>,
    /// The config change from the model's previous run (the `next_config` act's choice).
    pub next: Option<NextConfig>,
    /// On a job's verdict event, its lockbox margin over the incumbent: the min over its
    /// judged (not failed, not tied) rows of `score` minus the rescored incumbent (else the
    /// baseline), direction-signed, so `> 0` exactly when a [`Kind::Beat`] follows. `None` on
    /// every other event and for a job with no judged row (failed). Appended after `next`: the
    /// other slots never move.
    pub margin: Option<f64>,
    /// The heuristic's expected `margin` (the same similarity-weighted estimate over strictly
    /// earlier jobs, 0 for one without a margin as its label, shrunk toward their mean): the
    /// `margin` head's live path.
    pub heuristic_margin: Option<f64>,
}

/// The variant of `C` named `name` (a [`RunRecord`] category), else `other`.
fn cat<C: Category>(name: &str, other: C) -> C {
    C::from_name(name).unwrap_or(other)
}

impl From<&RunRecord> for Run {
    fn from(r: &RunRecord) -> Self {
        Self {
            model: r.model.clone(),
            ts_ms: r.ts_ms,
            kind: cat(r.kind, Kind::Evaluated),
            n_records: r.n_records,
            hidden: r.hidden,
            layers: r.layers,
            lr: r.lr,
            epochs: r.epochs,
            gpu_minutes: r.gpu_minutes,
            elo_delta: r.elo_delta,
            elo_per_gpu_min: r.elo_per_gpu_min,
            score: r.score,
            arch: cat(r.arch, Arch::Other),
            mode: cat(r.mode, Mode::Other),
            hardware: cat(r.hardware, Hardware::Other),
            moe_experts: r.moe_experts,
            attn_every: r.attn_every,
            heuristic_p_beat: r.heuristic_p_beat,
            heuristic_p_beats: r.heuristic_p_beats,
            heuristic_elo_gain: r.heuristic_elo_gain,
            propensity: r.propensity,
            next: r.next.and_then(NextConfig::from_name),
            margin: r.margin,
            heuristic_margin: r.heuristic_margin,
        }
    }
}

/// Ledger rows (any order) as events in stream order ([`records`]: the heuristic fields are
/// causal, from the rows strictly before each run).
#[must_use]
pub fn runs(rows: &[LedgerRow]) -> Vec<Run> {
    records(rows).iter().map(Run::from).collect()
}

/// Every model's runs from Watt (`GET /v1/projects`, then each ledger).
///
/// # Errors
/// Missing `WATT_*` configuration or transport failures.
pub fn fetch() -> Result<Vec<Run>, String> {
    let control =
        watt_client::WattControlClient::new(&watt_client::WattConfig::from_env(Some("watt-rl"))?);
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
/// rest are held. Odd days log a planner propensity (an exploring sweep's draw). Scored rows
/// carry Mission Control's chained `intelligence_elo` (the model's Elo at its last promotion
/// plus the candidate's lockbox Elo gain over the incumbent); promotions score 0.71 to 0.73.
#[must_use]
pub fn synthetic() -> Vec<LedgerRow> {
    use watt_rl_sdk::schema::TrainJobSpec;
    use watt_rl_sdk::wire::{intelligence_elo, Direction, LedgerKind, Verdict};
    let mut rows = Vec::new();
    for (m, (project, model)) in (0i64..).zip([("p-a", "Alpha"), ("p-b", "Beta"), ("p-c", "Gamma")])
    {
        let mut hidden = 64u32;
        let mut chain = 1000.0;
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
            r.job_id = Some(format!("{project}-j{d}"));
            r.experiment_seq = r.generation;
            r.verdict = Some(verdict);
            r.baseline = Some(0.70);
            r.direction = Some(Direction::HigherIsBetter);
            if verdict == Verdict::Failed {
                r.reason = Some("oom".into());
            } else {
                let score = if verdict == Verdict::Promoted {
                    0.71 + 0.01 * f64::from(u8::try_from(d % 3).unwrap_or(0))
                } else {
                    0.69
                };
                let elo = |s| intelligence_elo(s, 0.70, None, Direction::HigherIsBetter);
                let candidate = chain + elo(score) - elo(0.70);
                if verdict == Verdict::Promoted {
                    chain = candidate;
                }
                r.score = Some(score);
                r.incumbent_score = Some(0.70);
                r.intelligence_elo = Some(candidate);
            }
            r.job_spec = Some(job.to_json());
            r.hardware = Some(if m == 2 { "m3-max" } else { "rtx4090" }.into());
            r.gpu_minutes = Some(f64::from(hidden) / 16.0);
            r.rows = Some(90_000);
            // Every other run was an exploring planner's draw (logged propensity).
            r.propensity = (d % 2 == 1).then_some(if step == 0 { 0.5 } else { 0.25 });
            rows.push(r);
        }
    }
    rows.reverse(); // any order in, stream order out
    rows
}
