//! The Watt ledger as an event stream (a built-in data source): every training run of every
//! model is an event of that model (`<project>/<model>`). A ledger row has one row per finished
//! job, so it becomes a `RunStarted` (the config, the decision point) 1 ms before its verdict.
//! `watt-meta` and any project that learns from training runs declare outcomes over it.
//!
//! Every `RunStarted` also carries the heuristic planner's prediction for its config
//! (`heuristic_p_beat`, `heuristic_elo`: [`rank_candidates`] over the outcomes of strictly
//! earlier rows), the live path a Meta model must beat, and the planner's logged `propensity`.

use crate::{Category, Event, Mind, ProjectSpec};
use watt_rl_sdk::planner::{
    ledger_runs, outcomes_from_rows, params_of, rank_candidates, ConfigFeatures, ExperimentOutcome,
};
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
    /// On a `Promoted` event, the chained Intelligence-Elo the promotion gained: the row's
    /// `intelligence_elo` minus the same capability's previous live promotion (0 for the first
    /// and for corrected promotions), the units of `heuristic_elo` (one implementation:
    /// [`watt_rl_sdk::planner::chained_elo_gains`]). `None` on every other event.
    pub elo_delta: Option<f64>,
    pub elo_per_gpu_min: Option<f64>,
    pub score: Option<f64>,
    pub arch: Arch,
    pub mode: Mode,
    pub hardware: Hardware,
    pub moe_experts: Option<u32>,
    pub attn_every: Option<u32>,
    /// The heuristic planner's P(promoted) for this run's config, from strictly earlier rows
    /// (the `promoted` head's live path).
    pub heuristic_p_beat: Option<f64>,
    /// The heuristic's expected gain `p_beat · E[gain | beat]` (the `elo_gain` head's live
    /// path), from strictly earlier rows.
    pub heuristic_elo: Option<f64>,
    /// The planner's probability of picking this config (`LedgerRow::propensity`).
    pub propensity: Option<f64>,
    /// The config change from the model's previous run (the `next_config` act's choice).
    pub next: Option<NextConfig>,
}

impl Run {
    /// The config knobs a `Run` records, as [`ConfigFeatures`] (enough for the change from it).
    fn features(&self) -> ConfigFeatures {
        let mut f = ConfigFeatures::unknown("", None);
        (f.hidden, f.layers, f.lr, f.epochs) = (self.hidden, self.layers, self.lr, self.epochs);
        (f.moe_experts, f.attn_every) = (self.moe_experts, self.attn_every);
        f
    }

    /// The `RunStarted` event of config `f` for `model` at `ts_ms` (no heuristic, propensity
    /// or cost yet), with the change from `prev`.
    fn started(model: &str, ts_ms: i64, f: &ConfigFeatures, prev: Option<&ConfigFeatures>) -> Self {
        Self {
            model: model.to_string(),
            ts_ms,
            kind: Kind::RunStarted,
            n_records: f.n_records,
            hidden: f.hidden,
            layers: f.layers,
            lr: f.lr,
            epochs: f.epochs,
            gpu_minutes: None,
            elo_delta: None,
            elo_per_gpu_min: None,
            score: None,
            arch: f
                .arch
                .as_deref()
                .and_then(Arch::from_name)
                .unwrap_or(Arch::Other),
            mode: Mode::from_name(&f.mode).unwrap_or(Mode::Other),
            hardware: Hardware::Other,
            moe_experts: f.moe_experts,
            attn_every: f.attn_every,
            heuristic_p_beat: None,
            heuristic_elo: None,
            propensity: None,
            next: prev.and_then(|p| change(f, p)),
        }
    }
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

/// `(p_beat, p_beat · E[gain | beat])` of the heuristic for config `f`.
fn heuristic(history: &[ExperimentOutcome], f: &ConfigFeatures) -> (f64, f64) {
    rank_candidates(history, std::slice::from_ref(f))
        .first()
        .map_or((f64::NAN, f64::NAN), |s| {
            (s.p_beat, s.p_beat * s.expected_elo_gain)
        })
}

/// Ledger rows (any order) as events in stream order.
///
/// The heuristic fields are causal: each run's come from [`outcomes_from_rows`] over the rows
/// strictly before it (all kinds, so corrections count only once they happened), minus rows
/// of its own job. One pass over the history per distinct timestamp: O(n · history).
#[must_use]
pub fn runs(rows: &[LedgerRow]) -> Vec<Run> {
    let mut all = rows.to_vec();
    all.sort_by_key(|r| r.ts_ms);
    let mut out = Vec::with_capacity(rows.len() * 2);
    let mut history: (usize, Vec<ExperimentOutcome>) = (0, outcomes_from_rows(&[]));
    for r in ledger_runs(rows) {
        let (f, row) = (&r.features, r.row);
        let before = all.partition_point(|x| x.ts_ms < row.ts_ms);
        if before != history.0 {
            history = (before, outcomes_from_rows(&all[..before]));
        }
        let job = watt_rl_sdk::wire::run_key(row);
        let mine: Vec<ExperimentOutcome>;
        let hist = if !job.is_empty() && history.1.iter().any(|o| o.run_id == job) {
            mine = history
                .1
                .iter()
                .filter(|o| o.run_id != job)
                .cloned()
                .collect();
            &mine
        } else {
            &history.1
        };
        // Score the config as the planner sees it: the job, else the backfilled arch label.
        let label = f
            .mode
            .is_empty()
            .then(|| ConfigFeatures::from_arch_label(row.arch.as_deref()?, row.rows))
            .flatten();
        let (p_beat, elo) = heuristic(hist, label.as_ref().unwrap_or(f));
        let started = Run {
            gpu_minutes: row.gpu_minutes,
            hardware: row
                .hardware
                .as_deref()
                .and_then(Hardware::from_name)
                .unwrap_or(Hardware::Other),
            heuristic_p_beat: Some(p_beat).filter(|v| v.is_finite()),
            heuristic_elo: Some(elo).filter(|v| v.is_finite()),
            propensity: row.propensity,
            ..Run::started(&r.model, row.ts_ms - 1, f, r.prev.as_ref())
        };
        let kind = match row.verdict {
            Some(Verdict::Failed) => Kind::RunFailed,
            v => v
                .and_then(|v| Kind::from_name(v.as_str()))
                .unwrap_or(Kind::Evaluated),
        };
        let elo_delta = (kind == Kind::Promoted).then_some(r.elo_gain);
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

/// The Meta champion's score per candidate config for `/plan` in shadow (and, after the
/// handover, as [`watt_rl_sdk::planner::Ranker`]): its expected `elo_gain` for a run of that
/// config next. The `elo_gain` label is unconditional (0 unless promoted), so this is already
/// `P(promoted) · E[gain | promoted]`; `promoted`'s P is used when the champion has no
/// `elo_gain` head. NaN when it cannot score (empty history, no such heads), which a
/// [`watt_rl_sdk::planner::Ranker`] ranks last (the heuristic order stays).
///
/// `history`: the planned model's runs ([`runs`], stream order); the candidate events use its
/// model, hardware and the change from its last run. `outcomes`: the heuristic's history
/// ([`outcomes_from_rows`] over the ledger), since the candidate events carry the heuristic
/// fields the model reads as inputs.
///
/// State isolation: a `Mind` cannot rewind an entity, so this builds its own from `spec` and
/// the champion bytes (never the serving one) and replays the history once per candidate on
/// that candidate's own entity (`<model>#shadow<k>`), one at a time: candidates never see each
/// other, repeated calls agree, and serving state is untouched. O(candidates · history) steps.
///
/// # Errors
/// A champion that does not load for `spec`.
pub fn meta_scores(
    spec: &ProjectSpec,
    champion: &[u8],
    history: &[Run],
    outcomes: &[ExperimentOutcome],
    candidates: &[ConfigFeatures],
) -> Result<Vec<f64>, String> {
    // One entity at a time: a slot per shard is enough.
    let mind = Mind::new(spec, champion, watt_rl_sdk::mind::SHARDS).map_err(|e| e.to_string())?;
    let head = mind.head("elo_gain").or_else(|| mind.head("promoted"));
    let last = history.iter().rev().find(|r| r.kind == Kind::RunStarted);
    let (Some(head), Some(last)) = (head, last) else {
        return Ok(vec![f64::NAN; candidates.len()]);
    };
    let prev = last.features();
    let ts = history.iter().map(|r| r.ts_ms).max().unwrap_or(last.ts_ms) + 1;
    let scored = rank_candidates(outcomes, candidates);
    Ok(candidates
        .iter()
        .enumerate()
        .map(|(k, c)| {
            let entity = format!("{}#shadow{k}", last.model);
            for e in history {
                let mut e = e.clone();
                e.model.clone_from(&entity);
                if mind.observe(&e).is_err() {
                    return f64::NAN;
                }
            }
            let s = scored.iter().find(|s| s.index == k as u64);
            let mut e = Run::started(&entity, ts, c, Some(&prev));
            e.hardware = last.hardware;
            e.gpu_minutes = s.map(|s| s.gpu_minutes);
            e.heuristic_p_beat = s.map(|s| s.p_beat);
            e.heuristic_elo = s.map(|s| s.p_beat * s.expected_elo_gain);
            if mind.observe(&e).is_err() {
                return f64::NAN;
            }
            mind.p(head, e.entity()).map_or(f64::NAN, f64::from)
        })
        .collect())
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
    use watt_rl_sdk::wire::{intelligence_elo, Direction, LedgerKind};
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
