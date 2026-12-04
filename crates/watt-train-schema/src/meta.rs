//! Meta-optimizer over the Watt ledger: predicts, for candidate training configs, the
//! probability of beating the champion and the expected chained-Elo gain per GPU-minute, and
//! ranks them. It replaces hand "lever lists". The function is pure: Mission Control runs it
//! server-side over stored events, and the SDK can run it locally.
//!
//! - Inputs: [`ConfigFeatures`] from `RunEvent.config` (the canonical `TrainJobSpec`, see
//!   [`features_from_job`]); outcomes from finished `RunEvent`s joined with `PromotionEvent`s
//!   on `run_id` ([`outcomes_from_events`]).
//! - Model (baseline): a Gaussian kernel over normalized config features, within the same
//!   training mode, gives each past experiment a weight. Then:
//!   - `P(beat) = (1 + Σ w·beat) / (4 + Σ w)`, a Beta(1, 3) prior, since most experiments fail;
//!   - `E[gain | beat]` is the kernel-weighted Elo delta of past wins, shrunk toward the
//!     median win;
//!   - GPU minutes are the kernel-weighted neighbour cost.
//!
//!   `score = P(beat) · E[gain | beat] / max(GPU minutes, 1)`.

use crate::control::{PromotionEvent, PromotionOutcome, RunEvent, RunPhase};
use crate::field::wire_object;
use crate::TrainJobSpec;

wire_object! {
    /// Numeric/categorical description of one training config.
    pub struct ConfigFeatures ("meta.features") {
        mode: String,
        arch: Option<String>,
        hidden: Option<u32>,
        layers: Option<u32>,
        lr: Option<f64>,
        batch_size: Option<u32>,
        epochs: Option<u32>,
        loops: Option<u8>,
        moe_experts: Option<u32>,
        attn_every: Option<u32>,
        seq_len: Option<u32>,
        event_tokens: bool,
        /// Training records (dataset size), when known.
        n_records: Option<u64>,
    }
}

wire_object! {
    /// One past experiment.
    pub struct ExperimentOutcome ("meta.outcome") {
        run_id: String,
        features: ConfigFeatures,
        /// The run produced a promoted generation.
        beat: bool,
        /// Chained project Elo gained by the promotion (0 when not promoted).
        elo_delta: f64,
        gpu_minutes: f64,
    }
}

wire_object! {
    /// A ranked candidate.
    pub struct CandidateScore ("meta.score") {
        /// Index into the candidates slice.
        index: u64,
        p_beat: f64,
        expected_elo_gain: f64,
        gpu_minutes: f64,
        /// `p_beat · expected_elo_gain / max(gpu_minutes, 1)`.
        score: f64,
        /// Effective number of similar past experiments (`Σ w`).
        evidence: f64,
    }
}

/// Features of a train job (`n_records` from the dataset manifest when known).
#[must_use]
pub fn features_from_job(job: &TrainJobSpec, n_records: Option<u64>) -> ConfigFeatures {
    let mut f = ConfigFeatures {
        mode: job.mode.as_str().to_string(),
        arch: None,
        hidden: None,
        layers: None,
        lr: None,
        batch_size: None,
        epochs: None,
        loops: None,
        moe_experts: None,
        attn_every: None,
        seq_len: None,
        event_tokens: false,
        n_records,
    };
    if let Some(c) = &job.wt02 {
        f.arch.clone_from(&c.arch);
        f.hidden = c.hidden;
        f.layers = c.layers;
        f.lr = c.lr.map(f64::from);
        f.batch_size = c.batch_size;
        f.epochs = c.epochs;
        f.loops = c.loops;
        f.moe_experts = c.moe_experts;
        f.attn_every = c.attn_every;
        f.seq_len = c.seq_len;
        f.event_tokens = c.event_tokens;
    } else if let Some(c) = &job.ppo_cabi {
        f.arch.clone_from(&c.arch);
        f.hidden = c.hidden;
        f.layers = c.layers;
        f.lr = c.lr.map(f64::from);
        f.loops = c.loops;
        f.moe_experts = c.moe_experts;
        f.attn_every = c.attn_every;
        f.event_tokens = c.event_tokens;
    } else if let Some(c) = &job.lora_sft {
        f.lr = c.lr.map(f64::from);
        f.epochs = c.epochs;
    } else if let Some(c) = &job.grpo {
        f.lr = c.lr.map(f64::from);
        f.epochs = c.epochs;
    }
    f
}

/// Join finished train runs (with a parseable `config`) to promotions by `run_id`. The Elo
/// delta of a promotion is its `project_elo` minus the previous promotion's for the same
/// model (promotions in time order). GPU minutes come from `duration_secs`.
#[must_use]
pub fn outcomes_from_events(
    runs: &[RunEvent],
    promotions: &[PromotionEvent],
) -> Vec<ExperimentOutcome> {
    let mut proms: Vec<&PromotionEvent> = promotions.iter().collect();
    proms.sort_by_key(|p| p.ts_ms);
    let mut deltas: Vec<(&str, bool, f64)> = Vec::with_capacity(proms.len());
    let mut last_elo: Vec<(String, f64)> = Vec::new();
    for p in proms {
        let key = format!("{}/{}", p.project, p.model);
        let promoted = p.outcome == PromotionOutcome::Promoted;
        let prev = last_elo.iter().find(|(k, _)| *k == key).map(|(_, e)| *e);
        let delta = if promoted {
            prev.map_or(0.0, |e| p.project_elo - e)
        } else {
            0.0
        };
        if promoted {
            match last_elo.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = p.project_elo,
                None => last_elo.push((key, p.project_elo)),
            }
        }
        deltas.push((p.run_id.as_str(), promoted, delta));
    }
    runs.iter()
        .filter(|r| r.kind == "train" && r.phase == RunPhase::Finished)
        .filter_map(|r| {
            let job = TrainJobSpec::from_json(r.config.as_deref()?).ok()?;
            let (beat, elo_delta) = deltas
                .iter()
                .find(|(id, _, _)| *id == r.run_id)
                .map_or((false, 0.0), |(_, b, d)| (*b, *d));
            Some(ExperimentOutcome {
                run_id: r.run_id.clone(),
                features: features_from_job(&job, None),
                beat,
                elo_delta,
                gpu_minutes: r.duration_secs.map_or(0.0, |s| s as f64 / 60.0),
            })
        })
        .collect()
}

fn lg(v: Option<f64>) -> Option<f64> {
    v.filter(|x| *x > 0.0).map(f64::log2)
}

/// Normalized numeric vector (absent values are skipped in distances).
fn vector(f: &ConfigFeatures) -> [Option<f64>; 11] {
    [
        lg(f.hidden.map(f64::from)),
        f.layers.map(f64::from),
        f.lr.filter(|x| *x > 0.0).map(|x| x.log10() * 2.0),
        lg(f.batch_size.map(f64::from)),
        f.epochs.map(|e| f64::from(e) / 4.0),
        f.loops.map(f64::from),
        f.moe_experts.map(|m| f64::from(m) / 2.0),
        f.attn_every.map(|a| f64::from(a.min(1))),
        lg(f.seq_len.map(f64::from)),
        Some(if f.event_tokens { 2.0 } else { 0.0 }),
        f.n_records.filter(|n| *n > 0).map(|n| (n as f64).log10()),
    ]
}

fn kernel(a: &ConfigFeatures, b: &ConfigFeatures) -> f64 {
    if a.mode != b.mode {
        return 0.0;
    }
    let (va, vb) = (vector(a), vector(b));
    let mut d2 = 0.0;
    for (x, y) in va.iter().zip(&vb) {
        if let (Some(x), Some(y)) = (x, y) {
            d2 += (x - y) * (x - y);
        }
    }
    if a.arch.is_some() && b.arch.is_some() && a.arch != b.arch {
        d2 += 1.0;
    }
    (-d2 / 2.0).exp()
}

/// Rank `candidates` by expected chained-Elo gain per GPU-minute (best first).
#[must_use]
pub fn rank_candidates(
    history: &[ExperimentOutcome],
    candidates: &[ConfigFeatures],
) -> Vec<CandidateScore> {
    let mut wins: Vec<f64> = history
        .iter()
        .filter(|h| h.beat && h.elo_delta > 0.0)
        .map(|h| h.elo_delta)
        .collect();
    wins.sort_by(f64::total_cmp);
    let median_win = wins.get(wins.len() / 2).copied().unwrap_or(20.0);
    let costs: Vec<f64> = history
        .iter()
        .map(|h| h.gpu_minutes)
        .filter(|m| *m > 0.0)
        .collect();
    let mean_cost = if costs.is_empty() {
        30.0
    } else {
        costs.iter().sum::<f64>() / costs.len() as f64
    };
    let mut out: Vec<CandidateScore> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (mut sw, mut sb, mut sg, mut swin, mut sc, mut scw) =
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for h in history {
                let w = kernel(c, &h.features);
                if w < 1e-6 {
                    continue;
                }
                sw += w;
                if h.beat {
                    sb += w;
                    if h.elo_delta > 0.0 {
                        sg += w * h.elo_delta;
                        swin += w;
                    }
                }
                if h.gpu_minutes > 0.0 {
                    sc += w * h.gpu_minutes;
                    scw += w;
                }
            }
            let p_beat = (1.0 + sb) / (4.0 + sw);
            let expected_elo_gain = (sg + median_win) / (swin + 1.0);
            let gpu_minutes = if scw > 0.0 { sc / scw } else { mean_cost };
            CandidateScore {
                index: i as u64,
                p_beat,
                expected_elo_gain,
                gpu_minutes,
                score: p_beat * expected_elo_gain / gpu_minutes.max(1.0),
                evidence: sw,
            }
        })
        .collect();
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}
