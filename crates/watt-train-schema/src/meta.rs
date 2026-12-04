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

use crate::control::{DatasetEvent, PromotionEvent, PromotionOutcome, RunEvent, RunPhase};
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

// ---------------------------------------------------------------------------------------------
// Plan: candidate jobs around the incumbent, ranked (`GET /v1/projects/{p}/plan`, `Job::sweep`)
// ---------------------------------------------------------------------------------------------

/// Whether `watt-train` implements the `wt02` field `key`.
#[must_use]
pub fn wt02_supports(key: &str) -> bool {
    crate::Wt02TrainConfig::FIELDS
        .iter()
        .any(|f| f.key == key && f.support == crate::Support::Trainer)
}

/// The first job for a project with no incumbent: everything derived from the dataset
/// ([`crate::recipe::derive_recipe`]) and the latency budget. No per-project knobs.
///
/// Turns on every Bitter-Lesson training feature `watt-train` implements: event tokens (entity
/// term off), SSL next-event, uncertainty loss weighting, PonderNet halting, the VoD head.
#[must_use]
pub fn base_job(dataset: &DatasetEvent, latency_budget_us: Option<u32>) -> TrainJobSpec {
    let r = crate::recipe::derive_recipe(
        dataset.n_records,
        latency_budget_us.map(f64::from),
        crate::recipe::CpuProfile::default(),
    );
    let b = r.backbone;
    let mut job = TrainJobSpec::wt02_default(&dataset.project, crate::WT02_ALL_STREAMS);
    job.name = format!("{}-{}", dataset.project, dataset.version_id);
    job.dataset_manifest_url = Some(dataset.manifest_url.clone());
    if let Some(c) = job.wt02.as_mut() {
        c.datasets_dir = None;
        c.arch = Some("deltanet".to_string());
        c.hidden = u32::try_from(b.hidden).ok();
        c.layers = u32::try_from(b.layers).ok();
        c.deltanet_heads = u32::try_from(b.n_heads).ok();
        c.attn_every = u32::try_from(b.attn_every).ok();
        c.attn_window = u32::try_from(b.attn_window).ok();
        if b.moe_experts > 0 {
            c.moe_experts = u32::try_from(b.moe_experts).ok();
            c.moe_top_k = u32::try_from(b.moe_top_k).ok();
        }
        c.lr = Some(r.lr as f32);
        c.epochs = Some(r.epochs);
        c.obs_dim = Some(dataset.obs_dim);
        c.head_names = Some(dataset.heads.join(","));
        c.act_dim = Some(vec!["2"; dataset.heads.len()].join(","));
        c.schema_hash = Some(dataset.schema_hash.clone());
        c.group_by_tenant = Some(true);
        c.latency_budget_us = latency_budget_us;
        c.val_from_ms = Some(dataset.val_from_ms);
        c.event_tokens = wt02_supports("event_tokens");
        c.ssl_next_event = wt02_supports("ssl_next_event");
        if wt02_supports("loss_weighting") {
            c.loss_weighting = Some("uncertainty".to_string());
        }
        if wt02_supports("halting") {
            c.halting = Some("pondernet".to_string());
        }
        c.vod_head = wt02_supports("vod_head");
    }
    job
}

/// Write `f`'s knobs into `job` (keeping DeltaNet heads consistent with `hidden`).
pub fn apply_features(job: &mut TrainJobSpec, f: &ConfigFeatures) {
    if let Some(c) = job.wt02.as_mut() {
        c.arch.clone_from(&f.arch);
        c.hidden = f.hidden;
        c.layers = f.layers;
        c.lr = f.lr.map(|v| v as f32);
        c.batch_size = f.batch_size;
        c.epochs = f.epochs;
        c.loops = f.loops;
        c.moe_experts = f.moe_experts;
        c.attn_every = f.attn_every;
        c.seq_len = f.seq_len;
        c.event_tokens = f.event_tokens;
        c.deltanet_heads = if c.arch.as_deref() == Some("deltanet") {
            f.hidden
                .map(|h| crate::recipe::heads_for(h as usize) as u32)
        } else {
            None
        };
        if c.moe_experts.is_none() {
            c.moe_top_k = None;
        }
        if c.attn_every.is_none() {
            c.attn_window = None;
        }
    } else if let Some(c) = job.ppo_cabi.as_mut() {
        c.arch.clone_from(&f.arch);
        c.hidden = f.hidden;
        c.layers = f.layers;
        c.lr = f.lr.map(|v| v as f32);
        c.loops = f.loops;
        c.moe_experts = f.moe_experts;
        c.attn_every = f.attn_every;
        c.event_tokens = f.event_tokens;
    }
}

fn round32(h: f64) -> u32 {
    ((h / 32.0).round() as u32 * 32).clamp(
        crate::recipe::MIN_HIDDEN as u32,
        crate::recipe::MAX_HIDDEN as u32,
    )
}

/// The candidates `/plan` scores: the incumbent, it with one knob one step either way (hidden
/// ×√2 rounded to 32, depth ±1, lr ×2/÷2, batch ×2/÷2, epochs ±50%, loops ±1, seq ×2/÷2), and
/// the derived recipe for `n_records` when known.
#[must_use]
pub fn plan_grid(base: &ConfigFeatures, latency_budget_us: Option<u32>) -> Vec<ConfigFeatures> {
    let mut out = vec![base.clone()];
    let mut push = |c: ConfigFeatures| {
        if !out.contains(&c) {
            out.push(c);
        }
    };
    for up in [true, false] {
        let step = |c: &ConfigFeatures, f: &dyn Fn(&mut ConfigFeatures)| {
            let mut c = c.clone();
            f(&mut c);
            c
        };
        if let Some(h) = base.hidden {
            let s = if up { 2f64.sqrt() } else { 0.5f64.sqrt() };
            push(step(base, &|c| c.hidden = Some(round32(f64::from(h) * s))));
        }
        if let Some(l) = base.layers {
            push(step(base, &|c| {
                c.layers = Some(if up {
                    l + 1
                } else {
                    l.saturating_sub(1).max(1)
                });
            }));
        }
        if let Some(v) = base.lr {
            push(step(base, &|c| {
                c.lr = Some(if up { v * 2.0 } else { v / 2.0 })
            }));
        }
        if let Some(b) = base.batch_size {
            push(step(base, &|c| {
                c.batch_size = Some(if up { b * 2 } else { (b / 2).max(1) });
            }));
        }
        if let Some(e) = base.epochs {
            push(step(base, &|c| {
                c.epochs = Some(if up {
                    e + e.div_ceil(2)
                } else {
                    (e / 2).max(1)
                });
            }));
        }
        if let Some(l) = base.loops {
            push(step(base, &|c| {
                c.loops = Some(if up {
                    l.saturating_add(1)
                } else {
                    l.saturating_sub(1).max(1)
                });
            }));
        }
        if let Some(s) = base.seq_len {
            push(step(base, &|c| {
                c.seq_len = Some(if up { s * 2 } else { (s / 2).max(1) });
            }));
        }
    }
    if let Some(n) = base.n_records {
        let r = crate::recipe::derive_recipe(
            n,
            latency_budget_us.map(f64::from),
            crate::recipe::CpuProfile::default(),
        );
        let mut c = base.clone();
        c.arch = Some("deltanet".to_string());
        c.hidden = u32::try_from(r.backbone.hidden).ok();
        c.layers = u32::try_from(r.backbone.layers).ok();
        c.moe_experts = (r.backbone.moe_experts > 0)
            .then(|| u32::try_from(r.backbone.moe_experts).ok())
            .flatten();
        c.attn_every = u32::try_from(r.backbone.attn_every).ok();
        c.lr = Some(r.lr);
        c.epochs = Some(r.epochs);
        push(c.clone());
        // The recurrent alternative at about the same parameter count: MinGRU, 2 layers,
        // looped twice, hidden ×√3 (at ASG's 90k records: H384 L2 ×2, the Gen 7 backbone).
        let mut m = c;
        m.arch = Some("mingru".to_string());
        m.hidden = Some(round32(r.backbone.hidden as f64 * 3f64.sqrt()));
        m.layers = Some(2);
        m.loops = Some(2);
        m.moe_experts = None;
        m.attn_every = None;
        push(m);
    }
    out
}

/// One ranked candidate job.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedJob {
    pub job: TrainJobSpec,
    pub features: ConfigFeatures,
    pub score: CandidateScore,
}

/// Candidate jobs around `base` (the incumbent's job, or [`base_job`]), ranked best first.
/// `dataset` (the latest [`DatasetEvent`]) retargets every candidate at the newest data.
#[must_use]
pub fn plan(
    base: &TrainJobSpec,
    history: &[ExperimentOutcome],
    dataset: Option<&DatasetEvent>,
) -> Vec<PlannedJob> {
    let mut base = base.clone();
    if let Some(d) = dataset {
        base.dataset_manifest_url = Some(d.manifest_url.clone());
        if let Some(c) = base.wt02.as_mut() {
            c.val_from_ms = Some(d.val_from_ms);
        }
    }
    let latency = base.wt02.as_ref().and_then(|c| c.latency_budget_us);
    let feats = features_from_job(&base, dataset.map(|d| d.n_records));
    let candidates = plan_grid(&feats, latency);
    rank_candidates(history, &candidates)
        .into_iter()
        .filter_map(|score| {
            let f = candidates.get(usize::try_from(score.index).ok()?)?.clone();
            let mut job = base.clone();
            apply_features(&mut job, &f);
            job.name = format!("{}-c{}", base.name, score.index);
            Some(PlannedJob {
                job,
                features: f,
                score,
            })
        })
        .collect()
}

/// How much one sweep may spend (fleet defaults, not per-project knobs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepBudget {
    pub max_jobs: usize,
    pub gpu_minutes: f64,
    /// Skip candidates less likely than this to beat the champion.
    pub min_p_beat: f64,
}

impl Default for SweepBudget {
    fn default() -> Self {
        Self {
            max_jobs: 4,
            gpu_minutes: 240.0,
            min_p_beat: 0.05,
        }
    }
}

/// The jobs one sweep runs: best first, within the budget. Always at least the top candidate.
#[must_use]
pub fn select(planned: &[PlannedJob], budget: SweepBudget) -> Vec<&PlannedJob> {
    let mut out = Vec::new();
    let mut spent = 0.0;
    for p in planned {
        if out.len() >= budget.max_jobs {
            break;
        }
        if !out.is_empty()
            && (p.score.p_beat < budget.min_p_beat
                || spent + p.score.gpu_minutes > budget.gpu_minutes)
        {
            continue;
        }
        spent += p.score.gpu_minutes;
        out.push(p);
    }
    out
}

/// `[{"job":{..},"features":{..},"score":{..}}, ..]`: the `/plan` response.
#[must_use]
pub fn plan_to_json(planned: &[PlannedJob]) -> String {
    use crate::field::WireObject;
    let mut out = String::from("[");
    for (i, p) in planned.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"job\":");
        out.push_str(&p.job.to_json());
        out.push_str(",\"features\":");
        p.features.write_json(&mut out);
        out.push_str(",\"score\":");
        p.score.write_json(&mut out);
        out.push('}');
    }
    out.push(']');
    out
}

/// Strict parse of [`plan_to_json`] output.
///
/// # Errors
/// Malformed JSON, unknown keys, or an invalid job.
pub fn parse_plan(text: &str) -> Result<Vec<PlannedJob>, crate::SchemaError> {
    use crate::field::WireObject;
    use crate::json::Value;
    let err = |m: &str| crate::SchemaError::new("plan", "", m.to_string());
    let v = crate::json::parse(text).map_err(|e| err(&e.to_string()))?;
    let Value::Arr(items) = v else {
        return Err(err("expected an array"));
    };
    items
        .iter()
        .map(|it| {
            let Value::Obj(fields) = it else {
                return Err(err("expected an object"));
            };
            let (mut job, mut features, mut score) = (None, None, None);
            for (k, v) in fields {
                match k.as_str() {
                    "job" => job = Some(TrainJobSpec::from_json_value(v)?),
                    "features" => features = Some(ConfigFeatures::from_json_value(v)?),
                    "score" => score = Some(CandidateScore::from_json_value(v)?),
                    other => return Err(crate::SchemaError::unknown("plan", other)),
                }
            }
            match (job, features, score) {
                (Some(job), Some(features), Some(score)) => Ok(PlannedJob {
                    job,
                    features,
                    score,
                }),
                _ => Err(err("job, features and score are required")),
            }
        })
        .collect()
}
