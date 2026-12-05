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

use crate::control::{
    DatasetEvent, Direction, LedgerKind, LedgerRow, PromotionEvent, PromotionOutcome, RunEvent,
    RunPhase,
};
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
        /// PonderNet halting + VoD head (DeltaNet).
        halting: bool,
        /// Training records (dataset size), when known.
        n_records: Option<u64>,
        /// Simulator training (`wt02.sim`, `--sim`): PPO on the act heads against the spec's
        /// published cartridge after the supervised pass ([`Feature::Sim`]).
        sim: bool,
        /// A `wt02` job distilled from a teacher checkpoint (`distill_from` set); `None` for
        /// other modes or when unknown. [`apply_features`]: `Some(false)` clears the job's
        /// teacher, `Some(true)` keeps it (a teacher is never invented). Appended last and
        /// omitted when `None`.
        distill: Option<bool>,
        /// A `wt02` job trained with the act teacher (imitating the logged policy:
        /// `wt02.no_act_teacher` off); `None` for other modes or when unknown. Appended last and
        /// omitted when `None`.
        act_teacher: Option<bool>,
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

impl ConfigFeatures {
    /// Only the mode (and dataset size) known: every knob absent.
    #[must_use]
    pub fn unknown(mode: &str, n_records: Option<u64>) -> Self {
        Self {
            mode: mode.to_string(),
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
            halting: false,
            n_records,
            sim: false,
            distill: None,
            act_teacher: None,
        }
    }
}

impl ConfigFeatures {
    /// Features from a ledger `arch` label, the backfilled history's only config record:
    /// `mingru-h384-l2-loops2-dt-ppo-obs204`, `deltanet-h256-l2-dh4`, or `wrl6_multihead (..,
    /// MinGRU H=128 L=2)`. Tokens: the arch (`wrl6_*` is the MinGRU runtime), `h<hidden>`,
    /// `l<layers>`, `loops<n>`, `e<epochs>`, `lr<rate>`, `moe<experts>`, `attn<every>`,
    /// `seq<len>`, `ppo` (mode `ppo_cabi`); `H=`/`L=` inside the parentheses; anything else
    /// (`dt`, `obs204`, `dh6`: derived or not a knob) is skipped. `None` without an arch.
    #[must_use]
    pub fn from_arch_label(label: &str, n_records: Option<u64>) -> Option<Self> {
        let (base, note) = label.split_once(" (").unwrap_or((label, ""));
        let mut parts = base.trim().split('-');
        // An arch name, not a knob like `h384`: at least two letters before any digit.
        let arch = parts
            .next()
            .filter(|a| a.chars().take_while(char::is_ascii_alphabetic).count() >= 2)?;
        let mut f = Self::unknown("wt02", n_records);
        f.arch = Some(
            if arch.starts_with("wrl6") {
                "mingru"
            } else {
                arch
            }
            .to_string(),
        );
        let mut set = |k: &str, v: &str| {
            let n = || v.parse::<u32>().ok();
            match k {
                "h" | "H=" => f.hidden = n(),
                "l" | "L=" => f.layers = n(),
                "loops" => f.loops = v.parse().ok(),
                "e" | "epochs" => f.epochs = n(),
                "lr" => f.lr = v.parse().ok(),
                "moe" => f.moe_experts = n(),
                "attn" => f.attn_every = n(),
                "seq" => f.seq_len = n(),
                "ppo" => f.mode = "ppo_cabi".to_string(),
                _ => {}
            }
        };
        for p in parts.chain(note.split([' ', ',', ')'])) {
            let split = p
                .find(|c: char| c.is_ascii_digit() || c == '.')
                .unwrap_or(p.len());
            let (k, v) = p.split_at(split);
            set(k, v);
        }
        Some(f)
    }
}

/// Features of a train job (`n_records` from the dataset manifest when known).
#[must_use]
pub fn features_from_job(job: &TrainJobSpec, n_records: Option<u64>) -> ConfigFeatures {
    let mut f = ConfigFeatures::unknown(job.mode.as_str(), n_records);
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
        f.halting = c.halting.is_some();
        f.sim = c.sim == Some(true);
        f.distill = Some(c.distill_from.is_some());
        f.act_teacher = Some(!c.no_act_teacher);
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

/// One experiment row of the Watt ledger, flattened for meta-learning ([`ledger_runs`]).
#[derive(Debug, Clone, PartialEq)]
pub struct LedgerRun<'a> {
    pub row: &'a LedgerRow,
    /// `<project>/<model>`.
    pub model: String,
    /// From the row's `job_spec` (`n_records` = labelled lockbox `rows`);
    /// [`ConfigFeatures::unknown`] with an empty mode when the row has no parseable job.
    pub features: ConfigFeatures,
    /// Features of the same model's previous run that had a job.
    pub prev: Option<ConfigFeatures>,
    /// `score` minus the re-scored incumbent (else `baseline`), positive = better: the lockbox
    /// score gain, not Elo.
    pub gain: Option<f64>,
    /// Chained Intelligence-Elo gained by this row ([`chained_elo_gains`], the units of
    /// [`outcomes_from_rows`] and the heuristic's `expected_elo_gain`): its `intelligence_elo`
    /// minus the same capability's previous live promotion when it is a live promotion, else 0.
    pub elo_gain: f64,
}

/// Experiment rows (any order) as [`LedgerRun`]s in time order; rebaselines and corrections
/// are skipped.
#[must_use]
pub fn ledger_runs(rows: &[LedgerRow]) -> Vec<LedgerRun<'_>> {
    let mut last: Vec<(String, ConfigFeatures)> = Vec::new();
    chained_elo_gains(rows)
        .into_iter()
        .map(|(row, _, elo_gain)| {
            let model = format!("{}/{}", row.project, row.model);
            let features = row
                .job_spec
                .as_deref()
                .and_then(|j| TrainJobSpec::from_json(j).ok())
                .map(|j| features_from_job(&j, row.rows));
            let slot = last.iter().position(|(m, _)| *m == model);
            let prev = slot.map(|i| last[i].1.clone());
            match (slot, &features) {
                (Some(i), Some(f)) => last[i].1 = f.clone(),
                (None, Some(f)) => last.push((model.clone(), f.clone())),
                _ => {}
            }
            let features = features.unwrap_or_else(|| ConfigFeatures::unknown("", row.rows));
            let sign = if row.direction == Some(Direction::LowerIsBetter) {
                -1.0
            } else {
                1.0
            };
            let gain = row
                .score
                .zip(row.incumbent_score.or(row.baseline))
                .map(|(s, b)| sign * (s - b));
            LedgerRun {
                row,
                model,
                features,
                prev,
                gain,
                elo_gain,
            }
        })
        .collect()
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

/// Experiment rows (any order) in time order (stable), each with whether it is a live
/// (uncorrected) promotion and the chained Intelligence-Elo it gained: its `intelligence_elo`
/// minus the same `<project>/<model>/<capability>`'s previous live promotion (0 for the first,
/// for rows that are not live promotions, and for rows without `intelligence_elo`). The one
/// definition of a run's Elo gain: [`outcomes_from_rows`] sums it per job, [`ledger_runs`]
/// carries it per row (`watt::ledger`'s `elo_delta`).
#[must_use]
pub fn chained_elo_gains(rows: &[LedgerRow]) -> Vec<(&LedgerRow, bool, f64)> {
    let demoted = crate::control::demoted_keys(&rows.iter().collect::<Vec<_>>());
    let mut sorted: Vec<&LedgerRow> = rows
        .iter()
        .filter(|r| r.kind == LedgerKind::Experiment)
        .collect();
    sorted.sort_by_key(|r| r.ts_ms);
    let mut last_elo: Vec<(String, f64)> = Vec::new();
    sorted
        .into_iter()
        .map(|r| {
            let live = crate::control::is_live_promotion(r, &demoted);
            let delta = match (live, r.intelligence_elo) {
                (true, Some(e)) => {
                    let key = format!("{}/{}/{}", r.project, r.model, r.capability);
                    let prev = last_elo.iter_mut().find(|(k, _)| *k == key);
                    let d = prev.as_ref().map_or(0.0, |(_, p)| e - *p);
                    match prev {
                        Some(slot) => slot.1 = e,
                        None => last_elo.push((key, e)),
                    }
                    d
                }
                _ => 0.0,
            };
            (r, live, delta)
        })
        .collect()
}

/// [`ExperimentOutcome`]s from Mission Control's own ledger rows (experiment rows with a
/// `job_spec`), one per job: `beat` when any of the job's rows is a live (uncorrected)
/// promotion, `elo_delta` the sum over those rows of `intelligence_elo` minus the same
/// capability's previous live promotion (0 for the first), `gpu_minutes` from the rows.
/// Rows without a parseable `job_spec` are skipped. Order: the job's first row in time.
#[must_use]
pub fn outcomes_from_rows(rows: &[LedgerRow]) -> Vec<ExperimentOutcome> {
    let mut out: Vec<ExperimentOutcome> = Vec::new();
    for (r, live, delta) in chained_elo_gains(rows) {
        // The job when recorded; else the arch label backfilled rows carry
        // (`mingru-h384-l3-loops2`).
        let features = r
            .job_spec
            .as_deref()
            .and_then(|j| TrainJobSpec::from_json(j).ok())
            .map(|job| features_from_job(&job, r.rows))
            .or_else(|| ConfigFeatures::from_arch_label(r.arch.as_deref()?, r.rows));
        let Some(features) = features else {
            continue;
        };
        let id = crate::control::run_key(r);
        let gpu = r.gpu_minutes.unwrap_or(0.0);
        match out.iter_mut().find(|o| o.run_id == id) {
            Some(o) => {
                o.beat |= live;
                o.elo_delta += delta;
                o.gpu_minutes = o.gpu_minutes.max(gpu);
            }
            None => out.push(ExperimentOutcome {
                run_id: id,
                features,
                beat: live,
                elo_delta: delta,
                gpu_minutes: gpu,
            }),
        }
    }
    out
}

fn lg(v: Option<f64>) -> Option<f64> {
    v.filter(|x| *x > 0.0).map(f64::log2)
}

/// Normalized numeric vector (absent values are skipped in distances).
fn vector(f: &ConfigFeatures) -> [Option<f64>; 13] {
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
        Some(if f.sim { 2.0 } else { 0.0 }),
        f.act_teacher.map(|t| if t { 2.0 } else { 0.0 }),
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

/// `history` items with their similarity to `candidate` (the config kernel), skipping the
/// negligible ones (`w < 1e-6`).
fn similar<'h>(
    history: &'h [ExperimentOutcome],
    candidate: &'h ConfigFeatures,
) -> impl Iterator<Item = (f64, &'h ExperimentOutcome)> + 'h {
    history
        .iter()
        .map(move |h| (kernel(candidate, &h.features), h))
        .filter(|(w, _)| *w >= 1e-6)
}

/// Pseudo-observations of the heuristic's prior ([`expected_label`]).
pub const PRIOR_WEIGHT: f64 = 4.0;

/// The heuristic's one estimator: the expected `label` of a job of config `candidate`, as the
/// similarity-weighted mean of the label over `history` (`w` = the config kernel) shrunk
/// toward `prior` by [`PRIOR_WEIGHT`] pseudo-observations, `(4·prior + Σ w·label) / (4 + Σ w)`;
/// and the evidence `Σ w`. With a 0/1 label and `prior` 1/4 it is the Beta(1, 3) posterior
/// mean `(1 + Σ w·label) / (4 + Σ w)` ([`p_label`]).
#[must_use]
pub fn expected_label(
    history: &[ExperimentOutcome],
    candidate: &ConfigFeatures,
    prior: f64,
    label: impl Fn(&ExperimentOutcome) -> f64,
) -> (f64, f64) {
    let (sw, sy) = similar(history, candidate)
        .fold((0.0, 0.0), |(sw, sy), (w, h)| (sw + w, sy + w * label(h)));
    ((PRIOR_WEIGHT * prior + sy) / (PRIOR_WEIGHT + sw), sw)
}

/// The heuristic's P(`label`) for `candidate`: [`expected_label`] of the 0/1 label with
/// prior 1/4, i.e. the Beta(1, 3) posterior mean, and the evidence. [`rank_candidates`]'
/// `p_beat` (label: live promotion, `beat`) and any other binary outcome of past jobs (e.g.
/// watt-meta's `heuristic_p_beats`: the job beat the incumbent on its lockbox).
#[must_use]
pub fn p_label(
    history: &[ExperimentOutcome],
    candidate: &ConfigFeatures,
    label: impl Fn(&ExperimentOutcome) -> bool,
) -> (f64, f64) {
    expected_label(history, candidate, 0.25, |h| f64::from(u8::from(label(h))))
}

/// The heuristic's expected chained-Elo gain of a job of config `candidate`, unconditionally
/// (the label is 0 unless the job promoted): [`expected_label`] of `elo_delta`, shrunk toward
/// the history's mean `elo_delta` (0 for an empty history). An estimate of the very label
/// `outcomes_from_rows` gives every job, so its mean over jobs tracks the realized mean.
///
/// Not [`rank_candidates`]' `p_beat · expected_elo_gain`: that multiplies P(live promotion)
/// under a 1/4 prior by `E[gain | positive gain]` (only wins with `elo_delta > 0`, plus a
/// median-win prior), so it overstates the expected gain whenever promotions with zero gain
/// (a capability's first) or few promotions are in the history.
#[must_use]
pub fn expected_elo_gain(history: &[ExperimentOutcome], candidate: &ConfigFeatures) -> f64 {
    let prior = if history.is_empty() {
        0.0
    } else {
        history.iter().map(|h| h.elo_delta).sum::<f64>() / history.len() as f64
    };
    expected_label(history, candidate, prior, |h| h.elo_delta).0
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
            let (p_beat, evidence) = p_label(history, c, |h| h.beat);
            let (mut sg, mut swin, mut sc, mut scw) = (0.0, 0.0, 0.0, 0.0);
            for (w, h) in similar(history, c) {
                if h.beat && h.elo_delta > 0.0 {
                    sg += w * h.elo_delta;
                    swin += w;
                }
                if h.gpu_minutes > 0.0 {
                    sc += w * h.gpu_minutes;
                    scw += w;
                }
            }
            let expected_elo_gain = (sg + median_win) / (swin + 1.0);
            let gpu_minutes = if scw > 0.0 { sc / scw } else { mean_cost };
            CandidateScore {
                index: i as u64,
                p_beat,
                expected_elo_gain,
                gpu_minutes,
                score: p_beat * expected_elo_gain / gpu_minutes.max(1.0),
                evidence,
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
/// term off), SSL next-event, uncertainty loss weighting. Optional blocks (halting, MoE, SWA) are
/// planner on/off candidates.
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
        // `--schema-hash` takes a decimal u64; the DatasetEvent carries hex.
        c.schema_hash = u64::from_str_radix(dataset.schema_hash.trim_start_matches("0x"), 16)
            .ok()
            .map(|h| h.to_string());
        c.group_by_tenant = Some(true);
        c.latency_budget_us = latency_budget_us;
        c.val_from_ms = Some(dataset.val_from_ms);
        c.spec.clone_from(&dataset.spec_ref);
        c.event_tokens = wt02_supports("event_tokens");
        c.ssl_next_event = wt02_supports("ssl_next_event");
        if wt02_supports("loss_weighting") {
            c.loss_weighting = Some("uncertainty".to_string());
        }
        // PonderNet + VoD start off (no gain on the pilot); the planner tries them on.
    }
    job
}

/// `base` with `f`'s knobs ([`apply_features`]): the job a decoded config trains as (e.g.
/// `watt_rl_sdk::meta_rank::propose`'s), keeping the base's name, dataset and every field
/// `f` does not carry.
#[must_use]
pub fn job_from_features(base: &TrainJobSpec, f: &ConfigFeatures) -> TrainJobSpec {
    let mut job = base.clone();
    apply_features(&mut job, f);
    job
}

/// Write `f`'s knobs into `job` (keeping DeltaNet heads consistent with `hidden`).
pub fn apply_features(job: &mut TrainJobSpec, f: &ConfigFeatures) {
    if let Some(c) = job.wt02.as_mut() {
        if f.distill == Some(false) {
            c.distill_from = None;
        }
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
        c.sim = f.sim.then_some(true);
        if let Some(t) = f.act_teacher {
            c.no_act_teacher = !t;
        }
        let deltanet = c.arch.as_deref() == Some("deltanet");
        c.halting = (f.halting && deltanet).then(|| "pondernet".to_string());
        c.vod_head = f.halting && deltanet;
        c.deltanet_heads = f
            .hidden
            .filter(|_| deltanet || c.arch.as_deref() == Some("auto"))
            .map(|h| crate::recipe::heads_for(h as usize) as u32);
        if c.moe_experts.is_none() {
            c.moe_top_k = None;
        } else if c.moe_top_k.is_none() {
            c.moe_top_k = Some(2);
        }
        if c.attn_every.is_none() {
            c.attn_window = None;
        }
        // `auto` sizes SWA and MoE itself; watt-train refuses explicit flags with it.
        if c.arch.as_deref() == Some("auto") {
            c.moe_experts = None;
            c.moe_top_k = None;
            c.attn_every = None;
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
    // Optional blocks on/off: the recipe's choices are prior centers, not rules.
    let mut t = moe_on(base);
    if base.moe_experts.is_some() {
        t = base.clone();
        t.moe_experts = None;
    }
    push(t);
    let mut t = base.clone();
    t.attn_every = if base.attn_every.is_some() {
        None
    } else {
        base.layers
    };
    push(t);
    let mut t = base.clone();
    t.loops = Some(if base.loops.unwrap_or(1) > 1 { 1 } else { 2 });
    push(t);
    if base.arch.as_deref() == Some("deltanet") {
        let mut t = base.clone();
        t.halting = !base.halting;
        push(t);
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
        // looped twice, hidden ×√3 (at the pilot's 90k records: H384 L2 ×2, the Gen 7 backbone).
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

/// `f` with sparse MoE on (4 experts unless set): explicit MoE needs `arch: "deltanet"` in
/// `watt-train` (`auto` sizes MoE itself and refuses the flags), so any other arch becomes
/// `"deltanet"`.
fn moe_on(f: &ConfigFeatures) -> ConfigFeatures {
    let mut t = f.clone();
    t.arch = Some("deltanet".to_string());
    t.moe_experts = Some(f.moe_experts.unwrap_or(4));
    t
}

/// One ranked candidate job.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedJob {
    pub job: TrainJobSpec,
    pub features: ConfigFeatures,
    pub score: CandidateScore,
    /// The probability the sweep picked this job for its slot ([`select_logged`] with
    /// [`SweepBudget::explore`]; `1` for a deterministic slot). `None` from [`plan_with`] and
    /// without exploration. Mission Control writes it to the job's `LedgerRow::propensity`.
    pub propensity: Option<f64>,
}

/// A feature [`plan_with`] always emits a candidate for and [`select`] reserves a slot for, so
/// it runs end to end in real jobs. Tagged on the wire by the job-name suffix `-{suffix}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Feature {
    /// The latency-bound student distilled from the champion ([`student_of`]).
    Distill,
    /// Sparse MoE (4 experts, top-2) on a DeltaNet/`auto` backbone.
    Moe,
    /// `arch: "auto"` at twice the incumbent's hidden width.
    Larger,
    /// The base config with simulator training on (`wt02.sim`, `--sim`): planned only when
    /// [`PlanInputs::simulator_available`], so the lockbox decides whether it helps.
    Sim,
}

impl Feature {
    pub const ALL: [Self; 4] = [Self::Distill, Self::Moe, Self::Larger, Self::Sim];

    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Distill => "distill",
            Self::Moe => "moe",
            Self::Larger => "larger",
            Self::Sim => "sim",
        }
    }

    /// The feature `job` exercises, from its name suffix.
    #[must_use]
    pub fn of(job: &TrainJobSpec) -> Option<Self> {
        Self::of_name(&job.name)
    }

    /// The feature a job or packed-candidate name (`c13-moe`, `<job>#c13-moe`) exercises.
    #[must_use]
    pub fn of_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| {
            name.strip_suffix(f.suffix())
                .is_some_and(|n| n.ends_with('-'))
        })
    }
}

/// Optional [`plan_with`] inputs (all `None` / `false` by default).
#[derive(Debug, Clone, Copy, Default)]
pub struct PlanInputs<'a> {
    /// Adds the size the fitted law predicts is best (a refit prior center).
    pub law: Option<&'a ScalingLaw>,
    /// The champion's checkpoint (`r2://...`): adds its distilled student ([`Feature::Distill`]).
    pub teacher_checkpoint: Option<&'a str>,
    /// The teacher's event schema hash: its job's `wt02.schema_hash` (decimal, as [`base_job`]
    /// writes it). When it is
    /// not the dataset's, no student is planned: a teacher on another event schema cannot run
    /// on this tape (watt-meta: a 23-wide Gen 1 under a 28-wide dataset).
    pub teacher_schema_hash: Option<&'a str>,
    /// The student's per-step latency budget; `None` = the base job's `latency_budget_us`. With
    /// neither (or unknown `n_records`), no student is planned: [`student_of`] needs a budget.
    pub latency_budget_us: Option<u32>,
    /// Rank with this scorer instead of [`rank_candidates`]' score (the heuristic stays the
    /// default). `p_beat`, `expected_elo_gain` and `gpu_minutes` stay the heuristic's, so
    /// [`select`]'s budget and `min_p_beat` work unchanged; only the order changes.
    pub ranker: Option<Ranker<'a>>,
    /// The spec's simulator cartridge can be trained against: adds the base config with
    /// `sim: Some(true)` ([`Feature::Sim`]) for a `wt02` base. Mission Control sets it when the
    /// project spec names a `simulator` and `watt_client::cartridge::resolve` succeeds for the
    /// trainer's target triple (a published build exists); never otherwise, since a missing
    /// cartridge fails the job.
    pub simulator_available: bool,
    /// The project spec has an act teacher ([`crate::spec::ProjectSpec::has_act_teacher`]):
    /// every sweep plans both arms, the base config with the teacher as it is and flipped
    /// (`--no-act-teacher`), so the lockbox decides; neither arm is a default.
    pub act_teacher: bool,
}

/// An external candidate scorer for [`PlanInputs::ranker`] (e.g. the Meta model through
/// `watt_rl_sdk::meta_rank::ranker`): one score per candidate, in the candidates' order,
/// higher is better. A missing or non-finite score ranks last.
#[derive(Clone, Copy)]
pub struct Ranker<'a>(pub &'a dyn Fn(&[ConfigFeatures]) -> Vec<f64>);

impl std::fmt::Debug for Ranker<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Ranker(..)")
    }
}

/// Candidate jobs around `base` (the incumbent's job, or [`base_job`]), ranked best first.
/// `dataset` (the latest [`DatasetEvent`]) retargets every candidate at the newest data.
#[must_use]
pub fn plan(
    base: &TrainJobSpec,
    history: &[ExperimentOutcome],
    dataset: Option<&DatasetEvent>,
) -> Vec<PlannedJob> {
    plan_with(base, history, dataset, PlanInputs::default())
}

/// [`plan`] plus the size a fitted [`ScalingLaw`] predicts is best (a refit prior center).
#[must_use]
pub fn plan_with_law(
    base: &TrainJobSpec,
    history: &[ExperimentOutcome],
    dataset: Option<&DatasetEvent>,
    law: Option<&ScalingLaw>,
) -> Vec<PlannedJob> {
    let inputs = PlanInputs {
        law,
        ..PlanInputs::default()
    };
    plan_with(base, history, dataset, inputs)
}

/// The base every candidate of a sweep is built on (by [`plan_with`] and by Meta's proposals,
/// `meta_rank::propose` + [`job_from_features`]): the incumbent's job with everything the
/// latest `dataset` decides refreshed (manifest url, `val_from_ms`, `obs_dim`, heads,
/// `act_dim`, `schema_hash`, spec: an older champion's job carries its own, possibly narrower
/// schema), and `sim` stripped unless a simulator is available (an incumbent trained with
/// `--sim` cannot pass it on without a published cartridge).
#[must_use]
pub fn refresh_base(
    base: &TrainJobSpec,
    dataset: Option<&DatasetEvent>,
    simulator_available: bool,
) -> TrainJobSpec {
    let mut base = base.clone();
    if let Some(d) = dataset {
        base.dataset_manifest_url = Some(d.manifest_url.clone());
        if let Some(c) = base.wt02.as_mut() {
            let fresh = base_job(d, c.latency_budget_us);
            if let Some(f) = fresh.wt02 {
                c.val_from_ms = f.val_from_ms;
                c.obs_dim = f.obs_dim;
                c.head_names = f.head_names;
                c.act_dim = f.act_dim;
                c.schema_hash = f.schema_hash;
                c.spec = f.spec;
            }
        }
    }
    if !simulator_available {
        if let Some(c) = base.wt02.as_mut() {
            c.sim = None;
        }
    }
    base
}

/// [`plan`] with [`PlanInputs`], plus one candidate per [`Feature`] it can build, named
/// `{base}-c{i}-{suffix}`: MoE always, larger when the base has a hidden width, distill for a
/// `wt02` base given a teacher checkpoint, `n_records` and a latency budget, sim for a `wt02`
/// base when [`PlanInputs::simulator_available`].
#[must_use]
pub fn plan_with(
    base: &TrainJobSpec,
    history: &[ExperimentOutcome],
    dataset: Option<&DatasetEvent>,
    inputs: PlanInputs<'_>,
) -> Vec<PlannedJob> {
    let base = refresh_base(base, dataset, inputs.simulator_available);
    let latency = base.wt02.as_ref().and_then(|c| c.latency_budget_us);
    let feats = features_from_job(&base, dataset.map(|d| d.n_records));
    let mut candidates = plan_grid(&feats, latency);
    let mut tags: Vec<Option<Feature>> = vec![None; candidates.len()];
    let mut add = |c: ConfigFeatures, tag: Option<Feature>| {
        let i = candidates.iter().position(|x| *x == c).unwrap_or_else(|| {
            candidates.push(c);
            tags.push(None);
            candidates.len() - 1
        });
        tags[i] = tag.or(tags[i]);
    };
    let best = inputs.law.zip(feats.n_records.zip(feats.layers));
    if let Some(h) = best.and_then(|(law, (n, l))| law.best_hidden(n, l, latency)) {
        add(
            ConfigFeatures {
                hidden: Some(h),
                ..feats.clone()
            },
            None,
        );
    }
    add(moe_on(&feats), Some(Feature::Moe));
    if let Some(h) = feats.hidden {
        let mut c = feats.clone();
        c.arch = Some("auto".to_string());
        c.hidden = Some(round32(f64::from(h) * 2.0));
        add(c, Some(Feature::Larger));
    }
    if inputs.act_teacher {
        if let Some(t) = feats.act_teacher {
            add(
                ConfigFeatures {
                    act_teacher: Some(!t),
                    ..feats.clone()
                },
                None,
            );
        }
    }
    if inputs.simulator_available && base.wt02.is_some() {
        add(
            ConfigFeatures {
                sim: true,
                ..feats.clone()
            },
            Some(Feature::Sim),
        );
    }
    let lat = inputs.latency_budget_us.or(latency);
    let same_schema = match (inputs.teacher_schema_hash, dataset) {
        (Some(t), Some(d)) => {
            t.trim().parse::<u64>().ok()
                == u64::from_str_radix(d.schema_hash.trim().trim_start_matches("0x"), 16).ok()
        }
        _ => true,
    };
    let teacher = base
        .wt02
        .as_ref()
        .and(inputs.teacher_checkpoint)
        .filter(|_| same_schema);
    let student = match (teacher, feats.n_records, lat) {
        (Some(ckpt), Some(n), Some(lat)) => {
            let s = student_of(&base, ckpt, n, lat);
            candidates.push(features_from_job(&s, Some(n)));
            tags.push(Some(Feature::Distill));
            Some((candidates.len() - 1, s))
        }
        _ => None,
    };
    let mut ranked = rank_candidates(history, &candidates);
    if let Some(Ranker(score_of)) = inputs.ranker {
        let ext = score_of(&candidates);
        for s in &mut ranked {
            s.score = usize::try_from(s.index)
                .ok()
                .and_then(|i| ext.get(i))
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(f64::NEG_INFINITY);
        }
        ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
    ranked
        .into_iter()
        .filter_map(|score| {
            let i = usize::try_from(score.index).ok()?;
            let f = candidates.get(i)?.clone();
            let mut job = base.clone();
            match &student {
                Some((si, s)) if *si == i => job.clone_from(s),
                _ => apply_features(&mut job, &f),
            }
            // Named by its config, never its lineage: the root of the base's name.
            let root = root_name(&base.name);
            job.name = match tags[i] {
                Some(t) => format!("{root}-c{i}-{}", t.suffix()),
                None => format!("{root}-c{i}"),
            };
            Some(PlannedJob {
                job,
                features: f,
                score,
                propensity: None,
            })
        })
        .fold(Vec::<PlannedJob>::new(), |mut out, p| {
            // Two feature sets can build the same job (a knob the job does not carry, e.g.
            // under `--arch auto`): keep the better-ranked one, never spend a slot twice.
            if !out.iter().any(|q| trains_as(&q.job, &p.job)) {
                out.push(p);
            }
            out
        })
}

/// Estimated CPU microseconds per decision step of `job`'s model
/// ([`crate::recipe::est_step_us`]): its `hidden` / `layers` / `attn_window`, with sizes the job
/// leaves to the trainer (`--arch auto`) taken from the recipe derived for `n_records`. `None`
/// for a non-wt02 job, or unset sizes without `n_records`.
#[must_use]
pub fn job_step_us(job: &TrainJobSpec, n_records: Option<u64>) -> Option<f64> {
    let c = job.wt02.as_ref()?;
    let derived = n_records.map(|n| {
        crate::recipe::derive_recipe(n, None, crate::recipe::CpuProfile::default()).backbone
    });
    let hidden = c
        .hidden
        .map(|h| h as usize)
        .or(derived.as_ref().map(|b| b.hidden))?;
    let layers = c
        .layers
        .map(|l| l as usize)
        .or(derived.as_ref().map(|b| b.layers))?;
    let window = c
        .attn_window
        .map(|w| w as usize)
        .or(derived.as_ref().map(|b| b.attn_window))
        .unwrap_or(0);
    Some(crate::recipe::est_step_us(
        hidden,
        layers,
        window,
        crate::recipe::CpuProfile::default(),
    ))
}

/// Whether `job`'s model is estimated over the per-step `budget_us` ([`job_step_us`]), so only
/// a distilled student of it can promote. Unknown size counts as over (needs a student). Mission
/// Control holds a full model as a teacher only when this is true, not for any budget.
#[must_use]
pub fn over_budget(job: &TrainJobSpec, n_records: Option<u64>, budget_us: u32) -> bool {
    job_step_us(job, n_records).is_none_or(|us| us > f64::from(budget_us))
}

/// The teacher for a latency-bound student when the champion can't be one (no champion yet,
/// or one on another event schema): the held experiment row of `spec_version` with the best
/// positive LCB (then score). Mission Control maps it to its checkpoint and `wt02.schema_hash`
/// for [`PlanInputs::teacher_checkpoint`] / [`PlanInputs::teacher_schema_hash`], so the next
/// pack reserves a distill slot for it ([`Feature::Distill`]).
#[must_use]
pub fn best_held_teacher<'a>(
    rows: &'a [crate::control::LedgerRow],
    spec_version: &str,
) -> Option<&'a crate::control::LedgerRow> {
    use crate::control::{LedgerKind, Verdict};
    rows.iter()
        .filter(|r| {
            r.kind == LedgerKind::Experiment
                && r.verdict == Some(Verdict::Held)
                && r.spec_version.as_deref() == Some(spec_version)
                && r.lcb.is_some_and(|l| l > 0.0)
        })
        .max_by(|a, b| {
            let k = |r: &crate::control::LedgerRow| (r.lcb.unwrap_or(0.0), r.score.unwrap_or(0.0));
            let (ka, kb) = (k(a), k(b));
            ka.0.total_cmp(&kb.0).then(ka.1.total_cmp(&kb.1))
        })
}

/// How much one sweep may spend (fleet defaults, not per-project knobs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepBudget {
    pub max_jobs: usize,
    pub gpu_minutes: f64,
    /// Skip candidates less likely than this to beat the champion.
    pub min_p_beat: f64,
    /// Reserve a slot for the best candidate of each [`Feature`] (ignoring `min_p_beat`).
    pub reserve_features: bool,
    /// Sample the non-reserved slots instead of taking them by score (`None` = greedy).
    pub explore: Option<Explore>,
}

impl Default for SweepBudget {
    fn default() -> Self {
        Self {
            max_jobs: 4,
            gpu_minutes: 240.0,
            min_p_beat: 0.05,
            reserve_features: true,
            explore: None,
        }
    }
}

/// Exploration for [`select`]: each non-reserved slot draws from the eligible candidates `E`
/// with probability `eps / |E| + (1 - eps) · softmax(score / temperature)` (so it sums to 1
/// over `E`), deterministically per `seed`. The draw's probability is the job's logged
/// propensity, which makes off-policy (IPS) value of another policy defined on the ledger.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Explore {
    /// Uniform mixing weight in `[0, 1]`.
    pub eps: f64,
    /// Softmax temperature in score units (`> 0`; smaller is greedier).
    pub temperature: f64,
    /// Vary per sweep (and log it): the same seed and candidates give the same picks.
    pub seed: u64,
}

impl Explore {
    /// The draw distribution over `eligible` (indices into `planned`), summing to 1.
    fn probs(&self, planned: &[PlannedJob], eligible: &[usize]) -> Vec<f64> {
        let t = self.temperature.max(1e-12);
        let eps = self.eps.clamp(0.0, 1.0);
        let z: Vec<f64> = eligible
            .iter()
            .map(|&i| planned[i].score.score / t)
            .map(|z| if z.is_finite() { z } else { f64::MIN })
            .collect();
        let top = z.iter().copied().fold(f64::MIN, f64::max);
        let w: Vec<f64> = z.iter().map(|z| (z - top).exp()).collect();
        let sum: f64 = w.iter().sum();
        let n = eligible.len() as f64;
        w.iter().map(|w| eps / n + (1.0 - eps) * w / sum).collect()
    }
}

/// splitmix64 (the deterministic generator [`crate::score::paired_lcb`] uses too).
fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The jobs one sweep runs, best first, within the budget: the top candidate always, then (with
/// `reserve_features`) the best of each [`Feature`], then the rest by score. A candidate whose
/// job trains the same bytes as one already picked (equal but for its name; e.g. features the
/// arch ignores) is dropped.
///
/// With [`SweepBudget::explore`] the top candidate and reserved slots stay deterministic and
/// every other slot is drawn ([`Explore`]) from the candidates still eligible (not picked, not
/// the same training, `p_beat >= min_p_beat`, within the GPU budget).
#[must_use]
pub fn select(planned: &[PlannedJob], budget: SweepBudget) -> Vec<&PlannedJob> {
    pick(planned, budget)
        .picks
        .into_iter()
        .map(|(i, _)| &planned[i])
        .collect()
}

/// [`select`]'s jobs with [`PlannedJob::propensity`] set when exploring: the draw's
/// probability for a sampled slot, `1` for a deterministic one.
#[must_use]
pub fn select_logged(planned: &[PlannedJob], budget: SweepBudget) -> Vec<PlannedJob> {
    pick(planned, budget)
        .picks
        .into_iter()
        .map(|(i, p)| PlannedJob {
            propensity: p,
            ..planned[i].clone()
        })
        .collect()
}

/// The sweep's whole candidate set for `LedgerRow::candidate_set`, in `planned` order:
/// `[{"name","features","score","selected","propensity"?}, ..]`. `propensity` is the first
/// sampled slot's draw distribution (it sums to 1 over the candidates that carry it; ineligible
/// ones carry 0); it is omitted for deterministic slots and when not exploring. Each job's own
/// propensity for the slot it filled is [`select_logged`]'s.
#[must_use]
pub fn candidate_set_json(planned: &[PlannedJob], budget: SweepBudget) -> String {
    let picked = pick(planned, budget);
    set_json(planned, &picked, picked.first_draw.as_deref())
}

/// Per pick (its job name), the candidate set as drawn for that pick's slot: the
/// [`candidate_set_json`] document with `propensity` = the distribution that slot was sampled
/// from (omitted for a deterministic slot: the top candidate and reserved features). The
/// row of each heuristic-chosen candidate carries its own document, so every sampled slot is
/// judgeable off-policy (per-factor marginals), not only the first. Same seed, same picks as
/// [`select_logged`].
#[must_use]
pub fn candidate_sets_json(planned: &[PlannedJob], budget: SweepBudget) -> Vec<(String, String)> {
    let picked = pick(planned, budget);
    picked
        .picks
        .iter()
        .map(|&(i, _)| {
            let draw = picked
                .draws
                .iter()
                .find(|(q, _)| *q == i)
                .map(|(_, d)| d.as_slice());
            (
                planned[i].job.name.clone(),
                set_json(planned, &picked, draw),
            )
        })
        .collect()
}

fn set_json(planned: &[PlannedJob], picked: &Picked, draw: Option<&[(usize, f64)]>) -> String {
    use crate::field::WireObject;
    let mut out = String::from("[");
    for (i, p) in planned.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        crate::json::push_str(&mut out, &p.job.name);
        out.push_str(",\"features\":");
        p.features.write_json(&mut out);
        out.push_str(",\"score\":");
        p.score.write_json(&mut out);
        out.push_str(",\"selected\":");
        out.push_str(if picked.picks.iter().any(|(q, _)| *q == i) {
            "true"
        } else {
            "false"
        });
        if let Some(d) = draw {
            if !picked.fixed.contains(&i) {
                let q = d.iter().find(|(j, _)| *j == i).map_or(0.0, |(_, q)| *q);
                out.push_str(&format!(",\"propensity\":{q}"));
            }
        }
        out.push('}');
    }
    out.push(']');
    out
}

/// What [`pick`] chose.
struct Picked {
    /// `(index, propensity)` in index order.
    picks: Vec<(usize, Option<f64>)>,
    /// The deterministic slots (top candidate and reserved features).
    fixed: Vec<usize>,
    /// The first sampled slot's draw distribution (exploring only).
    first_draw: Option<Vec<(usize, f64)>>,
    /// Every sampled slot's draw distribution, keyed by the index it drew.
    draws: Vec<(usize, Vec<(usize, f64)>)>,
}

fn pick(planned: &[PlannedJob], budget: SweepBudget) -> Picked {
    let mut out: Vec<(usize, Option<f64>)> = Vec::new();
    let mut spent = 0.0;
    let fixed_p = budget.explore.map(|_| 1.0);
    let reserved = Feature::ALL
        .into_iter()
        .filter(|_| budget.reserve_features)
        .filter_map(|f| planned.iter().position(|p| Feature::of(&p.job) == Some(f)));
    let fixed: Vec<usize> = (0..planned.len().min(1)).chain(reserved).collect();
    let rest = (1..planned.len()).filter(|_| budget.explore.is_none());
    let order: Vec<(usize, bool)> = fixed
        .iter()
        .map(|&i| (i, true))
        .chain(rest.map(|i| (i, false)))
        .collect();
    let fits = |out: &[(usize, Option<f64>)], spent: f64, i: usize, reserve: bool| {
        let p = &planned[i];
        if out
            .iter()
            .any(|&(q, _)| same_training(&planned[q].job, &p.job))
        {
            return false;
        }
        out.is_empty()
            || !((!reserve && p.score.p_beat < budget.min_p_beat)
                || spent + p.score.gpu_minutes > budget.gpu_minutes)
    };
    for (i, reserve) in order {
        if out.len() >= budget.max_jobs {
            break;
        }
        if fits(&out, spent, i, reserve) {
            spent += planned[i].score.gpu_minutes;
            out.push((i, fixed_p));
        }
    }
    let mut first_draw = None;
    let mut draws = Vec::new();
    if let Some(ex) = budget.explore {
        let mut state = ex.seed;
        while out.len() < budget.max_jobs {
            let eligible: Vec<usize> = (0..planned.len())
                .filter(|i| !fixed.contains(i) && !out.iter().any(|(q, _)| q == i))
                .filter(|&i| fits(&out, spent, i, false))
                .collect();
            if eligible.is_empty() {
                break;
            }
            let probs = ex.probs(planned, &eligible);
            let u = (splitmix(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
            let mut acc = 0.0;
            let mut k = eligible.len() - 1;
            for (j, q) in probs.iter().enumerate() {
                acc += q;
                if u < acc {
                    k = j;
                    break;
                }
            }
            let dist: Vec<(usize, f64)> = eligible.iter().copied().zip(probs.clone()).collect();
            first_draw.get_or_insert_with(|| dist.clone());
            draws.push((eligible[k], dist));
            spent += planned[eligible[k]].score.gpu_minutes;
            out.push((eligible[k], Some(probs[k])));
        }
        first_draw.get_or_insert_with(Vec::new);
    }
    out.sort_unstable_by_key(|(i, _)| *i);
    Picked {
        picks: out,
        fixed,
        first_draw,
        draws,
    }
}

/// `a` and `b` train identically: equal in every field but `name`.
fn same_training(a: &TrainJobSpec, b: &TrainJobSpec) -> bool {
    TrainJobSpec {
        name: b.name.clone(),
        ..a.clone()
    } == *b
}

// ---------------------------------------------------------------------------------------------
// Packed sweep: K candidates in one job over the same loaded shards
// ---------------------------------------------------------------------------------------------

/// Below this many dataset records Mission Control submits a sweep as one packed job
/// ([`pack`]). A candidate trains about `14 · sqrt(90k · n)` record-steps (the recipe's epochs
/// rule): about 1.9M at 200k records, minutes on one GPU, the same order as a job's fixed cost
/// (scheduling, image start, shard staging, lockbox release). Below it that fixed cost dominates
/// and is paid once instead of K times; above it candidates gain more from running in parallel
/// on K nodes than packing saves.
pub const PACK_BELOW_RECORDS: u64 = 200_000;

/// Whether Mission Control packs `dataset`'s sweep: fewer than [`PACK_BELOW_RECORDS`] records
/// and a `watt-train` that implements `--candidates` (the `candidates` row of the wt02 field
/// table is `Trainer`).
#[must_use]
pub fn should_pack(dataset: &DatasetEvent) -> bool {
    dataset.n_records < PACK_BELOW_RECORDS && wt02_supports("candidates")
}

/// `(job, candidate)` of a planner name `<job>-c<i>[-<feature>]`; `(name, None)` otherwise.
fn split_candidate(name: &str) -> (&str, Option<&str>) {
    let tail_ok = |t: &str| {
        let rest = t.trim_start_matches(|c: char| c.is_ascii_digit());
        rest.len() < t.len() && (rest.is_empty() || rest.starts_with('-'))
    };
    match name.rfind("-c") {
        Some(i) if tail_ok(&name[i + 2..]) => (&name[..i], Some(&name[i + 1..])),
        _ => (name, None),
    }
}

/// A job name's root: before any `#candidate`, with the planner's suffixes (`-packed`,
/// `-student`, `-try`, `-c<i>[-feature]`) stripped repeatedly, so a candidate is named by its
/// config and promotions never nest (`x-c17-student-packed#c16-larger-packed-try` → `x`).
pub(crate) fn root_name(name: &str) -> &str {
    let mut n = name.split('#').next().unwrap_or(name);
    loop {
        let before = n;
        for s in ["-packed", "-student", "-try"] {
            n = n.strip_suffix(s).unwrap_or(n);
        }
        // `-c<digits>` or `-c<digits>-<feature>` at the end.
        if let Some(i) = n.rfind("-c") {
            let tail = &n[i + 2..];
            let digits = tail.split('-').next().unwrap_or("");
            let rest = tail.get(digits.len()..).unwrap_or("");
            let feature = rest.strip_prefix('-');
            let known = feature.is_none_or(|f| Feature::ALL.iter().any(|x| x.suffix() == f));
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && known {
                n = &n[..i];
            }
        }
        if n == before {
            return n;
        }
    }
}

/// `a` and `b` train the same model: equal but for names, artifacts and timeout.
pub(crate) fn trains_as(a: &TrainJobSpec, b: &TrainJobSpec) -> bool {
    let norm = |j: &TrainJobSpec| {
        let mut j = j.clone();
        j.name.clear();
        j.artifact_paths.clear();
        j.timeout_secs = 1;
        if let Some(w) = j.wt02.as_mut() {
            (w.out, w.eval_out) = (None, None);
        }
        j.to_json()
    };
    norm(a) == norm(b)
}

/// Fold selected jobs (e.g. [`select`]'s) into one packed job `<job>-packed`: the first is the
/// base, every job becomes a candidate (its overrides against the base; the first has none, so
/// the base trains as itself) named by its planner suffix (`c0`, `c13-moe`, else `c<k>`), and
/// the timeout is the sum. `None` when they cannot be packed: fewer than 2 or more than
/// [`crate::MAX_PACKED_CANDIDATES`], a non-wt02 job, a difference overrides cannot carry, an
/// invalid candidate, or a student whose teacher is not an existing `r2://` checkpoint (a
/// sibling's output does not exist until the job ends). A student of the current champion
/// packs: its teacher checkpoint already exists.
#[must_use]
pub fn pack(planned: &[&PlannedJob]) -> Option<TrainJobSpec> {
    let k = planned.len();
    if !(2..=crate::MAX_PACKED_CANDIDATES).contains(&k) {
        return None;
    }
    // The base is the first job that distills from nothing: overrides can set `distill_from`
    // but never clear it, so a student as the base would make every candidate distill.
    let lead = planned
        .iter()
        .position(|p| {
            p.job
                .wt02
                .as_ref()
                .is_some_and(|c| c.distill_from.is_none())
        })
        .unwrap_or(0);
    let mut order: Vec<&PlannedJob> = Vec::with_capacity(k);
    order.push(planned[lead]);
    order.extend(
        planned
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != lead)
            .map(|(_, p)| *p),
    );
    let planned = order.as_slice();
    let first = &planned.first()?.job;
    let base = first.wt02.as_ref()?;
    let mut candidates = Vec::with_capacity(k);
    let mut timeout = 0u64;
    for (i, p) in planned.iter().enumerate() {
        let c = p.job.wt02.as_ref()?;
        if c.distill_from
            .as_deref()
            .is_some_and(|t| !t.starts_with("r2://"))
        {
            return None;
        }
        let name = split_candidate(&p.job.name)
            .1
            .map_or_else(|| format!("c{i}"), str::to_string);
        candidates.push(crate::Wt02Overrides::diff(&name, base, c));
        timeout = timeout.saturating_add(p.job.timeout_secs);
    }
    let mut job = first.clone();
    job.name = format!("{}-packed", root_name(&first.name));
    job.timeout_secs = timeout;
    job.artifact_paths = Vec::new();
    let w = job.wt02.as_mut()?;
    (w.out, w.eval_out, w.candidates) = (None, None, candidates);
    job.artifact_paths = job.artifacts();
    job.check_candidates(job.wt02.as_ref()?).ok()?;
    job.candidate_jobs()
        .iter()
        .zip(planned)
        .all(|(c, p)| trains_as(c, &p.job))
        .then_some(job)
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
        if let Some(q) = p.propensity {
            out.push_str(&format!(",\"propensity\":{q}"));
        }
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
            let (mut job, mut features, mut score, mut propensity) = (None, None, None, None);
            for (k, v) in fields {
                match k.as_str() {
                    "job" => job = Some(TrainJobSpec::from_json_value(v)?),
                    "features" => features = Some(ConfigFeatures::from_json_value(v)?),
                    "score" => score = Some(CandidateScore::from_json_value(v)?),
                    "propensity" => {
                        propensity = Some(
                            <f64 as crate::field::FieldValue>::parse(v)
                                .map_err(|m| err(&format!("propensity: {m}")))?,
                        );
                    }
                    other => return Err(crate::SchemaError::unknown("plan", other)),
                }
            }
            match (job, features, score) {
                (Some(job), Some(features), Some(score)) => Ok(PlannedJob {
                    job,
                    features,
                    score,
                    propensity,
                }),
                _ => Err(err("job, features and score are required")),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Scaling law: refit the recipe's prior centers from the ledger
// ---------------------------------------------------------------------------------------------

/// One scored run for the scaling-law fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalingPoint {
    /// Backbone parameters (`12 · layers · hidden²`, the recipe's units).
    pub params: f64,
    pub n_records: f64,
    pub gpu_minutes: f64,
    /// Chain-linked Elo of the run (`control::elo_timeline`).
    pub elo: f64,
}

/// `Elo ≈ a + b·ln P + c·(ln P)² + d·ln D + e·ln C`, least squares over the ledger (per
/// project, or pooled across projects). `c < 0` gives an interior optimum in model size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalingLaw {
    pub coef: [f64; 5],
    pub points: usize,
}

/// Recipe units of a config's size (`None` without hidden and layers).
#[must_use]
pub fn params_of(f: &ConfigFeatures) -> Option<f64> {
    let (h, l) = (f64::from(f.hidden?), f64::from(f.layers?));
    Some(12.0 * l * h * h)
}

/// Fit [`ScalingLaw`] (needs at least 8 points with positive sizes; `None` otherwise or when
/// the system is singular).
#[must_use]
pub fn fit_scaling_law(points: &[ScalingPoint]) -> Option<ScalingLaw> {
    let rows: Vec<([f64; 5], f64)> = points
        .iter()
        .filter(|p| p.params > 0.0 && p.n_records > 0.0 && p.gpu_minutes > 0.0 && p.elo.is_finite())
        .map(|p| {
            let lp = p.params.ln();
            (
                [1.0, lp, lp * lp, p.n_records.ln(), p.gpu_minutes.ln()],
                p.elo,
            )
        })
        .collect();
    if rows.len() < 8 {
        return None;
    }
    // Normal equations (5×5) with a small ridge for stability.
    let mut a = [[0.0f64; 6]; 5];
    for (x, y) in &rows {
        for i in 0..5 {
            for j in 0..5 {
                a[i][j] += x[i] * x[j];
            }
            a[i][5] += x[i] * y;
        }
    }
    for (i, row) in a.iter_mut().enumerate() {
        row[i] += 1e-6;
    }
    for col in 0..5 {
        let piv = (col..5).max_by(|&r, &q| a[r][col].abs().total_cmp(&a[q][col].abs()))?;
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        a.swap(col, piv);
        let pivot = a[col];
        for (r, row) in a.iter_mut().enumerate() {
            if r != col {
                let f = row[col] / pivot[col];
                for (x, p) in row.iter_mut().zip(pivot).skip(col) {
                    *x -= f * p;
                }
            }
        }
    }
    let mut coef = [0.0f64; 5];
    for (i, c) in coef.iter_mut().enumerate() {
        *c = a[i][5] / a[i][i];
    }
    coef.iter().all(|c| c.is_finite()).then_some(ScalingLaw {
        coef,
        points: rows.len(),
    })
}

impl ScalingLaw {
    /// Predicted Elo.
    #[must_use]
    pub fn predict(&self, p: &ScalingPoint) -> f64 {
        let lp = p.params.ln();
        let c = self.coef;
        c[0] + c[1] * lp + c[2] * lp * lp + c[3] * p.n_records.ln() + c[4] * p.gpu_minutes.ln()
    }

    /// The hidden width (multiple of 32) at the fitted size optimum for `layers`, capped by
    /// the latency budget; `None` without an interior optimum (`c ≥ 0`).
    #[must_use]
    pub fn best_hidden(
        &self,
        _n_records: u64,
        layers: u32,
        latency_budget_us: Option<u32>,
    ) -> Option<u32> {
        if self.coef[2] >= 0.0 {
            return None;
        }
        let p_star = (-self.coef[1] / (2.0 * self.coef[2])).exp();
        let mut h = (p_star / (12.0 * f64::from(layers.max(1)))).sqrt();
        h = ((h / 32.0).round() * 32.0).clamp(
            crate::recipe::MIN_HIDDEN as f64,
            crate::recipe::MAX_HIDDEN as f64,
        );
        let mut h = h as u32;
        if let Some(b) = latency_budget_us {
            while h > crate::recipe::MIN_HIDDEN as u32
                && crate::recipe::est_step_us(
                    h as usize,
                    layers as usize,
                    64,
                    crate::recipe::CpuProfile::default(),
                ) > f64::from(b)
            {
                h -= 32;
            }
        }
        Some(h)
    }
}

/// The latency-bound student of a teacher job (distillation): the derived recipe under the
/// budget, trained from the teacher's checkpoint (`distill_from`). Only students are
/// promotion candidates when a budget exists.
#[must_use]
pub fn student_of(
    teacher: &TrainJobSpec,
    teacher_checkpoint: &str,
    n_records: u64,
    latency_budget_us: u32,
) -> TrainJobSpec {
    let r = crate::recipe::derive_recipe(
        n_records,
        Some(f64::from(latency_budget_us)),
        crate::recipe::CpuProfile::default(),
    );
    let mut s = teacher.clone();
    s.name = format!("{}-student", root_name(&teacher.name));
    if let Some(c) = s.wt02.as_mut() {
        c.hidden = u32::try_from(r.backbone.hidden).ok();
        c.layers = u32::try_from(r.backbone.layers).ok();
        c.deltanet_heads = (c.arch.as_deref() == Some("deltanet"))
            .then(|| u32::try_from(r.backbone.n_heads).ok())
            .flatten();
        c.latency_budget_us = Some(latency_budget_us);
        c.distill_from = Some(teacher_checkpoint.to_string());
    }
    s
}
