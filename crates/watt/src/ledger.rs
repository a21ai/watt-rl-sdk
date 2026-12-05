//! The Watt ledger as an event stream (a built-in data source): every training run of every
//! model is an event stream; `watt-meta` and any project that learns from training runs declare
//! outcomes over it. [`Run`] is [`watt_rl_sdk::meta_rank`]'s [`RunRecord`] as a derived event:
//! the stream's rules (runs and entities, decision points, verdicts, `Beat`, `RunEnded`, curve
//! points, the heuristic's causal live paths, run context as the `text` embedding, the factored
//! config act's `pick_<knob>` bins) are documented and implemented there, so Mission Control
//! needs no facade. The `Pick*` enums below are the bins, declared once and carried into the spec
//! as the fields' variants: binning and decoding read them from the spec, never a list of their own.

use crate::{Category, Event};
pub use watt_rl_sdk::meta_rank::{meta_scores, ranker};
use watt_rl_sdk::meta_rank::{records, RunRecord};
use watt_rl_sdk::schema::meta::ConfigFeatures;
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
    /// The run's job beat the incumbent on its lockbox (after its verdict). Kinds are appended
    /// only: the indices never move.
    Beat,
    /// One point of the run's training curve, strictly between its `RunStarted` and verdict.
    EpochEnd,
    /// The run's close, after its last own event: outcome windows end here (`until(RunEnded)`);
    /// a run whose verdict is not in yet has none and stays unlabelled.
    RunEnded,
    /// The config act's decision point (`next_config`), right before each `RunStarted`: no raw
    /// config knob, `next`, `gpu_minutes` or heuristic field
    /// ([`watt_rl_sdk::meta_rank::RunRecord::input`]), so the act never reads its own choice.
    RunProposed,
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

// The factored config act's bins (`pick_<knob>`). The product of their sizes is the act's
// joint choice count, at most `spec::MAX_JOINT_CHOICES` (here 3·7·5·3·3·5·3·2·2·2 = 113 400:
// past 2^16, so a trainer must advertise `spec::WIDE_JOINT_INDEX`). Chosen to cover the live
// ledger and the derived recipe's range.

/// `pick_arch`: the trainer's backbone (`auto` derives the recipe, MoE and SWA its own).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickArch {
    MinGru,
    DeltaNet,
    Auto,
}
/// `pick_hidden`: hidden width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickHidden {
    H64,
    H96,
    H128,
    H192,
    H256,
    H384,
    H512,
}
/// `pick_layers`: layer count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickLayers {
    L1,
    L2,
    L4,
    L6,
    L8,
}
/// `pick_epochs`: training epochs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickEpochs {
    E20,
    E40,
    E60,
}
/// `pick_lr`: learning rate (`Lr18e4` = 1.8e-3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickLr {
    Lr9e4,
    Lr18e4,
    Lr36e4,
}
/// `pick_moe_experts`: sparse MoE experts (`Moe0` = off).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickMoe {
    Moe0,
    Moe2,
    Moe4,
    Moe8,
    Moe16,
}
/// `pick_attn_every`: one sliding-window-attention layer every N layers (`Swa0` = off).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickSwa {
    Swa0,
    Swa2,
    Swa4,
}
/// `pick_distill`: distilled from the champion's checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickDistill {
    Off,
    On,
}

/// `pick_sim`: simulator training after the supervised pass (`wt02.sim`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickSim {
    Off,
    On,
}

/// `pick_act_teacher`: trained with the act teacher (`On` = `wt02.no_act_teacher` false).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
pub enum PickActTeacher {
    Off,
    On,
}

/// `#[watt(target)]` (on the tape for labels and live paths, no model input column,
/// docs/INPUT_LAYOUT.md): the verdict results (`elo_delta`, `elo_per_gpu_min`, `score`,
/// `margin`), every heuristic field (the baselines a model is judged against, not inputs it may
/// copy) and the logged propensities. The config, hardware and curve points are inputs. Field
/// semantics: [`RunRecord`]. Fields are appended only: the other slots never move.
#[derive(Debug, Clone, Event)]
pub struct Run {
    /// The model for an unpacked job, `<model>#<candidate>` for a packed job's candidate.
    #[watt(entity)]
    pub entity: String,
    /// `<project>/<model>`: the group (no slot), shared by a packed job's candidates.
    #[watt(group)]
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
    /// On a `Promoted` event, the promotion's chain lift
    /// ([`watt_rl_sdk::schema::view::promotion_lifts`]). `None` on every other event.
    #[watt(target)]
    pub elo_delta: Option<f64>,
    #[watt(target)]
    pub elo_per_gpu_min: Option<f64>,
    #[watt(target)]
    pub score: Option<f64>,
    pub arch: Arch,
    pub mode: Mode,
    pub hardware: Hardware,
    pub moe_experts: Option<u32>,
    pub attn_every: Option<u32>,
    /// The planner's P(live promotion): no head's live path.
    #[watt(target)]
    pub heuristic_p_beat: Option<f64>,
    /// The `beats_incumbent` head's live path.
    #[watt(target)]
    pub heuristic_p_beats: Option<f64>,
    /// The live path of an `elo_gain` head.
    #[watt(target)]
    pub heuristic_elo_gain: Option<f64>,
    /// The planner's probability of picking this config (`LedgerRow::propensity`).
    #[watt(target)]
    pub propensity: Option<f64>,
    /// The config change from the model's previous run (the old menu act's choice).
    pub next: Option<NextConfig>,
    /// On a job's verdict event, its lockbox margin: `> 0` exactly when a [`Kind::Beat`] follows.
    #[watt(target)]
    pub margin: Option<f64>,
    /// The `margin` head's live path.
    #[watt(target)]
    pub heuristic_margin: Option<f64>,
    /// On an [`Kind::EpochEnd`] only: the curve point's epoch, train loss, mean val metric
    /// (higher is better) and wall time since training started (ms).
    pub epoch: Option<u32>,
    pub train_loss: Option<f64>,
    pub val_metric: Option<f64>,
    pub wall_ms: Option<f64>,
    /// The training dataset's time span in ms (`LedgerRow::dataset_span_ms`).
    pub dataset_span_ms: Option<i64>,
    /// The run trained with simulator training (`wt02.sim`).
    pub sim: bool,
    /// Run context, raw (`LedgerRow::node` etc.): no slots, carried for reading; the model
    /// sees them through [`Self::context`].
    #[watt(skip)]
    pub node: Option<String>,
    #[watt(skip)]
    pub device: Option<String>,
    #[watt(skip)]
    pub spec_version: Option<String>,
    #[watt(skip)]
    pub trainer_build: Option<String>,
    #[watt(skip)]
    pub simulator: Option<String>,
    /// The run context as the `text` embedding (`(scale, i8 values)`,
    /// [`watt_rl_sdk::meta_rank::context_embedding`]): always
    /// [`watt_rl_sdk::meta_rank::CONTEXT_DIM`] wide, an absent identifier's block `0`.
    #[watt(text)]
    pub context: (f32, Vec<i8>),
    /// The run's config knobs as the factored `next_config` act's choices, `None` for a run
    /// without a parsed job: masked out of the input at `RunProposed`, inputs after.
    pub pick_arch: Option<PickArch>,
    pub pick_hidden: Option<PickHidden>,
    pub pick_layers: Option<PickLayers>,
    pub pick_epochs: Option<PickEpochs>,
    pub pick_lr: Option<PickLr>,
    pub pick_moe_experts: Option<PickMoe>,
    pub pick_attn_every: Option<PickSwa>,
    pub pick_distill: Option<PickDistill>,
    pub pick_sim: Option<PickSim>,
    /// Per `pick_<knob>`, the per-factor propensity (`FactorDef::propensity`,
    /// [`watt_rl_sdk::meta_rank::RunRecord::pick_propensity`]); `None` when not logged.
    #[watt(target)]
    pub pick_arch_p: Option<f64>,
    #[watt(target)]
    pub pick_hidden_p: Option<f64>,
    #[watt(target)]
    pub pick_layers_p: Option<f64>,
    #[watt(target)]
    pub pick_epochs_p: Option<f64>,
    #[watt(target)]
    pub pick_lr_p: Option<f64>,
    #[watt(target)]
    pub pick_moe_experts_p: Option<f64>,
    #[watt(target)]
    pub pick_attn_every_p: Option<f64>,
    #[watt(target)]
    pub pick_distill_p: Option<f64>,
    #[watt(target)]
    pub pick_sim_p: Option<f64>,
    /// The act-teacher knob's choice and its propensity, appended after every field above (the
    /// other slots never move): an input and a target, like the other `pick_<knob>` pairs.
    pub pick_act_teacher: Option<PickActTeacher>,
    #[watt(target)]
    pub pick_act_teacher_p: Option<f64>,
}

/// The bin of `f`'s `knob` among `C`'s variants ([`watt_rl_sdk::meta_rank::bin_knob`]).
fn pick<C: Category>(f: &ConfigFeatures, knob: &str) -> Option<C> {
    let i = watt_rl_sdk::meta_rank::bin_knob(C::VARIANTS, f, knob)?;
    C::from_index(u16::try_from(i).ok()?)
}

/// The variant of `C` named `name` (a [`RunRecord`] category), else `other`.
fn cat<C: Category>(name: &str, other: C) -> C {
    C::from_name(name).unwrap_or(other)
}

impl From<&RunRecord> for Run {
    fn from(rec: &RunRecord) -> Self {
        // The choices from the record itself, every input field as the model reads it.
        let f = rec.features();
        let r: &RunRecord = &rec.input();
        Self {
            entity: r.entity.clone(),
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
            epoch: r.epoch,
            train_loss: r.train_loss,
            val_metric: r.val_metric,
            wall_ms: r.wall_ms,
            dataset_span_ms: r.dataset_span_ms,
            sim: r.sim,
            node: r.node.clone(),
            device: r.device.clone(),
            spec_version: r.spec_version.clone(),
            trainer_build: r.trainer_build.clone(),
            simulator: r.simulator.clone(),
            context: (watt_rl_sdk::meta_rank::CONTEXT_SCALE, r.context_embedding()),
            pick_arch: pick(&f, "arch"),
            pick_hidden: pick(&f, "hidden"),
            pick_layers: pick(&f, "layers"),
            pick_epochs: pick(&f, "epochs"),
            pick_lr: pick(&f, "lr"),
            pick_moe_experts: pick(&f, "moe_experts"),
            pick_attn_every: pick(&f, "attn_every"),
            pick_distill: pick(&f, "distill"),
            pick_sim: pick(&f, "sim"),
            pick_arch_p: rec.pick_propensity("arch", PickArch::VARIANTS),
            pick_hidden_p: rec.pick_propensity("hidden", PickHidden::VARIANTS),
            pick_layers_p: rec.pick_propensity("layers", PickLayers::VARIANTS),
            pick_epochs_p: rec.pick_propensity("epochs", PickEpochs::VARIANTS),
            pick_lr_p: rec.pick_propensity("lr", PickLr::VARIANTS),
            pick_moe_experts_p: rec.pick_propensity("moe_experts", PickMoe::VARIANTS),
            pick_attn_every_p: rec.pick_propensity("attn_every", PickSwa::VARIANTS),
            pick_distill_p: rec.pick_propensity("distill", PickDistill::VARIANTS),
            pick_sim_p: rec.pick_propensity("sim", PickSim::VARIANTS),
            pick_act_teacher: pick(&f, "act_teacher"),
            pick_act_teacher_p: rec.pick_propensity("act_teacher", PickActTeacher::VARIANTS),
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
/// Every row but the failed ones carries its job's training curve, one point per epoch (a
/// minute each; the val metric ends at the row's score), the even days with wall times.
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
            if let Some(score) = r.score {
                let epochs = 8 + u32::try_from(step).unwrap_or(0);
                r.curve = (1..=epochs)
                    .map(|e| {
                        let left = f64::from(epochs - e);
                        watt_rl_sdk::wire::CurvePoint {
                            epoch: e,
                            train_loss: 0.5 + 0.1 * left,
                            val_metric: Some(score - 0.01 * left),
                            wall_secs: (d % 2 == 0).then_some(60.0 * f64::from(e)),
                        }
                    })
                    .collect();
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
