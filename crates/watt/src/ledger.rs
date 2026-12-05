//! The Watt ledger as a derived [`Event`] stream ([`Run`], matching [`RunRecord`]).

use crate::{Category, Event};
use watt_rl_sdk::meta_rank::{bin_knob, records, RunRecord, CONTEXT_SCALE};
pub use watt_rl_sdk::meta_rank::{meta_scores, ranker};
use watt_rl_sdk::schema::meta::ConfigFeatures;
use watt_rl_sdk::wire::LedgerRow;

macro_rules! cat_enums {
    ($(pub enum $name:ident { $($v:ident),+ $(,)? })+) => {$(
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Category)]
        pub enum $name { $($v),+ }
    )+};
}

cat_enums! {
    pub enum Kind { RunStarted, RunFinished, RunFailed, Promoted, Rejected, Held, Evaluated, Beat, EpochEnd, RunEnded, RunProposed }
    pub enum Arch { MinGru, DeltaNet, Other }
    pub enum Mode { Wt02, PpoCabi, Other }
    pub enum Hardware { Rtx4090, M3Max, Other }
    pub enum PickArch { MinGru, DeltaNet, Auto }
    pub enum PickHidden { H64, H96, H128, H192, H256, H384, H512 }
    pub enum PickLayers { L1, L2, L4, L6, L8 }
    pub enum PickEpochs { E20, E40, E60 }
    pub enum PickLr { Lr9e4, Lr18e4, Lr36e4 }
    pub enum PickMoe { Moe0, Moe2, Moe4, Moe8, Moe16 }
    pub enum PickSwa { Swa0, Swa2, Swa4 }
    pub enum PickDistill { Off, On }
    pub enum PickSim { Off, On }
    pub enum PickActTeacher { Off, On }
}

/// Derived event for [`RunRecord`]; `#[watt(target)]` fields are tape-only labels/baselines.
#[derive(Debug, Clone, Event)]
pub struct Run {
    #[watt(entity)]
    pub entity: String,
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
    #[watt(target)]
    pub heuristic_p_beat: Option<f64>,
    #[watt(target)]
    pub heuristic_p_beats: Option<f64>,
    #[watt(target)]
    pub heuristic_elo_gain: Option<f64>,
    #[watt(target)]
    pub propensity: Option<f64>,
    #[watt(target)]
    pub margin: Option<f64>,
    #[watt(target)]
    pub heuristic_margin: Option<f64>,
    pub epoch: Option<u32>,
    pub train_loss: Option<f64>,
    pub val_metric: Option<f64>,
    pub wall_ms: Option<f64>,
    pub dataset_span_ms: Option<i64>,
    pub sim: bool,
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
    #[watt(text)]
    pub context: (f32, Vec<i8>),
    pub pick_arch: Option<PickArch>,
    pub pick_hidden: Option<PickHidden>,
    pub pick_layers: Option<PickLayers>,
    pub pick_epochs: Option<PickEpochs>,
    pub pick_lr: Option<PickLr>,
    pub pick_moe_experts: Option<PickMoe>,
    pub pick_attn_every: Option<PickSwa>,
    pub pick_distill: Option<PickDistill>,
    pub pick_sim: Option<PickSim>,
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
    pub pick_act_teacher: Option<PickActTeacher>,
    #[watt(target)]
    pub pick_act_teacher_p: Option<f64>,
}

fn pick<C: Category>(f: &ConfigFeatures, knob: &str) -> Option<C> {
    C::from_index(u16::try_from(bin_knob(C::VARIANTS, f, knob)?).ok()?)
}

fn cat<C: Category>(name: &str, other: C) -> C {
    C::from_name(name).unwrap_or(other)
}

impl From<&RunRecord> for Run {
    fn from(rec: &RunRecord) -> Self {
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
            context: (CONTEXT_SCALE, r.context_embedding()),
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

#[must_use]
pub fn runs(rows: &[LedgerRow]) -> Vec<Run> {
    records(rows).iter().map(Run::from).collect()
}

/// Fetch every model's runs from Watt (`GET /v1/projects`, then each ledger).
///
/// # Errors
/// Missing `WATT_*` configuration or transport failures.
pub fn fetch() -> Result<Vec<Run>, String> {
    let control =
        watt_client::WattControlClient::new(&watt_client::WattConfig::from_env(Some("watt-rl"))?);
    Ok(runs(&control.fetch_all_ledgers()?))
}

/// Runs from a local ledger JSON file.
///
/// # Errors
/// An unreadable or malformed file.
pub fn from_file(path: &str) -> Result<Vec<Run>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(runs(
        &watt_rl_sdk::wire::parse_ledger_rows(&text).map_err(|e| e.to_string())?,
    ))
}

/// Ledger project `main` (`[--sync] | --local <ledger.json> <out_dir> | --print-spec`).
///
/// # Errors
/// See [`crate::cli`].
pub fn main(project: impl for<'a> Fn(&'a [Run]) -> crate::Project<'a, Run>) -> Result<(), String> {
    crate::main(project, fetch, from_file)
}
