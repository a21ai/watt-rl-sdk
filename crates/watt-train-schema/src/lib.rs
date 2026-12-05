//! Shared typed `POST /v1/train/jobs` schema for the Watt SDK, Mission Control and `watt-train`.
//!
//! One field table per training mode (`wt02`, `ppo-cabi`) generates:
//!
//! - the JSON writer ([`TrainJobSpec::to_json`]),
//! - a strict parser that rejects unknown keys ([`TrainJobSpec::from_json`]),
//! - the `watt-train` command line ([`TrainJobSpec::to_cli_args`]) and its reverse
//!   ([`Wt02TrainConfig::apply_cli_flag`]),
//! - validation ([`TrainJobSpec::validate`]).
//!
//! `None` on an optional field means "use the `watt-train` default". Zero external dependencies.
//!
//! The project view: [`view::project_view`]`(project, model, ledger rows, spec)` →
//! [`view::ProjectView`], the one computed view of a project model (incumbents and live paths
//! per head, the gate per run, the Elo chain as a fold over the ledger's decisions, the status
//! summary, the planner's A/B input). Mission Control, the `watt-rl` CLI and Grafana render it;
//! none recompute it. A plain wire object (`to_json` / strict `from_json`).

#![forbid(unsafe_code)]

pub mod control;
pub mod export;
pub mod field;
pub mod hash;
pub mod input;
pub mod json;
pub mod lockbox;
pub mod meta;
pub mod outcome;
pub mod recipe;
pub mod rolling;
pub mod score;
pub mod spec;
mod types;
pub mod view;

use std::fmt::Write as _;

pub use field::{Arity, CliArg, Emit, FieldSpec, FieldValue};
pub use types::{
    ContinuousHeadSpec, PpoCabiTrainConfig, TrainGpuPreference, TrainJobSpec, TrainMode,
    Wt02Overrides, Wt02TrainConfig, WT02_ALL_STREAMS,
};

use field::field_table;
use json::{push_key, push_str, Value};

/// A schema violation: wrong type, unknown key or bad value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaError {
    /// Config object (`"job"`, `"wt02"`, `"ppo_cabi"`, `"gpu"`).
    pub context: &'static str,
    /// Field key (empty for whole-object errors).
    pub field: String,
    pub message: String,
}

/// `Err` of a [`SchemaError::new`].
pub(crate) fn fail<T>(
    context: &'static str,
    field: &str,
    message: impl Into<String>,
) -> Result<T, SchemaError> {
    Err(SchemaError::new(context, field, message))
}

impl SchemaError {
    #[must_use]
    pub fn new(context: &'static str, field: &str, message: impl Into<String>) -> Self {
        Self {
            context,
            field: field.to_string(),
            message: message.into(),
        }
    }

    #[must_use]
    pub fn unknown(context: &'static str, key: &str) -> Self {
        Self::new(context, key, "unknown field")
    }
}

impl std::fmt::Display for SchemaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.field.is_empty() {
            write!(f, "{}: {}", self.context, self.message)
        } else {
            write!(f, "{}.{}: {}", self.context, self.field, self.message)
        }
    }
}

impl std::error::Error for SchemaError {}

/// A sequence backbone `watt-train` builds (`--arch`) and the arch-specific fields it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Backbone {
    pub arch: &'static str,
    pub reads: &'static [&'static str],
}

/// The DeltaNet stack's own blocks: heads, Sparse MoE, hybrid SWA, middle-only loop range,
/// short Conv1D, per-layer lookup embeddings, the multimodal branch.
const DELTANET_FIELDS: &[&str] = &[
    "hidden",
    "layers",
    "deltanet_heads",
    "moe_experts",
    "moe_top_k",
    "moe_shared_expert",
    "attn_every",
    "attn_window",
    "loop_start",
    "loop_end",
    "short_conv_k",
    "ple_vocab",
    "ple_dim",
    "mm_patch_dim",
];

/// Every backbone and the arch-specific config fields it reads (wt02 and `ppo_cabi` share the
/// keys), as train-wt02 dispatches them. A field some backbone lists is arch-specific: only the
/// backbones that list it read it. An unset or empty arch is the trainer's default, `mingru`;
/// an unknown arch reads none. Every other field is read by every backbone. `auto` is the
/// derived DeltaNet backbone: its recipe sets `hidden`, `layers`, the heads, MoE and SWA
/// itself (and refuses the MoE/SWA flags). `ssl_weight` is MinGRU-only (DeltaNet and auto
/// refuse it).
pub const BACKBONES: &[Backbone] = &[
    Backbone {
        arch: "mingru",
        reads: &["hidden", "layers", "ssl_weight"],
    },
    Backbone {
        arch: "deltanet",
        reads: DELTANET_FIELDS,
    },
    Backbone {
        arch: "auto",
        reads: &[
            "loop_start",
            "loop_end",
            "short_conv_k",
            "ple_vocab",
            "ple_dim",
            "mm_patch_dim",
        ],
    },
];

/// ppo-cabi's backbones and the arch-specific fields each reads, as the trainer dispatches
/// them: `mingru` (its default, also for an unset arch) and `deltanet`, whose heads, Sparse
/// MoE and hybrid SWA `mingru` ignores. `--arch auto` is refused (not listed).
pub const PPO_CABI_BACKBONES: &[Backbone] = &[
    Backbone {
        arch: "mingru",
        reads: &[],
    },
    Backbone {
        arch: "deltanet",
        reads: &[
            "deltanet_heads",
            "moe_experts",
            "moe_top_k",
            "moe_shared_expert",
            "attn_window",
        ],
    },
];

/// The arch an unset or empty `--arch` builds (train-wt02 and ppo-cabi).
pub const DEFAULT_ARCH: &str = "mingru";

/// Whether a wt02 job of backbone `arch` reads config field `key` ([`BACKBONES`]).
#[must_use]
pub fn backbone_reads(arch: Option<&str>, key: &str) -> bool {
    backbone_reads_in(BACKBONES, arch, key)
}

/// Whether a job of backbone `arch` reads config field `key`, by its mode's backbone table: a
/// field no backbone lists is read by every backbone; an unknown arch reads no listed field.
#[must_use]
pub fn backbone_reads_in(backbones: &[Backbone], arch: Option<&str>, key: &str) -> bool {
    let specific = backbones.iter().any(|b| b.reads.contains(&key));
    let arch = arch
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .unwrap_or(DEFAULT_ARCH);
    !specific
        || backbones
            .iter()
            .any(|b| b.arch.eq_ignore_ascii_case(arch) && b.reads.contains(&key))
}

field_table!(Wt02TrainConfig, "wt02", backbones BACKBONES, aliases ["act_dims" => "act_dim", "continuous_heads" => "continuous_head"] {
    datasets_dir: Skip, Some("--datasets");
    stream: SkipZero, Some("--stream");
    obs_dim: Skip, Some("--obs-dim");
    act_dim: Skip, Some("--act-dim");
    head_names: Skip, Some("--head-names");
    head_weights: Skip, Some("--head-weights");
    schema_hash: Skip, Some("--schema-hash");
    hidden: Skip, Some("--hidden");
    layers: Skip, Some("--layers");
    epochs: Skip, Some("--epochs");
    lr: Skip, Some("--lr");
    weight_decay: Skip, Some("--weight-decay");
    anneal_lr: Skip, Some("--anneal-lr");
    huber_delta: SkipZero, Some("--huber-delta");
    batch_size: Skip, Some("--batch-size");
    seq_len: Skip, Some("--seq-len");
    stateful: Skip, Some("--stateful");
    recency_decay: SkipZero, Some("--recency-decay");
    quantiles: Skip, Some("--quantiles");
    ssl_weight: SkipZero, Some("--ssl-weight");
    event_tokens: Skip, Some("--event-tokens");
    event_entity: Skip, Some("--event-entity");
    ssl_next_event: Skip, Some("--ssl-next-event");
    loss_weighting: Skip, Some("--loss-weighting");
    latency_budget_us: Skip, Some("--latency-budget-us");
    val_from_ms: Skip, Some("--val-from-ms");
    spec: Skip, Some("--spec");
    distill_from: Skip, Some("--distill-from");
    distill_alpha: Skip, Some("--distill-alpha");
    distill_temp: Skip, Some("--distill-temp");
    sim: Skip, Some("--sim");
    no_act_teacher: Skip, Some("--no-act-teacher");
    arch: Skip, Some("--arch");
    deltanet_heads: Skip, Some("--deltanet-heads");
    moe_experts: SkipZero, Some("--moe-experts");
    moe_top_k: SkipZero, Some("--moe-top-k");
    attn_every: SkipZero, Some("--attn-every");
    attn_window: SkipZero, Some("--attn-window");
    group_by_tenant: Skip, Some("--group-by-tenant");
    pos_weight: Skip, Some("--pos-weight");
    loops: Loops, Some("--loops");
    continuous_head: Skip, Some("--continuous-head");
    moe_shared_expert: Skip, Some("--moe-shared-expert");
    loop_start: Skip, Some("--loop-start");
    loop_end: Skip, Some("--loop-end");
    short_conv_k: SkipZero, Some("--short-conv-k");
    ple_vocab: SkipZero, Some("--ple-vocab");
    ple_dim: SkipZero, Some("--ple-dim");
    mm_patch_dim: SkipZero, Some("--mm-patch-dim");
    init_from: Skip, Some("--init-from");
    out: Skip, Some("--out");
    eval_out: Skip, Some("--eval-out");
    extra_args: Skip, None;
    candidates: Skip, None;
});

field_table!(PpoCabiTrainConfig, "ppo_cabi", backbones PPO_CABI_BACKBONES, aliases [] {
    lib: Plain, Some("--lib");
    prefix: Plain, Some("--prefix");
    rounds: Skip, Some("--rounds");
    steps_per_round: Skip, Some("--steps-per-round");
    num_envs: Skip, Some("--num-envs");
    horizon: Skip, Some("--horizon");
    hidden: Skip, Some("--hidden");
    layers: Skip, Some("--layers");
    loops: Loops, Some("--loops");
    lr: Skip, Some("--lr");
    init_from: Skip, Some("--init-from");
    kl_coef: SkipZero, Some("--kl-coef");
    anneal_lr: Skip, Some("--anneal-lr");
    anneal_ent_coef: Skip, Some("--anneal-ent-coef");
    symlog_critic: Skip, Some("--symlog-critic");
    act_spec: Skip, Some("--act-spec");
    critic_warmup_updates: SkipZero, Some("--critic-warmup-updates");
    lib_sig: Skip, Some("--lib-sig");
    lib_pubkey: Skip, Some("--pubkey");
    arch: Skip, Some("--arch");
    deltanet_heads: Skip, Some("--deltanet-heads");
    moe_experts: SkipZero, Some("--moe-experts");
    moe_top_k: SkipZero, Some("--moe-top-k");
    attn_window: SkipZero, Some("--attn-window");
    moe_shared_expert: Skip, Some("--moe-shared-expert");
    loop_start: Skip, Some("--loop-start");
    loop_end: Skip, Some("--loop-end");
    ple_vocab: SkipZero, Some("--ple-vocab");
    ple_dim: SkipZero, Some("--ple-dim");
    mm_patch_dim: SkipZero, Some("--mm-patch-dim");
    out: Skip, Some("--out");
    eval_out: Skip, Some("--eval-out");
    extra_args: Skip, None;
});

impl Wt02TrainConfig {
    /// Whether `arch` (trimmed, defaulting to [`DEFAULT_ARCH`]) is `mingru`.
    fn arch_is_mingru(&self) -> bool {
        let arch = self
            .arch
            .as_deref()
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .unwrap_or(DEFAULT_ARCH);
        arch.eq_ignore_ascii_case("mingru")
    }

    /// Check cross-field constraints (`sim` trains the MinGRU backbone).
    ///
    /// # Errors
    /// [`SchemaError`] when `sim` is enabled with a non-MinGRU `arch`.
    pub fn check_constraints(&self) -> Result<(), SchemaError> {
        if self.sim == Some(true) && !self.arch_is_mingru() {
            return fail("wt02", "sim", "sim mode trains the MinGRU backbone");
        }
        Ok(())
    }

    /// Enforce cross-field constraints: `sim` trains MinGRU, so when `binding_arch` is true
    /// and `arch` is not MinGRU, drop `sim`; otherwise switch `arch` to `"mingru"`.
    pub fn enforce_constraints(&mut self, binding_arch: bool) {
        if self.sim == Some(true) && !self.arch_is_mingru() {
            if binding_arch {
                self.sim = None;
            } else {
                self.arch = Some("mingru".to_string());
            }
        }
    }

    /// [`CANDIDATES_FILE`]'s content: the candidates as a JSON array.
    #[must_use]
    pub fn candidates_json(&self) -> String {
        let mut out = String::with_capacity(64 * self.candidates.len() + 2);
        self.candidates.write(Emit::Plain, &mut out);
        out
    }

    /// Strict parse of [`CANDIDATES_FILE`] (what `watt-train --candidates` reads).
    ///
    /// # Errors
    /// [`SchemaError`] on syntax errors, wrong types or unknown keys.
    pub fn parse_candidates(text: &str) -> Result<Vec<Wt02Overrides>, SchemaError> {
        let v =
            json::parse(text).map_err(|e| SchemaError::new("wt02", "candidates", e.to_string()))?;
        Vec::<Wt02Overrides>::parse(&v).map_err(|m| SchemaError::new("wt02", "candidates", m))
    }
}

impl TrainMode {
    /// Parse the wire name (`"wt02"`, `"ppo-cabi"`; Mission Control also accepts `"ppo_cabi"`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "wt02" => Some(Self::Wt02),
            "ppo-cabi" | "ppo_cabi" => Some(Self::PpoCabi),
            _ => None,
        }
    }
}

impl TrainGpuPreference {
    /// `watt-train --device` value for this preference (Mission Control's mapping): `cuda`,
    /// `metal` or `vulkan` as asked, otherwise `gpu` (any GPU, never a silent CPU fallback).
    #[must_use]
    pub fn device(&self) -> &'static str {
        match self.backend.trim().to_ascii_lowercase().as_str() {
            "cuda" => "cuda",
            "metal" => "metal",
            "vulkan" => "vulkan",
            _ => "gpu",
        }
    }

    fn write_json(&self, out: &mut String) {
        out.push_str("{\"backend\":");
        push_str(out, &self.backend);
        let _ = write!(out, ",\"min_vram_gb\":{}", self.min_vram_gb);
        if let Some(os) = &self.os {
            out.push_str(",\"os\":");
            push_str(out, os);
        }
        out.push('}');
    }

    fn from_json_value(v: &Value) -> Result<Self, SchemaError> {
        let Value::Obj(fields) = v else {
            return fail("gpu", "", format!("expected object, got {}", v.kind()));
        };
        let mut out = Self::default();
        for (key, val) in fields {
            let err = |m: String| SchemaError::new("gpu", key, m);
            match key.as_str() {
                "backend" => {
                    if let Some(b) = Option::<String>::parse(val).map_err(err)? {
                        out.backend = b;
                    }
                }
                "min_vram_gb" => {
                    if let Some(g) = Option::<u8>::parse(val).map_err(err)? {
                        out.min_vram_gb = g;
                    }
                }
                "os" => out.os = Option::<String>::parse(val).map_err(err)?,
                _ => return Err(SchemaError::unknown("gpu", key)),
            }
        }
        Ok(out)
    }
}

/// Most candidates one packed job trains ([`Wt02TrainConfig::candidates`]): bounds the job's
/// wall time and its artifact list.
pub const MAX_PACKED_CANDIDATES: usize = 16;

/// The file Mission Control writes [`Wt02TrainConfig::candidates`] to (a JSON array) and
/// passes as `watt-train train-wt02 --candidates <file>`.
pub const CANDIDATES_FILE: &str = "candidates.json";

/// The model artifact: `candidate.wrl6`, or `candidate-<name>.wrl6` for a packed candidate.
#[must_use]
pub fn model_file(candidate: Option<&str>) -> String {
    candidate.map_or_else(
        || "candidate.wrl6".to_string(),
        |n| format!("candidate-{n}.wrl6"),
    )
}

/// The trainer's `--eval-out` file: `eval.json`, or `eval-<name>.json` for a packed candidate,
/// where it is that candidate's training summary (`{"ok":false,"candidate",..,"error"}` when
/// it failed), not its `JobEval`: that is [`job_eval_file`].
#[must_use]
pub fn eval_file(candidate: Option<&str>) -> String {
    candidate.map_or_else(|| "eval.json".to_string(), |n| format!("eval-{n}.json"))
}

/// A packed candidate's `JobEval` (`JobEval.candidate = name`): `job_eval-<name>.json`, posted
/// by sandboxd after that candidate's lockbox release; absent for a failed candidate.
#[must_use]
pub fn job_eval_file(candidate: &str) -> String {
    format!("job_eval-{candidate}.json")
}

/// A packed candidate's `JobDisagreements`: `disagreements-<name>.json`.
#[must_use]
pub fn disagreements_file(candidate: &str) -> String {
    format!("disagreements-{candidate}.json")
}

/// Default `timeout_secs` when a request omits it (matches Mission Control).
pub const DEFAULT_TIMEOUT_SECS: u64 = 1800;

/// Safe shell-free argument check, identical to Mission Control's `safe_train_arg`.
///
/// # Errors
/// Returns a message for empty, overlong, `..`, control or shell-metacharacter arguments.
pub fn safe_train_arg(arg: &str) -> Result<(), String> {
    if arg.is_empty()
        || arg.len() > 256
        || arg.contains("..")
        || arg.bytes().any(|b| b < 0x20 || b == 0x7f)
        || [';', '&', '|', '`', '$', '(', ')', '<', '>']
            .into_iter()
            .any(|c| arg.contains(c))
    {
        return Err(format!("unsafe training argument `{arg}`"));
    }
    Ok(())
}

/// `r2://<project>/manifest.json` → `/datasets/<project>` (Mission Control's derivation).
#[must_use]
pub fn derive_datasets_dir(manifest_url: Option<&str>) -> Option<String> {
    let rest = manifest_url?.trim().strip_prefix("r2://")?;
    let project = rest.split('/').next()?.trim();
    if project.is_empty() || project.contains("..") {
        return None;
    }
    Some(format!("/datasets/{project}"))
}

fn check_non_negative(ctx: &'static str, field: &str, v: Option<f32>) -> Result<(), SchemaError> {
    match v {
        Some(x) if !x.is_finite() || x < 0.0 => {
            Err(SchemaError::new(ctx, field, "must be finite and >= 0.0"))
        }
        _ => Ok(()),
    }
}

/// A stated arch must be one of the mode's `backbones`, and set no field it does not read (an
/// unset arch is the trainer's default and is not judged).
fn check_arch(
    ctx: &'static str,
    backbones: &[Backbone],
    arch: Option<&str>,
    unread: impl Fn(Option<&str>) -> Vec<&'static str>,
) -> Result<(), SchemaError> {
    let Some(arch) = arch.map(str::trim).filter(|a| !a.is_empty()) else {
        return Ok(());
    };
    if !backbones.iter().any(|b| b.arch.eq_ignore_ascii_case(arch)) {
        let names: Vec<String> = backbones.iter().map(|b| format!("'{}'", b.arch)).collect();
        return Err(SchemaError::new(
            ctx,
            "arch",
            format!("must be one of {}", names.join(", ")),
        ));
    }
    if let Some(key) = unread(Some(arch)).first() {
        return Err(SchemaError::new(
            ctx,
            key,
            format!(
                "arch {arch:?} does not read `{key}` (BACKBONES): drop it or set an arch that does"
            ),
        ));
    }
    Ok(())
}

fn check_loops(ctx: &'static str, v: Option<u8>) -> Result<(), SchemaError> {
    match v {
        Some(l) if !(1..=4).contains(&l) => Err(SchemaError::new(ctx, "loops", "must be in 1..=4")),
        _ => Ok(()),
    }
}

/// A job nested in a wire object (`meta::PlannedJob::job`): its own JSON.
impl field::FieldValue for TrainJobSpec {
    fn is_set(&self) -> bool {
        true
    }
    fn write(&self, _: field::Emit, out: &mut String) {
        out.push_str(&self.to_json());
    }
    fn parse(v: &Value) -> Result<Self, String> {
        Self::from_json_value(v).map_err(|e| e.to_string())
    }
    fn parse_cli(_: Option<&str>) -> Result<Self, String> {
        Err("not a CLI value".to_string())
    }
    fn cli(&self, _: field::Emit) -> field::CliArg {
        field::CliArg::Skip
    }
}

impl TrainJobSpec {
    /// Serialize as the `POST /v1/train/jobs` request body. Unset fields are omitted.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        let mut first = true;
        out.push('{');
        push_key(&mut out, "name", &mut first);
        push_str(&mut out, &self.name);
        push_key(&mut out, "mode", &mut first);
        push_str(&mut out, self.mode.as_str());
        if let Some(url) = &self.dataset_manifest_url {
            push_key(&mut out, "dataset_manifest_url", &mut first);
            push_str(&mut out, url);
        }
        if let Some(c) = &self.wt02 {
            push_key(&mut out, "wt02", &mut first);
            c.write_json(&mut out);
        }
        if let Some(c) = &self.ppo_cabi {
            push_key(&mut out, "ppo_cabi", &mut first);
            c.write_json(&mut out);
        }
        if let Some(m) = &self.capability_manifest {
            push_key(&mut out, "capability_manifest", &mut first);
            crate::field::WireObject::write_json(m, &mut out);
        }
        push_key(&mut out, "artifact_paths", &mut first);
        self.artifact_paths.write(Emit::Plain, &mut out);
        if let Some(gpu) = &self.gpu {
            push_key(&mut out, "gpu", &mut first);
            gpu.write_json(&mut out);
        }
        let _ = write!(out, ",\"timeout_secs\":{}}}", self.timeout_secs);
        out
    }

    /// Strict parse of a `POST /v1/train/jobs` body. Unknown keys at any level are errors.
    ///
    /// # Errors
    /// [`SchemaError`] on syntax errors, wrong types, unknown keys or a missing `mode`.
    pub fn from_json(text: &str) -> Result<Self, SchemaError> {
        let v = json::parse(text).map_err(|e| SchemaError::new("job", "", e.to_string()))?;
        Self::from_json_value(&v)
    }

    /// Strict parse from an already-parsed JSON value.
    ///
    /// # Errors
    /// See [`Self::from_json`].
    pub fn from_json_value(v: &Value) -> Result<Self, SchemaError> {
        let Value::Obj(fields) = v else {
            return fail("job", "", format!("expected object, got {}", v.kind()));
        };
        let mut out = Self {
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            ..Self::default()
        };
        let mut saw_mode = false;
        for (key, val) in fields {
            let err = |m: String| SchemaError::new("job", key, m);
            match key.as_str() {
                "name" | "vertical_id" => {
                    out.name = Option::<String>::parse(val)
                        .map_err(err)?
                        .unwrap_or_default();
                }
                "mode" => {
                    let s = String::parse(val).map_err(err)?;
                    out.mode = TrainMode::parse(&s).ok_or_else(|| {
                        SchemaError::new("job", "mode", format!("unknown mode `{s}`"))
                    })?;
                    saw_mode = true;
                }
                "dataset_manifest_url" => {
                    out.dataset_manifest_url = Option::<String>::parse(val).map_err(err)?;
                }
                "wt02" if *val != Value::Null => {
                    out.wt02 = Some(Wt02TrainConfig::from_json_value(val)?);
                }
                "ppo_cabi" if *val != Value::Null => {
                    out.ppo_cabi = Some(PpoCabiTrainConfig::from_json_value(val)?);
                }
                "wt02" | "ppo_cabi" => {}
                "artifact_paths" => {
                    out.artifact_paths = Option::<Vec<String>>::parse(val)
                        .map_err(err)?
                        .unwrap_or_default();
                }
                "gpu" if *val != Value::Null => {
                    out.gpu = Some(TrainGpuPreference::from_json_value(val)?)
                }
                "gpu" => {}
                "capability_manifest" if *val != Value::Null => {
                    let m =
                        <control::CapabilityManifest as crate::field::WireObject>::from_json_value(
                            val,
                        )?;
                    m.validate()?;
                    out.capability_manifest = Some(m);
                }
                "capability_manifest" => {}
                "timeout_secs" => {
                    out.timeout_secs = Option::<u64>::parse(val)
                        .map_err(err)?
                        .unwrap_or(DEFAULT_TIMEOUT_SECS);
                }
                _ => return Err(SchemaError::unknown("job", key)),
            }
        }
        if !saw_mode {
            return fail("job", "mode", "missing");
        }
        Ok(out)
    }

    /// A packed job's candidates as single-model jobs: named `<job>#<candidate>`, overrides
    /// applied, writing [`model_file`] and [`eval_file`] (its training summary) of the
    /// candidate. Empty when unpacked.
    #[must_use]
    pub fn candidate_jobs(&self) -> Vec<Self> {
        let Some(c) = &self.wt02 else {
            return Vec::new();
        };
        c.candidates
            .iter()
            .map(|o| {
                let mut j = self.clone();
                j.name = format!("{}#{}", self.name, o.name);
                let (out, eval) = (model_file(Some(&o.name)), eval_file(Some(&o.name)));
                j.artifact_paths = vec![out.clone(), eval.clone()];
                if let Some(w) = j.wt02.as_mut() {
                    w.candidates = Vec::new();
                    o.apply(w);
                    (w.out, w.eval_out) = (Some(out), Some(eval));
                }
                j
            })
            .collect()
    }

    fn check_candidates(&self, c: &Wt02TrainConfig) -> Result<(), SchemaError> {
        let k = c.candidates.len();
        if k == 0 {
            return Ok(());
        }
        let err = |m: String| SchemaError::new("wt02", "candidates", m);
        if !(2..=MAX_PACKED_CANDIDATES).contains(&k) {
            return Err(err(format!(
                "{k} candidates; a packed job trains 2..={MAX_PACKED_CANDIDATES}"
            )));
        }
        if c.out.is_some() || c.eval_out.is_some() {
            return Err(err(
                "out and eval_out are per candidate (candidate-<name>.wrl6, eval-<name>.json); unset them"
                    .to_string(),
            ));
        }
        for (i, o) in c.candidates.iter().enumerate() {
            let n = o.name.as_str();
            if n.is_empty()
                || n.len() > 64
                || !n
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            {
                return Err(err(format!(
                    "candidate name `{n}` must be [A-Za-z0-9_-]{{1,64}}"
                )));
            }
            if c.candidates[..i].iter().any(|p| p.name == n) {
                return Err(err(format!("duplicate candidate name `{n}`")));
            }
        }
        for (o, j) in c.candidates.iter().zip(self.candidate_jobs()) {
            j.check_fields()
                .map_err(|e| err(format!("candidate `{}`: {e}", o.name)))?;
        }
        Ok(())
    }

    fn check_fields(&self) -> Result<(), SchemaError> {
        if self.timeout_secs == 0 {
            return fail("job", "timeout_secs", "must be > 0");
        }
        let mismatched = [
            ("wt02", self.wt02.is_some(), TrainMode::Wt02),
            ("ppo_cabi", self.ppo_cabi.is_some(), TrainMode::PpoCabi),
        ]
        .into_iter()
        .find(|&(_, set, mode)| set && mode != self.mode);
        if let Some((key, _, _)) = mismatched {
            return fail(
                "job",
                key,
                format!("config given but mode is `{}`", self.mode.as_str()),
            );
        }
        match self.mode {
            TrainMode::Wt02 => {
                if let Some(c) = &self.wt02 {
                    self.check_candidates(c)?;
                    check_loops("wt02", c.loops)?;
                    check_non_negative("wt02", "weight_decay", c.weight_decay)?;
                    check_non_negative("wt02", "huber_delta", c.huber_delta)?;
                    check_non_negative("wt02", "recency_decay", c.recency_decay)?;
                    check_non_negative("wt02", "ssl_weight", c.ssl_weight)?;
                    check_arch("wt02", Wt02TrainConfig::BACKBONES, c.arch.as_deref(), |a| {
                        c.unread(a)
                    })?;
                    if c.event_tokens && c.mm_patch_dim.is_some_and(|d| d > 0) {
                        return fail("wt02", "event_tokens", "cannot be combined with mm_patch_dim yet (both claim the observation tail)");
                    }
                    c.check_constraints()?;
                    if c.deltanet_heads == Some(0) {
                        return fail("wt02", "deltanet_heads", "must be >= 1");
                    }
                }
            }
            TrainMode::PpoCabi => {
                let Some(c) = &self.ppo_cabi else {
                    return fail("job", "ppo_cabi", "required for mode ppo-cabi");
                };
                check_loops("ppo_cabi", c.loops)?;
                check_arch(
                    "ppo_cabi",
                    PpoCabiTrainConfig::BACKBONES,
                    c.arch.as_deref(),
                    |a| c.unread(a),
                )?;
                check_non_negative("ppo_cabi", "kl_coef", c.kl_coef)?;
                if c.lib.trim().is_empty() || c.prefix.trim().is_empty() {
                    return fail("ppo_cabi", "lib", "lib and prefix are required");
                }
            }
        }
        Ok(())
    }

    /// The `watt-train <mode>` arguments Mission Control runs for this job, after
    /// [`Self::validate`]-equivalent checks. Every value passes [`safe_train_arg`].
    ///
    /// # Errors
    /// [`SchemaError`] when the job is invalid or an argument is unsafe.
    pub fn to_cli_args(&self) -> Result<Vec<String>, SchemaError> {
        self.check_fields()?;
        let mut args = Vec::with_capacity(32);
        let (extra, default_out): (&[String], &str) = match self.mode {
            TrainMode::Wt02 => {
                let empty = Wt02TrainConfig::empty();
                let c = self.wt02.as_ref().unwrap_or(&empty);
                if c.datasets_dir.is_none() {
                    let dir = derive_datasets_dir(self.dataset_manifest_url.as_deref())
                        .ok_or_else(|| {
                            SchemaError::new(
                                "wt02",
                                "datasets_dir",
                                "required (or dataset_manifest_url = r2://<project>/manifest.json)",
                            )
                        })?;
                    args.push("--datasets".to_string());
                    args.push(dir);
                }
                c.push_cli_args(&mut args);
                if !c.candidates.is_empty() {
                    args.push("--candidates".to_string());
                    args.push(CANDIDATES_FILE.to_string());
                }
                let extra: &[String] = self.wt02.as_ref().map_or(&[], |c| c.extra_args.as_slice());
                (
                    extra,
                    if c.out.is_some() || !c.candidates.is_empty() {
                        ""
                    } else {
                        "candidate.wrl6"
                    },
                )
            }
            TrainMode::PpoCabi => {
                let c = self
                    .ppo_cabi
                    .as_ref()
                    .ok_or_else(|| SchemaError::new("job", "ppo_cabi", "missing"))?;
                c.push_cli_args(&mut args);
                let out = if c.out.is_some() {
                    ""
                } else {
                    "candidate.wrl6"
                };
                (c.extra_args.as_slice(), out)
            }
        };
        if !default_out.is_empty() {
            args.push("--out".to_string());
            args.push(default_out.to_string());
        }
        args.extend(extra.iter().cloned());
        // A GPU job never defaults to `--device auto` (silent CPU fallback).
        if let Some(gpu) = &self.gpu {
            if !args
                .iter()
                .any(|a| a == "--device" || a.starts_with("--device="))
            {
                args.push("--device".to_string());
                args.push(gpu.device().to_string());
            }
        }
        for a in &args {
            if a.starts_with("--") && !extra.contains(a) {
                continue;
            }
            safe_train_arg(a).map_err(|m| SchemaError::new("job", "args", m))?;
        }
        Ok(args)
    }

    /// Artifacts to collect: `artifact_paths` when given, else the mode's outputs (`out`, plus
    /// `eval_out`), as Mission Control does.
    #[must_use]
    pub fn artifacts(&self) -> Vec<String> {
        if !self.artifact_paths.is_empty() {
            return self.artifact_paths.clone();
        }
        let packed = self.candidate_jobs();
        if !packed.is_empty() {
            return packed.into_iter().flat_map(|j| j.artifact_paths).collect();
        }
        let (out, eval, default_out) = match self.mode {
            TrainMode::Wt02 => {
                let c = self.wt02.as_ref();
                (
                    c.and_then(|c| c.out.clone()),
                    c.and_then(|c| c.eval_out.clone()),
                    "candidate.wrl6",
                )
            }
            TrainMode::PpoCabi => {
                let c = self.ppo_cabi.as_ref();
                (
                    c.and_then(|c| c.out.clone()),
                    c.and_then(|c| c.eval_out.clone()),
                    "candidate.wrl6",
                )
            }
        };
        let mut v = vec![out.unwrap_or_else(|| default_out.to_string())];
        v.extend(eval);
        v
    }

    /// Check the job the way Mission Control will before running it: mode/config match,
    /// required fields, value ranges, and safe arguments.
    ///
    /// # Errors
    /// The first [`SchemaError`] found.
    pub fn validate(&self) -> Result<(), SchemaError> {
        self.to_cli_args().map(drop)
    }

    /// [`Self::validate`], plus what only the project's `spec` decides: `sim` needs a
    /// `spec.simulator` (the trainer refuses `--sim` without one). Mission Control calls it at
    /// submit, with the spec it renders into the job.
    ///
    /// # Errors
    /// The first [`SchemaError`] found.
    pub fn validate_for(&self, spec: &crate::spec::ProjectSpec) -> Result<(), SchemaError> {
        self.validate()?;
        if spec.simulator.is_none() && self.wt02.as_ref().is_some_and(|c| c.sim == Some(true)) {
            return fail("wt02", "sim", "the spec declares no simulator");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
