//! Shared typed `POST /v1/train/jobs` schema for the Watt SDK, Mission Control, and `watt-train`.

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
pub use input::{pool_ref_latent, GLOBAL_ENTITY_ID, MAX_REF_SLOTS, REF_CTX_DIM, REF_LATENT_DIM};
pub use types::{
    PpoCabiTrainConfig, TrainGpuPreference, TrainJobSpec, TrainMode, Wt02Overrides, Wt02TrainConfig,
};

use field::field_table;
use json::{push_key, push_str, Value};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaError {
    pub context: &'static str,
    pub field: String,
    pub message: String,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Backbone {
    pub arch: &'static str,
    pub reads: &'static [&'static str],
}

const DELTANET_FIELDS: &[&str] = &[
    "hidden",
    "layers",
    "deltanet_heads",
    "moe_experts",
    "moe_top_k",
    "attn_every",
    "attn_window",
];

pub const BACKBONES: &[Backbone] = &[
    Backbone {
        arch: "mingru",
        reads: &["hidden", "layers"],
    },
    Backbone {
        arch: "deltanet",
        reads: DELTANET_FIELDS,
    },
    Backbone {
        arch: "titans",
        reads: &[
            "hidden",
            "layers",
            "deltanet_heads",
            "titans_mlp_dim",
            "titans_chunk",
        ],
    },
    Backbone {
        arch: "auto",
        reads: &[],
    },
];

pub const PPO_CABI_BACKBONES: &[Backbone] = &[
    Backbone {
        arch: "mingru",
        reads: &[],
    },
    Backbone {
        arch: "deltanet",
        reads: &["deltanet_heads", "moe_experts", "moe_top_k", "attn_window"],
    },
];

pub const DEFAULT_ARCH: &str = "mingru";

#[must_use]
pub fn backbone_reads(arch: Option<&str>, key: &str) -> bool {
    backbone_reads_in(BACKBONES, arch, key)
}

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

field_table!(Wt02TrainConfig, "wt02", backbones BACKBONES, retired [
    "stream", "obs_dim", "act_dim", "act_dims", "head_names", "head_weights", "schema_hash",
    "huber_delta", "recency_decay", "quantiles", "ssl_weight", "event_tokens", "ssl_next_event",
    "loss_weighting", "pos_weight", "continuous_head", "continuous_heads", "moe_shared_expert",
    "loop_start", "loop_end", "short_conv_k", "ple_vocab", "ple_dim", "mm_patch_dim",
] {
    datasets_dir: Skip, Some("--datasets");
    hidden: Skip, Some("--hidden");
    layers: Skip, Some("--layers");
    epochs: Skip, Some("--epochs");
    lr: Skip, Some("--lr");
    weight_decay: Skip, Some("--weight-decay");
    anneal_lr: Skip, Some("--anneal-lr");
    batch_size: Skip, Some("--batch-size");
    seq_len: Skip, Some("--seq-len");
    stateful: Skip, Some("--stateful");
    event_entity: Skip, Some("--event-entity");
    latency_budget_us: Skip, Some("--latency-budget-us");
    val_from_ms: Skip, Some("--val-from-ms");
    spec: Skip, Some("--spec");
    distill_from: Skip, Some("--distill-from");
    distill_alpha: Skip, Some("--distill-alpha");
    distill_temp: Skip, Some("--distill-temp");
    sim: Skip, Some("--sim");
    sim_acts: Skip, Some("--sim-acts");
    no_act_teacher: Skip, Some("--no-act-teacher");
    jepa_weight: SkipZero, Some("--jepa-weight");
    world_model_weight: Skip, Some("--world-model-weight");
    diloco_sync_every: SkipZero, Some("--diloco-sync-every");
    diloco_workers: SkipZero, None;
    optimizer: Skip, Some("--optimizer");
    muon_lr: SkipZero, Some("--muon-lr");
    no_ref_slots: Skip, Some("--no-ref-slots");
    ref_dropout: SkipZero, Some("--ref-dropout");
    arch: Skip, Some("--arch");
    deltanet_heads: Skip, Some("--deltanet-heads");
    moe_experts: SkipZero, Some("--moe-experts");
    moe_top_k: SkipZero, Some("--moe-top-k");
    attn_every: SkipZero, Some("--attn-every");
    attn_window: SkipZero, Some("--attn-window");
    group_by_tenant: Skip, Some("--group-by-tenant");
    loops: Loops, Some("--loops");
    init_from: Skip, Some("--init-from");
    init_trunk: Skip, Some("--init-trunk");
    lr_schedule: Skip, Some("--lr-schedule");
    mup: Skip, Some("--mup");
    rho1_keep: Skip, Some("--rho1-keep");
    mhc_streams: SkipZero, Some("--mhc-streams");
    qk_norm: Skip, Some("--qk-norm");
    fp8: Skip, Some("--fp8");
    titans_mlp_dim: SkipZero, Some("--titans-mlp-dim");
    titans_chunk: SkipZero, Some("--titans-chunk");
    cross_entity: Skip, Some("--cross-entity");
    out: Skip, Some("--out");
    eval_out: Skip, Some("--eval-out");
    extra_args: Skip, None;
    candidates: Skip, None;
});

field_table!(PpoCabiTrainConfig, "ppo_cabi", backbones PPO_CABI_BACKBONES, retired [
    "symlog_critic", "act_spec", "moe_shared_expert", "loop_start", "loop_end",
    "ple_vocab", "ple_dim", "mm_patch_dim",
] {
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
    critic_warmup_updates: SkipZero, Some("--critic-warmup-updates");
    lib_sig: Skip, Some("--lib-sig");
    lib_pubkey: Skip, Some("--pubkey");
    arch: Skip, Some("--arch");
    deltanet_heads: Skip, Some("--deltanet-heads");
    moe_experts: SkipZero, Some("--moe-experts");
    moe_top_k: SkipZero, Some("--moe-top-k");
    attn_window: SkipZero, Some("--attn-window");
    out: Skip, Some("--out");
    eval_out: Skip, Some("--eval-out");
    extra_args: Skip, None;
});

impl Wt02TrainConfig {
    fn resolved_arch(&self) -> &str {
        self.arch
            .as_deref()
            .map(str::trim)
            .filter(|a| !a.is_empty())
            .unwrap_or(DEFAULT_ARCH)
    }

    pub fn check_constraints(&self) -> Result<(), SchemaError> {
        if self.sim == Some(true) {
            let arch = self.resolved_arch();
            if arch.eq_ignore_ascii_case("deltanet") {
                if self.attn_every.unwrap_or(0) > 0 {
                    return fail(
                        "wt02",
                        "sim",
                        "sim mode with deltanet requires attn_every == 0",
                    );
                }
            } else if !arch.eq_ignore_ascii_case("mingru") {
                return fail(
                    "wt02",
                    "sim",
                    "sim mode trains the MinGRU or pure DeltaNet backbone",
                );
            }
        }
        Ok(())
    }

    pub fn enforce_constraints(&mut self, binding_arch: bool) {
        if self.sim != Some(true) {
            return;
        }
        let arch = self.resolved_arch();
        if arch.eq_ignore_ascii_case("mingru") {
            return;
        }
        if arch.eq_ignore_ascii_case("deltanet") {
            if self.attn_every.unwrap_or(0) > 0 {
                if binding_arch {
                    self.sim = None;
                } else {
                    self.attn_every = None;
                    self.attn_window = None;
                }
            }
            return;
        }
        if binding_arch {
            self.sim = None;
        } else {
            self.arch = Some("mingru".to_string());
        }
    }

    #[must_use]
    pub fn candidates_json(&self) -> String {
        let mut out = String::with_capacity(64 * self.candidates.len() + 2);
        self.candidates.write(Emit::Plain, &mut out);
        out
    }

    pub fn parse_candidates(text: &str) -> Result<Vec<Wt02Overrides>, SchemaError> {
        let v =
            json::parse(text).map_err(|e| SchemaError::new("wt02", "candidates", e.to_string()))?;
        Vec::<Wt02Overrides>::parse(&v).map_err(|m| SchemaError::new("wt02", "candidates", m))
    }
}

impl TrainMode {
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

pub const MAX_PACKED_CANDIDATES: usize = 16;
pub const CANDIDATES_FILE: &str = "candidates.json";
pub const DEFAULT_TIMEOUT_SECS: u64 = 1800;

#[must_use]
pub fn model_file(candidate: Option<&str>) -> String {
    candidate.map_or_else(
        || "candidate.safetensors".to_string(),
        |n| format!("candidate-{n}.safetensors"),
    )
}

#[must_use]
pub fn eval_file(candidate: Option<&str>) -> String {
    candidate.map_or_else(|| "eval.json".to_string(), |n| format!("eval-{n}.json"))
}

#[must_use]
pub fn job_eval_file(candidate: &str) -> String {
    format!("job_eval-{candidate}.json")
}

#[must_use]
pub fn disagreements_file(candidate: &str) -> String {
    format!("disagreements-{candidate}.json")
}

pub fn safe_train_arg(arg: &str) -> Result<(), String> {
    if arg.is_empty()
        || arg.len() > 256
        || arg.contains("..")
        || arg.bytes().any(|b| b < 0x20 || b == 0x7f)
        || arg.contains([';', '&', '|', '`', '$', '(', ')', '<', '>'])
    {
        return Err(format!("unsafe training argument `{arg}`"));
    }
    Ok(())
}

#[must_use]
pub fn derive_datasets_dir(manifest_url: Option<&str>) -> Option<String> {
    let project = manifest_url?
        .trim()
        .strip_prefix("r2://")?
        .split('/')
        .next()?
        .trim();
    (!project.is_empty() && !project.contains("..")).then(|| format!("/datasets/{project}"))
}

fn check_non_negative(ctx: &'static str, field: &str, v: Option<f32>) -> Result<(), SchemaError> {
    if v.is_some_and(|x| !x.is_finite() || x < 0.0) {
        return fail(ctx, field, "must be finite and >= 0.0");
    }
    Ok(())
}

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
        return fail(ctx, "arch", format!("must be one of {}", names.join(", ")));
    }
    if let Some(key) = unread(Some(arch)).first() {
        return fail(
            ctx,
            key,
            format!(
                "arch {arch:?} does not read `{key}` (BACKBONES): drop it or set an arch that does"
            ),
        );
    }
    Ok(())
}

fn check_loops(ctx: &'static str, v: Option<u8>) -> Result<(), SchemaError> {
    if v.is_some_and(|l| !(1..=8).contains(&l)) {
        return fail(ctx, "loops", "must be in 1..=8");
    }
    Ok(())
}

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
    #[must_use]
    pub fn to_json(&self) -> String {
        let (mut out, mut first) = (String::with_capacity(512), true);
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

    pub fn from_json(text: &str) -> Result<Self, SchemaError> {
        let v = json::parse(text).map_err(|e| SchemaError::new("job", "", e.to_string()))?;
        Self::from_json_value(&v)
    }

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
                "name" => {
                    out.name = Option::<String>::parse(val)
                        .map_err(err)?
                        .unwrap_or_default()
                }
                "mode" => {
                    let s = String::parse(val).map_err(err)?;
                    out.mode = TrainMode::parse(&s).ok_or_else(|| {
                        SchemaError::new("job", "mode", format!("unknown mode `{s}`"))
                    })?;
                    saw_mode = true;
                }
                "dataset_manifest_url" => {
                    out.dataset_manifest_url = Option::<String>::parse(val).map_err(err)?
                }
                "wt02" if *val != Value::Null => {
                    out.wt02 = Some(Wt02TrainConfig::from_json_value(val)?)
                }
                "ppo_cabi" if *val != Value::Null => {
                    out.ppo_cabi = Some(PpoCabiTrainConfig::from_json_value(val)?)
                }
                "gpu" if *val != Value::Null => {
                    out.gpu = Some(TrainGpuPreference::from_json_value(val)?)
                }
                "capability_manifest" if *val != Value::Null => {
                    let m =
                        <control::CapabilityManifest as field::WireObject>::from_json_value(val)?;
                    m.validate()?;
                    out.capability_manifest = Some(m);
                }
                "wt02" | "ppo_cabi" | "gpu" | "capability_manifest" => {}
                "artifact_paths" => {
                    out.artifact_paths = Option::<Vec<String>>::parse(val)
                        .map_err(err)?
                        .unwrap_or_default()
                }
                "timeout_secs" => {
                    out.timeout_secs = Option::<u64>::parse(val)
                        .map_err(err)?
                        .unwrap_or(DEFAULT_TIMEOUT_SECS)
                }
                _ => return Err(SchemaError::unknown("job", key)),
            }
        }
        if !saw_mode {
            return fail("job", "mode", "missing");
        }
        Ok(out)
    }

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
                "out and eval_out are per candidate (candidate-<name>.safetensors, eval-<name>.json); unset them".into(),
            ));
        }
        for (i, o) in c.candidates.iter().enumerate() {
            let n = o.name.as_str();
            if n.is_empty()
                || n.len() > 64
                || !n
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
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
        for (key, set, mode) in [
            ("wt02", self.wt02.is_some(), TrainMode::Wt02),
            ("ppo_cabi", self.ppo_cabi.is_some(), TrainMode::PpoCabi),
        ] {
            if set && mode != self.mode {
                return fail(
                    "job",
                    key,
                    format!("config given but mode is `{}`", self.mode.as_str()),
                );
            }
        }
        match self.mode {
            TrainMode::Wt02 => {
                if let Some(c) = &self.wt02 {
                    self.check_candidates(c)?;
                    check_loops("wt02", c.loops)?;
                    check_non_negative("wt02", "weight_decay", c.weight_decay)?;
                    if let Some(w) = c.jepa_weight {
                        if !(w.is_finite() && (0.0..=10.0).contains(&w)) {
                            return fail("wt02", "jepa_weight", "must be finite in 0.0..=10.0");
                        }
                    }
                    if let Some(w) = c.world_model_weight {
                        if !(w.is_finite() && (0.0..=10.0).contains(&w)) {
                            return fail(
                                "wt02",
                                "world_model_weight",
                                "must be finite in 0.0..=10.0",
                            );
                        }
                    }
                    if c.diloco_sync_every == Some(0) {
                        return fail("wt02", "diloco_sync_every", "must be >= 1");
                    }
                    if c.diloco_workers.is_some_and(|w| !(1..=8).contains(&w)) {
                        return fail("wt02", "diloco_workers", "must be in 1..=8");
                    }
                    if let Some(opt) = c.optimizer.as_deref() {
                        let opt = opt.trim();
                        if !opt.eq_ignore_ascii_case("adamw") && !opt.eq_ignore_ascii_case("muon") {
                            return fail("wt02", "optimizer", "must be 'adamw' or 'muon'");
                        }
                    }
                    if let Some(lr) = c.muon_lr {
                        if !(lr.is_finite() && lr > 0.0 && lr <= 1.0) {
                            return fail("wt02", "muon_lr", "must be finite in (0.0, 1.0]");
                        }
                    }
                    if let Some(d) = c.ref_dropout {
                        if !(d.is_finite() && (0.0..=0.9).contains(&d)) {
                            return fail("wt02", "ref_dropout", "must be finite in 0.0..=0.9");
                        }
                    }
                    if let Some(raw) = c.sim_acts.as_deref() {
                        let raw = raw.trim();
                        let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
                        let ok = !raw.is_empty()
                            && parts.iter().all(|p| {
                                !p.is_empty()
                                    && p.bytes().all(|b| {
                                        b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
                                    })
                            });
                        let has_dup = (1..parts.len()).any(|i| parts[..i].contains(&parts[i]));
                        if !ok || has_dup {
                            return fail(
                                "wt02",
                                "sim_acts",
                                "must be unique comma-separated act head names ([A-Za-z0-9_-]+)",
                            );
                        }
                    }
                    check_arch("wt02", Wt02TrainConfig::BACKBONES, c.arch.as_deref(), |a| {
                        c.unread(a)
                    })?;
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

    pub fn to_cli_args(&self) -> Result<Vec<String>, SchemaError> {
        self.check_fields()?;
        let mut args = Vec::with_capacity(32);
        let (extra, need_out): (&[String], bool) = match self.mode {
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
                    args.extend(["--datasets".to_string(), dir]);
                }
                c.push_cli_args(&mut args);
                if !c.candidates.is_empty() {
                    args.extend(["--candidates".to_string(), CANDIDATES_FILE.to_string()]);
                }
                (
                    self.wt02.as_ref().map_or(&[], |c| c.extra_args.as_slice()),
                    c.out.is_none() && c.candidates.is_empty(),
                )
            }
            TrainMode::PpoCabi => {
                let c = self
                    .ppo_cabi
                    .as_ref()
                    .ok_or_else(|| SchemaError::new("job", "ppo_cabi", "missing"))?;
                c.push_cli_args(&mut args);
                (c.extra_args.as_slice(), c.out.is_none())
            }
        };
        if need_out {
            args.extend(["--out".to_string(), "candidate.safetensors".to_string()]);
        }
        args.extend(extra.iter().cloned());
        if let Some(gpu) = &self.gpu {
            if !args
                .iter()
                .any(|a| a == "--device" || a.starts_with("--device="))
            {
                args.extend(["--device".to_string(), gpu.device().to_string()]);
            }
        }
        for a in &args {
            if !(a.starts_with("--") && !extra.contains(a)) {
                safe_train_arg(a).map_err(|m| SchemaError::new("job", "args", m))?;
            }
        }
        Ok(args)
    }

    #[must_use]
    pub fn artifacts(&self) -> Vec<String> {
        if !self.artifact_paths.is_empty() {
            return self.artifact_paths.clone();
        }
        let packed = self.candidate_jobs();
        if !packed.is_empty() {
            return packed.into_iter().flat_map(|j| j.artifact_paths).collect();
        }
        let (out, eval) = match self.mode {
            TrainMode::Wt02 => (
                self.wt02.as_ref().and_then(|c| c.out.clone()),
                self.wt02.as_ref().and_then(|c| c.eval_out.clone()),
            ),
            TrainMode::PpoCabi => (
                self.ppo_cabi.as_ref().and_then(|c| c.out.clone()),
                self.ppo_cabi.as_ref().and_then(|c| c.eval_out.clone()),
            ),
        };
        let mut v = vec![out.unwrap_or_else(|| "candidate.safetensors".to_string())];
        v.extend(eval);
        v
    }

    pub fn validate(&self) -> Result<(), SchemaError> {
        self.to_cli_args().map(drop)
    }

    pub fn validate_for(&self, spec: &crate::spec::ProjectSpec) -> Result<(), SchemaError> {
        self.validate()?;
        if let Some(c) = self.wt02.as_ref() {
            if spec.simulator.is_none() && (c.sim == Some(true) || c.sim_acts.is_some()) {
                return fail("wt02", "sim", "the spec declares no simulator");
            }
            if let Some(raw) = c.sim_acts.as_deref() {
                for a in raw.split(',').map(str::trim) {
                    if !spec.acts.iter().any(|d| d.name == a) {
                        return fail(
                            "wt02",
                            "sim_acts",
                            format!("act `{a}` is not declared in spec.acts"),
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
