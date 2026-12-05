//! Shared typed `POST /v1/train/jobs` schema for the Watt SDK, Mission Control and `watt-train`.
//!
//! One field table per training mode (`wt02`, `ppo-cabi`, `lora-sft`, `grpo`) generates:
//!
//! - the JSON writer ([`TrainJobSpec::to_json`]),
//! - a strict parser that rejects unknown keys ([`TrainJobSpec::from_json`]),
//! - the `watt-train` command line ([`TrainJobSpec::to_cli_args`]) and its reverse
//!   ([`Wt02TrainConfig::apply_cli_flag`]),
//! - validation that refuses fields `watt-train` does not implement yet
//!   ([`TrainJobSpec::validate`]).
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
pub mod timeline;
mod types;
pub mod view;

use std::fmt::Write as _;

pub use field::{Arity, CliArg, Emit, FieldSpec, FieldValue, Support};
pub use types::{
    ContinuousHeadSpec, GrpoTrainConfig, LoraSftTrainConfig, PpoCabiTrainConfig,
    TrainGpuPreference, TrainJobSpec, TrainMode, Wt02Overrides, Wt02TrainConfig, WT02_ALL_STREAMS,
};

use field::field_table;
use json::{push_key, push_str, Value};

/// A schema violation: wrong type, unknown key, bad value or a field `watt-train` lacks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaError {
    /// Config object (`"job"`, `"wt02"`, `"ppo_cabi"`, `"lora_sft"`, `"grpo"`, `"gpu"`).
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
/// short Conv1D, per-layer lookup embeddings, the multimodal branch, PonderNet + VoD.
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
    "halting",
    "halt_max_steps",
    "halt_beta",
    "vod_head",
];

/// Every backbone and the arch-specific config fields it reads (wt02 and `ppo_cabi` share the
/// keys), as train-wt02 dispatches them. A field some backbone lists is arch-specific: only the
/// backbones that list it read it. An unset or empty arch is the trainer's default, `mingru`;
/// an unknown arch reads none. Every other field is read by every backbone. `auto` is the
/// derived DeltaNet backbone: its recipe sets `hidden`, `layers`, the heads, MoE and SWA
/// itself (and refuses the MoE/SWA flags); it reads the halting/VoD fields. `ssl_weight` is
/// MinGRU-only (DeltaNet and auto refuse it).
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
            "halting",
            "halt_max_steps",
            "halt_beta",
            "vod_head",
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
            "attn_every",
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

/// What a [`Requires`] rule's key needs, and the minimum that meets it: the planner turns a
/// need on at exactly this minimum ([`Requires::resolve`]), `validate` refuses a config without it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    /// Another field set; its minimum is the CLI value `on` (`None`: a presence flag).
    Set {
        key: &'static str,
        on: Option<&'static str>,
    },
    /// An integer field at least `min` (its minimum); `unset` is the trainer's value when it is
    /// not set.
    AtLeast {
        key: &'static str,
        min: i128,
        unset: i128,
    },
    /// A field that is one of `values` (case-insensitive); the first is its minimum. `unset` is
    /// the trainer's value when it is not set.
    OneOf {
        key: &'static str,
        values: &'static [&'static str],
        unset: &'static str,
    },
}

/// A config's fields by name, as a [`Requires`] rule reads and writes them (generated for
/// every field table).
pub trait Fields {
    fn is_set(&self, key: &str) -> bool;
    fn count(&self, key: &str) -> Option<i128>;
    fn text(&self, key: &str) -> Option<&str>;
    /// Set `key` from a CLI value (`None`: a presence flag); `false` when it does not parse or
    /// the table has no such key.
    fn set_cli(&mut self, key: &str, value: Option<&str>) -> bool;
    /// Reset `key` to its unset value.
    fn reset(&mut self, key: &str);
}

impl Need {
    /// The field this need reads.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Set { key, .. } | Self::AtLeast { key, .. } | Self::OneOf { key, .. } => key,
        }
    }

    /// Whether the need holds in `c`.
    pub fn met(self, c: &impl Fields) -> bool {
        match self {
            Self::Set { key, .. } => c.is_set(key),
            Self::AtLeast { key, min, unset } => c.count(key).unwrap_or(unset) >= min,
            Self::OneOf { key, values, unset } => {
                let v = c
                    .text(key)
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .unwrap_or(unset);
                values.iter().any(|x| x.eq_ignore_ascii_case(v))
            }
        }
    }
}

/// A config field the trainer refuses unless another field enables it, and the fields that go
/// with it (unused once it is gone).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Requires {
    pub key: &'static str,
    pub needs: Need,
    pub with: &'static [&'static str],
    /// The trainer's refusal.
    pub why: &'static str,
}

/// Every [`Requires`] rule, as train-wt02 refuses them (wt02 and `ppo_cabi` share the keys; a
/// rule whose key a table lacks never applies). `validate` refuses a config that breaks one;
/// the planner's canonicaliser ([`Requires::resolve`], `meta::canonicalise`) turns each need
/// on at its minimum instead, so it never emits one.
pub const REQUIRES: &[Requires] = &[
    Requires {
        key: "halting",
        needs: Need::AtLeast {
            key: "loops",
            min: 2,
            unset: 1,
        },
        with: &["halt_max_steps", "halt_beta", "vod_head"],
        why: "PonderNet halting needs loops >= 2 (unset loops is the trainer's 1)",
    },
    Requires {
        key: "halting",
        needs: Need::OneOf {
            key: "arch",
            values: &["deltanet", "auto"],
            unset: DEFAULT_ARCH,
        },
        with: &["halt_max_steps", "halt_beta", "vod_head"],
        why: "PonderNet halting needs a DeltaNet backbone (arch deltanet or auto)",
    },
    Requires {
        key: "vod_head",
        needs: Need::Set {
            key: "halting",
            on: Some("pondernet"),
        },
        with: &[],
        why: "the VoD head needs halting",
    },
    Requires {
        key: "sim",
        needs: Need::OneOf {
            key: "arch",
            values: &["mingru"],
            unset: DEFAULT_ARCH,
        },
        with: &[],
        why: "sim mode trains the MinGRU backbone",
    },
];

impl Requires {
    /// Whether `c` breaks this rule: its key is set and its need is not met.
    pub fn broken(&self, c: &impl Fields) -> bool {
        c.is_set(self.key) && !self.needs.met(c)
    }

    /// The first rule `c` breaks.
    pub fn first_broken(c: &impl Fields) -> Option<&'static Self> {
        REQUIRES.iter().find(|r| r.broken(c))
    }

    /// Meet every rule: a set key turns its needs on at their minimum, transitively (halting
    /// sets loops to 2; the VoD head sets halting, which sets loops), never lowering a value
    /// that already meets one. A need on a `fixed` key is never changed: a key whose need
    /// there is unmet is dropped instead, with its `with` fields and every key that needs it.
    ///
    /// # Errors
    /// The rule whose need conflicts with another set key's need on the same field (halting
    /// needs a DeltaNet arch, sim needs MinGRU): the two value sets do not intersect. `c` is
    /// then partly resolved and is to be discarded.
    pub fn resolve(c: &mut impl Fields, fixed: &[&str]) -> Result<(), &'static Self> {
        // Drop every set key no resolution can keep: a need unmet on a fixed field, or a set
        // need whose key is itself dropped.
        while let Some(r) = REQUIRES
            .iter()
            .find(|r| c.is_set(r.key) && !feasible(c, r.key, fixed, REQUIRES.len()))
        {
            for key in std::iter::once(r.key).chain(r.with.iter().copied()) {
                c.reset(key);
            }
        }
        // Then turn needs on. Each step sets one field to a value that meets every set key's
        // rule on it, so a bounded number of steps settles (a chain is at most the table).
        for _ in 0..=REQUIRES.len() * REQUIRES.len() {
            let Some(r) = Self::first_broken(c) else {
                return Ok(());
            };
            let ok = match r.needs {
                Need::Set { key, on } => c.set_cli(key, on),
                Need::AtLeast { key, min, .. } => c.set_cli(key, Some(&min.to_string())),
                Need::OneOf { key, values, .. } => {
                    let allowed = values.iter().find(|v| {
                        REQUIRES.iter().all(|o| {
                            !c.is_set(o.key)
                                || !matches!(o.needs, Need::OneOf { key: k, values: vs, .. }
                                    if k == key && !vs.iter().any(|x| x.eq_ignore_ascii_case(v)))
                        })
                    });
                    allowed.is_some_and(|v| c.set_cli(key, Some(v)))
                }
            };
            if !ok {
                return Err(r);
            }
        }
        Self::first_broken(c).map_or(Ok(()), Err)
    }
}

/// Whether set key `key` can be kept with the fields in `fixed` unchanged.
fn feasible(c: &impl Fields, key: &str, fixed: &[&str], depth: usize) -> bool {
    REQUIRES.iter().filter(|r| r.key == key).all(|r| {
        let need = r.needs.key();
        if fixed.contains(&need) {
            r.needs.met(c)
        } else {
            match r.needs {
                Need::Set { key, .. } => depth > 0 && feasible(c, key, fixed, depth - 1),
                Need::AtLeast { .. } | Need::OneOf { .. } => true,
            }
        }
    })
}

field_table!(Wt02TrainConfig, "wt02", backbones BACKBONES, aliases ["act_dims" => "act_dim", "continuous_heads" => "continuous_head"] {
    datasets_dir: Skip, Some("--datasets"), Trainer;
    stream: SkipZero, Some("--stream"), Trainer;
    obs_dim: Skip, Some("--obs-dim"), Trainer;
    act_dim: Skip, Some("--act-dim"), Trainer;
    head_names: Skip, Some("--head-names"), Trainer;
    head_weights: Skip, Some("--head-weights"), Trainer;
    schema_hash: Skip, Some("--schema-hash"), Trainer;
    hidden: Skip, Some("--hidden"), Trainer;
    layers: Skip, Some("--layers"), Trainer;
    epochs: Skip, Some("--epochs"), Trainer;
    lr: Skip, Some("--lr"), Trainer;
    weight_decay: Skip, Some("--weight-decay"), Trainer;
    anneal_lr: Skip, Some("--anneal-lr"), Trainer;
    huber_delta: SkipZero, Some("--huber-delta"), Trainer;
    batch_size: Skip, Some("--batch-size"), Trainer;
    seq_len: Skip, Some("--seq-len"), Trainer;
    stateful: Skip, Some("--stateful"), Trainer;
    recency_decay: SkipZero, Some("--recency-decay"), Trainer;
    quantiles: Skip, Some("--quantiles"), Trainer;
    ssl_weight: SkipZero, Some("--ssl-weight"), Trainer;
    event_tokens: Skip, Some("--event-tokens"), Trainer;
    event_v_ent: Skip, Some("--event-v-ent"), NotYet;
    event_entity: Skip, Some("--event-entity"), Trainer;
    ssl_next_event: Skip, Some("--ssl-next-event"), Trainer;
    loss_weighting: Skip, Some("--loss-weighting"), Trainer;
    halting: Skip, Some("--halting"), Trainer;
    halt_max_steps: Skip, Some("--halt-max-steps"), Trainer;
    halt_beta: Skip, Some("--halt-beta"), Trainer;
    vod_head: Skip, Some("--vod-head"), Trainer;
    latency_budget_us: Skip, Some("--latency-budget-us"), Trainer;
    val_from_ms: Skip, Some("--val-from-ms"), Trainer;
    spec: Skip, Some("--spec"), Trainer;
    distill_from: Skip, Some("--distill-from"), Trainer;
    distill_alpha: Skip, Some("--distill-alpha"), Trainer;
    distill_temp: Skip, Some("--distill-temp"), Trainer;
    sim: Skip, Some("--sim"), Trainer;
    no_act_teacher: Skip, Some("--no-act-teacher"), Trainer;
    arch: Skip, Some("--arch"), Trainer;
    deltanet_heads: Skip, Some("--deltanet-heads"), Trainer;
    moe_experts: SkipZero, Some("--moe-experts"), Trainer;
    moe_top_k: SkipZero, Some("--moe-top-k"), Trainer;
    attn_every: SkipZero, Some("--attn-every"), Trainer;
    attn_window: SkipZero, Some("--attn-window"), Trainer;
    group_by_tenant: Skip, Some("--group-by-tenant"), Trainer;
    pos_weight: Skip, Some("--pos-weight"), Trainer;
    loops: Loops, Some("--loops"), Trainer;
    continuous_head: Skip, Some("--continuous-head"), Trainer;
    moe_shared_expert: Skip, Some("--moe-shared-expert"), Trainer;
    loop_start: Skip, Some("--loop-start"), Trainer;
    loop_end: Skip, Some("--loop-end"), Trainer;
    short_conv_k: SkipZero, Some("--short-conv-k"), Trainer;
    ple_vocab: SkipZero, Some("--ple-vocab"), Trainer;
    ple_dim: SkipZero, Some("--ple-dim"), Trainer;
    mm_patch_dim: SkipZero, Some("--mm-patch-dim"), Trainer;
    init_from: Skip, Some("--init-from"), Trainer;
    out: Skip, Some("--out"), Trainer;
    eval_out: Skip, Some("--eval-out"), Trainer;
    extra_args: Skip, None, Trainer;
    candidates: Skip, None, Trainer;
});

field_table!(PpoCabiTrainConfig, "ppo_cabi", backbones PPO_CABI_BACKBONES, aliases [] {
    lib: Plain, Some("--lib"), Trainer;
    prefix: Plain, Some("--prefix"), Trainer;
    rounds: Skip, Some("--rounds"), Trainer;
    steps_per_round: Skip, Some("--steps-per-round"), Trainer;
    num_envs: Skip, Some("--num-envs"), Trainer;
    horizon: Skip, Some("--horizon"), Trainer;
    hidden: Skip, Some("--hidden"), Trainer;
    layers: Skip, Some("--layers"), Trainer;
    loops: Loops, Some("--loops"), Trainer;
    lr: Skip, Some("--lr"), Trainer;
    init_from: Skip, Some("--init-from"), Trainer;
    kl_coef: SkipZero, Some("--kl-coef"), Trainer;
    anneal_lr: Skip, Some("--anneal-lr"), Trainer;
    anneal_ent_coef: Skip, Some("--anneal-ent-coef"), Trainer;
    symlog_critic: Skip, Some("--symlog-critic"), Trainer;
    act_spec: Skip, Some("--act-spec"), Trainer;
    critic_warmup_updates: SkipZero, Some("--critic-warmup-updates"), Trainer;
    event_tokens: Skip, Some("--event-tokens"), NotYet;
    event_v_ent: Skip, Some("--event-v-ent"), NotYet;
    ssl_next_event: Skip, Some("--ssl-next-event"), NotYet;
    loss_weighting: Skip, Some("--loss-weighting"), NotYet;
    halting: Skip, Some("--halting"), NotYet;
    halt_max_steps: Skip, Some("--halt-max-steps"), NotYet;
    halt_beta: Skip, Some("--halt-beta"), NotYet;
    vod_head: Skip, Some("--vod-head"), NotYet;
    latency_budget_us: Skip, Some("--latency-budget-us"), NotYet;
    selfplay_pool: Skip, Some("--selfplay-pool"), NotYet;
    lib_sig: Skip, Some("--lib-sig"), Trainer;
    lib_pubkey: Skip, Some("--pubkey"), Trainer;
    arch: Skip, Some("--arch"), Trainer;
    deltanet_heads: Skip, Some("--deltanet-heads"), Trainer;
    moe_experts: SkipZero, Some("--moe-experts"), Trainer;
    moe_top_k: SkipZero, Some("--moe-top-k"), Trainer;
    attn_every: SkipZero, Some("--attn-every"), NotYet;
    attn_window: SkipZero, Some("--attn-window"), Trainer;
    moe_shared_expert: Skip, Some("--moe-shared-expert"), Trainer;
    loop_start: Skip, Some("--loop-start"), Trainer;
    loop_end: Skip, Some("--loop-end"), Trainer;
    short_conv_k: SkipZero, Some("--short-conv-k"), NotYet;
    ple_vocab: SkipZero, Some("--ple-vocab"), Trainer;
    ple_dim: SkipZero, Some("--ple-dim"), Trainer;
    mm_patch_dim: SkipZero, Some("--mm-patch-dim"), Trainer;
    out: Skip, Some("--out"), Trainer;
    eval_out: Skip, Some("--eval-out"), Trainer;
    extra_args: Skip, None, Trainer;
});

field_table!(LoraSftTrainConfig, "lora_sft", backbones &[], aliases [] {
    base_model: Plain, Some("--base-model"), Trainer;
    rank: Skip, Some("--rank"), Trainer;
    alpha: Skip, Some("--alpha"), Trainer;
    epochs: Skip, Some("--epochs"), Trainer;
    lr: Skip, Some("--lr"), Trainer;
    max_seq_len: SkipZero, Some("--max-seq-len"), Trainer;
    max_steps: Skip, Some("--max-steps"), Trainer;
    grad_accum: SkipZero, Some("--grad-accum"), Trainer;
    shuffle_seed: Skip, Some("--shuffle-seed"), Trainer;
    skip_samples: SkipZero, Some("--skip-samples"), Trainer;
    init_adapter_url: Skip, Some("--init-adapter"), Trainer;
    out: Skip, Some("--out"), Trainer;
    extra_args: Skip, None, Trainer;
});

field_table!(GrpoTrainConfig, "grpo", backbones &[], aliases [] {
    base_model: Plain, Some("--base-model"), Trainer;
    rank: Skip, Some("--rank"), Trainer;
    alpha: Skip, Some("--alpha"), Trainer;
    epochs: Skip, Some("--epochs"), Trainer;
    lr: Skip, Some("--lr"), Trainer;
    group_size: Skip, Some("--group-size"), Trainer;
    max_seq_len: SkipZero, Some("--max-seq-len"), Trainer;
    max_steps: Skip, Some("--max-steps"), Trainer;
    grad_accum: SkipZero, Some("--grad-accum"), Trainer;
    shuffle_seed: Skip, Some("--shuffle-seed"), Trainer;
    skip_samples: SkipZero, Some("--skip-samples"), Trainer;
    init_adapter_url: Skip, Some("--init-adapter"), Trainer;
    out: Skip, Some("--out"), Trainer;
    extra_args: Skip, None, Trainer;
});

impl Wt02TrainConfig {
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
    /// Parse the wire name (`"wt02"`, `"ppo-cabi"`, `"lora-sft"`, `"grpo"`; Mission Control
    /// also accepts `"ppo_cabi"` and `"lora_sft"`).
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "wt02" => Some(Self::Wt02),
            "ppo-cabi" | "ppo_cabi" => Some(Self::PpoCabi),
            "lora-sft" | "lora_sft" => Some(Self::LoraSft),
            "grpo" => Some(Self::Grpo),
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

/// `init_adapter_url` rule (Mission Control's): `http(s)://` URLs up to 2048 bytes with no
/// `..` or control bytes (presigned query strings may contain `&`); anything else must pass
/// [`safe_train_arg`]. Mission Control presigns `r2://` keys itself.
///
/// # Errors
/// Returns a message for an unsafe value.
pub fn safe_adapter_url(v: &str) -> Result<(), String> {
    if v.starts_with("https://") || v.starts_with("http://") {
        if v.len() > 2048 || v.contains("..") || v.bytes().any(|b| b < 0x20 || b == 0x7f) {
            return Err(format!("unsafe init_adapter_url `{v}`"));
        }
        return Ok(());
    }
    safe_train_arg(v)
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

fn check_supported(ctx: &'static str, unsupported: &[&'static str]) -> Result<(), SchemaError> {
    if unsupported.is_empty() {
        return Ok(());
    }
    Err(SchemaError::new(
        ctx,
        unsupported[0],
        format!(
            "not implemented by watt-train yet: {}; unset it or land the trainer flag first",
            unsupported.join(", ")
        ),
    ))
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
        if let Some(c) = &self.lora_sft {
            push_key(&mut out, "lora_sft", &mut first);
            c.write_json(&mut out);
        }
        if let Some(c) = &self.grpo {
            push_key(&mut out, "grpo", &mut first);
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
                "lora_sft" if *val != Value::Null => {
                    out.lora_sft = Some(LoraSftTrainConfig::from_json_value(val)?);
                }
                "grpo" if *val != Value::Null => {
                    out.grpo = Some(GrpoTrainConfig::from_json_value(val)?);
                }
                "wt02" | "ppo_cabi" | "lora_sft" | "grpo" => {}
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
            ("lora_sft", self.lora_sft.is_some(), TrainMode::LoraSft),
            ("grpo", self.grpo.is_some(), TrainMode::Grpo),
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
                    check_supported("wt02", &c.not_yet_supported())?;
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
                    if let Some(r) = c.unmet() {
                        return fail("wt02", r.key, r.why);
                    }
                    if c.deltanet_heads == Some(0) {
                        return fail("wt02", "deltanet_heads", "must be >= 1");
                    }
                }
            }
            TrainMode::PpoCabi => {
                let Some(c) = &self.ppo_cabi else {
                    return fail("job", "ppo_cabi", "required for mode ppo-cabi");
                };
                check_supported("ppo_cabi", &c.not_yet_supported())?;
                check_loops("ppo_cabi", c.loops)?;
                check_arch(
                    "ppo_cabi",
                    PpoCabiTrainConfig::BACKBONES,
                    c.arch.as_deref(),
                    |a| c.unread(a),
                )?;
                if let Some(r) = c.unmet() {
                    return fail("ppo_cabi", r.key, r.why);
                }
                check_non_negative("ppo_cabi", "kl_coef", c.kl_coef)?;
                if c.lib.trim().is_empty() || c.prefix.trim().is_empty() {
                    return fail("ppo_cabi", "lib", "lib and prefix are required");
                }
            }
            TrainMode::LoraSft => {
                let Some(c) = &self.lora_sft else {
                    return fail("job", "lora_sft", "required for mode lora-sft");
                };
                if c.base_model.trim().is_empty() {
                    return fail("lora_sft", "base_model", "required");
                }
            }
            TrainMode::Grpo => {
                let Some(c) = &self.grpo else {
                    return fail("job", "grpo", "required for mode grpo");
                };
                if c.base_model.trim().is_empty() {
                    return fail("grpo", "base_model", "required");
                }
            }
        }
        Ok(())
    }

    /// The `watt-train <mode>` arguments Mission Control runs for this job, after
    /// [`Self::validate`]-equivalent checks. Every value passes [`safe_train_arg`].
    ///
    /// `init_adapter_url` is passed through as given; Mission Control presigns `r2://` URLs.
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
            TrainMode::LoraSft | TrainMode::Grpo => {
                if let Some(dir) = derive_datasets_dir(self.dataset_manifest_url.as_deref()) {
                    args.push("--datasets".to_string());
                    args.push(dir);
                }
                let (extra, has_out) = if let Some(c) = &self.lora_sft {
                    c.push_cli_args(&mut args);
                    (c.extra_args.as_slice(), c.out.is_some())
                } else if let Some(c) = &self.grpo {
                    c.push_cli_args(&mut args);
                    (c.extra_args.as_slice(), c.out.is_some())
                } else {
                    (&[][..], false)
                };
                (extra, if has_out { "" } else { "adapter.safetensors" })
            }
        };
        if !default_out.is_empty() {
            args.push("--out".to_string());
            args.push(default_out.to_string());
        }
        if matches!(self.mode, TrainMode::LoraSft | TrainMode::Grpo) {
            // Mission Control always asks the LLM trainers for an eval report.
            args.push("--eval-out".to_string());
            args.push("eval.json".to_string());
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
        for (i, a) in args.iter().enumerate() {
            if a.starts_with("--") && !extra.contains(a) {
                continue;
            }
            let check = if i > 0 && args[i - 1] == "--init-adapter" {
                safe_adapter_url(a)
            } else {
                safe_train_arg(a)
            };
            check.map_err(|m| SchemaError::new("job", "args", m))?;
        }
        Ok(args)
    }

    /// Artifacts to collect: `artifact_paths` when given, else the mode's outputs (`out`, plus
    /// `eval_out` for wt02/ppo-cabi or `eval.json` for lora-sft/grpo), as Mission Control does.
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
            TrainMode::LoraSft => (
                self.lora_sft.as_ref().and_then(|c| c.out.clone()),
                Some("eval.json".to_string()),
                "adapter.safetensors",
            ),
            TrainMode::Grpo => (
                self.grpo.as_ref().and_then(|c| c.out.clone()),
                Some("eval.json".to_string()),
                "adapter.safetensors",
            ),
        };
        let mut v = vec![out.unwrap_or_else(|| default_out.to_string())];
        v.extend(eval);
        v
    }

    /// Check the job the way Mission Control will before running it: mode/config match,
    /// required fields, value ranges, safe arguments, and no fields `watt-train` lacks.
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
