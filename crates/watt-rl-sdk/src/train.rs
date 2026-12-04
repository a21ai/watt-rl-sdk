//! First-Class Native Training Job Specification (`POST /v1/train/jobs`, `v0.8.1`).
//!
//! Replaces the legacy `/v1/sandbox/jobs` container-command hack with a typed, zero-dep
//! [`TrainJobSpec`] matching `watt-mc`'s `/v1/train/jobs` contract 1:1 across all 4 native
//! training modes (`wt02`, `ppo-cabi`, `lora-sft`, `grpo`).

use std::fmt::Write as _;

use crate::autoloop::AutoRetrainConfig;

/// Native training workload mode dispatched by `watt-mc` to `watt-train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TrainMode {
    /// Supervised / offline RL training directly from `WT02` shards (`mode: "wt02"`).
    #[default]
    #[cfg_attr(feature = "serde", serde(rename = "wt02"))]
    Wt02,
    /// Online PPO against a C-ABI `cdylib` environment (`mode: "ppo-cabi"`).
    #[cfg_attr(feature = "serde", serde(rename = "ppo-cabi"))]
    PpoCabi,
    /// LoRA supervised fine-tuning for LLM checkpoints (`mode: "lora-sft"`).
    #[cfg_attr(feature = "serde", serde(rename = "lora-sft"))]
    LoraSft,
    /// Group Relative Policy Optimization (RLVR) for LLM checkpoints (`mode: "grpo"`).
    #[cfg_attr(feature = "serde", serde(rename = "grpo"))]
    Grpo,
}

impl TrainMode {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wt02 => "wt02",
            Self::PpoCabi => "ppo-cabi",
            Self::LoraSft => "lora-sft",
            Self::Grpo => "grpo",
        }
    }
}

/// GPU backend preference for `watt-mc`'s first-class RL placer.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrainGpuPreference {
    /// `"any"`, `"metal"`, `"cuda"`, or `"vulkan"` (default `"any"`).
    pub backend: String,
    /// Minimum VRAM in GiB (default `1`).
    pub min_vram_gb: u8,
}

impl Default for TrainGpuPreference {
    #[inline]
    fn default() -> Self {
        Self {
            backend: "any".to_string(),
            min_vram_gb: 1,
        }
    }
}

/// Continuous-head mode for `Wt02TrainConfig` (`v0.9.0`: unifies boolean single-head and CSV
/// multi-head specifications into one clean typed enum).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ContinuousHeadSpec {
    /// All discrete cross-entropy heads (`"continuous_head": false`).
    #[default]
    None,
    /// Single continuous regression head (`"continuous_head": true`).
    All,
    /// Per-head CSV specification (e.g. `"0,0,1,0"` or `"price,margin"`).
    Csv(String),
}

/// Sentinel [`Wt02TrainConfig::stream`] value meaning "no stream filter: train on every
/// stream" (`v0.9.6`). Serialized as `"stream":null`, which Watt Mission Control maps to
/// omitting `--stream`.
pub const WT02_ALL_STREAMS: u16 = u16::MAX;

/// Typed config for `mode: "wt02"` (`watt-train train-wt02`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Wt02TrainConfig {
    /// Optional dataset directory (auto-derived from `r2://<project>/manifest.json` if `None`).
    pub datasets_dir: Option<String>,
    pub stream: u16,
    pub hidden: u32,
    pub layers: u32,
    pub epochs: u32,
    pub lr: f32,
    pub batch_size: u32,
    /// Looped recurrent depth (`1..=4`, default `1`).
    pub loops: u8,
    /// Continuous regression head specification (`None` = discrete, `All` = continuous,
    /// `Csv("0,0,1,0")` = per-head multi-head mix).
    #[cfg_attr(feature = "serde", serde(default))]
    pub continuous_head: ContinuousHeadSpec,
    /// Optional explicit observation width (`obs_dim`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub obs_dim: Option<u32>,
    /// Optional per-head action dimensions CSV (e.g. `"2,2,2,2"` for joint multi-head `train-wt02`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub act_dim: Option<String>,
    /// Optional per-head names CSV (e.g. `"intro,missed_call,alert,spam"`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub head_names: Option<String>,
    /// Optional per-head loss weights CSV (e.g. `"1.0,1.2,1.5,1.0"`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub head_weights: Option<String>,
    /// Optional hex feature schema hash (e.g. `"0x..."`) embedded into the trained `WMD1` footer.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub schema_hash: Option<String>,
    /// Optional AdamW weight decay coefficient (`--weight-decay`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub weight_decay: Option<f32>,
    /// Linearly / cosine anneal learning rate over training epochs (`--anneal-lr`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub anneal_lr: bool,
    /// Optional Huber loss delta for continuous regression heads (`--huber-delta`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub huber_delta: Option<f32>,
    /// Optional sequence backbone architecture (`--arch`, e.g. `"mingru"`, `"deltanet"`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub arch: Option<String>,
    /// Optional DeltaNet attention head count (`--deltanet-heads`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub deltanet_heads: Option<u32>,
    /// Group training sequences by `tenant_id` with per-tenant recurrent state resets (`--group-by-tenant`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub group_by_tenant: Option<bool>,
    /// Optional positive-class loss weights for binary discrete heads (`--pos-weight`, per-head or scalar).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub pos_weight: Option<Vec<f32>>,
    /// Optional Sparse MoE FFN expert count (`--moe-experts`, `2..=16`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub moe_experts: Option<u32>,
    /// Optional Sparse MoE FFN active top-K experts per token (`--moe-top-k`, `1..=moe_experts`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub moe_top_k: Option<u32>,
    /// Optional 3:1 Hybrid Sliding-Window Attention stride (`--attn-every`, e.g. `4`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub attn_every: Option<u32>,
    /// Optional Sliding-Window Attention KV window length (`--attn-window`, `1..=256`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub attn_window: Option<u32>,
    /// Enable an always-on shared expert alongside routed Sparse MoE experts (`--moe-shared-expert`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub moe_shared_expert: Option<bool>,
    /// Middle-only looped recurrence start layer inclusive (`--loop-start`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub loop_start: Option<u32>,
    /// Middle-only looped recurrence end layer exclusive (`--loop-end`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub loop_end: Option<u32>,
    /// Short Causal Conv1D kernel width (`--short-conv-k`, `2..=8`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub short_conv_k: Option<u32>,
    /// Per-Layer Lookup Embedding vocabulary size (`--ple-vocab`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub ple_vocab: Option<u32>,
    /// Per-Layer Lookup Embedding inner dimension (`--ple-dim`, default `16`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub ple_dim: Option<u32>,
    /// Encoder-Free Tiny Multimodal hMLP input slice width (`--mm-patch-dim`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub mm_patch_dim: Option<u32>,
    /// Optional incumbent `<champion.wrl6>` path/artifact for warm-start training.
    #[cfg_attr(feature = "serde", serde(default))]
    pub init_from: Option<String>,
    pub out: String,
    pub eval_out: Option<String>,
    pub extra_args: Vec<String>,
}

impl Default for Wt02TrainConfig {
    fn default() -> Self {
        Self {
            datasets_dir: None,
            stream: 1,
            hidden: 64,
            layers: 2,
            epochs: 12,
            lr: 3e-4,
            batch_size: 256,
            loops: 1,
            continuous_head: ContinuousHeadSpec::None,
            obs_dim: None,
            act_dim: None,
            head_names: None,
            head_weights: None,
            schema_hash: None,
            weight_decay: None,
            anneal_lr: false,
            huber_delta: None,
            arch: None,
            deltanet_heads: None,
            group_by_tenant: None,
            pos_weight: None,
            moe_experts: None,
            moe_top_k: None,
            attn_every: None,
            attn_window: None,
            moe_shared_expert: None,
            loop_start: None,
            loop_end: None,
            short_conv_k: None,
            ple_vocab: None,
            ple_dim: None,
            mm_patch_dim: None,
            init_from: None,
            out: "candidate.wrl6".to_string(),
            eval_out: Some("eval.json".to_string()),
            extra_args: Vec::new(),
        }
    }
}

impl Wt02TrainConfig {
    /// Train on every stream (`"stream":null`, `v0.9.6`).
    #[must_use]
    pub const fn with_all_streams(mut self) -> Self {
        self.stream = WT02_ALL_STREAMS;
        self
    }

    /// Set an optional stream filter (`None` = every stream, `v0.9.6`).
    #[must_use]
    pub const fn with_stream(mut self, stream: Option<u16>) -> Self {
        self.stream = match stream {
            Some(s) => s,
            None => WT02_ALL_STREAMS,
        };
        self
    }

    /// Set explicit observation dimension (`obs_dim`).
    #[inline]
    #[must_use]
    pub const fn with_obs_dim(mut self, obs_dim: u32) -> Self {
        self.obs_dim = Some(obs_dim);
        self
    }

    /// Set multi-head action dimensions CSV (e.g. `"2,2,2,2"`).
    #[inline]
    #[must_use]
    pub fn with_act_dim(mut self, act_dim: impl Into<String>) -> Self {
        self.act_dim = Some(act_dim.into());
        self
    }

    /// Set multi-head names CSV (e.g. `"intro,missed_call,alert,spam"`).
    #[inline]
    #[must_use]
    pub fn with_head_names(mut self, head_names: impl Into<String>) -> Self {
        self.head_names = Some(head_names.into());
        self
    }

    /// Set multi-head loss weights CSV (e.g. `"1.0,1.2,1.5,1.0"`).
    #[inline]
    #[must_use]
    pub fn with_head_weights(mut self, head_weights: impl Into<String>) -> Self {
        self.head_weights = Some(head_weights.into());
        self
    }

    /// Set single-head boolean `continuous_head` mode.
    #[inline]
    #[must_use]
    pub fn with_continuous_head(mut self, continuous: bool) -> Self {
        self.continuous_head = if continuous {
            ContinuousHeadSpec::All
        } else {
            ContinuousHeadSpec::None
        };
        self
    }

    /// Set multi-head `continuous_head` CSV specification (e.g. `"0,0,1,0"` or `"price,margin"`).
    #[inline]
    #[must_use]
    pub fn with_continuous_heads(mut self, csv: impl Into<String>) -> Self {
        self.continuous_head = ContinuousHeadSpec::Csv(csv.into());
        self
    }

    /// Set explicit hex schema hash string (e.g. `"0x..."`).
    #[inline]
    #[must_use]
    pub fn with_schema_hash(mut self, schema_hash: impl Into<String>) -> Self {
        self.schema_hash = Some(schema_hash.into());
        self
    }

    /// Set `schema_hash` directly from a `u64` (formatted as `"0x{:016x}"`).
    #[inline]
    #[must_use]
    pub fn with_schema_hash_u64(mut self, hash: u64) -> Self {
        self.schema_hash = Some(format!("0x{hash:016x}"));
        self
    }

    /// Set AdamW weight decay coefficient (`weight_decay`).
    #[inline]
    #[must_use]
    pub const fn with_weight_decay(mut self, weight_decay: f32) -> Self {
        self.weight_decay = Some(weight_decay);
        self
    }

    /// Enable or disable learning-rate annealing (`anneal_lr`).
    #[inline]
    #[must_use]
    pub const fn with_anneal_lr(mut self, anneal_lr: bool) -> Self {
        self.anneal_lr = anneal_lr;
        self
    }

    /// Set Huber loss delta for continuous regression heads (`huber_delta`).
    #[inline]
    #[must_use]
    pub const fn with_huber_delta(mut self, huber_delta: f32) -> Self {
        self.huber_delta = Some(huber_delta);
        self
    }

    /// Set sequence backbone architecture (`arch`, e.g. `"mingru"`, `"deltanet"`).
    #[inline]
    #[must_use]
    pub fn with_arch(mut self, arch: impl Into<String>) -> Self {
        self.arch = Some(arch.into());
        self
    }

    /// Set DeltaNet attention head count (`deltanet_heads`).
    #[inline]
    #[must_use]
    pub const fn with_deltanet_heads(mut self, heads: u32) -> Self {
        self.deltanet_heads = Some(heads);
        self
    }

    /// Enable or disable per-tenant sequence grouping with recurrent state resets (`group_by_tenant`).
    #[inline]
    #[must_use]
    pub const fn with_group_by_tenant(mut self, group_by_tenant: bool) -> Self {
        self.group_by_tenant = Some(group_by_tenant);
        self
    }

    /// Set per-head positive-class weights for binary discrete heads (`pos_weight`).
    #[inline]
    #[must_use]
    pub fn with_pos_weight(mut self, weights: impl Into<Vec<f32>>) -> Self {
        self.pos_weight = Some(weights.into());
        self
    }

    /// Set a single scalar positive-class weight (`pos_weight: [weight]`).
    #[inline]
    #[must_use]
    pub fn with_pos_weight_scalar(mut self, weight: f32) -> Self {
        self.pos_weight = Some(vec![weight]);
        self
    }

    /// Set Sparse MoE FFN expert count (`moe_experts`, `2..=16`).
    #[inline]
    #[must_use]
    pub const fn with_moe_experts(mut self, experts: u32) -> Self {
        self.moe_experts = Some(experts);
        self
    }

    /// Set Sparse MoE FFN top-K active experts (`moe_top_k`).
    #[inline]
    #[must_use]
    pub const fn with_moe_top_k(mut self, top_k: u32) -> Self {
        self.moe_top_k = Some(top_k);
        self
    }

    /// Set 3:1 Hybrid Sliding-Window Attention layer stride (`attn_every`).
    #[inline]
    #[must_use]
    pub const fn with_attn_every(mut self, attn_every: u32) -> Self {
        self.attn_every = Some(attn_every);
        self
    }

    /// Set Sliding-Window Attention KV window length (`attn_window`, `1..=256`).
    #[inline]
    #[must_use]
    pub const fn with_attn_window(mut self, attn_window: u32) -> Self {
        self.attn_window = Some(attn_window);
        self
    }

    /// Enable or disable always-on shared MoE expert (`moe_shared_expert`).
    #[inline]
    #[must_use]
    pub const fn with_moe_shared_expert(mut self, enabled: bool) -> Self {
        self.moe_shared_expert = Some(enabled);
        self
    }

    /// Set middle-only looped recurrence range `loop_start..loop_end`.
    #[inline]
    #[must_use]
    pub const fn with_loop_range(mut self, start: u32, end: u32) -> Self {
        self.loop_start = Some(start);
        self.loop_end = Some(end);
        self
    }

    /// Set Short Causal Conv1D kernel width (`short_conv_k`, `2..=8`).
    #[inline]
    #[must_use]
    pub const fn with_short_conv_k(mut self, k: u32) -> Self {
        self.short_conv_k = Some(k);
        self
    }

    /// Set Per-Layer Lookup Embedding vocabulary & dimension (`ple_vocab`, `ple_dim`).
    #[inline]
    #[must_use]
    pub const fn with_ple(mut self, vocab: u32, dim: u32) -> Self {
        self.ple_vocab = Some(vocab);
        self.ple_dim = Some(dim);
        self
    }

    /// Set Encoder-Free Tiny Multimodal hMLP input slice width (`mm_patch_dim`).
    #[inline]
    #[must_use]
    pub const fn with_mm_patch_dim(mut self, dim: u32) -> Self {
        self.mm_patch_dim = Some(dim);
        self
    }
}

/// Typed config for `mode: "ppo-cabi"`.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PpoCabiTrainConfig {
    pub lib: String,
    pub prefix: String,
    #[cfg_attr(feature = "serde", serde(default))]
    pub rounds: Option<u32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub steps_per_round: Option<u32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub loops: Option<u8>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub hidden: Option<u32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub layers: Option<u32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub lr: Option<f32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub num_envs: Option<u32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub horizon: Option<u32>,
    /// Optional KL divergence penalty coefficient against the warm-start policy (`init_from`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub kl_coef: Option<f32>,
    /// Optional incumbent `<champion.wrl6>` path/URL for Stage-2 PPO warm-start & KL anchoring.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub init_from: Option<String>,
    /// Linearly anneal learning rate over PPO updates.
    #[cfg_attr(feature = "serde", serde(default))]
    pub anneal_lr: bool,
    /// Linearly anneal entropy bonus coefficient over PPO updates.
    #[cfg_attr(feature = "serde", serde(default))]
    pub anneal_ent_coef: bool,
    /// Use DreamerV3 41-bin Symlog TwoHot distributional critic (`--symlog-critic`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub symlog_critic: bool,
    /// Optional hybrid discrete + continuous Gaussian action head spec (`--act-spec`, e.g. `"d:4,c:1,c:1"`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub act_spec: Option<String>,
    /// Optional sequence backbone architecture (`--arch`, e.g. `"mingru"`, `"deltanet"`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub arch: Option<String>,
    /// Optional DeltaNet attention head count (`--deltanet-heads`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub deltanet_heads: Option<u32>,
    /// Optional Sparse MoE FFN expert count (`--moe-experts`, `2..=16`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub moe_experts: Option<u32>,
    /// Optional Sparse MoE FFN top-K active experts (`--moe-top-k`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub moe_top_k: Option<u32>,
    /// Optional 3:1 Hybrid Sliding-Window Attention layer stride (`--attn-every`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub attn_every: Option<u32>,
    /// Optional Sliding-Window Attention KV window length (`--attn-window`, `1..=256`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub attn_window: Option<u32>,
    /// Enable an always-on shared expert alongside routed Sparse MoE experts (`--moe-shared-expert`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub moe_shared_expert: Option<bool>,
    /// Middle-only looped recurrence start layer inclusive (`--loop-start`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub loop_start: Option<u32>,
    /// Middle-only looped recurrence end layer exclusive (`--loop-end`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub loop_end: Option<u32>,
    /// Short Causal Conv1D kernel width (`--short-conv-k`, `2..=8`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub short_conv_k: Option<u32>,
    /// Per-Layer Lookup Embedding vocabulary size (`--ple-vocab`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub ple_vocab: Option<u32>,
    /// Per-Layer Lookup Embedding inner dimension (`--ple-dim`, default `16`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub ple_dim: Option<u32>,
    /// Encoder-Free Tiny Multimodal hMLP input slice width (`--mm-patch-dim`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub mm_patch_dim: Option<u32>,
    /// Optional number of critic-only warmup updates before policy updates begin.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub critic_warmup_updates: Option<u32>,
    /// Optional Ed25519 hex signature of the C-ABI library (`lib`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub lib_sig: Option<String>,
    /// Optional Ed25519 hex public key corresponding to `lib_sig`.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub lib_pubkey: Option<String>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub out: Option<String>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub eval_out: Option<String>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub extra_args: Vec<String>,
}

impl PpoCabiTrainConfig {
    /// Set KL divergence penalty coefficient (`kl_coef`) for anchored Stage-2 PPO.
    #[inline]
    #[must_use]
    pub const fn with_kl_coef(mut self, kl_coef: f32) -> Self {
        self.kl_coef = Some(kl_coef);
        self
    }

    /// Set warm-start checkpoint path/URL (`init_from`) for Stage-2 PPO.
    #[inline]
    #[must_use]
    pub fn with_init_from(mut self, init_from: impl Into<String>) -> Self {
        self.init_from = Some(init_from.into());
        self
    }

    /// Enable or disable learning-rate annealing (`anneal_lr`).
    #[inline]
    #[must_use]
    pub const fn with_anneal_lr(mut self, anneal_lr: bool) -> Self {
        self.anneal_lr = anneal_lr;
        self
    }

    /// Enable or disable entropy-coefficient annealing (`anneal_ent_coef`).
    #[inline]
    #[must_use]
    pub const fn with_anneal_ent_coef(mut self, anneal_ent_coef: bool) -> Self {
        self.anneal_ent_coef = anneal_ent_coef;
        self
    }

    /// Enable or disable DreamerV3 41-bin Symlog TwoHot distributional critic (`symlog_critic`).
    #[inline]
    #[must_use]
    pub const fn with_symlog_critic(mut self, symlog_critic: bool) -> Self {
        self.symlog_critic = symlog_critic;
        self
    }

    /// Set hybrid discrete + continuous Gaussian action head spec (`act_spec`, e.g. `"d:4,c:1,c:1"`).
    #[inline]
    #[must_use]
    pub fn with_act_spec(mut self, act_spec: impl Into<String>) -> Self {
        self.act_spec = Some(act_spec.into());
        self
    }

    /// Set sequence backbone architecture (`arch`, e.g. `"mingru"`, `"deltanet"`).
    #[inline]
    #[must_use]
    pub fn with_arch(mut self, arch: impl Into<String>) -> Self {
        self.arch = Some(arch.into());
        self
    }

    /// Set DeltaNet attention head count (`deltanet_heads`).
    #[inline]
    #[must_use]
    pub const fn with_deltanet_heads(mut self, heads: u32) -> Self {
        self.deltanet_heads = Some(heads);
        self
    }

    /// Set Sparse MoE FFN expert count (`moe_experts`, `2..=16`).
    #[inline]
    #[must_use]
    pub const fn with_moe_experts(mut self, experts: u32) -> Self {
        self.moe_experts = Some(experts);
        self
    }

    /// Set Sparse MoE FFN top-K active experts (`moe_top_k`).
    #[inline]
    #[must_use]
    pub const fn with_moe_top_k(mut self, top_k: u32) -> Self {
        self.moe_top_k = Some(top_k);
        self
    }

    /// Set 3:1 Hybrid Sliding-Window Attention layer stride (`attn_every`).
    #[inline]
    #[must_use]
    pub const fn with_attn_every(mut self, attn_every: u32) -> Self {
        self.attn_every = Some(attn_every);
        self
    }

    /// Set Sliding-Window Attention KV window length (`attn_window`, `1..=256`).
    #[inline]
    #[must_use]
    pub const fn with_attn_window(mut self, attn_window: u32) -> Self {
        self.attn_window = Some(attn_window);
        self
    }

    /// Enable or disable always-on shared MoE expert (`moe_shared_expert`).
    #[inline]
    #[must_use]
    pub const fn with_moe_shared_expert(mut self, enabled: bool) -> Self {
        self.moe_shared_expert = Some(enabled);
        self
    }

    /// Set middle-only looped recurrence range `loop_start..loop_end`.
    #[inline]
    #[must_use]
    pub const fn with_loop_range(mut self, start: u32, end: u32) -> Self {
        self.loop_start = Some(start);
        self.loop_end = Some(end);
        self
    }

    /// Set Short Causal Conv1D kernel width (`short_conv_k`, `2..=8`).
    #[inline]
    #[must_use]
    pub const fn with_short_conv_k(mut self, k: u32) -> Self {
        self.short_conv_k = Some(k);
        self
    }

    /// Set Per-Layer Lookup Embedding vocabulary & dimension (`ple_vocab`, `ple_dim`).
    #[inline]
    #[must_use]
    pub const fn with_ple(mut self, vocab: u32, dim: u32) -> Self {
        self.ple_vocab = Some(vocab);
        self.ple_dim = Some(dim);
        self
    }

    /// Set Encoder-Free Tiny Multimodal hMLP input slice width (`mm_patch_dim`).
    #[inline]
    #[must_use]
    pub const fn with_mm_patch_dim(mut self, dim: u32) -> Self {
        self.mm_patch_dim = Some(dim);
        self
    }

    /// Set critic-only warmup updates (`critic_warmup_updates`) before actor updates start.
    #[inline]
    #[must_use]
    pub const fn with_critic_warmup_updates(mut self, updates: u32) -> Self {
        self.critic_warmup_updates = Some(updates);
        self
    }

    /// Attach Ed25519 cartridge signature (`lib_pubkey`, `lib_sig`).
    #[inline]
    #[must_use]
    pub fn with_lib_signature(
        mut self,
        pubkey_hex: impl Into<String>,
        sig_hex: impl Into<String>,
    ) -> Self {
        self.lib_pubkey = Some(pubkey_hex.into());
        self.lib_sig = Some(sig_hex.into());
        self
    }
}

/// Typed config for `mode: "lora-sft"`.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LoraSftTrainConfig {
    pub base_model: String,
    pub rank: Option<u16>,
    pub alpha: Option<f32>,
    pub epochs: Option<u32>,
    pub lr: Option<f32>,
    /// Optional cap on optimizer steps (cleanly stops at `N` steps, writes artifacts, exits 0).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub max_steps: Option<u32>,
    /// Optional maximum token sequence length (`--max-seq-len`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub max_seq_len: Option<u32>,
    /// Optional gradient accumulation steps.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub grad_accum: Option<u32>,
    /// Optional deterministic dataset shuffle seed.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub shuffle_seed: Option<u64>,
    /// Optional number of leading samples to skip (resume/streaming cursor).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub skip_samples: Option<u64>,
    pub out: Option<String>,
    /// Optional prior LoRA adapter URL (`r2://...` or `https://...`) for warm-start chaining.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub init_adapter_url: Option<String>,
    pub extra_args: Vec<String>,
}

impl LoraSftTrainConfig {
    #[inline]
    #[must_use]
    pub const fn with_max_seq_len(mut self, max_seq_len: u32) -> Self {
        self.max_seq_len = Some(max_seq_len);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_grad_accum(mut self, grad_accum: u32) -> Self {
        self.grad_accum = Some(grad_accum);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_shuffle_seed(mut self, seed: u64) -> Self {
        self.shuffle_seed = Some(seed);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_skip_samples(mut self, skip: u64) -> Self {
        self.skip_samples = Some(skip);
        self
    }
}

/// Typed config for `mode: "grpo"`.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GrpoTrainConfig {
    pub base_model: String,
    pub rank: Option<u16>,
    pub alpha: Option<f32>,
    pub epochs: Option<u32>,
    pub lr: Option<f32>,
    pub group_size: Option<u32>,
    /// Optional cap on optimizer steps (cleanly stops at `N` steps, writes artifacts, exits 0).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub max_steps: Option<u32>,
    /// Optional maximum token sequence length (`--max-seq-len`).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub max_seq_len: Option<u32>,
    /// Optional gradient accumulation steps.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub grad_accum: Option<u32>,
    /// Optional deterministic dataset shuffle seed.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub shuffle_seed: Option<u64>,
    /// Optional number of leading samples to skip (resume/streaming cursor).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub skip_samples: Option<u64>,
    pub out: Option<String>,
    /// Optional prior LoRA adapter URL (`r2://...` or `https://...`) for SFT -> GRPO or
    /// Gen-N -> Gen-N+1 continuous GRPO chaining.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub init_adapter_url: Option<String>,
    pub extra_args: Vec<String>,
}

impl GrpoTrainConfig {
    #[inline]
    #[must_use]
    pub const fn with_max_seq_len(mut self, max_seq_len: u32) -> Self {
        self.max_seq_len = Some(max_seq_len);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_grad_accum(mut self, grad_accum: u32) -> Self {
        self.grad_accum = Some(grad_accum);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_shuffle_seed(mut self, seed: u64) -> Self {
        self.shuffle_seed = Some(seed);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_skip_samples(mut self, skip: u64) -> Self {
        self.skip_samples = Some(skip);
        self
    }
}

/// First-class `POST /v1/train/jobs` request payload (zero external deps, `#![forbid(unsafe_code)]`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrainJobSpec {
    pub name: String,
    pub mode: TrainMode,
    pub dataset_manifest_url: Option<String>,
    pub wt02: Option<Wt02TrainConfig>,
    pub ppo_cabi: Option<PpoCabiTrainConfig>,
    pub lora_sft: Option<LoraSftTrainConfig>,
    pub grpo: Option<GrpoTrainConfig>,
    pub artifact_paths: Vec<String>,
    pub gpu: TrainGpuPreference,
    pub timeout_secs: u64,
}

impl TrainJobSpec {
    /// Same as [`Self::wt02_default`] with an optional stream filter: `None` trains on every
    /// stream (`"stream":null`, `v0.9.6`).
    #[must_use]
    pub fn wt02_for_stream(project: impl Into<String>, stream: Option<u16>) -> Self {
        Self::wt02_default(project, stream.unwrap_or(WT02_ALL_STREAMS))
    }

    /// Build a zero-boilerplate `mode: "wt02"` training spec for `project` & `stream`
    /// ([`WT02_ALL_STREAMS`] disables the stream filter).
    #[must_use]
    pub fn wt02_default(project: impl Into<String>, stream: u16) -> Self {
        let project = project.into();
        let wt02 = Wt02TrainConfig {
            datasets_dir: Some(format!("/datasets/{project}")),
            stream,
            ..Wt02TrainConfig::default()
        };
        Self {
            name: project.clone(),
            mode: TrainMode::Wt02,
            dataset_manifest_url: Some(format!("r2://{project}/manifest.json")),
            wt02: Some(wt02),
            ppo_cabi: None,
            lora_sft: None,
            grpo: None,
            artifact_paths: vec!["candidate.wrl6".to_string(), "eval.json".to_string()],
            gpu: TrainGpuPreference::default(),
            timeout_secs: 1800,
        }
    }

    /// Build a `mode: "ppo-cabi"` training spec.
    #[must_use]
    pub fn ppo_cabi(name: impl Into<String>, cfg: PpoCabiTrainConfig) -> Self {
        let out = cfg
            .out
            .clone()
            .unwrap_or_else(|| "candidate.wrl6".to_string());
        let mut artifact_paths = vec![out];
        if let Some(ref eval_out) = cfg.eval_out {
            if !artifact_paths.contains(eval_out) {
                artifact_paths.push(eval_out.clone());
            }
        }
        Self {
            name: name.into(),
            mode: TrainMode::PpoCabi,
            dataset_manifest_url: None,
            wt02: None,
            ppo_cabi: Some(cfg),
            lora_sft: None,
            grpo: None,
            artifact_paths,
            gpu: TrainGpuPreference::default(),
            timeout_secs: 1800,
        }
    }

    /// Build a `mode: "lora-sft"` training spec (e.g. `Qwen/Qwen3.5-0.8B`).
    #[must_use]
    pub fn lora_sft(
        name: impl Into<String>,
        dataset_manifest_url: impl Into<String>,
        cfg: LoraSftTrainConfig,
    ) -> Self {
        let out = cfg
            .out
            .clone()
            .unwrap_or_else(|| "adapter_model.safetensors".to_string());
        Self {
            name: name.into(),
            mode: TrainMode::LoraSft,
            dataset_manifest_url: Some(dataset_manifest_url.into()),
            wt02: None,
            ppo_cabi: None,
            lora_sft: Some(cfg),
            grpo: None,
            artifact_paths: vec![out],
            gpu: TrainGpuPreference {
                backend: "any".to_string(),
                min_vram_gb: 4,
            },
            timeout_secs: 3600,
        }
    }

    /// Build a `mode: "grpo"` RLVR training spec (e.g. `Qwen/Qwen3.5-0.8B`).
    #[must_use]
    pub fn grpo(
        name: impl Into<String>,
        dataset_manifest_url: impl Into<String>,
        cfg: GrpoTrainConfig,
    ) -> Self {
        let out = cfg
            .out
            .clone()
            .unwrap_or_else(|| "adapter_model.safetensors".to_string());
        Self {
            name: name.into(),
            mode: TrainMode::Grpo,
            dataset_manifest_url: Some(dataset_manifest_url.into()),
            wt02: None,
            ppo_cabi: None,
            lora_sft: None,
            grpo: Some(cfg),
            artifact_paths: vec![out],
            gpu: TrainGpuPreference {
                backend: "any".to_string(),
                min_vram_gb: 8,
            },
            timeout_secs: 3600,
        }
    }

    /// Translate an [`AutoRetrainConfig`] (such as `AutoRetrainConfig::wt02_default`) into a
    /// first-class [`TrainJobSpec`] for `POST /v1/train/jobs`.
    ///
    /// Parses standard `train-wt02` CLI flags (`--stream`, `--hidden`, `--layers`, `--epochs`,
    /// `--lr`, `--batch-size`, `--loops`, `--continuous-head`, `--out`, `--eval-out`,
    /// `--datasets-dir`) directly into [`Wt02TrainConfig`], preserving any additional flags in
    /// `extra_args`.
    #[must_use]
    pub fn from_retrain_config(
        cfg: &AutoRetrainConfig,
        manifest_url: String,
        artifact_name: &str,
        timeout_secs: u64,
    ) -> Self {
        let mut wt02 = Wt02TrainConfig {
            datasets_dir: Some(format!("/datasets/{}", cfg.vertical_id)),
            out: artifact_name.to_string(),
            ..Wt02TrainConfig::default()
        };
        let tokens: Vec<&str> = cfg.train_cmd.split_whitespace().collect();
        let mut idx = 0usize;
        // Skip leading binary/subcommand tokens (`watt-puffer train-wt02` / `watt-train train-wt02`)
        while idx < tokens.len() && !tokens[idx].starts_with('-') {
            idx += 1;
        }
        while idx < tokens.len() {
            let tok = tokens[idx];
            let next = tokens.get(idx + 1).copied();
            match (tok, next) {
                ("--datasets-dir" | "--datasets" | "--data-dir", Some(v)) => {
                    wt02.datasets_dir = Some(v.to_string());
                    idx += 2;
                }
                ("--stream" | "--stream-id", Some(v)) => {
                    if matches!(v, "all" | "none" | "*") {
                        wt02.stream = WT02_ALL_STREAMS;
                    } else if let Ok(n) = v.parse() {
                        wt02.stream = n;
                    }
                    idx += 2;
                }
                ("--hidden", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.hidden = n;
                    }
                    idx += 2;
                }
                ("--layers" | "--num-layers", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.layers = n;
                    }
                    idx += 2;
                }
                ("--epochs", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.epochs = n;
                    }
                    idx += 2;
                }
                ("--lr", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.lr = n;
                    }
                    idx += 2;
                }
                ("--batch-size", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.batch_size = n;
                    }
                    idx += 2;
                }
                ("--loops", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.loops = n;
                    }
                    idx += 2;
                }
                ("--obs-dim", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.obs_dim = Some(n);
                    }
                    idx += 2;
                }
                ("--act-dim", Some(v)) => {
                    wt02.act_dim = Some(v.to_string());
                    idx += 2;
                }
                ("--head-names", Some(v)) => {
                    wt02.head_names = Some(v.to_string());
                    idx += 2;
                }
                ("--head-weights", Some(v)) => {
                    wt02.head_weights = Some(v.to_string());
                    idx += 2;
                }
                ("--schema-hash", Some(v)) => {
                    wt02.schema_hash = Some(v.to_string());
                    idx += 2;
                }
                ("--weight-decay", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.weight_decay = Some(n);
                    }
                    idx += 2;
                }
                ("--anneal-lr", _) => {
                    wt02.anneal_lr = true;
                    idx += 1;
                }
                ("--huber-delta", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.huber_delta = Some(n);
                    }
                    idx += 2;
                }
                ("--arch", Some(v)) => {
                    wt02.arch = Some(v.to_string());
                    idx += 2;
                }
                ("--deltanet-heads", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.deltanet_heads = Some(n);
                    }
                    idx += 2;
                }
                ("--group-by-tenant", _) => {
                    wt02.group_by_tenant = Some(true);
                    idx += 1;
                }
                ("--pos-weight", Some(v)) => {
                    let parsed: Vec<f32> = v
                        .split(',')
                        .filter_map(|s| s.trim().parse::<f32>().ok())
                        .collect();
                    if !parsed.is_empty() {
                        wt02.pos_weight = Some(parsed);
                    }
                    idx += 2;
                }
                ("--moe-experts", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.moe_experts = Some(n);
                    }
                    idx += 2;
                }
                ("--moe-top-k", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.moe_top_k = Some(n);
                    }
                    idx += 2;
                }
                ("--attn-every", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.attn_every = Some(n);
                    }
                    idx += 2;
                }
                ("--attn-window", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.attn_window = Some(n);
                    }
                    idx += 2;
                }
                ("--moe-shared-expert", _) => {
                    wt02.moe_shared_expert = Some(true);
                    idx += 1;
                }
                ("--loop-start", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.loop_start = Some(n);
                    }
                    idx += 2;
                }
                ("--loop-end", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.loop_end = Some(n);
                    }
                    idx += 2;
                }
                ("--short-conv-k", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.short_conv_k = Some(n);
                    }
                    idx += 2;
                }
                ("--ple-vocab", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.ple_vocab = Some(n);
                    }
                    idx += 2;
                }
                ("--ple-dim", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.ple_dim = Some(n);
                    }
                    idx += 2;
                }
                ("--mm-patch-dim", Some(v)) => {
                    if let Ok(n) = v.parse() {
                        wt02.mm_patch_dim = Some(n);
                    }
                    idx += 2;
                }
                ("--continuous-head", Some(v)) if !v.starts_with('-') => {
                    wt02.continuous_head = ContinuousHeadSpec::Csv(v.to_string());
                    idx += 2;
                }
                ("--continuous-head", _) => {
                    wt02.continuous_head = ContinuousHeadSpec::All;
                    idx += 1;
                }
                ("--init-from", Some(v)) => {
                    wt02.init_from = Some(v.to_string());
                    idx += 2;
                }
                ("--out", Some(v)) => {
                    wt02.out = v.to_string();
                    idx += 2;
                }
                ("--eval-out", Some(v)) => {
                    wt02.eval_out = Some(v.to_string());
                    idx += 2;
                }
                _ => {
                    wt02.extra_args.push(tok.to_string());
                    idx += 1;
                }
            }
        }
        let mut artifact_paths = vec![wt02.out.clone()];
        if let Some(ref eval_out) = wt02.eval_out {
            if !artifact_paths.contains(eval_out) {
                artifact_paths.push(eval_out.clone());
            }
        }
        Self {
            name: cfg.vertical_id.clone(),
            mode: TrainMode::Wt02,
            dataset_manifest_url: Some(manifest_url),
            wt02: Some(wt02),
            ppo_cabi: None,
            lora_sft: None,
            grpo: None,
            artifact_paths,
            gpu: TrainGpuPreference::default(),
            timeout_secs,
        }
    }

    /// Zero-dependency JSON serialization matching `watt-mc`'s `POST /v1/train/jobs` schema 1:1.
    #[must_use]
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("{\"name\":\"");
        push_json_esc(&mut out, &self.name);
        out.push_str("\",\"mode\":\"");
        out.push_str(self.mode.as_str());
        out.push_str("\",\"dataset_manifest_url\":");
        push_opt_str(&mut out, self.dataset_manifest_url.as_deref());

        out.push_str(",\"wt02\":");
        match &self.wt02 {
            None => out.push_str("null"),
            Some(w) => {
                out.push_str("{\"datasets_dir\":");
                push_opt_str(&mut out, w.datasets_dir.as_deref());
                out.push_str(",\"stream\":");
                if w.stream == WT02_ALL_STREAMS {
                    out.push_str("null");
                } else {
                    let _ = write!(out, "{}", w.stream);
                }
                let _ = write!(
                    out,
                    ",\"hidden\":{},\"layers\":{},\"epochs\":{},\"lr\":{},\"batch_size\":{},\"loops\":{},\"continuous_head\":",
                    w.hidden,
                    w.layers,
                    w.epochs,
                    if w.lr.is_finite() { w.lr } else { 3e-4 },
                    w.batch_size,
                    w.loops.clamp(1, 4),
                );
                match &w.continuous_head {
                    ContinuousHeadSpec::None => out.push_str("false"),
                    ContinuousHeadSpec::All => out.push_str("true"),
                    ContinuousHeadSpec::Csv(csv) => {
                        out.push('"');
                        push_json_esc(&mut out, csv);
                        out.push('"');
                    }
                }
                if let Some(obs_dim) = w.obs_dim {
                    let _ = write!(out, ",\"obs_dim\":{obs_dim}");
                }
                if let Some(ref act_dim) = w.act_dim {
                    out.push_str(",\"act_dim\":\"");
                    push_json_esc(&mut out, act_dim);
                    out.push('"');
                }
                if let Some(ref head_names) = w.head_names {
                    out.push_str(",\"head_names\":\"");
                    push_json_esc(&mut out, head_names);
                    out.push('"');
                }
                if let Some(ref head_weights) = w.head_weights {
                    out.push_str(",\"head_weights\":\"");
                    push_json_esc(&mut out, head_weights);
                    out.push('"');
                }
                if let Some(ref schema_hash) = w.schema_hash {
                    out.push_str(",\"schema_hash\":\"");
                    push_json_esc(&mut out, schema_hash);
                    out.push('"');
                }
                if let Some(wd) = w.weight_decay {
                    if wd.is_finite() {
                        let _ = write!(out, ",\"weight_decay\":{wd}");
                    }
                }
                if w.anneal_lr {
                    out.push_str(",\"anneal_lr\":true");
                }
                if let Some(hd) = w.huber_delta {
                    if hd.is_finite() {
                        let _ = write!(out, ",\"huber_delta\":{hd}");
                    }
                }
                if let Some(ref arch) = w.arch {
                    out.push_str(",\"arch\":\"");
                    push_json_esc(&mut out, arch);
                    out.push('"');
                }
                if let Some(heads) = w.deltanet_heads {
                    let _ = write!(out, ",\"deltanet_heads\":{heads}");
                }
                if let Some(gbt) = w.group_by_tenant {
                    let _ = write!(out, ",\"group_by_tenant\":{gbt}");
                }
                if let Some(ref pw) = w.pos_weight {
                    out.push_str(",\"pos_weight\":[");
                    for (i, &val) in pw.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        let _ = write!(out, "{}", if val.is_finite() { val } else { 1.0 });
                    }
                    out.push(']');
                }
                if let Some(me) = w.moe_experts.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"moe_experts\":{me}");
                }
                if let Some(mk) = w.moe_top_k.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"moe_top_k\":{mk}");
                }
                if let Some(ae) = w.attn_every.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"attn_every\":{ae}");
                }
                if let Some(aw) = w.attn_window.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"attn_window\":{aw}");
                }
                if let Some(mse) = w.moe_shared_expert {
                    let _ = write!(out, ",\"moe_shared_expert\":{mse}");
                }
                if let Some(ls) = w.loop_start {
                    let _ = write!(out, ",\"loop_start\":{ls}");
                }
                if let Some(le) = w.loop_end {
                    let _ = write!(out, ",\"loop_end\":{le}");
                }
                if let Some(ck) = w.short_conv_k.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"short_conv_k\":{ck}");
                }
                if let Some(pv) = w.ple_vocab.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"ple_vocab\":{pv}");
                }
                if let Some(pd) = w.ple_dim.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"ple_dim\":{pd}");
                }
                if let Some(md) = w.mm_patch_dim.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"mm_patch_dim\":{md}");
                }
                out.push_str(",\"init_from\":");
                push_opt_str(&mut out, w.init_from.as_deref());
                out.push_str(",\"out\":\"");
                push_json_esc(&mut out, &w.out);
                out.push_str("\",\"eval_out\":");
                push_opt_str(&mut out, w.eval_out.as_deref());
                out.push_str(",\"extra_args\":");
                push_str_array(&mut out, &w.extra_args);
                out.push('}');
            }
        }

        out.push_str(",\"ppo_cabi\":");
        match &self.ppo_cabi {
            None => out.push_str("null"),
            Some(p) => {
                out.push_str("{\"lib\":\"");
                push_json_esc(&mut out, &p.lib);
                out.push_str("\",\"prefix\":\"");
                push_json_esc(&mut out, &p.prefix);
                out.push_str("\",\"rounds\":");
                push_opt_u32(&mut out, p.rounds);
                out.push_str(",\"steps_per_round\":");
                push_opt_u32(&mut out, p.steps_per_round);
                out.push_str(",\"loops\":");
                match p.loops {
                    Some(v) => {
                        let _ = write!(out, "{}", v.clamp(1, 4));
                    }
                    None => out.push_str("null"),
                }
                out.push_str(",\"hidden\":");
                push_opt_u32(&mut out, p.hidden);
                out.push_str(",\"layers\":");
                push_opt_u32(&mut out, p.layers);
                out.push_str(",\"lr\":");
                push_opt_f32(&mut out, p.lr);
                out.push_str(",\"num_envs\":");
                push_opt_u32(&mut out, p.num_envs);
                out.push_str(",\"horizon\":");
                push_opt_u32(&mut out, p.horizon);
                if let Some(kl) = p.kl_coef {
                    if kl.is_finite() {
                        let _ = write!(out, ",\"kl_coef\":{kl}");
                    }
                }
                if let Some(ref init_from) = p.init_from {
                    out.push_str(",\"init_from\":\"");
                    push_json_esc(&mut out, init_from);
                    out.push('"');
                }
                if p.anneal_lr {
                    out.push_str(",\"anneal_lr\":true");
                }
                if p.anneal_ent_coef {
                    out.push_str(",\"anneal_ent_coef\":true");
                }
                if p.symlog_critic {
                    out.push_str(",\"symlog_critic\":true");
                }
                if let Some(ref spec) = p.act_spec {
                    out.push_str(",\"act_spec\":\"");
                    push_json_esc(&mut out, spec);
                    out.push('"');
                }
                if let Some(ref arch) = p.arch {
                    out.push_str(",\"arch\":\"");
                    push_json_esc(&mut out, arch);
                    out.push('"');
                }
                if let Some(heads) = p.deltanet_heads {
                    let _ = write!(out, ",\"deltanet_heads\":{heads}");
                }
                if let Some(me) = p.moe_experts.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"moe_experts\":{me}");
                }
                if let Some(mk) = p.moe_top_k.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"moe_top_k\":{mk}");
                }
                if let Some(ae) = p.attn_every.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"attn_every\":{ae}");
                }
                if let Some(aw) = p.attn_window.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"attn_window\":{aw}");
                }
                if let Some(mse) = p.moe_shared_expert {
                    let _ = write!(out, ",\"moe_shared_expert\":{mse}");
                }
                if let Some(ls) = p.loop_start {
                    let _ = write!(out, ",\"loop_start\":{ls}");
                }
                if let Some(le) = p.loop_end {
                    let _ = write!(out, ",\"loop_end\":{le}");
                }
                if let Some(ck) = p.short_conv_k.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"short_conv_k\":{ck}");
                }
                if let Some(pv) = p.ple_vocab.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"ple_vocab\":{pv}");
                }
                if let Some(pd) = p.ple_dim.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"ple_dim\":{pd}");
                }
                if let Some(md) = p.mm_patch_dim.filter(|&v| v > 0) {
                    let _ = write!(out, ",\"mm_patch_dim\":{md}");
                }
                if let Some(cw) = p.critic_warmup_updates {
                    let _ = write!(out, ",\"critic_warmup_updates\":{cw}");
                }
                if let Some(ref sig) = p.lib_sig {
                    out.push_str(",\"lib_sig\":\"");
                    push_json_esc(&mut out, sig);
                    out.push('"');
                }
                if let Some(ref pk) = p.lib_pubkey {
                    out.push_str(",\"lib_pubkey\":\"");
                    push_json_esc(&mut out, pk);
                    out.push('"');
                }
                out.push_str(",\"out\":");
                push_opt_str(&mut out, p.out.as_deref());
                out.push_str(",\"eval_out\":");
                push_opt_str(&mut out, p.eval_out.as_deref());
                out.push_str(",\"extra_args\":");
                push_str_array(&mut out, &p.extra_args);
                out.push('}');
            }
        }

        out.push_str(",\"lora_sft\":");
        match &self.lora_sft {
            None => out.push_str("null"),
            Some(l) => {
                out.push_str("{\"base_model\":\"");
                push_json_esc(&mut out, &l.base_model);
                out.push_str("\",\"rank\":");
                match l.rank {
                    Some(v) => {
                        let _ = write!(out, "{v}");
                    }
                    None => out.push_str("null"),
                }
                out.push_str(",\"alpha\":");
                push_opt_f32(&mut out, l.alpha);
                out.push_str(",\"epochs\":");
                push_opt_u32(&mut out, l.epochs);
                out.push_str(",\"lr\":");
                push_opt_f32(&mut out, l.lr);
                if let Some(steps) = l.max_steps {
                    let _ = write!(out, ",\"max_steps\":{steps}");
                }
                if let Some(seq) = l.max_seq_len {
                    let _ = write!(out, ",\"max_seq_len\":{seq}");
                }
                if let Some(ga) = l.grad_accum {
                    let _ = write!(out, ",\"grad_accum\":{ga}");
                }
                if let Some(seed) = l.shuffle_seed {
                    let _ = write!(out, ",\"shuffle_seed\":{seed}");
                }
                if let Some(skip) = l.skip_samples {
                    let _ = write!(out, ",\"skip_samples\":{skip}");
                }
                out.push_str(",\"out\":");
                push_opt_str(&mut out, l.out.as_deref());
                if let Some(ref init_url) = l.init_adapter_url {
                    out.push_str(",\"init_adapter_url\":\"");
                    push_json_esc(&mut out, init_url);
                    out.push('"');
                }
                out.push_str(",\"extra_args\":");
                push_str_array(&mut out, &l.extra_args);
                out.push('}');
            }
        }

        out.push_str(",\"grpo\":");
        match &self.grpo {
            None => out.push_str("null"),
            Some(g) => {
                out.push_str("{\"base_model\":\"");
                push_json_esc(&mut out, &g.base_model);
                out.push_str("\",\"rank\":");
                match g.rank {
                    Some(v) => {
                        let _ = write!(out, "{v}");
                    }
                    None => out.push_str("null"),
                }
                out.push_str(",\"alpha\":");
                push_opt_f32(&mut out, g.alpha);
                out.push_str(",\"epochs\":");
                push_opt_u32(&mut out, g.epochs);
                out.push_str(",\"lr\":");
                push_opt_f32(&mut out, g.lr);
                out.push_str(",\"group_size\":");
                push_opt_u32(&mut out, g.group_size);
                if let Some(steps) = g.max_steps {
                    let _ = write!(out, ",\"max_steps\":{steps}");
                }
                if let Some(seq) = g.max_seq_len {
                    let _ = write!(out, ",\"max_seq_len\":{seq}");
                }
                if let Some(ga) = g.grad_accum {
                    let _ = write!(out, ",\"grad_accum\":{ga}");
                }
                if let Some(seed) = g.shuffle_seed {
                    let _ = write!(out, ",\"shuffle_seed\":{seed}");
                }
                if let Some(skip) = g.skip_samples {
                    let _ = write!(out, ",\"skip_samples\":{skip}");
                }
                out.push_str(",\"out\":");
                push_opt_str(&mut out, g.out.as_deref());
                if let Some(ref init_url) = g.init_adapter_url {
                    out.push_str(",\"init_adapter_url\":\"");
                    push_json_esc(&mut out, init_url);
                    out.push('"');
                }
                out.push_str(",\"extra_args\":");
                push_str_array(&mut out, &g.extra_args);
                out.push('}');
            }
        }

        out.push_str(",\"artifact_paths\":");
        push_str_array(&mut out, &self.artifact_paths);
        out.push_str(",\"gpu\":{\"backend\":\"");
        push_json_esc(&mut out, &self.gpu.backend);
        let _ = write!(
            out,
            "\",\"min_vram_gb\":{}}},\"timeout_secs\":{}}}",
            self.gpu.min_vram_gb, self.timeout_secs
        );
        out
    }
}

fn push_json_esc(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn push_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => {
            out.push('"');
            push_json_esc(out, v);
            out.push('"');
        }
        None => out.push_str("null"),
    }
}

fn push_opt_u32(out: &mut String, v: Option<u32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_f32(out: &mut String, v: Option<f32>) {
    match v {
        Some(n) if n.is_finite() => {
            let _ = write!(out, "{n}");
        }
        _ => out.push_str("null"),
    }
}

fn push_str_array(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        push_json_esc(out, s);
        out.push('"');
    }
    out.push(']');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wt02_multihead_fields_serialize_and_stay_backward_compatible() {
        // Default single-head bool serialization stays backward-compatible (omits unset optional fields).
        let base = TrainJobSpec::wt02_default("asg-glass", 0);
        let base_json = base.to_json();
        assert!(base_json.contains("\"continuous_head\":false"));
        assert!(!base_json.contains("\"obs_dim\""));
        assert!(!base_json.contains("\"act_dim\""));
        assert!(!base_json.contains("\"head_names\""));
        assert!(!base_json.contains("\"head_weights\""));
        assert!(!base_json.contains("\"schema_hash\""));
        assert!(!base_json.contains("\"weight_decay\""));
        assert!(!base_json.contains("\"anneal_lr\""));
        assert!(!base_json.contains("\"huber_delta\""));
        assert!(!base_json.contains("\"arch\""));
        assert!(!base_json.contains("\"deltanet_heads\""));
        assert!(!base_json.contains("\"group_by_tenant\""));
        assert!(!base_json.contains("\"pos_weight\""));
        assert!(!base_json.contains("\"moe_experts\""));
        assert!(!base_json.contains("\"moe_top_k\""));
        assert!(!base_json.contains("\"attn_every\""));
        assert!(!base_json.contains("\"attn_window\""));

        // Multi-head joint train-wt02 fields via builders.
        let mut mh = TrainJobSpec::wt02_default("asg-glass", 0);
        mh.wt02 = Some(
            Wt02TrainConfig::default()
                .with_obs_dim(152)
                .with_act_dim("2,2,2,2")
                .with_head_names("intro,missed_call,alert,spam")
                .with_head_weights("1.0,1.2,1.5,1.0")
                .with_continuous_heads("0,0,1,0")
                .with_schema_hash_u64(0xdead_beef_cafe_1234)
                .with_weight_decay(0.01)
                .with_anneal_lr(true)
                .with_huber_delta(1.5)
                .with_arch("deltanet")
                .with_deltanet_heads(4)
                .with_group_by_tenant(true)
                .with_pos_weight(vec![2.5, 1.0])
                .with_moe_experts(4)
                .with_moe_top_k(2)
                .with_attn_every(4)
                .with_attn_window(64)
                .with_moe_shared_expert(true)
                .with_loop_range(1, 3)
                .with_short_conv_k(4)
                .with_ple(64, 16)
                .with_mm_patch_dim(32),
        );
        let mh_json = mh.to_json();
        assert!(mh_json.contains("\"obs_dim\":152"));
        assert!(mh_json.contains("\"act_dim\":\"2,2,2,2\""));
        assert!(mh_json.contains("\"head_names\":\"intro,missed_call,alert,spam\""));
        assert!(mh_json.contains("\"head_weights\":\"1.0,1.2,1.5,1.0\""));
        assert!(mh_json.contains("\"continuous_head\":\"0,0,1,0\""));
        assert!(mh_json.contains("\"schema_hash\":\"0xdeadbeefcafe1234\""));
        assert!(mh_json.contains("\"weight_decay\":0.01"));
        assert!(mh_json.contains("\"anneal_lr\":true"));
        assert!(mh_json.contains("\"huber_delta\":1.5"));
        assert!(mh_json.contains("\"arch\":\"deltanet\""));
        assert!(mh_json.contains("\"deltanet_heads\":4"));
        assert!(mh_json.contains("\"group_by_tenant\":true"));
        assert!(mh_json.contains("\"pos_weight\":[2.5,1]"));
        assert!(mh_json.contains("\"moe_experts\":4"));
        assert!(mh_json.contains("\"moe_top_k\":2"));
        assert!(mh_json.contains("\"attn_every\":4"));
        assert!(mh_json.contains("\"attn_window\":64"));
        assert!(mh_json.contains("\"moe_shared_expert\":true"));
        assert!(mh_json.contains("\"loop_start\":1"));
        assert!(mh_json.contains("\"loop_end\":3"));
        assert!(mh_json.contains("\"short_conv_k\":4"));
        assert!(mh_json.contains("\"ple_vocab\":64"));
        assert!(mh_json.contains("\"ple_dim\":16"));
        assert!(mh_json.contains("\"mm_patch_dim\":32"));

        // CLI flag translation via from_retrain_config.
        let mut retrain = AutoRetrainConfig::wt02_default("asg-glass", 0);
        retrain.train_cmd = "watt-train train-wt02 --obs-dim 152 --act-dim 2,2,2,2 --head-names intro,missed_call,alert,spam --head-weights 1.0,1.2,1.5,1.0 --continuous-head 0,0,1,0 --schema-hash 0x1234 --weight-decay 0.02 --anneal-lr --huber-delta 0.5 --arch deltanet --deltanet-heads 8 --group-by-tenant --pos-weight 3.0,1.5 --moe-experts 8 --moe-top-k 2 --attn-every 4 --attn-window 32 --moe-shared-expert --loop-start 1 --loop-end 3 --short-conv-k 3 --ple-vocab 32 --ple-dim 8 --mm-patch-dim 16".to_string();
        let spec = TrainJobSpec::from_retrain_config(
            &retrain,
            "r2://asg-glass/manifest.json".to_string(),
            "candidate.wrl6",
            1800,
        );
        let w = spec.wt02.as_ref().expect("wt02");
        assert_eq!(w.obs_dim, Some(152));
        assert_eq!(w.act_dim.as_deref(), Some("2,2,2,2"));
        assert_eq!(
            w.head_names.as_deref(),
            Some("intro,missed_call,alert,spam")
        );
        assert_eq!(w.head_weights.as_deref(), Some("1.0,1.2,1.5,1.0"));
        assert_eq!(
            w.continuous_head,
            ContinuousHeadSpec::Csv("0,0,1,0".to_string())
        );
        assert_eq!(w.schema_hash.as_deref(), Some("0x1234"));
        assert_eq!(w.weight_decay, Some(0.02));
        assert!(w.anneal_lr);
        assert_eq!(w.huber_delta, Some(0.5));
        assert_eq!(w.arch.as_deref(), Some("deltanet"));
        assert_eq!(w.deltanet_heads, Some(8));
        assert_eq!(w.group_by_tenant, Some(true));
        assert_eq!(w.pos_weight.as_deref(), Some(&[3.0f32, 1.5][..]));
        assert_eq!(w.moe_experts, Some(8));
        assert_eq!(w.moe_top_k, Some(2));
        assert_eq!(w.attn_every, Some(4));
        assert_eq!(w.attn_window, Some(32));
        assert_eq!(w.moe_shared_expert, Some(true));
        assert_eq!(w.loop_start, Some(1));
        assert_eq!(w.loop_end, Some(3));
        assert_eq!(w.short_conv_k, Some(3));
        assert_eq!(w.ple_vocab, Some(32));
        assert_eq!(w.ple_dim, Some(8));
        assert_eq!(w.mm_patch_dim, Some(16));
    }

    #[test]
    fn ppo_cabi_and_llm_typed_flags_serialize_cleanly() {
        let base_cfg = PpoCabiTrainConfig {
            lib: "libasg_sim.so".to_string(),
            prefix: "asg_sim".to_string(),
            ..PpoCabiTrainConfig::default()
        };
        let base_json = TrainJobSpec::ppo_cabi("asg-ppo", base_cfg.clone()).to_json();
        assert!(!base_json.contains("\"kl_coef\""));
        assert!(!base_json.contains("\"init_from\""));
        assert!(!base_json.contains("\"anneal_lr\""));
        assert!(!base_json.contains("\"arch\""));
        assert!(!base_json.contains("\"deltanet_heads\""));
        assert!(!base_json.contains("\"lib_sig\""));

        let anchored_cfg = base_cfg
            .with_kl_coef(0.05)
            .with_init_from("r2://asg-glass/champions/latest.wrl6")
            .with_anneal_lr(true)
            .with_anneal_ent_coef(true)
            .with_symlog_critic(true)
            .with_act_spec("d:4,c:1,c:1")
            .with_arch("deltanet")
            .with_deltanet_heads(4)
            .with_moe_experts(4)
            .with_moe_top_k(2)
            .with_attn_every(4)
            .with_attn_window(64)
            .with_critic_warmup_updates(8)
            .with_lib_signature("aabbcc", "ddeeff");
        let anchored_json = TrainJobSpec::ppo_cabi("asg-ppo", anchored_cfg).to_json();
        assert!(anchored_json.contains("\"kl_coef\":0.05"));
        assert!(anchored_json.contains("\"init_from\":\"r2://asg-glass/champions/latest.wrl6\""));
        assert!(anchored_json.contains("\"anneal_lr\":true"));
        assert!(anchored_json.contains("\"anneal_ent_coef\":true"));
        assert!(anchored_json.contains("\"symlog_critic\":true"));
        assert!(anchored_json.contains("\"act_spec\":\"d:4,c:1,c:1\""));
        assert!(anchored_json.contains("\"arch\":\"deltanet\""));
        assert!(anchored_json.contains("\"deltanet_heads\":4"));
        assert!(anchored_json.contains("\"moe_experts\":4"));
        assert!(anchored_json.contains("\"moe_top_k\":2"));
        assert!(anchored_json.contains("\"attn_every\":4"));
        assert!(anchored_json.contains("\"attn_window\":64"));
        assert!(anchored_json.contains("\"critic_warmup_updates\":8"));
        assert!(anchored_json.contains("\"lib_sig\":\"ddeeff\""));
        assert!(anchored_json.contains("\"lib_pubkey\":\"aabbcc\""));

        let lora = LoraSftTrainConfig {
            base_model: "Qwen/Qwen3.5-0.8B".to_string(),
            ..LoraSftTrainConfig::default()
        }
        .with_max_seq_len(4096)
        .with_grad_accum(4)
        .with_shuffle_seed(42)
        .with_skip_samples(1000);
        let lora_json =
            TrainJobSpec::lora_sft("rust-evolve", "r2://re/manifest.json", lora).to_json();
        assert!(lora_json.contains("\"max_seq_len\":4096"));
        assert!(lora_json.contains("\"grad_accum\":4"));
        assert!(lora_json.contains("\"shuffle_seed\":42"));
        assert!(lora_json.contains("\"skip_samples\":1000"));

        let grpo = GrpoTrainConfig {
            base_model: "Qwen/Qwen3.5-0.8B".to_string(),
            ..GrpoTrainConfig::default()
        }
        .with_max_seq_len(2048)
        .with_grad_accum(8)
        .with_shuffle_seed(77)
        .with_skip_samples(250);
        let grpo_json =
            TrainJobSpec::grpo("rust-evolve-grpo", "r2://re/manifest.json", grpo).to_json();
        assert!(grpo_json.contains("\"max_seq_len\":2048"));
        assert!(grpo_json.contains("\"grad_accum\":8"));
        assert!(grpo_json.contains("\"shuffle_seed\":77"));
        assert!(grpo_json.contains("\"skip_samples\":250"));
    }
}
