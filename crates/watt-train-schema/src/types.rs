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
    /// Optional OS constraint for the placer (`"linux"`, `"macos"`; `None` = any).
    #[cfg_attr(feature = "serde", serde(default))]
    pub os: Option<String>,
}

impl Default for TrainGpuPreference {
    #[inline]
    fn default() -> Self {
        Self {
            backend: "any".to_string(),
            min_vram_gb: 1,
            os: None,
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

/// Sentinel stream id for [`TrainJobSpec::wt02_default`] meaning "no stream filter: train on
/// every stream". [`Wt02TrainConfig::stream`] stores this as `None`.
pub const WT02_ALL_STREAMS: u16 = u16::MAX;

/// Typed config for `mode: "wt02"` (`watt-train train-wt02`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Wt02TrainConfig {
    /// Optional dataset directory (auto-derived from `r2://<project>/manifest.json` if `None`).
    pub datasets_dir: Option<String>,
    /// Stream filter (`None` = train on every stream; omitted from JSON and CLI).
    pub stream: Option<u16>,
    /// Hidden width (`None` = `watt-train` default).
    pub hidden: Option<u32>,
    /// Layer count (`None` = `watt-train` default).
    pub layers: Option<u32>,
    /// Epochs (`None` = `watt-train` default).
    pub epochs: Option<u32>,
    /// Learning rate (`None` = `watt-train` default).
    pub lr: Option<f32>,
    /// Batch size (`None` = `watt-train` default).
    pub batch_size: Option<u32>,
    /// Looped recurrent depth (`1..=4`; `None` = `watt-train` default).
    pub loops: Option<u8>,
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
    /// Truncated-BPTT window length (`--seq-len`; `None` = trainer default).
    #[cfg_attr(feature = "serde", serde(default))]
    pub seq_len: Option<u32>,
    /// Carry recurrent state across windows of one entity (`--stateful`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub stateful: bool,
    /// Per-day exponential recency weight on samples (`--recency-decay`, `0` = off).
    #[cfg_attr(feature = "serde", serde(default))]
    pub recency_decay: Option<f32>,
    /// Quantile levels for distributional heads as CSV (`--quantiles`, e.g. `"0.1,0.5,0.9"`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub quantiles: Option<String>,
    /// Self-supervised next-observation auxiliary loss weight (`--ssl-weight`, `0` = off).
    #[cfg_attr(feature = "serde", serde(default))]
    pub ssl_weight: Option<f32>,
    /// Universal event-token input (Bitter-Lesson pilot, `v0.10.0`; not yet in watt-train).
    #[cfg_attr(feature = "serde", serde(default))]
    pub event_tokens: bool,
    /// Entity vocabulary for event tokens (`None` = derived from distinct tenants).
    #[cfg_attr(feature = "serde", serde(default))]
    pub event_v_ent: Option<u32>,
    /// Include the entity term in event tokens (`--event-entity`; default off: depth-1
    /// tenants such as conversations memorize).
    #[cfg_attr(feature = "serde", serde(default))]
    pub event_entity: Option<bool>,
    /// Self-supervised next-event pretraining as the main loss.
    #[cfg_attr(feature = "serde", serde(default))]
    pub ssl_next_event: bool,
    /// Learned per-loss weighting (`"uncertainty"`) instead of hand head weights.
    #[cfg_attr(feature = "serde", serde(default))]
    pub loss_weighting: Option<String>,
    /// Learned halting (`"pondernet"`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub halting: Option<String>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub halt_max_steps: Option<u8>,
    /// PonderNet KL weight toward the geometric prior (compute penalty).
    #[cfg_attr(feature = "serde", serde(default))]
    pub halt_beta: Option<f32>,
    /// Train a value-of-deliberation head.
    #[cfg_attr(feature = "serde", serde(default))]
    pub vod_head: bool,
    /// Per-step CPU latency budget in microseconds for `arch: "auto"` (derived backbone).
    #[cfg_attr(feature = "serde", serde(default))]
    pub latency_budget_us: Option<u32>,
    /// Validate on exactly the records with `ts_ms >= val_from_ms` (set by the Dataset
    /// builder; `None` = `watt-train`'s newest-fraction rule).
    #[cfg_attr(feature = "serde", serde(default))]
    pub val_from_ms: Option<i64>,
    /// The project spec (`r2://.../spec-<version>.json`): labels come from its outcomes
    /// (`outcome::evaluate`), heads and losses from their value types. Staged to a local file
    /// by the job runner.
    #[cfg_attr(feature = "serde", serde(default))]
    pub spec: Option<String>,
    /// Teacher checkpoint (`r2://...`) to distill this (latency-bound) student from.
    #[cfg_attr(feature = "serde", serde(default))]
    pub distill_from: Option<String>,
    /// Teacher share of the soft targets (`None` = watt-train's 0.5).
    #[cfg_attr(feature = "serde", serde(default))]
    pub distill_alpha: Option<f32>,
    /// Softmax temperature of the teacher's targets (`None` = 1).
    #[cfg_attr(feature = "serde", serde(default))]
    pub distill_temp: Option<f32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub init_from: Option<String>,
    /// Model artifact path (`None` = `candidate.wrl6`).
    pub out: Option<String>,
    pub eval_out: Option<String>,
    pub extra_args: Vec<String>,
    /// Packed sweep (`--candidates`): train each candidate (this config with its overrides
    /// applied) over the same loaded shards. Empty = an ordinary single-model job (omitted).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Vec::is_empty")
    )]
    pub candidates: Vec<Wt02Overrides>,
}

crate::field::wire_object! {
    /// One candidate of a packed job ([`Wt02TrainConfig::candidates`]): the job's config with
    /// these knobs replaced. Absent = the job's value; `0`, `""` or `false` clears it (the
    /// `watt-train` default, or off).
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    pub struct Wt02Overrides ("wt02.candidates") {
        /// Unique in the job, `[A-Za-z0-9_-]{1,64}`. Names the candidate's artifacts
        /// (`candidate-<name>.wrl6`, `eval-<name>.json`) and its ledger rows (`<job>#<name>`).
        name: String,
        arch: Option<String>,
        hidden: Option<u32>,
        layers: Option<u32>,
        lr: Option<f32>,
        batch_size: Option<u32>,
        epochs: Option<u32>,
        loops: Option<u8>,
        moe_experts: Option<u32>,
        moe_top_k: Option<u32>,
        attn_every: Option<u32>,
        attn_window: Option<u32>,
        seq_len: Option<u32>,
        event_tokens: Option<bool>,
        deltanet_heads: Option<u32>,
        halting: Option<String>,
        vod_head: Option<bool>,
        distill_from: Option<String>,
        latency_budget_us: Option<u32>,
    }
}

/// A per-candidate knob: how an override value sets the config field and how a config value
/// becomes an override (`0`/`""` = unset).
trait Knob {
    type Wire;
    fn set(&mut self, w: &Self::Wire);
    fn wire(&self) -> Self::Wire;
}

macro_rules! num_knob {
    ($($t:ty = $zero:expr),*) => {$(
        impl Knob for Option<$t> {
            type Wire = $t;
            fn set(&mut self, w: &$t) {
                *self = (*w != $zero).then_some(*w);
            }
            fn wire(&self) -> $t {
                self.unwrap_or($zero)
            }
        }
    )*};
}

num_knob!(u8 = 0, u32 = 0, f32 = 0.0);

impl Knob for Option<String> {
    type Wire = String;
    fn set(&mut self, w: &String) {
        *self = (!w.is_empty()).then(|| w.clone());
    }
    fn wire(&self) -> String {
        self.clone().unwrap_or_default()
    }
}

impl Knob for bool {
    type Wire = bool;
    fn set(&mut self, w: &bool) {
        *self = *w;
    }
    fn wire(&self) -> bool {
        *self
    }
}

macro_rules! knobs {
    ($($f:ident),*) => {
        impl Wt02Overrides {
            /// No knob overridden: the candidate trains the job's own config.
            #[must_use]
            pub const fn is_base(&self) -> bool {
                $(self.$f.is_none())&&*
            }

            /// Replace `c`'s overridden knobs.
            pub fn apply(&self, c: &mut Wt02TrainConfig) {
                $(if let Some(w) = &self.$f {
                    Knob::set(&mut c.$f, w);
                })*
            }

            /// The overrides that turn `base` into `cand` (knobs only).
            #[must_use]
            pub fn diff(name: &str, base: &Wt02TrainConfig, cand: &Wt02TrainConfig) -> Self {
                Self {
                    name: name.to_string(),
                    $($f: (base.$f != cand.$f).then(|| Knob::wire(&cand.$f)),)*
                }
            }
        }
    };
}

knobs!(
    arch,
    hidden,
    layers,
    lr,
    batch_size,
    epochs,
    loops,
    moe_experts,
    moe_top_k,
    attn_every,
    attn_window,
    seq_len,
    event_tokens,
    deltanet_heads,
    halting,
    vod_head,
    distill_from,
    latency_budget_us
);

impl Default for Wt02TrainConfig {
    fn default() -> Self {
        Self {
            datasets_dir: None,
            stream: Some(1),
            hidden: Some(64),
            layers: Some(2),
            epochs: Some(12),
            lr: Some(3e-4),
            batch_size: Some(256),
            loops: Some(1),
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
            seq_len: None,
            stateful: false,
            recency_decay: None,
            quantiles: None,
            ssl_weight: None,
            event_tokens: false,
            event_v_ent: None,
            event_entity: None,
            ssl_next_event: false,
            loss_weighting: None,
            halting: None,
            halt_max_steps: None,
            halt_beta: None,
            vod_head: false,
            latency_budget_us: None,
            val_from_ms: None,
            spec: None,
            distill_from: None,
            distill_alpha: None,
            distill_temp: None,
            init_from: None,
            out: Some("candidate.wrl6".to_string()),
            eval_out: Some("eval.json".to_string()),
            extra_args: Vec::new(),
            candidates: Vec::new(),
        }
    }
}

impl Wt02TrainConfig {
    /// Train on every stream (`"stream":null`, `v0.9.6`).
    #[must_use]
    pub const fn with_all_streams(mut self) -> Self {
        self.stream = None;
        self
    }

    /// Set an optional stream filter (`None` = every stream, `v0.9.6`).
    #[must_use]
    pub const fn with_stream(mut self, stream: Option<u16>) -> Self {
        self.stream = stream;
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
    /// Universal event-token input (Bitter-Lesson pilot, `v0.10.0`; not yet in watt-train).
    #[cfg_attr(feature = "serde", serde(default))]
    pub event_tokens: bool,
    /// Entity vocabulary for event tokens (`None` = derived from distinct tenants).
    #[cfg_attr(feature = "serde", serde(default))]
    pub event_v_ent: Option<u32>,
    /// Self-supervised next-event pretraining as the main loss.
    #[cfg_attr(feature = "serde", serde(default))]
    pub ssl_next_event: bool,
    /// Learned per-loss weighting (`"uncertainty"`) instead of hand head weights.
    #[cfg_attr(feature = "serde", serde(default))]
    pub loss_weighting: Option<String>,
    /// Learned halting (`"pondernet"`).
    #[cfg_attr(feature = "serde", serde(default))]
    pub halting: Option<String>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub halt_max_steps: Option<u8>,
    /// PonderNet KL weight toward the geometric prior (compute penalty).
    #[cfg_attr(feature = "serde", serde(default))]
    pub halt_beta: Option<f32>,
    /// Train a value-of-deliberation head.
    #[cfg_attr(feature = "serde", serde(default))]
    pub vod_head: bool,
    /// Per-step CPU latency budget in microseconds for `arch: "auto"` (derived backbone).
    #[cfg_attr(feature = "serde", serde(default))]
    pub latency_budget_us: Option<u32>,
    /// Self-play opponent pool (R2 key of the pool JSONL).
    #[cfg_attr(feature = "serde", serde(default))]
    pub selfplay_pool: Option<String>,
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
    /// GPU placement (`None` = no GPU requirement: Mission Control adds no `--device`).
    pub gpu: Option<TrainGpuPreference>,
    pub timeout_secs: u64,
    /// The project's capability manifest; watt-client attaches it to every submission so
    /// Mission Control upserts the project's model and capabilities.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub capability_manifest: Option<crate::control::CapabilityManifest>,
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
            stream: if stream == WT02_ALL_STREAMS {
                None
            } else {
                Some(stream)
            },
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
            gpu: Some(TrainGpuPreference::default()),
            timeout_secs: 1800,
            capability_manifest: None,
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
            gpu: Some(TrainGpuPreference::default()),
            timeout_secs: 1800,
            capability_manifest: None,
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
            gpu: Some(TrainGpuPreference {
                backend: "any".to_string(),
                min_vram_gb: 4,
                os: None,
            }),
            timeout_secs: 3600,
            capability_manifest: None,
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
            gpu: Some(TrainGpuPreference {
                backend: "any".to_string(),
                min_vram_gb: 8,
                os: None,
            }),
            timeout_secs: 3600,
            capability_manifest: None,
        }
    }
}
