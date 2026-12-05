/// Native training workload mode dispatched by `watt-mc` to `watt-train`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrainMode {
    /// Supervised / offline RL training directly from `WT02` shards (`mode: "wt02"`).
    #[default]
    Wt02,
    /// Online PPO against a C-ABI `cdylib` environment (`mode: "ppo-cabi"`).
    PpoCabi,
}

impl TrainMode {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wt02 => "wt02",
            Self::PpoCabi => "ppo-cabi",
        }
    }
}

/// GPU backend preference for `watt-mc`'s first-class RL placer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainGpuPreference {
    /// `"any"`, `"metal"`, `"cuda"`, or `"vulkan"` (default `"any"`).
    pub backend: String,
    /// Minimum VRAM in GiB (default `1`).
    pub min_vram_gb: u8,
    /// Optional OS constraint for the placer (`"linux"`, `"macos"`; `None` = any).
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
    pub continuous_head: ContinuousHeadSpec,
    /// Optional explicit observation width (`obs_dim`).
    pub obs_dim: Option<u32>,
    /// Optional per-head action dimensions CSV (e.g. `"2,2,2,2"` for joint multi-head `train-wt02`).
    pub act_dim: Option<String>,
    /// Optional per-head names CSV (e.g. `"intro,missed_call,alert,spam"`).
    pub head_names: Option<String>,
    /// Optional per-head loss weights CSV (e.g. `"1.0,1.2,1.5,1.0"`).
    pub head_weights: Option<String>,
    /// Optional hex feature schema hash (e.g. `"0x..."`) embedded into the trained `WMD1` footer.
    pub schema_hash: Option<String>,
    /// Optional AdamW weight decay coefficient (`--weight-decay`).
    pub weight_decay: Option<f32>,
    /// Linearly / cosine anneal learning rate over training epochs (`--anneal-lr`).
    pub anneal_lr: bool,
    /// Optional Huber loss delta for continuous regression heads (`--huber-delta`).
    pub huber_delta: Option<f32>,
    /// Optional sequence backbone architecture (`--arch`, e.g. `"mingru"`, `"deltanet"`).
    pub arch: Option<String>,
    /// Optional DeltaNet attention head count (`--deltanet-heads`).
    pub deltanet_heads: Option<u32>,
    /// Group training sequences by `tenant_id` with per-tenant recurrent state resets (`--group-by-tenant`).
    pub group_by_tenant: Option<bool>,
    /// Optional positive-class loss weights for binary discrete heads (`--pos-weight`, per-head or scalar).
    pub pos_weight: Option<Vec<f32>>,
    /// Optional Sparse MoE FFN expert count (`--moe-experts`, `2..=16`).
    pub moe_experts: Option<u32>,
    /// Optional Sparse MoE FFN active top-K experts per token (`--moe-top-k`, `1..=moe_experts`).
    pub moe_top_k: Option<u32>,
    /// Optional 3:1 Hybrid Sliding-Window Attention stride (`--attn-every`, e.g. `4`).
    pub attn_every: Option<u32>,
    /// Optional Sliding-Window Attention KV window length (`--attn-window`, `1..=256`).
    pub attn_window: Option<u32>,
    /// Enable an always-on shared expert alongside routed Sparse MoE experts (`--moe-shared-expert`).
    pub moe_shared_expert: Option<bool>,
    /// Middle-only looped recurrence start layer inclusive (`--loop-start`).
    pub loop_start: Option<u32>,
    /// Middle-only looped recurrence end layer exclusive (`--loop-end`).
    pub loop_end: Option<u32>,
    /// Short Causal Conv1D kernel width (`--short-conv-k`, `2..=8`).
    pub short_conv_k: Option<u32>,
    /// Per-Layer Lookup Embedding vocabulary size (`--ple-vocab`).
    pub ple_vocab: Option<u32>,
    /// Per-Layer Lookup Embedding inner dimension (`--ple-dim`, default `16`).
    pub ple_dim: Option<u32>,
    /// Encoder-Free Tiny Multimodal hMLP input slice width (`--mm-patch-dim`).
    pub mm_patch_dim: Option<u32>,
    /// Truncated-BPTT window length (`--seq-len`; `None` = trainer default).
    pub seq_len: Option<u32>,
    /// Carry recurrent state across windows of one entity (`--stateful`).
    pub stateful: bool,
    /// Per-day exponential recency weight on samples (`--recency-decay`, `0` = off).
    pub recency_decay: Option<f32>,
    /// Quantile levels for distributional heads as CSV (`--quantiles`, e.g. `"0.1,0.5,0.9"`).
    pub quantiles: Option<String>,
    /// Self-supervised next-observation auxiliary loss weight (`--ssl-weight`, `0` = off).
    pub ssl_weight: Option<f32>,
    /// Universal event-token input (`--event-tokens`).
    pub event_tokens: bool,
    /// Include the entity term in event tokens (`--event-entity`; default off: depth-1
    /// tenants such as conversations memorize).
    pub event_entity: Option<bool>,
    /// Self-supervised next-event pretraining as the main loss.
    pub ssl_next_event: bool,
    /// Learned per-loss weighting (`"uncertainty"`) instead of hand head weights.
    pub loss_weighting: Option<String>,
    /// Per-step CPU latency budget in microseconds for `arch: "auto"` (derived backbone).
    pub latency_budget_us: Option<u32>,
    /// Validate on exactly the records with `ts_ms >= val_from_ms` (set by the Dataset
    /// builder; `None` = `watt-train`'s newest-fraction rule).
    pub val_from_ms: Option<i64>,
    /// The project spec (`r2://.../spec-<version>.json`): labels come from its outcomes
    /// (`outcome::evaluate`), heads and losses from their value types. Staged to a local file
    /// by the job runner.
    pub spec: Option<String>,
    /// Teacher checkpoint (`r2://...`) to distill this (latency-bound) student from.
    pub distill_from: Option<String>,
    /// Teacher share of the soft targets (`None` = watt-train's 0.5).
    pub distill_alpha: Option<f32>,
    /// Softmax temperature of the teacher's targets (`None` = 1).
    pub distill_temp: Option<f32>,
    /// Simulator training (`--sim`): supervised on the tape for every head, then PPO on the
    /// act heads against the spec's published cartridge (resolved by its `simulator` name).
    /// Opt-in: an unpublished cartridge fails the job; Meta's factored config act chooses it
    /// (`pick_sim`) and the lockbox decides.
    pub sim: Option<bool>,
    /// Train without the act teacher (`--no-act-teacher`): no imitation of the logged
    /// policy's `p_<choice>` fields ([`crate::score::TEACHER_ACT`]). A planner dimension
    /// (teacher on/off, `ConfigFeatures::act_teacher`), never a hand default: the lockbox
    /// decides. `false` (the trainer's default, teacher on) is omitted on the wire.
    pub no_act_teacher: bool,
    /// Optional incumbent `<champion.wrl6>` path/artifact for warm-start training.
    pub init_from: Option<String>,
    /// Model artifact path (`None` = `candidate.wrl6`).
    pub out: Option<String>,
    pub eval_out: Option<String>,
    pub extra_args: Vec<String>,
    /// Packed sweep (`--candidates`): train each candidate (this config with its overrides
    /// applied) over the same loaded shards. Empty = an ordinary single-model job (omitted).
    pub candidates: Vec<Wt02Overrides>,
}

crate::field::wire_object! {
    /// One candidate of a packed job ([`Wt02TrainConfig::candidates`]): the job's config with
    /// these knobs replaced. Absent = the job's value; `0`, `""` or `false` clears it (the
    /// `watt-train` default, or off).
    pub struct Wt02Overrides ("wt02.candidates") {
        /// Unique in the job, `[A-Za-z0-9_-]{1,64}`. Names the candidate's artifacts
        /// (`candidate-<name>.wrl6`, `eval-<name>.json` = its training summary,
        /// `job_eval-<name>.json` = its `JobEval`, `disagreements-<name>.json`) and its ledger
        /// rows (`<job>#<name>`).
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
        distill_from: Option<String>,
        latency_budget_us: Option<u32>,
        sim: Option<bool>,
        no_act_teacher: Option<bool>,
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

impl Knob for Option<bool> {
    type Wire = bool;
    fn set(&mut self, w: &bool) {
        *self = w.then_some(true);
    }
    fn wire(&self) -> bool {
        self.unwrap_or(false)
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
    distill_from,
    latency_budget_us,
    sim,
    no_act_teacher
);

impl Default for Wt02TrainConfig {
    fn default() -> Self {
        Self {
            stream: Some(1),
            hidden: Some(64),
            layers: Some(2),
            epochs: Some(12),
            lr: Some(3e-4),
            batch_size: Some(256),
            loops: Some(1),
            out: Some("candidate.wrl6".to_string()),
            eval_out: Some("eval.json".to_string()),
            ..Self::empty()
        }
    }
}

/// Typed config for `mode: "ppo-cabi"`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PpoCabiTrainConfig {
    pub lib: String,
    pub prefix: String,
    pub rounds: Option<u32>,
    pub steps_per_round: Option<u32>,
    pub loops: Option<u8>,
    pub hidden: Option<u32>,
    pub layers: Option<u32>,
    pub lr: Option<f32>,
    pub num_envs: Option<u32>,
    pub horizon: Option<u32>,
    /// Optional KL divergence penalty coefficient against the warm-start policy (`init_from`).
    pub kl_coef: Option<f32>,
    /// Optional incumbent `<champion.wrl6>` path/URL for Stage-2 PPO warm-start & KL anchoring.
    pub init_from: Option<String>,
    /// Linearly anneal learning rate over PPO updates.
    pub anneal_lr: bool,
    /// Linearly anneal entropy bonus coefficient over PPO updates.
    pub anneal_ent_coef: bool,
    /// Use DreamerV3 41-bin Symlog TwoHot distributional critic (`--symlog-critic`).
    pub symlog_critic: bool,
    /// Optional hybrid discrete + continuous Gaussian action head spec (`--act-spec`, e.g. `"d:4,c:1,c:1"`).
    pub act_spec: Option<String>,
    /// Optional sequence backbone architecture (`--arch`, e.g. `"mingru"`, `"deltanet"`).
    pub arch: Option<String>,
    /// Optional DeltaNet attention head count (`--deltanet-heads`).
    pub deltanet_heads: Option<u32>,
    /// Optional Sparse MoE FFN expert count (`--moe-experts`, `2..=16`).
    pub moe_experts: Option<u32>,
    /// Optional Sparse MoE FFN top-K active experts (`--moe-top-k`).
    pub moe_top_k: Option<u32>,
    /// Optional Sliding-Window Attention KV window length (`--attn-window`, `1..=256`).
    pub attn_window: Option<u32>,
    /// Enable an always-on shared expert alongside routed Sparse MoE experts (`--moe-shared-expert`).
    pub moe_shared_expert: Option<bool>,
    /// Middle-only looped recurrence start layer inclusive (`--loop-start`).
    pub loop_start: Option<u32>,
    /// Middle-only looped recurrence end layer exclusive (`--loop-end`).
    pub loop_end: Option<u32>,
    /// Per-Layer Lookup Embedding vocabulary size (`--ple-vocab`).
    pub ple_vocab: Option<u32>,
    /// Per-Layer Lookup Embedding inner dimension (`--ple-dim`, default `16`).
    pub ple_dim: Option<u32>,
    /// Encoder-Free Tiny Multimodal hMLP input slice width (`--mm-patch-dim`).
    pub mm_patch_dim: Option<u32>,
    /// Optional number of critic-only warmup updates before policy updates begin.
    pub critic_warmup_updates: Option<u32>,
    /// Optional Ed25519 hex signature of the C-ABI library (`lib`).
    pub lib_sig: Option<String>,
    /// Optional Ed25519 hex public key corresponding to `lib_sig`.
    pub lib_pubkey: Option<String>,
    pub out: Option<String>,
    pub eval_out: Option<String>,
    pub extra_args: Vec<String>,
}

/// First-class `POST /v1/train/jobs` request payload (zero external deps, `#![forbid(unsafe_code)]`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrainJobSpec {
    pub name: String,
    pub mode: TrainMode,
    pub dataset_manifest_url: Option<String>,
    pub wt02: Option<Wt02TrainConfig>,
    pub ppo_cabi: Option<PpoCabiTrainConfig>,
    pub artifact_paths: Vec<String>,
    /// GPU placement (`None` = no GPU requirement: Mission Control adds no `--device`).
    pub gpu: Option<TrainGpuPreference>,
    pub timeout_secs: u64,
    /// The project's capability manifest; watt-client attaches it to every submission so
    /// Mission Control upserts the project's model and capabilities.
    pub capability_manifest: Option<crate::control::CapabilityManifest>,
}

impl TrainJobSpec {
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
            artifact_paths: vec!["candidate.wrl6".to_string(), "eval.json".to_string()],
            gpu: Some(TrainGpuPreference::default()),
            timeout_secs: 1800,
            ..Self::default()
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
            ppo_cabi: Some(cfg),
            artifact_paths,
            gpu: Some(TrainGpuPreference::default()),
            timeout_secs: 1800,
            ..Self::default()
        }
    }
}
