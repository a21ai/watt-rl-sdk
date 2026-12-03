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
    /// Train continuous regression head instead of discrete cross-entropy head (single-head bool).
    pub continuous_head: bool,
    /// Optional multi-head CSV override for `continuous_head` (e.g. `"0,0,1,0"` or `"head_a,head_b"`).
    /// When `Some`, [`TrainJobSpec::to_json`] serializes `"continuous_head":"<csv>"` instead of the
    /// boolean flag (matching `watt-mc`'s `POST /v1/train/jobs` multi-head contract).
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub continuous_heads: Option<String>,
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
            continuous_head: false,
            continuous_heads: None,
            obs_dim: None,
            act_dim: None,
            head_names: None,
            head_weights: None,
            schema_hash: None,
            init_from: None,
            out: "candidate.wrl6".to_string(),
            eval_out: Some("eval.json".to_string()),
            extra_args: Vec::new(),
        }
    }
}

impl Wt02TrainConfig {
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

    /// Set single-head boolean `continuous_head` flag.
    #[inline]
    #[must_use]
    pub const fn with_continuous_head(mut self, continuous: bool) -> Self {
        self.continuous_head = continuous;
        self
    }

    /// Set multi-head `continuous_head` CSV specification (e.g. `"0,0,1,0"` or `"price,margin"`).
    #[inline]
    #[must_use]
    pub fn with_continuous_heads(mut self, csv: impl Into<String>) -> Self {
        self.continuous_heads = Some(csv.into());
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
    pub out: Option<String>,
    /// Optional prior LoRA adapter URL (`r2://...` or `https://...`) for warm-start chaining.
    #[cfg_attr(
        feature = "serde",
        serde(default, skip_serializing_if = "Option::is_none")
    )]
    pub init_adapter_url: Option<String>,
    pub extra_args: Vec<String>,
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
    /// Build a zero-boilerplate `mode: "wt02"` training spec for `project` & `stream`.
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
                ("--datasets-dir" | "--data-dir", Some(v)) => {
                    wt02.datasets_dir = Some(v.to_string());
                    idx += 2;
                }
                ("--stream" | "--stream-id", Some(v)) => {
                    if let Ok(n) = v.parse() {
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
                ("--continuous-head", Some(v)) if !v.starts_with('-') => {
                    wt02.continuous_heads = Some(v.to_string());
                    idx += 2;
                }
                ("--continuous-head", _) => {
                    wt02.continuous_head = true;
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
                let _ = write!(
                    out,
                    ",\"stream\":{},\"hidden\":{},\"layers\":{},\"epochs\":{},\"lr\":{},\"batch_size\":{},\"loops\":{},\"continuous_head\":",
                    w.stream,
                    w.hidden,
                    w.layers,
                    w.epochs,
                    if w.lr.is_finite() { w.lr } else { 3e-4 },
                    w.batch_size,
                    w.loops.clamp(1, 4),
                );
                match &w.continuous_heads {
                    Some(csv) => {
                        out.push('"');
                        push_json_esc(&mut out, csv);
                        out.push('"');
                    }
                    None => {
                        let _ = write!(out, "{}", w.continuous_head);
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

        // Multi-head joint train-wt02 fields via builders.
        let mut mh = TrainJobSpec::wt02_default("asg-glass", 0);
        mh.wt02 = Some(
            Wt02TrainConfig::default()
                .with_obs_dim(152)
                .with_act_dim("2,2,2,2")
                .with_head_names("intro,missed_call,alert,spam")
                .with_head_weights("1.0,1.2,1.5,1.0")
                .with_continuous_heads("0,0,1,0")
                .with_schema_hash_u64(0xdead_beef_cafe_1234),
        );
        let mh_json = mh.to_json();
        assert!(mh_json.contains("\"obs_dim\":152"));
        assert!(mh_json.contains("\"act_dim\":\"2,2,2,2\""));
        assert!(mh_json.contains("\"head_names\":\"intro,missed_call,alert,spam\""));
        assert!(mh_json.contains("\"head_weights\":\"1.0,1.2,1.5,1.0\""));
        assert!(mh_json.contains("\"continuous_head\":\"0,0,1,0\""));
        assert!(mh_json.contains("\"schema_hash\":\"0xdeadbeefcafe1234\""));

        // CLI flag translation via from_retrain_config.
        let mut retrain = AutoRetrainConfig::wt02_default("asg-glass", 0);
        retrain.train_cmd = "watt-train train-wt02 --obs-dim 152 --act-dim 2,2,2,2 --head-names intro,missed_call,alert,spam --head-weights 1.0,1.2,1.5,1.0 --continuous-head 0,0,1,0 --schema-hash 0x1234".to_string();
        let spec = TrainJobSpec::from_retrain_config(
            &retrain,
            "r2://asg-glass/manifest.json".to_string(),
            "candidate.wrl6",
            1800,
        );
        let w = spec.wt02.as_ref().expect("wt02");
        assert_eq!(w.obs_dim, Some(152));
        assert_eq!(w.act_dim.as_deref(), Some("2,2,2,2"));
        assert_eq!(w.head_names.as_deref(), Some("intro,missed_call,alert,spam"));
        assert_eq!(w.head_weights.as_deref(), Some("1.0,1.2,1.5,1.0"));
        assert_eq!(w.continuous_heads.as_deref(), Some("0,0,1,0"));
        assert_eq!(w.schema_hash.as_deref(), Some("0x1234"));
    }

    #[test]
    fn ppo_cabi_kl_coef_and_init_from_serialize_cleanly() {
        let base_cfg = PpoCabiTrainConfig {
            lib: "libasg_sim.so".to_string(),
            prefix: "asg_sim".to_string(),
            ..PpoCabiTrainConfig::default()
        };
        let base_json = TrainJobSpec::ppo_cabi("asg-ppo", base_cfg.clone()).to_json();
        assert!(!base_json.contains("\"kl_coef\""));
        assert!(!base_json.contains("\"init_from\""));

        let anchored_cfg = base_cfg
            .with_kl_coef(0.05)
            .with_init_from("r2://asg-glass/champions/latest.wrl6");
        let anchored_json = TrainJobSpec::ppo_cabi("asg-ppo", anchored_cfg).to_json();
        assert!(anchored_json.contains("\"kl_coef\":0.05"));
        assert!(anchored_json.contains("\"init_from\":\"r2://asg-glass/champions/latest.wrl6\""));
    }
}
