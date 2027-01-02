#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrainMode {
    #[default]
    Wt02,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrainGpuPreference {
    pub backend: String,
    pub min_vram_gb: u8,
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

#[derive(Debug, Clone, PartialEq)]
pub struct Wt02TrainConfig {
    pub datasets_dir: Option<String>,
    pub hidden: Option<u32>,
    pub layers: Option<u32>,
    pub epochs: Option<u32>,
    pub lr: Option<f32>,
    pub batch_size: Option<u32>,
    pub loops: Option<u8>,
    pub weight_decay: Option<f32>,
    pub anneal_lr: bool,
    pub arch: Option<String>,
    pub deltanet_heads: Option<u32>,
    pub group_by_tenant: Option<bool>,
    pub moe_experts: Option<u32>,
    pub moe_top_k: Option<u32>,
    pub attn_every: Option<u32>,
    pub attn_window: Option<u32>,
    pub seq_len: Option<u32>,
    pub stateful: bool,
    pub event_entity: Option<bool>,
    pub latency_budget_us: Option<u32>,
    pub val_from_ms: Option<i64>,
    pub spec: Option<String>,
    pub distill_from: Option<String>,
    pub distill_alpha: Option<f32>,
    pub distill_temp: Option<f32>,
    pub sim: Option<bool>,
    pub sim_acts: Option<String>,
    pub no_act_teacher: bool,
    pub jepa_weight: Option<f32>,
    pub world_model_weight: Option<f32>,
    pub diloco_sync_every: Option<u32>,
    pub diloco_workers: Option<u32>,
    pub optimizer: Option<String>,
    pub muon_lr: Option<f32>,
    pub no_ref_slots: Option<bool>,
    pub ref_dropout: Option<f32>,
    pub init_from: Option<String>,
    pub init_trunk: Option<String>,
    pub lr_schedule: Option<String>,
    pub mup: Option<bool>,
    pub rho1_keep: Option<f32>,
    pub mhc_streams: Option<u32>,
    pub qk_norm: Option<bool>,
    pub fp8: Option<bool>,
    pub titans_mlp_dim: Option<u32>,
    pub titans_chunk: Option<u32>,
    pub cross_entity: Option<bool>,
    pub out: Option<String>,
    pub eval_out: Option<String>,
    pub extra_args: Vec<String>,
    pub candidates: Vec<Wt02Overrides>,
}

crate::field::wire_object! {
    pub struct Wt02Overrides ("wt02.candidates") {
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
        deltanet_heads: Option<u32>,
        distill_from: Option<String>,
        latency_budget_us: Option<u32>,
        sim: Option<bool>,
        sim_acts: Option<String>,
        no_act_teacher: Option<bool>,
        jepa_weight: Option<f32>,
        world_model_weight: Option<f32>,
        diloco_sync_every: Option<u32>,
        diloco_workers: Option<u32>,
        optimizer: Option<String>,
        muon_lr: Option<f32>,
        no_ref_slots: Option<bool>,
        ref_dropout: Option<f32>,
        init_trunk: Option<String>,
        lr_schedule: Option<String>,
        mup: Option<bool>,
        rho1_keep: Option<f32>,
        mhc_streams: Option<u32>,
        qk_norm: Option<bool>,
        fp8: Option<bool>,
        titans_mlp_dim: Option<u32>,
        titans_chunk: Option<u32>,
        cross_entity: Option<bool>,
    }
}

trait Knob {
    type Wire;
    fn set(&mut self, w: &Self::Wire);
    fn wire(&self) -> Self::Wire;
}

macro_rules! num_knob {
    ($($t:ty = $zero:expr),*) => {$(
        impl Knob for Option<$t> {
            type Wire = $t;
            fn set(&mut self, w: &$t) { *self = (*w != $zero).then_some(*w); }
            fn wire(&self) -> $t { self.unwrap_or($zero) }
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
            #[must_use]
            pub const fn is_base(&self) -> bool { $(self.$f.is_none())&&* }

            pub fn apply(&self, c: &mut Wt02TrainConfig) {
                $(if let Some(w) = &self.$f { Knob::set(&mut c.$f, w); })*
            }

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
    deltanet_heads,
    distill_from,
    latency_budget_us,
    sim,
    sim_acts,
    no_act_teacher,
    jepa_weight,
    world_model_weight,
    diloco_sync_every,
    diloco_workers,
    optimizer,
    muon_lr,
    no_ref_slots,
    ref_dropout,
    init_trunk,
    lr_schedule,
    mup,
    rho1_keep,
    mhc_streams,
    qk_norm,
    fp8,
    titans_mlp_dim,
    titans_chunk,
    cross_entity
);

impl Default for Wt02TrainConfig {
    fn default() -> Self {
        Self {
            hidden: Some(64),
            layers: Some(2),
            epochs: Some(12),
            lr: Some(3e-4),
            batch_size: Some(256),
            loops: Some(1),
            out: Some("candidate.safetensors".to_string()),
            eval_out: Some("eval.json".to_string()),
            ..Self::empty()
        }
    }
}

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
    pub kl_coef: Option<f32>,
    pub init_from: Option<String>,
    pub anneal_lr: bool,
    pub anneal_ent_coef: bool,
    pub arch: Option<String>,
    pub deltanet_heads: Option<u32>,
    pub moe_experts: Option<u32>,
    pub moe_top_k: Option<u32>,
    pub attn_window: Option<u32>,
    pub critic_warmup_updates: Option<u32>,
    pub lib_sig: Option<String>,
    pub lib_pubkey: Option<String>,
    pub out: Option<String>,
    pub eval_out: Option<String>,
    pub extra_args: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrainJobSpec {
    pub name: String,
    pub mode: TrainMode,
    pub dataset_manifest_url: Option<String>,
    pub wt02: Option<Wt02TrainConfig>,
    pub ppo_cabi: Option<PpoCabiTrainConfig>,
    pub artifact_paths: Vec<String>,
    pub gpu: Option<TrainGpuPreference>,
    pub timeout_secs: u64,
    pub capability_manifest: Option<crate::control::CapabilityManifest>,
}

impl TrainJobSpec {
    #[must_use]
    pub fn wt02_default(project: impl Into<String>) -> Self {
        let project = project.into();
        let wt02 = Wt02TrainConfig {
            datasets_dir: Some(format!("/datasets/{project}")),
            ..Wt02TrainConfig::default()
        };
        Self {
            name: project.clone(),
            mode: TrainMode::Wt02,
            dataset_manifest_url: Some(format!("r2://{project}/manifest.json")),
            wt02: Some(wt02),
            artifact_paths: vec!["candidate.safetensors".to_string(), "eval.json".to_string()],
            gpu: Some(TrainGpuPreference::default()),
            timeout_secs: 1800,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn ppo_cabi(name: impl Into<String>, cfg: PpoCabiTrainConfig) -> Self {
        let out = cfg
            .out
            .clone()
            .unwrap_or_else(|| "candidate.safetensors".to_string());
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
