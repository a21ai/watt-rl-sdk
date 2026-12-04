//! Native training job specification (`POST /v1/train/jobs`).
//!
//! The typed schema lives in the shared `watt-train-schema` crate, which Mission Control and
//! `watt-train` use too: one field table per mode drives JSON, strict parsing, CLI args and
//! validation. This module re-exports it and adds the [`AutoRetrainConfig`] bridge.

use crate::autoloop::AutoRetrainConfig;

pub use watt_train_schema::{
    derive_datasets_dir, safe_train_arg, ContinuousHeadSpec, FieldSpec, GrpoTrainConfig,
    LoraSftTrainConfig, PpoCabiTrainConfig, SchemaError, TrainGpuPreference, TrainJobSpec,
    TrainMode, Wt02TrainConfig, WT02_ALL_STREAMS,
};

/// Translate an [`AutoRetrainConfig`] (such as `AutoRetrainConfig::wt02_default`) into a
/// `mode: "wt02"` [`TrainJobSpec`].
///
/// `train_cmd` flags are parsed through the shared wt02 field table, so every flag the schema
/// knows is typed. Legacy spellings `--datasets-dir`, `--data-dir`, `--stream-id` and
/// `--num-layers` are accepted, `--stream all|none|*` means every stream, and a `--datasets`
/// value holding a shell placeholder (`${WATT_DATASETS_DIR:-/datasets}/..`) is replaced by
/// `/datasets/<vertical_id>`. Unknown tokens
/// and values that do not parse are kept in `extra_args`.
#[must_use]
pub fn train_job_from_retrain_config(
    cfg: &AutoRetrainConfig,
    manifest_url: String,
    artifact_name: &str,
    timeout_secs: u64,
) -> TrainJobSpec {
    let mut wt02 = Wt02TrainConfig {
        datasets_dir: Some(format!("/datasets/{}", cfg.vertical_id)),
        out: Some(artifact_name.to_string()),
        ..Wt02TrainConfig::default()
    };
    let tokens: Vec<&str> = cfg.train_cmd.split_whitespace().collect();
    // Skip leading binary/subcommand tokens (`watt-train train-wt02`).
    let mut idx = tokens
        .iter()
        .position(|t| t.starts_with('-'))
        .unwrap_or(tokens.len());
    while idx < tokens.len() {
        let tok = match tokens[idx] {
            "--datasets-dir" | "--data-dir" => "--datasets",
            "--stream-id" => "--stream",
            "--num-layers" => "--layers",
            t => t,
        };
        let next = tokens.get(idx + 1).copied();
        // `${WATT_DATASETS_DIR:-/datasets}/<vid>` is a shell placeholder for the old container
        // path; Mission Control rejects `$`, so keep the derived `/datasets/<vid>`.
        if tok == "--datasets" && next.is_some_and(|v| v.contains('$')) {
            idx += 2;
            continue;
        }
        if tok == "--stream" && matches!(next, Some("all" | "none" | "*")) {
            wt02.stream = None;
            idx += 2;
            continue;
        }
        match wt02.apply_cli_flag(tok, next) {
            Ok(used) if used > 0 => idx += used,
            _ => {
                wt02.extra_args.push(tokens[idx].to_string());
                idx += 1;
            }
        }
    }
    let out = wt02
        .out
        .clone()
        .unwrap_or_else(|| "candidate.wrl6".to_string());
    let mut artifact_paths = vec![out];
    if let Some(eval_out) = &wt02.eval_out {
        if !artifact_paths.contains(eval_out) {
            artifact_paths.push(eval_out.clone());
        }
    }
    TrainJobSpec {
        name: cfg.vertical_id.clone(),
        mode: TrainMode::Wt02,
        dataset_manifest_url: Some(manifest_url),
        wt02: Some(wt02),
        ppo_cabi: None,
        lora_sft: None,
        grpo: None,
        artifact_paths,
        gpu: Some(TrainGpuPreference::default()),
        timeout_secs,
        capability_manifest: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wt02_multihead_fields_serialize_and_stay_backward_compatible() {
        // Default single-head bool serialization stays backward-compatible (omits unset optional fields).
        let base = TrainJobSpec::wt02_default("asg-glass", 0);
        let base_json = base.to_json();
        assert!(
            !base_json.contains("\"continuous_head\""),
            "unset = omitted"
        );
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
        let spec = train_job_from_retrain_config(
            &retrain,
            "r2://asg-glass/manifest.json".to_string(),
            "candidate.wrl6",
            1800,
        );
        let w = spec.wt02.as_ref().expect("wt02");
        assert_eq!(w.datasets_dir.as_deref(), Some("/datasets/asg-glass"));
        spec.validate()
            .expect("watt-train trains loop/conv/PLE/multimodal/shared-expert now");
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

#[cfg(test)]
mod bridge_tests {
    use super::*;

    #[test]
    fn default_retrain_config_yields_a_job_mission_control_accepts() {
        let retrain = AutoRetrainConfig::wt02_default("twetch", 3);
        let spec = train_job_from_retrain_config(
            &retrain,
            "r2://twetch/manifest.json".to_string(),
            "candidate.wrl6",
            1800,
        );
        let w = spec.wt02.as_ref().unwrap();
        assert_eq!(w.datasets_dir.as_deref(), Some("/datasets/twetch"));
        assert_eq!(w.stream, Some(3));
        assert!(w.extra_args.is_empty(), "{:?}", w.extra_args);
        let args = spec.to_cli_args().expect("valid job");
        assert_eq!(&args[..2], ["--datasets", "/datasets/twetch"]);
    }
}
