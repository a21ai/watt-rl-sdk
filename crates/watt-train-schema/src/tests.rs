use super::*;

fn ppo_cfg() -> PpoCabiTrainConfig {
    PpoCabiTrainConfig {
        lib: "libenv.dylib".into(),
        prefix: "shr".into(),
        ..Default::default()
    }
}

fn wt02_job() -> TrainJobSpec {
    let mut job = TrainJobSpec::wt02_default("asg-glass", 2);
    let c = job.wt02.as_mut().unwrap();
    c.head_names = Some("buy,price".into());
    c.continuous_head = ContinuousHeadSpec::Csv("0,1".into());
    c.pos_weight = Some(vec![2.0, 1.0]);
    c.anneal_lr = true;
    c.seq_len = Some(64);
    c.stateful = true;
    c.quantiles = Some("0.1,0.5,0.9".into());
    c.ssl_weight = Some(0.1);
    c.huber_delta = Some(0.0);
    c.extra_args = vec!["--seed".into(), "7".into()];
    job
}

#[test]
fn json_round_trips_every_mode() {
    let wt02 = wt02_job();
    assert_eq!(
        TrainJobSpec::from_json(&wt02.to_json()).unwrap().to_json(),
        wt02.to_json()
    );

    let ppo = TrainJobSpec::ppo_cabi(
        "shreddys",
        ppo_cfg()
            .with_arch("deltanet")
            .with_lib_signature("pk", "sig"),
    );
    let back = TrainJobSpec::from_json(&ppo.to_json()).unwrap();
    assert_eq!(back.ppo_cabi, ppo.ppo_cabi);
    assert_eq!(back.to_json(), ppo.to_json());

    let lora = TrainJobSpec::lora_sft(
        "clip",
        "r2://clip/manifest.json",
        LoraSftTrainConfig {
            base_model: "qwen".into(),
            ..Default::default()
        },
    );
    assert_eq!(TrainJobSpec::from_json(&lora.to_json()).unwrap(), lora);
    let grpo = TrainJobSpec::grpo(
        "quant",
        "r2://quant/manifest.json",
        GrpoTrainConfig {
            base_model: "qwen".into(),
            ..Default::default()
        },
    );
    assert_eq!(TrainJobSpec::from_json(&grpo.to_json()).unwrap(), grpo);
}

#[test]
fn absent_keys_stay_unset_so_trainer_defaults_win() {
    let job = TrainJobSpec::from_json(
        r#"{"mode":"wt02","dataset_manifest_url":"r2://asg/manifest.json"}"#,
    )
    .unwrap();
    assert_eq!(job.wt02, None);
    let args = job.to_cli_args().unwrap();
    assert_eq!(
        args,
        ["--datasets", "/datasets/asg", "--out", "candidate.wrl6"]
    );

    let job = TrainJobSpec::from_json(r#"{"mode":"wt02","wt02":{"datasets_dir":"/d"}}"#).unwrap();
    let c = job.wt02.as_ref().unwrap();
    assert_eq!(
        (c.hidden, c.lr, c.batch_size, c.loops, c.stream),
        (None, None, None, None, None)
    );
}

#[test]
fn unknown_fields_are_rejected_at_every_level() {
    for (body, ctx, field) in [
        (r#"{"mode":"wt02","bogus":1}"#, "job", "bogus"),
        (r#"{"mode":"wt02","wt02":{"hiddn":64}}"#, "wt02", "hiddn"),
        (
            r#"{"mode":"ppo-cabi","ppo_cabi":{"lib":"a","prefix":"b","kl":1}}"#,
            "ppo_cabi",
            "kl",
        ),
        (
            r#"{"mode":"grpo","grpo":{"base_model":"q","kl_beta":0.1}}"#,
            "grpo",
            "kl_beta",
        ),
        (r#"{"mode":"wt02","gpu":{"vram":8}}"#, "gpu", "vram"),
    ] {
        let e = TrainJobSpec::from_json(body).unwrap_err();
        assert_eq!(
            (e.context, e.field.as_str(), e.message.as_str()),
            (ctx, field, "unknown field"),
            "{body}"
        );
    }
    let e = TrainJobSpec::from_json(r#"{"mode":"wt02","wt02":{"hidden":"big"}}"#).unwrap_err();
    assert_eq!((e.context, e.field.as_str()), ("wt02", "hidden"));
    assert!(
        TrainJobSpec::from_json(r#"{"wt02":null}"#).is_err(),
        "mode is required"
    );
    assert!(TrainJobSpec::from_json(r#"{"mode":"ppo"}"#).is_err());
}

#[test]
fn mission_control_aliases_and_value_shapes_parse() {
    let job = TrainJobSpec::from_json(
        r#"{"vertical_id":"asg","mode":"wt02","wt02":{"datasets_dir":"/d","act_dims":[3,2],
            "head_names":["buy","price"],"continuous_heads":true,"pos_weight":[2,1.5]}}"#,
    )
    .unwrap();
    let c = job.wt02.as_ref().unwrap();
    assert_eq!(job.name, "asg");
    assert_eq!(c.act_dim.as_deref(), Some("3,2"));
    assert_eq!(c.head_names.as_deref(), Some("buy,price"));
    assert_eq!(c.continuous_head, ContinuousHeadSpec::All);
    assert_eq!(c.pos_weight.as_deref(), Some(&[2.0, 1.5][..]));
    let lora = TrainJobSpec::from_json(r#"{"mode":"lora_sft","lora_sft":{"base_model":"q"}}"#);
    assert_eq!(lora.unwrap().mode, TrainMode::LoraSft);
}

#[test]
fn cli_args_match_mission_control_mapping() {
    let args = wt02_job().to_cli_args().unwrap();
    let joined = args.join(" ");
    for expect in [
        "--datasets /datasets/asg-glass",
        "--stream 2",
        "--hidden 64",
        "--lr 0.0003",
        "--anneal-lr",
        "--seq-len 64",
        "--stateful",
        "--quantiles 0.1,0.5,0.9",
        "--ssl-weight 0.1",
        "--pos-weight 2,1",
        "--loops 1",
        "--continuous-head 0,1",
        "--head-names buy,price",
        "--out candidate.wrl6",
        "--eval-out eval.json",
    ] {
        assert!(joined.contains(expect), "missing `{expect}` in `{joined}`");
    }
    assert!(!joined.contains("--huber-delta"), "zero means off");
    assert!(
        joined.ends_with("--seed 7 --device gpu"),
        "extra_args, then --device (MC order)"
    );

    let ppo = TrainJobSpec::ppo_cabi("s", ppo_cfg().with_lib_signature("pk", "sig"));
    let joined = ppo.to_cli_args().unwrap().join(" ");
    assert!(joined.contains("--lib libenv.dylib --prefix shr"));
    assert!(
        joined.contains("--pubkey pk"),
        "lib_pubkey maps to --pubkey: {joined}"
    );
    assert!(joined.contains("--out candidate.wrl6"));

    let grpo = TrainJobSpec::grpo(
        "q",
        "r2://quant/manifest.json",
        GrpoTrainConfig {
            base_model: "qwen".into(),
            ..Default::default()
        },
    );
    let joined = grpo.to_cli_args().unwrap().join(" ");
    assert!(
        joined.starts_with("--datasets /datasets/quant --base-model qwen"),
        "{joined}"
    );
    assert!(
        joined.ends_with("--out adapter.safetensors --eval-out eval.json --device gpu"),
        "{joined}"
    );
}

#[test]
fn cli_flags_parse_back_through_the_same_table() {
    let src = wt02_job();
    let c = src.wt02.as_ref().unwrap();
    let mut args = Vec::new();
    c.push_cli_args(&mut args);
    let mut back = Wt02TrainConfig::empty();
    let mut i = 0;
    while i < args.len() {
        let used = back
            .apply_cli_flag(&args[i], args.get(i + 1).map(String::as_str))
            .unwrap();
        assert!(used > 0, "unknown flag {}", args[i]);
        i += used;
    }
    back.extra_args.clone_from(&c.extra_args);
    back.huber_delta = c.huber_delta; // zero is not emitted
    assert_eq!(&back, c);
}

#[test]
fn validate_refuses_fields_watt_train_lacks() {
    let mut job = wt02_job();
    job.wt02.as_mut().unwrap().short_conv_k = Some(4);
    job.wt02.as_mut().unwrap().moe_shared_expert = Some(true);
    let e = job.validate().unwrap_err();
    assert_eq!(e.context, "wt02");
    assert!(e.message.contains("moe_shared_expert, short_conv_k"), "{e}");

    let mut job = wt02_job();
    job.wt02.as_mut().unwrap().moe_shared_expert = Some(false);
    job.validate().expect("false is unset");
}

#[test]
fn validate_checks_ranges_modes_and_safety() {
    let mut job = wt02_job();
    job.wt02.as_mut().unwrap().loops = Some(5);
    assert_eq!(job.validate().unwrap_err().field, "loops");

    let mut job = wt02_job();
    job.wt02.as_mut().unwrap().arch = Some("lstm".into());
    assert_eq!(job.validate().unwrap_err().field, "arch");

    let mut job = wt02_job();
    job.wt02.as_mut().unwrap().weight_decay = Some(f32::NAN);
    assert_eq!(job.validate().unwrap_err().field, "weight_decay");

    let mut job = wt02_job();
    job.ppo_cabi = Some(ppo_cfg());
    assert_eq!(job.validate().unwrap_err().field, "ppo_cabi");

    let mut job = wt02_job();
    job.wt02.as_mut().unwrap().init_from = Some("x; rm -rf /".into());
    assert_eq!(job.validate().unwrap_err().field, "args");

    let mut job = wt02_job();
    job.wt02.as_mut().unwrap().datasets_dir = None;
    job.dataset_manifest_url = None;
    assert_eq!(job.validate().unwrap_err().field, "datasets_dir");
}

#[test]
fn every_struct_field_has_one_table_row() {
    for (fields, n) in [
        (Wt02TrainConfig::FIELDS, Wt02TrainConfig::FIELDS.len()),
        (PpoCabiTrainConfig::FIELDS, PpoCabiTrainConfig::FIELDS.len()),
        (LoraSftTrainConfig::FIELDS, LoraSftTrainConfig::FIELDS.len()),
        (GrpoTrainConfig::FIELDS, GrpoTrainConfig::FIELDS.len()),
    ] {
        let mut keys: Vec<_> = fields.iter().map(|f| f.key).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), n);
        let mut flags: Vec<_> = fields.iter().filter_map(|f| f.cli).collect();
        let total = flags.len();
        flags.sort_unstable();
        flags.dedup();
        assert_eq!(flags.len(), total, "duplicate CLI flag");
    }
}

#[test]
fn gpu_is_optional_and_drives_device() {
    let job = TrainJobSpec::from_json(
        r#"{"mode":"wt02","dataset_manifest_url":"r2://asg/manifest.json"}"#,
    )
    .unwrap();
    assert_eq!(job.gpu, None);
    assert!(!job.to_json().contains("\"gpu\""));
    assert!(!job.to_cli_args().unwrap().contains(&"--device".to_string()));
    assert_eq!(job.artifacts(), ["candidate.wrl6"]);

    let job = TrainJobSpec::from_json(
        r#"{"mode":"wt02","dataset_manifest_url":"r2://asg/manifest.json","gpu":{"backend":"CUDA","min_vram_gb":8}}"#,
    )
    .unwrap();
    let args = job.to_cli_args().unwrap();
    assert_eq!(&args[args.len() - 2..], ["--device", "cuda"]);
    let mut explicit = wt02_job();
    explicit.wt02.as_mut().unwrap().extra_args = vec!["--device=cpu".into()];
    let args = explicit.to_cli_args().unwrap();
    assert_eq!(args.iter().filter(|a| a.starts_with("--device")).count(), 1);
    assert_eq!(wt02_job().artifacts(), ["candidate.wrl6", "eval.json"]);
}

#[test]
fn init_adapter_urls_follow_mission_controls_url_rule() {
    let mut cfg = GrpoTrainConfig {
        base_model: "qwen".into(),
        ..Default::default()
    };
    cfg.init_adapter_url = Some("https://r2.example/a.safetensors?X-Sig=1&X-Exp=2".into());
    let job = TrainJobSpec::grpo("q", "r2://quant/manifest.json", cfg.clone());
    let args = job.to_cli_args().unwrap();
    let i = args.iter().position(|a| a == "--init-adapter").unwrap();
    assert!(args[i + 1].contains("&X-Exp"));
    cfg.init_adapter_url = Some("https://r2.example/../etc".into());
    assert!(TrainJobSpec::grpo("q", "r2://quant/manifest.json", cfg)
        .validate()
        .is_err());
}
