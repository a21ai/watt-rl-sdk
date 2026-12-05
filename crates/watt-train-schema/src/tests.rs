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
        PpoCabiTrainConfig {
            arch: Some("deltanet".into()),
            lib_pubkey: Some("pk".into()),
            lib_sig: Some("sig".into()),
            ..ppo_cfg()
        },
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

    let ppo = TrainJobSpec::ppo_cabi(
        "s",
        PpoCabiTrainConfig {
            lib_pubkey: Some("pk".into()),
            lib_sig: Some("sig".into()),
            ..ppo_cfg()
        },
    );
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
    // wt02 now trains the frontier tricks; their flags pass through.
    let mut job = wt02_job();
    let c = job.wt02.as_mut().unwrap();
    c.short_conv_k = Some(4);
    c.moe_shared_expert = Some(true);
    c.loop_start = Some(1);
    c.loop_end = Some(2);
    c.ple_vocab = Some(64);
    c.ple_dim = Some(16);
    c.mm_patch_dim = Some(32);
    let args = job.to_cli_args().unwrap().join(" ");
    for flag in [
        "--short-conv-k 4",
        "--moe-shared-expert",
        "--loop-start 1",
        "--loop-end 2",
        "--ple-vocab 64",
        "--ple-dim 16",
        "--mm-patch-dim 32",
    ] {
        assert!(args.contains(flag), "missing `{flag}` in `{args}`");
    }

    // ppo-cabi still refuses conv and hybrid attention.
    let mut ppo = TrainJobSpec::ppo_cabi("s", ppo_cfg());
    let p = ppo.ppo_cabi.as_mut().unwrap();
    p.short_conv_k = Some(4);
    p.attn_every = Some(2);
    let e = ppo.validate().unwrap_err();
    assert_eq!(e.context, "ppo_cabi");
    assert!(e.message.contains("attn_every, short_conv_k"), "{e}");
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

mod control_plane {
    use crate::control::*;

    fn manifest() -> CapabilityManifest {
        CapabilityManifest {
            schema: WIRE_SCHEMA_VERSION,
            project: "asg-glass".into(),
            model: "Squeegee".into(),
            display_name: Some("ASG Glass".into()),
            sdk_version: "0.9.7".into(),
            capabilities: vec![CapabilityEntry {
                id: "measure_alert".into(),
                kind: "ops".into(),
                write_flag: "ENABLE_MEASURE_ALERT_SMS".into(),
                head: Some("alert".into()),
                metric: Some("turn_roc_auc".into()),
                direction: Direction::HigherIsBetter,
                anchor: 0.5,
                ceiling: Some(1.0),
                primary: true,
                decided_by: Some("parser OR old 6-head".into()),
                mode: CapabilityMode::Shadow,
                live_status: Some(LiveStatus::Shadow),
            }],
            outcome: Some(OutcomeSpec {
                name: "booked_measures".into(),
                metric: "booked_per_lead".into(),
                direction: Direction::HigherIsBetter,
                unit: "ratio".into(),
                horizon_secs: 14 * 86_400,
            }),
        }
    }

    fn promoted(gen: u64, seq: u64, score: f64, lockbox: &str) -> LedgerRow {
        let mut r = LedgerRow::new(
            LedgerKind::Experiment,
            "asg-glass",
            "Squeegee",
            "measure_alert",
        );
        r.ts_ms = 1_000 * seq as i64;
        r.generation = Some(gen);
        r.experiment_seq = Some(seq);
        r.verdict = Some(Verdict::Promoted);
        r.arch = Some("mingru".into());
        r.score = Some(score);
        r.baseline = Some(0.5);
        r.ceiling = Some(1.0);
        r.direction = Some(Direction::HigherIsBetter);
        r.lockbox = Some(lockbox.into());
        r
    }

    #[test]
    fn manifest_is_strict_and_round_trips() {
        let m = manifest();
        let back = CapabilityManifest::from_json(&m.to_json()).unwrap();
        assert_eq!(back, m);
        m.validate().unwrap();

        let unknown = m.to_json().replacen("\"anchor\"", "\"anchr\"", 1);
        let e = CapabilityManifest::from_json(&unknown).unwrap_err();
        assert_eq!(e.field, "capabilities");
        assert!(
            e.to_string().contains("capability.anchr: unknown field"),
            "{e}"
        );
        let missing = m.to_json().replacen(",\"sdk_version\":\"0.9.7\"", "", 1);
        let e = CapabilityManifest::from_json(&missing).unwrap_err();
        assert_eq!(
            (e.field.as_str(), e.message.as_str()),
            ("sdk_version", "missing")
        );
        let bad_enum = m.to_json().replacen("\"shadow\"", "\"live\"", 1);
        assert!(CapabilityManifest::from_json(&bad_enum)
            .unwrap_err()
            .message
            .contains("expected one of"));

        let mut dup = m.clone();
        dup.capabilities.push(dup.capabilities[0].clone());
        assert!(dup.validate().is_err());
        let mut no_horizon = m.clone();
        no_horizon.outcome.as_mut().unwrap().horizon_secs = 0;
        assert_eq!(
            no_horizon.validate().unwrap_err().field,
            "outcome.horizon_secs"
        );
    }

    #[test]
    fn ledger_rows_validate_per_kind_and_have_stable_ids() {
        let r = promoted(1, 1, 0.8, "asg-glass/measure_alert@aaaaaaaa").with_row_id();
        let id = r.row_id.clone().unwrap();
        assert_eq!(id.len(), 16);
        assert_eq!(r.clone().with_row_id().row_id.unwrap(), id);
        assert_eq!(r.compute_row_id(), id, "row_id itself is excluded");

        let body = format!("[{},{}]", r.to_json(), promoted(2, 2, 0.9, "x").to_json());
        assert_eq!(parse_ledger_rows(&body).unwrap().len(), 2);
        assert_eq!(parse_ledger_rows(&r.to_json()).unwrap()[0], r);

        let mut bad = r.clone();
        bad.score = None;
        assert_eq!(
            parse_ledger_rows(&bad.to_json()).unwrap_err().field,
            "score"
        );
        let rb = LedgerRow::new(LedgerKind::Rebaseline, "p", "m", "c");
        assert_eq!(rb.validate().unwrap_err().field, "new_lockbox");
        let mut c = LedgerRow::new(LedgerKind::Correction, "p", "m", "c");
        c.corrects_experiment_seq = Some(3);
        assert_eq!(c.validate().unwrap_err().field, "corrected_verdict");
    }

    #[test]
    fn failed_rows_carry_a_reason_class_and_only_they_do() {
        // Real failure reasons from the ledger and job logs.
        for (text, class) in [
            ("CUDA_ERROR_NO_DEVICE", ReasonClass::Infra),
            (
                "train: driver error: cuda_error_no_device (no GPU on node)",
                ReasonClass::Infra,
            ),
            (
                "CUDA out of memory. Tried to allocate 2.00 GiB",
                ReasonClass::Infra,
            ),
            ("pod OOMKilled", ReasonClass::Infra),
            ("R2 presign failed: 403", ReasonClass::Infra),
            ("dataset download timed out after 600s", ReasonClass::Infra),
            ("instance preempted", ReasonClass::Infra),
            ("agent lost heartbeat", ReasonClass::Infra),
            ("No space left on device", ReasonClass::Infra),
            (
                "--spec obs_dim 28 != tape feature width 23",
                ReasonClass::Data,
            ),
            ("schema_hash 00ab != dataset 00cd", ReasonClass::Data),
            ("lockbox manifest not found", ReasonClass::Data),
            ("champion has 3 heads, the spec 2", ReasonClass::Model),
            ("loss diverged at epoch 3", ReasonClass::Model),
            ("NaN loss at step 1200", ReasonClass::Model),
            ("eval error: head 2", ReasonClass::Model),
            (
                "no-change: the planned job equals the incumbent",
                ReasonClass::Unknown,
            ),
            ("watt-train exited with status 1", ReasonClass::Unknown),
            // Whole words only: no `oom` in `room`, no `nan` in `financial`.
            ("no room for the financial head", ReasonClass::Unknown),
            ("", ReasonClass::Unknown),
        ] {
            assert_eq!(classify_failure(text), class, "{text}");
        }
        let mut f = promoted(1, 1, 0.8, "x");
        (f.verdict, f.score) = (Some(Verdict::Failed), None);
        f.reason = Some("CUDA_ERROR_NO_DEVICE".into());
        assert!(!f.to_json().contains("reason_class"), "omitted when unset");
        f.reason_class = Some(classify_failure("CUDA_ERROR_NO_DEVICE"));
        for (text, class) in [
            ("cancelled by operator", ReasonClass::Cancelled),
            ("job canceled: sweep stopped", ReasonClass::Cancelled),
            ("timed out after 7200s", ReasonClass::Infra),
            ("ended without an eval", ReasonClass::Infra), // #72: the platform's
            ("diverged: loss NaN at step 40", ReasonClass::Model),
        ] {
            assert_eq!(classify_failure(text), class, "{text}");
        }
        assert!(f.validate().is_ok());
        assert!(f.to_json().contains(r#""reason_class":"infra""#));
        assert_eq!(parse_ledger_rows(&f.to_json()).unwrap()[0], f);
        // Not on any other row.
        let mut p = promoted(1, 1, 0.8, "x");
        p.reason_class = Some(ReasonClass::Model);
        assert_eq!(p.validate().unwrap_err().field, "reason_class");
        let mut rb = LedgerRow::new(LedgerKind::Rollback, "p", "m", "*");
        (rb.generation, rb.reason) = (Some(1), Some("x".into()));
        rb.reason_class = Some(ReasonClass::Infra);
        assert_eq!(rb.validate().unwrap_err().field, "reason_class");
    }

    #[test]
    fn rollback_is_a_validated_wire_request_and_moves_the_incumbent_back() {
        let req = RollbackRequest::new("Squeegee", 1, "gen 3 regressed in prod");
        assert!(req.validate().is_ok());
        assert_eq!(RollbackRequest::from_json(&req.to_json()).unwrap(), req);
        assert_eq!(
            RollbackRequest::new("Squeegee", 1, "")
                .validate()
                .unwrap_err()
                .field,
            "reason"
        );
        let mut rb = LedgerRow::new(LedgerKind::Rollback, "asg-glass", "Squeegee", "*");
        assert_eq!(rb.validate().unwrap_err().field, "generation");
        rb.generation = Some(1);
        rb.reason = Some("gen 3 regressed in prod".into());
        rb.ts_ms = 3_500;
        assert!(rb.validate().is_ok());
        assert_eq!(parse_ledger_rows(&rb.to_json()).unwrap()[0], rb);
        let gen = |rows: &[LedgerRow]| {
            incumbents("asg-glass", "Squeegee", rows)
                .iter()
                .map(|r| r.generation)
                .collect::<Vec<_>>()
        };
        let a = "asg-glass/measure_alert@aaaaaaaa";
        let mut rows = vec![
            promoted(1, 1, 0.7, a),
            promoted(2, 2, 0.8, a),
            promoted(3, 3, 0.9, a),
        ];
        assert_eq!(gen(&rows), [Some(3)]);
        rows.push(rb);
        assert_eq!(gen(&rows), [Some(1)], "rollback to gen 1");
        rows.push(promoted(4, 4, 0.95, a));
        assert_eq!(
            gen(&rows),
            [Some(4)],
            "a later promotion supersedes the rollback"
        );
    }

    #[test]
    fn elo_replay_runs_on_in_memory_rows() {
        let e = |s: f64| intelligence_elo(s, 0.5, Some(1.0), Direction::HigherIsBetter);
        let mut rb = LedgerRow::new(
            LedgerKind::Rebaseline,
            "asg-glass",
            "Squeegee",
            "measure_alert",
        );
        rb.ts_ms = 1_500;
        rb.new_lockbox = Some("asg-glass/measure_alert@bbbbbbbb".into());
        rb.incumbent_score_new = Some(0.70);
        let rows = vec![
            promoted(1, 1, 0.80, "asg-glass/measure_alert@aaaaaaaa"),
            rb,
            promoted(2, 2, 0.74, "asg-glass/measure_alert@bbbbbbbb"),
        ];
        let h = elo_history("asg-glass", "Squeegee", &rows);
        assert_eq!(h.points.len(), 2);
        assert!((h.points[1].elo - (e(0.80) + e(0.74) - e(0.70))).abs() < 1e-9);
        assert!(
            h.points[1].elo > h.points[0].elo,
            "harder lockbox: no fake dip"
        );
        assert_eq!(h.annotations[0].kind, AnnotationKind::LockboxUpgraded);
        assert_eq!(EloHistory::from_json(&h.to_json()).unwrap(), h);

        // A correction demotes gen 2; the line ends at gen 1.
        let mut c = LedgerRow::new(
            LedgerKind::Correction,
            "asg-glass",
            "Squeegee",
            "measure_alert",
        );
        c.corrects_experiment_seq = Some(2);
        c.corrected_verdict = Some(Verdict::Rejected);
        let mut rows2 = rows.clone();
        rows2.push(c);
        assert_eq!(elo_history("asg-glass", "Squeegee", &rows2).points.len(), 1);
        assert!(elo_history("other", "Squeegee", &rows).points.is_empty());
    }

    #[test]
    fn head_set_changes_stop_and_start_chains_without_moving_project_elo() {
        let a = "asg-glass/x@aaaaaaaa";
        let on = |cap: &str, mut r: LedgerRow| {
            r.capability = cap.into();
            r
        };
        let change = |cap: &str, ts: i64, how: HeadSetChange| {
            let mut r = LedgerRow::new(LedgerKind::Rebaseline, "asg-glass", "Squeegee", cap);
            r.ts_ms = ts;
            r.head_set = Some(how);
            r.reason = Some("outcome set changed".into());
            r
        };
        // Gen 1: two heads at different levels; gen 2 moves only `spend`.
        let mut rows = vec![
            on("measure_alert", promoted(1, 1, 0.90, a)),
            on("spend", promoted(1, 2, 0.60, a)),
            on("measure_alert", promoted(2, 3, 0.90, a)),
            on("spend", promoted(2, 4, 0.70, a)),
        ];
        let before = elo_history("asg-glass", "Squeegee", &rows);
        let p2 = before.points[1].elo;
        // `spend` is dropped: its chain stops; gen 3 is a plain repeat of `measure_alert`.
        rows.push(change("spend", 4_500, HeadSetChange::Dropped));
        rows.push(on("measure_alert", promoted(3, 5, 0.90, a)));
        let h = elo_history("asg-glass", "Squeegee", &rows);
        assert_eq!(h.points.len(), 3);
        assert!(
            (h.points[2].elo - p2).abs() < 1e-9,
            "a drop does not move project Elo"
        );
        assert_eq!(h.chains.len(), 1);
        assert_eq!(
            h.points[2].capabilities.len(),
            1,
            "the dropped chain stops counting"
        );
        let dropped = h
            .annotations
            .iter()
            .find(|x| x.kind == AnnotationKind::CapabilityDropped)
            .unwrap();
        assert_eq!(dropped.capability.as_deref(), Some("spend"));
        // From then on project Elo moves with `measure_alert` alone.
        rows.push(on("measure_alert", promoted(4, 6, 0.95, a)));
        let h = elo_history("asg-glass", "Squeegee", &rows);
        let e = |s: f64| intelligence_elo(s, 0.5, Some(1.0), Direction::HigherIsBetter);
        assert!((h.points[3].elo - (p2 + e(0.95) - e(0.90))).abs() < 1e-9);
        // A new head (an added row, then its first promotion) enters at the project level.
        let p4 = h.points[3].elo;
        rows.push(change("booked_2d", 6_500, HeadSetChange::Added));
        rows.push(on("booked_2d", promoted(5, 7, 0.55, a)));
        let h = elo_history("asg-glass", "Squeegee", &rows);
        assert!(
            (h.points[4].elo - p4).abs() < 1e-9,
            "an add does not move project Elo"
        );
        // A re-added head restarts at the project level, not at its stale chain.
        rows.push(change("spend", 7_500, HeadSetChange::Added));
        rows.push(on("spend", promoted(6, 8, 0.99, a)));
        let h = elo_history("asg-glass", "Squeegee", &rows);
        assert!((h.points[5].elo - p4).abs() < 1e-9);
        // The timeline replays the same rule.
        let t = elo_timeline("asg-glass", "Squeegee", &rows, None, 100_000);
        let last = t.champion_steps.last().unwrap();
        assert!((last.chained_elo - p4).abs() < 1e-9);
        assert_eq!(EloHistory::from_json(&h.to_json()).unwrap(), h);

        // Wire: the row validates, round-trips and keeps old ids when unset.
        let r = change("spend", 1, HeadSetChange::Dropped);
        r.validate().unwrap();
        assert!(r.to_json().contains(r#""head_set":"dropped""#));
        assert_eq!(parse_ledger_rows(&r.to_json()).unwrap()[0], r);
        assert!(!promoted(1, 1, 0.9, a).to_json().contains("head_set"));
        let mut no_reason = r.clone();
        no_reason.reason = None;
        assert_eq!(no_reason.validate().unwrap_err().field, "reason");
        let mut backfill = r;
        backfill.applies_before_seq = Some(3);
        assert_eq!(backfill.validate().unwrap_err().field, "applies_before_seq");
    }

    #[test]
    fn project_view_and_metrics_fold_events_and_ledger() {
        let mut row = promoted(1, 1, 0.9606, "asg-glass/measure_alert@aaaaaaaa");
        row.live_baseline = Some(0.71);
        let mut hb = LiveObservation::new(Some(1_799_000_000_000));
        hb.runtime = Some(RuntimeReport {
            sdk_version: "0.9.8".into(),
            loaded: true,
            champion_generation: 1,
            schema_hash: "0x0000000000000051".into(),
            obs_dim: 204,
            total_steps: 1234,
            active_entities: 17,
            reloads: 2,
            val_score: Some(0.96),
            drift: Some(DriftPulse {
                samples_observed: 500,
                nan_or_inf_slots: 0,
                dropout_slots: 0,
                unexpected_active_slots: 0,
                sigma_drift_slots: 1,
                max_z_score: 6.5,
                worst_slot: 28,
                tripped_mask: 1 << 28,
                alarm: true,
            }),
            reward_join: Some(RewardJoinPulse {
                decisions_logged: 100,
                rewards_joined: 80,
                joined_rate: 0.8,
            }),
        });
        hb.metrics = vec![RuntimeMetric {
            key: "revenue.forecast_mape".into(),
            label: "Revenue forecast MAPE".into(),
            value: 0.12,
            prev_value: Some(0.14),
            unit: "ratio".into(),
            direction: Direction::LowerIsBetter,
            primary: false,
            regime: None,
        }];
        hb.checks = vec![HealthCheck {
            name: "runtime.feature_drift".into(),
            status: HealthStatus::Fail,
            detail: "1 slot tripped".into(),
        }];
        hb.capabilities = vec![CapabilityPulse {
            id: "measure_alert".into(),
            mode: CapabilityMode::Shadow,
            armed: false,
            recent_proposals: 3,
            outcome_count: 40,
            mean_reward: Some(0.2),
            reward_lcb: Some(0.05),
            arm_ready: false,
            last_proposed_ms: 1_799_999_000_000,
            last_proposal: Some("text customer".into()),
        }];
        let mut eval = EvalReport::new(
            "asg-glass",
            "Squeegee",
            "gen1-eval",
            EvalKind::Lockbox,
            1_800_000_000_000,
        );
        eval.rows = vec![row.clone()];
        eval.observed = Some(hb.clone());
        eval.validate().unwrap();
        assert_eq!(EvalReport::from_json(&eval.to_json()).unwrap(), eval);
        let mut over = eval.clone();
        over.observed.as_mut().unwrap().checks = vec![hb.checks[0].clone(); MAX_CHECKS + 1];
        assert_eq!(over.validate().unwrap_err().field, "checks");
        let mut foreign = eval.clone();
        foreign.rows[0].project = "quant".into();
        assert_eq!(foreign.validate().unwrap_err().field, "rows");

        let mut champ = ChampionInstalled::new(
            "asg-glass",
            "Squeegee",
            1,
            "abababababababababababababababababababababababababababababababab",
            1_800_000_100_000,
        );
        champ.host = Some("aspen-006".into());
        champ.validate().unwrap();
        assert_eq!(
            ChampionInstalled::from_json(&champ.to_json()).unwrap(),
            champ
        );

        let flip = CapabilityModeChanged {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms: 1_800_000_200_000,
            project: "asg-glass".into(),
            model: "Squeegee".into(),
            capability: "measure_alert".into(),
            write_flag: Some("ENABLE_MEASURE_ALERT_SMS".into()),
            from_mode: Some(CapabilityMode::Shadow),
            to_mode: CapabilityMode::Armed,
            armed: true,
            from_live_status: Some(LiveStatus::Shadow),
            to_live_status: Some(LiveStatus::Live),
            actor: Some("harrison".into()),
            reason: None,
        };
        flip.validate().unwrap();
        let mut run = RunEvent::new(
            "asg-glass",
            "Squeegee",
            "job-7",
            RunPhase::Finished,
            "train",
            1_799_999_000_000,
        );
        run.validate().unwrap();
        run.config = Some(crate::TrainJobSpec::wt02_default("asg-glass", 1).to_json());
        run.manifest = Some(manifest());
        run.artifacts = vec![ArtifactRef {
            bucket: None,
            key: blob_key("abababababababababababababababababababababababababababababababab"),
            sha256: "abababababababababababababababababababababababababababababababab".into(),
            bytes: 1024,
            kind: ArtifactKind::Model,
        }];
        let mut local = run.clone();
        local.artifacts[0].key = "/Users/x/candidate.wrl6".into();
        assert_eq!(local.validate().unwrap_err().field, "key");
        run.validate().unwrap();
        let mut bad_cfg = run.clone();
        bad_cfg.config = Some(r#"{"mode":"wt02","wt02":{"hiddn":1}}"#.into());
        assert_eq!(bad_cfg.validate().unwrap_err().field, "hiddn");
        assert_eq!(RunEvent::from_json(&run.to_json()).unwrap(), run);

        let m = manifest();
        let rows = [row];
        let flips = [flip];
        let v = project_view(
            "asg-glass",
            "Squeegee",
            &ProjectInputs {
                manifest: Some(&m),
                last_eval: Some(&eval),
                champion: Some(&champ),
                mode_changes: &flips,
                rows: &rows,
            },
        );
        assert_eq!(v.serving_generation, Some(1));
        assert_eq!((v.experiments, v.runs), (1, Some(1)));
        let mut first = rows[0].clone();
        first.job_id = Some("job-1".into());
        let mut same_job = first.clone();
        same_job.capability = "other_head".into();
        let mut other_job = first.clone();
        other_job.job_id = Some("job-2".into());
        let mut failed = first.clone();
        failed.job_id = None;
        failed.run_id = Some("job-job-2".into());
        failed.verdict = Some(Verdict::Failed);
        let three = [first, same_job, other_job, failed];
        let counted = project_view(
            "asg-glass",
            "Squeegee",
            &ProjectInputs {
                rows: &three,
                ..ProjectInputs::default()
            },
        );
        assert_eq!(
            (counted.experiments, counted.runs, counted.promoted),
            (4, Some(2), 2),
            "rows per head, runs per job"
        );
        assert_eq!(
            v.champion_sha256.as_deref(),
            Some("abababababababababababababababababababababababababababababababab")
        );
        assert_eq!(
            v.capabilities[0].mode,
            CapabilityMode::Armed,
            "latest flip wins"
        );
        assert!(v.capabilities[0].armed);
        assert_eq!(
            (v.generation, v.generation_name.as_str()),
            (1, "Squeegee Gen 1")
        );
        let c = &v.capabilities[0];
        assert_eq!(c.beats_live_path, Some(true));
        assert_eq!(c.outcome_count, 40);
        assert!(c.primary);
        assert_eq!(ProjectView::from_json(&v.to_json()).unwrap(), v);

        let text = render_metrics(&[v]);
        assert_eq!(text.matches("# HELP ").count(), 29);
        assert!(text.contains(
            "# HELP watt_rl_runs_total Distinct training jobs in the ledger.
# TYPE watt_rl_runs_total counter
"
        ));
        assert!(text.contains("watt_rl_capability_armed{project=\"asg-glass\",model=\"Squeegee\",capability=\"measure_alert\"} 1
"));
        assert!(text.contains("# TYPE watt_rl_project_elo gauge"));
        assert!(text.contains(
            "watt_rl_capability_lockbox_score{project=\"asg-glass\",model=\"Squeegee\",capability=\"measure_alert\"} 0.9606"
        ));
        assert!(text.contains("watt_rl_capability_beats_live_path{"));
        assert!(text
            .contains("watt_rl_drift_tripped_slots{project=\"asg-glass\",model=\"Squeegee\"} 1"));
        assert!(text.contains(
            "watt_rl_metric{project=\"asg-glass\",model=\"Squeegee\",key=\"revenue.forecast_mape\"} 0.12"
        ));
        assert!(text.contains("watt_rl_check_status{project=\"asg-glass\",model=\"Squeegee\",check=\"runtime.feature_drift\"} 2"));
        assert!(text.contains("watt_rl_last_eval_timestamp_seconds{project=\"asg-glass\",model=\"Squeegee\"} 1800000000"));
        assert!(
            text.contains("watt_rl_serving_generation{project=\"asg-glass\",model=\"Squeegee\"} 1")
        );
        assert!(!text.contains("heartbeat"));
    }

    #[test]
    fn train_jobs_carry_a_validated_capability_manifest() {
        let mut job = crate::TrainJobSpec::wt02_default("asg-glass", 1);
        job.capability_manifest = Some(manifest());
        let back = crate::TrainJobSpec::from_json(&job.to_json()).unwrap();
        assert_eq!(back.capability_manifest, job.capability_manifest);
        let mut bad = manifest();
        bad.schema = 9;
        job.capability_manifest = Some(bad);
        let e = crate::TrainJobSpec::from_json(&job.to_json()).unwrap_err();
        assert_eq!((e.context, e.field.as_str()), ("manifest", "schema"));
    }
}

mod r2_truth {
    use crate::control::*;

    fn shard(name: &str, fill: char) -> LockboxShard {
        let sha: String = std::iter::repeat_n(fill, 64).collect();
        LockboxShard {
            name: name.into(),
            artifact: ArtifactRef {
                bucket: None,
                key: blob_key(&sha),
                sha256: sha,
                bytes: 10,
                kind: ArtifactKind::LockboxShard,
            },
        }
    }

    #[test]
    fn lockbox_manifests_and_refs_are_validated() {
        let m = LockboxManifest {
            schema: WIRE_SCHEMA_VERSION,
            version_id: "asg-glass/measure_alert@0a1b2c3d".into(),
            project: "asg-glass".into(),
            capability: "measure_alert".into(),
            split_def: "lockbox_days=14".into(),
            sealed_ms: 1,
            shards: vec![shard("2026-12-01.wt02", 'a'), shard("2026-12-02.wt02", 'b')],
        };
        m.validate().unwrap();
        assert_eq!(LockboxManifest::from_json(&m.to_json()).unwrap(), m);
        assert_eq!(
            lockbox_manifest_key(&m.version_id),
            "lockboxes/asg-glass/measure_alert@0a1b2c3d/manifest.json"
        );
        let mut bad = m.clone();
        bad.version_id = "asg-glass/other@0a1b2c3d".into();
        assert_eq!(bad.validate().unwrap_err().field, "version_id");
        let mut dup = m.clone();
        dup.shards[1].name = dup.shards[0].name.clone();
        assert!(dup.validate().is_err());

        // The lockbox cutoff (a champion's training cutoff): split_def first, else the earliest
        // `<start_ms:015>` shard, else unknown (day-named shards).
        assert_eq!(m.lockbox_from_ms(), None);
        let mut hourly = m.clone();
        hourly.shards = vec![
            shard("001796425200000.wt02", 'a'),
            shard("001796421600000.wt02", 'b'),
        ];
        assert_eq!(hourly.lockbox_from_ms(), Some(1_796_421_600_000));
        hourly.split_def =
            "days(lockbox>=0.15)|lockbox_from=1796436000000:power(entities)|val_from=1796400000000:fraction"
                .into();
        assert_eq!(hourly.lockbox_from_ms(), Some(1_796_436_000_000));
        for key in ["/tmp/x", "~/x", "a/../b", "s3://b/k", "C:\\x", ""] {
            let mut r = m.shards[0].artifact.clone();
            r.key = key.into();
            assert!(r.validate().is_err(), "{key:?}");
        }
        let mut r = m.shards[0].artifact.clone();
        r.sha256 = "ABC".into();
        assert_eq!(r.validate().unwrap_err().field, "sha256");

        let sha = "c".repeat(64);
        let mut c = ChampionInstalled::new("p", "m", 3, &sha, 1);
        c.artifact = Some(ArtifactRef {
            bucket: None,
            key: blob_key(&"d".repeat(64)),
            sha256: "d".repeat(64),
            bytes: 1,
            kind: ArtifactKind::Model,
        });
        assert_eq!(
            c.validate().unwrap_err().field,
            "artifact",
            "loaded bytes must match the R2 object"
        );
    }
}

#[test]
fn bitter_lesson_fields_follow_what_watt_train_trains() {
    let mut job = wt02_job();
    // watt-train 747ccea3 trains event tokens and the derived backbone (`--arch auto`).
    let c = job.wt02.as_mut().unwrap();
    c.event_tokens = true;
    c.arch = Some("auto".into());
    // `auto`'s recipe sets its width and depth; `ssl_weight` is MinGRU-only (`BACKBONES`).
    (c.hidden, c.layers, c.ssl_weight) = (None, None, None);
    c.latency_budget_us = Some(500);
    c.event_entity = Some(true);
    let args = job.to_cli_args().unwrap().join(" ");
    for flag in [
        "--event-tokens",
        "--arch auto",
        "--latency-budget-us 500",
        "--event-entity",
    ] {
        assert!(args.contains(flag), "missing `{flag}` in `{args}`");
    }
    // SSL next-event trains (watt-train 01ec3ab2); halting needs loops >= 2 (`REQUIRES`).
    job.wt02.as_mut().unwrap().ssl_next_event = true;
    job.wt02.as_mut().unwrap().halting = Some("pondernet".into());
    let e = job.validate().unwrap_err();
    assert!(
        e.message.contains("halting") && !e.message.contains("ssl_next_event"),
        "{e}"
    );
    job.wt02.as_mut().unwrap().loops = Some(2);
    job.validate().unwrap();
    // Event tokens and the multimodal tail are exclusive.
    let mut mm = wt02_job();
    mm.wt02.as_mut().unwrap().event_tokens = true;
    mm.wt02.as_mut().unwrap().mm_patch_dim = Some(32);
    assert_eq!(mm.validate().unwrap_err().field, "event_tokens");
}

mod meta_optimizer {
    use crate::control::*;
    use crate::meta::*;

    fn run(id: &str, hidden: u32, minutes: u64) -> RunEvent {
        let mut job = crate::TrainJobSpec::wt02_default("asg-glass", 1);
        job.wt02.as_mut().unwrap().hidden = Some(hidden);
        let mut r = RunEvent::new("asg-glass", "Squeegee", id, RunPhase::Finished, "train", 1);
        r.config = Some(job.to_json());
        r.duration_secs = Some(minutes * 60);
        r
    }

    fn promo(id: &str, ts: i64, outcome: PromotionOutcome, elo: f64) -> PromotionEvent {
        PromotionEvent {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms: ts,
            project: "asg-glass".into(),
            model: "Squeegee".into(),
            run_id: id.into(),
            job_id: None,
            outcome,
            verdict: Verdict::Held,
            generation: 1,
            display_name: "Squeegee Gen 1".into(),
            arch: "deltanet".into(),
            project_elo: elo,
            champion: None,
            capabilities: Vec::new(),
            capability_elos: Vec::new(),
            manifest: None,
        }
    }

    #[test]
    fn ledger_history_ranks_configs_like_past_wins_first() {
        // Wide models won twice; narrow ones never did.
        let runs = vec![
            run("a", 384, 30),
            run("b", 384, 30),
            run("c", 64, 30),
            run("d", 64, 30),
            run("e", 384, 30),
        ];
        let proms = vec![
            promo("a", 1, PromotionOutcome::Promoted, 1100.0),
            promo("c", 2, PromotionOutcome::RejectedDidNotBeatChampion, 1100.0),
            promo("b", 3, PromotionOutcome::Promoted, 1140.0),
            promo("d", 4, PromotionOutcome::RejectedDidNotBeatChampion, 1140.0),
        ];
        let hist = outcomes_from_events(&runs, &proms);
        assert_eq!(hist.len(), 5);
        let b = hist.iter().find(|h| h.run_id == "b").unwrap();
        assert!(
            b.beat && (b.elo_delta - 40.0).abs() < 1e-9,
            "Elo delta vs the previous promotion"
        );
        assert!(
            !hist.iter().find(|h| h.run_id == "e").unwrap().beat,
            "unmatched run = no win"
        );

        let wide = features_from_job(
            &{
                let mut j = crate::TrainJobSpec::wt02_default("asg-glass", 1);
                j.wt02.as_mut().unwrap().hidden = Some(384);
                j
            },
            None,
        );
        let mut narrow = wide.clone();
        narrow.hidden = Some(64);
        let ranked = rank_candidates(&hist, &[narrow, wide]);
        assert_eq!(ranked[0].index, 1, "the config like past wins ranks first");
        assert!(ranked[0].p_beat > ranked[1].p_beat);
        assert!(ranked.iter().all(|c| c.p_beat > 0.0 && c.p_beat < 1.0));
        // At equal odds, the cheaper config wins per GPU-minute.
        let cheap = ExperimentOutcome {
            gpu_minutes: 5.0,
            ..hist[0].clone()
        };
        let pricey = ExperimentOutcome {
            gpu_minutes: 50.0,
            ..hist[0].clone()
        };
        let one = rank_candidates(
            std::slice::from_ref(&cheap),
            std::slice::from_ref(&cheap.features),
        );
        let two = rank_candidates(
            std::slice::from_ref(&pricey),
            std::slice::from_ref(&pricey.features),
        );
        assert!(one[0].score > two[0].score);
        assert_eq!(
            CandidateScore::from_json(&ranked[0].to_json()).unwrap(),
            ranked[0]
        );
        let cold = rank_candidates(&[], &[ranked_feature()]);
        assert!(
            (cold[0].p_beat - 0.5).abs() < 1e-9,
            "empty ledger: the vague Beta(1, 1), not a hand-set Beta(1, 3)"
        );
        // No win measured: the gain is the vague constant 1 (not a hand median of 20), so the
        // score ranks P(beat) per minute; no cost logged: minutes are the vague 1 (not 30).
        assert_eq!((cold[0].expected_elo_gain, cold[0].gpu_minutes), (1.0, 1.0));
        assert_eq!(cold[0].prior_weight, Some(2.0));
    }

    fn outcome(id: &str, hidden: u32, beat: bool, elo: f64, minutes: f64) -> ExperimentOutcome {
        let mut f = ranked_feature();
        f.hidden = Some(hidden);
        ExperimentOutcome {
            run_id: id.into(),
            features: f,
            beat,
            elo_delta: elo,
            gpu_minutes: minutes,
        }
    }

    /// PRIOR_WEIGHT 4, Beta(1, 3), median win 20 and mean cost 30 are gone: each prior is fitted
    /// on the ledger (empirical Bayes), the vague one only for an empty ledger.
    #[test]
    fn priors_are_fitted_on_the_ledger() {
        let label = |h: &ExperimentOutcome| Some(f64::from(u8::from(h.beat)));
        assert_eq!(fit_prior(&[], Prior::UNIFORM, label), Prior::UNIFORM);
        // Config predicts the outcome (wide wins, narrow fails): little shrinkage.
        let split: Vec<ExperimentOutcome> = (0..20)
            .map(|i| {
                outcome(
                    &format!("s{i}"),
                    if i % 2 == 0 { 512 } else { 32 },
                    i % 2 == 0,
                    0.0,
                    1.0,
                )
            })
            .collect();
        // Config says nothing (every config wins half the time): strong shrinkage to the pool.
        let noise: Vec<ExperimentOutcome> = (0..20)
            .map(|i| {
                outcome(
                    &format!("n{i}"),
                    if i % 4 < 2 { 512 } else { 32 },
                    i % 2 == 0,
                    0.0,
                    1.0,
                )
            })
            .collect();
        let (ps, pn) = (
            fit_prior(&split, Prior::UNIFORM, label),
            fit_prior(&noise, Prior::UNIFORM, label),
        );
        assert!(ps.weight < pn.weight, "{ps:?} vs {pn:?}");
        assert!((ps.mean - 0.5).abs() < 1e-9 && (pn.mean - 0.5).abs() < 1e-9);
        // A ledger of failures pulls the pooled mean toward 0 (no hand 1/4).
        let fails: Vec<ExperimentOutcome> = (0..30)
            .map(|i| outcome(&format!("f{i}"), 64, false, 0.0, 1.0))
            .collect();
        let pf = fit_prior(&fails, Prior::UNIFORM, label);
        assert!((pf.mean - 1.0 / 32.0).abs() < 1e-9, "{pf:?}");
        // Wins and costs: the fitted means, not 20 and 30.
        let mut hist = fails.clone();
        hist.push(outcome("w1", 64, true, 40.0, 7.0));
        hist.push(outcome("w2", 64, true, 60.0, 7.0));
        let r = rank_candidates(&hist, &[ranked_feature()])[0].clone();
        assert!(
            r.expected_elo_gain > 30.0 && r.expected_elo_gain < 60.0,
            "{r:?}"
        );
        assert!(
            (r.gpu_minutes - 1.0).abs() > 1e-6 && r.gpu_minutes < 7.0,
            "{r:?}"
        );
        assert!(r.prior_weight.is_some_and(|w| w > 0.0));
    }

    fn ranked_feature() -> ConfigFeatures {
        features_from_job(&crate::TrainJobSpec::wt02_default("p", 1), Some(1_000_000))
    }
}

mod asg_endpoint_contract {
    use crate::control::*;

    #[test]
    fn proposals_eval_samples_and_dashboard_keys() {
        assert!(is_dashboard_key("measure_alert.would_alert_rate"));
        assert!(is_dashboard_key("llm.health"));
        for bad in ["feature_drift", "LLM.health", "a..b", "a.b-c", ""] {
            assert!(!is_dashboard_key(bad), "{bad:?}");
        }
        let mut obs = LiveObservation::new(None);
        obs.checks.push(HealthCheck {
            name: "feature_drift".into(),
            status: HealthStatus::Ok,
            detail: String::new(),
        });
        assert_eq!(obs.validate().unwrap_err().field, "checks.name");

        let mut p = ProposalEvent {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms: 1,
            project: "asg-glass".into(),
            model: "Squeegee".into(),
            capability: "measure_alert".into(),
            proposal_id: "conv-9:alert".into(),
            entity_ref: Some("conv-9".into()),
            summary: "Text customer to book a measure".into(),
            payload: Some("{\"channel\":\"sms\"}".into()),
            policy_score: Some(0.82),
            decision_seq: Some(77),
            mode: CapabilityMode::Shadow,
        };
        p.validate().unwrap();
        assert_eq!(ProposalEvent::from_json(&p.to_json()).unwrap(), p);
        p.payload = Some("x".repeat(MAX_PROPOSAL_PAYLOAD + 1));
        assert_eq!(p.validate().unwrap_err().field, "payload");

        let o = ProposalOutcomeEvent {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms: 2,
            project: "asg-glass".into(),
            model: "Squeegee".into(),
            capability: "measure_alert".into(),
            proposal_id: "conv-9:alert".into(),
            label: Some("approve".into()),
            reward: Some(1.0),
            reviewer: Some("ops".into()),
        };
        o.validate().unwrap();

        let row = EvalSample {
            capability: "measure_alert".into(),
            entity_ref: "conv-9".into(),
            customer: Some("Acme".into()),
            prediction: 0.91,
            label: Some(1.0),
            baseline: Some(0.0),
            comparison: Some("model_only".into()),
            review_url: Some("https://asg.example/review/conv-9".into()),
        };
        assert_eq!(EvalSample::from_json(&row.to_json()).unwrap(), row);
    }
}

mod plan {
    use crate::control::*;
    use crate::meta::*;

    fn art(kind: ArtifactKind) -> ArtifactRef {
        ArtifactRef {
            bucket: None,
            key: format!("blobs/sha256/{}", "a".repeat(64)),
            sha256: "a".repeat(64),
            bytes: 10,
            kind,
        }
    }

    pub(super) fn dataset() -> DatasetEvent {
        DatasetEvent {
            schema: WIRE_SCHEMA_VERSION,
            ts_ms: 1,
            project: "asg-glass".into(),
            model: "Squeegee".into(),
            version_id: "0123456789abcdef".into(),
            manifest_url: "r2://asg-glass/datasets/0123456789abcdef/manifest.json".into(),
            manifest: art(ArtifactKind::Dataset),
            lockbox_version_id: "squeegee@0123abcd".into(),
            lockbox: art(ArtifactKind::Lockbox),
            n_records: 90_433,
            n_train: 70_000,
            n_val: 10_433,
            n_lockbox: 10_000,
            val_from_ms: 5,
            n_entities: 4_000,
            heads: vec![
                "alert".into(),
                "intro".into(),
                "missed_call".into(),
                "spam".into(),
            ],
            obs_dim: 204,
            emb_dim: 128,
            schema_hash: "00ff".into(),
            first_ts_ms: 0,
            last_ts_ms: 9,
            capability_manifest: None,
            spec_version: None,
            spec_ref: Some("r2://blobs/sha256/spec".into()),
        }
    }

    #[test]
    fn no_student_when_the_teacher_is_on_another_event_schema() {
        let d = dataset();
        let base = base_job(&d, Some(50_000));
        let fresh = base.wt02.as_ref().unwrap().schema_hash.clone().unwrap();
        let students = |hash: Option<&str>| {
            plan_with(
                &base,
                &[],
                Some(&d),
                PlanInputs {
                    teacher_checkpoint: Some("r2://ckpt"),
                    teacher_schema_hash: hash,
                    ..PlanInputs::default()
                },
            )
            .iter()
            .filter(|p| Feature::of(&p.job) == Some(Feature::Distill))
            .count()
        };
        assert_eq!(
            students(Some(&fresh)),
            1,
            "same schema: the student is planned"
        );
        assert_eq!(students(None), 1, "unknown: as before");
        assert_eq!(
            students(Some("1")),
            0,
            "teacher on another schema: no student"
        );
    }

    #[test]
    fn over_budget_uses_the_step_estimate_not_any_budget() {
        use crate::meta::{job_step_us, over_budget};
        let d = dataset();
        let mut job = base_job(&d, Some(50_000));
        let c = job.wt02.as_mut().unwrap();
        (c.hidden, c.layers, c.attn_window) = (Some(192), Some(2), None);
        let us = job_step_us(&job, None).unwrap();
        assert!(us > 0.0 && us < 50_000.0, "{us}");
        assert!(!over_budget(&job, None, 50_000), "h192 L2 fits 50 ms");
        assert!(!over_budget(&job, None, 1_000_000));
        assert!(over_budget(&job, None, 1), "a 1 µs budget holds it");
        // Sizes left to the trainer: the recipe for n_records; unknown without it.
        let c = job.wt02.as_mut().unwrap();
        (c.hidden, c.layers) = (None, None);
        assert!(job_step_us(&job, Some(688)).is_some());
        assert!(job_step_us(&job, None).is_none());
        assert!(
            over_budget(&job, None, 1_000_000),
            "unknown size needs a student"
        );
    }

    #[test]
    fn only_the_student_distills_in_a_packed_job() {
        use crate::meta::{pack, PlannedJob};
        let d = dataset();
        let base = base_job(&d, Some(50_000));
        let plan = plan_with(
            &base,
            &[],
            Some(&d),
            PlanInputs {
                teacher_checkpoint: Some("r2://bucket/teacher.wrl6"),
                ..PlanInputs::default()
            },
        );
        let student = plan
            .iter()
            .find(|p| Feature::of(&p.job) == Some(Feature::Distill))
            .expect("a student");
        let others: Vec<&PlannedJob> = plan
            .iter()
            .filter(|p| p.job.wt02.as_ref().unwrap().distill_from.is_none())
            .take(2)
            .collect();
        // The student first: before the fix it became the base and every candidate distilled.
        let picked = [student, others[0], others[1]];
        let packed = pack(&picked).expect("packs");
        let jobs = packed.candidate_jobs();
        let distilling = jobs
            .iter()
            .filter(|j| j.wt02.as_ref().unwrap().distill_from.is_some())
            .count();
        assert_eq!(distilling, 1, "only the student distills");
        assert!(
            packed.wt02.as_ref().unwrap().distill_from.is_none(),
            "the base distills from nothing"
        );
    }

    #[test]
    fn candidate_names_never_nest_lineage() {
        let d = dataset();
        let mut base = base_job(&d, None);
        base.name = "watt-meta-c17-student-packed#c16-larger-packed#c13-moe-packed-try".into();
        let root = base_job(&d, None).name;
        for p in plan_with(&base, &[], Some(&d), PlanInputs::default()) {
            assert!(
                !p.job.name.contains("packed") && !p.job.name.contains('#'),
                "{}",
                p.job.name
            );
            assert!(
                p.job.name.starts_with("watt-meta-c") || p.job.name.starts_with(&root),
                "{}",
                p.job.name
            );
        }
    }

    /// `(name, selected, propensity)` per candidate of a [`candidate_set_json`] document.
    fn set_items(doc: &str) -> Vec<(String, bool, Option<f64>)> {
        use crate::json::Value;
        let Value::Arr(items) = crate::json::parse(doc).unwrap() else {
            panic!("array")
        };
        items
            .iter()
            .map(|it| {
                let Value::Obj(f) = it else { panic!("object") };
                let get = |k: &str| f.iter().find(|(n, _)| n == k).map(|(_, v)| v);
                assert!(get("features").is_some() && get("score").is_some());
                let Some(Value::Str(name)) = get("name") else {
                    panic!("name")
                };
                let q = match get("propensity") {
                    Some(Value::Num(q)) => q.parse::<f64>().ok(),
                    _ => None,
                };
                (
                    name.clone(),
                    matches!(get("selected"), Some(Value::Bool(true))),
                    q,
                )
            })
            .collect()
    }

    #[test]
    fn every_pick_carries_the_sweeps_candidate_set() {
        let d = dataset();
        let plan = plan_with(&base_job(&d, None), &[], Some(&d), PlanInputs::default());
        let budget = SweepBudget {
            max_jobs: 8,
            seed: 7,
        };
        let picks = select_logged(&plan, budget);
        let sets = candidate_sets_json(&plan, budget);
        assert_eq!(sets.len(), picks.len());
        let doc = candidate_set_json(&plan, budget);
        for ((name, d), p) in sets.iter().zip(&picks) {
            assert_eq!(name, &p.job.name);
            // Every slot is drawn from the same posterior: one document.
            assert_eq!(d, &doc);
            let mine = set_items(d)
                .into_iter()
                .find(|(n, _, _)| n == name)
                .unwrap();
            assert!(mine.1, "{name} selected");
            assert!(
                (mine.2.unwrap() - p.propensity.unwrap()).abs() < 1e-12,
                "{name}"
            );
        }
    }

    #[test]
    fn a_sixteen_slot_sweep_selects_distinct_configs_and_packs() {
        use crate::meta::{pack, select_logged, trains_as, SweepBudget};
        let d = dataset();
        let base = base_job(&d, None);
        let plan = plan_with(&base, &[], Some(&d), PlanInputs::default());
        let budget = SweepBudget {
            max_jobs: 16,
            ..SweepBudget::default()
        };
        let picked = select_logged(&plan, budget);
        assert_eq!(
            picked.len(),
            plan.len().min(16),
            "every distinct config up to 16"
        );
        for (i, a) in picked.iter().enumerate() {
            for b in &picked[i + 1..] {
                assert!(
                    !trains_as(&a.job, &b.job),
                    "{} = {}",
                    a.job.name,
                    b.job.name
                );
            }
        }
        let refs: Vec<&_> = picked.iter().collect();
        assert!(
            picked.len() < 2 || pack(&refs).is_some(),
            "{} candidates pack",
            picked.len()
        );
    }

    #[test]
    fn plan_never_builds_the_same_job_twice() {
        let d = dataset();
        let base = base_job(&d, Some(50_000));
        let plan = plan_with(&base, &[], Some(&d), PlanInputs::default());
        for (i, a) in plan.iter().enumerate() {
            for b in &plan[i + 1..] {
                assert!(
                    !crate::meta::trains_as(&a.job, &b.job),
                    "{} and {} train the same model",
                    a.job.name,
                    b.job.name
                );
            }
        }
    }

    #[test]
    fn plan_refreshes_dataset_fields_on_an_incumbent_base() {
        let d = dataset();
        let mut old = base_job(&d, Some(50_000));
        if let Some(c) = old.wt02.as_mut() {
            c.obs_dim = Some(23);
            c.head_names = Some("a,b,c".into());
            c.schema_hash = Some("1".into());
            c.spec = Some("r2://old-spec".into());
        }
        let fresh = base_job(&d, Some(50_000)).wt02.unwrap();
        for p in plan(&old, &[], Some(&d)) {
            let c = p.job.wt02.as_ref().unwrap();
            assert_eq!(
                (&c.obs_dim, &c.head_names, &c.schema_hash, &c.spec),
                (
                    &fresh.obs_dim,
                    &fresh.head_names,
                    &fresh.schema_hash,
                    &fresh.spec
                ),
                "{}: the dataset's schema, not the incumbent's",
                p.job.name
            );
        }
    }

    #[test]
    fn outcomes_from_rows_folds_mc_ledger_rows_per_job() {
        use crate::control::{Direction, LedgerKind, LedgerRow, Verdict};
        use crate::meta::outcomes_from_rows;
        let job = base_job(&dataset(), None).to_json();
        let row = |job_id: &str, cap: &str, ts: i64, v: Verdict, elo: Option<f64>| {
            let mut r = LedgerRow::new(LedgerKind::Experiment, "watt-meta", "Meta", cap);
            r.ts_ms = ts;
            r.job_id = Some(job_id.into());
            r.generation = Some(1);
            r.experiment_seq = Some(ts as u64);
            r.verdict = Some(v);
            r.score = Some(0.6);
            r.baseline = Some(0.5);
            r.direction = Some(Direction::HigherIsBetter);
            r.intelligence_elo = elo;
            r.gpu_minutes = Some(3.0);
            r.rows = Some(40);
            r.job_spec = Some(job.clone());
            r
        };
        let mut no_job = row("x", "promoted", 1, Verdict::Rejected, None);
        no_job.job_spec = None;
        // `b` beats `a` on its lockbox (0.7 vs the incumbent rescored at 0.6) and carries no
        // `intelligence_elo` stamp: its gain is the fold's chain lift, not 0.
        let mut b = row("b", "promoted", 20, Verdict::Promoted, None);
        (b.score, b.incumbent_score) = (Some(0.7), Some(0.6));
        let rows = vec![
            no_job,
            row("a", "promoted", 10, Verdict::Promoted, Some(1067.0)),
            row("a", "elo_gain", 11, Verdict::Rejected, None),
            b,
            row("c", "promoted", 30, Verdict::Rejected, None),
        ];
        let o = outcomes_from_rows(&rows);
        let got: Vec<(&str, bool, f64)> = o
            .iter()
            .map(|x| (x.run_id.as_str(), x.beat, x.elo_delta))
            .collect();
        let lifts = crate::view::promotion_lifts(&rows);
        let lift_b = lifts.iter().find(|(r, _, _)| r.ts_ms == 20).unwrap().2;
        assert!(lift_b > 0.0, "{lift_b}");
        // The planner's target is the view's chain lift per promotion: `a` is the capability's
        // first (0), `b` the unstamped lift.
        assert_eq!(
            got,
            [("a", true, 0.0), ("b", true, lift_b), ("c", false, 0.0)]
        );
        // The lift is the chain's own step: the chain after `b` minus after `a`.
        let at = |n: usize| {
            let h = crate::view::elo_history("watt-meta", "Meta", &rows[..n]);
            h.chain("promoted").unwrap().chained_elo
        };
        assert!((at(4) - at(3) - lift_b).abs() < 1e-9);
        assert_eq!(o[0].gpu_minutes, 3.0);
        // Backfilled rows carry only an arch label.
        let mut backfill = row("old", "promoted", 40, Verdict::Rejected, None);
        backfill.job_spec = None;
        backfill.arch = Some("mingru-h384-l3-loops2-e12-lr0.002-heads6-x9".into());
        let o = outcomes_from_rows(&[backfill]);
        let f = &o[0].features;
        assert_eq!(
            (
                f.arch.as_deref(),
                f.hidden,
                f.layers,
                f.loops,
                f.epochs,
                f.lr
            ),
            (
                Some("mingru"),
                Some(384),
                Some(3),
                Some(2),
                Some(12),
                Some(0.002)
            )
        );
        assert!(crate::meta::ConfigFeatures::from_arch_label("h384-l3", None).is_none());
        let lab = |l: &str| crate::meta::ConfigFeatures::from_arch_label(l, None).unwrap();
        let p = lab("mingru-h384-l2-loops2-dt-ppo-obs204");
        assert_eq!(
            (p.mode.as_str(), p.hidden, p.loops),
            ("ppo_cabi", Some(384), Some(2))
        );
        let w = lab("wrl6_multihead (ClipWorldModel 128-dim, schema 0x63a8, MinGRU H=128 L=2)");
        assert_eq!(
            (w.arch.as_deref(), w.hidden, w.layers),
            (Some("mingru"), Some(128), Some(2))
        );
        let d = lab("deltanet-h256-l2-dh4-obs204");
        assert_eq!(
            (d.arch.as_deref(), d.hidden, d.layers),
            (Some("deltanet"), Some(256), Some(2))
        );
        assert_eq!(lab("deltanet").hidden, None);
        assert_eq!(o[0].features.n_records, Some(40));
    }

    #[test]
    fn dataset_event_roundtrips_and_checks_counts() {
        let d = dataset();
        d.validate().unwrap();
        assert_eq!(DatasetEvent::from_json(&d.to_json()).unwrap(), d);
        let mut bad = d.clone();
        bad.n_val += 1;
        assert_eq!(bad.validate().unwrap_err().field, "n_records");
        let mut bad = d;
        bad.manifest_url = "https://x".into();
        assert_eq!(bad.validate().unwrap_err().field, "manifest_url");
    }

    #[test]
    fn base_job_is_fully_derived_and_valid() {
        let job = base_job(&dataset(), Some(1000));
        job.validate().unwrap();
        let c = job.wt02.as_ref().unwrap();
        assert_eq!(
            (c.hidden, c.layers, c.deltanet_heads, c.epochs),
            (Some(224), Some(4), Some(7), Some(14))
        );
        assert_eq!(
            c.head_names.as_deref(),
            Some("alert,intro,missed_call,spam")
        );
        assert_eq!(c.act_dim.as_deref(), Some("2,2,2,2"));
        assert_eq!(c.event_tokens, wt02_supports("event_tokens"));
        assert!(c.ssl_next_event == wt02_supports("ssl_next_event"));
        assert_eq!(
            job.dataset_manifest_url.as_deref(),
            Some(dataset().manifest_url.as_str())
        );
        // Tight latency shrinks the backbone through the same recipe.
        let tight = base_job(&dataset(), Some(100));
        assert!(tight.wt02.unwrap().hidden.unwrap() < 224);
    }

    #[test]
    fn plan_toggles_optional_blocks() {
        let d = dataset();
        let base = base_job(&d, None);
        let planned = plan(&base, &[], Some(&d));
        let f0 = features_from_job(&base, Some(d.n_records));
        assert!(
            planned
                .iter()
                .any(|p| p.features.moe_experts.is_some() != f0.moe_experts.is_some()),
            "MoE on/off"
        );
        assert!(
            planned
                .iter()
                .any(|p| p.features.attn_every.is_some() != f0.attn_every.is_some()),
            "SWA on/off"
        );
        assert!(
            planned.iter().any(|p| p.features.loops != f0.loops),
            "loops on/off"
        );
        assert!(
            planned.iter().any(|p| p.features.hidden > f0.hidden),
            "a larger candidate"
        );
        assert!(!f0.halting, "halting starts off");
        // Halting needs loops >= 2 (`REQUIRES`): at the base's loops 1 the arm turns loops on
        // at the table's minimum, a distinct job.
        assert!(f0.loops.unwrap_or(1) < 2);
        let min = super::canonical::halting_loops_min();
        let halt = planned
            .iter()
            .find(|p| p.features.halting)
            .expect("halting on");
        let hc = halt.job.wt02.as_ref().unwrap();
        assert_eq!(
            (hc.halting.as_deref(), hc.vod_head, hc.loops),
            (Some("pondernet"), true, Some(min))
        );
        // A base above the minimum keeps its loops.
        let mut looped = base.clone();
        looped.wt02.as_mut().unwrap().loops = Some(4);
        let planned_looped = plan(&looped, &[], Some(&d));
        let halt = planned_looped
            .iter()
            .find(|p| p.features.halting)
            .expect("halting on");
        assert_eq!(halt.job.wt02.as_ref().unwrap().loops, Some(4));
        let mut bad = base.clone();
        let bc = bad.wt02.as_mut().unwrap();
        bc.arch = Some("mingru".into());
        bc.halting = Some("pondernet".into());
        assert_eq!(bad.validate().unwrap_err().field, "halting");
        let curve: Vec<CurvePoint> = (0..100)
            .map(|e| CurvePoint {
                epoch: e,
                train_loss: 1.0,
                val_metric: None,
                wall_secs: None,
            })
            .collect();
        let thin = thin_curve(&curve);
        assert_eq!(thin.len(), MAX_CURVE_POINTS);
        assert_eq!((thin[0].epoch, thin[MAX_CURVE_POINTS - 1].epoch), (0, 99));
        for p in &planned {
            p.job.validate().unwrap();
        }
        // Distillation: the student is latency-bound and points at the teacher.
        let s = student_of(
            &base,
            "r2://asg-glass/teacher.safetensors",
            d.n_records,
            100,
            Available { simulator: true },
        );
        let c = s.wt02.as_ref().unwrap();
        assert_eq!(
            c.distill_from.as_deref(),
            Some("r2://asg-glass/teacher.safetensors")
        );
        assert!(c.hidden.unwrap() < base.wt02.as_ref().unwrap().hidden.unwrap());
        s.validate().unwrap();
    }

    #[test]
    fn plan_ranks_valid_jobs_and_roundtrips() {
        let d = dataset();
        let base = base_job(&d, None);
        let planned = plan(&base, &[], Some(&d));
        assert!(planned.len() >= 8, "{}", planned.len());
        for p in &planned {
            p.job.validate().unwrap();
            if let Some(h) = p
                .features
                .hidden
                .filter(|_| p.features.arch.as_deref() == Some("deltanet"))
            {
                assert_eq!(h % 32, 0);
                assert_eq!(
                    p.job.wt02.as_ref().unwrap().deltanet_heads,
                    Some(crate::recipe::heads_for(h as usize) as u32)
                );
            }
        }
        let mingru = planned
            .iter()
            .find(|p| p.features.arch.as_deref() == Some("mingru"))
            .expect("recurrent alternative");
        let m = mingru.job.wt02.as_ref().unwrap();
        assert_eq!(
            (m.hidden, m.layers, m.loops, m.deltanet_heads),
            (Some(384), Some(2), Some(2), None)
        );
        let back = parse_plan(&plan_to_json(&planned)).unwrap();
        assert_eq!(back, planned);
        assert!(parse_plan("[{\"job\":{},\"x\":1}]").is_err());

        let picked = select(&planned, SweepBudget::default());
        assert!(!picked.is_empty() && picked.len() <= 4);
        // No spend cap (the deleted 240 GPU-minute budget): K slots, K picks.
        let one = select(
            &planned,
            SweepBudget {
                max_jobs: 1,
                ..SweepBudget::default()
            },
        );
        assert_eq!(one.len(), 1);

        let mut twin = planned[0].clone();
        twin.job.name.push_str("-twin");
        let dup = [planned[0].clone(), twin, planned[1].clone()];
        let free = SweepBudget::default();
        let picked = select(&dup, free);
        assert_eq!(picked.len(), 2, "a byte-identical job runs once");
        assert_eq!(picked[1].job.name, planned[1].job.name);
        for (i, a) in picked.iter().enumerate() {
            for b in &picked[i + 1..] {
                let mut x = a.job.clone();
                x.name.clone_from(&b.job.name);
                assert_ne!(x, b.job);
            }
        }
    }

    /// watt-meta-like: 250 records, 50 ms budget, a MinGRU champion with a checkpoint. The sweep
    /// runs the top candidate plus one job each for distill, MoE and larger, all valid.
    pub(super) const WATT_META_CKPT: &str = "r2://watt-meta/runs/g3/candidate.wrl6";

    /// The watt-meta-like dataset, MinGRU incumbent and its plan (with a teacher checkpoint).
    pub(super) fn watt_meta() -> (DatasetEvent, crate::TrainJobSpec, Vec<PlannedJob>) {
        let mut d = dataset();
        d.project = "watt-meta".into();
        (d.n_records, d.n_train, d.n_val, d.n_lockbox) = (250, 200, 25, 25);
        d.validate().unwrap();
        let mut inc = base_job(&d, Some(50_000));
        inc.name = "watt-meta-g3".into();
        let c = inc.wt02.as_mut().unwrap();
        c.arch = Some("mingru".into());
        (c.hidden, c.layers, c.loops) = (Some(128), Some(2), Some(2));
        (c.deltanet_heads, c.attn_every, c.attn_window) = (None, None, None);
        (c.moe_experts, c.moe_top_k) = (None, None);
        inc.validate().unwrap();
        let inputs = PlanInputs {
            teacher_checkpoint: Some(WATT_META_CKPT),
            ..PlanInputs::default()
        };
        let planned = plan_with(&inc, &[], Some(&d), inputs);
        (d, inc, planned)
    }

    /// Every [`Feature`] candidate is planned and valid, but none has a reserved slot (the
    /// deleted `reserve_features`): Thompson draws each like any other candidate, so across
    /// sweeps each is sometimes picked and sometimes not.
    #[test]
    fn features_are_planned_but_never_reserved() {
        let (d, mut inc, planned) = watt_meta();
        let ckpt = WATT_META_CKPT;
        let inputs = PlanInputs {
            teacher_checkpoint: Some(ckpt),
            ..PlanInputs::default()
        };
        let get = |f: Feature| {
            let p = planned.iter().find(|p| Feature::of(&p.job) == Some(f));
            let p = p.unwrap_or_else(|| panic!("{f:?} planned"));
            p.job.validate().unwrap();
            assert!(p.job.name.ends_with(&format!("-{}", f.suffix())));
            p.job.wt02.clone().unwrap()
        };
        let m = get(Feature::Moe);
        assert_eq!(
            (
                m.arch.as_deref(),
                m.moe_experts,
                m.moe_top_k,
                m.deltanet_heads
            ),
            (Some("deltanet"), Some(4), Some(2), Some(2)),
            "explicit MoE needs deltanet; watt-train's auto refuses the flags"
        );
        let l = get(Feature::Larger);
        assert_eq!(
            (l.arch.as_deref(), l.hidden, l.loops),
            (Some("deltanet"), Some(256), Some(2)),
            "explicit: auto sets its own width"
        );
        let s = get(Feature::Distill);
        assert_eq!(
            (s.distill_from.as_deref(), s.latency_budget_us),
            (Some(ckpt), Some(50_000))
        );
        let sweeps: Vec<Vec<&PlannedJob>> = (0..64)
            .map(|seed| select(&planned, SweepBudget { max_jobs: 4, seed }))
            .collect();
        for f in Feature::ALL {
            let hit = sweeps
                .iter()
                .filter(|s| s.iter().any(|p| Feature::of(&p.job) == Some(f)))
                .count();
            assert!(0 < hit && hit < sweeps.len(), "{f:?}: {hit} of 64");
        }
        // Without a checkpoint or budget, no student.
        inc.wt02.as_mut().unwrap().latency_budget_us = None;
        let none = plan_with(&inc, &[], Some(&d), inputs);
        assert!(none
            .iter()
            .all(|p| Feature::of(&p.job) != Some(Feature::Distill)));
    }

    /// With a simulator every sweep plans both arms (the base with `sim` as it is and flipped),
    /// neither favoured and no slot reserved: Thompson reaches the sim arm, the lockbox decides.
    /// Without one no candidate has `sim` (an incumbent trained with `--sim` does not pass it
    /// on). A sim job packs and keeps its root; old `-sim` names read no feature.
    #[test]
    fn sim_on_and_off_are_both_planned_and_reachable() {
        let (d, inc, without) = watt_meta();
        let sim = |p: &PlannedJob| p.job.wt02.as_ref().unwrap().sim.is_some() || p.features.sim;
        assert!(!without.iter().any(sim));
        let mut sim_inc = inc.clone();
        sim_inc.wt02.as_mut().unwrap().sim = Some(true);
        let stripped = plan_with(&sim_inc, &[], Some(&d), PlanInputs::default());
        assert!(!stripped.iter().any(sim));
        let inputs = PlanInputs {
            teacher_checkpoint: Some(WATT_META_CKPT),
            simulator_available: true,
            ..PlanInputs::default()
        };
        let mut spec = crate::spec::tests::asg_spec();
        spec.simulator = Some(crate::spec::SimulatorDef {
            name: "sim".into(),
            reward_terms: vec!["r".into()],
            curriculum: vec![],
        });
        // A mingru base: the sim arm is the base with `--sim`, the off arm the base as it is.
        let planned = plan_with(&inc, &[], Some(&d), inputs);
        let arms: Vec<&PlannedJob> = planned.iter().filter(|p| sim(p)).collect();
        assert_eq!(arms.len(), 1, "exactly one sim arm");
        let arm = arms[0];
        assert!(arm.features.sim);
        let off = planned
            .iter()
            .find(|p| {
                p.features
                    == ConfigFeatures {
                        sim: false,
                        ..arm.features.clone()
                    }
            })
            .expect("the off arm");
        assert!(
            !trains_as(&arm.job, &off.job),
            "sim trains a different model"
        );
        assert!(arm.job.to_cli_args().unwrap().iter().any(|a| a == "--sim"));
        assert!(!off.job.to_cli_args().unwrap().iter().any(|a| a == "--sim"));
        for p in &planned {
            p.job.validate_for(&spec).unwrap();
        }
        // A sim incumbent: the flipped arm turns it off.
        let flipped = plan_with(&sim_inc, &[], Some(&d), inputs);
        assert!(flipped.iter().any(sim) && flipped.iter().any(|p| !sim(p)));
        // Reachable: Thompson draws the sim arm with a positive propensity on some seed.
        let drawn = (0..64).any(|seed| {
            select_logged(&planned, SweepBudget { max_jobs: 4, seed })
                .iter()
                .any(|p| sim(p) && p.propensity > Some(0.0))
        });
        assert!(drawn, "Thompson reaches the sim arm");
        // A deltanet base: the sim arm resolves to a MinGRU sim job (`REQUIRES`).
        let mut dn = base_job(&d, Some(50_000));
        dn.wt02.as_mut().unwrap().arch = Some("deltanet".into());
        let dn_plan = plan_with(&dn, &[], Some(&d), inputs);
        let dn_arms: Vec<&PlannedJob> = dn_plan.iter().filter(|p| sim(p)).collect();
        assert!(!dn_arms.is_empty(), "a sim arm on a deltanet base");
        for p in &dn_arms {
            let c = p.job.wt02.as_ref().unwrap();
            assert_eq!((c.arch.as_deref(), c.sim), (Some("mingru"), Some(true)));
        }
        for p in &dn_plan {
            p.job.validate_for(&spec).unwrap();
        }
        // It packs: the override carries the knob.
        let packed = pack(&[off, arm]).expect("packs");
        let o = &packed.wt02.as_ref().unwrap().candidates[1];
        assert_eq!(o.sim, Some(true));
        let back = crate::TrainJobSpec::from_json(&arm.job.to_json()).unwrap();
        assert_eq!(back.wt02.unwrap().sim, Some(true));
        // Old `-sim` names keep their root; no feature is read from them.
        assert_eq!(root_name("watt-meta-g3-c7-sim"), "watt-meta-g3");
        assert_eq!(Feature::of_name("job#c7-sim"), None);
    }

    /// #76: without a simulator (Mission Control's `simulator_available`, false when the spec
    /// has none) no path builds a `sim` job: no plan_with candidate, under any inputs and any
    /// sweep seed, no arm, no student. With one, the sim arm is reachable (a sim incumbent's).
    #[test]
    fn sim_is_off_on_every_path_without_a_simulator() {
        let (d, inc, _) = watt_meta();
        let none = Available::default();
        let sim = |j: &crate::TrainJobSpec| j.wt02.as_ref().is_some_and(|c| c.sim.is_some());
        let mut sim_inc = inc.clone();
        sim_inc.wt02.as_mut().unwrap().sim = Some(true);
        for teacher in [None, Some(WATT_META_CKPT)] {
            for act_teacher in [false, true] {
                let inputs = PlanInputs {
                    teacher_checkpoint: teacher,
                    act_teacher,
                    ..PlanInputs::default()
                };
                assert_eq!(inputs.available(), none);
                let planned = plan_with(&sim_inc, &[], Some(&d), inputs);
                assert!(!planned.iter().any(|p| sim(&p.job) || p.features.sim));
                for seed in 0..16 {
                    let picks = select_logged(&planned, SweepBudget { max_jobs: 4, seed });
                    assert!(!picks.iter().any(|p| sim(&p.job)), "seed {seed}");
                }
                // With the simulator the sim incumbent's config plans as it is.
                let with = PlanInputs {
                    simulator_available: true,
                    ..inputs
                };
                assert!(plan_with(&sim_inc, &[], Some(&d), with)
                    .iter()
                    .any(|p| sim(&p.job) && p.features.sim));
            }
        }
        // An arm, a decoded config and a student with `sim` on: off without a simulator.
        let mut f = features_from_job(&inc, Some(d.n_records));
        f.sim = true;
        assert!(!sim(&job_from_arm(&inc, &f, none).unwrap()));
        assert!(!sim(&job_from_features(&inc, &f, none)));
        let on = Available { simulator: true };
        assert!(sim(&job_from_arm(&inc, &f, on).unwrap()));
        assert!(sim(&job_from_features(&inc, &f, on)));
        assert!(!sim(&student_of(
            &sim_inc,
            WATT_META_CKPT,
            d.n_records,
            50_000,
            none
        )));
        assert!(sim(&student_of(
            &sim_inc,
            WATT_META_CKPT,
            d.n_records,
            50_000,
            on
        )));
    }

    /// #76: `validate_for` refuses `sim` when the spec declares no simulator.
    #[test]
    fn validate_for_refuses_sim_without_a_spec_simulator() {
        let (_, inc, _) = watt_meta();
        let mut spec = crate::spec::tests::asg_spec();
        spec.simulator = None;
        inc.validate_for(&spec).unwrap();
        let mut job = inc.clone();
        job.wt02.as_mut().unwrap().sim = Some(true);
        job.validate().unwrap();
        let e = job.validate_for(&spec).unwrap_err();
        assert_eq!(
            (e.field.as_str(), e.message.as_str()),
            ("sim", "the spec declares no simulator")
        );
        spec.simulator = Some(crate::spec::SimulatorDef {
            name: "sim".into(),
            reward_terms: vec!["r".into()],
            curriculum: vec![],
        });
        job.validate_for(&spec).unwrap();
    }

    #[test]
    fn act_teacher_knob_renders_its_flag_and_is_omitted_when_off() {
        let (_, inc, _) = watt_meta();
        let json = inc.to_json();
        assert!(
            !json.contains("no_act_teacher"),
            "default (teacher on) omitted"
        );
        assert!(!inc
            .to_cli_args()
            .unwrap()
            .iter()
            .any(|a| a == "--no-act-teacher"));
        let mut off = inc.clone();
        off.wt02.as_mut().unwrap().no_act_teacher = true;
        off.validate().unwrap();
        assert!(off
            .to_cli_args()
            .unwrap()
            .iter()
            .any(|a| a == "--no-act-teacher"));
        let back = crate::TrainJobSpec::from_json(&off.to_json()).unwrap();
        assert!(back.wt02.unwrap().no_act_teacher);
        // A planner dimension: the features read it, applying them writes it back.
        let f = features_from_job(&off, None);
        assert_eq!(f.act_teacher, Some(false));
        assert_eq!(features_from_job(&inc, None).act_teacher, Some(true));
        let mut on = off.clone();
        apply_features(
            &mut on,
            &features_from_job(&inc, None),
            Available { simulator: true },
        );
        assert!(!on.wt02.unwrap().no_act_teacher);
    }

    /// With an act teacher in the spec every sweep plans both arms (the base config with the
    /// teacher as the incumbent has it, and flipped), neither favoured: each is reachable.
    #[test]
    fn act_teacher_on_and_off_are_both_planned_and_reachable() {
        let (d, inc, without) = watt_meta();
        let off = |p: &PlannedJob| p.job.wt02.as_ref().unwrap().no_act_teacher;
        assert!(
            without.iter().all(|p| !off(p)),
            "no act teacher: no off arm"
        );
        let inputs = PlanInputs {
            teacher_checkpoint: Some(WATT_META_CKPT),
            act_teacher: true,
            ..PlanInputs::default()
        };
        let planned = plan_with(&inc, &[], Some(&d), inputs);
        let arms: Vec<&PlannedJob> = planned.iter().filter(|p| off(p)).collect();
        assert_eq!(arms.len(), 1, "exactly one off arm");
        let arm = arms[0];
        assert_eq!(arm.features.act_teacher, Some(false));
        let on = planned
            .iter()
            .find(|p| {
                p.features
                    == ConfigFeatures {
                        act_teacher: Some(true),
                        ..arm.features.clone()
                    }
            })
            .expect("the on arm");
        assert!(!trains_as(&arm.job, &on.job));
        assert!(arm
            .job
            .to_cli_args()
            .unwrap()
            .iter()
            .any(|a| a == "--no-act-teacher"));
        // An incumbent trained without the teacher: the flipped arm turns it back on.
        let mut inc_off = inc.clone();
        inc_off.wt02.as_mut().unwrap().no_act_teacher = true;
        let flipped = plan_with(&inc_off, &[], Some(&d), inputs);
        assert!(flipped.iter().any(|p| !off(p)) && flipped.iter().any(off));
        // Reachable: Thompson draws it for some seed (no reserved slot crowds it out).
        let budget = |seed| SweepBudget { max_jobs: 4, seed };
        assert!((0..64).any(|s| select_logged(&planned, budget(s)).iter().any(off)));
        // It packs: the override carries the knob.
        let packed = pack(&[on, arm]).expect("packs");
        let o = &packed.wt02.as_ref().unwrap().candidates[1];
        assert_eq!(o.no_act_teacher, Some(true));
        assert!(packed
            .candidate_jobs()
            .iter()
            .any(|j| j.wt02.as_ref().unwrap().no_act_teacher));
    }

    /// Thompson sampling replaces fixed ε / `Explore { eps, temperature }`: picks are
    /// deterministic per seed, every pick logs a Monte-Carlo slot probability in `(0, 1]`, the
    /// candidate set carries every candidate's (summing to 1), and the logged probabilities
    /// match the picks' empirical frequency across seeds.
    #[test]
    fn thompson_logs_monte_carlo_propensities_per_seed() {
        let (_, _, planned) = watt_meta();
        let budget = |seed| SweepBudget { max_jobs: 4, seed };
        let a = select_logged(&planned, budget(7));
        assert_eq!(
            a,
            select_logged(&planned, budget(7)),
            "same seed, same picks"
        );
        assert_eq!(a.len(), 4);
        let refs: Vec<&PlannedJob> = select(&planned, budget(7));
        for (r, l) in refs.iter().zip(&a) {
            assert_eq!((&r.job, r.propensity), (&l.job, None));
            let p = l.propensity.unwrap();
            assert!(p > 0.0 && p <= 1.0, "{p}");
        }
        let seeds: Vec<_> = (0..16)
            .map(|s| select_logged(&planned, budget(s)))
            .collect();
        assert!(
            seeds.iter().any(|b| *b != a),
            "other seeds pick differently"
        );

        let items = set_items(&candidate_set_json(&planned, budget(7)));
        assert_eq!(items.len(), planned.len());
        let sum: f64 = items.iter().map(|(_, _, q)| q.unwrap()).sum();
        assert!((sum - 1.0).abs() < 1e-9, "{sum}");
        assert_eq!(items.iter().filter(|(_, s, _)| *s).count(), a.len());

        // Empirical slot frequency over many sweeps vs the mean logged probability.
        let n = 400u64;
        let (mut freq, mut logged) = (vec![0.0; planned.len()], vec![0.0; planned.len()]);
        for seed in 0..n {
            let b = budget(seed);
            for p in select(&planned, b) {
                let i = planned.iter().position(|q| q.job == p.job).unwrap();
                freq[i] += 0.25 / n as f64;
            }
            for (l, (_, _, q)) in logged
                .iter_mut()
                .zip(set_items(&candidate_set_json(&planned, b)))
            {
                *l += q.unwrap() / n as f64;
            }
        }
        for (i, (f, l)) in freq.iter().zip(&logged).enumerate() {
            assert!((f - l).abs() < 0.02, "{i}: empirical {f} vs logged {l}");
        }
        assert!(!plan_to_json(&planned).contains("propensity"));
        assert_eq!(parse_plan(&plan_to_json(&a)).unwrap(), a);
    }

    /// `min_p_beat` (0.05) and the GPU-minute budget are gone: an unlikely or costly candidate
    /// is drawn less often, never excluded.
    #[test]
    fn no_candidate_is_filtered_by_a_threshold_or_spend_cap() {
        let (_, _, mut planned) = watt_meta();
        let last = planned.len() - 1;
        // Below the deleted 0.05 floor.
        planned[last].score.p_beat = 0.04;
        planned[last].score.score = planned[0].score.score * 0.04 / planned[0].score.p_beat;
        let (twin, costly) = (1, 2);
        planned[costly].score = planned[twin].score.clone();
        planned[costly].score.gpu_minutes *= 2.0;
        planned[costly].score.score /= 2.0;
        let hits = |i: usize| {
            (0..1000)
                .filter(|&seed| {
                    select(&planned, SweepBudget { max_jobs: 4, seed })
                        .iter()
                        .any(|p| p.job == planned[i].job)
                })
                .count()
        };
        let (weak, cheap, dear) = (hits(last), hits(twin), hits(costly));
        assert!(weak > 0, "p_beat 0.04 is still drawn");
        assert!(dear > 0 && dear < cheap, "costly {dear} vs cheap {cheap}");
    }

    /// The grind always gets data: a valid non-empty sweep on an empty ledger and on fixture
    /// ledgers, for every sweep size.
    #[test]
    fn the_planner_always_returns_a_valid_non_empty_sweep() {
        let d = dataset();
        let (_, inc, _) = watt_meta();
        let wins = |beat: bool| ExperimentOutcome {
            run_id: "r".into(),
            features: features_from_job(&inc, Some(250)),
            beat,
            elo_delta: if beat { 30.0 } else { 0.0 },
            gpu_minutes: 12.0,
        };
        let ledgers: [Vec<ExperimentOutcome>; 3] = [
            Vec::new(),
            vec![wins(true), wins(false), wins(false)],
            (0..40).map(|i| wins(i % 7 == 0)).collect(),
        ];
        for history in &ledgers {
            for base in [base_job(&d, None), inc.clone()] {
                let planned = plan_with(&base, history, Some(&d), PlanInputs::default());
                assert!(!planned.is_empty());
                for k in 1..=planned.len() + 2 {
                    let picked = select_logged(
                        &planned,
                        SweepBudget {
                            max_jobs: k,
                            seed: 3,
                        },
                    );
                    assert_eq!(picked.len(), k.min(planned.len()), "k={k}");
                    for p in &picked {
                        p.job.validate().unwrap();
                        assert!(p.propensity.is_some_and(|q| q > 0.0));
                    }
                }
            }
        }
    }

    #[test]
    fn an_external_ranker_reorders_the_plan() {
        let (d, inc, heuristic) = watt_meta();
        // Prefer the smallest hidden width: the opposite of nothing in particular, but fixed.
        let smallest = |c: &[ConfigFeatures]| -> Vec<f64> {
            c.iter()
                .map(|f| -f64::from(f.hidden.unwrap_or(u32::MAX)))
                .collect()
        };
        let inputs = PlanInputs {
            teacher_checkpoint: Some(WATT_META_CKPT),
            ranker: Some(Ranker(&smallest)),
            ..PlanInputs::default()
        };
        let planned = plan_with(&inc, &[], Some(&d), inputs);
        assert_eq!(planned.len(), heuristic.len());
        let min = planned.iter().filter_map(|p| p.features.hidden).min();
        assert_eq!(planned[0].features.hidden, min);
        assert!(planned
            .windows(2)
            .all(|w| w[0].score.score >= w[1].score.score));
        // p_beat and cost stay the heuristic's for the same candidate.
        let h = heuristic
            .iter()
            .find(|p| p.job.name == planned[0].job.name)
            .unwrap();
        assert_eq!(h.score.p_beat, planned[0].score.p_beat);
    }
}

/// Packed sweeps: K candidates in one wt02 job (`wt02.candidates`, `--candidates`).
mod packed {
    use super::plan::{dataset, watt_meta, WATT_META_CKPT};
    use crate::control::*;
    use crate::meta::*;
    use crate::spec::*;
    use crate::*;

    fn named(name: &str) -> Wt02Overrides {
        Wt02Overrides::diff(name, &Wt02TrainConfig::empty(), &Wt02TrainConfig::empty())
    }

    fn two() -> TrainJobSpec {
        let mut job = TrainJobSpec::wt02_default("p", WT02_ALL_STREAMS);
        job.artifact_paths.clear();
        let c = job.wt02.as_mut().unwrap();
        (c.out, c.eval_out) = (None, None);
        c.moe_experts = Some(4);
        // `c13-moe`'s halting needs loops >= 2 (`REQUIRES`).
        c.loops = Some(2);
        let a = Wt02Overrides {
            hidden: Some(128),
            ..named("c0")
        };
        let b = Wt02Overrides {
            arch: Some("deltanet".into()),
            moe_experts: Some(0),
            halting: Some("pondernet".into()),
            ..named("c13-moe")
        };
        c.candidates = vec![a, b];
        job
    }

    /// The wire is JSON-stable, overrides apply (`0` clears), each candidate is its own job.
    #[test]
    fn packed_job_roundtrips_and_unpacks() {
        let job = two();
        let json = job.to_json();
        assert!(
            json.contains(r#""candidates":[{"name":"c0","hidden":128},{"name":"c13-moe","arch":"deltanet","moe_experts":0,"halting":"pondernet"}]"#),
            "{json}"
        );
        assert_eq!(TrainJobSpec::from_json(&json).unwrap(), job);
        let w = job.wt02.as_ref().unwrap();
        assert_eq!(
            Wt02TrainConfig::parse_candidates(&w.candidates_json()).unwrap(),
            w.candidates
        );
        assert!(Wt02TrainConfig::parse_candidates(r#"[{"name":"x","dropout":1}]"#).is_err());
        assert!(
            Wt02TrainConfig::parse_candidates(r#"[{"hidden":1}]"#).is_err(),
            "name required"
        );

        job.check_candidates(w).unwrap();
        // watt-train implements `--candidates` (a256d44c): packed jobs validate.
        job.validate().unwrap();
        assert!(wt02_supports("candidates"));

        let cs = job.candidate_jobs();
        assert_eq!(cs.len(), 2);
        let (a, b) = (cs[0].wt02.as_ref().unwrap(), cs[1].wt02.as_ref().unwrap());
        assert_eq!(
            (cs[0].name.as_str(), a.hidden, a.moe_experts),
            ("p#c0", Some(128), Some(4))
        );
        assert_eq!(
            (b.arch.as_deref(), b.moe_experts, b.halting.as_deref()),
            (Some("deltanet"), None, Some("pondernet"))
        );
        assert_eq!(
            (b.out.as_deref(), b.eval_out.as_deref()),
            (Some("candidate-c13-moe.wrl6"), Some("eval-c13-moe.json"))
        );
        assert!(b.candidates.is_empty());
        for c in &cs {
            c.validate().unwrap();
        }
        assert_eq!(Feature::of(&cs[1]), Some(Feature::Moe));
        assert_eq!(
            job.artifacts(),
            [
                "candidate-c0.wrl6",
                "eval-c0.json",
                "candidate-c13-moe.wrl6",
                "eval-c13-moe.json"
            ]
        );
        assert_eq!(
            (model_file(None), eval_file(None)),
            ("candidate.wrl6".into(), "eval.json".into())
        );
        assert_eq!(
            (job_eval_file("c0"), disagreements_file("c0")),
            ("job_eval-c0.json".into(), "disagreements-c0.json".into())
        );
    }

    #[test]
    fn packed_job_validation_errors() {
        let err = |job: &TrainJobSpec| {
            let w = job.wt02.as_ref().unwrap();
            job.check_candidates(w).unwrap_err().message
        };
        let mut j = two();
        j.wt02.as_mut().unwrap().candidates.truncate(1);
        assert!(err(&j).contains("1 candidates"));
        let mut j = two();
        let c = j.wt02.as_mut().unwrap();
        c.candidates = (0..=MAX_PACKED_CANDIDATES)
            .map(|i| named(&format!("c{i}")))
            .collect();
        assert!(err(&j).contains("2..=16"));
        let mut j = two();
        j.wt02.as_mut().unwrap().candidates[1].name = "c0".into();
        assert!(err(&j).contains("duplicate"));
        for bad in ["", "a#b", "a/b", "a b"] {
            let mut j = two();
            j.wt02.as_mut().unwrap().candidates[1].name = bad.into();
            assert!(err(&j).contains("must be [A-Za-z0-9_-]{1,64}"), "{bad}");
        }
        let mut j = two();
        j.wt02.as_mut().unwrap().out = Some("candidate.wrl6".into());
        assert!(err(&j).contains("per candidate"));
        let mut j = two();
        j.wt02.as_mut().unwrap().candidates[1].arch = Some("lstm".into());
        assert!(
            err(&j).contains("candidate `c13-moe`: wt02.arch"),
            "{}",
            err(&j)
        );
        let mut j = two();
        j.wt02.as_mut().unwrap().candidates[0].loops = Some(9);
        assert!(err(&j).contains("candidate `c0`: wt02.loops"));
        // Candidates are wt02-only: a wt02 config under another mode is refused.
        let mut j = two();
        j.mode = TrainMode::PpoCabi;
        assert!(j
            .validate()
            .unwrap_err()
            .message
            .contains("mode is `ppo-cabi`"));
    }

    /// Unpacked jobs, evals and ledger rows serialize exactly as before packing existed.
    #[test]
    fn unpacked_objects_are_byte_identical() {
        assert_eq!(
            TrainJobSpec::wt02_default("p", 1).to_json(),
            GOLDEN_WT02_DEFAULT
        );
        assert_eq!(
            base_job(&dataset(), Some(50_000)).to_json(),
            GOLDEN_BASE_JOB
        );
        let (_, _, planned) = watt_meta();
        for p in &planned {
            assert!(!p.job.to_json().contains("candidate\""));
        }
        let mut row = LedgerRow::new(LedgerKind::Experiment, "p", "m", "c");
        row.job_id = Some("J".into());
        assert_eq!(
            row.to_json(),
            r#"{"schema":1,"kind":"experiment","ts_ms":0,"project":"p","model":"m","capability":"c","job_id":"J"}"#
        );
    }

    #[test]
    fn run_key_separates_candidates() {
        let mut row = LedgerRow::new(LedgerKind::Experiment, "p", "m", "c");
        row.job_id = Some("J".into());
        assert_eq!(run_key(&row), "J");
        row.candidate = Some("c4-moe".into());
        assert_eq!(run_key(&row), "J#c4-moe");
        let json = row.to_json();
        assert!(
            json.ends_with(r#""job_id":"J","candidate":"c4-moe"}"#),
            "{json}"
        );
        assert_eq!(LedgerRow::from_json(&json).unwrap(), row);
        let mut failed = LedgerRow::new(LedgerKind::Experiment, "p", "m", "c");
        failed.run_id = Some("job-J".into());
        failed.candidate = Some("c4-moe".into());
        assert_eq!(
            run_key(&failed),
            "J#c4-moe",
            "failed and eval rows of a candidate agree"
        );
        failed.run_id = None;
        assert_eq!(run_key(&failed), "", "no job id: anonymous");
        let mut other = row.clone();
        other.candidate = Some("c0".into());
        assert_ne!(row.compute_row_id(), other.compute_row_id());
    }

    /// Each candidate's eval is its own `JobEval`: `decide` per candidate, `bootstrap` across.
    #[test]
    fn candidate_evals_decide_and_bootstrap() {
        let ev = |cand: &str, score: f64| JobEval {
            schema: 1,
            project: "p".into(),
            model: "m".into(),
            job_id: "J".into(),
            run_id: "r".into(),
            spec_version: "s".into(),
            dataset_version: "d".into(),
            seed: 1,
            model_sha256: format!("{cand:0>64}"),
            champion_sha256: None,
            lockbox_version_id: "p/m@0000".into(),
            outcomes: vec![OutcomeEval {
                name: "o".into(),
                metric: "roc_auc".into(),
                rows: 100,
                candidate: score,
                champion: None,
                live: None,
                origins: Vec::new(),
                positives: None,
                ess: Vec::new(),
                support: Vec::new(),
                marginal: None,
            }],
            disagreements: None,
            hardware: None,
            gpu_minutes: None,
            curve: Vec::new(),
            candidate: Some(cand.into()),
            teacher: None,
            champion_cutoff_ms: None,
            champion_heads: None,
            lineage_cutoff_ms: None,
            teacher_model: None,
        };
        let evals = [ev("c0", 0.7), ev("c4-moe", 0.8), ev("c9", 0.8)];
        for e in &evals {
            assert_eq!(JobEval::from_json(&e.to_json()).unwrap(), *e);
            assert_eq!(decide(e).kind, DecisionKind::Promote);
        }
        assert!(evals[1].to_json().ends_with(r#""candidate":"c4-moe"}"#));
        let (i, d) = bootstrap(&evals).unwrap();
        assert_eq!(
            (i, d.kind),
            (1, DecisionKind::Promote),
            "ties break on candidate name"
        );
        let mut solo = evals[0].clone();
        solo.candidate = None;
        assert!(!solo.to_json().contains(r#""candidate":""#));
    }

    /// The watt-meta sweep (top, distill, MoE, larger) packs into one job whose candidates train
    /// exactly the selected jobs; the student packs because its teacher is the existing champion.
    #[test]
    fn pack_folds_the_watt_meta_selection() {
        let (d, _, planned) = watt_meta();
        assert!(d.n_records < PACK_BELOW_RECORDS);
        assert_eq!(should_pack(&d), wt02_supports("candidates"));
        let mut big = d.clone();
        big.n_records = PACK_BELOW_RECORDS;
        assert!(!should_pack(&big));

        // The top candidate and one of each feature (a sweep Thompson can draw).
        let picked: Vec<&PlannedJob> = std::iter::once(&planned[0])
            .chain(
                Feature::ALL
                    .iter()
                    .filter_map(|f| planned.iter().find(|p| Feature::of(&p.job) == Some(*f))),
            )
            .collect();
        assert_eq!(picked.len(), 4);
        let job = pack(&picked).expect("packable");
        assert_eq!(job.name, "watt-meta-g3-packed");
        assert_eq!(
            job.timeout_secs,
            picked.iter().map(|p| p.job.timeout_secs).sum::<u64>()
        );
        let w = job.wt02.as_ref().unwrap();
        assert_eq!(w.candidates.len(), 4);
        assert!(w.candidates[0].is_base(), "the top candidate is the base");
        for (o, p) in w.candidates.iter().zip(&picked) {
            assert!(
                p.job.name.ends_with(&format!("-{}", o.name)),
                "{} {}",
                p.job.name,
                o.name
            );
            assert_eq!(Feature::of_name(&o.name), Feature::of(&p.job));
        }
        let student = w
            .candidates
            .iter()
            .find(|o| Feature::of_name(&o.name) == Some(Feature::Distill))
            .unwrap();
        assert_eq!(student.distill_from.as_deref(), Some(WATT_META_CKPT));
        for c in job.candidate_jobs() {
            c.validate().unwrap();
        }
        assert_eq!(job.artifacts().len(), 8);
        assert_eq!(job.artifact_paths, job.artifacts());
        assert_eq!(TrainJobSpec::from_json(&job.to_json()).unwrap(), job);

        // Not packable: one job, a sibling teacher, a non-wt02 job, a non-knob difference.
        assert!(pack(&picked[..1]).is_none());
        let mut sib = picked[1].clone();
        sib.job.wt02.as_mut().unwrap().distill_from = Some(model_file(Some("c0")));
        assert!(pack(&[picked[0], &sib]).is_none());
        let mut ppo = picked[1].clone();
        ppo.job.wt02 = None;
        ppo.job.mode = TrainMode::PpoCabi;
        assert!(pack(&[picked[0], &ppo]).is_none());
        let mut heads = picked[1].clone();
        heads.job.wt02.as_mut().unwrap().head_weights = Some("1,2,1,1".into());
        assert!(pack(&[picked[0], &heads]).is_none());
        let mut other = picked[1].clone();
        other.job.dataset_manifest_url = Some("r2://x/manifest.json".into());
        assert!(pack(&[picked[0], &other]).is_none());
    }

    /// `to_json` at 2d891b1, before `wt02.candidates` existed.
    const GOLDEN_WT02_DEFAULT: &str = r#"{"name":"p","mode":"wt02","dataset_manifest_url":"r2://p/manifest.json","wt02":{"datasets_dir":"/datasets/p","stream":1,"hidden":64,"layers":2,"epochs":12,"lr":0.0003,"batch_size":256,"loops":1,"out":"candidate.wrl6","eval_out":"eval.json"},"artifact_paths":["candidate.wrl6","eval.json"],"gpu":{"backend":"any","min_vram_gb":1},"timeout_secs":1800}"#;
    const GOLDEN_BASE_JOB: &str = r#"{"name":"asg-glass-0123456789abcdef","mode":"wt02","dataset_manifest_url":"r2://asg-glass/datasets/0123456789abcdef/manifest.json","wt02":{"obs_dim":204,"act_dim":"2,2,2,2","head_names":"alert,intro,missed_call,spam","schema_hash":"255","hidden":224,"layers":4,"epochs":14,"lr":0.0018,"batch_size":256,"event_tokens":true,"ssl_next_event":true,"loss_weighting":"uncertainty","latency_budget_us":50000,"val_from_ms":5,"spec":"r2://blobs/sha256/spec","arch":"deltanet","deltanet_heads":7,"attn_every":4,"attn_window":64,"group_by_tenant":true,"loops":1,"out":"candidate.wrl6","eval_out":"eval.json"},"artifact_paths":["candidate.wrl6","eval.json"],"gpu":{"backend":"any","min_vram_gb":1},"timeout_secs":1800}"#;
}

/// watt-meta's real failed reasons (2026-12-04) land in the class ops expects.
#[test]
fn classify_failure_on_watt_meta_reasons() {
    use crate::control::{classify_failure, ReasonClass::*};
    for (reason, class) in [
        ("failed: --spec obs_dim 28 != tape feature width 23", Data),
        ("failed: --arch auto sizes SWA and MoE itself: drop --moe-experts / --moe-top-k / --attn-every / --attn-window, or set them with --arch deltanet", Data),
        ("failed: watt-train exited with status 1", Unknown),
        // #76: `--sim` drawn for a spec without a simulator is the config's.
        ("failed: --sim: the spec declares no simulator", Data),
        ("failed: eval in job: watt-train eval exited 1: Error: champion has 3 heads, the spec 2", Model),
        ("failed: read --candidates candidates.json (No such file or directory (os error 2))", Infra),
        ("open watt-gpu device: no GPU found (adapters: ); and by CUDA: CUDA init: DriverError(CUDA_ERROR_NO_DEVICE, \"no CUDA-capable device is detected\")", Infra),
        ("failed: eval in job: fetch champion: GET `https://acct.r2.cloudflarestorage.com/watt-rl-datasets/watt-meta-meta/?X-Amz-Expires=1`", Infra),
        ("no-change: ", Unknown),
        (
            "failed: parse --spec spec.json: SchemaError { ctx: \"spec\", field: \"explore_eps\", message: \"unknown field\" }",
            Data,
        ),
        // #78: a reader rejecting a newer writer's eval key is version skew, the platform's.
        ("failed: eval in job: job_eval.json: outcomes[0].origins: eval.rolling_origin.candidate_is: unknown field", Infra),
        ("failed: eval.json: SchemaError { ctx: \"eval.outcome\", field: \"ess\", message: \"unknown field\" }", Infra),
        ("failed: parse --spec spec.json: unknown field `explore_eps`", Data),
        // #72: Mission Control's watchdog and lifecycle reasons are the platform's.
        ("failed: idle watchdog: no events for 1800s", Infra),
        ("failed: ended without an eval", Infra),
        // The macOS GPU watchdog, as the trainer prints it.
        // Captured from a real job (the trainer's last `Error:` line, prefix stripped by MC).
        ("a command buffer failed: Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity) (the macOS GPU watchdog: WATT_GPU_MAX_BUFFER_MS bounds a command buffer's GPU time, 50 ms now)", Infra),
        ("watt-gpu: a command buffer estimated at 139 ms was stopped by the GPU watchdog; command buffers are bounded to 50 ms from now on (WATT_GPU_MAX_BUFFER_MS)", Infra),
        // #68: decide's nothing-judged reasons are not a failure (nor unknown).
        ("no outcome has 20+ labelled lockbox rows", NotJudged),
        ("failed: no outcome judged (each needs 20+ labelled lockbox rows and a champion or live score)", NotJudged),
        ("turn: not judged: champion trained on the lockbox (3 labelled rows precede its training cutoff)", NotJudged),
    ] {
        assert_eq!(classify_failure(reason), class, "{reason}");
    }
}

/// Presigned R2 URLs in failed reasons lose their query; bare signature values are masked.
#[test]
fn redact_reason_strips_presigned_secrets() {
    use crate::control::redact_reason;
    use std::borrow::Cow;
    let plain = "failed: watt-train exited with status 1 (see https://x.dev/a?b=1)";
    assert!(matches!(redact_reason(plain), Cow::Borrowed(_)));
    let r = "failed: eval in job: fetch champion: GET `https://acct.r2.cloudflarestorage.com/watt-rl-datasets/m/?X-Amz-Algorithm=AWS4&X-Amz-Credential=AKIAXXXX%2F20261204&X-Amz-Signature=deadbeef` (403)";
    assert_eq!(
        redact_reason(r),
        "failed: eval in job: fetch champion: GET `https://acct.r2.cloudflarestorage.com/watt-rl-datasets/m/?<redacted>` (403)"
    );
    assert_eq!(
        redact_reason("sig X-Amz-Signature=abc123&next=1 and x-amz-credential=AKIA/x ok — é"),
        "sig X-Amz-Signature=<redacted>&next=1 and x-amz-credential=<redacted> ok — é"
    );
    let unchanged_url = "https://h/p?x=1 X-Amz-Date=2026";
    assert_eq!(redact_reason(unchanged_url), unchanged_url);
}

/// #26: watt-meta's Gen 2 promotion (rows as ledgered) must not lower project Elo: the
/// dropped head re-solves the offset, the new head enters at the project level, and the
/// not-judged `elo_gain` (worse than its incumbent, on a new lockbox) adds nothing.
#[test]
fn a_promotion_never_lowers_project_elo() {
    use crate::control::{elo_history, HeadSetChange, LedgerKind, LedgerRow, Verdict};
    let exp = |seq: u64, cap: &str, gen: u64, score: f64, inc: Option<f64>, lb: &str, ts: i64| {
        let mut r = LedgerRow::new(LedgerKind::Experiment, "watt-meta", "Meta", cap);
        r.experiment_seq = Some(seq);
        r.generation = Some(gen);
        r.verdict = Some(Verdict::Promoted);
        r.score = Some(score);
        r.incumbent_score = inc;
        r.metric = Some(
            if cap == "elo_gain" {
                "neg_mae"
            } else {
                "roc_auc"
            }
            .into(),
        );
        r.lockbox = Some(lb.into());
        r.ts_ms = ts;
        r
    };
    let head = |cap: &str, change: HeadSetChange, ts: i64| {
        let mut r = LedgerRow::new(LedgerKind::Rebaseline, "watt-meta", "Meta", cap);
        r.generation = Some(2);
        r.head_set = Some(change);
        r.reason = Some("outcome set changed".into());
        r.ts_ms = ts;
        r
    };
    let rows = [
        exp(8, "promoted", 1, 0.686, None, "watt-meta/Meta@c64a2c33", 1),
        exp(
            8,
            "elo_gain",
            1,
            -0.0555,
            None,
            "watt-meta/Meta@c64a2c33",
            1,
        ),
        head("promoted", HeadSetChange::Dropped, 9),
        head("beats_incumbent", HeadSetChange::Added, 9),
        exp(
            84,
            "beats_incumbent",
            2,
            0.689,
            None,
            "watt-meta/Meta@65b62268",
            10,
        ),
        exp(
            84,
            "elo_gain",
            2,
            -0.168,
            Some(-0.0916),
            "watt-meta/Meta@65b62268",
            10,
        ),
    ];
    let h = elo_history("watt-meta", "Meta", &rows);
    let elo: Vec<f64> = h.points.iter().map(|p| p.elo).collect();
    assert_eq!(elo.len(), 2, "{elo:?}");
    assert!(
        elo[1] >= elo[0] - 1e-9,
        "Gen 2 {} < Gen 1 {}",
        elo[1],
        elo[0]
    );
    // A new head that strictly beats its live baseline steps up by that lift; one below its
    // baseline adds nothing.
    let mut lifted = rows.to_vec();
    lifted[4].live_baseline = Some(0.464);
    let hl = elo_history("watt-meta", "Meta", &lifted);
    assert!(hl.points[1].elo > elo[1] + 1.0, "{:?}", hl.points);
    lifted[4].live_baseline = Some(0.9);
    let hd = elo_history("watt-meta", "Meta", &lifted);
    assert!((hd.points[1].elo - elo[1]).abs() < 1e-9, "{:?}", hd.points);
    // A real same-lockbox lift still moves the line up.
    let mut up = rows.to_vec();
    up.push(exp(
        90,
        "beats_incumbent",
        3,
        0.75,
        Some(0.689),
        "watt-meta/Meta@65b62268",
        20,
    ));
    let h3 = elo_history("watt-meta", "Meta", &up);
    assert!(h3.points[2].elo > h3.points[1].elo, "{:?}", h3.points);
}

/// #50: a head-set migration (Ampere Gen 8 -> Gen 9: old capability dropped, new heads added)
/// chains from the previous champion's Elo: Gen 8's point is written before its chain drops,
/// and the migration promotion never lowers the line.
#[test]
fn a_migration_promotion_never_lowers_elo() {
    use crate::control::{elo_history, HeadSetChange, LedgerKind, LedgerRow, Verdict};
    let exp = |seq: u64, cap: &str, gen: u64, score: f64, live: Option<f64>, ts: i64| {
        let mut r = LedgerRow::new(LedgerKind::Experiment, "Watt", "Ampere", cap);
        r.experiment_seq = Some(seq);
        r.generation = Some(gen);
        r.verdict = Some(Verdict::Promoted);
        r.score = Some(score);
        r.baseline = Some(-14.2);
        r.live_baseline = live;
        r.ts_ms = ts;
        r
    };
    let head = |cap: &str, change: HeadSetChange| {
        let mut r = LedgerRow::new(LedgerKind::Rebaseline, "Watt", "Ampere", cap);
        r.generation = Some(9);
        r.head_set = Some(change);
        r.reason = Some("outcome set changed".into());
        r.ts_ms = 100;
        r
    };
    let rows = [
        exp(1, "edge_autonomy", 7, -7.18, None, 1),
        exp(2, "edge_autonomy", 8, 13.73, None, 1),
        head("edge_autonomy", HeadSetChange::Dropped),
        head("earn", HeadSetChange::Added),
        head("action", HeadSetChange::Added),
        exp(5, "earn", 9, -0.009, None, 101),
        exp(5, "action", 9, 3.64, Some(2.14), 101),
    ];
    let h = elo_history("Watt", "Ampere", &rows);
    let by_gen = |g: u64| h.points.iter().find(|p| p.generation == g).map(|p| p.elo);
    let (g8, g9) = (
        by_gen(8).expect("Gen 8 has a point"),
        by_gen(9).expect("Gen 9"),
    );
    assert!(g9 >= g8 - 1e-9, "Gen 9 {g9} < Gen 8 {g8}");
}

/// The A/B chooser rides on the row (omitted when unset, so old rows keep their ids).
#[test]
fn ledger_row_chooser_round_trips_and_is_omitted_when_unset() {
    use crate::control::{LedgerKind, LedgerRow};
    let mut r = LedgerRow::new(
        LedgerKind::Experiment,
        "watt-meta",
        "Meta",
        "beats_incumbent",
    );
    assert!(!r.to_json().contains("chooser"));
    r.chooser = Some("meta".into());
    assert_eq!(
        LedgerRow::from_json(&r.to_json())
            .unwrap()
            .chooser
            .as_deref(),
        Some("meta")
    );
}

/// A ledger row stored before the retired keys were dropped fails a strict parse; the one-time
/// migration strips exactly those keys, keeps the stored `row_id` (not the recomputed hash), and
/// the result parses. No wire object this crate writes still has a retired key.
#[test]
fn migrate_retired_rows_strips_the_keys_and_keeps_the_stored_row_id() {
    use crate::control::{
        migrate_retired, parse_ledger_rows, Direction, LedgerKind, LedgerRow, PromotionCapability,
        Verdict, RETIRED_KEYS,
    };
    use crate::view::{GateHead, VsLive};
    let mut r = LedgerRow::new(LedgerKind::Experiment, "p", "M", "margin");
    (r.generation, r.experiment_seq, r.verdict) = (Some(1), Some(1), Some(Verdict::Held));
    (r.score, r.baseline, r.direction) = (Some(0.6), Some(0.5), Some(Direction::HigherIsBetter));
    // The id Mission Control stored: the hash of the old text, not of the migrated one.
    r.row_id = Some("00000000deadbeef".into());
    let old = r.to_json().replacen(
        '{',
        "{\"off_mode\":3,\"lcb\":0.01,\"leak_suspected\":false,",
        1,
    );
    let err = LedgerRow::from_json(&old).unwrap_err().to_string();
    assert!(err.contains("unknown field"), "{err}");
    let m = migrate_retired(&old, false).unwrap();
    let one = m.json;
    assert_eq!(m.stripped, [1, 1, 0, 1, 0]);
    let back = LedgerRow::from_json(&one).unwrap();
    assert_eq!(back, r, "every other key verbatim, row_id included");
    assert_ne!(back.compute_row_id(), "00000000deadbeef");
    assert_eq!(
        back.to_json(),
        one,
        "re-serialises without the retired keys"
    );
    // An exported array; idempotent.
    let m = migrate_retired(&format!("[{old},{one}]"), false).unwrap();
    assert_eq!(m.stripped, [1, 1, 0, 1, 0]);
    assert!(m.reclassified.is_empty());
    let all = m.json;
    assert_eq!(parse_ledger_rows(&all).unwrap(), [r.clone(), r]);
    let again = migrate_retired(&all, false).unwrap();
    assert_eq!((again.json, again.stripped), (all, [0; 5]));
    for keys in [
        LedgerRow::KEYS,
        crate::spec::OutcomeEval::KEYS,
        crate::spec::JobEval::KEYS,
        PromotionCapability::KEYS,
        GateHead::KEYS,
        VsLive::KEYS,
    ] {
        assert!(!keys.iter().any(|k| RETIRED_KEYS.contains(k)), "{keys:?}");
    }
}

/// #78: a failed row stored with the class it was written with (`data`: `unknown field`) is
/// reclassified by the migration from its stored reason (eval-artifact skew is `infra`); its
/// `row_id` is kept and every other key is verbatim. Idempotent.
#[test]
fn migrate_retired_reclassifies_failed_rows_from_their_reason() {
    use crate::control::{
        migrate_retired, Direction, LedgerKind, LedgerRow, ReasonClass, Reclassified, Verdict,
    };
    let reason = "eval in job: job_eval.json: outcomes[0].origins: eval.rolling_origin.candidate_is: unknown field";
    let mut r = LedgerRow::new(LedgerKind::Experiment, "p", "M", "margin");
    (r.generation, r.experiment_seq, r.verdict) = (Some(1), Some(3), Some(Verdict::Failed));
    (r.baseline, r.direction) = (Some(0.5), Some(Direction::HigherIsBetter));
    (r.job_id, r.reason) = (Some("1796483281948003".into()), Some(reason.into()));
    r.reason_class = Some(ReasonClass::Data);
    r.row_id = Some("00000000feedf00d".into());
    let old = r.to_json().replacen('{', "{\"lcb\":0.01,", 1);
    let m = migrate_retired(&old, false).unwrap();
    assert_eq!(
        m.reclassified,
        [Reclassified {
            row_id: Some("00000000feedf00d".into()),
            job_id: Some("1796483281948003".into()),
            from: "data".into(),
            to: ReasonClass::Infra,
            reason: reason.into(),
        }]
    );
    let back = LedgerRow::from_json(&m.json).unwrap();
    r.reason_class = Some(ReasonClass::Infra);
    assert_eq!(back, r, "row_id and every other key kept");
    assert!(migrate_retired(&m.json, false)
        .unwrap()
        .reclassified
        .is_empty());
    // No stored class: left as is (classified on read); an eval.json is never reclassified.
    r.reason_class = None;
    let m = migrate_retired(&r.to_json(), false).unwrap();
    assert!(m.reclassified.is_empty());
    assert_eq!(m.json, r.to_json());
}

/// A failed Meta proposal rides on the sweep's rows as `meta_error` (omitted when unset, so old
/// rows keep their ids), only beside `chooser = heuristic`: the slot the heuristic filled.
#[test]
fn ledger_row_meta_error_round_trips_beside_a_heuristic_chooser_only() {
    use crate::control::{Direction, LedgerKind, LedgerRow, Verdict};
    let mut r = LedgerRow::new(LedgerKind::Experiment, "watt-meta", "Meta", "margin");
    (r.generation, r.experiment_seq, r.verdict) = (Some(1), Some(1), Some(Verdict::Held));
    (r.score, r.baseline, r.direction) = (Some(0.6), Some(0.5), Some(Direction::HigherIsBetter));
    r.validate().unwrap();
    let id = r.compute_row_id();
    assert!(!r.to_json().contains("meta_error"));
    r.chooser = Some("heuristic".into());
    r.meta_error = Some("model has no run in the ledger".into());
    r.validate().unwrap();
    let back = LedgerRow::from_json(&r.to_json()).unwrap();
    assert_eq!(back.meta_error, r.meta_error);
    r.meta_error = None;
    r.chooser = None;
    assert_eq!(r.compute_row_id(), id);
    for chooser in [None, Some("meta")] {
        r.chooser = chooser.map(String::from);
        r.meta_error = Some("x".into());
        let e = r.validate().unwrap_err().to_string();
        assert!(e.contains("meta_error"), "{e}");
    }
}

/// `empty()` is generated from the field table: every field unset, and Wt02's `Default` and the
/// `TrainJobSpec` constructors are built over it (wire output pinned).
#[test]
fn empty_configs_and_job_constructors_pin_their_json() {
    use crate::*;
    assert_eq!(Wt02TrainConfig::empty().to_json(), "{}");
    assert_eq!(
        Wt02TrainConfig::default().to_json(),
        r#"{"stream":1,"hidden":64,"layers":2,"epochs":12,"lr":0.0003,"batch_size":256,"loops":1,"out":"candidate.wrl6","eval_out":"eval.json"}"#
    );
    assert_eq!(PpoCabiTrainConfig::empty(), PpoCabiTrainConfig::default());
    assert_eq!(LoraSftTrainConfig::empty(), LoraSftTrainConfig::default());
    assert_eq!(GrpoTrainConfig::empty(), GrpoTrainConfig::default());
    assert_eq!(
        TrainJobSpec::grpo("n", "r2://x", GrpoTrainConfig::empty()).to_json(),
        r#"{"name":"n","mode":"grpo","dataset_manifest_url":"r2://x","grpo":{"base_model":""},"artifact_paths":["adapter_model.safetensors"],"gpu":{"backend":"any","min_vram_gb":8},"timeout_secs":3600}"#
    );
    let ppo = TrainJobSpec::ppo_cabi("n", PpoCabiTrainConfig::empty());
    assert_eq!(
        (ppo.wt02, ppo.dataset_manifest_url, ppo.timeout_secs),
        (None, None, 1800)
    );
}

/// #68: an eval that judged no outcome is a held row with `reason_class: not_judged` and no
/// score (no fake point on the Elo chain); only that combination may omit the score.
#[test]
fn a_not_judged_held_row_omits_its_score_and_stays_off_the_elo_chain() {
    use crate::control::{elo_history, LedgerKind, LedgerRow, ReasonClass, Verdict};
    let mut r = LedgerRow::new(LedgerKind::Experiment, "acme", "Gen", "turn");
    r.generation = Some(1);
    r.experiment_seq = Some(1);
    r.baseline = Some(0.5);
    r.direction = Some(crate::control::Direction::HigherIsBetter);
    r.verdict = Some(Verdict::Held);
    r.reason = Some("no outcome has 20+ labelled lockbox rows".into());
    r.reason_class = Some(ReasonClass::NotJudged);
    r.validate().unwrap();
    assert_eq!(LedgerRow::from_json(&r.to_json()).unwrap(), r);
    assert!(elo_history("acme", "Gen", &[r.clone()])
        .latest()
        .is_none_or(|p| p.elo == 1000.0));
    // Without the class, a held row still needs its score; other classes stay failed-only.
    let mut plain = r.clone();
    plain.reason_class = None;
    assert!(plain.validate().is_err());
    let mut infra = r.clone();
    infra.reason_class = Some(ReasonClass::Infra);
    assert!(infra.validate().is_err());
    let mut no_reason = r;
    no_reason.reason = None;
    assert!(no_reason.validate().is_err());
}

/// #71: every planner path renders only the fields its job's backbone reads (`BACKBONES`), and
/// candidates that canonicalise to one job are one sweep candidate with one exact propensity.
mod canonical {
    use super::plan::dataset;
    use crate::meta::*;
    use crate::{backbone_reads, Need, TrainJobSpec, Wt02TrainConfig, BACKBONES};

    /// `job` sets no field, and passes no flag, its backbone does not read, and breaks no
    /// `REQUIRES` rule (each checked: halting with loops < 2 or on MinGRU, VoD without halting,
    /// sim off MinGRU): it validates.
    pub(super) fn assert_reads_only(job: &TrainJobSpec) {
        let c = job.wt02.as_ref().expect("a wt02 job");
        let arch = c.arch.as_deref();
        assert_eq!(c.unread(arch), Vec::<&str>::new(), "{}: {arch:?}", job.name);
        for r in crate::REQUIRES {
            assert!(!r.broken(c), "{}: {r:?}", job.name);
        }
        job.validate().unwrap();
        let args = job.to_cli_args().unwrap();
        for f in Wt02TrainConfig::FIELDS {
            if let (Some(flag), false) = (f.cli, backbone_reads(arch, f.key)) {
                assert!(
                    !args.iter().any(|a| a == flag),
                    "{}: {flag} under arch {arch:?} in {args:?}",
                    job.name
                );
            }
        }
    }

    /// Incumbents on every backbone (and an unset one) at every loops (unset is 1), each with
    /// every arch-specific field on, so a knob that leaks through shows.
    fn incumbents() -> Vec<TrainJobSpec> {
        let d = dataset();
        let mut out = Vec::new();
        for arch in BACKBONES.iter().map(|b| Some(b.arch)).chain([None]) {
            for loops in [Some(2), Some(1), None] {
                let mut j = base_job(&d, Some(50_000));
                let c = j.wt02.as_mut().unwrap();
                c.arch = arch.map(str::to_string);
                (c.moe_experts, c.moe_top_k, c.attn_every, c.attn_window) =
                    (Some(4), Some(2), Some(2), Some(64));
                (c.hidden, c.layers, c.deltanet_heads) = (Some(128), Some(3), Some(2));
                c.ssl_weight = Some(0.1);
                c.halting = Some("pondernet".into());
                c.vod_head = true;
                c.loops = loops;
                out.push(j.clone());
                // And trained in the simulator (sim needs MinGRU, halting DeltaNet).
                j.wt02.as_mut().unwrap().sim = Some(true);
                out.push(j);
            }
        }
        out
    }

    /// train-wt02's dispatch, pinned: an unset arch is `mingru` (hidden, layers, `ssl_weight`;
    /// no DeltaNet field); `auto` reads halting/VoD but not hidden, layers, heads, MoE or SWA;
    /// `deltanet` refuses `ssl_weight`; `validate` refuses a stated arch with a field it does
    /// not read.
    #[test]
    fn backbones_follow_train_wt02() {
        let reads = |arch: Option<&str>, key| backbone_reads(arch, key);
        for arch in [None, Some(""), Some(" "), Some("mingru"), Some("MinGRU")] {
            for key in ["hidden", "layers", "ssl_weight"] {
                assert!(reads(arch, key), "{arch:?} reads {key}");
            }
            for key in [
                "deltanet_heads",
                "moe_experts",
                "attn_every",
                "halting",
                "vod_head",
            ] {
                assert!(!reads(arch, key), "{arch:?} drops {key}");
            }
        }
        for key in [
            "halting",
            "halt_max_steps",
            "halt_beta",
            "vod_head",
            "loop_start",
        ] {
            assert!(reads(Some("auto"), key), "auto reads {key}");
        }
        for key in [
            "hidden",
            "layers",
            "deltanet_heads",
            "moe_experts",
            "moe_top_k",
            "attn_every",
            "attn_window",
            "ssl_weight",
        ] {
            assert!(!reads(Some("auto"), key), "auto drops {key}");
        }
        for key in [
            "hidden",
            "layers",
            "deltanet_heads",
            "moe_experts",
            "halting",
        ] {
            assert!(reads(Some("deltanet"), key), "deltanet reads {key}");
        }
        assert!(!reads(Some("deltanet"), "ssl_weight"));
        // Fields no backbone lists are read by all.
        assert!(reads(Some("auto"), "epochs") && reads(None, "lr"));

        // The canonicaliser renders exactly that.
        let base = || {
            let mut j = TrainJobSpec::wt02_default("p", 0);
            let c = j.wt02.as_mut().unwrap();
            (c.hidden, c.layers, c.ssl_weight, c.deltanet_heads) =
                (Some(128), Some(3), Some(0.1), Some(2));
            (c.halting, c.vod_head, c.loops) = (Some("pondernet".into()), true, Some(2));
            c.moe_experts = Some(4);
            j
        };
        let canon = |arch: Option<&str>| {
            let mut j = base();
            j.wt02.as_mut().unwrap().arch = arch.map(str::to_string);
            drop_unread(&mut j);
            assert_reads_only(&j);
            j.wt02.unwrap()
        };
        let u = canon(None);
        assert_eq!(
            (u.hidden, u.layers, u.ssl_weight),
            (Some(128), Some(3), Some(0.1))
        );
        assert_eq!(
            (u.deltanet_heads, u.moe_experts, u.halting),
            (None, None, None)
        );
        let a = canon(Some("auto"));
        assert_eq!(
            (a.halting.as_deref(), a.vod_head),
            (Some("pondernet"), true)
        );
        assert_eq!((a.hidden, a.layers, a.deltanet_heads), (None, None, None));
        assert_eq!(
            (a.moe_experts, a.attn_every, a.ssl_weight),
            (None, None, None)
        );
        let d = canon(Some("deltanet"));
        assert_eq!(
            (d.hidden, d.deltanet_heads, d.ssl_weight),
            (Some(128), Some(2), None)
        );

        // A stated arch with a field it does not read is refused.
        for (arch, key) in [
            ("deltanet", "ssl_weight"),
            ("auto", "hidden"),
            ("auto", "layers"),
        ] {
            let mut j = TrainJobSpec::wt02_default("p", 0);
            let c = j.wt02.as_mut().unwrap();
            (c.hidden, c.layers, c.ssl_weight) = (None, None, None);
            c.arch = Some(arch.into());
            match key {
                "ssl_weight" => c.ssl_weight = Some(0.1),
                "hidden" => c.hidden = Some(128),
                _ => c.layers = Some(3),
            }
            let e = j.validate().unwrap_err();
            assert_eq!(e.field, key, "{arch} + {key}: {e}");
        }
    }

    /// The loops minimum halting needs, read from `REQUIRES`.
    pub(in crate::tests) fn halting_loops_min() -> u8 {
        crate::REQUIRES
            .iter()
            .find_map(|r| match r.needs {
                Need::AtLeast {
                    key: "loops", min, ..
                } if r.key == "halting" => u8::try_from(min).ok(),
                _ => None,
            })
            .unwrap()
    }

    /// train-wt02's refusals, pinned (`REQUIRES`): halting needs loops >= 2 (unset is 1) and a
    /// DeltaNet arch, the VoD head needs halting, sim needs MinGRU. `validate` refuses them;
    /// the canonicaliser turns each need on at its minimum, transitively, never lowering one.
    #[test]
    fn prerequisites_turn_on_at_their_table_minimum() {
        let min = halting_loops_min();
        let job = |arch: &str, loops: Option<u8>, halting: bool, vod: bool| {
            let mut j = TrainJobSpec::wt02_default("p", 0);
            let c = j.wt02.as_mut().unwrap();
            (c.arch, c.loops, c.vod_head) = (Some(arch.into()), loops, vod);
            c.halting = halting.then(|| "pondernet".to_string());
            (c.halt_max_steps, c.halt_beta) = (Some(4), Some(0.01));
            (c.hidden, c.layers, c.ssl_weight) = (None, None, None);
            j
        };
        for arch in ["deltanet", "auto"] {
            for loops in [None, Some(1)] {
                // Halting alone, and the VoD head alone (it turns halting on, which turns
                // loops on): both refused by hand, both enabled by the planner.
                for (halting, vod) in [(true, false), (false, true), (true, true)] {
                    let hand = job(arch, loops, halting, vod);
                    let e = hand.validate().unwrap_err();
                    assert!(matches!(e.field.as_str(), "halting" | "vod_head"), "{e}");
                    for mode in [ArchIs::Free, ArchIs::Binding] {
                        let mut j = hand.clone();
                        canonicalise(&mut j, mode, Available { simulator: true }).unwrap();
                        let c = j.wt02.as_ref().unwrap();
                        assert_eq!(
                            (c.arch.as_deref(), c.halting.as_deref(), c.loops, c.vod_head),
                            (Some(arch), Some("pondernet"), Some(min), vod),
                            "{arch} {loops:?} {halting} {vod} {mode:?}"
                        );
                        j.validate().unwrap();
                    }
                }
            }
            // Above the minimum: never lowered.
            let mut j = job(arch, Some(4), false, true);
            drop_unread(&mut j);
            assert_eq!(j.wt02.as_ref().unwrap().loops, Some(4));
            // Met: kept as is.
            let mut kept = job(arch, Some(min), true, true);
            drop_unread(&mut kept);
            assert_eq!(kept.to_json(), job(arch, Some(min), true, true).to_json());
        }
        // Under `mingru` (stated or unset) halting is refused; a binding arch drops it with its
        // fields and the VoD head, loops untouched; a free arch (a planner arm) moves to the
        // first DeltaNet arch the table allows.
        for arch in [Some("mingru"), None] {
            let mut hand = job("x", Some(1), true, true);
            hand.wt02.as_mut().unwrap().arch = arch.map(str::to_string);
            assert_eq!(hand.validate().unwrap_err().field, "halting");
            let mut j = hand.clone();
            drop_unread(&mut j);
            let c = j.wt02.as_ref().unwrap();
            assert_eq!(
                (
                    c.halting.as_deref(),
                    c.halt_max_steps,
                    c.halt_beta,
                    c.vod_head,
                    c.loops
                ),
                (None, None, None, false, Some(1))
            );
            j.validate().unwrap();
            let mut j = hand.clone();
            canonicalise(&mut j, ArchIs::Free, Available { simulator: true }).unwrap();
            let c = j.wt02.as_ref().unwrap();
            assert_eq!(
                (c.arch.as_deref(), c.halting.as_deref(), c.loops, c.vod_head),
                (Some("deltanet"), Some("pondernet"), Some(min), true)
            );
            j.validate().unwrap();
        }
        // sim needs MinGRU: refused under DeltaNet by hand; a free arch moves to MinGRU and
        // drops the DeltaNet fields; a binding one drops sim.
        for arch in ["deltanet", "auto"] {
            let mut hand = job(arch, Some(2), false, false);
            let c = hand.wt02.as_mut().unwrap();
            (c.sim, c.loop_start) = (Some(true), Some(1));
            assert_eq!(hand.validate().unwrap_err().field, "sim", "{arch}");
            let mut j = hand.clone();
            canonicalise(&mut j, ArchIs::Free, Available { simulator: true }).unwrap();
            assert_reads_only(&j);
            let c = j.wt02.as_ref().unwrap();
            assert_eq!(
                (c.arch.as_deref(), c.sim, c.loop_start),
                (Some("mingru"), Some(true), None)
            );
            let mut j = hand.clone();
            drop_unread(&mut j);
            assert_reads_only(&j);
            assert_eq!(j.wt02.as_ref().unwrap().sim, None);
        }
        // halting and sim cannot both hold (their arch sets do not intersect): refused by hand,
        // a conflict for a free arch, and a binding arch keeps the one it can carry.
        for arch in ["mingru", "deltanet"] {
            let mut hand = job(arch, Some(2), true, true);
            hand.wt02.as_mut().unwrap().sim = Some(true);
            assert!(hand.validate().is_err());
            let mut j = hand.clone();
            assert!(
                canonicalise(&mut j, ArchIs::Free, Available { simulator: true }).is_err(),
                "{arch}"
            );
            let mut j = hand.clone();
            drop_unread(&mut j);
            assert_reads_only(&j);
            let c = j.wt02.as_ref().unwrap();
            assert_eq!(c.sim.is_some(), arch == "mingru");
            assert_eq!(c.halting.is_some(), arch == "deltanet");
        }
    }

    /// Every need's minimum is a value its field takes, in every table that has the field, and
    /// meets the need.
    #[test]
    fn every_requires_minimum_parses_and_meets_its_need() {
        use crate::{Fields, PpoCabiTrainConfig};
        fn check(c: &mut impl Fields) {
            for r in crate::REQUIRES {
                let ok = match r.needs {
                    Need::Set { key, on } => c.set_cli(key, on),
                    Need::AtLeast { key, min, .. } => c.set_cli(key, Some(&min.to_string())),
                    Need::OneOf { key, values, .. } => values
                        .iter()
                        .all(|v| c.set_cli(key, Some(v)) && r.needs.met(c)),
                };
                assert!(ok && r.needs.met(c), "{r:?}");
            }
        }
        check(&mut Wt02TrainConfig::empty());
        check(&mut PpoCabiTrainConfig::empty());
    }

    /// ppo-cabi's own backbones (`PPO_CABI_BACKBONES`): `mingru` (also unset) and `deltanet`;
    /// `auto` is refused; DeltaNet's heads, MoE and SWA are dropped under `mingru` and refused
    /// under a stated one.
    #[test]
    fn ppo_cabi_backbones_follow_its_trainer() {
        let job = |arch: Option<&str>| {
            let mut j = TrainJobSpec::ppo_cabi(
                "p",
                crate::PpoCabiTrainConfig {
                    lib: "libp.so".into(),
                    prefix: "p".into(),
                    ..crate::PpoCabiTrainConfig::default()
                },
            );
            let c = j.ppo_cabi.as_mut().unwrap();
            c.arch = arch.map(str::to_string);
            (c.moe_experts, c.moe_top_k, c.deltanet_heads, c.attn_window) =
                (Some(4), Some(2), Some(2), Some(64));
            j
        };
        assert_eq!(job(Some("auto")).validate().unwrap_err().field, "arch");
        job(Some("deltanet")).validate().unwrap();
        assert_eq!(
            job(Some("mingru")).validate().unwrap_err().field,
            "deltanet_heads"
        );
        for arch in [None, Some("mingru")] {
            let mut j = job(arch);
            drop_unread(&mut j);
            let c = j.ppo_cabi.as_ref().unwrap();
            assert_eq!(
                (c.moe_experts, c.moe_top_k, c.deltanet_heads, c.attn_window),
                (None, None, None, None)
            );
            j.validate().unwrap();
        }
        let mut j = job(Some("deltanet"));
        drop_unread(&mut j);
        assert_eq!(j.to_json(), job(Some("deltanet")).to_json());
    }

    /// The halting arm is a candidate on every base that can train it: on a loops-1 DeltaNet
    /// or `auto` base with loops at the table minimum, on a `mingru` base as `deltanet`
    /// (the first arch the table allows); never the base, and every slot policy reaches it.
    /// On a `sim` base it conflicts and collapses into the base.
    #[test]
    fn the_halting_arm_is_a_distinct_reachable_candidate() {
        let d = dataset();
        let min = halting_loops_min();
        for arch in ["deltanet", "auto", "mingru"] {
            for loops in [None, Some(1)] {
                let mut inc = base_job(&d, Some(50_000));
                let c = inc.wt02.as_mut().unwrap();
                (c.arch, c.loops) = (Some(arch.into()), loops);
                drop_unread(&mut inc);
                let plan = plan_with(&inc, &[], Some(&d), PlanInputs::default());
                let halt = plan
                    .iter()
                    .find(|p| p.job.wt02.as_ref().unwrap().halting.is_some())
                    .unwrap_or_else(|| panic!("{arch} {loops:?}: a halting candidate"));
                let c = halt.job.wt02.as_ref().unwrap();
                let want = if arch == "mingru" { "deltanet" } else { arch };
                assert_eq!(
                    (c.arch.as_deref(), c.loops, c.vod_head),
                    (Some(want), Some(min), true)
                );
                assert!(!plan
                    .iter()
                    .any(|p| p.job.name != halt.job.name && trains_as(&p.job, &halt.job)));
                let all = SweepBudget {
                    max_jobs: plan.len(),
                    seed: 1,
                };
                assert!(select_logged(&plan, all)
                    .iter()
                    .any(|p| p.job.name == halt.job.name));
                // Thompson over a small budget: drawn on some seed, with a positive propensity.
                let drawn = (0..40).any(|seed| {
                    let b = SweepBudget { max_jobs: 3, seed };
                    select_logged(&plan, b)
                        .iter()
                        .any(|p| p.job.name == halt.job.name && p.propensity > Some(0.0))
                });
                assert!(drawn, "{arch} {loops:?}: Thompson reaches the halting arm");
            }
        }
        let mut sim = base_job(&d, Some(50_000));
        let c = sim.wt02.as_mut().unwrap();
        (c.arch, c.sim) = (Some("mingru".into()), Some(true));
        drop_unread(&mut sim);
        let inputs = PlanInputs {
            simulator_available: true,
            ..PlanInputs::default()
        };
        let plan = plan_with(&sim, &[], Some(&d), inputs);
        assert!(plan
            .iter()
            .any(|p| p.job.wt02.as_ref().unwrap().sim.is_some()));
        for p in &plan {
            let c = p.job.wt02.as_ref().unwrap();
            assert!(c.sim.is_none() || c.halting.is_none(), "{}", p.job.name);
            assert_reads_only(&p.job);
        }
    }

    /// Under `auto` the planner never sweeps hidden or layers: candidates that differ only
    /// there train one job, and no job sets them.
    #[test]
    fn auto_never_sweeps_hidden_or_layers() {
        let d = dataset();
        let mut inc = base_job(&d, Some(50_000));
        let c = inc.wt02.as_mut().unwrap();
        (c.arch, c.hidden, c.layers, c.ssl_weight) = (Some("auto".into()), None, None, None);
        let a = features_from_job(&inc, Some(d.n_records));
        let mut b = a.clone();
        (b.hidden, b.layers) = (Some(512), Some(6));
        assert_eq!(
            job_from_features(&inc, &a, Available { simulator: true }).to_json(),
            job_from_features(&inc, &b, Available { simulator: true }).to_json()
        );
        let mut seeded = inc.clone();
        let c = seeded.wt02.as_mut().unwrap();
        (c.hidden, c.layers) = (Some(256), Some(4));
        for base in [&inc, &seeded] {
            let plan = plan_with(base, &[], Some(&d), PlanInputs::default());
            for (i, p) in plan.iter().enumerate() {
                let c = p.job.wt02.as_ref().unwrap();
                if c.arch.as_deref() == Some("auto") {
                    assert_eq!((c.hidden, c.layers), (None, None), "{}", p.job.name);
                }
                for q in &plan[i + 1..] {
                    assert!(
                        !trains_as(&p.job, &q.job),
                        "{} = {}",
                        p.job.name,
                        q.job.name
                    );
                }
            }
        }
    }

    #[test]
    fn every_plan_with_candidate_reads_only_its_backbone_fields() {
        let d = dataset();
        for inc in incumbents() {
            let ranker = |c: &[ConfigFeatures]| (0..c.len()).map(|i| i as f64).collect();
            let inputs = [
                PlanInputs::default(),
                PlanInputs {
                    teacher_checkpoint: Some("r2://ckpt"),
                    latency_budget_us: Some(500),
                    act_teacher: true,
                    simulator_available: true,
                    ranker: Some(Ranker(&ranker)),
                    ..PlanInputs::default()
                },
            ];
            for input in inputs {
                let plan = plan_with(&inc, &[], Some(&d), input);
                assert!(plan.len() > 3);
                for p in &plan {
                    assert_reads_only(&p.job);
                    // The logged features are the job's own.
                    assert_eq!(p.features, features_from_job(&p.job, Some(d.n_records)));
                }
                for seed in 0..6 {
                    let budget = SweepBudget { max_jobs: 4, seed };
                    for p in select_logged(&plan, budget) {
                        assert_reads_only(&p.job);
                    }
                }
            }
        }
    }

    #[test]
    fn deltanet_only_knobs_on_mingru_canonicalise_to_one_job_and_dedupe() {
        let d = dataset();
        let mut inc = base_job(&d, Some(50_000));
        inc.wt02.as_mut().unwrap().arch = Some("mingru".into());
        let a = features_from_job(&inc, Some(d.n_records));
        let mut b = a.clone();
        (b.moe_experts, b.attn_every, b.halting) = (Some(8), Some(2), true);
        assert_ne!(a, b);
        let (ja, jb) = (
            job_from_features(&inc, &a, Available { simulator: true }),
            job_from_features(&inc, &b, Available { simulator: true }),
        );
        assert_eq!(ja.to_json(), jb.to_json(), "one job");
        assert_eq!(
            features_from_job(&jb, a.n_records),
            features_from_job(&ja, a.n_records)
        );
        // The planner's SWA toggle and loops/halting knobs on a MinGRU incumbent build the
        // incumbent's own job: merged into it, never a second slot.
        let plan = plan_with(&inc, &[], Some(&d), PlanInputs::default());
        for (i, p) in plan.iter().enumerate() {
            for q in &plan[i + 1..] {
                assert!(
                    !trains_as(&p.job, &q.job),
                    "{} = {}",
                    p.job.name,
                    q.job.name
                );
            }
        }
        let budget = SweepBudget {
            max_jobs: plan.len(),
            seed: 3,
        };
        assert_eq!(select_logged(&plan, budget).len(), plan.len());
    }

    /// Two candidates that train the same job (as a hand-built or legacy candidate list can
    /// hold): one slot, and the first carries their summed slot probability.
    #[test]
    fn merged_candidates_log_their_summed_propensity() {
        let d = dataset();
        let plan = plan_with(
            &base_job(&d, Some(50_000)),
            &[],
            Some(&d),
            PlanInputs::default(),
        );
        let n = plan.len();
        let mut dup = plan[1].clone();
        dup.job.name.push_str("-dup");
        let mut with_dup = plan.clone();
        with_dup.push(dup);
        for (k, seed) in [(2usize, 0u64), (4, 7), (n, 1), (n + 1, 2)] {
            let budget = SweepBudget { max_jobs: k, seed };
            let picked = select_logged(&with_dup, budget);
            assert_eq!(picked.len(), k.min(n));
            // Never the duplicate: its class runs as `plan[1]`.
            assert!(picked.iter().all(|p| !p.job.name.ends_with("-dup")));
            let set: Vec<serde_like::Cand> =
                serde_like::parse(&candidate_set_json(&with_dup, budget));
            assert_eq!(set.len(), n + 1);
            assert_eq!(set[n].propensity, 0.0, "the merged member logs 0");
            assert!(!set[n].selected);
            let total: f64 = set.iter().map(|c| c.propensity).sum();
            assert!(total <= 1.0 + 1e-9 && (total - 1.0).abs() < 1e-9, "{total}");
            // Each pick's logged propensity is its candidate-set entry's.
            for p in &picked {
                let c = set.iter().find(|c| c.name == p.job.name).unwrap();
                assert!(c.selected);
                assert_eq!(Some(c.propensity), p.propensity);
                assert!(c.propensity > 0.0);
            }
            if k >= n {
                // Every class runs: exact, 1/K' per class over K' = n classes.
                for c in &set[..n] {
                    assert!((c.propensity - 1.0 / n as f64).abs() < 1e-12);
                }
            }
        }
        // The class's probability is the sum of its members' (the first holds all of it):
        // equal to what the duplicate-free set gives that config, to Monte-Carlo error.
        let budget = SweepBudget {
            max_jobs: 4,
            seed: 11,
        };
        let one = serde_like::parse(&candidate_set_json(&plan, budget));
        let two = serde_like::parse(&candidate_set_json(&with_dup, budget));
        let (p1, p2) = (one[1].propensity, two[1].propensity);
        let tol = 4.0 * (p1 * (1.0 - p1) / 100.0).sqrt() + 0.02;
        assert!((p1 - p2).abs() < tol, "{p1} vs {p2}");
    }

    /// Just enough of the candidate-set document to check it.
    mod serde_like {
        pub struct Cand {
            pub name: String,
            pub selected: bool,
            pub propensity: f64,
        }
        pub fn parse(s: &str) -> Vec<Cand> {
            use crate::json::Value;
            let Ok(Value::Arr(items)) = crate::json::parse(s) else {
                panic!("an array: {s}")
            };
            items
                .iter()
                .map(|c| {
                    let Value::Obj(kv) = c else {
                        panic!("an object")
                    };
                    let get = |k: &str| kv.iter().find(|(n, _)| n == k).map(|(_, v)| v);
                    let (Some(Value::Str(name)), Some(Value::Bool(selected)), Some(Value::Num(p))) =
                        (get("name"), get("selected"), get("propensity"))
                    else {
                        panic!("a candidate: {c:?}")
                    };
                    Cand {
                        name: name.clone(),
                        selected: *selected,
                        propensity: p.parse().unwrap(),
                    }
                })
                .collect()
        }
    }
}

mod metric_identities {
    use crate::control::Direction;
    use crate::outcome::ValueType;
    use crate::score::outcome_metric;
    use crate::view::intelligence_elo;

    #[test]
    fn elo_without_a_ceiling_is_log_ratio_or_linear_in_either_direction() {
        let (h, l) = (Direction::HigherIsBetter, Direction::LowerIsBetter);
        assert_eq!(intelligence_elo(2.0, 1.0, None, h), 1200.0);
        assert_eq!(intelligence_elo(1.0, 2.0, None, l), 1200.0);
        assert_eq!(intelligence_elo(0.5, 2.0, None, h), 600.0);
        // A non-positive baseline or score: linear in the gap over max(|baseline|, 1).
        assert_eq!(intelligence_elo(0.5, 0.0, None, h), 1100.0);
        assert_eq!(intelligence_elo(-0.5, 0.0, None, l), 1100.0);
        assert_eq!(intelligence_elo(-1.0, -2.0, None, h), 1100.0);
        assert_eq!(intelligence_elo(-1.0, -2.0, None, l), 900.0);
        assert_eq!(intelligence_elo(f64::NAN, 1.0, None, h), 1000.0);
    }

    #[test]
    fn number_outcome_metric_is_negative_mae_over_finite_pairs() {
        let m = outcome_metric(
            ValueType::Number,
            &[1.0, 2.0, f32::NAN, 0.25],
            &[2.0, 2.0, 1.0, 1.0],
        );
        assert_eq!(m, -(1.0 + 0.0 + 0.75) / 3.0);
        assert!(outcome_metric(ValueType::Number, &[], &[]).is_nan());
    }

    #[test]
    fn unsupported_by_names_the_malformed_capability_path() {
        use crate::spec::unsupported_by;
        let spec = r#"{"schema":1}"#;
        assert_eq!(
            unsupported_by(spec, "[]"),
            Err("capabilities: expected object, got array".into())
        );
        assert_eq!(
            unsupported_by(spec, r#"{"spec":1}"#),
            Err("capabilities.spec: expected array, got number".into())
        );
        assert_eq!(
            unsupported_by(spec, r#"{"spec":["schema",2]}"#),
            Err("capabilities.spec: expected strings, got number".into())
        );
        assert_eq!(
            unsupported_by("[]", r#"{"spec":[]}"#),
            Err("spec: expected object, got array".into())
        );
    }
}

/// `OutcomeEval.marginal` (the constant predictor's lockbox score, the ledger baseline) is
/// omitted when unset and round-trips when set.
#[test]
fn outcome_eval_marginal_is_omitted_unset_and_round_trips() {
    use crate::spec::OutcomeEval;
    let mut e = OutcomeEval {
        name: "turn".into(),
        metric: "roc_auc".into(),
        ..OutcomeEval::default()
    };
    assert!(!e.to_json().contains("marginal"));
    e.marginal = Some(0.5);
    let back = OutcomeEval::from_json(&e.to_json()).unwrap();
    assert_eq!(back.marginal, Some(0.5));
}

/// #78: the wire contract is generated from `wire_object!`: every invocation in the crate is in
/// `WIRE_OBJECTS` (paths unique), and its keys are the struct's fields, `candidate_is` included.
#[test]
fn wire_fields_list_every_wire_object_and_field() {
    use crate::control::{wire_fields_json, wire_paths, WIRE_OBJECTS};
    use crate::spec::RollingOrigin;
    // Every `wire_object!` in the crate's sources, by the path its struct declares.
    let mut declared = Vec::new();
    let mut dirs = vec![std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src")];
    while let Some(dir) = dirs.pop() {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                dirs.push(p);
                continue;
            }
            let text = std::fs::read_to_string(&p).unwrap();
            for (i, _) in text.match_indices("wire_object! {") {
                let rest = &text[i..];
                let at = rest.find("pub struct ").unwrap() + "pub struct ".len();
                let decl = &rest[at..rest[at..].find('{').unwrap() + at];
                if let Some((_, path)) = decl.split_once("(\"") {
                    declared.push(path.split('"').next().unwrap().to_string());
                }
            }
        }
    }
    let mut listed: Vec<String> = WIRE_OBJECTS.iter().map(|(p, _)| p.to_string()).collect();
    let n = listed.len();
    listed.sort();
    listed.dedup();
    assert_eq!(listed.len(), n, "wire paths are unique");
    declared.sort();
    assert_eq!(declared, listed, "every wire_object! is in WIRE_OBJECTS");

    let v = crate::json::parse(&wire_fields_json()).unwrap();
    let crate::json::Value::Obj(objs) = v else {
        panic!("an object")
    };
    let (_, keys) = objs
        .iter()
        .find(|(k, _)| k == "eval.rolling_origin")
        .unwrap();
    let crate::json::Value::Arr(keys) = keys else {
        panic!("a list")
    };
    let keys: Vec<&str> = keys
        .iter()
        .map(|k| match k {
            crate::json::Value::Str(s) => s.as_str(),
            _ => panic!("strings"),
        })
        .collect();
    assert_eq!(keys, RollingOrigin::KEYS);
    for k in [
        "origin_ms",
        "rows",
        "candidate",
        "champion",
        "live",
        "candidate_is",
        "champion_is",
        "live_is",
    ] {
        assert!(keys.contains(&k), "{k}: {keys:?}");
    }
    assert!(wire_paths().contains(&"eval.rolling_origin.candidate_is".to_string()));
}

/// #78: `wire_compat(writer, reader)` names what the writer writes that the reader rejects; a
/// reader ahead of the writer passes; a stamp carries the same list as `wire_fields`.
#[test]
fn wire_compat_flags_a_writer_ahead_of_its_reader() {
    use crate::control::{wire_compat, wire_fields_json};
    let this = wire_fields_json();
    assert_eq!(wire_compat(&this, &this), Ok(()));
    // The #78 skew: the trainer writes `candidate_is`, Mission Control predates it.
    let old_reader = this.replacen("\"candidate_is\",", "", 1);
    assert_ne!(old_reader, this);
    assert_eq!(
        wire_compat(&this, &old_reader),
        Err(vec!["eval.rolling_origin.candidate_is".to_string()])
    );
    // Readers ahead are fine: the writer is a subset.
    assert_eq!(wire_compat(&old_reader, &this), Ok(()));
    let small = r#"{"eval.rolling_origin":["origin_ms","candidate"]}"#;
    assert_eq!(wire_compat(small, &this), Ok(()));
    assert_eq!(
        wire_compat(r#"{"eval.new_thing":["a"]}"#, &this),
        Err(vec!["eval.new_thing (object)".to_string()])
    );
    // The stamp's flat `wire_fields`, bare or under `spec_schema`, reads as the same contract.
    let caps = crate::spec::capabilities_json();
    let stamp = format!("{{\"build\":\"b\",\"spec_schema\":{caps}}}");
    assert_eq!(wire_compat(&stamp, &this), Ok(()));
    assert_eq!(wire_compat(&this, &caps), Ok(()));
    assert_eq!(
        wire_compat(&stamp, &old_reader),
        Err(vec!["eval.rolling_origin.candidate_is".to_string()])
    );
    // An older stamp without `wire_fields`: unknown, never a pass.
    let older = r#"{"build":"b","spec_schema":{"spec":["schema"],"query_ops":[],"features":[]}}"#;
    let err = wire_compat(&this, older).unwrap_err();
    assert!(
        err[0].contains("reader") && err[0].contains("unknown"),
        "{err:?}"
    );
    // The stamp key keeps the stamp an object of string lists (older parsers read it).
    assert_eq!(
        crate::spec::unsupported_by(r#"{"schema":1}"#, &caps),
        Ok(Vec::new())
    );
}
