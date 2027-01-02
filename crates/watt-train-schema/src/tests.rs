use super::*;

fn ppo_cfg() -> PpoCabiTrainConfig {
    PpoCabiTrainConfig {
        lib: "libenv.dylib".into(),
        prefix: "shr".into(),
        ..Default::default()
    }
}

fn wt02_job() -> TrainJobSpec {
    let mut job = TrainJobSpec::wt02_default("asg-glass");
    let c = job.wt02.as_mut().unwrap();
    c.anneal_lr = true;
    c.seq_len = Some(64);
    c.stateful = true;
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
        [
            "--datasets",
            "/datasets/asg",
            "--out",
            "candidate.safetensors"
        ]
    );

    let job = TrainJobSpec::from_json(r#"{"mode":"wt02","wt02":{"datasets_dir":"/d"}}"#).unwrap();
    let c = job.wt02.as_ref().unwrap();
    assert_eq!(
        (c.hidden, c.lr, c.batch_size, c.loops),
        (None, None, None, None)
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
fn historical_retired_keys_are_ignored_on_parse_and_never_re_emitted() {
    let job = TrainJobSpec::from_json(
        r#"{"name":"asg","mode":"wt02","wt02":{"datasets_dir":"/d","stream":1,"obs_dim":128,
            "act_dims":[3,2],"head_names":["buy","price"],"continuous_heads":true,
            "pos_weight":[2,1.5],"event_tokens":true,"ssl_next_event":true,"short_conv_k":4,
            "hidden":128}}"#,
    )
    .unwrap();
    let c = job.wt02.as_ref().unwrap();
    assert_eq!(job.name, "asg");
    assert_eq!(c.hidden, Some(128));
    let out = job.to_json();
    for retired in [
        "stream",
        "obs_dim",
        "act_dim",
        "head_names",
        "continuous_head",
        "pos_weight",
        "event_tokens",
        "ssl_next_event",
        "short_conv_k",
    ] {
        assert!(!out.contains(retired), "retired `{retired}` leaked: {out}");
    }
    let ppo = TrainJobSpec::from_json(
        r#"{"name":"s","mode":"ppo-cabi","ppo_cabi":{"lib":"a","prefix":"b","symlog_critic":true,"ple_vocab":64}}"#,
    )
    .unwrap();
    assert_eq!(ppo.ppo_cabi.as_ref().unwrap().lib, "a");
    assert!(!ppo.to_json().contains("symlog_critic"));
}

#[test]
fn cli_args_match_mission_control_mapping() {
    let args = wt02_job().to_cli_args().unwrap();
    let joined = args.join(" ");
    for expect in [
        "--datasets /datasets/asg-glass",
        "--hidden 64",
        "--layers 2",
        "--epochs 12",
        "--lr 0.0003",
        "--anneal-lr",
        "--batch-size 256",
        "--seq-len 64",
        "--stateful",
        "--loops 1",
        "--out candidate.safetensors",
        "--eval-out eval.json",
    ] {
        assert!(joined.contains(expect), "missing `{expect}` in `{joined}`");
    }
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
    assert!(joined.contains("--out candidate.safetensors"));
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
    assert_eq!(&back, c);
}

#[test]
fn validate_checks_ranges_modes_and_safety() {
    let mut job = wt02_job();
    job.wt02.as_mut().unwrap().loops = Some(8);
    assert!(job.validate().is_ok());
    job.wt02.as_mut().unwrap().loops = Some(9);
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
    assert_eq!(job.artifacts(), ["candidate.safetensors"]);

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
    assert_eq!(
        wt02_job().artifacts(),
        ["candidate.safetensors", "eval.json"]
    );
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
                primary: true,
                mode: CapabilityMode::Shadow,
            }],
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
        let mut f = promoted(1, 1, 0.8, "x");
        (f.verdict, f.score) = (Some(Verdict::Failed), None);
        f.reason = Some("CUDA_ERROR_NO_DEVICE".into());
        assert!(!f.to_json().contains("reason_class"), "omitted when unset");
        f.reason_class = Some(ReasonClass::Infra);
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
    fn champion_installed_validates_and_round_trips() {
        let mut champ = ChampionInstalled::new(
            "asg-glass",
            "Squeegee",
            1,
            "abababababababababababababababababababababababababababababababab",
            1_800_000_100_000,
        );
        champ.host = Some("aspen-006".into());
        champ.artifact = Some(ArtifactRef {
            bucket: None,
            key: blob_key("abababababababababababababababababababababababababababababababab"),
            sha256: "abababababababababababababababababababababababababababababababab".into(),
            bytes: 1024,
            kind: ArtifactKind::Model,
        });
        champ.validate().unwrap();
        assert_eq!(
            ChampionInstalled::from_json(&champ.to_json()).unwrap(),
            champ
        );
        let mut local = champ.clone();
        local.artifact.as_mut().unwrap().key = "/Users/x/candidate.safetensors".into();
        assert_eq!(local.validate().unwrap_err().field, "key");
    }

    #[test]
    fn train_jobs_carry_a_validated_capability_manifest() {
        let mut job = crate::TrainJobSpec::wt02_default("asg-glass");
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
    // watt-train trains event tokens by default and derives the backbone under `--arch auto`.
    let c = job.wt02.as_mut().unwrap();
    c.arch = Some("auto".into());
    (c.hidden, c.layers) = (None, None);
    c.latency_budget_us = Some(500);
    c.event_entity = Some(true);
    let args = job.to_cli_args().unwrap().join(" ");
    for flag in ["--arch auto", "--latency-budget-us 500", "--event-entity"] {
        assert!(args.contains(flag), "missing `{flag}` in `{args}`");
    }
    assert!(!args.contains("--event-tokens"), "always on in watt-train");
    job.validate().unwrap();
}

mod meta_optimizer {
    use crate::meta::*;

    #[test]
    fn ledger_history_ranks_configs_like_past_wins_first() {
        // Wide models won twice; narrow ones never did.
        let wide = features_from_job(
            &{
                let mut j = crate::TrainJobSpec::wt02_default("asg-glass");
                j.wt02.as_mut().unwrap().hidden = Some(384);
                j
            },
            None,
        );
        let mut narrow = wide.clone();
        narrow.hidden = Some(64);
        let exp =
            |id: &str, features: &ConfigFeatures, beat: bool, elo_delta: f64| ExperimentOutcome {
                run_id: id.into(),
                features: features.clone(),
                beat,
                elo_delta,
                gpu_minutes: 30.0,
            };
        let hist = vec![
            exp("a", &wide, true, 0.0),
            exp("b", &wide, true, 40.0),
            exp("c", &narrow, false, 0.0),
            exp("d", &narrow, false, 0.0),
            exp("e", &wide, false, 0.0),
        ];
        let ranked = rank_candidates(&hist, &[narrow, wide]);
        assert_eq!(ranked[0].index, 1, "the config like past wins ranks first");
        assert!(ranked[0].p_beat > ranked[1].p_beat);
        assert!(ranked.iter().all(|c| c.p_beat > 0.0 && c.p_beat < 1.0));
        // Ranking follows pure expected Elo gain (`p_beat * expected_elo_gain`) without
        // penalizing larger scaling-law models linearly by `gpu_minutes`.
        let cheap = ExperimentOutcome {
            elo_delta: 20.0,
            gpu_minutes: 5.0,
            ..hist[0].clone()
        };
        let deep = ExperimentOutcome {
            elo_delta: 60.0,
            gpu_minutes: 100.0,
            ..hist[0].clone()
        };
        let one = rank_candidates(
            std::slice::from_ref(&cheap),
            std::slice::from_ref(&cheap.features),
        );
        let two = rank_candidates(
            std::slice::from_ref(&deep),
            std::slice::from_ref(&deep.features),
        );
        assert!(
            two[0].score > one[0].score,
            "higher expected Elo gain outranks smaller fast model: deep={two:?} vs cheap={one:?}"
        );
        assert_eq!(
            CandidateScore::from_json(&ranked[0].to_json()).unwrap(),
            ranked[0]
        );
        let cold = rank_candidates(&[], &[ranked_feature()]);
        assert!(
            (cold[0].p_beat - 0.5).abs() < 1e-9,
            "empty ledger: the vague Beta(1, 1), not a hand-set Beta(1, 3)"
        );
        // No win measured: the gain is the vague constant 1 (not a hand median of 20),
        // and no cost logged: minutes are the vague 1 (not 30).
        assert_eq!((cold[0].expected_elo_gain, cold[0].gpu_minutes), (1.0, 1.0));
        assert_eq!(cold[0].prior_weight, Some(2.0));

        // Fresh scaling-law derive_recipe candidate clears `no_ref_slots` even when the
        // incumbent had `--no-ref-slots`.
        let mut base = base_job(&crate::tests::plan::dataset(), None);
        if let Some(w) = base.wt02.as_mut() {
            w.arch = Some("mingru".into());
            w.layers = Some(2);
            w.no_ref_slots = Some(true);
            w.ref_dropout = Some(0.2);
        }
        let d = crate::control::DatasetEvent {
            n_records: 200_000_000,
            ..crate::tests::plan::dataset()
        };
        let planned = plan_with(&base, &[], Some(&d), PlanInputs::default());
        let deep_dn = planned.iter().find(|p| {
            p.job.wt02.as_ref().is_some_and(|w| {
                w.arch.as_deref() == Some("deltanet")
                    && w.layers == Some(8)
                    && w.moe_experts == Some(8)
            })
        });
        assert!(
            deep_dn.is_some_and(|p| p.job.wt02.as_ref().unwrap().no_ref_slots.is_none()),
            "fresh derive_recipe deltanet L=8 MoE=8 must clear incumbent no_ref_slots"
        );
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
        features_from_job(&crate::TrainJobSpec::wt02_default("p"), Some(1_000_000))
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
        let fresh = u64::from_str_radix(d.schema_hash.trim_start_matches("0x"), 16)
            .unwrap()
            .to_string();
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
                teacher_checkpoint: Some("r2://bucket/teacher.safetensors"),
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
            c.val_from_ms = Some(1);
            c.spec = Some("r2://old-spec".into());
        }
        let fresh = base_job(&d, Some(50_000)).wt02.unwrap();
        for p in plan(&old, &[], Some(&d)) {
            let c = p.job.wt02.as_ref().unwrap();
            assert_eq!(
                (&c.val_from_ms, &c.spec),
                (&fresh.val_from_ms, &fresh.spec),
                "{}: the dataset's schema, not the incumbent's",
                p.job.name
            );
        }
    }

    #[test]
    fn refresh_base_rescales_undertrained_epochs_and_lr_when_dataset_shrinks() {
        let mut big = dataset();
        (big.n_records, big.n_train, big.n_val, big.n_lockbox) =
            (1_700_000, 1_190_000, 255_000, 255_000);
        let mut inc = base_job(&big, None);
        if let Some(c) = inc.wt02.as_mut() {
            c.hidden = Some(512);
            c.epochs = Some(2);
            c.lr = Some(0.000318);
        }
        let mut small = dataset();
        (small.n_records, small.n_train, small.n_val, small.n_lockbox) =
            (28_494, 19_926, 4_284, 4_284);
        let fresh = base_job(&small, None).wt02.unwrap();
        assert_eq!(fresh.epochs, Some(25));

        // 1. Shrinking 1.7M → 28k rescales ep=2 → 25 and re-anchors low lr to lr_for(H=512).
        let refreshed = crate::meta::refresh_base(&inc, Some(&small), false);
        let rc = refreshed.wt02.as_ref().unwrap();
        let want_lr = crate::recipe::lr_for(512) as f32;
        assert_eq!(rc.epochs, Some(25));
        assert_eq!(rc.lr, Some(want_lr));
        assert_eq!(
            crate::meta::refresh_base(&refreshed, Some(&small), false),
            refreshed,
            "idempotent"
        );
        // No planned candidate is trapped at ep = 1..2.
        for p in plan(&inc, &[], Some(&small)) {
            let ep = p.job.wt02.as_ref().and_then(|c| c.epochs).unwrap();
            assert!(ep >= 12, "{} undertrained at ep={ep}", p.job.name);
        }

        // 2. A healthy LR (>= 0.5 * lr_for(H)) is kept intact when epochs rescale.
        let mut healthy_lr = inc.clone();
        healthy_lr.wt02.as_mut().unwrap().lr = Some(0.001);
        let r2 = crate::meta::refresh_base(&healthy_lr, Some(&small), false);
        assert_eq!(r2.wt02.as_ref().unwrap().epochs, Some(25));
        assert_eq!(r2.wt02.as_ref().unwrap().lr, Some(0.001));

        // 3. Steady-state incumbent (including one epochs/2 grid step down) is untouched.
        let mut steady = inc;
        steady.wt02.as_mut().unwrap().epochs = Some(12);
        let r3 = crate::meta::refresh_base(&steady, Some(&small), false);
        assert_eq!(r3.wt02.as_ref().unwrap().epochs, Some(12));
        assert_eq!(r3.wt02.as_ref().unwrap().lr, Some(0.000318));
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
            Available {
                simulator: true,
                ..Available::default()
            },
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

        let picked = select_logged(&planned, SweepBudget::default());
        assert!(!picked.is_empty() && picked.len() <= 4);
        // No spend cap (the deleted 240 GPU-minute budget): K slots, K picks.
        let one = select_logged(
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
        let picked = select_logged(&dup, free);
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
    pub(super) const WATT_META_CKPT: &str = "r2://watt-meta/runs/g3/candidate.safetensors";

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
        let with_muon = plan_with(
            &inc,
            &[],
            Some(&d),
            PlanInputs {
                teacher_checkpoint: Some(ckpt),
                simulator_available: true,
                muon_available: true,
                refs_available: true,
                ..PlanInputs::default()
            },
        );
        let sweeps: Vec<Vec<PlannedJob>> = (0..64)
            .map(|seed| select_logged(&with_muon, SweepBudget { max_jobs: 4, seed }))
            .collect();
        for f in Feature::ALL {
            let hit = sweeps
                .iter()
                .filter(|s| s.iter().any(|p| Feature::of(&p.job) == Some(f)))
                .count();
            assert!(0 < hit && hit < sweeps.len(), "{f:?}: {hit} of 64");
        }
        // Without a latency budget, champion-width distill is still planned (matching inc's
        // width/layers), and without a teacher checkpoint, no distill candidate is planned.
        inc.wt02.as_mut().unwrap().latency_budget_us = None;
        let no_budget = plan_with(&inc, &[], Some(&d), inputs);
        let full_only: Vec<_> = no_budget
            .iter()
            .filter(|p| Feature::of(&p.job) == Some(Feature::Distill))
            .collect();
        assert_eq!(full_only.len(), 1);
        let fw = full_only[0].job.wt02.as_ref().unwrap();
        assert_eq!(
            (fw.hidden, fw.layers, fw.distill_from.as_deref()),
            (Some(128), Some(2), Some(ckpt))
        );
        let none = plan_with(
            &inc,
            &[],
            Some(&d),
            PlanInputs {
                teacher_checkpoint: None,
                ..inputs
            },
        );
        assert!(none
            .iter()
            .all(|p| Feature::of(&p.job) != Some(Feature::Distill)));
    }

    #[test]
    fn plan_includes_champion_width_distill_alongside_latency_student() {
        use crate::meta::pack;
        let d = dataset(); // 90,433 records → derive_recipe gives H=224, L=4
        let mut inc = base_job(&d, Some(50_000));
        inc.name = "asg-glass-g41".into();
        {
            let c = inc.wt02.as_mut().unwrap();
            c.arch = Some("mingru".into());
            (c.hidden, c.layers, c.loops) = (Some(512), Some(3), Some(2));
            (c.deltanet_heads, c.attn_every, c.attn_window) = (None, None, None);
            (c.moe_experts, c.moe_top_k) = (None, None);
        }
        let ckpt = "r2://blobs/sha256/champion41";
        let planned = plan_with(
            &inc,
            &[],
            Some(&d),
            PlanInputs {
                teacher_checkpoint: Some(ckpt),
                teacher_schema_hash: None,
                latency_budget_us: Some(50_000),
                ..PlanInputs::default()
            },
        );
        let distills: Vec<&crate::meta::PlannedJob> = planned
            .iter()
            .filter(|p| p.job.wt02.as_ref().and_then(|c| c.distill_from.as_deref()) == Some(ckpt))
            .collect();
        assert_eq!(
            distills.len(),
            3,
            "champion-width distill, low-LR data-scaled distill-ft, and latency-budget student"
        );
        assert!(
            distills.iter().any(|p| {
                let c = p.job.wt02.as_ref().unwrap();
                c.arch.as_deref() == Some("mingru")
                    && c.hidden == Some(512)
                    && c.layers == Some(3)
                    && c.epochs == inc.wt02.as_ref().unwrap().epochs
            }),
            "champion-width distill matches incumbent H=512 L=3"
        );
        assert!(
            distills.iter().any(|p| {
                let c = p.job.wt02.as_ref().unwrap();
                c.arch.as_deref() == Some("mingru")
                    && c.hidden == Some(512)
                    && c.layers == Some(3)
                    && c.epochs == Some(7)
                    && c.lr.unwrap() < inc.wt02.as_ref().unwrap().lr.unwrap()
            }),
            "data-scaled low-LR distill-ft candidate"
        );
        assert!(
            distills.iter().any(|p| {
                let c = p.job.wt02.as_ref().unwrap();
                c.arch.as_deref() == Some("mingru") && c.hidden == Some(224) && c.layers == Some(4)
            }),
            "latency-budget student still planned at H=224 L=4"
        );
        // Distilling candidates pack cleanly alongside a non-distill base.
        let base_cand = planned
            .iter()
            .find(|p| p.job.wt02.as_ref().unwrap().distill_from.is_none())
            .unwrap();
        let packed = pack(&[distills[0], base_cand, distills[1], distills[2]]).expect("packable");
        assert!(packed.wt02.as_ref().unwrap().distill_from.is_none());
        let packed_distills = packed
            .candidate_jobs()
            .into_iter()
            .filter(|j| j.wt02.as_ref().unwrap().distill_from.as_deref() == Some(ckpt))
            .count();
        assert_eq!(packed_distills, 3);

        // Gating: incompatible head semantics or unhealthy incumbent skips ALL distillation.
        for (sem, healthy) in [(Some(false), None), (None, Some(false))] {
            let gated = plan_with(
                &inc,
                &[],
                Some(&d),
                PlanInputs {
                    teacher_checkpoint: Some(ckpt),
                    teacher_semantics_compat: sem,
                    teacher_healthy: healthy,
                    latency_budget_us: Some(50_000),
                    ..PlanInputs::default()
                },
            );
            assert!(
                gated
                    .iter()
                    .all(|p| p.job.wt02.as_ref().unwrap().distill_from.is_none()),
                "must skip all distillation when sem={sem:?} healthy={healthy:?}"
            );
        }

        // Same-dataset loser suppression removes already-tried configs while staying non-empty.
        let tried = vec![planned[0].features.clone(), planned[1].features.clone()];
        let filtered = plan_with(
            &inc,
            &[],
            Some(&d),
            PlanInputs {
                teacher_checkpoint: Some(ckpt),
                tried_on_dataset: &tried,
                latency_budget_us: Some(50_000),
                ..PlanInputs::default()
            },
        );
        assert!(!filtered.is_empty());
        assert!(filtered.iter().all(|p| !tried.contains(&p.features)));

        // Spec head semantics compatibility: additive input column stays compatible;
        // changed Act reward invalidates distillation.
        let old_sp = crate::spec::tests::asg_spec();
        let mut additive = old_sp.clone();
        additive.events.fields.push(crate::spec::FieldSpec {
            name: "extra_col".into(),
            ty: crate::spec::FieldType::Number,
            slot: 3,
            width: 1,
            variants: Vec::new(),
            target_only: None,
        });
        assert!(old_sp.head_semantics_compatible(&additive));
        assert_eq!(old_sp.head_semantics_hash(), additive.head_semantics_hash());
        let mut changed_act = old_sp.clone();
        changed_act.acts[0].reward = "value(amount).sum().within(1d)".into();
        assert!(!old_sp.head_semantics_compatible(&changed_act));
        assert_ne!(
            old_sp.head_semantics_hash(),
            changed_act.head_semantics_hash()
        );
    }

    /// With a simulator every sweep plans both arms (the base with `sim` as it is and flipped),
    /// neither favoured and no slot reserved: Thompson reaches the sim arm, the lockbox decides.
    /// Without one no candidate has `sim` (an incumbent trained with `--sim` does not pass it
    /// on). A sim job packs and keeps its root; old `-sim` names read no feature.
    #[test]
    fn born_again_closed_loop_rl_emitted_iff_sim_and_teacher() {
        use crate::meta::{distill_sim_of, pack, Available};
        let (d, inc, _) = watt_meta();
        let ckpt = "r2://blobs/sha256/gen_n_wtens01";
        let is_born_again = |p: &PlannedJob| {
            let c = p.job.wt02.as_ref().unwrap();
            c.distill_from.as_deref() == Some(ckpt) && c.sim == Some(true)
        };

        // 1. Both simulator_available && teacher_checkpoint => emits Born-Again distill+sim arm!
        let both = plan_with(
            &inc,
            &[],
            Some(&d),
            PlanInputs {
                teacher_checkpoint: Some(ckpt),
                simulator_available: true,
                ..PlanInputs::default()
            },
        );
        let ba_arms: Vec<&PlannedJob> = both.iter().filter(|p| is_born_again(p)).collect();
        assert_eq!(
            ba_arms.len(),
            1,
            "expected exactly 1 Born-Again distill+sim candidate"
        );
        assert!(ba_arms[0].features.sim);
        assert_eq!(ba_arms[0].features.distill, Some(true));
        // Packs cleanly alongside a non-distill job.
        let non_distill = both
            .iter()
            .find(|p| p.job.wt02.as_ref().unwrap().distill_from.is_none())
            .unwrap();
        assert!(pack(&[non_distill, ba_arms[0]]).is_some());

        // 2. simulator_available=false => zero sim or Born-Again candidates.
        let no_sim = plan_with(
            &inc,
            &[],
            Some(&d),
            PlanInputs {
                teacher_checkpoint: Some(ckpt),
                simulator_available: false,
                ..PlanInputs::default()
            },
        );
        assert!(no_sim
            .iter()
            .all(|p| !p.features.sim && p.job.wt02.as_ref().unwrap().sim.is_none()));

        // 3. teacher_checkpoint=None => zero distill or Born-Again candidates.
        let no_teacher = plan_with(
            &inc,
            &[],
            Some(&d),
            PlanInputs {
                teacher_checkpoint: None,
                simulator_available: true,
                ..PlanInputs::default()
            },
        );
        assert!(no_teacher
            .iter()
            .all(|p| p.job.wt02.as_ref().unwrap().distill_from.is_none()));

        // 4. Unhealthy or semantically incompatible teacher suppresses Born-Again too.
        for (compat, healthy) in [(Some(false), None), (None, Some(false))] {
            let blocked = plan_with(
                &inc,
                &[],
                Some(&d),
                PlanInputs {
                    teacher_checkpoint: Some(ckpt),
                    simulator_available: true,
                    teacher_semantics_compat: compat,
                    teacher_healthy: healthy,
                    ..PlanInputs::default()
                },
            );
            assert!(blocked.iter().all(|p| !is_born_again(p)));
        }

        // 5. distill_sim_of strips sim when Available.simulator is false.
        let stripped = distill_sim_of(&inc, ckpt, Available::default());
        let w = stripped.wt02.as_ref().unwrap();
        assert_eq!(w.distill_from.as_deref(), Some(ckpt));
        assert_eq!(w.sim, None);
    }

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
            kind: None,
            acts: Vec::new(),
        });
        // A mingru base with both simulator & teacher emits:
        //  1) the standalone `--sim` arm (off-base with `sim=true`, no `distill_from`), and
        //  2) the Born-Again Closed-Loop RL arm (`distill_from=Some(ckpt)` + `sim=true`).
        let planned = plan_with(&inc, &[], Some(&d), inputs);
        let arms: Vec<&PlannedJob> = planned.iter().filter(|p| sim(p)).collect();
        assert_eq!(
            arms.len(),
            2,
            "standalone sim arm + Born-Again distill+sim arm"
        );
        let arm = arms
            .iter()
            .copied()
            .find(|p| p.job.wt02.as_ref().unwrap().distill_from.is_none())
            .expect("standalone sim arm");
        assert!(arm.features.sim);
        let ba = arms
            .iter()
            .copied()
            .find(|p| p.job.wt02.as_ref().unwrap().distill_from.as_deref() == Some(WATT_META_CKPT))
            .expect("Born-Again distill+sim arm");
        assert!(ba.features.sim && ba.features.distill == Some(true));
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
        assert!(
            !trains_as(&ba.job, &arm.job),
            "Born-Again distill+sim differs from standalone sim"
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
        // A deltanet base: the sim arm stays pure DeltaNet (`attn_every` / `attn_window` cleared).
        let mut dn = base_job(&d, Some(50_000));
        dn.wt02.as_mut().unwrap().arch = Some("deltanet".into());
        let dn_plan = plan_with(&dn, &[], Some(&d), inputs);
        let dn_arms: Vec<&PlannedJob> = dn_plan.iter().filter(|p| sim(p)).collect();
        assert!(!dn_arms.is_empty(), "a sim arm on a deltanet base");
        for p in &dn_arms {
            let c = p.job.wt02.as_ref().unwrap();
            assert_eq!(
                (c.arch.as_deref(), c.attn_every, c.attn_window, c.sim),
                (Some("deltanet"), None, None, Some(true))
            );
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
        // `-sim` names keep their root and map to `Feature::Sim`.
        assert_eq!(root_name("watt-meta-g3-c7-sim"), "watt-meta-g3");
        assert_eq!(Feature::of_name("job#c7-sim"), Some(Feature::Sim));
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
        // A decoded config and a student with `sim` on: off without a simulator.
        let mut f = features_from_job(&inc, Some(d.n_records));
        f.sim = true;
        assert!(!sim(&job_from_features(&inc, &f, none)));
        let on = Available {
            simulator: true,
            ..Available::default()
        };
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
            kind: None,
            acts: Vec::new(),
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
        let on = job_from_features(
            &off,
            &features_from_job(&inc, None),
            Available {
                simulator: true,
                ..Available::default()
            },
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
        for l in &a {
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
            for p in select_logged(&planned, b) {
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
        let (twin, costly) = (0, 1);
        planned[costly].score = planned[twin].score.clone();
        planned[costly].score.gpu_minutes *= 2.0;
        planned[costly].score.score /= 2.0;
        let hits = |i: usize| {
            (0..1000)
                .filter(|&seed| {
                    select_logged(&planned, SweepBudget { max_jobs: 4, seed })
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
        let mut job = TrainJobSpec::wt02_default("p");
        job.artifact_paths.clear();
        let c = job.wt02.as_mut().unwrap();
        (c.out, c.eval_out) = (None, None);
        c.moe_experts = Some(4);
        c.loops = Some(2);
        let a = Wt02Overrides {
            hidden: Some(128),
            ..named("c0")
        };
        let b = Wt02Overrides {
            arch: Some("deltanet".into()),
            moe_experts: Some(0),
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
            json.contains(r#""candidates":[{"name":"c0","hidden":128},{"name":"c13-moe","arch":"deltanet","moe_experts":0}]"#),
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

        let cs = job.candidate_jobs();
        assert_eq!(cs.len(), 2);
        let (a, b) = (cs[0].wt02.as_ref().unwrap(), cs[1].wt02.as_ref().unwrap());
        assert_eq!(
            (cs[0].name.as_str(), a.hidden, a.moe_experts),
            ("p#c0", Some(128), Some(4))
        );
        assert_eq!((b.arch.as_deref(), b.moe_experts), (Some("deltanet"), None));
        assert_eq!(
            (b.out.as_deref(), b.eval_out.as_deref()),
            (
                Some("candidate-c13-moe.safetensors"),
                Some("eval-c13-moe.json")
            )
        );
        assert!(b.candidates.is_empty());
        for c in &cs {
            c.validate().unwrap();
        }
        assert_eq!(Feature::of(&cs[1]), Some(Feature::Moe));
        assert_eq!(
            job.artifacts(),
            [
                "candidate-c0.safetensors",
                "eval-c0.json",
                "candidate-c13-moe.safetensors",
                "eval-c13-moe.json"
            ]
        );
        assert_eq!(
            (model_file(None), eval_file(None)),
            ("candidate.safetensors".into(), "eval.json".into())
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
        j.wt02.as_mut().unwrap().out = Some("candidate.safetensors".into());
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
            TrainJobSpec::wt02_default("p").to_json(),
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
                ..OutcomeEval::default()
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
        assert!(should_pack(&d));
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
        assert_eq!(picked.len(), 5);
        let job = pack(&picked).expect("packable");
        assert_eq!(job.name, "watt-meta-g3-packed");
        assert_eq!(
            job.timeout_secs,
            picked.iter().map(|p| p.job.timeout_secs).sum::<u64>()
        );
        let w = job.wt02.as_ref().unwrap();
        assert_eq!(w.candidates.len(), 5);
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
        assert_eq!(job.artifacts().len(), 10);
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
        heads.job.wt02.as_mut().unwrap().weight_decay = Some(0.01);
        assert!(pack(&[picked[0], &heads]).is_none());
        let mut other = picked[1].clone();
        other.job.dataset_manifest_url = Some("r2://x/manifest.json".into());
        assert!(pack(&[picked[0], &other]).is_none());
    }

    /// `to_json` at 2d891b1, before `wt02.candidates` existed.
    const GOLDEN_WT02_DEFAULT: &str = r#"{"name":"p","mode":"wt02","dataset_manifest_url":"r2://p/manifest.json","wt02":{"datasets_dir":"/datasets/p","hidden":64,"layers":2,"epochs":12,"lr":0.0003,"batch_size":256,"loops":1,"out":"candidate.safetensors","eval_out":"eval.json"},"artifact_paths":["candidate.safetensors","eval.json"],"gpu":{"backend":"any","min_vram_gb":1},"timeout_secs":1800}"#;
    const GOLDEN_BASE_JOB: &str = r#"{"name":"asg-glass-0123456789abcdef","mode":"wt02","dataset_manifest_url":"r2://asg-glass/datasets/0123456789abcdef/manifest.json","wt02":{"hidden":224,"layers":4,"epochs":14,"lr":0.0018,"batch_size":256,"latency_budget_us":50000,"val_from_ms":5,"spec":"r2://blobs/sha256/spec","arch":"deltanet","deltanet_heads":7,"attn_every":4,"attn_window":64,"group_by_tenant":true,"loops":1,"out":"candidate.safetensors","eval_out":"eval.json"},"artifact_paths":["candidate.safetensors","eval.json"],"gpu":{"backend":"any","min_vram_gb":1},"timeout_secs":1800}"#;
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

/// `empty()` is generated from the field table: every field unset, and Wt02's `Default` and the
/// `TrainJobSpec` constructors are built over it (wire output pinned).
#[test]
fn empty_configs_and_job_constructors_pin_their_json() {
    use crate::*;
    assert_eq!(Wt02TrainConfig::empty().to_json(), "{}");
    assert_eq!(
        Wt02TrainConfig::default().to_json(),
        r#"{"hidden":64,"layers":2,"epochs":12,"lr":0.0003,"batch_size":256,"loops":1,"out":"candidate.safetensors","eval_out":"eval.json"}"#
    );
    assert_eq!(PpoCabiTrainConfig::empty(), PpoCabiTrainConfig::default());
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
    use crate::{backbone_reads, TrainJobSpec, Wt02TrainConfig, BACKBONES};

    /// `job` sets no field, and passes no flag, its backbone does not read, and meets
    /// `sim` constraints (`sim` trains MinGRU): it validates.
    pub(super) fn assert_reads_only(job: &TrainJobSpec) {
        let c = job.wt02.as_ref().expect("a wt02 job");
        let arch = c.arch.as_deref();
        assert_eq!(c.unread(arch), Vec::<&str>::new(), "{}: {arch:?}", job.name);
        c.check_constraints().unwrap();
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
                c.loops = loops;
                out.push(j.clone());
                // And trained in the simulator (sim needs MinGRU).
                j.wt02.as_mut().unwrap().sim = Some(true);
                out.push(j);
            }
        }
        out
    }

    /// train-wt02's dispatch, pinned: an unset arch is `mingru` (hidden, layers, `ssl_weight`;
    /// no DeltaNet field); `auto` does not read hidden, layers, heads, MoE or SWA; `deltanet`
    /// refuses `ssl_weight`; `validate` refuses a stated arch with a field it does not read.
    #[test]
    fn backbones_follow_train_wt02() {
        let reads = |arch: Option<&str>, key| backbone_reads(arch, key);
        for arch in [None, Some(""), Some(" "), Some("mingru"), Some("MinGRU")] {
            for key in ["hidden", "layers"] {
                assert!(reads(arch, key), "{arch:?} reads {key}");
            }
            for key in ["deltanet_heads", "moe_experts", "attn_every"] {
                assert!(!reads(arch, key), "{arch:?} drops {key}");
            }
        }
        for key in [
            "hidden",
            "layers",
            "deltanet_heads",
            "moe_experts",
            "moe_top_k",
            "attn_every",
            "attn_window",
        ] {
            assert!(!reads(Some("auto"), key), "auto drops {key}");
        }
        for key in ["hidden", "layers", "deltanet_heads", "moe_experts"] {
            assert!(reads(Some("deltanet"), key), "deltanet reads {key}");
        }
        // Fields no backbone lists are read by all.
        assert!(reads(Some("auto"), "epochs") && reads(None, "lr"));

        // The canonicaliser renders exactly that.
        let base = || {
            let mut j = TrainJobSpec::wt02_default("p");
            let c = j.wt02.as_mut().unwrap();
            (c.hidden, c.layers, c.deltanet_heads) = (Some(128), Some(3), Some(2));
            c.loops = Some(2);
            c.moe_experts = Some(4);
            j
        };
        let canon = |arch: Option<&str>| {
            let mut j = base();
            j.wt02.as_mut().unwrap().arch = arch.map(str::to_string);
            canonicalise(
                &mut j,
                true,
                Available {
                    simulator: true,
                    ..Available::default()
                },
            );
            assert_reads_only(&j);
            j.wt02.unwrap()
        };
        let u = canon(None);
        assert_eq!((u.hidden, u.layers), (Some(128), Some(3)));
        assert_eq!((u.deltanet_heads, u.moe_experts), (None, None));
        let a = canon(Some("auto"));
        assert_eq!((a.hidden, a.layers, a.deltanet_heads), (None, None, None));
        assert_eq!((a.moe_experts, a.attn_every), (None, None));
        let d = canon(Some("deltanet"));
        assert_eq!((d.hidden, d.deltanet_heads), (Some(128), Some(2)));

        // A stated arch with a field it does not read is refused.
        for (arch, key) in [
            ("mingru", "deltanet_heads"),
            ("auto", "hidden"),
            ("auto", "layers"),
        ] {
            let mut j = TrainJobSpec::wt02_default("p");
            let c = j.wt02.as_mut().unwrap();
            (c.hidden, c.layers, c.deltanet_heads) = (None, None, None);
            c.arch = Some(arch.into());
            match key {
                "deltanet_heads" => c.deltanet_heads = Some(2),
                "hidden" => c.hidden = Some(128),
                _ => c.layers = Some(3),
            }
            let e = j.validate().unwrap_err();
            assert_eq!(e.field, key, "{arch} + {key}: {e}");
        }
    }

    /// `sim` trains MinGRU or pure DeltaNet (`attn_every == 0`):
    /// - `None` / `""` / `"mingru"` and `"deltanet"` with `attn_every` unset or `0` are valid;
    /// - `"deltanet"` with `attn_every > 0` is refused by hand; free canonicalisation clears SWA
    ///   (`attn_every`/`attn_window`) while keeping DeltaNet, binding canonicalisation drops `sim`;
    /// - `"auto"` is refused by hand; free canonicalisation switches to MinGRU, binding drops `sim`.
    #[test]
    fn sim_allows_mingru_and_pure_deltanet() {
        for (arch, attn_every) in [
            (None, None),
            (Some(""), None),
            (Some("mingru"), None),
            (Some("deltanet"), None),
            (Some("deltanet"), Some(0)),
        ] {
            let mut ok = TrainJobSpec::wt02_default("p");
            let c = ok.wt02.as_mut().unwrap();
            (c.arch, c.attn_every, c.sim) = (arch.map(str::to_string), attn_every, Some(true));
            ok.validate().unwrap_or_else(|e| {
                panic!("expected valid sim config for ({arch:?}, {attn_every:?}): {e}")
            });
        }

        // DeltaNet with SWA (`attn_every > 0`) is rejected in sim mode.
        let mut dn_swa = TrainJobSpec::wt02_default("p");
        let c = dn_swa.wt02.as_mut().unwrap();
        (c.arch, c.attn_every, c.attn_window, c.sim) =
            (Some("deltanet".into()), Some(2), Some(64), Some(true));
        assert_eq!(dn_swa.validate().unwrap_err().field, "sim");
        let mut j = dn_swa.clone();
        canonicalise(
            &mut j,
            false,
            Available {
                simulator: true,
                ..Available::default()
            },
        );
        assert_reads_only(&j);
        let c = j.wt02.as_ref().unwrap();
        assert_eq!(
            (c.arch.as_deref(), c.attn_every, c.attn_window, c.sim),
            (Some("deltanet"), None, None, Some(true))
        );
        let mut j = dn_swa.clone();
        canonicalise(
            &mut j,
            true,
            Available {
                simulator: true,
                ..Available::default()
            },
        );
        assert_reads_only(&j);
        assert_eq!(
            (
                j.wt02.as_ref().unwrap().arch.as_deref(),
                j.wt02.as_ref().unwrap().attn_every,
                j.wt02.as_ref().unwrap().sim
            ),
            (Some("deltanet"), Some(2), None)
        );

        // `auto` is still rejected in sim mode.
        let mut hand = TrainJobSpec::wt02_default("p");
        let c = hand.wt02.as_mut().unwrap();
        (c.arch, c.hidden, c.layers) = (Some("auto".into()), None, None);
        c.sim = Some(true);
        assert_eq!(hand.validate().unwrap_err().field, "sim", "auto");
        let mut j = hand.clone();
        canonicalise(
            &mut j,
            false,
            Available {
                simulator: true,
                ..Available::default()
            },
        );
        assert_reads_only(&j);
        let c = j.wt02.as_ref().unwrap();
        assert_eq!((c.arch.as_deref(), c.sim), (Some("mingru"), Some(true)));
        let mut j = hand.clone();
        canonicalise(
            &mut j,
            true,
            Available {
                simulator: true,
                ..Available::default()
            },
        );
        assert_reads_only(&j);
        assert_eq!(j.wt02.as_ref().unwrap().sim, None);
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
            canonicalise(
                &mut j,
                true,
                Available {
                    simulator: true,
                    ..Available::default()
                },
            );
            let c = j.ppo_cabi.as_ref().unwrap();
            assert_eq!(
                (c.moe_experts, c.moe_top_k, c.deltanet_heads, c.attn_window),
                (None, None, None, None)
            );
            j.validate().unwrap();
        }
        let mut j = job(Some("deltanet"));
        canonicalise(
            &mut j,
            true,
            Available {
                simulator: true,
                ..Available::default()
            },
        );
        assert_eq!(j.to_json(), job(Some("deltanet")).to_json());
    }

    /// Under `auto` the planner never sweeps hidden or layers: candidates that differ only
    /// there train one job, and no job sets them.
    #[test]
    fn auto_never_sweeps_hidden_or_layers() {
        let d = dataset();
        let mut inc = base_job(&d, Some(50_000));
        let c = inc.wt02.as_mut().unwrap();
        (c.arch, c.hidden, c.layers) = (Some("auto".into()), None, None);
        let a = features_from_job(&inc, Some(d.n_records));
        let mut b = a.clone();
        (b.hidden, b.layers) = (Some(512), Some(6));
        assert_eq!(
            job_from_features(
                &inc,
                &a,
                Available {
                    simulator: true,
                    ..Available::default()
                }
            )
            .to_json(),
            job_from_features(
                &inc,
                &b,
                Available {
                    simulator: true,
                    ..Available::default()
                }
            )
            .to_json()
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
        (b.moe_experts, b.attn_every) = (Some(8), Some(2));
        assert_ne!(a, b);
        let (ja, jb) = (
            job_from_features(
                &inc,
                &a,
                Available {
                    simulator: true,
                    ..Available::default()
                },
            ),
            job_from_features(
                &inc,
                &b,
                Available {
                    simulator: true,
                    ..Available::default()
                },
            ),
        );
        assert_eq!(ja.to_json(), jb.to_json(), "one job");
        assert_eq!(
            features_from_job(&jb, a.n_records),
            features_from_job(&ja, a.n_records)
        );
        // The planner's SWA toggle on a MinGRU incumbent builds the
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
    let raw = e.to_json();
    assert!(!raw.contains("marginal"));
    assert!(!raw.contains("cand_action_counts"));
    assert!(!raw.contains("champ_action_counts"));
    assert!(!e.is_collapsed_act());
    e.marginal = Some(0.5);
    e.cand_action_counts = vec![3701, 0];
    e.champ_action_counts = vec![3640, 61];
    assert!(e.is_collapsed_act());
    let back = OutcomeEval::from_json(&e.to_json()).unwrap();
    assert_eq!(back.marginal, Some(0.5));
    assert_eq!(back.cand_action_counts, vec![3701, 0]);
    assert_eq!(back.champ_action_counts, vec![3640, 61]);
    assert!(back.is_collapsed_act());
    e.cand_action_counts = vec![3640, 61];
    assert!(!e.is_collapsed_act());
    e.cand_action_counts = vec![0, 3701];
    assert!(e.is_collapsed_act());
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

#[test]
fn jepa_weight_and_diloco_sync_every_wire_validation_and_planner_ab() {
    use crate::export as key;
    use crate::meta::{plan_with, Feature, PlanInputs};

    assert_eq!(key::jepa_dyn_w1(1), "jepa.dyn.1.w1");
    assert_eq!(key::jepa_dyn_b1(1), "jepa.dyn.1.b1");
    assert_eq!(key::jepa_dyn_w2(1), "jepa.dyn.1.w2");
    assert_eq!(key::jepa_dyn_b2(1), "jepa.dyn.1.b2");
    assert_eq!(key::jepa_dyn_rew_w(1), "jepa.dyn.1.rew_w");
    assert_eq!(key::jepa_dyn_rew_b(1), "jepa.dyn.1.rew_b");
    assert_eq!(key::JEPA_GAMMA, "jepa_gamma");

    let mut job = TrainJobSpec::wt02_default("p");
    {
        let c = job.wt02.as_mut().unwrap();
        c.jepa_weight = Some(0.15);
        c.diloco_sync_every = Some(100);
    }
    let json = job.to_json();
    assert!(json.contains("\"jepa_weight\":0.15"), "{json}");
    assert!(json.contains("\"diloco_sync_every\":100"), "{json}");
    let back = TrainJobSpec::from_json(&json).unwrap();
    assert_eq!(back, job);
    let cli = job.to_cli_args().unwrap();
    assert!(
        cli.windows(2).any(|w| w == ["--jepa-weight", "0.15"]),
        "{cli:?}"
    );
    assert!(
        cli.windows(2).any(|w| w == ["--diloco-sync-every", "100"]),
        "{cli:?}"
    );

    // Out-of-range validation.
    let mut bad = job.clone();
    bad.wt02.as_mut().unwrap().jepa_weight = Some(-0.1);
    assert_eq!(bad.validate().unwrap_err().field, "jepa_weight");
    bad.wt02.as_mut().unwrap().jepa_weight = Some(10.5);
    assert_eq!(bad.validate().unwrap_err().field, "jepa_weight");
    bad.wt02.as_mut().unwrap().jepa_weight = Some(0.1);
    bad.wt02.as_mut().unwrap().diloco_sync_every = Some(0);
    assert_eq!(bad.validate().unwrap_err().field, "diloco_sync_every");

    // Planner automatically emits a Feature::Jepa A/B candidate.
    let base = TrainJobSpec::wt02_default("p");
    let planned = plan_with(&base, &[], None, PlanInputs::default());
    let jepa = planned
        .iter()
        .find(|p| Feature::of(&p.job) == Some(Feature::Jepa))
        .expect("Feature::Jepa candidate planned");
    assert_eq!(jepa.job.wt02.as_ref().unwrap().jepa_weight, Some(0.1));
    assert!(jepa.job.name.ends_with("-jepa"), "{}", jepa.job.name);
}

#[test]
fn muon_optimizer_and_diloco_workers_wire_validation_and_gated_ab() {
    use crate::meta::{plan_with, Feature, PlanInputs};

    let mut job = TrainJobSpec::wt02_default("p");
    {
        let c = job.wt02.as_mut().unwrap();
        c.optimizer = Some("muon".into());
        c.muon_lr = Some(0.02);
        c.diloco_workers = Some(4);
    }
    let json = job.to_json();
    assert!(json.contains("\"optimizer\":\"muon\""), "{json}");
    assert!(json.contains("\"muon_lr\":0.02"), "{json}");
    assert!(json.contains("\"diloco_workers\":4"), "{json}");
    assert_eq!(TrainJobSpec::from_json(&json).unwrap(), job);

    // CLI emits --optimizer and --muon-lr, while diloco_workers stays MC-only (never passed to watt-train).
    let cli = job.to_cli_args().unwrap();
    assert!(
        cli.windows(2).any(|w| w == ["--optimizer", "muon"]),
        "{cli:?}"
    );
    assert!(
        cli.windows(2).any(|w| w == ["--muon-lr", "0.02"]),
        "{cli:?}"
    );
    assert!(
        !cli.iter().any(|a| a.contains("diloco-workers")),
        "diloco_workers must stay MC-only: {cli:?}"
    );

    // Validation bounds.
    let mut bad = job.clone();
    bad.wt02.as_mut().unwrap().optimizer = Some("sgd".into());
    assert_eq!(bad.validate().unwrap_err().field, "optimizer");
    bad.wt02.as_mut().unwrap().optimizer = Some("  ".into());
    assert_eq!(bad.validate().unwrap_err().field, "optimizer");
    bad.wt02.as_mut().unwrap().optimizer = Some("MUON".into());
    bad.wt02.as_mut().unwrap().muon_lr = Some(0.0);
    assert_eq!(bad.validate().unwrap_err().field, "muon_lr");
    bad.wt02.as_mut().unwrap().muon_lr = Some(1.5);
    assert_eq!(bad.validate().unwrap_err().field, "muon_lr");
    bad.wt02.as_mut().unwrap().muon_lr = Some(0.02);
    bad.wt02.as_mut().unwrap().diloco_workers = Some(0);
    assert_eq!(bad.validate().unwrap_err().field, "diloco_workers");
    bad.wt02.as_mut().unwrap().diloco_workers = Some(9);
    assert_eq!(bad.validate().unwrap_err().field, "diloco_workers");
    bad.wt02.as_mut().unwrap().diloco_workers = Some(8);
    bad.validate().unwrap();

    // Pre-Muon gate: PlanInputs::default() (`muon_available: false`) NEVER emits Feature::Muon
    // and strips optimizer/muon_lr even if the base carries them.
    let gated_off = plan_with(&job, &[], None, PlanInputs::default());
    assert!(
        gated_off.iter().all(|p| {
            let w = p.job.wt02.as_ref().unwrap();
            Feature::of(&p.job) != Some(Feature::Muon)
                && w.optimizer.is_none()
                && w.muon_lr.is_none()
        }),
        "muon_available=false must keep optimizer/muon_lr unset on every planned candidate"
    );

    // Post-OTA opt-in (`muon_available: true`): AdamW base plans a Feature::Muon A/B candidate,
    // and Muon base toggles cleanly back to AdamW.
    let adamw_base = TrainJobSpec::wt02_default("p");
    let gated_on = plan_with(
        &adamw_base,
        &[],
        None,
        PlanInputs {
            muon_available: true,
            ..PlanInputs::default()
        },
    );
    let muon = gated_on
        .iter()
        .find(|p| Feature::of(&p.job) == Some(Feature::Muon))
        .expect("Feature::Muon planned when muon_available=true");
    assert_eq!(
        muon.job.wt02.as_ref().unwrap().optimizer.as_deref(),
        Some("muon")
    );
    assert!(muon.job.name.ends_with("-muon"), "{}", muon.job.name);
    assert_eq!(Feature::of_name(&muon.job.name), Some(Feature::Muon));

    let from_muon = plan_with(
        &job,
        &[],
        None,
        PlanInputs {
            muon_available: true,
            ..PlanInputs::default()
        },
    );
    let toggle_off = from_muon
        .iter()
        .find(|p| Feature::of(&p.job) == Some(Feature::Muon))
        .expect("Muon incumbent plans AdamW toggle");
    assert_eq!(toggle_off.job.wt02.as_ref().unwrap().optimizer, None);
    assert_eq!(toggle_off.job.wt02.as_ref().unwrap().muon_lr, None);
}

#[test]
fn muon_champion_inherits_across_all_children_and_packs_with_adamw_control() {
    use crate::meta::{pack, plan_with, Feature, PlanInputs};

    let mut ds = plan::dataset();
    ds.project = "twetch".into();
    ds.model = "Lilypad".into();
    ds.version_id = "5cc12687c6cc5b97".into();
    ds.manifest_url = "r2://twetch-lilypad/manifest.json".into();
    ds.n_records = 10_471_663;
    ds.val_from_ms = 1_794_787_200_000;
    ds.schema_hash = "0x1234".into();

    let mut base = crate::meta::base_job(&ds, Some(5_000));
    {
        let w = base.wt02.as_mut().unwrap();
        w.hidden = Some(352);
        w.layers = Some(4);
        w.epochs = Some(9);
        w.lr = Some(9e-4);
        w.batch_size = Some(128);
        w.loops = Some(1);
        w.moe_experts = None;
        w.moe_top_k = None;
        w.optimizer = Some("MUON".into());
        w.muon_lr = Some(2e-3);
    }

    let planned = plan_with(
        &base,
        &[],
        Some(&ds),
        PlanInputs {
            teacher_checkpoint: Some("r2://blobs/sha256/champion"),
            latency_budget_us: Some(5_000),
            muon_available: true,
            ..PlanInputs::default()
        },
    );
    assert!(
        planned.len() >= 18,
        "expected full grid + distill + controls, got {}",
        planned.len()
    );

    let adamw_controls: Vec<_> = planned
        .iter()
        .filter(|p| p.job.wt02.as_ref().unwrap().optimizer.is_none())
        .collect();
    assert_eq!(
        adamw_controls.len(),
        1,
        "Muon champion must keep exactly 1 AdamW control toggle, got {}",
        adamw_controls.len()
    );
    assert_eq!(Feature::of(&adamw_controls[0].job), Some(Feature::Muon));
    assert_eq!(adamw_controls[0].job.wt02.as_ref().unwrap().muon_lr, None);

    // Every non-toggle child (H=512/Larger, L=5, bs=256, MoE, loops=2, JEPA, distill, distill_ft,
    // student, mingru) must inherit normalized `optimizer = Some("muon")`.
    let muon_children: Vec<_> = planned
        .iter()
        .filter(|p| Feature::of(&p.job) != Some(Feature::Muon))
        .collect();
    assert!(
        muon_children
            .iter()
            .all(|p| p.job.wt02.as_ref().unwrap().optimizer.as_deref() == Some("muon")),
        "every non-toggle child must inherit optimizer=muon"
    );
    assert!(muon_children
        .iter()
        .any(|p| Feature::of(&p.job) == Some(Feature::Moe)));
    assert!(muon_children
        .iter()
        .any(|p| Feature::of(&p.job) == Some(Feature::Jepa)));
    assert!(muon_children
        .iter()
        .any(|p| Feature::of(&p.job) == Some(Feature::Larger)));
    assert!(muon_children
        .iter()
        .any(|p| p.job.wt02.as_ref().unwrap().loops == Some(2)));
    assert!(muon_children
        .iter()
        .any(|p| p.job.wt02.as_ref().unwrap().batch_size == Some(256)));
    assert!(muon_children
        .iter()
        .any(|p| p.job.wt02.as_ref().unwrap().layers == Some(5)));
    assert!(muon_children
        .iter()
        .any(|p| p.job.wt02.as_ref().unwrap().distill_from.is_some()));

    // `distill_ft` scales `muon_lr` in lockstep with `lr` (0.4x).
    let distill_ft = muon_children
        .iter()
        .find(|p| {
            let w = p.job.wt02.as_ref().unwrap();
            w.distill_from.is_some() && w.lr.is_some_and(|lr| lr < 5e-4)
        })
        .expect("distill_ft candidate present");
    assert!(
        (distill_ft.job.wt02.as_ref().unwrap().muon_lr.unwrap() - 2e-3 * 0.4).abs() < 1e-6,
        "distill_ft must scale muon_lr alongside lr"
    );

    // Packing a Muon lead + Muon mutations + the 1 AdamW control must round-trip cleanly through
    // both `TrainJobSpec` JSON and `candidates.json` without losing the AdamW override.
    let base_c0 = muon_children
        .iter()
        .find(|p| p.job.name.ends_with("-c0"))
        .expect("c0 base candidate present");
    let moe = muon_children
        .iter()
        .find(|p| Feature::of(&p.job) == Some(Feature::Moe))
        .unwrap();
    let jepa = muon_children
        .iter()
        .find(|p| Feature::of(&p.job) == Some(Feature::Jepa))
        .unwrap();
    let packed = pack(&[*base_c0, *moe, *jepa, adamw_controls[0]])
        .expect("pack Muon base + Muon mutations + AdamW control");
    let roundtrip = TrainJobSpec::from_json(&packed.to_json()).expect("packed JSON round-trip");
    let cands_json = roundtrip.wt02.as_ref().unwrap().candidates_json();
    let parsed_cands = Wt02TrainConfig::parse_candidates(&cands_json).expect("candidates.json");
    assert_eq!(parsed_cands.len(), 4);
    let expanded = roundtrip.candidate_jobs();
    assert_eq!(expanded.len(), 4);
    for j in &expanded[..3] {
        assert_eq!(j.wt02.as_ref().unwrap().optimizer.as_deref(), Some("muon"));
    }
    assert_eq!(expanded[3].wt02.as_ref().unwrap().optimizer, None);
    assert_eq!(expanded[3].wt02.as_ref().unwrap().muon_lr, None);
    let adamw_cli = expanded[3].to_cli_args().unwrap();
    assert!(!adamw_cli
        .iter()
        .any(|a| a == "--optimizer" || a == "--muon-lr"));

    // Explicit `"adamw"` canonicalizes to `None` so it never duplicates the default AdamW arm.
    let mut explicit_adamw = base.clone();
    explicit_adamw.wt02.as_mut().unwrap().optimizer = Some("adamw".into());
    let adamw_plan = plan_with(
        &explicit_adamw,
        &[],
        Some(&ds),
        PlanInputs {
            muon_available: true,
            ..PlanInputs::default()
        },
    );
    let muon_arms: Vec<_> = adamw_plan
        .iter()
        .filter(|p| p.job.wt02.as_ref().unwrap().optimizer.as_deref() == Some("muon"))
        .collect();
    assert_eq!(muon_arms.len(), 1);
    assert!(adamw_plan
        .iter()
        .filter(|p| p.job.wt02.as_ref().unwrap().optimizer.is_some())
        .all(|p| p.job.wt02.as_ref().unwrap().optimizer.as_deref() == Some("muon")));
}

#[test]
fn untried_frontier_toggles_are_promoted_into_top_k_until_tried_on_dataset() {
    use crate::meta::{
        features_from_job, plan_with, select_logged, ExperimentOutcome, Feature, PlanInputs,
        SweepBudget,
    };

    let mut ds = plan::dataset();
    ds.n_records = 5_000_000;
    let mut base = crate::meta::base_job(&ds, Some(5_000));
    {
        let w = base.wt02.as_mut().unwrap();
        w.hidden = Some(352);
        w.layers = Some(4);
        w.epochs = Some(8);
        w.lr = Some(9e-4);
        w.batch_size = Some(128);
        w.moe_experts = None;
        w.moe_top_k = None;
    }

    // Build skewed history where fast non-JEPA/non-Muon/non-sim runs win with high Elo/min
    // and slower runs at base dims lose, which would otherwise bury JEPA/Muon/sim deep in the plan.
    let mut fast_win = features_from_job(&base, Some(ds.n_records));
    fast_win.epochs = Some(4);
    fast_win.hidden = Some(256);
    let mut base_lose = features_from_job(&base, Some(ds.n_records));
    base_lose.epochs = Some(12);
    let mut history = Vec::new();
    for i in 0..16 {
        history.push(ExperimentOutcome {
            run_id: format!("fast-{i}"),
            features: fast_win.clone(),
            beat: true,
            elo_delta: 60.0,
            gpu_minutes: 2.0,
        });
        history.push(ExperimentOutcome {
            run_id: format!("slow-{i}"),
            features: base_lose.clone(),
            beat: false,
            elo_delta: 0.0,
            gpu_minutes: 20.0,
        });
    }

    // 1. Zero tried runs on current dataset: untried JEPA, Muon, and sim=true MUST land in 1..=4
    //    right after #0 (GP winner preserved, monotonic scores preserved).
    let planned = plan_with(
        &base,
        &history,
        Some(&ds),
        PlanInputs {
            muon_available: true,
            simulator_available: true,
            ..PlanInputs::default()
        },
    );
    assert!(planned.len() >= 15);
    assert!(planned
        .windows(2)
        .all(|w| w[0].score.score >= w[1].score.score));
    assert!(
        !planned[0].features.sim
            && planned[0].features.jepa_weight.is_none()
            && planned[0].features.optimizer.is_none(),
        "GP #0 winner must stay pinned at slot 0"
    );
    let jepa_pos = planned
        .iter()
        .position(|p| {
            Feature::of(&p.job) == Some(Feature::Jepa)
                && p.features.jepa_weight.is_some_and(|w| w > 0.0)
        })
        .expect("JEPA candidate present");
    let muon_pos = planned
        .iter()
        .position(|p| {
            Feature::of(&p.job) == Some(Feature::Muon)
                && p.features.optimizer.as_deref() == Some("muon")
        })
        .expect("Muon candidate present");
    let sim_pos = planned
        .iter()
        .position(|p| Feature::of(&p.job) == Some(Feature::Sim) && p.features.sim)
        .expect("Feature::Sim candidate present");
    assert!(planned[sim_pos].job.name.ends_with("-sim"));
    assert!((1..=4).contains(&jepa_pos), "JEPA buried at #{jepa_pos}");
    assert!((1..=4).contains(&muon_pos), "Muon buried at #{muon_pos}");
    assert!((1..=4).contains(&sim_pos), "sim buried at #{sim_pos}");

    // External/neural `Ranker` also preserves untried frontier top-K guarantee while keeping #0.
    let prefer_narrow = |c: &[crate::meta::ConfigFeatures]| -> Vec<f64> {
        c.iter()
            .map(|f| -f64::from(f.hidden.unwrap_or(u32::MAX)) - if f.sim { 1000.0 } else { 0.0 })
            .collect()
    };
    let ranked_plan = plan_with(
        &base,
        &history,
        Some(&ds),
        PlanInputs {
            ranker: Some(crate::meta::Ranker(&prefer_narrow)),
            muon_available: true,
            simulator_available: true,
            refs_available: true,
            ..PlanInputs::default()
        },
    );
    assert!(ranked_plan
        .windows(2)
        .all(|w| w[0].score.score >= w[1].score.score));
    for feat in [Feature::Jepa, Feature::Muon, Feature::Sim, Feature::Refs] {
        let pos = ranked_plan
            .iter()
            .position(|p| Feature::of(&p.job) == Some(feat))
            .unwrap_or_else(|| panic!("{feat:?} present under external ranker"));
        assert!(
            (1..=4).contains(&pos),
            "untried {feat:?} must stay in slots 1..=4 under external ranker (got #{pos})"
        );
    }

    // Standard 8-candidate sweep gives every untried frontier substantial Thompson selection
    // probability (and top-4 planned slots contain all untried frontiers).
    let picked: Vec<_> = (1..=8u64)
        .flat_map(|seed| select_logged(&planned, SweepBudget { max_jobs: 8, seed }))
        .collect();
    assert!(picked
        .iter()
        .any(|p| p.features.jepa_weight.is_some_and(|w| w > 0.0)));
    assert!(picked
        .iter()
        .any(|p| p.features.optimizer.as_deref() == Some("muon")));
    assert!(picked.iter().any(|p| p.features.sim));

    // 2. Once ANY JEPA run is in `tried_on_dataset`, JEPA is no longer force-promoted, while
    //    untried Muon and sim=true still stay in slots 1..=4.
    let mut tried_jepa = fast_win.clone();
    tried_jepa.jepa_weight = Some(0.1);
    let tried = [tried_jepa];
    let after_jepa = plan_with(
        &base,
        &history,
        Some(&ds),
        PlanInputs {
            tried_on_dataset: &tried,
            muon_available: true,
            simulator_available: true,
            ..PlanInputs::default()
        },
    );
    let jepa_after = after_jepa
        .iter()
        .position(|p| Feature::of(&p.job) == Some(Feature::Jepa))
        .expect("JEPA still planned");
    let muon_after = after_jepa
        .iter()
        .position(|p| Feature::of(&p.job) == Some(Feature::Muon))
        .expect("Muon still planned");
    let sim_after = after_jepa
        .iter()
        .position(|p| p.features.sim)
        .expect("sim still planned");
    assert!(
        jepa_after > 4 || after_jepa[jepa_after].score.score < after_jepa[0].score.score,
        "tried JEPA should fall back to GP scoring (pos={jepa_after})"
    );
    assert!((1..=4).contains(&muon_after));
    assert!((1..=4).contains(&sim_after));

    // 3. When `base` already uses Muon + JEPA + sim, toggle-off controls are NOT force-promoted.
    let mut frontier_base = base.clone();
    {
        let w = frontier_base.wt02.as_mut().unwrap();
        w.optimizer = Some("muon".into());
        w.jepa_weight = Some(0.1);
        w.sim = Some(true);
        w.attn_every = None;
        w.attn_window = None;
    }
    let from_frontier = plan_with(
        &frontier_base,
        &history,
        Some(&ds),
        PlanInputs {
            muon_available: true,
            simulator_available: true,
            ..PlanInputs::default()
        },
    );
    assert!(from_frontier
        .windows(2)
        .all(|w| w[0].score.score >= w[1].score.score));
    assert!(
        from_frontier[1].features.optimizer.as_deref() == Some("muon")
            || from_frontier[1].score.score < from_frontier[0].score.score
    );
}

#[test]
fn refs_feature_and_ref_dropout_wire_validation_and_top_k_ab() {
    use crate::meta::{features_from_job, pack, plan_with, ExperimentOutcome, Feature, PlanInputs};

    // 1. Wire roundtrip, CLI flags, and validation for `no_ref_slots` + `ref_dropout`.
    let mut job = TrainJobSpec::wt02_default("p");
    {
        let w = job.wt02.as_mut().unwrap();
        w.no_ref_slots = Some(true);
        w.ref_dropout = Some(0.25);
    }
    let json = job.to_json();
    assert!(json.contains("\"no_ref_slots\":true"), "{json}");
    assert!(json.contains("\"ref_dropout\":0.25"), "{json}");
    assert_eq!(TrainJobSpec::from_json(&json).unwrap(), job);
    let cli = job.to_cli_args().unwrap();
    assert!(cli.iter().any(|a| a == "--no-ref-slots"), "{cli:?}");
    let idx = cli
        .iter()
        .position(|a| a == "--ref-dropout")
        .expect("--ref-dropout emitted");
    assert_eq!(cli[idx + 1], "0.25");

    // `ref_dropout` must be finite in 0.0..=0.9; `None` / `0.0` omitted.
    for bad in [-0.1_f32, 0.91, 1.0, f32::NAN, f32::INFINITY] {
        let mut bad_job = job.clone();
        bad_job.wt02.as_mut().unwrap().ref_dropout = Some(bad);
        assert!(bad_job.validate().is_err(), "ref_dropout={bad} must fail");
    }
    let mut off = TrainJobSpec::wt02_default("p");
    off.wt02.as_mut().unwrap().no_ref_slots = Some(false);
    off.wt02.as_mut().unwrap().ref_dropout = Some(0.0);
    let off_json = off.to_json();
    assert!(!off_json.contains("no_ref_slots"), "{off_json}");
    assert!(!off_json.contains("ref_dropout"), "{off_json}");
    let off_cli = off.to_cli_args().unwrap();
    assert!(!off_cli
        .iter()
        .any(|a| a == "--no-ref-slots" || a == "--ref-dropout"));

    // 2. Non-ref gate (`refs_available: false`): strips `no_ref_slots` & `ref_dropout`, never plans Feature::Refs.
    let gated_off = plan_with(&job, &[], None, PlanInputs::default());
    assert!(
        gated_off.iter().all(|p| {
            let w = p.job.wt02.as_ref().unwrap();
            Feature::of(&p.job) != Some(Feature::Refs)
                && w.no_ref_slots.is_none()
                && w.ref_dropout.is_none()
        }),
        "refs_available=false must strip no_ref_slots/ref_dropout and omit Feature::Refs"
    );

    // 3. `refs_available: true` with `refs: on` base carrying `ref_dropout: 0.2`:
    //    - All non-toggle children inherit `ref_dropout: 0.2` and `no_ref_slots: None`.
    //    - Feature::Refs toggle flips to `no_ref_slots: Some(true)` (and clears `ref_dropout`).
    //    - Untried Feature::Refs is promoted into top-K slots 1..=4 even under skewed history.
    let mut ds = plan::dataset();
    ds.n_records = 2_000_000;
    let mut refs_on_base = crate::meta::base_job(&ds, Some(5_000));
    assert_eq!(
        refs_on_base.wt02.as_ref().unwrap().ref_dropout,
        None,
        "base_job must default ref_dropout to None (0.0 in trainer), never hardcoded"
    );
    // With default `ref_dropout: None`, planner proposes an unpinned `ref_dropout` A/B candidate
    // while `c0` keeps `ref_dropout: None`.
    let default_planned = plan_with(
        &refs_on_base,
        &[],
        Some(&ds),
        PlanInputs {
            refs_available: true,
            ..PlanInputs::default()
        },
    );
    let default_base_feats = features_from_job(&refs_on_base, Some(ds.n_records));
    let default_c0 = default_planned
        .iter()
        .find(|p| p.features == default_base_feats)
        .expect("default base candidate");
    assert_eq!(default_c0.job.wt02.as_ref().unwrap().ref_dropout, None);
    assert!(
        default_planned
            .iter()
            .any(|p| p.job.wt02.as_ref().unwrap().ref_dropout == Some(0.25)),
        "planner A/B tests ref_dropout when refs_available=true"
    );
    {
        let w = refs_on_base.wt02.as_mut().unwrap();
        w.hidden = Some(352);
        w.layers = Some(4);
        w.epochs = Some(8);
        w.lr = Some(9e-4);
        w.batch_size = Some(128);
        w.moe_experts = None;
        w.moe_top_k = None;
        w.ref_dropout = Some(0.2);
    }
    let mut fast_win = features_from_job(&refs_on_base, Some(ds.n_records));
    fast_win.epochs = Some(4);
    fast_win.hidden = Some(256);
    let mut slow_lose = features_from_job(&refs_on_base, Some(ds.n_records));
    slow_lose.epochs = Some(12);
    let mut history = Vec::new();
    for i in 0..12 {
        history.push(ExperimentOutcome {
            run_id: format!("rf-fast-{i}"),
            features: fast_win.clone(),
            beat: true,
            elo_delta: 50.0,
            gpu_minutes: 2.0,
        });
        history.push(ExperimentOutcome {
            run_id: format!("rf-slow-{i}"),
            features: slow_lose.clone(),
            beat: false,
            elo_delta: 0.0,
            gpu_minutes: 20.0,
        });
    }
    let planned = plan_with(
        &refs_on_base,
        &history,
        Some(&ds),
        PlanInputs {
            muon_available: true,
            simulator_available: true,
            refs_available: true,
            ..PlanInputs::default()
        },
    );
    let refs_pos = planned
        .iter()
        .position(|p| Feature::of(&p.job) == Some(Feature::Refs))
        .expect("Feature::Refs planned when refs_available=true");
    assert!(
        (1..=4).contains(&refs_pos),
        "untried Feature::Refs must land in slots 1..=4 (got #{refs_pos})"
    );
    let refs_off_cand = &planned[refs_pos];
    assert_eq!(
        refs_off_cand.job.wt02.as_ref().unwrap().no_ref_slots,
        Some(true)
    );
    assert_eq!(refs_off_cand.job.wt02.as_ref().unwrap().ref_dropout, None);
    assert!(refs_off_cand.job.name.ends_with("-refs"));
    let rd_off_count = planned
        .iter()
        .filter(|p| {
            let w = p.job.wt02.as_ref().unwrap();
            Feature::of(&p.job) != Some(Feature::Refs) && w.ref_dropout.is_none()
        })
        .count();
    assert_eq!(
        rd_off_count, 1,
        "exactly one planner-tested ref_dropout=None toggle candidate"
    );
    assert!(planned
        .iter()
        .filter(|p| Feature::of(&p.job) != Some(Feature::Refs))
        .all(|p| {
            let w = p.job.wt02.as_ref().unwrap();
            w.no_ref_slots.is_none() && (w.ref_dropout == Some(0.2) || w.ref_dropout.is_none())
        }));

    // Packing `refs: on` + `refs: off` candidates round-trips `no_ref_slots` & `ref_dropout` cleanly.
    let c0 = planned
        .iter()
        .find(|p| p.job.name.ends_with("-c0"))
        .expect("c0 present");
    let packed = pack(&[c0, refs_off_cand]).expect("pack refs:on + refs:off");
    let rt = TrainJobSpec::from_json(&packed.to_json()).unwrap();
    let expanded = rt.candidate_jobs();
    assert_eq!(expanded[0].wt02.as_ref().unwrap().no_ref_slots, None);
    assert_eq!(expanded[0].wt02.as_ref().unwrap().ref_dropout, Some(0.2));
    assert_eq!(expanded[1].wt02.as_ref().unwrap().no_ref_slots, Some(true));
    assert_eq!(expanded[1].wt02.as_ref().unwrap().ref_dropout, None);

    // 4. Reverse direction: when a `refs: off` champion won, children inherit `no_ref_slots: true`
    //    and Feature::Refs toggles back to `refs: on` (`no_ref_slots: None`) in slots 1..=4.
    let mut refs_off_base = refs_on_base.clone();
    refs_off_base.wt02.as_mut().unwrap().no_ref_slots = Some(true);
    let from_off = plan_with(
        &refs_off_base,
        &history,
        Some(&ds),
        PlanInputs {
            refs_available: true,
            ..PlanInputs::default()
        },
    );
    let on_pos = from_off
        .iter()
        .position(|p| Feature::of(&p.job) == Some(Feature::Refs))
        .expect("refs:on toggle present");
    assert!((1..=4).contains(&on_pos), "untried refs:on at #{on_pos}");
    assert_eq!(
        from_off[on_pos].job.wt02.as_ref().unwrap().no_ref_slots,
        None
    );
    // Local mutations around a `--no-ref-slots` incumbent keep `no_ref_slots = Some(true)`,
    // while the fresh `derive_recipe` scaling-law backbones clear `no_ref_slots = None`.
    let c0_off = from_off
        .iter()
        .find(|p| p.job.name.ends_with("-c0"))
        .expect("c0 present");
    assert_eq!(c0_off.job.wt02.as_ref().unwrap().no_ref_slots, Some(true));
    assert!(from_off.iter().any(|p| {
        Feature::of(&p.job) != Some(Feature::Refs)
            && p.job.wt02.as_ref().unwrap().arch.as_deref() == Some("deltanet")
            && p.job.wt02.as_ref().unwrap().no_ref_slots.is_none()
    }));
}

#[test]
fn critical_heads_zero_drift_and_distill_ft_owns_slot_zero() {
    use crate::meta::{plan_with, PlanInputs, Ranker};
    use crate::spec::ProjectSpec;

    // 1. critical: None and critical: Some(false) both omit "critical" -> 0 version_id & schema_hash drift!
    let base_sp = crate::spec::tests::asg_spec();
    let v_none = base_sp.version_id();
    let sh_none = base_sp.events.schema_hash.clone();
    assert!(base_sp.critical_heads().is_empty());

    let mut false_sp = base_sp.clone();
    false_sp.outcomes[0].critical = Some(false);
    false_sp.acts[0].critical = Some(false);
    assert!(!false_sp.to_json().contains("critical"));
    assert_eq!(false_sp.version_id(), v_none);
    assert_eq!(false_sp.events.schema_hash, sh_none);
    assert!(false_sp.critical_heads().is_empty());

    let mut crit_sp = base_sp.clone();
    crit_sp.outcomes[0].critical = Some(true);
    crit_sp.acts[0].critical = Some(true);
    let rt = ProjectSpec::from_json(&crit_sp.to_json()).unwrap();
    assert_eq!(rt.events.schema_hash, sh_none);
    assert_eq!(
        rt.critical_heads(),
        vec![
            crit_sp.outcomes[0].name.as_str(),
            crit_sp.acts[0].name.as_str()
        ]
    );
    assert!(rt.outcomes[0].is_critical() && rt.acts[0].is_critical());

    // 2. plan_with owns distill-ft top-slot promotion (slot 1 right after ranker #0, score lifted
    //    to #0's floor) under BOTH heuristic and neural Ranker, preserving non-distill slot 0 for
    //    pack() and yielding cleanly once distill-ft has already been tried on this dataset.
    let d = plan::dataset();
    let inc = crate::meta::base_job(&d, Some(50_000));
    let ckpt = "r2://blobs/sha256/champion42";
    let anti_ft = |cs: &[crate::meta::ConfigFeatures]| -> Vec<f64> {
        cs.iter()
            .map(|c| if c.distill == Some(true) { -10.0 } else { 5.0 })
            .collect()
    };
    let ranked = plan_with(
        &inc,
        &[],
        Some(&d),
        PlanInputs {
            teacher_checkpoint: Some(ckpt),
            ranker: Some(Ranker(&anti_ft)),
            ..PlanInputs::default()
        },
    );
    assert!(ranked[0].job.wt02.as_ref().unwrap().distill_from.is_none());
    let slot1 = ranked[1].job.wt02.as_ref().unwrap();
    assert_eq!(slot1.distill_from.as_deref(), Some(ckpt));
    assert!(
        slot1.lr.unwrap() < inc.wt02.as_ref().unwrap().lr.unwrap(),
        "slot 1 must be low-LR distill-ft even when external ranker down-scores distill"
    );
    assert_eq!(ranked[1].score.score, ranked[0].score.score);

    let tried = vec![ranked[1].features.clone()];
    let after_tried = plan_with(
        &inc,
        &[],
        Some(&d),
        PlanInputs {
            teacher_checkpoint: Some(ckpt),
            tried_on_dataset: &tried,
            ranker: Some(Ranker(&anti_ft)),
            ..PlanInputs::default()
        },
    );
    assert!(after_tried.iter().all(|p| p.features != ranked[1].features));
}

#[test]
fn simulator_acts_and_wt02_sim_acts_zero_drift_validation_and_cli() {
    use crate::meta::{pack, plan_with, PlanInputs};
    use crate::spec::{ActDef, ProjectSpec, Scope, SimulatorDef};
    use crate::TrainJobSpec;

    // 1. SimulatorDef.acts omitted when empty (0 schema_hash & version_id drift), validated when set.
    let mut sp = crate::spec::tests::asg_spec();
    sp.acts.push(ActDef {
        name: "follow_up".into(),
        kind: "Outbound".into(),
        field: "channel".into(),
        choices: vec!["Sms".into(), "Call".into()],
        factors: Vec::new(),
        reward: "occurs(JobBooked).within(1d)".into(),
        scope: Scope::Entity,
        propensity: None,
        critical: None,
        counterfactual_rewards: Vec::new(),
        ensemble_beta: None,
    });
    sp.simulator = Some(SimulatorDef {
        name: "asg-sim".into(),
        ..SimulatorDef::default()
    });
    sp.validate().unwrap();
    let v_empty = sp.version_id();
    let sh_empty = sp.events.schema_hash.clone();
    assert!(!sp.to_json().contains("\"acts\":[]"));

    let mut sp_multi = sp.clone();
    sp_multi.simulator = Some(
        SimulatorDef {
            name: "asg-sim".into(),
            ..SimulatorDef::default()
        }
        .acts(&["missed_call_reply", "follow_up"]),
    );
    sp_multi.validate().unwrap();
    let rt = ProjectSpec::from_json(&sp_multi.to_json()).unwrap();
    assert_eq!(rt.events.schema_hash, sh_empty);
    assert_eq!(
        rt.simulator.as_ref().unwrap().acts,
        vec!["missed_call_reply".to_string(), "follow_up".to_string()]
    );
    assert_ne!(rt.version_id(), v_empty);

    // Unknown or duplicate act names in SimulatorDef.acts fail validation.
    let mut bad_unk = sp_multi.clone();
    bad_unk.simulator.as_mut().unwrap().acts = vec!["missed_call_reply".into(), "nope".into()];
    assert!(bad_unk.validate().is_err());
    let mut bad_dup = sp_multi.clone();
    bad_dup.simulator.as_mut().unwrap().acts =
        vec!["missed_call_reply".into(), "missed_call_reply".into()];
    assert!(bad_dup.validate().is_err());

    // 2. Wt02TrainConfig.sim_acts emits --sim-acts, validates tokens & spec membership, packs cleanly.
    let mut job = TrainJobSpec::wt02_default("asg");
    {
        let w = job.wt02.as_mut().unwrap();
        w.sim = Some(true);
        w.sim_acts = Some("missed_call_reply,follow_up".into());
    }
    job.validate_for(&sp_multi).unwrap();
    let cli = job.to_cli_args().unwrap();
    assert!(cli
        .windows(2)
        .any(|w| w == ["--sim-acts", "missed_call_reply,follow_up"]));
    let rt_job = TrainJobSpec::from_json(&job.to_json()).unwrap();
    assert_eq!(
        rt_job.wt02.as_ref().unwrap().sim_acts.as_deref(),
        Some("missed_call_reply,follow_up")
    );

    // Reject malformed / duplicate / undeclared sim_acts.
    for bad in [
        "",
        "missed_call_reply,",
        "missed_call_reply,missed_call_reply",
        "missed_call_reply,bad space",
    ] {
        let mut bj = job.clone();
        bj.wt02.as_mut().unwrap().sim_acts = Some(bad.into());
        assert!(bj.validate().is_err(), "sim_acts=`{bad}` must fail");
    }
    let mut bj_unk = job.clone();
    bj_unk.wt02.as_mut().unwrap().sim_acts = Some("missed_call_reply,ghost".into());
    assert!(bj_unk.validate_for(&sp_multi).is_err());

    // Planner preserves sim_acts on sim=true candidates and strips it when sim=false or unavailable.
    let d = plan::dataset();
    let mut base = crate::meta::base_job(&d, None);
    base.wt02.as_mut().unwrap().sim = Some(true);
    base.wt02.as_mut().unwrap().sim_acts = Some("missed_call_reply,follow_up".into());
    let planned = plan_with(
        &base,
        &[],
        Some(&d),
        PlanInputs {
            simulator_available: true,
            ..PlanInputs::default()
        },
    );
    let sim_on = planned
        .iter()
        .find(|p| p.job.wt02.as_ref().unwrap().sim == Some(true))
        .expect("sim_on");
    let sim_off = planned
        .iter()
        .find(|p| p.job.wt02.as_ref().unwrap().sim.is_none())
        .expect("sim_off");
    assert_eq!(
        sim_on.job.wt02.as_ref().unwrap().sim_acts.as_deref(),
        Some("missed_call_reply,follow_up")
    );
    assert_eq!(sim_off.job.wt02.as_ref().unwrap().sim_acts, None);
    let packed = pack(&[sim_on, sim_off]).expect("pack sim_on + sim_off");
    let exp = packed.candidate_jobs();
    assert_eq!(
        exp[0].wt02.as_ref().unwrap().sim_acts.as_deref(),
        Some("missed_call_reply,follow_up")
    );
    assert_eq!(exp[1].wt02.as_ref().unwrap().sim_acts, None);

    let no_sim = plan_with(&base, &[], Some(&d), PlanInputs::default());
    assert!(no_sim
        .iter()
        .all(|p| p.job.wt02.as_ref().unwrap().sim_acts.is_none()));
}

#[test]
fn act_counterfactual_rewards_zero_drift_validation_and_roundtrip() {
    use crate::spec::{FieldSpec, FieldType, ProjectSpec};

    let mut sp = crate::spec::tests::asg_spec();
    // Add two `target_only: true` scalar reward columns matching the 2 choices (`Sms`, `Call`).
    sp.events.fields.push(FieldSpec {
        name: "cf_r_sms".into(),
        ty: FieldType::Number,
        slot: 3,
        width: 1,
        variants: Vec::new(),
        target_only: Some(true),
    });
    sp.events.fields.push(FieldSpec {
        name: "cf_r_call".into(),
        ty: FieldType::Number,
        slot: 4,
        width: 1,
        variants: Vec::new(),
        target_only: Some(true),
    });
    sp.events.obs_dim = 5;
    sp.validate().unwrap();

    // 1. Empty counterfactual_rewards omitted from JSON -> 0 schema_hash & 0 version_id drift.
    let raw_empty = sp.to_json();
    assert!(!raw_empty.contains("counterfactual_rewards"));
    let v_empty = sp.version_id();
    let sh_empty = sp.events.schema_hash.clone();

    // 2. Valid dense counterfactual_rewards passes validate(), preserves schema_hash, round-trips.
    let mut dense = sp.clone();
    dense.acts[0] = dense.acts[0]
        .clone()
        .counterfactual_rewards(["cf_r_sms", "cf_r_call"]);
    dense.validate().unwrap();
    let rt = ProjectSpec::from_json(&dense.to_json()).unwrap();
    assert_eq!(rt.events.schema_hash, sh_empty);
    assert_ne!(rt.version_id(), v_empty);
    assert_eq!(
        rt.acts[0].counterfactual_rewards,
        vec!["cf_r_sms".to_string(), "cf_r_call".to_string()]
    );

    // 3. Empty string `""` is allowed as an always-masked choice slot.
    let mut masked = sp.clone();
    masked.acts[0] = masked.acts[0]
        .clone()
        .counterfactual_rewards(["cf_r_sms", ""]);
    masked.validate().unwrap();
    let rt_masked = ProjectSpec::from_json(&masked.to_json()).unwrap();
    assert_eq!(
        rt_masked.acts[0].counterfactual_rewards,
        vec!["cf_r_sms".to_string(), String::new()]
    );

    // 4. Wrong length rejected loudly.
    let mut bad_len = sp.clone();
    bad_len.acts[0].counterfactual_rewards = vec!["cf_r_sms".into()];
    assert!(bad_len.validate().is_err());

    // 5. Non-target_only (model input) field rejected loudly to prevent label leakage!
    let mut bad_leak = sp.clone();
    bad_leak.acts[0].counterfactual_rewards = vec!["amount".into(), "cf_r_call".into()];
    let err_leak = bad_leak.validate().unwrap_err();
    assert!(
        err_leak.message.contains("target_only"),
        "expected target_only error, got {err_leak}"
    );

    // 6. Unknown or non-number field rejected loudly.
    let mut bad_unk = sp.clone();
    bad_unk.acts[0].counterfactual_rewards = vec!["missing_col".into(), "cf_r_call".into()];
    assert!(bad_unk.validate().is_err());
    let mut bad_cat = sp.clone();
    bad_cat.events.fields.push(FieldSpec {
        name: "cf_cat".into(),
        ty: FieldType::Category,
        slot: 5,
        width: 2,
        variants: vec!["A".into(), "B".into()],
        target_only: Some(true),
    });
    bad_cat.acts[0].counterfactual_rewards = vec!["cf_cat".into(), "cf_r_call".into()];
    assert!(bad_cat.validate().is_err());
}

#[test]
fn target_only_kinds_zero_drift_validation_input_schema_and_labeling() {
    use crate::input::ColumnMap;
    use crate::score::{HeadLabels, SlotEvent, TapeEvent};
    use crate::spec::{capabilities_json, unsupported_by, OutcomeDef, ProjectSpec, RankDef};

    let base = crate::spec::tests::asg_spec();
    base.validate().unwrap();
    // 1. Empty target_only_kinds omitted from JSON -> 0 schema_hash & 0 version_id drift.
    let base_json = base.to_json();
    assert!(!base_json.contains("target_only_kinds"));
    let base_vid = base.version_id();
    let base_sh = base.events.schema_hash.clone();

    // 2. Valid target_only_kinds (`JobBooked`, `Reply`) passes validate(), omits them from
    //    InputSchema::kinds, maps them to `None` in ColumnMap, preserves schema_hash, changes version_id.
    let mut sp = base.clone();
    sp.events.target_only_kinds = vec!["JobBooked".into(), "Reply".into()];
    sp.outcomes.push(OutcomeDef {
        name: "any_booking".into(),
        query: "occurs(JobBooked).within(7d)".into(),
        ..OutcomeDef::default()
    });
    sp.validate().unwrap();
    let json = sp.to_json();
    assert!(json.contains("\"target_only_kinds\":[\"JobBooked\",\"Reply\"]"));
    let rt = ProjectSpec::from_json(&json).unwrap();
    assert_eq!(rt, sp);
    assert_eq!(rt.events.schema_hash, base_sh);
    assert_ne!(rt.version_id(), base_vid);

    let inp = sp.input_schema();
    assert_eq!(inp.kinds, vec!["Inbound", "Outbound", "MarkedSpam"]);
    let cmap = ColumnMap::new(&inp, &sp.events);
    assert_eq!(cmap.kind(0), Some(0)); // Inbound
    assert_eq!(cmap.kind(1), Some(1)); // Outbound
    assert_eq!(cmap.kind(2), None); // JobBooked (target_only)
    assert_eq!(cmap.kind(3), Some(2)); // MarkedSpam
    assert_eq!(cmap.kind(4), None); // Reply (target_only)

    // 3. Capabilities gate older trainers missing `spec.events.target_only_kinds`.
    let caps = capabilities_json();
    assert_eq!(unsupported_by(&json, &caps), Ok(vec![]));
    let old_caps = caps.replacen(r#","target_only_kinds""#, "", 1);
    assert_ne!(old_caps, caps);
    assert_eq!(
        unsupported_by(&json, &old_caps),
        Ok(vec!["spec.events.target_only_kinds".to_string()])
    );

    // 4. CompiledSpec::label: target-only rows STILL score future windows of observable rows,
    //    while NEVER receiving trigger labels themselves (even for outcomes without `.at(...)`).
    let compiled = sp.compile().unwrap();
    let sms_feats = [1.0f32, 0.0, 10.0];
    let rows = vec![
        TapeEvent {
            tenant: 1,
            group: None,
            global: false,
            event: SlotEvent {
                schema: &sp.events,
                kind: 0, // Inbound
                ts_ms: 0,
                features: &sms_feats,
            },
        },
        TapeEvent {
            tenant: 1,
            group: None,
            global: false,
            event: SlotEvent {
                schema: &sp.events,
                kind: 2, // JobBooked (target_only)
                ts_ms: 1_000,
                features: &sms_feats,
            },
        },
        TapeEvent {
            tenant: 1,
            group: None,
            global: false,
            event: SlotEvent {
                schema: &sp.events,
                kind: 1, // Outbound (act)
                ts_ms: 2_000,
                features: &sms_feats,
            },
        },
        TapeEvent {
            tenant: 1,
            group: None,
            global: false,
            event: SlotEvent {
                schema: &sp.events,
                kind: 4, // Reply (target_only)
                ts_ms: 3_000,
                features: &sms_feats,
            },
        },
    ];
    let tape_end_ms = 10 * 86_400_000;
    let labels = compiled.tape_labels(&rows, tape_end_ms);
    let HeadLabels::Outcome(ref measure_alert) = labels[0] else {
        panic!("expected outcome");
    };
    assert_eq!(measure_alert, &[Some(1.0), None, None, None]);
    let HeadLabels::Outcome(ref any_booking) = labels[1] else {
        panic!("expected outcome");
    };
    // Row 0 (Inbound) sees JobBooked at row 1 -> Some(1.0).
    // Row 1 (JobBooked, target_only) MUST be None even though `any_booking` has no `.at(...)`.
    // Row 2 (Outbound) has no future JobBooked -> Some(0.0).
    // Row 3 (Reply, target_only) MUST be None.
    assert_eq!(any_booking, &[Some(1.0), None, Some(0.0), None]);
    let HeadLabels::Act(ref act_lbl) = labels[2] else {
        panic!("expected act");
    };
    assert!(act_lbl[0].is_none() && act_lbl[1].is_none() && act_lbl[3].is_none());
    assert_eq!(act_lbl[2].unwrap().reward, 1.0);

    // 5. Validation errors: unknown, duplicate, empty, all-excluded, outcome `.at()`, act kind, rank kind.
    let mut bad = base.clone();
    bad.events.target_only_kinds = vec!["NoSuchKind".into()];
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.events.target_only_kinds = vec!["JobBooked".into(), "JobBooked".into()];
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.events.target_only_kinds = vec![String::new()];
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.outcomes.clear();
    bad.acts.clear();
    bad.events.target_only_kinds = bad.events.kinds.clone();
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.events.target_only_kinds = vec!["Inbound".into()];
    assert!(bad
        .validate()
        .unwrap_err()
        .message
        .contains("cannot be a target_only kind"));

    let mut bad = base.clone();
    bad.events.target_only_kinds = vec!["Outbound".into()];
    assert!(bad
        .validate()
        .unwrap_err()
        .message
        .contains("act kind `Outbound` cannot be a target_only kind"));

    let mut bad = base.clone();
    bad.ranks.push(RankDef {
        name: "r".into(),
        decision: "Inbound".into(),
        candidate: "MarkedSpam".into(),
        relevance: "occurs(Reply).within(1d)".into(),
        ..RankDef::default()
    });
    bad.events.target_only_kinds = vec!["MarkedSpam".into()];
    assert!(bad
        .validate()
        .unwrap_err()
        .message
        .contains("rank candidate kind `MarkedSpam` cannot be a target_only kind"));
}

#[test]
fn at_trigger_inline_target_queries_and_nan_masking() {
    use crate::outcome::{Query, ValueType};
    use crate::score::{HeadLabels, SlotEvent, TapeEvent};
    use crate::spec::{capabilities_json, unsupported_by, FieldSpec, FieldType, OutcomeDef};

    // 1. Parse, canonical print, value_type, window_ms, and capabilities gate.
    let q_val = Query::parse("value(inline_r).at_trigger().at(Inbound)").unwrap();
    assert_eq!(
        q_val.to_string(),
        "value(inline_r).last().at_trigger().at(Inbound)"
    );
    assert_eq!(Query::parse(&q_val.to_string()).unwrap(), q_val);
    assert_eq!(q_val.value_type(), ValueType::Number);
    assert_eq!(q_val.window_ms(), Some(0));

    let q_bool =
        Query::parse("occurs(Inbound.where(agreed>0.5)).at_trigger().at(Inbound.where(agreed>-1))")
            .unwrap();
    assert_eq!(
        q_bool.to_string(),
        "occurs(Inbound.where(agreed>0.5)).at_trigger().at(Inbound.where(agreed>-1))"
    );
    assert_eq!(q_bool.value_type(), ValueType::Bool);
    assert_eq!(q_bool.window_ms(), Some(0));
    assert!(Query::parse("value(inline_r).at_trigger(1ms)").is_err());

    // 2. End-to-end labeling on inline `#[watt(target)]` columns (`NaN` -> None, finite -> Some(v),
    //    zero right-censoring even at `ts == tape_end_ms`, parity between Query::evaluate and CompiledSpec).
    let mut sp = crate::spec::tests::asg_spec();
    sp.events.fields.push(FieldSpec {
        name: "agreed".into(),
        ty: FieldType::Number,
        slot: 3,
        width: 1,
        variants: Vec::new(),
        target_only: Some(true),
    });
    sp.events.fields.push(FieldSpec {
        name: "inline_r".into(),
        ty: FieldType::Number,
        slot: 4,
        width: 1,
        variants: Vec::new(),
        target_only: Some(true),
    });
    sp.events.obs_dim = 5;
    sp.outcomes = vec![
        OutcomeDef {
            name: "agreed_bool".into(),
            query: "occurs(Inbound.where(agreed>0.5)).at_trigger().at(Inbound.where(agreed>-1))"
                .into(),
            ..OutcomeDef::default()
        },
        OutcomeDef {
            name: "inline_score".into(),
            query: "value(inline_r).at_trigger().at(Inbound)".into(),
            ..OutcomeDef::default()
        },
    ];
    sp.acts[0].reward = "value(inline_r).at_trigger()".into();
    sp.validate().unwrap();

    let caps = capabilities_json();
    let sp_json = sp.to_json();
    assert_eq!(unsupported_by(&sp_json, &caps), Ok(vec![]));
    let old_caps = caps.replacen(r#""at_trigger","#, "", 1);
    assert_ne!(old_caps, caps);
    assert_eq!(
        unsupported_by(&sp_json, &old_caps),
        Ok(vec!["query_ops.at_trigger".to_string()])
    );

    let symlog = |x: f32| x.signum() * x.abs().ln_1p();
    let f0 = [1.0f32, 0.0, 1.0, symlog(1.0), symlog(2.5)]; // Inbound: agreed=1.0, inline_r=2.5
    let f1 = [1.0f32, 0.0, 1.0, symlog(0.0), symlog(-0.5)]; // Inbound: agreed=0.0, inline_r=-0.5
    let f2 = [1.0f32, 0.0, 1.0, f32::NAN, f32::NAN]; // Inbound: both unobserved (NaN -> None!)
    let f3 = [0.0f32, 1.0, 1.0, f32::NAN, symlog(3.25)]; // Outbound: act reward inline_r=3.25
    let rows = vec![
        TapeEvent {
            tenant: 7,
            group: None,
            global: false,
            event: SlotEvent {
                schema: &sp.events,
                kind: 0,
                ts_ms: 1000,
                features: &f0,
            },
        },
        TapeEvent {
            tenant: 7,
            group: None,
            global: false,
            event: SlotEvent {
                schema: &sp.events,
                kind: 0,
                ts_ms: 2000,
                features: &f1,
            },
        },
        TapeEvent {
            tenant: 7,
            group: None,
            global: false,
            event: SlotEvent {
                schema: &sp.events,
                kind: 0,
                ts_ms: 3000,
                features: &f2,
            },
        },
        TapeEvent {
            tenant: 7,
            group: None,
            global: false,
            event: SlotEvent {
                schema: &sp.events,
                kind: 1,
                ts_ms: 3000,
                features: &f3,
            },
        },
    ];
    let compiled = sp.compile().unwrap();
    // tape_end_ms == last event ts_ms: zero right-censoring on `.at_trigger()`!
    let labels = compiled.tape_labels(&rows, 3000);
    let HeadLabels::Outcome(ref agreed_out) = labels[0] else {
        panic!("expected outcome");
    };
    let HeadLabels::Outcome(ref score_out) = labels[1] else {
        panic!("expected outcome");
    };
    let HeadLabels::Act(ref act_out) = labels[2] else {
        panic!("expected act");
    };
    assert_eq!(agreed_out, &[Some(1.0), Some(0.0), None, None]);
    assert!((score_out[0].unwrap() - 2.5).abs() < 1e-5, "{score_out:?}");
    assert!((score_out[1].unwrap() + 0.5).abs() < 1e-5, "{score_out:?}");
    assert!(score_out[2].is_none() && score_out[3].is_none());
    assert!(act_out[0].is_none() && act_out[1].is_none() && act_out[2].is_none());
    assert!((act_out[3].unwrap().reward - 3.25).abs() < 1e-5);

    // Exact parity with uncompiled `Query::evaluate`.
    let slots: Vec<SlotEvent<'_>> = rows.iter().map(|r| r.event).collect();
    let mut direct_bool = vec![None; rows.len()];
    let mut direct_val = vec![None; rows.len()];
    q_bool.evaluate(&slots, 3000, &mut direct_bool);
    q_val.evaluate(&slots, 3000, &mut direct_val);
    assert_eq!(&direct_bool, agreed_out);
    assert_eq!(&direct_val, score_out);
}

#[test]
fn project_spec_ensemble_k_and_beta_zero_drift_validation_and_capabilities() {
    use crate::spec::{capabilities_json, unsupported_by, ProjectSpec, MAX_ENSEMBLE};

    let base = crate::spec::tests::asg_spec();
    base.validate().unwrap();
    let base_json = base.to_json();
    assert!(!base_json.contains("ensemble_k") && !base_json.contains("ensemble_beta"));
    let base_vid = base.version_id();
    let base_sh = base.events.schema_hash.clone();

    // 1. Valid `.ensemble(k, beta)` round-trips cleanly, preserves schema_hash, updates version_id.
    let ens = base.clone().ensemble(4, 0.5);
    ens.validate().unwrap();
    let ens_json = ens.to_json();
    assert!(ens_json.contains("\"ensemble_k\":4") && ens_json.contains("\"ensemble_beta\":0.5"));
    let rt = ProjectSpec::from_json(&ens_json).unwrap();
    assert_eq!(rt, ens);
    assert_eq!(rt.events.schema_hash, base_sh);
    assert_ne!(rt.version_id(), base_vid);

    // Boundary values: k=1, k=MAX_ENSEMBLE, beta=0.0 are valid.
    base.clone()
        .ensemble_k(1)
        .ensemble_beta(0.0)
        .validate()
        .unwrap();
    base.clone().ensemble(MAX_ENSEMBLE, 2.0).validate().unwrap();

    // 2. Capabilities advertise `spec.ensemble_k` and `spec.ensemble_beta`.
    let caps = capabilities_json();
    assert_eq!(unsupported_by(&ens_json, &caps), Ok(vec![]));
    let old_caps = caps
        .replacen(r#","ensemble_k""#, "", 1)
        .replacen(r#","ensemble_beta""#, "", 1);
    assert_ne!(old_caps, caps);
    assert_eq!(
        unsupported_by(&ens_json, &old_caps),
        Ok(vec![
            "spec.ensemble_k".to_string(),
            "spec.ensemble_beta".to_string()
        ])
    );

    // 3. Invalid ensemble_k / ensemble_beta rejected loudly.
    assert_eq!(
        base.clone().ensemble_k(0).validate().unwrap_err().field,
        "ensemble_k"
    );
    assert_eq!(
        base.clone()
            .ensemble_k(MAX_ENSEMBLE + 1)
            .validate()
            .unwrap_err()
            .field,
        "ensemble_k"
    );
    for bad_beta in [-0.01f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            base.clone()
                .ensemble_beta(bad_beta)
                .validate()
                .unwrap_err()
                .field,
            "ensemble_beta"
        );
    }

    // 4. Per-act `ActDef.ensemble_beta`: omitted when None (0 drift), validated finite >= 0.0,
    //    advertised in capabilities_json under `spec.act.ensemble_beta`.
    let mut per_act = base.clone().ensemble(8, 2.5);
    assert!(!per_act.to_json().contains("\"acts\":[{\"name\":\"missed_call_reply\",\"kind\":\"Outbound\",\"field\":\"channel\",\"choices\":[\"Sms\",\"Call\"],\"reward\":\"occurs(Reply).within(2h)\",\"ensemble_beta\""));
    let vid_before_act_beta = per_act.version_id();
    per_act.acts[0] = per_act.acts[0].clone().ensemble_beta(0.0);
    per_act.validate().unwrap();
    let per_act_json = per_act.to_json();
    assert!(
        per_act_json.contains("\"ensemble_beta\":0"),
        "{per_act_json}"
    );
    assert_eq!(ProjectSpec::from_json(&per_act_json).unwrap(), per_act);
    assert_eq!(per_act.events.schema_hash, base_sh);
    assert_ne!(per_act.version_id(), vid_before_act_beta);
    assert_eq!(unsupported_by(&per_act_json, &caps), Ok(vec![]));
    let old_act_caps = caps.replacen(
        r#""counterfactual_rewards","ensemble_beta"]"#,
        r#""counterfactual_rewards"]"#,
        1,
    );
    assert_ne!(old_act_caps, caps);
    assert_eq!(
        unsupported_by(&per_act_json, &old_act_caps),
        Ok(vec!["spec.act.ensemble_beta".to_string()])
    );
    for bad_beta in [-0.5f32, f32::NAN, f32::INFINITY] {
        let mut bad = base.clone();
        bad.acts[0] = bad.acts[0].clone().ensemble_beta(bad_beta);
        assert_eq!(bad.validate().unwrap_err().field, "acts");
    }
}
