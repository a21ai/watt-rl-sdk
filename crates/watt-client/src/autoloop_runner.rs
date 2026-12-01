//! Pull-based 5-step Autonomous Self-Improvement Runner (`AutoLoopRunner`).
//!
//! Eliminates bespoke submit/callback/eval/promote loops across all 7 verticals:
//! 1. Run `export_fn` → upload PII-scrubbed shards + `manifest.json` to R2
//!    (`pii_scrubbed: true`, `*lockbox*` hard-rejected).
//! 2. Submit `SandboxJobSpec` (`dataset_manifest_url: Some("r2://<project>/manifest.json")`)
//!    → `wait_until_done` (no submit-then-fetch race!).
//! 3. Pull `candidate.wrl6`/`.bin` via `WattSandboxClient::download_artifact`
//!    (zero inbound callback URLs needed from off-cluster RTX 4090s!).
//! 4. Call `stamp_wmd1_footer` if missing (`schema_hash`, `dataset_hash`, `git_sha`,
//!    `val_score`), then run mandatory local `lockbox_eval_fn(&candidate_bytes) -> EvalSummary`
//!    (impossible to promote without passing a real local sealed-lockbox gate!).
//! 5. Atomically promote into `ChampionStore` so `VerifiedEngine` hot-reloads + auto-warms.

use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use watt_rl_sdk::{
    stamp_wmd1_footer, AutoRetrainConfig, ChampionStore, EvalSummary, PolicyMetadata,
    PromoteOutcome, ReplayAuditReport, SandboxJobSpec,
};

use crate::auth::WattConfig;
use crate::dataset::{
    IncrementalDataset, IncrementalSyncReport, PartitionRef, R2Config, R2Publisher,
};
use crate::sandbox::WattSandboxClient;

/// One PII-scrubbed dataset shard produced by `export_fn` for R2 upload.
#[derive(Debug, Clone)]
pub struct ExportedShard {
    /// Shard filename (e.g. `"20261201.wt02.zst"` or `"obs.bin"`). `*lockbox*` is hard-rejected.
    pub name: String,
    /// Raw shard bytes.
    pub bytes: Vec<u8>,
}

/// Output of `export_fn` passed to [`AutoLoopRunner::run_once`].
#[derive(Debug, Clone)]
pub struct ExportedDataset {
    /// Must be explicitly `true` or the runner refuses to upload.
    pub pii_scrubbed: bool,
    /// Human-readable audit tag describing the scrubber applied (e.g. `"no-pii-v1"`).
    pub scrub_policy: String,
    /// Shards to upload under `<vertical_id>/<name>`.
    pub shards: Vec<ExportedShard>,
}

/// Configuration for [`AutoLoopRunner`].
#[derive(Debug, Clone)]
pub struct AutoLoopRunConfig {
    pub retrain: AutoRetrainConfig,
    /// Artifact name to pull from the completed sandbox job (e.g. `"candidate.wrl6"`).
    pub artifact_name: String,
    /// Expected `FeatureCodec::schema_hash()` stamped onto `WMD1` if missing and verified if present.
    pub schema_hash: u64,
    /// Optional 64-bit git SHA prefix stamped onto `WMD1`.
    pub git_sha_prefix: u64,
    /// Optional explicit policy shape `(obs_dim, hidden_size, num_layers, num_actions)` for raw `.bin` weights.
    pub shape_hint: Option<(u32, u32, u16, u16)>,
    /// Sandbox job timeout in seconds.
    pub job_timeout_secs: u64,
    /// Poll interval while waiting for `wait_until_done`.
    pub poll_interval: Duration,
    /// Maximum wall-clock wait for `wait_until_done`.
    pub max_wait: Duration,
    /// Optional incumbent lockbox evaluation to beat.
    pub incumbent_eval: Option<EvalSummary>,
}

impl AutoLoopRunConfig {
    #[must_use]
    pub fn new(retrain: AutoRetrainConfig, schema_hash: u64) -> Self {
        let artifact_name = if retrain.champion_filename.ends_with(".bin") {
            "candidate.bin".to_string()
        } else {
            "candidate.wrl6".to_string()
        };
        Self {
            retrain,
            artifact_name,
            schema_hash,
            git_sha_prefix: 0,
            shape_hint: None,
            job_timeout_secs: 3600,
            poll_interval: Duration::from_secs(10),
            max_wait: Duration::from_secs(3900),
            incumbent_eval: None,
        }
    }
}

/// Complete audit trail returned by [`AutoLoopRunner::run_once`] / [`AutoLoopRunner::run_once_audited`].
#[derive(Debug, Clone)]
pub struct AutoLoopRunOutcome {
    pub job_id: String,
    pub manifest_url: String,
    pub dataset_hash_prefix: u64,
    pub candidate_bytes: usize,
    pub meta: PolicyMetadata,
    pub eval: EvalSummary,
    pub replay_audit: Option<ReplayAuditReport>,
    pub promote: PromoteOutcome,
}

/// Canonical pull-based 5-step autonomous self-improvement runner.
///
/// Supports both **keyless `WATT_API_KEY`-only** uploads (`AutoLoopRunner::new_keyless` /
/// `AutoLoopRunner::new_auto`) via `watt-mc`'s `POST /v1/datasets/presign` broker AND
/// direct S3v4 `R2Config` uploads (`AutoLoopRunner::new`).
pub struct AutoLoopRunner {
    pub config: AutoLoopRunConfig,
    pub r2: Option<R2Config>,
    pub publisher: R2Publisher,
    pub sandbox: WattSandboxClient,
    pub store: ChampionStore,
}

impl AutoLoopRunner {
    /// Construct a runner with explicit direct `R2Config` credentials (backwards-compatible).
    #[must_use]
    pub fn new(
        config: AutoLoopRunConfig,
        watt_cfg: WattConfig,
        r2: R2Config,
        store: ChampionStore,
    ) -> Self {
        let agent = watt_cfg.agent();
        let publisher = R2Publisher::with_agent(r2.clone(), agent);
        let sandbox = WattSandboxClient::new(watt_cfg);
        Self {
            config,
            r2: Some(r2),
            publisher,
            sandbox,
            store,
        }
    }

    /// Construct a **keyless** runner using only `WATT_API_KEY` + `WATT_BASE_URL`
    /// (`POST /v1/datasets/presign`, zero `WATT_R2_*` credentials required).
    #[must_use]
    pub fn new_keyless(
        config: AutoLoopRunConfig,
        watt_cfg: WattConfig,
        store: ChampionStore,
    ) -> Self {
        let publisher = R2Publisher::from_watt_config(&watt_cfg);
        let sandbox = WattSandboxClient::new(watt_cfg);
        Self {
            config,
            r2: None,
            publisher,
            sandbox,
            store,
        }
    }

    /// Construct a runner that auto-selects keyless `POST /v1/datasets/presign` whenever
    /// `WATT_R2_ACCESS_KEY_ID` is unset, or direct R2 if explicitly configured in env.
    #[must_use]
    pub fn new_auto(
        config: AutoLoopRunConfig,
        watt_cfg: WattConfig,
        store: ChampionStore,
    ) -> Self {
        let publisher = R2Publisher::auto(&watt_cfg.base_url, &watt_cfg.api_key);
        let sandbox = WattSandboxClient::new(watt_cfg);
        Self {
            config,
            r2: None,
            publisher,
            sandbox,
            store,
        }
    }

    /// Execute the full 5-step pull-based self-improvement pipeline once:
    /// 1. Export & validate PII-scrubbed shards (`*lockbox*` hard-rejected) → upload to R2 + `manifest.json`.
    /// 2. Submit `SandboxJobSpec` (`dataset_manifest_url: Some("r2://<project>/manifest.json")`) → `wait_until_done`.
    /// 3. Pull `candidate.wrl6`/`.bin` via `WattSandboxClient::download_artifact`.
    /// 4. Stamp/verify `WMD1` footer (`stamp_wmd1_footer`) → run mandatory local `lockbox_eval_fn`.
    /// 5. Atomically promote into `ChampionStore` (`promote_if_better`).
    pub fn run_once<E, L>(
        &self,
        export_fn: E,
        lockbox_eval_fn: L,
    ) -> Result<AutoLoopRunOutcome, String>
    where
        E: FnOnce() -> Result<ExportedDataset, String>,
        L: FnOnce(&[u8]) -> Result<EvalSummary, String>,
    {
        self.run_once_audited(
            export_fn,
            None::<fn(&[u8]) -> Result<ReplayAuditReport, String>>,
            lockbox_eval_fn,
        )
    }

    /// Same as [`Self::run_once`], with an optional pre-flight `verify_replay_determinism`
    /// audit (`replay_audit_fn`) that blocks promotion if `live_logits != replayed_logits`.
    pub fn run_once_audited<E, A, L>(
        &self,
        export_fn: E,
        replay_audit_fn: Option<A>,
        lockbox_eval_fn: L,
    ) -> Result<AutoLoopRunOutcome, String>
    where
        E: FnOnce() -> Result<ExportedDataset, String>,
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnOnce(&[u8]) -> Result<EvalSummary, String>,
    {
        let project = &self.config.retrain.vertical_id;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);

        // Step 1: Run export_fn, enforce PII-scrub + no-lockbox, upload shards + manifest.json via R2Publisher.
        let dataset = export_fn()?;
        if !dataset.pii_scrubbed {
            return Err(format!(
                "refusing AutoLoopRunner upload for `{project}`: pii_scrubbed must be true"
            ));
        }
        let shard_refs: Vec<(&str, &[u8])> = dataset
            .shards
            .iter()
            .map(|s| (s.name.as_str(), s.bytes.as_slice()))
            .collect();
        let publish =
            self.publisher
                .publish_shards(project, &dataset.scrub_policy, &shard_refs)?;
        let dataset_hash_prefix = publish.dataset_hash_prefix;
        let manifest_url = publish.manifest_url;

        // Step 2..5: Submit -> wait -> pull -> stamp/eval/audit -> promote.
        self.finish_from_manifest(
            manifest_url,
            dataset_hash_prefix,
            now_ms,
            replay_audit_fn,
            lockbox_eval_fn,
        )
    }

    /// Optional incremental export helper backed by [`IncrementalDataset`] (`published.json`
    /// sealed-partition ledger): skips already-sealed partitions with 0 disk I/O, 0 hashes, and
    /// 0 network calls, then runs Steps 2–5 (submit → wait → pull → stamp/eval/audit → promote).
    pub fn run_once_incremental<F, A, L>(
        &self,
        ledger_path: impl AsRef<Path>,
        scrub_policy: &str,
        partitions: &[PartitionRef],
        read_bytes_fn: F,
        replay_audit_fn: Option<A>,
        lockbox_eval_fn: L,
    ) -> Result<(IncrementalSyncReport, AutoLoopRunOutcome), String>
    where
        F: FnMut(&str) -> Result<Vec<u8>, String>,
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnOnce(&[u8]) -> Result<EvalSummary, String>,
    {
        let project = &self.config.retrain.vertical_id;
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as i64);
        let inc = IncrementalDataset::open(ledger_path, self.publisher.clone())
            .map_err(|e| format!("open incremental ledger: {e}"))?;
        let sync = inc.sync_partitions(project, scrub_policy, partitions, read_bytes_fn)?;
        let outcome = self.finish_from_manifest(
            sync.manifest_url.clone(),
            sync.dataset_hash_prefix,
            now_ms,
            replay_audit_fn,
            lockbox_eval_fn,
        )?;
        Ok((sync, outcome))
    }

    fn finish_from_manifest<A, L>(
        &self,
        manifest_url: String,
        dataset_hash_prefix: u64,
        now_ms: i64,
        replay_audit_fn: Option<A>,
        lockbox_eval_fn: L,
    ) -> Result<AutoLoopRunOutcome, String>
    where
        A: FnOnce(&[u8]) -> Result<ReplayAuditReport, String>,
        L: FnOnce(&[u8]) -> Result<EvalSummary, String>,
    {
        // Step 2: Submit pull-based SandboxJobSpec -> wait_until_done.
        let mut spec =
            SandboxJobSpec::from_config(&self.config.retrain, self.config.job_timeout_secs);
        spec.dataset_manifest_url = Some(manifest_url.clone());
        spec.champion_callback_url = None;
        if !spec
            .artifact_paths
            .iter()
            .any(|p| p == &self.config.artifact_name)
        {
            spec.artifact_paths.push(self.config.artifact_name.clone());
        }

        let submitted = self.sandbox.submit(&spec)?;
        let done = self.sandbox.wait_until_done(
            &submitted.id,
            self.config.poll_interval,
            self.config.max_wait,
        )?;
        if !done.is_success() {
            return Err(format!(
                "sandbox job {} finished unsuccessfully (status={}, exit_code={:?}, error={:?})",
                done.id, done.status, done.exit_code, done.error
            ));
        }

        // Step 3: Pull candidate artifact directly (zero inbound callbacks).
        let mut candidate_bytes = self
            .sandbox
            .download_artifact(&done.id, &self.config.artifact_name)?;
        if candidate_bytes.is_empty() {
            return Err(format!(
                "sandbox job {} returned empty artifact `{}`",
                done.id, self.config.artifact_name
            ));
        }

        // Step 4: Stamp/verify WMD1 footer if missing, then run mandatory local sealed-lockbox eval.
        let (obs_dim, hidden_size, num_layers, num_actions) =
            self.config.shape_hint.unwrap_or((0, 0, 0, 0));
        let base_meta = PolicyMetadata {
            obs_dim,
            hidden_size,
            num_layers,
            num_actions,
            sdk_major: 0,
            sdk_minor: 7,
            sdk_patch: 2,
            flags: 0,
            val_score: 0.0,
            git_sha_prefix: self.config.git_sha_prefix,
            dataset_hash_prefix,
            schema_hash: self.config.schema_hash,
            trained_at_ms: now_ms,
        };
        let mut stamped_meta = stamp_wmd1_footer(&mut candidate_bytes, base_meta)
            .map_err(|e| format!("WMD1 footer stamp/verify failed: {e}"))?;

        let eval = lockbox_eval_fn(&candidate_bytes)?;
        if stamped_meta.val_score == 0.0 && eval.trimmed_mean_top_k.is_finite() {
            stamped_meta.val_score = eval.trimmed_mean_top_k;
            // Upgrade val_score in-place via idempotent `stamp_wmd1_footer` (never double-appends!).
            stamped_meta = stamp_wmd1_footer(&mut candidate_bytes, stamped_meta)
                .map_err(|e| format!("WMD1 footer val_score update failed: {e}"))?;
        }

        let replay_audit = if let Some(audit_fn) = replay_audit_fn {
            let report = audit_fn(&candidate_bytes)?;
            if !report.ok {
                return Err(format!(
                    "pre-flight replay determinism audit failed: checked={}, action_mismatches={}, max_logit_diff={:.2e}",
                    report.checked, report.action_mismatches, report.max_logit_diff
                ));
            }
            Some(report)
        } else {
            None
        };

        // Step 5: Atomically promote into ChampionStore (triggers VerifiedEngine hot-reload + warmup).
        let promote = self
            .store
            .promote_if_better(
                &self.config.retrain,
                &candidate_bytes,
                &eval,
                self.config.incumbent_eval.as_ref(),
            )
            .map_err(|e| format!("ChampionStore promote failed: {e}"))?;

        Ok(AutoLoopRunOutcome {
            job_id: done.id,
            manifest_url,
            dataset_hash_prefix,
            candidate_bytes: candidate_bytes.len(),
            meta: stamped_meta,
            eval,
            replay_audit,
            promote,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use std::thread;
    use watt_rl_sdk::{
        schema_hash_fields, DecisionHead, HeadKind, MultiHeadPolicy, VerifiedPolicy,
        POLICY_FOOTER_BYTES,
    };

    fn make_raw_wrl6() -> Vec<u8> {
        let pol = MultiHeadPolicy::new(
            4,
            4,
            1,
            vec![0.1; 16],
            vec![0.0; 4],
            vec![vec![0.05; 48]],
            vec![vec![0.0; 12]],
            vec![DecisionHead::with_kind("a", HeadKind::Discrete, 2, 4, vec![0.1; 8], vec![0.0; 2])
                .unwrap()],
            vec![],
            0.0,
        )
        .unwrap();
        pol.to_bytes()
    }

    #[test]
    fn autoloop_runner_5_step_pipeline_and_guards() {
        let candidate_raw = Arc::new(make_raw_wrl6());
        let status_polls = Arc::new(AtomicUsize::new(0));
        let r2_puts = Arc::new(AtomicUsize::new(0));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cand_srv = Arc::clone(&candidate_raw);
        let polls_srv = Arc::clone(&status_polls);
        let puts_srv = Arc::clone(&r2_puts);

        let srv = thread::spawn(move || {
            for stream in listener.incoming().take(7) {
                let mut s = stream.unwrap();
                let mut req_bytes = Vec::new();
                let mut chunk = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = s.read(&mut chunk).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_bytes.extend_from_slice(&chunk[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = req_bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&req_bytes[..pos]);
                            for line in hdr.lines() {
                                if let Some(v) = line
                                    .strip_prefix("Content-Length:")
                                    .or_else(|| line.strip_prefix("content-length:"))
                                {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if req_bytes.len() >= he + content_len {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&req_bytes);
                let first = req.lines().next().unwrap_or("");
                if first.starts_with("HEAD ") {
                    let _ = s.write_all(
                        b"HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                } else if first.starts_with("PUT ") {
                    puts_srv.fetch_add(1, Ordering::Relaxed);
                    let _ = s.write_all(
                        b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 0\r\n\r\n",
                    );
                } else if first.starts_with("POST /v1/sandbox/jobs") {
                    let body = r#"{"id":"job-42","status":"queued"}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if first.starts_with("GET /v1/sandbox/jobs/job-42/artifacts/") {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
                        cand_srv.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(&cand_srv);
                } else if first.starts_with("GET /v1/sandbox/jobs/job-42") {
                    let p = polls_srv.fetch_add(1, Ordering::Relaxed);
                    let body = if p == 0 {
                        r#"{"id":"job-42","status":"running"}"#
                    } else {
                        r#"{"id":"job-42","status":"succeeded","exit_code":0}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = s.write_all(resp.as_bytes());
                }
            }
        });

        let base = format!("http://{addr}");
        let dir = std::env::temp_dir().join(format!("watt_autoloop_runner_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChampionStore::open(&dir).unwrap();
        let schema_hash = schema_hash_fields(1, 4, &["f0", "f1", "f2", "f3"]);
        let mut run_cfg = AutoLoopRunConfig::new(
            AutoRetrainConfig::default_for("quant", "https://github.com/a21ai/quant"),
            schema_hash,
        );
        run_cfg.poll_interval = Duration::from_millis(5);
        run_cfg.max_wait = Duration::from_secs(5);

        let runner = AutoLoopRunner::new(
            run_cfg,
            WattConfig::new(&base, "test-key"),
            R2Config {
                endpoint: base,
                bucket: "watt-rl-datasets".into(),
                access_key_id: "AKIA".into(),
                secret_access_key: "SECRET".into(),
            },
            store.clone(),
        );

        // Guard 1: refuses pii_scrubbed == false
        assert!(runner
            .run_once(
                || Ok(ExportedDataset {
                    pii_scrubbed: false,
                    scrub_policy: String::new(),
                    shards: vec![ExportedShard {
                        name: "20261201.wt02".into(),
                        bytes: vec![1, 2, 3],
                    }],
                }),
                |_| unreachable!(),
            )
            .is_err());

        // Guard 2: refuses *lockbox* shard
        assert!(runner
            .run_once(
                || Ok(ExportedDataset {
                    pii_scrubbed: true,
                    scrub_policy: "no-pii-v1".into(),
                    shards: vec![ExportedShard {
                        name: "sealed_lockbox.wt02".into(),
                        bytes: vec![1, 2, 3],
                    }],
                }),
                |_| unreachable!(),
            )
            .is_err());

        // Full 5-step happy path
        let outcome = runner
            .run_once(
                || {
                    Ok(ExportedDataset {
                        pii_scrubbed: true,
                        scrub_policy: "no-pii-v1".into(),
                        shards: vec![ExportedShard {
                            name: "20261201.wt02".into(),
                            bytes: b"shard-payload".to_vec(),
                        }],
                    })
                },
                |cand_bytes| {
                    // Verify WMD1 footer was already stamped before lockbox_eval_fn!
                    let (_, meta) = PolicyMetadata::strip_from(cand_bytes)
                        .expect("WMD1 stamped before lockbox eval");
                    assert_eq!(meta.schema_hash, schema_hash);
                    Ok(EvalSummary {
                        num_episodes: 20,
                        num_active: 16,
                        mean_return: 1.5,
                        median_return: 1.2,
                        median_active_return: 1.3,
                        trimmed_mean_top_k: 1.1,
                        win_rate: 0.75,
                        active_rate: 0.8,
                        max_drawdown: 0.05,
                        worst_episode: -0.2,
                        best_episode: 3.0,
                    })
                },
            )
            .expect("full 5-step pipeline succeeds");

        assert_eq!(outcome.job_id, "job-42");
        assert_eq!(outcome.manifest_url, "r2://quant/manifest.json");
        assert_eq!(outcome.meta.schema_hash, schema_hash);
        assert!((outcome.meta.val_score - 1.1).abs() < 1e-6);
        assert_eq!(outcome.promote, PromoteOutcome::Promoted { generation: 1 });
        assert_eq!(r2_puts.load(Ordering::Relaxed), 2); // shard + manifest.json
        assert!(store.champion_path().exists());

        // Regression guard: promoted file has EXACTLY one 56-byte WMD1 footer and loads via VerifiedPolicy!
        let promoted_bytes = std::fs::read(store.champion_path()).unwrap();
        assert_eq!(
            promoted_bytes.len(),
            candidate_raw.len() + POLICY_FOOTER_BYTES
        );
        let (_pol, verified_meta) =
            VerifiedPolicy::from_bytes_verified(&promoted_bytes, schema_hash, 4)
                .expect("promoted checkpoint passes VerifiedPolicy::from_bytes_verified");
        assert_eq!(verified_meta.schema_hash, schema_hash);
        assert!((verified_meta.val_score - 1.1).abs() < 1e-6);

        let _ = srv.join();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
