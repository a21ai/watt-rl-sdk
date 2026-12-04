//! Fleet-Parallel `/v1/train/jobs` Hyperparameter Sweep Orchestrator (`SweepRunner`, `v0.8.2`).
//!
//! Pairs [`Protein`] (Pareto-frontier cost-aware GP optimizer) with [`WattTrainClient`] to fan
//! out waves of `k` parallel native training jobs across all idle Watt nodes (4090s + Macs),
//! download each finished candidate artifact, evaluate it on a caller-supplied **sealed local
//! lockbox**, feed `(config, lockbox_score, wall_secs, is_failure)` back into `Protein::observe`,
//! checkpoint state to JSONL after every wave, and return the winning candidate + leaderboard.

use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use watt_rl_sdk::{
    append_fleet_experiment, append_fleet_experiment_to, ExperimentRecord, ExperimentVerdict,
    LcbGate, LineageEntry, LineageLog, MetricDirection, MetricSpec, Protein, TrainJobSpec,
    TrialConfig,
};

use crate::train::WattTrainClient;

/// Downloaded candidate artifact from one completed fleet training trial.
#[derive(Debug, Clone)]
pub struct TrialArtifact {
    pub trial_id: u64,
    pub job_id: String,
    pub node: Option<String>,
    pub bytes: Vec<u8>,
    pub wall_secs: f64,
}

/// Sealed local lockbox evaluation result returned by the caller's `eval_fn`.
#[derive(Debug, Clone, Default)]
pub struct TrialEval {
    /// Higher-is-better sealed lockbox score fed back to [`Protein::observe`].
    pub score: f64,
    /// Optional breakdown metrics logged to [`LineageLog`] if attached.
    pub metrics: Vec<MetricSpec>,
    /// Optional per-episode / per-sample returns for automatic [`LcbGate`] paired promotion gating.
    pub returns: Vec<f32>,
}

impl TrialEval {
    #[must_use]
    pub fn new(score: f64) -> Self {
        Self {
            score,
            metrics: Vec::new(),
            returns: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_metrics(mut self, metrics: Vec<MetricSpec>) -> Self {
        self.metrics = metrics;
        self
    }

    /// Attach per-episode / per-sample returns for automatic [`LcbGate`] gating in [`SweepRunner`].
    #[must_use]
    pub fn with_returns(mut self, returns: Vec<f32>) -> Self {
        self.returns = returns;
        self
    }
}

/// Automatic Fleet Experiment Ledger configuration for [`SweepRunner`] (`v0.9.5`).
#[derive(Debug, Clone)]
pub struct FleetLineageConfig {
    pub project: String,
    pub model: String,
    pub capability: String,
    pub arch: String,
    pub baseline: f64,
    pub ceiling: Option<f64>,
    pub direction: MetricDirection,
    pub metric_desc: String,
    pub lineage_dir: Option<PathBuf>,
}

/// Leaderboard entry for one completed (or failed) sweep trial.
#[derive(Debug, Clone)]
pub struct TrialRecord {
    pub trial_id: u64,
    pub job_id: Option<String>,
    pub node: Option<String>,
    pub config: TrialConfig,
    pub score: f64,
    pub wall_secs: f64,
    pub is_failure: bool,
    pub error: Option<String>,
}

/// Final summary returned by [`SweepRunner::run`].
#[derive(Debug, Clone)]
pub struct SweepReport {
    /// Highest-scoring non-failed trial across the sweep.
    pub best: Option<TrialRecord>,
    /// Raw candidate checkpoint bytes for [`Self::best`].
    pub best_artifact: Option<Vec<u8>>,
    /// All executed trials sorted by `score` descending (failures last).
    pub trials: Vec<TrialRecord>,
    /// Indices into `protein.observations()` forming the `(score, wall_secs)` Pareto frontier.
    pub pareto_indices: Vec<usize>,
}

/// Fleet-parallel `/v1/train/jobs` sweep orchestrator powered by [`Protein`].
pub struct SweepRunner {
    pub train: WattTrainClient,
    pub protein: Protein,
    pub parallelism: usize,
    pub max_trials: usize,
    pub artifact_name: String,
    pub poll_interval: Duration,
    pub max_wait: Duration,
    pub state_path: Option<PathBuf>,
    pub lineage_log: Option<LineageLog>,
    pub fleet_lineage: Option<FleetLineageConfig>,
    pub lcb_gate: Option<(LcbGate, Vec<f32>)>,
    pub schema_hash: u64,
    pub stderr_progress: bool,
    promote_predicate: Option<PromotePredicate>,
}

/// Caller-supplied predicate deciding whether a lockbox-evaluated sweep trial may be recorded as
/// `Promoted` in the Fleet Experiment Ledger (`v0.9.6`).
pub type PromotePredicate = Box<dyn FnMut(&TrialEval, &TrialArtifact) -> bool + Send>;

/// Ledger verdict for one sweep trial (`v0.9.6`): `Promoted` only via the caller's predicate,
/// `Rejected` on failure or a failed paired LCB gate, `Held` otherwise.
fn classify_trial(
    eval: Option<&TrialEval>,
    artifact: Option<&TrialArtifact>,
    lcb_gate: Option<&(LcbGate, Vec<f32>)>,
    promote_predicate: Option<&mut PromotePredicate>,
) -> ExperimentVerdict {
    let (Some(eval), Some(artifact)) = (eval, artifact) else {
        return ExperimentVerdict::Rejected;
    };
    if let Some((gate, inc)) = lcb_gate {
        if !eval.returns.is_empty() && !gate.evaluate_paired(&eval.returns, inc).passed {
            return ExperimentVerdict::Rejected;
        }
    }
    if promote_predicate.is_some_and(|pred| pred(eval, artifact)) {
        ExperimentVerdict::Promoted
    } else {
        ExperimentVerdict::Held
    }
}

fn append_trial_record(
    fl: &FleetLineageConfig,
    run_id: String,
    verdict: ExperimentVerdict,
    score: f64,
    job_id: Option<&str>,
    error: Option<&str>,
) {
    let metric_desc = match error {
        Some(e) => {
            let short: String = e.chars().take(160).collect();
            format!("{} (failed: {short})", fl.metric_desc)
        }
        None => fl.metric_desc.clone(),
    };
    let exp_rec = ExperimentRecord::new(
        &fl.project,
        &fl.model,
        &fl.capability,
        run_id,
        verdict,
        &fl.arch,
        if score.is_finite() {
            score
        } else {
            fl.baseline
        },
        fl.baseline,
        fl.ceiling,
        fl.direction,
        metric_desc,
    )
    .with_job_id_opt(job_id);
    let _ = match fl.lineage_dir {
        Some(ref dir) => append_fleet_experiment_to(dir, &exp_rec),
        None => append_fleet_experiment(&exp_rec),
    };
}

impl SweepRunner {
    #[must_use]
    pub fn new(
        train: WattTrainClient,
        protein: Protein,
        parallelism: usize,
        max_trials: usize,
    ) -> Self {
        Self {
            train,
            protein,
            parallelism: parallelism.max(1),
            max_trials,
            artifact_name: "candidate.wrl6".to_string(),
            poll_interval: Duration::from_secs(5),
            max_wait: Duration::from_secs(3600),
            state_path: None,
            lineage_log: None,
            fleet_lineage: None,
            lcb_gate: None,
            schema_hash: 0,
            stderr_progress: false,
            promote_predicate: None,
        }
    }

    #[must_use]
    pub fn with_artifact_name(mut self, name: impl Into<String>) -> Self {
        self.artifact_name = name.into();
        self
    }

    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    #[must_use]
    pub fn with_max_wait(mut self, max_wait: Duration) -> Self {
        self.max_wait = max_wait;
        self
    }

    /// Persist [`Protein`] JSONL state atomically after every wave so sweeps survive restarts.
    #[must_use]
    pub fn with_state_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.state_path = Some(path.into());
        self
    }

    /// Append every evaluated trial to a [`LineageLog`] (`champions/lineage.jsonl`).
    #[must_use]
    pub fn with_lineage_log(mut self, log: LineageLog, schema_hash: u64) -> Self {
        self.lineage_log = Some(log);
        self.schema_hash = schema_hash;
        self
    }

    /// Automatically record every sweep trial to `~/.area21/lineage/<slug>.jsonl` (`v0.9.5`).
    ///
    /// `v0.9.6`: trials default to `held`; failed jobs, failed lockbox evals, and failed paired
    /// LCB gates are written as `rejected`; `promoted` is written **only** when the predicate set
    /// via [`Self::with_promote_predicate`] returns `true`. A sweep's in-run best is never a
    /// promotion by itself.
    #[must_use]
    pub fn with_fleet_lineage(mut self, cfg: FleetLineageConfig) -> Self {
        self.fleet_lineage = Some(cfg);
        self
    }

    /// Attach a paired [`LcbGate`] + incumbent returns so [`SweepRunner`] automatically classifies
    /// trials as `Promoted` vs `Rejected` in the Fleet Experiment Ledger (`v0.9.5`).
    #[must_use]
    pub fn with_lcb_gate(mut self, gate: LcbGate, incumbent_returns: Vec<f32>) -> Self {
        self.lcb_gate = Some((gate, incumbent_returns));
        self
    }

    /// Decide which trials may be recorded as `Promoted` in the Fleet Experiment Ledger
    /// (`v0.9.6`). Typical predicate: re-score the incumbent on the current lockbox and call
    /// [`watt_rl_sdk::strictly_beats`]. Without a predicate no trial is ever recorded as promoted.
    #[must_use]
    pub fn with_promote_predicate<P>(mut self, predicate: P) -> Self
    where
        P: FnMut(&TrialEval, &TrialArtifact) -> bool + Send + 'static,
    {
        self.promote_predicate = Some(Box::new(predicate));
        self
    }

    /// Emit concise wave/trial progress lines to `stderr`.
    #[must_use]
    pub fn with_stderr_progress(mut self, enabled: bool) -> Self {
        self.stderr_progress = enabled;
        self
    }

    /// Run up to `max_trials` fleet-parallel trials in waves of `parallelism`:
    /// 1. `protein.suggest_batch(k)` proposes `k` distinct configs (Kriging Believer + Pareto EI).
    /// 2. Submits all `k` jobs to `POST /v1/train/jobs` and polls/downloads them concurrently.
    /// 3. Evaluates each finished candidate on the sealed local lockbox `eval_fn`.
    /// 4. Feeds `(cfg, score, wall_secs, is_failure)` back into `protein.observe(...)`.
    pub fn run<B, E>(&mut self, mut build_spec: B, mut eval_fn: E) -> Result<SweepReport, String>
    where
        B: FnMut(&TrialConfig, u64) -> TrainJobSpec,
        E: FnMut(&TrialArtifact, &TrialConfig) -> Result<TrialEval, String>,
    {
        let mut records: Vec<TrialRecord> = Vec::with_capacity(self.max_trials);
        let mut best_record: Option<TrialRecord> = None;
        let mut best_artifact: Option<Vec<u8>> = None;
        let mut trials_done = 0usize;
        let mut next_trial_num = self.protein.observations().len() as u64 + 1;

        while trials_done < self.max_trials {
            let k = self.parallelism.min(self.max_trials - trials_done);
            let wave_cfgs = self.protein.suggest_batch(k);
            if wave_cfgs.is_empty() {
                break;
            }

            // Prepare (trial_id, cfg, spec) for the wave
            let mut wave_specs: Vec<(u64, TrialConfig, TrainJobSpec)> =
                Vec::with_capacity(wave_cfgs.len());
            for cfg in wave_cfgs {
                let tid = next_trial_num;
                next_trial_num += 1;
                let spec = build_spec(&cfg, tid);
                wave_specs.push((tid, cfg, spec));
            }

            if self.stderr_progress {
                eprintln!(
                    "[sweep] launching wave of {} trials ({}/{})",
                    wave_specs.len(),
                    trials_done + wave_specs.len(),
                    self.max_trials
                );
            }

            // Fan out submit -> wait -> download across `k` scoped threads in parallel!
            let train_ref = &self.train;
            let poll_interval = self.poll_interval;
            let max_wait = self.max_wait;
            let default_artifact = &self.artifact_name;

            #[allow(clippy::type_complexity)]
            let wave_results: Vec<(
                u64,
                TrialConfig,
                Result<TrialArtifact, (Option<String>, Option<String>, f64, String)>,
            )> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(wave_specs.len());
                for (tid, cfg, spec) in wave_specs {
                    let art_name = spec
                        .artifact_paths
                        .first()
                        .cloned()
                        .unwrap_or_else(|| default_artifact.clone());
                    let handle = scope.spawn(move || {
                        let t0 = Instant::now();
                        let submitted = match train_ref.submit_train_job(&spec) {
                            Ok(s) => s,
                            Err(e) => {
                                return (
                                    tid,
                                    cfg,
                                    Err((None, None, t0.elapsed().as_secs_f64(), e)),
                                );
                            }
                        };
                        let done = match train_ref.wait_train_job_until_done(
                            submitted.key(),
                            poll_interval,
                            max_wait,
                        ) {
                            Ok(d) => d,
                            Err(e) => {
                                return (
                                    tid,
                                    cfg,
                                    Err((
                                        Some(submitted.key().to_string()),
                                        None,
                                        t0.elapsed().as_secs_f64(),
                                        e,
                                    )),
                                );
                            }
                        };
                        let wall = t0.elapsed().as_secs_f64().max(0.01);
                        if !done.is_success() {
                            let msg = done.failure_summary();
                            return (
                                tid,
                                cfg,
                                Err((Some(done.key().to_string()), done.node, wall, msg)),
                            );
                        }
                        match train_ref.download_train_artifact(done.key(), &art_name) {
                            Ok(bytes) if !bytes.is_empty() => (
                                tid,
                                cfg,
                                Ok(TrialArtifact {
                                    trial_id: tid,
                                    job_id: done.key().to_string(),
                                    node: done.node,
                                    bytes,
                                    wall_secs: wall,
                                }),
                            ),
                            Ok(_) => (
                                tid,
                                cfg,
                                Err((
                                    Some(done.key().to_string()),
                                    done.node,
                                    wall,
                                    format!("empty artifact `{art_name}`"),
                                )),
                            ),
                            Err(e) => (
                                tid,
                                cfg,
                                Err((Some(done.key().to_string()), done.node, wall, e)),
                            ),
                        }
                    });
                    handles.push(handle);
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            (
                                0,
                                TrialConfig::default(),
                                Err((None, None, 0.1, "worker panicked".into())),
                            )
                        })
                    })
                    .collect()
            });

            // Score each finished artifact on the sealed local lockbox and feed back into Protein!
            for (tid, cfg, outcome) in wave_results {
                trials_done += 1;
                match outcome {
                    Ok(artifact) => match eval_fn(&artifact, &cfg) {
                        Ok(eval) => {
                            self.protein
                                .observe(&cfg, eval.score, artifact.wall_secs, false);
                            let is_new_best =
                                best_record.as_ref().is_none_or(|b| eval.score > b.score);
                            let rec = TrialRecord {
                                trial_id: tid,
                                job_id: Some(artifact.job_id.clone()),
                                node: artifact.node.clone(),
                                config: cfg,
                                score: eval.score,
                                wall_secs: artifact.wall_secs,
                                is_failure: false,
                                error: None,
                            };
                            if self.stderr_progress {
                                eprintln!(
                                    "[sweep] trial #{tid} job={} node={} score={:.4} wall={:.1}s{}",
                                    artifact.job_id,
                                    artifact.node.as_deref().unwrap_or("-"),
                                    eval.score,
                                    artifact.wall_secs,
                                    if is_new_best { " [NEW BEST]" } else { "" }
                                );
                            }
                            let verdict = classify_trial(
                                Some(&eval),
                                Some(&artifact),
                                self.lcb_gate.as_ref(),
                                self.promote_predicate.as_mut(),
                            );
                            if let Some(ref fl) = self.fleet_lineage {
                                append_trial_record(
                                    fl,
                                    format!("sweep-t{tid}"),
                                    verdict,
                                    eval.score,
                                    Some(&artifact.job_id),
                                    None,
                                );
                            }
                            if let Some(ref log) = self.lineage_log {
                                let ts_ms = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .map_or(0, |d| d.as_millis() as u64);
                                let _ = log.append(&LineageEntry {
                                    generation: tid,
                                    ts_ms,
                                    schema_hash: self.schema_hash,
                                    verdict: verdict.as_str().to_string(),
                                    val_score: eval.score as f32,
                                    lift_vs_gen0_pct: None,
                                    lift_vs_incumbent_pct: None,
                                    metrics: eval.metrics,
                                    job_id: Some(artifact.job_id),
                                    shard_count: None,
                                    duration_secs: Some(artifact.wall_secs.round() as u64),
                                });
                            }
                            if is_new_best {
                                best_record = Some(rec.clone());
                                best_artifact = Some(artifact.bytes);
                            }
                            records.push(rec);
                        }
                        Err(e) => {
                            self.protein.observe(&cfg, 0.0, artifact.wall_secs, true);
                            if let Some(ref fl) = self.fleet_lineage {
                                append_trial_record(
                                    fl,
                                    format!("sweep-t{tid}"),
                                    ExperimentVerdict::Rejected,
                                    f64::NAN,
                                    Some(&artifact.job_id),
                                    Some(&format!("lockbox eval failed: {e}")),
                                );
                            }
                            records.push(TrialRecord {
                                trial_id: tid,
                                job_id: Some(artifact.job_id),
                                node: artifact.node,
                                config: cfg,
                                score: f64::NEG_INFINITY,
                                wall_secs: artifact.wall_secs,
                                is_failure: true,
                                error: Some(format!("lockbox eval failed: {e}")),
                            });
                        }
                    },
                    Err((job_id, node, wall, err)) => {
                        self.protein.observe(&cfg, 0.0, wall, true);
                        if self.stderr_progress {
                            eprintln!("[sweep] trial #{tid} FAILED ({wall:.1}s): {err}");
                        }
                        if let Some(ref fl) = self.fleet_lineage {
                            append_trial_record(
                                fl,
                                format!("sweep-t{tid}"),
                                ExperimentVerdict::Rejected,
                                f64::NAN,
                                job_id.as_deref(),
                                Some(&err),
                            );
                        }
                        records.push(TrialRecord {
                            trial_id: tid,
                            job_id,
                            node,
                            config: cfg,
                            score: f64::NEG_INFINITY,
                            wall_secs: wall,
                            is_failure: true,
                            error: Some(err),
                        });
                    }
                }
            }

            // Persist Protein JSONL state after every wave
            if let Some(ref path) = self.state_path {
                self.protein
                    .save_jsonl(path)
                    .map_err(|e| format!("save sweep state {}: {e}", path.display()))?;
            }
        }

        records.sort_by(|a, b| match (a.is_failure, b.is_failure) {
            (false, true) => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
            _ => b.score.total_cmp(&a.score),
        });
        let pareto_indices = self.protein.pareto_indices();
        Ok(SweepReport {
            best: best_record,
            best_artifact,
            trials: records,
            pareto_indices,
        })
    }

    /// Execute an explicit grid or multi-seed list of [`TrialConfig`]s in parallel waves with the
    /// exact same lockbox evaluation, [`LcbGate`] gating, and automatic `~/.area21/lineage`
    /// experiment logging as [`Self::run`] (`v0.9.5`).
    pub fn run_grid<B, E>(
        &mut self,
        configs: &[TrialConfig],
        mut build_spec: B,
        mut eval_fn: E,
    ) -> Result<SweepReport, String>
    where
        B: FnMut(&TrialConfig, u64) -> TrainJobSpec,
        E: FnMut(&TrialArtifact, &TrialConfig) -> Result<TrialEval, String>,
    {
        let mut records: Vec<TrialRecord> = Vec::with_capacity(configs.len());
        let mut best_record: Option<TrialRecord> = None;
        let mut best_artifact: Option<Vec<u8>> = None;
        let specs: Vec<TrainJobSpec> = configs
            .iter()
            .enumerate()
            .map(|(i, cfg)| build_spec(cfg, (i + 1) as u64))
            .collect();
        let outcomes = submit_and_wait_batch(
            &self.train,
            &specs,
            self.parallelism,
            self.poll_interval,
            self.max_wait,
        );
        for (i, (cfg, outcome)) in configs.iter().zip(outcomes).enumerate() {
            let tid = (i + 1) as u64;
            if let (Some(bytes), Some(job_id)) = (outcome.artifact_bytes, outcome.job_id.clone()) {
                let art = TrialArtifact {
                    trial_id: tid,
                    job_id: job_id.clone(),
                    node: outcome.node.clone(),
                    bytes,
                    wall_secs: outcome.wall_secs,
                };
                match eval_fn(&art, cfg) {
                    Ok(eval) => {
                        let is_new_best = best_record.as_ref().is_none_or(|b| eval.score > b.score);
                        if let Some(ref fl) = self.fleet_lineage {
                            let verdict = classify_trial(
                                Some(&eval),
                                Some(&art),
                                self.lcb_gate.as_ref(),
                                self.promote_predicate.as_mut(),
                            );
                            append_trial_record(
                                fl,
                                format!("grid-t{tid}"),
                                verdict,
                                eval.score,
                                Some(&job_id),
                                None,
                            );
                        }
                        let rec = TrialRecord {
                            trial_id: tid,
                            job_id: Some(job_id),
                            node: outcome.node,
                            config: cfg.clone(),
                            score: eval.score,
                            wall_secs: outcome.wall_secs,
                            is_failure: false,
                            error: None,
                        };
                        if is_new_best {
                            best_record = Some(rec.clone());
                            best_artifact = Some(art.bytes);
                        }
                        records.push(rec);
                    }
                    Err(e) => {
                        if let Some(ref fl) = self.fleet_lineage {
                            append_trial_record(
                                fl,
                                format!("grid-t{tid}"),
                                ExperimentVerdict::Rejected,
                                f64::NAN,
                                Some(&job_id),
                                Some(&format!("lockbox eval failed: {e}")),
                            );
                        }
                        records.push(TrialRecord {
                            trial_id: tid,
                            job_id: Some(job_id),
                            node: outcome.node,
                            config: cfg.clone(),
                            score: f64::NEG_INFINITY,
                            wall_secs: outcome.wall_secs,
                            is_failure: true,
                            error: Some(e),
                        });
                    }
                }
            } else {
                if let Some(ref fl) = self.fleet_lineage {
                    append_trial_record(
                        fl,
                        format!("grid-t{tid}"),
                        ExperimentVerdict::Rejected,
                        f64::NAN,
                        outcome.job_id.as_deref(),
                        Some(outcome.error.as_deref().unwrap_or("job failed")),
                    );
                }
                records.push(TrialRecord {
                    trial_id: tid,
                    job_id: outcome.job_id,
                    node: outcome.node,
                    config: cfg.clone(),
                    score: f64::NEG_INFINITY,
                    wall_secs: outcome.wall_secs,
                    is_failure: true,
                    error: outcome.error,
                });
            }
        }
        records.sort_by(|a, b| match (a.is_failure, b.is_failure) {
            (false, true) => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
            _ => b.score.total_cmp(&a.score),
        });
        Ok(SweepReport {
            best: best_record,
            best_artifact,
            trials: records,
            pareto_indices: Vec::new(),
        })
    }
}

/// Result of one training job in a parallel [`SweepBatch`] / [`submit_and_wait_batch`] run.
#[derive(Debug, Clone)]
pub struct BatchJobOutcome {
    /// Original 0-based index into the caller's `specs` slice.
    pub index: usize,
    /// `spec.name` of the submitted job.
    pub name: String,
    pub job_id: Option<String>,
    pub node: Option<String>,
    pub wall_secs: f64,
    /// Primary downloaded artifact filename (when succeeded).
    pub artifact_name: Option<String>,
    /// Raw bytes of the primary downloaded artifact (when succeeded).
    pub artifact_bytes: Option<Vec<u8>>,
    /// Path where the downloaded artifact was written (when `SweepBatch::output_dir` is set).
    pub artifact_path: Option<PathBuf>,
    /// Error description if submission, training, or artifact download failed.
    pub error: Option<String>,
}

impl BatchJobOutcome {
    /// Returns `true` when the job completed cleanly and its primary artifact was downloaded.
    #[inline]
    #[must_use]
    pub fn is_ok(&self) -> bool {
        self.error.is_none() && self.artifact_bytes.is_some()
    }
}

/// Reusable fleet-parallel `/v1/train/jobs` batch runner (`v0.9.2`).
///
/// Submits an explicit list of [`TrainJobSpec`]s (grid search, architecture ablations,
/// multi-seed runs) in bounded parallel waves, polls each job until terminal state, downloads
/// its primary artifact, and optionally persists artifacts atomically into `output_dir`.
pub struct SweepBatch {
    pub train: WattTrainClient,
    pub parallelism: usize,
    pub default_artifact: String,
    pub poll_interval: Duration,
    pub max_wait: Duration,
    pub output_dir: Option<PathBuf>,
    pub stderr_progress: bool,
}

impl SweepBatch {
    #[must_use]
    pub fn new(train: WattTrainClient, parallelism: usize) -> Self {
        Self {
            train,
            parallelism: parallelism.max(1),
            default_artifact: "candidate.wrl6".to_string(),
            poll_interval: Duration::from_secs(5),
            max_wait: Duration::from_secs(3600),
            output_dir: None,
            stderr_progress: false,
        }
    }

    #[must_use]
    pub fn with_default_artifact(mut self, name: impl Into<String>) -> Self {
        self.default_artifact = name.into();
        self
    }

    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    #[must_use]
    pub fn with_max_wait(mut self, max_wait: Duration) -> Self {
        self.max_wait = max_wait;
        self
    }

    /// Persist each succeeded job's primary artifact atomically into `dir` as
    /// `{index:03}_{sanitized_name}_{artifact_name}`.
    #[must_use]
    pub fn with_output_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.output_dir = Some(dir.into());
        self
    }

    #[must_use]
    pub fn with_stderr_progress(mut self, enabled: bool) -> Self {
        self.stderr_progress = enabled;
        self
    }

    /// Execute all `specs` in parallel waves of `self.parallelism`, returning one
    /// [`BatchJobOutcome`] per input spec in the original input order (`0..specs.len()`).
    #[must_use]
    pub fn run(&self, specs: &[TrainJobSpec]) -> Vec<BatchJobOutcome> {
        run_batch_inner(
            &self.train,
            specs,
            self.parallelism,
            &self.default_artifact,
            self.poll_interval,
            self.max_wait,
            self.output_dir.as_deref(),
            self.stderr_progress,
        )
    }
}

/// Convenience helper: submit `specs` to `POST /v1/train/jobs` in parallel waves of `parallelism`,
/// poll each until completion, and download its primary artifact (`v0.9.2`).
#[must_use]
pub fn submit_and_wait_batch(
    train: &WattTrainClient,
    specs: &[TrainJobSpec],
    parallelism: usize,
    poll_interval: Duration,
    max_wait: Duration,
) -> Vec<BatchJobOutcome> {
    run_batch_inner(
        train,
        specs,
        parallelism,
        "candidate.wrl6",
        poll_interval,
        max_wait,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_batch_inner(
    train: &WattTrainClient,
    specs: &[TrainJobSpec],
    parallelism: usize,
    default_artifact: &str,
    poll_interval: Duration,
    max_wait: Duration,
    output_dir: Option<&std::path::Path>,
    stderr_progress: bool,
) -> Vec<BatchJobOutcome> {
    if specs.is_empty() {
        return Vec::new();
    }
    if let Some(dir) = output_dir {
        let _ = std::fs::create_dir_all(dir);
    }
    let width = parallelism.max(1);
    let mut outcomes = Vec::with_capacity(specs.len());

    for (wave_idx, chunk) in specs.chunks(width).enumerate() {
        let base_idx = wave_idx * width;
        if stderr_progress {
            eprintln!(
                "[sweep-batch] wave {} launching {} jobs ({}/{})",
                wave_idx + 1,
                chunk.len(),
                base_idx + chunk.len(),
                specs.len()
            );
        }

        let wave_outcomes: Vec<BatchJobOutcome> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk.len());
            for (offset, spec) in chunk.iter().enumerate() {
                let idx = base_idx + offset;
                let art_name = spec
                    .artifact_paths
                    .first()
                    .cloned()
                    .unwrap_or_else(|| default_artifact.to_string());
                let handle = scope.spawn(move || {
                    let t0 = Instant::now();
                    let submitted = match train.submit_train_job(spec) {
                        Ok(s) => s,
                        Err(e) => {
                            return BatchJobOutcome {
                                index: idx,
                                name: spec.name.clone(),
                                job_id: None,
                                node: None,
                                wall_secs: t0.elapsed().as_secs_f64(),
                                artifact_name: None,
                                artifact_bytes: None,
                                artifact_path: None,
                                error: Some(e),
                            };
                        }
                    };
                    let done = match train.wait_train_job_until_done(
                        submitted.key(),
                        poll_interval,
                        max_wait,
                    ) {
                        Ok(d) => d,
                        Err(e) => {
                            return BatchJobOutcome {
                                index: idx,
                                name: spec.name.clone(),
                                job_id: Some(submitted.key().to_string()),
                                node: None,
                                wall_secs: t0.elapsed().as_secs_f64(),
                                artifact_name: None,
                                artifact_bytes: None,
                                artifact_path: None,
                                error: Some(e),
                            };
                        }
                    };
                    let wall = t0.elapsed().as_secs_f64().max(0.01);
                    if !done.is_success() {
                        let msg = done.failure_summary();
                        return BatchJobOutcome {
                            index: idx,
                            name: spec.name.clone(),
                            job_id: Some(done.key().to_string()),
                            node: done.node,
                            wall_secs: wall,
                            artifact_name: None,
                            artifact_bytes: None,
                            artifact_path: None,
                            error: Some(msg),
                        };
                    }
                    let bytes = match train.download_train_artifact(done.key(), &art_name) {
                        Ok(b) if !b.is_empty() => b,
                        Ok(_) => {
                            return BatchJobOutcome {
                                index: idx,
                                name: spec.name.clone(),
                                job_id: Some(done.key().to_string()),
                                node: done.node,
                                wall_secs: wall,
                                artifact_name: Some(art_name),
                                artifact_bytes: None,
                                artifact_path: None,
                                error: Some("downloaded artifact was empty".to_string()),
                            };
                        }
                        Err(e) => {
                            return BatchJobOutcome {
                                index: idx,
                                name: spec.name.clone(),
                                job_id: Some(done.key().to_string()),
                                node: done.node,
                                wall_secs: wall,
                                artifact_name: Some(art_name),
                                artifact_bytes: None,
                                artifact_path: None,
                                error: Some(e),
                            };
                        }
                    };

                    let mut saved_path = None;
                    if let Some(dir) = output_dir {
                        let safe_name: String = spec
                            .name
                            .chars()
                            .map(|c| {
                                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                                    c
                                } else {
                                    '_'
                                }
                            })
                            .collect();
                        let safe_art = std::path::Path::new(&art_name)
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("artifact.bin");
                        let dst = dir.join(format!("{idx:03}_{safe_name}_{safe_art}"));
                        let tmp = dir.join(format!(
                            ".{idx:03}_{safe_name}_{safe_art}.tmp.{}",
                            std::process::id()
                        ));
                        if std::fs::write(&tmp, &bytes).is_ok()
                            && std::fs::rename(&tmp, &dst).is_ok()
                        {
                            saved_path = Some(dst);
                        } else {
                            let _ = std::fs::remove_file(&tmp);
                        }
                    }

                    if stderr_progress {
                        eprintln!(
                            "[sweep-batch] job #{idx} ({}) ok on {:?} in {:.1}s ({} bytes)",
                            spec.name,
                            done.node.as_deref().unwrap_or("?"),
                            wall,
                            bytes.len()
                        );
                    }

                    BatchJobOutcome {
                        index: idx,
                        name: spec.name.clone(),
                        job_id: Some(done.key().to_string()),
                        node: done.node,
                        wall_secs: wall,
                        artifact_name: Some(art_name),
                        artifact_bytes: Some(bytes),
                        artifact_path: saved_path,
                        error: None,
                    }
                });
                handles.push(handle);
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("sweep batch worker panicked"))
                .collect()
        });
        outcomes.extend(wave_outcomes);
    }

    outcomes
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use watt_rl_sdk::{ParamDist, ParamSpec, ProteinConfig, ProteinSpace};

    use crate::auth::WattConfig;

    #[test]
    fn v082_sweep_runner_end_to_end_parallel_train_jobs_and_jsonl_resume() {
        watt_rl_sdk::set_training_freeze_override(Some(false));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let submitted = Arc::new(AtomicUsize::new(0));
        let sub_srv = Arc::clone(&submitted);

        // 4 trials across 2 waves of parallelism=2: each trial does submit + poll + artifact = 3 reqs (12 total)
        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(12) {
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
                let he = header_end.unwrap_or(req_bytes.len());
                let hdr_str = String::from_utf8_lossy(&req_bytes[..he]);
                let first = hdr_str.lines().next().unwrap_or("");

                if first.starts_with("POST /v1/train/jobs") {
                    let id_num = sub_srv.fetch_add(1, Ordering::SeqCst) + 1;
                    let body = format!(
                        "{{\"id\":\"sw-{id_num}\",\"job_id\":\"sw-{id_num}\",\"run\":{id_num},\"mode\":\"wt02\",\"status\":\"queued\"}}"
                    );
                    let resp = format!(
                        "HTTP/1.1 202 Accepted\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if first.contains("/artifacts/") {
                    let payload = b"WRL6-SWEEP-CANDIDATE";
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
                        payload.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(payload);
                } else if first.starts_with("GET /v1/train/jobs/") {
                    let jid = first
                        .strip_prefix("GET /v1/train/jobs/")
                        .and_then(|r| r.split_whitespace().next())
                        .unwrap_or("sw-1");
                    let body = format!(
                        "{{\"id\":\"{jid}\",\"job_id\":\"{jid}\",\"status\":\"succeeded\",\"node\":\"twonknet-004\",\"exit_code\":0,\"artifacts\":[\"candidate.wrl6\"]}}"
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = s.write_all(resp.as_bytes());
                }
            }
        });

        let root = std::env::temp_dir().join(format!("watt_v082_sweep_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let state_path = root.join("protein_state.jsonl");

        let space = ProteinSpace::new(vec![
            ParamSpec::new("hidden", ParamDist::UniformPow2 { min: 32, max: 128 })
                .with_baseline(64.0),
            ParamSpec::new("loops", ParamDist::Choice(vec![1.0, 2.0, 3.0, 4.0])).with_baseline(1.0),
        ]);
        let protein = Protein::new(space.clone(), ProteinConfig::default());
        let client = WattTrainClient::new(WattConfig::new(&base, "watt_test"));

        let mut runner = SweepRunner::new(client, protein, 2, 4)
            .with_poll_interval(Duration::from_millis(5))
            .with_max_wait(Duration::from_secs(5))
            .with_state_path(&state_path);

        let report = runner
            .run(
                |cfg, tid| {
                    let mut spec = TrainJobSpec::wt02_default(format!("demo-t{tid}"), 1);
                    if let Some(ref mut w) = spec.wt02 {
                        cfg.apply_to_wt02(w);
                    }
                    spec
                },
                |art, cfg| {
                    assert_eq!(art.bytes, b"WRL6-SWEEP-CANDIDATE");
                    let h = cfg.get("hidden").unwrap_or(64.0);
                    let l = cfg.get("loops").unwrap_or(1.0);
                    // Synthetic lockbox score peaking at hidden=128, loops=2
                    let score = 10.0 - ((h - 128.0) / 64.0).powi(2) - (l - 2.0).powi(2);
                    Ok(TrialEval::new(score))
                },
            )
            .expect("sweep runner succeeds");

        assert_eq!(submitted.load(Ordering::SeqCst), 4);
        assert_eq!(report.trials.len(), 4);
        assert!(report.best.is_some());
        assert_eq!(
            report.best_artifact.as_deref(),
            Some(b"WRL6-SWEEP-CANDIDATE".as_slice())
        );
        assert!(!report.pareto_indices.is_empty());

        // Verify JSONL resume loads all 4 observations cleanly
        let resumed = Protein::load_jsonl(space, ProteinConfig::default(), &state_path).unwrap();
        assert_eq!(resumed.observations().len(), 4);

        let _ = srv.join();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn v092_sweep_batch_and_submit_and_wait_batch_parallel_download_and_partial_failure() {
        watt_rl_sdk::set_training_freeze_override(Some(false));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let submitted = Arc::new(AtomicUsize::new(0));
        let sub_srv = Arc::clone(&submitted);

        // 3 specs (parallelism=2):
        // - job 1 succeeds (submit + poll + artifact = 3 reqs)
        // - job 2 fails (submit + poll = 2 reqs)
        // - job 3 succeeds (submit + poll + artifact = 3 reqs)
        // Total = 8 HTTP requests.
        let srv = std::thread::spawn(move || {
            for stream in listener.incoming().take(8) {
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
                let he = header_end.unwrap_or(req_bytes.len());
                let hdr_str = String::from_utf8_lossy(&req_bytes[..he]);
                let first = hdr_str.lines().next().unwrap_or("");

                if first.starts_with("POST /v1/train/jobs") {
                    let id_num = sub_srv.fetch_add(1, Ordering::SeqCst) + 1;
                    let body = format!(
                        "{{\"id\":\"batch-{id_num}\",\"job_id\":\"batch-{id_num}\",\"run\":{id_num},\"mode\":\"wt02\",\"status\":\"queued\"}}"
                    );
                    let resp = format!(
                        "HTTP/1.1 202 Accepted\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = s.write_all(resp.as_bytes());
                } else if first.contains("/artifacts/") {
                    let payload = b"WRL6-BATCH-ARTIFACT";
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
                        payload.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(payload);
                } else if first.starts_with("GET /v1/train/jobs/") {
                    let jid = first
                        .strip_prefix("GET /v1/train/jobs/")
                        .and_then(|r| r.split_whitespace().next())
                        .unwrap_or("batch-1");
                    let body = if jid == "batch-2" {
                        format!(
                            "{{\"id\":\"{jid}\",\"job_id\":\"{jid}\",\"status\":\"failed\",\"node\":\"twonknet-002\",\"exit_code\":1,\"error\":\"oom\"}}"
                        )
                    } else {
                        format!(
                            "{{\"id\":\"{jid}\",\"job_id\":\"{jid}\",\"status\":\"succeeded\",\"node\":\"twonknet-004\",\"exit_code\":0,\"artifacts\":[\"candidate.wrl6\"]}}"
                        )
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

        let out_dir =
            std::env::temp_dir().join(format!("watt_v092_batch_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&out_dir);

        let specs = vec![
            TrainJobSpec::wt02_default("asg-mingru", 0),
            TrainJobSpec::wt02_default("asg-oom", 0),
            TrainJobSpec::wt02_default("asg-deltanet", 0),
        ];
        let client = WattTrainClient::new(WattConfig::new(&base, "watt_test"));
        let batch = SweepBatch::new(client, 2)
            .with_poll_interval(Duration::from_millis(5))
            .with_max_wait(Duration::from_secs(5))
            .with_output_dir(&out_dir);
        let outcomes = batch.run(&specs);

        assert_eq!(submitted.load(Ordering::SeqCst), 3);
        assert_eq!(outcomes.len(), 3);
        let ok_count = outcomes.iter().filter(|o| o.is_ok()).count();
        let err_count = outcomes.iter().filter(|o| !o.is_ok()).count();
        assert_eq!(ok_count, 2);
        assert_eq!(err_count, 1);
        for o in outcomes.iter().filter(|o| o.is_ok()) {
            assert_eq!(
                o.artifact_bytes.as_deref(),
                Some(b"WRL6-BATCH-ARTIFACT".as_slice())
            );
            let p = o.artifact_path.as_ref().expect("saved artifact path");
            assert!(p.exists());
            assert_eq!(std::fs::read(p).unwrap(), b"WRL6-BATCH-ARTIFACT");
        }

        let _ = srv.join();
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}
