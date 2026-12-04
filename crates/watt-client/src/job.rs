//! `Job::train` / `Job::sweep`: training driven by Watt's `/plan`, scored by the one Evaluator
//! on the sealed lockbox, promoted by the one promotion rule, reported to Watt.
//!
//! A sweep:
//! 1. asks Watt for ranked candidate jobs (`GET /plan`; with no incumbent yet, plans locally
//!    around [`planner::base_job`] of the latest dataset), picks them with [`planner::select`];
//! 2. trains them in parallel ([`Job::train`]: `RunEvent`s with config, sweep id and dataset
//!    version; checkpoints content-addressed in R2);
//! 3. fetches the sealed lockbox and scores the incumbent and every candidate with the same
//!    stepping path as production ([`score_lockbox`]); posts an `EvalReport` per candidate;
//! 4. promotes the best candidate through [`ChampionStore::promote_generation`] (strict beat on
//!    the primary capability, no regression elsewhere), publishes the champion to R2 and posts
//!    the `PromotionEvent` ([`promote_and_report`]).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use watt_rl_sdk::planner::{self, SweepBudget};
use watt_rl_sdk::project::Heads;
use watt_rl_sdk::serve::{score_lockbox, EventEngine};
use watt_rl_sdk::tape::Wt02ShardReader;
use watt_rl_sdk::wire::{
    self, ArtifactKind, ArtifactRef, CapabilityManifest, DatasetEvent, EvalKind, EvalReport,
    PromotionCapability, PromotionEvent, RunEvent, RunPhase,
};
use watt_rl_sdk::{
    AutoRetrainConfig, CapabilityEval, CapabilityLockboxScore, ChampionStore, ComputeBudget,
    GenerationCandidate, GenerationDecision, ProjectModel, PromoteOutcome, TrainJobSpec,
};

use crate::control_client::WattControlClient;
use crate::r2_store::ContentStore;
use crate::train::WattTrainClient;

/// Everything a job needs (one per project process).
pub struct JobContext {
    pub project: String,
    pub model: String,
    pub train: WattTrainClient,
    /// `None` = offline (no events posted).
    pub control: Option<WattControlClient>,
    pub store: ContentStore,
    pub champions: ChampionStore,
    /// Publishes promoted champions to `r2://<project>/champion/` for every serving replica.
    pub publisher: Option<crate::champion_sync::R2ChampionPublisher>,
    pub lineage_dir: PathBuf,
    pub manifest: Option<CapabilityManifest>,
    pub latency_budget_us: Option<u32>,
    pub schema_hash: u64,
    pub obs_dim: usize,
    pub poll_interval: Duration,
    pub max_wait: Duration,
}

impl JobContext {
    fn post_run(&self, ev: &RunEvent) {
        if let Some(c) = &self.control {
            if let Err(e) = c.post_run(ev) {
                eprintln!("watt job: post run {}: {e}", ev.run_id);
            }
        }
    }
}

/// A finished training job.
#[derive(Debug, Clone)]
pub struct Trained {
    pub run_id: String,
    pub job_id: Option<String>,
    pub spec: TrainJobSpec,
    pub bytes: Vec<u8>,
    pub artifact: ArtifactRef,
    pub wall_secs: f64,
}

/// A training job that produced no model.
#[derive(Debug, Clone)]
pub struct JobFailure {
    pub run_id: String,
    pub job_id: Option<String>,
    pub message: String,
}

impl std::fmt::Display for JobFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.run_id, self.message)
    }
}

/// A scored candidate.
#[derive(Debug, Clone)]
pub struct Scored {
    pub trained: Trained,
    pub scores: Vec<CapabilityLockboxScore>,
}

/// What a sweep did.
#[derive(Debug, Clone)]
pub struct SweepOutcome {
    pub sweep_id: String,
    pub incumbent: Option<Vec<CapabilityLockboxScore>>,
    pub candidates: Vec<Scored>,
    pub failures: Vec<String>,
    /// The promotion decision for the best candidate (`None` when every job failed).
    pub decision: Option<GenerationDecision>,
}

pub struct Job;

impl Job {
    /// [`Self::train`], retrying once at half the learning rate when `watt-train` reports the
    /// run diverged. Returns the diverged attempt (if any) alongside the final result, so both
    /// end as ledger rows.
    pub fn train_with_retry(
        ctx: &JobContext,
        spec: &TrainJobSpec,
        sweep_id: Option<&str>,
        dataset: Option<&DatasetEvent>,
    ) -> (Option<JobFailure>, Result<Trained, JobFailure>) {
        match Self::train(ctx, spec, sweep_id, dataset) {
            Err(f) if f.message.contains("training diverged") => {
                let mut retry = spec.clone();
                let Some(c) = retry.wt02.as_mut().filter(|c| c.lr.is_some()) else {
                    return (None, Err(f));
                };
                c.lr = c.lr.map(|lr| lr / 2.0);
                retry.name = format!("{}-lr2", spec.name);
                (Some(f), Self::train(ctx, &retry, sweep_id, dataset))
            }
            r => (None, r),
        }
    }

    /// Train one job end to end and report it (`RunEvent` started/finished/failed).
    ///
    /// # Errors
    /// Submit, training or download failures (a `failed` `RunEvent` is posted).
    pub fn train(
        ctx: &JobContext,
        spec: &TrainJobSpec,
        sweep_id: Option<&str>,
        dataset: Option<&DatasetEvent>,
    ) -> Result<Trained, JobFailure> {
        let t0 = now_ms();
        let run_id = format!("{}-{t0:x}", spec.name);
        let mut spec = spec.clone();
        spec.capability_manifest.clone_from(&ctx.manifest);
        let mut ev = RunEvent::new(
            &ctx.project,
            &ctx.model,
            &run_id,
            RunPhase::Started,
            "train",
            t0,
        );
        ev.mode = Some(spec.mode.as_str().to_string());
        ev.config = Some(spec.to_json());
        ev.sweep_id = sweep_id.map(str::to_string);
        ev.dataset_version = dataset.map(|d| d.version_id.clone());
        ctx.post_run(&ev);
        let started = Instant::now();
        let res =
            ctx.train
                .submit_and_wait_detailed(&spec, ctx.poll_interval, ctx.max_wait, |_| {});
        ev.ts_ms = now_ms();
        ev.duration_secs = Some(started.elapsed().as_secs());
        match res {
            Ok(r) => {
                ev.job_id = Some(r.submit.key().to_string());
                let artifact = ctx
                    .store
                    .put_bytes(&r.artifact_bytes, ArtifactKind::Model)
                    .map_err(|message| JobFailure {
                        run_id: run_id.clone(),
                        job_id: ev.job_id.clone(),
                        message,
                    })?;
                ev.phase = RunPhase::Finished;
                ev.artifacts = vec![artifact.clone()];
                ctx.post_run(&ev);
                Ok(Trained {
                    run_id,
                    job_id: ev.job_id,
                    spec,
                    bytes: r.artifact_bytes,
                    artifact,
                    wall_secs: r.wall_secs,
                })
            }
            Err(e) => {
                ev.job_id = e.submit.as_ref().map(|s| s.key().to_string());
                ev.phase = RunPhase::Failed;
                ev.detail = Some(e.message.chars().take(2000).collect());
                ctx.post_run(&ev);
                Err(JobFailure {
                    run_id,
                    job_id: ev.job_id,
                    message: e.message,
                })
            }
        }
    }

    /// The planned jobs of one sweep (Watt's `/plan`, else planned locally from `dataset`).
    ///
    /// # Errors
    /// A malformed plan.
    pub fn plan(
        ctx: &JobContext,
        dataset: &DatasetEvent,
    ) -> Result<Vec<planner::PlannedJob>, String> {
        let remote = match &ctx.control {
            Some(c) => c.fetch_plan(&ctx.project, &ctx.model).unwrap_or_else(|e| {
                eprintln!("watt job: /plan unavailable ({e}); planning locally");
                Vec::new()
            }),
            None => Vec::new(),
        };
        if !remote.is_empty() {
            return Ok(remote);
        }
        let base = planner::base_job(dataset, ctx.latency_budget_us);
        Ok(planner::plan(&base, &[], Some(dataset)))
    }

    /// One sweep: plan, train in parallel, score on the sealed lockbox, promote the best.
    ///
    /// # Errors
    /// Lockbox fetch, scoring or promotion failures. Individual job failures are collected in
    /// [`SweepOutcome::failures`].
    pub fn sweep(
        ctx: &JobContext,
        heads: &Heads<'_>,
        model: &ProjectModel,
        dataset: &DatasetEvent,
        budget: SweepBudget,
    ) -> Result<SweepOutcome, String> {
        let planned = Self::plan(ctx, dataset)?;
        let picked = planner::select(&planned, budget);
        let sweep_id = format!("{}-{}-{:x}", ctx.model, dataset.version_id, now_ms());
        let results: Vec<(Option<JobFailure>, Result<Trained, JobFailure>)> =
            std::thread::scope(|s| {
                let handles: Vec<_> = picked
                    .iter()
                    .map(|p| {
                        s.spawn(|| {
                            Self::train_with_retry(ctx, &p.job, Some(&sweep_id), Some(dataset))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join().unwrap_or_else(|_| {
                            (
                                None,
                                Err(JobFailure {
                                    run_id: format!("{sweep_id}-panic"),
                                    job_id: None,
                                    message: "train thread panicked".into(),
                                }),
                            )
                        })
                    })
                    .collect()
            });
        let (_, shards) = ctx.store.fetch_lockbox(&dataset.lockbox_version_id)?;
        let blobs: Vec<Vec<u8>> = shards
            .iter()
            .map(|(_, p)| std::fs::read(p).map_err(|e| format!("read {}: {e}", p.display())))
            .collect::<Result<_, _>>()?;
        let records = lockbox_records(&blobs)?;
        let specs = heads.specs();
        let score_with =
            |bytes: &[u8], loops: Option<u8>| -> Result<Vec<CapabilityLockboxScore>, String> {
                let mut e = EventEngine::from_bytes(
                    bytes,
                    ctx.schema_hash,
                    ctx.obs_dim,
                    ComputeBudget::default(),
                )
                .map_err(|e| e.to_string())?
                .with_loops(loops);
                Ok(score_lockbox(&mut e, &records, &specs))
            };
        let score = |bytes: &[u8]| score_with(bytes, None);
        let incumbent = match std::fs::read(ctx.champions.champion_path()) {
            Ok(b) => Some(score_with(&b, local_champion_loops(&ctx.champions))?),
            Err(_) => None,
        };
        let mut candidates = Vec::new();
        let mut failures = Vec::new();
        // Rows of failed and losing jobs; posted after the decision with its experiment_seq.
        let mut pending: Vec<(String, Vec<wire::LedgerRow>, Option<ArtifactRef>)> = Vec::new();
        let generation = ctx.champions.champion_generation();
        for (p, (diverged, r)) in picked.iter().zip(results) {
            if let Some(f) = diverged {
                let mut row = failed_row(model, &f.run_id, generation, &f.message);
                row.arch.clone_from(&p.features.arch);
                row.job_id.clone_from(&f.job_id);
                pending.push((f.run_id.clone(), vec![row], None));
                failures.push(f.to_string());
            }
            let scored = r.and_then(|t| match score(&t.bytes) {
                Ok(s) => Ok((t, s)),
                Err(message) => Err(JobFailure {
                    run_id: t.run_id,
                    job_id: t.job_id,
                    message: format!("lockbox eval: {message}"),
                }),
            });
            match scored {
                Ok((trained, scores)) => candidates.push(Scored { trained, scores }),
                Err(f) => {
                    // Every job ends as a ledger row, failures included.
                    let mut row = failed_row(model, &f.run_id, generation, &f.message);
                    row.arch.clone_from(&p.features.arch);
                    row.job_id.clone_from(&f.job_id);
                    pending.push((f.run_id.clone(), vec![row], None));
                    failures.push(f.to_string());
                }
            }
        }
        let primary = model.primary.clone();
        let primary_score = |c: &Scored| {
            c.scores
                .iter()
                .find(|s| s.capability == primary)
                .map_or(f64::NEG_INFINITY, |s| s.candidate)
        };
        candidates.sort_by(|a, b| primary_score(b).total_cmp(&primary_score(a)));
        // Candidates that lost the sweep are ledger rows too (rejected, with the reason).
        if let Some(best) = candidates.first() {
            let best_run = best.trained.run_id.clone();
            for c in candidates.iter().skip(1) {
                let reason = format!("not the best of sweep {sweep_id} (best: {best_run})");
                let rows = scored_rows(model, c, incumbent.as_deref(), generation, &reason);
                pending.push((
                    c.trained.run_id.clone(),
                    rows,
                    Some(c.trained.artifact.clone()),
                ));
            }
        }
        let decision = match candidates.first() {
            None => None,
            Some(best) => {
                let evals = to_evals(
                    &best.scores,
                    incumbent.as_deref(),
                    ctx.champions.champion_generation(),
                );
                Some(promote_and_report(
                    ReportTo {
                        control: ctx.control.as_ref(),
                        store: Some(&ctx.store),
                        manifest: ctx.manifest.as_ref(),
                    },
                    &ctx.champions,
                    &GenerationCandidate {
                        model,
                        bytes: &best.trained.bytes,
                        arch: None,
                        run_id: &best.trained.run_id,
                        job_id: best.trained.job_id.as_deref(),
                        evals: &evals,
                        gate: None,
                        lineage_dir: &ctx.lineage_dir,
                        decision_gates: None,
                        ledger_rows: None,
                    },
                )?)
            }
        };
        if let (Some(d), Some(best), Some(publisher)) =
            (&decision, candidates.first(), &ctx.publisher)
        {
            if d.verdict == watt_rl_sdk::ExperimentVerdict::Promoted {
                let bytes = &best.trained.bytes;
                let ext = if bytes.get(8) == Some(&b'{') {
                    "safetensors"
                } else {
                    "wrl6"
                };
                let manifest = watt_rl_sdk::ChampionManifest {
                    generation: d.generation,
                    lockbox_score: primary_score(best),
                    source: format!("watt-sweep {sweep_id}"),
                    model_name: Some(ctx.model.clone()),
                    arch: Some(d.arch.clone()),
                    notes: Some(best.trained.run_id.clone()),
                    ..Default::default()
                };
                publisher.publish_artifact(&ctx.project, bytes, ext, &manifest)?;
            }
        }
        // One experiment per sweep: every row shares the decision's experiment_seq.
        let seq = match decision.as_ref().and_then(|d| d.records.first()) {
            Some(r) => r.experiment_seq,
            None => next_experiment_seq(ctx),
        };
        for (run_id, mut rows, artifact) in pending {
            for r in &mut rows {
                r.experiment_seq = Some(seq);
            }
            report_rows(ctx, &run_id, rows, artifact.as_ref());
        }
        Ok(SweepOutcome {
            sweep_id,
            incumbent,
            candidates,
            failures,
            decision,
        })
    }
}

fn spec_row(
    model: &ProjectModel,
    spec: &watt_rl_sdk::CapabilitySpec,
    run_id: &str,
) -> wire::LedgerRow {
    let mut r = wire::LedgerRow::new(
        wire::LedgerKind::Experiment,
        &model.id.project,
        &model.id.name,
        &spec.name,
    );
    r.ts_ms = now_ms();
    r.run_id = Some(run_id.to_string());
    r.baseline = Some(spec.anchor);
    r.ceiling = spec.ceiling;
    r.direction = Some(spec.direction.into());
    r.metric = Some(spec.metric.clone());
    r.metric_desc = Some(spec.metric.clone());
    r.live_status = Some(spec.status.into());
    r.source = Some("auto".to_string());
    r
}

/// The ledger row of a job that produced no scorable model: the primary capability, verdict
/// `failed`, no score, the failure as `reason`.
#[must_use]
pub fn failed_row(
    model: &ProjectModel,
    run_id: &str,
    generation: u64,
    reason: &str,
) -> wire::LedgerRow {
    let spec = model
        .capabilities
        .iter()
        .find(|c| c.name == model.primary)
        .or_else(|| model.capabilities.first());
    let mut r = match spec {
        Some(s) => spec_row(model, s, run_id),
        None => wire::LedgerRow::new(
            wire::LedgerKind::Experiment,
            &model.id.project,
            &model.id.name,
            &model.primary,
        ),
    };
    r.generation = Some(generation);
    r.verdict = Some(wire::Verdict::Failed);
    r.reason = Some(format!(
        "failed: {}",
        reason.chars().take(500).collect::<String>()
    ));
    r
}

/// Ledger rows (one per capability) of a scored candidate that was not promoted.
#[must_use]
pub fn scored_rows(
    model: &ProjectModel,
    c: &Scored,
    incumbent: Option<&[CapabilityLockboxScore]>,
    generation: u64,
    reason: &str,
) -> Vec<wire::LedgerRow> {
    model
        .capabilities
        .iter()
        .filter_map(|spec| {
            let s = c.scores.iter().find(|s| s.capability == spec.name)?;
            let mut r = spec_row(model, spec, &c.trained.run_id);
            r.job_id.clone_from(&c.trained.job_id);
            r.generation = Some(generation);
            r.verdict = Some(wire::Verdict::Rejected);
            r.score = s.candidate.is_finite().then_some(s.candidate);
            r.intelligence_elo = r.score.map(|v| {
                watt_rl_sdk::wire::intelligence_elo(
                    v,
                    spec.anchor,
                    spec.ceiling,
                    spec.direction.into(),
                )
            });
            r.rows = Some(s.rows as u64);
            r.leak_suspected = Some(s.leak_suspected);
            r.lockbox = Some(watt_rl_sdk::elo::lockbox_version_id(
                &model.id.project,
                &spec.name,
                s.lockbox_hash,
            ));
            r.incumbent_score = incumbent
                .and_then(|i| i.iter().find(|x| x.capability == spec.name))
                .map(|x| x.candidate)
                .filter(|v| v.is_finite());
            r.reason = Some(reason.to_string());
            Some(r)
        })
        .collect()
}

/// The next `experiment_seq` of the model in Watt's ledger (`1` when unknown).
fn next_experiment_seq(ctx: &JobContext) -> u64 {
    ctx.control
        .as_ref()
        .and_then(|c| c.fetch_ledger(&ctx.project, Some(&ctx.model)).ok())
        .and_then(|rows| rows.iter().filter_map(|r| r.experiment_seq).max())
        .map_or(1, |m| m + 1)
}

fn report_rows(
    ctx: &JobContext,
    run_id: &str,
    rows: Vec<wire::LedgerRow>,
    candidate: Option<&ArtifactRef>,
) {
    let Some(c) = &ctx.control else { return };
    let mut report = EvalReport::new(
        &ctx.project,
        &ctx.model,
        run_id,
        EvalKind::Lockbox,
        now_ms(),
    );
    report.rows = rows;
    report.candidate = candidate.cloned();
    report.manifest.clone_from(&ctx.manifest);
    if let Err(e) = c.post_eval(&report) {
        eprintln!("watt job: ledger rows for {run_id}: {e}");
    }
}

/// `loops` of the locally installed champion's manifest (written by the champion watcher).
fn local_champion_loops(store: &ChampionStore) -> Option<u8> {
    let path = store
        .dir()
        .join(crate::champion_sync::LOCAL_CHAMPION_MANIFEST_FILENAME);
    let text = std::fs::read_to_string(path).ok()?;
    watt_rl_sdk::ChampionManifest::from_json(&text).ok()?.loops
}

/// Raw records of lockbox shard files (in the given order).
///
/// # Errors
/// A malformed shard.
pub fn lockbox_records(blobs: &[Vec<u8>]) -> Result<Vec<&[u8]>, String> {
    let mut out = Vec::new();
    for b in blobs {
        let mut r = Wt02ShardReader::new(b).map_err(|e| format!("lockbox shard: {e}"))?;
        while let Some(rec) = r.next_raw() {
            out.push(rec.map_err(|e| format!("lockbox record: {e}"))?);
        }
    }
    Ok(out)
}

/// Candidate scores as promotion evals: the incumbent re-scored on the same lockbox is both
/// the bar and the live decision path (the armed champion is what ships).
#[must_use]
pub fn to_evals(
    scores: &[CapabilityLockboxScore],
    incumbent: Option<&[CapabilityLockboxScore]>,
    incumbent_generation: u64,
) -> Vec<CapabilityEval> {
    scores
        .iter()
        .map(|s| {
            let mut ev = s.to_capability_eval();
            if let Some(inc) =
                incumbent.and_then(|i| i.iter().find(|x| x.capability == s.capability))
            {
                ev = ev.with_incumbent(inc.candidate).with_live_baseline(
                    format!("champion gen {incumbent_generation}"),
                    inc.candidate,
                );
            }
            ev
        })
        .collect()
}

/// Where [`promote_and_report`] reports (`control: None` = decide locally only).
#[derive(Clone, Copy)]
pub struct ReportTo<'a> {
    pub control: Option<&'a WattControlClient>,
    pub store: Option<&'a ContentStore>,
    pub manifest: Option<&'a CapabilityManifest>,
}

/// Decide with [`ChampionStore::promote_generation`] (the ledger comes from Watt when
/// `to.control` is set) and report: the `EvalReport` (ledger rows), the champion in R2 when
/// promoted, the `PromotionEvent`, then flush the ledger spool.
///
/// # Errors
/// Promotion refused (missing evals, leakage) or a 4xx from Watt.
pub fn promote_and_report(
    to: ReportTo<'_>,
    champions: &ChampionStore,
    cand: &GenerationCandidate<'_>,
) -> Result<GenerationDecision, String> {
    let ReportTo {
        control,
        store,
        manifest,
    } = to;
    let model = cand.model;
    let (bytes, run_id, job_id, lineage_dir) =
        (cand.bytes, cand.run_id, cand.job_id, cand.lineage_dir);
    let remote = match control {
        Some(c) => Some(c.fetch_ledger(&model.id.project, Some(&model.id.name))?),
        None => None,
    };
    let cfg = AutoRetrainConfig::default_for(&model.id.project, "");
    let decision = champions
        .promote_generation(
            &cfg,
            &GenerationCandidate {
                ledger_rows: remote.as_deref().or(cand.ledger_rows),
                ..*cand
            },
        )
        .map_err(|e| e.to_string())?;
    let Some(c) = control else {
        return Ok(decision);
    };
    let now = now_ms();
    let promoted = decision.verdict == watt_rl_sdk::ExperimentVerdict::Promoted;
    let champion = match store {
        Some(s) if promoted => Some(s.put_bytes(bytes, ArtifactKind::Model)?),
        _ => None,
    };
    let mut report = EvalReport::new(
        &model.id.project,
        &model.id.name,
        run_id,
        EvalKind::Lockbox,
        now,
    );
    report.rows = decision
        .records
        .iter()
        .map(watt_rl_sdk::ExperimentRecord::to_ledger_row)
        .collect();
    report.candidate.clone_from(&champion);
    report.manifest = manifest.cloned();
    c.post_eval(&report)?;
    let event = PromotionEvent {
        schema: wire::WIRE_SCHEMA_VERSION,
        ts_ms: now,
        project: model.id.project.clone(),
        model: model.id.name.clone(),
        run_id: run_id.to_string(),
        job_id: job_id.map(str::to_string),
        outcome: outcome_wire(&decision.outcome),
        verdict: decision.verdict.into(),
        generation: decision.generation,
        display_name: decision.display_name.clone(),
        arch: decision.arch.clone(),
        project_elo: decision.project_elo,
        champion,
        capabilities: decision
            .capabilities
            .iter()
            .map(|d| PromotionCapability {
                capability: d.capability.clone(),
                bar: d.bar,
                candidate: d.candidate,
                beat: d.beat,
                regressed: d.regressed,
                lockbox: None,
                lcb: d.lcb.as_ref().map(|l| f64::from(l.lcb)),
            })
            .collect(),
        capability_elos: Vec::new(),
        manifest: manifest.cloned(),
    };
    c.post_promotion(&event)?;
    c.flush_ledger(lineage_dir, &model.id.project)?;
    Ok(decision)
}

/// Wire form of a [`PromoteOutcome`].
#[must_use]
pub fn outcome_wire(o: &PromoteOutcome) -> wire::PromotionOutcome {
    match o {
        PromoteOutcome::Promoted { .. } => wire::PromotionOutcome::Promoted,
        PromoteOutcome::RejectedDidNotBeatChampion => {
            wire::PromotionOutcome::RejectedDidNotBeatChampion
        }
        PromoteOutcome::RejectedLockboxGate => wire::PromotionOutcome::RejectedLockboxGate,
        PromoteOutcome::RejectedLiveGuard => wire::PromotionOutcome::RejectedLiveGuard,
        PromoteOutcome::Held => wire::PromotionOutcome::Held,
        PromoteOutcome::Unseeded => wire::PromotionOutcome::Unseeded,
    }
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset_builder::tests::{registry, Toy};
    use crate::dataset_builder::DatasetBuilder;
    use watt_rl_sdk::multihead::{DecisionHead, MultiHeadPolicy};
    use watt_rl_sdk::runtime::RuntimePolicy;

    fn tiny(scale: f32) -> RuntimePolicy {
        let (inp, hidden) = (3usize, 8usize);
        let w = |n: usize, s: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * 37 % 17) as f32 / 17.0 - 0.5) * s)
                .collect()
        };
        let head =
            DecisionHead::new("alert", 2, hidden, w(2 * hidden, scale), vec![0.0, 0.1]).unwrap();
        RuntimePolicy::MultiHead(
            MultiHeadPolicy::new(
                inp,
                hidden,
                1,
                w(hidden * inp, 0.6),
                vec![0.0; hidden],
                vec![w(3 * hidden * hidden, 0.4)],
                vec![vec![0.0; 3 * hidden]],
                vec![head],
                Vec::new(),
                0.0,
            )
            .unwrap(),
        )
    }

    #[test]
    fn lockbox_eval_and_ledger_rows_cover_every_job() {
        let reg = registry();
        let heads = Heads::from_registry(&reg).unwrap();
        let dir = std::env::temp_dir().join(format!("watt_job_eval_{}", std::process::id()));
        let built = DatasetBuilder::new("toy", "Gen", &Toy, &heads)
            .build(&dir)
            .unwrap();
        let blobs: Vec<Vec<u8>> = built
            .lockbox
            .iter()
            .map(|p| std::fs::read(p).unwrap())
            .collect();
        let records = lockbox_records(&blobs).unwrap();
        assert_eq!(records.len() as u64, built.n_lockbox);
        let specs = heads.specs();
        let score = |scale: f32| {
            let mut e = EventEngine::new(tiny(scale), ComputeBudget::default(), 1024);
            score_lockbox(&mut e, &records, &specs)
        };
        let cand = score(0.8);
        let inc = score(-0.8);
        assert_eq!(cand.len(), 1);
        assert_eq!(cand[0].capability, "measure_alert");
        assert!(
            cand[0].rows > 0 && cand[0].candidate.is_finite(),
            "{cand:?}"
        );
        assert_eq!(cand[0].lockbox_hash, inc[0].lockbox_hash, "same lockbox");

        let evals = to_evals(&cand, Some(&inc), 7);
        assert_eq!(evals[0].incumbent, Some(inc[0].candidate));
        assert_eq!(
            evals[0].live_baseline.as_ref().map(|b| b.name.as_str()),
            Some("champion gen 7")
        );

        let model = reg.project_model(watt_rl_sdk::fleet::ModelId::new("toy", "Gen"), &());
        let mut fail = failed_row(&model, "run-x", 7, "OOM");
        fail.experiment_seq = Some(3);
        fail.validate().unwrap();
        assert_eq!(fail.verdict, Some(wire::Verdict::Failed));
        assert_eq!(fail.generation, Some(7));
        assert!(fail.score.is_none() && fail.reason.as_deref() == Some("failed: OOM"));

        let scored = Scored {
            trained: Trained {
                run_id: "run-y".into(),
                job_id: Some("job-y".into()),
                spec: watt_rl_sdk::TrainJobSpec::wt02_default("toy", 0),
                bytes: Vec::new(),
                artifact: ArtifactRef {
                    bucket: None,
                    key: format!("blobs/sha256/{}", "b".repeat(64)),
                    sha256: "b".repeat(64),
                    bytes: 1,
                    kind: ArtifactKind::Model,
                },
                wall_secs: 1.0,
            },
            scores: cand.clone(),
        };
        let mut rows = scored_rows(&model, &scored, Some(&inc), 7, "lost");
        assert_eq!(rows.len(), 1);
        rows[0].experiment_seq = Some(3);
        rows[0].validate().unwrap();
        assert_eq!(rows[0].score, Some(cand[0].candidate));
        assert_eq!(rows[0].incumbent_score, Some(inc[0].candidate));
        assert!(rows[0].intelligence_elo.is_some() && rows[0].lockbox.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
