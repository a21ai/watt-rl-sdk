//! First-Class Native Training Client (`POST /v1/train/jobs`, `v0.8.1`).
//!
//! Replaces the legacy `/v1/sandbox/jobs` container-command hack for native RL / LoRA / GRPO
//! training workloads on Watt Mission Control (`watt-mc` -> `watt-train`).

use std::io::Read;
use std::time::{Duration, Instant};

use serde::Deserialize;
use watt_rl_sdk::train::TrainJobSpec;

use crate::auth::WattConfig;
use crate::sandbox::SandboxJobStatus;

/// Response from `POST /v1/train/jobs` (`202 Accepted`) and `GET /v1/train/jobs/{id}` (`200 OK`).
#[derive(Debug, Clone, Deserialize)]
pub struct TrainJobResponse {
    pub id: String,
    #[serde(default)]
    pub job_id: Option<String>,
    #[serde(default)]
    pub run: Option<u64>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub unschedulable: Option<String>,
    #[serde(default)]
    pub stdout_tail: Option<String>,
    #[serde(default)]
    pub stderr_tail: Option<String>,
    #[serde(default)]
    pub artifacts: Vec<String>,
}

/// Alias for [`TrainJobResponse`] representing a polled native training job status snapshot.
pub type TrainJobStatus = TrainJobResponse;

impl TrainJobResponse {
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        matches!(
            self.status.as_str(),
            "succeeded" | "completed" | "failed" | "cancelled" | "timed_out" | "error"
        )
    }

    #[must_use]
    pub fn is_success(&self) -> bool {
        matches!(self.status.as_str(), "succeeded" | "completed")
            && self.exit_code.unwrap_or(0) == 0
    }

    /// Canonical job key: `job_id` when MC returns one, else `id` (`v0.9.6`).
    #[must_use]
    pub fn key(&self) -> &str {
        match self.job_id.as_deref() {
            Some(j) if !j.is_empty() => j,
            _ => &self.id,
        }
    }

    /// Human-readable failure summary including MC's stderr/stdout tails (`v0.9.6`).
    #[must_use]
    pub fn failure_summary(&self) -> String {
        job_failure_message(self)
    }

    /// Convert to [`SandboxJobStatus`] so existing `AutoLoopRunner::with_on_status` callbacks
    /// work seamlessly without breaking downstream signatures.
    #[must_use]
    pub fn as_progress_status(&self) -> SandboxJobStatus {
        SandboxJobStatus {
            id: self.id.clone(),
            status: self.status.clone(),
            node: self.node.clone(),
            exit_code: self.exit_code,
            stdout_tail: self.stdout_tail.clone(),
            stderr_tail: self.stderr_tail.clone(),
            error: self.error.clone(),
        }
    }
}

/// Completed training run returned by [`WattTrainClient::submit_and_wait`] (`v0.9.5`).
#[derive(Debug, Clone)]
pub struct TrainRunResult {
    /// Response of the initial `POST /v1/train/jobs` (`v0.9.6`).
    pub submit: TrainJobResponse,
    pub status: TrainJobStatus,
    pub artifact_name: String,
    pub artifact_bytes: Vec<u8>,
    pub wall_secs: f64,
}

/// Structured failure from [`WattTrainClient::submit_and_wait_detailed`] (`v0.9.6`).
#[derive(Debug, Clone)]
pub struct TrainRunError {
    /// Submit response, when the submit itself succeeded.
    pub submit: Option<Box<TrainJobResponse>>,
    /// Last polled status, when polling reached a terminal state.
    pub status: Option<Box<TrainJobStatus>>,
    /// Human-readable message (includes node and stdout/stderr tails when known).
    pub message: String,
}

impl std::fmt::Display for TrainRunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for TrainRunError {}

/// Default whole-request timeout for train artifact downloads, including the `302` follow to
/// the presigned R2 URL (`v0.9.6`; the 45s API agent timed out on multi-MB checkpoints).
pub const DEFAULT_TRAIN_ARTIFACT_TIMEOUT_SECS: u64 = 600;

/// Default attempts for train artifact downloads (transient errors retried with backoff).
pub const DEFAULT_TRAIN_ARTIFACT_ATTEMPTS: u32 = 4;

/// First-class HTTP client for Watt Mission Control's `/v1/train/jobs` API.
pub struct WattTrainClient {
    agent: ureq::Agent,
    jobs_url: String,
    auth_header: String,
    artifact_timeout: Duration,
    artifact_attempts: u32,
    artifact_backoff: Duration,
}

/// Format a failed terminal job, including MC's stdout/stderr tails (`v0.9.6`).
fn job_failure_message(done: &TrainJobStatus) -> String {
    let mut msg = format!(
        "train job {} failed (status={}, exit_code={:?}, error={:?}",
        done.key(),
        done.status,
        done.exit_code,
        done.error
    );
    if let Some(node) = done.node.as_deref() {
        msg.push_str(", node=");
        msg.push_str(node);
    }
    if let Some(u) = done.unschedulable.as_deref() {
        msg.push_str(", unschedulable=");
        msg.push_str(u);
    }
    msg.push(')');
    for (label, tail) in [("stderr", &done.stderr_tail), ("stdout", &done.stdout_tail)] {
        if let Some(t) = tail.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
            let start = t.len().saturating_sub(2000);
            let start = (start..t.len())
                .find(|&i| t.is_char_boundary(i))
                .unwrap_or(t.len());
            msg.push_str("\n--- ");
            msg.push_str(label);
            msg.push_str(" tail ---\n");
            msg.push_str(&t[start..]);
        }
    }
    msg
}

fn is_transient_ureq(e: &ureq::Error) -> bool {
    match e {
        ureq::Error::Transport(_) => true,
        ureq::Error::Status(code, _) => *code >= 500 || *code == 429 || *code == 408,
    }
}

impl WattTrainClient {
    #[must_use]
    pub fn new(cfg: WattConfig) -> Self {
        let agent = cfg.agent();
        let jobs_url = format!("{}/v1/train/jobs", cfg.base_url);
        let auth_header = format!("Bearer {}", cfg.api_key);
        Self {
            agent,
            jobs_url,
            auth_header,
            artifact_timeout: Duration::from_secs(DEFAULT_TRAIN_ARTIFACT_TIMEOUT_SECS),
            artifact_attempts: DEFAULT_TRAIN_ARTIFACT_ATTEMPTS,
            artifact_backoff: Duration::from_secs(1),
        }
    }

    /// Override the artifact download timeout (covers the redirect follow, `v0.9.6`).
    #[must_use]
    pub fn with_artifact_timeout(mut self, timeout: Duration) -> Self {
        self.artifact_timeout = timeout.max(Duration::from_secs(1));
        self
    }

    /// Override artifact download attempts (`>= 1`) and the initial backoff (doubles per retry,
    /// capped at 30s, `v0.9.6`).
    #[must_use]
    pub fn with_artifact_retry(mut self, attempts: u32, initial_backoff: Duration) -> Self {
        self.artifact_attempts = attempts.max(1);
        self.artifact_backoff = initial_backoff;
        self
    }

    /// Submit a native training job to `POST /v1/train/jobs`.
    ///
    /// `v0.9.6`: refuses while the fleet training freeze is on
    /// ([`watt_rl_sdk::training_freeze_active`]).
    pub fn submit_train_job(&self, spec: &TrainJobSpec) -> Result<TrainJobResponse, String> {
        if watt_rl_sdk::training_freeze_active_for(&spec.name) {
            return Err(
                "training freeze is on (WATT_TRAINING_FREEZE / ~/.area21/TRAINING_FREEZE): not submitting"
                    .to_string(),
            );
        }
        spec.validate()
            .map_err(|e| format!("train job spec rejected before submit: {e}"))?;
        let body = spec.to_json();
        let resp = self
            .agent
            .post(&self.jobs_url)
            .set("Authorization", &self.auth_header)
            .set("Content-Type", "application/json")
            .send_string(&body)
            .map_err(|e| crate::auth::format_ureq_error("train job submit failed", e))?;
        resp.into_json::<TrainJobResponse>()
            .map_err(|e| format!("train job submit json decode failed: {e}"))
    }

    fn get_train_job_classify(&self, job_id: &str) -> Result<TrainJobStatus, (String, bool)> {
        let url = format!("{}/{job_id}", self.jobs_url);
        let resp = match self
            .agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call()
        {
            Ok(r) => r,
            Err(e) => {
                let is_transient = match &e {
                    ureq::Error::Transport(_) => true,
                    ureq::Error::Status(code, _) => *code >= 500 || *code == 429 || *code == 408,
                };
                return Err((
                    crate::auth::format_ureq_error("train job status failed", e),
                    is_transient,
                ));
            }
        };
        resp.into_json::<TrainJobStatus>()
            .map_err(|e| (format!("train job status json decode failed: {e}"), false))
    }

    /// Fetch current status via `GET /v1/train/jobs/{id}`.
    pub fn get_train_job(&self, job_id: &str) -> Result<TrainJobStatus, String> {
        self.get_train_job_classify(job_id).map_err(|(e, _)| e)
    }

    /// Poll `GET /v1/train/jobs/{id}` until terminal state or `max_wait`, retrying transient
    /// connect/timeout/5xx errors with capped exponential backoff.
    pub fn wait_train_job_until_done(
        &self,
        job_id: &str,
        poll_interval: Duration,
        max_wait: Duration,
    ) -> Result<TrainJobStatus, String> {
        self.wait_train_job_until_done_with_progress(job_id, poll_interval, max_wait, |_| {})
    }

    /// Poll `GET /v1/train/jobs/{id}` until terminal state or `max_wait`, invoking `on_status(&st)`
    /// whenever `st.status` or `st.node` changes, retrying up to 8 consecutive transient poll errors.
    pub fn wait_train_job_until_done_with_progress<F>(
        &self,
        job_id: &str,
        poll_interval: Duration,
        max_wait: Duration,
        mut on_status: F,
    ) -> Result<TrainJobStatus, String>
    where
        F: FnMut(&TrainJobStatus),
    {
        const MAX_CONSECUTIVE_TRANSIENT_ERRORS: u32 = 8;
        const MAX_TRANSIENT_BACKOFF: Duration = Duration::from_secs(15);

        let start = Instant::now();
        let mut last_state: Option<(String, Option<String>)> = None;
        let mut consecutive_transient_errors = 0u32;
        loop {
            match self.get_train_job_classify(job_id) {
                Ok(st) => {
                    consecutive_transient_errors = 0;
                    let cur = (st.status.clone(), st.node.clone());
                    if last_state.as_ref() != Some(&cur) {
                        on_status(&st);
                        last_state = Some(cur);
                    }
                    if st.is_terminal() {
                        return Ok(st);
                    }
                    if start.elapsed() >= max_wait {
                        return Err(format!(
                            "train job {job_id} timed out after {}s (last status: {})",
                            max_wait.as_secs(),
                            st.status
                        ));
                    }
                    std::thread::sleep(poll_interval);
                }
                Err((err, false)) => return Err(err),
                Err((err, true)) => {
                    consecutive_transient_errors += 1;
                    if consecutive_transient_errors > MAX_CONSECUTIVE_TRANSIENT_ERRORS {
                        return Err(format!(
                            "{err} (after {consecutive_transient_errors} consecutive transient poll failures)"
                        ));
                    }
                    let elapsed = start.elapsed();
                    if elapsed >= max_wait {
                        return Err(format!(
                            "train job {job_id} timed out after {}s (last transient poll error: {err})",
                            max_wait.as_secs()
                        ));
                    }
                    let base = poll_interval.max(Duration::from_millis(5));
                    let mult = 1u32 << (consecutive_transient_errors - 1).min(4);
                    let backoff = base
                        .saturating_mul(mult)
                        .min(MAX_TRANSIENT_BACKOFF)
                        .min(max_wait.saturating_sub(elapsed));
                    std::thread::sleep(backoff);
                }
            }
        }
    }

    /// Download a produced artifact (e.g. `candidate.wrl6`) from
    /// `GET /v1/train/jobs/{id}/artifacts/{name}` (handles `302` redirect to presigned R2 GET URL,
    /// stripping `Authorization` on redirect).
    ///
    /// `v0.9.6`: both hops use the artifact timeout (default
    /// [`DEFAULT_TRAIN_ARTIFACT_TIMEOUT_SECS`]) instead of the 45s API agent, and transient
    /// failures (transport errors, `408`/`429`/`5xx`, truncated bodies) are retried up to
    /// [`DEFAULT_TRAIN_ARTIFACT_ATTEMPTS`] times with exponential backoff, re-requesting a fresh
    /// presigned URL each attempt.
    pub fn download_train_artifact(
        &self,
        job_id: &str,
        artifact_name: &str,
    ) -> Result<Vec<u8>, String> {
        let clean = artifact_name.trim_start_matches('/');
        let url = format!("{}/{job_id}/artifacts/{clean}", self.jobs_url);
        let no_redir_agent = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout(self.artifact_timeout)
            .user_agent(crate::auth::USER_AGENT)
            .build();
        let follow_agent = ureq::AgentBuilder::new()
            .timeout(self.artifact_timeout)
            .user_agent(crate::auth::USER_AGENT)
            .build();
        let mut backoff = self.artifact_backoff;
        let mut last_err = String::new();
        for attempt in 1..=self.artifact_attempts {
            match self.download_artifact_once(&no_redir_agent, &follow_agent, &url) {
                Ok(bytes) => return Ok(bytes),
                Err((err, transient)) => {
                    if !transient || attempt == self.artifact_attempts {
                        return Err(if attempt > 1 {
                            format!("{err} (after {attempt} attempts)")
                        } else {
                            err
                        });
                    }
                    last_err = err;
                    std::thread::sleep(backoff);
                    backoff = backoff.saturating_mul(2).min(Duration::from_secs(30));
                }
            }
        }
        Err(last_err)
    }

    fn download_artifact_once(
        &self,
        no_redir_agent: &ureq::Agent,
        follow_agent: &ureq::Agent,
        url: &str,
    ) -> Result<Vec<u8>, (String, bool)> {
        let resp = no_redir_agent
            .get(url)
            .set("Authorization", &self.auth_header)
            .call();
        let final_resp = match resp {
            Ok(r) if matches!(r.status(), 301 | 302 | 303 | 307 | 308) => {
                let loc = r
                    .header("Location")
                    .ok_or_else(|| {
                        (
                            "train artifact redirect missing Location header".to_string(),
                            false,
                        )
                    })?
                    .to_string();
                follow_agent.get(&loc).call().map_err(|e| {
                    let transient = is_transient_ureq(&e);
                    (
                        crate::auth::format_ureq_error(
                            "train artifact redirect download failed",
                            e,
                        ),
                        transient,
                    )
                })?
            }
            Ok(r) => r,
            Err(e) => {
                let transient = is_transient_ureq(&e);
                return Err((
                    crate::auth::format_ureq_error("train artifact download failed", e),
                    transient,
                ));
            }
        };
        let expected_len = final_resp
            .header("Content-Length")
            .and_then(|v| v.trim().parse::<usize>().ok());
        let mut bytes = Vec::with_capacity(expected_len.unwrap_or(0));
        final_resp
            .into_reader()
            .read_to_end(&mut bytes)
            .map_err(|e| (format!("train artifact read failed: {e}"), true))?;
        if let Some(n) = expected_len {
            if bytes.len() != n {
                return Err((
                    format!("train artifact truncated: got {} of {n} bytes", bytes.len()),
                    true,
                ));
            }
        }
        Ok(bytes)
    }

    /// Submit a batch of [`TrainJobSpec`]s in bounded parallel waves of `parallelism`, poll each
    /// until completion, and download its primary artifact (`v0.9.2`).
    #[must_use]
    pub fn submit_and_wait_batch(
        &self,
        specs: &[TrainJobSpec],
        parallelism: usize,
        poll_interval: Duration,
        max_wait: Duration,
    ) -> Vec<crate::sweep::BatchJobOutcome> {
        crate::sweep::submit_and_wait_batch(self, specs, parallelism, poll_interval, max_wait)
    }

    /// One-call ergonomic submit -> poll with progress callback -> download primary checkpoint
    /// bytes (`v0.9.5`).
    pub fn submit_and_wait<F>(
        &self,
        spec: &TrainJobSpec,
        poll_interval: Duration,
        max_wait: Duration,
        on_status: F,
    ) -> Result<TrainRunResult, String>
    where
        F: FnMut(&TrainJobStatus),
    {
        self.submit_and_wait_detailed(spec, poll_interval, max_wait, on_status)
            .map_err(|e| e.message)
    }

    /// Same as [`Self::submit_and_wait`], returning a structured [`TrainRunError`] that keeps the
    /// submit response and last status (`v0.9.6`). Polls and downloads by
    /// [`TrainJobResponse::key`] (`job_id` when present).
    pub fn submit_and_wait_detailed<F>(
        &self,
        spec: &TrainJobSpec,
        poll_interval: Duration,
        max_wait: Duration,
        on_status: F,
    ) -> Result<TrainRunResult, TrainRunError>
    where
        F: FnMut(&TrainJobStatus),
    {
        let t0 = Instant::now();
        let submitted = self
            .submit_train_job(spec)
            .map_err(|message| TrainRunError {
                submit: None,
                status: None,
                message,
            })?;
        let key = submitted.key().to_string();
        let done = match self.wait_train_job_until_done_with_progress(
            &key,
            poll_interval,
            max_wait,
            on_status,
        ) {
            Ok(d) => d,
            Err(e) => {
                return Err(TrainRunError {
                    submit: Some(Box::new(submitted)),
                    status: None,
                    message: format!("train job {key}: {e}"),
                })
            }
        };
        let wall_secs = t0.elapsed().as_secs_f64();
        if !done.is_success() {
            return Err(TrainRunError {
                message: job_failure_message(&done),
                submit: Some(Box::new(submitted)),
                status: Some(Box::new(done)),
            });
        }
        let artifact_name = spec
            .artifact_paths
            .first()
            .cloned()
            .or_else(|| done.artifacts.first().cloned())
            .unwrap_or_else(|| "candidate.wrl6".to_string());
        let artifact_bytes = match self.download_train_artifact(&key, &artifact_name) {
            Ok(b) if !b.is_empty() => b,
            Ok(_) => {
                return Err(TrainRunError {
                    message: format!("train job {key} returned empty artifact '{artifact_name}'"),
                    submit: Some(Box::new(submitted)),
                    status: Some(Box::new(done)),
                })
            }
            Err(e) => {
                return Err(TrainRunError {
                    message: format!("train job {key}: {e}"),
                    submit: Some(Box::new(submitted)),
                    status: Some(Box::new(done)),
                })
            }
        };
        Ok(TrainRunResult {
            submit: submitted,
            status: done,
            artifact_name,
            artifact_bytes,
            wall_secs,
        })
    }

    /// Cancel an active training job (`POST /v1/train/jobs/{id}/cancel`, falling back to
    /// `DELETE /v1/train/jobs/{id}`, `v0.9.5`).
    pub fn cancel(&self, job_id: &str) -> Result<TrainJobStatus, String> {
        let post_url = format!("{}/{job_id}/cancel", self.jobs_url);
        let resp = self
            .agent
            .post(&post_url)
            .set("Authorization", &self.auth_header)
            .call();
        match resp {
            Ok(r) => r
                .into_json::<TrainJobStatus>()
                .map_err(|e| format!("train job cancel json decode failed: {e}")),
            Err(ureq::Error::Status(404 | 405, _)) => {
                let del_url = format!("{}/{job_id}", self.jobs_url);
                let r = self
                    .agent
                    .delete(&del_url)
                    .set("Authorization", &self.auth_header)
                    .call()
                    .map_err(|e| crate::auth::format_ureq_error("train job cancel failed", e))?;
                r.into_json::<TrainJobStatus>()
                    .map_err(|e| format!("train job cancel json decode failed: {e}"))
            }
            Err(e) => Err(crate::auth::format_ureq_error("train job cancel failed", e)),
        }
    }

    /// List training jobs, optionally filtered by `project` and `status` (e.g. `"active"`,
    /// `"failed"`), via `GET /v1/train/jobs?project=..&status=..` (`v0.9.6`). Use it to find
    /// orphaned jobs after an agent dies. Filters the server does not apply are ignored by it;
    /// `status` is also applied client-side (`"active"` = non-terminal).
    pub fn list_jobs(
        &self,
        project: Option<&str>,
        status: Option<&str>,
    ) -> Result<Vec<TrainJobStatus>, String> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum JobsListResp {
            Vec(Vec<TrainJobStatus>),
            Wrapped { jobs: Vec<TrainJobStatus> },
        }
        let mut url = self.jobs_url.clone();
        let mut sep = '?';
        for (k, v) in [("project", project), ("status", status)] {
            if let Some(v) = v {
                url.push(sep);
                url.push_str(k);
                url.push('=');
                for b in v.bytes() {
                    if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                        url.push(b as char);
                    } else {
                        url.push_str(&format!("%{b:02X}"));
                    }
                }
                sep = '&';
            }
        }
        let resp = self
            .agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call()
            .map_err(|e| crate::auth::format_ureq_error("list train jobs failed", e))?;
        let parsed: JobsListResp = resp
            .into_json()
            .map_err(|e| format!("list train jobs json decode failed: {e}"))?;
        let jobs = match parsed {
            JobsListResp::Vec(v) => v,
            JobsListResp::Wrapped { jobs } => jobs,
        };
        Ok(match status {
            Some("active") => jobs.into_iter().filter(|j| !j.is_terminal()).collect(),
            Some(st) => jobs.into_iter().filter(|j| j.status == st).collect(),
            None => jobs,
        })
    }

    /// List all non-terminal (queued/running) training jobs on Watt Mission Control.
    ///
    /// Tries `GET /v1/train/jobs?status=active`; on `405 Method Not Allowed` (older MC builds)
    /// falls back to `POST /v1/train/jobs/list` with `{"status":"active"}` (`v0.9.6`). It never
    /// POSTs to `/v1/train/jobs` itself, which would submit a job.
    pub fn list_active(&self) -> Result<Vec<TrainJobStatus>, String> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum JobsListResp {
            Vec(Vec<TrainJobStatus>),
            Wrapped { jobs: Vec<TrainJobStatus> },
        }
        let get_url = format!("{}?status=active", self.jobs_url);
        let resp = match self
            .agent
            .get(&get_url)
            .set("Authorization", &self.auth_header)
            .call()
        {
            Ok(r) => r,
            Err(ureq::Error::Status(405, _)) => {
                let post_url = format!("{}/list", self.jobs_url);
                self.agent
                    .post(&post_url)
                    .set("Authorization", &self.auth_header)
                    .set("Content-Type", "application/json")
                    .send_string(r#"{"status":"active"}"#)
                    .map_err(|e| {
                        crate::auth::format_ureq_error(
                            "list active train jobs failed (GET returned 405, POST /list fallback)",
                            e,
                        )
                    })?
            }
            Err(e) => {
                return Err(crate::auth::format_ureq_error(
                    "list active train jobs failed",
                    e,
                ))
            }
        };
        let parsed: JobsListResp = resp
            .into_json()
            .map_err(|e| format!("list active train jobs json decode failed: {e}"))?;
        let jobs = match parsed {
            JobsListResp::Vec(v) => v,
            JobsListResp::Wrapped { jobs } => jobs,
        };
        Ok(jobs.into_iter().filter(|j| !j.is_terminal()).collect())
    }
}
