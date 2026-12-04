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
    pub status: TrainJobStatus,
    pub artifact_name: String,
    pub artifact_bytes: Vec<u8>,
    pub wall_secs: f64,
}

/// First-class HTTP client for Watt Mission Control's `/v1/train/jobs` API.
pub struct WattTrainClient {
    agent: ureq::Agent,
    jobs_url: String,
    auth_header: String,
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
        }
    }

    /// Submit a native training job to `POST /v1/train/jobs`.
    pub fn submit_train_job(&self, spec: &TrainJobSpec) -> Result<TrainJobResponse, String> {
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
    pub fn download_train_artifact(
        &self,
        job_id: &str,
        artifact_name: &str,
    ) -> Result<Vec<u8>, String> {
        let clean = artifact_name.trim_start_matches('/');
        let url = format!("{}/{job_id}/artifacts/{clean}", self.jobs_url);
        let no_redir_agent = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout(Duration::from_secs(120))
            .user_agent(crate::auth::USER_AGENT)
            .build();
        let resp = no_redir_agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call();
        let final_resp = match resp {
            Ok(r) if matches!(r.status(), 301 | 302 | 303 | 307 | 308) => {
                let loc = r
                    .header("Location")
                    .ok_or_else(|| "train artifact redirect missing Location header".to_string())?
                    .to_string();
                self.agent.get(&loc).call().map_err(|e| {
                    crate::auth::format_ureq_error("train artifact redirect download failed", e)
                })?
            }
            Ok(r) => r,
            Err(e) => {
                return Err(crate::auth::format_ureq_error(
                    "train artifact download failed",
                    e,
                ));
            }
        };
        let mut bytes = Vec::new();
        final_resp
            .into_reader()
            .read_to_end(&mut bytes)
            .map_err(|e| format!("train artifact read failed: {e}"))?;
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
        let t0 = Instant::now();
        let submitted = self.submit_train_job(spec)?;
        let done =
            self.wait_train_job_until_done_with_progress(&submitted.id, poll_interval, max_wait, on_status)?;
        let wall_secs = t0.elapsed().as_secs_f64();
        if !done.is_success() {
            return Err(format!(
                "train job {} failed (status={}, exit_code={:?}, error={:?})",
                done.id, done.status, done.exit_code, done.error
            ));
        }
        let artifact_name = spec
            .artifact_paths
            .first()
            .cloned()
            .or_else(|| done.artifacts.first().cloned())
            .unwrap_or_else(|| "candidate.wrl6".to_string());
        let artifact_bytes = self.download_train_artifact(&done.id, &artifact_name)?;
        if artifact_bytes.is_empty() {
            return Err(format!(
                "train job {} returned empty artifact '{artifact_name}'",
                done.id
            ));
        }
        Ok(TrainRunResult {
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

    /// List all non-terminal (queued/running) training jobs on Watt Mission Control
    /// (`GET /v1/train/jobs?status=active`, `v0.9.5`).
    pub fn list_active(&self) -> Result<Vec<TrainJobStatus>, String> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum JobsListResp {
            Vec(Vec<TrainJobStatus>),
            Wrapped { jobs: Vec<TrainJobStatus> },
        }
        let url = format!("{}?status=active", self.jobs_url);
        let resp = self
            .agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call()
            .map_err(|e| crate::auth::format_ureq_error("list active train jobs failed", e))?;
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
