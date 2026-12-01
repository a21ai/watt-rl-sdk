//! Canonical `/sandbox` job client for Watt Mission Control.
//!
//! Replaces per-repo `watt_sandbox.rs` submit/poll/artifact boilerplate across
//! ASG Glass, Shreddy's Tacos, Twetch, Clip RL, Quant, and Ordinals Wallet.

use std::io::Read;
use std::time::{Duration, Instant};

use serde::Deserialize;
use watt_rl_sdk::autoloop::SandboxJobSpec;

use crate::auth::WattConfig;

#[derive(Debug, Clone, Deserialize)]
pub struct SandboxJobResponse {
    pub id: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub stdout_tail: Option<String>,
    #[serde(default)]
    pub stderr_tail: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
}

/// Alias for [`SandboxJobResponse`] representing a polled job status snapshot (including `node`).
pub type SandboxJobStatus = SandboxJobResponse;

impl SandboxJobResponse {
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
}

pub struct WattSandboxClient {
    agent: ureq::Agent,
    jobs_url: String,
    auth_header: String,
}

impl WattSandboxClient {
    #[must_use]
    pub fn new(cfg: WattConfig) -> Self {
        let agent = cfg.agent();
        let jobs_url = format!("{}/v1/sandbox/jobs", cfg.base_url);
        let auth_header = format!("Bearer {}", cfg.api_key);
        Self {
            agent,
            jobs_url,
            auth_header,
        }
    }

    /// Submit a `SandboxJobSpec` to `POST /v1/sandbox/jobs`.
    pub fn submit(&self, spec: &SandboxJobSpec) -> Result<SandboxJobResponse, String> {
        let body = spec.to_json();
        let resp = self
            .agent
            .post(&self.jobs_url)
            .set("Authorization", &self.auth_header)
            .set("Content-Type", "application/json")
            .send_string(&body)
            .map_err(|e| crate::auth::format_ureq_error("sandbox submit failed", e))?;
        resp.into_json::<SandboxJobResponse>()
            .map_err(|e| format!("sandbox submit json decode failed: {e}"))
    }

    /// Fetch current status via `GET /v1/sandbox/jobs/{id}`.
    pub fn status(&self, job_id: &str) -> Result<SandboxJobResponse, String> {
        let url = format!("{}/{job_id}", self.jobs_url);
        let resp = self
            .agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call()
            .map_err(|e| crate::auth::format_ureq_error("sandbox status failed", e))?;
        resp.into_json::<SandboxJobResponse>()
            .map_err(|e| format!("sandbox status json decode failed: {e}"))
    }

    /// Poll `status(job_id)` until terminal state or `max_wait`.
    pub fn wait_until_done(
        &self,
        job_id: &str,
        poll_interval: Duration,
        max_wait: Duration,
    ) -> Result<SandboxJobResponse, String> {
        self.wait_until_done_with_progress(job_id, poll_interval, max_wait, |_| {})
    }

    /// Poll `status(job_id)` until terminal state or `max_wait`, invoking `on_status(&st)`
    /// whenever `st.status` or `st.node` changes (including the first poll and terminal state).
    pub fn wait_until_done_with_progress<F>(
        &self,
        job_id: &str,
        poll_interval: Duration,
        max_wait: Duration,
        mut on_status: F,
    ) -> Result<SandboxJobResponse, String>
    where
        F: FnMut(&SandboxJobStatus),
    {
        let start = Instant::now();
        let mut last_state: Option<(String, Option<String>)> = None;
        loop {
            let st = self.status(job_id)?;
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
                    "sandbox job {job_id} timed out after {}s (last status: {})",
                    max_wait.as_secs(),
                    st.status
                ));
            }
            std::thread::sleep(poll_interval);
        }
    }

    /// Download a produced artifact (e.g. `candidate.wrl6`) from `GET /v1/sandbox/jobs/{id}/artifacts/{name}`.
    ///
    /// Handles both direct `200 OK` byte streams and `301/302/303/307/308` redirects to presigned
    /// R2 `GET` URLs (stripping `Authorization: Bearer` on redirect so R2 does not reject dual auth).
    pub fn download_artifact(&self, job_id: &str, artifact_name: &str) -> Result<Vec<u8>, String> {
        let clean = artifact_name.trim_start_matches('/');
        let url = format!("{}/{job_id}/artifacts/{clean}", self.jobs_url);
        let no_redir_agent = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout(std::time::Duration::from_secs(120))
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
                    .ok_or_else(|| "sandbox artifact redirect missing Location header".to_string())?
                    .to_string();
                self.agent
                    .get(&loc)
                    .call()
                    .map_err(|e| {
                        crate::auth::format_ureq_error(
                            "sandbox artifact redirect download failed",
                            e,
                        )
                    })?
            }
            Ok(r) => r,
            Err(e) => {
                return Err(crate::auth::format_ureq_error(
                    "sandbox artifact download failed",
                    e,
                ));
            }
        };
        let mut bytes = Vec::new();
        final_resp
            .into_reader()
            .read_to_end(&mut bytes)
            .map_err(|e| format!("sandbox artifact read failed: {e}"))?;
        Ok(bytes)
    }
}
