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
            .map_err(|e| format!("sandbox submit failed: {e}"))?;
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
            .map_err(|e| format!("sandbox status failed: {e}"))?;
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
        let start = Instant::now();
        loop {
            let st = self.status(job_id)?;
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
    pub fn download_artifact(&self, job_id: &str, artifact_name: &str) -> Result<Vec<u8>, String> {
        let clean = artifact_name.trim_start_matches('/');
        let url = format!("{}/{job_id}/artifacts/{clean}", self.jobs_url);
        let resp = self
            .agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call()
            .map_err(|e| format!("sandbox artifact download failed: {e}"))?;
        let mut bytes = Vec::new();
        resp.into_reader()
            .read_to_end(&mut bytes)
            .map_err(|e| format!("sandbox artifact read failed: {e}"))?;
        Ok(bytes)
    }
}
