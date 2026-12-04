//! Native training client (`POST /v1/train/jobs`): submit a planner-built job, read its status.

use serde::Deserialize;
use watt_rl_sdk::schema::TrainJobSpec;

use crate::auth::WattConfig;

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

    /// Canonical job key: `job_id` when MC returns one, else `id`.
    #[must_use]
    pub fn key(&self) -> &str {
        match self.job_id.as_deref() {
            Some(j) if !j.is_empty() => j,
            _ => &self.id,
        }
    }
}

/// HTTP client for Watt Mission Control's `/v1/train/jobs` API.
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

    /// Submit a native training job to `POST /v1/train/jobs` (validated first).
    pub fn submit_train_job(&self, spec: &TrainJobSpec) -> Result<TrainJobResponse, String> {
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

    /// Fetch current status via `GET /v1/train/jobs/{id}`.
    pub fn get_train_job(&self, job_id: &str) -> Result<TrainJobStatus, String> {
        let url = format!("{}/{job_id}", self.jobs_url);
        let resp = self
            .agent
            .get(&url)
            .set("Authorization", &self.auth_header)
            .call()
            .map_err(|e| crate::auth::format_ureq_error("train job status failed", e))?;
        resp.into_json::<TrainJobStatus>()
            .map_err(|e| format!("train job status json decode failed: {e}"))
    }
}
