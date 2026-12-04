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
        if watt_rl_sdk::training_freeze_active_for(&spec.vertical_id) {
            return Err(
                "training freeze is on (WATT_TRAINING_FREEZE / ~/.area21/TRAINING_FREEZE): not submitting"
                    .to_string(),
            );
        }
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

    /// Fetch current status via `GET /v1/sandbox/jobs/{id}`, classifying whether an error is
    /// transient (transport/connect/timeout or HTTP 408/429/5xx) vs permanent (e.g. 401/404).
    fn status_classify(&self, job_id: &str) -> Result<SandboxJobResponse, (String, bool)> {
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
                    crate::auth::format_ureq_error("sandbox status failed", e),
                    is_transient,
                ));
            }
        };
        resp.into_json::<SandboxJobResponse>()
            .map_err(|e| (format!("sandbox status json decode failed: {e}"), false))
    }

    /// Fetch current status via `GET /v1/sandbox/jobs/{id}`.
    pub fn status(&self, job_id: &str) -> Result<SandboxJobResponse, String> {
        self.status_classify(job_id).map_err(|(e, _)| e)
    }

    /// Poll `status(job_id)` until terminal state or `max_wait`.
    ///
    /// Automatically retries consecutive transient poll errors (e.g. `Connection refused` or
    /// HTTP 502/503/504 during a `watt-mc` rolling deploy) with capped exponential backoff
    /// before failing, while failing fast on permanent 4xx errors (e.g. 401/404).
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
    ///
    /// Automatically retries up to 8 consecutive transient poll errors (connect/timeout/reset or
    /// HTTP 408/429/5xx) with capped exponential backoff so a rolling `watt-mc` restart never
    /// drops a healthy GPU training job on the client side.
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
        const MAX_CONSECUTIVE_TRANSIENT_ERRORS: u32 = 8;
        const MAX_TRANSIENT_BACKOFF: Duration = Duration::from_secs(15);

        let start = Instant::now();
        let mut last_state: Option<(String, Option<String>)> = None;
        let mut consecutive_transient_errors = 0u32;
        loop {
            match self.status_classify(job_id) {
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
                            "sandbox job {job_id} timed out after {}s (last status: {})",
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
                            "sandbox job {job_id} timed out after {}s (last transient poll error: {err})",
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
                self.agent.get(&loc).call().map_err(|e| {
                    crate::auth::format_ureq_error("sandbox artifact redirect download failed", e)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn v0710_wait_until_done_retries_transient_errors_and_fails_fast_on_404() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);

        // Sequence for job-transient:
        //   1: running
        //   2: abrupt TCP close (simulates Connection refused / reset during rolling deploy)
        //   3: HTTP 502 Bad Gateway
        //   4: HTTP 503 Service Unavailable
        //   5: succeeded
        // Sequence for job-404:
        //   6: HTTP 404 Not Found (must fail immediately with 0 retries!)
        let srv = std::thread::spawn(move || {
            for (idx, stream) in listener.incoming().take(6).enumerate() {
                let mut s = stream.unwrap();
                hits_srv.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = s.read(&mut buf);
                match idx {
                    0 => {
                        let body = r#"{"id":"job-t1","status":"running","node":"aspen-006"}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = s.write_all(resp.as_bytes());
                    }
                    1 => {
                        // Drop socket without response (transport error)
                        drop(s);
                    }
                    2 => {
                        let _ = s.write_all(
                            b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\nContent-Length: 3\r\n\r\n502",
                        );
                    }
                    3 => {
                        let _ = s.write_all(
                            b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 3\r\n\r\n503",
                        );
                    }
                    4 => {
                        let body = r#"{"id":"job-t1","status":"succeeded","node":"aspen-006","exit_code":0}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = s.write_all(resp.as_bytes());
                    }
                    _ => {
                        let _ = s.write_all(
                            b"HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 9\r\n\r\nnot found",
                        );
                    }
                }
            }
        });

        let client = WattSandboxClient::new(WattConfig::new(&base, "watt_test"));
        let done = client
            .wait_until_done("job-t1", Duration::from_millis(5), Duration::from_secs(5))
            .expect("transient transport + 502 + 503 polls should recover");
        assert!(done.is_success());
        assert_eq!(done.node.as_deref(), Some("aspen-006"));
        assert_eq!(hits.load(Ordering::SeqCst), 5);

        let err = client
            .wait_until_done("job-404", Duration::from_millis(5), Duration::from_secs(5))
            .expect_err("HTTP 404 must fail fast without retrying");
        assert!(err.contains("404"), "unexpected error: {err}");
        assert_eq!(hits.load(Ordering::SeqCst), 6);

        let _ = srv.join();
    }
}
