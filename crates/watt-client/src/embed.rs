//! Typed `/v1/embeddings` client supporting text, image, multi-frame `video`,
//! Meta PE-Audio `audio`, and inline `RT-DETRv2` (`detect: true`) with retries.

use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use watt_rl_sdk::{Detection, QuantizedVec, WATT_EMBED_MODEL};

use crate::auth::WattConfig;

/// One multimodal item for `POST /v1/embeddings`.
#[derive(Debug, Clone)]
pub enum EmbedItem {
    Text(String),
    Image(String),
    Multimodal {
        text: String,
        image: String,
    },
    /// 1..=16 base64/data-URL/URL frames for native Qwen3-VL 3D M-RoPE video embeddings.
    Video(Vec<String>),
    /// WAV base64/data-URL/URL for Meta PE-Audio (`facebook/pe-a-frame-small`).
    Audio(String),
}

impl EmbedItem {
    fn to_json(&self) -> Value {
        match self {
            Self::Text(t) => json!(t),
            Self::Image(img) => json!({ "image": img }),
            Self::Multimodal { text, image } => json!({ "text": text, "image": image }),
            Self::Video(frames) => json!({ "video": frames }),
            Self::Audio(wav) => json!({ "audio": wav }),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EmbedRequest {
    pub model: String,
    pub inputs: Vec<EmbedItem>,
    pub dimensions: Option<usize>,
    pub instruction: Option<String>,
    pub detect: bool,
    pub detect_threshold: Option<f32>,
}

impl EmbedRequest {
    #[must_use]
    pub fn new(inputs: Vec<EmbedItem>) -> Self {
        Self {
            model: WATT_EMBED_MODEL.to_string(),
            inputs,
            dimensions: Some(128),
            instruction: None,
            detect: false,
            detect_threshold: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EmbedItemResult {
    pub embedding: Vec<f32>,
    pub quantized: QuantizedVec,
    pub detections: Vec<Detection>,
}

#[derive(Debug, Default)]
struct CircuitState {
    consecutive_failures: u32,
    open_until: Option<Instant>,
}

#[derive(Clone)]
pub struct WattEmbedClient {
    cfg: WattConfig,
    agent: ureq::Agent,
    embed_url: String,
    auth_header: String,
    cb_threshold: u32,
    cb_cooldown: Duration,
    bisect_bad_request: bool,
    circuit: Arc<Mutex<CircuitState>>,
}

impl WattEmbedClient {
    #[must_use]
    pub fn new(cfg: WattConfig) -> Self {
        let agent = cfg.agent();
        let embed_url = format!("{}/v1/embeddings", cfg.base_url);
        let auth_header = format!("Bearer {}", cfg.api_key);
        Self {
            cfg,
            agent,
            embed_url,
            auth_header,
            cb_threshold: 5,
            cb_cooldown: Duration::from_secs(30),
            bisect_bad_request: true,
            circuit: Arc::new(Mutex::new(CircuitState::default())),
        }
    }

    /// Configure the built-in circuit breaker (`failure_threshold == 0` disables it).
    #[must_use]
    pub fn with_circuit_breaker(mut self, failure_threshold: u32, cooldown: Duration) -> Self {
        self.cb_threshold = failure_threshold;
        self.cb_cooldown = cooldown;
        self
    }

    /// Enable or disable automatic `400`/`422` batch bisection in `embed_texts` (default `true`).
    #[must_use]
    pub const fn with_bisect_on_bad_request(mut self, enabled: bool) -> Self {
        self.bisect_bad_request = enabled;
        self
    }

    /// Returns `true` if the circuit breaker is currently open (failing fast).
    #[must_use]
    pub fn is_circuit_open(&self) -> bool {
        if self.cb_threshold == 0 {
            return false;
        }
        self.circuit
            .lock()
            .ok()
            .and_then(|g| g.open_until)
            .is_some_and(|until| Instant::now() < until)
    }

    #[inline]
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.cfg.base_url
    }

    /// Convenience auto-chunking text embedder (e.g. `chunk_size = 32`) with optional
    /// task-specific `instruction` prompt and automatic `400`/`422` batch bisection.
    pub fn embed_texts(
        &self,
        texts: &[&str],
        dimensions: Option<usize>,
        chunk_size: usize,
        instruction: Option<&str>,
    ) -> Result<Vec<EmbedItemResult>, String> {
        let step = chunk_size.max(1);
        let mut all = Vec::with_capacity(texts.len());
        let inst_owned = instruction.map(str::to_string);
        for chunk in texts.chunks(step) {
            self.embed_chunk_bisect(chunk, dimensions, inst_owned.as_deref(), &mut all)?;
        }
        Ok(all)
    }

    /// Resilient variant of [`Self::embed_texts`] that bisects `400`/`422` batches down to
    /// individual items and returns `None` for any single poisoned text instead of failing the batch.
    pub fn embed_texts_resilient(
        &self,
        texts: &[&str],
        dimensions: Option<usize>,
        chunk_size: usize,
        instruction: Option<&str>,
    ) -> Result<Vec<Option<EmbedItemResult>>, String> {
        let step = chunk_size.max(1);
        let mut all = Vec::with_capacity(texts.len());
        let inst_owned = instruction.map(str::to_string);
        for chunk in texts.chunks(step) {
            self.embed_chunk_bisect_lossy(chunk, dimensions, inst_owned.as_deref(), &mut all)?;
        }
        Ok(all)
    }

    fn embed_chunk_bisect(
        &self,
        chunk: &[&str],
        dimensions: Option<usize>,
        instruction: Option<&str>,
        out: &mut Vec<EmbedItemResult>,
    ) -> Result<(), String> {
        let items = chunk
            .iter()
            .map(|&t| EmbedItem::Text(t.to_string()))
            .collect();
        let mut req = EmbedRequest::new(items);
        req.dimensions = dimensions;
        req.instruction = instruction.map(str::to_string);
        match self.embed(&req) {
            Ok(res) => {
                out.extend(res);
                Ok(())
            }
            Err(err) if self.bisect_bad_request && chunk.len() > 1 && is_bad_request_err(&err) => {
                let mid = chunk.len() / 2;
                self.embed_chunk_bisect(&chunk[..mid], dimensions, instruction, out)?;
                self.embed_chunk_bisect(&chunk[mid..], dimensions, instruction, out)?;
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    fn embed_chunk_bisect_lossy(
        &self,
        chunk: &[&str],
        dimensions: Option<usize>,
        instruction: Option<&str>,
        out: &mut Vec<Option<EmbedItemResult>>,
    ) -> Result<(), String> {
        let items = chunk
            .iter()
            .map(|&t| EmbedItem::Text(t.to_string()))
            .collect();
        let mut req = EmbedRequest::new(items);
        req.dimensions = dimensions;
        req.instruction = instruction.map(str::to_string);
        match self.embed(&req) {
            Ok(res) => {
                out.extend(res.into_iter().map(Some));
                Ok(())
            }
            Err(err) if self.bisect_bad_request && is_bad_request_err(&err) => {
                if chunk.len() == 1 {
                    out.push(None);
                    return Ok(());
                }
                let mid = chunk.len() / 2;
                self.embed_chunk_bisect_lossy(&chunk[..mid], dimensions, instruction, out)?;
                self.embed_chunk_bisect_lossy(&chunk[mid..], dimensions, instruction, out)?;
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    fn record_cb_success(&self) {
        if let Ok(mut g) = self.circuit.lock() {
            g.consecutive_failures = 0;
            g.open_until = None;
        }
    }

    fn record_cb_failure(&self) {
        if self.cb_threshold == 0 {
            return;
        }
        if let Ok(mut g) = self.circuit.lock() {
            g.consecutive_failures = g.consecutive_failures.saturating_add(1);
            if g.consecutive_failures >= self.cb_threshold {
                g.open_until = Some(Instant::now() + self.cb_cooldown);
            }
        }
    }

    /// Execute `POST /v1/embeddings` with `Retry-After` / exponential backoff on transient
    /// `429/502/503/504` errors, and automatic `detect=true -> false` fallback if detection fails.
    pub fn embed(&self, req: &EmbedRequest) -> Result<Vec<EmbedItemResult>, String> {
        match self.embed_inner(req, req.detect) {
            Ok(ok) => Ok(ok),
            Err(err) if req.detect => {
                // Automatic fallback: retry without inline object detection so embeddings still succeed.
                self.embed_inner(req, false).map_err(|e2| {
                    format!("embed(detect=true) failed ({err}); fallback failed ({e2})")
                })
            }
            Err(err) => Err(err),
        }
    }

    fn embed_inner(
        &self,
        req: &EmbedRequest,
        detect: bool,
    ) -> Result<Vec<EmbedItemResult>, String> {
        if self.is_circuit_open() {
            return Err(
                "embed circuit breaker open (backing off after consecutive failures)".into(),
            );
        }
        let mut body = json!({
            "model": req.model,
            "input": req.inputs.iter().map(EmbedItem::to_json).collect::<Vec<_>>(),
        });
        if let Some(d) = req.dimensions {
            body["dimensions"] = json!(d);
        }
        if let Some(ref inst) = req.instruction {
            body["instruction"] = json!(inst);
        }
        if detect {
            body["detect"] = json!(true);
            if let Some(th) = req.detect_threshold {
                body["detect_threshold"] = json!(th);
            }
        }
        let mut attempt = 0usize;
        loop {
            let resp = self
                .agent
                .post(&self.embed_url)
                .set("Authorization", &self.auth_header)
                .send_json(&body);
            match resp {
                Ok(ok) => {
                    let parsed: EmbedApiResponse =
                        ok.into_json().map_err(|e| format!("parse json: {e}"))?;
                    self.record_cb_success();
                    return Ok(convert_response(parsed));
                }
                Err(ureq::Error::Status(code, r))
                    if matches!(code, 429 | 502 | 503 | 504) && attempt < self.cfg.max_retries =>
                {
                    let retry_after_ms = r
                        .header("Retry-After")
                        .and_then(|h| h.trim().parse::<u64>().ok())
                        .map(|s| s.clamp(1, 30) * 1000);
                    let _ = r.into_string();
                    attempt += 1;
                    let backoff = retry_after_ms.unwrap_or(250 * (1u64 << attempt));
                    std::thread::sleep(Duration::from_millis(backoff));
                }
                Err(ureq::Error::Status(code, r)) => {
                    let msg = r.into_string().unwrap_or_default();
                    if code >= 500 || code == 429 {
                        self.record_cb_failure();
                    }
                    return Err(format!("HTTP {code}: {msg}"));
                }
                Err(e) if attempt < self.cfg.max_retries => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(250 * (1u64 << attempt)));
                    let _ = e;
                }
                Err(e) => {
                    self.record_cb_failure();
                    return Err(format!("request failed: {e}"));
                }
            }
        }
    }
}

#[inline]
fn is_bad_request_err(err: &str) -> bool {
    err.starts_with("HTTP 400:") || err.starts_with("HTTP 422:")
}

#[derive(Deserialize)]
struct EmbedApiResponse {
    data: Vec<EmbedApiItem>,
}

#[derive(Deserialize)]
struct EmbedApiItem {
    embedding: Vec<f32>,
    #[serde(default)]
    detections: Vec<ApiDetection>,
}

#[derive(Deserialize)]
struct ApiDetection {
    #[serde(default)]
    class_id: u16,
    label: String,
    score: f32,
    bbox: [f32; 4],
}

fn convert_response(resp: EmbedApiResponse) -> Vec<EmbedItemResult> {
    let mut out = Vec::with_capacity(resp.data.len());
    for item in resp.data {
        let quantized = QuantizedVec::quantize(&item.embedding);
        let detections = item
            .detections
            .into_iter()
            .map(|d| Detection {
                class_id: d.class_id,
                label: d.label,
                score: d.score,
                bbox: d.bbox,
            })
            .collect();
        out.push(EmbedItemResult {
            embedding: item.embedding,
            quantized,
            detections,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn embed_texts_resilient_bisects_400_and_circuit_breaker_opens_on_500() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        // Mock server: returns 422 if any input equals "POISON", 500 if "CRASH", else 200.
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
                let v: Value = serde_json::from_slice(&req_bytes[he..]).unwrap();
                let inputs = v["input"].as_array().unwrap();
                if inputs.iter().any(|x| x.as_str() == Some("CRASH")) {
                    let _ = s.write_all(
                        b"HTTP/1.1 500 Internal Server Error\r\nConnection: close\r\nContent-Length: 4\r\n\r\nboom",
                    );
                } else if inputs.iter().any(|x| x.as_str() == Some("POISON")) {
                    let _ = s.write_all(
                        b"HTTP/1.1 422 Unprocessable Entity\r\nConnection: close\r\nContent-Length: 3\r\n\r\nbad",
                    );
                } else {
                    let data: Vec<Value> = inputs
                        .iter()
                        .map(|_| json!({ "embedding": [1.0, 0.0, 0.0, 0.0] }))
                        .collect();
                    let body = json!({ "data": data }).to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = s.write_all(resp.as_bytes());
                }
            }
        });

        let mut cfg = WattConfig::new(format!("http://{addr}"), "test-key");
        cfg.max_retries = 0;
        let client = WattEmbedClient::new(cfg).with_circuit_breaker(2, Duration::from_secs(60));

        // 1. 422 batch bisection: isolates "POISON" and succeeds on the 3 valid items!
        let res = client
            .embed_texts_resilient(&["ok1", "POISON", "ok2", "ok3"], Some(4), 4, None)
            .expect("resilient batch bisection");
        assert_eq!(res.len(), 4);
        assert!(res[0].is_some());
        assert!(res[1].is_none());
        assert!(res[2].is_some());
        assert!(res[3].is_some());
        assert!(
            !client.is_circuit_open(),
            "422 must not trip circuit breaker"
        );

        // 2. Two 500s open the circuit breaker -> 3rd call fails fast without hitting server!
        assert!(client.embed_texts(&["CRASH"], Some(4), 1, None).is_err());
        assert!(!client.is_circuit_open());
        assert!(client.embed_texts(&["CRASH"], Some(4), 1, None).is_err());
        assert!(client.is_circuit_open());
        let fast_err = client
            .embed_texts(&["ok"], Some(4), 1, None)
            .expect_err("circuit open");
        assert!(fast_err.contains("circuit breaker open"));

        drop(srv);
    }
}
