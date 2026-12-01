//! Typed `/v1/embeddings` client supporting text, image, multi-frame `video`,
//! Meta PE-Audio `audio`, and inline `RT-DETRv2` (`detect: true`) with retries.

use serde_json::{json, Value};
use std::time::Duration;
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

#[derive(Clone)]
pub struct WattEmbedClient {
    cfg: WattConfig,
    agent: ureq::Agent,
}

impl WattEmbedClient {
    #[must_use]
    pub fn new(cfg: WattConfig) -> Self {
        let agent = cfg.agent();
        Self { cfg, agent }
    }

    #[inline]
    #[must_use]
    pub fn base_url(&self) -> &str {
        &self.cfg.base_url
    }

    /// Convenience auto-chunking text embedder (e.g. `chunk_size = 32`).
    pub fn embed_texts(
        &self,
        texts: &[&str],
        dimensions: Option<usize>,
        chunk_size: usize,
    ) -> Result<Vec<EmbedItemResult>, String> {
        let step = chunk_size.max(1);
        let mut all = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(step) {
            let items = chunk
                .iter()
                .map(|&t| EmbedItem::Text(t.to_string()))
                .collect();
            let mut req = EmbedRequest::new(items);
            req.dimensions = dimensions;
            all.extend(self.embed(&req)?);
        }
        Ok(all)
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
        let url = format!("{}/v1/embeddings", self.cfg.base_url);
        let mut attempt = 0usize;
        loop {
            let resp = self
                .agent
                .post(&url)
                .set("Authorization", &format!("Bearer {}", self.cfg.api_key))
                .send_json(&body);
            match resp {
                Ok(ok) => {
                    let v: Value = ok.into_json().map_err(|e| format!("parse json: {e}"))?;
                    return parse_response(&v);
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
                    return Err(format!("HTTP {code}: {msg}"));
                }
                Err(e) if attempt < self.cfg.max_retries => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(250 * (1u64 << attempt)));
                    let _ = e;
                }
                Err(e) => return Err(format!("request failed: {e}")),
            }
        }
    }
}

fn parse_response(v: &Value) -> Result<Vec<EmbedItemResult>, String> {
    let arr = v
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing `data` array in /v1/embeddings response".to_string())?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let emb: Vec<f32> = item
            .get("embedding")
            .and_then(Value::as_array)
            .ok_or_else(|| "missing `embedding` array".to_string())?
            .iter()
            .map(|x| x.as_f64().unwrap_or(0.0) as f32)
            .collect();
        let quantized = QuantizedVec::quantize(&emb);
        let detections = item
            .get("detections")
            .and_then(Value::as_array)
            .map(|ds| {
                ds.iter()
                    .filter_map(|d| {
                        let label = d.get("label")?.as_str()?.to_string();
                        let score = d.get("score")?.as_f64()? as f32;
                        let bb = d.get("bbox")?.as_array()?;
                        if bb.len() != 4 {
                            return None;
                        }
                        let class_id =
                            d.get("class_id").and_then(Value::as_u64).unwrap_or(0) as u16;
                        Some(Detection {
                            class_id,
                            label,
                            score,
                            bbox: [
                                bb[0].as_f64()? as f32,
                                bb[1].as_f64()? as f32,
                                bb[2].as_f64()? as f32,
                                bb[3].as_f64()? as f32,
                            ],
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.push(EmbedItemResult {
            embedding: emb,
            quantized,
            detections,
        });
    }
    Ok(out)
}
