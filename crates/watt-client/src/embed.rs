//! Shared multimodal embedding client (`POST /v1/embeddings` via `qwen3-vl-embedding-2b`)
//! producing L2-normalized unit `i8` vectors (`scale = 1/127`) for `#[watt(text)]` fields.

use std::time::Duration;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::auth::{format_ureq_error, WattConfig};
use crate::dataset::is_transient_status;

/// Default served multimodal embedding model (`POST /v1/embeddings`).
pub const EMBED_MODEL: &str = "qwen3-vl-embedding-2b";

const TEXT_BATCH: usize = 32;
const IMAGE_BATCH: usize = 8;
const RETRY_MS: &[u64] = &[250, 750, 1500];

/// Reusable HTTP client for Watt's `POST /v1/embeddings` endpoint (text and image).
#[derive(Debug, Clone)]
pub struct WattEmbedClient {
    agent: ureq::Agent,
    url: String,
    auth_header: String,
    model: String,
}

impl WattEmbedClient {
    #[must_use]
    pub fn new(cfg: &WattConfig) -> Self {
        Self {
            agent: cfg.agent(),
            url: format!("{}/v1/embeddings", cfg.base_url),
            auth_header: format!("Bearer {}", cfg.api_key),
            model: EMBED_MODEL.to_string(),
        }
    }

    pub fn from_env(service_name: Option<&str>) -> Result<Self, String> {
        let cfg = match service_name {
            Some(s) => WattConfig::from_env(Some(s))?,
            None => {
                WattConfig::from_env(None).or_else(|_| WattConfig::from_env(Some("watt-rl")))?
            }
        };
        Ok(Self::new(&cfg))
    }

    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Embed text items via `POST /v1/embeddings` (`dimensions: dim`) and L2-normalize to `i8`.
    pub fn embed_text(&self, texts: &[&str], dim: usize) -> Result<Vec<Vec<i8>>, String> {
        self.embed_chunks(texts, dim, TEXT_BATCH, |&t| Ok(json!(t)))
    }

    /// Embed raw image bytes (JPEG/PNG/WebP/GIF) via `POST /v1/embeddings` (`dimensions: dim`)
    /// and L2-normalize to `i8`.
    pub fn embed_image(&self, images: &[&[u8]], dim: usize) -> Result<Vec<Vec<i8>>, String> {
        for (i, img) in images.iter().enumerate() {
            if img.is_empty() {
                return Err(format!("image input at index {i} is empty"));
            }
        }
        self.embed_chunks(images, dim, IMAGE_BATCH, |&bytes| {
            let mime = image_mime(bytes);
            let b64 = encode_base64(bytes);
            Ok(json!({ "image": format!("data:{mime};base64,{b64}") }))
        })
    }

    fn embed_chunks<T>(
        &self,
        items: &[T],
        dim: usize,
        batch_size: usize,
        encode: impl Fn(&T) -> Result<Value, String>,
    ) -> Result<Vec<Vec<i8>>, String> {
        if dim == 0 {
            return Err("embedding dim must be > 0".into());
        }
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(items.len());
        for chunk in items.chunks(batch_size.max(1)) {
            let input: Vec<Value> = chunk.iter().map(&encode).collect::<Result<_, _>>()?;
            let body = json!({
                "model": self.model,
                "input": input,
                "dimensions": dim,
            });
            let resp = self.post_embeddings(&body)?;
            out.extend(decode_embeddings(resp, chunk.len(), dim)?);
        }
        Ok(out)
    }

    fn post_embeddings(&self, body: &Value) -> Result<EmbedResponse, String> {
        let payload = body.to_string();
        for wait_ms in RETRY_MS
            .iter()
            .copied()
            .map(Some)
            .chain(std::iter::once(None))
        {
            let resp = self
                .agent
                .post(&self.url)
                .set("Authorization", &self.auth_header)
                .set("Content-Type", "application/json")
                .send_string(&payload);
            match resp {
                Ok(ok) => {
                    return ok
                        .into_json()
                        .map_err(|e| format!("POST /v1/embeddings: decode json: {e}"));
                }
                Err(ureq::Error::Status(code, r))
                    if is_transient_status(code) && wait_ms.is_some() =>
                {
                    let retry_ms = r
                        .header("Retry-After")
                        .and_then(|h| h.trim().parse::<u64>().ok())
                        .map(|s| s.clamp(1, 30) * 1000)
                        .unwrap_or_else(|| wait_ms.unwrap());
                    let _ = r.into_string();
                    std::thread::sleep(Duration::from_millis(retry_ms));
                }
                Err(ureq::Error::Transport(_)) if wait_ms.is_some() => {
                    std::thread::sleep(Duration::from_millis(wait_ms.unwrap()));
                }
                Err(err) => return Err(format_ureq_error("POST /v1/embeddings", err)),
            }
        }
        unreachable!()
    }
}

/// Embed texts with `qwen3-vl-embedding-2b` using environment config (`WATT_API_KEY` /
/// `WATT_BASE_URL` / `~/.config/watt/api.key` or `watt-rl.key`), L2-normalized to `i8`.
pub fn embed_text(texts: &[&str], dim: usize) -> Result<Vec<Vec<i8>>, String> {
    if dim == 0 {
        return Err("embedding dim must be > 0".into());
    }
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    WattEmbedClient::from_env(None)?.embed_text(texts, dim)
}

/// Embed raw image bytes with `qwen3-vl-embedding-2b` using environment config (`WATT_API_KEY` /
/// `WATT_BASE_URL` / `~/.config/watt/api.key` or `watt-rl.key`), L2-normalized to `i8`.
pub fn embed_image(images: &[&[u8]], dim: usize) -> Result<Vec<Vec<i8>>, String> {
    if dim == 0 {
        return Err("embedding dim must be > 0".into());
    }
    if images.is_empty() {
        return Ok(Vec::new());
    }
    WattEmbedClient::from_env(None)?.embed_image(images, dim)
}

/// L2-normalize `v` to unit length and quantize each element as `round(x * 127)` clamped to
/// `[-127, 127]` (matching `#[watt(text)]` scale `1/127`). Zero vectors map to zeros.
#[must_use]
pub fn quantize_unit_i8(v: &[f32]) -> Vec<i8> {
    let norm = v
        .iter()
        .map(|&x| {
            let f = f64::from(x);
            f * f
        })
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return vec![0i8; v.len()];
    }
    let inv = 127.0 / norm;
    v.iter()
        .map(|&x| (f64::from(x) * inv).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

#[derive(Deserialize)]
struct EmbedResponse {
    data: Vec<EmbedItem>,
}

#[derive(Deserialize)]
struct EmbedItem {
    #[serde(default)]
    index: Option<usize>,
    embedding: Vec<f32>,
}

fn decode_embeddings(
    resp: EmbedResponse,
    expected: usize,
    dim: usize,
) -> Result<Vec<Vec<i8>>, String> {
    if resp.data.len() != expected {
        return Err(format!(
            "POST /v1/embeddings: expected {expected} embedding(s), got {}",
            resp.data.len()
        ));
    }
    let mut items: Vec<(usize, Vec<f32>)> = resp
        .data
        .into_iter()
        .enumerate()
        .map(|(pos, item)| (item.index.unwrap_or(pos), item.embedding))
        .collect();
    items.sort_by_key(|(idx, _)| *idx);
    let mut out = Vec::with_capacity(expected);
    for (slot, (idx, emb)) in items.into_iter().enumerate() {
        if idx != slot {
            return Err(format!(
                "POST /v1/embeddings: missing embedding index {slot} (got {idx})"
            ));
        }
        if emb.len() < dim {
            return Err(format!(
                "POST /v1/embeddings: embedding[{slot}] width {} < requested {dim}",
                emb.len()
            ));
        }
        let slice = &emb[..dim];
        if slice.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "POST /v1/embeddings: embedding[{slot}] contains non-finite value"
            ));
        }
        out.push(quantize_unit_i8(slice));
    }
    Ok(out)
}

fn image_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        "image/gif"
    } else {
        "image/jpeg"
    }
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    type SeenBody = Arc<Mutex<Vec<Value>>>;

    fn start_embed_mock(
        handler: impl Fn(usize, &Value) -> (u16, Vec<(&'static str, &'static str)>, String)
            + Send
            + Sync
            + 'static,
    ) -> (String, SeenBody, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen: SeenBody = Arc::default();
        let seen_bg = Arc::clone(&seen);
        let handle = std::thread::spawn(move || {
            let mut call = 0usize;
            while let Ok((mut stream, _)) = listener.accept() {
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let hdr_end = loop {
                    match stream.read(&mut buf) {
                        Ok(0) | Err(_) => break None,
                        Ok(n) => {
                            raw.extend_from_slice(&buf[..n]);
                            if let Some(p) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                break Some(p + 4);
                            }
                        }
                    }
                };
                let Some(hdr_end) = hdr_end else { continue };
                let hdr = String::from_utf8_lossy(&raw[..hdr_end]);
                if hdr.starts_with("GET /__stop") {
                    let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
                    break;
                }
                let cl: usize = hdr
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                while raw.len() < hdr_end + cl {
                    let Ok(n) = stream.read(&mut buf) else { break };
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&buf[..n]);
                }
                let body: Value = serde_json::from_slice(&raw[hdr_end..hdr_end + cl]).unwrap();
                seen_bg.lock().unwrap().push(body.clone());
                let (status, extra_hdrs, resp_body) = handler(call, &body);
                call += 1;
                let mut resp = format!(
                    "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
                    resp_body.len()
                );
                for (k, v) in extra_hdrs {
                    resp.push_str(&format!("{k}: {v}\r\n"));
                }
                resp.push_str("\r\n");
                resp.push_str(&resp_body);
                let _ = stream.write_all(resp.as_bytes());
            }
        });
        (base, seen, handle)
    }

    fn stop_mock(base: &str, handle: std::thread::JoinHandle<()>) {
        let _ = ureq::get(&format!("{base}/__stop")).call();
        let _ = handle.join();
    }

    #[test]
    fn base64_and_quantize_unit_i8_match_contract() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");

        assert_eq!(image_mime(b"\x89PNG\r\n\x1a\nxxxx"), "image/png");
        assert_eq!(image_mime(b"\xff\xd8\xff\xe0xxxx"), "image/jpeg");
        assert_eq!(image_mime(b"RIFF\x00\x00\x00\x00WEBP"), "image/webp");
        assert_eq!(image_mime(b"GIF89a..."), "image/gif");

        // [3.0, 4.0] -> unit [0.6, 0.8] -> round([76.2, 101.6]) = [76, 102].
        assert_eq!(quantize_unit_i8(&[3.0, 4.0]), vec![76, 102]);
        assert_eq!(quantize_unit_i8(&[-1.0, 0.0]), vec![-127, 0]);
        assert_eq!(quantize_unit_i8(&[0.0, 0.0, 0.0]), vec![0, 0, 0]);
    }

    #[test]
    fn embed_text_chunks_retries_and_normalizes_to_i8() {
        let (base, seen, handle) = start_embed_mock(|call, body| {
            if call == 0 {
                return (
                    429,
                    vec![("Retry-After", "1")],
                    r#"{"error":"busy"}"#.into(),
                );
            }
            let inputs = body["input"].as_array().unwrap();
            // Return reversed indices + extra Matryoshka dims to verify sorting & truncation.
            let data: Vec<Value> = inputs
                .iter()
                .enumerate()
                .rev()
                .map(|(i, _)| {
                    json!({
                        "index": i,
                        "embedding": [3.0, 4.0, 999.0]
                    })
                })
                .collect();
            (200, vec![], json!({ "data": data }).to_string())
        });

        let client = WattEmbedClient::new(&WattConfig::new(&base, "test-key"));
        let inputs: Vec<String> = (0..35).map(|i| format!("row-{i}")).collect();
        let refs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let vecs = client.embed_text(&refs, 2).unwrap();
        stop_mock(&base, handle);

        assert_eq!(vecs.len(), 35);
        assert!(vecs.iter().all(|v| v == &[76, 102]));
        let reqs = seen.lock().unwrap();
        // Call 0 (429 retry) + Call 1 (32 items) + Call 2 (3 items) = 3 HTTP requests.
        assert_eq!(reqs.len(), 3);
        assert_eq!(reqs[1]["model"], EMBED_MODEL);
        assert_eq!(reqs[1]["dimensions"], 2);
        assert_eq!(reqs[1]["input"].as_array().unwrap().len(), 32);
        assert_eq!(reqs[2]["input"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn embed_image_sends_data_urls_and_validates_inputs() {
        let (base, seen, handle) = start_embed_mock(|_, body| {
            let inputs = body["input"].as_array().unwrap();
            let data: Vec<Value> = (0..inputs.len())
                .map(|i| json!({ "index": i, "embedding": [0.0, -5.0, 0.0] }))
                .collect();
            (200, vec![], json!({ "data": data }).to_string())
        });

        let client = WattEmbedClient::new(&WattConfig::new(&base, "test-key"));
        let png = b"\x89PNG\r\n\x1a\npng-payload";
        let jpg = b"\xff\xd8\xff\xe0jpg-payload";
        let vecs = client
            .embed_image(&[png.as_slice(), jpg.as_slice()], 3)
            .unwrap();
        stop_mock(&base, handle);

        assert_eq!(vecs, vec![vec![0, -127, 0], vec![0, -127, 0]]);
        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0]["model"], EMBED_MODEL);
        assert_eq!(reqs[0]["dimensions"], 3);
        let inp = reqs[0]["input"].as_array().unwrap();
        assert!(inp[0]["image"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));
        assert!(inp[1]["image"]
            .as_str()
            .unwrap()
            .starts_with("data:image/jpeg;base64,"));

        // Validation guards.
        assert!(client.embed_text(&["a"], 0).is_err());
        assert!(client.embed_image(&[b"".as_slice()], 4).is_err());
        assert_eq!(embed_text(&[], 128).unwrap(), Vec::<Vec<i8>>::new());
        assert_eq!(embed_image(&[], 128).unwrap(), Vec::<Vec<i8>>::new());
    }
}
