//! Minimal OpenAI-compatible `/v1/chat/completions` helper for Watt Mission Control.
//!
//! Replaces per-repo `watt_llm.rs` boilerplate (e.g. Clip RL's judge/labeler calls).
//! Note: Uses synchronous `ureq`; wrap calls in `tokio::task::spawn_blocking` inside
//! async Tokio servers.

use serde::{Deserialize, Serialize};

use crate::auth::WattConfig;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: content.into(),
        }
    }

    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
        }
    }
}

#[derive(Debug, Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
}

#[derive(Debug, Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Clone)]
pub struct WattLlmClient {
    agent: ureq::Agent,
    chat_url: String,
    auth_header: String,
}

impl WattLlmClient {
    #[must_use]
    pub fn new(cfg: WattConfig) -> Self {
        let agent = cfg.agent();
        let chat_url = format!("{}/v1/chat/completions", cfg.base_url);
        let auth_header = format!("Bearer {}", cfg.api_key);
        Self {
            agent,
            chat_url,
            auth_header,
        }
    }

    /// Send a chat completion request to `POST /v1/chat/completions` and return the assistant reply.
    pub fn chat(
        &self,
        model: &str,
        messages: &[ChatMessage],
        max_tokens: Option<u32>,
        temperature: Option<f32>,
    ) -> Result<String, String> {
        self.chat_with_thinking(model, messages, max_tokens, temperature, None)
    }

    /// Send a chat completion request with explicit Qwen3.5 `chat_template_kwargs.enable_thinking`.
    pub fn chat_with_thinking(
        &self,
        model: &str,
        messages: &[ChatMessage],
        max_tokens: Option<u32>,
        temperature: Option<f32>,
        enable_thinking: Option<bool>,
    ) -> Result<String, String> {
        let req = ChatRequest {
            model,
            messages,
            max_tokens,
            temperature,
            chat_template_kwargs: enable_thinking
                .map(|b| ChatTemplateKwargs { enable_thinking: b }),
        };
        let resp = self
            .agent
            .post(&self.chat_url)
            .set("Authorization", &self.auth_header)
            .set("Content-Type", "application/json")
            .send_json(req)
            .map_err(|e| format!("watt llm chat failed: {e}"))?;
        let parsed: ChatResponse = resp
            .into_json()
            .map_err(|e| format!("watt llm json decode failed: {e}"))?;
        parsed
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .ok_or_else(|| "watt llm returned empty choices".to_string())
    }

    /// Convenience single-turn helper (`system` + `user` prompt) for deterministic judge/decision calls.
    pub fn decide(
        &self,
        model: &str,
        system: &str,
        user: &str,
        max_tokens: u32,
    ) -> Result<String, String> {
        let msgs = [ChatMessage::system(system), ChatMessage::user(user)];
        self.chat(model, &msgs, Some(max_tokens), Some(0.0))
    }
}
