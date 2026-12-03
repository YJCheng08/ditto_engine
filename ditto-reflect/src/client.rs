//! Reflection HTTP client: OpenAI-compatible chat completions or Anthropic Messages (`ureq` synchronous transport).

use std::thread;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Language model completion abstraction for offline testing and custom backends.
pub trait LmClient {
    fn complete(&mut self, prompt: &str) -> ditto_core::Result<String>;
}

/// Wire protocol of the reflection endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LmApi {
    /// `POST {base_url}/chat/completions`, `Authorization: Bearer`.
    #[default]
    Openai,
    /// `POST {base_url}/messages`, `x-api-key` + `anthropic-version`.
    Anthropic,
}

/// Configuration for an OpenAI-compatible or Anthropic Messages endpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LmConfig {
    pub api: LmApi,
    pub model: String,
    pub base_url: String,
    pub api_key: Option<String>,
    pub api_key_env: Option<String>,
    pub system_prompt: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<usize>,
    pub timeout_secs: u64,
    pub max_retries: usize,
}

impl Default for LmConfig {
    fn default() -> Self {
        Self {
            api: LmApi::Openai,
            model: "default".to_string(),
            base_url: "http://127.0.0.1:8080/v1".to_string(),
            api_key: None,
            api_key_env: None,
            system_prompt: None,
            temperature: Some(0.6),
            max_tokens: None,
            timeout_secs: 300,
            max_retries: 2,
        }
    }
}

/// Returns true if `url` targets a loopback address (`127.*`, `localhost`, or `[::1]`).
pub fn is_loopback_url(url: &str) -> bool {
    let host = extract_host(url);
    host.eq_ignore_ascii_case("localhost") || host == "::1" || is_loopback_v4(host)
}

/// Returns true if `url` should skip HTTP proxies: loopback, RFC1918, or matched by `NO_PROXY`
/// (ureq 2 reads `HTTPS_PROXY` but ignores `NO_PROXY`).
pub fn should_bypass_proxy(url: &str) -> bool {
    let host = extract_host(url);
    let no_proxy = std::env::var("NO_PROXY").or_else(|_| std::env::var("no_proxy")).unwrap_or_default();
    host.eq_ignore_ascii_case("localhost")
        || host == "::1"
        || is_loopback_v4(host)
        || is_rfc1918_v4(host)
        || no_proxy_matches(&no_proxy, host)
}

/// curl-style `NO_PROXY` match: `*`, exact host, or domain suffix (`corp.com`, `.corp.com`, `*.corp.com`).
fn no_proxy_matches(no_proxy: &str, host: &str) -> bool {
    let host = host.to_ascii_lowercase();
    no_proxy.split(',').map(|e| e.trim().to_ascii_lowercase()).any(|e| {
        let domain = e.trim_start_matches('*').trim_start_matches('.');
        e == "*" || (!domain.is_empty() && (host == domain || host.ends_with(&format!(".{domain}"))))
    })
}

fn extract_host(url: &str) -> &str {
    let without_scheme = url
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(url);
    let authority = without_scheme.split('/').next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    }
}

fn parse_ipv4(host: &str) -> Option<[u8; 4]> {
    let mut parts = host.split('.');
    let a = parts.next()?.parse::<u8>().ok()?;
    let b = parts.next()?.parse::<u8>().ok()?;
    let c = parts.next()?.parse::<u8>().ok()?;
    let d = parts.next()?.parse::<u8>().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some([a, b, c, d])
}

fn is_loopback_v4(host: &str) -> bool {
    parse_ipv4(host).is_some_and(|[a, ..]| a == 127)
}

fn is_rfc1918_v4(host: &str) -> bool {
    parse_ipv4(host).is_some_and(|[a, b, ..]| {
        a == 10 || (a == 172 && (16..=31).contains(&b)) || (a == 192 && b == 168)
    })
}

/// Synchronous OpenAI-compatible chat-completions client.
pub struct OpenAiClient {
    config: LmConfig,
    agent: ureq::Agent,
}

impl OpenAiClient {
    pub fn new(config: LmConfig) -> Self {
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(config.timeout_secs.max(1)))
            .try_proxy_from_env(!should_bypass_proxy(&config.base_url))
            // ponytail: panics if the OS TLS stack is unusable; make `new` fallible if that ever happens in practice.
            .tls_connector(std::sync::Arc::new(native_tls::TlsConnector::new().expect("init OS TLS")))
            .build();
        Self { config, agent }
    }

    fn endpoint(&self) -> String {
        let base = self.config.base_url.trim_end_matches('/');
        let suffix = match self.config.api {
            LmApi::Openai => "/chat/completions",
            LmApi::Anthropic => "/messages",
        };
        if base.ends_with(suffix) {
            base.to_string()
        } else {
            format!("{base}{suffix}")
        }
    }

    fn resolve_api_key(&self) -> Option<String> {
        if let Some(k) = self.config.api_key.as_ref().filter(|s| !s.is_empty()) {
            return Some(k.clone());
        }
        if let Some(env_name) = self.config.api_key_env.as_ref().filter(|s| !s.is_empty())
            && let Ok(v) = std::env::var(env_name)
            && !v.is_empty()
        {
            return Some(v);
        }
        let vendor = match self.config.api {
            LmApi::Openai => "OPENAI_API_KEY",
            LmApi::Anthropic => "ANTHROPIC_API_KEY",
        };
        for name in ["DITTO_LM_API_KEY", "GEPA_LM_API_KEY", vendor] {
            if let Ok(v) = std::env::var(name)
                && !v.is_empty()
            {
                return Some(v);
            }
        }
        None
    }

    fn build_request_body(&self, prompt: &str) -> String {
        if self.config.api == LmApi::Anthropic {
            let mut payload = json!({
                "model": self.config.model,
                // Anthropic requires max_tokens; 8192 fits every current Claude model.
                "max_tokens": self.config.max_tokens.unwrap_or(8192),
                "messages": [{ "role": "user", "content": prompt }],
            });
            if let Some(sys) = self.config.system_prompt.as_ref().filter(|s| !s.is_empty()) {
                payload["system"] = json!(sys);
            }
            if let Some(temp) = self.config.temperature {
                payload["temperature"] = json!(temp);
            }
            return payload.to_string();
        }
        let mut messages = Vec::new();
        if let Some(sys) = self.config.system_prompt.as_ref().filter(|s| !s.is_empty()) {
            messages.push(json!({ "role": "system", "content": sys }));
        }
        messages.push(json!({ "role": "user", "content": prompt }));

        let mut payload = json!({
            "model": self.config.model,
            "messages": messages,
        });
        if let Some(temp) = self.config.temperature {
            payload["temperature"] = json!(temp);
        }
        if let Some(max_tokens) = self.config.max_tokens {
            payload["max_tokens"] = json!(max_tokens);
        }
        serde_json::to_string(&payload).expect("JSON serialization of chat request")
    }

    fn send_once(&self, endpoint: &str, api_key: Option<&str>, body: &str) -> Result<String, SendError> {
        let mut req = self.agent.post(endpoint).set("Content-Type", "application/json");
        let anthropic = self.config.api == LmApi::Anthropic;
        if anthropic {
            req = req.set("anthropic-version", "2023-06-01");
        }
        if let Some(key) = api_key {
            req = if anthropic {
                req.set("x-api-key", key)
            } else {
                req.set("Authorization", &format!("Bearer {key}"))
            };
        }
        match req.send_string(body) {
            Ok(resp) => {
                let text = resp.into_string().map_err(|e| SendError::Retryable(e.to_string()))?;
                if anthropic {
                    parse_anthropic_content(&text).map_err(SendError::Fatal)
                } else {
                    parse_completion_content(&text).map_err(SendError::Fatal)
                }
            }
            Err(ureq::Error::Status(code, resp)) => {
                let body_snippet = resp.into_string().unwrap_or_default();
                let msg = format!("LM endpoint HTTP {code}: {body_snippet}");
                if code == 429 || code >= 500 {
                    Err(SendError::Retryable(msg))
                } else {
                    Err(SendError::Fatal(msg))
                }
            }
            Err(ureq::Error::Transport(t)) => Err(SendError::Retryable(format!("LM transport error: {t}"))),
        }
    }
}

enum SendError {
    Retryable(String),
    Fatal(String),
}

impl LmClient for OpenAiClient {
    fn complete(&mut self, prompt: &str) -> ditto_core::Result<String> {
        let endpoint = self.endpoint();
        let api_key = self.resolve_api_key();
        let body = self.build_request_body(prompt);
        let mut last_err = String::new();

        for attempt in 0..=self.config.max_retries {
            match self.send_once(&endpoint, api_key.as_deref(), &body) {
                Ok(text) => return Ok(text),
                Err(SendError::Fatal(msg)) => return Err(msg.into()),
                Err(SendError::Retryable(msg)) => {
                    last_err = msg;
                    if attempt < self.config.max_retries {
                        thread::sleep(Duration::from_millis(200 * (attempt as u64 + 1)));
                    }
                }
            }
        }
        Err(last_err.into())
    }
}

fn parse_completion_content(raw_json: &str) -> Result<String, String> {
    let val: Value = serde_json::from_str(raw_json).map_err(|e| format!("invalid JSON from LM: {e}"))?;
    let content = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .ok_or_else(|| format!("missing choices[0].message.content in LM response: {raw_json}"))?;

    match content {
        Value::Null => Err("LM returned null content (reasoning may have exhausted max_tokens)".into()),
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut joined = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(|t| t.as_str()) {
                    joined.push_str(text);
                }
            }
            if joined.is_empty() {
                Err(format!("empty text parts in choices[0].message.content: {raw_json}"))
            } else {
                Ok(joined)
            }
        }
        other => Err(format!("unexpected content type in LM response: {other}")),
    }
}

/// Join the `text` blocks of an Anthropic Messages response (skips `thinking`/`tool_use`).
fn parse_anthropic_content(raw_json: &str) -> Result<String, String> {
    let val: Value = serde_json::from_str(raw_json).map_err(|e| format!("invalid JSON from LM: {e}"))?;
    let blocks = val
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing content[] in Anthropic response: {raw_json}"))?;
    let joined: String = blocks
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|b| b.get("text").and_then(Value::as_str))
        .collect();
    if joined.is_empty() {
        Err(format!("no text blocks in Anthropic response (max_tokens exhausted?): {raw_json}"))
    } else {
        Ok(joined)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_request_and_response() {
        let c = OpenAiClient::new(LmConfig {
            api: LmApi::Anthropic,
            base_url: "https://api.anthropic.com/v1/".into(),
            model: "claude-sonnet-4-5".into(),
            system_prompt: Some("sys".into()),
            ..Default::default()
        });
        assert_eq!(c.endpoint(), "https://api.anthropic.com/v1/messages");
        let body: Value = serde_json::from_str(&c.build_request_body("hi")).unwrap();
        assert_eq!(body["system"], "sys");
        assert_eq!(body["max_tokens"], 8192);
        assert_eq!(body["messages"][0]["content"], "hi");

        let raw = r#"{"content":[{"type":"thinking","thinking":"hmm"},{"type":"text","text":"a"},{"type":"text","text":"b"}]}"#;
        assert_eq!(parse_anthropic_content(raw).unwrap(), "ab");
        assert!(parse_anthropic_content(r#"{"content":[]}"#).is_err());

        let cfg: LmConfig = serde_json::from_str(r#"{"api":"anthropic"}"#).unwrap();
        assert_eq!(cfg.api, LmApi::Anthropic);
        assert_eq!(serde_json::from_str::<LmConfig>("{}").unwrap().api, LmApi::Openai);
    }

    #[test]
    fn no_proxy_matching() {
        let np = " *.corp.com, localhost,127.0.0.1";
        assert!(no_proxy_matches(np, "llm.corp.com"));
        assert!(no_proxy_matches(np, "corp.com"));
        assert!(!no_proxy_matches(np, "api.anthropic.com"));
        assert!(!no_proxy_matches(np, "notcorp.com"));
        assert!(no_proxy_matches(".example.org", "a.example.org"));
        assert!(no_proxy_matches("*", "anything"));
        assert!(!no_proxy_matches("", "anything"));
    }

    /// Live smoke: `DITTO_LIVE_BASE_URL=... DITTO_LIVE_MODEL=... DITTO_LM_API_KEY=... cargo test -p ditto-reflect live -- --ignored`
    #[test]
    #[ignore]
    fn live_anthropic_endpoint() {
        let env = |k: &str| std::env::var(k).unwrap_or_else(|_| panic!("set {k}"));
        let mut c = OpenAiClient::new(LmConfig {
            api: LmApi::Anthropic,
            base_url: env("DITTO_LIVE_BASE_URL"),
            model: env("DITTO_LIVE_MODEL"),
            max_tokens: Some(64),
            temperature: None, // Claude 4.6+/5 reject `temperature`
            ..Default::default()
        });
        let reply = c.complete("Reply with exactly: pong").unwrap();
        assert!(reply.to_lowercase().contains("pong"), "{reply}");
    }
}
