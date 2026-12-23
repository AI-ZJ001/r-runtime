use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::Url;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::{
    build_http_client, parse_base_url, read_error_body, redact_secret, validate_request,
    ModelError, ModelEvent, ModelProvider, ModelRequest, ModelResult, ModelStream, Role,
    SseDecoder, TokenUsage, ToolCall,
};

pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";
pub const DEFAULT_MODEL: &str = "gemini-2.5-flash";

static NEXT_TOOL_CALL_ID: AtomicU64 = AtomicU64::new(1);

/// Streaming Google Gemini GenerateContent SSE API provider.
pub struct GeminiProvider {
    client: reqwest::Client,
    base_url: Url,
    model: String,
    api_key: Option<String>,
}

impl fmt::Debug for GeminiProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiProvider")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl GeminiProvider {
    /// Reads GEMINI_API_KEY, GEMINI_BASE_URL, and GEMINI_MODEL.
    pub fn from_env() -> ModelResult<Self> {
        let model = std::env::var("GEMINI_MODEL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_MODEL.to_owned());
        Self::from_env_with_overrides(model, None, None)
    }

    /// Use the resolved model and read only omitted connection settings from the environment.
    /// An explicit empty key suppresses environment credentials for loopback endpoints.
    pub fn from_env_with_overrides(
        model: impl Into<String>,
        base_url: Option<&str>,
        api_key: Option<&str>,
    ) -> ModelResult<Self> {
        let api_key = api_key
            .map(str::to_owned)
            .or_else(|| std::env::var("GEMINI_API_KEY").ok())
            .unwrap_or_default();
        let base_url = base_url
            .map(str::to_owned)
            .or_else(|| std::env::var("GEMINI_BASE_URL").ok())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());
        Self::new(api_key, base_url, model)
    }

    pub fn new(
        api_key: impl Into<String>,
        base_url: impl AsRef<str>,
        model: impl Into<String>,
    ) -> ModelResult<Self> {
        let api_key = api_key.into();
        let model = model.into();
        validate_gemini_model(&model).map_err(ModelError::Configuration)?;
        let base_url = parse_base_url(base_url.as_ref())?;
        let (client, api_key) = build_http_client(&base_url, api_key, "GEMINI_API_KEY")?;
        Ok(Self {
            client,
            base_url,
            model,
            api_key,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    fn endpoint_for(&self, model: &str) -> ModelResult<Url> {
        let model = validate_gemini_model(model).map_err(ModelError::Protocol)?;
        let mut endpoint = self.base_url.clone();
        let trimmed = endpoint.path().trim_end_matches('/');
        if trimmed.ends_with("/v1beta") {
            endpoint.set_path(&format!("{trimmed}/models/{model}:streamGenerateContent"));
        } else {
            endpoint.set_path(&format!(
                "{trimmed}/v1beta/models/{model}:streamGenerateContent"
            ));
        }
        endpoint.set_query(Some("alt=sse"));
        Ok(endpoint)
    }

    fn request_body(&self, request: &ModelRequest) -> ModelResult<Value> {
        build_request_body(request)
    }
}

#[async_trait]
impl ModelProvider for GeminiProvider {
    async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
        validate_request(&request)?;
        let model = request.model.as_deref().unwrap_or(self.model());
        let endpoint = self.endpoint_for(model)?;
        let body = self.request_body(&request)?;

        let mut req = self
            .client
            .post(endpoint)
            .header("content-type", "application/json");
        if let Some(key) = &self.api_key {
            req = req.header("x-goog-api-key", key);
        }
        let response = req.json(&body).send().await.map_err(|err| {
            ModelError::Transport(redact_secret(err.to_string(), self.api_key.as_deref()))
        })?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let message = redact_secret(read_error_body(response).await, self.api_key.as_deref());
            return Err(ModelError::Http { status, message });
        }

        let mut chunks = response.bytes_stream();
        let api_key = self.api_key.clone();
        let stream = try_stream! {
            let mut decoder = SseDecoder::default();
            let mut finish_reason = None;
            let mut usage = None;
            let mut saw_chunk = false;

            while let Some(chunk) = chunks.next().await {
                let chunk = chunk.map_err(|err| {
                    ModelError::Transport(redact_secret(err.to_string(), api_key.as_deref()))
                })?;
                for data in decoder.push(&chunk)? {
                    if data == "[DONE]" {
                        break;
                    }
                    saw_chunk = true;
                    for event in apply_gemini_chunk(&data, &mut finish_reason, &mut usage)? {
                        yield event;
                    }
                }
            }

            for data in decoder.finish()? {
                if data == "[DONE]" {
                    break;
                }
                saw_chunk = true;
                for event in apply_gemini_chunk(&data, &mut finish_reason, &mut usage)? {
                    yield event;
                }
            }

            if !saw_chunk {
                Err(ModelError::Protocol(
                    "stream ended without any SSE events".into(),
                ))?;
            }
            yield ModelEvent::Completed {
                finish_reason,
                usage,
            };
        };
        Ok(Box::pin(stream))
    }
}

fn validate_gemini_model(model: &str) -> Result<&str, String> {
    let model = model.strip_prefix("models/").unwrap_or(model);
    if model.trim().is_empty() {
        return Err("model name is empty".into());
    }
    if model.contains("..")
        || model.chars().any(|ch| {
            matches!(ch, '/' | '\\' | '?' | '#' | '&' | '%' | ':')
                || ch.is_whitespace()
                || ch.is_control()
        })
    {
        return Err("invalid Gemini model name".into());
    }
    Ok(model)
}

fn build_request_body(request: &ModelRequest) -> ModelResult<Value> {
    let mut system_parts = Vec::new();
    let mut merged: Vec<(&'static str, Vec<Value>)> = Vec::new();
    let mut call_names: HashMap<&str, &str> = HashMap::new();

    for message in &request.messages {
        match message.role {
            Role::System => {
                if let Some(text) = &message.content {
                    if !text.is_empty() {
                        system_parts.push(json!({"text": text}));
                    }
                }
            }
            Role::User => {
                let text = message.content.as_deref().unwrap_or_default();
                push_role_parts(&mut merged, "user", vec![json!({"text": text})]);
            }
            Role::Assistant => {
                let mut parts = Vec::new();
                if let Some(text) = &message.content {
                    if !text.is_empty() {
                        parts.push(json!({"text": text}));
                    }
                }
                for call in &message.tool_calls {
                    call_names.insert(call.id.as_str(), call.name.as_str());
                    let args = parse_function_args(&call.arguments);
                    parts.push(json!({
                        "functionCall": {
                            "name": call.name,
                            "args": args,
                        }
                    }));
                }
                if parts.is_empty() {
                    parts.push(json!({"text": ""}));
                }
                push_role_parts(&mut merged, "model", parts);
            }
            Role::Tool => {
                let call_id = message.tool_call_id.as_deref().ok_or_else(|| {
                    ModelError::Protocol("tool message is missing tool_call_id".into())
                })?;
                let name = call_names.get(call_id).copied().unwrap_or(call_id);
                let response = parse_function_response(message.content.as_deref().unwrap_or(""));
                push_role_parts(
                    &mut merged,
                    "user",
                    vec![json!({
                        "functionResponse": {
                            "name": name,
                            "response": response,
                        }
                    })],
                );
            }
        }
    }

    if merged.is_empty() {
        return Err(ModelError::Protocol(
            "at least one non-system message is required".into(),
        ));
    }

    let contents: Vec<Value> = merged
        .into_iter()
        .map(|(role, parts)| json!({"role": role, "parts": parts}))
        .collect();

    let mut body = json!({
        "contents": contents,
    });

    if !system_parts.is_empty() {
        body["systemInstruction"] = json!({"parts": system_parts});
    }

    if !request.tools.is_empty() {
        let declarations: Vec<Value> = request
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                })
            })
            .collect();
        body["tools"] = json!([{"functionDeclarations": declarations}]);
    }

    let mut generation_config = Map::new();
    if let Some(temperature) = request.temperature {
        generation_config.insert("temperature".into(), json!(temperature));
    }
    if let Some(max_tokens) = request.max_tokens {
        generation_config.insert("maxOutputTokens".into(), json!(max_tokens));
    }
    if !generation_config.is_empty() {
        body["generationConfig"] = Value::Object(generation_config);
    }

    Ok(body)
}

fn push_role_parts(
    merged: &mut Vec<(&'static str, Vec<Value>)>,
    role: &'static str,
    parts: Vec<Value>,
) {
    if let Some((last_role, last_parts)) = merged.last_mut() {
        if *last_role == role {
            last_parts.extend(parts);
            return;
        }
    }
    merged.push((role, parts));
}

fn parse_function_args(arguments: &str) -> Value {
    if arguments.trim().is_empty() {
        return json!({});
    }
    match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(map)) => Value::Object(map),
        _ => json!({"_raw": arguments}),
    }
}

fn parse_function_response(content: &str) -> Value {
    match serde_json::from_str::<Value>(content) {
        Ok(Value::Object(map)) => Value::Object(map),
        _ => json!({"result": content}),
    }
}

fn next_generated_call_id() -> String {
    let id = NEXT_TOOL_CALL_ID.fetch_add(1, Ordering::Relaxed);
    format!("gemini_call_{id}")
}

fn apply_gemini_chunk(
    data: &str,
    finish_reason: &mut Option<String>,
    usage: &mut Option<TokenUsage>,
) -> ModelResult<Vec<ModelEvent>> {
    // Avoid quoting arbitrary provider values on serde type errors.
    let parsed: GenerateContentChunk = serde_json::from_str(data).map_err(|err| {
        ModelError::Protocol(format!(
            "invalid SSE JSON at line {} column {}",
            err.line(),
            err.column()
        ))
    })?;

    if let Some(error) = parsed.error {
        let message = if ModelError::looks_like_context_limit(&error.to_string()) {
            "context length exceeded"
        } else {
            "provider returned an SSE error"
        };
        return Err(ModelError::Protocol(message.into()));
    }

    if let Some(meta) = parsed.usage_metadata {
        let total_tokens = meta.total_token_count.unwrap_or_else(|| {
            meta.prompt_token_count
                .saturating_add(meta.candidates_token_count)
        });
        *usage = Some(TokenUsage {
            prompt_tokens: meta.prompt_token_count,
            completion_tokens: meta.candidates_token_count,
            total_tokens,
        });
    }

    let mut events = Vec::new();
    if let Some(candidate) = parsed.candidates.into_iter().next() {
        if let Some(content) = candidate.content {
            for part in content.parts {
                if let Some(function_call) = part.function_call {
                    if function_call.name.trim().is_empty() {
                        return Err(ModelError::Protocol(
                            "streamed functionCall is missing name".into(),
                        ));
                    }
                    let id = function_call
                        .id
                        .filter(|value| !value.trim().is_empty())
                        .unwrap_or_else(next_generated_call_id);
                    let args_value = function_call.args.unwrap_or_else(|| json!({}));
                    let arguments = serde_json::to_string(&args_value)
                        .map_err(|err| ModelError::Protocol(err.to_string()))?;
                    events.push(ModelEvent::ToolCall(ToolCall {
                        id,
                        name: function_call.name,
                        arguments,
                    }));
                } else if let Some(text) = part.text.filter(|s| !s.is_empty()) {
                    if part.thought.unwrap_or(false) {
                        events.push(ModelEvent::ReasoningDelta(text));
                    } else {
                        events.push(ModelEvent::TextDelta(text));
                    }
                }
            }
        }
        if candidate.finish_reason.is_some() {
            *finish_reason = candidate.finish_reason;
        }
    }
    Ok(events)
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenerateContentChunk {
    error: Option<Value>,
    #[serde(default)]
    candidates: Vec<Candidate>,
    usage_metadata: Option<UsageMetadata>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Candidate {
    content: Option<CandidateContent>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct CandidateContent {
    #[serde(default)]
    parts: Vec<CandidatePart>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CandidatePart {
    text: Option<String>,
    thought: Option<bool>,
    function_call: Option<FunctionCallPart>,
}

#[derive(Deserialize)]
struct FunctionCallPart {
    id: Option<String>,
    name: String,
    args: Option<Value>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct UsageMetadata {
    #[serde(default)]
    prompt_token_count: u64,
    #[serde(default)]
    candidates_token_count: u64,
    total_token_count: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Message, ToolDefinition};
    use futures_util::TryStreamExt;

    #[test]
    fn request_serialization_maps_system_tools_function_calls_and_responses() {
        let request = ModelRequest {
            model: None,
            messages: vec![
                Message::system("Follow instructions."),
                Message::user("Check files"),
                Message {
                    role: Role::Assistant,
                    content: Some("Calling tools.".into()),
                    tool_calls: vec![
                        ToolCall {
                            id: "call_1".into(),
                            name: "read_text".into(),
                            arguments: r#"{"path":"a.txt"}"#.into(),
                        },
                        ToolCall {
                            id: "call_2".into(),
                            name: "list_dir".into(),
                            arguments: r#"{"dir":"."}"#.into(),
                        },
                    ],
                    tool_call_id: None,
                },
                Message::tool_result("call_1", "plain file text"),
                Message::tool_result("call_2", r#"{"files":["a.txt"]}"#),
            ],
            tools: vec![ToolDefinition {
                name: "read_text".into(),
                description: "Read a file".into(),
                parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            }],
            temperature: Some(0.5),
            max_tokens: Some(512),
        };

        let body = build_request_body(&request).unwrap();
        assert_eq!(
            body["systemInstruction"]["parts"][0]["text"],
            "Follow instructions."
        );
        assert_eq!(body["generationConfig"]["temperature"], 0.5);
        assert_eq!(body["generationConfig"]["maxOutputTokens"], 512);
        assert_eq!(
            body["tools"][0]["functionDeclarations"][0]["name"],
            "read_text"
        );
        assert_eq!(body["contents"].as_array().unwrap().len(), 3);
        assert_eq!(body["contents"][0]["role"], "user");
        assert_eq!(body["contents"][1]["role"], "model");
        let model_parts = body["contents"][1]["parts"].as_array().unwrap();
        assert_eq!(model_parts.len(), 3);
        assert_eq!(model_parts[0]["text"], "Calling tools.");
        assert_eq!(model_parts[1]["functionCall"]["name"], "read_text");
        assert_eq!(model_parts[1]["functionCall"]["args"]["path"], "a.txt");
        assert_eq!(model_parts[2]["functionCall"]["name"], "list_dir");

        assert_eq!(body["contents"][2]["role"], "user");
        let response_parts = body["contents"][2]["parts"].as_array().unwrap();
        assert_eq!(response_parts.len(), 2);
        assert_eq!(response_parts[0]["functionResponse"]["name"], "read_text");
        assert_eq!(
            response_parts[0]["functionResponse"]["response"]["result"],
            "plain file text"
        );
        assert_eq!(response_parts[1]["functionResponse"]["name"], "list_dir");
        assert_eq!(
            response_parts[1]["functionResponse"]["response"]["files"][0],
            "a.txt"
        );
    }

    #[test]
    fn sse_decoding_handles_thought_text_function_calls_and_usage() {
        let chunks = [
            r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"thinking...","thought":true}]}}]}"#,
            r#"{"candidates":[{"content":{"role":"model","parts":[{"text":"Answer: "}]}}]}"#,
            r#"{"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"read_text","args":{"path":"a.txt"}}},{"functionCall":{"id":"explicit_2","name":"list_dir","args":{}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":20,"totalTokenCount":30}}"#,
        ];

        let mut finish_reason = None;
        let mut usage = None;
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(apply_gemini_chunk(chunk, &mut finish_reason, &mut usage).unwrap());
        }

        assert_eq!(events.len(), 4);
        assert_eq!(events[0], ModelEvent::ReasoningDelta("thinking...".into()));
        assert_eq!(events[1], ModelEvent::TextDelta("Answer: ".into()));
        match &events[2] {
            ModelEvent::ToolCall(call) => {
                assert!(call.id.starts_with("gemini_call_"));
                assert_eq!(call.name, "read_text");
                assert_eq!(call.arguments, r#"{"path":"a.txt"}"#);
            }
            other => panic!("expected tool call, got {other:?}"),
        }
        assert_eq!(
            events[3],
            ModelEvent::ToolCall(ToolCall {
                id: "explicit_2".into(),
                name: "list_dir".into(),
                arguments: "{}".into(),
            })
        );
        assert_eq!(finish_reason.as_deref(), Some("STOP"));
        assert_eq!(
            usage,
            Some(TokenUsage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
            })
        );
    }

    #[test]
    fn sse_error_events_classify_context_limits_without_leaking_body() {
        let mut finish_reason = None;
        let mut usage = None;
        let err = apply_gemini_chunk(
            r#"{"error":{"code":400,"message":"The input token count exceeds the maximum number of tokens allowed: secret-value"}}"#,
            &mut finish_reason,
            &mut usage,
        )
        .unwrap_err();
        assert!(err.is_context_limit());
        assert!(!err.to_string().contains("secret-value"));
    }

    #[test]
    fn provider_configuration_keeps_key_out_of_url_and_redacts_debug() {
        let provider =
            GeminiProvider::new("gemini-secret-key", DEFAULT_BASE_URL, DEFAULT_MODEL).unwrap();
        let debug = format!("{provider:?}");
        assert!(!debug.contains("gemini-secret-key"));
        assert!(debug.contains("[REDACTED]"));

        let endpoint = provider.endpoint_for(DEFAULT_MODEL).unwrap();
        assert_eq!(
            endpoint.path(),
            "/v1beta/models/gemini-2.5-flash:streamGenerateContent"
        );
        assert_eq!(endpoint.query(), Some("alt=sse"));
        assert!(!endpoint.as_str().contains("gemini-secret-key"));

        let local = GeminiProvider::new("", "http://127.0.0.1:18080", "gemini-2.5-flash").unwrap();
        assert!(local.api_key.is_none());

        let err = GeminiProvider::new("", DEFAULT_BASE_URL, "gemini-2.5-flash").unwrap_err();
        assert_eq!(err.code(), "model_configuration");
        assert!(err.to_string().contains("GEMINI_API_KEY"));
    }

    #[tokio::test]
    async fn gemini_provider_streams_over_http_with_header_auth_and_no_query_key() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut raw = Vec::new();
            let mut buf = [0; 4096];
            let (header_end, content_length) = loop {
                let n = socket.read(&mut buf).await.unwrap();
                assert_ne!(n, 0);
                raw.extend_from_slice(&buf[..n]);
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&raw[..pos]);
                    let len = headers
                        .lines()
                        .find_map(|line| {
                            let (k, v) = line.split_once(':')?;
                            k.eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    break (pos + 4, len);
                }
            };
            while raw.len() < header_end + content_length {
                let n = socket.read(&mut buf).await.unwrap();
                assert_ne!(n, 0);
                raw.extend_from_slice(&buf[..n]);
            }
            let headers = String::from_utf8_lossy(&raw[..header_end]);
            assert!(headers.starts_with(
                "POST /v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse "
            ));
            assert!(!headers.lines().next().unwrap().contains("test-gemini-key"));
            assert!(headers
                .lines()
                .any(|line| line.eq_ignore_ascii_case("x-goog-api-key: test-gemini-key")));

            let body: Value =
                serde_json::from_slice(&raw[header_end..header_end + content_length]).unwrap();
            assert_eq!(body["contents"][0]["role"], "user");
            assert_eq!(body["contents"][0]["parts"][0]["text"], "hi");

            let sse = concat!(
                "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"hello \"}]}}]}\n\n",
                "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"world\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":4,\"candidatesTokenCount\":6,\"totalTokenCount\":10}}\n\n",
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let provider = GeminiProvider::new(
            "test-gemini-key",
            format!("http://{address}"),
            DEFAULT_MODEL,
        )
        .unwrap();
        let request = ModelRequest {
            model: None,
            messages: vec![Message::user("hi")],
            tools: Vec::new(),
            temperature: None,
            max_tokens: None,
        };
        let events = provider
            .stream(request)
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(
            events,
            vec![
                ModelEvent::TextDelta("hello ".into()),
                ModelEvent::TextDelta("world".into()),
                ModelEvent::Completed {
                    finish_reason: Some("STOP".into()),
                    usage: Some(TokenUsage {
                        prompt_tokens: 4,
                        completion_tokens: 6,
                        total_tokens: 10,
                    }),
                },
            ]
        );
        server.await.unwrap();
    }

    #[test]
    fn malformed_sse_and_endpoint_paths_are_handled_safely() {
        let err = apply_gemini_chunk(
            r#"{"candidates":"distinctive-dummy-credential"}"#,
            &mut None,
            &mut None,
        )
        .unwrap_err();
        assert!(!err.to_string().contains("distinctive-dummy-credential"));
        assert!(err.to_string().contains("invalid SSE JSON"));

        let provider =
            GeminiProvider::new("k", "https://generativelanguage.googleapis.com/v1beta", "m")
                .unwrap();
        assert_eq!(
            provider
                .endpoint_for("models/gemini-2.5-pro")
                .unwrap()
                .path(),
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent"
        );
        assert!(provider.endpoint_for("../evil").is_err());
    }

    #[tokio::test]
    async fn gemini_http_error_redacts_secret_and_empty_stream_errors() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for idx in 0..2 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut buf = [0; 4096];
                let _ = socket.read(&mut buf).await.unwrap();
                if idx == 0 {
                    let body = r#"{"error":{"code":403,"message":"denied secret-gem-456"}}"#;
                    let response = format!(
                        "HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    socket.write_all(response.as_bytes()).await.unwrap();
                } else {
                    let response = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    socket.write_all(response.as_bytes()).await.unwrap();
                }
            }
        });

        let provider =
            GeminiProvider::new("secret-gem-456", format!("http://{address}"), DEFAULT_MODEL)
                .unwrap();
        let req = ModelRequest {
            model: None,
            messages: vec![Message::user("hi")],
            tools: Vec::new(),
            temperature: None,
            max_tokens: None,
        };
        let err = provider.stream(req.clone()).await.err().unwrap();
        assert_eq!(err.code(), "model_http");
        assert_eq!(err.status_code(), Some(403));
        assert!(!err.to_string().contains("secret-gem-456"));

        let err = provider
            .stream(req)
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(matches!(err, ModelError::Protocol(_)));
        assert!(err.to_string().contains("without any SSE events"));
        server.await.unwrap();
    }
}
