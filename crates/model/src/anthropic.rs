use std::collections::BTreeMap;
use std::fmt;

use async_stream::try_stream;
use async_trait::async_trait;
use futures_util::StreamExt;
use reqwest::Url;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    build_http_client, parse_base_url, read_error_body, redact_secret, validate_request,
    ModelError, ModelEvent, ModelProvider, ModelRequest, ModelResult, ModelStream, Role,
    SseDecoder, SseEvent, TokenUsage, ToolCall, MAX_SSE_EVENT_BYTES,
};

pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
pub const DEFAULT_MODEL: &str = "claude-sonnet-4-5";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Streaming Anthropic Messages API provider.
pub struct AnthropicProvider {
    client: reqwest::Client,
    endpoint: Url,
    model: String,
    api_key: Option<String>,
}

impl fmt::Debug for AnthropicProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicProvider")
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl AnthropicProvider {
    /// Reads ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, and ANTHROPIC_MODEL.
    pub fn from_env() -> ModelResult<Self> {
        let model = std::env::var("ANTHROPIC_MODEL")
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
            .or_else(|| std::env::var("ANTHROPIC_API_KEY").ok())
            .unwrap_or_default();
        let base_url = base_url
            .map(str::to_owned)
            .or_else(|| std::env::var("ANTHROPIC_BASE_URL").ok())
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
        if model.trim().is_empty() {
            return Err(ModelError::Configuration("model name is empty".into()));
        }
        let mut endpoint = parse_base_url(base_url.as_ref())?;
        let trimmed = endpoint.path().trim_end_matches('/');
        if trimmed.ends_with("/v1") {
            endpoint.set_path(&format!("{trimmed}/messages"));
        } else {
            endpoint.set_path(&format!("{trimmed}/v1/messages"));
        }
        let (client, api_key) = build_http_client(&endpoint, api_key, "ANTHROPIC_API_KEY")?;
        Ok(Self {
            client,
            endpoint,
            model,
            api_key,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    fn request_body(&self, request: &ModelRequest) -> ModelResult<Value> {
        build_request_body(request, self.model())
    }
}

#[async_trait]
impl ModelProvider for AnthropicProvider {
    async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
        validate_request(&request)?;
        let body = self.request_body(&request)?;
        let mut req = self
            .client
            .post(self.endpoint.clone())
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("content-type", "application/json");
        if let Some(key) = &self.api_key {
            req = req.header("x-api-key", key);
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
            let mut state = AnthropicStreamState::default();

            while let Some(chunk) = chunks.next().await {
                let chunk = chunk.map_err(|err| {
                    ModelError::Transport(redact_secret(err.to_string(), api_key.as_deref()))
                })?;
                for sse in decoder.push_events(&chunk)? {
                    for event in apply_sse_event(&sse, &mut state)? {
                        yield event;
                    }
                    if state.done {
                        break;
                    }
                }
                if state.done {
                    break;
                }
            }

            if !state.done {
                for sse in decoder.finish_events()? {
                    for event in apply_sse_event(&sse, &mut state)? {
                        yield event;
                    }
                    if state.done {
                        break;
                    }
                }
            }

            if !state.done {
                Err(ModelError::Protocol(
                    "stream ended before message_stop".into(),
                ))?;
            }
        };
        Ok(Box::pin(stream))
    }
}

fn build_request_body(request: &ModelRequest, default_model: &str) -> ModelResult<Value> {
    let mut system_parts = Vec::new();
    let mut merged: Vec<(&'static str, Vec<Value>)> = Vec::new();

    for message in &request.messages {
        match message.role {
            Role::System => {
                if let Some(text) = &message.content {
                    if !text.is_empty() {
                        system_parts.push(text.as_str());
                    }
                }
            }
            Role::User => {
                let text = message.content.as_deref().unwrap_or_default();
                push_role_blocks(
                    &mut merged,
                    "user",
                    vec![json!({"type": "text", "text": text})],
                );
            }
            Role::Assistant => {
                let mut blocks = Vec::new();
                if let Some(text) = &message.content {
                    if !text.is_empty() {
                        blocks.push(json!({"type": "text", "text": text}));
                    }
                }
                for call in &message.tool_calls {
                    let input = parse_tool_input(&call.arguments);
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": input,
                    }));
                }
                if blocks.is_empty() {
                    blocks.push(json!({"type": "text", "text": ""}));
                }
                push_role_blocks(&mut merged, "assistant", blocks);
            }
            Role::Tool => {
                let call_id = message.tool_call_id.as_deref().ok_or_else(|| {
                    ModelError::Protocol("tool message is missing tool_call_id".into())
                })?;
                let content = message.content.as_deref().unwrap_or_default();
                push_role_blocks(
                    &mut merged,
                    "user",
                    vec![json!({
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": content,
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

    let messages: Vec<Value> = merged
        .into_iter()
        .map(|(role, content)| json!({"role": role, "content": content}))
        .collect();

    let mut body = json!({
        "model": request.model.as_deref().unwrap_or(default_model),
        "messages": messages,
        "max_tokens": request.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
        "stream": true,
    });

    if !system_parts.is_empty() {
        body["system"] = json!(system_parts.join("\n\n"));
    }
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if !request.tools.is_empty() {
        body["tools"] = json!(request
            .tools
            .iter()
            .map(|tool| json!({
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }))
            .collect::<Vec<_>>());
    }
    Ok(body)
}

fn push_role_blocks(
    merged: &mut Vec<(&'static str, Vec<Value>)>,
    role: &'static str,
    blocks: Vec<Value>,
) {
    if let Some((last_role, last_blocks)) = merged.last_mut() {
        if *last_role == role {
            last_blocks.extend(blocks);
            return;
        }
    }
    merged.push((role, blocks));
}

fn parse_tool_input(arguments: &str) -> Value {
    if arguments.trim().is_empty() {
        return json!({});
    }
    match serde_json::from_str::<Value>(arguments) {
        Ok(Value::Object(map)) => Value::Object(map),
        _ => json!({"_raw": arguments}),
    }
}

#[derive(Default)]
struct AnthropicStreamState {
    tool_blocks: BTreeMap<u32, ActiveToolBlock>,
    input_tokens: u64,
    output_tokens: u64,
    saw_usage: bool,
    stop_reason: Option<String>,
    done: bool,
}

struct ActiveToolBlock {
    id: String,
    name: String,
    arguments: String,
    initial_input: Option<Value>,
}

impl ActiveToolBlock {
    fn finish(self) -> ModelResult<ToolCall> {
        let arguments = if !self.arguments.is_empty() {
            self.arguments
        } else if let Some(initial) = self.initial_input {
            serde_json::to_string(&initial).map_err(|err| ModelError::Protocol(err.to_string()))?
        } else {
            "{}".to_owned()
        };
        Ok(ToolCall {
            id: self.id,
            name: self.name,
            arguments,
        })
    }
}

fn apply_sse_event(
    sse: &SseEvent,
    state: &mut AnthropicStreamState,
) -> ModelResult<Vec<ModelEvent>> {
    // Avoid quoting arbitrary provider values on serde type errors.
    let parsed: AnthropicEvent = serde_json::from_str(&sse.data).map_err(|err| {
        ModelError::Protocol(format!(
            "invalid SSE JSON at line {} column {}",
            err.line(),
            err.column()
        ))
    })?;

    let event_type = parsed
        .kind
        .as_deref()
        .or(sse.event.as_deref())
        .unwrap_or_default();

    let mut events = Vec::new();
    match event_type {
        "message_start" => {
            if let Some(usage) = parsed.message.and_then(|msg| msg.usage) {
                state.input_tokens = usage
                    .input_tokens
                    .saturating_add(usage.cache_creation_input_tokens)
                    .saturating_add(usage.cache_read_input_tokens);
                if let Some(output) = usage.output_tokens {
                    state.output_tokens = output;
                }
                state.saw_usage = true;
            }
        }
        "content_block_start" => {
            let index = parsed.index.unwrap_or(0);
            if let Some(block) = parsed.content_block {
                match block.kind.as_str() {
                    "text" => {
                        if let Some(text) = block.text.filter(|s| !s.is_empty()) {
                            events.push(ModelEvent::TextDelta(text));
                        }
                    }
                    "thinking" => {
                        if let Some(thinking) = block.thinking.filter(|s| !s.is_empty()) {
                            events.push(ModelEvent::ReasoningDelta(thinking));
                        }
                    }
                    "tool_use" => {
                        let id = block.id.unwrap_or_default();
                        let name = block.name.unwrap_or_default();
                        if id.is_empty() || name.is_empty() {
                            return Err(ModelError::Protocol(
                                "streamed tool_use block is missing id or name".into(),
                            ));
                        }
                        let initial_input = block.input.filter(|value| value.is_object());
                        state.tool_blocks.insert(
                            index,
                            ActiveToolBlock {
                                id,
                                name,
                                arguments: String::new(),
                                initial_input,
                            },
                        );
                    }
                    _ => {}
                }
            }
        }
        "content_block_delta" => {
            let index = parsed.index.unwrap_or(0);
            if let Some(delta) = parsed.delta {
                match delta.kind.as_deref().unwrap_or_default() {
                    "text_delta" => {
                        if let Some(text) = delta.text.filter(|s| !s.is_empty()) {
                            events.push(ModelEvent::TextDelta(text));
                        }
                    }
                    "thinking_delta" => {
                        if let Some(thinking) = delta.thinking.filter(|s| !s.is_empty()) {
                            events.push(ModelEvent::ReasoningDelta(thinking));
                        }
                    }
                    "input_json_delta" => {
                        if let Some(partial) = delta.partial_json {
                            let block = state.tool_blocks.get_mut(&index).ok_or_else(|| {
                                ModelError::Protocol(
                                    "received input_json_delta without matching tool_use block"
                                        .into(),
                                )
                            })?;
                            block.arguments.push_str(&partial);
                            if block.arguments.len() > MAX_SSE_EVENT_BYTES {
                                return Err(ModelError::Protocol(
                                    "tool arguments exceed size limit".into(),
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        "content_block_stop" => {
            let index = parsed.index.unwrap_or(0);
            if let Some(block) = state.tool_blocks.remove(&index) {
                events.push(ModelEvent::ToolCall(block.finish()?));
            }
        }
        "message_delta" => {
            if let Some(delta) = parsed.delta {
                if delta.stop_reason.is_some() {
                    state.stop_reason = delta.stop_reason;
                }
            }
            if let Some(usage) = parsed.usage {
                if let Some(input) = usage.input_tokens {
                    state.input_tokens = input;
                }
                if let Some(output) = usage.output_tokens {
                    state.output_tokens = output;
                }
                state.saw_usage = true;
            }
        }
        "message_stop" => {
            for (_, block) in std::mem::take(&mut state.tool_blocks) {
                events.push(ModelEvent::ToolCall(block.finish()?));
            }
            let usage = state.saw_usage.then_some(TokenUsage {
                prompt_tokens: state.input_tokens,
                completion_tokens: state.output_tokens,
                total_tokens: state.input_tokens.saturating_add(state.output_tokens),
            });
            events.push(ModelEvent::Completed {
                finish_reason: state.stop_reason.take(),
                usage,
            });
            state.done = true;
        }
        "error" => {
            let raw = parsed
                .error
                .map(|value| value.to_string())
                .unwrap_or_default();
            let message = if ModelError::looks_like_context_limit(&raw) {
                "context length exceeded"
            } else {
                "provider returned an SSE error"
            };
            return Err(ModelError::Protocol(message.into()));
        }
        "ping" => {}
        _ => {}
    }

    Ok(events)
}

#[derive(Deserialize)]
struct AnthropicEvent {
    #[serde(rename = "type")]
    kind: Option<String>,
    index: Option<u32>,
    message: Option<MessageStartPayload>,
    content_block: Option<ContentBlockPayload>,
    delta: Option<DeltaPayload>,
    usage: Option<MessageDeltaUsage>,
    error: Option<Value>,
}

#[derive(Deserialize)]
struct MessageStartPayload {
    usage: Option<MessageStartUsage>,
}

#[derive(Deserialize)]
struct MessageStartUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    cache_creation_input_tokens: u64,
    #[serde(default)]
    cache_read_input_tokens: u64,
    output_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct MessageDeltaUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
}

#[derive(Deserialize)]
struct ContentBlockPayload {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
    thinking: Option<String>,
    id: Option<String>,
    name: Option<String>,
    input: Option<Value>,
}

#[derive(Deserialize)]
struct DeltaPayload {
    #[serde(rename = "type")]
    kind: Option<String>,
    text: Option<String>,
    thinking: Option<String>,
    partial_json: Option<String>,
    stop_reason: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Message, ToolDefinition};
    use futures_util::TryStreamExt;

    #[test]
    fn request_serialization_extracts_system_merges_tool_results_and_maps_tools() {
        let request = ModelRequest {
            model: None,
            messages: vec![
                Message::system("Be concise."),
                Message::system("Use tools carefully."),
                Message::user("Read a and b"),
                Message {
                    role: Role::Assistant,
                    content: Some("Checking both.".into()),
                    tool_calls: vec![
                        ToolCall {
                            id: "toolu_1".into(),
                            name: "read_text".into(),
                            arguments: r#"{"path":"a.txt"}"#.into(),
                        },
                        ToolCall {
                            id: "toolu_2".into(),
                            name: "read_text".into(),
                            arguments: r#"{"path":"b.txt"}"#.into(),
                        },
                    ],
                    tool_call_id: None,
                },
                Message::tool_result("toolu_1", "alpha"),
                Message::tool_result("toolu_2", "beta"),
            ],
            tools: vec![ToolDefinition {
                name: "read_text".into(),
                description: "Read a file".into(),
                parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            }],
            temperature: Some(0.25),
            max_tokens: None,
        };

        let body = build_request_body(&request, DEFAULT_MODEL).unwrap();
        assert_eq!(body["model"], DEFAULT_MODEL);
        assert_eq!(body["stream"], true);
        assert_eq!(body["max_tokens"], DEFAULT_MAX_TOKENS);
        assert_eq!(body["temperature"], 0.25);
        assert_eq!(body["system"], "Be concise.\n\nUse tools carefully.");
        assert_eq!(body["messages"].as_array().unwrap().len(), 3);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"][0]["text"], "Read a and b");

        assert_eq!(body["messages"][1]["role"], "assistant");
        let assistant_blocks = body["messages"][1]["content"].as_array().unwrap();
        assert_eq!(assistant_blocks.len(), 3);
        assert_eq!(assistant_blocks[0]["type"], "text");
        assert_eq!(assistant_blocks[1]["type"], "tool_use");
        assert_eq!(assistant_blocks[1]["id"], "toolu_1");
        assert_eq!(assistant_blocks[1]["input"]["path"], "a.txt");
        assert_eq!(assistant_blocks[2]["id"], "toolu_2");

        // Adjacent tool_result messages are merged into a single user message.
        assert_eq!(body["messages"][2]["role"], "user");
        let tool_blocks = body["messages"][2]["content"].as_array().unwrap();
        assert_eq!(tool_blocks.len(), 2);
        assert_eq!(tool_blocks[0]["type"], "tool_result");
        assert_eq!(tool_blocks[0]["tool_use_id"], "toolu_1");
        assert_eq!(tool_blocks[0]["content"], "alpha");
        assert_eq!(tool_blocks[1]["tool_use_id"], "toolu_2");
        assert_eq!(tool_blocks[1]["content"], "beta");

        assert_eq!(body["tools"][0]["name"], "read_text");
        assert_eq!(body["tools"][0]["description"], "Read a file");
        assert_eq!(body["tools"][0]["input_schema"]["type"], "object");
    }

    #[test]
    fn sse_decoding_handles_thinking_text_multichunk_tool_call_and_usage() {
        let payload = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":12,\"output_tokens\":1}}}\n\n",
            "event: ping\n",
            "data: {\"type\":\"ping\"}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"plan\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Checking \"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"now\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_9\",\"name\":\"read_text\",\"input\":{}}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"path\\\":\"}}\n\n",
            "event: content_block_delta\n",
            "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"a.txt\\\"}\"}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
            "event: message_delta\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":30}}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );

        let mut decoder = SseDecoder::default();
        let mut state = AnthropicStreamState::default();
        let mut out = Vec::new();
        for sse in decoder.push_events(payload.as_bytes()).unwrap() {
            out.extend(apply_sse_event(&sse, &mut state).unwrap());
        }
        assert!(state.done);
        assert_eq!(
            out,
            vec![
                ModelEvent::ReasoningDelta("plan".into()),
                ModelEvent::TextDelta("Checking ".into()),
                ModelEvent::TextDelta("now".into()),
                ModelEvent::ToolCall(ToolCall {
                    id: "toolu_9".into(),
                    name: "read_text".into(),
                    arguments: r#"{"path":"a.txt"}"#.into(),
                }),
                ModelEvent::Completed {
                    finish_reason: Some("tool_use".into()),
                    usage: Some(TokenUsage {
                        prompt_tokens: 12,
                        completion_tokens: 30,
                        total_tokens: 42,
                    }),
                },
            ]
        );
    }

    #[test]
    fn sse_error_events_classify_context_limits_without_leaking_body() {
        let mut state = AnthropicStreamState::default();
        let err = apply_sse_event(
            &SseEvent {
                event: Some("error".into()),
                data: r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: private-secret"}}"#.into(),
            },
            &mut state,
        )
        .unwrap_err();
        assert!(err.is_context_limit());
        assert!(!err.to_string().contains("private-secret"));

        let err = apply_sse_event(
            &SseEvent {
                event: Some("error".into()),
                data: r#"{"type":"error","error":{"type":"overloaded_error","message":"secret-token"}}"#.into(),
            },
            &mut state,
        )
        .unwrap_err();
        assert!(!err.is_context_limit());
        assert!(!err.to_string().contains("secret-token"));
        assert!(matches!(err, ModelError::Protocol(_)));
    }

    #[test]
    fn provider_configuration_redacts_key_and_enforces_loopback_rule() {
        let provider =
            AnthropicProvider::new("anthropic-secret-key", DEFAULT_BASE_URL, DEFAULT_MODEL)
                .unwrap();
        let debug = format!("{provider:?}");
        assert!(!debug.contains("anthropic-secret-key"));
        assert!(debug.contains("[REDACTED]"));
        assert_eq!(provider.endpoint.path(), "/v1/messages");

        let v1_provider =
            AnthropicProvider::new("anthropic-secret-key", "https://api.anthropic.com/v1", "m")
                .unwrap();
        assert_eq!(v1_provider.endpoint.path(), "/v1/messages");

        let local = AnthropicProvider::new("", "http://127.0.0.1:18080", "m").unwrap();
        assert!(local.api_key.is_none());

        let err = AnthropicProvider::new("", "https://api.anthropic.com", "m").unwrap_err();
        assert_eq!(err.code(), "model_configuration");
        assert!(err.to_string().contains("ANTHROPIC_API_KEY"));
    }

    #[tokio::test]
    async fn anthropic_provider_streams_over_http_with_expected_headers() {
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
            assert!(headers.starts_with("POST /v1/messages "));
            assert!(headers
                .lines()
                .any(|line| line.eq_ignore_ascii_case("x-api-key: test-anthropic-key")));
            assert!(headers
                .lines()
                .any(|line| line.eq_ignore_ascii_case("anthropic-version: 2023-06-01")));

            let body: Value =
                serde_json::from_slice(&raw[header_end..header_end + content_length]).unwrap();
            assert_eq!(body["model"], "claude-sonnet-4-5");
            assert_eq!(body["stream"], true);
            assert_eq!(body["max_tokens"], 256);

            let sse = concat!(
                "event: message_start\n",
                "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"output_tokens\":1}}}\n\n",
                "event: content_block_start\n",
                "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "event: content_block_delta\n",
                "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
                "event: content_block_stop\n",
                "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                "event: message_delta\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":7}}\n\n",
                "event: message_stop\n",
                "data: {\"type\":\"message_stop\"}\n\n",
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let provider = AnthropicProvider::new(
            "test-anthropic-key",
            format!("http://{address}"),
            DEFAULT_MODEL,
        )
        .unwrap();
        let request = ModelRequest {
            model: None,
            messages: vec![Message::user("hi")],
            tools: Vec::new(),
            temperature: None,
            max_tokens: Some(256),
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
                ModelEvent::TextDelta("hello".into()),
                ModelEvent::Completed {
                    finish_reason: Some("end_turn".into()),
                    usage: Some(TokenUsage {
                        prompt_tokens: 5,
                        completion_tokens: 7,
                        total_tokens: 12,
                    }),
                },
            ]
        );
        server.await.unwrap();
    }

    #[test]
    fn zero_arg_tool_call_and_malformed_sse_redaction() {
        let payload = concat!(
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_0\",\"name\":\"ping\",\"input\":{}}}\n\n",
            "event: content_block_stop\n",
            "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
            "event: message_stop\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        let mut decoder = SseDecoder::default();
        let mut state = AnthropicStreamState::default();
        let mut out = Vec::new();
        for sse in decoder.push_events(payload.as_bytes()).unwrap() {
            out.extend(apply_sse_event(&sse, &mut state).unwrap());
        }
        assert_eq!(
            out[0],
            ModelEvent::ToolCall(ToolCall {
                id: "toolu_0".into(),
                name: "ping".into(),
                arguments: "{}".into(),
            })
        );

        let err = apply_sse_event(
            &SseEvent {
                event: None,
                data: r#"{"index":"distinctive-dummy-credential"}"#.into(),
            },
            &mut AnthropicStreamState::default(),
        )
        .unwrap_err();
        assert!(!err.to_string().contains("distinctive-dummy-credential"));
        assert!(err.to_string().contains("invalid SSE JSON"));
    }

    #[tokio::test]
    async fn anthropic_http_error_redacts_secret_and_truncated_stream_errors() {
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
                    let body = r#"{"type":"error","error":{"message":"bad key secret-anth-123"}}"#;
                    let response = format!(
                        "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    socket.write_all(response.as_bytes()).await.unwrap();
                } else {
                    let sse = "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"partial\"}}\n\n";
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    socket.write_all(response.as_bytes()).await.unwrap();
                }
            }
        });

        let provider = AnthropicProvider::new(
            "secret-anth-123",
            format!("http://{address}"),
            DEFAULT_MODEL,
        )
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
        assert_eq!(err.status_code(), Some(401));
        assert!(!err.to_string().contains("secret-anth-123"));

        let err = provider
            .stream(req)
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(matches!(err, ModelError::Protocol(_)));
        assert!(err.to_string().contains("message_stop"));
        server.await.unwrap();
    }
}
