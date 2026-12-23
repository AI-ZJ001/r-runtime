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

pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";
pub const DEFAULT_MODEL: &str = "gpt-4.1-mini";

/// Streaming OpenAI Responses API (`POST /v1/responses`) provider.
pub struct OpenAiResponsesProvider {
    client: reqwest::Client,
    endpoint: Url,
    model: String,
    api_key: Option<String>,
}

impl fmt::Debug for OpenAiResponsesProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiResponsesProvider")
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl OpenAiResponsesProvider {
    /// Reads `OPENAI_API_KEY`, `OPENAI_BASE_URL` (default `https://api.openai.com/v1`),
    /// and `OPENAI_MODEL` (default `gpt-4.1-mini`).
    pub fn from_env() -> ModelResult<Self> {
        let model = std::env::var("OPENAI_MODEL")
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
            .or_else(|| std::env::var("OPENAI_API_KEY").ok())
            .unwrap_or_default();
        let base_url = base_url
            .map(str::to_owned)
            .or_else(|| std::env::var("OPENAI_BASE_URL").ok())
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
            endpoint.set_path(&format!("{trimmed}/responses"));
        } else {
            endpoint.set_path(&format!("{trimmed}/v1/responses"));
        }
        let (client, api_key) = build_http_client(&endpoint, api_key, "OPENAI_API_KEY")?;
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
impl ModelProvider for OpenAiResponsesProvider {
    async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
        validate_request(&request)?;
        let body = self.request_body(&request)?;
        let mut req = self
            .client
            .post(self.endpoint.clone())
            .header("content-type", "application/json");
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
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
            let mut state = ResponsesStreamState::default();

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
                    "stream ended before response.completed".into(),
                ))?;
            }
        };
        Ok(Box::pin(stream))
    }
}

fn build_request_body(request: &ModelRequest, default_model: &str) -> ModelResult<Value> {
    let mut system_parts = Vec::new();
    let mut input = Vec::new();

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
                input.push(json!({
                    "role": "user",
                    "content": text,
                }));
            }
            Role::Assistant => {
                if let Some(text) = &message.content {
                    if !text.is_empty() || message.tool_calls.is_empty() {
                        input.push(json!({
                            "role": "assistant",
                            "content": text,
                        }));
                    }
                }
                for call in &message.tool_calls {
                    input.push(json!({
                        "type": "function_call",
                        "call_id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }));
                }
            }
            Role::Tool => {
                let call_id = message.tool_call_id.as_deref().ok_or_else(|| {
                    ModelError::Protocol("tool message is missing tool_call_id".into())
                })?;
                let output = message.content.as_deref().unwrap_or_default();
                input.push(json!({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                }));
            }
        }
    }

    if input.is_empty() {
        return Err(ModelError::Protocol(
            "at least one non-system message is required".into(),
        ));
    }

    let mut body = json!({
        "model": request.model.as_deref().unwrap_or(default_model),
        "input": input,
        "stream": true,
    });

    if !system_parts.is_empty() {
        body["instructions"] = json!(system_parts.join("\n\n"));
    }
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(max_tokens) = request.max_tokens {
        body["max_output_tokens"] = json!(max_tokens);
    }
    if !request.tools.is_empty() {
        body["tools"] = json!(request
            .tools
            .iter()
            .map(|tool| json!({
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }))
            .collect::<Vec<_>>());
    }

    Ok(body)
}

#[derive(Default)]
struct ResponsesStreamState {
    function_calls: Vec<TrackedFunctionCall>,
    done: bool,
}

struct TrackedFunctionCall {
    item_id: Option<String>,
    output_index: Option<u32>,
    call_id: String,
    name: String,
    arguments: String,
    emitted: bool,
}

impl TrackedFunctionCall {
    fn emit(&mut self, final_arguments: Option<String>) -> ModelResult<Option<ModelEvent>> {
        if self.emitted {
            return Ok(None);
        }
        if let Some(args) = final_arguments {
            if args.len() > MAX_SSE_EVENT_BYTES {
                return Err(ModelError::Protocol(
                    "tool arguments exceed size limit".into(),
                ));
            }
            if !args.is_empty() {
                self.arguments = args;
            }
        }
        if self.call_id.trim().is_empty() || self.name.trim().is_empty() {
            return Err(ModelError::Protocol(
                "streamed function_call is missing call_id or name".into(),
            ));
        }
        let arguments = if self.arguments.is_empty() {
            "{}".to_owned()
        } else {
            self.arguments.clone()
        };
        self.emitted = true;
        Ok(Some(ModelEvent::ToolCall(ToolCall {
            id: self.call_id.clone(),
            name: self.name.clone(),
            arguments,
        })))
    }
}

impl ResponsesStreamState {
    fn find_call_mut(
        &mut self,
        item_id: Option<&str>,
        output_index: Option<u32>,
        call_id: Option<&str>,
    ) -> Option<&mut TrackedFunctionCall> {
        let item_id = item_id.filter(|s| !s.is_empty());
        if let Some(id) = item_id {
            if let Some(pos) = self
                .function_calls
                .iter()
                .position(|call| call.item_id.as_deref() == Some(id))
            {
                return Some(&mut self.function_calls[pos]);
            }
        }
        if let Some(cid) = call_id.filter(|s| !s.is_empty()) {
            if let Some(pos) = self
                .function_calls
                .iter()
                .position(|call| call.call_id == cid)
            {
                return Some(&mut self.function_calls[pos]);
            }
        }
        if let Some(idx) = output_index {
            if let Some(pos) = self.function_calls.iter().position(|call| {
                call.output_index == Some(idx)
                    && match (call.item_id.as_deref(), item_id) {
                        (Some(existing), Some(incoming)) => existing == incoming,
                        _ => true,
                    }
            }) {
                return Some(&mut self.function_calls[pos]);
            }
        }
        None
    }
}

fn apply_sse_event(
    sse: &SseEvent,
    state: &mut ResponsesStreamState,
) -> ModelResult<Vec<ModelEvent>> {
    if sse.data == "[DONE]" {
        return Ok(Vec::new());
    }

    // Avoid quoting arbitrary provider values on serde type errors.
    let parsed: ResponsesEvent = serde_json::from_str(&sse.data).map_err(|err| {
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
        "response.output_text.delta" => {
            if let Some(text) = extract_string_field(parsed.delta, "delta")? {
                if !text.is_empty() {
                    events.push(ModelEvent::TextDelta(text));
                }
            }
        }
        "response.reasoning_summary_text.delta" => {
            if let Some(text) = extract_string_field(parsed.delta, "delta")? {
                if !text.is_empty() {
                    events.push(ModelEvent::ReasoningDelta(text));
                }
            }
        }
        "response.output_item.added" => {
            if let Some(item) = parsed.item {
                if item.kind == "function_call" {
                    let initial_args =
                        extract_string_field(item.arguments, "arguments")?.unwrap_or_default();
                    if initial_args.len() > MAX_SSE_EVENT_BYTES {
                        return Err(ModelError::Protocol(
                            "tool arguments exceed size limit".into(),
                        ));
                    }
                    let item_id = item.id.filter(|s| !s.is_empty());
                    let call_id = item.call_id.unwrap_or_default();
                    let name = item.name.unwrap_or_default();
                    if let Some(existing) = state.find_call_mut(
                        item_id.as_deref(),
                        parsed.output_index,
                        Some(call_id.as_str()),
                    ) {
                        if existing.item_id.is_none() {
                            existing.item_id = item_id;
                        }
                        if existing.output_index.is_none() {
                            existing.output_index = parsed.output_index;
                        }
                        if existing.call_id.is_empty() {
                            existing.call_id = call_id;
                        }
                        if existing.name.is_empty() {
                            existing.name = name;
                        }
                        if existing.arguments.is_empty() {
                            existing.arguments = initial_args;
                        }
                    } else {
                        state.function_calls.push(TrackedFunctionCall {
                            item_id,
                            output_index: parsed.output_index,
                            call_id,
                            name,
                            arguments: initial_args,
                            emitted: false,
                        });
                    }
                }
            }
        }
        "response.function_call_arguments.delta" => {
            if let Some(delta) = extract_string_field(parsed.delta, "delta")? {
                let call = state
                    .find_call_mut(parsed.item_id.as_deref(), parsed.output_index, None)
                    .ok_or_else(|| {
                        ModelError::Protocol(
                            "received function_call_arguments.delta without matching function_call"
                                .into(),
                        )
                    })?;
                call.arguments.push_str(&delta);
                if call.arguments.len() > MAX_SSE_EVENT_BYTES {
                    return Err(ModelError::Protocol(
                        "tool arguments exceed size limit".into(),
                    ));
                }
            }
        }
        "response.function_call_arguments.done" => {
            let final_args = extract_string_field(parsed.arguments, "arguments")?;
            let call = state
                .find_call_mut(parsed.item_id.as_deref(), parsed.output_index, None)
                .ok_or_else(|| {
                    ModelError::Protocol(
                        "received function_call_arguments.done without matching function_call"
                            .into(),
                    )
                })?;
            if call.name.is_empty() {
                if let Some(name) = parsed.name.filter(|s| !s.is_empty()) {
                    call.name = name;
                }
            }
            if let Some(event) = call.emit(final_args)? {
                events.push(event);
            }
        }
        "response.output_item.done" => {
            if let Some(item) = parsed.item {
                if item.kind == "function_call" {
                    let final_args = extract_string_field(item.arguments, "arguments")?;
                    let item_id = item.id.filter(|s| !s.is_empty());
                    let call_id = item.call_id.unwrap_or_default();
                    let name = item.name.unwrap_or_default();
                    if let Some(call) = state.find_call_mut(
                        item_id.as_deref(),
                        parsed.output_index,
                        Some(call_id.as_str()),
                    ) {
                        if call.call_id.is_empty() {
                            call.call_id = call_id;
                        }
                        if call.name.is_empty() {
                            call.name = name;
                        }
                        if let Some(event) = call.emit(final_args)? {
                            events.push(event);
                        }
                    } else {
                        let mut tracked = TrackedFunctionCall {
                            item_id,
                            output_index: parsed.output_index,
                            call_id,
                            name,
                            arguments: String::new(),
                            emitted: false,
                        };
                        if let Some(event) = tracked.emit(final_args)? {
                            events.push(event);
                        }
                        state.function_calls.push(tracked);
                    }
                }
            }
        }
        "response.completed" | "response.incomplete" => {
            for call in &mut state.function_calls {
                if let Some(event) = call.emit(None)? {
                    events.push(event);
                }
            }
            let (finish_reason, usage) = match parsed.response {
                Some(resp) => {
                    let reason = resp
                        .incomplete_details
                        .and_then(|details| details.reason)
                        .map(|reason| match reason.as_str() {
                            "max_output_tokens" => "length".to_owned(),
                            _ => reason,
                        })
                        .or(resp.status);
                    let usage = resp.usage.map(|u| TokenUsage {
                        prompt_tokens: u.input_tokens,
                        completion_tokens: u.output_tokens,
                        total_tokens: u
                            .total_tokens
                            .unwrap_or_else(|| u.input_tokens.saturating_add(u.output_tokens)),
                    });
                    (reason, usage)
                }
                None => (
                    (event_type == "response.incomplete").then(|| "incomplete".to_owned()),
                    None,
                ),
            };
            events.push(ModelEvent::Completed {
                finish_reason,
                usage,
            });
            state.done = true;
        }
        "response.failed" | "error" => {
            let mut raw = String::new();
            if let Some(error) = parsed.error {
                raw.push_str(&error.to_string());
                raw.push(' ');
            }
            if let Some(error) = parsed.response.and_then(|resp| resp.error) {
                raw.push_str(&error.to_string());
                raw.push(' ');
            }
            if let Some(code) = parsed.code {
                raw.push_str(&code);
                raw.push(' ');
            }
            if let Some(message) = parsed.message {
                raw.push_str(&message);
            }
            let message = if ModelError::looks_like_context_limit(&raw) {
                "context length exceeded"
            } else {
                "provider returned an SSE error"
            };
            return Err(ModelError::Protocol(message.into()));
        }
        _ => {}
    }

    Ok(events)
}

fn extract_string_field(value: Option<Value>, field: &str) -> ModelResult<Option<String>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(_) => Err(ModelError::Protocol(format!(
            "invalid SSE {field} field: expected string"
        ))),
    }
}

#[derive(Deserialize)]
struct ResponsesEvent {
    #[serde(rename = "type")]
    kind: Option<String>,
    item_id: Option<String>,
    output_index: Option<u32>,
    delta: Option<Value>,
    arguments: Option<Value>,
    name: Option<String>,
    item: Option<OutputItem>,
    response: Option<ResponsePayload>,
    error: Option<Value>,
    code: Option<String>,
    message: Option<String>,
}

#[derive(Deserialize)]
struct OutputItem {
    #[serde(rename = "type")]
    kind: String,
    id: Option<String>,
    call_id: Option<String>,
    name: Option<String>,
    arguments: Option<Value>,
}

#[derive(Deserialize)]
struct ResponsePayload {
    status: Option<String>,
    usage: Option<ResponseUsage>,
    error: Option<Value>,
    incomplete_details: Option<IncompleteDetails>,
}

#[derive(Deserialize)]
struct IncompleteDetails {
    reason: Option<String>,
}

#[derive(Deserialize)]
struct ResponseUsage {
    #[serde(default)]
    input_tokens: u64,
    #[serde(default)]
    output_tokens: u64,
    total_tokens: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Message, ToolDefinition};
    use futures_util::TryStreamExt;

    #[test]
    fn request_serialization_maps_instructions_input_tools_and_options() {
        let request = ModelRequest {
            model: Some("gpt-4.1".into()),
            messages: vec![
                Message::system("Be concise."),
                Message::system("Prefer tools."),
                Message::user("Inspect a.txt and b.txt"),
                Message {
                    role: Role::Assistant,
                    content: Some("Reading both files.".into()),
                    tool_calls: vec![
                        ToolCall {
                            id: "call_1".into(),
                            name: "read_text".into(),
                            arguments: r#"{"path":"a.txt"}"#.into(),
                        },
                        ToolCall {
                            id: "call_2".into(),
                            name: "read_text".into(),
                            arguments: r#"{"path":"b.txt"}"#.into(),
                        },
                    ],
                    tool_call_id: None,
                },
                Message::tool_result("call_1", "alpha"),
                Message::tool_result("call_2", "beta"),
                Message::assistant_tool_calls(vec![ToolCall {
                    id: "call_3".into(),
                    name: "list_dir".into(),
                    arguments: "{}".into(),
                }]),
                Message::tool_result("call_3", "a.txt\nb.txt"),
            ],
            tools: vec![ToolDefinition {
                name: "read_text".into(),
                description: "Read a UTF-8 file".into(),
                parameters: json!({
                    "type": "object",
                    "properties": {"path": {"type": "string"}}
                }),
            }],
            temperature: Some(0.25),
            max_tokens: Some(1024),
        };

        let body = build_request_body(&request, DEFAULT_MODEL).unwrap();
        assert_eq!(body["model"], "gpt-4.1");
        assert_eq!(body["stream"], true);
        assert_eq!(body["instructions"], "Be concise.\n\nPrefer tools.");
        assert_eq!(body["temperature"], 0.25);
        assert_eq!(body["max_output_tokens"], 1024);
        assert!(body.get("max_tokens").is_none());

        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 8);
        assert_eq!(
            input[0],
            json!({"role": "user", "content": "Inspect a.txt and b.txt"})
        );
        assert_eq!(
            input[1],
            json!({"role": "assistant", "content": "Reading both files."})
        );
        assert_eq!(
            input[2],
            json!({
                "type": "function_call",
                "call_id": "call_1",
                "name": "read_text",
                "arguments": r#"{"path":"a.txt"}"#,
            })
        );
        assert_eq!(
            input[3],
            json!({
                "type": "function_call",
                "call_id": "call_2",
                "name": "read_text",
                "arguments": r#"{"path":"b.txt"}"#,
            })
        );
        assert_eq!(
            input[4],
            json!({"type": "function_call_output", "call_id": "call_1", "output": "alpha"})
        );
        assert_eq!(
            input[5],
            json!({"type": "function_call_output", "call_id": "call_2", "output": "beta"})
        );
        // Assistant tool-call-only message does not emit an empty assistant text item.
        assert_eq!(
            input[6],
            json!({
                "type": "function_call",
                "call_id": "call_3",
                "name": "list_dir",
                "arguments": "{}",
            })
        );
        assert_eq!(
            input[7],
            json!({"type": "function_call_output", "call_id": "call_3", "output": "a.txt\nb.txt"})
        );

        assert_eq!(
            body["tools"],
            json!([{
                "type": "function",
                "name": "read_text",
                "description": "Read a UTF-8 file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}}
                }
            }])
        );

        // System-only requests are rejected.
        let system_only = ModelRequest {
            model: None,
            messages: vec![Message::system("Only system")],
            tools: Vec::new(),
            temperature: None,
            max_tokens: None,
        };
        assert!(matches!(
            build_request_body(&system_only, DEFAULT_MODEL),
            Err(ModelError::Protocol(_))
        ));
    }

    #[test]
    fn sse_decoding_handles_reasoning_text_multichunk_tool_calls_usage_and_no_duplicates() {
        let payload = concat!(
            "event: response.created\n",
            "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n",
            "event: response.reasoning_summary_text.delta\n",
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"item_id\":\"rs_1\",\"output_index\":0,\"delta\":\"plan \"}\n\n",
            "event: response.reasoning_summary_text.delta\n",
            "data: {\"type\":\"response.reasoning_summary_text.delta\",\"item_id\":\"rs_1\",\"output_index\":0,\"delta\":\"step\"}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":1,\"delta\":\"Checking \"}\n\n",
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":1,\"delta\":\"files.\"}\n\n",
            "event: response.output_item.added\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":2,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"read_text\",\"arguments\":\"\"}}\n\n",
            "event: response.function_call_arguments.delta\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":2,\"delta\":\"{\\\"path\\\":\"}\n\n",
            "event: response.function_call_arguments.delta\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":2,\"delta\":\"\\\"a.txt\\\"}\"}\n\n",
            "event: response.function_call_arguments.done\n",
            "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_1\",\"output_index\":2,\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}\n\n",
            "event: response.output_item.done\n",
            "data: {\"type\":\"response.output_item.done\",\"output_index\":2,\"item\":{\"id\":\"fc_1\",\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"read_text\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}\n\n",
            "event: response.output_item.added\n",
            "data: {\"type\":\"response.output_item.added\",\"output_index\":3,\"item\":{\"id\":\"fc_2\",\"type\":\"function_call\",\"call_id\":\"call_2\",\"name\":\"ping\",\"arguments\":\"\"}}\n\n",
            "event: response.output_item.done\n",
            "data: {\"type\":\"response.output_item.done\",\"output_index\":3,\"item\":{\"id\":\"fc_2\",\"type\":\"function_call\",\"call_id\":\"call_2\",\"name\":\"ping\",\"arguments\":\"{}\"}}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"status\":\"completed\",\"usage\":{\"input_tokens\":14,\"output_tokens\":26,\"total_tokens\":40}}}\n\n",
        );

        let mut decoder = SseDecoder::default();
        let mut state = ResponsesStreamState::default();
        let mut out = Vec::new();
        for sse in decoder.push_events(payload.as_bytes()).unwrap() {
            out.extend(apply_sse_event(&sse, &mut state).unwrap());
        }
        assert!(state.done);
        assert_eq!(
            out,
            vec![
                ModelEvent::ReasoningDelta("plan ".into()),
                ModelEvent::ReasoningDelta("step".into()),
                ModelEvent::TextDelta("Checking ".into()),
                ModelEvent::TextDelta("files.".into()),
                ModelEvent::ToolCall(ToolCall {
                    id: "call_1".into(),
                    name: "read_text".into(),
                    arguments: r#"{"path":"a.txt"}"#.into(),
                }),
                ModelEvent::ToolCall(ToolCall {
                    id: "call_2".into(),
                    name: "ping".into(),
                    arguments: "{}".into(),
                }),
                ModelEvent::Completed {
                    finish_reason: Some("completed".into()),
                    usage: Some(TokenUsage {
                        prompt_tokens: 14,
                        completion_tokens: 26,
                        total_tokens: 40,
                    }),
                },
            ]
        );
    }

    #[test]
    fn sse_decoding_handles_final_arguments_fallback_and_argument_size_limit() {
        // When arguments.done omits `arguments`, accumulated delta chunks are emitted.
        let payload = concat!(
            "data: {\"type\":\"response.output_item.added\",\"output_index\":0,\"item\":{\"id\":\"fc_a\",\"type\":\"function_call\",\"call_id\":\"call_a\",\"name\":\"echo\",\"arguments\":\"\"}}\n\n",
            "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_a\",\"output_index\":0,\"delta\":\"{\\\"x\\\":1}\"}\n\n",
            "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_a\",\"output_index\":0}\n\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
        );
        let mut decoder = SseDecoder::default();
        let mut state = ResponsesStreamState::default();
        let mut out = Vec::new();
        for sse in decoder.push_events(payload.as_bytes()).unwrap() {
            out.extend(apply_sse_event(&sse, &mut state).unwrap());
        }
        assert_eq!(
            out[0],
            ModelEvent::ToolCall(ToolCall {
                id: "call_a".into(),
                name: "echo".into(),
                arguments: r#"{"x":1}"#.into(),
            })
        );

        // Exceeding MAX_SSE_EVENT_BYTES in accumulated arguments fails cleanly.
        let mut state = ResponsesStreamState::default();
        apply_sse_event(
            &SseEvent {
                event: None,
                data: r#"{"type":"response.output_item.added","output_index":0,"item":{"id":"fc_big","type":"function_call","call_id":"call_big","name":"big","arguments":""}}"#.into(),
            },
            &mut state,
        )
        .unwrap();
        let half = "a".repeat((MAX_SSE_EVENT_BYTES / 2) + 16);
        let delta_event = SseEvent {
            event: None,
            data: json!({
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_big",
                "output_index": 0,
                "delta": half,
            })
            .to_string(),
        };
        apply_sse_event(&delta_event, &mut state).unwrap();
        let err = apply_sse_event(&delta_event, &mut state).unwrap_err();
        assert!(matches!(err, ModelError::Protocol(_)));
        assert!(err.to_string().contains("size limit"));
    }

    #[test]
    fn sse_error_and_failed_events_classify_context_limits_without_leaking_body() {
        let mut state = ResponsesStreamState::default();
        let err = apply_sse_event(
            &SseEvent {
                event: Some("response.failed".into()),
                data: r#"{"type":"response.failed","response":{"status":"failed","error":{"code":"context_length_exceeded","message":"exceeds the context window: secret-prompt-123"}}}"#.into(),
            },
            &mut state,
        )
        .unwrap_err();
        assert!(err.is_context_limit());
        assert!(!err.to_string().contains("secret-prompt-123"));

        let err = apply_sse_event(
            &SseEvent {
                event: Some("response.failed".into()),
                data: r#"{"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"internal-secret-token"}}}"#.into(),
            },
            &mut state,
        )
        .unwrap_err();
        assert!(!err.is_context_limit());
        assert!(!err.to_string().contains("internal-secret-token"));
        assert!(matches!(err, ModelError::Protocol(_)));

        let err = apply_sse_event(
            &SseEvent {
                event: Some("error".into()),
                data: r#"{"type":"error","code":"context_length_exceeded","message":"too many tokens for secret-user"}"#.into(),
            },
            &mut state,
        )
        .unwrap_err();
        assert!(err.is_context_limit());
        assert!(!err.to_string().contains("secret-user"));

        let err = apply_sse_event(
            &SseEvent {
                event: None,
                data: r#"{"output_index":"distinctive-dummy-credential"}"#.into(),
            },
            &mut state,
        )
        .unwrap_err();
        assert!(!err.to_string().contains("distinctive-dummy-credential"));
        assert!(err.to_string().contains("invalid SSE JSON"));
    }

    #[test]
    fn provider_configuration_redacts_key_normalizes_endpoint_and_enforces_loopback() {
        let provider =
            OpenAiResponsesProvider::new("openai-secret-key", DEFAULT_BASE_URL, DEFAULT_MODEL)
                .unwrap();
        let debug = format!("{provider:?}");
        assert!(!debug.contains("openai-secret-key"));
        assert!(debug.contains("[REDACTED]"));
        assert_eq!(provider.model(), DEFAULT_MODEL);
        assert_eq!(provider.endpoint.path(), "/v1/responses");

        for (base, expected_path) in [
            ("https://api.openai.com/v1", "/v1/responses"),
            ("https://api.openai.com/v1/", "/v1/responses"),
            ("https://api.openai.com", "/v1/responses"),
            ("https://api.openai.com/", "/v1/responses"),
            ("https://proxy.example.com/openai", "/openai/v1/responses"),
            (
                "https://proxy.example.com/openai/v1",
                "/openai/v1/responses",
            ),
        ] {
            let p = OpenAiResponsesProvider::new("k", base, "gpt-4.1-mini").unwrap();
            assert_eq!(p.endpoint.path(), expected_path, "base_url={base}");
        }

        for host in ["localhost", "127.0.0.1", "[::1]"] {
            let local =
                OpenAiResponsesProvider::new("", format!("http://{host}:18080/v1"), "m").unwrap();
            assert!(local.api_key.is_none());
            assert_eq!(local.endpoint.path(), "/v1/responses");
        }

        let err = OpenAiResponsesProvider::new("", "https://api.openai.com/v1", "m").unwrap_err();
        assert_eq!(err.code(), "model_configuration");
        assert!(err.to_string().contains("OPENAI_API_KEY"));

        let err = OpenAiResponsesProvider::new("k", DEFAULT_BASE_URL, "   ").unwrap_err();
        assert_eq!(err.code(), "model_configuration");
    }

    #[tokio::test]
    async fn openai_responses_provider_streams_over_http_with_expected_headers_and_body() {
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
            assert!(headers.starts_with("POST /v1/responses "));
            assert!(headers
                .lines()
                .any(|line| line.eq_ignore_ascii_case("authorization: bearer test-openai-key")));
            assert!(headers
                .lines()
                .any(|line| line.eq_ignore_ascii_case("content-type: application/json")));

            let body: Value =
                serde_json::from_slice(&raw[header_end..header_end + content_length]).unwrap();
            assert_eq!(body["model"], DEFAULT_MODEL);
            assert_eq!(body["instructions"], "Be helpful.");
            assert_eq!(body["stream"], true);
            assert_eq!(body["max_output_tokens"], 256);
            assert_eq!(body["input"][0]["role"], "user");
            assert_eq!(body["input"][0]["content"], "read a.txt");
            assert_eq!(body["tools"][0]["type"], "function");
            assert_eq!(body["tools"][0]["name"], "read_text");

            let sse = concat!(
                "event: response.reasoning_summary_text.delta\n",
                "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"thinking\"}\n\n",
                "event: response.output_text.delta\n",
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hello \"}\n\n",
                "event: response.output_text.delta\n",
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"world\"}\n\n",
                "event: response.output_item.added\n",
                "data: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"id\":\"fc_9\",\"type\":\"function_call\",\"call_id\":\"call_9\",\"name\":\"read_text\",\"arguments\":\"\"}}\n\n",
                "event: response.function_call_arguments.delta\n",
                "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_9\",\"output_index\":1,\"delta\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}\n\n",
                "event: response.function_call_arguments.done\n",
                "data: {\"type\":\"response.function_call_arguments.done\",\"item_id\":\"fc_9\",\"output_index\":1,\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}\n\n",
                "event: response.output_item.done\n",
                "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"fc_9\",\"type\":\"function_call\",\"call_id\":\"call_9\",\"name\":\"read_text\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}}\n\n",
                "event: response.completed\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":9,\"output_tokens\":11,\"total_tokens\":20}}}\n\n",
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let provider = OpenAiResponsesProvider::new(
            "test-openai-key",
            format!("http://{address}"),
            DEFAULT_MODEL,
        )
        .unwrap();
        let request = ModelRequest {
            model: None,
            messages: vec![Message::system("Be helpful."), Message::user("read a.txt")],
            tools: vec![ToolDefinition {
                name: "read_text".into(),
                description: "Read a file".into(),
                parameters: json!({"type": "object"}),
            }],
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
                ModelEvent::ReasoningDelta("thinking".into()),
                ModelEvent::TextDelta("hello ".into()),
                ModelEvent::TextDelta("world".into()),
                ModelEvent::ToolCall(ToolCall {
                    id: "call_9".into(),
                    name: "read_text".into(),
                    arguments: r#"{"path":"a.txt"}"#.into(),
                }),
                ModelEvent::Completed {
                    finish_reason: Some("completed".into()),
                    usage: Some(TokenUsage {
                        prompt_tokens: 9,
                        completion_tokens: 11,
                        total_tokens: 20,
                    }),
                },
            ]
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn openai_responses_keyless_loopback_omits_auth_header() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut raw = Vec::new();
            let mut buf = [0; 4096];
            let header_end = loop {
                let n = socket.read(&mut buf).await.unwrap();
                assert_ne!(n, 0);
                raw.extend_from_slice(&buf[..n]);
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos;
                }
            };
            let headers = String::from_utf8_lossy(&raw[..header_end]);
            assert!(headers.starts_with("POST /v1/responses "));
            assert!(!headers
                .lines()
                .any(|line| line.to_ascii_lowercase().starts_with("authorization:")));

            let sse = concat!(
                "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\n",
                "data: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\"}}\n\n",
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                sse.len(),
                sse
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let provider = OpenAiResponsesProvider::from_env_with_overrides(
            DEFAULT_MODEL,
            Some(&format!("http://{address}/v1")),
            Some(""),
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
                ModelEvent::TextDelta("ok".into()),
                ModelEvent::Completed {
                    finish_reason: Some("completed".into()),
                    usage: None,
                },
            ]
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn openai_responses_http_error_redacts_secret_and_truncated_stream_errors() {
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
                    let body = r#"{"error":{"message":"invalid key secret-oai-789"}}"#;
                    let response = format!(
                        "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    socket.write_all(response.as_bytes()).await.unwrap();
                } else {
                    let sse =
                        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n";
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    socket.write_all(response.as_bytes()).await.unwrap();
                }
            }
        });

        let provider = OpenAiResponsesProvider::new(
            "secret-oai-789",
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
        assert!(!err.to_string().contains("secret-oai-789"));

        let err = provider
            .stream(req)
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap_err();
        assert!(matches!(err, ModelError::Protocol(_)));
        assert!(err.to_string().contains("response.completed"));
        server.await.unwrap();
    }
}
