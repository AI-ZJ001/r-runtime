use std::collections::BTreeMap;
use std::fmt;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use async_stream::try_stream;
use async_trait::async_trait;
use futures_core::Stream;
use futures_util::future::BoxFuture;
use futures_util::StreamExt;
use reqwest::Url;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

mod anthropic;
mod gemini;
mod openai_responses;

pub use anthropic::AnthropicProvider;
pub use gemini::GeminiProvider;
pub use openai_responses::OpenAiResponsesProvider;

const DEFAULT_BASE_URL: &str = "https://api.deepseek.com";
const DEFAULT_MODEL: &str = "deepseek-flash";
pub(crate) const MAX_SSE_EVENT_BYTES: usize = 1024 * 1024;
const MAX_ERROR_BODY_BYTES: usize = 8 * 1024;

pub type ModelResult<T> = Result<T, ModelError>;
pub type ModelStream = Pin<Box<dyn Stream<Item = ModelResult<ModelEvent>> + Send + 'static>>;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ModelError {
    #[error("model configuration error: {0}")]
    Configuration(String),
    #[error("model request failed with HTTP {status}: {message}")]
    Http { status: u16, message: String },
    #[error("model transport error: {0}")]
    Transport(String),
    #[error("invalid model response: {0}")]
    Protocol(String),
}

impl ModelError {
    /// Stable error code exposed to SDK callers and run_failed events.
    pub fn code(&self) -> &'static str {
        match self {
            Self::Configuration(_) => "model_configuration",
            Self::Http { .. } => "model_http",
            Self::Transport(_) => "model_transport",
            Self::Protocol(_) => "model_protocol",
        }
    }

    /// Provider HTTP status for HTTP failures; `None` for other variants.
    pub fn status_code(&self) -> Option<u16> {
        match self {
            Self::Http { status, .. } => Some(*status),
            _ => None,
        }
    }

    /// Network failures and transient provider responses can be retried safely
    /// before any streamed output is delivered.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Transport(_) => true,
            Self::Http { status, .. } => matches!(status, 408 | 425 | 429 | 500..=599),
            Self::Configuration(_) | Self::Protocol(_) => false,
        }
    }

    pub fn retry_reason(&self) -> String {
        match self {
            Self::Transport(_) => "transport failure".to_owned(),
            Self::Http { status, .. } => format!("HTTP {status}"),
            Self::Configuration(_) => "configuration error".to_owned(),
            Self::Protocol(_) => "protocol error".to_owned(),
        }
    }

    pub fn is_context_limit(&self) -> bool {
        match self {
            Self::Http {
                status: 400 | 413 | 422,
                message,
            }
            | Self::Protocol(message)
            | Self::Transport(message) => Self::looks_like_context_limit(message),
            _ => false,
        }
    }

    pub fn looks_like_context_limit(message: &str) -> bool {
        let message = message.to_ascii_lowercase().replace(['_', '-'], " ");
        if message.contains("rate limit") || message.contains("per minute") {
            return false;
        }
        [
            "context length",
            "exceeds the context",
            "context window",
            "context limit",
            "prompt too long",
            "prompt is too long",
            "too many tokens",
            "token limit",
            "maximum number of tokens",
        ]
        .iter()
        .any(|pattern| message.contains(pattern))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self::text(Role::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::text(Role::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::text(Role::Assistant, content)
    }

    pub fn assistant_tool_calls(calls: Vec<ToolCall>) -> Self {
        Self {
            role: Role::Assistant,
            content: None,
            tool_calls: calls,
            tool_call_id: None,
        }
    }

    pub fn tool_result(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id.into()),
        }
    }

    fn text(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: Some(content.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub parameters: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Raw JSON text is retained so the runtime can report malformed arguments.
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRequest {
    /// None selects the provider's configured default model.
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<Message>,
    #[serde(default)]
    pub tools: Vec<ToolDefinition>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelEvent {
    TextDelta(String),
    ReasoningDelta(String),
    ToolCall(ToolCall),
    Completed {
        finish_reason: Option<String>,
        usage: Option<TokenUsage>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

pub struct ProviderFailover {
    pub from_provider: String,
    pub to_provider: String,
    pub reason: String,
}

pub type OnFailover<'a> =
    dyn Fn(ProviderFailover) -> BoxFuture<'a, ModelResult<()>> + Send + Sync + 'a;

#[async_trait]
pub trait ModelProvider: Send + Sync {
    async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream>;

    /// Check the first poll too, so neither retries nor fallback replay visible output.
    async fn open(
        &self,
        request: ModelRequest,
        _on_failover: &OnFailover<'_>,
    ) -> ModelResult<ModelStream> {
        let mut stream = Box::pin(self.stream(request).await?.peekable());
        if let Some(Err(error)) = stream.as_mut().peek().await {
            return Err(error.clone());
        }
        Ok(stream)
    }
}

pub struct FallbackTarget {
    pub name: String,
    pub model: String,
    pub provider: Arc<dyn ModelProvider>,
}

pub struct FallbackModelProvider {
    targets: Vec<FallbackTarget>,
}

impl FallbackModelProvider {
    pub fn new(targets: Vec<FallbackTarget>) -> ModelResult<Self> {
        if targets.is_empty() {
            return Err(ModelError::Configuration("provider list is empty".into()));
        }
        Ok(Self { targets })
    }
}

#[async_trait]
impl ModelProvider for FallbackModelProvider {
    async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
        self.open(request, &|_| Box::pin(async { Ok(()) })).await
    }

    async fn open(
        &self,
        mut request: ModelRequest,
        on_failover: &OnFailover<'_>,
    ) -> ModelResult<ModelStream> {
        let mut targets = self.targets.iter().peekable();
        while let Some(target) = targets.next() {
            request.model = Some(target.model.clone());
            let Some(next) = targets.peek() else {
                return target.provider.open(request, on_failover).await;
            };
            match target.provider.open(request.clone(), on_failover).await {
                Err(error) if error.is_retryable() => {
                    on_failover(ProviderFailover {
                        from_provider: target.name.clone(),
                        to_provider: next.name.clone(),
                        reason: error.retry_reason(),
                    })
                    .await?;
                }
                result => return result,
            }
        }
        unreachable!("the provider list is nonempty")
    }
}

/// DeepSeek's Chat Completions dialect.
#[derive(Debug)]
pub struct DeepSeekProvider(OpenAIProvider);

/// Streaming OpenAI Chat Completions.
pub struct OpenAIProvider {
    client: reqwest::Client,
    endpoint: Url,
    model: String,
    api_key: Option<String>,
    include_usage: bool,
}

impl fmt::Debug for OpenAIProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAIProvider")
            .field("endpoint", &self.endpoint)
            .field("model", &self.model)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl DeepSeekProvider {
    /// Reads DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, and DEEPSEEK_MODEL.
    pub fn from_env() -> ModelResult<Self> {
        let model = std::env::var("DEEPSEEK_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_owned());
        Self::from_env_with_overrides(model, None, None)
    }

    /// Use the resolved model and read only omitted connection settings from the environment.
    pub fn from_env_with_overrides(
        model: impl Into<String>,
        base_url: Option<&str>,
        api_key: Option<&str>,
    ) -> ModelResult<Self> {
        let api_key = api_key
            .map(str::to_owned)
            .or_else(|| std::env::var("DEEPSEEK_API_KEY").ok())
            .ok_or_else(|| ModelError::Configuration("DEEPSEEK_API_KEY is not set".into()))?;
        let base_url = base_url
            .map(str::to_owned)
            .or_else(|| std::env::var("DEEPSEEK_BASE_URL").ok())
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_owned());
        Self::new(api_key, base_url, model)
    }

    pub fn new(
        api_key: impl Into<String>,
        base_url: impl AsRef<str>,
        model: impl Into<String>,
    ) -> ModelResult<Self> {
        let api_key = api_key.into();
        if api_key.trim().is_empty() {
            return Err(ModelError::Configuration(
                "DEEPSEEK_API_KEY is empty".into(),
            ));
        }
        OpenAIProvider::new(api_key, base_url, model).map(Self)
    }

    pub fn model(&self) -> &str {
        self.0.model()
    }

    pub fn with_include_usage(self, enabled: bool) -> Self {
        Self(self.0.with_include_usage(enabled))
    }

    fn request_body(&self, request: &ModelRequest) -> Value {
        let mut body = request_body(request, self.model());
        // Avoid replaying hidden reasoning fields in tool-call messages.
        body["thinking"] = json!({"type": "disabled"});
        body
    }
}

#[async_trait]
impl ModelProvider for DeepSeekProvider {
    async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
        validate_request(&request)?;
        self.0.send(self.request_body(&request)).await
    }
}

#[async_trait]
impl ModelProvider for OpenAIProvider {
    async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
        validate_request(&request)?;
        self.send(request_body(&request, self.model())).await
    }
}

impl OpenAIProvider {
    pub fn from_env(model: impl Into<String>) -> ModelResult<Self> {
        Self::from_env_with_overrides(model, None, None)
    }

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
            .unwrap_or_else(|| "https://api.openai.com/v1".to_owned());
        Self::new(api_key, base_url, model)
    }

    pub fn new(
        api_key: impl Into<String>,
        base_url: impl AsRef<str>,
        model: impl Into<String>,
    ) -> ModelResult<Self> {
        let api_key = api_key.into();
        let base_url = base_url.as_ref();
        let model = model.into();
        if model.trim().is_empty() {
            return Err(ModelError::Configuration("model name is empty".into()));
        }
        let mut endpoint = parse_base_url(base_url)?;
        endpoint.set_path(&format!(
            "{}/chat/completions",
            endpoint.path().trim_end_matches('/')
        ));
        let (client, api_key) = build_http_client(&endpoint, api_key, "OPENAI_API_KEY")?;
        Ok(Self {
            client,
            endpoint,
            model,
            api_key,
            include_usage: false,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn with_include_usage(mut self, enabled: bool) -> Self {
        self.include_usage = enabled;
        self
    }

    async fn send(&self, mut body: Value) -> ModelResult<ModelStream> {
        if self.include_usage {
            body["stream_options"] = json!({"include_usage": true});
        }
        let mut request = self.client.post(self.endpoint.clone());
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let response = request
            .json(&body)
            .send()
            .await
            .map_err(|err| ModelError::Transport(err.to_string()))?;

        if !response.status().is_success() {
            let status = response.status().as_u16();
            let message = redact_secret(read_error_body(response).await, self.api_key.as_deref());
            return Err(ModelError::Http { status, message });
        }

        let mut chunks = response.bytes_stream();
        let stream = try_stream! {
            let mut decoder = SseDecoder::default();
            let mut tool_calls = BTreeMap::<u32, ToolCallBuilder>::new();
            let mut finish_reason = None;
            let mut usage = None;
            let mut done = false;

            while let Some(chunk) = chunks.next().await {
                let chunk = chunk.map_err(|err| ModelError::Transport(err.to_string()))?;
                for data in decoder.push(&chunk)? {
                    if data == "[DONE]" {
                        done = true;
                        break;
                    }
                    for event in
                        apply_completion_data(&data, &mut tool_calls, &mut finish_reason, &mut usage)?
                    {
                        yield event;
                    }
                }
                if done {
                    break;
                }
            }

            if !done {
                for data in decoder.finish()? {
                    if data == "[DONE]" {
                        done = true;
                        break;
                    }
                    for event in
                        apply_completion_data(&data, &mut tool_calls, &mut finish_reason, &mut usage)?
                    {
                        yield event;
                    }
                }
            }

            if !done {
                Err(ModelError::Protocol("stream ended before [DONE]".into()))?;
            }
            for (_, tool_call) in tool_calls {
                yield ModelEvent::ToolCall(tool_call.finish()?);
            }
            yield ModelEvent::Completed { finish_reason, usage };
        };
        Ok(Box::pin(stream))
    }
}

fn apply_completion_data(
    data: &str,
    tool_calls: &mut BTreeMap<u32, ToolCallBuilder>,
    finish_reason: &mut Option<String>,
    usage: &mut Option<TokenUsage>,
) -> ModelResult<Vec<ModelEvent>> {
    // Type errors can quote arbitrary provider values, including echoed credentials.
    let parsed: CompletionChunk = serde_json::from_str(data).map_err(|err| {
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
    let mut events = Vec::new();
    if let Some(value) = parsed.usage {
        *usage = Some(value.into());
    }
    if let Some(choice) = parsed.choices.into_iter().next() {
        if let Some(text) = choice.delta.reasoning_content.filter(|s| !s.is_empty()) {
            events.push(ModelEvent::ReasoningDelta(text));
        }
        if let Some(content) = choice.delta.content {
            if !content.is_empty() {
                events.push(ModelEvent::TextDelta(content));
            }
        }
        for delta in choice.delta.tool_calls {
            tool_calls.entry(delta.index).or_default().apply(delta)?;
        }
        if choice.finish_reason.is_some() {
            *finish_reason = choice.finish_reason;
        }
    }
    Ok(events)
}

/// Deterministic provider for Core and integration tests.
#[derive(Clone, Default)]
pub struct MockModelProvider {
    events: Arc<Vec<ModelResult<ModelEvent>>>,
    requests: Arc<Mutex<Vec<ModelRequest>>>,
}

impl MockModelProvider {
    pub fn new(events: impl IntoIterator<Item = ModelEvent>) -> Self {
        Self::with_results(events.into_iter().map(Ok))
    }

    pub fn with_results(events: impl IntoIterator<Item = ModelResult<ModelEvent>>) -> Self {
        Self {
            events: Arc::new(events.into_iter().collect()),
            requests: Arc::default(),
        }
    }

    pub fn requests(&self) -> Vec<ModelRequest> {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

#[async_trait]
impl ModelProvider for MockModelProvider {
    async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
        self.requests
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(request);
        let events = self.events.as_ref().clone();
        Ok(Box::pin(futures_util::stream::iter(events)))
    }
}

pub(crate) fn parse_base_url(base_url: &str) -> ModelResult<Url> {
    let endpoint =
        Url::parse(base_url).map_err(|_| ModelError::Configuration("invalid base URL".into()))?;
    if !matches!(endpoint.scheme(), "http" | "https")
        || endpoint.port() == Some(0)
        || !endpoint.username().is_empty()
        || endpoint.password().is_some()
        || endpoint.query().is_some()
        || endpoint.fragment().is_some()
    {
        return Err(ModelError::Configuration(
            "base URL must be an http(s) URL without credentials, port zero, query, or fragment"
                .into(),
        ));
    }
    Ok(endpoint)
}

pub(crate) fn build_http_client(
    endpoint: &Url,
    api_key: String,
    env_var: &str,
) -> ModelResult<(reqwest::Client, Option<String>)> {
    let local = matches!(
        endpoint.host_str(),
        Some("localhost" | "127.0.0.1" | "[::1]")
    );
    let api_key = (!api_key.trim().is_empty()).then_some(api_key);
    let mut client = reqwest::Client::builder();
    if local {
        client = client
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none());
    } else if api_key.is_none() {
        return Err(ModelError::Configuration(format!(
            "{env_var} is required for non-loopback endpoints"
        )));
    }
    let client = client
        .build()
        .map_err(|err| ModelError::Configuration(err.to_string()))?;
    Ok((client, api_key))
}

pub(crate) fn redact_secret(text: String, api_key: Option<&str>) -> String {
    match api_key {
        Some(key) if !key.is_empty() => text.replace(key, "[REDACTED]"),
        _ => text,
    }
}

pub(crate) fn validate_request(request: &ModelRequest) -> ModelResult<()> {
    if request.messages.is_empty() {
        return Err(ModelError::Protocol("messages must not be empty".into()));
    }
    if request
        .model
        .as_deref()
        .is_some_and(|model| model.trim().is_empty())
    {
        return Err(ModelError::Protocol("model name must not be empty".into()));
    }
    if request.max_tokens == Some(0) {
        return Err(ModelError::Protocol(
            "max_tokens must be greater than zero".into(),
        ));
    }
    if request
        .temperature
        .is_some_and(|temperature| !temperature.is_finite() || !(0.0..=2.0).contains(&temperature))
    {
        return Err(ModelError::Protocol(
            "temperature must be finite and between 0 and 2".into(),
        ));
    }
    let mut names = std::collections::HashSet::new();
    for message in &request.messages {
        if (message.role == Role::Tool) != message.tool_call_id.is_some() {
            return Err(ModelError::Protocol(
                "only tool messages must have a tool_call_id".into(),
            ));
        }
        if message.role != Role::Assistant && !message.tool_calls.is_empty() {
            return Err(ModelError::Protocol(
                "only assistant messages can contain tool calls".into(),
            ));
        }
        if message.content.is_none()
            && (message.role != Role::Assistant || message.tool_calls.is_empty())
        {
            return Err(ModelError::Protocol(
                "message content is required unless an assistant message has tool calls".into(),
            ));
        }
    }
    for tool in &request.tools {
        if tool.name.trim().is_empty() || !names.insert(tool.name.as_str()) {
            return Err(ModelError::Protocol(
                "tool names must be non-empty and unique".into(),
            ));
        }
        if !tool.parameters.is_object() {
            return Err(ModelError::Protocol(format!(
                "parameters for tool {:?} must be a JSON object",
                tool.name
            )));
        }
    }
    Ok(())
}

fn request_body(request: &ModelRequest, default_model: &str) -> Value {
    let messages = request.messages.iter().map(|message| {
        let role = match message.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        let mut value = json!({ "role": role, "content": message.content });
        if message.role == Role::Assistant && !message.tool_calls.is_empty() {
            value["tool_calls"] = json!(message
                .tool_calls
                .iter()
                .map(|call| json!({
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                }))
                .collect::<Vec<_>>());
        }
        if let Some(call_id) = &message.tool_call_id {
            value["tool_call_id"] = json!(call_id);
        }
        value
    });
    let mut body = json!({
        "model": request.model.as_deref().unwrap_or(default_model),
        "messages": messages.collect::<Vec<_>>(),
        "stream": true,
    });
    if let Some(temperature) = request.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(max_tokens) = request.max_tokens {
        body["max_tokens"] = json!(max_tokens);
    }
    if !request.tools.is_empty() {
        body["tools"] = json!(request
            .tools
            .iter()
            .map(|tool| json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
            }))
            .collect::<Vec<_>>());
    }
    body
}

pub(crate) async fn read_error_body(response: reqwest::Response) -> String {
    let mut stream = response.bytes_stream();
    let mut bytes = Vec::new();
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(chunk) => {
                let remaining = MAX_ERROR_BODY_BYTES.saturating_sub(bytes.len());
                bytes.extend_from_slice(&chunk[..chunk.len().min(remaining)]);
                if bytes.len() >= MAX_ERROR_BODY_BYTES {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SseEvent {
    pub(crate) event: Option<String>,
    pub(crate) data: String,
}

#[derive(Default)]
pub(crate) struct SseDecoder {
    buffer: Vec<u8>,
    event: Option<String>,
    data: Vec<String>,
    event_bytes: usize,
}

impl SseDecoder {
    pub(crate) fn push(&mut self, chunk: &[u8]) -> ModelResult<Vec<String>> {
        Ok(self
            .push_events(chunk)?
            .into_iter()
            .map(|item| item.data)
            .collect())
    }

    pub(crate) fn finish(&mut self) -> ModelResult<Vec<String>> {
        Ok(self
            .finish_events()?
            .into_iter()
            .map(|item| item.data)
            .collect())
    }

    pub(crate) fn push_events(&mut self, chunk: &[u8]) -> ModelResult<Vec<SseEvent>> {
        self.buffer.extend_from_slice(chunk);
        if self.buffer.len() > MAX_SSE_EVENT_BYTES && !self.buffer.contains(&b'\n') {
            return Err(ModelError::Protocol("SSE line exceeds size limit".into()));
        }
        let mut events = Vec::new();
        while let Some(newline) = self.buffer.iter().position(|byte| *byte == b'\n') {
            let mut line = self.buffer.drain(..=newline).collect::<Vec<_>>();
            line.pop();
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            self.process_line(&line, &mut events)?;
        }
        if self.buffer.len() + self.event_bytes > MAX_SSE_EVENT_BYTES {
            return Err(ModelError::Protocol("SSE event exceeds size limit".into()));
        }
        Ok(events)
    }

    pub(crate) fn finish_events(&mut self) -> ModelResult<Vec<SseEvent>> {
        let mut events = Vec::new();
        if !self.buffer.is_empty() {
            let mut line = std::mem::take(&mut self.buffer);
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            self.process_line(&line, &mut events)?;
        }
        self.dispatch(&mut events);
        Ok(events)
    }

    fn process_line(&mut self, line: &[u8], events: &mut Vec<SseEvent>) -> ModelResult<()> {
        if line.len() > MAX_SSE_EVENT_BYTES {
            return Err(ModelError::Protocol("SSE line exceeds size limit".into()));
        }
        if line.is_empty() {
            self.dispatch(events);
            return Ok(());
        }
        if line.starts_with(b":") {
            return Ok(());
        }
        let Some(colon) = line.iter().position(|byte| *byte == b':') else {
            return Ok(());
        };
        let field = &line[..colon];
        let mut value = &line[colon + 1..];
        if value.first() == Some(&b' ') {
            value = &value[1..];
        }
        match field {
            b"event" => {
                self.event_bytes += value.len();
                if self.event_bytes > MAX_SSE_EVENT_BYTES {
                    return Err(ModelError::Protocol("SSE event exceeds size limit".into()));
                }
                self.event =
                    Some(String::from_utf8(value.to_vec()).map_err(|_| {
                        ModelError::Protocol("SSE event is not valid UTF-8".into())
                    })?);
            }
            b"data" => {
                self.event_bytes += value.len();
                if self.event_bytes > MAX_SSE_EVENT_BYTES {
                    return Err(ModelError::Protocol("SSE event exceeds size limit".into()));
                }
                self.data.push(
                    String::from_utf8(value.to_vec())
                        .map_err(|_| ModelError::Protocol("SSE data is not valid UTF-8".into()))?,
                );
            }
            _ => {}
        }
        Ok(())
    }

    fn dispatch(&mut self, events: &mut Vec<SseEvent>) {
        let event = self.event.take();
        if !self.data.is_empty() {
            events.push(SseEvent {
                event,
                data: std::mem::take(&mut self.data).join("\n"),
            });
        }
        self.event_bytes = 0;
    }
}

#[derive(Default)]
struct ToolCallBuilder {
    id: String,
    name: String,
    arguments: String,
}

impl ToolCallBuilder {
    fn apply(&mut self, delta: ToolCallDelta) -> ModelResult<()> {
        if let Some(id) = delta.id {
            if !self.id.is_empty() && self.id != id {
                return Err(ModelError::Protocol(
                    "tool call id changed while streaming".into(),
                ));
            }
            self.id = id;
        }
        if let Some(function) = delta.function {
            if let Some(name) = function.name {
                self.name.push_str(&name);
            }
            if let Some(arguments) = function.arguments {
                self.arguments.push_str(&arguments);
                if self.arguments.len() > MAX_SSE_EVENT_BYTES {
                    return Err(ModelError::Protocol(
                        "tool arguments exceed size limit".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn finish(self) -> ModelResult<ToolCall> {
        if self.id.is_empty() || self.name.is_empty() {
            return Err(ModelError::Protocol(
                "streamed tool call is missing id or function name".into(),
            ));
        }
        Ok(ToolCall {
            id: self.id,
            name: self.name,
            arguments: self.arguments,
        })
    }
}

#[derive(Deserialize)]
struct CompletionChunk {
    error: Option<Value>,
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<ApiUsage>,
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Delta,
    finish_reason: Option<String>,
}

#[derive(Default, Deserialize)]
struct Delta {
    content: Option<String>,
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ToolCallDelta>,
}

#[derive(Deserialize)]
struct ToolCallDelta {
    index: u32,
    id: Option<String>,
    function: Option<FunctionDelta>,
}

#[derive(Deserialize)]
struct FunctionDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Deserialize)]
struct ApiUsage {
    prompt_tokens: u64,
    completion_tokens: u64,
    total_tokens: u64,
}

impl From<ApiUsage> for TokenUsage {
    fn from(value: ApiUsage) -> Self {
        Self {
            prompt_tokens: value.prompt_tokens,
            completion_tokens: value.completion_tokens,
            total_tokens: value.total_tokens,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_executor::block_on;
    use futures_util::TryStreamExt;

    #[test]
    fn stream_context_errors_are_recognized_without_exposing_the_body() {
        let error = apply_completion_data(
            r#"{"error":{"code":"context_length_exceeded","message":"private"}}"#,
            &mut BTreeMap::new(),
            &mut None,
            &mut None,
        )
        .unwrap_err();
        assert!(error.is_context_limit());
        assert!(!error.to_string().contains("private"));
        assert!(!ModelError::Http {
            status: 429,
            message: "Token limit exceeded per minute".into(),
        }
        .is_context_limit());
    }

    #[test]
    fn malformed_sse_does_not_echo_sensitive_values_in_errors() {
        let error = apply_completion_data(
            r#"{"choices":"distinctive-dummy-credential"}"#,
            &mut BTreeMap::new(),
            &mut None,
            &mut None,
        )
        .unwrap_err();
        assert!(!error.to_string().contains("distinctive-dummy-credential"));
        assert!(error.to_string().contains("invalid SSE JSON"));
    }

    #[test]
    fn sse_decoder_handles_chunk_boundaries_and_keepalives() {
        let mut decoder = SseDecoder::default();
        assert!(decoder
            .push(b": keep-alive\n\ndata: {\"x\":")
            .unwrap()
            .is_empty());
        assert_eq!(
            decoder.push(b"1}\n\ndata: [DONE]\n\n").unwrap(),
            ["{\"x\":1}", "[DONE]"]
        );
    }

    #[test]
    fn tool_call_fragments_are_assembled_without_parsing_arguments() {
        let mut call = ToolCallBuilder::default();
        call.apply(ToolCallDelta {
            index: 0,
            id: Some("call_1".into()),
            function: Some(FunctionDelta {
                name: Some("read_".into()),
                arguments: Some("{\"path\":".into()),
            }),
        })
        .unwrap();
        call.apply(ToolCallDelta {
            index: 0,
            id: None,
            function: Some(FunctionDelta {
                name: Some("text".into()),
                arguments: Some("\"a.txt\"}".into()),
            }),
        })
        .unwrap();
        assert_eq!(
            call.finish().unwrap(),
            ToolCall {
                id: "call_1".into(),
                name: "read_text".into(),
                arguments: "{\"path\":\"a.txt\"}".into(),
            }
        );
    }

    #[test]
    fn provider_overrides_use_the_resolved_model_and_explicit_credentials() {
        let url = Some("http://127.0.0.1:18080/v1/");
        let openai = OpenAIProvider::from_env_with_overrides("local", url, Some("")).unwrap();
        assert!(openai.api_key.is_none());
        assert_eq!(openai.endpoint.path(), "/v1/chat/completions");
        let deepseek =
            DeepSeekProvider::from_env_with_overrides("custom", url, Some("test-key")).unwrap();
        assert_eq!(deepseek.model(), "custom");
        assert_eq!(deepseek.0.endpoint, openai.endpoint);
        assert!(!format!("{deepseek:?}").contains("test-key"));
        let error = DeepSeekProvider::from_env_with_overrides("custom", url, Some("")).unwrap_err();
        assert_eq!(error.code(), "model_configuration");
        assert_eq!(error.status_code(), None);
    }

    #[test]
    fn only_loopback_can_omit_credentials() {
        for host in ["localhost", "127.0.0.1", "[::1]"] {
            let provider = OpenAIProvider::new("", format!("http://{host}:18080/v1"), "m").unwrap();
            assert!(provider.api_key.is_none());
        }
        for host in [
            "localhost.example.org",
            "127.0.0.1.example.org",
            "192.0.2.1",
            "[::2]",
        ] {
            let error = OpenAIProvider::new(" ", format!("http://{host}/v1"), "m").unwrap_err();
            assert!(error.to_string().contains("OPENAI_API_KEY"));
        }
    }

    #[test]
    fn provider_debug_redacts_key_and_uses_configured_defaults() {
        let provider =
            DeepSeekProvider::new("unit-test-secret", DEFAULT_BASE_URL, DEFAULT_MODEL).unwrap();
        let debug = format!("{provider:?}");
        assert!(!debug.contains("unit-test-secret"));
        assert!(debug.contains("[REDACTED]"));
        assert_eq!(provider.model(), DEFAULT_MODEL);
        assert!(provider.0.endpoint.as_str().ends_with("/chat/completions"));
    }

    #[test]
    fn request_body_disables_thinking_and_preserves_tool_protocol() {
        let request = ModelRequest {
            model: None,
            messages: vec![
                Message::assistant_tool_calls(vec![ToolCall {
                    id: "call_1".into(),
                    name: "read_text".into(),
                    arguments: "{\"path\":\"a.txt\"}".into(),
                }]),
                Message::tool_result("call_1", "contents"),
            ],
            tools: vec![ToolDefinition {
                name: "read_text".into(),
                description: "Read a file".into(),
                parameters: json!({"type": "object"}),
            }],
            temperature: None,
            max_tokens: None,
        };
        let openai =
            OpenAIProvider::new("test-key", "https://example.org/v1", "test-model").unwrap();
        let body = request_body(&request, openai.model());
        assert_eq!(body["model"], "test-model");
        assert!(body.get("thinking").is_none());
        assert_eq!(openai.endpoint.path(), "/v1/chat/completions");
        let provider = DeepSeekProvider::new("test-key", DEFAULT_BASE_URL, DEFAULT_MODEL).unwrap();
        let body = provider.request_body(&request);
        assert_eq!(body["model"], DEFAULT_MODEL);
        assert_eq!(body["stream"], true);
        assert_eq!(body["thinking"]["type"], "disabled");
        assert_eq!(body["messages"][0]["tool_calls"][0]["id"], "call_1");
        assert_eq!(
            body["messages"][0]["tool_calls"][0]["function"]["name"],
            "read_text"
        );
        assert_eq!(body["messages"][1]["tool_call_id"], "call_1");
        assert_eq!(body["tools"][0]["function"]["name"], "read_text");
    }

    #[test]
    fn request_validation_rejects_ambiguous_tools() {
        let request = ModelRequest {
            model: None,
            messages: vec![Message::user("hello")],
            tools: vec![
                ToolDefinition {
                    name: "same".into(),
                    description: String::new(),
                    parameters: json!({"type": "object"}),
                },
                ToolDefinition {
                    name: "same".into(),
                    description: String::new(),
                    parameters: json!({"type": "object"}),
                },
            ],
            temperature: None,
            max_tokens: None,
        };
        assert!(matches!(
            validate_request(&request),
            Err(ModelError::Protocol(_))
        ));
    }

    #[test]
    fn mock_provider_records_request_and_streams_events() {
        let provider = MockModelProvider::new([
            ModelEvent::TextDelta("hello".into()),
            ModelEvent::Completed {
                finish_reason: Some("stop".into()),
                usage: None,
            },
        ]);
        let request = ModelRequest {
            model: None,
            messages: vec![Message::user("hi")],
            tools: Vec::new(),
            temperature: None,
            max_tokens: None,
        };
        let expected_request = request.clone();
        let stream = block_on(provider.stream(request)).unwrap();
        let events = block_on(stream.try_collect::<Vec<_>>()).unwrap();
        assert_eq!(events[0], ModelEvent::TextDelta("hello".into()));
        assert_eq!(provider.requests(), [expected_request]);
    }

    #[tokio::test]
    async fn deepseek_provider_decodes_mocked_stream_and_sends_tool_request() {
        check_stream(true).await;
    }

    #[tokio::test]
    async fn openai_provider_decodes_mocked_stream_and_sends_tool_request() {
        check_stream(false).await;
    }

    async fn check_stream(deepseek: bool) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut chunk = [0; 4096];
            let content_length = loop {
                let count = socket.read(&mut chunk).await.unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&chunk[..count]);
                if let Some(header_end) = request.windows(4).position(|part| part == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&request[..header_end]);
                    let length = headers
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    break (header_end + 4, length);
                }
            };
            while request.len() < content_length.0 + content_length.1 {
                let count = socket.read(&mut chunk).await.unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&chunk[..count]);
            }
            let header_text = String::from_utf8_lossy(&request[..content_length.0]);
            assert!(header_text
                .lines()
                .any(|line| line.eq_ignore_ascii_case("authorization: bearer test-key")));
            let body: Value = serde_json::from_slice(
                &request[content_length.0..content_length.0 + content_length.1],
            )
            .unwrap();
            assert_eq!(body["model"], DEFAULT_MODEL);
            assert!(body.get("stream_options").is_none());
            if deepseek {
                assert_eq!(body["thinking"]["type"], "disabled");
            } else {
                assert!(body.get("thinking").is_none());
                assert!(header_text.starts_with("POST /v1/chat/completions "));
            }
            assert_eq!(body["tools"][0]["function"]["name"], "read_text");

            let response_body = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"hello \"},\"finish_reason\":null}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"read_\",\"arguments\":\"{\\\"path\\\":\"}}]},\"finish_reason\":null}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"text\",\"arguments\":\"\\\"a.txt\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                "data: [DONE]\n\n"
            );
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let provider: Box<dyn ModelProvider> = if deepseek {
            Box::new(
                DeepSeekProvider::new("test-key", format!("http://{address}"), DEFAULT_MODEL)
                    .unwrap(),
            )
        } else {
            Box::new(
                OpenAIProvider::new("test-key", format!("http://{address}/v1"), DEFAULT_MODEL)
                    .unwrap(),
            )
        };
        let request = ModelRequest {
            model: None,
            messages: vec![Message::user("read a file")],
            tools: vec![ToolDefinition {
                name: "read_text".into(),
                description: "Read text".into(),
                parameters: json!({"type": "object"}),
            }],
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
        assert_eq!(events[0], ModelEvent::TextDelta("hello ".into()));
        assert_eq!(
            events[1],
            ModelEvent::ToolCall(ToolCall {
                id: "call_1".into(),
                name: "read_text".into(),
                arguments: "{\"path\":\"a.txt\"}".into(),
            })
        );
        assert!(matches!(
            events[2],
            ModelEvent::Completed {
                finish_reason: Some(ref reason),
                ..
            } if reason == "tool_calls"
        ));
        server.await.unwrap();
    }

    fn model_request() -> ModelRequest {
        ModelRequest {
            model: None,
            messages: vec![Message::user("hi")],
            tools: Vec::new(),
            temperature: None,
            max_tokens: None,
        }
    }

    type FailoverLog = Arc<Mutex<Vec<ProviderFailover>>>;

    fn failover_recorder() -> (
        FailoverLog,
        impl Fn(ProviderFailover) -> BoxFuture<'static, ModelResult<()>> + Send + Sync,
    ) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&events);
        let callback = move |change: ProviderFailover| -> BoxFuture<'static, ModelResult<()>> {
            let log = Arc::clone(&log);
            Box::pin(async move {
                log.lock().unwrap().push(change);
                Ok(())
            })
        };
        (events, callback)
    }

    fn target(
        name: &str,
        model: &str,
        results: Vec<ModelResult<ModelEvent>>,
    ) -> (FallbackTarget, Arc<MockModelProvider>) {
        let provider = Arc::new(MockModelProvider::with_results(results));
        (
            FallbackTarget {
                name: name.into(),
                model: model.into(),
                provider: provider.clone(),
            },
            provider,
        )
    }

    #[tokio::test]
    async fn fallback_retries_open_on_next_provider_and_reports_failover() {
        let (first, first_provider) = target(
            "primary",
            "model-a",
            vec![Err(ModelError::Http {
                status: 429,
                message: "rate limited".into(),
            })],
        );
        let (second, second_provider) = target(
            "backup",
            "model-b",
            vec![Ok(ModelEvent::TextDelta("from backup".into()))],
        );
        let provider = FallbackModelProvider::new(vec![first, second]).unwrap();
        let (failovers, on_failover) = failover_recorder();
        let stream = provider.open(model_request(), &on_failover).await.unwrap();
        let events = stream.try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(events, vec![ModelEvent::TextDelta("from backup".into())]);
        let failovers = failovers.lock().unwrap();
        assert_eq!(failovers.len(), 1);
        assert_eq!(failovers[0].from_provider, "primary");
        assert_eq!(failovers[0].to_provider, "backup");
        assert_eq!(failovers[0].reason, "HTTP 429");
        assert_eq!(
            first_provider.requests()[0].model.as_deref(),
            Some("model-a")
        );
        assert_eq!(
            second_provider.requests()[0].model.as_deref(),
            Some("model-b")
        );
    }

    #[tokio::test]
    async fn fallback_does_not_switch_on_non_retryable_open_error() {
        let (first, _) = target(
            "primary",
            "model-a",
            vec![Err(ModelError::Configuration("bad key".into()))],
        );
        let (second, second_provider) = target(
            "backup",
            "model-b",
            vec![Ok(ModelEvent::TextDelta("never".into()))],
        );
        let provider = FallbackModelProvider::new(vec![first, second]).unwrap();
        let (failovers, on_failover) = failover_recorder();
        let error = provider
            .open(model_request(), &on_failover)
            .await
            .err()
            .unwrap();
        assert!(matches!(error, ModelError::Configuration(_)));
        assert!(second_provider.requests().is_empty());
        assert!(failovers.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn fallback_does_not_switch_after_stream_output_starts() {
        let (first, _) = target(
            "primary",
            "model-a",
            vec![
                Ok(ModelEvent::TextDelta("partial".into())),
                Err(ModelError::Transport("dropped".into())),
            ],
        );
        let (second, second_provider) = target(
            "backup",
            "model-b",
            vec![Ok(ModelEvent::TextDelta("other".into()))],
        );
        let provider = FallbackModelProvider::new(vec![first, second]).unwrap();
        let (failovers, on_failover) = failover_recorder();
        let stream = provider.open(model_request(), &on_failover).await.unwrap();
        let events: Vec<ModelResult<ModelEvent>> = stream.collect().await;
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0].as_ref().unwrap(),
            &ModelEvent::TextDelta("partial".into())
        );
        assert!(matches!(events[1], Err(ModelError::Transport(_))));
        assert!(second_provider.requests().is_empty());
        assert!(failovers.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn fallback_propagates_last_error_when_all_providers_fail() {
        let (first, _) = target(
            "primary",
            "model-a",
            vec![Err(ModelError::Http {
                status: 500,
                message: "first".into(),
            })],
        );
        let (second, _) = target(
            "backup",
            "model-b",
            vec![Err(ModelError::Http {
                status: 503,
                message: "last".into(),
            })],
        );
        let provider = FallbackModelProvider::new(vec![first, second]).unwrap();
        let (failovers, on_failover) = failover_recorder();
        let error = provider
            .open(model_request(), &on_failover)
            .await
            .err()
            .unwrap();
        assert!(matches!(error, ModelError::Http { status: 503, .. }));
        let failovers = failovers.lock().unwrap();
        assert_eq!(failovers.len(), 1);
        assert_eq!(failovers[0].from_provider, "primary");
        assert_eq!(failovers[0].to_provider, "backup");
    }

    #[tokio::test]
    async fn fallback_uses_first_target_model_without_switching_when_healthy() {
        let (first, first_provider) = target(
            "primary",
            "model-a",
            vec![Ok(ModelEvent::TextDelta("first".into()))],
        );
        let (second, second_provider) = target(
            "backup",
            "model-b",
            vec![Ok(ModelEvent::TextDelta("second".into()))],
        );
        let provider = FallbackModelProvider::new(vec![first, second]).unwrap();
        let (failovers, on_failover) = failover_recorder();
        let stream = provider.open(model_request(), &on_failover).await.unwrap();
        let events = stream.try_collect::<Vec<_>>().await.unwrap();
        assert_eq!(events, vec![ModelEvent::TextDelta("first".into())]);
        assert_eq!(
            first_provider.requests()[0].model.as_deref(),
            Some("model-a")
        );
        assert!(second_provider.requests().is_empty());
        assert!(failovers.lock().unwrap().is_empty());
    }
}
