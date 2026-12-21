use std::sync::Arc;
use std::time::Instant;

use futures::StreamExt;
use r_runtime_model::{
    Message, ModelError, ModelEvent, ModelProvider, ModelRequest, ModelStream, OnFailover, Role,
    ToolCall,
};
use r_runtime_protocol::ModelTokenUsage;
use r_runtime_protocol::{RunResult, RuntimeConfig, RuntimeEvent};
use r_runtime_tools::{ToolError, ToolExecutor, ToolScheduler};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio::time::{Duration, sleep};
use tokio_util::sync::CancellationToken;
use tracing::Instrument;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error(transparent)]
    Model(#[from] r_runtime_model::ModelError),
    #[error(transparent)]
    Tool(#[from] ToolError),
    #[error("run was cancelled")]
    Cancelled,
    #[error("event receiver was dropped")]
    EventStreamClosed,
    #[error("model stream ended without a completion event")]
    IncompleteModelStream,
    #[error("maximum model turns reached ({0})")]
    TurnLimit(u32),
    #[error("maximum tool calls reached ({0})")]
    ToolCallLimit(u32),
}

pub struct AgentRuntime<E> {
    model: Arc<dyn ModelProvider>,
    scheduler: ToolScheduler<E>,
    config: RuntimeConfig,
}

impl<E: ToolExecutor> AgentRuntime<E> {
    pub fn new(
        model: Arc<dyn ModelProvider>,
        scheduler: ToolScheduler<E>,
        config: RuntimeConfig,
    ) -> Self {
        Self {
            model,
            scheduler,
            config,
        }
    }

    pub async fn run(
        &self,
        prompt: String,
        cancellation: CancellationToken,
        events: mpsc::Sender<RuntimeEvent>,
    ) -> Result<RunResult, RuntimeError> {
        let run_span = tracing::info_span!("agent_run", run_id = tracing::field::Empty);
        let result = self
            .run_inner(prompt, cancellation, events.clone())
            .instrument(run_span)
            .await;
        if let Err(error) = &result {
            let _ = events
                .send(RuntimeEvent::RunFailed {
                    message: error.to_string(),
                })
                .await;
        }
        result
    }

    async fn run_inner(
        &self,
        prompt: String,
        cancellation: CancellationToken,
        events: mpsc::Sender<RuntimeEvent>,
    ) -> Result<RunResult, RuntimeError> {
        let run_id = Uuid::new_v4().to_string();
        tracing::Span::current().record("run_id", run_id.as_str());
        let system_prompt = self.config.system_prompt.as_deref();
        if prompt.len() > 1024 * 1024 || system_prompt.is_some_and(|s| s.len() > 1024 * 1024) {
            return Err(
                r_runtime_model::ModelError::Protocol("input exceeds 1 MiB".to_owned()).into(),
            );
        }
        emit(
            &events,
            RuntimeEvent::RunStarted {
                run_id: run_id.clone(),
            },
        )
        .await?;

        let mut messages = Vec::new();
        if let Some(system) = system_prompt {
            messages.push(Message::system(system));
        }
        messages.push(Message::user(prompt));
        let tools = self.scheduler.registry().model_definitions();
        let tool_tokens = serde_json::to_string(&tools)
            .map_err(|err| ModelError::Protocol(err.to_string()))?
            .chars()
            .count()
            .div_ceil(4);
        let budget = self.config.max_context_tokens.saturating_sub(tool_tokens);
        let mut request = ModelRequest {
            model: Some(self.config.model.clone()),
            messages,
            tools,
            temperature: self.config.temperature,
            max_tokens: self.config.max_tokens,
        };
        let mut final_text = String::new();
        let mut tool_call_count = 0_u32;

        for turn in 1..=self.config.max_turns {
            if cancellation.is_cancelled() {
                return Err(RuntimeError::Cancelled);
            }
            emit(&events, RuntimeEvent::ModelStarted { turn }).await?;
            let turn_started = Instant::now();
            trim_history(&mut request.messages, budget);
            let model_result = tokio::select! {
                _ = cancellation.cancelled() => return Err(RuntimeError::Cancelled),
                result = self.start_model_turn(
                    &mut request,
                    turn,
                    &events,
                    cancellation.clone(),
                ) => result,
            };
            let mut stream = model_result?;

            // Evicted assistant text still contributes to the run's final answer.
            let mut conversation_bytes = final_text.len()
                + request
                    .messages
                    .iter()
                    .filter(|message| message.role != Role::Assistant)
                    .filter_map(|message| message.content.as_ref())
                    .map(String::len)
                    .sum::<usize>();
            let mut turn_text = String::new();
            let mut tool_calls = Vec::<ToolCall>::new();
            let mut completed = false;
            let mut usage = None;
            while let Some(event) = tokio::select! {
                _ = cancellation.cancelled() => return Err(RuntimeError::Cancelled),
                item = stream.next() => item,
            } {
                match event? {
                    ModelEvent::TextDelta(text) => {
                        if conversation_bytes.saturating_add(text.len()) > 16 * 1024 * 1024 {
                            return Err(r_runtime_model::ModelError::Protocol(
                                "run context exceeds 16 MiB".to_owned(),
                            )
                            .into());
                        }
                        conversation_bytes += text.len();
                        turn_text.push_str(&text);
                        emit(&events, RuntimeEvent::TextDelta { text }).await?;
                    }
                    ModelEvent::ToolCall(call) => {
                        tool_calls.push(call);
                    }
                    ModelEvent::Completed {
                        usage: reported, ..
                    } => {
                        usage = reported;
                        completed = true;
                    }
                }
            }
            if !completed {
                return Err(RuntimeError::IncompleteModelStream);
            }
            emit(
                &events,
                RuntimeEvent::ModelFinished {
                    turn,
                    duration_ms: turn_started.elapsed().as_millis() as u64,
                    usage: usage.map(|u| ModelTokenUsage {
                        prompt_tokens: u.prompt_tokens,
                        completion_tokens: u.completion_tokens,
                        total_tokens: u.total_tokens,
                    }),
                },
            )
            .await?;
            final_text.push_str(&turn_text);

            if tool_calls.is_empty() {
                emit(
                    &events,
                    RuntimeEvent::RunCompleted {
                        text: final_text.clone(),
                    },
                )
                .await?;
                return Ok(RunResult {
                    run_id,
                    text: final_text,
                    turns: turn,
                    tool_calls: tool_call_count,
                });
            }

            tool_call_count = tool_call_count.saturating_add(tool_calls.len() as u32);
            if tool_call_count > self.config.max_tool_calls {
                return Err(RuntimeError::ToolCallLimit(self.config.max_tool_calls));
            }
            let mut assistant = Message::assistant_tool_calls(tool_calls.clone());
            assistant.content = (!turn_text.is_empty()).then_some(turn_text);
            request.messages.push(assistant);

            for call in &tool_calls {
                emit(
                    &events,
                    RuntimeEvent::ToolStarted {
                        tool_call_id: call.id.clone(),
                        name: call.name.clone(),
                    },
                )
                .await?;
            }
            let results = tokio::select! {
                _ = cancellation.cancelled() => return Err(RuntimeError::Cancelled),
                results = self.scheduler.execute_batch_timed(tool_calls, cancellation.child_token()) => results?,
            };
            for (call, result, duration_ms) in results {
                let content = match result {
                    Ok(value) => {
                        serde_json::to_string(&value).unwrap_or_else(|_| "null".to_owned())
                    }
                    Err(ToolError::Timeout(name)) => serde_json::json!({
                        "error": {
                            "type": "tool_timeout",
                            "message": format!("tool timed out: {}", name),
                        }
                    })
                    .to_string(),
                    Err(error) => serde_json::json!({
                        "error": {
                            "type": "tool_error",
                            "message": error.to_string(),
                        }
                    })
                    .to_string(),
                };
                if conversation_bytes.saturating_add(content.len()) > 16 * 1024 * 1024 {
                    return Err(r_runtime_model::ModelError::Protocol(
                        "run context exceeds 16 MiB".to_owned(),
                    )
                    .into());
                }
                conversation_bytes += content.len();
                request
                    .messages
                    .push(Message::tool_result(call.id.clone(), content));
                emit(
                    &events,
                    RuntimeEvent::ToolFinished {
                        tool_call_id: call.id,
                        name: call.name,
                        duration_ms,
                    },
                )
                .await?;
            }
        }
        Err(RuntimeError::TurnLimit(self.config.max_turns))
    }

    async fn start_model_turn(
        &self,
        request: &mut ModelRequest,
        turn: u32,
        events: &mpsc::Sender<RuntimeEvent>,
        cancellation: CancellationToken,
    ) -> Result<ModelStream, RuntimeError> {
        let max_attempts = self.config.max_model_retries.saturating_add(1).max(1);
        let on_failover: &OnFailover<'_> = &|change| {
            Box::pin(async move {
                emit(
                    events,
                    RuntimeEvent::ProviderFailedOver {
                        turn,
                        from_provider: change.from_provider,
                        to_provider: change.to_provider,
                        reason: change.reason,
                    },
                )
                .await
                .map_err(|err| ModelError::Protocol(err.to_string()))
            })
        };
        for attempt in 1..=max_attempts {
            let model_span = tracing::info_span!("model_call", turn, attempt);
            let result = self
                .start_turn(request, on_failover)
                .instrument(model_span)
                .await;
            match result {
                Ok(stream) => return Ok(stream),
                Err(error) if error.is_retryable() && attempt < max_attempts => {
                    emit(
                        events,
                        RuntimeEvent::ModelRetrying {
                            turn,
                            attempt,
                            max_attempts,
                            reason: error.retry_reason(),
                        },
                    )
                    .await?;
                    let backoff = self
                        .config
                        .retry_backoff_ms
                        .saturating_mul(1_u64 << attempt.saturating_sub(1).min(10));
                    tokio::select! {
                        _ = cancellation.cancelled() => {
                            return Err(RuntimeError::Cancelled);
                        }
                        _ = sleep(Duration::from_millis(backoff)) => {}
                    }
                }
                Err(error) => return Err(error.into()),
            }
        }
        unreachable!("max_model_retries always permits at least one model attempt")
    }

    async fn start_turn(
        &self,
        request: &mut ModelRequest,
        on_failover: &OnFailover<'_>,
    ) -> Result<ModelStream, ModelError> {
        match self.model.open(request.clone(), on_failover).await {
            Err(error) if error.is_context_limit() => {
                trim_history(&mut request.messages, 0);
                self.model.open(request.clone(), on_failover).await
            }
            result => result,
        }
    }
}

// Approximate one token per four characters plus framing for each message.
fn estimated_tokens(message: &Message) -> usize {
    let mut chars = message
        .content
        .as_deref()
        .unwrap_or_default()
        .chars()
        .count();
    if let Some(id) = &message.tool_call_id {
        chars += id.chars().count();
    }
    for call in &message.tool_calls {
        chars +=
            call.id.chars().count() + call.name.chars().count() + call.arguments.chars().count();
    }
    4 + chars.div_ceil(4)
}

fn trim_history(messages: &mut Vec<Message>, budget: usize) {
    // Pin both prompts and the newest assistant turn with all its tool results.
    let mut turns = messages
        .iter()
        .enumerate()
        .filter_map(|(i, message)| (message.role == Role::Assistant).then_some(i));
    let Some(first) = turns.next() else { return };
    let Some(mut keep) = turns.next_back() else {
        return;
    };
    let mut tokens = messages[..first]
        .iter()
        .chain(&messages[keep..])
        .map(estimated_tokens)
        .sum::<usize>();
    for start in turns.rev().chain([first]) {
        tokens += messages[start..keep]
            .iter()
            .map(estimated_tokens)
            .sum::<usize>();
        if tokens > budget {
            break;
        }
        keep = start;
    }
    messages.drain(first..keep);
}

async fn emit(
    events: &mpsc::Sender<RuntimeEvent>,
    event: RuntimeEvent,
) -> Result<(), RuntimeError> {
    events
        .send(event)
        .await
        .map_err(|_| RuntimeError::EventStreamClosed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::VecDeque, sync::Mutex};

    use async_trait::async_trait;
    use futures::stream;
    use r_runtime_model::{
        FallbackModelProvider, FallbackTarget, ModelError, ModelEvent, ModelProvider, ModelRequest,
        ModelResult, ModelStream, ToolCall,
    };
    use r_runtime_protocol::{PythonToolSpec, SandboxPolicy};
    use r_runtime_tools::{ToolError, ToolExecutor, ToolRegistry, ToolScheduler};
    use serde_json::{Value, json};
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    struct QueueProvider {
        turns: Mutex<VecDeque<ModelResult<Vec<ModelEvent>>>>,
        requests: Mutex<Vec<ModelRequest>>,
    }

    #[async_trait]
    impl ModelProvider for QueueProvider {
        async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
            self.requests.lock().unwrap().push(request);
            let events = self
                .turns
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| ModelError::Protocol("no fake response".into()))??;
            Ok(Box::pin(stream::iter(events.into_iter().map(Ok))))
        }
    }

    struct TestExecutor;

    #[async_trait]
    impl ToolExecutor for TestExecutor {
        async fn execute(
            &self,
            _tool: PythonToolSpec,
            call: ToolCall,
            _cancellation: CancellationToken,
        ) -> Result<Value, ToolError> {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            Ok(json!({"text": format!("content at {}", call.name)}))
        }
    }

    fn scheduler_with(timeout_ms: u64) -> ToolScheduler<TestExecutor> {
        let registry = ToolRegistry::new(vec![PythonToolSpec {
            name: "read_text".into(),
            import_path: "fixture.tools:read_text".into(),
            import_roots: vec!["/tmp".into()],
            description: "read a file".into(),
            input_schema: json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": false
            }),
            sandbox: SandboxPolicy {
                timeout_ms,
                ..SandboxPolicy::default()
            },
            parallel_safe: false,
        }])
        .unwrap();
        ToolScheduler::new(registry, Arc::new(TestExecutor), 2).unwrap()
    }

    fn scheduler() -> ToolScheduler<TestExecutor> {
        scheduler_with(SandboxPolicy::default().timeout_ms)
    }

    fn completed() -> ModelEvent {
        ModelEvent::Completed {
            finish_reason: None,
            usage: Some(r_runtime_model::TokenUsage {
                prompt_tokens: 11,
                completion_tokens: 7,
                total_tokens: 18,
            }),
        }
    }

    fn tool_turn(ids: &[&str]) -> Vec<ModelEvent> {
        let mut events = ids
            .iter()
            .map(|id| {
                ModelEvent::ToolCall(ToolCall {
                    id: (*id).into(),
                    name: "read_text".into(),
                    arguments: r#"{"path":"a.txt"}"#.into(),
                })
            })
            .collect::<Vec<_>>();
        events.push(completed());
        events
    }

    async fn run_queue(
        config: RuntimeConfig,
        turns: impl IntoIterator<Item = ModelResult<Vec<ModelEvent>>>,
    ) -> (RunResult, Vec<ModelRequest>, Vec<RuntimeEvent>) {
        let provider = Arc::new(QueueProvider {
            turns: Mutex::new(turns.into_iter().collect()),
            requests: Mutex::default(),
        });
        let runtime = AgentRuntime::new(provider.clone(), scheduler(), config);
        let (sender, mut receiver) = mpsc::channel(64);
        let result = runtime
            .run("read a.txt".into(), CancellationToken::new(), sender)
            .await
            .unwrap();
        let events = std::iter::from_fn(|| receiver.try_recv().ok()).collect();
        let requests = std::mem::take(&mut *provider.requests.lock().unwrap());
        (result, requests, events)
    }

    #[tokio::test]
    async fn system_prompt_precedes_the_user_message_when_configured() {
        for system_prompt in [None, Some("Be concise".to_owned())] {
            let mut expected = Vec::new();
            if system_prompt.is_some() {
                expected.push(Message::system("Be concise"));
            }
            expected.push(Message::user("read a.txt"));
            let config = RuntimeConfig {
                system_prompt,
                ..RuntimeConfig::default()
            };
            let (_, requests, _) = run_queue(config, [Ok(vec![completed()])]).await;
            assert_eq!(requests[0].messages, expected);
        }
    }

    #[tokio::test]
    async fn trims_oldest_turn_at_estimated_input_limit() {
        let config = RuntimeConfig {
            system_prompt: Some("Be concise".into()),
            max_context_tokens: 256,
            ..RuntimeConfig::default()
        };
        let mut first = tool_turn(&["old"]);
        first.insert(0, ModelEvent::TextDelta("x".repeat(1024)));
        let (result, requests, _) = run_queue(
            config,
            [
                Ok(first),
                Ok(tool_turn(&["a", "b"])),
                Ok(tool_turn(&["c"])),
                Ok(vec![completed()]),
            ],
        )
        .await;
        assert_eq!(result.text.len(), 1024);
        let messages = &requests[2].messages;
        assert_eq!(messages.len(), 5);
        assert_eq!(
            messages[..2],
            [Message::system("Be concise"), Message::user("read a.txt")]
        );
        for (i, id) in ["a", "b"].iter().enumerate() {
            assert_eq!(messages[2].tool_calls[i].id, *id);
            assert_eq!(messages[3 + i].tool_call_id.as_deref(), Some(*id));
        }
        assert_eq!(&requests[3].messages[..5], messages);
        assert_eq!(requests[3].messages.len(), 7);
    }

    #[tokio::test]
    async fn retries_context_error_with_only_the_latest_exchange() {
        let config = RuntimeConfig {
            max_turns: 3,
            ..RuntimeConfig::default()
        };
        let (result, requests, _) = run_queue(
            config,
            [
                Ok(tool_turn(&["old"])),
                Ok(tool_turn(&["new"])),
                Err(ModelError::Http {
                    status: 400,
                    message: "context_length_exceeded".into(),
                }),
                Ok(vec![completed()]),
            ],
        )
        .await;
        assert_eq!((result.turns, result.tool_calls), (3, 2));
        assert_eq!(requests.len(), 4);
        assert_eq!(requests[2].messages.len(), 5);
        assert_eq!(requests[3].messages[0], Message::user("read a.txt"));
        assert_eq!(requests[3].messages[1..], requests[2].messages[3..]);
    }

    #[tokio::test]
    async fn stream_errors_retry_once_only_before_output_and_only_for_context() {
        use r_runtime_model::MockModelProvider;
        let context = Err(ModelError::Protocol("maximum context length".into()));
        for (events, attempts) in [
            (vec![context.clone()], 2),
            (
                vec![Ok(ModelEvent::TextDelta("partial".into())), context],
                1,
            ),
            (vec![Err(ModelError::Transport("offline".into()))], 3),
        ] {
            let provider = Arc::new(MockModelProvider::with_results(events));
            let runtime =
                AgentRuntime::new(provider.clone(), scheduler(), RuntimeConfig::default());
            let (sender, _receiver) = mpsc::channel(8);
            let result = runtime
                .run("hello".into(), CancellationToken::new(), sender)
                .await;
            assert!(matches!(result, Err(RuntimeError::Model(_))));
            assert_eq!(provider.requests().len(), attempts);
        }
    }

    #[tokio::test]
    async fn retryable_model_error_retries_then_succeeds() {
        let config = RuntimeConfig {
            retry_backoff_ms: 0,
            ..RuntimeConfig::default()
        };
        let (result, requests, events) = run_queue(
            config,
            [
                Err(ModelError::Http {
                    status: 429,
                    message: "rate limited".into(),
                }),
                Ok(vec![ModelEvent::TextDelta("recovered".into()), completed()]),
            ],
        )
        .await;
        assert_eq!(result.text, "recovered");
        assert_eq!(requests.len(), 2);
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::ModelRetrying {
                turn: 1,
                attempt: 1,
                max_attempts: 3,
                reason,
            } if reason == "HTTP 429"
        )));
    }

    #[tokio::test]
    async fn non_retryable_model_error_fails_without_retrying() {
        let provider = Arc::new(QueueProvider {
            turns: Mutex::new(VecDeque::from([Err(ModelError::Http {
                status: 401,
                message: "unauthorized".into(),
            })])),
            requests: Mutex::default(),
        });
        let runtime = AgentRuntime::new(provider.clone(), scheduler(), RuntimeConfig::default());
        let (sender, mut receiver) = mpsc::channel(64);
        let result = runtime
            .run("read a.txt".into(), CancellationToken::new(), sender)
            .await;
        assert!(matches!(
            result,
            Err(RuntimeError::Model(ModelError::Http { status: 401, .. }))
        ));
        assert_eq!(provider.requests.lock().unwrap().len(), 1);
        let events: Vec<RuntimeEvent> = std::iter::from_fn(|| receiver.try_recv().ok()).collect();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::ModelRetrying { .. }))
        );
    }

    #[tokio::test]
    async fn model_retries_stop_at_max_model_retries() {
        let config = RuntimeConfig {
            max_model_retries: 1,
            retry_backoff_ms: 0,
            ..RuntimeConfig::default()
        };
        let provider = Arc::new(QueueProvider {
            turns: Mutex::new(VecDeque::from([
                Err(ModelError::Http {
                    status: 500,
                    message: "server error".into(),
                }),
                Err(ModelError::Http {
                    status: 503,
                    message: "unavailable".into(),
                }),
            ])),
            requests: Mutex::default(),
        });
        let runtime = AgentRuntime::new(provider.clone(), scheduler(), config);
        let (sender, mut receiver) = mpsc::channel(64);
        let result = runtime
            .run("read a.txt".into(), CancellationToken::new(), sender)
            .await;
        assert!(matches!(
            result,
            Err(RuntimeError::Model(ModelError::Http { status: 503, .. }))
        ));
        assert_eq!(provider.requests.lock().unwrap().len(), 2);
        let events: Vec<RuntimeEvent> = std::iter::from_fn(|| receiver.try_recv().ok()).collect();
        let retries = events
            .iter()
            .filter(|event| matches!(event, RuntimeEvent::ModelRetrying { .. }))
            .count();
        assert_eq!(retries, 1);
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::ModelRetrying {
                attempt: 1,
                max_attempts: 2,
                ..
            }
        )));
    }

    #[tokio::test]
    async fn tool_timeout_is_reported_to_model_and_run_continues() {
        let provider = Arc::new(QueueProvider {
            turns: Mutex::new(VecDeque::from([
                Ok(tool_turn(&["slow"])),
                Ok(vec![ModelEvent::TextDelta("recovered".into()), completed()]),
            ])),
            requests: Mutex::default(),
        });
        let runtime = AgentRuntime::new(
            provider.clone(),
            scheduler_with(5),
            RuntimeConfig::default(),
        );
        let (sender, mut receiver) = mpsc::channel(64);
        let result = runtime
            .run("read a.txt".into(), CancellationToken::new(), sender)
            .await
            .unwrap();
        assert_eq!(result.text, "recovered");
        assert_eq!(result.tool_calls, 1);
        let requests = std::mem::take(&mut *provider.requests.lock().unwrap());
        assert_eq!(requests.len(), 2);
        let tool_message = requests[1].messages.last().unwrap();
        assert_eq!(tool_message.tool_call_id.as_deref(), Some("slow"));
        let content: Value =
            serde_json::from_str(tool_message.content.as_deref().unwrap()).unwrap();
        assert_eq!(content["error"]["type"], "tool_timeout");
        let events: Vec<RuntimeEvent> = std::iter::from_fn(|| receiver.try_recv().ok()).collect();
        assert!(
            events
                .iter()
                .any(|event| matches!(event, RuntimeEvent::ToolFinished { .. }))
        );
    }

    #[tokio::test]
    async fn provider_failover_emits_event_and_uses_next_model() {
        let primary = Arc::new(QueueProvider {
            turns: Mutex::new(VecDeque::from([Err(ModelError::Http {
                status: 429,
                message: "rate limited".into(),
            })])),
            requests: Mutex::default(),
        });
        let backup = Arc::new(QueueProvider {
            turns: Mutex::new(VecDeque::from([Ok(vec![
                ModelEvent::TextDelta("from backup".into()),
                completed(),
            ])])),
            requests: Mutex::default(),
        });
        let provider = Arc::new(
            FallbackModelProvider::new(vec![
                FallbackTarget {
                    name: "primary".into(),
                    model: "model-a".into(),
                    provider: primary.clone() as Arc<dyn ModelProvider>,
                },
                FallbackTarget {
                    name: "backup".into(),
                    model: "model-b".into(),
                    provider: backup.clone() as Arc<dyn ModelProvider>,
                },
            ])
            .unwrap(),
        );
        let runtime = AgentRuntime::new(provider, scheduler(), RuntimeConfig::default());
        let (sender, mut receiver) = mpsc::channel(64);
        let result = runtime
            .run("read a.txt".into(), CancellationToken::new(), sender)
            .await
            .unwrap();
        assert_eq!(result.text, "from backup");
        assert_eq!(primary.requests.lock().unwrap().len(), 1);
        assert_eq!(backup.requests.lock().unwrap().len(), 1);
        assert_eq!(
            backup.requests.lock().unwrap()[0].model.as_deref(),
            Some("model-b")
        );
        let events: Vec<RuntimeEvent> = std::iter::from_fn(|| receiver.try_recv().ok()).collect();
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::ProviderFailedOver {
                turn: 1,
                from_provider,
                to_provider,
                reason,
            } if from_provider == "primary" && to_provider == "backup" && reason == "HTTP 429"
        )));
    }

    #[tokio::test]
    async fn rust_owned_loop_runs_tool_and_resumes_model() {
        let (result, requests, events) = run_queue(
            RuntimeConfig::default(),
            [
                Ok(tool_turn(&["call_1"])),
                Ok(vec![ModelEvent::TextDelta("summary".into()), completed()]),
            ],
        )
        .await;
        assert_eq!(result.text, "summary");
        assert_eq!(result.turns, 2);
        assert_eq!(result.tool_calls, 1);
        assert_eq!(requests.len(), 2);
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::ToolStarted { tool_call_id, .. } if tool_call_id == "call_1"
        )));
        assert!(matches!(
            events.last(),
            Some(RuntimeEvent::RunCompleted { .. })
        ));
        let finished_turns = events
            .iter()
            .filter_map(|event| match event {
                RuntimeEvent::ModelFinished {
                    duration_ms, usage, ..
                } => Some((*duration_ms, usage)),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(finished_turns.len(), 2);
        assert!(finished_turns.iter().all(|(duration, _)| *duration > 0));
        assert_eq!(finished_turns[1].1.as_ref().unwrap().total_tokens, 18);
        let finished_tool = events
            .iter()
            .find_map(|event| match event {
                RuntimeEvent::ToolFinished { duration_ms, .. } => Some(*duration_ms),
                _ => None,
            })
            .unwrap();
        assert!(finished_tool >= 10);
    }
}
