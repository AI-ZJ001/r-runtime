use std::sync::Arc;

use futures::StreamExt;
use r_runtime_model::{Message, ModelEvent, ModelProvider, ModelRequest, ToolCall};
use r_runtime_protocol::{RunResult, RuntimeConfig, RuntimeEvent};
use r_runtime_tools::{ToolError, ToolExecutor, ToolScheduler};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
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
        let result = self.run_inner(prompt, cancellation, events.clone()).await;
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

        let mut conversation_bytes = prompt.len() + system_prompt.map_or(0, str::len);
        let mut messages = Vec::new();
        if let Some(system) = system_prompt {
            messages.push(Message::system(system));
        }
        messages.push(Message::user(prompt));
        let mut final_text = String::new();
        let mut tool_call_count = 0_u32;

        for turn in 1..=self.config.max_turns {
            if cancellation.is_cancelled() {
                return Err(RuntimeError::Cancelled);
            }
            emit(&events, RuntimeEvent::ModelStarted { turn }).await?;
            let request = ModelRequest {
                model: Some(self.config.model.clone()),
                messages: messages.clone(),
                tools: self.scheduler.registry().model_definitions(),
                temperature: self.config.temperature,
                max_tokens: self.config.max_tokens,
            };
            let mut stream = tokio::select! {
                _ = cancellation.cancelled() => return Err(RuntimeError::Cancelled),
                result = self.model.stream(request) => result?,
            };

            let mut turn_text = String::new();
            let mut tool_calls = Vec::<ToolCall>::new();
            let mut completed = false;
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
                    ModelEvent::Completed { .. } => {
                        completed = true;
                    }
                }
            }
            if !completed {
                return Err(RuntimeError::IncompleteModelStream);
            }
            final_text.push_str(&turn_text);

            if tool_calls.is_empty() {
                messages.push(Message::assistant(turn_text.clone()));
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
            messages.push(assistant);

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
                results = self.scheduler.execute_batch(tool_calls, cancellation.child_token()) => results?,
            };
            for (call, result) in results {
                let content = match result {
                    Ok(value) => {
                        serde_json::to_string(&value).unwrap_or_else(|_| "null".to_owned())
                    }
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
                messages.push(Message::tool_result(call.id.clone(), content));
                emit(
                    &events,
                    RuntimeEvent::ToolFinished {
                        tool_call_id: call.id,
                        name: call.name,
                    },
                )
                .await?;
            }
        }
        Err(RuntimeError::TurnLimit(self.config.max_turns))
    }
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
        ModelError, ModelEvent, ModelProvider, ModelRequest, ModelResult, ModelStream, ToolCall,
    };
    use r_runtime_protocol::{PythonToolSpec, SandboxPolicy};
    use r_runtime_tools::{ToolError, ToolExecutor, ToolRegistry, ToolScheduler};
    use serde_json::{Value, json};
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;

    struct QueueProvider {
        turns: Mutex<VecDeque<Vec<ModelEvent>>>,
        requests: Mutex<Vec<ModelRequest>>,
    }

    #[async_trait]
    impl ModelProvider for QueueProvider {
        async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
            self.requests.lock().unwrap().push(request);
            let events = self
                .turns
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| ModelError::Protocol("no fake response".into()))?;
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
            Ok(json!({"text": format!("content at {}", call.name)}))
        }
    }

    #[tokio::test]
    async fn system_prompt_precedes_the_user_message_when_configured() {
        for system_prompt in [None, Some("Be concise".to_owned())] {
            let provider = Arc::new(QueueProvider {
                turns: Mutex::new(VecDeque::from([vec![ModelEvent::Completed {
                    finish_reason: None,
                    usage: None,
                }]])),
                requests: Mutex::default(),
            });
            let scheduler = ToolScheduler::new(
                ToolRegistry::new(vec![]).unwrap(),
                Arc::new(TestExecutor),
                1,
            )
            .unwrap();
            let mut expected = Vec::new();
            if system_prompt.is_some() {
                expected.push(Message::system("Be concise"));
            }
            expected.push(Message::user("hello"));
            let config = RuntimeConfig {
                system_prompt,
                ..RuntimeConfig::default()
            };
            let runtime = AgentRuntime::new(provider.clone(), scheduler, config);
            let (sender, _receiver) = mpsc::channel(8);
            runtime
                .run("hello".into(), CancellationToken::new(), sender)
                .await
                .unwrap();
            assert_eq!(provider.requests.lock().unwrap()[0].messages, expected);
        }
    }

    #[tokio::test]
    async fn rust_owned_loop_runs_tool_and_resumes_model() {
        let provider = Arc::new(QueueProvider {
            turns: Mutex::new(VecDeque::from([
                vec![
                    ModelEvent::ToolCall(ToolCall {
                        id: "call_1".into(),
                        name: "read_text".into(),
                        arguments: r#"{"path":"a.txt"}"#.into(),
                    }),
                    ModelEvent::Completed {
                        finish_reason: Some("tool_calls".into()),
                        usage: None,
                    },
                ],
                vec![
                    ModelEvent::TextDelta("summary".into()),
                    ModelEvent::Completed {
                        finish_reason: Some("stop".into()),
                        usage: None,
                    },
                ],
            ])),
            requests: Mutex::new(Vec::new()),
        });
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
            sandbox: SandboxPolicy::default(),
            parallel_safe: false,
        }])
        .unwrap();
        let scheduler = ToolScheduler::new(registry, Arc::new(TestExecutor), 2).unwrap();
        let runtime = AgentRuntime::new(provider.clone(), scheduler, RuntimeConfig::default());
        let (sender, mut receiver) = mpsc::channel(16);
        let result = runtime
            .run("read a.txt".into(), CancellationToken::new(), sender)
            .await
            .unwrap();
        let events = std::iter::from_fn(|| receiver.try_recv().ok()).collect::<Vec<_>>();

        assert_eq!(result.text, "summary");
        assert_eq!(result.turns, 2);
        assert_eq!(result.tool_calls, 1);
        assert_eq!(provider.requests.lock().unwrap().len(), 2);
        assert!(events.iter().any(|event| matches!(
            event,
            RuntimeEvent::ToolStarted { tool_call_id, .. } if tool_call_id == "call_1"
        )));
        assert!(matches!(
            events.last(),
            Some(RuntimeEvent::RunCompleted { .. })
        ));
    }
}
