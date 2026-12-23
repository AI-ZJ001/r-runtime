use pyo3::{exceptions::PyStopAsyncIteration, prelude::*};
use r_runtime_model::{
    ModelError, ModelEvent, ModelProvider, ModelRequest, ModelResult, ModelStream, TokenUsage,
    ToolCall,
};
use serde_json::Value;

pub struct PythonModelProvider {
    adapter: Py<PyAny>,
}

impl PythonModelProvider {
    pub fn new(adapter: Py<PyAny>) -> Self {
        Self { adapter }
    }
}

fn safe_exception_name(py: Python<'_>, error: &PyErr) -> Option<String> {
    let name = error.get_type(py).name().ok()?.to_str().ok()?.to_owned();
    let first = *name.as_bytes().first()?;
    if (first.is_ascii_alphabetic() || first == b'_')
        && name.len() <= 128
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        Some(name)
    } else {
        None
    }
}

fn adapter_error(error: &PyErr) -> ModelError {
    // Keep exception details private, including credentials in SDK errors.
    if ModelError::looks_like_context_limit(&error.to_string()) {
        return ModelError::Protocol("context length exceeded".into());
    }
    let name = Python::attach(|py| safe_exception_name(py, error));
    let detail = match name {
        Some(name) => format!("Python model adapter raised {name}"),
        None => "Python model adapter raised an exception".into(),
    };
    ModelError::Transport(detail)
}

#[async_trait::async_trait]
impl ModelProvider for PythonModelProvider {
    async fn stream(&self, request: ModelRequest) -> ModelResult<ModelStream> {
        let request_json = serde_json::to_string(&request)
            .map_err(|_| ModelError::Protocol("could not encode model request".into()))?;
        let iterator = Python::attach(|py| {
            self.adapter
                .bind(py)
                .call_method1("stream", (request_json,))
                .map(Bound::unbind)
        })
        .map_err(|error| adapter_error(&error))?;

        let events = async_stream::try_stream! {
            loop {
                let next = Python::attach(|py| {
                    let awaitable = iterator.bind(py).call_method0("__anext__")?;
                    pyo3_async_runtimes::tokio::into_future(awaitable)
                })
                .map_err(|error| adapter_error(&error))?;

                let event = match next.await {
                    Ok(event) => event,
                    Err(error) => {
                        let is_stop = Python::attach(|py| {
                            error.is_instance_of::<PyStopAsyncIteration>(py)
                        });
                        if is_stop {
                            break;
                        }
                        Err(adapter_error(&error))?
                    }
                };
                let encoded = Python::attach(|py| event.bind(py).extract::<String>())
                    .map_err(|_| ModelError::Protocol(
                        "Python model adapter must yield JSON event strings".into(),
                    ))?;
                let event = parse_event(&encoded)?;
                let completed = matches!(event, ModelEvent::Completed { .. });
                yield event;
                if completed {
                    break;
                }
            }
        };
        Ok(Box::pin(events))
    }
}

fn parse_event(raw: &str) -> ModelResult<ModelEvent> {
    let value: Value = serde_json::from_str(raw)
        .map_err(|_| ModelError::Protocol("Python model event is invalid JSON".into()))?;
    match value.get("type").and_then(Value::as_str) {
        Some(kind @ ("text_delta" | "reasoning_delta")) => value
            .get("text")
            .and_then(Value::as_str)
            .map(|text| match kind {
                "reasoning_delta" => ModelEvent::ReasoningDelta(text.to_owned()),
                _ => ModelEvent::TextDelta(text.to_owned()),
            })
            .ok_or_else(|| ModelError::Protocol(format!("{kind} requires text"))),
        Some("tool_call") => {
            let id = string_field(&value, "id")?;
            let name = string_field(&value, "name")?;
            let arguments = string_field(&value, "arguments")?;
            Ok(ModelEvent::ToolCall(ToolCall {
                id,
                name,
                arguments,
            }))
        }
        Some("completed") => {
            let finish_reason = value
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let usage = value
                .get("usage")
                .filter(|usage| !usage.is_null())
                .cloned()
                .map(serde_json::from_value::<TokenUsage>)
                .transpose()
                .map_err(|_| ModelError::Protocol("invalid token usage".into()))?;
            Ok(ModelEvent::Completed {
                finish_reason,
                usage,
            })
        }
        _ => Err(ModelError::Protocol(
            "unknown Python model event type".into(),
        )),
    }
}

fn string_field(value: &Value, name: &str) -> ModelResult<String> {
    value
        .get(name)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| ModelError::Protocol(format!("tool_call requires {name}")))
}
