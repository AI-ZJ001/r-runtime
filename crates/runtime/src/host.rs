use std::sync::Arc;

use pyo3::{exceptions::PyValueError, prelude::*};
use pyo3_async_runtimes::TaskLocals;
use r_runtime_model::{ToolCall, ToolDefinition};
use r_runtime_tools::{SourceTool, ToolError, ToolSource};
use serde_json::Value;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio_util::sync::CancellationToken;

#[derive(FromPyObject)]
pub struct Registration {
    trusted: bool,
    definition_json: String,
    parallel_safe: bool,
    timeout_ms: u64,
    output_limit_bytes: usize,
    start: Py<PyAny>,
}

pub struct HostTool {
    tool: SourceTool,
    limit: usize,
    start: Py<PyAny>,
}

impl HostTool {
    pub fn new(reg: Registration) -> PyResult<Arc<Self>> {
        if !reg.trusted {
            return Err(PyValueError::new_err(
                "unsandboxed HostTool requires trusted=True",
            ));
        }
        if !(1..=16 * 1024 * 1024).contains(&reg.output_limit_bytes) {
            return Err(PyValueError::new_err("invalid HostTool output limit"));
        }
        let definition: ToolDefinition = serde_json::from_str(&reg.definition_json)
            .map_err(|_| PyValueError::new_err("invalid HostTool definition"))?;
        Ok(Arc::new(Self {
            tool: SourceTool {
                original_name: definition.name.clone(),
                definition,
                timeout_ms: reg.timeout_ms,
                parallel_safe: reg.parallel_safe,
            },
            limit: reg.output_limit_bytes,
            start: reg.start,
        }))
    }
}

// JoinSet tasks do not inherit the parent task's asyncio locals. Bind each
// source to its run so concurrent runs can even use different loops.
pub struct HostSource {
    pub host: Arc<HostTool>,
    pub locals: TaskLocals,
    pub slots: Arc<Semaphore>,
}

// Python holds this permit until the callback actually returns. The scheduler
// may already have stopped waiting for a timed-out thread or coroutine.
#[pyclass(frozen)]
struct HostSlot {
    _permit: OwnedSemaphorePermit,
}

// Dropping the Rust future alone does not cancel the asyncio task.
struct PendingCall {
    locals: TaskLocals,
    invocation: Option<Py<PyAny>>,
}

impl Drop for PendingCall {
    fn drop(&mut self) {
        if let Some(invocation) = self.invocation.take() {
            Python::try_attach(|py| -> PyResult<()> {
                let cancel = invocation.into_bound(py).getattr("cancel")?;
                self.locals
                    .event_loop(py)
                    .call_method1("call_soon_threadsafe", (cancel,))?;
                Ok(())
            });
        }
    }
}

#[async_trait::async_trait]
impl ToolSource for HostSource {
    async fn list(&self) -> Result<Vec<SourceTool>, ToolError> {
        Ok(vec![self.host.tool.clone()])
    }

    async fn call(
        &self,
        name: &str,
        _call: ToolCall,
        arguments: Value,
        _cancellation: CancellationToken,
    ) -> Result<Value, ToolError> {
        // The scheduler drops this future on cancellation or timeout, including
        // while waiting for a previous callback to release its slot.
        if !arguments.is_object() {
            return Err(ToolError::InvalidCall(
                "HostTool requires a JSON object".into(),
            ));
        }
        let permit = self
            .slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| failed(name))?;
        let arguments_json = arguments.to_string();
        let result = invoke(&self.locals, |py| {
            let invocation = self.host.start.bind(py).call0()?;
            let slot = Py::new(py, HostSlot { _permit: permit })?;
            let coroutine = invocation.call_method1("run", (arguments_json, slot))?;
            Ok((invocation, coroutine))
        })
        .await;
        let (status, encoded): (String, String) = result
            .and_then(|result| Python::attach(|py| result.extract(py)))
            .map_err(|_| failed(name))?;
        decode(name, &status, &encoded, self.host.limit)
    }
}

async fn invoke(
    locals: &TaskLocals,
    start: impl for<'py> FnOnce(Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
) -> PyResult<Py<PyAny>> {
    let (mut guard, result) = Python::attach(|py| -> PyResult<_> {
        let (invocation, coroutine) = start(py)?;
        let future = pyo3_async_runtimes::into_future_with_locals(locals, coroutine)?;
        Ok((
            PendingCall {
                locals: locals.clone(),
                invocation: Some(invocation.unbind()),
            },
            future,
        ))
    })?;
    let result = result.await;
    guard.invocation = None;
    result
}

pub struct ToolHooks {
    callbacks: Py<PyAny>,
    locals: TaskLocals,
}

impl ToolHooks {
    pub fn new(callbacks: Py<PyAny>, locals: TaskLocals) -> Self {
        Self { callbacks, locals }
    }

    async fn run(
        &self,
        call: &ToolCall,
        arguments: &Value,
        finished: Option<(&Result<Value, ToolError>, u64)>,
    ) -> PyResult<Option<String>> {
        let invocation = Python::attach(|py| {
            self.callbacks
                .call_method1(py, "start", (finished.is_some(),))
        })?;
        if Python::attach(|py| invocation.is_none(py)) {
            return Ok(None);
        }

        let mut data = serde_json::json!({
            "tool_call_id": call.id, "name": call.name, "arguments": arguments,
        });
        if let Some((result, duration_ms)) = finished {
            data["duration_ms"] = duration_ms.into();
            data["output"] = result.as_ref().ok().cloned().unwrap_or(Value::Null);
            data["error"] = serde_json::json!(result.as_ref().err().map(ToolError::failure));
        }
        let encoded = data.to_string();
        let result = invoke(&self.locals, |py| {
            let invocation = invocation.into_bound(py);
            let coroutine = invocation.call_method1("run", (encoded,))?;
            Ok((invocation, coroutine))
        })
        .await?;
        Python::attach(|py| result.extract(py))
    }
}

#[async_trait::async_trait]
impl r_runtime_tools::ToolHooks for ToolHooks {
    async fn before(&self, call: &ToolCall, arguments: &Value) -> Result<(), ToolError> {
        match self.run(call, arguments, None).await {
            Ok(None) => Ok(()),
            denial => Err(ToolError::Denied {
                tool: call.name.clone(),
                reason: denial
                    .ok()
                    .flatten()
                    .unwrap_or_else(|| "approval failed".into()),
            }),
        }
    }

    async fn after(
        &self,
        call: &ToolCall,
        arguments: &Value,
        result: &Result<Value, ToolError>,
        duration_ms: u64,
    ) {
        if !matches!(
            self.run(call, arguments, Some((result, duration_ms))).await,
            Ok(None)
        ) {
            // The tool may already have committed side effects. Do not invite a retry.
            tracing::warn!("after_tool_call callback failed");
        }
    }
}

fn failed(name: &str) -> ToolError {
    ToolError::Execution {
        tool: name.into(),
        message: "host callback failed".into(),
    }
}

fn decode(name: &str, status: &str, encoded: &str, limit: usize) -> Result<Value, ToolError> {
    match status {
        "cancelled" => Err(ToolError::Cancelled(name.into())),
        "overflow" => Err(ToolError::Execution {
            tool: name.into(),
            message: "host callback exceeded output_limit_bytes".into(),
        }),
        "ok" if encoded.len() <= limit => serde_json::from_str(encoded).map_err(|_| failed(name)),
        _ => Err(failed(name)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_results_are_bounded_in_utf8_bytes_and_redacted() {
        assert_eq!(decode("f", "ok", r#""é""#, 4).unwrap(), "é");
        for (status, raw) in [
            ("ok", r#""é""#),
            ("ok", "bad"),
            ("error", "private"),
            ("overflow", "private"),
        ] {
            let err = decode("f", status, raw, 3).unwrap_err();
            assert!(matches!(err, ToolError::Execution { .. }));
            assert!(!err.to_string().contains(raw));
        }
        assert!(matches!(
            decode("f", "cancelled", "", 1),
            Err(ToolError::Cancelled(_))
        ));
    }
}
