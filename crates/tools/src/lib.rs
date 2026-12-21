use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use jsonschema::validator_for;
use r_runtime_model::{ToolCall, ToolDefinition};
use r_runtime_protocol::PythonToolSpec;
use serde_json::Value;
use thiserror::Error;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Error)]
pub enum ToolError {
    #[error("tool registration is invalid: {0}")]
    InvalidRegistration(String),
    #[error("tool call is invalid: {0}")]
    InvalidCall(String),
    #[error("tool `{0}` is not registered")]
    UnknownTool(String),
    #[error("tool `{0}` timed out. Check SandboxPolicy.timeout_ms and the work requested")]
    Timeout(String),
    #[error("tool `{0}` was cancelled")]
    Cancelled(String),
    #[error("could not launch tool `{tool}`: {message}")]
    WorkerFailedToStart { tool: String, message: String },
    #[error("tool `{tool}` failed: {message}")]
    Execution { tool: String, message: String },
    #[error("tool task failed: {0}")]
    Join(String),
}

#[async_trait]
pub trait ToolExecutor: Send + Sync + 'static {
    async fn execute(
        &self,
        tool: PythonToolSpec,
        call: ToolCall,
        cancellation: CancellationToken,
    ) -> Result<Value, ToolError>;
}

#[derive(Clone)]
pub struct ToolRegistry {
    entries: Arc<HashMap<String, PythonToolSpec>>,
}

impl ToolRegistry {
    pub fn new(specs: Vec<PythonToolSpec>) -> Result<Self, ToolError> {
        let mut entries = HashMap::with_capacity(specs.len());
        for spec in specs {
            validate_spec(&spec)?;
            if entries.insert(spec.name.clone(), spec).is_some() {
                return Err(ToolError::InvalidRegistration(
                    "duplicate tool name".to_owned(),
                ));
            }
        }
        Ok(Self {
            entries: Arc::new(entries),
        })
    }

    pub fn get(&self, name: &str) -> Result<&PythonToolSpec, ToolError> {
        self.entries
            .get(name)
            .ok_or_else(|| ToolError::UnknownTool(name.to_owned()))
    }

    pub fn model_definitions(&self) -> Vec<ToolDefinition> {
        let mut tools: Vec<_> = self
            .entries
            .values()
            .map(|spec| ToolDefinition {
                name: spec.name.clone(),
                description: spec.description.clone(),
                parameters: spec.input_schema.clone(),
            })
            .collect();
        tools.sort_by(|a, b| a.name.cmp(&b.name));
        tools
    }

    pub fn validate_call(&self, call: &ToolCall) -> Result<(PythonToolSpec, Value), ToolError> {
        if call.id.is_empty() || call.id.len() > 256 {
            return Err(ToolError::InvalidCall(
                "tool call ID must contain 1 to 256 bytes".to_owned(),
            ));
        }
        if call.arguments.len() > 1024 * 1024 {
            return Err(ToolError::InvalidCall(
                "tool arguments exceed 1 MiB".to_owned(),
            ));
        }
        let spec = self.get(&call.name)?.clone();
        let arguments: Value = serde_json::from_str(&call.arguments)
            .map_err(|_| ToolError::InvalidCall("arguments are not valid JSON".to_owned()))?;
        let validator = validator_for(&spec.input_schema)
            .map_err(|_| ToolError::InvalidRegistration("invalid input schema".to_owned()))?;
        if validator.is_valid(&arguments) {
            Ok((spec, arguments))
        } else {
            Err(ToolError::InvalidCall(format!(
                "arguments do not match the schema for `{}`",
                call.name
            )))
        }
    }
}

fn validate_spec(spec: &PythonToolSpec) -> Result<(), ToolError> {
    if spec.name.is_empty()
        || spec.name.len() > 128
        || !spec
            .name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(ToolError::InvalidRegistration(
            "tool name must match [A-Za-z0-9_-]{1,128}".to_owned(),
        ));
    }
    if spec.import_path.len() > 1024 || spec.import_path.split_once(':').is_none() {
        return Err(ToolError::InvalidRegistration(
            "tool import_path must be module.path:function".to_owned(),
        ));
    }
    if spec.sandbox.timeout_ms == 0 || spec.sandbox.timeout_ms > 10 * 60 * 1000 {
        return Err(ToolError::InvalidRegistration(
            "tool timeout must be between 1 ms and 10 minutes".to_owned(),
        ));
    }
    if spec.sandbox.output_limit_bytes == 0 || spec.sandbox.output_limit_bytes > 16 * 1024 * 1024 {
        return Err(ToolError::InvalidRegistration(
            "tool output limit must be between 1 byte and 16 MiB".to_owned(),
        ));
    }
    validator_for(&spec.input_schema)
        .map_err(|_| ToolError::InvalidRegistration("invalid input schema".to_owned()))?;
    Ok(())
}

pub struct ToolScheduler<E> {
    registry: ToolRegistry,
    executor: Arc<E>,
    permits: Arc<Semaphore>,
    max_concurrency: usize,
}

impl<E: ToolExecutor> ToolScheduler<E> {
    pub fn new(
        registry: ToolRegistry,
        executor: Arc<E>,
        max_concurrency: usize,
    ) -> Result<Self, ToolError> {
        if !(1..=1024).contains(&max_concurrency) {
            return Err(ToolError::InvalidRegistration(
                "max_concurrency must be between 1 and 1024".to_owned(),
            ));
        }
        Ok(Self {
            registry,
            executor,
            permits: Arc::new(Semaphore::new(max_concurrency)),
            max_concurrency,
        })
    }

    pub fn registry(&self) -> &ToolRegistry {
        &self.registry
    }

    #[tracing::instrument(skip(self, calls, cancellation), fields(call_count = calls.len(), max_concurrency = self.max_concurrency))]
    pub async fn execute_batch(
        &self,
        calls: Vec<ToolCall>,
        cancellation: CancellationToken,
    ) -> Result<Vec<(ToolCall, Result<Value, ToolError>)>, ToolError> {
        Ok(self
            .execute_batch_timed(calls, cancellation)
            .await?
            .into_iter()
            .map(|(call, result, _)| (call, result))
            .collect())
    }

    #[tracing::instrument(skip(self, calls, cancellation), fields(call_count = calls.len(), max_concurrency = self.max_concurrency))]
    pub async fn execute_batch_timed(
        &self,
        calls: Vec<ToolCall>,
        cancellation: CancellationToken,
    ) -> Result<Vec<(ToolCall, Result<Value, ToolError>, u64)>, ToolError> {
        let mut results = Vec::with_capacity(calls.len());
        let mut pending = JoinSet::<(usize, ToolCall, Result<Value, ToolError>, u64)>::new();
        let mut parallel_results = Vec::<(usize, ToolCall, Result<Value, ToolError>, u64)>::new();

        for (index, call) in calls.into_iter().enumerate() {
            let spec = match self.registry.validate_call(&call) {
                Ok((spec, _)) => spec,
                Err(error) => {
                    results.push((index, call, Err(error), 0));
                    continue;
                }
            };
            if !spec.parallel_safe {
                drain_parallel(&mut pending, &mut parallel_results).await?;
                let start = Instant::now();
                let result = self
                    .execute_one(spec, call.clone(), cancellation.child_token())
                    .await;
                let (result, _) = result;
                results.push((index, call, result, start.elapsed().as_millis() as u64));
                continue;
            }

            let call_started = Instant::now();
            while pending.len() >= self.max_concurrency {
                if let Some(joined) = pending.join_next().await {
                    parallel_results.push(joined.map_err(|e| ToolError::Join(e.to_string()))?);
                }
            }

            let permit = Arc::clone(&self.permits)
                .acquire_owned()
                .await
                .map_err(|e| ToolError::Join(e.to_string()))?;
            let executor = Arc::clone(&self.executor);
            let token = cancellation.child_token();
            pending.spawn(async move {
                let _permit = permit;
                let result = execute_call(executor.as_ref(), spec, call.clone(), token).await;
                let elapsed_ms = call_started.elapsed().as_millis() as u64;
                (index, call, result, elapsed_ms)
            });
        }
        drain_parallel(&mut pending, &mut parallel_results).await?;
        results.extend(parallel_results);
        results.sort_by_key(|(index, _, _, _)| *index);
        Ok(results
            .into_iter()
            .map(|(_, call, result, elapsed_ms)| (call, result, elapsed_ms))
            .collect())
    }

    #[tracing::instrument(skip(self, spec, call, cancellation), fields(tool = %spec.name, tool_call_id = %call.id))]
    async fn execute_one(
        &self,
        spec: PythonToolSpec,
        call: ToolCall,
        cancellation: CancellationToken,
    ) -> (Result<Value, ToolError>, u64) {
        let permit = match Arc::clone(&self.permits).acquire_owned().await {
            Ok(permit) => permit,
            Err(error) => return (Err(ToolError::Join(error.to_string())), 0),
        };
        let start = Instant::now();
        let result = execute_call(self.executor.as_ref(), spec, call, cancellation).await;
        drop(permit);
        (result, start.elapsed().as_millis() as u64)
    }
}

#[tracing::instrument(skip(executor, spec, call, cancellation), fields(tool = %spec.name, tool_call_id = %call.id))]
async fn execute_call<E: ToolExecutor>(
    executor: &E,
    spec: PythonToolSpec,
    call: ToolCall,
    cancellation: CancellationToken,
) -> Result<Value, ToolError> {
    let name = spec.name.clone();
    let deadline = Duration::from_millis(spec.sandbox.timeout_ms);
    tokio::select! {
        // Draining a cancelled batch must not start queued calls.
        biased;
        _ = cancellation.cancelled() => Err(ToolError::Cancelled(name)),
        result = timeout(deadline, executor.execute(spec, call, cancellation.clone())) => {
            result.map_err(|_| ToolError::Timeout(name))?
        }
    }
}

async fn drain_parallel(
    pending: &mut JoinSet<(usize, ToolCall, Result<Value, ToolError>, u64)>,
    completed: &mut Vec<(usize, ToolCall, Result<Value, ToolError>, u64)>,
) -> Result<(), ToolError> {
    while let Some(result) = pending.join_next().await {
        completed.push(result.map_err(|e| ToolError::Join(e.to_string()))?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn spec() -> PythonToolSpec {
        PythonToolSpec {
            name: "read_text".into(),
            import_path: "fixture.tools:read_text".into(),
            import_roots: vec![],
            description: "read a file".into(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": false
            }),
            sandbox: Default::default(),
            parallel_safe: false,
        }
    }

    #[derive(Default)]
    struct Recorder {
        events: Mutex<Vec<(String, bool)>>,
    }

    #[async_trait]
    impl ToolExecutor for Recorder {
        async fn execute(
            &self,
            _tool: PythonToolSpec,
            call: ToolCall,
            _cancellation: CancellationToken,
        ) -> Result<Value, ToolError> {
            self.events.lock().unwrap().push((call.id.clone(), true));
            // Let the second call finish first to exercise result ordering.
            let delay = if call.id == "0" { 40 } else { 10 };
            tokio::time::sleep(Duration::from_millis(delay)).await;
            self.events.lock().unwrap().push((call.id.clone(), false));
            Ok(Value::String(call.id))
        }
    }

    async fn record_batch(names: &[&str]) -> Vec<(String, bool)> {
        let registry = ToolRegistry::new(vec![
            PythonToolSpec {
                parallel_safe: true,
                ..spec()
            },
            PythonToolSpec {
                name: "serial".into(),
                ..spec()
            },
        ])
        .unwrap();
        let recorder = Arc::new(Recorder::default());
        let scheduler = ToolScheduler::new(registry, recorder.clone(), 2).unwrap();
        let calls = names
            .iter()
            .enumerate()
            .map(|(i, name)| ToolCall {
                id: i.to_string(),
                name: (*name).into(),
                arguments: r#"{"path":"a.txt"}"#.into(),
            })
            .collect();
        let results = scheduler
            .execute_batch_timed(calls, CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(results.len(), names.len());
        for (i, (call, result, elapsed_ms)) in results.into_iter().enumerate() {
            assert_eq!(call.id, i.to_string());
            assert_eq!(result.unwrap(), call.id);
            assert!(elapsed_ms >= 10);
        }
        recorder.events.lock().unwrap().clone()
    }

    #[tokio::test]
    async fn parallel_calls_overlap_up_to_the_concurrency_limit() {
        let events = record_batch(&["read_text"; 6]).await;
        let mut active = 0;
        let mut peak = 0;
        for (_, started) in events {
            active += if started { 1 } else { -1 };
            peak = peak.max(active);
        }
        assert_eq!(peak, 2);
        assert_eq!(active, 0);
    }

    #[tokio::test]
    async fn serial_call_separates_parallel_groups() {
        let events =
            record_batch(&["read_text", "read_text", "serial", "read_text", "read_text"]).await;
        assert!(events[..4].iter().all(|(id, _)| id == "0" || id == "1"));
        assert_eq!(events[4..6], [("2".into(), true), ("2".into(), false)]);
        assert!(events[6..].iter().all(|(id, _)| id == "3" || id == "4"));
    }

    #[test]
    fn validates_tool_names_and_json_schema() {
        let registry = ToolRegistry::new(vec![spec()]).unwrap();
        let call = ToolCall {
            id: "call_1".into(),
            name: "read_text".into(),
            arguments: r#"{"path":"a.txt"}"#.into(),
        };
        assert!(registry.validate_call(&call).is_ok());

        let bad = ToolCall {
            arguments: r#"{"path":1}"#.into(),
            ..call
        };
        assert!(matches!(
            registry.validate_call(&bad),
            Err(ToolError::InvalidCall(_))
        ));
    }

    #[test]
    fn rejects_duplicate_names_and_import_path_without_function() {
        let mut bad = spec();
        bad.import_path = "fixture.tools".into();
        assert!(matches!(
            ToolRegistry::new(vec![bad]),
            Err(ToolError::InvalidRegistration(_))
        ));
        assert!(matches!(
            ToolRegistry::new(vec![spec(), spec()]),
            Err(ToolError::InvalidRegistration(_))
        ));
    }

    #[tokio::test]
    async fn cancelled_batch_does_not_start_queued_calls() {
        let registry = ToolRegistry::new(vec![spec()]).unwrap();
        let recorder = Arc::new(Recorder::default());
        let scheduler = ToolScheduler::new(registry, recorder.clone(), 2).unwrap();
        let cancellation = CancellationToken::new();
        cancellation.cancel();
        let calls = (0..2)
            .map(|i| ToolCall {
                id: i.to_string(),
                name: "read_text".into(),
                arguments: r#"{"path":"a.txt"}"#.into(),
            })
            .collect();
        let results = scheduler
            .execute_batch_timed(calls, cancellation)
            .await
            .unwrap();
        assert_eq!(results.len(), 2);
        assert!(
            results
                .iter()
                .all(|(_, result, _)| matches!(result, Err(ToolError::Cancelled(_))))
        );
        assert!(recorder.events.lock().unwrap().is_empty());
    }
}
