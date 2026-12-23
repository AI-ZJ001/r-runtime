use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

use async_trait::async_trait;
use jsonschema::validator_for;
use r_runtime_model::{ToolCall, ToolDefinition};
use r_runtime_protocol::{PythonToolSpec, RuntimeEvent, ToolFailure};
use serde_json::Value;
use thiserror::Error;
use tokio::sync::{Semaphore, mpsc};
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
    #[error("tool `{0}` timed out. Check the configured timeout_ms and the work requested")]
    Timeout(String),
    #[error("tool `{0}` was cancelled")]
    Cancelled(String),
    #[error("tool `{tool}` was denied: {reason}")]
    Denied { tool: String, reason: String },
    #[error("could not launch tool `{tool}`: {message}")]
    WorkerFailedToStart { tool: String, message: String },
    #[error("tool `{tool}` failed: {message}")]
    Execution { tool: String, message: String },
    #[error("tool task failed: {0}")]
    Join(String),
}

impl ToolError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::WorkerFailedToStart { .. } => "worker_failed_to_start",
            Self::Timeout(_) => "tool_timeout",
            Self::Cancelled(_) => "tool_cancelled",
            Self::Denied { .. } => "tool_denied",
            _ => "tool_error",
        }
    }

    pub fn failure(&self) -> ToolFailure {
        let code = self.code();
        let category = match code {
            "tool_timeout" => "tool_timeout",
            _ => "tool_error",
        };
        ToolFailure {
            category: category.into(),
            code: code.into(),
            message: self.to_string(),
        }
    }
}

#[async_trait]
pub trait ToolHooks: Send + Sync {
    async fn before(&self, call: &ToolCall, arguments: &Value) -> Result<(), ToolError>;
    async fn after(
        &self,
        call: &ToolCall,
        arguments: &Value,
        result: &Result<Value, ToolError>,
        duration_ms: u64,
    );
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
}

fn validate_call(call: &ToolCall, validator: &jsonschema::Validator) -> Result<Value, ToolError> {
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

    let arguments: Value = serde_json::from_str(&call.arguments)
        .map_err(|_| ToolError::InvalidCall("arguments are not valid JSON".to_owned()))?;
    if validator.is_valid(&arguments) {
        Ok(arguments)
    } else {
        Err(ToolError::InvalidCall(format!(
            "arguments do not match the schema for `{}`",
            call.name
        )))
    }
}

fn validate_name(name: &str) -> Result<(), ToolError> {
    if name.is_empty()
        || name.len() > 128
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(ToolError::InvalidRegistration(
            "tool name must match [A-Za-z0-9_-]{1,128}".to_owned(),
        ));
    }
    Ok(())
}

fn validate_spec(spec: &PythonToolSpec) -> Result<(), ToolError> {
    validate_name(&spec.name)?;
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
    spec.sandbox
        .validate_roots()
        .map_err(|msg| ToolError::InvalidRegistration(msg.to_owned()))?;
    validator_for(&spec.input_schema)
        .map_err(|_| ToolError::InvalidRegistration("invalid input schema".to_owned()))?;
    Ok(())
}

/// The original source name is frozen alongside the provider-facing definition.
#[derive(Clone)]
pub struct SourceTool {
    pub definition: ToolDefinition,
    pub original_name: String,
    pub timeout_ms: u64,
    pub parallel_safe: bool,
}

#[async_trait]
pub trait ToolSource: Send + Sync + 'static {
    async fn list(&self) -> Result<Vec<SourceTool>, ToolError>;
    async fn call(
        &self,
        original_name: &str,
        call: ToolCall,
        arguments: Value,
        cancellation: CancellationToken,
    ) -> Result<Value, ToolError>;
}

struct PythonSource {
    registry: ToolRegistry,
    executor: Arc<dyn ToolExecutor>,
}

#[async_trait]
impl ToolSource for PythonSource {
    async fn list(&self) -> Result<Vec<SourceTool>, ToolError> {
        Ok(self
            .registry
            .entries
            .values()
            .map(|spec| SourceTool {
                original_name: spec.name.clone(),
                definition: ToolDefinition {
                    name: spec.name.clone(),
                    description: spec.description.clone(),
                    parameters: spec.input_schema.clone(),
                },
                timeout_ms: spec.sandbox.timeout_ms,
                parallel_safe: spec.parallel_safe,
            })
            .collect())
    }
    async fn call(
        &self,
        name: &str,
        call: ToolCall,
        _: Value,
        cancellation: CancellationToken,
    ) -> Result<Value, ToolError> {
        self.executor
            .execute(self.registry.get(name)?.clone(), call, cancellation)
            .await
    }
}

struct Entry {
    validator: jsonschema::Validator,
    source: Arc<dyn ToolSource>,
    tool: SourceTool,
}

/// Immutable routing table for one model turn and its resulting batch.
#[derive(Default)]
pub struct ToolCatalog {
    entries: std::collections::BTreeMap<String, Arc<Entry>>,
}
impl ToolCatalog {
    pub fn model_definitions(&self) -> Vec<ToolDefinition> {
        self.entries
            .values()
            .map(|e| e.tool.definition.clone())
            .collect()
    }
    fn resolve(&self, call: &ToolCall) -> Result<(Arc<Entry>, Value), ToolError> {
        let entry = self
            .entries
            .get(&call.name)
            .ok_or_else(|| ToolError::UnknownTool(call.name.clone()))?;
        let args = validate_call(call, &entry.validator)?;
        Ok((entry.clone(), args))
    }
}

pub type CallResult = (ToolCall, Result<Value, ToolError>);
pub type TimedCallResult = (ToolCall, Result<Value, ToolError>, u64);

// Clones share sources and the runtime-wide concurrency budget.
#[derive(Clone)]
pub struct ToolScheduler {
    sources: Vec<Arc<dyn ToolSource>>,
    hooks: Option<Arc<dyn ToolHooks>>,
    permits: Arc<Semaphore>,
    max_concurrency: usize,
}

impl ToolScheduler {
    pub fn new(
        registry: ToolRegistry,
        executor: Arc<dyn ToolExecutor>,
        max_concurrency: usize,
    ) -> Result<Self, ToolError> {
        if !(1..=1024).contains(&max_concurrency) {
            return Err(ToolError::InvalidRegistration(
                "max_concurrency must be between 1 and 1024".to_owned(),
            ));
        }
        Ok(Self {
            sources: vec![Arc::new(PythonSource { registry, executor })],
            hooks: None,
            permits: Arc::new(Semaphore::new(max_concurrency)),
            max_concurrency,
        })
    }

    pub fn add_source(&mut self, source: Arc<dyn ToolSource>) {
        self.sources.push(source);
    }

    pub fn set_hooks(&mut self, hooks: Arc<dyn ToolHooks>) {
        self.hooks = Some(hooks);
    }

    pub async fn snapshot(&self) -> Result<ToolCatalog, ToolError> {
        let mut catalog = ToolCatalog::default();
        for source in &self.sources {
            for tool in source.list().await? {
                let name = tool.definition.name.clone();
                validate_name(&name)?;
                if !(1..=600_000).contains(&tool.timeout_ms) {
                    return Err(ToolError::InvalidRegistration(
                        "invalid tool timeout".into(),
                    ));
                }
                let validator = validator_for(&tool.definition.parameters)
                    .map_err(|_| ToolError::InvalidRegistration("invalid input schema".into()))?;
                if catalog
                    .entries
                    .insert(
                        name.clone(),
                        Arc::new(Entry {
                            validator,
                            source: source.clone(),
                            tool,
                        }),
                    )
                    .is_some()
                {
                    return Err(ToolError::InvalidRegistration(format!(
                        "duplicate tool name: {name}"
                    )));
                }
            }
        }
        Ok(catalog)
    }

    #[tracing::instrument(skip(self, calls, cancellation), fields(call_count = calls.len(), max_concurrency = self.max_concurrency))]
    pub async fn execute_batch(
        &self,
        calls: Vec<ToolCall>,
        cancellation: CancellationToken,
    ) -> Result<Vec<CallResult>, ToolError> {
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
    ) -> Result<Vec<TimedCallResult>, ToolError> {
        let catalog = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Ok(calls.into_iter().map(|call| {
                let error = ToolError::Cancelled(call.name.clone());
                (call, Err(error), 0)
            }).collect()),
            result = self.snapshot() => result?,
        };
        self.execute_snapshot(&catalog, calls, cancellation).await
    }

    pub async fn execute_snapshot(
        &self,
        catalog: &ToolCatalog,
        calls: Vec<ToolCall>,
        cancellation: CancellationToken,
    ) -> Result<Vec<TimedCallResult>, ToolError> {
        self.execute_snapshot_with_events(catalog, calls, cancellation, None)
            .await
    }

    pub async fn execute_snapshot_with_events(
        &self,
        catalog: &ToolCatalog,
        calls: Vec<ToolCall>,
        cancellation: CancellationToken,
        events: impl Into<Option<mpsc::Sender<RuntimeEvent>>>,
    ) -> Result<Vec<TimedCallResult>, ToolError> {
        let events = events.into();
        let mut results = Vec::with_capacity(calls.len());
        let mut pending = JoinSet::new();
        for (index, call) in calls.into_iter().enumerate() {
            let resolved = catalog.resolve(&call);
            let parallel = resolved
                .as_ref()
                .is_ok_and(|(entry, _)| entry.tool.parallel_safe);
            while !parallel || pending.len() >= self.max_concurrency {
                let Some(joined) = pending.join_next().await else {
                    break;
                };
                results.push(joined.map_err(|e| ToolError::Join(e.to_string()))??);
            }
            let future = execute_call(
                resolved,
                call,
                cancellation.child_token(),
                self.permits.clone(),
                self.hooks.clone(),
                events.clone(),
            );
            if parallel {
                pending.spawn(async move { future.await.map(|result| (index, result)) });
            } else {
                results.push((index, future.await?));
            }
        }
        while let Some(joined) = pending.join_next().await {
            results.push(joined.map_err(|e| ToolError::Join(e.to_string()))??);
        }
        results.sort_by_key(|(index, _)| *index);
        Ok(results.into_iter().map(|(_, result)| result).collect())
    }
}

#[tracing::instrument(skip_all,fields(tool = %call.name, tool_call_id = %call.id))]
async fn execute_call(
    resolved: Result<(Arc<Entry>, Value), ToolError>,
    call: ToolCall,
    cancellation: CancellationToken,
    permits: Arc<Semaphore>,
    hooks: Option<Arc<dyn ToolHooks>>,
    events: Option<mpsc::Sender<RuntimeEvent>>,
) -> Result<TimedCallResult, ToolError> {
    if let Some(events) = &events {
        let arguments = match &resolved {
            Ok((_, args)) => args.clone(),
            Err(_) if call.arguments.len() <= 1024 * 1024 => {
                serde_json::from_str(&call.arguments).unwrap_or(Value::Null)
            }
            Err(_) => Value::Null,
        };
        events
            .send(RuntimeEvent::ToolStarted {
                tool_call_id: call.id.clone(),
                name: call.name.clone(),
                arguments,
            })
            .await
            .map_err(|_| ToolError::Join("event receiver was dropped".into()))?;
    }
    let mut started = None;
    let mut hook_args = None;
    let result = tokio::select! {
        biased;
        _ = cancellation.cancelled() => Err(ToolError::Cancelled(call.name.clone())),
        result = async {
            let (entry, arguments) = resolved?;
            if let Some(hooks) = &hooks {
                hook_args = Some(arguments.clone());
                hooks.before(&call, &arguments).await?;
            }
            // An approval wait consumes neither an execution slot nor the timeout.
            let _permit = permits.acquire().await.map_err(|e| ToolError::Join(e.to_string()))?;
            started = Some(Instant::now());
            timeout(Duration::from_millis(entry.tool.timeout_ms), entry.source.call(
                &entry.tool.original_name, call.clone(), arguments, cancellation.clone()
            )).await.map_err(|_| ToolError::Timeout(call.name.clone()))?
        } => result,
    };
    let duration_ms = started.map_or(0, |start| start.elapsed().as_millis() as u64);
    if let Some(events) = events {
        events
            .send(RuntimeEvent::ToolFinished {
                tool_call_id: call.id.clone(),
                name: call.name.clone(),
                duration_ms,
                output: result.as_ref().ok().cloned().unwrap_or(Value::Null),
                error: result.as_ref().err().map(ToolError::failure),
            })
            .await
            .map_err(|_| ToolError::Join("event receiver was dropped".into()))?;
    }
    if let (Some(hooks), Some(arguments)) = (hooks, hook_args) {
        tokio::select! {
            biased;
            _ = cancellation.cancelled() => {},
            _ = hooks.after(&call, &arguments, &result, duration_ms) => {},
        }
    }
    Ok((call, result, duration_ms))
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
        let mut scheduler = ToolScheduler::new(registry, recorder.clone(), 2).unwrap();
        scheduler.add_source(Arc::new(PythonSource {
            executor: recorder.clone(),
            registry: ToolRegistry::new(vec![PythonToolSpec {
                name: "other".into(),
                parallel_safe: true,
                ..spec()
            }])
            .unwrap(),
        }));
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
        let events = record_batch(&[
            "read_text",
            "other",
            "other",
            "read_text",
            "other",
            "read_text",
        ])
        .await;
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
        let events = record_batch(&["other", "read_text", "serial", "other", "read_text"]).await;
        assert!(events[..4].iter().all(|(id, _)| id == "0" || id == "1"));
        assert_eq!(events[4..6], [("2".into(), true), ("2".into(), false)]);
        assert!(events[6..].iter().all(|(id, _)| id == "3" || id == "4"));
    }

    #[tokio::test]
    async fn validates_tool_names_and_json_schema() {
        let registry = ToolRegistry::new(vec![spec()]).unwrap();
        let scheduler = ToolScheduler::new(registry, Arc::new(Recorder::default()), 1).unwrap();
        let catalog = scheduler.snapshot().await.unwrap();
        let call = ToolCall {
            id: "call_1".into(),
            name: "read_text".into(),
            arguments: r#"{"path":"a.txt"}"#.into(),
        };
        assert!(catalog.resolve(&call).is_ok());

        let bad = ToolCall {
            arguments: r#"{"path":1}"#.into(),
            ..call
        };
        assert!(matches!(
            catalog.resolve(&bad),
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
        let mut conflicting = spec();
        conflicting.sandbox.read_roots = vec!["/tmp/same".into()];
        conflicting.sandbox.write_roots = vec!["/tmp/same".into()];
        let err = ToolRegistry::new(vec![conflicting]).err().unwrap();
        assert!(matches!(err, ToolError::InvalidRegistration(_)));
        assert!(
            err.to_string()
                .contains("write_roots already grants read access")
        );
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

    struct ChangingSource(Mutex<String>);

    #[async_trait]
    impl ToolSource for ChangingSource {
        async fn list(&self) -> Result<Vec<SourceTool>, ToolError> {
            let name = self.0.lock().unwrap().clone();
            Ok(vec![SourceTool {
                original_name: name.clone(),
                definition: ToolDefinition {
                    name,
                    description: String::new(),
                    parameters: serde_json::json!({"type":"object"}),
                },
                parallel_safe: false,
                timeout_ms: 1000,
            }])
        }
        async fn call(
            &self,
            name: &str,
            _: ToolCall,
            _: Value,
            _: CancellationToken,
        ) -> Result<Value, ToolError> {
            Ok(Value::String(name.into()))
        }
    }

    #[tokio::test]
    async fn catalogs_freeze_each_source_and_reject_conflicts() {
        let mut scheduler = ToolScheduler::new(
            ToolRegistry::new(vec![spec()]).unwrap(),
            Arc::new(Recorder::default()),
            1,
        )
        .unwrap();
        let source = Arc::new(ChangingSource(Mutex::new("a".into())));
        scheduler.add_source(source.clone());
        let first = scheduler.snapshot().await.unwrap();
        *source.0.lock().unwrap() = "z".into();
        let second = scheduler.snapshot().await.unwrap();
        let names = |c: &ToolCatalog| {
            c.model_definitions()
                .into_iter()
                .map(|d| d.name)
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&first), ["a", "read_text"]);
        assert_eq!(names(&second), ["read_text", "z"]);
        let call = ToolCall {
            id: "1".into(),
            name: "a".into(),
            arguments: "{}".into(),
        };
        assert!(matches!(
            second.resolve(&call),
            Err(ToolError::UnknownTool(_))
        ));
        let results = scheduler
            .execute_snapshot(&first, vec![call], CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(results[0].1.as_ref().unwrap(), "a");
        *source.0.lock().unwrap() = "read_text".into();
        assert!(matches!(
            scheduler.snapshot().await,
            Err(ToolError::InvalidRegistration(_))
        ));
    }
}
