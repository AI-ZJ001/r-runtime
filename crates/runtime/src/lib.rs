use std::sync::Arc;
use std::sync::OnceLock;

use pyo3::{
    exceptions::{PyRuntimeError, PyStopAsyncIteration, PyValueError},
    prelude::*,
};
use r_runtime_core::{AgentRuntime, CompactionHook, CompactionRequest, RunCheckpoint};
use r_runtime_mcp::{McpClient, McpServer};
use r_runtime_model::{
    AnthropicProvider, DeepSeekProvider, FallbackModelProvider, FallbackTarget, GeminiProvider,
    Message, ModelError, ModelProvider, OpenAIProvider, OpenAiResponsesProvider, Role, ToolCall,
};
use r_runtime_protocol::{PythonToolSpec, RuntimeConfig, RuntimeEvent, SummaryFormat};
use r_runtime_sandbox::{BuiltinSearchMode, BuiltinSource, SandboxConfig, SandboxedPythonExecutor};
use r_runtime_tools::{ToolRegistry, ToolScheduler};
use tokio::sync::{Mutex, Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

fn init_tracing() {
    static INIT: OnceLock<()> = OnceLock::new();
    if std::env::var_os("R_RUNTIME_TRACE").is_some() {
        INIT.get_or_init(|| {
            let filter = tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info"));
            let subscriber = tracing_subscriber::fmt()
                .with_env_filter(filter)
                .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
                .with_writer(std::io::stderr)
                .finish();
            let _ = tracing::subscriber::set_global_default(subscriber);
        });
    }
}

mod host;
mod python_provider;

#[derive(FromPyObject)]
enum Provider {
    Single(String),
    Fallback(Vec<(String, String)>),
}

fn run_error_py(err: r_runtime_core::RuntimeError) -> PyErr {
    use r_runtime_core::RuntimeError as CoreError;

    if let CoreError::InvalidInput(message) = err {
        return PyValueError::new_err(message);
    }

    let message = err.to_string();
    let code = err.code();
    let (class_name, status_code) = match &err {
        CoreError::InvalidInput(_) => unreachable!(),
        CoreError::Model(inner) => ("ModelError", inner.status_code()),
        CoreError::IncompleteModelStream => ("ModelError", None),
        CoreError::Tool(_) => ("ToolError", None),
        CoreError::Cancelled(_) => ("RunCancelledError", None),
        CoreError::TurnLimit(..) | CoreError::ToolCallLimit(..) => ("BudgetExceededError", None),
        CoreError::EventStreamClosed => ("RRuntimeError", None),
    };
    let checkpoint = err
        .checkpoint()
        .and_then(|state| serde_json::to_string(state).ok());
    Python::attach(|py| -> PyResult<PyErr> {
        let module = py.import("r_runtime.errors")?;
        let class = module.getattr(class_name)?;
        let value = class.call1((message.clone(),))?;
        value.setattr("code", code)?;
        if class_name == "ModelError" {
            value.setattr("status_code", status_code)?;
        }
        if let Some(checkpoint) = &checkpoint {
            value.setattr("checkpoint", checkpoint.clone())?;
        }
        Ok(PyErr::from_value(value))
    })
    .unwrap_or_else(|fallback| fallback)
}

fn model_error_py(err: ModelError) -> PyErr {
    run_error_py(err.into())
}

fn native_provider(
    name: &str,
    model: &str,
    base_url: Option<&str>,
    api_key: Option<&str>,
    include_usage: bool,
) -> PyResult<Arc<dyn ModelProvider>> {
    validate_model(model).map_err(PyValueError::new_err)?;
    match name {
        "openai" => Ok(Arc::new(
            OpenAIProvider::from_env_with_overrides(model, base_url, api_key)
                .map_err(model_error_py)?
                .with_include_usage(include_usage),
        )),
        "openai_responses" => Ok(Arc::new(
            OpenAiResponsesProvider::from_env_with_overrides(model, base_url, api_key)
                .map_err(model_error_py)?,
        )),
        "deepseek" => Ok(Arc::new(
            DeepSeekProvider::from_env_with_overrides(model, base_url, api_key)
                .map_err(model_error_py)?
                .with_include_usage(include_usage),
        )),
        "anthropic" => Ok(Arc::new(
            AnthropicProvider::from_env_with_overrides(model, base_url, api_key)
                .map_err(model_error_py)?,
        )),
        "gemini" => Ok(Arc::new(
            GeminiProvider::from_env_with_overrides(model, base_url, api_key)
                .map_err(model_error_py)?,
        )),
        _ => Err(PyValueError::new_err("invalid provider")),
    }
}

fn redacted_event(event: &RuntimeEvent) -> serde_json::Value {
    let Ok(mut value) = serde_json::to_value(event) else {
        return serde_json::Value::Null;
    };
    if let Some(object) = value.as_object_mut() {
        for key in ["messages", "arguments", "output"] {
            object.remove(key);
        }
        if let Some(serde_json::Value::String(text)) = object.remove("text") {
            object.insert("text_chars".into(), text.chars().count().into());
        }
        if let Some(serde_json::Value::String(message)) = object.remove("message") {
            object.insert("message_chars".into(), message.chars().count().into());
        }
        if let Some(serde_json::Value::String(reason)) = object.remove("reason") {
            object.insert("reason_chars".into(), reason.chars().count().into());
        }
        if let Some(serde_json::Value::Object(error)) = object.get_mut("error")
            && let Some(serde_json::Value::String(message)) = error.remove("message")
        {
            error.insert("message_chars".into(), message.chars().count().into());
        }
    }
    value
}

fn record_event(path: &std::path::Path, event: &RuntimeEvent) {
    use std::io::Write;
    let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    else {
        return;
    };
    let Ok(line) = serde_json::to_string(&redacted_event(event)) else {
        return;
    };
    let _ = writeln!(file, "{line}");
}

struct PyCompactionHook {
    callback: Py<PyAny>,
    locals: pyo3_async_runtimes::TaskLocals,
}

#[async_trait::async_trait]
impl CompactionHook for PyCompactionHook {
    async fn compact(&self, request: CompactionRequest) -> Option<String> {
        let payload = serde_json::json!({
            "goal": request.goal,
            "messages": request.messages,
            "max_summary_tokens": request.max_summary_tokens,
            "turn": request.turn,
        })
        .to_string();
        let future = Python::attach(|py| -> PyResult<_> {
            let json_mod = py.import("json")?;
            let arg = json_mod.call_method1("loads", (payload,))?;
            let awaitable = self.callback.call1(py, (arg,))?;
            pyo3_async_runtimes::into_future_with_locals(&self.locals, awaitable.into_bound(py))
        })
        .ok()?;
        let value = future.await.ok()?;
        Python::attach(|py| -> Option<String> {
            let bound = value.bind(py);
            if bound.is_none() {
                None
            } else {
                bound.extract::<String>().ok()
            }
        })
    }
}

#[pyclass(name = "NativeRuntime", module = "r_runtime._native")]
struct PyNativeRuntime {
    provider: Arc<dyn ModelProvider>,
    scheduler: ToolScheduler,
    config: RuntimeConfig,
    hosts: Vec<Arc<host::HostTool>>,
    tool_hooks: Option<Py<PyAny>>,
    compaction_hook: Option<Py<PyAny>>,
    host_slots: Arc<Semaphore>,
    executor: Arc<SandboxedPythonExecutor>,
    builtin: Option<Arc<BuiltinSource>>,
    mcp_clients: Vec<Arc<McpClient>>,
    event_log: Option<std::path::PathBuf>,
}

impl PyNativeRuntime {
    fn allows_freeform_summary(&self) -> bool {
        self.config.compaction.summary_format == SummaryFormat::Text
            || self.compaction_hook.is_some()
    }

    fn for_run(
        &self,
        py: Python<'_>,
        locals: &pyo3_async_runtimes::TaskLocals,
        system_prompt: Option<String>,
    ) -> AgentRuntime {
        let mut scheduler = self.scheduler.clone();
        for host in &self.hosts {
            scheduler.add_source(Arc::new(host::HostSource {
                host: host.clone(),
                locals: locals.clone(),
                slots: self.host_slots.clone(),
            }));
        }
        if let Some(callbacks) = &self.tool_hooks {
            scheduler.set_hooks(Arc::new(host::ToolHooks::new(
                callbacks.clone_ref(py),
                locals.clone(),
            )));
        }
        let mut config = self.config.clone();
        if system_prompt.is_some() {
            config.system_prompt = system_prompt;
        }
        let mut runtime = AgentRuntime::new(self.provider.clone(), scheduler, config);
        if let Some(callback) = &self.compaction_hook {
            runtime = runtime.with_compaction_hook(Arc::new(PyCompactionHook {
                callback: callback.clone_ref(py),
                locals: locals.clone(),
            }));
        }
        runtime
    }
}

#[pymethods]
impl PyNativeRuntime {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (config_json, tools_json, python_executable, python_roots_json, model_adapter=None, provider=Provider::Single("deepseek".into()), *, base_url=None, api_key=None, mcp_servers_json="[]", host_tools=None, builtin_tools=None, builtin_sandbox_json="{}", builtin_search_mode="host", warm_pool=0, warm_pool_idle_ms=30000, bash_session_names=None, bash_session_idle_ms=300000, cgroup_v2=false, event_log=None, include_usage=false, tool_hooks=None, compaction_hook=None))]
    fn new(
        config_json: &str,
        tools_json: &str,
        python_executable: &str,
        python_roots_json: &str,
        model_adapter: Option<Py<PyAny>>,
        provider: Provider,
        base_url: Option<&str>,
        api_key: Option<&str>,
        mcp_servers_json: &str,
        host_tools: Option<Vec<host::Registration>>,
        builtin_tools: Option<Vec<String>>,
        builtin_sandbox_json: &str,
        builtin_search_mode: &str,
        warm_pool: usize,
        warm_pool_idle_ms: u64,
        bash_session_names: Option<Vec<String>>,
        bash_session_idle_ms: u64,
        cgroup_v2: bool,
        event_log: Option<String>,
        include_usage: bool,
        tool_hooks: Option<Py<PyAny>>,
        compaction_hook: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        init_tracing();
        let search_mode = match builtin_search_mode {
            "host" => BuiltinSearchMode::Host,
            "sandbox" => BuiltinSearchMode::Sandbox,
            _ => {
                return Err(PyValueError::new_err(
                    "builtin_search_mode must be 'host' or 'sandbox'",
                ));
            }
        };
        let config: RuntimeConfig = serde_json::from_str(config_json)
            .map_err(|err| PyValueError::new_err(format!("invalid Runtime config: {err}")))?;
        validate_config(&config).map_err(PyValueError::new_err)?;
        let tools: Vec<PythonToolSpec> = serde_json::from_str(tools_json)
            .map_err(|err| PyValueError::new_err(format!("invalid tool registry: {err}")))?;
        let python_roots: Vec<std::path::PathBuf> = serde_json::from_str(python_roots_json)
            .map_err(|err| PyValueError::new_err(format!("invalid Python runtime roots: {err}")))?;
        let provider: Arc<dyn ModelProvider> = match (model_adapter, provider) {
            (Some(adapter), Provider::Single(name))
                if name == "deepseek" && base_url.is_none() && api_key.is_none() =>
            {
                Arc::new(python_provider::PythonModelProvider::new(adapter))
            }
            (None, Provider::Single(name)) => {
                native_provider(&name, &config.model, base_url, api_key, include_usage)?
            }
            (None, Provider::Fallback(entries)) => {
                let mut targets = Vec::with_capacity(entries.len());
                for (name, model) in entries {
                    targets.push(FallbackTarget {
                        provider: native_provider(&name, &model, base_url, api_key, include_usage)?,
                        name,
                        model,
                    });
                }
                Arc::new(FallbackModelProvider::new(targets).map_err(model_error_py)?)
            }
            _ => {
                return Err(PyValueError::new_err(
                    "invalid provider or adapter combination",
                ));
            }
        };
        let registry =
            ToolRegistry::new(tools).map_err(|err| PyValueError::new_err(err.to_string()))?;
        let mut sandbox_config = SandboxConfig::new(python_executable, python_roots);
        sandbox_config.builtin_search_mode = search_mode;
        sandbox_config.warm_pool_size = warm_pool;
        sandbox_config.warm_pool_idle_ms = warm_pool_idle_ms;
        sandbox_config.cgroup_v2 = cgroup_v2;
        let executor = Arc::new(
            SandboxedPythonExecutor::new(sandbox_config)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?,
        );
        let mut scheduler = ToolScheduler::new(registry, executor.clone(), config.max_concurrency)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let mut builtin = None;
        if let Some(names) = builtin_tools {
            let policy = serde_json::from_str(builtin_sandbox_json)
                .map_err(|_| PyValueError::new_err("invalid builtin sandbox policy"))?;
            let source = Arc::new(
                BuiltinSource::new_with_sessions(
                    executor.clone(),
                    names,
                    policy,
                    bash_session_names.unwrap_or_default(),
                    bash_session_idle_ms,
                )
                .map_err(|err| PyValueError::new_err(err.to_string()))?,
            );
            scheduler.add_source(source.clone());
            builtin = Some(source);
        }
        let servers: Vec<McpServer> = serde_json::from_str(mcp_servers_json)
            .map_err(|_| PyValueError::new_err("invalid MCP configuration"))?;
        let mut names = std::collections::HashSet::new();
        let mut mcp_clients = Vec::with_capacity(servers.len());
        for config in servers {
            if !names.insert(config.name.clone()) {
                return Err(PyValueError::new_err("duplicate MCP server name"));
            }
            let client = Arc::new(
                McpClient::new(config).map_err(|err| PyValueError::new_err(err.to_string()))?,
            );
            scheduler.add_source(client.clone());
            mcp_clients.push(client);
        }
        let hosts = host_tools
            .unwrap_or_default()
            .into_iter()
            .map(host::HostTool::new)
            .collect::<PyResult<_>>()?;
        Ok(Self {
            provider,
            scheduler,
            hosts,
            tool_hooks,
            compaction_hook,
            host_slots: Arc::new(Semaphore::new(config.max_concurrency)),
            config,
            executor,
            builtin,
            mcp_clients,
            event_log: event_log.map(std::path::PathBuf::from),
        })
    }

    fn aclose<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let builtin = self.builtin.clone();
        let executor = self.executor.clone();
        let mcp_clients = self.mcp_clients.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            if let Some(builtin) = builtin {
                builtin.close().await;
            }
            executor.close().await;
            for client in mcp_clients {
                client.close().await;
            }
            Ok(())
        })
    }

    fn close_bash_session<'py>(
        &self,
        py: Python<'py>,
        name: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let builtin = self.builtin.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            Ok(match builtin {
                Some(builtin) => builtin.close_bash_session(&name).await,
                None => false,
            })
        })
    }

    fn check_sandbox<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let executor = self.executor.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            executor
                .check_sandbox()
                .await
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))
        })
    }

    #[pyo3(signature = (prompt=None, *, resume_from=None, messages_json="[]", system_prompt=None))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        prompt: Option<String>,
        resume_from: Option<String>,
        messages_json: &str,
        system_prompt: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let messages = parse_history(messages_json, self.allows_freeform_summary())?;
        let runtime = self.for_run(py, &locals, system_prompt);
        let event_log = self.event_log.clone();
        pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals, async move {
            let (sender, mut receiver) = mpsc::channel::<RuntimeEvent>(32);
            let drain = tokio::spawn(async move {
                while let Some(event) = receiver.recv().await {
                    if let Some(path) = &event_log {
                        record_event(path, &event);
                    }
                }
            });
            let cancellation = CancellationToken::new();
            let result = match (prompt, resume_from) {
                (Some(prompt), None) => {
                    runtime
                        .run_with_history(prompt, messages, cancellation, sender)
                        .await
                }
                (None, Some(json)) => {
                    let checkpoint: RunCheckpoint = serde_json::from_str(&json)
                        .map_err(|_| PyValueError::new_err("invalid run checkpoint JSON"))?;
                    runtime.resume(checkpoint, cancellation, sender).await
                }
                _ => {
                    return Err(PyValueError::new_err(
                        "provide either a prompt or a checkpoint",
                    ));
                }
            };
            let _ = drain.await;
            let result = match result {
                Ok(result) => result,
                Err(err) => return Err(run_error_py(err)),
            };
            serde_json::to_string(&result).map_err(|err| PyRuntimeError::new_err(err.to_string()))
        })
    }

    #[pyo3(signature = (prompt, *, messages_json="[]", system_prompt=None))]
    fn stream(
        &self,
        py: Python<'_>,
        prompt: String,
        messages_json: &str,
        system_prompt: Option<String>,
    ) -> PyResult<Py<PyRunStream>> {
        let (sender, receiver) = mpsc::channel::<RuntimeEvent>(32);
        let cancellation = CancellationToken::new();
        let task_cancellation = cancellation.clone();
        // A spawned stream needs the caller's asyncio loop for Python adapters.
        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let messages = parse_history(messages_json, self.allows_freeform_summary())?;
        let runtime = self.for_run(py, &locals, system_prompt);
        pyo3_async_runtimes::tokio::get_runtime().spawn(pyo3_async_runtimes::tokio::scope(
            locals,
            async move {
                let _ = runtime
                    .run_with_history(prompt, messages, task_cancellation, sender)
                    .await;
            },
        ));
        Py::new(
            py,
            PyRunStream {
                receiver: Arc::new(Mutex::new(receiver)),
                cancellation,
                event_log: self.event_log.clone(),
            },
        )
    }
}

fn parse_history(json: &str, allow_freeform_summary: bool) -> PyResult<Vec<Message>> {
    let value: serde_json::Value = serde_json::from_str(json).map_err(|_| {
        PyValueError::new_err("invalid messages: expected a JSON array of message objects")
    })?;
    let items = value.as_array().ok_or_else(|| {
        PyValueError::new_err("invalid messages: expected a JSON array of message objects")
    })?;
    let mut messages = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            PyValueError::new_err(format!(
                "invalid messages[{idx}]: expected a message object"
            ))
        })?;
        let role_val = obj.get("role").ok_or_else(|| {
            PyValueError::new_err(format!(
                "invalid messages[{idx}]: missing 'role' (expected 'system', 'user', 'assistant', or 'tool')"
            ))
        })?;
        let role_str = role_val.as_str().ok_or_else(|| {
            PyValueError::new_err(format!(
                "invalid messages[{idx}]: 'role' must be a string ('system', 'user', 'assistant', or 'tool')"
            ))
        })?;
        let role = match role_str {
            "system" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "invalid messages[{idx}]: invalid role (expected 'system', 'user', 'assistant', or 'tool')"
                )));
            }
        };
        let content = match obj.get("content") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(PyValueError::new_err(format!(
                    "invalid messages[{idx}]: 'content' must be a string"
                )));
            }
        };
        let tool_call_id = match obj.get("tool_call_id") {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(PyValueError::new_err(format!(
                    "invalid messages[{idx}]: 'tool_call_id' must be a string"
                )));
            }
        };
        let mut tool_calls = Vec::new();
        if let Some(tc_val) = obj.get("tool_calls")
            && !tc_val.is_null()
        {
            let tc_arr = tc_val.as_array().ok_or_else(|| {
                PyValueError::new_err(format!(
                    "invalid messages[{idx}]: 'tool_calls' must be a list"
                ))
            })?;
            for (call_idx, call_val) in tc_arr.iter().enumerate() {
                let Some(call_obj) = call_val.as_object() else {
                    return Err(PyValueError::new_err(format!(
                        "invalid messages[{idx}].tool_calls[{call_idx}]: expected object with string 'id', 'name', and 'arguments'"
                    )));
                };
                let (Some(id), Some(name), Some(arguments)) = (
                    call_obj.get("id").and_then(serde_json::Value::as_str),
                    call_obj.get("name").and_then(serde_json::Value::as_str),
                    call_obj
                        .get("arguments")
                        .and_then(serde_json::Value::as_str),
                ) else {
                    return Err(PyValueError::new_err(format!(
                        "invalid messages[{idx}].tool_calls[{call_idx}]: expected object with string 'id', 'name', and 'arguments'"
                    )));
                };
                tool_calls.push(ToolCall {
                    id: id.to_owned(),
                    name: name.to_owned(),
                    arguments: arguments.to_owned(),
                });
            }
        }
        messages.push(Message {
            role,
            content,
            tool_calls,
            tool_call_id,
        });
    }
    r_runtime_core::validate_history_with_options(&messages, allow_freeform_summary)
        .map_err(PyValueError::new_err)?;
    Ok(messages)
}

fn validate_model(model: &str) -> Result<(), String> {
    if model.trim().is_empty() || model.len() > 256 {
        return Err("model must contain 1 to 256 characters".into());
    }
    Ok(())
}

fn validate_config(config: &RuntimeConfig) -> Result<(), String> {
    validate_model(&config.model)?;
    if !(1..=1000).contains(&config.max_turns) {
        return Err("max_turns must be between 1 and 1000".into());
    }
    if !(1..=10_000).contains(&config.max_tool_calls) {
        return Err("max_tool_calls must be between 1 and 10000".into());
    }
    if !(1..=1024).contains(&config.max_concurrency) {
        return Err("max_concurrency must be between 1 and 1024".into());
    }
    if config
        .temperature
        .is_some_and(|value| !value.is_finite() || !(0.0..=2.0).contains(&value))
    {
        return Err("temperature must be finite and between 0 and 2".into());
    }
    if config.max_context_tokens == 0 {
        return Err("max_context_tokens must be greater than zero".into());
    }
    if config.max_model_retries > 10 {
        return Err("max_model_retries must be between 0 and 10".into());
    }
    if config.retry_backoff_ms > 60_000 {
        return Err("retry_backoff_ms must be between 0 and 60000".into());
    }
    if config.max_tokens == Some(0) {
        return Err("max_tokens must be greater than zero".into());
    }
    config.compaction.validate()?;
    Ok(())
}

#[pyclass(module = "r_runtime._native")]
struct PyRunStream {
    receiver: Arc<Mutex<mpsc::Receiver<RuntimeEvent>>>,
    cancellation: CancellationToken,
    event_log: Option<std::path::PathBuf>,
}

#[pymethods]
impl PyRunStream {
    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let receiver = Arc::clone(&self.receiver);
        let event_log = self.event_log.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut receiver = receiver.lock().await;
            match receiver.recv().await {
                Some(event) => {
                    if let Some(path) = &event_log {
                        record_event(path, &event);
                    }
                    serde_json::to_string(&event)
                        .map_err(|err| PyRuntimeError::new_err(err.to_string()))
                }
                None => Err(PyStopAsyncIteration::new_err(())),
            }
        })
    }
}

impl Drop for PyRunStream {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNativeRuntime>()?;
    module.add_class::<PyRunStream>()?;
    Ok(())
}
