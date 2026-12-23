use std::sync::Arc;
use std::sync::OnceLock;

use pyo3::{
    exceptions::{PyRuntimeError, PyStopAsyncIteration, PyValueError},
    prelude::*,
};
use r_runtime_core::{AgentRuntime, RunCheckpoint};
use r_runtime_mcp::{McpClient, McpServer};
use r_runtime_model::{
    DeepSeekProvider, FallbackModelProvider, FallbackTarget, ModelProvider, OpenAIProvider,
};
use r_runtime_protocol::{PythonToolSpec, RuntimeConfig, RuntimeEvent};
use r_runtime_sandbox::{BuiltinSource, SandboxConfig, SandboxedPythonExecutor};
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

fn native_provider(name: &str, model: &str) -> PyResult<Arc<dyn ModelProvider>> {
    validate_model(model).map_err(PyValueError::new_err)?;
    match name {
        "openai" => Ok(Arc::new(
            OpenAIProvider::from_env(model)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?,
        )),
        "deepseek" => Ok(Arc::new(
            DeepSeekProvider::from_env().map_err(|err| PyRuntimeError::new_err(err.to_string()))?,
        )),
        _ => Err(PyValueError::new_err("invalid provider")),
    }
}

#[pyclass(name = "NativeRuntime", module = "r_runtime._native")]
struct PyNativeRuntime {
    provider: Arc<dyn ModelProvider>,
    scheduler: ToolScheduler,
    config: RuntimeConfig,
    hosts: Vec<Arc<host::HostTool>>,
    host_slots: Arc<Semaphore>,
    executor: Arc<SandboxedPythonExecutor>,
}

impl PyNativeRuntime {
    fn for_run(&self, locals: &pyo3_async_runtimes::TaskLocals) -> AgentRuntime {
        let mut scheduler = self.scheduler.clone();
        for host in &self.hosts {
            scheduler.add_source(Arc::new(host::HostSource {
                host: host.clone(),
                locals: locals.clone(),
                slots: self.host_slots.clone(),
            }));
        }
        AgentRuntime::new(self.provider.clone(), scheduler, self.config.clone())
    }
}

#[pymethods]
impl PyNativeRuntime {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (config_json, tools_json, python_executable, python_roots_json, model_adapter=None, provider=Provider::Single("deepseek".into()), *, mcp_servers_json="[]", host_tools=None, builtin_tools=None, builtin_sandbox_json="{}"))]
    fn new(
        config_json: &str,
        tools_json: &str,
        python_executable: &str,
        python_roots_json: &str,
        model_adapter: Option<Py<PyAny>>,
        provider: Provider,
        mcp_servers_json: &str,
        host_tools: Option<Vec<host::Registration>>,
        builtin_tools: Option<Vec<String>>,
        builtin_sandbox_json: &str,
    ) -> PyResult<Self> {
        init_tracing();
        let config: RuntimeConfig = serde_json::from_str(config_json)
            .map_err(|err| PyValueError::new_err(format!("invalid Runtime config: {err}")))?;
        validate_config(&config).map_err(PyValueError::new_err)?;
        let tools: Vec<PythonToolSpec> = serde_json::from_str(tools_json)
            .map_err(|err| PyValueError::new_err(format!("invalid tool registry: {err}")))?;
        let python_roots: Vec<std::path::PathBuf> = serde_json::from_str(python_roots_json)
            .map_err(|err| PyValueError::new_err(format!("invalid Python runtime roots: {err}")))?;
        let provider: Arc<dyn ModelProvider> = match (model_adapter, provider) {
            (Some(adapter), Provider::Single(name)) if name == "deepseek" => {
                Arc::new(python_provider::PythonModelProvider::new(adapter))
            }
            (None, Provider::Single(name)) => native_provider(&name, &config.model)?,
            (None, Provider::Fallback(entries)) => {
                let mut targets = Vec::with_capacity(entries.len());
                for (name, model) in entries {
                    targets.push(FallbackTarget {
                        provider: native_provider(&name, &model)?,
                        name,
                        model,
                    });
                }
                Arc::new(
                    FallbackModelProvider::new(targets)
                        .map_err(|err| PyValueError::new_err(err.to_string()))?,
                )
            }
            _ => {
                return Err(PyValueError::new_err(
                    "invalid provider or adapter combination",
                ));
            }
        };
        let registry =
            ToolRegistry::new(tools).map_err(|err| PyValueError::new_err(err.to_string()))?;
        let executor = Arc::new(
            SandboxedPythonExecutor::new(SandboxConfig::new(python_executable, python_roots))
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?,
        );
        let mut scheduler = ToolScheduler::new(registry, executor.clone(), config.max_concurrency)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        if let Some(names) = builtin_tools {
            let policy = serde_json::from_str(builtin_sandbox_json)
                .map_err(|_| PyValueError::new_err("invalid builtin sandbox policy"))?;
            let source = BuiltinSource::new(executor.clone(), names, policy)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            scheduler.add_source(Arc::new(source));
        }
        let servers: Vec<McpServer> = serde_json::from_str(mcp_servers_json)
            .map_err(|_| PyValueError::new_err("invalid MCP configuration"))?;
        let mut names = std::collections::HashSet::new();
        for config in servers {
            if !names.insert(config.name.clone()) {
                return Err(PyValueError::new_err("duplicate MCP server name"));
            }
            let client =
                McpClient::new(config).map_err(|err| PyValueError::new_err(err.to_string()))?;
            scheduler.add_source(Arc::new(client));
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
            host_slots: Arc::new(Semaphore::new(config.max_concurrency)),
            config,
            executor,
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

    #[pyo3(signature = (prompt=None, *, resume_from=None))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        prompt: Option<String>,
        resume_from: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let runtime = self.for_run(&locals);
        pyo3_async_runtimes::tokio::future_into_py_with_locals(py, locals, async move {
            let (sender, mut receiver) = mpsc::channel::<RuntimeEvent>(32);
            let drain = tokio::spawn(async move { while receiver.recv().await.is_some() {} });
            let cancellation = CancellationToken::new();
            let result = match (prompt, resume_from) {
                (Some(prompt), None) => runtime.run(prompt, cancellation, sender).await,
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
                Err(err) => {
                    let error = PyRuntimeError::new_err(err.to_string());
                    if let Some(checkpoint) = err.checkpoint() {
                        let json = serde_json::to_string(checkpoint)
                            .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
                        Python::attach(|py| error.value(py).setattr("checkpoint", json))?;
                    }
                    return Err(error);
                }
            };
            serde_json::to_string(&result).map_err(|err| PyRuntimeError::new_err(err.to_string()))
        })
    }

    fn stream(&self, py: Python<'_>, prompt: String) -> PyResult<Py<PyRunStream>> {
        let (sender, receiver) = mpsc::channel::<RuntimeEvent>(32);
        let cancellation = CancellationToken::new();
        let task_cancellation = cancellation.clone();
        // A spawned stream needs the caller's asyncio loop for Python adapters.
        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let runtime = self.for_run(&locals);
        pyo3_async_runtimes::tokio::get_runtime().spawn(pyo3_async_runtimes::tokio::scope(
            locals,
            async move {
                let _ = runtime.run(prompt, task_cancellation, sender).await;
            },
        ));
        Py::new(
            py,
            PyRunStream {
                receiver: Arc::new(Mutex::new(receiver)),
                cancellation,
            },
        )
    }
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
    Ok(())
}

#[pyclass(module = "r_runtime._native")]
struct PyRunStream {
    receiver: Arc<Mutex<mpsc::Receiver<RuntimeEvent>>>,
    cancellation: CancellationToken,
}

#[pymethods]
impl PyRunStream {
    fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let receiver = Arc::clone(&self.receiver);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let mut receiver = receiver.lock().await;
            match receiver.recv().await {
                Some(event) => serde_json::to_string(&event)
                    .map_err(|err| PyRuntimeError::new_err(err.to_string())),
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
