use std::sync::Arc;
use std::sync::OnceLock;

use pyo3::{
    exceptions::{PyRuntimeError, PyStopAsyncIteration, PyValueError},
    prelude::*,
};
use r_runtime_core::AgentRuntime;
use r_runtime_model::{DeepSeekProvider, ModelProvider, OpenAIProvider};
use r_runtime_protocol::{PythonToolSpec, RuntimeConfig, RuntimeEvent};
use r_runtime_sandbox::{SandboxConfig, SandboxedPythonExecutor};
use r_runtime_tools::{ToolRegistry, ToolScheduler};
use tokio::sync::{Mutex, mpsc};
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

mod python_provider;

type NativeRuntime = AgentRuntime<SandboxedPythonExecutor>;

#[pyclass(name = "NativeRuntime", module = "r_runtime._native")]
struct PyNativeRuntime {
    inner: Arc<NativeRuntime>,
}

#[pymethods]
impl PyNativeRuntime {
    #[new]
    #[pyo3(signature = (config_json, tools_json, python_executable, python_roots_json, model_adapter=None, provider="deepseek"))]
    fn new(
        config_json: &str,
        tools_json: &str,
        python_executable: &str,
        python_roots_json: &str,
        model_adapter: Option<Py<PyAny>>,
        provider: &str,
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
            (Some(adapter), "deepseek") => {
                Arc::new(python_provider::PythonModelProvider::new(adapter))
            }
            (None, "openai") => Arc::new(
                OpenAIProvider::from_env(&config.model)
                    .map_err(|err| PyRuntimeError::new_err(err.to_string()))?,
            ),
            (None, "deepseek") => Arc::new(
                DeepSeekProvider::from_env()
                    .map_err(|err| PyRuntimeError::new_err(err.to_string()))?,
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "invalid provider or adapter combination",
                ));
            }
        };
        let registry =
            ToolRegistry::new(tools).map_err(|err| PyValueError::new_err(err.to_string()))?;
        let scheduler = ToolScheduler::new(
            registry,
            Arc::new(
                SandboxedPythonExecutor::new(SandboxConfig::new(python_executable, python_roots))
                    .map_err(|err| PyRuntimeError::new_err(err.to_string()))?,
            ),
            config.max_concurrency,
        )
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok(Self {
            inner: Arc::new(AgentRuntime::new(provider, scheduler, config)),
        })
    }

    fn run<'py>(&self, py: Python<'py>, prompt: String) -> PyResult<Bound<'py, PyAny>> {
        let runtime = Arc::clone(&self.inner);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let (sender, mut receiver) = mpsc::channel::<RuntimeEvent>(32);
            let drain = tokio::spawn(async move { while receiver.recv().await.is_some() {} });
            let result = runtime
                .run(prompt, CancellationToken::new(), sender)
                .await
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            let _ = drain.await;
            serde_json::to_string(&result).map_err(|err| PyRuntimeError::new_err(err.to_string()))
        })
    }

    fn stream(&self, py: Python<'_>, prompt: String) -> PyResult<Py<PyRunStream>> {
        let (sender, receiver) = mpsc::channel::<RuntimeEvent>(32);
        let cancellation = CancellationToken::new();
        let task_cancellation = cancellation.clone();
        let runtime = Arc::clone(&self.inner);
        pyo3_async_runtimes::tokio::get_runtime().spawn(async move {
            let _ = runtime.run(prompt, task_cancellation, sender).await;
        });
        Py::new(
            py,
            PyRunStream {
                receiver: Arc::new(Mutex::new(receiver)),
                cancellation,
            },
        )
    }
}

fn validate_config(config: &RuntimeConfig) -> Result<(), String> {
    if config.model.trim().is_empty() || config.model.len() > 256 {
        return Err("model must contain 1 to 256 characters".into());
    }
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
