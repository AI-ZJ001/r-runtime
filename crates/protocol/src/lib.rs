use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PythonToolSpec {
    pub name: String,
    pub import_path: String,
    #[serde(default)]
    pub import_roots: Vec<String>,
    pub description: String,
    pub input_schema: Value,
    #[serde(default)]
    pub sandbox: SandboxPolicy,
    #[serde(default)]
    pub parallel_safe: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxPolicy {
    #[serde(default)]
    pub read_roots: Vec<String>,
    #[serde(default)]
    pub write_roots: Vec<String>,
    #[serde(default)]
    pub network: NetworkPolicy,
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default = "default_output_limit")]
    pub output_limit_bytes: usize,
    #[serde(default = "default_cpu_time_seconds")]
    pub cpu_time_seconds: u64,
    #[serde(default = "default_memory_limit_bytes")]
    pub memory_limit_bytes: u64,
    #[serde(default = "default_file_size_limit_bytes")]
    pub file_size_limit_bytes: u64,
    #[serde(default = "default_open_file_limit")]
    pub open_file_limit: u64,
}

impl Default for SandboxPolicy {
    fn default() -> Self {
        Self {
            read_roots: Vec::new(),
            write_roots: Vec::new(),
            network: NetworkPolicy::Deny,
            timeout_ms: default_timeout_ms(),
            output_limit_bytes: default_output_limit(),
            cpu_time_seconds: default_cpu_time_seconds(),
            memory_limit_bytes: default_memory_limit_bytes(),
            file_size_limit_bytes: default_file_size_limit_bytes(),
            open_file_limit: default_open_file_limit(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NetworkPolicy {
    #[default]
    Deny,
    /// Share the runtime's network namespace, including loopback services.
    Allow,
}

fn default_timeout_ms() -> u64 {
    30_000
}

fn default_output_limit() -> usize {
    4 * 1024 * 1024
}

fn default_cpu_time_seconds() -> u64 {
    30
}

fn default_memory_limit_bytes() -> u64 {
    1024 * 1024 * 1024
}

fn default_file_size_limit_bytes() -> u64 {
    256 * 1024 * 1024
}

fn default_open_file_limit() -> u64 {
    128
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RuntimeEvent {
    RunStarted {
        run_id: String,
    },
    ModelStarted {
        turn: u32,
    },
    ModelFinished {
        turn: u32,
        duration_ms: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        usage: Option<ModelTokenUsage>,
    },
    ModelRetrying {
        turn: u32,
        attempt: u32,
        max_attempts: u32,
        reason: String,
    },
    ProviderFailedOver {
        turn: u32,
        from_provider: String,
        to_provider: String,
        reason: String,
    },
    TextDelta {
        text: String,
    },
    ReasoningDelta {
        text: String,
    },
    ToolStarted {
        tool_call_id: String,
        name: String,
        arguments: Value,
    },
    ToolFinished {
        tool_call_id: String,
        name: String,
        output: Value,
        duration_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<ToolFailure>,
    },
    RunCompleted {
        text: String,
        messages: Vec<Value>,
        usage: Option<ModelTokenUsage>,
    },
    RunFailed {
        message: String,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ToolFailure {
    /// Preserve the original model-facing categories for existing adapters.
    #[serde(rename = "type")]
    pub category: String,
    pub code: String,
    pub message: String,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct ModelTokenUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RunResult {
    pub run_id: String,
    pub text: String,
    pub turns: u32,
    pub tool_calls: u32,
    pub messages: Vec<Value>,
    pub usage: Option<ModelTokenUsage>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct RuntimeConfig {
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// Approximate input budget for the sliding conversation window.
    #[serde(default = "default_max_context_tokens")]
    pub max_context_tokens: usize,
    #[serde(default = "default_max_model_retries")]
    pub max_model_retries: u32,
    #[serde(default = "default_retry_backoff_ms")]
    pub retry_backoff_ms: u64,
    #[serde(default = "default_model")]
    pub model: String,
    #[serde(default = "default_max_turns")]
    pub max_turns: u32,
    #[serde(default = "default_max_tool_calls")]
    pub max_tool_calls: u32,
    #[serde(default = "default_max_concurrency")]
    pub max_concurrency: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            system_prompt: None,
            max_context_tokens: default_max_context_tokens(),
            max_model_retries: default_max_model_retries(),
            retry_backoff_ms: default_retry_backoff_ms(),
            model: default_model(),
            max_turns: default_max_turns(),
            max_tool_calls: default_max_tool_calls(),
            max_concurrency: default_max_concurrency(),
            temperature: None,
            max_tokens: None,
        }
    }
}

fn default_model() -> String {
    "deepseek-flash".to_owned()
}

fn default_max_context_tokens() -> usize {
    32_768
}

fn default_max_model_retries() -> u32 {
    2
}

fn default_retry_backoff_ms() -> u64 {
    100
}

fn default_max_turns() -> u32 {
    50
}

fn default_max_tool_calls() -> u32 {
    128
}

fn default_max_concurrency() -> usize {
    4
}
