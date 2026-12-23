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

impl SandboxPolicy {
    pub const ROOT_CONFLICT_ERROR: &'static str = "a filesystem root cannot be in both read_roots and write_roots; write_roots already grants read access, so do not repeat the same path in read_roots";

    pub fn validate_roots(&self) -> Result<(), &'static str> {
        let read: std::collections::HashSet<_> =
            self.read_roots.iter().map(|r| normalize_root(r)).collect();
        if self
            .write_roots
            .iter()
            .any(|w| read.contains(&normalize_root(w)))
        {
            return Err(Self::ROOT_CONFLICT_ERROR);
        }
        Ok(())
    }
}

fn normalize_root(raw: &str) -> std::path::PathBuf {
    let path = std::path::Path::new(raw);
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }
    let mut normalized = std::path::PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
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
        /// Estimated input tokens (history plus tool definitions) for this request.
        estimated_input_tokens: usize,
    },
    ContextCompacted {
        turn: u32,
        /// `summary` when a model summary replaced old messages, `hook` when a
        /// custom compaction hook replaced them, or `truncate` when the sliding
        /// window dropped them instead.
        method: String,
        before_tokens: usize,
        after_tokens: usize,
        /// Truncation only: `summary_skipped`, `summary_failed`,
        /// `summary_oversized`, `hook_skipped`, `hook_failed`, or
        /// `hook_oversized`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fallback_reason: Option<String>,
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
        #[serde(default)]
        code: String,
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

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SummaryFormat {
    /// Strict 4-field JSON object (`goal`, `tool_results`, `decisions`, `pending`).
    #[default]
    Json,
    /// Bounded plain-text summary (also accepts valid 4-field JSON).
    Text,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct CompactionConfig {
    /// Optional custom domain instructions for model-driven context compaction.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Output format accepted for model-driven compaction summaries.
    #[serde(default)]
    pub summary_format: SummaryFormat,
}

impl CompactionConfig {
    pub const MAX_INSTRUCTIONS_CHARS: usize = 4096;

    pub fn validate(&self) -> Result<(), String> {
        if let Some(instructions) = &self.instructions {
            if instructions.contains('\0') {
                return Err("compaction instructions must not contain NUL bytes".into());
            }
            if instructions.trim().is_empty() {
                return Err("compaction instructions must not be empty".into());
            }
            if instructions.chars().count() > Self::MAX_INSTRUCTIONS_CHARS {
                return Err(format!(
                    "compaction instructions must not exceed {} characters",
                    Self::MAX_INSTRUCTIONS_CHARS
                ));
            }
        }
        Ok(())
    }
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
    #[serde(default)]
    pub compaction: CompactionConfig,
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
            compaction: CompactionConfig::default(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_policy_rejects_same_root_in_read_and_write() {
        let policy = SandboxPolicy {
            read_roots: vec!["/nonexistent/workspace/".into()],
            write_roots: vec!["/nonexistent/workspace".into()],
            ..SandboxPolicy::default()
        };
        let err = policy.validate_roots().unwrap_err();
        assert!(err.contains("write_roots already grants read access"));

        let nested = SandboxPolicy {
            read_roots: vec!["/nonexistent/workspace/protected".into()],
            write_roots: vec!["/nonexistent/workspace".into()],
            ..SandboxPolicy::default()
        };
        assert!(nested.validate_roots().is_ok());
    }

    #[test]
    fn compaction_config_validation_and_defaults() {
        let default_cfg: RuntimeConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(default_cfg.compaction, CompactionConfig::default());
        assert_eq!(default_cfg.compaction.summary_format, SummaryFormat::Json);
        assert!(default_cfg.compaction.instructions.is_none());
        assert!(default_cfg.compaction.validate().is_ok());

        let valid = CompactionConfig {
            instructions: Some("Keep SQL queries and error codes.".into()),
            summary_format: SummaryFormat::Text,
        };
        assert!(valid.validate().is_ok());

        let empty = CompactionConfig {
            instructions: Some("   \n\t ".into()),
            summary_format: SummaryFormat::Json,
        };
        assert!(empty.validate().unwrap_err().contains("empty"));

        let nul = CompactionConfig {
            instructions: Some("keep\0facts".into()),
            summary_format: SummaryFormat::Json,
        };
        assert!(nul.validate().unwrap_err().contains("NUL"));

        let exact_limit = CompactionConfig {
            instructions: Some("a".repeat(CompactionConfig::MAX_INSTRUCTIONS_CHARS)),
            summary_format: SummaryFormat::Json,
        };
        assert!(exact_limit.validate().is_ok());

        let too_long = CompactionConfig {
            instructions: Some("a".repeat(CompactionConfig::MAX_INSTRUCTIONS_CHARS + 1)),
            summary_format: SummaryFormat::Json,
        };
        assert!(too_long.validate().unwrap_err().contains("4096"));
    }
}
