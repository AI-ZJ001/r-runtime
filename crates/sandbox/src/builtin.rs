use super::*;
use r_runtime_model::ToolDefinition;
use r_runtime_tools::{SourceTool, ToolSource};
use serde_json::json;
use std::sync::Arc;

#[cfg(target_os = "linux")]
pub(super) const BINARIES: &[&str] = &["/usr/bin", "/bin"];
#[cfg(target_os = "linux")]
pub(super) const LIBRARIES: &[&str] = &["/usr/lib", "/usr/lib64", "/lib", "/lib64"];

pub struct BuiltinSource {
    executor: Arc<SandboxedPythonExecutor>,
    policy: SandboxPolicy,
    tools: Vec<SourceTool>,
}

impl BuiltinSource {
    pub fn new(
        executor: Arc<SandboxedPythonExecutor>,
        names: Vec<String>,
        policy: SandboxPolicy,
    ) -> Result<Self, ToolError> {
        if !(1..=16 * 1024 * 1024).contains(&policy.output_limit_bytes) {
            return Err(ToolError::InvalidRegistration(
                "invalid builtin output limit".into(),
            ));
        }
        let mut tools = Vec::new();
        for name in names {
            let (description, keys): (_, &[&str]) = match name.as_str() {
                "bash" => (
                    "Run /bin/bash -c in a fresh sandbox. Returns exit_code, stdout, stderr and truncated.",
                    &["command"],
                ),
                "read_file" => (
                    "Read text at an absolute path under a granted root. Returns content and truncated.",
                    &["path"],
                ),
                "write_file" => (
                    "Create or overwrite a UTF-8 file at an absolute path under a write root.",
                    &["path", "content"],
                ),
                "list_dir" => (
                    "List entry names at an absolute directory path under a granted root.",
                    &["path"],
                ),
                _ => {
                    return Err(ToolError::InvalidRegistration(format!(
                        "unknown builtin tool: {name}"
                    )));
                }
            };
            let properties: serde_json::Map<_, _> = keys
                .iter()
                .map(|&key| (key.to_owned(), json!({"type":"string"})))
                .collect();
            tools.push(SourceTool {
                original_name: name.clone(),
                definition: ToolDefinition {
                    name,
                    description: description.into(),
                    parameters: json!({"type":"object", "properties":properties, "required":keys, "additionalProperties":false}),
                },
                timeout_ms: policy.timeout_ms,
                parallel_safe: false,
            });
        }
        Ok(Self {
            executor,
            policy,
            tools,
        })
    }

    #[cfg(target_os = "linux")]
    async fn execute(
        &self,
        name: &str,
        args: Value,
        cancellation: CancellationToken,
    ) -> Result<Value, SandboxError> {
        use std::os::unix::process::ExitStatusExt;

        let paths = resolve_mounts(&self.policy, &[], &[])?;
        for (root, writable) in &paths.mounts {
            if *writable
                && BINARIES.iter().chain(LIBRARIES).any(|system| {
                    root.path.starts_with(system) || Path::new(system).starts_with(&root.path)
                })
            {
                return Err(SandboxError::InvalidPolicy(
                    "write roots cannot overlap system mounts".into(),
                ));
            }
        }
        let mut bytes_written = 0;
        let input = if name == "bash" {
            let command = args["command"]
                .as_str()
                .ok_or(SandboxError::InvalidResult)?;
            if command.contains('\0') {
                return Err(SandboxError::InvalidPolicy("invalid NUL in command".into()));
            }
            command.to_owned()
        } else {
            let path = args["path"].as_str().ok_or(SandboxError::InvalidResult)?;
            check_path(&paths, path, name == "write_file")?;
            let content = if name == "write_file" {
                args["content"]
                    .as_str()
                    .ok_or(SandboxError::InvalidResult)?
            } else {
                ""
            };
            bytes_written = content.len();
            format!("{path}\0{content}")
        };
        let Output {
            status,
            stdout: (stdout, mut truncated),
            stderr: (stderr, stderr_truncated),
            write_result,
        } = self
            .executor
            .run_sandbox(
                &self.policy,
                &paths,
                Worker::Builtin(name),
                input.as_bytes(),
                cancellation,
            )
            .await?;
        let Some(stderr) = stderr.strip_prefix(&[0]) else {
            return Err(SandboxError::Setup(format!(
                "builtin worker failed to start ({status})"
            )));
        };
        write_result.map_err(|_| SandboxError::Setup("could not write builtin request".into()))?;
        let mut remaining = self.policy.output_limit_bytes.min(MAX_RESULT_BYTES);
        if name == "bash" {
            let exit_code = status
                .code()
                .unwrap_or_else(|| 128 + status.signal().unwrap_or_default());
            let stdout = limited_text(&stdout, &mut remaining, &mut truncated);
            let stderr = limited_text(stderr, &mut remaining, &mut truncated);
            return Ok(
                json!({"exit_code":exit_code, "stdout":stdout, "stderr":stderr, "truncated":truncated || stderr_truncated}),
            );
        }
        if !status.success() {
            return Err(SandboxError::Worker(
                "file operation failed. Check permissions, path and symbolic links".into(),
            ));
        }
        match name {
            "write_file" => Ok(json!({"bytes_written":bytes_written})),
            "read_file" => {
                let content = limited_text(&stdout, &mut remaining, &mut truncated);
                Ok(json!({"content":content,"truncated":truncated}))
            }
            "list_dir" => {
                let mut entries = Vec::new();
                for entry in stdout.split_inclusive(|b| *b == 0) {
                    let Some(bytes) = entry.strip_suffix(&[0]) else {
                        break;
                    };
                    let entry = String::from_utf8_lossy(bytes);
                    let size = json!(entry).to_string().len() + 1;
                    if size > remaining {
                        truncated = true;
                        break;
                    }
                    entries.push(entry);
                    remaining -= size;
                }
                Ok(json!({"entries":entries, "truncated":truncated}))
            }
            _ => Err(SandboxError::InvalidResult),
        }
    }
}

#[async_trait]
impl ToolSource for BuiltinSource {
    async fn list(&self) -> Result<Vec<SourceTool>, ToolError> {
        Ok(self.tools.clone())
    }

    async fn call(
        &self,
        name: &str,
        _: ToolCall,
        args: Value,
        cancellation: CancellationToken,
    ) -> Result<Value, ToolError> {
        if !self.tools.iter().any(|t| t.original_name == name) {
            return Err(ToolError::UnknownTool(name.into()));
        }
        #[cfg(target_os = "linux")]
        return self
            .execute(name, args, cancellation)
            .await
            .map_err(|e| tool_error(name.into(), e));
        #[cfg(not(target_os = "linux"))]
        Err(ToolError::WorkerFailedToStart {
            tool: name.into(),
            message: SandboxError::UnsupportedPlatform.to_string(),
        })
    }
}

#[cfg(target_os = "linux")]
fn check_path(paths: &ResolvedPaths, path: &str, write: bool) -> Result<(), SandboxError> {
    use std::path::Component;
    let target = Path::new(path);
    if path.contains('\0')
        || !target.is_absolute()
        || (write && (path.ends_with('/') || path.ends_with("/.")))
        || target.components().any(|c| c == Component::ParentDir)
    {
        return Err(SandboxError::InvalidPolicy(
            "expected an absolute path without '..' or NUL and a file name for writes".into(),
        ));
    }
    // Mounts are ordered parent first. Only the most specific grant applies.
    match paths
        .mounts
        .iter()
        .rev()
        .find(|(root, _)| target.starts_with(&root.path))
    {
        Some((_, true)) => Ok(()),
        Some(_) if !write => Ok(()),
        _ if write => Err(SandboxError::InvalidPolicy(
            "write_file requires a path inside write_roots".into(),
        )),
        _ => Err(SandboxError::InvalidPolicy(
            "path outside read_roots and write_roots".into(),
        )),
    }
}

// Charge escaped JSON payload bytes while preserving exit and truncation metadata.
#[cfg(target_os = "linux")]
fn limited_text(bytes: &[u8], remaining: &mut usize, truncated: &mut bool) -> String {
    let text = String::from_utf8_lossy(bytes);
    for (index, ch) in text.char_indices() {
        let cost = match ch {
            '"' | '\\' | '\n' | '\r' | '\t' | '\x08' | '\x0c' => 2,
            '\0'..='\x1f' => 6,
            _ => ch.len_utf8(),
        };
        if cost > *remaining {
            *truncated = true;
            return text[..index].to_owned();
        }
        *remaining -= cost;
    }
    text.into_owned()
}

#[cfg(target_os = "linux")]
pub(super) fn configure(
    command: &mut Command,
    name: &str,
    policy: &SandboxPolicy,
) -> Result<std::fs::File, SandboxError> {
    use std::{
        io::{Seek, Write},
        os::fd::AsRawFd,
    };
    let failed = |_| SandboxError::Setup("could not prepare builtin worker".into());
    let mut worker = tempfile::tempfile().map_err(failed)?;
    worker
        .write_all(include_bytes!(concat!(env!("OUT_DIR"), "/worker")))
        .map_err(failed)?;
    worker.rewind().map_err(failed)?;
    command
        .args(["--perms", "0555", "--ro-bind-data"])
        .arg(worker.as_raw_fd().to_string())
        .args(["/worker", "--", "/worker", name])
        .arg((libc::O_NOFOLLOW | libc::O_NONBLOCK).to_string())
        .arg(policy.output_limit_bytes.min(MAX_RESULT_BYTES).to_string());
    for (resource, limit) in [
        (libc::RLIMIT_CPU, policy.cpu_time_seconds),
        (libc::RLIMIT_AS, policy.memory_limit_bytes),
        (libc::RLIMIT_FSIZE, policy.file_size_limit_bytes),
        (libc::RLIMIT_NOFILE, policy.open_file_limit),
    ] {
        command.arg(resource.to_string()).arg(limit.to_string());
    }
    Ok(worker)
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn escaped_output_preserves_utf8_and_budget() {
    let mut remaining = 7;
    let mut truncated = false;
    assert_eq!(
        limited_text("好\n好".as_bytes(), &mut remaining, &mut truncated),
        "好\n"
    );
    assert!(truncated);
    assert_eq!(remaining, 2);
}
