use super::*;
use r_runtime_model::ToolDefinition;
use r_runtime_tools::{SourceTool, ToolSource};
use serde_json::json;
use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[cfg(target_os = "linux")]
pub(super) const BINARIES: &[&str] = &["/usr/bin", "/bin"];
#[cfg(target_os = "linux")]
pub(super) const LIBRARIES: &[&str] = &["/usr/lib", "/usr/lib64", "/lib", "/lib64"];

type SessionSlot = Arc<tokio::sync::Mutex<BashSession>>;
type SessionMap = Arc<tokio::sync::Mutex<HashMap<String, SessionSlot>>>;

pub struct BuiltinSource {
    executor: Arc<SandboxedPythonExecutor>,
    policy: SandboxPolicy,
    tools: Vec<SourceTool>,
    sessions: Option<SessionMap>,
    session_names: Vec<String>,
    session_idle_ms: u64,
    janitor_started: std::sync::atomic::AtomicBool,
}

fn parameters(name: &str, session_names: &[String]) -> Option<(String, Value)> {
    let string = |description: &str| json!({"type": "string", "description": description});
    Some(match name {
        "bash" => {
            let mut properties = serde_json::Map::new();
            properties.insert("command".into(), string("Command passed to bash -c"));
            properties.insert(
                "cwd".into(),
                string("Optional absolute working directory under a granted root"),
            );
            if !session_names.is_empty() {
                properties.insert(
                    "session".into(),
                    json!({
                        "type": "string",
                        "enum": session_names,
                        "description": "Optional host-approved persistent bash session",
                    }),
                );
            }
            (
                "Run /bin/bash -c in a fresh sandbox, or in a named persistent session when session is set. Combine related commands in one call with && or ;. Returns exit_code, stdout, stderr and truncated."
                    .into(),
                json!({
                    "type": "object",
                    "properties": properties,
                    "required": ["command"],
                    "additionalProperties": false,
                }),
            )
        }
        "read_file" => (
            "Read text lines at an absolute path under a granted root. Returns numbered content, line range, total_lines and truncated."
                .into(),
            json!({
                "type": "object",
                "properties": {
                    "path": string("Absolute file path under a granted root"),
                    "offset": {"type": "integer", "minimum": 1, "description": "1-based first line to read"},
                    "limit": {"type": "integer", "minimum": 1, "description": "Maximum lines to return"},
                },
                "required": ["path"],
                "additionalProperties": false,
            }),
        ),
        "write_file" => (
            "Create or overwrite a UTF-8 file at an absolute path under a write root. Creates missing parent directories."
                .into(),
            json!({
                "type": "object",
                "properties": {
                    "path": string("Absolute file path under a write root"),
                    "content": string("UTF-8 file content"),
                },
                "required": ["path", "content"],
                "additionalProperties": false,
            }),
        ),
        "edit_file" => (
            "Replace exact text in a UTF-8 file at an absolute path under a write root."
                .into(),
            json!({
                "type": "object",
                "properties": {
                    "path": string("Absolute file path under a write root"),
                    "old_string": string("Exact text to replace"),
                    "new_string": string("Replacement text"),
                    "replace_all": {"type": "boolean", "description": "Replace every match instead of requiring a unique match"},
                },
                "required": ["path", "old_string", "new_string"],
                "additionalProperties": false,
            }),
        ),
        "apply_patch" => (
            "Apply multiple file writes, edits, or deletions in one call. Creates missing parent directories for writes."
                .into(),
            json!({
                "type": "object",
                "properties": {
                    "changes": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": string("Absolute file path under a write root"),
                                "content": string("Full file content for create/replace"),
                                "old_string": string("Exact text to replace for an edit"),
                                "new_string": string("Replacement text for an edit"),
                                "replace_all": {"type": "boolean", "description": "Replace every edit match"},
                                "delete": {"type": "boolean", "description": "Delete the file"},
                            },
                            "required": ["path"],
                            "additionalProperties": false,
                        },
                    },
                },
                "required": ["changes"],
                "additionalProperties": false,
            }),
        ),
        "list_dir" => (
            "List entry names at an absolute directory path under a granted root.".into(),
            json!({
                "type": "object",
                "properties": {
                    "path": string("Absolute directory path under a granted root"),
                },
                "required": ["path"],
                "additionalProperties": false,
            }),
        ),
        "grep" => (
            "Search readable files under a granted root with a regular expression. Respects .gitignore and returns path, line and text."
                .into(),
            json!({
                "type": "object",
                "properties": {
                    "pattern": string("Regular expression to search for"),
                    "path": string("Optional absolute file or directory under a granted root"),
                    "glob": string("Optional glob filtering file paths, e.g. **/*.rs"),
                    "case_insensitive": {"type": "boolean", "description": "Case-insensitive matching"},
                },
                "required": ["pattern"],
                "additionalProperties": false,
            }),
        ),
        "glob" => (
            "Find files under a granted root matching a glob pattern. Respects .gitignore."
                .into(),
            json!({
                "type": "object",
                "properties": {
                    "pattern": string("Glob pattern such as **/*.rs"),
                    "path": string("Optional absolute directory under a granted root"),
                },
                "required": ["pattern"],
                "additionalProperties": false,
            }),
        ),
        _ => return None,
    })
}

impl BuiltinSource {
    pub fn new(
        executor: Arc<SandboxedPythonExecutor>,
        names: Vec<String>,
        policy: SandboxPolicy,
    ) -> Result<Self, ToolError> {
        Self::new_with_sessions(executor, names, policy, Vec::new(), 300_000)
    }

    pub fn new_with_sessions(
        executor: Arc<SandboxedPythonExecutor>,
        names: Vec<String>,
        policy: SandboxPolicy,
        session_names: Vec<String>,
        session_idle_ms: u64,
    ) -> Result<Self, ToolError> {
        if !(1..=16 * 1024 * 1024).contains(&policy.output_limit_bytes) {
            return Err(ToolError::InvalidRegistration(
                "invalid builtin output limit".into(),
            ));
        }
        if !(1..=24 * 3_600_000).contains(&session_idle_ms) {
            return Err(ToolError::InvalidRegistration(
                "invalid bash session idle timeout".into(),
            ));
        }
        let mut allowed = Vec::new();
        for name in session_names {
            validate_session_name(&name)
                .map_err(|err| ToolError::InvalidRegistration(err.to_string()))?;
            if allowed.contains(&name) {
                return Err(ToolError::InvalidRegistration(format!(
                    "duplicate bash session name: {name}"
                )));
            }
            allowed.push(name);
        }
        let mut tools = Vec::new();
        for name in names {
            let Some((description, parameters)) = parameters(&name, &allowed) else {
                return Err(ToolError::InvalidRegistration(format!(
                    "unknown builtin tool: {name}"
                )));
            };
            let timeout_ms = if name == "bash" && !allowed.is_empty() {
                policy.timeout_ms.saturating_add(2_000).min(600_000)
            } else {
                policy.timeout_ms
            };
            tools.push(SourceTool {
                parallel_safe: matches!(name.as_str(), "read_file" | "list_dir" | "grep" | "glob"),
                original_name: name.clone(),
                definition: ToolDefinition {
                    name,
                    description,
                    parameters,
                },
                timeout_ms,
            });
        }
        Ok(Self {
            executor,
            policy,
            tools,
            sessions: (!allowed.is_empty())
                .then(|| Arc::new(tokio::sync::Mutex::new(HashMap::new()))),
            session_names: allowed,
            session_idle_ms,
            janitor_started: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub async fn close_bash_session(&self, name: &str) -> bool {
        let Some(sessions) = &self.sessions else {
            return false;
        };
        sessions.lock().await.remove(name).is_some()
    }

    fn start_janitor(&self, sessions: &SessionMap) {
        if self
            .janitor_started
            .swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            self.janitor_started
                .store(false, std::sync::atomic::Ordering::SeqCst);
            return;
        };
        let weak = Arc::downgrade(sessions);
        let idle = self.session_idle_ms;
        handle.spawn(async move {
            let period = (idle / 2).clamp(100, 30_000);
            loop {
                tokio::time::sleep(Duration::from_millis(period)).await;
                let Some(sessions) = weak.upgrade() else {
                    break;
                };
                let mut map = sessions.lock().await;
                map.retain(|_, slot| match slot.try_lock() {
                    Ok(session) => session.last_used.elapsed().as_millis() < idle as u128,
                    Err(_) => true,
                });
            }
        });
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
        if let Some(sessions) = &self.sessions {
            let mut map = sessions.lock().await;
            map.retain(|_, slot| match slot.try_lock() {
                Ok(session) => {
                    session.last_used.elapsed().as_millis() < self.session_idle_ms as u128
                }
                Err(_) => true,
            });
        }
        if name == "bash"
            && let Some(session) = args
                .get("session")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        {
            if self.sessions.is_none() {
                return Err(SandboxError::InvalidPolicy(
                    "bash sessions are not enabled".into(),
                ));
            }
            validate_session_name(session)?;
            if !self.session_names.iter().any(|allowed| allowed == session) {
                return Err(SandboxError::InvalidPolicy(
                    "session name is not allowed".into(),
                ));
            }
            let command = args["command"]
                .as_str()
                .ok_or(SandboxError::InvalidResult)?;
            if command.contains('\0') {
                return Err(SandboxError::InvalidPolicy("invalid NUL in command".into()));
            }
            let cwd = match args.get("cwd").and_then(Value::as_str) {
                Some(cwd) => {
                    if cwd.contains('\0') {
                        return Err(SandboxError::InvalidPolicy("invalid NUL in cwd".into()));
                    }
                    check_path(&paths, cwd, false)?;
                    cwd
                }
                None => "",
            };
            return self
                .execute_bash_session(session, command, cwd, &paths, cancellation)
                .await;
        }
        if name == "grep" || name == "glob" {
            let paths = paths.clone();
            let args = args.clone();
            let policy_limit = self.policy.output_limit_bytes.min(MAX_RESULT_BYTES);
            let task_name = name.to_owned();
            return tokio::task::spawn_blocking(move || {
                native_search(&task_name, &args, &paths, &cancellation, policy_limit)
            })
            .await
            .map_err(|_| SandboxError::Worker("search task failed".into()))?;
        }
        let mut bytes_written = 0;
        let mut applied = Vec::new();
        let input: Vec<u8> = match name {
            "apply_patch" => {
                let changes = args
                    .get("changes")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        SandboxError::InvalidPolicy("apply_patch requires a changes array".into())
                    })?;
                if changes.is_empty() || changes.len() > 10_000 {
                    return Err(SandboxError::InvalidPolicy(
                        "apply_patch needs between 1 and 10000 changes".into(),
                    ));
                }
                let mut data = Vec::new();
                push_u32(&mut data, changes.len() as u32);
                for change in changes {
                    let object = change.as_object().ok_or_else(|| {
                        SandboxError::InvalidPolicy("each change must be an object".into())
                    })?;
                    let path = object.get("path").and_then(Value::as_str).ok_or_else(|| {
                        SandboxError::InvalidPolicy("each change needs a path".into())
                    })?;
                    check_path(&paths, path, true)?;
                    let delete = object
                        .get("delete")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let content = object.get("content").and_then(Value::as_str);
                    let old = object.get("old_string").and_then(Value::as_str);
                    let new = object.get("new_string").and_then(Value::as_str);
                    let replace_all = object
                        .get("replace_all")
                        .and_then(Value::as_bool)
                        .unwrap_or(false);
                    let action = if delete {
                        if content.is_some() || old.is_some() || new.is_some() || replace_all {
                            return Err(SandboxError::InvalidPolicy(
                                "delete cannot combine with content or edit fields".into(),
                            ));
                        }
                        data.push(2);
                        push_bytes(&mut data, path.as_bytes());
                        "delete"
                    } else if let Some(content) = content {
                        if old.is_some() || new.is_some() || replace_all {
                            return Err(SandboxError::InvalidPolicy(
                                "content cannot combine with edit fields".into(),
                            ));
                        }
                        data.push(0);
                        push_bytes(&mut data, path.as_bytes());
                        push_bytes(&mut data, content.as_bytes());
                        "write"
                    } else {
                        let old = old.ok_or_else(|| {
                            SandboxError::InvalidPolicy(
                                "change needs content, old_string/new_string, or delete".into(),
                            )
                        })?;
                        let new = new.ok_or_else(|| {
                            SandboxError::InvalidPolicy(
                                "change needs content, old_string/new_string, or delete".into(),
                            )
                        })?;
                        data.push(1);
                        push_bytes(&mut data, path.as_bytes());
                        push_bytes(&mut data, old.as_bytes());
                        push_bytes(&mut data, new.as_bytes());
                        data.push(u8::from(replace_all));
                        "edit"
                    };
                    applied.push(json!({"path": path, "action": action}));
                }
                data
            }
            "bash" => {
                let command = args["command"]
                    .as_str()
                    .ok_or(SandboxError::InvalidResult)?;
                if command.contains('\0') {
                    return Err(SandboxError::InvalidPolicy("invalid NUL in command".into()));
                }
                let cwd = match args.get("cwd").and_then(Value::as_str) {
                    Some(cwd) => {
                        if cwd.contains('\0') {
                            return Err(SandboxError::InvalidPolicy("invalid NUL in cwd".into()));
                        }
                        check_path(&paths, cwd, false)?;
                        cwd
                    }
                    None => "",
                };
                format!("{command}\0{cwd}").into_bytes()
            }
            "read_file" => {
                let path = args["path"].as_str().ok_or(SandboxError::InvalidResult)?;
                check_path(&paths, path, false)?;
                let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(1);
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(0);
                if offset == 0 || args.get("limit").is_some_and(|v| v.as_u64() == Some(0)) {
                    return Err(SandboxError::InvalidPolicy(
                        "offset and limit must be positive".into(),
                    ));
                }
                format!("{path}\0{offset}\0{limit}").into_bytes()
            }
            "write_file" => {
                let path = args["path"].as_str().ok_or(SandboxError::InvalidResult)?;
                check_path(&paths, path, true)?;
                let content = args["content"]
                    .as_str()
                    .ok_or(SandboxError::InvalidResult)?;
                bytes_written = content.len();
                format!("{path}\0{content}").into_bytes()
            }
            "edit_file" => {
                let path = args["path"].as_str().ok_or(SandboxError::InvalidResult)?;
                check_path(&paths, path, true)?;
                let old = args["old_string"]
                    .as_str()
                    .ok_or(SandboxError::InvalidResult)?;
                let new = args["new_string"]
                    .as_str()
                    .ok_or(SandboxError::InvalidResult)?;
                if path.contains('\0') || old.contains('\0') || new.contains('\0') {
                    return Err(SandboxError::InvalidPolicy(
                        "edit_file arguments cannot contain NUL".into(),
                    ));
                }
                let replace_all = args
                    .get("replace_all")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                format!("{path}\0{old}\0{new}\0{}", u8::from(replace_all)).into_bytes()
            }
            "list_dir" => {
                let path = args["path"].as_str().ok_or(SandboxError::InvalidResult)?;
                check_path(&paths, path, false)?;
                path.as_bytes().to_vec()
            }
            _ => return Err(SandboxError::InvalidResult),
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
                Worker::Builtin(name.to_owned()),
                &input,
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
            return Err(SandboxError::Worker(file_error(stderr)));
        }
        match name {
            "write_file" => Ok(json!({"bytes_written":bytes_written})),
            "apply_patch" => Ok(json!({"applied": applied})),
            "edit_file" => {
                let count = std::str::from_utf8(&stdout)
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .ok_or(SandboxError::InvalidResult)?;
                Ok(json!({"replacements": count}))
            }
            "read_file" => read_result(&stdout, truncated, &mut remaining),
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

    #[cfg(target_os = "linux")]
    async fn execute_bash_session(
        &self,
        session_name: &str,
        command: &str,
        cwd: &str,
        paths: &ResolvedPaths,
        cancellation: CancellationToken,
    ) -> Result<Value, SandboxError> {
        let sessions = self
            .sessions
            .as_ref()
            .ok_or_else(|| SandboxError::InvalidPolicy("bash sessions are not enabled".into()))?;
        self.start_janitor(sessions);
        let slot = {
            let mut map = sessions.lock().await;
            if let Some(slot) = map.get(session_name) {
                slot.clone()
            } else {
                let prepared = self
                    .executor
                    .spawn_session(&self.policy, paths, cancellation.clone())
                    .await?;
                let slot = Arc::new(tokio::sync::Mutex::new(BashSession::new(prepared)?));
                map.insert(session_name.to_owned(), slot.clone());
                slot
            }
        };
        let mut session = tokio::select! {
            _ = cancellation.cancelled() => return Err(SandboxError::Cancelled),
            guard = slot.lock() => guard,
        };
        let command_text = if cwd.is_empty() {
            command.to_owned()
        } else {
            format!("builtin cd -- {} && {{\n{command}\n}}", shell_quote(cwd))
        };
        let timeout = self.policy.timeout_ms.min(u32::MAX as u64) as u32;
        let result = session.command(&command_text, timeout, &cancellation).await;
        match result {
            Ok(output) => {
                session.last_used = Instant::now();
                let mut remaining = self.policy.output_limit_bytes.min(MAX_RESULT_BYTES);
                let mut truncated = output.truncated;
                let stdout = limited_text(&output.stdout, &mut remaining, &mut truncated);
                let stderr = limited_text(&output.stderr, &mut remaining, &mut truncated);
                Ok(json!({
                    "exit_code": output.exit_code,
                    "stdout": stdout,
                    "stderr": stderr,
                    "truncated": truncated,
                }))
            }
            Err(error) => {
                drop(session);
                remove_session(sessions, session_name, &slot).await;
                Err(error)
            }
        }
    }
}

#[cfg(target_os = "linux")]
struct SessionOutput {
    exit_code: i32,
    truncated: bool,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

#[cfg(target_os = "linux")]
struct BashSession {
    _guard: PreparedSandbox,
    stdin: tokio::process::ChildStdin,
    stdout: tokio::process::ChildStdout,
    last_used: Instant,
}

#[cfg(target_os = "linux")]
impl BashSession {
    fn new(mut prepared: PreparedSandbox) -> Result<Self, SandboxError> {
        let stdin = prepared
            .stdin
            .take()
            .ok_or_else(|| SandboxError::Setup("session stdin was unavailable".into()))?;
        let stdout = prepared
            .stdout
            .take()
            .ok_or_else(|| SandboxError::Setup("session stdout was unavailable".into()))?;
        Ok(Self {
            _guard: prepared,
            stdin,
            stdout,
            last_used: Instant::now(),
        })
    }

    async fn command(
        &mut self,
        command: &str,
        timeout_ms: u32,
        cancellation: &CancellationToken,
    ) -> Result<SessionOutput, SandboxError> {
        let bytes = command.as_bytes();
        if bytes.len() > 1024 * 1024 {
            return Err(SandboxError::InvalidPolicy(
                "session command exceeds 1 MiB".into(),
            ));
        }
        let mut header = [0_u8; 8];
        header[0..4].copy_from_slice(&(bytes.len() as u32).to_be_bytes());
        header[4..8].copy_from_slice(&timeout_ms.to_be_bytes());
        let exchange = async {
            self.stdin.write_all(&header).await.map_err(session_io)?;
            self.stdin.write_all(bytes).await.map_err(session_io)?;
            self.stdin.flush().await.map_err(session_io)?;
            let mut header = [0_u8; 24];
            self.stdout
                .read_exact(&mut header)
                .await
                .map_err(session_io)?;
            let status = u32::from_be_bytes(header[0..4].try_into().unwrap());
            let exit_code = i32::from_be_bytes(header[4..8].try_into().unwrap());
            let truncated = u32::from_be_bytes(header[8..12].try_into().unwrap()) != 0;
            let out_len = u32::from_be_bytes(header[12..16].try_into().unwrap()) as usize;
            let err_len = u32::from_be_bytes(header[16..20].try_into().unwrap()) as usize;
            let msg_len = u32::from_be_bytes(header[20..24].try_into().unwrap()) as usize;
            if out_len > 16 * 1024 * 1024 || err_len > 16 * 1024 * 1024 || msg_len > 1024 {
                return Err(SandboxError::InvalidResult);
            }
            let mut stdout = vec![0_u8; out_len];
            let mut stderr = vec![0_u8; err_len];
            let mut message = vec![0_u8; msg_len];
            if out_len > 0 {
                self.stdout
                    .read_exact(&mut stdout)
                    .await
                    .map_err(session_io)?;
            }
            if err_len > 0 {
                self.stdout
                    .read_exact(&mut stderr)
                    .await
                    .map_err(session_io)?;
            }
            if msg_len > 0 {
                self.stdout
                    .read_exact(&mut message)
                    .await
                    .map_err(session_io)?;
            }
            if status != 0 {
                return Err(SandboxError::Worker(if message.is_empty() {
                    "bash session ended".into()
                } else {
                    String::from_utf8_lossy(&message).into_owned()
                }));
            }
            Ok(SessionOutput {
                exit_code,
                truncated,
                stdout,
                stderr,
            })
        };
        tokio::select! {
            _ = cancellation.cancelled() => Err(SandboxError::Cancelled),
            result = tokio::time::timeout(
                Duration::from_millis(timeout_ms as u64 + 1200),
                exchange,
            ) => match result {
                Ok(output) => output,
                Err(_) => Err(SandboxError::Worker("bash session did not respond".into())),
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn session_io(error: std::io::Error) -> SandboxError {
    SandboxError::Worker(format!("bash session I/O failed: {error}"))
}

#[cfg(target_os = "linux")]
fn validate_session_name(name: &str) -> Result<(), SandboxError> {
    if name.is_empty()
        || name.len() > 64
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(SandboxError::InvalidPolicy(
            "session name must match [A-Za-z0-9_-]{1,64}".into(),
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

#[cfg(target_os = "linux")]
async fn remove_session(sessions: &SessionMap, name: &str, slot: &SessionSlot) {
    let mut map = sessions.lock().await;
    if map.get(name).is_some_and(|entry| Arc::ptr_eq(entry, slot)) {
        map.remove(name);
    }
}

#[cfg(target_os = "linux")]
fn push_u32(buffer: &mut Vec<u8>, value: u32) {
    buffer.extend_from_slice(&value.to_be_bytes());
}

#[cfg(target_os = "linux")]
fn push_bytes(buffer: &mut Vec<u8>, value: &[u8]) {
    push_u32(buffer, value.len() as u32);
    buffer.extend_from_slice(value);
}

const MAX_SEARCH_FILE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_SEARCH_MATCHES: usize = 1000;

fn search_root(paths: &ResolvedPaths, requested: Option<&str>) -> Result<PathBuf, SandboxError> {
    let root = match requested {
        Some(path) => {
            check_path(paths, path, false)?;
            PathBuf::from(path)
        }
        None => paths
            .mounts
            .first()
            .map(|(root, _)| root.path.clone())
            .ok_or_else(|| {
                SandboxError::InvalidPolicy(
                    "search requires an absolute path under a granted root".into(),
                )
            })?,
    };
    let canonical = std::fs::canonicalize(&root)
        .map_err(|_| SandboxError::InvalidPolicy("search path does not exist".into()))?;
    let allowed = paths
        .mounts
        .iter()
        .any(|(mount, _)| canonical.starts_with(&mount.path));
    if !allowed {
        return Err(SandboxError::InvalidPolicy(
            "search path resolves outside granted roots".into(),
        ));
    }
    Ok(root)
}

fn build_walker(root: &Path) -> ignore::Walk {
    ignore::WalkBuilder::new(root)
        .follow_links(false)
        .hidden(true)
        .git_ignore(true)
        .git_exclude(true)
        .require_git(false)
        .same_file_system(true)
        .build()
}

fn native_search(
    name: &str,
    args: &Value,
    paths: &ResolvedPaths,
    cancellation: &CancellationToken,
    output_limit: usize,
) -> Result<Value, SandboxError> {
    let root = search_root(paths, args.get("path").and_then(Value::as_str))?;
    let mut remaining = output_limit;
    let mut items = Vec::new();
    let mut truncated = false;
    if name == "grep" {
        let pattern = args["pattern"]
            .as_str()
            .ok_or(SandboxError::InvalidResult)?;
        let regex = regex::RegexBuilder::new(pattern)
            .case_insensitive(
                args.get("case_insensitive")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            )
            .build()
            .map_err(|error| SandboxError::InvalidPolicy(format!("invalid regex: {error}")))?;
        let glob = match args
            .get("glob")
            .and_then(Value::as_str)
            .filter(|g| !g.is_empty())
        {
            Some(pattern) => Some(
                globset::GlobBuilder::new(pattern)
                    .build()
                    .map_err(|error| SandboxError::InvalidPolicy(format!("invalid glob: {error}")))?
                    .compile_matcher(),
            ),
            None => None,
        };
        'outer: for entry in build_walker(&root) {
            if cancellation.is_cancelled() {
                return Err(SandboxError::Cancelled);
            }
            let Ok(entry) = entry else { continue };
            if !entry.file_type().is_some_and(|kind| kind.is_file()) {
                continue;
            }
            let path = entry.path();
            if let Some(matcher) = &glob {
                let relative = path.strip_prefix(&root).unwrap_or(path);
                let relative_string = relative.to_string_lossy().replace('\\', "/");
                let matches = if pattern.contains('/') {
                    matcher.is_match(relative_string.as_str())
                } else {
                    matcher.is_match(
                        path.file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .as_ref(),
                    ) || matcher.is_match(relative_string.as_str())
                };
                if !matches {
                    continue;
                }
            }
            if entry
                .metadata()
                .ok()
                .is_some_and(|meta| meta.len() > MAX_SEARCH_FILE_BYTES)
            {
                continue;
            }
            let Ok(bytes) = std::fs::read(path) else {
                continue;
            };
            if bytes.contains(&0) {
                continue;
            }
            let Ok(text) = std::str::from_utf8(&bytes) else {
                continue;
            };
            for (index, line) in text.lines().enumerate() {
                if !regex.is_match(line) {
                    continue;
                }
                let text: String = line.chars().take(500).collect();
                let item = json!({
                    "path": path.to_string_lossy(),
                    "line": index + 1,
                    "text": text,
                });
                let size = serde_json::to_string(&item)
                    .map(|value| value.len() + 1)
                    .unwrap_or(0);
                if size > remaining || items.len() >= MAX_SEARCH_MATCHES {
                    truncated = true;
                    break 'outer;
                }
                remaining -= size;
                items.push(item);
            }
        }
        Ok(json!({"matches": items, "truncated": truncated}))
    } else {
        let pattern = args["pattern"]
            .as_str()
            .ok_or(SandboxError::InvalidResult)?;
        let glob = globset::GlobBuilder::new(pattern)
            .build()
            .map_err(|error| SandboxError::InvalidPolicy(format!("invalid glob: {error}")))?
            .compile_matcher();
        let has_slash = pattern.contains('/');
        for entry in build_walker(&root) {
            if cancellation.is_cancelled() {
                return Err(SandboxError::Cancelled);
            }
            let Ok(entry) = entry else { continue };
            if !entry.file_type().is_some_and(|kind| kind.is_file()) {
                continue;
            }
            let path = entry.path();
            let relative = path.strip_prefix(&root).unwrap_or(path);
            let relative_string = relative.to_string_lossy().replace('\\', "/");
            let matches = if has_slash {
                glob.is_match(relative_string.as_str())
                    || glob.is_match(path.to_string_lossy().as_ref())
            } else {
                glob.is_match(
                    path.file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .as_ref(),
                ) || glob.is_match(relative_string.as_str())
            };
            if !matches {
                continue;
            }
            let item = path.to_string_lossy().into_owned();
            let size = json!(item).to_string().len() + 1;
            if size > remaining || items.len() >= MAX_SEARCH_MATCHES {
                truncated = true;
                break;
            }
            remaining -= size;
            items.push(Value::String(item));
        }
        Ok(json!({"paths": items, "truncated": truncated}))
    }
}

#[cfg(target_os = "linux")]
fn read_result(
    stdout: &[u8],
    raw_truncated: bool,
    remaining: &mut usize,
) -> Result<Value, SandboxError> {
    let split = stdout
        .iter()
        .position(|byte| *byte == b'\n')
        .ok_or(SandboxError::InvalidResult)?;
    let header = std::str::from_utf8(&stdout[..split]).map_err(|_| SandboxError::InvalidResult)?;
    let mut fields = header.split_whitespace();
    if fields.next() != Some("RRREAD") {
        return Err(SandboxError::InvalidResult);
    }
    let parse = |fields: &mut std::str::SplitWhitespace<'_>| -> Result<u64, SandboxError> {
        fields
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or(SandboxError::InvalidResult)
    };
    let start_line = parse(&mut fields)?;
    let end_line = parse(&mut fields)?;
    let total_lines = parse(&mut fields)?;
    let mut truncated = raw_truncated || fields.next() == Some("1");
    let content = limited_text(&stdout[split + 1..], remaining, &mut truncated);
    Ok(json!({
        "content": content,
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "truncated": truncated,
    }))
}

#[cfg(target_os = "linux")]
fn file_error(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let code = text
        .lines()
        .next()
        .and_then(|line| line.strip_prefix("ERR "))
        .map(str::trim)
        .unwrap_or("");
    match code {
        "not_found" => "file or directory not found",
        "permission_denied" => "permission denied",
        "is_directory" => "path is a directory",
        "not_directory" => "a path component is not a directory",
        "binary" => "file appears to be binary",
        "too_large" => "file is too large",
        "no_space" => "no space left on device",
        "already_exists" => "target already exists",
        "symlink" => "symbolic links are not allowed",
        "invalid_input" => "invalid path or arguments",
        "no_match" => "old_string was not found",
        "not_unique" => {
            "old_string matched multiple times; provide more context or set replace_all to true"
        }
        _ => "file operation failed. Check permissions, path and symbolic links",
    }
    .into()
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
