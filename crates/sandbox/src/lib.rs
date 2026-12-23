use std::path::{Path, PathBuf};

use async_trait::async_trait;
use r_runtime_model::ToolCall;
#[cfg(target_os = "linux")]
use r_runtime_protocol::NetworkPolicy;
use r_runtime_protocol::{PythonToolSpec, SandboxPolicy};
use r_runtime_tools::{ToolError, ToolExecutor};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use thiserror::Error;
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::Command,
};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

mod builtin;
pub use builtin::BuiltinSource;

pub mod platform;
pub mod seatbelt;
pub mod windows;

pub use platform::{PlatformSupport, SandboxBackend, current_backend, platform_status};

const MAX_ARGUMENT_BYTES: usize = 1024 * 1024;
const MAX_RESULT_BYTES: usize = 4 * 1024 * 1024;
const MAX_STDERR_BYTES: usize = 64 * 1024;
const MAX_BOUND_ROOTS: usize = 128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BuiltinSearchMode {
    #[default]
    Host,
    Sandbox,
}

#[derive(Clone, Debug)]
pub struct SandboxConfig {
    pub python_executable: PathBuf,
    pub python_roots: Vec<PathBuf>,
    pub bwrap: Option<PathBuf>,
    pub worker_module: String,
    pub builtin_search_mode: BuiltinSearchMode,
    pub warm_pool_size: usize,
    pub warm_pool_idle_ms: u64,
    pub cgroup_v2: bool,
}

impl SandboxConfig {
    pub fn new(python_executable: impl Into<PathBuf>, python_roots: Vec<PathBuf>) -> Self {
        Self {
            python_executable: python_executable.into(),
            python_roots,
            bwrap: None,
            worker_module: "r_runtime._worker".to_owned(),
            builtin_search_mode: BuiltinSearchMode::Host,
            warm_pool_size: 0,
            warm_pool_idle_ms: 30_000,
            cgroup_v2: false,
        }
    }
}

#[derive(Clone, Debug, Error)]
pub enum SandboxError {
    #[error("Linux bubblewrap sandbox is unsupported on this platform")]
    UnsupportedPlatform,
    #[error(
        "bubblewrap is unavailable. Install an executable bwrap in /usr/bin, /bin or /usr/local/bin"
    )]
    BubblewrapUnavailable,
    #[error(
        "upgrade bubblewrap to a version supporting --ro-bind-fd, --bind-fd, --ro-bind-data, --perms and --seccomp"
    )]
    BubblewrapTooOld,
    #[error(
        "the host cannot start the Linux sandbox. Check user, PID, IPC and network namespace permissions"
    )]
    SandboxUnavailable,
    #[error("sandbox policy is invalid: {0}")]
    InvalidPolicy(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("required seccomp filter could not be created")]
    SeccompUnavailable,
    #[error("sandbox worker output exceeded its limit")]
    OutputLimit,
    #[error("sandbox worker did not return a valid result")]
    InvalidResult,
    #[error("sandbox setup failed: {0}")]
    Setup(String),
    #[error(
        "sandbox worker failed to start or exited before replying ({0}). Check bubblewrap, the Python interpreter and its shared libraries"
    )]
    WorkerFailedToStart(std::process::ExitStatus),
    #[error("sandbox worker failed: {0}")]
    Worker(String),
    #[error("sandbox worker was cancelled")]
    Cancelled,
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct PoolState {
    entries: tokio::sync::Mutex<std::collections::HashMap<String, Vec<PreparedSandbox>>>,
    in_flight: tokio::sync::Mutex<std::collections::HashMap<String, usize>>,
    closed: std::sync::atomic::AtomicBool,
}

pub struct SandboxedPythonExecutor {
    config: SandboxConfig,
    #[cfg(target_os = "linux")]
    bwrap: tokio::sync::OnceCell<Result<PathBuf, SandboxError>>,
    #[cfg(target_os = "linux")]
    pool: Arc<PoolState>,
}

#[cfg(target_os = "linux")]
fn create_cgroup(
    enabled: bool,
    policy: &SandboxPolicy,
) -> Result<Option<(PathBuf, std::fs::File)>, SandboxError> {
    if !enabled {
        return Ok(None);
    }
    let content = std::fs::read_to_string("/proc/self/cgroup")
        .map_err(|_| SandboxError::InvalidPolicy("cgroup v2 is unavailable".into()))?;
    let path = content
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
        .ok_or_else(|| SandboxError::InvalidPolicy("cgroup v2 is not mounted".into()))?;
    let base = Path::new("/sys/fs/cgroup").join(path.trim_start_matches('/'));
    let dir = base.join(format!("r-runtime-{}", Uuid::new_v4()));
    std::fs::create_dir(&dir).map_err(|error| {
        SandboxError::InvalidPolicy(format!(
            "cannot create delegated cgroup v2 directory: {error}"
        ))
    })?;
    let configured = (|| -> std::io::Result<std::fs::File> {
        std::fs::write(
            dir.join("memory.max"),
            policy.memory_limit_bytes.to_string(),
        )?;
        std::fs::write(dir.join("pids.max"), "256")?;
        std::fs::OpenOptions::new()
            .write(true)
            .open(dir.join("cgroup.procs"))
    })();
    match configured {
        Ok(file) => Ok(Some((dir, file))),
        Err(error) => {
            let _ = std::fs::remove_dir(&dir);
            Err(SandboxError::InvalidPolicy(format!(
                "cannot configure delegated cgroup v2 controllers: {error}"
            )))
        }
    }
}

#[cfg(target_os = "linux")]
fn pidfd_open(pid: u32) -> Option<std::os::fd::OwnedFd> {
    use std::os::fd::FromRawFd;
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid as libc::pid_t, 0) } as i32;
    if fd >= 0 {
        Some(unsafe { std::os::fd::OwnedFd::from_raw_fd(fd) })
    } else {
        None
    }
}

impl SandboxedPythonExecutor {
    pub fn new(config: SandboxConfig) -> Result<Self, SandboxError> {
        Ok(Self {
            config,
            #[cfg(target_os = "linux")]
            bwrap: tokio::sync::OnceCell::new(),
            #[cfg(target_os = "linux")]
            pool: Arc::new(PoolState::default()),
        })
    }

    /// Warm the same per-executor capability check used by the first call.
    pub async fn check_sandbox(&self) -> Result<(), SandboxError> {
        #[cfg(target_os = "linux")]
        {
            self.bwrap().await.map(|_| ())
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(SandboxError::UnsupportedPlatform)
        }
    }

    /// Kill and reap any idle prewarmed sandbox workers. Idempotent.
    pub async fn close(&self) {
        #[cfg(target_os = "linux")]
        {
            self.pool
                .closed
                .store(true, std::sync::atomic::Ordering::Release);
            let drained: Vec<PreparedSandbox> = {
                let mut pool = self.pool.entries.lock().await;
                pool.drain().flat_map(|(_, list)| list).collect()
            };
            for mut prepared in drained {
                prepared.kill_and_wait().await;
            }
        }
    }

    #[cfg(target_os = "linux")]
    async fn bwrap(&self) -> Result<&Path, SandboxError> {
        self.bwrap
            .get_or_init(|| async {
                let path = match &self.config.bwrap {
                    Some(path) if path.is_absolute() && path.is_file() => path.clone(),
                    Some(_) => return Err(SandboxError::BubblewrapUnavailable),
                    None => discover_bwrap().ok_or(SandboxError::BubblewrapUnavailable)?,
                };
                probe_bwrap(&path).await?;
                Ok(path)
            })
            .await
            .as_deref()
            .map_err(Clone::clone)
    }

    #[cfg(target_os = "linux")]
    #[tracing::instrument(skip(self, tool, call, cancellation), fields(tool = %tool.name, tool_call_id = %call.id, network = ?tool.sandbox.network))]
    async fn execute_linux(
        &self,
        tool: PythonToolSpec,
        call: ToolCall,
        cancellation: CancellationToken,
    ) -> Result<Value, SandboxError> {
        if call.arguments.len() > MAX_ARGUMENT_BYTES {
            return Err(SandboxError::InvalidPolicy(
                "tool arguments exceed 1 MiB".into(),
            ));
        }
        let input = WorkerRequest {
            protocol_version: 1,
            run_id: Uuid::new_v4().to_string(),
            tool_call_id: call.id.clone(),
            tool_name: tool.name.clone(),
            import_path: tool.import_path.clone(),
            arguments: serde_json::from_str(&call.arguments)
                .map_err(|_| SandboxError::InvalidPolicy("invalid tool argument JSON".into()))?,
            cpu_time_seconds: tool.sandbox.cpu_time_seconds,
            memory_limit_bytes: tool.sandbox.memory_limit_bytes,
            file_size_limit_bytes: tool.sandbox.file_size_limit_bytes,
            open_file_limit: tool.sandbox.open_file_limit,
        };
        let input = serde_json::to_vec(&input)
            .map_err(|_| SandboxError::InvalidPolicy("could not encode worker request".into()))?;
        if input.len() > MAX_ARGUMENT_BYTES {
            return Err(SandboxError::InvalidPolicy(
                "tool request exceeds 1 MiB".into(),
            ));
        }
        let paths = resolve_paths(&self.config, &tool)?;
        let Output {
            status,
            stdout: (stdout_bytes, stdout_overflow),
            stderr: (_, stderr_overflow),
            write_result,
        } = self
            .run_sandbox(&tool.sandbox, &paths, Worker::Python, &input, cancellation)
            .await?;
        if stdout_overflow || stderr_overflow {
            return Err(SandboxError::OutputLimit);
        }
        if !status.success() {
            if stdout_bytes.is_empty() {
                return Err(SandboxError::WorkerFailedToStart(status));
            }
            return Err(SandboxError::Worker(format!(
                "worker exited with status {}",
                status
                    .code()
                    .map_or_else(|| "signal".into(), |code| code.to_string())
            )));
        }
        write_result.map_err(|_| SandboxError::Setup("could not write worker request".into()))?;
        // Serde can also deserialize a struct from a positional array.
        if !stdout_bytes.trim_ascii_start().starts_with(b"{") {
            return Err(SandboxError::InvalidResult);
        }
        let response: WorkerResponse =
            serde_json::from_slice(&stdout_bytes).map_err(|_| SandboxError::InvalidResult)?;
        if response.protocol_version != 1 || response.tool_call_id != call.id {
            return Err(SandboxError::InvalidResult);
        }
        match (response.ok, response.error) {
            (true, None) => Ok(response.value),
            (false, Some(error)) if response.value.is_null() => {
                Err(SandboxError::Worker(safe_worker_error(&error).into()))
            }
            _ => Err(SandboxError::InvalidResult),
        }
    }

    #[cfg(target_os = "linux")]
    async fn run_sandbox(
        &self,
        policy: &SandboxPolicy,
        paths: &ResolvedPaths,
        worker: Worker,
        input: &[u8],
        cancellation: CancellationToken,
    ) -> Result<Output, SandboxError> {
        let key = if self.config.warm_pool_size > 0 {
            Some(pool_key(&self.config, policy, paths, &worker))
        } else {
            None
        };
        let mut prepared = None;
        if let Some(key) = &key {
            let mut pool = self.pool.entries.lock().await;
            let idle = self.config.warm_pool_idle_ms as u128;
            for list in pool.values_mut() {
                list.retain(|candidate| candidate.created.elapsed().as_millis() < idle);
            }
            pool.retain(|_, list| !list.is_empty());
            if let Some(list) = pool.get_mut(key) {
                prepared = list.pop();
            }
            if pool.get(key).is_some_and(Vec::is_empty) {
                pool.remove(key);
            }
        }
        let mut prepared = match prepared {
            Some(worker) => worker,
            None => {
                self.prepare_sandbox(policy, paths, &worker, cancellation.clone())
                    .await?
            }
        };
        let result = self
            .complete_sandbox(&mut prepared, input, cancellation)
            .await;
        if let Some(key) = key {
            self.schedule_replenish(policy, paths, &worker, key).await;
        }
        result
    }

    #[cfg(target_os = "linux")]
    async fn prepare_sandbox(
        &self,
        policy: &SandboxPolicy,
        paths: &ResolvedPaths,
        worker: &Worker,
        cancellation: CancellationToken,
    ) -> Result<PreparedSandbox, SandboxError> {
        let bwrap = tokio::select! {
            biased;
            _ = cancellation.cancelled() => return Err(SandboxError::Cancelled),
            result = self.bwrap() => result?,
        };
        prepare_sandbox_with_bwrap(bwrap, &self.config, policy, paths, worker).await
    }

    #[cfg(target_os = "linux")]
    async fn complete_sandbox(
        &self,
        prepared: &mut PreparedSandbox,
        input: &[u8],
        cancellation: CancellationToken,
    ) -> Result<Output, SandboxError> {
        let mut stdin = prepared
            .stdin
            .take()
            .ok_or_else(|| SandboxError::Setup("worker stdin was unavailable".into()))?;
        let stdout = prepared
            .stdout
            .take()
            .ok_or_else(|| SandboxError::Setup("worker stdout was unavailable".into()))?;
        let stderr = prepared
            .stderr
            .take()
            .ok_or_else(|| SandboxError::Setup("worker stderr was unavailable".into()))?;
        let limit = prepared.output_limit;
        let stderr_limit = prepared.stderr_limit;
        let mark_truncated = prepared.mark_truncated;
        let child = &mut prepared.child;
        let (write_result, stdout, stderr, status) = tokio::select! {
            _ = cancellation.cancelled() => return Err(SandboxError::Cancelled),
            result = async {
                tokio::join!(
                    async move { stdin.write_all(input).await },
                    read_limited(stdout, limit, mark_truncated),
                    read_limited(stderr, stderr_limit, mark_truncated),
                    child.wait(),
                )
            } => result,
        };
        if status.is_ok() {
            prepared.armed = false;
        }
        Ok(Output {
            status: status.map_err(|_| SandboxError::Worker("failed waiting for worker".into()))?,
            stdout: stdout?,
            stderr: stderr?,
            write_result,
        })
    }

    #[cfg(target_os = "linux")]
    async fn spawn_session(
        &self,
        policy: &SandboxPolicy,
        paths: &ResolvedPaths,
        cancellation: CancellationToken,
    ) -> Result<PreparedSandbox, SandboxError> {
        self.prepare_sandbox(
            policy,
            paths,
            &Worker::Builtin("bash-session".into()),
            cancellation,
        )
        .await
    }

    #[cfg(target_os = "linux")]
    async fn schedule_replenish(
        &self,
        policy: &SandboxPolicy,
        paths: &ResolvedPaths,
        worker: &Worker,
        key: String,
    ) {
        if self.pool.closed.load(std::sync::atomic::Ordering::Acquire) {
            return;
        }
        let Ok(bwrap) = self.bwrap().await else {
            return;
        };
        let bwrap = bwrap.to_path_buf();
        let size = self.config.warm_pool_size;
        let needed = {
            let entries = self.pool.entries.lock().await;
            let mut in_flight = self.pool.in_flight.lock().await;
            let current = entries.get(&key).map_or(0, Vec::len);
            let pending = *in_flight.get(&key).unwrap_or(&0);
            let needed = size.saturating_sub(current.saturating_add(pending));
            if needed > 0 {
                *in_flight.entry(key.clone()).or_insert(0) += needed;
            }
            needed
        };
        if needed == 0 {
            return;
        }
        let pool_state = Arc::clone(&self.pool);
        let config = self.config.clone();
        let policy = policy.clone();
        let paths = paths.clone();
        let worker = worker.clone();
        tokio::spawn(async move {
            for _ in 0..needed {
                if pool_state.closed.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                match prepare_sandbox_with_bwrap(&bwrap, &config, &policy, &paths, &worker).await {
                    Ok(mut prepared) => {
                        let mut pool = pool_state.entries.lock().await;
                        if pool_state.closed.load(std::sync::atomic::Ordering::Acquire) {
                            drop(pool);
                            prepared.kill_and_wait().await;
                            break;
                        }
                        let entry = pool.entry(key.clone()).or_default();
                        if entry.len() < size {
                            entry.push(prepared);
                        } else {
                            drop(pool);
                            prepared.kill_and_wait().await;
                        }
                    }
                    Err(_) => break,
                }
            }
            let mut in_flight = pool_state.in_flight.lock().await;
            if let Some(count) = in_flight.get_mut(&key) {
                *count = count.saturating_sub(needed);
                if *count == 0 {
                    in_flight.remove(&key);
                }
            }
        });
    }
}

#[cfg(target_os = "linux")]
async fn prepare_sandbox_with_bwrap(
    bwrap: &Path,
    config: &SandboxConfig,
    policy: &SandboxPolicy,
    paths: &ResolvedPaths,
    worker: &Worker,
) -> Result<PreparedSandbox, SandboxError> {
    use std::os::fd::AsRawFd;

    let network = policy.network;
    let filter = seccomp_program(network).ok_or(SandboxError::SeccompUnavailable)?;
    let mut files = vec![seccomp_file(&filter)?];
    let mut command = Command::new(bwrap);
    command.kill_on_drop(true).process_group(0);
    command
        .arg("--die-with-parent")
        .arg("--new-session")
        .arg("--unshare-user")
        .arg("--unshare-pid")
        .arg("--unshare-ipc");
    if network != NetworkPolicy::Allow {
        command.arg("--unshare-net");
    }
    command.arg("--clearenv");
    let (binaries, libraries): (&[&str], &[&str]) = match worker {
        Worker::Python => (&["/usr", "/bin", "/sbin"], &["/lib", "/lib64"]),
        Worker::Builtin(name) if name == "bash" || name == "bash-session" => {
            (builtin::BINARIES, builtin::LIBRARIES)
        }
        Worker::Builtin(_) => (&[], builtin::LIBRARIES),
    };
    for system_path in binaries.iter().chain(libraries) {
        if Path::new(system_path).exists() {
            command.arg("--ro-bind").arg(system_path).arg(system_path);
        }
    }
    command
        .arg("--dir")
        .arg("/etc")
        .arg("--ro-bind-try")
        .arg("/etc/ld.so.cache")
        .arg("/etc/ld.so.cache")
        .arg("--proc")
        .arg("/proc")
        .arg("--dev")
        .arg("/dev")
        .arg("--tmpfs")
        .arg("/tmp")
        .arg("--setenv")
        .arg("HOME")
        .arg("/tmp")
        .arg("--setenv")
        .arg("PATH")
        .arg("/usr/bin:/bin")
        .arg("--seccomp")
        .arg(files[0].as_raw_fd().to_string());

    for (root, writable) in &paths.mounts {
        let file = pin_directory(root)?;
        command
            .arg(if *writable {
                "--bind-fd"
            } else {
                "--ro-bind-fd"
            })
            .arg(file.as_raw_fd().to_string())
            .arg(&root.path);
        files.push(file);
    }
    command.arg("--chdir").arg(&paths.working_dir);
    let builtin = match worker {
        Worker::Python => {
            command
                .args([
                    "--setenv",
                    "PYTHONNOUSERSITE",
                    "1",
                    "--setenv",
                    "PYTHONPATH",
                ])
                .arg(paths.python_path.join(":"))
                .arg("--")
                .arg(&paths.python_executable)
                .arg("-m")
                .arg(&config.worker_module);
            false
        }
        Worker::Builtin(name) => {
            files.push(builtin::configure(&mut command, name, policy)?);
            true
        }
    };

    let cgroup = create_cgroup(config.cgroup_v2, policy)?;
    let cgroup_fd = cgroup
        .as_ref()
        .map(|(_, file)| file.as_raw_fd())
        .unwrap_or(-1);
    // Only the child inherits these pinned descriptors. Keep them alive until spawn.
    unsafe {
        command.pre_exec(move || {
            for file in &files {
                if libc::fcntl(file.as_raw_fd(), libc::F_SETFD, 0) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            if cgroup_fd >= 0 {
                let mut buffer = [0_u8; 24];
                let mut value = libc::getpid() as u32;
                let mut index = buffer.len();
                loop {
                    index -= 1;
                    buffer[index] = b'0' + (value % 10) as u8;
                    value /= 10;
                    if value == 0 {
                        break;
                    }
                }
                let written = libc::write(
                    cgroup_fd,
                    buffer[index..].as_ptr() as *const libc::c_void,
                    buffer.len() - index,
                );
                if written != (buffer.len() - index) as isize {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }

    let spawn_started = std::time::Instant::now();
    let mut child = command
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|_| SandboxError::BubblewrapUnavailable)?;
    tracing::debug!(
        duration_ms = spawn_started.elapsed().as_millis() as u64,
        "bwrap spawned"
    );
    drop(command);
    let pidfd = child.id().and_then(pidfd_open);
    let cgroup_dir = cgroup.map(|(dir, file)| {
        drop(file);
        dir
    });
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let mut output_limit = policy.output_limit_bytes.min(MAX_RESULT_BYTES);
    if let Worker::Builtin(name) = worker
        && matches!(name.as_str(), "read_file" | "grep" | "glob")
    {
        // Allow the read header or search result envelope outside the payload budget.
        output_limit = output_limit.saturating_add(64);
    }
    Ok(PreparedSandbox {
        child,
        stdin,
        stdout,
        stderr,
        output_limit,
        stderr_limit: MAX_STDERR_BYTES + usize::from(builtin),
        created: std::time::Instant::now(),
        armed: true,
        pidfd,
        cgroup_dir,
        mark_truncated: matches!(worker, Worker::Builtin(_)),
    })
}

#[cfg(target_os = "linux")]
#[derive(Clone)]
enum Worker {
    Python,
    Builtin(String),
}

#[cfg(target_os = "linux")]
fn pool_key(
    config: &SandboxConfig,
    policy: &SandboxPolicy,
    paths: &ResolvedPaths,
    worker: &Worker,
) -> String {
    let mut key = serde_json::to_string(policy).unwrap_or_default();
    for (root, writable) in &paths.mounts {
        key.push('|');
        key.push_str(&root.path.to_string_lossy());
        key.push(':');
        key.push(char::from(b'0' + u8::from(*writable)));
    }
    key.push('|');
    key.push_str(&paths.working_dir.to_string_lossy());
    key.push('|');
    key.push_str(&paths.python_path.join(":"));
    key.push('|');
    key.push_str(&paths.python_executable.to_string_lossy());
    key.push('|');
    key.push_str(&config.worker_module);
    key.push('|');
    match worker {
        Worker::Python => key.push_str("python"),
        Worker::Builtin(name) => {
            key.push_str("builtin:");
            key.push_str(name);
        }
    }
    key
}

#[cfg(target_os = "linux")]
struct Output {
    status: std::process::ExitStatus,
    stdout: (Vec<u8>, bool),
    stderr: (Vec<u8>, bool),
    write_result: std::io::Result<()>,
}

#[cfg(target_os = "linux")]
struct PreparedSandbox {
    child: tokio::process::Child,
    stdin: Option<tokio::process::ChildStdin>,
    stdout: Option<tokio::process::ChildStdout>,
    stderr: Option<tokio::process::ChildStderr>,
    output_limit: usize,
    stderr_limit: usize,
    created: std::time::Instant,
    armed: bool,
    pidfd: Option<std::os::fd::OwnedFd>,
    cgroup_dir: Option<PathBuf>,
    mark_truncated: bool,
}

#[cfg(target_os = "linux")]
impl PreparedSandbox {
    fn kill_now(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(pidfd) = &self.pidfd {
            use std::os::fd::AsRawFd;
            unsafe {
                libc::syscall(
                    libc::SYS_pidfd_send_signal,
                    pidfd.as_raw_fd(),
                    libc::SIGKILL,
                    0usize,
                    0usize,
                );
            }
        } else if let Some(pid) = self.child.id() {
            unsafe {
                libc::killpg(pid as libc::pid_t, libc::SIGKILL);
            }
        }
        self.armed = false;
    }

    pub(crate) async fn kill_and_wait(&mut self) {
        self.stdin.take();
        self.stdout.take();
        self.stderr.take();
        self.kill_now();
        let _ = self.child.wait().await;
        if let Some(dir) = self.cgroup_dir.take() {
            let _ = std::fs::remove_dir(dir);
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for PreparedSandbox {
    fn drop(&mut self) {
        self.kill_now();
        if let Some(dir) = self.cgroup_dir.take() {
            let _ = std::fs::remove_dir(dir);
        }
    }
}

// Only return known diagnostics across the untrusted worker boundary.
fn safe_worker_error(message: &str) -> &str {
    match message {
        "tool result exceeds 4 MiB"
        | "tool raised ValueError"
        | "tool raised TypeError"
        | "tool raised RuntimeError"
        | "tool raised KeyError"
        | "tool raised IndexError"
        | "tool raised FileNotFoundError"
        | "tool raised PermissionError"
        | "tool raised MemoryError"
        | "tool raised OSError"
        | "tool raised ZeroDivisionError" => message,
        "tool raised ImportError" | "tool raised ModuleNotFoundError" => {
            "tool import failed. Check import_roots and installed dependencies"
        }
        _ => "tool execution failed. Check the tool implementation and arguments",
    }
}

#[async_trait]
impl ToolExecutor for SandboxedPythonExecutor {
    #[tracing::instrument(skip(self, tool, call, cancellation), fields(tool = %tool.name, tool_call_id = %call.id, network = ?tool.sandbox.network))]
    async fn execute(
        &self,
        tool: PythonToolSpec,
        call: ToolCall,
        cancellation: CancellationToken,
    ) -> Result<Value, ToolError> {
        #[cfg(target_os = "linux")]
        {
            return self
                .execute_linux(tool.clone(), call, cancellation)
                .await
                .map_err(|err| tool_error(tool.name, err));
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (call, cancellation);
            Err(ToolError::WorkerFailedToStart {
                tool: tool.name,
                message: SandboxError::UnsupportedPlatform.to_string(),
            })
        }
    }
}

fn tool_error(name: String, err: SandboxError) -> ToolError {
    match err {
        SandboxError::Cancelled => ToolError::Cancelled(name),
        SandboxError::BubblewrapUnavailable
        | SandboxError::BubblewrapTooOld
        | SandboxError::SandboxUnavailable
        | SandboxError::SeccompUnavailable
        | SandboxError::Setup(_)
        | SandboxError::WorkerFailedToStart(_) => ToolError::WorkerFailedToStart {
            tool: name,
            message: err.to_string(),
        },
        SandboxError::OutputLimit => ToolError::Execution {
            tool: name,
            message: "tool output exceeded its limit".into(),
        },
        SandboxError::Worker(message) => ToolError::Execution {
            tool: name,
            message,
        },
        other => ToolError::Execution {
            tool: name,
            message: other.to_string(),
        },
    }
}

#[derive(Serialize)]
struct WorkerRequest {
    protocol_version: u32,
    run_id: String,
    tool_call_id: String,
    tool_name: String,
    import_path: String,
    arguments: Value,
    cpu_time_seconds: u64,
    memory_limit_bytes: u64,
    file_size_limit_bytes: u64,
    open_file_limit: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WorkerResponse {
    protocol_version: u32,
    tool_call_id: String,
    ok: bool,
    value: Value,
    #[serde(default)]
    error: Option<String>,
}

#[cfg(target_os = "linux")]
#[derive(Clone)]
struct ResolvedPaths {
    python_executable: PathBuf,
    mounts: Vec<(CanonicalRoot, bool)>,
    working_dir: PathBuf,
    python_path: Vec<String>,
}

#[cfg(target_os = "linux")]
#[derive(Clone, Debug)]
struct CanonicalRoot {
    path: PathBuf,
    device: u64,
    inode: u64,
}

#[cfg(target_os = "linux")]
fn resolve_paths(
    config: &SandboxConfig,
    tool: &PythonToolSpec,
) -> Result<ResolvedPaths, SandboxError> {
    validate_interpreter(&config.python_executable, &config.python_roots)?;
    let python_executable = config
        .python_executable
        .canonicalize()
        .map_err(|_| SandboxError::InvalidPolicy("Python executable was not found".into()))?;
    let runtime_roots = canonical_roots(&config.python_roots, "Python runtime")?;
    if runtime_roots.is_empty() {
        return Err(SandboxError::InvalidPolicy(
            "Python runtime roots must be explicitly configured".into(),
        ));
    }
    let import_roots = canonical_string_roots(&tool.import_roots, "tool import")?;
    if import_roots.is_empty() {
        return Err(SandboxError::InvalidPolicy(
            "Python tool import_roots must be explicitly configured".into(),
        ));
    }
    let mut paths = resolve_mounts(&tool.sandbox, &runtime_roots, &import_roots)?;
    paths.python_executable = python_executable;
    Ok(paths)
}

#[cfg(target_os = "linux")]
fn resolve_mounts(
    policy: &SandboxPolicy,
    runtime_roots: &[CanonicalRoot],
    import_roots: &[CanonicalRoot],
) -> Result<ResolvedPaths, SandboxError> {
    let read_roots = canonical_string_roots(&policy.read_roots, "read")?;
    let write_roots = canonical_string_roots(&policy.write_roots, "write")?;
    if runtime_roots.len() + import_roots.len() + read_roots.len() + write_roots.len()
        > MAX_BOUND_ROOTS
    {
        return Err(SandboxError::InvalidPolicy(
            "too many filesystem roots".into(),
        ));
    }
    for write_root in &write_roots {
        if runtime_roots
            .iter()
            .chain(import_roots.iter())
            .any(|protected| {
                write_root.path.starts_with(&protected.path)
                    || protected.path.starts_with(&write_root.path)
            })
        {
            return Err(SandboxError::InvalidPolicy(
                "write roots cannot overlap Python runtime or tool source roots".into(),
            ));
        }
    }
    if write_roots
        .iter()
        .any(|write| read_roots.iter().any(|read| read.path == write.path))
    {
        return Err(SandboxError::InvalidPolicy(
            SandboxPolicy::ROOT_CONFLICT_ERROR.into(),
        ));
    }
    let mut mount_map = std::collections::BTreeMap::<PathBuf, (CanonicalRoot, bool)>::new();
    for root in runtime_roots
        .iter()
        .chain(import_roots.iter())
        .chain(read_roots.iter())
    {
        mount_map.insert(root.path.clone(), (root.clone(), false));
    }
    for root in &write_roots {
        mount_map.insert(root.path.clone(), (root.clone(), true));
    }
    let mut mounts = mount_map.into_values().collect::<Vec<_>>();
    mounts.sort_by_key(|(root, _)| root.path.components().count());
    let working_dir = write_roots
        .first()
        .or_else(|| read_roots.first())
        .map(|root| root.path.clone())
        .unwrap_or_else(|| PathBuf::from("/tmp"));
    let mut python_path = Vec::new();
    for root in runtime_roots.iter().chain(import_roots.iter()) {
        python_path.push(root.path.to_string_lossy().into_owned());
    }
    python_path.dedup();
    Ok(ResolvedPaths {
        python_executable: PathBuf::new(),
        mounts,
        working_dir,
        python_path,
    })
}

#[cfg(target_os = "linux")]
fn pin_directory(root: &CanonicalRoot) -> Result<std::fs::File, SandboxError> {
    use std::ffi::CString;
    use std::os::{
        fd::{AsRawFd, FromRawFd},
        unix::{ffi::OsStrExt, fs::MetadataExt},
    };

    let mut file = std::fs::File::open("/")
        .map_err(|_| SandboxError::InvalidPolicy("could not pin filesystem root".into()))?;
    for component in root.path.components() {
        let std::path::Component::Normal(name) = component else {
            continue;
        };
        let name = CString::new(name.as_bytes())
            .map_err(|_| SandboxError::InvalidPolicy("invalid filesystem root".into()))?;
        let descriptor = unsafe {
            libc::openat(
                file.as_raw_fd(),
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
            )
        };
        if descriptor < 0 {
            return Err(SandboxError::InvalidPolicy(
                "filesystem root changed before launch".into(),
            ));
        }
        file = unsafe { std::fs::File::from_raw_fd(descriptor) };
    }
    let actual = file
        .metadata()
        .map_err(|_| SandboxError::InvalidPolicy("could not inspect filesystem root".into()))?;
    if !actual.is_dir() || actual.dev() != root.device || actual.ino() != root.inode {
        return Err(SandboxError::InvalidPolicy(
            "filesystem root changed during sandbox setup".into(),
        ));
    }
    Ok(file)
}

#[cfg(target_os = "linux")]
fn canonical_string_roots(
    roots: &[String],
    label: &str,
) -> Result<Vec<CanonicalRoot>, SandboxError> {
    let paths = roots.iter().map(PathBuf::from).collect::<Vec<_>>();
    canonical_roots(&paths, label)
}

#[cfg(target_os = "linux")]
fn canonical_roots(roots: &[PathBuf], label: &str) -> Result<Vec<CanonicalRoot>, SandboxError> {
    use std::os::unix::fs::MetadataExt;
    let mut result = Vec::new();
    for path in roots {
        if !path.is_absolute() {
            return Err(SandboxError::InvalidPolicy(format!(
                "{label} root must be absolute"
            )));
        }
        let canonical = path
            .canonicalize()
            .map_err(|_| SandboxError::InvalidPolicy(format!("{label} root does not exist")))?;
        let metadata = std::fs::metadata(&canonical)
            .map_err(|_| SandboxError::InvalidPolicy(format!("{label} root does not exist")))?;
        if !metadata.is_dir() || is_forbidden_root(&canonical) {
            return Err(SandboxError::InvalidPolicy(format!(
                "{label} root is not allowed"
            )));
        }
        if !result
            .iter()
            .any(|root: &CanonicalRoot| root.path == canonical)
        {
            result.push(CanonicalRoot {
                path: canonical,
                device: metadata.dev(),
                inode: metadata.ino(),
            });
        }
    }
    Ok(result)
}

#[cfg(target_os = "linux")]
fn is_forbidden_root(path: &Path) -> bool {
    path == Path::new("/")
        || path == Path::new("/home")
        || path == Path::new("/root")
        || path == Path::new("/etc")
        || path == Path::new("/proc")
        || path == Path::new("/sys")
        || path == Path::new("/dev")
        || path == Path::new("/run")
}

#[cfg(target_os = "linux")]
fn validate_interpreter(executable: &Path, roots: &[PathBuf]) -> Result<(), SandboxError> {
    if !executable.is_absolute() || !executable.is_file() {
        return Err(SandboxError::InvalidPolicy(
            "Python executable must be an absolute file".into(),
        ));
    }
    for root in roots {
        if !root.is_absolute() {
            return Err(SandboxError::InvalidPolicy(
                "Python roots must be absolute".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn discover_bwrap() -> Option<PathBuf> {
    ["/usr/bin/bwrap", "/bin/bwrap", "/usr/local/bin/bwrap"]
        .into_iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
}

#[cfg(target_os = "linux")]
async fn probe_bwrap(path: &Path) -> Result<(), SandboxError> {
    let help = Command::new(path)
        .kill_on_drop(true)
        .arg("--help")
        .output()
        .await
        .map_err(|_| SandboxError::BubblewrapUnavailable)?;
    if !help.status.success() {
        return Err(SandboxError::BubblewrapUnavailable);
    }
    let help = String::from_utf8_lossy(&help.stdout);
    if !help.contains("--ro-bind-fd")
        || !help.contains("--bind-fd")
        || !help.contains("--seccomp")
        || !help.contains("--perms")
        || !help.contains("--ro-bind-data")
    {
        return Err(SandboxError::BubblewrapTooOld);
    }
    let executable = if Path::new("/usr/bin/true").is_file() {
        "/usr/bin/true"
    } else {
        "/bin/true"
    };
    let mut command = Command::new(path);
    command
        .kill_on_drop(true)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    command.args([
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-net",
        "--ro-bind",
        "/usr",
        "/usr",
    ]);
    for system_path in ["/bin", "/sbin", "/lib", "/lib64"] {
        if Path::new(system_path).exists() {
            command.arg("--ro-bind").arg(system_path).arg(system_path);
        }
    }
    let status = command
        .args(["--proc", "/proc", "--dev", "/dev", "--", executable])
        .status()
        .await
        .map_err(|_| SandboxError::BubblewrapUnavailable)?;
    if !status.success() {
        return Err(SandboxError::SandboxUnavailable);
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn seccomp_program(network: NetworkPolicy) -> Option<seccompiler::BpfProgram> {
    use seccompiler::{
        SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompFilter, SeccompRule,
    };
    use std::collections::BTreeMap;
    use std::convert::TryInto;

    // libc syscall numbers use c_long, while seccompiler keys are always i64.
    fn syscall_number(nr: impl Into<i64>) -> i64 {
        nr.into()
    }
    let blocked = [
        libc::SYS_mount,
        libc::SYS_umount2,
        libc::SYS_pivot_root,
        libc::SYS_unshare,
        libc::SYS_setns,
        libc::SYS_ptrace,
        libc::SYS_bpf,
        libc::SYS_keyctl,
        libc::SYS_perf_event_open,
        libc::SYS_open_by_handle_at,
        libc::SYS_userfaultfd,
        libc::SYS_io_uring_setup,
        libc::SYS_io_uring_enter,
        libc::SYS_io_uring_register,
    ];
    let mut rules = blocked
        .into_iter()
        .map(|nr| (syscall_number(nr), vec![]))
        .collect::<BTreeMap<_, _>>();
    let socket_families: &[i32] = match network {
        NetworkPolicy::Deny => &[libc::AF_INET, libc::AF_INET6, libc::AF_PACKET],
        NetworkPolicy::Allow => &[libc::AF_PACKET],
    };
    let socket_rules = socket_families
        .iter()
        .map(|&family| {
            SeccompRule::new(vec![SeccompCondition::new(
                0,
                SeccompCmpArgLen::Dword,
                SeccompCmpOp::Eq,
                family as u64,
            )?])
        })
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    rules.insert(syscall_number(libc::SYS_socket), socket_rules);
    SeccompFilter::new(
        rules,
        SeccompAction::Allow,
        SeccompAction::Errno(libc::EPERM as u32),
        std::env::consts::ARCH.try_into().ok()?,
    )
    .ok()?
    .try_into()
    .ok()
}

#[cfg(target_os = "linux")]
fn seccomp_file(program: &[seccompiler::sock_filter]) -> Result<std::fs::File, SandboxError> {
    use std::io::{Seek, SeekFrom, Write};
    let mut file = tempfile::tempfile().map_err(|_| SandboxError::SeccompUnavailable)?;
    for instruction in program {
        file.write_all(&instruction.code.to_ne_bytes())
            .and_then(|_| file.write_all(&[instruction.jt, instruction.jf]))
            .and_then(|_| file.write_all(&instruction.k.to_ne_bytes()))
            .map_err(|_| SandboxError::SeccompUnavailable)?;
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|_| SandboxError::SeccompUnavailable)?;
    Ok(file)
}

async fn read_limited<R: AsyncRead + Unpin>(
    mut reader: R,
    limit: usize,
    mark_truncated: bool,
) -> Result<(Vec<u8>, bool), SandboxError> {
    use std::collections::VecDeque;

    let head_cap = limit / 2;
    let tail_cap = limit.saturating_sub(head_cap);
    let mut head = Vec::with_capacity(head_cap.min(64 * 1024));
    let mut tail: VecDeque<u8> = VecDeque::with_capacity(tail_cap.min(64 * 1024));
    let mut total = 0_usize;
    let mut exceeded = false;
    let mut scratch = [0_u8; 8192];
    loop {
        let count = reader
            .read(&mut scratch)
            .await
            .map_err(|_| SandboxError::InvalidResult)?;
        if count == 0 {
            break;
        }
        total = total.saturating_add(count);
        if total > limit {
            exceeded = true;
        }
        let head_room = head_cap.saturating_sub(head.len());
        let head_take = head_room.min(count);
        head.extend_from_slice(&scratch[..head_take]);
        if tail_cap > 0 && head_take < count {
            tail.extend(&scratch[head_take..count]);
            while tail.len() > tail_cap {
                tail.pop_front();
            }
        }
    }
    if !exceeded {
        let mut data = head;
        data.extend(tail);
        return Ok((data, false));
    }
    if !mark_truncated {
        let mut data = head;
        data.extend(tail);
        return Ok((data, true));
    }
    let omitted = total.saturating_sub(head.len() + tail.len());
    let marker = format!("\n...[{} bytes truncated]...\n", omitted);
    let marker_bytes = marker.as_bytes();
    if marker_bytes.len() >= limit {
        return Ok((Vec::new(), true));
    }
    let available = limit - marker_bytes.len();
    let head_keep = (available / 2).min(head.len());
    let tail_keep = (available - head_keep).min(tail.len());
    let mut data = Vec::with_capacity(head_keep + marker_bytes.len() + tail_keep);
    data.extend_from_slice(&head[..head_keep]);
    data.extend_from_slice(marker_bytes);
    let start = tail.len() - tail_keep;
    data.extend(tail.iter().skip(start));
    Ok((data, true))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use r_runtime_protocol::SandboxPolicy;
    use std::process::Command as StdCommand;

    mod builtins;
    mod security;

    fn worker_tree(direct: usize) -> Vec<String> {
        use std::fs;
        // This current-thread runtime owns only our bwrap children. Track host PIDs
        // through their namespace helpers down to the workers.
        let children = fs::read_to_string("/proc/thread-self/children").unwrap();
        let mut pids: Vec<_> = children.split_whitespace().map(str::to_owned).collect();
        assert_eq!(pids.len(), direct);
        let mut index = 0;
        while index < pids.len() {
            let pid = &pids[index];
            let children = fs::read_to_string(format!("/proc/{pid}/task/{pid}/children")).unwrap();
            pids.extend(children.split_whitespace().map(str::to_owned));
            index += 1;
        }
        pids
    }

    async fn assert_reaped(pids: &[String]) {
        use tokio::time::{Duration, sleep, timeout};
        // A bwrap namespace helper can briefly be a zombie owned by the
        // host subreaper. Require every descendant to disappear as well.
        let mut descendants = pids.to_vec();
        timeout(Duration::from_secs(1), async {
            loop {
                descendants.retain(|pid| Path::new(&format!("/proc/{pid}")).try_exists().unwrap());
                if descendants.is_empty() {
                    break;
                }
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("unreaped descendant PIDs {descendants:?}"));
    }

    fn python_config() -> Option<SandboxConfig> {
        let output = StdCommand::new("python3")
            .args([
                "-c",
                "import json,sys,sysconfig; p=sysconfig.get_paths(); print(json.dumps({'exe':sys.executable,'roots':[sys.base_prefix,sys.prefix]+[p[k] for k in ('stdlib','platstdlib','purelib','platlib')]}))",
            ])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let value: Value = serde_json::from_slice(&output.stdout).ok()?;
        let executable = PathBuf::from(value["exe"].as_str()?);
        let roots = value["roots"]
            .as_array()?
            .iter()
            .filter_map(Value::as_str)
            .map(PathBuf::from)
            .filter(|path| path.is_dir())
            .collect();
        let mut config = SandboxConfig::new(executable, roots);
        config.python_roots.push(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../python")
                .canonicalize()
                .ok()?,
        );
        Some(config)
    }

    fn spec(import_root: &Path, read_root: &Path) -> PythonToolSpec {
        PythonToolSpec {
            name: "read_text".into(),
            import_path: "runtime_fixture:read_text".into(),
            import_roots: vec![import_root.to_string_lossy().into_owned()],
            description: "read an explicitly permitted file".into(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": false
            }),
            sandbox: SandboxPolicy {
                read_roots: vec![read_root.to_string_lossy().into_owned()],
                network: NetworkPolicy::Deny,
                ..SandboxPolicy::default()
            },
            parallel_safe: false,
        }
    }

    fn fake_bwrap(dir: &Path, script: &str) -> SandboxConfig {
        // A concurrent fork can inherit a writer until exec, causing ETXTBSY
        // if we execute a freshly written file. Only vary the sourced data.
        let path = dir.join("bwrap");
        if !path.exists() {
            std::os::unix::fs::symlink(
                concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fake-bwrap.sh"),
                &path,
            )
            .unwrap();
        }
        std::fs::write(dir.join("bwrap.script"), script).unwrap();
        let mut config = SandboxConfig::new("/usr/bin/true", vec!["/usr".into()]);
        config.bwrap = Some(path);
        config
    }

    fn call() -> ToolCall {
        ToolCall {
            id: "call".into(),
            name: "read_text".into(),
            arguments: r#"{"path":"file"}"#.into(),
        }
    }

    #[tokio::test]
    async fn empty_stdout_on_failed_launch_preserves_exit_code() {
        let dir = tempfile::tempdir().unwrap();
        for code in [1, 126, 127] {
            let script = format!("case \"$*\" in *--seccomp*) exit {code};; esac");
            let executor = SandboxedPythonExecutor::new(fake_bwrap(dir.path(), &script)).unwrap();
            let tool = spec(dir.path(), dir.path());
            let result = executor
                .execute_linux(tool.clone(), call(), CancellationToken::new())
                .await;
            assert!(
                matches!(result, Err(SandboxError::WorkerFailedToStart(status)) if status.code() == Some(code))
            );
            let err = executor
                .execute(tool, call(), CancellationToken::new())
                .await
                .unwrap_err();
            assert!(matches!(err, ToolError::WorkerFailedToStart { message, .. }
                    if message.contains("failed to start") && message.contains("shared libraries")));
        }
    }

    #[tokio::test]
    async fn empty_registry_never_discovers_or_probes_bwrap() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = SandboxConfig::new("/usr/bin/true", vec!["/usr".into()]);
        config.bwrap = Some(dir.path().join("absent"));
        let executor = std::sync::Arc::new(SandboxedPythonExecutor::new(config).unwrap());
        let registry = r_runtime_tools::ToolRegistry::new(vec![]).unwrap();
        let scheduler = r_runtime_tools::ToolScheduler::new(registry, executor.clone(), 1).unwrap();
        let results = scheduler
            .execute_batch(vec![call()], CancellationToken::new())
            .await
            .unwrap();
        assert!(matches!(results[0].1, Err(ToolError::UnknownTool(_))));
        assert!(!executor.bwrap.initialized());
        let error = executor
            .execute(
                spec(dir.path(), dir.path()),
                call(),
                CancellationToken::new(),
            )
            .await
            .unwrap_err();
        assert!(matches!(
            error, ToolError::WorkerFailedToStart { message, .. }
                if message.contains("Install") && message.contains("bwrap")
        ));
    }

    #[tokio::test]
    async fn first_call_fails_closed_and_caches_namespace_denial() {
        let dir = tempfile::tempdir().unwrap();
        let config = fake_bwrap(
            dir.path(),
            "case \"$*\" in *--seccomp*) touch \"$0.executed\";; *--unshare-user*) echo probe >> \"$0.count\";; esac\necho private-canary >&2\nexit 1",
        );
        let executor = SandboxedPythonExecutor::new(config).unwrap();
        let count = dir.path().join("bwrap.count");
        assert!(!count.exists());
        for _ in 0..2 {
            let error = executor
                .execute(
                    spec(dir.path(), dir.path()),
                    call(),
                    CancellationToken::new(),
                )
                .await
                .unwrap_err();
            assert!(
                matches!(error, ToolError::WorkerFailedToStart { message, .. }
                if message.contains("namespace permissions") && !message.contains("private-canary"))
            );
        }
        assert!(matches!(
            executor.check_sandbox().await,
            Err(SandboxError::SandboxUnavailable)
        ));
        assert_eq!(std::fs::read_to_string(count).unwrap(), "probe\n");
        assert!(!dir.path().join("bwrap.executed").exists());
    }

    #[tokio::test]
    async fn concurrent_checks_share_the_successful_probe() {
        let dir = tempfile::tempdir().unwrap();
        let config = fake_bwrap(dir.path(), "echo probe >> \"$0.count\"");
        let executor = SandboxedPythonExecutor::new(config).unwrap();
        tokio::try_join!(executor.check_sandbox(), executor.check_sandbox()).unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("bwrap.count")).unwrap(),
            "probe\n"
        );
    }

    #[tokio::test]
    async fn worker_exit_and_protocol_errors_are_distinct() {
        let dir = tempfile::tempdir().unwrap();
        let run = |frame: &'static str, code: i32| {
            let dir = &dir;
            async move {
                let script = format!(
                    "case \"$*\" in *--seccomp*) cat >/dev/null; printf '%s' '{frame}'; exit {code};; esac"
                );
                let executor =
                    SandboxedPythonExecutor::new(fake_bwrap(dir.path(), &script)).unwrap();
                executor
                    .execute_linux(
                        spec(dir.path(), dir.path()),
                        call(),
                        CancellationToken::new(),
                    )
                    .await
            }
        };
        for frame in [
            "not json",
            r#"{"protocol_version":2,"tool_call_id":"call","ok":true,"value":1}"#,
            r#"{"protocol_version":1,"tool_call_id":"other","ok":true,"value":1}"#,
            r#"{"protocol_version":1,"tool_call_id":"call","ok":true}"#,
            r#"{"protocol_version":1,"ok":true,"value":1}"#,
            r#"{"protocol_version":1,"tool_call_id":"call","ok":false,"value":null}"#,
        ] {
            let result = run(frame, 0).await;
            assert!(
                matches!(result, Err(SandboxError::InvalidResult)),
                "{result:?}"
            );
        }
        let success = r#"{"protocol_version":1,"tool_call_id":"call","ok":true,"value":null}"#;
        assert_eq!(run(success, 0).await.unwrap(), Value::Null);
        assert!(
            matches!(run(success, 42).await, Err(SandboxError::Worker(message)) if message.contains("42"))
        );
        let raised = r#"{"protocol_version":1,"tool_call_id":"call","ok":false,"value":null,"error":"tool raised ValueError"}"#;
        assert!(
            matches!(run(raised, 0).await, Err(SandboxError::Worker(message)) if message == "tool raised ValueError")
        );
        let untrusted = r#"{"protocol_version":1,"tool_call_id":"call","ok":false,"value":null,"error":"tool raised private-canary"}"#;
        assert!(
            !run(untrusted, 0)
                .await
                .unwrap_err()
                .to_string()
                .contains("private-canary")
        );
    }

    #[test]
    fn replacing_a_validated_workdir_before_pinning_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let work = dir.path().join("work");
        std::fs::create_dir(&work).unwrap();
        let roots = canonical_roots(std::slice::from_ref(&work), "write").unwrap();
        std::fs::rename(&work, dir.path().join("old")).unwrap();
        std::fs::create_dir(&work).unwrap();
        assert!(matches!(
            pin_directory(&roots[0]),
            Err(SandboxError::InvalidPolicy(_))
        ));
    }

    #[tokio::test]
    async fn worker_keeps_original_output_mount_during_rename() {
        use std::fs;
        use tokio::time::{Duration, sleep, timeout};
        let temp = tempfile::tempdir().unwrap();
        let package = temp.path().join("package");
        let input = temp.path().join("input");
        let output = temp.path().join("output");
        let original = temp.path().join("original");
        for dir in [&package, &input, &output] {
            fs::create_dir(dir).unwrap();
        }
        fs::write(input.join("file"), "original").unwrap();
        fs::write(temp.path().join("secret"), "private").unwrap();
        std::os::unix::fs::symlink(temp.path().join("secret"), input.join("link")).unwrap();
        fs::write(
            package.join("runtime_fixture.py"),
            r#"
from pathlib import Path
import os, resource, time

def read_text(path):
    source = Path(path)
    assert source.read_text() == "original"
    try:
        source.write_text("changed")
        return "wrote input"
    except OSError:
        pass
    try:
        source.with_name("link").read_text()
        return "read outside"
    except OSError:
        pass
    Path("ready").touch()
    while not Path("continue").exists():
        time.sleep(0.01)
    Path("result").write_text("done")
    return "ok"

def crash(path):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    Path("crashing").touch()
    os.abort()
"#,
        )
        .unwrap();
        let executor = SandboxedPythonExecutor::new(python_config().unwrap()).unwrap();
        let mut tool = spec(&package, &input);
        tool.sandbox
            .write_roots
            .push(output.to_string_lossy().into_owned());
        let mut request = call();
        request.arguments = serde_json::json!({"path":input.join("file")}).to_string();
        let run = executor.execute_linux(tool.clone(), request, CancellationToken::new());
        let replace = async {
            while !output.join("ready").exists() {
                sleep(Duration::from_millis(10)).await;
            }
            fs::rename(&output, &original).unwrap();
            fs::create_dir(&output).unwrap();
            fs::write(original.join("continue"), "").unwrap();
            Ok::<_, SandboxError>(())
        };
        let (result, ()) = timeout(Duration::from_secs(10), async {
            tokio::try_join!(run, replace)
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(result, "ok");
        assert_eq!(fs::read_to_string(original.join("result")).unwrap(), "done");
        assert!(!output.join("result").exists());
        assert_eq!(fs::read_to_string(input.join("file")).unwrap(), "original");

        tool.import_path = "runtime_fixture:crash".into();
        let crash = executor
            .execute_linux(tool, call(), CancellationToken::new())
            .await;
        assert!(output.join("crashing").exists());
        assert!(
            matches!(crash, Err(SandboxError::WorkerFailedToStart(status)) if !status.success())
        );
    }

    #[tokio::test]
    async fn parallel_workers_overlap_and_are_reaped() {
        use r_runtime_tools::{ToolRegistry, ToolScheduler};
        use std::{
            fs,
            sync::Arc,
            time::{Duration, Instant},
        };
        use tokio::time::{sleep, timeout};

        let package = tempfile::tempdir().unwrap();
        let input = tempfile::tempdir().unwrap();
        let ready = tempfile::tempdir().unwrap();
        fs::write(
            package.path().join("runtime_fixture.py"),
            r#"
from pathlib import Path
import time

def read_text(path):
    source = Path(path)
    Path(source.name).touch()
    while not Path("go").exists():
        time.sleep(0.01)
    time.sleep(float(Path("go").read_text()))
    return source.read_text()
"#,
        )
        .unwrap();
        let mut tool = spec(package.path(), input.path());
        tool.parallel_safe = true;
        tool.sandbox
            .write_roots
            .push(ready.path().to_string_lossy().into_owned());
        let registry = ToolRegistry::new(vec![tool]).unwrap();
        let executor = SandboxedPythonExecutor::new(python_config().unwrap()).unwrap();
        let scheduler = ToolScheduler::new(registry, Arc::new(executor), 3).unwrap();
        let calls = (0..3)
            .map(|i| {
                let id = i.to_string();
                let path = input.path().join(&id);
                fs::write(&path, &id).unwrap();
                ToolCall {
                    id,
                    arguments: serde_json::json!({"path": path}).to_string(),
                    ..call()
                }
            })
            .collect();

        let start = Instant::now();
        let observe = async {
            while !(0..3).all(|i| ready.path().join(i.to_string()).exists()) {
                sleep(Duration::from_millis(10)).await;
            }
            let pids = worker_tree(3);
            assert!(pids.len() >= 6);
            // Allow slower CI hosts as much time for startup as one simulated call.
            let delay = start.elapsed().max(Duration::from_millis(300));
            fs::write(ready.path().join("delay"), delay.as_secs_f64().to_string()).unwrap();
            fs::rename(ready.path().join("delay"), ready.path().join("go")).unwrap();
            (pids, delay)
        };
        let (results, (pids, delay)) = timeout(Duration::from_secs(10), async {
            tokio::join!(
                scheduler.execute_batch_timed(calls, CancellationToken::new()),
                observe
            )
        })
        .await
        .expect("all three sandbox workers must start together");
        let elapsed = start.elapsed();
        let results = results.unwrap();
        assert_eq!(results.len(), 3);
        for (i, (call, result, elapsed_ms)) in results.into_iter().enumerate() {
            assert_eq!(call.id, i.to_string());
            assert_eq!(result.unwrap(), call.id);
            assert!(elapsed_ms > 0);
        }
        // wait() must have reaped all three direct children by batch completion.
        let remaining = |pid: &String| Path::new(&format!("/proc/{pid}")).try_exists().unwrap();
        for pid in &pids[..3] {
            assert!(!remaining(pid), "unreaped direct child PID {pid}");
        }
        assert_reaped(&pids[3..]).await;
        assert!(
            elapsed < 3 * delay,
            "batch took {elapsed:?} for three {delay:?} calls"
        );
    }

    #[tokio::test]
    #[ignore = "release-mode latency measurement on a namespace-enabled runner"]
    async fn sandbox_latency() {
        use r_runtime_tools::{ToolRegistry, ToolScheduler};
        use std::{fs, sync::Arc, time::Instant};

        let config = python_config().expect("python3 and sysconfig are required");
        let bwrap = discover_bwrap().expect("bubblewrap is required");
        for (program, flag) in [
            (Path::new("uname"), "-srm"),
            (bwrap.as_path(), "--version"),
            (Path::new("rustc"), "-V"),
            (config.python_executable.as_path(), "-V"),
        ] {
            let output = StdCommand::new(program).arg(flag).output().unwrap();
            assert!(output.status.success());
            println!("{}", String::from_utf8(output.stdout).unwrap().trim());
        }
        let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap();
        let cpu = cpuinfo
            .lines()
            .find_map(|line| {
                let (key, value) = line.split_once(':')?;
                matches!(key.trim(), "model name" | "Hardware").then(|| value.trim())
            })
            .unwrap_or("unknown CPU");
        println!(
            "cpu={cpu} available_parallelism={}",
            std::thread::available_parallelism().unwrap()
        );

        let package = tempfile::tempdir().unwrap();
        let input = tempfile::tempdir().unwrap();
        fs::write(input.path().join("file"), "hello").unwrap();
        fs::write(
            package.path().join("runtime_fixture.py"),
            "from pathlib import Path\ndef read_text(path): return Path(path).read_text()\n",
        )
        .unwrap();
        // Keep the launch plan and scheduler identical, but skip worker and tool imports.
        fs::write(package.path().join("startup.py"),
            "import sys\nsys.stdin.buffer.read()\nprint('{\"protocol_version\":1,\"tool_call_id\":\"call\",\"ok\":true,\"value\":\"hello\"}')\n").unwrap();
        for (label, module, cached) in [
            ("startup", "startup", true),
            ("full-cached-probe", "r_runtime._worker", true),
            ("full-first-call", "r_runtime._worker", false),
        ] {
            let make_scheduler = || {
                let mut config = config.clone();
                config.worker_module = module.into();
                let executor = Arc::new(SandboxedPythonExecutor::new(config).unwrap());
                let registry = ToolRegistry::new(vec![spec(package.path(), input.path())]).unwrap();
                ToolScheduler::new(registry, executor, 1).unwrap()
            };
            let mut scheduler = make_scheduler();
            let mut samples = Vec::new();
            for i in 0..105 {
                // Warmups populate the per-executor probe cache in the first two series.
                if !cached {
                    scheduler = make_scheduler();
                }
                let batch = vec![call()];
                let token = CancellationToken::new();
                let start = Instant::now();
                let mut results = scheduler.execute_batch(batch, token).await.unwrap();
                let elapsed = start.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(results.pop().unwrap().1.unwrap(), "hello");
                if i >= 5 {
                    samples.push(elapsed);
                }
            }
            samples.sort_by(f64::total_cmp);
            println!(
                "{label} n=100 p50={:.2} ms p95={:.2} ms",
                samples[49], samples[94]
            );
        }
    }

    #[tokio::test]
    async fn worker_reads_only_an_explicitly_bound_directory() {
        let temp = tempfile::tempdir().unwrap();
        let package = temp.path().join("package");
        let allowed = temp.path().join("allowed");
        let secret = temp.path().join("secret");
        std::fs::create_dir_all(&package).unwrap();
        std::fs::create_dir_all(&allowed).unwrap();
        std::fs::create_dir_all(&secret).unwrap();
        std::fs::write(
            package.join("runtime_fixture.py"),
            "from pathlib import Path\nimport subprocess, sys\ndef read_text(path): return Path(path).read_text()\ndef child_can_read(path):\n p = subprocess.run([sys.executable, '-c', 'from pathlib import Path; import sys; Path(sys.argv[1]).read_text()', path], capture_output=True)\n return p.returncode == 0\n",
        )
        .unwrap();
        let allowed_file = allowed.join("readme.txt");
        let hidden_file = secret.join("canary.txt");
        std::fs::write(&allowed_file, "allowed").unwrap();
        std::fs::write(&hidden_file, "do not expose").unwrap();

        let Some(config) = python_config() else {
            panic!("Linux sandbox test requires python3 and sysconfig paths");
        };
        let executor = SandboxedPythonExecutor::new(config).unwrap();
        let tool = spec(&package, &allowed);
        let result = executor
            .execute(
                tool.clone(),
                ToolCall {
                    id: "call_read".into(),
                    name: "read_text".into(),
                    arguments: serde_json::json!({"path": allowed_file}).to_string(),
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(result, Value::String("allowed".into()));

        let denied = executor
            .execute(
                tool,
                ToolCall {
                    id: "call_denied".into(),
                    name: "read_text".into(),
                    arguments: serde_json::json!({"path": hidden_file}).to_string(),
                },
                CancellationToken::new(),
            )
            .await;
        assert!(matches!(denied, Err(ToolError::Execution { .. })));

        let child_tool = PythonToolSpec {
            name: "child_can_read".into(),
            import_path: "runtime_fixture:child_can_read".into(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": false
            }),
            ..spec(&package, &allowed)
        };
        let child_result = executor
            .execute(
                child_tool,
                ToolCall {
                    id: "call_child".into(),
                    name: "child_can_read".into(),
                    arguments: serde_json::json!({"path": hidden_file}).to_string(),
                },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_eq!(child_result, Value::Bool(false));
    }

    #[tokio::test]
    async fn only_network_enabled_tool_can_connect_to_host_loopback() {
        use std::{fs, net::TcpListener};
        let package = tempfile::tempdir().unwrap();
        fs::write(
            package.path().join("runtime_fixture.py"),
            r#"
import os, socket

def connect(port):
    namespace = os.readlink("/proc/self/ns/net")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
            return [namespace, client.getsockname()[1]]
    except PermissionError:
        return [namespace, "denied"]
"#,
        )
        .unwrap();
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let host_net = fs::read_link("/proc/self/ns/net").unwrap();
        let executor = SandboxedPythonExecutor::new(python_config().unwrap()).unwrap();
        for network in [NetworkPolicy::Allow, NetworkPolicy::Deny] {
            let name = format!("connect_{network:?}");
            let tool = PythonToolSpec {
                name: name.clone(),
                import_path: "runtime_fixture:connect".into(),
                import_roots: vec![package.path().to_string_lossy().into_owned()],
                description: "Connect to a loopback listener".into(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {"port": {"type": "integer"}},
                    "required": ["port"]
                }),
                sandbox: SandboxPolicy {
                    network,
                    ..Default::default()
                },
                parallel_safe: false,
            };
            let request = ToolCall {
                id: name.clone(),
                name,
                arguments: serde_json::json!({"port": port}).to_string(),
            };
            let result = executor
                .execute(tool, request, CancellationToken::new())
                .await
                .unwrap();
            let namespace = Path::new(result[0].as_str().unwrap());
            match network {
                NetworkPolicy::Allow => {
                    assert_eq!(namespace, host_net);
                    let (_, peer) = listener.accept().unwrap();
                    assert_eq!(result[1], peer.port());
                }
                NetworkPolicy::Deny => {
                    assert_ne!(namespace, host_net);
                    assert_eq!(result[1], "denied");
                    assert_eq!(
                        listener.accept().unwrap_err().kind(),
                        std::io::ErrorKind::WouldBlock
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn executor_close_drains_and_reaps_warm_pool_workers_idempotently() {
        let mut config = python_config().unwrap();
        config.warm_pool_size = 2;
        let executor = SandboxedPythonExecutor::new(config).unwrap();
        let package = tempfile::tempdir().unwrap();
        std::fs::write(
            package.path().join("runtime_fixture.py"),
            "def read_text(path):\n    return path\n",
        )
        .unwrap();
        let tool = spec(package.path(), package.path());
        let result = executor
            .execute(tool, call(), CancellationToken::new())
            .await
            .unwrap();
        assert_eq!(result, "file");
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
        let pids: Vec<u32> = loop {
            let collected: Vec<u32> = {
                let pool = executor.pool.entries.lock().await;
                pool.values()
                    .flatten()
                    .filter_map(|prepared| prepared.child.id())
                    .collect()
            };
            if collected.len() == 2 || tokio::time::Instant::now() >= deadline {
                break collected;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        };
        assert_eq!(pids.len(), 2);
        executor.close().await;
        assert!(executor.pool.entries.lock().await.is_empty());
        for pid in pids {
            assert!(
                !Path::new(&format!("/proc/{pid}")).exists(),
                "warm pool worker PID {pid} was not reaped"
            );
        }
        // Calling close() again is a safe no-op.
        executor.close().await;
    }
}
