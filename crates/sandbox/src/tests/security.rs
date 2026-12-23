use super::*;
use r_runtime_tools::{ToolRegistry, ToolScheduler};
use std::{fs, os::unix::fs::symlink, sync::Arc};
use tokio::time::{Duration, sleep, timeout};

#[tokio::test]
async fn nested_mounts_and_links_respect_read_and_write_grants() {
    let temp = tempfile::tempdir().unwrap();
    let package = temp.path().join("package");
    let input = temp.path().join("input");
    let output = input.join("output");
    let protected = output.join("protected");
    let hidden = temp.path().join("hidden");
    fs::create_dir(&package).unwrap();
    fs::create_dir_all(&protected).unwrap();
    fs::write(&hidden, "hidden").unwrap();
    for dir in [&input, &protected, &package] {
        fs::write(dir.join("file"), "original").unwrap();
    }
    symlink(&hidden, input.join("outside")).unwrap();
    symlink("../../hidden", output.join("outside")).unwrap();
    symlink("/etc/passwd", output.join("system")).unwrap();
    symlink("../file", output.join("parent")).unwrap();
    symlink("protected", output.join("alias")).unwrap();

    fs::write(
        package.join("runtime_fixture.py"),
        r#"
import errno
from pathlib import Path

def read_text(path):
    out = Path.cwd()
    for link in [out / "outside", out.parent / "outside", out / "system"]:
        try:
            link.read_bytes()
        except FileNotFoundError:
            continue
        return "unexpected read"
    # Open an existing file only. A private scratch file would mask a missing target.
    for link in [out / "outside", out.parent / "outside"]:
        try:
            with link.open("r+b") as f:
                f.write(b"x")
        except FileNotFoundError:
            continue
        return "unexpected write"
    for target in [Path(path), out / "parent", out / "alias/file",
                   out / "protected/file", out / "protected/../../file"]:
        if target.read_text() != "original":
            return "missing read grant"
        try:
            target.write_text("changed")
        except OSError as e:
            if e.errno == errno.EROFS:
                continue
            raise
        return "unexpected mutation"
    (out / "result").write_text("allowed")
    return "ok"
"#,
    )
    .unwrap();
    let mut tool = spec(&package, &input);
    tool.sandbox
        .read_roots
        .push(protected.display().to_string());
    tool.sandbox.write_roots.push(output.display().to_string());
    let executor = SandboxedPythonExecutor::new(python_config().unwrap()).unwrap();
    let request = ToolCall {
        arguments: serde_json::json!({"path": package.join("file")}).to_string(),
        ..call()
    };
    let result = timeout(
        Duration::from_secs(10),
        executor.execute(tool, request, CancellationToken::new()),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(result, "ok");
    assert_eq!(
        fs::read_to_string(output.join("result")).unwrap(),
        "allowed"
    );
    assert_eq!(fs::read_to_string(hidden).unwrap(), "hidden");
    for dir in [&input, &protected, &package] {
        assert_eq!(fs::read_to_string(dir.join("file")).unwrap(), "original");
    }
}

#[test]
fn configured_symlinks_cannot_override_protected_roots() {
    let temp = tempfile::tempdir().unwrap();
    let package = temp.path().join("package");
    let input = temp.path().join("input");
    fs::create_dir(&package).unwrap();
    fs::create_dir(&input).unwrap();
    let config = SandboxConfig::new("/usr/bin/true", vec!["/usr".into()]);
    for target in [Path::new("/etc"), Path::new("/"), &package, &input] {
        let link = temp.path().join("alias");
        symlink(target, &link).unwrap();
        let mut tool = spec(&package, &input);
        tool.sandbox.write_roots.push(link.display().to_string());
        assert!(matches!(
            resolve_paths(&config, &tool),
            Err(SandboxError::InvalidPolicy(_))
        ));
        fs::remove_file(link).unwrap();
    }
}

async fn interrupt_worker_tree(cancel: bool) {
    let package = tempfile::tempdir().unwrap();
    let output = tempfile::tempdir().unwrap();
    fs::write(
        package.path().join("runtime_fixture.py"),
        r#"
import os, time
from pathlib import Path

def read_text(path):
    if os.fork() == 0 and os.fork() == 0:
        Path("ready").touch()
    time.sleep(30)
"#,
    )
    .unwrap();
    let mut tool = spec(package.path(), package.path());
    tool.sandbox
        .write_roots
        .push(output.path().display().to_string());
    tool.sandbox.timeout_ms = if cancel { 10_000 } else { 2_000 };
    let executor = SandboxedPythonExecutor::new(python_config().unwrap()).unwrap();
    executor.check_sandbox().await.unwrap();
    let scheduler = ToolScheduler::new(
        ToolRegistry::new(vec![tool]).unwrap(),
        Arc::new(executor),
        1,
    )
    .unwrap();
    assert_interrupted(scheduler, call(), output.path(), cancel).await;
}

pub(super) async fn assert_interrupted(
    scheduler: ToolScheduler,
    call: ToolCall,
    output: &Path,
    cancel: bool,
) {
    let token = CancellationToken::new();
    let mut batch = std::pin::pin!(scheduler.execute_batch(vec![call], token.clone()));
    let ready = output.join("ready");
    tokio::select! {
        result = &mut batch => panic!("batch ended before grandchild readiness: {result:?}"),
        _ = async {
            while !ready.exists() {
                sleep(Duration::from_millis(5)).await;
            }
        } => {}
    }
    let pids = worker_tree(1);
    // At least bubblewrap, worker, child and grandchild must be observable on the host.
    assert!(pids.len() >= 4, "incomplete tree: {pids:?}");
    if cancel {
        token.cancel();
    }
    let mut results = timeout(Duration::from_secs(if cancel { 1 } else { 3 }), batch)
        .await
        .expect("scheduler did not interrupt the worker")
        .unwrap();
    let error = results.pop().unwrap().1.unwrap_err();
    if cancel {
        assert!(matches!(error, ToolError::Cancelled(_)));
    } else {
        assert!(matches!(error, ToolError::Timeout(_)));
    }
    // The scheduler drops the source future. Include the direct child in the deadline.
    assert_reaped(&pids).await;
}

#[tokio::test]
async fn cancellation_reaps_worker_child_and_grandchild() {
    interrupt_worker_tree(true).await;
}

#[tokio::test]
async fn timeout_reaps_worker_child_and_grandchild() {
    interrupt_worker_tree(false).await;
}

#[tokio::test]
async fn malformed_frames_and_crashes_are_classified_without_diagnostics() {
    let package = tempfile::tempdir().unwrap();
    let output = tempfile::tempdir().unwrap();
    fs::write(
        package.path().join("runtime_fixture.py"),
        r#"
import os, signal
from pathlib import Path

def read_text(path):
    Path("started").touch()
    os.write(2, b"private-canary")
    if path == "kill":
        os.kill(os.getpid(), signal.SIGKILL)
    if path == "exit":
        os._exit(23)
    if path == "partial-exit":
        os.write(1, b"private-canary")
        os._exit(42)
    if path == "large-result":
        return "private-canary" * 300000
    if path == "large-frame":
        os.write(1, b"private-canary" * 300000)
    elif path == "large-stderr":
        os.write(2, b"private-canary" * 5000)
        return None
    else:
        os.write(1, path.encode())
    os._exit(0)
"#,
    )
    .unwrap();
    let executor = SandboxedPythonExecutor::new(python_config().unwrap()).unwrap();
    let mut tool = spec(package.path(), package.path());
    tool.sandbox
        .write_roots
        .push(output.path().display().to_string());
    // Force the hard cap to apply even with a more generous configured limit.
    tool.sandbox.output_limit_bytes = MAX_RESULT_BYTES * 2;
    let run = |path: &str| {
        let request = ToolCall {
            arguments: serde_json::json!({"path": path}).to_string(),
            ..call()
        };
        let started = output.path().join("started");
        let execute = executor.execute(tool.clone(), request, CancellationToken::new());
        async move {
            let error = timeout(Duration::from_secs(10), execute)
                .await
                .unwrap()
                .unwrap_err();
            fs::remove_file(started).expect("tool must have started");
            assert!(!error.to_string().contains("private-canary"));
            error
        }
    };
    for frame in [
        "",
        "private-canary",
        r#"[1,"call",true,1,null]"#,
        r#"{"protocol_version":1,"tool_call_id":"call","ok":true,"value":"private-canary""#,
        r#"{"protocol_version":2,"tool_call_id":"call","ok":true,"value":"private-canary"}"#,
        r#"{"protocol_version":1,"tool_call_id":"call","ok":true}"#,
        r#"{"protocol_version":1,"tool_call_id":"call","ok":true,"value":1,"extra":"private-canary"}"#,
        r#"{"protocol_version":1,"tool_call_id":"call","ok":false,"value":1,"error":"private-canary"}"#,
        r#"{"protocol_version":1,"tool_call_id":"call","ok":true,"value":1,"error":"private-canary"}"#,
        r#"{"protocol_version":1,"tool_call_id":"call","ok":true,"value":1}
{}"#,
    ] {
        assert!(
            matches!(run(frame).await, ToolError::Execution { message, .. }
            if message == SandboxError::InvalidResult.to_string()),
            "accepted or misclassified {frame:?}"
        );
    }
    for mode in ["large-frame", "large-stderr"] {
        assert!(
            matches!(run(mode).await, ToolError::Execution { message, .. }
            if message == "tool output exceeded its limit")
        );
    }
    assert!(
        matches!(run("large-result").await, ToolError::Execution { message, .. }
        if message == "tool result exceeds 4 MiB")
    );
    for mode in ["exit", "kill"] {
        assert!(
            matches!(run(mode).await, ToolError::WorkerFailedToStart { message, .. }
            if message.contains("exited before replying") && message.contains("interpreter"))
        );
    }
    assert!(
        matches!(run("partial-exit").await, ToolError::Execution { message, .. }
        if message.contains("42"))
    );
}
