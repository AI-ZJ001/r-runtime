use super::*;
use r_runtime_tools::{ToolRegistry, ToolScheduler};
use serde_json::json;
use std::{fs, os::unix::fs::symlink, sync::Arc};

fn scheduler(policy: SandboxPolicy) -> ToolScheduler {
    // Deliberately omit Python roots. No interpreter or import mount is required.
    let executor =
        Arc::new(SandboxedPythonExecutor::new(SandboxConfig::new("/bin/true", vec![])).unwrap());
    let mut scheduler =
        ToolScheduler::new(ToolRegistry::new(vec![]).unwrap(), executor.clone(), 1).unwrap();
    let names = ["bash", "read_file", "write_file", "list_dir"]
        .map(String::from)
        .to_vec();
    scheduler.add_source(Arc::new(
        BuiltinSource::new(executor, names, policy).unwrap(),
    ));
    scheduler
}

fn request(name: &str, arguments: Value) -> ToolCall {
    ToolCall {
        id: "test".into(),
        name: name.into(),
        arguments: arguments.to_string(),
    }
}

#[tokio::test]
async fn builtin_grants_reject_read_only_nested_paths_and_links() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let protected = root.join("protected");
    fs::create_dir(&protected).unwrap();
    fs::write(protected.join("file"), "unchanged").unwrap();
    symlink("/tmp", root.join("scratch")).unwrap();
    symlink("/lib", root.join("system")).unwrap();
    let scheduler = scheduler(SandboxPolicy {
        read_roots: vec![protected.display().to_string()],
        write_roots: vec![root.display().to_string()],
        ..SandboxPolicy::default()
    });
    let mut calls = vec![
        request("read_file", json!({"path":protected.join("file")})),
        request("list_dir", json!({"path":root.join("system")})),
        request("read_file", json!({"path":"/etc/ld.so.cache"})),
    ];
    for path in ["protected/file", "../outside", "scratch/f", "scratch"] {
        calls.push(request(
            "write_file",
            json!({"path":root.join(path), "content":"x"}),
        ));
    }
    let mut results = scheduler
        .execute_batch(calls, CancellationToken::new())
        .await
        .unwrap()
        .into_iter();
    assert_eq!(results.next().unwrap().1.unwrap()["content"], "unchanged");
    for (_, result) in results {
        assert!(
            matches!(result, Err(ToolError::Execution { .. })),
            "{result:?}"
        );
    }
    assert_eq!(
        fs::read_to_string(protected.join("file")).unwrap(),
        "unchanged"
    );
}

#[tokio::test]
async fn builtin_rejects_writable_system_mounts() {
    let results = scheduler(SandboxPolicy {
        write_roots: vec!["/usr/bin".into()],
        ..SandboxPolicy::default()
    })
    .execute_batch(
        vec![request("bash", json!({"command":"true"}))],
        CancellationToken::new(),
    )
    .await
    .unwrap();
    assert!(
        results[0]
            .1
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("system mounts")
    );
}

#[tokio::test]
async fn bash_is_fresh_and_denies_network_by_default() {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let connect = request(
        "bash",
        json!({"command":format!("echo test >/dev/tcp/127.0.0.1/{port}")}),
    );
    let results = scheduler(SandboxPolicy::default()).execute_batch(vec![
        request("bash", json!({"command":"touch /tmp/marker; ulimit -n"})),
        request("bash", json!({"command":"test ! -e /tmp/marker && test -z \"$PYTHONPATH\" && test ! -w /bin/bash"})),
        connect.clone(),
    ], CancellationToken::new()).await.unwrap();
    assert_eq!(results[0].1.as_ref().unwrap()["stdout"], "128\n");
    assert_eq!(results[1].1.as_ref().unwrap()["exit_code"], 0);
    assert_ne!(results[2].1.as_ref().unwrap()["exit_code"], 0);
    let allowed = scheduler(SandboxPolicy {
        network: NetworkPolicy::Allow,
        ..SandboxPolicy::default()
    })
    .execute_batch(vec![connect], CancellationToken::new())
    .await
    .unwrap();
    assert_eq!(allowed[0].1.as_ref().unwrap()["exit_code"], 0);
}

#[tokio::test]
async fn bash_timeout_and_cancellation_reap_descendants() {
    for cancel in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let scheduler = scheduler(SandboxPolicy {
            write_roots: vec![dir.path().display().to_string()],
            timeout_ms: if cancel { 10_000 } else { 2_000 },
            ..SandboxPolicy::default()
        });
        let call = request(
            "bash",
            json!({"command":"(sleep 30 & touch ready; wait) & wait"}),
        );
        super::security::assert_interrupted(scheduler, call, dir.path(), cancel).await;
    }
}
