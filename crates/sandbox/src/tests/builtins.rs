use super::*;
use r_runtime_tools::{ToolRegistry, ToolScheduler};
use serde_json::json;
use std::{fs, os::unix::fs::symlink, sync::Arc};

fn scheduler(policy: SandboxPolicy) -> ToolScheduler {
    // Deliberately omit Python roots. No interpreter or import mount is required.
    let executor = Arc::new(SandboxedPythonExecutor::new(SandboxConfig::new("", vec![])).unwrap());
    let mut scheduler =
        ToolScheduler::new(ToolRegistry::new(vec![]).unwrap(), executor.clone(), 1).unwrap();
    let names = [
        "bash",
        "read_file",
        "write_file",
        "edit_file",
        "apply_patch",
        "list_dir",
        "grep",
        "glob",
    ]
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
    assert_eq!(
        results.next().unwrap().1.unwrap()["content"],
        "1\tunchanged\n"
    );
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

#[tokio::test]
async fn write_failure_preserves_existing_file_and_cleans_temp() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = root.join("keep.txt");
    fs::write(&path, "original").unwrap();
    let scheduler = scheduler(SandboxPolicy {
        write_roots: vec![root.display().to_string()],
        file_size_limit_bytes: 4,
        ..SandboxPolicy::default()
    });
    let results = scheduler
        .execute_batch(
            vec![request(
                "write_file",
                json!({"path": path, "content": "too long content"}),
            )],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(results[0].1.is_err(), "{:?}", results[0].1);
    assert_eq!(fs::read_to_string(&path).unwrap(), "original");
    let names: Vec<_> = fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, vec![std::ffi::OsString::from("keep.txt")]);
}

#[tokio::test]
async fn write_replaces_existing_file_and_preserves_mode() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = root.join("keep.txt");
    fs::write(&path, "old").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    let scheduler = scheduler(SandboxPolicy {
        write_roots: vec![root.display().to_string()],
        ..SandboxPolicy::default()
    });
    let results = scheduler
        .execute_batch(
            vec![request(
                "write_file",
                json!({"path": path, "content": "new"}),
            )],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(results[0].1.as_ref().unwrap()["bytes_written"], 3);
    assert_eq!(fs::read_to_string(&path).unwrap(), "new");
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[tokio::test]
async fn read_file_paginates_and_rejects_binary() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = root.join("lines.txt");
    fs::write(&path, "a\nb\nc\nd\n").unwrap();
    let binary = root.join("binary.bin");
    fs::write(&binary, [0_u8, 1, 2]).unwrap();
    let scheduler = scheduler(SandboxPolicy {
        read_roots: vec![root.display().to_string()],
        ..SandboxPolicy::default()
    });
    let results = scheduler
        .execute_batch(
            vec![
                request("read_file", json!({"path": path, "offset": 2, "limit": 2})),
                request("read_file", json!({"path": path, "offset": 1, "limit": 10})),
                request("read_file", json!({"path": binary})),
                request("read_file", json!({"path": root.join("missing")})),
            ],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    let paged = results[0].1.as_ref().unwrap();
    assert_eq!(paged["content"], "2\tb\n3\tc\n");
    assert_eq!(paged["start_line"], 2);
    assert_eq!(paged["end_line"], 3);
    assert_eq!(paged["total_lines"], 4);
    assert_eq!(paged["truncated"], true);
    let all = results[1].1.as_ref().unwrap();
    assert_eq!(all["content"], "1\ta\n2\tb\n3\tc\n4\td\n");
    assert_eq!(all["truncated"], false);
    let binary_error = results[2].1.as_ref().unwrap_err().to_string();
    assert!(binary_error.contains("binary"), "{binary_error}");
    let missing_error = results[3].1.as_ref().unwrap_err().to_string();
    assert!(missing_error.contains("not found"), "{missing_error}");
}

#[tokio::test]
async fn edit_file_requires_unique_match_and_replaces_all() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = root.join("edit.txt");
    fs::write(&path, "hello world\nx x\n").unwrap();
    let scheduler = scheduler(SandboxPolicy {
        write_roots: vec![root.display().to_string()],
        ..SandboxPolicy::default()
    });
    let results = scheduler
        .execute_batch(
            vec![
                request("edit_file", json!({"path": path, "old_string": "world", "new_string": "rust"})),
                request("edit_file", json!({"path": path, "old_string": "missing", "new_string": "x"})),
                request("edit_file", json!({"path": path, "old_string": "x", "new_string": "y"})),
                request("edit_file", json!({"path": path, "old_string": "x", "new_string": "y", "replace_all": true})),
            ],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(results[0].1.as_ref().unwrap()["replacements"], 1);
    let missing = results[1].1.as_ref().unwrap_err().to_string();
    assert!(missing.contains("not found"), "{missing}");
    let ambiguous = results[2].1.as_ref().unwrap_err().to_string();
    assert!(ambiguous.contains("multiple times"), "{ambiguous}");
    assert_eq!(results[3].1.as_ref().unwrap()["replacements"], 2);
    assert_eq!(fs::read_to_string(&path).unwrap(), "hello rust\ny y\n");
}

#[tokio::test]
async fn bash_honors_validated_cwd() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let scheduler = scheduler(SandboxPolicy {
        write_roots: vec![root.display().to_string()],
        ..SandboxPolicy::default()
    });
    let outside = scheduler
        .execute_batch(
            vec![request("bash", json!({"command": "pwd", "cwd": "/etc"}))],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(outside[0].1.is_err());
    let results = scheduler
        .execute_batch(
            vec![request("bash", json!({"command": "pwd", "cwd": root}))],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    let result = results[0].1.as_ref().unwrap();
    assert_eq!(result["exit_code"], 0);
    assert_eq!(
        result["stdout"].as_str().unwrap().trim(),
        root.display().to_string()
    );
}

#[tokio::test]
async fn grep_and_glob_respect_grants_and_gitignore() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(root.join("a.rs"), "hello\nworld\n").unwrap();
    fs::write(root.join("b.txt"), "Hello there\n").unwrap();
    fs::write(root.join(".gitignore"), "ignored/\n").unwrap();
    fs::create_dir(root.join("ignored")).unwrap();
    fs::write(root.join("ignored/skip.rs"), "hello ignored\n").unwrap();
    let scheduler = scheduler(SandboxPolicy {
        read_roots: vec![root.display().to_string()],
        ..SandboxPolicy::default()
    });
    let results = scheduler
        .execute_batch(
            vec![
                request("grep", json!({"pattern": "^hello$", "path": root})),
                request(
                    "grep",
                    json!({"pattern": "hello", "path": root, "case_insensitive": true}),
                ),
                request("glob", json!({"pattern": "**/*.rs", "path": root})),
                request("grep", json!({"pattern": "x", "path": "/etc"})),
            ],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    let first = results[0].1.as_ref().unwrap();
    let matches = first["matches"].as_array().unwrap();
    assert_eq!(matches.len(), 1);
    assert!(matches[0]["path"].as_str().unwrap().ends_with("a.rs"));
    assert_eq!(matches[0]["line"], 1);
    assert_eq!(matches[0]["text"], "hello");
    let insensitive = results[1].1.as_ref().unwrap()["matches"]
        .as_array()
        .unwrap();
    assert_eq!(insensitive.len(), 2);
    let paths = results[2].1.as_ref().unwrap()["paths"].as_array().unwrap();
    assert_eq!(paths.len(), 1);
    assert!(paths[0].as_str().unwrap().ends_with("a.rs"));
    assert!(results[3].1.is_err());
}

#[tokio::test]
async fn write_file_creates_parent_directories() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let path = root.join("a/b/c.txt");
    let scheduler = scheduler(SandboxPolicy {
        write_roots: vec![root.display().to_string()],
        ..SandboxPolicy::default()
    });
    let results = scheduler
        .execute_batch(
            vec![request(
                "write_file",
                json!({"path": path, "content": "nested"}),
            )],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(results[0].1.as_ref().unwrap()["bytes_written"], 6);
    assert_eq!(fs::read_to_string(&path).unwrap(), "nested");
}

#[tokio::test]
async fn apply_patch_changes_multiple_files_and_validates_first() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let keep = root.join("keep.txt");
    let remove = root.join("remove.txt");
    fs::write(&keep, "one\ntwo\n").unwrap();
    fs::write(&remove, "bye").unwrap();
    let scheduler = scheduler(SandboxPolicy {
        write_roots: vec![root.display().to_string()],
        ..SandboxPolicy::default()
    });
    let created = root.join("new/dir/created.txt");
    let results = scheduler
        .execute_batch(
            vec![
                request(
                    "apply_patch",
                    json!({"changes": [
                        {"path": created, "content": "fresh"},
                        {"path": keep, "old_string": "two", "new_string": "TWO"},
                        {"path": remove, "delete": true},
                    ]}),
                ),
                request(
                    "apply_patch",
                    json!({"changes": [
                        {"path": root.join("untouched.txt"), "content": "x"},
                        {"path": keep, "old_string": "missing", "new_string": "y"},
                    ]}),
                ),
            ],
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        results[0].1.as_ref().unwrap()["applied"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(fs::read_to_string(&created).unwrap(), "fresh");
    assert_eq!(fs::read_to_string(&keep).unwrap(), "one\nTWO\n");
    assert!(!remove.exists());
    assert!(results[1].1.is_err());
    assert!(!root.join("untouched.txt").exists());
    assert_eq!(fs::read_to_string(&keep).unwrap(), "one\nTWO\n");
}
