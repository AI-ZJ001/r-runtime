//! Pure-Rust macOS Seatbelt SBPL (Sandbox Profile Language) profile generator.
//!
//! This module compiles on all platforms so profile generation, escaping, and policy validation
//! can be unit-tested everywhere. On macOS, it also exposes a probe helper checking for
//! `/usr/bin/sandbox-exec`. End-to-end execution via `sandbox-exec` is intentionally not claimed
//! verified until exercised on a macOS runner.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use r_runtime_protocol::{NetworkPolicy, SandboxPolicy};

use crate::{MAX_BOUND_ROOTS, SandboxError};

/// Standard system location of macOS `sandbox-exec`.
pub const SANDBOX_EXEC_PATH: &str = "/usr/bin/sandbox-exec";

/// Minimal macOS system read-only roots required for dynamic linking and runtime startup.
pub const SYSTEM_READ_ROOTS: &[&str] = &[
    "/usr/lib",
    "/usr/share",
    "/System/Library",
    "/Library/Apple",
    "/private/var/db/dyld",
];

/// Standard character devices needed read-only by Python/libc startup.
const SYSTEM_READ_LITERALS: &[&str] = &["/dev/null", "/dev/zero", "/dev/random", "/dev/urandom"];

/// Escape a string for safe embedding inside a double-quoted SBPL string literal.
///
/// Rejects NUL bytes and CR/LF control characters so paths cannot truncate C strings or break
/// out of SBPL expressions, and escapes `\` and `"`.
pub fn escape_sbpl_string(raw: &str) -> Result<String, SandboxError> {
    if raw.bytes().any(|b| b == 0) {
        return Err(SandboxError::InvalidPolicy(
            "SBPL string must not contain NUL bytes".into(),
        ));
    }
    if raw.bytes().any(|b| b == b'\n' || b == b'\r') {
        return Err(SandboxError::InvalidPolicy(
            "SBPL string must not contain CR or LF characters".into(),
        ));
    }
    let mut escaped = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            other => escaped.push(other),
        }
    }
    Ok(escaped)
}

fn validate_and_escape_path(raw: &str, label: &str) -> Result<String, SandboxError> {
    if raw.bytes().any(|b| b == 0) {
        return Err(SandboxError::InvalidPolicy(format!(
            "{label} root must not contain NUL bytes"
        )));
    }
    if raw.bytes().any(|b| b == b'\n' || b == b'\r') {
        return Err(SandboxError::InvalidPolicy(format!(
            "{label} root must not contain newline characters"
        )));
    }
    if raw.is_empty() || !raw.starts_with('/') {
        return Err(SandboxError::InvalidPolicy(format!(
            "{label} root must be an absolute path"
        )));
    }
    let normalized = normalize_posix_path(raw);
    if normalized == "/" {
        return Err(SandboxError::InvalidPolicy(format!(
            "{label} root '/' is not allowed"
        )));
    }
    escape_sbpl_string(&normalized)
}

fn normalize_posix_path(raw: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for segment in raw.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        "/".to_owned()
    } else {
        format!("/{}", parts.join("/"))
    }
}

fn paths_overlap(a: &str, b: &str) -> bool {
    a == b
        || a.strip_prefix(b).is_some_and(|rest| rest.starts_with('/'))
        || b.strip_prefix(a).is_some_and(|rest| rest.starts_with('/'))
}

fn path_to_str<'a>(path: &'a Path, label: &str) -> Result<&'a str, SandboxError> {
    path.to_str().ok_or_else(|| {
        SandboxError::InvalidPolicy(format!("{label} root must be valid UTF-8 for SBPL"))
    })
}

/// Generate a strict deny-default macOS Seatbelt SBPL profile for `policy`.
///
/// The generated profile:
/// - starts with `(version 1)` and `(deny default)`
/// - grants only minimal process, sysctl, and file-metadata permissions needed for runtime startup
/// - grants `(allow file-read* (subpath "..."))` for macOS system roots, `python_roots`,
///   `policy.read_roots`, `policy.write_roots`, and `scratch_dir`
/// - grants `(allow file-write* (subpath "..."))` exclusively for `policy.write_roots` and
///   `scratch_dir`
/// - grants `(allow network*)` only when `policy.network == NetworkPolicy::Allow`, and otherwise
///   emits `(deny network*)`
pub fn generate_sbpl_profile(
    policy: &SandboxPolicy,
    python_roots: &[PathBuf],
    scratch_dir: &Path,
) -> Result<String, SandboxError> {
    let total_roots = policy.read_roots.len() + policy.write_roots.len() + python_roots.len();
    if total_roots > MAX_BOUND_ROOTS {
        return Err(SandboxError::InvalidPolicy(
            "too many filesystem roots".into(),
        ));
    }

    // Validate all raw paths first so NUL bytes or malformed paths are rejected immediately.
    let mut normalized_python_roots = Vec::with_capacity(python_roots.len());
    let mut escaped_python_roots = Vec::with_capacity(python_roots.len());
    for root in python_roots {
        let raw = path_to_str(root, "Python runtime")?;
        let escaped = validate_and_escape_path(raw, "Python runtime")?;
        normalized_python_roots.push(normalize_posix_path(raw));
        escaped_python_roots.push(escaped);
    }

    let mut normalized_read_roots = Vec::with_capacity(policy.read_roots.len());
    let mut escaped_read_roots = Vec::with_capacity(policy.read_roots.len());
    for root in &policy.read_roots {
        let escaped = validate_and_escape_path(root, "read")?;
        normalized_read_roots.push(normalize_posix_path(root));
        escaped_read_roots.push(escaped);
    }

    let mut normalized_write_roots = Vec::with_capacity(policy.write_roots.len());
    let mut escaped_write_roots = Vec::with_capacity(policy.write_roots.len());
    for root in &policy.write_roots {
        let escaped = validate_and_escape_path(root, "write")?;
        normalized_write_roots.push(normalize_posix_path(root));
        escaped_write_roots.push(escaped);
    }

    let scratch_raw = path_to_str(scratch_dir, "scratch")?;
    let escaped_scratch = validate_and_escape_path(scratch_raw, "scratch")?;

    policy
        .validate_roots()
        .map_err(|err| SandboxError::InvalidPolicy(err.into()))?;

    // Check normalized conflicts across read/write roots even when paths do not exist on host.
    if normalized_write_roots
        .iter()
        .any(|w| normalized_read_roots.iter().any(|r| r == w))
    {
        return Err(SandboxError::InvalidPolicy(
            SandboxPolicy::ROOT_CONFLICT_ERROR.into(),
        ));
    }

    // Protect Python runtime roots from being writable.
    for write_root in &normalized_write_roots {
        if normalized_python_roots
            .iter()
            .any(|protected| paths_overlap(write_root, protected))
        {
            return Err(SandboxError::InvalidPolicy(
                "write roots cannot overlap Python runtime roots".into(),
            ));
        }
    }

    let mut read_subpaths = BTreeSet::new();
    for system_root in SYSTEM_READ_ROOTS {
        read_subpaths.insert(escape_sbpl_string(system_root)?);
    }
    for root in escaped_python_roots
        .into_iter()
        .chain(escaped_read_roots)
        .chain(escaped_write_roots.iter().cloned())
    {
        read_subpaths.insert(root);
    }
    read_subpaths.insert(escaped_scratch.clone());

    let mut write_subpaths = BTreeSet::new();
    for root in escaped_write_roots {
        write_subpaths.insert(root);
    }
    write_subpaths.insert(escaped_scratch);

    let mut profile = String::new();
    profile.push_str("(version 1)\n");
    profile.push_str("(deny default)\n\n");
    profile.push_str(";; Minimal process, sysctl, and metadata permissions for runtime startup.\n");
    profile.push_str("(allow process-exec)\n");
    profile.push_str("(allow process-fork)\n");
    profile.push_str("(allow signal (target self))\n");
    profile.push_str("(allow sysctl-read)\n");
    profile.push_str("(allow file-read-metadata)\n\n");

    profile.push_str(";; Minimal device literals required for runtime startup.\n");
    for literal in SYSTEM_READ_LITERALS {
        let escaped = escape_sbpl_string(literal)?;
        profile.push_str(&format!("(allow file-read* (literal \"{escaped}\"))\n"));
    }
    profile.push('\n');

    profile.push_str(";; Allowed read-only roots (system, Python runtime, read/write roots, and private scratch).\n");
    for subpath in &read_subpaths {
        profile.push_str(&format!("(allow file-read* (subpath \"{subpath}\"))\n"));
    }
    profile.push('\n');

    profile.push_str(";; Allowed writable roots (write roots and private scratch only).\n");
    for subpath in &write_subpaths {
        profile.push_str(&format!("(allow file-write* (subpath \"{subpath}\"))\n"));
    }
    profile.push('\n');

    profile.push_str(";; Network policy.\n");
    match policy.network {
        NetworkPolicy::Allow => profile.push_str("(allow network*)\n"),
        NetworkPolicy::Deny => profile.push_str("(deny network*)\n"),
    }

    Ok(profile)
}

/// Check whether macOS `/usr/bin/sandbox-exec` exists on disk.
#[cfg(target_os = "macos")]
pub fn discover_sandbox_exec() -> Option<PathBuf> {
    let path = PathBuf::from(SANDBOX_EXEC_PATH);
    path.is_file().then_some(path)
}

/// Probe for `/usr/bin/sandbox-exec` on macOS, failing closed if absent.
#[cfg(target_os = "macos")]
pub fn probe_sandbox_exec() -> Result<PathBuf, SandboxError> {
    discover_sandbox_exec().ok_or_else(|| {
        SandboxError::Setup(format!(
            "macOS sandbox-exec is unavailable at {SANDBOX_EXEC_PATH}"
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_policy(network: NetworkPolicy) -> SandboxPolicy {
        SandboxPolicy {
            read_roots: vec!["/workspace/readonly".into()],
            write_roots: vec!["/workspace/writable".into()],
            network,
            ..SandboxPolicy::default()
        }
    }

    #[test]
    fn generates_strict_deny_default_profile_with_expected_roots() {
        let policy = sample_policy(NetworkPolicy::Deny);
        let python_roots = vec![PathBuf::from("/Library/Frameworks/Python.framework")];
        let scratch = Path::new("/private/tmp/r-runtime-scratch-1");

        let profile = generate_sbpl_profile(&policy, &python_roots, scratch).unwrap();

        assert!(profile.starts_with("(version 1)\n(deny default)\n"));
        assert!(profile.contains("(allow process-exec)\n"));
        assert!(profile.contains("(allow sysctl-read)\n"));
        assert!(profile.contains("(allow file-read-metadata)\n"));

        // Read permissions cover system roots, python roots, read roots, write roots, and scratch.
        assert!(profile.contains(r#"(allow file-read* (subpath "/usr/lib"))"#));
        assert!(profile.contains(r#"(allow file-read* (subpath "/System/Library"))"#));
        assert!(
            profile
                .contains(r#"(allow file-read* (subpath "/Library/Frameworks/Python.framework"))"#)
        );
        assert!(profile.contains(r#"(allow file-read* (subpath "/workspace/readonly"))"#));
        assert!(profile.contains(r#"(allow file-read* (subpath "/workspace/writable"))"#));
        assert!(
            profile.contains(r#"(allow file-read* (subpath "/private/tmp/r-runtime-scratch-1"))"#)
        );

        // Write permissions cover ONLY write roots and private scratch.
        let write_lines: Vec<&str> = profile
            .lines()
            .filter(|line| line.starts_with("(allow file-write*"))
            .collect();
        assert_eq!(
            write_lines,
            vec![
                r#"(allow file-write* (subpath "/private/tmp/r-runtime-scratch-1"))"#,
                r#"(allow file-write* (subpath "/workspace/writable"))"#,
            ]
        );
        assert!(!profile.contains(r#"(allow file-write* (subpath "/workspace/readonly"))"#));
        assert!(
            !profile.contains(
                r#"(allow file-write* (subpath "/Library/Frameworks/Python.framework"))"#
            )
        );
    }

    #[test]
    fn network_policy_switches_between_deny_and_allow() {
        let python_roots = vec![PathBuf::from("/opt/homebrew/opt/python")];
        let scratch = Path::new("/tmp/r-runtime-scratch");

        let denied =
            generate_sbpl_profile(&sample_policy(NetworkPolicy::Deny), &python_roots, scratch)
                .unwrap();
        assert!(denied.contains("(deny network*)\n"));
        assert!(!denied.contains("(allow network*)"));

        let allowed =
            generate_sbpl_profile(&sample_policy(NetworkPolicy::Allow), &python_roots, scratch)
                .unwrap();
        assert!(allowed.contains("(allow network*)\n"));
        assert!(!allowed.contains("(deny network*)"));
    }

    #[test]
    fn escapes_quotes_and_backslashes_against_sbpl_injection() {
        let injected = r#"/workspace/dir\") (allow default) (subpath \""#;
        let escaped = escape_sbpl_string(injected).unwrap();
        assert_eq!(
            escaped,
            r#"/workspace/dir\\\") (allow default) (subpath \\\""#
        );

        let policy = SandboxPolicy {
            read_roots: vec![injected.into()],
            ..SandboxPolicy::default()
        };
        let profile =
            generate_sbpl_profile(&policy, &[], Path::new("/tmp/scratch\"\\dir")).unwrap();

        // The injected directive must remain safely quoted inside a single subpath rule.
        assert!(profile.contains(
            r#"(allow file-read* (subpath "/workspace/dir\\\") (allow default) (subpath \\\""))"#
        ));
        assert!(profile.contains(r#"(allow file-write* (subpath "/tmp/scratch\"\\dir"))"#));
        // Must never emit a top-level `(allow default)` line.
        assert!(!profile.lines().any(|line| line.trim() == "(allow default)"));
    }

    #[test]
    fn rejects_nul_bytes_and_control_characters() {
        assert!(matches!(
            escape_sbpl_string("/tmp/bad\0path"),
            Err(SandboxError::InvalidPolicy(msg)) if msg.contains("NUL")
        ));
        assert!(matches!(
            escape_sbpl_string("/tmp/bad\n(allow default)"),
            Err(SandboxError::InvalidPolicy(_))
        ));
        assert!(matches!(
            escape_sbpl_string("/tmp/bad\r(allow default)"),
            Err(SandboxError::InvalidPolicy(_))
        ));

        let bad_read = SandboxPolicy {
            read_roots: vec!["/tmp/a\0b".into()],
            ..SandboxPolicy::default()
        };
        assert!(matches!(
            generate_sbpl_profile(&bad_read, &[], Path::new("/tmp/scratch")),
            Err(SandboxError::InvalidPolicy(msg)) if msg.contains("NUL")
        ));

        let bad_write = SandboxPolicy {
            write_roots: vec!["/tmp/w\0b".into()],
            ..SandboxPolicy::default()
        };
        assert!(matches!(
            generate_sbpl_profile(&bad_write, &[], Path::new("/tmp/scratch")),
            Err(SandboxError::InvalidPolicy(msg)) if msg.contains("NUL")
        ));

        assert!(matches!(
            generate_sbpl_profile(
                &SandboxPolicy::default(),
                &[PathBuf::from("/opt/py\0thon")],
                Path::new("/tmp/scratch"),
            ),
            Err(SandboxError::InvalidPolicy(msg)) if msg.contains("NUL")
        ));

        assert!(matches!(
            generate_sbpl_profile(
                &SandboxPolicy::default(),
                &[],
                Path::new("/tmp/scratch\0dir"),
            ),
            Err(SandboxError::InvalidPolicy(msg)) if msg.contains("NUL")
        ));
    }

    #[test]
    fn rejects_relative_root_slash_and_conflicting_roots() {
        let relative = SandboxPolicy {
            read_roots: vec!["relative/path".into()],
            ..SandboxPolicy::default()
        };
        assert!(matches!(
            generate_sbpl_profile(&relative, &[], Path::new("/tmp/scratch")),
            Err(SandboxError::InvalidPolicy(_))
        ));

        let root_slash = SandboxPolicy {
            read_roots: vec!["/".into()],
            ..SandboxPolicy::default()
        };
        assert!(matches!(
            generate_sbpl_profile(&root_slash, &[], Path::new("/tmp/scratch")),
            Err(SandboxError::InvalidPolicy(_))
        ));

        let conflict = SandboxPolicy {
            read_roots: vec!["/workspace/shared/".into()],
            write_roots: vec!["/workspace/shared".into()],
            ..SandboxPolicy::default()
        };
        assert!(matches!(
            generate_sbpl_profile(&conflict, &[], Path::new("/tmp/scratch")),
            Err(SandboxError::InvalidPolicy(msg)) if msg.contains("write_roots")
        ));

        let python_overlap = SandboxPolicy {
            write_roots: vec!["/opt/python/site-packages".into()],
            ..SandboxPolicy::default()
        };
        assert!(matches!(
            generate_sbpl_profile(
                &python_overlap,
                &[PathBuf::from("/opt/python")],
                Path::new("/tmp/scratch"),
            ),
            Err(SandboxError::InvalidPolicy(msg)) if msg.contains("overlap")
        ));
    }
}
