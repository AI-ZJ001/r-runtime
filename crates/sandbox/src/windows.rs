//! Cross-platform-compilable Windows sandbox backend descriptor and fail-closed probe stub.
//!
//! # Planned Windows Security Boundary Design
//!
//! When implemented and verified on a Windows runner, the Windows backend will isolate untrusted
//! tool workers using two kernel-enforced mechanisms with fail-closed semantics:
//!
//! 1. **AppContainer isolation** (`CreateAppContainerProfile` /
//!    `DeriveAppContainerSidFromAppContainerName` + `STARTUPINFOEXW` with
//!    `PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES`):
//!    - Launches each worker under a low-privilege AppContainer token with no ambient read/write
//!      access to the user profile, host filesystem, registry hives, or named pipes.
//!    - Grants explicit filesystem ACEs for the AppContainer SID only on explicitly authorized
//!      read roots (`FILE_GENERIC_READ | FILE_GENERIC_EXECUTE`), write roots and private scratch
//!      (`FILE_GENERIC_READ | FILE_GENERIC_WRITE | FILE_GENERIC_EXECUTE`), and Python runtime
//!      roots (read-only).
//!    - Controls network access via capability SIDs: omits `internetClient` and
//!      `privateNetworkClientServer` when `NetworkPolicy::Deny` is set, and grants network
//!      capability only when `NetworkPolicy::Allow` is explicitly configured.
//!
//! 2. **Win32 Job Object enforcement** (`CreateJobObjectW` + `SetInformationJobObject` +
//!    `AssignProcessToJobObject`):
//!    - `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so the entire worker process tree is terminated
//!      deterministically on cancellation, timeout, or handle drop.
//!    - `JOB_OBJECT_LIMIT_PROCESS_MEMORY` / `JOB_OBJECT_LIMIT_JOB_MEMORY` for memory ceilings.
//!    - `JOB_OBJECT_LIMIT_JOB_TIME` for CPU time limits.
//!    - `JOB_OBJECT_LIMIT_ACTIVE_PROCESS` to bound fork/spawn bombs.
//!    - `JOB_OBJECT_UILIMIT_*` restrictions to block clipboard, desktop, and user-handle escape.
//!
//! Until this backend is implemented and verified end-to-end on a Windows runner, every probe and
//! execution attempt MUST fail closed with [`SandboxError::UnsupportedPlatform`] and MUST NEVER
//! fall back to unsandboxed host execution.

use serde::Serialize;

use crate::SandboxError;

/// Static metadata describing the Windows AppContainer + Job Object sandbox backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct WindowsBackendDescriptor {
    pub name: &'static str,
    pub isolation_mechanism: &'static str,
    pub resource_enforcement: &'static str,
    pub implemented: bool,
    pub fail_closed: bool,
    pub status_detail: &'static str,
}

/// Descriptor for the planned Windows restricted sandbox backend.
pub const WINDOWS_BACKEND: WindowsBackendDescriptor = WindowsBackendDescriptor {
    name: "windows-restricted",
    isolation_mechanism: "AppContainer (PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES) with scoped filesystem ACLs and capability-gated networking",
    resource_enforcement: "Win32 Job Object (KILL_ON_JOB_CLOSE, memory/CPU/active-process limits, and UI restrictions)",
    implemented: false,
    fail_closed: true,
    status_detail: "Windows AppContainer/Job Object sandbox backend is not yet implemented or verified on a Windows runner; execution fails closed with UnsupportedPlatform and never falls back to unsandboxed host execution.",
};

/// Return metadata describing the Windows sandbox backend and its current fail-closed status.
pub fn describe_windows_backend() -> WindowsBackendDescriptor {
    WINDOWS_BACKEND
}

/// Fail-closed probe for the Windows sandbox backend.
///
/// Always returns `Err(SandboxError::UnsupportedPlatform)` until AppContainer + Job Object
/// execution is implemented and verified on a Windows runner.
pub fn probe_windows_backend() -> Result<(), SandboxError> {
    Err(SandboxError::UnsupportedPlatform)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_backend_probe_fails_closed_with_unsupported_platform() {
        let err = probe_windows_backend().unwrap_err();
        assert!(matches!(err, SandboxError::UnsupportedPlatform));
        let message = err.to_string();
        assert!(!message.is_empty());
        assert!(message.contains("unsupported on this platform"));
    }

    #[test]
    fn windows_backend_descriptor_documents_appcontainer_job_object_and_fail_closed() {
        let descriptor = describe_windows_backend();
        assert_eq!(descriptor.name, "windows-restricted");
        assert!(!descriptor.implemented);
        assert!(descriptor.fail_closed);
        assert!(descriptor.isolation_mechanism.contains("AppContainer"));
        assert!(descriptor.resource_enforcement.contains("Job Object"));
        assert!(descriptor.status_detail.contains("fails closed"));
    }
}
