use serde::{Deserialize, Serialize};

/// Sandbox execution backend targeted for a given operating system.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxBackend {
    /// Linux bubblewrap (`bwrap`) with user/PID/IPC/mount/network namespaces and seccomp-bpf.
    Bubblewrap,
    /// macOS Seatbelt (`sandbox-exec`) driven by generated deny-default SBPL profiles.
    Seatbelt,
    /// Windows AppContainer + Job Object restricted execution backend.
    WindowsRestricted,
}

impl SandboxBackend {
    /// Stable lowercase identifier for this backend.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Bubblewrap => "bubblewrap",
            Self::Seatbelt => "seatbelt",
            Self::WindowsRestricted => "windows-restricted",
        }
    }
}

/// Summary of sandbox backend support and actionable remediation guidance for a target OS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PlatformSupport {
    pub target_os: &'static str,
    pub backend: Option<SandboxBackend>,
    pub backend_name: &'static str,
    /// Whether the sandbox execution backend is compiled and active for this target OS.
    ///
    /// Note that runtime availability still depends on host prerequisites (for example,
    /// `bwrap` and unprivileged namespaces on Linux). On platforms where execution is not
    /// yet wired and verified, this is `false` and the runtime fails closed.
    pub compiled_available: bool,
    /// Always `true`: the runtime never falls back to unsandboxed host execution.
    pub fail_closed: bool,
    pub guidance: &'static str,
}

/// Select the sandbox backend corresponding to `target_os`.
pub fn backend_for_os(target_os: &str) -> Option<SandboxBackend> {
    match target_os {
        "linux" => Some(SandboxBackend::Bubblewrap),
        "macos" => Some(SandboxBackend::Seatbelt),
        "windows" => Some(SandboxBackend::WindowsRestricted),
        _ => None,
    }
}

/// Return the sandbox backend mapped to the current compile-time `target_os`.
pub fn current_backend() -> Option<SandboxBackend> {
    backend_for_os(std::env::consts::OS)
}

/// Describe sandbox support and actionable guidance for `target_os`.
pub fn platform_status_for_os(target_os: &'static str) -> PlatformSupport {
    match backend_for_os(target_os) {
        Some(SandboxBackend::Bubblewrap) => PlatformSupport {
            target_os,
            backend: Some(SandboxBackend::Bubblewrap),
            backend_name: SandboxBackend::Bubblewrap.name(),
            compiled_available: true,
            fail_closed: true,
            guidance: "Linux bubblewrap backend is compiled in. Ensure `bwrap` (supporting --ro-bind-fd, --bind-fd, --ro-bind-data, --perms, and --seccomp) is installed in /usr/bin, /bin, or /usr/local/bin and that unprivileged user, PID, IPC, and network namespaces are enabled.",
        },
        Some(SandboxBackend::Seatbelt) => PlatformSupport {
            target_os,
            backend: Some(SandboxBackend::Seatbelt),
            backend_name: SandboxBackend::Seatbelt.name(),
            compiled_available: false,
            fail_closed: true,
            guidance: "macOS Seatbelt SBPL profile generation and /usr/bin/sandbox-exec probing are compiled in, but end-to-end macOS Seatbelt execution is not yet enabled or verified on a macOS runner. Execution fails closed with UnsupportedPlatform instead of running unsandboxed.",
        },
        Some(SandboxBackend::WindowsRestricted) => PlatformSupport {
            target_os,
            backend: Some(SandboxBackend::WindowsRestricted),
            backend_name: SandboxBackend::WindowsRestricted.name(),
            compiled_available: false,
            fail_closed: true,
            guidance: "Windows AppContainer + Job Object sandbox execution is not yet implemented or verified on a Windows runner. Execution fails closed with UnsupportedPlatform instead of running unsandboxed.",
        },
        None => PlatformSupport {
            target_os,
            backend: None,
            backend_name: "unsupported",
            compiled_available: false,
            fail_closed: true,
            guidance: "No sandbox backend is supported on this operating system. Execution fails closed with UnsupportedPlatform; run on Linux with bubblewrap enabled.",
        },
    }
}

/// Describe sandbox support and actionable guidance for the current host platform.
pub fn platform_status() -> PlatformSupport {
    platform_status_for_os(std::env::consts::OS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_selection_matches_known_and_unknown_targets() {
        assert_eq!(backend_for_os("linux"), Some(SandboxBackend::Bubblewrap));
        assert_eq!(backend_for_os("macos"), Some(SandboxBackend::Seatbelt));
        assert_eq!(
            backend_for_os("windows"),
            Some(SandboxBackend::WindowsRestricted)
        );
        assert_eq!(backend_for_os("freebsd"), None);
        assert_eq!(backend_for_os("unknown"), None);
    }

    #[test]
    fn platform_status_reports_honest_availability_and_fail_closed_guidance() {
        let linux = platform_status_for_os("linux");
        assert_eq!(linux.backend, Some(SandboxBackend::Bubblewrap));
        assert_eq!(linux.backend_name, "bubblewrap");
        assert!(linux.compiled_available);
        assert!(linux.fail_closed);
        assert!(linux.guidance.contains("bwrap"));

        let macos = platform_status_for_os("macos");
        assert_eq!(macos.backend, Some(SandboxBackend::Seatbelt));
        assert_eq!(macos.backend_name, "seatbelt");
        assert!(!macos.compiled_available);
        assert!(macos.fail_closed);
        assert!(macos.guidance.contains("sandbox-exec"));
        assert!(macos.guidance.contains("fails closed"));

        let windows = platform_status_for_os("windows");
        assert_eq!(windows.backend, Some(SandboxBackend::WindowsRestricted));
        assert_eq!(windows.backend_name, "windows-restricted");
        assert!(!windows.compiled_available);
        assert!(windows.fail_closed);
        assert!(windows.guidance.contains("AppContainer"));
        assert!(windows.guidance.contains("Job Object"));
        assert!(windows.guidance.contains("fails closed"));

        let other = platform_status_for_os("openbsd");
        assert_eq!(other.backend, None);
        assert_eq!(other.backend_name, "unsupported");
        assert!(!other.compiled_available);
        assert!(other.fail_closed);
        assert!(other.guidance.contains("fails closed"));
    }

    #[test]
    fn current_host_status_matches_compile_target() {
        let status = platform_status();
        assert_eq!(status.target_os, std::env::consts::OS);
        assert_eq!(status.backend, current_backend());
        assert!(status.fail_closed);
        #[cfg(target_os = "linux")]
        {
            assert_eq!(current_backend(), Some(SandboxBackend::Bubblewrap));
            assert!(status.compiled_available);
        }
    }
}
