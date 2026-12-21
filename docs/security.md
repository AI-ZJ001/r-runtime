# Security boundaries for Python tools

Treat model arguments and tool output as untrusted. The trusted host includes
your Python application, any model adapter, the runtime, its dependencies,
bubblewrap and the Linux kernel. Only the tool worker and its descendants
run inside the sandbox. A model can request a registered tool with any
schema-valid arguments. Keep grants small and validate business rules inside
the tool. Anything a tool can read may reach the model in its result.

## What the worker can access

- Bubblewrap gives each call a separate mount view and user, PID and IPC
  namespaces. It clears the environment, sets a minimal PATH and
  Python import path, disables user site packages and uses a private tmpfs
  at `/tmp` for HOME. The model client's environment stays on the host.
- The worker sees read-only system binaries and libraries under `/usr`,
  `/bin`, `/sbin`, `/lib` and `/lib64` where present, the loader cache if
  available, a private proc view and a device tree. The Python package
  parent, sysconfig library directories, **entire resolved base and active
  Python prefixes**, tool import roots and read roots are readable.
  Prefixes include sibling shared libraries used by standalone Python.
  Use dedicated installations, with no credentials or unrelated private
  data anywhere in those trees. An editable install exposes the package
  parent as well.
- Use absolute, trusted, stable directories. A configured symlink grants its
  resolved target. A link inside a mount only resolves within the worker's
  view. Rust checks directory identities and pins roots with file descriptors
  during launch. This does not snapshot contents or protect against changes
  before resolution. Keep source and data separate.
- Only `write_roots` grant persistent writable directory mounts. They cannot
  overlap Python or tool source roots. A path cannot appear in both read and
  write roots. More specific nested mounts apply last. The current directory
  is the first write root, otherwise the first read root, otherwise `/tmp`.
  Authorized outputs can be overwritten, deleted or shared across calls.
  Use per-run directories when data must stay separate. Keep host service
  sockets and trusted executable code out of writable directories.
- Both network policies retain the seccomp restrictions on packet sockets,
  mount and namespace operations, tracing and selected kernel interfaces.
  Keep sensitive Unix sockets out of authorized directories.

## Network permissions

Each `PythonTool` has its own `SandboxPolicy`. The default `network="deny"`
gives the worker a private network namespace and blocks IPv4 and IPv6 socket
creation with seccomp. The policy also applies to the worker's descendants.

Setting `network="allow"` shares the runtime's network namespace and permits
IPv4 and IPv6 sockets. The tool can contact reachable services, including
loopback and internal endpoints, listen on ports and send data it can read.
There is no host or port allowlist. Grant this only to trusted tools and
limit their readable data. The grant leaves file mounts unchanged, so the
host's DNS resolver configuration and CA certificates under `/etc` are
not automatically available.

## Limits and failure behavior

Defaults are 30 seconds wall time, 30 seconds CPU time, 1 GiB address space,
256 MiB file size and 128 open files. The worker lowers soft and hard limits
before importing the tool. Resource limits are per process or file. They do
not provide aggregate CPU, memory, process-count or disk quotas. A call uses
a fresh process and scratch space. See [latency measurements](performance.md).

The encoded request is capped at 1 MiB. The response is capped at 4 MiB or
the configured output limit, whichever is smaller. Stderr is capped at
64 KiB. Direct file-descriptor writes can corrupt the protocol. Keep tool
return values JSON-compatible. Rust forwards recognized exception class
names or a generic diagnostic, omitting exception text and stderr.
A nonzero exit with no stdout reports a
worker startup failure and exit status. Check bubblewrap, the interpreter
and shared libraries first. An abrupt tool crash before replying can produce
the same symptom.

Construction and model-only runs skip bubblewrap discovery. The first
sandboxed call or `await runtime.check_sandbox()` checks bubblewrap's FD
mount and seccomp options and runs a namespace probe. A completed probe
is cached per runtime, including failures. The first call's timeout covers
any probe it needs. Missing capabilities fail closed. Filter setup and
mount failures during a call also fail that call. There is no unsandboxed
fallback. Run the Linux tests on the deployment kernel before relying on
isolation. The backend targets Linux only and cannot protect against a
compromised host, kernel flaws, sensitive handles deliberately passed to
tools, or disclosure through files you grant.
