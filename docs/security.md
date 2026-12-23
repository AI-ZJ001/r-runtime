# Security boundaries for tools

Treat model arguments and tool output as untrusted. The trusted host includes
your Python application, any model adapter, the runtime, its dependencies,
bubblewrap and the Linux kernel. Only the tool worker and its descendants
run inside the sandbox. A model can request a registered tool with any
schema-valid arguments. Keep grants small and validate business rules inside
the tool. Anything a tool can read may reach the model in its result.
Long runs can send prior results to the configured model again for
[summarization](architecture.md#context-window). Treat summaries as
untrusted model output. They may contain sensitive data or errors and
can persist in checkpoints.

| Registration | Trust and isolation | Use for |
| --- | --- | --- |
| `@tool`, `PythonTool` | Each invocation runs in a fresh Linux sandbox. Imports and annotation inference performed by your app run on the host. | Importable tools that need restricted file or network access |
| `builtin_tools` | Sandboxed Bash and file operations, host or sandbox searches | Explicitly enabled Bash, files and search |
| `McpServer` | Trusted server outside the sandbox with local account or remote service permissions | Existing services you have reviewed and filtered |
| `HostTool(fn, trusted=True)` | Explicitly trusted, unsandboxed code in the host Python process | Closures and existing framework callbacks that need host state |

Existing sandbox registrations keep their isolation. Failed imports, missing
bubblewrap and policy failures never switch a tool to host execution. To
preserve isolation, move local logic into an importable module and pass data
as arguments. Only wrap the original function in `HostTool` after reviewing
the additional access it receives.

## Built-in tools

Only names in `builtin_tools` are registered. Bash, file operations and
sandboxed searches use the Python worker's bubblewrap launcher, namespace
and seccomp policies, resource limits and private scratch space.
These calls require bubblewrap with
`--perms` and `--ro-bind-data` to mount the embedded Rust worker.
They omit Python prefixes, package and import mounts. They see system
library directories and Bash also sees `/bin` and `/usr/bin`. System
installations can include other programs and libraries, including Python.
Built-ins reject write grants overlapping their system binary or library mounts.

File tools require an absolute path under `read_roots` or `write_roots`,
reject `..` and symbolic links, and use the most specific matching grant.
`write_file` requires a write grant even for paths under `/tmp`. It
writes a temporary file in the same directory and renames it over the
target, preserving existing permission bits. A replacement creates a new
inode. Other hard links still refer to the old inode. A hard link inside
a grant can expose data also named outside it. Keep unrelated files and
links out of granted directories. `bash` can use every program and mount in the sandbox, including private
scratch space. Granting Bash can allow reading or modifying files even
when the corresponding file tools are disabled. Avoid sensitive roots.

The smaller of 4 MiB and `output_limit_bytes` bounds the escaped text
payload. Bash uses that budget first for stdout and then stderr, with a
64 KiB raw stderr cap. Exit status and truncation metadata are separate.
One-shot calls use a private PID namespace. On cancellation or timeout
the launcher signals bubblewrap through a pidfd when available, falling
back to a process group signal. Cleanup can outlast the call.

`apply_patch` checks grants, edit matches and delete targets and creates all
replacement temp files before changing any target. It then applies operations
in order. Each file replacement uses an atomic rename. A failure during that
final rename/unlink sequence can leave earlier changes in place; rollback is
not automatic.

Prewarmed workers each serve one request. Shared writable mounts still
persist. Named Bash sessions have a longer lifetime. A host-approved name
can reuse shell state and private scratch files across runs on the same
`Runtime`. Session commands share the shell and may affect background
processes from earlier calls. A timeout can end the session. Keep separate
runtimes for separate users and trust domains.

`grep` and `glob` default to `builtin_search_mode="host"`. This runs the
search in the host process without sandbox isolation or worker resource
limits. Use trusted, stable roots. With `builtin_search_mode="sandbox"`,
an embedded Rust worker searches inside bubblewrap with the same mounts
and limits as file tools. Missing bubblewrap, denied namespaces and worker
failures return errors. There is no fallback to host search.

Both modes check the requested path against grants, reject symlinks in
the search path and disable symlink following during traversal. The same
search code reads ignore rules in each environment. Host ignore files
outside the mounts can affect only host searches. Both tools can return
sensitive file names. Only `grep` searches file contents. Neither runs
shell code.

The opt-in `event_log` omits conversation history, tool arguments and output,
and replaces answer text, reasoning, error messages and retry reasons with
lengths. It retains tool names and call IDs.

## Conversation data and approvals

Live events expose full tool arguments and output. Returned history can
include system prompts and sensitive results. Limit access to these values
and avoid sending them to logs. Native OpenAI requests send a configured
nonempty key even to local servers. Pass `api_key=""` or clear
`OPENAI_API_KEY` when connecting to a keyless loopback service.

Approval and completion callbacks run in the trusted host process. Validate
the actual arguments and review the permissions of each registered source.
Only `True` from a configured approval callback permits execution. Denial
reasons reach the model. Hooks apply to tool calls, not to module imports,
MCP discovery or model requests. A denied call never starts. Cancelling an
already running tool cannot undo its side effects.

## Host tools

**A host callback can read credentials, modify application state, use the
network and access anything the host user can access.** No `SandboxPolicy`,
worker limits or environment filtering apply. Require a trusted implementation
and dependencies, including any code run during annotation resolution. Keep
credentials out of docstrings, schemas and return values. Validate authorization
inside the callback for every model-supplied argument. Avoid exposing generic
file, network or command execution through a host callback.

Only literal `trusted=True` opts in. Exceptions produce redacted errors for
events and the model. Successful results and any logging or printing by the
callback are outside this protection. The output limit bounds the JSON result
passed back to Rust. It cannot limit memory allocated by the callback.

Timeout and cancellation stop the runtime's wait and request asyncio
cancellation. A running thread cannot be forcibly stopped. An async callback
can delay or suppress cancellation. Such work can overlap later calls even
when scheduled serially, and side effects persist. Use timeouts in the
underlying client, support cooperative cancellation and protect shared state
across runs. Keep async callbacks nonblocking and avoid extensions that hold
the GIL during long operations. Use the sandbox when you need process isolation.

## MCP servers

**MCP servers are unsandboxed by default.** Rust runs the client in the
host process. A stdio command runs as a child with the host user's file,
process and network permissions, including access to the working directory.
A Streamable HTTP server runs under its operator's permissions. Neither
transport applies `SandboxPolicy`, bubblewrap, seccomp or worker resource
limits. Use only trusted servers. Run them under separate OS accounts or
external isolation if you need a stronger boundary.

A stdio command starts directly without a shell. Use an absolute executable
path. It receives a minimal `PATH=/usr/local/bin:/usr/bin:/bin` and explicit
`env` entries, which may override PATH. Avoid credentials in arguments,
URLs and environment variables. The client discards child stderr and
redacts remote error text. Successful content, tool descriptions and schemas
can reach the model. Treat them as untrusted, including instructions in tool
output. HTTP sends arguments to the configured endpoint. Use HTTPS outside
local testing. Redirects are disabled.

Server filters prevent excluded servers from starting. Tool filters restrict
which names can be discovered and called, but a mounted server can perform
arbitrary work when started. Its state can persist across turns and runs
on the same runtime. Use a separate runtime per trust domain.
`parallel_safe_tools` only changes scheduler concurrency; it grants no extra
permissions. It lets the client keep multiple requests in flight on one
server, so opt in only when concurrent calls are safe for that server's state.
A timeout or cancellation discards the shared session and terminates the
direct stdio child once other in-flight calls release it; HTTP cancellation
is best effort. Descendants and remote work can continue and side effects
may already have occurred.

## What the worker can access

The following mounts describe sandboxed Python calls. Sandboxed built-ins
use the smaller set of mounts described under [built-in tools](#built-in-tools).

Supply `DEEPSEEK_API_KEY` or `OPENAI_API_KEY` through the host environment
or pass a secret manager's value to `Runtime(api_key=...)`. The native client
keeps the key in process and sends it to the provider for authentication.
It excludes the key from serialized configuration, `event_log` and the
sandbox worker's environment. Keep keys out of source and diagnostic logs.
Setting `base_url` overrides `DEEPSEEK_BASE_URL` or `OPENAI_BASE_URL`
without clearing the corresponding key. Both overrides apply to every
fallback entry. Verify all destinations before sharing credentials and
use HTTPS outside local testing.

These protections do not hide keys written to files in readable mounts,
passed as arguments or included in tool results. Keep secrets out of the
tool directory even when following the [quickstart](../examples/).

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

Sandbox defaults are 30 seconds wall time, 30 seconds CPU time, 1 GiB address space,
256 MiB file size and 128 open files. The worker lowers soft and hard limits
before importing the tool. Resource limits are per process or file. They do
not provide aggregate quotas by default. Optional `cgroup_v2=True` requires
delegated memory and PID controllers. The launcher configures `memory.max`
and `pids.max` per sandbox and fails if setup fails. These limits do not
apply to host callbacks, host searches or MCP servers. See
[latency measurements](performance.md).

For Python tools, the encoded request is capped at 1 MiB. The response is capped at 4 MiB or
the configured output limit, whichever is smaller. Stderr is capped at
64 KiB. Direct file-descriptor writes can corrupt the protocol. Keep tool
return values JSON-compatible. Rust forwards recognized exception class
names or a generic diagnostic, omitting exception text and stderr.
The private version 1 response must be a single JSON object with the matching
call ID and known fields. Error responses must carry a null value. Empty
successful exits, malformed or oversized replies, and failed exits with
stdout report a tool execution error. A nonzero exit or signal with no
stdout reports a worker startup failure and exit status. Check bubblewrap,
the interpreter and shared libraries first. An abrupt tool crash before
replying can produce the same symptom.

Run `cargo test -p r-runtime-sandbox --lib` on Linux with working bubblewrap,
Python 3 and host procfs. The tests exercise nested grants, links, redaction,
crashes, network isolation and failed probes. Cancellation and timeout tests
wait for a grandchild to start and check that the observed process tree
disappears from host procfs within one second of the scheduler returning.
That is a test deadline on a host with a working reaper. Cleanup can continue
briefly after the call returns, and writes already made persist.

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
