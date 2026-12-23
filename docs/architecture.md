# How a run works

Install the Linux `cp311-abi3` wheel matching your platform for standard
GIL-enabled CPython 3.11 or later, then configure
[the model and tools](../README.md). The Python package contains the public
facade, a private PyO3 extension and a Python worker module. Rust and Maturin
are build dependencies. Only sandboxed tool execution and explicit sandbox
checks require bubblewrap and [kernel support](security.md).

## From prompt to answer

1. `Runtime` resolves tool directories and Python installation paths and sends
   configuration to the extension. Rust builds a registry and selects a
   model. Each call to `run` or `stream` creates a fresh
   conversation. Set `Runtime(system_prompt="Be concise")` to prepend a
   system message to each user prompt. By default only the user prompt is sent.
   There is no persistent history.
2. Tokio drives the loop. The default DeepSeek provider and the OpenAI
   provider both call Chat Completions in Rust. They decode SSE chunks,
   combine tool fragments by index, and emit text, tool calls and completion
   through `ModelProvider`. A Python `ModelAdapter` instead supplies an async
   iterator on the host event loop. Keep its event loop alive for the run.
3. The scheduler validates each tool name and JSON arguments against the
   current tool catalog. Calls are serial by default. Adjacent `parallel_safe` calls may
   overlap up to `max_concurrency` (default 4). Results return in request
   order. Only opt in when simultaneous calls are safe for shared resources.
4. The first sandboxed call checks bubblewrap and namespace support.
   Concurrent calls share the check. Each call starts a fresh sandbox.
   For Python tools, a versioned JSON request on
   stdin identifies a module function and keyword arguments. The worker
   imports it, awaits an awaitable result if needed and returns one JSON
   frame on stdout. Python prints during invocation go to stderr.
5. The loop sends JSON results, including tool errors, back to the model
   using the tool call ID. A turn without tool calls completes the run.
   Defaults allow 20 model turns and 64 tool calls. Each prompt is limited
   to 1 MiB. Prompts, accumulated answer text and retained tool results
   share a 16 MiB safety limit.

## Registering Python tools

The [offline quickstart](../examples/quickstart.py) uses a Python
`ModelAdapter`. Its `stream(request)` async generator reads a `ModelRequest`
and yields `ModelEvent` objects. A tool call carries a unique ID, the
registered name and a JSON argument string. On the next turn the adapter
reads the tool message's JSON content. End each turn with
`ModelEvent.completed()`. The adapter runs on the host.

`@tool` replaces a function with a `PythonTool`. To keep the function
callable, use `spec = tool(fn)` or `PythonTool.from_function(fn)`.
Inference reads the first docstring line and keyword-callable parameters
annotated with `str`, `int`, `float`, `bool`, `list[T]` or `dict[str, T]`.
Defaults and nullable types make keys optional. Use a Python default
such as `limit: int | None = None` to handle omitted nullable arguments.
The default import root is the function's module directory. For a package
outside the worker installation, pass the absolute directory **above**
the package in `import_roots`.

To register by path without importing tool code in the host, put
`def read_text(path): ...` in `app/tools/my_tools.py`, create a separate
`workspace` directory and supply an explicit schema.

```python
from pathlib import Path
from r_runtime import PythonTool, SandboxPolicy

read_text = PythonTool(
    name="read_text",
    description="Read a UTF-8 text file from the workspace.",
    import_path="my_tools:read_text",
    import_roots=(str(Path("app/tools").resolve()),),
    input_schema={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    },
    sandbox=SandboxPolicy(read_roots=(str(Path("workspace").resolve()),)),
)
```

Pass `tools=[read_text]` to `Runtime`. The first write root, or the first
read root when there are no write roots, becomes the working directory.
Here relative paths start in `workspace`. That directory is only one of
the [worker's readable mounts](security.md#what-the-worker-can-access).
Check file paths inside the tool if users may only access a subset.

## Tool sources

| Registration | Execution boundary | Typical use |
| --- | --- | --- |
| `@tool`, `PythonTool` | Fresh Linux sandbox per call, import by module path | Isolated file or computation tools |
| `builtin_tools` | Fresh Linux sandbox per call with an embedded Rust worker | Bash and file operations |
| `McpServer` | Trusted unsandboxed stdio child or remote HTTP server | Discovery and invocation of existing server tools |
| `HostTool(fn, trusted=True)` | Explicitly trusted unsandboxed callback in the host Python process | Closures, bound methods or existing async services |

The Rust scheduler takes one catalog snapshot per model turn. Names must
be unique across sources. Argument validation, scheduling and result order
apply to the whole batch. Registration selects the execution boundary.
Sandbox errors never cause a fallback to a host callback.

### Sandboxed built-ins

`Runtime(builtin_tools=(), builtin_sandbox=SandboxPolicy())` adds optional
keyword-only parameters. Existing imports, constructors, events and error
categories remain supported. No migration or version bump is required.
The selected names share one policy, use the catalog's JSON Schema validation
and run serially in a batch. Omitted names remain available for other sources.

| Tool | Required string arguments | JSON result |
| --- | --- | --- |
| `bash` | `command` | `exit_code`, `stdout`, `stderr`, `truncated` |
| `read_file` | `path` | `content`, `truncated` |
| `write_file` | `path`, `content` | `bytes_written` |
| `list_dir` | `path` | `entries` (names in filesystem order), `truncated` |

The Rust worker executes `/bin/bash -c` or handles the file operation
directly. File paths must be absolute under resolved grants. Use the
resolved target of any configured symlink. A nonzero command exit is a
normal result. File operation failures produce tool errors. Text output
uses UTF-8 with replacement for invalid bytes. See [limits and permissions](security.md#built-in-tools).

### Host callbacks

Pass `HostTool` alongside `PythonTool` in `Runtime(tools=[...])`. The host
registration accepts `name`, `description` and `input_schema` overrides.
Give a lambda a name and supply an object schema for unannotated callbacks.
Callbacks receive keyword arguments and return JSON-compatible values. The
bridge keeps the callable in memory. Only name, description and input
schema enter the model's tool definition. Resume with the appropriate
callbacks registered again. A checkpoint contains no callable or closure state.

PyO3 binds each host source to the calling asyncio loop and context for
`run`, `resume` or `stream`, including parallel scheduler tasks. Async
callbacks run on that loop. Synchronous functions use `asyncio.to_thread`
with the caller's context variables. The bridge awaits awaitable results.
Rust releases the GIL while waiting. By default calls are serial within a
batch. Set `parallel_safe=True` only for concurrency-safe callbacks.

`timeout_ms` defaults to 30000 (range 1–600000). `output_limit_bytes`
defaults to 4 MiB (range 1 byte–16 MiB) and counts the compact UTF-8 JSON
value, including string quotes. The overall conversation limit still applies.
Invalid or oversized results and callback exceptions produce a redacted
`tool_error`. Scheduler deadlines produce `tool_timeout` and callback
cancellation produces `tool_cancelled`.

When the scheduler drops a pending call, the bridge asks the loop to
cancel the task. Running threads and cancellation-resistant coroutines
continue to occupy a host concurrency slot until they exit. Slots are shared
across runs of a runtime and bounded by `max_concurrency`. A new call can
time out waiting for a slot. See [host tool security](security.md#host-tools).

## MCP tool discovery

`Runtime(mcp_servers=[...])` mounts one Rust tool source per trusted
`McpServer` alongside the sandboxed Python source. Mounts connect lazily
on first discovery. The tools-only client requests MCP `2025-11-25` and
accepts that revision, `2025-06-18`, `2025-03-26` and `2024-11-05`.
It uses newline-delimited JSON-RPC over stdio or Streamable HTTP with JSON
or SSE replies, negotiated protocol and session headers, and an optional
GET stream for tool-list notifications. Legacy HTTP+SSE is unsupported.
Messages and each server's combined listing are limited to 4 MiB, with
at most 128 pages and 4096 visible tools. Use self-contained input schemas.
The validator does not fetch external files or URLs.

Before each model turn Rust merges and sorts the sources, freezes routing,
schemas and timeouts, and charges tool definitions to the context budget.
Retries and the entire resulting batch use this snapshot. A received
`notifications/tools/list_changed` invalidates cached discovery for the
next snapshot. Resuming a pending checkpoint validates it against the
current runtime's catalog. No external server state is checkpointed.

Server names must match `[A-Za-z0-9_-]{1,120}` and exclude `__`. Each
tool becomes `mcp__<server>__<tool>`, replacing characters outside
`[A-Za-z0-9_-]` in the tool component with underscores. Empty, control
character and overlong names are rejected. Combined names must fit 128
bytes. Duplicate names, including conflicts with Python tools, fail
discovery before sending a request to the model.

MCP calls run serially. `timeout_ms` applies to each call, with overrides
by original tool name in `tool_timeouts_ms`. `discovery_timeout_ms` covers
connection, initialization and all pages per server. Both default to 30000 ms
and accept 1–600000 ms. Discovery errors fail the run. Successful tool
results include MCP `content` and optional `structuredContent` and `isError`.
Protocol, transport and server-reported call errors become `tool_error`.
Timeouts become `tool_timeout`. Interrupted sessions reconnect at the next
discovery. The runtime never replays a failed call. See [security](security.md#mcp-servers)
before enabling either transport.

## Context window

`Runtime(max_context_tokens=32_768)` sets a soft input budget. Choose a
value that leaves room for the response (`max_tokens`) in your model's
window. The estimate uses one token per four characters plus message
overhead and includes tool definitions, arguments and results. Actual
token counts depend on the model and language.

The loop keeps the original system and user prompts and at least the newest
complete assistant turn with all its tool results, even when those alone
exceed the budget. When older exchanges need trimming, it reserves space
for a summary and makes at most one extra request to the configured model.
This can add latency and cost. Python adapters receive the request too.

The request contains a fixed system instruction, the original user prompt
and the older exchanges, including any previous summary. It has no tools.
The estimated input and requested output together must fit
`max_context_tokens`. Output is capped at 512 tokens, one quarter of the
context budget or `max_tokens`, whichever is smallest. Rust also bounds
streamed text using the character estimate and waits up to 30 seconds.
The request bypasses turn retries and cannot trigger another summary.

Rust accepts only a JSON object with four nonempty strings named `goal`,
`tool_results`, `decisions` and `pending`. It saves the summary in one
assistant message after the original user prompt, including in checkpoints.
Summary text never enters the returned answer, turn count or tool count.
The turn duration includes summarization. Reported usage covers the main
request only. If the summary request cannot fit, fails, times out or
produces invalid or oversized output, the original sliding window drops
the oldest complete exchanges until the estimate fits.

If the provider reports a context limit before its first event, the loop
retries once with only those retained prompts and the newest exchange.
The retry uses the same turn and never re-executes previous tool calls.
If that request fails or the stream has already produced events, the
error reaches the caller.

## Consuming results

`await runtime.run(prompt)` drains events and returns a `RunResult` with
`run_id`, accumulated `text`, `turns` and `tool_calls`. A failed native run
raises Python's built-in `RuntimeError`. A tool failure may still yield a
successful run if the model recovers.

`async for event in runtime.stream(prompt)` consumes a bounded 32-event
channel. Check `event.type` and `event.data`. The sequence begins with
`run_started`, followed by `model_started`, `text_delta`, `tool_started` and
`tool_finished` as applicable. Check for `run_completed` or `run_failed`.
A stalled consumer can delay the run. Dropping the native iterator signals
cancellation. Applications should handle errors explicitly before releasing it.

`model_finished` carries the turn number, end-to-end `duration_ms`, and
`usage` when the provider reports token counts. `tool_finished` carries
end-to-end `duration_ms` for that call. Existing event fields are unchanged.

For failed calls, `tool_finished` also carries `event.data["error"]`.
The same object reaches the model in the tool result. Its `type` remains
`tool_timeout` or `tool_error` for existing adapters. Use `message` for
diagnostics and `code` to distinguish outcomes.

| Code | What to check |
| --- | --- |
| `worker_failed_to_start` | Check bubblewrap, namespace permissions, the Python interpreter and shared libraries. A crash before replying can look like a launch failure. |
| `tool_error` | Check the schema, import roots, dependencies and tool implementation. |
| `tool_timeout` | Reduce the requested work or review the source's timeout setting. |
| `tool_cancelled` | Check whether the run was cancelled before retrying side effects. |

Call `await runtime.check_sandbox()` to preflight bubblewrap and namespaces.
It raises `SandboxError` on failure. Each runtime caches the completed
check, including failures. Recreate it after changing the environment.
Individual mounts, seccomp setup and Python startup are checked at execution.

To write Rust tracing spans to stderr, set `R_RUNTIME_TRACE=1` before creating
the runtime. The default filter is `info`. Set `RUST_LOG` to override it, for
example `RUST_LOG=debug` to include bubblewrap spawn and round-trip timings.
The subscriber is initialized once and silently leaves an existing embedder
subscriber in place. Text, prompts, tool arguments and results are not span
fields. Event timings and token usage are available whether tracing is enabled
or not.

## Resuming a stopped run

When `await runtime.run(prompt)` or `await runtime.resume(checkpoint)` hits a
turn or tool limit, the built-in `RuntimeError` carries a JSON string in
`checkpoint`. The caller decides whether to save it and when to resume.

```python
try:
    result = await Runtime(tools=tools, max_turns=5).run(prompt)
except RuntimeError as exc:
    checkpoint = getattr(exc, "checkpoint", None)
    if checkpoint is None:
        raise
    result = await Runtime(tools=tools, max_turns=10, max_tool_calls=128).resume(checkpoint)
```

A resume gets a new run ID and uses the saved prompts, retained messages,
accumulated answer text and cumulative counters. Raise the exhausted limit
and supply the same tools. A batch blocked by the tool limit runs before
the next model request. Treat checkpoints as sensitive, trusted input since
they contain tool results and may request tool execution. Resuming the same
checkpoint twice can repeat side effects.

In Rust, `RuntimeError::checkpoint()` also covers cancellation via the run's
cancellation token. Partial model turns are discarded. A batch already
started records terminal tool results, including cancellation errors, before
stopping. Dropping a Python stream or cancelling an asyncio task gives no
checkpoint. The runtime never writes checkpoints to storage.

## Model retry policy

Transient model transport failures and HTTP 408, 425, 429, and 5xx responses
retry before streamed output begins. Configure the number of retries after the
initial attempt with Runtime(max_model_retries=2) and the initial delay with
Runtime(retry_backoff_ms=100). Delays grow exponentially and are cancellable.
Authentication, configuration, protocol, and context-window errors fail fast.
Failures after visible stream output are not replayed, which prevents duplicate
text. Each retry emits model_retrying with its turn, attempt, maximum attempts,
and a redacted reason.

Tool timeouts are never retried automatically. They are returned to the model
as a tool_timeout error result so it can adjust or choose another tool.

## Ordered provider fallback

Pass a nonempty list of native `(provider, model)` pairs in priority order.
Set each provider's API key in the environment and omit the separate `model`
argument. A single provider string and Python adapters still work as before.

```python
runtime = Runtime(provider=[("deepseek", "deepseek-flash"), ("openai", "gpt-4o-mini")])
```

`FallbackModelProvider` starts each turn at the first entry. A retryable error
opening the request or polling its first item sends the same conversation,
including retained tool results, to the next provider using its own model.
Each switch emits `provider_failed_over` with `turn`, `from_provider`,
`to_provider` and a redacted `reason`. After the first model event the choice
is final for that turn. If the list is exhausted, the last error reaches the
retry policy. Each retry starts the list again. Set `max_model_retries=0`
for a single pass through the list.

## Public Python API

The frozen public surface is `r_runtime.__all__`.

| Area | Exports |
| --- | --- |
| Running | `Runtime`, `RunResult`, `RuntimeEvent` |
| Adapters | `ModelAdapter`, `ModelRequest`, `ModelEvent` |
| Tools | `tool`, `PythonTool`, `SandboxPolicy`, `McpServer`, `HostTool` |
| Errors | `RRuntimeError`, `ModelError`, `SandboxError`, `ToolError`, `ToolRegistrationError` |

The error classes are exported. Validation and native failures can also raise
built-in `ValueError` and `RuntimeError`. Modules beginning with an underscore
and the worker wire format are private.

Any addition, rename or removal requires a compatibility review covering
existing imports, constructor calls, event and exception handling, versioning,
and migration or deprecation guidance. Record the decision in the change and
update the export test and this table together.

Compatibility review (D2, P1.1) approved the additive `tool` function and
optional root inference in `PythonTool.from_function`. Existing imports,
constructors, explicit roots, events and exceptions remain supported.
No version bump, deprecation or migration is required. A decorated name
holds a `PythonTool`. Use `tool(fn)` to keep the original binding callable.

Compatibility review (D2, P2.3) adds `McpServer` and optional keyword-only
`Runtime` arguments `mcp_servers`, `allow_mcp_servers` and `deny_mcp_servers`.
All existing imports, constructor calls, events and error categories remain
supported. No version bump, migration or deprecation is required.

Compatibility review (D2/D8, P3.1–P3.2) adds `HostTool` to the exports and
accepted `tools` entries. Existing imports, constructors, events and errors
remain supported without a version bump, migration or deprecation. To opt in
for a reviewed callback, wrap the original callable with `trusted=True`.
Leave isolated functions registered with `@tool` or `PythonTool`.

## Build and test on Linux

From a checkout, install stable Rust with rustfmt and Clippy, Python 3.11+
and [sandbox prerequisites](../README.md#install-on-linux). Tests use local
models and MCP fixtures. No provider credentials are needed.

```sh
cargo fmt --all -- --check
cargo clippy --locked --workspace
cargo test --locked --workspace
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install 'maturin>=1.9,<2'
maturin develop --locked
python -m unittest discover -s tests/python -v
python -m unittest discover -s tests/integration -v
maturin build --locked --release -i python3.11 --out dist
```

The [Linux workflow](../.github/workflows/linux.yml) builds one
`cp311-abi3` manylinux_2_28 x86_64 wheel using CPython 3.11. Hosted jobs
exercise local model adapters on 3.11 and 3.14. Use trusted, disposable
Linux x64 runners with working namespaces, procfs and bubblewrap supporting
`--bind-fd`, `--ro-bind-fd` and seccomp for both self-hosted jobs.

- `r-runtime-sandbox` needs Rust, rustfmt, Clippy and Python 3.11+ on PATH
  for workspace tests, Python unit tests and the [release benchmark](performance.md).
- `r-runtime-wheel` needs uv and CPython 3.11 and 3.14 available to it,
  with no checkout or Rust on PATH. The job installs the wheel offline in
  fresh environments, verifies package locations, checks the quickstart
  output and runs the integration suite. For extra layout coverage, set
  `CONDA_PYTHON` and `PYENV_PYTHON` to absolute paths of independent
  CPython 3.12 installations with venv and pip. Use a shared pyenv build.
