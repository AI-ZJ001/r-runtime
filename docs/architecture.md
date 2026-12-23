# How a run works

Install the Linux `cp311-abi3` wheel matching your platform for standard
GIL-enabled CPython 3.11 or later, then configure
[the model and tools](../README.md). The Python package contains the public
facade, a private PyO3 extension and a Python worker module. Rust and Maturin
are build dependencies. Only sandboxed tool execution and explicit sandbox
checks require bubblewrap and [kernel support](security.md).

## From prompt to answer

1. `Runtime` resolves Python installation paths only when registering
   sandboxed Python tools. Rust validates the interpreter at Python tool
   execution. A run starts with the supplied history, if any, and the new
   user prompt. The application owns the history between runs.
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
   Concurrent calls share the check. Only named Bash sessions reuse a running sandbox.
   For Python tools, a versioned JSON request on
   stdin identifies a module function and keyword arguments. The worker
   imports it, awaits an awaitable result if needed and returns one JSON
   frame on stdout. Python prints during invocation go to stderr.
5. The loop sends JSON results, including tool errors, back to the model
   using the tool call ID. A turn without tool calls completes the run.
   Defaults allow 50 model turns and 128 tool calls. Each prompt is limited
   to 1 MiB. Prompts, accumulated answer text and retained tool results
   share a 16 MiB safety limit.

## Continuing a conversation

`run(prompt, *, messages=(), system_prompt=None)` and `stream` accept the
same keywords. Use `result.messages` or `event.data["messages"]` from
`run_completed` directly. Each completed turn contains a user message,
any assistant tool batches with matching tool results, and a final assistant
answer. A plain history can start with
`[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]`.
For tool history keep the framework's message format unchanged. Malformed
or incomplete histories raise `ValueError`. To finish a stopped run use
`resume` with a trusted checkpoint.

The optional first system message is replaced by this call's `system_prompt`.
Omitting it or passing `None` selects the runtime default. With no default,
the old system message is removed. The original list and runtime configuration
are unchanged, including during concurrent calls. Passing history starts
new turn, tool and token counters. Resuming retains those counters.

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
annotated with `str`, `int`, `float`, `bool`, `list[T]`, `dict[str, T]`,
`Literal[...]`, `Enum`, `dataclass`, or optional Pydantic v2 `BaseModel`
(detected without requiring Pydantic as a dependency). Incoming JSON
arguments are coerced back into matching `Enum`, `dataclass`, and Pydantic
instances inside the sandbox worker and `HostTool`.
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
| `builtin_tools` | Sandboxed Bash and file operations, host or sandbox searches | Bash, files and search |
| `McpServer` | Trusted unsandboxed stdio child or remote HTTP server | Discovery and invocation of existing server tools |
| `HostTool(fn, trusted=True)` | Explicitly trusted unsandboxed callback in the host Python process | Closures, bound methods or existing async services |

The Rust scheduler takes one catalog snapshot per model turn. Names must
be unique across sources. Argument validation, scheduling and result order
apply to the whole batch. Registration selects the execution boundary.
Sandbox errors never cause a fallback to a host callback.

### Tool approval and completion hooks

Both hooks are optional async Python callbacks on the caller's event loop.
They apply to all registered sources, including MCP tools by their visible
names and pending calls on resume. Unknown tools and invalid arguments
produce tool errors before either hook runs.

```python
async def approve(call):
    if call["name"] == "read_file":
        return True
    return "Only reading is approved"

async def finished(call):
    if call["error"] is None:
        print(call["name"], call["duration_ms"])

runtime = Runtime(
    builtin_tools=("read_file", "write_file"),
    builtin_sandbox=policy,
    before_tool_call=approve,
    after_tool_call=finished,
)
```

The approval dictionary contains `tool_call_id`, `name` and decoded
`arguments`. Changes to the dictionary cannot alter the execution request.
Only literal `True` approves. Return `False` or a nonempty reason string to
deny. An exception or invalid response also denies the call. The model
receives the reason, so keep sensitive information out of it. Approval
precedes the execution slot and `timeout_ms` timer.

After sending `tool_finished`, the scheduler awaits `after_tool_call` with
the same fields plus `output`, `error` and `duration_ms`, including for
denials. A failed callback leaves the tool result unchanged. Parallel
tools can have overlapping hooks. Cancelling a task or closing the stream
interrupts pending hooks. Cleanup callbacks are therefore best effort.
See the [interactive example](../examples/interactive.py).

### Built-in tools

Select names with `builtin_tools` and grant access with `builtin_sandbox`.
The selected names share one policy and use the catalog's JSON Schema validation.
Adjacent `read_file`, `list_dir`, `grep` and `glob` calls can overlap up to
`max_concurrency`. Bash and mutations separate parallel groups. Omitted names
remain available for other sources.

| Tool | Arguments | JSON result |
| --- | --- | --- |
| `bash` | `command`, optional `cwd`, optional `session` | `exit_code`, `stdout`, `stderr`, `truncated` |
| `read_file` | `path`, optional `offset` (1-based), `limit` (lines) | `content` (numbered lines), `start_line`, `end_line`, `total_lines`, `truncated` |
| `write_file` | `path`, `content` | `bytes_written` |
| `edit_file` | `path`, `old_string`, `new_string`, optional `replace_all` | `replacements` |
| `apply_patch` | `changes`: array of write/edit/delete changes | `applied` (`path`, `action`) |
| `list_dir` | `path` | `entries` (names in filesystem order), `truncated` |
| `grep` | `pattern`, optional `path`, `glob`, `case_insensitive` | `matches` (`path`, `line`, `text`), `truncated` |
| `glob` | `pattern`, optional `path` | `paths`, `truncated` |

Use absolute paths under granted roots. The default working directory is
the first write root, otherwise the first read root, otherwise `/tmp`.
A one-shot `bash` call runs `/bin/bash -c`. A nonzero exit is a normal result.

- `read_file` numbers lines starting at 1 and rejects NUL bytes or invalid
  UTF-8. A byte limit can cut a line short. In that case `total_lines`
  counts the lines scanned before the cut.
- `edit_file` accepts files up to 16 MiB. The old text must match once
  unless `replace_all` is true. Writes use a temporary file and rename.
- `apply_patch` accepts a `changes` list. Each entry needs an absolute
  `path` and one of `content`, `old_string` with `new_string`, or
  `delete: true`. It validates every change and stages all replacement
  files before touching targets, then applies operations in input order.
  Edit matches are computed from the original files. Use distinct paths.
  A failure during the final rename/unlink sequence can leave earlier
  changes in place.
- `Runtime(builtin_search_mode="host")` runs `grep` and `glob` in the host
  Rust process by default. Set `builtin_search_mode="sandbox"` to run both
  in the Linux sandbox with `builtin_sandbox` limits and mounts. Other values
  raise `ValueError` during construction. The model cannot change the mode.
  Specify `path` to choose a root when several are granted. Both searches
  respect ignore rules visible to the process, skip symlinks and return
  at most 1,000 matches. `grep` skips files larger than 8 MiB, files with
  NUL bytes and invalid UTF-8. It returns up to 500 characters per matching
  line. `glob` matches file paths without reading file contents.
  In either mode a missing path, a symlink in the requested path, an
  out-of-grant path or a malformed regex or glob yields an `invalid argument`
  tool error. The model can retry with a valid path or pattern.

#### Worker lifetime and logging

By default each sandboxed invocation starts a fresh worker. With
`warm_pool=N`, the executor replenishes up to N unused workers for the
same worker type, policy and paths after a call. Each serves one request.
The next pool lookup discards entries older than `warm_pool_idle_ms`
(default 30 seconds). An idle runtime can hold workers until another
lookup or until the runtime is released.

`bash_sessions=("work",)` permits `bash` calls with `session="work"` to
share one shell across runs of the same runtime. Calls in that session
serialize. The directory, variables and environment persist. Use
`await runtime.close_bash_session("work")` to discard one session. The default
`bash_session_idle_ms` is 300,000. On command timeout the worker attempts
to stop the shell's descendants. If the shell responds, the result has
exit code 124 and `truncated=True`. A failed session can lose its state.

Call `await runtime.aclose()` or use `async with Runtime(...) as runtime:`
to explicitly close and reap warm pool workers, persistent bash sessions
and MCP stdio/HTTP connections. `aclose()` is idempotent.

`cgroup_v2=True` requires a delegated cgroup. Each sandbox uses
`memory_limit_bytes` for `memory.max` and 256 for `pids.max`.
See [sandbox limits](security.md#limits-and-failure-behavior).

`event_log="/path/events.jsonl"` enables best-effort JSONL logging. For
streams the log records events as the caller consumes them. Text, error
messages and retry reasons become character counts. History, tool arguments
and output are omitted. Live events still contain sensitive data.

For local debugging, capture full events separately in a private directory.
This leaves `event_log` redaction intact. Use nonsensitive inputs, keep the
capture out of source control and delete it after debugging.

```python
import json
import os

async def capture(runtime, prompt, path):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        async for event in runtime.stream(prompt):
            record = {"type": event.type, **event.data}
            print(json.dumps(record, ensure_ascii=False), file=output, flush=True)
```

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

MCP calls are serialized by the scheduler unless the server's
`parallel_safe_tools` lists the original tool name. Those opt-in calls may
overlap with adjacent parallel-safe calls, and the client multiplexes
multiple in-flight requests per server by JSON-RPC request ID. Keep the
default for servers or tools with shared side effects. `timeout_ms` applies
to each call, with overrides by original tool name in `tool_timeouts_ms`.
Names in `allow_tools`, `deny_tools`, `parallel_safe_tools`,
`tool_timeouts_ms` keys, `allow_mcp_servers` and `deny_mcp_servers` must be
nonblank strings without NUL. Command `args` may include empty strings.
`discovery_timeout_ms` covers connection, initialization and all pages per
server. Both default to 30000 ms and accept 1–600000 ms. Discovery errors
fail the run. Successful tool results include MCP `content` and optional
`structuredContent` and `isError`. Protocol, transport and server-reported
call errors become `tool_error`. Timeouts become `tool_timeout`. A timeout,
cancellation or protocol/transport failure discards that session; other
in-flight calls may still finish, and the next discovery reconnects. The
runtime never replays a failed call. See [security](security.md#mcp-servers)
before enabling either transport.

## Context window

`Runtime(max_context_tokens=32_768)` sets a soft input budget. Choose a
value that leaves room for the response (`max_tokens`) in your model's
window. The estimate uses one token per four ASCII characters or one
non-ASCII character plus message
overhead and includes tool definitions, arguments and results. Actual
token counts depend on the model and language.

The loop keeps the active system and user prompts and the newest complete
tool batch, even when those alone exceed the budget. It compacts whole
prior user turns first, then older tool batches within the current turn
if needed. Each step may make one extra summary request to the configured model.
This can add latency and cost. Python adapters receive the request too.

The request contains a fixed system instruction, the original user prompt
and the older exchanges, including any previous summary. It has no tools.
The estimated input and requested output together must fit
`max_context_tokens`. Output is capped at 512 tokens, one quarter of the
context budget or `max_tokens`, whichever is smallest. Rust also bounds
streamed text using the character estimate and waits up to 30 seconds.
The request bypasses turn retries and cannot trigger another summary.

Rust accepts only a JSON object with four nonempty strings named `goal`,
`tool_results`, `decisions` and `pending` by default. You can customize
compaction on `Runtime` with `compaction_instructions` (up to 4,096 chars),
`compaction_format="json" | "text"`, and an async `compaction_hook(request)`
returning a summary string or `None` to fall back to truncation. Hook and
custom summaries remain wrapped as untrusted data and emit `context_compacted`
events with `method` (`"summary"`, `"hook"`, or `"truncate"`) and
`fallback_reason` (`"summary_skipped"`, `"summary_failed"`, `"summary_oversized"`,
`"hook_skipped"`, `"hook_failed"`, or `"hook_oversized"`). It saves the summary in one
assistant message after the original user prompt, including in checkpoints.
Summary text never enters the returned answer, turn count or tool count.
The turn duration includes summarization. The `model_finished` usage covers
the main request. The run total also includes reported summary usage.
If the summary request cannot fit, fails, times out or
produces invalid or oversized output, the original sliding window drops
the oldest complete exchanges until the estimate fits.

Each compaction emits `context_compacted` with `turn`, `method` (`summary`
or `truncate`), `before_tokens`, `after_tokens` and an optional
`fallback_reason`. Successful summaries have no fallback reason. Truncation
reports one of three strings.

- `summary_skipped` means no summary request was sent. The window already
  held a single summary or there was no room for the request and its output.
- `summary_failed` means a request failed, timed out or returned an invalid
  response, including a tool call or a truncated completion.
- `summary_oversized` means the output exceeded the summary limit or the
  retained history plus the summary exceeded the token or byte budget.

The following `model_started` event reports `estimated_input_tokens` for the
request, including tool definitions. These numbers use the estimate above
and never include message text.

If the provider reports a context limit before its first event, the loop
retries once with only those retained prompts and the newest exchange.
The retry uses the same turn and never re-executes previous tool calls.
If that request fails or the stream has already produced events, the
error reaches the caller.

## Consuming results

`await runtime.run(prompt)` drains events and returns a `RunResult` with
`run_id`, accumulated `text`, `turns`, `tool_calls`, `messages` and `usage`.
The `run_completed` event includes the same text, retained messages and usage.
Usage sums reported `prompt_tokens`, `completion_tokens` and `total_tokens`
and is `None` if no counts were reported. A failed native run raises a typed
`RRuntimeError` that also subclasses Python's built-in `RuntimeError`:
`BudgetExceededError` for turn and tool-call limits, `RunCancelledError` for
cancellation, `ModelError` for provider failures and `ToolError` for scheduler
or tool-source failures. Every raised error carries `.code`. Budget and
cancellation errors carry `.checkpoint`, and `ModelError` exposes
`.status_code` for HTTP failures (`None` otherwise). A tool failure may still
yield a successful run if the model recovers.

`async for event in runtime.stream(prompt)` consumes a bounded 32-event
channel. Check `event.type` and `event.data`. The sequence begins with
`run_started`, followed by `context_compacted` when history was compacted,
then `model_started`, `text_delta`, `tool_started` and `tool_finished` as
applicable. Check for `run_completed` or `run_failed`; `run_failed` carries
the same `code` string as the typed exception. A stalled consumer can delay
the run. Dropping the native iterator signals cancellation. Applications
should handle errors explicitly before releasing it.

`model_finished` carries the turn number, end-to-end `duration_ms`, and
`usage` when the provider reports token counts. `tool_started` includes
decoded `arguments` (possibly null for invalid calls). `tool_finished` carries
execution `duration_ms` and decoded `output` (null on failure). It arrives
as each call finishes. Match events by `tool_call_id`. Only the history
given to the model waits for the batch and preserves request order.

For failed calls, `tool_finished` also carries `event.data["error"]`.
The same object reaches the model in the tool result. Its `type` remains
`tool_timeout` or `tool_error` for existing adapters. Use `message` for
diagnostics and `code` to distinguish outcomes.

| Code | What to check |
| --- | --- |
| `worker_failed_to_start` | Check bubblewrap, namespace permissions, the Python interpreter and shared libraries. A crash before replying can look like a launch failure. |
| `tool_error` | Check the schema, import roots, dependencies and tool implementation. |
| `tool_denied` | Check the approval decision or callback. The tool did not execute. |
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

## Native provider settings

`Runtime` resolves `base_url` and `api_key` independently at construction.
Omitted or `None` options use `DEEPSEEK_BASE_URL` and `DEEPSEEK_API_KEY`,
or `OPENAI_BASE_URL` and `OPENAI_API_KEY`. An explicit model takes precedence
over `DEEPSEEK_MODEL`. Overrides leave the environment unchanged. Python
adapters manage their own connections and reject either override.

Pass an HTTP(S) base URL without credentials, query or fragment. The client
appends `/chat/completions`. Missing required credentials and invalid URLs
raise `ModelError` with `.code == "model_configuration"` and
`.status_code is None` before a run starts. The key stays in the host
process for authentication, outside serialized runtime settings and
`event_log`. Keep secrets out of source, prompts and debug captures.

## Local OpenAI-compatible servers

Set `OPENAI_BASE_URL=http://127.0.0.1:18080/v1` and use
`Runtime(provider="openai", model="your-model", include_usage=True)`.
For `localhost`, `127.0.0.1` and `[::1]`, the client bypasses proxies and
disables redirects. Unset or empty `OPENAI_API_KEY` omits authorization
on these endpoints. Passing `api_key=""` overrides even a nonempty
environment key. Other OpenAI hosts require a key.

`include_usage` defaults to false. Enabling it adds
`stream_options.include_usage` to native requests. Received SSE
`reasoning_content` becomes `reasoning_delta` with `data["text"]`, separate
from answers and saved history. Adapters can yield
`ModelEvent.reasoning_delta(text)`. The native DeepSeek provider keeps
its existing disabled thinking mode.

## Ordered provider fallback

Pass a nonempty list of native `(provider, model)` pairs in priority order.
Omit the separate `model` argument. Each `base_url` or `api_key` override
applies to every entry. Use provider-specific environment variables for
settings that differ across providers.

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
| Sessions | `SessionStore`, `StoredSession`, `InMemorySessionStore`, `JsonFileSessionStore`, `SQLiteSessionStore` |
| Adapters | `ModelAdapter`, `ModelRequest`, `ModelEvent` |
| Tools | `tool`, `PythonTool`, `SandboxPolicy`, `McpServer`, `HostTool` |
| Errors | `RRuntimeError`, `ModelError`, `SandboxError`, `ToolError`, `ToolRegistrationError`, `BudgetExceededError`, `RunCancelledError` |

The error classes are exported and subclass built-in `RuntimeError`. Native
run failures raise the matching exported class with a structured `code`
attribute; model configuration errors during construction raise `ModelError`
with `code="model_configuration"`. Validation errors still raise built-in
`ValueError`. Modules beginning with an underscore and the worker wire format
are private.

Any addition, rename or removal requires a compatibility review covering
existing imports, constructor calls, event and exception handling, versioning,
and migration or deprecation guidance. Record the decision in the change and
update the export test and this table together.

`builtin_search_mode` is an optional keyword on `Runtime`. Existing imports,
constructor calls, result shapes and events stay compatible. Host searches
remain the default. No migration or new export is required.

`Runtime.aclose()` and async context manager support (`__aenter__`/`__aexit__`)
are additive methods on `Runtime`. Existing imports, constructor calls and
`r_runtime.__all__` remain unchanged.

Conversation history, usage and hooks keep the existing imports and
four-argument `RunResult` construction. New options are keyword-only.
Event consumers should allow extra fields and event types and correlate
tool completions by ID. Use `max_concurrency=1` to serialize reads.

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

On Linux, the sandbox build script uses Cargo to build a stripped search
worker from `crates/search` with the workspace lockfile in a separate target
directory. The extension embeds it alongside the smaller Bash and file
worker. Installed wheels need no companion executable.

The [Linux workflow](../.github/workflows/linux.yml) targets one
`cp311-abi3` manylinux_2_28 x86_64 wheel using CPython 3.11. Hosted jobs
exercise local model adapters on 3.11 and 3.14. Use trusted, disposable
Linux x64 runners with working namespaces, procfs and bubblewrap supporting
`--bind-fd`, `--ro-bind-fd`, `--ro-bind-data`, `--perms` and `--seccomp`.

- `r-runtime-sandbox` needs Rust, rustfmt, Clippy and Python 3.11+ on PATH
  for workspace tests, Python unit tests and the [release benchmark](performance.md).
- `r-runtime-wheel` needs uv and CPython 3.11 and 3.14 available to it,
  with no checkout or Rust on PATH. The job installs the wheel offline in
  fresh environments, verifies package locations, checks the quickstart
  output and runs the integration suite. For extra layout coverage, set
  `CONDA_PYTHON` and `PYENV_PYTHON` to absolute paths of independent
  CPython 3.12 installations with venv and pip. Use a shared pyenv build.
