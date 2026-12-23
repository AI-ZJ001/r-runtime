# r-runtime

[中文架构与能力概览](docs/overview.zh-CN.md) · [API guide](docs/architecture.md) · [Security](docs/security.md) · [License (MIT)](LICENSE)

> **Status (`0.1.0`)**: Early release. Sandboxed execution is currently implemented and verified **on Linux only** (using `bubblewrap`, namespaces and seccomp). macOS currently provides SBPL profile generation only (not wired to `sandbox-exec`), and Windows is a fail-closed stub (`UnsupportedPlatform`). Model-only runs, MCP servers, host searches and trusted host callbacks work without `bubblewrap`. For strongly isolated multi-tenant execution of untrusted code, prefer a VM or container boundary.

Write an agent in Python and give it ordinary typed functions as tools.
`Runtime` calls the model, runs the tools it requests and sends their results
back until the model finishes. Rust handles streaming, argument validation,
concurrency, deadlines, cancellation and context limits. Each sandboxed Python
call starts in a fresh Linux process. You don't need Docker or a Rust toolchain
to run the wheel.

## Install on Linux

Use standard GIL-enabled CPython 3.11 or later. To build from a checkout
with Rust installed, run the following in a virtual environment.

```sh
python -m pip install 'maturin>=1.9,<2'
maturin develop --locked
```

If you have a prebuilt Linux wheel, install it from a directory containing
only that wheel with `python -m pip install ./*.whl`. The same
`cp311-abi3` wheel works across Python minor versions on a matching CPU
and glibc platform. The Linux workflow targets manylinux_2_28 x86_64.
Local builds can require newer glibc.

**For sandboxed tools**, install bubblewrap separately (on Debian or Ubuntu,
`sudo apt install bubblewrap`). The runtime checks for `--bind-fd`,
`--ro-bind-fd`, `--ro-bind-data`, `--perms` and `--seccomp`. The kernel must
permit user, PID, IPC and network namespaces. Model-only runs, MCP servers,
host searches and trusted host callbacks work without bubblewrap.

## Run a tool without an API key

The [offline example](examples/quickstart.py) runs with `python examples/quickstart.py`
from a checkout after installation. To try it without a checkout, save
both files below in a dedicated directory. Keep secrets elsewhere because
the worker can read the entire tool directory.

**`my_tools.py`** defines a tool the worker can import.

```python
from r_runtime import tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b
```

**`quickstart.py`** uses a local model that requests one addition and
returns the actual tool result. No external service is involved.

```python
"""Run with python examples/quickstart.py on Linux with bubblewrap."""

import asyncio

from my_tools import add
from r_runtime import ModelEvent, ModelRequest, Runtime


class LocalModel:
    """A scripted ModelAdapter that asks for one tool, then echoes its result."""

    async def stream(self, request: ModelRequest):
        last = request.messages[-1]
        if last["role"] == "user":
            yield ModelEvent.tool_call("sum", "add", '{"a":19,"b":23}')
        else:
            yield ModelEvent.text_delta(last["content"])
        yield ModelEvent.completed()


if __name__ == "__main__":
    runtime = Runtime(model=LocalModel(), tools=[add])
    result = asyncio.run(runtime.run("Add 19 and 23."))
    print(result.text)
```

Run `python quickstart.py` from that directory. You should see **`42`**.
The model is scripted. The worker, sandbox and tool call are real.

Keep `@tool` functions at module scope outside `__main__`. The decorator
uses the name, first docstring line and parameter annotations to build a
`PythonTool`. Sync and async functions can return JSON-compatible values.
Your application imports the module and resolves annotations on the host,
so only import trusted code. See [registration and file access](docs/architecture.md#registering-python-tools)
for explicit schemas, packages and data directories.

## Use a model service

Have your shell or secret manager supply `DEEPSEEK_API_KEY` before creating
`Runtime`. Leave the key out of Python code and tool directories. Save this
as `app.py` next to `my_tools.py` and run `python app.py`.

```python
import asyncio

from my_tools import add
from r_runtime import Runtime

runtime = Runtime(tools=[add])
result = asyncio.run(runtime.run("Use add to sum 19 and 23."))
print(result.text)
```

The native DeepSeek client reads `DEEPSEEK_BASE_URL` and `DEEPSEEK_MODEL`
(defaults `https://api.deepseek.com` and `deepseek-flash`). For OpenAI Chat
Completions, set `OPENAI_API_KEY` and pass `provider="openai", model="your-model-name"`
to `Runtime`. `OPENAI_BASE_URL` defaults to `https://api.openai.com/v1`.
Native clients are also available for OpenAI Responses API
(`provider="openai_responses"`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`,
`OPENAI_MODEL` default `gpt-4.1-mini`), Anthropic Messages (`provider="anthropic"`,
`ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` default `https://api.anthropic.com`,
`ANTHROPIC_MODEL` default `claude-sonnet-4-5`) and Gemini GenerateContent SSE
(`provider="gemini"`, `GEMINI_API_KEY`, `GEMINI_BASE_URL` default
`https://generativelanguage.googleapis.com`, `GEMINI_MODEL` default `gemini-2.5-flash`).
Choose a model supporting streamed tool calls. To use your own SDK, pass
a `ModelAdapter` as `model`, as in the local example.

For native providers, `Runtime(base_url=..., api_key=...)` overrides the
corresponding environment settings for that instance. Each option defaults
to `None`, which keeps the environment setting. Overrides apply to **every**
entry in a fallback list. Python adapters reject these options. Retrieve keys
from a secret manager and keep them out of source and logs. The native client
keeps credentials in process for authentication and excludes them from
`event_log`. A missing required key or invalid endpoint raises
`ModelError` with `code="model_configuration"` and `status_code=None`.

Use `await runtime.run(prompt)` in an existing asyncio loop. For live
updates, iterate over `runtime.stream(prompt)` with `async for`. A model
can recover from tool failures. Inspect `tool_finished` events for
[error codes and diagnostics](docs/architecture.md#consuming-results).

Long runs can make extra model requests to summarize earlier conversation turns or tool exchanges
when the estimated input exceeds `max_context_tokens` (default 32,768).
The latest exchange stays intact. A failed summary falls back to dropping
older exchanges. See [context limits and costs](docs/architecture.md#context-window).

## Continue a conversation

Inside an async function, pass the completed history into the next call. Each call has independent
budgets. A new system prompt replaces the one at the start of the history.

```python
first = await runtime.run("Remember the name Pine.")
async for event in runtime.stream(
    "What was the name?", messages=first.messages, system_prompt="Answer briefly."
):
    if event.type == "run_completed":
        history = event.data["messages"]
        print(event.data["text"], event.data["usage"])
    elif event.type == "run_failed":
        raise RuntimeError(f"{event.data['code']}: {event.data['message']}")
```

`RunResult` and `run_completed` return the retained history after compaction
and the sum of reported token counts for this run. Usage is `None` if the
provider reported no counts. Keep the history private.

## Connect to a local model

The [interactive example](examples/interactive.py) connects to a local
OpenAI-compatible server, asks for approval before writing in a temporary
directory and displays tool arguments and outputs as they arrive.
Use a server that supports streamed tool calls and `stream_options.include_usage`.

```sh
OPENAI_API_KEY='' OPENAI_BASE_URL=http://127.0.0.1:18080/v1 \
  LOCAL_MODEL=your-model-name python examples/interactive.py
```

For OpenAI endpoints on `127.0.0.1`, `localhost` or `[::1]`, the native client
bypasses proxies and accepts an empty or missing key. A configured key is
still sent. To suppress an inherited key for one runtime, use
`Runtime(provider="openai", model="local", base_url="http://127.0.0.1:18080/v1", api_key="")`.
Set `include_usage=True` to request token counts. A server's
`reasoning_content` appears in separate `reasoning_delta` events.

## Choose where tools run

| Registration | Where it runs | When to use it |
| --- | --- | --- |
| `@tool` or `PythonTool` | Fresh Linux sandbox per invocation | Importable functions with limited access to files and the network |
| `builtin_tools` | Linux sandbox for Bash and file operations, host or sandbox for search | Bash, files and search without Python tool modules |
| `McpServer` | Unsandboxed local process or remote service | A trusted server with existing tools |
| `HostTool(fn, trusted=True)` | Unsandboxed in your Python process | Reviewed callbacks that need live application state |

The asynchronous [tool hooks](docs/architecture.md#tool-approval-and-completion-hooks)
cover all four sources. When configured, `before_tool_call(call)` must
return `True` to approve. A reason string or `False` rejects the call with
`tool_denied`. Waiting for approval does not use the tool timeout.

### Sandboxed Python

By default a worker gets private scratch space, no persistent writable
directories, no network access and a 30-second deadline. It can read
system libraries, Python installations and tool source. Grant additional
directories with absolute paths in `SandboxPolicy(read_roots=..., write_roots=...)`.
Setting `network="allow"` shares the host network, including loopback.
Read the [security boundaries](docs/security.md) before expanding access.

The first sandboxed call checks bubblewrap and namespaces. To check early,
use `await runtime.check_sandbox()` and catch `SandboxError`. Recreate the
runtime after fixing a failed check. **Startup and import errors never
switch execution to the host.**

Calls in a batch are serial by default. Use `@tool(parallel_safe=True)`
for independent calls that can safely overlap. Rust runs adjacent opted-in
calls concurrently (default `max_concurrency=4`) and returns results in
request order. A serial call separates parallel groups. Separate runs can
still overlap.

### Enable built-in tools

Built-ins are off by default. Enable only the tools the model needs.
This example grants read access to an existing workspace.

```python
from pathlib import Path
from r_runtime import Runtime, SandboxPolicy

workspace = str(Path("workspace").resolve(strict=True))
runtime = Runtime(
    builtin_tools=("read_file", "list_dir", "grep", "glob"),
    builtin_search_mode="sandbox",
    builtin_sandbox=SandboxPolicy(read_roots=(workspace,)),
)
```

Use absolute paths. Grant `write_roots` for `write_file`, `edit_file` and
`apply_patch` (`write_roots` already grants read access, so do not repeat the
same path in `read_roots`). `apply_patch` validates and stages every replacement before
committing them, but earlier changes can still persist if a later rename or
delete fails. Enabling `bash` allows commands to write to any writable mount
even when file tools are disabled.

`read_file`, `list_dir`, `grep` and `glob` can run concurrently. By default,
`builtin_search_mode="host"` runs both searches in the host Rust process.
Set `builtin_search_mode="sandbox"` as above to run them in bubblewrap with
the same policy as file tools. Sandbox failures return tool errors without
retrying on the host. Both modes search under granted roots. `grep` reads
text files and `glob` matches paths, including names of binary files.

See [built-in arguments and return values](docs/architecture.md#built-in-tools)
for pagination, one-shot worker prewarming, named Bash sessions, optional
cgroup v2 limits, redacted event logs and explicit cleanup via
`async with Runtime(...) as runtime:` / `await runtime.aclose()`.

### Mount an MCP server

**MCP servers run outside the sandbox.** A local command has your account's
permissions. Review the server before mounting it. For example, if you have
a trusted stdio server at the path below, expose just its search tool
alongside `add` in `app.py`.

```python
from r_runtime import McpServer

docs = McpServer(
    "docs",
    command="/opt/bin/docs-server",
    args=("--stdio",),
    allow_tools=("search.docs",),
    timeout_ms=10_000,
)
runtime = Runtime(tools=[add], mcp_servers=[docs])
```

For Streamable HTTP use `McpServer("docs", url="https://example.org/mcp")`.
The model sees `mcp__docs__search_docs`. Use original names in `allow_tools`,
`deny_tools` and `tool_timeouts_ms`. Filter servers before connection with
`allow_mcp_servers` and `deny_mcp_servers` on `Runtime`. Deny takes precedence.
An omitted allow list permits all names and an empty one permits none.
See [MCP discovery](docs/architecture.md#mcp-tool-discovery).

### Call a trusted host function

**HostTool can read credentials and change anything your application can.**
Only wrap reviewed functions and dependencies. For a closure that needs
in-memory data, pass the original callable without `@tool`.

```python
from r_runtime import HostTool, Runtime

def make_lookup(labels):
    def lookup(code: str) -> str:
        """Look up a public product label by code."""
        return labels.get(code, "unknown")
    return HostTool(lookup, trusted=True, timeout_ms=2000, output_limit_bytes=1024)

runtime = Runtime(tools=[make_lookup({"A1": "Desk lamp"})])
```

Only literal `trusted=True` enables host execution. Async callbacks run on
your event loop and synchronous callbacks run in threads. A timeout cannot
kill a running thread or undo side effects. See [host tool security](docs/security.md#host-tools).

## Further reading

- [Public API, streaming, retries and checkpoints](docs/architecture.md)
- [Sandbox permissions, limits and threat model](docs/security.md)
- [Linux startup and tool latency measurements](docs/performance.md)
- [Build, test and verify the Linux wheel](docs/architecture.md#build-and-test-on-linux)
