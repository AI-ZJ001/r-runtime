# r-runtime

Write an agent in Python and give it ordinary typed functions as tools.
`Runtime` calls the model, runs the tools it requests and sends their results
back until the model finishes. Rust handles streaming, argument validation,
concurrency, deadlines, cancellation and context limits. Each sandboxed Python
call starts in a fresh Linux process. You don't need Docker or a Rust toolchain
to run the wheel.

## Install on Linux

Use standard GIL-enabled CPython 3.11 or later. In a virtual environment,
install a compatible wheel from your package index when available.

```sh
python -m pip install --only-binary=:all: r-runtime
```

For an unpublished build, download or copy the Linux wheel into an empty
directory and run `python -m pip install ./*.whl` there. The same
`cp311-abi3` wheel works across Python minor versions on a matching CPU
and glibc platform. The Linux workflow targets manylinux_2_28 x86_64.
Local builds can require newer glibc.

**For sandboxed tools**, install bubblewrap separately (on Debian or Ubuntu,
`sudo apt install bubblewrap`). It must support FD mounts and seccomp, and
the kernel must permit user, PID, IPC and network namespaces. Model-only
runs, MCP servers and trusted host callbacks work without bubblewrap.

## Run a tool without an API key

The [two example files](examples/) run with `python examples/quickstart.py`
from a checkout after installation. To try them without a checkout, save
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
Choose a model supporting streamed tool calls. To use your own SDK, pass
a `ModelAdapter` as `model`, as in the local example.

Use `await runtime.run(prompt)` in an existing asyncio loop. For live
updates, iterate over `runtime.stream(prompt)` with `async for`. A model
can recover from tool failures. Inspect `tool_finished` events for
[error codes and diagnostics](docs/architecture.md#consuming-results).

Long runs can make an extra model request to summarize older tool exchanges
when the estimated input exceeds `max_context_tokens` (default 32,768).
The latest exchange stays intact. A failed summary falls back to dropping
older exchanges. See [context limits and costs](docs/architecture.md#context-window).

## Choose where tools run

| Registration | Where it runs | When to use it |
| --- | --- | --- |
| `@tool` or `PythonTool` | Fresh Linux sandbox per invocation | Importable functions with limited access to files and the network |
| `builtin_tools` | Fresh Linux sandbox per invocation | Bash commands and text files without Python tool modules |
| `McpServer` | Unsandboxed local process or remote service | A trusted server with existing tools |
| `HostTool(fn, trusted=True)` | Unsandboxed in your Python process | Reviewed callbacks that need live application state |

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

### Enable sandboxed built-ins

All four tools are off by default. Pass only the names the model needs.
This example grants read access to an existing workspace.

```python
from pathlib import Path
from r_runtime import Runtime, SandboxPolicy

workspace = str(Path("workspace").resolve(strict=True))
runtime = Runtime(
    builtin_tools=("read_file", "list_dir"),
    builtin_sandbox=SandboxPolicy(read_roots=(workspace,)),
)
```

Use absolute paths in calls. Add `write_file` and grant a separate
`write_roots` directory to create or overwrite files. Enabling `bash`
allows arbitrary commands within the same policy, including writes to
any writable mount even when `write_file` is disabled. See the
[arguments and return values](docs/architecture.md#sandboxed-built-ins).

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
