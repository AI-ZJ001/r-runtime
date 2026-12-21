# r-runtime

Write tools in Python. Rust runs the agent loop, calls the model and schedules tools.
Use the Linux sandbox for importable Python functions.

See [architecture and public API](docs/architecture.md), [sandbox guarantees](docs/security.md)
and [latency measurement](docs/performance.md). Install a compatible wheel with
`python -m pip install ./path/to/package.whl`. Install Linux bubblewrap
separately to run sandboxed tools. Runs using only the model, MCP or HostTool work without it.

| Choose | Where the call runs | When to use it |
| --- | --- | --- |
| `@tool` or `PythonTool` | Fresh Linux sandbox with bubblewrap, seccomp and resource limits | Importable Python functions with narrow file and network grants |
| `McpServer` | Trusted unsandboxed local process or remote service | An existing server whose tools you want to mount |
| `HostTool(fn, trusted=True)` | Unsandboxed in your host Python process | A trusted closure, bound method or async callback that needs live application state |

Existing registrations require no changes. A sandbox import or startup failure
never falls back to the host. Keep sandboxed functions importable and fix their
roots or environment if needed.

## Define a Python tool

Install the wheel and set `DEEPSEEK_API_KEY` in your environment. Save this
function in `my_tools.py` in a dedicated directory. The worker can read
the entire directory. Keep secrets elsewhere.

```python
from r_runtime import tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b
```

Run `python app.py` from the same directory with this separate `app.py`.

```python
import asyncio
from my_tools import add
from r_runtime import Runtime

result = asyncio.run(Runtime(tools=[add]).run("Use add to sum 19 and 23."))
print(result.text)
```

`@tool` also accepts async functions and options such as
`@tool(name="sum_values", parallel_safe=True)`. Use importable module-level
functions outside `__main__`. For a local package, set `import_roots` to a
tuple containing the absolute directory **above** the package if it is
outside the worker's Python installation. Import only trusted modules.
Registration and annotation resolution run on the host.

## Call a trusted host function

**HostTool runs with your full Python process permissions.** It can read host
credentials. Review the function and its dependencies before opting in.
For example, this closure can consult an in-memory application lookup table.

```python
import asyncio
from r_runtime import HostTool, Runtime

def make_lookup(labels):
    def lookup(code: str) -> str:
        """Look up a public product label by code."""
        return labels.get(code, "unknown")
    return HostTool(lookup, trusted=True, timeout_ms=2000, output_limit_bytes=1024)

runtime = Runtime(tools=[make_lookup({"A1": "Desk lamp"})])
print(asyncio.run(runtime.run("Use lookup to find the label for A1.")).text)
```

Wrap the original callable, leaving off `@tool` for this registration.
Only the literal `trusted=True` enables host execution. Inference uses the
function name, first docstring line and the same parameter annotations as
`@tool`. Override `name=`, `description=` or `input_schema=` when needed.
Give lambdas a name and supply an object schema for unannotated callbacks.
Callbacks receive keyword arguments and return JSON-compatible values.

Async callbacks run on your asyncio loop. Keep them nonblocking. Synchronous
callbacks run in threads. A timeout stops waiting and cannot kill a running
thread or undo side effects. See [host tool security](docs/security.md#host-tools).

## Mount MCP tools

**MCP servers run outside the Python sandbox.** Only mount trusted commands
and endpoints. A local server runs with your host account's permissions.
See [the MCP security boundary](docs/security.md#mcp-servers).

For example, with a trusted server executable installed at the path below,
you can combine its `search.docs` tool with the Python tool above.

```python
import asyncio
from my_tools import add
from r_runtime import McpServer, Runtime

docs = McpServer(
    "docs",
    command="/opt/bin/docs-server",
    args=("--stdio",),
    allow_tools=("search.docs",),
    timeout_ms=10_000,
)
runtime = Runtime(tools=[add], mcp_servers=[docs])
print(asyncio.run(runtime.run("Use the docs search to find the installation guide.")).text)
```

For Streamable HTTP use `McpServer("docs", url="https://example.org/mcp")`.
The model sees `mcp__docs__search_docs`. Specify original names in
`allow_tools`, `deny_tools` and `tool_timeouts_ms={"search.docs": 5000}`.
At runtime construction, `allow_mcp_servers` and `deny_mcp_servers` filter
servers by name before any connection or process launch. Both levels use
exact matches, with deny taking precedence. Omitting an allow list allows
all, and an empty allow list allows none. See [discovery and call behavior](docs/architecture.md#mcp-tool-discovery).

## Development setup

Building requires Rust, Python 3.11+ and Maturin. For sandbox tests install
Linux bubblewrap (`bwrap`) on a host that permits user, PID, IPC and network
namespaces. Docker is not required.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install maturin
maturin develop
```

Set the DeepSeek key in the environment before constructing a runtime.

```bash
export DEEPSEEK_API_KEY="..."
```

The provider reads `DEEPSEEK_BASE_URL` and `DEEPSEEK_MODEL` when set. Defaults are `https://api.deepseek.com` and `deepseek-flash`. The key is never part of Runtime configuration or worker environment.

To use the native OpenAI Chat Completions provider, set `OPENAI_API_KEY` and
pass `Runtime(provider="openai", model="your-model-name", tools=[...])`.
`OPENAI_BASE_URL` defaults to `https://api.openai.com/v1`. Use a model supporting
streamed Chat Completions and the options you supply. Both native providers
handle tool calls in Rust. Pass a Python adapter as `model` with the default
provider setting to use your own client.

## Example

Sandboxed Python tool source must be importable from an explicitly allowed source directory. Sandbox roots must be absolute paths.

```python
from pathlib import Path

from r_runtime import PythonTool, Runtime, SandboxPolicy

tool_source = Path("./app/tools").resolve()
workspace = Path("./workspace").resolve()

runtime = Runtime(
    tools=[
        PythonTool(
            name="read_text",
            import_path="my_tools:read_text",
            import_roots=(str(tool_source),),
            description="Read a UTF-8 text file from the workspace.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            sandbox=SandboxPolicy(read_roots=(str(workspace),)),
            parallel_safe=True,
        ),
    ]
)

result = await runtime.run("Summarize report.txt")
print(result.text)
```

```python
# app/tools/my_tools.py
from pathlib import Path

def read_text(path: str) -> str:
    """Read a UTF-8 text file from the workspace."""
    return Path(path).read_text(encoding="utf-8")
```

The explicit constructor above gives you full control over the schema. For
the same registration with less boilerplate, put `app/tools` on the host's
Python import path and use this in place of the `PythonTool(...)` definition.
Only import trusted modules this way. Importing the function and resolving
its annotations run on the host, outside the worker sandbox.

```python
from my_tools import read_text

tool = PythonTool.from_function(
    read_text,
    import_roots=(str(tool_source),),
    sandbox=SandboxPolicy(read_roots=(str(workspace),)),
    parallel_safe=True,
)
runtime = Runtime(tools=[tool])
```

The helper uses the first docstring line as the description and skips
parameter descriptions. Annotate keyword-callable parameters with `str`,
`int`, `float`, `bool`, `list[T]` or `dict[str, T]`. Defaults make keys
optional. `Optional[T]` and `T | None` also allow JSON `null` and make a key
optional in the schema. Give such parameters a Python default (for example,
`limit: int | None = None`) so the function can be called when a key is omitted.

The worker's current directory is the first writable root, or the first read-only root when no writable root is configured. In the example that is the `workspace` directory, so `path="report.txt"` resolves inside that root.

`runtime.stream(prompt)` yields `RuntimeEvent` objects. The worker can read system libraries, whole Python prefixes, tool source and declared data roots. Use `write_roots` for persistent outputs.

Each sandboxed tool defaults to `network="deny"`. To grant one tool network access,
pass `sandbox=SandboxPolicy(network="allow")` to that `PythonTool`. This shares
the runtime's network namespace, including loopback and internal services.
There is no destination filter. Only grant access to tools you trust with
the data they can read. See [network permissions](docs/security.md#network-permissions).

## Concurrent tool calls

`PythonTool` and `HostTool` default to `parallel_safe=False`. The example opts in because
it assumes the input files stay unchanged during the batch. Set
`parallel_safe=True` only when calls can safely overlap, including repeated
calls to the same tool. Keep tools serial if they share output files, read
another call's output, or depend on execution order. Empty `write_roots`
alone cannot guarantee stable inputs.

Within a batch, adjacent opted-in calls may overlap. The runtime limits
concurrency to four calls by default (`Runtime(max_concurrency=4)`).
A serial call waits for earlier
calls to finish and blocks later calls until it returns. Results reach the
model in request order. Separate runs can still overlap.

## Security scope

Rust validates tool names, arguments, schemas, limits, and allowed roots. It builds the bubblewrap command and seccomp filter, starts the Python Worker, and manages cancellation and output bounds. The Linux kernel enforces the namespace and syscall restrictions.

The first sandboxed call checks bubblewrap and namespace support and fails
closed if either is unavailable. Use `await runtime.check_sandbox()` to
preflight that check and catch `SandboxError` before a run. The result is
cached per runtime. See [tool failure codes](docs/architecture.md#consuming-results)
for stream diagnostics. Isolation covers Python tool workers only. The host
and model adapter retain their privileges. There are no cgroup quotas.

The sandbox integration test runs a real Python worker inside bubblewrap and verifies that it can read an allowed file while an outside canary remains inaccessible.

## Wheel and Linux CI

Build locally with `maturin build --locked --release`. PyO3 uses CPython's
stable ABI starting at 3.11. One `cp311-abi3` wheel covers standard
GIL-enabled CPython 3.11+ on a compatible Linux platform. Linux CI builds
on manylinux_2_28 x86_64, checks the wheel tag and constructs a runtime
from the same artifact on CPython 3.11 and 3.14.

Provision two disposable, trusted self-hosted Linux x64 runners for the workflow.
Both need bubblewrap with `--bind-fd`, `--ro-bind-fd`, seccomp and working user,
PID, IPC and network namespaces. Missing capabilities fail the job.

- `r-runtime-sandbox` needs stable Rust and Python 3.11+ on PATH.
- `r-runtime-wheel` starts without a checkout or Rust. Set `CONDA_PYTHON` and
  `PYENV_PYTHON` to absolute paths to independent conda and pyenv CPython 3.12
  installations with venv and pip support. Use a shared build for pyenv.
  The job installs the artifact offline into fresh environments and runs
  a local model → sandboxed tool → model round trip without API keys.

Run `python -m unittest discover -s tests/integration -v` with the extension
installed to exercise a temporary standalone interpreter locally.
