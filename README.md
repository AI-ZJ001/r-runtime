# r-runtime

Rust-owned Agent Runtime with a Python API. The first prototype runs its Agent Loop and model provider in Rust, and executes Python tools in a Linux OS sandbox.

## Development setup

Requires Rust, Python 3.11+, Maturin, and Linux bubblewrap (`bwrap`). The host kernel must permit the user, PID, IPC, and network namespaces used by the sandbox. Docker is not required.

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

## Example

Python tool source must be importable from an explicitly allowed source directory. Sandbox roots must be absolute paths.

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
    return Path(path).read_text(encoding="utf-8")
```

The worker's current directory is the first writable root, or the first read-only root when no writable root is configured. In the example that is the `workspace` directory, so `path="report.txt"` resolves inside that root.

`runtime.stream(prompt)` yields `RuntimeEvent` objects. Python callables must be top-level importable functions. The sandbox mounts only configured tool source, Python runtime roots, and declared data roots. Files are read-only unless included in `write_roots`. Worker network access is disabled.

## Security scope

Rust validates tool names, arguments, schemas, limits, and allowed roots. It builds the bubblewrap command and seccomp filter, starts the Python Worker, and manages cancellation and output bounds. The Linux kernel enforces the namespace and syscall restrictions.

The first release fails when bubblewrap or the required namespaces are unavailable. The sandbox protects Python tool workers, not the Python host or model adapter. It does not use Docker and does not yet provide cgroup CPU or memory quotas.

The sandbox integration test runs a real Python worker inside bubblewrap and verifies that it can read an allowed file while an outside canary remains inaccessible.
