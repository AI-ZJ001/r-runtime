import json
import os
import builtins
import sys
import sysconfig
from dataclasses import asdict
from pathlib import Path
from typing import AsyncIterator, Iterable

from .events import RunResult, RuntimeEvent
from .errors import SandboxError
from ._bridge import HostBridge, PythonModelBridge
from .tools import HostTool, PythonTool, SandboxPolicy
from .mcp import McpServer, _mounts


def _sandbox(policy: SandboxPolicy) -> dict:
    return {
        **asdict(policy),
        "read_roots": [str(Path(root).resolve(strict=True)) for root in policy.read_roots],
        "write_roots": [str(Path(root).resolve(strict=True)) for root in policy.write_roots],
    }


class Runtime:
    """Rust-owned Agent Runtime with a Python API."""

    def __init__(
        self,
        *,
        tools: Iterable[PythonTool | HostTool] = (),
        builtin_tools: Iterable[str] = (),
        builtin_sandbox: SandboxPolicy = SandboxPolicy(),
        mcp_servers: Iterable[McpServer] = (),
        allow_mcp_servers: Iterable[str] | None = None,
        deny_mcp_servers: Iterable[str] = (),
        model: str | object | None = None,
        provider: str | list[tuple[str, str]] = "deepseek",
        system_prompt: str | None = None,
        max_context_tokens: int = 32_768,
        max_model_retries: int = 2,
        retry_backoff_ms: int = 100,
        max_turns: int = 20,
        max_tool_calls: int = 64,
        max_concurrency: int = 4,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        from . import _native

        if isinstance(provider, list):
            if model is not None:
                raise ValueError("specify model names only in the provider list")
            if not provider or any(
                not isinstance(entry, tuple) or len(entry) != 2
                or not isinstance(entry[1], str) or not entry[1].strip()
                for entry in provider
            ):
                raise ValueError("provider must be a nonempty list of (provider, model) pairs")
            model = provider[0][1]
            names = [name for name, _ in provider]
        else:
            names = [provider]
            if provider == "openai" and (not isinstance(model, str) or not model.strip()):
                raise ValueError("provider='openai' requires a model name")
        model_adapter = None if model is None or isinstance(model, str) else PythonModelBridge(model)
        for name in names:
            if name not in ("deepseek", "openai"):
                raise ValueError("provider must be deepseek or openai")
            key = f"{name.upper()}_API_KEY"
            if model_adapter is None and not os.environ.get(key):
                raise builtins.RuntimeError(f"{key} must be set before creating Runtime")
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be greater than zero")
        if not 0 <= max_model_retries <= 10:
            raise ValueError("max_model_retries must be between 0 and 10")
        if not 0 <= retry_backoff_ms <= 60_000:
            raise ValueError("retry_backoff_ms must be between 0 and 60000")
        if not 1 <= max_turns <= 1000:
            raise ValueError("max_turns must be between 1 and 1000")
        if not 1 <= max_tool_calls <= 10_000:
            raise ValueError("max_tool_calls must be between 1 and 10000")
        if not 1 <= max_concurrency <= 1024:
            raise ValueError("max_concurrency must be between 1 and 1024")

        config = {
            "system_prompt": system_prompt,
            "max_context_tokens": max_context_tokens,
            "max_model_retries": max_model_retries,
            "retry_backoff_ms": retry_backoff_ms,
            "model": (model if isinstance(model, str) else None)
            or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
            "max_turns": max_turns,
            "max_tool_calls": max_tool_calls,
            "max_concurrency": max_concurrency,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        sandboxed = []
        hosts = []
        for tool in tools:
            if isinstance(tool, HostTool):
                hosts.append(HostBridge(tool))
            elif isinstance(tool, PythonTool):
                sandboxed.append(tool)
            else:
                raise TypeError("tools must contain PythonTool or explicitly trusted HostTool objects")
        tool_specs = [
            {
                "name": tool.name,
                "import_path": tool.import_path,
                "import_roots": [str(Path(root).resolve(strict=True)) for root in tool.import_roots],
                "description": tool.description,
                "input_schema": tool.input_schema,
                "sandbox": _sandbox(tool.sandbox),
                "parallel_safe": tool.parallel_safe,
            }
            for tool in sandboxed
        ]
        paths = sysconfig.get_paths()
        python_roots = {
            str(Path(value).resolve())
            for key, value in paths.items()
            if key in {"stdlib", "platstdlib", "purelib", "platlib"} and Path(value).is_dir()
        }
        # The interpreter's own shared libraries (e.g. libpython3.so) can live outside
        # the sysconfig dirs above for non-system installs (uv, pyenv, conda, ...).
        # Binding the whole install root(s) covers them regardless of install layout.
        for prefix in (sys.base_prefix, sys.prefix):
            resolved = Path(prefix).resolve()
            if resolved.is_dir():
                python_roots.add(str(resolved))
        package_root = str(Path(__file__).resolve().parent.parent)
        python_roots.add(package_root)
        mounts = _mounts(mcp_servers, allow_mcp_servers, deny_mcp_servers)
        builtins_config = {}
        if names := list(builtin_tools):
            builtins_config = {
                "builtin_tools": names,
                "builtin_sandbox_json": json.dumps(_sandbox(builtin_sandbox)),
            }
        self._native = _native.NativeRuntime(
            json.dumps(config),
            json.dumps(tool_specs),
            str(Path(sys.executable).resolve()),
            json.dumps(sorted(python_roots)),
            model_adapter,
            provider,
            **({"mcp_servers_json": json.dumps(mounts)} if mounts else {}),
            **builtins_config,
            **({"host_tools": hosts} if hosts else {}),
        )

    async def check_sandbox(self) -> None:
        """Probe bubblewrap and namespaces once. Raise SandboxError on failure."""
        try:
            await self._native.check_sandbox()
        except RuntimeError as exc:
            raise SandboxError(str(exc)) from exc

    async def run(self, prompt: str) -> RunResult:
        """Run a prompt. Budget errors carry a JSON string in RuntimeError.checkpoint."""
        raw = await self._native.run(prompt)
        return RunResult(**json.loads(raw))

    async def resume(self, checkpoint: str) -> RunResult:
        """Continue a trusted checkpoint using this runtime's cumulative limits."""
        raw = await self._native.run(resume_from=checkpoint)
        return RunResult(**json.loads(raw))

    async def stream(self, prompt: str) -> AsyncIterator[RuntimeEvent]:
        async for raw in self._native.stream(prompt):
            yield RuntimeEvent.from_json(raw)
