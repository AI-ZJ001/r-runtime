import json
import os
import builtins
import sys
import sysconfig
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator, Iterable

from .events import RunResult, RuntimeEvent
from .errors import SandboxError
from ._bridge import HostBridge, PythonModelBridge, ToolHooks
from .tools import HostTool, PythonTool, SandboxPolicy
from .mcp import McpServer, _mounts


def _sandbox(policy: SandboxPolicy) -> dict:
    return {
        **asdict(policy),
        "read_roots": [str(Path(root).resolve(strict=True)) for root in policy.read_roots],
        "write_roots": [str(Path(root).resolve(strict=True)) for root in policy.write_roots],
    }


def _python_roots() -> list[str]:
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
    return sorted(python_roots)


class Runtime:
    """Rust-owned Agent Runtime with a Python API."""

    def __init__(
        self,
        *,
        tools: Iterable[PythonTool | HostTool] = (),
        builtin_tools: Iterable[str] = (),
        builtin_sandbox: SandboxPolicy = SandboxPolicy(),
        warm_pool: int = 0,
        warm_pool_idle_ms: int = 30_000,
        bash_sessions: Iterable[str] = (),
        bash_session_idle_ms: int = 300_000,
        cgroup_v2: bool = False,
        event_log: str | None = None,
        before_tool_call: Callable[[dict[str, Any]], Awaitable[bool | str]] | None = None,
        after_tool_call: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        include_usage: bool = False,
        mcp_servers: Iterable[McpServer] = (),
        allow_mcp_servers: Iterable[str] | None = None,
        deny_mcp_servers: Iterable[str] = (),
        model: str | object | None = None,
        provider: str | list[tuple[str, str]] = "deepseek",
        system_prompt: str | None = None,
        max_context_tokens: int = 32_768,
        max_model_retries: int = 2,
        retry_backoff_ms: int = 100,
        max_turns: int = 50,
        max_tool_calls: int = 128,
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
            # The native client checks custom URLs before allowing a keyless loopback connection.
            if name == "openai" and os.environ.get("OPENAI_BASE_URL"):
                continue
            key = f"{name.upper()}_API_KEY"
            if model_adapter is None and not os.environ.get(key):
                raise builtins.RuntimeError(f"{key} must be set before creating Runtime")
        if not isinstance(include_usage, bool):
            raise ValueError("include_usage must be a bool")
        for hook in (before_tool_call, after_tool_call):
            if hook is not None and not callable(hook):
                raise TypeError("tool hooks must be callable")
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
        if not 0 <= warm_pool <= 64:
            raise ValueError("warm_pool must be between 0 and 64")
        if not 1 <= warm_pool_idle_ms <= 3_600_000:
            raise ValueError("warm_pool_idle_ms must be between 1 and 3600000")
        if isinstance(bash_sessions, (str, bytes)) or not hasattr(bash_sessions, "__iter__"):
            raise ValueError("bash_sessions must be an iterable of session names")
        session_names = list(bash_sessions)
        for session_name in session_names:
            if (
                not isinstance(session_name, str)
                or not 1 <= len(session_name) <= 64
                or any(not (c.isalnum() or c in "_-") or not c.isascii() for c in session_name)
            ):
                raise ValueError("session names must match [A-Za-z0-9_-]{1,64}")
        if len(set(session_names)) != len(session_names):
            raise ValueError("bash session names must be unique")
        if not isinstance(cgroup_v2, bool):
            raise ValueError("cgroup_v2 must be a bool")
        if event_log is not None and (not isinstance(event_log, str) or not event_log):
            raise ValueError("event_log must be a non-empty path or None")
        if not 1 <= bash_session_idle_ms <= 24 * 3_600_000:
            raise ValueError("bash_session_idle_ms must be between 1 and 86400000")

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
        mounts = _mounts(mcp_servers, allow_mcp_servers, deny_mcp_servers)
        native_options: dict[str, Any] = {
            "warm_pool": warm_pool,
            "warm_pool_idle_ms": warm_pool_idle_ms,
            "bash_session_names": session_names,
            "bash_session_idle_ms": bash_session_idle_ms,
            "cgroup_v2": cgroup_v2,
        }
        if before_tool_call is not None or after_tool_call is not None:
            native_options["tool_hooks"] = ToolHooks(before_tool_call, after_tool_call)
        if event_log is not None:
            native_options["event_log"] = event_log
        if names := list(builtin_tools):
            native_options.update({
                "builtin_tools": names,
                "builtin_sandbox_json": json.dumps(_sandbox(builtin_sandbox)),
            })
        self._native = _native.NativeRuntime(
            json.dumps(config),
            json.dumps(tool_specs),
            str(Path(sys.executable).resolve()) if sandboxed else "",
            json.dumps(_python_roots()) if sandboxed else "[]",
            model_adapter,
            provider,
            **({"mcp_servers_json": json.dumps(mounts)} if mounts else {}),
            include_usage=include_usage,
            **native_options,
            **({"host_tools": hosts} if hosts else {}),
        )

    async def close_bash_session(self, name: str) -> bool:
        """Close a named persistent bash session, if open."""
        return await self._native.close_bash_session(name)

    async def check_sandbox(self) -> None:
        """Probe bubblewrap and namespaces once. Raise SandboxError on failure."""
        try:
            await self._native.check_sandbox()
        except RuntimeError as exc:
            raise SandboxError(str(exc)) from exc

    async def run(
        self,
        prompt: str,
        *,
        messages: Iterable[dict[str, Any]] = (),
        system_prompt: str | None = None,
    ) -> RunResult:
        """Continue completed messages with a new prompt. Budget errors carry a checkpoint."""
        raw = await self._native.run(
            prompt,
            messages_json=json.dumps(list(messages), ensure_ascii=False, allow_nan=False),
            system_prompt=system_prompt,
        )
        return RunResult(**json.loads(raw))

    async def resume(self, checkpoint: str) -> RunResult:
        """Continue a trusted checkpoint using this runtime's cumulative limits."""
        raw = await self._native.run(resume_from=checkpoint)
        return RunResult(**json.loads(raw))

    async def stream(
        self,
        prompt: str,
        *,
        messages: Iterable[dict[str, Any]] = (),
        system_prompt: str | None = None,
    ) -> AsyncIterator[RuntimeEvent]:
        """Stream one run. The run_completed event carries messages and usage."""
        async for raw in self._native.stream(
            prompt,
            messages_json=json.dumps(list(messages), ensure_ascii=False, allow_nan=False),
            system_prompt=system_prompt,
        ):
            yield RuntimeEvent.from_json(raw)
