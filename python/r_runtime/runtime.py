import json
import os
import sys
import sysconfig
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Literal, Self

from .events import RunResult, RuntimeEvent
from .errors import ModelError, SandboxError
from ._bridge import HostBridge, PythonModelBridge, ToolHooks
from .tools import HostTool, PythonTool, SandboxPolicy, _ROOT_CONFLICT_ERROR
from .mcp import McpServer, _mounts


def _sandbox(policy: SandboxPolicy) -> dict:
    read_roots = [str(Path(root).resolve(strict=True)) for root in policy.read_roots]
    write_roots = [str(Path(root).resolve(strict=True)) for root in policy.write_roots]
    if set(read_roots) & set(write_roots):
        raise ValueError(_ROOT_CONFLICT_ERROR)
    return {
        **asdict(policy),
        "read_roots": read_roots,
        "write_roots": write_roots,
    }


def _messages_json(messages: Iterable[dict[str, Any]]) -> str:
    if isinstance(messages, (str, bytes)) or not hasattr(messages, "__iter__"):
        raise ValueError("messages must be an iterable of message dicts")
    return json.dumps(list(messages), ensure_ascii=False, allow_nan=False)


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


_NATIVE_PROVIDERS = ("deepseek", "openai", "openai_responses", "anthropic", "gemini")
_DEFAULT_PROVIDER_MODELS = {
    "deepseek": ("DEEPSEEK_MODEL", "deepseek-flash"),
    "openai_responses": ("OPENAI_MODEL", "gpt-4.1-mini"),
    "anthropic": ("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
    "gemini": ("GEMINI_MODEL", "gemini-2.5-flash"),
}


class Runtime:
    """Rust-owned Agent Runtime with a Python API."""

    def __init__(
        self,
        *,
        tools: Iterable[PythonTool | HostTool] = (),
        builtin_tools: Iterable[str] = (),
        builtin_sandbox: SandboxPolicy = SandboxPolicy(),
        builtin_search_mode: Literal["host", "sandbox"] = "host",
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
        base_url: str | None = None,
        api_key: str | None = None,
        system_prompt: str | None = None,
        max_context_tokens: int = 32_768,
        compaction_instructions: str | None = None,
        compaction_format: Literal["json", "text"] = "json",
        compaction_hook: Callable[[dict[str, Any]], Awaitable[str | None]] | None = None,
        max_model_retries: int = 2,
        retry_backoff_ms: int = 100,
        max_turns: int = 50,
        max_tool_calls: int = 128,
        max_concurrency: int = 4,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        if builtin_search_mode not in ("host", "sandbox"):
            raise ValueError("builtin_search_mode must be 'host' or 'sandbox'")
        from . import _native

        for label, value in (("base_url", base_url), ("api_key", api_key)):
            if value is not None:
                if not isinstance(value, str):
                    raise TypeError(f"{label} must be a string or None")
                if "\0" in value:
                    raise ValueError(f"{label} cannot contain NUL")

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
        if model_adapter is not None and (base_url is not None or api_key is not None):
            raise ValueError("base_url and api_key cannot be used with a Python model adapter")
        for name in names:
            if name not in _NATIVE_PROVIDERS:
                raise ValueError(
                    "provider must be deepseek, openai, openai_responses, anthropic, or gemini"
                )
            if model_adapter is not None:
                continue
            env_prefix = "OPENAI" if name == "openai_responses" else name.upper()
            # The native client checks custom URLs before allowing a keyless loopback connection.
            if name in ("openai", "openai_responses", "anthropic", "gemini") and (
                base_url is not None or os.environ.get(f"{env_prefix}_BASE_URL")
            ):
                continue
            key = f"{env_prefix}_API_KEY"
            if not (api_key if api_key is not None else os.environ.get(key)):
                raise ModelError(
                    f"{key} must be set before creating Runtime", code="model_configuration"
                )
        if not isinstance(include_usage, bool):
            raise ValueError("include_usage must be a bool")
        for hook in (before_tool_call, after_tool_call):
            if hook is not None and not callable(hook):
                raise TypeError("tool hooks must be callable")
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be greater than zero")
        if compaction_format not in ("json", "text"):
            raise ValueError("compaction_format must be 'json' or 'text'")
        if compaction_instructions is not None:
            if not isinstance(compaction_instructions, str):
                raise TypeError("compaction_instructions must be a string or None")
            if (
                not compaction_instructions.strip()
                or "\0" in compaction_instructions
                or len(compaction_instructions) > 4096
            ):
                raise ValueError(
                    "compaction_instructions must be 1 to 4096 non-whitespace characters without NUL"
                )
        if compaction_hook is not None and not callable(compaction_hook):
            raise TypeError("compaction_hook must be callable")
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

        default_env, default_model = _DEFAULT_PROVIDER_MODELS.get(
            provider if isinstance(provider, str) else "deepseek",
            ("DEEPSEEK_MODEL", "deepseek-flash"),
        )
        config = {
            "system_prompt": system_prompt,
            "max_context_tokens": max_context_tokens,
            "compaction": {
                "instructions": compaction_instructions,
                "summary_format": compaction_format,
            },
            "max_model_retries": max_model_retries,
            "retry_backoff_ms": retry_backoff_ms,
            "model": (model if isinstance(model, str) else None)
            or os.environ.get(default_env)
            or default_model,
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
            "builtin_search_mode": builtin_search_mode,
            "warm_pool": warm_pool,
            "warm_pool_idle_ms": warm_pool_idle_ms,
            "bash_session_names": session_names,
            "bash_session_idle_ms": bash_session_idle_ms,
            "cgroup_v2": cgroup_v2,
        }
        if before_tool_call is not None or after_tool_call is not None:
            native_options["tool_hooks"] = ToolHooks(before_tool_call, after_tool_call)
        if compaction_hook is not None:
            native_options["compaction_hook"] = compaction_hook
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
            base_url=base_url,
            api_key=api_key,
            **({"mcp_servers_json": json.dumps(mounts)} if mounts else {}),
            include_usage=include_usage,
            **native_options,
            **({"host_tools": hosts} if hosts else {}),
        )

    async def aclose(self) -> None:
        """Close warm workers, persistent bash sessions and MCP connections."""
        await self._native.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()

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
            messages_json=_messages_json(messages),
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
            messages_json=_messages_json(messages),
            system_prompt=system_prompt,
        ):
            yield RuntimeEvent.from_json(raw)
