"""Configuration for explicitly trusted MCP servers."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit


def _strings(values: Iterable[str], label: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a collection of strings")
    items = tuple(values)
    if any(
        not isinstance(item, str) or "\0" in item or (not allow_empty and not item.strip())
        for item in items
    ):
        raise ValueError(f"invalid {label}")
    return items


@dataclass(frozen=True)
class McpServer:
    """Mount a trusted, unsandboxed stdio command or Streamable HTTP endpoint.

    Filters and timeout overrides use nonblank, NUL-free names from tools/list.
    Deny takes precedence. ``parallel_safe_tools`` names original tools that the
    scheduler may overlap with adjacent parallel-safe calls; it is empty by
    default. Only explicitly supplied environment variables and a minimal PATH
    are passed to a local server.
    """

    name: str
    command: str | None = field(default=None, repr=False)
    args: tuple[str, ...] = field(default=(), repr=False)
    env: Mapping[str, str] | None = field(default=None, repr=False)
    url: str | None = field(default=None, repr=False)
    allow_tools: tuple[str, ...] | None = None
    deny_tools: tuple[str, ...] = ()
    parallel_safe_tools: tuple[str, ...] = ()
    timeout_ms: int = 30_000
    tool_timeouts_ms: Mapping[str, int] = field(default_factory=dict)
    discovery_timeout_ms: int = 30_000

    def __post_init__(self) -> None:
        if (not isinstance(self.name, str) or "__" in self.name
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,120}", self.name)):
            raise ValueError("invalid MCP server name")
        if (self.command is None) == (self.url is None):
            raise ValueError("provide exactly one MCP command or url")
        if self.url is not None:
            if self.args or self.env:
                raise ValueError("args and env require a command")
            try:
                url = urlsplit(self.url)
                valid = (url.scheme in ("http", "https") and url.hostname
                         and url.username is None and not url.fragment and url.port != 0)
            except (TypeError, ValueError, AttributeError):
                valid = False
            if not valid:
                raise ValueError("expected an HTTP(S) endpoint without credentials or fragment")
        elif not isinstance(self.command, str) or not self.command.strip() or "\0" in self.command:
            raise ValueError("invalid MCP command")
        for key, value in (self.env or {}).items():
            if (not isinstance(key, str) or not key or "=" in key or "\0" in key
                    or not isinstance(value, str) or "\0" in value):
                raise ValueError("invalid MCP env")
        for attr in ("args", "allow_tools", "deny_tools", "parallel_safe_tools"):
            items = getattr(self, attr)
            if items is not None:
                object.__setattr__(self, attr, _strings(items, attr, allow_empty=attr == "args"))
        _strings(self.tool_timeouts_ms, "tool_timeouts_ms")
        for ms in (self.timeout_ms, self.discovery_timeout_ms, *self.tool_timeouts_ms.values()):
            if type(ms) is not int or not 1 <= ms <= 600_000:
                raise ValueError("MCP timeout must be between 1 and 600000 ms")

    def _config(self) -> dict:
        return {
            "name": self.name, "command": self.command, "url": self.url,
            "args": self.args, "env": dict(self.env or {}),
            "allow_tools": self.allow_tools, "deny_tools": self.deny_tools,
            "parallel_safe_tools": self.parallel_safe_tools,
            "timeout_ms": self.timeout_ms, "tool_timeouts_ms": dict(self.tool_timeouts_ms),
            "discovery_timeout_ms": self.discovery_timeout_ms,
        }


def _mounts(servers: Iterable[McpServer], allow: Iterable[str] | None,
            deny: Iterable[str]) -> list[dict]:
    allowed = None if allow is None else set(_strings(allow, "allow_mcp_servers"))
    denied = set(_strings(deny, "deny_mcp_servers"))
    seen = set()
    configs = []
    for server in servers:
        if not isinstance(server, McpServer):
            raise TypeError("mcp_servers must contain McpServer objects")
        if server.name in seen:
            raise ValueError("duplicate MCP server name")
        seen.add(server.name)
        if server.name not in denied and (allowed is None or server.name in allowed):
            configs.append(server._config())
    return configs
