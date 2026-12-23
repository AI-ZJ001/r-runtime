"""One-shot entry point for a sandboxed Python tool call."""

import asyncio
import contextlib
import importlib
import json
import resource
import sys
from typing import Any

from .tools import _DecoratedTool, _coerce_arguments, _to_json_value

MAX_REQUEST_BYTES = 1024 * 1024
MAX_RESULT_BYTES = 4 * 1024 * 1024


def _response(call_id: str, *, value: Any = None, error: str | None = None) -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "tool_call_id": call_id,
        "ok": error is None,
        "value": value,
        "error": error,
    }


def _load_tool(import_path: str) -> Any:
    module_name, separator, attribute_path = import_path.partition(":")
    if not separator or not module_name or not attribute_path:
        raise ValueError("invalid tool import path")
    value: Any = importlib.import_module(module_name)
    for attribute in attribute_path.split("."):
        value = getattr(value, attribute)
    if isinstance(value, _DecoratedTool):
        value = value.__wrapped__
    if not callable(value):
        raise TypeError("registered tool is not callable")
    return value


def _set_limit(kind: int, requested: int) -> None:
    _, hard = resource.getrlimit(kind)
    requested_limit = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
    resource.setrlimit(kind, (requested_limit, requested_limit))


def _apply_limits(request: dict[str, Any]) -> None:
    limits = (
        ("cpu_time_seconds", 1, 3600, resource.RLIMIT_CPU),
        ("memory_limit_bytes", 64 * 1024 * 1024, 64 * 1024**3, resource.RLIMIT_AS),
        ("file_size_limit_bytes", 1, 16 * 1024**3, resource.RLIMIT_FSIZE),
        ("open_file_limit", 16, 4096, resource.RLIMIT_NOFILE),
    )
    for name, lower, upper, kind in limits:
        value = request.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or not lower <= value <= upper:
            raise ValueError("invalid resource limit")
        _set_limit(kind, value)


async def _invoke(request: dict[str, Any]) -> dict[str, Any]:
    call_id = request.get("tool_call_id")
    if request.get("protocol_version") != 1 or not isinstance(call_id, str):
        return _response("", error="invalid worker request")
    try:
        with contextlib.redirect_stdout(sys.stderr):
            _apply_limits(request)
            tool = _load_tool(request["import_path"])
            arguments = request["arguments"]
            if not isinstance(arguments, dict):
                raise TypeError("tool arguments must be a JSON object")
            coerced = _coerce_arguments(tool, arguments)
            result = tool(**coerced)
            if hasattr(result, "__await__"):
                result = await result
            result = _to_json_value(result)
        encoded = json.dumps(
            _response(call_id, value=result),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(encoded) > MAX_RESULT_BYTES:
            return _response(call_id, error="tool result exceeds 4 MiB")
        return _response(call_id, value=result)
    except Exception as exc:
        # Avoid serializing exception text, which may contain credentials or file contents.
        return _response(call_id, error=f"tool raised {type(exc).__name__}")


def main() -> int:
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if len(raw) > MAX_REQUEST_BYTES:
        response = _response("", error="worker request exceeds 1 MiB")
    else:
        try:
            request = json.loads(raw)
            if not isinstance(request, dict):
                raise ValueError("request must be an object")
        except Exception:
            response = _response("", error="invalid worker request")
        else:
            response = asyncio.run(_invoke(request))
    encoded = json.dumps(
        response,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(encoded) > MAX_RESULT_BYTES:
        encoded = b'{"protocol_version":1,"tool_call_id":"","ok":false,"error":"tool result exceeds 4 MiB"}'
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
