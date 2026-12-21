import asyncio
import inspect
import json
from collections.abc import AsyncIterator
from typing import Any

from .model import ModelAdapter, ModelEvent, ModelRequest
from .tools import HostTool


class HostBridge:
    """Keep live callables separate from the JSON sent to the model."""

    def __init__(self, tool: HostTool) -> None:
        tool._check_trust()
        self.trusted = tool.trusted
        self.definition_json = json.dumps({
            "name": tool.name, "description": tool.description, "parameters": tool.input_schema,
        }, allow_nan=False)
        self.parallel_safe = tool.parallel_safe
        self.timeout_ms = tool.timeout_ms
        self.output_limit_bytes = tool.output_limit_bytes
        self._tool = tool

    def start(self) -> "_HostCall":
        return _HostCall(self._tool)


class _HostCall:
    def __init__(self, tool: HostTool) -> None:
        self.tool = tool
        self.task: asyncio.Task | None = None
        self.cancelled = False

    def cancel(self) -> None:
        # Called on the loop, possibly before run() gets its first poll.
        self.cancelled = True
        if self.task is not None:
            self.task.cancel()

    def _sync(self, arguments: dict, slot: object) -> Any:
        # Hold the Rust concurrency slot even if the awaiting task is cancelled.
        try:
            return self.tool.fn(**arguments)
        except StopIteration:
            # asyncio Futures cannot carry StopIteration from a worker thread.
            raise RuntimeError("host callback failed") from None
        finally:
            del slot

    def _encode(self, value: Any, slot: object) -> tuple[str, str]:
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        encoded = bytearray()
        for chunk in encoder.iterencode(value):
            if len(encoded) + len(chunk) > self.tool.output_limit_bytes:
                return "overflow", ""
            data = chunk.encode("utf-8")
            if len(encoded) + len(data) > self.tool.output_limit_bytes:
                return "overflow", ""
            encoded.extend(data)
        return "ok", encoded.decode("utf-8")

    async def run(self, arguments_json: str, slot: object) -> tuple[str, str]:
        if self.cancelled:
            return "cancelled", ""
        self.task = asyncio.current_task()
        try:
            self.tool._check_trust()
            arguments = json.loads(arguments_json)
            fn = self.tool.fn
            if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(fn.__call__):
                result = fn(**arguments)
            else:
                result = await asyncio.to_thread(self._sync, arguments, slot)
            if inspect.isawaitable(result):
                result = await result
            return await asyncio.to_thread(self._encode, result, slot)
        except asyncio.CancelledError:
            return "cancelled", ""
        except BaseException:
            # Never expose exception types, messages or tracebacks to the runtime.
            return "error", ""
        finally:
            self.task = None
            del slot


class PythonModelBridge:
    """Pass JSON-only model requests and normalized events across PyO3."""

    def __init__(self, adapter: ModelAdapter) -> None:
        self._adapter = adapter

    def stream(self, request_json: str) -> AsyncIterator[str]:
        return self._stream(request_json)

    async def _stream(self, request_json: str) -> AsyncIterator[str]:
        request = ModelRequest.from_json(request_json)
        async for event in self._adapter.stream(request):
            if isinstance(event, ModelEvent):
                yield event.to_json()
            elif isinstance(event, dict):
                yield json.dumps(
                    event,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                )
            else:
                raise TypeError("ModelAdapter must yield ModelEvent or JSON dict")
