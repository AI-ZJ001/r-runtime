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


class _PendingCall:
    def __init__(self) -> None:
        self.task: asyncio.Task | None = None
        self.cancelled = False

    def cancel(self) -> None:
        # Called on the loop, possibly before run() gets its first poll.
        self.cancelled = True
        if self.task is not None:
            self.task.cancel()


class ToolHooks:
    def __init__(self, before, after) -> None:
        self.before, self.after = before, after

    def start(self, after: bool):
        hook = self.after if after else self.before
        return None if hook is None else _HookCall(hook, after)


class _HookCall(_PendingCall):
    def __init__(self, hook, after: bool) -> None:
        super().__init__()
        self.hook, self.after = hook, after

    async def run(self, data_json: str) -> str | None:
        if self.cancelled:
            return "approval cancelled"
        self.task = asyncio.current_task()
        try:
            decision = await self.hook(json.loads(data_json))
            if self.after or decision is True:
                return None
            if decision is False:
                return "not approved"
            if isinstance(decision, str) and decision.strip():
                return decision
            return "invalid approval decision"
        except BaseException:
            # Exception text may contain private host data.
            return "tool hook failed"
        finally:
            self.task = None


class _HostCall(_PendingCall):
    def __init__(self, tool: HostTool) -> None:
        super().__init__()
        self.tool = tool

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
