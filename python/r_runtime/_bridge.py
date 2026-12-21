import json
from collections.abc import AsyncIterator
from typing import Any

from .model import ModelAdapter, ModelEvent, ModelRequest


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
