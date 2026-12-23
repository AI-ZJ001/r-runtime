"""Provider-neutral model types used by optional Python model adapters."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
import json
from typing import Any, Protocol


@dataclass(frozen=True)
class ModelRequest:
    model: str | None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    temperature: float | None = None
    max_tokens: int | None = None

    @classmethod
    def from_json(cls, raw: str) -> "ModelRequest":
        return cls(**json.loads(raw))


@dataclass(frozen=True)
class ModelEvent:
    type: str
    text: str | None = None
    id: str | None = None
    name: str | None = None
    arguments: str | None = None
    finish_reason: str | None = None
    usage: dict[str, int] | None = None

    @classmethod
    def text_delta(cls, text: str) -> "ModelEvent":
        return cls(type="text_delta", text=text)

    @classmethod
    def reasoning_delta(cls, text: str) -> "ModelEvent":
        return cls(type="reasoning_delta", text=text)

    @classmethod
    def tool_call(cls, call_id: str, name: str, arguments: str) -> "ModelEvent":
        return cls(
            type="tool_call", id=call_id, name=name, arguments=arguments
        )

    @classmethod
    def completed(
        cls,
        finish_reason: str | None = None,
        usage: dict[str, int] | None = None,
    ) -> "ModelEvent":
        return cls(type="completed", finish_reason=finish_reason, usage=usage)

    def to_json(self) -> str:
        return json.dumps(
            {key: value for key, value in self.__dict__.items() if value is not None},
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )


class ModelAdapter(Protocol):
    def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        """Yield normalized model events from a Python model SDK."""
