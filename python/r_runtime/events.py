from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RuntimeEvent:
    type: str
    data: dict[str, Any]

    @classmethod
    def from_json(cls, raw: str) -> "RuntimeEvent":
        import json

        value = json.loads(raw)
        event_type = value.pop("type")
        return cls(type=event_type, data=value)


@dataclass(frozen=True)
class RunResult:
    run_id: str
    text: str
    turns: int
    tool_calls: int
    messages: list[dict[str, Any]] = field(default_factory=list, repr=False)
    usage: dict[str, int] | None = None
