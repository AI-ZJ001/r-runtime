from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum, StrEnum
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Literal
import unittest

from r_runtime import HostTool, ModelEvent, Runtime


class ScriptedModel:
    def __init__(self, *calls: tuple[str, dict[str, Any]]) -> None:
        self.calls = calls
        self.catalog = None

    async def stream(self, request):
        self.catalog = request.tools
        if request.messages[-1]["role"] == "user":
            for index, (name, args) in enumerate(self.calls):
                yield ModelEvent.tool_call(f"call_{index}", name, json.dumps(args))
        else:
            results = [json.loads(m["content"]) for m in request.messages if m["role"] == "tool"]
            yield ModelEvent.text_delta(json.dumps(results))
        yield ModelEvent.completed()


class HostColor(Enum):
    RED = "red"
    BLUE = "blue"


class HostPriority(IntEnum):
    LOW = 1
    HIGH = 2


@dataclass
class HostAddress:
    city: str
    zip_code: str = "00000"


@dataclass
class HostOrder:
    customer: str
    shipping: HostAddress
    colors: list[HostColor]
    priority: HostPriority = HostPriority.LOW
    notes: dict[str, str] = field(default_factory=dict)


class SandboxToolTypesIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_sandboxed_tool_schema_validation_and_deserialization(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "sandbox_typed_tools.py")
            source.write_text(
                "from __future__ import annotations\n"
                "from dataclasses import dataclass, field\n"
                "from enum import Enum, IntEnum, StrEnum\n"
                "from typing import Literal\n"
                "from r_runtime import tool\n"
                "\n"
                "class Color(Enum):\n"
                "    RED = 'red'\n"
                "    GREEN = 'green'\n"
                "    BLUE = 'blue'\n"
                "\n"
                "class Mode(StrEnum):\n"
                "    FAST = 'fast'\n"
                "    SAFE = 'safe'\n"
                "\n"
                "class Priority(IntEnum):\n"
                "    LOW = 1\n"
                "    HIGH = 2\n"
                "\n"
                "@dataclass\n"
                "class Address:\n"
                "    city: str\n"
                "    zip_code: str = '00000'\n"
                "\n"
                "@dataclass\n"
                "class Order:\n"
                "    customer: str\n"
                "    shipping: Address\n"
                "    colors: list[Color]\n"
                "    priority: Priority = Priority.LOW\n"
                "    backup: Address | None = None\n"
                "    labels: dict[str, Color] = field(default_factory=dict)\n"
                "\n"
                "@dataclass\n"
                "class Receipt:\n"
                "    customer: str\n"
                "    city: str\n"
                "    primary: Color\n"
                "    mode: Mode\n"
                "    tier: str\n"
                "    priority: Priority\n"
                "    has_backup: bool\n"
                "\n"
                "@tool\n"
                "async def submit_order(\n"
                "    order: Order,\n"
                "    mode: Mode,\n"
                "    tier: Literal['free', 'pro'],\n"
                ") -> Receipt:\n"
                "    \"\"\"Submit a typed order inside the sandbox.\"\"\"\n"
                "    assert type(order) is Order\n"
                "    assert type(order.shipping) is Address\n"
                "    assert all(type(c) is Color for c in order.colors)\n"
                "    assert type(order.priority) is Priority\n"
                "    assert all(type(c) is Color for c in order.labels.values())\n"
                "    assert order.backup is None or type(order.backup) is Address\n"
                "    assert type(mode) is Mode\n"
                "    return Receipt(\n"
                "        customer=order.customer,\n"
                "        city=order.shipping.city,\n"
                "        primary=order.colors[0],\n"
                "        mode=mode,\n"
                "        tier=tier,\n"
                "        priority=order.priority,\n"
                "        has_backup=order.backup is not None,\n"
                "    )\n"
                "\n"
                "class _FakeBase:\n"
                "    __module__ = 'pydantic.main'\n"
                "    def __init__(self, **kw):\n"
                "        self.__dict__.update(kw)\n"
                "    @classmethod\n"
                "    def model_json_schema(cls):\n"
                "        return {\n"
                "            '$defs': {\n"
                "                'Location': {\n"
                "                    'type': 'object',\n"
                "                    'properties': {'city': {'type': 'string'}},\n"
                "                    'required': ['city'],\n"
                "                    'additionalProperties': False,\n"
                "                }\n"
                "            },\n"
                "            'type': 'object',\n"
                "            'properties': {\n"
                "                'name': {'type': 'string'},\n"
                "                'location': {'$ref': '#/$defs/Location'},\n"
                "            },\n"
                "            'required': ['name', 'location'],\n"
                "            'additionalProperties': False,\n"
                "        }\n"
                "    @classmethod\n"
                "    def model_validate(cls, data):\n"
                "        return cls(**data)\n"
                "    def model_dump(self, *, mode='python'):\n"
                "        return dict(self.__dict__)\n"
                "_FakeBase.__name__ = 'BaseModel'\n"
                "\n"
                "class ProfileModel(_FakeBase):\n"
                "    pass\n"
                "\n"
                "@tool\n"
                "def save_profile(profile: ProfileModel) -> ProfileModel:\n"
                "    \"\"\"Save a Pydantic-style profile inside the sandbox.\"\"\"\n"
                "    assert isinstance(profile, ProfileModel)\n"
                "    return profile\n",
                encoding="utf-8",
            )
            spec = importlib.util.spec_from_file_location("sandbox_typed_tools", source)
            module = importlib.util.module_from_spec(spec)
            sys.modules["sandbox_typed_tools"] = module
            try:
                spec.loader.exec_module(module)

                valid_order = {
                    "order": {
                        "customer": "Ada",
                        "shipping": {"city": "London"},
                        "colors": ["red", "blue"],
                        "priority": 2,
                        "backup": {"city": "Oxford", "zip_code": "OX1"},
                        "labels": {"accent": "green"},
                    },
                    "mode": "fast",
                    "tier": "pro",
                }
                bad_literal = {**valid_order, "tier": "enterprise"}
                bad_enum = {**valid_order, "mode": "turbo"}
                extra_field = {
                    **valid_order,
                    "order": {**valid_order["order"], "unexpected": 123},
                }
                valid_profile = {"profile": {"name": "Grace", "location": {"city": "NYC"}}}
                invalid_profile = {"profile": {"name": "Grace", "location": {"city": 42}}}

                model = ScriptedModel(
                    ("submit_order", valid_order),
                    ("submit_order", bad_literal),
                    ("submit_order", bad_enum),
                    ("submit_order", extra_field),
                    ("save_profile", valid_profile),
                    ("save_profile", invalid_profile),
                )
                runtime = Runtime(
                    model=model,
                    tools=[module.submit_order, module.save_profile],
                    max_concurrency=2,
                )
                result = await runtime.run("submit typed tools")
            finally:
                sys.modules.pop("sandbox_typed_tools", None)

        outcomes = json.loads(result.text)
        self.assertEqual(
            outcomes[0],
            {
                "customer": "Ada",
                "city": "London",
                "primary": "red",
                "mode": "fast",
                "tier": "pro",
                "priority": 2,
                "has_backup": True,
            },
        )
        for rejected in outcomes[1:4]:
            self.assertEqual(rejected["error"]["code"], "tool_error")
            self.assertIn("schema", rejected["error"]["message"])
        self.assertEqual(outcomes[4], {"name": "Grace", "location": {"city": "NYC"}})
        self.assertEqual(outcomes[5]["error"]["code"], "tool_error")
        self.assertIn("schema", outcomes[5]["error"]["message"])

    async def test_host_tool_rich_types_through_runtime(self):
        def handle_sync(
            order: HostOrder,
            tier: Literal["free", "pro"],
            accent: HostColor | None = None,
        ) -> dict[str, Any]:
            assert type(order) is HostOrder
            assert type(order.shipping) is HostAddress
            assert all(type(c) is HostColor for c in order.colors)
            assert type(order.priority) is HostPriority
            assert accent is None or type(accent) is HostColor
            return {
                "customer": order.customer,
                "shipping": order.shipping,
                "primary": order.colors[0],
                "tier": tier,
                "accent": accent,
            }

        async def handle_async(orders: list[HostOrder]) -> list[HostColor]:
            assert all(type(o) is HostOrder for o in orders)
            return [o.colors[0] for o in orders]

        valid = {
            "order": {
                "customer": "Linus",
                "shipping": {"city": "Helsinki"},
                "colors": ["blue"],
                "priority": 2,
            },
            "tier": "free",
            "accent": "red",
        }
        invalid_tier = {**valid, "tier": "vip"}
        batch = {"orders": [valid["order"]]}

        model = ScriptedModel(
            ("handle_sync", valid),
            ("handle_sync", invalid_tier),
            ("handle_async", batch),
        )
        runtime = Runtime(
            model=model,
            tools=[
                HostTool(handle_sync, trusted=True),
                HostTool(handle_async, trusted=True),
            ],
        )
        result = await runtime.run("run host tools")
        ok_sync, bad_sync, ok_async = json.loads(result.text)
        self.assertEqual(
            ok_sync,
            {
                "customer": "Linus",
                "shipping": {"city": "Helsinki", "zip_code": "00000"},
                "primary": "blue",
                "tier": "free",
                "accent": "red",
            },
        )
        self.assertEqual(bad_sync["error"]["code"], "tool_error")
        self.assertIn("schema", bad_sync["error"]["message"])
        self.assertEqual(ok_async, ["blue"])


if __name__ == "__main__":
    unittest.main()
