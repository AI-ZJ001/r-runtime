from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum, IntEnum, StrEnum
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Annotated, Any, Literal, Optional
import unittest

from r_runtime import HostTool, PythonTool, ToolRegistrationError, tool


PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "python"


class Color(Enum):
    RED = "red"
    GREEN = "green"
    BLUE = "blue"
    CRIMSON = "red"  # alias should not be duplicated


class Mode(StrEnum):
    FAST = "fast"
    SAFE = "safe"


class Priority(IntEnum):
    LOW = 1
    HIGH = 2


class MixedEnum(Enum):
    AUTO = "auto"
    COUNT = 1


class EmptyEnum(Enum):
    pass


class BadEnum(Enum):
    PAIR = (1, 2)


@dataclass
class Address:
    city: str
    zip_code: str = "00000"


@dataclass
class LineItem:
    sku: str
    quantity: int
    color: Color = Color.RED
    computed: str = field(init=False, default="derived")


@dataclass
class Order:
    customer: str
    shipping: Address
    items: list[LineItem]
    mode: Literal["standard", "express"] = "standard"
    tags: list[str] = field(default_factory=list)
    backup: Address | None = None
    metadata: dict[str, Priority] = field(default_factory=dict)


@dataclass
class BaseEntity:
    id: int


@dataclass
class NamedEntity(BaseEntity):
    name: str


@dataclass(frozen=True, slots=True, kw_only=True)
class StrictSpec:
    label: str
    retries: int = 1


@dataclass
class RecursiveNode:
    value: int
    child: RecursiveNode | None = None


@dataclass
class InvalidFieldDataclass:
    bad: set[int]


class ArbitraryClass:
    pass


class FakePydanticBaseModel:
    """Minimal Pydantic v2 BaseModel test double without importing pydantic."""

    __module__ = "pydantic.main"

    def __init__(self, **data: Any) -> None:
        self.__dict__.update(data)

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    @classmethod
    def model_validate(cls, data: Any) -> FakePydanticBaseModel:
        if not isinstance(data, dict):
            raise ValueError("expected dict")
        return cls(**data)

    def model_dump(self, *, mode: str = "python") -> dict[str, Any]:
        return dict(self.__dict__)


FakePydanticBaseModel.__name__ = "BaseModel"


class PydanticSubModel(FakePydanticBaseModel):
    city: str

    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {
            "title": "PydanticSubModel",
            "type": "object",
            "properties": {"city": {"title": "City", "type": "string"}},
            "required": ["city"],
        }


class PydanticOrderModel(FakePydanticBaseModel):
    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$defs": {
                "PydanticSubModel": PydanticSubModel.model_json_schema(),
                "Role": {
                    "title": "Role",
                    "type": "string",
                    "enum": ["admin", "user"],
                },
            },
            "title": "PydanticOrderModel",
            "type": "object",
            "properties": {
                "name": {"title": "Name", "type": "string"},
                "address": {"$ref": "#/$defs/PydanticSubModel"},
                "role": {"$ref": "#/$defs/Role", "default": "user"},
                "backup": {
                    "anyOf": [{"$ref": "#/$defs/PydanticSubModel"}, {"type": "null"}],
                    "default": None,
                },
            },
            "required": ["name", "address"],
        }

    @classmethod
    def model_validate(cls, data: Any) -> PydanticOrderModel:
        if not isinstance(data, dict):
            raise ValueError("expected dict")
        address = data["address"]
        if isinstance(address, dict):
            address = PydanticSubModel.model_validate(address)
        backup = data.get("backup")
        if isinstance(backup, dict):
            backup = PydanticSubModel.model_validate(backup)
        return cls(
            name=data["name"],
            address=address,
            role=data.get("role", "user"),
            backup=backup,
        )

    def model_dump(self, *, mode: str = "python") -> dict[str, Any]:
        return {
            "name": self.name,
            "address": self.address.model_dump(mode=mode),
            "role": self.role,
            "backup": None if self.backup is None else self.backup.model_dump(mode=mode),
        }


class RecursivePydanticModel(FakePydanticBaseModel):
    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {"next": {"$ref": "#/$defs/Node"}},
                }
            },
            "type": "object",
            "properties": {"next": {"$ref": "#/$defs/Node"}},
        }


class ExternalRefPydanticModel(FakePydanticBaseModel):
    @classmethod
    def model_json_schema(cls) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"ext": {"$ref": "https://example.com/schema.json"}},
        }


@dataclass
class MixedDataclassWithPydantic:
    title: str
    payload: PydanticOrderModel


@tool
def literal_tool(
    mode: Literal["fast", "slow"],
    level: Literal[1, 2, 3],
    ratio: Literal[1, 2.5],
    flag: Literal[True, False],
    mixed: Literal["auto", 1, True, None],
    opt: Literal["a", "b"] | None = None,
) -> str:
    """Exercise Literal schema inference."""
    return mode


@tool
def enum_tool(
    color: Color,
    mode: Mode,
    priority: Priority,
    mixed: MixedEnum,
    extra: Optional[Color] = None,
    palette: list[Color] | None = None,
    mapping: dict[str, Priority] | None = None,
) -> str:
    """Exercise Enum schema inference."""
    return color.value


@tool
def dataclass_tool(
    order: Order,
    entity: NamedEntity,
    spec: StrictSpec,
    opt_addr: Address | None = None,
    annotated_color: Annotated[Color, "primary color"] = Color.RED,
) -> dict[str, Any]:
    """Exercise dataclass schema inference."""
    return {"customer": order.customer}


@tool
def pydantic_tool(
    order: PydanticOrderModel,
    wrapped: MixedDataclassWithPydantic,
    items: list[PydanticSubModel],
    by_name: dict[str, PydanticSubModel],
    optional_order: PydanticOrderModel | None = None,
) -> dict[str, Any]:
    """Exercise optional Pydantic v2 schema inference."""
    return {"name": order.name}


def bad_arbitrary(x: ArbitraryClass) -> str:
    return ""


def bad_empty_enum(x: EmptyEnum) -> str:
    return ""


def bad_non_primitive_enum(x: BadEnum) -> str:
    return ""


def bad_literal_bytes(x: Literal[b"abc"]) -> str:
    return ""


def bad_recursive_dc(x: RecursiveNode) -> str:
    return ""


def bad_field_dc(x: InvalidFieldDataclass) -> str:
    return ""


def bad_recursive_pydantic(x: RecursivePydanticModel) -> str:
    return ""


def bad_external_ref_pydantic(x: ExternalRefPydanticModel) -> str:
    return ""


def worker_request(import_path: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "protocol_version": 1,
        "run_id": "run_types",
        "tool_call_id": "call_types",
        "tool_name": import_path.partition(":")[2],
        "import_path": import_path,
        "arguments": arguments,
        "cpu_time_seconds": 30,
        "memory_limit_bytes": 1024 * 1024 * 1024,
        "file_size_limit_bytes": 256 * 1024 * 1024,
        "open_file_limit": 128,
    }


class SchemaInferenceTests(unittest.TestCase):
    def test_literal_schema_inference(self):
        schema = literal_tool.input_schema
        self.assertEqual(schema["required"], ["mode", "level", "ratio", "flag", "mixed"])
        self.assertFalse(schema["additionalProperties"])
        props = schema["properties"]
        self.assertEqual(props["mode"], {"type": "string", "enum": ["fast", "slow"]})
        self.assertEqual(props["level"], {"type": "integer", "enum": [1, 2, 3]})
        self.assertEqual(props["ratio"], {"type": "number", "enum": [1, 2.5]})
        self.assertEqual(props["flag"], {"type": "boolean", "enum": [True, False]})
        self.assertEqual(props["mixed"], {"enum": ["auto", 1, True, None]})
        self.assertEqual(
            props["opt"],
            {"anyOf": [{"type": "string", "enum": ["a", "b"]}, {"type": "null"}]},
        )

    def test_enum_schema_inference(self):
        schema = enum_tool.input_schema
        self.assertEqual(schema["required"], ["color", "mode", "priority", "mixed"])
        props = schema["properties"]
        self.assertEqual(props["color"], {"type": "string", "enum": ["red", "green", "blue"]})
        self.assertEqual(props["mode"], {"type": "string", "enum": ["fast", "safe"]})
        self.assertEqual(props["priority"], {"type": "integer", "enum": [1, 2]})
        self.assertEqual(props["mixed"], {"enum": ["auto", 1]})
        self.assertEqual(
            props["extra"],
            {"anyOf": [{"type": "string", "enum": ["red", "green", "blue"]}, {"type": "null"}]},
        )
        self.assertEqual(
            props["palette"],
            {
                "anyOf": [
                    {"type": "array", "items": {"type": "string", "enum": ["red", "green", "blue"]}},
                    {"type": "null"},
                ]
            },
        )
        self.assertEqual(
            props["mapping"],
            {
                "anyOf": [
                    {
                        "type": "object",
                        "additionalProperties": {"type": "integer", "enum": [1, 2]},
                    },
                    {"type": "null"},
                ]
            },
        )

    def test_dataclass_schema_inference(self):
        schema = dataclass_tool.input_schema
        self.assertEqual(schema["required"], ["order", "entity", "spec"])
        props = schema["properties"]

        addr_schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "zip_code": {"type": "string"},
            },
            "required": ["city"],
            "additionalProperties": False,
        }
        line_item_schema = {
            "type": "object",
            "properties": {
                "sku": {"type": "string"},
                "quantity": {"type": "integer"},
                "color": {"type": "string", "enum": ["red", "green", "blue"]},
            },
            "required": ["sku", "quantity"],
            "additionalProperties": False,
        }
        self.assertEqual(
            props["order"],
            {
                "type": "object",
                "properties": {
                    "customer": {"type": "string"},
                    "shipping": addr_schema,
                    "items": {"type": "array", "items": line_item_schema},
                    "mode": {"type": "string", "enum": ["standard", "express"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "backup": {"anyOf": [addr_schema, {"type": "null"}]},
                    "metadata": {
                        "type": "object",
                        "additionalProperties": {"type": "integer", "enum": [1, 2]},
                    },
                },
                "required": ["customer", "shipping", "items"],
                "additionalProperties": False,
            },
        )
        self.assertEqual(
            props["entity"],
            {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
                "required": ["id", "name"],
                "additionalProperties": False,
            },
        )
        self.assertEqual(
            props["spec"],
            {
                "type": "object",
                "properties": {"label": {"type": "string"}, "retries": {"type": "integer"}},
                "required": ["label"],
                "additionalProperties": False,
            },
        )
        self.assertEqual(props["opt_addr"], {"anyOf": [addr_schema, {"type": "null"}]})
        self.assertEqual(
            props["annotated_color"], {"type": "string", "enum": ["red", "green", "blue"]}
        )

    def test_pydantic_schema_inference_inlines_defs_without_importing_pydantic(self):
        self.assertNotIn("pydantic", sys.modules)
        schema = pydantic_tool.input_schema
        serialized = json.dumps(schema)
        self.assertNotIn("$defs", serialized)
        self.assertNotIn("$ref", serialized)
        self.assertNotIn("$schema", serialized)

        self.assertEqual(schema["required"], ["order", "wrapped", "items", "by_name"])
        order_schema = schema["properties"]["order"]
        self.assertEqual(order_schema["type"], "object")
        self.assertEqual(order_schema["required"], ["name", "address"])
        self.assertEqual(order_schema["properties"]["address"], PydanticSubModel.model_json_schema())
        self.assertEqual(
            order_schema["properties"]["role"],
            {"title": "Role", "type": "string", "enum": ["admin", "user"], "default": "user"},
        )
        self.assertEqual(
            order_schema["properties"]["backup"],
            {
                "anyOf": [PydanticSubModel.model_json_schema(), {"type": "null"}],
                "default": None,
            },
        )
        self.assertEqual(
            schema["properties"]["wrapped"]["properties"]["payload"],
            order_schema,
        )
        self.assertEqual(
            schema["properties"]["items"],
            {"type": "array", "items": PydanticSubModel.model_json_schema()},
        )
        self.assertEqual(
            schema["properties"]["by_name"],
            {"type": "object", "additionalProperties": PydanticSubModel.model_json_schema()},
        )
        self.assertEqual(
            schema["properties"]["optional_order"],
            {"anyOf": [order_schema, {"type": "null"}]},
        )

    def test_rejects_unsupported_and_invalid_types(self):
        for fn in (
            bad_arbitrary,
            bad_empty_enum,
            bad_non_primitive_enum,
            bad_literal_bytes,
            bad_recursive_dc,
            bad_field_dc,
            bad_recursive_pydantic,
            bad_external_ref_pydantic,
        ):
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(ToolRegistrationError):
                    PythonTool.from_function(fn)


class WorkerDeserializationTests(unittest.TestCase):
    def call_worker(self, request: dict[str, Any], import_root: Path):
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([str(import_root), str(PACKAGE_ROOT)]),
        }
        return subprocess.run(
            [sys.executable, "-m", "r_runtime._worker"],
            input=json.dumps(request).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            timeout=10,
            check=False,
        )

    def test_worker_deserializes_rich_types_and_serializes_returns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "rich_tools.py").write_text(
                "from __future__ import annotations\n"
                "from dataclasses import dataclass, field\n"
                "from enum import Enum, IntEnum, StrEnum\n"
                "from typing import Literal\n"
                "from r_runtime import tool\n"
                "\n"
                "class Color(Enum):\n"
                "    RED = 'red'\n"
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
                "    weights: dict[str, Priority] = field(default_factory=dict)\n"
                "    backup: Address | None = None\n"
                "\n"
                "@dataclass\n"
                "class Summary:\n"
                "    customer: str\n"
                "    primary_color: Color\n"
                "    mode: Mode\n"
                "    shipping: Address\n"
                "\n"
                "@tool\n"
                "def process_order(\n"
                "    order: Order,\n"
                "    mode: Mode,\n"
                "    speed: Literal['normal', 'rush'],\n"
                "    extra_color: Color | None = None,\n"
                ") -> Summary:\n"
                "    assert type(order) is Order\n"
                "    assert type(order.shipping) is Address\n"
                "    assert all(type(c) is Color for c in order.colors)\n"
                "    assert all(type(p) is Priority for p in order.weights.values())\n"
                "    assert order.backup is None or type(order.backup) is Address\n"
                "    assert type(mode) is Mode\n"
                "    assert speed in ('normal', 'rush')\n"
                "    assert extra_color is None or type(extra_color) is Color\n"
                "    return Summary(\n"
                "        customer=order.customer,\n"
                "        primary_color=extra_color or order.colors[0],\n"
                "        mode=mode,\n"
                "        shipping=order.shipping,\n"
                "    )\n"
                "\n"
                "def reject_bool_for_int_enum(p: Priority) -> int:\n"
                "    return int(p)\n"
                "\n"
                "class _FakeBase:\n"
                "    __module__ = 'pydantic.main'\n"
                "    def __init__(self, **kw):\n"
                "        self.__dict__.update(kw)\n"
                "    @classmethod\n"
                "    def model_json_schema(cls):\n"
                "        return {'type': 'object', 'properties': {'name': {'type': 'string'}}, 'required': ['name']}\n"
                "    @classmethod\n"
                "    def model_validate(cls, data):\n"
                "        return cls(**data)\n"
                "    def model_dump(self, *, mode='python'):\n"
                "        return dict(self.__dict__)\n"
                "_FakeBase.__name__ = 'BaseModel'\n"
                "\n"
                "class UserModel(_FakeBase):\n"
                "    pass\n"
                "\n"
                "@tool\n"
                "async def echo_model(user: UserModel, others: list[UserModel]) -> dict:\n"
                "    assert isinstance(user, UserModel)\n"
                "    assert all(isinstance(o, UserModel) for o in others)\n"
                "    return {'main': user, 'others': others}\n",
                encoding="utf-8",
            )

            proc = self.call_worker(
                worker_request(
                    "rich_tools:process_order",
                    {
                        "order": {
                            "customer": "Ada",
                            "shipping": {"city": "London"},
                            "colors": ["red", "blue"],
                            "weights": {"urgent": 2},
                        },
                        "mode": "fast",
                        "speed": "rush",
                        "extra_color": None,
                    },
                ),
                root,
            )
            self.assertEqual(proc.returncode, 0)
            response = json.loads(proc.stdout)
            self.assertTrue(response["ok"], response)
            self.assertEqual(
                response["value"],
                {
                    "customer": "Ada",
                    "primary_color": "red",
                    "mode": "fast",
                    "shipping": {"city": "London", "zip_code": "00000"},
                },
            )

            bool_proc = self.call_worker(
                worker_request("rich_tools:reject_bool_for_int_enum", {"p": True}),
                root,
            )
            bool_resp = json.loads(bool_proc.stdout)
            self.assertFalse(bool_resp["ok"])
            self.assertEqual(bool_resp["error"], "tool raised ValueError")

            model_proc = self.call_worker(
                worker_request(
                    "rich_tools:echo_model",
                    {"user": {"name": "Ada"}, "others": [{"name": "Grace"}]},
                ),
                root,
            )
            model_resp = json.loads(model_proc.stdout)
            self.assertTrue(model_resp["ok"], model_resp)
            self.assertEqual(
                model_resp["value"],
                {"main": {"name": "Ada"}, "others": [{"name": "Grace"}]},
            )


class HostToolCoercionTests(unittest.IsolatedAsyncioTestCase):
    async def test_sync_async_partial_and_callable_host_tools(self):
        def sync_fn(
            order: Order,
            color: Color,
            mode: Literal["a", "b"],
            model: PydanticOrderModel,
        ) -> dict[str, Any]:
            assert isinstance(order, Order)
            assert isinstance(order.shipping, Address)
            assert isinstance(order.items[0], LineItem)
            assert order.items[0].color is Color.BLUE
            assert color is Color.RED
            assert mode == "a"
            assert isinstance(model, PydanticOrderModel)
            assert isinstance(model.address, PydanticSubModel)
            return {"color": color, "shipping": order.shipping, "model": model}

        async def async_fn(items: list[LineItem], backup: Address | None = None) -> LineItem:
            assert all(isinstance(i, LineItem) for i in items)
            assert backup is None or isinstance(backup, Address)
            return items[0]

        class Service:
            async def __call__(self, color: Color, spec: StrictSpec) -> Color:
                assert color is Color.GREEN
                assert isinstance(spec, StrictSpec)
                return color

        sync_tool = HostTool(sync_fn, trusted=True)
        out = sync_tool.fn(
            order={
                "customer": "Ada",
                "shipping": {"city": "Paris"},
                "items": [{"sku": "A1", "quantity": 2, "color": "blue"}],
            },
            color="red",
            mode="a",
            model={"name": "Ada", "address": {"city": "Paris"}},
        )
        self.assertEqual(
            out,
            {
                "color": "red",
                "shipping": {"city": "Paris", "zip_code": "00000"},
                "model": {
                    "name": "Ada",
                    "address": {"city": "Paris"},
                    "role": "user",
                    "backup": None,
                },
            },
        )

        async_tool = HostTool(async_fn, trusted=True)
        self.assertTrue(asyncio.iscoroutinefunction(async_tool.fn))
        item_out = await async_tool.fn(
            items=[{"sku": "B2", "quantity": 5, "color": "green"}],
            backup=None,
        )
        self.assertEqual(
            item_out,
            {"sku": "B2", "quantity": 5, "color": "green", "computed": "derived"},
        )

        service_tool = HostTool(Service(), trusted=True, name="service")
        self.assertTrue(asyncio.iscoroutinefunction(service_tool.fn))
        self.assertEqual(await service_tool.fn(color="green", spec={"label": "ok"}), "green")

        def prefixed(prefix: str, color: Color) -> str:
            assert isinstance(color, Color)
            return f"{prefix}:{color.name}"

        bound = HostTool(partial(prefixed, "tag"), trusted=True)
        self.assertEqual(bound.fn(color="blue"), "tag:BLUE")

        unannotated = HostTool(
            lambda **kw: kw,
            name="raw",
            input_schema={"type": "object"},
            trusted=True,
        )
        self.assertEqual(unannotated.fn(a=1, b="two"), {"a": 1, "b": "two"})


if __name__ == "__main__":
    unittest.main()
