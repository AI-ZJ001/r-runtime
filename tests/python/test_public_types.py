import unittest
from inspect import signature
from unittest.mock import patch
from pathlib import Path

import r_runtime
from r_runtime import PythonTool, SandboxPolicy, ToolRegistrationError


def fixture_function(source: str, name: str | None = None, module: str = "fixture_module"):
    namespace = {"__name__": module}
    exec(source, namespace)
    if name is not None:
        return namespace[name]
    return next(
        value
        for value in namespace.values()
        if getattr(value, "__module__", None) == module
        and not isinstance(value, type)
        and callable(value)
    )


class PublicApiTests(unittest.TestCase):
    def test_builtin_search_mode(self):
        parameter = signature(r_runtime.Runtime).parameters["builtin_search_mode"]
        self.assertEqual(parameter.default, "host")
        self.assertEqual(parameter.kind, parameter.KEYWORD_ONLY)
        with patch.object(r_runtime, "_native", create=True) as native:
            for mode in ("host", "sandbox"):
                r_runtime.Runtime(model=object(), builtin_search_mode=mode)
                self.assertEqual(native.NativeRuntime.call_args.kwargs["builtin_search_mode"], mode)
            for invalid in ("auto", "HOST", "", None, 1):
                with self.assertRaisesRegex(ValueError, "builtin_search_mode.*host.*sandbox"):
                    r_runtime.Runtime(builtin_search_mode=invalid)

    def test_frozen_exports(self):
        expected = {
            "BudgetExceededError", "HostTool", "InMemorySessionStore",
            "JsonFileSessionStore", "McpServer", "ModelAdapter", "ModelError",
            "ModelEvent", "ModelRequest", "PythonTool", "RRuntimeError",
            "RunCancelledError", "RunResult", "Runtime", "RuntimeEvent",
            "SQLiteSessionStore", "SandboxError", "SandboxPolicy",
            "SessionStore", "StoredSession", "ToolError",
            "ToolRegistrationError",
        }
        self.assertCountEqual(r_runtime.__all__, expected | {"tool"})
        self.assertTrue(callable(r_runtime.tool))
        self.assertEqual(r_runtime.tool.__module__, "r_runtime.tools")
        for name in expected:
            value = getattr(r_runtime, name)
            self.assertIsInstance(value, type)
            self.assertFalse(value.__module__.startswith("r_runtime._"))

    def test_runtime_lifecycle_methods(self):
        for method in ("aclose", "__aenter__", "__aexit__"):
            self.assertTrue(callable(getattr(r_runtime.Runtime, method)))


class SandboxPolicyTests(unittest.TestCase):
    def test_defaults_deny_network_and_validate_positive_limits(self):
        policy = SandboxPolicy()
        self.assertEqual(policy.network, "deny")
        self.assertGreater(policy.timeout_ms, 0)
        self.assertGreater(policy.memory_limit_bytes, 0)

    def test_network_access_requires_explicit_allow(self):
        self.assertEqual(SandboxPolicy(network="allow").network, "allow")
        with self.assertRaisesRegex(ValueError, "network"):
            SandboxPolicy(network="unknown")

    def test_rejects_relative_roots_and_zero_timeout(self):
        with self.assertRaises(ValueError):
            SandboxPolicy(read_roots=("workspace",))
        with self.assertRaises(ValueError):
            SandboxPolicy(timeout_ms=0)

    def test_rejects_conflicting_read_and_write_roots_eagerly(self):
        import tempfile
        with self.assertRaisesRegex(ValueError, "write_roots already grants read access"):
            SandboxPolicy(read_roots=("/tmp/workspace",), write_roots=("/tmp/workspace",))
        with self.assertRaisesRegex(ValueError, "write_roots already grants read access"):
            SandboxPolicy(read_roots=("/tmp/workspace/",), write_roots=("/tmp/./workspace",))
        with tempfile.TemporaryDirectory() as root:
            target = Path(root, "real")
            target.mkdir()
            alias = Path(root, "alias")
            alias.symlink_to(target)
            with self.assertRaisesRegex(ValueError, "write_roots already grants read access"):
                SandboxPolicy(read_roots=(str(alias),), write_roots=(str(target),))
            # A read-only child nested inside a writable parent remains valid.
            protected = target / "protected"
            protected.mkdir()
            policy = SandboxPolicy(read_roots=(str(protected),), write_roots=(str(target),))
            self.assertEqual(policy.read_roots, (str(protected),))


class PythonToolTests(unittest.TestCase):
    def test_requires_importable_source_root_and_module_function_path(self):
        common = {
            "name": "read_text",
            "import_path": "my_tools:read_text",
            "description": "Read text",
            "input_schema": {"type": "object"},
        }
        with self.assertRaises(ValueError):
            PythonTool(**common, import_roots=())
        with self.assertRaises(ValueError):
            PythonTool(**{**common, "import_path": "my_tools"}, import_roots=(str(Path.cwd()),))

    def test_accepts_explicit_absolute_source_root(self):
        tool = PythonTool(
            name="read_text",
            import_path="my_tools:read_text",
            description="Read text",
            input_schema={"type": "object"},
            import_roots=(str(Path.cwd()),),
        )
        self.assertFalse(tool.parallel_safe)
        self.assertEqual(tool.sandbox.network, "deny")


class PythonToolFromFunctionTests(unittest.TestCase):
    roots = (str(Path.cwd()),)

    def test_basic_schema_from_signature_and_docstring(self):
        fn = fixture_function(
            "def compute(name: str, count: int, ratio: float, flag: bool) -> str:\n"
            "    \"\"\"Summarize values.\"\"\"\n"
            "    return name\n"
        )
        tool = PythonTool.from_function(fn, import_roots=self.roots)
        self.assertEqual(tool.name, "compute")
        self.assertEqual(tool.import_path, "fixture_module:compute")
        self.assertEqual(tool.description, "Summarize values.")
        self.assertEqual(tool.sandbox, SandboxPolicy())
        self.assertFalse(tool.parallel_safe)
        self.assertEqual(
            tool.input_schema,
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "count": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "flag": {"type": "boolean"},
                },
                "required": ["name", "count", "ratio", "flag"],
                "additionalProperties": False,
            },
        )

    def test_defaults_are_optional_but_keep_their_type(self):
        fn = fixture_function(
            "def fetch(limit: int = 5, label: str = 'x') -> str:\n"
            "    return label\n"
        )
        tool = PythonTool.from_function(fn, import_roots=self.roots)
        self.assertEqual(
            tool.input_schema["properties"],
            {"limit": {"type": "integer"}, "label": {"type": "string"}},
        )
        self.assertEqual(tool.input_schema["required"], [])

    def test_optional_and_nullable_annotations(self):
        fn = fixture_function(
            "from typing import Optional\n"
            "def search(query: str, limit: int | None = None, offset: Optional[int] = None) -> str:\n"
            "    return query\n"
        )
        tool = PythonTool.from_function(fn, import_roots=self.roots)
        nullable = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
        self.assertEqual(tool.input_schema["properties"]["limit"], nullable)
        self.assertEqual(tool.input_schema["properties"]["offset"], nullable)
        self.assertEqual(tool.input_schema["required"], ["query"])

    def test_nullable_without_default_is_not_required_in_schema(self):
        fn = fixture_function(
            "def search(query: str, maybe: str | None) -> str:\n"
            "    return query\n"
        )
        tool = PythonTool.from_function(fn, import_roots=self.roots)
        self.assertEqual(
            tool.input_schema["properties"]["maybe"],
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
        )
        self.assertEqual(tool.input_schema["required"], ["query"])

    def test_nested_container_schemas(self):
        fn = fixture_function(
            "def nested(tags: list[str], counts: dict[str, int], rows: list[dict[str, list[float]]]) -> str:\n"
            "    return ''\n"
        )
        tool = PythonTool.from_function(fn, import_roots=self.roots)
        self.assertEqual(
            tool.input_schema["properties"],
            {
                "tags": {"type": "array", "items": {"type": "string"}},
                "counts": {
                    "type": "object",
                    "additionalProperties": {"type": "integer"},
                },
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "array",
                            "items": {"type": "number"},
                        },
                    },
                },
            },
        )

    def test_multiline_docstring_uses_only_first_line(self):
        fn = fixture_function(
            "def documented() -> str:\n"
            "    \"\"\"First line summary.\n\n"
            "    More detail here.\n"
            "    Second line.\n"
            "    \"\"\"\n"
            "    return ''\n"
        )
        tool = PythonTool.from_function(fn, import_roots=self.roots)
        self.assertEqual(tool.description, "First line summary.")

    def test_name_override_and_options(self):
        fn = fixture_function(
            "def original(value: int) -> int:\n"
            "    return value\n"
        )
        sandbox = SandboxPolicy(timeout_ms=5_000)
        tool = PythonTool.from_function(
            fn,
            name="custom",
            import_roots=self.roots,
            sandbox=sandbox,
            parallel_safe=True,
        )
        self.assertEqual(tool.name, "custom")
        self.assertEqual(tool.import_path, "fixture_module:original")
        self.assertEqual(tool.sandbox, sandbox)
        self.assertTrue(tool.parallel_safe)

    def test_rejects_invalid_functions_and_annotations(self):
        def nested(value: int) -> int:
            return value

        invalid = [
            nested,
            lambda value: value,
            fixture_function(
                "def f(x: int) -> int:\n    return x\n", module="__main__"
            ),
            fixture_function("def f(x: int, /) -> int:\n    return x\n"),
            fixture_function("def f(*args: int) -> int:\n    return 0\n"),
            fixture_function("def f(**kwargs: int) -> int:\n    return 0\n"),
            fixture_function("def f(x) -> str:\n    return str(x)\n"),
            fixture_function(
                "class Custom:\n    pass\n"
                "def f(value: Custom) -> str:\n    return ''\n"
            ),
            fixture_function("def f(value: set[int]) -> str:\n    return ''\n"),
            fixture_function("def f(value: int | str) -> str:\n    return ''\n"),
            fixture_function(
                "def f(value: int | str | None = None) -> str:\n    return ''\n"
            ),
        ]
        for fn in invalid:
            with self.subTest(fn=getattr(fn, "__qualname__", fn)):
                with self.assertRaises(ToolRegistrationError):
                    PythonTool.from_function(fn, import_roots=self.roots)


if __name__ == "__main__":
    unittest.main()
