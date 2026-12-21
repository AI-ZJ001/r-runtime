import unittest
from pathlib import Path

from r_runtime import PythonTool, SandboxPolicy, ToolRegistrationError, tool


@tool
def greet(name: str, count: int = 1, *, title: str | None = None) -> str:
    """Greet someone.

    Only the first line describes the tool.
    """
    return name * count


@tool
async def double(value: int) -> int:
    return value * 2


@tool()
def empty_parentheses(value: int) -> int:
    """Use empty decorator parentheses."""
    return value


@tool(name="custom", import_roots=("/custom",), sandbox=SandboxPolicy(timeout_ms=50),
      parallel_safe=True)
def original() -> None:
    pass


def missing(value):
    pass


def unsupported(value: set[int]):
    pass


class ToolDecoratorTests(unittest.TestCase):
    def test_sync_and_async_infer_module_and_root(self):
        for spec, name in ((greet, "greet"), (double, "double")):
            self.assertIsInstance(spec, PythonTool)
            self.assertEqual(spec.name, name)
            self.assertEqual(spec.import_path, f"{__name__}:{name}")
            self.assertEqual(spec.import_roots, (str(Path(__file__).resolve().parent),))
            self.assertFalse(spec.parallel_safe)
            self.assertEqual(spec.sandbox, SandboxPolicy())

    def test_empty_parentheses_decorator(self):
        self.assertIsInstance(empty_parentheses, PythonTool)
        self.assertEqual(empty_parentheses.name, "empty_parentheses")
        self.assertEqual(empty_parentheses.description, "Use empty decorator parentheses.")
        self.assertEqual(empty_parentheses.import_roots, greet.import_roots)

    def test_schema_and_summary(self):
        self.assertEqual(greet.description, "Greet someone.")
        self.assertEqual(greet.input_schema, {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "count": {"type": "integer"},
                "title": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            },
            "required": ["name"],
            "additionalProperties": False,
        })

    def test_options_override_inference(self):
        self.assertEqual(original.name, "custom")
        self.assertEqual(original.import_path, f"{__name__}:original")
        self.assertEqual(original.import_roots, ("/custom",))
        self.assertTrue(original.parallel_safe)
        self.assertEqual(original.sandbox.timeout_ms, 50)

    def test_helper_with_package_and_missing_source(self):
        namespace = {"__name__": "example.plugin", "__file__": __file__}
        exec("def f(x: int): return x", namespace)
        fn = namespace["f"]
        self.assertEqual(tool(fn).import_path, "example.plugin:f")
        self.assertEqual(tool(fn).import_roots, greet.import_roots)
        del namespace["__file__"]
        with self.assertRaisesRegex(ToolRegistrationError, "import_roots"):
            tool(fn)
        self.assertEqual(tool(fn, import_roots=("/project",)).import_roots, ("/project",))

    def test_rejects_local_closure_and_main(self):
        def local(x: int):
            return x

        def closure(x: int):
            return local(x)

        namespace = {"__name__": "__main__"}
        exec("def f(x: int): return x", namespace)
        for fn in (local, closure, namespace["f"]):
            with self.assertRaisesRegex(ToolRegistrationError, "module-level.*__main__"):
                tool(fn)

    def test_rejects_invalid_annotations(self):
        with self.assertRaisesRegex(ToolRegistrationError, "missing type annotation.*value"):
            tool(missing)
        with self.assertRaisesRegex(ToolRegistrationError, "unsupported annotation.*value"):
            tool(unsupported)