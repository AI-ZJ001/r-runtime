import json
from pathlib import Path
import tempfile
import unittest

from r_runtime import ModelEvent, Runtime, SandboxPolicy


class Script:
    def __init__(self, *calls):
        self.calls = calls

    async def stream(self, request):
        if request.messages[-1]["role"] == "user":
            self.tools = {tool["name"]: tool for tool in request.tools}
            for i, (name, args) in enumerate(self.calls):
                yield ModelEvent.tool_call(str(i), name, json.dumps(args))
        else:
            self.results = [
                json.loads(m["content"]) for m in request.messages if m["role"] == "tool"
            ]
        yield ModelEvent.completed()


class BuiltinTests(unittest.IsolatedAsyncioTestCase):
    async def test_opt_in_and_schema(self):
        model = Script(("bash", {"command": "exit 0"}))
        await Runtime(model=model).run("test")
        self.assertEqual(model.tools, {})
        self.assertIn("not registered", model.results[0]["error"]["message"])
        with self.assertRaisesRegex(ValueError, "unknown builtin"):
            Runtime(model=model, builtin_tools=("unknown",))
        model = Script(("bash", {"command": 42}), ("read_file", {}))
        await Runtime(model=model, builtin_tools=("bash", "read_file")).run("test")
        self.assertEqual(set(model.tools), {"bash", "read_file"})
        self.assertEqual(model.tools["bash"]["parameters"]["required"], ["command"])
        self.assertTrue(model.tools["read_file"]["description"])
        for result in model.results:
            self.assertIn("schema", result["error"]["message"])

    async def test_sandboxed_bash_and_files(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root, "hello"))
            model = Script(
                ("write_file", {"path": path, "content": "你好"}),
                ("read_file", {"path": path}),
                ("list_dir", {"path": root}),
                ("bash", {"command": "cat hello; echo -n diagnostic >&2; exit 9"}),
            )
            await Runtime(
                model=model, builtin_tools=("bash", "write_file", "read_file", "list_dir"),
                builtin_sandbox=SandboxPolicy(write_roots=(root,)),
            ).run("test")
            self.assertEqual(model.results, [
                {"bytes_written": 6}, {"content": "你好", "truncated": False},
                {"entries": ["hello"], "truncated": False},
                {"exit_code": 9, "stdout": "你好", "stderr": "diagnostic", "truncated": False},
            ])
            self.assertEqual(Path(path).read_text(), "你好")

    async def test_no_scratch_write_or_outside_read(self):
        model = Script(
            ("write_file", {"path": "/tmp/scratch", "content": "x"}),
            ("read_file", {"path": "/usr/bin/bash"}),
            ("list_dir", {"path": "."}),
        )
        await Runtime(
            model=model, builtin_tools=("write_file", "read_file", "list_dir"),
        ).run("test")
        for result in model.results:
            self.assertEqual(result["error"]["code"], "tool_error")
        self.assertIn("write_roots", model.results[0]["error"]["message"])

    async def test_large_output(self):
        model = Script(("bash", {"command": "printf '%200000s' x; printf '%80000s' y >&2; exit 7"}))
        await Runtime(
            model=model, builtin_tools=("bash",),
            builtin_sandbox=SandboxPolicy(output_limit_bytes=64),
        ).run("test")
        self.assertEqual(model.results, [
            {"exit_code": 7, "stdout": " " * 64, "stderr": "", "truncated": True},
        ])

    async def test_file_output_limits(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root, "long-name")
            path.write_text("hello" * 100_000)
            model = Script(("read_file", {"path": str(path)}), ("list_dir", {"path": root}))
            await Runtime(
                model=model, builtin_tools=("read_file", "list_dir"),
                builtin_sandbox=SandboxPolicy(read_roots=(root,), output_limit_bytes=5),
            ).run("test")
            self.assertEqual(model.results, [
                {"content": "hello", "truncated": True},
                {"entries": [], "truncated": True},
            ])
