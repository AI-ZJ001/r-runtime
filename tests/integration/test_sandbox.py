import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from r_runtime import ModelEvent, PythonTool, Runtime, SandboxPolicy


class LocalModel:
    async def stream(self, request):
        if request.messages[-1]["role"] == "user":
            yield ModelEvent.tool_call("call", "test_tool", "{}")
        else:
            yield ModelEvent.text_delta(request.messages[-1]["content"])
        yield ModelEvent.completed()


def without_bubblewrap():
    # Hide the real binary only in the child mount namespace.
    command = []
    if shutil.which("bwrap"):
        command = ["bwrap", "--ro-bind", "/", "/"]
        for root in ("/usr/bin", "/bin", "/usr/local/bin"):
            path = Path(root, "bwrap")
            if path.is_file():
                command.extend(["--ro-bind", "/dev/null", str(path)])
        command.append("--")
    return command


class SandboxTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_does_not_inherit_host_environment(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "sample.py").write_text(
                "import os\n"
                "def run():\n"
                "    return any(name in os.environ for name in "
                "('DEEPSEEK_API_KEY', 'OPENAI_API_KEY', 'R_RUNTIME_TEST_SECRET'))\n"
            )
            tool = PythonTool(
                name="test_tool", description="Check environment", import_path="sample:run",
                import_roots=(root,), input_schema={"type": "object"},
            )
            with patch.dict(os.environ, {"R_RUNTIME_TEST_SECRET": "host-only"}):
                result = await Runtime(model=LocalModel(), tools=[tool]).run("check")
            self.assertEqual(result.text, "false")

    def test_without_bubblewrap(self):
        command = without_bubblewrap()
        subprocess.run([*command, sys.executable, "-c", """
import asyncio
from r_runtime import ModelEvent, Runtime, SandboxError

class TextModel:
    async def stream(self, request):
        yield ModelEvent.text_delta("ok")
        yield ModelEvent.completed()

async def main():
    runtime = Runtime(model=TextModel())
    assert (await runtime.run("hello")).text == "ok"
    try:
        await runtime.check_sandbox()
    except SandboxError as exc:
        assert "Install" in str(exc) and "bwrap" in str(exc)
    else:
        raise AssertionError("missing bwrap was accepted")

asyncio.run(main())
"""], check=True, timeout=15)

    async def test_distinct_failures_reach_stream_and_model_without_private_text(self):
        cases = (
            ("import os; os._exit(127)", 5000, "worker_failed_to_start", "shared libraries"),
            ("raise ValueError('private-canary')", 5000, "tool_error", "ValueError"),
            ("import time; time.sleep(5)", 50, "tool_timeout", "timeout_ms"),
        )
        for body, timeout, code, hint in cases:
            with self.subTest(code=code), tempfile.TemporaryDirectory() as root:
                Path(root, "sample.py").write_text(f"def run():\n    {body}\n")
                tool = PythonTool(
                    name="test_tool", description="Test errors", import_path="sample:run",
                    import_roots=(root,), input_schema={"type": "object"},
                    sandbox=SandboxPolicy(timeout_ms=timeout),
                )
                runtime = Runtime(model=LocalModel(), tools=[tool])
                await runtime.check_sandbox()
                events = [event async for event in runtime.stream("test")]
                self.assertNotIn("private-canary", repr(events))
                self.assertEqual(events[-1].type, "run_completed", events)
                error = json.loads(events[-1].data["text"])["error"]
                self.assertEqual(error["code"], code)
                self.assertIn(hint, error["message"])
                finished, = [event for event in events if event.type == "tool_finished"]
                self.assertEqual(finished.data["error"], error)

    def test_sandboxed_tool_without_bubblewrap_fails_closed(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "sample.py").write_text(
                "from pathlib import Path\n"
                "def run():\n"
                "    Path(__file__).with_name('executed').write_text('ran')\n"
                "    raise RuntimeError('private-canary')\n",
                encoding="utf-8",
            )
            command = without_bubblewrap()
            subprocess.run([*command, sys.executable, "-c", """
import asyncio
import json
from pathlib import Path
import shlex
import sys
from r_runtime import ModelEvent, PythonTool, Runtime, SandboxPolicy

class LocalModel:
    async def stream(self, request):
        if request.messages[-1]["role"] == "user":
            name = request.tools[0]["name"]
            args = {"command": "touch " + shlex.quote(sys.argv[1] + "/executed")} if name == "bash" else {}
            if name in ("grep", "glob"):
                args = {"pattern": "RuntimeError" if name == "grep" else "*.py"}
            yield ModelEvent.tool_call("call", name, json.dumps(args))
        else:
            yield ModelEvent.text_delta(request.messages[-1]["content"])
        yield ModelEvent.completed()

async def main():
    root = sys.argv[1]
    tool = PythonTool(
        name="test_tool", description="Test", import_path="sample:run",
        import_roots=(root,), input_schema={"type": "object"},
    )
    searches = [
        dict(model=LocalModel(), builtin_tools=(name,), builtin_sandbox=SandboxPolicy(read_roots=(root,)))
        for name in ("grep", "glob")
    ]
    for options, key in zip(searches, ("matches", "paths")):
        result = await Runtime(**options).run("test")
        assert json.loads(result.text)[key], result.text
    for runtime in (
        Runtime(model=LocalModel(), tools=[tool]),
        *(Runtime(**options, builtin_search_mode="sandbox") for options in searches),
        Runtime(model=LocalModel(), builtin_tools=("bash",),
                builtin_sandbox=SandboxPolicy(write_roots=(root,))),
    ):
        events = [event async for event in runtime.stream("test")]
        assert events[-1].type == "run_completed", events
        assert "private-canary" not in repr(events), events
        error = json.loads(events[-1].data["text"])["error"]
        assert error["code"] == "worker_failed_to_start", error
        assert "Install" in error["message"] and "bwrap" in error["message"], error
        assert not Path(root, "executed").exists()

asyncio.run(main())
""", root], check=True, timeout=15)
