import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from r_runtime import BudgetExceededError, ModelEvent, PythonTool, Runtime


class ResumeAdapter:
    def __init__(self):
        self.calls = 0

    async def stream(self, request):
        self.calls += 1
        if self.calls == 1:
            yield ModelEvent.tool_call("call_1", "unknown", "{}")
        else:
            yield ModelEvent.text_delta("done")
        yield ModelEvent.completed()


class SandboxResumeAdapter:
    def __init__(self):
        self.calls = 0

    async def stream(self, request):
        self.calls += 1
        if self.calls == 1:
            yield ModelEvent.tool_call("call_1", "add", '{"a":2,"b":3}')
        else:
            yield ModelEvent.text_delta("done")
        yield ModelEvent.completed()


class ResumeTests(unittest.IsolatedAsyncioTestCase):
    async def test_turn_limit_checkpoint_resumes_to_completion(self):
        adapter = ResumeAdapter()
        with self.assertRaises(BudgetExceededError) as caught:
            await Runtime(model=adapter, max_turns=1).run("hello")
        self.assertIsInstance(caught.exception, RuntimeError)
        self.assertEqual(caught.exception.code, "turn_limit")
        checkpoint = getattr(caught.exception, "checkpoint", None)
        self.assertIsInstance(checkpoint, str)
        parsed = json.loads(checkpoint)
        self.assertEqual(parsed["turns"], 1)
        self.assertEqual(parsed["tool_calls"], 1)
        self.assertEqual(parsed["text"], "")
        self.assertEqual(
            [message["role"] for message in parsed["messages"]],
            ["user", "assistant", "tool"],
        )
        result = await Runtime(model=adapter, max_turns=2).resume(checkpoint)
        self.assertEqual((result.text, result.turns, result.tool_calls), ("done", 2, 1))
        self.assertEqual(adapter.calls, 2)

    async def test_stream_reports_run_failed_code(self):
        events = [
            event async for event in Runtime(model=ResumeAdapter(), max_turns=1).stream("hello")
        ]
        self.assertEqual(events[-1].type, "run_failed")
        self.assertEqual(events[-1].data["code"], "turn_limit")
        self.assertIn("maximum model turns", events[-1].data["message"])

    async def test_sandbox_tool_result_survives_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "resume_tool.py"
            source.write_text(
                "def add(a: int, b: int) -> int:\n"
                "    \"\"\"Add two integers.\"\"\"\n"
                "    return a + b\n",
                encoding="utf-8",
            )
            spec = importlib.util.spec_from_file_location("resume_tool", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            tool = PythonTool.from_function(module.add, import_roots=(directory,))
            adapter = SandboxResumeAdapter()
            with self.assertRaises(RuntimeError) as caught:
                await Runtime(model=adapter, tools=[tool], max_turns=1).run("sum")
            checkpoint = caught.exception.checkpoint
            parsed = json.loads(checkpoint)
            self.assertEqual(parsed["tool_calls"], 1)
            self.assertEqual(parsed["messages"][-1]["role"], "tool")
            self.assertEqual(parsed["messages"][-1]["content"], "5")
            result = await Runtime(model=adapter, tools=[tool], max_turns=2).resume(
                checkpoint
            )
        self.assertEqual((result.text, result.turns, result.tool_calls), ("done", 2, 1))
        self.assertEqual(adapter.calls, 2)

    async def test_resume_rejects_corrupted_and_tampered_checkpoints(self):
        runtime = Runtime(model=ResumeAdapter())
        for bad in (
            "not json",
            json.dumps({"messages": []}),
            json.dumps(
                {"messages": [], "turns": 0, "tool_calls": 0, "text": "", "extra": 1}
            ),
        ):
            with self.assertRaisesRegex(ValueError, "invalid run checkpoint JSON"):
                await runtime.resume(bad)
        tampered = json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "user", "content": "again"},
                ],
                "turns": 0,
                "tool_calls": 0,
                "text": "",
            }
        )
        with self.assertRaisesRegex(RuntimeError, "invalid run checkpoint"):
            await runtime.resume(tampered)


if __name__ == "__main__":
    unittest.main()
