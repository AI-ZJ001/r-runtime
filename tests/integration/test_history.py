import unittest

from r_runtime import ModelEvent, Runtime


USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
TWICE = {key: value * 2 for key, value in USAGE.items()}


class HistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_stream_round_trip_and_prompt_override(self):
        class Adapter:
            async def stream(self, request):
                if request.messages[-1]["content"] == "first":
                    yield ModelEvent.text_delta("checking")
                    yield ModelEvent.tool_call("a", "unknown", "{}")
                else:
                    yield ModelEvent.text_delta("answer")
                yield ModelEvent.completed(usage=USAGE)

        runtime = Runtime(model=Adapter(), system_prompt="default")
        first = await runtime.run("first", system_prompt="dynamic")
        self.assertEqual(first.text, "checkinganswer")
        self.assertEqual(first.usage, TWICE)
        self.assertEqual([m["role"] for m in first.messages],
                         ["system", "user", "assistant", "tool", "assistant"])
        events = [event async for event in runtime.stream(
            "second", messages=first.messages, system_prompt="new"
        )]
        self.assertEqual(events[-1].type, "run_completed")
        data = events[-1].data
        self.assertEqual(data["usage"], USAGE)
        self.assertEqual(data["messages"], [
            {"role": "system", "content": "new"}, *first.messages[1:],
            {"role": "user", "content": "second"},
            {"role": "assistant", "content": "answer"},
        ])
        third = await runtime.run("third", messages=data["messages"])
        self.assertEqual(third.messages[0]["content"], "default")
        self.assertEqual(first.messages[0]["content"], "dynamic")
        self.assertEqual((third.text, third.turns, third.tool_calls), ("answer", 1, 0))

    async def test_summary_replaces_old_answer_and_usage_survives_resume(self):
        class Adapter:
            async def stream(self, request):
                if request.max_tokens is not None:
                    yield ModelEvent.text_delta(
                        '{"goal":"g","decisions":"d","tool_results":"r","pending":"p"}'
                    )
                elif request.messages[-1]["role"] == "user":
                    yield ModelEvent.tool_call("b", "unknown", "{}")
                else:
                    yield ModelEvent.text_delta("ok")
                yield ModelEvent.completed(usage=USAGE)

        history = [{"role": "user", "content": "old"},
                   {"role": "assistant", "content": "x" * 1000}]
        runtime = Runtime(model=Adapter(), max_context_tokens=512, max_turns=1)
        with self.assertRaises(RuntimeError) as error:
            await runtime.run("y" * 1100, messages=history)
        result = await Runtime(model=Adapter()).resume(error.exception.checkpoint)
        self.assertEqual(result.usage, {key: value * 3 for key, value in USAGE.items()})
        self.assertTrue(result.messages[1]["content"].startswith("Earlier history"))
        self.assertEqual(result.messages[2]["content"], "y" * 1100)
        self.assertEqual((result.text, result.turns, result.tool_calls), ("ok", 2, 1))

    async def test_window_drops_complete_turns_and_rejects_pending_history(self):
        class Adapter:
            async def stream(self, request):
                yield ModelEvent.text_delta("ok")
                yield ModelEvent.completed()

        runtime = Runtime(model=Adapter(), max_context_tokens=64)
        prior = [
            {"role": "user", "content": "old"},
            {"role": "assistant", "tool_calls": [
                {"id": "a", "name": "unknown", "arguments": "{}"}
            ]},
            {"role": "tool", "tool_call_id": "a", "content": "x" * 500},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "recent"},
            {"role": "assistant", "content": "recent answer"},
        ]
        result = await runtime.run("current", messages=prior)
        self.assertIsNone(result.usage)
        self.assertEqual(result.messages[:-2], prior[-2:])
        system = {"role": "system", "content": "old"}
        for invalid in [prior[:1], prior[:2], prior[:3], prior[1:], [system, system]]:
            with self.assertRaisesRegex(RuntimeError, "message history"):
                await runtime.run("current", messages=invalid)
