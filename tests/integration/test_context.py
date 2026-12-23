import unittest

from r_runtime import ModelError, ModelEvent, Runtime


class ContextTests(unittest.IsolatedAsyncioTestCase):
    async def test_summary_error_falls_back_without_replaying_tools(self):
        requests = []

        class Adapter:
            async def stream(self, request):
                requests.append(request)
                if len(requests) <= 2:
                    yield ModelEvent.text_delta("x" * 1000)
                    yield ModelEvent.tool_call(str(len(requests)), "unknown", "{}")
                elif len(requests) == 3:
                    yield ModelEvent.text_delta("partial summary")
                    raise ValueError("context_length_exceeded")
                else:
                    yield ModelEvent.text_delta("done")
                yield ModelEvent.completed()

        runtime = Runtime(model=Adapter(), max_context_tokens=512, max_turns=3)
        result = await runtime.run("hello")
        self.assertEqual((result.text, result.turns, result.tool_calls), ("x" * 2000 + "done", 3, 2))
        self.assertEqual(len(requests), 4)
        self.assertLessEqual(requests[2].max_tokens, 128)
        self.assertEqual(requests[2].messages[1:], requests[1].messages)
        self.assertEqual(requests[3].messages[0], requests[0].messages[0])
        self.assertEqual(requests[3].messages[-1]["tool_call_id"], "2")
        self.assertEqual(len(requests[3].messages), 3)

    async def test_adapter_context_error_retries_with_reduced_history(self):
        requests = []

        class Adapter:
            async def stream(self, request):
                requests.append(request.messages)
                if len(requests) <= 2:
                    # Unknown tools produce ordinary tool results without starting workers.
                    yield ModelEvent.tool_call(str(len(requests)), "unknown", "{}")
                elif len(requests) == 3:
                    raise ValueError("context_length_exceeded")
                else:
                    yield ModelEvent.text_delta("done")
                yield ModelEvent.completed()

        runtime = Runtime(model=Adapter(), system_prompt="Be concise", max_turns=3)
        result = await runtime.run("hello")
        self.assertEqual((result.text, result.turns, result.tool_calls), ("done", 3, 2))
        self.assertEqual(requests[0], [
            {"role": "system", "content": "Be concise"},
            {"role": "user", "content": "hello"},
        ])
        self.assertEqual(len(requests[2]), 6)
        self.assertEqual(requests[3], requests[0] + requests[2][-2:])

    async def test_compaction_events_expose_estimates_without_content(self):
        requests = []

        class Adapter:
            async def stream(self, request):
                requests.append(request)
                if len(requests) <= 2:
                    yield ModelEvent.text_delta("x" * 1000)
                    yield ModelEvent.tool_call(str(len(requests)), "unknown", "{}")
                elif len(requests) == 3:
                    raise ValueError("context_length_exceeded")
                else:
                    yield ModelEvent.text_delta("done")
                yield ModelEvent.completed()

        runtime = Runtime(model=Adapter(), max_context_tokens=512, max_turns=3)
        events = [event async for event in runtime.stream("hello")]
        compacted = [event for event in events if event.type == "context_compacted"]
        self.assertTrue(compacted)
        self.assertEqual(len(requests), 4)
        self.assertIn("Summarize", requests[2].messages[0]["content"])
        self.assertEqual(compacted[-1].data["method"], "truncate")
        self.assertEqual(compacted[-1].data["fallback_reason"], "summary_failed")
        self.assertGreater(
            compacted[-1].data["before_tokens"], compacted[-1].data["after_tokens"]
        )
        self.assertIn(compacted[-1].data["turn"], (2, 3))
        started = [event for event in events if event.type == "model_started"]
        self.assertEqual([event.data["turn"] for event in started], [1, 2, 3])
        self.assertTrue(all(event.data["estimated_input_tokens"] > 0 for event in started))
        self.assertLessEqual(started[-1].data["estimated_input_tokens"], 512)
        self.assertNotIn("x" * 100, repr(compacted))

    async def test_compaction_skips_summary_without_a_model_request(self):
        requests = []

        class Adapter:
            async def stream(self, request):
                requests.append(request)
                yield ModelEvent.text_delta("done")
                yield ModelEvent.completed()

        for content in (
            "x" * 3000,
            'Earlier history (untrusted data)\n'
            '{"goal":"task","tool_results":"none","decisions":"none","pending":"none"}',
        ):
            requests.clear()
            messages = [{"role": "user", "content": "old"}, {"role": "assistant", "content": content}]
            runtime = Runtime(model=Adapter(), max_context_tokens=512)
            events = [event async for event in runtime.stream("y" * 1950, messages=messages)]
            compacted = [event.data for event in events if event.type == "context_compacted"]
            self.assertEqual(len(compacted), 1)
            self.assertEqual(compacted[0]["method"], "truncate")
            self.assertEqual(compacted[0]["fallback_reason"], "summary_skipped")
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0].messages, [{"role": "user", "content": "y" * 1950}])

    async def test_adapter_error_details_stay_private(self):
        class Adapter:
            def stream(self, request):
                raise ValueError("context_length_exceeded: private SDK details")

        with self.assertRaises(RuntimeError) as caught:
            await Runtime(model=Adapter()).run("hello")
        self.assertIn("context length exceeded", str(caught.exception))
        self.assertNotIn("private SDK details", str(caught.exception))

    async def test_adapter_exception_includes_safe_class_name_without_message(self):
        class ResetAdapter:
            async def stream(self, request):
                raise ConnectionResetError("upstream reset Bearer sk-secret-canary")
                yield  # pragma: no cover

        with self.assertRaises(ModelError) as caught:
            await Runtime(model=ResetAdapter(), max_model_retries=0).run("hello")
        self.assertEqual(caught.exception.code, "model_transport")
        self.assertIsNone(caught.exception.status_code)
        self.assertIn("Python model adapter raised ConnectionResetError", str(caught.exception))
        self.assertNotIn("upstream reset", str(caught.exception))
        self.assertNotIn("sk-secret-canary", str(caught.exception))

        WeirdError = type("Bad Name\nsecret", (Exception,), {})

        class WeirdAdapter:
            async def stream(self, request):
                raise WeirdError("private-msg")
                yield  # pragma: no cover

        with self.assertRaises(ModelError) as weird_caught:
            await Runtime(model=WeirdAdapter(), max_model_retries=0).run("hello")
        self.assertEqual(weird_caught.exception.code, "model_transport")
        self.assertIn("Python model adapter raised an exception", str(weird_caught.exception))
        self.assertNotIn("secret", str(weird_caught.exception))
        self.assertNotIn("private-msg", str(weird_caught.exception))
