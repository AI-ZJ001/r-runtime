import unittest

from r_runtime import ModelEvent, Runtime


class ContextTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_adapter_error_details_stay_private(self):
        class Adapter:
            def stream(self, request):
                raise ValueError("context_length_exceeded: private SDK details")

        with self.assertRaises(RuntimeError) as caught:
            await Runtime(model=Adapter()).run("hello")
        self.assertIn("context length exceeded", str(caught.exception))
        self.assertNotIn("private SDK details", str(caught.exception))
