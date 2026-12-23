import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from r_runtime import ModelEvent, Runtime


class ConcurrentRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_multiple_runs_overlap_in_one_runtime(self):
        class BarrierModel:
            def __init__(self):
                self.active = 0
                self.release = asyncio.Event()

            async def stream(self, request):
                self.active += 1
                if self.active == 2:
                    self.release.set()
                await asyncio.wait_for(self.release.wait(), 2)
                yield ModelEvent.text_delta(request.messages[-1]["content"])
                yield ModelEvent.completed()

        runtime = Runtime(model=BarrierModel())
        first, second = await asyncio.gather(runtime.run("one"), runtime.run("two"))
        self.assertEqual((first.text, second.text), ("one", "two"))

    async def test_event_log_is_redacted_jsonl(self):
        class TextModel:
            async def stream(self, request):
                yield ModelEvent.text_delta("secret-token-value")
                yield ModelEvent.completed()

        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root, "events.jsonl"))
            runtime = Runtime(model=TextModel(), event_log=path)
            result = await runtime.run("prompt-secret")
            self.assertEqual(result.text, "secret-token-value")
            lines = [json.loads(line) for line in Path(path).read_text().splitlines()]
            self.assertTrue(any(item.get("type") == "run_completed" for item in lines))
            raw = Path(path).read_text()
            self.assertNotIn("secret-token-value", raw)
            self.assertNotIn("prompt-secret", raw)
            self.assertTrue(any("text_chars" in item for item in lines))
