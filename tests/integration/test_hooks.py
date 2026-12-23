import asyncio
import json
import unittest

from r_runtime import HostTool, ModelEvent, Runtime


class Calls:
    def __init__(self, *values):
        self.values = values

    async def stream(self, request):
        if request.messages[-1]["role"] == "user":
            for i, value in enumerate(self.values):
                yield ModelEvent.tool_call(str(i), "work", json.dumps({"value": value}))
        else:
            outputs = [
                json.loads(m["content"]) for m in request.messages if m["role"] == "tool"
            ]
            yield ModelEvent.text_delta(json.dumps(outputs))
        yield ModelEvent.completed()


class HookTests(unittest.IsolatedAsyncioTestCase):
    async def test_approval_outside_timeout_denial_and_validation(self):
        approvals, executed, seen = [], [], []

        async def work(value: int):
            executed.append(value)
            return {"ok": value}

        async def approve(call):
            value = call["arguments"]["value"]
            approvals.append(value)
            if value == 1:
                await asyncio.sleep(0.35)
                call["arguments"]["value"] = 9
                return True
            if value == 2:
                return "review declined"
            if value == 3:
                return False
            if value == 4:
                raise ValueError("private-canary")
            if value == 5:
                return None
            return {"unexpected": True}

        async def audit(call):
            seen.append(call)
            if call["output"]:
                raise ValueError("private-canary")

        runtime = Runtime(
            model=Calls(1, 2, 3, 4, 5, 6, "invalid"),
            tools=[HostTool(work, trusted=True, timeout_ms=250)],
            before_tool_call=approve, after_tool_call=audit,
        )
        events = [event async for event in runtime.stream("test")]
        self.assertNotIn("private-canary", repr(events))
        results = json.loads(events[-1].data["text"])
        self.assertEqual(approvals, [1, 2, 3, 4, 5, 6])
        self.assertEqual(executed, [1])
        self.assertEqual(results[0], {"ok": 1})
        self.assertIn("review declined", results[1]["error"]["message"])
        self.assertEqual([r["error"]["code"] for r in results[1:]],
                         ["tool_denied"] * 5 + ["tool_error"])
        self.assertEqual(len(seen), 6)
        self.assertEqual(seen[0]["arguments"], {"value": 1})
        self.assertEqual(seen[0]["output"], results[0])
        self.assertIsNone(seen[0]["error"])
        self.assertEqual(seen[1]["error"], results[1]["error"])
        self.assertIsNone(seen[1]["output"])
        self.assertEqual(seen[1]["duration_ms"], 0)

    async def test_stream_finishes_immediately_and_model_keeps_request_order(self):
        for parallel in (True, False):
            with self.subTest(parallel=parallel):
                release = asyncio.Event()
                slow = 1 if parallel else 2

                async def work(value: int):
                    if value == slow:
                        await release.wait()
                    return value

                runtime = Runtime(
                    model=Calls(1, 2),
                    tools=[HostTool(work, trusted=True, parallel_safe=parallel)],
                )
                started, finished = {}, []
                async with asyncio.timeout(5):
                    async for event in runtime.stream("test"):
                        data = event.data
                        if event.type == "tool_started":
                            started[data["tool_call_id"]] = data["arguments"]
                        elif event.type == "tool_finished":
                            finished.append(data["output"])
                            release.set()
                        elif event.type == "run_completed":
                            self.assertEqual(json.loads(data["text"]), [1, 2])
                self.assertEqual(started, {"0": {"value": 1}, "1": {"value": 2}})
                self.assertEqual(finished, [2, 1] if parallel else [1, 2])

    async def test_pending_hook_cancelled_on_task_cancel_and_stream_close(self):
        for before in (True, False):
            for close in (True, False):
                with self.subTest(before=before, close=close):
                    started, stopped = asyncio.Event(), asyncio.Event()
                    ran = []

                    async def work(value: int):
                        ran.append(value)

                    async def wait(call):
                        started.set()
                        try:
                            await asyncio.Event().wait()
                        finally:
                            stopped.set()

                    runtime = Runtime(
                        model=Calls(1),
                        tools=[HostTool(work, trusted=True, parallel_safe=True)],
                        before_tool_call=wait if before else None,
                        after_tool_call=None if before else wait,
                    )
                    async with asyncio.timeout(5):
                        if close:
                            stream = runtime.stream("test")
                            async for event in stream:
                                if event.type == "tool_started":
                                    await started.wait()
                                    await stream.aclose()
                                    break
                        else:
                            task = asyncio.create_task(runtime.run("test"))
                            await started.wait()
                            task.cancel()
                            with self.assertRaises(asyncio.CancelledError):
                                await task
                        await stopped.wait()
                    self.assertEqual(ran, [] if before else [1])
