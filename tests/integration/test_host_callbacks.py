import asyncio
from contextvars import ContextVar
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from r_runtime import BudgetExceededError, HostTool, McpServer, ModelEvent, PythonTool, Runtime


class Model:
    def __init__(self, *calls):
        self.calls = calls
        self.catalog = None

    async def stream(self, request):
        self.catalog = request.tools
        if request.messages[-1]["role"] == "user":
            for i, (name, args) in enumerate(self.calls):
                yield ModelEvent.tool_call(str(i), name, json.dumps(args))
        else:
            results = [json.loads(m["content"]) for m in request.messages if m["role"] == "tool"]
            yield ModelEvent.text_delta(json.dumps(results))
        yield ModelEvent.completed()


class HostTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_order_context_and_nonblocking_sync(self):
        context = ContextVar("request")
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()
        host_thread = threading.get_ident()
        order = []

        def sync(value: int):
            loop.call_soon_threadsafe(started.set)
            if not release.wait(3):
                raise RuntimeError("loop blocked")
            order.append(value)
            return [context.get(), threading.get_ident() != host_thread, value]

        async def second():
            await started.wait()
            order.append(2)
            release.set()
            return [context.get(), asyncio.get_running_loop() is loop]

        model = Model(("sync", {"value": 1}), ("second", {}), ("sync", {"value": "wrong"}))
        runtime = Runtime(model=model, tools=(
            HostTool(fn, trusted=True, parallel_safe=True) for fn in [sync, second]
        ))
        context.set("run")
        with patch.dict(os.environ, {"PATH": ""}):
            result = await asyncio.wait_for(runtime.run("test"), 5)
        first, next_result, invalid = json.loads(result.text)
        self.assertEqual(order, [2, 1])
        self.assertEqual(first, ["run", True, 1])
        self.assertEqual(next_result, ["run", True])
        self.assertEqual(invalid["error"]["code"], "tool_error")

    async def test_all_three_sources(self):
        fixture = Path(__file__).resolve().parents[2] / "crates/mcp/tests/fixture.py"
        model = Model(("local", {}), ("worker", {}), ("mcp__docs__echo_it", {"action": "ok"}))
        value = 27
        with tempfile.TemporaryDirectory() as root:
            Path(root, "example.py").write_text("def answer(): return 42\n")
            worker = PythonTool("worker", "example:answer", "Answer", {"type": "object"}, (root,))
            host = HostTool(lambda: value, name="local", trusted=True)
            server = McpServer("docs", sys.executable, (str(fixture),))
            runtime = Runtime(model=model, tools=[worker, host], mcp_servers=[server])
            result = await asyncio.wait_for(runtime.run("test"), 5)
        local, sandbox, remote = json.loads(result.text)
        self.assertEqual((local, sandbox, remote["content"][0]["text"]), (27, 42, "ok"))
        self.assertEqual((result.turns, result.tool_calls), (2, 3))
        with self.assertRaisesRegex(RuntimeError, "duplicate tool name"):
            await Runtime(model=model, tools=[host, host]).run("duplicate")

    async def test_stream_redaction_limits_and_cancellation_code(self):
        class PrivateCanary(Exception):
            pass

        def bad():
            raise PrivateCanary("private-canary")

        def exhausted():
            raise StopIteration("private-canary")

        async def cancelled():
            raise asyncio.CancelledError("private-canary")

        async def failure():
            raise PrivateCanary("private-canary")

        tools = [
            HostTool(bad, trusted=True),
            HostTool(failure, trusted=True),
            HostTool(cancelled, trusted=True),
            HostTool(lambda: "é", name="ok", trusted=True, output_limit_bytes=4),
            HostTool(lambda: "é", name="big", trusted=True, output_limit_bytes=3),
            HostTool(lambda: object(), name="invalid", trusted=True),
            HostTool(exhausted, trusted=True),
        ]
        model = Model(*[(tool.name, {}) for tool in tools])
        runtime = Runtime(model=model, tools=tools, max_concurrency=1)
        async with asyncio.timeout(5):
            events = [event async for event in runtime.stream("test")]
        self.assertNotIn("private-canary", repr(events))
        self.assertNotIn("PrivateCanary", repr(events))
        results = json.loads(events[-1].data["text"])
        finished = [e.data.get("error") for e in events if e.type == "tool_finished"]
        self.assertEqual(results[3], "é")
        self.assertEqual(finished, [r.get("error") if isinstance(r, dict) else None for r in results])
        self.assertEqual([e and e["code"] for e in finished], [
            "tool_error", "tool_error", "tool_cancelled", None, "tool_error", "tool_error", "tool_error",
        ])
        self.assertIn("output_limit_bytes", finished[4]["message"])

    async def test_resume_uses_live_callback_and_current_context(self):
        context = ContextVar("request")
        model = Model(("lookup", {"key": 1}), ("lookup", {"key": 2}))
        host = HostTool(lambda **kwargs: [context.get(), kwargs["key"]], trusted=True,
                        name="lookup", description="Look up a key",
                        input_schema={"type": "object", "required": ["key"]})
        with self.assertRaises(BudgetExceededError) as caught:
            await Runtime(model=model, tools=[host], max_tool_calls=1).run("test")
        self.assertEqual(caught.exception.code, "tool_call_limit")
        self.assertEqual(model.catalog, [{"name": "lookup", "description": "Look up a key",
                                          "parameters": host.input_schema}])
        context.set("current")
        runtime = Runtime(model=model, tools=[host])
        result = await runtime.resume(caught.exception.checkpoint)
        self.assertEqual(json.loads(result.text), [["current", 1], ["current", 2]])

    async def test_async_timeout_cancel_and_stream_close(self):
        for mode in ("timeout", "cancel", "close"):
            with self.subTest(mode=mode):
                started, stopped = asyncio.Event(), asyncio.Event()

                async def slow():
                    started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        stopped.set()

                tool = HostTool(slow, trusted=True, parallel_safe=True,
                                timeout_ms=200 if mode == "timeout" else 30_000)
                runtime = Runtime(model=Model(("slow", {})), tools=[tool])
                async with asyncio.timeout(5):
                    if mode == "close":
                        stream = runtime.stream("test")
                        async for event in stream:
                            if event.type == "tool_started":
                                await started.wait()
                                await stream.aclose()
                                break
                    else:
                        task = asyncio.create_task(runtime.run("test"))
                        await started.wait()
                        if mode == "cancel":
                            task.cancel()
                            with self.assertRaises(asyncio.CancelledError):
                                await task
                        else:
                            result = json.loads((await task).text)
                            self.assertEqual(result[0]["error"]["code"], "tool_timeout")
                    await stopped.wait()

    async def test_timeout_does_not_free_a_running_thread_slot(self):
        release = threading.Event()
        calls = []

        def blocked():
            calls.append(1)
            release.wait(4)

        tool = HostTool(blocked, trusted=True, timeout_ms=200)
        runtime = Runtime(model=Model(("blocked", {}), ("blocked", {})),
                          tools=[tool], max_concurrency=1)
        try:
            async with asyncio.timeout(2):
                results = json.loads((await runtime.run("test")).text)
            self.assertEqual([r["error"]["code"] for r in results], ["tool_timeout"] * 2)
            self.assertEqual(calls, [1])
        finally:
            release.set()

    async def test_parallel_limit_and_context_per_run(self):
        context = ContextVar("caller")
        active = peak = 0
        two = asyncio.Event()

        class Service:
            async def __call__(self, x: int):
                nonlocal active, peak
                active += 1
                peak = max(active, peak)
                if active == 2:
                    two.set()
                await two.wait()
                await asyncio.sleep(0)
                active -= 1
                return [context.get(), x]

        model = Model(*[("service", {"x": i}) for i in range(5)])
        tool = HostTool(Service(), trusted=True, name="service", parallel_safe=True)
        runtime = Runtime(model=model, tools=[tool], max_concurrency=2)

        async def run(tag):
            context.set(tag)
            return json.loads((await runtime.run("test")).text)

        async with asyncio.timeout(5):
            results = await asyncio.gather(run("a"), run("b"))
        self.assertEqual(peak, 2)
        self.assertEqual(results, [[[tag, i] for i in range(5)] for tag in "ab"])

    async def test_sync_callbacks_overlap_without_gil_deadlock(self):
        barrier = threading.Barrier(2, timeout=2)

        def worker(value: int):
            barrier.wait()
            return value

        model = Model(("worker", {"value": 1}), ("worker", {"value": 2}))
        tool = HostTool(worker, trusted=True, parallel_safe=True)
        runtime = Runtime(model=model, tools=[tool], max_concurrency=2)
        async with asyncio.timeout(5):
            result = await runtime.run("test")
        self.assertEqual(json.loads(result.text), [1, 2])

    async def test_async_timeout_frees_capacity_for_next_call(self):
        started, stopped = asyncio.Event(), asyncio.Event()
        calls = 0

        async def flaky():
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            return "recovered"

        tool = HostTool(flaky, trusted=True, timeout_ms=200)
        runtime = Runtime(model=Model(("flaky", {})), tools=[tool], max_concurrency=1)
        async with asyncio.timeout(5):
            first = json.loads((await runtime.run("test")).text)
            await started.wait()
            await stopped.wait()
            second = json.loads((await runtime.run("test")).text)
        self.assertEqual(first[0]["error"]["code"], "tool_timeout")
        self.assertEqual(second, ["recovered"])
        self.assertEqual(calls, 2)

    async def test_cancel_while_queued_for_host_slot_releases_cleanly(self):
        started, release = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()
        queued_calls = []

        def blocked():
            loop.call_soon_threadsafe(started.set)
            release.wait(5)
            return "done"

        def queued():
            queued_calls.append(1)
            return "queued"

        class TwoRunModel:
            def __init__(self):
                self.runs = 0
                self.second = asyncio.Event()

            async def stream(self, request):
                if request.messages[-1]["role"] == "user":
                    self.runs += 1
                    yield ModelEvent.tool_call("0", "blocked" if self.runs == 1 else "queued", "{}")
                else:
                    tool_messages = [m for m in request.messages if m["role"] == "tool"]
                    if self.runs == 1 and len(tool_messages) == 1:
                        self.second.set()
                        yield ModelEvent.tool_call("1", "queued", "{}")
                    else:
                        results = [json.loads(m["content"]) for m in tool_messages]
                        yield ModelEvent.text_delta(json.dumps(results))
                yield ModelEvent.completed()

        model = TwoRunModel()
        tools = [
            HostTool(blocked, trusted=True, timeout_ms=200),
            HostTool(queued, trusted=True, timeout_ms=5000),
        ]
        runtime = Runtime(model=model, tools=tools, max_concurrency=1)
        try:
            async with asyncio.timeout(5):
                task = asyncio.create_task(runtime.run("test"))
                await started.wait()
                await model.second.wait()
                # Let the scheduler dispatch the queued call onto the held host slot.
                await asyncio.sleep(0.1)
                self.assertFalse(task.done())
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertEqual(queued_calls, [])
                release.set()
                result = await runtime.run("test")
            self.assertEqual(json.loads(result.text), ["queued"])
            self.assertEqual(queued_calls, [1])
        finally:
            release.set()

    async def test_cleared_trust_after_registration_does_not_run_callback(self):
        calls = 0

        def callback():
            nonlocal calls
            calls += 1
            return "ran"

        tool = HostTool(callback, trusted=True)
        runtime = Runtime(model=Model(("callback", {})), tools=[tool])
        object.__setattr__(tool, "trusted", False)
        result = await runtime.run("test")
        self.assertEqual(calls, 0)
        self.assertEqual(json.loads(result.text)[0]["error"]["code"], "tool_error")
