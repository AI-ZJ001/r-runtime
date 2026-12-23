import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from r_runtime import McpServer, ModelEvent, PythonTool, Runtime, ToolError

FIXTURE = Path(__file__).resolve().parents[2] / "crates/mcp/tests/fixture.py"
ECHO = "mcp__local__echo_it"


def server(**kwargs):
    return McpServer("local", sys.executable, (str(FIXTURE),), **kwargs)


class LocalModel:
    def __init__(self, *calls):
        self.calls = calls
        self.catalogs = []

    async def stream(self, request):
        self.catalogs.append([tool["name"] for tool in request.tools])
        if request.messages[-1]["role"] == "user":
            for i, (name, action) in enumerate(self.calls):
                args = {} if action is None else {"action": action}
                yield ModelEvent.tool_call(str(i), name, json.dumps(args))
        else:
            results = [json.loads(m["content"]) for m in request.messages if m["role"] == "tool"]
            yield ModelEvent.text_delta(json.dumps(results))
        yield ModelEvent.completed()


class McpTests(unittest.IsolatedAsyncioTestCase):
    async def test_approval_covers_mcp_and_sandboxed_python(self):
        seen = []

        async def approve(call):
            seen.append(call["name"])
            return "not permitted"

        with tempfile.TemporaryDirectory() as directory:
            python = PythonTool(name="local_fn", import_path="example:run", description="answer",
                                input_schema={"type": "object"}, import_roots=(directory,))
            runtime = Runtime(
                model=LocalModel((ECHO, "change"), ("local_fn", None)), tools=[python],
                mcp_servers=[server()], before_tool_call=approve,
            )
            result = await runtime.run("test")
        self.assertEqual(seen, [ECHO, "local_fn"])
        self.assertEqual([item["error"]["code"] for item in json.loads(result.text)],
                         ["tool_denied", "tool_denied"])

    async def test_mixed_batch_frozen_until_next_turn(self):
        model = LocalModel((ECHO, "change"), ("local_fn", None), (ECHO, "again"))
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "example.py").write_text("def run(): return 42\n")
            python = PythonTool(name="local_fn", import_path="example:run", description="answer",
                                input_schema={"type": "object"}, import_roots=(directory,))
            runtime = Runtime(model=model, tools=[python], mcp_servers=[
                server(env={"LABEL": "fixture"}, allow_tools=["echo.it", "new", "other"],
                       deny_tools=["other"]),
            ])
            result = await runtime.run("test")
        self.assertEqual(model.catalogs, [["local_fn", ECHO], ["local_fn", "mcp__local__new"]])
        first, answer, second = json.loads(result.text)
        self.assertEqual(answer, 42)
        self.assertEqual(first["content"][0]["text"], "fixture")
        self.assertEqual(second["structuredContent"]["lists"], 1)
        self.assertEqual((result.turns, result.tool_calls), (2, 3))

    async def test_filters_and_validation_apply_even_to_fabricated_calls(self):
        model = LocalModel(("mcp__local__other", "x"), (ECHO, 1))
        runtime = Runtime(model=model, mcp_servers=[server(allow_tools=["echo.it"])])
        missing, invalid = json.loads((await runtime.run("test")).text)
        self.assertEqual(model.catalogs, [[ECHO], [ECHO]])
        self.assertIn("not registered", missing["error"]["message"])
        self.assertIn("schema", invalid["error"]["message"])

    async def test_crash_and_timeout_emit_errors_then_reconnect(self):
        for action, code in [("crash", "tool_error"), ("slow", "tool_timeout")]:
            with self.subTest(action=action):
                model = LocalModel((ECHO, action))
                runtime = Runtime(model=model, mcp_servers=[
                    server(tool_timeouts_ms={"echo.it": 150}),
                ])
                async with asyncio.timeout(5):
                    events = [event async for event in runtime.stream("test")]
                self.assertNotIn("private-canary", repr(events))
                finished = next(event for event in events if event.type == "tool_finished")
                self.assertEqual(finished.data["error"]["code"], code)
                self.assertEqual(json.loads(events[-1].data["text"])[0]["error"]["code"], code)
                model.calls = [(ECHO, "ok")]
                data = json.loads((await runtime.run("test")).text)
                self.assertEqual(data[0]["content"][0]["text"], "ok")

    async def test_asyncio_cancellation_reaps_child(self):
        with tempfile.TemporaryDirectory() as directory:
            started = Path(directory, "started")
            model = LocalModel((ECHO, "slow"))
            runtime = Runtime(model=model, mcp_servers=[server(env={"STARTED": str(started)})])
            async with asyncio.timeout(5):
                task = asyncio.create_task(runtime.run("test"))
                while not started.exists() or not started.read_text():
                    await asyncio.sleep(0.01)
                process = Path("/proc", started.read_text())
                self.assertTrue(process.exists())
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                while process.exists():
                    await asyncio.sleep(0.01)
                model.calls = [(ECHO, "ok")]
                self.assertEqual((await runtime.run("test")).turns, 2)

    async def test_conflict_fails_before_model(self):
        model = LocalModel()
        conflict = PythonTool(name=ECHO, import_path="example:run", description="conflict",
                              import_roots=(str(FIXTURE.parent),), input_schema={"type": "object"})
        with self.assertRaisesRegex(ToolError, "duplicate tool name") as caught:
            await Runtime(model=model, tools=[conflict], mcp_servers=[server()]).run("test")
        self.assertEqual(caught.exception.code, "tool_error")
        self.assertEqual(model.catalogs, [])

    async def test_http_push_refreshes_next_catalog(self):
        peer = await asyncio.create_subprocess_exec(
            sys.executable, str(FIXTURE), "http", stdout=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(8):
                url = (await peer.stdout.readline()).decode().strip().removesuffix("/mcp")
                model = LocalModel((ECHO, "change"))
                runtime = Runtime(model=model, mcp_servers=[
                    McpServer("local", url=url + "/events", timeout_ms=300),
                ])
                result = await runtime.run("test")
                self.assertNotIn("private-canary", result.text)
                self.assertEqual(json.loads(result.text)[0]["content"][0]["text"], "ok")
                model.calls = ()
                while "mcp__local__new" not in model.catalogs[-1]:
                    await asyncio.sleep(0.02)
                    await runtime.run("refresh")
        finally:
            peer.kill()
            await peer.wait()

    async def test_http_timeout_sends_cancellation(self):
        peer = await asyncio.create_subprocess_exec(
            sys.executable, str(FIXTURE), "http", stdout=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(8):
                url = (await peer.stdout.readline()).decode().strip()
                runtime = Runtime(model=LocalModel((ECHO, "slow")), mcp_servers=[
                    McpServer("local", url=url, timeout_ms=300),
                ])
                result = await runtime.run("test")
                self.assertEqual(json.loads(result.text)[0]["error"]["code"], "tool_timeout")
                self.assertEqual(await peer.stdout.readline(), b"cancelled 4\n")
        finally:
            peer.kill()
            await peer.wait()

    async def test_deny_filter_empty_allow_and_tool_name_collision(self):
        for options in ({"deny_tools": ["echo.it"]}, {"allow_tools": []}):
            with self.subTest(options=options):
                model = LocalModel((ECHO, "ok"))
                runtime = Runtime(model=model, mcp_servers=[server(**options)])
                data = json.loads((await runtime.run("test")).text)
                remaining = [] if options.get("allow_tools") == [] else ["mcp__local__other"]
                self.assertEqual(model.catalogs, [remaining, remaining])
                self.assertIn("not registered", data[0]["error"]["message"])
        model = LocalModel()
        runtime = Runtime(model=model, mcp_servers=[
            McpServer("local", sys.executable, (str(FIXTURE), "collision")),
        ])
        with self.assertRaisesRegex(RuntimeError, "MCP tool name"):
            await runtime.run("test")
        self.assertEqual(model.catalogs, [])

    async def test_remote_errors_and_metadata_are_redacted(self):
        for action in ("error", "fail"):
            with self.subTest(action=action):
                model = LocalModel((ECHO, action))
                runtime = Runtime(model=model, mcp_servers=[server()])
                async with asyncio.timeout(5):
                    events = [event async for event in runtime.stream("test")]
                self.assertNotIn("private-canary", repr(events))
                finished = next(event for event in events if event.type == "tool_finished")
                self.assertEqual(finished.data["error"]["code"], "tool_error")
                self.assertNotIn(
                    "private-canary", json.dumps(finished.data["error"])
                )
        model = LocalModel((ECHO, "change"))
        runtime = Runtime(model=model, mcp_servers=[server()])
        result = await runtime.run("test")
        self.assertNotIn("private-canary", result.text)
        first = json.loads(result.text)[0]
        self.assertNotIn("_meta", first)
        self.assertEqual(first["content"][0]["text"], "ok")

    async def test_stdio_child_environment_is_isolated(self):
        with patch.dict(os.environ, {"R_RUNTIME_TEST_SECRET": "host-secret"}):
            model = LocalModel((ECHO, "envcheck"))
            runtime = Runtime(model=model, mcp_servers=[server(env={"LABEL": "isolated"})])
            result = await runtime.run("test")
        self.assertNotIn("host-secret", result.text)
        first = json.loads(result.text)[0]
        info = json.loads(first["content"][0]["text"])
        self.assertLessEqual(set(info["keys"]), {"LABEL", "PATH", "LC_CTYPE"})
        self.assertEqual(info["label"], "isolated")
        self.assertEqual(info["path"], "/usr/local/bin:/usr/bin:/bin")

    async def test_timeout_and_crash_reap_stdio_child(self):
        for action, code in (("crash", "tool_error"), ("slow", "tool_timeout")):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as directory:
                started = Path(directory, "started")
                model = LocalModel((ECHO, action))
                runtime = Runtime(model=model, mcp_servers=[
                    server(env={"STARTED": str(started)}, tool_timeouts_ms={"echo.it": 250}),
                ])
                async with asyncio.timeout(5):
                    result = await runtime.run("test")
                data = json.loads(result.text)
                self.assertEqual(data[0]["error"]["code"], code)
                pid = started.read_text()
                self.assertTrue(pid)
                process = Path("/proc", pid)
                for _ in range(300):
                    if not process.exists():
                        break
                    await asyncio.sleep(0.01)
                self.assertFalse(process.exists(), f"child PID {pid} was not reaped")
                model.calls = [(ECHO, "ok")]
                self.assertEqual((await runtime.run("test")).turns, 2)

    async def test_server_filters_prevent_connection(self):
        blocked = McpServer("blocked", "/definitely/missing/mcp-binary")
        for kwargs in ({"deny_mcp_servers": ["blocked"]}, {"allow_mcp_servers": ["local"]}):
            with self.subTest(kwargs=kwargs):
                model = LocalModel()
                runtime = Runtime(model=model, mcp_servers=[server(), blocked], **kwargs)
                await runtime.run("test")
                self.assertEqual(model.catalogs, [[ECHO, "mcp__local__other"]])

    async def test_discovery_timeout_fails_before_model(self):
        model = LocalModel()
        runtime = Runtime(model=model, mcp_servers=[
            McpServer("local", sys.executable, (str(FIXTURE), "hang"), discovery_timeout_ms=150),
        ])
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            async with asyncio.timeout(5):
                await runtime.run("test")
        self.assertEqual(model.catalogs, [])

    async def test_aclose_and_context_manager_reap_stdio_and_close_http(self):
        model = LocalModel((ECHO, "pid"))
        async with Runtime(model=model, mcp_servers=[server()]) as runtime:
            result = await runtime.run("test")
            pid = json.loads(result.text)[0]["content"][0]["text"]
            process = Path("/proc", pid)
            self.assertTrue(process.exists())
        self.assertFalse(process.exists(), f"MCP stdio child PID {pid} was not reaped on aclose")
        await runtime.aclose()

        peer = await asyncio.create_subprocess_exec(
            sys.executable, str(FIXTURE), "http", stdout=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(8):
                url = (await peer.stdout.readline()).decode().strip().removesuffix("/mcp")
                async with Runtime(
                    model=LocalModel((ECHO, "ok")),
                    mcp_servers=[McpServer("local", url=url + "/events", timeout_ms=300)],
                ) as http_runtime:
                    result = await http_runtime.run("test")
                    self.assertEqual(json.loads(result.text)[0]["content"][0]["text"], "ok")
                await http_runtime.aclose()
        finally:
            peer.kill()
            await peer.wait()
