import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from r_runtime import Runtime


class LocalProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_keyless_stream_bypasses_proxy_and_separates_reasoning(self):
        requests = []

        async def serve(reader, writer):
            headers = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
            size = int(headers.split("content-length:", 1)[1].splitlines()[0])
            requests.append((headers, json.loads(await reader.readexactly(size))))
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                b'data: {"choices":[{"delta":{"reasoning_content":"private-thought"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}\n\n'
                b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":5,"total_tokens":8}}\n\n'
                b"data: [DONE]\n\n"
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            with tempfile.TemporaryDirectory() as root, patch.dict(
                os.environ,
                OPENAI_BASE_URL=f"http://127.0.0.1:{port}/v1",
                http_proxy="http://127.0.0.1:1",
                HTTP_PROXY="http://127.0.0.1:1",
                no_proxy="",
                NO_PROXY="",
            ):
                os.environ.pop("OPENAI_API_KEY", None)
                log = Path(root, "events.jsonl")
                runtime = Runtime(
                    provider="openai", model="local", include_usage=True, event_log=str(log)
                )
                events = [event async for event in runtime.stream("prompt")]
                self.assertNotIn("private-thought", log.read_text())
                os.environ["OPENAI_API_KEY"] = ""
                result = await Runtime(provider="openai", model="local").run("prompt")

        self.assertEqual(len(requests), 2)
        for headers, body in requests:
            self.assertTrue(headers.startswith("post /v1/chat/completions "))
            self.assertNotIn("authorization:", headers)
            self.assertEqual(body["model"], "local")
        self.assertEqual(requests[0][1]["stream_options"], {"include_usage": True})
        self.assertNotIn("stream_options", requests[1][1])
        self.assertEqual(
            [event.data["text"] for event in events if event.type == "reasoning_delta"],
            ["private-thought"],
        )
        self.assertEqual(events[-1].type, "run_completed")
        self.assertEqual(events[-1].data["usage"]["total_tokens"], 8)
        self.assertEqual(result.text, "answer")
        self.assertNotIn("private-thought", str(result.messages))

    def test_remote_endpoint_requires_key(self):
        with patch.dict(os.environ, OPENAI_API_KEY="", OPENAI_BASE_URL="https://example.org/v1"):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                Runtime(provider="openai", model="remote")
