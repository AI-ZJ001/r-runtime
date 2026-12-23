import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from r_runtime import ModelError, Runtime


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
                url = os.environ.pop("OPENAI_BASE_URL")
                os.environ.pop("OPENAI_API_KEY")
                await Runtime(provider="openai", model="local", base_url=url).run("prompt")
                os.environ["OPENAI_API_KEY"] = "unused-environment-key"
                await Runtime(provider="openai", model="local", base_url=url, api_key="").run("prompt")

        self.assertEqual(len(requests), 4)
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

    async def test_connection_overrides_are_per_runtime_and_apply_to_each_fallback(self):
        requests = []

        async def serve(reader, writer):
            headers = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
            size = int(headers.split("content-length:", 1)[1].splitlines()[0])
            body = json.loads(await reader.readexactly(size))
            requests.append((headers, body))
            if body["model"] == "first":
                writer.write(b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            else:
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
                    b'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
                    b"data: [DONE]\n\n"
                )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, clear=True):
                log = Path(root, "events.jsonl")
                key = "distinctive-dummy-credential"
                first = Runtime(
                    provider=[("openai", "first"), ("deepseek", "second")],
                    base_url=url + "/a", api_key=key, event_log=str(log), max_model_retries=0,
                )
                second = Runtime(
                    provider="openai", model="third", base_url=url + "/b/", api_key="other-key",
                )
                events = [event async for event in first.stream("prompt")]
                self.assertEqual(events[-1].type, "run_completed")
                self.assertEqual((await second.run("prompt")).text, "ok")
                self.assertIn("model_started", log.read_text())
                self.assertNotIn(key, log.read_text())
                self.assertNotIn(key, repr(events))
                self.assertNotIn(key, repr(first))
                self.assertNotIn("OPENAI_API_KEY", os.environ)
                self.assertNotIn("DEEPSEEK_BASE_URL", os.environ)

        self.assertEqual([body["model"] for _, body in requests], ["first", "second", "third"])
        self.assertEqual(requests[1][1]["thinking"], {"type": "disabled"})
        for (headers, body), path, expected in zip(requests, ("a", "a", "b"), (key, key, "other-key")):
            self.assertTrue(headers.startswith(f"post /{path}/chat/completions "))
            self.assertIn(f"authorization: bearer {expected}\r\n", headers)
            self.assertNotIn(expected, repr(body))

    async def test_http_failure_raises_model_error_with_status(self):
        key = "distinctive-dummy-credential"
        body = json.dumps({"error": {"message": f"rejected {key}"}}).encode()

        async def serve(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            writer.write(
                b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            with patch.dict(
                os.environ,
                OPENAI_BASE_URL="http://127.0.0.1:1/wrong",
                OPENAI_API_KEY="unused-key",
            ):
                with self.assertRaises(ModelError) as caught:
                    await Runtime(
                        provider="openai", model="local", max_model_retries=0,
                        base_url=f"http://127.0.0.1:{port}/v1", api_key=key,
                    ).run("prompt")
        self.assertNotIn(key, str(caught.exception))
        self.assertIsInstance(caught.exception, RuntimeError)
        self.assertEqual(caught.exception.code, "model_http")
        self.assertEqual(caught.exception.status_code, 401)
        self.assertIn("HTTP 401", str(caught.exception))

    def test_remote_endpoint_requires_key(self):
        with patch.dict(os.environ, OPENAI_API_KEY="", OPENAI_BASE_URL="https://example.org/v1"):
            for options in ({"provider": "openai", "model": "remote"},
                            {"provider": [("openai", "remote")]}):
                with self.assertRaisesRegex(ModelError, "OPENAI_API_KEY") as caught:
                    Runtime(**options)
                self.assertIsInstance(caught.exception, RuntimeError)
                self.assertEqual(caught.exception.code, "model_configuration")
                self.assertIsNone(caught.exception.status_code)

    def test_invalid_native_base_url_is_a_configuration_error(self):
        key = "distinctive-dummy-credential"
        for provider in ("openai", "deepseek"):
            for url in ("", "http://", "invalid", "file:///tmp", "http://host:0", "https://user:pass@host"):
                with self.subTest(provider=provider, url=url), self.assertRaises(ModelError) as caught:
                    Runtime(provider=provider, model="x", base_url=url, api_key=key)
                self.assertEqual(caught.exception.code, "model_configuration")
                self.assertIsNone(caught.exception.status_code)
                self.assertNotIn(key, str(caught.exception))
