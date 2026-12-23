import asyncio
import json
import os
import unittest
from unittest.mock import patch

from r_runtime import HostTool, ModelError, Runtime


async def _read_http_request(reader):
    raw_headers = (await reader.readuntil(b"\r\n\r\n")).decode()
    lines = raw_headers.split("\r\n")
    request_line = lines[0]
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            name, value = line.split(":", 1)
            headers[name.strip().lower()] = value.strip()
    size = int(headers.get("content-length", "0"))
    body = json.loads(await reader.readexactly(size)) if size else None
    return request_line, headers, body


class NativeProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_anthropic_streams_text_reasoning_tool_calls_and_usage(self):
        requests = []

        async def serve(reader, writer):
            req_line, headers, body = await _read_http_request(reader)
            requests.append((req_line, headers, body))
            if len(requests) == 1:
                sse = (
                    "event: message_start\n"
                    'data: {"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":14,"output_tokens":1}}}\n\n'
                    "event: content_block_start\n"
                    'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
                    "event: content_block_delta\n"
                    'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"need add"}}\n\n'
                    "event: content_block_stop\n"
                    'data: {"type":"content_block_stop","index":0}\n\n'
                    "event: content_block_start\n"
                    'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"add","input":{}}}\n\n'
                    "event: content_block_delta\n"
                    'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"a\\":2,"}}\n\n'
                    "event: content_block_delta\n"
                    'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\\"b\\":3}"}}\n\n'
                    "event: content_block_stop\n"
                    'data: {"type":"content_block_stop","index":1}\n\n'
                    "event: message_delta\n"
                    'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":11}}\n\n'
                    "event: message_stop\n"
                    'data: {"type":"message_stop"}\n\n'
                ).encode()
            else:
                sse = (
                    "event: message_start\n"
                    'data: {"type":"message_start","message":{"id":"msg_2","usage":{"input_tokens":20,"output_tokens":1}}}\n\n'
                    "event: content_block_start\n"
                    'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                    "event: content_block_delta\n"
                    'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Sum is "}}\n\n'
                    "event: content_block_delta\n"
                    'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"5."}}\n\n'
                    "event: content_block_stop\n"
                    'data: {"type":"content_block_stop","index":0}\n\n'
                    "event: message_delta\n"
                    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":6}}\n\n'
                    "event: message_stop\n"
                    'data: {"type":"message_stop"}\n\n'
                ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                + f"Content-Length: {len(sse)}\r\nConnection: close\r\n\r\n".encode()
                + sse
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        def add(a: int, b: int) -> int:
            return a + b

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            with patch.dict(os.environ, clear=True):
                runtime = Runtime(
                    provider="anthropic",
                    base_url=f"http://127.0.0.1:{port}",
                    api_key="anthropic-test-key",
                    system_prompt="Be helpful.",
                    max_tokens=512,
                    tools=[HostTool(add, trusted=True)],
                )
                events = [event async for event in runtime.stream("Add 2 and 3")]

        self.assertEqual(len(requests), 2)
        req_line, headers, body = requests[0]
        self.assertTrue(req_line.startswith("POST /v1/messages "))
        self.assertEqual(headers["x-api-key"], "anthropic-test-key")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")
        self.assertEqual(body["model"], "claude-sonnet-4-5")
        self.assertEqual(body["system"], "Be helpful.")
        self.assertEqual(body["max_tokens"], 512)
        self.assertTrue(body["stream"])
        self.assertEqual(body["tools"][0]["name"], "add")
        self.assertIn("input_schema", body["tools"][0])

        _, _, second_body = requests[1]
        self.assertEqual(second_body["messages"][-1]["role"], "user")
        tool_result_block = second_body["messages"][-1]["content"][0]
        self.assertEqual(tool_result_block["type"], "tool_result")
        self.assertEqual(tool_result_block["tool_use_id"], "toolu_1")
        self.assertEqual(json.loads(tool_result_block["content"]), 5)

        self.assertEqual(
            [e.data["text"] for e in events if e.type == "reasoning_delta"],
            ["need add"],
        )
        self.assertEqual(
            "".join(e.data["text"] for e in events if e.type == "text_delta"),
            "Sum is 5.",
        )
        self.assertEqual(events[-1].type, "run_completed")
        self.assertEqual(events[-1].data["usage"]["prompt_tokens"], 34)
        self.assertEqual(events[-1].data["usage"]["completion_tokens"], 17)
        self.assertEqual(events[-1].data["usage"]["total_tokens"], 51)

    async def test_anthropic_http_error_redacts_key_and_reports_status(self):
        key = "distinctive-anthropic-secret"
        payload = json.dumps({"type": "error", "error": {"message": f"bad key {key}"}}).encode()

        async def serve(reader, writer):
            await _read_http_request(reader)
            writer.write(
                b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
                + payload
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            with patch.dict(os.environ, clear=True):
                with self.assertRaises(ModelError) as caught:
                    await Runtime(
                        provider="anthropic",
                        base_url=f"http://127.0.0.1:{port}",
                        api_key=key,
                        max_model_retries=0,
                    ).run("hello")

        self.assertEqual(caught.exception.code, "model_http")
        self.assertEqual(caught.exception.status_code, 401)
        self.assertNotIn(key, str(caught.exception))

    async def test_gemini_streams_text_reasoning_tool_calls_and_usage(self):
        requests = []

        async def serve(reader, writer):
            req_line, headers, body = await _read_http_request(reader)
            requests.append((req_line, headers, body))
            if len(requests) == 1:
                sse = (
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"compute sum","thought":true}]}}]}\n\n'
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"add","args":{"a":2,"b":3}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":8,"totalTokenCount":20}}\n\n'
                ).encode()
            else:
                sse = (
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Sum is "}]}}]}\n\n'
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"5."}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":18,"candidatesTokenCount":5,"totalTokenCount":23}}\n\n'
                ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                + f"Content-Length: {len(sse)}\r\nConnection: close\r\n\r\n".encode()
                + sse
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        def add(a: int, b: int) -> int:
            return a + b

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            with patch.dict(os.environ, clear=True):
                runtime = Runtime(
                    provider="gemini",
                    base_url=f"http://127.0.0.1:{port}",
                    api_key="gemini-test-key",
                    system_prompt="Be concise.",
                    temperature=0.2,
                    max_tokens=256,
                    tools=[HostTool(add, trusted=True)],
                )
                events = [event async for event in runtime.stream("Add 2 and 3")]

        self.assertEqual(len(requests), 2)
        req_line, headers, body = requests[0]
        self.assertTrue(
            req_line.startswith(
                "POST /v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse "
            )
        )
        self.assertNotIn("gemini-test-key", req_line)
        self.assertEqual(headers["x-goog-api-key"], "gemini-test-key")
        self.assertEqual(body["systemInstruction"]["parts"][0]["text"], "Be concise.")
        self.assertAlmostEqual(body["generationConfig"]["temperature"], 0.2, places=5)
        self.assertEqual(body["generationConfig"]["maxOutputTokens"], 256)
        self.assertEqual(body["tools"][0]["functionDeclarations"][0]["name"], "add")

        _, _, second_body = requests[1]
        self.assertEqual(second_body["contents"][-1]["role"], "user")
        fn_resp = second_body["contents"][-1]["parts"][0]["functionResponse"]
        self.assertEqual(fn_resp["name"], "add")
        self.assertEqual(json.loads(fn_resp["response"]["result"]), 5)

        self.assertEqual(
            [e.data["text"] for e in events if e.type == "reasoning_delta"],
            ["compute sum"],
        )
        self.assertEqual(
            "".join(e.data["text"] for e in events if e.type == "text_delta"),
            "Sum is 5.",
        )
        self.assertEqual(events[-1].type, "run_completed")
        self.assertEqual(events[-1].data["usage"]["prompt_tokens"], 30)
        self.assertEqual(events[-1].data["usage"]["completion_tokens"], 13)
        self.assertEqual(events[-1].data["usage"]["total_tokens"], 43)

    async def test_gemini_http_error_redacts_key_and_reports_status(self):
        key = "distinctive-gemini-secret"
        payload = json.dumps({"error": {"code": 403, "message": f"denied {key}"}}).encode()

        async def serve(reader, writer):
            await _read_http_request(reader)
            writer.write(
                b"HTTP/1.1 403 Forbidden\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode()
                + payload
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            with patch.dict(os.environ, clear=True):
                with self.assertRaises(ModelError) as caught:
                    await Runtime(
                        provider="gemini",
                        base_url=f"http://127.0.0.1:{port}",
                        api_key=key,
                        max_model_retries=0,
                    ).run("hello")

        self.assertEqual(caught.exception.code, "model_http")
        self.assertEqual(caught.exception.status_code, 403)
        self.assertNotIn(key, str(caught.exception))

    async def test_keyless_loopback_bypasses_proxy_for_anthropic_and_gemini(self):
        seen = []

        async def serve(reader, writer):
            req_line, headers, _ = await _read_http_request(reader)
            seen.append((req_line, headers))
            if "/v1/messages" in req_line:
                sse = (
                    'data: {"type":"message_start","message":{"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
                    'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok-a"}}\n\n'
                    'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n'
                    'data: {"type":"message_stop"}\n\n'
                ).encode()
            else:
                sse = (
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"ok-g"}]},"finishReason":"STOP"}]}\n\n'
                ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                + f"Content-Length: {len(sse)}\r\nConnection: close\r\n\r\n".encode()
                + sse
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            with patch.dict(
                os.environ,
                {
                    "http_proxy": "http://127.0.0.1:1",
                    "HTTP_PROXY": "http://127.0.0.1:1",
                    "no_proxy": "",
                    "NO_PROXY": "",
                },
                clear=True,
            ):
                res_a = await Runtime(provider="anthropic", base_url=url, api_key="").run("hi")
                res_g = await Runtime(provider="gemini", base_url=url, api_key="").run("hi")

        self.assertEqual(res_a.text, "ok-a")
        self.assertEqual(res_g.text, "ok-g")
        self.assertNotIn("x-api-key", seen[0][1])
        self.assertNotIn("x-goog-api-key", seen[1][1])

    def test_missing_api_key_raises_configuration_error(self):
        for provider, env_var in (
            ("anthropic", "ANTHROPIC_API_KEY"),
            ("gemini", "GEMINI_API_KEY"),
        ):
            with self.subTest(provider=provider, mode="default_remote"):
                with patch.dict(os.environ, clear=True):
                    with self.assertRaisesRegex(ModelError, env_var) as caught:
                        Runtime(provider=provider)
                    self.assertEqual(caught.exception.code, "model_configuration")
                    self.assertIsNone(caught.exception.status_code)

            with self.subTest(provider=provider, mode="explicit_remote"):
                with patch.dict(os.environ, clear=True):
                    with self.assertRaisesRegex(ModelError, env_var) as caught:
                        Runtime(provider=provider, base_url="https://example.org", api_key="")
                    self.assertEqual(caught.exception.code, "model_configuration")
                    self.assertIsNone(caught.exception.status_code)


if __name__ == "__main__":
    unittest.main()
