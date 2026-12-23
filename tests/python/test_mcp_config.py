import json
import unittest
from unittest.mock import patch

import r_runtime
from r_runtime import McpServer, Runtime


class McpConfigTests(unittest.TestCase):
    def test_validates_transport_name_filters_and_timeouts(self):
        for options in ({}, {"command": "x", "url": "https://example.org"},
                        {"url": "file:///tmp/test"}, {"url": "http://user@host"},
                        {"url": "http://user:pass@host"}, {"url": "ftp://host"},
                        {"url": "https://host/path#fragment"}, {"url": "http://host:0"},
                        {"url": "http://host", "args": ["arg"]}, {"command": ""},
                        {"command": "   "}, {"command": "x\0y"},
                        {"command": "x", "timeout_ms": 0},
                        {"command": "x", "timeout_ms": True},
                        {"command": "x", "discovery_timeout_ms": 0},
                        {"command": "x", "discovery_timeout_ms": 600001},
                        {"command": "x", "args": "arg"},
                        {"command": "x", "args": ["bad\0arg"]},
                        {"command": "x", "env": {"A=B": "v"}},
                        {"command": "x", "env": {"A": "bad\0value"}},
                        {"command": "x", "env": {"A": 1}},
                        {"command": "x", "allow_tools": "all"},
                        {"command": "x", "allow_tools": [1]},
                        {"command": "x", "deny_tools": "all"},
                        {"command": "x", "parallel_safe_tools": "one"},
                        {"command": "x", "parallel_safe_tools": ["bad\0name"]},
                        {"command": "x", "tool_timeouts_ms": {"one": 600001}},
                        {"command": "x", "tool_timeouts_ms": {"one": 0}},
                        {"command": "x", "tool_timeouts_ms": {"one": True}},
                        {"command": "x", "tool_timeouts_ms": {1: 100}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                McpServer("test", **options)
        for name in ("", "a__b", "a/b", "a" * 121):
            with self.assertRaises(ValueError):
                McpServer(name, "test")

    def test_names_must_be_nonblank_and_nul_free_but_argv_can_be_empty(self):
        self.assertEqual(McpServer("s", "cmd", args=["", " "]).args, ("", " "))
        for name in ("", " \t", "a\0b"):
            for field in ("allow_tools", "deny_tools", "parallel_safe_tools", "tool_timeouts_ms"):
                values = {name: 100} if field == "tool_timeouts_ms" else (name,)
                with self.subTest(field=field, name=name), self.assertRaisesRegex(ValueError, field):
                    McpServer("s", "cmd", **{field: values})
            with patch.object(r_runtime, "_native", create=True):
                for field in ("allow_mcp_servers", "deny_mcp_servers"):
                    with self.subTest(field=field, name=name), self.assertRaisesRegex(ValueError, field):
                        Runtime(model=object(), **{field: [name]})

    def test_server_filter_precedes_mount_and_deny_wins(self):
        servers = [McpServer(name, url="https://example.org/mcp") for name in "abc"]
        with patch.object(r_runtime, "_native", create=True) as native:
            Runtime(model=object(), mcp_servers=servers,
                    allow_mcp_servers=["a", "b"], deny_mcp_servers=["b"])
            mounts = json.loads(native.NativeRuntime.call_args.kwargs["mcp_servers_json"])
            self.assertEqual([m["name"] for m in mounts], ["a"])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                Runtime(model=object(), mcp_servers=servers * 2)
            Runtime(model=object(), mcp_servers=servers[:1], allow_mcp_servers=[])
            self.assertNotIn("mcp_servers_json", native.NativeRuntime.call_args.kwargs)

    def test_mount_filters_and_server_entries_validate_types(self):
        with patch.object(r_runtime, "_native", create=True):
            with self.assertRaises(TypeError):
                Runtime(model=object(), mcp_servers=["not-a-server"])
            for kwargs in ({"allow_mcp_servers": "a"},
                           {"deny_mcp_servers": ["a\0b"]},
                           {"allow_mcp_servers": ["a", 1]}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    Runtime(model=object(), **kwargs)

    def test_parallel_safe_tools_are_forwarded(self):
        server = McpServer("test", "command", parallel_safe_tools=("echo.it", "search"))
        with patch.object(r_runtime, "_native", create=True) as native:
            Runtime(model=object(), mcp_servers=[server])
            mounts = json.loads(native.NativeRuntime.call_args.kwargs["mcp_servers_json"])
            self.assertEqual(mounts[0]["parallel_safe_tools"], ["echo.it", "search"])
        self.assertEqual(McpServer("test", "command").parallel_safe_tools, ())

    def test_transport_parameters_are_private_in_repr(self):
        self.assertNotIn("private", repr(McpServer("a", "private", env={"x": "private"})))
        self.assertNotIn("private", repr(McpServer("a", url="https://example.org/private")))
