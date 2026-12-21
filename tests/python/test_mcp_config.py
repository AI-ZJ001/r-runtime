import json
import unittest
from unittest.mock import patch

import r_runtime
from r_runtime import McpServer, Runtime


class McpConfigTests(unittest.TestCase):
    def test_validates_transport_name_filters_and_timeouts(self):
        for options in ({}, {"command": "x", "url": "https://example.org"},
                        {"url": "file:///tmp/test"}, {"url": "http://user@host"},
                        {"url": "http://host", "args": ["arg"]}, {"command": ""},
                        {"command": "x", "timeout_ms": 0}, {"command": "x", "args": "arg"},
                        {"command": "x", "allow_tools": "all"},
                        {"command": "x", "tool_timeouts_ms": {"one": 600001}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                McpServer("test", **options)
        for name in ("", "a__b", "a/b", "a" * 121):
            with self.assertRaises(ValueError):
                McpServer(name, "test")

    def test_server_filter_precedes_mount_and_deny_wins(self):
        servers = [McpServer(name, url="https://example.org/mcp") for name in "abc"]
        with patch.object(r_runtime, "_native", create=True) as native:
            Runtime(model=object(), mcp_servers=servers,
                    allow_mcp_servers=["a", "b"], deny_mcp_servers=["b"])
            mounts = json.loads(native.NativeRuntime.call_args.kwargs["mcp_servers_json"])
            self.assertEqual([m["name"] for m in mounts], ["a"])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                Runtime(model=object(), mcp_servers=servers * 2)

    def test_transport_parameters_are_private_in_repr(self):
        self.assertNotIn("private", repr(McpServer("a", "private", env={"x": "private"})))
        self.assertNotIn("private", repr(McpServer("a", url="https://example.org/private")))
