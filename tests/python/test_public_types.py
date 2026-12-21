import unittest
from pathlib import Path

import r_runtime
from r_runtime import PythonTool, SandboxPolicy


class PublicApiTests(unittest.TestCase):
    def test_frozen_exports(self):
        expected = {
            "ModelAdapter", "ModelError", "ModelEvent", "ModelRequest",
            "PythonTool", "RRuntimeError", "RunResult", "Runtime", "RuntimeEvent",
            "SandboxError", "SandboxPolicy", "ToolError", "ToolRegistrationError",
        }
        self.assertCountEqual(r_runtime.__all__, expected)
        for name in expected:
            value = getattr(r_runtime, name)
            self.assertIsInstance(value, type)
            self.assertFalse(value.__module__.startswith("r_runtime._"))


class SandboxPolicyTests(unittest.TestCase):
    def test_defaults_deny_network_and_validate_positive_limits(self):
        policy = SandboxPolicy()
        self.assertEqual(policy.network, "deny")
        self.assertGreater(policy.timeout_ms, 0)
        self.assertGreater(policy.memory_limit_bytes, 0)

    def test_network_access_requires_explicit_allow(self):
        self.assertEqual(SandboxPolicy(network="allow").network, "allow")
        with self.assertRaisesRegex(ValueError, "network"):
            SandboxPolicy(network="unknown")

    def test_rejects_relative_roots_and_zero_timeout(self):
        with self.assertRaises(ValueError):
            SandboxPolicy(read_roots=("workspace",))
        with self.assertRaises(ValueError):
            SandboxPolicy(timeout_ms=0)


class PythonToolTests(unittest.TestCase):
    def test_requires_importable_source_root_and_module_function_path(self):
        common = {
            "name": "read_text",
            "import_path": "my_tools:read_text",
            "description": "Read text",
            "input_schema": {"type": "object"},
        }
        with self.assertRaises(ValueError):
            PythonTool(**common, import_roots=())
        with self.assertRaises(ValueError):
            PythonTool(**{**common, "import_path": "my_tools"}, import_roots=(str(Path.cwd()),))

    def test_accepts_explicit_absolute_source_root(self):
        tool = PythonTool(
            name="read_text",
            import_path="my_tools:read_text",
            description="Read text",
            input_schema={"type": "object"},
            import_roots=(str(Path.cwd()),),
        )
        self.assertFalse(tool.parallel_safe)
        self.assertEqual(tool.sandbox.network, "deny")


if __name__ == "__main__":
    unittest.main()
