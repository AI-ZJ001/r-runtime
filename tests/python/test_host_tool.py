from __future__ import annotations

import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

import r_runtime
from r_runtime import HostTool, PythonTool, Runtime, ToolRegistrationError, tool


class HostToolTests(unittest.TestCase):
    def test_requires_literal_true_at_construction_and_registration(self):
        def callback():
            return 1

        for options in [{}, {"trusted": False}, {"trusted": 1}, {"trusted": "true"}]:
            with self.assertRaisesRegex(ToolRegistrationError, "trusted=True.*unsandboxed"):
                HostTool(callback, **options)
        with self.assertRaisesRegex(ToolRegistrationError, "module-level"):
            tool(callback)
        with patch.object(r_runtime, "_native", create=True) as native:
            with self.assertRaisesRegex(TypeError, "HostTool"):
                Runtime(model=object(), tools=[callback])
            host = HostTool(callback, trusted=True)
            object.__setattr__(host, "trusted", False)
            with self.assertRaisesRegex(ToolRegistrationError, "trusted=True"):
                Runtime(model=object(), tools=[host])
            native.NativeRuntime.assert_not_called()

    def test_inference_and_overrides(self):
        prefix = "local"

        async def label(values: list[str], *, count: int | None = None):
            """Label the values.
            Private implementation detail.
            """
            return prefix + str(values[:count])

        host = HostTool(label, trusted=True)
        self.assertEqual((host.name, host.description), ("label", "Label the values."))
        self.assertFalse(host.parallel_safe)
        self.assertEqual(host.input_schema, {
            "type": "object", "required": ["values"], "additionalProperties": False,
            "properties": {
                "values": {"type": "array", "items": {"type": "string"}},
                "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            },
        })
        custom = HostTool(lambda **kw: kw, name="custom", description="Custom",
                          input_schema={"type": "object"}, trusted=True)
        self.assertEqual((custom.name, custom.description), ("custom", "Custom"))
        self.assertEqual(custom.input_schema, {"type": "object"})
        bound = HostTool(partial(label, ["preset"]), trusted=True)
        self.assertEqual(bound.name, "label")
        self.assertEqual(list(bound.input_schema["properties"]), ["count"])

    def test_limits_and_invalid_registration(self):
        def callback():
            pass

        for field in ("timeout_ms", "output_limit_bytes"):
            for invalid in (0, True, 0.5, 2**32):
                with self.assertRaisesRegex(ValueError, field):
                    HostTool(callback, trusted=True, **{field: invalid})
        with self.assertRaisesRegex(ToolRegistrationError, "callable"):
            HostTool(42, trusted=True)
        with self.assertRaisesRegex(ToolRegistrationError, "annotation"):
            HostTool(lambda x: x, trusted=True, name="identity")
        sandboxed = PythonTool(
            "sandboxed", "my_tools:run", "Run sandboxed", {"type": "object"}, (str(Path.cwd()),)
        )
        with self.assertRaisesRegex(ToolRegistrationError, "callable"):
            HostTool(sandboxed, trusted=True)
        with self.assertRaisesRegex(ToolRegistrationError, "module-level"):
            tool(sandboxed)
