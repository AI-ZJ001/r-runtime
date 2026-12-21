import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import r_runtime


class SandboxCheckTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_implicit_check_and_explicit_failure_is_actionable(self):
        with patch.object(r_runtime, "_native", create=True) as native:
            check = AsyncMock(side_effect=RuntimeError("Install bubblewrap to run tools"))
            native.NativeRuntime.return_value.check_sandbox = check
            runtime = r_runtime.Runtime(model=object())
            self.assertEqual(json.loads(native.NativeRuntime.call_args.args[1]), [])
            check.assert_not_called()
            with self.assertRaisesRegex(r_runtime.SandboxError, "Install bubblewrap"):
                await runtime.check_sandbox()
            check.assert_awaited_once_with()


class RuntimeTests(unittest.TestCase):
    def test_context_budget_is_independent_of_output_limit(self):
        with patch.object(r_runtime, "_native", create=True) as native:
            r_runtime.Runtime(model=object(), max_context_tokens=512, max_tokens=32)
            config = json.loads(native.NativeRuntime.call_args.args[0])
            self.assertEqual(config["max_context_tokens"], 512)
            self.assertEqual(config["max_tokens"], 32)
            with self.assertRaisesRegex(ValueError, "max_context_tokens"):
                r_runtime.Runtime(model=object(), max_context_tokens=0)

    def test_retry_config_validation_and_forwarding(self):
        with patch.object(r_runtime, "_native", create=True) as native:
            for retries, backoff in ((0, 0), (10, 60_000)):
                r_runtime.Runtime(model=object(), max_model_retries=retries, retry_backoff_ms=backoff)
                config = json.loads(native.NativeRuntime.call_args.args[0])
                self.assertEqual(config["max_model_retries"], retries)
                self.assertEqual(config["retry_backoff_ms"], backoff)
            for retries, backoff, message in (
                (-1, 100, "max_model_retries"),
                (11, 100, "max_model_retries"),
                (2, -1, "retry_backoff_ms"),
                (2, 60_001, "retry_backoff_ms"),
            ):
                with self.assertRaisesRegex(ValueError, message):
                    r_runtime.Runtime(model=object(), max_model_retries=retries, retry_backoff_ms=backoff)

    def test_optional_system_prompt_reaches_native_config(self):
        with patch.object(r_runtime, "_native", create=True) as native:
            r_runtime.Runtime(model=object())
            self.assertIsNone(json.loads(native.NativeRuntime.call_args.args[0])["system_prompt"])
            r_runtime.Runtime(model=object(), system_prompt="Be concise")
            self.assertEqual(json.loads(native.NativeRuntime.call_args.args[0])["system_prompt"], "Be concise")

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}, clear=True)
    def test_openai_uses_native_provider_and_explicit_model(self):
        with patch.object(r_runtime, "_native", create=True) as native:
            r_runtime.Runtime(provider="openai", model="test-model")
            args = native.NativeRuntime.call_args.args
            self.assertEqual(json.loads(args[0])["model"], "test-model")
            self.assertEqual(args[4:], (None, "openai"))
            self.assertNotIn("test-key", args[0])
            for model in (None, "", object()):
                with self.assertRaises(ValueError):
                    r_runtime.Runtime(provider="openai", model=model)
            with self.assertRaises(ValueError):
                r_runtime.Runtime(provider="unknown")
            with self.assertRaisesRegex(RuntimeError, "DEEPSEEK_API_KEY"):
                r_runtime.Runtime()

    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "d-key", "OPENAI_API_KEY": "o-key"}, clear=True)
    def test_fallback_provider_list_validation_and_forwarding(self):
        with patch.object(r_runtime, "_native", create=True) as native:
            entries = [("deepseek", "deepseek-flash"), ("openai", "gpt-4o-mini")]
            r_runtime.Runtime(provider=entries)
            args = native.NativeRuntime.call_args.args
            self.assertEqual(args[5], entries)
            self.assertEqual(json.loads(args[0])["model"], "deepseek-flash")
            for invalid in (
                [],
                ["deepseek", "gpt-4o-mini"],
                [("deepseek",)],
                [("deepseek", "")],
                [("unknown", "m")],
            ):
                with self.assertRaises(ValueError):
                    r_runtime.Runtime(provider=invalid)
            with self.assertRaisesRegex(ValueError, "model"):
                r_runtime.Runtime(provider=entries, model="other")
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "d-key"}, clear=True),
            patch.object(r_runtime, "_native", create=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                r_runtime.Runtime(provider=entries)
        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "o-key"}, clear=True),
            patch.object(r_runtime, "_native", create=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "DEEPSEEK_API_KEY"):
                r_runtime.Runtime(provider=entries)

    def test_stream_does_not_accept_resume_parameter(self):
        with patch.object(r_runtime, "_native", create=True):
            runtime = r_runtime.Runtime(model=object())
        self.assertEqual(list(inspect.signature(runtime.stream).parameters), ["prompt"])
        with self.assertRaises(TypeError):
            runtime.stream(resume_from="{}")

    def test_includes_both_interpreter_and_virtual_environment_roots(self):
        with tempfile.TemporaryDirectory() as base, tempfile.TemporaryDirectory() as venv:
            with (
                patch.object(sys, "base_prefix", base),
                patch.object(sys, "prefix", venv),
                patch.object(r_runtime, "_native", create=True) as native,
            ):
                r_runtime.Runtime(model=object())
            roots = json.loads(native.NativeRuntime.call_args.args[3])
            for path in (base, venv):
                self.assertIn(str(Path(path).resolve()), roots)
