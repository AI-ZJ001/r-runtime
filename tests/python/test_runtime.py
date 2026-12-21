import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import r_runtime


class RuntimeTests(unittest.TestCase):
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
