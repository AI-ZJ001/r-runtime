import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from r_runtime import PythonTool


PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "python"
MAX_RESULT_BYTES = 4 * 1024 * 1024


def worker_request(import_path: str, arguments: dict, **overrides):
    request = {
        "protocol_version": 1,
        "run_id": "run_test",
        "tool_call_id": "call_test",
        "tool_name": import_path.partition(":")[2],
        "import_path": import_path,
        "arguments": arguments,
        "cpu_time_seconds": 30,
        "memory_limit_bytes": 1024 * 1024 * 1024,
        "file_size_limit_bytes": 256 * 1024 * 1024,
        "open_file_limit": 128,
    }
    request.update(overrides)
    return request


class WorkerProcessTests(unittest.TestCase):
    def call_worker(self, request: dict, import_root: Path | None = None):
        python_path = [str(PACKAGE_ROOT)]
        if import_root is not None:
            python_path.insert(0, str(import_root))
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(python_path),
        }
        return subprocess.run(
            [sys.executable, "-m", "r_runtime._worker"],
            input=json.dumps(request).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            timeout=10,
            check=False,
        )

    def test_imports_and_runs_sync_tool_without_leaking_stdout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tool_module.py").write_text(
                "def greet(name):\n"
                "    print('tool log')\n"
                "    return {'hello': name}\n",
                encoding="utf-8",
            )
            proc = self.call_worker(
                worker_request("tool_module:greet", {"name": "Ada"}), root
            )
        self.assertEqual(proc.returncode, 0)
        response = json.loads(proc.stdout)
        self.assertTrue(response["ok"])
        self.assertEqual(response["value"], {"hello": "Ada"})
        self.assertIn(b"tool log", proc.stderr)

    def test_runs_async_tool(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tool_module.py").write_text(
                "import asyncio\n"
                "async def add(a, b):\n"
                "    await asyncio.sleep(0)\n"
                "    return a + b\n",
                encoding="utf-8",
            )
            proc = self.call_worker(worker_request("tool_module:add", {"a": 4, "b": 5}), root)
        self.assertEqual(json.loads(proc.stdout)["value"], 9)

    def test_does_not_return_exception_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tool_module.py").write_text(
                "def fail(): raise RuntimeError('private-canary')\n", encoding="utf-8"
            )
            proc = self.call_worker(worker_request("tool_module:fail", {}), root)
        response = json.loads(proc.stdout)
        self.assertFalse(response["ok"])
        self.assertEqual(response["error"], "tool raised RuntimeError")
        self.assertNotIn(b"private-canary", proc.stdout + proc.stderr)

    def test_rejects_oversized_request(self):
        request = worker_request("tool_module:greet", {})
        request["arguments"] = {"payload": "x" * (1024 * 1024)}
        proc = self.call_worker(request)
        response = json.loads(proc.stdout)
        self.assertFalse(response["ok"])
        self.assertEqual(response["error"], "worker request exceeds 1 MiB")

    def test_rejects_oversized_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tool_module.py").write_text(
                f"def large(): return 'x' * {MAX_RESULT_BYTES + 1}\n", encoding="utf-8"
            )
            proc = self.call_worker(worker_request("tool_module:large", {}), root)
        response = json.loads(proc.stdout)
        self.assertFalse(response["ok"])
        self.assertEqual(response["error"], "tool result exceeds 4 MiB")

    def test_nullable_without_default_surfaces_tool_error_when_omitted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "nullable_tool.py"
            source.write_text(
                "def lookup(name: str, limit: int | None) -> str:\n"
                "    return f'{name}:{limit}'\n",
                encoding="utf-8",
            )
            spec = importlib.util.spec_from_file_location("nullable_tool", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            tool = PythonTool.from_function(module.lookup, import_roots=(str(root),))
            self.assertNotIn("limit", tool.input_schema["required"])
            omitted = self.call_worker(
                worker_request(tool.import_path, {"name": "Ada"}), root
            )
            provided = self.call_worker(
                worker_request(tool.import_path, {"name": "Ada", "limit": 2}), root
            )
        self.assertEqual(omitted.returncode, 0)
        response = json.loads(omitted.stdout)
        self.assertFalse(response["ok"])
        self.assertEqual(response["error"], "tool raised TypeError")
        self.assertEqual(json.loads(provided.stdout)["value"], "Ada:2")

    def test_rejects_invalid_resource_limits(self):
        request = worker_request("tool_module:greet", {}, open_file_limit=1)
        proc = self.call_worker(request)
        response = json.loads(proc.stdout)
        self.assertFalse(response["ok"])
        self.assertEqual(response["error"], "tool raised ValueError")


if __name__ == "__main__":
    unittest.main()
