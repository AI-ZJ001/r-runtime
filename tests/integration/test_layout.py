"""Run directly for an installed interpreter or via unittest for a relocated one."""

import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest

import r_runtime
from r_runtime import ModelEvent, PythonTool, Runtime


class LocalModel:
    async def stream(self, request):
        last = request.messages[-1]
        if last["role"] == "user":
            yield ModelEvent.tool_call("check", "inspect_layout", "{}")
        else:
            yield ModelEvent.text_delta(last["content"])
        yield ModelEvent.completed()


def smoke():
    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "layout_tool.py").write_text(
            "import sys\n"
            "from pathlib import Path\n"
            "def inspect_layout():\n"
            "    base = Path(sys.base_prefix)\n"
            "    lib = next((base / 'lib').glob('libpython3.*.so*'), None)\n"
            "    return [str(base), lib.open('rb').read(4).hex() if lib else None]\n"
        )
        tool = PythonTool(
            name="inspect_layout",
            import_path="layout_tool:inspect_layout",
            description="Inspect the worker installation",
            input_schema={"type": "object"},
            import_roots=(directory,),
        )
        result = asyncio.run(Runtime(model=LocalModel(), tools=[tool]).run("check"))
        base = Path(sys.base_prefix).resolve()
        expected = [str(base), "7f454c46" if any((base / "lib").glob("libpython3.*.so*")) else None]
        assert result.tool_calls == 1 and json.loads(result.text) == expected, result


class LayoutTests(unittest.TestCase):
    def test_standalone_interpreter_with_sibling_libpython(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            exe = base / "bin/python3"
            exe.parent.mkdir()
            shutil.copy2(sys.executable, exe)
            stdlib = Path(sysconfig.get_path("stdlib"))
            shutil.copytree(
                stdlib, base / "lib" / stdlib.name,
                ignore=shutil.ignore_patterns("site-packages", "__pycache__", "test"),
            )
            library = f"libpython{sys.version_info.major}.{sys.version_info.minor}.so"
            libdir = Path(sysconfig.get_config_var("LIBDIR"))
            for path in libdir.glob(library + "*"):
                shutil.copy2(path, base / "lib")
            self.assertTrue(list((base / "lib").glob("libpython3.*.so*")))
            env = dict(os.environ, PYTHONPATH=str(Path(r_runtime.__file__).resolve().parents[1]))
            subprocess.run([exe, __file__, str(base)], env=env, check=True, timeout=45)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        assert Path(sys.base_prefix) == Path(sys.argv[1])
    else:
        from r_runtime import _native, _worker

        for module in (r_runtime, _native, _worker):
            assert Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    smoke()
