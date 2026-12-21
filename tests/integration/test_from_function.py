import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from r_runtime import ModelEvent, PythonTool, Runtime


class ToolModel:
    async def stream(self, request):
        last = request.messages[-1]
        if last["role"] == "user":
            yield ModelEvent.tool_call("call_1", "format_item", '{"name":"Ada","count":3}')
        else:
            yield ModelEvent.text_delta(last["content"])
        yield ModelEvent.completed()


class FromFunctionTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_reimports_decorated_async_tool(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "decorated_tool.py")
            source.write_text(
                "from r_runtime import tool\n"
                "@tool(name='format_item')\n"
                "async def label(name: str, count: int) -> str:\n"
                "    return name * count\n",
                encoding="utf-8",
            )
            spec = importlib.util.spec_from_file_location("decorated_tool", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            result = await Runtime(model=ToolModel(), tools=[module.label]).run("format")
            self.assertEqual(json.loads(result.text), "AdaAdaAda")

    async def test_generated_tool_executes_through_sandbox(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "from_function_tool.py"
            source.write_text(
                "def format_item(name: str, count: int, prefix: str = 'item') -> str:\n"
                "    \"\"\"Format an item label.\"\"\"\n"
                "    return f'{prefix}:{name}:{count}'\n",
                encoding="utf-8",
            )
            spec = importlib.util.spec_from_file_location("from_function_tool", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            tool = PythonTool.from_function(module.format_item, import_roots=(directory,))
            self.assertEqual(tool.name, "format_item")
            self.assertEqual(tool.input_schema["required"], ["name", "count"])
            result = await Runtime(model=ToolModel(), tools=[tool]).run("format")
        self.assertEqual(result.tool_calls, 1)
        self.assertEqual(json.loads(result.text), "item:Ada:3")


if __name__ == "__main__":
    unittest.main()
