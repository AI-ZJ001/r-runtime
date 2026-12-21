"""Run with python examples/quickstart.py on Linux with bubblewrap."""

import asyncio

from my_tools import add
from r_runtime import ModelEvent, ModelRequest, Runtime


class LocalModel:
    """A scripted ModelAdapter that asks for one tool, then echoes its result."""

    async def stream(self, request: ModelRequest):
        last = request.messages[-1]
        if last["role"] == "user":
            yield ModelEvent.tool_call("sum", "add", '{"a":19,"b":23}')
        else:
            yield ModelEvent.text_delta(last["content"])
        yield ModelEvent.completed()


if __name__ == "__main__":
    runtime = Runtime(model=LocalModel(), tools=[add])
    result = asyncio.run(runtime.run("Add 19 and 23."))
    print(result.text)
