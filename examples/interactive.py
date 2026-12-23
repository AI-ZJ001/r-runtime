"""Run with a local OpenAI-compatible server and a tool-capable model."""

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

from r_runtime import Runtime, SandboxPolicy


async def approve(call):
    if call["name"] == "read_file":
        return True
    preview = json.dumps(call["arguments"], ensure_ascii=True)
    print(f"Allow {call['name']} {preview}? [y/N]", flush=True)
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    loop.add_reader(sys.stdin, ready.set)
    try:
        await ready.wait()
        answer = sys.stdin.readline()
    finally:
        loop.remove_reader(sys.stdin)
    return True if answer.strip().lower() == "y" else "User declined the write"


async def audit(call):
    if call["name"] == "write_file" and call["error"] is None:
        print("Saved", call["output"]["bytes_written"], "bytes")


async def main():
    with tempfile.TemporaryDirectory() as root:
        runtime = Runtime(
            provider="openai",
            model=os.environ["LOCAL_MODEL"],
            include_usage=True,
            builtin_tools=("read_file", "write_file"),
            builtin_sandbox=SandboxPolicy(write_roots=(root,)),
            before_tool_call=approve,
            after_tool_call=audit,
        )
        first = await runtime.run("Remember that the project is named Pine.")
        path = Path(root, "project.txt")
        async for event in runtime.stream(
            f"Write the project name to {path} and read it back.",
            messages=first.messages,
            system_prompt="Use the available tools. Respect any refusal.",
        ):
            data = event.data
            if event.type == "tool_started":
                print(data["tool_call_id"], data["name"], repr(data["arguments"]))
            elif event.type == "tool_finished":
                print(data["tool_call_id"], repr(data.get("error", data["output"])))
            elif event.type == "text_delta":
                print(data["text"], end="", flush=True)
            elif event.type == "run_completed":
                print("\nUsage", data["usage"])
                print("Retained messages", len(data["messages"]))
            elif event.type == "run_failed":
                raise RuntimeError(data["message"])


if __name__ == "__main__":
    asyncio.run(main())
