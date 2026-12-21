# How a run works

Install a wheel matching your Linux host and CPython version, then configure
[the model and tools](../README.md). The Python package contains the public
facade, a private PyO3 extension and a Python worker module. Rust and Maturin
are build dependencies. Bubblewrap and [kernel support](security.md) are
runtime dependencies, even when constructing a runtime without tools.

## From prompt to answer

1. `Runtime` resolves tool directories and Python installation paths and sends
   configuration to the extension. Rust builds a registry, selects a model,
   and probes bubblewrap. Each call to `run` or `stream` creates a fresh
   conversation. Set `Runtime(system_prompt="Be concise")` to prepend a
   system message to each user prompt. By default only the user prompt is sent.
   There is no persistent history.
2. Tokio drives the loop. The default DeepSeek provider and the OpenAI
   provider both call Chat Completions in Rust. They decode SSE chunks,
   combine tool fragments by index, and emit text, tool calls and completion
   through `ModelProvider`. A Python `ModelAdapter` instead supplies an async
   iterator on the host event loop. Keep its event loop alive for the run.
3. The scheduler validates each tool name and JSON arguments against the
   registry. Calls are serial by default. Adjacent `parallel_safe` calls may
   overlap up to `max_concurrency` (default 4). Results return in request
   order. Only opt in when simultaneous calls are safe for shared resources.
4. Each Python call starts a fresh sandbox. A versioned JSON request on
   stdin identifies a module function and keyword arguments. The worker
   imports it, awaits an awaitable result if needed and returns one JSON
   frame on stdout. Python prints during invocation go to stderr.
5. The loop sends JSON results, including tool errors, back to the model
   using the tool call ID. A turn without tool calls completes the run.
   Defaults allow 20 model turns and 64 tool calls. Each prompt is limited
   to 1 MiB and the accumulated text and tool-result budget is 16 MiB.

## Consuming results

`await runtime.run(prompt)` drains events and returns a `RunResult` with
`run_id`, accumulated `text`, `turns` and `tool_calls`. A failed native run
raises Python's built-in `RuntimeError`. A tool failure may still yield a
successful run if the model recovers.

`async for event in runtime.stream(prompt)` consumes a bounded 32-event
channel. Check `event.type` and `event.data`. The sequence begins with
`run_started`, followed by `model_started`, `text_delta`, `tool_started` and
`tool_finished` as applicable. Check for `run_completed` or `run_failed`.
A stalled consumer can delay the run. Dropping the native iterator signals
cancellation. Applications should handle errors explicitly before releasing it.

## Public Python API

The frozen type set is `r_runtime.__all__`.

| Area | Types |
| --- | --- |
| Running | `Runtime`, `RunResult`, `RuntimeEvent` |
| Adapters | `ModelAdapter`, `ModelRequest`, `ModelEvent` |
| Tools | `PythonTool`, `SandboxPolicy` |
| Errors | `RRuntimeError`, `ModelError`, `SandboxError`, `ToolError`, `ToolRegistrationError` |

The error classes are exported. Validation and native failures can also raise
built-in `ValueError` and `RuntimeError`. Modules beginning with an underscore
and the worker wire format are private.

Any addition, rename or removal requires a compatibility review covering
existing imports, constructor calls, event and exception handling, versioning,
and migration or deprecation guidance. Record the decision in the change and
update the export test and this table together.
