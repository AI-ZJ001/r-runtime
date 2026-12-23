# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Rust-owned AI agent runtime with a Python API (PyO3/Maturin, cdylib module `r_runtime._native`).
Rust owns the agent loop and all model-provider calls; Python tool functions run **sandboxed**,
one-shot, in a Linux bubblewrap + seccomp-BPF subprocess per call — never in-process and never
trusted. The point of the project is that someone can `pip install` it and write agent tools as
plain Python functions without understanding Rust or the sandbox internals.

Linux-only by design: `crates/sandbox` hard-gates on `#[cfg(target_os = "linux")]` and returns
`SandboxError::UnsupportedPlatform` everywhere else (fails closed, never silently runs unsandboxed).

## Development setup

Requires Rust, Python 3.11+, Maturin, and Linux `bwrap`. The host kernel must allow user, PID,
IPC, and network namespaces (the sandbox integration tests need this — they are not mockable).

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install maturin
maturin develop
```

Set `DEEPSEEK_API_KEY` in the environment before constructing a `Runtime` — never hardcode it in
test scripts or commit it. `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL` are optional overrides
(defaults: `https://api.deepseek.com`, `deepseek-flash`). The key is never part of `Runtime`
config or the sandboxed worker's environment.

## Commands

```bash
# Rebuild the native extension after touching any crates/ code
maturin develop

# Rust tests (unit + the real-bubblewrap sandbox integration test)
cargo test --workspace

# Single Rust test
cargo test -p r-runtime-sandbox some_test_name

# Python tests (run after maturin develop, from repo root)
python -m unittest discover -s tests/python

# Single Python test
python -m unittest tests.python.test_worker.SomeTestCase.test_name

# Format / lint
cargo fmt --all -- --check
cargo clippy --workspace
```

CI is configured in `.github/workflows/linux.yml`: Rust/Python/sandbox tests, the `cp311-abi3` wheel build, clean Python 3.11/3.14 install checks, and a self-hosted release benchmark step.

## Architecture

Seven Rust crates (workspace members) plus one Python package:

- **`crates/protocol`** — wire/config types shared everywhere: `PythonToolSpec`, `SandboxPolicy`,
  `NetworkPolicy`, `RuntimeConfig`, `RuntimeEvent`, `RunResult`. Changing a type here ripples into
  `core`, `tools`, `sandbox`, and the PyO3 bindings in `runtime` — grep all four before editing it.
- **`crates/model`** — `ModelProvider` trait + the native `DeepSeekProvider` (SSE streaming,
  `ModelEvent`). `MockModelProvider` exists for tests. This is the extension point for adding
  another native (non-DeepSeek) provider without leaking provider-specific types into `core`.
- **`crates/tools`** — `ToolSource`/`ToolCatalog` (Python worker, built-ins, MCP, HostTool sources) and
  `ToolScheduler` with per-turn catalog snapshots, ordering, concurrency, timeout and cancellation.
- **`crates/mcp`** — MCP client over stdio and Streamable HTTP: initialize/capabilities,
  `tools/list` pagination/cache, `tools/call`, `tools/list_changed`, timeouts, cancellation and
  reconnect. MCP servers are trusted and run unsandboxed by default (see `docs/security.md`).
- **`crates/sandbox`** — `SandboxedPythonExecutor` and opt-in `BuiltinSource` share a one-shot
  `bwrap` launcher with pinned mounts, seccomp, process group cleanup and bounded pipes.
  Python tools use `python/r_runtime/_worker.py`. `build.rs` compiles the standalone Rust
  `worker.rs` embedded for `builtin_tools` (bash, read_file, write_file, list_dir). These use
  `builtin_sandbox` and omit Python roots. Both workers set resource limits in the sandbox.
  `python_roots` here must cover the interpreter's *entire* install tree, not just
  `sysconfig.get_paths()`'s four dirs — a uv/pyenv/conda interpreter keeps `libpythonX.Y.so`
  outside those four dirs, and missing it crashes the worker with an unhelpful
  `worker exited with status 1`. Current fix: also bind `sys.base_prefix`/`sys.prefix`.
- **`crates/core`** — `AgentRuntime` drives model turns and dispatches tools via `ToolScheduler`.
  `context.rs` keeps prompts and the latest complete exchange, optionally replacing older
  exchanges with a bounded, tool-free summary. Checkpoint validation accepts one such
  assistant message after the user prompt. Exclude it from answer text and turn counters.
- **`crates/runtime`** — the PyO3 boundary (`_native` cdylib): `PyNativeRuntime`, `PyRunStream`,
  and `PythonModelProvider` (lets a Python-side `ModelAdapter` act as a `ModelProvider`, for
  providers not yet ported to native Rust — extra GIL/asyncio overhead vs. a native provider).
  Also hosts the explicit-trust `HostTool` callback bridge (runs unsandboxed in the host process).
- **`python/r_runtime/`** — the public package. `__init__.py` is the frozen public surface:
  `Runtime`, `PythonTool`, `SandboxPolicy`, `ModelAdapter`, `ModelEvent`, `ModelRequest`,
  `RuntimeEvent`, `RunResult`, and the error types. `_worker.py` and `_bridge.py` are private
  (leading underscore) and must never be imported by user code or treated as stable API.

Data flow for one Python tool call: `AgentRuntime` (core) → `ToolScheduler` (tools) →
`SandboxedPythonExecutor` (sandbox) spawns `bwrap` → `_worker.py` imports the tool function by
`"module:attr"` path, calls it once, writes one JSON response line, exits. No process reuse
across calls — each call is a fresh sandbox, which is the whole security model; don't propose
pooling/reuse without also solving cross-call state leakage (filesystem view, import cache,
globals) as a deliberate design, not an incidental optimization.

## Known traps

- PyO3 uses `abi3-py311` for standard GIL-enabled CPython 3.11+ on compatible Linux
  platforms. Keep `extension-module` enabled for builds without libpython development files.
  Check the `cp311-abi3` wheel tag and install the same artifact on multiple Python versions.
- The sandboxed worker has no network and no state between calls by construction — don't "fix" a
  tool that seems to need either without checking whether that's actually a sandbox-policy
  decision the caller should make explicit (`NetworkPolicy`, `write_roots`), not a default to loosen.
- Design docs live in `design/docs/`: `runtime-python-rust-v1.md` (original phases 0-6) and
  `next-phase-plan.md` (current/next work, phases A-G). Read the relevant one before planning
  further architecture changes — don't re-derive priorities already decided there.

## Working with Codex via Orca

When handing implementation work to Codex for this repo, start it **directly as a supervised
Orca orchestration worker** (`orca orchestration worker-start ... --agent codex`) rather than an
`orca-cli` full handoff — the handoff path leaves nothing to monitor and converting it to a
supervised worker afterward costs an extra round of stop/restart. If the worker needs to run
without per-command approval prompts, do not disable the sandbox's network access entirely
(`--ask-for-approval never` combined with an overly strict `--sandbox` mode can block the
worker's own ability to write git refs and report back to Orca) — verify commits actually land on
the branch before trusting a "finished" report, and check for a leftover `target/*.bundle` the
worker may have had to use as a fallback when it couldn't write directly.
