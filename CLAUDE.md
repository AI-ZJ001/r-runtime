# r-runtime contributor notes

Read [the runtime guide](docs/architecture.md) for API behavior and
[the tool boundaries](docs/security.md) before changing execution policy.

## Source map

- `python/r_runtime` exposes the SDK. Keep `__all__`, the public API
  table and `tests/python/test_public_types.py` in sync.
- `crates/runtime` binds PyO3 to Tokio. Bind Python adapters, host tools
  and hooks to the calling asyncio loop for each run.
- `crates/core` owns the model loop, context compaction and checkpoints.
  Retain complete tool exchanges and keep summaries out of answer text.
- `crates/protocol` contains configuration, events and results. Review
  event logging in `crates/runtime` when adding fields.
- `crates/model` implements streaming providers and ordered failover.
- `crates/tools` validates calls against a per-turn catalog snapshot.
  Emit completion events promptly and commit results in request order.
- `crates/mcp` implements stdio and Streamable HTTP clients.
- `crates/sandbox` launches Linux workers. The Python worker is
  `python/r_runtime/_worker.py`. The embedded Rust worker is built from
  `crates/sandbox/worker.rs`. Keep sandbox failures closed. Host searches
  and named Bash sessions have separate execution boundaries.

## Verification

Use [the Linux build and test commands](docs/architecture.md#build-and-test-on-linux).
Rebuild the extension with `maturin develop --locked` after Rust changes.
The test suites use local fixtures. Sandbox integration requires working
bubblewrap and namespaces. Keep credentials out of source and tool roots.
