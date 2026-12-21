# Measuring sandboxed calls

On an idle namespace-enabled Linux host, run the same benchmark as Linux CI.

```sh
cargo test --locked --release -p r-runtime-sandbox sandbox_latency -- --ignored --nocapture
```

The test times one serial `ToolScheduler::execute_batch` call through result
delivery. Both series use the same schema validation, mounts, seccomp, pipes,
bubblewrap, interpreter, working directory and response validation. The startup
baseline drains stdin and prints a fixed frame, so it includes minimal IPC and
Python module dispatch. The second series loads the real worker, applies limits,
imports a tool and reads a small UTF-8 file. Each series discards five warmups
and reports the nearest-rank median and p95 of 100 fresh processes in milliseconds.
Construction and the one-time capability probe are outside the timer.

The development sandbox denied bubblewrap's NETLINK_ROUTE socket during the
probe. No successful calls were timed here. Use the Linux job's two output lines
for the target machine before attributing any latency to cold starts.

Keep one worker per call pending measurements against application latency budgets.
Pooling a used interpreter retains module globals, imported extensions, descriptors,
temporary files, resource limits and the previous mount view. Clearing
`sys.modules` cannot reset that state. If startup dominates a measured workload,
evaluate a pristine preloaded parent with a disposable child per call in a
separate design. Each child would still need fresh namespaces, pinned policy
mounts, private scratch space, closed inherited handles, limits and a filter
before loading any tool code. Test cross-call isolation and teardown before
considering a change. Explicitly shared output directories persist by design.
