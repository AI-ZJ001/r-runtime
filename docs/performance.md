# Measuring sandboxed calls

## Local Linux baseline

On December 21, 2026, one release run on an Ubuntu 26.04.1 LTS development
host with system CPython (`/usr/bin/python3`) produced the following output.

```text
Linux 7.0.0-30-generic x86_64
bubblewrap 0.11.1
rustc 1.100.1 (20ddd0171 2026-11-25)
Python 3.14.4
cpu=Intel(R) Core(TM) i7-10875H CPU @ 2.30GHz available_parallelism=16
startup n=100 p50=16.82 ms p95=18.57 ms
full-cached-probe n=100 p50=73.74 ms p95=77.92 ms
full-first-call n=100 p50=79.04 ms p95=84.75 ms
```

The first full call had a 5.30 ms higher median than a full call with the
capability check cached. A cached check still leaves the full cost of a
fresh interpreter, worker imports and sandbox per tool. The minimal startup
measurement alone would understate this workload by about 57 ms at p50.
These differences compare separate sample sets and cannot isolate the cost
of individual operations.

## Reproduce

From the checkout root, use a Linux host with working user, PID, IPC and
network namespaces, seccomp, bubblewrap with FD mounts and Python 3.11+.
Run outside a virtual environment to use the system interpreter as above.

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cargo test --locked --release -p r-runtime-sandbox sandbox_latency -- --ignored --nocapture
```

The [Linux workflow](../.github/workflows/linux.yml) runs that command in
the `test` job on the self-hosted `r-runtime-sandbox` runner. It saves the
run ID, commit, environment and three timing lines in `sandbox-latency.txt`
in the `sandbox-latency` artifact. Use that output for the separate CI
baseline after publication. The numbers above are local measurements.
There is no latency threshold.

## What the timer includes

The ignored `sandbox_latency` test in `crates/sandbox/src/lib.rs` times one
serial `ToolScheduler::execute_batch` through result delivery with a monotonic
clock. Each sample validates arguments, launches real bubblewrap and Python
with the same mounts, pipes and seccomp policy, waits for exit and validates
a response. The test checks every result against `hello`.

| Series | Probe | Worker |
| --- | --- | --- |
| `startup` | Cached | Fresh Python module drains stdin and prints a fixed response |
| `full-cached-probe` | Cached | Fresh `r_runtime._worker` applies limits, imports the tool and reads a five-byte file |
| `full-first-call` | Included each time | Same full tool with a new executor for each sample |

Each series discards five warmups, then reports nearest-rank p50 and p95
(samples 50 and 95 of 100 sorted durations). The first two series reuse the
scheduler and executor. The third includes bubblewrap discovery, its help
check and the namespace probe. Construction, fixture setup and environment
capture are outside all timers.

Cold start here means a fresh process. Filesystem caches can be warm.
The host was shared, with no CPU pinning or frequency controls. Interpreter,
installation layout, kernel and load affect the results. The test excludes
model calls, Python host bindings, network time and concurrent tool contention.

## Isolation and reuse

Keep one worker per call pending measurements against application latency budgets.
Pooling a used interpreter retains module globals, imported extensions, descriptors,
temporary files, resource limits and the previous mount view. Clearing
`sys.modules` cannot reset that state. If startup dominates a measured workload,
evaluate a pristine preloaded parent with a disposable child per call in a
separate design. Each child would still need fresh namespaces, pinned policy
mounts, private scratch space, closed inherited handles, limits and a filter
before loading any tool code. Test cross-call isolation and teardown before
considering a change. Explicitly shared output directories persist by design.
