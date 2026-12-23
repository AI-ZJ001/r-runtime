# Measuring sandboxed calls

## Local Linux measurement

A release run on December 23, 2026 used the default one-shot configuration
with `warm_pool=0` on a shared WSL2 host.

```text
Linux 6.18.58.1-microsoft-standard-WSL2 x86_64
bubblewrap 0.9.0
rustc 1.100.1 (20ddd0171 2026-11-25)
Python 3.12.3
cpu=Intel(R) Core(TM) Ultra 5 225H available_parallelism=14
startup n=100 p50=30.42 ms p95=48.12 ms
full-cached-probe n=100 p50=111.76 ms p95=140.47 ms
full-first-call n=100 p50=102.15 ms p95=172.99 ms
```

The first-call series had a lower median and a higher p95 than the
cached-probe series on this run. These are separate samples on a shared
host. They do not isolate probe overhead or establish a speedup.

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

## Scope

The benchmark measures Python workers. It does not measure built-in file
tools, host searches, named Bash sessions or the optional warm pool.
A pool replenishes unused workers after a call, which can add time to
that call. See [worker lifetime](architecture.md#worker-lifetime-and-logging).
