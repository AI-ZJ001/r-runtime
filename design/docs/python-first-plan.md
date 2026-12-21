# r-runtime Python-first 方案（Linux 首发）

- 版本：v1.1
- 日期：2026-12-21
- 负责：架构（Claude）、实现（Codex）、测试（CodeBuddy）
- 状态：P0–P5 实现及本地验证已完成（2026-12-21）。P1–P5 已独立验收。远程 manylinux_2_28 工作流和 CI 基准记录待补充。

## 1. 背景与目标

### 1.1 用户画像

目标用户是**写 Python 的 agent 开发者**：他们只想 `pip install r-runtime` 后 import 我的包，
用自己的 Python 函数定义工具，用 Python 写业务逻辑和模型适配，不需要了解 Rust，也不需要改变
原来的开发方式。

Rust 内核负责 agent loop、模型流解析、工具调度、并发、取消、超时、上下文预算、状态一致性、
参数校验和沙箱进程生命周期，但这些能力对 Python 用户透明。

### 1.2 本期目标（Linux）

- Python 用户导入即可用：`@tool` 定义工具，`Runtime` 运行 agent。
- 保持现有公开 API（`Runtime`、`PythonTool`、`SandboxPolicy`、`ModelAdapter` 等）零破坏，只做加法。
- Rust 内核保持语言中立、可复用的 crate 边界。
- 工具来源可扩展：Python 沙箱 worker、MCP client、显式受信任的宿主函数、未来的 Rust 原生工具。
- 非沙箱路径不依赖 bubblewrap；使用沙箱工具时 Linux 上严格 fail-closed。
- 每个需求可追溯到设计决策、代码模块、测试和提交。

### 1.3 非目标（本期不做，留接口）

- macOS / Windows 沙箱后端（先做通 Linux，再评估其他平台）。
- 独立的 JSON-RPC server、TS SDK（核心 crate 保持可承载，本期不交付）。
- worker 进程池复用（先测冷启动开销，不在无安全设计下复用）。
- 摘要式上下文压缩、多 agent、持久化会话、docker 沙箱。

## 2. 需求清单

| ID | 需求 | 验收标准 |
| --- | --- | --- |
| R1 | Python 开发者零门槛使用 | 仅写 Python 即可定义工具并运行 agent；README 示例可直接运行 |
| R2 | 现有公开 API 兼容 | 现有 `tests/python` 全部通过；`__all__` 变更走兼容审查并更新文档 |
| R3 | Rust 承担控制面 | loop、模型流、调度并发、取消、超时、预算、校验均在 Rust crate 内实现并通过 Rust 测试 |
| R4 | 沙箱安全不回退 | 沙箱工具在 Linux 上由 bwrap + seccomp 隔离，能力不足时 fail-closed，不降级到宿主执行 |
| R5 | 工具来源可扩展 | 内部工具抽象支持 Python worker / MCP / 宿主受信任工具，核心调度器不感知来源 |
| R6 | 沙箱能力按需检测 | 没有沙箱工具时构造 Runtime 不要求 bwrap；首次沙箱调用或显式检查时才探测并给出可操作错误 |
| R7 | 错误对 Python 用户友好且安全 | 区分环境启动失败、工具执行失败、超时、取消；不泄漏密钥/文件内容 |
| R8 | 打包与构建兼容 | PyO3 启用 abi3-py311，一份 wheel 覆盖 3.11+；干净环境安装可用；CI 覆盖 Rust/Python/沙箱测试 |

## 3. 目标架构

架构图见 `design/pic/python-first-architecture.excalidraw`（同目录附 `.svg`）。

### 3.1 分层与信任边界

```text
Python 用户代码
  Runtime · @tool 函数 · McpServer 配置 · ModelAdapter
        │
        ▼
PyO3 绑定 r_runtime._native（abi3-py311，薄壳）
        │  序列化配置 / 事件 / 异步桥接
        ▼
Rust 内核（语言中立 crate）
  protocol · core(AgentRuntime) · model · tools(ToolCatalog/ToolScheduler) · sandbox
        │
        ├─ ModelProvider：OpenAI-compatible / DeepSeek / Fallback / Python bridge
        └─ ToolSource：
             ├─ Sandboxed Python Worker ──▶ bwrap + seccomp + rlimit（Linux）
             ├─ McpClient ────────────────▶ stdio / Streamable HTTP MCP server
             ├─ HostTool（显式 trusted）──▶ 宿主 Python 进程回调
             └─ NativeTool（预留）
```

信任边界：只有沙箱 worker 及其子进程位于 OS 沙箱内；Python 宿主进程、MCP server、host 工具都在
宿主权限下运行，必须在类型和文档中明确区分。

### 3.2 关键设计决策

| ID | 决策 | 理由 |
| --- | --- | --- |
| D1 | 公开入口保持 Python 包，Rust 只作为内部内核与 PyO3 扩展 | 用户是 Python 开发者，不为技术实现付额外心智成本 |
| D2 | 现有 `Runtime`/`PythonTool`/`SandboxPolicy` 只做加法；新增 `@tool`，沿用 `Runtime` 作为唯一运行入口（早期图中的 `Agent` 未导出） | 兼容性硬要求，同时降低新用户入门成本 |
| D3 | `@tool` 从函数 `__file__` 自动推断 `import_roots`，支持显式覆盖 | 去掉样板参数；仍要求工具是模块级可导入函数，保证沙箱内能重新导入 |
| D4 | 内部引入 `ToolSource` / `ToolCatalog`，把“来源发现”和“调度执行”分离 | MCP 动态工具、Python worker、宿主工具共用一套调度、策略和事件 |
| D5 | 沙箱探测延迟到 SandboxedPythonExecutor 创建/首次使用；Runtime 构造不强制 bwrap | 仅在真正需要隔离时要求 Linux 沙箱能力，避免无工具/纯宿主路径被阻塞 |
| D6 | 沙箱策略仍是工具执行器配置，不属于工具 schema；`SourceTool` 保存超时和并行设置，输出上限由各来源控制（未引入通用审批接口） | 不同来源（沙箱 worker、MCP、host）需要各自的策略字段，不能混在一起 |
| D7 | MCP client 作为独立 crate：stdio + Streamable HTTP；工具名命名空间 `mcp__<server>__<tool>`；每模型 turn 快照工具目录 | 接生态标准；避免 turn 内工具目录变化导致模型引用失效；MCP server 默认在沙箱外 |
| D8 | 新增 `HostTool` 且必须显式声明受信任，用于闭包/框架已有函数；不走沙箱 | 兼容 Python 生态的真实易用性需求，同时绝不静默取消隔离 |
| D9 | PyO3 切 `abi3-py311`；协议字段带版本号并只做加法演进 | 解决 wheel 与 Python 小版本绑定、以及多版本协议兼容问题 |
| D10 | 每个实现任务带任务编号（如 `P1.2`）提交，并更新第 5 节追溯台账 | 实现、测试、设计三者可互相追溯 |

## 4. 阶段与任务

各任务的验证命令、独立验收及限制见 §5.2。“已完成”指本地交付，远程执行结果单独记录。

### P0 方案、架构图与基线

| 任务 | 产出 | 状态 |
| --- | --- | --- |
| P0.1 | 本方案文档 `design/docs/python-first-plan.md` | 已完成，`57cf865` |
| P0.2 | 架构图 `design/pic/python-first-architecture.excalidraw`（及 svg） | 已完成，`57cf865`、`edbe899` |
| P0.3 | 现有测试基线记录（`cargo test --workspace`、`python -m unittest discover -s tests/python`） | 已完成，`57cf865` 快照复测，见 §5.2 |

退出条件：文档与图入库；基线测试结果记录到追溯台账。

### P1 Python 开发体验（最高优先级）

| 任务 | 内容 | 主要改动 | 验收测试 | 状态与提交 |
| --- | --- | --- | --- | --- |
| P1.1 | `@tool` 装饰器/`tool()` 辅助：从函数推断 `import_path`、描述、schema、默认 `import_roots`；支持显式覆盖；保留 `PythonTool.from_function` | `python/r_runtime/tools.py`、`__init__.py`、README | `tests/python/test_tools_decorator.py`：模块级函数、默认 root 推断、显式覆盖、闭包/局部函数明确报错 | 已完成，`ff8b2ea` |
| P1.2 | 懒加载沙箱探测与友好错误：Runtime 构造不创建/探测沙箱；首次执行沙箱工具时探测；区分 `WorkerFailedToStart`、工具异常、超时、取消，并给出排查提示 | `crates/runtime/src/lib.rs`、`crates/sandbox/src/lib.rs`、`python/r_runtime/runtime.py`、`errors.py` | Rust 单测 + Python 单测（mock `_native`）：无工具构造不触发 bwrap；缺失 bwrap 时给出可操作消息 | 已完成，`fd944c7` |
| P1.3 | PyO3 `abi3-py311` 切换，wheels 与 CI/文档同步 | `crates/runtime/Cargo.toml`、CI、README | `cargo test --workspace`；`maturin build --locked`；干净环境安装 smoke | 已完成，`8f000b7` |

退出条件：上述测试全绿；现有 Python API 测试无回归；README 以 Python 用户视角更新。

### P2 工具来源抽象 + MCP client

| 任务 | 内容 | 主要改动 | 验收测试 | 状态与提交 |
| --- | --- | --- | --- | --- |
| P2.1 | 内部 `ToolSource` / `ToolCatalog` 抽象：现有 Python worker 迁移为一种 source，调度器、事件、Rust 校验保持 | `crates/tools`、`crates/core`、`crates/protocol` | 现有 tests 全绿；Rust 单测验证多 source 调度与顺序 | 已完成，`6c4deec` |
| P2.2 | 新增 `crates/mcp` client：initialize/capabilities、`tools/list` 分页缓存、`tools/call`、`tools/list_changed`、超时/取消、stdio 进程管理与重连、Streamable HTTP | `crates/mcp`、`crates/runtime` | 单测 + 测试用 stdio/HTTP fixture MCP server 集成测试 | 已完成，`215779a` |
| P2.3 | Python 配置 API：`McpServer(name, command, args, env, url, ...)`；工具命名空间与冲突校验；server/tool 级 allow/deny 与超时；每 turn 工具目录快照 | `python/r_runtime/*`、docs | Python 集成测试：挂载本地 MCP server 并完成 model→tool→model 闭环；server 崩溃/取消/超时行为正确 | 已完成，`02a1bcf` |

退出条件：Python 用户能同时使用自定义 Python 工具和现成 MCP server 工具；MCP server 默认在沙箱外运行的信任边界已写入 `docs/security.md`。

### P3 受信任宿主工具（兼容入口）

| 任务 | 内容 | 主要改动 | 验收测试 | 状态与提交 |
| --- | --- | --- | --- | --- |
| P3.1 | `HostTool(fn, ...)`：显式受信任标记，在宿主进程通过异步桥调用；支持闭包/async；输出上限、超时、取消；文档明确“未沙箱” | `python/r_runtime/*`、`crates/runtime/src/host.rs` | Python 单测/集成：闭包可调用；超时/取消生效；未显式 trusted 时拒绝 | 已完成，`c25c994` |
| P3.2 | 文档与安全说明更新：沙箱工具 vs 宿主工具的对比、何时使用 | `README.md`、`docs/security.md`、`docs/architecture.md` | 文档审查 | 已完成，`9516302` |
| P3.fix | 等待命名空间辅助进程回收，保留直接子进程即时回收断言 | `crates/sandbox` 测试 | `parallel_workers_overlap_and_are_reaped` 连续 30 次通过 | 已完成，`8bf1a8c` |

退出条件：Python 生态已有函数/闭包可低门槛接入，且不存在静默降级。

### P4 Linux 沙箱加固与性能基线

| 任务 | 内容 | 主要改动 | 验收测试 | 状态与提交 |
| --- | --- | --- | --- | --- |
| P4.1 | 安全测试矩阵补齐：symlink 越权、写入白名单、取消/超时后派生进程回收、畸形协议帧、工具崩溃、namespace 不可用 fail-closed | `crates/sandbox`、tests | 真实 bwrap 集成测试全绿 | 已完成，`884a4d5` |
| P4.2 | 实测单次工具调用冷启动与完整工具延迟，记录到 `docs/performance.md` | sandbox benchmark、docs | 本地 release 基准复现，CI 配置自动保存结果（待远程执行） | 已完成，`e2a9a20` |

退出条件：安全矩阵与性能数字可复现并写入文档。

### P5 发布与文档

| 任务 | 内容 | 主要改动 | 验收测试 | 状态与提交 |
| --- | --- | --- | --- | --- |
| P5.1 | manylinux abi3 wheel 构建、干净环境安装、最小 demo 验证 | CI、pyproject、examples、集成测试 | 无常驻源码/Rust 环境安装运行通过 | 已完成，`a788b60` |
| P5.2 | 面向 Python 用户重写 README 与示例；`docs/architecture.md`、`docs/security.md` 同步 | 文档 | 文档审查 | 已完成，`8da95e3` |

退出条件：可发布版本安装即可用；所有需求 R1–R8 有对应测试与文档证据。

## 5. 可追溯性

### 5.1 需求 → 设计与任务 → 代码/测试

| 需求 | 设计决策 | 阶段任务 | 代码位置 | 测试/证据 | 文档 |
| --- | --- | --- | --- | --- | --- |
| R1 | D1, D2, D3 | P1.1, P2.3, P3.1–P3.2, P5.1–P5.2 | `python/r_runtime/tools.py`、`runtime.py`、`examples/*.py` | `tests/python/test_tools_decorator.py`、`tests/integration/test_from_function.py`、两版已安装 wheel 的 quickstart 输出 42 | [README](../../README.md#run-a-tool-without-an-api-key) |
| R2 | D2, D9 | P0.3, P1.1, P2.1, P2.3, P3.1–P3.2, P5.2 | `python/r_runtime/__init__.py`、`runtime.py` | `tests/python/test_public_types.py::PublicApiTests.test_frozen_exports`、`tests/python/test_runtime.py`、全套 43 项单测 | [16 项导出与兼容审查](../../docs/architecture.md#public-python-api) |
| R3 | D1, D4, D6, D7, D8 | P0.3, P1.2, P2.1–P2.3, P3.1, P4.1–P4.2 | `crates/{core,model,tools,protocol,runtime,sandbox}` | Rust 的 `rust_owned_loop_runs_tool_and_resumes_model`、`sse_decoder_handles_chunk_boundaries_and_keepalives`、`parallel_calls_overlap_up_to_the_concurrency_limit`、`validates_tool_names_and_json_schema`、`trims_oldest_turn_at_estimated_input_limit`、`cancellation_mid_tool_batch_preserves_checkpoint_and_skips_queued_call`、`tool_timeout_is_reported_to_model_and_run_continues` | [控制面](../../docs/architecture.md#from-prompt-to-answer)、[性能](../../docs/performance.md) |
| R4 | D5, D6, D8 | P1.2, P2.1, P3.fix, P3.1–P3.2, P4.1, P5.1 | `crates/sandbox`、`python/r_runtime/_worker.py` | `crates/sandbox/src/tests/security.rs`、`only_network_enabled_tool_can_connect_to_host_loopback`、`parallel_workers_overlap_and_are_reaped`、`tests/integration/test_sandbox.py` 的宿主环境隔离与缺失 bwrap 用例 | [隔离边界](../../docs/security.md) |
| R5 | D4, D7, D8 | P2.1–P2.3, P3.1–P3.2 | `crates/tools`、`crates/mcp`、`crates/runtime/src/host.rs`、`python/r_runtime/mcp.py` | `crates/tools/tests/catalog.rs`、`crates/mcp/tests/client.rs`、`tests/integration/test_mcp.py` 和 `test_host_callbacks.py` 混合批次 | [来源与路由](../../docs/architecture.md#tool-sources)、[权限对照](../../docs/security.md) |
| R6 | D5, D8 | P1.2, P2.3, P3.1, P4.1–P4.2, P5.1 | `crates/runtime`、`crates/sandbox`、`python/r_runtime/runtime.py` | `empty_registry_never_discovers_or_probes_bwrap`、`first_call_fails_closed_and_caches_namespace_denial`、`tests/integration/test_sandbox.py` 隐藏 bwrap、`sandbox_latency` | [预检与缓存](../../docs/security.md#limits-and-failure-behavior) |
| R7 | D5, D7, D8 | P1.2, P2.2–P2.3, P3.1, P4.1, P5.1–P5.2 | `crates/{sandbox,tools,mcp}`、`crates/runtime/src/host.rs`、`python/r_runtime/{errors,_bridge}.py` | `malformed_frames_and_crashes_are_classified_without_diagnostics`、`tests/integration/test_sandbox.py`、`test_mcp.py`、`test_host_callbacks.py` | [错误码与处置](../../docs/architecture.md#consuming-results)、[错误脱敏与成功输出边界](../../docs/security.md) |
| R8 | D9, D10 | P1.3, P4.2, P5.1–P5.2 | `crates/runtime/Cargo.toml`、`pyproject.toml`、`.github/workflows/linux.yml` | `tests/integration/test_layout.py`、§5.2 双版本双构建离线实测，CI 目标另列 | [安装](../../README.md#install-on-linux)、[构建与 CI](../../docs/architecture.md#build-and-test-on-linux) |

### 5.2 追溯台账（每个任务完成后更新）

| 任务 | 状态 | 提交 | 验证命令/结果 | 备注 |
| --- | --- | --- | --- | --- |
| P0.1 | 已完成 | `57cf865` | 文档审查 | 本文件 |
| P0.2 | 已完成 | `57cf865`、`edbe899` | 架构图文件审查 | `design/pic/python-first-architecture.excalidraw` |
| P0.3 | 已完成（补测） | `57cf865` | `cargo test --workspace` 42 通过、1 忽略；`PYTHONPATH=python python3 -m unittest discover -s tests/python -v` 28 通过 | Codex 于 2026-12-21 在 `git archive 57cf865` 的独立临时目录复测 P1 前快照，未计作当时的独立验收 |
| P1.1 | 已验证 | `ff8b2ea8fb85f847ee72b90d94470998477bb881`；独立验收测试 `f717fc8f763c3146cf072355444ee465c0a6730f` | `PYTHONPATH=python python3 -m unittest discover -s tests/python -v` 34 通过；`source .venv/bin/activate && maturin develop --locked` 成功；`.venv/bin/python -m unittest discover -s tests/integration -p test_from_function.py -v` 2 通过（真实 bwrap）；独立验收：Python 单测 36 通过（含补充 `@tool()`），集成测试 11 通过（含真实 bwrap 下 `@tool` 异步执行） | Codex 实现并本地验证 / CodeBuddy 独立验收 |
| P1.2 | 已验证 | `fd944c7fcd97471ffe49a1317e776ee93e8c93ab`；独立验收测试 `f717fc8f763c3146cf072355444ee465c0a6730f` | `cargo test --workspace` 44 通过、1 忽略（性能测试）；`PYTHONPATH=python python3 -m unittest discover -s tests/python -v` 35 通过；`source .venv/bin/activate && maturin develop --locked && python -m unittest discover -s tests/integration -v` 10 通过（含隐藏 bwrap）；`cargo fmt --all -- --check` 通过；`cargo clippy --workspace` 成功，4 条既有警告；独立验收：Rust 44 通过/1 忽略、集成 11 通过，新增隐藏 bwrap 下带沙箱工具 run 的 fail-closed 用例（`worker_failed_to_start`、含安装提示、不执行宿主代码、无私有异常文本） | Codex 实现并本地验证 / CodeBuddy 独立验收 |
| P1.3 | 已验证 | `8f000b7d21b6270350a5883b5a67480ae64db2ab` | `cargo test --workspace` 44 通过、1 忽略（性能测试）；`cargo fmt --all -- --check` 通过；`cargo clippy --workspace` 成功，4 条既有警告；`PYTHONPATH=python python3 -m unittest discover -s tests/python -v` 35 通过；`source .venv/bin/activate && maturin build --locked` 成功，`cp311-abi3` 同一 wheel 在 CPython 3.11.18、3.14.4 安装及真实沙箱 smoke 成功，各 10 项集成测试通过（命令如下）；独立验收：重新 `maturin build --locked` 生成 `cp311-abi3` wheel，干净 CPython 3.11.18/3.14.4 安装后 model-only 构造、`test_layout.py` smoke 与 10 项集成测试均通过 | Codex 实现并本地验证 / CodeBuddy 独立验收 |
| P2.1 | 已验证 | `6c4deec3568c433ba51adc72a1fb9b7354476bd7`；独立验收测试 `51cef52d831004c3a8fd1a733cf0fc4385329f6f` | `cargo test -p r-runtime-tools` 6 通过；独立验收：工作区 59 通过/1 忽略，新增 `crates/tools/tests/catalog.rs` 2 项公共 API 用例（多来源路由/冻结快照/冲突拒绝/错误分类/超时） | 多来源快照、重名、校验、跨来源并发/顺序与串行屏障。禁止 schema 自动读取外部文件或 URL |
| P2.2 | 已验证 | `215779aa7b11ac328ab4fc25f70623b68aed5a86`；独立验收测试 `51cef52d831004c3a8fd1a733cf0fc4385329f6f` | `cargo test -p r-runtime-mcp` 3 单测 + 4 集成通过；独立验收：3 单测 + 9 集成通过，新增旧协议版本/可选 listChanged、发现超时、工具过滤与超时覆盖、非法调用结果重连、HTTP 重定向/非法媒体/超长响应、工具名边界与 4096 上限用例 | `crates/mcp/tests/fixture.py` 覆盖 stdio、HTTP JSON/SSE、握手、分页缓存、通知、非法帧、重连、超时与取消 |
| P2.3 | 已验证 | `02a1bcfaac0aa13e5990705e1c86967a299d453f`；独立验收测试 `51cef52d831004c3a8fd1a733cf0fc4385329f6f` | Python 单测 39 通过、集成 18 通过（其中 MCP 7 项）；独立验收：单测 40 通过、集成 24 通过（其中 MCP 13 项），新增参数校验、拒绝过滤/空允许、命名冲突、远程错误与元数据脱敏、stdio 子进程环境隔离、超时/崩溃回收、服务器过滤、发现超时用例 | 导出与兼容审查、双层过滤、超时覆盖、混合真实沙箱批次、通知后跨 turn 刷新、崩溃/取消与子进程回收、HTTP GET 推送与取消通知。信任边界见 `docs/security.md` |
| P3.fix | 已验证 | `8bf1a8c06269c4a9f2908f1f18e46b59d34b336d`；独立验收测试 `635e506dbdb27fcf7016b32aea3028aabec260b6` | 独立验收：`cargo test -p r-runtime-sandbox --lib parallel_workers_overlap_and_are_reaped` 连续 30 次通过（0 失败） | 仅改测试，保留直接子进程即时回收、全部后代消失（1 秒内有界等待）和原并发耗时断言，未弱化安全断言 |
| P3.1 | 已验证 | `c25c994f45660b47a0cb2f1b68d4b759b6e80c60`；独立验收测试 `635e506dbdb27fcf7016b32aea3028aabec260b6` | 独立验收：`cargo fmt --all -- --check` 通过；`cargo clippy --workspace` 无警告；`cargo test --workspace` 60 通过、1 忽略；`maturin develop --locked` 成功；Python 单测 43 通过；集成 35 通过（HostTool 11 项连续 5 次通过） | `HostTool` 显式信任、闭包、异步、参数校验、三来源同批执行、并发顺序、上下文、恢复、超时、取消、输出限制与脱敏；补充同步并发无 GIL 死锁、异步超时后容量恢复、排队等待槽位时取消不执行且不泄漏槽位、注册后信任撤销不执行回调、拒绝将 `PythonTool` 包装为 `HostTool` 用例 |
| P3.2 | 已验证 | `9516302db6b79b8441fb8a9dfeaa61d161743775`；独立验收测试 `635e506dbdb27fcf7016b32aea3028aabec260b6` | 独立验收：审查 README、`docs/security.md`、`docs/architecture.md`：三来源对照表、HostTool 未沙箱与显式信任、与沙箱工具/MCP 对比、从 `@tool`/`PythonTool` 迁移指引及“失败不降级到宿主”均明确 | D2/D8 兼容性审查与宿主权限、取消限制说明 |
| P4.1 | 已验证 | `884a4d54cf31192597535f3aa0aee4840eca8279`；独立验收测试 `2166b16a63e246bfbfccd814e47c26aed1e79c02` | 独立验收：`cargo fmt --all -- --check` 通过；`cargo clippy --workspace` 无警告；`cargo test --workspace` 65 通过、1 忽略；`maturin develop --locked` 成功；Python 单测 43 通过、集成 35 通过；`cargo test -p r-runtime-sandbox --lib` 连续 5 次各 15 通过、1 忽略；`reaps_worker` 两项连续 10 次通过 | 真实 bwrap 验证嵌套挂载、符号链接、写白名单、取消与超时后进程树 1 秒内消失、畸形帧、超限、崩溃与脱敏。补充成功响应携带非空 error 字段拒绝用例；响应校验拒绝未知字段、非对象/数组帧、错误响应非空 value、截断与尾随文档，失败保持关闭且无诊断泄漏 |
| P4.2 | 已验证（本地复现，CI 基准待记录） | `e2a9a20e0cee948ee443b7bee92f233a531ec180` | 独立验收：`cargo test --locked --release -p r-runtime-sandbox sandbox_latency -- --ignored --nocapture` 通过，各组 100 个样本；本次实测 p50/p95（ms）为启动 16.79/19.65、完整调用（已缓存探测）73.76/75.65、首次完整调用 78.84/82.09，与文档记录一致 | `docs/performance.md` 环境、计时范围、5 次预热丢弃、nearest-rank p50/p95 与测试实现一致；每次调用使用新进程；`.github/workflows/linux.yml` 的 `test` 作业包含该命令，CI 运行记录待分支发布后补充 |
| P5.1 | 已验证（本地） | `a788b60da613c9ac2e55ffd0bf4e27fdc85c1c30` | 两种构建各用同一份 cp311-abi3 wheel 在 CPython 3.11.18 和 3.14.4 离线安装，四次均输出 42，集成各 36 通过 | CI 增加双版本安装与真实沙箱集成、基准归档。补充 worker 环境隔离测试 |
| P5.2 | 已验证（本地） | `8da95e323eec4eedd7f8af6c35b3ec745c68ab48` | README 中 5 个 Python 代码块语法通过，前两个与示例逐字一致；架构文档导出表与 `r_runtime.__all__` 的 16 项一致，README 和 docs 的本地链接及锚点已核对 | 保持现有 Python API；`Runtime` 是运行入口。README 随 wheel 写入 METADATA |

#### P5 本地验证（Codex，2026-12-21）

Linux x86_64，bubblewrap 0.11.1，rustc 1.100.1，Maturin 1.16.0。以下命令在仓库根目录执行。

```bash
export PATH="$HOME/.cargo/bin:$PATH"
set -e
cargo fmt --all -- --check
cargo clippy --workspace
cargo test --workspace
cargo test --locked --release -p r-runtime-sandbox sandbox_latency -- --ignored --nocapture
source .venv/bin/activate
maturin develop --locked
python -m unittest discover -s tests/python -v
python -m unittest discover -s tests/integration -v
```

- 格式通过，Clippy 无警告。Rust 工作区 65 通过、1 忽略，单独执行 release 基准 1 通过。
  三组各 100 次，p50/p95（ms）依次为 startup 16.83/18.44、full-cached-probe
  74.44/76.86、full-first-call 79.44/83.17。release 链接器提示忽略已弃用的优化设置 `1`。
- 仓库虚拟环境 CPython 3.11.18 开发安装成功，Python 单测 43 通过、集成 36 通过。
  另在仅含跟踪的 Python 包源码和单测的目录运行
  `PYTHONPATH=python python3 -m unittest discover -s tests/python -v`，系统 CPython 3.14.4 下 43 通过。

从新 shell 在仓库根目录构建。下列安装验证在子 shell 的临时目录执行，另将
`cp` 命令中的 `target/p5/release` 替换为 `target/wheels` 重复安装部分验证开发构建。

```bash
export PATH="$HOME/.cargo/bin:$PATH"
set -e
source .venv/bin/activate
maturin build --locked
maturin build --locked --release -i python3.11 --out target/p5/release
deactivate
(
set -e
dist=$(mktemp -d)
cp target/p5/release/*-cp311-abi3-manylinux_2_39_x86_64.whl "$dist/"
cp --parents examples/*.py tests/integration/*.py crates/mcp/tests/fixture.py "$dist/"
cd "$dist"
echo "$dist"
export PATH="$HOME/.local/bin:/usr/bin:/bin"
test ! -e Cargo.toml && test ! -e python/r_runtime
if command -v rustc || command -v cargo; then exit 1; fi
for v in 3.11 3.14; do
    uv venv --python "$v" "$dist/$v"
    py="$dist/$v/bin/python"
    "$py" -V
    uv pip install --python "$py" --no-index --no-deps ./*.whl
    "$py" -I tests/integration/test_layout.py
    "$py" -I -m unittest discover -s tests/integration -p test_context.py -v
    answer=$("$py" -E examples/quickstart.py)
    echo "$answer"
    test "$answer" = 42
    "$py" -I -m unittest discover -s tests/integration -v
done
)
```

两次构建的文件名均为 `r_runtime-0.1.0-cp311-abi3-manylinux_2_39_x86_64.whl`。
已核对 wheel 内部 WHEEL 标签、`_native.abi3.so`、`_worker.py`、README 元数据。
本次 release 文件的 SHA-256 为 `71e53bab113e60638d1febf4d3a6c1cca82d9153815a7b4086df2012fe06d3cd`。
每个临时目录仅携带 wheel、示例、集成测试与 MCP fixture，未安装项目源码或构建工具。
本机有 Rust，但安装和运行期间 PATH 中没有 cargo 或 rustc。

| CPython | 构建 | 安装位置与真实 worker 检查 | 无沙箱工具的模型测试 | quickstart | 完整集成（含前述模型测试） |
| --- | --- | --- | --- | --- | --- |
| 3.11.18 | dev / release | 均通过 | 各 2 通过 | 均为 42 | 各 36 通过 |
| 3.14.4 | dev / release | 均通过 | 各 2 通过 | 均为 42 | 各 36 通过 |

**发布前待办与边界**

- 已检查 Linux 工作流 YAML 和 shell 语法，未推送、未运行 GitHub Actions。manylinux_2_28 x86_64、
  conda/pyenv 布局及带运行 ID 的 CI 基准仍待远程验证。本地 manylinux_2_39 结果不能证明旧 glibc 兼容性。
  非 Linux 平台、自由线程 CPython、真实模型服务和发布到包索引均不在本次验证范围内。
- 旧实验脚本已从 Git 跟踪中移除并忽略，本地原件与既有历史未改写。历史曾含凭据，
  发布前需由凭据所有者处理撤销或轮换并评估历史清理。本次未使用真实密钥。
  当前跟踪文件的密钥模式检查未发现匹配。worker 环境隔离不保护授权目录内的文件。
- §5.1 对应 R1–R8 均有本地实现、测试和文档证据。P5 未修改公开 API 或放宽沙箱权限。

独立验收记录（CodeBuddy，2026-12-21）：审查 P5 提交 `a788b60`（P5.1）、`8da95e3`（P5.2）与 `9570772`（方案台账）；未发现实现缺陷、需求偏差或测试覆盖缺口，无需新增测试提交。独立复测命令与结果：`cargo fmt --all -- --check` 通过；`cargo clippy --workspace` 无警告；`cargo test --workspace` 65 通过、1 忽略（性能基准，各套件 core 15、mcp 3+9、model 14、runtime 1、sandbox 15+1 忽略、tools 6+2）；`maturin develop --locked` 成功；仓库虚拟环境 `python -m unittest discover -s tests/python -v` 43 通过；`python -m unittest discover -s tests/integration -v` 36 通过（真实 bwrap 与本地 MCP fixture）；`PYTHONPATH=python python3 -m unittest discover -s tests/python -v` 在系统 CPython 3.14.4 无本机编译扩展时 43 通过；`cargo test --locked --release -p r-runtime-sandbox sandbox_latency -- --ignored --nocapture` 1 通过（本次本机 startup p50/p95 16.70/17.62 ms、full-cached-probe 69.12/71.25 ms、full-first-call 74.01/79.68 ms，与 `docs/performance.md` 记录一致于方法而非固定数值）。P5.1 独立构建与安装：`maturin build --locked` 与 `maturin build --locked --release -i python3.11` 均生成 `r_runtime-0.1.0-cp311-abi3-manylinux_2_39_x86_64.whl`，wheel 含 `r_runtime/_native.abi3.so`、`_worker.py`、`Tag: cp311-abi3-manylinux_2_39_x86_64`、`Requires-Python: >=3.11` 及 README 元数据；两份同一 wheel 分别在干净临时目录用 `uv` 创建 CPython 3.11.18 与 3.14.4 虚拟环境（PATH 仅含 `$HOME/.local/bin:/usr/bin:/bin`，确认无 `cargo`/`rustc`、无 `Cargo.toml` 与源码包），经 `--no-index --no-deps` 离线安装后 `tests/integration/test_layout.py`、`test_context.py` 2 项、`examples/quickstart.py` 输出 42 与完整集成 36 项均通过（dev/release × 3.11/3.14 四组全通过）。工作流静态核对：wheel 作业在 3.11 以 manylinux_2_28 x86_64 构建并校验 cp311-abi3 文件名；model-only 作业在 3.11/3.14 离线安装运行；installed 自托管作业在 3.11/3.14 离线装同一 wheel、检查无源码/Rust 并运行布局、quickstart 与集成测试；test 作业含 fmt、clippy、test、基准归档与 Python 单测。远程 GitHub Actions 未执行，manylinux_2_28、conda/pyenv 布局与 CI 基准记录仍待分支发布后按 `docs/performance.md` 补录。P5.2 独立核对：README 5 个 Python 代码块语法通过，前两个与 `examples/my_tools.py`、`examples/quickstart.py` 逐字一致；README 与 docs 本地链接及锚点无缺失；`r_runtime.__all__` 16 项导出与 `docs/architecture.md` 导出表、兼容审查记录一致；示例无密钥或硬编码凭据，跟踪文件密钥模式扫描无匹配；P0.3 在 `57cf865` 的 43 个 Rust 测试属性（42 通过、1 忽略）及 28 个 Python 测试与台账记录一致；P0–P5 所引用提交均存在，R1–R8 追溯行中的代码路径、命名测试与文档锚点均有实际证据。`tests/python/my_test.py` 经 `git check-ignore` 确认被忽略、`git cat-file -e HEAD:tests/python/my_test.py` 返回 128 不在 HEAD，`a788b60` 已移出跟踪；历史提交仍保留旧脚本内容，凭据撤销/轮换与历史清理留待所有者发布前处理（本次未读取或输出其内容）。其余风险与边界：`CLAUDE.md` 第 56 行仍写“No CI is configured on `main` yet”，与现有 `.github/workflows/linux.yml` 过时，已报告协调者未改动；本次未修改实现代码或公开 API。

#### P4 本地验证（Codex，2026-12-21，Linux，Rust 测试与性能基准使用系统 CPython 3.14.4，Python 测试使用仓库虚拟环境 CPython 3.11.18）：

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo fmt --all -- --check  # 通过
cargo clippy --workspace  # 通过，无警告
cargo clippy -p r-runtime-sandbox --all-targets  # 通过，无警告
cargo test --workspace  # 65 通过，1 忽略（下行单独运行）
cargo test --locked --release -p r-runtime-sandbox sandbox_latency -- --ignored --nocapture  # 1 通过
source .venv/bin/activate
maturin develop --locked  # 成功，cp311-abi3
python -m unittest discover -s tests/python -v  # 43 通过
python -m unittest discover -s tests/integration -v  # 35 通过，含隐藏 bwrap 后拒绝执行
```

P4.1 限定私有 v1 响应为单个 JSON 对象，拒绝未知字段、带非空值的错误响应和管道读取错误。
取消与超时测试要求宿主 procfs 可用且系统能回收被重新托管的进程。P4.2 本机 release 链接器
提示忽略已弃用的优化设置 `1`，构建与测量成功。分支发布后从 Linux 工作流 `test` 作业记录运行 ID、
提交、环境与三组结果，见 `docs/performance.md`。

独立验收记录（CodeBuddy，2026-12-21）：审查提交 884a4d5（P4.1）与 e2a9a20（P4.2），新增仅测试提交 `2166b16a63e246bfbfccd814e47c26aed1e79c02`（P4.verify，补充畸形协议帧矩阵中成功响应携带非空 error 字段的拒绝用例；未改实现代码）。验收命令与结果：`cargo fmt --all -- --check` 通过；`cargo clippy --workspace` 无警告；`cargo test --workspace` 65 通过、1 忽略（基准默认忽略）；`maturin develop --locked` 成功（cp311-abi3）；`python -m unittest discover -s tests/python -v` 43 通过；`python -m unittest discover -s tests/integration -v` 35 通过（真实 bwrap 与本地 MCP fixture）；`cargo test -p r-runtime-sandbox --lib` 连续 5 次各 15 通过、1 忽略；取消/超时进程树回收两项 `reaps_worker` 连续 10 次通过；基准独立复现 `cargo test --locked --release -p r-runtime-sandbox sandbox_latency -- --ignored --nocapture` 通过，输出 Linux 7.0.0-30-generic x86_64、bubblewrap 0.11.1、rustc 1.100.1、Python 3.14.4、i7-10875H，startup p50/p95 16.79/19.65 ms、full-cached-probe 73.76/75.65 ms、full-first-call 78.84/82.09 ms（与 docs/performance.md 记录相符；每组 5 次预热丢弃、100 样本、nearest-rank p50/p95、每次新进程及计时口径与实现一致；CI workflow 命令一致，CI 运行记录待分支发布后补充）。独立核验 P4.1 安全矩阵：嵌套只读/可写挂载与符号链接不能越权读取或修改宿主/受保护文件，写白名单外写入失败且授权输出持久化；配置符号链接解析到禁止或受保护根时策略拒绝；取消与超时后直接子进程、worker、子进程与孙进程均在 1 秒内从宿主 procfs 消失，断言未弱化；畸形帧（空输出、非 JSON、位置数组、未知字段、版本不符、缺字段、错误响应非空 value、成功响应非空 error、截断、多文档、超大帧/stderr/结果）与工具崩溃/信号退出分类正确且不泄漏 canary；user namespace 探测失败与缺失/不可用 bwrap 均 fail-closed 且缓存失败，不执行工具也不回退宿主执行。响应校验改动仅在既有沙箱执行路径内收紧（拒绝未知字段、非对象帧、错误响应非空 value、读管道错误），未发现 P1–P3 行为回归或宿主降级路径。未发现 P4 实现缺陷或需求偏差。

#### P3 本地验证（Codex，2026-12-21，Linux / CPython 3.11.18）

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo fmt --all -- --check  # 通过
cargo clippy --workspace  # 通过，无警告
cargo test --workspace  # 60 通过、1 忽略（既有性能测试）
source .venv/bin/activate
maturin develop --locked  # 成功，cp311-abi3
python -m unittest discover -s tests/python -v  # 43 通过
python -m unittest discover -s tests/integration -v  # 31 通过（含真实 bwrap 和本地 MCP）
python -W error -m unittest discover -s tests/integration -p test_host_callbacks.py -v  # 7 项，连续 5 次通过
```

P3.1 使用本地模型适配器，无需外部服务。每次运行绑定调用方 asyncio 事件循环与上下文。
宿主回调不受沙箱隔离，超时或取消只能请求协作退出，不能强制终止执行中的线程或撤销副作用。
未退出的回调继续占用宿主并发名额。输出上限约束返回的 JSON，不能限制宿主内存分配。

P3.fix 复现并检查了 `/proc/<pid>/stat`，观察到直接子进程回收后，已被重新托管的
`bwrap` 命名空间辅助进程短暂处于 Z 状态。测试仍立即断言 3 个直接子进程消失，
对其余跟踪到的 PID 最多轮询 1 秒，仍存在则失败。该等待不计入批次耗时，生产代码未变。

独立验收记录（CodeBuddy，2026-12-21）：验证提交 `635e506dbdb27fcf7016b32aea3028aabec260b6`（仅测试改动，未改实现代码）补充 P3.1 独立边界用例：同步并发 HostTool 回调使用线程屏障确认无 GIL 死锁、异步回调超时后下一次调用可复用容量、排队等待宿主槽位时取消运行不会执行排队回调且释放后槽位可复用、Runtime 注册后撤销信任不会执行回调、拒绝将 `PythonTool` 当作 `HostTool` 注册；`design/docs/python-first-plan.md` 台账更新见后续 `P3.verify:` 提交。验收命令与结果：`cargo fmt --all -- --check` 通过；`cargo clippy --workspace` 无警告；`cargo test --workspace` 60 通过、1 忽略（既有性能测试）；`maturin develop --locked` 成功（cp311-abi3）；`python -m unittest discover -s tests/python -v` 43 通过；`python -m unittest discover -s tests/integration -v` 35 通过（真实 bwrap 与本地 MCP fixture；HostTool 11 项连续 5 次通过）；`cargo test -p r-runtime-sandbox --lib parallel_workers_overlap_and_are_reaped` 连续 30 次通过。独立核验 R1–R8 与 P3 验收项：HostTool 仅接受字面 `trusted=True`，注册与调用前均校验信任，缺失/假值/非布尔值及篡改均拒绝且不静默回退；同步/异步回调、闭包、绑定方法与 `partial` 可用；名称/描述/schema 推断与显式覆盖正确；HostSource 作为 `ToolSource` 经 ToolCatalog/ToolScheduler 调度，核心 crate 不感知来源，真实沙箱 Python 工具 + MCP + HostTool 同批执行通过；输出上限按 UTF-8 字节约束并脱敏，超时/取消/错误分类正确且不泄漏异常文本或密钥；取消排队等待与超时后槽位不会泄漏；公开 `__all__` 仅新增 `HostTool`，兼容审查已更新。P3.fix 提交 8bf1a8c 仅改测试，仍立即断言 3 个直接子进程被回收、所有后代在 1 秒内有界消失并保留原并发耗时断言，未弱化沙箱安全断言。P3.2 文档明确 HostTool 在宿主进程未沙箱运行、必须显式信任、与沙箱 `@tool`/`PythonTool` 及 MCP server 的对比、迁移指引和不降级保证。P1/P2 既有测试全部通过，无回归。未发现 P3 实现缺陷或需求偏差。备注：`cargo clippy --workspace --all-targets` 在既有 `crates/model/src/lib.rs:1148` 测试辅助函数上有一条 `clippy::type_complexity` 提示，非 P3 改动，要求的 `cargo clippy --workspace` 无警告。

#### P2 本地验证（Codex，2026-12-21，Linux / CPython 3.11）

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo fmt --all -- --check  # 通过
cargo clippy --workspace  # 通过，无警告
cargo test --workspace  # 52 通过、1 忽略（既有性能测试）
source .venv/bin/activate
maturin develop --locked  # 成功，cp311-abi3
python -m unittest discover -s tests/python -v  # 39 通过
python -m unittest discover -s tests/integration -v  # 18 通过
```

P2 使用本地模型适配器和本地 MCP fixture，未接入外部服务。MCP 仅支持工具能力，同一服务器串行调用，HTTP 取消为尽力通知，stdio 仅直接管理子进程。超时或取消不能撤销既有副作用。P2.3 同时整理调度器结果类型和 seccomp 系统调用编号转换，消除 P1 的 4 条 lint 警告，沙箱权限不变。

独立验收记录（CodeBuddy，2026-12-21）：验证提交 `51cef52d831004c3a8fd1a733cf0fc4385329f6f`（仅测试改动，未改实现代码）补充 P2.1 公共 API 多来源目录用例、P2.2 MCP 边界/超时/HTTP 传输用例与 P2.3 Python 集成用例；`design/docs/python-first-plan.md` 台账更新见后续 `P2.verify:` 提交。验收命令与结果：`cargo fmt --all -- --check` 通过；`cargo clippy --workspace` 通过（无警告）；`cargo test --workspace` 59 通过、1 忽略（既有性能测试）；`maturin develop --locked` 成功（cp311-abi3）；`python -m unittest discover -s tests/python -v` 40 通过；`python -m unittest discover -s tests/integration -v` 24 通过（其中 MCP 13 项，真实 bwrap 与本地 MCP fixture）。独立核验 R1–R8：现有 Python API/事件/错误分类通过，无沙箱工具构造与 model-only 运行不探测 bwrap，隐藏 bwrap 下沙箱工具 fail-closed，MCP server 默认沙箱外信任边界已写入 `docs/security.md`，`__all__` 仅做加法且兼容审查已更新，README MCP 示例 API 与实现一致。未发现 P2 实现缺陷或需求偏差。备注：重复运行沙箱 lib 测试时观察到既有测试 `parallel_workers_overlap_and_are_reaped` 的 `/proc/{pid}` 即时检查间歇失败（如 `for i in $(seq 1 20); do cargo test -p r-runtime-sandbox --lib parallel_workers_overlap_and_are_reaped; done` 可在个别次报 `unreaped PID`，随后该 PID 立即消失；另有极少数并发运行时报其他沙箱既有测试断言失败，最终完整工作区测试通过）；该测试来自 P2 前提交 `32dab0e`，非 P2 改动引入。

#### P1 本地验证与独立验收

P1.3 本地安装验证使用 `manylinux_2_39_x86_64` wheel。CI 的 `manylinux_2_28` 构建另行验证。

独立验收记录（CodeBuddy，2026-12-21）：验证提交 `f717fc8f763c3146cf072355444ee465c0a6730f`（仅测试改动）补充 `@tool()` 与隐藏 bwrap 下带沙箱工具运行的 fail-closed 集成用例；`design/docs/python-first-plan.md` 台账更新见后续 `P1.verify:` 提交。验收命令：`cargo test --workspace`（44 通过、1 忽略）、`cargo fmt --all -- --check`、`cargo clippy --workspace`（4 条既有警告）、`PYTHONPATH=python python3 -m unittest discover -s tests/python -v`（36 通过）、`.venv/bin/python -m unittest discover -s tests/integration -v`（11 通过）、干净 CPython 3.11.18/3.14.4 venv 安装 `maturin build --locked` 生成的 `cp311-abi3-manylinux_2_39_x86_64` wheel 后执行 model-only 构造、`python -I tests/integration/test_layout.py` 与集成测试（各 11 通过）。未发现 P1 实现缺陷或需求偏差。

```bash
source .venv/bin/activate && maturin build --locked
test -f target/wheels/*-cp311-abi3-*.whl
for v in 3.11 3.14; do
    uv venv --python "$v" "target/verified-$v" &&
    uv pip install --no-index --no-deps --python "target/verified-$v/bin/python" target/wheels/*-cp311-abi3-*.whl &&
    "target/verified-$v/bin/python" -I tests/integration/test_layout.py &&
    "target/verified-$v/bin/python" -I -m unittest discover -s tests/integration -v || exit 1
done
```

### 5.3 协作与提交约定

- 每个提交信息的首行使用任务编号：`P1.2: ...`，并在正文说明对应需求 ID。
- Codex 负责实现任务并更新台账的“提交/备注”列；CodeBuddy 负责依据本方案编写/运行验收测试并在报告中标注任务编号；Claude 审核 diff、追溯完整性和阶段门禁。
- 阶段门禁：任务测试未通过或现有回归未消除时，不进入下一阶段。
- 变更设计决策时，先更新本文件版本与日期，再更新架构图和相关代码。

## 6. 风险与缓解

| 风险 | 缓解 |
| --- | --- |
| `@tool` 自动推断 import root 在安装包/单文件脚本下不一致 | 以 `inspect.getsourcefile` / 模块 `__file__` 推断，提供显式 `import_roots=` 覆盖；测试覆盖两种布局 |
| 懒加载沙箱探测导致首次调用延迟 | 只探测一次并缓存；提供显式 `Runtime.check_sandbox()`（或等价）便于启动时预热 |
| MCP 协议版本/传输差异 | 固定 client 协议版本握手，先支持 stdio + Streamable HTTP，测试 fixture 覆盖；未知能力拒绝而非猜测 |
| MCP server 不受沙箱隔离的误解 | 文档和安全说明显著标注；配置 API 命名与日志事件体现来源 |
| 宿主工具被误当作沙箱工具 | 类型分离（`HostTool` vs `PythonTool`）+ 必须显式 trusted + 安全文档对比表 |
| abi3 切换引入 PyO3 功能限制 | 现有代码为高层封装；切换后跑完整 Python/Rust/集成测试 |