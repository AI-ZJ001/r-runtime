# r-runtime 第一版详细设计方案

## 设计状态

本文是第一版实现方案。当前仓库已完成一个可运行原型，包含 Rust-owned Agent Loop、DeepSeek provider、Python tool worker 和 Linux bubblewrap/seccomp 沙箱。目标是继续把原型收敛成可发布的 Python 包。

首发目标限定为 Linux。Python API、运行协议和 Rust 沙箱接口按可扩展方式组织，后续可以增加 macOS、Windows 后端和其他执行器。不同平台的安全能力需要分别测试，不能把 API 相同理解为隔离能力相同。

## 目标与边界

### 第一版需要交付

- 用户可以安装 Python 包并 `import r_runtime`。
- Rust 维护 Agent Loop 状态、工具调用关联、运行限制和事件顺序。
- Rust Runtime 默认通过 Rust `ModelProvider` trait 调用模型。Python async adapter 是可选扩展。
- Python 工具能在独立 Worker 进程中执行。
- Linux Worker 由 Rust 生成沙箱配置，通过 bubblewrap 建立文件系统和命名空间限制，并由 Rust 生成 seccomp 策略。
- 沙箱无法满足所需能力时拒绝执行，不静默转为普通 Python 子进程。
- 安装 wheel 后，Python 扩展、Worker 模块和依赖检测都能正常工作。

### 当前原型已验证

- Rust workspace 测试覆盖模型 SSE 解析、Rust loop 工具闭环、工具 schema 和 Linux worker 沙箱。
- Linux 集成测试在真实 bubblewrap 环境中验证授权文件读取、越权文件拒绝、子进程继承隔离和网络拒绝。
- Sandbox backend 使用 FD-based bubblewrap mounts 固定已校验的目录对象，避免只把可变路径字符串交给后续挂载阶段。工具 Worker 的软硬 rlimit 同时设置，避免工具自行把限制调高。
- CPython 3.12 wheel 可以在干净虚拟环境安装，DeepSeek provider 的本地 SSE mock、Python async adapter 和 Python async cancellation 已通过 smoke test。

### 第一版不承担

- Rust 重写模型 SDK、Prompt、RAG 或业务逻辑。
- 把 Agent Loop 和工具调度交给 Python asyncio 驱动。
- 任意闭包、lambda、捕获宿主 Python 对象的函数进入沙箱。
- 多 Agent、持久化会话、插件市场或远程 Worker。
- Docker、容器守护进程或用户必须编写容器配置。
- 宣称 Python 宿主进程本身被沙箱隔离。

沙箱保护对象是工具 Worker 及其子进程。调用方 Python 进程、模型适配器和调用方显式授权的文件仍在宿主权限下运行。

## 第一版关键决策

| 领域 | 决策 | 理由 |
|---|---|---|
| Python 接入 | PyO3 + Maturin mixed project | Python API 可用纯 Python 编写，复杂状态和策略由 Rust 提供 |
| Agent Loop | Rust Tokio Runtime 负责完整运行循环 | 让调度、并发、取消、超时和事件生命周期由一个控制面拥有 |
| 模型调用 | Rust `ModelProvider` trait 为主，Python async adapter 可注册 | Rust provider 直接用 Rust async I/O，Python 生态保留为可选扩展 |
| 工具调用 | 注册描述可序列化，Worker 通过 import path 加载 | 不传 Python callable 或进程内对象越过安全边界 |
| 工具执行 | Rust 工具执行器为主，Python 工具由 Rust 启动受限 Worker | Rust 掌控工具调度和生命周期，Python 函数仍可接入 |
| Linux 文件隔离 | bubblewrap mount namespace 与只读/可写绑定 | 给 Worker 建立受限文件系统视图 |
| Linux 网络隔离 | bubblewrap network namespace，默认无网络 | 默认让工具 Worker 无外网，模型网络请求仍在宿主进程 |
| Linux 系统调用 | Rust 生成 seccomp-BPF 策略 | 限制不需要的系统调用，策略由 Rust 代码维护 |
| 沙箱进程启动 | Rust Tokio 直接管理 bubblewrap 与 Worker | Python 不拼接命令、不管理工具进程 |
| 沙箱不可用 | fail closed | 不能把“安全执行”悄悄降成普通执行 |
| 工具调度 | Rust Tokio 有界并发；工具默认串行，声明 parallel-safe 后可并行 | 对安全独立的工具利用 Rust 调度能力，不误并行有副作用的工具 |
| 会话存储 | 仅进程内 | 先不引入磁盘格式和恢复兼容负担 |

Linux 第一版使用 bubblewrap 建立文件系统和 namespace 隔离，Rust 生成并应用 seccomp 规则。Rust Tokio Runtime 直接管理受限进程，不需要额外 Python 调度器，也不要求 Docker。bubblewrap 和 Linux 内核执行实际隔离，Rust 拥有策略、工具生命周期和并发控制。Codex 采用类似的 Rust runtime、bubblewrap 与 seccomp 组合。[Codex Linux sandbox](https://github.com/openai/codex/tree/main/codex-rs/linux-sandbox) [OpenAI sandbox 说明](https://openai.com/index/inside-the-codex-sandbox/)

Landlock 不作为首版严格沙箱的替代路径。它可作为后续 Linux 后端或额外防护层评估。内核能力必须在启动时实测。不能只根据内核版本字符串判断功能存在。[Linux Landlock 文档](https://docs.kernel.org/userspace-api/landlock.html)

## 架构和运行边界

```text
┌──────────────────────────── Python API ─────────────────────────────────┐
│ await runtime.run(...) · async for runtime.stream(...)                  │
│ Python model adapter (optional) · Python tools declared by import path  │
└────────────────────────────────┬───────────────────────────────────────┘
                                 │ PyO3 async bridge
                                 ▼
┌────────────────────── Rust Tokio Agent Runtime ─────────────────────────┐
│ Agent Loop · Session State · ModelProvider · Tool Scheduler             │
│ concurrency · events · cancellation · budgets · error lifecycle         │
└────────────────┬──────────────────────────────────┬────────────────────┘
                 │ native Rust provider / Python     │ Python Tool request
                 │ async adapter bridge              ▼
                 │                 ┌──────── Rust Sandbox Backend ───────┐
                 │                 │ policy · process lifecycle · seccomp │
                 │                 └─────────────────┬────────────────────┘
                 │                                   ▼
                 │                 ┌──────── Linux OS sandbox ───────────┐
                 │                 │ bubblewrap namespaces · mounts      │
                 │                 │ Python Tool Worker inside boundary  │
                 │                 └─────────────────────────────────────┘
```

Rust 拥有 Agent Loop、Session 状态、工具调度和 Tokio runtime。PyO3 将 `Runtime.run()` 暴露为 Python awaitable，把 Rust async task 与 Python 当前 asyncio loop 桥接。模型可以实现为 Rust `ModelProvider`，也可以通过 async bridge 调用 Python adapter。Python 工具在独立 Worker 中运行，由 Rust 启动和回收。跨边界使用明确协议和注册描述，不把闭包或任意 Python 对象交给 Rust 执行。

Rust Core 直接调用 Rust Sandbox Backend，校验 ToolRequest，生成 bubblewrap 配置和 seccomp filter，并通过 Tokio 启动和监督 Python Worker。公开 Python API 不暴露原始沙箱 argv。

### 为什么 Runtime 由 Rust 主控

Rust Tokio 调度模型请求、工具执行和并行上限。Python asyncio 仍拥有应用主线程；只有使用 Python model adapter 时才需要桥接 Python awaitable。不能在 Rust `.await` 期间持有 GIL，也不能在 Rust Core 里保存 borrowed Python 引用。取消由 Rust CancellationToken 驱动，并继续取消 Python awaitable 与沙箱 Worker。

Python `ModelAdapter` 是用户显式提供的宿主扩展代码，拥有宿主 Python 进程权限。它不会因为 Rust Runtime 管理 Agent Loop 就自动进入沙箱。要隔离模型插件，后续可增加单独的 provider Worker 和授权协议；第一版不为模型 SDK 子进程化增加这个复杂度。

### 为什么沙箱使用子进程

同进程里不能只限制一个 Python 函数而保留宿主其余代码的权限。进程边界允许 Linux 内核将文件、网络和系统调用限制应用到 Worker 及其派生进程，同时模型 adapter 继续运行在宿主 Python 进程中。

## Agent Loop 设计

### 状态

```text
Created
  └─ start(input) → AwaitingModel
       └─ model response → ValidatingResponse
            ├─ final answer → Completed
            └─ tool calls → AwaitingToolResult
                 └─ tool result → AwaitingModel

任意非终态 ─ cancel() → Cancelled
任意非终态 ─ unrecoverable error → Failed
```

Rust Core 持有当前对话消息、轮数、待处理工具调用、终态、事件序号和限制计数。每次状态转移校验来源状态和输入。状态机不保存模型 SDK 对象或 Python 工具对象。

### Rust 内部协议

Rust 内部使用 typed `Action` 表示 `RequestModel`、`RunTools`、`Completed` 和 `Failed`。Action 只在 Rust Runtime 内部流转，不把 loop 的每个状态转移暴露给 Python facade。Python API 只看到运行结果、公开事件和稳定错误类型。

`RunState` 由 Rust 独占修改。外部调用通过 `Runtime.run()`、`Runtime.stream()` 和 `RunHandle.cancel()` 进入 Rust async task。测试可通过 Rust 单元测试直接驱动状态转移，不需要 Python 再维护一份状态机。

Python asyncio 保留应用主线程，Rust Tokio 在后台驱动 Agent Loop。使用 Python `ModelAdapter` 时，两种 async runtime 通过 `pyo3-async-runtimes` bridge 互通，并不是把它们合并成一个 loop。该 bridge 提供 Future/awaitable 转换，但 GIL、event loop 生命周期和 task cancellation 仍是首版必须单独验证的技术风险。[PyO3 async guide](https://pyo3.rs/main/ecosystem/async-await) [pyo3-async-runtimes](https://docs.rs/pyo3-async-runtimes/latest/pyo3_async_runtimes/)

### 默认 Loop 在哪一层

默认多轮循环完整运行在 Rust Tokio task 中。Rust 决定何时调用模型、处理模型流、调度工具、收集结果和结束 turn。Python facade 不实现第二份 Agent loop。

模型调用由 `ModelProvider` trait 抽象，native provider 在 Tokio 内执行。Python adapter 是可选 bridge，返回的 Python awaitable 由 PyO3 async runtime bridge 转成 Rust Future。工具执行由 `ToolExecutor` trait 抽象，Python 工具经 Rust sandbox backend 执行。

第一版不开放任意 `decide(state)` hook。该接口会让 Rust 与 Python 对状态、动作语义形成双重权威。后续如果确实要支持 Plan-and-Execute 或自定义策略，可以增加版本化的 `AgentPolicy` / `Action` 协议，继续由 Rust 做边界校验。

### 模型流式输出

Rust provider 返回统一 model event stream。Python adapter 把 SDK 专有流事件转换成相同协议，再由桥接层提供给 Rust loop。Rust 负责事件序号、有界缓冲和背压，不将 provider 类型放入 Core。Python adapter 的 async iterator bridge 每次向 Rust 侧拉取一个 Python `__anext__()` awaitable，保持背压；取消时关闭 generator 并取消当前 awaitable。

第一版限制为文本增量、工具调用和模型完成事件。多模态输入、图片文件句柄和 provider-specific reasoning 元数据不纳入首版协议。

## Python API 草案

```python
from collections.abc import AsyncIterator
from r_runtime import ModelAdapter, ModelRequest, ModelEvent
from r_runtime import PythonTool, Runtime, SandboxPolicy


class MyModel(ModelAdapter):
    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelEvent]:
        async for event in my_provider_client.stream(request):
            yield convert_provider_event(event)


runtime = Runtime(
    # Python SDK 是可选兼容路径，Rust 原生 provider 是优先路径。
    model=MyModel(),
    tools=[
        PythonTool(
            name="read_text",
            import_path="my_app.tools:read_text",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            sandbox=SandboxPolicy(
                read_roots=["./workspace"],
                write_roots=[],
                network="deny",
            ),
        ),
    ],
)

async for event in runtime.stream("读取 report.txt 并总结"):
    if event.type == "text_delta":
        print(event.text, end="")
```

该片段展示 Python provider 的兼容入口。首版还会提供一个 Rust 原生 provider，直接运行于 Tokio 中。具体首发 provider 协议应选目标用户已有模型服务所支持的流式 API，避免 Core 绑定 provider 细节。

`Runtime.run(prompt)` 是消费 `stream()` 并返回 `RunResult` 的简便入口。首版工具通过 import path 在 Worker 内重新导入，模块级顶层函数可用。局部函数、closure 和依赖宿主对象的 callable 应在构造 Runtime 时给出清楚错误。

工具注册时需要提供稳定名称、JSON 输入 schema、Python import path 和 sandbox profile。Rust 对模型返回的工具名、参数 JSON、调用 ID 和注册表做二次校验。Python 的 JSON schema 验证可以用于更早给出友好错误，不能替代 Rust 校验。

## Python 包目录结构

```text
r-runtime/
├── Cargo.toml                    # Cargo workspace
├── pyproject.toml                # Maturin、Python 项目元数据和入口
├── README.md
├── LICENSE
├── .gitignore
├── python/
│   └── r_runtime/
│       ├── __init__.py           # 稳定公开 API
│       ├── runtime.py            # Runtime.stream/run 的 asyncio facade
│       ├── model.py              # ModelAdapter protocol 和公共模型类型
│       ├── tools.py              # PythonTool 描述与注册校验
│       ├── events.py             # RuntimeEvent / RunResult
│       ├── errors.py             # 公共异常类型
│       ├── _worker.py            # Rust 沙箱内运行的 Python 工具入口
│       ├── _bridge.py            # Python async adapter 与 Rust Future 的边界
│       ├── _native.pyi           # PyO3 扩展私有类型提示
│       └── py.typed
├── crates/
│   ├── protocol/
│   │   ├── Cargo.toml
│   │   └── src/lib.rs            # Rust 内部协议和 schema 类型
│   ├── core/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── state.rs          # RunState / 状态转移
│   │       ├── action.rs         # Action 和运行限制
│   │       └── events.rs         # 有序事件
│   ├── model/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs            # ModelProvider trait / ModelStream
│   │       ├── protocol.rs       # 统一请求和响应事件
│   │       └── providers/        # Rust 原生 provider 实现
│   ├── tools/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── registry.rs       # 工具 schema、来源和并行属性
│   │       ├── scheduler.rs      # Tokio 有界并发和取消
│   │       └── executor.rs       # Rust / sandboxed Python executor
│   ├── sandbox/
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs            # SandboxBackend / LaunchPlan
│   │       ├── policy.rs         # 公共策略到有效策略的解析
│   │       ├── capability.rs     # 沙箱能力探测
│   │       └── linux/
│   │           ├── mod.rs
│   │           ├── bwrap.rs      # 命名空间和 mount 参数
│   │           └── seccomp.rs    # Rust 生成的 syscall filter
│   └── runtime/
│       ├── Cargo.toml            # PyO3 cdylib，Runtime async binding
│       └── src/lib.rs            # PyO3 模块 r_runtime._native
├── tests/
│   ├── python/                   # 公开 API 和 async 行为测试
│   ├── rust/                     # 状态机、策略和协议单元测试
│   ├── integration/              # Linux 实际沙箱测试
│   └── fixtures/
│       ├── tool_app/             # 模块级测试工具
│       └── secret_canary/        # 沙箱外部不可读文件
├── docs/
│   ├── architecture.md           # 开发中架构决策
│   └── security.md               # 威胁模型和沙箱保证
└── design/
    ├── docs/runtime-python-rust-v1.md
    ├── pic/runtime-python-rust-v1.png
    ├── pic/runtime-python-rust-v1.svg
    └── runtime-python-rust-v1.excalidraw
```

目录按语言和职责拆分。Python 用户看到的包只有 `python/r_runtime`。Rust `protocol`、`core`、`model`、`tools` 和 `sandbox` 不依赖 Python 类型。Tokio loop 与 PyO3 async binding 在 `crates/runtime`。以后增加其他 language binding 或 standalone Rust host 时，可复用核心，不复制 Agent 状态机。

Maturin 的 mixed project 支持把 Python 源放在 `python/`，并把扩展作为 `r_runtime._native` 安装进包。[Maturin project layout](https://www.maturin.rs/project_layout) 沙箱执行不需要单独打包 helper binary，Rust Tokio Runtime 自己管理 bwrap 子进程。

## Rust crate 职责

### `protocol`

- 定义与 Python 边界对应的 `ModelRequest`、`ModelEvent`、`ToolSpec`、`ToolRequest`、`ToolResult`、`RuntimeEvent`。
- 只使用稳定、可序列化的数据类型，不引用 PyO3、asyncio 或模型 SDK。
- 对事件枚举预留向后兼容新增值的空间。
- 对 Worker 输入和输出设置协议版本、最大帧长度与最大结果大小。

### `core`

- 单个 Run 的状态、消息、模型轮数、工具调用表、事件序号和终态。
- 状态机转移、调用关联、最大轮次、最大工具调用次数和文本长度校验。
- 输入非法、重复工具结果、未知工具、乱序响应应变成明确错误。
- 驱动完整 Agent Loop，并调用模型与工具 trait。
- 不在 Core 内持有 borrowed Python reference。

### `model`

- 定义异步 `ModelProvider` trait、`ModelRequest` 和统一 streaming `ModelEvent`。
- 为 Rust provider 使用 Tokio HTTP client 和流式响应处理。
- 为 Python `ModelAdapter` 提供 bridge，把 Python async iterator 转成 Rust `Stream`。
- Core 只依赖 trait，不依赖具体 provider SDK。

### `tools`

- 保存工具注册信息、JSON schema、可信级别和 parallel-safe 属性。
- 定义 `ToolExecutor` trait，统一 native Rust 工具与 sandboxed Python 工具。
- 用 Tokio 管理有界并发、超时、调用关联与取消。
- 默认不并行执行未声明为 parallel-safe 的工具。

### `sandbox`

- 接收经过 schema 校验的 `ToolRequest` 与 `SandboxPolicy`。
- 对路径做绝对化和边界检查，构造只读/可写 mounts、最小环境和工作目录。
- 解析 `bwrap` 的可信绝对路径，禁止从工作目录或不可信 `PATH` 选择 sandbox executable。
- 生成 bubblewrap 命令、环境变量、工作目录和 seccomp filter。
- 使用 Tokio `Command` 启动、监督和回收 bubblewrap / Worker 进程。
- 不把原始命令交给公开 Python API。Python 不修改 sandbox launch plan。
- 通过有长度上限的 IPC 传递工具请求和结果。
- 报告 `available / unavailable / unsupported-policy`，不允许 facade 静默跳过策略。
- 通过 backend 接口隔离 OS 实现。Linux 第一版实现 `LinuxBwrapBackend`，其他平台明确返回 unsupported。

### `runtime` / PyO3 binding

- 暴露稳定 Python Runtime API 和 Rust async awaitable。
- 通过 PyO3 async bridge 将 Python adapter 的 awaitable 转为 Rust Future。
- GIL 只在创建或轮询 Python awaitable 时持有，Rust 网络 I/O 和调度不持有 GIL。
- 不跨 `.await` 保存 borrowed Python reference，不在持有 GIL 时阻塞等待。
- Python API 兼容性以 `python/r_runtime` 公开类型为准，不以 `_native` 类型为准。

## 构建配置起点

根目录 `pyproject.toml` 可以先采用下面的形态。具体 Python 最低版本和 PyO3 ABI 策略在 CI 验证后决定。

```toml
[build-system]
requires = ["maturin>=1.9,<2.0"]
build-backend = "maturin"

[project]
name = "r-runtime"
requires-python = ">=3.11"

[tool.maturin]
manifest-path = "crates/runtime/Cargo.toml"
python-source = "python"
module-name = "r_runtime._native"
targets = [
  { name = "_native", kind = "cdylib" },
]
```

PyO3 crate 的 Cargo 配置启用 `extension-module` 并编译为 `cdylib`。它依赖 `core`、`model`、`tools` 与 `sandbox` crates。Python package `__init__.py` 只从 `_native` 导入公开 Runtime 类型。

Maturin 支持 mixed project、点分隔的 extension module 名称和 Cargo manifest 路径。[Maturin project layout](https://www.maturin.rs/project_layout) [Maturin configuration](https://www.maturin.rs/config)

## Rust Runtime loop 草图

下面代码展示控制权位置。PyO3 async bridge 把这个 Rust Future 包装成用户可 `await` 的 Python awaitable。Python facade 不负责 step/action 分派。

```rust
async fn run_turn(&self, input: UserInput) -> Result<RunResult> {
    let mut state = RunState::new(input);

    loop {
        self.check_limits(&state)?;
        let response = self.model.stream(state.model_request()).await?;
        state.apply_model_stream(response).await?;

        if state.is_complete() {
            return state.into_result();
        }

        let calls = state.take_validated_tool_calls()?;
        let results = self.tool_scheduler
            .execute_bounded(calls, &state.cancellation)
            .await?;
        state.apply_tool_results(results)?;
    }
}
```

实际实现需要 `tokio::select!` 处理取消和 deadline。流事件发到有界 channel，避免慢消费者导致无界内存增长。Python adapter 只有被选中时才通过 `pyo3-async-runtimes` 的 bridge 被 await，native provider 不经过 GIL。

## Worker 协议和执行

Rust 内置工具可以直接实现 `ToolExecutor`，但只有明确可信且不操作受保护用户资源的逻辑才可在 Runtime 进程内运行。任何访问 workspace、启动程序、处理不可信输入或调用第三方代码的工具都必须经 Sandbox Backend。Rust 编写本身不替代 sandbox policy。

### 注册到 Worker 的工具

首版使用以下信息描述工具：

```json
{
  "name": "read_text",
  "import_path": "my_app.tools:read_text",
  "input_schema": {"type": "object"},
  "sandbox_profile": "workspace-readonly"
}
```

工具 callable 不 pickle、不序列化闭包，也不从宿主对象图中复制。Worker 用已安装的 Python 环境 import 模块，并检查解析到的对象可调用。仅允许模块级函数。工具模块及依赖在沙箱内只读。

### 一次调用的 IPC

每个 Worker 进程处理一个工具调用。宿主通过 stdin 发送一个有长度上限的 JSON 请求，Worker 通过 stdout 返回一个结果帧。stderr 用于日志并独立读取，日志有最大缓冲限制。stdout 不能混入 print 日志。

请求包含 `protocol_version`、`run_id`、`tool_call_id`、`tool_name`、JSON 参数。结果包含对应调用 ID、`ok` 和 JSON 值或结构化错误。Worker 无法解析请求、工具抛异常或结果无法 JSON 编码时，返回稳定错误类型与有限长度消息，不返回 traceback 中可能包含的秘密或本地路径细节。

工具参数最大 1 MiB，工具结果最大 4 MiB，具体值作为首版默认常量并在文档说明。大文件结果应通过获准 workspace 路径传递，不塞入 IPC JSON。

### Worker 生命周期

1. Rust Core 发出 `RunTool` Action。
2. Rust Tool Scheduler 验证调用 ID、工具注册、参数和并发策略。
3. Rust Sandbox Backend 解析路径与权限，生成 seccomp filter 和 bubblewrap argv。
4. Tokio `Command` 启动 bubblewrap。bubblewrap 在隔离生效后启动 `python -m r_runtime._worker`。
5. Rust 写入有界请求帧，并同时读取 Worker stdout/stderr。
6. Rust 校验结果帧，将结果提交 Core 并推进 loop。
7. 超时或取消时 Rust CancellationToken 终止进程组，等待 Worker 及子进程回收。

Rust 进程设置墙钟超时并限制 stdout/stderr 读取量。Worker bootstrap 在导入用户工具之前设置 `RLIMIT_CPU`、`RLIMIT_AS`、`RLIMIT_FSIZE` 与 `RLIMIT_NOFILE`。这些限制由 Linux 内核执行并由子进程继承，实际值需要先在常用 Python 依赖上做兼容测试。第一版不承诺 cgroup CPU quota 或完整内存隔离。系统没有可用 rlimit 时按 profile 要求失败或报告不支持，不能把限制显示成已生效。

### 同步与异步工具

第一版 Worker 可执行同步函数，也可在 Worker 自己的 asyncio loop 中等待 async 函数。宿主的 asyncio loop 与 Worker 的 asyncio loop 相互独立。同步工具 CPU 密集时会占用 Worker 进程，但不会阻塞宿主事件循环。

## Linux 沙箱策略

### 初始 profile

- 使用 bubblewrap 创建 mount、user、PID、IPC 和 network namespaces。实际可用选项根据环境探测。
- 根文件系统按只读方式挂载，工具所需的 Python 可执行文件、标准库和已安装依赖只读开放。
- 用户显式声明的输入目录只读开放，输出目录按配置可写。
- `/tmp` 使用沙箱私有临时目录。
- `HOME` 指向沙箱私有目录，清除宿主 HOME、云凭证目录、代理环境变量和模型密钥。
- Python Worker 的运行时路径只读，不开放整个用户 home。
- 使用 `--die-with-parent` 或等价机制，取消时按进程组结束工具和派生进程。
- Rust 生成 seccomp-BPF 过滤器，通过受支持的 bwrap 机制传入。首版先对危险或无用 syscall 做 deny filter，不采用未经兼容性测试的窄 allowlist。
- 关闭无关继承文件描述符，只保留 stdin/stdout/stderr 和协议所需句柄。
- 网络默认 `deny`。首版不做域名白名单或代理中继。

### 运行时检测

启动时探测 bwrap 是否存在、用户命名空间能否创建、所需 namespace 与 seccomp 能否执行。探测不能只检查命令是否在 PATH。至少运行一个短小子进程验证权限实际生效。

如果策略要求的隔离不能启用，产生 `SandboxUnavailable` 或 `UnsupportedSandboxPolicy`。用户明确将某工具标为 trusted 并请求无沙箱运行时，未来可单独设计 opt-in API。第一版没有这个降级入口。

### 路径权限

- API 输入路径必须解析为绝对路径。
- 对读写 roots 规范化并检查重叠关系，窄路径规则优先且不得意外放宽父路径拒绝。
- 沙箱内部路径和宿主路径映射由 Rust planner 生成，Worker 不接收自定义 mount argv。
- 测试 symlink 指向授权目录之外、工作目录替换、路径不存在和并发 rename 的情况。
- allowlist 的包目录尽量精确到 Python runtime 和工具依赖目录，避免为了导入方便开放整个用户 home。

### 安全承诺范围

该方案能约束普通 Worker 进程及其继承限制的子进程。它不能防御 Linux 内核漏洞、宿主管理员、被宿主主动打开后传入的敏感文件描述符，也不能保护运行在宿主进程里的模型 adapter。Seccomp 和 namespace 规则需要实际内核测试，不能只通过 unit test 证明隔离有效。

第一版通过墙钟超时与 rlimit 控制常见的单工具失控，但不提供 cgroup 级 CPU / memory quota。高并发或重负载的生产隔离需要后续增加可用的 cgroup v2 / 平台 resource backend，并把它作为 capability report 的独立项。

## 事件、取消和错误

### Runtime 事件

公开事件包含 `run_started`、`model_started`、`text_delta`、`tool_started`、`tool_finished`、`warning`、`run_completed`、`run_failed` 和 `run_cancelled`。每个事件带 `run_id`、单调递增 `sequence` 和时间戳。

Rust Core 负责序号和终态事件一致性。模型文本 delta 可按短 chunk 批量提交，避免每个字符一次跨语言调用。工具日志默认留在 stderr 诊断通道，不伪装成模型事件。

### 取消

- 取消模型 async iterator，调用 `Core.cancel`。
- 若 Worker 已启动，向其进程组发 TERM，短暂宽限后 KILL 并 wait。
- bwrap 的 PID 隔离和 parent-death 机制用于清理派生进程。
- `asyncio.CancelledError` 在完成清理后重新抛出，不被包装成普通工具失败。
- 如果平台后端无法保证子进程组清理，能力报告需注明，Linux 第一版测试覆盖派生子进程。

### 错误类型

公共层定义 `ModelError`、`InvalidToolCall`、`ToolImportError`、`ToolExecutionError`、`ToolTimeout`、`SandboxUnavailable`、`SandboxViolation`、`RunLimitExceeded` 和 `RunCancelled`。错误保留稳定 code、简短 message 和可选 tool_call_id。Rust 内部错误和 Python traceback 不直接作为 API 格式。

## 可拓展性设计

### 模型提供方

Rust `ModelProvider` 是默认扩展边界。新的 Rust provider 实现 trait 后即可在 Tokio loop 内运行，不需要 Python callback 或 GIL。Python `ModelAdapter` 作为可选互操作路径，复用 Python SDK。Rust Core 只依赖统一的 request/event 类型，不固化某家 API。

### Agent 策略

首版提供一个标准工具调用循环。未来通过显式 typed Action 协议开放自定义 loop policy。自定义策略可以决定何时压缩、规划或调用外部能力，仍需要 Rust 验证工具权限、调用关联、运行限制和终态。

### 工具来源

Rust native tool 和 Python sandbox tool 统一实现 `ToolExecutor`。Rust 工具直接接入 scheduler，适合高频和系统能力。Python 工具以 `import_path` 运行在 OS 沙箱里，适合复用 Python 生态。以后可增加 MCP 或远程执行器，统一映射到工具请求与结果。工具实现来源不改变 Core 的状态转移，但权限、隔离和并行能力由执行器声明。

### 沙箱后端

Rust 内部 `SandboxBackend` 把公共 `SandboxPolicy` 转成 platform-specific launch plan。

- Linux 第一版是 `LinuxBwrapBackend`。
- macOS 后续根据 Seatbelt 或系统支持的 app sandbox 能力实现 backend，并单独测试交互式文件授权限制。
- Windows 后续以 AppContainer 等平台隔离方式实现 backend，并确认文件、网络和进程限制是否覆盖需求。
- 未来可增加远程执行或其他隔离 backend，但属于新执行模式，不复用本地 OS sandbox 的安全声明。

公共策略只表达用户意图，例如读目录、写目录、网络模式、进程超时和资源限制。平台 capability report 告诉用户某项策略是否强制生效。若平台只能支持子集，要么拒绝，要么由调用方显式选择较弱 profile，不能自动映射后假装等价。

### 持久化和事件协议

第一版不落盘。事件和 run state 使用显式版本化结构，为后续 checkpoint 和恢复留出迁移空间，但不提前承诺文件格式。之后再根据用户要恢复的状态、历史消息和工具副作用语义设计存储协议。

## 实现顺序

### 阶段 0：锁定包和边界

- 建立 Maturin mixed project，`python-source = "python"`，native module 命名为 `r_runtime._native`。
- 创建 Cargo workspace 和 `protocol`、`core`、`model`、`tools`、`sandbox`、`runtime` crates。
- 写 Rust `ModelProvider` / `ToolExecutor` trait 和公开 API 类型草案。
- 确定 Python 最低版本和 Linux wheel 目标架构。

验收标准是 Python 能 import Rust extension，Cargo 和 Python 单元测试能在本地运行。

### 阶段 1：Rust-owned Agent Loop

- Rust Core 和 Tokio Runtime 实现完整 loop、状态转移、模型调用计数、工具调用映射、终态与事件顺序。
- Rust 实现 MockModelProvider 和 fake ToolExecutor，不依赖 Python adapter。
- PyO3 只暴露 awaitable 和有界事件 stream，不暴露 Action loop 给 Python。
- 用 mock provider 跑模型 → 工具 Action → 结果 → 最终文本闭环。
- 验证 model exception、重复 tool result、未知工具和取消状态。

验收标准是无需真实模型服务即可重复跑通闭环。

### 阶段 2：Python async bridge

- 使用 `pyo3-async-runtimes` 将 Rust Future 暴露为 asyncio awaitable。
- 实现 Python `ModelAdapter` 到 Rust `ModelProvider` 的可选桥接。
- 实现至少一个 Rust 原生 streaming provider，使默认路径不依赖 Python model callback。
- 测试 GIL 释放、模型流背压、event loop shutdown、asyncio task cancellation 和 Python exception 映射。

验收标准是 Rust native provider 完全不依赖 Python bridge，Python adapter 可用但 Rust 仍独立拥有 loop。

### 阶段 3：Rust scheduler 与 Python Worker

- 实现 `_worker.py`、长度限制、JSON 请求和结果、结构化异常。
- Rust Tool Scheduler 实现 per-tool parallel-safe 语义和并发上限。
- Rust Tokio `Command` 直接启动 Worker，负责 IPC、timeout、cancel 和子进程清理。
- Worker 通过 import path 加载一个顶层 fixture function。
- Worker stdout/stderr 分离，测试恶意 stdout 写入不破坏结果协议。
- Rust unit test 验证并发/取消，Python integration test 验证公共 Runtime 行为。

验收标准是没有 OS 沙箱时的 worker harness 只能用于测试，Runtime 默认不可将它作为生产回退执行器。

### 阶段 4：Linux OS 隔离后端

- Rust sandbox crate 生成 bwrap namespace / mount 配置和 seccomp filter。
- Rust Runtime 负责实际启动 bubblewrap 与 Worker，传递有长度边界的 IPC。
- 只实现一条严格默认 profile，默认网络关闭。
- 启动 capability probe 并对 namespace 不可用做 fail-closed。
- 做 host canary 文件、受限目录、写权限、网络、环境变量和子进程继承测试。

验收标准是 integration test 在真实 Linux kernel 上证明允许操作成功、拒绝操作失败，并验证 Rust Runtime 能可靠清理 Worker。仅测参数生成不算沙箱通过。

### 阶段 5：模型 provider 和 wheel

- Maturin 构建 sdist 与 Linux wheel。
- 添加至少一个 Rust native streaming provider，并保留 Mock provider。
- 验证 wheel 包含 `_native` extension 和 Python Worker module。
- 在干净虚拟环境安装 wheel，不从源码目录导入。
- 验证 Rust extension、Worker module、工具模块依赖路径和 bwrap 能力提示。
- CI 至少在 x86_64 Linux 测试。aarch64 wheel 在有对应 runner 后加入。

验收标准是安装后的 wheel 能在 capability-probed Linux 主机完成最小闭环。

### 阶段 6：第一版发布

- 公开 API 先冻结最少核心类型。
- 发布文档列出 Linux 依赖、支持范围、沙箱 profile 和已知限制。
- macOS/Windows 在后端实现与集成测试完成前，不发布“沙箱已支持”的声明。

## 测试清单

### Rust 单元测试

- 所有合法和非法状态转移。
- tool_call_id 重复、乱序、缺失和未知工具。
- 参数 schema、最大长度、最大轮数和最大工具调用数。
- 路径规范化、嵌套权限规则和策略冲突。
- 能力探测到 unavailable 时不可生成无沙箱 launch plan。

### Python 单元测试

- `Runtime.stream` 和 `Runtime.run` 的返回与异常。
- async model adapter 增量、空流、取消和异常。
- Worker 请求编码、结果解析、超时和 stderr 限制。
- closure 和不可导入工具在启动前失败。
- Python 公共 API 不直接暴露 native 私有类型。

### Linux 沙箱集成测试

- 允许读取白名单文件。
- 拒绝读取 workspace 外部 canary 文件。
- 拒绝未授权写入和 symlink 越权访问。
- 只允许授权输出目录写入。
- 工具无法连 loopback、局域网和公网。
- 模型适配器仍可在宿主中执行网络 Mock 测试。
- 工具的子进程继承文件与网络限制。
- Worker 看不到宿主模型密钥和不必要环境变量。
- timeout 与 cancel 后 Worker 和派生子进程都被回收。
- 输出过大、错误协议帧、工具崩溃和 bwrap 退出码映射。
- 内核或 user namespace 不支持时明确 fail-closed。

Linux 集成 CI 环境需要真的允许 user namespace 和 bubblewrap。若测试环境不具备能力，结果标为环境不满足，不能记作安全测试通过。

### 性能验证

- 测 Rust loop 在 mock provider 下的空转和事件开销，分开计 PyO3 边界成本。
- 测多路 I/O 工具的 bounded scheduler 吞吐、最大活动子进程数和取消延迟。
- 测 Rust native provider 与 Python adapter 的事件首包延迟和稳定内存占用。
- 不把模型网络延迟作为 Rust 性能收益指标，也不承诺 Python tool 本身运行得更快。

## 打包和分发

- 使用 Maturin mixed project 打包纯 Python facade、Worker module、Rust provider 和 PyO3 cdylib。
- 第一版不捆绑 bubblewrap。README 和启动错误明确指出系统依赖及检测方式。
- Linux wheel 按平台与架构生成。其他平台 wheel 可以提供纯 API 导入，但 sandbox capability 为 unsupported，不得将 Python 工具静默放到宿主执行。
- 构建期和运行期分别验证依赖。构建成功不代表用户内核允许创建沙箱。

## 需要在原型中验证的问题

1. bubblewrap 与 user namespace 在目标发行版、WSL2 和常见受限容器环境的可用情况。
2. seccomp filter 的最小策略能否覆盖常用 Python 标准库和用户依赖。
3. Worker 的 Python runtime 与 site-packages 最小只读挂载范围。
4. asyncio 取消和 bwrap `--die-with-parent` 能否稳定清理所有 Worker 派生进程。
5. strict sandbox 下模型工具参数和工具结果上限是否适合目标用户。
6. PyO3 ABI 和 Maturin wheel 构建矩阵，以及是否需要 abi3。

## 参考资料

- [Maturin mixed project layout](https://www.maturin.rs/project_layout)
- [Maturin binary and extension bindings](https://www.maturin.rs/bindings)
- [PyO3 / Maturin guide](https://www.maturin.rs/)
- [PyO3 async and await guide](https://pyo3.rs/main/ecosystem/async-await)
- [pyo3-async-runtimes](https://docs.rs/pyo3-async-runtimes/latest/pyo3_async_runtimes/)
- [Codex Linux sandbox](https://github.com/openai/codex/tree/main/codex-rs/linux-sandbox)
- [OpenAI: Inside the Codex sandbox](https://openai.com/index/inside-the-codex-sandbox/)
- [Linux Landlock documentation](https://docs.kernel.org/userspace-api/landlock.html)
- [Linux seccomp filter documentation](https://docs.kernel.org/userspace-api/seccomp_filter.html)
