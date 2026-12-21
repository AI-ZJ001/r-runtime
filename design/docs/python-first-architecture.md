# r-runtime Python-first 架构

- 版本：v1.1
- 日期：2026-12-21
- 配套方案：[`python-first-plan.md`](python-first-plan.md)
- 架构图：[`../pic/python-first-architecture.excalidraw`](../pic/python-first-architecture.excalidraw)
  （同目录有 `.svg` 预览）

## 一句话

**Python 写工具与业务，Rust 掌控 agent loop、调度与沙箱，协议定义边界。**

用户只需要 `import r_runtime`，继续用 Python 定义工具和模型适配；Rust 内核在底层负责
loop、流式解析、并发、取消、超时、上下文预算、校验和沙箱进程生命周期。

## 总览图

```mermaid
flowchart TB
    subgraph PY["Python 用户层（宿主进程，不沙箱）"]
        Agent["Runtime<br/>run · stream · resume"]
        Tool["@tool Python 函数<br/>同步 / async · 模块级"]
        McpCfg["McpServer 配置<br/>stdio / Streamable HTTP"]
        Adapter["ModelAdapter（可选）<br/>复用 Python SDK"]
    end

    PyO3["PyO3 绑定 r_runtime._native<br/>abi3-py311 · 异步桥接 · 版本化序列化 · 薄壳"]

    subgraph RS["Rust 内核（语言中立 crates）"]
        Core["AgentRuntime<br/>Agent Loop · 上下文预算 · 重试<br/>取消 · checkpoint / resume"]
        Sched["ToolScheduler<br/>有界并发 · 串行屏障 · 超时<br/>取消 · 按请求顺序返回"]
        Catalog["ToolCatalog + ToolSource<br/>每 turn 目录快照 · 统一调用接口<br/>策略（超时/并行/允许列表）"]
        Protocol["Protocol + 校验<br/>版本化事件 / JSON schema 校验<br/>bwrap + seccomp 策略生成"]
        Model["ModelProvider<br/>OpenAI-compatible / DeepSeek<br/>Fallback · Python bridge"]
        Sandbox["SandboxedPythonExecutor<br/>按需能力探测 · Linux bwrap<br/>能力不足 fail-closed"]
    end

    subgraph SRC["工具来源（信任边界按来源区分）"]
        PyWorker["Sandboxed Python Worker<br/>bwrap + seccomp + rlimit<br/>一次性子进程 · Linux"]
        McpClient["McpClient<br/>MCP 工具发现与调用<br/>server 在沙箱外运行"]
        HostTool["HostTool（显式 trusted）<br/>宿主 Python 回调<br/>闭包 / 已有框架函数"]
        NativeTool["NativeTool（预留）<br/>Rust 进程内工具<br/>仅限明确可信逻辑"]
    end

    Agent --> PyO3
    Tool --> PyO3
    McpCfg --> PyO3
    Adapter --> PyO3

    PyO3 --> Core
    PyO3 --> Sched
    PyO3 --> Catalog

    Core --> Sched
    Sched --> Catalog
    Core --> Protocol
    Model --> Core
    Catalog --> Sandbox

    Catalog --> PyWorker
    Catalog --> McpClient
    Catalog --> HostTool
    Catalog --> NativeTool
```

## 分层与职责

### 1. Python 用户层（宿主进程）

- `Runtime`：Python 侧公开入口，提供 `run`、`stream`、`resume`。
- `@tool` / `PythonTool`：用户用普通 Python 函数定义工具；模块级函数可被沙箱 worker
  重新 import。闭包/宿主框架函数走显式 `HostTool`（P3）。
- `McpServer` 配置：挂载现成 MCP server（P2）。
- `ModelAdapter`：可选的 Python 模型适配入口，复用现有 Python SDK；默认仍走 Rust 原生
  `ModelProvider`。

这一层不受沙箱保护，运行权限等于宿主 Python 进程。

### 2. PyO3 绑定

`r_runtime._native` 是薄壳：只在创建运行时、传递序列化配置/事件、桥接异步 awaitable 时
跨语言；Rust loop 与网络 I/O 不持有 GIL。启用 `abi3-py311`，一份 wheel 覆盖兼容 Linux 平台上的标准 GIL 版 CPython 3.11+。

### 3. Rust 内核

- `AgentRuntime`：持有对话状态，驱动“模型 → 工具 → 模型”循环，管理上下文预算、重试、
  取消与 checkpoint/resume。
- `ToolScheduler`：对工具调用做 JSON schema 校验，按 `parallel_safe` 与并发上限调度，
  保证结果按请求顺序返回；超时、取消由 Rust 统一管理。
- `ToolCatalog + ToolSource`：把“工具发现/目录”与“工具执行来源”分离。模型每个 turn 使用
  一份目录快照；Python worker、MCP、宿主回调实现统一调用接口，原生工具预留。
- `Protocol + 校验`：版本化事件和配置类型；工具参数在 Rust 侧二次校验；为沙箱生成 bwrap
  与 seccomp 策略。
- `ModelProvider`：原生流式 provider（OpenAI-compatible / DeepSeek / 有序 fallback），
  以及可选的 Python bridge。
- `SandboxedPythonExecutor`：按需探测宿主机能力；Linux 后端使用 bwrap + seccomp，能力不足时
  fail-closed，绝不退化为宿主执行。

### 4. 工具来源与信任边界

| 来源 | 执行位置 | 隔离 | 适用场景 |
| --- | --- | --- | --- |
| `Sandboxed Python Worker` | 一次性子进程 | Linux bwrap + seccomp + rlimit | 不可信 Python 工具、默认路径 |
| `McpClient` | MCP server 进程/远端 | 默认在沙箱外，按 server/tool 授权 | 复用 MCP 生态 |
| `HostTool`（显式 trusted） | 宿主 Python 进程 | 无沙箱，必须显式声明 | 闭包、已有框架函数 |
| `NativeTool`（预留） | 运行时进程内 | 仅限明确可信的 Rust 逻辑 | 高频/系统能力 |

## 一次工具调用的路径

1. Python 调用 `await runtime.run(prompt)`，配置与工具描述序列化进入 PyO3。
2. Rust `AgentRuntime` 调 `ModelProvider`，解析流式文本与工具调用。
3. `ToolScheduler` 校验工具名与参数，按并发/串行策略调度。
4. `ToolCatalog` 找到对应 `ToolSource`：
   - Python 工具：`SandboxedPythonExecutor` 启动 bwrap + `_worker.py`，经 stdin/stdout 交换有界 JSON。
   - MCP 工具：`McpClient` 调 `tools/call`。
   - 宿主工具：通过异步桥回调宿主 Python 函数（显式受信任）。
5. 结果（包括结构化错误）回填给模型，进入下一轮，直到无工具调用并返回 `RunResult`。

## 与当前原型相比的变化

- 工具抽象从“只有 Python 沙箱 worker”扩为多来源 `ToolSource`；调度器不感知来源。
- 沙箱能力探测按需触发：无沙箱工具的运行时构造不再要求 bwrap。
- 公开 Python API 只做加法：保留 `Runtime`、`PythonTool`、`SandboxPolicy`，新增 `@tool`、
  `McpServer`、`HostTool`。
- 协议与任务可追溯：实现任务以 `P1.x` 等任务编号提交，对应需求 `R1–R8` 和方案文档台账。

## 相关文件

- 方案与追溯台账：`design/docs/python-first-plan.md`
- Excalidraw 架构图：`design/pic/python-first-architecture.excalidraw`
- SVG 预览：`design/pic/python-first-architecture.svg`
- 现有架构说明：`docs/architecture.md`
- 安全边界：`docs/security.md`
