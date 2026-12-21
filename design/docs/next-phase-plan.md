# r-runtime 下一阶段设计方案

## 背景

当前原型已完成设计文档 `runtime-python-rust-v1.md` 中的阶段 0-4：Rust-owned Agent Loop、
DeepSeek provider、Python tool worker、Linux bubblewrap/seccomp 沙箱均已跑通，并有一条真实
bubblewrap 环境下的集成测试验证隔离效果。

本阶段的目标是把原型收敛成**别人能够 `pip install` 之后直接用自己的 Python 环境跑起来**的
可发布库，而不要求使用者了解 Rust 或手动处理沙箱细节。

## 已知问题（优先修复，阻塞发布）

### 沙箱未覆盖非标准 Python 安装布局

- **现象**：解释器不是系统自带、而是 `uv`/`pyenv`/`conda` 等工具装在非标准路径时，工具调用报
  `tool \`<name>\` failed: worker exited with status 1`。
- **根因**：`python/r_runtime/runtime.py` 推导沙箱可读根目录时，只取了 `sysconfig.get_paths()`
  的 `stdlib`/`platstdlib`/`purelib`/`platlib` 四项。系统 Python 下这些目录都在 `/usr` 里（已被
  bwrap 整体只读挂载），所以问题不显现；但独立构建的解释器（如 `uv` 装的 CPython）把
  `libpythonX.Y.so` 放在这四个目录之外的同级 `lib/` 目录下，沙箱里解释器启动时找不到这个库，
  直接崩溃。
- **临时修复（已应用）**：额外把 `sys.base_prefix` 和 `sys.prefix` 解析后的目录整体加入
  `python_roots`，覆盖解释器自身所在的完整安装树。已用 `uv` 管理的 CPython 3.15 独立安装验证
  可行，尚未验证 conda、pyenv。

## 阶段 A：补全运行时健壮性（最高优先级）

1. 为"非标准 Python 安装布局"补一条自动化回归测试：在测试里临时构造一个模拟独立安装的目录
   结构（`bin/python3` + 同级 `lib/libpythonX.Y.so` + `lib/pythonX.Y/` 标准库，三者故意不在
   同一个 `sysconfig` 报告的路径下），验证沙箱仍能正常启动 worker 并完成一次工具调用。
2. 额外验证 conda、pyenv 两种常见安装布局下 `sys.base_prefix`/`sys.prefix` 方案是否同样有效；
   如果某种布局下仍然失效，记录具体原因并给出针对性修复，而不是假设现有方案普适。
3. 改善 `SandboxError`/`ToolError::Execution` 的报错信息：当 bwrap 本身退出非零（解释器未能
   启动）与 Python 工具函数自身抛异常是两类完全不同的失败，目前都折叠成
   `worker exited with status N`，用户无法区分"环境问题"还是"工具代码 bug"。至少应在
   `crates/sandbox/src/lib.rs` 的 `execute_linux` 里，对 bwrap 子进程退出非零但未产生任何
   stdout 的情况，返回一个专门的错误变体（例如 `SandboxError::WorkerFailedToStart`），区别于
   "worker 正常启动但处理失败"的情形。

## 阶段 B：打包与发布（对应原设计阶段 5-6）

1. 用 Maturin 构建 manylinux wheel（而非仅 `maturin develop` 的本地可编辑安装）。
2. 建立 CI：至少 x86_64 Linux 跑通 Rust 单元测试、Python 单元测试、Linux 沙箱集成测试。
   集成测试需要 CI runner 真正允许创建 user/PID/IPC/network namespace；若使用 GitHub Actions
   默认 runner 需提前验证其是否支持，不支持则需要换用允许该能力的 runner 或自建 runner。
3. 在不含源码目录、不含 Rust 工具链的干净环境中安装产出的 wheel，跑通最小 demo，验证打包
   自包含、`_native` 扩展和 `_worker` 模块都能被正确找到。

## 阶段 C：补全安全测试矩阵

设计文档测试清单中尚未覆盖的条目：

1. symlink 指向授权目录之外时的拒绝测试。
2. 工作目录在调用期间被并发 rename/替换时的行为测试。
3. 只允许写入授权输出目录（目前只系统测试了只读场景，写场景缺少对应集成测试）。
4. 协议错误帧（worker 返回的 JSON 不符合协议版本或字段缺失）、工具崩溃（非 Exception 导致的
   进程直接 core dump）、bwrap 各类退出码的映射测试。
5. 内核或 user namespace 不被支持时的 fail-closed 测试——目前的集成测试默认内核可用，没有
   验证"沙箱能力探测判定不可用"时的路径是否真的直接报错而不是静默降级。

## 阶段 D：性能验证与冷启动权衡

1. 实测一次真实的"单次工具调用"端到端延迟（从 `ToolScheduler` 发起到拿到结果），给出具体数字
   （分别测：仅 `bwrap` + 解释器启动开销，和叠加一个真实 Python 工具函数执行的开销）。
2. 基于实测数字判断冷启动延迟是否构成实际问题；如果是，评估"worker 进程池 / 复用"的可行性，
   并明确说明：复用模型下如何保证不同调用之间沙箱状态（文件系统视图、import 缓存、全局变量）
   不互相污染，这是一个会影响安全模型的决定，需要独立设计而不是顺手加上。

## 阶段 E：解耦模型 provider

1. 当前默认仅支持 DeepSeek 原生 provider，其余模型需经由 Python `ModelAdapter` 桥接（多一层
   GIL/asyncio 互操作开销）。为体现"核心运行时全在 Rust、不依赖 Python 桥"这一差异化设计，
   应在 `crates/model` 下新增至少一个其他 OpenAI 兼容 provider 的 Rust 原生实现，验证现有
   `ModelProvider` trait 抽象不是只为 DeepSeek 量身定制的。
2. 新 provider 需复用现有 SSE 解析、`ModelEvent` 统一协议，不应引入 provider 专属的类型泄漏到
   `core`。

## 阶段 F：文档与 API 冻结

1. 补齐设计文档中提到但当前仓库缺失的 `docs/architecture.md`（开发中架构决策）与
   `docs/security.md`（威胁模型与沙箱保证范围），面向准备使用这个库的开发者，而不是面向
   维护者本身。
2. 在正式发布前冻结 `python/r_runtime/__init__.py` 导出的公开类型集合，后续变更需要走明确的
   兼容性评估，不能随意增删。

## 阶段 G：架构增强（第一版发布后的迭代方向）

## 阶段 G：架构增强（第一版发布后的迭代方向）

**0a. System prompt 支持（最高优先级，基础缺口，已完成）**：`crates/model` 里的
`Message::system()` 构造函数此前完全未被使用——`AgentRuntime::run_inner` 的消息历史从
`vec![Message::user(prompt)]` 开始，`RuntimeConfig` 也没有 `system_prompt` 字段。使用者原本
没有任何方式给模型设置系统提示/人设/工具使用约束，只能把这些内容塞进每次调用的 user prompt
里。**已实现**：`RuntimeConfig` 增加了可选 `system_prompt: Option<String>` 字段，`run_inner`
构造初始 `messages` 时若配置了该字段会插入对应的 `Message::system(...)`，Rust 和 Python 两侧
都已打通。

**0b. 上下文管理（紧随 0a，已完成）**：`AgentRuntime::run_inner` 里的 `messages` 此前从第一轮起
只增不减，唯一的保护是一个硬编码的 **按字节数**（而非 token 数）统计的 16 MiB 上限，超过直接让
整次 run 失败，不做任何裁剪或压缩；真实情况下模型 API 大概率会先因为超出其自身 token 级别的
上下文窗口而报错，这个字节数保护根本来不及生效，而这类"上下文超限"错误原本会被当作普通
`ModelError` 直接让整次 run 失败，没有任何恢复路径。**已实现版本**（commit `7927eee`）：
32,768 token 的粗略估算预算 + 滑动窗口丢弃最老消息 + 超限重试一次。已知局限：估算值不精确，
固定的长 system prompt 叠加很长的最新一轮对话仍可能超预算；裁剪重试路径只在 mock provider
测试中验证过，未接真实模型 API 验证过真实触发场景。

**0c. 上下文压缩升级为"摘要而非丢弃"（0b 的可选后续增强，暂不排期，先记录方案）**：参考
Claude Code 的上下文压缩思路——触发裁剪时不是直接物理丢弃最老的消息，而是先用**一次额外的
模型调用**把要丢弃的那段历史压缩成一条结构化摘要消息（固定槽位，至少包含：任务目标、已完成的
关键工具调用及结果、已做出的关键决策、尚未完成的事项），再用这条摘要替换掉原始消息，同时仍然
保留最近 N 轮对话原文不压缩。相比 0b 当前的纯滑动窗口（丢弃即永久丢失），这样能在裁剪后仍保留
被丢弃历史中的关键信息，但代价是每次触发裁剪都要多付一次模型调用的延迟和费用，且摘要质量依赖
额外的提示词设计（槽位必须固定、不能让模型自由发挥，否则容易漏掉关键信息）。是否值得做取决于
实际场景里"长任务 + 频繁触发裁剪"是否常见；如果大多数 run 很少触碰 0b 的裁剪阈值，这项增强的
性价比有限，可以继续观察使用数据再决定是否排期。**尚未实现，仍是候选方案。**

0. **开启 PyO3 `abi3` 稳定 ABI**（性价比最好，**尚未实现**）：当前每个 Python 小版本都要单独编译
   一份 wheel，阶段 B 这次只覆盖了 3.12 和 3.15，`requires-python >= 3.11` 并没有被实际构建矩阵
   覆盖。改用 `abi3-py311`（锁定最低支持版本的稳定 ABI）后一份 wheel 可覆盖 3.11 及以后所有版本，
   直接解决 wheel 覆盖不全的问题，维护成本大幅下降。目前代码都是 PyO3 高层封装，没有直接操作
   版本相关的 C API 细节，预期可以直接切换，需要在切换后跑一遍完整测试矩阵确认无回归。
1. **工具并发调度验证（已完成）**。`ToolScheduler::execute_batch` 此前已通过
   `Semaphore` 和 `JoinSet` 并发执行同一批次中连续标记为 `parallel_safe` 的调用。
   本阶段补充测试，验证调用实际重叠、并发上限、串行调用前后互不重叠，以及结果按请求顺序返回。
   Linux 集成测试通过真实 bubblewrap 同时启动三个 Python worker，核对返回值、批次耗时和
   子进程回收情况。保留 `parallel_safe=False` 默认值，因为未声明写目录也可能依赖其他调用
   的输出。对读取稳定输入等相互独立的工具，作者可显式设置 `parallel_safe=True`。
2. **细粒度沙箱权限（已完成按工具配置网络访问）**。每个 `PythonToolSpec` 原本就有独立的
   `SandboxPolicy`，按工具配置读写目录和资源限制。本阶段补齐网络策略的执行逻辑。默认
   `network="deny"` 保留独立网络命名空间和 seccomp 对 IPv4、IPv6 套接字的限制。
   显式设置 `network="allow"` 的工具共享运行时的网络命名空间，可访问回环服务和其他可达
   地址。真实 bubblewrap 集成测试验证了两种策略的连接结果。当前不提供主机或端口白名单。
3. **可观测性（已完成）**：为 Agent Loop 的每一步（整个 run、每轮模型调用、每次工具调度、
   沙箱 worker 实际执行）接入了 `tracing` span，`RuntimeEvent` 新增 `model_finished` 和带耗时的
   `tool_finished` 事件（附带 provider 返回的 token 用量）。`R_RUNTIME_TRACE` 环境变量可一次性
   初始化写 stderr 的订阅者，遵循 `RUST_LOG` 级别配置。span 字段里不包含 prompt、参数、结果内容。
4. **错误恢复与重试策略（已完成）**：模型调用失败场景下，`RuntimeConfig` 新增
   `max_model_retries`/`retry_backoff_ms`，对可重试错误（网络失败、HTTP 408/425/429/5xx）做
   指数退避重试，不可重试错误（配置错误、协议错误、鉴权失败等）直接快速失败；每次重试发出
   `ModelRetrying` 事件。工具调用超时（`SandboxPolicy.timeout_ms`）不会自动重试（副作用可能
   不幂等），但会作为 `tool_timeout` 错误结果返回给模型，run 本身继续，而不是直接失败。
5. **多 provider 动态路由（已完成有序故障转移）**：新增 `FallbackModelProvider`，接受一个有序
   的 `(provider, model)` 列表；某个 provider 在**还未产生任何可见输出前**失败且错误可重试时，
   自动切到列表中下一个 provider（并带上它自己配置的模型名），每次切换发出 `ProviderFailedOver`
   事件；一旦某个 provider 已经开始输出，当轮不再切换；全部失败则把最后一个错误传播给上层的
   G4 重试逻辑（下一次重试会重新从列表头开始）。Python 侧 `Runtime(provider=[...])` 即可使用。
   范围内明确不含基于成本/延迟/任务复杂度的智能路由，只有有序 fallback。
6. **工具定义自动生成 schema（已完成 `PythonTool.from_function`）**：新增
   `PythonTool.from_function(fn, ...)`，从模块级函数的类型标注和 docstring 第一行自动推导出
   `name`/`import_path`/`description`/`input_schema`，支持 `str`/`int`/`float`/`bool`/
   `list[T]`/`dict[str, T]` 及 `Optional[T]`/`T | None`。保留原有手写 `PythonTool(...)`
   构造方式完全不变，这只是一个可选的便捷路径。明确不解析 docstring 里每个参数的说明。已知
   限制：声明 `T | None` 但没有 Python 默认值的参数，如果调用方省略该 key，会在 worker 内触发
   `TypeError`（已在 README 中写明必须搭配默认值使用，不是静默崩溃）。
7. **（已确认无需实现）工具参数 schema 校验下沉到 Rust**：复核发现这一条从最早的原型阶段
   （阶段 0-4）起就已经做了——`crates/tools` 的 `ToolRegistry::validate_call` 在
   `ToolScheduler::execute_batch` 真正派发到沙箱执行之前，就已经用 `jsonschema::validator_for`
   在 Rust 侧校验参数是否匹配 `input_schema`，一次格式错误的调用不会启动 bwrap。原设计文档对
   这一条的描述是错的（以为还没做），现予以更正，不再需要安排实现工作。
8. **长任务 checkpoint / 恢复（已完成）**：`AgentRuntime` 新增可序列化的 `RunCheckpoint`
   （消息历史、累计轮数、累计工具调用数、累计文本），以及 `resume(checkpoint, ...)` 方法。
   当 run 因取消、达到轮数上限或工具调用上限而终止时，对应的 `RuntimeError` 会携带一份
   checkpoint；`RunCheckpoint::validate()` 会校验恢复前的消息序列、累计计数器与字节上限是否
   自洽，拒绝被篡改或损坏的 checkpoint。取消发生在工具批次执行中途时，已完成的工具结果会被
   保留进 checkpoint，尚未开始的调用不会被取消后补跑。Python 侧 `Runtime.resume(checkpoint)`
   接受上一次失败抛出的 `RuntimeError.checkpoint`（一段 JSON 字符串）。明确不含自动/周期性
   存档、不含任何内置持久化后端——存不存、存哪由调用方自己决定。Checkpoint 应被当作敏感、
   受信任的输入处理（包含工具结果、可能触发工具执行），重复恢复同一个 checkpoint 可能导致
   副作用重复执行。

**已决策，不纳入本阶段范围**：是否支持 macOS/Windows 的沙箱实现（如 macOS Seatbelt
`sandbox-exec`、Windows Job Objects + AppContainer）。当前策略是**明确只支持 Linux**，非
Linux 平台继续保持 `SandboxError::UnsupportedPlatform` 的显式失败，不投入设计/实现资源做
跨平台沙箱。后续如果有强烈的非 Linux 用户需求，再重新评估。

## 建议执行顺序

A → B → C 并行于 B，D、E、F 在 A/B/C 完成后再排期。A 是阻塞发布的硬性问题，必须先做；B 是
"别人能不能用上"的前提；C 是对"安全沙箱"这个核心卖点的实质性检验，重要但不阻塞 B 的推进。
D、E、F 对第一版可用性影响较小，可以作为后续迭代目标。G 是在第一版发布、A/B/C 稳定之后的架构
增强方向，内部建议顺序为 0a → 0b → 0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8（system prompt 和上下文
管理是框架可用性的基础缺口，排最前；`abi3` 切换改动小收益大，排第三；并发调度收益直接，排第四；
细粒度权限和可观测性次之；多 provider 路由、工具 schema 自动生成、参数校验下沉、长任务恢复留到
框架核心稳定、确有外部使用者反馈后再做）。**截至本次合并，除 0（abi3）和 0c（摘要式压缩）外，
阶段 G 的其余条目均已实现并测试通过**；0 是下一个最该做的、改动量小收益明确的待办项。
