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

**0a. System prompt 支持（最高优先级，基础缺口）**：`crates/model` 里的 `Message::system()`
构造函数当前完全未被使用——`AgentRuntime::run_inner` 的消息历史从 `vec![Message::user(prompt)]`
开始，`RuntimeConfig` 也没有 `system_prompt` 字段。使用者目前没有任何方式给模型设置系统提示/
人设/工具使用约束，只能把这些内容塞进每次调用的 user prompt 里。需要在 `RuntimeConfig` 增加
可选 `system_prompt: Option<String>` 字段，并在 `run_inner` 构造初始 `messages` 时，若配置了
该字段就插入对应的 `Message::system(...)`。

**0b. 上下文管理（紧随 0a，之前完全空白）**：当前 `AgentRuntime::run_inner` 里的 `messages`
从第一轮起只增不减，唯一的保护是一个硬编码的 **按字节数**（而非 token 数）统计的 16 MiB 上限，
超过直接让整次 run 失败，不做任何裁剪或压缩；真实情况下模型 API 大概率会先因为超出其自身
token 级别的上下文窗口而报错，这个字节数保护根本来不及生效，而这类"上下文超限"错误目前会被
当作普通 `ModelError` 直接让整次 run 失败，没有任何恢复路径。需要：
   - 用 token 计数（即使是粗略估算）替换字节数统计；
   - 明确上下文超限时的处理策略（滑动窗口丢弃最老消息、把早期历史摘要压缩成一条消息、或优先
     裁剪通常体积最大的工具调用结果）——三选一或组合，需要先定策略再实现；
   - 模型 API 返回"上下文超限"错误时，自动按选定策略裁剪历史后重试一次，而不是直接让整次
     run 失败。
   - **已实现版本**（commit `7927eee`）：32,768 token 的粗略估算预算 + 滑动窗口丢弃最老消息 +
     超限重试一次。已知局限：估算值不精确，固定的长 system prompt 叠加很长的最新一轮对话仍可能
     超预算；裁剪重试路径只在 mock provider 测试中验证过，未接真实模型 API 验证过真实触发场景。

**0c. 上下文压缩升级为"摘要而非丢弃"（0b 的可选后续增强，暂不排期，先记录方案）**：参考
Claude Code 的上下文压缩思路——触发裁剪时不是直接物理丢弃最老的消息，而是先用**一次额外的
模型调用**把要丢弃的那段历史压缩成一条结构化摘要消息（固定槽位，至少包含：任务目标、已完成的
关键工具调用及结果、已做出的关键决策、尚未完成的事项），再用这条摘要替换掉原始消息，同时仍然
保留最近 N 轮对话原文不压缩。相比 0b 当前的纯滑动窗口（丢弃即永久丢失），这样能在裁剪后仍保留
被丢弃历史中的关键信息，但代价是每次触发裁剪都要多付一次模型调用的延迟和费用，且摘要质量依赖
额外的提示词设计（槽位必须固定、不能让模型自由发挥，否则容易漏掉关键信息）。是否值得做取决于
实际场景里"长任务 + 频繁触发裁剪"是否常见；如果大多数 run 很少触碰 0b 的裁剪阈值，这项增强的
性价比有限，可以继续观察使用数据再决定是否排期。

0. **开启 PyO3 `abi3` 稳定 ABI**（性价比最好）：当前每个 Python 小版本都要单独编译
   一份 wheel，阶段 B 这次只覆盖了 3.12 和 3.15，`requires-python >= 3.11` 并没有被实际构建矩阵
   覆盖。改用 `abi3-py311`（锁定最低支持版本的稳定 ABI）后一份 wheel 可覆盖 3.11 及以后所有版本，
   直接解决 wheel 覆盖不全的问题，维护成本大幅下降。目前代码都是 PyO3 高层封装，没有直接操作
   版本相关的 C API 细节，预期可以直接切换，需要在切换后跑一遍完整测试矩阵确认无回归。
1. **工具调度并发化**：模型一轮回复里如果规划了多个相互独立的工具调用，`ToolScheduler` 应
   能并发起多个沙箱子进程同时执行，而不是排队串行等待；对整体响应延迟的影响通常比单次冷启动
   优化更大，优先级应高于下面几项。
2. **细粒度沙箱权限**：当前 `SandboxPolicy`/`NetworkPolicy` 是全局配置，所有工具共享同一套
   权限。应改为让每个 `PythonTool` 自行声明所需能力（是否需要网络、需要读哪些目录），调度时
   按工具单独生成最小权限的沙箱策略，而不是整个运行时一刀切。
3. **可观测性**：为 Agent Loop 的每一步（模型调用、工具调度、沙箱执行）打结构化 tracing/
   metrics（耗时、token 用量、沙箱开销），方便定位"哪一步慢/贵"。Rust 核心持有全部状态，这一层
   做起来应比纯 Python 框架更干净。
4. **错误恢复与重试策略**：模型调用失败、工具调用超时等场景下明确重试/熔断策略，避免单次瞬时
   故障直接中断整个 Agent Loop。
5. **多 provider 动态路由**：在阶段 E 验证了 `ModelProvider` trait 不是 DeepSeek 专属之后，
   进一步支持运行时按可用性/延迟自动故障转移到备用 provider，以及按任务特征（简单工具调用 vs
   复杂推理）选择不同成本/能力的模型，而不是整个 Agent 从头到尾写死一个 provider。
6. **工具定义自动生成 schema**：目前编写 Python 工具需要手写 `PythonToolSpec` 元数据。应支持
   直接从带类型标注的 Python 函数签名 + docstring 自动推导出协议所需的 schema，减少重复样板，
   让"写一个工具"的体验尽量接近写一个普通 Python 函数——这对"pip install 后直接给别人用"的目标
   同样关键。
7. **（已确认无需实现）工具参数 schema 校验下沉到 Rust**：复核发现这一条从最早的原型阶段
   （阶段 0-4）起就已经做了——`crates/tools` 的 `ToolRegistry::validate_call` 在
   `ToolScheduler::execute_batch` 真正派发到沙箱执行之前，就已经用 `jsonschema::validator_for`
   在 Rust 侧校验参数是否匹配 `input_schema`，一次格式错误的调用不会启动 bwrap。原设计文档对
   这一条的描述是错的（以为还没做），现予以更正，不再需要安排实现工作。
8. **长任务 checkpoint / 恢复**：当前 `AgentRuntime::run` 是一次性跑到底的模型。若需要支持
   长时间运行的任务（进程中途退出或用户主动中断后恢复），需要能把 Agent Loop 状态（消息历史、
   已完成的工具调用结果）落盘，支持从断点恢复而不是重新跑一遍。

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
框架核心稳定、确有外部使用者反馈后再做）。
