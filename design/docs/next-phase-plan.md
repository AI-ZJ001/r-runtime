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

## 建议执行顺序

A → B → C 并行于 B，D、E、F 在 A/B/C 完成后再排期。A 是阻塞发布的硬性问题，必须先做；B 是
"别人能不能用上"的前提；C 是对"安全沙箱"这个核心卖点的实质性检验，重要但不阻塞 B 的推进。
D、E、F 对第一版可用性影响较小，可以作为后续迭代目标。
