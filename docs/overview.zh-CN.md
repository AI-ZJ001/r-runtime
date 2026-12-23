# r-runtime 架构与能力概览

应用用 Python 配置模型、工具和审批回调，Rust 负责模型循环、工具调度、上下文管理和沙箱进程。应用自行保存会话历史。[离线示例](../examples/quickstart.py)用脚本模拟模型，真实调用沙箱里的 Python 函数，预期输出为 `42`。

## 一次运行经过哪些模块

```mermaid
flowchart TD
    App["Python Runtime · run / stream / resume"] --> Bridge["PyO3 · crates/runtime"]
    Bridge --> Core["AgentRuntime · crates/core"]
    Core <--> Model["DeepSeek / OpenAI / Python ModelAdapter"]
    Core --> Scheduler["ToolScheduler · 参数校验、审批、调度"]
    Scheduler --> Workers["Linux 沙箱 · Python、Bash、文件操作"]
    Scheduler --> Search["宿主 Rust · grep、glob"]
    Scheduler --> MCP["MCP · stdio 或 Streamable HTTP"]
    Scheduler --> Host["宿主 Python · HostTool"]
    Scheduler -->|按请求顺序写回工具结果| Core
    Core -->|运行事件| App
    Scheduler -->|按完成顺序推送工具事件| App
```

## 对话与恢复

- `run` 返回 `RunResult`。`stream` 的 `run_completed` 事件提供相同的 `text`、`messages` 和 `usage`。把返回的 `messages` 原样传给下一次调用即可续聊。不传历史就从新对话开始。
- 每次调用的 `system_prompt` 替换历史开头的系统消息。省略或传入 `None` 时使用运行时默认值，没有默认值就移除旧系统消息。
- 默认上下文预算为 32,768 个估算 token。超出预算时优先压缩较早的完整对话，再处理当前问题下的旧工具调用。摘要可能额外调用模型，失败时裁剪旧记录。返回的历史是压缩后的版本。
- `usage` 累加本次运行收到的模型用量报告，包括摘要请求。没有报告时为 `None`。续聊重新计数。达到轮次或工具预算后，可从 `run` 抛出的 `RuntimeError.checkpoint` 获取检查点，调高对应上限后调用 `resume`。恢复沿用累计计数，待执行的工具可能产生副作用，只能恢复可信检查点。

## 工具执行

| 工具来源 | 执行位置和约束 |
| --- | --- |
| `@tool` / `PythonTool` | 每次使用独立 Linux 沙箱。应用在宿主导入模块和解析注解时仍需信任模块。 |
| `bash`、`read_file`、`list_dir`、`write_file`、`edit_file`、`apply_patch` | 显式启用，受 `builtin_sandbox` 限制。多文件修改可能部分生效。命名 Bash 会话可跨同一 Runtime 的多次运行保留状态。 |
| `grep` / `glob` | 在宿主 Rust 进程中按授权目录搜索。`grep` 搜索文本，`glob` 匹配路径。 |
| `McpServer` / `HostTool` | MCP 服务在沙箱外运行。宿主回调必须显式设置 `trusted=True`。 |

同一批次中相邻的只读内置工具可并发，默认并发上限为 4。写操作和 Bash 会等待前一并发组结束。Python 工具和宿主回调需要显式设置 `parallel_safe=True` 才能并发。

四类来源都支持异步审批。参数校验通过后，已配置的 `before_tool_call` 必须返回 `True` 才放行。等待审批不计入工具超时。拒绝产生 `tool_denied`，原因会传给模型。`tool_started` 提供参数，`tool_finished` 提供结果或错误，应用按 `tool_call_id` 关联。随后运行 `after_tool_call`。取消任务或关闭事件流可以中断等待。

## 部署和验证范围

- [交互示例](../examples/interactive.py)展示本地 OpenAI 兼容服务、多轮对话和人工审批。回环地址可免密，已设置的非空密钥仍会发送。`include_usage=True` 需要服务端支持。服务端提供的思考增量通过 `reasoning_delta` 单独传递。
- [本地协议测试](../tests/integration/test_local_provider.py)使用模拟 SSE 服务。实际部署前请确认所选模型支持流式工具调用和用量上报。
- [解释器布局测试](../tests/integration/test_layout.py)覆盖模拟迁移安装。Python 沙箱会只读挂载解析后的解释器前缀，建议使用不含私密数据的独立环境。
- [性能测试](performance.md)测量默认单次 Python 工具调用。预热池和持久 Bash 会话默认关闭。预热池只保留未使用的进程，过期检查发生在后续取用时。

详细用法见 [README](../README.md)、[API 与构建说明](architecture.md)和[权限边界](security.md)。
