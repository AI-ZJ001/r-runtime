# 下一阶段 TODO

## 已知问题

### 沙箱未覆盖非标准 Python 安装布局

- **现象**：解释器不是系统自带、而是 `uv`/`pyenv`/`conda` 等工具装在非标准路径时，工具调用报
  `tool \`<name>\` failed: worker exited with status 1`。
- **根因**：`python/r_runtime/runtime.py` 推导沙箱可读根目录时，只取了 `sysconfig.get_paths()`
  的 `stdlib`/`platstdlib`/`purelib`/`platlib` 四项。系统 Python 下这些目录都在 `/usr` 里（已被
  bwrap 整体只读挂载），所以问题不显现；但独立构建的解释器（如 `uv` 装的 CPython）把
  `libpythonX.Y.so` 放在这四个目录之外的同级 `lib/` 目录下，沙箱里解释器启动时找不到这个库，
  直接崩溃。
- **临时修复**（已应用，`runtime.py`）：额外把 `sys.base_prefix` 和 `sys.prefix` 解析后的目录
  整体加入 `python_roots`，覆盖解释器自身所在的完整安装树，不再依赖猜测具体子目录。已用
  `uv` 管理的 CPython 3.15 独立安装验证可行。
- **待办**：
  1. 补一条自动化测试，用非系统路径的解释器（可以在测试里临时建一个假的"独立安装"目录结构）
     跑一次完整沙箱闭环，防止回归。
  2. 评估 `sys.base_prefix`/`sys.prefix` 挂载范围是否足够通用，覆盖 conda、pyenv 等其他常见
     安装方式；目前只验证过 `uv`。
  3. 评估挂载整个解释器安装树（而非精确子目录）对沙箱最小暴露原则的影响，是否需要在
     `crates/sandbox` 侧加一层"解释器目录白名单校验"而不是照单全收。
