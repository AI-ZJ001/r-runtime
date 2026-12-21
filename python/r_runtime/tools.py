from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SandboxPolicy:
    """Per-tool limits. Set network="allow" to share the host network, including loopback."""

    read_roots: tuple[str, ...] = ()
    write_roots: tuple[str, ...] = ()
    timeout_ms: int = 30_000
    output_limit_bytes: int = 4 * 1024 * 1024
    cpu_time_seconds: int = 30
    memory_limit_bytes: int = 1024 * 1024 * 1024
    file_size_limit_bytes: int = 256 * 1024 * 1024
    open_file_limit: int = 128
    network: str = "deny"

    def __post_init__(self) -> None:
        if self.network not in ("deny", "allow"):
            raise ValueError("network must be 'deny' or 'allow'")
        if not 1 <= self.timeout_ms <= 600_000:
            raise ValueError("timeout_ms must be between 1 and 600000")
        if not 1 <= self.output_limit_bytes <= 16 * 1024 * 1024:
            raise ValueError("output_limit_bytes must be between 1 and 16777216")
        if not 1 <= self.cpu_time_seconds <= 3600:
            raise ValueError("cpu_time_seconds must be between 1 and 3600")
        if not 64 * 1024 * 1024 <= self.memory_limit_bytes <= 64 * 1024**3:
            raise ValueError("memory_limit_bytes must be between 64 MiB and 64 GiB")
        if not 1 <= self.file_size_limit_bytes <= 16 * 1024**3:
            raise ValueError("file_size_limit_bytes must be between 1 byte and 16 GiB")
        if not 16 <= self.open_file_limit <= 4096:
            raise ValueError("open_file_limit must be between 16 and 4096")
        for root in (*self.read_roots, *self.write_roots):
            if not Path(root).is_absolute():
                raise ValueError("sandbox roots must be absolute paths")


@dataclass(frozen=True)
class PythonTool:
    """Register a sandboxed Python callable.

    Calls run serially within a batch by default. Set parallel_safe=True
    for independent calls, such as reads of stable files. Keep it False
    when calls share outputs or depend on earlier calls in the batch.
    """

    name: str
    import_path: str
    description: str
    input_schema: dict[str, Any]
    import_roots: tuple[str, ...]
    sandbox: SandboxPolicy = field(default_factory=SandboxPolicy)
    parallel_safe: bool = False

    def __post_init__(self) -> None:
        if not self.import_roots:
            raise ValueError("import_roots must explicitly allow tool source directories")
        if any(not Path(root).is_absolute() for root in self.import_roots):
            raise ValueError("import_roots must be absolute paths")
        if ":" not in self.import_path:
            raise ValueError("import_path must use module.path:function syntax")
