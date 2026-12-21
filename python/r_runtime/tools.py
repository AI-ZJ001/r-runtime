import inspect
import re
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field
from functools import partial
from pathlib import Path
from types import NoneType, UnionType
from typing import Any, Self, Union, get_args, get_origin, get_type_hints, overload

from .errors import ToolRegistrationError


def _parameter_schema(name: str, annotation: Any) -> dict[str, Any]:
    for scalar, kind in ((str, "string"), (int, "integer"), (float, "number"), (bool, "boolean")):
        if annotation is scalar:
            return {"type": kind}

    origin, args = get_origin(annotation), get_args(annotation)
    if origin is list and len(args) == 1:
        return {"type": "array", "items": _parameter_schema(name, args[0])}
    if origin is dict and len(args) == 2 and args[0] is str:
        return {"type": "object", "additionalProperties": _parameter_schema(name, args[1])}
    if origin in (Union, UnionType) and len(args) == 2 and NoneType in args:
        inner = args[0] if args[1] is NoneType else args[1]
        return {"anyOf": [_parameter_schema(name, inner), {"type": "null"}]}
    raise ToolRegistrationError(f"unsupported annotation for parameter {name!r}: {annotation!r}")


def _infer_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    try:
        target = fn.func if isinstance(fn, partial) else fn
        if not inspect.isroutine(target):
            target = target.__call__
        hints = get_type_hints(target, include_extras=True)
        parameters = inspect.signature(fn).parameters
    except Exception as exc:
        raise ToolRegistrationError(
            f"cannot resolve annotations for {getattr(fn, '__qualname__', type(fn).__name__)}: {exc}"
        ) from exc

    properties = {}
    required = []
    for key, param in parameters.items():
        if param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
            raise ToolRegistrationError(f"unsupported parameter {key!r}: {param.kind.description}")
        if key not in hints:
            raise ToolRegistrationError(f"missing type annotation for parameter {key!r}")
        properties[key] = _parameter_schema(key, hints[key])
        if param.default is param.empty and NoneType not in get_args(hints[key]):
            required.append(key)
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class HostTool:
    """Explicitly trusted callback running unsandboxed in the host Python process."""

    fn: Callable[..., Any] = field(repr=False)
    _: KW_ONLY
    trusted: bool = False
    name: str | None = None
    description: str | None = None
    input_schema: dict[str, Any] | None = None
    timeout_ms: int = 30_000
    output_limit_bytes: int = 4 * 1024 * 1024
    parallel_safe: bool = False

    def __post_init__(self) -> None:
        self._check_trust()
        if not callable(self.fn):
            raise ToolRegistrationError("HostTool requires a callable")
        target = self.fn.func if isinstance(self.fn, partial) else self.fn
        if self.name is None:
            object.__setattr__(self, "name", getattr(target, "__name__", type(target).__name__))
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", self.name):
            raise ToolRegistrationError("provide a HostTool name matching [A-Za-z0-9_-]{1,128}")
        if self.description is None:
            summary = (inspect.getdoc(target) or "").partition("\n")[0]
            object.__setattr__(self, "description", summary)
        if not isinstance(self.description, str):
            raise ToolRegistrationError("description must be a string")
        if self.input_schema is None:
            object.__setattr__(self, "input_schema", _infer_schema(self.fn))
        if not isinstance(self.input_schema, dict):
            raise ToolRegistrationError("input_schema must be a JSON schema object")
        if type(self.timeout_ms) is not int or not 1 <= self.timeout_ms <= 600_000:
            raise ValueError("timeout_ms must be between 1 and 600000")
        if type(self.output_limit_bytes) is not int or not 1 <= self.output_limit_bytes <= 16 * 1024**2:
            raise ValueError("output_limit_bytes must be between 1 and 16777216")
        if type(self.parallel_safe) is not bool:
            raise ValueError("parallel_safe must be a bool")

    def _check_trust(self) -> None:
        if self.trusted is not True:
            raise ToolRegistrationError(
                "HostTool requires trusted=True because it runs unsandboxed in the host Python process"
            )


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

    @classmethod
    def from_function(
        cls,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        import_roots: tuple[str, ...] | None = None,
        sandbox: SandboxPolicy = SandboxPolicy(),
        parallel_safe: bool = False,
    ) -> Self:
        """Infer a tool from a trusted module-level function and its type hints.

        The first docstring line supplies the summary. Parameter descriptions
        are not parsed. Defaults and nullable annotations make keys optional.
        By default the worker can read the whole module directory.
        """
        if (
            not inspect.isfunction(fn)
            or not fn.__module__
            or fn.__module__ == "__main__"
            or not fn.__qualname__.isidentifier()
            or fn.__closure__
        ):
            raise ToolRegistrationError(
                "expected a module-level function in an importable module outside __main__"
            )
        schema = _infer_schema(fn)
        if import_roots is None:
            source = fn.__globals__.get("__file__") or inspect.getsourcefile(fn)
            if not source or not Path(source).is_file():
                raise ToolRegistrationError(
                    "cannot infer the module directory; specify import_roots explicitly"
                )
            import_roots = (str(Path(source).resolve().parent),)

        return cls(
            name=fn.__name__ if name is None else name,
            import_path=f"{fn.__module__}:{fn.__qualname__}",
            description=(inspect.getdoc(fn) or "").partition("\n")[0],
            input_schema=schema,
            import_roots=import_roots,
            sandbox=sandbox,
            parallel_safe=parallel_safe,
        )

    def __post_init__(self) -> None:
        if not self.import_roots:
            raise ValueError("import_roots must explicitly allow tool source directories")
        if any(not Path(root).is_absolute() for root in self.import_roots):
            raise ValueError("import_roots must be absolute paths")
        if ":" not in self.import_path:
            raise ValueError("import_path must use module.path:function syntax")


@dataclass(frozen=True, kw_only=True)
class _DecoratedTool(PythonTool):
    # The worker reimports the decorated module and unwraps its own copy.
    __wrapped__: Callable[..., Any] = field(repr=False, compare=False)


@overload
def tool(fn: Callable[..., Any], /, *, name: str | None = ...,
         import_roots: tuple[str, ...] | None = ..., sandbox: SandboxPolicy = ...,
         parallel_safe: bool = ...) -> PythonTool: ...


@overload
def tool(fn: None = ..., /, *, name: str | None = ...,
         import_roots: tuple[str, ...] | None = ..., sandbox: SandboxPolicy = ...,
         parallel_safe: bool = ...) -> Callable[[Callable[..., Any]], PythonTool]: ...


def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    import_roots: tuple[str, ...] | None = None,
    sandbox: SandboxPolicy = SandboxPolicy(),
    parallel_safe: bool = False,
) -> PythonTool | Callable[[Callable[..., Any]], PythonTool]:
    """Register a trusted module-level function with @tool, @tool(...) or tool(fn).

    The worker gets read access to the module directory unless overridden.
    """
    def decorate(function: Callable[..., Any]) -> PythonTool:
        spec = PythonTool.from_function(
            function, name=name, import_roots=import_roots,
            sandbox=sandbox, parallel_safe=parallel_safe,
        )
        return _DecoratedTool(**vars(spec), __wrapped__=function)

    return decorate if fn is None else decorate(fn)
