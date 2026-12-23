import inspect
import math
import os
import re
import sys
from collections.abc import Callable
from dataclasses import KW_ONLY, MISSING, dataclass, field, fields, is_dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from types import NoneType, UnionType
from typing import Annotated, Any, Literal, Self, Union, get_args, get_origin, get_type_hints, overload

from .errors import ToolRegistrationError


def _unwrap_annotated(annotation: Any) -> Any:
    while get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    return annotation


def _is_optional_annotation(annotation: Any) -> bool:
    annotation = _unwrap_annotated(annotation)
    origin, args = get_origin(annotation), get_args(annotation)
    return origin in (Union, UnionType) and len(args) == 2 and NoneType in args


def _json_primitive_type(value: Any) -> str | None:
    if value is None:
        return "null"
    if type(value) is bool:
        return "boolean"
    if type(value) is int:
        return "integer"
    if type(value) is float:
        return "number" if math.isfinite(value) else None
    if type(value) is str:
        return "string"
    return None


def _homogeneous_json_type(types: set[str]) -> str | None:
    if len(types) == 1:
        return next(iter(types))
    if types == {"integer", "number"}:
        return "number"
    return None


def _is_pydantic_model(tp: Any) -> bool:
    if not isinstance(tp, type):
        return False
    if not (
        callable(getattr(tp, "model_json_schema", None))
        and callable(getattr(tp, "model_validate", None))
    ):
        return False
    pydantic_mod = sys.modules.get("pydantic")
    if pydantic_mod is not None:
        base_model = getattr(pydantic_mod, "BaseModel", None)
        if isinstance(base_model, type) and issubclass(tp, base_model):
            return True
    return any(
        base.__name__ == "BaseModel"
        and (base.__module__ == "pydantic" or base.__module__.startswith("pydantic."))
        for base in tp.__mro__
    )


def _inline_schema_refs(
    node: Any,
    defs: dict[str, Any],
    name: str,
    visiting: frozenset[str] = frozenset(),
) -> Any:
    if isinstance(node, list):
        return [_inline_schema_refs(item, defs, name, visiting) for item in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str):
            raise ToolRegistrationError(
                f"unsupported schema $ref for parameter {name!r}: {ref!r}"
            )
        if ref.startswith("#/$defs/"):
            target = ref[len("#/$defs/"):]
        elif ref.startswith("#/definitions/"):
            target = ref[len("#/definitions/"):]
        else:
            raise ToolRegistrationError(
                f"unsupported external schema $ref for parameter {name!r}: {ref!r}"
            )
        if target not in defs:
            raise ToolRegistrationError(
                f"unresolved schema $ref for parameter {name!r}: {ref!r}"
            )
        if target in visiting:
            raise ToolRegistrationError(
                f"recursive schema $ref for parameter {name!r}: {ref!r}"
            )
        resolved = _inline_schema_refs(defs[target], defs, name, visiting | {target})
        if len(node) == 1:
            return resolved
        merged = dict(resolved) if isinstance(resolved, dict) else {}
        for key, val in node.items():
            if key != "$ref":
                merged[key] = _inline_schema_refs(val, defs, name, visiting)
        return merged
    return {key: _inline_schema_refs(val, defs, name, visiting) for key, val in node.items()}


def _literal_schema(name: str, args: tuple[Any, ...]) -> dict[str, Any]:
    if not args:
        raise ToolRegistrationError(f"unsupported empty Literal for parameter {name!r}")
    types: set[str] = set()
    values: list[Any] = []
    for item in args:
        kind = _json_primitive_type(item)
        if kind is None:
            raise ToolRegistrationError(
                f"unsupported Literal value for parameter {name!r}: {item!r}"
            )
        types.add(kind)
        values.append(item)
    schema: dict[str, Any] = {"enum": values}
    if homogeneous := _homogeneous_json_type(types):
        schema["type"] = homogeneous
    return schema


def _enum_schema(name: str, enum_cls: type[Enum]) -> dict[str, Any]:
    members = list(enum_cls)
    if not members:
        raise ToolRegistrationError(
            f"unsupported empty Enum for parameter {name!r}: {enum_cls!r}"
        )
    types: set[str] = set()
    values: list[Any] = []
    for member in members:
        val = member.value
        kind = _json_primitive_type(val)
        if kind is None:
            raise ToolRegistrationError(
                f"unsupported Enum value for parameter {name!r}: {member!r} ({val!r})"
            )
        types.add(kind)
        values.append(val)
    schema: dict[str, Any] = {"enum": values}
    if homogeneous := _homogeneous_json_type(types):
        schema["type"] = homogeneous
    return schema


def _dataclass_schema(name: str, cls: type[Any], seen: frozenset[type]) -> dict[str, Any]:
    if cls in seen:
        raise ToolRegistrationError(
            f"recursive dataclass annotation for parameter {name!r}: {cls!r}"
        )
    try:
        hints = get_type_hints(cls, include_extras=True)
    except Exception as exc:
        raise ToolRegistrationError(
            f"cannot resolve annotations for dataclass {cls.__qualname__}: {exc}"
        ) from exc

    properties: dict[str, Any] = {}
    required: list[str] = []
    next_seen = seen | {cls}
    for dc_field in fields(cls):
        if not dc_field.init:
            continue
        if dc_field.name not in hints:
            raise ToolRegistrationError(
                f"missing type annotation for field {dc_field.name!r} of {cls.__qualname__}"
            )
        properties[dc_field.name] = _parameter_schema(
            f"{name}.{dc_field.name}", hints[dc_field.name], next_seen
        )
        if dc_field.default is MISSING and dc_field.default_factory is MISSING:
            required.append(dc_field.name)
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _pydantic_schema(name: str, model_cls: type[Any]) -> dict[str, Any]:
    try:
        raw = model_cls.model_json_schema()
    except Exception as exc:
        raise ToolRegistrationError(
            f"cannot build JSON schema for parameter {name!r}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ToolRegistrationError(
            f"model_json_schema() for parameter {name!r} must return a JSON schema object"
        )
    defs: dict[str, Any] = {}
    for defs_key in ("$defs", "definitions"):
        section = raw.get(defs_key)
        if isinstance(section, dict):
            defs.update(section)
    top = {
        key: val
        for key, val in raw.items()
        if key not in ("$defs", "definitions", "$schema")
    }
    inlined = _inline_schema_refs(top, defs, name)
    if not isinstance(inlined, dict):
        raise ToolRegistrationError(
            f"invalid JSON schema produced for parameter {name!r}"
        )
    return inlined


def _parameter_schema(
    name: str, annotation: Any, _seen: frozenset[type] = frozenset()
) -> dict[str, Any]:
    annotation = _unwrap_annotated(annotation)
    for scalar, kind in ((str, "string"), (int, "integer"), (float, "number"), (bool, "boolean")):
        if annotation is scalar:
            return {"type": kind}

    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        return _literal_schema(name, args)
    if origin is list and len(args) == 1:
        return {"type": "array", "items": _parameter_schema(name, args[0], _seen)}
    if origin is dict and len(args) == 2 and args[0] is str:
        return {"type": "object", "additionalProperties": _parameter_schema(name, args[1], _seen)}
    if origin in (Union, UnionType) and len(args) == 2 and NoneType in args:
        inner = args[0] if args[1] is NoneType else args[1]
        return {"anyOf": [_parameter_schema(name, inner, _seen), {"type": "null"}]}
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return _enum_schema(name, annotation)
    if isinstance(annotation, type) and is_dataclass(annotation):
        return _dataclass_schema(name, annotation, _seen)
    if _is_pydantic_model(annotation):
        return _pydantic_schema(name, annotation)
    raise ToolRegistrationError(f"unsupported annotation for parameter {name!r}: {annotation!r}")


def _callable_target(fn: Callable[..., Any]) -> Callable[..., Any]:
    target = fn.func if isinstance(fn, partial) else fn
    if not inspect.isroutine(target):
        target = target.__call__
    return target


def _resolve_type_hints(fn: Callable[..., Any]) -> dict[str, Any]:
    try:
        target = _callable_target(fn)
    except Exception:
        return {}
    try:
        hints = get_type_hints(target, include_extras=True)
        return {k: v for k, v in hints.items() if k != "return"}
    except Exception:
        raw = getattr(target, "__annotations__", None)
        if not isinstance(raw, dict):
            return {}
        return {k: v for k, v in raw.items() if k != "return" and not isinstance(v, str)}


def _coerce_enum(value: Any, enum_cls: type[Enum]) -> Enum:
    if isinstance(value, enum_cls):
        return value
    for member in enum_cls:
        mv = member.value
        if type(value) is bool or type(mv) is bool:
            if type(value) is type(mv) and value == mv:
                return member
        elif value == mv:
            return member
    raise ValueError(f"{value!r} is not a valid {enum_cls.__name__}")


def _coerce_literal(value: Any, args: tuple[Any, ...]) -> Any:
    for item in args:
        if type(value) is bool or type(item) is bool:
            if type(value) is type(item) and value == item:
                return item
        elif type(value) is type(item) and value == item:
            return item
    if type(value) is int:
        as_float = float(value)
        for item in args:
            if type(item) is float and as_float == item:
                return item
    raise ValueError(f"{value!r} is not one of {args!r}")


def _coerce_dataclass(value: Any, cls: type[Any]) -> Any:
    if isinstance(value, cls):
        return value
    if not isinstance(value, dict):
        raise TypeError(f"expected object for {cls.__name__}, got {type(value).__name__}")
    try:
        hints = get_type_hints(cls, include_extras=True)
    except Exception:
        hints = {f.name: f.type for f in fields(cls) if not isinstance(f.type, str)}
    init_fields = {f.name for f in fields(cls) if f.init}
    coerced = {
        key: _coerce_value(item, hints[key]) if key in hints and key in init_fields else item
        for key, item in value.items()
    }
    return cls(**coerced)


def _coerce_value(value: Any, annotation: Any) -> Any:
    annotation = _unwrap_annotated(annotation)
    if annotation in (str, int, float, bool, Any):
        return value
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        return _coerce_literal(value, args)
    if origin in (Union, UnionType) and len(args) == 2 and NoneType in args:
        if value is None:
            return None
        inner = args[0] if args[1] is NoneType else args[1]
        return _coerce_value(value, inner)
    if origin is list and len(args) == 1:
        if not isinstance(value, list):
            raise TypeError(f"expected list, got {type(value).__name__}")
        return [_coerce_value(item, args[0]) for item in value]
    if origin is dict and len(args) == 2 and args[0] is str:
        if not isinstance(value, dict):
            raise TypeError(f"expected dict, got {type(value).__name__}")
        return {k: _coerce_value(v, args[1]) for k, v in value.items()}
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return _coerce_enum(value, annotation)
    if isinstance(annotation, type) and is_dataclass(annotation):
        return _coerce_dataclass(value, annotation)
    if _is_pydantic_model(annotation):
        if isinstance(value, annotation):
            return value
        return annotation.model_validate(value)
    return value


def _coerce_arguments_with_hints(
    hints: dict[str, Any], arguments: dict[str, Any]
) -> dict[str, Any]:
    if not hints or not arguments:
        return arguments
    return {
        key: _coerce_value(value, hints[key]) if key in hints else value
        for key, value in arguments.items()
    }


def _coerce_arguments(fn: Callable[..., Any], arguments: dict[str, Any]) -> dict[str, Any]:
    return _coerce_arguments_with_hints(_resolve_type_hints(fn), arguments)


def _to_json_value(value: Any, _seen: set[int] | None = None) -> Any:
    if type(value) in (NoneType, bool, int, float, str):
        return value
    if isinstance(value, Enum):
        return _to_json_value(value.value, _seen)
    if is_dataclass(value) and not isinstance(value, type):
        seen = set() if _seen is None else _seen
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("circular reference detected")
        seen.add(obj_id)
        try:
            return {f.name: _to_json_value(getattr(value, f.name), seen) for f in fields(value)}
        finally:
            seen.remove(obj_id)
    if _is_pydantic_model(type(value)) and callable(getattr(value, "model_dump", None)):
        seen = set() if _seen is None else _seen
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("circular reference detected")
        seen.add(obj_id)
        try:
            try:
                dumped = value.model_dump(mode="json")
            except TypeError:
                dumped = value.model_dump()
            return _to_json_value(dumped, seen)
        finally:
            seen.remove(obj_id)
    if isinstance(value, (list, tuple)):
        seen = set() if _seen is None else _seen
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("circular reference detected")
        seen.add(obj_id)
        try:
            return [_to_json_value(item, seen) for item in value]
        finally:
            seen.remove(obj_id)
    if isinstance(value, dict):
        seen = set() if _seen is None else _seen
        obj_id = id(value)
        if obj_id in seen:
            raise ValueError("circular reference detected")
        seen.add(obj_id)
        try:
            return {
                (_to_json_value(k, seen) if isinstance(k, Enum) else k): _to_json_value(v, seen)
                for k, v in value.items()
            }
        finally:
            seen.remove(obj_id)
    return value


def _wrap_host_fn(fn: Callable[..., Any]) -> Callable[..., Any]:
    hints = _resolve_type_hints(fn)
    is_coro = inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
        getattr(fn, "__call__", None)
    )
    if is_coro:
        async def _async_host_wrapper(**kwargs: Any) -> Any:
            coerced = _coerce_arguments_with_hints(hints, kwargs)
            return _to_json_value(await fn(**coerced))

        return _async_host_wrapper

    def _sync_host_wrapper(**kwargs: Any) -> Any:
        coerced = _coerce_arguments_with_hints(hints, kwargs)
        result = fn(**coerced)
        if inspect.isawaitable(result):
            async def _await_result() -> Any:
                return _to_json_value(await result)

            return _await_result()
        return _to_json_value(result)

    return _sync_host_wrapper


def _infer_schema(fn: Callable[..., Any]) -> dict[str, Any]:
    try:
        target = _callable_target(fn)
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
        if param.default is param.empty and not _is_optional_annotation(hints[key]):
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
        object.__setattr__(self, "fn", _wrap_host_fn(self.fn))

    def _check_trust(self) -> None:
        if self.trusted is not True:
            raise ToolRegistrationError(
                "HostTool requires trusted=True because it runs unsandboxed in the host Python process"
            )


_ROOT_CONFLICT_ERROR = (
    "a filesystem root cannot be in both read_roots and write_roots; "
    "write_roots already grants read access, so do not repeat the same path in read_roots"
)


def _normalize_root(root: str) -> str:
    try:
        return str(Path(root).resolve())
    except (OSError, RuntimeError):
        return os.path.normpath(root)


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
        read_normalized = {_normalize_root(root) for root in self.read_roots}
        write_normalized = {_normalize_root(root) for root in self.write_roots}
        if read_normalized & write_normalized:
            raise ValueError(_ROOT_CONFLICT_ERROR)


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
