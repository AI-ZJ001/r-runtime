class RRuntimeError(RuntimeError):
    """Base error raised by r-runtime.

    Subclasses built-in ``RuntimeError`` so existing handlers keep working.
    Native run failures carry a machine-readable ``code`` attribute.
    """

    code: str = "runtime_error"

    def __init__(self, *args: object, code: str | None = None) -> None:
        super().__init__(*args)
        if code is not None:
            self.code = code


class ModelError(RRuntimeError):
    """The model provider could not be configured or a request failed.

    Missing required keys and invalid endpoints use code ``model_configuration``.
    HTTP failures expose the provider status in ``status_code``; other model
    failures set it to ``None``.
    """

    code: str = "model_error"
    status_code: int | None = None


class ToolError(RRuntimeError):
    """A tool invocation failed."""

    code: str = "tool_error"


class ToolRegistrationError(RRuntimeError):
    """A tool definition is invalid."""

    code: str = "tool_registration"


class SandboxError(ToolError):
    """Runtime.check_sandbox() could not verify the required OS isolation."""

    code: str = "sandbox_error"


class BudgetExceededError(RRuntimeError):
    """A run stopped at its model-turn or tool-call limit.

    ``checkpoint`` holds a JSON checkpoint string that can be passed to
    ``Runtime.resume`` after raising the limit. ``code`` is ``turn_limit`` or
    ``tool_call_limit``.
    """

    code: str = "budget_exceeded"
    checkpoint: str | None = None


class RunCancelledError(RRuntimeError):
    """A run was cancelled before it completed.

    ``checkpoint`` holds a JSON checkpoint string with the terminal state
    recorded before cancellation.
    """

    code: str = "cancelled"
    checkpoint: str | None = None
