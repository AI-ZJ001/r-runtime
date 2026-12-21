class RRuntimeError(Exception):
    """Base error raised by r-runtime."""


class ModelError(RRuntimeError):
    """The model provider failed or returned an invalid response."""


class ToolError(RRuntimeError):
    """A tool invocation failed."""


class ToolRegistrationError(RRuntimeError):
    """A tool definition is invalid."""


class SandboxError(ToolError):
    """The requested OS sandbox could not be applied."""
