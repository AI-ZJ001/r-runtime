from r_runtime import tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b
