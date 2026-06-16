from __future__ import annotations

import re

# Only allow digits, whitespace, arithmetic operators, parentheses, decimals
_SAFE_RE = re.compile(r"^[\d\s\+\-\*\/\(\)\.]+$")


def run_calculator(expression: str) -> float:
    """Evaluate a sandboxed arithmetic expression.

    Raises ValueError for any non-arithmetic input.
    """
    if not _SAFE_RE.match(expression):
        raise ValueError(f"unsafe expression rejected: {expression!r}")
    result = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
    return round(float(result), 4)
