from __future__ import annotations

import re

# Only allow digits, whitespace, arithmetic operators, parentheses, decimals
_SAFE_RE = re.compile(r"^[\d\s\+\-\*\/\(\)\.]+$")

# Anthropic tool schema — passed to messages.create(tools=[CALCULATOR_TOOL_SCHEMA])
CALCULATOR_TOOL_SCHEMA: dict = {
    "name": "calculator",
    "description": (
        "Evaluate an arithmetic expression and return the result. "
        "You MUST use this tool for every numerical calculation — never compute mentally."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "An arithmetic expression using only digits, +, -, *, /, (, ), and decimal points.",
            }
        },
        "required": ["expression"],
    },
}


def run_calculator(expression: str) -> float:
    """Evaluate a sandboxed arithmetic expression.

    Raises ValueError for any non-arithmetic input.
    """
    if not _SAFE_RE.match(expression):
        raise ValueError(f"unsafe expression rejected: {expression!r}")
    result = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
    return round(float(result), 4)
