from __future__ import annotations

import ast
import operator as op
import re
from typing import Any

# First-pass allowlist: only digits, whitespace, arithmetic operators, parens, decimals
_SAFE_RE = re.compile(r"^[\d\s\+\-\*\/\(\)\.]+$")

_BIN_OPS: dict[type, Any] = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
}
_UN_OPS: dict[type, Any] = {
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN_OPS:
        return _UN_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsafe expression rejected: {ast.dump(node)!r}")


def run_calculator(expression: str) -> float:
    """Evaluate a sandboxed arithmetic expression via AST walking — no eval().

    Raises ValueError for any non-arithmetic input.
    """
    if not _SAFE_RE.match(expression):
        raise ValueError(f"unsafe expression rejected: {expression!r}")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"unsafe expression rejected: {expression!r}") from exc
    return round(_eval_node(tree), 4)
