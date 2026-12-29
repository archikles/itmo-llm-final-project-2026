"""Safe arithmetic evaluation without using eval."""

import ast
import operator
from typing import Any

_BINARY_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class CalculationError(ValueError):
    """Raised when an expression is empty, unsafe or undefined."""


def safe_calculate(expression: str) -> float:
    """Evaluate a numeric expression that uses only arithmetic operators."""
    if not expression or not expression.strip():
        raise CalculationError("Expression is empty")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"Invalid expression: {expression}") from exc
    value = _eval_node(tree.body)
    return float(value)


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise CalculationError("Exponent is too large")
        try:
            return float(_BINARY_OPS[type(node.op)](left, right))
        except ZeroDivisionError as exc:
            raise CalculationError("Division by zero") from exc
    raise CalculationError("Only numeric arithmetic expressions are allowed")
