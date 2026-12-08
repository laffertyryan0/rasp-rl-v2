"""A small, safe JSON expression format mapped to upstream Tracr RASP.

Expressions are JSON objects with an ``op`` field.  They are validated before
any Tracr object is constructed.  There is no ``eval``, no Python parsing, and
no arbitrary callable accepted from a candidate.  The format intentionally
covers only a small subset of RASP; it is not a general language.

Node kinds
----------
sequence
    ``tokens``, ``indices``, ``length``, ``const``, ``select`` results used as
    values, ``aggregate``, ``selector_width``, ``numerical``, ``compare`` and
    arithmetic.
selector
    ``select`` and the selector boolean operations.

``select`` returns a selector; ``aggregate`` and ``selector_width`` consume
one.  Arithmetic and comparison operands may be a sequence expression or a
scalar literal, except division, which only accepts a nonzero scalar divisor.
"""

from __future__ import annotations

import math
import operator
from typing import Any

MAX_NODES = 64
MAX_DEPTH = 12
MAX_STRING_LENGTH = 32
MAX_ABS_NUMBER = 1_000_000

_SEQUENCE = "sequence"
_SELECTOR = "selector"

_COMPARE_FUNCTIONS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
_SELECT_COMPARISONS = {
    "==": "EQ",
    "!=": "NEQ",
    "<": "LT",
    "<=": "LEQ",
    ">": "GT",
    ">=": "GEQ",
    "TRUE": "TRUE",
    "FALSE": "FALSE",
}
_ARITHMETIC_FUNCTIONS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}

# Required and optional keys for each operation.  Unknown keys are rejected.
_SCHEMA = {
    "tokens": (set(), set()),
    "indices": (set(), set()),
    "length": (set(), set()),
    "const": ({"value"}, set()),
    "select": ({"keys", "queries", "comparison"}, set()),
    "aggregate": ({"selector", "value"}, {"default"}),
    "selector_width": ({"selector"}, set()),
    "numerical": ({"value"}, set()),
    "compare": ({"left", "right", "comparison"}, set()),
    "add": ({"left", "right"}, set()),
    "sub": ({"left", "right"}, set()),
    "mul": ({"left", "right"}, set()),
    "div": ({"left", "right"}, set()),
    "selector_and": ({"left", "right"}, set()),
    "selector_or": ({"left", "right"}, set()),
    "selector_not": ({"value"}, set()),
}


class ExpressionError(ValueError):
    """Raised when a candidate is not a valid bounded RASP expression."""


def _is_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return abs(value) <= MAX_ABS_NUMBER
    if isinstance(value, float):
        return math.isfinite(value) and abs(value) <= MAX_ABS_NUMBER
    if isinstance(value, str):
        return len(value) <= MAX_STRING_LENGTH
    return False


def _check_keys(node: dict, op: str) -> None:
    required, optional = _SCHEMA[op]
    keys = set(node)
    missing = required - keys
    extra = keys - required - optional - {"op"}
    if missing:
        raise ExpressionError(f"{op}: missing field(s) {sorted(missing)}")
    if extra:
        raise ExpressionError(f"{op}: unknown field(s) {sorted(extra)}")


def _validate(node: Any, depth: int, counter: list[int]) -> str:
    if not isinstance(node, dict):
        raise ExpressionError("expression node must be a JSON object")
    counter[0] += 1
    if counter[0] > MAX_NODES:
        raise ExpressionError(f"expression exceeds {MAX_NODES} nodes")
    if depth > MAX_DEPTH:
        raise ExpressionError(f"expression exceeds depth {MAX_DEPTH}")
    op = node.get("op")
    if not isinstance(op, str) or op not in _SCHEMA:
        raise ExpressionError(f"unknown op: {op!r}")
    _check_keys(node, op)

    if op in ("tokens", "indices", "length"):
        return _SEQUENCE
    if op == "const":
        if not _is_scalar(node["value"]):
            raise ExpressionError("const value must be a bounded scalar")
        return _SEQUENCE
    if op == "select":
        if node["comparison"] not in _SELECT_COMPARISONS:
            raise ExpressionError(f"invalid select comparison: {node['comparison']!r}")
        if _validate(node["keys"], depth + 1, counter) != _SEQUENCE:
            raise ExpressionError("select keys must be a sequence expression")
        if _validate(node["queries"], depth + 1, counter) != _SEQUENCE:
            raise ExpressionError("select queries must be a sequence expression")
        return _SELECTOR
    if op == "aggregate":
        if _validate(node["selector"], depth + 1, counter) != _SELECTOR:
            raise ExpressionError("aggregate selector must be a selector expression")
        if _validate(node["value"], depth + 1, counter) != _SEQUENCE:
            raise ExpressionError("aggregate value must be a sequence expression")
        if "default" in node and node["default"] is not None and not _is_scalar(node["default"]):
            raise ExpressionError("aggregate default must be a bounded scalar or null")
        return _SEQUENCE
    if op == "selector_width":
        if _validate(node["selector"], depth + 1, counter) != _SELECTOR:
            raise ExpressionError("selector_width argument must be a selector expression")
        return _SEQUENCE
    if op == "numerical":
        if _validate(node["value"], depth + 1, counter) != _SEQUENCE:
            raise ExpressionError("numerical argument must be a sequence expression")
        return _SEQUENCE
    if op == "compare":
        if node["comparison"] not in _COMPARE_FUNCTIONS:
            raise ExpressionError(f"invalid comparison: {node['comparison']!r}")
        if _validate(node["left"], depth + 1, counter) != _SEQUENCE:
            raise ExpressionError("compare left operand must be a sequence expression")
        right = node["right"]
        if isinstance(right, dict):
            if _validate(right, depth + 1, counter) != _SEQUENCE:
                raise ExpressionError("compare right operand must be a sequence expression")
        elif not _is_scalar(right):
            raise ExpressionError("compare right operand must be a sequence or bounded scalar")
        return _SEQUENCE
    if op in _ARITHMETIC_FUNCTIONS:
        if _validate(node["left"], depth + 1, counter) != _SEQUENCE:
            raise ExpressionError(f"{op} left operand must be a sequence expression")
        right = node["right"]
        if op == "div":
            if isinstance(right, dict) or not _is_scalar(right) or isinstance(right, bool) \
                    or right == 0:
                raise ExpressionError("div right operand must be a nonzero numeric scalar")
            return _SEQUENCE
        if isinstance(right, dict):
            if _validate(right, depth + 1, counter) != _SEQUENCE:
                raise ExpressionError(f"{op} right operand must be a sequence expression")
        elif not _is_scalar(right):
            raise ExpressionError(f"{op} right operand must be a sequence or bounded scalar")
        return _SEQUENCE
    if op in ("selector_and", "selector_or"):
        if _validate(node["left"], depth + 1, counter) != _SELECTOR:
            raise ExpressionError(f"{op} left operand must be a selector expression")
        if _validate(node["right"], depth + 1, counter) != _SELECTOR:
            raise ExpressionError(f"{op} right operand must be a selector expression")
        return _SELECTOR
    if op == "selector_not":
        if _validate(node["value"], depth + 1, counter) != _SELECTOR:
            raise ExpressionError("selector_not argument must be a selector expression")
        return _SELECTOR
    raise ExpressionError(f"unsupported op: {op!r}")


def validate_expression(expression: Any) -> str:
    """Validate a candidate and return its kind (``sequence``/``selector``).

    Validation is total: malformed input raises :class:`ExpressionError`
    rather than reaching Tracr.
    """
    return _validate(expression, 1, [0])


def build_expression(expression: Any):
    """Validate and build an actual Tracr RASP expression.

    Tracr is imported lazily so validation can run in environments where the
    compiler is not installed.  Only whitelisted constructors are used.
    """
    validate_expression(expression)
    from tracr.compiler import lib
    from tracr.rasp import rasp

    def build(node: Any):
        op = node["op"]
        if op == "tokens":
            return rasp.tokens
        if op == "indices":
            return rasp.indices
        if op == "length":
            return lib.make_length()
        if op == "const":
            return rasp.Full(node["value"])
        if op == "select":
            comparison = getattr(rasp.Comparison, _SELECT_COMPARISONS[node["comparison"]])
            return rasp.Select(build(node["keys"]), build(node["queries"]), comparison)
        if op == "aggregate":
            return rasp.Aggregate(
                build(node["selector"]),
                build(node["value"]),
                default=node.get("default"),
            )
        if op == "selector_width":
            return rasp.SelectorWidth(build(node["selector"]))
        if op == "numerical":
            return rasp.numerical(build(node["value"]))
        if op == "compare":
            left = build(node["left"])
            right_node = node["right"]
            function = _COMPARE_FUNCTIONS[node["comparison"]]
            if isinstance(right_node, dict):
                return rasp.SequenceMap(function, left, build(right_node))
            return function(left, right_node)
        if op in _ARITHMETIC_FUNCTIONS:
            left = build(node["left"])
            right_node = node["right"]
            right = build(right_node) if isinstance(right_node, dict) else right_node
            return _ARITHMETIC_FUNCTIONS[op](left, right)
        if op == "selector_and":
            return build(node["left"]) & build(node["right"])
        if op == "selector_or":
            return build(node["left"]) | build(node["right"])
        if op == "selector_not":
            return ~build(node["value"])
        raise ExpressionError(f"unsupported op: {op!r}")

    return build(expression)
