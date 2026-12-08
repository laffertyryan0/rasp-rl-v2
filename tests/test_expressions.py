"""Offline tests for the bounded expression format (no Tracr required)."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rasp_rl.expressions import (  # noqa: E402
    MAX_DEPTH,
    ExpressionError,
    validate_expression,
)
from rasp_rl.tasks import TASKS  # noqa: E402


class ExpressionValidationTests(unittest.TestCase):
    def test_all_task_solutions_are_valid_sequences(self):
        for task_id, task in TASKS.items():
            with self.subTest(task=task_id):
                self.assertEqual(validate_expression(task.solution), "sequence")

    def test_select_is_a_selector(self):
        expression = {"op": "select", "keys": {"op": "tokens"},
                      "queries": {"op": "tokens"}, "comparison": "=="}
        self.assertEqual(validate_expression(expression), "selector")

    def test_rejects_unknown_op(self):
        with self.assertRaises(ExpressionError):
            validate_expression({"op": "__import__", "value": "os"})

    def test_rejects_unknown_fields(self):
        with self.assertRaises(ExpressionError):
            validate_expression({"op": "tokens", "code": "import os"})

    def test_rejects_python_source_and_non_objects(self):
        for candidate in ("import os", "rasp.tokens", [{"op": "tokens"}], None, 3):
            with self.subTest(candidate=candidate):
                with self.assertRaises(ExpressionError):
                    validate_expression(candidate)

    def test_rejects_bad_comparison(self):
        with self.assertRaises(ExpressionError):
            validate_expression({"op": "compare", "left": {"op": "tokens"},
                                 "right": 1, "comparison": "is"})

    def test_rejects_selector_where_sequence_required(self):
        selector = {"op": "select", "keys": {"op": "tokens"},
                    "queries": {"op": "tokens"}, "comparison": "=="}
        with self.assertRaises(ExpressionError):
            validate_expression({"op": "numerical", "value": selector})

    def test_rejects_sequence_where_selector_required(self):
        with self.assertRaises(ExpressionError):
            validate_expression({"op": "selector_width", "selector": {"op": "tokens"}})

    def test_rejects_unsafe_constants(self):
        for value in ([1, 2], {"x": 1}, float("nan"), float("inf"),
                      "x" * 100, 10**9):
            with self.subTest(value=value):
                with self.assertRaises(ExpressionError):
                    validate_expression({"op": "const", "value": value})

    def test_rejects_zero_or_expression_divisor(self):
        for divisor in (0, 0.0, {"op": "indices"}):
            with self.subTest(divisor=divisor):
                with self.assertRaises(ExpressionError):
                    validate_expression({"op": "div", "left": {"op": "indices"},
                                         "right": divisor})

    def test_rejects_excessive_depth(self):
        node = {"op": "tokens"}
        for _ in range(MAX_DEPTH + 2):
            node = {"op": "numerical", "value": node}
        with self.assertRaises(ExpressionError):
            validate_expression(node)

    def test_rejects_excessive_nodes(self):
        leaf = {"op": "select", "keys": {"op": "tokens"},
                "queries": {"op": "tokens"}, "comparison": "TRUE"}
        level = [copy.deepcopy(leaf) for _ in range(32)]
        while len(level) > 1:
            level = [
                {"op": "selector_and", "left": level[i], "right": level[i + 1]}
                for i in range(0, len(level), 2)
            ]
        with self.assertRaises(ExpressionError):
            validate_expression(level[0])


if __name__ == "__main__":
    unittest.main()
