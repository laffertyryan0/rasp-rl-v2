"""Interpreter-level coverage for every whitelisted expression operation."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rasp_rl.expressions import build_expression  # noqa: E402


def run(expression, case=(1, 2, 3)):
    return list(build_expression(expression)(list(case)))


class ExpressionOperationTests(unittest.TestCase):
    def test_leaves(self):
        self.assertEqual(run({"op": "tokens"}), [1, 2, 3])
        self.assertEqual(run({"op": "indices"}), [0, 1, 2])
        self.assertEqual(run({"op": "length"}), [3, 3, 3])
        self.assertEqual(run({"op": "const", "value": 7}), [7, 7, 7])

    def test_compare_with_scalar_and_sequence(self):
        scalar = {"op": "compare", "left": {"op": "tokens"}, "right": 2,
                  "comparison": "=="}
        sequence = {"op": "compare", "left": {"op": "tokens"},
                    "right": {"op": "indices"}, "comparison": "=="}
        self.assertEqual(run(scalar), [False, True, False])
        self.assertEqual(run(sequence), [False, False, False])

    def test_arithmetic(self):
        expected = {
            "add": [2, 3, 4],
            "sub": [-2, -1, 0],
            "mul": [0, 2, 4],
            "div": [0.0, 0.5, 1.0],
        }
        for op, want in expected.items():
            with self.subTest(op=op):
                expression = {"op": op, "left": {"op": "indices"}, "right": 2}
                self.assertEqual(run(expression), want)

    def test_selector_boolean_operations(self):
        true_selector = {"op": "select", "keys": {"op": "indices"},
                         "queries": {"op": "indices"}, "comparison": "TRUE"}
        false_selector = {"op": "select", "keys": {"op": "indices"},
                          "queries": {"op": "indices"}, "comparison": "FALSE"}
        conjunction = {"op": "selector_width", "selector": {
            "op": "selector_and", "left": true_selector, "right": true_selector}}
        disjunction = {"op": "selector_width", "selector": {
            "op": "selector_or", "left": false_selector, "right": false_selector}}
        negation = {"op": "selector_width", "selector": {
            "op": "selector_not", "value": true_selector}}
        self.assertEqual(run(conjunction), [3, 3, 3])
        self.assertEqual(run(disjunction), [0, 0, 0])
        self.assertEqual(run(negation), [0, 0, 0])

    def test_aggregate_over_constant(self):
        selector = {"op": "select", "keys": {"op": "indices"},
                    "queries": {"op": "indices"}, "comparison": "TRUE"}
        expression = {"op": "aggregate", "selector": selector,
                      "value": {"op": "const", "value": 5}}
        self.assertEqual(run(expression), [5.0, 5.0, 5.0])


if __name__ == "__main__":
    unittest.main()
