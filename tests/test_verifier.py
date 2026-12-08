"""Independent verifier/reward tests with real Tracr compilation."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rasp_rl.sandbox import verify_expression_sandboxed  # noqa: E402
from rasp_rl.tasks import get_task  # noqa: E402
from rasp_rl.verifier import (  # noqa: E402
    CaseSet,
    compute_reward,
    default_case_sets,
    hidden_random_cases,
    length_generalization_cases,
    verify_expression,
)


def _indices():
    return {"op": "indices"}


def _length():
    return {"op": "length"}


def _select(keys, queries, comparison):
    return {"op": "select", "keys": keys, "queries": queries,
            "comparison": comparison}


def _aggregate(selector, value, default=None):
    node = {"op": "aggregate", "selector": selector, "value": value}
    if default is not None:
        node["default"] = default
    return node


def _compare(left, right, comparison):
    return {"op": "compare", "left": left, "right": right,
            "comparison": comparison}


def _add(left, right):
    return {"op": "add", "left": left, "right": right}


def _sub(left, right):
    return {"op": "sub", "left": left, "right": right}


def _mul(left, right):
    return {"op": "mul", "left": left, "right": right}


def _reverse_specialist():
    correct = _sub(_sub(_length(), _indices()), 1)
    mask = _compare(_length(), 3, "<=")
    inverse = _compare(mask, False, "==")
    queries = _add(_mul(correct, mask), _mul(_indices(), inverse))
    return _aggregate(_select(_indices(), queries, "=="), {"op": "tokens"})


def _next_token():
    return _aggregate(
        _select(_indices(), _add(_indices(), 1), "=="), {"op": "tokens"}
    )


class HiddenCaseTests(unittest.TestCase):
    def test_case_sets_are_deterministic_and_exclude_visible(self):
        for task in (get_task("reverse"), get_task("fraction_so_far")):
            first = default_case_sets(task)
            second = default_case_sets(task)
            self.assertEqual(first, second)
            visible = set(task.visible_cases)
            for case_set in first:
                self.assertTrue(case_set.cases)
                self.assertFalse(visible.intersection(case_set.cases))
            self.assertTrue(all(
                len(case) > max(map(len, task.visible_cases))
                for case in first[1].cases
            ))

    def test_reward_ignores_visible_and_requires_causality(self):
        reports = [
            {"transformer_accuracy": 1.0, "cases_total": 10,
             "transformer_cases_passed": 10},
            {"transformer_accuracy": 0.5, "cases_total": 20,
             "transformer_cases_passed": 10},
        ]
        reward = compute_reward(
            reports, {"applicable": True, "passed": True}, 1000
        )
        self.assertAlmostEqual(reward["hidden_accuracy_macro"], 0.75)
        self.assertAlmostEqual(reward["hidden_accuracy_micro"], 20 / 30)
        self.assertLess(reward["reward"], 0.75)

        gated = compute_reward(
            reports, {"applicable": True, "passed": False}, 1000
        )
        self.assertEqual(gated["reward"], 0.0)
        self.assertEqual(gated["causality_gate"], 0.0)
        self.assertEqual(
            compute_reward(reports, {"applicable": True, "passed": True},
                           1000, compilable=False)["reward"],
            0.0,
        )


class VerifierIntegrationTests(unittest.TestCase):
    def test_reverse_reference_generalizes_to_hidden_cases(self):
        task = get_task("reverse")
        case_sets = (
            hidden_random_cases(task, count=8),
            length_generalization_cases(task, long_sample=4),
        )
        report = verify_expression(task, task.solution, case_sets=case_sets)
        self.assertTrue(report["valid"])
        self.assertTrue(report["compilable"])
        self.assertGreater(report["reward"], 0.99)
        self.assertEqual(
            report["visible_diagnostic"]["transformer_accuracy"], 1.0
        )
        for case_set in report["case_sets"].values():
            self.assertEqual(case_set["transformer_accuracy"], 1.0)

    def test_visible_case_memorizer_gets_low_hidden_reward(self):
        task = get_task("reverse")
        case_sets = (
            hidden_random_cases(task, count=8),
            length_generalization_cases(task, long_sample=4),
        )
        report = verify_expression(
            task, _reverse_specialist(), case_sets=case_sets
        )
        self.assertTrue(report["compilable"])
        self.assertEqual(
            report["visible_diagnostic"]["transformer_accuracy"], 1.0
        )
        self.assertLess(
            report["case_sets"]["length_generalization"]["transformer_accuracy"],
            0.5,
        )
        self.assertLess(report["reward"], 0.5)

    def test_noncausal_compile_is_rejected_by_future_perturbation(self):
        task = get_task("previous_token")
        case_set = CaseSet(
            name="smoke", cases=((1, 2, 3), (3, 2, 1), (1, 1, 2), (2, 3, 1)),
            description="small deterministic causality smoke set",
        )
        report = verify_expression(
            task, _next_token(), case_sets=(case_set,), causal=False
        )
        self.assertTrue(report["valid"])
        self.assertTrue(report["compilable"])
        self.assertEqual(report["reward"], 0.0)
        self.assertEqual(report["reward_components"]["causality_gate"], 0.0)
        self.assertLess(
            report["causality"]["future_perturbation_checks_passed"],
            report["causality"]["future_perturbation_checks"],
        )

    def test_invalid_and_valid_uncompilable_are_distinguished(self):
        task = get_task("reverse")
        invalid = verify_expression(task, {"op": "bogus"}, case_sets=())
        self.assertFalse(invalid["valid"])
        self.assertFalse(invalid["compilable"])

        composite_selector = {
            "op": "aggregate",
            "selector": {
                "op": "selector_or",
                "left": _select(_indices(), _indices(), "=="),
                "right": _select({"op": "tokens"}, {"op": "tokens"}, "=="),
            },
            "value": {"op": "tokens"},
        }
        uncompilable = verify_expression(task, composite_selector, case_sets=())
        self.assertTrue(uncompilable["valid"])
        self.assertFalse(uncompilable["compilable"])
        self.assertEqual(uncompilable["reward"], 0.0)

    def test_sandbox_matches_in_process(self):
        task = get_task("reverse")
        case_sets = (CaseSet(
            name="hidden_smoke",
            cases=((1, 2), (1, 2, 3, 2), (3, 2, 1), (2, 3, 1, 2, 3)),
            description="small hidden smoke set",
        ),)
        direct = verify_expression(task, task.solution, case_sets=case_sets)
        sandboxed = verify_expression_sandboxed(
            task, task.solution, case_sets=case_sets, timeout=120
        )
        self.assertNotIn("sandbox_error", sandboxed)
        self.assertEqual(sandboxed["reward"], direct["reward"])
        self.assertEqual(
            sandboxed["parameter_count"], direct["parameter_count"]
        )
        self.assertEqual(
            sandboxed["case_sets"]["hidden_smoke"]["transformer_accuracy"],
            direct["case_sets"]["hidden_smoke"]["transformer_accuracy"],
        )

    def test_sandbox_enforces_wall_clock_and_memory_limits(self):
        task = get_task("reverse")
        case_set = CaseSet(
            name="tiny", cases=((1, 2, 3),), description="tiny"
        )
        timed_out = verify_expression_sandboxed(
            task, task.solution, case_sets=(case_set,), timeout=0.001
        )
        self.assertIn("timeout", timed_out["sandbox_error"])
        self.assertEqual(timed_out["reward"], 0.0)

        memory_limited = verify_expression_sandboxed(
            task, task.solution, case_sets=(case_set,),
            timeout=30, memory_mb=256,
        )
        self.assertEqual(memory_limited["reward"], 0.0)
        self.assertFalse(memory_limited["compilable"])
        self.assertTrue(
            memory_limited.get("sandbox_error") or memory_limited.get("error")
        )


if __name__ == "__main__":
    unittest.main()