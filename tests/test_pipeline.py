"""Real Tracr integration tests for the expression pipeline.

These tests compile actual transformers and compare them with independent
references on visible and held-out inputs.  They do not call any LLM.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rasp_rl.evaluate import evaluate_expression, evaluate_records  # noqa: E402
from rasp_rl.tasks import TASKS  # noqa: E402


class ReferencePipelineTests(unittest.TestCase):
    def test_all_task_solutions_compile_and_match_references(self):
        for task_id in sorted(TASKS):
            task = TASKS[task_id]
            with self.subTest(task=task_id):
                result = evaluate_expression(task, task.solution, task.all_cases, "all")
                summary = {
                    key: result[key]
                    for key in (
                        "valid", "compilable", "passed", "cases_total",
                        "interpreter_cases_passed", "transformer_cases_passed",
                        "causal_prefix_checks_passed",
                        "causal_prefix_checks_expected", "error",
                        "mismatches",
                    )
                }
                self.assertTrue(result["valid"], summary)
                self.assertTrue(result["compilable"], summary)
                self.assertTrue(result["passed"], summary)
                self.assertGreater(result["parameter_count"], 0)
                self.assertGreater(result["parameter_bytes_uncompressed"], 0)
                if task.causal:
                    self.assertGreater(result["causal_prefix_checks_passed"], 0)

    def test_invalid_candidate_is_rejected_before_compilation(self):
        result = evaluate_expression(
            TASKS["reverse"], {"op": "not_a_real_op"}, TASKS["reverse"].visible_cases,
            "visible",
        )
        self.assertFalse(result["valid"])
        self.assertFalse(result["compilable"])
        self.assertIsNone(result["compile_seconds"])

    def test_duplicate_cache_and_pass_metrics(self):
        task = TASKS["reverse"]
        records = [
            {"task_id": "reverse", "sample_index": 0, "expression": task.solution},
            {"task_id": "reverse", "sample_index": 1, "expression": task.solution},
            {"task_id": "reverse", "sample_index": 2, "expression": {"op": "bogus"}},
        ]
        report = evaluate_records(task, records, case_split="visible", k=3)
        self.assertEqual(report["candidates"], 3)
        self.assertEqual(report["unique_expressions"], 2)
        self.assertEqual(report["valid"], 2)
        self.assertEqual(report["compilable"], 2)
        self.assertEqual(report["passed"], 2)
        self.assertEqual(report["invalid"], 1)
        self.assertAlmostEqual(report["pass_at_1"], 2 / 3)
        self.assertEqual(report["pass_at_k"], 1.0)
        self.assertAlmostEqual(report["invalid_rate"], 1 / 3)
        self.assertIsNone(report["total_tokens"])
        self.assertIsNone(report["configured_cost_usd"])


if __name__ == "__main__":
    unittest.main()
