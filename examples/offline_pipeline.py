"""Run the complete expression -> Tracr -> transformer pipeline offline.

The candidates here are hand-written reference expressions used to validate
the format, tasks, and evaluator.  This is NOT an LLM generation experiment
and produces no pass@k or generation-cost evidence.
"""

import json
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rasp_rl.evaluate import evaluate_expression  # noqa: E402
from rasp_rl.tasks import TASKS  # noqa: E402


def main():
    task_reports = []
    all_passed = True
    for task_id in sorted(TASKS):
        task = TASKS[task_id]
        result = evaluate_expression(task, task.solution, task.all_cases, "all")
        result["expression"] = task.solution
        result["solution_summary"] = task.solution_summary
        task_reports.append(result)
        all_passed = all_passed and result["passed"]

    report = {
        "experiment": "offline_expression_pipeline",
        "candidate_source": "hand_written_reference_expressions",
        "llm_generation": False,
        "note": (
            "Validates the safe expression format, task references, real Tracr "
            "compilation and transformer inference. No LLM was called; these "
            "are not generation metrics."
        ),
        "all_passed": all_passed,
        "versions": {
            package: version(package)
            for package in ("tracr", "jax", "jaxlib", "dm-haiku", "numpy")
        },
        "tasks": {result["task_id"]: result for result in task_reports},
    }
    output = json.dumps(report, indent=2, sort_keys=True)
    print(output)
    if len(sys.argv) == 2:
        path = Path(sys.argv[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output + "\n")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
