"""Independent verifier/reward experiment with real Tracr transformers.

Candidates are hand-written reference solutions and negative controls (wrong
but compilable programs, a visible-case memorizer, an invalid expression, and
a valid but uncompilable expression).  This is not LLM generation.
"""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rasp_rl.sandbox import verify_expression_sandboxed  # noqa: E402
from rasp_rl.tasks import TASKS  # noqa: E402
from rasp_rl.verifier import (  # noqa: E402
    DEFAULT_SEED,
    default_case_sets,
    verify_expression,
)


def _indices():
    return {"op": "indices"}


def _tokens():
    return {"op": "tokens"}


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


def _numerical(value):
    return {"op": "numerical", "value": value}


def _width(selector):
    return {"op": "selector_width", "selector": selector}


def _add(left, right):
    return {"op": "add", "left": left, "right": right}


def _sub(left, right):
    return {"op": "sub", "left": left, "right": right}


def _mul(left, right):
    return {"op": "mul", "left": left, "right": right}


def _div(left, right):
    return {"op": "div", "left": left, "right": right}


def _identity():
    return _aggregate(_select(_indices(), _indices(), "=="), _tokens())


def _reverse_queries():
    return _sub(_sub(_length(), _indices()), 1)


def _length_specialist(correct_queries):
    """Correct only for lengths <= 3; identity for longer inputs.

    All visible prompt cases have length <= 3, so this memorizes the visible
    split while failing held-out lengths.  It is a negative control for reward.
    """
    mask = _compare(_length(), 3, "<=")
    inverse = _compare(mask, False, "==")
    queries = _add(
        _mul(correct_queries, mask),
        _mul(_indices(), inverse),
    )
    return _aggregate(_select(_indices(), queries, "=="), _tokens())


def _next_token():
    return _aggregate(
        _select(_indices(), _add(_indices(), 1), "=="), _tokens()
    )


def _future_fraction():
    return _numerical(_aggregate(
        _select(_indices(), _indices(), ">="),
        _numerical(_compare(_tokens(), 1, "==")),
        default=0,
    ))


def _sort_with_keys(keys):
    ranked = _width(_select(keys, keys, "<"))
    return _aggregate(_select(ranked, _indices(), "=="), _tokens())


def candidate_specs():
    idx, tokens = _indices(), _tokens()
    sort_keys = _add(tokens, _div(_indices(), 5))
    descending_keys = _add(_mul(tokens, -1), _div(_indices(), 5))
    composite_selector = {
        "op": "aggregate",
        "selector": {
            "op": "selector_or",
            "left": _select(idx, idx, "=="),
            "right": _select(tokens, tokens, "=="),
        },
        "value": tokens,
    }
    invalid = {"op": "not_a_real_op"}
    return {
        "reverse": [
            ("reference_solution", "reference_solution", TASKS["reverse"].solution),
            ("identity", "wrong_compilable", _identity()),
            ("short_length_specialist", "memorizer", _length_specialist(_reverse_queries())),
            ("composite_selector", "valid_uncompilable", composite_selector),
            ("unknown_op", "invalid", invalid),
        ],
        "previous_token": [
            ("reference_solution", "reference_solution", TASKS["previous_token"].solution),
            ("current_token", "wrong_compilable", _identity()),
            ("next_token", "wrong_compilable", _next_token()),
            ("short_length_specialist", "memorizer",
             _length_specialist(_sub(_indices(), 1))),
            ("unknown_op", "invalid", invalid),
        ],
        "fraction_so_far": [
            ("reference_solution", "reference_solution", TASKS["fraction_so_far"].solution),
            ("wrong_target_2", "wrong_compilable", _numerical(_aggregate(
                _select(idx, idx, "<="),
                _numerical(_compare(tokens, 2, "==")), default=0))),
            ("strictly_previous", "wrong_compilable", _numerical(_aggregate(
                _select(idx, idx, "<"),
                _numerical(_compare(tokens, 1, "==")), default=0))),
            ("current_indicator", "wrong_compilable", _numerical(_aggregate(
                _select(idx, idx, "=="),
                _numerical(_compare(tokens, 1, "==")), default=0))),
            ("unknown_op", "invalid", invalid),
        ],
        "histogram": [
            ("reference_solution", "reference_solution", TASKS["histogram"].solution),
            ("token_rank", "wrong_compilable", _width(_select(tokens, tokens, "<="))),
            ("index_token_match", "wrong_compilable", _width(_select(idx, tokens, "=="))),
            ("all_ones", "wrong_compilable",
             _numerical(_compare(tokens, 1, ">="))),
            ("unknown_op", "invalid", invalid),
        ],
        "sort": [
            ("reference_solution", "reference_solution", TASKS["sort"].solution),
            ("identity", "wrong_compilable", _identity()),
            ("reverse", "wrong_compilable", TASKS["reverse"].solution),
            ("descending", "wrong_compilable", _sort_with_keys(descending_keys)),
            ("unknown_op", "invalid", invalid),
        ],
    }


def _summary(report):
    causality = report.get("causality") or {}
    return {
        "valid": report["valid"],
        "compilable": report["compilable"],
        "error": report["error"],
        "visible_accuracy": (
            report["visible_diagnostic"] or {}
        ).get("transformer_accuracy"),
        "case_sets": {
            name: {
                "cases": entry["cases_total"],
                "transformer_accuracy": entry["transformer_accuracy"],
                "interpreter_accuracy": entry["interpreter_accuracy"],
            }
            for name, entry in report["case_sets"].items()
        },
        "causality": {
            key: causality.get(key) for key in (
                "applicable", "passed", "prefix_checks",
                "prefix_checks_passed", "future_perturbation_checks",
                "future_perturbation_checks_passed",
            )
        } if causality else None,
        "reward": report["reward"],
        "reward_components": report["reward_components"],
        "parameter_count": report["parameter_count"],
        "parameter_bytes_uncompressed": report["parameter_bytes_uncompressed"],
        "compile_seconds": report["compile_seconds"],
        "inference_seconds": sum(
            entry["inference_seconds"] or 0.0
            for entry in report["case_sets"].values()
        ),
    }


def main():
    seed = DEFAULT_SEED
    output_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        ROOT / "results" / "verifier_checks.json"
    )
    specs = candidate_specs()
    task_reports = {}
    summaries = {}
    checks = []

    for task_id in sorted(TASKS):
        task = TASKS[task_id]
        case_sets = default_case_sets(task, seed=seed)
        task_reports[task_id] = {"case_sets": {}, "candidates": {}}
        summaries[task_id] = {}
        for name, role, expression in specs[task_id]:
            start = time.perf_counter()
            report = verify_expression(
                task, expression, case_sets=case_sets, seed=seed
            )
            elapsed = time.perf_counter() - start
            task_reports[task_id]["candidates"][name] = {
                "role": role,
                "expression": expression,
                "wall_seconds": elapsed,
                "report": report,
            }
            summaries[task_id][name] = _summary(report)
            print(
                f"{task_id:16s} {name:24s} valid={report['valid']} "
                f"compilable={report['compilable']} reward={report['reward']:.4f} "
                f"visible={(summaries[task_id][name]['visible_accuracy'])} "
                f"hidden_macro={report['reward_components']['hidden_accuracy_macro'] if report['reward_components'] else 0.0:.4f} "
                f"({elapsed:.1f}s)",
                flush=True,
            )
        task_reports[task_id]["case_sets"] = {
            case_set.name: {
                "description": case_set.description,
                "seed": case_set.seed,
                "cases": len(case_set.cases),
            }
            for case_set in case_sets
        }

        solution = summaries[task_id]["reference_solution"]
        checks.append((f"{task_id} solution hidden accuracy", (
            solution["valid"] and solution["compilable"]
            and all(entry["transformer_accuracy"] == 1.0
                    for entry in solution["case_sets"].values())
        )))
        checks.append((f"{task_id} solution reward > 0.99",
                       solution["reward"] > 0.99))
        invalid = summaries[task_id]["unknown_op"]
        checks.append((f"{task_id} invalid rejected",
                       not invalid["valid"] and not invalid["compilable"]))

    # Memorization negative control: visible accuracy 1.0 must not yield a
    # high reward because reward uses only hidden/length/family cases.
    for task_id in ("reverse", "previous_token"):
        specialist = summaries[task_id]["short_length_specialist"]
        checks.append((f"{task_id} memorizer visible accuracy == 1.0",
                       specialist["visible_accuracy"] == 1.0))
        checks.append((f"{task_id} memorizer length accuracy < 0.5",
                       specialist["case_sets"]["length_generalization"]["transformer_accuracy"] < 0.5))
        checks.append((f"{task_id} memorizer reward below solution",
                       specialist["reward"] < summaries[task_id]["reference_solution"]["reward"]))

    uncompilable = summaries["reverse"]["composite_selector"]
    checks.append(("valid but uncompilable is distinguished",
                   uncompilable["valid"] and not uncompilable["compilable"]))

    # Causality negative controls: compile future-dependent programs without
    # causal masking.  The verifier must reject them even if they are valid.
    causality_controls = {}
    for task_id, expression in (
        ("previous_token", _next_token()),
        ("fraction_so_far", _future_fraction()),
    ):
        task = TASKS[task_id]
        report = verify_expression(
            task, expression,
            case_sets=default_case_sets(task, seed=seed),
            seed=seed, causal=False,
        )
        causality_controls[task_id] = {
            "expression": expression,
            "summary": _summary(report),
        }
        checks.append((f"{task_id} noncausal control rejected",
                       report["reward_components"]["causality_gate"] == 0.0
                       and report["causality"]["future_perturbation_checks_passed"]
                       < report["causality"]["future_perturbation_checks"]))
        print(f"{task_id:16s} {'noncausal_control':24s} "
              f"gate={report['reward_components']['causality_gate']} "
              f"future={report['causality']['future_perturbation_checks_passed']}/"
              f"{report['causality']['future_perturbation_checks']}", flush=True)

    # Sandbox equivalence on all five reference solutions.
    sandbox_reports = {}
    for task_id in sorted(TASKS):
        task = TASKS[task_id]
        case_sets = default_case_sets(task, seed=seed)
        start = time.perf_counter()
        sandbox = verify_expression_sandboxed(
            task, task.solution, case_sets=case_sets, seed=seed, timeout=180
        )
        elapsed = time.perf_counter() - start
        in_process = task_reports[task_id]["candidates"]["reference_solution"]["report"]
        match = (
            "sandbox_error" not in sandbox
            and sandbox["valid"] == in_process["valid"]
            and sandbox["compilable"] == in_process["compilable"]
            and sandbox["parameter_count"] == in_process["parameter_count"]
            and sandbox["reward"] == in_process["reward"]
            and all(
                sandbox["case_sets"][name]["transformer_accuracy"]
                == in_process["case_sets"][name]["transformer_accuracy"]
                for name in in_process["case_sets"]
            )
        )
        sandbox_reports[task_id] = {
            "wall_seconds": elapsed,
            "matches_in_process": match,
            "summary": _summary(sandbox),
        }
        checks.append((f"{task_id} sandbox matches in-process", match))
        print(f"{task_id:16s} {'sandbox_solution':24s} match={match} "
              f"reward={sandbox['reward']:.4f} ({elapsed:.1f}s)", flush=True)

    report = {
        "experiment": "independent_verifier_reward",
        "candidate_source": "hand_written_reference_and_negative_controls",
        "llm_generation": False,
        "seed": seed,
        "versions": {
            package: version(package)
            for package in ("tracr", "jax", "jaxlib", "dm-haiku", "numpy")
        },
        "reward_definition": (
            "macro mean of transformer exact-match accuracy on hidden_random, "
            "length_generalization, and family_generalization; visible prompt "
            "cases excluded; causal tasks gated on prefix and "
            "future-perturbation checks; reward = max(0, accuracy * gate - "
            "0.01 * min(1, parameters/100000)); invalid/uncompilable/"
            "execution-failing candidates receive 0"
        ),
        "tasks": task_reports,
        "summaries": summaries,
        "causality_negative_controls": causality_controls,
        "sandbox_equivalence": sandbox_reports,
        "checks": [{"check": name, "passed": passed} for name, passed in checks],
        "all_checks_passed": all(passed for _, passed in checks),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output_path}")
    for name, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    return 0 if report["all_checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())