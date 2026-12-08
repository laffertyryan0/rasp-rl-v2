"""Compile and execute validated RASP expressions on real Tracr transformers.

Evaluation always uses independent task references.  A candidate is never
asked to assess its own correctness.  Invalid expressions, compile failures,
interpreter failures, transformer mismatches, and causal prefix violations
are recorded as distinct outcomes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from importlib.metadata import version
from pathlib import Path

from .expressions import ExpressionError, build_expression, validate_expression
from .metrics import mean, pass_at_k, rate
from .tasks import TASKS, Task, get_task

BOS = "BOS"
FLOAT_REL_TOL = 1e-5
FLOAT_ABS_TOL = 1e-6


def _versions():
    result = {}
    for package in ("tracr", "jax", "jaxlib", "dm-haiku", "numpy"):
        try:
            result[package] = version(package)
        except Exception:
            result[package] = None
    return result


def values_match(want, got, rel_tol=FLOAT_REL_TOL, abs_tol=FLOAT_ABS_TOL) -> bool:
    """Compare a reference value with a decoded value.

    ``None`` in the independent reference denotes an intentionally undefined
    position (for example Tracr's no-predecessor ``default=None``) and is not
    scored.
    """
    if want is None:
        return True
    if isinstance(want, bool):
        return isinstance(got, bool) and got == want
    if isinstance(want, (int, float)):
        # Tracr's interpreter can produce booleans for a numerical aggregate
        # whose values are boolean (for example fraction_so_far), while the
        # compiled transformer decodes the same quantity as 0.0/1.0.
        if isinstance(got, bool):
            got = int(got)
        if not isinstance(got, (int, float)):
            return False
        return math.isclose(float(want), float(got), rel_tol=rel_tol, abs_tol=abs_tol)
    return got == want


def _outputs_match(a, b, rel_tol=FLOAT_REL_TOL, abs_tol=FLOAT_ABS_TOL) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    return a == b


def _parameter_stats(model):
    arrays = [a for module in model.params.values() for a in module.values()]
    return (
        sum(int(a.size) for a in arrays),
        sum(int(a.nbytes) for a in arrays),
    )


def compile_expression(task: Task, expression, causal=None):
    """Validate, build, and compile one candidate.

    Returns ``(program, model, info)``.  ``program`` and ``model`` are ``None``
    when validation, construction, or compilation fails; ``info`` always
    contains the validity/compilability flags, timing, parameter counts, and
    the first error.  ``causal`` overrides the task setting only for verifier
    negative-control tests; normal evaluation uses ``task.causal``.
    """
    info = {
        "valid": False,
        "compilable": False,
        "compile_seconds": None,
        "parameter_count": None,
        "parameter_bytes_uncompressed": None,
        "versions": _versions(),
        "error": None,
    }
    try:
        validate_expression(expression)
        info["valid"] = True
        program = build_expression(expression)
    except ExpressionError as exc:
        info["error"] = f"invalid expression: {exc}"
        return None, None, info
    except Exception as exc:  # Tracr construction failure on a valid expression.
        info["error"] = f"build failure: {type(exc).__name__}: {exc}"
        return None, None, info

    try:
        from tracr.compiler import compiling

        start = time.perf_counter()
        model = compiling.compile_rasp_to_model(
            program,
            vocab=set(task.vocab),
            max_seq_len=task.max_seq_len,
            causal=task.causal if causal is None else causal,
            compiler_bos=BOS,
        )
        info["compile_seconds"] = time.perf_counter() - start
        info["compilable"] = True
        info["parameter_count"], info["parameter_bytes_uncompressed"] = \
            _parameter_stats(model)
    except Exception as exc:
        info["error"] = f"compile failure: {type(exc).__name__}: {exc}"[:2000]
        return None, None, info
    return program, model, info


def evaluate_compiled(task: Task, program, model, cases, case_split: str,
                      compile_info: dict, check_prefix: bool = True) -> dict:
    """Run an already compiled candidate against independent references."""
    result = {
        "task_id": task.task_id,
        "case_split": case_split,
        "valid": False,
        "compilable": False,
        "passed": False,
        "cases_total": len(cases),
        "interpreter_cases_passed": 0,
        "transformer_cases_passed": 0,
        "positions_checked": 0,
        "undefined_positions_skipped": 0,
        "causal_prefix_checks_passed": 0,
        "causal_prefix_checks_expected": (
            sum(1 for case in cases if len(case) >= 2)
            if task.causal and check_prefix else 0
        ),
        "compile_seconds": None,
        "inference_seconds": None,
        "parameter_count": None,
        "parameter_bytes_uncompressed": None,
        "versions": _versions(),
        "error": None,
        "mismatches": [],
    }
    result.update(compile_info)
    if not result["compilable"]:
        return result

    def record_mismatch(kind, case, position, want, got):
        if len(result["mismatches"]) < 10:
            result["mismatches"].append(
                {"kind": kind, "case": list(case), "position": position,
                 "want": want, "got": got}
            )

    inference_start = time.perf_counter()
    try:
        for case in cases:
            expected = list(task.reference(case))
            case_ok_interpreter = True
            case_ok_transformer = True

            interpreted = list(program(list(case)))
            if len(interpreted) != len(expected):
                case_ok_interpreter = False
                record_mismatch("interpreter_length", case, None, len(expected), len(interpreted))
            else:
                for position, (want, got) in enumerate(zip(expected, interpreted)):
                    if want is None:
                        continue
                    if not values_match(want, got):
                        case_ok_interpreter = False
                        record_mismatch("interpreter", case, position, want, got)
            result["interpreter_cases_passed"] += int(case_ok_interpreter)

            decoded = list(model.apply([BOS, *case]).decoded)
            if not decoded or decoded[0] != BOS:
                case_ok_transformer = False
                record_mismatch("bos", case, 0, BOS, decoded[0] if decoded else None)
            actual = decoded[1:]
            if len(actual) != len(expected):
                case_ok_transformer = False
                record_mismatch("transformer_length", case, None, len(expected), len(actual))
            else:
                for position, (want, got) in enumerate(zip(expected, actual)):
                    if want is None:
                        result["undefined_positions_skipped"] += 1
                        continue
                    result["positions_checked"] += 1
                    if not values_match(want, got):
                        case_ok_transformer = False
                        record_mismatch("transformer", case, position, want, got)
            result["transformer_cases_passed"] += int(case_ok_transformer)

            if task.causal and check_prefix and len(case) >= 2:
                prefix = case[:-1]
                prefix_decoded = list(model.apply([BOS, *prefix]).decoded)
                shared = min(len(prefix_decoded), len(decoded))
                prefix_ok = len(prefix_decoded) == len(prefix) + 1
                for position in range(1, shared):
                    if not _outputs_match(decoded[position], prefix_decoded[position]):
                        prefix_ok = False
                        record_mismatch(
                            "causal_prefix", case, position,
                            decoded[position], prefix_decoded[position],
                        )
                if not prefix_ok:
                    result["error"] = "causal prefix consistency failure"
                result["causal_prefix_checks_passed"] += int(prefix_ok)
    except Exception as exc:
        result["error"] = f"execution failure: {type(exc).__name__}: {exc}"[:2000]
        result["inference_seconds"] = time.perf_counter() - inference_start
        return result

    result["inference_seconds"] = time.perf_counter() - inference_start
    result["passed"] = (
        result["interpreter_cases_passed"] == len(cases)
        and result["transformer_cases_passed"] == len(cases)
        and result["causal_prefix_checks_passed"]
        == result["causal_prefix_checks_expected"]
    )
    return result


def evaluate_expression(task: Task, expression, cases, case_split: str,
                        causal=None, check_prefix: bool = True) -> dict:
    """Compile one candidate and check it against independent references."""
    program, model, info = compile_expression(task, expression, causal=causal)
    return evaluate_compiled(
        task, program, model, cases, case_split, info,
        check_prefix=check_prefix,
    )


def _canonical(expression):
    try:
        return json.dumps(expression, sort_keys=True, separators=(",", ":"))
    except Exception:
        return repr(expression)


def evaluate_records(task: Task, records: list[dict], case_split: str = "held_out",
                     k: int = 5, candidate_source: str = "candidate_file") -> dict:
    """Evaluate all records for one task, caching duplicate expressions."""
    if case_split == "held_out":
        cases = task.held_out_cases
    elif case_split == "visible":
        cases = task.visible_cases
    elif case_split == "all":
        cases = task.all_cases
    else:
        raise ValueError(f"unknown case split: {case_split}")

    cache = {}
    results = []
    for index, record in enumerate(records):
        expression = record.get("expression")
        key = _canonical(expression)
        if key not in cache:
            cache[key] = evaluate_expression(task, expression, cases, case_split)
        base = dict(cache[key])
        usage = record.get("usage") or {}
        base.update({
            "sample_index": record.get("sample_index", index),
            "candidate_source": record.get("source", candidate_source),
            "model": record.get("model"),
            "expression": expression,
            "generation_parse_error": record.get("parse_error"),
            "usage": usage,
            "cost_usd": record.get("cost_usd"),
            "provider_cost": record.get("provider_cost"),
        })
        results.append(base)

    n = len(records)
    valid = sum(bool(r["valid"]) for r in results)
    compilable = sum(bool(r["compilable"]) for r in results)
    passed = sum(bool(r["passed"]) for r in results)
    token_values = [
        r["usage"].get("total_tokens") for r in results
        if isinstance(r.get("usage"), dict)
        and isinstance(r["usage"].get("total_tokens"), (int, float))
    ]
    cost_values = [
        r["cost_usd"] for r in results if isinstance(r.get("cost_usd"), (int, float))
    ]
    provider_cost_values = [
        r["provider_cost"] for r in results
        if isinstance(r.get("provider_cost"), (int, float))
    ]

    return {
        "task_id": task.task_id,
        "case_split": case_split,
        "candidates": n,
        "unique_expressions": len(cache),
        "valid": valid,
        "compilable": compilable,
        "passed": passed,
        "invalid": n - valid,
        "uncompilable": valid - compilable,
        "execution_failed": compilable - passed,
        "invalid_rate": rate(n - valid, n),
        "uncompilable_rate": rate(valid - compilable, n),
        "execution_failure_rate": rate(compilable - passed, n),
        "pass_at_1": pass_at_k(n, passed, 1),
        "pass_at_k": pass_at_k(n, passed, k),
        "k": k,
        "total_tokens": sum(token_values) if token_values else None,
        "token_records": len(token_values),
        "configured_cost_usd": sum(cost_values) if cost_values else None,
        "cost_records": len(cost_values),
        "provider_reported_cost": sum(provider_cost_values) if provider_cost_values else None,
        "provider_cost_records": len(provider_cost_values),
        "results": results,
    }


def build_report(task_reports: list[dict], metadata: dict) -> dict:
    candidates = sum(r["candidates"] for r in task_reports)
    passed = sum(r["passed"] for r in task_reports)
    valid = sum(r["valid"] for r in task_reports)
    compilable = sum(r["compilable"] for r in task_reports)
    token_values = [r["total_tokens"] for r in task_reports if r["total_tokens"] is not None]
    cost_values = [
        r["configured_cost_usd"] for r in task_reports
        if r["configured_cost_usd"] is not None
    ]
    provider_cost_values = [
        r["provider_reported_cost"] for r in task_reports
        if r["provider_reported_cost"] is not None
    ]
    report = {
        **metadata,
        "tasks": {r["task_id"]: r for r in task_reports},
        "aggregate": {
            "task_count": len(task_reports),
            "candidates": candidates,
            "valid": valid,
            "compilable": compilable,
            "passed": passed,
            "invalid_rate": rate(candidates - valid, candidates),
            "uncompilable_rate": rate(valid - compilable, candidates),
            "execution_failure_rate": rate(compilable - passed, candidates),
            "micro_pass_at_1": rate(passed, candidates),
            "macro_pass_at_1": mean([r["pass_at_1"] for r in task_reports]),
            "macro_pass_at_k": mean([r["pass_at_k"] for r in task_reports]),
            "k": task_reports[0]["k"] if task_reports else None,
            "total_tokens": sum(token_values) if token_values else None,
            "configured_cost_usd": sum(cost_values) if cost_values else None,
            "provider_reported_cost": (
                sum(provider_cost_values) if provider_cost_values else None
            ),
        },
    }
    return report


def load_candidate_records(path: Path) -> list[dict]:
    text = path.read_text()
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        if isinstance(data, dict) and isinstance(data.get("candidates"), list):
            records = data["candidates"]
        elif isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            records = [data]
        else:
            raise ValueError("candidate file must contain a JSON object or list")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("every candidate record must be a JSON object")
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path,
                        help="JSONL or JSON candidate records with task_id and expression")
    parser.add_argument("--out", type=Path, help="write the full JSON report here")
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="evaluate only these tasks (default: all present)")
    parser.add_argument("--split", choices=("held_out", "visible", "all"),
                        default="held_out")
    parser.add_argument("--k", type=int, default=5, help="k for pass@k (default: 5)")
    parser.add_argument("--source", default="candidate_file",
                        help="label recorded as the candidate source")
    args = parser.parse_args(argv)

    records = load_candidate_records(args.candidates)
    selected = set(args.task or TASKS)
    grouped = {task_id: [] for task_id in selected}
    for record in records:
        task_id = record.get("task_id")
        if task_id is None and len(selected) == 1:
            task_id = next(iter(selected))
            record["task_id"] = task_id
        if task_id not in selected:
            raise SystemExit(f"candidate has unknown or unselected task_id: {task_id!r}")
        grouped[task_id].append(record)

    task_reports = []
    for task_id in sorted(grouped):
        if not grouped[task_id]:
            continue
        task_reports.append(
            evaluate_records(
                get_task(task_id), grouped[task_id], case_split=args.split,
                k=args.k, candidate_source=args.source,
            )
        )
    report = build_report(task_reports, {
        "experiment": "candidate_evaluation",
        "candidate_source": args.source,
        "candidate_file": str(args.candidates),
        "case_split": args.split,
    })
    output = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
