"""Independent verifier and reward for candidate RASP expressions.

The verifier is separate from generation and from the visible prompt examples.
It scores candidates on deterministic hidden randomized cases, held-out
lengths, and held-out structural families.  Visible prompt cases are reported
only as diagnostics and never contribute to reward, so memorizing them cannot
increase reward.

For causal tasks, reward is gated on both prefix consistency and a
future-perturbation test: changing only tokens after position ``i`` must not
change outputs at or before ``i``.  Resource measurements are reported and a
small parameter-count penalty breaks ties between equally correct programs.

Compilation and inference still use real Tracr transformers.  No candidate
Python is executed and no candidate is asked to assess its own correctness.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from .evaluate import (
    BOS,
    _outputs_match,
    compile_expression,
    evaluate_compiled,
)
from .tasks import TASKS, Task, get_task

DEFAULT_SEED = 20261208
HIDDEN_RANDOM_COUNT = 48
LENGTH5_SAMPLE_COUNT = 32
CAUSALITY_CASE_COUNT = 24
RESOURCE_PENALTY_WEIGHT = 0.01
RESOURCE_PENALTY_PARAMETER_SCALE = 100_000


@dataclass(frozen=True)
class CaseSet:
    """A named, deterministic collection of evaluation inputs."""

    name: str
    cases: tuple[tuple[int, ...], ...]
    description: str
    seed: int | None = None


def _exhaustive(vocab, lengths):
    return [
        tuple(values)
        for length in lengths
        for values in itertools.product(tuple(vocab), repeat=length)
    ]


def _without(cases, excluded):
    excluded = set(excluded)
    return tuple(case for case in cases if case not in excluded)


def hidden_random_cases(task: Task, seed: int = DEFAULT_SEED,
                        count: int = HIDDEN_RANDOM_COUNT) -> CaseSet:
    """Seeded random cases over the full length range, excluding prompt cases."""
    pool = _without(
        _exhaustive(task.vocab, range(1, task.max_seq_len + 1)),
        task.visible_cases,
    )
    rng = random.Random(seed)
    selected = rng.sample(list(pool), min(count, len(pool)))
    return CaseSet(
        name="hidden_random",
        cases=tuple(sorted(selected)),
        description=(
            f"{len(selected)} seeded random sequences over lengths "
            f"1..{task.max_seq_len}, excluding all visible prompt cases"
        ),
        seed=seed,
    )


def length_generalization_cases(
    task: Task,
    seed: int = DEFAULT_SEED,
    long_sample: int = LENGTH5_SAMPLE_COUNT,
) -> CaseSet:
    """Cases longer than any visible prompt case.

    Length 4 is exhaustive (81 cases for the three-token vocabulary).  Length
    5 is a seeded sample because exhaustive 243-case transformer evaluation is
    unnecessary for a screening signal.  Visible cases are excluded.
    """
    first_long = max(len(case) for case in task.visible_cases) + 1
    exhaustive_lengths = [
        length for length in range(first_long, task.max_seq_len + 1)
        if length <= first_long
    ]
    sampled_lengths = [
        length for length in range(first_long, task.max_seq_len + 1)
        if length > first_long
    ]
    cases = _exhaustive(task.vocab, exhaustive_lengths)
    rng = random.Random(seed + 1)
    for length in sampled_lengths:
        pool = _exhaustive(task.vocab, [length])
        cases.extend(rng.sample(pool, min(long_sample, len(pool))))
    cases = _without(cases, task.visible_cases)
    return CaseSet(
        name="length_generalization",
        cases=cases,
        description=(
            f"lengths {first_long}..{task.max_seq_len}: exhaustive length "
            f"{first_long}, seeded sample of longer lengths; visible cases excluded"
        ),
        seed=seed + 1,
    )


def family_generalization_cases(task: Task) -> CaseSet:
    """Held-out structural families: constants, alternation, monotone runs,
    and repeated motifs.  These probe systematic generalization rather than
    memorization of random or prompt sequences."""
    vocab = tuple(task.vocab)
    max_len = task.max_seq_len
    cases = set()

    for length in range(1, max_len + 1):
        for value in vocab:
            cases.add((value,) * length)

    for first in vocab:
        for second in vocab:
            if first == second:
                continue
            for length in range(2, max_len + 1):
                cases.add(tuple(
                    first if index % 2 == 0 else second
                    for index in range(length)
                ))

    for length in range(3, max_len + 1):
        for combo in itertools.combinations_with_replacement(vocab, length):
            cases.add(tuple(combo))
            cases.add(tuple(reversed(combo)))

    for motif_length in (2, 3):
        for motif in itertools.product(vocab, repeat=motif_length):
            if len(set(motif)) != motif_length:
                continue
            for length in range(motif_length, max_len + 1):
                cases.add(tuple(
                    motif[index % motif_length] for index in range(length)
                ))

    cases = _without(sorted(cases), task.visible_cases)
    return CaseSet(
        name="family_generalization",
        cases=cases,
        description=(
            "constant, alternating, monotone, and repeated-motif sequences; "
            "visible cases excluded"
        ),
    )


def default_case_sets(task: Task, seed: int = DEFAULT_SEED) -> tuple[CaseSet, ...]:
    return (
        hidden_random_cases(task, seed=seed),
        length_generalization_cases(task, seed=seed),
        family_generalization_cases(task),
    )


def causality_cases(task: Task, seed: int = DEFAULT_SEED,
                    count: int = CAUSALITY_CASE_COUNT) -> CaseSet:
    return CaseSet(
        name="causality_probe",
        cases=hidden_random_cases(task, seed=seed + 17, count=count).cases,
        description="seeded random cases for prefix and future-perturbation checks",
        seed=seed + 17,
    )


def _future_perturbed(case, vocab):
    """Change every token after the cut, using a fixed-point-free permutation."""
    order = tuple(vocab)
    shifted = {value: order[(index + 1) % len(order)]
               for index, value in enumerate(order)}
    return tuple(shifted[value] for value in case)


def check_causality(task: Task, model, cases) -> dict:
    """Prefix consistency plus future-perturbation checks on a real model."""
    result = {
        "applicable": bool(task.causal),
        "cases": len(cases),
        "prefix_checks": 0,
        "prefix_checks_passed": 0,
        "future_perturbation_checks": 0,
        "future_perturbation_checks_passed": 0,
        "violations": [],
    }
    if not task.causal:
        return result

    def record(kind, case, position, want, got):
        if len(result["violations"]) < 10:
            result["violations"].append({
                "kind": kind,
                "case": list(case),
                "position": position,
                "want": want,
                "got": got,
            })

    for case in cases:
        if len(case) < 2:
            continue
        decoded = list(model.apply([BOS, *case]).decoded)

        prefix = case[:-1]
        prefix_decoded = list(model.apply([BOS, *prefix]).decoded)
        result["prefix_checks"] += 1
        prefix_ok = len(prefix_decoded) == len(prefix) + 1
        for position in range(1, min(len(decoded), len(prefix_decoded))):
            if not _outputs_match(decoded[position], prefix_decoded[position]):
                prefix_ok = False
                record("prefix", case, position,
                       decoded[position], prefix_decoded[position])
        result["prefix_checks_passed"] += int(prefix_ok)

        for cut in range(1, len(case)):
            perturbed = case[:cut] + _future_perturbed(case[cut:], task.vocab)
            perturbed_decoded = list(model.apply([BOS, *perturbed]).decoded)
            result["future_perturbation_checks"] += 1
            future_ok = len(perturbed_decoded) == len(case) + 1
            for position in range(1, cut + 1):
                if not _outputs_match(decoded[position], perturbed_decoded[position]):
                    future_ok = False
                    record("future_perturbation", case, position,
                           decoded[position], perturbed_decoded[position])
            result["future_perturbation_checks_passed"] += int(future_ok)

    result["passed"] = (
        result["prefix_checks_passed"] == result["prefix_checks"]
        and result["future_perturbation_checks_passed"]
        == result["future_perturbation_checks"]
    )
    return result


def _accuracy(passed: int, total: int):
    return passed / total if total else None


def compute_reward(case_set_reports, causality_report, parameter_count,
                   compilable=True, execution_ok=True) -> dict:
    """Reward from hidden correctness only.

    * Invalid, uncompilable, or execution-failing candidates receive 0.
    * Visible prompt cases are not inputs to this function.
    * Each hidden case set has equal weight (macro average), so a large family
      cannot dominate the score.
    * Causal tasks must pass every prefix and future-perturbation check.
    * The resource term is a small tie-breaker, never a reward for merely
      producing a compilable program.
    """
    if not compilable or not execution_ok:
        return {
            "reward": 0.0,
            "hidden_accuracy_macro": 0.0,
            "hidden_accuracy_micro": 0.0,
            "causality_gate": 0.0,
            "resource_penalty": 0.0,
        }

    accuracies = [
        report["transformer_accuracy"] for report in case_set_reports
        if report["transformer_accuracy"] is not None
    ]
    macro = sum(accuracies) / len(accuracies) if accuracies else 0.0
    total_cases = sum(report["cases_total"] for report in case_set_reports)
    total_passed = sum(report["transformer_cases_passed"]
                       for report in case_set_reports)
    micro = total_passed / total_cases if total_cases else 0.0

    causality_gate = 1.0
    if causality_report.get("applicable"):
        causality_gate = 1.0 if causality_report.get("passed") else 0.0

    parameters = parameter_count or 0
    resource_penalty = RESOURCE_PENALTY_WEIGHT * min(
        1.0, parameters / RESOURCE_PENALTY_PARAMETER_SCALE
    )
    reward = max(0.0, macro * causality_gate - resource_penalty)
    return {
        "reward": reward,
        "hidden_accuracy_macro": macro,
        "hidden_accuracy_micro": micro,
        "causality_gate": causality_gate,
        "resource_penalty": resource_penalty,
    }


def verify_expression(task: Task, expression, case_sets=None, seed: int = DEFAULT_SEED,
                      causal=None, check_causality_flag: bool = True) -> dict:
    """Compile once and score one candidate on all hidden case sets."""
    case_sets = tuple(case_sets) if case_sets is not None else default_case_sets(
        task, seed=seed
    )
    program, model, info = compile_expression(task, expression, causal=causal)
    report = {
        "task_id": task.task_id,
        "expression": expression,
        "valid": info["valid"],
        "compilable": info["compilable"],
        "compile_seconds": info["compile_seconds"],
        "parameter_count": info["parameter_count"],
        "parameter_bytes_uncompressed": info["parameter_bytes_uncompressed"],
        "versions": info["versions"],
        "error": info["error"],
        "case_sets": {},
        "visible_diagnostic": None,
        "causality": None,
        "reward": 0.0,
        "reward_components": None,
    }
    if not info["compilable"]:
        return report

    visible = evaluate_compiled(
        task, program, model, task.visible_cases, "visible", info,
        check_prefix=False,
    )
    report["visible_diagnostic"] = {
        "cases_total": visible["cases_total"],
        "transformer_cases_passed": visible["transformer_cases_passed"],
        "transformer_accuracy": _accuracy(
            visible["transformer_cases_passed"], visible["cases_total"]
        ),
        "note": "visible prompt cases are diagnostics only and excluded from reward",
    }

    execution_ok = True
    case_set_reports = []
    for case_set in case_sets:
        result = evaluate_compiled(
            task, program, model, case_set.cases, case_set.name, info,
            check_prefix=False,
        )
        case_report = {
            "name": case_set.name,
            "description": case_set.description,
            "seed": case_set.seed,
            "cases_total": result["cases_total"],
            "interpreter_cases_passed": result["interpreter_cases_passed"],
            "transformer_cases_passed": result["transformer_cases_passed"],
            "interpreter_accuracy": _accuracy(
                result["interpreter_cases_passed"], result["cases_total"]
            ),
            "transformer_accuracy": _accuracy(
                result["transformer_cases_passed"], result["cases_total"]
            ),
            "positions_checked": result["positions_checked"],
            "undefined_positions_skipped": result["undefined_positions_skipped"],
            "inference_seconds": result["inference_seconds"],
            "error": result["error"],
            "mismatches": result["mismatches"],
        }
        if result["error"] is not None:
            execution_ok = False
        case_set_reports.append(case_report)
        report["case_sets"][case_set.name] = case_report

    causal_report = {"applicable": False, "passed": True}
    if task.causal and check_causality_flag:
        probe = causality_cases(task, seed=seed)
        causal_report = check_causality(task, model, probe.cases)
        causal_report["case_set"] = {
            "name": probe.name,
            "description": probe.description,
            "seed": probe.seed,
            "cases_total": len(probe.cases),
        }
    report["causality"] = causal_report

    reward_components = compute_reward(
        case_set_reports,
        causal_report,
        info["parameter_count"],
        compilable=info["compilable"],
        execution_ok=execution_ok,
    )
    report["reward_components"] = reward_components
    report["reward"] = reward_components["reward"]
    return report


def verify_records(task: Task, records, case_sets=None,
                   seed: int = DEFAULT_SEED) -> dict:
    """Verify candidate records for one task and summarize the reward distribution."""
    reports = [
        verify_expression(task, record.get("expression"),
                          case_sets=case_sets, seed=seed)
        for record in records
    ]
    rewards = [report["reward"] for report in reports]
    return {
        "task_id": task.task_id,
        "candidates": len(reports),
        "valid": sum(bool(report["valid"]) for report in reports),
        "compilable": sum(bool(report["compilable"]) for report in reports),
        "mean_reward": sum(rewards) / len(rewards) if rewards else None,
        "perfect_reward": sum(reward >= 1.0 - RESOURCE_PENALTY_WEIGHT
                              for reward in rewards),
        "reports": reports,
    }


def load_records(path: Path):
    text = path.read_text()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict) and isinstance(data.get("candidates"), list):
        return data["candidates"]
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError("candidate file must contain a JSON object or list")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, type=Path,
                        help="JSONL/JSON candidate records with task_id and expression")
    parser.add_argument("--out", type=Path, help="write the full JSON report here")
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="verify only these tasks (default: all present)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    records = load_records(args.candidates)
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

    task_reports = [
        verify_records(get_task(task_id), grouped[task_id], seed=args.seed)
        for task_id in sorted(grouped) if grouped[task_id]
    ]
    report = {
        "experiment": "independent_verifier",
        "seed": args.seed,
        "candidate_file": str(args.candidates),
        "tasks": {entry["task_id"]: entry for entry in task_reports},
    }
    output = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())