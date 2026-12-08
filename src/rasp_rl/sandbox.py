"""Resource-isolated verification of untrusted candidate expressions.

The verifier itself never executes candidate Python, but Tracr compilation is
complex native/Python code and should not run without limits when candidates
come from a generator.  This module runs the normal verifier in a fresh
subprocess with a wall-clock timeout, CPU limit, address-space limit, and a
bounded file-size limit.  The parent process is unaffected by crashes or
runaway memory.  Rlimits are applied by the worker before Tracr/JAX imports;
the wall-clock timeout is enforced by the parent and cannot be disabled by the
worker.

This is process isolation, not a security boundary against malicious native
code.  It is appropriate for generated JSON expressions, which are validated
before any Tracr object is built.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

from .tasks import Task
from .verifier import DEFAULT_SEED, default_case_sets

SRC_DIR = Path(__file__).resolve().parents[1]


def _failure(task: Task, expression, message: str, **extra) -> dict:
    report = {
        "task_id": task.task_id,
        "expression": expression,
        "valid": False,
        "compilable": False,
        "sandbox_error": message,
        "reward": 0.0,
        "case_sets": {},
        "causality": None,
        "visible_diagnostic": None,
    }
    report.update(extra)
    return report


def verify_expression_sandboxed(
    task: Task,
    expression,
    case_sets=None,
    seed: int = DEFAULT_SEED,
    timeout: float = 120.0,
    memory_mb: int = 4096,
    cpu_seconds: int | None = None,
    causal=None,
    check_causality: bool = True,
) -> dict:
    """Run :func:`rasp_rl.verifier.verify_expression` in a limited subprocess."""
    case_sets = tuple(case_sets) if case_sets is not None else default_case_sets(
        task, seed=seed
    )
    request = {
        "task_id": task.task_id,
        "expression": expression,
        "seed": seed,
        "causal": causal,
        "check_causality": check_causality,
        "case_sets": [
            {
                "name": case_set.name,
                "description": case_set.description,
                "seed": case_set.seed,
                "cases": [list(case) for case in case_set.cases],
            }
            for case_set in case_sets
        ],
    }
    if cpu_seconds is None:
        cpu_seconds = max(1, int(math.ceil(timeout)) + 1)

    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["RASP_RL_SANDBOX"] = "1"
    env["RASP_RL_CPU_SECONDS"] = str(cpu_seconds)
    env["RASP_RL_MEMORY_MB"] = str(memory_mb)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        str(SRC_DIR) if not existing_pythonpath
        else str(SRC_DIR) + os.pathsep + existing_pythonpath
    )

    try:
        completed = subprocess.run(
            [sys.executable, "-m", "rasp_rl.verifier_worker"],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=str(SRC_DIR.parent),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return _failure(
            task, expression,
            f"sandbox wall-clock timeout after {timeout} seconds",
            timeout_seconds=timeout,
        )
    except Exception as exc:
        return _failure(
            task, expression,
            f"sandbox launch failure: {type(exc).__name__}: {exc}",
        )

    if completed.returncode != 0:
        return _failure(
            task, expression,
            f"sandbox worker exited {completed.returncode}: "
            f"{completed.stderr[-1000:]}",
            returncode=completed.returncode,
        )
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return _failure(
            task, expression,
            "sandbox worker produced invalid JSON: "
            f"{completed.stdout[:500]!r}; stderr={completed.stderr[-500:]!r}",
        )
    report["sandbox"] = {
        "isolated": True,
        "timeout_seconds": timeout,
        "memory_mb": memory_mb,
        "cpu_seconds": cpu_seconds,
    }
    return report


def verify_records_sandboxed(task: Task, records, case_sets=None,
                             seed: int = DEFAULT_SEED, **kwargs) -> dict:
    reports = [
        verify_expression_sandboxed(
            task, record.get("expression"), case_sets=case_sets,
            seed=seed, **kwargs,
        )
        for record in records
    ]
    rewards = [report["reward"] for report in reports]
    return {
        "task_id": task.task_id,
        "candidates": len(reports),
        "valid": sum(bool(report["valid"]) for report in reports),
        "compilable": sum(bool(report["compilable"]) for report in reports),
        "sandbox_errors": sum("sandbox_error" in report for report in reports),
        "mean_reward": sum(rewards) / len(rewards) if rewards else None,
        "reports": reports,
    }