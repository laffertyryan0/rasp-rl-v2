"""Subprocess entry point for sandboxed verification.

Reads one JSON request on stdin, runs the normal independent verifier, and
writes one JSON report on stdout.  The candidate expression remains data: it
is validated and mapped to whitelisted Tracr constructors, never executed as
Python.  This module is intentionally tiny so the parent can apply resource
limits and a hard timeout around the whole compile/execute path.
"""

from __future__ import annotations

import json
import os
import sys

from .tasks import get_task
from .verifier import CaseSet, verify_expression


def _apply_sandbox_limits() -> None:
    """Apply parent-configured rlimits before Tracr/JAX is imported."""
    if not os.environ.get("RASP_RL_SANDBOX"):
        return
    import resource

    cpu_seconds = int(os.environ.get("RASP_RL_CPU_SECONDS", "120"))
    memory_mb = int(os.environ.get("RASP_RL_MEMORY_MB", "4096"))
    fsize_mb = int(os.environ.get("RASP_RL_FSIZE_MB", "16"))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
    address_bytes = memory_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (address_bytes, address_bytes))
    fsize_bytes = fsize_mb * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))


def main() -> int:
    _apply_sandbox_limits()
    request = json.loads(sys.stdin.read())
    task = get_task(request["task_id"])
    case_sets = tuple(
        CaseSet(
            name=item["name"],
            cases=tuple(tuple(case) for case in item["cases"]),
            description=item.get("description", ""),
            seed=item.get("seed"),
        )
        for item in request["case_sets"]
    )
    report = verify_expression(
        task,
        request.get("expression"),
        case_sets=case_sets,
        seed=request.get("seed", 20261208),
        causal=request.get("causal"),
        check_causality_flag=request.get("check_causality", True),
    )
    sys.stdout.write(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())