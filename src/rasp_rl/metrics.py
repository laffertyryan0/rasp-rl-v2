"""Small, dependency-free metrics helpers."""

from __future__ import annotations

import math


def pass_at_k(n: int, c: int, k: int):
    """Unbiased pass@k estimator from ``n`` samples with ``c`` correct.

    Returns ``None`` when the estimate is undefined (for example ``k > n``).
    This is the standard estimator from Chen et al. (2021):
    ``1 - comb(n - c, k) / comb(n, k)``.
    """
    if n <= 0 or k <= 0 or k > n:
        return None
    if c < 0 or c > n:
        raise ValueError("c must satisfy 0 <= c <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def rate(count: int, total: int):
    return count / total if total else None
