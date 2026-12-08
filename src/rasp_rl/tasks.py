"""Task definitions with independent references and held-out cases.

The reference solutions are hand-written validation fixtures.  They are not
shown to a generator and are not evidence of LLM generation.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass(frozen=True)
class Task:
    task_id: str
    description: str
    causal: bool
    vocab: tuple[int, ...]
    max_seq_len: int
    visible_cases: tuple[tuple[int, ...], ...]
    held_out_cases: tuple[tuple[int, ...], ...]
    reference: Callable[[Sequence[int]], list]
    solution: dict
    solution_summary: str

    @property
    def all_cases(self) -> tuple[tuple[int, ...], ...]:
        return self.visible_cases + self.held_out_cases


def _exhaustive(vocab: Sequence[int], lengths: Sequence[int]):
    return [tuple(x) for n in lengths for x in itertools.product(sorted(vocab), repeat=n)]


_VISIBLE = tuple(
    _exhaustive((1, 2, 3), (1, 2))
    + [(1, 2, 3), (3, 2, 1), (1, 1, 2), (2, 3, 3)]
)
_HELD_OUT = tuple(
    _exhaustive((1, 2, 3), (3,))
    + [
        (1, 2, 3, 2),
        (2, 1, 2, 1),
        (3, 3, 1, 2),
        (1, 2, 3, 2, 1),
        (2, 3, 1, 2, 3),
        (3, 3, 3, 3, 3),
        (1, 1, 2, 3, 3),
        (3, 1, 1, 2),
    ]
)


def _tokens():
    return {"op": "tokens"}


def _indices():
    return {"op": "indices"}


def _select(keys, queries, comparison):
    return {"op": "select", "keys": keys, "queries": queries, "comparison": comparison}


def _aggregate(selector, value, default=None):
    node = {"op": "aggregate", "selector": selector, "value": value}
    if default is not None:
        node["default"] = default
    return node


def _width(selector):
    return {"op": "selector_width", "selector": selector}


_REVERSE_SOLUTION = _aggregate(
    _select(_indices(), {"op": "sub", "left": {"op": "sub", "left": {"op": "length"}, "right": _indices()}, "right": 1}, "=="),
    _tokens(),
)

_PREVIOUS_SOLUTION = _aggregate(
    _select(_indices(), {"op": "sub", "left": _indices(), "right": 1}, "=="),
    _tokens(),
)

_FRACTION_SOLUTION = {
    "op": "numerical",
    "value": _aggregate(
        _select(_indices(), _indices(), "<="),
        {"op": "numerical", "value": {"op": "compare", "left": _tokens(), "right": 1, "comparison": "=="}},
        default=0,
    ),
}

_HISTOGRAM_SOLUTION = _width(_select(_tokens(), _tokens(), "=="))

# Tracr's lib.make_sort tie-breaker with min_key=1 and max_seq_len=5:
# keys = tokens + indices / 5, then stable-sort by keys and return tokens.
_sort_keys = {
    "op": "add",
    "left": _tokens(),
    "right": {"op": "div", "left": _indices(), "right": 5},
}
_SORT_SOLUTION = _aggregate(
    _select(
        _width(_select(_sort_keys, _sort_keys, "<")),
        _indices(),
        "==",
    ),
    _tokens(),
)


def _reference_reverse(x):
    return list(reversed(list(x)))


def _reference_previous(x):
    return [None, *list(x)[:-1]]


def _reference_fraction(x, target=1):
    result = []
    count = 0
    for i, token in enumerate(x, 1):
        count += token == target
        result.append(count / i)
    return result


def _reference_histogram(x):
    values = list(x)
    return [values.count(token) for token in values]


def _reference_sort(x):
    return sorted(x)


TASKS = {
    task.task_id: task
    for task in (
        Task(
            task_id="reverse",
            description=(
                "Output the input sequence in reverse order. This is a non-causal "
                "task, so every output position may use the whole input."
            ),
            causal=False,
            vocab=(1, 2, 3),
            max_seq_len=5,
            visible_cases=_VISIBLE,
            held_out_cases=_HELD_OUT,
            reference=_reference_reverse,
            solution=_REVERSE_SOLUTION,
            solution_summary="aggregate(select(indices, length - indices - 1, ==), tokens)",
        ),
        Task(
            task_id="previous_token",
            description=(
                "Output position i must copy input token i-1. Position 0 has no "
                "predecessor and is undefined (not scored). This is causal: no "
                "output may depend on a future token."
            ),
            causal=True,
            vocab=(1, 2, 3),
            max_seq_len=5,
            visible_cases=_VISIBLE,
            held_out_cases=_HELD_OUT,
            reference=_reference_previous,
            solution=_PREVIOUS_SOLUTION,
            solution_summary="aggregate(select(indices, indices - 1, ==), tokens) with default=None",
        ),
        Task(
            task_id="fraction_so_far",
            description=(
                "Output position i is the fraction of input tokens up to and "
                "including i that are equal to 1. This is causal: no output may "
                "depend on a future token."
            ),
            causal=True,
            vocab=(1, 2, 3),
            max_seq_len=5,
            visible_cases=_VISIBLE,
            held_out_cases=_HELD_OUT,
            reference=_reference_fraction,
            solution=_FRACTION_SOLUTION,
            solution_summary=(
                "numerical(aggregate(select(indices, indices, <=), "
                "numerical(tokens == 1), default=0))"
            ),
        ),
        Task(
            task_id="histogram",
            description=(
                "Output position i is the number of times token x[i] occurs in "
                "the whole input. This is non-causal."
            ),
            causal=False,
            vocab=(1, 2, 3),
            max_seq_len=5,
            visible_cases=_VISIBLE,
            held_out_cases=_HELD_OUT,
            reference=_reference_histogram,
            solution=_HISTOGRAM_SOLUTION,
            solution_summary="selector_width(select(tokens, tokens, ==))",
        ),
        Task(
            task_id="sort",
            description=(
                "Output the input tokens sorted in nondecreasing order. This is "
                "non-causal. Inputs have length at most 5 and tokens in {1,2,3}."
            ),
            causal=False,
            vocab=(1, 2, 3),
            max_seq_len=5,
            visible_cases=_VISIBLE,
            held_out_cases=_HELD_OUT,
            reference=_reference_sort,
            solution=_SORT_SOLUTION,
            solution_summary=(
                "aggregate(select(selector_width(select(keys, keys, <)), "
                "indices, ==), tokens), keys = tokens + indices / 5"
            ),
        ),
    )
}


def get_task(task_id: str) -> Task:
    try:
        return TASKS[task_id]
    except KeyError as exc:
        raise KeyError(f"unknown task {task_id!r}; choose from {sorted(TASKS)}") from exc
