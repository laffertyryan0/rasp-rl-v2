# Validated RASP expression format

## Purpose and threat model

LLM output is untrusted. The generator must return a JSON object, not Python
source. `rasp_rl.expressions` validates that object and maps it to a small
whitelist of upstream Tracr constructors. There is no `eval`, no `exec`, no
Python AST parsing, no import of candidate-provided names, and no arbitrary
callable accepted from a candidate.

The format is intentionally small. It is not a replacement RASP language or
compiler. If an experiment shows that a needed Tracr operation is missing, add
one explicit validated operation with tests rather than accepting code.

## Limits

- At most 64 nodes and depth 12.
- Scalars are booleans, finite numbers with magnitude at most 1,000,000, or
  strings of at most 32 characters. Lists and arbitrary objects are rejected.
- Unknown operations and unknown fields are rejected.
- Division accepts only a nonzero numeric scalar divisor.
- Inputs are fixed task cases with `max_seq_len <= 5`; candidates do not choose
  evaluation inputs.
- Compilation and inference currently run in-process. Node/depth limits and
  the small task domain bound the search space, but there is not yet a hard
  wall-clock or memory sandbox. Add one before large-scale untrusted runs.

## Operations

| Operation | Result | Meaning |
| --- | --- | --- |
| `tokens`, `indices`, `length` | sequence | Tracr leaves; `length` uses `lib.make_length()` |
| `const` | sequence | `rasp.Full(value)` |
| `select` | selector | `rasp.Select(keys, queries, Comparison)` |
| `aggregate` | sequence | `rasp.Aggregate(selector, value, default)` |
| `selector_width` | sequence | `rasp.SelectorWidth(selector)` |
| `numerical` | sequence | `rasp.numerical(value)` |
| `compare` | sequence | Whitelisted elementwise comparison |
| `add`, `sub`, `mul`, `div` | sequence | Whitelisted elementwise arithmetic |
| `selector_and`, `selector_or`, `selector_not` | selector | Selector boolean logic |

`select` comparisons are `==`, `!=`, `<`, `<=`, `>`, `>=`, `TRUE`, `FALSE`.
`compare` accepts the six non-constant comparisons. Sequence operands must be
sequence expressions. Arithmetic/comparison right operands may be a sequence
expression or a bounded scalar, except `div`, which requires a nonzero numeric
scalar.

## Example

Reverse a sequence using only primitives:

```json
{
  "op": "aggregate",
  "selector": {
    "op": "select",
    "keys": {"op": "indices"},
    "queries": {
      "op": "sub",
      "left": {
        "op": "sub",
        "left": {"op": "length"},
        "right": {"op": "indices"}
      },
      "right": 1
    },
    "comparison": "=="
  },
  "value": {"op": "tokens"}
}
```

## Tasks and evidence

The five task definitions in `rasp_rl.tasks` are `reverse`, `previous_token`,
`fraction_so_far`, `histogram`, and `sort`. Each has an independent Python
reference, visible prompt examples, and held-out cases. Causal tasks also
require prefix consistency: a proper prefix must produce the same outputs as
the shared positions of the full sequence. This is necessary evidence against
future-token access, not a formal proof over all inputs.

`examples/offline_pipeline.py` compiles hand-written reference expressions for
all five tasks and checks actual transformer outputs. Those fixtures validate
the harness; they are not LLM-generated candidates and must not be reported as
pass@k evidence.
