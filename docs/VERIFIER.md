# Independent verifier and reward

## What it measures

`rasp_rl.verifier` scores candidate expressions without using the generator or
visible prompt examples as a reward signal. The candidate remains a bounded
JSON expression; it is validated and mapped to whitelisted Tracr operations.
No candidate Python, `eval`, or model self-assessment is used.

For every candidate the verifier compiles one real Tracr transformer and
reuses it for all case sets. The default seed is `20261208`.

| case set | cases per task | construction |
| --- | ---: | --- |
| `hidden_random` | 48 | Seeded sample over all lengths 1–5, excluding every visible prompt case. |
| `length_generalization` | 113 | All 81 length-4 sequences plus a seeded sample of 32 length-5 sequences; visible cases excluded. Prompt cases have lengths 1–3. |
| `family_generalization` | 113 | Constant, alternating, monotone, and repeated-motif sequences, excluding visible cases. |

Visible prompt cases are executed only as a diagnostic. They are not passed to
the reward function.

For causal tasks, the verifier also checks 24 seeded probe sequences:

- **Prefix consistency:** outputs on a strict prefix match the shared positions
  of the full sequence.
- **Future perturbation:** for every cut, all tokens after the cut are changed
  by a fixed-point-free vocabulary permutation. Outputs at or before the cut
  must remain unchanged. These are finite checks, not a formal proof over all
  inputs.

The normal compiler is causal by construction; a causal model passing these
checks is not surprising. The useful negative control is deliberately
compiling a future-dependent program with `causal=False`. The verifier rejects
those controls even when they are valid and compilable.

## Reward

For each hidden case set, exact-match accuracy is the fraction of sequences
whose complete transformer output matches the independent task reference at
every defined position. The reward is:

```
hidden_accuracy_macro = mean(accuracy on the three case sets)
causality_gate        = 1 if all causal checks pass (or task is noncausal), else 0
resource_penalty      = 0.01 * min(1, parameter_count / 100000)
reward                = max(0, hidden_accuracy_macro * causality_gate - resource_penalty)
```

Invalid, uncompilable, or execution-failing candidates receive zero. The three
case sets have equal weight (macro average), so a large case set cannot dominate
the score. The resource term is only a tie-breaker among correct programs. There
is no reward for merely producing code, compiling, or matching visible cases.
Resource measurements include compile time, inference time, parameter count,
and uncompressed parameter bytes.

## Running

Run the complete local experiment (five hand-written reference solutions and
20 negative controls; **not LLM generation**):

```bash
JAX_PLATFORMS=cpu .venv/bin/python examples/verifier_experiment.py \
  results/verifier_checks.json
```

Verify a candidate JSONL/JSON file with the CLI:

```bash
PYTHONPATH=src .venv/bin/python -m rasp_rl.verifier \
  --candidates results/candidates.jsonl \
  --out results/verifier_report.json
```

Use the resource-isolated Python API for generated candidates:

```python
from rasp_rl.sandbox import verify_expression_sandboxed
from rasp_rl.verifier import default_case_sets

case_sets = default_case_sets(task, seed=20261208)
report = verify_expression_sandboxed(
    task, candidate_expression, case_sets=case_sets,
    timeout=120, memory_mb=4096,
)
```

`verify_expression_sandboxed` launches a fresh subprocess. The worker applies
CPU, address-space, and file-size rlimits before importing Tracr/JAX; the parent
enforces a wall-clock timeout. Sandbox failures return a zero-reward report
instead of crashing the parent. This is process/resource isolation for generated
JSON, not a security boundary against hostile native code.

## Observed evidence

`results/verifier_checks.json` records real Tracr compilation and inference for
all 25 candidates, two deliberate noncausal controls, and five sandboxed
reference evaluations. All 29 acceptance checks passed. Hand-written reference
solutions achieved 1.0 transformer accuracy on every hidden case set:

| task | reward | parameters | compile s | hidden inference s |
| --- | ---: | ---: | ---: | ---: |
| reverse | 0.998124 | 18,755 | 0.712 | 4.619 |
| previous_token | 0.999822 | 1,781 | 0.697 | 2.675 |
| fraction_so_far | 0.999898 | 1,019 | 1.153 | 3.146 |
| histogram | 0.999895 | 1,053 | 0.738 | 2.208 |
| sort | 0.996729 | 32,715 | 0.734 | 4.721 |

The visible-case specialists are important negative controls:

| task | visible accuracy | hidden random | length generalization | family | reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| reverse specialist | 1.0 | 0.167 | 0.088 | 0.310 | 0.178 |
| previous-token specialist | 1.0 | 0.146 | 0.310 | 0.504 | 0.316 |

Thus memorizing every visible prompt case does not produce a high reward.
The two noncausal controls both received reward zero and failed causal gates
(`previous_token`: 0/87 future perturbations passed; `fraction_so_far`:
13/87). Sandbox reports matched in-process validity, compilability, parameter
counts, per-case-set accuracy, and reward exactly for all five references.

These results validate the verifier and its negative controls. They are not
LLM-generation results and do not satisfy the milestone requirement to baseline
ordinary prompting/search at a matched sampling budget.