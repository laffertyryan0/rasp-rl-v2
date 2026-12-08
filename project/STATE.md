# Current state

## Milestone 1: complete (observed 2026-12-08)

Real Tracr compilation and inference now run locally on CPU. The candidate pins in
`requirements.txt` worked without changes: Python 3.11.18, tracr 1.0.0 built from
upstream commit `9ce2b8c82b6ba10e62e86cf6f390e7536d4fd2cd`, jax/jaxlib 0.4.35,
dm-haiku 0.0.13, numpy 1.26.4 (plus chex 0.1.87, networkx 3.4.2, einops 0.8.0).

Commands run from the repository root:

```bash
bash project/check.sh
JAX_PLATFORMS=cpu .venv/bin/python examples/compile_smoke.py results/reverse.json
JAX_PLATFORMS=cpu .venv/bin/python examples/causal_smoke.py results/causal.json
python3 -m unittest discover -s automation/tests -v
```

Observed evidence:

- `results/reverse.json`: noncausal reverse compiled and matched the independent
  `x[::-1]` reference on all 43 cases (all sequences of lengths 1-3 over
  `{1,2,3}` plus four length-4/5 cases). Compile 1.04 s; 18,755 parameters;
  75,020 uncompressed parameter bytes; max_seq_len 5.
- `results/causal.json`, `previous_token`: `lib.shift_by(1, rasp.tokens)` compiled
  with `causal=True`; all 132 cases matched the independent reference at every
  defined position and all 129 prefix-consistency checks passed. Compile
  1.03 s; 624 parameters; 2,496 bytes. Tracr's `default=None` leaves the
  no-predecessor position as a residual/no-update, so that position is
  intentionally not asserted (observed decoded values are recorded).
- `results/causal.json`, `fraction_so_far`:
  `lib.make_frac_prevs(rasp.tokens == 1)` compiled with `causal=True`; all 132
  cases matched the independent cumulative-fraction reference at every position
  (float tolerance 1e-5 relative / 1e-6 absolute) and all 129
  prefix-consistency checks passed. Compile 0.52 s; 1,019 parameters;
  4,076 bytes.
- `bash project/check.sh` exits 0: real compile + 43 transformer checks, then
  the offline test. `python3 -m unittest discover -s automation/tests -v`:
  15 tests passed.

## Milestone 2: partial (observed 2026-12-08)

The validated expression format, five-task suite, generation client, and real
compile/execute evaluator are implemented. No LLM generation has occurred:
this session had `OPENAI_API_KEY` but no `OPENAI_MODEL` or `OPENAI_BASE_URL`,
and the task prohibited paid external work. No inference request was sent.

Implemented:

- `src/rasp_rl/expressions.py`: bounded JSON expressions (64 nodes, depth 12)
  mapped only to whitelisted Tracr operations. Unknown ops/fields, unsafe
  constants, bad types, and zero/expression divisors are rejected before Tracr
  construction. No `eval`, `exec`, Python parsing, or candidate callables.
- `src/rasp_rl/tasks.py`: `reverse`, `previous_token`, `fraction_so_far`,
  `histogram`, and `sort`, each with an independent reference, 16 visible
  prompt cases, and 35 held-out cases. Causal tasks also have prefix checks.
- `src/rasp_rl/evaluate.py`: real Tracr compilation and transformer inference,
  interpreter/transformer agreement, undefined-position handling, parameter
  counts/bytes, timing, duplicate-expression caching, invalid/uncompilable/
  execution-failure rates, and the unbiased pass@k estimator.
- `src/rasp_rl/generate.py`: prompt preview (`--dry-run`), strict response
  extraction, and an OpenAI-compatible client. Missing `OPENAI_MODEL` exits 2
  without creating an output file or sending a request. Token usage is recorded;
  cost is recorded only from provider-reported values or explicitly configured
  per-token prices. A local HTTP stub tests client plumbing only; it is not a
  live integration.
- `docs/EXPRESSIONS.md`, README commands, and CLI wrappers.

Commands run:

```bash
JAX_PLATFORMS=cpu .venv/bin/python examples/offline_pipeline.py results/offline_expression_checks.json
PYTHONPATH=src .venv/bin/python -m rasp_rl.generate --out /tmp/prompts.jsonl --dry-run
PYTHONPATH=src .venv/bin/python -m rasp_rl.evaluate \
  --candidates /tmp/opencode/handwritten_candidates.jsonl \
  --split held_out --k 5 --source hand_written_smoke \
  --out /tmp/opencode/handwritten_report.json
bash project/check.sh
python3 -m unittest discover -s automation/tests -v
```

Observed offline evidence (`results/offline_expression_checks.json`, candidate
source `hand_written_reference_expressions`, `llm_generation: false`): all five
hand-written reference expressions validated, compiled, and matched independent
references on all 51 visible+held-out cases per task.

| task | compile s | parameters | bytes | positions checked | prefix checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| reverse | 0.610 | 18,755 | 75,020 | 150 | n/a |
| previous_token | 0.566 | 1,781 | 7,124 | 99 | 48/48 |
| fraction_so_far | 0.991 | 1,019 | 4,076 | 150 | 48/48 |
| histogram | 0.656 | 1,053 | 4,212 | 150 | n/a |
| sort | 0.679 | 32,715 | 130,860 | 150 | n/a |

For `previous_token`, the 51 no-predecessor positions are intentionally
undefined and excluded; 99 defined positions are checked. A separate CLI smoke
with five duplicate hand-written candidates per task produced 25/25 valid,
compilable, passing held-out evaluations and verified the report path. Those
duplicates are harness fixtures, not generation evidence, and are not stored as
results. At that checkpoint `bash project/check.sh` exited 0 with 34 tests
passing (including interpreter coverage of every whitelisted operation).

No LLM pass@1/pass@k, invalid/uncompilable rate, token count, or cost exists.
The pass@k formula itself is unit-tested on synthetic counts only. Do not claim
any generated-program result.

## Milestone 3: partial (observed 2026-12-08)

The independent verifier/reward and resource-isolated execution path are
implemented and exercised with real Tracr compilation and inference. This is
not LLM generation and not a matched prompting/search baseline, so the
milestone remains open.

Implemented:

- `src/rasp_rl/verifier.py`: deterministic hidden randomized cases (48 per
  task), exhaustive length-4 plus seeded length-5 generalization cases (113),
  and constant/alternating/monotone/repeated-motif families (113). All visible
  prompt cases are excluded. Visible accuracy is diagnostic only.
- Causal verification with both prefix consistency and future-perturbation
  checks on 24 seeded probe sequences. Reward is macro hidden exact-match
  accuracy, gated to zero on causal violations, minus a small parameter-count
  tie-breaker. Invalid/uncompilable/execution-failing candidates receive zero.
- `src/rasp_rl/sandbox.py` and `verifier_worker.py`: fresh-subprocess
  verification with a parent-enforced wall-clock timeout and worker-applied
  CPU, address-space, and file-size rlimits. The worker applies limits before
  importing Tracr/JAX. This is resource isolation for generated JSON, not a
  security boundary against hostile native code.
- `examples/verifier_experiment.py`, `tests/test_verifier.py`, and
  `docs/VERIFIER.md`. `evaluate.py` now exposes reusable compile/evaluate
  stages while preserving the existing evaluator API.

Commands run:

```bash
JAX_PLATFORMS=cpu .venv/bin/python examples/verifier_experiment.py results/verifier_checks.json
bash project/check.sh
python3 -m unittest discover -s automation/tests -v
```

Observed evidence (`results/verifier_checks.json`, seed `20261208`,
`llm_generation: false`): all 29 checks passed. Each hand-written reference
compiled and achieved 1.0 transformer accuracy on all 274 hidden/length/family
cases per task:

| task | reward | parameters | compile s | hidden inference s |
| --- | ---: | ---: | ---: | ---: |
| reverse | 0.998124 | 18,755 | 0.712 | 4.619 |
| previous_token | 0.999822 | 1,781 | 0.697 | 2.675 |
| fraction_so_far | 0.999898 | 1,019 | 1.153 | 3.146 |
| histogram | 0.999895 | 1,053 | 0.738 | 2.208 |
| sort | 0.996729 | 32,715 | 0.734 | 4.721 |

Negative controls behaved as intended: reverse and previous-token
visible-case specialists both had visible accuracy 1.0 but rewards of only
0.178 and 0.316, with length-generalization accuracies 0.088 and 0.310.
Invalid and valid-but-uncompilable candidates received zero and were
distinguished. Deliberately future-dependent programs compiled with
`causal=False` received zero reward and failed causal gates
(`previous_token`: 0/87 future perturbations passed;
`fraction_so_far`: 13/87). Sandboxed reference reports matched in-process
validity, compilability, parameter counts, per-case-set accuracy, and reward
for all five tasks.

`bash project/check.sh` exits 0 with 42 tests passing; the automation suite
passes all 15 tests. The verifier tests include real compile/inference checks,
memorizer and noncausal negative controls, sandbox equivalence, a 1 ms timeout
check, and a 256 MiB address-space-limit check.

## Remaining work / limitations

- Milestone 2 completion needs an owner-configured `OPENAI_MODEL` (and
  `OPENAI_BASE_URL` for non-OpenAI providers) within the approved budget. Run
  `rasp_rl.generate` for 3-5 tasks, then `rasp_rl.evaluate` on held-out cases;
  record real pass@1/pass@5, invalid and uncompilable rates, total tokens, and
  cost. Cost remains unknown unless the provider reports it or explicit prices
  are configured. No live endpoint was available or called.
- Milestone 3's ordinary-prompting/search baseline at a matched sampling budget
  remains. Without an approved generation endpoint, no such baseline was run.
  The verifier experiment tests the reward/anti-memorization machinery; it does
  not establish LLM performance or RL improvement.
- Sandboxed execution is available through the Python API, but the
  `rasp_rl.verifier` CLI currently calls the in-process verifier. Callers must
  explicitly use `verify_expression_sandboxed` for untrusted generated
  candidates. The sandbox has no network namespace or syscall filter and no
  peak-memory measurement; resource evidence is timing/parameter measurements
  plus enforced limits.
- Milestones 4-6 remain untouched. No RL training, Tinker run,
  learned-generator evaluation, or language-model result is claimed.
- Scientific limitations: one vocabulary (`{1,2,3}`) and sequences up to length
  5; held-out families are hand-specified; the sort fixture uses Tracr's
  documented tie-breaker for this bounded domain. Causal prefix and
  future-perturbation checks are finite tests, not a formal proof over all
  inputs, and ordinary causal Tracr models pass by construction. Hand-written
  reference expressions show that the harness can represent and verify the
  tasks; they say nothing about an LLM's ability to generate them.
- The independent verification container was not available in this session; all
  results above are local CPU observations from the commands shown.
