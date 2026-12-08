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
  the offline tests. Final verification after the generation increment:
  `bash project/check.sh` ran 43 tests successfully and
  `python3 -m unittest discover -s automation/tests -v` ran 17 tests
  successfully.

## Milestone 2: complete (observed 2026-12-08)

Live LLM generation now runs through the already configured OpenAI-compatible
provider. The missing-variable root cause was in `automation/agent.py`: it
wrote `modelID` and `baseURL` into the read-only OpenCode config at
`/etc/opencode/opencode.json` but started the development container with only
`-e OPENAI_API_KEY`. OpenCode read the file, while the shell had neither
`OPENAI_MODEL` nor `OPENAI_BASE_URL`. `run_agent` now passes the same non-secret
model/base URL into the development shell (base URL defaulting exactly as the
OpenCode config does). The API key is still passed by name only, no new
credential or mandatory variable was introduced, and the independent
verification container remains credential-free.

Experiment configuration:

- Provider/model: Venice `https://api.venice.ai/api/v1`, `amazon-ergo-1-0`.
  Pricing was read from the provider's `GET /models` metadata:
  $1/1M input tokens and $3/1M output tokens. No new paid service.
- 5 tasks x 5 samples = 25 live requests; temperature 0.8, `max_tokens=2048`,
  `reasoning_effort=low`. No generation seed parameter was used.
- 35 held-out cases per task. Candidates are bounded JSON expressions only;
  no generated Python is parsed or executed.
- Pre-run estimate (`results/generation_estimate.json`): $0.1808 initial
  worst case, revised to $0.2086 after measuring a 2,144-token prompt. The
  estimate was written before the 25-request run.

Commands run (the existing `OPENAI_API_KEY` was already in the environment;
model/base URL are the values from the mounted OpenCode config):

```bash
export OPENAI_MODEL=amazon-ergo-1-0
export OPENAI_BASE_URL=https://api.venice.ai/api/v1
export OPENAI_INPUT_COST_PER_1M=1 OPENAI_OUTPUT_COST_PER_1M=3
PYTHONPATH=src .venv/bin/python -m rasp_rl.generate \
  --out results/candidates.jsonl --samples 5 --max-tokens 2048 \
  --reasoning-effort low
JAX_PLATFORMS=cpu PYTHONPATH=src .venv/bin/python -m rasp_rl.evaluate \
  --candidates results/candidates.jsonl --split held_out --k 5 \
  --source openai-compatible --out results/generation_metrics.json
```

Observed generation/evaluation (`results/generation_metrics.json`):

| task | valid | compilable | passed | pass@1 | pass@5 | unique expressions | tokens | cost USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reverse | 5/5 | 3/5 | 3/5 | 0.60 | 1.00 | 5 | 17,221 | 0.030223 |
| previous_token | 5/5 | 3/5 | 3/5 | 0.60 | 1.00 | 2 | 15,936 | 0.026238 |
| fraction_so_far | 4/5 | 0/5 | 0/5 | 0.00 | 0.00 | 2 | 18,364 | 0.032422 |
| histogram | 5/5 | 5/5 | 5/5 | 1.00 | 1.00 | 1 | 12,067 | 0.014771 |
| sort | 0/5 | 0/5 | 0/5 | 0.00 | 0.00 | 1 | 21,000 | 0.041480 |
| **aggregate** | **19/25** | **11/25** | **11/25** | **0.44 micro / 0.44 macro** | **0.60 macro** | 11 | **84,588** | **0.145134** |

- Invalid: 6/25 (24%); valid-but-uncompilable: 8/25 (32%); execution failures
  among compiled candidates: 0. All six invalid records were empty responses
  that hit the token cap (five `sort`, one `fraction_so_far`), not Python or
  schema execution.
- Token use: 54,315 prompt + 30,273 completion = 84,588. Cost is computed from
  the configured published prices; provider-reported cost was absent (null).
- All three compilable `previous_token` candidates passed all 35 held-out cases
  and all 35 prefix checks each (105/105 for compilable candidates). The
  verifier baseline also passed future-perturbation checks for those three.
- Failure analysis: `fraction_so_far` produced four valid expressions that
  Tracr rejected for aggregate output-encoding constraints; `reverse` and
  `previous_token` each had two valid-but-uncompilable candidates (`Full`
  translation and categorical aggregate default respectively). All five
  `sort` responses were empty at the cap. One separate `sort` diagnostic retry
  with `max_tokens=4096` was also empty and is excluded from the metrics.
- Including the two initial probes and the `sort` diagnostic retry, total
  experiment spend was approximately $0.174938 at the same published prices.
  No API key appears in candidates, reports, or notes.

## Milestone 3: complete (observed 2026-12-08)

The independent verifier/reward and resource-isolated execution path were
implemented earlier. The missing ordinary-prompting baseline has now been run
on the 25 live generated candidates, so the milestone's evidence gate is met.

Verifier evidence (`results/verifier_checks.json`, seed `20261208`,
hand-written references and negative controls): all 29 checks passed. Each
reference compiled and achieved 1.0 transformer accuracy on all 274
hidden/length/family cases per task. Reverse and previous-token visible-case
specialists had visible accuracy 1.0 but rewards of only 0.178 and 0.316.
Deliberately future-dependent programs received zero reward. Sandboxed and
in-process reports matched for all five references.

Generated-candidate baseline (`results/generation_verifier_baseline.json`):
the same 25 candidates were scored with `verify_records_sandboxed` and seed
`20261208`, with `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL`, and price
variables removed from the environment. No sandbox errors occurred.

| task | mean verifier reward | candidates with reward >= 0.99 |
| --- | ---: | ---: |
| reverse | 0.598911 | 3/5 |
| previous_token | 0.599893 | 3/5 |
| fraction_so_far | 0.000000 | 0/5 |
| histogram | 0.999895 | 5/5 |
| sort | 0.000000 | 0/5 |

This is an ordinary prompting baseline at 5 samples per task, not RL evidence.
Reward remains macro hidden exact-match accuracy gated on causal checks, minus
the small parameter-count tie-breaker; visible cases are diagnostic only.

## Remaining work / limitations

- Milestone 4 (Tinker RL) is not started. It requires verifying current
  Inkling 2 Mini availability/pricing and the Tinker SDK API, then a bounded
  run proposal with all expected costs. Owner authorization and separate
  training credentials are required; no paid training, Tinker call, or
  checkpoint is claimed. The generated-candidate baseline above is the
  comparison point for a future matched-budget RL run.
- Scientific limitations: one provider/model, 25 samples at one temperature
  and low reasoning effort, one vocabulary (`{1,2,3}`), lengths at most five,
  and hand-specified families. `fraction_so_far` and `sort` had zero passing
  candidates; the `sort` retry does not change the primary metrics. Results
  say nothing about other models, RL improvement, or language modeling.
- Cost is computed from published per-token prices because the generation
  responses did not include a usable provider-reported cost. Cached-input
  discounts, if any, are not credited, so the configured cost is conservative.
- Causal prefix and future-perturbation checks are finite tests, not a formal
  proof over all inputs; ordinary causal Tracr models pass by construction.
- The verifier CLI remains in-process. The baseline deliberately used the
  sandboxed Python API with credentials stripped; callers must keep using
  `verify_expression_sandboxed`/`verify_records_sandboxed` for untrusted
  candidates. The sandbox provides resource/process isolation, not a network
  namespace, syscall filter, hostile-native-code boundary, or peak-memory
  measurement.
- The independent verification container was not available in this session;
  all results above are local CPU observations from the commands shown. CI
  verification remains the independent gate.
- Milestones 5-6 remain untouched.