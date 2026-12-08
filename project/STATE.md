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

## Remaining work / limitations

- Milestone 2 (LLM program generation) has not been started. This run had no
  `OPENAI_MODEL` or `OPENAI_BASE_URL` configured and the task prohibited paid
  external work, so no inference-endpoint calls were made and no generation
  metrics (pass@k, invalid/uncompilable rates, tokens/cost) exist. Do not claim
  any LLM generation results. The next increment needs an owner-configured
  model/endpoint within the approved budget, a small validated expression
  format mapped to Tracr operations, and 3-5 tasks with held-out cases.
- Milestones 3-6 remain untouched. No verifier, RL training, Tinker run,
  learned-generator evaluation, or language-model result is claimed.
- Scientific limitations: the causal checks use one vocabulary ({1,2,3}) and
  sequences up to length 5; prefix consistency is necessary evidence against
  future-token access but is not a formal proof about all inputs. Tracr's
  `default=None` semantics leave the first previous-token output undefined by
  design, so that position is excluded rather than counted as a pass.
- The independent verification container was not available in this session;
  all results above are local CPU observations from the commands shown.