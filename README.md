# RASP-RL — simplified research restart

A deliberately small experiment: train a generator to write correct RASP programs, validate those programs by compiling and executing real transformers, then test whether reinforcement learning improves held-out performance. Scaling toward language models is conditional on evidence.

## Run the first real experiment

```bash
bash project/check.sh
JAX_PLATFORMS=cpu .venv/bin/python examples/compile_smoke.py results/reverse.json
JAX_PLATFORMS=cpu .venv/bin/python examples/causal_smoke.py results/causal.json
```

This installs the pinned dependencies, compiles Tracr's reverse program and checks actual transformer inference against independent reversal on multiple sequences. It prints actual parameter count, raw parameter bytes, timing and versions. Reverse is noncausal. The separate causal smoke compiles previous-token and fraction-so-far programs with causal attention, checks them against independent references, and verifies that future tokens cannot change earlier outputs. Observed results are recorded in `results/reverse.json` and `results/causal.json`; see `project/STATE.md` for the current evidence and remaining work. If the pins fail, fix them and record the tested versions rather than skipping compilation. The reverse example follows upstream Tracr's documented program: https://github.com/google-deepmind/tracr

## Validated program-generation pipeline (milestone 2, complete)

`src/rasp_rl/` contains a small JSON expression format mapped only to
whitelisted Tracr operations, five tasks with independent references and
held-out cases, and a real compile/execute evaluator. Generated Python is never
parsed or executed. See `docs/EXPRESSIONS.md` for the schema and limits.

Validate the whole pipeline offline with hand-written reference expressions
(this is not LLM generation and produces no generation metrics):

```bash
JAX_PLATFORMS=cpu .venv/bin/python examples/offline_pipeline.py results/offline_expression_checks.json
```

Preview generation prompts without credentials or network access:

```bash
PYTHONPATH=src .venv/bin/python -m rasp_rl.generate --out /tmp/prompts.jsonl --dry-run
```

Generate and evaluate candidates only after an owner-approved model/endpoint
is configured (`OPENAI_API_KEY`, `OPENAI_MODEL`, optional `OPENAI_BASE_URL`).
The autonomous development container now receives the same non-secret
`OPENAI_MODEL`/`OPENAI_BASE_URL` values that OpenCode already uses; the API key
is still passed by name only and the independent verification container stays
credential-free. Reasoning models can optionally use
`--reasoning-effort low`:

```bash
PYTHONPATH=src .venv/bin/python -m rasp_rl.generate \
  --out results/candidates.jsonl --samples 5 --max-tokens 2048 \
  --reasoning-effort low
PYTHONPATH=src .venv/bin/python -m rasp_rl.evaluate \
  --candidates results/candidates.jsonl --split held_out --k 5 \
  --source openai-compatible --out results/generation_metrics.json
```

The generation command exits without sending a request if `OPENAI_MODEL` is
missing. Token usage is recorded from the endpoint. Cost is recorded only when
the provider reports it or when `OPENAI_INPUT_COST_PER_1M` and
`OPENAI_OUTPUT_COST_PER_1M` are explicitly configured; no prices are invented.

Observed live result (`results/generation_metrics.json`, Venice
`amazon-ergo-1-0`, 5 samples per task, 35 held-out cases per task): 19/25
valid, 11/25 compilable, 11/25 passed, micro pass@1 0.44, macro pass@5 0.60,
84,588 tokens, and $0.145134 at the provider's published $1/$3 per-1M-token
prices. `reverse`, `previous_token`, and `histogram` had passing candidates;
`fraction_so_far` and `sort` had none. These are real LLM results, not
hand-written fixtures; see `project/STATE.md` for failures and limitations.

## Independent verifier and reward (milestone 3, complete)

`src/rasp_rl/verifier.py` scores real compiled transformers on deterministic
hidden randomized cases, held-out lengths, and held-out structural families.
Visible prompt cases are diagnostics only. Causal tasks also undergo prefix
consistency and future-perturbation checks, and reward includes resource
measurements. Generated candidates can run in a resource-limited subprocess
with a hard wall-clock timeout; see `docs/VERIFIER.md`.

Run the verifier experiment (hand-written references and negative controls,
not LLM generation):

```bash
JAX_PLATFORMS=cpu .venv/bin/python examples/verifier_experiment.py results/verifier_checks.json
```

Observed evidence: all five references achieved 1.0 hidden transformer accuracy;
visible-case specialists scored only 0.178 and 0.316 reward; deliberately
noncausal controls were rejected; and sandboxed reports matched in-process
reports for all five references. The generated candidates were also scored
through the sandboxed verifier with inference credentials stripped
(`results/generation_verifier_baseline.json`): mean reward was 0.599 on
`reverse`, 0.599 on `previous_token`, 0.9999 on `histogram`, and 0.0 on
`fraction_so_far`/`sort`, with no sandbox errors. This is the ordinary
prompting baseline at 5 samples per task, not RL evidence.

## Autonomous development

See `docs/AUTOMATION.md` for the generic workflow setup, provider spending limits, auto-merge policy and PR commands. Supply your dedicated `OPENAI_API_KEY`, `OPENAI_MODEL` and optional `OPENAI_BASE_URL` (required for non-OpenAI endpoints). No Tinker credentials are needed until a separate owner-approved training experiment.
