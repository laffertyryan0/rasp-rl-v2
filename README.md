# RASP-RL — simplified research restart

A deliberately small experiment: train a generator to write correct RASP programs, validate those programs by compiling and executing real transformers, then test whether reinforcement learning improves held-out performance. Scaling toward language models is conditional on evidence.

## Run the first real experiment

```bash
bash project/check.sh
JAX_PLATFORMS=cpu .venv/bin/python examples/compile_smoke.py results/reverse.json
JAX_PLATFORMS=cpu .venv/bin/python examples/causal_smoke.py results/causal.json
```

This installs the pinned dependencies, compiles Tracr's reverse program and checks actual transformer inference against independent reversal on multiple sequences. It prints actual parameter count, raw parameter bytes, timing and versions. Reverse is noncausal. The separate causal smoke compiles previous-token and fraction-so-far programs with causal attention, checks them against independent references, and verifies that future tokens cannot change earlier outputs. Observed results are recorded in `results/reverse.json` and `results/causal.json`; see `project/STATE.md` for the current evidence and remaining work. If the pins fail, fix them and record the tested versions rather than skipping compilation. The reverse example follows upstream Tracr's documented program: https://github.com/google-deepmind/tracr

## Validated program-generation pipeline (milestone 2, partial)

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
is configured (`OPENAI_API_KEY`, `OPENAI_MODEL`, optional `OPENAI_BASE_URL`):

```bash
PYTHONPATH=src .venv/bin/python -m rasp_rl.generate \
  --out results/candidates.jsonl --samples 5
PYTHONPATH=src .venv/bin/python -m rasp_rl.evaluate \
  --candidates results/candidates.jsonl --split held_out --k 5 \
  --source openai-compatible --out results/generation_metrics.json
```

The generation command exits without sending a request if `OPENAI_MODEL` is
missing. Token usage is recorded from the endpoint. Cost is recorded only when
the provider reports it or when `OPENAI_INPUT_COST_PER_1M` and
`OPENAI_OUTPUT_COST_PER_1M` are explicitly configured; no prices are invented.

## Autonomous development

See `docs/AUTOMATION.md` for the generic workflow setup, provider spending limits, auto-merge policy and PR commands. Supply your dedicated `OPENAI_API_KEY`, `OPENAI_MODEL` and optional `OPENAI_BASE_URL` (required for non-OpenAI endpoints). No Tinker credentials are needed until a separate owner-approved training experiment.
