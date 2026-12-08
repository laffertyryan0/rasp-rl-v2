# RASP-RL — simplified research restart

A deliberately small experiment: train a generator to write correct RASP programs, validate those programs by compiling and executing real transformers, then test whether reinforcement learning improves held-out performance. Scaling toward language models is conditional on evidence.

## Run the first real experiment

```bash
bash project/check.sh
JAX_PLATFORMS=cpu .venv/bin/python examples/compile_smoke.py results/reverse.json
JAX_PLATFORMS=cpu .venv/bin/python examples/causal_smoke.py results/causal.json
```

This installs the pinned dependencies, compiles Tracr's reverse program and checks actual transformer inference against independent reversal on multiple sequences. It prints actual parameter count, raw parameter bytes, timing and versions. Reverse is noncausal. The separate causal smoke compiles previous-token and fraction-so-far programs with causal attention, checks them against independent references, and verifies that future tokens cannot change earlier outputs. Observed results are recorded in `results/reverse.json` and `results/causal.json`; see `project/STATE.md` for the current evidence and remaining work. If the pins fail, fix them and record the tested versions rather than skipping compilation. The reverse example follows upstream Tracr's documented program: https://github.com/google-deepmind/tracr

## Autonomous development

See `docs/AUTOMATION.md` for the generic workflow setup, provider spending limits, auto-merge policy and PR commands. Supply your dedicated `OPENAI_API_KEY`, `OPENAI_MODEL` and optional `OPENAI_BASE_URL` (required for non-OpenAI endpoints). No Tinker credentials are needed until a separate owner-approved training experiment.
