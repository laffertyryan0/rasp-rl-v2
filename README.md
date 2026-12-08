# RASP-RL — simplified research restart

A deliberately small experiment: train a generator to write correct RASP programs, validate those programs by compiling and executing real transformers, then test whether reinforcement learning improves held-out performance. Scaling toward language models is conditional on evidence.

## Run the first real experiment

```bash
bash project/check.sh
JAX_PLATFORMS=cpu .venv/bin/python examples/compile_smoke.py results/reverse.json
```

This installs candidate pinned dependencies, compiles Tracr's reverse program and checks actual transformer inference against independent reversal on multiple sequences. It prints actual parameter count, raw parameter bytes, timing and versions. Reverse is noncausal; a causal example is the next step. No Tracr result is claimed yet. See `project/ROADMAP.md` for acceptance gates. If the pins fail, fix them and record the tested versions rather than skipping compilation. This example follows upstream Tracr's documented reverse program: https://github.com/google-deepmind/tracr

## Autonomous development

See `docs/AUTOMATION.md` for the generic workflow setup, provider spending limits, auto-merge policy and PR commands. Supply your dedicated `OPENAI_API_KEY`, `OPENAI_MODEL` and optional `OPENAI_BASE_URL` (required for non-OpenAI endpoints). No Tinker credentials are needed until a separate owner-approved training experiment.
