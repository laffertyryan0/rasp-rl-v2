#!/usr/bin/env bash
set -euo pipefail
# A real compilation is the acceptance gate, not an optional/mock test.
# Reuse this environment within a single run. Fresh verification has no credentials.
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
.venv/bin/python -m pip install -r requirements.txt
JAX_PLATFORMS=cpu .venv/bin/python examples/compile_smoke.py
.venv/bin/python -m unittest discover -s tests -v
