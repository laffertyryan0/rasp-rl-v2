"""Generate candidate RASP expressions through an OpenAI-compatible endpoint.

The endpoint is optional and must be configured by the owner with
``OPENAI_API_KEY``, ``OPENAI_MODEL`` and, for non-OpenAI providers,
``OPENAI_BASE_URL``.  No request is made when configuration is missing.  A
local ``--dry-run`` writes prompt previews without network access.

Responses are treated as untrusted data: only the bounded JSON expression
format in :mod:`rasp_rl.expressions` is accepted.  Generated text is never
executed as Python.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from .expressions import ExpressionError, validate_expression
from .tasks import TASKS, get_task

SYSTEM_PROMPT = """You write RASP programs for Tracr as strict JSON expressions.
Return exactly one JSON object and no explanation or markdown.

Allowed expressions:
- {"op":"tokens"}, {"op":"indices"}, {"op":"length"}
- {"op":"const","value":scalar}
- {"op":"select","keys":sequence,"queries":sequence,"comparison":"=="|"!="|"<"|"<="|">"|">="|"TRUE"|"FALSE"}
- {"op":"aggregate","selector":selector,"value":sequence} with optional "default": scalar or null
- {"op":"selector_width","selector":selector}
- {"op":"numerical","value":sequence}
- {"op":"compare","left":sequence,"right":sequence-or-scalar,"comparison":"=="|"!="|"<"|"<="|">"|">="}
- {"op":"add"|"sub"|"mul","left":sequence,"right":sequence-or-scalar}
- {"op":"div","left":sequence,"right":nonzero-numeric-scalar}
- {"op":"selector_and"|"selector_or","left":selector,"right":selector}
- {"op":"selector_not","value":selector}

"select" returns a selector. "aggregate" averages the selected values and
returns a sequence. "selector_width" counts selected keys. "numerical" marks a
boolean sequence as numeric. Expressions are limited to 64 nodes and depth 12.
Use only the operations above. Do not output Python code.
"""


class ConfigurationError(RuntimeError):
    """Raised when no owner-configured inference endpoint is available."""


class GenerationError(RuntimeError):
    """Raised when an endpoint response cannot be used."""


def build_prompt(task) -> tuple[str, str]:
    examples = []
    for case in task.visible_cases:
        examples.append({
            "input": list(case),
            "output": task.reference(case),
        })
    user = {
        "task_id": task.task_id,
        "description": task.description,
        "causal": task.causal,
        "vocab": list(task.vocab),
        "max_seq_len": task.max_seq_len,
        "examples": examples,
        "output_format": "Return only the JSON expression object.",
    }
    return SYSTEM_PROMPT, json.dumps(user, indent=2)


def extract_expression(text: str):
    """Extract the first plausible expression object from model text."""
    if not isinstance(text, str):
        raise GenerationError("response content is not text")
    decoder = json.JSONDecoder()
    objects = []
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            objects.append(value)
    for value in objects:
        if isinstance(value.get("expression"), dict):
            return value["expression"]
    for value in objects:
        if "op" in value:
            return value
    raise GenerationError("no JSON expression object found in response")


def _validate_base_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    if parts.scheme not in ("https", "http"):
        raise ConfigurationError("OPENAI_BASE_URL must use https (or http for localhost)")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ConfigurationError("OPENAI_BASE_URL must not contain credentials, query, or fragment")
    if parts.scheme == "http" and parts.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ConfigurationError("plain HTTP is only allowed for a localhost endpoint")
    return base_url.rstrip("/")


def _optional_price(env, name):
    raw = env.get(name)
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number") from exc
    if value < 0:
        raise ConfigurationError(f"{name} must be nonnegative")
    return value


def config_from_env(env=None) -> dict:
    env = os.environ if env is None else env
    api_key = env.get("OPENAI_API_KEY")
    model = env.get("OPENAI_MODEL")
    missing = [name for name, value in (("OPENAI_API_KEY", api_key),
                                        ("OPENAI_MODEL", model)) if not value]
    if missing:
        raise ConfigurationError(
            "missing " + ", ".join(missing)
            + "; no inference request was sent. Configure an owner-approved "
              "model/endpoint or use --dry-run for prompts."
        )
    base_url = _validate_base_url(env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
    return {
        "api_key": api_key,
        "model": model,
        "base_url": base_url,
        "input_cost_per_1m": _optional_price(env, "OPENAI_INPUT_COST_PER_1M"),
        "output_cost_per_1m": _optional_price(env, "OPENAI_OUTPUT_COST_PER_1M"),
    }


class OpenAICompatibleClient:
    def __init__(self, api_key: str, model: str, base_url: str, timeout: float = 120.0,
                 input_cost_per_1m=None, output_cost_per_1m=None):
        self.api_key = api_key
        self.model = model
        self.base_url = _validate_base_url(base_url)
        self.timeout = timeout
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m

    @classmethod
    def from_env(cls, env=None, timeout: float = 120.0):
        config = config_from_env(env)
        return cls(
            api_key=config["api_key"],
            model=config["model"],
            base_url=config["base_url"],
            timeout=timeout,
            input_cost_per_1m=config["input_cost_per_1m"],
            output_cost_per_1m=config["output_cost_per_1m"],
        )

    def generate(self, system: str, user: str, temperature: float,
                 max_tokens: int, reasoning_effort: str | None = None) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        # Optional OpenAI-compatible extension used by reasoning models.
        # Omitted by default so other providers keep their existing behavior.
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:500]
            raise GenerationError(f"HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise GenerationError(f"connection failure: {exc.reason}") from exc
        latency = time.perf_counter() - start
        try:
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise GenerationError(f"malformed endpoint response: {raw[:500]!r}") from exc
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        if not isinstance(content, str):
            raise GenerationError("endpoint response content is not text")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        clean_usage = {
            key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance(usage.get(key), (int, float))
        }
        provider_cost = None
        for source in (usage, data):
            for key in ("cost", "total_cost"):
                if isinstance(source, dict) and isinstance(source.get(key), (int, float)):
                    provider_cost = source[key]
                    break
            if provider_cost is not None:
                break
        cost_usd = None
        if self.input_cost_per_1m is not None and self.output_cost_per_1m is not None:
            prompt_tokens = clean_usage.get("prompt_tokens")
            completion_tokens = clean_usage.get("completion_tokens")
            if isinstance(prompt_tokens, (int, float)) and isinstance(
                    completion_tokens, (int, float)):
                cost_usd = (
                    prompt_tokens * self.input_cost_per_1m
                    + completion_tokens * self.output_cost_per_1m
                ) / 1_000_000
        return {
            "content": content,
            "usage": clean_usage,
            "provider_cost": provider_cost,
            "cost_usd": cost_usd,
            "latency_seconds": latency,
        }


def _existing_keys(path: Path):
    keys = set()
    if not path.exists():
        return keys
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            keys.add((record.get("task_id"), record.get("sample_index")))
        except json.JSONDecodeError:
            continue
    return keys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path,
                        help="JSONL output path (candidate records or prompt previews)")
    parser.add_argument("--task", action="append", choices=sorted(TASKS),
                        help="task to generate (repeatable; default: all five)")
    parser.add_argument("--samples", type=int, default=5,
                        help="samples per task (default: 5)")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--reasoning-effort", default=None,
                        help="optional provider reasoning effort (e.g. low/medium/high)")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--resume", action="store_true",
                        help="append to --out and skip existing task/sample indices")
    parser.add_argument("--dry-run", action="store_true",
                        help="write prompt previews only; no credentials or network")
    args = parser.parse_args(argv)

    if args.samples < 1:
        parser.error("--samples must be at least 1")
    task_ids = args.task or sorted(TASKS)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        with args.out.open("w") as handle:
            for task_id in task_ids:
                task = get_task(task_id)
                system, user = build_prompt(task)
                handle.write(json.dumps({
                    "record_type": "prompt_preview",
                    "task_id": task_id,
                    "system": system,
                    "user": user,
                }) + "\n")
        print(json.dumps({"dry_run": True, "tasks": task_ids, "out": str(args.out)}))
        return 0

    try:
        client = OpenAICompatibleClient.from_env(timeout=args.timeout)
    except ConfigurationError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    done = _existing_keys(args.out) if args.resume else set()
    mode = "a" if args.resume else "w"
    written = 0
    failures = 0
    with args.out.open(mode) as handle:
        for task_id in task_ids:
            task = get_task(task_id)
            system, user = build_prompt(task)
            for sample_index in range(args.samples):
                if (task_id, sample_index) in done:
                    continue
                record = {
                    "record_type": "candidate",
                    "task_id": task_id,
                    "sample_index": sample_index,
                    "source": "openai-compatible",
                    "model": client.model,
                    "base_url": client.base_url,
                    "reasoning_effort": args.reasoning_effort,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "expression": None,
                    "raw_response": None,
                    "parse_error": None,
                    "validation_error": None,
                    "usage": {},
                    "cost_usd": None,
                    "provider_cost": None,
                    "latency_seconds": None,
                }
                try:
                    response = client.generate(
                        system, user, args.temperature, args.max_tokens,
                        reasoning_effort=args.reasoning_effort,
                    )
                    record.update({
                        "raw_response": response["content"][:20000],
                        "usage": response["usage"],
                        "cost_usd": response["cost_usd"],
                        "provider_cost": response["provider_cost"],
                        "latency_seconds": response["latency_seconds"],
                    })
                    expression = extract_expression(response["content"])
                    record["expression"] = expression
                    try:
                        validate_expression(expression)
                    except ExpressionError as exc:
                        record["validation_error"] = str(exc)
                except GenerationError as exc:
                    record["parse_error"] = str(exc)
                    failures += 1
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                written += 1
    print(json.dumps({
        "out": str(args.out),
        "tasks": task_ids,
        "samples_per_task": args.samples,
        "records_written": written,
        "request_or_parse_failures": failures,
        "model": client.model,
        "base_url": client.base_url,
        "note": "Generation only; run rasp_rl.evaluate for compile/execute metrics.",
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
