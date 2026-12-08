"""Offline tests for prompt/response handling.

The HTTP test uses a local stub server to check client plumbing.  It is not a
live LLM integration test and no external network request is made.
"""

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rasp_rl.generate import (  # noqa: E402
    ConfigurationError,
    OpenAICompatibleClient,
    build_prompt,
    config_from_env,
    extract_expression,
    main,
)
from rasp_rl.tasks import get_task  # noqa: E402


class _StubHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.server.received = json.loads(self.rfile.read(length))
        body = json.dumps({
            "choices": [{"message": {"content": '```json\n{"op":"tokens"}\n```'}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class ExtractionTests(unittest.TestCase):
    def test_extracts_bare_expression_from_fence(self):
        self.assertEqual(extract_expression('```json\n{"op":"tokens"}\n```'),
                         {"op": "tokens"})

    def test_extracts_wrapped_expression(self):
        text = 'Here is the program: {"task":"reverse","expression":{"op":"indices"}}'
        self.assertEqual(extract_expression(text), {"op": "indices"})

    def test_rejects_text_without_expression(self):
        with self.assertRaises(Exception):
            extract_expression("I cannot solve this.")

    def test_prompt_contains_examples_but_not_solution(self):
        task = get_task("reverse")
        _, user = build_prompt(task)
        self.assertIn("aggregate", task.solution_summary)
        self.assertNotIn(task.solution_summary, user)
        self.assertIn('"task_id": "reverse"', user)
        self.assertIn('"causal": false', user)


class ConfigurationTests(unittest.TestCase):
    def test_missing_environment_is_an_error(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ConfigurationError):
                config_from_env()

    def test_missing_model_is_an_error_even_with_key(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "x"}, clear=True):
            with self.assertRaises(ConfigurationError):
                config_from_env()

    def test_dry_run_needs_no_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "prompts.jsonl"
            with patch.dict(os.environ, {}, clear=True):
                rc = main(["--out", str(out), "--dry-run", "--task", "reverse"])
            self.assertEqual(rc, 0)
            record = json.loads(out.read_text().splitlines()[0])
            self.assertEqual(record["record_type"], "prompt_preview")
            self.assertEqual(record["task_id"], "reverse")
            self.assertIn("system", record)


class LocalStubClientTests(unittest.TestCase):
    def test_request_and_response_plumbing(self):
        server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            env = {
                "OPENAI_API_KEY": "test-key",
                "OPENAI_MODEL": "stub-model",
                "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
            }
            with patch.dict(os.environ, env, clear=True):
                client = OpenAICompatibleClient.from_env(timeout=5)
                response = client.generate("system", "user", 0.5, 64)
            self.assertEqual(server.received["model"], "stub-model")
            self.assertEqual(server.received["messages"][0]["content"], "system")
            self.assertFalse(server.received["stream"])
            self.assertEqual(extract_expression(response["content"]),
                             {"op": "tokens"})
            self.assertEqual(response["usage"]["total_tokens"], 18)
            self.assertIsNone(response["cost_usd"])
            self.assertIsNone(response["provider_cost"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_reasoning_effort_is_optional(self):
        server = HTTPServer(("127.0.0.1", 0), _StubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            env = {
                "OPENAI_API_KEY": "test-key",
                "OPENAI_MODEL": "stub-model",
                "OPENAI_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
            }
            with patch.dict(os.environ, env, clear=True):
                client = OpenAICompatibleClient.from_env(timeout=5)
                client.generate("system", "user", 0.5, 64)
                self.assertNotIn("reasoning_effort", server.received)
                client.generate("system", "user", 0.5, 64,
                                reasoning_effort="low")
                self.assertEqual(server.received["reasoning_effort"], "low")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
