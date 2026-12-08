"""Small offline sanity check; the real integration is mandatory in project/check.sh."""
import ast
from pathlib import Path
import unittest

class EntryPointTest(unittest.TestCase):
    def test_smoke_script_is_valid_python(self):
        ast.parse((Path(__file__).resolve().parents[1]/'examples/compile_smoke.py').read_text())
