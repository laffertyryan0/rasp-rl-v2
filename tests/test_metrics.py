"""Tests for metric definitions, using synthetic counts only."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rasp_rl.metrics import pass_at_k  # noqa: E402


class PassAtKTests(unittest.TestCase):
    def test_pass_at_1_is_fraction_correct(self):
        self.assertAlmostEqual(pass_at_k(5, 1, 1), 0.2)
        self.assertAlmostEqual(pass_at_k(10, 5, 1), 0.5)

    def test_pass_at_k_known_value(self):
        # 1 - C(5,2)/C(10,2) = 1 - 10/45.
        self.assertAlmostEqual(pass_at_k(10, 5, 2), 1 - 10 / 45)

    def test_pass_at_k_certain_when_too_few_failures(self):
        self.assertEqual(pass_at_k(5, 1, 5), 1.0)

    def test_zero_correct(self):
        self.assertEqual(pass_at_k(5, 0, 1), 0.0)
        self.assertEqual(pass_at_k(5, 0, 5), 0.0)

    def test_undefined_returns_none(self):
        self.assertIsNone(pass_at_k(0, 0, 1))
        self.assertIsNone(pass_at_k(3, 1, 5))


if __name__ == "__main__":
    unittest.main()
