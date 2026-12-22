#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Option checks of qwen3_plus.py build; they run before any model loads. Run: python3 tools/llm/test_qwen3_plus.py"""
import subprocess
import sys
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "qwen3_plus.py"


def build(*options):
    r = subprocess.run([sys.executable, str(TOOL), "build", "--model", "/nonexistent", *options],
                       capture_output=True, text=True)
    return r.returncode, r.stderr


class RotationOptions(unittest.TestCase):
    def test_rotation_with_an_imatrix_is_refused(self):
        for rotation in (["--rotate-down", "search"], ["--rotate", "fold"], ["--rotate", "search"],
                         ["--rotate", "fold", "--rotate-down", "search"]):
            code, err = build(*rotation, "--imatrix", "/nonexistent.gguf")
            self.assertEqual(code, 1, err)
            self.assertIn("with --imatrix", err)
            self.assertNotIn("Traceback", err)

    def test_down_rotation_with_a_searched_rotation_is_refused(self):
        code, err = build("--rotate", "search", "--rotate-down", "search")
        self.assertEqual(code, 1, err)
        self.assertIn("--rotate-down with --rotate search", err)


if __name__ == "__main__":
    unittest.main()
