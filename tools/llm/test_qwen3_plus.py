#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Option checks of qwen3_plus.py; no model loads. Run: python3 tools/llm/test_qwen3_plus.py"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "qwen3_plus.py"
sys.path.insert(0, str(TOOL.parent))
import qwen3_plus  # noqa: E402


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


class BitsMap(unittest.TestCase):
    def read(self, js):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "quant.json"
            p.write_text(json.dumps(js))
            return qwen3_plus.bits_map(str(p), 1)

    def test_quant_json_of_a_down_rotation_pack_is_a_bits_map(self):
        bits = {"l00_qkv": 6, "l00_mlp_out": 5, "head": 4, "rot2048_b0512": 2}
        out = self.read({"version": 3, "bits": bits, "down_rotation": {"graph_widths": {"rot2048_b0512": 2048}}})
        self.assertEqual(out, {"l00_qkv": 6, "l00_o": 8, "l00_mlp_in": 8, "l00_mlp_out": 5, "head": 4})

    def test_other_unknown_groups_are_refused(self):
        with self.assertRaises(SystemExit):
            self.read({"version": 1, "bits": {"rot2048_b0512": 2}})


if __name__ == "__main__":
    unittest.main()
