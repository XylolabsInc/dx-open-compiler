# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Regression tests for tools/cnn/gptq_cnn.py."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "cnn" / "gptq_cnn.py"


def _save_model(nodes, inits, in_shape, path: Path) -> None:
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, in_shape)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, None)
    graph = helper.make_graph(nodes, "g", [x], [y], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    model = onnx.shape_inference.infer_shapes(model)
    out_vi = [v for v in model.graph.value_info if v.name == "y"]
    if out_vi:
        model.graph.output[0].CopyFrom(out_vi[0])
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, str(path))


def _run_gptq(model_path: Path, calib_path: Path, out_path: Path, n_img: int, *extra: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(model_path), str(calib_path), str(out_path), str(n_img), *extra],
        capture_output=True,
        text=True,
        check=False,
    )


class TestGptqCnn(unittest.TestCase):
    def test_depthwise_kernels_other_than_3x3(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)

            # (a) 5x5 depthwise Conv must not crash with a (9, 9) vs (25, 25) Hessian broadcast error.
            rng = np.random.default_rng(0)
            w5 = rng.standard_normal((2, 1, 5, 5)).astype(np.float32)
            b5 = np.zeros(2, dtype=np.float32)
            nodes5 = [
                helper.make_node("Relu", ["x"], ["h"], name="relu0"),
                helper.make_node(
                    "Conv",
                    ["h", "w5", "b5"],
                    ["y"],
                    name="dw5",
                    kernel_shape=[5, 5],
                    strides=[1, 1],
                    pads=[2, 2, 2, 2],
                    group=2,
                ),
            ]
            inits5 = [numpy_helper.from_array(w5, "w5"), numpy_helper.from_array(b5, "b5")]
            m5 = d / "dw5.onnx"
            c5 = d / "cal5.npy"
            o5 = d / "out5.onnx"
            _save_model(nodes5, inits5, [1, 2, 7, 7], m5)
            np.save(c5, rng.uniform(0.1, 1.0, (2, 2, 7, 7)).astype(np.float32))
            res5 = _run_gptq(m5, c5, o5, 2)
            self.assertEqual(res5.returncode, 0, f"5x5 depthwise Conv failed:\n{res5.stderr}")
            self.assertTrue(o5.exists())

            # (b) 3x3 depthwise Conv without a `pads` attribute defaults to [0, 0, 0, 0] per ONNX spec,
            # so on an all-ones 3x3 input every tap has mean 1.0 (not 4/9 from hardcoded pads=[1,1,1,1]).
            w3 = np.zeros((2, 1, 3, 3), dtype=np.float32)
            w3[:, 0, 1, 1] = 127.0
            w3[:, 0, 2, 2] = 0.4
            b3 = np.zeros(2, dtype=np.float32)
            nodes3 = [
                helper.make_node("Relu", ["x"], ["h"], name="relu0"),
                helper.make_node(
                    "Conv",
                    ["h", "w3", "b3"],
                    ["y"],
                    name="dw3_nopad",
                    kernel_shape=[3, 3],
                    strides=[1, 1],
                    group=2,
                ),
            ]
            inits3 = [numpy_helper.from_array(w3, "w3"), numpy_helper.from_array(b3, "b3")]
            m3 = d / "dw3.onnx"
            c3 = d / "cal3.npy"
            o3 = d / "out3.onnx"
            _save_model(nodes3, inits3, [1, 2, 3, 3], m3)
            np.save(c3, np.ones((2, 2, 3, 3), dtype=np.float32))
            res3 = _run_gptq(m3, c3, o3, 2, "--bc")
            self.assertEqual(res3.returncode, 0, f"unpadded 3x3 depthwise Conv failed:\n{res3.stderr}")
            out_model = onnx.load(str(o3))
            out_inits = {i.name: numpy_helper.to_array(i) for i in out_model.graph.initializer}
            self.assertAlmostEqual(float(out_inits["b3"][0]), 0.4, places=3)
            self.assertAlmostEqual(float(out_inits["b3"][1]), 0.4, places=3)


if __name__ == "__main__":
    unittest.main()
