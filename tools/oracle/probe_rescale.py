# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Which per-token rescaling patterns does DX-COM place on the NPU? (black-box probe)

Each case is a small graph around 1x1 convolutions on a [1, C, 1, T] tensor (T tokens on the
width axis). The script compiles every case with DX-COM and records how many NPU and CPU parts
the output file has. A pattern that stays on the NPU is a candidate for per-token rescaling
between two linear layers without the host.

    python probe_rescale.py OUT_DIR [--tokens 8] [--only REGEX]
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import time
from pathlib import Path

import numpy as np

C, M = 512, 1024


def nodes_for(name: str):
    """(nodes, initializers) after a first conv `h = conv1(x)`; the graph output is `y`."""
    from onnx import helper, numpy_helper
    rng = np.random.default_rng(3)
    w2 = numpy_helper.from_array((rng.standard_normal((C, M, 1, 1)) / np.sqrt(M)).astype("f4"), name="w2")
    eps = numpy_helper.from_array(np.array(1e-6, "f4"), name="eps")
    one = numpy_helper.from_array(np.array(1.0, "f4"), name="one")
    mhalf = numpy_helper.from_array(np.array(-0.5, "f4"), name="mhalf")
    axes = numpy_helper.from_array(np.array([1], "i8"), name="axes")
    conv2 = lambda src, dst: helper.make_node("Conv", [src, "w2"], [dst], kernel_shape=[1, 1])
    msq = [helper.make_node("Mul", ["h", "h"], ["h2"]),
           helper.make_node("ReduceMean", ["h2", "axes"], ["ms"], keepdims=1)]
    rms = msq + [helper.make_node("Add", ["ms", "eps"], ["mse"]), helper.make_node("Sqrt", ["mse"], ["r"])]
    if name == "static":            # what DX-COM does today: static INT8 between the convs
        return [conv2("h", "y")], [w2]
    if name == "rms_div":           # h / rms(h), conv2, * rms
        return rms + [helper.make_node("Div", ["h", "r"], ["hn"]), conv2("hn", "z"),
                      helper.make_node("Mul", ["z", "r"], ["y"])], [w2, eps, axes]
    if name == "rms_recip":         # h * (1 / rms), conv2, * rms
        return rms + [helper.make_node("Reciprocal", ["r"], ["ri"]), helper.make_node("Mul", ["h", "ri"], ["hn"]),
                      conv2("hn", "z"), helper.make_node("Mul", ["z", "r"], ["y"])], [w2, eps, axes]
    if name == "rms_pow":           # h * (ms + eps)^-0.5
        return msq + [helper.make_node("Add", ["ms", "eps"], ["mse"]), helper.make_node("Pow", ["mse", "mhalf"], ["ri"]),
                      helper.make_node("Mul", ["h", "ri"], ["hn"]), conv2("hn", "z"),
                      helper.make_node("Div", ["one", "ri"], ["r"]), helper.make_node("Mul", ["z", "r"], ["y"])], [w2, eps, axes, mhalf, one]
    if name == "rsqrt_only":        # normalization without restoring the scale (as RMSNorm before a linear)
        return msq + [helper.make_node("Add", ["ms", "eps"], ["mse"]), helper.make_node("Sqrt", ["mse"], ["r"]),
                      helper.make_node("Div", ["h", "r"], ["hn"]), conv2("hn", "y")], [w2, eps, axes]
    if name == "absmax_div":        # h / max|h|, conv2, * max|h|
        return [helper.make_node("Abs", ["h"], ["ha"]), helper.make_node("ReduceMax", ["ha", "axes"], ["mx"], keepdims=1),
                helper.make_node("Add", ["mx", "eps"], ["mxe"]), helper.make_node("Div", ["h", "mxe"], ["hn"]),
                conv2("hn", "z"), helper.make_node("Mul", ["z", "mxe"], ["y"])], [w2, eps, axes]
    if name == "layernorm":         # LayerNormalization over channels after moving them last
        from onnx import numpy_helper as nh
        g = nh.from_array(np.ones(M, "f4"), name="g")
        b = nh.from_array(np.zeros(M, "f4"), name="b")
        return [helper.make_node("Transpose", ["h"], ["ht"], perm=[0, 2, 3, 1]),
                helper.make_node("LayerNormalization", ["ht", "g", "b"], ["hl"], axis=-1, epsilon=1e-6),
                helper.make_node("Transpose", ["hl"], ["hn"], perm=[0, 3, 1, 2]), conv2("hn", "y")], [w2, g, b]
    raise KeyError(name)


CASES = ["static", "rms_div", "rms_recip", "rms_pow", "rsqrt_only", "absmax_div", "layernorm"]


def build(case: str, T: int, path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(1)
    w1 = numpy_helper.from_array((rng.standard_normal((M, C, 1, 1)) / np.sqrt(C)).astype("f4"), name="w1")
    tail, inits = nodes_for(case)
    nodes = [helper.make_node("Conv", ["x", "w1"], ["h"], kernel_shape=[1, 1])] + tail
    g = helper.make_graph(nodes, case, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, 1, T])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, C, 1, T])], [w1] + inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def parts(path: Path) -> dict:
    d = path.read_bytes()
    L = struct.unpack("<Q", d[8:16])[0]
    h = json.loads(d[32:32 + L])
    data = h["data"]
    npu = sum(len(v) for v in data.get("compiled_data", {}).values())
    return {"npu_graphs": npu, "cpu_models": len(data.get("cpu_models", {})), "bytes": len(d)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--only")
    a = ap.parse_args()
    import torch
    from torch.utils.data import DataLoader
    import dx_com  # the oracle
    torch.set_num_threads(8)
    root = Path(a.out)
    for case in CASES:
        if a.only and not re.search(a.only, case):
            continue
        d = root / case
        d.mkdir(parents=True, exist_ok=True)
        build(case, a.tokens, d / "m.onnx")
        rng = np.random.default_rng(2)
        x = (rng.standard_normal((16, C, 1, a.tokens)) * rng.uniform(0.1, 3.0, (16, 1, 1, a.tokens))).astype("f4")
        np.save(d / "calib.npy", x)
        t0 = time.time()
        status = "ok"
        try:
            dx_com.compile(model=str(d / "m.onnx"), output_dir=str(d), use_gpu=False,
                           dataloader=DataLoader(torch.from_numpy(x), batch_size=1), calibration_method="minmax",
                           calibration_num=len(x), opt_level=0, gen_log=True)
        except BaseException as e:  # noqa: BLE001
            status = f"error {type(e).__name__}: {str(e)[:160]}"
        rec = {"case": case, "status": status, "seconds": round(time.time() - t0, 1)}
        f = d / "m.dxnn"
        if f.exists():
            rec.update(parts(f))
        print(json.dumps(rec), flush=True)
        (d / "result.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
