# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Reference compiles of small vision graphs with DEEPX's DX-COM (black-box oracle, as dxcom_refs.py).

Each case is a tiny ONNX model on an NCHW image: pointwise and 3x3 convolutions, depthwise
convolutions, activations, pooling, residual Add, Mul, Concat and nearest Resize. For every case
the directory holds m.onnx, calib.npy, case.json and DX-COM's m.dxnn.

    python vision_refs.py OUT_DIR [--jobs 4] [--threads 4] [--only REGEX]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

CALIB_SAMPLES = 8


def seed(name: str) -> int:
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def cases() -> list[dict]:
    out = []
    for c, n in ((16, 16), (16, 64), (64, 16), (64, 64)):
        for h in (2, 4, 8, 16):
            out.append(dict(name=f"pw_c{c}_n{n}_h{h}", kind="conv", c=c, n=n, h=h, k=1, s=1))
    out.append(dict(name="pw_c64_n64_h32", kind="conv", c=64, n=64, h=32, k=1, s=1))
    for c, n, h, s in ((3, 16, 16, 1), (3, 16, 16, 2), (3, 32, 32, 2), (16, 16, 8, 1), (16, 16, 16, 1), (16, 32, 16, 2),
                       (32, 64, 16, 1), (64, 64, 8, 1), (64, 64, 16, 2), (16, 16, 4, 1), (16, 16, 2, 1)):
        out.append(dict(name=f"c3_c{c}_n{n}_h{h}_s{s}", kind="conv", c=c, n=n, h=h, k=3, s=s))
    out.append(dict(name="c3_c16_n16_h8_s1_bias", kind="conv", c=16, n=16, h=8, k=3, s=1, bias=True))
    for c, h, s in ((16, 8, 1), (16, 16, 1), (16, 16, 2), (32, 8, 1), (64, 16, 1), (64, 16, 2)):
        out.append(dict(name=f"dw_c{c}_h{h}_s{s}", kind="dw", c=c, n=c, h=h, k=3, s=s))
    for act in ("relu", "relu6", "sigmoid", "silu", "hswish"):
        out.append(dict(name=f"act_{act}", kind="act", act=act, c=16, n=16, h=8, k=1, s=1))
    for pool in ("max3s2", "avg2s2", "gap"):
        out.append(dict(name=f"pool_{pool}", kind="pool", pool=pool, c=16, n=16, h=16, k=1, s=1))
    for op in ("add_res", "add_two", "mul_two", "concat_two", "resize2"):
        out.append(dict(name=f"elt_{op}", kind="elt", op=op, c=16, n=16, h=8, k=1, s=1))
    out.append(dict(name="chain_c3_relu_c3", kind="chain", c=16, n=16, h=8, k=3, s=1))
    # shape grid for fitting the single-layer lowering: non-square and odd images, wider layers
    for k, s, kind in ((1, 1, "conv"), (3, 1, "conv"), (3, 2, "conv"), (3, 1, "dw"), (3, 2, "dw")):
        for c, n, h, w in ((64, 64, 4, 8), (64, 64, 8, 4), (64, 64, 5, 7), (64, 64, 6, 10), (64, 128, 8, 8),
                           (64, 256, 8, 8), (128, 64, 8, 8), (256, 64, 8, 8), (32, 64, 7, 7), (64, 64, 14, 14),
                           (64, 64, 28, 28), (128, 128, 14, 14), (64, 64, 56, 56), (256, 256, 7, 7)):
            if kind == "dw":
                if c != n:
                    continue
                name = f"g_dw_c{c}_h{h}_w{w}_s{s}"
            else:
                name = f"g_k{k}_c{c}_n{n}_h{h}_w{w}_s{s}"
            out.append(dict(name=name, kind=kind, c=c, n=n, h=h, w=w, k=k, s=s))
    return out


def build(case: dict, path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(seed(case["name"]))
    c, n, h, k, s = case["c"], case["n"], case["h"], case["k"], case["s"]
    w = case.get("w", h)
    inits, nodes = [], []

    def conv(x, cin, cout, kk, stride, group=1, name="w", bias=False, out=None):
        w = (rng.standard_normal((cout, cin // group, kk, kk)) / np.sqrt(cin // group * kk * kk)).astype(np.float32)
        inits.append(numpy_helper.from_array(w, name))
        ins = [x, name]
        if bias:
            inits.append(numpy_helper.from_array((rng.standard_normal(cout) * 0.3).astype(np.float32), name + "_b"))
            ins.append(name + "_b")
        y = out or name + "_y"
        nodes.append(helper.make_node("Conv", ins, [y], kernel_shape=[kk, kk], strides=[stride, stride],
                                      pads=[kk // 2] * 4, group=group))
        return y

    kind = case["kind"]
    if kind == "conv":
        conv("x", c, n, k, s, bias=case.get("bias", False), out="y")
    elif kind == "dw":
        conv("x", c, c, k, s, group=c, out="y")
    elif kind == "act":
        t = conv("x", c, n, k, s)
        act = case["act"]
        if act == "relu":
            nodes.append(helper.make_node("Relu", [t], ["y"]))
        elif act == "relu6":
            inits += [numpy_helper.from_array(np.array(0, np.float32), "lo"), numpy_helper.from_array(np.array(6, np.float32), "hi")]
            nodes.append(helper.make_node("Clip", [t, "lo", "hi"], ["y"]))
        elif act == "sigmoid":
            nodes.append(helper.make_node("Sigmoid", [t], ["y"]))
        elif act == "silu":
            nodes += [helper.make_node("Sigmoid", [t], ["sg"]), helper.make_node("Mul", [t, "sg"], ["y"])]
        else:
            nodes.append(helper.make_node("HardSwish", [t], ["y"]))
    elif kind == "pool":
        t = conv("x", c, n, k, s)
        p = case["pool"]
        if p == "max3s2":
            nodes.append(helper.make_node("MaxPool", [t], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]))
        elif p == "avg2s2":
            nodes.append(helper.make_node("AveragePool", [t], ["y"], kernel_shape=[2, 2], strides=[2, 2]))
        else:
            nodes.append(helper.make_node("GlobalAveragePool", [t], ["y"]))
    elif kind == "elt":
        op = case["op"]
        a = conv("x", c, n, k, s, name="wa")
        if op == "add_res":
            nodes.append(helper.make_node("Add", [a, "x"], ["y"]))
        elif op == "resize2":
            inits.append(numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "scales"))
            nodes.append(helper.make_node("Resize", [a, "", "scales"], ["y"], mode="nearest"))
        else:
            b = conv("x", c, n, k, s, name="wb")
            ot = {"add_two": "Add", "mul_two": "Mul", "concat_two": "Concat"}[op]
            kw = {"axis": 1} if ot == "Concat" else {}
            nodes.append(helper.make_node(ot, [a, b], ["y"], **kw))
    elif kind == "chain":
        a = conv("x", c, n, k, s, name="wa")
        nodes.append(helper.make_node("Relu", [a], ["r"]))
        conv("r", n, n, k, s, name="wb", out="y")
    xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, c, h, w])
    g = helper.make_graph(nodes, "g", [xi], [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    m = onnx.shape_inference.infer_shapes(m)
    out_vi = [v for v in m.graph.value_info if v.name == "y"]
    if out_vi:
        m.graph.output[0].CopyFrom(out_vi[0])
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, str(path))


def compile_case(case: dict, root: str, threads: int) -> dict:
    import torch
    from torch.utils.data import DataLoader

    torch.set_num_threads(threads)
    d = Path(root) / case["name"]
    if (d / "m.dxnn").exists() and (d / "case.json").exists():
        return {"name": case["name"], "status": "cached"}
    d.mkdir(parents=True, exist_ok=True)
    build(case, d / "m.onnx")
    rng = np.random.default_rng(seed(case["name"]) ^ 0x5A5A)
    x = rng.uniform(-1.0, 1.0, (CALIB_SAMPLES, case["c"], case["h"], case.get("w", case["h"]))).astype(np.float32)
    x[0, 0, 0, 0], x[0, -1, -1, -1] = -1.0, 1.0
    np.save(d / "calib.npy", x)
    t0 = time.time()
    import dx_com  # the oracle; only this script imports it
    status = "ok"
    try:
        dx_com.compile(model=str(d / "m.onnx"), output_dir=str(d), use_gpu=False,
                       dataloader=DataLoader(torch.from_numpy(x), batch_size=1), calibration_method="minmax",
                       calibration_num=CALIB_SAMPLES, opt_level=0, gen_log=True)
    except BaseException as e:  # noqa: BLE001 - record any compiler failure as data
        status = f"error {type(e).__name__}: {str(e)[:200]}"
    rec = dict(case, status=status, seconds=round(time.time() - t0, 2))
    (d / "case.json").write_text(json.dumps(rec, indent=1))
    return {"name": case["name"], "status": status, "seconds": rec["seconds"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only")
    a = ap.parse_args()
    cs = cases()
    if a.only:
        cs = [c for c in cs if re.search(a.only, c["name"])]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    print(f"{len(cs)} cases", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for f in as_completed([ex.submit(compile_case, c, a.out, a.threads) for c in cs]):
            print(json.dumps(f.result()), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    sys.exit(main())
