# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Reference compiles of small fused graphs with DEEPX's DX-COM (black-box oracle, as dxcom_refs.py).

Each case is a 1x1 convolution (a linear layer on a 1x1 or 1x2 image) followed by elementwise
ops (constant and tensor operands, Sigmoid, SiLU, a SwiGLU block feeding a second linear), to
learn how the elementwise command class and in-graph intermediates are encoded.

    python fusion_refs.py OUT_DIR [--jobs 4] [--threads 4] [--only REGEX]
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
    for k, n in ((64, 64), (64, 128), (128, 64)):
        for op in ("none", "sub_c", "add_c", "mul_c", "mul_v", "sigmoid", "silu", "mul_t", "sub_t", "chain", "subc_mulc"):
            out.append(dict(name=f"{op}_k{k}_n{n}", op=op, k=k, n=n, h=1, w=1))
    for k, f in ((64, 128), (128, 256), (256, 512)):
        out.append(dict(name=f"swiglu_k{k}_f{f}", op="swiglu", k=k, n=f, h=1, w=1))
    for h, w in ((1, 2), (2, 1)):
        for k, n in ((64, 64), (256, 256), (1024, 1024)):
            out.append(dict(name=f"plane_k{k}_n{n}_h{h}w{w}", op="none", k=k, n=n, h=h, w=w))
        out.append(dict(name=f"swiglu_k64_f128_h{h}w{w}", op="swiglu", k=64, n=128, h=h, w=w))
    for op in ("subsig_t", "addsig_t", "sigchain", "sigsig_add", "sigsig_sub", "sigsig_mul"):
        out.append(dict(name=f"{op}_k64_n64", op=op, k=64, n=64, h=1, w=1))
    for op in ("mul3_t", "mulsig_t", "mulsilu_t", "muladd_t", "xmul", "xsub_sig", "xsub_conv", "xmul_sig",
               "sigadd_conv", "mulsig_conv", "mul_conv"):
        out.append(dict(name=f"{op}_k64_n64", op=op, k=64, n=64, h=1, w=1))
    for h, w in ((2, 1), (1, 2)):
        out.append(dict(name=f"pc_k64_n64_h{h}w{w}", op="pc", k=64, n=64, h=h, w=w))
        out.append(dict(name=f"pcffn_k64_f128_h{h}w{w}", op="pcffn", k=64, n=128, h=h, w=w))
    for op in ("xmul", "mulsig_conv", "sigadd_conv"):  # elementwise and quantize commands over 2048 channels
        out.append(dict(name=f"{op}_k2048_n2048", op=op, k=2048, n=2048, h=1, w=1))
    for h, w in ((2, 1), (1, 2)):  # LFM3-1.7B FFN sizes
        out.append(dict(name=f"pcffn_k2048_f7680_h{h}w{w}", op="pcffn", k=2048, n=7680, h=h, w=w))
        out.append(dict(name=f"pc_k7680_n2048_h{h}w{w}", op="pc", k=7680, n=2048, h=h, w=w))
        out.append(dict(name=f"pc_k2048_n15360_h{h}w{w}", op="pc", k=2048, n=15360, h=h, w=w))
    out.append(dict(name="swiglu_k2048_f7680", op="swiglu", k=2048, n=7680, h=1, w=1))
    out.append(dict(name="swiglu_k1024_f3072", op="swiglu", k=1024, n=3072, h=1, w=1))
    return out


def build(case: dict, path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(seed(case["name"]))
    k, n, h, w = case["k"], case["n"], case["h"], case["w"]
    inits, nodes = [], []

    def const(name, v, dtype=np.float32):
        inits.append(numpy_helper.from_array(np.asarray(v, dtype), name))
        return name

    def conv(x, cin, cout, name, out=None):
        wt = (rng.standard_normal((cout, cin, 1, 1)) / np.sqrt(cin)).astype(np.float32)
        inits.append(numpy_helper.from_array(wt, name))
        y = out or name + "_y"
        nodes.append(helper.make_node("Conv", [x, name], [y], kernel_shape=[1, 1]))
        return y

    def plane(y, i, ax):  # one row (ax 2) or column (ax 3) of a two-pixel tensor
        z = f"{y}_p{i}"
        nodes.append(helper.make_node("Slice", [y, const(f"{z}_s", [i], np.int64), const(f"{z}_e", [i + 1], np.int64), const(f"{z}_a", [ax], np.int64)], [z]))
        return z

    def combine(y, ax, name):  # y_hi + y_lo / 256
        lo = plane(y, 1, ax)
        nodes.extend([helper.make_node("Mul", [lo, const(f"{name}_k", 1.0 / 256)], [f"{name}_lo"]),
                      helper.make_node("Add", [plane(y, 0, ax), f"{name}_lo"], [name])])
        return name

    op = case["op"]
    out_ch, out_hw = n, (h, w)
    if op == "pc":
        combine(conv("x", k, n, "wa"), 2 if h == 2 else 3, "y")
        out_hw = (1, 1)
    elif op == "pcffn":
        ax = 2 if h == 2 else 3
        g = combine(conv("x", k, n, "wg"), ax, "g")
        u = combine(conv("x", k, n, "wu"), ax, "u")
        nodes += [helper.make_node("Sigmoid", [g], ["sg"]), helper.make_node("Mul", [g, "sg"], ["si"]),
                  helper.make_node("Mul", ["si", u], ["p"])]
        conv("p", n, k, "wd", out="y")
        out_ch, out_hw = k, (1, 1)
    elif op in ("xmul", "xsub_sig", "xsub_conv", "xmul_sig"):
        a = conv("x", k, n, "wa")
        if op == "xmul":
            nodes.append(helper.make_node("Mul", [a, "x"], ["y"]))
        else:
            if op != "xsub_conv":
                nodes.append(helper.make_node("Sigmoid", [a], ["sa"]))
                a = "sa"
            nodes.append(helper.make_node("Mul" if op == "xmul_sig" else "Sub", ["x", a], ["t"]))
            conv("t", n, n, "wb", out="y")
    elif op in ("sigadd_conv", "mulsig_conv", "mul_conv"):  # an elementwise result feeding a linear
        a, b = conv("x", k, n, "wa"), conv("x", k, n, "wb")
        if op == "sigadd_conv":
            nodes += [helper.make_node("Sigmoid", [a], ["sa"]), helper.make_node("Sigmoid", [b], ["sb"]),
                      helper.make_node("Add", ["sa", "sb"], ["t"])]
        elif op == "mulsig_conv":
            nodes += [helper.make_node("Mul", [a, b], ["m"]), helper.make_node("Sigmoid", ["m"], ["t"])]
        else:
            nodes.append(helper.make_node("Mul", [a, b], ["t"]))
        conv("t", n, n, "wd", out="y")
    elif op in ("mul3_t", "mulsig_t", "mulsilu_t", "muladd_t"):
        a, b = conv("x", k, n, "wa"), conv("x", k, n, "wb")
        if op == "mul3_t":
            nodes += [helper.make_node("Mul", [a, b], ["t"]), helper.make_node("Mul", ["t", conv("x", k, n, "wc")], ["y"])]
        elif op == "muladd_t":
            nodes += [helper.make_node("Mul", [a, b], ["t"]), helper.make_node("Add", ["t", conv("x", k, n, "wc")], ["y"])]
        elif op == "mulsig_t":
            nodes += [helper.make_node("Mul", [a, b], ["t"]), helper.make_node("Sigmoid", ["t"], ["y"])]
        else:
            nodes += [helper.make_node("Mul", [a, b], ["t"]), helper.make_node("Sigmoid", ["t"], ["st"]),
                      helper.make_node("Mul", ["t", "st"], ["y"])]
    elif op == "swiglu":
        g = conv("x", k, n, "wg")
        u = conv("x", k, n, "wu")
        nodes += [helper.make_node("Sigmoid", [g], ["sg"]), helper.make_node("Mul", [g, "sg"], ["si"]),
                  helper.make_node("Mul", ["si", u], ["p"])]
        conv("p", n, k, "wd", out="y")
        out_ch = k
    else:
        a = conv("x", k, n, "wa", out="y" if op == "none" else None)
        if op == "sub_c":
            nodes.append(helper.make_node("Sub", [a, const("c", 0.375)], ["y"]))
        elif op == "add_c":
            nodes.append(helper.make_node("Add", [a, const("c", 0.375)], ["y"]))
        elif op == "mul_c":
            nodes.append(helper.make_node("Mul", [a, const("c", 0.375)], ["y"]))
        elif op == "mul_v":
            nodes.append(helper.make_node("Mul", [a, const("c", rng.uniform(0.5, 2, (1, n, 1, 1)))], ["y"]))
        elif op == "sigmoid":
            nodes.append(helper.make_node("Sigmoid", [a], ["y"]))
        elif op == "silu":
            nodes += [helper.make_node("Sigmoid", [a], ["sg"]), helper.make_node("Mul", [a, "sg"], ["y"])]
        elif op in ("mul_t", "sub_t"):
            b = conv("x", k, n, "wb")
            nodes.append(helper.make_node("Mul" if op == "mul_t" else "Sub", [a, b], ["y"]))
        elif op == "chain":
            conv(a, n, n, "wb", out="y")
        elif op in ("subsig_t", "addsig_t"):
            b = conv("x", k, n, "wb")
            nodes += [helper.make_node("Sigmoid", [a], ["sg"]), helper.make_node("Sub" if op == "subsig_t" else "Add", ["sg", b], ["y"])]
        elif op.startswith("sigsig_"):
            b = conv("x", k, n, "wb")
            ot = {"add": "Add", "sub": "Sub", "mul": "Mul"}[op[7:]]
            nodes += [helper.make_node("Sigmoid", [a], ["sa"]), helper.make_node("Sigmoid", [b], ["sb"]), helper.make_node(ot, ["sa", "sb"], ["y"])]
        elif op == "sigchain":
            nodes.append(helper.make_node("Sigmoid", [a], ["sg"]))
            conv("sg", n, n, "wb", out="y")
        elif op == "subc_mulc":
            nodes += [helper.make_node("Sub", [a, const("c", 0.375)], ["t"]), helper.make_node("Mul", ["t", const("d", 1.5)], ["y"])]
    for i, node in enumerate(nodes):  # unique names (unnamed nodes collide in the compiler's graph import)
        node.name = f"{node.op_type.lower()}_{i}"
    g = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, k, h, w])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, out_ch, *out_hw])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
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
    x = rng.uniform(-1.0, 1.0, (CALIB_SAMPLES, case["k"], case["h"], case["w"])).astype(np.float32)
    x[0].flat[0], x[0].flat[-1] = -1.0, 1.0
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
