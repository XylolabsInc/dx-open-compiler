# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Reference compiles of small CNN graphs with DEEPX's DX-COM (black-box oracle, as vision_refs.py).

Each case is a short chain of layers on an NCHW image, written in a small layer list, so one
layer's encoding can be studied inside a graph: a convolution whose output feeds another
convolution (an INT8 result), each ONNX activation on that result, residual additions, pooling,
resize, concatenation and split on INT8 tensors, 3-channel stems, and large images. For every case
the directory holds m.onnx, calib.npy, case.json and DX-COM's m.dxnn.

    python cnn_refs.py OUT_DIR [--jobs 4] [--threads 2] [--only REGEX] [--list] [--opt-level 0|1]

Layer list entries (applied in order to the current tensor):
    ("conv", n, k, s[, group[, act[, dil]]])   Conv with padding (k-1)/2 * dil, optional activation
    ("act", name)                               relu, relu6, sigmoid, silu, hswish, leaky, gelu
    ("tap", name) / ("add", name) / ("concat", name) / ("from", name)   from: continue from a tapped tensor
    ("max", k, s, p) / ("avg", k, s, p) / ("gap",) / ("gemm", n)
    ("resize", scale) / ("split", parts)        split keeps part 0, and taps the others as split1..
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
ACTS = ("none", "relu", "relu6", "sigmoid", "silu", "hswish", "leaky")


def seed(name: str) -> int:
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def case(name, c, h, layers, w=None):
    return dict(name=name, c=c, h=h, w=w or h, layers=layers)


def cases() -> list[dict]:
    out = []
    tail = ("conv", 64, 1, 1)  # a consumer that makes the studied layer's result INT8
    # 1. convolution results kept as INT8, each activation fused into the convolution
    for act in ACTS:
        out.append(case(f"q8_act_{act}", 64, 8, [("conv", 64, 3, 1, 1, act), tail]))
    # 2. shape grid of INT8-result convolutions (ReLU)
    for k, s in ((1, 1), (3, 1), (3, 2)):
        for c, n in ((64, 64), (64, 128), (128, 64), (64, 256), (256, 256), (16, 64), (32, 32)):
            for h in (8, 14, 28):
                out.append(case(f"q8_k{k}s{s}_c{c}_n{n}_h{h}", c, h, [("conv", n, k, s, 1, "relu"), tail]))
    for c in (32, 64, 96, 128, 144, 192, 384, 576):
        for s in (1, 2):
            for h in (7, 14, 28):
                out.append(case(f"q8_dw_c{c}_s{s}_h{h}", c, h, [("conv", c, 3, s, c, "relu6"), tail]))
    for c, k in ((64, 5), (128, 5), (64, 7)):
        out.append(case(f"q8_dwk{k}_c{c}_h14", c, 14, [("conv", c, k, 1, c, "relu"), tail]))
    # 3. two INT8-result layers back to back, and a chain of three
    out.append(case("q8_chain3_c64", 64, 8, [("conv", 64, 1, 1, 1, "relu"), ("conv", 64, 3, 1, 1, "relu"), tail]))
    out.append(case("q8_noact_chain", 64, 8, [("conv", 64, 3, 1, 1, "none"), ("conv", 64, 3, 1, 1, "none"), tail]))
    # 4. residual additions (ResNet basic/bottleneck, MobileNetV2 inverted residual)
    out.append(case("res_basic_c64", 64, 8, [("conv", 64, 1, 1, 1, "relu"), ("tap", "a"), ("conv", 64, 3, 1, 1, "relu"),
                                             ("conv", 64, 3, 1, 1, "none"), ("add", "a"), ("act", "relu"), tail]))
    out.append(case("res_bneck_c64", 64, 8, [("conv", 256, 1, 1, 1, "relu"), ("tap", "a"), ("conv", 64, 1, 1, 1, "relu"),
                                             ("conv", 64, 3, 1, 1, "relu"), ("conv", 256, 1, 1, 1, "none"), ("add", "a"),
                                             ("act", "relu"), tail]))
    out.append(case("res_mbv2_c64", 64, 8, [("conv", 64, 1, 1, 1, "relu6"), ("tap", "a"), ("conv", 384, 1, 1, 1, "relu6"),
                                            ("conv", 384, 3, 1, 384, "relu6"), ("conv", 64, 1, 1, 1, "none"), ("add", "a"), tail]))
    out.append(case("res_add_norelu", 64, 8, [("conv", 64, 1, 1, 1, "relu"), ("tap", "a"), ("conv", 64, 3, 1, 1, "none"),
                                              ("add", "a"), tail]))
    # 5. pooling on INT8 tensors
    for pool in (("max", 3, 2, 1), ("max", 5, 1, 2), ("max", 2, 2, 0), ("avg", 2, 2, 0), ("avg", 3, 1, 1)):
        nm = f"{pool[0]}{pool[1]}s{pool[2]}p{pool[3]}"
        for c, h in ((64, 16), (128, 16), (64, 28)):
            out.append(case(f"pool_{nm}_c{c}_h{h}", c, h, [("conv", c, 1, 1, 1, "relu"), pool, tail]))
    for c, h in ((64, 7), (256, 7), (2048, 7), (1280, 7), (64, 14)):
        out.append(case(f"gap_c{c}_h{h}", c, h, [("conv", c, 1, 1, 1, "relu"), ("gap",), ("gemm", 1000 if c >= 1280 else 64)]))
        out.append(case(f"gapo_c{c}_h{h}", c, h, [("conv", c, 1, 1, 1, "relu"), ("gap",)]))
    # 6. resize, concat and split on INT8 tensors (YOLO necks and C2f/C3k2 blocks)
    for c, h in ((64, 8), (128, 16)):
        out.append(case(f"resize2_c{c}_h{h}", c, h, [("conv", c, 1, 1, 1, "silu"), ("resize", 2), tail]))
        out.append(case(f"concat_c{c}_h{h}", c, h, [("conv", c, 1, 1, 1, "silu"), ("tap", "a"), ("conv", c, 3, 1, 1, "silu"),
                                                    ("concat", "a"), tail]))
        out.append(case(f"split_c{c}_h{h}", c, h, [("conv", 2 * c, 1, 1, 1, "silu"), ("split", 2), ("conv", c, 3, 1, 1, "silu"),
                                                   ("concat", "split1"), tail]))
    out.append(case("upcat_c64_h8", 64, 8, [("conv", 64, 1, 1, 1, "silu"), ("tap", "a"), ("conv", 64, 3, 2, 1, "silu"),
                                            ("resize", 2), ("concat", "a"), tail]))
    # 7. 3-channel stems
    for k, s in ((3, 2), (7, 2), (3, 1), (6, 2)):
        for h in (32, 64):
            for n in (16, 32, 64):
                out.append(case(f"stem_k{k}s{s}_n{n}_h{h}", 3, h, [("conv", n, k, s, 1, "relu"), tail]))
    # 8. large images (several passes)
    for c, n, k, s, h in ((64, 64, 3, 1, 56), (64, 64, 1, 1, 56), (64, 64, 3, 2, 112), (32, 32, 3, 1, 112), (16, 32, 3, 2, 160),
                          (64, 128, 3, 2, 56), (128, 128, 3, 1, 28), (256, 256, 3, 1, 14), (512, 512, 3, 1, 7), (256, 512, 1, 1, 14),
                          (1024, 2048, 1, 1, 7), (2048, 512, 1, 1, 7), (512, 1024, 1, 2, 14)):
        out.append(case(f"big_k{k}s{s}_c{c}_n{n}_h{h}", c, h, [("conv", n, k, s, 1, "relu"), tail]))
    # 9. output widths that are not a multiple of 64, and weights larger than SRAM (output-channel tiles)
    for n in (24, 80, 96, 144, 160, 320, 960):
        for k, s_, h in ((1, 1, 14), (3, 1, 14), (1, 1, 7), (3, 2, 14)):
            out.append(case(f"pn_k{k}s{s_}_n{n}_h{h}", 64, h, [("conv", n, k, s_, 1, "relu"), tail]))
    for c, n, k, h in ((512, 512, 3, 14), (256, 512, 3, 14), (1024, 1024, 1, 14), (2048, 512, 1, 8), (512, 2048, 1, 8),
                       (960, 320, 1, 8), (320, 1280, 1, 8)):
        out.append(case(f"tile_k{k}_c{c}_n{n}_h{h}", c, h, [("conv", n, k, 1, 1, "relu"), ("conv", 64, 1, 1, 1, "relu"), tail]))
    # 10. blocks of the target models at their real sizes (ResNet-50 bottlenecks with and without
    # downsampling, MobileNetV2 inverted residuals) and depthwise layers on large maps
    r = "relu"
    out.append(case("m_r50_l1", 64, 56, [("conv", 256, 1, 1, 1, r), ("tap", "a"), ("conv", 64, 1, 1, 1, r), ("conv", 64, 3, 1, 1, r),
                                         ("conv", 256, 1, 1, 1, "none"), ("add", "a"), ("act", r), tail]))
    for c, h, m in ((64, 56, 128), (128, 28, 256), (256, 14, 512)):
        out.append(case(f"m_r50_ds{h}", c, h, [("conv", 4 * c, 1, 1, 1, r), ("tap", "x"), ("conv", m, 1, 1, 1, r), ("conv", m, 3, 2, 1, r),
                                               ("conv", 4 * m, 1, 1, 1, "none"), ("tap", "m"), ("from", "x"),
                                               ("conv", 4 * m, 1, 2, 1, "none"), ("add", "m"), ("act", r), tail]))
    out.append(case("m_r50_l2", 128, 28, [("conv", 512, 1, 1, 1, r), ("tap", "a"), ("conv", 128, 1, 1, 1, r), ("conv", 128, 3, 1, 1, r),
                                          ("conv", 512, 1, 1, 1, "none"), ("add", "a"), ("act", r), tail]))
    out.append(case("m_r50_l3", 256, 14, [("conv", 1024, 1, 1, 1, r), ("tap", "a"), ("conv", 256, 1, 1, 1, r), ("conv", 256, 3, 1, 1, r),
                                          ("conv", 1024, 1, 1, 1, "none"), ("add", "a"), ("act", r), tail]))
    out.append(case("m_r50_l4", 512, 7, [("conv", 2048, 1, 1, 1, r), ("tap", "a"), ("conv", 512, 1, 1, 1, r), ("conv", 512, 3, 1, 1, r),
                                         ("conv", 2048, 1, 1, 1, "none"), ("add", "a"), ("act", r), ("gap",), ("gemm", 1000)]))
    r6 = "relu6"
    def ir(c, e, s_, o, res):  # MobileNetV2 inverted residual: expand, depthwise, project (+ add)
        body = [("conv", c * e, 1, 1, 1, r6), ("conv", c * e, 3, s_, c * e, r6), ("conv", o, 1, 1, 1, "none")]
        return [("tap", "a")] + body + [("add", "a")] if res else body
    out.append(case("m_mb_b1", 64, 112, [("conv", 32, 1, 1, 1, r6), ("conv", 32, 3, 1, 32, r6), ("conv", 16, 1, 1, 1, "none")]
                    + ir(16, 6, 2, 24, False) + [tail]))
    out.append(case("m_mb_b2", 64, 56, [("conv", 24, 1, 1, 1, "none")] + ir(24, 6, 1, 24, True) + ir(24, 6, 2, 32, False) + [tail]))
    out.append(case("m_mb_b3", 64, 28, [("conv", 32, 1, 1, 1, "none")] + ir(32, 6, 1, 32, True) + ir(32, 6, 2, 64, False) + [tail]))
    out.append(case("m_mb_b4", 64, 14, [("conv", 64, 1, 1, 1, "none")] + ir(64, 6, 1, 64, True) + ir(64, 6, 1, 96, False)
                    + ir(96, 6, 1, 96, True) + ir(96, 6, 2, 160, False) + [tail]))
    out.append(case("m_mb_b5", 64, 7, [("conv", 160, 1, 1, 1, "none")] + ir(160, 6, 1, 160, True) + ir(160, 6, 1, 320, False)
                    + [("conv", 1280, 1, 1, 1, r6), ("gap",), ("gemm", 1000)]))
    for c, s_, h in ((32, 1, 112), (96, 2, 112), (144, 1, 56), (144, 2, 56), (192, 1, 28), (960, 1, 7), (576, 2, 14), (384, 1, 14)):
        out.append(case(f"dwbig_c{c}_s{s_}_h{h}", 64, h, [("conv", c, 1, 1, 1, r6), ("conv", c, 3, s_, c, r6), tail]))
    out.append(case("big_stem_resnet", 3, 224, [("conv", 64, 7, 2, 1, "relu"), ("max", 3, 2, 1), tail]))
    out.append(case("big_stem_mbv2", 3, 224, [("conv", 32, 3, 2, 1, "relu6"), tail]))
    out.append(case("big_stem_yolo", 3, 320, [("conv", 16, 3, 2, 1, "silu"), ("conv", 32, 3, 2, 1, "silu"), tail]))
    # 11. 3-channel stems over image widths, kernels and strides (the im2col formatter: rows per
    # command, the row-pitch words, padding) and the uint8 input conversion in passes
    for k, s, n, sizes in ((3, 2, 16, (64, 96, 128, 160, 192, 256, 384, 416, 512)), (7, 2, 64, (64, 128, 160, 256, 320)),
                           (3, 1, 32, (32, 64, 112)), (6, 2, 16, (320, 640)), (5, 2, 32, (128,))):
        for hw in sizes:
            out.append(case(f"stem_k{k}s{s}_w{hw}_n{n}", 3, hw, [("conv", n, k, s, 1, "relu"), tail]))
    for h, w_ in ((384, 640), (480, 640), (224, 320)):
        out.append(case(f"stem_k3s2_h{h}_w{w_}_n16", 3, h, [("conv", 16, 3, 2, 1, "relu"), tail], w=w_))
    out.append(case("stem_k7s2_w224_n32", 3, 224, [("conv", 32, 7, 2, 1, "relu"), tail]))
    out.append(case("stem_k3s2_w224_n64", 3, 224, [("conv", 64, 3, 2, 1, "relu"), tail]))
    return out


def build(c: dict, path: Path) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(seed(c["name"]))
    inits, nodes = [], []
    shapes = {"x": (c["c"], c["h"], c["w"])}
    taps = {}
    cnt = [0]

    def fresh(base):
        cnt[0] += 1
        return f"{base}{cnt[0]}"

    def const(v, base="k"):
        nm = fresh(base)
        inits.append(numpy_helper.from_array(np.asarray(v, np.float32), nm))
        return nm

    def act(x, a):
        if a in (None, "none"):
            return x
        y = fresh("a")
        ch, h, w = shapes[x]
        if a == "relu":
            nodes.append(helper.make_node("Relu", [x], [y]))
        elif a == "relu6":
            nodes.append(helper.make_node("Clip", [x, const(0.0), const(6.0)], [y]))
        elif a == "sigmoid":
            nodes.append(helper.make_node("Sigmoid", [x], [y]))
        elif a == "silu":
            sg = fresh("sg")
            nodes.extend([helper.make_node("Sigmoid", [x], [sg]), helper.make_node("Mul", [x, sg], [y])])
        elif a == "hswish":
            nodes.append(helper.make_node("HardSwish", [x], [y]))
        elif a == "leaky":
            nodes.append(helper.make_node("LeakyRelu", [x], [y], alpha=0.1))
        elif a == "gelu":
            nodes.append(helper.make_node("Gelu", [x], [y]))
        else:
            raise ValueError(a)
        shapes[y] = (ch, h, w)
        return y

    cur = "x"
    for L in c["layers"]:
        op = L[0]
        ch, h, w = shapes[cur]
        if op == "conv":
            n, k, s = L[1], L[2], L[3]
            g = L[4] if len(L) > 4 else 1
            a = L[5] if len(L) > 5 else None
            dil = L[6] if len(L) > 6 else 1
            wt = (rng.standard_normal((n, ch // g, k, k)) / np.sqrt(ch // g * k * k)).astype(np.float32)
            b = (rng.standard_normal(n) * 0.1).astype(np.float32)
            wn, bn = fresh("w"), fresh("b")
            inits += [numpy_helper.from_array(wt, wn), numpy_helper.from_array(b, bn)]
            pad = (k - 1) // 2 * dil
            pads = [pad] * 4 if k % 2 else [k // 2 - 1] * 4
            y = fresh("c")
            nodes.append(helper.make_node("Conv", [cur, wn, bn], [y], kernel_shape=[k, k], strides=[s, s], pads=pads,
                                          group=g, dilations=[dil, dil]))
            ho = (h + pads[0] + pads[2] - dil * (k - 1) - 1) // s + 1
            wo = (w + pads[1] + pads[3] - dil * (k - 1) - 1) // s + 1
            shapes[y] = (n, ho, wo)
            cur = act(y, a)
        elif op == "act":
            cur = act(cur, L[1])
        elif op == "tap":
            taps[L[1]] = cur
        elif op == "from":
            cur = taps[L[1]]
        elif op in ("add", "concat"):
            y = fresh(op)
            if op == "add":
                nodes.append(helper.make_node("Add", [cur, taps[L[1]]], [y]))
                shapes[y] = (ch, h, w)
            else:
                o = taps[L[1]]
                nodes.append(helper.make_node("Concat", [cur, o], [y], axis=1))
                shapes[y] = (ch + shapes[o][0], h, w)
            cur = y
        elif op in ("max", "avg"):
            k, s, p = L[1], L[2], L[3]
            y = fresh("p")
            nodes.append(helper.make_node("MaxPool" if op == "max" else "AveragePool", [cur], [y], kernel_shape=[k, k],
                                          strides=[s, s], pads=[p] * 4))
            shapes[y] = (ch, (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1)
            cur = y
        elif op == "gap":
            y = fresh("gap")
            nodes.append(helper.make_node("GlobalAveragePool", [cur], [y]))
            shapes[y] = (ch, 1, 1)
            cur = y
        elif op == "gemm":
            f, y = fresh("f"), fresh("fc")
            nodes.append(helper.make_node("Flatten", [cur], [f], axis=1))
            wt = (rng.standard_normal((L[1], ch)) / np.sqrt(ch)).astype(np.float32)
            wn, bn = fresh("w"), fresh("b")
            inits += [numpy_helper.from_array(wt, wn), numpy_helper.from_array((rng.standard_normal(L[1]) * 0.1).astype(np.float32), bn)]
            nodes.append(helper.make_node("Gemm", [f, wn, bn], [y], transB=1))
            shapes[y] = (L[1], 1, 1)
            cur = y
        elif op == "resize":
            y = fresh("r")
            nodes.append(helper.make_node("Resize", [cur, "", const([1, 1, L[1], L[1]])], [y], mode="nearest"))
            shapes[y] = (ch, h * L[1], w * L[1])
            cur = y
        elif op == "split":
            parts = L[1]
            outs = [fresh("sp") for _ in range(parts)]
            sizes = numpy_helper.from_array(np.array([ch // parts] * parts, np.int64), fresh("ss"))
            inits.append(sizes)
            nodes.append(helper.make_node("Split", [cur, sizes.name], outs, axis=1))
            for i, o in enumerate(outs):
                shapes[o] = (ch // parts, h, w)
                if i:
                    taps[f"split{i}"] = o
            cur = outs[0]
        else:
            raise ValueError(op)
    nodes.append(helper.make_node("Identity", [cur], ["y"]))
    for i, nd in enumerate(nodes):  # unique node names (DX-COM merges unnamed nodes of the same signature)
        nd.name = f"{nd.op_type.lower()}_{i}"
    xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, c["c"], c["h"], c["w"]])
    g = helper.make_graph(nodes, "g", [xi], [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    m = onnx.shape_inference.infer_shapes(m)
    out_vi = [v for v in m.graph.value_info if v.name == "y"]
    if out_vi:
        m.graph.output[0].CopyFrom(out_vi[0])
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, str(path))


def compile_case(c: dict, root: str, threads: int, opt_level: int = 0) -> dict:
    import torch
    from torch.utils.data import DataLoader

    torch.set_num_threads(threads)
    d = Path(root) / c["name"]
    if (d / "m.dxnn").exists() and (d / "case.json").exists():
        return {"name": c["name"], "status": "cached"}
    d.mkdir(parents=True, exist_ok=True)
    try:
        build(c, d / "m.onnx")
    except Exception as e:  # noqa: BLE001
        return {"name": c["name"], "status": f"build error {type(e).__name__}: {e}"}
    rng = np.random.default_rng(seed(c["name"]) ^ 0x5A5A)
    x = rng.uniform(-1.0, 1.0, (CALIB_SAMPLES, c["c"], c["h"], c["w"])).astype(np.float32)
    x[0, 0, 0, 0], x[0, -1, -1, -1] = -1.0, 1.0
    np.save(d / "calib.npy", x)
    t0 = time.time()
    import dx_com  # the oracle; only this script imports it
    status = "ok"
    try:
        dx_com.compile(model=str(d / "m.onnx"), output_dir=str(d), use_gpu=False,
                       dataloader=DataLoader(torch.from_numpy(x), batch_size=1), calibration_method="minmax",
                       calibration_num=CALIB_SAMPLES, opt_level=opt_level, gen_log=True)
    except BaseException as e:  # noqa: BLE001 - record any compiler failure as data
        status = f"error {type(e).__name__}: {str(e)[:200]}"
    rec = dict(c, status=status, seconds=round(time.time() - t0, 2))
    (d / "case.json").write_text(json.dumps(rec, indent=1))
    return {"name": c["name"], "status": status, "seconds": rec["seconds"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--only")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--opt-level", type=int, default=0, help="DX-COM opt_level (0 matches the golden tables; 1 is its default)")
    a = ap.parse_args()
    cs = cases()
    if a.only:
        cs = [c for c in cs if re.search(a.only, c["name"])]
    if a.list:
        for c in cs:
            print(c["name"])
        return
    Path(a.out).mkdir(parents=True, exist_ok=True)
    print(f"{len(cs)} cases", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for f in as_completed([ex.submit(compile_case, c, a.out, a.threads, a.opt_level) for c in cs]):
            print(json.dumps(f.result()), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    sys.exit(main())
