# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build reference DXNN files with DEEPX's DX-COM, used only as a black-box oracle in tests.

This script is not part of the Rust crates, and no crate calls DX-COM. It needs a separate
DX-COM install (PyPI `dx-com`, under DEEPX's own license, which this project does not bundle).
For every case it writes the ONNX model, the float weights, the calibration set and DX-COM's
output, so `dxcc refcheck` can rebuild the same graph and compare bytes.

    python dxcom_refs.py OUT_DIR [--jobs 4] [--threads 4] [--only REGEX] [--set NAME]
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
CALIB_RANGES = {"sym": (-1.0, 1.0), "asym": (-0.5, 1.5), "pos": (0.0, 1.0), "wide": (-3.0, 2.0), "odd": (-0.7, 0.9)}


def case_seed(name: str) -> int:
    return zlib.crc32(name.encode()) & 0x7FFFFFFF


def make_case(name: str, K: int, N: int, *, bias: bool = False, calib: str = "sym", form: str = "conv",
              node_name: str | None = None, rowscale: str = "lognormal") -> dict:
    return dict(name=name, K=K, N=N, bias=bias, calib=calib, form=form, node_name=node_name, rowscale=rowscale)


def case_sets() -> dict[str, list[dict]]:
    sets: dict[str, list[dict]] = {}
    m64 = [64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1088, 1152, 1280,
           1536, 2048, 2560, 3072, 4096, 6144, 8192]
    sets["square"] = [make_case(f"k{n}_n{n}", n, n) for n in m64]
    rect = []
    for a in (64, 576, 1024, 2048):
        for b in m64:
            if a != b:
                rect.append(make_case(f"k{a}_n{b}", a, b))
                rect.append(make_case(f"k{b}_n{a}", b, a))
    sets["rect"] = rect
    llm = [(1024, 4096), (2048, 1024), (1024, 6144), (3072, 1024), (2048, 4096), (4096, 2048), (2048, 6144),
           (6144, 2048), (2048, 8192), (8192, 2048), (1024, 2048), (2560, 2048), (2048, 2560), (1536, 8960),
           (8960, 1536), (2048, 11008), (3072, 8192), (8192, 3072), (4096, 4096), (2048, 151936 // 64 * 64 // 16)]
    sets["llm"] = [make_case(f"k{k}_n{n}", k, n) for k, n in llm]
    odd = []
    for k in (8, 16, 32, 48, 72, 100, 200, 600, 1000):
        for n in (64, 576):
            odd.append(make_case(f"k{k}_n{n}", k, n))
    for n in (8, 16, 32, 48, 72, 100, 200, 600, 1000):
        for k in (64, 576):
            odd.append(make_case(f"k{k}_n{n}", k, n))
    sets["odd"] = odd
    var = []
    for k, n in ((64, 64), (576, 576), (2048, 2048), (512, 1024)):
        var.append(make_case(f"k{k}_n{n}_bias", k, n, bias=True))
        for c in ("asym", "pos", "wide", "odd"):
            var.append(make_case(f"k{k}_n{n}_cal{c}", k, n, calib=c))
        var.append(make_case(f"k{k}_n{n}_matmul", k, n, form="matmul"))
        var.append(make_case(f"k{k}_n{n}_named", k, n, node_name="proj"))
        var.append(make_case(f"k{k}_n{n}_flat", k, n, rowscale="flat"))
    sets["variants"] = var
    rng = np.random.default_rng(2026)
    cal = []
    for i in range(48):
        lo = float(np.float32(rng.uniform(-4.0, 0.5)))
        hi = float(np.float32(lo + rng.uniform(0.05, 6.0)))
        cal.append(make_case(f"k64_n64_r{i:02d}", 64, 64, calib=f"r:{lo!r}:{hi!r}"))
    for i, (lo, hi) in enumerate(((0.0, 2.0), (-2.0, 0.0), (-0.25, 0.25), (-8.0, 8.0), (-100.0, 50.0), (0.001, 0.002),
                                  (-1.0, 3.0), (-0.5, 0.5), (1.0, 2.0), (-3.0, 5.0))):
        cal.append(make_case(f"k64_n64_c{i:02d}", 64, 64, calib=f"r:{lo!r}:{hi!r}"))
    sets["calib"] = cal
    p2 = []
    for n in (16, 24, 40, 56, 72, 80, 96, 112, 144, 176, 200, 208, 240, 272, 336, 600, 1000, 1100, 2000, 2040, 4100, 6000):
        for k in (64, 576, 2048):
            p2.append(make_case(f"k{k}_n{n}", k, n))
    for k in (12288, 14336, 16384, 20480, 24576):
        for n in (64, 128, 576, 1024, 2048):
            p2.append(make_case(f"k{k}_n{n}", k, n))
    for k in (64, 128, 192, 256, 320):
        for n in (4160, 5120, 6144, 8192, 12288):
            p2.append(make_case(f"k{k}_n{n}", k, n))
    sets["phase2"] = p2
    return sets


def weights(case: dict) -> tuple[np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(case_seed(case["name"]))
    K, N = case["K"], case["N"]
    if case["rowscale"] == "flat":
        rows = np.ones(N, np.float32)
    else:
        rows = np.exp(rng.uniform(np.log(0.05), np.log(2.0), N)).astype(np.float32)
    w = (rng.standard_normal((N, K)).astype(np.float32) * rows[:, None] / np.float32(np.sqrt(K))).astype(np.float32)
    b = (rng.standard_normal(N) * 0.3).astype(np.float32) if case["bias"] else None
    return w, b


def calibration(case: dict) -> np.ndarray:
    rng = np.random.default_rng(case_seed(case["name"]) ^ 0x5A5A)
    if case["calib"].startswith("r:"):
        lo, hi = (float(v) for v in case["calib"][2:].split(":"))
    else:
        lo, hi = CALIB_RANGES[case["calib"]]
    K = case["K"]
    x = rng.uniform(lo, hi, (CALIB_SAMPLES, K)).astype(np.float32)
    x[0, 0] = lo
    x[0, -1] = hi
    return x


def build_onnx(case: dict, path: Path, w: np.ndarray, b: np.ndarray | None) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    K, N = case["K"], case["N"]
    kw = {} if case["node_name"] is None else {"name": case["node_name"]}
    if case["form"] == "conv":
        inits = [numpy_helper.from_array(w.reshape(N, K, 1, 1), name="w")]
        ins = ["x", "w"]
        if b is not None:
            inits.append(numpy_helper.from_array(b, name="b"))
            ins.append("b")
        node = helper.make_node("Conv", ins, ["y"], kernel_shape=[1, 1], **kw)
        xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, K, 1, 1])
        yo = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, N, 1, 1])
        nodes = [node]
    else:
        inits = [numpy_helper.from_array(np.ascontiguousarray(w.T), name="w")]
        nodes = [helper.make_node("MatMul", ["x", "w"], ["y" if b is None else "t"], **kw)]
        if b is not None:
            inits.append(numpy_helper.from_array(b, name="b"))
            nodes.append(helper.make_node("Add", ["t", "b"], ["y"]))
        xi = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, K])
        yo = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, N])
    g = helper.make_graph(nodes, "g", [xi], [yo], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9)
    onnx.checker.check_model(m)
    onnx.save(m, str(path))


def compile_case(case: dict, root: str, threads: int) -> dict:
    import torch
    from torch.utils.data import DataLoader

    torch.set_num_threads(threads)
    d = Path(root) / case["name"]
    if (d / "m.dxnn").exists() and (d / "case.json").exists():
        return {"name": case["name"], "status": "cached"}
    d.mkdir(parents=True, exist_ok=True)
    w, b = weights(case)
    x = calibration(case)
    np.save(d / "w.npy", w)
    if b is not None:
        np.save(d / "b.npy", b)
    np.save(d / "calib.npy", x)
    build_onnx(case, d / "m.onnx", w, b)
    shape = (1, case["K"], 1, 1) if case["form"] == "conv" else (1, case["K"])
    data = torch.from_numpy(x.reshape((CALIB_SAMPLES,) + shape[1:]))
    t0 = time.time()
    import dx_com  # the oracle; only this script imports it
    status = "ok"
    try:
        dx_com.compile(model=str(d / "m.onnx"), output_dir=str(d), use_gpu=False,
                       dataloader=DataLoader(data, batch_size=1), calibration_method="minmax",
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
    ap.add_argument("--set", action="append")
    ap.add_argument("--only")
    a = ap.parse_args()
    sets = case_sets()
    names = a.set or list(sets)
    cases = [c for s in names for c in sets[s]]
    seen = set()
    cases = [c for c in cases if not (c["name"] in seen or seen.add(c["name"]))]
    if a.only:
        cases = [c for c in cases if re.search(a.only, c["name"])]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    print(f"{len(cases)} cases", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(compile_case, c, a.out, a.threads) for c in cases]
        for f in as_completed(futs):
            print(json.dumps(f.result()), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    sys.exit(main())
