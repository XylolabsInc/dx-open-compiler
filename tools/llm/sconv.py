# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""LFM3 ShortConv operator as one DX-M1 graph with two-plane INT8 linear layers.

    in_proj -> [B C X];  bx = B * X;  conv = sum_t c_t s_t + c_6 bx;  z = C * conv;  y = out_proj(z)

The graph input is [x | s_0 .. s_5] (x = normalized state times the in_proj input scales, s_t the
B*x of position p - 6 + t, zero before the start); the output is [y | bx], and the host keeps bx
for the next positions. Both linear layers read two INT8 planes split on the device, as in
ffn2.py; the conv taps stay FP32 (constants in the weight section).

    sconv.py prep     --win WIN.npy --wout WOUT.npy --kernel K.npy --xcal X.npy --scal S.npy --out DIR
    sconv.py emulate  --dir DIR --win WIN.npy --wout WOUT.npy --kernel K.npy --x X.npy --s S.npy [--json F]
    sconv.py inputs   --dir DIR --x X.npy --s S.npy --out INPUT_DIR
    sconv.py score    --dir DIR --win ... --wout ... --kernel ... --x X.npy --s S.npy --outputs OUT_DIR [--stage S]

WIN is [3D, D] (B rows, C rows, X rows), WOUT [D, D], K [D, T] (T = 7 taps), X one row per token,
S the six previous B*x rows per token ([N, 6D], tap-major). prep writes what `dxcc sconv DIR`
compiles.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ffn2 import linear, r15, row_stats, rtn_rows, t15  # noqa: E402


def reference(x, s, win, wout, kernel):
    """FP32 (float64) ShortConv: (y, bx, z)."""
    d = x.shape[1]
    bcx = x.astype(np.float64) @ win.T.astype(np.float64)
    b, c, xx = bcx[:, :d], bcx[:, d:2 * d], bcx[:, 2 * d:]
    bx = b * xx
    taps = kernel.shape[1]
    hist = s.astype(np.float64).reshape(len(x), taps - 1, d)
    conv = (hist * kernel.T[None, :taps - 1].astype(np.float64)).sum(1) + bx * kernel[:, taps - 1].astype(np.float64)
    z = c * conv
    return z @ wout.T.astype(np.float64), bx, z


def load_dir(d):
    d = Path(d)
    P = {k: np.load(d / f"{k}.npy") for k in ("qin", "sin", "qout", "sout", "taps")}
    P.update(json.loads((d / "sconv.json").read_text()))
    return P


def emulate(x, s, P, stages=False):
    """The graph's arithmetic, command by command (FP24 rounding as measured on the device)."""
    k, d = np.float32(P["k"]), x.shape[1]
    taps = P["taps"]
    T = taps.shape[0]
    xs = r15(t15(x) * np.float32(P["inv_x"]))  # the INPUT region is read truncated to 15 bits
    q_hi = np.clip(np.rint(xs), -128, 127)
    q_lo = np.clip(np.rint(r15(k * r15(xs - q_hi))), -128, 127)
    hi, lo = linear(q_hi, P["qin"], P["sin"]), linear(q_lo, P["qin"], P["sin"])
    bcx = r15(hi + r15(lo * np.float32(1 / k)))
    b, c, xx = bcx[:, :d], bcx[:, d:2 * d], bcx[:, 2 * d:]
    bx = r15(b * xx)
    st = t15(s.reshape(len(x), T - 1, d))
    prod = r15(st * t15(taps[None, :T - 1]))
    rows = T - 1
    half = rows // 2
    acc = [r15(prod[:, i] + prod[:, half + i]) for i in range(half)]
    if rows % 2:
        acc.append(prod[:, 2 * half])
    acc.append(r15(bx * t15(taps[T - 1])[None, :]))
    while len(acc) > 1:
        h = len(acc) // 2
        nxt = [r15(acc[i] + acc[h + i]) for i in range(h)]
        if len(acc) % 2:
            nxt.append(acc[2 * h])
        acc = nxt
    conv = acc[0]
    z = r15(c * conv)
    zh = np.clip(np.rint(z), -128, 127)
    zl = np.clip(np.rint(r15(k * r15(z - zh))), -128, 127)
    y_hi, y_lo = linear(zh, P["qout"], P["sout"]), linear(zl, P["qout"], P["sout"])
    y = r15(y_hi + r15(y_lo * np.float32(1 / k)))
    if not stages:
        return y, bx
    planes = np.stack([zh.reshape(len(zh), -1, 64), zl.reshape(len(zl), -1, 64)], 2).reshape(len(zh), -1)
    return {"in-proj": np.concatenate([hi, lo], 1), "combined": bcx, "conv": conv, "product": z, "planes": planes,
            "out": np.concatenate([y, bx], 1)}


def prep(a):
    win, wout = np.load(a.win).astype(np.float32), np.load(a.wout).astype(np.float32)
    kernel = np.load(a.kernel).astype(np.float32)
    xcal, scal = np.load(a.xcal).astype(np.float32), np.load(a.scal).astype(np.float32)
    d = win.shape[1]
    _, _, z = reference(xcal, scal, win, wout, kernel)
    R_x, R_z = float(np.abs(xcal).max()) * a.hr, float(np.abs(z).max()) * a.hr
    inv_x = float(r15(np.float32(127.0 / R_x))[0])
    inv_z = float(r15(np.float32(127.0 / R_z))[0])
    qin, sw_in = rtn_rows(win)
    sin = sw_in.astype(np.float64) / inv_x
    sin[d:2 * d] *= inv_z  # the C rows carry the step of the out_proj input
    qout, sw_out = rtn_rows(wout)
    sout = sw_out.astype(np.float64) / inv_z
    taps = r15(np.ascontiguousarray(kernel.T))  # [T, D]; the device reads 15-bit constants
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "qin.npy", qin)
    np.save(out / "sin.npy", sin.astype(np.float32))
    np.save(out / "qout.npy", qout)
    np.save(out / "sout.npy", sout.astype(np.float32))
    np.save(out / "taps.npy", taps.astype(np.float32))
    cfg = {"k": a.k, "inv_x": inv_x, "inv_z": inv_z, "hr": a.hr, "range_x": R_x, "range_z": R_z, "d": int(d),
           "n_taps": int(kernel.shape[1])}
    (out / "sconv.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg))


def weights(a):
    return np.load(a.win).astype(np.float32), np.load(a.wout).astype(np.float32), np.load(a.kernel).astype(np.float32)


def cmd_emulate(a):
    P = load_dir(a.dir)
    x, s = np.load(a.x).astype(np.float32), np.load(a.s).astype(np.float32)
    y_ref, bx_ref, _ = reference(x, s, *weights(a))
    y, bx = emulate(x, s, P)
    res = {"y_emulated": row_stats(y, y_ref), "bx_emulated": row_stats(bx, bx_ref)}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def cmd_inputs(a):
    x, s = np.load(a.x).astype(np.float32), np.load(a.s).astype(np.float32)
    xs = np.concatenate([x, s], 1)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(xs):
        row.astype("<f4").tofile(out / f"x_{i}.bin")
    print(f"{len(xs)} frames of {xs.shape[1]} values in {out}")


def cmd_score(a):
    P = load_dir(a.dir)
    x, s = np.load(a.x).astype(np.float32), np.load(a.s).astype(np.float32)
    dev = np.stack([np.fromfile(Path(a.outputs) / f"y_{i}.bin", "<f4") for i in range(len(x))])
    if a.stage:  # an intermediate (dxcc sconv --until STAGE) against the emulator only
        emu = emulate(x, s, P, stages=True)[a.stage]
        dev = dev[:, :emu.shape[1]]
        bad = np.abs(dev - emu) > 1e-3 * np.maximum(np.abs(emu), 1)
        res = {"stage": a.stage, "device_vs_emulated": row_stats(dev, emu), "max_abs": float(np.abs(dev - emu).max()),
               "mismatch_fraction": float(bad.mean()), "first_mismatch_columns": np.nonzero(bad.any(0))[0][:16].tolist()}
        print(json.dumps(res, indent=1))
        return
    d = x.shape[1]
    y_ref, bx_ref, _ = reference(x, s, *weights(a))
    y, bx = emulate(x, s, P)
    res = {"y_device_vs_fp32": row_stats(dev[:, :d], y_ref), "y_emulated_vs_fp32": row_stats(y, y_ref),
           "y_device_vs_emulated": row_stats(dev[:, :d], y),
           "bx_device_vs_fp32": row_stats(dev[:, d:2 * d], bx_ref), "bx_device_vs_emulated": row_stats(dev[:, d:2 * d], bx),
           "y_max_abs_device_minus_emulated": float(np.abs(dev[:, :d] - y).max()),
           "bx_max_abs_device_minus_emulated": float(np.abs(dev[:, d:2 * d] - bx).max()),
           "y_max_abs": float(np.abs(y_ref).max())}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["prep", "emulate", "inputs", "score"])
    for f in ("--win", "--wout", "--kernel", "--xcal", "--scal", "--x", "--s", "--dir", "--out", "--outputs", "--json"):
        p.add_argument(f)
    p.add_argument("--stage", help="score an intermediate graph (dxcc sconv --until STAGE)")
    p.add_argument("--hr", type=float, default=2.0, help="headroom over the calibration maximum")
    p.add_argument("--k", type=float, default=256.0, help="plane ratio")
    a = p.parse_args()
    {"prep": prep, "emulate": cmd_emulate, "inputs": cmd_inputs, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
