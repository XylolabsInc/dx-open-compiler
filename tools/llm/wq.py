# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Narrow-grid weights for the fused graphs: GPTQ rows on the signed 2-, 4-, 6- or 8-bit grid.

Rewrites the weight rows of a prep directory of ffn2.py or sconv.py onto the signed b-bit grid
(8 bits keeps [-127, 127]; b < 8 uses [-2^(b-1), 2^(b-1) - 1]) with a per-row clipping search
weighted by the Hessian diagonal and GPTQ (activation order, damping 0.01, blocks of 128 columns).
The values stay INT8 in the .npy files; `dxcc ffn2 OUT -o ffn.dxnn --bits B1,B2` (or `dxcc sconv`)
then stores them packed, and the host models of ffn2.py and sconv.py apply unchanged, since a
packed graph computes what its INT8 form computes. The input steps (inv_x, inv_p or inv_z), the
SiLU table and the rest of the configuration come from the source directory. The second layer's
Hessian uses the calibration rows pushed through the already quantized first layer.

    wq.py ffn   --src DIR --w13 W13 --w2 W2 --xcal X --bits B1[,B2] --out DIR [--rtn] [--bias]
                [--smooth-in] [--smooth-down]
    wq.py sconv --src DIR --win WIN --wout WOUT --kernel K --xcal X --scal S --bits B1[,B2] --out DIR
                [--rtn] [--smooth-in] [--smooth-down]

--imp-in / --imp-down take an importance vector per input channel of the first / second layer (FP32
.npy, the mean square input, e.g. from a llama.cpp imatrix via imatrix.py: ffn_gate/ffn_up and
ffn_down entries). It replaces the Hessian diagonal in the clipping search and rescales the GPTQ
Hessian to that diagonal, as `dxcc compile --plus --importance` does.

--smooth-in searches a per-input-channel smoothing vector s (SmoothQuant form, exponent 0.1 to
0.8 or none) for the first layer and writes it as s_in.npy: the host then divides the block input
by s_in before splitting it into planes. --smooth-down does the same for the second layer and
folds it into the first layer's rows (s_down.npy, for reference). --bias (feed-forward blocks)
stores the mean output error over the calibration rows as b13.npy and b2.npy; both planes add
the bias, so the stored value is the correction times k / (k + 1).
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ffn2  # noqa: E402
import sconv  # noqa: E402


def grid(b):
    return (-127, 127) if b == 8 else (-(1 << (b - 1)), (1 << (b - 1)) - 1)


def mse_scale(W, hd, b, steps=32):
    """Per-row step minimizing sum_k H_kk (w - q)^2 over clipping ratios down to 0.8, 0.7, 0.6, 0.5 or 0.45."""
    lo_q, hi_q = grid(b)
    lo = {8: 0.80, 7: 0.70, 6: 0.60, 5: 0.50}.get(b, 0.45)
    amax = W.abs().amax(1).clamp_min(1e-12)
    best_s, best_e = amax / hi_q, None
    for i in range(steps + 1):
        s = amax * (1 - (1 - lo) * i / steps) / hi_q
        q = torch.clamp(torch.round(W / s[:, None]), lo_q, hi_q) * s[:, None]
        e = (((W - q) ** 2) * hd[None, :]).sum(1)
        if best_e is None:
            best_s, best_e = s, e
        else:
            m = e < best_e
            best_s, best_e = torch.where(m, s, best_s), torch.where(m, e, best_e)
    return best_s


def gptq(W, H, s, b, damp=0.01, block=128):
    lo_q, hi_q = grid(b)
    W, H = W.clone(), H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = torch.argsort(torch.diag(H), descending=True)
    W, H = W[:, perm], H[perm][:, perm]
    H += damp * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, W.shape[1], block):
        i2 = min(i1 + block, W.shape[1])
        W1, Hi = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Q1, E1 = torch.zeros_like(W1), torch.zeros_like(W1)
        for i in range(i2 - i1):
            q = torch.clamp(torch.round(W1[:, i] / s), lo_q, hi_q)
            Q1[:, i] = q
            e = (W1[:, i] - q * s) / Hi[i, i]
            W1[:, i:] -= e[:, None] * Hi[i, i:][None, :]
            E1[:, i] = e
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q[:, torch.argsort(perm)]


def with_importance(H, imp):
    """H with its diagonal replaced by imp (scaled to H's mean diagonal), correlations kept."""
    d = torch.from_numpy(np.asarray(imp, np.float64)).clamp_min(0)
    d = d.clamp_min(1e-6 * d.mean())    # down-weight unseen channels instead of removing them
    hd = torch.diag(H)
    d = d * (hd.mean() / d.mean().clamp_min(1e-30))
    r = torch.where(hd > 0, (d / hd.clamp_min(1e-30)).sqrt(), torch.ones_like(hd))
    return H * r[:, None] * r[None, :]


def quant(W, X, b, rtn=False, imp=None):
    """W [N, K] float, X [T, K] calibration rows -> (q int8 [N, K], s float64 [N]) with W ~ q * s.
    imp: optional importance per input channel (see --imp-in)."""
    W = torch.from_numpy(np.asarray(W, np.float64))
    X = torch.from_numpy(np.asarray(X, np.float64))
    H = X.t() @ X / X.shape[0]
    if imp is not None:
        H = with_importance(H, imp)
    s = mse_scale(W, torch.diag(H), b)
    if rtn:
        lo_q, hi_q = grid(b)
        q = torch.clamp(torch.round(W / s[:, None]), lo_q, hi_q)
    else:
        q = gptq(W, H, s, b)
    return q.numpy().astype(np.int8), s.numpy()


def smooth_search(W, X, b, alphas, ntok=1024):
    """Per-input-channel s (W' = W * s, X' = X / s) by SmoothQuant alpha, chosen by the output error of
    the clipped round-to-nearest weights on a row subset. Returns (s, alpha); alpha None keeps s = 1."""
    Wt = torch.from_numpy(np.asarray(W, np.float32))
    Xt = torch.from_numpy(np.asarray(X, np.float32))
    sub = Xt[torch.linspace(0, Xt.shape[0] - 1, min(ntok, Xt.shape[0])).long()]
    Y = sub @ Wt.t()
    xmax = Xt.abs().amax(0).clamp_min(1e-8)
    wmax = Wt.abs().amax(0).clamp_min(1e-8)
    best = None
    for a in [None] + list(alphas):
        sv = torch.ones_like(xmax) if a is None else (xmax ** a / wmax ** (1 - a)).clamp_min(1e-5)
        Ws, Xs = Wt * sv[None, :], sub / sv[None, :]
        H = Xs.t() @ Xs / Xs.shape[0]
        sc = mse_scale(Ws, torch.diag(H), b, steps=8)
        lo_q, hi_q = grid(b)
        q = torch.clamp(torch.round(Ws / sc[:, None]), lo_q, hi_q) * sc[:, None]
        e = ((Xs @ q.t() - Y) ** 2).sum().item()
        if best is None or e < best[0]:
            best = (e, a, sv)
    return best[2].numpy(), best[1]


def bits_of(a):
    b = [int(v) for v in a.bits.split(",")]
    if not b or len(b) > 2 or any(v not in (2, 4, 5, 6, 7, 8) for v in b):
        raise SystemExit(f"--bits takes one or two of 2, 4, 5, 6, 7, 8: {a.bits}")
    return b[0], b[-1]


ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def ffn(a):
    b1, b2 = bits_of(a)
    src, out = Path(a.src), Path(a.out)
    cfg = json.loads((src / "ffn2.json").read_text())
    w13, w2 = np.load(a.w13).astype(np.float32), np.load(a.w2).astype(np.float32)
    xcal = np.load(a.xcal).astype(np.float32)
    f = w13.shape[0] // 2
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    imp_in = np.load(a.imp_in).astype(np.float64).reshape(-1) if a.imp_in else None
    imp_down = np.load(a.imp_down).astype(np.float64).reshape(-1) if a.imp_down else None
    if a.smooth_in:  # the host divides the block input by s_in
        s_in, info["alpha_in"] = smooth_search(w13, xcal, b1, ALPHAS)
        if imp_in is not None:
            imp_in = imp_in / s_in.astype(np.float64) ** 2
        w13, xcal = w13 * s_in[None, :], xcal / s_in[None, :]
        np.save(out / "s_in.npy", s_in.astype(np.float32))
        R_x = float(np.abs(xcal).max()) * cfg["hr"]
        cfg["inv_x"] = float(ffn2.r15(np.float32(127.0 / R_x))[0])
        cfg["range_x"] = R_x
    if a.smooth_down:  # exact: up rows times 1 / s_d, down columns times s_d
        gu0 = xcal.astype(np.float64) @ w13.T.astype(np.float64)
        p0 = ffn2.silu(gu0[:, :f]) * gu0[:, f:]
        s_d, info["alpha_down"] = smooth_search(w2, p0, b2, ALPHAS)
        if imp_down is not None:
            imp_down = imp_down / s_d.astype(np.float64) ** 2
        w13 = w13.copy()
        w13[f:] /= s_d[:, None]
        w2 = w2 * s_d[None, :]
        np.save(out / "s_down.npy", s_d.astype(np.float32))
        pc = p0 / s_d[None, :]
        R_p = float(np.abs(pc).max()) * cfg["hr"]
        cfg["inv_p"] = float(ffn2.r15(np.float32(127.0 / R_p))[0])
        cfg["range_p"] = R_p
    if a.smooth_in or a.smooth_down:  # the transformed weights, the reference for ffn2.py emulate / score
        np.save(out / "w13.npy", w13.astype(np.float32))
        np.save(out / "w2.npy", w2.astype(np.float32))
    q13, sw13 = quant(w13, xcal, b1, a.rtn, imp_in)
    gu = xcal.astype(np.float64) @ (q13.astype(np.float64) * sw13[:, None]).T
    pcal = ffn2.silu(gu[:, :f]) * gu[:, f:]
    q2, sw2 = quant(w2, pcal, b2, a.rtn, imp_down)
    if imp_in is not None or imp_down is not None:
        info["importance"] = [a.imp_in is not None, a.imp_down is not None]
    s13 = sw13 / cfg["inv_x"]
    s13[f:] *= cfg["inv_p"]
    s2 = sw2 / cfg["inv_p"]
    if a.bias:  # mean output error over the calibration rows; each plane adds k / (k + 1) of it
        kk = cfg["k"] / (cfg["k"] + 1.0)
        X64 = xcal.astype(np.float64)
        e13 = (X64 @ (w13.astype(np.float64) - q13.astype(np.float64) * sw13[:, None]).T).mean(0)
        e13[f:] *= cfg["inv_p"]
        p64 = pcal.astype(np.float64)
        e2 = (p64 @ (w2.astype(np.float64) - q2.astype(np.float64) * sw2[:, None]).T).mean(0)
        np.save(out / "b13.npy", (e13 * kk).astype(np.float32))
        np.save(out / "b2.npy", (e2 * kk).astype(np.float32))
        info["bias"] = True
    cfg.update(info)
    np.save(out / "q13.npy", q13)
    np.save(out / "s13.npy", s13.astype(np.float32))
    np.save(out / "q2.npy", q2)
    np.save(out / "s2.npy", s2.astype(np.float32))
    shutil.copy(src / "silu.npy", out / "silu.npy")
    cfg["wbits"] = [b1, b2]
    cfg["wquant"] = "rtn" if a.rtn else "gptq"
    (out / "ffn2.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps({"out": str(out), "bits": [b1, b2], "q13": [int(q13.min()), int(q13.max())],
                      "q2": [int(q2.min()), int(q2.max())], "build": f"dxcc ffn2 {out} --bits {b1},{b2}"}))


def sc(a):
    b1, b2 = bits_of(a)
    src, out = Path(a.src), Path(a.out)
    cfg = json.loads((src / "sconv.json").read_text())
    win, wout = np.load(a.win).astype(np.float32), np.load(a.wout).astype(np.float32)
    kernel = np.load(a.kernel).astype(np.float32)
    xcal, scal = np.load(a.xcal).astype(np.float32), np.load(a.scal).astype(np.float32)
    d = win.shape[1]
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    if a.smooth_in:  # the host divides the operator input by s_in
        s_in, info["alpha_in"] = smooth_search(win, xcal, b1, ALPHAS)
        win, xcal = win * s_in[None, :], xcal / s_in[None, :]
        np.save(out / "s_in.npy", s_in.astype(np.float32))
        R_x = float(np.abs(xcal).max()) * cfg["hr"]
        cfg["inv_x"] = float(sconv.r15(np.float32(127.0 / R_x))[0])
        cfg["range_x"] = R_x
    if a.smooth_down:  # exact: C rows times 1 / s_d, out_proj columns times s_d
        _, _, z0 = sconv.reference(xcal, scal, win, wout, kernel)
        s_d, info["alpha_down"] = smooth_search(wout, z0, b2, ALPHAS)
        win = win.copy()
        win[d:2 * d] /= s_d[:, None]
        wout = wout * s_d[None, :]
        np.save(out / "s_down.npy", s_d.astype(np.float32))
        R_z = float(np.abs(z0 / s_d[None, :]).max()) * cfg["hr"]
        cfg["inv_z"] = float(sconv.r15(np.float32(127.0 / R_z))[0])
        cfg["range_z"] = R_z
    if a.smooth_in or a.smooth_down:
        np.save(out / "win.npy", win.astype(np.float32))
        np.save(out / "wout.npy", wout.astype(np.float32))
    cfg.update(info)
    qin, sw_in = quant(win, xcal, b1, a.rtn)
    win_q = (qin.astype(np.float64) * sw_in[:, None]).astype(np.float32)
    _, _, z = sconv.reference(xcal, scal, win_q, wout, kernel)
    qout, sw_out = quant(wout, z, b2, a.rtn)
    sin = sw_in / cfg["inv_x"]
    sin[d:2 * d] *= cfg["inv_z"]
    sout = sw_out / cfg["inv_z"]
    np.save(out / "qin.npy", qin)
    np.save(out / "sin.npy", sin.astype(np.float32))
    np.save(out / "qout.npy", qout)
    np.save(out / "sout.npy", sout.astype(np.float32))
    shutil.copy(src / "taps.npy", out / "taps.npy")
    cfg["wbits"] = [b1, b2]
    cfg["wquant"] = "rtn" if a.rtn else "gptq"
    (out / "sconv.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps({"out": str(out), "bits": [b1, b2], "qin": [int(qin.min()), int(qin.max())],
                      "qout": [int(qout.min()), int(qout.max())], "build": f"dxcc sconv {out} --bits {b1},{b2}"}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["ffn", "sconv"])
    for k in ("src", "w13", "w2", "win", "wout", "kernel", "xcal", "scal", "out"):
        p.add_argument("--" + k)
    p.add_argument("--bits", default="6", help="width of both layers, or of the first and second layer (B1,B2)")
    p.add_argument("--rtn", action="store_true", help="round to nearest after the clipping search (no GPTQ)")
    p.add_argument("--smooth-in", action="store_true", help="smooth the first layer's input (the host divides by s_in)")
    p.add_argument("--smooth-down", action="store_true", help="smooth the second layer's input (folded into rows)")
    p.add_argument("--bias", action="store_true", help="feed-forward blocks: bias correction in b13 / b2")
    p.add_argument("--imp-in", help="feed-forward blocks: importance of the first layer's inputs (.npy)")
    p.add_argument("--imp-down", help="feed-forward blocks: importance of the second layer's inputs (.npy)")
    a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    {"ffn": ffn, "sconv": sc}[a.cmd](a)


if __name__ == "__main__":
    main()
