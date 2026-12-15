# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Two-plane INT8 gated feed-forward block y = W2 (SiLU(W1 x) * W3 x) as one DX-M1 graph.

Each linear layer reads its input as two INT8 planes, x_hi = step * round(x / step) and the
residual scaled by k, through one two-pixel pass that shares the weights; the outputs combine as
y_hi + y_lo / k. The host splits the graph input; the device splits the down-projection input
(see dxcc's m1a_graph::two_plane_ffn for the command sequence).

    ffn2.py prep     --w13 W13.npy --w2 W2.npy --xcal X.npy --out DIR [--hr 2.0] [--k 256]
    ffn2.py emulate  --dir DIR --w13 W13.npy --w2 W2.npy --x X.npy [--json FILE]
    ffn2.py inputs   --dir DIR --x X.npy --out INPUT_DIR
    ffn2.py score    --dir DIR --w13 W13.npy --w2 W2.npy --x X.npy --outputs OUT_DIR [--json FILE]

With --rows M, inputs, emulate and score treat the block built by `dxcc ffn2 --rows M` (M tokens
per call): the host writes both INT8 planes of each token as blocks of 64 channels over 2M pixels,
and the graph outputs M rows of D (written raw with `--raw-io`).

W13 is [2F, D] (gate rows, then up rows), W2 is [D, F], X holds one input row per token. prep
writes the quantized tensors and the SiLU table that `dxcc ffn2 DIR -o ffn.dxnn` compiles.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def t15(x):
    """Truncate FP32 to 15 mantissa bits (the device's FP24 operands)."""
    return (np.ascontiguousarray(x, np.float32).view(np.uint32) & np.uint32(0xFFFFFF00)).view(np.float32)


def r15(x):
    """Round FP32 to 15 mantissa bits, ties to even."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7F + ((u >> 8) & 1)) & 0xFFFFFF00
    return u.astype(np.uint32).view(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


# --- the SiLU table: 15 breakpoints, 16 lines, fitted minimax segment by segment ----------------

def minimax_line(a, b, n=600):
    """Best uniform linear fit of SiLU on [a, b] (Remez exchange) and its maximum error."""
    xs = np.linspace(a, b, n)
    f = silu(xs)
    ref = [0, n // 2, n - 1]
    m = c = err = 0.0
    for _ in range(60):
        X = xs[ref]
        A = np.stack([X, np.ones(3), np.array([1.0, -1.0, 1.0])], 1)
        m, c, _ = np.linalg.solve(A, f[ref])
        e = f - (m * xs + c)
        j = int(np.argmax(np.abs(e)))
        err = float(np.abs(e[j]))
        if j in ref:
            break
        # single exchange: merge equal-sign neighbors (the larger error stays, so j does), then
        # keep three alternating points around j
        runs = []
        for q in sorted(ref + [j]):
            if runs and np.sign(e[q]) == np.sign(e[runs[-1]]):
                if abs(e[q]) > abs(e[runs[-1]]):
                    runs[-1] = q
            else:
                runs.append(q)
        if len(runs) < 3:
            break
        i = runs.index(j)
        start = min(max(i - 1, 0), len(runs) - 3)
        ref = runs[start:start + 3]
    return m, c, err


def fit_silu(segments=14):
    """Lines 1..14 between b0 and c; x < b0 gives 0 and x >= c gives x (the asymptotes)."""
    def left(eps):  # |silu(x)| <= eps for every x below the returned point
        lo, hi = -40.0, -1.28
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if abs(silu(mid)) <= eps else (lo, mid)
        return lo

    def right(eps):  # |silu(x) - x| <= eps above it
        lo, hi = 1.28, 40.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if abs(silu(mid) - mid) <= eps else (mid, hi)
        return hi

    def greedy(eps):
        a, c = left(eps), right(eps)
        ends, lines = [a], []
        while a < c and len(lines) <= segments:
            lo, hi = a, c
            if minimax_line(a, c)[2] <= eps:
                lo = c
            else:
                for _ in range(40):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if minimax_line(a, mid)[2] <= eps else (lo, mid)
            lines.append(minimax_line(a, lo)[:2])
            ends.append(lo)
            a = lo
        return ends, lines

    lo, hi = 1e-5, 0.05
    for _ in range(30):
        mid = (lo * hi) ** 0.5
        ends, lines = greedy(mid)
        lo, hi = (lo, mid) if len(lines) <= segments else (mid, hi)
    ends, lines = greedy(hi)
    while len(lines) < segments:  # split the widest segment
        i = int(np.argmax(np.diff(ends)))
        mid = (ends[i] + ends[i + 1]) / 2
        ends.insert(i + 1, mid)
        lines[i:i + 1] = [minimax_line(ends[i], mid)[:2], minimax_line(mid, ends[i + 2])[:2]]
    slope = [0.0] + [m for m, _ in lines] + [1.0]
    icpt = [0.0] + [c for _, c in lines] + [0.0]
    table = np.concatenate([ends, slope, icpt]).astype(np.float32)
    table = t15(table)  # the device reads FP24 constants
    return table, hi


def fit_silu_data(g, w, start, sweeps=20):
    """The table fitted to calibration data: breakpoints and lines that minimize the weighted squared
    SiLU error over samples g with weights w (u^2, so the error of SiLU(g) * u counts). The outer
    segments keep the asymptotes 0 and x; a segment with few samples keeps its uniform-error line."""
    o = np.argsort(g)
    g, w = g[o].astype(np.float64), w[o].astype(np.float64)
    sv = silu(g)
    cum = [np.concatenate([[0.0], np.cumsum(v)]) for v in (w, w * g, w * g * g, w * sv, w * g * sv, w * sv * sv)]

    def moments(lo, hi):
        i, j = np.searchsorted(g, [lo, hi], side="left")
        return [c[j] - c[i] for c in cum], j - i

    def line(lo, hi):
        (s0, sg, sgg, ss, sgs, sss), n = moments(lo, hi)
        if n < 32 or s0 <= 0:
            m, c, _ = minimax_line(lo, hi)
        else:
            det = sgg * s0 - sg * sg
            m, c = ((sgs * s0 - sg * ss) / det, (sgg * ss - sg * sgs) / det) if det > 1e-30 else minimax_line(lo, hi)[:2]
        sse = sss - 2 * (m * sgs + c * ss) + m * m * sgg + 2 * m * c * sg + c * c * s0
        return m, c, max(sse, 0.0)

    def outer(lo, hi, slope):  # fixed line y = slope * x
        (s0, sg, sgg, ss, sgs, sss), _ = moments(lo, hi)
        return max(sss - 2 * slope * sgs + slope * slope * sgg, 0.0)

    b = [float(v) for v in start[:15]]
    lo_all, hi_all = float(g[0]) - 1.0, float(g[-1]) + 1.0

    def cost(i, v):  # error of the segments next to breakpoint i when it sits at v
        bb = b[:]
        bb[i] = v
        left = outer(-np.inf, bb[0], 0.0) if i == 0 else line(bb[i - 1], bb[i])[2]
        right = outer(bb[14], np.inf, 1.0) if i == 14 else line(bb[i], bb[i + 1])[2]
        return left + right

    for _ in range(sweeps):
        for i in range(15):
            lo = b[i - 1] if i > 0 else min(lo_all, b[0] - 1.0)
            hi = b[i + 1] if i < 14 else max(hi_all, b[14] + 1.0)
            x0, x1 = lo + 1e-6 * (hi - lo), hi - 1e-6 * (hi - lo)
            r = (5 ** 0.5 - 1) / 2
            c1, c2 = x1 - r * (x1 - x0), x0 + r * (x1 - x0)
            f1, f2 = cost(i, c1), cost(i, c2)
            for _ in range(40):
                if f1 < f2:
                    x1, c2, f2 = c2, c1, f1
                    c1 = x1 - r * (x1 - x0)
                    f1 = cost(i, c1)
                else:
                    x0, c1, f1 = c1, c2, f2
                    c2 = x0 + r * (x1 - x0)
                    f2 = cost(i, c2)
            v = (x0 + x1) / 2
            if cost(i, v) < cost(i, b[i]):
                b[i] = v
    lines = [line(b[i], b[i + 1])[:2] for i in range(14)]
    slope = [0.0] + [m for m, _ in lines] + [1.0]
    icpt = [0.0] + [c for _, c in lines] + [0.0]
    total = outer(-np.inf, b[0], 0.0) + sum(line(b[i], b[i + 1])[2] for i in range(14)) + outer(b[14], np.inf, 1.0)
    return t15(np.concatenate([b, slope, icpt]).astype(np.float32)), total / float(w.sum())


def pwl(x, table):
    br, sl, ic = table[:15], table[15:31], table[31:47]
    seg = np.searchsorted(br, x, side="right")
    return r15(r15(sl[seg] * x) + ic[seg])


# --- quantization and the device model --------------------------------------------------------

def rtn_rows(w):
    s = np.maximum(np.abs(w).max(1), 1e-12) / 127.0
    return np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8), s.astype(np.float32)


def ffn_fp32(x, w13, w2):
    f = w13.shape[0] // 2
    gu = x.astype(np.float64) @ w13.T.astype(np.float64)
    return (silu(gu[:, :f]) * gu[:, f:]) @ w2.T.astype(np.float64)


def load_dir(d, rows=None):
    d = Path(d)
    P = {k: np.load(d / f"{k}.npy") for k in ("q13", "s13", "q2", "s2", "silu")}
    for k in ("b13", "b2"):  # optional per-row biases (prefix B, added by each plane)
        if (d / f"{k}.npy").exists():
            P[k] = np.load(d / f"{k}.npy").astype(np.float32)
    P.update(json.loads((d / "ffn2.json").read_text()))
    P["rows"] = rows
    return P


def split_host(x, inv_x, k):
    """Host side: [x_hi, k * (x - x_hi)] with x_hi on the grid of 1 / inv_x."""
    x = x.astype(np.float32)
    qh = np.clip(np.rint(x * np.float32(inv_x)), -127, 127).astype(np.float32)
    xh = qh / np.float32(inv_x)
    return np.concatenate([xh, np.float32(k) * (x - xh)], 1).astype(np.float32)


def host_planes(x, inv_x, k):
    """Both INT8 planes of x as the device splits them: xs = x inv_x, q_hi = round(xs),
    q_lo = round(k (xs - q_hi)) (inputs truncated and results rounded to 15 mantissa bits)."""
    xs = r15(t15(x) * np.float32(inv_x))
    q_hi = np.clip(np.rint(xs), -128, 127)
    q_lo = np.clip(np.rint(r15(np.float32(k) * r15(xs - q_hi))), -128, 127)
    return q_hi, q_lo


def blocks(q_hi, q_lo):
    """Input bytes of a --rows graph: the planes of M tokens as INT8 blocks [D / 64][2M][64]
    (pixel p < M: plane 0 of token p, p >= M: plane 1 of token p - M)."""
    q = np.concatenate([q_hi, q_lo], 0).astype(np.int8)  # [2M][D]
    return np.ascontiguousarray(q.reshape(len(q), -1, 64).transpose(1, 0, 2))


def convert(x, inv):
    return np.clip(np.rint(r15(t15(x) * np.float32(inv))), -128, 127)


def linear(q_in, q_w, s, b=None):
    acc = r15((q_in.astype(np.float64) @ q_w.T.astype(np.float64)).astype(np.float32))
    y = r15(t15(s)[None, :] * acc)
    return y if b is None else r15(y + t15(b)[None, :])


def emulate(x, P, exact_silu=False, stages=False):
    """The graph's arithmetic, command by command (FP24 rounding as measured for linear layers).
    With stages=True, also the intermediates that `dxcc ffn2 --until STAGE` outputs."""
    k, d = np.float32(P["k"]), x.shape[1]
    f = P["q13"].shape[0] // 2
    if P.get("device_split") or P.get("rows"):  # split on the device, or by the host the same way
        q_hi, q_lo = host_planes(x, P["inv_x"], k)
    else:
        xin = convert(split_host(x, P["inv_x"], k), P["inv_x"])
        q_hi, q_lo = xin[:, :d], xin[:, d:]
    b13, b2 = P.get("b13"), P.get("b2")
    gu_hi, gu_lo = linear(q_hi, P["q13"], P["s13"], b13), linear(q_lo, P["q13"], P["s13"], b13)
    gu = r15(gu_hi + r15(gu_lo * np.float32(1 / k)))
    g, u = gu[:, :f], gu[:, f:]
    sg = r15(silu(g.astype(np.float64)).astype(np.float32)) if exact_silu else pwl(g, P["silu"])
    p = r15(sg * u)
    ph = np.clip(np.rint(p), -128, 127)
    r = r15(p - ph)
    pl = np.clip(np.rint(r15(k * r)), -128, 127)
    parts = 1 if P.get("rows") else int(P.get("down_split", 1) or 1)
    if parts > 1:  # one linear layer per K slice, the slices summed in FP32 (FP24 rounding) in order
        kp = f // parts
        y_hi = y_lo = None
        for j in range(parts):
            q2j = P["q2"][:, j * kp:(j + 1) * kp]
            bj = b2 if j == 0 else None  # the bias rides on the first slice
            h, lo = linear(ph[:, j * kp:(j + 1) * kp], q2j, P["s2"], bj), linear(pl[:, j * kp:(j + 1) * kp], q2j, P["s2"], bj)
            y_hi, y_lo = (h, lo) if y_hi is None else (r15(y_hi + h), r15(y_lo + lo))
    else:
        y_hi, y_lo = linear(ph, P["q2"], P["s2"], b2), linear(pl, P["q2"], P["s2"], b2)
    y = r15(y_hi + r15(y_lo * np.float32(1 / k)))
    if not stages:
        return y
    cat = lambda a, b: np.concatenate([a, b], 1)
    # the down projection reads its planes interleaved every 64 channels
    planes = np.stack([ph.reshape(len(ph), -1, 64), pl.reshape(len(pl), -1, 64)], 2).reshape(len(ph), -1)
    xplanes = np.stack([q_hi.reshape(len(q_hi), -1, 64), q_lo.reshape(len(q_lo), -1, 64)], 2).reshape(len(q_hi), -1)
    if P.get("rows"):  # one frame of M tokens: row blocks, flattened
        flat = lambda *a: np.concatenate([v.reshape(-1) for v in a])[None, :]
        return {"gate-up": flat(gu_hi[:, :f], gu_lo[:, :f], gu_hi[:, f:], gu_lo[:, f:]), "product": flat(p),
                "down": flat(y_hi, y_lo), "out": flat(y)}
    return {"x-planes": xplanes, "gate-up": cat(gu_hi, gu_lo), "combined": gu, "silu": sg, "product": p, "planes": planes,
            "down": cat(y_hi, y_lo), "out": y}


def row_stats(y, ref):
    y, ref = y.astype(np.float64), ref.astype(np.float64)
    cos = (y * ref).sum(1) / np.maximum(np.linalg.norm(y, axis=1) * np.linalg.norm(ref, axis=1), 1e-30)
    rel = np.linalg.norm(y - ref, axis=1) / np.maximum(np.linalg.norm(ref, axis=1), 1e-30)
    return {"rows": int(len(cos)), "cos_mean": float(cos.mean()), "cos_p5": float(np.percentile(cos, 5)),
            "cos_p1": float(np.percentile(cos, 1)), "cos_min": float(cos.min()), "rel_l2_mean": float(rel.mean())}


# --- commands -----------------------------------------------------------------------------------

def prep(a):
    w13, w2, xcal = np.load(a.w13).astype(np.float32), np.load(a.w2).astype(np.float32), np.load(a.xcal).astype(np.float32)
    f = w13.shape[0] // 2
    gu = xcal.astype(np.float64) @ w13.T.astype(np.float64)
    pcal = silu(gu[:, :f]) * gu[:, f:]
    R_x, R_p = float(np.abs(xcal).max()) * a.hr, float(np.abs(pcal).max()) * a.hr
    inv_x = float(r15(np.float32(127.0 / R_x))[0])
    inv_p = float(r15(np.float32(127.0 / R_p))[0])
    q13, sw13 = rtn_rows(w13)
    s13 = (sw13.astype(np.float64) / inv_x)
    s13[f:] *= inv_p  # the up rows carry the step of the down-projection input
    q2, sw2 = rtn_rows(w2)
    s2 = sw2.astype(np.float64) / inv_p
    table, err = fit_silu()
    if a.silu == "data":  # weighted by the calibration gate values and the up values they multiply
        # plus a uniform share over [-16, 16] so that values the calibration rows miss stay bounded
        g, w = gu[:, :f].ravel(), (gu[:, f:] ** 2).ravel()
        gx = np.linspace(-16, 16, 200001)
        wx = np.full(gx.shape, a.silu_uniform * w.sum() / len(gx))
        table, wmse = fit_silu_data(np.concatenate([g, gx]), np.concatenate([w, wx]), table)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "q13.npy", q13)
    np.save(out / "s13.npy", s13.astype(np.float32))
    np.save(out / "q2.npy", q2)
    np.save(out / "s2.npy", s2.astype(np.float32))
    np.save(out / "silu.npy", table)
    cfg = {"k": a.k, "inv_x": inv_x, "inv_p": inv_p, "hr": a.hr, "range_x": R_x, "range_p": R_p,
           "silu_max_error": err, "d": int(w13.shape[1]), "f": int(f), "device_split": a.device_split,
           "down_split": a.down_split}
    (out / "ffn2.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg))


def cmd_emulate(a):
    P = load_dir(a.dir, a.rows)
    x = np.load(a.x).astype(np.float32)
    ref = ffn_fp32(x, np.load(a.w13), np.load(a.w2))
    res = {"emulated": row_stats(emulate(x, P), ref), "emulated_exact_silu": row_stats(emulate(x, P, True), ref)}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def frames(x, rows):
    """Frames of `rows` tokens (whole frames only)."""
    return [x[i:i + rows] for i in range(0, len(x) - rows + 1, rows)]


def cmd_inputs(a):
    P = load_dir(a.dir, a.rows)
    x = np.load(a.x).astype(np.float32)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.rows:
        fr = frames(x, a.rows)
        for i, xf in enumerate(fr):
            blocks(*host_planes(xf, P["inv_x"], P["k"])).tofile(out / f"x_{i}.bin")
        print(f"{len(fr)} frames of {a.rows} tokens ({2 * a.rows * x.shape[1]} bytes) in {out}")
        return
    xs = x if P.get("device_split") else split_host(x, P["inv_x"], P["k"])
    for i, row in enumerate(xs):
        row.astype("<f4").tofile(out / f"x_{i}.bin")
    print(f"{len(xs)} frames of {xs.shape[1]} values in {out}")


def cmd_score(a):
    P = load_dir(a.dir, a.rows)
    x = np.load(a.x).astype(np.float32)
    if a.rows:  # one output file per frame of M tokens: rows [M][D] (or the stage's row blocks)
        fr = frames(x, a.rows)
        stage = a.stage or "out"
        emu = np.concatenate([emulate(xf, P, stages=True)[stage] for xf in fr])
        dev = np.stack([np.fromfile(Path(a.outputs) / f"y_{i}.bin", "<f4") for i in range(len(fr))])
        if stage == "out":
            emu, dev = emu.reshape(-1, x.shape[1]), dev.reshape(-1, x.shape[1])
        bad = np.abs(dev - emu) > 1e-3 * np.maximum(np.abs(emu), 1)
        res = {"stage": stage, "frames": len(fr), "device_vs_emulated": row_stats(dev, emu),
               "max_abs": float(np.abs(dev - emu).max()), "mismatch_fraction": float(bad.mean())}
        if stage == "out":
            xr = np.concatenate(fr)
            ref = ffn_fp32(xr, np.load(a.w13), np.load(a.w2)) if a.w13 else None
            if ref is not None:
                res["device_vs_fp32"], res["emulated_vs_fp32"] = row_stats(dev, ref), row_stats(emu, ref)
        print(json.dumps(res, indent=1))
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1))
        return
    if a.stage:  # an intermediate (dxcc ffn2 --until STAGE) against the emulator only
        emu = emulate(x, P, stages=True)[a.stage]
        dev = np.stack([np.fromfile(Path(a.outputs) / f"y_{i}.bin", "<f4") for i in range(len(x))])[:, :emu.shape[1]]
        bad = np.abs(dev - emu) > 1e-3 * np.maximum(np.abs(emu), 1)
        res = {"stage": a.stage, "device_vs_emulated": row_stats(dev, emu), "max_abs": float(np.abs(dev - emu).max()),
               "mismatch_fraction": float(bad.mean()), "first_mismatch_columns": np.nonzero(bad.any(0))[0][:16].tolist(),
               "device_row0": dev[0, :6].tolist(), "emulated_row0": emu[0, :6].tolist()}
        print(json.dumps(res, indent=1))
        return
    d = x.shape[1]
    ref = ffn_fp32(x, np.load(a.w13), np.load(a.w2))
    emu = emulate(x, P)
    dev = np.stack([np.fromfile(Path(a.outputs) / f"y_{i}.bin", "<f4")[:d] for i in range(len(x))])
    res = {"device_vs_fp32": row_stats(dev, ref), "emulated_vs_fp32": row_stats(emu, ref),
           "device_vs_emulated": row_stats(dev, emu),
           "device_emulated_max_abs": float(np.abs(dev - emu).max()), "output_max_abs": float(np.abs(ref).max())}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["prep", "emulate", "inputs", "score"])
    p.add_argument("--w13")
    p.add_argument("--w2")
    p.add_argument("--xcal")
    p.add_argument("--x")
    p.add_argument("--dir")
    p.add_argument("--out")
    p.add_argument("--outputs")
    p.add_argument("--json")
    p.add_argument("--stage", help="score an intermediate graph (dxcc ffn2 --until STAGE)")
    p.add_argument("--hr", type=float, default=2.0, help="headroom over the calibration maximum")
    p.add_argument("--k", type=float, default=256.0, help="plane ratio")
    p.add_argument("--silu", choices=["uniform", "data"], default="data",
                   help="SiLU table: uniform error over the line, or fitted to the calibration gate values")
    p.add_argument("--device-split", action="store_true", help="the graph splits x itself (input [1, D])")
    p.add_argument("--down-split", type=int, default=1, help="K slices of the down projection (dxcc linear_split)")
    p.add_argument("--silu-uniform", type=float, default=0.1, help="share of a uniform [-16, 16] term in the data fit")
    p.add_argument("--rows", type=int, help="tokens per call of a block built with dxcc ffn2 --rows")
    a = p.parse_args()
    {"prep": prep, "emulate": cmd_emulate, "inputs": cmd_inputs, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
