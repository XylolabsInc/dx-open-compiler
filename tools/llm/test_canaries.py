# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check the resident attention canaries in dxcc-sim against FP32 references (stdlib only).

test_canaries.py --bin DIR [--stage STAGE --g0 G0]
DIR holds dxcc and dxcc-sim. Each canary frame must match an FP32 reference of the intended
operation within 5e-4 + 5e-4 * |reference|. With --stage, also write a silicon stage: graphs/,
in/<graph>/x_<frame>.bin, expect/<graph>/y_<frame>.bin, ORDER.txt and REFERENCE.txt, with the
attention graph of the dx-offload-g0 stage G0 last (its outputs must not change).
"""

import argparse
import math
import random
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--bin", type=Path, required=True)
ap.add_argument("--stage", type=Path)
ap.add_argument("--g0", type=Path)
args = ap.parse_args()
tmp = tempfile.TemporaryDirectory()
stage = (args.stage or Path(tmp.name) / "stage").resolve()
stage.mkdir(parents=True, exist_ok=True)
sim = (args.bin / "dxcc-sim").resolve()
can = Path(tmp.name) / "canaries"
subprocess.run([args.bin / "dxcc", "resident-canaries", "-o", can], check=True, stdout=subprocess.DEVNULL)
rng = random.Random(20261221)
TILE, HD = 2048, 128
notes, order = [], []


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def pack(xs):
    return struct.pack(f"<{len(xs)}f", *xs)


def unpack(b):
    return list(struct.unpack(f"<{len(b) // 4}f", b))


def randn(n, scale=1.0):
    return [f32(rng.gauss(0.0, scale)) for _ in range(n)]


def sq(xs):
    return [x * x for x in xs]


def ref(form, x):
    if form == "f6":
        s = sq(x)
        return s + s[:256] + s[:16] + x[16:64]
    if form == "f9":
        return sq(x[:256]) + sq(x[256:272]) + x[272:320]
    if form == "f2":
        k, v, q, p, z, s = x[:2048], x[2048:4096], x[4096:4224], x[4224:4240], x[4288:4544], x[4544:4560]
        k2, v2, z2 = sq(k), sq(v), sq(z)
        return (k2 + [a * b for a, b in zip(k2, q)] + v2 + [a * b for a, b in zip(v2, p)] + x[4240:4288]
                + z2 + [a * b for a, b in zip(z2, s)] + x[4560:4608])
    if form == "f3":
        k, q, r, ones, peak = x[:2048], x[2048:2176], x[2176:2192], x[2240:2496], x[2496:2512]
        mask = [1.0 if (i // 16) ^ 1 == i % 16 else 0.0 for i in range(256)]
        return ([k[i] * q[i % 128] for i in range(2048)] + [mask[i] * r[i % 16] for i in range(256)]
                + [ones[i] * peak[i % 16] for i in range(256)])
    if form == "f4":
        v, p, s, inv = x[:2048], x[2048:2064], x[2112:2368], x[2368:2384]
        return [v[i] * p[i // 128] for i in range(2048)] + [a * inv[0] for a in s]
    if form == "f5":
        k, q, r = x[:2048], x[2048:2176], x[2176:2192]
        dots = [math.fsum(k[j * 128 + d] * q[d] for d in range(128)) for j in range(16)]
        perms = [r[a ^ bit] for bit in (1, 2, 4, 8) for a in range(16)]
        return dots + perms + x[2192:2240]
    if form == "f7":
        # a single-row REDUCE writes the sum to lane 0 and zeros to lanes 1-15
        return [math.fsum(x)] + [0.0] * 15 + x[16:64]
    if form == "f8":
        return [1.0 / a for a in x[:16]] + x[16:]
    if form == "e16k":
        return [a + b for a, b in zip(x[:16384], x[16384:])]
    raise SystemExit(f"unknown canary {form}")


def inputs(form, frame):
    big = 4.0 if frame else 1.0
    if form == "f6":
        return randn(2048, big)
    if form == "f9":
        return randn(320, big)
    if form == "f2":
        return randn(4608, big)
    if form == "f3":
        return randn(2560, big)
    if form == "f4":
        return randn(2432, big)
    if form == "f5":
        # unit-scale terms: FP24 product rounding stays far below the tolerance even for dots near 0
        return randn(2048) + randn(128) + randn(64)
    if form == "f7":
        # softmax numerators: exp of non-positive scores, at least one entry equal to 1
        e = [f32(math.exp(-abs(rng.gauss(0.0, 3.0 * big)))) for _ in range(256)]
        e[rng.randrange(256)] = 1.0
        return e
    if form == "f8":
        # softmax sums lie in [1, 256]; spread over that range log-uniformly
        return [f32(2.0 ** rng.uniform(0.0, 8.0)) for _ in range(16)] + randn(48)
    if form == "e16k":
        return randn(32768, big)
    raise SystemExit(form)


def run(graph, src, dst):
    subprocess.run([sim, "run", graph, src, dst], check=True, stdout=subprocess.DEVNULL)


for name in (can / "ORDER.txt").read_text().split():
    form = name.removeprefix("canary-")
    graph = stage / "graphs" / f"{name}.dxnn"
    graph.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(can / f"{name}.dxnn", graph)
    for tool in ("validate", "roundtrip"):
        subprocess.run([args.bin / "dxcc", tool, graph], check=True, stdout=subprocess.DEVNULL)
    src, dst = stage / "in" / name, stage / "expect" / name
    src.mkdir(parents=True)
    dst.mkdir(parents=True)
    for i in range(2):
        x = inputs(form, i)
        (src / f"x_{i}.bin").write_bytes(pack(x))
        run(graph, src / f"x_{i}.bin", dst / f"y_{i}.bin")
        y, want = unpack((dst / f"y_{i}.bin").read_bytes()), ref(form, x)
        assert len(y) == len(want), (name, len(y), len(want))
        bad = [j for j, (a, b) in enumerate(zip(y, want)) if not (math.isfinite(a) and abs(a - b) <= 5e-4 + 5e-4 * abs(b))]
        assert not bad, (name, i, bad[:8], [(y[j], want[j]) for j in bad[:4]])
        worst = max(abs(a - b) / (1 + abs(b)) for a, b in zip(y, want))
        exact = sum(a == b for a, b in zip(y, want))
        notes.append(f"{name} frame {i}: dxcc-sim vs FP32 reference n={len(y)} exact={exact} max_err/(1+|ref|)={worst:.3g}")
    order.append(f"{name} 2 tol")

if args.g0:
    # The attention graph last: same bytes, inputs and expected outputs as dx-offload-g0.
    g0 = args.g0.resolve()
    graph = stage / "graphs" / "attention.dxnn"
    shutil.copyfile(g0 / "graphs" / "attention.dxnn", graph)
    src, dst = stage / "in" / "attention", stage / "expect" / "attention"
    shutil.copytree(g0 / "in" / "attention", src)
    dst.mkdir(parents=True)
    for i in range(2):
        run(graph, src / f"x_{i}.bin", dst / f"y_{i}.bin")
        assert (dst / f"y_{i}.bin").read_bytes() == (g0 / "expect" / "attention" / f"y_{i}.bin").read_bytes(), "attention drift"
    notes.append("attention: inputs and dxcc-sim outputs byte-identical to dx-offload-g0; FP32 SDPA check from its REFERENCE.txt:")
    notes += ["  " + line for line in (g0 / "REFERENCE.txt").read_text().splitlines()]
    order.append("attention 2 tol")
if args.stage:
    (stage / "ORDER.txt").write_text("\n".join(order) + "\n")
    (stage / "REFERENCE.txt").write_text("\n".join(notes) + "\n")
print("\n".join(order + notes))
print(f"CANARIES_OK {len(order)}")
