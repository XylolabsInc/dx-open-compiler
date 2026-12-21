# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check the `dxcc npu-attn` companion in dxcc-sim (Python stdlib only).

test_npu_attn.py --bin DIR [--heads 16 --kv 8] [--context 256]
DIR holds dxcc and dxcc-sim. The per-head attention graph must equal the `dxcc resident` one, the
staging graph must copy its placeholder row, and every head of the grouped graph must reproduce
the per-head graph's output bit for bit, as must every head of the per-layer graph. The per-head output stays within 2e-3 + 2e-3 * |ref| of FP32
attention (scores up to 16x the unit scale; the maximum error is printed).
"""

import argparse
import hashlib
import math
import random
import struct
import subprocess
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--bin", type=Path, required=True)
ap.add_argument("--heads", type=int, default=16)
ap.add_argument("--kv", type=int, default=8)
ap.add_argument("--context", type=int, default=256)
args = ap.parse_args()
dxcc, sim = (args.bin / "dxcc").resolve(), (args.bin / "dxcc-sim").resolve()
HD, CTX, G = 128, args.context, args.heads // args.kv
rng = random.Random(20261221)
tmp = Path(tempfile.mkdtemp())
(tmp / "pack").mkdir()
(tmp / "pack" / "dims.txt").write_text(
    f"28 2048 6144 {args.heads} {args.kv} 128 151936 8192 2048 1 1e-06 2 151645 151643\n")
for cmd, out in (("npu-attn", "na"), ("resident", "res")):
    subprocess.run([dxcc, cmd, "--pack", tmp / "pack", "--context", str(CTX), "-o", tmp / out],
                   check=True, stdout=subprocess.DEVNULL)
na = tmp / "na"
for graph in sorted(na.glob("*.dxnn")):
    for tool in ("validate", "roundtrip"):
        subprocess.run([dxcc, tool, graph], check=True, stdout=subprocess.DEVNULL)
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for name in ["attention.dxnn", "causal.f32", "move-128.dxnn", f"move-{CTX}.dxnn"]:
    assert digest(na / name) == digest(tmp / "res" / name), name
print(f"attention {digest(na / 'attention.dxnn')} = dxcc resident")


def run(graph, xs):
    src, dst = tmp / "x.bin", tmp / "y.bin"
    src.write_bytes(struct.pack(f"<{len(xs)}f", *xs))
    subprocess.run([sim, "run", graph, src, dst], check=True, stdout=subprocess.DEVNULL)
    b = dst.read_bytes()
    return list(struct.unpack(f"<{len(b) // 4}f", b)), b


n = (args.heads + 2 * args.kv) * HD
y, _ = run(na / f"stage-{n}.dxnn", [rng.gauss(0, 1) for _ in range(n)])
assert y == [(i % 4096) / 64 - 32 for i in range(128)], "stage placeholder"
print(f"stage-{n} copies its placeholder row")

f32 = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
mask_rows = (tmp / "na" / "causal.f32").read_bytes()
worst = 0.0
for live, scale in ((17, 1.5), (CTX, 4.0)):
    qs = [[f32(rng.gauss(0, scale)) for _ in range(HD)] for _ in range(G)]
    k = [[f32(rng.gauss(0, scale)) for _ in range(HD)] for _ in range(CTX)]
    v = [[f32(rng.gauss(0, 1)) for _ in range(HD)] for _ in range(CTX)]
    mask = list(struct.unpack(f"<{CTX}f", mask_rows[4 * CTX * (live - 1):4 * CTX * live]))
    kv = [a for row in k for a in row] + [a for row in v for a in row]
    if G > 1:
        grouped, gbytes = run(na / f"attention-g{G}.dxnn", [a for q in qs for a in q] + mask + kv)
    for h, q in enumerate(qs):
        single, sbytes = run(na / "attention.dxnn", q + mask + kv)
        if G > 1:
            assert gbytes[4 * HD * h:4 * HD * (h + 1)] == sbytes, (live, h)
        s = [math.fsum(a * b for a, b in zip(q, k[j])) / math.sqrt(HD) for j in range(live)]
        m = max(s)
        p = [math.exp(a - m) for a in s]
        z = math.fsum(p)
        want = [math.fsum(p[j] * v[j][d] for j in range(live)) / z for d in range(HD)]
        err = max(abs(a - b) for a, b in zip(single, want))
        assert all(abs(a - b) <= 2e-3 + 2e-3 * abs(b) for a, b in zip(single, want)), (live, h, err)
        worst = max(worst, err)
print(f"attention-g{G}: every head equals the per-head graph; FP32 attention max_abs={worst:.3g}")

# Per-layer graph: [Q, new K and V rows, one unused row, mask, (K_j, V_j) per KV head].
KV = args.kv
staged = [f32(rng.gauss(0, 1)) for _ in range((args.heads + 2 * KV) * HD + HD)]
mask = list(struct.unpack(f"<{CTX}f", mask_rows[4 * CTX * 40:4 * CTX * 41]))
slabs = [[f32(rng.gauss(0, 1.5 if i < CTX * HD else 1)) for i in range(2 * CTX * HD)] for _ in range(KV)]
layer, _ = run(na / "attention-layer.dxnn", staged + mask + [a for slab in slabs for a in slab])
for h in range(args.heads):
    _, single = run(na / "attention.dxnn", staged[h * HD:(h + 1) * HD] + mask + slabs[h // G])
    assert struct.pack(f"<{HD}f", *layer[h * HD:(h + 1) * HD]) == single, ("layer", h)
print(f"attention-layer: every head of {args.heads} equals the per-head graph")
print("NPU_ATTN_OK")
