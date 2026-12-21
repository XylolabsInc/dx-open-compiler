# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Research track: MAC-array attention pieces in dxcc-sim (Python stdlib only).

test_mac_attn.py DXCC_SIM QK_GRAPH PV_GRAPH L, with the graphs from `dxcc mac-attn --context L`.
QK runs as an INT8 GEMV over a K cache rebound as its weights and PV as an INT8 GEMV over V transposed,
both in the packed W8 layout. Per-position appends are modelled as the byte writes a device append
would perform, and the result is compared with exact integer dots and with FP attention.
"""
import math, random, struct, subprocess, sys, tempfile
sim, qk_graph, pv_graph, L = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
HD, LANES = 128, 64
rng = random.Random(7)
tmp = tempfile.mkdtemp()


def run(graph, x, blob):
    open(f"{tmp}/x", "wb").write(struct.pack(f"<{len(x)}f", *x))
    open(f"{tmp}/w", "wb").write(blob)
    subprocess.run([sim, "run", graph, f"{tmp}/x", f"{tmp}/y", "--weights", f"{tmp}/w"], check=True, stdout=subprocess.DEVNULL)
    b = open(f"{tmp}/y", "rb").read()
    return struct.unpack(f"<{len(b) // 4}f", b)


class Packed:
    """W8 GEMV weights: n scales, n biases, then codes [group of 64 outputs][input row][lane]."""
    def __init__(self, n, k):
        self.n, self.k, self.nq = n, k, (n + 15) // 16 * 16
        self.blob = bytearray(8 * self.nq + self.nq * k)
        for i in range(n, self.nq):
            struct.pack_into("<f", self.blob, 4 * (self.nq + i), -2.0 ** 31)
    def code_at(self, out, row):
        g, lane = divmod(out, LANES)
        lanes = min(self.nq - g * LANES, LANES)
        return 8 * self.nq + g * self.k * LANES + row * lanes + lane
    def set_scale(self, out, s):
        struct.pack_into("<f", self.blob, 4 * out, s)


def q8(v):
    s = max(abs(a) for a in v) / 127 or 1.0
    return [max(-127, min(127, round(a / s))) for a in v], s


K = Packed(L, HD)       # QK: outputs = positions, inputs = head dimensions
VT = Packed(HD, L)      # PV: outputs = head dimensions, inputs = positions
for d in range(HD):
    VT.set_scale(d, 1.0)
keys, values = [], []
units_k, units_v = set(), set()
live = L - 7
for t in range(live):
    k = [rng.gauss(0, 3) for _ in range(HD)]
    v = [rng.gauss(0, 1) for _ in range(HD)]
    kc, ks = q8(k)
    vc, vs = q8(v)
    keys.append([c * ks for c in kc]); values.append((vc, vs))
    # K append: one byte per head dimension, 64 bytes apart (byte scatter), plus the position's scale.
    for d in range(HD):
        at = K.code_at(t, d); K.blob[at] = kc[d] & 255
        if t == 0: units_k.add(at // 64)
    K.set_scale(t, ks)
    # V append: row t of each 64-output group is 64 contiguous bytes (two 64-byte units at stride L units).
    for d in range(HD):
        at = VT.code_at(d, t); VT.blob[at] = vc[d] & 255
        if t == 0: units_v.add(at // 64)
q = [rng.gauss(0, 2) for _ in range(HD)]
qc, qs = q8(q)
scores = run(qk_graph, [float(c) for c in qc], bytes(K.blob))
exact = [sum(a * b for a, b in zip(qc, kr)) for kr in keys]
err_qk = max(abs(scores[t] - exact[t]) / (1 + abs(exact[t])) for t in range(live))
assert all(scores[t] == 0 for t in range(live, L)), "unwritten positions must score 0"
# softmax on the host here (the SFU forms run on silicon already); fold V row scales, quantise the row
s = [qs * scores[t] / math.sqrt(HD) for t in range(live)]
m = max(s); p = [math.exp(a - m) for a in s]; z = sum(p); p = [a / z for a in p]
pv_in = [p[t] * values[t][1] for t in range(live)] + [0.0] * (L - live)
pc, ps = q8(pv_in)
out = run(pv_graph, [float(c) for c in pc], bytes(VT.blob))
exact_pv = [sum(pc[t] * values[t][0][d] for t in range(live)) for d in range(HD)]
err_pv = max(abs(out[d] - exact_pv[d]) / (1 + abs(exact_pv[d])) for d in range(HD))
ref = [sum(p[t] * values[t][0][d] * values[t][1] for t in range(live)) for d in range(HD)]
deq = [ps * o for o in out]
print(f"L={L} live={live}: QK GEMV vs exact integer dot max_rel={err_qk:.2e}; PV GEMV vs exact max_rel={err_pv:.2e}; "
      f"attention (INT8 q, K, p, V) vs FP p.V max_abs={max(abs(a - b) for a, b in zip(deq, ref)):.2e}; "
      f"one K append writes 1 byte in each of {len(units_k)} units, one V append fills {len(units_v)} whole units")
