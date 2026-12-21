# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Local FP32 checks at every launch in a small fixture's static program."""

from collections import defaultdict
import struct
import subprocess

import torch
import torch.nn.functional as F

from bank import BIN, quantize
from program import FRAME, NONE, PREDICTED, TABLE, Program


class NumericProgram(Program):
    """Capture test matrices before export. No hooks in the device runner."""

    def __init__(self, *args):
        super().__init__(*args)
        self.matrices = {}
        self.original = {}
        self.checked = False
        self.targets = defaultdict(list)
        self.probes = {}

    def project(self, key, xs, *args, **kwargs):
        rows = super().project(key, xs, *args, **kwargs)
        if self.targets.get(key):
            # Capture the output before the next block recycles the rows.
            self.probes[self.calls.tell() // 20] = (key, rows, self.targets[key].pop(0))
        return rows

    def graph(self, *args, **kwargs):
        index = super().graph(*args, **kwargs)
        if kwargs.get("weights") is not None and index not in self.matrices:
            self.original[index] = torch.as_tensor(kwargs["weights"]).float()
            q, s = quantize(kwargs["weights"], kwargs["bits"])
            self.matrices[index] = (torch.from_numpy(q).float(), torch.from_numpy(s))
        return index

    def reference(self, idx, x, weight):
        graph = self.graphs[idx]
        n, t, scale = (graph[k] for k in ("width", "rows", "scale"))
        a, b = x[:n], x[n : 2 * n]
        match graph["kind"]:
            case "move":
                return torch.frombuffer(weight, dtype=torch.float32)
            case "embed":
                hi, lo = torch.frombuffer(weight, dtype=torch.int8).int().chunk(2)
                bits = ((hi.abs() - 1) << 8) + (lo + 128) + ((hi < 0).int() << 15)
                return bits.short().view(torch.float16).float()
            case "balance":
                z = a * b
                peak = z.abs().max().clamp_min(1e-8)
                return torch.cat([peak.expand(64), z / peak])
            case "linear":
                q, s = self.matrices[idx]
                # The input converter rounds its product to 15 fraction
                # bits before ties-to-even A8 rounding (FORMAT section 4d).
                normalized = (a.view(torch.int32) & -256).view(torch.float32)
                mant, exponent = torch.frexp(127 * normalized)
                code = torch.ldexp((mant * 65536).round(), exponent - 16).round().clamp(-128, 127)
                return (q @ code) * s
            case "post":
                return a * b * x[2 * n]
            case "add":
                return a + b
            case "mul":
                return a * b
            case "clip":
                return a.clamp(b, x[2 * n :])
            case "relu":
                return a.relu()
            case "silu":
                return F.silu(a)
            case "sigmoid":
                return a.sigmoid()
            case "tanh":
                return a.tanh()
            case "gelu_erf":
                return F.gelu(a)
            case "gelu":
                return F.gelu(a, approximate="tanh")
            case "geglu":
                return F.gelu(a, approximate="tanh") * b
            case "swiglu":
                return F.silu(a) * b
            case "glu":
                return F.glu(x, dim=0)
            case "ln":
                return F.layer_norm(a, (n,), b, x[2 * n :], scale)
            case "rms":
                return F.rms_norm(a, (n,), b, scale)
            case "l2":
                return F.normalize(a, dim=0)
            case "mean":
                return x.view(t, n).mean(0)
            case "rope":
                u, v = a.view(t, -1).chunk(2, -1)
                c, s = b.view(t, -1).chunk(2, -1)
                return torch.cat([u * c - v * s, u * s + v * c], -1).flatten()
            case "softmax":
                return a.softmax(0)
            case "attn" | "relative":
                k, v = x[n + t : n + t + 2 * n * t].view(2, t, n)
                score = k @ a
                if graph["kind"] == "relative":
                    q, r = x[n + t + 2 * n * t :].split([n, n * t])
                    score += r.view(t, n) @ q
                return (scale * score + x[n : n + t]).softmax(0) @ v
            case "depthwise":
                taps, coeff, bias = x.view(-1, n).split([t, t, 1])
                return (taps * coeff).sum(0) + bias[0]
            case "winner":
                return (0x40000000 - (a.argmax().int() << 8)).view(torch.float32).expand(64)
            case kind:
                raise ValueError(kind)

    def check_once(self, example):
        if self.checked:
            return
        self.checked = True
        arena = bytearray(4 * self.peak)
        arena.extend((self.root / "tables.bin").read_bytes())
        if not isinstance(example, list):
            at = 4 * self.meta["input"]
            arena[at : at + 4 * self.meta["input_words"]] = example.contiguous().numpy().tobytes()
        paths = [self.root / f"{i}.dxnn" for i in range(len(self.graphs))]
        max_error = defaultdict(float)
        projection_error = 0.0
        calls = (self.root / "calls.bin").read_bytes()
        assert not any(self.targets.values())
        with subprocess.Popen(
            [BIN / "dxcc-sim", "stream", *paths], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as sim:
            for step, (idx, pos, row, selector, _) in enumerate(struct.iter_unpack("<5I", calls), 1):
                g = self.graphs[idx]
                kind = g["kind"]
                at = 4 * pos
                out = at + 4 * g["input"]
                inp = arena[at:out]
                weight = bytearray()
                if row != NONE:
                    # The static RNNT suffix is its first (blank, frame 0) step.
                    use = 0
                    if selector == PREDICTED:
                        use = self.meta["vocab"] - 1
                    elif selector not in (0, FRAME):
                        use = example[selector - 1]
                    size = g["weight_bytes"]
                    base = 4 * ((row & ~TABLE) + (self.peak if row & TABLE else 0)) + size * use
                    weight = arena[base : base + size]
                    inp = bytearray(256)
                sim.stdin.write(struct.pack("<II", idx, len(weight)) + weight + inp)
                sim.stdin.flush()
                data = sim.stdout.read(4 * g["output"])
                assert len(data) == 4 * g["output"]
                arena[out : out + len(data)] = data
                y = torch.frombuffer(bytearray(data), dtype=torch.float32)
                ref = self.reference(idx, torch.frombuffer(inp, dtype=torch.float32), weight)
                if kind == "linear":
                    raw = self.original[idx] @ torch.frombuffer(inp, dtype=torch.float32)
                    projection_error = max(projection_error, float((y - raw).abs().max()))
                if kind in ("move", "embed", "winner"):
                    assert torch.equal(y, ref), (kind, g["name"])
                else:
                    # Padding logits are sentinels. Require them to stay excluded.
                    pad = ref < -1e15
                    assert torch.equal(pad, y < -1e15)
                    if pad.any():
                        y, ref = y[~pad], ref[~pad]
                    if not torch.allclose(y, ref, rtol=0.002, atol=0.002):
                        raise AssertionError((kind, g["name"], (y - ref).abs().max(), y.abs().max()))
                max_error[kind] = max(max_error[kind], float((y - ref).abs().max()))
                if step in self.probes:
                    key, rows, expected = self.probes[step]
                    got = torch.stack(
                        [
                            torch.frombuffer(arena, offset=r.at * 4, count=r.n, dtype=torch.float32)
                            for r in rows
                        ]
                    )
                    expected = expected.reshape(len(rows), -1)
                    got = got[:, : expected.size(1)]
                    error = float((got - expected).abs().max())
                    cosine = float(F.cosine_similarity(got.flatten(), expected.flatten(), dim=0))
                    print(self.meta["family"], key, f"stage max_abs={error:.7g} cos={cosine:.7f}", flush=True)
                    assert cosine > 0.99 and error < 0.15
            sim.stdin.close()
            assert sim.wait() == 0
        assert set(max_error) == {g["kind"] for g in self.graphs}
        print(
            self.meta["family"],
            "local max_abs",
            f"unquantized={projection_error:.7g}",
            *(f"{k}={v:.7g}" for k, v in sorted(max_error.items())),
            flush=True,
        )
