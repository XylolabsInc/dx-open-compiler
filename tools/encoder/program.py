# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compile straight-line encoder schedules. Offsets count FP32 words.

Only WEIGHT rebindings can address the read-only table segment. Temporaries
are reclaimed at explicit block boundaries. A move uses 64 ignored input
words directly before its destination and writes no scratch.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import struct

import numpy as np

from bank import Bank

TABLE = 1 << 31
NONE = 0xFFFFFFFF
PREDICTED = NONE - 1
FRAME = NONE
STAGE = 64
WORK = 1 << 20


def align(n):
    return ((n + 63) // 64) * 64


@dataclass(frozen=True)
class Row:
    at: int
    n: int

    def part(self, start, n):
        if min(start, n) < 0 or start + n > self.n or (start | n) % 64:
            raise ValueError("unaligned row slice")
        return Row(self.at + start, n)

    def split(self, n):
        return [self.part(i, n) for i in range(0, self.n, n)]


class Program(Bank):
    def __init__(self, root, family, length, vocab=0):
        super().__init__(root)
        self.meta = dict(
            version=1,
            family=family,
            length=length,
            vocab=vocab,
            input=0,
            input_words=0,
            frames=0,
            output=0,
            phase=[],
        )
        self.cursor = self.peak = WORK
        self.tables = (root / "tables.bin").open("wb")
        self.calls = (root / "calls.bin").open("wb")
        self.constants = {}

    def __enter__(self):
        return self

    def __exit__(self, ty, value, trace):
        self.calls.close()
        self.tables.close()
        if ty is None:
            self.meta.update(graphs=self.graphs, workspace=self.peak)
            (self.root / "encoder.json").write_text(json.dumps(self.meta, indent=2) + "\n")

    def alloc(self, n):
        if n < 1 or n % 64:
            raise ValueError(f"invalid row size {n}")
        self.cursor += n
        self.peak = max(self.peak, self.cursor)
        return Row(self.cursor - n, n)

    @contextmanager
    def scratch(self):
        at = self.cursor
        try:
            yield
        finally:
            self.cursor = at

    def features(self, width):
        x = self.alloc(self.meta["length"] * width)
        self.meta.update(input=x.at, input_words=x.n)
        return x.split(width)

    def const(self, data):
        values = np.asarray(data, dtype="<f4").reshape(-1)
        if values.size == 0 or values.size % 64 or not np.isfinite(values).all():
            raise ValueError(f"invalid constant with {values.size} elements")
        key = values.tobytes()
        cached = len(key) <= 131072
        if cached and key in self.constants:
            return self.constants[key]
        row = Row(TABLE + self.tables.tell() // 4, values.size)
        self.tables.write(key)
        if cached:
            self.constants[key] = row
        return row

    def broadcast(self, value, n):
        return self.const(np.full(n, value, np.float32))

    def lookup(self, weights, selectors, scale=1.0):
        vocab, n = weights.shape
        if vocab != self.meta["vocab"]:
            raise ValueError("vocabulary differs from embedding table")
        at = TABLE + self.tables.tell() // 4
        for i in range(0, vocab, 512):
            w = (np.asarray(weights[i : i + 512], dtype=np.float32) * scale).astype("<f2")
            if not np.isfinite(w).all():
                raise ValueError("non-finite FP16 embedding")
            bits = w.view("<u2").astype(np.int32)
            hi = (((bits >> 8) & 127) + 1) * (1 - 2 * (bits >> 15))
            self.tables.write(np.concatenate((hi, (bits & 255) - 128), axis=1).astype(np.int8).tobytes())
        idx = self.graph("embed", n)
        out = []
        for selector in selectors:
            y = self.launch(idx, STAGE, at, selector)
            out.append(self.save(y))
        return out

    def launch(self, idx, at, source=NONE, selector=0, read=0):
        g = self.graphs[idx]
        end = at + g["input"] + g["arena_bytes"] // 4
        if at < 0 or end > (WORK if at < WORK - 64 else self.cursor):
            raise ValueError("graph scratch outside allocated region")
        self.calls.write(struct.pack("<5I", idx, at, source, selector, read))
        return Row(at + g["input"], g["output"])

    def move(self, src, dst, selector=0, read=0):
        if dst.n != src.n or (selector and src.n > 32768):
            raise ValueError("invalid DMA extent")
        for pos in range(0, src.n, 32768):
            n = min(32768, src.n - pos)
            idx = self.graph("move", n)
            self.launch(idx, dst.at + pos - 64, src.at + pos, selector, read)
        return dst

    def save(self, x):
        return self.move(x, self.alloc(x.n))

    def apply(self, idx, inputs, read=0):
        pos = STAGE
        for x in inputs:
            self.move(x, Row(pos, x.n))
            pos += x.n
        if pos - STAGE != self.graphs[idx]["input"]:
            raise ValueError(f"bad inputs to {self.graphs[idx]}")
        return self.launch(idx, STAGE, read=read)

    def op(self, kind, x, *other, scale=1.0, rows=1):
        idx = self.graph(kind, x.n, rows, scale)
        return self.save(self.apply(idx, (x, *other)))

    def mul(self, x, scale):
        return self.op("mul", x, self.broadcast(scale, x.n))

    def mean(self, xs):
        if len(xs) * xs[0].n > WORK // 2:
            # Keep exactly one copy of each valid row. Weight the tail by length.
            chunks = [xs[i : i + 32] for i in range(0, len(xs), 32)]
            parts = [self.mul(self.mean(c), len(c) * len(chunks) / len(xs)) for c in chunks]
            return self.mean(parts)
        return self.op("mean", *xs, rows=len(xs))

    def project(self, key, xs, w, bias=None, *, bits=8):
        n, k = w.shape
        if not xs or any(x.n != k for x in xs):
            raise ValueError(f"{key}: expected a {k}-wide input")
        g = self.graph("linear", k, n, key=key, bits=bits, weights=w)
        pre = self.graph("balance", k)
        post = self.graph("post", n)
        a, b = self.broadcast(1, k), self.broadcast(1, n)
        outputs = []
        for x in xs:
            norm = self.apply(pre, (x, a))
            raw = self.launch(g, norm.at + 64)
            self.move(b, Row(raw.at + n, n))
            self.move(norm.part(0, 64), Row(raw.at + 2 * n, 64))
            y = self.save(self.launch(post, raw.at))
            if bias is not None:
                y = self.op("add", y, self.const(bias))
            outputs.append(y)
        return outputs

    def attention(self, queries, keys, values, heads, kv, scale, masks, relative=None):
        """K/V written once per KV head. No quadratic sequence of K/V copies."""
        d = queries[0].n // heads
        cap = align(len(keys))
        if heads % kv or keys[0].n != kv * d or len(keys) != len(values) or len(queries) != len(masks):
            raise ValueError("invalid grouped attention")
        idx = self.graph("relative" if relative else "attn", d, cap, scale)
        graph = self.graphs[idx]
        out = [self.alloc(heads * d) for _ in queries]
        mask_rows = [self.const(np.pad(m, (0, cap - len(m)), constant_values=-1e6)) for m in masks]
        with self.scratch():
            size = graph["input"] + graph["arena_bytes"] // 4
            # Keep ignored prefix away from other live rows.
            slab = self.alloc(size + 64).part(64, size)
            for h in range(kv):
                for plane, source in enumerate((keys, values)):
                    base = d + cap + plane * cap * d
                    for i, row in enumerate(source):
                        self.move(row.part(h * d, d), slab.part(base + i * d, d))
                    tail = (cap - len(keys)) * d
                    if tail:
                        self.move(self.broadcast(0, tail), slab.part(base + len(keys) * d, tail))
                for j in range(h * heads // kv, (h + 1) * heads // kv):
                    for i, q in enumerate(queries):
                        qh = q.part(j * d, d)
                        if relative:
                            with self.scratch():
                                u, v, r = relative(i, j, qh, cap)
                                self.move(u, slab.part(0, d))
                                off = d + cap + 2 * cap * d
                                self.move(v, slab.part(off, d))
                                self.move(r, slab.part(off + d, cap * d))
                        else:
                            self.move(qh, slab.part(0, d))
                        self.move(mask_rows[i], slab.part(d, cap))
                        result = self.launch(idx, slab.at)
                        self.move(result, out[i].part(j * d, d))
        return out

    def heads(self, xs, d, weight, angles=None):
        """Per-head RMSNorm followed by optional one- or two-axis rotation."""
        gamma = self.const(weight)
        outputs = [self.alloc(x.n) for x in xs]
        with self.scratch():
            for i, x in enumerate(xs):
                for j, head in enumerate(x.split(d)):
                    with self.scratch():
                        y = self.op("rms", head, gamma, scale=1e-6)
                        if angles is not None:
                            angle = angles[i]
                            table = self.const(np.concatenate((np.cos(angle), np.sin(angle)), axis=-1))
                            y = self.op("rope", y, table, rows=len(angle))
                        self.move(y, outputs[i].part(j * d, d))
        return outputs

    def terminal(self, x):
        norm = self.apply(self.graph("balance", x.n), (x, self.broadcast(1, x.n)))
        self.launch(self.graph("l2", x.n), norm.at + 64, read=x.n)
        self.meta["output"] = x.n

    def winner(self, x):
        self.apply(self.graph("winner", x.n), [x], read=1)

    def phase(self):
        self.meta["phase"].append(self.calls.tell() // 20)


def norm(p, xs, gamma):
    weight = p.const(gamma)
    return [p.op("rms", x, weight, scale=1e-6) for x in xs]


def residual(p, xs, ys):
    return [p.op("add", x, y) for x, y in zip(xs, ys, strict=True)]


def replace(p, xs, ys):
    for dst, src in zip(xs, ys, strict=True):
        p.move(src, dst)


def rotary(positions, hd, theta):
    """One or two position coordinates per row. Frequency restarts per axis."""
    positions = np.asarray(positions)
    width = hd // positions.shape[1]
    return positions[..., None] * theta ** (-np.arange(0, width, 2) / width)
