#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Verify resident attention against FP64 softmax and export DX-M1 byte oracles."""

import argparse
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import struct
import tempfile

from device_core_kit import check_files, pack_floats, run


@dataclass(frozen=True)
class Shape:
    width: int
    capacity: int
    heads: int = 1
    kv_heads: int = 1
    residual: int = 64
    packed: bool = False

    def args(self):
        options = ("--width", self.width, "--capacity", self.capacity, "--heads", self.heads,
                   "--kv-heads", self.kv_heads, "--residual", self.residual)
        return (*options, "--packed") if self.packed else options


def data(shape, pos, live, pattern):
    d, c, h, g, r = shape.width, shape.capacity, shape.heads, shape.kv_heads, shape.residual
    rng = random.Random(127 * d + c)
    k = [[[rng.randrange(-64, 65) / 64 for _ in range(d)] for _ in range(c)] for _ in range(g)]
    v = [[[rng.randrange(-64, 65) / 64 for _ in range(d)] for _ in range(c)] for _ in range(g)]
    rng = random.Random(1024 + pos)
    q = [[rng.randrange(-64, 65) / 64 for _ in range(d)] for _ in range(h)]
    if pattern == "uniform":
        q = [[0.0] * d for _ in range(h)]
        v[0][next(iter(live))][0] = 1.0
    if pattern == "tail":
        q = [[16.0] * d for _ in range(h)]
        for group in k:
            for i in range(c):
                value = 16.0 if i == 0 else 15.9453125 if i == 1 else -16.0
                group[i] = [value] * d

    residual = [rng.randrange(-64, 65) / 64 for _ in range(r)]
    residual[:2] = [-0.0, 2.0**-149]
    header = pack_floats([x for row in q for x in row]
                         + [x for plane in (k, v) for group in plane for x in group[pos]]
                         + residual)
    mask = pack_floats([float(i in live) for i in range(c)])

    def cache(poison):
        order = ((plane, j, i) for plane in (k, v) for i in range(c) for j in range(g)) if shape.packed else (
            (plane, j, i) for j in range(g) for plane in (k, v) for i in range(c))
        return pack_floats([x for plane, j, i in order
                           for x in ([15.0 if plane is k else -37.0] * d if poison and i not in live else plane[j][i])])

    context = []
    for head, query in enumerate(q):
        group = head // (h // g)
        scores = [math.fsum(a * b for a, b in zip(query, k[group][i])) / math.sqrt(d) for i in live]
        if scores:
            peak = max(scores)
            weights = [math.exp(score - peak) for score in scores]
            denominator = math.fsum(weights)
            context.extend(math.fsum(w * v[group][i][j] for i, w in zip(live, weights)) / denominator for j in range(d))
        else:
            context.extend([0.0] * d)
    return header + mask + cache(False), header + mask + cache(True), context, pack_floats(residual)


def verify(args, scratch, name, shape, graph, *, pos, live, pattern="random", planes=0, control=None):
    kit = args.directory
    frame = kit / "in" / f"{name}.bin"
    oracle = kit / "sim" / f"{name}.bin"
    raw, alternate, reference, residual = data(shape, pos, live, pattern)
    frame.write_bytes(raw)
    replay = scratch / "replay"
    other = scratch / "input"
    other.write_bytes(alternate)
    run(args.dxcc_sim, "run", graph, frame, oracle)
    run(args.dxcc_sim, "run", graph, other, replay)
    actual = oracle.read_bytes()
    if replay.read_bytes() != actual:
        raise ValueError(f"{name}: changing masked K/V rows changed output bytes")
    size = len(reference) * 4
    if actual[size:] != residual:
        raise ValueError(f"{name}: residual changed")
    values = struct.unpack(f"<{len(reference)}f", actual[:size])
    tolerance = (0.001, 0.004, 0.001)[planes]
    error = max(abs(a - b) for a, b in zip(values, reference))
    if any(not math.isfinite(a) for a in values) or error > tolerance:
        raise ValueError(f"{name}: reference max error {error:.8g} exceeds {tolerance}")
    if not live and any(values):
        raise ValueError(f"{name}: empty context has nonzero lanes")
    suffix = ""
    if control is not None:
        baseline = struct.unpack(f"<{len(reference)}f", control[:size])
        delta = max(abs(a - b) for a, b in zip(values, baseline))
        if delta > tolerance:
            raise ValueError(f"{name}: vector control max error {delta:.8g} exceeds {tolerance}")
        suffix = f" vector_delta={delta:.8g}"
    return f"{name} {hashlib.sha256(actual).hexdigest()} live={len(live)} max_abs={error:.8g}{suffix}\n", actual


def cases(args, scratch):
    kit = args.directory
    tts = Shape(128, 64, 16, 8, 1024)
    state = Shape(64, 192, 15, 5, 960)
    for name, shape, rows in [
        ("single", Shape(128, 256), [(str(n), max(0, n - 1), range(n), "random")
                                     for n in (0, 1, 16, 63, 64, 65, 127, 128, 256)]),
        ("tts-head", tts, [(str(n), n - 1, range(n), "random") for n in range(1, 17)]),
        ("tts-packed", Shape(128, 64, 16, 8, 1024, True),
         [(str(n), n - 1, range(n), "random") for n in range(1, 17)]),
        ("full", Shape(64, 192), [("189", 188, range(189), "random"),
                                 ("image", 100, range(96, 192), "random")]),
        ("cross", Shape(64, 192, 3), [("73", 9, range(73), "random"),
                                     ("uniform", 4, range(189), "uniform"),
                                     ("tail", 4, range(189), "tail")]),
        ("statelast", state, [("176", 133, range(176), "random"), ("177", 176, range(177), "random")]),
    ]:
        graph = kit / "g" / f"{name}.dxnn"
        run(args.dxcc, "resident-attention", *shape.args(), "-o", graph)
        yield f"{name}.dxnn\n{check_files(args.dxcc, args.dxcc_sim, graph)}"
        for suffix, pos, live, pattern in rows:
            result, _ = verify(args, scratch, f"{name}-{suffix}", shape, graph, pos=pos, live=live, pattern=pattern)
            yield result
            if name == "tts-packed":
                expected = (kit / "sim" / f"tts-head-{suffix}.bin").read_bytes()
                if (kit / "sim" / f"tts-packed-{suffix}.bin").read_bytes() != expected:
                    raise ValueError(f"TTS cache layouts disagree at position {pos}")
    shape = Shape(64, 192, 3)
    for planes in (1, 2):
        graph = kit / "g" / f"cross-pv{planes}.dxnn"
        run(args.dxcc, "resident-attention", *shape.args(), "--pv-planes", planes, "-o", graph)
        yield f"{graph.name}\n{check_files(args.dxcc, args.dxcc_sim, graph)}"
        for suffix, pos, live, pattern in [(73, 9, range(73), "random"), ("uniform", 4, range(189), "uniform"),
                                            ("tail", 4, range(189), "tail")]:
            control = (kit / "sim" / f"cross-{suffix}.bin").read_bytes()
            result, _ = verify(args, scratch, f"cross-pv{planes}-{suffix}", shape, graph,
                               pos=pos, live=live, pattern=pattern, planes=planes, control=control)
            yield result

    for width in (64, 128, 192, 256, 384, 448, 1024, 1920, 2560, 3072, 5120):
        graph = kit / "g" / f"move-{width}.dxnn"
        source = pack_floats([((i % 65) - 32) / 8 for i in range(width)])
        weights = scratch / "weights"
        weights.write_bytes(source)
        run(args.dxcc, "resident-move", "--words", width, "--weights", weights, "-o", graph)
        report = check_files(args.dxcc, args.dxcc_sim, graph)
        frame = kit / "in" / f"move-{width}.bin"
        oracle = kit / "sim" / f"move-{width}.bin"
        frame.write_bytes(bytes(256))
        run(args.dxcc_sim, "run", graph, frame, oracle)
        weights.write_bytes(bytes(512) + source)
        replay = scratch / "replay"
        run(args.dxcc_sim, "run", graph, frame, replay, "--weights", weights, "--weights-offset", 512)
        if oracle.read_bytes() != source or replay.read_bytes() != source:
            raise ValueError(f"{graph.name}: mover changed source bytes")
        yield f"{graph.name} {hashlib.sha256(source).hexdigest()}\n{report}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dxcc", default="dxcc")
    parser.add_argument("--dxcc-sim", default="dxcc-sim")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for child in ("g", "in", "sim"):
        (args.directory / child).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch, (args.directory / "verification.txt").open("w") as report:
        for details in cases(args, Path(scratch)):
            report.write(details)
            report.flush()


if __name__ == "__main__":
    main()
