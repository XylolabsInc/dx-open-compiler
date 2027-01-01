#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build and verify simulator byte oracles in the DX-M1 card kit layout."""

import argparse
import hashlib
import math
from pathlib import Path
import struct
import subprocess
import tempfile

from device_core_tables import gumbel_rows, rotary_row


def run(tool, *args):
    result = subprocess.run([tool, *map(str, args)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"{tool} {' '.join(map(str, args))}: {result.stdout}")
    return result.stdout


def pack_words(words):
    return b"".join(struct.pack("<I", word) for word in words)


def check_files(cc, sim, graph):
    for command in ("validate", "roundtrip"):
        report = run(cc, command, graph)
        if "warning" in report.lower():
            raise ValueError(f"{graph.name}: {report}")
    return run(sim, "coverage", graph) + run(sim, "time", "--work", graph)


def move_cases(cc, sim, kit, scratch):
    shapes = [(n, 1, 1) for n in (64, 128, 320, 576, 1024)] + [(64, 3, 5)]
    for words, rows, columns in shapes:
        name = f"move-{words}" if rows == columns == 1 else f"transpose-{rows}x{columns}x{words}"
        blocks = [
            pack_words([0x80000000, 1] + [0x3F800001 + block * words + lane for lane in range(words - 2)])
            for block in range(rows * columns)
        ]
        source = b"".join(blocks)
        expected = b"".join(blocks[row * columns + column] for column in range(columns) for row in range(rows))
        weights = scratch / "weights"
        weights.write_bytes(source)
        graph = kit / "g" / f"{name}.dxnn"
        run(cc, "resident-move", "--words", words, "--rows", rows, "--columns", columns, "--weights", weights, "-o", graph)
        details = check_files(cc, sim, graph)
        frame = kit / "in" / f"{name}.bin"
        frame.write_bytes(bytes(256))
        oracle = kit / "sim" / f"{name}.bin"
        run(sim, "run", graph, frame, oracle)

        # Simulate a rebound source with a different base and different unread input.
        arena = scratch / "arena"
        arena.write_bytes(bytes([0x53]) * 512 + source + bytes([0xA3]) * 256)
        dummy = scratch / "dummy"
        dummy.write_bytes(pack_words([0xC1780001] * 64))
        replay = scratch / "replay"
        run(sim, "run", graph, dummy, replay, "--weights", arena, "--weights-offset", 512)
        actual = oracle.read_bytes()
        if actual != expected or replay.read_bytes() != expected:
            raise ValueError(f"{name}: sim bytes differ from the CPU permutation")
        yield f"{name} {hashlib.sha256(actual).hexdigest()}\n{details}"


def pack_floats(values):
    return struct.pack(f"<{len(values)}f", *values)


def check_vector(cc, sim, kit, scratch, name, command, inputs, reference, *, atol, rtol):
    graph = kit / "g" / f"{name}.dxnn"
    run(cc, *command, "-o", graph)
    details = check_files(cc, sim, graph)
    frame = kit / "in" / f"{name}.bin"
    frame.write_bytes(pack_floats(inputs))
    oracle = kit / "sim" / f"{name}.bin"
    run(sim, "run", graph, frame, oracle)
    alternate = scratch / "input"
    alternate.write_bytes(frame.read_bytes())
    replay = scratch / "replay"
    run(sim, "run", graph, alternate, replay)
    raw = oracle.read_bytes()
    if replay.read_bytes() != raw:
        raise ValueError(f"{name}: standalone runs differ")
    actual = struct.unpack(f"<{len(reference)}f", raw)
    errors = [abs(a - b) for a, b in zip(actual, reference) if b is not None]
    for lane, (a, b) in enumerate(zip(actual, reference)):
        if b is not None and (not math.isfinite(a) or abs(a - b) > atol + rtol * abs(b)):
            raise ValueError(f"{name}: lane {lane} sim {a}, reference {b}, max absolute error {max(errors)}")
    return f"{name} {hashlib.sha256(raw).hexdigest()} max_abs={max(errors):.8g} atol={atol} rtol={rtol}\n{details}"


def vector_cases(cc, sim, kit, scratch):
    def vector(name, op, width, data, ref, atol=0.0, rtol=0.0):
        command = ("resident-vector", op, "--width", width)
        return check_vector(cc, sim, kit, scratch, name, command, data, ref, atol=atol, rtol=rtol)

    for label, magn in (("zero", 0.0), ("small", 2 ** -14), ("unit", 1.0), ("large", 256.0)):
        x = [magn * ((i * 71) % 113 - 56) / 64 for i in range(128)]
        gamma = [0.5 + (i % 7) * 0.125 for i in range(128)]
        scale = scratch / "gamma.npy"
        header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (128,), }"
        header += b" " * ((-len(header) - 11) % 64) + b"\n"
        scale.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + pack_floats(gamma))
        eps = 1e-6
        norm = math.sqrt(math.fsum(value * value for value in x) / 128 + eps)
        ref = [value * gain / norm for value, gain in zip(x, gamma)]
        yield check_vector(
            cc, sim, kit, scratch, f"rmsnorm-{label}",
            ("rmsnorm-graph", "--dim", 128, "--eps", eps, "--gamma", scale),
            x, ref, atol=0.00015, rtol=0.0003,
        )

    for width, pos in ((64, 1), (128, 127)):
        half = width // 2
        x = [((i * 71) % 113 - 56) / 64 for i in range(width)]
        table = rotary_row(width, pos, 10000.0)
        cosine, sine = table[:half], table[half:]
        a, b = x[:half], x[half:]
        ref = [u * c - v * s for u, v, c, s in zip(a, b, cosine, sine)]
        ref += [v * c + u * s for u, v, c, s in zip(a, b, cosine, sine)]
        yield vector(f"rotary-{width}", "rotary", width, x + cosine + sine, ref, 0.00015)

    width = 128
    x = [((i * 71) % 113 - 56) / 64 for i in range(width)]
    y = [((i * 53) % 113 - 56) / 64 for i in range(width)]
    yield vector("dot-128", "dot", width, x + y, [math.fsum(a * b for a, b in zip(x, y))] + [0.0] * 63, 0.0002)
    yield vector("sum-128", "sum", width, x, [math.fsum(x)] + [0.0] * 63)
    extremes = [value / 64 for value in x[:64]] + [-8192.0] * 64
    yield vector("max-128", "max", width, extremes, [max(extremes)] + [None] * 63)
    pattern = [-80.0, -16.001, -16.0, -8.5, -3.9, -1.0, -0.25, -0.01, 0.0, 8.0]
    x = [pattern[i % len(pattern)] for i in range(width)]
    mask = [float(i % 3 != 0) for i in range(width)]
    ref = [m * (math.exp(min(0.0, v)) if v >= -16.0 else 0.0) for v, m in zip(x, mask)]
    yield vector("masked-exp-128", "masked-exp", width, x + mask, ref, 0.0005, 0.001)
    x = [0.0] + [2 ** (11 * i / (width - 2)) for i in range(width - 1)]
    yield vector("reciprocal-128", "reciprocal", width, x, [1.0 / v if v else 0.0 for v in x], 0.0000001, 0.0005)

    for label, shard, ties in (("tie", 68, [68, 70]), ("large-id", 70, [70])):
        vals = [-2.0] * 128
        ids = [63_996.0 + (i % 9) for i in range(128)]
        for i in ties:
            vals[i] = 5.0
        vals[71:] = [99.0] * (128 - 71)
        ref = [0.0] * 64
        ref[16], ref[32] = shard, ids[shard]
        yield vector(f"winner-{label}", "winner", 71, vals + ids, ref)


def draw_cases(cc, sim, kit, scratch):
    width, count, seed, temp = 64, 4, 20270101, 0.75
    rows = list(gumbel_rows(width, count, seed))
    if rows != list(gumbel_rows(width, count, seed)) or len({tuple(row) for row in rows}) != count:
        raise ValueError("draw seed did not reproduce independent rows")
    table = scratch / "draw-table"
    table.write_bytes(b"".join(pack_floats(row) for row in rows))
    logits = [(i - 32) / 64 for i in range(width)]
    for draw in (0, count - 1):
        name = f"draw-{draw}"
        weights = scratch / "draw-weights"
        weights.write_bytes(pack_floats(rows[draw]))
        ref = [score + temp * noise for score, noise in zip(logits, rows[draw])]
        yield check_vector(
            cc, sim, kit, scratch, name, ("resident-draw", weights, "--temperature", temp),
            logits, ref, atol=0.00025, rtol=0.0001,
        )
        rebound = scratch / "rebound"
        graph, frame, oracle = (kit / sub / f"{name}.{ext}" for sub, ext in (("g", "dxnn"), ("in", "bin"), ("sim", "bin")))
        run(sim, "run", graph, frame, rebound, "--weights", table, "--weights-offset", draw * width * 4)
        if rebound.read_bytes() != oracle.read_bytes():
            raise ValueError(f"{name}: rebound draw did not match the baked table row")
    try:
        run(sim, "run", graph, frame, rebound, "--weights", table, "--weights-offset", count * width * 4)
    except ValueError as error:
        if "weight" not in str(error).lower():
            raise
    else:
        raise ValueError("exhausted draw table accepted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--dxcc", default="dxcc")
    parser.add_argument("--dxcc-sim", default="dxcc-sim")
    parser.add_argument("--moves-only", action="store_true")
    args = parser.parse_args()
    args.kit.mkdir(parents=True, exist_ok=True)
    for name in ("g", "in", "sim"):
        (args.kit / name).mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="device-core-") as temp:
        reports = list(move_cases(args.dxcc, args.dxcc_sim, args.kit, Path(temp)))
        if not args.moves_only:
            reports.extend(vector_cases(args.dxcc, args.dxcc_sim, args.kit, Path(temp)))
            reports.extend(draw_cases(args.dxcc, args.dxcc_sim, args.kit, Path(temp)))
    (args.kit / "verification.txt").write_text("\n".join(reports))


if __name__ == "__main__":
    main()
