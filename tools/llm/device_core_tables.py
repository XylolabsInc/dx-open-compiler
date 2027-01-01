#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export immutable little-endian FP32 tables for the resident device core."""

import argparse
import math
from pathlib import Path
import random
import struct


def rotary_row(width, pos, theta):
    phase = [pos * theta ** (-2 * i / width) for i in range(width // 2)]
    return [math.cos(angle) for angle in phase] + [math.sin(angle) for angle in phase]


def gumbel_rows(width, draws, seed):
    """Python MT19937, open-interval uniform with 32 random bits per lane."""
    rng = random.Random(seed)
    for _ in range(draws):
        yield [-math.log(-math.log((rng.getrandbits(32) + 0.5) / 2**32)) for _ in range(width)]


def causal_rows(capacity, limit):
    for live in range(1, limit + 1):
        yield [1.0] * live + [0.0] * (capacity - live)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="table", required=True)
    rotary = sub.add_parser("rotary")
    rotary.add_argument("--width", required=True, type=int, choices=(64, 128))
    rotary.add_argument("--positions", required=True, type=int)
    rotary.add_argument("--theta", type=float, default=10000.0)
    draws = sub.add_parser("gumbel")
    draws.add_argument("--width", required=True, type=int)
    draws.add_argument("--draws", required=True, type=int)
    draws.add_argument("--seed", required=True, type=int)
    causal = sub.add_parser("causal")
    causal.add_argument("--capacity", required=True, type=int)
    causal.add_argument("--limit", required=True, type=int)
    for cmd in (rotary, draws, causal):
        cmd.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    if args.table == "rotary":
        if args.positions <= 0 or not math.isfinite(args.theta) or args.theta <= 0:
            parser.error("rotary positions and theta must be positive and finite")
        rows = (rotary_row(args.width, pos, args.theta) for pos in range(args.positions))
    elif args.table == "gumbel":
        if args.width <= 0 or args.width % 64 or args.draws <= 0 or not 0 <= args.seed < 2**64:
            parser.error("gumbel requires 64-aligned width, positive draws, and a u64 seed")
        rows = gumbel_rows(args.width, args.draws, args.seed)
    else:
        if not 1 <= args.limit <= args.capacity <= 2048 or args.capacity % 64:
            parser.error("causal requires 64-aligned capacity up to 2048 and limit within capacity")
        rows = causal_rows(args.capacity, args.limit)
    with args.output.open("wb") as out:
        for row in rows:
            out.write(struct.pack(f"<{len(row)}f", *row))


if __name__ == "__main__":
    main()
