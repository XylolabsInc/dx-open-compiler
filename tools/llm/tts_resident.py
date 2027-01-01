#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export fixed Qwen3-TTS 0.6B Step A tables and 64-position shared graphs."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dxcc", type=Path)
    ap.add_argument("pack", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    cfg = json.loads((args.pack / "tts.json").read_text())
    for prefix, count in (("talker", 28), ("cp", 5)):
        for key, size in (("layers", count), ("hd", 128), ("dim", 1024), ("heads", 16),
                          ("kv", 8), ("vocab", 3072 if prefix == "talker" else 2048)):
            if cfg[f"{prefix}_{key}"] != size:
                raise ValueError(f"unsupported {prefix} {key}")
    if (cfg["rms_norm_eps"], cfg["rope_theta"], cfg["suppress_start"], cfg["codec_eos_id"],
            cfg["num_code_groups"]) != (1e-6, 1e6, 2048, 2150, 16):
        raise ValueError("unsupported Qwen3-TTS configuration")

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    raw = (args.pack / "host.f32").read_bytes()
    if len(raw) != (33 * 2304 + 2 * 1024) * 4:
        raise ValueError("wrong host tensor size")
    weights = bytearray()
    for i in range(33):
        offset = 4 * (i * 2304 + (1024 if i >= 28 else 0) + 2048)
        weights += raw[offset:offset + 1024]
    if not all(math.isfinite(x) for x, in struct.iter_unpack("<f", weights)):
        raise ValueError("nonfinite Q/K gains")
    (out / "qk.bin").write_bytes(weights)

    def table(name, values):
        (out / (name + ".bin")).write_bytes(b"".join(struct.pack("<f", x) for x in values))

    table("rope", (fn(i * 1e6 ** (-j / 64)) for i in range(64)
                   for fn in (math.cos, math.sin) for j in range(64)))
    table("masks", (float(j <= i) for i in range(64) for j in range(64)))
    # The first two frames cannot end. Subsequent frames allow code 2150.
    table("policy", [1.] * 6144 + [0.] * 2048 + [-1e9] * 1024)
    table("eos", [0. if j == 2150 else -1e9 for j in range(2112, 2176)])
    penalty = struct.unpack("<f", struct.pack("<f", 1.05))[0]
    table("mark", (v for code in range(64) for same, other in
                   ((0., 1.), (0., 1.), (penalty, 0.), (1. / penalty, 0.))
                   for j in range(64) for v in [same if j == code else other]))

    def run(*cmd):
        subprocess.run([args.dxcc, *map(str, cmd)], check=True)

    run("tts-codes", "-o", out)
    run("resident-qk-norm-rotary", "--heads", 16, "--kv-heads", 8, "--head-dim", 128,
        "--eps", 1e-6, "-o", out / "rotate.dxnn")
    run("resident-attention", "--width", 128, "--capacity", 64, "--heads", 16,
        "--kv-heads", 8, "--residual", 1024, "--packed", "-o", out / "attend.dxnn")
    for n in (64, 128, 1024, 3072, 5120, 9216):
        run("resident-move", "--words", n, "-o", out / f"move-{n}.dxnn")
    graphs = sorted(out.glob("*.dxnn"))
    run("validate", *graphs)
    run("roundtrip", *graphs)


if __name__ == "__main__":
    main()
