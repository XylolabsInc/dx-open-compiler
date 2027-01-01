#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export resident dispatch graphs and immutable eight-row test inputs for each Ling MoE layer."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    for name in ("dxcc", "kit", "weights", "checks", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    layers = json.loads((args.kit / "export/ling3.json").read_text())["layers"]
    if len(layers) != 24 or "experts" in layers[0]:
        raise ValueError("expected one dense and 23 routed layers")
    graphs = []

    def build(name, *command):
        path = args.out / name
        subprocess.run([args.dxcc, *command, "-o", path], check=True)
        graphs.append(path)

    build("move.dxnn", "resident-move", "--words", "1536")
    build("combine.dxnn", "moe-combine", "--compact")
    with tempfile.TemporaryDirectory() as scratch:
        gate = Path(scratch) / "gate.npy"
        bias = Path(scratch) / "bias.npy"
        for i, layer in enumerate(layers[1:], 1):
            name = f"l{i:02}"
            expert = layer["experts"]
            if expert["bits"] != 4 or expert["graph"] != f"../base/graphs/{name}_experts/experts.dxnn":
                raise ValueError(f"unexpected expert pack for {name}")
            inv, k = np.float32(expert["inv_x"]), np.float32(expert["k"])
            if not (np.isfinite(inv) and inv > 0 and np.isfinite(k) and k > 0):
                raise ValueError("invalid two-plane scales")
            params = np.repeat(np.array([inv, np.float32(1) / inv, k, 0], dtype="<f4"), 16)
            params.tofile(args.out / f"{name}.params")
            x = np.fromfile(args.checks / f"{name}_experts.x.f32", "<f4").reshape(8, 1536)
            if not np.isfinite(x).all():
                raise ValueError("invalid check rows")
            x.tofile(args.out / f"{name}.rows")
            src = args.weights / name
            np.save(gate, np.fromfile(src / "gate.f32", "<f4").reshape(128, 1536))
            np.save(bias, np.fromfile(src / "expert_bias.f32", "<f4").reshape(128))
            build(f"{name}.dxnn", "moe-router", "--compact", "--ids-only", "--scale", "2.5",
                  "--gate", gate, "--bias", bias)
    for action in ("validate", "roundtrip"):
        log = subprocess.run([args.dxcc, action, *graphs], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        print(log.stdout)
        log.check_returncode()
        if "warning:" in log.stdout.lower() or "unverified" in log.stdout.lower():
            raise RuntimeError("review graph diagnostics")


if __name__ == "__main__":
    main()
