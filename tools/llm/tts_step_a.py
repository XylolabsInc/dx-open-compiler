#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export Qwen3-TTS codec-decoder Step A from a calibrated mega-block pack.

The prepared directory contains t00_norm_qkv and cp0_norm_qkv preparations
for dxcc norm-linear, and one directory per replacement head containing
q.npy, s.npy, optional b.npy, and head.json with inv, optional off and bits.
Calibrate the QKV and heads on the raw Step A inputs and fold any per-output
scales into the prepared projections before export.
"""

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def export(pack, source_graphs, prepared, out, dxcc, runtime):
    config = json.loads((pack / "tts.json").read_text())
    talker_layers = config["talker_layers"]
    cp_layers = config["cp_layers"]
    cp_heads = config["num_code_groups"] - 1
    width = config["talker_dim"]
    if width != config["cp_dim"] or min(talker_layers, cp_layers, cp_heads, width) < 1:
        raise ValueError("expected a Step A TTS pack with equal talker and code predictor widths")
    manifest = [line.split() for line in (pack / "graphs.txt").read_text().splitlines() if line.strip()]
    talker_head = talker_layers + 1
    cp_start = talker_head + 1
    cp_head = cp_start + cp_layers + 1
    if len(manifest) != cp_head + cp_heads or any(
        len(row) != 4 or not re.fullmatch(r"[a-zA-Z0-9_-]+", row[0]) for row in manifest
    ):
        raise ValueError("expected a complete mega-block graphs.txt")
    mega = manifest[1:talker_head] + manifest[cp_start + 1:cp_head]
    if any(row[1] != "mega" for row in mega) or len({row[0] for row in manifest}) != len(manifest):
        raise ValueError("invalid or repeated mega-block graph name")
    embed_rows = config["talker_vocab"] + cp_heads * config["cp_vocab"]
    host_floats = sum(config[f"{part}_layers"] * 2 * (width + config[f"{part}_hd"]) + width
                      for part in ("talker", "cp"))
    if (pack / "host.f32").stat().st_size != 4 * host_floats:
        raise ValueError(f"host.f32 must hold {host_floats} floats")

    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "export"
        meta = root / "pack"
        graphs = root / "graphs"
        meta.mkdir(parents=True)
        graphs.mkdir()
        for name in ("tts.json", "graphs.txt", "host.f32"):
            shutil.copyfile(pack / name, meta / name)
        for name, *_ in mega:
            shutil.copyfile(source_graphs / f"{name}.dxnn", graphs / f"{name}.dxnn")
        for name in ("t00_norm_qkv", "cp0_norm_qkv"):
            subprocess.run([dxcc, "norm-linear", prepared / name, "-o", graphs / f"{name}.dxnn"], check=True)
        heads = ["t_head_argmax", *(f"{row[0]}_argmax" for row in manifest[cp_head:])]
        for name in heads:
            src = prepared / name
            params = json.loads((src / "head.json").read_text())
            cmd = [dxcc, "head-argmax", "--dir", src, "--inv", str(params["inv"]),
                   "--off", str(params.get("off", 0.0)), "--bits", str(params.get("bits", 8)),
                   "-o", graphs / f"{name}.dxnn"]
            if name == "t_head_argmax":
                cmd.append("--talker-penalty")
            subprocess.run(cmd, check=True)
        subprocess.run(
            [dxcc, "embed-table", "--bf16", pack / "embed.bf16", "--vocab", str(embed_rows),
             "--dim", str(width), "--with-acc", "--out-dir", graphs],
            check=True,
        )
        subprocess.run([dxcc, "validate", *sorted(graphs.glob("*.dxnn"))], check=True)
        subprocess.run([runtime, "--pack", meta, "--graphs", graphs, "--npu-step-a", "--plan"], check=True)
        root.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--graphs", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dxcc", default="dxcc")
    parser.add_argument("--dx-open-tts", default="dx_open_tts")
    args = parser.parse_args()
    export(args.pack, args.graphs, args.prepared, args.out, args.dxcc, args.dx_open_tts)


if __name__ == "__main__":
    main()
