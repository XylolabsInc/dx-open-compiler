#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Derive a new resident decoder capacity from an existing calibrated W8 kit."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from device_core_kit import check_files, run
from device_core_qwen3vl_ref import build_and_verify_text_mrope_table, load_qwen3vl_text_config


def retarget(args):
    source = args.source
    manifest = json.loads((source / "manifest.json").read_text())
    capacity = args.capacity
    cfg = load_qwen3vl_text_config(args.model)
    if not 64 <= capacity <= 6144 or capacity % 64:
        raise ValueError("capacity must be divisible by 64 and within 64..6144")
    for key in ("head_dim", "heads", "kv_heads", "width", "vocab", "rope_theta"):
        if manifest[key] != getattr(cfg, key):
            raise ValueError(f"checkpoint and calibrated kit differ in {key}")
    if args.out.exists():
        raise FileExistsError(args.out)
    graphs = manifest["graphs"]
    tables = manifest["tables"]
    unchanged = {p for k, p in graphs.items() if k not in ("attention", "moves") and p}
    unchanged.update(graphs["moves"].values())
    unchanged.update(p for k, p in tables.items() if k not in ("rotary", "causal"))
    unchanged.update(p for p in manifest["weights"].values() if p)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix="qwen3vl-cache-") as directory:
        kit = Path(directory) / "kit"
        for path in sorted(unchanged):
            dst = kit / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(source / path, dst)
        if capacity == manifest["capacity"] == manifest["limit"]:
            for path in (graphs["attention"], tables["rotary"], tables["causal"]):
                os.link(source / path, kit / path)
            shutil.copyfile(source / "manifest.json", kit / "manifest.json")
            kit.rename(args.out)
            return
        attention = kit / graphs["attention"]
        options = ["--packed"] if manifest["packed_kv"] else []
        run(args.dxcc, "resident-attention", "--width", cfg.head_dim, "--capacity", capacity,
            "--heads", cfg.heads, "--kv-heads", cfg.kv_heads, "--residual", cfg.width, *options, "-o", attention)
        reports = [check_files(args.dxcc, args.dxcc_sim, attention)]
        if str(capacity) not in graphs["moves"]:
            path = f"g/move-{capacity}.dxnn"
            run(args.dxcc, "resident-move", "--words", capacity, "-o", kit / path)
            reports.append(check_files(args.dxcc, args.dxcc_sim, kit / path))
            graphs["moves"][str(capacity)] = path
        rotary, _ = build_and_verify_text_mrope_table(cfg, capacity)
        rotary.astype("<f4").tofile(kit / tables["rotary"])
        indices = np.arange(capacity)
        (indices[:, None] >= indices).astype("<f4").tofile(kit / tables["causal"])
        manifest.update(capacity=capacity, limit=capacity)
        manifest.pop("measured_bytes", None)
        (kit / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (kit / "capacity-verification.txt").write_text("\n".join(reports))
        kit.rename(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--dxcc", default="dxcc")
    parser.add_argument("--dxcc-sim", default="dxcc-sim")
    retarget(parser.parse_args())
