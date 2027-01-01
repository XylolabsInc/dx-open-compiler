#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export Qwen3-VL vision Step A projection graphs from calibrated preparations.

Use vit.txt and vit_graphs.txt from the fixed-grid vision contract and its
vit_host.f32. Supply a vla_step_a.json and calibrated NPY tensors per graph.
Keep the graph rows from the reference contract. Set the main merger m_fc1
norm_group to the vision width so its four patches are normalized separately.
Calibrate one-plane inputs
for operations with over 64 rows. Fold the patch affine and bias, layer and
merger LayerNorm, and all projection biases into their corresponding graphs.
step_a.txt describes the FP32 row ABI for a Step A vision executor.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from row_step_a import emit_graph


def projection_specs(contract):
    header, *tensors = [line.split() for line in (contract / "vit.txt").read_text().splitlines() if line.strip()]
    model, depth, width, ffn, merge, out, _heads, _patches, *deepstack = header
    if model != "vit" or len(deepstack) != 3:
        raise ValueError("expected the fixed-grid Qwen3-VL vision contract")
    depth, width, ffn, merge, out = map(int, (depth, width, ffn, merge, out))
    if merge != 4 * width:
        raise ValueError("expected four patches per merger input row")
    shapes = {"patch": (1536, width, "patch_embed")}
    for layer in range(depth):
        prefix = f"v{layer:02d}"
        shapes[f"{prefix}_qkv"] = (width, 3 * width, "norm_linear")
        shapes[f"{prefix}_proj"] = (width, width, "linear_residual")
        shapes[f"{prefix}_fc1"] = (width, ffn, "norm_linear")
        shapes[f"{prefix}_fc2"] = (ffn, width, "linear_residual")
    for prefix in ("m", "d0", "d1", "d2"):
        shapes[f"{prefix}_fc1"] = (merge, merge, "norm_linear")
        shapes[f"{prefix}_fc2"] = (merge, out, "linear")

    specs = []
    for line in (contract / "vit_graphs.txt").read_text().splitlines():
        if not line.strip():
            continue
        name, k, n, rows = line.split()
        k, n, rows = map(int, (k, n, rows))
        expected = shapes.pop(name, None)
        if expected is None or expected[:2] != (k, n) or not 1 <= rows <= 128:
            raise ValueError(f"{name}: unexpected graph or invalid geometry {(k, n, rows)}")
        specs.append((name, rows, k, n, expected[2], False))
    if shapes:
        raise ValueError(f"missing vision projections: {', '.join(shapes)}")
    return specs, width, 4 * sum(int(count) for _, count in tensors)


def export(contract, host, prepared, out, dxcc):
    specs, width, host_bytes = projection_specs(contract)
    if host.stat().st_size != host_bytes:
        raise ValueError(f"{host}: expected {host_bytes} bytes")
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "export"
        graphs = root / "graphs"
        graphs.mkdir(parents=True)
        for name in ("vit.txt", "vit_graphs.txt"):
            shutil.copyfile(contract / name, root / name)
        shutil.copyfile(host, root / "vit_host.f32")
        manifest = []
        for spec in specs:
            name, _, k, _, kind, _ = spec
            prep = prepared / name
            cfg = json.loads((prep / "vla_step_a.json").read_text())
            if kind == "norm_linear":
                norm = cfg.get("norm")
                group = width if name == "m_fc1" else k
                if not isinstance(norm, dict) or norm.get("kind") != "layer" or cfg.get("norm_group", k) != group:
                    raise ValueError(f"{name}: expected LayerNorm over {group} channels")
            manifest.append(emit_graph(dxcc, prep, graphs / f"{name}.dxnn", spec))
        (root / "step_a.txt").write_text("".join(manifest))
        subprocess.run([dxcc, "validate", *sorted(graphs.glob("*.dxnn"))], check=True)
        root.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--host", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dxcc", default="dxcc")
    args = parser.parse_args()
    export(args.contract, args.host, args.prepared, args.out, args.dxcc)


if __name__ == "__main__":
    main()
