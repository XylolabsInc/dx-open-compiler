#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Add runtime-bound device primitives to an existing Ling-3.0-tiny pack.

The output manifest references the unchanged expert tables, checkpoint and
projection graphs by absolute path. Use --graphs when the source manifest's
graphs/ files are stored separately. The optional embedding graph binds one
FP32 row at a time, but this runtime still reserves the whole table. Its
additional residency must fit within the specified DX-M1 budget.
"""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path


PATH_FIELDS = {"checkpoint", "graph", "index", "scales", "spec", "table"}


def rebase_paths(value, base, graphs):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in PATH_FIELDS and isinstance(item, str):
                path = Path(item)
                if graphs is not None and path.parts[:1] == ("graphs",):
                    path = graphs.joinpath(*path.parts[1:])
                result[key] = str((base / path).absolute())
            else:
                result[key] = rebase_paths(item, base, graphs)
        return result
    if isinstance(value, list):
        return [rebase_paths(item, base, graphs) for item in value]
    return value


def export(source, out, dxcc, runtime, graphs, include_embed, max_device_bytes):
    manifest = rebase_paths(json.loads(source.read_text()), source.parent, graphs)
    cfg = json.loads((Path(manifest["checkpoint"]) / "config.json").read_text())
    dim = cfg["hidden_size"]
    if dim != 1536 or cfg["vocab_size"] != 157184:
        raise ValueError("expected the Ling-3.0-tiny projection and head layout")
    ops = {
        "two_plane_encode": ("two-plane", "--d", str(dim)),
        "residual_add": ("add", "--d", str(dim)),
        "plus_balance": ("plus-balance", "--k", "2048"),
        "plus_descale": ("plus-descale", "--n", "16384"),
        "rmsnorm": ("rmsnorm", "--d", str(dim), "--eps", str(cfg["rms_norm_eps"])),
        "argmax": ("argmax", "--vocab", str(cfg["vocab_size"])),
    }
    if include_embed:
        ops["embed"] = ("embed", "--d", str(dim))
    elif "embed" in manifest:
        raise ValueError("source contains an embed graph; use --with-embed to check its residency")

    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "export"
        graph_dir = root / "graphs"
        graph_dir.mkdir(parents=True)
        for key, (op, *args) in ops.items():
            if key == "embed" and "embed" in manifest:
                continue
            path = graph_dir / f"ling3_{op.replace('-', '_')}.dxnn"
            subprocess.run([dxcc, f"ling3-{op}", *args, "-o", path], check=True)
            manifest[key] = {"graph": str(path.relative_to(root))}
        new_manifest = root / "ling3.json"
        new_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        subprocess.run([dxcc, "validate", *sorted(graph_dir.glob("*.dxnn"))], check=True)
        checked = subprocess.run(
            [runtime, "--ling3-plan", new_manifest], check=True, stdout=subprocess.PIPE, text=True,
        ).stdout.strip()
        print(checked)
        total = re.search(r"\btotal_bytes=(\d+)\b", checked)
        if total is None or int(total[1]) > max_device_bytes:
            raise ValueError(f"Ling pack exceeds the {max_device_bytes}-byte budget or has no offline memory plan")
        root.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--graphs", type=lambda path: Path(path).absolute())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-embed", action="store_true")
    parser.add_argument("--max-device-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--dxcc", default="dxcc")
    parser.add_argument("--dx-open-llm", default="dx_open_llm")
    args = parser.parse_args()
    export(args.manifest, args.out, args.dxcc, args.dx_open_llm, args.graphs, args.with_embed, args.max_device_bytes)


if __name__ == "__main__":
    main()
