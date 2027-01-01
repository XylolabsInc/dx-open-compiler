#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build the SmolVLA Step A pack from calibrated row-graph preparations.

Use an existing SmolVLA pack's vla.txt, prefill.txt, host.f32 and token_embed.bf16.
Provide a directory per operation with vla_step_a.json and NPY tensors for
dxcc vla-step-a. The calibrated vision_connector must include the image gain.
A fused <layer>_ffn preparation replaces that layer's up and down preparations.
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from row_step_a import emit_graph


def records(path):
    for line in path.read_text().splitlines():
        if row := line.partition("#")[0].split():
            yield row


def geometry(pack, prepared, config):
    if config["model"] != ["smolvla"]:
        raise ValueError("expected a SmolVLA pack")
    _, _, _, state_pad, *_ = map(int, config["features"])
    width = int(config["prefix"][0])
    last_vision = f"vision_{int(config['vision'][2]) - 1:02d}_"
    projections = {}
    for name, _, rows, k, n, _ in records(pack / "prefill.txt"):
        if not re.fullmatch(r"[a-z0-9_]+", name) or name in projections:
            raise ValueError(f"invalid or duplicate prefill op {name}")
        projections[name] = tuple(map(int, (rows, k, n)))
    projections["state_proj"] = (1, state_pad, width)

    seen_fused = set()
    for name, (rows, k, n) in projections.items():
        layer, _, suffix = name.rpartition("_")
        if suffix in ("up", "down") and (prepared / f"{layer}_ffn" / "vla_step_a.json").is_file():
            if layer not in seen_fused:
                seen_fused.add(layer)
                if f"{layer}_up" not in projections or f"{layer}_down" not in projections:
                    raise ValueError(f"missing reference FFN projections for {layer}")
                rows, k, _ = projections[f"{layer}_up"]
                yield f"{layer}_ffn", rows, k, k, "norm_ffn_residual", layer + "_" == last_vision
            continue
        if name == "vision_patch":
            kind = "patch_embed"
        elif name == "state_proj":
            kind = "state_proj"
        elif name == "action_out" or suffix in ("qkv", "q", "up"):
            kind = "norm_linear"
        elif suffix in ("o", "down"):
            kind = "linear_residual"
        else:
            kind = "linear"
        yield name, rows, k, n, kind, name == last_vision + "down"


def export(pack, prepared, out, dxcc):
    config = {key: fields for key, *fields in records(pack / "vla.txt")}
    specs = list(geometry(pack, prepared, config))
    vocab = config["features"][0]
    width = config["prefix"][0]
    text_gain = config["embedding"][1]
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "export"
        meta = root / "pack"
        graphs = root / "graphs"
        meta.mkdir(parents=True)
        graphs.mkdir()
        for name in ("vla.txt", "host.f32", "token_embed.bf16"):
            shutil.copyfile(pack / name, meta / name)
        manifest = [emit_graph(dxcc, prepared / spec[0], graphs / f"{spec[0]}.dxnn", spec) for spec in specs]
        (meta / "step_a.txt").write_text("".join(manifest))
        subprocess.run(
            [dxcc, "embed-table", "--bf16", meta / "token_embed.bf16", "--vocab", vocab,
             "--dim", width, "--scale", text_gain, "--out-dir", graphs],
            check=True,
        )
        subprocess.run([dxcc, "validate", *sorted(graphs.glob("*.dxnn"))], check=True)
        with (root / "SHA256SUMS").open("w") as sums:
            for path in sorted([*meta.iterdir(), *graphs.iterdir()]):
                with path.open("rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                sums.write(f"{digest}  {path.relative_to(root)}\n")
        root.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dxcc", default="dxcc")
    args = parser.parse_args()
    export(args.pack, args.prepared, args.out, args.dxcc)


if __name__ == "__main__":
    main()
