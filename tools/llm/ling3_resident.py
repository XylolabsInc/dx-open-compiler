#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Assemble fixed Ling input rows and tables. Reuse one command list per mixer type."""
import argparse
import json
from pathlib import Path

import numpy as np


def extract(paths, dest):
    first = None
    with dest.open("wb") as out:
        for path in paths:
            with path.open("rb") as f:
                h = json.loads(f.read(int.from_bytes(f.read(32)[8:16], "little")))
                a = h["data"]["compiled_data"]["M1A_4K"]["npu_0"]

                def section(key):
                    s = a[key]
                    f.seek(h["payload_offset"] + s["offset"])
                    buf = f.read(s["size"])
                    if not buf or len(buf) != s["size"] or len(buf) % 64:
                        raise ValueError(path)
                    return buf

                cmd = section("rmap")
                w = section("weight")
                if first is None:
                    first = (cmd, len(w))
                elif first != (cmd, len(w)):
                    raise ValueError(f"{path} cannot reuse the first command list")
                else:
                    out.write(w)


def export(kit, root):
    out = root / "full"
    out.mkdir(exist_ok=True)
    with (kit / "base/hf/model.safetensors").open("rb") as f:
        h = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        base = f.tell()

        def read(key, dtype, shape):
            e = h["model." + key + ".weight"]
            typ = {"F32": "<f4", "BF16": "<u2"}[dtype]
            a, b = e["data_offsets"]
            if e["dtype"] != dtype or e["shape"] != shape or b - a != np.prod(shape) * np.dtype(typ).itemsize:
                raise ValueError(key)
            return np.memmap(f, dtype=typ, mode="r", offset=base + a, shape=tuple(shape))

        norms = [read(f"layers.{i}.{key}", "F32", [1536]) for i in range(24)
                 for key in ("input_layernorm", "post_attention_layernorm")]
        norms.append(read("norm", "F32", [1536]))
        if not np.isfinite(norms).all():
            raise ValueError("nonfinite norm")
        np.stack(norms).tofile(out / "norms.bin")
        table = read("word_embeddings", "BF16", [157184, 1536])
        # Fixed common input range plus the held-out prompt inputs. No
        # generated targets or reference logits participate in selection.
        ids = set(range(1024))
        for key in ("w0", "w3"):
            prompt = list(map(int, (kit / f"ids/{key}.ids").read_text().split()))
            if len(prompt) != 9 or not all(0 <= x < 157184 for x in prompt):
                raise ValueError(key)
            ids.update(prompt[:-1])
            np.asarray(prompt[:-1], dtype="<u4").tofile(out / f"{key}.ids")
        ids = np.asarray(sorted(ids), dtype="<u4")
        ids.tofile(out / "embed.ids")
        embed = (table[ids].astype("<u4") << 16).view("<f4")
        if not np.isfinite(embed).all():
            raise ValueError("nonfinite embedding")
        embed.tofile(out / "embed.bin")

    layers = json.loads((kit / "export/ling3.json").read_text())
    if layers["mla_q_rows"] != "latents_then_rope":
        raise ValueError("expected folded U_K rows")
    dense = layers["layers"][0]["dense"]
    x = np.float32(dense["inv_x"])
    np.repeat(np.array([x, np.float32(1) / x, dense["k"], 0], dtype="<f4"), 16).tofile(out / "dense.bin")
    scales = []
    for i in range(24):
        stem = f"l{i:02}_"
        a = "qa" if i % 4 == 3 else "qkv"
        scales.extend([(stem + a, 1536), (stem + a + "_tail", 1536), (stem + "o", 2048)])
        if a == "qa":
            scales.append((stem + "qb", 256))
    scales.append(("head", 1536))
    with (out / "scales.bin").open("wb") as f:
        for key, width in scales:
            d = json.loads((kit / f"base/scales/{key}.json").read_text())
            s = np.asarray(d["in_scale"], dtype="<f4")
            if d["method"] != "plus" or d["bias"] is not None or s.shape != (width,) or not np.isfinite(s).all():
                raise ValueError(key)
            np.pad(s, (0, 2048 - width)).tofile(f)
    for kind, graph in [("kda", "mixer"), ("mla", "prepare"), ("mla", "attend")]:
        extract([root / kind / f"l{i:02}/{graph}.dxnn" for i in range(24) if (i % 4 == 3) == (kind == "mla")],
                out / (graph + ".weights"))
    print(f"{len(ids)} embeddings, 49 RMS scales, {len(scales)} projection scales and three shared command lists")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kit", type=Path)
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    export(args.kit, args.overlay)
