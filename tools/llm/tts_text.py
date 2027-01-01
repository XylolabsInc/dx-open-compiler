#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Fold the full Qwen3-TTS 0.6B text vocabulary into an immutable FP32 lookup.

The transform is independent for every ID. No request, speaker selection or
conditioning example is read here. Codec rows stay separate for device adds.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np


def export(model, out, dxcc):
    out.mkdir(exist_ok=True, parents=True)
    subprocess.run([dxcc, "ling3-add", "--d", "1024", "-o", out / "add.dxnn"], check=True)
    with model.open("rb") as src:
        header = json.loads(src.read(int.from_bytes(src.read(8), "little")))
        offset = src.tell()

        def read(key, *shape):
            entry = header["talker." + key]
            start, end = entry["data_offsets"]
            if (entry["dtype"] != "BF16" or tuple(entry["shape"]) != shape
                    or end - start != 2 * np.prod(shape) or not 0 <= start < end):
                raise ValueError(f"incorrect geometry for {key}")
            return np.memmap(src, offset=offset + start, dtype="<u2", shape=shape, mode="r")

        def f32(x):
            return (x.astype("<u4") << 16).view("<f4")

        codec = f32(read("model.codec_embedding.weight", 3072, 1024))
        if not np.isfinite(codec).all():
            raise ValueError("nonfinite codec embedding")
        codec.tofile(out / "codec.bin")
        text = read("model.text_embedding.weight", 151936, 2048)
        w1 = f32(read("text_projection.linear_fc1.weight", 2048, 2048))
        b1 = f32(read("text_projection.linear_fc1.bias", 2048))
        w2 = f32(read("text_projection.linear_fc2.weight", 1024, 2048))
        b2 = f32(read("text_projection.linear_fc2.bias", 1024))
        with (out / "text.bin").open("wb") as dst:
            for i in range(0, len(text), 1024):
                a = f32(text[i:i + 1024]) @ w1.T + b1
                x = (a / (1 + np.exp(-a))) @ w2.T + b2
                if not np.isfinite(x).all():
                    raise ValueError(f"nonfinite text projection at batch {i}")
                x.astype("<f4", copy=False).tofile(dst)
    print("text rows=151936 codec rows=3072 width=1024")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("dxcc", type=Path)
    args = ap.parse_args()
    export(args.model, args.out, args.dxcc)
