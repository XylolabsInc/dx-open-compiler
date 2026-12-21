# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Emit a bank of single-row graphs, once per kernel or learned projection."""

import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

BIN = Path(os.environ["DXCC_BIN"])


class Bank:
    def __init__(self, root):
        self.root = root
        self.graphs = []
        self.index = {}

    def graph(self, kind, width, rows=1, scale=1., *, key=None, bits=8, weights=None):
        signature = kind, width, rows, scale, key, bits
        if signature in self.index:
            return self.index[signature]
        idx = len(self.graphs)
        path = self.root / f"{idx}.dxnn"
        cmd = [BIN / "dxcc", "encoder", kind, "--width", str(width), "--rows", str(rows),
               "--scale", str(scale), "--bits", str(bits), "-o", path]
        with tempfile.TemporaryDirectory() as tmp:
            if weights is not None:
                codes, scales = quantize(weights, bits)
                q, s = Path(tmp) / "q.npy", Path(tmp) / "s.npy"
                np.save(q, codes)
                np.save(s, scales)
                cmd += ["--codes", q, "--scales", s]
            log = subprocess.check_output(cmd, text=True)
        sizes = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", log)}
        for check in ("validate", "roundtrip"):
            subprocess.run([BIN / "dxcc", check, path], check=True, stdout=subprocess.DEVNULL)
        self.graphs.append(dict(kind=kind, width=width, rows=rows, scale=scale, name=key, **sizes))
        self.index[signature] = idx
        return idx


def quantize(weight, bits):
    """Rowwise symmetric RTN. The projection consumes a peak-balanced vector."""
    weight = np.asarray(weight, dtype=np.float32)
    peak = (1 << (bits-1)) - 1
    step = np.maximum(np.abs(weight).max(axis=1), 1e-12) / peak
    codes = np.clip(np.rint(weight / step[:, None]), -peak, peak).astype(np.int8)
    return codes, step / 127
