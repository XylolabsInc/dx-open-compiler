#!/usr/bin/env python3
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
"""PyTorch FP32 references for the NPU-offload SFU 0xF3 tables.

Writes crates/n40c/tests/data/offload_f3_torch.json. The input codes and
scales mirror n40c-target offload::F3Function and the offload suite's
domain_codes(); the Rust test checks that they agree.

Usage: python3 scripts/offload_f3_ref.py [OUT.json]
"""
import json
import math
import sys

import torch
import torch.nn.functional as F

A16_MIN, A16_MAX = -32768, 32639
N = 16 * 64

FUNCS = {
    # name: (in_scale, out_scale, (lo, hi), fn)
    "silu": (2.0**-11, 2.0**-11, (-16.0, A16_MAX * 2.0**-11), F.silu),
    "gelu_tanh": (2.0**-11, 2.0**-11, (-16.0, A16_MAX * 2.0**-11), lambda x: F.gelu(x, approximate="tanh")),
    "exp": (2.0**-11, 1.0 / A16_MAX, (-16.0, 0.0), torch.exp),
    "rsqrt": (16.0 / A16_MAX, math.sqrt(2.0) / A16_MAX, (1024.0 * (16.0 / A16_MAX), 16.0), torch.rsqrt),
    "reciprocal": (16.0 / A16_MAX, 1.0 / A16_MAX, (2048.0 * (16.0 / A16_MAX), 16.0), torch.reciprocal),
    "square": (2.0**-13, 16.0 / A16_MAX, (-4.0, A16_MAX * 2.0**-13), lambda x: x * x),
}


def codes_for(in_scale, lo, hi):
    c_lo = max(math.ceil(lo / in_scale), A16_MIN)
    c_hi = min(math.floor(hi / in_scale), A16_MAX)
    return [c_lo + (k * (c_hi - c_lo)) // (N - 1) for k in range(N)]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "crates/n40c/tests/data/offload_f3_torch.json"
    result = {"generator": f"scripts/offload_f3_ref.py, torch {torch.__version__}, float32", "functions": {}}
    for name, (in_scale, out_scale, (lo, hi), fn) in FUNCS.items():
        codes = codes_for(in_scale, lo, hi)
        x = [min(max(c * in_scale, lo), hi) for c in codes]
        y = fn(torch.tensor(x, dtype=torch.float64).to(torch.float32))
        assert y.dtype == torch.float32
        result["functions"][name] = {
            "in_scale": in_scale,
            "out_scale": out_scale,
            "domain": [lo, hi],
            "codes": codes,
            "torch_fp32": [float(v) for v in y.tolist()],
        }
    with open(out, "w") as fh:
        json.dump(result, fh, separators=(",", ":"))
        fh.write("\n")


if __name__ == "__main__":
    main()
