# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare `dxcc cnn` with reference compiles of cnn_refs.py / vision_refs.py, command word by command word.

    python cnn_golden.py DXCC CASE_DIR... [-v]

Each case directory holds m.onnx, calib.npy and the reference m.dxnn. Our file is written next to it as
ours.dxnn. Words that only place data (DRAM positions, weight-section positions, the command index) and
the float constants of words 17-70 (quantization, clamps, tables) are not compared.
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys

IGNORED = {2, 128, 136, 141, 213, 221, 226, 132, 146, 148, 152, 154, 217} | set(range(17, 71))


def commands(path: str) -> list[tuple[int, ...]]:
    b = open(path, "rb").read()
    hlen = struct.unpack_from("<Q", b, 8)[0]
    hdr = json.loads(b[32:32 + hlen])
    base = hdr["payload_offset"]
    graphs = hdr["data"]["compiled_data"]
    g = next(iter(next(iter(graphs.values())).values()))
    rmap = b[base + g["rmap"]["offset"]: base + g["rmap"]["offset"] + g["rmap"]["size"]]
    return [struct.unpack_from("<240I", rmap, o) for o in range(0, len(rmap), 960)]


def compare(dxcc: str, d: str, verbose: bool) -> tuple[str, str]:
    ours = os.path.join(d, "ours.dxnn")
    r = subprocess.run([dxcc, "cnn", os.path.join(d, "m.onnx"), "--calib", os.path.join(d, "calib.npy"), "-o", ours],
                       capture_output=True, text=True)
    if r.returncode:
        return "UNSUPPORTED", (r.stderr.strip().splitlines() or ["?"])[-1][:150]
    a, b = commands(os.path.join(d, "m.dxnn")), commands(ours)
    if len(a) != len(b):
        return "COUNT", f"reference {len(a)} commands, ours {len(b)}"
    diffs = [f"c{i}.w{w} {x[w]:x}/{y[w]:x}" for i, (x, y) in enumerate(zip(a, b)) for w in range(237)
             if w not in IGNORED and x[w] != y[w]]
    if diffs:
        return "DIFF", f"{len(diffs)}: " + " ".join(diffs[: (200 if verbose else 8)])
    return "MATCH", ""


def main() -> None:
    dxcc, dirs = sys.argv[1], [a for a in sys.argv[2:] if a != "-v"]
    tally: dict[str, int] = {}
    for d in dirs:
        st, msg = compare(dxcc, d, "-v" in sys.argv)
        tally[st] = tally.get(st, 0) + 1
        print(f"{st:11s} {os.path.basename(d.rstrip('/')):34s} {msg}")
    print(json.dumps(tally))


if __name__ == "__main__":
    main()
