# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare dxcc-sim with outputs recorded on a DX-M1, bit for bit (Python stdlib only).

replay_recordings.py MANIFEST.tsv [--sim dxcc-sim] [--jobs N]

Each manifest line has four tab-separated fields: a form name, the graph, a directory with
x_<frame>.bin inputs, and a directory with the y_<frame>.bin files the card returned. Relative
paths start at the manifest. Both directories must hold the same frames. Exit 0 means that every
frame of every graph is identical.
"""

import argparse
import collections
import concurrent.futures
import pathlib
import re
import subprocess
import sys
import tempfile


def frames(directory, prefix):
    found = {}
    for path in directory.iterdir():
        match = re.fullmatch(rf"{prefix}_(\d+)\.bin", path.name)
        if match:
            found[int(match[1])] = path
    return found


def replay(sim, graph, inputs, outputs):
    """Return (frames, compared words, error or None)."""
    want, given = frames(outputs, "y"), frames(inputs, "x")
    if not want:
        return 0, 0, f"no recorded outputs in {outputs}"
    if unpaired := sorted(want.keys() ^ given.keys()):
        return 0, 0, f"frame {unpaired[0]} has no {'input' if unpaired[0] in want else 'recorded output'}"
    words = 0
    with tempfile.TemporaryDirectory() as tmp:
        got_path = pathlib.Path(tmp, "y.bin")
        for frame, path in sorted(want.items()):
            got_path.unlink(missing_ok=True)
            run = subprocess.run([sim, "run", graph, given[frame], got_path], capture_output=True, text=True)
            if run.returncode:
                return frame, words, " ".join(run.stderr.split())
            got, expected = got_path.read_bytes(), path.read_bytes()
            if len(got) != len(expected):
                return frame, words, f"frame {frame}: {len(got)} bytes, the card returned {len(expected)}"
            if got != expected:
                diff = [i for i in range(0, len(got), 4) if got[i : i + 4] != expected[i : i + 4]]
                return frame, words, f"frame {frame}: {len(diff)} of {len(got) // 4} words differ, first {diff[0] // 4}"
            words += len(got) // 4
    return len(want), words, None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=pathlib.Path)
    parser.add_argument("--sim", default="dxcc-sim")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    root = args.manifest.parent
    cases = []
    for number, line in enumerate(args.manifest.read_text().splitlines(), 1):
        if line and not line.startswith("#"):
            fields = line.split("\t")
            if len(fields) != 4:
                parser.error(f"{args.manifest}:{number}: expected 4 tab-separated fields")
            cases.append((fields[0], *(root / field for field in fields[1:])))
    if not cases:
        parser.error("the manifest lists no recordings")
    totals = collections.defaultdict(lambda: [0, 0, 0, 0])
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        results = pool.map(lambda case: replay(args.sim, *case[1:]), cases)
        for (form, graph, *_), (count, words, error) in zip(cases, results):
            total = totals[form]
            total[0] += 1
            total[1] += error is None
            total[2] += count
            total[3] += words
            if error:
                print(f"DIFF {form} {graph}: {error}")
    for form, (graphs, exact, count, words) in sorted(totals.items()):
        print(f"{form}: {exact}/{graphs} graphs exact, {count} frames, {words} words")
    return any(exact != graphs for graphs, exact, *_ in totals.values())


if __name__ == "__main__":
    sys.exit(main())
