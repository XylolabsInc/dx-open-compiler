#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""Freeze disjoint token sequences from a local tokenizer before calibration or evaluation."""

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, default=256)
    args = parser.parse_args()
    if args.capacity <= 0:
        parser.error("--capacity must be positive")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    corpus = json.loads(args.corpus.read_text())
    calibration = corpus["calibration"]
    held_out = corpus["held_out"]
    if calibration.keys() & held_out.keys():
        raise ValueError("calibration and held-out names overlap")
    split_tokens = {}
    seen = set()
    for name, split in (("calibration", calibration), ("held_out", held_out)):
        rows = {}
        for key, source in split.items():
            ids = tokenizer.encode(source, add_special_tokens=False).ids[:args.capacity]
            sequence = tuple(ids)
            if not sequence or sequence in seen:
                raise ValueError(f"{name}/{key}: empty or duplicate token sequence")
            seen.add(sequence)
            rows[key] = ids
        split_tokens[name] = rows

    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in split_tokens.items():
        (args.output / f"{name}.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(name, {key: len(ids) for key, ids in rows.items()})


if __name__ == "__main__":
    main()
