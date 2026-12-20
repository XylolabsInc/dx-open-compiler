#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare DXNN command forms, allowing the two documented YOLO cut-graph substitutes.

Usage: python3 tools/cnn/twin_check.py OURS.dxnn REFERENCE.dxnn [--expected-count N]

Like the lane's formcheck.py, this compares forms, not numerical constants, addresses,
command ordering, or whether the graph's computation and inputs are correct. Run a
separate emulator comparison and device validation for those properties.
"""

import argparse
import json
import struct


SKIP = (
    {2, 128, 136, 141, 213, 221, 226, 132, 217, 146, 148, 152, 154, 16, 17, 18, 19, 20, 21, 22, 23}
    | set(range(24, 71))
    | set(range(236, 240))
)


def load(path):
    with open(path, "rb") as f:
        data = f.read()
    # The container starts with a 32-byte prefix followed by a JSON object.
    header, _ = json.JSONDecoder().raw_decode(data[32:].decode("utf-8", errors="replace"))
    compiled = header["data"]["compiled_data"]
    graph = next(iter(next(iter(compiled.values())).values()))
    rmap = graph["rmap"]
    offset = header["payload_offset"] + rmap["offset"]
    size = rmap["size"]
    if size % 960 or offset + size > len(data):
        raise ValueError(f"{path}: invalid command section")
    return [struct.unpack_from("<240I", data, offset + i) for i in range(0, size, 960)]


def key(command):
    return tuple(
        0 if i in SKIP else word & 0x00FFFFFF if i in (100, 185) else word
        for i, word in enumerate(command)
    )


def concat_store(ours, reference):
    if ours[0] not in (0x800, 0x808, 0x2000, 0x2008):
        return False
    a, b = list(key(ours)), list(key(reference))
    changed = False
    for i in (94, 179):
        if a[i] != b[i]:
            # The low half is unchanged; the parent has at least the part's channels.
            if (a[i] & 0xFFFF) != (b[i] & 0xFFFF) or (a[i] >> 16) < (b[i] >> 16):
                return False
            changed = True
            a[i] = b[i]
    return changed and a == b


def compare(ours, refs):
    keys = {key(c) for c in refs}
    strict, byte_input, concat, missing = [], [], [], []
    in_prefix = True
    for i, c in enumerate(ours):
        conversion = c[2] >> 16 == 0 and (
            (c[0] == 0x808 and c[1] == 0x00402000 and c[13] == 0x88 and c[134] >> 28 == 4)
            or c[0] == 0x800
        )
        if not conversion:
            in_prefix = False
        if key(c) in keys:
            strict.append(i)
        elif in_prefix and conversion:
            byte_input.append(i)
        elif any(concat_store(c, ref) for ref in refs):
            concat.append(i)
        else:
            missing.append(i)
    return strict, byte_input, concat, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ours")
    parser.add_argument("reference")
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    ours, refs = load(args.ours), load(args.reference)
    if args.expected_count is not None and len(ours) != args.expected_count:
        parser.error(f"expected {args.expected_count} commands, found {len(ours)}")
    strict, byte_input, concat, missing = compare(ours, refs)
    print(f"strict twins: {len(strict)}/{len(ours)}")
    print(f"accepted byte-input conversion: {len(byte_input)} {byte_input}")
    print(f"accepted concat-part stores: {len(concat)} {concat}")
    print(f"covered: {len(ours) - len(missing)}/{len(ours)}")
    if missing:
        print(f"unmatched commands: {missing}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
