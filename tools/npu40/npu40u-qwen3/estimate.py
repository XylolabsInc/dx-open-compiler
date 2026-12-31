#!/usr/bin/env python3
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
"""Calculated 28-layer decode counts from the two-layer simulator replays."""

import json
from pathlib import Path
import sys

N = 28
T = 1024
RTT_US = (50, 100, 200, 500)
FIELDS = ("starts", "read", "written", "retired", "cycles", "usb_in", "usb_out", "usb_upload")
EXPECTED = {"separate": (15, 145), "qkv": (13, 117), "compact": (9, 113), "hybrid": (46, 592)}


def load(root, name):
    return json.loads((root / name / "counts.json").read_text())


def derive(root, schedule, bits):
    report = load(root, f"{schedule}-{bits}")
    n = report["decode_steps"]
    assert n == len(report["ids"]) == 32
    two, full = EXPECTED[schedule]
    assert all(row["starts"] == two for row in report["per_token"])
    baseline = load(root, f"separate-{bits}")
    if schedule != "hybrid":
        assert report["matched"] == n and report["ids"] == baseline["ids"]
    else:
        assert report["reference_ids"] == baseline["ids"]
    print_name = {"separate": "Separate", "qkv": "QKV", "compact": "QKV + head", "hybrid": "QKV + head + vector/SFU"}
    width = "W8" if bits == 8 else "W4V8"
    layers, head = report["decode_layers"], report["decode_head"]
    context = load(root, "math-1025") if schedule == "hybrid" else dict.fromkeys(FIELDS, 0)
    attention = report.get("attention_math_per_token", []) if schedule == "hybrid" else []
    final = report.get("decode_final_math", {}) if schedule == "hybrid" else {}
    one = {}
    for field in FIELDS:
        layer_math = sum(row[field] for row in attention)
        tail_math = final.get(field, 0)
        core = layers[field] - layer_math - tail_math
        one[field] = ((N // 2) * core + head[field] + tail_math) / n + N * context[field]
    assert one["starts"] == full
    two_layers = {k: report["decode_total"][k] / n for k in FIELDS}
    clock = report["assumed_clock_mhz"]
    bandwidth = report["effective_ddr_bytes_per_us"]
    assert clock == 1000.0 and bandwidth == 10238.4
    return width, print_name[schedule], two_layers, one, clock, bandwidth


def resident(root, rows):
    models = []
    for bits, width in ((8, "W8"), (4, "W4V8")):
        report = load(root, f"resident-{bits}")
        assert report["layers"] == 28 and report["matched"] == report["decode_steps"] == 32
        assert report["ids"] == report["reference_ids"]
        setup = report["resident_setup"]
        assert setup["programs"] == 113
        replay = dict(report["per_token"][0])
        assert all(row == replay for row in report["per_token"])
        compact = next(row for row in rows if row[:2] == (width, "QKV + head"))
        assert all(replay[k] == compact[3][k] for k in FIELDS if k != "usb_upload")
        assert replay["usb_upload"] == 113 * 128
        print(f"{width} resident setup, calculated · {setup['grant_bytes']:,} B grant, "
              f"{setup['upload_bytes']:,} B initial uploads, {setup['programs']} programs")
        models.append((width, "QKV + head resident", {}, replay, compact[4], compact[5]))
    return models


def print_counts(title, rows, index):
    print(f"\n{title} · all entries calculated")
    print("\n| Width | Schedule | STARTs | DDR read B | DDR write B | USB input B | USB output B | USB upload B | USB payload total B | Modeled cycles |")
    print("|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|")
    for row in rows:
        width, name = row[:2]
        count = row[index]
        values = [count[k] for k in ("starts", "read", "written", "usb_in", "usb_out", "usb_upload")]
        values.extend([sum(values[3:]), count["cycles"]])
        print(f"| {width} | {name} | " + " | ".join(f"{v:,.0f}" for v in values) + " |")


def print_rates(rows, staged_kv):
    print("\n28-layer tok/s · all entries calculated"
          + (" · KV cache in DDR, read in full for each token" if staged_kv else " · host KV as in simulator"))
    print("\n| Width | Schedule | 50 µs | 100 µs | 200 µs | 500 µs |")
    print("|:--|:--|--:|--:|--:|--:|")
    for width, name, _, count, clock, bandwidth in rows:
        kv_bytes = 2 * N * 1024 * (T + 1) if staged_kv else 0
        active = count["cycles"] / clock + kv_bytes / bandwidth
        values = [1e6 / (active + count["starts"] * rtt) for rtt in RTT_US]
        print(f"| {width} | {name} | " + " | ".join(f"{v:.2f}" for v in values) + " |")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = [derive(root, schedule, bits) for bits in (8, 4) for schedule in EXPECTED]
    print_counts("Two-layer decode, averaged over 32 tokens", rows, 2)
    models = resident(root, rows)
    print_counts("28-layer decode at 1,024 previous positions", rows + models, 3)
    print_rates(rows, staged_kv=False)
    print_rates(rows, staged_kv=True)
