#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Shared exporter for calibrated row graph preparations."""

import json
import subprocess


def emit_graph(dxcc, src, dst, spec):
    name, rows, k, n, kind, trailing = spec
    cfg = json.loads((src / "vla_step_a.json").read_text())
    compiler_kind = "norm_linear" if kind == "linear" else kind
    if cfg["kind"] != compiler_kind or cfg.get("rows", 1) != rows:
        raise ValueError(f"{name}: expected {compiler_kind} with {rows} rows")
    if kind == "norm_linear" and not isinstance(cfg.get("norm"), dict):
        raise ValueError(f"{name}: missing pre-normalization")
    if kind == "linear" and cfg.get("norm") not in (None, "none"):
        raise ValueError(f"{name}: unexpected pre-normalization")
    if trailing and not isinstance(cfg.get("trailing_norm"), dict):
        raise ValueError(f"{name}: missing final vision LayerNorm")
    in_pad = (k + 63) // 64 * 64
    out_pad = (n + 63) // 64 * 64
    residual = kind in ("patch_embed", "linear_residual")
    inputs = rows * (in_pad + residual * out_pad)
    outputs = rows * out_pad
    result = subprocess.run([dxcc, "vla-step-a", src, "-o", dst], check=True, stdout=subprocess.PIPE, text=True)
    if f": input={inputs} output={outputs} " not in result.stdout:
        raise ValueError(f"{name}: expected {inputs} input and {outputs} output floats, got {result.stdout.strip()}")
    manifest_kind = "linear" if kind == "state_proj" else kind
    return f"{name} {dst.name} {rows} {inputs} {outputs} {manifest_kind}\n"
