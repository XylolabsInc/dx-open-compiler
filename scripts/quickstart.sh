#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Hardware-free end-to-end smoke: generate ONNX -> compile .n40 -> validate -> check vs FP32.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
KIND="${1:-linear}"
N40C="${N40C:-}"

if [[ -z $N40C ]]; then
    if command -v n40c >/dev/null 2>&1; then
        N40C=$(command -v n40c)
    elif [[ -x "${PREFIX:-$HOME/.local}/bin/n40c" ]]; then
        N40C="${PREFIX:-$HOME/.local}/bin/n40c"
    elif [[ -x "$HERE/target/release/n40c" ]]; then
        N40C="$HERE/target/release/n40c"
    elif [[ -n ${CARGO_TARGET_DIR:-} && -x "$CARGO_TARGET_DIR/release/n40c" ]]; then
        N40C="${CARGO_TARGET_DIR}/release/n40c"
    else
        echo "n40c not found. Run ./scripts/install.sh first." >&2
        exit 1
    fi
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/n40c-quickstart.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

echo "[1/4] Generating synthetic ONNX ($KIND)..."
"$N40C" testgen "$KIND" -o "$WORK/model.onnx"

echo "[2/4] Compiling ONNX to INT8 .n40..."
"$N40C" compile "$WORK/model.onnx" -o "$WORK/model.n40" --weights mse --bits 8 --mode single

echo "[3/4] Validating .n40 container and PCIe NPU card ISA rules..."
"$N40C" validate "$WORK/model.n40"

echo "[4/4] Checking simulated INT8 output against FP32 reference..."
"$N40C" check "$WORK/model.onnx" "$WORK/model.n40" --samples 4 --min-cosine 0.99

echo "n40c quickstart PASS ($KIND)"
