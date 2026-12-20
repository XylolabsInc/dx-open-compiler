#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Hardware-free end-to-end smoke: generate ONNX -> compile DXNN v9 -> validate -> check vs FP32.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
DXCC="${DXCC:-}"

if [[ -z $DXCC ]]; then
    if command -v dxcc >/dev/null 2>&1; then
        DXCC=$(command -v dxcc)
    elif [[ -x "${PREFIX:-$HOME/.local}/bin/dxcc" ]]; then
        DXCC="${PREFIX:-$HOME/.local}/bin/dxcc"
    elif [[ -x "$HERE/target/release/dxcc" ]]; then
        DXCC="$HERE/target/release/dxcc"
    elif [[ -n ${CARGO_TARGET_DIR:-} && -x "$CARGO_TARGET_DIR/release/dxcc" ]]; then
        DXCC="${CARGO_TARGET_DIR}/release/dxcc"
    else
        echo "dxcc not found. Run ./scripts/install.sh first." >&2
        exit 1
    fi
fi

WORK=$(mktemp -d "${TMPDIR:-/tmp}/dxcc-quickstart.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

echo "[1/4] Generating synthetic ONNX linear test model..."
"$DXCC" testgen --k 64 --n 64 --bias --flat --frames 4 -o "$WORK/gen"

echo "[2/4] Compiling ONNX to DXNN v9..."
"$DXCC" compile "$WORK/gen/model.onnx" --calib "$WORK/gen/calib.npy" -o "$WORK/model.dxnn" --weights mse

echo "[3/4] Validating DXNN command stream..."
"$DXCC" validate "$WORK/model.dxnn"

echo "[4/4] Checking simulated DXNN output against float ONNX reference..."
"$DXCC" check "$WORK/gen/model.onnx" "$WORK/model.dxnn" --input "$WORK/gen/inputs.npy"

echo "dxcc quickstart PASS"
