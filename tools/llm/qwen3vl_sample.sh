#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
# Immutable sampling overlay for the calibrated Qwen3-VL 2B v1 text kit.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: $0 DXCC OUTPUT_DIRECTORY" >&2; exit 2; }
dxcc=$1
out=$2
mkdir -p "$out"
python3 -I "$(dirname "$0")/device_core_tables.py" gumbel --width 151936 --draws 9 --seed 47 -o "$out/draws.f32"
graphs=()
for n in 8192 4480; do
    "$dxcc" resident-move --words "$n" -o "$out/move-$n.dxnn"
    "$dxcc" sample-shard --width 2048 --rows "$n" --temperature 0.7 -o "$out/sample-$n.dxnn"
    graphs+=("$out/move-$n.dxnn" "$out/sample-$n.dxnn")
done
"$dxcc" validate "${graphs[@]}"
"$dxcc" roundtrip "${graphs[@]}"
