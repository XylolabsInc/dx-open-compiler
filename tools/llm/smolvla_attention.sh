#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
# Four observed masks for 1024 camera patches, 141 prefix and 50 action rows.
set -euo pipefail
[[ $# == 2 ]] || { echo "usage: $0 DXCC DIRECTORY" >&2; exit 2; }
mkdir -p "$2"
for n in 64 192 320 768 960 1024 1280; do
    "$1" resident-move --words "$n" -o "$2/move-$n.dxnn"
done
for h in 15 20; do
    mkdir -p "$2/rotary-$h"
    printf '{"kind":"rotary_heads","width":64,"heads":%s}\n' "$h" >"$2/rotary-$h/vla_step_a.json"
    "$1" vla-step-a "$2/rotary-$h" -o "$2/rope-$h.dxnn"
done
"$1" resident-attention --width 64 --heads 12 --kv-heads 12 --capacity 1024 --packed -o "$2/vision.dxnn"
"$1" resident-attention --width 64 --heads 15 --kv-heads 5 --capacity 192 --packed -o "$2/action.dxnn"
"$1" validate "$2"/*.dxnn
"$1" roundtrip "$2"/*.dxnn
