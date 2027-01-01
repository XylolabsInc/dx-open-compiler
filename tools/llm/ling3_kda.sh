#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
# Export the 18 recurrent layers in order. Every fourth layer uses MLA.
set -euo pipefail
[[ $# == 3 ]] || { echo "usage: $0 DXCC PACK OUTPUT" >&2; exit 2; }
for ((layer=0;layer<24;layer++)); do
    if ((layer%4==3)); then continue; fi
    printf -v name 'l%02d' "$layer"
    dir=$3/$name
    mkdir -p "$dir"
    "$1" ling-kda --dir "$2/$name" -o "$dir/mixer.dxnn"
    for n in 32768 18432 10304 2048; do
        "$1" resident-move --words "$n" -o "$dir/move-$n.dxnn"
    done
    "$1" validate "$dir"/*.dxnn
    "$1" roundtrip "$dir"/*.dxnn
done
