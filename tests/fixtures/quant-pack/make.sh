#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Rebuild the mixed-width pack fixture: four dxcc compile --plus graphs at 8, 6, 4 and 6 bits (the
# last split into two LM-head shards) with xylo_ext quant sections, one fused ShortConv graph
# (tests/fixtures/pack/sconv.dxnn, RMSNorm gamma loads included) packed at 6 bits, and the
# pack/quant.json that names their widths. usage: make.sh [DXCC]   (run from this directory)
set -euo pipefail
DXCC=${1:-dxcc}
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$here/graphs" "$here/pack"
cat > "$tmp/meta.json" <<'JSON'
{"imatrix": {"sha256": "80cc48fa167f70c9d32f0653a1dea038a40d1ebaa8f8b8dc58a7fffe406171d7", "format": "gguf",
  "datasets": ["wiki-train-3m.txt"], "chunk_count": 256, "chunk_size": 512}, "calibration": "dxcc testgen calibration rows"}
JSON
build() {  # name seed bits [extra args]
  local name=$1 seed=$2 bits=$3; shift 3
  "$DXCC" testgen --k 128 --n 128 --seed "$seed" --frames 1 -o "$tmp/$name" > /dev/null
  "$DXCC" compile "$tmp/$name/model.onnx" --calib "$tmp/$name/calib.npy" -o "$here/graphs/$name.dxnn" \
    --plus plus --scales "$tmp/$name.json" --bits "$bits" --quant-meta "$tmp/meta.json" "$@" > /dev/null
}
build l00_qkv 1 8
build l00_o 2 6
build l00_mlp_out 3 4
build head 4 6 --split 64
"$DXCC" pack "$here/../pack/sconv.dxnn" "$here/graphs/l00_sconv.dxnn" --bits 6 --compact-prefetch > /dev/null
cat > "$tmp/sconv-ext.json" <<'JSON'
{"version": 1, "quant": {"default_bits": "W6", "blocks": [{"name": "l00_sconv", "weight_bits": "W6"}], "method": "gptq"}}
JSON
"$DXCC" ext-attach "$here/graphs/l00_sconv.dxnn" --ext "$tmp/sconv-ext.json" -o "$here/graphs/l00_sconv.dxnn" > /dev/null
cat > "$here/pack/quant.json" <<'JSON'
{
 "version": 1,
 "method": "plus",
 "bits": {"l00_qkv": 8, "l00_o": 6, "l00_mlp_out": 4, "l00_sconv": 6, "head": 6},
 "imatrix": {"sha256": "80cc48fa167f70c9d32f0653a1dea038a40d1ebaa8f8b8dc58a7fffe406171d7", "format": "gguf",
  "datasets": ["wiki-train-3m.txt"], "chunk_count": 256, "chunk_size": 512},
 "calibration": "dxcc testgen calibration rows"
}
JSON
for f in "$here"/graphs/*.dxnn; do "$DXCC" validate "$f" > /dev/null; done
(cd "$here" && sha256sum graphs/*.dxnn pack/quant.json > SHA256SUMS)
