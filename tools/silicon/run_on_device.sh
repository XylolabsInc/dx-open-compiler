#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Run compiled graphs on a DX-M1 with the open runtime, one short device hold per graph.
# Runs on the PC that hosts the module. Before each graph: take the shared device lock, pass the
# site's NPU window gate (if GATE is set), and check that nothing else has /dev/dxrt0 open.
#
#   run_on_device.sh RUNTIME GRAPH_DIR FRAMES name...
#   GRAPH_DIR/name.dxnn and GRAPH_DIR/name.inputs/x_<frame>.bin -> GRAPH_DIR/name.out/
#
# Environment: LOCK (lock file shared by everyone using the module, default /tmp/dx-m1/device.lock),
# GATE (optional command that must succeed before each run, for sites that reserve the PC).
set -uo pipefail
rt=$1; dir=$2; frames=$3; shift 3
lock=${LOCK:-/tmp/dx-m1/device.lock}
mkdir -p "$(dirname "$lock")"
cd "$dir" || exit 3
for g in "$@"; do
  exec 9>"$lock"
  flock -w 600 -x 9 || { echo "lock busy"; exit 8; }
  if [ -n "${GATE:-}" ]; then bash -c "$GATE" >/dev/null 2>&1 || { echo "gate refused before $g"; exit 9; }; fi
  if holders=$(fuser /dev/dxrt0 2>&1); then echo "device busy: $holders"; exit 7; fi
  rm -rf "$g.out"; mkdir -p "$g.out"
  start=$(date +%s%N)
  nice -n 19 timeout -k 5 20 "$rt" --model "$g.dxnn" --inputs "$g.inputs" --outputs "$g.out" --frames "$frames" >"$g.out/log.txt" 2>&1
  rc=$?
  echo "$g rc=$rc hold_ms=$(( ($(date +%s%N) - start) / 1000000 ))"
  exec 9>&-
  [ $rc -eq 0 ] || { tail -3 "$g.out/log.txt"; exit $rc; }
done
