#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Bounded silicon runner for DX-M1 Phase-2 Wave-1 ISA micro-probes.
# Runs on a Linux host with a DX-M1 module and the open runtime (`dx_open_rt`).
#
# Safety guarantees:
#   - Verifies SHA-256 of every `.dxnn` against `manifest.json` before touching `/dev/dxrt0`.
#   - Enforces thermal guard (`<= MAX_TEMP_C`, default 70 C) before each probe.
#   - Enforces exclusive `flock` + `fuser /dev/dxrt0` check + strict 500 ms per-probe timeout.
#   - Runs `known_good.dxnn` sentinel before the suite and after EVERY probe, checking exact
#     byte equality against `known_good.expected.bin`.
#   - Stops immediately on first timeout, runtime error, or sentinel mismatch (no reset cascade).
#
# Usage:
#   run_p2_wave1.sh RUNTIME PROBE_DIR [DXCC_BIN]
#
# Environment:
#   LOCK            Shared device lock path (default /tmp/dx-m1/device.lock)
#   GATE            Optional command that must succeed before each device hold
#   COOLGATE        Optional thermal gate command (overrides built-in hwmon check)
#   TEMP_CMD        Optional command printing integer NPU temperature in Celsius
#   MAX_TEMP_C      Maximum allowed start temperature in Celsius (default 70)
#   PROBE_TIMEOUT_S Per-probe timeout in seconds (default 0.5)
#   BATCH           all | A | B (default all)
#   ONLY            Optional substring filter on probe name or probe_id
#   DRY_RUN         Set to 1 to validate the pack and print the plan without touching hardware
set -uo pipefail

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
  echo "usage: $0 RUNTIME PROBE_DIR [DXCC_BIN]" >&2
  exit 2
fi

rt=$1
dir=$2
dxcc_bin=${3:-}
lock=${LOCK:-/tmp/dx-m1/device.lock}
max_temp_c=${MAX_TEMP_C:-70}
timeout_s=${PROBE_TIMEOUT_S:-0.5}
batch_filter=${BATCH:-all}
only_filter=${ONLY:-}
dry_run=${DRY_RUN:-0}
sentinel=known_good

cd "$dir" || { echo "cannot enter probe directory: $dir" >&2; exit 3; }
[ -f manifest.json ] || { echo "missing manifest.json in $dir" >&2; exit 3; }

read_temp_c() {
  if [ -n "${TEMP_CMD:-}" ]; then
    bash -c "$TEMP_CMD" 2>/dev/null | awk 'NR==1 { printf "%d\n", $1 }'
    return 0
  fi
  local hw name tf raw
  for hw in /sys/class/hwmon/hwmon*; do
    [ -r "$hw/name" ] || continue
    name=$(cat "$hw/name" 2>/dev/null || true)
    case "$name" in
      *dx*|*deepx*|*npu*|*m1*)
        for tf in "$hw"/temp*_input; do
          [ -r "$tf" ] || continue
          raw=$(cat "$tf" 2>/dev/null || true)
          if [ -n "$raw" ] && [ "$raw" -eq "$raw" ] 2>/dev/null; then
            echo $(( raw / 1000 ))
            return 0
          fi
        done
        ;;
    esac
  done
  echo ""
}

check_thermal() {
  if [ -n "${COOLGATE:-}" ]; then
    bash -c "$COOLGATE" || { echo "COOLGATE refused before $1" >&2; return 1; }
    return 0
  fi
  local t
  t=$(read_temp_c)
  if [ -n "$t" ] && [ "$t" -gt "$max_temp_c" ]; then
    echo "thermal guard tripped before $1: ${t}C > ${max_temp_c}C" >&2
    return 1
  fi
  return 0
}

# Parse ordered probe list and verify local pack integrity + SHA-256 digests before touching hardware.
probe_lines=$(python3 - "$batch_filter" "$only_filter" <<'PY'
import hashlib, json, os, sys

batch_filter = sys.argv[1].strip().lower()
only_filter = sys.argv[2].strip()
with open("manifest.json", "r", encoding="utf-8") as f:
    m = json.load(f)

probes = m["probes"]
by_name = {p["name"]: p for p in probes}
if "known_good" not in by_name:
    sys.stderr.write("manifest.json missing required known_good sentinel\n")
    sys.exit(4)

def verify_files(p):
    name = p["name"]
    dxnn = f"{name}.dxnn"
    inp = os.path.join(f"{name}.inputs", "x_0.bin")
    exp = f"{name}.expected.bin"
    for path in (dxnn, inp, exp):
        if not os.path.isfile(path):
            sys.stderr.write(f"missing probe file: {path}\n")
            sys.exit(4)
    h = hashlib.sha256(open(dxnn, "rb").read()).hexdigest()
    if h != p["sha256"]:
        sys.stderr.write(f"sha256 mismatch for {dxnn}: got {h}, expected {p['sha256']}\n")
        sys.exit(4)

verify_files(by_name["known_good"])
selected = []
for p in probes:
    if p["batch"] == "sentinel":
        continue
    if batch_filter not in ("all", "") and p["batch"].lower() != batch_filter:
        continue
    if only_filter and only_filter not in p["name"] and only_filter.lower() != p["probe_id"].lower():
        continue
    verify_files(p)
    selected.append(p)

for p in selected:
    print(f"{p['name']}\t{p['probe_id']}\t{p['batch']}\t{p['risk']}")
PY
) || exit $?

if [ -z "$probe_lines" ]; then
  echo "no probes selected (BATCH=$batch_filter ONLY=$only_filter)" >&2
  exit 2
fi

if [ "$dry_run" = "1" ]; then
  echo "DRY_RUN=1: manifest + sha256 + sentinel verified in $dir"
  echo "sentinel: $sentinel (timeout=${timeout_s}s max_temp=${max_temp_c}C)"
  count=0
  while IFS=$'\t' read -r name pid batch risk; do
    count=$((count + 1))
    printf "  [%02d] %-28s id=%-9s batch=%s risk=%s\n" "$count" "$name" "$pid" "$batch" "$risk"
  done <<< "$probe_lines"
  echo "DRY_RUN=1: $count candidate probes ready (0 device calls made)"
  exit 0
fi

[ -x "$rt" ] || { echo "runtime not executable: $rt" >&2; exit 2; }
mkdir -p "$(dirname "$lock")"

run_one_locked() {
  local g=$1
  local rc start_ns hold_ms t_start t_end holders
  check_thermal "$g" || return 10
  exec 9>"$lock"
  flock -w 600 -x 9 || { echo "lock busy before $g" >&2; exec 9>&-; return 8; }
  if [ -n "${GATE:-}" ]; then
    bash -c "$GATE" >/dev/null 2>&1 || { echo "gate refused before $g" >&2; exec 9>&-; return 9; }
  fi
  if holders=$(fuser /dev/dxrt0 2>&1); then
    echo "device busy before $g: $holders" >&2
    exec 9>&-
    return 7
  fi
  t_start=$(read_temp_c)
  rm -rf "$g.out"
  mkdir -p "$g.out"
  start_ns=$(date +%s%N)
  timeout -k 0.5 "$timeout_s" "$rt" --model "$g.dxnn" --inputs "$g.inputs" --outputs "$g.out" --frames 1 >"$g.out/log.txt" 2>&1
  rc=$?
  hold_ms=$(( ($(date +%s%N) - start_ns) / 1000000 ))
  t_end=$(read_temp_c)
  exec 9>&-
  printf "%s\trc=%d\thold_ms=%d\tt_start=%s\tt_end=%s\n" "$g" "$rc" "$hold_ms" "${t_start:-na}" "${t_end:-na}" | tee -a run_log.tsv
  return "$rc"
}

check_sentinel() {
  local context=$1
  local rc
  run_one_locked "$sentinel"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "SENTINEL FAILED ($context): $sentinel exited rc=$rc (timeout=${timeout_s}s)" >&2
    tail -n 5 "$sentinel.out/log.txt" >&2 || true
    echo "STOPPING IMMEDIATELY. Inspect device health and run: $rt --recover" >&2
    return 1
  fi
  if ! cmp -s "$sentinel.out/y_0.bin" "$sentinel.expected.bin"; then
    echo "SENTINEL MISMATCH ($context): $sentinel.out/y_0.bin != $sentinel.expected.bin" >&2
    echo "STOPPING IMMEDIATELY. Inspect device health and run: $rt --recover" >&2
    return 1
  fi
  return 0
}

: > run_log.tsv
echo "=== DX-M1 Phase-2 Wave-1 silicon run (timeout=${timeout_s}s max_temp=${max_temp_c}C batch=${batch_filter}) ==="
check_sentinel "pre-flight" || exit 11

ran=0
while IFS=$'\t' read -r name pid batch risk; do
  ran=$((ran + 1))
  run_one_locked "$name"
  rc=$?
  if [ "$rc" -ne 0 ]; then
    if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
      echo "TIMEOUT on $name ($pid, batch=$batch, risk=$risk) after ${timeout_s}s" >&2
    else
      echo "ERROR on $name ($pid, batch=$batch, risk=$risk): rc=$rc" >&2
    fi
    tail -n 5 "$name.out/log.txt" >&2 || true
    echo "STOPPING ON FIRST FAULT (no reset cascade). Recover with: $rt --recover" >&2
    exit "$rc"
  fi
  check_sentinel "after $name" || exit 12
done <<< "$probe_lines"

echo "=== Completed $ran probes with clean sentinel after every probe ==="
if [ -n "$dxcc_bin" ]; then
  "$dxcc_bin" probe-p2 verify "$dir" --json "$dir/results.json"
fi
