#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Build and install the dxcc CLI into PREFIX/bin.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
PREFIX="${PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
RUN_CHECK=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [--prefix DIR] [--check]

Options:
  --prefix DIR   Install prefix (default: \$HOME/.local)
  --check        Run cargo test --workspace --release after install
  -h, --help     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            PREFIX="${2:?Missing prefix directory}"
            BIN_DIR="$PREFIX/bin"
            shift 2
            ;;
        --check) RUN_CHECK=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

command -v cargo >/dev/null 2>&1 || { echo "Missing cargo (install Rust 1.98+ via rustup)." >&2; exit 1; }

TARGET_DIR="${CARGO_TARGET_DIR:-$HERE/target}"
cargo build --release --manifest-path "$HERE/Cargo.toml" --bin dxcc

mkdir -p "$BIN_DIR"
install -m 0755 "$TARGET_DIR/release/dxcc" "$BIN_DIR/dxcc"
echo "Installed: $BIN_DIR/dxcc"
"$BIN_DIR/dxcc" --help >/dev/null

if [[ $RUN_CHECK -eq 1 ]]; then
    cargo test --workspace --release --manifest-path "$HERE/Cargo.toml"
fi

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Add to PATH: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
