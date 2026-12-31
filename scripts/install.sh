#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Install dxcc and dxcc-sim from a prebuilt release or source into PREFIX/bin.
set -euo pipefail

SCRIPT_SOURCE="${BASH_SOURCE[0]:-}"
if [[ -n "$SCRIPT_SOURCE" && -f "$SCRIPT_SOURCE" ]]; then
    HERE=$(cd -- "$(dirname -- "$SCRIPT_SOURCE")/.." && pwd)
else
    HERE=""
fi

REPO_SLUG="XylolabsInc/xylo-npu-compiler"
ARCHIVE="dx-open-compiler-linux-$(uname -m).tar.gz"
PREFIX="${PREFIX:-$HOME/.local}"
BIN_DIR="$PREFIX/bin"
PREBUILT=0
VERSION=""
RUN_CHECK=0

usage() {
    cat <<EOF
Usage: install.sh [--prebuilt] [--version TAG] [--prefix DIR] [--check]

Options:
  --prebuilt     Download prebuilt Linux x86_64 or aarch64 release tarball (no Rust toolchain needed)
  --version TAG  Release tag to download with --prebuilt (default: latest)
  --prefix DIR   Install prefix (default: \$HOME/.local)
  --check        Run cargo test --locked --workspace --release after install (source build)
  -h, --help     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prebuilt) PREBUILT=1; shift ;;
        --version) VERSION="${2:?Missing release tag}"; shift 2 ;;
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

verify_sha256() {
    local sums="$1"
    local file="$2"
    local line
    line=$(grep -E "^[0-9a-fA-F]{64}[[:space:]]+\*?${file}\$" "$sums" || true)
    [[ -n "$line" ]] || { echo "Missing checksum entry for $file in $sums" >&2; exit 1; }
    if command -v sha256sum >/dev/null 2>&1; then
        printf '%s\n' "$line" | sha256sum -c - >/dev/null
    elif command -v shasum >/dev/null 2>&1; then
        printf '%s\n' "$line" | shasum -a 256 -c - >/dev/null
    else
        echo "Missing sha256sum (or shasum) to verify release archive." >&2
        exit 1
    fi
}

if [[ $PREBUILT -eq 1 ]]; then
    if [[ $RUN_CHECK -eq 1 ]]; then
        echo "--check runs cargo workspace tests and requires a source checkout (omit --prebuilt)." >&2
        exit 2
    fi
    if [[ "$(uname -s)" != "Linux" || ! "$(uname -m)" =~ ^(x86_64|aarch64)$ ]]; then
        echo "Prebuilt tarballs ship for Linux x86_64 and aarch64 only. Build from source on $(uname -s)-$(uname -m)." >&2
        exit 1
    fi
    for cmd in curl tar; do
        command -v "$cmd" >/dev/null 2>&1 || { echo "Missing $cmd." >&2; exit 1; }
    done
    if [[ -n "$VERSION" ]]; then
        BASE_URL="https://github.com/$REPO_SLUG/releases/download/$VERSION"
    else
        BASE_URL="https://github.com/$REPO_SLUG/releases/latest/download"
    fi
    TMP_DL=$(mktemp -d "${TMPDIR:-/tmp}/dxcc-install.XXXXXX")
    trap 'rm -rf "$TMP_DL"' EXIT
    echo "Downloading $BASE_URL/$ARCHIVE..."
    curl -fsSL "$BASE_URL/$ARCHIVE" -o "$TMP_DL/$ARCHIVE"
    curl -fsSL "$BASE_URL/SHA256SUMS.txt" -o "$TMP_DL/SHA256SUMS.txt"
    (cd "$TMP_DL" && verify_sha256 SHA256SUMS.txt "$ARCHIVE")
    tar -xzf "$TMP_DL/$ARCHIVE" -C "$TMP_DL"
    mkdir -p "$BIN_DIR"
    install -m 0755 "$TMP_DL/dxcc" "$BIN_DIR/dxcc"
    echo "Installed prebuilt: $BIN_DIR/dxcc"
    "$BIN_DIR/dxcc" --help >/dev/null
    # Releases before v0.5.1 ship dxcc alone.
    if [[ -f "$TMP_DL/dxcc-sim" ]]; then
        install -m 0755 "$TMP_DL/dxcc-sim" "$BIN_DIR/dxcc-sim"
        echo "Installed prebuilt: $BIN_DIR/dxcc-sim"
        "$BIN_DIR/dxcc-sim" --help >/dev/null
    fi
else
    if [[ -z "$HERE" || ! -f "$HERE/Cargo.toml" ]]; then
        echo "No local checkout detected. Pass --prebuilt for a zero-toolchain Linux install (x86_64 or aarch64), or clone https://github.com/$REPO_SLUG first." >&2
        exit 1
    fi
    command -v cargo >/dev/null 2>&1 || { echo "Missing cargo (install Rust 1.98+ via rustup, or rerun with --prebuilt on Linux x86_64 or aarch64)." >&2; exit 1; }

    TARGET_DIR="${CARGO_TARGET_DIR:-$HERE/target}"
    cargo build --locked --release --manifest-path "$HERE/Cargo.toml" --bin dxcc --bin dxcc-sim

    mkdir -p "$BIN_DIR"
    install -m 0755 "$TARGET_DIR/release/dxcc" "$BIN_DIR/dxcc"
    install -m 0755 "$TARGET_DIR/release/dxcc-sim" "$BIN_DIR/dxcc-sim"
    echo "Installed: $BIN_DIR/dxcc and $BIN_DIR/dxcc-sim"
    "$BIN_DIR/dxcc" --help >/dev/null
    "$BIN_DIR/dxcc-sim" --help >/dev/null

    if [[ $RUN_CHECK -eq 1 ]]; then
        cargo test --locked --workspace --release --manifest-path "$HERE/Cargo.toml"
    fi
fi

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "Add to PATH: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
