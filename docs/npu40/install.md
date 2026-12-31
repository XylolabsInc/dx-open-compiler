<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Install and build

`n40c` and its simulator run on the host without a PCIe NPU card, USB NPU stick, or kernel driver.

## Prebuilt binary (Linux x86-64)

Requires `curl`, `tar`, and `sha256sum` (or `shasum`). The script downloads `npu40-open-compiler-linux-x86_64.tar.gz` and `SHA256SUMS.txt`, verifies the SHA-256 checksum, and installs `n40c` into `$HOME/.local/bin`:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-compiler/main/scripts/npu40/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
n40c --version
```

## Build from source

Prerequisites:

- Rust `1.98` or newer (`edition = "2024"`, `resolver = "3"` in `Cargo.toml`)
- `git`
- A C compiler (`cc`) for the bundled `zstd` dependency

Clone and install using `scripts/npu40/install.sh`:

```sh
git clone https://github.com/XylolabsInc/xylo-npu-compiler.git
cd xylo-npu-compiler
./scripts/npu40/install.sh
export PATH="$HOME/.local/bin:$PATH"
```

### `scripts/npu40/install.sh` options

| Option | Description |
| --- | --- |
| `--prebuilt` | Download the Linux x86-64 release archive instead of building from source |
| `--version TAG` | Release tag to fetch with `--prebuilt` (default: latest) |
| `--prefix DIR` | Install prefix (default: `$HOME/.local`) |
| `--check` | Run `cargo test --locked --workspace --release` after a source build (cannot be combined with `--prebuilt`) |
| `-h`, `--help` | Print usage |

You can also invoke Cargo directly:

```sh
cargo build --locked --release -p n40c
cargo test --locked --workspace --release
```

Set `CARGO_TARGET_DIR` to place build outputs in another directory. On shared filesystems where concurrent builds share a cache, set a separate `CARGO_HOME` per build.

## Smoke test

`scripts/npu40/quickstart.sh` generates a synthetic ONNX model, compiles it to an 8-bit `.n40` file, runs `n40c validate`, and checks simulated output against FP32 with `--samples 4 --min-cosine 0.99`:

```sh
./scripts/npu40/quickstart.sh           # defaults to "linear"
./scripts/npu40/quickstart.sh conv
```

The script looks for `n40c` in `$N40C`, `PATH`, `${PREFIX:-$HOME/.local}/bin/n40c`, `target/release/n40c`, or `$CARGO_TARGET_DIR/release/n40c`. It writes temporary files under `$TMPDIR` (or `/tmp`) and removes them on exit.
