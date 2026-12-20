<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `dx-open-compiler`.

## Repository map

- `crates/dxcc-container`, `crates/dxcc-command`, `crates/dxcc-pack`: DXNN v9 container, command stream encoder/decoder, `xylo_ext`, and `.dxpack` (`DXPK` v1) bundler.
- `crates/dxcc-onnx`, `crates/dxcc-ir`, `crates/dxcc-quant`, `crates/dxcc-calib`, `crates/dxcc-target`: ONNX import, IR/fusion, quantization (`minmax`/`mse`/`gptq`), 6/4/2-bit packing, DX-M1 lowering.
- `crates/dxcc-sim`, `crates/dxcc-emit`, `crates/dxcc`: host simulator, compile pipeline, and `dxcc` CLI.
- `scripts/`: `install.sh` (build + install `dxcc`) and `quickstart.sh` (zero-input `testgen -> compile -> validate -> check` smoke).
- Key specs: [FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md), [FORMAT_EXT.md](FORMAT_EXT.md), [docs/cnn-lowering.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/cnn-lowering.md), [BENCHMARKS.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/BENCHMARKS.md).

## Standard commands

```sh
./scripts/install.sh
./scripts/quickstart.sh
cargo test --workspace --release
cargo clippy --workspace --all-targets
```

## Operational rules

- Run `dxcc validate` and `dxcc check` (or `dxcc sim`) on every newly emitted `.dxnn` graph before running on DX-M1 hardware.
- Keep `dxcc-sim` parity strict; test any command-stream or weight-packing change against existing unit tests and `dxcc roundtrip`.
- Keep commits signed (`git commit -S`) and update the `compiler` submodule pointer in `dx-open-suite` right after pushing `main`.
