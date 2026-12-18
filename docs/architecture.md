<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Compiler architecture

`dxcc` builds executable NPU graphs in DXNN with separate CLI entry points ([`main.rs`](../crates/dxcc/src/main.rs)):

| Command | Input and lowering | Output |
| --- | --- | --- |
| `compile` | ONNX + FP32 calib; lowers constant-weight MatMul, Gemm, or Conv, folds constants, quantizes | One DXNN (`--plus` writes host scales, `--split` shards outputs) |
| `cnn` | ONNX + normalized image samples; plans conv, activation, residual, pooling, routing from float ranges | One DXNN or a directory of graph parts + `map.json` |
| `ffn2` / `sconv` | Prepared quantized rows, scales, graph tensors; emits projection and elementwise stages directly | One fused DXNN per call |
| `pack` | DXNN whose integer weights fit target widths | Packed-weight DXNN with updated fetch descriptors |
| `bundle` / `convert-dir` | Graphs + host tensors + model description or existing pack | `.dxpack` shared-weight bundle |

## Passes and crate boundaries

- `dxcc-onnx` -> `dxcc-ir`: loads ONNX. `dxcc-emit::prepare` applies IR rewrites (power, constant div, softmax, RMSNorm, rotary; standalone via `dxcc rewrite`), folds constant bias/scale to fixed point, and lowers to one op/input/output ([`dxcc-emit`](../crates/dxcc-emit/src/lib.rs), [`rewrite_golden.rs`](../crates/dxcc/tests/rewrite_golden.rs)).
- `dxcc-calib`: collects samples and runs a tract float model with named activation taps for `dxcc-quant` and [`cnn.rs`](../crates/dxcc/src/cnn.rs) ([CNN lowering](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/cnn-lowering.md)).
- `dxcc-target` ([`lib.rs`](../crates/dxcc-target/src/lib.rs), [`Cargo.toml`](../Cargo.toml)): `m1a` (linear), `m1a_rows` (many-pixel), `m1a_conv` and `m1a_cnn` (CNN), `m1a_graph` (fused LLM), `m1a_pack` (packing). `dxcc-command` encodes words; `dxcc-emit` assembles metadata; `dxcc-container` serializes sections; `dxcc-pack` handles `xylo_ext` and `.dxpack`.

## Build and inspect a generated graph

Requires Rust 1.98+:

```sh
DX_WORK=$(mktemp -d /tmp/dxcc-example.XXXXXXXX)
export CARGO_TARGET_DIR="$DX_WORK/target"
cargo build --locked --release -p dxcc
DXCC="$CARGO_TARGET_DIR/release/dxcc"

"$DXCC" testgen --k 64 --n 64 -o "$DX_WORK/probe"
cd "$DX_WORK/probe"
"$DXCC" compile model.onnx --calib calib.npy --weights gptq --report quant.json -o linear.dxnn
"$DXCC" inspect linear.dxnn --commands
"$DXCC" validate linear.dxnn
"$DXCC" check model.onnx linear.dxnn --input inputs.npy
```

`inspect` dumps sections and named fields; `check` runs float ONNX and the linear host model on the same inputs. Hardware runs use [Validation](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/validation.md).

## Extending a lowering path

Isolate the shape/op in a small ONNX, put shape checks and rewrites in front-end crates, put layout/tiling in `dxcc-target`, update the host model if arithmetic changes, and assert emitted words and outputs ([`two_pixel_tiles.rs`](../crates/dxcc/tests/two_pixel_tiles.rs), [`cnn.rs`](../crates/dxcc/src/cnn.rs), [DXNN format](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/dxnn-format.md)).
