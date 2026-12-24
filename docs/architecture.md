<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Compiler architecture

| Command | Input | Output |
| --- | --- | --- |
| `compile` | ONNX with a constant-weight MatMul, Gemm or Conv, and FP32 calibration data | One DXNN (`--plus` also writes host scales, `--split` cuts the outputs into several files) |
| `cnn` | ONNX and normalized calibration images | One DXNN, or a directory of graph parts with `map.json` |
| `ffn2`, `sconv` | Quantized weights, scales and graph tensors | One fused DXNN |
| `pack` | DXNN whose weights fit the target width | DXNN with packed weights |
| `bundle`, `convert-dir` | Graphs, host tensors and a model description, or an existing pack | `.dxpack` |

## Crates

| Crate | Task |
| --- | --- |
| `dxcc-onnx`, `dxcc-ir` | Load ONNX, rewrite the graph (powers, division by constants, softmax, RMSNorm, rotary embeddings; also `dxcc rewrite`), lower it to one operation |
| `dxcc-calib` | Run the float model with tract and collect activations |
| `dxcc-quant` | Quantize weights and activation ranges |
| `dxcc-target` | Build commands: `m1a` (linear), `m1a_rows` (many pixels), `m1a_conv` and `m1a_cnn` (CNN), `m1a_graph` (fused LLM graphs), `m1a_pack` (packed weights), `m1a_check` (`dxcc validate`) |
| `dxcc-command`, `dxcc-container`, `dxcc-emit` | Encode commands, write the container, add the metadata |
| `dxcc-pack` | `xylo_ext` and `.dxpack` |
| `dxcc-sim` | [Simulator](simulator.md) |
| `dxcc` | Command line |

## Build and inspect a graph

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

`inspect` prints sections and named fields. `check` runs the float ONNX model and the host model on the same inputs.

## Extend a lowering

Start with a small ONNX model of the new shape or operator. Shape checks and rewrites belong in the front-end crates, layout and tiling in `dxcc-target`. Update the host model if the arithmetic changes, and test the emitted words and the outputs, as in [`two_pixel_tiles.rs`](../crates/dxcc/tests/two_pixel_tiles.rs).
