<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">dx-open-compiler</h1>

<p align="center"><b>An open compiler for DEEPX NPUs, written in Rust</b></p>

<p align="center">
  <img alt="Linear layers: supported" src="https://img.shields.io/badge/linear%20layers-supported-41B9B9">
  <img alt="Convolutions: partial" src="https://img.shields.io/badge/convolutions-partial-D9A441">
  <img alt="Fused FFN: experimental" src="https://img.shields.io/badge/fused%20FFN-experimental-lightgrey">
  <br>
  <img alt="DEEPX DX-M1" src="https://img.shields.io/badge/DEEPX-DX--M1-0B4F9C">
  <img alt="Rust 1.98+" src="https://img.shields.io/badge/Rust-1.98%2B-B7410E?logo=rust&amp;logoColor=white">
  <img alt="ONNX" src="https://img.shields.io/badge/ONNX-input-005CED?logo=onnx&amp;logoColor=white">
  <img alt="DXNN v9" src="https://img.shields.io/badge/DXNN-v9-555555">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

dx-open-compiler compiles ONNX models into DXNN v9 files for the DEEPX DX-M1 NPU. It has its own INT8 quantizer, uses no DEEPX software, and its files run with [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).

## Status

| Layers | State | Same file as DX-COM* | On a DX-M1 |
| --- | --- | --- | --- |
| Linear: 1x1 conv, MatMul, Gemm (8 to 24576 inputs, any output width) | works | 449 of 450 | cosine to float ≥ 0.99994 |
| Conv 1x1 and 3x3, depthwise 3x3 (common shapes) | works | 74 of 78 | cosine to float ≥ 0.99995 |
| CNN graphs: INT8 conv chains, ReLU/ReLU6/SiLU/HardSwish, residual Add, Max/AveragePool (`dxcc cnn`) | works | 99 of 105 | 28 graphs match the host model |
| Whole LLM packs (Qwen3-0.6B, LFM3-1.7B) | works | | [BENCHMARKS.md](BENCHMARKS.md) |
| Feed-forward block in one graph | experimental | | in progress |
| Packed 6-, 4- and 2-bit weights | works | | [BENCHMARKS.md](BENCHMARKS.md#packed-weights) |
| Stems with 3 channels, global pooling, Concat, Split, Resize, attention | not yet | | |

\* Starting from the same INT8 tensors. The one linear layer that differs is compiled with our own lowering.

## Install

```sh
cargo build --release
./target/release/dxcc --help
```

## Compile

```sh
dxcc compile model.onnx --calib calib.npy -o model.dxnn --weights gptq
```

`calib.npy` holds float32 calibration inputs, samples on the first axis. `--weights` takes `minmax`, `mse`, `gptq` or `gptq-mse`; `--act` takes `minmax` or a percentile such as `p99.99`. `--plus rtn|search|gptq|plus --scales host.json` switches to the per-group quantizer, which also writes the per-channel and per-token input scales the host applies.

| Command | Use |
| --- | --- |
| `dxcc cnn` | a convolutional network (Conv, activations, residual Add, pooling) as one graph, with `--check` and `--emulate` for the host model |
| `dxcc rewrite` | ONNX rewrites that keep more of a model on the NPU (`pow2`, `div-const`, `softmax`, `rmsnorm`, `rotate-half`) |
| `dxcc inspect FILE [--commands]` | sections, commands and named fields |
| `dxcc sim FILE --input x.npy -o y.npy` | run a linear-layer file on the host with the device's INT8 arithmetic |
| `dxcc check model.onnx FILE --input x.npy` | compare with the float model and with device outputs |
| `dxcc validate FILE...` | static command-stream checks before a device run |
| `dxcc pack IN OUT --bits auto` | store a file's weights packed at 6, 4 or 2 bits (`--unpack` restores INT8) |
| `dxcc roundtrip`, `reemit`, `diff`, `refcheck`, `testgen` | format and reference tests |

## Packed weights

A DX-M1 also reads weights stored with 6, 4 or 2 bits, so each token reads fewer bytes. `dxcc pack` rewrites a compiled file this way, and `dxcc ffn2 --bits` and `dxcc sconv --bits` build packed graphs directly. With 6-bit weights throughout, LFM3-1.7B decodes in 41.3 ms per token on a DX-M1 instead of 48.6 ms at INT8. [BENCHMARKS.md](BENCHMARKS.md#packed-weights) gives the conditions and accuracy, and [FORMAT.md](FORMAT.md#3a-packed-weights) the layout.

## Run

```sh
dx_open_rt --model model.dxnn --inputs inputs/ --outputs outputs/ --frames 4
```

`inputs/x_0.bin` holds the raw float32 input of frame 0 for an input named `x`.

## Sources

The format was learned from DX-COM outputs on ONNX models we wrote, from runs on our own DX-M1 modules, from the DX-RT sources DEEPX publishes on GitHub under its own license (read for facts only), and from DEEPX's GPL driver headers and public documentation. [FORMAT.md](FORMAT.md) gives the evidence for each field and [ORIGINS.md](ORIGINS.md) the sources. No DEEPX binary was disassembled and no DEEPX code is included. `tools/oracle/` builds reference files with DX-COM for testing; DX-COM is not part of this project.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
