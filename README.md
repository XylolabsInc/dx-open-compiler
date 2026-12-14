<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg">
  <img alt="Xylolabs" src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" width="256" height="40">
</picture>

<h1>dx-open-compiler</h1>

[License](LICENSE) · [Rust 1.98](Cargo.toml) · [Format](FORMAT.md) · [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) · [Hugging Face](https://huggingface.co/Xylolabs)

</div>

dx-open-compiler compiles ONNX models into DXNN v9 files for the DEEPX DX-M1 NPU. It has its own INT8 quantizer, uses no DEEPX software, and its files run with [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).

## Status

| Layers | State | Same file as DX-COM* | On a DX-M1 |
| --- | --- | --- | --- |
| Linear: 1x1 conv, MatMul, Gemm (8 to 24576 inputs, any output width) | works | 449 of 450 | cosine to float ≥ 0.99994 |
| Conv 1x1 and 3x3, depthwise 3x3 (common shapes) | works | 74 of 78 | cosine to float ≥ 0.99995 |
| Whole LLM packs (Qwen3-0.6B, LFM3-1.7B) | works | | [BENCHMARKS.md](BENCHMARKS.md) |
| Feed-forward block in one graph | experimental | | in progress |
| Pooling, ONNX activations and elementwise ops, multi-layer ONNX graphs | not yet | | |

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
| `dxcc rewrite` | ONNX rewrites that keep more of a model on the NPU (`pow2`, `div-const`, `softmax`, `rmsnorm`, `rotate-half`) |
| `dxcc inspect FILE [--commands]` | sections, commands and named fields |
| `dxcc sim FILE --input x.npy -o y.npy` | run a linear-layer file on the host with the device's INT8 arithmetic |
| `dxcc check model.onnx FILE --input x.npy` | compare with the float model and with device outputs |
| `dxcc validate FILE...` | static command-stream checks before a device run |
| `dxcc roundtrip`, `reemit`, `diff`, `refcheck`, `testgen` | format and reference tests |

## Run

```sh
dx_open_rt --model model.dxnn --inputs inputs/ --outputs outputs/ --frames 4
```

`inputs/x_0.bin` holds the raw float32 input of frame 0 for an input named `x`.

## Sources

The format was learned from DX-COM outputs on ONNX models we wrote, from runs on our own DX-M1 modules, from the DX-RT sources DEEPX publishes on GitHub under its own license (read for facts only), and from DEEPX's GPL driver headers and public documentation. [FORMAT.md](FORMAT.md) gives the evidence for each field and [ORIGINS.md](ORIGINS.md) the sources. No DEEPX binary was disassembled and no DEEPX code is included. `tools/oracle/` builds reference files with DX-COM for testing; DX-COM is not part of this project.

## License

MIT, see [LICENSE](LICENSE).
