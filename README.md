<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">dx-open-compiler</h1>

<p align="center"><b>Open-source Rust compiler for LLMs and vision models on DEEPX NPUs</b></p>

<p align="center">
  <img alt="LLMs: supported" src="https://img.shields.io/badge/LLMs-supported-41B9B9">
  <img alt="Packed weights: 6/4/2-bit" src="https://img.shields.io/badge/packed%20weights-6%2F4%2F2--bit-41B9B9">
  <img alt="CNN graphs: partial" src="https://img.shields.io/badge/CNN%20graphs-partial-D9A441">
  <br>
  <img alt="DEEPX DX-M1" src="https://img.shields.io/badge/DEEPX-DX--M1-0B4F9C">
  <img alt="Rust 1.98+" src="https://img.shields.io/badge/Rust-1.98%2B-B7410E?logo=rust&amp;logoColor=white">
  <img alt="ONNX" src="https://img.shields.io/badge/ONNX-input-005CED?logo=onnx&amp;logoColor=white">
  <img alt="DXNN v9" src="https://img.shields.io/badge/DXNN-v9-555555">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

dx-open-compiler (`dxcc`) compiles ONNX models and transformer blocks into DXNN v9 files for the DEEPX DX-M1 NPU without vendor `dx-com`. It builds LLM and VLM decoder graphs (linear projections, fused two-plane FFN and ShortConv blocks, 128-token prefill tiles, and packed 6-, 4-, and 2-bit weights) as well as INT8 CNN graphs, using its own quantizer. Output files run on [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).

## LLM performance vs stock DX-COM

Runs on DEEPX DX-M1 (firmware 2.7.6) with [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) (Rust build). Token-level KL and top-1 compare logits with FP32 on WikiText-2 (8 × 512 tokens) and 8 chat prompts (16 generated tokens each); decode times are means of 5 alternating 128-token rounds on the same runtime build.

| Model | Compiler / Graph setup | WikiText-2 KL | top-1 | Chat KL | top-1 | Decode (ms/tok) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | Stock `DX-COM 2.5.1` pack (INT8) | 0.0446 | 88.4% | 0.0314 | 92.9% | 27.9 |
| Qwen3-0.6B | `dxcc` whole pack (INT8, WikiText calib) | 0.0146 | 93.4% | 0.0438 | 89.7% | 28.0* |
| Qwen3-0.6B | `dxcc` fused two-plane FFN (`dxcc ffn2`, INT8) | 0.0138 | 92.3% | 0.0125 | 97.4% | 25.4 |
| LFM3-1.7B | Stock `DX-COM 2.5.1` deployed pack (`96 + head`, INT8) | 0.0488 | 88.4% | 0.0264 | 90.1% | 56.0 |
| LFM3-1.7B | `dxcc` whole pack (INT8, WikiText calib) | 0.0268 | 91.0% | 0.0655 | 84.8% | 56.7* |
| LFM3-1.7B | `dxcc` fused FFN (2 K-slices) + ShortConv (`59 + head`, INT8) | 0.0180 | 93.0% | 0.0075 | 94.4% | 51.2 |

\* Whole-pack `dxcc` and `DX-COM 2.5.1` emit identical command streams and run at the same decode speed (28.0 vs 28.2 ms per token on Qwen3-0.6B; 56.7 ms for both on LFM3-1.7B, where chat-calibrated DX-COM scores `0.0480` / `0.0236` KL). Fusing FFN and ShortConv with two-plane INT8 inputs cuts LFM3-1.7B graph calls from `96 + head` to `59 + head`, reduces latency from 56.0 to 51.2 ms per token (`1.09×`), and lowers WikiText-2 / Chat KL by `2.7×` / `3.5×`; on Qwen3-0.6B, fused FFN lowers latency from 27.9 to 25.4 ms per token (`1.10×`) and lowers KL by `3.2×` / `2.5×`. Reference `llama.cpp Q4_K_M` weights with FP32 activations score `0.117` / `0.266` KL on Qwen3-0.6B and `0.122` / `0.097` KL on LFM3-1.7B.

## Packed weights and prefill vs DX-COM

`DX-COM 2.5.1` writes INT8 weights only (its `wbit` argument leaves the command stream unchanged). `dxcc pack`, `dxcc ffn2 --bits`, and `dxcc sconv --bits` store 6-, 4-, and 2-bit packed weights directly for DX-M1 hardware. Each packed graph matches the same quantized values stored as INT8 byte for byte while reading fewer bytes per token. On LFM3-1.7B with `dxm1-open 3.2.2` (127 generated tokens; cool rounds start below 75 C, warm rounds run at 84 to 90 C):

| LFM3-1.7B (`dxm1-open 3.2.2`) | WikiText-2 KL | Chat KL | Answers | Decode cool (ms/tok) | Decode warm (ms/tok) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dxcc` fused FFN + ShortConv + packed W6 | 0.0474 | 0.0360 | 8 of 8 | 41.28 | 42.28 |
| `dxcc` fused FFN + ShortConv (INT8) | 0.0180 | 0.0075 | 7 of 8 | 48.57 | 53.29 |
| `llama.cpp Q4_K_M` weights, FP32 activations | 0.122 | 0.097 | 8 of 8 | - | - |

Single-block comparisons on DX-M1 (LFM3-1.7B shapes; INT8 linear command streams are identical between `DX-COM 2.5.1` and `dxcc`; 3-core throughput via `run_model`; 128-token prefill on `dxm1-open 3.2.2`, 1 core):

| Block | Stock `DX-COM 2.5.1` (INT8) | `dxcc` packed / fused | Details |
| --- | ---: | ---: | --- |
| Gate/up `2048 -> 15360` (3 cores, inf/s) | 1,368 | 1,819 (W6) / 2,668 (W4) / 3,858 (W2) | 1-core: 756 us INT8 -> 614 / 600 / 543 us |
| Down `7680 -> 2048` (3 cores, inf/s) | 2,705 | 3,520 (W6) / 4,890 (W4) / 6,615 (W2) | 1-core: 489 us INT8 -> 416 / 409 / 381 us |
| 128-token prefill FFN, layer 5 (INT8) | 4.80 ms, 13.25 MB transfer | 10.77 ms, 1.5 MB transfer | Two-plane 1-graph (`dxcc ffn2 --rows 128`), min cosine `0.99954` |

W6 cuts decode latency by 1.18× cool and 1.26× warm relative to fused INT8. Full tables, mixed-width emulation (4.75 to 6 bits per weight), and scripts are in [BENCHMARKS.md](BENCHMARKS.md) and [FORMAT.md](FORMAT.md#3a-packed-weights).

## Status vs DX-COM 2.5.1

| Layers | State | Same file as DX-COM 2.5.1* | On a DX-M1 |
| --- | --- | --- | --- |
| Linear: 1x1 conv, MatMul, Gemm (8 to 24,576 inputs, any output width) | works | 449 of 450 | cosine to float ≥ 0.99994 |
| Whole LLM packs (`dxcc compile --plus`: Qwen3-0.6B, LFM3-1.7B) | works | same streams | same speed, lower WikiText-2 KL ([BENCHMARKS.md](BENCHMARKS.md)) |
| Fused two-plane FFN and ShortConv (`dxcc ffn2`, `dxcc sconv`) | works | beyond DX-COM | 1.09× to 1.10× faster, 2.5× to 3.5× lower KL |
| 128-token prefill FFN (`dxcc ffn2 --rows 128`) | works | beyond DX-COM | 1.5 MB vs 13.25 MB transfer, min cosine 0.99954 |
| Packed 6-, 4-, and 2-bit weights (`dxcc pack`, `--bits`) | works | beyond DX-COM | 41.28 ms cool / 42.28 ms warm on LFM3-1.7B W6 |
| Conv 1x1 and 3x3, depthwise 3x3 (common shapes) | works | 74 of 78 | cosine to float ≥ 0.99995 (19 shapes) |
| CNN graphs: INT8 conv chains, ReLU/ReLU6/SiLU/HardSwish, residual Add, Max/AveragePool (`dxcc cnn`) | works | 99 of 105 | 28 graphs match the host model (99.7% to 99.9% bit-equal) |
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
| `dxcc ffn2 DIR -o ffn.dxnn [--rows N] [--bits W]` | two-plane INT8 or packed gated FFN block (`tools/llm/ffn2.py`) |
| `dxcc sconv DIR -o sconv.dxnn [--bits W]` | fused LFM3 ShortConv operator in one two-plane graph (`tools/llm/sconv.py`) |
| `dxcc pack IN OUT --bits auto` | store a file's weights packed at 6, 4 or 2 bits (`--unpack` restores INT8) |
| `dxcc cnn` | a convolutional network (Conv, activations, residual Add, pooling) as one graph, with `--check` and `--emulate` for the host model |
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

`inputs/x_0.bin` holds the raw float32 input of frame 0 for an input named `x`. Whole LLM packs run with `dx_open_llm` from [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).

## Sources

The format was learned from DX-COM outputs on ONNX models we wrote, from runs on our own DX-M1 modules, from the DX-RT sources DEEPX publishes on GitHub under its own license (read for facts only), and from DEEPX's GPL driver headers and public documentation. [FORMAT.md](FORMAT.md) gives the evidence for each field and [ORIGINS.md](ORIGINS.md) the sources. No DEEPX binary was disassembled and no DEEPX code is included. `tools/oracle/` builds reference files with DX-COM for testing; DX-COM is not part of this project.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
