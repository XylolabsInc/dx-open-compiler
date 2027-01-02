<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">xylo-npu-compiler: ONNX and LLM compiler for NPUs</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://github.com/XylolabsInc/xylo-npu-compiler/actions/workflows/simulator.yml"><img src="https://img.shields.io/github/actions/workflow/status/XylolabsInc/xylo-npu-compiler/simulator.yml?branch=main&amp;label=CI" alt="CI status"></a>
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Compilers for two NPU backends, both feeding [xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime):

- **`dxcc`** compiles ONNX models and LLM blocks to DXNN v9 files for the
  DEEPX DX-M1. It also simulates compiled linear layers on the host, checks
  command streams before they reach a card, packs weights to 7, 6, 5, 4 or 2
  bits and builds `.dxpack` bundles.
- **`n40c`** compiles ONNX graphs and Hugging Face checkpoints to `.n40pack`
  bundles for the npu40 backend (a PCIe NPU card and a USB NPU stick); see
  [docs/npu40/README.md](docs/npu40/README.md).

Both write [XyloQ](#npu40-and-xyloq) bundles when the output name ends in `.xyloq`.

## npu40 and XyloQ

`n40c` installs with `scripts/npu40/install.sh` (prebuilt Linux x86-64 binaries in the release; aarch64 archives are attached for manual download); commands are in [docs/npu40/README.md](docs/npu40/README.md).
XyloQ 1.0 is one bundle format for both backends. Pass an output ending in
`.xyloq` to `dxcc bundle`, `dxcc convert-dir` or an `n40c` bundle writer, then
run the bundle with the runtime for its target. For linear graphs, `dxcc sim`
and `dxcc check` accept bundle paths and take `--graph NAME` to select a
graph from a bundle with multiple graphs. For npu40 ONNX bundles, use
`n40c check-onnx-pack MODEL.onnx BUNDLE.xyloq`. For general bundle inspection,
use the runtime's `xyloq info` and `xyloq verify` commands.
The [XyloQ smoke test](https://github.com/XylolabsInc/xylo-npu-runtime/blob/v0.18.0/docs/xyloq-e2e.md)
passed end to end in simulation on both backends. On a small linear model,
the minimum cosine similarity to FP32 was 0.999961 on DX-M1 and 0.999134 on
npu40.
One DX-M1 card ran all four frames from the compiler v0.13.0 smoke bundle.
The runtime simulator and card produced identical 4,096-byte outputs.
npu40 card execution is untested.

[Compiler v0.14.0](https://github.com/XylolabsInc/xylo-npu-compiler/releases/tag/v0.14.0)
provides Linux x86-64 and aarch64 archives for both backends.

## DX-M1 card checks

On one DX-M1, the two Qwen3-VL 2B vision frames matched simulation byte
for byte. Vision took 1.858 s at 448×448 and 3.373 s at 640×480.

## Quickstart with agents

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/xylo-npu-compiler by following its docs/agent-quickstart.md
```

## Slowstart for humans

On Linux x86-64 or aarch64 you need only curl and tar. This installs `dxcc` and `dxcc-sim` in `~/.local/bin`, makes a small test model, compiles it and compares the compiled file with the original on a simulated DX-M1:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-compiler/main/scripts/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
dxcc testgen --k 64 --n 64 -o probe
cd probe
dxcc compile model.onnx --calib calib.npy --weights gptq -o linear.dxnn
dxcc check model.onnx linear.dxnn --input inputs.npy
```

```text
sample 0: cos(sim, fp32) 0.999978 rel_rms 7.282e-3
sample 1: cos(sim, fp32) 0.999982 rel_rms 6.758e-3
sample 2: cos(sim, fp32) 0.999945 rel_rms 1.059e-2
sample 3: cos(sim, fp32) 0.999982 rel_rms 6.655e-3
```

The cosine (`cos(sim, fp32)`) is 1 when the compiled model gives the same output as the float one, and `rel_rms` is the relative error. `linear.dxnn` is ready for the card; [xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime) runs it there.

On macOS, or to build it yourself, install Rust 1.101 or newer and a C compiler, clone this repository, run `./scripts/install.sh` in it and add `~/.local/bin` to `PATH` as above. [docs/architecture/](docs/architecture/README.md) explains the chips, [docs/compiler-internals.md](docs/compiler-internals.md) the pipeline.

## Compile and check a model

`dxcc testgen` writes a random linear layer, a calibration set and four input
frames. `compile` takes calibration inputs as float32 `.npy` with samples on
the first axis; `--weights` picks `minmax` (default), `mse`, `gptq` or
`gptq-mse`. `validate` exits 1 on any bad checksum, SRAM word or DMA range:

```sh
dxcc validate linear.dxnn
```

`check` runs the file through the host simulator and prints, per sample, cosine
similarity and relative RMS error against the float model. It sets no pass
threshold.

## Commands

`dxcc --help` lists every command and `dxcc COMMAND --help` its options. The
main ones:

| Command | Use |
| --- | --- |
| `compile` | Compile supported ONNX models, including single constant-weight MatMul and 1×1 Conv projections. `--prefill-seq` selects fixed-row prefill. `--plus` selects per-group quantization, with `--bits 7/6/5/4/2` and `--importance` from a llama.cpp imatrix |
| `linear`, `prefill-linear` | Rebuild decode and fixed-row prefill projections from prepared quantized weights and scales |
| `cnn` | INT8 CNNs in one graph (`--rgb`, `--resident`, `--calib-method`, `--emulate`) |
| `ffn2`, `sconv`, `mega`, `lfm-chain`, `gemma4-mega` | Fused LLM blocks built from prepared weight directories |
| `pack` | Repack weights to 7, 6, 5, 4 or 2 bits (`--unpack` restores INT8) |
| `inspect`, `sim`, `check`, `validate` | Read, host-simulate, compare and check DXNN files |
| `bundle`, `convert-dir`, `inspect-bundle` | Build and inspect `.dxpack` bundles (`convert-dir` takes a `pack/` + `graphs/` directory) |
| `ext-attach`, `ext-inspect` | Add or read the optional `xylo_ext` metadata section |
| `rewrite` | ONNX rewrites (`pow2`, `div-const`, `softmax`, `rmsnorm`, `rotate-half`) |

LLM packs come from the scripts in `tools/llm/`: `qwen3_plus.py build
--bits-map` sets per-group weight widths and `bits_search.py` picks them for a
size budget ([quantization guide](docs/quantization-and-calibration.md#mixed-widths-and-importance-matrices)).
The published-pack sweep rebuilt 4,102 of 4,106 projection paths from prepared
tensors across 35 packs, with bit-for-bit simulator matches. ONNX compilation
calibrates and quantizes the projection. Whole attention graphs with a KV cache
still run on the host.
Multi-input CNNs take extra calibration arrays through repeated
`--calib-extra` ([CNN lowering](docs/cnn-lowering.md)).

The published Qwen3-0.6B pack decodes at 42.2 tokens per second on the DX-M1 with 128 prompt tokens and 128 greedy output tokens. [Pack benchmark](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX/blob/bf0263b3ebcd418fa824656a091faf9d8d505d82/BENCHMARKS.md#L30)
[BENCHMARKS.md](BENCHMARKS.md) has the other models.

## Compared with DX-COM

DX-COM is DEEPX's own compiler. The LLM rows use graphs from DX-COM 2.5.1; the vision rows use DEEPX's own Q-Lite and Q-Pro files.

| Measurement | DX-COM | dxcc |
| --- | ---: | ---: |
| ResNet-50, 3 cores, frames/s | 1048.3 to 1077.0 (Q-Lite) | **1159.9 to 1163.4** |
| ResNet-50, ImageNet top-1 | 81.06% (Q-Lite), 81.12% (Q-Pro) | 81.14% |
| MobileNetV2, 3 cores, frames/s | 3479.4 to 3488.5 (Q-Lite) | **4001.4 to 4002.1** |
| MobileNetV2, ImageNet top-1 | 72.64% (Q-Lite), 73.04% (Q-Pro) | 73.28% |
| LFM3-1.7B decode, fused `dxcc` graphs, ms per token (lower is better) | 56.0 | **51.2** |
| LFM3-1.7B prefill feed-forward block, 128 rows, 1 core, device ms (lower is better) | **4.80** | 10.77 |
| Qwen3-0.6B whole pack, WikiText-2 KL to FP32 (lower is better) | 0.0446 | **0.0146** |
| Qwen3-0.6B whole pack, chat KL to FP32 (lower is better) | **0.0314** | 0.0438 |
| LFM3-1.7B whole pack, WikiText-2 KL to FP32 (lower is better) | 0.0480 | **0.0268** |
| LFM3-1.7B whole pack, chat KL to FP32 (lower is better) | **0.0236** | 0.0655 |

The frame rates compare DEEPX's files on its DX-RT runtime with `dxcc` files on xylo-npu-runtime. Top-1 is over 5,000 ImageNet images. The decode row uses xylo-npu-runtime for both; its `dxcc` build fuses the feed-forward and ShortConv blocks and keeps DX-COM's attention and LM head graphs. Unfused packs decode at the same speed as DX-COM's. The prefill row compares one `dxcc` graph that moves 1.5 MB per call with two DX-COM graphs that move 13.25 MB; the times leave out these transfers and the host work between the two graphs. The `dxcc` packs are calibrated on WikiText and DX-COM's LFM3 pack on chat text. [BENCHMARKS.md](BENCHMARKS.md) has the conditions, the fused builds' KL and the [layer coverage](BENCHMARKS.md#coverage-vs-dx-com-251), and [docs/results.md](docs/results.md) the vision runs.

## Documentation

[docs/README.md](docs/README.md) lists all pages. [FORMAT.md](FORMAT.md) and
[FORMAT_EXT.md](FORMAT_EXT.md) describe the files and commands that `dxcc`
writes.

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
