<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-compiler: ONNX and LLM compiler for the DEEPX DX-M1 NPU</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://github.com/XylolabsInc/dx-open-compiler/actions/workflows/simulator.yml"><img src="https://img.shields.io/github/actions/workflow/status/XylolabsInc/dx-open-compiler/simulator.yml?branch=main&amp;label=CI" alt="CI status"></a>
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

`dxcc` compiles ONNX models and LLM blocks to DXNN v9 files for the
DEEPX DX-M1. It also simulates compiled linear layers on the host, checks
command streams before they reach a card, packs weights to 7, 6, 5, 4 or 2 bits,
and builds `.dxpack` bundles for [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).

## Quickstart for humans

On Linux x86-64 you need only curl and tar. This installs `dxcc` in `~/.local/bin`, makes a small test model, compiles it and compares the compiled file with the original on a simulated DX-M1:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-compiler/main/scripts/install.sh | bash -s -- --prebuilt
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

The cosine (`cos(sim, fp32)`) is 1 when the compiled model gives the same output as the float one, and `rel_rms` is the relative error. `linear.dxnn` is ready for the card; [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) runs it there.

On macOS, or to build it yourself, install Rust 1.98 or newer and a C compiler, clone this repository and run `./scripts/install.sh`. [docs/README.md](docs/README.md) explains the pipeline.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/dx-open-compiler for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should end with:
dxcc quickstart PASS
Ask me before you use sudo, install a driver or open a card.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions and fixes for common errors.

## Compile and check a model

`dxcc testgen` writes a random linear layer, a calibration set and four input
frames, so you can try every step without your own model:

```sh
dxcc testgen --k 64 --n 64 -o probe
cd probe
dxcc compile model.onnx --calib calib.npy --weights gptq -o linear.dxnn
dxcc validate linear.dxnn
dxcc check model.onnx linear.dxnn --input inputs.npy
```

`compile` takes calibration inputs as float32 `.npy` with samples on the first
axis; `--weights` picks `minmax` (default), `mse`, `gptq` or `gptq-mse`.
`validate` exits 1 on any bad checksum, SRAM word or DMA range. `check` runs
the file through the host simulator and prints, per sample, cosine similarity
and relative RMS error against the float model. It sets no pass threshold.

```text
sample 0: cos(sim, fp32) 0.999978 rel_rms 7.282e-3
```

## Commands

`dxcc --help` lists every command and `dxcc COMMAND --help` its options. The
main ones:

| Command | Use |
| --- | --- |
| `compile` | ONNX to DXNN. `--plus` selects per-group quantization, with `--bits 7/6/5/4/2` and `--importance` from a llama.cpp imatrix |
| `cnn` | INT8 CNNs in one graph (`--rgb`, `--resident`, `--calib-method`, `--emulate`) |
| `ffn2`, `sconv`, `mega`, `lfm-chain`, `gemma4-mega` | Fused LLM blocks built from prepared weight directories |
| `pack` | Repack weights to 7, 6, 5, 4 or 2 bits (`--unpack` restores INT8) |
| `inspect`, `sim`, `check`, `validate` | Read, host-simulate, compare and check DXNN files |
| `bundle`, `convert-dir`, `inspect-bundle` | Build and inspect `.dxpack` bundles (`convert-dir` takes a `pack/` + `graphs/` directory) |
| `ext-attach`, `ext-inspect` | Add or read the optional `xylo_ext` metadata section |
| `rewrite` | ONNX rewrites (`pow2`, `div-const`, `softmax`, `rmsnorm`, `rotate-half`) |

LLM packs come from the scripts in `tools/llm/`: `qwen3_plus.py build
--bits-map` sets per-group weight widths and `bits_search.py` picks them for a
size budget ([quantization guide](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/quantization-and-calibration.md)).
Multi-input CNNs take extra calibration arrays through repeated
`--calib-extra` ([CNN lowering](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/cnn-lowering.md)).

Qwen3-0.6B compiled with `dxcc` decoded
[46.43 tokens per second](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md#open-compiler-dxcc-int8-llm-and-vlm-scoreboard-17-models-dxm1-open-322)
on a DX-M1 with INT8 weights, a 128-token prompt and 128 greedy tokens.
[BENCHMARKS.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/BENCHMARKS.md) has the other models.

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

The frame rates compare whole stacks: DEEPX's files on its DX-RT runtime against `dxcc` files on dx-open-runtime. ImageNet top-1 is over 5,000 images. The decode row uses dx-open-runtime for both. Its `dxcc` build fuses the feed-forward and ShortConv blocks and keeps DX-COM's attention and LM head graphs. Whole packs compiled with `dxcc` decode at the same speed as DX-COM's. In the prefill row, `dxcc` runs the block as one graph with two input planes, which doubles the multiplies but moves 1.5 MB per call instead of 13.25 MB. DX-COM's time is for two separate graphs and leaves out the transfers and the host work between them. The whole `dxcc` packs were calibrated on WikiText, and DX-COM's LFM3 pack on chat text. [BENCHMARKS.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/BENCHMARKS.md) has the conditions, the fused builds' KL and the [layer coverage](https://github.com/XylolabsInc/dx-open-compiler/blob/main/BENCHMARKS.md); [docs/results.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/results.md) has the vision runs.

## Documentation

[docs/README.md](docs/README.md) covers the compiler pipeline, the DXNN format,
the simulator, CNN and LLM lowering, quantization and validation.
[FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md) and [FORMAT_EXT.md](FORMAT_EXT.md) specify the file
format and command stream word by word.

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
