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
command streams before they reach a card, packs weights to 6, 4 or 2 bits,
and builds `.dxpack` bundles for [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).

## Requirements

- Release binary: Linux x86-64, plus Bash, Git, curl, tar and `sha256sum` or `shasum`.
- Source build: Rust 1.98 or newer and a C compiler. It builds and runs on
  Linux and macOS.
- Compiling, simulating and validating need no card. Running the output needs
  a DX-M1 with [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver)
  and dx-open-runtime.

## Install

The release binary goes to `~/.local/bin`:

```sh
git clone --depth 1 https://github.com/XylolabsInc/dx-open-compiler.git
cd dx-open-compiler
./scripts/install.sh --prebuilt
export PATH="$HOME/.local/bin:$PATH"
./scripts/quickstart.sh
```

To build from source instead, run `./scripts/install.sh`. It builds in
`target/` and installs to `~/.local/bin` (change with `--prefix`); `--check`
also runs the workspace tests.

`quickstart.sh` generates a one-layer ONNX model, compiles it, validates the
command stream and compares the simulated output with FP32, then prints
`dxcc quickstart PASS`.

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

## Run it on a DX-M1

`testgen` also wrote `inputs/x_<frame>.bin`, the raw input files that
`dx_open_rt` reads. On a host with the driver and runtime installed, run them
on the card and compare. The `python3` line needs NumPy (`pip install numpy`,
in a virtual environment on Debian and Ubuntu):

```sh
dx_open_rt --model linear.dxnn --inputs inputs --outputs outputs --frames 4
python3 -c 'import numpy as np; np.save("device.npy", np.stack([np.fromfile(f"outputs/y_{i}.bin", np.float32) for i in range(4)]))'
dxcc check model.onnx linear.dxnn --input inputs.npy --device device.npy
```

With `--device`, each line also shows the card's cosine similarity to FP32 and
its largest difference from the simulator, relative to the simulator's peak.

## Commands

`dxcc --help` lists every command and `dxcc COMMAND --help` its options. The
main ones:

| Command | Use |
| --- | --- |
| `compile` | ONNX to DXNN. `--plus` selects per-group quantization, with `--bits 6/4/2` and `--importance` from a llama.cpp imatrix |
| `cnn` | INT8 CNNs in one graph (`--rgb`, `--resident`, `--calib-method`, `--emulate`) |
| `ffn2`, `sconv`, `mega`, `lfm-chain`, `gemma4-mega` | Fused LLM blocks built from prepared weight directories |
| `pack` | Repack weights to 6, 4 or 2 bits (`--unpack` restores INT8) |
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

## Quickstart for agents

From the checkout, with Rust 1.98 or newer and a C compiler, build into a
fresh prefix and run the smoke test. No card is needed, and this also works on
macOS.

```sh
prefix=$(mktemp -d "${TMPDIR:-/tmp}/dx-open-compiler.XXXXXX")
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$prefix/target}" ./scripts/install.sh --prefix "$prefix"
DXCC="$prefix/bin/dxcc" ./scripts/quickstart.sh
```

Each command exits 0 on success; stop at the first nonzero exit. The last line
of a good run is `dxcc quickstart PASS`. The smoke test never opens a card,
even when `/dev/dxrt0` exists. [AGENTS.md](AGENTS.md) lists the workspace test
and lint commands.

## Documentation

[docs/README.md](docs/README.md) covers the compiler pipeline, the DXNN format,
the simulator, CNN and LLM lowering, quantization and validation.
[FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md) and [FORMAT_EXT.md](FORMAT_EXT.md) specify the file
format and command stream word by word.

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
