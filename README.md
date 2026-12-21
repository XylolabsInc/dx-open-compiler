<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-compiler</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="https://github.com/XylolabsInc/dx-open-compiler/actions/workflows/simulator.yml"><img src="https://img.shields.io/github/actions/workflow/status/XylolabsInc/dx-open-compiler/simulator.yml?branch=main&amp;label=CI" alt="CI status"></a>
  <a href="https://huggingface.co/collections/Xylolabs/deepx-npu-6b1e5fb272765c22db796cf5"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

`dxcc` compiles ONNX graphs and LLM blocks to DXNN v9 for DEEPX DX-M1.
It can simulate a linear layer and compare the result with the original FP32 model.

## Install and first run

On Linux x86-64, use Git, Bash, curl, tar and `sha256sum` or `shasum`. The
installer checks the release archive and puts `dxcc` in `~/.local/bin` by default.

```sh
git clone --depth 1 https://github.com/XylolabsInc/dx-open-compiler.git && cd dx-open-compiler &&
./scripts/install.sh --prebuilt &&
DXCC="${PREFIX:-$HOME/.local}/bin/dxcc" ./scripts/quickstart.sh
```

For the CLI examples below, run `export PATH="${PREFIX:-$HOME/.local}/bin:$PATH"`.

## Quickstart for agents

From the checkout, use Bash, Rust 1.98+ (Cargo), a C compiler and Make.
Build and test the new binary in a fresh prefix.

```sh
prefix=$(mktemp -d "${TMPDIR:-/tmp}/dx-open-compiler.XXXXXX") &&
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$prefix/target}" ./scripts/install.sh --prefix "$prefix" &&
DXCC="$prefix/bin/dxcc" ./scripts/quickstart.sh
```

Exit 0 and `dxcc quickstart PASS` mean compilation, command validation and
the FP32 comparison finished. `dxcc check` prints cosine similarity and relative
RMS error for four generated samples. It sets no accuracy threshold.
Stop on any nonzero exit. The test always runs on the host, even if
`test -c /dev/dxrt0` finds a Linux device node (0 present, 1 absent).
See [AGENTS.md](AGENTS.md) for workspace tests.

## Compile a model

With a linear ONNX model and calibration and input arrays, run the same checks
on your own data.

```sh
dxcc compile model.onnx --calib calib.npy -o model.dxnn --weights gptq
dxcc validate model.dxnn
dxcc check model.onnx model.dxnn --input inputs.npy
```

Qwen3-0.6B compiled with `dxcc` decoded
[46.43 tokens per second](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md#open-compiler-dxcc-int8-llm-and-vlm-scoreboard-17-models-dxm1-open-322)
on DX-M1 with INT8 weights, greedy decoding and 128 tokens each for input and output.

## CLI commands

| Command | Action |
| --- | --- |
| `dxcc compile` | Compile ONNX (`minmax`/`mse`/`gptq`/`--plus`; with `--plus`, `--bits 6/4/2` and `--importance` from a llama.cpp imatrix) |
| `dxcc ffn2` | Build a gated FFN with a two-plane down projection (`--rows N` for prefill, `--bits W` for weights) |
| `dxcc sconv` | Build an LFM3 ShortConv graph (`--bits W` for both projections or `--bits W1,W2` for separate widths) |
| `dxcc vla-row` | Re-emit a compiled VLA row projection for host-encoded INT8 rows (`--two-plane`) |
| `dxcc pack` | Repack weights to 6/4/2-bit (`--compact-prefetch` relocates raw prefetches, `--unpack` restores INT8) |
| `dxcc cnn` | Compile INT8 CNNs (`--rgb`, `--rgb-formatter`, `--no-resident`, `--calib-method`, `--outputs`/`--host-in`/`--host-out`, `--probe`, `--emulate`) |
| `dxcc rewrite` | ONNX rewrites (`pow2`, `div-const`, `softmax`, `rmsnorm`, `rotate-half`) |
| `dxcc inspect` / `sim` / `check` / `validate` | Inspect, host-simulate, compare, and validate DXNN command streams |
| `dxcc ext-attach` / `ext-inspect` | Attach or inspect optional `xylo_ext` metadata in `.dxnn` v9 |
| `dxcc bundle` / `convert-dir` / `inspect-bundle` | Build, convert (`pack/` + `graphs/`), and inspect `.dxpack` (`DXPK` v1) shared-weight bundles |

Per-group weight widths for LLM packs come from `tools/llm/qwen3_plus.py build --bits-map`, and `tools/llm/bits_search.py` picks them for a size budget ([quantization-and-calibration.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/quantization-and-calibration.md)).

[Benchmark results and compiler comparisons](https://github.com/XylolabsInc/dx-open-compiler/blob/main/BENCHMARKS.md)

Multi-input CNNs pass extra calibration arrays via repeated `--calib-extra` (details in [docs/cnn-lowering.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/cnn-lowering.md)).

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
