<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">npu40 backend: n40c</h1>

<p align="center">
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Rust-007ec6" alt="Language Rust">
  <a href="docs/cli-and-api.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

`n40c` compiles ONNX graphs and Hugging Face language model checkpoints into `.n40pack` bundles for [xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime). It also inspects, validates, diffs, and simulates `.n40` containers without hardware.

## Targets

| Hardware | Target profile | Driver | Status |
| --- | --- | --- | --- |
| PCIe NPU card | `npu40-rb` (default) | [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver) | Supported |
| USB NPU stick | `npu40u-rb-usb` | [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver) | In development (simulator only) |

## Quickstart

On Linux x86-64, install the prebuilt binary into `~/.local/bin`, generate a synthetic convolution model, compile it, and compare the simulated bundle output with FP32:

```sh
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-compiler/main/scripts/npu40/install.sh | bash -s -- --prebuilt
export PATH="$HOME/.local/bin:$PATH"
n40c testgen conv -o conv.onnx
n40c compile-onnx-pack conv.onnx -o conv.n40pack
n40c check-onnx-pack conv.onnx conv.n40pack
```

To build from source (Linux or macOS), install Rust 1.101 or newer and a C compiler, clone the repository, and run `./scripts/npu40/install.sh`. See [docs/install.md](install.md).

## Common workflows

Compile and check a XyloQ ONNX bundle for `npu40-rt`.

```sh
n40c compile-onnx-pack model.onnx -o model.xyloq --calib calib.npy
n40c check-onnx-pack model.onnx model.xyloq
```

Compile a Hugging Face LLM checkpoint:

```sh
n40c compile-llm --model-dir ./Qwen3-1.7B -o qwen3-1.7b-w8a16.n40pack \
  --bits 8 --lm-head-bits 8 --act-bits 16 --out-bits 16 \
  --core-mode global8 --prefill-batch 64 --fuse-qkv-mlp --n40-version 8 \
  --calib-tokens-file calib.txt
n40c eval-llm-kl --model-dir ./Qwen3-1.7B --pack qwen3-1.7b-w8a16.n40pack \
  --tokens-file heldout.txt
```

Inspect and check containers or bundles:

```sh
n40c inspect model.n40 --mma --relocs
n40c validate model.n40
n40c inspect-bundle pack.n40pack --verify
n40c sim model.n40 --inputs x.npy --outputs out/
```

## Documentation

- [docs/install.md](install.md): prebuilt installation, source builds, and smoke tests.
- [docs/cli-and-api.md](cli-and-api.md): `n40c` subcommands, flags, and Rust workspace crates.
- [docs/models.md](models.md): supported ONNX operators, dense LLMs, multimodal encoders, and MoE models.
- [docs/quantization.md](quantization.md): quantization methods, bitwidths, calibration, `imatrix`, and `--bits-map`.
- [docs/simulator.md](simulator.md): `n40c sim`, `check`, and `eval-llm-kl`.
- [docs/formats.md](formats.md): `.n40`, `.n40pack`, `xylo_ext`, and `onnx_pack_plan.json`.

## Related repositories

[xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime), [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver), [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver).

## License

[Apache-2.0](../../LICENSE), like the rest of this repository ([NOTICE](../../NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
