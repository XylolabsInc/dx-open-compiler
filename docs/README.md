<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Compiler docs

Read [Validation](validation.md) before you send a new graph to a DX-M1.

| Topic | Content |
| --- | --- |
| [Agent quickstart](agent-quickstart.md) | Installation and smoke test |
| [NPU architecture](architecture/README.md) | How each chip works, one page each |
| [Compiler internals](compiler-internals.md) | Commands, crates, how to extend a lowering |
| [CNN lowering](cnn-lowering.md) | Supported operators, RGB input, YOLO11n |
| [LLM graphs](llm-graphs.md) | Decode, prefill and fused graphs |
| [Quantization and calibration](quantization-and-calibration.md) | Quantizers, weight widths, input ranges |
| [Validation](validation.md) | Checks on the host, first run on the card |
| [Simulator](simulator.md) | Run compiled graphs on the host |
| [FORMAT.md](../FORMAT.md) | File format and command fields |
| [FORMAT_EXT.md](../FORMAT_EXT.md) | `xylo_ext` and `.dxpack` |
| [DXNN files from dxcc](dxnn-format.md) | Version strings, header and parser limits, tensor layouts |
| [Command streams](command-stream.md) | Read and compare them |
| [Benchmarks](../BENCHMARKS.md), [vision results](results.md) | Speed and accuracy |
| [Glossary](glossary.md) | Compiler, runtime, and driver terms |

## npu40 backend (`n40c`)

| Topic | Content |
| --- | --- |
| [Overview](npu40/README.md) | Quickstart and common `n40c` workflows |
| [Install and build](npu40/install.md) | Prebuilt installation, source builds, smoke tests |
| [CLI and workspace API](npu40/cli-and-api.md) | `n40c` subcommands, flags, USB kernel JSON, Rust crates |
| [Supported models and operators](npu40/models.md) | ONNX offload/host ops, dense/MoE LLMs, Gemma 4 multimodal |
| [Quantization and calibration](npu40/quantization.md) | Weight methods, `--act-bits 16`, `--hadamard`, `--imatrix`, `--bits-map` |
| [Simulator and verification](npu40/simulator.md) | `n40c sim`, `check`, `check-onnx-pack`, `eval-llm-kl` |
| [File formats](npu40/formats.md) | `.n40`, `.n40pack`, `xylo_ext`, `onnx_pack_plan.json` |
| [Characterization suite notes](npu40/char-suite/SKIPPED.md) | Sparse grid and `char_manifest.json` |

Related: [xylo-npu-runtime docs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/README.md), [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver), [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver), [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver), [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite), [npu40-open-suite](https://github.com/XylolabsInc/npu40-open-suite).
