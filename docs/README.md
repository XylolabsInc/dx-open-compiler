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
| [DXNN files from dxcc](dxnn-format.md) | Version strings, header size |
| [Command streams](command-stream.md) | Read and compare them |
| [Benchmarks](../BENCHMARKS.md), [vision results](results.md) | Speed and accuracy |
| [Glossary](glossary.md) | Terms |

Related: [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite) with the [DX-M1 wiki](https://github.com/XylolabsInc/dx-open-suite/blob/main/docs/wiki/README.md), [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime), [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver).
