# Compiler engineering docs

Start with [Architecture](architecture.md) and read [Validation](validation.md) before sending a new graph to DX-M1.

| Topic | What it covers |
| --- | --- |
| [DXNN format](dxnn-format.md) | File layout, graph metadata, compatibility profiles, bundles |
| [Simulator](simulator.md) | Host command execution, accuracy, approximate latency |
| [Command stream](command-stream.md) | Command fields, tiling, memory, reference diffs |
| [CNN lowering](cnn-lowering.md) | Operator patterns, SRAM scheduling, YOLO11n graph cut |
| [LLM graphs](llm-graphs.md) | Decode, prefill, FFN slices, host contracts |
| [Quantization and calibration](quantization-and-calibration.md) | Activation grids, weight preparation, accuracy limits |
| [Results](results.md) | Sizes, throughput, accuracy, measurement conditions |
| [Glossary](glossary.md) | Terms in code and measurements |

Word-level format and command stream specification: [FORMAT.md](../FORMAT.md). Benchmarks: [BENCHMARKS.md](../BENCHMARKS.md).
