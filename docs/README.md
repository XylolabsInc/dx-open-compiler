# Compiler engineering docs

Start with [Architecture](architecture.md) and read [Validation](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/validation.md) before sending a new graph to DX-M1.

| Topic | What it covers |
| --- | --- |
| [DXNN format](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/dxnn-format.md) | File layout, graph metadata, compatibility profiles, bundles |
| [Simulator](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/simulator.md) | Host command execution, accuracy, approximate latency |
| [Command stream](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/command-stream.md) | Command fields, tiling, memory, reference diffs |
| [CNN lowering](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/cnn-lowering.md) | Operator patterns, SRAM scheduling, YOLO11n graph cut |
| [LLM graphs](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/llm-graphs.md) | Decode, prefill, FFN slices, host contracts |
| [Quantization and calibration](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/quantization-and-calibration.md) | Activation grids, weight preparation, accuracy limits |
| [Results](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/results.md) | Sizes, throughput, accuracy, measurement conditions |
| [Glossary](glossary.md) | Terms in code and measurements |

Word-level format and command stream specification: [FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md). Benchmarks: [BENCHMARKS.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/BENCHMARKS.md).
