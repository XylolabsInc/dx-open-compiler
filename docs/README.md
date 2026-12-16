# Compiler engineering docs

Start with [Architecture](architecture.md) for a build from generated inputs. Read [Validation](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/validation.md) before sending a new graph to a DX-M1.

| Topic | What it covers |
| --- | --- |
| [DXNN format](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/dxnn-format.md) | File layout, graph metadata, compatibility profiles and bundles |
| [Simulator](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/simulator.md) | Host command execution, accuracy and approximate latency |
| [Command stream](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/command-stream.md) | Command fields, tiling, memory and comparisons with reference compiles |
| [CNN lowering](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/cnn-lowering.md) | Operator patterns, SRAM scheduling and the YOLO11n graph cut |
| [LLM graphs](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/llm-graphs.md) | Decode, prefill, feed-forward slices and host-side graph contracts |
| [Quantization and calibration](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/quantization-and-calibration.md) | Activation grids, weight preparation and accuracy failures |
| [Results](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/results.md) | Model size, throughput and accuracy with test conditions |
| [Glossary](glossary.md) | Terms used in code and in the measurements |

[FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md) records the word-level format. A silicon result comes from a run on our DX-M1 hardware. 