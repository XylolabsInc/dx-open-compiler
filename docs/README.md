# Compiler engineering docs

Start with [Architecture](architecture.md) for a build from generated inputs. Read [Validation](validation.md) before sending a new graph to a DX-M1.

| Topic | What it covers |
| --- | --- |
| [DXNN format](dxnn-format.md) | File layout, graph metadata, compatibility profiles and bundles |
| [Simulator](simulator.md) | Host command execution, accuracy and approximate latency |
| [Command stream](command-stream.md) | Command fields, tiling, memory and comparisons with reference compiles |
| [CNN lowering](cnn-lowering.md) | Operator patterns, SRAM scheduling and the YOLO11n graph cut |
| [LLM graphs](llm-graphs.md) | Decode, prefill, feed-forward slices and host-side graph contracts |
| [Quantization and calibration](quantization-and-calibration.md) | Activation grids, weight preparation and accuracy failures |
| [Results](results.md) | Model size, throughput and accuracy with test conditions |
| [Glossary](glossary.md) | Terms used in code and in the measurements |

[FORMAT.md](../FORMAT.md) records the word-level format. [ORIGINS.md](../ORIGINS.md) identifies the generated reference cases and silicon runs. In these pages, a reference compile means a local DX-COM run whose output files we inspected. A silicon result comes from a run on our DX-M1 hardware.
