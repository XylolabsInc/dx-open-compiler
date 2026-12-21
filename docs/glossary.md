<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Glossary

| Term | Meaning |
| --- | --- |
| Activation grid | Mapping from real values to integer codes via step and zero point |
| DX-COM | DEEPX model compiler ([DEEPX DX-AllSuite](https://github.com/DEEPX-AI/dx-all-suite)) |
| DX-RT | DEEPX runtime ([DEEPX DX-RT](https://github.com/DEEPX-AI/dx_rt)) |
| DXNN | Container for graph metadata, commands, and weights |
| `rmap` / `rmap_info` | NPU command stream and region/tensor metadata |
| PE | Processing element (2 PE slots per NPU core) |
| FP24 | Measured rounding rule with 15 stored mantissa bits |
| Pass / tile | Row/pixel or channel split fitting SRAM |
| Prefix | Weight-section block of per-output-channel scale and bias |
| W7, W6, W5, W4, W2 | Signed packed weights (7, 6, 5, 4, 2 bits); activations stay INT8 |
| Two-plane input | Quantized activation + scaled quantization residual sharing weights |
| FFN / LM head | Per-layer feed-forward block and final vocabulary projection |
| Prefill / decode | Batched prompt pass vs single-token autoregressive decode |
| ShortConv | LFM3 causal depthwise conv mixer (host retains recent gated input rows) |
| Twin | Command matching reference form under [twin_check mask](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/command-stream.md) |
| Hold | Exclusive device reservation for a run |

See [architecture.md](architecture.md), [FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md), and [llm-graphs.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/llm-graphs.md).
