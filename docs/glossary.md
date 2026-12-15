# Glossary

| Term | Meaning here |
| --- | --- |
| Activation grid | The mapping from real inputs to integer codes, defined by a step and zero point. |
| DX-COM | DEEPX's model compiler. [DEEPX DX-AllSuite](https://github.com/DEEPX-AI/dx-all-suite) |
| DX-RT | DEEPX's runtime for executing DXNN. [DEEPX DX-RT](https://github.com/DEEPX-AI/dx_rt) |
| DXNN | The model container that carries graph metadata, commands and weights. |
| `rmap` / `rmap_info` | The NPU command stream and its region and tensor metadata. |
| PE | Processing element. Linear and image commands can occupy two PE slots within one NPU core. |
| FP24 | Our name for the measured floating-point rounding rule with 15 stored mantissa bits in the paths described here. |
| Pass / tile | A subdivision of rows or pixels, or of a projection's channels, to fit its buffers and weights in SRAM. |
| Prefix | A weight-section block of the per-output-channel scale and bias read by a compute layer. |
| W6, W4, W2 | Signed weights stored in six, four or two bits. Activations in the packed paths remain INT8. |
| Two-plane input | A quantized activation plus its scaled quantization residual, treated as two pixels with shared weights. |
| FFN / LM head | The per-layer feed-forward network and the final projection to vocabulary logits. |
| Prefill / decode | Process prompt rows and fill model state, then generate one token at a time from that state. |
| ShortConv | The causal depthwise convolution mixer used in LFM3, with the host retaining recent gated input rows. |
| Twin | A matching command form under the [comparison tool's mask](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/command-stream.md). |
| Hold | An exclusive device reservation for a run. |

See [the architecture](architecture.md), [the format notes](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md) and [the LLM graph contracts](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/llm-graphs.md) for where each term appears in the implementation.
