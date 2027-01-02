<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Glossary

| Term | Meaning |
| --- | --- |
| ABI 3, ABI 4 | Fast execution interface of the DX-M1 driver and its extension ([submission paths](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/device-interface.md#submission-paths)) |
| Activation arena | Device memory for the inputs, outputs and scratch data of the graphs |
| Bank swap | Loading the decode graphs after the prompt graphs when both don't fit on the card |
| Coherent window | Host memory shared with the card for results, inputs and outputs ([memory](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/device-interface.md#memory)) |
| Down projection | Second linear layer of a feed-forward block |
| DX-COM | DEEPX's model compiler ([DX-AllSuite](https://github.com/DEEPX-AI/dx-all-suite)) |
| DX-RT | DEEPX's runtime ([dx_rt](https://github.com/DEEPX-AI/dx_rt)) |
| DXNN, `.dxpack` | Compiled graph file with metadata, commands and weights ([format](dxnn-format.md)) and bundle of graphs ([bundles](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/runtime-reference.md#bundles)) |
| FP24 | Floating-point format with 15 mantissa bits |
| Group | 64 output channels, the unit of the weight layout |
| H2D, D2H | Transfers from host to device and back |
| KL | Divergence of the card's token probabilities from the FP32 reference; 0 is identical ([accuracy checks](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/vlm-and-prefill.md#accuracy-checks)) |
| LM head | Last projection, from the hidden state to vocabulary logits; usually split into shards |
| `NPU_ALL` | Schedule in which any NPU core takes the next graph |
| Outliers | Very large input channels that the host computes ([outliers](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/runtime-reference.md#int8-input-and-outliers)) |
| PE | Processing element; a command has a block for each of two |
| Prefill | Pass over the prompt in chunks of rows |
| Prefix | Scales and biases at the start of the weight section |
| Registered buffer | Pinned host buffer for transfers larger than the coherent window |
| `rmap`, `rmap_info` | Commands of a graph; its memory regions and tensors |
| ShortConv | LFM3's causal depthwise convolution block |
| Tile, pass | Part of the output channels, part of the rows |
| TTFT, TPOT | Time to the first token, and time per later token |
| Twin | Command with the same form in a reference file ([twin_check](command-stream.md#compare-with-dx-com-output)) |
| Two-plane input | An INT8 input plus its scaled quantization error, both multiplied with the same weights |
| W8, W7, W6, W5, W4, W2 | Signed weights of that many bits, with INT8 activations |
