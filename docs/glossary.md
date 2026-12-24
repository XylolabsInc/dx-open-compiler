<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Glossary

| Term | Meaning |
| --- | --- |
| DX-COM | DEEPX's model compiler ([DX-AllSuite](https://github.com/DEEPX-AI/dx-all-suite)) |
| DX-RT | DEEPX's runtime ([dx_rt](https://github.com/DEEPX-AI/dx_rt)) |
| DXNN | File with graph metadata, commands and weights |
| `rmap`, `rmap_info` | Commands of a graph; its memory regions and tensors |
| PE | Processing element; a command has a block for each of two |
| FP24 | Floating-point format with 15 mantissa bits |
| Tile, pass | Part of the output channels, part of the rows |
| Group | 64 output channels, the unit of the weight layout |
| Prefix | Scales and biases at the start of the weight section |
| W7, W6, W5, W4, W2 | Signed weights of that many bits, with INT8 activations |
| Two-plane input | An INT8 input plus its scaled quantization error, both multiplied with the same weights |
| Down projection | Second linear layer of a feed-forward block |
| ShortConv | LFM3's causal depthwise convolution block |
| Twin | Command with the same form in a reference file ([twin_check](command-stream.md#compare-with-dx-com-output)) |
