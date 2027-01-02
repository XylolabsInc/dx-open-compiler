<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Benchmarks

Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s) with firmware 2.7.6 and [xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime).

KL and top-1 compare the logits token by token with the FP32 model on WikiText-2 (8 x 512 tokens) and on 8 chat prompts (16 generated tokens each). Decode times are means of five rounds of 128 tokens, alternating between the builds of one table. DX-COM is version 2.5.1, which writes INT8 weights only. Vision results are in [docs/results.md](docs/results.md).

## LLM packs

One graph per projection, INT8 weights, built with `tools/llm/qwen3_plus.py` and `tools/llm/lfm3_plus.py`:

| Pack | WikiText-2 KL | top-1 | Chat KL | top-1 | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B, dxcc, WikiText calibration | 0.0146 | 93.4% | 0.0438 | 89.7% | 28.0 ms |
| Qwen3-0.6B, DX-COM ([pack](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX)) | 0.0446 | 88.4% | 0.0314 | 92.9% | 28.2 ms |
| Qwen3-0.6B, llama.cpp Q4_K_M weights, FP32 activations | 0.117 | 83.3% | 0.266 | 83.3% | |
| LFM3-1.7B, dxcc, WikiText calibration | 0.0268 | 91.0% | 0.0655 | 84.8% | 56.7 ms |
| LFM3-1.7B, DX-COM, chat calibration ([pack](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX)) | 0.0480 | 88.6% | 0.0236 | 92.1% | 56.7 ms |

## Linear chains in one graph

`dxcc ffn2` puts a whole feed-forward block into one graph, and `dxcc sconv` does the same for LFM3's ShortConv. INT8 weights; attention and LM head come from the DX-COM pack. Both builds of a model ran on the same runtime build:

| Pack | WikiText-2 KL | top-1 | Chat KL | top-1 | Decode | Calls per token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B, fused feed-forward | 0.0138 | 92.3% | 0.0125 | 97.4% | 25.4 ms | |
| Qwen3-0.6B, DX-COM | 0.0446 | 88.4% | 0.0314 | 92.9% | 27.9 ms | |
| LFM3-1.7B, fused feed-forward (`down_split` 2) and ShortConv | 0.0180 | 93.0% | 0.0075 | 94.4% | 51.2 ms | 59 + head |
| LFM3-1.7B, DX-COM | 0.0488 | 88.4% | 0.0264 | 90.1% | 56.0 ms | 96 + head |

## Prefill feed-forward block

LFM3-1.7B layer 5, INT8, 128 rows per call, one core, driver 3.2.2:

| Graphs | Device time | Transfer per call |
| --- | ---: | ---: |
| `dxcc ffn2 --rows 128`, one graph with two input planes | 10.77 ms | 1.5 MB |
| DX-COM, separate gate/up and down graphs | 4.80 ms | 13.25 MB |

The lowest cosine of a row to FP32 is 0.99954 for the `dxcc` graph.

## Packed weights

LFM3-1.7B with fused feed-forward and ShortConv graphs, driver [dxm1-open 3.2.2](https://github.com/XylolabsInc/dx-open-driver), 127 decoded tokens. Cool rounds start below 75 °C, warm rounds run at 84 to 90 °C. Answers are greedy completions of 8 short prompts in English and Korean.

| Weights | WikiText-2 KL | Chat KL | Answers | Decode, cool | Decode, warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| W6 | 0.0474 | 0.0360 | 8 of 8 | 41.28 ms (24.2 tokens/s) | 42.28 ms (23.7 tokens/s) |
| INT8 | 0.0180 | 0.0075 | 7 of 8 | 48.57 ms (20.6 tokens/s) | 53.29 ms (18.8 tokens/s) |
| llama.cpp Q4_K_M weights, FP32 activations | 0.122 | 0.097 | 8 of 8 | | |

Single projections of LFM3-1.7B on three cores, in inferences per second (DEEPX `run_model`):

| Projection | INT8 | W6 | W4 | W2 |
| --- | ---: | ---: | ---: | ---: |
| Gate/up, 2048 to 15360 | 1368 | 1819 | 2668 | 3858 |
| Down, 7680 to 2048 | 2705 | 3520 | 4890 | 6615 |

On one core the gain is smaller: W6 and W4 take 0.79 to 0.85 of the INT8 time.

### Widths per projection group

LFM3-1.7B on the host emulator, with INT8 activations and two-plane feed-forward inputs. Each group (gate/up, down, ShortConv and attention input and output, LM head) gets 4, 6 or 8 bits for the lowest KL at a given average. MB per token counts the weights, scales and biases read per token:

| Weights | Bits per weight | MB per token | WikiText-2 KL | Chat KL | Answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8 | 8.00 | 1734 | 0.016 | 0.0075 | 8 of 8 |
| W6 | 6.00 | 1302 | 0.046 | 0.040 | 8 of 8 |
| 5.5-bit mix | 5.47 | 1188 | 0.067 | 0.067 | 8 of 8 |
| 5.2-bit mix, chat-weighted (41% of the weights at 4 bits) | 5.22 | 1134 | 0.080 | 0.081 | 8 of 8 |
| 5.0-bit mix, chat-weighted | 4.99 | 1083 | 0.097 | 0.103 | 8 of 8 |
| 5.0-bit mix | 4.98 | 1081 | 0.096 | 0.130 | 8 of 8 |
| 4.75-bit mix | 4.73 | 1028 | 0.114 | 0.147 | 8 of 8 |
| W4 | 4.00 | 870 | 0.308 | 0.314 | 8 of 8 |
| llama.cpp Q4_K_M weights, FP32 activations | | | 0.122 | 0.097 | 8 of 8 |

Qwen3-0.6B at W6 gives a KL of 0.023 on WikiText-2 and 0.031 on chat, with 6 of 8 answers, as many as Q4_K_M. [Quantization and calibration](docs/quantization-and-calibration.md#packed-weight-grids) describes how the weights are made.

## Coverage vs DX-COM 2.5.1

| Layers | Result |
| --- | --- |
| Linear, 1x1 convolution, MatMul, Gemm | cosine to the float model from 0.99994 |
| 1x1, 3x3 and depthwise 3x3 convolution | cosine to the float model from 0.99995 |
| CNN graphs with pooling, residual adds, global average pooling and Gemm | the card matches the host model bit for bit |
| Fused feed-forward and ShortConv blocks | decode 1.09 to 1.10x faster than DX-COM's graphs |
| 7-, 6-, 5-, 4- and 2-bit weights | not in DX-COM |
| ResNet-50, MobileNetV2, YOLO11n | [docs/results.md](docs/results.md) |
