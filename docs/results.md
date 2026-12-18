<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Compiler results

Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), firmware 2.7.6, `dxm1-open 3.2.2`.

## Vision on DX-M1

3-core throughput: `dxcc cnn` (RGB stem + SRAM-resident passes, open runtime) vs DX-COM Q-Lite (DX-RT), two alternating rounds (`<= 70 °C` start, `< 85 °C` at 1000 MHz). Top-1: 5,000 ImageNet images (MobileNetV2 uses GPTQ + bias correction on disjoint calibration):

| Model | DX-COM Q-Lite FPS | dxcc FPS | Q-Lite top-1 | Q-Pro top-1 | dxcc top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 1048.3 to 1077.0 | 1159.9 to 1163.4 | 81.06% | 81.12% | 81.14% |
| MobileNetV2 | 3479.4 to 3488.5 | 4001.4 to 4002.1 | 72.64% | 73.04% | 73.28% |

3-core throughput progression across lowering optimizations (same cool-gated protocol, two alternating rounds; peak `dx_open_rt` host RSS on final graphs: 27.8 MB ResNet-50, 8.3 MB MobileNetV2; RGB stem probes matched bit for bit from 96 x 96 to 640 x 480):

| Stage | ResNet-50 dxcc FPS | ResNet-50 Q-Lite FPS | MobileNetV2 dxcc FPS | MobileNetV2 Q-Lite FPS |
| --- | ---: | ---: | ---: | ---: |
| `PRE_IM2COL` stem + SRAM residency | 879.5 | 1047.6 to 1048.2 | 2212.4 to 2212.6 | 3486.3 to 3487.4 |
| + Streamed stem, resident pool, prefetches | 962.2 / 962.4 | 1047.3 / 1077.1 | 2969.2 / 3048.7 | 3587.6 / 3590.1 |
| + In-place residuals (ResNet-50) | 1153.8 / 1158.7 | 1048.1 / 1048.3 | | |
| + Fused 1x1-3x3 passes (MobileNetV2) | | | 3914.5 / 3920.3 | 3580.2 / 3590.3 |
| All three forms (final) | 1159.9 / 1163.4 | 1048.3 / 1077.0 | 4001.4 / 4002.1 | 3479.4 / 3488.5 |

Switching from the older formatter stem (61.3 MB ResNet-50, 30.1 MB MobileNetV2) to `PRE_IM2COL` without residency cut per-frame device DRAM traffic to 59.0 MB and 25.2 MB, and SRAM-resident passes cut it further to 28.9 MB and 4.9 MB ([FORMAT.md](../FORMAT.md#4d-convolutional-graphs)). Cut YOLO11n host model scored 41.94 mAP on 500 COCO images vs 41.97 Q-Lite; full silicon pipeline for final graph 1 remains open ([YOLO11n cut](cnn-lowering.md#yolo11n-graph-1), [coverage](../README.md#coverage-vs-dx-com-251)).

## Decode with the same open runtime

Same open runtime across DX-COM INT8 baseline vs fused `dxcc` graphs: WikiText-2 (8 x 512 tokens) + 8 chat prompts (16 continuation tokens), mean of five alternating 128-token rounds ([BENCHMARKS.md](../BENCHMARKS.md#linear-chains-in-one-graph)):

| Model and build | WikiText KL | WikiText top-1 | Chat KL | Chat top-1 | Decode (ms per token) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B, DX-COM | 0.0446 | 88.4% | 0.0314 | 92.9% | 27.9 |
| Qwen3-0.6B, fused FFN | 0.0138 | 92.3% | 0.0125 | 97.4% | 25.4 |
| LFM3-1.7B, DX-COM | 0.0488 | 88.4% | 0.0264 | 90.1% | 56.0 |
| LFM3-1.7B, fused FFN with K split and fused ShortConv | 0.0180 | 93.0% | 0.0075 | 94.4% | 51.2 |

Packed W6 GPTQ LFM3-1.7B (fused FFN/ShortConv + DX-COM attention/head layouts carrying our weights): WikiText/chat KL 0.0474/0.0360, 8/8 greedy answers, 41.28 ms per token cool (`< 75 °C` start, four order-balanced rounds) / 42.28 ms warm (84 to 90 °C) over 127 decode tokens on `dxm1-open 3.2.2`, vs 48.57 / 53.29 ms for fused INT8 ([BENCHMARKS.md](../BENCHMARKS.md#packed-weights)).

## Bytes and isolated blocks

LFM3-1.7B layer-0 DX-COM files: `gate_up` 31,625,017 bytes, `down` 15,781,240 bytes. Packed W6 shrank fused FFN weights from 47.3 to 35.5 MB and ShortConv fetch volume from 16.8 to 12.6 MB in place. Layer-5 128-row INT8 fused prefill FFN moved 1.50 MB PCIe in 10.77 ms (`5.0 MB` `OUTPUT`, down from 29 MB; min cos 0.99954) vs DX-COM 13.25 MB in 4.80 ms ([BENCHMARKS.md](../BENCHMARKS.md#prefill-feed-forward-block)).

3-core isolated LFM3 projections under vendor runtime (completed inferences/s; 1-core times in [FORMAT.md](../FORMAT.md#3a-packed-weights)):

| Projection shape | INT8 | W6 | W4 | W2 |
| --- | ---: | ---: | ---: | ---: |
| Gate/up, 2048 to 15360 | 1368 | 1819 | 2668 | 3858 |
| Down, 7680 to 2048 | 2705 | 3520 | 4890 | 6615 |
