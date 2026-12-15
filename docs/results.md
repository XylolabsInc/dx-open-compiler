# Compiler results

## Vision on DX-M1

The open rows use `dxcc cnn` with the final RGB stem and SRAM-resident passes on firmware 2.7.6 and `dxm1-open 3.2.2`. Throughput used the open runtime on the new graphs and DX-RT on DEEPX's Q-Lite graphs, on the same board, with all three cores. Two alternating rounds started at or below 70 °C and finished below 85 °C at 1000 MHz. Accuracy was measured on the same 5,000 ImageNet images. MobileNetV2 used GPTQ weight rounding and bias correction with separate calibration images. See [runs S27 to S29](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

| Model | DX-COM Q-Lite FPS | dxcc FPS | Q-Lite top-1 | Q-Pro top-1 | dxcc top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 1048.3 to 1077.0 | 1159.9 to 1163.4 | 81.06% | 81.12% | 81.14% |
| MobileNetV2 | 3479.4 to 3488.5 | 4001.4 to 4002.1 | 72.64% | 73.04% | 73.28% |

The per-frame DRAM traffic in the compiler's graph analysis fell from 61.3 to 28.9 MB for ResNet-50 and from 30.1 to 4.9 MB for MobileNetV2 when the resident forms were enabled. These bytes are device memory traffic. See [the CNN format measurements](../FORMAT.md#4d-convolutional-graphs).

The earlier cut YOLO11n host-model pipeline measured 41.94 mAP on 500 COCO images against 41.97 for Q-Lite. The final isolated graph 1 has form and host-model checks. A full pipeline mAP and FPS measurement with that graph on silicon remains open. See [the YOLO11n cut](cnn-lowering.md#yolo11n-graph-1) and [the coverage report](../README.md#coverage-vs-dx-com-251).

## Decode with the same open runtime

These runs compare graph builds under the same open runtime. The baseline is the deployed DX-COM INT8 pack. Fused rows replace its FFN graphs (and ShortConv where listed) and retain its other graph forms. The device traces compare logits to FP32 on eight WikiText-2 sequences of 512 tokens and eight chat prompts with 16 continuation tokens each. Timing is the mean of five alternating rounds with 128-token runs. See [the measured decode traces](../BENCHMARKS.md#linear-chains-in-one-graph).

| Model and build | WikiText KL | WikiText top-1 | Chat KL | Chat top-1 | Decode (ms per token) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B, DX-COM | 0.0446 | 88.4% | 0.0314 | 92.9% | 27.9 |
| Qwen3-0.6B, fused FFN | 0.0138 | 92.3% | 0.0125 | 97.4% | 25.4 |
| LFM3-1.7B, DX-COM | 0.0488 | 88.4% | 0.0264 | 90.1% | 56.0 |
| LFM3-1.7B, fused FFN with K split and fused ShortConv | 0.0180 | 93.0% | 0.0075 | 94.4% | 51.2 |

The packed W6 LFM3 stack used GPTQ weights in the fused FFN and ShortConv as well as in attention and the head. The attention and head graphs reused DX-COM layouts with our weights. It measured WikiText/chat KL of 0.0474/0.0360 and matched eight of eight answer patterns. With `dxm1-open 3.2.2`, decode took 41.28 ms per token in cool rounds and 42.28 ms in warm rounds. The fused INT8 control from its earlier series took 48.57 and 53.29 ms. Cool timing starts below 75 °C and the W6 cool mean uses four order-balanced rounds. Warm rounds were 84 to 90 °C. Timing excludes the first token and covers 127 decode tokens. See [the packed-weight benchmark](../BENCHMARKS.md#packed-weights) for the round breakdown and the accuracy protocol.

## Bytes and isolated blocks

In the deployed LFM3-1.7B layer-0 DX-COM pack, the gate/up file was 31,625,017 bytes and the down file was 15,781,240 bytes, measured from the files. In our fused FFN packing run, one graph's weight storage went from about 47.3 MB at INT8 to 35.5 MB packed at W6. In that run, a ShortConv's weight fetch volume went from 16.8 to 12.6 MB with packing in place. For file size, compare complete `.dxnn` bytes. For device allocation and bandwidth, track the declared `WEIGHT` and `OUTPUT` regions and the fetch bytes. These metrics can diverge when packing in place.

On one core, the LFM3-1.7B layer-5 INT8 fused FFN over 128 prompt rows moved 1.50 MB across PCIe per call and took 10.77 ms of device time. The DX-COM gate/up and down graphs over the same rows moved 13.25 MB and took 4.80 ms. The fused graph evaluates both input planes in both projections. It uses a 5.0 MB `OUTPUT` region in the chunked plan, down from 29 MB before chunking. Minimum cosine to FP32 was 0.99954 for the fused block. See [the prefill bench](../BENCHMARKS.md#prefill-feed-forward-block) and [run S16](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

The following isolated LFM3 projection shapes were measured using the vendor runtime across all three cores. INT8 is the reference storage width and W6, W4 and W2 use our packer on values prepared for those widths. Units are completed inferences per second. The same test's device-only single-core times are in [FORMAT.md](../FORMAT.md#3a-packed-weights).

| Projection shape | INT8 | W6 | W4 | W2 |
| --- | ---: | ---: | ---: | ---: |
| Gate/up, 2048 → 15360 | 1368 | 1819 | 2668 | 3858 |
| Down, 7680 → 2048 | 2705 | 3520 | 4890 | 6615 |
