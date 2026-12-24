<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Vision results

The host and card are those of [BENCHMARKS.md](../BENCHMARKS.md), which also has the language models; driver `dxm1-open 3.2.2`.

`dxcc cnn --rgb` graphs on dx-open-runtime against DEEPX's Q-Lite files on DX-RT. Frame rates use all three cores, from two alternating rounds that start at up to 70 °C and stay below 85 °C. Top-1 is over 5,000 ImageNet images. MobileNetV2 uses GPTQ weights and bias correction, with calibration images outside the test set.

| Model | Q-Lite frames/s | dxcc frames/s | Q-Lite top-1 | Q-Pro top-1 | dxcc top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-50 | 1048.3 to 1077.0 | 1159.9 to 1163.4 | 81.06% | 81.12% | 81.14% |
| MobileNetV2 | 3479.4 to 3488.5 | 4001.4 to 4002.1 | 72.64% | 73.04% | 73.28% |

`dx_open_rt` uses up to 27.8 MB of host memory (RSS) for ResNet-50 and 8.3 MB for MobileNetV2.

YOLO11n, cut at its attention block ([how](cnn-lowering.md#yolo11n)), reaches 41.94 mAP on 500 COCO images in the host model, against 41.97 for Q-Lite. The mAP of the `dxcc` build has not been measured on the card yet.
