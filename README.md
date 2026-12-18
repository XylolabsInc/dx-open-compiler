<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-compiler</h1>

<p align="center"><b>Rust compiler (<code>dxcc</code>) from ONNX and LLM blocks to DXNN v9 for DEEPX DX-M1</b></p>

<p align="center"><a href="docs/README.md">Docs</a> · <a href="https://github.com/XylolabsInc/dx-open-compiler/blob/main/BENCHMARKS.md">Benchmarks</a> · <a href="https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md">FORMAT.md</a> · <a href="FORMAT_EXT.md">FORMAT_EXT.md</a></p>

Compiles LLM/VLM blocks (linear, fused two-plane FFN and ShortConv, 128-token prefill, 6/4/2-bit packed weights) and INT8 CNN graphs to DXNN v9 without vendor `dx-com`. Outputs run on [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) and [dx-open-driver](https://github.com/XylolabsInc/dx-open-driver) (packaged together in [dx-open-suite](https://github.com/XylolabsInc/dx-open-suite)).

## LLM decode vs stock DX-COM 2.5.1

Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), FW 2.7.6, `dx-open-runtime` Rust. KL and top-1 vs FP32 on WikiText-2 (8x512) and 8 chat prompts.

| Model | Compiler / Graph | Wiki KL | top-1 | Chat KL | top-1 | Decode (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | Stock `DX-COM 2.5.1` (INT8) | 0.0446 | 88.4% | 0.0314 | 92.9% | 35.8 |
| Qwen3-0.6B | `dxcc` whole pack (INT8) | 0.0146 | 93.4% | 0.0438 | 89.7% | 35.7* |
| Qwen3-0.6B | `dxcc` fused FFN (`dxcc ffn2`, INT8) | 0.0138 | 92.3% | 0.0125 | 97.4% | 39.4 |
| LFM3-1.7B | Stock `DX-COM 2.5.1` (`96+head`, INT8) | 0.0488 | 88.4% | 0.0264 | 90.1% | 17.9 |
| LFM3-1.7B | `dxcc` whole pack (INT8) | 0.0268 | 91.0% | 0.0655 | 84.8% | 17.6* |
| LFM3-1.7B | `dxcc` fused FFN + ShortConv (`59+head`, INT8) | 0.0180 | 93.0% | 0.0075 | 94.4% | 19.5 |
| LFM3-1.7B | `dxcc` fused FFN + ShortConv + packed W6 (`3.2.2`) | 0.0474 | - | 0.0360 | - | 24.2 cool / 23.7 warm |

\* Whole-pack `dxcc` rows come from the pack-vs-pack series (identical command streams and decode speed to `DX-COM 2.5.1`); stock and fused rows are paired under the fused-mode build. `DX-COM 2.5.1` emits INT8 only; packed W6 scores 8/8 answers vs 7/8 on fused INT8 (20.6 cool / 18.8 warm tok/s on `3.2.2`). Full series details: [BENCHMARKS.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/BENCHMARKS.md).

## Single-block and prefill vs DX-COM 2.5.1

| Block (LFM3-1.7B shapes) | Stock `DX-COM 2.5.1` (INT8) | `dxcc` packed / fused |
| --- | ---: | ---: |
| Gate/up `2048 -> 15360` (3-core inf/s) | 1,368 | 1,819 (W6) / 2,668 (W4) / 3,858 (W2) |
| Down `7680 -> 2048` (3-core inf/s) | 2,705 | 3,520 (W6) / 4,890 (W4) / 6,615 (W2) |
| 128-tok prefill FFN, L5 (INT8) | 4.80 ms, 13.25 MB xfer | 10.77 ms, 1.50 MB xfer (min cos 0.99954) |

## Coverage vs DX-COM 2.5.1

| Target | Parity / result |
| --- | --- |
| Linear / 1x1 conv / MatMul / Gemm | 449/450 identical to DX-COM; cosine >= 0.99994 |
| Whole LLM packs (`dxcc compile --plus`) | Identical streams; lower Wiki KL |
| Fused FFN & ShortConv (`ffn2`, `sconv`) | 1.09 to 1.10x faster, 2.5 to 3.5x lower KL |
| Packed 6/4/2-bit weights (`pack`, `--bits`) | LFM3-1.7B W6: 24.2 cool / 23.7 warm tok/s |
| Conv 1x1 / 3x3 / depthwise 3x3 | 74/78 identical; cosine >= 0.99995 |
| CNN graphs (`dxcc cnn`), pools, residual Add, GAP + Gemm | 198/254 probes identical; every probed image bit-exact on DX-M1 |
| ResNet-50 & MobileNetV2 (`--rgb`, SRAM-resident, fused 1x1-3x3) | 5,000 ImageNet top-1: 81.14% / 73.28% (Q-Pro 81.12% / 73.04%); 3-core FPS: 1159.9-1163.4 / 4001.4-4002.1 (Q-Lite 1048.3-1077.0 / 3479.4-3488.5) |
| Concat, Split, nearest Resize, host cuts (`--outputs`, `--host-in`/`--host-out`) | Probes and cut graph bit-exact on DX-M1; YOLO11n 41.94 mAP on 500 COCO images (Q-Lite 41.97; [docs/results.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/results.md)) |

## Build and usage

```sh
cargo build --release
./target/release/dxcc compile model.onnx --calib calib.npy -o model.dxnn --weights gptq
```

| Command | Action |
| --- | --- |
| `dxcc compile` | Compile ONNX (`minmax`/`mse`/`gptq`/`--plus`) |
| `dxcc ffn2` / `sconv` | Fused two-plane gated FFN or LFM3 ShortConv (`--rows N`, `--bits W`) |
| `dxcc vla-row` | Re-emit a compiled VLA row projection for host-encoded INT8 rows (`--two-plane`) |
| `dxcc pack` | Repack weights to 6/4/2-bit (`--compact-prefetch` relocates raw prefetches, `--unpack` restores INT8) |
| `dxcc cnn` | Compile INT8 CNNs (`--rgb`, `--rgb-formatter`, `--no-resident`, `--calib-method`, `--outputs`/`--host-in`/`--host-out`, `--probe`, `--emulate`) |
| `dxcc rewrite` | ONNX rewrites (`pow2`, `div-const`, `softmax`, `rmsnorm`, `rotate-half`) |
| `dxcc inspect` / `sim` / `check` / `validate` | Inspect, host-simulate, compare, and validate DXNN command streams |
| `dxcc ext-attach` / `ext-inspect` | Attach or inspect optional `xylo_ext` metadata in `.dxnn` v9 |
| `dxcc bundle` / `convert-dir` / `inspect-bundle` | Build, convert (`pack/` + `graphs/`), and inspect `.dxpack` (`DXPK` v1) shared-weight bundles |

Multi-input CNNs pass extra calibration arrays via repeated `--calib-extra` (details in [docs/cnn-lowering.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/docs/cnn-lowering.md)).

## License

[Apache-2.0](LICENSE) · [NOTICE](NOTICE). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
