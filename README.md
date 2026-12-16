<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="320">
  </picture>
</p>

<h1 align="center">dx-open-compiler</h1>

<p align="center">Open-source Rust compiler (<code>dxcc</code>) from ONNX and LLM blocks to DXNN v9 for DEEPX DX-M1.</p>

Compiles LLM/VLM blocks (linear, fused two-plane FFN and ShortConv, 128-token prefill, 6/4/2-bit packed weights) and INT8 CNN graphs to DXNN v9 without vendor `dx-com`. Outputs run on [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).

[Engineering documentation](docs/README.md)

## LLM Decode vs Stock DX-COM 2.5.1

DX-M1 (FW 2.7.6, `dx-open-runtime` Rust). KL and top-1 vs FP32 on WikiText-2 (8×512) and 8 chat prompts.

| Model | Compiler / Graph | Wiki KL | top-1 | Chat KL | top-1 | Decode (tokens/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | Stock `DX-COM 2.5.1` (INT8) | 0.0446 | 88.4% | 0.0314 | 92.9% | 35.8 |
| Qwen3-0.6B | `dxcc` whole pack (INT8) | 0.0146 | 93.4% | 0.0438 | 89.7% | 35.7 |
| Qwen3-0.6B | `dxcc` fused FFN (`dxcc ffn2`, INT8) | 0.0138 | 92.3% | 0.0125 | 97.4% | 39.4 |
| LFM3-1.7B | Stock `DX-COM 2.5.1` (`96+head`, INT8) | 0.0488 | 88.4% | 0.0264 | 90.1% | 17.9 |
| LFM3-1.7B | `dxcc` whole pack (INT8) | 0.0268 | 91.0% | 0.0655 | 84.8% | 17.6 |
| LFM3-1.7B | `dxcc` fused FFN + ShortConv (`59+head`, INT8) | 0.0180 | 93.0% | 0.0075 | 94.4% | 19.5 |
| LFM3-1.7B | `dxcc` fused FFN + ShortConv + packed W6 (`3.2.2`) | 0.0474 | - | 0.0360 | - | 24.2 cool / 23.7 warm |

`DX-COM 2.5.1` emits INT8 only. Packed W6 scores 8/8 answers vs 7/8 on fused INT8 (20.6 cool / 18.8 warm tokens per second on `3.2.2`).

## Single-Block and Prefill vs DX-COM 2.5.1

| Block (LFM3-1.7B shapes) | Stock `DX-COM 2.5.1` (INT8) | `dxcc` packed / fused |
| --- | ---: | ---: |
| Gate/up `2048 -> 15360` (3-core inf/s) | 1,368 | 1,819 (W6) / 2,668 (W4) / 3,858 (W2) |
| Down `7680 -> 2048` (3-core inf/s) | 2,705 | 3,520 (W6) / 4,890 (W4) / 6,615 (W2) |
| 128-tok prefill FFN, L5 (INT8) | 4.80 ms, 13.25 MB xfer | 10.77 ms, 1.50 MB xfer (min cos 0.99954) |

Full numbers: [BENCHMARKS.md](BENCHMARKS.md) · Format spec: [FORMAT.md](FORMAT.md) · Extensions: [FORMAT_EXT.md](FORMAT_EXT.md).

## Coverage vs DX-COM 2.5.1

| Target | Status | Parity / Result |
| --- | --- | --- |
| Linear / 1x1 conv / MatMul / Gemm | works | 449/450 identical to DX-COM; cosine ≥ 0.99994 |
| Whole LLM packs (`dxcc compile --plus`) | works | Identical streams; lower Wiki KL |
| Fused FFN & ShortConv (`ffn2`, `sconv`) | works | 1.09 to 1.10× faster, 2.5 to 3.5× lower KL |
| Packed 6/4/2-bit weights (`pack`, `--bits`) | works | LFM3-1.7B W6: 24.2 cool / 23.7 warm tokens per second |
| Conv 1x1 / 3x3 / depthwise 3x3 | works | 74/78 identical; cosine ≥ 0.99995 |
| CNN graphs (`dxcc cnn`): conv chains, residual Add, pools, GAP + Gemm, large maps and weights in passes and tiles | works | 198/254 probes identical; on DX-M1 every probed image matches the host model bit for bit |
| Whole ResNet-50 and MobileNetV2 with RGB input (`dxcc cnn --rgb`) | works | DX-M1 top-1 on 5000 ImageNet images 81.14% / 73.28% with `tools/cnn/gptq_cnn.py` weights (DEEPX Q-Pro 81.12% / 73.04%); logits match the host model bit for bit |
| RGB stem patches formed on the device (`--rgb`, `PRE_IM2COL`) and images kept in SRAM between layers (default with `--rgb`), with in-place residuals and fused 1x1-3x3 passes | works | Stem commands identical to DX-COM on 14 stems; bit-exact on DX-M1; 3-core FPS ResNet-50 1159.9 to 1163.4 (DEEPX Q-Lite 1048.1 to 1077.0), MobileNetV2 4001.4 to 4002.1 (DEEPX 3479.4 to 3590.3) |
| Concat, Split, nearest Resize; graphs cut around a host part (`--outputs`, `--host-in`, `--host-out`) | works | Probes and a cut graph bit-exact on DX-M1; YOLO11n host model mAP 41.94 on 500 COCO images (DEEPX Q-Lite 41.97); its first NPU graph bit-exact on DX-M1 |

## Build and Usage

```sh
cargo build --release
./target/release/dxcc compile model.onnx --calib calib.npy -o model.dxnn --weights gptq
```

| Command | Action |
| --- | --- |
| `dxcc compile` | Compile ONNX with `minmax`/`mse`/`gptq`/`--plus` quantizer |
| `dxcc ffn2` / `sconv` | Fused two-plane gated FFN or LFM3 ShortConv (`--rows N`, `--bits W`) |
| `dxcc vla-row` | Re-emit a compiled VLA row projection to take host-encoded INT8 rows (`--two-plane`: coarse and residual planes summed on device) |
| `dxcc pack` | Repack weights to 6/4/2-bit (`--unpack` restores INT8) |
| `dxcc cnn` | Compile INT8 CNN graphs and whole models (`--rgb MEAN:STD`, `--rgb-formatter`, `--no-resident`, `--calib-method`, `--outputs`/`--host-in`/`--host-out`, `--probe`, `--emulate`) |
| `dxcc rewrite` | ONNX rewrites (`pow2`, `div-const`, `softmax`, `rmsnorm`, `rotate-half`) |
| `dxcc inspect` / `sim` / `check` / `validate` | Inspect, host-simulate, and validate DXNN command streams |
| `dxcc ext-attach` / `ext-inspect` | Attach or inspect optional `xylo_ext` metadata inside `.dxnn` v9 files |
| `dxcc bundle` / `convert-dir` / `inspect-bundle` | Build, convert (`pack/` + `graphs/`), and verify `.dxpack` (`DXPK` v1) shared-weight bundles |

For a standalone CNN with multiple float ONNX inputs, pass its first `[N,C,H,W]` calibration
array with `--calib` and the remaining arrays in ONNX input order with repeated `--calib-extra`.
The compiler writes `g0.dxnn` and `map.json` in the output directory; its one device input is a
packed byte region. `--packed-inputs DIR` writes the calibration samples as `DIR/x_0.bin`, etc.,
and `--check` compares each output of the host emulator with the float model. A synthetic
input-channel partial has the range name `<split output>__dxcc_partial` in `--ranges-in` and
`--ranges-out`.

## Sources and License

Format documented from DX-COM outputs on our own test ONNX models, DX-M1 hardware runs, and public DEEPX GitHub sources/headers ([FORMAT.md](FORMAT.md), [ORIGINS.md](ORIGINS.md)). No DEEPX binary disassembled; no DEEPX code included.

[Apache-2.0](LICENSE) · [NOTICE](NOTICE)

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
