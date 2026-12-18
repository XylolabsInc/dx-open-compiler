<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# M1A command stream

`rmap` holds 960-byte commands (240 little-endian 32-bit words): word 0 = class, word 2 = `layer << 16 | cmd_idx`, word 237 = XOR(0..236), words 238 and 239 = 0. PE0 and PE1 slots sit 85 words apart ([`dxcc-command`](../crates/dxcc-command/src/lib.rs), [`fields.rs`](../crates/dxcc-command/src/fields.rs), [FORMAT.md](../FORMAT.md#2-commands), [debug header](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/815a0383a823e92592a2c0e5016d954ac59f5627/modules/include/npu_reg_debug_DX_V3.h)).

| Class | Forms we emit or compare |
| --- | --- |
| `0x0` | Prefetch (partial groups, scale reloads) or resident CNN SRAM copy |
| `0x8` | Image formatter |
| `0x820` | FP32 to INT8 quantizer |
| `0x808` | INT8 image conv, pool, resize, or convert (distinguished by control fields) |
| `0x2008` | Linear/conv tile with FP32 output, or weightless conversion |
| `0x2020` | FP32 elementwise (scale, add, multiply, piecewise table) |
| `0x800` / `0x2000` | Stores (including final store after double-buffered chain) |

## Tiling and memory

[`m1a.rs`](../crates/dxcc-target/src/m1a.rs) addresses 64-byte units across up to 18 SRAM banks (128 KiB each), splitting outputs into 64-channel groups (16-channel final tail). Mode order: 2-PE double-buffered -> 2-PE single-buffered -> 1-PE single-buffered; scale memory holds 4096 entries ([FORMAT.md](../FORMAT.md#4-tiling-and-sram)). Linear tiles carry total/local widths in words 94/179 and SRAM banks in 120/205 ([FORMAT.md](../FORMAT.md#22-linear-tile-0x2008)):

| Descriptor (inclusive words) | PE0 | PE1 |
| --- | --- | --- |
| Weight fetch length, source, SRAM destination | 130 to 133 | 215 to 218 |
| Input load | 134 to 138 | Shared input for linear form |
| Store | 139 to 143 | 224 to 228 |
| Scale and bias load | 144 to 149 | Shared prefix load for linear form |

## Read a tile from the tests

`pc_k7680_n2048_h1w2` ([`two_pixel_tiles.json`](../tests/fixtures/graph/two_pixel_tiles.json), [`two_pixel_tiles.rs`](../crates/dxcc/tests/two_pixel_tiles.rs)) is a two-pixel linear layer + store:

| Fixture word | Value | Reading |
| ---: | --- | --- |
| 0 | `0x2008` | FP32-result tile |
| 2 | `0x00030002` | Layer 3, command index 2 |
| 94 | `0x08000040` | 2048 outputs in layer, 64 in this PE tile |
| 98 | `0x00020040` | Two pixels by 64 channels |
| 125 | `0x41` | INT8 with weight fetch |
| 131 | `0x1e001e00` | Fetch length `0x1e00` units in both halves |
| 139 of following store | `0x40020004` | Two segments of 4 units, one segment per pixel |

Two pixels share weights and interleave INT8 inputs by 64-channel block (back-to-back rows failed on silicon; [FORMAT.md](../FORMAT.md#4b-graphs-of-several-layers)). For packed weights ([`pack.rs`](../crates/dxcc/tests/pack.rs), [FORMAT.md](../FORMAT.md#3a-packed-weights)), word 125/210 bits 4 through 7 hold `width / 2`, fetch length scales by `width / 8`, and 64 signed lanes pack LSB-first.

## Compare with DX-COM output

Parity by evidence grade against DX-COM 2.5.1 ([coverage](../README.md#coverage-vs-dx-com-251), [reference suites](validation.md#reference-suites), [CNN probe exceptions](../FORMAT.md#4d-convolutional-graphs)):

| Evidence grade | Corpus and result |
| --- | --- |
| Exact command bytes (decoded tensors) | 449/450 linear graphs (`dxcom_refs.py`, rebuilt via `dxcc reemit` from decoded INT8 tensors, not raw ONNX full-file equality); 74/78 single convs (1x1, 3x3, depthwise 3x3 subset of `vision_refs.py`). |
| Masked command match | 71/109 across the full `vision_refs.py` single-layer set and 198/254 small CNN probe graphs in `cnn_refs.py` (279 cases total including 25 3-channel RGB stems), matching modulo placement, indices, quant constants, tables, pad zero points, and checksums. |
| Silicon output parity | Bitwise output checks on probed CNN images and tolerance metrics (`cosine >= 0.99994` linear, `>= 0.99995` single conv) tracked separately from command-byte matches ([validation](validation.md#reference-suites)). |

`dxcc diff` diffs word by word in order. [`twin_check.py`](../tools/cnn/twin_check.py) matches each command against any reference command modulo addresses, indices, quant constants, tables, pad zero points, and checksums, plus two [YOLO11n](cnn-lowering.md#yolo11n-graph-1) exceptions: leading byte-input conversions/stores and parent-width concat-part stores. Open fields (per-PE mixed widths, rank-2 multi-tile input, prefetch scale offsets): [FORMAT.md](../FORMAT.md#6-not-yet-understood).
