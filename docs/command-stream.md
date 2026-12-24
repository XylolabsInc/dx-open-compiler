<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Read and compare command streams

[FORMAT.md](../FORMAT.md#2-commands) lists the command classes and fields. [`dxcc-command`](../crates/dxcc-command/src/lib.rs) encodes and decodes the 960-byte commands, and [`fields.rs`](../crates/dxcc-command/src/fields.rs) names their fields.

```sh
dxcc inspect graph.dxnn --commands
dxcc diff a.dxnn b.dxnn
python3 tools/cnn/twin_check.py graph.dxnn ref.dxnn
```

`inspect --commands` prints the named fields of every command. `diff` compares two streams word by word in order.

## Example: a two-pixel tile

The first linear command of `pc_k7680_n2048_h1w2` in [`two_pixel_tiles.json`](../tests/fixtures/graph/two_pixel_tiles.json):

| Word | Value | Meaning |
| ---: | --- | --- |
| 0 | `0x2008` | linear tile with FP32 result |
| 2 | `0x00030002` | layer 3, command 2 |
| 94 | `0x08000040` | 2,048 outputs in the layer, 64 in this tile on PE0 |
| 98 | `0x00020040` | two pixels, 64 channels |
| 125 | `0x41` | compute and fetch INT8 weights |
| 131 | `0x1e001e00` | fetch length `0x1e00` units in both halves |
| 139 of the next store | `0x40020004` | two segments of 4 units, one per pixel |

## Compare with DX-COM output

`dxcc compile --profile dxcom` writes the version strings of DX-COM 2.5.1, so that a diff shows only real differences. `dxcc reemit` rebuilds a linear graph from its decoded tensors and compares the bytes.

[`twin_check.py`](../tools/cnn/twin_check.py) looks for a command of the same form anywhere in the reference. It ignores addresses, indices, quantization constants, tables, padding zero points and checksums. In [YOLO11n](cnn-lowering.md#yolo11n) it also accepts the byte-input conversions and stores at the start and the stores of concat parts with the parent's width.
