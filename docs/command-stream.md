# M1A command stream

An `rmap` contains 960-byte records of 240 little-endian words. In the observed output files and [the command encoder](../crates/dxcc-command/src/lib.rs), word 0 selects a class, word 2 packs the layer and command index as high and low halves, and word 237 XORs words 0 through 236. Words 238 and 239 are zero in the emitted streams. The two processing-element slots in a command are PE0 and PE1. The corresponding fields in PE1's slot are 85 words later when present. The public driver names two PE busy bits. See [the reference layout](../FORMAT.md#2-commands) and [the public debug register header](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/815a0383a823e92592a2c0e5016d954ac59f5627/modules/include/npu_reg_debug_DX_V3.h).

| Class | Forms we emit or compare |
| --- | --- |
| `0x0` | Prefetch, including partial groups and some scale reloads, or SRAM copies in resident CNN schedules |
| `0x8` | Image formatter |
| `0x820` | FP32 to INT8 quantization |
| `0x808` | INT8 image convolution, pooling, resize, or image conversion, distinguished by control fields |
| `0x2008` | Linear or convolution tile with FP32 results, or a conversion without weights |
| `0x2020` | FP32 elementwise scale, add, multiply or piecewise activation |
| `0x800` / `0x2000` | Stores, including the final store after a double-buffered sequence |

The class alone leaves operand regions, fusions and shapes unspecified. Resolve those from the control word and the load/store descriptors. These forms come from our reference compiles and the [field decoder](../crates/dxcc-command/src/fields.rs). [FORMAT.md](../FORMAT.md#2-commands) gives the per-word values and the graph-specific differences.

## Tiling and memory

The [M1A planner](../crates/dxcc-target/src/m1a.rs) uses 64-byte address units and up to 18 banks of 128 KiB. It splits linear outputs into groups of 64 channels across the PEs. It tries double buffering before single buffering or one PE when the shape requires it. Double buffering alternates banks and puts the previous tile's store in the next tile command. Single buffering emits stores between tiles. Large output sets reload the scale and bias memories, which the reference patterns and tests describe as holding 4096 entries. The last channel group can use 16-channel granularity. See [the tiling rules](../FORMAT.md#4-tiling-and-sram).

In a linear tile, words 94 and 179 carry the total and local output widths. Words 120 and 205 name the SRAM banks for the operands and result. The fields below are word ranges inclusive. The memory spaces are graph regions named in `rmap_info`. Intermediate tensors often occupy scratch ranges in `OUTPUT`. Address units and fields were fitted against reference files and confirmed for weight placement by moving a tile and its source together on silicon. See [the tile field table](../FORMAT.md#22-linear-tile-0x2008) and [run S1](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

| Descriptor | PE0 | PE1 |
| --- | --- | --- |
| Weight fetch length, source and SRAM destination | 130 to 133 | 215 to 218 |
| Input load | 134 to 138 | Shared input for the linear form |
| Store | 139 to 143 | 224 to 228 |
| Scale and bias load | 144 to 149 | Shared prefix load for the linear form |

## Read a tile from the tests

The `pc_k7680_n2048_h1w2` case in [two_pixel_tiles.json](../tests/fixtures/graph/two_pixel_tiles.json) is a two-pixel linear layer from our reference compiles. Its first compute record is followed by a separate store. [The test](../crates/dxcc/tests/two_pixel_tiles.rs) regenerates the tile and store sequence and compares each word except the checksum.

| Fixture word | Value | Reading |
| ---: | --- | --- |
| 0 | `0x2008` | FP32-result tile |
| 2 | `0x00030002` | Layer 3, command index 2 |
| 94 | `0x08000040` | 2048 outputs in the layer, 64 in this PE's tile |
| 98 | `0x00020040` | Two pixels by 64 channels |
| 125 | `0x41` | INT8 with a weight fetch |
| 131 | `0x1e001e00` | Both length halves contain `0x1e00` address units |
| 139 of the following store | `0x40020004` | Two segments of four units, one segment per pixel |

Two pixels share the weights. Their INT8 inputs interleave by 64-channel block. On silicon, putting the complete rows back to back gave incorrect outputs. In many-pixel plans the first group fetches a tile and later groups reuse it in SRAM. See [two-pixel and many-pixel layouts](../FORMAT.md#4b-graphs-of-several-layers) and [run S9](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

For a second example, the [packing test](../crates/dxcc/tests/pack.rs) compacts a seeded FFN fixture and packs a staged ShortConv fixture in place. In the emitted packed forms, bits 4 through 7 of word 125 or 210 encode the width divided by two. The fetch length scales by width over eight. Signed weights run least-significant-bit first in each group of 64 lanes, with scale and bias still stored separately. The test compares the output files with those of our earlier packer and unpacks them back to the INT8 originals. Silicon runs compared the same integer weights in packed and INT8 storage. See [packed layout and evidence](../FORMAT.md#3a-packed-weights).

## Compare with DX-COM output

Starting from the same INT8 tensors, the linear re-emission comparison reported 449 identical files across 450 cases. The remaining layer used our own lowering. The separate single-convolution comparison reported 74 identical files across 78 cases. At graph scale, 198 of 254 small CNN probes matched after ignoring placement and constant differences. See [the original file comparison](https://github.com/XylolabsInc/dx-open-compiler/blob/7ff7535/README.md#status), [the reported coverage](../README.md#coverage-vs-dx-com-251) and [the CNN probe exceptions](../FORMAT.md#4d-convolutional-graphs).

Use `dxcc diff` for a word-by-word diff in command order. The [twin checker](../tools/cnn/twin_check.py) answers a narrower coverage question. For each command in our graph, it looks for a reference command with matching form after masking addresses, indices, quantization constants, table entries, padding zero points and trailing checksum words. Reference commands can match more than once and can appear in any order.

The checker accepts two additional forms for the [YOLO11n graph cut](cnn-lowering.md#yolo11n-graph-1).

- The leading byte-input conversion and stores can fill the second graph's blocked INT8 inputs from one packed byte buffer.
- Concat-part stores can use the parent image's channel count where a reference for the isolated subgraph stored the part before copying.

The [origins notes](../ORIGINS.md#our-command-forms) also describe our in-place residual store, which was exercised on silicon. The twin check establishes form coverage. The command validator checks transfer bounds, and numerical comparisons check execution. Some control bits are still known only in specific observed forms. Whether the PE slots can fetch different weight widths in the same command remains open, as do the general rank-2 multi-tile input layout and some prefetch scale offsets. See [open format questions](../FORMAT.md#6-not-yet-understood).
