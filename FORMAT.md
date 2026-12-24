<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DXNN v9 files and M1A commands

The file layout and the command fields that `dxcc` writes for the DX-M1 (M1A). Offsets and word numbers count from zero, and all numbers are little-endian. A unit is 64 bytes: 64 INT8 or 16 FP32 values.

## 1. Container

| Offset | Size | Field | Value |
| --- | --- | --- | --- |
| 0 | 4 | magic | `DXNN` |
| 4 | 4 | format version, u32 | 9 |
| 8 | 8 | header length L, u64 | |
| 16 | 4 | CRC-32 (IEEE, zlib) of the header text | |
| 20 | 4 | flags, u32 | 0 |
| 24 | 8 | reserved | 0 |
| 32 | L | header, compact ASCII JSON (`,` and `:`) | |
| 32+L | | payload | |

Header keys in order: `schema_version` (1), `version` (9), `payload_offset` (`32 + L`), `payload_size`, `hw_config` (`chip_version` `"M1A"`, `mac` 4, `is_unsigned` false), `data`.

`data` holds descriptors `{"type": "bytes" | "str", "offset", "size"}`, relative to the payload; an empty section has offset 0 and size 0. Keys in order: `merged_model`, `npu_models`, `cpu_models`, `graph_info`, `compile_config`, `compiled_data` -> `M1A_4K` -> `npu_0` -> `{rmap, weight, rmap_info}`, `vis_npu_models` -> `npu_0`, `vis_cpu_models`. The payload packs the sections without padding: `vis_npu_models/npu_0`, `compile_config`, `graph_info`, then `rmap`, `weight` and `rmap_info`. The reader also accepts optional `bitmatch` and `ppu` sections.

### Sections

| Section | Form | Content |
| --- | --- | --- |
| `compile_config` | one-line JSON, `, ` and `: ` | input shapes, calibration count and method, compiler version, weight width |
| `graph_info` | JSON, 2 spaces | inputs, outputs, `toposort_order`, `device: NPU` per graph |
| `rmap` | binary | commands in execution order |
| `weight` | binary | scales, biases, weights, constants |
| `rmap_info` | JSON, 2 spaces | versions, graph name, `mac` 4096, `size` (sum of the regions), `counts` (layers, commands), regions `RMAP`, `WEIGHT`, `INPUT`, `OUTPUT`, `TEMP`, tensors |
| `vis_npu_models/npu_0` | ONNX `ModelProto` without initializers, IR 10, opset 21 | nodes with sorted attributes, for viewers |

Tensors in `rmap_info` are `FLOAT32` and `ALIGNED`, with `align_unit` 64 for inputs and 16 (up to 64 channels) or 64 for outputs. An NCHW `[1, C, 1, 1]` tensor is stored channel-last: `shape_encoded` is `[1, 1, 1, C]`, with `CHANNEL_FIRST_TO_LAST` for inputs and `CHANNEL_LAST_TO_FIRST` for outputs. Rank-2 `[1, C]` has no transpose. `INPUT` takes 4 bytes per value, with the width rounded up to 64. `OUTPUT` holds the aligned FP32 outputs and then the INT8 copy of the input, aligned to 64.

[docs/dxnn-format.md](docs/dxnn-format.md) lists the version strings and header limits, and [FORMAT_EXT.md](FORMAT_EXT.md) the `xylo_ext` section and `.dxpack`.

## 2. Commands

`rmap` is a list of 960-byte commands of 240 words. Word 0 is the class, word 2 is `layer << 16 | command index`, word 237 is the XOR of words 0 to 236, and words 238 and 239 are 0.

| Class | Use |
| --- | --- |
| `0x0` | prefetch, or copy inside SRAM |
| `0x8` | image formatter |
| `0x820` | FP32 to INT8 |
| `0x808` | convolution, pooling, resize or conversion with INT8 result |
| `0x2008` | linear layer or convolution with FP32 result; INT8 to FP32 without weights |
| `0x2020` | FP32 elementwise |
| `0x800`, `0x2000` | INT8 store, FP32 store |

A command has one block per processing element (PE): PE0 in words 83 to 167, PE1 in words 168 to 236. A PE1 field sits 85 words after its PE0 counterpart.

SRAM addresses are `0x4000000 | bank * 0x800 + unit`, with banks 0 to 17. Bank bytes in words 120 and 205 use `0x3F` for none. For a PE that does nothing, all four bytes must be `0x3F`; a 0 there hangs the card.

### 2.1 Input conversion (`0x820`)

| Word | Content |
| --- | --- |
| 14, 15 | clamp 127 and -128 |
| 16, 18 | offset `off`, FP32 (rank-2: 18 only) |
| 17, 21 | multiplier `inv`, FP32 (rank-2: 17 only) |
| 85 high | padded input width / 16 |
| 94 | `64 << 16 \| padded width` |
| 97 high | input width (padded to 64 above 64 channels) |
| 115, 116, 201 | number of 64-channel blocks |
| 120 | bytes: input bank 0, `0x3F`, output bank 1, `0x3F` |
| 134-138 | FP32 load: `0x4001 << 16 \| units`, units, `INPUT` offset, units, SRAM address |

`qx = clamp(round_half_even(R(R(t15(x) * inv) + off)), -128, 127)`. `t15` truncates to 15 mantissa bits, and `R` rounds once to 15 mantissa bits, ties to even. Plain FP32 arithmetic gives other codes near `.5`.

### 2.2 Linear tile (`0x2008`)

| Word (PE0 / PE1) | Content |
| --- | --- |
| 94 / 179 | `N << 16 \| channels in this tile` |
| 97, 99 / 182, 184 | weight rows per channel in the high half |
| 98 / 183 | `1 << 16 \| channels in this tile` |
| 107, 108 / 192, 193 | first channel of the tile in scale memory, in steps of 32 channels |
| 114, 116 / 199, 201 | channels / 16 |
| 120 / 205 | bytes: input bank, first weight bank, output bank, `0x3F` |
| 125 / 210 | control: `0x1` compute, `0x2` last command of the layer, `0x4` before a scale reload, bits 3-10 weight width on a weight fetch (`0x41` = INT8) |
| 130-133 / 215-218 | weight fetch: `0x4001`; length in units in both halves; source in units from the weight base; SRAM address |
| 134-138 | INT8 input load from `OUTPUT` (first tile only) |
| 139-143 / 224-228 | store of the previous tile (double-buffered plans) |
| 144-149 | scale and bias load (first tile of each load) |

Scale and bias load, in units of 16 channels:

| Word | Content |
| --- | --- |
| 144 | `(0x2000 \| len / 2) << 16 \| (0x4000 \| len)`, plus bit 15 if `len` is odd |
| 145 | `count * 0x11 << 24 \| stride << 12 \| stride`; `count` is 1, or 2 with `stride = PE0 channels / 16` |
| 146, 147 | scale source; scale memory `0x8000000 + dst` |
| 148, 149 | bias source; bias memory `0xC000000 + dst` |

### 2.3 Stores (`0x800`, `0x2000`)

Words 139-143 (PE0) and 224-228 (PE1): `0x4001 << 16 | units`, units, `OUTPUT` offset in units, units, SRAM address. A store of several segments has `0x4000 | segments` in the high half, the units per segment in the low half, and the output row pitch in the second word. Word 125/210 is 2 on the last command of a layer and 0 on other stores.

## 3. Weight section

```text
[FP32 scale  x N][FP32 bias x N][INT8 weights]
```

With several layers, all scales come first, then all biases, then the weights of each layer.

INT8 weights are stored in groups of 64 output channels, the last one padded with zeros. A group holds one row of 64 bytes per input channel. The rows per group are the input width rounded up to 64, or the input width itself below 64 (at least 9). PE0's channels come before PE1's.

Output channel `n` is `y[n] = R(R(t15(S[n]) * R(acc[n])) + t15(B[n]))`, where `acc` is the integer sum of products, `S` the scale and `B` the bias.

## 3a. Packed weights

The DX-M1 also reads signed 7-, 6-, 5-, 4- and 2-bit weights. A packed graph gives the same outputs as the same values stored as INT8. It differs from the INT8 graph in these fields:

| Word (PE0 / PE1) | Content |
| --- | --- |
| 125 / 210, bits 3-10 | weight width in bits, on the command that fetches the weights: 8, 7, 6, 5, 4 or 2 |
| 131 / 216 | fetch length in units, in both halves: `n K w / 8` bytes |
| 132 / 217 | source of the tile in units from the weight base |
| 146, 148 | scale and bias sources, if they moved |
| 237 | XOR of words 0 to 236 |

`n` is the low half of word 94/179 (output channels of the tile) and `K` the high half of word 99/184 (input rows). A tile holds `n / 64` groups, and each group is `K` rows of `8 w` bytes. Lane `l` is a two's-complement number in bits `[l w, (l + 1) w)` of the row, lowest bit first, from `-2^(w-1)` to `2^(w-1) - 1`:

```text
w = 7, 56 bytes per row:  eight lanes fill seven bytes, lane 7 in bits 1-7 of byte 6, ...
w = 6, 48 bytes per row:  lane 0 in bits 0-5 of byte 0, lane 1 in bits 6-7 of byte 0 and 0-3 of byte 1, ...
w = 5, 40 bytes per row:  lane 0 in bits 0-4 of byte 0, lane 1 in bits 5-7 of byte 0 and 0-1 of byte 1, ...
w = 4, 32 bytes per row:  byte 0 = lane 1 << 4 | lane 0, byte 1 = lane 3 << 4 | lane 2, ...
w = 2, 16 bytes per row:  byte 0 = lane 3 << 6 | lane 2 << 4 | lane 1 << 2 | lane 0, ...
```

Commands that reuse weights already in SRAM keep 0 in the width field. Both PEs of a command use the same width.

`dxcc pack` repacks an INT8 file:

| Option | Effect |
| --- | --- |
| `--bits W` | one width for all tiles |
| `--bits auto` | the narrowest even width that holds each tile's values; name 5 and 7 yourself |
| `--compact-prefetch` | also move constants that a prefetch loads, such as RMSNorm gammas, to close the gaps |
| `--unpack` | restore the INT8 file byte for byte |

`dxcc ffn2 --bits` and `dxcc sconv --bits` write packed graphs directly.

A fetch that is too short gives wrong outputs without an error, and other invalid fields can hang the card, so run `dxcc validate` on every packed file. It refuses unequal length halves, a length other than `n K w / 8`, other widths, and packed fetches outside linear tiles. [BENCHMARKS.md](BENCHMARKS.md#packed-weights) has the speed and accuracy per width.

## 4. Tiling and SRAM

Bank 0 holds the input. Each buffer takes one output bank plus the banks of that PE's largest weight tile; a 64-channel group takes `K / 2048` banks. `dxcc` uses the first of these modes that fits 18 banks, with as few tiles as possible, larger tiles first, and at most 4,096 channels per PE and tile:

1. Two PEs, double-buffered: tile `i` also stores tile `i - 1`, and one store ends the layer.
2. Two PEs, single-buffered: a store follows each tile.
3. PE0 only, single-buffered (from `K` = 16,384 on).

PE0 takes `ceil(groups / 2)` of the 64-channel groups and PE1 the rest. Above `K` = 6,144 only single buffering fits. Cutting the layer into two slices of `K` and adding their FP32 results brings double buffering back (`down_split`, [LLM graphs](docs/llm-graphs.md#split-a-projection-or-block)).

### Scale and bias loads

Scale memory holds 4,096 channels.

- Up to 2,048 channels on PE0: one load at tile 0.
- Above: loads of two segments (up to 2,048 channels per PE), or one load for all of PE0 and the first tiles of PE1 and a second one for the rest, whichever covers more tiles first.
- The tile before a reload sets bit `0x4` in both control words. Layers over many pixels set it on the last pixel group of every tile, except with a single tile.

### Output widths that are not a multiple of 64

- `WEIGHT`, scales and biases round `N` up to 16, with scale 0 and bias `-2^31` in the padding. The `N` fields in the commands round up to 64.
- The partial group has its own fetch, with `(channels / 16) << 11` in the control word. If PE1 also has full groups, a `0x0` prefetch loads the full groups of both PEs and the tile command loads the partial group into PE1.
- The partial group counts as 64 lanes of SRAM. Keep images out of that room, or the graph can hang the card or return wrong values without an error. `dxcc validate` refuses such files.
- Below 64 outputs, the tile stores 64 channels to scratch space behind the INT8 input, and a `0x2020` command (`* 1.0`) copies the valid ones.

## 4a. Convolutions

A single NCHW convolution is four commands: input conversion, INT8 store, convolution (`0x2008`) and store. With an even number of output rows, each PE takes half of the rows and both share the weights. Fields that differ from a linear tile (PE1 at +85):

| Word | Content |
| --- | --- |
| 1 | mode: `0x2000_0200` two PEs, `0x2000_0800` one PE; 1x1 adds `0x2000` and `F << 20`, `F = min(16, 512 / C, ceil(16 pixels / C))`, when `F >= 4` |
| 83 | 64 x output pixels of the PE |
| 92, 93 | `chunk = min(pixels, 32)` (16 for 16 input channels) in bits 16-23 of 92; `r << 26 \| (pixels - r)` in 93, `r = (pixels - 1) % chunk + 1` |
| 95 | output rows of the PE `<< 16 \|` output width |
| 96 | output pixels of the PE |
| 97 | `C << 16 \|` input rows of the PE, without padding |
| 98 | input width `<< 16 \|` output channels |
| 99 | `C << 16 \| kh << 11 \| kw << 6` |
| 100 | zero point of the input in the top byte; padding: top bits 0-5, bottom 6-11, left 12-17, right 18-23 |
| 101 | stride `2 s << 4 \| s` |
| 119 | `floor(2^30 / output width) + 1` |
| 120, 205 | SRAM banks: input, weights, output, `0x3F` |
| 131 | `K' << 16 \| K'`, `K' = C k^2 N / 64` |
| 134, 135, 137 | input pixels of the PE (135 times `C / 64`, at most `H W`) |
| 136 | output pixels x `N / 16` of the whole layer |
| 221 | word 136 plus PE1's first input pixel |

Weights are stored as for a linear layer with `K = k k C` (`k k` for depthwise), kernel positions outside and input channels inside. `C` below 64 is stored as 64 channels. Padding pixels hold the input's zero point.

16, 32 or 48 outputs are computed as 64 lanes: words 94, 98, 114 and 116 use 64, word 125 is `0x41 | N / 16 << 11`, and a `0x2020` command copies the valid channels.

Depthwise 3x3: one input channel per filter in word 99, `K = 9` in word 131, word 92 `0x8001_0101`, word 93 `1 << 26 | (pixels - 1)`. The mode adds `0x2000` and a pixel batch of 6, 8 up to 4 pixels per PE, or 4 on one PE, where it drops `0x800`.

## 4b. Graphs of several layers

Intermediate tensors live in `OUTPUT` with the graph output at offset 0; `TEMP` has size 0. Space that is no longer read gets reused. Chains of elementwise commands stay FP32. Below, `U` is the size in units and `C` the channels.

Elementwise (`0x2020`, FP32 in and out):

| Word | Content |
| --- | --- |
| 13 | `0x80` scale, `0x6080` add, `0xA080` multiply, `0x1080` activation table; multiply inside SRAM `0x8080` |
| 17, 21 | factors (FP32, truncated to 15 mantissa bits). An addition scales the operand in the first bank of word 120 by 17 and the one in the last bank by 21; products use 1.0 |
| 24-38 | table: 15 ascending breakpoints |
| 39-54, 55-70 | table: 16 slopes, 16 intercepts |
| 85, 86 | `U << 16 \| U`, `U << 16 \| 1` (two operands: 88 repeats 85, 87 = 1, 89 = `0x1_0000`) |
| 113, 114, 116, 201 | `0x2000_0000 \| U`, `U`, `U`, `U` |
| 120 | banks: first operand in 0, or in 2 with two operands; second in 0; result in 1 |
| 126-129 | second operand load: `0x0301 << 16 \| U`, `U`, DRAM offset, bank 0 |
| 134-138 | first operand load: `0xC001 << 16 \| U` (`0x4001` from `INPUT`), `U`, DRAM offset, `U`, SRAM address |

Table segment `i` applies from breakpoint `i - 1` on and computes `slope * x + intercept`.

- FP32 to INT8 from `OUTPUT` (`0x820`): word 13 is `0x60_A088` (multiply), `0x60_6088` (add) or `0x60_1088` (table); 14 and 15 clamp; 17 and 21 are 1.0; 19 is the offset after the operation; 85 `U << 16 | 4`; 94 `C << 16 | C`; 97 `C << 16 | 1`; 116 and 201 INT8 units.
- INT8 to FP32 (`0x2008`): word 1 `0x2080_2000`, word 13 `0x80`, scale and offset in 17 and 18, INT8 load in 134-138, no weights.
- FP32 constant per channel from `WEIGHT`: 130 `0x4001`, 131 `U << 16 | U`, 132 offset, 133 bank 2, tensor in bank 0, word 125 `0x41`, word 120 `0x0201_3F00`.
- Linear layer over two pixels with shared weights: words 83/168 `0x80`, 92 `0x8102_0100`, 93 `0x800_0000`, 95 `0x1_0002`, 96 `2`, 98 `2 << 16 | channels`, 115/200 `8`, 116/201 `4 << 16 | 2 x channels / 16`, 119/204 `0x2000_0001`, twice the INT8 input units, stores of two segments. The two pixels alternate every 64 channels, so the input conversion stores `(0x4000 | segments) << 16 | 1` with a pitch of 2; two rows one after the other give wrong results.
- RMSNorm in SRAM (`m1a_graph::rmsnorm`, `rmsnorm_quant`): input in bank 1, gamma in bank 4. The commands square (`0xA0`), sum (words 121, 122), scale and add `eps`, take the reciprocal square root, broadcast (word 75) and multiply by gamma. The root is three chained tables (`0x1080`, `0x5080`, `0x5080`) and three refinement commands. `--fast-rsqrt` uses one table instead of three.

## 4c. Many pixels

A `[1, K, 1, P]` tensor is stored as blocked INT8 `[K / 64][P][64]`: pixel `p`, channel `c` is at `((c / 64) P + p) 64 + c % 64`.

The input conversion writes `px` pixels per command (64 for `K` = 2,048, 26 for `K` = 7,680), in stores of `K / 64` segments with a pitch of `P` units: word 83 `64 px + 1`, 85 `4 K / 64 px << 16 | 4`, 86 `4 K / 64 << 16 | px`, 95 `px << 16 | 1`, 96 `px`, 97 `K << 16 | px`, 116 `K / 64 px`.

A linear layer runs groups of up to 64 pixels. The first group of a tile fetches the weights and the others reuse them.

| Word (PE1 at +85) | Content |
| --- | --- |
| 1 | `0x2000_0800`; from 128 outputs on, `K` of 64, 128 and 192 add `0x2000 \| f << 20`, `f` = 8, 4 and 4, if the group has at least 29, 25 or 37 pixels |
| 83 | 64 x pixels of the group |
| 92 | `0x8100_0100 \| min(px, 32) << 16` |
| 93 | `r << 26 \| (px - r)`, `r = (px - 1) % min(px, 32) + 1` |
| 95, 96 | `1 << 16 \| px`, `px` |
| 98 | `px << 16 \| channels` |
| 115, 116 | `4 px`, `4 << 16 \| px x channels / 16` |
| 119 | `floor(2^30 / px) + 1` |
| 125 / 210 | `0x41` with weight fetch, `0x5` last group of the tile, `0x1` others |
| 134-138 | input load: `(0x4000 \| K / 64) << 16 \| px` (`0xC000` from `OUTPUT`), `P`, first block of the group, `px`, SRAM address |
| 139-143 / 224-228 | store: `(0x4000 \| px) << 16 \| channels / 16`, output row units, first pixel plus tile offset, `channels / 16`, SRAM address |

PE0's weights start at bank 0 and PE1's follow; then each buffer takes the group's input, PE0's output and PE1's output.

A host can also write the INT8 codes itself: the input is then `FORMATTED` with `dtype_encoded` INT8, scale `1 - 2^-16` and bias -128, and the commands load it from `INPUT` (`0x4000` in word 134) without a conversion. `dxcc ffn2 --rows M` takes such a `[1, D, 2, M]` input, with the high plane in pixels `0` to `M - 1` and the low plane behind it, and returns channel-last FP32 `[1, D, 1, M]`. Its conversions take at most 16,384 channels per command, because larger ones corrupt the second plane.

## 4d. Convolutional graphs

`dxcc cnn` keeps intermediate images as blocked INT8 `[c / 64][h w][64]` in `OUTPUT` or SRAM. Only the last layer writes FP32.

A convolution that feeds another layer has class `0x808`. Its scale and bias already include the quantization of the next layer (`S' = S / s_out`, `B' = B / s_out + zp_out`). A `0x800` command stores the result with one segment per block of 64 channels, blocks `ho wo` pixels apart. Compared with an FP32 result, word 113 is `0x2000_0000`, 114 and 115 are 0, 116 is the output pixels times the output blocks, and 118 is `0x1E00`. When PE1 has its own rows or channels, words 150-155 load its scales and biases (`0x10 << 24` and `0x14 << 24`).

| Word | Content |
| --- | --- |
| 13 | `0x1_0280`, plus: `0x400` ReLU, `0xC00` ReLU6, `0x1000` table, `0x6000` residual add before the activation, `0x4000` residual add after a table; plus `0x10E` for an INT8 result on two PEs without an add, else `0x8` |
| 19, 20 | `zp_out` (19 on two PEs) |
| 21 | residual factor `m = s_res / s_out` |
| 23 | upper clamp of ReLU6, `6 / s_out + zp_out` |
| 24-70 | activation table (section 4b); it includes the output quantization |
| 126-129 / 211-214 | convolution input in a residual add, class `0x0300 + blocks`; the main load reads the residual |
| 120 / 205, top byte | bank of the residual |

A residual add puts `zp_out - m zp_res` into the bias. Above 64 outputs it needs pixel batching (word 1 `0x40_2000`), or the card hangs.

Every multiplication and addition rounds once: `y = R(R(t15(S) * R(acc)) + t15(B))`, then the residual `R(y + R(t15(m) * code))`, then the table `R(R(t15(slope) * y) + t15(icpt))`, then rounding half to even to INT8 and the clamp. [Simulator arithmetic](docs/simulator.md#arithmetic) has the remaining rules.

Layout and split rules:

- Even output rows are split between the PEs. Odd rows with 128 or more outputs split the channels instead (mode `0x2000_0800`, depthwise `0x2060_2000`, PE1 weights in 215-218). With 64 outputs and fewer than 64 input channels, the PEs take `ceil` and `floor` of the rows. Other layers run on PE0 only.
- A layer whose images fit 4 banks takes one command. Larger ones run as double-buffered tiles of output channels or as passes over rows. Words 107/108 and 192/193 (194/195 if PE1 loads its own scales) hold the first channel of a tile / 32.
- The last group of a width that is no multiple of 64 is stored rounded up to 16, or to 64 if its rows would not fill whole units.
- Concat reserves whole blocks of 64 channels per part; the reader sets the weights of the padding to zero and folds in each part's scale and zero point. Split needs no command.

Other operations:

| Operation | Commands |
| --- | --- |
| Global average pool after a convolution | word 1 `0x2000_0300` (even rows) or `0x2000_0900` (odd), 10 `0x4000_0000`, 11 pixels, 12 `round(2^24 / pixels)`; then `0x808` with word 13 `0x88` and scale and offset in 17 and 18 |
| Max and average pool (`0x808`, no weights) | word 10 `0x8000_0000` (max, padding `0x80`) or `0xC000_0000` (average), 11 window, 12 `round(2^24 / k^2)`, 99 `1 << 16 \| k << 11 \| k << 6` |
| Nearest 2x resize (`0x808`) | word 1 `0x2040_2080`, 13 `0x188`, 17/21 scale, 16/18 offset, 99 `cp << 16 \| 2 << 11 \| 2 << 6`, 101 `0x42` |
| RGB, `PRE_FORMATTER` (`[H][W][3]`) | `0x808` (word 13 `0x88`, `u - 128`), `0x8` (word 81 `0x8000_0000`, one pixel per unit), then a convolution over 3 channels (word 92 chunk 3) |
| RGB, `PRE_IM2COL` (3x3 and 7x7 first layers, width from 96, rows padded to 64 bytes) | `0x808` (word 1 `0x0040_2000`, 13 `0x188`, `u x w17 + w16`), then `0x8` and `0x808` patch formatter, then a 1x1 convolution over the `3 k^2` patch values |

Patch formatter:

| Word | Content |
| --- | --- |
| 77 | `(0x8000 \| units << 6 \| last / 4) << 16 \| units << 5`: row pitch in units and bytes in the last unit |
| 79, 80 | `px << 16 \| 2 px`; output width `<< 16 \|` rows |
| 92 | `0x8001_0007` |
| 94 | `3 k^2 << 16 \| lanes` on the first command, `lanes << 16 \| lanes` on others (`lanes` = `3 k^2` rounded up to 64) |
| 95-99 | rows and width, pixels, `3 << 16 \|` input rows, input width `<< 16`, `3 << 16 \| k << 11 \| k << 6` |
| 100, 101 | padding and stride as for convolutions |
| 116 | pixels x `lanes / 64` |
| 134-138 | input rows of the PE from the converted copy (`0xC001`) |

Images that stay in SRAM (`--resident`, the default with `--rgb`): the writer has no store and sets bit 2 of word 125 (210), the reader has no load. Word 113 is `0x2000_0000 | pixels`, 114 the pitch, 104 (189) the row offset, 103 (188) the input offset, and the high half of 101 skips extra rows. A `0x0` command (`0xD000_0000 | blocks << 16 | pixels`) copies the boundary rows that a 3x3 convolution on the other PE needs. A residual that nobody reads later is overwritten in place.

With `--host-in` and `--host-out`, graph `g0` exports packed FP32 words `[1, words]` at `OUTPUT` offset 0, and `g1` reads bytes (`codes + 128`) as a `PRE_FORMATTER` input.

## 5. Quantization constants

FP32 unless stated; `eps` is the FP32 epsilon and `[lo, hi]` the calibrated input range:

```text
s   = (hi - lo) / 255 + eps
zp  = -128 - lo / s                              # division in FP64
inv = R(1 / s)
off = R(zp)

s_w = absmax(weight row) / 127 + eps             # minmax
q   = clamp(round_half_even(w / s_w), -127, 127)
S   = R(s_w * s)
B   = R(bias - s_w * s * zp * sum(q))
```

The range `[-1, 1]` gives `inv = 127.498` and `off = -0.50194` (`0x42FEFF00`, `0xBF007F00`), so an input of 0 becomes code -1. The range `[-128 / 127, 1]` keeps 0 exact (`inv = 126.998`, `off = -0.0019`; `0x42FDFF00`, `0xBAFDFF00`). [Quantization and calibration](docs/quantization-and-calibration.md#zero-on-the-grid) says when to use which.

## 6. Limits

- Above 4,096 outputs, some widths that are no multiple of 64 need a last tile whose scale loads the card applies to the wrong channels (for example 2048 x 4240 and 1088 x 4528). `dxcc` refuses such layers and `dxcc validate` such files; split the outputs into layers of at most 4,096.
- A layer with a stored `K` below 64, several pixels and an FP32 result needs pixel batching. The unbatched form hangs the card; `dxcc` and `dxcc validate` refuse it.
- Rank-2 (`MatMul`) layers that need several tiles are written in the NCHW form.
