# DXNN v9 and the M1A command stream

What dx-open-compiler knows about the file format and the DX-M1 command stream, field by field. Evidence tags in brackets point to ORIGINS.md:

- `[R]` our reference compiles (DX-COM 2.5.1 on ONNX models we generated; 346 cases),
- `[S]` runs on our own DX-M1 modules,
- `[P]` the DX-RT sources DEEPX publishes on GitHub under its proprietary license (read for facts only), or DEEPX's GPL driver headers,
- `[T]` this project's tests (`dxcc refcheck`, unit tests).

Names are ours unless a public DEEPX source uses one.

## 1. Container

| Offset | Size | Field | Value | Evidence |
| --- | --- | --- | --- | --- |
| 0 | 4 | magic | `DXNN` | [R] [P] |
| 4 | 4 | format version, u32 LE | 9 | [R] [P] |
| 8 | 8 | header length L, u64 LE | | [R] [P] |
| 16 | 4 | CRC-32 (IEEE, zlib) of the header text | | [R] [P] |
| 20 | 4 | flags, u32 | 0 | [R] [P] |
| 24 | 8 | reserved | zero | [R] [P] |
| 32 | L | header, compact JSON (`,` and `:` separators, ASCII) | | [R] |
| 32+L | | payload | | [R] |

Header keys in order: `schema_version` (1), `version` (9), `payload_offset` (= 32 + L), `payload_size`, `hw_config` (`chip_version` "M1A", `mac` 4, `is_unsigned` false), `data`. [R]

`data` holds section descriptors `{"type": "bytes" | "str", "offset", "size"}` with offsets relative to the payload start, in this key order: `merged_model`, `npu_models` (object), `cpu_models` (object), `graph_info`, `compile_config`, `compiled_data` → target name (`M1A_4K`) → graph name (`npu_0`) → `rmap`, `weight`, `rmap_info`, then `vis_npu_models` → `npu_0`, `vis_cpu_models` (object). Empty sections have offset 0 and size 0. [R]

The payload stores the sections back to back, without padding, in the order `vis_npu_models/npu_0`, `compile_config`, `graph_info`, then `rmap`, `weight`, `rmap_info` of each graph. [R] The reader also accepts the optional `bitmatch` and `ppu` sections DX-RT knows about. [P]

### Metadata sections

| Section | Text layout | Content | Evidence |
| --- | --- | --- | --- |
| `compile_config` | one-line JSON, `, ` and `: ` | input shapes, calibration count and method, compiler version, weight bit width | [R] |
| `graph_info` | JSON indented by two spaces | inputs, outputs, `toposort_order`, one entry per graph with device `NPU` | [R] |
| `rmap_info` | JSON indented by two spaces | versions, graph name, `mac` 4096, `size` (sum of the memory regions), `counts` (layers, commands), memory regions `RMAP`, `WEIGHT`, `INPUT`, `OUTPUT`, `TEMP`, and the input and output tensors | [R] [P] |
| `vis_npu_models/npu_0` | ONNX ModelProto, no initializers | the graph's nodes with their attributes in name order (`dilations` added to Conv), IR version 10, opset 21 | [R] |

Tensor entries in `rmap_info`: `dtype` FLOAT32, `layout` ALIGNED, `align_unit` 64 for inputs; 16 for outputs up to 64 channels and 64 above. NCHW `[1, C, 1, 1]` tensors are stored channel-last (`shape_encoded` `[1, 1, 1, C]`, `transpose` `CHANNEL_FIRST_TO_LAST` on input and `CHANNEL_LAST_TO_FIRST` on output); rank-2 `[1, C]` tensors are not transposed. Memory sizes: INPUT is 4 bytes times the input width rounded up to 64; the OUTPUT region holds the FP32 outputs (rounded to the alignment unit) followed by the INT8 copy of the input (rounded up to 64 bytes). [R] [T]

## 2. Commands

The `rmap` section is a sequence of 960-byte commands of 240 little-endian 32-bit words. Word 237 is the XOR of words 0 to 236; words 238 and 239 are zero. [R] Edited commands with a recomputed checksum run on the device [S], and the driver's register header lists an interrupt for a command checksum error [P]; we have not tried a stale checksum on silicon.

Command classes (word 0): `0x820` input conversion, `0x800` store of the converted input, `0x2008` linear tile, `0x2000` store, `0x0` prefetch, `0x2020` elementwise. [R]

Word 2 is `layer << 16 | command index`. The input conversion is layer 0; the linear layer is layer 1 (layer 2 for rank-2 inputs, whose graph counts 4 layers). [R]

Each linear command carries two processing-element blocks, at words 83-167 and 168-236; the second block repeats the first block's layout 85 words later. We call them PE0 and PE1 after the two PE busy bits in the driver's register header. [R] [P]

### 2.1 Input conversion (`0x820`)

| Word | Content | Evidence |
| --- | --- | --- |
| 14, 15 | clamp 127 and -128 | [R] |
| 16, 18 | offset `off`, FP32 (word 16 absent for rank-2 inputs) | [R] |
| 17, 21 | multiplier `inv`, FP32 (word 21 absent for rank-2 inputs) | [R] |
| 85 high | padded input width / 16 | [R] |
| 94 | `64 << 16 | padded width` | [R] |
| 97 high | input width (padded to 64 above 64 channels) | [R] |
| 115, 116, 201 | number of 64-channel chunks | [R] |
| 120 | bytes: input bank 0, no weights (0x3f), output bank 1, 0x3f | [R] |
| 134-138 | FP32 input load: `0x4001 << 16 | units`, units, -, units, SRAM bank 0 | [R] |

The device computes `qx = clamp(round_half_even(r15(r15(t15(x) * inv) + off)), -128, 127)`: the input is truncated to 15 mantissa bits before the multiply, and the product and sum keep 15 mantissa bits. Plain FP32 arithmetic disagrees on inputs that land within about 0.002 of a .5 boundary. [S]

### 2.2 Linear tile (`0x2008`)

| Word (PE0 / PE1) | Content | Evidence |
| --- | --- | --- |
| 94 / 179 | `N << 16 | channels in this tile` | [R] |
| 97, 99 / 182, 184 | weight rows per channel in the high half | [R] |
| 98 / 183 | `1 << 16 | channels in this tile` | [R] |
| 107, 108 / 192, 193 | position of the tile's first channel in scale memory, 32-channel units | [R] |
| 114, 116 / 199, 201 | channels / 16 | [R] |
| 120 / 205 | bytes: input bank, first weight bank, output bank, 0x3f | [R] |
| 125 / 210 | 0x41 normally; 0x45 on the last tile before a scale reload; bits 4-7 hold the weight width / 2 (section 3a) | [R] [S] |
| 130-133 / 215-218 | weight fetch: `0x4001`; length in 64-byte units (both halves); source in 64-byte units from the weight base; SRAM destination | [R] [S] |
| 134-138 | INT8 input load from the OUTPUT region (first tile only) | [R] |
| 139-143 / 224-228 | store of the previous tile (double-buffered plans) | [R] |
| 144-149 | per-channel scale and bias load (first tile of each load) | [R] |

Only the high half of the weight length controls the fetch: halving it fetched fewer bytes and the device time dropped accordingly, while halving the low half changed nothing; moving the weight regions and their source words gave identical outputs. [S]

Scale and bias load (16 channels per 64-byte unit): word 144 is `(0x2000 | len / 2) << 16 | (0x4000 | len)` plus bit 15 for an odd length; word 145 is `count * 0x11 << 24 | stride << 12 | stride` with one segment, or two segments (the PE0 and PE1 channels of the load, stride = PE0 channels / 16); word 146 the scale source, 147 the scale memory (`0x8000000` plus a destination offset), 148 the bias source (= N / 16 + word 146), 149 the bias memory (`0xC000000` plus the same offset). Section 4 lists when each form is used. [R] [T]

### 2.3 Stores (`0x800`, `0x2000`)

Words 139-143 (PE0) and 224-228 (PE1): `0x4001 << 16 | units`, units, DRAM offset in the OUTPUT region in 64-byte units, units, SRAM source. Word 125 / 210 is 2 on the last command of a layer and 0 on intermediate stores. [R]

## 3. Weight section

```text
[FP32 scale  x N][FP32 bias x N][INT8 weights]
```

The INT8 weights come in groups of 64 output channels (the last group zero-padded); inside a group the bytes are input-row-major, 64 consecutive bytes per input row. Section 3a gives the packed form. Rows per channel: the input width rounded up to 64, or the input width itself below 64 channels (at least 9). Output channels are numbered PE0 first, then PE1. [R] [S]

The device computes, per output channel n, `y[n] = R(R(t15(S[n]) * R(acc[n])) + t15(B[n]))` where `acc` is the integer dot product, `t15` truncates to 15 mantissa bits and `R` rounds the exact product or sum once to 15 mantissa bits, ties to even (section 4d). With the input conversion above, silicon outputs match this model to within 3e-5 of the output range, and the identity-weight frames match bit for bit. [S]

## 3a. Packed weights

A DX-M1 also reads weights stored with 6, 4 or 2 bits each. DEEPX's compiler (2.5.1) writes them in none of our compiles, and its undocumented `wbit` argument changes no command word [R]. We found the mode by editing the command streams of our own compiles and running them on our own DX-M1 modules (ORIGINS.md, S17 to S21). Only the weight tiles, one control field and the fetch lengths change: scales, biases, the input conversion and the output step of section 3 stay those of the INT8 graph, and on a DX-M1 a packed graph's outputs equal, byte for byte, those of the same values stored as INT8 [S].

| Word (PE0 / PE1) | Content | Evidence |
| --- | --- | --- |
| 125 / 210, bits 4-7 | weight width / 2 on a command that fetches weights: 4 for INT8 (what both compilers write), 3 for 6 bits, 2 for 4 bits, 1 for 2 bits | [S] |
| 131 / 216 | fetch length in 64-byte units, both halves: the INT8 length times width / 8 | [S] |
| 132 / 217 | tile source in 64-byte units from the weight base | [S] |
| 94 / 179, low half | output channels n of the tile | [R] |
| 99 / 184, high half | input rows K of the tile (an INT8 tile is n K bytes) | [R] |
| 146, 148 | scale and bias sources of a scale and bias load (word 144 set), 64-byte units | [R] [S] |
| 237 | XOR of words 0 to 236, recomputed after every edit | [R] [S] |

A tile holds n / 64 groups of 64 output channels. Each group is K rows, one per input row, of 8 x w bytes for width w, and the groups follow each other K x 8 x w bytes apart from the tile source. In a row, lane l (output channel l of the group) holds bits [l w, (l + 1) w), least significant bit first, as a signed two's-complement value from -2^(w-1) to 2^(w-1) - 1. An INT8 tile has the same layout with w = 8.

```text
w = 4, 32 bytes per row:  byte 0 = lane 1 << 4 | lane 0, byte 1 = lane 3 << 4 | lane 2, ...
w = 6, 48 bytes per row:  lane 0 in bits 0-5 of byte 0, lane 1 in bits 6-7 of byte 0 and 0-3 of byte 1, ...
w = 2, 16 bytes per row:  byte 0 = lane 3 << 6 | lane 2 << 4 | lane 1 << 2 | lane 0, ...
```

- Only the command that fetches a tile carries its width. In many-pixel plans (section 4c) the later pixel groups reuse the tile in SRAM with 0 in bits 4-7, as DEEPX's compiler writes them, and they compute with the packed tile [S].
- The device computes with whatever SRAM holds: a fetch shorter than the tile gives wrong outputs from stale SRAM, not an error (S1), so the fetch length must match the packed tile.
- In the search for this mode, about 3% of the edited commands hung the NPU until it was reset [S]. Every packed graph we build passes `dxcc validate` before it runs.

`dxcc pack` stores a file's weights this way. Per command it takes the width it is given, or with `--bits auto` the narrowest width that holds the command's values, packs every tile, sets the width fields and fetch lengths and recomputes the checksums. It then moves the packed tiles together, so the weight section shrinks: blocks between tiles whose start a scale or bias source (146, 148) names, the prefixes of later layers in our multi-layer graphs, move with them, and the WEIGHT region and total size in `rmap_info` and the container header follow. Data between tiles that no prefix word names, such as the per-channel constants of a ShortConv graph (section 4b), keeps every tile in place instead: the fetches shrink and the section keeps its size. `dxcc pack --unpack` restores the INT8 file byte for byte, and `dxcc ffn2 --bits` and `dxcc sconv --bits` build packed graphs directly. `dxcc validate` refuses a packed fetch on a command that is not a linear tile, with unequal length halves or with a length other than n K w / 8 bytes, and any width field above 4 on a fetch [T].

Speed on one core of DX-M1 module 1, the device's own time per call, LFM3-1.7B shapes [S]:

| Graph | INT8 | W6 | W4 | W2 |
| --- | ---: | ---: | ---: | ---: |
| gate/up projection, 2048 to 15360 | 756 us | 614 us | 600 us | 543 us |
| down projection, 7680 to 2048 | 489 us | 416 us | 409 us | 381 us |
| feed-forward block in one graph, DX-COM | 1140 us | 927 us | 905 us | 820 us |
| two-plane feed-forward block, `dxcc ffn2` (one K slice) | 1309 us | 1094 us | 1073 us | 989 us |

Inferences per second on the same module with all three NPU cores (DEEPX's `run_model`) [S]:

| Graph | INT8 | W6 | W4 | W2 |
| --- | ---: | ---: | ---: | ---: |
| gate/up projection | 1368 | 1819 | 2668 | 3858 |
| down projection | 2705 | 3520 | 4890 | 6615 |
| two-plane feed-forward block | 894 | 1181 | 1705 | |

On one core the multipliers limit packed graphs to about 38 to 58 G weights per second, so W6 and W4 take 0.79 to 0.85 of the INT8 time. INT8 graphs already read DRAM at about 43 GB/s; the packed widths reach that rate only when all three cores work on them.

## 4. Tiling and SRAM

SRAM is addressed in 64-byte units with banks of `0x800` units (128 KiB); addresses carry `0x4000000` in the high bits. A plan may use 18 banks: bank 0 for the input, then per buffer one output bank followed by the weight banks of that PE's largest tile. [R] [T]

- Output channels split between the PEs: PE0 takes ceil(units / 2) of the 64-channel units, PE1 the rest. [R]
- Mode, first that fits with one 64-channel unit per PE: two PEs double-buffered (two buffers per PE), two PEs with one buffer each, or PE0 alone with one buffer (very wide inputs, 16384 channels and up in our set). [R] [T]
- Tiles: the fewest that fit the 18 banks in that mode, with at most 4096 channels per PE tile; each PE's units are spread over the tiles, larger tiles first. [R] [T]
- Double-buffered plans store tile i-1 inside the command of tile i and end with one store; single-buffered plans follow every tile with a store command. [R]
- One 64-channel unit of weights takes K / 2048 banks, so wide inputs leave room for little: at K = 7680 the plan is single-buffered with one unit per PE per tile. A graph can cut K into slices instead, one linear layer per slice and FP32 adds of their outputs; each slice of 3840 then tiles double-buffered. The two-plane LFM3-1.7B feed-forward graph with its down projection cut in two takes 1.204 ms on the device instead of 1.310 ms, and still matches its host model [S].

### Scale and bias loads

The scale memory holds 4096 entries. [R] [T]

- When PE0's channels fit 2048, one load of all channels at the first tile.
- Otherwise either two-segment loads (the PE0 and PE1 channels of consecutive tiles, up to 2048 per PE), or a contiguous load of all PE0 channels followed by the first PE1 tiles, then one more load for the rest of PE1. The contiguous form is used when its first load covers at least as many tiles.
- A tile whose PE0 part exceeds 2048 channels is preceded by a prefetch command (class `0x0`) that fetches its weights and loads PE0's scales; the tile command then loads PE1's scales (its offsets are listed in section 6). Both PEs then read from scale position 0.
- The tile before a new load sets bit 0x4 of both control words.

### Output widths that are not a multiple of 64

- The weight section and the prefix cover N rounded up to 16 channels; the last group stores only its valid channels per input row; padding channels have scale 0 and bias -2^31. All N fields in the commands use N rounded up to 64.
- The partial group is fetched on its own: a control word gains (valid channels / 16) << 11 for the slot that fetches it. When PE1's part of the last tile also has full groups, a prefetch command fetches PE0's weights and PE1's full groups, and the tile command fetches the partial group through slot 0 into PE1's buffer.
- The scale/bias length counts 16-channel units and sets bit 15 of word 144 when the count is odd.
- Below 64 outputs the 64-wide tile is stored to a scratch area after the INT8 input, and an elementwise command (class `0x2020`, multiply by 1.0) copies the valid channels to the output; such graphs count 5 layers.

[R] [T]

## 4a. Convolutions

A single convolution over an NCHW image uses the same four commands as a linear layer [R]: input conversion (layer 1), store of the INT8 input (layer 1), the convolution (class `0x2008`, layer 3) and the store (layer 3). When the output row count is even, the two processing elements take half of the output rows each and share the weights; with an odd row count, 64 outputs and a 3x3 kernel, PE0 takes every row. Fields that differ from a linear layer, per processing element (PE1 at +85 words) [R]:

| Word | Content |
| --- | --- |
| 1 | mode: `0x2000_0200` two PEs splitting rows, `0x2000_0800` one PE; 1x1 kernels add `0x2000` and a pixel batch `F << 20`, `F = min(16, 512 / C, ceil(16 x pixels / C))` when `F >= 4` |
| 83 | 64 x output pixels of the PE |
| 92, 93 | pixel chunks: `min(pixels, 32)` (16 for 16-channel inputs) at bits 16-23 of 92; `r << 26 \| (pixels - r)` in 93 with `r = (pixels - 1) % chunk + 1` |
| 95 | output rows of the PE `<< 16 \|` output width |
| 96 | output pixels of the PE |
| 97 | input channels `<< 16 \|` input rows the PE reads (padding rows not counted) |
| 98 | input width `<< 16 \|` output channels |
| 99 | input channels `<< 16 \|` kernel height `<< 11 \|` kernel width `<< 6` |
| 100 | padding flags (3x3): `0xFF00_0000`, right `0x4_0000`, left `0x1000`, top `0x1`, bottom `0x40` |
| 101 | stride: `2s << 4 \| s` |
| 119 | `floor(2^30 / output width) + 1` |
| 120, 205 | SRAM banks (input, weights, output; `0x3F` none) |
| 131 | `K' << 16 \| K'`, `K' = C k^2 N / 64` |
| 134, 135, 137 | input pixels the PE reads (135 scaled by C / 64, at most H W) |
| 136 | output pixels x N / 16 of the whole layer |
| 221 | word 136 plus PE1's first input pixel |

With 16, 32 or 48 outputs the convolution computes 64 lanes (words 94, 98, 114 and 116 use 64; 125 = `0x41 | N / 16 << 11`; 144 byte 1 is `0xC0` below 32 outputs), both halves are stored to a 64-lane FP32 scratch area after the output and the INT8 input, an elementwise command (`0x2020`, layer 5, multiply by 1.0) copies the valid channels, and a last store writes them (7 layers, output `%12`) [R].

A 3x3 depthwise convolution (one filter per channel) uses the same commands with these changes [R]: word 99 reads one input channel per filter, 131 uses K = 9, 92 is `0x8001_0101` and 93 `1 << 26 \| (pixels - 1)`, and the mode word always carries `0x2000` with a pixel batch of 6 (8 when each PE has at most 4 output pixels, 4 on one PE, which drops `0x800`).

Weights are stored as for linear layers with K = k x k x C (k x k for depthwise), the kernel taps outer and the input channels inner [R]. Inputs with fewer than 64 channels are stored with 64 [R]. SRAM placement: the weights (counted at 64 lanes) go first when they are smaller than the larger PE input, otherwise after both inputs and PE0's output; with one PE the order is input, output, weights [R]. The device pads with the input's zero point [S]. DEEPX's compiler writes no input transpose when the NCHW and NHWC shapes coincide (C = H = W); we always write `CHANNEL_FIRST_TO_LAST` [R].

## 4b. Graphs of several layers

DEEPX's compiler keeps intermediate tensors in the OUTPUT region (TEMP has size 0 in every reference) at 64-byte-unit offsets it reuses once a tensor is dead; the graph output sits at offset 0 [R]. Every compute command is followed by a store of its result; the result of an elementwise command stays FP32, so chains of elementwise commands do not requantize [R] [S]. In a graph of several linear layers the weight section holds all scales, then all biases, then each layer's INT8 weights; each layer's scale, bias and weight sources point into it [R]. Below, U is a tensor's size in 64-byte units (16 FP32 or 64 INT8 values per unit) and C its channel count.

Elementwise command (`0x2020`, FP32 in and out) [R]:

| Word | Content |
| --- | --- |
| 13 | operation: `0x80` scale, `0x6080` add, `0xA080` multiply, `0x1080` activation table |
| 17, 21 | operand scales (FP32): the scale factor for `0x80`; 1.0 otherwise (21 only with two operands) |
| 24-70 | activation table (below) |
| 85, 86 | `U << 16 \| U`, `U << 16 \| 1` (88 repeats 85 and 87 = 1, 89 = `0x1_0000` with two operands) |
| 113, 114, 116, 201 | `0x2000_0000 \| U`, U, U, U |
| 120 | banks: first operand in bank 0 (unary) or 2 (binary), second operand in bank 0, result in bank 1 |
| 126-129 | second operand load: `0x0301 << 16 \| U`, U, DRAM offset, SRAM bank 0 |
| 134-138 | first operand load: `0xC001 << 16 \| U`, U, DRAM offset, U, SRAM |

Quantizer from FP32 tensors (`0x820` reading the OUTPUT region, INT8 result): word 13 is `0x60_A088` (multiply), `0x60_6088` (add) or `0x60_1088` (activation table); 14 and 15 clamp to 127 / -128; 17 and 21 are 1.0; 19 adds an offset after a binary operation; 85 is `U << 16 \| 4`; 94 `C << 16 \| C`; 97 `C << 16 \| 1`; 116 and 201 the INT8 units; the loads and banks are those of the elementwise command [R]. A dequantizer is a `0x2008` command with word 1 `0x2080_2000`, word 13 `0x80`, scale and offset in 17 and 18, an INT8 load at 134-138 and no weights [R].

An activation table has 15 ascending breakpoints (words 24-38), 16 slopes (39-54) and 16 intercepts (55-70); segment i applies from breakpoint i - 1, and the result is slope x + intercept [R] [S]. DEEPX's compiler folds the scale and offset of the next quantization into the table, and fuses SiLU and sigmoid into the linear command before them (word 13 `0x1_1280`) when nothing else reads the linear output [R].

A linear layer over two pixels that share its weights (a `[1, K, 1, 2]` input) uses the single-pixel commands with these changes [R] [T]: word 83 (and 168) `0x80`, 92 `0x8102_0100`, 93 `0x800_0000`, 95 `0x1_0002`, 96 2, 98 `2 << 16 \| channels`, 115 and 200 8, 116 and 201 `4 << 16 \| 2 x channels / 16`, 119 and 204 `0x2000_0001`, twice the INT8 input units, and stores of two segments, one per pixel row (`0x4002 << 16 \| units`, then the row length in units as the stride). Its input conversion carries the pixel count (83 `0x81`, 86 `4 K / 64 << 16 \| 2`, 95 `0x2_0001`, 96 2, 97 `K << 16 \| 2`). The INT8 input holds the two pixels interleaved every 64 channels, not as two rows back to back: a gate/up projection fed two back-to-back rows gave wrong outputs on a DX-M1, and with the interleaved layout every stage matches the host model [S]. Two planes produced by separate quantizers are interleaved with segmented stores (`(0x4000 \| segments) << 16 \| 1`, stride 2), the form DEEPX's compiler uses for a two-row convolution input [R] [S].

An elementwise command can read the FP32 graph input itself: its operand load with descriptor class `0x4001` (as the input conversion's) reads the INPUT region, and the operand is truncated to 15 mantissa bits before the operation, as in the input conversion [S]. `dxcc ffn2` uses this to split the input of a feed-forward block into its two planes on the device.

Word 136 of that load is the operand's offset inside the INPUT region in 64-byte units, so one graph input can carry several vectors back to back and each command reads its own slice [R] [S]. DEEPX's compiler places a second graph input after the first this way.

An elementwise command can take its second operand from the weight section instead of DRAM tensors: FP32 values, one per channel, fetched with the weight-fetch words of a linear tile (130 `0x4001`, 131 `U << 16 | U`, 132 the position in 64-byte units, 133 SRAM bank 2). The tensor operand then loads into bank 0, word 125 is `0x41`, and the other words are those of a binary command (120 `0x0201_3F00`, 21, 87-89). DEEPX's compiler lowers a grouped 1x1 convolution with one channel per group, a per-channel multiply, to this command [R]. On a DX-M1 it computes `r15(a * c)` for constants stored with 15 mantissa bits [S].

In the same compile, a `[1, 12288, 1, 1]` graph input that feeds such a convolution is not transposed and takes 256 bytes per channel (one value per row of 64). Elementwise commands over that layout store the previous command's result in the next command (words 139-143) and alternate two sets of banks, as double-buffered linear tiles do. A `0x2008` command with word 13 = 0 and words 4-6 set moves a dense FP32 vector into that layout, and a pair of `0x808` commands moves INT8 rows back to a dense vector [R]. `dxcc sconv` keeps every tensor dense and needs none of these: it builds the LFM3 ShortConv operator (in_proj, B*x, the causal 7-tap depthwise convolution over six earlier B*x rows passed in the graph input, C*conv, out_proj) as one graph whose 68 commands match the host model of `tools/llm/sconv.py` on a DX-M1 [S].

A command whose PE1 bank word (205) is left 0 instead of `0x3F3F_3F3F` stalled a DX-M1 until the NPU was recovered [S]. `dxcc validate` checks every command stream before it goes to a device: checksums; words 120 and 205 set and naming banks below 18; PE blocks enabled where their banks are named; SRAM addresses inside the 18 banks and loads in named banks; and every DRAM range inside its memory region. All 1008 files pass: 635 reference compiles, 114 DEEPX-compiled LFM3-1.7B graphs and 259 of our own (LLM packs, convolutions, feed-forward graphs) [T], and so do the 18 ShortConv graphs of section 4b. DEEPX's compiles of fused LFM3-1.7B graphs (a whole feed-forward block or ShortConv operator in one graph) do not: they contain commands with word 13 set and word 83 zero, and a linear tile with a second operand load (word 126) of a different size. The validator keeps these rules for the graphs we build [R] [T].

## 4c. Many pixels

DEEPX's compiles of `[1, K, 1, P]` linear layers with P = 128 (batched prefill) follow one scheme [R], which `m1a_rows` in `dxcc-target` reproduces: every word of the linear commands of three of them (K x N = 2048 x 2048, 2048 x 15360 and 7680 x 2048) [T].

An INT8 tensor over P pixels is stored in blocks of 64 channels, `[K / 64][P][64]`: byte `((c / 64) P + p) 64 + c % 64` holds pixel p, channel c. The input conversion writes this layout from FP32 rows `[P][K]`, a group of pixels per command (64 of 2048 channels, 26 of 7680), with a store of K / 64 segments of one unit per pixel, P units apart [R]. Its words are those of the two-pixel conversion of section 4b with the group's pixel count: 83 `64 px + 1`, 85 `4 K / 64 px << 16 | 4`, 86 `4 K / 64 << 16 | px`, 95 `px << 16 | 1`, 96 px, 97 `K << 16 | px`, 116 `K / 64 px` [R].

A linear layer runs its pixels in groups of at most 64. For each output tile (PE0 and PE1 channels as in section 4) there is one command per group; the first fetches the tile's weights, the others reuse them [R]:

| Word (PE1 at +85) | Content |
| --- | --- |
| 83 | 64 x pixels of the group |
| 92 | `0x8100_0100 \| min(px, 32) << 16` |
| 93 | `r << 26 \| (px - r)`, `r = (px - 1) % min(px, 32) + 1` |
| 95, 96 | `1 << 16 \| px`, px |
| 98 | `px << 16 \| channels` |
| 115, 116 | `4 px`, `4 << 16 \| px x channels / 16` |
| 119 | `floor(2^30 / px) + 1` |
| 125 / 210 | 0x41 with the weight fetch, 0x5 on the tile's last group, 0x1 on the others |
| 134-138 | input load: `(0x4000 \| K / 64) << 16 \| px` (`0xC000` from the OUTPUT region), P, the group's first block, px, SRAM |
| 139-143 / 224-228 | store: `(0x4000 \| px) << 16 \| channels / 16`, the output row in units, the row of the group's first pixel plus the tile's channel offset, channels / 16, SRAM |

The same formulas give the single- and two-pixel words. Banks: PE0's weights from bank 0, PE1's after them, then per buffer the group's input, PE0's output and PE1's output. A double-buffered plan alternates two buffers from command to command, each command stores the previous command's outputs and one store ends the layer; a single-buffered plan follows every command with a store. For each mode the plan takes the fewest tiles that fit 18 banks, with the fewest groups; the single-buffered plan only when it needs fewer tiles: 2048 x 2048 is double-buffered with 2 groups of 64 and tiles of 384, 320 and 320 channels per PE, 2048 x 15360 single-buffered with 18 tiles of 448 or 384, 7680 x 2048 double-buffered with groups of 43, 43 and 42 pixels and 16 tiles of 64 [R] [T].

An input fed through a uint8 cast is `FORMATTED`: `dtype_encoded` INT8, scale 1 - 2^-16 (0.9999847412109375), bias -128, and the host writes the device's own INT8 values in the blocked layout. The linear commands then load it from the INPUT region (class `0x4000` in word 134) with no conversion command [R].

`dxcc ffn2 --rows M` builds the two-plane feed-forward block of section 4b over M tokens. The host writes both INT8 planes of every token as one `FORMATTED` input `[1, D, 2, M]` (pixel p < M: plane 0 of token p; p >= M: plane 1 of token p - M). The FFN width goes through in chunks (512 channels by default): the gate and up projections of a chunk run over the 2M pixels into FP32 rows, the elementwise commands of section 4b work on those rows one SRAM bank at a time, and two conversions from the OUTPUT region write the chunk's blocks of the down-projection input. The down projection writes its plane-0 rows into the output and its plane-1 rows into the scratch the chunks no longer need, and the output adds them; it is `[1, D, 1, M]`, stored channel-last. When the two planes do not meet at a pixel-group boundary, the plan of M pixels is repeated for the second plane. The OUTPUT region then holds the result, the down-projection input and one chunk's scratch: 5.0 MB for an LFM3-1.7B block over 128 tokens instead of 29 MB with whole-width rows, with outputs identical to the unchunked graph on a DX-M1 [S]. On a DX-M1 a quantizer and a dequantizer over 32768 channels (`0x8000` in their 16-bit channel fields) gave wrong values, while 16384 work, so those two run on half chunks. With M = 128, LFM3-1.7B's layer-5 block matches the host model of `tools/llm/ffn2.py` within 1.8e-4 [S].

## 4d. Convolutional graphs

`dxcc cnn` builds one graph from a chain of convolutions, activations, residual additions and pooling (`m1a_cnn` in `dxcc-target`). Intermediate images are INT8 in the OUTPUT region in blocks of 64 channels, `[c / 64][h w][64]`; only the last convolution writes FP32 [R] [S].

A convolution whose result feeds another layer is class `0x808` instead of `0x2008`. Its per-channel scale and bias already hold the next layer's quantization (`S' = S / s_out`, `B' = B / s_out + zp_out`), the result is rounded half to even and clamped to words 14 and 15 (127, -128), and a class `0x800` command stores it, one segment per block of 64 output channels, blocks `ho wo` pixels apart. Against an FP32 result: word 113 is `0x2000_0000`, 114 and 115 are 0, 116 is the output pixels times the output blocks and 118 is `0x1E00`. When PE1 works on its own rows or channels, words 150-155 load the scales and biases a second time, into scale memories `0x1000_0000` and `0x1400_0000` (PE1's own channels under a channel split) [R] [S].

Word 13 of a convolution is `0x1_0280` plus `0x400` ReLU, `0xC00` ReLU6, `0x800` leaky ReLU, `0x1000` table, `0x6000` residual addition, and for an INT8 result `0x10E` (two PEs, no addition) or `0x8` [R]. ReLU and ReLU6 clamp in the output code domain: word 20 holds the floor (the output zero point), word 19 repeats it on the two-PE path, and word 23 holds the ReLU6 ceiling `6 / s_out + zp_out`. Sigmoid, SiLU and HardSwish use the 16-segment table of section 4b on the unscaled result, with the output quantization folded into its slopes and intercepts. On a DX-M1 the clamps and tables give the host model's codes [S].

A residual addition fuses into the convolution that produces its other operand. The convolution input moves to the second-operand descriptor (words 126-129, class `0x0300` plus the number of input blocks; PE1 at 211-214), the main load reads the residual over the PE's output pixels into the bank in the top byte of word 120 (205), word 21 holds `m = s_res / s_out`, and the bias carries `zp_out - m zp_res`. The device adds `R(t15(m) * code)` to the result before the activation [S]. With more than 64 outputs such a layer batches pixels (word 1 `0x40_2000`), as DEEPX's compiler does: without batching a DX-M1 stalled until the NPU was recovered [S].

Arithmetic. Every FP24 multiply and add rounds its exact result once to 15 mantissa bits, ties to even: `y = R(R(t15(S) * R(acc)) + t15(B))`, then with a residual `y = R(y + R(t15(m) * code))`, then the activation (a table segment is `R(R(t15(slope) * y) + t15(icpt))`) and the rounding to INT8 (half to even). Computing a product or sum in FP32 and then rounding to 15 bits rounds twice: where the FP32 result lands on a tie between two FP24 values, ties to even can go the other way, and the result misses by one FP24 step. Near a .5 boundary of the output code that flips the INT8 result by one; over deep residual graphs these flips compounded to cosine 0.992 on ResNet-50 logits. On the final FP32 outputs of four probe graphs (residual bottlenecks of ResNet-50 and MobileNetV2, 200 704 values), the once-rounded form matches 100% of values; the twice-rounded form matches 99.83%, and fused or truncating forms match at most 89%. On 75 single-plane W6 linear graphs of Qwen3-0.6B (2 362 368 outputs over 8 frames each), the once-rounded form misses none and the twice-rounded form 4 554 (0.19%). With it, every intermediate image of those graphs and the logits of whole ResNet-50 and MobileNetV2 over 100 images match the host model bit for bit on a DX-M1 [S].

A probe graph (`dxcc cnn --probe DIR`) finds such differences: the same commands with every image at its own place in the OUTPUT region (no reuse), and that whole region as the output (`[1, units x 16]` FP32 words, no transpose). One run returns the device's codes of every intermediate image; `DIR/map.json` gives each image's place and quantization, and with `--emulate` the host model's codes and pre-rounding values sit beside them, so the first image that differs locates the operation [S].

Padding uses the input's zero point: the top byte of word 100 is the input's INT8 zero code, and its low bits give the padding of each side (top in bits 0-5, bottom 6-11, left 12-17, right 18-23) [R] [S].

Planning [R] [T]:

- An even number of output rows splits the rows between the PEs. An odd number with 128 or more outputs splits the output channels: PE0 takes ceil(units / 2) of the 64-channel units, PE1 fetches its own weights through words 215-218 and reads PE0's copy of the input, the mode word is `0x2000_0800`, and the FP32 store writes each PE's channels of every pixel (`(0x4000 | pixels) << 16 | channels / 16`, rows `N / 16` units apart). Fewer outputs run on PE0 alone. A depthwise layer under a channel split has each PE load only its own channel blocks (word 97 its channel count, mode `0x2060_2000`, both weight sets in the first banks).
- One command when each PE's input, output and residual fit four banks together. The weights take the first SRAM banks unless they are larger than one PE's input (larger than twice the input on one PE); this rule matches all but two of 447 two-PE reference layers and all 30 one-PE layers.
- Otherwise the layer runs as several double-buffered commands: each command stores the previous one's result (words 139-143, PE1 224-228), two sets of banks alternate, and a last store ends the layer. Output-channel tiles keep the input in SRAM and fetch each tile's weights; they are used when the weights exceed a quarter of SRAM (4.5 banks; under a channel split three banks per PE), or when tiles of at least two 64-channel groups with outputs of one bank need no more commands than passes over the rows. Passes over the rows keep the weights (fetched by the first pass) and split each PE's half of the rows into the fewest passes whose two bank sets fit; the first passes take one row more. With a fused addition the residual loads in every tile or pass. Words 107/108 (PE0) and 194/195 (PE1's own scale memory) or 192/193 (PE1 reading PE0's) hold a tile's first channel / 32 in the scale memory, which the layer's first command loads whole.
- An output width that is not a multiple of 64 stores its last group with its channels rounded up to 16 (64 lanes when its rows would not fill 64-byte units, as with the 27 rows of a 3x3 stem). The first command of such a layer is a class `0` prefetch that loads the input and the scales and fetches the full groups; the convolution then fetches the partial group behind them and sets `channels / 16 << 11` in word 125 (210 for PE1 under a channel split). A layer that reads such a tensor reads its stored width when it has 64 or more channels (96 reads 128) and its own count below 64 (24 reads 24). An FP32 last layer read as an NCHW output is computed over whole groups instead (zero weights in the padding lanes); an FP32 graph output of a cut graph with more than 64 channels (multiples of 16) uses the prefetch form, as DEEPX's compiler does for YOLO11n's 80-class heads, and keeps its rows of whole groups [R].
- An image whose FP32 input exceeds seven banks converts in passes of equal rows of at most seven banks, double-buffered; the stores write one segment per 64-channel block.
- Branches run in level order (longest path from the input): a downsampling convolution runs before the main branch, whose last convolution takes the residual addition.

A global average pool after a convolution fuses into it: one PE computes every row of its channels (`0x2000_0300` with an even row count, else `0x2000_0900`), word 10 is `0x4000_0000`, 11 the pixel count and 12 `round(2^24 / pixels)`, and the result is one pixel in the convolution's quantization. A class `0x808` command with word 13 `0x88` then requantizes it to the average's own range (`code' = code x s + o`, words 17 and 18), and Gemm on that pixel is a 1x1 convolution [R] [S].

An RGB image input is packed uint8 `[H][W][3]` (`UINT8`, `PRE_FORMATTER`): a class `0x808` command with word 13 `0x88` converts the bytes in row groups (here `code = u - 128`), a class `0x8` command (word 81 `0x8000_0000`) writes one pixel per 64 bytes, and the first convolution reads 3 channels (3x3 or 7x7 kernels, word 92 chunk 3, mode `0x2040_2200`) with the normalization folded into its weights and bias. It pads with the code of the mean color, which is exact when the three means are equal [R].

DEEPX's compiler forms the first convolution's patches on the device when the stem is a 3x3, 6x6 or 7x7 kernel on an image at least 96 pixels wide (narrower images and 5x5 kernels keep the 64-byte formatter) [R]. The input is then `UINT8` `PRE_IM2COL`: each row padded to 64 bytes. A class `0x808` conversion (word 1 `0x0040_2000`, word 13 `0x188`) splits the rows between the PEs and converts them in passes of at most two banks per PE, double-buffered; it computes `u x w17 + w16` on the raw byte (words 18 and 21 repeat the pair; a multiplier of 255 saturated every code on a DX-M1) [R] [S]. The formatter then writes `3 k^2` lanes per output pixel, taps outer and colors inner, rounded up to 64 (192 for 7x7), as an INT8 image of that many channels: a class `0x8` command, then class `0x808` commands that also store the previous command's patches, then a store [R]. Each PE forms half of the output rows, in the fewest commands whose patches fit three banks per PE (the first commands one row longer); its input rows sit in one bank. Words per PE (PE1 at +85):

| Word | Content |
| --- | --- |
| 77 | `(0x8000 \| units << 6 \| last / 4) << 16 \| units << 5`: the row pitch in 64-byte units and the bytes of a row's last unit |
| 79, 80 | `px << 16 \| 2 px`; output width `<< 16 \|` rows |
| 92 | `0x8001_0007` |
| 94 | `3 k^2 << 16 \| lanes` on the first command, `lanes << 16 \| lanes` on the others |
| 95-99 | rows and width, pixels, `3 << 16 \|` input rows, input width `<< 16`, `3 << 16 \| k << 11 \| k << 6` |
| 100, 101 | pad code and padding as for convolutions; stride |
| 116 | pixels times lanes / 64 |
| 134-138 | the PE's input rows from the converted copy (class `0xC001`) |

The stem is then a 1x1 convolution over 27 or 147 channels. For 14 such stems from 64 to 640 pixels wide every command matches DEEPX's compile word for word, and on a DX-M1 four stems (patches and convolution outputs) and whole ResNet-50 and MobileNetV2 match the host model bit for bit [T] [S]. The patches pad with one code, so the host model is the 64-byte formatter's: its outputs are identical.

Pooling is a class `0x808` command without weights: word 10 is `0x8000_0000` for max, `0xC000_0000` for average and `0x4000_0000` for a global average fused into the convolution before it; word 11 the window size; word 12 the average's reciprocal in Q24 (`round(2^24 / k^2)`); word 99 `1 << 16 | k << 11 | k << 6`; word 100 the padding as for convolutions (max pooling always writes the pad code `0x80`). The average divides by k^2 even over padding and rounds half away from zero [R] [S]. A pooling layer whose input exceeds a bank per PE runs in double-buffered passes like a convolution [R].

Concatenation along the channels is placement: each part is written into its own whole 64-channel blocks of one image, and the layer that reads the concatenation reads all its blocks; channels a part does not fill get zero weights in that layer, and parts with different quantization fold their steps into its weights and zero points into its bias. The store of a convolution or upsampling whose result is only read through the concatenation gives the whole image's channels in word 94 (PE1 179), also in the stores inside its passes; a pooling's store, and that of a part that other layers read, gives its own. A Split is no command: a convolution whose result only a Split reads runs as one convolution per part, each writing its own image (as DEEPX's compiler lowers C2f and C3k2 blocks), and a layer that reads part of an image gives the other channels zero weights [R] [S].

Nearest upsampling by two is a class `0x808` command (word 1 `0x2040_2080`, word 13 `0x188`) that requantizes with words 17 and 21 (scale) and 16 and 18 (offset); words 95-99 describe the output rows with a 2x2 window (`cp << 16 | 2 << 11 | 2 << 6`) and stride 2 (word 101 `0x42`), and each PE loads half of the input rows like a pooling [R] [S]. When a PE's input and output need more than four banks, the upsampling runs in passes over each PE's input rows with two alternating bank sets, each pass storing the previous one's rows, as pooling passes do (YOLO11n's 40 x 40 to 80 x 80 upsampling: two passes of 10 input rows per PE) [R].

For a 1x1 convolution over a two-part concatenation followed by a channel Split, a reference
compile can split the convolution by input channels when one part is available before a Resize.
Each output part first gets an INT8 partial from that earlier input, with its own calibration
range and the convolution bias; after the Resize the other contribution adds the partial in real
units before the table activation. The convolution input uses the secondary load descriptor, and
the partial uses the residual descriptor (word 13 `0x17289` for the 128-to-32, 80x80 case) [R].
The partial is not an ONNX value: `dxcc` computes its range from float calibration activations,
weights and bias. This decomposition adds an INT8 rounding step, so its accuracy must be checked
separately from a convolution over the whole concatenation.

A table activation followed by an addition fuses into the convolution with word 13 `0x4000` instead of `0x6000`: the residual times word 21 is added after the table, whose intercepts carry the residual's zero point [R].

An odd number of output rows with 64 dense outputs over an input of fewer than 64 channels splits the rows ceil / floor between the PEs (4 and 3 of 7). PE1 then fetches its own copy of the weights (words 215-218, its weight bank in word 205, word 210 `0x41`), both copies go first when they are no larger than a PE's input, and word 1 is `0x2000_2000` with the 1x1 pixel batch (at least 4) in bits 20-23 [R]. Inputs of 64 channels or more stay on one PE here, as in most of our references.

Images can stay in SRAM between convolutions, as DEEPX's compiler does at its default optimization level (`opt_level` 1; our golden tables use level 0) [R]. Its commands are then the level-0 commands without the store of the writer and the load of the reader: each PE's rows of an image stay in that PE's banks as `[blocks][rows][w][64]`, and the reader names those banks in word 120 (205). The writer sets bit 2 of word 125 (210); when its rows leave room for rows of the other PE, word 113 is `0x2000_0000 | pixels`, 114 the rows' stride in pixels and 104 (189) the offset of its first row. A 3x3 reader needs the row next to its half from the other PE: class 0 commands copy it from bank to bank (load descriptor class `0xD0`: `0xD000_0000 | blocks << 16 | pixels`, source stride, source SRAM address, destination stride, destination address), PE0's row below first. A reader of fewer rows than a part holds skips the rest with word 101's high half. The residual of a fused addition is read from its bank the same way (the top byte of word 120). `dxcc cnn` keeps every image that one-command convolutions write and read (a layer between resident images runs in one command when SRAM holds it), weights from bank 0 and images from the top banks; an image that does not fit stays in DRAM. It does so by default with `--rgb` (`--no-resident` stores every image; `--resident` keeps them for other inputs). Pooling reads and writes resident images the same way (one command, both PEs). A layer with a partial last 64-channel group keeps its class 0 prefetch command, which then fetches only weights and scales, as in DEEPX's level-1 compiles. With an RGB stem the formatter's patches go to the stem convolution in SRAM: every formatter command is class `0x8` without a store (word 125 bit 2; word 98 low half the lanes when they span several blocks), each followed by the convolution pass over its rows without a load; a pass writes into a resident result at a bank and offset (words 104, 189 in units) [R]. Six ResNet-50 and MobileNetV2 blocks and the whole models match the host model bit for bit on a DX-M1 with it [S].

Three more forms keep larger stages in SRAM. A convolution with a fused addition whose residual image no later layer reads writes its result over that residual: word 120's output bank is its residual bank, and each element replaces the one it adds. DEEPX's level-1 compiles do not do this (they store the residual to DRAM and load it back in passes of rows), but a DX-M1 runs it bit-exactly [S]; ResNet-50's 56 x 56 stage then stays in SRAM. A 1x1 convolution whose result does not fit SRAM and that only the next 3x3 layer reads runs with that layer in passes over its output rows. Each pass of the first layer reads its rows of the resident input at an offset (words 103 and 188, in units, as DEEPX's compiler reads a resident input in passes [R]) and writes the rows the same pass of the second layer needs into a buffer of at most two banks per PE (bit 2 of word 125). The second layer reads the buffer, skipping the rows it does not need with word 101's high half, and writes its rows into its resident result at an offset. Both PEs compute the same number of buffer rows per pass (one more than they need at the image's edges); the two layers' weights are fetched once into different banks, and every pass loads its own scales. MobileNetV2's 112 x 112 expansion and stride-2 depthwise layer run as four such pairs of passes [S]. With an RGB stem whose converted rows fit a bank per PE, the conversion is one command whose PEs write their halves into their formatter input banks (bit 2 of word 125), PE1 below the rows its formatter takes from PE0 (word 189); class 0 copies add the rows each PE reads from the other half, and every formatter command reads its rows at an offset (words 103 and 188) without a load, as in DEEPX's level-1 compiles of ResNet-50's and MobileNetV2's stems [R] [S]. Per frame ResNet-50 then moves 28.9 MB of DRAM traffic (61.3 MB with no resident images) and MobileNetV2 4.9 MB (30.1 MB).

A network can be cut into NPU graphs around a part the host computes (`dxcc cnn --outputs --host-in --host-out`, used for YOLO11n's attention). The first graph writes the images the host and the second graph need at the start of its OUTPUT region, read back as one FP32 `[1, words]` output (INT8 images as their bytes). The second graph reads them as one `UINT8` `PRE_FORMATTER` input of `codes + 128` bytes, converted in place with the RGB byte conversion (`u - 128`). A DX-M1 runs both graphs and the host model's ONNX part in between bit-exactly [S].

Against 254 small CNN graphs and 109 single layers compiled by DEEPX's compiler, `dxcc cnn` writes identical command words (DRAM positions, weight-section positions and float constants aside) for 198 and 71. Of the other graphs, 10 run an odd row count on one PE where DEEPX's compiler splits the rows 4 and 3 (inputs of 80 to 144 channels), 4 compute a 1000-way classifier over whole groups instead of a prefetched partial group, 1 uses the table for leaky ReLU, and the rest use layers not lowered yet (5x5 and 7x7 depthwise kernels, global averages as graph outputs), split a convolution into parts DEEPX's compiler copies and requantizes, or an RGB input, which the oracle tool does not pass [T].

## 5. Quantization constants

Rules that reproduce the reference compiles [R] [T], all in FP32 unless stated:

- activation step `s = (hi - lo) / 255 + eps` with `eps` the FP32 machine epsilon; `inv = r15(1 / s)`; `off = r15(-128 - lo / s)` with the division in double precision;
- weight step per channel `w_s = absmax / 127 + eps`; `q = round_half_even(w / w_s)`;
- `S = r15(w_s * s)`; `B = r15(b - w_s * s * zp * sum(q))` with `zp = -128 - lo / s` (matches 96% of reference bias values; the rest differ by a few units in the last place).

A range symmetric about zero has no code for zero: with `lo = -hi`, `off = r15(-128 + 127.5)` is about -0.502, so an input of exactly 0 converts to code -1, which the bias term turns into -0.498 steps. A row of zeros then gives `-0.498 S sum(q)` per output instead of 0, and sparse rows (post-SiLU or post-GELU, normalized per row) carry that error for every zero input. The device follows the conversion model and the bias rule exactly here: linear layers over 1, 16 and 64 pixels with 0% to 99% zero inputs match the host model to within 1.5e-5 of outputs up to 2 [S]. Ranges with a whole-number offset keep zero exact; the two-plane quantizers of section 4b use `off = 0` (range `[-128 s, 127 s]`).
## 6. Not yet understood

- The OPAQUE words (constant in every compile we made), for example 92, 101, 102, 118, 119 and word 1.
- The rank-2 (MatMul) input layout across several tiles (we lower such layers with the NCHW command form).
- The meaning of the prefetch tile command's scale source and destination offsets: they fit `PE1 start / 16 + valid - valid / 16` and `PE0 tile / 16 + valid - valid / 16` on our references.
- What a width field of 0 means on a command that fetches weights, what values above 4 do, and whether the two PEs of one command may use different widths (every packed graph we ran gives both the same).
- Whether the elementwise operand scales (words 17 and 21) apply to binary operations.
