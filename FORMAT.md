<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DXNN v9 and the M1A command stream

Field-by-field DXNN v9 container and DX-M1 (M1A) command stream specification (450 linear cases plus vision, fusion, CNN and prefill sets, and DX-M1 silicon measurements).

## 1. Container

| Offset | Size | Field | Value |
| --- | --- | --- | --- |
| 0 | 4 | magic | `DXNN` |
| 4 | 4 | format version, u32 LE | 9 |
| 8 | 8 | header length L, u64 LE | |
| 16 | 4 | CRC-32 (IEEE, zlib) of header text | |
| 20 | 4 | flags, u32 | 0 |
| 24 | 8 | reserved | zero |
| 32 | L | header, compact ASCII JSON (`,` and `:`) | |
| 32+L | | payload | |

Header keys in order: `schema_version` (1), `version` (9), `payload_offset` (`= 32 + L`), `payload_size`, `hw_config` (`chip_version` `"M1A"`, `mac` 4, `is_unsigned` false), `data`.

`data` holds `{"type": "bytes" | "str", "offset", "size"}` descriptors (payload-relative; empty = offset 0, size 0) in key order: `merged_model`, `npu_models`, `cpu_models`, `graph_info`, `compile_config`, `compiled_data` -> `M1A_4K` -> `npu_0` -> `{rmap, weight, rmap_info}`, `vis_npu_models` -> `npu_0`, `vis_cpu_models`. Payload packs sections back to back without padding: `vis_npu_models/npu_0`, `compile_config`, `graph_info`, then per-graph `rmap`, `weight`, `rmap_info`. Reader also accepts optional `bitmatch` and `ppu` sections.

### Metadata sections

| Section | Text layout | Content |
| --- | --- | --- |
| `compile_config` | one-line JSON, `, ` and `: ` | input shapes, calibration count and method, compiler version, weight bit width |
| `graph_info` | 2-space JSON | inputs, outputs, `toposort_order`, per-graph `device: NPU` |
| `rmap_info` | 2-space JSON | versions, graph name, `mac` 4096, `size` (region sum), `counts` (layers, commands), regions `RMAP`, `WEIGHT`, `INPUT`, `OUTPUT`, `TEMP`, I/O tensors |
| `vis_npu_models/npu_0` | ONNX `ModelProto`, no initializers | nodes with sorted attrs (`dilations` added to Conv), IR 10, opset 21 |

`rmap_info` tensors: `FLOAT32`, `ALIGNED`, `align_unit` 64 for inputs and 16 (`<= 64` ch) or 64 (`> 64` ch) for outputs. NCHW `[1, C, 1, 1]` stores channel-last (`shape_encoded` `[1, 1, 1, C]`, `CHANNEL_FIRST_TO_LAST` / `CHANNEL_LAST_TO_FIRST`); rank-2 `[1, C]` is untransposed. `INPUT` = 4 bytes x input width rounded up to 64; `OUTPUT` holds aligned FP32 outputs followed by align-64 INT8 input copy.

## 2. Commands

`rmap` holds 960-byte commands of 240 little-endian 32-bit words: word 237 = XOR(0..236), words 238 and 239 = 0. Edited commands with recomputed checksums run on DX-M1; hardware exposes a command-checksum error interrupt.

Classes (word 0): `0x820` input conversion, `0x800` converted-input store, `0x2008` linear tile, `0x2000` store, `0x0` prefetch, `0x2020` elementwise. Word 2 = `layer << 16 | command index` (input conversion = layer 0; linear = layer 1, or layer 2 for rank-2 with 4 layers). Linear commands hold two PE blocks: PE0 at words 83-167, PE1 at 168-236 (+85 words).

### 2.1 Input conversion (`0x820`)

| Word | Content |
| --- | --- |
| 14, 15 | clamp 127 and -128 |
| 16, 18 | offset `off`, FP32 (word 16 absent for rank-2) |
| 17, 21 | multiplier `inv`, FP32 (word 21 absent for rank-2) |
| 85 high | padded input width / 16 |
| 94 | `64 << 16 \| padded width` |
| 97 high | input width (padded to 64 above 64 channels) |
| 115, 116, 201 | 64-channel chunk count |
| 120 | bytes: input bank 0, no weights (`0x3f`), output bank 1, `0x3f` |
| 134-138 | FP32 input load: `0x4001 << 16 \| units`, units, -, units, SRAM bank 0 |

Computes `qx = clamp(round_half_even(r15(r15(t15(x) * inv) + off)), -128, 127)` (15 mantissa bits; plain FP32 diverges within ~0.002 of `.5`).

### 2.2 Linear tile (`0x2008`)

| Word (PE0 / PE1) | Content |
| --- | --- |
| 94 / 179 | `N << 16 \| channels in this tile` |
| 97, 99 / 182, 184 | weight rows per channel in high half |
| 98 / 183 | `1 << 16 \| channels in this tile` |
| 107, 108 / 192, 193 | tile first channel in scale memory, 32-channel units |
| 114, 116 / 199, 201 | channels / 16 |
| 120 / 205 | bytes: input bank, first weight bank, output bank, `0x3f` |
| 125 / 210 | `0x41` normal; `0x45` before scale reload; bits 4-7 hold weight width / 2 (sec 3a) |
| 130-133 / 215-218 | weight fetch: `0x4001`; length in 64-byte units (both halves); source from weight base; SRAM dst |
| 134-138 | INT8 input load from `OUTPUT` (first tile only) |
| 139-143 / 224-228 | previous tile store (double-buffered plans) |
| 144-149 | per-channel scale and bias load (first tile of each load) |

Only the high half of weight length controls DMA fetch (halving it on a 2048 x 2048 compile cut device time from 103 to 98.6 us and left stale SRAM; halving low half changed nothing; relocating weights and source words kept outputs identical).

Scale/bias load (16 channels per 64-byte unit): word 144 = `(0x2000 | len / 2) << 16 | (0x4000 | len)` (+ bit 15 if odd); word 145 = `count * 0x11 << 24 | stride << 12 | stride` (1 segment, or 2 segments with `stride = PE0 channels / 16`); 146 scale source; 147 scale memory (`0x8000000 + dst`); 148 bias source (`N / 16 + w146`); 149 bias memory (`0xC000000 + dst`). Section 4 lists selection rules.

### 2.3 Stores (`0x800`, `0x2000`)

Words 139-143 (PE0) and 224-228 (PE1): `0x4001 << 16 | units`, units, `OUTPUT` DRAM offset in 64-byte units, units, SRAM source. Word 125/210 is 2 on the last command of a layer and 0 on intermediate stores.

## 3. Weight section

```text
[FP32 scale  x N][FP32 bias x N][INT8 weights]
```

INT8 weights pack in 64-output-channel groups (last group zero-padded), input-row-major, 64 bytes/row (sec 3a gives packed form). Rows per channel: input width rounded up to 64, or input width below 64 (at least 9); PE0 channels precede PE1.

Per output channel `n`: `y[n] = R(R(t15(S[n]) * R(acc[n])) + t15(B[n]))` (`t15` truncates to 15 mantissa bits; `R` rounds once ties to even; sec 4d). Silicon matches within `3e-5` of range, bit-exact on identity weights.

## 3a. Packed weights

DX-M1 natively reads 6-, 4-, and 2-bit weights (DX-COM 2.5.1 emits INT8 only; `wbit` changes no command word). Only weight tiles, word 125/210 bits 4-7, and fetch lengths change; packed silicon outputs match INT8 storage of identical values byte for byte.

| Word (PE0 / PE1) | Content |
| --- | --- |
| 125 / 210, bits 4-7 | weight width / 2 on fetching command: 4 (INT8), 3 (6-bit), 2 (4-bit), 1 (2-bit) |
| 131 / 216 | fetch length in 64-byte units (both halves): INT8 length x width / 8 |
| 132 / 217 | tile source in 64-byte units from weight base |
| 94 / 179, low half | output channels `n` of tile |
| 99 / 184, high half | input rows `K` of tile (INT8 tile = `n K` bytes) |
| 146, 148 | scale and bias sources when word 144 set (64-byte units) |
| 237 | XOR of words 0 to 236, recomputed after every edit |

A tile holds `n / 64` groups of 64 output channels; each group is `K` rows of `8 x w` bytes (`K x 8 x w` bytes apart). Lane `l` holds signed two's-complement bits `[l w, (l + 1) w)` LSB-first in `-2^(w-1)` to `2^(w-1) - 1` (INT8 = `w = 8`):

```text
w = 4, 32 bytes per row:  byte 0 = lane 1 << 4 | lane 0, byte 1 = lane 3 << 4 | lane 2, ...
w = 6, 48 bytes per row:  lane 0 in bits 0-5 of byte 0, lane 1 in bits 6-7 of byte 0 and 0-3 of byte 1, ...
w = 2, 16 bytes per row:  byte 0 = lane 3 << 6 | lane 2 << 4 | lane 1 << 2 | lane 0, ...
```

- Only the fetching command carries width; subsequent many-pixel groups (sec 4c) reusing SRAM keep 0 in bits 4-7 and still compute packed.
- Short fetches compute with stale SRAM. Hardware sweep of 12,288 compute-command field edits (rounds of 5,459 and 6,829, recovered by least squares over 2,304 random inputs; INT8 baseline R² 0.999998) recovered signed 6-, 4-, and 2-bit LSB-first lanes at median correlation 1.000 (R² 0.999998) for bits 4-7 = 3, 2, 1; 390 invalid edits (~3%) hung the NPU until reset. Always run `dxcc validate`.

`dxcc pack` (`--bits W` or `auto`) repacks tiles, sets width/fetch/checksums, and compacts `WEIGHT` when gaps are named by prefix loads (146, 148); `--compact-prefetch` also relocates non-tile raw prefetches (such as RMSNorm gamma loads in `mega`/`sconv`), while unnamed constants without that flag keep tiles in place. `--unpack` restores INT8 byte for byte; `dxcc ffn2 --bits` and `sconv --bits` emit packed directly. `dxcc validate` refuses non-linear packed fetches, unequal length halves, wrong length (`!= n K w / 8`), and width `> 4`.

1-core device time on DX-M1 module 1, LFM3-1.7B shapes:

| Graph | INT8 | W6 | W4 | W2 |
| --- | ---: | ---: | ---: | ---: |
| gate/up projection, 2048 to 15360 | 756 us | 614 us | 600 us | 543 us |
| down projection, 7680 to 2048 | 489 us | 416 us | 409 us | 381 us |
| feed-forward block in one graph, DX-COM | 1140 us | 927 us | 905 us | 820 us |
| two-plane feed-forward block, `dxcc ffn2` (one K slice) | 1309 us | 1094 us | 1073 us | 989 us |

3-core inferences/s on module 1 (DEEPX `run_model`):

| Graph | INT8 | W6 | W4 | W2 |
| --- | ---: | ---: | ---: | ---: |
| gate/up projection | 1368 | 1819 | 2668 | 3858 |
| down projection | 2705 | 3520 | 4890 | 6615 |
| two-plane feed-forward block | 894 | 1181 | 1705 | |

On one core, multipliers limit packed graphs to ~38 to 58 G weights per second, so W6 and W4 take 0.79 to 0.85 of INT8 time. One-core INT8 weight and prefix streaming reaches 41.8 GB per second (`gate/up`) and 32.2 GB per second (`down`); ~43 GB per second is the three-core INT8 rate from `run_model` inferences per second. Across all three cores, W6 and W4 approach that DRAM ceiling, whereas W2 stays compute-limited at 30.8 GB per second (`gate/up`) and 26.1 GB per second (`down`).

## 4. Tiling and SRAM

SRAM uses 64-byte units, 18 banks of `0x800` units (128 KiB), high bits `0x4000000`. Bank 0 holds input; each buffer takes one output bank plus that PE's largest tile weight banks.

- PE split: PE0 takes `ceil(units / 2)` 64-channel units, PE1 takes the rest.
- Mode order (first fitting 18 banks): 2 PEs double-buffered -> 2 PEs single-buffered -> PE0 single-buffered (`K >= 16384`).
- Tiles: fewest fitting 18 banks (`<= 4096` ch/PE tile), larger tiles first.
- Double-buffered plans fold tile `i-1`'s store into tile `i` + one final store; single-buffered follows each tile with a store.
- Each 64-channel weight unit takes `K / 2048` banks (`K = 7680` forces single-buffered 1 unit/PE). Cutting `K = 7680` into two slices of 3840 + FP32 adds restores double buffering and cuts two-plane LFM3-1.7B FFN device time from 1.310 ms to 1.204 ms.

### Scale and bias loads

Scale memory holds 4096 entries:

- `PE0 <= 2048`: single load at tile 0.
- Else: two-segment loads (`<= 2048`/PE) or contiguous load of all PE0 + initial PE1 tiles followed by remaining PE1 (contiguous chosen if first load covers `>=` tiles).
- If a PE0 tile exceeds 2048 channels: class `0x0` prefetch fetches weights and PE0 scales; tile command loads PE1 scales (offsets in sec 6); both read from position 0.
- Tile before a reload sets bit `0x4` in both control words.

### Output widths that are not a multiple of 64

- `WEIGHT` and prefix round `N` up to 16 (last group stores valid channels; padding scale 0, bias `-2^31`); command `N` fields round up to 64.
- Partial group fetches separately with `(valid channels / 16) << 11` in control word (if PE1 also has full groups, class `0x0` prefetch fetches PE0 + PE1 full groups and tile command fetches partial via slot 0 into PE1).
- Odd 16-channel scale/bias count sets bit 15 of word 144.
- Below 64 outputs: stores 64-wide scratch after INT8 input, then `0x2020` (`* 1.0`) copies valid channels (5 layers).

## 4a. Convolutions

Single NCHW conv uses 4 commands: input convert (layer 1), INT8 store (layer 1), `0x2008` conv (layer 3), store (layer 3). Even output rows split rows across PE0/PE1 sharing weights; odd rows with 64 outputs and 3x3 use PE0 only. Fields differing from linear (PE1 at +85):

| Word | Content |
| --- | --- |
| 1 | mode: `0x2000_0200` 2 PEs splitting rows, `0x2000_0800` 1 PE; 1x1 adds `0x2000` and `F << 20`, `F = min(16, 512 / C, ceil(16 x pixels / C))` when `F >= 4` |
| 83 | 64 x output pixels of PE |
| 92, 93 | `chunk = min(pixels, 32)` (16 for 16-ch inputs) at w92[16-23]; `r << 26 \| (pixels - r)` in w93, `r = (pixels - 1) % chunk + 1` |
| 95 | PE output rows `<< 16 \|` output width |
| 96 | PE output pixels |
| 97 | `C << 16 \|` PE input rows (unpadded) |
| 98 | input width `<< 16 \|` output channels |
| 99 | `C << 16 \| kh << 11 \| kw << 6` |
| 100 | 3x3 padding flags: `0xFF00_0000`, right `0x4_0000`, left `0x1000`, top `0x1`, bottom `0x40` |
| 101 | stride: `2s << 4 \| s` |
| 119 | `floor(2^30 / output width) + 1` |
| 120, 205 | SRAM banks (input, weights, output; `0x3F` none) |
| 131 | `K' << 16 \| K'`, `K' = C k^2 N / 64` |
| 134, 135, 137 | PE input pixels (135 scaled by `C / 64`, max `H W`) |
| 136 | output pixels x `N / 16` of whole layer |
| 221 | word 136 + PE1 first input pixel |

For 16, 32, or 48 outputs: compute 64 lanes (w94/98/114/116 use 64; w125 `0x41 | N / 16 << 11`; w144 byte 1 `0xC0` below 32 outputs), store to 64-lane FP32 scratch, copy valid channels via `0x2020` (layer 5, `* 1.0`), final store (7 layers, output `%12`).

Depthwise 3x3: w99 reads 1 input channel/filter, w131 uses `K = 9`, w92 `0x8001_0101`, w93 `1 << 26 | (pixels - 1)`, mode adds `0x2000` with pixel batch 6 (8 if `<= 4` px/PE, 4 on 1 PE dropping `0x800`).

Weights match linear layout with `K = k x k x C` (`k x k` depthwise), kernel taps outer, input channels inner; `C < 64` stores 64 ch; SRAM puts weights first if smaller than larger PE input (1 PE: input, output, weights); device pads with input zero point. `dxcc` always writes `CHANNEL_FIRST_TO_LAST` even when `C = H = W`.

## 4b. Graphs of several layers

Intermediates live in `OUTPUT` (`TEMP` size 0) with dead-offset reuse and graph output at 0; elementwise chains stay FP32 without requantizing. Multi-layer `WEIGHT` packs all scales, then all biases, then each layer's INT8 weights. Below, `U` = 64-byte units (16 FP32 or 64 INT8 values), `C` = channels.

Elementwise (`0x2020`, FP32 in and out):

| Word | Content |
| --- | --- |
| 13 | `0x80` scale, `0x6080` add, `0xA080` multiply, `0x1080` activation table |
| 17, 21 | operand scales (FP32): scale factor for `0x80`, 1.0 otherwise (21 binary only) |
| 24-70 | activation table (below) |
| 85, 86 | `U << 16 \| U`, `U << 16 \| 1` (binary: 88 repeats 85, 87 = 1, 89 = `0x1_0000`) |
| 113, 114, 116, 201 | `0x2000_0000 \| U`, `U`, `U`, `U` |
| 120 | banks: op1 in 0 (unary) or 2 (binary), op2 in 0, result in 1 |
| 126-129 | second operand load: `0x0301 << 16 \| U`, `U`, DRAM offset, bank 0 |
| 134-138 | first operand load: `0xC001 << 16 \| U`, `U`, DRAM offset, `U`, SRAM |

- Quantizer from `OUTPUT` (`0x820`, INT8 result): word 13 is `0x60_A088` (multiply), `0x60_6088` (add), or `0x60_1088` (table); 14/15 clamp 127/-128; 17/21 = 1.0; 19 post-binary offset; 85 `U << 16 | 4`; 94 `C << 16 | C`; 97 `C << 16 | 1`; 116/201 INT8 units.
- Dequantizer: `0x2008`, word 1 `0x2080_2000`, word 13 `0x80`, scale/off in 17/18, INT8 load 134-138, no weights.
- Activation table: 15 ascending breakpoints (24-38), 16 slopes (39-54), 16 intercepts (55-70); segment `i` computes `slope * x + intercept` from breakpoint `i - 1`. DX-COM folds next quant scale/off into the table and fuses sole-consumer SiLU/sigmoid into linear word 13 `0x1_1280`.
- Two-pixel shared-weight linear (`[1, K, 1, 2]`): words 83/168 `0x80`, 92 `0x8102_0100`, 93 `0x800_0000`, 95 `0x1_0002`, 96 `2`, 98 `2 << 16 | channels`, 115/200 `8`, 116/201 `4 << 16 | 2 x channels / 16`, 119/204 `0x2000_0001`, 2x INT8 input units, 2-segment stores (`0x4002 << 16 | units`, row stride). Input convert: 83 `0x81`, 86 `4 K / 64 << 16 | 2`, 95 `0x2_0001`, 96 `2`, 97 `K << 16 | 2`. Pixels must interleave every 64 channels via segmented stores (`(0x4000 | segments) << 16 | 1`, stride 2; back-to-back rows failed on DX-M1).
- Elementwise reading `INPUT` directly (`0x4001`, word 136 offset in 64-byte units) truncates to 15 mantissa bits (`dxcc ffn2` device-side split; multi-vector packed inputs).
- Elementwise with per-channel FP32 constant in `WEIGHT` (130 `0x4001`, 131 `U << 16 | U`, 132 offset, 133 bank 2, tensor in bank 0, word 125 `0x41`, word 120 `0x0201_3F00`, 21, 87-89): lowers grouped 1x1 conv (`r15(a * c)` for 15-bit constants). In DX-COM, a `[1, 12288, 1, 1]` input uses 256 bytes/channel (word 13 = 0 + words 4-6 on `0x2008` and paired `0x808` to transpose); `dxcc sconv` stays dense and builds LFM3 ShortConv (7-tap conv + 6 prior `B*x` rows) in 68 commands matching `tools/llm/sconv.py` on DX-M1.
- Leaving PE1 bank word 205 = 0 (instead of `0x3F3F_3F3F`) stalled DX-M1 until recovery. `dxcc validate` passes all 1008 files (635 refs, 114 DX-COM LFM3, 259 ours) + 18 ShortConv graphs; rejects DX-COM fused LFM3 graphs with word 13 set + word 83 zero or mismatched word 126 loads.
- Native SRAM RMSNorm (`m1a_graph::rmsnorm`, `rmsnorm_quant`) prefetches input into bank 1 and gamma into bank 4, squares into bank 6 (`0xa0`), sums into bank 0 (`word 121/122`), forms `mean + eps` in bank 2 (`0x80`), runs reciprocal square root, broadcasts (`0x8080`, `word 75`), and multiplies by gamma. By default, reciprocal square root emits 3 chained PWL tables (`0x1080`, `0x5080`, `0x5080`) plus 3 Newton refinement commands (`0x8080`, 6 commands total). Opt-in `--fast-rsqrt` emits 1 shifted PWL table (`0x1080`) plus the same 3 Newton commands (4 commands total, `~3.4e-4` relative error on `[9.5e-7, 1024]` for `eps < 1e-5` or `[3.8e-6, 4096]` for `eps >= 1e-5`).
- Opt-in `--fuse-add-rms` (`dxcc mega --one-plane-norm`, `add_rmsnorm_quant`; no per-graph parity record) prefetches gamma into bank 4, runs residual `Add` (`0x2020`, `0x6080`) into bank 1, writes the residual sum with an intermediate `0x2000` store (`word 125 = 0`, keeping the layer open), then runs the SRAM RMSNorm + INT8 quantization directly from bank 1 and bank 4 without re-reading the sum from DRAM.
- Opt-in `--compact-ops` (`dxcc ffn2`, `dxcc sconv`; end-to-end LFM3 `lfm-chain` KL 0.0315 at 22.27 tokens per second, no isolated per-graph parity record) enables scaled binary `Add` (`0x6080`/`0x60_6088` with non-unit `w17`/`w21`), SRAM `0x8080` `SiLU * up` multiply, and free-list arena compaction; default emission stays byte-identical to `main`.

## 4c. Many pixels

Matches DX-COM `[1, K, 1, 128]` prefill compiles (`m1a_rows`) word for word on `2048 x 2048`, `2048 x 15360`, and `7680 x 2048`. Blocked INT8 `[K / 64][P][64]` stores pixel `p`, channel `c` at `((c / 64) P + p) 64 + c % 64`. Input convert writes `px` pixels/command (64 for `K = 2048`, 26 for `K = 7680`) via `K / 64`-segment stores (`P` units apart): 83 `64 px + 1`, 85 `4 K / 64 px << 16 | 4`, 86 `4 K / 64 << 16 | px`, 95 `px << 16 | 1`, 96 `px`, 97 `K << 16 | px`, 116 `K / 64 px`.

Linear layer runs pixel groups (`<= 64` px/group; first fetches tile weights, others reuse SRAM):

| Word (PE1 at +85) | Content |
| --- | --- |
| 83 | 64 x pixels of group |
| 92 | `0x8100_0100 \| min(px, 32) << 16` |
| 93 | `r << 26 \| (px - r)`, `r = (px - 1) % min(px, 32) + 1` |
| 95, 96 | `1 << 16 \| px`, `px` |
| 98 | `px << 16 \| channels` |
| 115, 116 | `4 px`, `4 << 16 \| px x channels / 16` |
| 119 | `floor(2^30 / px) + 1` |
| 125 / 210 | `0x41` fetch, `0x5` tile's last group, `0x1` others |
| 134-138 | input load: `(0x4000 \| K / 64) << 16 \| px` (`0xC000` from `OUTPUT`), `P`, group's first block, `px`, SRAM |
| 139-143 / 224-228 | store: `(0x4000 \| px) << 16 \| channels / 16`, output row units, first pixel + tile offset, `channels / 16`, SRAM |

Banks: PE0 weights from 0, PE1 weights next, then per buffer (group input, PE0 out, PE1 out). Pick fewest tiles fitting 18 banks (single-buffered only if fewer tiles): `2048 x 2048` double-buffered (2 groups of 64, tiles 384/320/320), `2048 x 15360` single-buffered (18 tiles of 448/384), `7680 x 2048` double-buffered (groups of 43/43/42, 16 tiles of 64).

`FORMATTED` uint8-cast input: `dtype_encoded` INT8, scale `1 - 2^-16` (`0.9999847412109375`), bias -128, loaded directly from `INPUT` (`0x4000` in word 134) without convert command.

`dxcc ffn2 --rows M` reads `FORMATTED` `[1, D, 2, M]` (plane 0 in `p < M`, plane 1 in `p >= M`), runs FFN width in 512-channel chunks (`OUTPUT` = 5.0 MB vs 29 MB unchunked at `M = 128`, byte-identical on DX-M1), splits 32768-channel quant/dequant commands (`0x8000` corrupted plane 2 on silicon) into 16384-channel half-chunks, and outputs channel-last FP32 `[1, D, 1, M]` (LFM3 layer 5 matches `tools/llm/ffn2.py` within `1.8e-4`).

## 4d. Convolutional graphs

`dxcc cnn` (`m1a_cnn`) keeps intermediates as blocked INT8 `[c / 64][h w][64]` in `OUTPUT` (or SRAM); only the last layer writes FP32.

A convolution whose result feeds another layer is class `0x808` instead of `0x2008`. Its per-channel scale and bias already hold the next layer's quantization (`S' = S / s_out`, `B' = B / s_out + zp_out`), the result is rounded half to even and clamped to words 14 and 15 (127, -128), and a class `0x800` command stores it, one segment per block of 64 output channels, blocks `ho wo` pixels apart. Against an FP32 result: word 113 is `0x2000_0000`, 114 and 115 are 0, 116 is the output pixels times the output blocks and 118 is `0x1E00`. When PE1 works on its own rows or channels, words 150-155 load the scales and biases a second time, into PE1 scale and bias memories (`0x10 << 24` and `0x14 << 24`, covering PE1's own channels under a channel split).

- Activation/fusion (word 13): `0x1_0280` + `0x400` ReLU, `0xC00` ReLU6, `0x800` leaky ReLU, `0x1000` table, `0x6000` residual add (`0x4000` for table-before-add, residual x word 21 added after table with zp in intercepts), plus `0x10E` (2 PEs, no add) or `0x8` (INT8). Clamps run in output codes: word 20 (and 19 on 2-PE path) = `zp_out`, word 23 = `6 / s_out + zp_out`. Sigmoid, SiLU, and HardSwish fold output quant into the 16-segment table.
- Fused residual add: conv input moves to second-operand load (126-129 / 211-214, class `0x0300 + in_blocks`), main load reads residual into top byte of word 120 (205), word 21 = `m = s_res / s_out`, bias adds `zp_out - m zp_res`; device adds `R(t15(m) * code)` before activation. Above 64 outputs requires pixel batching (word 1 `0x40_2000`; without it DX-M1 stalled until recovery).
- Arithmetic: every FP24 multiply and add rounds its exact result once to 15 mantissa bits, ties to even: `y = R(R(t15(S) * R(acc)) + t15(B))`, residual `R(y + R(t15(m) * code))`, table `R(R(t15(slope) * y) + t15(icpt))`, then half-to-even INT8. Twice-rounded FP32->FP24 compounded to cosine 0.992 on ResNet-50; on four residual probes (200 704 FP32 values) once-rounded matches 100%, twice-rounded 99.83%, fused/truncating at most 89%; on 75 Qwen3-0.6B W6 linear graphs (2 362 368 outputs, 8 frames each) once-rounded misses 0 vs twice-rounded 4 554 (0.19%). Whole ResNet-50 and MobileNetV2 (100 images each) match bit for bit on DX-M1.
- Probe graph (`dxcc cnn --probe DIR`): disables `OUTPUT` reuse, exports whole `OUTPUT` as FP32 `[1, units x 16]` with `DIR/map.json` and `--emulate` host values.
- Padding: word 100 top byte = input INT8 zero code; low bits = pad counts (top 0-5, bottom 6-11, left 12-17, right 18-23).

Planning:

- Even output rows split rows across PEs; odd rows with `>= 128` outputs split channels (PE0 `ceil(units / 2)`, PE1 weights 215-218, mode `0x2000_0800`; depthwise channel split uses `0x2060_2000`); fewer outputs run PE0 only. Odd rows with 64 dense outputs and `< 64` input channels split rows `ceil`/`floor` (4 and 3 of 7; PE1 fetches own weights, word 1 `0x2000_2000` + 1x1 batch `>= 4` in bits 20-23).
- Single command if PE in + out + residual fit 4 banks (weights first unless larger than 1 PE input, or `> 2` on 1 PE: matches 445 of 447 2-PE and all 30 1-PE refs). Otherwise double-buffered output-channel tiles (weights `> 4.5` banks, or 3/PE under channel split, or tile count `<=` row passes) or row passes (first passes +1 row); words 107/108 (PE0) and 194/195 or 192/193 (PE1) carry tile first channel / 32.
- Non-multiple-of-64 `N` stores last group rounded up to 16 (64 lanes if rows do not fill 64-byte units, e.g. 27 rows of 3x3 stem): class `0` prefetch loads input/scales/full groups, conv fetches partial with `channels / 16 << 11` in word 125 (210 for PE1). Readers read stored width for `>= 64` ch (`96 -> 128`) and actual count `< 64` (`24 -> 24`). FP32 NCHW exits use whole groups; cut-graph FP32 outputs `> 64` ch (YOLO11n 80-class heads) use prefetch.
- FP32 inputs `> 7` banks convert in equal double-buffered row passes; branches run in level order (downsample before main branch).

Special ops & SRAM residency:

- Fused GAP (`Conv -> GAP`): `0x2000_0300` (even) / `0x2000_0900` (odd), word 10 `0x4000_0000`, 11 pixels, 12 `round(2^24 / pixels)`, then `0x808` (word 13 `0x88`, words 17/18 scale/off) requant + 1x1 conv Gemm.
- Pooling (`0x808`, no weights): word 10 `0x8000_0000` (max, pad `0x80`), `0xC000_0000` (avg, divides by `k^2` over padding, rounds half away from zero), `0x4000_0000` (fused GAP); word 11 window, 12 Q24 `round(2^24 / k^2)`, 99 `1 << 16 | k << 11 | k << 6`; double-buffered passes above 1 bank/PE.
- RGB `PRE_FORMATTER` (`[H][W][3]`): `0x808` (word 13 `0x88`, `u - 128`) -> `0x8` (word 81 `0x8000_0000`, 1 pixel/64 bytes) -> 3-ch conv (3x3 or 7x7, word 92 chunk 3, mode `0x2040_2200`, norm folded, pads mean color).
- RGB `PRE_IM2COL` (3x3/6x6/7x7 stems, width `>= 96`, 5x5 keeps formatter; rows padded to 64 bytes): `0x808` (word 1 `0x0040_2000`, word 13 `0x188`, `u x w17 + w16`, words 18/21 repeat, `<= 2` banks/PE; mult 255 saturated) -> `0x8` + `0x808` patch formatter (`3 k^2` lanes rounded to 64, 192 for 7x7, `<= 3` banks/PE) -> 1x1 conv over 27 or 147 ch. Matches 14 DX-COM stems (64 to 640 px) word for word and ResNet-50/MobileNetV2 bit for bit:

| Word | Content |
| --- | --- |
| 77 | `(0x8000 \| units << 6 \| last / 4) << 16 \| units << 5`: row pitch in 64-byte units and last-unit bytes |
| 79, 80 | `px << 16 \| 2 px`; output width `<< 16 \|` rows |
| 92 | `0x8001_0007` |
| 94 | `3 k^2 << 16 \| lanes` on first command, `lanes << 16 \| lanes` on others |
| 95-99 | rows and width, pixels, `3 << 16 \|` input rows, input width `<< 16`, `3 << 16 \| k << 11 \| k << 6` |
| 100, 101 | pad code and padding as for convolutions; stride |
| 116 | pixels x `lanes / 64` |
| 134-138 | PE input rows from converted copy (class `0xC001`) |

- Concat and Split: Concat reserves whole 64-channel blocks (sole-concat conv/upsample stores put whole-image channels in word 94/179; consumers zero padding weights and fold scale/zp). Split is zero-command (sole-split conv emits per-part convs, as in C2f and C3k2).
- Nearest 2x Resize (`0x808`, word 1 `0x2040_2080`, word 13 `0x188`, 17/21 scale, 16/18 off, `cp << 16 | 2 << 11 | 2 << 6`, word 101 `0x42`): double-buffered passes above 4 banks/PE (YOLO11n 40 x 40 to 80 x 80: 2 passes of 10 input rows/PE).
- Concat + Split input-channel decomposition (1x1 conv over two-part concat before/after Resize): computes early input + bias into calibrated INT8 partial (`<split>__dxcc_partial`), then adds partial via residual load after Resize (word 13 `0x17289` for 128-to-32, 80x80). Adds an INT8 rounding step, so accuracy must be evaluated separately.
- SRAM residency (`opt_level` 1 vs golden level 0; default with `--rgb`): omits writer store and reader load, sets bit 2 of word 125 (210), uses word 113 `0x2000_0000 | pixels`, 114 stride, 104 (189) row offset; 3x3 boundary rows copy via class `0` `0xD0` (`0xD000_0000 | blocks << 16 | pixels`); word 101 high half skips extra rows; 6 ResNet-50/MobileNetV2 blocks and whole models match bit for bit. Switching from the older formatter stem (61.3 MB ResNet-50, 30.1 MB MobileNetV2) to `PRE_IM2COL` without residency cuts per-frame DRAM traffic to 59.0 and 25.2 MB; three more resident forms cut traffic further from 59.0 to 28.9 MB (ResNet-50) and 25.2 to 4.9 MB (MobileNetV2) bit-exactly on DX-M1:
  1. In-place dead-residual overwrite (word 120 output bank = residual bank; keeps ResNet-50 56 x 56 in SRAM; not emitted by DX-COM level 1).
  2. Fused 1x1 -> 3x3 row passes through `<= 2` banks/PE (words 103 and 188 input offsets; MobileNetV2 112 x 112 expansion + stride-2 dw in 4 pass pairs).
  3. Resident converted RGB rows in SRAM (word 125 bit 2, word 189 PE1 offset, class `0` boundary copies, words 103 and 188 formatter offsets).
- Host cuts (`--outputs`, `--host-in`, `--host-out`, used for YOLO11n attention): `g0` exports packed FP32 `[1, words]` at `OUTPUT` 0; `g1` reads `UINT8 PRE_FORMATTER` (`codes + 128`) via `u - 128`; silicon bit-exact.
- Coverage vs DX-COM (by evidence grade): 449/450 linear (`dxcom_refs.py`, decoded-tensor re-emit) and 74/78 single conv exact command bytes; 198/254 small CNN probe graphs (excluding the 25 3-channel stems of the 279-case `cnn_refs.py` set) and 71/109 broader `vision_refs.py` single layers match word for word under masked comparison modulo placement and constants (diffs: 10 odd-row 80 to 144 ch 1-PE vs 4/3 split, 4 1000-way whole-group vs prefetch, 1 leaky ReLU table, unlowered 5x5/7x7 dw, GAP outputs, RGB oracle gaps). Bitwise silicon output parity and tolerance metrics are tracked separately ([docs/validation.md](docs/validation.md)).

## 5. Quantization constants

FP32 unless stated:

- `s = (hi - lo) / 255 + eps` (`eps` = FP32 epsilon); `inv = r15(1 / s)`; `off = r15(-128 - lo / s)` (division in f64);
- `w_s = absmax / 127 + eps`; `q = round_half_even(w / w_s)`;
- `S = r15(w_s * s)`; `B = r15(b - w_s * s * zp * sum(q))` with `zp = -128 - lo / s` (96% exact, rest within a few ULPs).

A range symmetric about zero (`lo = -hi`, e.g. `[-1, 1]` with `s = 2 / 255 + 2^-23`, `1 / s` ≈ 127.498) gives `off = r15(-128 + 1 / s) = -0.50194` (`0xBF007F00`, pinned in `numerics.rs` `symmetric_range_constants`; using exact 127.5 would give `r15(-128 + 127.5) = -0.5` and round half-to-even to code 0). Exact 0 therefore maps to code -1 (-0.498 steps, `-0.498 S sum(q)` on zero rows). Both `dxcc compile --plus` (`InputQuant::from_range(-clip, clip)`) and absmax-normalized DX-COM packs carry this zero-to-`-1` bias. Silicon matches within `1.5e-5` (outputs up to 2) over 1, 16, and 64 pixels with offsets 0, -0.5, and -0.502 and 0% to 99% zero inputs. Calibrating with `[-128 / 127, 1]` keeps zero exact (`inv = 126.998`, `off = -0.0019`, code 0); two-plane quantizers (sec 4b) use `off = 0` (`[-128 s, 127 s]`).

## 6. Not yet understood

- Constant OPAQUE words (for example 92, 101, 102, 118, 119, and word 1).
- Rank-2 (`MatMul`) multi-tile input layout (`dxcc` lowers with NCHW form).
- Prefetch tile scale offsets (empirically `PE1 start / 16 + valid - valid / 16` and `PE0 tile / 16 + valid - valid / 16`).
- Weight-width field 0 or above 4 on weight fetches, and mixed PE0/PE1 widths in one command.
- Whether elementwise operand scales (words 17 and 21) apply to binary operations.
