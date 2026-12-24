<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 simulator

`dxcc-sim` runs one compiled graph from a DXNN v9 file on the host and computes what the card would return. It reads the commands and weights of the file, so it also finds mistakes in the command stream.

```sh
cargo build -p dxcc-sim
dxcc-sim run graph.dxnn x.bin y.bin --frames 1
dxcc-sim run graph.dxnn image=image.bin,calib=calib.bin y.bin
dxcc-sim run graph.dxnn x.bin query=query.bin,key=key.bin
dxcc-sim check graph.dxnn --golden graph.out
dxcc-sim check graph.dxnn --inputs data/in --golden data/out
dxcc-sim coverage graph.dxnn
dxcc-sim time graph.dxnn
```

Put the binary on `PATH` or prefix each subcommand with `cargo run -p dxcc-sim --`.

| Subcommand | Use |
| --- | --- |
| `run` | compute the outputs of one or more frames |
| `check` | compare with recorded outputs and report the file, frame and element of the first mismatch |
| `coverage` | print command counts, the words read per command form and the weight widths |
| `time` | estimate the time on one core |

## Input and output files

- A frame is a run of little-endian FP32 values in logical shape order, without alignment padding. A graph with input `[1, K, 1, S]` takes all `S` rows in one frame. `--frames N` runs `N` frames one after another, each with fresh state.
- Image graphs with a `UINT8` input take the packed `[H][W][3]` bytes.
- With several inputs or outputs, pass one `name=path` pair per tensor, separated by commas. Every file needs the same number of frames.
- `check` reads `<output-name>_<frame>.bin` from the golden directory, with frame numbers from 0 without gaps, and `<input-name>_<frame>.bin` from `--inputs`, the golden directory or `graph.inputs/` next to `graph.dxnn`.

Graphs from `dxcc vla-row [--two-plane]` take INT8 codes, and their files can have two orders:

| `--input-order` | Layout | Written by |
| --- | --- | --- |
| `logical` (default) | `[1, K, planes, rows]` | what `dx_open_rt --inputs` reads |
| `blocked` | `[ceil(K / 64)][planes][rows][64]` | `tools/llm/ffn2.py inputs --rows`, or a copy of the device's `INPUT` |

Both have the same size, so a wrong order gives wrong outputs without an error. The coarse plane comes before the residual plane. `K` is rounded up to a multiple of 64, and the file must contain the codes of the padding channels.

## Use from Rust

`Graph::from_bytes` and `Graph::read` load a file, `Graph::inputs` and `Graph::outputs` list the shapes, and `Graph::run` and `Graph::run_bytes` run it. `Graph::run_named_bytes` takes named inputs, `Graph::run_named_outputs_bytes_in` returns one buffer per output, and `Graph::run_bytes_in` selects the input order.

For commands that are already in device memory, call `Program::decode` with the command bytes, the encoded `InputKind` and the sizes of INPUT, OUTPUT and WEIGHT. A `Program` can be shared across threads. `Program::run` borrows WEIGHT and the encoded INPUT and returns the whole OUTPUT arena. Bit `i % 64` of `unknown[i / 64]` marks byte `i` as never written or padding; such a byte is `0xff`. INPUT, OUTPUT and WEIGHT must not overlap on the device, and each run starts with an unwritten OUTPUT. Pass that mask to `run_with_unknown_input` if the bytes are the INPUT of another program. A NaN in FP32 INPUT counts as unknown; gaps between several inputs count as known unless the mask covers them, so a graph that reads them is not refused.

## What it supports

- Files with one compiled NPU graph, FP32 `ALIGNED` inputs and outputs, and one `UINT8` image input `[1, H, W, 3]` (`PRE_FORMATTER` or `PRE_IM2COL`).
- Linear layers over one or many pixels with 2-, 4-, 5-, 6-, 7- and 8-bit weights (a partial group of 64 channels only with 8 bits), and attention products of two tensors.
- Dense 1x1, 1x3, 3x3, 5x5 depthwise, 3x3 depthwise, 6x6 (RGB) and 7x7 convolutions, dilation 2 and 4 for dense 3x3, requantization, clamps, activation tables and residual adds.
- Max, average and global average pooling, nearest 2x resize, RGB formatters.
- FP32 add, multiply, scale, tables, transposes, copies, RMSNorm and softmax in SRAM. Row sums take 9, 16, 189, 1,500 and multiples of 64 up to 4,032 values.
- Prefetches, SRAM copies and stores as in [FORMAT.md](../FORMAT.md).

The simulator verifies the index, checksum, fields and memory ranges of every command. It stops at an unknown form or layout and names the command or field.

It refuses:

- CPU subgraphs, bundles and host DAGs
- other INT8 graph inputs, and image bytes scaled by anything but `byte - 128`
- an RGB first layer that reads its patches or rows from SRAM, and pooling that skips or leaves rows in SRAM
- DX-COM's fused FFN and ShortConv graphs, and FFN and ShortConv graphs of `dxcc` without FP32 input
- outputs that depend on a value the graph never wrote
- images in the SRAM room of a partial weight group, and several rows with stored `K` below 64 without pixel batching ([limits](../FORMAT.md#6-limits))

## Arithmetic

`t15` cuts FP32 to 15 mantissa bits, and `R` rounds once to 15 mantissa bits, ties to even. The formulas for the [input conversion](../FORMAT.md#21-input-conversion-0x820), [linear layers](../FORMAT.md#3-weight-section), and [residual adds and tables](../FORMAT.md#4d-convolutional-graphs) are in FORMAT.md. To reproduce the outputs you also need these rules:

- Products of INT8 codes add up as integers. Rounding starts with the scale.
- Each addition and multiplication rounds on its own. Computing in FP32 and rounding afterwards rounds twice and differs at ties.
- There are no denormals. A value below 2^-126 is a zero of the same sign; a nonzero product below it is +0.
- A table uses segment `i` when `t15(break[i - 1]) <= y < t15(break[i])`.
- A sum over a row adds each block of 64 values in a balanced tree of adjacent pairs and then the block sums in order, with one `R` per addition.
- Average pooling divides by `k^2`, also over padding, and rounds halves away from zero.
- The single-table root of `--fast-rsqrt` returns infinity above its [range](llm-graphs.md#options-that-change-the-commands).

## How far to trust it

The outputs equal those of a DX-M1 bit for bit in our recorded runs of linear layers and fused decoder layers of language models, attention with softmax, RMSNorm, convolution tests, YOLO11n, Whisper, SenseVoice and openpilot graphs. DX-COM's linear layers over 64 pixels and some multi-layer forms of convolution, pooling and resize have only been compared with a host model. An input that no recording covers can still differ, so compare a new graph with the card once.

`cargo test -p dxcc-sim` runs the tests, and `cargo run -p dxcc-sim --example probes -- DIR` writes a set of test graphs with expected outputs. `tools/silicon/replay_recordings.py MANIFEST.tsv` compares your own recordings; each line names a form, a graph, an input directory and an output directory.

## Time estimate

`time` prints an estimated NPU time for one core and one call plus the host overhead (`--work` adds the work counts, `--legacy` uses an older formula). On 58 graphs that were not used to tune it, the error was 11.5% on average, and single graphs can be off by half. Use it to compare graphs and find slow commands, and measure on the card for anything else. It leaves out queueing, several cores and throttling.
