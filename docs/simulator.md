# DX-M1 simulator

`dxcc-sim` runs one M1A 4K NPU graph from a DXNN v9 file on the host. It decodes the rmap
command stream, walks its load, compute and store operations, and reads weights at their
command-specified offsets. The FP32 interface uses the tensor's logical shape. The executor
applies the encoded transposes, alignment, and blocked INT8 layouts inside the graph.
[DXNN and rmap format](../FORMAT.md)

```sh
cargo build -p dxcc-sim
dxcc-sim run graph.dxnn x.bin y.bin --frames 1
dxcc-sim check graph.dxnn --golden graph.out
dxcc-sim coverage graph.dxnn
dxcc-sim time graph.dxnn
```

Use the built executable on `PATH` or prefix each subcommand with
`cargo run -p dxcc-sim --`. A binary frame contains contiguous little-endian FP32
values without alignment padding. Order follows the graph's logical shape, including NCHW
for rank-4 graphs. The batch dimension in the file is one. A row graph of shape
`[1, K, 1, S]` processes all S rows in each frame. `--frames N` reads and writes N
consecutive frames of that shape, each with fresh simulator state. The Rust entry points
are `Graph::from_bytes`, `Graph::read`, `Graph::run`, and `Graph::run_bytes`.

`check` looks for `<output-name>_0.bin` and consecutive numbered outputs in the golden
directory. It reads the matching `<input-name>_<frame>.bin` files from that directory if
present, or from `graph.inputs/` alongside `graph.dxnn`. It compares FP32 bit patterns
and reports the frame and element of the first mismatch.

## Coverage

Word offsets and command indices are zero-based. `coverage` lists command counts, the
word offsets each command form reads or validates, and the widths of fetched
weight tiles. Every command checks the stream index, XOR at word 237, and reserved words
238 and 239. The executor reports the command index and offending word for unknown
command forms, unexpected nonzero words, unsupported descriptors, and invalid memory
accesses. Tensor metadata errors identify the invalid section or layout.

| Command | Supported forms and fields |
| --- | --- |
| `0x820` FP32 to INT8 | Clamp and affine constants at 14 to 21, conversion dimensions at 83 to 119, FP32 INPUT or OUTPUT loads at 134 to 138, INT8 blocked results, and elementwise quantizers using the operation at 13, second operand at 126 to 129, and table at 24 to 70. |
| `0x2008` FP32 MAC | INT8 weights at 130 to 133 and 215 to 218, 2-, 4-, 6- and 8-bit full groups, 8-bit partial output groups, and shared or repeated weight tiles. Includes row linears, 1×1 and 3×3 dense convolution, 3×3 depthwise convolution, and INT8 dequantization using words 17 to 18. |
| `0x808` INT8 compute | Convolution requantization, clamps, 16-segment activations, and residual add before or after activation. Uses convolution dimensions, padding and stride at 94 to 101, separate PE1 scale loads at 150 to 155 when selected, and the residual operand and scale at 21, 120, 126 to 129 and the corresponding PE1 words. |
| `0x808` image operations | Max and Q24 average pooling, global average fused into an INT8 convolution, one-pixel INT8 requantization, and nearest ×2 upsampling. Uses pooling fields 10 to 12 and the image dimensions at 94 to 101. |
| `0x2020` FP32 elementwise | Scale, add, multiply, activation table, and compact copy. Includes a per-channel FP32 constant from the weight section and direct FP32 reads from the graph input. |
| `0x0` prefetch | Weight and input loads and contiguous or two-segment scale/bias loads at 144 to 155. Ordinary tile reuse and partial-group prefetches share the same SRAM bank addresses as their consumers. |
| `0x800` / `0x2000` stores | INT8 and FP32, including segmented and embedded stores at 139 to 143 and 224 to 228, PE0 and PE1, and the previous command's result in double-buffered streams. |

The supported container form has one compiled NPU graph and one ALIGNED FLOAT32 input and
output. For DX-COM 2.5.1 row linears, both `dtype` and `dtype_encoded` are FLOAT32
and `scale` and `bias` are null for both tensors. The INT8 conversion runs inside the
graph using INV and OFF in words 17 and 18 of command 0. The stored width is distinct from
logical K. For the documented full 64-output groups, it is the smallest stored K consistent
with a whole, 64-aligned output row count in FP32 scale, FP32 bias and INT8 tile storage.
Examples are K=720 stored as 768, K=1440 stored as 1472 and K=32 stored as 32. The command
shape fields and fetch lengths specify the layout used by the executor. The simulator
returns the declared output shape, which can include padded channels. DX-COM retains 15 stored
mantissa bits. A range intended to keep zero exact, `[-128/127, 1]`, has recorded readback
values of approximately `126.998047` and `-0.001938`. Bias-free reference compiles
satisfy `B = -S × OFF × Σq_w` within about `3e-7`.

The emitter, `dxcc validate`, and `dxcc-sim` refuse an unbatched, PE0-only dense 1×1
row linear with strided FP32 output, stored K below 64, and more than one pixel. The
K=32, 64-pixel probe using that form timed out on a DX-M1. The working 64-pixel K=32
form from DX-COM batches pixels and splits output channels across both PEs.
[Command checks](../crates/dxcc-target/src/m1a_check.rs)

Unsupported forms include FORMATTED and raw INT8 graph inputs, multi-I/O and CPU subgraphs,
bundles and host DAG execution, RGB preprocessing, DX-COM fused FFNs and ShortConv, SRAM
copy and resident-image offsets, and wide or split prefetches with a nonzero scale-memory
destination offset. The supported FFN and ShortConv command forms are those of the
FP32-input graph builder. [Format limits](../FORMAT.md#6-not-yet-understood)

## Accuracy

Here `t15` truncates a FP32 operand to 15 stored mantissa bits. `R` rounds to that precision
once, with ties to even. Quantization uses
`clamp(round_half_even(R(R(t15(x) × INV) + OFF)), -128, 127)`. The MAC uses signed INT8
operands and an integer accumulator. Requantization to FP32 uses
`R(R(t15(S) × R(acc)) + t15(B))`. [Arithmetic](../FORMAT.md#4d-convolutional-graphs)

| Path | Accuracy | Evidence |
| --- | --- | --- |
| Published dxcc silicon comparisons | Bit-exact on the recorded cases | The single-rounding FP24 model matched all recorded values in the documented W6 linear and convolution comparisons. The Mac tests also re-emit two linear graphs from the existing silicon fixtures and compare all 3,072 recorded FP32 values. Identical input on repeat device runs gave MD5-identical outputs. [Silicon arithmetic comparisons](../FORMAT.md#4d-convolutional-graphs) |
| Compiler probes | Model-exact | Eight graphs and 24 frames matched 58,524 FP32 values from the single-rounding Python model. A Mac-only test compares device bytes for the five silicon probes when their recordings are present. [Probe tests](../crates/dxcc-sim/tests/graphs.rs) |
| DX-COM 2.5.1 row linears | Model-exact to the documented per-graph model | The recorded comparisons use cosine and relative L2. The 50-action, 10-step SmolVLA chain reproduced the device pass count and mean error, with individual case differences. Tests exercise both shipped 64-pixel command forms with synthetic weights. [Graph tests](../crates/dxcc-sim/tests/graphs.rs) |
| Multi-layer CNN forms listed above | Model-exact on the test graphs | Comparisons with the compiler's host model cover strided convolution, INT8 intermediates, residual addition, average and max pooling, nearest ×2 upsampling, and global average followed by requantization. [Graph tests](../crates/dxcc-sim/tests/graphs.rs) |
| Serial per-graph time | Approximate | Four held-out NPU timings had 3.8% mean and 7.3% maximum absolute percent error. The host/DMA fit has separate holdout results below. |
| Other command or I/O forms | Unsupported | The executor rejects unknown command fields and layouts before treating them as supported operations. [Decoder](../crates/dxcc-sim/src/decode.rs) |

Run the model suite with `cargo test -p dxcc-sim`. Generate the probe kit with
`cargo run -p dxcc-sim --example probes -- DIR`. The manifest lists frame counts and
input filenames. Cases with `record_on_silicon` set also list expected device outputs
and appear in `recording-commands.txt`. When `tests/fixtures/simulator/` exists,
macOS CI compares those cases against `<probe>.out/y_<frame>.bin` in each board directory.

## Approximate latency

`time` reports approximate NPU time and approximate host/DMA overhead for one serial
submission and one core. It counts commands, weight and prefix DMA
bytes, fetched INT8 weight values before packing, padded MACs, and aligned host I/O.
The NPU fit uses the single-core projection and feed-forward timings, with the reported
128-row gate/up and down pair as one aggregate constraint. The host/DMA fit uses
the measured fused single-call host overhead and the median overhead of 48 serial vision
stages. The vision fit uses that stage's recorded 786 calls and total input/output bytes.
[Packed-weight measurements](../FORMAT.md#3a-packed-weights) · [Benchmark measurements](../BENCHMARKS.md)

The approximate NPU fit in microseconds is 115.885 plus 4.861 per command, 8.097 per MB
of weight and scale/bias DMA, 3.870 per million fetched weight codes, and 0.554 per
million padded MACs. The approximate host/DMA fit adds 74.168 μs per submission and
0.356 μs per decimal kB of aligned host I/O. Small graphs and other host/controller
configurations are extrapolations. Queueing, overlapping cores, thermal changes, host
preprocessing and device recovery are outside the estimate.

| Approximate holdout | Measured | Estimate | Absolute error |
| --- | ---: | ---: | ---: |
| W4 gate/up, NPU | 600 μs | 592.4 μs | 1.3% |
| W6 down, NPU | 416 μs | 446.4 μs | 7.3% |
| W4 two-plane FFN, NPU | 1,073 μs | 1,063.1 μs | 0.9% |
| INT8 two-plane FFN with split down projection, NPU | 1,204 μs | 1,273.7 μs | 5.8% |
| Separate gate/up and down, combined host/DMA | 170 μs | 187.0 μs | 10.0% |
| Vision stage, median host/DMA across 16 held-out cases | 493.43 ms | 495.16 ms | 0.87% mean, 1.98% max per case |

The vision figure is an aggregate across each stage's calls. The available traces resolve host/DMA overhead at stage granularity. The rounded benchmark differences
and the variation between the two measurement setups limit the precision of the fit.
