<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DX-M1 simulator

`dxcc-sim` executes one M1A 4K NPU graph from a DXNN v9 file on the host ([FORMAT.md](../FORMAT.md)). It decodes the `rmap` command stream, walks load, compute, and store operations, and reads weights at their command-specified offsets. Its FP32 interface uses the tensor's logical shape while applying encoded transposes, alignment, and blocked INT8 layouts internally.

```sh
cargo build -p dxcc-sim
dxcc-sim run graph.dxnn x.bin y.bin --frames 1
dxcc-sim check graph.dxnn --golden graph.out
dxcc-sim coverage graph.dxnn
dxcc-sim time graph.dxnn
```

Put the binary on `PATH` or prefix each subcommand with `cargo run -p dxcc-sim --`. Each binary frame holds contiguous little-endian FP32 values without alignment padding in logical shape order (including NCHW for rank-4 graphs, batch 1). A row graph of shape `[1, K, 1, S]` processes all `S` rows per frame, and `--frames N` runs `N` consecutive frames with fresh state. Rust callers use `Graph::from_bytes`, `Graph::read`, `Graph::run`, and `Graph::run_bytes`.

`check` looks for `<output-name>_0.bin` and consecutive outputs in the golden directory, reads matching `<input-name>_<frame>.bin` inputs from that directory or from `graph.inputs/` alongside `graph.dxnn`, and reports the frame and index of the first FP32 bit mismatch.

## Coverage

Word offsets and command indices are zero-based. `coverage` prints command counts, the word offsets read or enforced per command form, and fetched tile widths. Every command checks the stream index, XOR at word 237, and zero reserved words 238 and 239; unknown command forms, unexpected nonzero words, unsupported descriptors, and invalid memory or tensor layouts fail with the offending index or field.

| Command | Supported forms and fields |
| --- | --- |
| `0x820` FP32 to INT8 | Clamp and affine constants (14 to 21), conversion dimensions (83 to 119), FP32 `INPUT` or `OUTPUT` loads (134 to 138), blocked INT8 results, and elementwise quantizers (op word 13, second operand 126 to 129, table 24 to 70). |
| `0x2008` INT8 MAC (FP32 output) | INT8 weights (130 to 133, 215 to 218), 2-, 4-, 6-, and 8-bit full groups, 8-bit partial output groups, and shared or repeated weight tiles. Covers row linears, 1x1 and 3x3 dense conv, 3x3 depthwise conv, and INT8 dequantization (words 17 to 18). In `dxcc-sim`, the dot product accumulates signed INT8 products in `i64` and stores FP32 results; hardware accumulator width is unresolved. |
| `0x808` INT8 compute | Conv requantization, clamps, 16-segment activations, and residual add before or after activation. Uses conv dimensions, padding, and stride (94 to 101), separate PE1 scale loads (150 to 155), and residual operand/scale (21, 120, 126 to 129, plus PE1 mirrors). |
| `0x808` image ops | Max and Q24 average pooling, global average fused into INT8 conv, one-pixel INT8 requantization, and nearest 2x upsampling (pooling fields 10 to 12, image dimensions 94 to 101). |
| `0x2020` FP32 elementwise | Scale, add, multiply, activation table, and compact copy, including per-channel FP32 weight constants and direct FP32 `INPUT` reads. |
| `0x0` prefetch | Weight, input, and contiguous or two-segment scale/bias loads (144 to 155); tile reuse and partial-group prefetches share SRAM bank addresses with consumers. |
| `0x800` / `0x2000` stores | INT8 and FP32 stores (segmented and embedded, 139 to 143 and 224 to 228) on PE0 and PE1, including previous-tile stores in double-buffered streams. |

Supported containers have one compiled NPU graph and one `ALIGNED` `FLOAT32` input and output. For DX-COM 2.5.1 row linears, `dtype` and `dtype_encoded` are both `FLOAT32` with null `scale` and `bias`; INT8 conversion runs inside command 0 using `INV` and `OFF` in words 17 and 18. Stored width can exceed logical `K` to align full 64-output groups (for example, `K=720` stored as 768, `K=1440` as 1472, `K=32` as 32), and outputs keep the declared shape including any padded channels. DX-COM retains 15 mantissa bits: on the zero-exact range `[-128/127, 1]`, readback constants are approximately `126.998047` and `-0.001938`, and bias-free reference compiles satisfy `B = -S * OFF * sum(q_w)` within ~`3e-7`.

The emitter, `dxcc validate`, and `dxcc-sim` reject an unbatched PE0-only dense 1x1 row linear with strided FP32 output, stored `K < 64`, and more than one pixel, because a `K=32`, 64-pixel probe in that form timed out on DX-M1 ([`m1a_check.rs`](../crates/dxcc-target/src/m1a_check.rs)). DX-COM's working 64-pixel `K=32` form batches pixels and splits output channels across both PEs.

Unsupported forms: `FORMATTED` and raw INT8 graph inputs, multi-I/O and CPU subgraphs, bundles and host DAG execution, RGB preprocessing, DX-COM fused FFNs and ShortConv, SRAM copy and resident-image offsets, and wide or split prefetches with nonzero scale-memory destination offset. Fused FFN and ShortConv support covers the FP32-input graph builder only ([FORMAT.md section 6](../FORMAT.md#6-not-yet-understood)).

### Functional command order (emulator assumption)

For each decoded command step ([`execute.rs`](../crates/dxcc-sim/src/execute.rs)), `dxcc-sim` executes sub-operations in a fixed functional order:

1. Store older results (`step.stores`).
2. Load input or output operands (`step.loads`).
3. Fetch weights (`step.fetches`) and load scale/bias prefixes (`step.prefixes`).
4. Run compute (`step.compute`): for two-PE image and dot-product commands, both PE slots read their operands before either slot writes its result back to SRAM.

This step order is an emulator assumption chosen to match observed command dependencies and double-buffered streams, not a measured cycle-level hardware schedule.

## Accuracy

With `t15` truncating FP32 to 15 mantissa bits and `R` rounding once to 15 bits (ties to even), input quantization computes `clamp(round_half_even(R(R(t15(x) * INV) + OFF)), -128, 127)`, the MAC computes an integer dot product in `i64` accumulators (hardware accumulator width is unresolved), and FP32 requantization computes `R(R(t15(S) * R(acc)) + t15(B))` ([FORMAT.md section 4d](../FORMAT.md#4d-convolutional-graphs)).

| Path | Accuracy | Evidence |
| --- | --- | --- |
| Published `dxcc` silicon comparisons | Bit-exact on recorded cases | Single-rounding FP24 matched every recorded value in the W6 linear and conv comparisons ([FORMAT.md](../FORMAT.md#4d-convolutional-graphs)); Mac fixture tests also re-emit two linear graphs and match all 3,072 recorded FP32 values (repeat device runs gave MD5-identical outputs). |
| Compiler probes | Model-exact | Eight graphs (24 frames) matched 58,524 FP32 values from the single-rounding Python model, plus Mac device-byte checks on five silicon probes when recordings are present ([`graphs.rs`](../crates/dxcc-sim/tests/graphs.rs)). |
| DX-COM 2.5.1 row linears | Model-exact to per-graph model | Recorded comparisons use cosine and relative L2; the 50-action, 10-step SmolVLA chain reproduced the device pass count and mean error with per-case differences. Tests cover both shipped 64-pixel forms on synthetic weights ([`graphs.rs`](../crates/dxcc-sim/tests/graphs.rs)). |
| Multi-layer CNN forms | Model-exact on test graphs | Matches the compiler host model across strided conv, INT8 intermediates, residual add, avg/max pool, nearest 2x upsample, and fused GAP + requantization ([`graphs.rs`](../crates/dxcc-sim/tests/graphs.rs)). |
| Serial per-graph time | Approximate | Four held-out NPU timings had 3.8% mean and 7.3% max absolute error; host/DMA holdouts are below. |
| Other command or I/O forms | Unsupported | [`decode.rs`](../crates/dxcc-sim/src/decode.rs) rejects unknown command fields and layouts rather than silently approximating them. |

Run the suite with `cargo test -p dxcc-sim`, or generate the probe kit with `cargo run -p dxcc-sim --example probes -- DIR`. Cases marked `record_on_silicon` list expected outputs and appear in `recording-commands.txt`; when `tests/fixtures/simulator/` is present, macOS CI compares them against `<probe>.out/y_<frame>.bin`.

## Approximate latency

`time` estimates single-core serial NPU time and host/DMA overhead from command counts, weight and prefix DMA bytes, fetched pre-packing INT8 weight counts, padded MACs, and aligned host I/O ([packed timings](../FORMAT.md#3a-packed-weights), [BENCHMARKS.md](../BENCHMARKS.md)). Although [`Graph::work`](../crates/dxcc-sim/src/latency.rs) also computes `device_tensor_bytes`, the regression fit does not use it. The NPU fit uses the single-core projection and FFN timings (with the 128-row gate/up and down pair as one aggregate constraint); the host/DMA fit uses single-call fused overhead and the median overhead of 48 serial vision stages (786 calls and total I/O bytes).

- NPU (µs): `115.885 + 4.861 * commands + 8.097 * weight_and_prefix_MB + 3.870 * M_fetched_weights + 0.554 * M_padded_MACs`
- Host/DMA (µs): `74.168` per submission `+ 0.356` per decimal kB of aligned host I/O

This regression gives no pipeline model, per-unit cycle schedule, or stall counters. Small graphs and other host/controller setups are extrapolations; queueing, multi-core overlap, thermal throttling, host preprocessing, and device recovery are outside the model. Note also that since DX-M1 firmware `2.5.0`, reported `inf_time` includes PPCPU execution time (per `dx_fw` release notes).

| Approximate holdout | Measured | Estimate | Absolute error |
| --- | ---: | ---: | ---: |
| W4 gate/up, NPU | 600 µs | 592.4 µs | 1.3% |
| W6 down, NPU | 416 µs | 446.4 µs | 7.3% |
| W4 two-plane FFN, NPU | 1,073 µs | 1,063.1 µs | 0.9% |
| INT8 two-plane FFN with split down projection, NPU | 1,204 µs | 1,273.7 µs | 5.8% |
| Separate gate/up and down, combined host/DMA | 170 µs | 187.0 µs | 10.0% |
| Vision stage, median host/DMA across 16 held-out cases | 493.43 ms | 495.16 ms | 0.87% mean, 1.98% max per case |

The vision figure is a stage aggregate because available traces resolve host/DMA overhead at stage granularity; rounding in benchmark tables and variation between setups bound fit precision.
