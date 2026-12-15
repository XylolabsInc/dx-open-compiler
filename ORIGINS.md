# Origins

Where every format fact in this repository comes from, and how the code was written.

## Rules we followed

- All code and text here was written for this project. Nothing was copied, translated or paraphrased from DX-COM, DX-RT, DEEPX firmware or DEEPX documents.
- No DEEPX binary (DX-COM, libdxrt, firmware) was disassembled or decompiled. DX-COM was only run as a black box on ONNX models we generated, and only its output files were examined.
- No confidential DEEPX documents were used.
- The DX-RT sources DEEPX publishes on GitHub under its proprietary license (read for facts only) and DEEPX's GPL driver headers were read for facts (field names, layouts, limits). Their code, comments and tables are not included; the GPL headers are cited, not copied.

## Sources

### [R] Reference compiles

DX-COM 2.5.1 (PyPI wheel `dx-com` 2.5.1, version string `2.5.1-rc.1`) run on a Linux x86-64 host on 2026-12-14 with `tools/oracle/dxcom_refs.py`. Every case is an ONNX model the script generates (one 1x1 Conv, or MatMul / MatMul + Add), random weights from a fixed seed, and 8 calibration samples whose minimum and maximum are set exactly. Options: `calibration_method="minmax"`, `opt_level=0`, CPU only.

| Set | Distinct cases | Not in an earlier set | What it varies |
| --- | ---: | ---: | --- |
| square | 26 | 26 | K = N from 64 to 8192 |
| rect | 188 | 188 | K or N fixed at 64, 576, 1024, 2048, the other from 64 to 8192 |
| llm | 20 | 6 | projection shapes of 1-4 B parameter LLMs (for example 1024 x 6144, 8960 x 1536, 2048 x 11008); 14 repeat square or rect cases |
| odd | 36 | 36 | input or output widths 8, 16, 32, 48, 72, 100, 200, 600, 1000 |
| variants | 32 | 32 | bias, calibration range, MatMul form, named node, equal row magnitudes |
| calib | 58 | 58 | 64 x 64 layers with 58 different calibration ranges |
| phase2 | 116 | 104 | output widths 16 to 6000 that are not multiples of 64, inputs 12288 to 24576 channels, outputs up to 12288 with small inputs; 12 repeat odd or rect cases |

The sets hold 450 distinct cases (346 before phase2), one directory each.

`tools/oracle/vision_refs.py` (same options) compiled 109 small image graphs: 1x1 and 3x3 convolutions with stride 1 and 2 on square, non-square and odd images from 2x2 to 56x56, 3 to 256 input and 16 to 256 output channels, depthwise convolutions, the five activations ReLU, ReLU6, sigmoid, SiLU and HardSwish after a convolution, max, average and global average pooling, residual and two-branch Add, Mul, Concat and nearest Resize.

`tools/oracle/fusion_refs.py` (same options) compiled 76 small graphs of several layers: a 1x1 convolution followed by constant and tensor Add, Sub and Mul, Sigmoid, SiLU, chains of two elementwise operations, elementwise results feeding a second convolution, SwiGLU blocks up to 2048 x 7680, and linear layers over `[1, K, 1, 2]` and `[1, K, 2, 1]` inputs, some at LFM3-1.7B feed-forward sizes, with their rows combined as row 0 + row 1 / 256.

One larger graph, compiled with the same options from 96 calibration samples of real activations: the ShortConv operator of LFM3-1.7B layer 5 as an ONNX model of ours (in_proj as a 1x1 convolution, B*x, the seven conv taps as grouped 1x1 convolutions over a `[1, 12288, 1, 1]` input holding six earlier B*x rows and over B*x, C*conv, out_proj). It gave the constant operand of an elementwise command, operand slices of the INPUT region and the row layout of section 4b.

`tools/oracle/probe_rescale.py` compiled seven small graphs that put a per-token rescaling pattern between two 1x1 convolutions: an RMS division, a reciprocal, a power, an absmax division and a LayerNormalization over the channels. Only the LayerNormalization version stayed on the NPU; the others gave an NPU part and a CPU part.

Three sets of LFM3-1.7B projections over 128 token rows (`[1, K, 1, 128]` 1x1 convolutions, 96 calibration rows of real activations repeated into three 128-row samples, the same options): the four projections of each layer (K x N = 2048 x 6144 or 2048 x 3136 in, 2048 x 2048 out, 2048 x 15360 gate/up, 7680 x 2048 down), the same cut into two or three output-channel tiles, and the tiles with a uint8 input cast to FP32 before the convolution. They gave the many-pixel linear and conversion words and the `FORMATTED` input of section 4c.

Facts taken from these files: the container layout and section order, the JSON text layouts, the visualization model, every command word in FORMAT.md section 2, the weight section layout, the tiling and SRAM rules, the scale-memory limit, the quantization constants of section 5, and the elementwise, quantizer, dequantizer, activation-table and two-pixel words of section 4b. Each rule was fitted on these files and then held against all of them with `dxcc refcheck` ([T]).

Earlier black-box probes of our own on 2026-12-14 (42 small compiles diffed word by word, and compiles with the undocumented `wbit` argument) gave the first map of the command words: classes, the layer/index word, the input constants in words 16-18 and 21, the weight fetch fields and the scale/bias load. Their scripts were ours; this project re-derived each field from the larger set above.

### [S] Runs on our own DX-M1 modules

| Run | Where, when | What it showed |
| --- | --- | --- |
| S1 | DX-M1 module 1, 2026-12-14 | Hand-edited copies of one of our 2048 x 2048 compiles: swapping the PE0 and PE1 weight regions together with their source words gave identical outputs; halving the high half of the weight-length word fetched fewer bytes (time 103 to 98.6 us, outputs from stale SRAM in the unfetched channels); halving the low half changed nothing. All edited commands carried recomputed checksums and ran. |
| S2 | DX-M1 modules 1 and 2, 2026-12-14 | Our own INT8 weights written into the weight sections of our compiles (identity weights and random weights, six input frames; kept as `tests/fixtures/silicon`). The output step is `r15(r15(t15(S) * r15(acc)) + t15(B))`: bit-exact with identity weights, at most two of 256 outputs off by one unit with random weights. |
| S3 | DX-M1 module 2, 2026-12-14 | Eleven graphs compiled end to end by `dxcc` from random ONNX layers (4 frames each). Ten ran and matched the host model to within 2.6e-5 of the output range once the input conversion model truncates inputs to 15 mantissa bits and rounds the product and sum to 15 bits (fitted on these 40 frames; plain FP32 conversion left 1-unit differences on inputs near .5 boundaries). The same model reproduces all six measured input frames of S2, including the .5-boundary frame that plain FP32 rounding misses in 130 places. The eleventh graph (64 outputs) was refused by the runtime's tensor check (output alignment 16). |
| S4 | DX-M1 module 1, 2026-12-14 | dx-open-runtime's Rust build (branch `rust-runtime`, c24601c): the 64-output graph runs and matches the host model to within 1.9e-5; one 1024 x 1024 graph written with four identity profiles gives identical outputs under all four. DX-RT 3.5.1 `parse_model` reads all four. |
| S5 | DX-M1 module 1, 2026-12-14 | DX-RT 3.5.1 `run_model` with its service daemon started for the run and stopped after it: the DX-COM-string variant and our default profile (`compile_version` 2.5.1, own names elsewhere) both run. `compile_version` "dx-open-compiler 0.1.0" fails the version parse (`stoi`), and "0.1.0" is refused as older than 1.18.1. |
| S6 | DX-M1 module 1, 2026-12-14 | FFN down projections of Qwen3-0.6B (layers 2 and 14) and LFM3-1.7B (layer 1) on WikiText activations, 256 tokens each, compiled by `dxcc` under three treatments of the intermediate (`tools/experiments/ffn_rescale.py`). Per-row cosine against FP32, device and host model equal to six digits (99.4-99.9% of outputs bit-equal): static range -0.016 / 0.957 / 0.973; per-token RMS normalization 0.991 / 0.993 / 0.997; per-token absmax on the host 0.995 / 0.998 / 0.999. |
| S7 | DX-M1 module 1, 2026-12-14 | Nineteen single convolutions compiled by `dxcc` from vision references (1x1, 3x3 and 3x3 depthwise, stride 1 and 2, 5x7 to 56x56 images, 16 to 256 input and 16 to 256 output channels, row split, one PE and narrow outputs), 4 random frames each: device and host model agree within 1.4e-5 of the output range, 98.8% to 100% of outputs bit-equal, when the host model pads with the input's zero point (padding with INT8 zero leaves up to 1e-2 differences); cosine against FP32 0.99995 or better. |

| S8 | DX-M1 module 3 (driver 3.1.0), 2026-12-14 | Two-plane feed-forward graphs for LFM3-1.7B built by `dxcc ffn2`, 302 activation rows of layers 0, 12 and 23, then the same graph cut after each stage (`--until`). With the gate/up input planes stored back to back the gate/up outputs were wrong, while the SiLU table, multiply and quantizer commands after it computed what the host model predicts from the device's own gate/up outputs. A later input conversion with word 205 left at 0 timed out and left the NPU busy for later graphs until it was recovered. |
| S9 | DX-M1 module 1, 2026-12-14 | The same graphs with the two-pixel input interleaved every 64 channels, each passed by `dxcc validate` first: every stage graph (8 rows) and the three full graphs (302 rows each) match the host model of `tools/llm/ffn2.py` (largest difference 0.0017 at outputs up to 15; 3 of 122880 plane values differ by one unit); per-row cosine against FP32 0.999891, 0.999709 and 0.999750 for layers 0, 12 and 23. |
| S11 | DX-M1 module 1, 2026-12-14 | Two-plane graphs that split their input on the device: the stage graph up to gate/up matches the host model once the elementwise read of the FP32 input truncates to 15 bits (largest difference 0.05 at outputs near 100); layers 0, 12 and 23 over 302 rows each match it within 1e-3, and all 24 layer graphs (8 rows each) within 5e-4. Sparse inputs: one 1024 x 64 linear compiled by `dxcc` with offsets 0 and -0.5, and 16- and 64-pixel versions compiled by DX-COM (offset -0.502), each with rows of 0% to 99% zero (or near-zero) inputs and all-zero rows: device and host model agree to within 1.5e-5 everywhere, including the nonzero output of all-zero rows on the -0.502 grid. |
| S12 | DX-M1 module 1, 2026-12-15 | LFM3-1.7B with the 24 two-plane feed-forward graphs (each run on its own first) in a prototype fused mode of dx-open-runtime, against the deployed gate/up and down graphs with the same build: token-by-token traces on WikiText-2 and 8 chat prompts, and five alternating decode pairs of 128 tokens. |
| S13 | DX-M1 module 1, 2026-12-15 | ShortConv graphs of LFM3-1.7B built by `dxcc sconv`, each passed by `dxcc validate` first, one graph per run, 8 activation rows each (six earlier B*x rows from an FP32 forward pass): the layer-0 graph cut after the convolution, then the 13 full graphs. All match the host model of `tools/llm/sconv.py` within 6e-6 for the operator output and 3e-5 for B*x; per-row cosine of the output against FP32 0.99982 to 0.99996. |
| S14 | DX-M1 module 1, 2026-12-15 | The 24 LFM3-1.7B feed-forward graphs rebuilt with the down projection cut into two K slices of 3840 (`down_split`), each passed by `dxcc validate` first and run on its own (8 rows): all match the host model of `tools/llm/ffn2.py` within 5e-4. Layer 0 against its one-slice graph, three alternating pairs of 300 calls: 1.204 ms device time (1.315 ms per call) against 1.310 ms (1.422 ms). |
| S15 | DX-M1 module 1, 2026-12-15 | Whole models in prototype fused modes of dx-open-runtime, traced as in S12 and timed in five alternating rounds of 128 tokens: LFM3-1.7B with the 13 ShortConv graphs and the 24 feed-forward graphs (one-slice and two-slice down projections) against the deployed graphs; Qwen3-0.6B with 28 two-plane feed-forward graphs, each first run on its own (8 rows, within 0.0045 of the host model), against its DX-COM pack. |
| S16 | DX-M1 module 1 (driver 3.2.2), 2026-12-15 | `dxcc ffn2 --rows 128` graphs of LFM3-1.7B layer 5 (INT8 weights), each passed by `dxcc validate` first and run on its own, two frames of 128 activation rows: the graphs cut after the gate/up projections and after the product match the host model; the graph cut after the down projection gave wrong values for the second input plane while the first matched, and splitting the residual quantizer and dequantizer from 32768 into 16384 values fixed it. The full graph then matches the host model within 1.8e-4 (per-row cosine against FP32 at least 0.99954, as the host model). Device time 11.35 ms per call, against 4.80 ms for DX-COM's single-plane gate/up and down graphs over the same 128 rows (three and two output-channel tiles), which do half the multiplies. Run in chunks of 512 FFN channels (OUTPUT region 5.0 MB instead of 29 MB), the block gives byte-identical outputs in 10.77 ms. |
| S10 | DX-M1 module 3 (driver 3.1.0), 2026-12-14 | After S9, timing only (every graph passed `dxcc validate`): the layer-0 two-plane graph against the deployed LFM3-1.7B gate/up and down graphs, five alternating pairs of 300 calls: 1.396 ms per call (1.317 ms device time) against 0.866 + 0.573 ms (0.773 + 0.493 ms). |

Device runs used the open runtime (github.com/XylolabsInc/dx-open-runtime) and the stock firmware; no firmware or driver was modified for them.

### [P] DEEPX sources on GitHub

`dx_rt` is published under DEEPX's proprietary license and was read for facts only; the driver repository is GPL-2.0.

| Repository | Commit | Files | Facts used |
| --- | --- | --- | --- |
| github.com/DEEPX-AI/dx_rt | 9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a | `lib/include/dxrt/parsers/v9_model_parser.h`, `lib/parsers/v9_model_parser.cpp`, `lib/parsers/parser_common_util.cpp`, `lib/model.cpp`, `lib/include/dxrt/model.h`, `lib/inference_engine.cpp` | prelude fields (signature, u32 version, u64 header length, CRC, flags = 0, 8 reserved zero bytes, 32-byte prelude, 16 MiB header limit, version 9 only); section kinds under `compiled_data` (`rmap`, `weight`, `rmap_info`, optional `bitmatch` and `ppu`); `compile_version` in `compile_config`, read as three dot-separated integers; DX-RT refuses a file whose `compile_version` is below 1.18.1; `rmap_info` keys and memory-region names |
| github.com/DEEPX-AI/dx_rt_npu_linux_driver (GPL-2.0) | 815a0383a823e92592a2c0e5016d954ac59f5627 | `modules/include/npu_reg_debug_DX_V3.h` | two processing elements (PE0, PE1 busy bits), an interrupt for a command-checksum error |

### Our reference implementations

The per-group quantizer in `dxcc-quant::plus` is a reimplementation of our own earlier Python quantizer (MIT, same authors). `tests/fixtures/quant` holds that implementation's outputs on seeded random data; the Rust port reproduces its alpha and clip choices, INT8 rows, row steps and prefix scales bit for bit, and its bias corrections to within one FP24 unit of the largest bias (the remaining difference is the summation order of FP32 matrix products).

The ONNX rewrites in `dxcc-ir::rewrite` reimplement our own earlier Python rewrite pass (MIT, same authors). `tests/fixtures/rewrite` holds its input and output graphs and outputs for five cases; the Rust passes apply the same rewrites, produce the same graphs up to value names, and compute the same outputs under tract to within 1e-5 of the output range. Which patterns DEEPX's compiler (2.5.1) places on the CPU, and the 4079-channel LayerNormalization limit, come from that implementation's compiles with DX-COM.

### Other public sources

- ONNX schema `onnx/onnx.proto` (ONNX project, Apache-2.0): message field numbers for the prost structs in `dxcc-onnx`.
- GPTQ: E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers", arXiv:2210.17323 (2022). The implementation in `dxcc-quant` is our own.
- DEEPX's public DX-COM documentation on developer.deepx.ai and PyPI: the `dx_com.compile` arguments used by the oracle script.

## Names

PE0 and PE1 follow the driver header. Every other field name (for example `pe0_wdma_src`, `sb_seg`) is ours.
