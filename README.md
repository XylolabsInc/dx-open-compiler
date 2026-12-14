# dx-open-compiler

dx-open-compiler turns ONNX models into DXNN v9 files for DEEPX NPUs, with its own INT8 quantizer and no DEEPX software in the build. The compiler runs on the host; the files it writes run on the DX-M1 (target `M1A`) with [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).

## What works

- DXNN v9 container: read, write and edit sections; the header CRC and payload offsets are recomputed on write. Reading and writing returns the same bytes for all 450 reference files in our set and for 413 other files we compiled (vision models with CPU parts, LLM projection packs).
- Command streams: decode and encode the 240-word NPU commands, including the XOR checksum, with named fields for the words we understand (`dxcc inspect --commands`).
- Linear layers: a 1x1 convolution, MatMul or Gemm with constant weights (an optional constant bias, `Mul` or `Add` after it is folded in) compiles to one NPU graph. The reference set covers input widths from 8 to 24576 and output widths from 8 to 12288, including widths that are not a multiple of 64. 449 of its 450 layers give files byte-identical to DEEPX's compiler when both start from the same INT8 tensors. The remaining one, a MatMul whose input spreads over several tiles, is compiled with our own lowering (the NCHW command form), so it is not byte-compared.
- Quantizer: per-output-channel symmetric INT8 weights (min-max, MSE clip search, GPTQ with activation ordering and damping) and per-tensor activation ranges (min-max or percentile). With min-max it reproduces the reference input constants, weights and scales; 96% of bias values agree and the rest differ by a few units in the last place. `dxcc_quant::plus` adds a per-group quantizer for projections that share one input: smoothing and activation clip searched on the INT8 output error, then GPTQ on MSE row steps with a bias correction (`dxcc compile --plus`; the host then scales inputs per channel and per token).
- Convolutions (first step toward vision models): one 1x1 or 3x3 convolution, or one 3x3 depthwise convolution (padding k / 2, stride 1 or 2), over an NCHW image with 16 to 256 input channels and 16, 32, 48, 64, 128 or 256 outputs (depthwise: 64 channels or more), when the output rows split evenly between the two processing elements, or, with 64 outputs and a 3x3 kernel, when one processing element takes them all; the layer must fit one pass. 74 of the 78 such reference compiles give byte-identical files when we start from the same INT8 tensors; the other four have C = H = W, where DEEPX's compiler omits the input transpose flag and we keep it. From ONNX and calibration data with our quantizer the INT8 weights and scales are identical; 19 files are byte-identical and the others differ in a few bias values by one unit in the last place, as for linear layers. Nineteen ran on a DX-M1 and matched the host model within 1.4e-5 of the output range (98.8% to 100% of outputs bit for bit), cosine 0.99995 or better against the float model; the device pads with the input's zero point.
- ONNX import keeps every node, with constants and static shapes. `dxcc rewrite` applies five rewrites that let DEEPX's compiler keep more of a model on the NPU: `Pow(x, 2)` to `Mul(x, x)`, division by a constant to a product, `Exp / ReduceSum(Exp)` to `Softmax`, RMS normalization to LayerNormalization over `[x, -x]` (up to 2039 channels), and RoPE's `rotate_half` to a 1x1 convolution with a signed permutation. Each one is exact in real arithmetic and reproduces our reference implementation's graphs and outputs.
- Graphs of several layers (experimental, built by hand rather than from ONNX): elementwise commands (scale, add, multiply, activation tables), quantizers from FP32 intermediates, a dequantizer, and linear layers over two pixels that share their weights; their words match DEEPX's compiler on our reference compiles (the two-pixel linear layers word for word on 80 commands). `dxcc ffn2` uses them to build a gated feed-forward block (`W2 (SiLU(W1 x) * W3 x)`) as one graph with two-plane INT8 inputs to both linear layers (`tools/llm/ffn2.py` quantizes and emulates it). On LFM3-1.7B activations its host model gives per-row cosine 0.99971 to 0.99989 against FP32, against 0.99914 to 0.99946 for two graphs with a host rescale; the device check is in progress. `dxcc validate` checks a command stream before it runs (see FORMAT.md 4b).
- On a DX-M1, ten graphs compiled end to end by `dxcc` (64 to 8192 input channels, 128 to 6144 outputs, bias, MatMul form, min-max, MSE and GPTQ weights) ran with dx-open-runtime and matched the host model of the device arithmetic (`dxcc sim`) to within 2.6e-5 of the output range, 80% to 98% of outputs bit for bit. Against the float model the cosine similarity is 0.99994 or better.

Layers with 64 or fewer outputs, including widths that are not multiples of 64, compile; their files carry an output alignment of 16, as DEEPX's compiler writes. dx-open-runtime's Rust build (branch `rust-runtime`) runs them; its earlier C++ build refused that alignment. Not yet: convolutions with odd output rows and more than 64 outputs or a 1x1 kernel, other output widths below 64, 3-channel inputs or several passes, depthwise convolutions under 64 channels, activations, pooling, elementwise ops from ONNX, and graphs of several layers from ONNX. The roadmap is at the end.

## Install

Rust 1.98 or newer:

```sh
cargo build --release
./target/release/dxcc --help
```

## Compile a model

```sh
dxcc compile model.onnx --calib calib.npy -o model.dxnn --weights gptq
```

`calib.npy` holds float32 calibration inputs with samples on the first axis. With `--plus rtn|search|gptq|plus --scales host.json` the per-group quantizer replaces `--weights` and `--act`: the host multiplies each input by `in_scale` from `host.json`, divides each token by its largest magnitude, and multiplies the outputs by that magnitude before adding `bias`. `--weights` is `minmax`, `mse`, `gptq` or `gptq-mse`; `--act` is `minmax` or a percentile such as `p99.99`. By default the metadata names this compiler; `--compat-dxcom-strings` (or `--profile dxcom`) writes the values DEEPX's compiler writes instead. Both load in dx-open-runtime and both run under DX-RT 3.5.1. DX-RT requires `compile_version` to be a dotted version of at least 1.18.1 (a name there fails its parse, and 0.1.0 is refused), so our profile writes the DX-COM output level it reproduces (2.5.1) there and its own name and version elsewhere.

Other commands:

| Command | Does |
| --- | --- |
| `dxcc rewrite model.onnx -o out.onnx [--only rmsnorm,softmax]` | apply the ONNX rewrites (`pow2`, `div-const`, `softmax`, `rmsnorm`, `rotate-half`) |
| `dxcc inspect FILE [--commands]` | sections, commands and their named fields |
| `dxcc roundtrip FILE...` | read and rewrite each file, compare bytes |
| `dxcc reemit FILE` | rebuild a linear-layer file from its own tensors, compare bytes |
| `dxcc sim FILE --input x.npy -o y.npy` | run a linear-layer file on the host with the device's INT8 arithmetic |
| `dxcc check model.onnx FILE --input x.npy [--device y.npy]` | compare with the float ONNX model (run with tract) and with device outputs |
| `dxcc diff A B` | word-level difference of two command streams |
| `dxcc testgen --k K --n N -o DIR` | write a random one-layer model, calibration set and input frames |
| `dxcc refcheck DIR` | compare with a directory of reference compiles |
| `dxcc validate FILE...` | static checks of the command streams before a device run |
| `dxcc ffn2 DIR -o FILE [--until STAGE]` | two-plane INT8 feed-forward graph from quantized tensors (`tools/llm/ffn2.py prep`) |

## Run on a DX-M1

```sh
dx_open_rt --model model.dxnn --inputs inputs/ --outputs outputs/ --frames 4
```

`inputs/x_0.bin` holds the raw float32 input of frame 0 for an input named `x`. `tools/silicon/run_on_device.sh` wraps this with a device lock and an optional site gate.

## Comparing with DEEPX's compiler

`tools/oracle/dxcom_refs.py` builds reference files with DEEPX's DX-COM from small ONNX models it generates. DX-COM is not part of this project and none of the crates call it; it is only used to create reference data, under DEEPX's own license.

```sh
python tools/oracle/dxcom_refs.py refs/ --jobs 4
dxcc refcheck refs/
DX_REF_DIR=refs cargo test -p dxcc --release
```

## Crates

| Crate | Role |
| --- | --- |
| `dxcc-container` | DXNN v9 container and its JSON text layouts |
| `dxcc-command` | command codec and named fields |
| `dxcc-ir` | graph IR, shape inference, rewrite and lowering passes |
| `dxcc-quant` | NPU number formats, weight quantizers, activation calibrators |
| `dxcc-target` | target trait and the `M1A` target (tiling, commands, weight layout) |
| `dxcc-onnx` | ONNX reader and writer (prost messages for the ONNX subset used) |
| `dxcc-calib` | float inference with tract to capture activations |
| `dxcc-emit` | quantize, lower, write the file; command-template cache |
| `dxcc` | the `dxcc` command line |

New chips go behind the `Target` trait in `dxcc-target`; the container, IR, quantizers and metadata writers do not depend on a chip.

## How the format was learned

From the outputs of DX-COM on ONNX models we wrote ourselves, from runs on our own DX-M1 modules, from the DX-RT sources DEEPX publishes on GitHub under its proprietary license (read for facts only) and DEEPX's GPL driver headers, and from DEEPX's public documentation. FORMAT.md lists each field with its evidence and ORIGINS.md the sources. No DEEPX binary was disassembled and no DEEPX code is included.

## LLM packs

`tools/llm/qwen3_plus.py` builds a complete Qwen3 pack for dx-open-runtime with `dxcc compile --plus` and no other compiler: every projection group (QKV, O, gate and up, down) and the LM head as 8192-row shards, each compiled from an ONNX model and calibration inputs captured with every earlier group already running in the device arithmetic, plus the runtime's host files. Qwen3-0.6B on a DX-M1 (dx-open-runtime, Rust build), logits traced token by token against the FP32 model on WikiText-2 (8 x 512 tokens) and 8 chat prompts with 16 generated tokens each:

| Pack | WikiText-2 KL | top-1 | Chat KL | top-1 |
|---|---|---|---|---|
| dxcc, per-group quantizer, WikiText calibration | 0.0146 | 93.4% | 0.0438 | 89.7% |
| DEEPX's compiler (Xylolabs/Qwen3-0.6B-DX-M1) | 0.0446 | 88.4% | 0.0314 | 92.9% |
| llama.cpp Q4_K_M weights, FP32 activations | 0.117 | 83.3% | 0.266 | 83.3% |

The two DX-M1 packs decode at the same speed (28.0 and 28.2 ms per token over five alternating pairs of 128 tokens); their command streams are the same and only weights and scales differ. The DEEPX-compiled pack does better on the chat prompts, which match its calibration data. `tools/llm/lfm3_plus.py` builds the graphs and scales for LFM3-1.7B against the host files of an existing pack. LFM3-1.7B on a DX-M1, same traces:

| Pack | WikiText-2 KL | top-1 | Chat KL | top-1 |
|---|---|---|---|---|
| dxcc, per-group quantizer, WikiText calibration | 0.0268 | 91.0% | 0.0655 | 84.8% |
| DEEPX's compiler (Xylolabs/LFM3-1.7B-DX-M1, chat calibration) | 0.0480 | 88.6% | 0.0236 | 92.1% |

Both decode at 56.7 ms per token over five alternating pairs.

## Chained linears

A graph that keeps an FFN's intermediate on the NPU gives it one static INT8 range. On a DX-M1, with real activations, that costs a lot next to two graphs with a per-token rescale on the host (per-row cosine of the down projection against FP32):

| Layer | One static range | Per-token RMS normalization | Per-token absmax on the host |
|---|---|---|---|
| Qwen3-0.6B layer 2 | -0.016 | 0.991 | 0.995 |
| Qwen3-0.6B layer 14 | 0.957 | 0.993 | 0.998 |
| LFM3-1.7B layer 1 | 0.973 | 0.997 | 0.999 |

LayerNormalization is the only per-token normalization DEEPX's compiler keeps on the NPU, and the RMS column assumes its scale is restored exactly; it still trails the host rescale, because a token's largest value is 12 to 60 times its RMS and the static range has to cover the worst token. The `[x, -x]` trick that turns LayerNormalization into an RMS normalization also needs twice the width, beyond the 4079 channels LayerNormalization stays on the NPU for (these FFNs are 3072 and 7680 wide). Until the hardware shows a per-token scale, chains are compiled as one graph per linear. `tools/experiments/ffn_rescale.py` reproduces the table.

## Roadmap

1. Chains of linear layers in one graph where accuracy allows (see above), with activations kept in device memory: the two-plane feed-forward graph on a device, then attention and whole layers.
2. The rest of the vision set: the convolution modes above, depthwise convolutions, fused activations, pooling, Add, Mul, Concat, Resize, then graphs of several layers (ResNet-50, MobileNetV2, YOLO11n).
3. LayerNormalization and the attention pieces LLM layers need (QK and softmax-V products).

## License

MIT, see LICENSE.
