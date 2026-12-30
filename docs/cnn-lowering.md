<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# CNN lowering

`dxcc cnn` compiles an ONNX vision model into one graph with INT8 images between the layers and FP32 outputs. Run operators that are not in this table on the host:

| Operator | Supported forms |
| --- | --- |
| Conv | constant weights, equal strides, odd square kernels, symmetric half-width padding, no dilation: 1x1, 3x3, depthwise 3x3 with one filter per channel |
| One-row Conv | dense 1x3 with strides [1,1] or [1,2], pads [0,1,0,1] and no dilation, or its equivalent centred 3x3 |
| Activation after a Conv | ReLU, Clip(0, 6), Sigmoid, SiLU (`x * Sigmoid(x)`), LeakyReLU, HardSwish, GELU (exact or tanh), and `max(GELU(x) - c, 0)` with a scalar `c >= 0`, each with a single reader |
| Residual Add | fused into the convolution before it, or into an added 1x1 identity convolution |
| Constant Add | one image and one finite FP32 initializer of the same NCHW shape in either operand order. The initializer is stored as signed INT8 |
| MaxPool, AveragePool | square kernel, equal strides, symmetric padding, floor shape; the average divides by the whole window, padding included |
| GlobalAveragePool | after a Conv, followed by Flatten and Gemm |
| Concat, Split | over channels |
| Resize, Upsample | nearest, 2x in both directions |

With `--rgb` the first layer can also be 5x5 or 7x7.

## Compile a model

Export ResNet-50 with inferred shapes at 224 x 224 and keep normalized FP32 NCHW images in `calib.npy`:

```sh
dxcc cnn resnet50.onnx --calib calib.npy \
  --rgb 0.485,0.456,0.406:0.229,0.224,0.225 -o resnet50.dxnn
dxcc validate resnet50.dxnn
```

For MobileNetV2, quantize the weights with [`gptq_cnn.py --bc`](quantization-and-calibration.md#choosing-the-quantizer) first.

| Option | Effect |
| --- | --- |
| `--rgb MEAN:STD` | the graph takes packed 8-bit RGB images and normalizes them in the first layer; calibration stays normalized NCHW. Without it, fold the normalization into the first weights before export |
| `--rgb-formatter` | input rows without padding (`PRE_FORMATTER`). By default the rows are padded to 64 bytes (`PRE_IM2COL`) |
| `--resident`, `--no-resident` | keep images in SRAM between layers, or store each one in DRAM. `--resident` is the default with `--rgb` |
| `--calib-extra FILE` | calibration data of a further input, in model order; repeat it per input |
| `--output-name-encoded NAME` | keep the ONNX input and output names and set the encoded output name of an uncut single-input graph |
| `--check`, `--emulate`, `--probe DIR` | [host checks](validation.md) |

## One-row convolutional front ends

Keep time in the last dimension of the NCHW tensor. A dense 1x3 filter is placed
in the centre row of a 3x3 filter. When a whole row or its weights do not fit,
the compiler tiles the output channels and time. It reloads the input overlap
for each time tile, pads at the image edges and keeps the filters for the next
time tile. The same schedule supports a full-shape positional Add via a 1x1
identity convolution. All tiles write into one output tensor.

Single-input graphs with a one-row 3x3 or 1x3 convolution keep the logical
ONNX tensor names. Other graphs keep the default `x` and `y` names unless
`--output-name-encoded` is supplied. For example, to replace a graph whose
encoded output is `%18`, export the original logical names in ONNX and run

```sh
dxcc cnn front.onnx --calib mel.npy --output-name-encoded '%18' -o front.dxnn
dxcc validate front.dxnn
dxcc roundtrip front.dxnn
```

## Run part of the model on the host

`--host-in`, `--host-out` and `--outputs` cut the model into `g0.dxnn`, `g1.dxnn` and `map.json`. `g0` returns one buffer of FP32 words that holds all exported images. The host runs the operators in between and passes the codes, shifted by 128, to `g1`. `--emu-part` selects the graph for `--emulate` and `--probe`.

### YOLO11n

Graph 0 runs from the RGB image to the input of the attention block, the host runs the attention, and graph 1 the rest up to the six output heads. Flags:

- `--host-in /model.10/m/m.0/attn/qkv/conv/Conv_output_0`
- `--host-out /model.10/m/m.0/attn/Add_output_0`
- `--outputs` with the six `/model.23/cvB.I/cvB.I.2/Conv_output_0` (`I` = 0, 1, 2; `B` = 2 for boxes, 3 for classes)
- `--rgb 0,0,0:1,1,1` (RGB divided by 255) and `--no-resident`

To build graph 1 alone from a submodel with five inputs:

```sh
dxcc cnn graph1.onnx --calib calib_0.npy \
  --calib-extra calib_1.npy --calib-extra calib_2.npy \
  --calib-extra calib_3.npy --calib-extra calib_4.npy \
  --no-resident --check --packed-inputs graph1-inputs -o graph1-build
dxcc validate graph1-build/g0.dxnn
```

At `model.16/cv1`, a 1x1 convolution after Concat and Resize, `dxcc` computes the share of the first input early, stores it as INT8 `<split_output>__dxcc_partial` and adds it after the resize. The extra rounding step can change the accuracy; `--ranges-in` can set the range of this value. [Results](results.md) has the mAP.

## Time-major sequences

`dxcc sequence block.onnx --calib samples.npy -o block.dxnn` accepts a single
FP32 input and output with static shape `[1,T,C]` and channel counts divisible
by 64. Calibration takes `[N,T,C]` in that same order. The file keeps the ONNX
names and time-major rows. Use `dxcc-sim run block.dxnn x.f32 y.f32` to execute
the emitted commands.

For unmasked self-attention the graph contains three constant MatMuls from
one input, optional channel biases, explicit head reshapes and permutations,
`Softmax((Q @ Kᵀ) * 0.125, axis=-1) @ V`, a head merge and a fourth projection.
The encoded output name is `%513`. The two supported row widths are 189 and
1500, with 1 to 64 heads of 64 channels. The two dynamic products use both
PEs and share one matrix. Each head reuses the same scratch. The reductions
exclude the final padded lanes and the padded value rows are zero.

Calibration measures Q, K, centered V and probabilities separately per head.
The projection of the mean V goes into the output bias so that rounding a
small probability to zero does not drop its share of that constant. The
context uses one symmetric range with 25% headroom before the last projection.
The command simulator covers this path. Device execution remains unverified.

The same command also accepts a single constant MatMul (encoded output
`%9`) or two projections with exact ONNX Gelu between them (`%31`).
Channel biases can follow the MatMuls. The MLP uses a calibrated 16-segment
activation table and keeps the hidden sequence in INT8. For grouped cross
attention, concatenate the K and V matrices for each layer along the output
axis in layer order before export. A `[1280,10240]` matrix produces rows
`[K0,V0,K1,V1,K2,V2,K3,V3]` for four layers. Omit biases applied by the host.
Host input transforms and output scaling belong in the exported weights.
