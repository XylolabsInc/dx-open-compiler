<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# CNN lowering

`dxcc cnn` lowers ONNX vision graphs into blocked INT8 intermediates (`[channel_block][pixel][64]`) in SRAM or `OUTPUT`, with FP32 exits for host consumers ([`cnn.rs`](../crates/dxcc/src/cnn.rs), [`m1a_cnn.rs`](../crates/dxcc-target/src/m1a_cnn.rs), [FORMAT.md](../FORMAT.md#4d-convolutional-graphs)). Fold inference normalization into conv weights before export; cut unsupported subgraphs to host.

| Pattern | Lowering in this checkout |
| --- | --- |
| Conv | Constant weights, equal strides, odd square kernels, symmetric half-width pad, unit dilation; dense 1x1, 3x3, depthwise 3x3 (1 out/in channel) |
| Conv and activation | ReLU / Clip(0,6) -> clamps; Sigmoid, SiLU (`x * Sigmoid(x)`), LeakyReLU, HardSwish -> fused piecewise table |
| Residual Add | Fuses with producing conv (add-before-table or table-before-add) or uses 1x1 identity conv |
| Pooling and classification | Square MaxPool/AveragePool (equal stride, symmetric pad, floor shape; AvgPool includes pad in divisor); GAP fuses after Conv for single-pixel Flatten + Gemm |
| Concat and Split | Channel-axis placement and conv weight slicing |
| Resize or Upsample | Nearest 2x spatial (`[1, 1, 2, 2]` scales), 2x2 pixel repeat with requantization |

## Scheduling and arithmetic

Convolutions split rows or channels across the two PEs, using row passes for large feature maps, output-channel tiles for large weights, and prefetches for partial 64-channel groups. `--rgb MEAN:STD` defaults to `--resident` (keeps images in PE SRAM, copies boundary rows for 3x3 consumers, overwrites dead residuals in place, streams 1x1 row passes into 3x3 consumers; `--no-resident` selects DRAM). RGB stems use `PRE_IM2COL` (64-byte padded rows, normalizer folded into weights/bias) or `--rgb-formatter` (`PRE_FORMATTER`); calibration stays normalized FP32 NCHW ([`main.rs`](../crates/dxcc/src/main.rs)).

For ResNet-50 (shape-inferred 224 x 224 export, normalized `calib.npy`; MobileNetV2 first runs [gptq_cnn.py](quantization-and-calibration.md#choosing-the-quantizer) with `--bc` on disjoint calibration data):

```sh
dxcc cnn resnet50.onnx --calib calib.npy \
  --rgb 0.485,0.456,0.406:0.229,0.224,0.225 -o resnet50.dxnn
dxcc validate resnet50.dxnn
```

Silicon arithmetic truncates scale and bias to 15 mantissa bits and rounds each product and sum once at that precision, ties to even. Input padding uses the input zero code, and AvgPool rounds halves away from zero (half-to-even left 76% of an AvgPool probe off by up to 2%).

On 28 single-command probes (4 random frames each), 99.7% to 99.9% of outputs matched within `1e-3` of range; on 26 multi-command probes before single-rounded FP24 modeling, 14 matched within `1e-3` (99.6% to 99.9% bit-equal) while 12 residual or multi-layer graphs had 0.04% to 5% of outputs off by more than `1e-3` (max `1.1e-2`, cosine above `0.99999`). Single rounding matched all 26 multi-command probes, all 200,704 output values in four residual probes, RGB stem probes from 96 x 96 to 640 x 480, and 100 images each of ResNet-50 and MobileNetV2 bit for bit on DX-M1 ([FORMAT.md](../FORMAT.md#4d-convolutional-graphs)).

## Concat, Split and host cuts

Concat reserves whole channel blocks per part (consumer zeros padding weights and folds per-part scale and zero point). Split exposes existing blocks or splits a sole-producer conv by output rows. Large nearest Resize alternates SRAM banks in row passes.

`--host-in`, `--host-out`, and `--outputs` partition a model into `g0.dxnn`, `g1.dxnn`, and `map.json`: `g0` exports one packed FP32-word buffer (carrying byte-coded images), host runs the middle ONNX ops and repacks codes shifted by 128 for `g1`. Debug with `--emulate --emu-part` and `--probe DIR`.

## YOLO11n graph 1

Graph 0 runs RGB through attention input; host runs attention; graph 1 finishes the FPN and six regression/classification heads. At `model.16/cv1` (256-channel concat of 128-channel 80x80 + resized 128-channel 40x40 -> 1x1 conv -> two 32-channel splits), `dxcc` decomposes input channels to match DX-COM ([`cnn.rs`](../crates/dxcc/src/cnn.rs), [FORMAT.md](../FORMAT.md#4d-convolutional-graphs)):

1. Compute early-input contribution + original bias into calibrated INT8 `<split_output>__dxcc_partial` (honors `--ranges-in`).
2. Resize second input, run remaining weights, add partial in real units, apply SiLU table. Evaluate accuracy separately because partial quantization adds a rounding step.

Recorded cut flags: `--host-in /model.10/m/m.0/attn/qkv/conv/Conv_output_0`, `--host-out /model.10/m/m.0/attn/Add_output_0`, `--outputs` listing the six `/model.23/cvB.I/cvB.I.2/Conv_output_0` heads (`I=0,1,2`, `B=2` reg / `3` cls), `--rgb 0,0,0:1,1,1` (unnormalized RGB divided by 255), `--no-resident`. Isolated 5-input submodel rebuild:

```sh
dxcc cnn graph1.onnx --calib calib_0.npy \
  --calib-extra calib_1.npy --calib-extra calib_2.npy \
  --calib-extra calib_3.npy --calib-extra calib_4.npy \
  --no-resident --check --packed-inputs graph1-inputs -o graph1-build
dxcc validate graph1-build/g0.dxnn
python3 tools/cnn/twin_check.py graph1-build/g0.dxnn ref.dxnn --expected-count 152
```

Result: 142 strict twins in 152 commands + 8 accepted byte-input + 2 accepted concat-part stores (up from 128 in 150 with 8 unmatched); 8-sample host cosine `>= 0.998388`, max rel RMS `0.05712`. Graph 0 matched on silicon (4 COCO images); full silicon run of final graph 1 remains open ([twin rules](command-stream.md#compare-with-dx-com-output)).
