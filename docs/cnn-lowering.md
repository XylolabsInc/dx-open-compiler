# CNN lowering

`dxcc cnn` builds a graph of typed images and operations, collects activation ranges and sends the result to the M1A CNN planner. The front end uses ONNX shapes and float activations. The planner uses blocked INT8 intermediates with layout `[channel_block][pixel][64]`, either in SRAM or placed in the `OUTPUT` region. Graph exits that the host consumes can be FP32. See [front-end image lowering](../crates/dxcc/src/cnn.rs) and [the image planner](../crates/dxcc-target/src/m1a_cnn.rs).

| Pattern | Lowering in this checkout |
| --- | --- |
| Conv | Constant weights, equal strides, odd square kernels, symmetric padding of half the kernel width and unit dilation. The exercised paths include dense 1×1 and 3×3 and depthwise 3×3. Depthwise requires one output per input channel. The target rejects unsupported kernel and shape combinations. |
| Conv and activation | ReLU and Clip to the ReLU6 interval become clamps. Sigmoid, SiLU, LeakyReLU and HardSwish use a piecewise table when fused. SiLU is recognized as `x * Sigmoid(x)`. |
| Residual Add | Fuses with a producing convolution when the dependency and shape permit. An Add of supported same-shaped images can also use a 1×1 identity convolution. The planner has distinct add-before-table and table-before-add forms. |
| Pooling and classification | Square MaxPool and AveragePool with equal strides and symmetric padding use the floor output shape. Padded average pooling must include the padding in the divisor. GlobalAveragePool can fuse after a Conv and requantize for a single-pixel Gemm. Flatten is supported at that single pixel. |
| Concat and Split | Channel-axis placement and convolution weight slicing. |
| Resize or Upsample | Nearest spatial doubling with constant NCHW scales `[1, 1, 2, 2]`. The emitted form repeats each input pixel over a 2×2 region and requantizes as needed. Compare float outputs when changing ONNX coordinate or nearest rounding modes. |

These limits come from `layers` in [cnn.rs](../crates/dxcc/src/cnn.rs), the target's shape checks and the [CNN format probes](../FORMAT.md#4d-convolutional-graphs). Export a graph with inference-time normalization already folded into convolution weights. For an unsupported subgraph, define the host cut explicitly and use suitable float host execution for that part.

## Scheduling and arithmetic

The convolution planner splits rows or channels across the two PEs. Large feature maps run in row passes that reuse weights. Large weight sets can use output-channel tiles that reuse the input. The planner can prefetch whole groups and handle a partial group separately. On the RGB path, `--resident` is the default. When the producer and consumer fit, the image stays in PE SRAM between them. The scheduler can copy boundary rows for a 3×3 consumer, overwrite a dead residual in place and send row passes of a 1×1 output straight to a 3×3 consumer through a buffer. The generated graphs and silicon checks are recorded in [FORMAT.md](../FORMAT.md#4d-convolutional-graphs) and [runs S27 to S29](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

For RGB input, pass `--rgb MEAN:STD`. Calibration remains normalized FP32 NCHW. Device inputs are RGB bytes with the layout in `rmap_info`. The normalizer folds into the stem weights and bias. With `PRE_IM2COL`, the device builds patches from byte rows padded to a 64-byte boundary. The `--rgb-formatter` path uses `PRE_FORMATTER` and expands pixels into aligned channel blocks instead. Use `--no-resident` for a DRAM-backed schedule. These choices are exposed in [the CNN CLI](../crates/dxcc/src/main.rs).

For the measured ResNet-50 build, use a shape-inferred 224×224 export and a normalized calibration array `calib.npy`. To build the corresponding MobileNetV2 variant, first prepare its GPTQ-rounded ONNX with [the CNN quantization tool](quantization-and-calibration.md#choosing-the-quantizer), using `--bc` and disjoint calibration data. Pass that ONNX and its normalized calibration array to the same compiler invocation. The channel means and standard deviations below are from the recorded classifier builds.

```sh
dxcc cnn resnet50.onnx --calib calib.npy \
  --rgb 0.485,0.456,0.406:0.229,0.224,0.225 -o resnet50.dxnn
dxcc validate resnet50.dxnn
```

Compare the host CNN model with float ONNX to measure quantization loss. Compare that same host model with hardware to test whether the device executes the lowered graph as modeled. The measured convolution rule truncates the scale and bias to 15 mantissa bits and rounds each product and sum once at that precision, ties to even. Input padding uses the input zero code. Average pooling rounds halves away from zero. Earlier FP32-then-FP24 rounding could change a late INT8 code by one. Single rounding matched all 200,704 output values in the four residual probe graphs and the whole ResNet-50 and MobileNetV2 logits on 100 images each. See [the arithmetic derivation](../FORMAT.md#4d-convolutional-graphs) and [runs S22 to S25](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

## Concat, Split and host cuts

A Concat reserves whole channel blocks for each part in one image. The consumer uses zeros in its weights for padding channels and folds each part's scale and zero point into its own weights and bias. A Split can expose portions of an existing image, or split a convolution's output rows when the split is its sole consumer. A large nearest Resize uses row passes with alternating SRAM banks. These forms come from reference outputs and were exercised on silicon in [run S26](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

Use `--host-in` for values exported to host computation, `--host-out` for values supplied back by the host and `--outputs` for the final exported values. The [partitioner](../crates/dxcc/src/cnn.rs) writes `g0.dxnn`, `g1.dxnn` and `map.json` for the cut. Graph 0 exports one packed buffer described as FP32 words, which can contain byte-coded images. Use the map to decode the images and retain any bypass values. Graph 1 takes a byte buffer with the appropriate codes shifted by 128. The host executes the intervening ONNX operations and packs the exports and results at the mapped offsets. `--emulate --emu-part` dumps the selected part's outputs for comparison. For debug graphs, `--probe DIR` exposes intermediate storage and the map locates the first differing image.

## YOLO11n graph 1

In the measured cut, graph 0 runs from the RGB image to the attention input and exports the other values needed later. Attention runs on the host. Graph 1 completes the feature pyramid and the six regression and classification outputs for the host detection tail. The graph 1 probe at `model.16/cv1` has a 256-channel concatenation with two 128-channel inputs, one already at 80×80 and the other resized from 40×40. Its 1×1 convolution and channel Split produce two 32-channel images. The input-channel decomposition follows forms seen in a DX-COM output for the isolated submodel. See [the lowering implementation and tests](../crates/dxcc/src/cnn.rs) and [the format notes](../FORMAT.md#4d-convolutional-graphs).

1. For each output part, compute the early input's contribution with its portion of the weights and the original bias. Calibrate and store it as an INT8 image named `<split_output>__dxcc_partial`.
2. Resize the other input. Compute its contribution with the remaining weights, add the partial in real units, then apply the SiLU table. Bias has already been included in the partial.

The implementation computes the partial's range from float calibration values. It honors explicit `--ranges-in` overrides and preserves exported values that would make the rewrite illegal. Quantizing the partial changes the arithmetic, so evaluate the new graph on the same inputs before comparing task accuracy.

For the original export boundary, `--host-in` selects `/model.10/m/m.0/attn/qkv/conv/Conv_output_0` and `--host-out` selects `/model.10/m/m.0/attn/Add_output_0`. In `--outputs`, list the six final convolutions from `model.23` in scale order, alternating regression and classification. Their output paths follow `/model.23/cvB.I/cvB.I.2/Conv_output_0` with `I` taking `0`, `1` and `2`, and `B` taking `2` for regression and `3` for classification. Use the names in your ONNX export. For the recorded byte-input workflow, `--rgb 0,0,0:1,1,1` describes unnormalized RGB divided by 255, and `--no-resident` selects the reference comparison schedule.

Rebuild the isolated submodel with its shape-inferred ONNX and one FP32 calibration array per input, in ONNX order. The first array goes to `--calib` and the rest go to repeated `--calib-extra`. The following commands use the five-input probe layout. `ref.dxnn` is the matching black-box reference compile of that submodel.

```sh
dxcc cnn graph1.onnx --calib calib_0.npy \
  --calib-extra calib_1.npy --calib-extra calib_2.npy \
  --calib-extra calib_3.npy --calib-extra calib_4.npy \
  --no-resident --check --packed-inputs graph1-inputs -o graph1-build
dxcc validate graph1-build/g0.dxnn
python3 tools/cnn/twin_check.py graph1-build/g0.dxnn ref.dxnn --expected-count 152
```

The recorded isolated graph had 142 strict twins in 152 commands, eight accepted byte-input commands and two accepted concat-part stores. Before the decomposition it had 128 strict twins in 150 commands and eight unmatched commands. With eight samples across six outputs, the lowest host-model cosine to float was 0.998388 and the largest relative RMS error was 0.05712. This was a form check and host comparison of the final graph 1 submodel. Silicon matched the earlier graph 0 on four COCO images. Running the final graph 1 and measuring its full pipeline on silicon remain open. See [the twin rules](command-stream.md#compare-with-dx-com-output) and [run S27](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).
