# Changelog

## 0.14.0

- Add packed attention, tiled projections and frame moves for Qwen3-VL 2B
  vision on DX-M1.
- Drain intermediate wide sums in Ling attention and preserve signed zeros
  in shared scheduling.

## 0.13.0

- `dxcc sim` and `dxcc check` read linear graphs directly from DXPack and XyloQ bundles.
- `n40c check-onnx-pack` reads XyloQ ONNX bundles and prepares simulator weights once for all input frames.

## 0.12.1

Before publishing the Linux archives for x86-64 and aarch64, the release workflow now runs `n40c probe-suite` and checks that each program starts with `.N40`. Programs built with v0.12.0 still work.

## 0.12.0

Breaking for npu40: `n40c` writes programs with the magic `.N40` and no longer reads files written by earlier releases, so compile them again. Running them takes xylo-npu-runtime v0.16.0 or later. `dxcc` output is unchanged.

## 0.11.1

Two DX-M1 command forms that finished in the simulator and hung the card are no longer emitted:

- A batched (prefill) linear layer with 64 inputs, 64 outputs and 13 or more pixels in a tile now batches its pixels by 4.
- A temporal convolution that is split into several steps now drains each step with its own store and marks the command before a weight reload.

`unverified()` warns about both forms in older files, so compile those models again.

## 0.11.0

- The repository is now `xylo-npu-compiler` and holds both compilers in one Cargo workspace: `dxcc` for the DX-M1, and `n40c` for the PCIe NPU card and USB NPU stick. Everything in it is Apache-2.0.
- XyloQ 1.0: `dxcc` and `n40c` write `.xyloq` bundles.

## 0.7.0 to 0.10.0

`dxcc` had no releases with these numbers. 0.10.0 is the first release of the npu40 compiler, made before it moved into this repository, and the npu40 compiler libraries keep their own versions.

## 0.6.2

The release also has a prebuilt archive for Linux aarch64, and `install.sh --prebuilt` picks the one for your machine. The compiler itself is unchanged.

## 0.6.1

Wrong results that are fixed. In these cases 0.6.0 finished without an error and wrote a file, or a result, that was wrong:

- `dxcc pack` could move or narrow weights of a graph with a multi-segment weight fetch, and a bundle could read a weight slice from the wrong pool.
- The importer could fold a constant that does not run along the channel axis, slice outputs along the wrong axis, give two intermediate values the same name on export, or fuse a layer across a cut.
- `dxcc cnn` took the residual quantization of an image instead of its lanes and read an FP32 output image as INT8.
- A linear layer with more than 65472 outputs or with a partial group that is not whole 64-byte units lost part of its result.
- Dense convolutions whose last weight group is padded to 64 lanes set a bit outside the partial-group field, and channel splits could fetch full and partial groups in one load.
- The fused activation, multiply and quantize command of a `Pwl` activation was malformed. Legacy pixel inputs could spill into the next SRAM bank, quantizer commands could cover more channels than one command takes, and pooling could pad the wrong number of rows above a small image.
- The GPTQ tools built depthwise patches with the wrong size and merged statistics of layers that shared a node name. NaN values and empty calibration or importance could spoil the quantized weights.
- The simulator lost lanes of a dense layer with one input channel and used stale scale memory in dropped lanes.

Inputs and shapes that now end in an error instead of a panic, an overflow or a command that does not fit SRAM: malformed tensors, pooling, Split, Gemm and Concat nodes, bundle sizes and offsets, convolution and pooling buffers that do not fit, im2col widths that are not a multiple of 4, and linear shapes that are not multiples of 64. `dxcc validate` now checks stores and combined loads against their strides.

## 0.6.0

- Lower full-shape constant image Add and one-row convolution front ends, with time and channel tiling. These paths have been tested in the simulator, not on a device.
- Add `dxcc sequence` for encoder self-attention, GELU MLPs and grouped cross projections. These paths have been tested in the simulator, not on a device.
- Add `dxcc cnn --output-name-encoded` to preserve ONNX names and set an encoded output name.
- Reject malformed CNN convolutions and Adds, invalid sequence tensors and projection parameters, empty preserved names, and unencodable command or memory loads.

## 0.5.1

- Install `dxcc-sim` alongside `dxcc` from source and from the Linux x86-64 release archive.

## 0.5.0

- `dxcc compile` imports single constant-weight ONNX projections such as MatMul and 1×1 Conv. Use `--prefill-seq` for fixed-row prefill. The compiler folds supported constant weight quantization and dequantization, then calibrates and quantizes for the DX-M1.
- `dxcc linear` and `dxcc prefill-linear` rebuild device graphs from prepared integer weights, scales and input conversion parameters. In the 35-pack sweep, 4,102 of 4,106 public projection paths matched the published simulator output bit for bit.
- Full attention graphs with the KV cache still run on the host.
