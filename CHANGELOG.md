# Changelog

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
