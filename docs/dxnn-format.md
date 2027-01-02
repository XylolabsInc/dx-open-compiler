<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DXNN files from dxcc

[FORMAT.md](../FORMAT.md#1-container) has the byte layout, the sections and the tensor descriptions, and [FORMAT_EXT.md](../FORMAT_EXT.md) the `xylo_ext` section and `.dxpack` bundles. DEEPX's own reader is the [v9 parser of DX-RT](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/parsers/v9_model_parser.h), and the open runtime's reader is the [`dxnn`](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/dxnn/src/lib.rs) crate in `xylo-npu-runtime`.

## Header size

Both DX-RT and `xylo-npu-runtime`'s `dxnn` crate accept JSON headers up to 16 MiB (`MAX_HEADER_BYTES`). `dxnn` caps each metadata text (`"str"`) section (`graph_info`, `rmap_info`) at 4 MiB (`MAX_METADATA_BYTES`).

## Runtime parser limits (`dxnn`)

The `dxnn` crate reads DXNN version 9 and uploads command and weight blobs as they are:

- In the 32-byte little-endian preamble, offset 8 is the `u32` header byte count (at most 16 MiB), offset 12 is a `u32` that must be zero, offset 16 is the header CRC-32, bytes 20 to 31 are ignored, and offset 32 starts the UTF-8 JSON header without escaped strings, followed by the payload at `payload_offset`.
- The header must declare `version = 9`, `schema_version = 1`, `hw_config` `M1A` (`mac = 4`), and nonzero typed payload sections: `data.graph_info` (`str`), `data.compiled_data.M1A_4K.<graph>.rmap_info` (`str`), `rmap` (`bytes`, 960 bytes per command, at least one), and `weight` (`bytes`).
- The NPU graph must come last, and all graphs before it must be CPU graphs. The caller supplies the inputs of the NPU graph directly.
- `rmap_info` must list the five DRAM regions `RMAP`, `WEIGHT`, `INPUT`, `OUTPUT` and `TEMP`, each at offset 0 and `TEMP` with size 0. `OUTPUT` covers the whole activation arena; the runtime copies back only as far as the last output tensor.

## Tensor layouts (runtime)

Tensors have 1 to 8 dimensions, must not overlap, and use a power of two up to 64 as `align_unit`.

| Layout | Bytes the runtime sends or reads |
| --- | --- |
| `FLOAT32 ALIGNED` | FP32 with channels last, each row padded with zeros to `align_unit` elements; `scale` and `bias` null |
| `UINT8 PRE_IM2COL` input | Packed RGB, rows padded to `align_unit` |
| `UINT8 PRE_FORMATTER` input | Packed RGB without padding |
| `FLOAT32 FORMATTED` input (`dtype_encoded = INT8`) | INT8 codes from the caller, batch 1, channels divisible by 64, scale near 1, bias -128; element at `((channel / 64) * rows + row) * 64 + channel % 64` |

## Version strings

`--profile` selects the strings in the file:

| Field | `own` (default) | `dxcom` |
| --- | --- | --- |
| `compile_config.compile_version` | `2.5.1`, or the value of `--compile-version` | `2.5.1-rc.1` |
| `compile_config.compiler` and ONNX producer | `dx-open-compiler` and its version | none / the producer of DX-COM |
| `rmap_info` metadata version | `dx-open-compiler` and its version | `2.5.1-rc.1` |
| `rmap_version` | `v0.10.6` | `v0.10.6` |

DX-RT 3.5.1 loads both. It [refuses](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/model.cpp#L132-L161) a `compile_version` that isn't a dotted number or is below `1.18.1`.

`compile_config.calibration.wbit` stays 8 in packed files. The weight width is in the [commands](../FORMAT.md#3a-packed-weights).
