<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DXNN files from dxcc

[FORMAT.md](../FORMAT.md#1-container) has the byte layout, the sections and the tensor descriptions, and [FORMAT_EXT.md](../FORMAT_EXT.md) the `xylo_ext` section and `.dxpack` bundles. DEEPX's own reader is the [v9 parser of DX-RT](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/parsers/v9_model_parser.h).

## Header size

DX-RT accepts JSON headers up to 16 MiB. `dx-open-runtime` stops at 4 MiB for the header and for each text section, so a file with a larger header loads in DX-RT only.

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
