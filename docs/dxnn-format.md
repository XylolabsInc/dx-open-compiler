<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DXNN as emitted by dxcc

DXNN v9 container and metadata layout emitted by `dxcc`, matching the [public v9 parser](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/parsers/v9_model_parser.h) on prelude and optional `bitmatch`/`ppu` sections.

## File layout

Little-endian prelude ([`dxcc-container`](../crates/dxcc-container/src/lib.rs)):

| Byte offset | Bytes | Contents |
| ---: | ---: | --- |
| 0 | 4 | ASCII `DXNN` |
| 4 | 4 | Container version `9` |
| 8 | 8 | JSON header length `L` |
| 16 | 4 | IEEE CRC-32 of header JSON bytes |
| 20 | 4 | Flags, emitted as zero |
| 24 | 8 | Reserved bytes, emitted as zero |
| 32 | `L` | Compact JSON header (max 16 MiB in DX-RT; max 4 MiB in `dx-open-runtime`) |
| `32 + L` | `payload_size` | Section bytes |

DX-RT accepts JSON headers up to 16 MiB, whereas `dx-open-runtime` caps both the JSON header and each metadata text section at 4 MiB; a `dxcc` file with a 4 to 16 MiB header loads in DX-RT and fails in `dx-open-runtime`.

Header records `schema_version = 1`, `version = 9`, `payload_offset`, `payload_size`, `hw_config` (`M1A`, `mac = 4`, `is_unsigned = false`), and `data` descriptors relative to `payload_offset` ([FORMAT.md](../FORMAT.md#1-container), [`dxcc-emit`](../crates/dxcc-emit/src/lib.rs)):

| Section | What the emitter writes |
| --- | --- |
| `compile_config` | Input shapes, calibration method/count, compiler version/identity |
| `graph_info` | Graph I/O names, device ownership, topological order |
| `compiled_data/M1A_4K/npu_0/rmap` | NPU commands in execution order |
| `compiled_data/M1A_4K/npu_0/weight` | Scale, bias, weight tiles, constants |
| `compiled_data/M1A_4K/npu_0/rmap_info` | Graph/command versions, layer/command counts, memory regions, tensor layouts |
| `vis_npu_models/npu_0` | Initializer-free ONNX for inspection |

`rmap_info` records logical and encoded shapes/types (`ALIGNED` FP32, blocked `FORMATTED` INT8, row-padded `PRE_IM2COL` UINT8; [`meta.rs`](../crates/dxcc-emit/src/meta.rs), [command-stream.md](command-stream.md)).

## Identity profiles and version checks

Profiles in [`meta.rs`](../crates/dxcc-emit/src/meta.rs) (default `own`; `dxcom` matches DX-COM strings for diffs):

| Field | `own` | `dxcom` |
| --- | --- | --- |
| `compile_config.compile_version` | `2.5.1` (override via `--compile-version`) | `2.5.1-rc.1` |
| `compile_config.compiler` and vis producer | `dx-open-compiler` + package version | Omitted / reference producer |
| `rmap_info` metadata version | `dx-open-compiler` + package version | `2.5.1-rc.1` |
| `rmap_version` | `v0.10.6` | `v0.10.6` |

DX-RT 3.5.1 runs both profiles and rejects non-numeric `compile_version` (such as `"dx-open-compiler 0.1.0"`, `stoi` error) or versions below `1.18.1` (such as `"0.1.0"`; [DX-RT version check](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/model.cpp#L132-L161)). `compile_config.calibration.wbit` stays `8`; read tile fetch words for packed widths ([`dxcc/src/lib.rs`](../crates/dxcc/src/lib.rs)).

## Optional metadata and shared weights

`ext-attach` appends a `xylo_ext` JSON section; `bundle` and `convert-dir` write `DXPK` v1 with whole-blob or chunk weight deduplication (`inspect-bundle --verify`; [FORMAT_EXT.md](../FORMAT_EXT.md), [`dxcc-pack`](../crates/dxcc-pack/src/lib.rs)). Nonzero prelude flags/reserved bytes and open command fields: [FORMAT.md](../FORMAT.md#6-not-yet-understood).
