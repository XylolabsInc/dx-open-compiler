# DXNN as emitted by dxcc

The container layout comes from black-box DX-COM runs on ONNX graphs we generated. We varied shapes, calibration and graph structure and compared the output files. The container reader and emitter reproduce the layouts used in those files. DEEPX's public parser corroborates the prelude and recognizes the optional `bitmatch` and `ppu` sections. See [reference compile sources](../ORIGINS.md#r-reference-compiles) and the [public v9 parser](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/include/dxrt/parsers/v9_model_parser.h).

## File layout

The [container implementation](../crates/dxcc-container/src/lib.rs) writes the following little-endian prelude and recalculates the offsets and header CRC on serialization.

| Byte offset | Bytes | Contents |
| ---: | ---: | --- |
| 0 | 4 | ASCII `DXNN` |
| 4 | 4 | Container version `9` |
| 8 | 8 | JSON header length `L` |
| 16 | 4 | IEEE CRC-32 of the header JSON bytes |
| 20 | 4 | Flags, emitted as zero |
| 24 | 8 | Reserved bytes, emitted as zero |
| 32 | `L` | Compact JSON header |
| `32 + L` | `payload_size` | Section bytes |

The header also records `schema_version = 1` and `version = 9`. `payload_offset` is the absolute start of the payload. Section offsets under `data` are relative to that start. The serializer iterates until the text length and the offset written inside the text agree. It lays out the emitted sections consecutively. `hw_config` names chip `M1A` with `mac = 4` and `is_unsigned = false`. The reader caps the JSON header at 16 MiB, as does the public v9 parser. The prelude, schema and command versions serve different parts of the file. See [the container layout](../FORMAT.md#1-container) and [the metadata writer](../crates/dxcc-emit/src/lib.rs).

| Section | What the emitter writes |
| --- | --- |
| `compile_config` | Input shapes, calibration method and sample count, and compiler identity. |
| `graph_info` | Graph input/output names, ownership and topological order. |
| `compiled_data/M1A_4K/npu_0/rmap` | NPU commands in execution order. |
| `compiled_data/M1A_4K/npu_0/weight` | Scale, bias, weight tiles and any constants used by commands. |
| `compiled_data/M1A_4K/npu_0/rmap_info` | Graph and command versions, layer and command counts, region sizes and tensor layouts. |
| `vis_npu_models/npu_0` | ONNX graph description for inspection, with initializers omitted. |

The metadata writer records both logical and encoded shapes and types. A linear graph might use `ALIGNED` FP32 with encoded channels last, a prefill graph might take blocked `FORMATTED` INT8 bytes, and an RGB stem might take row-padded `PRE_IM2COL` UINT8. Use `rmap_info` for buffer sizes, layout and conversion rules. The file's section offsets and the device's `INPUT`, `OUTPUT` and `WEIGHT` addresses are independent. See [tensor metadata](../crates/dxcc-emit/src/meta.rs) and [command addressing](command-stream.md).

## Identity profiles and version checks

These values come from [Profile in the emitter](../crates/dxcc-emit/src/meta.rs). The CLI defaults to `own`. The reference comparisons use `dxcom` to reproduce the observed metadata strings.

| Field | `own` | `dxcom` |
| --- | --- | --- |
| `compile_config.compile_version` | `2.5.1`, the compatibility level | `2.5.1-rc.1`, the observed DX-COM output string |
| `compile_config.compiler` and visualization producer | Reports `dx-open-compiler` and records its package version in the compiler field | Compiler field omitted, reference visualization producer used |
| `rmap_info` metadata version | `dx-open-compiler` with its package version | `2.5.1-rc.1` |
| `rmap_version` | `v0.10.6` | `v0.10.6` |

DX-RT 3.5.1 parsed both profiles and ran both on the test graph. It rejected a compiler name in `compile_version` and a numeric version below `1.18.1` in the recorded tests. The CLI's `--compile-version` override changes this compatibility field. The actual compiler identity belongs in the separate compiler field. See [runs S4 and S5](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules) and [the public DX-RT version check](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/lib/model.cpp#L132-L161).

`compile_config.calibration.wbit` records the profile's default of 8. Read the tile fetch control words to identify packed weights after `dxcc pack`. The [metadata writer](../crates/dxcc-emit/src/meta.rs) and [packer integration](../crates/dxcc/src/lib.rs) show which sections carry each width.

## Optional metadata and shared weights

`ext-attach` adds a `xylo_ext` JSON payload section for application metadata. `bundle` and `convert-dir` write `DXPK` v1, a separate format carrying command streams, graph metadata and host tensors. Identical weight blobs can share one pool region. Partial matches can share chunks for storage, with the individual graphs reconstructed from their slice lists. `inspect-bundle --verify` checks stored section integrity. See [the extension and bundle layout](../FORMAT_EXT.md) and [the pack implementation](../crates/dxcc-pack/src/lib.rs).

The documented writer targets DXNN v9 on M1A. The meaning of flags beyond zero and reserved bytes beyond the observed all-zero form remains open. The [format notes](../FORMAT.md#6-not-yet-understood) list likewise unresolved command fields.
