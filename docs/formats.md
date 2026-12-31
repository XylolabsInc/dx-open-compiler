<!-- SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# File formats

Summary of the container and bundle formats read and written by `n40c`.

## File types

| File | Header magic | Written by | Read by |
| --- | --- | --- | --- |
| `.n40pack` | `N40P` (v3 or v4) | `compile-llm`, `compile-onnx-pack`, `compile-gemma4-mm`, `bundle`, `pack-hf-bundle` | `npu40-open-runtime`, `n40c validate`, `inspect-bundle`, `check-onnx-pack`, `eval-llm-kl` |
| `.n40` | v7 or v8 | `n40c` inside `.n40pack`, `probe-suite*` | `npu40-open-runtime`, `n40c sim`, `inspect`, `validate`, `roundtrip`, `diff` |
| `.n40` (simulator only) | v7 or v8, simulator only | `n40c compile` | `n40c sim --engine plan`, `n40c check` (refused by runtimes) |

## `.n40pack` layout

A `.n40pack` file contains:

- A 64-byte little-endian header (`magic = "N40P"`, `version = 3` or `4`, flags, offsets, sizes, CRC-32)
- A UTF-8 JSON manifest (with CRC-32)
- A binary table of contents (72 bytes per entry)
- 4 KiB-aligned payload regions (subgraphs, host tensors, tokenizer, chat template, config, MoE expert slabs, or stream chunks)

Payloads can be split into streaming chunks up to 64 MiB (`--chunk-mib 1..=64`) and compressed with `none`, `lz4`, or `zstd`. Every entry and chunk carries CRC-32 and SHA-256 digests; `n40c inspect-bundle --verify` tests them.

### `required_features`

Version 4 bundles list required runtime capabilities in `manifest.required_features` so runtimes reject unsupported bundles:

| Token | Meaning |
| --- | --- |
| `hadamard_block_v1` | Block Walsh-Hadamard rotated weights/activations |
| `a16_s8s8_v1` | 16-bit input or output activation planes |
| `batched_gemm_v1` | Multi-variant batched prefill subgraphs |
| `w6_planes_v1` | 6-bit weights stored as 4-bit and 2-bit planes |
| `variant_io_v1` | Prompt variants carrying their own input/output addresses |
| `onnx_plan_v2` | ONNX graph plan schema version 2 |
| `onnx_plan_v3` | ONNX graph plan schema version 3 |

## `xylo_ext` metadata

`xylo_ext` (`schema_version: 1`) is stored in `.n40pack` manifests and optionally under the `"xylo_ext"` key of an `.n40` file's `@MMA` MessagePack entry (`n40c ext-attach` / `ext-inspect`). Its six optional sections are:

- `xylo_dyn_params`: dynamic parameter slot bindings
- `xylo_arch`: model family (`ArchFamily`), dimensions, token IDs, and component list
- `xylo_io_hints`: input/output layouts and preprocessing/postprocessing hints
- `xylo_quant`: quantization scheme, per-layer metadata, and optional `imatrix`, `bits_map`, `gptq_prior`, and `w6_planes` records
- `xylo_mesh`: multi-card partitioning metadata
- `xylo_hybrid`: graph linking NPU subgraphs and host operations

## `onnx_pack_plan.json`

`n40c compile-onnx-pack` stores the execution graph in the `onnx_pack_plan.json` entry with the lowest version covering its operators:

| Version | Added operations | Feature token | Minimum `npu40-open-runtime` |
| --- | --- | --- | --- |
| `1` | Core NPU and host ops | none | all releases |
| `2` | `host_unary` (`gelu_erf`, `trunc`, `wrap`, `non_zero`) | `onnx_plan_v2` | v0.4.1 |
| `3` | Additional `host_unary` functions (`exp`, `log`, `erf`, `sin`, `cos`, `tan`, `abs`, `reciprocal`, `softplus`, `mish`, `hard_swish`, `hard_sigmoid`, `leaky_relu`, `celu`, `quick_gelu`), `host_binary`, `host_reduce_min`, `host_group_norm`, `host_conv_transpose2d`, `host_resample`, `host_recurrent` | `onnx_plan_v3` | v0.5.0 |

## Common container commands

```sh
n40c inspect model.n40 --mma --relocs
n40c validate model.n40
n40c validate pack.n40pack
n40c roundtrip model.n40
n40c diff a.n40 b.n40 --isa
n40c ext-inspect model.n40
n40c inspect-bundle pack.n40pack --verify
```
