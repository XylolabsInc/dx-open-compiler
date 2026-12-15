<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# DXNN v9 `xylo_ext` and `.dxpack` (`DXPK` v1) Format Extensions

This specification defines two backward-compatible format extensions produced by `dx-open-compiler` (`dxcc-pack` / `dxcc`) and consumed by `dx-open-runtime` (`dx-pack` / `dx_open_pack`):

1. **`xylo_ext`**: an optional JSON extension section inside standard `.dxnn` v9 files.
2. **`.dxpack` (`DXPK` v1)**: a 4 KiB-aligned, zero-copy `mmap`-ready multi-graph bundle with shared weight deduplication, aligned host tensors, and declarative architecture metadata.

Base DXNN v9 layout and M1A command encoding live in [FORMAT.md](https://github.com/XylolabsInc/dx-open-compiler/blob/main/FORMAT.md).

## 1. `.dxnn` v9 `xylo_ext` Optional Section

### 1.1 Container placement and backward compatibility

`xylo_ext` is stored as a standard DXNN v9 `"str"` section under `header.data.xylo_ext`:

```json
"xylo_ext": {"type": "str", "offset": 123456, "size": 512}
```

Its payload bytes hold UTF-8 JSON and sit in the container payload alongside `graph_info`, `compile_config`, `rmap`, `weight`, and `rmap_info`. Attaching `xylo_ext` preserves every existing section, updates `payload_offset` and `payload_size`, and recomputes the 32-byte prelude header length and IEEE CRC-32.

Compatibility guarantees:
- Stock DX-RT and existing `dx-open-runtime` (`dxnn::parse`) look up only known keys under `header.data` (`graph_info`, `compiled_data`, `compile_config`, `ppu`, `bitmatch`) and ignore `xylo_ext`.
- `header.data.xylo_ext` itself contains only plain ASCII descriptor keys (`type`, `offset`, `size`), so strict header JSON parsers remain unaffected even when the `xylo_ext` payload contains escaped strings or floats.
- Removing `xylo_ext` (`strip_xylo_ext`) restores the original `.dxnn` container byte for byte.
- Readers also accept an inline JSON object directly at `header.data.xylo_ext` if it is not a 3-key section descriptor.

### 1.2 Top-level `XyloExt` JSON schema

| Field | Type | Description |
| --- | --- | --- |
| `version` | `u32` | Schema version (`1`). |
| `quant` | `QuantExt` (optional) | Mixed-bitwidth, two-plane residual, outlier channel, and group quantization metadata. |
| `io_hints` | `IoHints` (optional) | Declarative RGB normalization/letterbox, YOLO decode/NMS, classification Softmax/TopK, and audio Mel/STFT hints. |
| `hybrid_dag` | `HybridDag` (optional) | Multi-cut CPU/NPU execution DAG connecting NPU subgraphs (`npu_0..k`) with host operators. |
| `exec_chain` | `ExecChainSpec` (optional) | On-device LPDDR5 inter-graph buffer alias bindings and 3-core async pipeline schedule for `dxm1-open 3.2.2` ABI 4 (`EXEC_CHAIN` / `EXEC_SUBMIT`). |

### 1.3 `quant` (`QuantExt`)

| Field | Type | Description |
| --- | --- | --- |
| `default_bits` | `"W2" \| "W4" \| "W6" \| "W8"` | Graph-wide default weight bitwidth. |
| `two_plane_residual` | `bool` | Whether activations use two-plane INT8 residual encoding (`dxcc ffn2` / `sconv`). |
| `blocks` | `QuantBlock[]` | Per-block/per-tile overrides: `name`, `cmd_range` (`[start, end]`), `tile_indices`, `weight_bits`, `act_bits`, `two_plane_residual`, `group_size`, `scales`, `zero_points`. |
| `outliers` | `OutlierChannelSpec[]` | Outlier channel masks and scales: `tensor`, `channel_indices`, `scales`, `zero_points`, optional `host_tensor_ref` in `.dxpack`. |
| `per_group` | `GroupQuantSpec` (optional) | Group-wise quantization: `group_size`, `symmetric`, `scales`, `zero_points`, `input_scales`, `bias`. |

### 1.4 `io_hints` (`IoHints`)

- `rgb_normalize`: `mean: [f32; 3]`, `std: [f32; 3]`, `scale: f32` (default `1/255`), `bgr: bool`, `output_layout` (`"nchw"` or `"nhwc"`), `nhwc_stride_bytes` (64-byte alignment fast path), optional `letterbox` (`target_width`, `target_height`, `pad_value`, `stride_align`).
- `yolo`: `anchor_free: bool`, `num_classes: u32`, `reg_max: u32`, `strides: u32[]`, `conf_threshold: f32`, `iou_threshold: f32`, `max_detections: usize`, `input_width: u32`, `input_height: u32`, `class_agnostic: bool`.
- `classification`: `apply_softmax: bool`, `top_k: usize`, `temperature: f32`.
- `audio_mel`: `sample_rate: u32`, `n_fft: u32`, `hop_length: u32`, `win_length: u32`, `n_mels: u32`, `f_min: f32`, `f_max: f32`, `log_floor: f32`, `center: bool`.

### 1.5 `hybrid_dag` (`HybridDag`)

A topologically ordered DAG with `inputs: DagTensorSpec[]`, `outputs: DagTensorSpec[]`, and `nodes: DagNode[]` (`id`, `op`, `inputs`, `outputs`). Supported `op` variants:

| Op | Parameters |
| --- | --- |
| `NpuGraph` | `graph_name` (`npu_0`, `l00_ffn`, ...) |
| `RmsNorm` | `eps`, optional `weight_tensor` |
| `LayerNorm` | `eps`, optional `weight_tensor`, optional `bias_tensor` |
| `RoPE` | `head_dim`, `rope_theta`, `interleaved`, `position_offset`, optional `cos_sin_tensor` |
| `SwiGLU` | optional `split_dim` |
| `GeGLU` | `approximate`, optional `split_dim` |
| `Softmax` | `axis`, `temperature` |
| `TopK` | `k`, `largest`, `sorted` |
| `ShortConv` | `kernel_size`, `channels`, `causal`, optional `weight_tensor`, optional `bias_tensor` |
| `Concat` | `axis` |
| `Scatter` | `axis`, optional `indices_tensor` |
| `YoloNms` | `hint` (`YoloHint`) |
| `RgbNormalize` | `hint` (`RgbNormalizeHint`) |
| `MelSpectrogram` | `hint` (`AudioMelHint`) |

### 1.6 `exec_chain` (`ExecChainSpec`)

Targets `dxm1-open 3.2.2` execution ABI 4 (`FAST_CAPS_V2`, `EXEC_CHAIN`, `EXEC_SUBMIT`, `EXEC_WAIT`):
- `abi_version`: target ABI (default `4`).
- `max_chain`: maximum chained plan slots per `EXEC_CHAIN` call (default `8`).
- `steps`: ordered `ChainStep[]` with `step_id`, `graph_name`, `schedule` (`SingleCore`, `ThreeCoreBatch { batch_group }`, `AsyncOverlap { pipeline_stage }`), `skip_in`, `skip_out`, optional `spin_us`.
- `aliases`: `BufferAlias[]` binding `(src_step, src_output_offset)` to `(dst_step, dst_input_offset)` for `byte_len` bytes in on-device LPDDR5 (`zero_copy: true` eliminates host round-trips).
- `async_pipeline`: optional `{ stages, num_cores, use_exec_submit, use_exec_chain }`.

---

## 2. Unified `.dxpack` (`DXPK` v1) Container Format

### 2.1 File layout

```text
[0 .. 64)                      64-byte DXPK v1 header (little-endian)
[64 .. 64 + 96 * toc_count)    Table of contents (96 bytes per section)
[zero pad to 4096 boundary]
[manifest_offset .. +msize)    UTF-8 JSON manifest
[zero pad to 4096 boundary]
[payload_offset .. total_size) Payload sections (each starts on a 4096-byte boundary)
```

Every payload section begins at a 4096-byte boundary (`file_offset % 4096 == 0`), allowing uncompressed sections (weight pools, `rmap` streams, and host tensors such as FP16/BF16 embeddings, norms, and RoPE tables) to be read directly from `mmap` without copying or realignment.

### 2.2 Fixed 64-byte header

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | `4` | `[u8; 4]` | `magic` | ASCII `"DXPK"` (`44 58 50 4b`). |
| `4` | `2` | `u16` | `version` | Format version (`1`). |
| `6` | `2` | `u16` | `flags` | Bit 0: `HAS_SHA256`; bit 1: `HAS_COMPRESSION`; bit 2: `HAS_SHARED_WEIGHT_POOL`. |
| `8` | `8` | `u64` | `manifest_offset` | 4 KiB-aligned byte offset of the UTF-8 JSON manifest. |
| `16` | `8` | `u64` | `manifest_size` | Manifest byte length. |
| `24` | `4` | `u32` | `manifest_crc32` | IEEE CRC-32 of manifest bytes. |
| `28` | `4` | `u32` | `toc_count` | Number of 96-byte TOC entries. |
| `32` | `8` | `u64` | `toc_offset` | Byte offset of TOC table (`64`). |
| `40` | `8` | `u64` | `payload_offset` | 4 KiB-aligned byte offset of the first payload section. |
| `48` | `8` | `u64` | `total_size` | Exact file length in bytes. |
| `56` | `4` | `u32` | `header_crc32` | IEEE CRC-32 of header bytes `0..56`. |
| `60` | `4` | `u32` | `toc_crc32` | IEEE CRC-32 of the TOC table (`toc_offset .. +toc_count * 96`). |

### 2.3 Fixed 96-byte TOC entry

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | `4` | `u32` | `section_id` | Sequential section index (`0 .. toc_count - 1`). |
| `4` | `2` | `u16` | `kind` | `1` WeightPool, `2` GraphRmap, `3` GraphMeta, `4` HostTensor, `5` Tokenizer, `6` ChatTemplate, `7` XyloExt, `8` Custom. |
| `6` | `1` | `u8` | `compression` | `0` None, `1` LZ4 block (`uncompressed_size` in TOC), `2` Zstd frame. |
| `7` | `1` | `u8` | `flags` | Bit 0: `PAGE_ALIGNED_4K` (`1` for all v1 sections). |
| `8` | `8` | `u64` | `file_offset` | 4 KiB-aligned byte offset in file. |
| `16` | `8` | `u64` | `stored_size` | Byte length on disk. |
| `24` | `8` | `u64` | `uncompressed_size` | Logical byte length after decompression. |
| `32` | `4` | `u32` | `stored_crc32` | IEEE CRC-32 of stored bytes on disk. |
| `36` | `4` | `u32` | `uncompressed_crc32` | IEEE CRC-32 of logical uncompressed bytes. |
| `40` | `32` | `[u8; 32]` | `sha256` | SHA-256 digest of logical uncompressed bytes. |
| `72` | `24` | `[u8; 24]` | `reserved` | Zero bytes. |

### 2.4 Zero-duplication shared weight pool

Multiple graphs that operate on the same packed weights (`prefill_128`, `prefill_32`, `prefill_8`, `decode_1`, `lm_head`) reference slices `(pool_id, pool_offset, graph_weight_offset, byte_len)` in a single `WeightPool` section:

1. **Whole-blob deduplication**: graphs with identical SHA-256 weight blobs share one contiguous pool slice (`direct_alias = true`). The runtime uploads that pool slice to LPDDR5 once and binds every referencing graph's `weight_offset` to the same device address, eliminating duplicate LPDDR5 copies and bank swapping on 3.92 GiB DX-M1 modules.
2. **Tile/chunk-level deduplication**: graphs with partially overlapping weights share identical 4 KiB-aligned chunks within the pool, saving bundle storage while preserving byte-exact reconstruction.

### 2.5 Aligned host tensor store and declarative `ArchSpec`

Host tensors (embeddings, norms, RoPE tables, outlier weights, LM-head shards, ShortConv weights, per-group scales), `tokenizer.json`, and `chat_template.jinja` live in 4 KiB-aligned sections referenced by the manifest.

`ArchSpec` declares the model family (`Llama`, `Qwen2`, `Qwen3`, `Qwen3_5`, `Qwen4`, `Lfm2_5`, `Lfm3`, `Gemma4`, `MiniCpm5`, `Mistral`, `Whisper`, `SenseVoice`, `Vlm`, `OpenPilot`, `Vision`) and all execution hyperparameters (`num_layers`, `hidden_size`, `intermediate_size`, `num_attention_heads`, `num_kv_heads`, `head_dim`, `rope_theta`, `rope_scaling`, `norm_eps`, `norm_type`, `activation`, `vocab_size`, `max_position_embeddings`, `tie_embeddings`, `bos_token_id`, `eos_token_ids`, `layer_kinds`, `short_conv_kernel`, `qk_norm`, `sliding_window`, `vision_encoder`, `audio_encoder`).

### 2.6 CLI usage

```sh
# Attach and inspect xylo_ext inside a standard .dxnn v9 file
dxcc ext-attach model.dxnn --ext xylo_ext.json -o model_ext.dxnn
dxcc ext-inspect model_ext.dxnn

# Build a unified .dxpack bundle with shared weight deduplication
dxcc bundle --out model.dxpack --arch arch.json \
  --graph prefill_128=p00_ffn.dxnn --graph decode_1=l00_ffn.dxnn \
  --host-tensor embed=pack/embed.bf16 --tokenizer pack/tokenizer.json --compress lz4

# Convert an existing pack/ + graphs/ directory layout into one .dxpack
dxcc convert-dir ./lfm3-dxm1 -o lfm3-1.7b.dxpack --compress none

# Inspect and verify CRCs + SHA-256 digests of every section
dxcc inspect-bundle lfm3-1.7b.dxpack --verify
```
