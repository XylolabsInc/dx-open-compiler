<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# `xylo_ext` and `.dxpack` (`DXPK` v1)

`dxcc` and `dxcc-pack` write two additions to the [DXNN v9 layout](FORMAT.md), and `dx-pack` in dx-open-runtime reads them: `xylo_ext`, an optional JSON section in a `.dxnn` file, and `.dxpack` (`DXPK` v1), a bundle of several graphs with shared weights and host tensors.

## 1. `.dxnn` v9 `xylo_ext` optional section

### 1.1 Container placement and backward compatibility

A DXNN v9 `"str"` section with UTF-8 JSON:

```json
"xylo_ext": {"type": "str", "offset": 123456, "size": 512}
```

- `dxnn::parse` in dx-open-runtime ignores unknown keys under `header.data`. Whether DEEPX's DX-RT loads such files is untested.
- `strip_xylo_ext` restores the original file byte for byte.
- Readers also accept the JSON object itself at `header.data.xylo_ext`.

### 1.2 Top-level `XyloExt` JSON schema

| Field | Type | Description |
| --- | --- | --- |
| `version` | `u32` | Schema version (`1`) |
| `quant` | `QuantExt` (optional) | Weight widths, two-plane inputs, outlier channels, groups |
| `io_hints` | `IoHints` (optional) | RGB normalization and letterbox, YOLO decoding, softmax and top-k, mel spectrogram |
| `hybrid_dag` | `HybridDag` (optional) | NPU graphs (`npu_0..k`) joined with host operations |
| `exec_chain` | `ExecChainSpec` (optional) | Order of the graphs and buffers they share ([1.6](#16-exec_chain-execchainspec)) |

### 1.3 `quant` (`QuantExt`)

| Field | Type | Description |
| --- | --- | --- |
| `default_bits` | `"W2" \| "W4" \| "W5" \| "W6" \| "W7" \| "W8"` | Graph-wide default weight bitwidth |
| `two_plane_residual` | `bool` | Two-plane INT8 residual activations (`dxcc ffn2` / `sconv`) |
| `blocks` | `QuantBlock[]` | Per-block overrides: `name`, `cmd_range` (`[start, end]`), `tile_indices`, `weight_bits`, `act_bits`, `two_plane_residual`, `group_size`, `scales`, `zero_points` |
| `outliers` | `OutlierChannelSpec[]` | `tensor`, `channel_indices`, `scales`, `zero_points`, optional `host_tensor_ref` in `.dxpack` |
| `per_group` | `GroupQuantSpec` (optional) | `group_size`, `symmetric`, `scales`, `zero_points`, `input_scales`, `bias` |
| `method` | `string` (optional) | Weight quantizer that produced the codes (`plus`, `gptq`, `search`, `rtn`) |
| `imatrix` | `ImatrixRef` (optional) | Importance matrix the quantizer used: `sha256` (64 lowercase hex digits of the file), `format` (`gguf` or `dat`), `datasets`, `chunk_count`, `chunk_size`, `entries` (llama.cpp tensor names read for this graph) |
| `calibration` | `string` (optional) | Calibration data behind the activation ranges and Hessians |

`method`, `imatrix` and `calibration` are left out when absent. `dxcc compile --plus` writes a quant section when given `--bits`, `--importance` or `--quant-meta`: `default_bits` and one block named after the graph file carry the width, `method` the quantizer, and `imatrix` and `calibration` come from the `--quant-meta` JSON. Without those options there is no `xylo_ext`.

A pack built by `tools/llm/qwen3_plus.py build --bits-map` or `--imatrix` also holds `pack/quant.json`:

```json
{"version": 1, "method": "plus", "bits": {"l00_qkv": 8, "l00_o": 6, "l00_mlp_in": 6, "l00_mlp_out": 4, "head": 6},
 "bits_per_weight": 5.79, "weight_bytes": 1251563520, "calibration": "wiki.train.tokens: 48 x 512 tokens from token 1000",
 "imatrix": {"sha256": "...", "format": "gguf", "datasets": ["calibration.txt"], "chunk_count": 256, "chunk_size": 512}}
```

`bits` names every projection group; a group maps to `<name>.dxnn` or to its shards `<name>00.dxnn`, `<name>01.dxnn`, ... (the LM head is `head00.dxnn` onwards). Before it loads the pack, dx-open-runtime compares this table with the [widths in the commands](FORMAT.md#3a-packed-weights) and with each graph's quant section.

A pack built with `--rotate-down search` carries `version` 3. Its `bits` table also lists the W2 rotation graphs, and a `down_rotation` record gives their widths, the input conversion, and the block size and graphs of each layer. Only a runtime with the [down rotation](docs/quantization-and-calibration.md#rotations) loads it.

### 1.4 `io_hints` (`IoHints`)

- `rgb_normalize`: `mean: [f32; 3]`, `std: [f32; 3]`, `scale: f32` (default `1/255`), `bgr: bool`, `output_layout` (`"nchw"` or `"nhwc"`), `nhwc_stride_bytes` (64-byte alignment fast path), optional `letterbox` (`target_width`, `target_height`, `pad_value`, `stride_align`).
- `yolo`: `anchor_free: bool`, `num_classes: u32`, `reg_max: u32`, `strides: u32[]`, `conf_threshold: f32`, `iou_threshold: f32`, `max_detections: usize`, `input_width: u32`, `input_height: u32`, `class_agnostic: bool`.
- `classification`: `apply_softmax: bool`, `top_k: usize`, `temperature: f32`.
- `audio_mel`: `sample_rate: u32`, `n_fft: u32`, `hop_length: u32`, `win_length: u32`, `n_mels: u32`, `f_min: f32`, `f_max: f32`, `log_floor: f32`, `center: bool`.

### 1.5 `hybrid_dag` (`HybridDag`)

`inputs: DagTensorSpec[]`, `outputs: DagTensorSpec[]` and `nodes: DagNode[]` in topological order, each with `id`, `op`, `inputs`, `outputs`:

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

A schedule for the calls of `dxm1-open 3.2.2` (ABI 4). `dx-pack` only plans with it and runs nothing from it yet. In that driver `EXEC_CHAIN` runs 2 to 8 single-graph plans one after another, and an output and the input it feeds need the same offset, size and layout.

- `abi_version` (default `4`), `max_chain` (default `8`).
- `steps`: ordered `ChainStep[]` (`step_id`, `graph_name`, `schedule`: `SingleCore` | `ThreeCoreBatch { batch_group }` | `AsyncOverlap { pipeline_stage }`, `skip_in`, `skip_out`, optional `spin_us`).
- `aliases`: `BufferAlias[]` from `(src_step, src_output_offset)` to `(dst_step, dst_input_offset)` for `byte_len` bytes (`zero_copy: true`).
- `async_pipeline`: optional `{ stages, num_cores, use_exec_submit, use_exec_chain }`.

## 2. `.dxpack` (`DXPK` v1) container format

### 2.1 File layout

```text
[0 .. 64)                      64-byte DXPK v1 header (little-endian)
[64 .. 64 + 96 * toc_count)    Table of contents (96 bytes per section)
[zero pad to 4096 boundary]
[manifest_offset .. +msize)    UTF-8 JSON manifest
[zero pad to 4096 boundary]
[payload_offset .. total_size) Payload sections (each starts on a 4096-byte boundary)
```

### 2.2 Fixed 64-byte header

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | `4` | `[u8; 4]` | `magic` | ASCII `"DXPK"` (`44 58 50 4b`) |
| `4` | `2` | `u16` | `version` | `1` |
| `6` | `2` | `u16` | `flags` | Bit 0 `HAS_SHA256`; bit 1 `HAS_COMPRESSION`; bit 2 `HAS_SHARED_WEIGHT_POOL` |
| `8` | `8` | `u64` | `manifest_offset` | 4 KiB-aligned manifest byte offset |
| `16` | `8` | `u64` | `manifest_size` | Manifest byte length |
| `24` | `4` | `u32` | `manifest_crc32` | IEEE CRC-32 of manifest bytes |
| `28` | `4` | `u32` | `toc_count` | Number of 96-byte TOC entries |
| `32` | `8` | `u64` | `toc_offset` | `64` |
| `40` | `8` | `u64` | `payload_offset` | 4 KiB-aligned first payload offset |
| `48` | `8` | `u64` | `total_size` | Exact file length in bytes |
| `56` | `4` | `u32` | `header_crc32` | IEEE CRC-32 of header bytes `0..56` |
| `60` | `4` | `u32` | `toc_crc32` | IEEE CRC-32 of TOC table |

### 2.3 Fixed 96-byte TOC entry

| Offset | Size | Type | Field | Description |
| --- | --- | --- | --- | --- |
| `0` | `4` | `u32` | `section_id` | `0 .. toc_count - 1` |
| `4` | `2` | `u16` | `kind` | `1` WeightPool, `2` GraphRmap, `3` GraphMeta, `4` HostTensor, `5` Tokenizer, `6` ChatTemplate, `7` XyloExt, `8` Custom |
| `6` | `1` | `u8` | `compression` | `0` None, `1` LZ4 block, `2` Zstd frame |
| `7` | `1` | `u8` | `flags` | Bit 0 `PAGE_ALIGNED_4K` (`1` for all v1 sections) |
| `8` | `8` | `u64` | `file_offset` | 4 KiB-aligned byte offset |
| `16` | `8` | `u64` | `stored_size` | Byte length on disk |
| `24` | `8` | `u64` | `uncompressed_size` | Logical byte length |
| `32` | `4` | `u32` | `stored_crc32` | IEEE CRC-32 of stored bytes |
| `36` | `4` | `u32` | `uncompressed_crc32` | IEEE CRC-32 of logical bytes |
| `40` | `32` | `[u8; 32]` | `sha256` | SHA-256 digest of logical bytes |
| `72` | `24` | `[u8; 24]` | `reserved` | Zero bytes |

### 2.4 Shared weight pool

Graphs that use the same packed weights (`prefill_128`, `decode_1`, `lm_head`) refer to slices `(pool_id, pool_offset, graph_weight_offset, byte_len)` of one `WeightPool`. Identical weight sections are stored once (`direct_alias = true`), and sections that overlap in part share 4 KiB chunks. This saves disk space only: `dx_open_pack` still uploads the weights of each graph separately.

### 2.5 Host tensors and `ArchSpec`

Host tensors (embeddings, norms, RoPE tables, outlier weights, LM-head shards, ShortConv weights, group scales), `tokenizer.json` and `chat_template.jinja` are sections of their own.

`ArchSpec` families: `Llama`, `Qwen2`, `Qwen3`, `Qwen3_5`, `Qwen4`, `Lfm2_5`, `Lfm3`, `Gemma4`, `MiniCpm5`, `Mistral`, `Whisper`, `SenseVoice`, `Vlm`, `OpenPilot`, `Vision`. Fields: `num_layers`, `hidden_size`, `intermediate_size`, `num_attention_heads`, `num_kv_heads`, `head_dim`, `rope_theta`, `rope_scaling`, `norm_eps`, `norm_type`, `activation`, `vocab_size`, `max_position_embeddings`, `tie_embeddings`, `bos_token_id`, `eos_token_ids`, `layer_kinds`, `short_conv_kernel`, `qk_norm`, `sliding_window`, `vision_encoder`, `audio_encoder`.

### 2.6 Commands

```sh
# Attach and inspect xylo_ext inside a standard .dxnn v9 file
dxcc ext-attach model.dxnn --ext xylo_ext.json -o model_ext.dxnn
dxcc ext-inspect model_ext.dxnn

# Build a .dxpack bundle
dxcc bundle --out model.dxpack --arch arch.json \
  --graph prefill_128=p00_ffn.dxnn --graph decode_1=l00_ffn.dxnn \
  --host-tensor embed=pack/embed.bf16 --tokenizer pack/tokenizer.json --compress lz4

# Convert an existing pack/ + graphs/ directory layout into one .dxpack
dxcc convert-dir ./lfm3-dxm1 -o lfm3-1.7b.dxpack --compress none

# Inspect and verify CRCs + SHA-256 digests of every section
dxcc inspect-bundle lfm3-1.7b.dxpack --verify
```
