<!-- SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Quantization and calibration

Options below apply to `n40c compile-llm`. `compile` and `compile-onnx-pack` accept `--weights` and `--bits` (`8` or `4`); `compile-onnx-pack` supports only `minmax` and `mse`.

## Weight quantization

Each output channel uses one scale with zero point `0`.

| `--weights` | Method |
| --- | --- |
| `minmax` | Scale from maximum absolute weight |
| `mse` (default) | Clip range minimizing squared error |
| `smoothquant` | SmoothQuant migration followed by `mse`; `--smooth-alpha` defaults to `0.85` (8-bit), `0.50` (4-bit), or `0.0` with `--hadamard` |
| `gptq` | Activation-aware Hessian GPTQ; requires calibration data for full effect |

| Option | Effect |
| --- | --- |
| `--bits <2\|4\|6\|8>` | Default projection weight width (default `4`). `6` requires 16-bit inputs |
| `--lm-head-bits <2\|4\|6\|8>` | `lm_head` weight width (default `4`) |
| `--mixed-w8-layers <LIST>` | Promote layers to 8-bit: `edges`, `first2`, `last2`, `0,1,-1`, or `0..2` |
| `--mixed-w8-projs <LIST>` | Promote projection roles to 8-bit (for example `down_proj,lm_head`) |
| `--bits-map <FILE>` | Per-projection width rules (see below) |
| `--hadamard` | Orthogonal block Walsh-Hadamard rotation on weights and activations (default max block `2048`) |
| `--hadamard-block <N>` | Override max power-of-2 Walsh-Hadamard block size (implies `--hadamard` when `> 1`) |
| `--w4-full-range` | Fit 4-bit GPTQ weights on `[-8, 7]` (default for Llama and Qwen GPTQ builds; required to opt in on Gemma 4) |
| `--no-w4-full-range` | Restrict 4-bit GPTQ weights to `[-7, 7]` |

## Activations and calibration

- `n40c compile` determines fixed activation scales using `--act minmax|mse|p99.9|p99.99` (default `p99.99`).
- `n40c compile-llm` takes calibration token IDs (whitespace- or comma-separated) via `--calib-tokens-file <FILE>` (chunked by `--calib-seq-len`, default `256`) or inline via `--calib-tokens <IDS>`.
- `--act-bits 16` and `--out-bits 16` enable 16-bit input/output activations across projections; `--a16-projs` and `--o16-projs` promote selected roles (`none`, `all`, `sensitive`, or CSV role names).
- 16-bit activation builds require calibration tokens (or `out_scales.bin` when using ready codes) unless `--allow-uncalibrated-a16` is passed.
- `--o16-out-headroom <1\|2\|4>` widens the output range of 16-bit output projections relative to the calibrated range.

### Simulation: Gemma 4 `--o16-out-headroom`

Simulation results from the CPU simulator over 8 chat sequences and 8 x 511 WikiText-2 tokens (KL divergence from FP32, lower is better):

| Pack | Headroom (`H`) | Chat KL | WikiText KL |
| --- | --- | --- | --- |
| `E2B-it` W8A16, prefill batch 64 | `1` | `0.0936` | `0.0171` |
| `E2B-it` W8A16, prefill batch 64 | `4` | `0.0069` | `0.0088` |
| `E2B` W8A16, prefill batch 64 | `1` | `0.0131` | `0.0085` |
| `E2B` W8A16, prefill batch 64 | `4` | `0.0040` | `0.0025` |
| `E2B-it` W4A16 mixed, prefill batch 128 | `1` | `0.289` | `0.141` |
| `E2B-it` W4A16 mixed, prefill batch 128 | `4` | `0.156` | `0.131` |

## Per-projection widths (`--bits-map`)

```json
{"rules": [
  {"layers": "*", "role": "gate_up_proj", "bits": 6},
  {"layers": "0,-1", "role": "o_proj", "bits": 8}
]}
```

- `layers`: `*` or the `--mixed-w8-layers` syntax (ignored for `lm_head`).
- `role`: projection role name as in `--mixed-w8-projs`.
- `bits`: `2`, `4`, `6`, or `8` (`6` requires 16-bit inputs).

Later rules override earlier ones, and `--bits-map` takes precedence over `--bits`, `--lm-head-bits`, and `--mixed-w8-*`. With `--fuse-qkv-mlp`, fused parts must share one width.

## Importance matrices (`--imatrix`)

Supported for Llama and Qwen dense models only, and not with `--weights minmax`. Reads llama.cpp `llama-imatrix` GGUF or legacy `.dat` files.

| Option | Effect |
| --- | --- |
| `--imatrix <FILE>` | Weight MSE clip search and build the GPTQ Hessian prior using importance statistics |
| `--imatrix-weight <W>` | Blend weight `W` in `[0, 1]` between calibration stats and `--imatrix` (default `1`) |
| `--imatrix-lambda <L>` | Strength of the GPTQ Hessian prior (default `1` for calibrated GPTQ builds; `0` disables it) |
| `--imatrix-out <FILE>` | Write calibration input statistics as a llama.cpp GGUF importance matrix |

Mapped llama.cpp tensor names: `attn_q/k/v`, `attn_output`, `ffn_gate/up`, `ffn_down`, and `output` (or `token_embd` when tied).

## Mixed-precision search (`--bits-search-budget`)

Writes a `--bits-map` JSON instead of building a pack (Llama and Qwen dense models only):

| Option | Effect |
| --- | --- |
| `--bits-search-budget <BPW>` | Target average bits per NPU weight (positive float) |
| `--bits-search-widths <LIST>` | Candidate widths from `2,4,6,8` (default `8,6,4`; `6` requires 16-bit inputs) |
| `--bits-search-out <FILE>` | Output path for the generated `--bits-map` JSON |
| `--bits-search-sensitivity <FILE>` | Optional external sensitivity JSON array of `{"layer", "role", "bits", "kl"}` rows or an `imatrix` GGUF with a `dKL` probe block |

Without `--bits-search-sensitivity`, the search uses calibration inputs (or `--imatrix`) to estimate per-projection relative output error.

## Not supported

- Group-wise weight scales (multiple scales per output channel).
- Automatic mixed-precision search for vision and audio encoders.
