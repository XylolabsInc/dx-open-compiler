<!-- SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Supported models and operators

## ONNX operators (`compile-onnx-pack`)

`n40c compile-onnx-pack` accepts single- and multi-input ONNX models. If an operator or attribute form is unsupported, `n40c` exits with an error naming the node and reason.

### Offloaded to the NPU

| Operator | Condition | Limits |
| --- | --- | --- |
| `Conv` | `group` is `1` (input channels times kernel area padded to a multiple of 64) | One or two spatial axes, constant weight |
| `Gemm` | Constant weight (`K` padded to a multiple of 64) | Integer inputs require whole `alpha` and `beta` |
| `MatMul` | Second input is a constant matrix (`K` padded to a multiple of 64) | None |

Operators that do not meet these conditions run on the host plan.

### Host operators

| Group | Operators |
| --- | --- |
| Activations | `Relu`, `LeakyRelu`, `PRelu`, `Elu`, `Celu`, `Gelu`, `QuickGelu`, `Swish`, `Silu`, `HardSwish`, `HardSigmoid`, `Mish`, `Sigmoid`, `Tanh`, `Softplus`, `Clip`, `Softmax`, `LogSoftmax` |
| Elementwise | `Div`, `Sqrt`, `Reciprocal`, `Exp`, `Log`, `Erf`, `Sin`, `Cos`, `Tan`, `Abs`, `Max`, `Min`, `Equal`, `Less`, `LessOrEqual`, `Greater`, `GreaterOrEqual` |
| Normalization and reductions | `BatchNormalization`, `GroupNormalization`, `InstanceNormalization`, `LpNormalization`, `ReduceMean`, `ReduceSum`, `ReduceMax`, `ReduceMin` |
| Shapes | `Reshape`, `Flatten`, `Transpose`, `Squeeze`, `Unsqueeze`, `Concat`, `Split`, `Slice`, `Pad`, `DepthToSpace`, `SpaceToDepth`, `Upsample` |
| Others | `Constant`, `ConstantOfShape`, `Dropout`, `Expand`, `Gather`, `GatherND`, `GlobalAveragePool`, `Identity`, `Shape`, `Tile`, `Where` |

Operators with specific limits:

| Operator | Limit |
| --- | --- |
| `Add`, `Sub` | No `UINT32` or `UINT64` |
| `Mul` | No 16-bit integers, `UINT32`, or `UINT64` |
| `Pow` | Integer inputs require constant whole exponents |
| `Cast` | `FLOAT16`, `BFLOAT16`, and `DOUBLE` are stored in FP32; no signed integers to `UINT32` or `UINT64` |
| `ConvTranspose` | One or two spatial axes, constant weight |
| `MaxPool` | No dilations, no `Indices` output |
| `AveragePool` | No dilations |
| `LayerNormalization` | Scale and bias match the full normalized shape or a single element |
| `ReduceL2` | Requires axes; no integers |
| `Resize` | No `antialias` when shrinking an axis, no `tf_crop_and_resize`; integer inputs support `nearest` only |
| `RNN`, `GRU`, `LSTM` | `sequence_lens` supported only when all entries equal the sequence length |

`n40c` also rejects `auto_pad` set to `SAME_UPPER` or `SAME_LOWER` if it would leave out more than one element, and opset 6 or earlier broadcast `axis` attributes that differ from standard broadcasting. Host calculations run in FP32 (integers are exact up to `2^24`).

Each generated ONNX bundle records the lowest `onnx_pack_plan.json` version required by its operators; see [formats.md](formats.md#onnx_pack_planjson).

## Dense language models (`compile-llm`)

`n40c compile-llm` reads a Hugging Face checkpoint directory (`config.json` and `*.safetensors`) and selects the pipeline from `config.json`. Linear projections and `lm_head` compile to NPU subgraphs; norms, positional embeddings, activations, and attention run on the host.

| Family / `model_type` | Notes |
| --- | --- |
| Llama-family (`llama`) | Also available via `--synthetic-llama` for testing |
| Qwen2.5, Qwen3 (`qwen2`, `qwen3`) | Per-head Q/K RMSNorm supported on Qwen3 |
| Qwen3.5 (`qwen3_5`) | Hybrid attention and gated delta-net layers |
| `kanana2_tiny`, `kanana2_o`, `kanana2_o_text` | Handled by the Qwen3 pipeline |
| `lfm2`, `lfm3` | Hybrid `ShortConv` and attention layers |
| Gemma 4 text decoders (`gemma4`, `gemma4_text`) | E2B, E4B, and 12B checkpoints |
| `Raon-1-nano` (`raon1_nano`) | Hybrid RDA/MLA text decoder with per-layer embeddings |

## Gemma 4 multimodal encoders (`compile-gemma4-mm`)

`n40c compile-gemma4-mm` builds separate `.n40pack` sidecars:

| Model | `--modality` | Golden check (`check-gemma4-mm-golden`) |
| --- | --- | --- |
| E2B, E4B | `vision`, `audio` | `vision`, `audio` |
| 12B | `unified` | `unified_vision`, `unified_audio` |

Options: `--model-dir`, `--modality`, `-o`/`--output`, `--oc-shards` (default `4`), `--hadamard`, `--core-mode` (default `single`), and `--prefill-batch` (default `0`).

```sh
n40c compile-gemma4-mm --model-dir /path/to/gemma-4-E2B-it \
  --modality vision --core-mode global8 -o gemma4_e2b_vision.n40pack
```

## Mixture-of-experts and hybrid models (`compile-llm`)

| Model / `model_type` | Notes | Minimum `npu40-open-runtime` |
| --- | --- | --- |
| `openbmb/MiniCPM5-15B-A2.5B` (`minicpm5_moe`) | Routed expert projections use shared template subgraphs and indexed expert payloads | v0.4.1 |
| `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`nemotron_h`) | Hybrid Mamba-2, attention, `ReLU^2` MoE/MLP; rejects `--prefill-batch` and `add-prompt-programs` | v0.5.0 |
| `openai/gpt-oss-20b` (`gpt_oss`) | Requires `N40C_READY_CODES` or `--allow-uncalibrated-a16`; rejects calibration tokens, `--verify`, and `eval-llm-kl` | v0.7.0 |
| `Qwen/Qwen4-35B-A3B` (`qwen4_moe`) | Text part; `--ple-out` writes external n-gram table (pass `--ple-file` to `eval-llm-kl` and runtime) | v0.8.0 |
| `Qwen/Qwen3.6-35B-A3B` (`qwen3_5_moe`) | Text part | v0.8.0 |
| `ornith-ai/Ornith-1.5-35B-A3B` (`qwen3_5_moe`) | Text part | v0.8.0 |
| `Qwen/Qwen3-30B-A3B` (`qwen3_moe`) | Text part | v0.8.0 |
| `zai-org/GLM-4.7-Flash` (`glm4_moe_lite`) | Multi-head latent attention; MTP layers ignored | v0.8.0 |
| `google/gemma-4-26B-A4B-it` (`gemma4` with `enable_moe_block: true`) | Text part | v0.8.0 |
| `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) | Text part; accepts `--ready-codes <DIR>` and uses a built-in default recipe | v0.10.0 |

### 4-bit expert example (`--bits-map`)

```json
{"rules": [
  {"layers": "*", "role": "moe_gate_up_proj", "bits": 4},
  {"layers": "*", "role": "moe_down_proj", "bits": 4}
]}
```

For `nemotron_h`, use `moe_up_proj` instead of `moe_gate_up_proj`.

```sh
n40c compile-llm --model-dir ./Qwen3-30B-A3B -o qwen3-30b-a3b-w4.n40pack \
  --bits 8 --lm-head-bits 8 --bits-map experts-w4.json \
  --act-bits 16 --out-bits 16 --core-mode global8 \
  --n40-version 8 --calib-tokens-file calib.txt
```

### Pre-quantized external codes

| Variable or flag | Applies to |
| --- | --- |
| `N40C_READY_CODES` | `gpt_oss` |
| `QWEN4_CODES` | `qwen3_moe`, `qwen3_5_moe`, `qwen4_moe`, `glm4_moe_lite`, `gemma4_moe` |
| `QWEN4_CODES_STRICT=0` | With either variable above, quantize missing projections and expert code files from the checkpoint |
| `--ready-codes <DIR>` | `inkling2_loop` (conflicts with `--hadamard` and `--hadamard-block`) |

`compile-llm` checks before loading weights that the checkpoint accepts the variable, the directory exists, and all required static/bank code files are present.

### Options rejected by MoE and Gemma 4 models

- `--imatrix`, `--imatrix-lambda`, `--imatrix-out`, and `--bits-search-budget` support Llama and Qwen dense models only.
- `--export-layer0-probes` is rejected by MoE models.
- `--ple-out` and `--ple-file` are supported for `qwen4_moe` only.
- `--prefill-batch` and `add-prompt-programs` are rejected by `nemotron_h`.
- Batched prompt packs built with `add-prompt-programs` require `npu40-open-runtime` v0.9.0 or later (v0.12.0 or later with `--reuse-prompt-inputs`).

## USB NPU stick target (`npu40u-rb-usb`)

Simulator-only support covers single linear and 2D convolution kernels compiled via `n40c --target npu40u-rb-usb compile-kernel`. See [cli-and-api.md](cli-and-api.md#usb-npu-stick-kernel-json-compile-kernel).
