<!-- SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# CLI and workspace API

Run `n40c <command> --help` for the complete option list of any subcommand.

## Global options

| Flag | Description |
| --- | --- |
| `--target <npu40-rb\|npu40u-rb-usb>` | Target artifact profile (default: `npu40-rb`) |
| `--simd` | Enable host SIMD kernels for integer simulation |
| `--version` | Print version (`n40c 0.10.0`) |
| `-h`, `--help` | Print help |

Only these subcommands accept `--target npu40u-rb-usb`: `compile`, `compile-kernel`, `sim`, `check`, `inspect`, `validate`, `roundtrip`, and `diff`.

## Compilation commands

| Subcommand | Purpose |
| --- | --- |
| `compile <MODEL> -o <OUT>` | Compile an ONNX model to a simulator-only `.n40` file (refused by runtimes) |
| `compile-onnx-pack <MODEL> -o <OUT>` | Compile a single- or multi-input ONNX model into a `.n40pack` bundle for `npu40-open-runtime` |
| `compile-llm` | Compile a Hugging Face checkpoint (`--model-dir` or `--hf`) or `--synthetic-llama` into a `.n40pack` bundle |
| `compile-gemma4-mm` | Compile a Gemma 4 multimodal encoder (`--modality vision\|audio\|unified`) into a `.n40pack` bundle |
| `compile-kernel <SPEC> <WEIGHTS> -o <OUT>` | With `--target npu40u-rb-usb`, compile a JSON kernel spec and raw signed weights for simulator execution |
| `add-prompt-programs <INPUT> [-o <OUT>]` | Add or replace batched prompt programs in a finished `.n40pack` without re-quantizing weights |

### `compile` options

| Option | Default | Description |
| --- | --- | --- |
| `--calib <FILE[,FILE...]>` | synthetic | Float32 `.npy` calibration inputs (batch on axis 0; repeatable or comma-separated) |
| `--calib-samples <N>` | `4` | Synthetic calibration sample count when `--calib` is omitted |
| `--weights <METHOD>` | `mse` | Weight quantization: `minmax`, `mse`, `smoothquant`, `gptq` |
| `--bits <8\|4>` | `8` | Weight bitwidth |
| `--act <MODE>` | `p99.99` | Activation calibration: `minmax`, `mse`, `p99.9`, `p99.99` |
| `--mode <MODE>` | `single` | Execution mode: `single`, `multi`, `global4`, `global8`, `all` |
| `--n40-version <7\|8>` | `7` | `.n40` container format version |
| `--yolo-heads` | off | Export three pairs of raw YOLOv8 DFL/class logits |
| `--no-bias-correction` | off | Disable per-channel bias correction |

### `compile-onnx-pack` options

| Option | Default | Description |
| --- | --- | --- |
| `--calib <FILE[,FILE...]>` | synthetic | Float32 `.npy` calibration inputs (batch on axis 0; repeatable or comma-separated) |
| `--calib-samples <N>` | `4` | Synthetic calibration sample count when `--calib` is omitted |
| `--weights <minmax\|mse>` | `mse` | Weight quantization method |
| `--bits <8\|4>` | `8` | Weight bitwidth |
| `--mode <single\|global4\|global8>` | `global8` | Execution mode (`multi` and `all` map to `global8`) |
| `--max-m-chunk <N>` | `512` | Maximum spatial/batch rows per batched dispatch |
| `--min-npu-macs <N>` | `0` | Minimum MAC count to offload a dense `Conv2d`/`Linear` node (`0` offloads all eligible nodes) |
| `--out-headroom <F>` | `1.35` | Multiplier on calibrated per-channel output scales |
| `--a16-linear` | off | Use 16-bit input/output activations for single-row linear layers |
| `--json-out <FILE>` | none | Write build summary JSON |

### `compile-llm` key options

| Option | Default | Description |
| --- | --- | --- |
| `--model-dir <DIR>` / `--hf <REPO>` / `--synthetic-llama` | required | Input checkpoint directory, local Hugging Face cache repo ID, or synthetic 2-layer test model |
| `-o`, `--output <FILE>` | required | Output `.n40pack` path (omitted only when `--bits-search-budget` is set) |
| `--bits <2\|4\|6\|8>` | `4` | Projection weight bitwidth (`6` requires 16-bit inputs) |
| `--lm-head-bits <2\|4\|6\|8>` | `4` | `lm_head` weight bitwidth |
| `--act-bits <8\|16>`, `--out-bits <8\|16>` | `8`, `8` | Input and output activation bitwidths |
| `--a16-projs`, `--o16-projs <SPEC>` | none | Select projections for 16-bit inputs or outputs (`none`, `all`, `sensitive`, or CSV roles) |
| `--weights <METHOD>` | `mse` | `minmax`, `mse`, `smoothquant`, `gptq` |
| `--core-mode <MODE>` | `single` (`global8` for `--synthetic-llama`) | Execution mode: `single`, `global4`, `global8` |
| `--oc-shards <1\|2\|4\|8>` | `1` | Split each projection across output-channel shards |
| `--fuse-qkv-mlp` | off | Fuse Q/K/V and gate/up projections per layer |
| `--prefill-batch <N>` | `0` (off) | Emit batched prompt programs for `N` rows (`2..=1024`) |
| `--prefill-rows <ROLE=N>` | none | Override prompt row count for one role (requires `--prefill-batch`; repeatable) |
| `--expert-rows <N[,N...]>` | none | Prompt row counts for MoE expert projections |
| `--reuse-prompt-inputs` | off | Enable input reuse across prompt output groups |
| `--decode-global4` | off | Use `global4` for single-row decode and `global8` for batched prefill |
| `--n40-version <7\|8>` | `7` | `.n40` container version |
| `--chunk-mib <1..=64>` | `64` | Maximum streaming chunk size in MiB |
| `--compress <none\|lz4\|zstd>` | `none` | Bundle compression codec |
| `--max-layers <N>` | all | Compile only the first `N` layers |
| `--jobs <N>` | automatic | Limit concurrent projection jobs |
| `--timings` | off | Print elapsed time and bytes by build stage |
| `--verify` | off | Compare compiled logits against FP32 on CPU |
| `--ple-out <FILE>` | none | Write external PLE sidecar file (`qwen4_moe` only) |
| `--ready-codes <DIR>` | none | Solver code directory (`inkling2_loop` only) |
| `--npu-offload` | off | Request NPU attention offload (currently unimplemented; exits with an error listing pending ops) |
| `--export-layer0-probes <DIR>` | none | Export Layer-0 projections, calibrated inputs, and expected outputs |

Quantization and search flags (`--mixed-w8-layers`, `--mixed-w8-projs`, `--bits-map`, `--hadamard`, `--hadamard-block`, `--smooth-alpha`, `--w4-full-range`, `--no-w4-full-range`, `--o16-out-headroom`, `--calib-tokens`, `--calib-tokens-file`, `--calib-seq-len`, `--allow-uncalibrated-a16`, `--imatrix*`, `--bits-search-*`) are documented in [quantization.md](quantization.md).

### `add-prompt-programs` options

| Option | Description |
| --- | --- |
| `<INPUT>`, `-o`/`--output <FILE>` | Input `.n40pack` and new output path (without `-o`, only checks eligibility) |
| `--rows <N[,N...]>` | Dense projection prompt row counts |
| `--expert-rows <N[,N...]>` | Expert projection prompt row counts (conflicts with `--replace`) |
| `--replace` | Replace existing dense prompt programs, keeping row counts unless `--rows` is given |
| `--reuse-prompt-inputs` | Reuse inputs across output groups on dense `global4`/`global8` projections |
| `--simulate` | Compare the first projection of each shape against the reference program in the simulator |
| `--jobs <N>` | Limit concurrent projection and compression jobs |

A source checkout also includes the `prompt_rows` example:

```sh
cargo run --release -p n40c --example prompt_rows -- in.n40pack out.n40pack \
  --rows qkv_proj=32 --rows o_proj=32 --rows gate_up_proj=32
cargo run --release -p n40c --example prompt_rows -- \
  --verify out.n40pack --against in.n40pack --layers 0,17
```

## Simulation and checking commands

| Subcommand | Purpose |
| --- | --- |
| `sim <FILE>` | Run an `.n40` container in the host simulator (see [simulator.md](simulator.md)) |
| `check <MODEL> <N40>` | Compare FP32 ONNX output with simulated `.n40` output |
| `check-onnx-pack <MODEL> <PACK>` | Compare FP32 ONNX output with simulated `.n40pack` output |
| `eval-llm-kl` | Evaluate simulated KL divergence, perplexity, cosine, and top-1 match against a Hugging Face checkpoint |
| `check-gemma4-golden` | Compare the FP32 Gemma 4 text reference against a PyTorch golden JSON |
| `check-gemma4-mm-golden` | Compare the FP32 Gemma 4 encoder reference (`vision`, `audio`, `unified_vision`, `unified_audio`) against a golden JSON |
| `decode-yolo <FILE> <RAW> -o <OUT>` | Decode raw YOLOv8n 64/80-channel head pairs to `[1, 84, N]` FP32 `.npy` |
| `score-yolo <MODEL> <ANNOTATIONS> <MANIFEST>` | Compute COCO bounding-box AP on a manifest of captured YOLOv8n heads |

## Container and bundle commands

| Subcommand | Purpose |
| --- | --- |
| `inspect <FILE>` | Print header, sections, tensors, and blobs (`--census`, `--mma`, `--isa`, `--isa-limit`, `--relocs`) |
| `validate <FILE...>` | Run static checks on `.n40` or `.n40pack` files |
| `roundtrip <FILE...>` | Parse and re-serialize `.n40` files and verify byte-for-byte identity |
| `diff <A> <B>` | Compare two `.n40` files (`--isa` prints differing words). Exit code `0`: identical, `1`: differ, `2`: read or argument error |
| `ext-attach <IN> --ext <JSON> -o <OUT>` | Attach or replace `@MMA` `xylo_ext` metadata while preserving body bytes |
| `ext-inspect <FILE>` | Print embedded `xylo_ext` metadata as JSON |
| `bundle -o <OUT> --n40 <NAME=PATH>...` | Pack `.n40` subgraphs, optional `--host-tensor`, `--tokenizer`, `--chat-template`, `--arch`/`--ext`, `--chunk-mib`, `--compress` into a `.n40pack` |
| `pack-hf-bundle <HF_DIR> -o <OUT>` | Pack a Hugging Face bundle directory into a `.n40pack` (`--chunk-mib`, `--compress`) |
| `inspect-bundle <FILE>` | Print header, manifest, and entry table (`--verify` checks CRC-32 and SHA-256; `--new-shapes`, `--shape-report`, `--ran`) |

## Synthetic models and probe suites

`n40c testgen <KIND> -o <OUT>` generates synthetic ONNX models for the following kinds: `linear`, `conv`, `conv-bn-relu`, `mlp`, `transformer`, `residual`, `inverted`, `se`, `pyramid`.

Test-program generators write `.n40` files, vectors, and manifests to `-o <DIR>`: `probe-suite` (`--ax31`), `probe-suite-p2`, `probe-suite-a16`, `probe-suite-g2`, and `probe-suite-char` (`--family`, `--w4b`, `--w4c`, `--arch-mac`, `--arch-dma`, `--arch-spm`, `--arch-gap`, `--offload-cmax`, `--offload-vec`, `--replay-grid`, `--max-programs`).

## USB NPU stick kernel JSON (`compile-kernel`)

With `--target npu40u-rb-usb`, `n40c compile-kernel <SPEC> <WEIGHTS> -o <OUT>` compiles a single linear or 2D convolution kernel from raw signed weight bytes and a JSON spec matching `Npu40uKernel`:

```json
{
  "op": "linear",
  "rows": 1,
  "k": 64,
  "n": 64,
  "weight_bits": 8,
  "input_bits": 8,
  "output_bits": 8,
  "right_shift": 0,
  "bias": []
}
```

For `"op": "conv2d"`, provide `input_hw`, `input_channels`, `output_channels`, `kernel_hw`, `stride`, `padding`, and `dilation`. `bias` is optional and defaults to empty. Execution is simulator only.

## Rust workspace crates

| Crate | Role | Key exports |
| --- | --- | --- |
| `crates/n40c-container` | `.n40` v7/v8 reader, writer, checksums, MsgPack, target profiles | `N40File`, `N40Header`, `TargetProfile`, `TARGET_ARCH_NPU40U_RB_USB` |
| `crates/n40c-ext` | `xylo_ext` metadata and `.n40pack` builder, reader, validator | `N40PackBuilder`, `N40PackReader`, `N40PackValidator`, `XyloExt`, `ArchFamily`, `pack_hf_bundle_dir` |
| `crates/n40c-isa` | Target instruction encoder, decoder, static validator, container differ | `decode_stream`, `encode_stream`, `validate_container`, `diff_containers` |
| `crates/n40c-onnx` | ONNX protobuf loader and synthetic model generator | `load_file`, `load_bytes`, `generate_synthetic_onnx`, `select_yolo_heads` |
| `crates/n40c-ir` | SSA graph IR, ONNX lowering, shape inference, fusion passes | `from_onnx`, `infer_shapes`, `optimize`, `Graph`, `Op`, `OptSummary` |
| `crates/n40c-quant` | Weight/activation quantizers, packers, `imatrix` GGUF/`.dat` codec | `QuantConfig`, `WeightQuantMethod`, `ActQuantMethod`, `imatrix::Imatrix` |
| `crates/n40c-calib` | FP32 graph evaluator, calibration stats, `.npy` I/O | `eval_graph_f32`, `calibrate`, `calibrate_multi`, `read_npy_f32`, `write_npy_f32` |
| `crates/n40c-target` | Target lowering backends and probe suite generators | `CompileTargetOptions`, `CoreMode`, `Npu40pciecard`, `npu40u_kernel::Npu40uKernel` |
| `crates/n40c-sim` | Host functional simulator, timing replay, container validation | `Npu40Vm`, `VmConfig`, `VmMode`, `validate_container`, `load_sim_plan`, `simulate_n40` |
| `crates/n40c-emit` | End-to-end compile pipelines for ONNX, LLMs, MoE, and Gemma 4 | `compile_onnx_file_to_n40pack`, `compile_file_multi`, `compile_llama_to_n40pack_calibrated`, `compile_gemma4_mm_dir`, `search_llama_bits` |
| `crates/n40c` | `n40c` CLI binary | `main.rs`, example `prompt_rows` |
