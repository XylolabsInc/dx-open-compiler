<!-- SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Simulator and verification

`n40c sim` executes `.n40` containers on the host. Global flag `--simd` enables host SIMD kernels for integer simulation.

```sh
n40c sim model.n40 --inputs x.npy --outputs out/
n40c sim model.n40 --inputs x.bin --raw-i8 --warm --json
cat input.i8 | n40c sim model.n40 --inputs - --raw-i8 --raw-output out.i8
```

## `n40c sim` options

| Option | Description |
| --- | --- |
| `--inputs <FILE[,FILE...]>` | Input tensor files (`.npy`, raw `.bin`/`.i8`/`.i16`/`.f32`, or `-` for stdin; repeatable). `--input` is a single-file alias |
| `--raw-i8` | Treat raw inputs as already quantized INT8 or packed 16-bit bytes |
| `--outputs <DIR>` | Write `<name>.npy`, `<name>.bin`, and `<name>.i8.npy` (or `<name>.i16.npy`) per output tensor |
| `-o`, `--output <FILE.npy>` | Write a single output tensor in ONNX order |
| `--raw-output <FILE>` | Write quantized outputs concatenated in container order |
| `--runtime-input <FILE>` | Write the input as little-endian FP32 in runtime logical order |
| `--mode <auto\|single\|global4\|global8>` | Execution mode (default: `auto`) |
| `--engine <auto\|vm\|plan>` | `vm` runs compiled streams; `plan` evaluates `@MMA.n40c_sim` metadata (required for simulator-only files); `auto` selects one |
| `--warm` | Run a second pass after the initial pass (`vm` engine only) |
| `--json` | Emit a JSON summary on stdout |
| `--latency` | Print the approximate latency estimate |
| `--trace <FILE.json>` | Write approximate timeline JSON for Chrome Trace / Perfetto |
| `--cycle <CAL>` | Replay execution with a calibration (`default` / `nominal`, `unit`, or a calibration JSON file path) |
| `--cycle-trace <FILE.json>` | Write cycle replay timeline as Perfetto-compatible JSON |
| `--cycle-clock-mhz <MHZ>` | Override clock constant used for cycle-to-ns conversion |
| `--cycle-platform <FILE.json>` | Platform identity JSON required for custom calibration files |
| `--experimental-e8` | Compatibility flag; all structurally valid E8 vector products are supported by default (`vm` engine only) |

USB NPU stick runs (`--target npu40u-rb-usb`) support `single`/`auto` functional simulation only and reject `--cycle`, `--latency`, and `--experimental-e8`.

## Checking accuracy

ONNX `.n40` (simulator only) containers:

```sh
n40c check model.onnx model.n40 --samples 2 --min-cosine 0.99
```

ONNX `.n40pack` bundles:

```sh
n40c check-onnx-pack model.onnx model.n40pack --samples 2 --min-cosine 0.99
```

Both commands accept `--inputs <FILE[,FILE...]>` to evaluate specific FP32 `.npy` inputs instead of synthetic samples.

LLM `.n40pack` bundles:

```sh
n40c eval-llm-kl --model-dir ./Qwen3-1.7B --pack qwen3-1.7b-w8a16.n40pack \
  --tokens-file heldout.txt --seq-len 512 --max-chunks 4
```

Optional flags for `eval-llm-kl`: `--hf <REPO>` (instead of `--model-dir`), `--ple-file <FILE>` (`qwen4_moe` only), and `--json-out <FILE>`. `eval-llm-kl` reports KL divergence, perplexity, cosine similarity, RMSE, and top-1 match against the FP32 checkpoint.

## Engine behavior

- The `vm` engine executes compiled `.n40` v7/v8 streams produced by `n40c` for 2-, 4-, 6-, and 8-bit weights with 8- or 16-bit activations in `single`, `global4`, and `global8` modes.
- Unknown operations, out-of-bounds accesses, malformed descriptors, and execution deadlocks return errors.
- `n40c validate` and `n40c sim` report pairs of memory accesses whose ordering is not explicitly enforced.
- `cargo test -p n40c-sim --release` runs the simulator test suite.
