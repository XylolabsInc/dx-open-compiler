<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Validation

Run host checks before scheduling DX-M1 runs ([`main.rs`](../crates/dxcc/src/main.rs), [`m1a_check.rs`](../crates/dxcc-target/src/m1a_check.rs), [`ffn2.py`](../tools/llm/ffn2.py), [`sconv.py`](../tools/llm/sconv.py)):

| Check | What it checks |
| --- | --- |
| `dxcc roundtrip model.dxnn` | Byte-exact container read/serialize |
| `dxcc reemit model.dxnn` / `dxcc refcheck refs` | Rebuild supported linear graphs from decoded tensors; report quant parity |
| `dxcc validate model.dxnn` | Class, checksum, SRAM bank words, PE enables, range bounds, packed fetch width/size/alignment |
| `dxcc check model.onnx model.dxnn --input inputs.npy` | Linear host emulator vs float ONNX (`--device outputs.npy` compares device outputs) |
| `dxcc cnn --check` and `--probe` | CNN host emulator vs float ONNX and intermediate image dump |
| `ffn2.py score` and `sconv.py score` | Fused graph or stage output vs host model |

## Run tests on the host

```sh
cargo test --locked --workspace
cargo test --locked -p dxcc --test two_pixel_tiles
cargo test --locked -p dxcc --test pack
```

Optional DX-COM 2.5.1 reference suite via [`dxcom_refs.py`](../tools/oracle/dxcom_refs.py) ([DEEPX compiler setup](https://github.com/DEEPX-AI/dx-all-suite#full-workflow-compile-and-run-the-samples)):

```sh
python3 tools/oracle/dxcom_refs.py refs
dxcc refcheck refs
DX_REF_DIR="$PWD/refs" cargo test --locked -p dxcc --test reference
```

Ignored fixture suites [`pack.rs`](../crates/dxcc/tests/pack.rs) (`DXCC_PACK_REF`) and [`m1a_rows.rs`](../crates/dxcc-target/src/m1a_rows.rs) (`DXCC_ROWS_REF`) take external graph dirs. `tests/fixtures/rewrite` checks five ONNX rewrite cases against `tract` within `1e-5` of output range (the 4,079-channel cap is DX-COM's `LayerNormalization` admission rule for the last dimension, where larger widths fall back to CPU in DX-COM, not a DX-M1 hardware channel limit); `graph_directories_match_the_python_packer` reproduces all 197 LFM3-1.7B packed graphs (24 FFN + 13 ShortConv + 48 two-way + 72 three-way FFN slices + 40 LM-head/attention) byte for byte and unpacks each to INT8. 1008 files passed `dxcc validate` (some fused DX-COM graphs use other operand/PE forms and are rejected; [FORMAT.md](../FORMAT.md#4b-graphs-of-several-layers)).

### Reference suites

| Script / set | Cases (unique) | Scope |
| --- | ---: | --- |
| `dxcom_refs.py` (`square`) | 26 (26) | `K = N` from 64 to 8192 |
| `dxcom_refs.py` (`rect`) | 188 (188) | `K` or `N` fixed at 64, 576, 1024, 2048; other 64 to 8192 |
| `dxcom_refs.py` (`llm`) | 20 (6) | 1-4 B LLM shapes (e.g. `1024 x 6144`, `8960 x 1536`, `2048 x 11008`) |
| `dxcom_refs.py` (`odd`) | 36 (36) | Widths 8, 16, 32, 48, 72, 100, 200, 600, 1000 |
| `dxcom_refs.py` (`variants`, `calib`) | 32, 58 | Bias, calibration range, MatMul, named nodes (346 base before `phase2`) |
| `dxcom_refs.py` (`phase2`) | 116 (104) | Non-64-aligned outputs 16 to 6000; inputs 12288 to 24576; outputs to 12288 (450 total) |
| `vision_refs.py` | 109 | Single 1x1, 3x3, depthwise convs (78-case conv subset: 74/78 exact re-emit) plus activations, pools, residual/concat/resize (71/109 masked command match across full set) |
| `fusion_refs.py` | 76 | Multi-layer conv + elementwise, SwiGLU to `2048 x 7680`, two-pixel linear |
| `cnn_refs.py` | 279 | 254 small CNN chains (198/254 masked command match modulo placement/constants) plus 25 3-channel RGB stems (64 to 640 px), depthwise 32 to 576 ch, ResNet-50 / MobileNetV2 blocks |
| 128-row LFM3 prefill | 3 sets | `2048 x 6144`, `2048 x 3136`, `2048 x 2048`, `2048 x 15360`, `7680 x 2048` + tiled / uint8-cast variants |

Silicon parity checks across linear and single-conv shapes: 11 end-to-end random ONNX linear graphs (4 frames each) matched the host model within `2.6e-5` of range (64-output graph matched within `1.9e-5` on Rust `dx-open-runtime`; a `1024 x 1024` graph matched identically across all four identity profiles). Nineteen single convolutions (1x1, 3x3, depthwise 3x3, stride 1 and 2, 5x7 to 56x56, 16 to 256 ch, 4 frames each) matched within `1.4e-5` of range (98.8% to 100% bit-equal; INT8 zero padding instead of input zero point left up to `1e-2` error; FP32 cosine `>= 0.99995`).

## First run on a DX-M1

Run under an exclusive device hold:

1. Freeze candidate DXNN and inputs, run `dxcc validate`, save host-model output, diff new shapes against a reference if present, and confirm file digest on the target host.
2. Acquire the device lock on an idle board, run candidate alone with a bounded timeout, and compare outputs.
3. Run a known-good graph in a separate hold and compare bytes. On hang/timeout, stop clients, run `dx_open_rt --recover` ([runtime recovery](https://github.com/XylolabsInc/dx-open-runtime/blob/main/docs/troubleshooting.md#recover-a-fenced-device)), and confirm the known-good graph before resuming.

[`run_on_device.sh`](../tools/silicon/run_on_device.sh) enforces the lock, idle check, and per-graph timeout (`candidate.dxnn` + `candidate.inputs/<tensor>_<frame>.bin`, e.g. `x` from [Architecture](architecture.md), plus `known_good.*`; recreates `.out` dirs):

```sh
dxcc validate device-run/candidate.dxnn device-run/known_good.dxnn
bash tools/silicon/run_on_device.sh "$DX_RUNTIME" device-run 4 candidate known_good
```

Use `--until` or `--probe` to locate the first divergent stage: float mismatch with host/device agreement points to quantization; host/device mismatch points to layout, command, or arithmetic rules.
