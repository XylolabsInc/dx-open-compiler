<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Quantization and calibration

## Activation codes and prefix scales

FP32-to-INT8 conversion (`r15` = round to 15 mantissa bits, `t15` = truncate to 15 bits, `eps` = FP32 epsilon; [`numerics.rs`](../crates/dxcc-quant/src/numerics.rs)):

```text
s   = (hi - lo) / 255 + eps
zp  = -128 - lo / s
inv = r15(1 / s)
off = r15(zp)
qx  = clamp(round_even(r15(r15(t15(x) * inv) + off)), -128, 127)

s_w = absmax(weight_row) / 127 + eps        # MinMax
q_w = clamp(round_even(weight_row / s_w), -127, 127)
S   = r15(s_w * s)
B   = r15(bias - s_w * s * zp * sum(q_w))
```

On symmetric `[-1, 1]` (`s = 2 / 255 + 2^-23`, `1 / s` ≈ 127.498), `inv = 127.49805` (`0x42FEFF00`) and `off = r15(-128 + 1 / s) = -0.50193787` (`-0.50194`, `0xBF007F00`), so exact `0` maps to code `-1` and adds a small per-zero bias (sparse-input silicon probes matched within `1.5e-5`; [FORMAT.md](../FORMAT.md#5-quantization-constants)). Both `dxcc compile --plus` (`InputQuant::from_range(-clip, clip)` in `dxcc-emit`) and absmax-normalized DX-COM packs carry this zero-to-`-1` bias. Calibrating single-plane graphs with `[-128 / 127, 1]` keeps zero exact at code `0` (`inv = 126.998`, `0x42FDFF00`; `off = -0.0019`, `0xBAFDFF00`). Two-plane graphs use `off = 0` so zero stays exact.

### Zero on the grid: open finding

Runtimes that scale each row to a maximum of 1 before the NPU converts it need a calibration range that covers `[-1, 1]`. A narrower or asymmetric range clips the largest entries of every row. Moving zero onto the grid with the range `[-128/127, 1]` (`inv = 126.99805`, `off = -0.0019378`) removes both the clipping and the half-step bias, but on DX-M1 it does not always help:

- SmolVLA, clipped and sparse-positive inputs. DX-COM calibrated 13 of the 198 SmolVLA row graphs to asymmetric ranges: all 12 vision feed-forward down projections, whose inputs come after GELU and are mostly small and positive, and one time-embedding projection. `vision_00_down` was about `[-0.68, 1.0]`. Rows scaled to +-1 clipped, and only 15 of 64 evaluation cases stayed within tolerance on the device. With every graph compiled on the zero-exact range and GPTQ 8-bit weights, 63 of 64 passed.
- Qwen3-0.6B, a clipped range. Twelve down projections were compiled with a +-0.95 range. Rewriting only those 12 to the zero-exact range lowered chat KL after a 16-row prompt from 0.0270 to 0.0173 and token-by-token chat KL from 0.0406 to 0.0347. WikiText-2 KL fell 3 to 5%, and the 33-item answer check went from 21 to 22.
- Qwen3-0.6B, every graph. Rewriting all 243 graphs lowered WikiText-2 KL by 8 to 9% and chat KL after the prompt by 45%. Token-by-token chat KL rose 46%, from 0.0406 to 0.0595. The loss sits in the chat-template and prompt rows of four prompts, where one outlier dominates the row and most entries fall below one 8-bit step. The symmetric grid keeps their sign as +-0.5 step; the zero-exact grid rounds them to zero.

Fix only graphs whose range is narrower than the runtime's row scaling, one graph at a time, and measure KL on the prompt path and token by token, plus the answer check, each time.

## Choosing the quantizer

| Entry point | Weight or activation policy |
| --- | --- |
| `compile --weights minmax` | Per-output-row INT8 RTN |
| `compile --weights mse` | 40-point per-row clipping search from 0.5 to 1 |
| `compile --weights gptq` / `gptq-mse` | MinMax or MSE grid + activation-order GPTQ (Frantar et al., arXiv:2210.17323, 2022; `[samples, K]`, damping 0.01, 128-column blocks) |
| `compile --act minmax` / `--act p99.99` | Observed extrema or percentile clip |
| `cnn --calib-method minmax` / `mse` / `p99.99` | Float-graph image ranges from extrema or calibration histogram |

Sources: [`dxcc-quant`](../crates/dxcc-quant/src/lib.rs), [`dxcc-calib`](../crates/dxcc-calib/src/lib.rs), [`cnn.rs`](../crates/dxcc/src/cnn.rs). For CNN GPTQ, run [`gptq_cnn.py`](../tools/cnn/gptq_cnn.py) on float ONNX + normalized NCHW calibration (`--bc` for mean-error bias correction, `--skip-first` for RGB stem).

## Per-projection scales

`compile --plus` ([`plus.rs`](../crates/dxcc-quant/src/plus.rs), [`main.rs`](../crates/dxcc/src/main.rs)) calibrates one projection group at a time (`rtn`, `search`, `gptq`, `plus`; `search`/`plus` search smoothing exponent `0.0` to `0.8` and clips `1.0`, `0.95`, `0.90`, `0.85`). Host applies `--scales` per token (keep scales, bias, and shard order aligned):

```text
scaled  = x * in_scale
gain    = max(abs(scaled))
device_input = scaled / gain
y       = device_output * gain + bias
```

## Packed weight grids

[`wq.py`](../tools/llm/wq.py) quantizes fused FFN/ShortConv weights on `[-127, 127]` (8-bit) or `[-2^(b-1), 2^(b-1)-1]` (2, 4, or 6 bits) via Hessian-diagonal step search + GPTQ (second projection Hessian uses quantized first-projection rows; bias correction stored as `k / (k + 1)`):

```sh
python3 tools/llm/wq.py ffn --src prepared --w13 W13.npy --w2 W2.npy \
  --xcal Xcal.npy --bits 6 --bias --out prepared-w6
dxcc ffn2 prepared-w6 --device-split --bits 6 -o l00_ffn.dxnn
dxcc validate l00_ffn.dxnn
```

`dxcc pack` (`--bits auto` or explicit) repacks storage without altering integer codes (compact when gaps can relocate, in-place otherwise; [`m1a_pack.rs`](../crates/dxcc-target/src/m1a_pack.rs)). Fused-FFN silicon parity covers W4 and W6; the W2 probe emitted all zeros, leaving nonzero W2 parity open.

## What to calibrate and test

Match calibration data to workload and keep evaluation sets disjoint (`qwen3_plus.py` defaults to 48 WikiText sequences of length 512: Qwen3-0.6B WikiText/chat KL 0.0146/0.0438 vs DX-COM 0.0446/0.0314; [qwen3_plus.py](../tools/llm/qwen3_plus.py), [BENCHMARKS.md](../BENCHMARKS.md#llm-packs)).

- Saturation: `ffn2.py` defaults to twice the observed max magnitude. On 256 rows of Qwen3-0.6B layer 2, down-projection cosine went from `-0.016` (static) to `0.995` (host absmax; [ffn2.py](../tools/llm/ffn2.py)).
- Conversion-size limit: 32768-value quantize/dequantize commands broke plane 2 of a 128-row FFN on silicon; splitting into 16384-value chunks fixed it.
- Weight-width sensitivity: LFM3-1.7B emulator WikiText/chat KL was 0.046/0.040 (W6), 0.080/0.081 (5.22-bit mix), and 0.308/0.314 (W4; [BENCHMARKS.md](../BENCHMARKS.md#widths-per-projection-group)).
