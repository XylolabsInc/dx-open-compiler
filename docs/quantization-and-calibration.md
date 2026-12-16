# Quantization and calibration

## Activation codes and prefix scales

The activation converter maps FP32 to signed INT8. We fit its constants against black-box compiles and measured the rounding on DX-M1 with identity and random weights. In the code below, `r15` rounds to 15 mantissa bits, `t15` truncates to the same precision and `eps` is FP32 machine epsilon. `s_w` is the weight step of one output row. `S` and `B` are that row's scale and bias in the weight prefix. See [the arithmetic implementation](../crates/dxcc-quant/src/numerics.rs) and [runs S2 and S3](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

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

The prefix uses the unrounded zero point in its correction. On a symmetric `[-1, 1]` calibration range the reference graph has `inv = 127.49805` and `off = -0.50193787`. Exact zero becomes code `-1`, so every zero in a sparse row can contribute a small bias. An integral zero point keeps zero exact. The two-plane graphs use `off = 0`. The sparse-input probes measured host/device agreement within `1.5e-5` even when almost all inputs were zero. See [the grid derivation](../FORMAT.md#5-quantization-constants) and [run S11](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

### Zero on the grid: open finding

Runtimes that scale each row to a maximum of 1 before the NPU converts it need a calibration range that covers `[-1, 1]`. A narrower or asymmetric range clips the largest entries of every row. Moving zero onto the grid with the range `[-128/127, 1]` (`inv = 126.99805`, `off = -0.0019378`) removes both the clipping and the half-step bias, but on DX-M1 it does not always help:

- SmolVLA, clipped and sparse-positive inputs. DX-COM calibrated 13 of the 198 SmolVLA row graphs to asymmetric ranges: all 12 vision feed-forward down projections, whose inputs come after GELU and are mostly small and positive, and one time-embedding projection. `vision_00_down` was about `[-0.68, 1.0]`. Rows scaled to +-1 clipped, and only 15 of 64 evaluation cases stayed within tolerance on the device. With every graph compiled on the zero-exact range and GPTQ 8-bit weights, 63 of 64 passed.
- Qwen3-0.6B, a clipped range. Twelve down projections were compiled with a +-0.95 range. Rewriting only those 12 to the zero-exact range lowered chat KL after a 16-row prompt from 0.0270 to 0.0173 and token-by-token chat KL from 0.0406 to 0.0347. WikiText-2 KL fell 3 to 5%, and the 33-item answer check went from 21 to 22.
- Qwen3-0.6B, every graph. Rewriting all 243 graphs lowered WikiText-2 KL by 8 to 9% and chat KL after the prompt by 45%. Token-by-token chat KL rose 46%, from 0.0406 to 0.0595. The loss sits in the chat-template and prompt rows of four prompts, where one outlier dominates the row and most entries fall below one 8-bit step. The symmetric grid keeps their sign as +-0.5 step; the zero-exact grid rounds them to zero.

Fix only graphs whose range is narrower than the runtime's row scaling, one graph at a time, and measure KL on the prompt path and token by token, plus the answer check, each time.

## Choosing the quantizer

| Entry point | Weight or activation policy in the code |
| --- | --- |
| `compile --weights minmax` | Round to nearest on a per-output-row INT8 weight grid. |
| `compile --weights mse` | Search per-row clipping ratios to minimize weight reconstruction error. The default search uses 40 points from 0.5 to 1. |
| `compile --weights gptq` / `gptq-mse` | Use the MinMax or MSE grid and quantize columns with error compensation from the Gram matrix of FP32 projection inputs. GPTQ expects a `[samples, K]` view with K matching the weight input dimension. Default damping is 0.01 of the mean Hessian diagonal, with activation order and 128-column blocks. |
| `compile --act minmax` / `--act p99.99` | Use the observed input extrema, or clip using the observed input distribution. |
| `cnn --calib-method minmax` / `mse` / `p99.99` | Collect named image ranges from the float model. The MSE and percentile options choose ranges from the calibration histogram. |

See [the Rust quantizers](../crates/dxcc-quant/src/lib.rs), [calibration sample collection](../crates/dxcc-calib/src/lib.rs) and [CNN range selection](../crates/dxcc/src/cnn.rs). The CNN GPTQ workflow instead uses [gptq_cnn.py](../tools/cnn/gptq_cnn.py) on the float ONNX and normalized NCHW calibration inputs. It can correct mean weight rounding error with `--bc`, writes back weights on the compiler's existing INT8 grid, and can leave the RGB-normalized stem to normal rounding with `--skip-first`.

## Per-projection scales

`compile --plus` calibrates one projection group at a time. The `rtn` and `search` variants use rounded weights, while `gptq` and `plus` apply GPTQ. The `search` and `plus` variants search a smoothing exponent over 0.0 to 0.8 and clips of 1.0, 0.95, 0.90 and 0.85 against quantized output error. The chosen clip is folded into the input conversion. The host applies the transformations exported by `--scales` for every token. See [the per-group quantizer](../crates/dxcc-quant/src/plus.rs) and [the CLI scale export](../crates/dxcc/src/main.rs).

```text
scaled  = x * in_scale
gain    = max(abs(scaled))
device_input = scaled / gain
y       = device_output * gain + bias
```

Use the pack runtime's zero-gain handling for an all-zero row. Keep the scales, bias and graph shard order together. The commands may be identical between compiles while the calibration and weights give different accuracy.

## Packed weight grids

`wq.py` prepares the fused FFN and ShortConv weights on a narrower grid. It keeps the integer codes in INT8 NumPy arrays until emission. With 8 bits the tool uses `[-127, 127]`. With 2, 4 or 6 bits it uses `[-2^(b-1), 2^(b-1)-1]`. It searches per-row steps weighted by the Hessian diagonal and applies GPTQ. The second projection's Hessian uses calibration rows passed through the quantized first projection. Optional input smoothing requires a matching host division. Smoothing on the down input is folded into the up and down weights. When bias correction is used, the tool stores `k / (k + 1)` times the correction since both planes add it. See [the weight preparation code](../tools/llm/wq.py).

```sh
python3 tools/llm/wq.py ffn --src prepared --w13 W13.npy --w2 W2.npy \
  --xcal Xcal.npy --bits 6 --bias --out prepared-w6
dxcc ffn2 prepared-w6 --device-split --bits 6 -o l00_ffn.dxnn
dxcc validate l00_ffn.dxnn
```

`dxcc pack --bits auto` selects the smallest storable width per tile. An explicit width requires that the code range and tile byte alignment fit. `pack` changes storage and preserves integer codes, so quantize on the target grid beforehand. Compare with the same codes stored as INT8 to test packing independently of quantization. Compact packing shrinks the weight section when the intervening data can move. In-place packing shrinks the fetches while keeping the section size. Packed output matched its INT8-stored controls on silicon in [runs S18 and S19](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules). The [packer](../crates/dxcc-target/src/m1a_pack.rs) implements the relocation and width rules.

The open fused FFN parity evidence from run S18 covers W4 and W6. The W2 probe for that graph produced all-zero outputs, leaving parity for nonzero W2 outputs open.

## What to calibrate and test

Use real projection activations from the intended workload, including the input to each nonlinear block. The shipped Qwen3 and LFM3 pack builders default to 48 WikiText training sequences of length 512. The project evaluated different data, including WikiText-2 test blocks and chat prompts. On real activation rows, calibrating for one distribution can make the other worse. For example, the WikiText-calibrated Qwen3-0.6B pack gave WikiText KL 0.0146 and chat KL 0.0438. The DX-COM pack measured 0.0446 and 0.0314 on the same evaluations. For vision, keep calibration images disjoint from the held-out images used for top-1 or mAP. See [the pack scripts](../tools/llm/qwen3_plus.py), [the benchmark traces](../BENCHMARKS.md#llm-packs) and [run S28](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

- Large gated activations can exceed a fused graph's static range and saturate its INT8 planes. Enlarging the range reduces clipping but coarsens the main plane's step. The FFN preparation code defaults to twice the largest observed magnitude for the input and gated product. On 256 rows from Qwen3-0.6B layer 2, the measured cosine to FP32 of the down projection went from `-0.016` with one static grid to `0.995` with host absmax rescaling. Compare both the product and its packed input planes against held-out activations. See [the FFN prep code](../tools/llm/ffn2.py) and [run S6](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).
- There is also a conversion-size limit. A 128-row FFN's second plane was wrong in a silicon probe with a quantizer and dequantizer spanning 32768 values per command. Splitting those conversions into 16384-value chunks fixed the mismatch. Use stage outputs to distinguish shape-dependent conversion failures from saturation. See [run S16](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).
- Weight-width sensitivity varies across layers and projections. The LFM3-1.7B emulator measured WikiText/chat KL of 0.046/0.040 at W6, 0.080/0.081 at a 5.22-bit mix, and 0.308/0.314 at W4 throughout. This mix assigns widths using the KL change of one projection group at a time, then scores the full combined model. Measure held-out logits and greedy answers before selecting a mix, and confirm the selected graphs on silicon. See [the per-group width study](../BENCHMARKS.md#widths-per-projection-group).
