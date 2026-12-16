# Quantization and calibration

## Activation codes and prefix scales

The DX-M1 converter maps FP32 to signed INT8. In [the arithmetic model](../crates/dxcc-quant/src/numerics.rs), `r15` rounds to 15 mantissa bits, `t15` truncates to the same precision and `eps` is `2^-23`. For a calibrated range, each output row has a weight step `s_w` and a prefix `(S, B)`.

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

The calibrated prefix uses the unrounded zero point. See [the grid derivation](../FORMAT.md#5-quantization-constants).

## Per-graph input grid

`dxcc compile` defaults to `--input-grid calibrated`. This preserves the activation calibrator or the original `--plus` clip search. Use `auto` to select once per graph, including all output shards. The other policies force `symmetric` or `zero-exact`.

| Normalized grid | Range | FP24 `inv`, `off` (bits) | Codes at −0.001, 0, +0.001 |
| --- | --- | --- | --- |
| Symmetric, mid-riser | `[-1, 1]` | `0x42FEFF00`, `0xBF007F00` | −1, −1, 0 |
| Zero-exact, mid-tread | `[-128/127, 1]` | `0x42FDFF00`, `0xBAFDFF00` | 0, 0, 0 |

The symmetric grid represents small signed values near ±0.5 step. On a zero row its error is about `-0.498 * S * sum(q_w)`. The zero-exact grid removes this bias but rounds most values inside half a step to zero. Its conversion offset is about −0.001938 because of `eps`. Reconstruction and prefix correction use code 0 as the origin.

The [selector](../crates/dxcc-quant/src/grid.rs) measures the sub-step band `0 < |x| < row_absmax / 254` and the collapsed noise band `|x| < row_absmax / 1016` (a quarter of a half-step, where mid-riser error exceeds mid-tread error by at least 4x because `E_sym(u) - E_zex(u) = delta * (delta / 4 - |u|)`). Sign balance is the smaller sign count divided by the nonzero count, computed overall and in the band. `unit_mse_ratio` is `MSE(SymmetricUnit) / MSE(ZeroExactUnit)` under the device FP24 converter on row-normalized nonzero inputs.

1. Choose zero-exact if any nonzero row has at least 98% of entries inside the collapsed noise band `|x| < row_absmax / 1016`, where an extreme outlier would cause mid-riser quantization to inflate nearly every channel.
2. Preserve signed inputs if at least 25% of entries are in the sub-step band and both sign balances reach 25%, either across the tensor or on **any one row** whose in-band mean magnitude is at least `row_absmax / 1016`. A rare chat token can fall outside the reported 90th percentile.
3. Otherwise choose zero-exact if at least 25% of entries are exactly zero, either sign supplies at most 14% of nonzeros or 20% of absolute magnitude, sign balance is at most 18% with `unit_mse_ratio >= 1.10`, or the shorter side of the observed range is at most 35% of the longer side. The magnitude and MSE-ratio checks catch GELU and sparse-positive outputs without flipping balanced signed layers.
4. Default to the signed grid. A lower average calibration error alone cannot switch a balanced signed layer to zero-exact. On Qwen3-0.6B, changing every graph to zero-exact improved WikiText-2 KL by 8 to 9% while token-by-token chat KL rose 46%.

With `--plus`, every nonzero row reaches magnitude 1 after channel scaling and normalization. `auto`, `symmetric` and `zero-exact` set `clip = 1` and cover both endpoints. A range of ±0.95 clips every such row. A range of `[-0.68, 1]` clips negative peaks even if calibration saw only positive peaks.

Raw linear and convolution inputs keep the calibrated interval `[lo, hi]` in their original units. The signed choice preserves that interval. Forced symmetric uses ±`max(|lo|, |hi|)`. The zero-exact choice fixes the offset at 0 and uses `max(-lo/128, hi/127) + eps` to cover both ends.

```sh
dxcc compile layer.onnx --calib x.npy --input-grid auto --report q.json -o layer.dxnn
dxcc compile layer.onnx --calib x.npy --plus plus --input-grid auto --scales host.json -o row.dxnn
dxcc input-grid scaled.npy --normalized --existing-range -0.95,0.95 --policy auto --json
```

`input-grid` treats the last axis as channels and defaults to `auto`. For a `--plus` comparison, supply rows multiplied by the exported `in_scale`. `--normalized` divides each nonzero row by its absmax. Omit it for raw inputs and flatten each convolution sample into one row.

`--json`, `--report` and `--scales` record `input_grid`, `grid_reason`, the chosen range, conversion constants and `stats`. The reported `clip_fraction` counts entries outside `stats.clip_range` before selection. For the standalone command this defaults to `[-1, 1]`.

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

`compile --plus` calibrates one projection group at a time. The `rtn` and `search` variants round weights, while `gptq` and `plus` apply GPTQ. With `calibrated`, `search` and `plus` search smoothing exponents from 0.0 to 0.8 and clips of 1.0, 0.95, 0.90 and 0.85. The graph folds the chosen clip into the conversion. With `auto`, the [per-group quantizer](../crates/dxcc-quant/src/plus.rs) checks every scaled row for each smoothing candidate before ranking candidates by sampled output error. Search and GPTQ use FP24 input conversion on the selected grid. The host applies the [exported scales](../crates/dxcc/src/main.rs) for every token.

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

`dxcc pack --bits auto` selects the smallest storable width per tile. An explicit width requires that the code range and tile byte alignment fit. `pack` changes storage and preserves integer codes, so quantize on the target grid beforehand. Compare with the same codes stored as INT8 to test packing independently of quantization. Compact packing shrinks the weight section when the intervening data can move. In-place packing shrinks the fetches while keeping the section size. Packed output matched its INT8-stored controls on silicon. The [packer](../crates/dxcc-target/src/m1a_pack.rs) implements the relocation and width rules.

The fused FFN matched its INT8 control at W4 and W6. The W2 probe produced all-zero outputs, so parity for nonzero W2 outputs remains open.

## What to calibrate and test

Use real projection activations from the intended workload, including the input to each nonlinear block. The shipped Qwen3 and LFM3 pack builders default to 48 WikiText training sequences of length 512. The project evaluated different data, including WikiText-2 test blocks and chat prompts. On real activation rows, calibrating for one distribution can make the other worse. For example, the WikiText-calibrated Qwen3-0.6B pack gave WikiText KL 0.0146 and chat KL 0.0438. The DX-COM pack measured 0.0446 and 0.0314 on the same evaluations. For vision, keep calibration images disjoint from the held-out images used for top-1 or mAP. See [the pack scripts](../tools/llm/qwen3_plus.py) and [the benchmark traces](../BENCHMARKS.md#llm-packs).

- Large gated activations can exceed a fused graph's static range and saturate its INT8 planes. Enlarging the range reduces clipping but coarsens the main plane's step. The FFN preparation code defaults to twice the largest observed magnitude for the input and gated product. On 256 rows from Qwen3-0.6B layer 2, the measured cosine to FP32 of the down projection went from `-0.016` with one static grid to `0.995` with host absmax rescaling. Compare both the product and its packed input planes against held-out activations. See [the FFN prep code](../tools/llm/ffn2.py).
- There is also a conversion-size limit. A 128-row FFN's second plane was wrong in a silicon probe with a quantizer and dequantizer spanning 32768 values per command. Splitting those conversions into 16384-value chunks fixed the mismatch. Use stage outputs to distinguish shape-dependent conversion failures from saturation.
- Weight-width sensitivity varies across layers and projections. The LFM3-1.7B emulator measured WikiText/chat KL of 0.046/0.040 at W6, 0.080/0.081 at a 5.22-bit mix, and 0.308/0.314 at W4 throughout. This mix assigns widths using the KL change of one projection group at a time, then scores the full combined model. Measure held-out logits and greedy answers before selecting a mix, and confirm the selected graphs on silicon. See [the per-group width study](../BENCHMARKS.md#widths-per-projection-group).
