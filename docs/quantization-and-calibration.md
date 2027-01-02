<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Quantization and calibration

Activations are INT8 with a scale and zero point per tensor. Weights are INT8 or packed to 7, 6, 5, 4 or 2 bits, with a scale per output channel. [FORMAT.md](../FORMAT.md#5-quantization-constants) has the formulas.

## Choosing the quantizer

| Option | Method |
| --- | --- |
| `compile --weights minmax` | rounding, INT8 range from the largest weight of each output row |
| `compile --weights mse` | clipping per row, 40 steps from 0.5 to 1 |
| `compile --weights gptq` / `gptq-mse` | [GPTQ](https://arxiv.org/abs/2210.17323) in activation order on the MinMax or MSE grid (damping 0.01, blocks of 128 columns, calibration data `[samples, K]`) |
| `compile --act minmax` / `--act p99.99` | activation range from the extremes or a percentile |
| `cnn --calib-method minmax` / `mse` / `p99.99` | the same for the images of a CNN |

For GPTQ weights in a CNN, run [`gptq_cnn.py`](../tools/cnn/gptq_cnn.py) on the float ONNX with normalized NCHW calibration images (`--bc` corrects the mean error, `--skip-first` leaves out the RGB stem).

Use calibration data like the real input, and keep it apart from the evaluation set. The Qwen3-0.6B pack calibrated on WikiText beats DX-COM's on WikiText and loses on chat ([LLM packs](../BENCHMARKS.md#llm-packs)).

## Per-projection scales

`compile --plus` calibrates one group of projections (`rtn`, `search`, `gptq` or `plus`; `search` and `plus` also try smoothing exponents from 0 to 0.8 and clips of 1.0, 0.95, 0.90 and 0.85). The host applies the scales from `--scales` to every token:

```text
scaled  = x * in_scale
gain    = max(abs(scaled))
device_input = scaled / gain
y       = device_output * gain + bias
```

Keep scales, bias and shard order together with their graphs.

### Zero on the grid

Rows scaled like this need an input range that covers `[-1, 1]`; a narrower one clips the largest entries. On the default range `[-1, 1]` an input of 0 becomes code -1. The range `[-128/127, 1]` maps 0 to code 0. With `DXCC_ZERO_EXACT=1` in the environment, `compile --plus` uses `[-clip * 128 / 127, clip]` for the graph, the GPTQ Hessian and the bias correction. Two-plane graphs always keep 0 exact.

Use the zero-exact range for graphs whose range clips and for sparse, mostly positive inputs such as those after GELU:

- SmolVLA on the card: 63 of 64 cases within tolerance with zero-exact ranges and GPTQ, against 15 of 64 with DX-COM's asymmetric ranges.
- Qwen3-0.6B: replacing 12 clipped down projections lowered the token-by-token chat KL from 0.0406 to 0.0347. Replacing all 243 graphs raised it to 0.0595.

So change one graph at a time, and check KL on the prompt path and token by token.

## Packed weight grids

[`wq.py`](../tools/llm/wq.py) quantizes the weights of fused feed-forward and ShortConv graphs per output channel, to `[-127, 127]` at 8 bits or `[-2^(b-1), 2^(b-1) - 1]` below. It smooths the input, searches the step weighted by the Hessian diagonal, and runs GPTQ and a bias correction:

```sh
python3 tools/llm/wq.py ffn --src prepared --w13 W13.npy --w2 W2.npy \
  --xcal Xcal.npy --bits 6 --bias --out prepared-w6
dxcc ffn2 prepared-w6 --device-split --bits 6 -o l00_ffn.dxnn
dxcc validate l00_ffn.dxnn
```

[`dxcc pack`](../FORMAT.md#3a-packed-weights) changes only the storage of existing integer weights. For LFM3-1.7B, 6 bits come close to INT8 and mixes down to about 5.2 bits beat Q4_K_M ([widths](../BENCHMARKS.md#widths-per-projection-group)). W4 everywhere is clearly worse. Fused feed-forward graphs with W2 have not been compared with the host model on the card.

## Mixed widths and importance matrices

More options of `compile --plus`:

| Option | Effect |
| --- | --- |
| `--bits 7/6/5/4/2` | quantizes to that width and stores the graph packed |
| `--importance imp.npy` | mean square input per channel (FP32, `K` values). Weights the step search and rescales the GPTQ Hessian |
| `--quant-meta meta.json` | adds an `imatrix` reference and a `calibration` note |

Each of them writes a [quant section](../FORMAT_EXT.md#13-quant-quantext).

```sh
dxcc compile l00_mlp_out.onnx --calib x.npy -o l00_mlp_out.dxnn --plus plus --scales l00_mlp_out.json \
  --bits 4 --importance l00_mlp_out.imp.npy --quant-meta meta.json
dxcc validate l00_mlp_out.dxnn
dxcc ext-inspect l00_mlp_out.dxnn
```

`DXCC_PLUS_CODES=PREFIX` skips the quantizer and takes `PREFIX.q.i8`, `PREFIX.S.f32`, `PREFIX.B.f32` and `PREFIX.scales.json` from an earlier build of the layer (`--tensors PREFIX --scales PREFIX.scales.json`), for example for another `--prefill-seq`. Method and input grid must be the saved ones. The host bias in the new scales file comes from the current model.

[`imatrix.py`](../tools/llm/imatrix.py) reads and writes llama.cpp importance matrices (GGUF and `.dat`), computes one from the FP32 model over a text (`compute`), and converts and compares files. Its entries map onto the projection groups: q, k and v are averaged, and so are gate and up.

[`qwen3_plus.py`](../tools/llm/qwen3_plus.py) `build` passes the options per group:

```sh
python3 tools/llm/qwen3_plus.py build --model qwen3-snapshot --wiki-train wiki.train.tokens --wiki-test wiki.test.tokens \
  --dxcc "$DXCC" --out qwen3-mixed --bits-map bits.json --imatrix imatrix.gguf
```

- `--bits-map` is a JSON file (`{"bits": {"l00_qkv": 8, ...}}` or `{"default": 6, "groups": {...}}`) or a list of `glob=width` items applied in order (`"*=6,*_mlp_out=4,head=8"`). The pack then has a `pack/quant.json`, which dx-open-runtime checks against the graphs.
- `--imatrix-out` writes the calibration inputs of the build as an importance matrix.
- `--device cuda` runs the emulated model on a GPU. The result isn't byte-identical to a CPU build, because FP32 rounding differs.
- `wq.py ffn --imp-in imp_gate_up.npy --imp-down imp_down.npy` applies importance to fused feed-forward graphs.

[`bits_search.py`](../tools/llm/bits_search.py) picks the widths. `sens` measures the KL of each group alone at 8, 6 and 4 bits, `proxy` estimates it from the weight error without compiling, and `solve` picks the widths for a budget in bits per weight, bytes or GiB:

```sh
python3 tools/llm/bits_search.py sens --model qwen3-snapshot --wiki-train wiki.train.tokens --dxcc "$DXCC" --out sens.json
python3 tools/llm/bits_search.py solve --sens sens.json --gib 1.0 --out bits.json
```

## Rotations

A rotation spreads outliers over many channels before the weights are quantized.

| Option of `qwen3_plus.py build` | What it does | Runtime |
| --- | --- | --- |
| `--rotate fold` | one block Walsh-Hadamard transform, folded into the embedding table and the weights that write and read the residual stream; the RMSNorm gammas move into the weights | any |
| `--rotate fold-signed` | the same with random signs | any |
| `--rotate search` (experimental) | a rotation per group (`quant.json` version 2) | dx-open-runtime main refuses these packs |
| `--rotate-down search` | also rotates the input of the down projection, with extra W2 graphs `rot<W>_b<B>.dxnn` that cost NPU time on every token (`quant.json` version 3) | only with the down rotation |

`--rotate-down search` goes on top of `--rotate fold` and doesn't work with `--imatrix`. It searches block sizes up to `--down-block-max` (2048) per layer; `--down-graph` sets the channels per rotation graph (2048). The runtime sends the product as two INT8 planes, `hi = rint(v)` and `lo = rint(256 (v - hi))` with `v = 127 x / max|x|`, and combines `(y_hi - B) + (y_lo - B) / 256`, where `B` is the graph's output for code 0.

Use a fresh `--out` folder whenever you change rotation options, since later layers keep the calibration of the earlier run.

## Activation ranges in fused graphs

`ffn2.py` takes twice the largest calibrated magnitude as input range. A static range with one plane fails on layers with large outliers (cosine -0.016 for the down projection of Qwen3-0.6B layer 2), so fused graphs use two planes, and separate graphs scale each token on the host.

## Which weight width to use

Start with 6 bits. Results on Qwen3-1.7B with GPTQ, one scale per output channel and the folded rotation, as KL divergence from the FP32 model (lower is better), computed with the compiler's emulator:

| Weights | WikiText-2 | Chat | Held-out chat |
| --- | ---: | ---: | ---: |
| 4 bits | 0.184 | 0.135 | 0.181 |
| 5 bits | 0.095 | 0.055 | 0.083 |
| 6 bits | 0.057 | 0.022 | 0.052 |
| 7 bits | 0.047 | 0.020 | 0.042 |
| 8 bits | 0.047 | 0.019 | 0.040 |
| 6 bits, two activation planes in the feed-forward block | 0.026 | 0.011 | 0.021 |

llama.cpp's Q4_K_M, at 5.12 bits per weight with FP32 activations, scores 0.111, 0.183 and 0.115. With 2-bit weights the models we tried break.

Whole Qwen3-1.7B packs on the card:

| Pack | KL, WikiText-2 | Top-1 agreement |
| --- | ---: | ---: |
| 6 bits | 0.0796 | 87.7% |
| 6 bits, folded rotation | 0.0542 | 90.5% |
| 5.0 bits on average, folded rotation | 0.0886 | 87.3% |

For a new model:

1. Use 6 bits, GPTQ and the folded rotation. The rotation is applied when the weights are prepared and costs no time on the card.
2. Use two activation planes wherever the graph allows it.
3. If the model does not fit in 3.92 GiB, move the least sensitive projections to 5 bits, then to 4. Going from 6 to 4 bits saves memory but little time.
4. Prefer 5 bits with one scale per output channel over 4 bits with a scale per 64 inputs: the size is the same, and it is faster and more accurate.
5. Check answers as well as KL below 6 bits. On 33 short questions the 6-bit pack answered 29 correctly, like FP32, and packs of 5.0 to 5.5 bits 22 to 26.
