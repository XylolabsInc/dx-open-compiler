<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# LLM graphs

In a plain pack the DX-M1 runs the linear layers of each decoder layer (`qkv`, `o`, `mlp_in`, `mlp_out`, for LFM3 also `operator_in` and `operator_out`) and the LM head, split into several graphs. The host does the rest: embeddings, norms, RoPE, attention with the KV cache, and sampling. Fused graphs move more of a layer to the card. `xylo-npu-runtime` documents the [pack layouts](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/runtime-reference.md#pack-layouts).

[`qwen3_plus.py`](../tools/llm/qwen3_plus.py) and [`lfm3_plus.py`](../tools/llm/lfm3_plus.py) build a whole pack. They calibrate layer by layer with the arithmetic of the card and call `dxcc compile --plus`:

```sh
python3 tools/llm/qwen3_plus.py build --model qwen3-snapshot \
  --wiki-train wiki.train.tokens --wiki-test wiki.test.tokens \
  --dxcc "$DXCC" --out qwen3-build
```

## Fused decode

`dxcc ffn2` runs `down(SiLU(gate(x)) * up(x))` in one graph with two INT8 input planes at both projections. [`ffn2.py prep`](../tools/llm/ffn2.py) reads FP32 `W13` `[2F, D]`, `W2` `[D, F]` and calibration rows `Xcal` `[tokens, D]`, and writes the quantized weights, scales, a SiLU table and `ffn2.json`:

```sh
python3 tools/llm/ffn2.py prep --w13 W13.npy --w2 W2.npy --xcal Xcal.npy --device-split --out prepared
dxcc ffn2 prepared --device-split -o l00_ffn.dxnn
dxcc validate l00_ffn.dxnn
python3 tools/llm/ffn2.py emulate --dir prepared --w13 W13.npy --w2 W2.npy --x Xeval.npy
```

With `--device-split` the graph takes one FP32 row and splits it into planes itself. `--until` stops after a stage and outputs it. For packed weights, prepare them with [`wq.py`](quantization-and-calibration.md#packed-weight-grids) and add `--bits`.

`dxcc sconv` ([`sconv.py`](../tools/llm/sconv.py)) does the same for LFM3's ShortConv. Its input is `[x | six earlier B*x rows]`, its output `[y | B*x]`.

On layers with strong outliers, keep an unfused build for comparison. Separate down projections can move their largest channels to the host (`outlier_k.txt`, `down_wt.bf16`); fused graphs can't.

## Split a projection or block

| Split | What is cut | How the parts combine |
| --- | --- | --- |
| `compile --plus --split N` | outputs of one linear layer, such as the LM head | concatenate in shard order, each with its host scales |
| `down_split` in `ffn2.json` | inputs of the down projection inside a fused graph | the card adds the partial sums |
| `lXX_ffn_tT_J.dxnn` | intermediate channels, over T graphs | every part gets the same input and the host adds the FP32 outputs in order |

Set `down_split` to 2 for down projections wider than 6,144 inputs (LFM3-1.7B has 7,680); the block then runs about 8% faster. The third form needs `l00_ffn.dxnn` in the pack and `LFM3_TILE_SPEC=ffn:T` in the runtime. It is off by default and has not been compared with the host model on the card.

## Prefill graphs

Plain packs have 16-row graphs `pXX_{qkv,o,mlp_in,mlp_out}`, and optionally `balanced_prefill.f32`. If memory doesn't hold both sets, the runtime swaps prefill and decode graphs.

### Prefill and decode with the same weights

`dxcc linear DIR --inv I --off O -o l00_qkv.dxnn` builds the decode graph of a linear layer from `q.npy` (INT8 `[N, K]`), `s.npy` and optionally `b.npy` (FP32 `[N]`). `dxcc prefill-linear DIR --rows 16 --inv I --off O -o p00_qkv.dxnn` builds the prefill graph with FP32 input `[1, K, 1, S]` and output `[1, N, 1, S]`. Both files hold the same `WEIGHT` bytes, also after `dxcc pack` with the same bits, so a runtime can load them once. With `--two-plane K` the bias matches decode graphs with two input planes only.

| Limit | `linear` | `prefill-linear` |
| --- | --- | --- |
| `N` | any, with the exceptions below | multiple of 64, up to 32,768 |
| `K` | any | multiple of 64, up to 12,288 |
| Rows `S` | 1 | 2 to 128, with `--two-plane` 2 to 64 |

Both refuse layers whose decode tiles are wider than one scale load. `linear` also refuses some widths that are no multiple of 64, such as `K` = 6144 with `N` = 144, and above 4,096 outputs such as `K` = 1024 with `N` = 10000. Split those outputs into layers of at most 4,096.

For a fused feed-forward block, build the pair like this (`S` from 2 to 64). `--device-split` has to be on the command line:

```sh
dxcc ffn2 DIR --device-split --compact-ops -o l00_ffn2.dxnn
dxcc ffn2 DIR --device-split --compact-ops --prefill-seq 16 --two-plane-down -o p00_ffn2.dxnn
```

### INT8 input from the host

`dxcc ffn2 prepared --rows 128 -o ffn-prefill.dxnn` builds a block for rows that the host has already converted to INT8 (`ffn2.py inputs --rows 128`). The input is `FORMATTED` `[1, D, 2, M]` in the order `[D/64][2M][64]`, high planes before low planes in each block, and the output is FP32 `[1, D, 1, M]`. `--raw-io` describes both as flat FP32 vectors. LFM3 packs use `pXX_ffn_tT_J` with a `pffn_manifest.json`.

## Graphs over several layers

| Command | Graph |
| --- | --- |
| `dxcc rmsnorm` | RMSNorm of up to 4,032 values |
| `dxcc mega` (with `fused_head`, `split-a`, `split-b`) | attention `o_proj`, residuals, RMSNorm, SwiGLU block, and optionally the next QKV or the LM head |
| `dxcc conv-mega` | ShortConv (4 taps, or 1 with sums from the host), residuals, RMSNorm, SwiGLU block, and optionally the next projection |
| `dxcc lfm-chain` (with `fused_head`) | optional end of an attention block, several ShortConv layers, then the next projection or the LM head |
| `dxcc gemma4-mega` | Gemma 4 `o_proj`, GeLU block, PLE gate and up, then the next QKV or the final RMSNorm |
| `dxcc shortconv2` | ShortConv with past taps summed on the host; returns the output and `B * x_in` |
| `dxcc prefill-linear` | one linear layer over 2 to 128 rows |
| `dxcc ffn2 --prefill-seq S` | fused feed-forward block over up to 128 rows, or 64 with `--two-plane-down` |

The published LFM3-1.7B pack decodes at 24.92 tokens per second on the DX-M1. [Pack benchmark](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX/blob/2ccf9fd57de82bd1b1a42d38efbaab23dd2c95d5/BENCHMARKS.md#L34) `prefill-linear` is in the published [Llama-3.2-1B](https://huggingface.co/Xylolabs/Llama-3.2-1B-Instruct-DEEPX) and [Llama-3.2-3B](https://huggingface.co/Xylolabs/Llama-3.2-3B-Instruct-DEEPX) packs (`prefill_s16/`). `gemma4-mega` and `ffn2 --prefill-seq` have only run on the host, so compare their first outputs from the card with the simulator.

`dxcc compile` has `--k-split` (adds groups of `K` inside the graph) and `--prefill-seq S`.

### Options that change the commands

All are off by default.

| Option | Effect |
| --- | --- |
| `--compact-ops` (`ffn2`, `sconv`) | saves 7 to 9 commands per feed-forward block and 2 per ShortConv |
| `--fast-rsqrt` (`rmsnorm`, `mega`, `conv-mega`, `lfm-chain`, `gemma4-mega`) | saves 2 commands per RMSNorm |
| `--fuse-add-rms` (`mega` with `--one-plane-norm`) | runs residual add, RMSNorm and conversion without reading the sum back from DRAM |

`--fast-rsqrt` has a relative error of about 3.4e-4 for mean squares from 9.5e-7 to 1,024 (`eps` below 1e-5) or 3.8e-6 to 4,096 (`eps` from 1e-5). Above that range the output is infinite. Leave it off if activations can get there. For Llama-3.2-3B-Instruct it changes the WikiText-2 KL by 0.000003.
