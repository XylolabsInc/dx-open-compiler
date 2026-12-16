# LLM graphs

Host code owns embeddings, normalization, RoPE, KV-cache attention, residual state, and sampling; DX-M1 runs per-layer projections (`qkv`, `o`, `mlp_in`, `mlp_out`, or LFM3 `operator_in`/`operator_out`) and sharded LM heads ([runtime pack layouts](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#pack-layouts)). Fused FFN and ShortConv graphs replace their split pairs.

[`qwen3_plus.py`](../tools/llm/qwen3_plus.py) and [`lfm3_plus.py`](../tools/llm/lfm3_plus.py) calibrate in layer order under modeled device arithmetic, call `dxcc compile --plus`, write ordered host scales, and optionally score logits ([quantization-and-calibration.md](quantization-and-calibration.md)):

```sh
python3 tools/llm/qwen3_plus.py build --model qwen3-snapshot \
  --wiki-train wiki.train.tokens --wiki-test wiki.test.tokens \
  --dxcc "$DXCC" --out qwen3-build
```

## Fused decode

`dxcc ffn2` ([`ffn2.py`](../tools/llm/ffn2.py), [`m1a_graph.rs`](../crates/dxcc-target/src/m1a_graph.rs)) runs `down(SiLU(gate(x)) * up(x))` in one graph using two INT8 input planes (`y_hi + y_lo / k`, default `k = 256`) at both projections, with SiLU piecewise-fitted to gate activations weighted by squared `up` magnitude. `ffn2.py prep` reads FP32 `W13` `[2F, D]`, `W2` `[D, F]`, and `Xcal` `[tokens, D]`, writing `q13.npy`, `q2.npy`, prefix scales, `silu.npy`, and `ffn2.json` (`--device-split` accepts one FP32 input row; `--until` dumps a single stage; use [`wq.py`](quantization-and-calibration.md#packed-weight-grids) + `--bits` for packed grids):

```sh
python3 tools/llm/ffn2.py prep --w13 W13.npy --w2 W2.npy --xcal Xcal.npy --device-split --out prepared
dxcc ffn2 prepared --device-split -o l00_ffn.dxnn
dxcc validate l00_ffn.dxnn
python3 tools/llm/ffn2.py emulate --dir prepared --w13 W13.npy --w2 W2.npy --x Xeval.npy
```

`dxcc sconv` ([`sconv.py`](../tools/llm/sconv.py)) fuses LFM3 ShortConv with two-plane `in_proj`/`out_proj` and FP32 7-tap conv: input `[x | six earlier B*x rows]`, output `[y | B*x]`. All 13 LFM3-1.7B silicon graphs matched host within `6e-6` (`y`) and `3e-5` (state).

## Three ways to split a projection or block

| Split | What is sliced | How to combine |
| --- | --- | --- |
| `compile --plus --split N` | Output rows of one linear projection (e.g. LM head) | Concatenate in shard order with matching host scales |
| `down_split` in `ffn2.json` | Down-projection K inside one fused graph | Add partial sums on device (down bias on first K slice) |
| `lXX_ffn_tT_J.dxnn` | Intermediate FFN channels across T graphs (64-channel cuts) | Same input to all slices; host sums FP32 partials in J order (down bias on slice 0) |

First two contracts live in [`main.rs`](../crates/dxcc/src/main.rs) and [`m1a_graph.rs`](../crates/dxcc-target/src/m1a_graph.rs); the third follows the [LFM3 runtime loader](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/crates/dx-llm/src/lfm3.rs#L669-L701) (keep `l00_ffn.dxnn` present and set `LFM3_TILE_SPEC=ffn:T`).

On DX-M1, cutting the 7680-wide LFM3 down projection into two K slices of 3840 enabled double-buffered tiling and cut layer-0 fused block device time from 1.310 ms (1.422 ms wall) to 1.204 ms (1.315 ms wall), with all 24 layers within `5e-4` of the host model. Packed W6 silicon parity: 37 GPTQ LFM3-1.7B decode graphs (24 two-plane FFNs + 13 in-place ShortConv) matched host models within `1.1e-3` (min per-row cosine `0.9999997`), a layer-5 block with large random biases matched within `4.6e-5`, and 120 128-token W6 prefill FFN slices (48 two-way + 72 three-way, `dxcc ffn2 --rows 128`) matched within `4.9e-4` (min cosine `0.9999994`; 512- and 640-channel chunks byte-identical). Decode FFN slicing is off by default and has no silicon parity run.

## Prefill graphs

Dense packs use 16-row `pXX_{qkv,o,mlp_in,mlp_out}` graphs + optional `balanced_prefill.f32`, swapping prefill and decode banks when memory requires ([runtime LLM docs](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#llm-decoding)).

`dxcc ffn2 prepared --rows 128 -o ffn-prefill.dxnn` builds 128-row fused prefill FFN (`ffn2.py inputs --rows 128`): `FORMATTED` input `[1, D, 2, M]` in `[D/64][2M][64]` order (high planes then low planes per block), FP32 output `[1, D, 1, M]` (`--raw-io` flattens to raw FP32). LFM3 uses `pXX_ffn_tT_J` + `pffn_manifest.json` ([pack layouts](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#pack-layouts), [FORMAT.md](../FORMAT.md#4c-many-pixels)).

## Outliers

Standalone dense down projections move top-`k` scaled channels to host BF16 (`outlier_k.txt`, `down_wt.bf16`), zeroing them on NPU. Fused FFNs lack a host boundary and depend on fitted ranges + two-plane inputs; keep an unfused reference on outlier-heavy layers ([`dense.rs`](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/crates/dx-llm/src/dense.rs#L12-L27), [BENCHMARKS.md](../BENCHMARKS.md#linear-chains-in-one-graph)).
