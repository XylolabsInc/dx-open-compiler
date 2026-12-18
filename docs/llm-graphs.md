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

On DX-M1, cutting the 7680-wide LFM3 down projection into two K slices of 3840 enabled double-buffered tiling and cut layer-0 fused block device time from 1.310 ms (1.422 ms wall) to 1.204 ms (1.315 ms wall), with all 24 layers within `5e-4` of the host model.

Packed W6 silicon parity:

- 37 GPTQ LFM3-1.7B decode graphs (24 two-plane FFNs + 13 in-place ShortConv) matched host models within `1.1e-3` (min per-row cosine `0.9999997`).
- A layer-5 block with large random biases matched within `4.6e-5`.
- 120 128-token W6 prefill FFN slices (48 two-way + 72 three-way, `dxcc ffn2 --rows 128`) matched within `4.9e-4` (min cosine `0.9999994`; 512- and 640-channel chunks byte-identical).

Decode FFN slicing is off by default and has no silicon parity run.

## Prefill graphs

Dense packs use 16-row `pXX_{qkv,o,mlp_in,mlp_out}` graphs + optional `balanced_prefill.f32`, swapping prefill and decode banks when memory requires ([runtime LLM docs](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#llm-decoding)).

`dxcc ffn2 prepared --rows 128 -o ffn-prefill.dxnn` builds 128-row fused prefill FFN (`ffn2.py inputs --rows 128`): `FORMATTED` input `[1, D, 2, M]` in `[D/64][2M][64]` order (high planes then low planes per block), FP32 output `[1, D, 1, M]` (`--raw-io` flattens to raw FP32). LFM3 uses `pXX_ffn_tT_J` + `pffn_manifest.json` ([pack layouts](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#pack-layouts), [FORMAT.md](../FORMAT.md#4c-many-pixels)).

## Outliers

Standalone dense down projections move top-`k` scaled channels to host BF16 (`outlier_k.txt`, `down_wt.bf16`), zeroing them on NPU. Fused FFNs lack a host boundary and depend on fitted ranges and two-plane inputs, so keep an unfused reference on outlier-heavy layers ([`dense.rs`](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/crates/dx-llm/src/dense.rs#L12-L27), [BENCHMARKS.md](../BENCHMARKS.md#linear-chains-in-one-graph)).

## Multi-layer decode, chain, and prefill emitters

These subcommands emit native SRAM RMSNorm and multi-layer fused decode/prefill graphs (`dxcc rmsnorm`, `dxcc mega`, `dxcc conv-mega`, `dxcc lfm-chain`, `dxcc gemma4-mega`, `dxcc shortconv2`, `dxcc ffn2 --prefill-seq S`, and `dxcc compile --k-split` / `--prefill-seq S`).

| Emitter | Graph scope | Silicon parity status |
| --- | --- | --- |
| `dxcc rmsnorm` | Standalone SRAM RMSNorm (`--fast-rsqrt` optional) | No per-graph parity record (`m1a_check` + host command replay) |
| `dxcc mega` (incl. `fused_head`, `split-a`/`split-b`) | Attention `o_proj`, residuals, RMSNorm, SwiGLU FFN, optional next QKV or LM head | No per-graph parity record; end-to-end LFM3 lfm-chain KL 0.0315 / 22.27 tok/s published |
| `dxcc conv-mega` | 4-tap or pre-summed 1-tap ShortConv, residuals, RMSNorm, SwiGLU FFN, optional next projection | No per-graph parity record; end-to-end LFM3 lfm-chain KL 0.0315 / 22.27 tok/s published |
| `dxcc lfm-chain` (incl. `fused_head`) | Optional attention post-block + K consecutive ShortConv+FFN blocks + next projection or LM head | No per-graph parity record; end-to-end LFM3 lfm-chain KL 0.0315 / 22.27 tok/s published |
| `dxcc gemma4-mega` | Gemma 4 post-attention `o_proj`, GeLU FFN, PLE gate/up, next QKV or final RMSNorm | No per-graph parity record (`m1a_check` + host command replay) |
| `dxcc shortconv2` | ShortConv with host-summed past taps returning output + current `B * x_in` | No per-graph parity record; end-to-end LFM3 lfm-chain KL 0.0315 / 22.27 tok/s published |
| `dxcc ffn2 --prefill-seq S` | Batched `[1, D, 1, S]` fused FFN (`S <= 128`, or `S <= 64` with `--two-plane-down`) | No per-graph parity record (`m1a_check` + host command replay) |

Three opt-in CLI flags alter the emitted command stream (all default to off; see [FORMAT.md](../FORMAT.md#4b-graphs-of-several-layers)):

- `--compact-ops` (`ffn2`, `sconv`): opts into scaled binary add, SRAM `0x8080` `SiLU * up` multiply, and free-list arena compaction (saving 7-9 commands on two-plane FFN and 2 commands on ShortConv). Off by default so standalone `ffn2` and `sconv` decode graphs preserve `main`'s shipped emission byte-for-byte.
- `--fast-rsqrt` (`rmsnorm`, `mega`, `conv-mega`, `lfm-chain`, `gemma4-mega`): replaces the default 3-table PWL reciprocal square root seed + 1-step Newton update (6 SRAM commands per RMSNorm) with a 1-table PWL seed + 1-step Newton update (4 SRAM commands, saving 2 commands per RMSNorm). Covers variances `[9.5e-7, 1024]` (`eps < 1e-5`) or `[3.8e-6, 4096]` (`eps >= 1e-5`) to `~3.4e-4` relative error; outside that variance range the 1-table seed saturates, so keep it off when activations can fall outside those bounds. In end-to-end Llama-3.2-3B-Instruct evaluation, it shifted WikiText-2 KL by `+0.000003` with `512/512` top-1 agreement against the 3-table emitter.
- `--fuse-add-rms` (`mega` with `--one-plane-norm`): merges residual `Add`, `OUTPUT` DRAM store of the residual sum, `RMSNorm`, and INT8 quantization into one SRAM layer (`add_rmsnorm_quant`), skipping the DRAM re-read of the residual sum. Matches separate `Add` + `rmsnorm_quant` in host command replay (no per-graph parity record).
