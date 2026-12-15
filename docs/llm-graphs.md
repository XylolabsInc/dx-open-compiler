# LLM graphs

The model runs as a host loop over NPU projections. In the [runtime's dense pack](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#pack-layouts), the per-layer graphs hold QKV, attention output, gate/up and down weights. The LM head is split by vocabulary rows so its graphs can share an input and run as a group. The host owns embedding lookup, normalization, RoPE, attention and the KV cache, residual state and sampling. In LFM3 packs the operator input/output graphs implement the attention projections or surround a host ShortConv mixer. Fused feed-forward and ShortConv graphs replace their corresponding graph pairs.

`tools/llm/qwen3_plus.py` and `tools/llm/lfm3_plus.py` capture projection inputs, create ONNX projection stubs, call `dxcc compile --plus` and put the host scales in the pack's expected order. They calibrate in layer order, running the preceding groups in the modeled device arithmetic. Each script can also create evaluation IDs and score logits. The Qwen3 builder loads a local model snapshot in FP32 and reads WikiText train and test files. The LFM3 builder pairs its graphs and scales with host tensors from a matching LFM3 pack. The projection graph's input and output formulas are in [Quantization and calibration](quantization-and-calibration.md). See [the Qwen3 builder](../tools/llm/qwen3_plus.py) and [the LFM3 builder](../tools/llm/lfm3_plus.py).

```sh
python3 tools/llm/qwen3_plus.py build --model qwen3-snapshot \
  --wiki-train wiki.train.tokens --wiki-test wiki.test.tokens \
  --dxcc "$DXCC" --out qwen3-build
```

## Fused decode

The feed-forward block computes `down(SiLU(gate(x)) * up(x))`. Separate projection graphs let the host rescale the gated product for each token. A fused graph uses two INT8 planes at both projections to keep the product and residual of rounding on the device. One plane represents the main quantized value, and the other represents the residual multiplied by `k`. The projections share weights across the planes and recombine as `y_hi + y_lo / k`. The preparation tool defaults to `k = 256`. It fits the SiLU table on gate calibration values, weighted by the squared magnitude of the up values they multiply. See [the preparation and emulation code](../tools/llm/ffn2.py) and [the graph builder](../crates/dxcc-target/src/m1a_graph.rs).

For a decode block, `ffn2.py prep` takes FP32 `W13` of shape `[2F, D]` with gate rows followed by up rows, FP32 `W2` of shape `[D, F]` and samples `[tokens, D]`. It writes `q13.npy`, `q2.npy`, the associated prefix scales, `silu.npy` and `ffn2.json`. With `--device-split`, the graph receives a single FP32 input row in the calibrated input scale. Without it the caller supplies the two FP32 planes. Emulate end to end and use `--until` to expose a specific intermediate when debugging. These commands use the default INT8 grid.

```sh
python3 tools/llm/ffn2.py prep --w13 W13.npy --w2 W2.npy --xcal Xcal.npy --device-split --out prepared
dxcc ffn2 prepared --device-split -o l00_ffn.dxnn
dxcc validate l00_ffn.dxnn
python3 tools/llm/ffn2.py emulate --dir prepared --w13 W13.npy --w2 W2.npy --x Xeval.npy
```

The prep directory records the input contract used by `ffn2.py inputs` and `score`. For packed widths use `wq.py` to prepare the desired grid first, then request `--bits` when you compile. See [the FFN CLI](../crates/dxcc/src/main.rs) and [weight preparation](quantization-and-calibration.md#packed-weight-grids).

`dxcc sconv` uses the same two-plane projection idea around the LFM3 ShortConv operator. The input is `[x | six earlier B*x rows]` in tap order and the output is `[y | B*x]` for the host to update its state. The graph computes the input projection in B, C, X order, forms `B*x`, applies the seven depthwise taps, gates by C and runs the output projection. The taps remain FP32 constants. `sconv.py prep`, `inputs`, `emulate` and `score` implement that contract. On silicon, the 13 LFM3-1.7B ShortConv graphs matched the host model within `6e-6` for y and `3e-5` for the saved state. See [the ShortConv tools](../tools/llm/sconv.py) and [run S13](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

## Three ways to split a projection or block

| Split | What is sliced | How to combine |
| --- | --- | --- |
| `compile --plus --split N` | Output rows of one linear projection, such as a head | Concatenate outputs in shard order, applying the matching host scales. |
| `down_split` in `ffn2.json` | K, the input width of the down projection inside one fused graph | Compute the partial down projections and add on the device. Include the down bias on the first K slice. |
| `lXX_ffn_tT_J.dxnn` | The intermediate channels of the whole FFN across T graphs | Give each graph the same input, slice matching gate and up rows and down columns, and sum the full-width FP32 partials in J order on the host. Include the down bias on slice zero only. |

The first two contracts are in [the compiler CLI](../crates/dxcc/src/main.rs) and [the graph builder](../crates/dxcc-target/src/m1a_graph.rs). The last contract comes from the LFM3 slice experiment and the [runtime loader](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/crates/dx-llm/src/lfm3.rs#L669-L701). To build it, prepare the full block's input scales and table. Copy the matching gate/up weight rows, prefix scales and biases into each prep directory. Copy the corresponding down columns with the original per-output scales, and include the down bias on the first slice. Keep channel cuts on 64-channel boundaries. Compile each slice with `ffn2`. Keep `l00_ffn.dxnn` available for fused-mode selection and set `LFM3_TILE_SPEC=ffn:T` to select the slice set. Each slice returns the same logical feature width as the full block. Measure parallel latency by timing the grouped call end to end.

On DX-M1, cutting the 7680-wide LFM3 down projection into two K slices of 3840 made double-buffered tiling possible and reduced the fused block's device time from 1.310 ms to 1.204 ms in the paired test. With intermediate-channel splitting, 48 two-way and 72 three-way W6 decode slices matched their host models in the lab device runs. See [run S14](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules) and [packing evidence](../ORIGINS.md#our-reference-implementations).

## Prefill graphs

In the [runtime pack contract](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#llm-decoding), dense packs can use 16-row prefill graphs for `pXX_{qkv,o,mlp_in,mlp_out}`, with separate `balanced_prefill.f32` scales if needed. The host groups prompt tokens into rows, runs the batched projections and advances the causal mixer and KV state per token. Only the last prompt row needs the decode LM head for generation. Keeping prefill graphs beside decode graphs costs device memory. The runtime can swap banks for packs that need it.

For 128-row fused FFN prefill, build with `dxcc ffn2 prepared --rows 128 -o ffn-prefill.dxnn`. The host computes the two input planes with `ffn2.py inputs --rows 128`. The default graph input is `FORMATTED` with logical shape `[1, D, 2, M]` and bytes in `[D/64][2M][64]` order, high planes for all M tokens then low planes inside each channel block. Outputs are FP32 rows with logical shape `[1, D, 1, M]`. `--raw-io` describes the same bytes as flat FP32 vectors for clients that pass buffers directly. The graph streams FFN channels through its scratch space in chunks. The [LFM3 runtime](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/README.md#pack-layouts) can use `pXX_ffn_tT_J` slices with a `pffn_manifest.json` holding the input-plane parameters. See [the multi-row layouts](../FORMAT.md#4c-many-pixels) and [runs S16 and S19](../ORIGINS.md#s-runs-on-our-own-dx-m1-modules).

## Outliers

The pinned dense runtime can move the largest scaled inputs of a standalone down projection to the host. `outlier_k.txt` sets the count. The runtime zeros those activations in the NPU input and adds their dot-product contribution from `down_wt.bf16` in the host output. The fused FFN has no such host boundary and depends on its fitted range and two-plane input. Keep an unfused reference when testing a fused graph on outlier-heavy rows. See [dense runtime arithmetic](https://github.com/XylolabsInc/dx-open-runtime/blob/496a7ac46b430df06659bcd5dbdeb5c6dc9dc0e3/runtime/crates/dx-llm/src/dense.rs#L12-L27) and [the measured rescaling tests](../BENCHMARKS.md#linear-chains-in-one-graph).
