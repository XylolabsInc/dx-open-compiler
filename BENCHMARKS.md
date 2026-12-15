# Benchmarks

All runs on a DEEPX DX-M1 with [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) (Rust build). KL and top-1 compare each token's logits with the FP32 model, traced token by token on WikiText-2 (8 x 512 tokens) and 8 chat prompts with 16 generated tokens each.

## LLM packs

Qwen3-0.6B (`tools/llm/qwen3_plus.py`):

| Pack | WikiText-2 KL | top-1 | Chat KL | top-1 |
| --- | ---: | ---: | ---: | ---: |
| dxcc, per-group quantizer, WikiText calibration | 0.0146 | 93.4% | 0.0438 | 89.7% |
| DX-COM ([Xylolabs/Qwen3-0.6B-DX-M1](https://huggingface.co/Xylolabs/Qwen3-0.6B-DX-M1)) | 0.0446 | 88.4% | 0.0314 | 92.9% |
| llama.cpp Q4_K_M weights, FP32 activations | 0.117 | 83.3% | 0.266 | 83.3% |

LFM3-1.7B (`tools/llm/lfm3_plus.py`):

| Pack | WikiText-2 KL | top-1 | Chat KL | top-1 |
| --- | ---: | ---: | ---: | ---: |
| dxcc, per-group quantizer, WikiText calibration | 0.0268 | 91.0% | 0.0655 | 84.8% |
| DX-COM, chat calibration ([Xylolabs/LFM3-1.7B-DX-M1](https://huggingface.co/Xylolabs/LFM3-1.7B-DX-M1)) | 0.0480 | 88.6% | 0.0236 | 92.1% |

Both compilers emit the same command streams, so decode speed is the same: 28.0 and 28.2 ms per token for Qwen3-0.6B, 56.7 ms for LFM3-1.7B (five alternating pairs of 128 tokens). Each pack does best on the data it was calibrated on.

## Linear chains in one graph

Per-row cosine to FP32 of an FFN down projection with real activations, when its input stays on the NPU with one static INT8 range, with a per-token RMS normalization, and with a per-token absmax rescale on the host (two graphs):

| Layer | One static range | Per-token RMS | Host absmax |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B layer 2 | -0.016 | 0.991 | 0.995 |
| Qwen3-0.6B layer 14 | 0.957 | 0.993 | 0.998 |
| LFM3-1.7B layer 1 | 0.973 | 0.997 | 0.999 |

A token's largest value is 12 to 60 times its RMS, so one static range loses precision. The two-plane feed-forward graph (`dxcc ffn2`, `tools/llm/ffn2.py`) instead splits the input of each linear layer into two INT8 planes and keeps the whole block in one graph. On 302 rows of LFM3-1.7B activations per layer, per-row cosine to FP32 of the block output:

| LFM3-1.7B layer | Two-plane graph on the DX-M1 | Two graphs, host rescale |
| --- | ---: | ---: |
| 0 | 0.99989 | 0.99942 |
| 12 | 0.99971 | 0.99946 |
| 23 | 0.99975 | 0.99914 |

The device output matches the graph's host model (largest difference 0.0017 at outputs up to 15). A SiLU table fitted to the calibration gate values raises the three layers to 0.99992, 0.99980 and 0.99977 on the device (an exact SiLU would give 0.99993, 0.99981 and 0.99978), and splitting the input into its planes on the device instead of the host gives the same values.

With all 24 LFM3-1.7B feed-forward blocks as two-plane graphs (the input split on the device, everything else from the deployed DX-COM pack, a prototype fused mode in dx-open-runtime), traced as above:

| LFM3-1.7B feed-forward blocks | WikiText-2 KL | top-1 | Chat KL | top-1 | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two-plane graphs, one call per layer | 0.0283 | 91.6% | 0.0092 | 97.7% | 54.3 ms |
| Deployed gate/up and down graphs, host SiLU and rescale | 0.0488 | 88.4% | 0.0264 | 90.1% | 56.0 ms |

Decode time per token is the mean of five alternating pairs of 128 tokens with the same runtime build. One fused block takes 1.40 ms per call (1.32 ms on the device), against 0.87 + 0.57 = 1.44 ms for the two graphs of the deployed pack (1.27 ms on the device) before the host's SiLU and rescale between them; five alternating pairs of 300 calls each. `tools/experiments/ffn_rescale.py` reproduces the first table.

The 13 ShortConv operators then run as one graph each as well (`dxcc sconv`, `tools/llm/sconv.py`): in_proj and out_proj on two INT8 planes, the gating products and the seven conv taps in FP32 on the device, the six earlier B*x rows passed in by the host. Per-row cosine to FP32 of the operator output over 8 rows per layer is 0.99982 to 0.99996, and the device matches the host model. With both kinds of fused graphs:

| LFM3-1.7B | WikiText-2 KL | top-1 | Chat KL | top-1 | Decode | Calls per token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fused feed-forward (down projection in two K slices) and ShortConv graphs | 0.0180 | 93.0% | 0.0075 | 94.4% | 51.2 ms | 59 + head |
| Fused feed-forward and ShortConv graphs | 0.0182 | 93.0% | 0.0071 | 96.4% | 53.8 ms | 59 + head |
| Fused feed-forward graphs | 0.0283 | 91.6% | 0.0092 | 97.7% | 54.4 ms | 72 + head |
| Deployed graphs | 0.0488 | 88.4% | 0.0264 | 90.1% | 56.0 ms | 96 + head |

Decode is the mean of five alternating rounds of 128 tokens with one runtime build (the third row from an earlier series). The down projection reads 7680 values, too wide for double-buffered tiles; cut into two slices of 3840 (`down_split` in `ffn2.json`), one fused block takes 1.20 ms on the device instead of 1.31 ms. Per token, the fastest stack spends 37.7 ms in the device's own timing of the layer graphs (38.0 ms deployed), 6.5 ms in the LM head and 6.7 ms between calls (11.1 ms deployed).

Qwen3-0.6B with its 28 feed-forward blocks as two-plane graphs (one slice; its 3072-wide down projection already tiles double-buffered) and everything else from the DX-COM pack, traced and timed the same way:

| Qwen3-0.6B | WikiText-2 KL | top-1 | Chat KL | top-1 | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fused feed-forward graphs | 0.0138 | 92.3% | 0.0125 | 97.4% | 25.4 ms |
| DX-COM pack | 0.0446 | 88.4% | 0.0314 | 92.9% | 27.9 ms |

## Prefill feed-forward block

`dxcc ffn2 --rows 128` builds the same two-plane block over 128 tokens per call. The host writes both INT8 planes of each token (512 KB per call) and reads back the block output (1 MB); DX-COM's separate gate/up and down graphs over 128 rows move 13.25 MB, most of it the 7680-wide intermediate. On LFM3-1.7B layer 5 with INT8 weights, two frames of 128 activation rows (driver 3.2.2):

| 128 rows, one core | Device time | Transfer per call | Per-row cosine to FP32 (min) |
| --- | ---: | ---: | ---: |
| Two-plane block, one graph | 10.77 ms | 1.5 MB | 0.99954 |
| DX-COM gate/up and down graphs (5 output-channel tiles) | 4.80 ms | 13.25 MB | |

The block does twice the multiplies of the single-plane graphs (both planes through both projections); its linear commands use DX-COM's many-pixel tiling (FORMAT.md section 4c). The FFN width runs in chunks of 512 channels, which keeps the graph's OUTPUT region at 5.0 MB; with whole-width rows (29 MB) the same block took 11.35 ms, of which the gate and up projections took 3.73 ms, the elementwise chain 2.21 ms and the residual, the plane conversions and the 7680-wide down projection 5.16 ms.

## Packed weights

FORMAT.md section 3a describes the 6-, 4- and 2-bit weights a DX-M1 reads, with the speed of single graphs. LFM3-1.7B with every weight at 6 bits, from GPTQ per output channel: the fused feed-forward and ShortConv graphs of the tables above, and the attention projections and the LM head, which are DX-COM's graphs of the deployed pack holding our weights. KL and answers come from traces on module 1 as above. Decode is the mean time per token over 127 generated tokens on module 3 with the [dxm1-open 3.2.2](https://github.com/XylolabsInc/dx-open-runtime/tree/main/driver) driver, in cool rounds that start once the module is below 75 C (73 to 84 C during a round) and warm rounds at 84 to 90 C:

| LFM3-1.7B | WikiText-2 KL | Chat KL | Answers | Decode, cool | Decode, warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| W6, packed: fused feed-forward and ShortConv graphs, attention, LM head | 0.0474 | 0.0360 | 8 of 8 | 41.28 ms | 42.28 ms |
| INT8: fused feed-forward and ShortConv graphs, attention, LM head | 0.0180 | 0.0075 | 7 of 8 | 48.57 ms | 53.29 ms |
| llama.cpp Q4_K_M weights, FP32 activations | 0.122 | 0.097 | 8 of 8 | | |

Answers are greedy completions of 8 prompts (capitals and a science question in English and Korean, two arithmetic problems, a Python and an SQL task) matched against expected patterns; the INT8 graphs miss the pattern of the Korean science answer. The W6 cool time is the mean of the four rounds with a balanced run order (41.34 ms over all five). The INT8 row comes from an earlier series on the same module, in which a stack with W6 feed-forward and ShortConv graphs and INT8 attention and head took 42.62 ms, against 43.08 ms in the W6 row's series. Per token, the W6 stack spends 31.5 ms of device time in the layer graphs (37.7 ms at INT8) and 5.2 ms in the LM head (6.4 ms).

### Widths per projection group

A host emulation of the device arithmetic gives the accuracy of narrower mixes before any graph is built: INT8 activations with the device's input conversion, the two-plane numerics of the fused feed-forward graphs, and GPTQ weights per output channel calibrated with chat text included. These are emulator numbers, not device runs. A mix gives each projection group (gate/up, down, ShortConv or attention input and output, LM head) 4, 6 or 8 bits, picking the widths that minimize the sum of the groups' KL increases, each found with that group alone quantized, at the target bits per weight; the chat-weighted mixes count the chat KL three times. MB per token counts the weight and prefix bytes the NPU reads for one token, and answers may take 384 tokens, since LFM3-1.7B reasons before it answers.

| LFM3-1.7B weights | Bits per weight | MB per token | WikiText-2 KL | Chat KL | Answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8 | 8.00 | 1734 | 0.016 | 0.0075 | 8 of 8 |
| W6 | 6.00 | 1302 | 0.046 | 0.040 | 8 of 8 |
| 5.5-bit mix | 5.47 | 1188 | 0.067 | 0.067 | 8 of 8 |
| 5.2-bit mix, chat-weighted (41% of the weights at 4 bits) | 5.22 | 1134 | 0.080 | 0.081 | 8 of 8 |
| 5.0-bit mix, chat-weighted | 4.99 | 1083 | 0.097 | 0.103 | 8 of 8 |
| 5.0-bit mix | 4.98 | 1081 | 0.096 | 0.130 | 8 of 8 |
| 4.75-bit mix | 4.73 | 1028 | 0.114 | 0.147 | 8 of 8 |
| W4 | 4.00 | 870 | 0.308 | 0.314 | 8 of 8 |
| llama.cpp Q4_K_M weights, FP32 activations | | | 0.122 | 0.097 | 8 of 8 |

With DX-COM's single-plane graphs for the feed-forward blocks instead, the same emulation gives 0.073 / 0.080 at W6 (7 of 8 answers within 160 tokens) and 0.104 / 0.095 for the 5.5-bit mix. For Qwen3-0.6B with two-plane feed-forward graphs it gives 0.023 / 0.031 at W6, with 6 of 8 answers as for Q4_K_M weights (0.117 / 0.266).

### How the weights were made

The feed-forward and ShortConv weights are quantized on the grid of their width, per output channel: a smoothing vector per input channel (SmoothQuant form, exponent 0.1 to 0.8 or none) chosen by the output error of round-to-nearest weights, a step per row from a clipping search weighted by the diagonal of the input Hessian, then GPTQ with activation order (damping 0.01, blocks of 128 columns), and a bias that removes the mean output error over the calibration rows. Both planes of a two-plane graph add that bias, so the stored value is the correction times k / (k + 1), and the input grid spans twice the calibration maximum. The attention and LM-head graphs take GPTQ weights on the same grids, with the host dividing each token's input by its largest value as for `dxcc compile --plus`. `tools/llm/wq.py` does this for the prep directories of `tools/llm/ffn2.py` and `tools/llm/sconv.py`; `dxcc ffn2 --bits` and `dxcc sconv --bits` then build packed graphs, and `dxcc pack` packs any compiled graph whose values lie on a narrow grid. The host models in `tools/llm` need no change, since a packed graph computes what its INT8 form computes.
