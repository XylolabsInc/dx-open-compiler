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
