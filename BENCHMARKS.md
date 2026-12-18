<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Benchmarks

Host: AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). Accelerator: DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) (Rust). KL and top-1 compare token-by-token logits to FP32 on WikiText-2 (8 x 512 tokens) and 8 chat prompts (16 generated tokens each).

## LLM packs

Qwen3-0.6B (`tools/llm/qwen3_plus.py`):

| Pack | WikiText-2 KL | top-1 | Chat KL | top-1 |
| --- | ---: | ---: | ---: | ---: |
| dxcc, per-group quantizer, WikiText calibration | 0.0146 | 93.4% | 0.0438 | 89.7% |
| DX-COM ([Xylolabs/Qwen3-0.6B-DEEPX](https://huggingface.co/Xylolabs/Qwen3-0.6B-DEEPX)) | 0.0446 | 88.4% | 0.0314 | 92.9% |
| llama.cpp Q4_K_M weights, FP32 activations | 0.117 | 83.3% | 0.266 | 83.3% |

LFM3-1.7B (`tools/llm/lfm3_plus.py`, whole-pack series under the standard LFM3 runtime build):

| Pack | WikiText-2 KL | top-1 | Chat KL | top-1 |
| --- | ---: | ---: | ---: | ---: |
| dxcc, per-group quantizer, WikiText calibration | 0.0268 | 91.0% | 0.0655 | 84.8% |
| DX-COM, chat calibration ([Xylolabs/LFM3-1.7B-DEEPX](https://huggingface.co/Xylolabs/LFM3-1.7B-DEEPX)) | 0.0480 | 88.6% | 0.0236 | 92.1% |

Identical command streams yield identical decode speeds: 28.0 vs 28.2 ms per token (Qwen3-0.6B) and 56.7 ms (LFM3-1.7B), mean of five alternating pairs of 128 tokens. The fused-graph series below re-traced the same deployed DX-COM LFM3-1.7B pack under the prototype fused-mode runtime build and measured 0.0488 / 88.4% Wiki and 0.0264 / 90.1% chat.

## Linear chains in one graph

FFN down-projection per-row cosine to FP32 on 256 WikiText tokens/layer (`tools/experiments/ffn_rescale.py`; silicon and host model agree to 6 digits, 99.4% to 99.9% bit-equal):

| Layer | One static range | Per-token RMS | Host absmax |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B layer 2 | -0.016 | 0.991 | 0.995 |
| Qwen3-0.6B layer 14 | 0.957 | 0.993 | 0.998 |
| LFM3-1.7B layer 1 | 0.973 | 0.997 | 0.999 |

Token peaks reach 12 to 60 times RMS, breaking a single static range. `dxcc ffn2` (`tools/llm/ffn2.py`) splits each projection input into two INT8 planes in one graph (302 LFM3-1.7B activation rows/layer; device matches host model within 0.0017 at outputs up to 15):

| LFM3-1.7B layer | Two-plane graph on the DX-M1 | Two graphs, host rescale |
| --- | ---: | ---: |
| 0 | 0.99989 | 0.99942 |
| 12 | 0.99971 | 0.99946 |
| 23 | 0.99975 | 0.99914 |

A fitted SiLU table raises these to 0.99992, 0.99980, and 0.99977 on silicon (exact SiLU: 0.99993, 0.99981, 0.99978); unfitted 6-digit silicon cosines are 0.999891, 0.999709, and 0.999750 (3 of 122880 plane values differ by 1 unit). Device-side input splits match host splits (gate/up stage within 0.05 at outputs near 100; layers 0, 12, and 23 over 302 rows within 1e-3; all 24 layers over 8 rows within 5e-4).

All 24 LFM3-1.7B FFNs fused (device-side split; rest from deployed DX-COM pack; prototype fused-mode runtime build, five alternating 128-token pairs):

| LFM3-1.7B feed-forward blocks | WikiText-2 KL | top-1 | Chat KL | top-1 | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two-plane graphs, one call per layer | 0.0283 | 91.6% | 0.0092 | 97.7% | 54.3 ms |
| Deployed gate/up and down graphs, host SiLU and rescale (fused-mode build) | 0.0488 | 88.4% | 0.0264 | 90.1% | 56.0 ms |

Per-block call on driver 3.1.0 (five alternating pairs of 300 calls): 1.40 ms wall (1.396 ms; 1.32 ms / 1.317 ms device) vs 0.87 + 0.57 = 1.44 ms (0.866 + 0.573 ms wall; 1.27 ms / 0.773 + 0.493 ms device) before host SiLU and rescale.

Adding all 13 fused ShortConv graphs (`dxcc sconv`, `tools/llm/sconv.py`; 6 prior `B*x` rows from host; 8 rows/layer cosine 0.99982 to 0.99996):

| LFM3-1.7B | WikiText-2 KL | top-1 | Chat KL | top-1 | Decode | Calls per token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fused feed-forward (down projection in two K slices) and ShortConv graphs | 0.0180 | 93.0% | 0.0075 | 94.4% | 51.2 ms | 59 + head |
| Fused feed-forward and ShortConv graphs | 0.0182 | 93.0% | 0.0071 | 96.4% | 53.8 ms | 59 + head |
| Fused feed-forward graphs | 0.0283 | 91.6% | 0.0092 | 97.7% | 54.4 ms | 72 + head |
| Deployed graphs (fused-mode build) | 0.0488 | 88.4% | 0.0264 | 90.1% | 56.0 ms | 96 + head |

Mean of five alternating 128-token rounds (third row from earlier series). Splitting the 7680-wide down projection into two slices of 3840 (`down_split` in `ffn2.json`; all 24 layers within 5e-4 of host model) enables double buffering and cuts layer-0 block time from 1.31 ms (1.422 ms wall) to 1.20 ms (1.315 ms wall). Fastest stack per-token breakdown: layer device 37.7 ms (38.0 ms deployed), LM head 6.5 ms, host/gap 6.7 ms (11.1 ms deployed).

Qwen3-0.6B (all 28 FFNs fused, 1 slice since 3072 already double-buffers; each layer within 0.0045 of host model on 8 rows):

| Qwen3-0.6B | WikiText-2 KL | top-1 | Chat KL | top-1 | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fused feed-forward graphs | 0.0138 | 92.3% | 0.0125 | 97.4% | 25.4 ms |
| DX-COM pack | 0.0446 | 88.4% | 0.0314 | 92.9% | 27.9 ms |

## Prefill feed-forward block

`dxcc ffn2 --rows 128` moves 512 KB in (both INT8 planes) + 1 MB out = 1.5 MB vs 13.25 MB for DX-COM separate graphs (7680-wide intermediate). LFM3-1.7B layer 5 (INT8, two frames of 128 rows, driver 3.2.2):

| 128 rows, one core | Device time | Transfer per call | Per-row cosine to FP32 (min) |
| --- | ---: | ---: | ---: |
| Two-plane block, one graph | 10.77 ms | 1.5 MB | 0.99954 |
| DX-COM gate/up and down graphs (5 output-channel tiles) | 4.80 ms | 13.25 MB | |

Two planes double multiplies vs single-plane graphs (`FORMAT.md` section 4c tiling). Chunking FFN width at 512 channels cuts `OUTPUT` from 29 to 5.0 MB and device time from 11.35 ms (3.73 ms gate/up, 2.21 ms elementwise, 5.16 ms residual/conversions/down) to 10.77 ms.

## Packed weights

All-W6 LFM3-1.7B (per-channel GPTQ; fused FFN + ShortConv + DX-COM attention/head graphs holding our weights; [FORMAT.md](FORMAT.md#3a-packed-weights)). KL and answers on module 1; 127-token decode mean on module 3 with [dxm1-open 3.2.2](https://github.com/XylolabsInc/dx-open-driver) (cool: start `< 75 C`, 73 to 84 C during round; warm: 84 to 90 C):

| LFM3-1.7B | WikiText-2 KL | Chat KL | Answers | Decode, cool | Decode, warm |
| --- | ---: | ---: | ---: | ---: | ---: |
| W6, packed: fused feed-forward and ShortConv graphs, attention, LM head | 0.0474 | 0.0360 | 8 of 8 | 41.28 ms | 42.28 ms |
| INT8: fused feed-forward and ShortConv graphs, attention, LM head | 0.0180 | 0.0075 | 7 of 8 | 48.57 ms | 53.29 ms |
| llama.cpp Q4_K_M weights, FP32 activations | 0.122 | 0.097 | 8 of 8 | | |

Answers: greedy completions of 8 prompts (EN/KO capitals & science, two arithmetic, Python, SQL; INT8 misses KO science). W6 cool = mean of 4 order-balanced rounds (41.34 ms over all 5). INT8 row is from an earlier series where W6 FFN/ShortConv + INT8 attn/head took 42.62 ms vs 43.08 ms in the W6 series. W6 device breakdown: 31.5 ms layer graphs (37.7 ms INT8), 5.2 ms LM head (6.4 ms INT8).

### Widths per projection group

Host emulator sweep (not silicon; INT8 activations, two-plane FFNs, per-channel GPTQ with chat calib). Each projection group (gate/up, down, ShortConv/attn in & out, LM head) picks 4, 6, or 8 bits to minimize single-group KL deltas at target bpw (chat-weighted weights chat KL 3x). MB per token counts weights + prefixes read per token; 384-token answer budget:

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

With single-plane DX-COM FFNs, emulation gives 0.073 / 0.080 at W6 (7 of 8 within 160 tokens) and 0.104 / 0.095 for the 5.5-bit mix. Qwen3-0.6B with two-plane FFNs gives 0.023 / 0.031 at W6 (6 of 8 answers, matching Q4_K_M at 0.117 / 0.266).

### How the weights were made

`tools/llm/wq.py` quantizes per output channel: SmoothQuant input smoothing (exponent 0.1 to 0.8 or none) chosen by RTN output error, Hessian-diagonal-weighted row clip search, activation-order GPTQ (damping 0.01, blocks of 128 columns), and calibration-mean bias correction (stored as `k / (k + 1)` times correction on two-plane graphs; input grid spans 2x calib max). Attention and LM head use GPTQ on the same grids with per-token host absmax scaling (`dxcc compile --plus`). `dxcc ffn2 --bits`, `dxcc sconv --bits`, and `dxcc pack` emit packed graphs with unchanged host models.
