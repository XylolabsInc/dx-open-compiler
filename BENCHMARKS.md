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

A token's largest value is 12 to 60 times its RMS, so one static range loses precision. The two-plane feed-forward graph (`dxcc ffn2`) splits each intermediate into two INT8 planes instead; on LFM3-1.7B activations its host model gives per-row cosine 0.99971 to 0.99989, against 0.99914 to 0.99946 for two graphs with a host rescale. `tools/experiments/ffn_rescale.py` reproduces the first table.
