# Resident encoder export

Use CPU PyTorch, NumPy and safetensors for offline export. Build `dxcc`
and `dxcc-sim` here, and `dx_open_llm` and `dx_open_encoder` from the
matching runtime. Point DXCC_BIN and DXRT_BIN at their binary directories.
Use an empty output location. Export reads a local Transformers checkpoint.
It does not need device access or remote model code.

```sh
python tools/encoder/export.py qwen3 --model "$MODEL" --length 16 -o "$BANK"
"$DXRT_BIN/dx_open_llm" --embed --pack "$BANK" --plan
"$DXRT_BIN/dx_open_llm" --embed --pack "$BANK" --ids ids.txt --output vector.f32 --simulate "$DXCC_BIN/dxcc-sim"
python tools/encoder/test_ops.py
python tools/encoder/test_models.py
```

Use `qwen3` for Qwen3-Embedding-4B or `embeddinggemma2` for EmbeddingGemma 2
text. Supply exactly the exported number of whitespace-separated token IDs,
including any special tokens and excluding padding. Qwen3 uses causal
attention and the last valid row. EmbeddingGemma uses bidirectional attention
with alternating windows and full-span layers, per-layer projections, and a
mean over projected rows. The result is one little-endian FP32 vector.

The resident bank replaces batched prefill graphs. It uses rowwise symmetric
W6 for Qwen3 and W8 for Gemma, with dynamic A8 peaks. Export again for each
input geometry. Use `--hybrid` for the comparison path with the same projection
bank and host FP32 math around the projections. Add `--simulate PATH` to
either mode to use the simulator. Omitting it selects hardware, except for
`--plan`. Compilation and replay do not establish device parity or task quality.

## Plan format

`encoder.json` records shapes, the ordered graph list (index i names i.dxnn),
input features, and the mutable arena extent. `tables.bin` follows the arena
workspace. It holds FP16 lookup byte planes, FP32 constants, position tables
and masks. `calls.bin` records five little-endian uint32 values per launch.

| Field | Meaning |
| --- | --- |
| graph | Zero-based bank index |
| input | Workspace offset in FP32 words. Output immediately follows input |
| row | WEIGHT binding in words. Bit 31 selects the constant segment. All bits set keeps graph weights |
| selector | Zero for fixed, one-based input token position for lookup, 0xfffffffe for predictor token, 0xffffffff for frame |
| read | Returned FP32 word count. Zero keeps output resident |

Indices select rows by the bound graph's WEIGHT byte count. The runtime
validates extents, graph I/O, selectors, terminal reads and total memory
before opening the device. One invocation processes one example. The
compiler uses scratch lifetimes scoped to a block and keeps each head's
K/V slab across all queries. Inspect the call count before scheduling a
device trial. The implementation favors numerical checks over launch count.

## Speech

Export `granite-ctc` for Granite Speech 5.0 470M TurboCTC or `nemotron` for
Nemotron 3.5 ASR Streaming 0.6B. Use `dx_open_encoder --pack DIR --plan`
then `dx_open_encoder --pack DIR --input feats.f32 --output ids.u32 --simulate "$DXCC_BIN/dxcc-sim"`.
The file contains little-endian FP32 features without padding or a batch axis.
For Granite, length counts rows of four successive 80-bin frames (320 floats).
For Nemotron it counts raw 128-bin mel frames before causal 2D subsampling.

Granite emits one little-endian uint32 ID per subsampled frame, including
blank and repeated IDs. Mid-layer posteriors never leave the arena. Nemotron
uses the checkpoint's default language prompt and lookahead. It processes
one utterance with chunk-limited attention and causal convolutions. There
is no incremental API carrying state between utterances. Each joint decision
returns one ID. Blank advances the frame without changing predictor state.
The host also advances after ten symbols. Retain the blanks for parity.
Use the tokenizer outside this runner for transcripts.

Run `python tools/encoder/test_speech.py` with DXRT_BIN and DXCC_BIN set.
The test uses reduced, seeded checkpoints and PyTorch FP32 references.
