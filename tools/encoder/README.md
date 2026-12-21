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
For Granite, length counts rows from the checkpoint's feature extractor.
Each row holds two consecutive frames. The order is 80 log-mel features
and 80 deltas for the first frame, then the same for the next (320 floats).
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

## Vision

Length now counts patches. Supply one little-endian FP32 row of 768 values
per 16 by 16 RGB patch. The grid is in height, width order. Run the matching
processor for decoding, resizing and tiling first, then omit padded patches.

* `granite-vision` uses normalized pixels in channel, row, column order
  within each patch. Use `--length 576` for a single base view. To add tiles,
  concatenate the base view and all tiles in raster order, with
  `--length 1152 --grid 1 1 --image-size 384 384` for a square example.
  Specify the original image size for unpadding. The SigLIP encoder has
  learned positions, 72-wide attention heads and a 4304-wide MLP. The
  lowering pads each head to 128 and the MLP to 4352, leaving the attention
  scale unchanged. It projects four intermediate features and four spatial
  offsets with windowed Q-Formers. The two GELUs use different graphs.
* `gemma4-vision` takes pixels in [0,1] in row, column, channel order within
  each patch. Use `--grid 42 60 --length 2520` for a valid 42 by 60 grid.
  Both dimensions must be multiples of three. The bank applies pixel
  scaling, two-axis position embeddings and RoPE, clipped linear layers,
  spatial mean pooling, RMSNorm and the final language-space projection.

```sh
python tools/encoder/export.py granite-vision --model "$MODEL" --length 576 -o "$BANK"
"$DXRT_BIN/dx_open_encoder" --pack "$BANK" --plan
"$DXRT_BIN/dx_open_encoder" --pack "$BANK" --input patches.f32 --output rows.f32 --simulate "$DXCC_BIN/dxcc-sim"
python tools/encoder/test_vision.py
```

The last calls form an optional feature export. The CLI returns a raw
FP32 array shaped [number of spans, frames, output] in manifest order.
Granite uses decoder layers 9, 6, 3, 0, 12, 15, 18 and 21. Gemma uses
layer 0. Use the runtime's `Plan::vision_spans` and `Plan::run(input, false)`
to retain the features in a live session. This interface stops at the
tower output. It does not run a language decoder. Full grids require
millions of individual launches. Check the plan before attempting a run.

## Interpreting the tests

`test_ops.py` compares individual kernels at model widths. The three
fixture scripts also replay each static launch once in `numeric.py`
using its simulated inputs for a local PyTorch FP32 reference. This walks
the first predictor and joint call in a transducer. The CLI then tests
the complete dynamic sequence. DMA, FP16 reconstruction and winners must
be exact. The packed linear check uses the input converter's A8 codes
and FP32 dot products. The separate `unquantized` metric compares
against the original matrix on the same input. Stage errors include
upstream quantization, scaling, biases and all intervening operators.
Tests use generated parameters and do not measure trained model quality.
