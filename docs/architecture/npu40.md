# npu40 architecture

## 1. Overview

The `npu40` backend targets two devices: a **PCIe NPU card** (default profile `npu40-r2`, hardware rev2) and a **USB NPU stick** (profile `npu40u-rb-usb`).
This page explains how our compiler (`n40c`), its host simulator, and the runtime (`npu40-rt`) model and run both devices ([docs/npu40/README.md](../../docs/npu40/README.md)).

| Hardware | Target profile | Driver | Status |
| --- | --- | --- | --- |
| PCIe NPU card (rev2) | `npu40-r2` (default) | [npu40-open-driver](https://github.com/XylolabsInc/npu40-open-driver) | Supported |
| USB NPU stick | `npu40u-rb-usb` | [npu40-open-usb-driver](https://github.com/XylolabsInc/npu40-open-usb-driver) | In development (simulator only) |

On Linux, the host reaches the PCIe NPU card through `/dev/npu40_0` using the `npu40-open-driver` kernel driver.
It reaches the USB NPU stick through `/dev/npu40_usb0` using the `npu40-open-usb-driver` kernel driver ([install-and-build.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/npu40/install-and-build.md#L11-L12)).

The PCIe NPU card is supported across the compiler, simulator, and runtime.
The USB NPU stick is in development: compiled models run in the simulator only, while `npu40-rt` on USB hardware supports only device inspection (`info`) and host-to-device copy checks (`npu40u-copy-check`) without submitting programs ([cli-reference.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/npu40/cli-reference.md#L15-L30)).

Both tools can run without hardware.
`n40c sim` runs compiled `.n40` containers on the host CPU, `npu40-rt --mock` uses an in-memory mock device that checks setup without running real model math, and `npu40-rt --cpu-sim` runs an exact host CPU simulator for `.n40pack` runners ([simulator.md](../../docs/npu40/simulator.md#L5)).

For the shared XyloQ smoke test, `npu40` passed in simulation while PCIe NPU card execution is untested ([README.md](../../README.md#L39-L45)).

## 2. Blocks of the chip

![Top-down block diagram of the PCIe NPU card and USB NPU stick showing host links, clusters, controller and local compute cores, and device memory](../assets/arch/npu40-1.svg)

Our compiler and runtime model the PCIe NPU card as 2 clusters of 5 cores each (10 cores total).
Each cluster has 4 local compute cores and 1 global controller core, giving 8 local compute cores and 2 global controllers across the card ([n40c-target/src/lib.rs](../../crates/n40c-target/src/lib.rs#L168)).

The global controller cores copy local code into each cluster's 4 local cores, can broadcast parameters to them, start them, and synchronize them with cluster barriers ([silicon.rs](../../crates/n40c-isa/src/silicon.rs#L22-L41)).

A compiled PCIe NPU card program targets one of four execution modes.
Passing `--mode all` to `n40c compile` packs all four modes into a single `.n40` file ([cli-and-api.md](../../docs/npu40/cli-and-api.md#L38)).

| Mode | Cores used | How work runs |
| --- | --- | --- |
| `single` | 1 local compute core | One program runs on a single local core ([n40c-target/src/lib.rs](../../crates/n40c-target/src/lib.rs#L250-L257)). |
| `multi` | Up to 8 local compute cores | Independent dispatches run one per local core across the 8-core pool ([scheduler.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/scheduler.rs#L226-L238)). |
| `global4` | 1 cluster (1 global controller + 4 local cores) | One program splits across the 4 local cores of one cluster ([n40c-target/src/lib.rs](../../crates/n40c-target/src/lib.rs#L287-L315)). |
| `global8` | 2 clusters (2 global controllers + 8 local cores) | One program splits across all 8 local cores in both clusters ([n40c-target/src/lib.rs](../../crates/n40c-target/src/lib.rs#L316-L369)). |

Off-chip card memory (`DDR`) on the PCIe NPU card is split into 4 GiB banks.
The default card has 4 banks (16 GiB total), and the container format, simulator, and runtime support up to 8 banks (32 GiB total) ([ddr.rs](../../crates/n40c-sim/src/ddr.rs#L13-L18)).

Each cluster also has shared instruction memory for its global controller, a parameter broadcast path to its 4 local cores, and a cluster L2 window of fast on-chip memory (`SRAM`), which the simulator refuses to access ([sram.rs](../../crates/n40c-sim/src/sram.rs#L31-L41)).

The USB NPU stick is modeled as 1 local compute core running in `single` mode only.
It uses one virtual DDR bank of up to 4 GiB plus a 1 MiB shared SRAM window ([n40c-target/src/lib.rs](../../crates/n40c-target/src/lib.rs#L126-L138)).

## 3. Inside a core

![Top-down block diagram inside a local compute core showing 2D strided DMA, instruction memory, scalar control, local data SRAMs, and the MAC, VEC, and SFU compute engines](../assets/arch/npu40-2.svg)

Each local compute core contains a scalar control unit, on-chip direct memory access (`DMA`) copy engines, private local SRAM banks, and three compute engines: `MAC`, `VEC`, and `SFU` ([scoreboard.rs](../../crates/n40c-sim/src/timing/scoreboard.rs#L12-L21)).

The `MAC` (multiply-accumulate) engine computes dot products on tiles of 64 input channels by 64 output channels.
Products accumulate in a signed 30-bit saturating accumulator ([n40c-target/src/lib.rs](../../crates/n40c-target/src/lib.rs#L409-L414)).

After the last input tile, the post-MAC stage adds a signed 24-bit per-channel bias and multiplies by a positive or negative 16-bit multiplier chosen from the sum's sign.
It then right-shifts with rounding, clamps to 8-bit or 16-bit output, and can apply fused ReLU or (for 8-bit output) an inline 4-by-16 piecewise-linear activation lookup table (`LUT`) ([numerics.rs](../../crates/n40c-sim/src/numerics.rs#L368-L410)).

The `VEC` (vector) engine runs depthwise 2D convolution, max pooling, average pooling, and SRAM copies ([numerics.rs](../../crates/n40c-sim/src/numerics.rs#L9)).

On the USB NPU stick, a subset of vector operations runs on a separate auxiliary unit.
Each local core also has an `SFU` (special function unit) for 64-byte-tile fill and zero-fill operations ([isa.rs](../../crates/n40c-isa/src/isa.rs#L36-L37)).

Each local core uses 2D strided DMA engines with separate paths for loading activations, loading weights/parameters/LUTs/code, and storing outputs ([dma.rs](../../crates/n40c-sim/src/dma.rs#L4)).

A scalar control unit handles integer math, loops, and branches, while a credit scoreboard keeps DMA and compute engines synchronized so each unit waits for ready inputs or free buffers ([decode.rs](../../crates/n40c-sim/src/timing/decode.rs#L186-L209)).

Each local compute core has five main private local SRAM regions ([sram.rs](../../crates/n40c-sim/src/sram.rs#L15-L29)):

| Local SRAM | Modeled size | Purpose |
| --- | --- | --- |
| Activation SRAM | 6 slots × 128 KiB (768 KiB total) | Input and output activation tiles ([sram.rs](../../crates/n40c-sim/src/sram.rs#L15-L20)). |
| Weight SRAM | 2 banks × 128 KiB (256 KiB total) | Double-buffered 64×64 weight tiles so one bank loads while the other computes ([sram.rs](../../crates/n40c-sim/src/sram.rs#L28-L29)). |
| Parameter SRAM | 128 KiB | Post-MAC bias, multiplier, and shift parameter tiles ([sram.rs](../../crates/n40c-sim/src/sram.rs#L24-L25)). |
| LUT SRAM | 1 MiB on PCIe NPU card; 128 KiB on USB NPU stick | Activation lookup tables ([sram.rs](../../crates/n40c-sim/src/sram.rs#L26-L27)). |
| Instruction memory (`IMEM`) | 128 KiB | Local core program code ([sram.rs](../../crates/n40c-sim/src/sram.rs#L22-L23)). |

## 4. Memories and data movement

Data moves across three memory tiers: host RAM, device DDR, and on-chip SRAM.
Compute cores never touch host RAM directly ([dma.rs](../../crates/n40c-sim/src/dma.rs#L260-L383)).

The host uploads weights, parameters, and code into device DDR at model load time, copies inputs before each run, and reads outputs back afterward ([memory.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/memory.rs#L2761-L2766)).

On the PCIe NPU card, the runtime allocates card DDR regions and moves data between pinned host RAM and card DDR over PCIe DMA.
Small transfers can use a polled DMA path when the driver supports it, while larger transfers split into chunks (64 MiB default chunk size, bounded by the driver's single-transfer limit) ([device.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ioctl/src/device.rs#L67-L120)).

Streaming uploads from `.n40pack` bundles also move chunks of up to 64 MiB and can overlap host decompression with PCIe DMA ([formats.md](../../docs/npu40/formats.md#L24)).

On the USB NPU stick, the host reserves one contiguous DDR memory grant of up to 4 GiB and splits host writes larger than 1 MiB into 1 MiB parts.
Outputs are read back from the same grant after execution ([npu40u_usb.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ioctl/src/npu40u_usb.rs#L27-L30)).

Compiled `.n40` programs store placeholder DDR addresses together with relocation tables.
At load time, the runtime allocates live DDR regions and rewrites those addresses so models or replicas can be placed anywhere in device DDR ([reloc.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-n40/src/reloc.rs#L6-L10)).

On the chip, each local core's 2D strided DMA engines pull activations, weights, parameters, LUTs, and code from DDR into local SRAM and store outputs back to DDR.
In `global4` and `global8`, the global controller loads local code and can broadcast parameter tiles to all 4 local cores at once; on the USB NPU stick, local DMA can also stage tiles through its shared SRAM window ([dma.rs](../../crates/n40c-sim/src/dma.rs#L260-L383)).

Before uploading inputs, the host quantizes FP32 values and packs them into padded 64-channel layouts or applies scatter-gather maps.
After reading outputs from DDR, the host unpacks and dequantizes them back to FP32 ([layout.rs](../../crates/n40c-target/src/layout.rs#L36-L56)).

For large mixture-of-experts (`MoE`) models that exceed card DDR or `--expert-budget-mib`, cold expert weights stay in the host's memory-mapped `.n40pack` file and stream over PCIe DMA into a fixed least-recently-used (`LRU`) pool of card DDR slots ([cli-reference.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/npu40/cli-reference.md#L148)).

## 5. Starting and finishing a program

At load time on the PCIe NPU card, the runtime checks the target profile, checksums, and relocation tables.
It then allocates card DDR buffers, relocates DDR addresses, and uploads weights, parameters, LUTs, and instruction streams into DDR ([memory.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/memory.rs#L2761-L2766)).

To run a program, the runtime acquires an exclusive core lease matching the chosen mode (`single`, `multi`, `global4`, or `global8`).
It reloads instruction memory only if the runtime cannot confirm that the same program is still resident and untouched by another process ([memory.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/memory.rs#L133-L170)).

Next, the runtime copies inputs to DDR, updates any dynamic runtime parameters, starts the program, and waits for completion.
Once finished, it reads outputs from DDR, dequantizes them on the host, and releases the core lease (or holds one session lease across multiple LLM steps) ([engine.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/engine.rs#L1147-L1215)).

Inside a core, the first call is a cold start that copies the full program from DDR into instruction memory.
Later warm calls find the program already resident in instruction memory and skip that copy ([startup.rs](../../crates/n40c-isa/src/startup.rs#L397-L403)).

In `global4` and `global8`, each cluster's global controller starts its 4 local cores and meets them at start and done barriers; in `global8`, both clusters also synchronize at an inter-cluster barrier ([silicon.rs](../../crates/n40c-isa/src/silicon.rs#L22-L41)).

When the last output DMA store finishes, the core signals completion ([startup.rs](../../crates/n40c-isa/src/startup.rs#L324-L335)).

If a program wait or DMA transfer fails with uncertain hardware completion, the runtime refuses new work and keeps the leased cores and DDR buffers quarantined instead of freeing memory that hardware may still access ([memory.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/memory.rs#L406-L428)).

In the runtime's USB mock session, the host reserves a contiguous DDR grant, locks the core, uploads the program and inputs, runs it with a bounded timeout, reads outputs back, and then releases the core and frees the grant.
On Linux USB hardware, program submission is disabled and only device inspection and copy checks run ([npu40u.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/npu40u.rs#L83-L87)).

## 6. Weight and number formats

Weights are packed into 64 input-channel by 64 output-channel tiles.
The MAC engine natively decodes signed 8-bit (`W8`), 4-bit (`W4`), and 2-bit (`W2`) weights, while 6-bit weights (`W6`) are stored as a `W4` plane plus a `W2` plane ([numerics.rs](../../crates/n40c-sim/src/numerics.rs#L142-L152)).

| Format | Signed range | Tile size (64×64) | Notes |
| --- | --- | --- | --- |
| `W8` | `-127` to `+127` | 4,096 bytes | Native MAC format; 1 byte per weight ([pack.rs](../../crates/n40c-quant/src/pack.rs#L27-L46)). |
| `W4` | `-7` to `+7` (`-8` to `+7` with `--w4-full-range`) | 2,048 bytes | Native MAC format; 2 adjacent output channels per byte ([pack.rs](../../crates/n40c-quant/src/pack.rs#L121-L130)). |
| `W2` | `-2` to `+1` | 1,024 bytes | Native MAC format; 4 adjacent output channels per byte ([pack.rs](../../crates/n40c-quant/src/pack.rs#L212-L220)). |
| `W6` | `-34` to `+29` (64 levels) | 3,072 bytes | Stored as one `W4` plane plus one `W2` plane; requires 16-bit inputs ([pack.rs](../../crates/n40c-quant/src/pack.rs#L951-L980)). |

For linear layers with two or more 64-channel input tiles, the packer separates even and odd input tiles so they stream cleanly into the two alternating Weight SRAM banks ([pack.rs](../../crates/n40c-quant/src/pack.rs#L18-L35)).

Every output channel uses one quantization scale with zero point 0; group-wise weight scales are not supported.
Supported weight quantization methods are `minmax`, `mse`, `smoothquant`, and `gptq`, alongside optional block Walsh-Hadamard rotation (`--hadamard`), importance matrices (`--imatrix`), and per-projection width maps (`--bits-map`) ([quantization.md](../../docs/npu40/quantization.md#L9-L29)).

Hardware activations use signed 8-bit integers (`A8`/`O8`, `-128` to `+127`) or a 16-bit planar format (`A16`/`O16`, `-32,768` to `+32,639`) packed as separate high and low signed byte planes per 64-channel tile ([numerics.rs](../../crates/n40c-sim/src/numerics.rs#L397-L407)).

Container tensor descriptors also support IEEE-754 FP16 for external tensors such as multimodal encoder outputs and decoder embeddings.
Operations that run on the host CPU compute in FP32 ([models.md](../../docs/npu40/models.md#L47)).

Each 64-output-channel block carries post-MAC parameters (signed 24-bit biases, positive and negative 16-bit multipliers, and right-shift settings), plus an optional 4-by-16 piecewise-linear lookup table for 8-bit outputs.
On the USB NPU stick, `compile-kernel` supports signed `W8` and `W4` weights with `A8`/`A16` inputs and `O8`/`O16` outputs ([npu40u_plan.rs](../../crates/n40c-target/src/npu40u_plan.rs#L28-L35)).

## 7. One matrix multiply

A compiled linear layer multiplies an input matrix (`M` rows by `K` input channels) by a weight matrix (`N` output channels) on the PCIe NPU card in seven steps ([models.md](../../docs/npu40/models.md#L14-L15)):

1. **Host preprocessing and quantization**: The host optionally applies block Walsh-Hadamard rotation or SmoothQuant scaling to each FP32 input row and dynamically quantizes it to `A8` or planar `A16`.
   For `A16`, it raises the input scale when needed so the 30-bit accumulator cannot overflow; for `W6`, it expands each row into two planes matching the `W4` and `W2` weight planes ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L1086-L1122)).
2. **Host-to-DDR transfer**: The host copies the packed input buffer into card DDR over PCIe DMA.
   Packed weight tiles and post-MAC parameters stay resident in DDR from model load ([engine.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/engine.rs#L1076-L1094)).
3. **Core dispatch and work split**: The runtime starts the active cores (`single` on 1 local core, `global4` on 4 local cores, or `global8` on 8 local cores).
   Output-channel blocks (`N / 64`) and, in row-split batched programs, input rows (`M`) split across the active local cores ([scheduler.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/scheduler.rs#L220-L256)).
4. **Local SRAM loading**: Each local core's DMA engines load activation tiles into Activation SRAM and post-MAC parameter tiles into Parameter SRAM.
   Weight tiles stream from DDR into the two alternating Weight SRAM banks so one bank loads while the MAC computes on the other ([dma.rs](../../crates/n40c-sim/src/dma.rs#L260-L383)).
5. **Tiled MAC accumulation**: The MAC engine computes 64×64 inner products across all `K / 64` input tiles.
   For `A16`, it combines the high and low byte planes per tile and saturates the running sum at the signed 30-bit limit ([numerics.rs](../../crates/n40c-sim/src/numerics.rs#L460-L506)).
6. **Post-MAC requantization**: After the last input tile for an output block, the post-MAC stage adds the 24-bit bias and multiplies by the sign-selected 16-bit multiplier.
   It then right-shifts with rounding, optionally applies ReLU or (for 8-bit output) an inline lookup table, and writes quantized outputs to Activation SRAM ([numerics.rs](../../crates/n40c-sim/src/numerics.rs#L368-L410)).
7. **Output store and host dequantization**: Each local core's output DMA stores finished tiles to card DDR.
   The host reads outputs back over PCIe DMA, unpacks them, and dequantizes them to FP32 ([dma.rs](../../crates/n40c-sim/src/dma.rs#L348-L383)).

An N40v8 projection can carry multiple program variants that share one copy of its resident weights and parameters.
This lets one file pair a 1-row decode program with multi-row prompt prefill programs and optional input reuse across output groups (`--reuse-prompt-inputs`) ([cli-and-api.md](../../docs/npu40/cli-and-api.md#L69-L72)).

In `compile-onnx-pack`, dense 2D convolutions (`group == 1`) run on the same resident NPU matrix multiply after the host rearranges image patches into row chunks (`im2col`) ([models.md](../../docs/npu40/models.md#L13)).

## 8. One LLM token

In compiled `.n40pack` LLMs (`n40c compile-llm` and `npu40-rt pack-llm`), linear projections, MoE expert projections, and `lm_head` run on the PCIe NPU card.
Normalizations, rotary position embeddings (`RoPE`), the key-value (`KV`) cache, attention, nonlinear activations, and MoE routing run on the host CPU ([models.md](../../docs/npu40/models.md#L53)).

Offloading attention to the NPU (`--npu-offload`) is currently unimplemented and exits with an error ([cli-and-api.md](../../docs/npu40/cli-and-api.md#L81)).

Decoding one token in `npu40-rt pack-llm` proceeds in eight steps ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L1075-L1160)):

1. **Resident load**: At startup, the runtime locks the card's cores for the session and uploads projection weights, post-MAC parameters, and programs into card DDR banks ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L823-L895)).
2. **Token embedding (host)**: The host looks up the current token ID in the embedding table to produce an FP32 hidden vector ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L1081-L1083)).
3. **Input normalization (host)**: For each layer, the host runs RMSNorm on the hidden vector and applies block Walsh-Hadamard rotation if enabled ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L1085-L1089)).
4. **QKV projection (NPU)**: The host dispatches the normalized vector to the NPU for Q, K, and V projections (fused as `qkv_proj` with `--fuse-qkv-mlp`, or separate) and reads back FP32 Q, K, and V ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L1091-L1101)).
5. **Attention and KV cache (host)**: On models with per-head Q/K RMSNorm (such as Qwen3), the host normalizes Q and K.
   It applies RoPE, appends K and V to the host KV cache (with an optional compact decode copy via `--kv-compact`), and computes attention over cached positions ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L1102-L1120)).
6. **Output projection and residual (NPU + host)**: The host prepares the attention output, dispatches `o_proj` on the NPU, and adds the result back to the residual hidden state on the host ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L1122-L1133)).
7. **MLP or MoE block (host + NPU)**: The host runs post-attention RMSNorm.
   In dense models, the feed-forward linear projections run on the NPU and the activation runs on the host; in MoE models, the host router picks the active experts on the unrotated normalized state, runs them on the NPU, and adds the weighted result to the residual ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L1135-L1154)).
8. **Final norm, `lm_head`, and next token (host + NPU)**: After the last layer, the host runs the final RMSNorm (and rotation if enabled) and the NPU runs `lm_head` to produce logits or the next greedy token.
   The host ends generation at an end-of-sequence token or the token limit and loops for the next token ([pack_qwen3_moe.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/pack_qwen3_moe.rs#L1157-L1160)).

During prompt prefill, packs built with `--prefill-batch` run batched multi-row NPU programs over the same resident weights before switching to 1-row decode.
Packs built with `--decode-global4` run 1-row decode in `global4` mode and batched prefill in `global8` mode, and `pack-llm` supports `--prefill-overlap` and `--prefill-slots 2` to overlap prefill stages ([cli-and-api.md](../../docs/npu40/cli-and-api.md#L69-L73)).

Separately, `npu40-rt llm` runs precompiled Hugging Face `.n40` decoder bundle directories whose decoder graph and KV-cache buffers live in card DDR.
In that runner, dynamic parameters pass sequence length and cache position to pick the matching program variant per step ([llm/plan.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/llm/plan.rs#L245-L280)).

## 9. What a model or compiler must respect

### Shapes and channel multiples

- **64-channel MAC tiles**: Input and output channel counts (and `Conv` input channels times kernel area) are padded to multiples of 64 ([models.md](../../docs/npu40/models.md#L13-L15)).
- **W6 input constraints**: 6-bit weights (`W6`) require 16-bit input activations, require `K` to be a multiple of 128, and double the MAC input width to carry both weight planes ([quantization.md](../../docs/npu40/quantization.md#L21)).
- **Fused projection bitwidth**: Projections fused with `--fuse-qkv-mlp` must share one weight bitwidth ([quantization.md](../../docs/npu40/quantization.md#L67)).

### Memory sizes, alignment, and transfer caps

- **4 KiB alignment**: `.n40pack` payloads and model input/output DDR buffers align to 4 KiB ([formats.md](../../docs/npu40/formats.md#L22)).
- **DDR bank capacity**: Each DDR bank is 4 GiB (4 banks / 16 GiB default, up to 8 banks / 32 GiB), and no single compiled bank span may exceed 4 GiB ([ddr.rs](../../crates/n40c-sim/src/ddr.rs#L13-L18)).
- **Batch row caps**: `--prefill-batch` accepts 2 to 1,024 rows; `compile-onnx-pack` defaults to 512 rows per dispatch (`--max-m-chunk`, up to 2,048 for `A8` and 1,024 for `A16`) ([cli-and-api.md](../../docs/npu40/cli-and-api.md#L49-L69)).
- **On-chip SRAM limits**: Working tiles and local code must fit inside each core's local SRAM banks (6 × 128 KiB Activation SRAM, 2 × 128 KiB Weight SRAM, 128 KiB Parameter SRAM, and 128 KiB instruction memory) ([sram.rs](../../crates/n40c-sim/src/sram.rs#L15-L29)).
- **Cluster L2 off-limits**: Host-allocated buffers must not overlap the cluster L2 SRAM window, and the simulator refuses any L2 access ([validate.rs](../../crates/n40c-isa/src/validate.rs#L641-L660)).
- **Host DMA chunk limits**: PCIe DMA defaults use 64 MiB chunks with a 256 MiB single-transfer limit; USB NPU stick splits writes into 1 MiB parts ([transfer.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ioctl/src/transfer.rs#L12-L13)).

### Numerics and post-MAC limits

- **Per-channel scaling only**: Each output channel uses one scale with zero point 0; group-wise weight scales are unsupported ([quantization.md](../../docs/npu40/quantization.md#L9)).
- **Accumulator saturation**: The signed 30-bit MAC accumulator saturates on overflow, so `A16` runs clamp input scales to stay below the rail and USB NPU stick `A8` kernels reject reductions long enough to overflow it ([pack.rs](../../crates/n40c-quant/src/pack.rs#L711-L718)).
- **Post-MAC bias and right-shift**: Post-MAC biases must fit in signed 24-bit integers, and hardware requantization shifts right only (negative shifts leave values unshifted) ([numerics.rs](../../crates/n40c-sim/src/numerics.rs#L6-L7)).
- **Zero bias for prompt programs**: Batched prompt programs require zero post-MAC bias because each row carries its own dynamic input scale ([prompt_programs.rs](../../crates/n40c-emit/src/prompt_programs.rs#L170-L190)).

### Relocation, ONNX offload, rev2 wire format, and USB NPU stick rules

- **Rev2 wire format (`npu40-r2`, target ID `4`)**: Rev2 hardware reverses bit order on 64-bit instruction words (`wire_u64 = canon_u64.reverse_bits()`) and on every `0xFF4C` weight byte (`wire_byte = canon_byte.reverse_bits()`), places the `0xFF44` Stripe-7 post-MAC base shift at byte `511` with MSB-first shift nibbles (`even` lane in `[7:4]`, `odd` lane in `[3:0]`), and uses PCIe device ID `0x0002` with naturally aligned rev2 DMA descriptors and updated core-control / CQ framing. Rev1 artifacts (target ID `3`) are rejected.
- **Complete relocations**: Every DDR address reference in a compiled program must appear in a relocation patch so the runtime can move buffers safely at load time ([reloc.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-n40/src/reloc.rs#L6-L16)).
- **ONNX offload rules**: `compile-onnx-pack` offloads only `Conv` (1D/2D, `group == 1`, constant weight), `Gemm` (constant weight), and `MatMul` (constant second input); other supported operators run on the host in FP32 ([models.md](../../docs/npu40/models.md#L10-L47)).
- **USB NPU stick profile**: Target `npu40u-rb-usb` requires `.n40` v7 and `single` mode, with non-overlapping DDR buffers inside one 4 GiB bank ([n40c-target/src/lib.rs](../../crates/n40c-target/src/lib.rs#L126-L138)).
- **USB NPU stick shared SRAM and kernels**: Live shared-SRAM buffers must fit inside 1 MiB, and `compile-kernel` supports signed `W8` and `W4` weights with `A8`/`A16` inputs and `O8`/`O16` outputs ([npu40u_plan.rs](../../crates/n40c-target/src/npu40u_plan.rs#L28-L35)).

## 10. Our software, files, sources

### What the simulator models

`n40c sim --engine vm` is a bit-exact functional simulator for compiled `.n40` v7 and v8 instruction streams.
It models sparse paged DDR, per-core local SRAM, 2D DMA, `MAC`/`VEC`/`SFU` execution (2-, 4-, 6-, and 8-bit weights with 8- or 16-bit activations), inline piecewise-linear LUTs, and `single`, `global4`, and `global8` cluster barriers ([simulator.md](../../docs/npu40/simulator.md#L62)).

The simulator returns an error on unknown operations, malformed descriptors, out-of-bounds DDR or SRAM accesses, cluster L2 accesses, and deadlocks.
Both `n40c validate` and `n40c sim` also report pairs of memory accesses whose ordering is not explicitly enforced ([simulator.md](../../docs/npu40/simulator.md#L63-L64)).

Optional trace flags (`--trace`, `--cycle`, `--cycle-trace`) export Perfetto / Chrome Trace JSON timelines.
Their default parameters are uncalibrated placeholder models and do not represent measured hardware speed ([simulator.md](../../docs/npu40/simulator.md#L30-L33)).

For simulator-only `.n40` containers created by `n40c compile` (which runtimes refuse), `n40c sim --engine plan` runs a host reference evaluator using embedded `@MMA` metadata ([simulator.md](../../docs/npu40/simulator.md#L27)).

For the USB NPU stick (`--target npu40u-rb-usb`), `n40c sim` supports `single`/`auto` functional simulation only and rejects timing replay flags ([simulator.md](../../docs/npu40/simulator.md#L37)).

In the runtime, `npu40-rt --cpu-sim` runs an exact host CPU simulator for `.n40pack` runners (`pack-llm`, `decide`, `pack-linears`, `pack-onnx`, and `smolvla`) without hardware.
`npu40-rt --mock` uses an in-memory mock device that checks placement, memory transfers, and scheduling without computing real model outputs ([cli-reference.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/npu40/cli-reference.md#L12-L13)).

`n40c sim` does not model cluster L2 SRAM contents, and its optional timing replay models the device only ([n40c-sim/src/lib.rs](../../crates/n40c-sim/src/lib.rs#L151-L155)).

### Software, files, and repositories

| Component | Repository | Role |
| --- | --- | --- |
| Compiler (`n40c`) | `xylo-npu-compiler` | Compiles ONNX graphs, Hugging Face LLMs, MoE models, Gemma 4 multimodal encoders, and USB stick kernels; validates and simulates `.n40` and `.n40pack` files ([README.md](../../README.md#L25-L27)). |
| Runtime (`npu40-rt`, `libnpu40_open_rt`) | `xylo-npu-runtime` | Loads `.n40`, `.n40pack`, and `.xyloq` models; schedules cores; runs LLMs, ONNX graphs, decision models, robot policies, and profilers ([runtime README](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/npu40/README.md#L13-L16)). |
| PCIe kernel driver | `npu40-open-driver` | Linux driver exposing `/dev/npu40_0` for the PCIe NPU card ([docs/npu40/README.md](../../docs/npu40/README.md)). |
| USB kernel driver | `npu40-open-usb-driver` | Linux USB driver exposing `/dev/npu40_usb0` for the USB NPU stick ([docs/npu40/README.md](../../docs/npu40/README.md)). |

Our tools read and write three main file formats ([formats.md](../../docs/npu40/formats.md#L7-L13)):

- **`.n40` (v7 and v8)**: Compiled subgraph containers holding NPU programs and data, with optional `@MMA` `xylo_ext` metadata ([formats.md](../../docs/npu40/formats.md#L12-L46)).
- **`.n40pack` (v3 and v4)**: Memory-mapped archives with a JSON manifest (`min_runtime_version`, `required_features`), 4 KiB-aligned payloads, optional streaming chunks (`none`, `lz4`, or `zstd`), CRC-32 and SHA-256 digests, and runner plans (`onnx_pack_plan.json`, `linears_manifest.json`, `decision_config.json`) ([formats.md](../../docs/npu40/formats.md#L15-L24)).
- **`XyloQ 1.0` (`.xyloq`)**: Unified bundle format shared across compiler and runtime backends when output filenames end in `.xyloq` ([README.md](../../README.md#L29-L39)).

### Sources

- Compiler overview and CLI: [docs/npu40/README.md](../../docs/npu40/README.md), [cli-and-api.md](../../docs/npu40/cli-and-api.md).
- Compiler models and quantization: [models.md](../../docs/npu40/models.md), [quantization.md](../../docs/npu40/quantization.md).
- Compiler simulator and formats: [simulator.md](../../docs/npu40/simulator.md), [formats.md](../../docs/npu40/formats.md).
- Compiler target and ISA crates: [n40c-target/src/lib.rs](../../crates/n40c-target/src/lib.rs), [n40c-isa/src/silicon.rs](../../crates/n40c-isa/src/silicon.rs).
- Compiler quantization and simulator crates: [n40c-quant/src/pack.rs](../../crates/n40c-quant/src/pack.rs), [n40c-sim/src/lib.rs](../../crates/n40c-sim/src/lib.rs).
- Runtime overview and setup: [docs/npu40/README.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/npu40/README.md), [install-and-build.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/npu40/install-and-build.md).
- Runtime CLI and formats: [cli-reference.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/npu40/cli-reference.md), [file-formats.md](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/npu40/file-formats.md).
- Runtime model and device crates: [npu40-n40/src/model.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-n40/src/model.rs), [npu40-ioctl/src/device.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ioctl/src/device.rs).
- Runtime execution crates: [npu40-rt/src/scheduler.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-rt/src/scheduler.rs), [npu40-ext/src/archive.rs](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/runtime/crates/npu40-ext/src/archive.rs).
