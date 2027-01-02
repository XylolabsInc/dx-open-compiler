# NPU architecture

This folder holds four public architecture pages for the NPUs in our unified compiler and runtime pack. Each page explains how one NPU works from top to bottom. Every page uses the same ten sections in the same order so you can compare them side by side.

All facts come from public documents or our public source code. Statements we infer from code or behavior are marked `(inferred)`. Details with no public source are left out.

These pages cover hardware and software architecture only. They omit profiling results and measured hardware readings. For DX-M1 measurements, see [BENCHMARKS.md](../../BENCHMARKS.md) and [results.md](../results.md). For compiler crate internals, see [compiler-internals.md](../compiler-internals.md).

Does not support Mobilint NPUs.

## Pages

- [dx-m1.md](dx-m1.md) covers DEEPX DX-M1.
- [tenstorrent.md](tenstorrent.md) covers Tenstorrent (Blackhole and Wormhole).
- [qualcomm.md](qualcomm.md) covers Qualcomm (Dragonwing boards).
- [npu40.md](npu40.md) covers PCIe NPU card and USB NPU stick (`npu40`).

## How to read this set

Read one page from start to end to learn a single NPU. Read the same section number across pages to compare how different NPUs work. Every page uses these ten section titles in this order:

1. **Overview**: What the NPU is and how the host reaches it.
2. **Blocks of the chip**: The clusters, cores, controllers, and memory blocks on the chip.
3. **Inside a core**: The compute units and local memory inside one core.
4. **Memories and data movement**: How data moves between host RAM, device memory, shared SRAM, and core SRAM.
5. **Starting and finishing a program**: How the host loads code, starts cores, synchronizes work, and waits for completion.
6. **Weight and number formats**: Supported weight and activation formats, scales, and packing layouts.
7. **One matrix multiply**: One tiled matrix multiply walked through step by step.
8. **One LLM token**: One language-model token walked through step by step across NPU and host CPU.
9. **What a model or compiler must respect**: Shape multiples, alignment, memory budgets, and instruction rules.
10. **Our software, files, sources**: Our compiler, runtime, drivers, file formats, and source repositories.

## Comparison

Each cell below summarizes the matching section of its page.

| Section | DX-M1 | Tenstorrent | Qualcomm | NPU40 cards |
| --- | --- | --- | --- | --- |
| 1. Host link | PCIe Gen3, up to four lanes; Linux `/dev/dxrt*` | PCIe 5.0 x16 (Blackhole), 4.0 x16 (Wormhole); remote Ethernet | On-die cDSP via Linux FastRPC (`/dev/fastrpc-cdsp`), RPMsg, GLINK | PCIe card via `/dev/npu40_0`; USB stick via `/dev/npu40_usb0` (simulator only) |
| 2. Compute blocks | 3 NPU cores, device firmware, DMA, YOLO PPU | Blackhole: 120 Tensix, 4 L2CPU; Wormhole: 64 or 72 Tensix | Hexagon v68 cDSP (scalar, dual HVX, HMX), 8-core CPU, GPU | PCIe: 2 clusters (8 local, 2 global); USB: 1 core |
| 3. Inside a core | 4,096 MACs (`M1A_4K`), 960-byte commands, 2 control blocks, 16-segment table | 5 Baby RISC-V cores, FPU, 32-lane SFPU, 1536/1464 KiB L1 | VLIW scalar, dual 128-byte HVX, HMX matrix, shared 2 MB VTCM | 64×64 MAC, VEC, SFU, 2D DMA, scalar control, credit scoreboard |
| 4. Memories | Separate LPDDR5 DRAM (3.92 GiB M.2), 2.25 MiB SRAM per core | GDDR6 (28/32 GiB Blackhole, 12 GiB Wormhole), tile L1, 2 NoCs | Shared system LPDDR5/LPDDR4x via DMA-BUF and SMMU; 2 MB VTCM | PCIe: 16 to 32 GiB DDR, local SRAM; USB: up to 4 GiB |
| 5. Start and finish | Driver queues firmware request; firmware runs graph and posts reply | Fast Dispatch command queues or Metal Trace; wait for completion | Map context binary in FastRPC PD; invoke and await status | Lease cores, load code (cold start), cluster barriers, completion signal |
| 6. Number formats | INT8 activations; 2, 4 to 7-bit packed weights; FP24 scale, FP32 output | FP32, TF32, BF16, FP16, FP8, BFP8/4/2, INT8/16/32, UINT8 | INT4, INT8/16, UINT8/16; LLM packs use W4A16, W8A16, UINT8 KV | Signed W8/W4/W2 (and W6), A8/A16 activations, per-channel scales |
| 7. Matrix multiply | Output-channel tiles in SRAM; integer dot products, scale, bias, store | 32x32 tiles in L1 CBs: unpack, MVMUL into Dst, pack | Compiled QDQ graph; HMX multiply, HVX post-ops in VTCM (inferred) | Host quantizes; double-buffered 64×64 MAC tiles, post-MAC requantization, DMA store |
| 8. LLM token split | NPU: projections, feed-forward, LM head; host: embedding, norm, attention, cache | On-chip embed, layers, KV cache, sampling; host writes/receives token IDs | NPU: transformer shards, LM head; host: embed, mask, KV update, argmax | NPU: linear/MoE projections, `lm_head`; host: embed, norm, RoPE, attention, KV |
| 9. Main limit | Fixed input shapes, batch size 1, 64-channel blocks, 2.25 MiB SRAM | 32x32 tiles, 64/32 B read alignment, L1/Dst budgets, no traps | Static shapes only, 2 MB VTCM, ~1,960 MB single-PD VA ceiling | 64-channel multiples, 4 KiB alignment, 30-bit accumulator, no cluster L2 |
| 10. Our software | `dxcc`, `xylo-npu-runtime`, `dx-open-driver`; `.dxnn` and `.dxpack` files | `tt-strata`, `tensix-kernels`, `tensix-runner` | Hugging Face QCS6490 packs; Python/NumPy runners on `onnxruntime-qnn` | `n40c`, `npu40-rt`, `npu40-open-driver`, `npu40-open-usb-driver`; `.n40`, `.n40pack`, `.xyloq` |

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd., Tenstorrent, or Qualcomm. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd. Tenstorrent, Blackhole, Wormhole, Qualcomm, and Dragonwing are trademarks of their respective owners.
