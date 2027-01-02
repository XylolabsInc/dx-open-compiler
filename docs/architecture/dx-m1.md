# DX-M1 architecture

## 1. Overview


A compiler turns a model into a `.dxnn` file. The file holds commands and weights for the NPU. A runtime on the host loads the file and submits work through the driver. [DX-COM guide](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/compiler/index.md) [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Runtime architecture](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/runtime-reference.md#dx-m1-runtime-architecture)

| Module | Form | Memory |
| --- | --- | --- |
| DX-M1 M.2 | M.2 2280, M key | 4 GB LPDDR5 at 5,600 MT/s |
| DX-M1M M.2 | M.2 2242, M+B key | 2 GB LPDDR4X at 4,266 MT/s |

Sources for module configurations: [DX-M1 M.2 LPDDR5x2 Brief D25-V1](https://d3cq9fuihrmma1.cloudfront.net/wp-content/uploads/2025/09/17172223/2025-0917-DEEPX-DX-M1-M.2-LPDDR5x2-AI-Accelerator-E-Brochure.pdf) and [DEEPX community: DX-M1 vs DX-M1M](https://community.deepx.ai/t/whats-the-difference-between-dx-m1-and-dx-m1m/52).

## 2. Blocks of the chip

![The host connects over PCIe to the DX-M1. The diagram shows device memory, DMA, firmware, and three NPU cores.](../assets/arch/dx-m1-1.svg)

*Figure 1. How the host reaches the DX-M1 cores and device memory.* [DEEPX PCIe notes](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/tutorials/platform-notes.md) [DEEPX Linux driver](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/runtime/driver-firmware.md) [DX-RT architecture](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/runtime/index.md) [DEEPX core configuration](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/runtime/configuration.md) [Runtime architecture](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/runtime-reference.md#dx-m1-runtime-architecture)

The chip has three NPU cores. A compiled graph runs on one core, and three graphs can run at once. A runtime can let any core take a job or restrict a workload to selected cores. Device firmware runs the cores. [DEEPX core configuration](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/runtime/configuration.md) [DX-RT architecture](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/runtime/index.md)

On Linux, `dxrt_driver` gives the runtime access through `/dev/dxrt*`. The `dx_dma` module moves data over PCIe using direct memory access (DMA). The memory interface has four 16-bit channels supporting LPDDR4X up to 4,266 Mbps or LPDDR5 up to 6,400 Mbps. On the 4 GB DX-M1 M.2 module, 3.92 GiB of LPDDR5 device memory is usable for models, commands, and working data (`dx_open_llm --plan` prints what a pack needs). [DEEPX Linux driver](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/runtime/driver-firmware.md) [DEEPX device information example](https://github.com/DEEPX-AI/dx_rt/blob/9b815efa31c1f81440e7ee3c79ba85a5bd28ca1a/README.md) [DX-M1 Brief D25-V1](https://d3cq9fuihrmma1.cloudfront.net/wp-content/uploads/2025/09/17172147/2025-0917-DEEPX-DX-M1-Chip-AI-Accelerator-E-Brochure-1.pdf)

DEEPX also describes a post-processing unit (PPU) for YOLO object detection. It filters detections by confidence. It also selects a class for each detection. The host CPU handles non-maximum suppression, which removes duplicate detections. [DEEPX PPU guide](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/compiler/ppu.md)

## 3. Inside a core

![Within one core, commands direct transfers between device memory and on-chip memory. Processing uses integer dot products and floating-point scaling.](../assets/arch/dx-m1-2.svg)

*Figure 2. A logical view of one core, based on the DX-M1 commands our compiler emits.* [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)

Our compiler targets the `M1A_4K` configuration. The name refers to 4,096 multiply-accumulate units (MACs). A multiply-accumulate operation multiplies two values and adds the product to a running sum. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)

A core runs a list of 960-byte commands. Each command has two control blocks. We map those blocks to processing elements called PE0 and PE1 (inferred). A linear layer assigns groups of 64 output channels to the active processing elements. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)

Other commands add or multiply arrays of values. Some commands pool values in images. Others convert between 8-bit integers (INT8) and 32-bit floating-point values (FP32). A command can approximate a nonlinear function with a table of 16 straight-line segments. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md)

## 4. Memories and data movement

The host and the accelerator have separate memory. The driver transfers data between host RAM and the device's dynamic RAM (DRAM). The runtime can leave commands and weights in device DRAM between runs. [DEEPX Linux driver](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/runtime/driver-firmware.md) [Runtime architecture](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/runtime-reference.md#dx-m1-runtime-architecture) [Runtime device interface](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/device-interface.md)

The compiled file describes five memory regions for each graph. `RMAP` holds commands. `WEIGHT` holds weights and constants. `INPUT` and `OUTPUT` hold graph inputs and results. `TEMP` describes space for temporary data. Our compiler can also put working space inside `OUTPUT`. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md)

The core's data transfer commands count offsets and lengths in 64-byte units. One unit holds 64 INT8 values or 16 FP32 values. The commands can fetch data from device DRAM into the core or store results back to DRAM. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)

The compiler can use 18 banks of on-chip static RAM (SRAM) per core. Each bank holds 128 KiB, for 2.25 MiB total. Commands name the SRAM banks and offsets directly. In effect, software decides where each piece of working data goes in SRAM (inferred). Commands load scales and biases into separate on-chip memories. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)

## 5. Starting and finishing a program

At startup, the runtime opens the device and sets aside memory for inputs and outputs. It uploads the graph's commands and weights once for the session. [Runtime architecture](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/runtime-reference.md#dx-m1-runtime-architecture)

For a typical run, the driver sends the input to device memory. It then queues a request for the firmware. The request points to the commands and weights. It also points to the input and output buffers. The firmware runs the graph on a core. [DX-RT architecture](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/runtime/index.md) [DEEPX driver submission code](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/815a0383a823e92592a2c0e5016d954ac59f5627/modules/rt/dxrt_drv_message.c) [DEEPX driver request structure](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/815a0383a823e92592a2c0e5016d954ac59f5627/modules/include/dxrt_drv.h) [Runtime device interface](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/device-interface.md)

The device posts a reply when the graph finishes. It can signal the driver with an interrupt. The driver reads the reply. It transfers the requested output to the host. The runtime checks the reply and decodes the output for the application. [DEEPX driver message code](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/815a0383a823e92592a2c0e5016d954ac59f5627/modules/pci_deepx/dx_message.c) [DEEPX driver interrupt code](https://github.com/DEEPX-AI/dx_rt_npu_linux_driver/blob/815a0383a823e92592a2c0e5016d954ac59f5627/modules/pci_deepx/dw-edma-core.c) [Runtime device interface](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/device-interface.md) [Runtime architecture](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/runtime-reference.md#dx-m1-runtime-architecture)

## 6. Weight and number formats

Activations are the values that flow between layers. The core computes on signed INT8 activation values. An input tensor has a scale and a zero point that map its integer codes to real values. Each output channel has its own weight scale. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler quantization guide](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/quantization-and-calibration.md)

The core also reads signed 7-, 6-, 5-, 4-, and 2-bit packed weights. The command that fetches the weights specifies how many bits each weight uses. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md#3a-packed-weights) [Which weight width to use](../quantization-and-calibration.md#which-weight-width-to-use)

The core adds products as integers before applying the scale and bias. The scale and bias operations use FP24 arithmetic with 15 fraction bits. The graph can return the result as FP32. Each floating-point operation in that path rounds separately, with ties rounded to even. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Simulator arithmetic](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/simulator.md)

## 7. One matrix multiply

A linear layer for one token takes a vector of input values, `x`. It multiplies those values by the weight matrix `W`. It then adds the bias vector `b` to give `y = W x + b`. Our compiler can put the work on one NPU core. [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)

1. With an FP32 input, the core converts the vector to INT8. It stores a copy in device DRAM for the next commands to use. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)
2. The compiler divides the output into tiles that fit in on-chip memory. A tile covers a subset of the output channels. The commands load weights for that tile and load scales and biases as needed. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)
3. The core computes integer dot products for the tile. It applies the scale and bias for each output channel and writes the result to SRAM. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)
4. A store writes the results from SRAM to device DRAM. If the schedule has room for two sets of buffers, a tile command can also store the previous tile's results. A final store writes the last tile. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [Compiler target code](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/crates/dxcc-target/src/m1a.rs)

## 8. One LLM token

In a hybrid large language model (LLM) decoder, the host and the NPU split the work. In the plain version, the host looks up the input token's embedding, a vector of numbers. The host normalizes that vector before sending it to the NPU. The DX-M1 then computes the query, key, and value projections. [Runtime decoder guide](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/llm-decode.md) [Compiler guide to LLM graphs](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/llm-graphs.md)

The host applies position information. It adds this token's keys and values to a cache that holds the earlier ones. It uses that cache to compute attention. The DX-M1 runs the attention output projection. [Runtime decoder guide](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/llm-decode.md) [Compiler guide to LLM graphs](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/llm-graphs.md)

The DX-M1 runs the two linear stages of the feed-forward block. Between them, the host applies the SwiGLU activation. Our compiler can also fuse both stages and the activation into a single device graph. [Runtime decoder guide](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/llm-decode.md) [Compiler guide to LLM graphs](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/llm-graphs.md)

After the last decoder layer, the DX-M1 runs the vocabulary projection, also called the LM head. It produces a score for each possible next token. The host uses the scores to choose the next token. [Runtime decoder guide](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/llm-decode.md) [Compiler guide to LLM graphs](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/llm-graphs.md)

The runtime can process the prompt in chunks before it starts generating tokens. This phase is called prefill. It uses graphs built for a fixed number of token rows. [Runtime prefill guide](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/docs/vlm-and-prefill.md) [Compiler guide to LLM graphs](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/llm-graphs.md)

## 9. What a model or compiler must respect

DEEPX's compiler expects an ONNX model with fixed input dimensions. It expects a batch size of one. Its compiled model can include CPU tasks as well as NPU tasks. DX-RT can run the CPU tasks through ONNX Runtime. [DX-COM guide](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/compiler/index.md) [DX-RT architecture](https://github.com/DEEPX-AI/dx-docs/blob/c8685b783e1bb17d9c8973a335dc551ba60bf748/docs/runtime/index.md)

A multi-row linear graph stores INT8 data in blocks of 64 channels. For each group of 64 channels, the layout stores the block from each row in turn. For a given output tile, the first group of rows loads the weights. Later groups reuse those weights. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md)

Our validator checks the command stream, including SRAM bank assignments, memory ranges, and weight fetch lengths. Our simulator runs supported command streams on the host. [Compiler validation guide](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/validation.md) [Simulator arithmetic](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/docs/simulator.md)

## 10. Our software, files, sources

- **Compiler.** `dxcc` builds DXNN v9 files for the DX-M1 from supported models and model blocks. [Compiler README](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/README.md)
- **Runtime.** `xylo-npu-runtime` loads DXNN v9 graphs and provides command-line tools, a C library, and a Python module. [Runtime README](https://github.com/XylolabsInc/xylo-npu-runtime/blob/main/README.md)
- **Linux driver.** `dx-open-driver` builds on DEEPX's Linux driver and adds calls for submitting and running graphs. [Driver README](https://github.com/XylolabsInc/dx-open-driver/blob/main/README.md)
- **File formats.** A `.dxnn` file has a JSON header and sections for the graph's data. Our optional `xylo_ext` section can hold quantization metadata. A `.dxpack` bundle can hold several graphs with shared weights and tensors for the host. [DXNN and M1A command format](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT.md) [DXNN extensions and bundles](https://github.com/XylolabsInc/xylo-npu-compiler/blob/main/FORMAT_EXT.md)
- **Results.** Measured results are on their own pages. [npu-benchmarks](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/deepx-dx-m1.md)

### Hardware references

1. DEEPX, [DX-M1 AI Accelerator Brief D25-V1](https://d3cq9fuihrmma1.cloudfront.net/wp-content/uploads/2025/09/17172147/2025-0917-DEEPX-DX-M1-Chip-AI-Accelerator-E-Brochure-1.pdf), 2025-09
2. DEEPX, [DX-M1 M.2 LPDDR5x2 Brief D25-V1](https://d3cq9fuihrmma1.cloudfront.net/wp-content/uploads/2025/09/17172223/2025-0917-DEEPX-DX-M1-M.2-LPDDR5x2-AI-Accelerator-E-Brochure.pdf), 2025-09
3. DEEPX community, [What's the difference between DX-M1 and DX-M1M?](https://community.deepx.ai/t/whats-the-difference-between-dx-m1-and-dx-m1m/52), 2026-11-09

DEEPX and DX-M1 are trademarks of their owner. This page is independent and not endorsed by DEEPX.
