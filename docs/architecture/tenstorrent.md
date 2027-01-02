# Tenstorrent Tensix architecture

This page explains how Tenstorrent Tensix processors work, from the host computer down to the compute units inside each core.
Blackhole comes first in every section, and Wormhole is noted wherever it differs.
Every fact links to its public source file at a pinned commit, and anything inferred across sources is marked (inferred).

## 1. Overview

A Tenstorrent Tensix processor is an AI accelerator chip built as a 2D grid of tiles ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md), [BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md)).
Most tiles on the chip are Tensix compute tiles.
Other tiles handle external memory (DRAM), Ethernet links, host PCI Express links, and chip management ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md)).
Blackhole also adds tiles that hold 64-bit RISC-V CPU clusters ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [BlackholeA0/L2CPUTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/L2CPUTile/README.md)).
Two Networks-on-Chip (NoCs) link every tile into a wraparound 2D torus ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md), [METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).
Tensix compute tiles have no automatic hardware cache hierarchy between DRAM and on-chip SRAM.
Instead, software explicitly copies data between DRAM and local SRAM scratchpads over the NoC.
The compute units work natively on 32x32 blocks of numbers called tiles ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).

### Reaching Blackhole from a host

A host computer connects to Blackhole over a PCI Express 5.0 x16 link.
Each Blackhole die has two identical PCI Express tiles named PCIe 0 and PCIe 1.
Current boards wire only one PCI Express tile to the host and leave the other idle.
Blackhole p150 boards wire PCIe 0 to the host.
Blackhole p100 boards wire PCIe 1 to the host.
Only PCIe 1 has a direct link to the chip's ARC management tile.
PCIe 0 reaches the ARC management tile over the NoC instead ([BlackholeA0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/PCIExpressTile/README.md)).

The host accesses Blackhole through three PCI Express address windows called Base Address Registers (BARs).
Blackhole exposes BAR 0 at 512 MiB, BAR 2 at 1 MiB, and BAR 4 at 32 GiB ([BlackholeA0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/PCIExpressTile/README.md)).
Host reads and writes to tiles on the NoC pass through 210 configurable address translation windows called TLBs.
Each TLB maps a slice of a BAR onto an aligned region in any tile on the NoC.
BAR 0 contains 32 windows of 2 MiB that support non-rectangular multicast.
BAR 0 also contains 169 more windows of 2 MiB for general use.
One final 2 MiB window in BAR 0 is reserved for the kernel driver.
BAR 4 contains 8 windows of 4 GiB that can expose on-device GDDR6 DRAM directly to the host.
The top 16 MiB of each 4 GiB DRAM bank is still unreachable through those BAR 4 windows ([BlackholeA0/PCIExpressTile/HostToDeviceTLBs.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/PCIExpressTile/HostToDeviceTLBs.md)).

Tiles on the chip can also read and write host memory through the PCI Express tile.
On Blackhole, the NoC-to-host address space is 64 bits wide.
That address space is built from 64 TLB windows of 2^58 bytes each.
The PCI Express controller includes fixed-function DMA engines for bulk transfers.
It also includes an Outbound address translator (iATU) with up to 16 remapping regions ([BlackholeA0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/PCIExpressTile/README.md)).
Baby RISC-V cores have no hardware privilege levels or memory protection.
Enabling the host IOMMU is therefore needed to keep device code inside mapped host memory pages ([SystemSecurity.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/SystemSecurity.md)).

### How Wormhole differs on host access

Wormhole has only one PCI Express tile ([WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md), [WormholeB0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/PCIExpressTile/README.md)).
Wormhole uses a PCI Express 4.0 x16 link.
Wormhole exposes BAR 0 at 512 MiB, BAR 2 at 1 MiB, and BAR 4 at 32 MiB.
Wormhole BAR 4 simply aliases the top 32 MiB of BAR 0.
Wormhole BAR 2 accepts only aligned 32-bit reads and writes ([WormholeB0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/PCIExpressTile/README.md)).
Wormhole has 186 host-to-device TLB windows inside BAR 0.
Those 186 windows split into 156 of 1 MiB, 10 of 2 MiB, and 20 of 16 MiB.
The last 16 MiB window on Wormhole is reserved for the kernel driver.
Wormhole TLB broadcasts target rectangular groups of Tensix tiles only ([WormholeB0/PCIExpressTile/TLBs.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/PCIExpressTile/TLBs.md)).
Wormhole's NoC-to-host address window is 4 GiB minus 128 KiB.
Wormhole relies on the Outbound iATU to remap that window to 64-bit host addresses ([WormholeB0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/PCIExpressTile/README.md)).

### Reaching remote chips over Ethernet

Multi-chip boards and clusters do not always wire PCI Express to every chip ([WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md)).
A Wormhole n300 card carries two chips on one board ([WormholeB0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/PCIExpressTile/README.md)).
Only the local chip on n300 connects to PCI Express ([WormholeB0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/PCIExpressTile/README.md), [BasicEthernetGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/EthernetMultichip/BasicEthernetGuide.md)).
The host reaches the second chip through onboard Ethernet links.
Routing firmware on the Ethernet tiles moves host data and dispatch traffic to and from remote chips ([BasicEthernetGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/EthernetMultichip/BasicEthernetGuide.md)).
Ethernet links let one chip write another chip's memory and registers without crossing the host IOMMU.
All chips joined by device Ethernet therefore share one trust domain ([SystemSecurity.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/SystemSecurity.md)).

## 2. Blocks of the chip

![Blackhole chip blocks and how the host reaches them](../assets/arch/tenstorrent-1.svg)

### Blackhole blocks

A full Blackhole die forms a 17x12 grid of tiles on the NoC ([blackhole_140_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/blackhole_140_arch.yaml)).

- **Tensix compute tiles:** The full die has 140 Tensix tiles arranged in 14 columns by 10 rows ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [blackhole_140_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/blackhole_140_arch.yaml)).
  Blackhole disables defective or harvested Tensix tiles one full 10-tile column at a time.
  Current firmware for p100, p150, and p300 boards leaves 120 Tensix tiles enabled ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md)).
- **DRAM tiles:** The full die has 24 DRAM tiles grouped into 8 sets of 3 tiles ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [blackhole_140_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/blackhole_140_arch.yaml)).
  Each group of 3 DRAM tiles exposes the same 4 GiB bank of GDDR6 memory.
  Blackhole p150 boards provide 32 GiB across 24 DRAM tiles.
  Blackhole p100 boards provide 28 GiB across 21 DRAM tiles ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md)).
  A hardware bug (BH-35) blocks NoC access to the top 16 MiB of every 4 GiB bank ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
  That leaves 4080 MiB (`4,278,190,080` bytes) usable per DRAM bank over the NoC ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md), [blackhole_140_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/blackhole_140_arch.yaml)).
  Each Blackhole DRAM tile also contains one small RISC-V core (called a Baby RISC-V) and local plain L1 RAM ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
  The Blackhole bring-up guide lists 128 KB of L1 for DRAM programmability.
  The bring-up guide states that the runtime has not yet exposed user programming of the DRAM RISC-V cores ([BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md)).
- **L2CPU tiles:** Blackhole includes 4 L2CPU tiles ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md)).
  Each L2CPU tile holds a coherent cluster of four 64-bit RISC-V CPU cores, giving 16 CPU cores total ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [BlackholeA0/L2CPUTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/L2CPUTile/README.md)).
  Each L2CPU core has a private 32 KiB L1 data cache and a private 32 KiB L1 instruction cache.
  Each L2CPU core also has a private 128 KiB L2 cache.
  Each four-core L2CPU cluster shares a 2 MiB L3 cache ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md)).
  Each L2CPU tile connects directly to a local DRAM tile, except where p100 harvests that DRAM bank ([BlackholeA0/L2CPUTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/L2CPUTile/README.md), [BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md)).
  Each L2CPU tile has 256 TLB windows to reach any other tile on the NoC.
  A hardware bug lets L2CPU cores leave reset only once per chip reset ([BlackholeA0/L2CPUTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/L2CPUTile/README.md)).
- **Ethernet tiles:** The full die has 14 Ethernet tiles.
  Blackhole p100 enables 0 Ethernet tiles, while p150 enables 12.
  On p150 boards, 8 Ethernet tiles connect in pairs to four external QSFP-DD cable ports.
  The other 4 enabled Ethernet tiles on p150 are unconnected, so software can still use their RISC-V cores and L1 RAM ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md)).
  Each Blackhole Ethernet tile holds 2 Baby RISC-V cores and 512 KiB of L1 RAM.
  Each Blackhole Ethernet tile also holds 2 NoC connections, 1 NoC overlay, and 3 TX plus 3 RX Ethernet queues ([BlackholeA0/EthernetTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/EthernetTile/README.md)).
- **PCI Express, management, and router tiles:** Blackhole has 2 PCI Express tiles, with 1 active on current boards.
  Blackhole has 1 ARC tile and 1 Security tile for chip and board management.
  Customer workloads do not run on the ARC or Security tiles ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md)).
  Empty grid slots contain only a NoC router and a NoC Interface Unit (NIU) on each NoC ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md), [BlackholeA0/NoC/MemoryMap.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/NoC/MemoryMap.md)).

### How Wormhole differs on chip blocks

A full Wormhole die forms a 10x12 NoC grid ([wormhole_b0_80_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml)).
Wormhole has 80 Tensix tiles on the full die arranged in 8 columns by 10 rows ([WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md), [wormhole_b0_80_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml)).
Wormhole harvests whole Tensix rows instead of columns ([WormholeB0/NoC/Coordinates.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/Coordinates.md)).
Harvesting leaves 72 Tensix tiles on Wormhole n150 and 64 Tensix tiles per chip on Wormhole n300 ([WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md), [WormholeB0/NoC/Coordinates.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/Coordinates.md), [MatrixUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MatrixUnit.md)).
Wormhole has 18 DRAM tiles arranged in 6 groups of 3.
Each Wormhole DRAM group exposes 2 channels of 1 GiB GDDR6, giving 12 channels and 12 GiB total ([WormholeB0/DRAMTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/DRAMTile/README.md)).
Wormhole DRAM tiles have no Baby RISC-V cores and only respond to NoC requests from other tiles ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md), [WormholeB0/DRAMTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/DRAMTile/README.md), [BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md)).
Wormhole has no L2CPU tiles and no Security tile.
Wormhole has 16 Ethernet tiles ([WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md)).
Each Wormhole Ethernet tile has 1 Baby RISC-V core, 256 KiB of L1 RAM, and 2 TX plus 2 RX queues ([WormholeB0/EthernetTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/EthernetTile/README.md)).
Wormhole has 1 PCI Express tile ([WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md)).
Wormhole has 1 ARC tile with a four-core ARC CPU and 512 KiB of cluster shared memory ([WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md), [WormholeB0/ARCTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/ARCTile/README.md)).

## 3. Inside a core

Each Tensix compute tile (often called a Tensix core) holds local SRAM, five small RISC-V control cores, two NoC interfaces, and one Tensix compute coprocessor ([TensixTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/README.md)).

![Inside one Blackhole Tensix core: NoC interfaces, L1 memory, five RISC-V cores and the coprocessor](../assets/arch/tenstorrent-2.svg)

Data flow inside a Blackhole Tensix tile; Wormhole has four separate packers instead of Blackhole's single packer with four `Dst` read interfaces ([TensixTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/README.md), [Packers/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/README.md), [METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).

### L1 scratchpad SRAM

Each Blackhole Tensix tile has 1536 KiB (`1,572,864` bytes) of local scratchpad SRAM called L1 ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md), [blackhole_140_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/blackhole_140_arch.yaml)).
Despite its name, L1 is plain addressable RAM rather than a hardware-managed cache.
Blackhole splits L1 into 32 banks of 48 KiB served by 42 access ports ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md)).
Wormhole has 1464 KiB (`1,499,136` bytes) of L1 split into 16 banks of 91.5 KiB with 16 access ports ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md), [wormhole_b0_80_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml)).
L1 access ports handle 128-bit reads and writes, narrower reads and writes, and integer atomics.
L1 ports also support near-memory accumulation for values written by the packer.
On Blackhole, packer L1 accumulation supports FP32, sign-magnitude INT32, FP16, BF16, sign-magnitude INT8, and UINT8.
Wormhole omits INT8 and UINT8 from packer L1 accumulation ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md)).

### Five Baby RISC-V control cores

Each Tensix tile has five small 32-bit in-order single-issue RISC-V cores called Baby RISC-V cores ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md)).
The five cores are named RISCV B (BRISC), RISCV NC (NCRISC), RISCV T0, RISCV T1, and RISCV T2 ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md), [SoftReset.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/SoftReset.md)).
These cores steer the NoC and the compute coprocessor instead of doing heavy tensor math themselves ([TensixTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/README.md), [METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).
In Tenstorrent's TT-Metalium software, RISCV B and RISCV NC run data-movement kernels over the NoC.
RISCV T0, T1, and T2 run the Unpack, Math, and Pack parts of a compute kernel ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md)).
None of the Baby RISC-V cores support hardware exceptions, traps, privilege levels, an MMU, or memory protection ([BabyRISCV/InstructionSet.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/InstructionSet.md), [SystemSecurity.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/SystemSecurity.md)).

On Blackhole, every Baby RISC-V core implements RV32IM, Zicsr (Control and Status Registers), and Zaamo (L1 atomics).
Blackhole cores also implement bit-manipulation extensions Zba and Zbb, plus the `pack`, `brev8`, and `grevi` instructions.
Blackhole cores also implement the custom `.ttinsn` instruction extension plus subsets of Zicntr, F, and Zfh.
Blackhole RISCV B and NC add the `mret` instruction for returning from interrupts ([BabyRISCV/InstructionSet.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/InstructionSet.md)).
Blackhole RISCV T2 adds a subset of the RISC-V V vector extension with 32 registers of 16 bytes each.
Wormhole's Baby RISC-V cores implement only RV32IM and `.ttinsn` ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md), [BabyRISCV/InstructionSet.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/InstructionSet.md)).
Wormhole Baby RISC-V cores treat `fence` as `nop` and have no CSRs, atomics, floating-point, or vector instructions ([BabyRISCV/InstructionSet.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/InstructionSet.md)).

Each Blackhole Baby RISC-V has core-local data RAM, mapped privately at `MEM_LOCAL_BASE`, for its call stack and local variables.
Blackhole provides 8 KiB of local data RAM on B and NC, and 4 KiB on T0, T1, and T2.
Wormhole provides half as much local data RAM: 4 KiB on B and NC, and 2 KiB on T0, T1, and T2.
Every Baby RISC-V fetches instructions from L1 through a small L0 instruction cache ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md)).
On Blackhole, the T0, T1, and T2 instruction caches can combine up to four adjacent `.ttinsn` instructions into one push ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md), [PushTensixInstruction.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/PushTensixInstruction.md)).
On Wormhole, RISCV NC adds 16 KiB of core-local instruction RAM that only the hardware mover can fill ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md), [Mover.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/Mover.md)).
Blackhole adds a 64-byte (4 lines of 16 bytes) non-coherent write-through L0 data cache between each Baby RISC-V and L1 ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md), [BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md)).
TT-Metalium disables that L0 data cache by default on Blackhole (hardware resets `cfg0.DisLowCash` to 0), and Wormhole does not have one ([BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md), [BabyRISCV/CSRs.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/CSRs.md), [BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md)).

### The Tensix coprocessor

The Tensix coprocessor runs three concurrent custom instruction threads named T0, T1, and T2 ([TensixCoprocessor/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/README.md)).
The coprocessor does not fetch instructions from memory on its own.
Instead, Baby RISC-V cores push 32-bit Tensix instructions into frontend queues using `sw` stores or `.ttinsn` instructions ([PushTensixInstruction.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/PushTensixInstruction.md)).
RISCV T0, T1, and T2 each push instructions to their own thread.
RISCV B can push to any thread whose RISCV T core is held in reset ([TensixCoprocessor/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/README.md)).
RISCV NC cannot push Tensix instructions directly ([PushTensixInstruction.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/PushTensixInstruction.md)).

Each thread passes instructions in strict order through three frontend stages ([TensixCoprocessor/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/README.md)).
First, a macro-op (MOP) Expander expands one `MOP` instruction into a sequence or loop of Tensix instructions ([MOPExpander.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MOPExpander.md)).
Second, a Replay Expander replays stored linear sequences from a 32-entry buffer ([REPLAY.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/REPLAY.md)).
Third, a Wait Gate pauses dispatch until chosen backend units, semaphores, or (on Blackhole) NoC overlay streams are ready ([WaitGate.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/WaitGate.md)).

Past the Wait Gate, instructions enter nine shared backend units ([TensixCoprocessor/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/README.md)):

- **Two Unpackers:** Unpacker 0 moves tiles from L1 into `SrcA` or `Dst` and can apply an XY transpose into `SrcA`.
  Unpacker 1 moves tiles from L1 into `SrcB`.
  Both unpackers convert number formats in hardware, decompress zeros, and support upsampling ([Unpackers/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Unpackers/README.md)).
- **Matrix Unit (FPU):** The FPU executes low-precision (at most 19-bit input) matrix multiply-accumulate (`MVMUL`).
  The FPU also runs elementwise add, subtract, multiply, pooling reductions, and register moves between `SrcA`, `SrcB`, and `Dst` ([MatrixUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MatrixUnit.md)).
- **Vector Unit (SFPU):** The SFPU is a 32-lane single-instruction multiple-data (SIMD) engine for 32-bit floats and 32-bit integers.
  It loads values from `Dst` into its `LReg` vector registers and stores results back to `Dst`.
  The SFPU contains five sub-units (load, simple, multiply-add, round, and store) that `SFPLOADMACRO` can keep busy together.
  The SFPU also provides a per-lane predication flag stack (`FlagStack`) for conditional math.
  Blackhole adds `SFPARECIP`, `SFPGT`, `SFPLE`, and `SFPMUL24` compared to Wormhole ([VectorUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/VectorUnit.md)).
- **Scalar Unit (ThCon):** ThCon provides 64 general-purpose 32-bit registers (GPRs) per thread, or 192 total ([ScalarUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/ScalarUnit.md)).
  ThCon also executes integer math and 32-bit or 128-bit L1 loads, stores, and atomics ([ScalarUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/ScalarUnit.md), [TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md)).
- **Packer:** Blackhole has one packer with four `Dst` read interfaces.
  Wormhole has four separate packers instead.
  The packer writes datums from `Dst` to L1 with optional format conversion, ReLU, edge masking, compression, or L1 accumulation.
  It can also run exponent histogramming and exponent thresholding during packing ([Packers/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/README.md)).
- **Sync, Configuration, Mover, and Misc units:** The Sync Unit holds 8 hardware 4-bit semaphores on both chips.
  The Sync Unit provides 4 mutexes on Blackhole and 7 mutexes on Wormhole.
  Blackhole adds `STREAMWAIT` alongside `STALLWAIT` and `SEMWAIT` ([SyncUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SyncUnit.md)).
  The Configuration Unit reads and writes Tensix backend configuration registers ([TensixCoprocessor/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/README.md), [ConfigurationUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/ConfigurationUnit.md)).
  The Mover copies from L1 or zeros 16-byte-aligned blocks in L1, Tensix backend configuration, or Wormhole RISCV NC instruction RAM ([Mover.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/Mover.md)).

### Coprocessor register files and intra-core links

`SrcA` and `SrcB` each have 2 banks of 64x16 datums, so one bank holds one full 32x32 tile.
Each cell in `SrcA` and `SrcB` is 19 bits wide.
Two banks let unpackers fill one bank while the FPU reads the other, guarded by each bank's `AllowedClient` state.
On Blackhole, each `SrcA` and `SrcB` bank stores an implied data format written by the unpacker, which Wormhole lacks ([SrcASrcB.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SrcASrcB.md)).

`Dst` is a shared register file with 1024 row valid bits ([Dst.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Dst.md)).
`Dst` acts as 1024x16 16-bit values (16 tiles of 32x32) or 512x16 32-bit values (8 tiles of 32x32) ([Dst.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Dst.md), [compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst)).
In default half-sync double-buffering (`dst_full_sync_en = false`), math and packing each use half of `Dst` (8 16-bit tiles or 4 32-bit tiles) at a time ([compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst)).
Blackhole maps `Dst` into RISCV T0, T1, and T2 address space starting at `0xFFBD_8000`, whereas Wormhole does not ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md), [Dst.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Dst.md)).

The SFPU has 17 vector registers (`LReg[0..16]`), each holding 32 lanes of 32 bits.
`LReg[0..7]` are general-purpose registers.
`LReg[8..10]` and `LReg[15]` hold read-only constants.
`LReg[11..14]` are written by broadcast through `SFPCONFIG`.
`LReg[16]` is reserved for `SFPLOADMACRO` ([LReg.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/LReg.md)).

Inside a Tensix tile, RISCV B and T0–T2 exchange 32-bit words through 16 hardware mailboxes up to 4 entries deep.
RISCV NC has no hardware mailboxes ([Mailboxes.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/Mailboxes.md)).
RISCV B can also send 32-bit words to T0–T2 through 3 PCBufs, each 16 entries deep ([PCBufs.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/PCBufs.md)).
Two NIUs and one 64-stream NoC Overlay link the tile to the chip-wide networks ([TensixTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/README.md), [WormholeB0/NoC/Overlay/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/Overlay/README.md)).

## 4. Memories and data movement

### Memory spaces

Every tile has its own local address space, so chip-wide addresses are triples of `(x, y, local_addr)` ([memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst)).
Software moves data explicitly across four memory tiers ([memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst), [METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)):

1. **Host memory:** Reached over PCI Express through TLBs, the iATU, and DMA engines ([BlackholeA0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/PCIExpressTile/README.md)).
2. **Device GDDR6 DRAM:** Blackhole has up to 8 banks of 4 GiB (28 GiB on p100, 32 GiB on p150) ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md)).
   Each Blackhole DRAM bank exposes 4080 MiB over the NoC because of bug BH-35 ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
   Wormhole has 12 GDDR6 channels of 1 GiB each, giving 12 GiB total ([WormholeB0/DRAMTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/DRAMTile/README.md)).
3. **Tile L1 SRAM:** Each Tensix tile holds 1536 KiB of L1 on Blackhole and 1464 KiB on Wormhole ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md)).
   Every local engine and every remote tile over the NoC can read and write a tile's L1 ([memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst)).
4. **Compute registers and private local data RAM:** `SrcA`, `SrcB`, `Dst`, and `LReg` feed the compute units directly ([compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst)).
   Each Baby RISC-V keeps its stack in private local data RAM (`MEM_LOCAL_BASE`) that NoC DMA cannot access ([memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst), [BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md)).

### How the two NoCs move data

Two separate unidirectional 2D torus NoCs connect every tile on the chip ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
NoC #0 moves packets rightward and downward, routing unicast packets along X then Y.
NoC #1 moves packets leftward and upward, routing unicast packets along Y then X.
Routers use cut-through forwarding ([WormholeB0/NoC/RoutingPaths.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/RoutingPaths.md)).
Each physical NoC link multiplexes 16 virtual channels: 12 for requests and 4 for responses ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md), [BlackholeA0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/PCIExpressTile/README.md)).

On Blackhole, each NoC flit (transfer beat) is 512 bits (64 bytes) wide.
Blackhole NoC addresses are 64 bits wide.
One Blackhole NoC packet carries 1 header flit plus up to 256 data flits, or 16,384 bytes ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
Each Blackhole NoC attaches to L1 through 8 dedicated 128-bit ports: 4 for reads and 4 for writes ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md)).
On Wormhole, each NoC flit is 256 bits (32 bytes) wide.
Wormhole NoC addresses are 36 bits wide.
One Wormhole NoC packet carries up to 8,192 bytes ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
Each Wormhole NoC attaches to L1 through 4 128-bit ports: 2 for reads and 2 for writes ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md)).

The NoC supports asynchronous reads, posted or acknowledged writes, multicasts, and remote L1 atomics ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
NoC requests run asynchronously and may finish out of order ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md), [memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst)).
Kernels wait for completion by calling barriers such as `noc_async_read_barrier()` and `noc_async_write_barrier()`, or by polling NIU counters ([memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst), [WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
On Blackhole, Baby RISC-V cores can also use NoC completion interrupts ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).

On Blackhole, hardware multicast supports rectangular, strided, and quadrant-excluded patterns ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md), [BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md)).
Router masks on Blackhole opt non-Tensix and harvested tiles out of broadcasts.
On Wormhole, hardware broadcasts target rectangular groups of Tensix tiles only ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).

Hardware coordinate translation in the NIUs gives NoC #0 and NoC #1 a mostly uniform coordinate space, though broadcast start and end coordinates still swap by NoC direction.
Coordinate translation also shifts harvested tiles to the end of the Tensix range ([BlackholeA0/NoC/Coordinates.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/NoC/Coordinates.md), [WormholeB0/NoC/Coordinates.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/Coordinates.md)).
Blackhole uses combined X/Y translation tables, while Wormhole translates X and Y separately ([BlackholeA0/NoC/Coordinates.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/NoC/Coordinates.md)).
An optional NoC Overlay coprocessor in each Tensix tile (64 streams) and Ethernet tile (32 streams) can stream 16-byte-aligned messages through L1 queues across tiles ([WormholeB0/NoC/Overlay/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/Overlay/README.md)).

### Buffer layouts, Circular Buffers, and multi-chip transfers

TT-Metalium uses lock-step allocation across DRAM banks or L1 banks so one base address works on every bank of that type ([allocator.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/memory/allocator.md), [memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst)).
User DRAM buffers grow upward from the bottom of DRAM.
User L1 buffers grow downward from the top of L1 so they stay clear of per-program Circular Buffers ([allocator.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/memory/allocator.md)).
An **interleaved** buffer spreads pages round-robin across banks ([tensor_layouts.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/tensor_layouts/tensor_layouts.md)).
A **sharded** buffer pins tensor slices to specific cores or DRAM banks using height, width, block, or experimental N-dimensional sharding ([tensor_sharding.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/tensor_sharding/tensor_sharding.md)).

Inside a Tensix core, Circular Buffers (CBs) in L1 act as producer-consumer queues linking reader, compute, and writer kernels.
Producers call `cb_reserve_back` and `cb_push_back` to add tiles.
Consumers call `cb_wait_front` and `cb_pop_front` to read and release tiles ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).
Blackhole supports up to 64 circular buffers per core, while Wormhole supports 32 ([circular_buffer_constants.h](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/hw/inc/api/circular_buffer_constants.h)).

Between chips, neither Blackhole nor Wormhole provides shared global memory.
To move data across chips, software copies data into an Ethernet tile's L1 ([BasicEthernetGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/EthernetMultichip/BasicEthernetGuide.md)).
The Ethernet tile sends that data across the Ethernet link into a peer Ethernet tile's L1 using software flow control or fabric routing ([BasicEthernetGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/EthernetMultichip/BasicEthernetGuide.md), [METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).
The peer chip then moves the data from its Ethernet tile over its own NoC ([BasicEthernetGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/EthernetMultichip/BasicEthernetGuide.md)).

## 5. Starting and finishing a program

### Hardware reset and startup of a core

Register `RISCV_DEBUG_REG_SOFT_RESET_0` (`0xFFB1_21B0`) holds and releases each Baby RISC-V core and coprocessor block.
When released from soft reset, RISCV B starts running at L1 address `0x00000`.
RISCV T0, T1, T2, and NC start at default addresses `0x06000`, `0x0A000`, `0x0E000`, and `0x12000`, or at programmable reset PC overrides.
On Blackhole, those reset PC overrides live in debug registers (`RISCV_DEBUG_REG_TRISC*_RESET_PC` and `RISCV_DEBUG_REG_NCRISC_RESET_PC`).
On Wormhole, those reset PC overrides live in Tensix backend configuration instead.
Soft reset zeros each core's GPRs.
On Blackhole, soft reset also zeros floating-point registers, T2 vector registers, and local data RAM, and returns CSRs to their reset values ([SoftReset.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/SoftReset.md)).
Soft reset does not clear L1, DRAM, or most Tensix configuration state ([SoftReset.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/SoftReset.md), [SystemSecurity.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/SystemSecurity.md)).

### Program lifecycle in TT-Metalium

A host program runs a workload through a fixed sequence of steps ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)):

1. Open a mesh device, treating even a single chip as a 1x1 mesh.
2. Allocate DRAM or L1 buffers and enqueue writes to copy input data onto the chip ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).
3. Create a `Program` containing Circular Buffers, Semaphores, and three kernel roles per core: reader, writer, and compute ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md), [SubDevices.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/SubDevices/SubDevices.md)).
4. Let the runtime compile the compute kernel source three separate times: once for RISCV T0 (Unpack), once for T1 (Math), and once for T2 (Pack).
5. Pass per-core runtime arguments to give each core its slice of work, since Metalium has no built-in thread ID mechanism ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).
6. Let the runtime validate that Circular Buffers do not overlap L1 buffers ([allocator.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/memory/allocator.md)).
   Then enqueue the `MeshWorkload` onto a command queue.
7. Wait for completion and read the output buffers back to the host ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).

### Fast Dispatch, Command Queues, Trace, and Sub-Devices

By default, TT-Metalium runs in **Fast Dispatch** mode.
Fast Dispatch dedicates one on-chip RISC-V core per command queue (often on an unused Ethernet tile) to fetch commands from host memory and launch programs asynchronously.
Setting `TT_METAL_SLOW_DISPATCH_MODE=1` switches to **Slow Dispatch**, where the host CPU drives every transfer and program launch synchronously for debugging ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).

Each command queue runs its commands in strict order ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).
A device supports up to two independent command queues ([AdvancedPerformanceOptimizationsForModels.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md)).
Software often puts compute programs on queue 0 and host I/O on queue 1.
The two queues synchronize through events (`enqueue_record_event` and `enqueue_wait_for_event` in C++, or `record_event` and `wait_for_event` in TT-NN) ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md), [AdvancedPerformanceOptimizationsForModels.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md)).
For repeated fixed-shape graphs, **Metal Trace** records dispatch commands into a pre-allocated DRAM trace region (`trace_region_size`).
A single host call can then replay that full trace on device ([AdvancedPerformanceOptimizationsForModels.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md)).

**Sub-Devices** split a chip's cores into separate groups that track completion separately and can each keep their own local L1 allocator.
Programs running on different sub-devices coordinate through persistent **global semaphores** and **global circular buffers** ([SubDevices.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/SubDevices/SubDevices.md)).
Across multiple chips, programs start and finish independently on each chip.
Multi-chip kernels therefore use explicit handshakes or collective communication protocols before sending data or exiting ([BasicEthernetGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/EthernetMultichip/BasicEthernetGuide.md)).

## 6. Weight and number formats

### Storage formats in DRAM and L1

All values inside one tile share the same number format ([tiles.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst)).
Every 32x32 tile holds 1,024 datums ([data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp)).
Block floating-point (BFP) tiles add 64 shared exponent bytes, or 1 byte per 16 datums ([FloatBitPatterns.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/FloatBitPatterns.md), [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp)).

| Format | 32x32 tile bytes | Source |
|---|---:|---|
| FP32 | 4,096 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |
| TF32 | 4,096 (inferred) | [Packers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/FormatConversion.md) |
| BF16 | 2,048 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |
| FP16 | 2,048 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |
| FP8 | 1,024 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |
| BFP8 / BFP8a | 1,088 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |
| BFP4 / BFP4a | 576 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |
| BFP2 / BFP2a | 320 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |
| INT32 | 4,096 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |
| INT16 | 2,048 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |
| INT8 / UINT8 | 1,024 | [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp) |

TF32 stores 1 sign bit, 8 exponent bits, and 10 mantissa bits inside a 32-bit word with 13 low zero bits.
BF16 uses 1 sign bit, 8 exponent bits, and 7 mantissa bits.
FP16 uses 1 sign bit, 5 exponent bits, and 10 mantissa bits ([Packers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/FormatConversion.md)).
Blackhole supports both FP8 E5M2 and FP8 E4M3 in its unpackers (`Unp_LF8_4b_exp`) and packer (`Pac_LF8_4b_exp`).
Wormhole supports FP8 E5M2 only ([Unpackers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Unpackers/FormatConversion.md), [Packers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/FormatConversion.md)).
INT32, INT16, and INT8 in the Tensix packer use sign-magnitude encoding rather than two's complement.
UINT8 is a standard unsigned 8-bit integer ([Packers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/FormatConversion.md)).

In BFP formats, each datum stores 1 sign bit and explicit magnitude bits (7, 3, or 1 bit) with no hidden leading `1` ([Packers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/FormatConversion.md), [data_formats.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/data_formats/data_formats.md)).
BFP8, BFP4, and BFP2 share an 8-bit exponent per 16 datums (called the "b" family in `tt-metal`, such as `Bfp8_b`) ([FloatBitPatterns.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/FloatBitPatterns.md), [data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp)).
BFP8a, BFP4a, and BFP2a share a 5-bit exponent zero-extended to 1 byte per 16 datums ([FloatBitPatterns.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/FloatBitPatterns.md), [Packers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/FormatConversion.md)).
Two BFP4 datums pack into each byte.
Four BFP2 datums pack into each byte ([Packers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/FormatConversion.md)).
BFP8 and BFP4 are common weight formats for large language models ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).

### Hardware conversion and math fidelity

Unpackers convert compact L1 formats—such as BFP8, BFP4, BFP2, and FP8—into `SrcA`, `SrcB`, or `Dst` register formats in hardware ([Unpackers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Unpackers/FormatConversion.md)).
Each 19-bit cell in `SrcA` and `SrcB` holds TF32, BF16, FP16, sign-magnitude Integer "8" (10-bit magnitude), or opaque 16-bit data ([SrcASrcB.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SrcASrcB.md)).
In `Dst`, 16-bit cells hold BF16, FP16, Integer "8", or opaque 16-bit data.
In `Dst`, 32-bit cells hold FP32 or sign-magnitude Integer "32" ([Dst.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Dst.md)).
In `LReg`, the SFPU handles FP32, unsigned 32-bit integers, two's-complement INT32, and sign-magnitude INT32 ([LReg.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/LReg.md)).
Leaving `Dst`, the packer runs an early conversion and a late conversion, including computing shared exponents for BFP outputs.
On Blackhole, the packer's late BFP shared-exponent width follows `LateFromFormat`: 8 bits from FP32, TF32, or BF16, and 5 bits from FP16.
On Wormhole, the packer's late BFP shared-exponent width follows `LateToFormat` instead ([Packers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/FormatConversion.md)).

Each FPU multiply pass consumes at most 5 bits of `SrcA` mantissa (implicit `1` plus 4 bits in phase 0) and at most 7 bits of `SrcB` mantissa (implicit `1` plus 6 bits in phase 0) ([MVMUL.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MVMUL.md), [SrcASrcB.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SrcASrcB.md)).
Software chooses 1 to 4 **math fidelity phases**—LoFi (1), HiFi2 (2), HiFi3 (3), or HiFi4 (4)—to trade precision against work ([matrix_engine.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/matrix_engine/matrix_engine.md), [SrcASrcB.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SrcASrcB.md)).
FP8, BFP4, and BFP2 need 1 phase for full precision.
BFP8 needs 2 phases for full precision.
BF16 needs 4 phases for full precision.
TF32 and FP16 always drop the lowest mantissa bit of `SrcA` even at 4 phases ([SrcASrcB.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SrcASrcB.md)).
Arbitrary 8-bit integers in `SrcA` and `SrcB` need 4 phases, and `SrcA` ignores the top two bits of its 10-bit integer magnitude (leaving -255 through +255) ([SrcASrcB.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SrcASrcB.md), [MatrixUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MatrixUnit.md), [MVMUL.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MVMUL.md)).
Accumulation into `Dst` always uses full `Dst` width (FP32, BF16, FP16, or INT32) at every fidelity level ([SrcASrcB.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SrcASrcB.md)).

### Floating-point quirks

Both Blackhole and Wormhole differ from IEEE 754 floating-point rules.
The Matrix Unit (FPU) flushes denormals to zero.
The FPU treats all-ones exponents (255 in FP32, TF32, and BF16; 31 in FP16) as large finite values rather than IEEE NaN or infinity.
FP16 has no NaN bit pattern in either the FPU or the SFPU.
The Vector Unit (SFPU) supports FP32 infinity and NaN while flushing denormals to zero.
Blackhole's SFPU always outputs canonical FP32 NaN (`0x7fc00000`).
Wormhole's SFPU outputs a variable non-zero NaN mantissa with the lowest bit set ([FloatBitPatterns.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/FloatBitPatterns.md)).
Each Tensix tile records sticky exception flags for FPU underflow, FPU overflow, INT32 saturation, and SFPU NaN, infinity, denormal, and overflow in `RISCV_DEBUG_REG_FPU_STICKY_BITS` ([special_values.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Handling_Special_Value/special_values.md)).

## 7. One matrix multiply

This walkthrough multiplies matrix `A` (`M x K`) by matrix `B` (`K x N`) into output matrix `C` (`M x N`) using Tenstorrent's tiled matrix multiply flow ([matrix_engine.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/matrix_engine/matrix_engine.md)).
Both inputs are padded to multiples of 32x32 tiles ([tiles.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst)).
Each 32x32 tile is stored as four contiguous 16x16 faces (`F0`, `F1`, `F2`, `F3`) in row-major order ([tiles.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst), [tensor_layouts.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/tensor_layouts/tensor_layouts.md)).

Hardware `MVMUL` computes `Dst[8x16] += SrcB[8x16] @ SrcA[16x16]` ([MVMUL.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MVMUL.md)).
Because `SrcB` sits on the left of `@`, matrix multiply swaps the usual operand slots ([matmul.h](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/hw/inc/api/compute/matmul.h)).
Unpacker 1 loads `in0` (matrix `A`) into `SrcB`, and Unpacker 0 loads `in1` (matrix `B`) into `SrcA` ([llk_unpack_AB_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h), [llk_math_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_math_matmul.h)).

1. **Place the inputs:** Tilized matrices `A` and `B` live in DRAM or already sharded in L1 ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
   Large 2D matmuls commonly interleave inputs across DRAM banks, while decode matmuls often width-shard weights across DRAM banks ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md), [Saturating_DRAM_bandwidth.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md)).
2. **Fetch tiles into L1 (Reader core):** A data-movement core (BRISC or NCRISC) calls `cb_reserve_back` to claim space in double-buffered input Circular Buffers ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md), [data_reuse.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/prog_examples/matmul_multi_core_optimized/data_reuse.md)).
   The core issues asynchronous NoC reads from DRAM, or receives NoC multicasts from sender cores in multi-core matmul ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md), [Saturating_DRAM_bandwidth.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md)).
   It then waits on `noc_async_read_barrier` and publishes the tiles with `cb_push_back` ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).
3. **Unpack into `SrcB` and `SrcA` (RISCV T0):** T0 calls `cb_wait_front` and sets tile addresses and optional transpose on Unpacker 0 ([compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst), [llk_unpack_AB_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h)).
   `UNPACR` reads tiles from L1 and converts formats such as BFP8 or FP8 in hardware into `SrcB` (for `A`) and `SrcA` (for `B`) ([Unpackers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Unpackers/FormatConversion.md), [llk_unpack_AB_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h)).
   `UNPACR` then flips `AllowedClient` to `MatrixUnit` (`FlipSrc`) and switches to the alternate `Src` bank for the next tile ([SrcASrcB.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SrcASrcB.md), [llk_unpack_AB_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h)).
4. **Multiply faces and accumulate into `Dst` (RISCV T1):** T1 claims a half of `Dst` with `tile_regs_acquire` ([compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst), [reg_api.h](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/hw/inc/api/compute/reg_api.h)).
   When `Dst` rows have been marked undefined by `ZEROACC`, the first `MVMUL` reads them as zero instead of adding to old values ([MVMUL.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MVMUL.md), [ZEROACC.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/ZEROACC.md)).
   T1 triggers a MOP template that runs a 16-instruction `MVMUL` replay sequence to compute all four 16x16 output faces (`B0A0+B1A2`, `B0A1+B1A3`, `B2A0+B3A2`, `B2A1+B3A3`).
   Each 16x16 face product takes two 8x16 `MVMUL` instructions.
   The MOP repeats that replay sequence once per configured fidelity phase (`LoFi` through `HiFi4`).
   For multi-tile subblocks (`rt_dim` by `ct_dim`), T1 reuses one operand tile across rows or columns before releasing `SrcA` and `SrcB` (`CLR_A`/`CLR_B`) ([llk_math_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_math_matmul.h)).
   On Blackhole, dynamic-throttling block matmul kernels check the firmware throttle counter at L1 address `0x10` ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md), [matmul.h](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/hw/inc/api/compute/matmul.h)).
   When that counter is odd, T1 switches to a MOP that inserts `NOP` instructions between `MVMUL`s ([llk_math_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_math_matmul.h)).
5. **Handle large `K` reductions:** One output subblock must fit in available `Dst` tiles: at most 8 tiles in 16-bit half-sync or 4 tiles in 32-bit half-sync ([compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst), [LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
   When a core produces more output tiles than fit in `Dst` across multiple `K` blocks, earlier `K` blocks can pack partial sums into an intermediate CB (`c_24`) and reload them with `copy_tile` ([data_reuse.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/prog_examples/matmul_multi_core_optimized/data_reuse.md)).
   Alternatively, hardware packer L1 accumulation (`packer_l1_acc`) adds partial sums directly into L1 ([matrix_engine.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/matrix_engine/matrix_engine.md)).
6. **Pack results to L1 (RISCV T2):** T1 commits `Dst` with `tile_regs_commit`, and T0 frees consumed input tiles with `cb_pop_front`.
   T2 reserves output space with `cb_reserve_back` and waits on `tile_regs_wait` ([compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst)).
   T2 runs a MOP of `PACR` instructions that reads `Dst` using up to 4 read interfaces on Blackhole, or 4 packers on Wormhole ([PACR.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/PACR.md), [llk_pack.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_pack.h)).
   The packer applies optional ReLU and format conversion while writing the output tile into the output CB ([PACR.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/PACR.md), [Packers/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/README.md)).
   T2 then calls `cb_push_back` and releases `Dst` with `tile_regs_release` ([compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst)).
   `tile_regs_release` runs `ZEROACC` to mark that `Dst` half undefined for the next math iteration ([reg_api.h](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/hw/inc/api/compute/reg_api.h), [llk_pack_common.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_pack_common.h)).
7. **Write out or keep in L1 (Writer core):** The writer core waits on `cb_wait_front` ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).
   It writes finished tiles to DRAM over the NoC with `noc_async_write_page` and `noc_async_write_barrier`, or leaves sharded outputs in L1 for the next op ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md), [LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
   Finally, the writer core releases the CB slot with `cb_pop_front` ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md)).

## 8. One LLM token

Autoregressive language models run in two modes: **prefill** and **decode**.
Prefill processes a full prompt in bulk with DRAM-interleaved activations and 2D matmuls to fill the key-value (KV) cache.
Decode generates one new token per step.
The LLM guide in `tt-metal` documents the decode pipeline below for Wormhole ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
Mapping the same software pipeline onto Blackhole's up to 8 DRAM banks, 120 enabled Tensix tiles, and 1536 KiB L1 follows from the shared TT-Metalium programming model and SoC descriptors (inferred) ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md), [METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md), [BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [blackhole_140_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/blackhole_140_arch.yaml)).

In decode mode, sequence length is 1 and up to 32 users pack into one 32-row tile height ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
Activations generally stay width-sharded in L1 SRAM across layers to avoid DRAM round-trips ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md), [FlashAttention.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashAttention.md)).
Model weights live in DRAM, often stored in BFP8 or BFP4.
The full decode forward pass is commonly captured and replayed with Metal Trace so the host does not dispatch each op separately ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).

The decode steps below follow one token through a decoder-only transformer. Sources: ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md), [FlashAttention.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashAttention.md), [FlashDecode.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashDecode.md); Blackhole mapping and SFPU softmax role (inferred)).

1. **Send token IDs and embed on chip:** The host writes token IDs into a persistent device input buffer so traced buffer addresses do not change ([AdvancedPerformanceOptimizationsForModels.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md)).
   Decode position IDs stay in an on-device tensor.
   Embedding lookup runs on device because token IDs are smaller than full embedding vectors over PCI Express.
2. **Pre-attention RMSNorm:** On a single chip, RMSNorm normalizes the width-sharded L1 activation locally.
   On multiple chips, each chip computes local statistics, exchanges them with `AllGather`, and finishes global normalization.
   Norm weights can sit in DRAM as row-major 32-element sticks to avoid tile height padding ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
3. **Fused QKV projection:** A DRAM-sharded matmul places one reader core near each DRAM bank: up to 8 banks on Blackhole (inferred), or 12 banks on Wormhole ([Saturating_DRAM_bandwidth.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md), [LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md), [BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [blackhole_140_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/blackhole_140_arch.yaml)).
   Each reader streams width-sharded QKV weights from its bank while worker cores receive the L1 activation by NoC multicast ([Saturating_DRAM_bandwidth.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md), [LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
4. **Split heads and apply RoPE:** `nlp_create_qkv_heads_decode` splits the fused QKV output into Q, K, and V height-sharded in L1 across batch cores.
   A fused rotary position embedding (RoPE) op rotates Q and K in L1 using position-indexed cos/sin tables and a tile-sized transformation matrix.
5. **Update the KV cache:** `paged_update_cache` writes the new K and V vectors into the paged KV cache in DRAM at each user's current position ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
6. **Decode attention:** `paged_scaled_dot_product_attention_decode` processes the full Q at once and streams K and V chunks (power-of-two multiples of 32) from DRAM into double-buffered L1 circular buffers ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md), [FlashAttention.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashAttention.md), [FlashDecode.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashDecode.md)).
   Work splits across batch, KV heads, and sequence chunks, up to `max_cores_per_head_batch` cores per head-batch ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md), [FlashDecode.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashDecode.md)).
   The kernel runs matrix products on the FPU and handles causality on device without an explicit mask tensor ([FlashAttention.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashAttention.md), [FlashDecode.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashDecode.md), [LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
   Online softmax runs on the SFPU (inferred) ([FlashAttention.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashAttention.md), [VectorUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/VectorUnit.md)).
7. **Output projection and residual add:** `nlp_concat_heads_decode` rejoins the attention heads.
   A DRAM-sharded matmul applies the output projection `wo`.
   Multi-chip runs reduce partial sums over Ethernet with `ReduceScatter` or `AllReduce`.
   An L1 elementwise add merges the result into the residual stream.
8. **Pre-MLP RMSNorm and gated MLP:** After another RMSNorm, DRAM-sharded matmuls compute `FF1(x)` and `FF3(x)`.
   A fused multiply computes `SiLU(w1_out) * w3_out`.
   Another DRAM-sharded matmul (`FF2`) projects back to the hidden width.
   An optional multi-chip collective reduces partial sums across chips.
   A residual add then finishes the layer.
   Steps 2 through 8 repeat for every decoder layer, freeing temporary tensors along the way.
9. **Final RMSNorm and LM head:** A final RMSNorm feeds the language-model (LM) head.
   The LM head splits large vocabulary weights into chunks, runs iterated DRAM-sharded matmuls, and concatenates the logits.
10. **Sample and advance:** On-device untilizing and sampling (such as greedy argmax, or top-k/top-p) pick the next token ID.
    The chip sends that token ID back to the host over PCI Express.
    An on-device add increments the position tensor for the next decode step ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).

## 9. What a model or compiler must respect

### Shapes, tiling, and core grids

- **32x32 tiles:** Tensors in tiled layout must pad their last two dimensions to multiples of 32, built from four 16x16 faces per tile ([tiles.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst), [tile_constants.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/tile_constants.hpp)).
  Matrix multiply inputs should be padded with zeros ([tiles.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst)).
  Attention masks on tile-padded columns should use a large finite negative value (such as `-1e3`) rather than `-inf`, because `-inf - (-inf)` yields `NaN` in softmax ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
- **Unsupported small matmul shapes:** Hardware `MVMUL` always multiplies `8x16` by `16x16` into `8x16`, so shorter inputs leave lanes unused ([matrix_engine.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/matrix_engine/matrix_engine.md), [MVMUL.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MVMUL.md)).
  A `16x16` by `16x16` matmul is unsupported in the Blackhole Low-Level Kernel (LLK) library.
  Transposing a `32x16` right-hand matmul tile is also unsupported in the Blackhole LLK ([llk_math_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_math_matmul.h)).
- **Harvested grids and shard divisibility:** Current Blackhole boards provide 120 Tensix cores after harvesting two 10-tile columns ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md)).
  Wormhole boards provide 72 Tensix cores on n150 (1 harvested row) or 64 cores per chip on n300 (2 harvested rows) ([WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md), [WormholeB0/NoC/Coordinates.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/Coordinates.md)).
  Tensor shards should divide evenly into whole 32x32 tiles.
  DRAM-sharded matmul requires exact divisibility with no padding ([LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).

### Alignment rules

| Path | Blackhole | Wormhole | Source |
|---|---:|---:|---|
| NoC DRAM read | 64 B | 32 B | [BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md) |
| NoC DRAM write | 16 B | 16 B | [BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md) |
| NoC PCIe read | 64 B | 32 B | [BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md) |
| NoC PCIe write | 16 B | 16 B | [BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md) |
| NoC L1 read / write | 16 B | 16 B | [BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md) |

The TT-Metalium allocator aligns DRAM and L1 buffers to `DRAM_ALIGNMENT` and pads unaligned pages or shards ([allocator.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/memory/allocator.md)).
The Mover, NoC Overlay messages, and Ethernet transfers all require 16-byte alignment in L1 ([Mover.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/Mover.md), [WormholeB0/NoC/Overlay/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/Overlay/README.md), [BasicEthernetGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/EthernetMultichip/BasicEthernetGuide.md)).
Tensix processors are little-endian ([tiles.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst)).

### Architectural capacity limits

- **L1 SRAM:** Each Tensix tile holds 1536 KiB on Blackhole and 1464 KiB on Wormhole, minus the region reserved for firmware, kernel code, and runtime metadata ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md), [allocator.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/memory/allocator.md)).
  On Blackhole, ARC firmware writes a 32-bit throttle counter to L1 address `0x10` at runtime, so `tt-metal` reserves `0x10` through `0x1F` ([TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md)).
- **DRAM capacity:** Blackhole offers up to 8 banks of 4 GiB (28 GiB on p100, 32 GiB on p150) with 4080 MiB usable per bank over the NoC because of bug BH-35 ([BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md), [WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
  Wormhole offers 12 channels of 1 GiB, or 12 GiB total ([WormholeB0/DRAMTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/DRAMTile/README.md)).
  Lock-step allocation reserves identical byte counts across every bank, so small or uneven buffers waste space on unused banks ([allocator.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/memory/allocator.md), [memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst)).
- **`Dst`, CBs, packets, and stacks:** `Dst` holds 8 (16-bit) or 4 (32-bit) tiles in default half-sync mode, or 16 and 8 in full-sync mode ([compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst)).
  A core allows up to 64 circular buffers on Blackhole and 32 on Wormhole ([circular_buffer_constants.h](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/hw/inc/api/circular_buffer_constants.h)).
  One NoC packet carries at most 16,384 bytes on Blackhole and 8,192 bytes on Wormhole ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
  Core-local data RAM holds 8 KiB (B/NC) or 4 KiB (T0–T2) on Blackhole, and 4 KiB or 2 KiB on Wormhole ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md)).
  Stack addresses in private local data RAM (`MEM_LOCAL_BASE`) cannot be passed to NoC DMA ([memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst), [BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md)).

### Compiler, hardware-bug, and runtime rules

- **No traps and no misaligned fixup:** Baby RISC-V cores never trap, so compilers must not emit unsupported instructions or misaligned loads and stores.
  On Blackhole with `F` or `Zfh` enabled, compilers must never emit `fdiv` or `fsqrt`, because both hang the core.
  Compilers must use `fcsr` on Blackhole because `fflags` and `frm` do not exist.
  Compilers must also note that `fcvt.w.s` on Blackhole rounds to nearest even instead of truncating ([BabyRISCV/InstructionSet.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/InstructionSet.md)).
- **Blackhole L0 data cache:** Because Blackhole's 64-byte L0 data cache is non-coherent, software that enables it must flush the cache (with `fence`, an atomic instruction, or TT-Metalium's `invalidate_l1_cache()`) before reading L1 data written by another core or the NoC ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md), [BabyRISCV/MemoryOrdering.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/MemoryOrdering.md), [BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md)).
- **NoC safety and Blackhole errata:** Software must always place the initiating NIU's own coordinates in read return and write-acknowledgment fields ([SystemSecurity.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/SystemSecurity.md)).
  Software must never access a clock-disabled tile's L1 or RISC-V registers or leave one unmasked inside a multicast rectangle ([SystemSecurity.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/SystemSecurity.md), [WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
  On Blackhole, broadcasts from PCIe, L2CPU, DRAM, or ARC tiles must exclude the sending tile because of bug BH-89 ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md)).
  On Blackhole, `NOC_CMD_WR_INLINE` is unsafe for L1 writes ([WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md), [BlackholeA0/NoC/MemoryMap.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/NoC/MemoryMap.md)).
  On Blackhole, NoC accesses to a Baby RISC-V's NoC-visible local data RAM mapping can hang the tile (and spread to the NoC and host) while any RISC-V core in that tile is running (bug TEN-4534) ([BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md)).
- **Metal Trace restrictions:** Metal Trace only captures pre-compiled device operations: it cannot capture host reads and writes or command-queue events ([AdvancedPerformanceOptimizationsForModels.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md), [TraceCorrectness.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/TraceCorrectness.md)).
  Trace replay reuses fixed tensor shapes and buffer addresses without running the allocator, so traced buffers must not change size or address between replays ([AdvancedPerformanceOptimizationsForModels.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md), [LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md)).
  New buffers allocated after trace capture can overlap temporary addresses reused by replay ([TraceCorrectness.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/TraceCorrectness.md)).

## 10. Our software, files, sources

### Our public software

- [XylolabsInc/tt-strata](https://github.com/XylolabsInc/tt-strata): Runs models too large for the chips' memory. See its results pages for measured results.
- [XylolabsInc/tensix-kernels](https://github.com/XylolabsInc/tensix-kernels): Kernels for Tensix processors.
- [XylolabsInc/tensix-runner](https://github.com/XylolabsInc/tensix-runner): Runner for Tensix processors.

### Source repositories

- `tenstorrent/tt-isa-documentation` at commit `1c219aa06ec26f76d6ef866f1fa83e29ab679c07` ([README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/README.md))
- `tenstorrent/tt-metal` at commit `84cf6a9540af70aeeea21a73e8d842d60d9445f4` ([METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md))
- `tenstorrent/tt-llk` at commit `36b092e8e195f706a081e1be92e2fd75e98e50b4` (frozen repo; ongoing LLK code moved to `tt-metal/tt_metal/tt-llk`) ([README.md](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/README.md))

### Source files cited

- **tt-isa-documentation:**
  [README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/README.md),
  [BlackholeA0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/README.md),
  [BlackholeA0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/PCIExpressTile/README.md),
  [BlackholeA0/PCIExpressTile/HostToDeviceTLBs.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/PCIExpressTile/HostToDeviceTLBs.md),
  [BlackholeA0/NoC/Coordinates.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/NoC/Coordinates.md),
  [BlackholeA0/NoC/MemoryMap.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/NoC/MemoryMap.md),
  [BlackholeA0/L2CPUTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/L2CPUTile/README.md),
  [BlackholeA0/EthernetTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/BlackholeA0/EthernetTile/README.md),
  [WormholeB0/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/README.md),
  [WormholeB0/NoC/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/README.md),
  [WormholeB0/NoC/Coordinates.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/Coordinates.md),
  [WormholeB0/NoC/RoutingPaths.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/RoutingPaths.md),
  [WormholeB0/NoC/Overlay/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/NoC/Overlay/README.md),
  [WormholeB0/PCIExpressTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/PCIExpressTile/README.md),
  [WormholeB0/PCIExpressTile/TLBs.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/PCIExpressTile/TLBs.md),
  [WormholeB0/DRAMTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/DRAMTile/README.md),
  [WormholeB0/EthernetTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/EthernetTile/README.md),
  [WormholeB0/ARCTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/WormholeB0/ARCTile/README.md),
  [SystemSecurity.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/SystemSecurity.md),
  [TensixTile/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/README.md),
  [TensixTile/L1.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/L1.md),
  [TensixTile/Mover.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/Mover.md),
  [TensixTile/SoftReset.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/SoftReset.md),
  [TensixTile/BabyRISCV/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/README.md),
  [TensixTile/BabyRISCV/CSRs.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/CSRs.md),
  [TensixTile/BabyRISCV/InstructionSet.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/InstructionSet.md),
  [TensixTile/BabyRISCV/MemoryOrdering.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/MemoryOrdering.md),
  [TensixTile/BabyRISCV/Mailboxes.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/Mailboxes.md),
  [TensixTile/BabyRISCV/PCBufs.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/PCBufs.md),
  [TensixTile/BabyRISCV/PushTensixInstruction.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/BabyRISCV/PushTensixInstruction.md),
  [TensixTile/TensixCoprocessor/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/README.md),
  [TensixTile/TensixCoprocessor/ConfigurationUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/ConfigurationUnit.md),
  [TensixTile/TensixCoprocessor/MatrixUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MatrixUnit.md),
  [TensixTile/TensixCoprocessor/VectorUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/VectorUnit.md),
  [TensixTile/TensixCoprocessor/ScalarUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/ScalarUnit.md),
  [TensixTile/TensixCoprocessor/SyncUnit.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SyncUnit.md),
  [TensixTile/TensixCoprocessor/SrcASrcB.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/SrcASrcB.md),
  [TensixTile/TensixCoprocessor/Dst.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Dst.md),
  [TensixTile/TensixCoprocessor/LReg.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/LReg.md),
  [TensixTile/TensixCoprocessor/MVMUL.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MVMUL.md),
  [TensixTile/TensixCoprocessor/ZEROACC.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/ZEROACC.md),
  [TensixTile/TensixCoprocessor/MOPExpander.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/MOPExpander.md),
  [TensixTile/TensixCoprocessor/REPLAY.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/REPLAY.md),
  [TensixTile/TensixCoprocessor/WaitGate.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/WaitGate.md),
  [TensixTile/TensixCoprocessor/PACR.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/PACR.md),
  [TensixTile/TensixCoprocessor/FloatBitPatterns.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/FloatBitPatterns.md),
  [TensixTile/TensixCoprocessor/Unpackers/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Unpackers/README.md),
  [TensixTile/TensixCoprocessor/Unpackers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Unpackers/FormatConversion.md),
  [TensixTile/TensixCoprocessor/Packers/README.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/README.md),
  [TensixTile/TensixCoprocessor/Packers/FormatConversion.md](https://github.com/tenstorrent/tt-isa-documentation/blob/1c219aa06ec26f76d6ef866f1fa83e29ab679c07/TensixTile/TensixCoprocessor/Packers/FormatConversion.md).
- **tt-metal:**
  [METALIUM_GUIDE.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/METALIUM_GUIDE.md),
  [tt_metal/soc_descriptors/blackhole_140_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/blackhole_140_arch.yaml),
  [tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/soc_descriptors/wormhole_b0_80_arch.yaml),
  [tt_metal/api/tt-metalium/data_formats/tile_constants.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/tile_constants.hpp),
  [tt_metal/api/tt-metalium/data_formats/data_format.hpp](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/api/tt-metalium/data_formats/data_format.hpp),
  [tt_metal/hw/inc/api/circular_buffer_constants.h](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/hw/inc/api/circular_buffer_constants.h),
  [tt_metal/hw/inc/api/compute/matmul.h](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/hw/inc/api/compute/matmul.h),
  [tt_metal/hw/inc/api/compute/reg_api.h](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tt_metal/hw/inc/api/compute/reg_api.h),
  [tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Blackhole/BlackholeBringUpProgrammingGuide.md),
  [tech_reports/memory/allocator.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/memory/allocator.md),
  [tech_reports/tensor_layouts/tensor_layouts.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/tensor_layouts/tensor_layouts.md),
  [tech_reports/tensor_sharding/tensor_sharding.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/tensor_sharding/tensor_sharding.md),
  [tech_reports/matrix_engine/matrix_engine.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/matrix_engine/matrix_engine.md),
  [tech_reports/data_formats/data_formats.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/data_formats/data_formats.md),
  [tech_reports/Handling_Special_Value/special_values.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Handling_Special_Value/special_values.md),
  [tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/Saturating_DRAM_bandwidth/Saturating_DRAM_bandwidth.md),
  [tech_reports/FlashAttention/FlashAttention.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashAttention.md),
  [tech_reports/FlashAttention/FlashDecode.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/FlashAttention/FlashDecode.md),
  [tech_reports/LLMs/llms.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/LLMs/llms.md),
  [tech_reports/SubDevices/SubDevices.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/SubDevices/SubDevices.md),
  [tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/AdvancedPerformanceOptimizationsForModels.md),
  [tech_reports/AdvancedPerformanceOptimizationsForModels/TraceCorrectness.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/AdvancedPerformanceOptimizationsForModels/TraceCorrectness.md),
  [tech_reports/EthernetMultichip/BasicEthernetGuide.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/EthernetMultichip/BasicEthernetGuide.md),
  [tech_reports/prog_examples/matmul_multi_core_optimized/data_reuse.md](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/tech_reports/prog_examples/matmul_multi_core_optimized/data_reuse.md),
  [docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/tiles.rst),
  [docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/memory_for_kernel_developers.rst),
  [docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst](https://github.com/tenstorrent/tt-metal/blob/84cf6a9540af70aeeea21a73e8d842d60d9445f4/docs/source/tt-metalium/tt_metal/advanced_topics/compute_engines_and_dataflow_within_tensix.rst).
- **tt-llk:**
  [README.md](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/README.md),
  [tt_llk_blackhole/llk_lib/llk_math_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_math_matmul.h),
  [tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_unpack_AB_matmul.h),
  [tt_llk_blackhole/llk_lib/llk_pack.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_pack.h),
  [tt_llk_blackhole/llk_lib/llk_pack_common.h](https://github.com/tenstorrent/tt-llk/blob/36b092e8e195f706a081e1be92e2fd75e98e50b4/tt_llk_blackhole/llk_lib/llk_pack_common.h).

Tenstorrent, Tensix, Wormhole and Blackhole are trademarks of Tenstorrent, used here only to name the hardware. This page is not affiliated with or endorsed by Tenstorrent.
