// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! PCIe NPU card 64-bit instruction encoding, decoding, and disassembly.

use serde::{Deserialize, Serialize};
use std::fmt;

// --- PCIe NPU card Local Core SRAM Memory Map ---
pub const SRAM_ACT_0A: u32 = 0x0000_0000;
pub const SRAM_ACT_1A: u32 = 0x0010_0000;
pub const SRAM_ACT_2A: u32 = 0x0020_0000;
pub const SRAM_ACT_0B: u32 = 0x0030_0000;
pub const SRAM_ACT_1B: u32 = 0x0040_0000;
pub const SRAM_ACT_2B: u32 = 0x0050_0000;
pub const SRAM_DUMMY_SCRATCH: u32 = 0x0060_0040;
pub const SRAM_IMEM_BASE: u32 = 0x0080_0000;
pub const SRAM_DONE_DOORBELL: u32 = 0x0081_ffc0;
pub const SRAM_PARAM_BASE: u32 = 0x0090_0000;
pub const SRAM_LUT_BASE: u32 = 0x00a0_0000;
pub const SRAM_WEIGHT_B0: u32 = 0x00b0_0000;
pub const SRAM_WEIGHT_B1: u32 = 0x00b2_0000;
pub const SRAM_GLOBAL_IMEM_BASE: u32 = 0x0880_0000;
pub const SRAM_GLOBAL_SCRATCH: u32 = 0x08c0_0000;
pub const SRAM_CLUSTER_L2_BASE: u32 = 0x0900_0000;
pub const SRAM_BCAST_SCRATCH: u32 = 0x0bc0_0000;

// --- PCIe NPU card Hardware Scoreboard Unit Bitmasks ---
pub const DEP_MAC0: u16 = 0x0001;
pub const DEP_MAC1: u16 = 0x0002;
pub const DEP_MAC_ENG: u16 = DEP_MAC0 | DEP_MAC1;
pub const DEP_MAC_OUT: u16 = 0x0004;
pub const DEP_VEC: u16 = 0x0008;
pub const DEP_SFU: u16 = 0x0010;
pub const DEP_DMA_ACT_LOAD: u16 = 0x0020; // DMA unit 0 (DDR -> ActSRAM)
pub const DEP_DMA_SYS_LOAD: u16 = 0x0040; // DMA unit 1 (DDR -> IMEM/Param/LUT/Weight SRAM)
/// USB NPU stick only: vector operations with flags 0x00 to 0x1f run on a unit of their own.
pub const DEP_AUX: u16 = 0x0080;
pub const DEP_SYNC_ACT_MAC: u16 = 0x0100; // Sync unit 3 (ActSRAM -> MAC barrier)
pub const DEP_SYNC_MAC_OUT: u16 = 0x0200; // Sync unit 4 (MAC -> ActSRAM / DMA_STORE barrier)
pub const DEP_DMA_STORE: u16 = 0x0400; // DMA unit 5 (ActSRAM -> DDR)
pub const DEP_SRAM_REGION: u16 = 0xc000; // SRAM_08 region hazard/coherency tracker bits

/// `DEP ch=0x3` bit-18 commit flag (`hi = 0x0434_0000` / `0x0634_0000` when writing final INT8 output).
pub const DEP_CH3_COMMIT_FLAG: u32 = 0x04_0000;
/// `MAC_EXEC reg6` bit-14 flag selecting W4xA8 weight unpacking (2048B per 64x64 tile).
pub const MAC_WEIGHT_W4_FLAG: u32 = 0x4000;
/// `MAC_EXEC reg6` bit-15 flag selecting W2xA8 weight unpacking (1024B per 64x64 tile:
/// 4 signed 2-bit two's-complement weights `{-2,-1,0,+1}` per byte LSB->MSB across 4 OCs).
pub const MAC_WEIGHT_W2_FLAG: u32 = 0x8000;

/// Raw 64-bit little-endian PCIe NPU card instruction word `(lo, hi)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Instruction {
    pub lo: u32,
    pub hi: u32,
}

impl Instruction {
    #[inline]
    pub const fn new(hi: u32, lo: u32) -> Self {
        Self { lo, hi }
    }

    /// Decode a rev2 on-wire 64-bit instruction word (`wire_u64 = canon_u64.reverse_bits()`).
    #[inline]
    pub fn from_le_bytes(b: [u8; 8]) -> Self {
        let canon = u64::from_le_bytes(b).reverse_bits();
        Self {
            lo: canon as u32,
            hi: (canon >> 32) as u32,
        }
    }

    /// Encode this canonical `(hi, lo)` instruction word into rev2 on-wire bytes
    /// (`wire_u64 = canon_u64.reverse_bits()`).
    #[inline]
    pub fn to_le_bytes(self) -> [u8; 8] {
        let canon = ((self.hi as u64) << 32) | (self.lo as u64);
        canon.reverse_bits().to_le_bytes()
    }

    /// Major opcode byte in `hi[31:24]`.
    #[inline]
    pub const fn major_opcode(self) -> u8 {
        (self.hi >> 24) as u8
    }

    /// Decode this 64-bit word into its structured `DecodedOp`.
    pub fn decode(self) -> DecodedOp {
        match self.major_opcode() {
            0x20 => DecodedOp::Movi {
                reg: (self.hi & 0x3f) as u8,
                imm: self.lo,
                extra_flags: (self.hi >> 6) & 0x3_ffff,
            },
            0x24 => DecodedOp::MoviPair {
                reg_hi: ((self.hi >> 6) & 0x3f) as u8,
                reg_lo: (self.hi & 0x3f) as u8,
                imm_hi: (self.lo >> 16) as u16,
                imm_lo: (self.lo & 0xffff) as u16,
            },
            0x04 => DecodedOp::DmaCfg {
                subop: self.hi & 0x00ff_ffff,
                cfg: self.lo,
            },
            0x05 => DecodedOp::DepMid {
                subop: self.hi & 0x00ff_ffff,
                cfg: self.lo,
            },
            0x06 => DecodedOp::ConvCfg {
                subop: self.hi & 0x00ff_ffff,
                cfg: self.lo,
            },
            0x0c => DecodedOp::DmaXfer {
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
                is_store_hint: (self.lo & 0x00ff) == 0x08,
            },
            0x08 => DecodedOp::CoreSync {
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            0x10..=0x13 => {
                let word = ((self.hi as u64) << 32) | (self.lo as u64);
                let mut regs = [0u8; 10];
                for (i, slot) in regs.iter_mut().enumerate() {
                    let shift = 53 - i * 5;
                    *slot = ((word >> shift) & 0x1f) as u8;
                }
                DecodedOp::MacExec {
                    regs,
                    flags: (self.lo & 0xff) as u8,
                    raw_hi: self.hi & 0x03ff_ffff,
                    raw_lo: self.lo,
                }
            }
            0x14..=0x17 => {
                let word = ((self.hi as u64) << 32) | (self.lo as u64);
                let mut regs = [0u8; 10];
                for (i, slot) in regs.iter_mut().enumerate() {
                    let shift = 53 - i * 5;
                    *slot = ((word >> shift) & 0x1f) as u8;
                }
                DecodedOp::VecPoolExec {
                    regs,
                    flags: (self.lo & 0xff) as u8,
                    raw_hi: self.hi & 0x03ff_ffff,
                    raw_lo: self.lo,
                }
            }
            0x18..=0x1b => {
                let word = ((self.hi as u64) << 32) | (self.lo as u64);
                let mut regs = [0u8; 10];
                for (i, slot) in regs.iter_mut().enumerate() {
                    let shift = 53 - i * 5;
                    *slot = ((word >> shift) & 0x1f) as u8;
                }
                DecodedOp::SfuExec {
                    regs,
                    flags: (self.lo & 0xff) as u8,
                    raw_hi: self.hi & 0x03ff_ffff,
                    raw_lo: self.lo,
                }
            }
            op @ (0x2c | 0x2e | 0x30 | 0x32) => DecodedOp::LoopAgen {
                op,
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            0x48 | 0x49 => DecodedOp::AluImm {
                raw_hi: self.hi & 0x00ff_ffff,
                imm: self.lo,
            },
            op @ (0x4c | 0x4d | 0x50) => DecodedOp::AluReg {
                op,
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            op @ (0x54 | 0x56) => DecodedOp::ParamCfg {
                op,
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            0x68 => {
                if self.hi == 0x6800_0040 && self.lo == 0 {
                    DecodedOp::NopStall
                } else {
                    DecodedOp::Branch {
                        cond: self.hi & 0x00ff_ffff,
                        target_byte_pc: self.lo,
                    }
                }
            }
            0x6a | 0x6b => DecodedOp::Branch {
                cond: ((self.major_opcode() as u32) << 24) | (self.hi & 0x00ff_ffff),
                target_byte_pc: self.lo,
            },
            0x6c => DecodedOp::Fence {
                flags: self.hi & 0x00ff_ffff,
                mask: self.lo,
            },
            0x70 | 0x77 => DecodedOp::Ctrl {
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            0x7c => DecodedOp::Halt,
            0x00 if self.hi == 0 && self.lo == 0 => DecodedOp::ZeroPad,
            op @ (0x00 | 0x02) => DecodedOp::DynDep {
                op,
                ch: ((self.hi >> 20) & 0xf) as u8,
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
            op => DecodedOp::Unknown {
                op,
                raw_hi: self.hi & 0x00ff_ffff,
                raw_lo: self.lo,
            },
        }
    }

    // --- Exact instruction constructors ---

    pub const fn movi(reg: u8, imm: u32) -> Self {
        Self::new(0x2000_0000 | ((reg as u32) & 0x3f), imm)
    }

    pub const fn movi_pair(reg_hi: u8, reg_lo: u8, imm_hi: u16, imm_lo: u16) -> Self {
        let hi = 0x2400_0000 | ((((reg_hi as u32) & 0x3f) << 6) | ((reg_lo as u32) & 0x3f));
        let lo = ((imm_hi as u32) << 16) | (imm_lo as u32);
        Self::new(hi, lo)
    }

    pub const fn dma_cfg(subop: u32, cfg: u32) -> Self {
        Self::new(0x0400_0000 | (subop & 0x00ff_ffff), cfg)
    }

    pub const fn conv_cfg(subop: u32, cfg: u32) -> Self {
        Self::new(0x0600_0000 | (subop & 0x00ff_ffff), cfg)
    }

    /// Encode scoreboard dependency `DEP_FIRST` (`0x04`): `lo = (sig << 16) | wait`.
    pub const fn dep_first(ch: u8, flags: u32, sig: u16, wait: u16) -> Self {
        let hi = 0x0400_0000 | (((ch as u32) & 0xf) << 20) | (flags & 0x000f_ffff);
        let lo = ((sig as u32) << 16) | (wait as u32);
        Self::new(hi, lo)
    }

    /// Encode scoreboard dependency `DEP_MID` (`0x05`): `lo = (sig << 16) | wait`.
    pub const fn dep_mid(ch: u8, flags: u32, sig: u16, wait: u16) -> Self {
        let hi = 0x0500_0000 | (((ch as u32) & 0xf) << 20) | (flags & 0x000f_ffff);
        let lo = ((sig as u32) << 16) | (wait as u32);
        Self::new(hi, lo)
    }

    /// Encode scoreboard dependency `DEP_LAST` (`0x06`): `lo = (sig << 16) | wait`.
    pub const fn dep_last(ch: u8, flags: u32, sig: u16, wait: u16) -> Self {
        let hi = 0x0600_0000 | (((ch as u32) & 0xf) << 20) | (flags & 0x000f_ffff);
        let lo = ((sig as u32) << 16) | (wait as u32);
        Self::new(hi, lo)
    }

    /// Encode `SRAM_08` (`0x08`) region coherency/hazard tracker instruction.
    ///
    /// Channels:
    /// - `0x9`: `u=0` DDR->ActSRAM load (`umask=0x20`)
    /// - `0xa`/`0xb`: `u=3` ActSRAM->MAC reader (`umask=0x0` after `u=0`, `0x100` after VEC)
    /// - `0xd`: `ch=0x3` MAC post-processor output (`umask=0x4`)
    /// - `0xe`: `u=5` ActSRAM->DDR store (`umask=0x400`)
    pub const fn sram_region(
        ch: u8,
        slot_reg: u8,
        umask_reg: u8,
        zero_reg: u8,
        sram_addr_reg: u8,
        len_reg: u8,
    ) -> Self {
        let c = (ch as u32) & 0xf;
        let r_slot = (slot_reg as u32) & 0x3f;
        let r_um = (umask_reg as u32) & 0x3f;
        let r_z = (zero_reg as u32) & 0x3f;
        let r_addr = (sram_addr_reg as u32) & 0x3f;
        let r_len = (len_reg as u32) & 0x3f;

        let hi =
            0x0800_0000 | (c << 20) | (r_slot << 14) | (r_um << 8) | (r_z << 2) | (r_addr >> 4);
        let lo = ((r_addr & 0xf) << 28) | (r_len << 22) | 0x0801;
        Self::new(hi, lo)
    }

    /// Six-bit address selector of an `SRAM_08` word. The other low bits of
    /// `hi` belong to the adjacent zero-register selector.
    pub const fn sram_region_address_register(self) -> usize {
        (((self.hi & 3) << 4) | (self.lo >> 28)) as usize
    }

    /// Six-bit selector of the register that holds an `SRAM_08` word's region number.
    pub const fn sram_region_number_register(self) -> usize {
        ((self.hi >> 14) & 63) as usize
    }

    /// Encode a `DMA_SYNC` barrier on DMA/sync unit `unit` (`0, 1, 3, 4, 5`).
    pub const fn dma_sync(unit: u8) -> Self {
        Self::new(0x0c00_0000 | (((unit as u32) & 0x7) << 21), 0x0001_0000)
    }

    pub const fn dma_xfer(raw_hi: u32, raw_lo: u32) -> Self {
        Self::new(0x0c00_0000 | (raw_hi & 0x00ff_ffff), raw_lo)
    }

    /// Encode a 6-register 2D strided PCIe NPU card DMA transfer (`opcode = 0x0c`).
    ///
    /// - `unit = 1`: `DMA_LOAD` (DDR `b_src=8` -> local SRAM/IMEM `b_dst=0`)
    /// - `unit = 5`: `DMA_STORE` (local SRAM `b_src=0` -> DDR `b_dst=8`)
    #[allow(clippy::too_many_arguments)]
    pub const fn dma_2d(
        unit: u8,
        src_reg: u8,
        src_stride_reg: u8,
        chunk_len_reg: u8,
        num_lines_reg: u8,
        dst_reg: u8,
        dst_stride_reg: u8,
        bank_src: u8,
        bank_dst: u8,
    ) -> Self {
        let u = (unit as u32) & 0x7;
        let a = (src_reg as u32) & 0x3f;
        let b = (src_stride_reg as u32) & 0x3f;
        let c = (chunk_len_reg as u32) & 0x3f;
        let d = (num_lines_reg as u32) & 0x3f;
        let e = (dst_reg as u32) & 0x3f;
        let f = (dst_stride_reg as u32) & 0x3f;
        let bs = (bank_src as u32) & 0xf;
        let bd = (bank_dst as u32) & 0xf;

        let hi = 0x0c00_0000 | (u << 21) | (a << 15) | (b << 9) | (c << 3) | (d >> 3);
        let lo = ((d & 0x7) << 29) | (e << 23) | (f << 17) | (bs << 8) | bd;
        Self::new(hi, lo)
    }

    /// Encode a contiguous 1D `DMA_LOAD` on unit 1 from DDR bank `bank_src` (`8..=15`) to SRAM `[dst_reg]`.
    pub const fn dma_load_1d_bank(
        src_reg: u8,
        dst_reg: u8,
        num_lines_reg: u8,
        chunk_len_reg: u8,
        bank_src: u8,
    ) -> Self {
        Self::dma_2d(
            1,
            src_reg,
            chunk_len_reg,
            chunk_len_reg,
            num_lines_reg,
            dst_reg,
            chunk_len_reg,
            bank_src,
            0,
        )
    }

    /// Encode a contiguous 1D `DMA_LOAD` on unit 1 (DDR bank 0 `[src_reg]` -> IMEM/Params/Weights `[dst_reg]`).
    pub const fn dma_load_1d(
        src_reg: u8,
        dst_reg: u8,
        num_lines_reg: u8,
        chunk_len_reg: u8,
    ) -> Self {
        Self::dma_load_1d_bank(src_reg, dst_reg, num_lines_reg, chunk_len_reg, 8)
    }

    /// Encode a contiguous 1D `DMA_LOAD` on unit 0 (DDR `[src_reg]` -> Activation SRAM `0x0010_0000` `[dst_reg]`).
    pub const fn dma_load_act_1d(
        src_reg: u8,
        dst_reg: u8,
        num_lines_reg: u8,
        chunk_len_reg: u8,
    ) -> Self {
        Self::dma_2d(
            0,
            src_reg,
            chunk_len_reg,
            chunk_len_reg,
            num_lines_reg,
            dst_reg,
            chunk_len_reg,
            8,
            0,
        )
    }

    /// Encode a contiguous 1D `DMA_STORE` (local SRAM `[src_reg]` -> DDR `[dst_reg]`).
    pub const fn dma_store_1d(
        src_reg: u8,
        dst_reg: u8,
        num_lines_reg: u8,
        chunk_len_reg: u8,
    ) -> Self {
        Self::dma_2d(
            5,
            src_reg,
            chunk_len_reg,
            chunk_len_reg,
            num_lines_reg,
            dst_reg,
            chunk_len_reg,
            0,
            8,
        )
    }

    /// Encode a single-line contiguous 1D `DMA_LOAD` using hardwired `r0=0` stride and `r1=1` line count.
    pub const fn dma_load_1d_contig(unit: u8, src_reg: u8, len_reg: u8, dst_reg: u8) -> Self {
        Self::dma_2d(unit, src_reg, 0, len_reg, 1, dst_reg, 0, 8, 0)
    }

    /// Encode a single-line contiguous 1D `DMA_STORE` using hardwired `r0=0` stride and `r1=1` line count.
    pub const fn dma_store_1d_contig(src_reg: u8, len_reg: u8, dst_reg: u8) -> Self {
        Self::dma_2d(5, src_reg, 0, len_reg, 1, dst_reg, 0, 0, 8)
    }

    /// Encode a verified 64-bit `MAC_EXEC` instruction (`bits[63:58] = 0b000100`, opcodes `0x10..=0x13`).
    ///
    /// Takes 10 5-bit register indices (`r0..=r31`) and an 8-bit mode `flags` (`0x00`=linear, `0x01`=ReLU):
    /// - `regs[0]`: `0xFF44` Param SRAM 64B-line pointer `(layer_base_line << 16) | cur_oc_tile_line`
    /// - `regs[1]`: `H_out` (= `M`, number of token rows)
    /// - `regs[2]`: `W_out * K_tiles_this_pass` (= `K_tiles_this_pass` for 1D Linear)
    /// - `regs[3]`: K-accumulation progress (`0` on Pass 1 / single-pass, `total_K_tiles - 1` on Final Pass)
    /// - `regs[4]`: `oc_tile` index (`0..N/64`)
    /// - `regs[5]`: total `K` input channels (multiple of 64)
    /// - `regs[6]`: Weight SRAM offset & precision:
    ///   - INT8: `(weight_sram_off << 10)`
    ///   - INT4 (`W4xA8`): `(weight_sram_off << 11) | MAC_WEIGHT_W4_FLAG`
    /// - `regs[7]`: conv kernel/padding config (`r0 = 0` for 1x1 / Linear)
    /// - `regs[8]`: `((K_tiles_this_pass - 1) << 16)`
    /// - `regs[9]`: INT16 activation config (`r0 = 0` for INT8 activations)
    pub const fn mac_exec_10(regs: [u8; 10], flags: u8) -> Self {
        let mut word: u64 = 0b00_0100u64 << 58;
        let mut i = 0;
        while i < 10 {
            let shift = 53 - i * 5;
            word |= ((regs[i] as u64) & 0x1f) << shift;
            i += 1;
        }
        word |= flags as u64;
        Self::new((word >> 32) as u32, word as u32)
    }

    /// Encode a 64-bit `VEC_EXEC` instruction (`bits[63:58] = 0b000101`, opcodes `0x14..=0x17`).
    pub const fn vec_exec_10(regs: [u8; 10], flags: u8) -> Self {
        let mut word: u64 = 0b00_0101u64 << 58;
        let mut i = 0;
        while i < 10 {
            let shift = 53 - i * 5;
            word |= ((regs[i] as u64) & 0x1f) << shift;
            i += 1;
        }
        word |= flags as u64;
        Self::new((word >> 32) as u32, word as u32)
    }

    /// Encode a 64-bit `SFU_EXEC` instruction (`bits[63:58] = 0b000110`, opcodes `0x18..=0x1b`).
    pub const fn sfu_exec_10(regs: [u8; 10], flags: u8) -> Self {
        let mut word: u64 = 0b00_0110u64 << 58;
        let mut i = 0;
        while i < 10 {
            let shift = 53 - i * 5;
            word |= ((regs[i] as u64) & 0x1f) << shift;
            i += 1;
        }
        word |= flags as u64;
        Self::new((word >> 32) as u32, word as u32)
    }

    /// Encode register-driven dynamic scoreboard dependency `DYN_DEP_FIRST` (`0x00`) or
    /// `DYN_DEP_LAST` (`0x02`): top 3 reg slots carry `sig_reg`, bottom 3 carry `wait_reg`.
    pub const fn dyn_dep(is_last: bool, ch: u8, sig_reg: u8, wait_reg: u8) -> Self {
        let sr = (sig_reg as u64) & 0x3f;
        let wr = (wait_reg as u64) & 0x3f;
        let mut word: u64 = if is_last {
            0x0200_0000_0000_0000
        } else {
            0x0000_0000_0000_0000
        };
        word |= (((ch as u64) & 0xf) << 52)
            | (sr << 30)
            | (sr << 24)
            | (sr << 18)
            | (wr << 12)
            | (wr << 6)
            | wr;
        Self::new((word >> 32) as u32, word as u32)
    }

    /// Encode generic `ALU_IMM` (`opcode 0x48`) with 4-bit sub-opcode in `hi[23:20]`:
    /// `0x0`=add, `0x2`=shl, `0x4`=shr, `0x8`/`0x9`=mul, `0xa`=and.
    pub const fn alu_imm(sub: u8, rd: u8, rs: u8, imm: u32) -> Self {
        Self::new(
            0x4800_0000
                | (((sub as u32) & 0xf) << 20)
                | ((((rs as u32) & 0x3f) << 6) | ((rd as u32) & 0x3f)),
            imm,
        )
    }

    /// Encode `ALU_SUB_IMM` `rd = rs - imm` (`opcode 0x49`, sub=`0x0`).
    pub const fn alu_sub_imm(rd: u8, rs: u8, imm: u32) -> Self {
        Self::new(
            0x4900_0000 | ((((rs as u32) & 0x3f) << 6) | ((rd as u32) & 0x3f)),
            imm,
        )
    }

    /// Encode `ALU_REG` (`0x4c`): `sub=0x00` (`rd = rs1 + rs2`), `sub=0x20` (`rd = rs1 * rs2`).
    pub const fn alu_reg_4c(sub: u8, rd: u8, rs1: u8, rs2: u8) -> Self {
        Self::new(
            0x4c00_0000
                | (((sub as u32) & 0x3f) << 18)
                | (((rs2 as u32) & 0x3f) << 12)
                | (((rs1 as u32) & 0x3f) << 6)
                | ((rd as u32) & 0x3f),
            0,
        )
    }

    /// Encode `ALU_REG` (`0x4d`): `sub=0x00` (`rd = rs1 - rs2`).
    pub const fn alu_reg_4d(sub: u8, rd: u8, rs1: u8, rs2: u8) -> Self {
        Self::new(
            0x4d00_0000
                | (((sub as u32) & 0x3f) << 18)
                | (((rs2 as u32) & 0x3f) << 12)
                | (((rs1 as u32) & 0x3f) << 6)
                | ((rd as u32) & 0x3f),
            0,
        )
    }

    /// Encode Global-core hardware barrier (`opcode 0x70`):
    /// `sub=0x0` intra-cluster (`Global4`), `sub=0x2` inter-cluster (`Global8`).
    pub const fn global_barrier(sub: u32, sig: u16, wait: u16) -> Self {
        Self::new(
            0x7000_0000 | (sub & 0x00ff_ffff),
            ((sig as u32) << 16) | (wait as u32),
        )
    }

    /// Encode scalar control op `0x77` (`hi = 0x7700_0000 | reg`, `lo = mode`).
    pub const fn ctrl_77(reg: u8, mode: u32) -> Self {
        Self::new(0x7700_0000 | ((reg as u32) & 0x3f), mode)
    }

    /// Encode single-register move `MOV rd, rs` (`opcode 0x2e`).
    pub const fn mov_reg(rd: u8, rs: u8) -> Self {
        Self::new(
            0x2e00_0000 | ((rd as u32) & 0x3f),
            ((rs as u32) & 0x3f) << 26,
        )
    }

    /// Encode dual-register move `MOV rd0=rs0, rd1=rs1` (`opcode 0x2c`).
    pub const fn mov_pair(rd0: u8, rs0: u8, rd1: u8, rs1: u8) -> Self {
        let hi = 0x2c00_0000 | ((((rd1 as u32) & 0x3f) << 6) | ((rd0 as u32) & 0x3f));
        let lo = (((rs0 as u32) & 0x3f) << 26) | (((rs1 as u32) & 0x3f) << 20);
        Self::new(hi, lo)
    }

    /// Encode `ALU_IMM` `rd = rs + imm` (`opcode 0x48`, sub=`0x00`).
    pub const fn alu_add_imm(rd: u8, rs: u8, imm: u32) -> Self {
        Self::new(
            0x4800_0000 | ((((rs as u32) & 0x3f) << 6) | ((rd as u32) & 0x3f)),
            imm,
        )
    }

    /// Encode `ALU_IMM` `rd = rs << sh` (`opcode 0x48`, sub=`0x20`).
    pub const fn alu_shl_imm(rd: u8, rs: u8, sh: u32) -> Self {
        Self::new(
            0x4820_0000 | ((((rs as u32) & 0x3f) << 6) | ((rd as u32) & 0x3f)),
            sh,
        )
    }

    /// Encode `ALU_IMM` `rd = rs >> sh` (`opcode 0x48`, sub=`0x40`).
    pub const fn alu_shr_imm(rd: u8, rs: u8, sh: u32) -> Self {
        Self::new(
            0x4840_0000 | ((((rs as u32) & 0x3f) << 6) | ((rd as u32) & 0x3f)),
            sh,
        )
    }

    /// Encode `BLT r[ra] < r[rb] -> target_byte_pc` (`opcode 0x6b`).
    pub const fn branch_lt(ra: u8, rb: u8, target_byte_pc: u32) -> Self {
        Self::new(
            0x6b00_0000 | ((((ra as u32) & 0x3f) << 6) | ((rb as u32) & 0x3f)),
            target_byte_pc,
        )
    }

    /// Encode `BEQ r[ra] == r[rb] -> target_byte_pc` (`opcode 0x6a`).
    pub const fn branch_eq(ra: u8, rb: u8, target_byte_pc: u32) -> Self {
        Self::new(
            0x6a00_0000 | ((((ra as u32) & 0x3f) << 6) | ((rb as u32) & 0x3f)),
            target_byte_pc,
        )
    }

    pub const fn mac_exec(raw_hi: u32, raw_lo: u32) -> Self {
        Self::new((0x10u32 << 24) | (raw_hi & 0x00ff_ffff), raw_lo)
    }

    pub const fn vec_pool_exec(raw_hi: u32, raw_lo: u32) -> Self {
        Self::new(0x1400_0000 | (raw_hi & 0x00ff_ffff), raw_lo)
    }

    pub const fn nop_stall() -> Self {
        Self::new(0x6800_0040, 0)
    }

    pub const fn branch(cond: u32, target_byte_pc: u32) -> Self {
        Self::new(0x6800_0000 | (cond & 0x00ff_ffff), target_byte_pc)
    }

    pub const fn fence() -> Self {
        Self::new(0x6c00_0000, 0)
    }

    pub const fn halt() -> Self {
        Self::new(0x7c00_0000, 0)
    }

    pub const fn zero_pad() -> Self {
        Self::new(0, 0)
    }
}

/// Structured view of a decoded 64-bit PCIe NPU card instruction.
///
/// Operations marked `needs_silicon_confirmation() == true` have verified major opcodes,
/// while their internal bit-fields await live PCIe NPU card confirmation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodedOp {
    Movi {
        reg: u8,
        imm: u32,
        extra_flags: u32,
    },
    MoviPair {
        reg_hi: u8,
        reg_lo: u8,
        imm_hi: u16,
        imm_lo: u16,
    },
    DmaCfg {
        subop: u32,
        cfg: u32,
    },
    DepMid {
        subop: u32,
        cfg: u32,
    },
    ConvCfg {
        subop: u32,
        cfg: u32,
    },
    DmaXfer {
        raw_hi: u32,
        raw_lo: u32,
        is_store_hint: bool,
    },
    CoreSync {
        raw_hi: u32,
        raw_lo: u32,
    },
    MacExec {
        regs: [u8; 10],
        flags: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    DynDep {
        op: u8,
        ch: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    VecPoolExec {
        regs: [u8; 10],
        flags: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    SfuExec {
        regs: [u8; 10],
        flags: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    LoopAgen {
        op: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    AluImm {
        raw_hi: u32,
        imm: u32,
    },
    AluReg {
        op: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    ParamCfg {
        op: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
    NopStall,
    Branch {
        cond: u32,
        target_byte_pc: u32,
    },
    Fence {
        flags: u32,
        mask: u32,
    },
    Ctrl {
        raw_hi: u32,
        raw_lo: u32,
    },
    Halt,
    ZeroPad,
    Unknown {
        op: u8,
        raw_hi: u32,
        raw_lo: u32,
    },
}

impl DecodedOp {
    pub fn mnemonic(&self) -> &'static str {
        match self {
            Self::Movi { .. } => "MOVI",
            Self::MoviPair { .. } => "MOVI_PAIR",
            Self::DmaCfg { .. } => "DEP_04",
            Self::DepMid { .. } => "DEP_05",
            Self::ConvCfg { .. } => "DEP_06",
            Self::DmaXfer { is_store_hint, .. } => {
                if *is_store_hint {
                    "DMA_STORE"
                } else {
                    "DMA_LOAD"
                }
            }
            Self::CoreSync { .. } => "SRAM_08",
            Self::MacExec { .. } => "MAC_EXEC",
            Self::DynDep { .. } => "DYN_DEP",
            Self::VecPoolExec { .. } => "VEC_EXEC",
            Self::SfuExec { .. } => "SFU_EXEC",
            Self::LoopAgen { .. } => "LOOP_AGEN",
            Self::AluImm { .. } => "ALU_IMM",
            Self::AluReg { .. } => "ALU_REG",
            Self::ParamCfg { .. } => "PARAM_CFG",
            Self::NopStall => "NOP_STALL",
            Self::Branch { .. } => "BRANCH",
            Self::Fence { .. } => "FENCE",
            Self::Ctrl { .. } => "CTRL",
            Self::Halt => "HALT",
            Self::ZeroPad => "ZERO_PAD",
            Self::Unknown { .. } => "RAW_OP",
        }
    }

    /// True if internal sub-bitfields are not fully decoded into named fields.
    pub fn needs_silicon_confirmation(&self) -> bool {
        matches!(
            self,
            Self::DynDep { .. }
                | Self::DmaXfer { .. }
                | Self::CoreSync { .. }
                | Self::MacExec { .. }
                | Self::VecPoolExec { .. }
                | Self::SfuExec { .. }
                | Self::LoopAgen { .. }
                | Self::AluImm { .. }
                | Self::AluReg { .. }
                | Self::ParamCfg { .. }
                | Self::Ctrl { .. }
                | Self::Unknown { .. }
        )
    }
}

impl fmt::Display for DecodedOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Movi { reg, imm, .. } => write!(f, "MOVI       r{reg:<2}, 0x{imm:08x}"),
            Self::MoviPair {
                reg_hi,
                reg_lo,
                imm_hi,
                imm_lo,
            } => write!(
                f,
                "MOVI_PAIR  r{reg_hi:<2}=0x{imm_hi:04x}, r{reg_lo:<2}=0x{imm_lo:04x}"
            ),
            Self::DmaCfg { subop, cfg } => {
                let sig = (cfg >> 16) as u16;
                let wait = (cfg & 0xffff) as u16;
                write!(
                    f,
                    "DEP_04     ch=0x{:x} flags=0x{:05x} sig=0x{sig:04x} wait=0x{wait:04x}",
                    (subop >> 20) & 0xf,
                    subop & 0xf_ffff
                )
            }
            Self::DepMid { subop, cfg } => {
                let sig = (cfg >> 16) as u16;
                let wait = (cfg & 0xffff) as u16;
                write!(
                    f,
                    "DEP_05     ch=0x{:x} flags=0x{:05x} sig=0x{sig:04x} wait=0x{wait:04x}",
                    (subop >> 20) & 0xf,
                    subop & 0xf_ffff
                )
            }
            Self::ConvCfg { subop, cfg } => {
                let sig = (cfg >> 16) as u16;
                let wait = (cfg & 0xffff) as u16;
                write!(
                    f,
                    "DEP_06     ch=0x{:x} flags=0x{:05x} sig=0x{sig:04x} wait=0x{wait:04x}",
                    (subop >> 20) & 0xf,
                    subop & 0xf_ffff
                )
            }
            Self::DmaXfer {
                raw_hi,
                raw_lo,
                is_store_hint,
            } => write!(
                f,
                "{:<10} hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}",
                if is_store_hint {
                    "DMA_STORE"
                } else {
                    "DMA_LOAD"
                }
            ),
            Self::CoreSync { raw_hi, raw_lo } => {
                write!(
                    f,
                    "SRAM_08    ch=0x{:x}, hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}",
                    (raw_hi >> 20) & 0xf
                )
            }
            Self::MacExec { regs, flags, .. } => {
                write!(
                    f,
                    "MAC_EXEC   p=r{} M=r{} wk=r{} kacc=r{} oct=r{} K=r{} w=r{} kcfg=r{} kt=r{} a16=r{} fl=0x{flags:02x}",
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                    regs[4],
                    regs[5],
                    regs[6],
                    regs[7],
                    regs[8],
                    regs[9]
                )
            }
            Self::DynDep {
                op,
                ch,
                raw_hi,
                raw_lo,
            } => write!(
                f,
                "DYN_DEP_{op:02x} ch=0x{ch:x}, hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}"
            ),
            Self::VecPoolExec { regs, flags, .. } => write!(
                f,
                "VEC_EXEC   regs={regs:?} fl=0x{flags:02x}"
            ),
            Self::SfuExec { regs, flags, .. } => write!(
                f,
                "SFU_EXEC   regs={regs:?} fl=0x{flags:02x}"
            ),
            Self::LoopAgen { op, raw_hi, raw_lo } => {
                write!(
                    f,
                    "LOOP_0x{op:02x}  hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}"
                )
            }
            Self::AluImm { raw_hi, imm } => {
                write!(f, "ALU_IMM    hi=0x{raw_hi:06x}, imm=0x{imm:08x}")
            }
            Self::AluReg { op, raw_hi, raw_lo } => {
                write!(f, "ALU_0x{op:02x}   hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}")
            }
            Self::ParamCfg { op, raw_hi, raw_lo } => {
                write!(f, "PARAM_0x{op:02x} hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}")
            }
            Self::NopStall => write!(f, "NOP_STALL"),
            Self::Branch {
                cond,
                target_byte_pc,
            } => write!(
                f,
                "BRANCH     cond=0x{cond:06x}, pc=0x{target_byte_pc:08x} (word 0x{:x})",
                target_byte_pc / 8
            ),
            Self::Fence { flags, mask } => {
                write!(f, "FENCE      flags=0x{flags:06x}, mask=0x{mask:08x}")
            }
            Self::Ctrl { raw_hi, raw_lo } => {
                write!(f, "CTRL       hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x}")
            }
            Self::Halt => write!(f, "HALT"),
            Self::ZeroPad => write!(f, "ZERO_PAD"),
            Self::Unknown { op, raw_hi, raw_lo } => {
                write!(
                    f,
                    "OP_0x{op:02x}    hi=0x{raw_hi:06x}, lo=0x{raw_lo:08x} [unknown]"
                )
            }
        }
    }
}

/// Decode a byte slice into a vector of 64-bit PCIe NPU card instructions.
pub fn decode_stream(bytes: &[u8]) -> Result<Vec<Instruction>, String> {
    if !bytes.len().is_multiple_of(8) {
        return Err(format!(
            "instruction stream length {} is not a multiple of 8 bytes",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 8);
    for ch in bytes.as_chunks::<8>().0 {
        out.push(Instruction::from_le_bytes(*ch));
    }
    Ok(out)
}

/// Encode a slice of 64-bit PCIe NPU card instructions into little-endian bytes.
pub fn encode_stream(insts: &[Instruction]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insts.len() * 8);
    for &i in insts {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod rev2_wire_tests {
    use super::*;

    #[test]
    fn rev2_wire_encoding_reverses_all_64_bits_and_breaks_rev1_decode() {
        let inst = Instruction::movi(8, 0x0004_2340);
        let wire = inst.to_le_bytes();
        let canon = (u64::from(inst.hi) << 32) | u64::from(inst.lo);
        assert_eq!(u64::from_le_bytes(wire), canon.reverse_bits());
        assert_eq!(Instruction::from_le_bytes(wire), inst);
        // ZeroPad stays all zeroes.
        assert_eq!(Instruction::new(0, 0).to_le_bytes(), [0u8; 8]);
        // Rev1 raw little-endian bytes do not decode as the same instruction.
        let rev1_raw = canon.to_le_bytes();
        assert_ne!(Instruction::from_le_bytes(rev1_raw), inst);
    }
}
