// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! PCIe NPU card micro-probe suite generator (`< 64 KiB` self-verifying `.n40`
//! test containers covering pure halt, DMA loopback, single-tile INT8/W4 GEMM, and multi-tile
//! K-accumulated GEMM).

use std::collections::HashMap;

use n40c_container::*;
use n40c_isa::{
    DEP_CH3_COMMIT_FLAG, DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG,
    DEP_MAC_OUT, DEP_MAC1, DEP_SRAM_REGION, DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT, Instruction,
    MAC_WEIGHT_W2_FLAG, MAC_WEIGHT_W4_FLAG, SRAM_ACT_0A, SRAM_ACT_0B, SRAM_ACT_1A, SRAM_ACT_1B,
    SRAM_DUMMY_SCRATCH, SRAM_PARAM_BASE, SRAM_WEIGHT_B0, SRAM_WEIGHT_B1, encode_stream,
    finish_single, program_loader, start_all_engines,
};
use n40c_quant::{
    NPU40_POST_MAC_HW_Q7_OFFSET, align_up, decode_post_mac_params, encode_post_mac_params_direct,
    pack_weights_npu40_int4_with_interleave, pack_weights_npu40_int8,
};
use serde::{Deserialize, Serialize};

use crate::gemm::{Npu40GemmIsaKnobs, Npu40GemmSpec, compile_npu40_gemm, own_credit, single_entry};
use crate::{CoreMode, SimOp, SimOpKind, SimPlan};

/// One self-verifying micro-probe artifact (`.n40` + exact raw INT8 / FP32 vectors).
#[derive(Debug, Clone)]
pub struct GeneratedProbe {
    pub name: String,
    pub description: String,
    pub n40: N40File,
    pub input_i8: Vec<i8>,
    pub expected_i8: Vec<i8>,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    /// True if output bytes must be checked against `expected_i8` (false for `00_pure_halt`).
    pub check_output: bool,
}

/// JSON manifest entry written by `n40c probe-suite`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeManifestEntry {
    pub name: String,
    pub description: String,
    pub n40_file: String,
    pub input_i8_file: String,
    pub input_f32_file: String,
    pub expected_i8_file: String,
    pub expected_f32_file: String,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub n40_bytes: usize,
    pub check_output: bool,
}

pub(crate) struct ProbeArena {
    pub(crate) cursor: u64,
    pub(crate) regions: Vec<RlcRegion>,
}

impl ProbeArena {
    pub(crate) fn new() -> Self {
        Self {
            cursor: 0,
            regions: Vec::new(),
        }
    }

    pub(crate) fn alloc(&mut self, size: usize, align: usize, kind: u32) -> u64 {
        let a = align.max(64) as u64;
        let off = self.cursor.div_ceil(a) * a;
        let sz = (size.max(64) as u64).div_ceil(64) * 64;
        self.cursor = off + sz;
        let addr = NPU40_DRAM_BASE_ADDR + off;
        self.regions.push(RlcRegion {
            npu_addr: addr,
            size: sz,
            kind,
        });
        addr
    }
}

pub(crate) fn single_core() -> CoreConfig {
    CoreConfig {
        core_id: 1,
        cluster_id: 1,
        mode_mask: 0x20,
    }
}

pub(crate) fn single_loc(npu_addr: u64) -> TargetLoc {
    let c = single_core();
    TargetLoc {
        core_id: c.core_id,
        cluster_id: c.cluster_id,
        mode_mask: c.mode_mask,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr,
    }
}

type PatchTriple = (Vec<u32>, Vec<u32>, Vec<u32>);

#[derive(Default)]
pub(crate) struct PatchBuilder {
    map: HashMap<u64, PatchTriple>,
}

impl PatchBuilder {
    pub(crate) fn movi(&mut self, base_addr: u64, word_idx: usize) {
        self.map
            .entry(base_addr)
            .or_default()
            .0
            .push(word_idx as u32);
    }

    pub(crate) fn dma_load(&mut self, base_addr: u64, word_idx: usize) {
        self.map
            .entry(base_addr)
            .or_default()
            .1
            .push(word_idx as u32);
    }

    pub(crate) fn dma_store(&mut self, base_addr: u64, word_idx: usize) {
        self.map
            .entry(base_addr)
            .or_default()
            .2
            .push(word_idx as u32);
    }

    pub(crate) fn finish(self) -> Vec<RlcPatch> {
        let mut patches: Vec<RlcPatch> = self
            .map
            .into_iter()
            .map(|(base_addr, (l0, l1, l2))| RlcPatch {
                base_addr,
                movi_sites: l0,
                dma_load_sites: l1,
                dma_store_sites: l2,
            })
            .collect();
        patches.sort_by_key(|p| p.base_addr);
        patches
    }
}

/// Emit standard single-core PCIe NPU card prologue + optional `0xFF44` param load + re-entry + optional
/// 48-word engine init. Leaves `u=0` (`0x20`), `u=1` (`0x40`), `u=5` (`0x400`) ready (and all
/// engine units primed when `with_engine_init` is true).
pub(crate) fn emit_probe_prologue(
    insts: &mut Vec<Instruction>,
    patches: &mut PatchBuilder,
    params_ref: Option<(u64, usize)>,
    with_engine_init: bool,
) {
    emit_probe_prefix(insts, patches, params_ref);
    if with_engine_init {
        insts.extend(start_all_engines(false));
        insts.push(Instruction::ctrl_77(45, 0));
        insts.push(Instruction::ctrl_77(44, 1));
        insts.push(Instruction::movi(5, 0));
    } else {
        insts.extend(own_credit(0, DEP_DMA_ACT_LOAD));
    }
}

pub(crate) fn emit_probe_prefix(
    insts: &mut Vec<Instruction>,
    patches: &mut PatchBuilder,
    params_ref: Option<(u64, usize)>,
) {
    insts.extend(single_entry());

    // Word 8: both entries.
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(22, SRAM_PARAM_BASE));
    if let Some((p_addr, p_len)) = params_ref {
        let p_pages = align_up(p_len.max(4096), 4096) / 4096;
        let movi_idx = insts.len();
        insts.push(Instruction::movi(
            26,
            (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        // 2D u=1 DMA (4096B/line page transfer matching N40v7 Single streams)
        insts.push(Instruction::movi_pair(7, 6, p_pages as u16, 4096));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_DMA_SYS_LOAD,
        ));
        let dma_idx = insts.len();
        insts.push(Instruction::dma_load_1d(26, 22, 7, 6));
        patches.movi(p_addr, movi_idx);
        patches.dma_load(p_addr, dma_idx);
    }

    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi_pair(62, 6, 0, 0));
    insts.extend(own_credit(5, DEP_DMA_STORE));
}

pub(crate) fn emit_probe_epilogue(insts: &mut Vec<Instruction>) {
    insts.extend(finish_single());
    insts.push(Instruction::fence());
    for _ in 0..7 {
        insts.push(Instruction::halt());
    }
    while !(insts.len() * 8).is_multiple_of(64) {
        insts.push(Instruction::zero_pad());
    }
}

/// Emit a single-tile `M x 64 x 64` GEMM (INT8 or W4xA8) after engine init.
#[allow(clippy::too_many_arguments)]
fn emit_single_tile_gemm_body(
    insts: &mut Vec<Instruction>,
    patches: &mut PatchBuilder,
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    m_rows: u32,
    is_w4: bool,
    use_bank_b1: bool,
    ch3_flags: u32,
) {
    let act_bytes = m_rows * 64;
    let w_bytes: u32 = if is_w4 { 2048 } else { 4096 };
    let w_sram_dst = if use_bank_b1 {
        SRAM_WEIGHT_B1
    } else {
        SRAM_WEIGHT_B0
    };
    let w_bank_off: u32 = if use_bank_b1 { 0x0002_0000 } else { 0 };
    let w_mode_reg6: u32 = if is_w4 {
        (w_bank_off << 11) | MAC_WEIGHT_W4_FLAG
    } else {
        w_bank_off << 10
    };

    // 1. Load input activations DDR -> ActSRAM 0x0010_0000 via u=0 (ch=0x9 first: 9, a, d, e)
    insts.push(Instruction::movi(43, SRAM_ACT_1A));
    insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
    insts.push(Instruction::movi(38, act_bytes));
    let in_movi = insts.len();
    insts.push(Instruction::movi(
        46,
        (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
    insts.push(Instruction::movi(54, SRAM_ACT_1A));
    insts.push(Instruction::movi(56, act_bytes));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
    ));
    let in_dma = insts.len();
    insts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));
    patches.movi(in_addr, in_movi);
    patches.dma_load(in_addr, in_dma);

    // 2. Hand off ActSRAM input region to u=3 (ch=0xa, umask=r0=0)
    insts.push(Instruction::sram_region(0xa, 0, 0, 0, 43, 38));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
    ));
    insts.push(Instruction::dma_sync(3));

    // 3. Load 64x64 weight tile DDR -> Weight SRAM (B1=0x00b2_0000 or B0=0x00b0_0000) via 2D u=1 DMA
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    let w_movi = insts.len();
    insts.push(Instruction::movi(
        46,
        (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi_pair(41, 42, 1, w_bytes as u16));
    insts.push(Instruction::movi(43, w_sram_dst));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
    ));
    let w_dma = insts.len();
    insts.push(Instruction::dma_load_1d(46, 43, 41, 42));
    patches.movi(w_addr, w_movi);
    patches.dma_load(w_addr, w_dma);

    // 4. Release ActSRAM input to MAC via u=3 (sig=0x0105)
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
        DEP_SYNC_ACT_MAC,
    ));
    insts.push(Instruction::dma_sync(3));

    // 5. Declare output ActSRAM region (0x0000_0000, ch=0xd, slot=0, umask=0x4) after ch=0x9/0xa
    insts.push(Instruction::movi(36, SRAM_ACT_0A));
    insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
    insts.push(Instruction::movi(29, act_bytes));
    insts.push(Instruction::sram_region(0xd, 0, 37, 0, 36, 29));

    // 6. Configure MAC special registers & scoreboard DEPs, then execute single-pass MAC_EXEC
    insts.push(Instruction::movi(51, 1));
    insts.push(Instruction::movi(48, SRAM_ACT_1A));
    insts.push(Instruction::movi(52, act_bytes));
    insts.push(Instruction::movi(50, 1));
    insts.push(Instruction::movi(49, SRAM_ACT_0A));
    insts.push(Instruction::movi(53, act_bytes));
    insts.push(Instruction::movi(58, SRAM_ACT_1A));
    insts.push(Instruction::movi(59, SRAM_ACT_0A));
    insts.push(Instruction::movi(60, act_bytes));
    insts.push(Instruction::movi(61, act_bytes));
    insts.push(Instruction::movi(63, 0));

    insts.push(Instruction::dep_first(
        0x9,
        0,
        DEP_MAC_ENG,
        DEP_SYNC_ACT_MAC | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
    insts.push(Instruction::dep_first(
        0x5,
        0,
        DEP_MAC_ENG,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(
        0x5,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
        DEP_MAC_ENG,
    ));
    // CRITICAL: r5 is the hardware-reserved SRAM_08 ch=0xd slot register for MAC_OUT!
    // Must be explicitly initialized to match ch=0xd slot=0 before DEP_04 ch=0x3 wait=0xc104.
    insts.push(Instruction::movi(5, 0));
    insts.push(Instruction::dep_first(
        0x3,
        ch3_flags,
        DEP_MAC_OUT,
        DEP_SRAM_REGION | DEP_SYNC_ACT_MAC | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dep_last(
        0x3,
        ch3_flags,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
        DEP_MAC_OUT,
    ));

    insts.push(Instruction::movi(31, 0)); // reg0: param SRAM line 0
    let m_reg = if m_rows == 1 {
        1u8
    } else {
        insts.push(Instruction::movi(20, m_rows));
        20u8
    };
    insts.push(Instruction::movi(24, 64)); // reg5: K = 64
    insts.push(Instruction::movi(26, w_mode_reg6)); // reg6: weight SRAM offset + mode
    insts.push(Instruction::mac_exec_10(
        [31, m_reg, 1, 0, 0, 24, 26, 0, 0, 0],
        0x00,
    ));

    // 7. Sync u=4 -> Store ActSRAM 0x0000_0000 -> DDR output via u=5
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dma_sync(4));

    insts.push(Instruction::movi(27, u32::from(DEP_DMA_STORE)));
    let out_movi = insts.len();
    insts.push(Instruction::movi(
        47,
        (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0xe, 0, 27, 0, 36, 29));
    insts.push(Instruction::movi(54, SRAM_ACT_0A));
    insts.push(Instruction::movi(56, act_bytes));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
    ));
    let out_dma = insts.len();
    insts.push(Instruction::dma_store_1d_contig(36, 29, 47));
    patches.movi(out_addr, out_movi);
    patches.dma_store(out_addr, out_dma);
}

/// Emit a verified multi-tile `1 x K x N` GEMM (`K >= 128` even multiple of 128, `N` multiple of 64)
/// Emit multi-tile `M = 1, K >= 128, N >= 64` GEMM body supporting native W8 (`8`), W4 (`4`), and
/// W2 (`2`) weight modes using 2-pass Bank-A (even K-tiles) + Bank-B (odd K-tiles) on-chip
/// K-accumulation and double-buffered weight & output SRAM banks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_multitile_gemm_m1_body_bits(
    insts: &mut Vec<Instruction>,
    patches: &mut PatchBuilder,
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    k_dim: usize,
    n_dim: usize,
    weight_bits: u8,
    param_base_line: u16,
) {
    assert!(k_dim >= 128 && k_dim.is_multiple_of(128));
    assert!(n_dim >= 64 && n_dim.is_multiple_of(64));
    assert!(matches!(weight_bits, 2 | 4 | 8));

    let k_tiles = (k_dim / 64) as u32;
    let half_k = k_tiles / 2;
    let oc_tiles = (n_dim / 64) as u32;
    let bank_act_bytes = half_k * 64;
    let (tile_bytes, reg6_shift, reg6_flag): (u32, u32, u32) = match weight_bits {
        2 => (1024, 12, MAC_WEIGHT_W2_FLAG),
        4 => (2048, 11, MAC_WEIGHT_W4_FLAG),
        8 => (4096, 10, 0),
        _ => unreachable!(),
    };
    let oc_w_bytes = k_tiles * tile_bytes;
    let half_w_bytes = half_k * tile_bytes;

    // 1. Load even K-tiles (0, 2, ...) into ActSRAM Bank A (0x0010_0000, slot=0)
    //    and odd K-tiles (1, 3, ...) into ActSRAM Bank B (0x0040_0000, slot=1).
    insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
    insts.push(Instruction::movi(27, 0x80)); // DDR stride between same-parity K-tiles = 128B
    insts.push(Instruction::movi(29, 0x40)); // 64B per K-tile
    insts.push(Instruction::movi(23, half_k)); // nlin = K_tiles / 2
    insts.push(Instruction::movi(38, bank_act_bytes));

    for parity in 0u32..2 {
        let sram_dst = if parity == 0 {
            SRAM_ACT_1A
        } else {
            SRAM_ACT_1B
        };
        let slot_reg = parity as u8; // r0 = 0, r1 = 1
        let ddr_off = (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + parity * 64;
        insts.push(Instruction::movi(43, sram_dst));
        let in_movi = insts.len();
        insts.push(Instruction::movi(46, ddr_off));
        insts.push(Instruction::sram_region(0x9, slot_reg, 35, 0, 43, 38));
        insts.push(Instruction::movi(54, sram_dst));
        insts.push(Instruction::movi(56, bank_act_bytes));
        insts.push(Instruction::movi(62, parity));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        // 2D strided gather: DDR stride=128B (r27), len=64B (r29), nlin=half_k (r23) -> ActSRAM contig dstr=64B (r29)
        insts.push(Instruction::dma_2d(0, 46, 27, 29, 23, 43, 29, 8, 0));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        insts.push(Instruction::sram_region(0xa, slot_reg, 0, 0, 43, 38));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC,
            DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        ));
        insts.push(Instruction::dma_sync(3));
    }

    // Constant registers shared across all OC tiles
    insts.push(Instruction::movi(24, k_dim as u32)); // reg5 = K
    insts.push(Instruction::movi(25, (half_k - 1) << 16)); // reg8 = (half_k - 1) << 16
    insts.push(Instruction::movi(30, k_tiles - 1)); // reg3 on Pass 2 = total_K_tiles - 1
    insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
    insts.push(Instruction::movi(39, u32::from(DEP_DMA_STORE)));
    insts.push(Instruction::movi_pair(
        41,
        42,
        k_tiles as u16,
        tile_bytes as u16,
    )); // 2D u=1 DMA <= 4 KiB/line
    insts.push(Instruction::movi(60, 0x40));
    insts.push(Instruction::movi(61, 0x40));
    insts.push(Instruction::movi(63, 0));

    for oct in 0..oc_tiles {
        let is_first = oct == 0;
        let is_last = oct + 1 == oc_tiles;
        let out_sram = if oct % 2 == 0 {
            SRAM_ACT_0A
        } else {
            SRAM_ACT_0B
        };
        // Start on Bank B1 (0x00b2_0000) for oct=0
        let w_bank_off: u32 = if oct % 2 == 0 { 0x0002_0000 } else { 0 };
        let w_sram_dst = if oct % 2 == 0 {
            SRAM_WEIGHT_B1
        } else {
            SRAM_WEIGHT_B0
        };
        let param_ptr = (u32::from(param_base_line) << 16)
            | u32::from(param_base_line.wrapping_add((oct * 8) as u16));

        insts.push(Instruction::movi(5, oct));
        insts.push(Instruction::movi(36, out_sram));
        insts.push(Instruction::movi(31, param_ptr));

        // Declare output ActSRAM region for this OC tile
        insts.push(Instruction::sram_region(0xd, 5, 37, 0, 36, 29));

        // Load OC tile weights (even K-tiles first, then odd K-tiles) via 2D u=1 DMA
        let w_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (w_addr - NPU40_DRAM_BASE_ADDR) as u32 + oct * oc_w_bytes,
        ));
        insts.push(Instruction::movi(43, w_sram_dst));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD | DEP_MAC1,
            DEP_DMA_SYS_LOAD | DEP_MAC1,
        ));
        let w_dma = insts.len();
        insts.push(Instruction::dma_load_1d(46, 43, 41, 42));
        patches.movi(w_addr, w_movi);
        patches.dma_load(w_addr, w_dma);

        // Pass 1 (Bank A: even K-tiles)
        if is_first {
            insts.push(Instruction::movi(62, 0));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
                DEP_SYNC_ACT_MAC,
            ));
            insts.push(Instruction::dma_sync(3));
        }
        if is_last {
            insts.push(Instruction::movi(51, 1));
            insts.push(Instruction::movi(48, SRAM_ACT_1A));
            insts.push(Instruction::movi(52, bank_act_bytes));
        } else {
            insts.push(Instruction::movi(51, 0));
        }
        insts.push(Instruction::movi(50, 0));
        insts.push(Instruction::movi(58, SRAM_ACT_1A));
        insts.push(Instruction::movi(59, out_sram));

        let ch9_wait = if is_first {
            DEP_SYNC_ACT_MAC | DEP_MAC_ENG
        } else {
            DEP_MAC_ENG
        };
        let ch3_p1_wait = if is_first {
            DEP_SRAM_REGION | DEP_SYNC_ACT_MAC | DEP_MAC_OUT
        } else {
            DEP_SRAM_REGION | DEP_MAC_OUT
        };
        insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait));
        insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(
            0x5,
            0,
            DEP_MAC_ENG,
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_last(0x5, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(0x3, 0, DEP_MAC_OUT, ch3_p1_wait));
        insts.push(Instruction::dep_last(0x3, 0, DEP_MAC_OUT, DEP_MAC_OUT));

        let w_reg6_p1 = (w_bank_off << reg6_shift) | reg6_flag;
        insts.push(Instruction::movi(26, w_reg6_p1));
        insts.push(Instruction::mac_exec_10(
            [31, 1, 23, 0, 5, 24, 26, 0, 25, 0],
            0x00,
        ));

        // Pass 2 (Bank B: odd K-tiles -> finalize & write quantized INT8 output)
        if is_first {
            insts.push(Instruction::movi(62, 1));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
                DEP_SYNC_ACT_MAC,
            ));
            insts.push(Instruction::dma_sync(3));
        }
        if is_last {
            insts.push(Instruction::movi(51, 1));
            insts.push(Instruction::movi(48, SRAM_ACT_1B));
            insts.push(Instruction::movi(52, bank_act_bytes));
        } else {
            insts.push(Instruction::movi(51, 0));
        }
        insts.push(Instruction::movi(50, 1));
        insts.push(Instruction::movi(49, out_sram));
        insts.push(Instruction::movi(53, 0x40));
        insts.push(Instruction::movi(58, SRAM_ACT_1B));

        let ch3_p2_wait = if is_first {
            DEP_SYNC_ACT_MAC | DEP_MAC_OUT
        } else {
            DEP_MAC_OUT
        };
        insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait));
        insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_first(0x5, 0, DEP_MAC_ENG, DEP_MAC_ENG));
        insts.push(Instruction::dep_last(
            0x5,
            0,
            DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
            DEP_MAC_ENG,
        ));
        insts.push(Instruction::dep_first(0x3, 0, DEP_MAC_OUT, ch3_p2_wait));
        insts.push(Instruction::dep_last(
            0x3,
            0,
            DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
            DEP_MAC_OUT,
        ));

        let w_reg6_p2 = ((w_bank_off + half_w_bytes) << reg6_shift) | reg6_flag;
        insts.push(Instruction::movi(26, w_reg6_p2));
        insts.push(Instruction::mac_exec_10(
            [31, 1, 23, 30, 5, 24, 26, 0, 25, 0],
            0x00,
        ));

        // Sync u=4 -> Store 64B OC tile to DDR output via u=5
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
            DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
        ));
        insts.push(Instruction::dma_sync(4));

        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32 + oct * 64,
        ));
        insts.push(Instruction::sram_region(0xe, 5, 39, 0, 36, 29));
        insts.push(Instruction::movi(54, out_sram));
        insts.push(Instruction::movi(56, 0x40));
        insts.push(Instruction::movi(62, oct));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(36, 29, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);
    }
}

/// Emit multi-tile `M = 1, K >= 128, N >= 64` GEMM body (W4 or INT8 wrapper).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_multitile_gemm_m1_body(
    insts: &mut Vec<Instruction>,
    patches: &mut PatchBuilder,
    in_addr: u64,
    out_addr: u64,
    w_addr: u64,
    k_dim: usize,
    n_dim: usize,
    is_w4: bool,
    param_base_line: u16,
) {
    emit_multitile_gemm_m1_body_bits(
        insts,
        patches,
        in_addr,
        out_addr,
        w_addr,
        k_dim,
        n_dim,
        if is_w4 { 4 } else { 8 },
        param_base_line,
    );
}

/// Exact PCIe NPU card fixed-point GEMM reference matching `0xFF44` hardware post-MAC formula:
/// `y_i8 = clamp(round((sum_k x[r,k]*w[o,k] + bias_i24[o]) * mult[o] * 2^-(base_shift_hw + nib[o] - 7)), -128, 127)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cpu_ref_gemm_i8(
    x: &[i8],
    w: &[i8], // [N, K] row-major
    bias_i24: &[i32],
    mult_pos: &[u16],
    shift_nibs: &[u8],
    base_shift_hw: u8,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<i8> {
    let mut out = vec![0i8; m * n];
    for r in 0..m {
        for o in 0..n {
            let mut acc = i64::from(bias_i24[o]);
            for j in 0..k {
                acc += i64::from(x[r * k + j]) * i64::from(w[o * k + j]);
            }
            let exp =
                i32::from(base_shift_hw) + i32::from(shift_nibs[o]) - NPU40_POST_MAC_HW_Q7_OFFSET;
            let scaled = (acc as f64) * f64::from(mult_pos[o]) * 2.0f64.powi(-exp);
            out[r * n + o] = scaled.round().clamp(-128.0, 127.0) as i8;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_probe_n40(
    name: &str,
    in_hwc: [u32; 3],
    out_hwc: [u32; 3],
    arena: &mut ProbeArena,
    in_addr: u64,
    out_addr: u64,
    mut blobs: Vec<BinBlob>,
    insts: &[Instruction],
    patches: Vec<RlcPatch>,
    sim_plan: SimPlan,
) -> N40File {
    let isa_bytes = encode_stream(insts);
    let isa_len = isa_bytes.len();
    let isa_addr = arena.alloc(align_up(isa_len, 4096), 4096, 6);

    blobs.push(BinBlob::new(
        BlobKind::Instructions,
        vec![single_loc(isa_addr)],
        isa_bytes,
    ));

    let boot_bytes =
        program_loader((isa_addr - NPU40_DRAM_BASE_ADDR) as u32, isa_len, false).to_vec();
    let boot_patch = RlcPatch {
        base_addr: isa_addr,
        movi_sites: vec![1],
        dma_load_sites: vec![6],
        dma_store_sites: vec![],
    };
    blobs.push(BinBlob::new(
        BlobKind::Bootstrap,
        vec![single_loc(NPU40_IMEM_C0_LOCAL0)],
        boot_bytes,
    ));

    let rlc_groups = vec![
        RlcGroup {
            regions: arena.regions.clone(),
            patches,
            target_blobs: vec![RlcTargetBlob {
                blob_addr: isa_addr,
                blob_slot: 0,
            }],
        },
        RlcGroup {
            regions: arena.regions.clone(),
            patches: vec![boot_patch],
            target_blobs: vec![RlcTargetBlob {
                blob_addr: NPU40_IMEM_C0_LOCAL0,
                blob_slot: 0x14,
            }],
        },
    ];

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![single_loc(in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: in_hwc,
        logical_shape: in_hwc,
        padded_shape: in_hwc,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![1.0],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            in_hwc[0], in_hwc[1], in_hwc[1], in_hwc[2],
        )),
    };
    ipt.recompute_checksums();

    let mut opt = TensorDesc {
        name: "output".to_string(),
        locs: vec![single_loc(out_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: out_hwc,
        logical_shape: out_hwc,
        padded_shape: out_hwc,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![1.0],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            out_hwc[0], out_hwc[1], out_hwc[1], out_hwc[2],
        )),
    };
    opt.recompute_checksums();

    let mma_json = serde_json::json!({
        // Populate non-null recurrentStates and srcShapeMap for N40v7 metadata readers while
        // preserving the native n40c-probe source tag (not claiming ONNX origin).
        "info": {
            "infTypeMap": { "sg1": "Deeplearning" },
            "layerOrder": ["sg1"],
            "modelInputList": ["input"],
            "modelOutputList": ["output"],
            "opset": 17,
            "recurrentStates": {},
            "source": "n40c-probe",
            "srcShapeMap": {
                "input": [1, in_hwc[0], in_hwc[1], in_hwc[2]],
                "output": [1, out_hwc[0], out_hwc[1], out_hwc[2]],
            },
            "probeName": name,
        },
        "provenance": {
            "compiler": "npu40-open-compiler/n40c",
            "version": "0.1.0",
            "targetDevice": "npu40-rb",
        },
        "sg1": {
            "bundleIndex": 0,
            "inputList": ["input"],
            "isUnsupported": false,
            "layerName": "sg1",
            "layerType": "DeepLearning",
            "outputList": ["output"],
            "removeActList": [],
        },
        "n40c_sim": sim_plan,
    });

    let mut file = N40File {
        header: N40Header {
            reserved0: 0,
            format_version: 7,
            target_arch: TARGET_ARCH_NPU40_RB,
            compiler_patch: 0,
            compiler_minor: 1,
            compiler_major: 0,
            flags: 0,
            file_checksum: 0,
            components: vec![
                ComponentRev {
                    name: "npu40-open-compiler".to_string(),
                    git_rev: *b"00000002",
                },
                ComponentRev {
                    name: "n40c-container".to_string(),
                    git_rev: *b"00000002",
                },
            ],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: None,
        bundles: vec![Bundle {
            mta: [0, 0],
            cores: vec![single_core()],
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs,
            rmi: vec![
                RmiEntry {
                    id: 16,
                    index: 0,
                    scale: 1.0,
                    zero_point: 0,
                },
                RmiEntry {
                    id: 17,
                    index: 1,
                    scale: 1.0,
                    zero_point: 0,
                },
            ],
            cad: vec![],
            tail: TailSection::V7Rlc(rlc_groups),
        }],
    };
    file.recompute_checksums();
    file
}

pub(crate) fn identity_sim_plan(len: usize) -> SimPlan {
    SimPlan {
        paired_shifts: true,
        in_act_bits: 8,
        out_act_bits: 8,
        input_vid: 0,
        input_vids: Vec::new(),
        output_vid: 1,
        output_vids: vec![1],
        addresses: vec![],
        input_shape: vec![1, len],
        input_shapes: Vec::new(),
        output_shape: vec![1, len],
        input_scale: 1.0,
        input_scales: Vec::new(),
        output_scale: 1.0,
        params_blob_idx: None,
        lut_blob_idx: None,
        ops: vec![SimOp {
            name: "identity".to_string(),
            inputs: vec![0],
            output: 1,
            out_shape: vec![1, len],
            in_scale: 1.0,
            out_scale: 1.0,
            kind: SimOpKind::Identity,
        }],
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_sim_plan(
    m: usize,
    k: usize,
    n: usize,
    bits: u8,
    bank_interleaved: bool,
    weight_blob_idx: usize,
    params_blob_idx: usize,
    base_shift_q16: i32,
) -> SimPlan {
    SimPlan {
        paired_shifts: true,
        in_act_bits: 8,
        out_act_bits: 8,
        input_vid: 0,
        input_vids: Vec::new(),
        output_vid: 1,
        output_vids: vec![1],
        addresses: vec![],
        input_shape: vec![m, k],
        input_shapes: Vec::new(),
        output_shape: vec![m, n],
        input_scale: 1.0,
        input_scales: Vec::new(),
        output_scale: 1.0,
        params_blob_idx: Some(params_blob_idx),
        lut_blob_idx: None,
        ops: vec![SimOp {
            name: "linear".to_string(),
            inputs: vec![0],
            output: 1,
            out_shape: vec![m, n],
            in_scale: 1.0,
            out_scale: 1.0,
            kind: SimOpKind::Linear {
                weight_blob_idx,
                param_byte_offset: 0,
                base_shift: base_shift_q16,
                lut_byte_offset: None,
                oc: n,
                ic: k,
                bits,
                bank_interleaved,
                act: n40c_ir::FusedAct::None,
                w_scales: vec![1.0; n],
                smooth_scales: None,
            },
        }],
    }
}

/// Generate the full silicon micro-probe suite (all single-core N40v7, tiny `< 80 KiB`).
pub fn generate_silicon_probe_suite() -> Vec<GeneratedProbe> {
    let mut probes = Vec::new();

    // -------------------------------------------------------------------------
    // 00_pure_halt: known-good silicon control (doorbell + FENCE + 7x HALT)
    // -------------------------------------------------------------------------
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, None, false);
        emit_probe_epilogue(&mut insts);
        let input_i8: Vec<i8> = (1..=64).map(|i| i as i8).collect();
        let n40 = build_probe_n40(
            "00_pure_halt",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            Vec::new(),
            &insts,
            patches.finish(),
            identity_sim_plan(64),
        );
        probes.push(GeneratedProbe {
            name: "00_pure_halt".to_string(),
            description: "Minimal control probe: cold boot + DONE doorbell + HALT".to_string(),
            n40,
            expected_i8: vec![0i8; 64],
            input_i8,
            input_shape: vec![1, 64],
            output_shape: vec![1, 64],
            check_output: false,
        });
    }

    // -------------------------------------------------------------------------
    // 01a_dma_minimal: scoreboard-fixed DDR -> ActSRAM -> DDR loopback (no init/SRAM_08)
    // -------------------------------------------------------------------------
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, None, false);

        insts.push(Instruction::movi(22, SRAM_ACT_1A));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            26,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            27,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi(6, 0x40));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, 0x40));
        insts.push(Instruction::movi(62, 0));
        // Scoreboard fix vs stalled identity.n40: u=0 signals u=5 (0x0400) | self (0x0020)
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 26, 6, 22));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(22, 6, 27));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);
        let input_i8: Vec<i8> = (0i32..64).map(|i| ((i * 3) - 95) as i8).collect();
        let n40 = build_probe_n40(
            "01a_dma_minimal",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            Vec::new(),
            &insts,
            patches.finish(),
            identity_sim_plan(64),
        );
        probes.push(GeneratedProbe {
            name: "01a_dma_minimal".to_string(),
            description: "Minimal scoreboard-fixed u=0 DDR->ActSRAM -> u=5 ActSRAM->DDR copy (64B)"
                .to_string(),
            n40,
            expected_i8: input_i8.clone(),
            input_i8,
            input_shape: vec![1, 64],
            output_shape: vec![1, 64],
            check_output: true,
        });
    }

    // -------------------------------------------------------------------------
    // 01b_dma_init_sram08: loopback (128B)
    // -------------------------------------------------------------------------
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(128, 4096, 1);
        let out_addr = arena.alloc(128, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, None, true);

        insts.push(Instruction::movi(46, SRAM_ACT_0A));
        insts.push(Instruction::movi(45, 0x80));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        insts.push(Instruction::movi(26, u32::from(DEP_DMA_STORE)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            43,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));

        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 46, 45));
        insts.push(Instruction::movi(54, SRAM_ACT_0A));
        insts.push(Instruction::movi(56, 0x80));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 43, 45, 46));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        insts.push(Instruction::sram_region(0xe, 0, 26, 0, 46, 45));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(46, 45, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);
        let input_i8: Vec<i8> = (0i32..128).map(|i| (i - 64) as i8).collect();
        let n40 = build_probe_n40(
            "01b_dma_init_sram08",
            [1, 1, 128],
            [1, 1, 128],
            &mut arena,
            in_addr,
            out_addr,
            Vec::new(),
            &insts,
            patches.finish(),
            identity_sim_plan(128),
        );
        probes.push(GeneratedProbe {
            name: "01b_dma_init_sram08".to_string(),
            description: "Full engine-init + SRAM_08 ch=0x9/0xe DDR->ActSRAM->DDR loopback (128B)"
                .to_string(),
            n40,
            expected_i8: input_i8.clone(),
            input_i8,
            input_shape: vec![1, 128],
            output_shape: vec![1, 128],
            check_output: true,
        });
    }

    // -------------------------------------------------------------------------
    // 01c_dma_u1_params_weights: isolates u=1 Param (0x0090_0000) + Weight (0x00b2_0000) DMA!
    // -------------------------------------------------------------------------
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let w_packed = vec![0x5Au8; 4096];
        let w_addr = arena.alloc(w_packed.len(), 4096, 5);
        let p_bytes = vec![0u8; 4096];
        let p_addr = arena.alloc(p_bytes.len(), 4096, 6);
        let blobs = vec![
            BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], w_packed),
            BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], p_bytes),
        ];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, Some((p_addr, 4096)), true);

        // Load 4 KiB weights via u=1 (wait=0x0042, 2D dma_load_1d) WITHOUT MAC_EXEC
        let w_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi_pair(41, 42, 1, 4096));
        insts.push(Instruction::movi(43, SRAM_WEIGHT_B1));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD | DEP_MAC1,
            DEP_DMA_SYS_LOAD | DEP_MAC1,
        ));
        let w_dma = insts.len();
        insts.push(Instruction::dma_load_1d(46, 43, 41, 42));
        patches.movi(w_addr, w_movi);
        patches.dma_load(w_addr, w_dma);

        // 64B u=0 -> u=5 loopback proving u=1 Param+Weight loads completed without stalling
        insts.push(Instruction::movi(46, SRAM_ACT_0A));
        insts.push(Instruction::movi(45, 0x40));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        insts.push(Instruction::movi(26, u32::from(DEP_DMA_STORE)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            43,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 46, 45));
        insts.push(Instruction::movi(54, SRAM_ACT_0A));
        insts.push(Instruction::movi(56, 0x40));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 43, 45, 46));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);
        insts.push(Instruction::sram_region(0xe, 0, 26, 0, 46, 45));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(46, 45, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);
        let input_i8: Vec<i8> = (0i32..64).map(|i| ((i * 2) - 63) as i8).collect();
        let n40 = build_probe_n40(
            "01c_dma_u1_params_weights",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            identity_sim_plan(64),
        );
        probes.push(GeneratedProbe {
            name: "01c_dma_u1_params_weights".to_string(),
            description: "Isolates u=1 Param+Weight SRAM DMA (wait=0x0040 & 0x0042) + 64B loopback"
                .to_string(),
            n40,
            expected_i8: input_i8.clone(),
            input_i8,
            input_shape: vec![1, 64],
            output_shape: vec![1, 64],
            check_output: true,
        });
    }

    // -------------------------------------------------------------------------
    // 01d_u3_handoff_only: isolates u=0 -> SRAM_08 ch=0xa -> u=3 sync chain WITHOUT MAC_EXEC!
    // -------------------------------------------------------------------------
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let w_packed = vec![0x5Au8; 4096];
        let w_addr = arena.alloc(w_packed.len(), 4096, 5);
        let p_bytes = vec![0u8; 4096];
        let p_addr = arena.alloc(p_bytes.len(), 4096, 6);
        let blobs = vec![
            BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], w_packed),
            BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], p_bytes),
        ];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, Some((p_addr, 4096)), true);

        // u=0 loads 64B -> ActSRAM 0x0010_0000 signaling u=5 | u=3 | u=0
        insts.push(Instruction::movi(43, SRAM_ACT_1A));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        insts.push(Instruction::movi(26, u32::from(DEP_DMA_STORE)));
        insts.push(Instruction::movi(38, 0x40));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, 0x40));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // Exact u=3 handoff chain from GEMM (ch=0xa + DMA_SYNC(3) #1 + u=1 weights + DMA_SYNC(3) #2 -> u=5)
        insts.push(Instruction::sram_region(0xa, 0, 0, 0, 43, 38));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC,
            DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        ));
        insts.push(Instruction::dma_sync(3));

        let w_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi_pair(41, 42, 1, 4096));
        insts.push(Instruction::movi(44, SRAM_WEIGHT_B1));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD | DEP_MAC1,
            DEP_DMA_SYS_LOAD | DEP_MAC1,
        ));
        let w_dma = insts.len();
        insts.push(Instruction::dma_load_1d(46, 44, 41, 42));
        patches.movi(w_addr, w_movi);
        patches.dma_load(w_addr, w_dma);

        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_SYNC_ACT_MAC,
            DEP_SYNC_ACT_MAC,
        ));
        insts.push(Instruction::dma_sync(3));

        // u=5 waits on u=3 (0x0100) + u=0 (0x0020) + u=5 (0x0400) + SRAM_08 (0xc000)
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 26, 0, 43, 38));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(43, 38, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);
        let input_i8: Vec<i8> = (0i32..64).map(|i| (63 - (i * 2)) as i8).collect();
        let n40 = build_probe_n40(
            "01d_u3_handoff_only",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            identity_sim_plan(64),
        );
        probes.push(GeneratedProbe {
            name: "01d_u3_handoff_only".to_string(),
            description: "Isolates u=0 -> SRAM_08 ch=0xa -> u=3 sync + u=1 weights -> u=5 loopback"
                .to_string(),
            n40,
            expected_i8: input_i8.clone(),
            input_i8,
            input_shape: vec![1, 64],
            output_shape: vec![1, 64],
            check_output: true,
        });
    }

    // -------------------------------------------------------------------------
    // 02a/02b/02c: 1 x 64 x 64 INT8 Identity GEMM (X * I = X) surgical variants
    //   02a: r5=0 + 4K-aligned + Weight Bank B1 (0x00b2_0000) + ch3=0x30
    //   02b: r5=0 + 4K-aligned + Weight Bank B1 (0x00b2_0000) + ch3=0x34
    //   02c: r5=0 + 4K-aligned + Weight Bank B0 (0x00b0_0000) + ch3=0x30 (tests Bank B0 on 1st MAC)
    // -------------------------------------------------------------------------
    for &(probe_name, use_bank_b1, ch3_flags, desc) in &[
        (
            "02a_gemm_64x64_i8_id_r5_ch30",
            true,
            0u32,
            "64x64 INT8 X*I=X (r5=0, 4K-aligned, Bank B1, ch3=0x30)",
        ),
        (
            "02b_gemm_64x64_i8_id_r5_ch34",
            true,
            DEP_CH3_COMMIT_FLAG,
            "64x64 INT8 X*I=X (r5=0, 4K-aligned, Bank B1, ch3=0x34)",
        ),
        (
            "02c_gemm_64x64_i8_id_r5_b0",
            false,
            0u32,
            "64x64 INT8 X*I=X (r5=0, 4K-aligned, Bank B0, ch3=0x30)",
        ),
    ] {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);

        let mut w_eye = vec![0i8; 64 * 64];
        for i in 0..64 {
            w_eye[i * 64 + i] = 1;
        }
        let w_packed = pack_weights_npu40_int8(&w_eye, 64, 64, 1, 1, false);
        let w_addr = arena.alloc(w_packed.len(), 4096, 5);

        let bias_i24 = vec![0i32; 64];
        let mult_pos = vec![32768u16; 64];
        let shift_nibs = vec![0u8; 64];
        let base_shift_hw = 22u8; // 32768 * 2^-(22 + 0 - 7) = 1.0 exact!
        let mut p_bytes = encode_post_mac_params_direct(
            &bias_i24,
            &mult_pos,
            &mult_pos,
            &shift_nibs,
            base_shift_hw,
        );
        p_bytes.resize(align_up(p_bytes.len().max(4096), 4096), 0);
        let p_len = p_bytes.len();
        let p_addr = arena.alloc(p_len, 4096, 6);

        let blobs = vec![
            BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], w_packed),
            BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], p_bytes),
        ];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, Some((p_addr, p_len)), true);
        emit_single_tile_gemm_body(
            &mut insts,
            &mut patches,
            in_addr,
            out_addr,
            w_addr,
            1,
            false,
            use_bank_b1,
            ch3_flags,
        );
        emit_probe_epilogue(&mut insts);

        let input_i8: Vec<i8> = (0i32..64).map(|i| ((i * 3) - 94) as i8).collect();
        let expected_i8 = cpu_ref_gemm_i8(
            &input_i8,
            &w_eye,
            &bias_i24,
            &mult_pos,
            &shift_nibs,
            base_shift_hw,
            1,
            64,
            64,
        );
        assert_eq!(expected_i8, input_i8);

        let n40 = build_probe_n40(
            probe_name,
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            linear_sim_plan(1, 64, 64, 8, false, 0, 1, -1),
        );
        probes.push(GeneratedProbe {
            name: probe_name.to_string(),
            description: desc.to_string(),
            n40,
            input_i8,
            expected_i8,
            input_shape: vec![1, 64],
            output_shape: vec![1, 64],
            check_output: true,
        });
    }

    // -------------------------------------------------------------------------
    // 03_gemm_64x64_i8_known: M=4, K=64, N=64 non-trivial INT8 GEMM + bias + per-ch shifts
    // -------------------------------------------------------------------------
    {
        let (m, k, n) = (4usize, 64usize, 64usize);
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(m * k, 4096, 1);
        let out_addr = arena.alloc(m * n, 4096, 2);

        let mut w_mat = vec![0i8; n * k];
        for o in 0..n {
            for j in 0..k {
                let v = (((o * 37 + j * 13 + 7) % 31) as i32) - 15;
                w_mat[o * k + j] = v as i8;
            }
        }
        let w_packed = pack_weights_npu40_int8(&w_mat, n, k, 1, 1, false);
        let w_addr = arena.alloc(w_packed.len(), 4096, 5);

        let bias_i24: Vec<i32> = (0..n).map(|o| ((o as i32) - 32) * 19).collect();
        let mult_pos: Vec<u16> = (0..n).map(|o| 36000u16 + (o as u16) * 320).collect();
        let shift_nibs: Vec<u8> = (0..n).map(|o| (o % 3) as u8).collect();
        let base_shift_hw = 27u8; // total shift = 27 + nib - 7 = 20..22 (divides ~1024..4096 -> clean INT8 range)
        let mut p_bytes = encode_post_mac_params_direct(
            &bias_i24,
            &mult_pos,
            &mult_pos,
            &shift_nibs,
            base_shift_hw,
        );
        p_bytes.resize(align_up(p_bytes.len().max(4096), 4096), 0);
        let p_len = p_bytes.len();
        let p_addr = arena.alloc(p_len, 4096, 6);

        let blobs = vec![
            BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], w_packed),
            BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], p_bytes),
        ];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, Some((p_addr, p_len)), true);
        emit_single_tile_gemm_body(
            &mut insts,
            &mut patches,
            in_addr,
            out_addr,
            w_addr,
            m as u32,
            false,
            true,
            0,
        );
        emit_probe_epilogue(&mut insts);

        let input_i8: Vec<i8> = (0..m * k)
            .map(|i| (((i * 29 + 11) % 61) as i32 - 30) as i8)
            .collect();
        let expected_i8 = cpu_ref_gemm_i8(
            &input_i8,
            &w_mat,
            &bias_i24,
            &mult_pos,
            &shift_nibs,
            base_shift_hw,
            m,
            k,
            n,
        );

        let n40 = build_probe_n40(
            "03_gemm_64x64_i8_known",
            [m as u32, 1, k as u32],
            [m as u32, 1, n as u32],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            linear_sim_plan(m, k, n, 8, false, 0, 1, i32::from(base_shift_hw) - 23),
        );
        probes.push(GeneratedProbe {
            name: "03_gemm_64x64_i8_known".to_string(),
            description: "Non-trivial 4x64x64 INT8 GEMM with per-channel bias/mult/shift nibbles"
                .to_string(),
            n40,
            input_i8,
            expected_i8,
            input_shape: vec![m, k],
            output_shape: vec![m, n],
            check_output: true,
        });
    }

    // -------------------------------------------------------------------------
    // 04_gemm_64x64_w4_known: M=4, K=64, N=64 W4xA8 GEMM (verifies OC_pair_B32 & 0x4000!)
    // -------------------------------------------------------------------------
    {
        let (m, k, n) = (4usize, 64usize, 64usize);
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(m * k, 4096, 1);
        let out_addr = arena.alloc(m * n, 4096, 2);

        let mut w_mat = vec![0i8; n * k];
        for o in 0..n {
            for j in 0..k {
                // Distinct patterns for oc=0..31 (low nibble) vs oc=32..63 (high nibble)
                let v = if o < 32 {
                    (((o * 11 + j * 5 + 3) % 15) as i32) - 7
                } else {
                    (((o * 19 + j * 7 + 1) % 15) as i32) - 7
                };
                w_mat[o * k + j] = v as i8;
            }
        }
        let w_packed = pack_weights_npu40_int4_with_interleave(&w_mat, n, k, 1, 1, false);
        let w_addr = arena.alloc(w_packed.len(), 4096, 5);

        let bias_i24: Vec<i32> = (0..n).map(|o| ((o as i32) - 32) * 11).collect();
        let mult_pos: Vec<u16> = (0..n).map(|o| 40000u16 + (o as u16) * 256).collect();
        let shift_nibs: Vec<u8> = (0..n).map(|o| (o % 2) as u8).collect();
        let base_shift_hw = 26u8;
        let mut p_bytes = encode_post_mac_params_direct(
            &bias_i24,
            &mult_pos,
            &mult_pos,
            &shift_nibs,
            base_shift_hw,
        );
        p_bytes.resize(align_up(p_bytes.len().max(4096), 4096), 0);
        let p_len = p_bytes.len();
        let p_addr = arena.alloc(p_len, 4096, 6);

        let blobs = vec![
            BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], w_packed),
            BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], p_bytes),
        ];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, Some((p_addr, p_len)), true);
        emit_single_tile_gemm_body(
            &mut insts,
            &mut patches,
            in_addr,
            out_addr,
            w_addr,
            m as u32,
            true,
            true,
            0,
        );
        emit_probe_epilogue(&mut insts);

        let input_i8: Vec<i8> = (0..m * k)
            .map(|i| (((i * 23 + 5) % 51) as i32 - 25) as i8)
            .collect();
        let expected_i8 = cpu_ref_gemm_i8(
            &input_i8,
            &w_mat,
            &bias_i24,
            &mult_pos,
            &shift_nibs,
            base_shift_hw,
            m,
            k,
            n,
        );

        let n40 = build_probe_n40(
            "04_gemm_64x64_w4_known",
            [m as u32, 1, k as u32],
            [m as u32, 1, n as u32],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            linear_sim_plan(m, k, n, 4, false, 0, 1, i32::from(base_shift_hw) - 23),
        );
        probes.push(GeneratedProbe {
            name: "04_gemm_64x64_w4_known".to_string(),
            description: "Non-trivial 4x64x64 W4xA8 GEMM verifying OC_pair_B32 & MAC W4 bit 14"
                .to_string(),
            n40,
            input_i8,
            expected_i8,
            input_shape: vec![m, k],
            output_shape: vec![m, n],
            check_output: true,
        });
    }

    // -------------------------------------------------------------------------
    // 05_gemm_256x256_tiled: M=1, K=256, N=256 INT8 2-pass K-accumulated + 4 OC-tile GEMM
    // 06_gemm_256x256_w4_tiled: M=1, K=256, N=256 W4xA8 2-pass K-accumulated + 4 OC-tile GEMM
    // -------------------------------------------------------------------------
    for &(probe_name, is_w4, desc) in &[
        (
            "05_gemm_256x256_tiled",
            false,
            "Multi-tile 1x256x256 INT8 GEMM (4 K-tiles 2-pass Bank A/B + 4 OC-tiles)",
        ),
        (
            "06_gemm_256x256_w4_tiled",
            true,
            "Multi-tile 1x256x256 W4xA8 GEMM (4 K-tiles 2-pass Bank A/B + 4 OC-tiles, < 40 KiB)",
        ),
    ] {
        let (m, k, n) = (1usize, 256usize, 256usize);
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(m * k, 4096, 1);
        let out_addr = arena.alloc(m * n, 4096, 2);

        let mut w_mat = vec![0i8; n * k];
        for o in 0..n {
            for j in 0..k {
                let v = if is_w4 {
                    (((o * 17 + j * 11 + 5) % 15) as i32) - 7
                } else {
                    (((o * 31 + j * 19 + 3) % 29) as i32) - 14
                };
                w_mat[o * k + j] = v as i8;
            }
        }
        let w_packed = if is_w4 {
            pack_weights_npu40_int4_with_interleave(&w_mat, n, k, 1, 1, true)
        } else {
            pack_weights_npu40_int8(&w_mat, n, k, 1, 1, true)
        };
        let w_addr = arena.alloc(w_packed.len(), 4096, 5);

        let bias_i24: Vec<i32> = (0..n).map(|o| ((o as i32) - 128) * 13).collect();
        let mult_pos: Vec<u16> = (0..n).map(|o| 36000u16 + ((o % 64) as u16) * 320).collect();
        let shift_nibs: Vec<u8> = (0..n).map(|o| (o % 2) as u8).collect();
        let base_shift_hw = 28u8;
        let mut p_bytes = encode_post_mac_params_direct(
            &bias_i24,
            &mult_pos,
            &mult_pos,
            &shift_nibs,
            base_shift_hw,
        );
        p_bytes.resize(align_up(p_bytes.len().max(4096), 4096), 0);
        let p_len = p_bytes.len();
        let p_addr = arena.alloc(p_len, 4096, 6);

        let blobs = vec![
            BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], w_packed),
            BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], p_bytes),
        ];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, Some((p_addr, p_len)), true);
        emit_multitile_gemm_m1_body(
            &mut insts,
            &mut patches,
            in_addr,
            out_addr,
            w_addr,
            k,
            n,
            is_w4,
            0,
        );
        emit_probe_epilogue(&mut insts);

        let input_i8: Vec<i8> = (0..m * k)
            .map(|i| (((i * 29 + 7) % 55) as i32 - 27) as i8)
            .collect();
        let expected_i8 = cpu_ref_gemm_i8(
            &input_i8,
            &w_mat,
            &bias_i24,
            &mult_pos,
            &shift_nibs,
            base_shift_hw,
            m,
            k,
            n,
        );

        let n40 = build_probe_n40(
            probe_name,
            [m as u32, 1, k as u32],
            [m as u32, 1, n as u32],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            linear_sim_plan(
                m,
                k,
                n,
                if is_w4 { 4 } else { 8 },
                true,
                0,
                1,
                i32::from(base_shift_hw) - 23,
            ),
        );
        probes.push(GeneratedProbe {
            name: probe_name.to_string(),
            description: desc.to_string(),
            n40,
            input_i8,
            expected_i8,
            input_shape: vec![m, k],
            output_shape: vec![m, n],
            check_output: true,
        });
    }

    // -------------------------------------------------------------------------
    // 07_gemm_256x256_loop_w4: validates compile_npu40_gemm (BR_6b loop + W4)
    // -------------------------------------------------------------------------
    probes.push(build_compile_gemm_probe(
        "07_gemm_256x256_loop_w4",
        "compile_npu40_gemm 1x256x256 W4xA8 verifying BR_6b OC ping-pong loop",
        256,
        256,
        4,
    ));

    probes
}

/// Build one deterministic self-verifying probe directly through `compile_npu40_gemm` so the
/// production LLM GEMM compiler path (`BR_6b` loop, multi-K-chunk, mid-stream Param SRAM
/// reload) is exercised bit-for-bit.
pub fn build_compile_gemm_probe(
    name: &str,
    description: &str,
    k: usize,
    n: usize,
    bits: u8,
) -> GeneratedProbe {
    let m = 1usize;
    let is_w4 = bits == 4;
    let mut w_q = vec![0i8; n * k];
    let mut st = 0x9e37_79b9_7f4a_7c15u64 ^ ((k as u64) << 16) ^ (n as u64) ^ u64::from(bits);
    let mut next_u32 = || -> u32 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 32) as u32
    };
    for v in &mut w_q {
        let r = next_u32();
        *v = if is_w4 {
            ((r % 15) as i32 - 7) as i8
        } else {
            ((r % 31) as i32 - 15) as i8
        };
    }
    let input_i8: Vec<i8> = (0..k)
        .map(|i| (((i * 29 + 11) % 55) as i32 - 27) as i8)
        .collect();

    // Scale weights inversely with sqrt(K) so outputs spread cleanly across [-90, +90] with
    // per-channel scale variation (exercising Stripe-7 nibbles and per-tile byte[496]).
    let base_ws = 1.0f32 / ((k as f32).sqrt() * if is_w4 { 2.5 } else { 5.0 });
    let w_scales: Vec<f32> = (0..n)
        .map(|o| base_ws * (0.65 + 0.70 * ((o % 7) as f32 / 6.0)))
        .collect();
    let bias: Vec<f32> = (0..n)
        .map(|o| ((o as i32 % 19) - 9) as f32 * 0.45)
        .collect();

    let n40 = compile_npu40_gemm(&Npu40GemmSpec {
        name,
        m,
        k,
        n,
        bits,
        w_q: &w_q,
        w_scales: &w_scales,
        bias: Some(&bias),
        in_scale: 1.0,
        out_scale: 1.0,
        out_scales: None,
        n40_version: 7,
        core_mode: CoreMode::Single,
        knobs: Npu40GemmIsaKnobs::default(),
    })
    .expect("compile_npu40_gemm probe must succeed");

    // Compute exact fixed-point reference directly from the emitted 0xFF44 Param blob.
    let p_blob = n40.bundles[0]
        .blobs
        .iter()
        .find(|b| b.kind == BlobKind::Params)
        .expect("probe missing 0xFF44 Params blob");
    let ch_params = decode_post_mac_params(&p_blob.data, n);
    let mut expected_i8 = vec![0i8; n];
    for (o, (out_slot, p)) in expected_i8.iter_mut().zip(&ch_params).enumerate() {
        let mut acc = i64::from(p.bias_i24);
        let row = &w_q[o * k..(o + 1) * k];
        for j in 0..k {
            acc += i64::from(input_i8[j]) * i64::from(row[j]);
        }
        let mult = if acc >= 0 { p.mult_pos } else { p.mult_neg };
        let exp = i32::from(p.base_shift_hw) + i32::from(p.shift_lo) - NPU40_POST_MAC_HW_Q7_OFFSET;
        let scaled = (acc as f64) * f64::from(mult) * 2.0f64.powi(-exp);
        *out_slot = scaled.round().clamp(-128.0, 127.0) as i8;
    }

    GeneratedProbe {
        name: name.to_string(),
        description: description.to_string(),
        n40,
        input_i8,
        expected_i8,
        input_shape: vec![m, k],
        output_shape: vec![m, n],
        check_output: true,
    }
}

/// Emit the full-scale `skt/A.X-3.1-Light` projection-shape probes (`q/k/v/o`, `gate/up`,
/// `down`) compiled directly through `compile_npu40_gemm`.
pub fn emit_ax31_shape_probes() -> Vec<GeneratedProbe> {
    vec![
        build_compile_gemm_probe(
            "08_gemm_4096x4096_i8_ax31",
            "skt/A.X-3.1-Light q/k/v/o shape 1x4096x4096 INT8 (2 K-chunks, 64 OC tiles BR_6b)",
            4096,
            4096,
            8,
        ),
        build_compile_gemm_probe(
            "09_gemm_4096x4096_w4_ax31",
            "skt/A.X-3.1-Light q/k/v/o shape 1x4096x4096 W4xA8 (2 K-chunks, 64 OC tiles BR_6b)",
            4096,
            4096,
            4,
        ),
        build_compile_gemm_probe(
            "10_gemm_10880x4096_w4_ax31",
            "skt/A.X-3.1-Light gate/up shape 1x4096x10880 W4xA8 (170 OC tiles -> Param SRAM reload)",
            4096,
            10880,
            4,
        ),
        build_compile_gemm_probe(
            "11_gemm_4096x10880_w4_ax31",
            "skt/A.X-3.1-Light down shape 1x10880x4096 W4xA8 (170 K-tiles = 6 super-chunks)",
            10880,
            4096,
            4,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_sim::validate_container;

    #[test]
    fn probe_suite_passes_single_n40v7_compliance_validation() {
        let probes = generate_silicon_probe_suite();
        assert!(!probes.is_empty());
        let mut started = 0;
        for p in &probes {
            let rep = validate_container(&p.n40);
            assert!(
                rep.is_ok() && rep.warnings().next().is_none(),
                "probe {} failed validation: {:?}",
                p.name,
                rep.findings
            );
            let mma = p.n40.mma[0].decode_json().expect("decode @MMA");
            assert!(
                mma["info"]["recurrentStates"].is_object(),
                "probe {} missing info.recurrentStates",
                p.name
            );
            assert!(
                mma["info"]["srcShapeMap"].is_object(),
                "probe {} missing info.srcShapeMap",
                p.name
            );
            // Every Single stream that primes engines must emit CTRL_77 r45=0, r44=1 and
            // movi(r5, 0) right after the start-up.
            for blob in &p.n40.bundles[0].blobs {
                if blob.kind == BlobKind::Instructions {
                    let insts = n40c_isa::decode_stream(&blob.data).expect("decode_stream");
                    if let Some(ei_idx) = insts
                        .iter()
                        .position(|w| n40c_isa::is_first_load_gate(*w, false))
                    {
                        started += 1;
                        // The gate, then the load unit's sync.
                        let ei_end = ei_idx + 1;
                        assert_eq!(
                            insts.get(ei_end + 1),
                            Some(&Instruction::ctrl_77(45, 0)),
                            "probe {} missing adjacent CTRL_77 r45=0 at word {}",
                            p.name,
                            ei_end + 1
                        );
                        assert_eq!(
                            insts.get(ei_end + 2),
                            Some(&Instruction::ctrl_77(44, 1)),
                            "probe {} missing adjacent CTRL_77 r44=1 at word {}",
                            p.name,
                            ei_end + 2
                        );
                        assert_eq!(
                            insts.get(ei_end + 3),
                            Some(&Instruction::movi(5, 0)),
                            "probe {} missing adjacent movi(r5, 0) at word {}",
                            p.name,
                            ei_end + 3
                        );
                    }
                }
            }
        }
        assert!(started > 0, "no probe starts the engines");
    }
}
