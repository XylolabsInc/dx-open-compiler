// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Single-mode PCIe NPU card A16/O16 (`W4A16`, `W8A16`, selective A16) behaviour-and-timing
//! micro-probe suite generator and static contract validator.
//!
//! Emits N40v7 Single-core probes (`a16_00`..`a16_21`) covering:
//! - Group 0: INT8 W8/W4 controls and 128 B raw DMA loopback.
//! - Group 1: Single-pass `K=64` O16 output layout/shift/sign-extension (`a16_02`), A16 input
//!   layout/signedness/shift (`a16_03`..`a16_05`), and A16->O16 end-to-end check (`a16_06`).
//! - Group 2: Selective A16<->A8 replay (`a16_07`), W4A16 (`a16_08`..`a16_09`), arithmetic
//!   saturation/clamp/`pm`/`nm` limits (`a16_10`, `a16_14`), and 2-pass dual-bank `K=256`
//!   split-K and `B1/B0` ping-pong (`a16_11`..`a16_13`).
//! - Group 3: 11 matched Single-core timing benchmarks (`256x256` and `1024x1024`, W8 and W4,
//!   A8->O8 vs A16->O8 vs A16->O16) plus `K=1024` 32-bit vs 40-bit accumulator boundary
//!   discriminator (`a16_20`).
//! - Group 4: Post-run W8 A8->O8 health sentinel (`a16_21`).

use std::collections::BTreeMap;

use n40c_container::*;
use n40c_isa::{
    DEP_CH3_COMMIT_FLAG, DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG,
    DEP_MAC_OUT, DEP_MAC1, DEP_SRAM_REGION, DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT, Instruction,
    MAC_WEIGHT_W4_FLAG, SRAM_ACT_0A, SRAM_ACT_0B, SRAM_ACT_1A, SRAM_ACT_1B, SRAM_ACT_2A,
    SRAM_ACT_2B, SRAM_DUMMY_SCRATCH, SRAM_WEIGHT_B0, SRAM_WEIGHT_B1, decode_stream,
};
use n40c_quant::{
    NPU40_POST_MAC_HW_Q7_OFFSET, align_up, encode_post_mac_params_direct,
    pack_weights_npu40_int4_with_interleave, pack_weights_npu40_int8,
};
use n40c_sim::validate_container;
use serde::{Deserialize, Serialize};

use crate::probes::{
    PatchBuilder, ProbeArena, build_probe_n40, emit_probe_epilogue, emit_probe_prologue,
    identity_sim_plan, single_loc,
};
use crate::probes_p2::verify_probe_scoreboard;

/// Activation width mode on `MAC_EXEC` (`regs[0]` bits `[13:12]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActWidthMode {
    /// 8-bit input (`64 B/tile`) -> 8-bit output (`64 B/tile`).
    A8O8,
    /// 8-bit input (`64 B/tile`) -> 16-bit output (`128 B/tile`).
    A8O16,
    /// 16-bit input (`128 B/tile`) -> 8-bit output (`64 B/tile`).
    A16O8,
    /// 16-bit input (`128 B/tile`) -> 16-bit output (`128 B/tile`).
    A16O16,
}

impl ActWidthMode {
    pub const fn reg0_width_bits(self) -> u32 {
        match self {
            Self::A8O8 => 0x0000,
            Self::A8O16 => 0x1000,
            Self::A16O8 => 0x2000,
            Self::A16O16 => 0x3000,
        }
    }

    pub const fn in_is_16(self) -> bool {
        matches!(self, Self::A16O8 | Self::A16O16)
    }

    pub const fn out_is_16(self) -> bool {
        matches!(self, Self::A8O16 | Self::A16O16)
    }

    pub const fn in_tile_bytes(self) -> u32 {
        if self.in_is_16() { 128 } else { 64 }
    }

    pub const fn out_tile_bytes(self) -> u32 {
        if self.out_is_16() { 128 } else { 64 }
    }

    /// `r63` packed tile-width selector for `M = 1`.
    pub const fn r63_m1(self) -> u32 {
        let out_m = if self.out_is_16() { 1u32 } else { 0u32 };
        let in_m = if self.in_is_16() { 1u32 } else { 0u32 };
        (out_m << 16) | in_m
    }

    /// `regs[9]` activation config for `M = 1` single-pass (`k_tiles == 1`) vs 2-pass (`k_tiles > 1`).
    pub const fn reg9_m1(self, k_tiles: u32) -> u32 {
        if !self.in_is_16() {
            0
        } else if k_tiles <= 1 {
            0x0000_0080
        } else {
            0x0001_0080
        }
    }

    /// Which shift offset parameter governs this mode (`none`, `d_out`, `d_in`, `d_both`).
    pub const fn shift_axis(self) -> &'static str {
        match self {
            Self::A8O8 => "none",
            Self::A8O16 => "d_out",
            Self::A16O8 => "d_in",
            Self::A16O16 => "d_both",
        }
    }
}

/// Generated carrier variant for one `(probe_name, shift_delta)` combination.
#[derive(Debug, Clone)]
pub struct A16CarrierArtifact {
    pub file_name: String,
    pub shift_delta: i8,
    pub b496_base: u8,
    pub n40: N40File,
    pub n40_bytes: Vec<u8>,
    pub ff40_bytes: Vec<u8>,
}

/// One logical A16 probe family with all prebuilt shift variants and raw/logical vectors.
#[derive(Debug, Clone)]
pub struct A16ProbeFamily {
    pub id: String,
    pub group: u8,
    pub description: String,
    pub mode: Option<ActWidthMode>,
    pub weight_bits: u8,
    pub k_dim: usize,
    pub n_dim: usize,
    pub diagnostic: bool,
    pub iters: usize,
    pub in_bytes: usize,
    pub out_bytes: usize,
    pub carriers: Vec<A16CarrierArtifact>,
    /// Fixed raw input bytes (used by `00_w8`, `00_w4`, `01_dma128`, `02_o16_ramp`, `03..05`, A8 timing).
    pub raw_input: Option<Vec<u8>>,
    /// Fixed exact raw output bytes (used by `00_w8`, `00_w4`, `01_dma128`, A8 timing).
    pub raw_expected: Option<Vec<u8>>,
    /// Logical `i32` input values (encoded at runtime using the winning A16 input layout).
    pub logical_input: Option<Vec<i32>>,
    /// Logical `i32` expected output values under standard wide-accumulator integer model.
    pub logical_expected: Option<Vec<i32>>,
}

/// Manifest entry serialized into `a16_manifest.json` for `npu40-a16-runner`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A16CarrierManifest {
    pub file_name: String,
    pub shift_delta: i8,
    pub b496_base: u8,
    pub n40_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A16FamilyManifest {
    pub id: String,
    pub group: u8,
    pub description: String,
    pub mode: Option<ActWidthMode>,
    pub shift_axis: String,
    pub weight_bits: u8,
    pub k_dim: usize,
    pub n_dim: usize,
    pub diagnostic: bool,
    pub iters: usize,
    pub in_bytes: usize,
    pub out_bytes: usize,
    pub carriers: Vec<A16CarrierManifest>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_input_file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_expected_file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logical_input: Option<Vec<i32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logical_expected: Option<Vec<i32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct A16SuiteManifest {
    pub version: u32,
    pub compiler_rev: String,
    pub total_carriers: usize,
    pub total_n40_bytes: usize,
    pub families: Vec<A16FamilyManifest>,
}

/// Per-OC-tile `0xFF44` parameter specification (all 64 channels of one tile).
#[derive(Debug, Clone)]
pub struct TileParamSpec {
    pub bias: [i32; 64],
    pub pm: [u16; 64],
    pub nm: [u16; 64],
    pub nibs: [u8; 64],
    /// Base `b496` at `shift_delta = 0`. For a variant `d`, written as `(b496_d0 as i32 + d) as u8`.
    pub b496_d0: u8,
}

impl TileParamSpec {
    pub fn uniform(b496_d0: u8) -> Self {
        Self {
            bias: [0; 64],
            pm: [32_768; 64],
            nm: [32_768; 64],
            nibs: [0; 64],
            b496_d0,
        }
    }

    pub fn encode(&self, shift_delta: i8) -> Vec<u8> {
        let shifted = i32::from(self.b496_d0) + i32::from(shift_delta);
        assert!(
            (0..=127).contains(&shifted),
            "b496 out of range: {} + {} = {}",
            self.b496_d0,
            shift_delta,
            shifted
        );
        encode_post_mac_params_direct(&self.bias, &self.pm, &self.nm, &self.nibs, shifted as u8)
    }
}

/// Round-half-away-from-zero matching `cpu_ref_gemm_i8` in `probes.rs`.
fn round_half_away(num: i128, den: i128) -> i64 {
    assert!(den > 0);
    if num >= 0 {
        ((num + den / 2) / den) as i64
    } else {
        -((-num + den / 2) / den) as i64
    }
}

fn eval_lane_wide(
    dot: i64,
    bias: i32,
    pm: u16,
    nm: u16,
    nib: u8,
    b496_d0: u8,
    out_is_16: bool,
) -> i32 {
    let z = i128::from(dot) + i128::from(bias);
    let mult = if z >= 0 {
        i128::from(pm)
    } else {
        i128::from(nm)
    };
    let exp = i32::from(b496_d0) + i32::from(nib) - NPU40_POST_MAC_HW_Q7_OFFSET;
    // The hardware shifts right only: a lane exponent below 0 applies no scale.
    let scaled = if exp >= 0 {
        round_half_away(z * mult, 1i128 << exp)
    } else {
        (z * mult) as i64
    };
    if out_is_16 {
        scaled.clamp(-32_768, 32_639) as i32
    } else {
        scaled.clamp(-128, 127) as i32
    }
}

/// Emit the Single-mode `128 B -> 128 B` DMA loopback (`a16_01_dma128`) using the
/// cold 4096 B Param SRAM prologue + engine init + `SRAM_08 ch=0x9/0xe` + `u=0/u=5` body.
fn build_dma128_loopback() -> N40File {
    let mut arena = ProbeArena::new();
    let in_addr = arena.alloc(128, 4096, 1);
    let out_addr = arena.alloc(128, 4096, 2);
    let p_blob = vec![0u8; 4096];
    let p_addr = arena.alloc(4096, 4096, 6);

    let blobs = vec![BinBlob::new(
        BlobKind::Params,
        vec![single_loc(p_addr)],
        p_blob,
    )];

    let mut insts = Vec::new();
    let mut patches = PatchBuilder::default();
    emit_probe_prologue(&mut insts, &mut patches, Some((p_addr, 4096)), true);

    insts.push(Instruction::movi(46, SRAM_ACT_0A));
    insts.push(Instruction::movi(45, 128));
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
    insts.push(Instruction::movi(56, 128));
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

    build_probe_n40(
        "a16_01_dma128",
        [1, 2, 64],
        [1, 2, 64],
        &mut arena,
        in_addr,
        out_addr,
        blobs,
        &insts,
        patches.finish(),
        identity_sim_plan(128),
    )
}

/// Emit a Single-mode N40v7 `M = 1` linear GEMM `.n40` supporting all 4 activation width modes
/// (`A8O8`, `A8O16`, `A16O8`, `A16O16`), W8 (`bits=8`) and W4 (`bits=4`), single-pass (`K=64`)
/// and 2-pass dual-bank (`K >= 128`, `T <= 32`, single parameter chunk).
#[allow(clippy::too_many_arguments)]
fn build_single_mac_n40(
    name: &str,
    mode: ActWidthMode,
    weight_bits: u8,
    k_dim: usize,
    n_dim: usize,
    weights_blob: Vec<u8>,
    params_blob_raw: Vec<u8>,
) -> N40File {
    assert!(k_dim.is_multiple_of(64) && k_dim >= 64);
    assert!(n_dim.is_multiple_of(64) && n_dim >= 64);
    assert!(weight_bits == 8 || weight_bits == 4);

    let t_tiles = (k_dim / 64) as u32;
    let c_tiles = (n_dim / 64) as u32;
    assert!(t_tiles <= 32, "single super-tile limit T <= 32");
    assert!(c_tiles <= 128, "single param chunk limit C <= 128");

    let x_bytes = mode.in_tile_bytes();
    let y_bytes = mode.out_tile_bytes();
    let in_bytes = (t_tiles * x_bytes) as usize;
    let out_bytes = (c_tiles * y_bytes) as usize;
    let d_bytes: u32 = if weight_bits == 4 { 2048 } else { 4096 };
    let w_shift: u32 = if weight_bits == 4 { 11 } else { 10 };
    let w_flag: u32 = if weight_bits == 4 {
        MAC_WEIGHT_W4_FLAG
    } else {
        0
    };
    let oc_w_bytes = t_tiles * d_bytes;
    assert!(
        oc_w_bytes <= 131_072,
        "OC weight block {} exceeds 128 KiB Weight SRAM bank",
        oc_w_bytes
    );
    assert_eq!(weights_blob.len(), (c_tiles * oc_w_bytes) as usize);

    let mut params_blob = params_blob_raw;
    assert_eq!(params_blob.len(), (c_tiles as usize) * 512);
    let p_len = align_up(params_blob.len().max(4096), 4096);
    params_blob.resize(p_len, 0);

    let mut arena = ProbeArena::new();
    let in_addr = arena.alloc(in_bytes, 4096, 1);
    let out_addr = arena.alloc(out_bytes, 4096, 2);
    let p_addr = arena.alloc(p_len, 4096, 6);
    let w_addr = arena.alloc(weights_blob.len(), 4096, 5);

    let blobs = vec![
        BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], params_blob),
        BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], weights_blob),
    ];

    let mut insts = Vec::new();
    let mut patches = PatchBuilder::default();
    emit_probe_prologue(&mut insts, &mut patches, Some((p_addr, p_len)), true);

    let r_a16 = if mode.in_is_16() { 30u8 } else { 0u8 };
    let reg9_val = mode.reg9_m1(t_tiles);
    let r63_val = mode.r63_m1();

    if t_tiles == 1 {
        assert_eq!(c_tiles, 1, "T=1 probe builder supports C=1");
        let act_base = SRAM_ACT_1A;
        let out_base = SRAM_ACT_0A;

        // 1. Load input DDR -> ActSRAM 1A via u=0 (ch=0x9 before ch=0xd)
        insts.push(Instruction::movi(43, act_base));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        insts.push(Instruction::movi(38, x_bytes));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
        insts.push(Instruction::movi(54, act_base));
        insts.push(Instruction::movi(56, x_bytes));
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

        // 2. Hand off input ActSRAM region to u=3 (ch=0xa)
        insts.push(Instruction::sram_region(0xa, 0, 0, 0, 43, 38));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC,
            DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        ));
        insts.push(Instruction::dma_sync(3));

        // 3. Load single tile weight DDR -> Weight SRAM B0 via u=1
        insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
        let w_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi_pair(41, 42, 1, d_bytes as u16));
        insts.push(Instruction::movi(43, SRAM_WEIGHT_B0));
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

        // 4. Release input ActSRAM to MAC via u=3
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
            DEP_SYNC_ACT_MAC,
        ));
        insts.push(Instruction::dma_sync(3));

        // 5. Declare output ActSRAM region (ch=0xd, slot=0)
        insts.push(Instruction::movi(36, out_base));
        insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
        insts.push(Instruction::movi(39, u32::from(DEP_DMA_STORE)));
        insts.push(Instruction::movi(29, y_bytes));
        insts.push(Instruction::sram_region(0xd, 0, 37, 0, 36, 29));

        // 6. Special registers + scoreboard DEPs + MAC_EXEC
        insts.push(Instruction::movi(51, 1));
        insts.push(Instruction::movi(48, act_base));
        insts.push(Instruction::movi(52, x_bytes));
        insts.push(Instruction::movi(50, 1));
        insts.push(Instruction::movi(49, out_base));
        insts.push(Instruction::movi(53, y_bytes));
        insts.push(Instruction::movi(58, act_base));
        insts.push(Instruction::movi(59, out_base));
        insts.push(Instruction::movi(60, 64));
        insts.push(Instruction::movi(61, 64));
        insts.push(Instruction::movi(63, r63_val));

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
        insts.push(Instruction::movi(5, 0));
        insts.push(Instruction::dep_first(
            0x3,
            DEP_CH3_COMMIT_FLAG,
            DEP_MAC_OUT,
            DEP_SRAM_REGION | DEP_SYNC_ACT_MAC | DEP_MAC_OUT,
        ));
        insts.push(Instruction::dep_last(
            0x3,
            DEP_CH3_COMMIT_FLAG,
            DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
            DEP_MAC_OUT,
        ));

        insts.push(Instruction::movi(31, mode.reg0_width_bits()));
        insts.push(Instruction::movi(24, k_dim as u32));
        insts.push(Instruction::movi(26, w_flag));
        if mode.in_is_16() {
            insts.push(Instruction::movi(30, reg9_val));
        }
        insts.push(Instruction::mac_exec_10(
            [31, 1, 1, 0, 0, 24, 26, 0, 0, r_a16],
            0x00,
        ));

        // 7. u=4 -> Store ActSRAM 0A -> DDR output via u=5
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
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 39, 0, 36, 29));
        insts.push(Instruction::movi(54, out_base));
        insts.push(Instruction::movi(56, y_bytes));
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
    } else {
        // 2-pass dual-bank split-K (T >= 2, even tiles in Bank A, odd tiles in Bank B).
        let e_tiles = t_tiles.div_ceil(2);
        let o_tiles = t_tiles - e_tiles;
        assert!(o_tiles >= 1);

        let (bank_a, bank_b) = if mode.in_is_16() {
            (SRAM_ACT_2A, SRAM_ACT_2B)
        } else {
            (SRAM_ACT_1A, SRAM_ACT_1B)
        };

        // 1. Gather input tiles into Bank A (slot=r0=0) and Bank B (slot=r1=1) via 2D u=0 DMA
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        insts.push(Instruction::movi(27, 2 * x_bytes)); // DDR source stride = 2 * X
        insts.push(Instruction::movi(29, x_bytes)); // chunk len & SRAM dst stride = X

        for (p, (sram_bank, q_tiles)) in [(bank_a, e_tiles), (bank_b, o_tiles)]
            .into_iter()
            .enumerate()
        {
            let p_u32 = p as u32;
            let slot_reg = p as u8; // r0 = 0, r1 = 1
            let bank_bytes = q_tiles * x_bytes;
            insts.push(Instruction::movi(43, sram_bank));
            insts.push(Instruction::movi(38, bank_bytes));
            insts.push(Instruction::movi(23, q_tiles));
            let in_movi = insts.len();
            insts.push(Instruction::movi(
                46,
                (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + p_u32 * x_bytes,
            ));
            insts.push(Instruction::sram_region(0x9, slot_reg, 35, 0, 43, 38));
            insts.push(Instruction::movi(54, sram_bank));
            insts.push(Instruction::movi(56, bank_bytes));
            insts.push(Instruction::movi(62, p_u32));
            insts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
                DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
            ));
            let in_dma = insts.len();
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

        // Loop-invariant registers
        insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
        insts.push(Instruction::movi(39, u32::from(DEP_DMA_STORE)));
        insts.push(Instruction::movi(29, y_bytes));
        insts.push(Instruction::movi(24, k_dim as u32));
        insts.push(Instruction::movi(28, t_tiles - 1));
        if mode.in_is_16() {
            insts.push(Instruction::movi(30, reg9_val));
        }

        // 2. Unrolled OC-tile loop (B1 for even t, B0 for odd t; J = 0A/0B ping-pong)
        for t in 0..c_tiles {
            let is_first = t == 0;
            let is_last = t + 1 == c_tiles;
            let out_base = if t % 2 == 0 { SRAM_ACT_0A } else { SRAM_ACT_0B };
            let (w_bank_dst, w_bank_off) = if t % 2 == 0 {
                (SRAM_WEIGHT_B1, 0x0002_0000u32)
            } else {
                (SRAM_WEIGHT_B0, 0x0000_0000u32)
            };

            let r0_val = mode.reg0_width_bits() | (8 * t);
            insts.push(Instruction::movi(5, t));
            insts.push(Instruction::movi(36, out_base));
            insts.push(Instruction::movi(31, r0_val));
            insts.push(Instruction::sram_region(0xd, 5, 37, 0, 36, 29));

            // Load OC-tile weights via u=1 (lines=T, chunk=D <= 4096)
            insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
            let w_movi = insts.len();
            insts.push(Instruction::movi(
                46,
                (w_addr - NPU40_DRAM_BASE_ADDR) as u32 + t * oc_w_bytes,
            ));
            insts.push(Instruction::movi_pair(
                41,
                42,
                t_tiles as u16,
                d_bytes as u16,
            ));
            insts.push(Instruction::movi(43, w_bank_dst));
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

            // --- Pass A (Bank A, even tiles) ---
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
            insts.push(Instruction::movi(51, u32::from(is_last)));
            insts.push(Instruction::movi(48, bank_a));
            insts.push(Instruction::movi(52, e_tiles * x_bytes));
            insts.push(Instruction::movi(50, 0));
            insts.push(Instruction::movi(49, out_base));
            insts.push(Instruction::movi(53, y_bytes));
            insts.push(Instruction::movi(58, bank_a));
            insts.push(Instruction::movi(59, out_base));
            insts.push(Instruction::movi(60, 64));
            insts.push(Instruction::movi(61, 64));
            insts.push(Instruction::movi(63, r63_val));

            let ch9_wait_a = if is_first {
                DEP_SYNC_ACT_MAC | DEP_MAC_ENG
            } else {
                DEP_MAC_ENG
            };
            let ch3_wait_a = if is_first {
                DEP_SRAM_REGION | DEP_SYNC_ACT_MAC | DEP_MAC_OUT
            } else {
                DEP_SRAM_REGION | DEP_MAC_OUT
            };
            insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait_a));
            insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
            insts.push(Instruction::dep_first(
                0x5,
                0,
                DEP_MAC_ENG,
                DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
            ));
            insts.push(Instruction::dep_last(0x5, 0, DEP_MAC_ENG, DEP_MAC_ENG));
            insts.push(Instruction::dep_first(0x3, 0, DEP_MAC_OUT, ch3_wait_a));
            insts.push(Instruction::dep_last(0x3, 0, DEP_MAC_OUT, DEP_MAC_OUT));

            let v2_a = if mode.in_is_16() {
                2 * e_tiles - 1
            } else {
                e_tiles
            };
            let v6_a = (w_bank_off << w_shift) | w_flag;
            insts.push(Instruction::movi(21, v2_a));
            insts.push(Instruction::movi(25, (e_tiles - 1) << 16));
            insts.push(Instruction::movi(26, v6_a));
            insts.push(Instruction::mac_exec_10(
                [31, 1, 21, 0, 5, 24, 26, 0, 25, r_a16],
                0x00,
            ));

            // --- Pass B (Bank B, odd tiles; commits output!) ---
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
            insts.push(Instruction::movi(51, u32::from(is_last)));
            insts.push(Instruction::movi(48, bank_b));
            insts.push(Instruction::movi(52, o_tiles * x_bytes));
            insts.push(Instruction::movi(50, 1));
            insts.push(Instruction::movi(49, out_base));
            insts.push(Instruction::movi(53, y_bytes));
            insts.push(Instruction::movi(58, bank_b));
            insts.push(Instruction::movi(59, out_base));
            insts.push(Instruction::movi(60, 64));
            insts.push(Instruction::movi(61, 64));
            insts.push(Instruction::movi(63, r63_val));

            let ch9_wait_b = if is_first {
                DEP_SYNC_ACT_MAC | DEP_MAC_ENG
            } else {
                DEP_MAC_ENG
            };
            let ch3_wait_b = if is_first {
                DEP_SYNC_ACT_MAC | DEP_MAC_OUT
            } else {
                DEP_MAC_OUT
            };
            insts.push(Instruction::dep_first(0x9, 0, DEP_MAC_ENG, ch9_wait_b));
            insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
            insts.push(Instruction::dep_first(0x5, 0, DEP_MAC_ENG, DEP_MAC_ENG));
            insts.push(Instruction::dep_last(
                0x5,
                0,
                DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
                DEP_MAC_ENG,
            ));
            insts.push(Instruction::dep_first(
                0x3,
                DEP_CH3_COMMIT_FLAG,
                DEP_MAC_OUT,
                ch3_wait_b,
            ));
            insts.push(Instruction::dep_last(
                0x3,
                DEP_CH3_COMMIT_FLAG,
                DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
                DEP_MAC_OUT,
            ));

            let v2_b = if mode.in_is_16() {
                2 * o_tiles - 1
            } else {
                o_tiles
            };
            let v6_b = ((w_bank_off + e_tiles * d_bytes) << w_shift) | w_flag;
            insts.push(Instruction::movi(21, v2_b));
            insts.push(Instruction::movi(25, (o_tiles - 1) << 16));
            insts.push(Instruction::movi(26, v6_b));
            insts.push(Instruction::mac_exec_10(
                [31, 1, 21, 28, 5, 24, 26, 0, 25, r_a16],
                0x00,
            ));

            // u=4 -> Store OC tile -> DDR output via u=5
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
                (out_addr - NPU40_DRAM_BASE_ADDR) as u32 + t * y_bytes,
            ));
            insts.push(Instruction::sram_region(0xe, 5, 39, 0, 36, 29));
            insts.push(Instruction::movi(54, out_base));
            insts.push(Instruction::movi(56, y_bytes));
            insts.push(Instruction::movi(62, t));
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

    emit_probe_epilogue(&mut insts);

    let in_hwc = [1u32, (in_bytes / 64) as u32, 64];
    let out_hwc = [1u32, (out_bytes / 64) as u32, 64];
    build_probe_n40(
        name,
        in_hwc,
        out_hwc,
        &mut arena,
        in_addr,
        out_addr,
        blobs,
        &insts,
        patches.finish(),
        identity_sim_plan(out_bytes),
    )
}

fn extract_ff40_bytes(n40: &N40File) -> Vec<u8> {
    n40.bundles[0]
        .blobs
        .iter()
        .find(|b| b.kind == BlobKind::Instructions)
        .map(|b| b.data.clone())
        .unwrap_or_default()
}

/// Static safety validator enforcing the A16 Single-mode contract rule on a serialized `.n40`.
pub fn validate_a16_probe_n40(
    n40: &N40File,
    expected_mode: Option<ActWidthMode>,
    weight_bits: u8,
    k_dim: usize,
    n_dim: usize,
) -> std::result::Result<(), String> {
    let report = validate_container(n40);
    let errs: Vec<_> = report.errors().collect();
    let warns: Vec<_> = report.warnings().collect();
    if !errs.is_empty() || !warns.is_empty() {
        return Err(format!(
            "validate_container failed: errors={errs:?}, warnings={warns:?}"
        ));
    }

    validate_a16_layout(n40, expected_mode, weight_bits, k_dim, n_dim)
}

/// Export check for one carrier of [`generate_a16_probe_suite`]. `Ok(None)` exports it.
/// `Ok(Some(reason))` withholds a carrier whose only findings are rule 5b
/// replay-geometry errors. Any other finding or layout fault is `Err`.
pub fn a16_probe_export_check(
    n40: &N40File,
    expected_mode: Option<ActWidthMode>,
    weight_bits: u8,
    k_dim: usize,
    n_dim: usize,
) -> std::result::Result<Option<String>, String> {
    let report = validate_container(n40);
    let errs: Vec<_> = report.errors().collect();
    let warns: Vec<_> = report.warnings().collect();
    if !warns.is_empty()
        || errs
            .iter()
            .any(|e| !e.message.contains("rule 5b replay geometry"))
    {
        return Err(format!(
            "validate_container failed: errors={errs:?}, warnings={warns:?}"
        ));
    }
    validate_a16_layout(n40, expected_mode, weight_bits, k_dim, n_dim)?;
    Ok(errs
        .first()
        .map(|e| format!("{}: {}", e.location, e.message)))
}

// Check carrier layout during construction. The public validator also checks dispatch safety.
fn validate_a16_layout(
    n40: &N40File,
    expected_mode: Option<ActWidthMode>,
    weight_bits: u8,
    k_dim: usize,
    n_dim: usize,
) -> std::result::Result<(), String> {
    // 1. Container serialization roundtrip
    let raw = n40.to_bytes();
    let reparsed = N40File::parse(&raw).map_err(|e| format!("reparse failed: {e}"))?;
    if reparsed.to_bytes() != raw {
        return Err("N40File::parse -> to_bytes roundtrip mismatch".to_string());
    }
    let ff40 = extract_ff40_bytes(&reparsed);
    if ff40.is_empty() || !ff40.len().is_multiple_of(8) {
        return Err("missing or misaligned 0xFF40 blob".to_string());
    }
    if align_up(ff40.len(), 4096) >= 0x1_ffc0 {
        return Err(format!("0xFF40 {} B exceeds IMEM ceiling", ff40.len()));
    }
    let insts = decode_stream(&ff40).map_err(|e| format!("decode_stream: {e}"))?;

    // 2. Cold and warm scoreboard simulation must both reach HALT cleanly
    verify_probe_scoreboard(&insts, 8, false, false)
        .map_err(|e| format!("cold scoreboard failed: {e}"))?;
    verify_probe_scoreboard(&insts, 0, true, false)
        .map_err(|e| format!("warm scoreboard failed: {e}"))?;

    // 3. Locate post-init body start (immediately after CTRL_77 r45=0, CTRL_77 r44=1, MOVI r5, 0)
    let mut body_start = None;
    for i in 0..insts.len().saturating_sub(2) {
        if insts[i] == Instruction::ctrl_77(45, 0)
            && insts[i + 1] == Instruction::ctrl_77(44, 1)
            && insts[i + 2] == Instruction::movi(5, 0)
        {
            body_start = Some(i + 3);
            break;
        }
    }
    let body_start = body_start
        .ok_or_else(|| "missing post-init CTRL_77(45,0)/CTRL_77(44,1)/MOVI(5,0)".to_string())?;

    // 4. Path-aware body register + DMA + SRAM_08 + MAC_EXEC verifier
    let mut regs: [Option<u32>; 64] = [None; 64];
    regs[0] = Some(0);
    regs[1] = Some(1);
    regs[5] = Some(0);

    let mut mac_count = 0usize;
    let mut commits = 0usize;
    let mut ch9_seen = 0usize;
    let mut cha_seen = 0usize;
    let mut chd_seen = 0usize;
    let mut che_seen = 0usize;
    let mut in_dma_bytes = 0u64;
    let mut w_dma_bytes = 0u64;
    let mut out_dma_bytes = 0u64;
    let mut last_ch3_fl = 0u32;

    let t_tiles = (k_dim / 64) as u32;
    let c_tiles = (n_dim / 64) as u32;
    let e_tiles = t_tiles.div_ceil(2);
    let o_tiles = t_tiles - e_tiles;
    let d_bytes: u32 = if weight_bits == 4 { 2048 } else { 4096 };
    let w_shift: u32 = if weight_bits == 4 { 11 } else { 10 };
    let w_flag: u32 = if weight_bits == 4 {
        MAC_WEIGHT_W4_FLAG
    } else {
        0
    };

    let param_bytes = reparsed.bundles[0]
        .blobs
        .iter()
        .find(|b| b.kind == BlobKind::Params)
        .map(|b| b.data.len())
        .unwrap_or(0);

    let mut idx = body_start;
    while idx < insts.len() {
        let w = insts[idx];
        let op = w.major_opcode();
        // Stop at done epilogue (u=5 drain + u=1 doorbell 0x0081_ffc0)
        if op == 0x20 && w.lo == 0x0081_ffc0 {
            break;
        }
        if op == 0x7c || op == 0x6c {
            break;
        }
        match op {
            0x20 => {
                let rd = (w.hi & 0x3f) as usize;
                if rd >= 2 {
                    regs[rd] = Some(w.lo);
                }
            }
            0x24 => {
                let r_hi = ((w.hi >> 6) & 0x3f) as usize;
                let r_lo = (w.hi & 0x3f) as usize;
                if r_hi >= 2 {
                    regs[r_hi] = Some(w.lo >> 16);
                }
                if r_lo >= 2 {
                    regs[r_lo] = Some(w.lo & 0xffff);
                }
            }
            0x04..=0x06 => {
                let ch = ((w.hi >> 20) & 0xf) as u8;
                let fl = w.hi & 0x000f_ffff;
                if ch != 3 && fl != 0 {
                    return Err(format!("non-zero DEP flags 0x{fl:x} on ch={ch} at w{idx}"));
                }
                if ch == 3 {
                    last_ch3_fl = fl;
                }
            }
            0x08 => {
                if (w.lo & 0x003f_ffff) != 0x0801 {
                    return Err(format!("invalid SRAM_08 tail at w{idx}"));
                }
                let ch = ((w.hi >> 20) & 0xf) as u8;
                let r_slot = ((w.hi >> 14) & 0x3f) as usize;
                let r_um = ((w.hi >> 8) & 0x3f) as usize;
                let r_z = ((w.hi >> 2) & 0x3f) as usize;
                let r_addr = ((((w.hi & 3) << 4) | ((w.lo >> 28) & 0xf)) & 0x3f) as usize;
                let r_len = ((w.lo >> 22) & 0x3f) as usize;
                if r_z != 0 {
                    return Err(format!("SRAM_08 non-zero z_reg r{r_z} at w{idx}"));
                }
                let _slot = regs[r_slot]
                    .ok_or_else(|| format!("SRAM_08 unknown slot r{r_slot} at w{idx}"))?;
                let _um =
                    regs[r_um].ok_or_else(|| format!("SRAM_08 unknown um r{r_um} at w{idx}"))?;
                let _addr = regs[r_addr]
                    .ok_or_else(|| format!("SRAM_08 unknown addr r{r_addr} at w{idx}"))?;
                let len =
                    regs[r_len].ok_or_else(|| format!("SRAM_08 unknown len r{r_len} at w{idx}"))?;
                if len == 0 {
                    return Err(format!("SRAM_08 zero length at w{idx}"));
                }
                match ch {
                    0x9 => {
                        if chd_seen > 0 {
                            return Err(format!("SRAM_08 ch=0x9 after ch=0xd at w{idx}"));
                        }
                        ch9_seen += 1;
                    }
                    0xa => cha_seen += 1,
                    0xd => chd_seen += 1,
                    0xe => che_seen += 1,
                    _ => return Err(format!("unexpected SRAM_08 ch=0x{ch:x} at w{idx}")),
                }
            }
            0x0c => {
                let is_sync = (w.hi & 0x001f_ffff) == 0 && w.lo == 0x0001_0000;
                if !is_sync {
                    let u = ((w.hi >> 21) & 7) as u8;
                    let r_src = ((w.hi >> 15) & 0x3f) as usize;
                    let r_sstr = ((w.hi >> 9) & 0x3f) as usize;
                    let r_len = ((w.hi >> 3) & 0x3f) as usize;
                    let r_lines = ((((w.hi & 7) << 3) | ((w.lo >> 29) & 7)) & 0x3f) as usize;
                    let r_dst = ((w.lo >> 23) & 0x3f) as usize;
                    let r_dstr = ((w.lo >> 17) & 0x3f) as usize;
                    let _src =
                        regs[r_src].ok_or_else(|| format!("DMA unknown src r{r_src} at w{idx}"))?;
                    let sstr = regs[r_sstr]
                        .ok_or_else(|| format!("DMA unknown sstr r{r_sstr} at w{idx}"))?;
                    let len =
                        regs[r_len].ok_or_else(|| format!("DMA unknown len r{r_len} at w{idx}"))?;
                    let lines = regs[r_lines]
                        .ok_or_else(|| format!("DMA unknown lines r{r_lines} at w{idx}"))?;
                    let _dst =
                        regs[r_dst].ok_or_else(|| format!("DMA unknown dst r{r_dst} at w{idx}"))?;
                    let dstr = regs[r_dstr]
                        .ok_or_else(|| format!("DMA unknown dstr r{r_dstr} at w{idx}"))?;
                    if len == 0 || lines == 0 {
                        return Err(format!("DMA zero len/lines at w{idx}"));
                    }
                    if len > 4096 {
                        return Err(format!("DMA line length {len} > 4096 at w{idx}"));
                    }
                    let total = u64::from(len) * u64::from(lines);
                    match u {
                        0 => {
                            if let Some(m) = expected_mode
                                && t_tiles > 1
                            {
                                let expect_sstr = 2 * m.in_tile_bytes();
                                if sstr != expect_sstr
                                    || len != m.in_tile_bytes()
                                    || dstr != m.in_tile_bytes()
                                {
                                    return Err(format!(
                                        "split u=0 gather mismatch at w{idx}: sstr={sstr} len={len} dstr={dstr} (expect {expect_sstr}/{}/{})",
                                        m.in_tile_bytes(),
                                        m.in_tile_bytes()
                                    ));
                                }
                            }
                            in_dma_bytes += total;
                        }
                        1 => w_dma_bytes += total,
                        5 => out_dma_bytes += total,
                        _ => return Err(format!("unexpected body DMA unit u={u} at w{idx}")),
                    }
                }
            }
            0x10..=0x13 => {
                let mode = expected_mode
                    .ok_or_else(|| format!("unexpected MAC_EXEC at w{idx} in loopback probe"))?;
                let raw64 = ((u64::from(w.hi)) << 32) | u64::from(w.lo);
                let flags = (raw64 & 0xff) as u8;
                if flags != 0 {
                    return Err(format!(
                        "body MAC_EXEC non-zero flags 0x{flags:02x} at w{idx}"
                    ));
                }
                let mut v = [0u32; 10];
                for (slot, val) in v.iter_mut().enumerate() {
                    let ridx = ((raw64 >> (53 - slot * 5)) & 0x1f) as usize;
                    *val = regs[ridx].ok_or_else(|| {
                        format!("MAC_EXEC slot {slot} uses unknown r{ridx} at w{idx}")
                    })?;
                }
                let r48 = regs[48].ok_or("unknown r48")?;
                let r49 = regs[49].ok_or("unknown r49")?;
                let r50 = regs[50].ok_or("unknown r50")?;
                let r51 = regs[51].ok_or("unknown r51")?;
                let r52 = regs[52].ok_or("unknown r52")?;
                let r53 = regs[53].ok_or("unknown r53")?;
                let r58 = regs[58].ok_or("unknown r58")?;
                let r59 = regs[59].ok_or("unknown r59")?;
                let r60 = regs[60].ok_or("unknown r60")?;
                let r61 = regs[61].ok_or("unknown r61")?;
                let r63 = regs[63].ok_or("unknown r63")?;
                let r5 = regs[5].ok_or("unknown r5")?;

                // Reject p2_03h-class mismatches unconditionally
                if r63 != mode.r63_m1() {
                    return Err(format!(
                        "MAC w{idx}: r63=0x{r63:08x} != expected 0x{:08x}",
                        mode.r63_m1()
                    ));
                }
                if (v[0] & 0xf000) != mode.reg0_width_bits() {
                    return Err(format!(
                        "MAC w{idx}: v[0] width bits 0x{:04x} != expected 0x{:04x}",
                        v[0] & 0xf000,
                        mode.reg0_width_bits()
                    ));
                }
                let param_line = (v[0] & 0x0fff) as usize;
                if param_line * 64 + 512 > param_bytes {
                    return Err(format!(
                        "MAC w{idx}: param line {param_line} exceeds loaded param bytes {param_bytes}"
                    ));
                }
                if v[1] != 1 || v[5] != k_dim as u32 || v[7] != 0 {
                    return Err(format!(
                        "MAC w{idx}: bad v[1]={} v[5]={} v[7]={}",
                        v[1], v[5], v[7]
                    ));
                }
                if v[9] != mode.reg9_m1(t_tiles) {
                    return Err(format!(
                        "MAC w{idx}: v[9]=0x{:08x} != expected 0x{:08x}",
                        v[9],
                        mode.reg9_m1(t_tiles)
                    ));
                }
                if r60 != 64 || r61 != 64 {
                    return Err(format!("MAC w{idx}: r60={r60}, r61={r61} (must be 64, 64)"));
                }
                if r48 != r58 || r49 != r59 {
                    return Err(format!("MAC w{idx}: r48/r58 or r49/r59 mismatch"));
                }
                if r53 != mode.out_tile_bytes() {
                    return Err(format!(
                        "MAC w{idx}: r53={r53} != expected {}",
                        mode.out_tile_bytes()
                    ));
                }

                let (t_exp, p_exp, q_exp, final_pass) = if t_tiles == 1 {
                    (mac_count as u32, 0u32, 1u32, true)
                } else {
                    let t = (mac_count / 2) as u32;
                    let p = (mac_count % 2) as u32;
                    let q = if p == 0 { e_tiles } else { o_tiles };
                    (t, p, q, p == 1)
                };

                if r5 != t_exp || v[4] != t_exp {
                    return Err(format!("MAC w{idx}: r5={r5} v[4]={} != t={t_exp}", v[4]));
                }
                if param_line != (8 * t_exp) as usize {
                    return Err(format!(
                        "MAC w{idx}: param_line={param_line} != {}",
                        8 * t_exp
                    ));
                }
                let expect_v2 = if t_tiles == 1 {
                    1
                } else if mode.in_is_16() {
                    2 * q_exp - 1
                } else {
                    q_exp
                };
                let expect_v3 = if p_exp == 0 { 0 } else { t_tiles - 1 };
                let expect_v8 = (q_exp - 1) << 16;
                let expect_r52 = q_exp * mode.in_tile_bytes();
                let expect_r50 = u32::from(final_pass);
                let expect_r51 = u32::from(t_exp + 1 == c_tiles);
                let w_bank_off = if t_tiles == 1 {
                    0u32
                } else if t_exp % 2 == 0 {
                    0x0002_0000u32
                } else {
                    0u32
                };
                let expect_v6 = ((w_bank_off + p_exp * e_tiles * d_bytes) << w_shift) | w_flag;
                let expect_ch3_fl = if final_pass { DEP_CH3_COMMIT_FLAG } else { 0 };

                if v[2] != expect_v2
                    || v[3] != expect_v3
                    || v[8] != expect_v8
                    || v[6] != expect_v6
                    || r52 != expect_r52
                    || r50 != expect_r50
                    || r51 != expect_r51
                    || last_ch3_fl != expect_ch3_fl
                {
                    return Err(format!(
                        "MAC w{idx} (t={t_exp}, p={p_exp}): mismatch v2={}/{expect_v2} v3={}/{expect_v3} v8=0x{:x}/0x{expect_v8:x} v6=0x{:x}/0x{expect_v6:x} r52={r52}/{expect_r52} r50={r50}/{expect_r50} r51={r51}/{expect_r51} ch3fl=0x{last_ch3_fl:x}/0x{expect_ch3_fl:x}",
                        v[2], v[3], v[8], v[6]
                    ));
                }
                if final_pass {
                    commits += 1;
                }
                mac_count += 1;
            }
            0x68 | 0x6a | 0x6b => {
                return Err(format!(
                    "unexpected body branch opcode 0x{op:02x} at w{idx}"
                ));
            }
            _ => {
                return Err(format!("unexpected body opcode 0x{op:02x} at w{idx}"));
            }
        }
        idx += 1;
    }

    if let Some(mode) = expected_mode {
        let expect_macs = if t_tiles == 1 {
            c_tiles as usize
        } else {
            (2 * c_tiles) as usize
        };
        if mac_count != expect_macs || commits != c_tiles as usize {
            return Err(format!(
                "MAC count={mac_count} (expect {expect_macs}), commits={commits} (expect {c_tiles})"
            ));
        }
        let expect_banks = if t_tiles == 1 { 1 } else { 2 };
        if ch9_seen != expect_banks
            || cha_seen != expect_banks
            || chd_seen != c_tiles as usize
            || che_seen != c_tiles as usize
        {
            return Err(format!(
                "SRAM_08 counts mismatch: 9={ch9_seen} a={cha_seen} d={chd_seen} e={che_seen}"
            ));
        }
        let exp_in = u64::from(t_tiles) * u64::from(mode.in_tile_bytes());
        let exp_w = u64::from(c_tiles) * u64::from(t_tiles) * u64::from(d_bytes);
        let exp_out = u64::from(c_tiles) * u64::from(mode.out_tile_bytes());
        if in_dma_bytes != exp_in || w_dma_bytes != exp_w || out_dma_bytes != exp_out {
            return Err(format!(
                "DMA byte totals mismatch: in={in_dma_bytes}/{exp_in} w={w_dma_bytes}/{exp_w} out={out_dma_bytes}/{exp_out}"
            ));
        }
    } else {
        if mac_count != 0 || ch9_seen != 1 || cha_seen != 0 || chd_seen != 0 || che_seen != 1 {
            return Err(format!(
                "loopback counts mismatch: mac={mac_count} 9={ch9_seen} a={cha_seen} d={chd_seen} e={che_seen}"
            ));
        }
        if in_dma_bytes != 128 || out_dma_bytes != 128 || w_dma_bytes != 0 {
            return Err(format!(
                "loopback DMA bytes mismatch: in={in_dma_bytes} w={w_dma_bytes} out={out_dma_bytes}"
            ));
        }
    }

    Ok(())
}

fn pack_weights_for_bits(w: &[i8], n_dim: usize, k_dim: usize, bits: u8) -> Vec<u8> {
    let interleave = k_dim > 64;
    if bits == 4 {
        pack_weights_npu40_int4_with_interleave(w, n_dim, k_dim, 1, 1, interleave)
    } else {
        pack_weights_npu40_int8(w, n_dim, k_dim, 1, 1, interleave)
    }
}

fn identity_weights_64() -> Vec<i8> {
    let mut w = vec![0i8; 64 * 64];
    for c in 0..64 {
        w[c * 64 + c] = 1;
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn build_variants(
    id: &str,
    mode: ActWidthMode,
    weight_bits: u8,
    k_dim: usize,
    n_dim: usize,
    weights_blob: &[u8],
    tile_params: &[TileParamSpec],
    deltas: &[i8],
) -> Vec<A16CarrierArtifact> {
    let mut carriers = Vec::with_capacity(deltas.len());
    let mut ref_ff40: Option<Vec<u8>> = None;
    for &d in deltas {
        let b496_base = (i32::from(tile_params[0].b496_d0) + i32::from(d)) as u8;
        let file_name = if deltas.len() == 1 {
            format!("{id}.n40")
        } else {
            format!("{id}_b{b496_base}.n40")
        };
        let mut params_blob = Vec::with_capacity(tile_params.len() * 512);
        for tp in tile_params {
            params_blob.extend_from_slice(&tp.encode(d));
        }
        let n40 = build_single_mac_n40(
            &file_name,
            mode,
            weight_bits,
            k_dim,
            n_dim,
            weights_blob.to_vec(),
            params_blob,
        );
        validate_a16_layout(&n40, Some(mode), weight_bits, k_dim, n_dim)
            .unwrap_or_else(|e| panic!("A16 static validation failed for {file_name}: {e}"));
        let ff40 = extract_ff40_bytes(&n40);
        if let Some(ref first_ff40) = ref_ff40 {
            assert_eq!(
                first_ff40, &ff40,
                "0xFF40 instruction bytes differed across shift variants of {id}"
            );
        } else {
            ref_ff40 = Some(ff40.clone());
        }
        let n40_bytes = n40.to_bytes();
        carriers.push(A16CarrierArtifact {
            file_name,
            shift_delta: d,
            b496_base,
            n40,
            n40_bytes,
            ff40_bytes: ff40,
        });
    }
    carriers
}

/// Build the arithmetic limit weights, inputs, and per-tile params for `K=64` (`a16_10`) or
/// `K=256` (`a16_14`).
fn build_range_fixture(k_dim: usize) -> (Vec<i32>, Vec<i8>, TileParamSpec, Vec<i32>) {
    let t_tiles = k_dim / 64;
    let u_max = 32_639i32;
    let mut x = vec![0i32; k_dim];
    for j in 0..t_tiles {
        let base = j * 64;
        for v in &mut x[base..base + 6] {
            *v = -32_768;
        }
        x[base + 6] = u_max;
        x[base + 7] = 1;
        x[base + 8] = 4096;
        for i in 9..64 {
            x[base + i] = (((i as i64 - 9) * (i64::from(u_max) + 32_768)) / 54 - 32_768) as i32;
        }
    }

    let mut w = vec![0i8; 64 * k_dim];
    let mut tp = TileParamSpec::uniform(22);

    // OC 0..3: k=0 weights [1, -1, 2, -2], s=0
    for (oc, wt) in [1i8, -1, 2, -2].into_iter().enumerate() {
        w[oc * k_dim] = wt;
    }
    // OC 4..7: k=8 weights [+1, -1, +1, -1], (pm,nm) = (32768, 49152) on 4,5 and reversed on 6,7
    for (idx, wt) in [1i8, -1, 1, -1].into_iter().enumerate() {
        let oc = 4 + idx;
        w[oc * k_dim + 8] = wt;
        if idx < 2 {
            tp.pm[oc] = 32_768;
            tp.nm[oc] = 49_152;
        } else {
            tp.pm[oc] = 49_152;
            tp.nm[oc] = 32_768;
        }
    }
    // OC 8,9: k=8 weights [+1, -1], bias [-8192, +8192], (pm,nm)=(32768, 49152)
    w[8 * k_dim + 8] = 1;
    tp.bias[8] = -8192;
    tp.pm[8] = 32_768;
    tp.nm[8] = 49_152;
    w[9 * k_dim + 8] = -1;
    tp.bias[9] = 8192;
    tp.pm[9] = 32_768;
    tp.nm[9] = 49_152;

    // OC 10,11: k=8 weight +1, s=9, 10
    w[10 * k_dim + 8] = 1;
    tp.nibs[10] = 9;
    w[11 * k_dim + 8] = 1;
    tp.nibs[11] = 10;

    // OC 12..15: first n=1..4 inputs at -128, s=10
    for n in 1..=4 {
        let oc = 11 + n;
        for k in 0..n {
            w[oc * k_dim + k] = -128;
        }
        tp.nibs[oc] = 10;
    }
    // OC 16..19: first n=1..4 inputs at +127, s=10
    for n in 1..=4 {
        let oc = 15 + n;
        for k in 0..n {
            w[oc * k_dim + k] = 127;
        }
        tp.nibs[oc] = 10;
    }
    // OC 20,21: cancellation triples (k=0..2 vs k=3..5 for K=64; k=0..2 vs k=64..66 for K=256), s=10
    let grp2 = if k_dim == 64 { 3 } else { 64 };
    for off in 0..3 {
        w[20 * k_dim + off] = -128;
        w[20 * k_dim + grp2 + off] = 127;
        w[21 * k_dim + off] = 127;
        w[21 * k_dim + grp2 + off] = -128;
    }
    tp.nibs[20] = 10;
    tp.nibs[21] = 10;

    // OC 22,23: first 3 inputs of each tile at -96, +96, s=11
    for j in 0..t_tiles {
        for off in 0..3 {
            w[22 * k_dim + j * 64 + off] = -96;
            w[23 * k_dim + j * 64 + off] = 96;
        }
    }
    tp.nibs[22] = 11;
    tp.nibs[23] = 11;

    // OC 24..63: dense signed weights, s=15
    for oc in 24..64 {
        for j in 0..t_tiles {
            for i in 0..64 {
                let k = j * 64 + i;
                let idx = (i + oc + 7 * j) % 64;
                w[oc * k_dim + k] = (((255 * idx) / 63) as i32 - 128) as i8;
            }
        }
        tp.nibs[oc] = 15;
    }

    let mut expected = Vec::with_capacity(64);
    for oc in 0..64 {
        let mut dot = 0i64;
        for k in 0..k_dim {
            dot += i64::from(x[k]) * i64::from(w[oc * k_dim + k]);
        }
        expected.push(eval_lane_wide(
            dot,
            tp.bias[oc],
            tp.pm[oc],
            tp.nm[oc],
            tp.nibs[oc],
            tp.b496_d0,
            true,
        ));
    }
    (x, w, tp, expected)
}

/// Build the dual-bank routing fixture for `K=256`, `N in {64, 128}`.
fn build_split_routing_fixture(
    k_dim: usize,
    n_dim: usize,
    weight_bits: u8,
    out_is_16: bool,
) -> (Vec<i32>, Vec<i8>, Vec<TileParamSpec>, Vec<i32>) {
    let t_tiles = k_dim / 64;
    let c_tiles = n_dim / 64;
    let tags = [1i32, -3, 5, -7];

    let mut x = vec![0i32; k_dim];
    for j in 0..t_tiles {
        for i in 0..64 {
            x[j * 64 + i] = 64 * (tags[j] + (i as i32 % 3) - 1);
        }
    }

    let mut w = vec![0i8; n_dim * k_dim];
    let mut tile_params = Vec::with_capacity(c_tiles);
    let b496_d0 = if out_is_16 { 22 } else { 28 };
    for t in 0..c_tiles {
        let mut tp = TileParamSpec::uniform(b496_d0);
        if out_is_16 {
            tp.bias = [17 * (t as i32); 64];
        }
        for i in 0..64 {
            let o = t * 64 + i;
            if i < 4 {
                if i < t_tiles {
                    w[o * k_dim + 64 * i + 1] = (t + 1) as i8;
                }
            } else if i == 4 {
                let sign = if t % 2 == 0 { 1i8 } else { -1i8 };
                for j in 0..t_tiles {
                    w[o * k_dim + 64 * j + 1] = sign * ((j + 1) as i8);
                }
            } else {
                let k = 64 * ((i + t) % t_tiles) + (5 * i + 1) % 64;
                let mut wt = (((7 * i + t) % 15) as i32 - 7) as i8;
                if i == 5 && weight_bits == 8 {
                    wt = 11;
                }
                w[o * k_dim + k] = wt;
            }
        }
        tile_params.push(tp);
    }

    let mut expected = Vec::with_capacity(n_dim);
    for (t, tp) in tile_params.iter().enumerate() {
        for i in 0..64 {
            let o = t * 64 + i;
            let mut dot = 0i64;
            for k in 0..k_dim {
                dot += i64::from(x[k]) * i64::from(w[o * k_dim + k]);
            }
            expected.push(eval_lane_wide(
                dot, tp.bias[i], tp.pm[i], tp.nm[i], tp.nibs[i], tp.b496_d0, out_is_16,
            ));
        }
    }
    (x, w, tile_params, expected)
}

/// Build the matched timing fixture (`256x256` or `1024x1024`, W8 or W4, gain `1/64`).
/// For `1024x1024` W8, OC tile `t = 15` embeds the `a16_20` 32-bit vs 40-bit discriminator rows.
fn build_timing_fixture(
    k_dim: usize,
    n_dim: usize,
    weight_bits: u8,
    out_is_16: bool,
) -> (Vec<i32>, Vec<i8>, Vec<TileParamSpec>, Vec<i32>) {
    let c_tiles = n_dim / 64;
    let x: Vec<i32> = (0..k_dim)
        .map(|k| ((29 * k + 7) % 55) as i32 - 27)
        .collect();
    let mut w = vec![0i8; n_dim * k_dim];
    let mut tile_params = Vec::with_capacity(c_tiles);
    let embed_range1024 = k_dim == 1024 && n_dim == 1024 && weight_bits == 8;

    for t in 0..c_tiles {
        let is_range_tile = embed_range1024 && t == 15;
        let mut tp = TileParamSpec::uniform(if is_range_tile { 47 } else { 28 });
        for i in 0..64 {
            let o = t * 64 + i;
            if is_range_tile {
                let wt = [-32i8, 32, -96, 96][i % 4];
                for k in 0..k_dim {
                    w[o * k_dim + k] = wt;
                }
                tp.bias[i] = 0;
            } else {
                let mut dot = 0i64;
                for k in 0..k_dim {
                    let wt = if weight_bits == 8 {
                        (((31 * o + 19 * k + 3) % 29) as i32 - 14) as i8
                    } else {
                        (((17 * o + 11 * k + 5) % 15) as i32 - 7) as i8
                    };
                    w[o * k_dim + k] = wt;
                    dot += i64::from(x[k]) * i64::from(wt);
                }
                let tie_bump = i32::from(dot.unsigned_abs() % 64 == 32);
                tp.bias[i] = 64 * (t as i32 - (c_tiles as i32) / 2) + tie_bump;
            }
        }
        tile_params.push(tp);
    }

    let mut expected = Vec::with_capacity(n_dim);
    for (t, tp) in tile_params.iter().enumerate() {
        for i in 0..64 {
            let o = t * 64 + i;
            let mut dot = 0i64;
            for k in 0..k_dim {
                dot += i64::from(x[k]) * i64::from(w[o * k_dim + k]);
            }
            expected.push(eval_lane_wide(
                dot, tp.bias[i], tp.pm[i], tp.nm[i], tp.nibs[i], tp.b496_d0, out_is_16,
            ));
        }
    }
    (x, w, tile_params, expected)
}

/// Generate the historical Phase-2A fixtures for numerical comparison.
/// These include replay geometries outside the rule 5 inventory. Use
/// [`validate_a16_probe_n40`] before exporting a carrier for execution.
pub fn generate_a16_probe_suite() -> Vec<A16ProbeFamily> {
    let mut families = Vec::new();
    let id_w8 = pack_weights_for_bits(&identity_weights_64(), 64, 64, 8);

    // --- Group 0: Controls & 128 B raw DMA loopback ---
    {
        let x: Vec<i8> = (0i32..64).map(|i| (3 * i - 94) as i8).collect();
        let raw_x: Vec<u8> = x.iter().map(|&v| v as u8).collect();
        let tp = vec![TileParamSpec::uniform(22)];
        let carriers = build_variants(
            "a16_00_ctrl_w8",
            ActWidthMode::A8O8,
            8,
            64,
            64,
            &id_w8,
            &tp,
            &[0],
        );
        families.push(A16ProbeFamily {
            id: "a16_00_ctrl_w8".to_string(),
            group: 0,
            description: "Control 64x64 W8 A8->O8 identity ramp".to_string(),
            mode: Some(ActWidthMode::A8O8),
            weight_bits: 8,
            k_dim: 64,
            n_dim: 64,
            diagnostic: false,
            iters: 1,
            in_bytes: 64,
            out_bytes: 64,
            carriers,
            raw_input: Some(raw_x.clone()),
            raw_expected: Some(raw_x),
            logical_input: Some(x.iter().map(|&v| i32::from(v)).collect()),
            logical_expected: Some(x.iter().map(|&v| i32::from(v)).collect()),
        });
    }
    {
        let x: Vec<i8> = (0i32..64).map(|i| ((i % 31) - 15) as i8).collect();
        let mut w = vec![0i8; 64 * 64];
        let mut exp = [0i8; 64];
        for i in 0..64 {
            let wi = ((i as i32 % 15) - 7) as i8;
            w[i * 64 + i] = wi;
            exp[i] = (i32::from(x[i]) * i32::from(wi)) as i8;
        }
        let w_blob = pack_weights_for_bits(&w, 64, 64, 4);
        let tp = vec![TileParamSpec::uniform(22)];
        let carriers = build_variants(
            "a16_00_ctrl_w4",
            ActWidthMode::A8O8,
            4,
            64,
            64,
            &w_blob,
            &tp,
            &[0],
        );
        families.push(A16ProbeFamily {
            id: "a16_00_ctrl_w4".to_string(),
            group: 0,
            description: "Control 64x64 W4 A8->O8 signed diagonal".to_string(),
            mode: Some(ActWidthMode::A8O8),
            weight_bits: 4,
            k_dim: 64,
            n_dim: 64,
            diagnostic: false,
            iters: 1,
            in_bytes: 64,
            out_bytes: 64,
            carriers,
            raw_input: Some(x.iter().map(|&v| v as u8).collect()),
            raw_expected: Some(exp.iter().map(|&v| v as u8).collect()),
            logical_input: Some(x.iter().map(|&v| i32::from(v)).collect()),
            logical_expected: Some(exp.iter().map(|&v| i32::from(v)).collect()),
        });
    }
    {
        let n40 = build_dma128_loopback();
        validate_a16_probe_n40(&n40, None, 0, 64, 64)
            .unwrap_or_else(|e| panic!("a16_01_dma128 validation failed: {e}"));
        let ff40 = extract_ff40_bytes(&n40);
        let n40_bytes = n40.to_bytes();
        let raw: Vec<u8> = (0..128).map(|j| ((73 * j + 0x81) & 0xff) as u8).collect();
        families.push(A16ProbeFamily {
            id: "a16_01_dma128".to_string(),
            group: 0,
            description: "128 B raw DMA u0->ActSRAM 0A->u5 loopback".to_string(),
            mode: None,
            weight_bits: 0,
            k_dim: 64,
            n_dim: 64,
            diagnostic: false,
            iters: 1,
            in_bytes: 128,
            out_bytes: 128,
            carriers: vec![A16CarrierArtifact {
                file_name: "a16_01_dma128.n40".to_string(),
                shift_delta: 0,
                b496_base: 0,
                n40,
                n40_bytes,
                ff40_bytes: ff40,
            }],
            raw_input: Some(raw.clone()),
            raw_expected: Some(raw),
            logical_input: None,
            logical_expected: None,
        });
    }

    // --- Group 1: Single-pass K=64 O16 & A16 layout / shift / signedness / end-to-end ---
    {
        let x: Vec<i8> = (0i32..64).map(|i| (2 * i - 63) as i8).collect();
        let mut tp = TileParamSpec::uniform(14);
        for (i, nib) in tp.nibs.iter_mut().enumerate() {
            let k = i % 32;
            *nib = if k < 8 {
                0
            } else if k < 24 {
                8
            } else {
                15
            };
        }
        let carriers = build_variants(
            "a16_02_o16_ramp",
            ActWidthMode::A8O16,
            8,
            64,
            64,
            &id_w8,
            &[tp],
            &[0],
        );
        families.push(A16ProbeFamily {
            id: "a16_02_o16_ramp".to_string(),
            group: 1,
            description: "64x64 W8 A8->O16 output layout, d_out, int16 vs f16, sign-ext"
                .to_string(),
            mode: Some(ActWidthMode::A8O16),
            weight_bits: 8,
            k_dim: 64,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 64,
            out_bytes: 128,
            carriers,
            raw_input: Some(x.iter().map(|&v| v as u8).collect()),
            raw_expected: None,
            logical_input: Some(x.iter().map(|&v| i32::from(v)).collect()),
            logical_expected: None,
        });
    }
    {
        // 02b: Exact 64-channel O16 carry/rounding/saturation boundary check at b496=30 (unity with d_out=+8).
        // With W=I_64, x=[1; 64], bias[i]=target[i]-1, pm=nm=32768, b496=30 -> V_raw[i] = target[i].
        const O16_EDGE_TARGETS: [i32; 64] = [
            0, 1, -1, 2, -2, 126, 127, 128, 129, -126, -127, -128, -129, 200, -200, 255, -255, 256,
            -256, 257, -257, 383, 384, 385, -383, -384, -385, 511, 512, -512, 1000, -1000, 32_511,
            32_512, 32_513, 32_638, 32_639, 32_640, 32_641, 32_766, 32_767, 32_768, 40_000,
            100_000, 16_383, 16_384, 16_385, 20_000, -32_639, -32_640, -32_641, -32_766, -32_767,
            -32_768, -32_769, -32_895, -32_896, -32_897, -40_000, -100_000, -16_383, -16_384,
            -16_385, -20_000,
        ];
        let x_raw = vec![1u8; 64];
        let mut tp = TileParamSpec::uniform(30);
        let mut raw_exp = vec![0u8; 128];
        let mut log_exp = Vec::with_capacity(64);
        for (i, &tgt) in O16_EDGE_TARGETS.iter().enumerate() {
            tp.bias[i] = tgt - 1;
            let vc = tgt.clamp(-32_768, 32_639);
            let hi = ((vc + 128) >> 8) as i8;
            let lo = (vc - 256 * i32::from(hi)) as i8;
            raw_exp[i] = hi as u8;
            raw_exp[64 + i] = lo as u8;
            log_exp.push(vc);
        }
        let carriers = build_variants(
            "a16_02b_o16_edges",
            ActWidthMode::A8O16,
            8,
            64,
            64,
            &id_w8,
            &[tp],
            &[0],
        );
        families.push(A16ProbeFamily {
            id: "a16_02b_o16_edges".to_string(),
            group: 1,
            description: "64x64 W8 A8->O16 exact +-128 carry and [-32768,+32639] saturation edges"
                .to_string(),
            mode: Some(ActWidthMode::A8O16),
            weight_bits: 8,
            k_dim: 64,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 64,
            out_bytes: 128,
            carriers,
            raw_input: Some(x_raw),
            raw_expected: Some(raw_exp),
            logical_input: Some(O16_EDGE_TARGETS.to_vec()),
            logical_expected: Some(log_exp),
        });
    }
    {
        let mut raw = vec![0u8; 128];
        for (j, slot) in raw.iter_mut().enumerate().take(64) {
            *slot = (2 * (1 + (j % 63))) as u8;
        }
        let mut tp = TileParamSpec::uniform(31);
        tp.bias = [512; 64];
        let carriers = build_variants(
            "a16_03_first64",
            ActWidthMode::A16O8,
            8,
            64,
            64,
            &id_w8,
            &[tp],
            &[8],
        );
        families.push(A16ProbeFamily {
            id: "a16_03_first64".to_string(),
            group: 1,
            description: "64x64 W8 A16->O8 first-64B active, bias=+512, b496=39".to_string(),
            mode: Some(ActWidthMode::A16O8),
            weight_bits: 8,
            k_dim: 64,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 128,
            out_bytes: 64,
            carriers,
            raw_input: Some(raw),
            raw_expected: None,
            logical_input: None,
            logical_expected: None,
        });
    }
    {
        let mut raw = vec![0u8; 128];
        for (j, slot) in raw.iter_mut().enumerate().skip(64) {
            *slot = (2 * (1 + ((j - 64 + 7) % 63))) as u8;
        }
        let mut tp = TileParamSpec::uniform(31);
        tp.bias = [512; 64];
        let carriers = build_variants(
            "a16_04_second64",
            ActWidthMode::A16O8,
            8,
            64,
            64,
            &id_w8,
            &[tp],
            &[0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_04_second64".to_string(),
            group: 1,
            description: "64x64 W8 A16->O8 second-64B active, bias=+512, b496 in {31,39}"
                .to_string(),
            mode: Some(ActWidthMode::A16O8),
            weight_bits: 8,
            k_dim: 64,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 128,
            out_bytes: 64,
            carriers,
            raw_input: Some(raw),
            raw_expected: None,
            logical_input: None,
            logical_expected: None,
        });
    }
    {
        let raw: Vec<u8> = (0..128)
            .map(|j| (1 + (37 * j + 19 * (j % 2)) % 239) as u8)
            .collect();
        let tp = TileParamSpec::uniform(31);
        let carriers = build_variants(
            "a16_05_even_odd",
            ActWidthMode::A16O8,
            8,
            64,
            64,
            &id_w8,
            &[tp],
            &[-8, 0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_05_even_odd".to_string(),
            group: 1,
            description: "64x64 W8 A16->O8 full-128B layout + u8/i8 low-byte discriminator"
                .to_string(),
            mode: Some(ActWidthMode::A16O8),
            weight_bits: 8,
            k_dim: 64,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 128,
            out_bytes: 64,
            carriers,
            raw_input: Some(raw),
            raw_expected: None,
            logical_input: None,
            logical_expected: None,
        });
    }
    {
        let mut x_log = vec![
            32, -32, 1024, -1024, 1, -1, 128, -129, 200, -200, 256, -256, 32_639, -32_768, 32_638,
            -32_767,
        ];
        for i in 16i32..64 {
            x_log.push(512 * (i - 40) + i);
        }
        let tp = TileParamSpec::uniform(22);
        let carriers = build_variants(
            "a16_06_roundtrip",
            ActWidthMode::A16O16,
            8,
            64,
            64,
            &id_w8,
            &[tp],
            &[-8, 0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_06_roundtrip".to_string(),
            group: 1,
            description: "64x64 W8 A16->O16 end-to-end 16-bit dynamic range and d_both".to_string(),
            mode: Some(ActWidthMode::A16O16),
            weight_bits: 8,
            k_dim: 64,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 128,
            out_bytes: 128,
            carriers,
            raw_input: None,
            raw_expected: None,
            logical_input: Some(x_log.clone()),
            logical_expected: Some(x_log),
        });
    }

    // --- Group 2: W4A16, arithmetic limits, dual-bank split-K K=256 ---
    {
        let x_log: Vec<i32> = (0i32..64).map(|i| 64 * ((i % 25) - 12)).collect();
        let mut w = vec![0i8; 64 * 64];
        let mut exp_o8 = vec![0i32; 64];
        let mut exp_o16 = vec![0i32; 64];
        for i in 0..64 {
            let w_diag = ((i as i32 % 15) - 7) as i8;
            let w_off = if i % 2 == 0 { 2i8 } else { -2i8 };
            let j = (i + 13) % 64;
            w[i * 64 + i] = w_diag;
            w[i * 64 + j] = w_off;
            let u = i32::from(w_diag) * (x_log[i] / 64) + i32::from(w_off) * (x_log[j] / 64);
            exp_o8[i] = u;
            exp_o16[i] = 64 * u;
        }
        let w_blob = pack_weights_for_bits(&w, 64, 64, 4);

        let carriers_o8 = build_variants(
            "a16_08_w4_o8",
            ActWidthMode::A16O8,
            4,
            64,
            64,
            &w_blob,
            &[TileParamSpec::uniform(28)],
            &[-8, 0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_08_w4_o8".to_string(),
            group: 2,
            description: "64x64 W4 A16->O8 signed non-trivial 2-tap weights (/64)".to_string(),
            mode: Some(ActWidthMode::A16O8),
            weight_bits: 4,
            k_dim: 64,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 128,
            out_bytes: 64,
            carriers: carriers_o8,
            raw_input: None,
            raw_expected: None,
            logical_input: Some(x_log.clone()),
            logical_expected: Some(exp_o8),
        });

        let carriers_o16 = build_variants(
            "a16_09_w4_o16",
            ActWidthMode::A16O16,
            4,
            64,
            64,
            &w_blob,
            &[TileParamSpec::uniform(22)],
            &[-8, 0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_09_w4_o16".to_string(),
            group: 2,
            description: "64x64 W4 A16->O16 signed non-trivial 2-tap weights (unity)".to_string(),
            mode: Some(ActWidthMode::A16O16),
            weight_bits: 4,
            k_dim: 64,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 128,
            out_bytes: 128,
            carriers: carriers_o16,
            raw_input: None,
            raw_expected: None,
            logical_input: Some(x_log),
            logical_expected: Some(exp_o16),
        });
    }
    {
        let (x, w, tp, exp) = build_range_fixture(64);
        let w_blob = pack_weights_for_bits(&w, 64, 64, 8);
        let carriers = build_variants(
            "a16_10_range64",
            ActWidthMode::A16O16,
            8,
            64,
            64,
            &w_blob,
            &[tp],
            &[-8, 0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_10_range64".to_string(),
            group: 2,
            description: "64x64 W8 A16->O16 clamp, pm/nm sign selection, 24-bit saturation limits"
                .to_string(),
            mode: Some(ActWidthMode::A16O16),
            weight_bits: 8,
            k_dim: 64,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 128,
            out_bytes: 128,
            carriers,
            raw_input: None,
            raw_expected: None,
            logical_input: Some(x),
            logical_expected: Some(exp),
        });
    }
    {
        let (x, w, tps, exp) = build_split_routing_fixture(256, 64, 8, false);
        let w_blob = pack_weights_for_bits(&w, 64, 256, 8);
        let carriers = build_variants(
            "a16_11_w8_split",
            ActWidthMode::A16O8,
            8,
            256,
            64,
            &w_blob,
            &tps,
            &[-8, 0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_11_w8_split".to_string(),
            group: 2,
            description: "256x64 W8 A16->O8 2-pass dual-bank (2A/2B) routing & K-accum".to_string(),
            mode: Some(ActWidthMode::A16O8),
            weight_bits: 8,
            k_dim: 256,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 512,
            out_bytes: 64,
            carriers,
            raw_input: None,
            raw_expected: None,
            logical_input: Some(x),
            logical_expected: Some(exp),
        });
    }
    {
        let (x, w, tps, exp) = build_split_routing_fixture(256, 64, 4, false);
        let w_blob = pack_weights_for_bits(&w, 64, 256, 4);
        let carriers = build_variants(
            "a16_12_w4_split",
            ActWidthMode::A16O8,
            4,
            256,
            64,
            &w_blob,
            &tps,
            &[-8, 0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_12_w4_split".to_string(),
            group: 2,
            description: "256x64 W4 A16->O8 2-pass dual-bank (2A/2B) routing & K-accum".to_string(),
            mode: Some(ActWidthMode::A16O8),
            weight_bits: 4,
            k_dim: 256,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 512,
            out_bytes: 64,
            carriers,
            raw_input: None,
            raw_expected: None,
            logical_input: Some(x),
            logical_expected: Some(exp),
        });
    }
    {
        let (x, w, tps, exp) = build_split_routing_fixture(256, 128, 4, true);
        let w_blob = pack_weights_for_bits(&w, 128, 256, 4);
        let carriers = build_variants(
            "a16_13_w4_pingpong",
            ActWidthMode::A16O16,
            4,
            256,
            128,
            &w_blob,
            &tps,
            &[-8, 0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_13_w4_pingpong".to_string(),
            group: 2,
            description: "256x128 W4 A16->O16 dual-bank + B1/B0 & 0A/0B 2-OC ping-pong".to_string(),
            mode: Some(ActWidthMode::A16O16),
            weight_bits: 4,
            k_dim: 256,
            n_dim: 128,
            diagnostic: true,
            iters: 1,
            in_bytes: 512,
            out_bytes: 256,
            carriers,
            raw_input: None,
            raw_expected: None,
            logical_input: Some(x),
            logical_expected: Some(exp),
        });
    }
    {
        let (x, w, tp, exp) = build_range_fixture(256);
        let w_blob = pack_weights_for_bits(&w, 64, 256, 8);
        let carriers = build_variants(
            "a16_14_range256",
            ActWidthMode::A16O16,
            8,
            256,
            64,
            &w_blob,
            &[tp],
            &[-8, 0, 8],
        );
        families.push(A16ProbeFamily {
            id: "a16_14_range256".to_string(),
            group: 2,
            description: "256x64 W8 A16->O16 cross-bank cancellation & 24-bit saturation limits"
                .to_string(),
            mode: Some(ActWidthMode::A16O16),
            weight_bits: 8,
            k_dim: 256,
            n_dim: 64,
            diagnostic: true,
            iters: 1,
            in_bytes: 512,
            out_bytes: 128,
            carriers,
            raw_input: None,
            raw_expected: None,
            logical_input: Some(x),
            logical_expected: Some(exp),
        });
    }

    // --- Group 3: 11 matched Single-core timing configurations (256x256 and 1024x1024) ---
    let timing_specs: &[(&str, usize, usize, u8, ActWidthMode)] = &[
        ("a16_16_w8_a8", 256, 256, 8, ActWidthMode::A8O8),
        ("a16_16_w8_a16_o8", 256, 256, 8, ActWidthMode::A16O8),
        ("a16_16_w8_a16_o16", 256, 256, 8, ActWidthMode::A16O16),
        ("a16_17_w4_a8", 256, 256, 4, ActWidthMode::A8O8),
        ("a16_17_w4_a16_o8", 256, 256, 4, ActWidthMode::A16O8),
        ("a16_17_w4_a16_o16", 256, 256, 4, ActWidthMode::A16O16),
        ("a16_18_w8_a8", 1024, 1024, 8, ActWidthMode::A8O8),
        ("a16_18_w8_a16_o8", 1024, 1024, 8, ActWidthMode::A16O8),
        ("a16_19_w4_a8", 1024, 1024, 4, ActWidthMode::A8O8),
        ("a16_19_w4_a16_o8", 1024, 1024, 4, ActWidthMode::A16O8),
        ("a16_19_w4_a16_o16", 1024, 1024, 4, ActWidthMode::A16O16),
    ];

    // Cache packed weights by (k_dim, n_dim, weight_bits) so matched triplets share identical weights
    type TimingCacheVal = (Vec<i32>, Vec<u8>, Vec<TileParamSpec>);
    let mut weight_cache: BTreeMap<(usize, usize, u8), TimingCacheVal> = BTreeMap::new();
    for &(id, k_dim, n_dim, bits, mode) in timing_specs {
        let entry = weight_cache.entry((k_dim, n_dim, bits)).or_insert_with(|| {
            let (x, w, tps, _exp) = build_timing_fixture(k_dim, n_dim, bits, false);
            let w_blob = pack_weights_for_bits(&w, n_dim, k_dim, bits);
            (x, w_blob, tps)
        });
        let (ref x, ref w_blob, ref tps) = *entry;
        let (_x2, _w2, _tps2, exp) = build_timing_fixture(k_dim, n_dim, bits, mode.out_is_16());
        let deltas: &[i8] = if mode == ActWidthMode::A8O8 {
            &[0]
        } else {
            &[-8, 0, 8]
        };
        let carriers = build_variants(id, mode, bits, k_dim, n_dim, w_blob, tps, deltas);
        let in_bytes = (k_dim / 64) * (mode.in_tile_bytes() as usize);
        let out_bytes = (n_dim / 64) * (mode.out_tile_bytes() as usize);
        let raw_input = if !mode.in_is_16() {
            Some(x.iter().map(|&v| v as i8 as u8).collect())
        } else {
            None
        };
        let raw_expected = if !mode.out_is_16() && !mode.in_is_16() {
            Some(exp.iter().map(|&v| v as i8 as u8).collect())
        } else {
            None
        };
        families.push(A16ProbeFamily {
            id: id.to_string(),
            group: 3,
            description: format!("Timing {k_dim}x{n_dim} W{bits} {mode:?} (1 cold + 5 warm)"),
            mode: Some(mode),
            weight_bits: bits,
            k_dim,
            n_dim,
            diagnostic: false,
            iters: 5,
            in_bytes,
            out_bytes,
            carriers,
            raw_input,
            raw_expected,
            logical_input: Some(x.clone()),
            logical_expected: Some(exp),
        });
    }

    families
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a16_suite_determinism_size_and_golden_sanity() {
        let s1 = generate_a16_probe_suite();
        let s2 = generate_a16_probe_suite();
        assert_eq!(s1.len(), 27, "expected 27 active carrier families");
        let total_carriers: usize = s1.iter().map(|f| f.carriers.len()).sum();
        assert_eq!(total_carriers, 60, "expected 60 prebuilt .n40 files");

        let mut total_bytes = 0usize;
        let mut rejected = 0;
        for (f1, f2) in s1.iter().zip(s2.iter()) {
            assert_eq!(f1.id, f2.id);
            assert_eq!(f1.carriers.len(), f2.carriers.len());
            for (c1, c2) in f1.carriers.iter().zip(f2.carriers.iter()) {
                assert_eq!(c1.file_name, c2.file_name);
                assert_eq!(
                    c1.n40_bytes, c2.n40_bytes,
                    "non-deterministic serialization on {}",
                    c1.file_name
                );
                let report = validate_container(&c1.n40);
                if !report.is_ok() {
                    assert!(
                        report
                            .errors()
                            .all(|e| e.message.contains("rule 5b replay geometry")),
                        "{:?}",
                        report.findings
                    );
                    rejected += 1;
                }
                let export =
                    a16_probe_export_check(&c1.n40, f1.mode, f1.weight_bits, f1.k_dim, f1.n_dim)
                        .unwrap_or_else(|e| panic!("{}: {e}", c1.file_name));
                assert_eq!(export.is_some(), !report.is_ok(), "{}", c1.file_name);
                total_bytes += c1.n40_bytes.len();
            }
        }
        assert_eq!(rejected, 0, "all structurally valid A16 carriers should pass validation");
        assert!(
            total_bytes < 15_000_000,
            "total A16 suite N40 bytes {} exceeds 15 MB target",
            total_bytes
        );

        // Check the leading lanes against the reference values.
        let find_exp = |id: &str| -> Vec<i32> {
            s1.iter()
                .find(|f| f.id == id)
                .unwrap()
                .logical_expected
                .clone()
                .unwrap()
        };
        assert_eq!(&find_exp("a16_11_w8_split")[..5], &[1, -3, 5, -7, -18]);
        assert_eq!(&find_exp("a16_12_w4_split")[..5], &[1, -3, 5, -7, -18]);
        let exp13 = find_exp("a16_13_w4_pingpong");
        assert_eq!(&exp13[..5], &[64, -192, 320, -448, -1152]);
        assert_eq!(&exp13[64..69], &[145, -367, 657, -879, 1169]);
        let exp10 = find_exp("a16_10_range64");
        assert_eq!(&exp10[0..4], &[-32_768, 32_639, -32_768, 32_639]);
        assert_eq!(&exp10[4..8], &[4096, -6144, 6144, -4096]);
        assert_eq!(&exp10[8..10], &[-6144, 4096]);
        assert_eq!(&exp10[10..12], &[8, 4]);
        assert_eq!(&exp10[12..16], &[4096, 8192, 12_288, 16_384]);
        assert_eq!(&exp10[16..20], &[-4064, -8128, -12_192, -16_256]);
        assert_eq!(&exp10[20..22], &[96, 96]);
        assert_eq!(&exp10[22..24], &[4608, -4608]);

        let exp14 = find_exp("a16_14_range256");
        assert_eq!(&exp14[22..24], &[18_432, -18_432]);

        assert_eq!(&find_exp("a16_16_w8_a8")[..4], &[33, 45, 33, 18]);
        assert_eq!(&find_exp("a16_17_w4_a8")[..4], &[13, -27, -9, 16]);
        assert_eq!(&find_exp("a16_18_w8_a8")[..4], &[7, 8, -2, -24]);
        assert_eq!(&find_exp("a16_19_w4_a8")[..4], &[8, -57, 12, 1]);
    }

    /// Helper to mutate a single `Instruction` in a clone's `0xFF40` blob and assert rejection.
    fn mutate_ff40(n40: &N40File, f: impl FnOnce(&mut Vec<Instruction>)) -> N40File {
        let mut cloned = n40.clone();
        let blob = cloned.bundles[0]
            .blobs
            .iter_mut()
            .find(|b| b.kind == BlobKind::Instructions)
            .unwrap();
        let mut insts = decode_stream(&blob.data).unwrap();
        f(&mut insts);
        blob.data = n40c_isa::encode_stream(&insts);
        cloned
    }

    #[test]
    fn a16_validator_rejects_p2_03h_and_width_mutations() {
        let suite = generate_a16_probe_suite();
        let p06 = &suite
            .iter()
            .find(|f| f.id == "a16_06_roundtrip")
            .unwrap()
            .carriers[1]
            .n40;
        let p11 = &suite
            .iter()
            .find(|f| f.id == "a16_11_w8_split")
            .unwrap()
            .carriers[1]
            .n40;

        // 1. p2_03h mutation: r63=0x0001_0001 with v[0] width bits cleared to 0
        let bad_p2_03h = mutate_ff40(p06, |insts| {
            for w in insts.iter_mut() {
                if *w == Instruction::movi(31, 0x3000) {
                    *w = Instruction::movi(31, 0x0000);
                }
            }
        });
        assert!(
            validate_a16_probe_n40(&bad_p2_03h, Some(ActWidthMode::A16O16), 8, 64, 64).is_err()
        );

        // 2. 64 B truncation of wide input r52
        let bad_r52 = mutate_ff40(p06, |insts| {
            for w in insts.iter_mut() {
                if *w == Instruction::movi(52, 128) {
                    *w = Instruction::movi(52, 64);
                }
            }
        });
        assert!(validate_a16_probe_n40(&bad_r52, Some(ActWidthMode::A16O16), 8, 64, 64).is_err());

        // 3. Stride 128 instead of 256 on split A16 u=0 gather
        let bad_stride = mutate_ff40(p11, |insts| {
            for w in insts.iter_mut() {
                if *w == Instruction::movi(27, 256) {
                    *w = Instruction::movi(27, 128);
                }
            }
        });
        assert!(
            validate_a16_probe_n40(&bad_stride, Some(ActWidthMode::A16O8), 8, 256, 64).is_err()
        );

        // 4. Substituting q=2 instead of 2q-1=3 at K=256 A16
        let bad_v2 = mutate_ff40(p11, |insts| {
            for w in insts.iter_mut() {
                if *w == Instruction::movi(21, 3) {
                    *w = Instruction::movi(21, 2);
                }
            }
        });
        assert!(validate_a16_probe_n40(&bad_v2, Some(ActWidthMode::A16O8), 8, 256, 64).is_err());

        // 5. Altered ch=3 commit flag on Pass A (final-only contract)
        let bad_ch3 = mutate_ff40(p11, |insts| {
            for w in insts.iter_mut() {
                if w.major_opcode() == 0x04 && ((w.hi >> 20) & 0xf) == 3 && (w.hi & 0xf_ffff) == 0 {
                    w.hi |= DEP_CH3_COMMIT_FLAG;
                    break;
                }
            }
        });
        assert!(validate_a16_probe_n40(&bad_ch3, Some(ActWidthMode::A16O8), 8, 256, 64).is_err());

        // 6. Wrong v[9] (missing bit 16 on 2-pass A16)
        let bad_r9 = mutate_ff40(p11, |insts| {
            for w in insts.iter_mut() {
                if *w == Instruction::movi(30, 0x0001_0080) {
                    *w = Instruction::movi(30, 0x0000_0080);
                }
            }
        });
        assert!(validate_a16_probe_n40(&bad_r9, Some(ActWidthMode::A16O8), 8, 256, 64).is_err());

        // 7. Missing bit 7 on single-pass A16
        let bad_r9_single = mutate_ff40(p06, |insts| {
            for w in insts.iter_mut() {
                if *w == Instruction::movi(30, 0x0000_0080) {
                    *w = Instruction::movi(30, 0x0000_0000);
                }
            }
        });
        assert!(
            validate_a16_probe_n40(&bad_r9_single, Some(ActWidthMode::A16O16), 8, 64, 64).is_err()
        );
    }
}
