// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Phase G2.0 micro-probe generator for batched (`M > 1`) PCIe NPU card GEMM,
//! multi-row `A16/O16` (`S8_PLANES_HI_LO`) stride & layout discrimination, multi-pass accumulator
//! depth, `Global8` 4-bank multi-row output scatter, and 6-slot ActSRAM physical capacity /
//! aliasing measurement.
//!
//! Every carrier is generated from public ISA primitives, validated statically, and cross-checked
//! against `n40c-sim` (`Npu40Vm`).

use n40c_container::*;
use n40c_isa::{
    DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_SRAM_REGION, Instruction, SRAM_ACT_0A,
    SRAM_ACT_0B, SRAM_ACT_1A, SRAM_ACT_1B, SRAM_ACT_2A, SRAM_ACT_2B, SRAM_DUMMY_SCRATCH,
    SRAM_PARAM_BASE, SRAM_WEIGHT_B0, SRAM_WEIGHT_B1, encode_stream, finish_single, program_loader,
};
use n40c_quant::align_up;
use serde::{Deserialize, Serialize};

use crate::gemm::{
    Npu40GemmIsaKnobs, Npu40GemmSpec, BatchedActLayout, BatchedGemmKnobs, StartUp,
    batched_super_chunk_lim, compile_npu40_gemm_batched, emit_epilogue,
    emit_global_controller_stream, emit_global_local_epilogue, emit_global_local_prologue,
    emit_prologue, global_cluster_core_cfgs, global_core_loc,
    pack_batched_activations_parity_chunk_row, pack_batched_activations_planar_tile_major,
    pack_batched_output_planar_per_oc_tile, single_core_loc,
};
use crate::{CoreMode, SimPlan};

const NPU40_ACC_I30_MIN: i64 = -(1i64 << 29);
const NPU40_ACC_I30_MAX: i64 = (1i64 << 29) - 1;
const NPU40_A16_MIN: i32 = -32_768;
const NPU40_A16_MAX: i32 = 32_639;

/// Single probe artifact emitted by `n40c probe-suite-g2`.
#[derive(Debug, Clone)]
pub struct G2Probe {
    pub id: String,
    pub group: u8,
    pub description: String,
    pub mode: CoreMode,
    pub in_act_bits: u8,
    pub out_act_bits: u8,
    pub weight_bits: u8,
    pub m_rows: usize,
    pub k_dim: usize,
    pub n_dim: usize,
    pub act_layout: String,
    pub r60: u32,
    pub r61: u32,
    pub iters: usize,
    /// Optional total DRAM bytes streamed per invocation (non-zero for bandwidth roofline probes).
    pub stream_bytes: usize,
    /// When `true`, this carrier is a stride/layout/capacity discriminator whose output may differ
    /// from the primary `Npu40Vm` H0 layout or fault above physical ActSRAM capacity.
    pub diagnostic: bool,
    pub n40: N40File,
    pub raw_input: Vec<u8>,
    pub raw_expected: Vec<u8>,
}

/// JSON manifest entry written alongside the generated `.n40` / `.bin` artifacts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct G2ManifestEntry {
    pub id: String,
    pub group: u8,
    pub description: String,
    pub n40_file: String,
    pub input_file: String,
    pub expected_file: String,
    pub mode: String,
    pub in_act_bits: u8,
    pub out_act_bits: u8,
    pub weight_bits: u8,
    pub m_rows: usize,
    pub k_dim: usize,
    pub n_dim: usize,
    pub act_layout: String,
    pub r60: u32,
    pub r61: u32,
    pub in_bytes: usize,
    pub out_bytes: usize,
    pub iters: usize,
    #[serde(default)]
    pub stream_bytes: usize,
    pub diagnostic: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct G2SuiteManifest {
    pub suite: String,
    pub num_probes: usize,
    pub probes: Vec<G2ManifestEntry>,
}

#[inline]
fn encode_a16_s8s8_lane(v: i32) -> (i8, i8) {
    let clamped = v.clamp(NPU40_A16_MIN, NPU40_A16_MAX);
    let hi = ((clamped + 128) >> 8) as i8;
    let lo = (clamped - 256 * i32::from(hi)) as i8;
    (hi, lo)
}

fn encode_a16_row_major(vals: &[i32], m_rows: usize, k_dim: usize) -> Vec<u8> {
    assert_eq!(vals.len(), m_rows * k_dim);
    assert!(k_dim.is_multiple_of(64));
    let k_tiles = k_dim / 64;
    let mut out = vec![0u8; m_rows * k_tiles * 128];
    for r in 0..m_rows {
        for kt in 0..k_tiles {
            let dst = (r * k_tiles + kt) * 128;
            for c in 0..64 {
                let (hi, lo) = encode_a16_s8s8_lane(vals[r * k_dim + kt * 64 + c]);
                out[dst + c] = hi as u8;
                out[dst + 64 + c] = lo as u8;
            }
        }
    }
    out
}

fn encode_a8_row_major(vals: &[i32], m_rows: usize, k_dim: usize) -> Vec<u8> {
    assert_eq!(vals.len(), m_rows * k_dim);
    vals.iter()
        .map(|&v| v.clamp(-128, 127) as i8 as u8)
        .collect()
}

/// Encode one 512-byte `0xFF44` parameter tile with uniform `pm=nm=1`, `nibs=0`, `byte[496]=b496`,
/// and explicit per-lane signed 24-bit bias.
fn encode_param_tile_512(b496: u8, bias: &[i32; 64]) -> [u8; 512] {
    let mut blk = [0u8; 512];
    for c in 0..64 {
        let b = bias[c];
        blk[c] = (b & 0xff) as u8;
        blk[64 + c] = ((b >> 8) & 0xff) as u8;
        blk[128 + c] = ((b >> 16) & 0xff) as u8;
        blk[192 + c] = 1; // mult_pos = 1
        blk[320 + c] = 1; // mult_neg = 1
    }
    blk[n40c_quant::NPU40_POST_MAC_BASE_SHIFT_OFF] = b496 & 0x7f;
    blk
}

/// Exact round-half-up (ties toward +inf) post-MAC requantization for both
/// O16 (`S8_PLANES_HI_LO`) and O8 (`i8`), matching `n40c-sim/src/numerics.rs`.
#[inline]
fn eval_post_mac_lane(acc_i30: i64, bias: i32, b496: u8, out_is_16: bool) -> i32 {
    let total = i128::from(acc_i30 + i64::from(bias));
    let base_off = if out_is_16 { 15i32 } else { 7i32 };
    let exp = i32::from(b496 & 0x7f) - base_off;
    let (lo_clamp, hi_clamp) = if out_is_16 {
        (i128::from(NPU40_A16_MIN), i128::from(NPU40_A16_MAX))
    } else {
        (-128i128, 127i128)
    };
    if exp > 0 {
        let d = 1i128 << exp;
        let q = total.div_euclid(d) + i128::from(total.rem_euclid(d) >= d - (d >> 1));
        q.clamp(lo_clamp, hi_clamp) as i32
    } else {
        // The hardware shifts right only: a lane exponent below 0 applies no scale.
        total.clamp(lo_clamp, hi_clamp) as i32
    }
}

/// Build deterministic multi-row batched fixture with:
/// - Unique per-row & per-tile activation signatures exercising both A16 byte planes (`hi != 0, lo != 0`)
/// - Sparse + cross-pass weights hitting super-chunk boundaries (`0, 1, 30, 31, 32, 33, 62, 63` for K=4096)
/// - Distinct per-OC-tile signatures across all 8 Global8 cores
/// - Exact row-by-row `M=1` golden expected raw bytes (`[M, N/64, Y]`).
#[allow(clippy::too_many_arguments)]
fn build_batched_gemm_probe(
    id: &str,
    group: u8,
    description: &str,
    mode: CoreMode,
    in_act_bits: u8,
    out_act_bits: u8,
    weight_bits: u8,
    m_rows: usize,
    k_dim: usize,
    n_dim: usize,
    act_layout: BatchedActLayout,
    r60_override: Option<u32>,
    r61_override: Option<u32>,
    iters: usize,
    diagnostic: bool,
) -> G2Probe {
    let in_is_16 = in_act_bits == 16;
    let out_is_16 = out_act_bits == 16;
    let k_tiles = k_dim / 64;
    let oc_tiles = n_dim / 64;

    // 1. Multi-row input matrix [M, K] with distinct per-row and per-K-tile signatures.
    let mut x_vals = vec![0i32; m_rows * k_dim];
    for r in 0..m_rows {
        let row_tag = ((r as i32 * 13 + 5) % 29) - 14;
        for kt in 0..k_tiles {
            let kt_tag = ((kt as i32 * 7 + 3) % 19) - 9;
            for c in 0..64 {
                let v = if in_is_16 {
                    // Exercise both hi_s8 and lo_s8 planes, positive & negative, including +/-128 carries
                    let hi = ((row_tag + kt_tag + (c as i32 % 11) - 5).clamp(-40, 40)) * 256;
                    let lo = ((r as i32 * 37 + kt as i32 * 19 + c as i32 * 5) % 251) - 125;
                    (hi + lo).clamp(NPU40_A16_MIN, NPU40_A16_MAX)
                } else {
                    let v8 = ((r as i32 * 17 + kt as i32 * 11 + c as i32 * 3) % 97) - 48;
                    v8.clamp(-64, 63)
                };
                x_vals[r * k_dim + kt * 64 + c] = v;
            }
        }
    }

    // 2. Weight matrix [N, K] hitting every parity, super-chunk boundary, and OC core slice.
    let mut w_q = vec![0i8; n_dim * k_dim];
    let key_kts: Vec<usize> = match k_tiles {
        1 => vec![0],
        2 => vec![0, 1],
        4 => vec![0, 1, 2, 3],
        32 => vec![0, 1, 14, 15, 16, 17, 30, 31],
        64 => vec![0, 1, 30, 31, 32, 33, 62, 63],
        _ => (0..k_tiles).step_by((k_tiles / 8).max(1)).collect(),
    };
    let w_lim: i32 = if weight_bits == 4 { 7 } else { 15 };
    for t in 0..oc_tiles {
        for i in 0..64 {
            let o = t * 64 + i;
            if i < key_kts.len() {
                // One-hot single-K-tile routing lane for unambiguous layout diagnosis
                let kt = key_kts[i];
                let kc = kt * 64 + ((t * 5 + i * 3 + 1) % 64);
                let wt = ((((t as i32 + 1) * (if i % 2 == 0 { 1 } else { -1 })) % w_lim)
                    .clamp(-w_lim, w_lim)) as i8;
                w_q[o * k_dim + kc] = if wt == 0 { 1 } else { wt };
            } else {
                // Multi-pass accumulation across all key K-tiles (verifies cross-pass accumulator!)
                for (ki, &kt) in key_kts.iter().enumerate() {
                    let kc = kt * 64 + ((i * 7 + t * 11 + ki * 13) % 64);
                    let raw = (((o as i32 * 5 + kt as i32 * 13 + ki as i32 * 3) % (2 * w_lim + 1))
                        - w_lim) as i8;
                    w_q[o * k_dim + kc] = if raw == 0 { 1 } else { raw };
                }
            }
        }
    }

    // 3. Exact 0xFF44 params: choose shift so every output fits cleanly in range with varied biases.
    let b496: u8 = match (in_is_16, out_is_16) {
        (true, true) => 21,   // div 2^(21-15) = 64
        (false, false) => 13, // div 2^(13-7) = 64
        (true, false) => 21,
        (false, true) => 15,
    };
    let mut raw_params = Vec::with_capacity(oc_tiles * 512);
    let mut biases = vec![[0i32; 64]; oc_tiles];
    for (t, tile_biases) in biases.iter_mut().enumerate() {
        for (i, slot) in tile_biases.iter_mut().enumerate() {
            // Non-zero signed bias distinguishing every OC tile and exercising rounding ties
            *slot = ((t as i32) - (oc_tiles as i32 / 2)) * 17 + ((i as i32) - 32) * 3;
        }
        raw_params.extend_from_slice(&encode_param_tile_512(b496, tile_biases));
    }

    // 4. Exact golden expected raw bytes (row-by-row independent M=1 accumulation with i30 clamp).
    let mut expected_vals = vec![0i32; m_rows * n_dim];
    for r in 0..m_rows {
        for (t, tile_biases) in biases.iter().enumerate() {
            for (i, &bias) in tile_biases.iter().enumerate() {
                let o = t * 64 + i;
                let mut acc = 0i64;
                for kt in 0..k_tiles {
                    for c in 0..64 {
                        let k = kt * 64 + c;
                        let prod = i64::from(x_vals[r * k_dim + k]) * i64::from(w_q[o * k_dim + k]);
                        acc = (acc + prod).clamp(NPU40_ACC_I30_MIN, NPU40_ACC_I30_MAX);
                    }
                }
                expected_vals[r * n_dim + o] = eval_post_mac_lane(acc, bias, b496, out_is_16);
            }
        }
    }

    let knobs = Npu40GemmIsaKnobs {
        in_act_bits,
        out_act_bits,
        ..Npu40GemmIsaKnobs::default()
    };
    let super_lim = batched_super_chunk_lim(
        m_rows as u32,
        knobs.in_tile_bytes(),
        knobs.max_k_tiles_per_super_chunk,
    ) as usize;
    let raw_in_row_major = if in_is_16 {
        encode_a16_row_major(&x_vals, m_rows, k_dim)
    } else {
        encode_a8_row_major(&x_vals, m_rows, k_dim)
    };
    let raw_input = match act_layout {
        BatchedActLayout::PlanarTileMajor => pack_batched_activations_planar_tile_major(
            &raw_in_row_major,
            m_rows,
            k_tiles,
            in_is_16,
            super_lim,
        ),
        BatchedActLayout::ParityChunkRow => pack_batched_activations_parity_chunk_row(
            &raw_in_row_major,
            m_rows,
            k_tiles,
            if in_is_16 { 128 } else { 64 },
            super_lim,
        ),
        BatchedActLayout::RowMajor | BatchedActLayout::TileMajor => raw_in_row_major,
    };
    let raw_expected_row_major = if out_is_16 {
        encode_a16_row_major(&expected_vals, m_rows, n_dim)
    } else {
        encode_a8_row_major(&expected_vals, m_rows, n_dim)
    };
    let raw_expected = pack_batched_output_planar_per_oc_tile(
        &raw_expected_row_major,
        m_rows,
        oc_tiles,
        out_is_16,
    );

    let w_scales = vec![1.0f32; n_dim];
    let spec = Npu40GemmSpec {
        name: id,
        m: m_rows,
        k: k_dim,
        n: n_dim,
        bits: weight_bits,
        w_q: &w_q,
        w_scales: &w_scales,
        bias: None,
        in_scale: 1.0,
        out_scale: 1.0,
        out_scales: None,
        core_mode: mode,
        n40_version: 7,
        knobs,
    };
    let batched_knobs = BatchedGemmKnobs {
        act_layout,
        r60_override,
        r61_override,
        raw_params_override: Some(raw_params),
        decode_global4: false,
    };
    let n40 = compile_npu40_gemm_batched(&spec, &batched_knobs)
        .unwrap_or_else(|e| panic!("failed to compile G2 probe {id}: {e}"));

    let default_stride = (m_rows * 64) as u32;
    let r60 = r60_override.unwrap_or(default_stride);
    let r61 = r61_override.unwrap_or(default_stride);
    let w_tile_bytes = match weight_bits {
        2 => 1024usize,
        4 => 2048usize,
        _ => 4096usize,
    };
    let stream_bytes = oc_tiles * k_tiles * w_tile_bytes;

    G2Probe {
        id: id.to_string(),
        group,
        description: description.to_string(),
        mode,
        in_act_bits,
        out_act_bits,
        weight_bits,
        m_rows,
        k_dim,
        n_dim,
        act_layout: format!("{act_layout:?}"),
        r60,
        r61,
        iters,
        stream_bytes,
        diagnostic,
        n40,
        raw_input,
        raw_expected,
    }
}

/// Build a Single-mode DMA-only 6-slot ActSRAM capacity & aliasing probe (`0A,0B,1A,1B,2A,2B`)
/// testing power-of-two markers from `0` up to `tier_bytes - 64` per bank.
///
/// Writes all distinct 64 B markers into each bank first, then reads them all back after the last
/// write to that bank so any address wrap/aliasing overwrites offset `0` and surfaces immediately.
pub(crate) fn build_sram_capacity_probe(
    id: &str,
    group: u8,
    tier_bytes: u32,
    diagnostic: bool,
) -> G2Probe {
    const SLOTS: [(u32, &str); 6] = [
        (SRAM_ACT_0A, "0A"),
        (SRAM_ACT_0B, "0B"),
        (SRAM_ACT_1A, "1A"),
        (SRAM_ACT_1B, "1B"),
        (SRAM_ACT_2A, "2A"),
        (SRAM_ACT_2B, "2B"),
    ];
    let mut marker_offs = vec![0u32];
    let mut step = 16 * 1024u32;
    while step < tier_bytes {
        marker_offs.push(step);
        step *= 2;
    }
    marker_offs.push(tier_bytes - 64);

    let blocks_per_slot = marker_offs.len();
    let total_blocks = SLOTS.len() * blocks_per_slot;
    let total_bytes = total_blocks * 64;

    let mut raw_input = vec![0u8; total_bytes];
    for (si, _) in SLOTS.iter().enumerate() {
        for (mi, _) in marker_offs.iter().enumerate() {
            let blk = si * blocks_per_slot + mi;
            for b in 0..64 {
                raw_input[blk * 64 + b] =
                    (((si * 37 + mi * 17 + b * 3 + 0x21) & 0x7f) as u8).max(1);
            }
        }
    }
    let raw_expected = raw_input.clone();

    // Arena: input, output, 4 KiB cold param page, ISA
    let in_addr = NPU40_DRAM_BASE_ADDR;
    let out_addr = in_addr + align_up(total_bytes, 4096) as u64;
    let p_addr = out_addr + align_up(total_bytes, 4096) as u64;
    let mut regions = vec![
        RlcRegion {
            npu_addr: in_addr,
            size: align_up(total_bytes, 4096) as u64,
            kind: 1,
        },
        RlcRegion {
            npu_addr: out_addr,
            size: align_up(total_bytes, 4096) as u64,
            kind: 2,
        },
        RlcRegion {
            npu_addr: p_addr,
            size: 4096,
            kind: 6,
        },
    ];

    let mut insts = Vec::new();
    let mut in_movi_sites = Vec::new();
    let mut in_dma_sites = Vec::new();
    let mut out_movi_sites = Vec::new();
    let mut out_dma_sites = Vec::new();
    let mut p_movi_sites = Vec::new();
    let mut p_dma_sites = Vec::new();

    emit_prologue(&mut insts, StartUp::All);

    // Cold 4 KiB Param SRAM load
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(22, SRAM_PARAM_BASE));
    p_movi_sites.push(insts.len() as u32);
    insts.push(Instruction::movi(
        44,
        (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi_pair(7, 6, 1, 4096));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD,
        DEP_DMA_SYS_LOAD,
    ));
    p_dma_sites.push(insts.len() as u32);
    insts.push(Instruction::dma_load_1d(44, 22, 7, 6));

    insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
    insts.push(Instruction::movi(26, u32::from(DEP_DMA_STORE)));
    insts.push(Instruction::movi(45, 64)); // 64 B marker size
    insts.push(Instruction::movi(38, tier_bytes));

    for (si, &(slot_base, _)) in SLOTS.iter().enumerate() {
        let slot_id = (si & 1) as u8;
        insts.push(Instruction::movi(46, slot_base));
        insts.push(Instruction::sram_region(0x9, slot_id, 35, 0, 46, 38));
        insts.push(Instruction::movi(54, slot_base));
        insts.push(Instruction::movi(56, tier_bytes));
        insts.push(Instruction::movi(62, u32::from(slot_id)));

        // Write ALL markers to this slot before reading ANY back so aliasing overwrites offset 0!
        for (mi, &off) in marker_offs.iter().enumerate() {
            let blk = (si * blocks_per_slot + mi) as u32;
            in_movi_sites.push(insts.len() as u32);
            insts.push(Instruction::movi(
                43,
                (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + blk * 64,
            ));
            insts.push(Instruction::movi(42, slot_base + off));
            let wait = if mi == 0 {
                DEP_SRAM_REGION | DEP_DMA_ACT_LOAD
            } else {
                DEP_DMA_ACT_LOAD
            };
            let sig = if mi + 1 == blocks_per_slot {
                DEP_DMA_STORE | DEP_DMA_ACT_LOAD
            } else {
                DEP_DMA_ACT_LOAD
            };
            insts.push(Instruction::dep_first(0x0, 0, sig, wait));
            in_dma_sites.push(insts.len() as u32);
            insts.push(Instruction::dma_load_1d_contig(0, 43, 45, 42));
        }

        // Read back all markers from this slot into output DDR
        insts.push(Instruction::sram_region(0xe, slot_id, 26, 0, 46, 38));
        for (mi, &off) in marker_offs.iter().enumerate() {
            let blk = (si * blocks_per_slot + mi) as u32;
            out_movi_sites.push(insts.len() as u32);
            insts.push(Instruction::movi(
                47,
                (out_addr - NPU40_DRAM_BASE_ADDR) as u32 + blk * 64,
            ));
            insts.push(Instruction::movi(42, slot_base + off));
            let wait = if mi == 0 {
                DEP_SRAM_REGION | DEP_DMA_STORE | DEP_DMA_ACT_LOAD
            } else {
                DEP_DMA_STORE
            };
            insts.push(Instruction::dep_first(0x0, 0, DEP_DMA_STORE, wait));
            out_dma_sites.push(insts.len() as u32);
            insts.push(Instruction::dma_store_1d_contig(42, 45, 47));
        }
    }

    insts.extend(finish_single());
    insts.push(Instruction::fence());
    for _ in 0..7 {
        insts.push(Instruction::halt());
    }
    while !(insts.len() * 8).is_multiple_of(64) {
        insts.push(Instruction::zero_pad());
    }

    let isa_bytes = encode_stream(&insts);
    let isa_len = isa_bytes.len();
    let isa_addr = p_addr + 4096;
    regions.push(RlcRegion {
        npu_addr: isa_addr,
        size: align_up(isa_len, 4096) as u64,
        kind: 6,
    });
    let boot_bytes =
        program_loader((isa_addr - NPU40_DRAM_BASE_ADDR) as u32, isa_len, false).to_vec();

    let single_loc = |addr: u64| TargetLoc {
        core_id: 1,
        cluster_id: 1,
        mode_mask: 0x00,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr: addr,
    };

    let patches = vec![
        RlcPatch {
            base_addr: in_addr,
            movi_sites: in_movi_sites,
            dma_load_sites: in_dma_sites,
            dma_store_sites: vec![],
        },
        RlcPatch {
            base_addr: out_addr,
            movi_sites: out_movi_sites,
            dma_load_sites: vec![],
            dma_store_sites: out_dma_sites,
        },
        RlcPatch {
            base_addr: p_addr,
            movi_sites: p_movi_sites,
            dma_load_sites: p_dma_sites,
            dma_store_sites: vec![],
        },
    ];
    let boot_patch = RlcPatch {
        base_addr: isa_addr,
        movi_sites: vec![1],
        dma_load_sites: vec![6],
        dma_store_sites: vec![],
    };

    let hwc = [total_blocks as u32, 1, 64];
    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![single_loc(in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: hwc,
        logical_shape: hwc,
        padded_shape: hwc,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![1.0],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(hwc[0], 1, 1, 64)),
    };
    ipt.recompute_checksums();

    let mut opt = ipt.clone();
    opt.name = "output".to_string();
    opt.locs = vec![single_loc(out_addr)];
    opt.recompute_checksums();

    let sim_plan = SimPlan {
        paired_shifts: true,
        in_act_bits: 8,
        out_act_bits: 8,
        input_vid: 0,
        input_vids: Vec::new(),
        output_vid: 1,
        output_vids: vec![1],
        addresses: vec![],
        input_shape: vec![total_blocks, 64],
        input_shapes: Vec::new(),
        output_shape: vec![total_blocks, 64],
        input_scale: 1.0,
        input_scales: Vec::new(),
        output_scale: 1.0,
        params_blob_idx: None,
        lut_blob_idx: None,
        ops: vec![],
    };
    let mma_json = serde_json::json!({
        "info": {
            "infTypeMap": { "sg1": "Deeplearning" },
            "layerOrder": ["sg1"],
            "modelInputList": ["input"],
            "modelOutputList": ["output"],
            "opset": 17,
            "recurrentStates": {},
            "source": "n40c-g2-probe",
            "srcShapeMap": {
                "input": [1, hwc[0], 1, 64],
                "output": [1, hwc[0], 1, 64],
            },
            "projectionName": id,
        },
        "provenance": {
            "compiler": "npu40-open-compiler/n40c",
            "version": "0.1.0",
            "targetDevice": "npu40-r2",
            "sram_tier_bytes": tier_bytes,
            "marker_offsets": marker_offs,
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

    let mut n40 = N40File {
        header: N40Header {
            reserved0: 0,
            format_version: 7,
            target_arch: TARGET_ARCH_NPU40_R2,
            compiler_patch: 0,
            compiler_minor: 1,
            compiler_major: 0,
            flags: 0,
            file_checksum: 0,
            components: vec![
                ComponentRev {
                    name: "npu40-open-compiler".to_string(),
                    git_rev: *b"00000003",
                },
                ComponentRev {
                    name: "n40c-container".to_string(),
                    git_rev: *b"00000003",
                },
            ],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: None,
        bundles: vec![Bundle {
            mta: [0, 0],
            cores: vec![CoreConfig {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x00,
            }],
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs: vec![
                BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], vec![0u8; 4096]),
                BinBlob::new(
                    BlobKind::Instructions,
                    vec![single_loc(isa_addr)],
                    isa_bytes,
                ),
                BinBlob::new(
                    BlobKind::Bootstrap,
                    vec![single_loc(NPU40_IMEM_C0_LOCAL0)],
                    boot_bytes,
                ),
            ],
            rmi: vec![],
            cad: vec![],
            tail: TailSection::V7Rlc(vec![
                RlcGroup {
                    regions: regions.clone(),
                    patches,
                    target_blobs: vec![RlcTargetBlob {
                        blob_addr: isa_addr,
                        blob_slot: 0,
                    }],
                },
                RlcGroup {
                    regions,
                    patches: vec![boot_patch],
                    target_blobs: vec![RlcTargetBlob {
                        blob_addr: NPU40_IMEM_C0_LOCAL0,
                        blob_slot: 0x14,
                    }],
                },
            ]),
        }],
    };
    n40.recompute_checksums();

    G2Probe {
        id: id.to_string(),
        group,
        description: format!(
            "Six-slot ActSRAM (0A..2B) DMA capacity & aliasing probe at {} KiB ({} markers/slot)",
            tier_bytes / 1024,
            blocks_per_slot
        ),
        mode: CoreMode::Single,
        in_act_bits: 8,
        out_act_bits: 8,
        weight_bits: 8,
        m_rows: total_blocks,
        k_dim: 64,
        n_dim: 64,
        act_layout: "SramCapLoopback".to_string(),
        r60: 0,
        r61: 0,
        iters: 1,
        stream_bytes: 0,
        diagnostic,
        n40,
        raw_input,
        raw_expected,
    }
}

/// Build a Single-mode 1-bank pure streaming `u=1` Weight-SRAM DMA bandwidth roofline probe
/// (`buf_bytes` unique DDR weight blob looped `passes` times into Weight SRAM B0/B1 via
/// `32 x 4096 B = 128 KiB` bursts, plus a 64 B ActSRAM loopback sentinel for bit-exact validation).
fn build_dram_bw_single_probe(
    id: &str,
    group: u8,
    buf_bytes: usize,
    passes: u32,
    iters: usize,
) -> G2Probe {
    const CHUNK_BYTES: usize = 128 * 1024;
    assert!(buf_bytes >= CHUNK_BYTES && buf_bytes.is_multiple_of(CHUNK_BYTES));
    let chunks_per_pass = buf_bytes / CHUNK_BYTES;
    let stream_bytes = buf_bytes * (passes as usize);

    let raw_input: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(5).wrapping_add(0x13))
        .collect();
    let raw_expected = raw_input.clone();

    let in_addr = NPU40_DRAM_BASE_ADDR;
    let out_addr = in_addr + 4096;
    let w_addr = out_addr + 4096;
    let p_addr = w_addr + buf_bytes as u64;

    let mut regions = vec![
        RlcRegion {
            npu_addr: in_addr,
            size: 4096,
            kind: 1,
        },
        RlcRegion {
            npu_addr: out_addr,
            size: 4096,
            kind: 2,
        },
        RlcRegion {
            npu_addr: w_addr,
            size: buf_bytes as u64,
            kind: 5,
        },
        RlcRegion {
            npu_addr: p_addr,
            size: 4096,
            kind: 6,
        },
    ];

    let mut insts = Vec::new();
    let mut movi_in = Vec::new();
    let mut load_in = Vec::new();
    let mut movi_out = Vec::new();
    let mut store_out = Vec::new();
    let mut movi_w = Vec::new();
    let mut load_w = Vec::new();
    let mut movi_p = Vec::new();
    let mut load_p = Vec::new();

    emit_prologue(&mut insts, StartUp::None);

    // Cold 4096 B Param SRAM page load (N40v7 Single compliance).
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(22, SRAM_PARAM_BASE));
    movi_p.push(insts.len() as u32);
    insts.push(Instruction::movi(
        44,
        (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi_pair(7, 6, 1, 4096));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD,
        DEP_DMA_SYS_LOAD,
    ));
    load_p.push(insts.len() as u32);
    insts.push(Instruction::dma_load_1d(44, 22, 7, 6));

    // Stream `passes * buf_bytes` from Bank 0 into Weight SRAM B0/B1 (`32 x 4096 B` bursts).
    let w_bank_src = ((w_addr >> 32) & 0xf) as u8;
    movi_w.push(insts.len() as u32);
    insts.push(Instruction::movi(
        30,
        (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi_pair(41, 42, 32, 4096));
    insts.push(Instruction::movi(5, 0));
    insts.push(Instruction::movi(45, passes));
    let loop_pc = (insts.len() * 8) as u32;
    insts.push(Instruction::mov_reg(34, 30));
    for ci in 0..chunks_per_pass {
        let dst = if ci % 2 == 0 {
            SRAM_WEIGHT_B0
        } else {
            SRAM_WEIGHT_B1
        };
        insts.push(Instruction::movi(43, dst));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_DMA_SYS_LOAD,
        ));
        load_w.push(insts.len() as u32);
        insts.push(Instruction::dma_load_1d_bank(34, 43, 41, 42, w_bank_src));
        insts.push(Instruction::alu_add_imm(34, 34, CHUNK_BYTES as u32));
    }
    insts.push(Instruction::alu_add_imm(5, 5, 1));
    insts.push(Instruction::branch_lt(5, 45, loop_pc));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD,
        DEP_DMA_SYS_LOAD,
    ));
    insts.push(Instruction::dma_sync(1));

    // 64 B ActSRAM loopback sentinel (verifies clean execution end-to-end).
    insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
    insts.push(Instruction::movi(39, u32::from(DEP_DMA_STORE)));
    insts.push(Instruction::movi(38, 64));
    insts.push(Instruction::movi(43, SRAM_ACT_1A));
    movi_in.push(insts.len() as u32);
    insts.push(Instruction::movi(
        46,
        (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
    insts.push(Instruction::movi(54, SRAM_ACT_1A));
    insts.push(Instruction::movi(56, 64));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_ACT_LOAD | DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
    ));
    load_in.push(insts.len() as u32);
    insts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));

    movi_out.push(insts.len() as u32);
    insts.push(Instruction::movi(
        47,
        (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0xe, 0, 39, 0, 43, 38));
    insts.push(Instruction::movi(54, SRAM_ACT_1A));
    insts.push(Instruction::movi(56, 64));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_DMA_STORE,
    ));
    store_out.push(insts.len() as u32);
    insts.push(Instruction::dma_store_1d_contig(43, 38, 47));

    emit_epilogue(&mut insts);

    let isa_bytes = encode_stream(&insts);
    let isa_len = isa_bytes.len();
    let isa_addr = p_addr + 4096;
    regions.push(RlcRegion {
        npu_addr: isa_addr,
        size: align_up(isa_len, 4096) as u64,
        kind: 6,
    });
    let boot_bytes =
        program_loader((isa_addr - NPU40_DRAM_BASE_ADDR) as u32, isa_len, false).to_vec();

    let mut w_blob = vec![0u8; buf_bytes];
    for (idx, b) in w_blob.iter_mut().step_by(4096).enumerate() {
        *b = ((idx * 7 + 1) & 0xff) as u8;
    }

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![single_core_loc(in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: [1, 1, 64],
        logical_shape: [1, 1, 64],
        padded_shape: [1, 1, 64],
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![1.0],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(1, 1, 1, 64)),
    };
    ipt.recompute_checksums();
    let mut opt = ipt.clone();
    opt.name = "output".to_string();
    opt.locs = vec![single_core_loc(out_addr)];
    opt.recompute_checksums();

    let mma_json = serde_json::json!({
        "info": {
            "infTypeMap": { "sg1": "Deeplearning" },
            "layerOrder": ["sg1"],
            "modelInputList": ["input"],
            "modelOutputList": ["output"],
            "opset": 17,
            "recurrentStates": {},
            "source": "n40c-probe-g2-bw",
            "srcShapeMap": {
                "input": [1, 1, 1, 64],
                "output": [1, 1, 1, 64],
            },
            "projectionName": id,
        },
        "provenance": {
            "compiler": "npu40-open-compiler/n40c",
            "version": "0.1.0",
            "targetDevice": "npu40-r2",
            "stream_bytes": stream_bytes,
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
        "n40c_sim": SimPlan {
            paired_shifts: true,
            in_act_bits: 8,
            out_act_bits: 8,
            input_vid: 0,
            input_vids: Vec::new(),
            output_vid: 1,
            output_vids: vec![1],
            addresses: vec![],
            input_shape: vec![1, 64],
            input_shapes: Vec::new(),
            output_shape: vec![1, 64],
            input_scale: 1.0,
            input_scales: Vec::new(),
            output_scale: 1.0,
            params_blob_idx: Some(1),
            lut_blob_idx: None,
            ops: vec![],
        },
    });

    let mut n40 = N40File {
        header: N40Header {
            reserved0: 0,
            format_version: 7,
            target_arch: TARGET_ARCH_NPU40_R2,
            compiler_patch: 0,
            compiler_minor: 1,
            compiler_major: 0,
            flags: 0,
            file_checksum: 0,
            components: vec![
                ComponentRev {
                    name: "npu40-open-compiler".to_string(),
                    git_rev: *b"00000003",
                },
                ComponentRev {
                    name: "n40c-container".to_string(),
                    git_rev: *b"00000003",
                },
            ],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: None,
        bundles: vec![Bundle {
            mta: [0, 0],
            cores: vec![CoreConfig {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x00,
            }],
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs: vec![
                BinBlob::new(BlobKind::Weights, vec![single_core_loc(w_addr)], w_blob),
                BinBlob::new(
                    BlobKind::Params,
                    vec![single_core_loc(p_addr)],
                    vec![0u8; 4096],
                ),
                BinBlob::new(
                    BlobKind::Instructions,
                    vec![single_core_loc(isa_addr)],
                    isa_bytes,
                ),
                BinBlob::new(
                    BlobKind::Bootstrap,
                    vec![single_core_loc(NPU40_IMEM_C0_LOCAL0)],
                    boot_bytes,
                ),
            ],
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
            tail: TailSection::V7Rlc(vec![
                RlcGroup {
                    regions: regions.clone(),
                    patches: vec![
                        RlcPatch {
                            base_addr: in_addr,
                            movi_sites: movi_in,
                            dma_load_sites: load_in,
                            dma_store_sites: vec![],
                        },
                        RlcPatch {
                            base_addr: out_addr,
                            movi_sites: movi_out,
                            dma_load_sites: vec![],
                            dma_store_sites: store_out,
                        },
                        RlcPatch {
                            base_addr: w_addr,
                            movi_sites: movi_w,
                            dma_load_sites: load_w,
                            dma_store_sites: vec![],
                        },
                        RlcPatch {
                            base_addr: p_addr,
                            movi_sites: movi_p,
                            dma_load_sites: load_p,
                            dma_store_sites: vec![],
                        },
                    ],
                    target_blobs: vec![RlcTargetBlob {
                        blob_addr: isa_addr,
                        blob_slot: 0,
                    }],
                },
                RlcGroup {
                    regions,
                    patches: vec![RlcPatch {
                        base_addr: isa_addr,
                        movi_sites: vec![1],
                        dma_load_sites: vec![6],
                        dma_store_sites: vec![],
                    }],
                    target_blobs: vec![RlcTargetBlob {
                        blob_addr: NPU40_IMEM_C0_LOCAL0,
                        blob_slot: 0x14,
                    }],
                },
            ]),
        }],
    };
    n40.recompute_checksums();

    G2Probe {
        id: id.to_string(),
        group,
        description: format!(
            "Single 1-bank pure u=1 Weight-SRAM streaming DMA roofline ({} MiB = {}x{} MiB)",
            stream_bytes / (1024 * 1024),
            passes,
            buf_bytes / (1024 * 1024)
        ),
        mode: CoreMode::Single,
        in_act_bits: 8,
        out_act_bits: 8,
        weight_bits: 8,
        m_rows: 1,
        k_dim: 64,
        n_dim: 64,
        act_layout: "DramBwStream".to_string(),
        r60: 0,
        r61: 0,
        iters,
        stream_bytes,
        diagnostic: false,
        n40,
        raw_input,
        raw_expected,
    }
}

/// Build a 4-bank `Global8` (all 8 local cores, 2 cores/bank across banks `0..4`) pure streaming
/// `u=1` Weight-SRAM DMA bandwidth roofline probe (`per_core_bytes` unique DDR weight slice per
/// core looped `passes` times via `32 x 4096 B = 128 KiB` bursts, plus 8 x 64 B ActSRAM loopback
/// sentinels for 512 B bit-exact validation).
fn build_dram_bw_global8_probe(
    id: &str,
    group: u8,
    per_core_bytes: usize,
    passes: u32,
    iters: usize,
) -> G2Probe {
    const CHUNK_BYTES: usize = 128 * 1024;
    assert!(per_core_bytes >= CHUNK_BYTES && per_core_bytes.is_multiple_of(CHUNK_BYTES));
    let chunks_per_pass = per_core_bytes / CHUNK_BYTES;
    let per_bank_bytes = per_core_bytes * 2;
    let stream_bytes = per_core_bytes * 8 * (passes as usize);

    let raw_input: Vec<u8> = (0..512usize)
        .map(|i| ((i * 11 + 0x25) & 0xff) as u8)
        .collect();
    let raw_expected = raw_input.clone();

    let in_addr = NPU40_DRAM_BASE_ADDR;
    let out_addr = in_addr + 4096;
    let mut bank0_cursor = out_addr + 4096;
    let w_bank_addrs: [u64; 4] = [
        bank0_cursor,
        NPU40_DRAM_BASE_ADDR + (1u64 << 32),
        NPU40_DRAM_BASE_ADDR + (2u64 << 32),
        NPU40_DRAM_BASE_ADDR + (3u64 << 32),
    ];
    bank0_cursor += per_bank_bytes as u64;

    let mut regions = vec![
        RlcRegion {
            npu_addr: in_addr,
            size: 4096,
            kind: 1,
        },
        RlcRegion {
            npu_addr: out_addr,
            size: 4096,
            kind: 2,
        },
    ];
    for &wa in &w_bank_addrs {
        regions.push(RlcRegion {
            npu_addr: wa,
            size: per_bank_bytes as u64,
            kind: 5,
        });
    }

    let mode_mask = 0x04u32;
    let isa_slot = mode_mask;
    let boot_slot = 0x10 | mode_mask;
    let mut core_cfgs = Vec::with_capacity(10);
    let mut bin_blobs: Vec<BinBlob> = Vec::new();
    let mut exec_entries: Vec<(Vec<RlcPatch>, u64, u32)> = Vec::new();

    for (b, &wa) in w_bank_addrs.iter().enumerate() {
        let mut w_blob = vec![0u8; per_bank_bytes];
        for (idx, byte) in w_blob.iter_mut().step_by(4096).enumerate() {
            *byte = (((b + 1) * 29 + idx * 5) & 0xff) as u8;
        }
        bin_blobs.push(BinBlob::new(
            BlobKind::Weights,
            vec![global_core_loc(1, mode_mask, wa)],
            w_blob,
        ));
    }

    for cl in 0..2usize {
        let cluster_id = (cl + 1) as u16;
        core_cfgs.extend_from_slice(&global_cluster_core_cfgs(cluster_id, mode_mask));
        let boot_imem = if cl == 0 {
            NPU40_IMEM_C0_GLOBAL
        } else {
            NPU40_IMEM_C1_GLOBAL
        };

        let mut raw_locals: Vec<(Vec<Instruction>, Vec<RlcPatch>)> = Vec::with_capacity(4);
        for c in 0..4usize {
            let slice_idx = cl * 4 + c;
            let w_bank = slice_idx / 2;
            let core_w_addr = w_bank_addrs[w_bank];
            let w_bank_src = ((core_w_addr >> 32) & 0xf) as u8;
            let w_byte_off = ((slice_idx % 2) * per_core_bytes) as u32;
            let io_off = (slice_idx * 64) as u32;

            let mut linsts = Vec::new();
            let mut movi_in = Vec::new();
            let mut load_in = Vec::new();
            let mut movi_out = Vec::new();
            let mut store_out = Vec::new();
            let mut movi_w = Vec::new();
            let mut load_w = Vec::new();

            emit_global_local_prologue(&mut linsts, StartUp::None);

            // Stream `passes * per_core_bytes` from `w_bank` into Weight SRAM B0/B1.
            movi_w.push(linsts.len() as u32);
            linsts.push(Instruction::movi(30, (core_w_addr & 0xffff_ffff) as u32));
            if w_byte_off > 0 {
                linsts.push(Instruction::alu_add_imm(30, 30, w_byte_off));
            }
            linsts.push(Instruction::movi_pair(41, 42, 32, 4096));
            linsts.push(Instruction::movi(5, 0));
            linsts.push(Instruction::movi(45, passes));
            let loop_pc = (linsts.len() * 8) as u32;
            linsts.push(Instruction::mov_reg(34, 30));
            for ci in 0..chunks_per_pass {
                let dst = if ci % 2 == 0 {
                    SRAM_WEIGHT_B0
                } else {
                    SRAM_WEIGHT_B1
                };
                linsts.push(Instruction::movi(43, dst));
                linsts.push(Instruction::dep_first(
                    0x0,
                    0,
                    0x0800 | DEP_DMA_SYS_LOAD,
                    DEP_DMA_SYS_LOAD,
                ));
                load_w.push(linsts.len() as u32);
                linsts.push(Instruction::dma_load_1d_bank(34, 43, 41, 42, w_bank_src));
                linsts.push(Instruction::global_barrier(0, 0x0840, 0x0840));
                linsts.push(Instruction::dep_first(
                    0x0,
                    0,
                    DEP_DMA_SYS_LOAD,
                    0x0800 | DEP_DMA_SYS_LOAD,
                ));
                linsts.push(Instruction::dma_sync(1));
                linsts.push(Instruction::alu_add_imm(34, 34, CHUNK_BYTES as u32));
            }
            linsts.push(Instruction::alu_add_imm(5, 5, 1));
            linsts.push(Instruction::branch_lt(5, 45, loop_pc));

            // 64 B per-core ActSRAM loopback sentinel (`in[slice*64..+64] -> out[slice*64..+64]`).
            linsts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
            linsts.push(Instruction::movi(39, u32::from(DEP_DMA_STORE)));
            linsts.push(Instruction::movi(38, 64));
            linsts.push(Instruction::movi(43, SRAM_ACT_1A));
            movi_in.push(linsts.len() as u32);
            linsts.push(Instruction::movi(
                46,
                (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + io_off,
            ));
            linsts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
            linsts.push(Instruction::movi(54, SRAM_ACT_1A));
            linsts.push(Instruction::movi(56, 64));
            linsts.push(Instruction::movi(62, 0));
            linsts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_DMA_ACT_LOAD | DEP_DMA_STORE,
                DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
            ));
            load_in.push(linsts.len() as u32);
            linsts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));

            movi_out.push(linsts.len() as u32);
            linsts.push(Instruction::movi(
                47,
                (out_addr - NPU40_DRAM_BASE_ADDR) as u32 + io_off,
            ));
            linsts.push(Instruction::sram_region(0xe, 0, 39, 0, 43, 38));
            linsts.push(Instruction::movi(54, SRAM_ACT_1A));
            linsts.push(Instruction::movi(56, 64));
            linsts.push(Instruction::movi(62, 0));
            linsts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_DMA_STORE,
                DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_DMA_STORE,
            ));
            store_out.push(linsts.len() as u32);
            linsts.push(Instruction::dma_store_1d_contig(43, 38, 47));

            emit_global_local_epilogue(&mut linsts, false);

            let patches = vec![
                RlcPatch {
                    base_addr: in_addr,
                    movi_sites: movi_in,
                    dma_load_sites: load_in,
                    dma_store_sites: vec![],
                },
                RlcPatch {
                    base_addr: out_addr,
                    movi_sites: movi_out,
                    dma_load_sites: vec![],
                    dma_store_sites: store_out,
                },
                RlcPatch {
                    base_addr: core_w_addr,
                    movi_sites: movi_w,
                    dma_load_sites: load_w,
                    dma_store_sites: vec![],
                },
            ];
            raw_locals.push((linsts, patches));
        }

        let raw_max_bytes = raw_locals
            .iter()
            .map(|(ins, _)| ins.len() * 8)
            .max()
            .unwrap_or(4096);
        let common_len = align_up(raw_max_bytes.max(4096), 4096);
        let mut local_addrs = [0u64; 4];
        for (c, (mut linsts, lp)) in raw_locals.into_iter().enumerate() {
            while linsts.len() * 8 < common_len {
                linsts.push(Instruction::zero_pad());
            }
            let lbytes = encode_stream(&linsts);
            let laddr = bank0_cursor;
            bank0_cursor += common_len as u64;
            regions.push(RlcRegion {
                npu_addr: laddr,
                size: common_len as u64,
                kind: 6,
            });
            local_addrs[c] = laddr;
            bin_blobs.push(BinBlob::new(
                BlobKind::Instructions,
                vec![global_core_loc(1, mode_mask, laddr)],
                lbytes,
            ));
            exec_entries.push((lp, laddr, isa_slot));
        }

        let (ginsts, gpatches) = emit_global_controller_stream(&local_addrs, common_len, true, cl);
        let gbytes = encode_stream(&ginsts);
        let glen = gbytes.len();
        let gpad = align_up(glen, 4096);
        let gaddr = bank0_cursor;
        bank0_cursor += gpad as u64;
        regions.push(RlcRegion {
            npu_addr: gaddr,
            size: gpad as u64,
            kind: 6,
        });
        bin_blobs.push(BinBlob::new(
            BlobKind::Instructions,
            vec![global_core_loc(1, mode_mask, gaddr)],
            gbytes,
        ));
        exec_entries.push((gpatches, gaddr, isa_slot));

        let boot_bytes = program_loader((gaddr - NPU40_DRAM_BASE_ADDR) as u32, glen, true).to_vec();
        let boot_patch = RlcPatch {
            base_addr: gaddr,
            movi_sites: vec![1],
            dma_load_sites: vec![6],
            dma_store_sites: vec![],
        };
        bin_blobs.push(BinBlob::new(
            BlobKind::Bootstrap,
            vec![global_core_loc(1, mode_mask, boot_imem)],
            boot_bytes,
        ));
        exec_entries.push((vec![boot_patch], boot_imem, boot_slot));
    }

    let rlc_groups: Vec<RlcGroup> = exec_entries
        .into_iter()
        .map(|(patches, blob_addr, blob_slot)| RlcGroup {
            regions: regions.clone(),
            patches,
            target_blobs: vec![RlcTargetBlob {
                blob_addr,
                blob_slot,
            }],
        })
        .collect();

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![global_core_loc(1, mode_mask, in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: [1, 8, 64],
        logical_shape: [1, 8, 64],
        padded_shape: [1, 8, 64],
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![1.0],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(1, 8, 8, 64)),
    };
    ipt.recompute_checksums();
    let mut opt = ipt.clone();
    opt.name = "output".to_string();
    opt.locs = vec![global_core_loc(1, mode_mask, out_addr)];
    opt.recompute_checksums();

    let mma_json = serde_json::json!({
        "info": {
            "infTypeMap": { "sg1": "Deeplearning" },
            "layerOrder": ["sg1"],
            "modelInputList": ["input"],
            "modelOutputList": ["output"],
            "opset": 17,
            "recurrentStates": {},
            "source": "n40c-probe-g2-bw",
            "srcShapeMap": {
                "input": [1, 1, 8, 64],
                "output": [1, 1, 8, 64],
            },
            "projectionName": id,
        },
        "provenance": {
            "compiler": "npu40-open-compiler/n40c",
            "version": "0.1.0",
            "targetDevice": "npu40-r2",
            "stream_bytes": stream_bytes,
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
        "n40c_sim": SimPlan {
            paired_shifts: true,
            in_act_bits: 8,
            out_act_bits: 8,
            input_vid: 0,
            input_vids: Vec::new(),
            output_vid: 1,
            output_vids: vec![1],
            addresses: vec![],
            input_shape: vec![8, 64],
            input_shapes: Vec::new(),
            output_shape: vec![8, 64],
            input_scale: 1.0,
            input_scales: Vec::new(),
            output_scale: 1.0,
            params_blob_idx: None,
            lut_blob_idx: None,
            ops: vec![],
        },
    });

    let mut n40 = N40File {
        header: N40Header {
            reserved0: 0,
            format_version: 7,
            target_arch: TARGET_ARCH_NPU40_R2,
            compiler_patch: 0,
            compiler_minor: 1,
            compiler_major: 0,
            flags: 0,
            file_checksum: 0,
            components: vec![
                ComponentRev {
                    name: "npu40-open-compiler".to_string(),
                    git_rev: *b"00000003",
                },
                ComponentRev {
                    name: "n40c-container".to_string(),
                    git_rev: *b"00000003",
                },
            ],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: None,
        bundles: vec![Bundle {
            mta: [0, 0],
            cores: core_cfgs,
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs: bin_blobs,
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
    n40.recompute_checksums();

    G2Probe {
        id: id.to_string(),
        group,
        description: format!(
            "Global8 4-bank pure u=1 Weight-SRAM streaming DMA roofline ({} MiB = 8 cores x {}x{} MiB)",
            stream_bytes / (1024 * 1024),
            passes,
            per_core_bytes / (1024 * 1024)
        ),
        mode: CoreMode::Global8,
        in_act_bits: 8,
        out_act_bits: 8,
        weight_bits: 8,
        m_rows: 8,
        k_dim: 64,
        n_dim: 64,
        act_layout: "DramBwStream".to_string(),
        r60: 0,
        r61: 0,
        iters,
        stream_bytes,
        diagnostic: false,
        n40,
        raw_input,
        raw_expected,
    }
}

/// Build the `g2_19a` probe verifying that `M=128, K=2048` A16/O16 preserves exact
/// decode (`M=1`) `i30` accumulator saturation order (`0,2,...,30` before `1,3,...,31` -> `8943`).
fn build_a16_saturation_order_probe() -> G2Probe {
    let (m_rows, k_dim, n_dim) = (128usize, 2048usize, 64usize);
    let k_tiles = k_dim / 64;
    let mut w_q = vec![0i8; n_dim * k_dim];
    for c in 0..64 {
        w_q[c] = 127; // tile 0
        w_q[64 + c] = -127; // tile 1
        w_q[2 * 64 + c] = 127; // tile 2
        w_q[30 * 64 + c] = 127; // tile 30
    }
    let w_scales = vec![1.0f32; n_dim];
    let out_scales = vec![32768.0f32; n_dim];
    let knobs = Npu40GemmIsaKnobs::default().with_act_bits(16, 16);
    let spec = Npu40GemmSpec {
        name: "g2_19a_a16_o16_m128_k2048_sat_order",
        m: m_rows,
        k: k_dim,
        n: n_dim,
        bits: 8,
        w_q: &w_q,
        w_scales: &w_scales,
        bias: None,
        in_scale: 1.0,
        out_scale: 32768.0,
        out_scales: Some(&out_scales),
        core_mode: CoreMode::Single,
        n40_version: 7,
        knobs,
    };
    let n40 = compile_npu40_gemm_batched(&spec, &BatchedGemmKnobs::default())
        .expect("compile g2_19a sat_order probe");

    let (hi30k, lo30k) = encode_a16_s8s8_lane(30_000);
    let row_in = k_tiles * 128;
    let mut one_row = vec![0u8; row_in];
    for kt in [0usize, 1, 2, 30] {
        for c in 0..64 {
            one_row[kt * 128 + c] = hi30k as u8;
            one_row[kt * 128 + 64 + c] = lo30k as u8;
        }
    }
    let mut raw_in_rm = Vec::with_capacity(m_rows * row_in);
    for _ in 0..m_rows {
        raw_in_rm.extend_from_slice(&one_row);
    }
    let raw_input =
        pack_batched_activations_planar_tile_major(&raw_in_rm, m_rows, k_tiles, true, 32);

    let (hi_exp, lo_exp) = encode_a16_s8s8_lane(8943);
    let mut raw_expected = vec![0u8; m_rows * 128];
    for r in 0..m_rows {
        raw_expected[r * 64] = hi_exp as u8;
        raw_expected[m_rows * 64 + r * 64] = lo_exp as u8;
    }

    G2Probe {
        id: "g2_19a_a16_o16_m128_k2048_sat_order".to_string(),
        group: 3,
        description: "Single W8 A16->O16 M=128 K=2048 N=64 saturating i30 reduction-order parity with decode (8943)".to_string(),
        mode: CoreMode::Single,
        in_act_bits: 16,
        out_act_bits: 16,
        weight_bits: 8,
        m_rows,
        k_dim,
        n_dim,
        act_layout: format!("{:?}", BatchedActLayout::PlanarTileMajor),
        r60: (m_rows * 64) as u32,
        r61: (m_rows * 64) as u32,
        iters: 10,
        stream_bytes: k_tiles * 4096,
        diagnostic: false,
        n40,
        raw_input,
        raw_expected,
    }
}

/// Build an O8 partial-output-tile probe (`Single W8 M=4 K=64 N=65 O8`) verifying full
/// padded planar readback of all 4 rows on the last channel (`[1, 2, 3, 4]`).
fn build_o8_partial_tile_probe(id: &str, in_act_bits: u8) -> G2Probe {
    let (m_rows, k_dim, n_dim) = (4usize, 64usize, 65usize);
    let oc_tiles = n_dim.div_ceil(64);
    let mut w_q = vec![0i8; n_dim * k_dim];
    w_q[64 * k_dim] = 1; // W[64, 0] = 1 (tile 1, lane 0)
    let w_scales = vec![1.0f32; n_dim];
    let out_scales = vec![1.0f32; n_dim];
    let knobs = Npu40GemmIsaKnobs::default().with_act_bits(in_act_bits, 8);
    let spec = Npu40GemmSpec {
        name: id,
        m: m_rows,
        k: k_dim,
        n: n_dim,
        bits: 8,
        w_q: &w_q,
        w_scales: &w_scales,
        bias: None,
        in_scale: 1.0,
        out_scale: 1.0,
        out_scales: Some(&out_scales),
        core_mode: CoreMode::Single,
        n40_version: 7,
        knobs,
    };
    let n40 = compile_npu40_gemm_batched(&spec, &BatchedGemmKnobs::default())
        .expect("compile o8 partial tile probe");

    let row_in = if in_act_bits == 16 { 128 } else { 64 };
    let mut raw_in_rm = vec![0u8; m_rows * row_in];
    for r in 0..m_rows {
        let v = (r + 1) as i32;
        if in_act_bits == 16 {
            let (hi, lo) = encode_a16_s8s8_lane(v);
            raw_in_rm[r * row_in] = hi as u8;
            raw_in_rm[r * row_in + 64] = lo as u8;
        } else {
            raw_in_rm[r * row_in] = v as u8;
        }
    }
    let raw_input =
        pack_batched_activations_planar_tile_major(&raw_in_rm, m_rows, 1, in_act_bits == 16, 32);
    let mut raw_expected = vec![0u8; m_rows * oc_tiles * 64];
    for r in 0..m_rows {
        raw_expected[m_rows * 64 + r * 64] = (r + 1) as u8;
    }

    G2Probe {
        id: id.to_string(),
        group: 3,
        description: format!(
            "Single W8 A{in_act_bits}->O8 M=4 K=64 N=65 partial output tile padded planar readback"
        ),
        mode: CoreMode::Single,
        in_act_bits,
        out_act_bits: 8,
        weight_bits: 8,
        m_rows,
        k_dim,
        n_dim,
        act_layout: format!("{:?}", BatchedActLayout::PlanarTileMajor),
        r60: (m_rows * 64) as u32,
        r61: (m_rows * 64) as u32,
        iters: 10,
        stream_bytes: oc_tiles * 4096,
        diagnostic: false,
        n40,
        raw_input,
        raw_expected,
    }
}

/// Generate the Phase G2.0-r3 verification suite (34 non-diagnostic carriers):
/// - Group 0 (10): Single-tile `A8->O8`, `A16->O16`, `A8->O16`, `A16->O8` (`M=4..64`, `r60=M*64`, `r63=(out16?M:0)<<16|(in16?M:0)`)
/// - Group 1 (8): Dual-bank multi-K (`K=128,192,256,4096`), `M=128`, W4, multi-OC (`N=256`), and K-chunk ActSRAM reload (`K=6144 > 128 KiB/slot`)
/// - Group 2 (8): 4-bank `Global8` A8/A16/W4 `M=1/32/64` speedup, K-chunk reload (`M=64 K=4096`, `M=32 K=6144 N=512/1024`), and LLM shape (`M=32 K=2048 N=2048`)
/// - Group 3 (8): Exact `64 KiB`/`128 KiB` ActSRAM ceiling + `16 MiB` Global8 M=1 GEMM, `64 MiB` 4-bank Global8 pure DMA roofline, `16 MiB` 1-bank Single pure DMA roofline, `M=128 K=2048` A16 `i30` saturation-order parity, and `M=4 N=65` O8 partial-tile readback (`A8->O8` & `A16->O8`).
pub fn generate_g2_probe_suite() -> Vec<G2Probe> {
    vec![
        // --- Group 0: Single-tile batched A8/A16/O8/O16 M=4..64 ---
        build_batched_gemm_probe(
            "g2_01_s_a8_m4_k64_n64",
            0,
            "Single W8 A8->O8 M=4 K=64 N=64 (r60=r61=256, r63=0)",
            CoreMode::Single,
            8,
            8,
            8,
            4,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_02_s_a8_m16_k64_n64",
            0,
            "Single W8 A8->O8 M=16 K=64 N=64 (r60=r61=1024, r63=0)",
            CoreMode::Single,
            8,
            8,
            8,
            16,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_03_s_a8_m32_k64_n64",
            0,
            "Single W8 A8->O8 M=32 K=64 N=64 (r60=r61=2048, r63=0)",
            CoreMode::Single,
            8,
            8,
            8,
            32,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_04_s_a8_m64_k64_n64",
            0,
            "Single W8 A8->O8 M=64 K=64 N=64 (r60=r61=4096, r63=0)",
            CoreMode::Single,
            8,
            8,
            8,
            64,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_05_s_a16_m4_k64_n64",
            0,
            "Single W8 A16->O16 M=4 K=64 N=64 planar (r60=256, r63=0x00040004)",
            CoreMode::Single,
            16,
            16,
            8,
            4,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_06_s_a16_m16_k64_n64",
            0,
            "Single W8 A16->O16 M=16 K=64 N=64 planar (r60=1024, r63=0x00100010)",
            CoreMode::Single,
            16,
            16,
            8,
            16,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_07_s_a16_m32_k64_n64",
            0,
            "Single W8 A16->O16 M=32 K=64 N=64 planar (r60=2048, r63=0x00200020)",
            CoreMode::Single,
            16,
            16,
            8,
            32,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_08_s_a16_m64_k64_n64",
            0,
            "Single W8 A16->O16 M=64 K=64 N=64 planar 8 KiB I/O (r60=4096, r63=0x00400040)",
            CoreMode::Single,
            16,
            16,
            8,
            64,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_09a_s_a8o16_m16_k64_n64",
            0,
            "Single W8 A8->O16 M=16 K=64 N=64 mixed width (r60=1024, r63=0x00100000)",
            CoreMode::Single,
            8,
            16,
            8,
            16,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_09b_s_a16o8_m16_k64_n64",
            0,
            "Single W8 A16->O8 M=16 K=64 N=64 mixed width (r60=1024, r63=0x00000010)",
            CoreMode::Single,
            16,
            8,
            8,
            16,
            64,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        // --- Group 1: Dual-bank multi-K, odd K, W4, M=128, multi-OC, and K-chunk ActSRAM reload ---
        build_batched_gemm_probe(
            "g2_10_s_a16_m16_k128_n64",
            1,
            "Single W8 A16->O16 M=16 K=128 N=64 dual-bank planar",
            CoreMode::Single,
            16,
            16,
            8,
            16,
            128,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_11_s_a16_m32_k256_n64",
            1,
            "Single W8 A16->O16 M=32 K=256 N=64 dual-bank planar (r60=2048, r63=0x00200020)",
            CoreMode::Single,
            16,
            16,
            8,
            32,
            256,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_11b_s_a16_m32_k192_n64",
            1,
            "Single W8 A16->O16 M=32 K=192 N=64 odd k_tiles=3 (even=2, odd=1)",
            CoreMode::Single,
            16,
            16,
            8,
            32,
            192,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_12_s_a16_m16_k4096_n64",
            1,
            "Single W8 A16->O16 M=16 K=4096 N=64 2-super-chunk resident (64 KiB/slot)",
            CoreMode::Single,
            16,
            16,
            8,
            16,
            4096,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_12b_s_a16_m128_k256_n64",
            1,
            "Single W8 A16->O16 M=128 K=256 N=64 wide-batch (r60=8192, r63=0x00800080)",
            CoreMode::Single,
            16,
            16,
            8,
            128,
            256,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_12c_s_w4a16_m32_k4096_n64",
            1,
            "Single W4 A16->O16 M=32 K=4096 N=64 exact 128 KiB/slot resident",
            CoreMode::Single,
            16,
            16,
            4,
            32,
            4096,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_12d_s_a16_m32_k6144_n64_kreload",
            1,
            "Single W8 A16->O16 M=32 K=6144 N=64 K-chunk ActSRAM reload (192 KiB > 128 KiB)",
            CoreMode::Single,
            16,
            16,
            8,
            32,
            6144,
            64,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        build_batched_gemm_probe(
            "g2_12e_s_a16_m32_k256_n256",
            1,
            "Single W8 A16->O16 M=32 K=256 N=256 multi-OC ping-pong (4 OC tiles)",
            CoreMode::Single,
            16,
            16,
            8,
            32,
            256,
            256,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            1,
            false,
        ),
        // --- Group 2: 4-bank Global8 A8/A16/W4, speedup, K-reload, and multi-OC LLM shapes ---
        build_batched_gemm_probe(
            "g2_13_g8_a8_m32_k2048_n512",
            2,
            "Global8 W8 A8->O8 M=32 K=2048 N=512 4-bank TileMajor (r60=2048, r63=0)",
            CoreMode::Global8,
            8,
            8,
            8,
            32,
            2048,
            512,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            5,
            false,
        ),
        build_batched_gemm_probe(
            "g2_14_g8_a16_m1_k4096_n512",
            2,
            "Global8 W8 A16->O16 M=1 K=4096 N=512 matched timing baseline",
            CoreMode::Global8,
            16,
            16,
            8,
            1,
            4096,
            512,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            20,
            false,
        ),
        build_batched_gemm_probe(
            "g2_15_g8_a16_m32_k4096_n512",
            2,
            "Global8 W8 A16->O16 M=32 K=4096 N=512 resident exact 128 KiB/slot",
            CoreMode::Global8,
            16,
            16,
            8,
            32,
            4096,
            512,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            10,
            false,
        ),
        build_batched_gemm_probe(
            "g2_15b_g8_w4a16_m32_k4096_n512",
            2,
            "Global8 W4 A16->O16 M=32 K=4096 N=512 resident exact 128 KiB/slot",
            CoreMode::Global8,
            16,
            16,
            4,
            32,
            4096,
            512,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            10,
            false,
        ),
        build_batched_gemm_probe(
            "g2_16_g8_a16_m64_k4096_n512",
            2,
            "Global8 W8 A16->O16 M=64 K=4096 N=512 K-chunk reload (2x128 KiB/slot)",
            CoreMode::Global8,
            16,
            16,
            8,
            64,
            4096,
            512,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            10,
            false,
        ),
        build_batched_gemm_probe(
            "g2_16b_g8_a16_m32_k6144_n512",
            2,
            "Global8 W8 A16->O16 M=32 K=6144 N=512 Qwen3-1.7B down_proj K-reload",
            CoreMode::Global8,
            16,
            16,
            8,
            32,
            6144,
            512,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            10,
            false,
        ),
        build_batched_gemm_probe(
            "g2_16c_g8_a16_m32_k6144_n1024",
            2,
            "Global8 W8 A16->O16 M=32 K=6144 N=1024 multi-OC (2/core) K-reload",
            CoreMode::Global8,
            16,
            16,
            8,
            32,
            6144,
            1024,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            5,
            false,
        ),
        build_batched_gemm_probe(
            "g2_16d_g8_a16_m32_k2048_n2048",
            2,
            "Global8 W8 A16->O16 M=32 K=2048 N=2048 LLM Q/O/G projection shape (4 OC/core)",
            CoreMode::Global8,
            16,
            16,
            8,
            32,
            2048,
            2048,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            10,
            false,
        ),
        // --- Group 3: Exact ActSRAM 128 KiB boundary + DRAM streaming bandwidth roofline ---
        build_sram_capacity_probe("g2_17a_sram_cap_64k", 3, 64 * 1024, false),
        build_sram_capacity_probe("g2_17b_sram_cap_128k", 3, 128 * 1024, false),
        build_batched_gemm_probe(
            "g2_18a_bw_g8_gemm_m1_16m",
            3,
            "Global8 W8 A16->O16 M=1 K=4096 N=4096 16 MiB weight-streaming GEMM roofline",
            CoreMode::Global8,
            16,
            16,
            8,
            1,
            4096,
            4096,
            BatchedActLayout::PlanarTileMajor,
            None,
            None,
            10,
            false,
        ),
        build_dram_bw_global8_probe("g2_18b_bw_g8_dma_4bank_64m", 3, 2 * 1024 * 1024, 4, 10),
        build_dram_bw_single_probe("g2_18c_bw_s_dma_1bank_16m", 3, 2 * 1024 * 1024, 8, 10),
        build_a16_saturation_order_probe(),
        build_o8_partial_tile_probe("g2_19b_w8a8_o8_m4_n65_partial", 8),
        build_o8_partial_tile_probe("g2_19c_w8a16_o8_m4_n65_partial", 16),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probes_p2::{verify_global_cluster_contract, verify_probe_scoreboard};

    #[test]
    fn g2_r2_all_34_probes_pass_fifo_scoreboard_cold_and_warm() {
        let probes = generate_g2_probe_suite();
        assert_eq!(probes.len(), 34);
        for p in &probes {
            let b = &p.n40.bundles[0];
            if matches!(p.mode, CoreMode::Global4 | CoreMode::Global8) {
                verify_global_cluster_contract(&p.n40).unwrap_or_else(|e| {
                    panic!(
                        "G2 probe {} verify_global_cluster_contract FAILED: {e}",
                        p.id
                    );
                });
            }
            for (bi, blob) in b.blobs.iter().enumerate() {
                if blob.kind != BlobKind::Instructions {
                    continue;
                }
                let insts = n40c_isa::decode_stream(&blob.data).expect("decode ISA stream");
                let is_gctrl = insts
                    .iter()
                    .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801);
                verify_probe_scoreboard(&insts, 8, false, is_gctrl).unwrap_or_else(|e| {
                    panic!(
                        "G2 probe {} blob[{bi}] (gctrl={is_gctrl}) COLD scoreboard FAILED: {e}",
                        p.id
                    );
                });
                verify_probe_scoreboard(&insts, 0, true, is_gctrl).unwrap_or_else(|e| {
                    panic!(
                        "G2 probe {} blob[{bi}] (gctrl={is_gctrl}) WARM scoreboard FAILED: {e}",
                        p.id
                    );
                });
            }
        }
    }
}
