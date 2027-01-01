// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Ling-3.0 auxiliary NPU graphs on M1A (DX-M1) eliminating all remaining host compute outside
//! KDA/MLA and top-k scheduling.
//!
//! Ordered with the MoE expert path first, followed by embedding lookup, norms, and argmax:
//!
//! Expert path:
//! - [`two_plane_encode`]: dynamic `[x(D) | inv_x(16) | inv_x_recip(16) | k(16) | pad(16)]` ->
//!   `[x_hi(D) | k * (x - x_hi)(D)]` (replaces host `encode_two_plane` for every layer);
//! - [`residual_add`]: `[a(D) | b(D)]` -> `a + b` (replaces host `add_residual` on Layer 0 and
//!   non-fused layers);
//! - [`plus_balance`]: `[x(K) | in_scale(K)]` -> `[gain_pad(64) | (x * in_scale) / gain]`
//!   (replaces host `--plus` per-channel input scaling and per-token gain normalization);
//! - [`plus_descale`]: `[gain_pad(64) | y(N)]` -> `y * gain` (replaces host `* gain` output
//!   descaling).
//!
//! Embedding lookup, norms, and argmax:
//! - [`embed_lookup`]: rebound single-row `WEIGHT` fetch (`[1, D]` FP32) -> `OUTPUT` (0.0 error);
//! - [`rmsnorm_dynamic`]: `[x(D) | gamma(D)]` -> `rmsnorm(x, gamma, eps)` (replaces host `rms`
//!   for Layer 0/1/final and non-fused norms);
//! - [`argmax`]: `[logits(vocab.next_multiple_of(64))]` -> `[max_val, best_chunk, best_local_idx, 0..]`
//!   with exact lower-index tie-breaking (`token_id = (best_chunk << 14) | best_local_idx`).
//!
//! Every emitted command uses single-PE forms validated by `m1a_check`, `m1a_check::unverified`,
//! and `dxcc-sim`, with distinct `WEIGHT` ranges per fetch and every layer closed by a store.

use crate::m1a::{
    CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, DMA, DMA_INT8_IN, LANES, NO_EVENT, NONE4, UNIT, sram,
    store, units,
};
use crate::m1a_check::{Regions, check, emission_issues};
use crate::m1a_cnn::t15;
use crate::m1a_graph::Pwl;
use crate::{MemRegion, NpuGraph, TargetError, TensorLayout};
use dxcc_command::{Command, encode};

const DMA_SECOND: u32 = 0x0301;
const MAX_BANK_FLOATS: usize = 32_768;
const MAX_QUANT_FLOATS: usize = 16_384;
const MAX_SUM_FLOATS: usize = 4_032;

/// Elements per chunk in [`argmax`] (`2^14 = 16384`, 1024 units = 64 KiB, keeping
/// `argmax(157184)` inside the DX-M1 1 MiB coherent window).
pub const ARGMAX_CHUNK: usize = 16_384;
/// Shift matching [`ARGMAX_CHUNK`]: `token_id = (chunk << ARGMAX_CHUNK_SHIFT) | local_idx`.
pub const ARGMAX_CHUNK_SHIFT: u32 = 14;
/// Parameter header length (FP32 values) appended to `x` in [`two_plane_encode`].
pub const TWO_PLANE_PARAM_PAD: usize = LANES;
/// Gain header length (FP32 values) prefixed to `xn` in [`plus_balance`] and `y` in [`plus_descale`].
pub const PLUS_GAIN_PAD: usize = LANES;
/// Output length (FP32 values) of [`argmax`]: `[max_val, best_chunk, best_local_idx, 0..]`.
pub const ARGMAX_OUT: usize = LANES;
/// Dummy input length (FP32 values) of [`embed_lookup`] (64-byte aligned, >= 64 B for arena calls).
pub const EMBED_DUMMY_IN: usize = LANES;

// 3-table reciprocal square root constants (same silicon-verified constants as `m1a_graph::rsqrt`).
// Covers [2^-30, 2^60] (~9.3e-10 .. 1.15e18).
const RSQRT_BREAKS: [u32; 15] = [
    0x3580_0000,
    0x35d2_0100,
    0x362c_4600,
    0x368d_5300,
    0x36e7_de00,
    0x373e_3500,
    0x379c_0900,
    0x3800_0000,
    0x3852_0100,
    0x38ac_4600,
    0x390d_5300,
    0x3967_de00,
    0x39be_3500,
    0x3a1c_0900,
    0x3a80_0000,
];
const RSQRT_INTERCEPTS: [u32; 14] = [
    0x44ae_ca00,
    0x4482_f900,
    0x444e_b900,
    0x4420_f100,
    0x43fb_7a00,
    0x43c4_4b00,
    0x4399_4200,
    0x436f_4b00,
    0x433a_d300,
    0x4311_d600,
    0x42e3_d200,
    0x42b1_8a00,
    0x428b_9500,
    0x4254_0f00,
];
const RSQRT_SLOPES: [[u32; 16]; 3] = [
    [
        0x9a28_1d00,
        0xcdbb_2900,
        0xcd20_ab00,
        0xcc9d_3400,
        0xcc14_8d00,
        0xcb8d_a300,
        0xcb06_bb00,
        0xca80_3d00,
        0xc9f4_1300,
        0xc968_5000,
        0xc8dc_ff00,
        0xc852_a800,
        0xc7c7_4000,
        0xc742_2800,
        0xc6a8_1d00,
        0x9a28_1d00,
    ],
    [
        0x19a8_1d00,
        0xb73b_2900,
        0xb6a0_ab00,
        0xb61d_3400,
        0xb594_8d00,
        0xb50d_a300,
        0xb486_bb00,
        0xb400_3d00,
        0xb374_1300,
        0xb2e8_5000,
        0xb25c_ff00,
        0xb1d2_a800,
        0xb147_4000,
        0xb0c2_2800,
        0xb028_1d00,
        0x19a8_1d00,
    ],
    [
        0x19a8_1d00,
        0xa0bb_2600,
        0xa020_a500,
        0x9f9d_2a00,
        0x9f14_7800,
        0x9e8d_7900,
        0x9e06_6700,
        0x9d7f_2a00,
        0x9cf1_7200,
        0x9c63_0f00,
        0x9bd2_7e00,
        0x9b3d_a500,
        0x9a9d_3900,
        0x99dc_3300,
        0,
        0x19a8_1d00,
    ],
];

fn abs_pwl() -> Pwl {
    Pwl {
        breaks: [-7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.],
        slope: [-1., -1., -1., -1., -1., -1., -1., -1., 1., 1., 1., 1., 1., 1., 1., 1.],
        icpt: [0.; 16],
    }
}

fn step_lt_pwl() -> Pwl {
    Pwl {
        breaks: [-7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.],
        slope: [0.; 16],
        icpt: [1., 1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
    }
}

fn clamp_127_pwl() -> Pwl {
    Pwl {
        breaks: [-127., -64., -32., -16., -8., -4., -2., 0., 2., 4., 8., 16., 32., 64., 127.],
        slope: [0., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0.],
        icpt: [-127., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 127.],
    }
}

fn floor_1e8_pwl() -> Pwl {
    let eps = t15(1e-8);
    Pwl {
        breaks: [-7., -6., -5., -4., -3., -2., -1., eps, 1., 2., 3., 4., 5., 6., 7.],
        slope: [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 1.],
        icpt: [eps, eps, eps, eps, eps, eps, eps, eps, 0., 0., 0., 0., 0., 0., 0., 0.],
    }
}

struct Ling3Builder {
    cmds: Vec<Command>,
    weight: Vec<u8>,
    layer: u32,
}

impl Ling3Builder {
    fn new() -> Self {
        Self { cmds: Vec::new(), weight: Vec::new(), layer: 0 }
    }

    fn push(&mut self, mut c: Command) {
        c.set_halves(2, self.layer, self.cmds.len() as u32);
        self.cmds.push(c);
    }

    /// Append a 64-byte aligned FP32 constant to `WEIGHT` and return its unit offset.
    fn add_const(&mut self, values: &[f32]) -> u32 {
        assert!(values.len().is_multiple_of(16), "constant must fill whole 64-byte units");
        assert!(self.weight.len().is_multiple_of(UNIT));
        let at = units(self.weight.len());
        self.weight.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        at
    }

    fn set_second_block(c: &mut Command, last: u32) {
        for (w, v) in [
            (168, 1),
            (170, 0x1_0001),
            (171, 1),
            (172, 1),
            (173, 0x1_0000),
            (177, 0x1_0004),
            (187, 0x41_0000),
            (198, 0x4000_0001),
            (200, 1),
        ] {
            c.set(w, v);
        }
        c.set(201, last);
        c.set(205, NONE4);
        c.set(210, 1);
    }

    /// Load `u` FP32 units from `INPUT` at `src_unit` via `scale(1.0)` into `dst_bank` (`dst_bank != 0`).
    fn load_input_slice(&mut self, src_unit: u32, u: u32, dst_bank: u8) {
        assert_ne!(dst_bank, 0, "bank 0 holds the DMA load");
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4040_2000);
        c.set(13, 0x80);
        c.set_f32(17, 1.0);
        c.set(83, 1);
        c.set_halves(85, u, u);
        c.set_halves(86, u, 1);
        c.set(92, 0x8001_0004);
        c.set_halves(94, LANES as u32, 0);
        c.set(102, 0x41_0000);
        c.set(113, 0x2000_0000 | u);
        c.set(114, u);
        c.set(115, 1);
        c.set(116, u);
        c.set(118, 4);
        c.set_bytes(120, [0, NO_EVENT, dst_bank, NO_EVENT]);
        c.set(125, 1);
        c.set_halves(134, DMA, u);
        c.set(135, u);
        c.set(136, src_unit);
        c.set(137, u);
        c.set(138, sram(0));
        Self::set_second_block(&mut c, u);
        self.push(c);
    }

    /// Copy `u` FP32 units from `INPUT[src_unit]` to `OUTPUT[dst_at]` and close the layer.
    fn emit_input_copy_units(&mut self, src_unit: u32, u: u32, dst_at: u32) {
        self.load_input_slice(src_unit, u, 1);
        self.emit_store_units(CLS_STORE, u, dst_at, 1, true);
    }

    /// Prefetch up to two contiguous FP32 tensors from `OUTPUT` on PE0 channels (`prefetch-output`).
    fn prefetch_output_1pe(&mut self, main: Option<(u32, u32, u8)>, sec: Option<(u32, u32, u8)>) {
        let mut c = Command::default();
        c.set(120, NONE4);
        c.set(205, NONE4);
        if let Some((at, u, bank)) = sec {
            c.set_halves(126, DMA_SECOND, u);
            c.set(127, u);
            c.set(128, at);
            c.set(129, sram(u32::from(bank)));
        }
        if let Some((at, u, bank)) = main {
            c.set_halves(134, DMA_INT8_IN, u);
            c.set(135, u);
            c.set(136, at);
            c.set(137, u);
            c.set(138, sram(u32::from(bank)));
        }
        self.push(c);
    }

    /// Fetch one raw FP32 constant from `WEIGHT` into a PE0 SRAM bank (`w125 = 0x40, w210 = 0`).
    fn prefetch_const_1pe(&mut self, off: u32, u: u32, bank: u8) {
        let mut c = Command::default();
        c.set(120, NONE4);
        c.set(125, 0x40);
        c.set(130, DMA);
        c.set_halves(131, u, u);
        c.set(132, off);
        c.set(133, sram(u32::from(bank)));
        c.set(205, NONE4);
        self.push(c);
    }

    /// Single-channel PE0 main SRAM-to-SRAM copy (`0xD0xx`).
    fn emit_copy_1pe(&mut self, blocks: u32, seg_u: u32, src_stride: u32, src: u32, dst_stride: u32, dst: u32) {
        let mut c = Command::default();
        c.set(120, NONE4);
        c.set(205, NONE4);
        c.set_halves(134, 0xD000 | blocks, seg_u);
        c.set(135, src_stride);
        c.set(136, src);
        c.set(137, dst_stride);
        c.set(138, dst);
        self.push(c);
    }

    /// Single-PE SRAM ALU command (`word 83 = 0`, PE1 idle).
    fn sram_alu_1pe(op: u32, u: u32, src: u8, rhs: u8, dst: u8) -> Command {
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4000_0000);
        c.set(13, op);
        c.set_f32(17, 1.0);
        if rhs != NO_EVENT || op == 0xa0 {
            c.set_f32(21, 1.0);
        }
        c.set_halves(85, u, 0);
        c.set(92, 0x8001_0004);
        c.set_halves(94, LANES as u32, 0);
        c.set(102, 0x41_0000);
        c.set(116, u);
        c.set(118, 4);
        c.set_bytes(120, [src, NO_EVENT, dst, rhs]);
        c.set(125, 1);
        c.set(177, 0x8001_0000);
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
        c
    }

    /// Single-PE whole-vector binary SRAM ALU op (`w87 = 1` when `u > 1`).
    fn emit_bin_1pe(&mut self, op: u32, u: u32, src: u8, rhs: u8, dst: u8, other: f32) {
        let mut c = Self::sram_alu_1pe(op, u, src, rhs, dst);
        c.set_f32(21, other);
        if u > 1 {
            c.set(87, 1);
            c.set_halves(88, u, 0);
            c.set_halves(89, 1, 0);
        }
        self.push(c);
    }

    /// Single-PE binary SRAM ALU op repeating a 1-unit (`16`-lane) `rhs` `u` times across `src`.
    fn emit_bin_1pe_repeat1(&mut self, op: u32, u: u32, src: u8, rhs_1u: u8, dst: u8) {
        let mut c = Self::sram_alu_1pe(op, u, src, rhs_1u, dst);
        if u > 1 {
            c.set(87, 1);
            c.set_halves(88, 1, 0);
            c.set_halves(89, u, 0);
        }
        self.push(c);
    }

    /// Single-PE SRAM row sum (`mode = 4`; `rows` must be `1` or `16`).
    fn emit_sum_1pe(&mut self, width: u32, rows: u32, src: u8, dst: u8) {
        let n = width.div_ceil(16);
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4080_2000);
        c.set(92, 0x8001_000a);
        c.set_halves(94, LANES as u32, 0);
        c.set(102, 0x41_0000);
        c.set(116, rows.div_ceil(16));
        c.set(118, 4);
        c.set_bytes(120, [src, NO_EVENT, dst, NO_EVENT]);
        c.set(121, (4 << 24) | (width << 8) | n);
        c.set_halves(122, n * rows, rows);
        c.set(125, 1);
        c.set(177, 0x8001_0000);
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
        self.push(c);
    }

    /// 3-table reciprocal square root on 1 unit: reads `v` from bank 2, uses banks 0 and 6,
    /// leaves `rsqrt(v)` in bank 0 (overwriting bank 2).
    fn emit_rsqrt(&mut self) {
        for (i, (rhs, out)) in [(NO_EVENT, 6u8), (6, 0), (0, 6)].into_iter().enumerate() {
            let mut c = Self::sram_alu_1pe(if i == 0 { 0x1080 } else { 0x5080 }, 1, 2, rhs, out);
            let shift = (15 * i as u32) << 23;
            for (j, bits) in RSQRT_BREAKS.into_iter().enumerate() {
                c.set(24 + j, bits + 2 * shift);
            }
            c.words[39..55].copy_from_slice(&RSQRT_SLOPES[i]);
            for (j, bits) in RSQRT_INTERCEPTS.into_iter().enumerate() {
                c.set(56 + j, bits - shift);
            }
            c.set(71, 1);
            c.set(72, c.get(38) >> 8);
            c.set(73, c.get(24) >> 8);
            c.set(74, 0x0a05_f6fb);
            self.push(c);
        }
        let mut neg = Self::sram_alu_1pe(0x8080, 1, 2, 6, 0);
        neg.set_f32(17, -1.0);
        self.push(neg);
        self.push(Self::sram_alu_1pe(0x8080, 1, 6, 0, 2));
        let mut refine = Self::sram_alu_1pe(0x8080, 1, 2, 6, 0);
        refine.set_f32(18, 3.0);
        refine.set_f32(21, 0.5);
        self.push(refine);
    }

    /// Store `u` units from `bank` to `OUTPUT[dst_at]`; closes layer when `end_of_layer` is true.
    fn emit_store_units(&mut self, cls: u32, u: u32, dst_at: u32, bank: u8, end_of_layer: bool) {
        let mut c = Command::default();
        c.set(0, cls);
        let ch = if cls == CLS_STORE_INPUT { (u as usize * LANES).max(LANES) } else { (u as usize * 16).max(LANES) };
        c.set_halves(94, ch as u32, 0);
        c.set(120, NONE4);
        c.set(125, if end_of_layer { 2 } else { 0 });
        store(&mut c, 139, u, dst_at, sram(u32::from(bank)));
        c.set(205, NONE4);
        self.push(c);
        if end_of_layer {
            self.layer += 1;
        }
    }

    /// Single-PE DRAM PWL activation (`0x1080`, `w83 = 1`, `w71 = 0`) on `u` FP32 units in `OUTPUT`.
    fn emit_dram_act_units(&mut self, src_at: u32, u: u32, pwl: &Pwl, dst_at: u32) {
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4040_2000);
        c.set(13, 0x1080);
        c.set_f32(17, 1.0);
        pwl.write(&mut c);
        c.set(83, 1);
        c.set_halves(85, u, u);
        c.set_halves(86, u, 1);
        c.set(92, 0x8001_0004);
        c.set_halves(94, LANES as u32, 0);
        c.set(102, 0x41_0000);
        c.set(113, 0x2000_0000 | u);
        c.set(114, u);
        c.set(115, 1);
        c.set(116, u);
        c.set(118, 4);
        c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
        c.set(125, 1);
        c.set_halves(134, DMA_INT8_IN, u);
        c.set(135, u);
        c.set(136, src_at);
        c.set(137, u);
        c.set(138, sram(0));
        Self::set_second_block(&mut c, u);
        self.push(c);
        self.emit_store_units(CLS_STORE, u, dst_at, 1, true);
    }

    /// Single-PE DRAM scaled addition `sa * OUTPUT[a_at] + sb * OUTPUT[b_at]` (`u` FP32 units).
    fn emit_dram_add_units(&mut self, a_at: u32, sa: f32, b_at: u32, sb: f32, u: u32, dst_at: u32) {
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4040_2000);
        c.set(13, 0x6080);
        c.set_f32(17, sb);
        c.set_f32(21, sa);
        c.set(83, 1);
        c.set_halves(85, u, u);
        c.set_halves(86, u, 1);
        c.set(87, 1);
        c.set_halves(88, u, u);
        c.set(89, 0x1_0000);
        c.set(92, 0x8001_0004);
        c.set_halves(94, LANES as u32, 0);
        c.set(102, 0x41_0000);
        c.set(113, 0x2000_0000 | u);
        c.set(114, u);
        c.set(115, 1);
        c.set(116, u);
        c.set(118, 4);
        c.set_bytes(120, [0, NO_EVENT, 1, 2]);
        c.set(125, 1);
        c.set_halves(126, DMA_SECOND, u);
        c.set(127, u);
        c.set(128, b_at);
        c.set(129, sram(0));
        c.set_halves(134, DMA_INT8_IN, u);
        c.set(135, u);
        c.set(136, a_at);
        c.set(137, u);
        c.set(138, sram(2));
        Self::set_second_block(&mut c, u);
        self.push(c);
        self.emit_store_units(CLS_STORE, u, dst_at, 1, true);
    }

    /// Single-PE `16 x 16` FP32 transpose in SRAM (`src` -> `dst`, 16 units each).
    /// When `src` holds 16 copies of `[v_0, ..., v_15]`, unit `c` of `dst` holds `[v_c; 16]`.
    fn emit_transpose_16x16_f32(&mut self, src: u8, dst: u8) {
        let mut c = Command::default();
        c.set(0, CLS_LINEAR);
        c.set(1, 0x2000_0000);
        c.set(4, 0x8000_0000);
        c.set_halves(5, 16, 0);
        c.set(6, (32 << 24) | (1 << 16));
        c.set(92, 0x8001_0008);
        c.set_halves(94, LANES as u32, 0);
        c.set(102, 0x41_0000);
        c.set(113, 0x2000_0010);
        c.set(114, 16);
        c.set(118, 4);
        c.set_bytes(120, [src, NO_EVENT, dst, NO_EVENT]);
        c.set(125, 1);
        c.set(177, 0x8001_0000);
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
        self.push(c);
    }

    /// Expand 1 unit `[v_0..v_15]` in `OUTPUT[src_1u]` into 16 units `[v_0; 16], ..., [v_15; 16]`
    /// in `OUTPUT[dst_16u]` using SRAM zero-fill, repeat, and `16x16` FP32 transpose.
    fn emit_broadcast_lanes_16(&mut self, src_1u: u32, dst_16u: u32) {
        self.prefetch_output_1pe(Some((src_1u, 1, 1)), None);
        // Generate 16 zero units in bank 2 without touching WEIGHT.
        let mut z = Self::sram_alu_1pe(0x80, 1, 1, NO_EVENT, 2);
        z.set_f32(17, 0.0);
        z.set_f32(18, 0.0);
        self.push(z);
        self.emit_copy_1pe(1, 1, 1, sram(2), 1, sram(2) + 1);
        self.emit_copy_1pe(1, 2, 2, sram(2), 2, sram(2) + 2);
        self.emit_copy_1pe(1, 4, 4, sram(2), 4, sram(2) + 4);
        self.emit_copy_1pe(1, 8, 8, sram(2), 8, sram(2) + 8);
        // Repeat 1u source 16 times into bank 3, then transpose 16x16 into bank 4.
        self.emit_bin_1pe_repeat1(0x4080, 16, 2, 1, 3);
        self.emit_transpose_16x16_f32(3, 4);
        self.emit_store_units(CLS_STORE, 16, dst_16u, 4, true);
    }

    /// Quantize FP32 `OUTPUT[src_at]` (`ch` channels, 64-aligned) through `pwl` to INT8 at `OUTPUT[dst_at]`.
    fn emit_quant_act(&mut self, src_at: u32, ch: usize, pwl: &Pwl, dst_at: u32) {
        let q = units(ch);
        let u = units(4 * ch);
        let ch32 = ch as u32;
        let mut c = Command::default();
        c.set(0, CLS_INPUT_CONVERT);
        c.set(1, 0x4040_2000);
        c.set(13, 0x60_1088);
        c.set(14, 0x7F);
        c.set(15, 0xFFFF_FF80);
        c.set_f32(17, 1.0);
        pwl.write(&mut c);
        c.set(83, 0x41);
        c.set_halves(85, u, 4);
        c.set_halves(86, u, 1);
        c.set(87, 0x4_0000);
        c.set(92, 0x8001_0004);
        c.set_halves(94, ch32, ch32);
        c.set(95, 0x1_0001);
        c.set(96, 1);
        c.set_halves(97, ch32, 1);
        c.set(98, 0x1_0000);
        c.set(101, 0x21);
        c.set(102, 0x41_0000);
        c.set(113, 0x2000_0000);
        c.set(116, q);
        c.set(118, 0x1E00);
        c.set(119, 0x4000_0001);
        c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
        c.set(125, 1);
        c.set_halves(134, DMA_INT8_IN, u);
        c.set(135, u);
        c.set(136, src_at);
        c.set(137, u);
        c.set(138, sram(0));
        Self::set_second_block(&mut c, q);
        self.push(c);
        self.emit_store_units(CLS_STORE_INPUT, q, dst_at, 1, true);
    }

    /// Dequantize INT8 `OUTPUT[src_at]` (`ch` channels, 64-aligned) as `scale * x + off` to FP32 `OUTPUT[dst_at]`.
    fn emit_dequant(&mut self, src_at: u32, ch: usize, scale: f32, off: f32, dst_at: u32) {
        let q = units(ch);
        let u = units(4 * ch);
        let ch32 = ch as u32;
        let mut c = Command::default();
        c.set(0, CLS_LINEAR);
        c.set(1, 0x2080_2000);
        c.set(13, 0x80);
        c.set_f32(17, scale);
        c.set_f32(18, off);
        c.set(83, 0x40);
        c.set_halves(85, q, 0);
        c.set(92, 0x8001_0004);
        c.set_halves(94, ch32, ch32);
        c.set(95, 0x1_0001);
        c.set(96, 1);
        c.set_halves(97, ch32, 1);
        c.set(98, 0x1_0000);
        c.set(101, 0x21);
        c.set(102, 0x41_0000);
        c.set(113, 0x4000_0004);
        c.set(114, u);
        c.set(115, 4);
        c.set_halves(116, 4, u);
        c.set(118, 0x1E04);
        c.set(119, 0x4000_0001);
        c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
        c.set(125, 1);
        c.set_halves(134, DMA_INT8_IN, q);
        c.set(135, q);
        c.set(136, src_at);
        c.set(137, q);
        c.set(138, sram(0));
        c.set(177, 0x8001_0000);
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
        self.push(c);
        self.emit_store_units(CLS_STORE, u, dst_at, 1, true);
    }

    /// Pairwise exact FP24 max of `u` units at `a_at` and `b_at` into `dst_at` (using scratch `scr_diff`, `scr_bw`).
    fn emit_max_pair(&mut self, a_at: u32, b_at: u32, u: u32, scr_diff: u32, scr_bw: u32, dst_at: u32) {
        let lt = step_lt_pwl();
        self.emit_dram_add_units(a_at, 1.0, b_at, -1.0, u, scr_diff);
        self.emit_dram_act_units(scr_diff, u, &lt, scr_bw);
        self.prefetch_output_1pe(Some((a_at, u, 1)), Some((b_at, u, 2)));
        self.prefetch_output_1pe(Some((scr_bw, u, 3)), None);
        let mut a_wins = Self::sram_alu_1pe(0x80, u, 3, NO_EVENT, 4);
        a_wins.set_f32(17, -1.0);
        a_wins.set_f32(18, 1.0);
        self.push(a_wins);
        self.emit_bin_1pe(0x8080, u, 1, 4, 5, 1.0);
        self.emit_bin_1pe(0x8080, u, 2, 3, 6, 1.0);
        self.emit_bin_1pe(0x4080, u, 5, 6, 1, 1.0);
        self.emit_store_units(CLS_STORE, u, dst_at, 1, true);
    }

    /// Pairwise exact FP24 argmax of `u` units `(va, ia)` vs `(vb, ib)` into `(out_v, out_i)`.
    /// When `strict_a_lt_b` is true, every index in `a` is guaranteed strictly smaller than every
    /// index in `b`, so ties always keep `a` using a single `step_lt(va - vb)`.
    /// Otherwise breaks ties by preferring the smaller index (`ia` vs `ib`).
    #[allow(clippy::too_many_arguments)]
    fn emit_argmax_pair(
        &mut self,
        va: u32,
        vb: u32,
        ia: u32,
        ib: u32,
        u: u32,
        strict_a_lt_b: bool,
        scr_tmp: u32,
        scr_bw: u32,
        scr_aw: u32,
        scr_is: u32,
        out_v: u32,
        out_i: u32,
    ) {
        let lt = step_lt_pwl();
        self.emit_dram_add_units(va, 1.0, vb, -1.0, u, scr_tmp);
        self.emit_dram_act_units(scr_tmp, u, &lt, scr_bw);
        if strict_a_lt_b {
            self.prefetch_output_1pe(Some((scr_bw, u, 3)), None);
            self.prefetch_output_1pe(Some((va, u, 7)), Some((vb, u, 8)));
            self.prefetch_output_1pe(Some((ia, u, 9)), Some((ib, u, 10)));
            let mut a_wins = Self::sram_alu_1pe(0x80, u, 3, NO_EVENT, 4);
            a_wins.set_f32(17, -1.0);
            a_wins.set_f32(18, 1.0);
            self.push(a_wins);
        } else {
            self.emit_dram_add_units(vb, 1.0, va, -1.0, u, scr_tmp);
            self.emit_dram_act_units(scr_tmp, u, &lt, scr_aw);
            self.emit_dram_add_units(ib, 1.0, ia, -1.0, u, scr_tmp);
            self.emit_dram_act_units(scr_tmp, u, &lt, scr_is);
            self.prefetch_output_1pe(Some((scr_bw, u, 1)), Some((scr_aw, u, 2)));
            self.prefetch_output_1pe(Some((scr_is, u, 3)), None);
            self.prefetch_output_1pe(Some((va, u, 7)), Some((vb, u, 8)));
            self.prefetch_output_1pe(Some((ia, u, 9)), Some((ib, u, 10)));
            // eq = 1 - (bw + aw); b_wins = bw + eq * is; a_wins = 1 - b_wins
            self.emit_bin_1pe(0x4080, u, 1, 2, 4, 1.0);
            let mut eq = Self::sram_alu_1pe(0x80, u, 4, NO_EVENT, 5);
            eq.set_f32(17, -1.0);
            eq.set_f32(18, 1.0);
            self.push(eq);
            self.emit_bin_1pe(0x8080, u, 5, 3, 4, 1.0);
            self.emit_bin_1pe(0x4080, u, 1, 4, 3, 1.0);
            let mut a_wins = Self::sram_alu_1pe(0x80, u, 3, NO_EVENT, 4);
            a_wins.set_f32(17, -1.0);
            a_wins.set_f32(18, 1.0);
            self.push(a_wins);
        }
        // Bank 3 = b_wins, Bank 4 = a_wins, Banks 7/8 = va/vb, Banks 9/10 = ia/ib.
        self.emit_bin_1pe(0x8080, u, 7, 4, 5, 1.0);
        self.emit_bin_1pe(0x8080, u, 8, 3, 6, 1.0);
        self.emit_bin_1pe(0x4080, u, 5, 6, 11, 1.0);
        self.emit_bin_1pe(0x8080, u, 9, 4, 5, 1.0);
        self.emit_bin_1pe(0x8080, u, 10, 3, 6, 1.0);
        self.emit_bin_1pe(0x4080, u, 5, 6, 12, 1.0);
        self.emit_store_units(CLS_STORE, u, out_v, 11, false);
        self.emit_store_units(CLS_STORE, u, out_i, 12, true);
    }

    fn finish(
        mut self,
        input_ch: usize,
        output_ch: usize,
        output_arena_units: u32,
        own_lowering: &'static str,
    ) -> Result<NpuGraph, TargetError> {
        let layers = self.cmds.iter().map(|c| c.high(2) as usize + 1).max().unwrap_or(0);
        let rmap = encode(&mut self.cmds, true);
        let input_bytes = 4 * input_ch;
        let output_arena_bytes = output_arena_units as usize * UNIT;
        assert!(output_arena_bytes >= 4 * output_ch);
        let regions = Regions { weight: self.weight.len() as u64, input: input_bytes as u64, output: output_arena_bytes as u64 };
        let mut issues = check(&self.cmds, &regions);
        issues.extend(emission_issues(&self.cmds));
        if !issues.is_empty() {
            return Err(TargetError::Invalid(issues.join("\n")));
        }
        let memory = vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: self.weight.len() },
            MemRegion { name: "INPUT", size: input_bytes },
            MemRegion { name: "OUTPUT", size: output_arena_bytes },
            MemRegion { name: "TEMP", size: 0 },
        ];
        let rank2 = |ch: usize, name_encoded, region| TensorLayout {
            shape_encoded: vec![1, ch],
            align_unit: if ch.is_multiple_of(64) { 64 } else { 16 },
            transpose: None,
            size: 4 * ch,
            name_encoded,
            region,
            formatted: None,
        };
        Ok(NpuGraph {
            commands: self.cmds.len(),
            layers,
            input: rank2(input_ch, "%arg0", "INPUT"),
            output: rank2(output_ch, "%out", "OUTPUT"),
            rmap,
            weight: self.weight,
            memory,
            own_lowering: Some(own_lowering),
        })
    }
}

fn check_aligned(name: &str, n: usize, align: usize, max: usize) -> Result<(), TargetError> {
    if n == 0 || !n.is_multiple_of(align) || n > max {
        return Err(TargetError::Invalid(format!("{name} width {n} must be a positive multiple of {align} up to {max}")));
    }
    Ok(())
}

// ============================================================================
// 1. Expert-path graphs (move FIRST)
// ============================================================================

/// Dynamic two-plane input encoder for expert/FFN graphs (`encode_two_plane` on NPU).
///
/// - `INPUT`: `[1, d + 64]` FP32 = `[x(d) | inv_x(16) | inv_x_recip(16) | k(16) | pad(16)]`.
/// - `OUTPUT`: `[1, 2 * d]` FP32 = `[x_hi(d) | k * (x - x_hi)(d)]`, where
///   `x_hi = clamp(round_even(x * inv_x), -127, 127) * inv_x_recip`.
/// - One compiled graph serves every `TwoPlane` layer of width `d` (all experts, shared experts,
///   and dense FFNs), with `inv_x`, `inv_x_recip = 1 / inv_x`, and `k` loaded from static
///   manifest metadata.
pub fn two_plane_encode(d: usize) -> Result<NpuGraph, TargetError> {
    check_aligned("two_plane_encode", d, LANES, MAX_QUANT_FLOATS)?;
    let u = units(4 * d);
    let q = units(d);
    let scr_xs = 2 * u;
    let scr_q = scr_xs + u;
    let scr_qf = scr_q + q;
    let scr_end = scr_qf + u;

    let mut b = Ling3Builder::new();
    // Reserve 64-byte zero weight so driver fast-plan validation (`weight_bytes > 0`) accepts it.
    let _ = b.add_const(&[0.0; 16]);

    // Layer 0: xs = x * inv_x -> OUTPUT[scr_xs].
    b.load_input_slice(0, u, 1);
    b.load_input_slice(u, 4, 2);
    b.emit_copy_1pe(1, 1, 1, sram(2), 1, sram(3));
    b.emit_bin_1pe_repeat1(0x8080, u, 1, 3, 4);
    b.emit_store_units(CLS_STORE, u, scr_xs, 4, true);

    // Layer 1: q_hi = clamp(round_even(xs), -127, 127) as INT8 -> OUTPUT[scr_q].
    let clamp = clamp_127_pwl();
    b.emit_quant_act(scr_xs, d, &clamp, scr_q);

    // Layer 2: q_f = f32(q_hi) -> OUTPUT[scr_qf].
    b.emit_dequant(scr_q, d, 1.0, 0.0, scr_qf);

    // Layer 3: x_hi = q_f * inv_x_recip -> OUTPUT[0..u], x_lo = (x - x_hi) * k -> OUTPUT[u..2*u].
    b.load_input_slice(0, u, 1);
    b.load_input_slice(u, 4, 2);
    b.prefetch_output_1pe(Some((scr_qf, u, 5)), None);
    b.emit_copy_1pe(1, 1, 1, sram(2) + 1, 1, sram(3));
    b.emit_copy_1pe(1, 1, 1, sram(2) + 2, 1, sram(4));
    b.emit_bin_1pe_repeat1(0x8080, u, 5, 3, 6);
    b.emit_store_units(CLS_STORE, u, 0, 6, false);
    b.emit_bin_1pe(0xC080, u, 1, 6, 5, 1.0);
    b.emit_bin_1pe_repeat1(0x8080, u, 5, 4, 6);
    b.emit_store_units(CLS_STORE, u, u, 6, true);

    b.finish(d + TWO_PLANE_PARAM_PAD, 2 * d, scr_end, "Ling-3.0 two-plane FP32 input encoder on M1A")
}

/// Elementwise residual addition (`a + b`) on NPU.
///
/// - `INPUT`: `[1, 2 * d]` FP32 = `[a(d) | b(d)]`.
/// - `OUTPUT`: `[1, d]` FP32 = `a + b`.
pub fn residual_add(d: usize) -> Result<NpuGraph, TargetError> {
    check_aligned("residual_add", d, LANES, MAX_BANK_FLOATS)?;
    let u = units(4 * d);
    let mut b = Ling3Builder::new();
    let _ = b.add_const(&[0.0; 16]);

    b.load_input_slice(0, u, 1);
    b.load_input_slice(u, u, 2);
    b.emit_bin_1pe(0x4080, u, 1, 2, 4, 1.0);
    b.emit_store_units(CLS_STORE, u, 0, 4, true);

    b.finish(2 * d, d, u, "Ling-3.0 residual add on M1A")
}

/// Dynamic `--plus` input balancing (`xs = x * in_scale`, `gain = max(1e-8, max|xs|)`, `xn = xs / gain`).
///
/// - `INPUT`: `[1, 2 * k]` FP32 = `[x(k) | in_scale(k)]` (shorter projections zero-pad `x` and
///   `in_scale` up to `k`, yielding identical `gain` and `xn[..len]`).
/// - `OUTPUT`: `[1, 64 + k]` FP32 = `[gain_pad(64) | xn(k)]` (`gain` replicated in lanes `0..16`,
///   `0.0` in lanes `16..64`).
pub fn plus_balance(k: usize) -> Result<NpuGraph, TargetError> {
    check_aligned("plus_balance", k, LANES, MAX_BANK_FLOATS)?;
    let u = units(4 * k);
    let out_units = 4 + u;
    let half_max = u.div_ceil(2).max(16);
    let scr_xs = out_units;
    let scr_cur_a = scr_xs + u;
    let scr_cur_b = scr_cur_a + u.max(16);
    let scr_diff = scr_cur_b + half_max;
    let scr_bw = scr_diff + half_max;
    let scr_gain = scr_bw + half_max;
    let scr_end = scr_gain + 1;

    let mut b = Ling3Builder::new();
    let _ = b.add_const(&[0.0; 16]);

    // Layer 0: xs = x * in_scale -> OUTPUT[scr_xs].
    b.load_input_slice(0, u, 1);
    b.load_input_slice(u, u, 2);
    b.emit_bin_1pe(0x8080, u, 1, 2, 4, 1.0);
    b.emit_store_units(CLS_STORE, u, scr_xs, 4, true);

    // Layer 1: ax = abs(xs) -> OUTPUT[scr_cur_a].
    let abs = abs_pwl();
    b.emit_dram_act_units(scr_xs, u, &abs, scr_cur_a);

    // Fold u units down to 1 unit via pairwise max.
    let (mut cur, mut next, mut cur_u) = (scr_cur_a, scr_cur_b, u);
    while cur_u > 1 {
        let half = cur_u / 2;
        let odd = cur_u % 2;
        b.emit_max_pair(cur, cur + half, half, scr_diff, scr_bw, next);
        if odd == 1 {
            b.prefetch_output_1pe(Some((cur + 2 * half, 1, 1)), None);
            b.emit_store_units(CLS_STORE, 1, next + half, 1, true);
        }
        std::mem::swap(&mut cur, &mut next);
        cur_u = half + odd;
    }

    // Reduce the remaining 16 lanes inside 1 unit via 16x16 transpose -> 16 -> 8 -> 4 -> 2 -> 1.
    b.emit_broadcast_lanes_16(cur, next);
    std::mem::swap(&mut cur, &mut next);
    cur_u = 16;
    while cur_u > 1 {
        let half = cur_u / 2;
        b.emit_max_pair(cur, cur + half, half, scr_diff, scr_bw, next);
        std::mem::swap(&mut cur, &mut next);
        cur_u = half;
    }

    // Floor at 1e-8: gain = max(max_abs, 1e-8) -> OUTPUT[scr_gain] (1u).
    let floor = floor_1e8_pwl();
    b.emit_dram_act_units(cur, 1, &floor, scr_gain);

    // Final layer: store gain_pad (1u gain + 3u zero), compute inv_gain = 1/gain via rsqrt^2 +
    // 1 Newton step, multiply xn = xs * inv_gain, and store xn to OUTPUT[4..4+u].
    b.prefetch_output_1pe(Some((scr_xs, u, 5)), Some((scr_gain, 1, 2)));
    b.emit_store_units(CLS_STORE, 1, 0, 2, false);
    // 3 zero units in bank 7 for OUTPUT[1..4].
    let mut z = Ling3Builder::sram_alu_1pe(0x80, 1, 2, NO_EVENT, 7);
    z.set_f32(17, 0.0);
    z.set_f32(18, 0.0);
    b.push(z);
    b.emit_copy_1pe(1, 1, 1, sram(7), 1, sram(7) + 1);
    b.emit_copy_1pe(1, 1, 1, sram(7), 1, sram(7) + 2);
    b.emit_store_units(CLS_STORE, 3, 1, 7, false);

    // Save gain (bank 2) in bank 3; emit_rsqrt reads bank 2 and writes rsqrt(gain) to bank 0.
    b.emit_copy_1pe(1, 1, 1, sram(2), 1, sram(3));
    b.emit_rsqrt();
    // inv0 = rsqrt(gain)^2 -> bank 2.
    b.push(Ling3Builder::sram_alu_1pe(0xa0, 1, 0, NO_EVENT, 2));
    // 1 Newton step: inv = inv0 * (2.0 - gain * inv0) -> bank 0.
    b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 3, 2, 0));
    let mut two_minus = Ling3Builder::sram_alu_1pe(0x80, 1, 0, NO_EVENT, 6);
    two_minus.set_f32(17, -1.0);
    two_minus.set_f32(18, 2.0);
    b.push(two_minus);
    b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 2, 6, 0));

    // xn = xs * inv_gain -> bank 1, store to OUTPUT[4..4+u].
    b.emit_bin_1pe_repeat1(0x8080, u, 5, 0, 1);
    b.emit_store_units(CLS_STORE, u, 4, 1, true);

    b.finish(2 * k, PLUS_GAIN_PAD + k, scr_end, "Ling-3.0 --plus input balance on M1A")
}

/// Output descaling (`out = y * gain`) for `--plus` projections.
///
/// - `INPUT`: `[1, 64 + n]` FP32 = `[gain_pad(64) | y(n)]` (`gain` in lane 0; lanes `1..64` ignored).
/// - `OUTPUT`: `[1, n]` FP32 = `y * gain`.
pub fn plus_descale(n: usize) -> Result<NpuGraph, TargetError> {
    check_aligned("plus_descale", n, LANES, MAX_BANK_FLOATS)?;
    let u = units(4 * n);
    let mut b = Ling3Builder::new();
    let off_ones = b.add_const(&[1.0f32; 16]);

    // Broadcast lane 0 of gain_pad into all 16 lanes of bank 4, then scale y by bank 4.
    b.prefetch_const_1pe(off_ones, 1, 3);
    b.load_input_slice(0, 1, 2);
    let mut bc = Ling3Builder::sram_alu_1pe(0x8080, 1, 3, 2, 4);
    bc.set(75, (1 << 24) | (1 << 16) | 16);
    b.push(bc);
    b.load_input_slice(4, u, 1);
    b.emit_bin_1pe_repeat1(0x8080, u, 1, 4, 5);
    b.emit_store_units(CLS_STORE, u, 0, 5, true);

    b.finish(PLUS_GAIN_PAD + n, n, u, "Ling-3.0 --plus output descale on M1A")
}

// ============================================================================
// 2. Embedding lookup, norms, and argmax (move SECOND)
// ============================================================================

/// Single-row FP32 embedding lookup via rebound `WEIGHT` arena row.
///
/// - `INPUT`: `[1, 64]` FP32 dummy (unread; satisfies 64-byte arena call validation).
/// - `WEIGHT`: `[1, d]` FP32 (one embedding row, rebound per token to `embed_base + id * 4 * d`).
/// - `OUTPUT`: `[1, d]` FP32 (exact bit-for-bit copy of the selected embedding row; 0.0 error).
pub fn embed_lookup(d: usize) -> Result<NpuGraph, TargetError> {
    check_aligned("embed_lookup", d, 16, MAX_BANK_FLOATS)?;
    let u = units(4 * d);
    let mut b = Ling3Builder::new();
    let off = b.add_const(&vec![0.0f32; d]);
    debug_assert_eq!(off, 0);

    b.prefetch_const_1pe(0, u, 1);
    b.emit_store_units(CLS_STORE, u, 0, 1, true);

    b.finish(EMBED_DUMMY_IN, d, u, "Ling-3.0 rebound FP32 embedding lookup on M1A")
}

/// Dynamic RMSNorm (`rmsnorm(x, gamma, eps)`) taking both `x` and `gamma` in `INPUT`.
///
/// - `INPUT`: `[1, 2 * d]` FP32 = `[x(d) | gamma(d)]`.
/// - `OUTPUT`: `[1, d]` FP32 = `x / sqrt(mean(x^2) + eps) * gamma`.
/// - One compiled graph serves every standalone norm in the model (Layer 0 input/post, Layer 1
///   input, final norm, and all layers in non-fused mode).
pub fn rmsnorm_dynamic(d: usize, eps: f32) -> Result<NpuGraph, TargetError> {
    check_aligned("rmsnorm_dynamic", d, LANES, MAX_SUM_FLOATS)?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(TargetError::Invalid("rmsnorm_dynamic epsilon must be finite and positive".into()));
    }
    let u = units(4 * d);
    let mut b = Ling3Builder::new();
    let _ = b.add_const(&[0.0; 16]);

    b.load_input_slice(0, u, 1);
    b.load_input_slice(u, u, 4);
    b.push(Ling3Builder::sram_alu_1pe(0xa0, u, 1, NO_EVENT, 6));
    b.emit_sum_1pe(d as u32, 1, 6, 0);
    let mut mean = Ling3Builder::sram_alu_1pe(0x80, 1, 0, NO_EVENT, 2);
    mean.set_f32(17, 1.0 / d as f32);
    mean.set_f32(18, eps);
    b.push(mean);
    b.emit_rsqrt();

    let mut broadcast = Ling3Builder::sram_alu_1pe(0x8080, u, 1, 0, 6);
    broadcast.set(75, (1 << 24) | (u << 16) | d as u32);
    b.push(broadcast);
    b.emit_bin_1pe(0x8080, u, 6, 4, 1, 1.0);
    b.emit_store_units(CLS_STORE, u, 0, 1, true);

    b.finish(2 * d, d, u, "Ling-3.0 dynamic RMSNorm on M1A")
}

/// Exact-tie-breaking greedy `argmax` over `vocab` FP32 logits.
///
/// - `INPUT`: `[1, vocab.next_multiple_of(64)]` FP32 (tail lanes past `vocab` may hold any finite
///   values and are masked to lane 0 so they never affect the result).
/// - `OUTPUT`: `[1, 64]` FP32 = `[max_val, best_chunk, best_local_idx, 0.0, ...]`, where both
///   `best_chunk` and `best_local_idx` (`< 16384`) are exact integers in FP24 and
///   `token_id = ((best_chunk as u32) << ARGMAX_CHUNK_SHIFT) | (best_local_idx as u32)`.
/// - Ties on equal FP24-truncated logits always keep the lower token index, matching
///   `kernels::argmax`.
pub fn argmax(vocab: usize) -> Result<NpuGraph, TargetError> {
    if vocab == 0 || vocab > 65_536 * ARGMAX_CHUNK {
        return Err(TargetError::Invalid(format!("argmax vocab {vocab} must be in 1..={}", 65_536 * ARGMAX_CHUNK)));
    }
    let padded_vocab = vocab.next_multiple_of(LANES);
    let num_chunks = vocab.div_ceil(ARGMAX_CHUNK);
    let max_chunk_elems = vocab.min(ARGMAX_CHUNK).next_multiple_of(LANES);
    let max_chunk_u = units(4 * max_chunk_elems);
    let half_max = max_chunk_u.div_ceil(2).max(16);

    // OUTPUT scratch layout (in 64-byte units):
    let chunk_buf = max_chunk_u.max(16);
    let scr_idx_init = 4; // max_chunk_u
    let scr_val_a = scr_idx_init + max_chunk_u; // chunk_buf (>= 16 for 16x16 transpose)
    let scr_val_b = scr_val_a + chunk_buf; // half_max (>= 16)
    let scr_idx_a = scr_val_b + half_max; // chunk_buf (>= 16)
    let scr_idx_b = scr_idx_a + chunk_buf; // half_max (>= 16)
    let scr_tmp = scr_idx_b + half_max; // half_max
    let scr_bw = scr_tmp + half_max; // half_max
    let scr_aw = scr_bw + half_max; // half_max
    let scr_is = scr_aw + half_max; // half_max
    let scr_best_v = scr_is + half_max; // 1
    let scr_best_hi = scr_best_v + 1; // 1
    let scr_best_lo = scr_best_hi + 1; // 1
    let scr_end = scr_best_lo + 1;

    let mut b = Ling3Builder::new();
    // Static index table [0.0, 1.0, ..., max_chunk_elems - 1], fetched ONCE into OUTPUT[scr_idx_init].
    let init_idx: Vec<f32> = (0..max_chunk_elems).map(|i| i as f32).collect();
    let off_idx = b.add_const(&init_idx);
    b.prefetch_const_1pe(off_idx, max_chunk_u, 1);
    b.emit_store_units(CLS_STORE, max_chunk_u, scr_idx_init, 1, true);

    for chunk in 0..num_chunks {
        let start = chunk * ARGMAX_CHUNK;
        let valid = (vocab - start).min(ARGMAX_CHUNK);
        let padded = valid.next_multiple_of(LANES);
        let chunk_u = units(4 * padded);

        // Copy this chunk's logits from INPUT into OUTPUT[scr_val_a].
        b.emit_input_copy_units(units(4 * start), chunk_u, scr_val_a);

        // Mask tail lanes past `valid` to (chunk[0], idx = 0) when `valid < padded`.
        let masked_tail = valid < padded;
        let init_idx_at = if masked_tail {
            let mut mask = vec![0.0f32; padded];
            mask[..valid].fill(1.0);
            let off_mask = b.add_const(&mask);
            b.prefetch_output_1pe(Some((scr_val_a, chunk_u, 1)), Some((scr_idx_init, chunk_u, 7)));
            b.prefetch_const_1pe(off_mask, chunk_u, 2);
            // Broadcast chunk[0] into all 16 lanes of bank 5.
            let mut ones = Ling3Builder::sram_alu_1pe(0x80, 1, 1, NO_EVENT, 3);
            ones.set_f32(17, 0.0);
            ones.set_f32(18, 1.0);
            b.push(ones);
            b.emit_copy_1pe(1, 1, 1, sram(1), 1, sram(4));
            let mut bc = Ling3Builder::sram_alu_1pe(0x8080, 1, 3, 4, 5);
            bc.set(75, (1 << 24) | (1 << 16) | 16);
            b.push(bc);
            // inv_mask = 1 - mask -> bank 3; val_masked = val * mask + chunk[0] * inv_mask.
            let mut inv_m = Ling3Builder::sram_alu_1pe(0x80, chunk_u, 2, NO_EVENT, 3);
            inv_m.set_f32(17, -1.0);
            inv_m.set_f32(18, 1.0);
            b.push(inv_m);
            b.emit_bin_1pe_repeat1(0x8080, chunk_u, 3, 5, 4);
            b.emit_bin_1pe(0x8080, chunk_u, 1, 2, 6, 1.0);
            b.emit_bin_1pe(0x4080, chunk_u, 6, 4, 1, 1.0);
            b.emit_bin_1pe(0x8080, chunk_u, 7, 2, 6, 1.0);
            b.emit_store_units(CLS_STORE, chunk_u, scr_val_a, 1, false);
            b.emit_store_units(CLS_STORE, chunk_u, scr_idx_a, 6, true);
            scr_idx_a
        } else {
            scr_idx_init
        };

        // Fold chunk_u units down to 1 unit.
        let mut cur_v = scr_val_a;
        let mut nxt_v = scr_val_b;
        let mut cur_i = init_idx_at;
        let mut nxt_i = scr_idx_b;
        let mut cur_u = chunk_u;
        let mut round = 0usize;
        while cur_u > 1 {
            let half = cur_u / 2;
            let odd = cur_u % 2;
            // On round 0 without a masked tail, indices are strictly ascending so a < b everywhere.
            let strict_a_lt_b = round == 0 && !masked_tail;
            b.emit_argmax_pair(
                cur_v,
                cur_v + half,
                cur_i,
                cur_i + half,
                half,
                strict_a_lt_b,
                scr_tmp,
                scr_bw,
                scr_aw,
                scr_is,
                nxt_v,
                nxt_i,
            );
            if odd == 1 {
                b.prefetch_output_1pe(Some((cur_v + 2 * half, 1, 1)), Some((cur_i + 2 * half, 1, 2)));
                b.emit_store_units(CLS_STORE, 1, nxt_v + half, 1, false);
                b.emit_store_units(CLS_STORE, 1, nxt_i + half, 2, true);
            }
            // After round 0, toggle between (scr_val_a/b) and (scr_idx_a/b) without clobbering scr_idx_init.
            if round == 0 && cur_i == scr_idx_init {
                cur_v = nxt_v;
                nxt_v = scr_val_a;
                cur_i = nxt_i;
                nxt_i = scr_idx_a;
            } else {
                std::mem::swap(&mut cur_v, &mut nxt_v);
                std::mem::swap(&mut cur_i, &mut nxt_i);
            }
            cur_u = half + odd;
            round += 1;
        }

        // Transpose the final 16 lanes of val and idx into 16 units each, then fold 16 -> 1.
        b.emit_broadcast_lanes_16(cur_v, nxt_v);
        b.emit_broadcast_lanes_16(cur_i, nxt_i);
        cur_v = nxt_v;
        nxt_v = if cur_v == scr_val_a { scr_val_b } else { scr_val_a };
        cur_i = nxt_i;
        nxt_i = if cur_i == scr_idx_a { scr_idx_b } else { scr_idx_a };
        cur_u = 16;
        while cur_u > 1 {
            let half = cur_u / 2;
            b.emit_argmax_pair(cur_v, cur_v + half, cur_i, cur_i + half, half, false, scr_tmp, scr_bw, scr_aw, scr_is, nxt_v, nxt_i);
            std::mem::swap(&mut cur_v, &mut nxt_v);
            std::mem::swap(&mut cur_i, &mut nxt_i);
            cur_u = half;
        }

        // Merge chunk `chunk` into (scr_best_v, scr_best_hi, scr_best_lo).
        if chunk == 0 {
            b.prefetch_output_1pe(Some((cur_v, 1, 1)), Some((cur_i, 1, 2)));
            let mut z = Ling3Builder::sram_alu_1pe(0x80, 1, 1, NO_EVENT, 3);
            z.set_f32(17, 0.0);
            z.set_f32(18, 0.0);
            b.push(z);
            b.emit_store_units(CLS_STORE, 1, scr_best_v, 1, false);
            b.emit_store_units(CLS_STORE, 1, scr_best_hi, 3, false);
            b.emit_store_units(CLS_STORE, 1, scr_best_lo, 2, true);
        } else {
            // best_hi < chunk strictly, so ties always keep best: single step_lt(best_v - cur_v).
            let lt = step_lt_pwl();
            b.emit_dram_add_units(scr_best_v, 1.0, cur_v, -1.0, 1, scr_tmp);
            b.emit_dram_act_units(scr_tmp, 1, &lt, scr_bw);
            b.prefetch_output_1pe(Some((scr_best_v, 1, 1)), Some((cur_v, 1, 2)));
            b.prefetch_output_1pe(Some((scr_best_lo, 1, 7)), Some((cur_i, 1, 8)));
            b.prefetch_output_1pe(Some((scr_best_hi, 1, 9)), Some((scr_bw, 1, 3)));
            let mut a_wins = Ling3Builder::sram_alu_1pe(0x80, 1, 3, NO_EVENT, 4);
            a_wins.set_f32(17, -1.0);
            a_wins.set_f32(18, 1.0);
            b.push(a_wins);
            let mut chunk_id = Ling3Builder::sram_alu_1pe(0x80, 1, 3, NO_EVENT, 10);
            chunk_id.set_f32(17, 0.0);
            chunk_id.set_f32(18, chunk as f32);
            b.push(chunk_id);
            // best_v
            b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 1, 4, 5));
            b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 2, 3, 6));
            b.push(Ling3Builder::sram_alu_1pe(0x4080, 1, 5, 6, 11));
            // best_hi
            b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 9, 4, 5));
            b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 10, 3, 6));
            b.push(Ling3Builder::sram_alu_1pe(0x4080, 1, 5, 6, 12));
            // best_lo
            b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 7, 4, 5));
            b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 8, 3, 6));
            b.push(Ling3Builder::sram_alu_1pe(0x4080, 1, 5, 6, 13));
            b.emit_store_units(CLS_STORE, 1, scr_best_v, 11, false);
            b.emit_store_units(CLS_STORE, 1, scr_best_hi, 12, false);
            b.emit_store_units(CLS_STORE, 1, scr_best_lo, 13, true);
        }
    }

    // Final layer: pack [best_val, best_chunk, best_local_idx, 0..] into OUTPUT[0..4].
    let mut m0 = [0.0f32; 16];
    let mut m1 = [0.0f32; 16];
    let mut m2 = [0.0f32; 16];
    m0[0] = 1.0;
    m1[1] = 1.0;
    m2[2] = 1.0;
    let off_m0 = b.add_const(&m0);
    let off_m1 = b.add_const(&m1);
    let off_m2 = b.add_const(&m2);

    b.prefetch_output_1pe(Some((scr_best_v, 1, 1)), Some((scr_best_hi, 1, 2)));
    b.prefetch_output_1pe(Some((scr_best_lo, 1, 3)), None);
    b.prefetch_const_1pe(off_m0, 1, 4);
    b.prefetch_const_1pe(off_m1, 1, 5);
    b.prefetch_const_1pe(off_m2, 1, 6);

    b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 1, 4, 7));
    b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 2, 5, 8));
    b.push(Ling3Builder::sram_alu_1pe(0x8080, 1, 3, 6, 9));
    b.push(Ling3Builder::sram_alu_1pe(0x4080, 1, 7, 8, 10));
    b.push(Ling3Builder::sram_alu_1pe(0x4080, 1, 10, 9, 11));
    b.emit_store_units(CLS_STORE, 1, 0, 11, false);

    // 3 zero units for OUTPUT[1..4].
    let mut z = Ling3Builder::sram_alu_1pe(0x80, 1, 1, NO_EVENT, 12);
    z.set_f32(17, 0.0);
    z.set_f32(18, 0.0);
    b.push(z);
    b.emit_copy_1pe(1, 1, 1, sram(12), 1, sram(12) + 1);
    b.emit_copy_1pe(1, 1, 1, sram(12), 1, sram(12) + 2);
    b.emit_store_units(CLS_STORE, 3, 1, 12, true);

    b.finish(padded_vocab, ARGMAX_OUT, scr_end, "Ling-3.0 exact-tie argmax on M1A")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ling3_ops_pass_static_checks() {
        let tp = two_plane_encode(1536).unwrap();
        assert_eq!(tp.input.shape_encoded, [1, 1536 + TWO_PLANE_PARAM_PAD]);
        assert_eq!(tp.output.shape_encoded, [1, 3072]);
        assert!(two_plane_encode(0).is_err());

        let add = residual_add(1536).unwrap();
        assert_eq!(add.input.shape_encoded, [1, 3072]);
        assert_eq!(add.output.shape_encoded, [1, 1536]);

        let bal = plus_balance(2048).unwrap();
        assert_eq!(bal.input.shape_encoded, [1, 4096]);
        assert_eq!(bal.output.shape_encoded, [1, PLUS_GAIN_PAD + 2048]);

        let des = plus_descale(8192).unwrap();
        assert_eq!(des.input.shape_encoded, [1, PLUS_GAIN_PAD + 8192]);
        assert_eq!(des.output.shape_encoded, [1, 8192]);

        let emb = embed_lookup(1536).unwrap();
        assert_eq!(emb.input.shape_encoded, [1, EMBED_DUMMY_IN]);
        assert_eq!(emb.output.shape_encoded, [1, 1536]);
        assert_eq!(emb.weight.len(), 4 * 1536);
        let gate = embed_lookup(16).unwrap();
        assert_eq!(gate.output.align_unit, 16);
        assert_eq!(gate.output.size, 64);

        let rms = rmsnorm_dynamic(1536, 1e-6).unwrap();
        assert_eq!(rms.input.shape_encoded, [1, 3072]);
        assert_eq!(rms.output.shape_encoded, [1, 1536]);
        assert!(rmsnorm_dynamic(1536, 0.0).is_err());

        for vocab in [50usize, 64, 1536, 157_184] {
            let am = argmax(vocab).unwrap();
            assert_eq!(am.input.shape_encoded, [1, vocab.next_multiple_of(LANES)]);
            assert_eq!(am.output.shape_encoded, [1, ARGMAX_OUT]);
        }
        assert!(argmax(0).is_err());
    }
}
