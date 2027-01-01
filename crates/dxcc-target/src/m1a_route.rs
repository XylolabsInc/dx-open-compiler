// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! MoE group-limited sigmoid router, weighted expert combine, and fused decode cut graphs on M1A (DX-M1).
//!
//! Covers five graph builders:
//! - [`selection`] / [`selection_with_bias`] / [`selection_keys_scores`]: group-limited top-8
//!   selection (8 groups of 16, group score = sum of top-2 keys, keep 4 groups, top-8 experts
//!   with lower-index tie breaking) and weight normalization (`scores[e] / (sum + 1e-20) * scale`)
//!   returning 128 FP32 masked weights (512 bytes);
//! - [`router`]: end-to-end graph from FP32 hidden state `[1, 1536]` through fused dynamic RMS
//!   scaling, device-side two-plane INT8 input split (using strided `dequant_plane`), two-plane
//!   INT8 gate matmul (`[128, 1536]` stacked as `256 x 1536`), fused 4-plane combine + unscale +
//!   8-table FP24 sigmoid + `expert_bias`, fused group-limited top-8 selection, and weight
//!   normalization (145 commands across 10 layers; bit-identical to the original 167-command /
//!   38-layer router in `dxcc-sim`);
//! - [`combine`]: slot-order weighted sum `sum_{i=0..7} w_i * y_i + shared` from zero over
//!   `INPUT = [8 weights (padded to 64 FP32), 8 expert outputs, shared expert output]`;
//! - [`out_router`] (Cut 1): fuses mixer output projection (`o_proj`/`dense`) + residual add +
//!   post-attention RMSNorm + [`router`] over `INPUT = [o(K) | hidden(1536)]` ->
//!   `OUTPUT = [weights(128) | n1(1536) | h1(1536)]`;
//! - [`combine_next`] (Cut 2): fuses [`combine`] + residual add + RMSNorm + optional next
//!   projection (`kda_in`, `mla_a`, or `head00`) over
//!   `INPUT = [w_pad(64) | h1(1536) | y_0..y_7(8*1536) | shared(1536)]` ->
//!   `OUTPUT = [h2_or_norm(1536) | next_out(N)]`.
//!
//! All emitted commands stay strictly inside the recorded M1A command set validated by `m1a_check`
//! and `dxcc-sim`.

use crate::m1a::{
    CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, DMA, DMA_INT8_IN, LANES, NO_EVENT, NONE4, Placement, UNIT,
    batch, pack_weights, plan_placed, sram, store, tile_commands, units,
};
use crate::m1a_check::{Regions, check, emission_issues};
use crate::m1a_cnn::{flush24, r24, t15};
use crate::m1a_graph::{Projection, Pwl};
use crate::m1a_pack::{self, Width, Widths};
use crate::{LinearSpec, MemRegion, NpuGraph, TargetError, TensorLayout};
use dxcc_command::{Command, encode};

pub const HIDDEN: usize = 1536;
pub const EXPERTS: usize = 128;
pub const GROUPS: usize = 8;
pub const GROUP_SIZE: usize = 16;
pub const KEEP_GROUPS: usize = 4;
pub const TOP_K: usize = 8;
/// Padded weight header width (FP32 elements) at the start of [`combine`]'s `INPUT` tensor.
/// Lanes `0..TOP_K` hold the 8 slot weights; lanes `TOP_K..COMBINE_WEIGHT_PAD` are ignored padding.
pub const COMBINE_WEIGHT_PAD: usize = LANES;
/// Total FP32 elements in [`combine`]'s `INPUT` tensor: `[w_pad(64), y_0..y_7(8*1536), shared(1536)]`.
pub const COMBINE_INPUT: usize = COMBINE_WEIGHT_PAD + (TOP_K + 1) * HIDDEN;
/// Total FP32 elements in [`combine_next`]'s `INPUT` tensor:
/// `[w_pad(64) | h1(1536) | y_0..y_7(8*1536) | shared(1536)]`.
pub const COMBINE_FUSED_INPUT: usize = COMBINE_WEIGHT_PAD + HIDDEN + (TOP_K + 1) * HIDDEN;

/// Maximum output channels per placed linear layer chunk (avoids split scale loads on DX-M1).
const MAX_LINEAR_CHUNK: usize = 4096;

const WEIGHT_EPS: f32 = 1e-20;
const DMA_SECOND: u32 = 0x0301;
const RMS_EPS: f32 = 1e-8;
const RMS_TARGET: f32 = 16.0;
const INPUT_PLANE_K: f32 = 256.0;
pub(crate) const SIGMOID_TABLES: usize = 8;
const SIGMOID_SEGS_HALF: usize = SIGMOID_TABLES * 7;
const SIGMOID_BOUND: f64 = 12.0;

// Reciprocal square root tables (same silicon-verified constants as `m1a_graph::rsqrt`).
// Covers [2^-30, 2^60] (~9.3e-10 .. 1.15e18) using three chained 15-breakpoint tables.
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

enum RouterOutput {
    Dense(u32),
    Compact,
}

/// Exact step function `1.0` for `x < threshold`, `0.0` for `x >= threshold`.
/// Uses strictly ascending breakpoints with `threshold` at index 7 (`partition_point(|&v| v <= x)`).
fn step_lt_at(threshold: f32) -> Pwl {
    Pwl {
        breaks: std::array::from_fn(|i| threshold + (i as f32 - 7.0)),
        slope: [0.0; 16],
        icpt: [1., 1., 1., 1., 1., 1., 1., 1., 0., 0., 0., 0., 0., 0., 0., 0.],
    }
}

/// Exact step function `1.0` for `x < 0.0`, `0.0` for `x >= 0.0`.
fn step_lt() -> Pwl {
    step_lt_at(0.0)
}

/// Exact step function `0.0` for `x < 0.0`, `1.0` for `x >= 0.0`.
fn step_ge() -> Pwl {
    Pwl {
        breaks: [-7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.],
        slope: [0.0; 16],
        icpt: [0., 0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 1.],
    }
}

fn sigmoid64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Build 8 disjoint 15-breakpoint PWL tables approximating `sigmoid(x)` across `(-inf, +inf)` to
/// FP24 precision (`~3e-5` max error). Adjacent tables share exact FP24 boundary knots so every
/// finite input lands in exactly one active segment while the other tables return `0.0`.
pub(crate) fn sigmoid_tables() -> [Pwl; SIGMOID_TABLES] {
    const GRID: usize = 2400;
    let dx = SIGMOID_BOUND / GRID as f64;
    let mut cum = vec![0.0f64; GRID + 1];
    let density = |x: f64| {
        let s = sigmoid64(x);
        let s2 = (s * (1.0 - s) * (1.0 - 2.0 * s)).abs();
        (s2 + 1e-6).sqrt()
    };
    let mut prev = density(0.0);
    for i in 1..=GRID {
        let cur = density(i as f64 * dx);
        cum[i] = cum[i - 1] + 0.5 * (prev + cur) * dx;
        prev = cur;
    }
    let total = cum[GRID];
    let mut pos = [0.0f32; SIGMOID_SEGS_HALF + 1];
    pos[0] = 0.0;
    pos[SIGMOID_SEGS_HALF] = SIGMOID_BOUND as f32;
    let mut g = 0usize;
    for j in 1..SIGMOID_SEGS_HALF {
        let target = total * (j as f64) / (SIGMOID_SEGS_HALF as f64);
        while g + 1 < GRID && cum[g + 1] < target {
            g += 1;
        }
        let span = cum[g + 1] - cum[g];
        let frac = if span > 0.0 { (target - cum[g]) / span } else { 0.0 };
        pos[j] = flush24(t15(((g as f64 + frac) * dx) as f32));
        debug_assert!(pos[j] > pos[j - 1]);
    }
    debug_assert!(pos[SIGMOID_SEGS_HALF] > pos[SIGMOID_SEGS_HALF - 1]);

    let mut knots = [0.0f32; 2 * SIGMOID_SEGS_HALF + 1];
    for j in 1..=SIGMOID_SEGS_HALF {
        knots[SIGMOID_SEGS_HALF - j] = -pos[j];
        knots[SIGMOID_SEGS_HALF + j] = pos[j];
    }

    let left_tail = r24(0.5 * sigmoid64(-SIGMOID_BOUND));
    std::array::from_fn(|t| {
        let base = 14 * t;
        let breaks: [f32; 15] = std::array::from_fn(|i| knots[base + i]);
        let mut slope = [0.0f32; 16];
        let mut icpt = [0.0f32; 16];
        if t == 0 {
            icpt[0] = left_tail;
        }
        for j in 1..15 {
            let a = f64::from(breaks[j - 1]);
            let b = f64::from(breaks[j]);
            let fa = sigmoid64(a);
            let fb = sigmoid64(b);
            let m = r24((fb - fa) / (b - a));
            let m64 = f64::from(m);
            let mut d_min = f64::INFINITY;
            let mut d_max = f64::NEG_INFINITY;
            for step in 0..=8 {
                let x = a + (b - a) * (step as f64) / 8.0;
                let d = sigmoid64(x) - m64 * x;
                d_min = d_min.min(d);
                d_max = d_max.max(d);
            }
            slope[j] = m;
            icpt[j] = r24(0.5 * (d_min + d_max));
        }
        if t + 1 == SIGMOID_TABLES {
            icpt[15] = 1.0;
        }
        Pwl { breaks, slope, icpt }
    })
}

/// Split an FP32 `[EXPERTS, HIDDEN]` gate matrix into two per-row symmetric INT8 weight planes
/// stacked vertically into `[2 * EXPERTS, HIDDEN]` (`[Q_hi; Q_lo]`) with exact FP24 row scales
/// `[s_hi; s_lo]` and zero biases.
fn quantize_gate_two_plane(gate: &[f32]) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let mut q_hi = vec![0i8; EXPERTS * HIDDEN];
    let mut q_lo = vec![0i8; EXPERTS * HIDDEN];
    let mut s_hi = vec![0.0f32; EXPERTS];
    let mut s_lo = vec![0.0f32; EXPERTS];
    let mut rem = vec![0.0f64; HIDDEN];

    for e in 0..EXPERTS {
        let row = &gate[e * HIDDEN..(e + 1) * HIDDEN];
        let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sh = flush24(r24(f64::from(amax) / 127.0));
        if sh == 0.0 {
            continue;
        }
        s_hi[e] = sh;
        let sh64 = f64::from(sh);
        let mut rem_amax = 0.0f64;
        for (j, &w) in row.iter().enumerate() {
            let q = (f64::from(w) / sh64).round_ties_even().clamp(-127.0, 127.0) as i8;
            q_hi[e * HIDDEN + j] = q;
            let r = f64::from(w) - f64::from(q) * sh64;
            rem[j] = r;
            rem_amax = rem_amax.max(r.abs());
        }
        let sl = flush24(r24(rem_amax / 127.0));
        if sl == 0.0 {
            continue;
        }
        s_lo[e] = sl;
        let sl64 = f64::from(sl);
        for (j, &r) in rem.iter().enumerate() {
            q_lo[e * HIDDEN + j] = (r / sl64).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }

    let mut q = Vec::with_capacity(2 * EXPERTS * HIDDEN);
    q.extend_from_slice(&q_hi);
    q.extend_from_slice(&q_lo);
    let mut s = Vec::with_capacity(2 * EXPERTS);
    s.extend_from_slice(&s_hi);
    s.extend_from_slice(&s_lo);
    let b = vec![0.0f32; 2 * EXPERTS];
    (q, s, b)
}

struct RouteBuilder {
    cmds: Vec<Command>,
    weight: Vec<u8>,
    layer: u32,
    packed: Vec<(u32, u8)>,
}

impl RouteBuilder {
    fn new() -> Self {
        Self { cmds: Vec::new(), weight: Vec::new(), layer: 0, packed: Vec::new() }
    }

    fn push(&mut self, mut c: Command) {
        c.set_halves(2, self.layer, self.cmds.len() as u32);
        self.cmds.push(c);
    }

    /// Append a 64-byte aligned FP32 constant to WEIGHT and return its unit offset.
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

    /// Copy `ch` FP32 values (64-aligned) from `INPUT` at `src_unit`, scaled by `scale`, into
    /// `OUTPUT` at `dst_at` and close the layer with `CLS_STORE` (`w125 = 2`).
    fn emit_input_copy_scaled(&mut self, src_unit: u32, ch: usize, scale: f32, dst_at: u32) {
        assert!(ch >= LANES && ch.is_multiple_of(LANES));
        let u = units(4 * ch);
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4040_2000);
        c.set(13, 0x80);
        c.set_f32(17, scale);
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
        c.set_halves(134, DMA, u);
        c.set(135, u);
        c.set(136, src_unit);
        c.set(137, u);
        c.set(138, sram(0));
        Self::set_second_block(&mut c, u);
        self.push(c);
        self.emit_store(CLS_STORE, ch, dst_at, 1, None, true);
        self.layer += 1;
    }

    /// Copy `ch` FP32 values (64-aligned) from `INPUT` at `src_unit` into `OUTPUT` at `dst_at`
    /// and close the layer with `CLS_STORE` (`w125 = 2`), matching `m1a_graph::input_copy_slice`.
    fn emit_input_copy(&mut self, src_unit: u32, ch: usize, dst_at: u32) {
        self.emit_input_copy_scaled(src_unit, ch, 1.0, dst_at);
    }

    /// Quantize `k` FP32 values (64-aligned) from `INPUT` at `src_unit` as a single INT8 plane
    /// into `OUTPUT` at `dst_at`, closing the layer with `CLS_STORE_INPUT`.
    fn emit_input_quant_flat(&mut self, src_unit: u32, k: usize, inv: f32, off: f32, dst_at: u32) -> Result<(), TargetError> {
        let cmds = batch::input_commands(k, 1, inv, off, dst_at)?;
        for mut c in cmds {
            if c.high(134) != 0 {
                c.set(136, c.get(136) + src_unit);
            }
            self.push(c);
        }
        self.layer += 1;
        Ok(())
    }

    /// Scale `ch` FP32 values (64-aligned) from `OUTPUT[src_at]` by `scale` into `OUTPUT[dst_at]`.
    fn emit_dram_scale(&mut self, src_at: u32, ch: usize, scale: f32, dst_at: u32) {
        assert!(ch >= LANES && ch.is_multiple_of(LANES));
        let u = units(4 * ch);
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4040_2000);
        c.set(13, 0x80);
        c.set_f32(17, scale);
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
        self.emit_store(CLS_STORE, ch, dst_at, 1, None, true);
        self.layer += 1;
    }

    /// Add `sa * A + sb * B` (`ch` FP32 values, 64-aligned) where `A` is in `INPUT` (if
    /// `a_from_input`) or `OUTPUT`, and `B` is in `OUTPUT`, storing into `OUTPUT[dst_at]`.
    #[allow(clippy::too_many_arguments)]
    fn emit_dram_add(&mut self, a_at: u32, a_from_input: bool, sa: f32, b_at: u32, sb: f32, ch: usize, dst_at: u32) {
        assert!(ch >= LANES && ch.is_multiple_of(LANES));
        let u = units(4 * ch);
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
        c.set_halves(134, if a_from_input { DMA } else { DMA_INT8_IN }, u);
        c.set(135, u);
        c.set(136, a_at);
        c.set(137, u);
        c.set(138, sram(2));
        Self::set_second_block(&mut c, u);
        self.push(c);
        self.emit_store(CLS_STORE, ch, dst_at, 1, None, true);
        self.layer += 1;
    }

    /// Store `ch` values from `bank` into `OUTPUT` at `dst_at` (with optional interleaved plane stride).
    fn emit_store(&mut self, cls: u32, ch: usize, dst_at: u32, bank: u8, plane: Option<(usize, usize)>, end_of_layer: bool) {
        let mut c = Command::default();
        c.set(0, cls);
        c.set_halves(94, ch.max(LANES) as u32, 0);
        c.set(120, NONE4);
        c.set(125, if end_of_layer { 2 } else { 0 });
        let is_int8 = cls == CLS_STORE_INPUT;
        match plane {
            None => {
                let u = units(if is_int8 { ch } else { 4 * ch });
                store(&mut c, 139, u, dst_at, sram(u32::from(bank)));
            }
            Some((i, n)) => {
                assert!(is_int8 && ch.is_multiple_of(LANES));
                c.set_halves(139, 0x4000 | (ch / LANES) as u32, 1);
                c.set(140, n as u32);
                c.set(141, dst_at + i as u32);
                c.set(142, 1);
                c.set(143, sram(u32::from(bank)));
            }
        }
        c.set(205, NONE4);
        self.push(c);
    }

    /// Dual-PE FP32 store (`end_of_layer` sets `w125 = 2, w210 = 2` and advances the layer;
    /// mid-layer stores set `w125 = 0, w210 = 0`).
    fn emit_store_2pe_flags(&mut self, ch_total: usize, pe0: (u32, u32, u8), pe1: (u32, u32, u8), end_of_layer: bool) {
        let mut c = Command::default();
        c.set(0, CLS_STORE);
        let w94 = ch_total.max(LANES) as u32;
        let flag = if end_of_layer { 2 } else { 0 };
        c.set_halves(94, w94, 0);
        c.set(120, NONE4);
        c.set(125, flag);
        store(&mut c, 139, pe0.1, pe0.0, sram(u32::from(pe0.2)));
        c.set_halves(179, w94, 0);
        c.set(205, NONE4);
        c.set(210, flag);
        store(&mut c, 224, pe1.1, pe1.0, sram(u32::from(pe1.2)));
        self.push(c);
        if end_of_layer {
            self.layer += 1;
        }
    }

    /// Dual-PE FP32 store ending a dual-PE layer (`w125 = 2, w210 = 2`).
    fn emit_store_2pe(&mut self, ch_total: usize, pe0: (u32, u32, u8), pe1: (u32, u32, u8)) {
        self.emit_store_2pe_flags(ch_total, pe0, pe1, true);
    }

    /// Quantize FP32 `OUTPUT[src_at]` (`ch` channels) through `pwl` to INT8 at `OUTPUT[dst_at]`.
    fn emit_quant_act(&mut self, src_at: u32, ch: usize, pwl: &Pwl, dst_at: u32, plane: Option<(usize, usize)>) {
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
        self.emit_store(CLS_STORE_INPUT, ch, dst_at, 1, plane, true);
        self.layer += 1;
    }

    /// Dequantize INT8 `OUTPUT[src_at]` (`ch` channels), optionally reading interleaved plane
    /// `i` of `n` (`Some((i, n))`), as `scale * x + off` to FP32 `OUTPUT[dst_at]`.
    fn emit_dequant_plane(&mut self, src_at: u32, plane: Option<(usize, usize)>, ch: usize, scale: f32, off: f32, dst_at: u32) {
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
        match plane {
            None => {
                c.set_halves(134, DMA_INT8_IN, q);
                c.set(135, q);
                c.set(136, src_at);
                c.set(137, q);
            }
            Some((i, n)) => {
                c.set_halves(134, 0xC000 | q, 1);
                c.set(135, n as u32);
                c.set(136, src_at + i as u32);
                c.set(137, 1);
            }
        }
        c.set(138, sram(0));
        c.set(177, 0x8001_0000);
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
        self.push(c);
        self.emit_store(CLS_STORE, ch, dst_at, 1, None, true);
        self.layer += 1;
    }

    /// Fused single-PE residual add (`INPUT[input_a_at] + OUTPUT[output_b_at]`) + optional
    /// mid-layer store of the residual sum + RMSNorm (`gamma`, `eps`) + closing store of the
    /// normed vector into `OUTPUT[norm_dst_at]`.
    #[allow(clippy::too_many_arguments)]
    fn emit_add_rmsnorm_from_input(
        &mut self,
        input_a_at: u32,
        output_b_at: u32,
        ch: usize,
        sum_dst_at: Option<u32>,
        gamma: &[f32],
        eps: f32,
        norm_dst_at: u32,
    ) {
        assert_eq!(gamma.len(), ch);
        assert!(ch >= LANES && ch.is_multiple_of(LANES));
        let u = units(4 * ch);
        let off_gamma = self.add_const(gamma);
        // 1. Prefetch RMSNorm gamma into bank 4.
        self.prefetch_const_1pe(off_gamma, u, 4);

        // 2. Add INPUT[input_a_at] + OUTPUT[output_b_at] -> SRAM bank 1.
        let mut add = Command::default();
        add.set(0, CLS_ELEMENTWISE);
        add.set(1, 0x4040_2000);
        add.set(13, 0x6080);
        add.set_f32(17, 1.0);
        add.set_f32(21, 1.0);
        add.set(83, 1);
        add.set_halves(85, u, u);
        add.set_halves(86, u, 1);
        add.set(87, 1);
        add.set_halves(88, u, u);
        add.set(89, 0x1_0000);
        add.set(92, 0x8001_0004);
        add.set_halves(94, LANES as u32, 0);
        add.set(102, 0x41_0000);
        add.set(113, 0x2000_0000 | u);
        add.set(114, u);
        add.set(115, 1);
        add.set(116, u);
        add.set(118, 4);
        add.set_bytes(120, [0, NO_EVENT, 1, 2]);
        add.set(125, 1);
        add.set_halves(126, DMA_SECOND, u);
        add.set(127, u);
        add.set(128, output_b_at);
        add.set(129, sram(0));
        add.set_halves(134, DMA, u);
        add.set(135, u);
        add.set(136, input_a_at);
        add.set(137, u);
        add.set(138, sram(2));
        Self::set_second_block(&mut add, u);
        self.push(add);

        // 3. Optional mid-layer store of the residual sum (bank 1) before overwriting it.
        if let Some(dst) = sum_dst_at {
            self.emit_store(CLS_STORE, ch, dst, 1, None, false);
        }

        // 4. RMSNorm in SRAM: h^2 -> sum -> mean + eps -> rsqrt -> h * rsqrt -> * gamma -> store.
        self.push(Self::sram_alu_1pe(0xa0, u, 1, NO_EVENT, 6));
        self.emit_sum_1pe(ch as u32, 1, 6, 0);
        let mut mean = Self::sram_alu_1pe(0x80, 1, 0, NO_EVENT, 2);
        mean.set_f32(17, 1.0 / ch as f32);
        mean.set_f32(18, eps);
        self.push(mean);
        self.emit_rsqrt();

        let mut broadcast = Self::sram_alu_1pe(0x8080, u, 1, 0, 6);
        broadcast.set(75, (1 << 24) | (u << 16) | ch as u32);
        self.push(broadcast);

        self.emit_bin_1pe(0x8080, u, 6, 4, 1, 1.0);
        self.emit_store(CLS_STORE, ch, norm_dst_at, 1, None, true);
        self.layer += 1;
    }

    /// Emit one placed linear layer (`pixels = 1` or `2`, `n` a 64-aligned multiple <= 4096) and
    /// record its layer for weight packing when `wbits < 8`.
    #[allow(clippy::too_many_arguments)]
    fn emit_linear_placed(
        &mut self,
        k: usize,
        n: usize,
        pixels: usize,
        dram_in: u32,
        dram_out: u32,
        q: &[i8],
        s: &[f32],
        b: &[f32],
        wbits: u8,
    ) -> Result<(), TargetError> {
        let w_base = units(self.weight.len());
        let place = Placement {
            layer: Some(self.layer),
            dram_in: Some(dram_in),
            dram_out: Some(dram_out),
            weights: Some((w_base, w_base + (n / 16) as u32, w_base + units(8 * n))),
        };
        let plan = plan_placed(LinearSpec { k, n, flat_input: false }, pixels, place)?;
        let packed = pack_weights(&plan, q, s, b)?;
        self.weight.extend(packed);
        let lin_cmds = tile_commands(&plan, self.cmds.len());
        self.cmds.extend(lin_cmds);
        if wbits < 8 {
            self.packed.push((self.layer, wbits));
        }
        self.layer += 1;
        Ok(())
    }

    /// Quantize `sa * OUTPUT[a_at] + sb * OUTPUT[b_at]` (`ch` channels) to INT8 at `OUTPUT[dst_at]`.
    #[allow(clippy::too_many_arguments)]
    fn emit_quant_add_scaled(&mut self, a_at: u32, b_at: u32, ch: usize, sa: f32, sb: f32, dst_at: u32, plane: Option<(usize, usize)>) {
        let q = units(ch);
        let u = units(4 * ch);
        let ch32 = ch as u32;
        let mut c = Command::default();
        c.set(0, CLS_INPUT_CONVERT);
        c.set(1, 0x4040_2000);
        c.set(13, 0x60_6088);
        c.set(14, 0x7F);
        c.set(15, 0xFFFF_FF80);
        c.set_f32(17, sb);
        c.set_f32(19, 0.0);
        c.set_f32(21, sa);
        c.set(83, 0x41);
        c.set_halves(85, u, 4);
        c.set_halves(86, u, 1);
        c.set(87, 0x4_0001);
        c.set_halves(88, 4, u);
        c.set(89, 0x1_0004);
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
        Self::set_second_block(&mut c, q);
        self.push(c);
        self.emit_store(CLS_STORE_INPUT, ch, dst_at, 1, plane, true);
        self.layer += 1;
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

    /// Fetch one raw FP32 constant from WEIGHT into a PE0 SRAM bank (`w125 = 0x40, w210 = 0`).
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

    /// Single-channel PE0 main SRAM-to-SRAM copy (`0xD0xx`, `w125 = 0, w210 = 0`), matching
    /// `m1a_cnn::halo_copies`.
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

    /// Fetch one or two raw FP32 constants from WEIGHT into SRAM banks.
    fn prefetch_const(&mut self, pe0: (u32, u32, u8), pe1: Option<(u32, u32, u8)>) {
        let mut c = Command::default();
        c.set(120, NONE4);
        c.set(125, 0x40);
        c.set(130, DMA);
        c.set_halves(131, pe0.1, pe0.1);
        c.set(132, pe0.0);
        c.set(133, sram(u32::from(pe0.2)));
        c.set(205, NONE4);
        if let Some((off, u, bank)) = pe1 {
            c.set(210, 0x40);
            c.set(215, DMA);
            c.set_halves(216, u, u);
            c.set(217, off);
            c.set(218, sram(u32::from(bank)));
        }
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

    /// Dual-PE SRAM ALU command (`word 83 = 0`, `word 177 = 0x8001_0004`).
    fn sram_alu_2pe(op: u32, u: u32, pe0: (u8, u8, u8), pe1: (u8, u8, u8)) -> Command {
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4000_0000);
        c.set(13, op);
        c.set_f32(17, 1.0);
        if pe0.1 != NO_EVENT || op == 0xa0 {
            c.set_f32(21, 1.0);
        }
        for (b, (src, rhs, dst)) in [(0, pe0), (85, pe1)] {
            c.set_halves(85 + b, u, 0);
            c.set(92 + b, 0x8001_0004);
            c.set_halves(94 + b, LANES as u32, 0);
            c.set(102 + b, 0x41_0000);
            c.set(116 + b, u);
            c.set(118 + b, 4);
            c.set_bytes(120 + b, [src, NO_EVENT, dst, rhs]);
            c.set(125 + b, 1);
        }
        c
    }

    /// Dual-PE SRAM PWL table without range-reduction shifts (`word 71 = 0`).
    fn emit_table_2pe(&mut self, u: u32, pwl: &Pwl, scale: f32, bias: f32, pe0: (u8, u8), pe1: (u8, u8)) {
        let mut c = Self::sram_alu_2pe(0x1080, u, (pe0.0, NO_EVENT, pe0.1), (pe1.0, NO_EVENT, pe1.1));
        c.set_f32(17, scale);
        c.set_f32(18, bias);
        pwl.write(&mut c);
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

    /// Dual-PE SRAM row sum (`mode = 4`; arbitrary `rows` with `n * rows <= 2048`).
    fn emit_sum_2pe(&mut self, width: u32, rows: u32, pe0: (u8, u8), pe1: (u8, u8)) {
        let n = width.div_ceil(16);
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4080_2000);
        for (b, (src, dst)) in [(0, pe0), (85, pe1)] {
            c.set(92 + b, 0x8001_000a);
            c.set_halves(94 + b, LANES as u32, 0);
            c.set(102 + b, 0x41_0000);
            c.set(116 + b, rows.div_ceil(16));
            c.set(118 + b, 4);
            c.set_bytes(120 + b, [src, NO_EVENT, dst, NO_EVENT]);
            c.set(121 + b, (4 << 24) | (width << 8) | n);
            c.set_halves(122 + b, n * rows, rows);
            c.set(125 + b, 1);
        }
        self.push(c);
    }

    /// Copy `u` contiguous units on PE0 and PE1 main channels inside SRAM (`copy-sram`).
    fn emit_copy_pair(&mut self, pe0: (u32, u32, u32), pe1: (u32, u32, u32)) {
        let mut c = Command::default();
        c.set(120, NONE4);
        c.set(205, NONE4);
        for (b, (src, dst, u)) in [(0, pe0), (85, pe1)] {
            c.set_halves(134 + b, 0xD001, u);
            c.set(135 + b, u);
            c.set(136 + b, src);
            c.set(137 + b, u);
            c.set(138 + b, dst);
        }
        self.push(c);
    }

    /// Emit 3-table reciprocal square root on 1 unit: reads `v` from bank 2, uses scratch banks
    /// 0 and 6, leaves `rsqrt(v)` in bank 0 (overwriting bank 2).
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

    /// Core selection + weight normalization chain in SRAM.
    ///
    /// Precondition:
    /// - `scores[0..128]` live in bank 1 (`B_SC`, 8 units);
    /// - `keys[0..128]` live in `key_bank` (bank 1 when `scores == keys`, or bank 2).
    ///
    /// Postcondition:
    /// - 128 masked, normalized, scaled FP32 weights stored to `OUTPUT` offset 0 (512 bytes).
    fn emit_selection_and_weights(&mut self, key_bank: u8, scale: f32) {
        const B_SC: u8 = 1;
        const B_DUMMY: u8 = 17;

        let lt = step_lt();
        let ge = step_ge();

        // Constant matrices in WEIGHT (all 64-byte aligned, pure FP32).
        let mut l16 = vec![0.0f32; GROUP_SIZE * GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            for j in 0..i {
                l16[i * GROUP_SIZE + j] = 1.0;
            }
        }
        let mut m_g8 = [0.0f32; GROUP_SIZE];
        m_g8[..GROUPS].fill(1.0);
        let mut l_g8 = vec![0.0f32; GROUP_SIZE * GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            for j in 0..i.min(GROUPS) {
                l_g8[i * GROUP_SIZE + j] = 1.0;
            }
        }
        let mut l128_top = vec![0.0f32; 64 * EXPERTS];
        for i in 0..64 {
            for j in 0..i {
                l128_top[i * EXPERTS + j] = 1.0;
            }
        }
        let mut l128_bot = vec![0.0f32; 64 * EXPERTS];
        for i in 0..64 {
            for j in 0..(64 + i) {
                l128_bot[i * EXPERTS + j] = 1.0;
            }
        }

        let off_l16 = self.add_const(&l16); // 16 units
        let off_z64 = self.add_const(&vec![0.0f32; 64 * 16]); // 64 units
        let off_l_g8 = self.add_const(&l_g8); // 16 units
        let off_m_g8 = self.add_const(&m_g8); // 1 unit
        let off_z16 = self.add_const(&vec![0.0f32; 16 * 16]); // 16 units
        let off_ones8 = self.add_const(&[1.0f32; EXPERTS]); // 8 units
        let off_l128_top = self.add_const(&l128_top); // 512 units
        let off_l128_bot = self.add_const(&l128_bot); // 512 units

        // ---- Stage 1: Group top-2 (8 groups of 16 -> 8 group scores in bank 14) ----
        // Split keys[0..128] -> K0 (bank 3, 4u) and K1 (bank 4, 4u).
        self.emit_copy_pair((sram(u32::from(key_bank)), sram(3), 4), (sram(u32::from(key_bank)) + 4, sram(4), 4));

        // Fetch L16 (16u -> bank 5) and Z64 (64u -> bank 6).
        self.prefetch_const((off_l16, 16, 5), Some((off_z64, 64, 6)));

        // Repeat K0 (4u) 16 times into bank 7, K1 (4u) 16 times into bank 8:
        // unit (4 * r + g) holds group g's 16 keys.
        let mut rep = Self::sram_alu_2pe(0x4080, 64, (6, 3, 7), (6, 4, 8));
        for b in [0, 85] {
            rep.set(87 + b, 1);
            rep.set_halves(88 + b, 4, 0);
            rep.set_halves(89 + b, 16, 0);
        }
        self.push(rep);

        // Transpose [16 rows x 4 group units] -> [4 groups x 16 repeated units] into banks 9 & 10.
        // Command 1 moves groups 0,1,2 (PE0) and 4,5,6 (PE1) via all 3 SRAM copy channels per PE.
        let mut cp1 = Command::default();
        cp1.set(120, NONE4);
        cp1.set(125, 0x40);
        cp1.set(205, NONE4);
        cp1.set(210, 0x40);
        for (b, src_b, dst_b) in [(0, 7u32, 9u32), (85, 8u32, 10u32)] {
            // Channel 0 (second): group +0
            cp1.set_halves(126 + b, 0x340 | 16, 1);
            cp1.set(127 + b, 4);
            cp1.set(128 + b, sram(src_b));
            cp1.set(129 + b, sram(dst_b));
            // Channel 1 (weight): group +1
            cp1.set(130 + b, 0x5000 | 16);
            cp1.set_halves(131 + b, 1, 4);
            cp1.set(132 + b, sram(src_b) + 1);
            cp1.set(133 + b, sram(dst_b) + 16);
            // Channel 2 (main): group +2
            cp1.set_halves(134 + b, 0xD000 | 16, 1);
            cp1.set(135 + b, 4);
            cp1.set(136 + b, sram(src_b) + 2);
            cp1.set(137 + b, 1);
            cp1.set(138 + b, sram(dst_b) + 32);
        }
        self.push(cp1);

        // Command 2 moves group 3 (PE0) and group 7 (PE1).
        let mut cp2 = Command::default();
        cp2.set(120, NONE4);
        cp2.set(205, NONE4);
        for (b, src_b, dst_b) in [(0, 7u32, 9u32), (85, 8u32, 10u32)] {
            cp2.set_halves(134 + b, 0xD000 | 16, 1);
            cp2.set(135 + b, 4);
            cp2.set(136 + b, sram(src_b) + 3);
            cp2.set(137 + b, 1);
            cp2.set(138 + b, sram(dst_b) + 48);
        }
        self.push(cp2);

        // D[g, i, j] = key[g, j] - key[g, i] via row-scalar broadcast subtract (width=16, 64 rows/PE).
        let mut sub_g = Self::sram_alu_2pe(0xC080, 64, (9, 3, 7), (10, 4, 8));
        sub_g.set(75, (1 << 24) | (1 << 16) | 16);
        self.push(sub_g);

        // Exact pairwise beat matrix with lower-index tie-breaking:
        // gt = [key[g,j] > key[g,i]], ge = [key[g,j] >= key[g,i]], eq = ge - gt,
        // beats = gt + eq * L16.
        self.emit_table_2pe(64, &lt, -1.0, 0.0, (7, 9), (8, 10)); // GT0 (9), GT1 (10)
        self.emit_table_2pe(64, &ge, 1.0, 0.0, (7, 11), (8, 12)); // GE0 (11), GE1 (12)
        self.push(Self::sram_alu_2pe(0xC080, 64, (11, 9, 7), (12, 10, 8))); // EQ0 (7), EQ1 (8)
        let mut tie_g = Self::sram_alu_2pe(0x8080, 64, (7, 5, 11), (8, 5, 12)); // TIE0 (11), TIE1 (12)
        for b in [0, 85] {
            tie_g.set(87 + b, 1);
            tie_g.set_halves(88 + b, 16, 0);
            tie_g.set_halves(89 + b, 4, 0);
        }
        self.push(tie_g);
        self.push(Self::sram_alu_2pe(0x4080, 64, (9, 11, 7), (10, 12, 8))); // B0 (7), B1 (8)

        // Row sums -> in-group ranks RG0 (bank 9, 4u) and RG1 (bank 10, 4u).
        self.emit_sum_2pe(16, 64, (7, 9), (8, 10));

        // top2_mask = [rank_g < 2] -> T2M0 (bank 7, 4u), T2M1 (bank 8, 4u).
        self.emit_table_2pe(4, &lt, 1.0, -1.5, (9, 7), (10, 8));

        // top2_vals = top2_mask * K -> T2V0 (bank 9, 4u), T2V1 (bank 10, 4u).
        self.push(Self::sram_alu_2pe(0x8080, 4, (7, 3, 9), (8, 4, 10)));

        // Concatenate T2V0 + T2V1 into bank 7 (8u = 8 groups of 16).
        self.emit_copy_pair((sram(9), sram(7), 4), (sram(10), sram(7) + 4, 4));

        // Sum each group of 16 -> group_scores[0..8] in bank 14 (1u, padded with 8 zeros).
        // Dual-PE so rows=8 is permitted; PE1 writes to scratch bank 17.
        self.emit_sum_2pe(16, 8, (7, 14), (7, B_DUMMY));

        // ---- Stage 2: Keep 4 best groups (8x8 inside 16x16 -> expert_group_mask in bank 13) ----
        self.prefetch_const((off_l_g8, 16, 5), Some((off_m_g8, 1, 6)));
        self.prefetch_const((off_z16, 16, 7), Some((off_ones8, 8, 8)));

        // Repeat group_scores (1u, bank 14) 16 times into bank 9 (16u).
        let mut rep_gs = Self::sram_alu_1pe(0x4080, 16, 7, 14, 9);
        rep_gs.set(87, 1);
        rep_gs.set_halves(88, 1, 0);
        rep_gs.set_halves(89, 16, 0);
        self.push(rep_gs);

        // D_G[r, c] = group_scores[c] - group_scores[r] -> bank 10 (16u).
        let mut sub_gs = Self::sram_alu_1pe(0xC080, 16, 9, 14, 10);
        sub_gs.set(75, (1 << 24) | (1 << 16) | 16);
        self.push(sub_gs);

        // Exact group comparison over valid columns 0..8 only (masking 8..15 by M_G8 and L_G8).
        self.emit_table_2pe(16, &lt, -1.0, 0.0, (10, 9), (10, B_DUMMY)); // GT_G (9)
        self.emit_table_2pe(16, &ge, 1.0, 0.0, (10, 11), (10, B_DUMMY)); // GE_G (11)
        let mut eq_gs = Self::sram_alu_1pe(0xC080, 16, 11, 9, 10); // EQ_G (10)
        eq_gs.set(87, 1);
        eq_gs.set_halves(88, 16, 0);
        eq_gs.set_halves(89, 1, 0);
        self.push(eq_gs);

        let mut gt_valid = Self::sram_alu_1pe(0x8080, 16, 9, 6, 11); // GTV (11) = GT_G * M_G8
        gt_valid.set(87, 1);
        gt_valid.set_halves(88, 1, 0);
        gt_valid.set_halves(89, 16, 0);
        self.push(gt_valid);

        let mut tie_gs = Self::sram_alu_1pe(0x8080, 16, 10, 5, 9); // TIE_G (9) = EQ_G * L_G8
        tie_gs.set(87, 1);
        tie_gs.set_halves(88, 16, 0);
        tie_gs.set_halves(89, 1, 0);
        self.push(tie_gs);

        let mut beats_gs = Self::sram_alu_1pe(0x4080, 16, 11, 9, 10); // BG (10) = GTV + TIE_G
        beats_gs.set(87, 1);
        beats_gs.set_halves(88, 16, 0);
        beats_gs.set_halves(89, 1, 0);
        self.push(beats_gs);

        // Row sum (width=16, rows=16) -> group_rank[0..8] in bank 9 (1u).
        self.emit_sum_1pe(16, 16, 10, 9);

        // group_mask = [group_rank < 4] -> bank 10 (1u).
        self.emit_table_2pe(1, &lt, 1.0, -3.5, (9, 10), (9, B_DUMMY));

        // Expand group_mask[0..8] to expert_group_mask[0..128] in bank 13 (8u).
        let mut egm = Self::sram_alu_1pe(0x8080, 8, 8, 10, 13);
        egm.set(75, (1 << 24) | (1 << 16) | 16);
        self.push(egm);

        // ---- Stage 3: Global top-8 among kept groups (128x128 on 2 PEs -> bank 14) ----
        self.prefetch_const((off_l128_top, 512, 5), Some((off_l128_bot, 512, 6)));

        // Z512 = 0.0 * L128_TOP + 0.0 -> bank 7 (512u, zero extra WEIGHT bytes).
        let mut z512 = Self::sram_alu_1pe(0x80, 512, 5, NO_EVENT, 7);
        z512.set_f32(17, 0.0);
        z512.set_f32(18, 0.0);
        self.push(z512);

        // M0 = 64 copies of keys[0..128] -> bank 8 (512u), shared read-only by both PEs.
        let mut m0 = Self::sram_alu_1pe(0x4080, 512, 7, key_bank, 8);
        m0.set(87, 1);
        m0.set_halves(88, 8, 0);
        m0.set_halves(89, 64, 0);
        self.push(m0);

        // D0[r, j] = key[j] - key[r] (bank 7), D1[r, j] = key[j] - key[64 + r] (bank 9).
        let mut sub_all = Self::sram_alu_2pe(0xC080, 512, (8, 3, 7), (8, 4, 9));
        sub_all.set(75, (1 << 24) | (8 << 16) | 128);
        self.push(sub_all);

        // Exact pairwise beats with lower-index tie-breaking (2 PEs, 512u each).
        self.emit_table_2pe(512, &lt, -1.0, 0.0, (7, 8), (9, 10)); // GT0 (8), GT1 (10)
        self.emit_table_2pe(512, &ge, 1.0, 0.0, (7, 11), (9, 12)); // GE0 (11), GE1 (12)
        self.push(Self::sram_alu_2pe(0xC080, 512, (11, 8, 7), (12, 10, 9))); // EQ0 (7), EQ1 (9)
        self.push(Self::sram_alu_2pe(0x8080, 512, (7, 5, 11), (9, 6, 12))); // TIE0 (11), TIE1 (12)
        self.push(Self::sram_alu_2pe(0x4080, 512, (8, 11, 7), (10, 12, 9))); // B0 (7), B1 (9)

        // Mask rejected-group columns: beats_kept[i, j] = beats[i, j] * EGM[j].
        let mut bk = Self::sram_alu_2pe(0x8080, 512, (7, 13, 8), (9, 13, 10));
        for b in [0, 85] {
            bk.set(87 + b, 1);
            bk.set_halves(88 + b, 8, 0);
            bk.set_halves(89 + b, 64, 0);
        }
        self.push(bk);

        // Row sums (width=128, 64 rows/PE) -> RK0 (bank 7, 4u), RK1 (bank 9, 4u).
        self.emit_sum_2pe(128, 64, (8, 7), (10, 9));

        // Concatenate RK0 + RK1 -> rank_kept[0..128] in bank 8 (8u).
        self.emit_copy_pair((sram(7), sram(8), 4), (sram(9), sram(8) + 4, 4));

        // top8_raw = [rank_kept < 8] -> bank 7 (8u).
        self.emit_table_2pe(8, &lt, 1.0, -7.5, (8, 7), (8, B_DUMMY));

        // final_mask = top8_raw * EGM -> bank 14 (8u).
        let mut fm = Self::sram_alu_1pe(0x8080, 8, 7, 13, 14);
        fm.set(87, 1);
        fm.set_halves(88, 8, 0);
        fm.set_halves(89, 1, 0);
        self.push(fm);

        // ---- Stage 4: Weights = scores * final_mask / (sum + 1e-20) * scale ----
        // ms = scores (bank 1) * final_mask (bank 14) -> bank 7 (8u).
        let mut ms = Self::sram_alu_1pe(0x8080, 8, B_SC, 14, 7);
        ms.set(87, 1);
        ms.set_halves(88, 8, 0);
        ms.set_halves(89, 1, 0);
        self.push(ms);

        // total = sum(ms) (width=128, rows=1) -> bank 4 (1u, lane 0 = total, lanes 1..15 = 0.0).
        self.emit_sum_1pe(128, 1, 7, 4);

        // denom = total + 1e-20 -> bank 2 (consumed by rsqrt) and bank 3 (preserved for Newton).
        let mut den = Self::sram_alu_2pe(0x80, 1, (4, NO_EVENT, 2), (4, NO_EVENT, 3));
        den.set_f32(17, 1.0);
        den.set_f32(18, WEIGHT_EPS);
        self.push(den);

        // r = rsqrt(denom) -> bank 0 (1u; uses banks 0, 2, 6).
        self.emit_rsqrt();

        // y0 = r * r ≈ 1 / denom -> bank 2 (1u).
        self.push(Self::sram_alu_1pe(0xa0, 1, 0, NO_EVENT, 2));

        // 1 Newton step for 1 / denom with `* scale` fused:
        // t = -denom * y0 -> bank 6; inv_scaled = (t + 2.0) * (scale * y0) -> bank 0.
        let mut n1 = Self::sram_alu_1pe(0x8080, 1, 3, 2, 6);
        n1.set_f32(17, -1.0);
        self.push(n1);

        let mut n2 = Self::sram_alu_1pe(0x8080, 1, 6, 2, 0);
        n2.set_f32(18, 2.0);
        n2.set_f32(21, scale);
        self.push(n2);

        // out[0..128] = ms[0..128] * inv_scaled[0] -> bank 6 (8u).
        let mut out_mul = Self::sram_alu_1pe(0x8080, 8, 7, 0, 6);
        out_mul.set(75, (1 << 24) | (8 << 16) | 128);
        self.push(out_mul);

        // Store 128 FP32 weights (8 units = 512 bytes) from bank 6 to OUTPUT offset 0.
        let mut st = Command::default();
        st.set(0, CLS_STORE);
        st.set_halves(94, EXPERTS as u32, 0);
        st.set(120, NONE4);
        st.set(125, 2);
        store(&mut st, 139, 8, 0, sram(6));
        st.set(205, NONE4);
        self.push(st);
    }

    /// Staged selection + weight normalization chain reading `scores` and `keys` from `OUTPUT`
    /// and writing either dense weights or compact dispatch slots.
    /// Uses `32` scratch units starting at `scratch_base`:
    /// - `s_t2v` (`+0`, 8u): Stage 1 top-2 masked keys
    /// - `s_egm` (`+8`, 8u): Stage 2 expert group mask
    /// - `s_egm_dummy` (`+16`, 8u): Stage 2 PE1 store sink
    /// - `s_final_mask` (`+24`, 8u): Stage 3 fused `lt_top8 * EGM`
    ///
    /// Keeps PE0 and PE1 SRAM banks strictly disjoint on every dual-PE command, uses distinct
    /// WEIGHT ranges per fetch, closes every layer with a store (`w125 = 2`, plus `w210 = 2` for
    /// dual-PE layers), uses unit factors (`w17 = 1.0, w18 = 0.0`) on every `0x1080` table, and
    /// uses single-channel PE0 `0xD0xx` SRAM copies.
    fn emit_selection_and_weights_staged(&mut self, scores_at: u32, keys_at: u32, scratch_base: u32, output: RouterOutput, scale: f32) {
        let s_t2v = scratch_base; // 8u: [T2V0(4u), T2V1(4u)]
        let s_egm = scratch_base + 8; // 8u
        let s_egm_dummy = scratch_base + 16; // 8u (PE1 dummy sink for Stage 2)
        let s_final_mask = scratch_base + 24; // 8u

        let lt = step_lt();
        let ge = step_ge();
        let lt_top2 = step_lt_at(1.5);
        let lt_top4 = step_lt_at(3.5);
        let lt_top8 = step_lt_at(7.5);

        let mut l16 = vec![0.0f32; GROUP_SIZE * GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            for j in 0..i {
                l16[i * GROUP_SIZE + j] = 1.0;
            }
        }
        let mut m_g8_16 = vec![0.0f32; GROUP_SIZE * GROUP_SIZE];
        for r in 0..GROUP_SIZE {
            m_g8_16[r * GROUP_SIZE..r * GROUP_SIZE + GROUPS].fill(1.0);
        }
        let mut l_g8 = vec![0.0f32; GROUP_SIZE * GROUP_SIZE];
        for i in 0..GROUP_SIZE {
            for j in 0..i.min(GROUPS) {
                l_g8[i * GROUP_SIZE + j] = 1.0;
            }
        }
        let mut l128_top = vec![0.0f32; 64 * EXPERTS];
        for i in 0..64 {
            for j in 0..i {
                l128_top[i * EXPERTS + j] = 1.0;
            }
        }
        let mut l128_bot = vec![0.0f32; 64 * EXPERTS];
        for i in 0..64 {
            for j in 0..(64 + i) {
                l128_bot[i * EXPERTS + j] = 1.0;
            }
        }

        // Distinct WEIGHT ranges per fetch (never alias two fetches to the same WEIGHT offset).
        let off_l16_pe0 = self.add_const(&l16); // 16u
        let off_l16_pe1 = self.add_const(&l16); // 16u
        let off_l_g8 = self.add_const(&l_g8); // 16u
        let off_m_g8_16 = self.add_const(&m_g8_16); // 16u
        let off_z16_pe1 = self.add_const(&vec![0.0f32; GROUP_SIZE * GROUP_SIZE]); // 16u (PE1 dummy)
        let off_l128_top = self.add_const(&l128_top); // 512u
        let off_l128_bot = self.add_const(&l128_bot); // 512u
        let off_z64_pe0 = self.add_const(&vec![0.0f32; 64 * 16]); // 64u
        let off_z64_pe1 = self.add_const(&vec![0.0f32; 64 * 16]); // 64u

        // ---- Stage 1: Group top-2 (dual-PE, strictly disjoint banks, closed with w125=2, w210=2) ----
        self.prefetch_output_1pe(Some((keys_at, 4, 3)), Some((keys_at + 4, 4, 4)));
        self.prefetch_const_1pe(off_l16_pe0, 16, 5);
        self.prefetch_const_1pe(off_l16_pe1, 16, 15);

        // Prefetch 64u zeros directly into banks 6 (PE0) and 16 (PE1): generating them via a
        // dual-PE SRAM ALU command followed by intra-bank doubling copies hangs DX-M1.
        self.prefetch_const_1pe(off_z64_pe0, 64, 6);
        self.prefetch_const_1pe(off_z64_pe1, 64, 16);

        let mut rep = Self::sram_alu_2pe(0x4080, 64, (6, 3, 7), (16, 4, 8));
        for b in [0, 85] {
            rep.set(87 + b, 1);
            rep.set_halves(88 + b, 4, 0);
            rep.set_halves(89 + b, 16, 0);
            rep.set(125 + b, 5);
        }
        self.push(rep);

        // Single-channel PE0 main SRAM copies (matching halo_copies) to transpose [16 x 4] -> [4 x 16].
        for g in 0..4u32 {
            self.emit_copy_1pe(16, 1, 4, sram(7) + g, 1, sram(9) + g * 16);
        }
        for g in 0..4u32 {
            self.emit_copy_1pe(16, 1, 4, sram(8) + g, 1, sram(10) + g * 16);
        }

        let mut sub_g = Self::sram_alu_2pe(0xC080, 64, (9, 3, 7), (10, 4, 8));
        sub_g.set(75, (1 << 24) | (1 << 16) | 16);
        self.push(sub_g);

        let mut neg_g = Self::sram_alu_2pe(0x80, 64, (7, NO_EVENT, 9), (8, NO_EVENT, 10));
        neg_g.set_f32(17, -1.0);
        self.push(neg_g);

        self.emit_table_2pe(64, &lt, 1.0, 0.0, (9, 11), (10, 12)); // GT0 (11), GT1 (12)
        self.emit_table_2pe(64, &ge, 1.0, 0.0, (7, 9), (8, 10)); // GE0 (9), GE1 (10)
        self.push(Self::sram_alu_2pe(0xC080, 64, (9, 11, 7), (10, 12, 8))); // EQ0 (7), EQ1 (8)
        let mut tie_g = Self::sram_alu_2pe(0x8080, 64, (7, 5, 9), (8, 15, 10)); // TIE0 (9), TIE1 (10)
        for b in [0, 85] {
            tie_g.set(87 + b, 1);
            tie_g.set_halves(88 + b, 16, 0);
            tie_g.set_halves(89 + b, 4, 0);
        }
        self.push(tie_g);
        self.push(Self::sram_alu_2pe(0x4080, 64, (11, 9, 7), (12, 10, 8))); // B0 (7), B1 (8)
        self.emit_sum_2pe(16, 64, (7, 9), (8, 10)); // RG0 (9), RG1 (10)
        self.emit_table_2pe(4, &lt_top2, 1.0, 0.0, (9, 7), (10, 8)); // T2M0 (7), T2M1 (8)
        self.push(Self::sram_alu_2pe(0x8080, 4, (7, 3, 9), (8, 4, 10))); // T2V0 (9), T2V1 (10)
        self.emit_store_2pe(EXPERTS, (s_t2v, 4, 9), (s_t2v + 4, 4, 10));

        // ---- Stage 2: Keep 4 best groups in one fused dual-PE SRAM layer (PE0 real, PE1 disjoint dummy) ----
        // PE0 uses banks {1..=8}, PE1 uses banks {10..=16}. Eliminates 7 DRAM round-trip layers.
        self.prefetch_output_1pe(Some((s_t2v, 8, 1)), Some((s_t2v, 8, 10)));
        self.prefetch_const_1pe(off_l_g8, 16, 2);
        self.prefetch_const_1pe(off_m_g8_16, 16, 3);
        self.prefetch_const_1pe(off_z16_pe1, 16, 12);

        // Sum 8 groups of 16 -> group_scores[0..8] in bank 4 (lanes 8..15 zero-padded in FP24).
        self.emit_sum_2pe(16, 8, (1, 4), (10, 11));

        let mut z16_g = Self::sram_alu_2pe(0x80, 16, (2, NO_EVENT, 5), (12, NO_EVENT, 13));
        z16_g.set_f32(17, 0.0);
        z16_g.set_f32(18, 0.0);
        self.push(z16_g);

        let mut rep_gs = Self::sram_alu_2pe(0x4080, 16, (5, 4, 6), (13, 11, 14));
        for b in [0, 85] {
            rep_gs.set(87 + b, 1);
            rep_gs.set_halves(88 + b, 1, 0);
            rep_gs.set_halves(89 + b, 16, 0);
        }
        self.push(rep_gs);

        let mut sub_gs = Self::sram_alu_2pe(0xC080, 16, (6, 4, 7), (14, 11, 15));
        sub_gs.set(75, (1 << 24) | (1 << 16) | 16);
        self.push(sub_gs);

        let mut neg_gs = Self::sram_alu_2pe(0x80, 16, (7, NO_EVENT, 6), (15, NO_EVENT, 14));
        neg_gs.set_f32(17, -1.0);
        self.push(neg_gs);

        self.emit_table_2pe(16, &lt, 1.0, 0.0, (6, 8), (14, 16)); // GT_G (8)
        self.emit_table_2pe(16, &ge, 1.0, 0.0, (7, 6), (15, 14)); // GE_G (6)
        self.push(Self::sram_alu_2pe(0xC080, 16, (6, 8, 7), (14, 16, 15))); // EQ_G (7)
        self.push(Self::sram_alu_2pe(0x8080, 16, (8, 3, 6), (16, 13, 14))); // GTV (6) = GT_G * M_G8_16
        self.push(Self::sram_alu_2pe(0x8080, 16, (7, 2, 8), (15, 13, 16))); // TIE_G (8) = EQ_G * L_G8
        self.push(Self::sram_alu_2pe(0x4080, 16, (6, 8, 7), (14, 16, 15))); // BG (7) = GTV + TIE_G
        self.emit_sum_2pe(16, 16, (7, 6), (15, 14)); // group_rank -> bank 6 (1u)
        self.emit_table_2pe(1, &lt_top4, 1.0, 0.0, (6, 7), (14, 15)); // group_mask -> bank 7 (1u)

        // Generate 8u of 1.0 in SRAM from 0.0 * T2V + 1.0, then expand group_mask -> EGM (bank 8).
        let mut ones8 = Self::sram_alu_2pe(0x80, 8, (1, NO_EVENT, 6), (10, NO_EVENT, 14));
        ones8.set_f32(17, 0.0);
        ones8.set_f32(18, 1.0);
        self.push(ones8);
        let mut egm = Self::sram_alu_2pe(0x8080, 8, (6, 7, 8), (14, 15, 16));
        egm.set(75, (1 << 24) | (1 << 16) | 16);
        self.push(egm);
        self.emit_store_2pe(2 * EXPERTS, (s_egm, 8, 8), (s_egm_dummy, 8, 16));

        // ---- Stage 3: Global top-8 + lt_top8 + * EGM in one dual-PE layer (disjoint banks) ----
        // PE0 uses {1, 3, 5, 7, 8, 11, 13}; PE1 uses {2, 4, 6, 9, 10, 12, 14, 15}.
        self.prefetch_output_1pe(Some((keys_at, 8, 1)), Some((s_egm, 8, 13)));
        self.prefetch_const_1pe(off_l128_top, 512, 5);
        self.prefetch_const_1pe(off_l128_bot, 512, 6);

        // Split keys and EGM into PE0/PE1 disjoint banks in SRAM (1 DRAM prefetch instead of 3).
        self.emit_copy_1pe(1, 8, 8, sram(1), 8, sram(2));
        self.emit_copy_1pe(1, 4, 4, sram(1), 4, sram(3));
        self.emit_copy_1pe(1, 4, 4, sram(1) + 4, 4, sram(4));
        self.emit_copy_1pe(1, 8, 8, sram(13), 8, sram(14));
        self.emit_copy_1pe(1, 4, 4, sram(13) + 4, 4, sram(15));

        let mut z512 = Self::sram_alu_2pe(0x80, 512, (5, NO_EVENT, 7), (6, NO_EVENT, 9));
        z512.set_f32(17, 0.0);
        z512.set_f32(18, 0.0);
        self.push(z512);

        let mut m0 = Self::sram_alu_2pe(0x4080, 512, (7, 1, 8), (9, 2, 10));
        for b in [0, 85] {
            m0.set(87 + b, 1);
            m0.set_halves(88 + b, 8, 0);
            m0.set_halves(89 + b, 64, 0);
        }
        self.push(m0);

        let mut sub_all = Self::sram_alu_2pe(0xC080, 512, (8, 3, 7), (10, 4, 9));
        sub_all.set(75, (1 << 24) | (8 << 16) | 128);
        self.push(sub_all);

        let mut neg_all = Self::sram_alu_2pe(0x80, 512, (7, NO_EVENT, 8), (9, NO_EVENT, 10));
        neg_all.set_f32(17, -1.0);
        self.push(neg_all);

        self.emit_table_2pe(512, &lt, 1.0, 0.0, (8, 11), (10, 12)); // GT0 (11), GT1 (12)
        self.emit_table_2pe(512, &ge, 1.0, 0.0, (7, 8), (9, 10)); // GE0 (8), GE1 (10)
        self.push(Self::sram_alu_2pe(0xC080, 512, (8, 11, 7), (10, 12, 9))); // EQ0 (7), EQ1 (9)
        self.push(Self::sram_alu_2pe(0x8080, 512, (7, 5, 8), (9, 6, 10))); // TIE0 (8), TIE1 (10)
        self.push(Self::sram_alu_2pe(0x4080, 512, (11, 8, 7), (12, 10, 9))); // B0 (7), B1 (9)

        let mut bk = Self::sram_alu_2pe(0x8080, 512, (7, 13, 8), (9, 14, 10));
        for b in [0, 85] {
            bk.set(87 + b, 1);
            bk.set_halves(88 + b, 8, 0);
            bk.set_halves(89 + b, 64, 0);
        }
        self.push(bk);
        self.emit_sum_2pe(128, 64, (8, 7), (10, 9)); // RK0 (7), RK1 (9)
        self.emit_table_2pe(4, &lt_top8, 1.0, 0.0, (7, 8), (9, 10)); // top8_0 (8), top8_1 (10)
        self.push(Self::sram_alu_2pe(0x8080, 4, (8, 13, 7), (10, 15, 9))); // final_mask_0 (7), final_mask_1 (9)
        self.emit_store_2pe(EXPERTS, (s_final_mask, 4, 7), (s_final_mask + 4, 4, 9));

        // ---- Stage 4: Fused scores * final_mask + weight normalization (100% single-PE) ----
        self.prefetch_output_1pe(Some((scores_at, 8, 1)), Some((s_final_mask, 8, 2)));
        self.emit_bin_1pe(0x8080, 8, 1, 2, 7, 1.0); // ms = scores * final_mask -> bank 7 (8u)
        self.emit_sum_1pe(128, 1, 7, 4);

        let mut den0 = Self::sram_alu_1pe(0x80, 1, 4, NO_EVENT, 2);
        den0.set_f32(17, 1.0);
        den0.set_f32(18, WEIGHT_EPS);
        self.push(den0);

        let mut den1 = Self::sram_alu_1pe(0x80, 1, 4, NO_EVENT, 3);
        den1.set_f32(17, 1.0);
        den1.set_f32(18, WEIGHT_EPS);
        self.push(den1);

        self.emit_rsqrt();
        self.push(Self::sram_alu_1pe(0xa0, 1, 0, NO_EVENT, 2));

        let mut n1 = Self::sram_alu_1pe(0x8080, 1, 3, 2, 6);
        n1.set_f32(17, -1.0);
        self.push(n1);

        let mut n2 = Self::sram_alu_1pe(0x8080, 1, 6, 2, 0);
        n2.set_f32(18, 2.0);
        n2.set_f32(21, scale);
        self.push(n2);

        let mut out_mul = Self::sram_alu_1pe(0x8080, 8, 7, 0, 6);
        out_mul.set(75, (1 << 24) | (8 << 16) | 128);
        self.push(out_mul);

        let at = match output {
            RouterOutput::Dense(at) => at,
            RouterOutput::Compact => scores_at,
        };
        self.emit_store(CLS_STORE, EXPERTS, at, 6, None, true);
        self.layer += 1;
        if matches!(output, RouterOutput::Compact) {
            let lower = [self.add_const(&l128_top), self.add_const(&l128_bot)];
            self.emit_slots(scores_at, s_final_mask, s_egm, lower);
        }
    }

    // Match active_experts: exclude zeros after scaling, order by ascending
    // expert number and pad with zeros. Reuse the dead R8 scratch regions.
    fn emit_slots(&mut self, weights: u32, rank: u32, active: u32, lower: [u32; 2]) {
        let repeated = |op, rows, pe0, pe1| {
            let mut c = Self::sram_alu_2pe(op, 8 * rows, pe0, pe1);
            for b in [0, 85] {
                c.set(87 + b, 1);
                c.set_halves(88 + b, 8, 0);
                c.set_halves(89 + b, rows, 0);
            }
            c
        };
        self.prefetch_output_1pe(Some((weights, 8, 1)), None);
        self.emit_copy_1pe(1, 8, 8, sram(1), 8, sram(9));
        self.prefetch_const_1pe(lower[0], 512, 5);
        self.prefetch_const_1pe(lower[1], 512, 13);
        let mut neg = Self::sram_alu_2pe(0x80, 8, (1, NO_EVENT, 2), (9, NO_EVENT, 10));
        neg.set_f32(17, -1.0);
        self.push(neg);
        self.emit_table_2pe(8, &step_lt(), 1.0, 0.0, (1, 3), (9, 11));
        self.emit_table_2pe(8, &step_lt(), 1.0, 0.0, (2, 4), (10, 12));
        self.push(Self::sram_alu_2pe(0x4080, 8, (3, 4, 1), (11, 12, 9)));

        // Exclusive prefix count of active lanes. Each PE handles 64 rows.
        self.push(repeated(0x8080, 64, (5, 1, 2), (13, 9, 10)));
        self.emit_sum_2pe(128, 64, (2, 3), (10, 11));
        self.emit_store(CLS_STORE, EXPERTS, active, 1, None, false);
        self.emit_store_2pe(EXPERTS, (rank, 4, 3), (rank + 4, 4, 11));

        // Match rank == slot. Inactive lanes contribute zero to both gathers.
        let slots: Vec<_> = (0..16 * EXPERTS).map(|i| -((i / EXPERTS) as f32)).collect();
        let a = self.add_const(&slots);
        let b = self.add_const(&slots);
        let ids = self.add_const(&std::array::from_fn::<_, EXPERTS, _>(|i| i as f32));
        self.prefetch_output_1pe(Some((rank, 8, 1)), Some((active, 8, 2)));
        self.prefetch_output_1pe(Some((weights, 8, 10)), None);
        self.emit_copy_1pe(1, 8, 8, sram(1), 8, sram(9));
        self.prefetch_const_1pe(a, 128, 3);
        self.prefetch_const_1pe(b, 128, 11);
        self.prefetch_const_1pe(ids, 8, 4);
        self.emit_bin_1pe(0x8080, 8, 2, 4, 5, 1.0);
        self.push(repeated(0x4080, 16, (3, 1, 2), (11, 9, 12)));
        let mut eq = step_lt_at(0.5);
        eq.icpt[..7].fill(0.0);
        self.emit_table_2pe(128, &eq, 1.0, 0.0, (2, 3), (12, 11));
        self.push(repeated(0x8080, 16, (3, 5, 2), (11, 10, 12)));
        self.emit_sum_2pe(128, 16, (2, 3), (12, 11));
        self.emit_store_2pe(32, (0, 1, 3), (1, 1, 11));
    }

    /// Truncate the command stream to its first `keep` commands and append a minimal valid final
    /// `CLS_STORE` to `OUTPUT` offset 0 (closing PE1 as well if PE1 is active in the cut layer).
    fn cut(&mut self, keep: usize, output_ch: usize) {
        if keep >= self.cmds.len() {
            return;
        }
        self.cmds.truncate(keep);
        let last_layer = self.cmds.last().map_or(0, |c| c.high(2));
        let last_closed = self.cmds.last().is_some_and(|c| c.get(125) == 2);
        let layer = if self.cmds.is_empty() || !last_closed { last_layer } else { last_layer + 1 };
        let pe1_open = !last_closed && self.cmds.iter().rev().take_while(|c| c.high(2) == last_layer).any(|c| c.get(205) != NONE4);
        let bank0 = self.cmds.last().map(|c| c.get(120).to_le_bytes()[2]).filter(|&b| b != NO_EVENT).unwrap_or(1);
        let u = units(4 * output_ch);
        let w94 = output_ch.max(LANES) as u32;
        let mut st = Command::default();
        st.set(0, CLS_STORE);
        st.set_halves(94, w94, 0);
        st.set(120, NONE4);
        st.set(125, 2);
        st.set(205, NONE4);
        if pe1_open && u >= 2 {
            let bank1 =
                self.cmds.last().map(|c| c.get(205).to_le_bytes()[2]).filter(|&b| b != NO_EVENT).unwrap_or(if bank0 == 2 { 3 } else { 2 });
            let half = u / 2;
            store(&mut st, 139, half, 0, sram(u32::from(bank0)));
            st.set_halves(179, w94, 0);
            st.set(210, 2);
            store(&mut st, 224, u - half, half, sram(u32::from(bank1)));
        } else {
            store(&mut st, 139, u, 0, sram(u32::from(bank0)));
        }
        self.layer = layer;
        self.push(st);
    }

    fn apply_route_cut(&mut self, output_ch: usize) -> Result<(), TargetError> {
        if let Some(keep) = route_cut_limit()? {
            self.cut(keep, output_ch);
        }
        Ok(())
    }

    fn finish(
        mut self,
        input_ch: usize,
        output_ch: usize,
        output_arena_units: u32,
        own_lowering: &'static str,
    ) -> Result<NpuGraph, TargetError> {
        if !self.packed.is_empty() {
            let widths = Widths { layers: self.packed.iter().map(|&(l, b)| (l, Width::Bits(b))).collect(), ..Widths::default() };
            let (weight, _) = m1a_pack::pack_with_prefetch(&mut self.cmds, &self.weight, &widths, true, true)?;
            self.weight = weight;
        }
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
            // Containers pad the row to `align_unit` floats; 16 keeps widths such as 2,896 unpadded.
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

enum RouterInput {
    /// Load `HIDDEN` FP32 values from `INPUT` at unit `src_unit` via `load_input_slice`.
    Input(u32),
    /// Prefetch `HIDDEN` FP32 values from `OUTPUT` at unit `src_at` via `prefetch_output_1pe`.
    Output(u32),
}

fn check_router_args(gate: &[f32], bias: &[f32], scale: f32) -> Result<(), TargetError> {
    if !scale.is_finite() {
        return Err(TargetError::Invalid("router scale must be finite".into()));
    }
    if gate.len() != EXPERTS * HIDDEN || gate.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid(format!("expected {EXPERTS}x{HIDDEN} finite gate weights")));
    }
    if bias.len() != EXPERTS || bias.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid(format!("expected {EXPERTS} finite expert_bias values")));
    }
    Ok(())
}

fn check_wbits(wbits: u8) -> Result<(), TargetError> {
    if m1a_pack::WIDTHS.contains(&wbits) {
        Ok(())
    } else {
        Err(TargetError::Invalid(format!("unsupported weight width {wbits} (expected 2, 4, 5, 6, 7 or 8)")))
    }
}

fn plane_bias_vec(bias: Option<&[f32]>, n: usize, pixels: usize) -> Vec<f32> {
    let divisor = if pixels == 2 { 1.0 + 1.0 / INPUT_PLANE_K } else { 1.0 };
    bias.map_or_else(|| vec![0.0; n], |b| b.iter().map(|&x| x / divisor).collect())
}

fn affine_pwl(inv: f32, off: f32) -> Pwl {
    Pwl { breaks: [-7., -6., -5., -4., -3., -2., -1., 0., 1., 2., 3., 4., 5., 6., 7.], slope: [inv; 16], icpt: [off; 16] }
}

/// Emit the optimized 10-layer MoE router pipeline reading `x[0..1536]` from `x_src`, writing
/// dense weights or compact dispatch slots to OUTPUT, and returning
/// the first free OUTPUT unit past its scratch space (`scratch_base + 241`).
///
/// Bit-identical to the original 38-layer router in `dxcc-sim`.
fn emit_router_from(
    b: &mut RouteBuilder,
    x_src: RouterInput,
    output: RouterOutput,
    scratch_base: u32,
    gate: &[f32],
    bias: &[f32],
    scale: f32,
) -> Result<u32, TargetError> {
    check_router_args(gate, bias, scale)?;

    // OUTPUT scratch map starting at `scratch_base` (241 units total):
    //   +0..+1     s_unscale (1u: lane 0 = sqrt(m2) / 16)
    //   +1..+97    s_xs (96u: 1536 FP32 scaled input x * alpha)
    //   +97..+145  s_x_planes (48u: 2 * 1536 INT8 interleaved per 64 channels)
    //   +145..+241 s_resid (96u: 1536 FP32; dead before matmul, reused from +145 onward)
    //   +145..+177 s_matmul (32u: 2 * 256 FP32 = [HH(8), LH(8), HL(8), LL(8)])
    //   +177..+185 s_scores (8u: 128 FP32)
    //   +185..+193 s_keys (8u: 128 FP32)
    //   +193..+225 s_sel (32u: Stage 1..3 scratch)
    const U_HIDDEN: u32 = (HIDDEN / 16) as u32; // 96
    let s_unscale = scratch_base;
    let s_xs = scratch_base + 1;
    let s_x_planes = scratch_base + 97;
    let s_resid = scratch_base + 145;
    let s_matmul = scratch_base + 145;
    let s_scores = scratch_base + 177;
    let s_keys = scratch_base + 185;
    let s_sel = scratch_base + 193;
    let scr_end = scratch_base + 241;

    let (q_stacked, s_stacked, b_stacked) = quantize_gate_two_plane(gate);

    // ---- Layer R0: Fused input load + dynamic RMS scaling (1-PE, 16 cmds) ----
    match x_src {
        RouterInput::Input(src_unit) => b.load_input_slice(src_unit, U_HIDDEN, 1),
        RouterInput::Output(src_at) => b.prefetch_output_1pe(Some((src_at, U_HIDDEN, 1)), None),
    }
    b.push(RouteBuilder::sram_alu_1pe(0xa0, U_HIDDEN, 1, NO_EVENT, 6));
    b.emit_sum_1pe(HIDDEN as u32, 1, 6, 0);
    let mut m2 = RouteBuilder::sram_alu_1pe(0x80, 1, 0, NO_EVENT, 2);
    m2.set_f32(17, 1.0 / HIDDEN as f32);
    m2.set_f32(18, RMS_EPS);
    b.push(m2);
    let mut m2_copy = RouteBuilder::sram_alu_1pe(0x80, 1, 2, NO_EVENT, 3);
    m2_copy.set_f32(17, 1.0);
    m2_copy.set_f32(18, 0.0);
    b.push(m2_copy);
    b.emit_rsqrt();
    let mut alpha = RouteBuilder::sram_alu_1pe(0x80, 1, 0, NO_EVENT, 4);
    alpha.set_f32(17, RMS_TARGET);
    b.push(alpha);
    let mut unscale = RouteBuilder::sram_alu_1pe(0x8080, 1, 3, 4, 5);
    unscale.set_f32(17, 1.0 / (RMS_TARGET * RMS_TARGET));
    b.push(unscale);
    b.emit_store(CLS_STORE, 16, s_unscale, 5, None, false);
    let mut scale_x = RouteBuilder::sram_alu_1pe(0x8080, U_HIDDEN, 1, 4, 6);
    scale_x.set(75, (1 << 24) | (U_HIDDEN << 16) | HIDDEN as u32);
    b.push(scale_x);
    b.emit_store(CLS_STORE, HIDDEN, s_xs, 6, None, true);
    b.layer += 1;

    // ---- Layers R1..R3: Device-side two-plane INT8 split of x_s via strided dequant_plane ----
    let identity = Pwl::linear(1.0);
    b.emit_quant_act(s_xs, HIDDEN, &identity, s_x_planes, Some((0, 2)));
    b.emit_dequant_plane(s_x_planes, Some((0, 2)), HIDDEN, -1.0, 0.0, s_resid);
    b.emit_quant_add_scaled(s_xs, s_resid, HIDDEN, INPUT_PLANE_K, INPUT_PLANE_K, s_x_planes, Some((1, 2)));

    // ---- Layer R4: 256 x 1536 two-pixel linear (two INT8 weight planes x two INT8 input planes) ----
    b.emit_linear_placed(HIDDEN, 2 * EXPERTS, 2, s_x_planes, s_matmul, &q_stacked, &s_stacked, &b_stacked, 8)?;

    // ---- Layer R5: Fused 4-plane combine + unscale + 8-table sigmoid + expert_bias (2-PE disjoint) ----
    // PE0 handles experts 0..64 (4u, banks {1..=7}); PE1 handles experts 64..128 (4u, banks {8..=14}).
    let off_bias0 = b.add_const(&bias[..64]);
    let off_bias1 = b.add_const(&bias[64..]);
    b.prefetch_output_1pe(Some((s_matmul, 32, 0)), Some((s_unscale, 1, 5)));
    b.prefetch_const_1pe(off_bias0, 4, 7);
    b.prefetch_const_1pe(off_bias1, 4, 14);

    // Split [HH, LH, HL, LL] and unscale from F32 banks 0 and 5 into PE0/PE1 disjoint banks.
    b.emit_copy_1pe(1, 4, 4, sram(0), 4, sram(1)); // HH0 -> b1
    b.emit_copy_1pe(1, 4, 4, sram(0) + 4, 4, sram(8)); // HH1 -> b8
    b.emit_copy_1pe(1, 4, 4, sram(0) + 8, 4, sram(2)); // LH0 -> b2
    b.emit_copy_1pe(1, 4, 4, sram(0) + 12, 4, sram(9)); // LH1 -> b9
    b.emit_copy_1pe(1, 4, 4, sram(0) + 16, 4, sram(3)); // HL0 -> b3
    b.emit_copy_1pe(1, 4, 4, sram(0) + 20, 4, sram(10)); // HL1 -> b10
    b.emit_copy_1pe(1, 4, 4, sram(0) + 24, 4, sram(4)); // LL0 -> b4
    b.emit_copy_1pe(1, 4, 4, sram(0) + 28, 4, sram(11)); // LL1 -> b11
    b.emit_copy_1pe(1, 1, 1, sram(5), 1, sram(12)); // unscale1 -> b12

    // Combine 4 plane terms in exact original order: t1 = HL + LL; t2 = LH + t1 / 256; logits = (HH + t2) * unscale.
    b.push(RouteBuilder::sram_alu_2pe(0x4080, 4, (3, 4, 6), (10, 11, 13))); // t1 -> (6, 13)
    let mut t1_s = RouteBuilder::sram_alu_2pe(0x80, 4, (6, NO_EVENT, 3), (13, NO_EVENT, 10));
    t1_s.set_f32(17, 1.0 / INPUT_PLANE_K);
    b.push(t1_s); // t1 / 256 -> (3, 10)
    b.push(RouteBuilder::sram_alu_2pe(0x4080, 4, (2, 3, 6), (9, 10, 13))); // t2 -> (6, 13)
    b.push(RouteBuilder::sram_alu_2pe(0x4080, 4, (1, 6, 3), (8, 13, 10))); // logits_s -> (3, 10)
    let mut apply_unscale = RouteBuilder::sram_alu_2pe(0x8080, 4, (3, 5, 6), (10, 12, 13));
    apply_unscale.set(75, (1 << 24) | (4 << 16) | 64);
    b.push(apply_unscale); // logits -> (6, 13)

    // 8-table FP24 sigmoid accumulated left-to-right (ping-pong banks (4, 11) <-> (1, 8)).
    let tables = sigmoid_tables();
    b.emit_table_2pe(4, &tables[0], 1.0, 0.0, (6, 4), (13, 11));
    let mut acc = (4u8, 11u8);
    let mut alt = (1u8, 8u8);
    for table in tables.iter().skip(1) {
        b.emit_table_2pe(4, table, 1.0, 0.0, (6, 3), (13, 10));
        b.push(RouteBuilder::sram_alu_2pe(0x4080, 4, (acc.0, 3, alt.0), (acc.1, 10, alt.1)));
        std::mem::swap(&mut acc, &mut alt);
    }
    // After 7 additions, `acc` holds scores in banks (1, 8).
    b.push(RouteBuilder::sram_alu_2pe(0x4080, 4, (acc.0, 7, 3), (acc.1, 14, 10))); // keys -> (3, 10)
    b.emit_store_2pe_flags(EXPERTS, (s_scores, 4, acc.0), (s_scores + 4, 4, acc.1), false);
    b.emit_store_2pe_flags(EXPERTS, (s_keys, 4, 3), (s_keys + 4, 4, 10), true);

    // ---- Layers R6..R9: Group-limited top-8 selection and weight normalization ----
    b.emit_selection_and_weights_staged(s_scores, s_keys, s_sel, output, scale);
    Ok(scr_end)
}

fn route_cut_limit() -> Result<Option<usize>, TargetError> {
    match std::env::var("DXCC_ROUTE_CUT") {
        Ok(raw) => {
            let s = raw.trim();
            if s.is_empty() {
                return Ok(None);
            }
            s.parse::<usize>().map(Some).map_err(|_| TargetError::Invalid(format!("invalid DXCC_ROUTE_CUT value {raw:?}")))
        }
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(TargetError::Invalid("DXCC_ROUTE_CUT must be valid UTF-8".into())),
    }
}

/// Build the MoE selection graph taking `[1, 128]` FP32 `keys` and returning `[1, 128]` FP32
/// masked, normalized, and scaled weights (equivalent to zero `expert_bias`, where `scores == keys`).
pub fn selection(scale: f32) -> Result<NpuGraph, TargetError> {
    if !scale.is_finite() {
        return Err(TargetError::Invalid("router scale must be finite".into()));
    }
    let mut b = RouteBuilder::new();
    // Layer 0: load keys (= scores) from INPUT into SRAM bank 1.
    b.load_input_slice(0, 8, 1);
    b.layer += 1;
    // Layer 1: full SRAM selection + weight normalization + store.
    b.emit_selection_and_weights(1, scale);
    b.finish(EXPERTS, EXPERTS, (EXPERTS / 16) as u32, "MoE group-limited top-k router selection on M1A")
}

/// Build the MoE selection graph taking `[1, 128]` FP32 `scores` (e.g. `sigmoid(logits)`),
/// adding a layer's constant `expert_bias` on-device to form `keys = scores + bias`, running
/// group-limited top-8 selection on `keys`, and normalizing `scores` into `[1, 128]` FP32 weights.
pub fn selection_with_bias(bias: &[f32], scale: f32) -> Result<NpuGraph, TargetError> {
    if !scale.is_finite() {
        return Err(TargetError::Invalid("router scale must be finite".into()));
    }
    if bias.len() != EXPERTS || bias.iter().any(|v| !v.is_finite()) {
        return Err(TargetError::Invalid(format!("expected {EXPERTS} finite expert_bias values")));
    }
    let mut b = RouteBuilder::new();
    // Layer 0: load scores from INPUT into bank 1.
    b.load_input_slice(0, 8, 1);
    b.layer += 1;
    // Layer 1: fetch bias -> bank 4, keys = scores + bias -> bank 2, then selection + weights.
    let off_bias = b.add_const(bias);
    b.prefetch_const((off_bias, 8, 4), None);
    b.emit_bin_1pe(0x4080, 8, 1, 4, 2, 1.0);
    b.emit_selection_and_weights(2, scale);
    b.finish(EXPERTS, EXPERTS, (EXPERTS / 16) as u32, "MoE group-limited top-k router selection on M1A")
}

/// Build the MoE selection graph taking `[1, 256]` FP32 `[keys[0..128], scores[0..128]]`,
/// selecting top-8 experts from `keys` and returning `[1, 128]` masked normalized weights of `scores`.
pub fn selection_keys_scores(scale: f32) -> Result<NpuGraph, TargetError> {
    if !scale.is_finite() {
        return Err(TargetError::Invalid("router scale must be finite".into()));
    }
    let mut b = RouteBuilder::new();
    // Layer 0: load keys -> bank 2, scores -> bank 1.
    b.load_input_slice(0, 8, 2);
    b.load_input_slice(8, 8, 1);
    b.layer += 1;
    b.emit_selection_and_weights(2, scale);
    b.finish(2 * EXPERTS, EXPERTS, (EXPERTS / 16) as u32, "MoE group-limited top-k router selection on M1A")
}

/// Build the end-to-end MoE router graph taking an FP32 hidden state `[1, 1536]` and returning
/// `[1, 128]` FP32 masked, normalized, and scaled expert weights (512 bytes at `OUTPUT` offset 0).
///
/// Pipeline:
/// 1. Dynamic RMS scaling on-device (`x_s = (16 / rms(x)) * x`) with `unscale = rms(x) / 16` saved;
/// 2. Device-side two-plane INT8 split of `x_s` (`x_hi + x_lo / 256`);
/// 3. Single-tile `256 x 1536` 2-pixel linear layer holding two INT8 weight planes `[Q_hi; Q_lo]`;
/// 4. Plane combine `logits = (HH + (LH + (HL + LL) / 256)) * unscale`;
/// 5. 8-table FP24 sigmoid -> `scores`, add constant `expert_bias` -> `keys`;
/// 6. Group-limited top-8 selection and weight normalization.
///
/// When `DXCC_ROUTE_CUT=N` is set, emits only the first `N` commands followed by a minimal valid
/// final store to `OUTPUT`.
pub fn router(gate: &[f32], bias: &[f32], scale: f32) -> Result<NpuGraph, TargetError> {
    let (mut b, scr_end) = build_router(gate, bias, scale)?;
    b.apply_route_cut(EXPERTS)?;
    b.finish(HIDDEN, EXPERTS, scr_end, "MoE gate matmul, sigmoid, bias and top-k router on M1A")
}

/// Return 16 FP32 expert IDs followed by 16 FP32 weights. Slots 8..16 are padding.
pub fn compact_router(gate: &[f32], bias: &[f32], scale: f32) -> Result<NpuGraph, TargetError> {
    ordered_router(gate, bias, scale, 32)
}

/// Return only the 64-byte dispatch packet. The adjacent normalized
/// weights stay in the OUTPUT arena for compact_combine to consume.
pub fn dispatch_router(gate: &[f32], bias: &[f32], scale: f32) -> Result<NpuGraph, TargetError> {
    ordered_router(gate, bias, scale, 16)
}

fn ordered_router(gate: &[f32], bias: &[f32], scale: f32, visible: usize) -> Result<NpuGraph, TargetError> {
    let mut b = RouteBuilder::new();
    let end = emit_router_from(&mut b, RouterInput::Input(0), RouterOutput::Compact, 2, gate, bias, scale)?;
    b.finish(HIDDEN, visible, end, "MoE router with ordered resident slots on M1A")
}

/// Consume [shared | IDs | weights | eight routed outputs] in place. The ID unit
/// is for row dispatch only. Preserve the dense combine's FP24 addition order.
pub fn compact_combine() -> Result<NpuGraph, TargetError> {
    const U: u32 = (HIDDEN / 16) as u32;
    const ALL: u32 = TOP_K as u32 * U;
    let mut b = RouteBuilder::new();
    b.add_const(&[0.0; 16]);
    b.load_input_slice(U + 1, 1, 2);
    b.load_input_slice(U + 2, ALL, 1);
    let mut mul = RouteBuilder::sram_alu_1pe(0x8080, ALL, 1, 2, 4);
    mul.set(75, (1 << 24) | (U << 16) | HIDDEN as u32);
    b.push(mul);
    b.emit_store(CLS_STORE, TOP_K * HIDDEN, U, 4, None, true);
    b.layer += 1;
    // Reload disjoint product slices once. Keep all partial sums in SRAM.
    for i in (0..TOP_K as u32).step_by(2) {
        b.prefetch_output_1pe(Some(((i + 1) * U, U, i as u8 + 1)), Some(((i + 2) * U, U, i as u8 + 2)));
    }
    let mut acc = 1;
    for slot in 2..=TOP_K as u8 {
        let dst = if acc == 9 { 10 } else { 9 };
        b.emit_bin_1pe(0x4080, U, acc, slot, dst, 1.0);
        acc = dst;
    }
    b.load_input_slice(0, U, 1);
    b.emit_bin_1pe(0x4080, U, 1, acc, 2, 1.0);
    b.emit_store(CLS_STORE, HIDDEN, 0, 2, None, true);
    b.finish((TOP_K + 1) * HIDDEN + 32, HIDDEN, U + ALL, "MoE ordered resident combine on M1A")
}

fn build_router(gate: &[f32], bias: &[f32], scale: f32) -> Result<(RouteBuilder, u32), TargetError> {
    let mut b = RouteBuilder::new();
    let scr_end = emit_router_from(&mut b, RouterInput::Input(0), RouterOutput::Dense(0), (EXPERTS / 16) as u32, gate, bias, scale)?;
    Ok((b, scr_end))
}

/// Configuration for [`out_router`] (Cut 1): fuses mixer output projection (`o_proj` / `dense`) +
/// residual add + post-attention RMSNorm + optimized MoE router into one graph.
pub struct OutRouter<'a> {
    /// Output projection `[HIDDEN, o_k]` (`o_k` multiple of 64, e.g. `2048`).
    pub o_proj: Projection<'a>,
    /// Input width of `o_proj` (`o_proj.q.len() / HIDDEN`).
    pub o_k: usize,
    /// Quantize `o_proj` input as one INT8 plane `(inv, off)` when `true`, or two planes
    /// (`k = 256.0`, `inv`, zero offset) on-device when `false`.
    pub one_plane_o: bool,
    /// Weight width of `o_proj` (`2`, `4`, `5`, `6`, `7`, or `8`). The router gate stays 2-plane INT8.
    pub o_wbits: u8,
    /// Post-attention RMSNorm gamma `[HIDDEN]` (all ones when folded).
    pub post_norm_gamma: &'a [f32],
    /// Post-attention RMSNorm epsilon (e.g. `1e-6`).
    pub eps: f32,
    /// MoE router gate weights `[EXPERTS, HIDDEN]`.
    pub gate: &'a [f32],
    /// MoE router expert bias `[EXPERTS]`.
    pub bias: &'a [f32],
    /// MoE routed scaling factor (`2.5` for Ling-3.0-tiny).
    pub scale: f32,
}

/// Build the Cut (1) fused graph: `o_proj(o)` + `h1 = hidden + delta` + `n1 = rmsnorm(h1)` +
/// `router(n1)`.
///
/// - `INPUT`: `[o(o_k) | hidden(1536)]` FP32 (`4 * (o_k + 1536)` bytes).
/// - `OUTPUT`: `[weights(128) | n1(1536) | h1(1536)]` FP32 (`12,800` bytes).
///
/// `weights[0..128]` is bit-identical to standalone [`router`] run on `n1` in `dxcc-sim`.
pub fn out_router(cfg: &OutRouter<'_>) -> Result<NpuGraph, TargetError> {
    check_wbits(cfg.o_wbits)?;
    check_router_args(cfg.gate, cfg.bias, cfg.scale)?;
    if cfg.o_k == 0 || !cfg.o_k.is_multiple_of(LANES) || cfg.o_k > MAX_LINEAR_CHUNK {
        return Err(TargetError::Invalid(format!(
            "out_router o_k={} must be a multiple of {LANES} in {LANES}..={MAX_LINEAR_CHUNK}",
            cfg.o_k
        )));
    }
    if cfg.o_proj.q.len() != HIDDEN * cfg.o_k
        || cfg.o_proj.s.len() != HIDDEN
        || cfg.o_proj.b.is_some_and(|b| b.len() != HIDDEN)
        || !cfg.o_proj.inv.is_finite()
        || cfg.o_proj.inv <= 0.0
        || !cfg.o_proj.off.is_finite()
        || (!cfg.one_plane_o && cfg.o_proj.off != 0.0)
        || cfg.o_proj.s.iter().chain(cfg.o_proj.b.unwrap_or_default()).any(|v| !v.is_finite())
    {
        return Err(TargetError::Invalid("out_router: invalid o_proj weights or quantization parameters".into()));
    }
    if cfg.post_norm_gamma.len() != HIDDEN || cfg.post_norm_gamma.iter().any(|v| !v.is_finite()) || !cfg.eps.is_finite() || cfg.eps <= 0.0 {
        return Err(TargetError::Invalid("out_router: invalid post_norm_gamma or eps".into()));
    }

    // OUTPUT layout (64-byte units):
    //   0..8     weights (128 FP32)
    //   8..104   n1 = rmsnorm(h1, post_norm_gamma, eps) (1536 FP32)
    //   104..200 h1 = hidden + o_proj(o) (1536 FP32)
    //   200..    scratch (first used by o_proj, then reused by router)
    const OUT_WEIGHTS: u32 = 0;
    const OUT_N1: u32 = (EXPERTS / 16) as u32; // 8
    const OUT_H1: u32 = OUT_N1 + (HIDDEN / 16) as u32; // 104
    const SCR_BASE: u32 = OUT_H1 + (HIDDEN / 16) as u32; // 200
    const U_HIDDEN: u32 = (HIDDEN / 16) as u32; // 96

    let u_ok = units(4 * cfg.o_k);
    let q_ok = units(cfg.o_k);
    let mut b = RouteBuilder::new();

    // ---- Stage A: o_proj(INPUT[0..o_k]) -> OUTPUT[scr_delta] ----
    let (scr_delta, o_scr_end) = if cfg.one_plane_o {
        let scr_o_i8 = SCR_BASE;
        let scr_delta = scr_o_i8 + q_ok;
        b.emit_input_quant_flat(0, cfg.o_k, cfg.o_proj.inv, cfg.o_proj.off, scr_o_i8)?;
        let bias_v = plane_bias_vec(cfg.o_proj.b, HIDDEN, 1);
        b.emit_linear_placed(cfg.o_k, HIDDEN, 1, scr_o_i8, scr_delta, cfg.o_proj.q, cfg.o_proj.s, &bias_v, cfg.o_wbits)?;
        (scr_delta, scr_delta + U_HIDDEN)
    } else {
        let scr_o_xs = SCR_BASE;
        let scr_o_planes = scr_o_xs + u_ok;
        let scr_o_resid = scr_o_planes + 2 * q_ok;
        let scr_o_pair = scr_o_resid; // dead once planes are quantized
        let scr_delta = scr_o_pair + 2 * U_HIDDEN; // always disjoint from scr_o_pair even when o_k < HIDDEN
        b.emit_input_copy_scaled(0, cfg.o_k, cfg.o_proj.inv, scr_o_xs);
        let identity = Pwl::linear(1.0);
        b.emit_quant_act(scr_o_xs, cfg.o_k, &identity, scr_o_planes, Some((0, 2)));
        b.emit_dequant_plane(scr_o_planes, Some((0, 2)), cfg.o_k, -1.0, 0.0, scr_o_resid);
        b.emit_quant_add_scaled(scr_o_xs, scr_o_resid, cfg.o_k, INPUT_PLANE_K, INPUT_PLANE_K, scr_o_planes, Some((1, 2)));
        let bias_v = plane_bias_vec(cfg.o_proj.b, HIDDEN, 2);
        b.emit_linear_placed(cfg.o_k, HIDDEN, 2, scr_o_planes, scr_o_pair, cfg.o_proj.q, cfg.o_proj.s, &bias_v, cfg.o_wbits)?;
        b.emit_dram_add(scr_o_pair, false, 1.0, scr_o_pair + U_HIDDEN, 1.0 / INPUT_PLANE_K, HIDDEN, scr_delta);
        (scr_delta, (scr_o_resid + u_ok).max(scr_delta + U_HIDDEN))
    };

    // ---- Stage B: Fused residual add (h1 -> OUT_H1) + post-attention RMSNorm (n1 -> OUT_N1) ----
    b.emit_add_rmsnorm_from_input(u_ok, scr_delta, HIDDEN, Some(OUT_H1), cfg.post_norm_gamma, cfg.eps, OUT_N1);

    // ---- Stage C: Optimized MoE router on n1 -> OUT_WEIGHTS (bit-identical to standalone router) ----
    let router_scr_end =
        emit_router_from(&mut b, RouterInput::Output(OUT_N1), RouterOutput::Dense(OUT_WEIGHTS), SCR_BASE, cfg.gate, cfg.bias, cfg.scale)?;
    let scr_end = o_scr_end.max(router_scr_end);

    b.finish(
        cfg.o_k + HIDDEN,
        EXPERTS + 2 * HIDDEN,
        scr_end,
        "Fused output projection, residual add, post-attention RMSNorm and MoE router on M1A",
    )
}

/// Optional next-layer projection appended to [`combine_next`] (Cut 2).
pub struct CombineNextProj<'a> {
    /// Projection `[n, HIDDEN]`. `n` must be a positive multiple of 16 (e.g. `10256` for KDA,
    /// `848` for MLA, `8192` for `head00`). Non-64-aligned tails are zero-padded to 64 rows
    /// internally and trimmed by the graph's declared output width.
    pub proj: Projection<'a>,
    /// Output width `n` of `proj` (`proj.q.len() / HIDDEN`).
    pub n: usize,
    /// Quantize the normed vector as one INT8 plane `(inv, off)` when `true`, or two planes
    /// (`k = 256.0`, `inv`, zero offset) on-device when `false`.
    pub one_plane: bool,
    /// Weight width (`2`, `4`, `5`, `6`, `7`, or `8`).
    pub wbits: u8,
}

/// Configuration for [`combine_next`] (Cut 2): fuses weighted expert combine + residual add +
/// RMSNorm + optional next projection (`kda_in`, `mla_a`, or `head00`).
pub struct CombineNext<'a> {
    /// RMSNorm gamma `[HIDDEN]` (next layer's `input_layernorm` or final `model.norm`; all ones when folded).
    pub norm_gamma: &'a [f32],
    /// RMSNorm epsilon (e.g. `1e-6`).
    pub eps: f32,
    /// Next projection to fuse after RMSNorm (`None` outputs only `[h2_or_norm(1536)]`).
    pub next: Option<CombineNextProj<'a>>,
    /// When `false` (layers `1..=22`), `OUTPUT[0..1536]` returns the residual sum `h2 = h1 + moe_out`.
    /// When `true` (final layer `23`), `OUTPUT[0..1536]` returns `x_norm = rmsnorm(h2, norm_gamma, eps)`.
    pub return_normed: bool,
}

/// Build the Cut (2) fused graph: `moe_out = combine(w, y_0..y_7, shared)` + `h2 = h1 + moe_out` +
/// `x_norm = rmsnorm(h2, norm_gamma, eps)` + optional `next_proj(x_norm)`.
///
/// - `INPUT`: `[w_pad(64) | h1(1536) | y_0..y_7(8*1536) | shared(1536)]` FP32 (`61,696` bytes).
/// - `OUTPUT`: `[h2_or_norm(1536) | next_out(N)]` FP32 (`4 * (1536 + N)` bytes).
///
/// The intermediate `moe_out` is bit-identical to standalone [`combine`] in `dxcc-sim`.
pub fn combine_next(cfg: &CombineNext<'_>) -> Result<NpuGraph, TargetError> {
    if cfg.norm_gamma.len() != HIDDEN || cfg.norm_gamma.iter().any(|v| !v.is_finite()) || !cfg.eps.is_finite() || cfg.eps <= 0.0 {
        return Err(TargetError::Invalid("combine_next: invalid norm_gamma or eps".into()));
    }
    let next_n = if let Some(ref np) = cfg.next {
        check_wbits(np.wbits)?;
        if np.n == 0 || !np.n.is_multiple_of(16) || np.n > 65472 {
            return Err(TargetError::Invalid(format!("combine_next: n={} must be a positive multiple of 16", np.n)));
        }
        if np.proj.q.len() != np.n * HIDDEN
            || np.proj.s.len() != np.n
            || np.proj.b.is_some_and(|b| b.len() != np.n)
            || !np.proj.inv.is_finite()
            || np.proj.inv <= 0.0
            || !np.proj.off.is_finite()
            || (!np.one_plane && np.proj.off != 0.0)
            || np.proj.s.iter().chain(np.proj.b.unwrap_or_default()).any(|v| !v.is_finite())
        {
            return Err(TargetError::Invalid("combine_next: invalid next_proj weights or quantization parameters".into()));
        }
        np.n
    } else {
        0
    };

    const U_HIDDEN: u32 = (HIDDEN / 16) as u32; // 96
    const U_WEIGHTS: u32 = (COMBINE_WEIGHT_PAD / 16) as u32; // 4
    const U_EXPERTS_ALL: u32 = TOP_K as u32 * U_HIDDEN; // 768
    const IN_H1: u32 = U_WEIGHTS; // 4..100
    const IN_EXPERTS: u32 = IN_H1 + U_HIDDEN; // 100..868
    const IN_SHARED: u32 = IN_EXPERTS + U_EXPERTS_ALL; // 868..964

    // Combine scratch lives at units 96..868 and is completely dead once h2 & x_norm are computed,
    // before next_proj writes OUTPUT[96..].
    const SCR_W: u32 = U_HIDDEN; // 96..100
    const SCR_Y: u32 = SCR_W + U_WEIGHTS; // 100..868
    const COMBINE_SCR_END: u32 = SCR_Y + U_EXPERTS_ALL; // 868

    let next_n_pad = next_n.next_multiple_of(LANES);
    let scr_proj = U_HIDDEN + units(4 * next_n_pad);

    let mut b = RouteBuilder::new();

    // ---- Stage A: Exact bit-identical combine -> OUTPUT[0..96] ----
    b.emit_input_copy(0, COMBINE_WEIGHT_PAD, SCR_W);
    b.emit_input_copy(IN_EXPERTS, TOP_K * HIDDEN, SCR_Y);
    b.prefetch_output_1pe(Some((SCR_Y, U_EXPERTS_ALL, 1)), Some((SCR_W, U_WEIGHTS, 2)));
    let mut mul = RouteBuilder::sram_alu_1pe(0x8080, U_EXPERTS_ALL, 1, 2, 4);
    mul.set(75, (1 << 24) | (U_HIDDEN << 16) | HIDDEN as u32);
    b.push(mul);
    b.emit_store(CLS_STORE, TOP_K * HIDDEN, SCR_Y, 4, None, true);
    b.layer += 1;

    b.emit_dram_add(SCR_Y, false, 1.0, SCR_Y + U_HIDDEN, 1.0, HIDDEN, 0);
    for slot in 2..TOP_K as u32 {
        b.emit_dram_add(0, false, 1.0, SCR_Y + slot * U_HIDDEN, 1.0, HIDDEN, 0);
    }
    b.emit_dram_add(IN_SHARED, true, 1.0, 0, 1.0, HIDDEN, 0);

    // ---- Stage B: Fused residual add (h2 = h1 + moe_out) + RMSNorm (x_norm) ----
    let (sum_dst, x_norm_at) = if cfg.return_normed { (None, 0) } else { (Some(0), scr_proj) };
    b.emit_add_rmsnorm_from_input(IN_H1, 0, HIDDEN, sum_dst, cfg.norm_gamma, cfg.eps, x_norm_at);
    let mut scr_end = COMBINE_SCR_END.max(if cfg.return_normed { scr_proj } else { scr_proj + U_HIDDEN });

    // ---- Stage C: Optional chunked next_proj(x_norm) -> OUTPUT[96 .. 96 + next_n_pad/16] ----
    if let Some(ref np) = cfg.next {
        let q_h = units(HIDDEN); // 24
        let (x_in_at, pixels, scr_pair_base) = if np.one_plane {
            let x_i8 = if cfg.return_normed { scr_proj } else { scr_proj + U_HIDDEN };
            let pwl = affine_pwl(np.proj.inv, np.proj.off);
            b.emit_quant_act(x_norm_at, HIDDEN, &pwl, x_i8, None);
            scr_end = scr_end.max(x_i8 + q_h);
            (x_i8, 1usize, x_i8 + q_h)
        } else {
            let x_xs = if cfg.return_normed { scr_proj } else { scr_proj + U_HIDDEN };
            let x_planes = x_xs + U_HIDDEN;
            let x_resid = x_planes + 2 * q_h;
            let src_for_split = if np.proj.inv != 1.0 {
                b.emit_dram_scale(x_norm_at, HIDDEN, np.proj.inv, x_xs);
                x_xs
            } else {
                x_norm_at
            };
            let identity = Pwl::linear(1.0);
            b.emit_quant_act(src_for_split, HIDDEN, &identity, x_planes, Some((0, 2)));
            b.emit_dequant_plane(x_planes, Some((0, 2)), HIDDEN, -1.0, 0.0, x_resid);
            b.emit_quant_add_scaled(src_for_split, x_resid, HIDDEN, INPUT_PLANE_K, INPUT_PLANE_K, x_planes, Some((1, 2)));
            scr_end = scr_end.max(x_resid + U_HIDDEN);
            (x_planes, 2usize, x_resid)
        };

        let full_bias = plane_bias_vec(np.proj.b, np.n, pixels);
        let mut start = 0usize;
        while start < np.n {
            let valid = (np.n - start).min(MAX_LINEAR_CHUNK);
            let n_chunk = valid.next_multiple_of(LANES);
            let dst_at = U_HIDDEN + units(4 * start);

            #[allow(clippy::type_complexity)]
            let (q_chunk, s_chunk, b_chunk): (std::borrow::Cow<'_, [i8]>, std::borrow::Cow<'_, [f32]>, std::borrow::Cow<'_, [f32]>) =
                if valid == n_chunk {
                    (
                        std::borrow::Cow::Borrowed(&np.proj.q[start * HIDDEN..(start + valid) * HIDDEN]),
                        std::borrow::Cow::Borrowed(&np.proj.s[start..start + valid]),
                        std::borrow::Cow::Borrowed(&full_bias[start..start + valid]),
                    )
                } else {
                    let mut q = vec![0i8; n_chunk * HIDDEN];
                    q[..valid * HIDDEN].copy_from_slice(&np.proj.q[start * HIDDEN..(start + valid) * HIDDEN]);
                    let mut s = vec![0.0f32; n_chunk];
                    s[..valid].copy_from_slice(&np.proj.s[start..start + valid]);
                    let mut bv = vec![0.0f32; n_chunk];
                    bv[..valid].copy_from_slice(&full_bias[start..start + valid]);
                    (std::borrow::Cow::Owned(q), std::borrow::Cow::Owned(s), std::borrow::Cow::Owned(bv))
                };

            if pixels == 1 {
                b.emit_linear_placed(HIDDEN, n_chunk, 1, x_in_at, dst_at, &q_chunk, &s_chunk, &b_chunk, np.wbits)?;
            } else {
                let u_chunk = units(4 * n_chunk);
                b.emit_linear_placed(HIDDEN, n_chunk, 2, x_in_at, scr_pair_base, &q_chunk, &s_chunk, &b_chunk, np.wbits)?;
                b.emit_dram_add(scr_pair_base, false, 1.0, scr_pair_base + u_chunk, 1.0 / INPUT_PLANE_K, n_chunk, dst_at);
                scr_end = scr_end.max(scr_pair_base + 2 * u_chunk);
            }
            start += valid;
        }
    }

    b.finish(
        COMBINE_FUSED_INPUT,
        HIDDEN + next_n,
        scr_end,
        "Fused MoE weighted expert combine, residual add, RMSNorm and next projection on M1A",
    )
}

/// Build the MoE weighted expert combine graph.
///
/// `INPUT` layout (`[1, 13888]` FP32 = `55,552` bytes):
/// - `[0..64]`: 8 slot weights in lanes `0..8`, followed by 56 padding floats;
/// - `[64..12352]`: 8 routed expert outputs (`8 x 1536` FP32, slot order);
/// - `[12352..13888]`: shared expert output (`1536` FP32).
///
/// Computes `out = sum_{i=0..7} w_i * y_i + shared` accumulating in slot order from zero
/// (each product rounded first), returning `[1, 1536]` FP32 (`6,144` bytes at `OUTPUT` offset 0,
/// plus one unused 64-byte zero `WEIGHT` unit so driver plan validation accepts the graph).
///
/// When `DXCC_ROUTE_CUT=N` is set, emits only the first `N` commands followed by a minimal valid
/// final store to `OUTPUT`.
pub fn combine() -> Result<NpuGraph, TargetError> {
    let (mut b, scr_end) = build_combine();
    b.apply_route_cut(HIDDEN)?;
    b.finish(COMBINE_INPUT, HIDDEN, scr_end, "MoE weighted expert combine on M1A")
}

fn build_combine() -> (RouteBuilder, u32) {
    const U_HIDDEN: u32 = (HIDDEN / 16) as u32; // 96
    const U_WEIGHTS: u32 = (COMBINE_WEIGHT_PAD / 16) as u32; // 4
    const U_EXPERTS_ALL: u32 = TOP_K as u32 * U_HIDDEN; // 768
    const SCR_W: u32 = U_HIDDEN; // 96..100 (64 FP32)
    const SCR_Y: u32 = SCR_W + U_WEIGHTS; // 100..868 (8 * 1536 FP32, reused in place for p_0..p_7)
    const SCR_END: u32 = SCR_Y + U_EXPERTS_ALL; // 868

    let mut b = RouteBuilder::new();
    // Reserve one 64-byte zero unit in WEIGHT so driver fast-plan validation (`weight_bytes > 0`)
    // and runtime arena bounds checks accept the graph without changing any commands.
    let _ = b.add_const(&[0.0; 16]);

    // Layers 0..1: Copy 64-aligned weight header (4u) and 8 expert outputs (768u) into OUTPUT scratch.
    b.emit_input_copy(0, COMBINE_WEIGHT_PAD, SCR_W);
    b.emit_input_copy(U_WEIGHTS, TOP_K * HIDDEN, SCR_Y);

    // Layer 2: Broadcast multiply w_i * y_i across all 8 slots and store p_0..p_7 into SCR_Y.
    b.prefetch_output_1pe(Some((SCR_Y, U_EXPERTS_ALL, 1)), Some((SCR_W, U_WEIGHTS, 2)));
    let mut mul = RouteBuilder::sram_alu_1pe(0x8080, U_EXPERTS_ALL, 1, 2, 4);
    mul.set(75, (1 << 24) | (U_HIDDEN << 16) | HIDDEN as u32);
    b.push(mul);
    b.emit_store(CLS_STORE, TOP_K * HIDDEN, SCR_Y, 4, None, true);
    b.layer += 1;

    // Layers 3..9: Sequential slot-order sum ((((((p_0 + p_1) + p_2) + ...) + p_7) into OUTPUT[0..96].
    b.emit_dram_add(SCR_Y, false, 1.0, SCR_Y + U_HIDDEN, 1.0, HIDDEN, 0);
    for slot in 2..TOP_K as u32 {
        b.emit_dram_add(0, false, 1.0, SCR_Y + slot * U_HIDDEN, 1.0, HIDDEN, 0);
    }

    // Layer 10: Add shared expert output directly from INPUT into OUTPUT[0..96].
    b.emit_dram_add(U_WEIGHTS + U_EXPERTS_ALL, true, 1.0, 0, 1.0, HIDDEN, 0);
    (b, SCR_END)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m1a_cnn::{add24, mul24};

    #[test]
    fn selection_builders_pass_static_checks() {
        let g = selection(2.5).unwrap();
        assert_eq!(g.input.shape_encoded, [1, 128]);
        assert_eq!(g.output.shape_encoded, [1, 128]);
        assert_eq!(g.memory.iter().find(|r| r.name == "OUTPUT").unwrap().size, 512);
        assert_eq!(g.commands, 58);

        let gb = selection_with_bias(&[0.25; EXPERTS], 2.5).unwrap();
        assert_eq!(gb.commands, 60);

        let gks = selection_keys_scores(2.5).unwrap();
        assert_eq!(gks.input.shape_encoded, [1, 256]);
        assert_eq!(gks.commands, 59);

        assert!(selection(f32::NAN).is_err());
        assert!(selection_with_bias(&[0.0; 64], 2.5).is_err());
    }

    #[test]
    fn router_and_combine_pass_static_checks() {
        let gate = vec![0.01f32; EXPERTS * HIDDEN];
        let bias = [0.0f32; EXPERTS];
        let (br, scr_r) = build_router(&gate, &bias, 2.5).unwrap();
        let full_r = br.cmds.len();
        let gr = br.finish(HIDDEN, EXPERTS, scr_r, "MoE gate matmul, sigmoid, bias and top-k router on M1A").unwrap();
        assert_eq!(gr.input.shape_encoded, [1, HIDDEN]);
        assert_eq!(gr.output.shape_encoded, [1, EXPERTS]);
        assert_eq!(gr.output.size, 4 * EXPERTS);
        assert_eq!(gr.layers, 10);
        assert_eq!(gr.commands, 142);
        assert_eq!(full_r, 142);
        assert_eq!(gr.weight.len(), 474_624);
        // No intra-bank 0xD0xx SRAM copy (the old z16 doubling form hangs DX-M1).
        for c in dxcc_command::decode(&gr.rmap).unwrap() {
            if c.get(0) == 0 && c.high(134) >> 8 == 0xD0 {
                let src_bank = (c.get(136) - crate::m1a::sram(0)) / crate::m1a::BANK_UNITS;
                let dst_bank = (c.get(138) - crate::m1a::sram(0)) / crate::m1a::BANK_UNITS;
                assert_ne!(src_bank, dst_bank, "router emitted an intra-bank SRAM copy in bank {src_bank}");
            }
        }

        assert!(router(&gate[..100], &bias, 2.5).is_err());
        assert!(router(&gate, &bias[..64], 2.5).is_err());
        assert!(router(&gate, &bias, f32::INFINITY).is_err());

        let (bc, scr_c) = build_combine();
        let full_c = bc.cmds.len();
        let gc = combine().unwrap();
        assert_eq!(gc.input.shape_encoded, [1, COMBINE_INPUT]);
        assert_eq!(gc.output.shape_encoded, [1, HIDDEN]);
        assert_eq!(gc.output.size, 4 * HIDDEN);
        assert_eq!(gc.weight.len(), UNIT);
        assert_eq!(gc.memory.iter().find(|r| r.name == "OUTPUT").unwrap().size, scr_c as usize * UNIT);
        assert_eq!(gc.commands, 23);
        assert_eq!(full_c, 23);
    }

    #[test]
    fn out_router_and_combine_next_pass_static_checks() {
        let gate = vec![0.01f32; EXPERTS * HIDDEN];
        let bias = [0.0f32; EXPERTS];
        let gamma = [1.0f32; HIDDEN];

        // Cut (1): 2048 -> 1536 o_proj + residual + post_norm + router (1-plane & 2-plane, W8 & W6).
        let q_o = vec![1i8; HIDDEN * 2048];
        let s_o = [0.01f32; HIDDEN];
        for (one_plane_o, o_wbits) in [(true, 8u8), (true, 6), (false, 8), (false, 6)] {
            let g = out_router(&OutRouter {
                o_proj: Projection { q: &q_o, s: &s_o, b: None, inv: 16.0, off: 0.0 },
                o_k: 2048,
                one_plane_o,
                o_wbits,
                post_norm_gamma: &gamma,
                eps: 1e-6,
                gate: &gate,
                bias: &bias,
                scale: 2.5,
            })
            .unwrap();
            assert_eq!(g.input.shape_encoded, [1, 2048 + HIDDEN]);
            assert_eq!(g.output.shape_encoded, [1, EXPERTS + 2 * HIDDEN]);
        }

        // Cut (2): combine + residual + RMSNorm + KDA (10256), MLA (848), head00 (8192), or None.
        for (n, return_normed, one_plane, wbits) in
            [(10256usize, false, true, 6u8), (848, false, false, 6), (8192, true, true, 6), (0, true, true, 8)]
        {
            let q = vec![1i8; n * HIDDEN];
            let s = vec![0.01f32; n];
            let next =
                (n > 0).then_some(CombineNextProj { proj: Projection { q: &q, s: &s, b: None, inv: 16.0, off: 0.0 }, n, one_plane, wbits });
            let g = combine_next(&CombineNext { norm_gamma: &gamma, eps: 1e-6, next, return_normed }).unwrap();
            assert_eq!(g.input.shape_encoded, [1, COMBINE_FUSED_INPUT]);
            assert_eq!(g.output.shape_encoded, [1, HIDDEN + n]);
        }
    }

    #[test]
    fn route_cut_produces_valid_graphs_at_every_prefix() {
        let gate = vec![0.01f32; EXPERTS * HIDDEN];
        let bias = [0.0f32; EXPERTS];
        let (br, scr_r) = build_router(&gate, &bias, 2.5).unwrap();
        let full_r = br.cmds.len();
        for keep in 0..=full_r {
            let (mut b, _) = build_router(&gate, &bias, 2.5).unwrap();
            b.cut(keep, EXPERTS);
            let g = b.finish(HIDDEN, EXPERTS, scr_r, "router cut").unwrap();
            assert_eq!(g.commands, if keep < full_r { keep + 1 } else { full_r });
        }
        let (bc, scr_c) = build_combine();
        let full_c = bc.cmds.len();
        for keep in 0..=full_c {
            let (mut b, _) = build_combine();
            b.cut(keep, HIDDEN);
            let g = b.finish(COMBINE_INPUT, HIDDEN, scr_c, "combine cut").unwrap();
            assert_eq!(g.commands, if keep < full_c { keep + 1 } else { full_c });
        }
    }

    #[test]
    fn sigmoid_pwl_tables_partition_and_approximate_to_fp24() {
        let tables = sigmoid_tables();
        for t in &tables {
            t.check().unwrap();
            assert!(t.breaks.windows(2).all(|w| w[0] < w[1]));
        }
        let mut max_err = 0.0f64;
        for i in -1600..=1600 {
            let x = flush24(t15(i as f32 * 0.01));
            let mut sum = 0.0f32;
            let mut active = 0usize;
            for t in &tables {
                let seg = t.breaks.partition_point(|&v| v <= x);
                let y = add24(mul24(x, t.slope[seg]), t.icpt[seg]);
                if y != 0.0 {
                    active += 1;
                }
                sum = add24(sum, y);
            }
            assert_eq!(active, 1, "expected exactly one active table at x={x}");
            let want = sigmoid64(f64::from(x));
            max_err = max_err.max((f64::from(sum) - want).abs());
        }
        assert!(max_err < 1e-4, "sigmoid PWL max error too large: {max_err:e}");
    }
}
