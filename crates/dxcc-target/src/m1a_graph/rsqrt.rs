// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Reciprocal square root on one SRAM unit. The three ranges use the
//! same mantissas for knots and intercepts. Slopes are independent,
//! including the zero slope in the last range of the third table.

use super::{GraphBuilder, NO_EVENT};

const BREAKS: [u32; 15] = [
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
const INTERCEPTS: [u32; 14] = [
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
const SLOPES: [[u32; 16]; 3] = [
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

/// Read v from bank 2, accumulate the PWL seed in bank 6, leave the
/// Newton update y = (3 - v * seed²) * (seed / 2) in bank 0.
pub(super) fn emit(g: &mut GraphBuilder, layer: u32) {
    for (i, (rhs, out)) in [(NO_EVENT, 6), (6, 0), (0, 6)].into_iter().enumerate() {
        let mut c = GraphBuilder::sram_op(if i == 0 { 0x1080 } else { 0x5080 }, 1, 2, rhs, out);
        let shift = (15 * i as u32) << 23;
        for (j, bits) in BREAKS.into_iter().enumerate() {
            c.set(24 + j, bits + 2 * shift);
        }
        c.words[39..55].copy_from_slice(&SLOPES[i]);
        for (j, bits) in INTERCEPTS.into_iter().enumerate() {
            c.set(56 + j, bits - shift);
        }
        c.set(71, 1);
        c.set(72, c.get(38) >> 8);
        c.set(73, c.get(24) >> 8);
        c.set(74, 0x0a05_f6fb); // input exponent ±10, output exponent ±5
        g.push(c, layer);
    }

    let mut neg = GraphBuilder::sram_op(0x8080, 1, 2, 6, 0);
    neg.set_f32(17, -1.0);
    g.push(neg, layer);
    g.push(GraphBuilder::sram_op(0x8080, 1, 6, 0, 2), layer);
    let mut refine = GraphBuilder::sram_op(0x8080, 1, 2, 6, 0);
    refine.set_f32(18, 3.0);
    refine.set_f32(21, 0.5);
    g.push(refine, layer);
}

/// Single-table reciprocal square root covering typical LLM RMSNorm variances
/// (`[3.8e-6, 4096]` for `eps >= 1e-5`, `[9.5e-7, 1024]` otherwise) with the
/// same 1-step Newton refinement (`~3.4e-4` relative accuracy) in 4 commands
/// instead of 6.
pub(super) fn emit_fast(g: &mut GraphBuilder, layer: u32, eps: f32) {
    let k: u32 = if eps >= 1e-5 { 6 } else { 5 };
    let mut c = GraphBuilder::sram_op(0x1080, 1, 2, NO_EVENT, 6);
    for (j, bits) in BREAKS.into_iter().enumerate() {
        c.set(24 + j, bits + ((2 * k) << 23));
    }
    c.set(39, 0);
    for (j, &s) in SLOPES[0][1..15].iter().enumerate() {
        c.set(40 + j, s - ((3 * k) << 23));
    }
    c.set(54, 0);
    for (j, bits) in INTERCEPTS.into_iter().enumerate() {
        c.set(56 + j, bits - (k << 23));
    }
    c.set(71, 1);
    c.set(72, c.get(38) >> 8);
    c.set(73, c.get(24) >> 8);
    c.set(74, 0x0a05_f6fb); // input exponent ±10, output exponent ±5
    g.push(c, layer);

    let mut neg = GraphBuilder::sram_op(0x8080, 1, 2, 6, 0);
    neg.set_f32(17, -1.0);
    g.push(neg, layer);
    g.push(GraphBuilder::sram_op(0x8080, 1, 6, 0, 2), layer);
    let mut refine = GraphBuilder::sram_op(0x8080, 1, 2, 6, 0);
    refine.set_f32(18, 3.0);
    refine.set_f32(21, 0.5);
    g.push(refine, layer);
}
