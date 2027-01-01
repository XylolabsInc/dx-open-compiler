// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Unmasked self-attention. Each 64-channel block of a pointwise projection is
//! already one contiguous head. Reuse the same OUTPUT scratch for every head.
//! All offsets and DMA lengths below count 64-byte units.

use super::{Arena, Image, r15, unsupported};
use crate::TargetError;
use crate::m1a::{BANK_UNITS, CLS_ELEMENTWISE, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, DMA, NONE4, sram, store, units};
use crate::m1a_conv::{CLS_CONV_INT8, input_convert_pass, input_passes, input_plan, store_input_rows};
use crate::m1a_graph::Pwl;
use dxcc_command::Command;

#[derive(Clone, Debug)]
pub struct Attention {
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub y: usize,
    pub heads: Vec<Head>,
}

/// Symmetric INT8 quantization. Steps are real units per code.
#[derive(Clone, Copy, Debug)]
pub struct Head {
    /// Q step * K step / sqrt(64)
    pub score: f32,
    /// 1 / probability step
    pub probability_inv: f32,
    /// probability step * V step / context step
    pub value: f32,
}

pub(crate) fn command(layer: u32, class: u32, mode: u32, op: u32) -> Command {
    let mut c = Command::default();
    c.set(0, class);
    c.set(1, mode);
    c.set(2, layer << 16);
    c.set(13, op);
    c.set(120, NONE4);
    c.set(205, NONE4);
    c
}

pub(crate) fn load(c: &mut Command, b: usize, addr: u32, bank: u32, len: u32, blocks: u32, pitch: u32) {
    c.set_halves(134 + b, 0xc000 | blocks, len);
    c.set(135 + b, if blocks == 1 { len } else { pitch });
    c.set(136 + b, addr);
    c.set(137 + b, len);
    c.set(138 + b, sram(bank));
}

pub(crate) fn save(c: &mut Command, b: usize, width: u32, len: u32, addr: u32, bank: u32) {
    c.set(94 + b, width << 16);
    c.set(125 + b, 2);
    store(c, 139 + b, len, addr, sram(bank));
}

/// Transpose 64x64 squares, including a short last square. Alternate bank
/// pairs so the previous square can drain while the next one transposes.
pub(crate) fn transpose(cmds: &mut Vec<Command>, layer: u32, t: u32, src: u32, dst: u32) {
    let padded = t.next_multiple_of(64);
    let mut prev = 0;
    for r in (0..t).step_by(64) {
        let n = (t - r).min(64);
        let bank = (r / 64 % 2) * 2;
        let mut c = command(layer, CLS_CONV_INT8, 0x2000_0000, 0);
        c.set(4, 0x8000_0000);
        c.set(5, n << 16);
        c.set(6, 0x8001_0000);
        c.set(92, 0x8001_0008);
        c.set(94, 64 << 16);
        c.set(102, 0x41_0000);
        c.set(113, 0x2000_0040);
        c.set(114, 64);
        c.set(120, 0x3f00_3f00 | (bank + 1) << 16 | bank);
        c.set(125, 1);
        load(&mut c, 0, src + r, bank, n, 1, n);
        c.set(177, 0x8001_0000);
        c.set(179, 64 << 16);
        c.set(187, 0x41_0000);
        if r > 0 {
            c.set(94, padded << 16);
            store(&mut c, 139, 64, dst + r - 64, sram(prev));
        }
        cmds.push(c);
        prev = bank + 1;
    }
    let mut st = command(layer, CLS_STORE_INPUT, 0, 0);
    save(&mut st, 0, padded, 64, dst + padded - 64, prev);
    cmds.push(st);
}

pub(crate) struct Product {
    pub(crate) left: u32,
    pub(crate) right: u32,
    pub(crate) out: u32,
    pub(crate) scale: f32,
    pub(crate) scores: bool,
}

impl Product {
    /// Both PEs use PE0's matrix from OUTPUT as the filter. The left operand
    /// is blocked [K/64,T,64]. Scores store FP32 column slices of a wider
    /// row. The value product stores a single block of context codes.
    fn emit(&self, cmds: &mut Vec<Command>, layer: u32, t: u32) {
        self.tiles(layer, t, self.scores, |dot, store| {
            cmds.push(dot);
            cmds.push(store);
        });
    }

    /// Keep the value contraction in FP32 storage when combining multiple
    /// activation planes. Split long batches to leave two banks per result.
    pub(crate) fn tiles(&self, layer: u32, t: u32, float: bool, mut emit: impl FnMut(Command, Command)) {
        let padded = t.next_multiple_of(64);
        let scores = self.scores;
        let resident = float && scores && matches!(t, 784 | 1200);
        let (k, width, n) = if resident {
            (64, padded, padded)
        } else if scores {
            (64, padded, if t == 1500 { 128 } else { 64 })
        } else {
            (padded, 64, 64)
        };
        // At most three banks per score tile (750 x 128 floats), five
        // banks per probability tile (375 x 1536 bytes), one for the RHS.
        // A resident plane addition must fit in one bank per PE. At
        // 1,200 rows halve the score batch too (600 × 64 floats > 128 KiB).
        // The resident QK path instead keeps all padded columns and
        // visits exactly the consecutive row pairs expected by softmax.
        let batch = if resident {
            2 * score_rows(t)
        } else if (!scores && (t == 1500 || float)) || t == 1200 {
            t / 2
        } else {
            t
        };
        for start in (0..t).step_by(batch as usize) {
            for col in (0..width).step_by(n as usize) {
                let mut c = if float {
                    command(layer, CLS_LINEAR, 0x2080_2200, 0x80)
                } else {
                    let mut c = command(layer, CLS_CONV_INT8, 0x2000_0200, 0x188);
                    c.set(14, 127);
                    c.set(15, (-128i32) as u32);
                    c.set_f32(21, self.scale);
                    c
                };
                c.set_f32(17, self.scale);
                let mut st = command(layer, if float { CLS_STORE } else { CLS_STORE_INPUT }, 0, 0);
                let split = batch.div_ceil(2);
                let start = if resident { start / 2 } else { start };
                let stride = if resident { t / 2 } else { split };
                for (b, row, r) in [(0, start, split), (85, start + stride, batch - split)] {
                    let (src, matrix, dst) = match (scores, b) {
                        (true, 0) => (0, 4, 1),
                        (true, _) => (5, 63, 6),
                        (false, 0) => (0, 6, 5),
                        (false, _) => (7, 63, 12),
                    };
                    let rem = (r - 1) % 32 + 1;
                    c.set(83 + b, r * 64);
                    c.set(92 + b, 0x8100_0100 | (r.min(32) << 16));
                    c.set(93 + b, rem << 26 | (r - rem));
                    c.set_halves(94 + b, width, n);
                    c.set_halves(95 + b, r, 1);
                    c.set(96 + b, r);
                    c.set_halves(97 + b, k, r);
                    c.set_halves(98 + b, 1, n);
                    c.set_halves(99 + b, k, 0x840);
                    c.set(101 + b, 0x21);
                    c.set(102 + b, 0x41_0000);
                    if float {
                        c.set(113 + b, 0x4000_0004);
                        c.set(114 + b, n / 16);
                        c.set(115 + b, r * 4);
                        c.set(116 + b, 0x4_0000 | (r * n / 16));
                        c.set(118 + b, 0x1e04);
                        save(&mut st, b, width, n / 16, self.out + (row * width + col) / 16, dst);
                        st.set_halves(139 + b, 0x4000 | r, n / 16);
                        st.set(140 + b, width / 16);
                    } else {
                        c.set(113 + b, 0x2000_0000);
                        c.set(116 + b, r);
                        c.set(118 + b, 0x1e00);
                        save(&mut st, b, width, r, self.out + row, dst);
                    }
                    c.set(119 + b, 0x4000_0001);
                    c.set(120 + b, 0x3f00_0000 | dst << 16 | matrix << 8 | src);
                    c.set(125 + b, 5);
                    if b == 0 {
                        c.set_halves(126, 0x300 | (k / 64), r);
                        c.set(127, if k == 64 { r } else { t });
                        c.set(128, self.left + row);
                        c.set(129, sram(src));
                        load(&mut c, b, self.right + col, matrix, k * n / 64, 1, 0);
                    } else {
                        load(&mut c, b, self.left + row, src, r, k / 64, t);
                    }
                }
                emit(c, st);
            }
        }
    }
}

// Divide each half-frame into equal batches. The FP32 padded
// logits of one batch must fit in a bank before row compaction.
const fn score_rows(t: u32) -> u32 {
    if t == 784 { 28 } else { 24 }
}

fn interpolate(breaks: [f32; 15], f: fn(f32) -> f32) -> Pwl {
    let mut table = Pwl { breaks, slope: [0.; 16], icpt: [0.; 16] };
    for i in 1..15 {
        let (x, y) = (breaks[i - 1], breaks[i]);
        table.slope[i] = r15((f(y) - f(x)) / (y - x));
        table.icpt[i] = r15(f(x) - x * table.slope[i]);
    }
    table.icpt[15] = r15(f(breaks[14]));
    table
}

/// A unary square or a pointwise product on the two SRAM strips.
/// For the last Newton operation the left operand is 2 - x.
fn paired_op(layer: u32, units: u32, src: u32, dst: u32, rhs: Option<u32>, complement: bool) -> Command {
    let mut c = command(layer, CLS_ELEMENTWISE, 0x4000_0000, if rhs.is_some() { 0x8080 } else { 0xa0 });
    c.set_f32(17, if complement { -1. } else { 1. });
    c.set_f32(18, if complement { 2. } else { 0. });
    c.set_f32(21, 1.);
    for (b, base) in [(0, 0), (85, 6)] {
        c.set(85 + b, units << 16);
        c.set(92 + b, 0x8001_0004);
        c.set(94 + b, 0x40_0000);
        c.set(102 + b, 0x41_0000);
        c.set(116 + b, units);
        c.set(118 + b, 4);
        c.set(120 + b, rhs.map_or(63, |r| base + r) << 24 | (base + dst) << 16 | 0x3f00 | (base + src));
        c.set(125 + b, 1);
    }
    c
}

/// Compact, max, subtract, exp, sum, reciprocal, multiply & expand. A row
/// has T live elements, p compact units and z units in OUTPUT. In particular
/// neither reduction may count the extra lanes of the last score tile.
pub(crate) fn softmax(cmds: &mut Vec<Command>, layer: u32, t: u32, scores: u32, exp_eighth: Option<Pwl>) {
    let p = t.div_ceil(16);
    let z = t.next_multiple_of(64) / 16;
    let precise = exp_eighth.is_some();
    let exp = exp_eighth.unwrap_or_else(|| {
        interpolate([-11., -8., -6.5, -5.4, -4.5, -3.8, -3.2, -2.65, -2.15, -1.7, -1.3, -0.94, -0.61, -0.3, 0.].map(r15), f32::exp)
    });
    // The reciprocal stage shifts by four bits in either direction outside
    // [16,256), covering the whole range of sums [1,T] after centering.
    let recip = interpolate(std::array::from_fn(|i| r15(16. * 2f32.powf(i as f32 * 4. / 14.))), f32::recip);
    let split = t.div_ceil(2);
    let tile = if precise { score_rows(t) } else { BANK_UNITS / z };
    for start in (0..split).step_by(tile as usize) {
        let rows = (split - start).min(tile);
        let mut st = command(layer, CLS_STORE, 0, 0);
        for (stage, (op, src, dst, rhs)) in [
            (0x80, 0, 1, None),
            (0, 1, 2, None),
            (0xc080, 1, 3, Some(2)),
            (0x1080, 3, if precise { 0 } else { 1 }, None),
            (0, 1, 3, None),
            (0x1080, 3, 2, None),
            (0x8080, 1, 3, Some(if precise { 4 } else { 2 })),
        ]
        .into_iter()
        .enumerate()
        {
            let reduce = op == 0;
            let mut c = command(layer, CLS_ELEMENTWISE, if reduce { 0x4080_2000 } else { 0x4000_0000 }, op);
            if !reduce {
                c.set_f32(17, 1.);
            }
            if rhs.is_some() {
                c.set_f32(21, 1.);
                c.set(75, 0x0100_0000 | p << 16 | t);
            }
            if stage == 3 {
                exp.write(&mut c);
            }
            if stage == 5 {
                recip.write(&mut c);
                c.set(71, 1);
                c.set(72, 256f32.to_bits() >> 8);
                c.set(73, 16f32.to_bits() >> 8);
                c.set(74, 0x0404_fcfc);
            }
            for (b, base, row) in [(0, 0, start), (85, 6, split + start)] {
                let live = rows.min(t - row);
                let addr = scores + row * z;
                let len = match stage {
                    1 | 4 | 5 => rows.div_ceil(16),
                    0 | 6 => live * p,
                    _ => rows * p,
                };
                c.set(92 + b, if reduce { 0x8001_000a } else { 0x8001_0004 });
                c.set(94 + b, 0x40_0000);
                c.set(102 + b, 0x41_0000);
                c.set(116 + b, len);
                c.set(118 + b, 4);
                c.set(120 + b, rhs.map_or(63, |bank| base + bank) << 24 | (base + dst) << 16 | 0x3f00 | (base + src));
                c.set(125 + b, 1);
                if stage == 0 {
                    c.set(83 + b, 1);
                    c.set_halves(85 + b, live * p, p);
                    c.set_halves(86 + b, z, live);
                    load(&mut c, b, addr, base, live * z, 1, 0);
                } else if reduce {
                    c.set(121 + b, (if stage == 1 { 5 } else { 4 }) << 24 | t << 8 | p);
                    c.set_halves(122 + b, rows * p, rows);
                } else {
                    c.set(85 + b, (if stage == 5 { rows.div_ceil(16) } else { rows * p }) << 16);
                    if stage == 6 {
                        c.set(113 + b, 0x2000_0000 | p);
                        c.set(114 + b, z);
                        save(&mut st, b, 64, live * z, addr, base + dst);
                    }
                }
            }
            cmds.push(c);
            if precise && stage == 3 {
                // Restore exp(x) from exp(x/8) while both halves are in SRAM.
                for (src, dst) in [(0, 1), (1, 0), (0, 1)] {
                    cmds.push(paired_op(layer, rows * p, src, dst, None, false));
                }
            }
            if precise && stage == 5 {
                // The piecewise reciprocal seed overestimates 1/s. Square
                // its relative error with one Newton step r * (2 - s*r).
                let n = rows.div_ceil(16);
                cmds.push(paired_op(layer, n, 3, 0, Some(2), false));
                cmds.push(paired_op(layer, n, 0, 4, Some(2), true));
            }
        }
        cmds.push(st);
    }
}

fn probabilities(cmds: &mut Vec<Command>, layer: u32, t: u32, src: u32, dst: u32, inv: f32) -> Result<(), TargetError> {
    let (width, rows) = (t.next_multiple_of(64) as usize, t as usize);
    let plan = input_plan(width, rows, 1)?;
    let passes = input_passes(width, rows, 1);
    for (i, &r) in passes.iter().enumerate() {
        let prev = i.checked_sub(1).map(|j| (passes[j], dst + passes[j].0 as u32));
        let mut c = input_convert_pass(&plan, inv, 0., r, i % 2, prev);
        c.set(2, layer << 16);
        c.set(134, c.get(134) | 0x8000_0000);
        c.set(136, src + c.get(136));
        cmds.push(c);
    }
    let last = *passes.last().unwrap();
    let mut st = store_input_rows(&plan, last, (passes.len() - 1) % 2, dst + last.0 as u32);
    st.set(2, layer << 16);
    cmds.push(st);
    Ok(())
}

impl Attention {
    pub(super) fn emit(
        &self,
        images: &[Image],
        at: &[u32],
        arena: &mut Arena,
        cmds: &mut Vec<Command>,
        layer: &mut u32,
        weights: &mut Vec<u8>,
    ) -> Result<(), TargetError> {
        let frames = images[self.q].w;
        if !matches!(frames, 189 | 1500) || !(1..=64).contains(&self.heads.len()) {
            return unsupported("attention requires 189 or 1500 frames and 1..64 heads of width 64");
        }
        for i in [self.q, self.k, self.v, self.y] {
            let im = &images[i];
            if (im.h, im.w, im.c) != (1, frames, self.heads.len() * 64) || im.fp32 {
                return Err(TargetError::Invalid("attention images must be matching INT8 sequences".into()));
            }
        }
        let t = frames as u32;
        let padded = t.next_multiple_of(64);
        let scratch = padded * 2 + t * padded / 16 + t * padded / 64;
        let kt = arena.alloc(scratch);
        let values = kt + padded;
        let scores = values + padded;
        let probs = scores + t * padded / 16;
        // The probability conversion writes full 64-lane blocks. Give the
        // last block real zero rows in V, independent of any padded lanes.
        let tail = padded - t;
        let zeros = units(weights.len());
        weights.resize(weights.len() + tail as usize * 64, 0);
        let mut fetch = command(*layer, 0, 0, 0);
        fetch.set(125, 0x40);
        fetch.set(130, DMA);
        fetch.set_halves(131, tail, tail);
        fetch.set(132, zeros);
        fetch.set(133, sram(0));
        cmds.push(fetch);
        let mut st = command(*layer, CLS_STORE_INPUT, 0, 0);
        save(&mut st, 0, 64, tail, values + t, 0);
        cmds.push(st);
        for (head, h) in self.heads.iter().enumerate() {
            if ![h.score, h.probability_inv, h.value].into_iter().all(|s| s.is_finite() && s > 0.) {
                return Err(TargetError::Invalid("invalid attention scale".into()));
            }
            let offset = head as u32 * t;
            *layer += 1;
            transpose(cmds, *layer, t, at[self.k] + offset, kt);
            *layer += 1;
            Product { left: at[self.q] + offset, right: kt, out: scores, scale: h.score, scores: true }.emit(cmds, *layer, t);
            *layer += 1;
            softmax(cmds, *layer, t, scores, None);
            *layer += 1;
            probabilities(cmds, *layer, t, scores, probs, h.probability_inv)?;
            *layer += 1;
            let mut fetch = command(*layer, 0, 0, 0);
            load(&mut fetch, 0, at[self.v] + offset, 0, t, 1, 0);
            cmds.push(fetch);
            let mut st = command(*layer, CLS_STORE_INPUT, 0, 0);
            save(&mut st, 0, 64, t, values, 0);
            cmds.push(st);
            *layer += 1;
            Product { left: probs, right: values, out: at[self.y] + offset, scale: h.value, scores: false }.emit(cmds, *layer, t);
        }
        arena.release(kt, scratch);
        Ok(())
    }
}
