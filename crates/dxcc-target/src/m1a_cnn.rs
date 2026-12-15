// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! Convolutional graphs of several layers on M1A, and the host model of their arithmetic.
//!
//! A [`CnnGraph`] is a list of operations on images: convolutions (with an activation and an
//! optional residual addition fused in, INT8 or FP32 result) and pooling. Intermediate images are
//! INT8 in the OUTPUT region, stored in blocks of 64 channels (`[c / 64][h w][64]`); the graph
//! output is the FP32 result of the last convolution at unit 0.
//!
//! Learned from reference compiles of small CNN graphs (tools/oracle/cnn_refs.py, FORMAT.md
//! section 4d): a convolution that feeds another layer is class `0x808` and requantizes its result
//! to INT8 with the next layer's scale folded into its per-channel scale and bias; ReLU and ReLU6
//! clamp in the output code domain, other activations use the 16-segment table with the
//! quantization folded in; a residual addition loads the convolution input through the second
//! operand descriptor and adds the residual codes times word 21.

use crate::m1a::{LANES, SRAM_BANKS, ceil_div, sram, units};
use crate::m1a_conv::conv_steps_gap;
use crate::m1a_conv::{
    self, CLS_CONV_INT8, ConvAct, ConvIo, ConvPlan, conv_command, input_convert, input_convert_pass, input_passes, pack_rows,
    prefetch_command, q_row, store_f32, store_input_at, store_input_rows, store_int8,
};
use crate::m1a_graph::Pwl;
use crate::{ConvSpec, MemRegion, NpuGraph, TargetError, TensorLayout};
use dxcc_command::{Command, encode};

/// Truncate to 15 mantissa bits (the device reads FP24 constants and operands).
pub fn t15(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0xFFFF_FF00)
}

/// Round to 15 mantissa bits, ties to even.
pub fn r15(x: f32) -> f32 {
    let u = x.to_bits() as u64;
    f32::from_bits(((u + 0x7F + ((u >> 8) & 1)) & 0xFFFF_FF00) as u32)
}

/// The device's input conversion of one value (FORMAT.md section 2.1).
pub fn quantize_input(x: f32, inv: f32, off: f32) -> i8 {
    r15(r15(t15(x) * inv) + off).round_ties_even().clamp(-128.0, 127.0) as i8
}

fn unsupported<T>(what: impl Into<String>) -> Result<T, TargetError> {
    Err(TargetError::Unsupported { target: "M1A", what: what.into() })
}

/// An image tensor of the graph. INT8 images carry their quantization: real = (code - zp) * scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub scale: f32,
    pub zp: f32,
}

impl Image {
    /// Stored channels (a multiple of 64).
    pub fn cp(&self) -> usize {
        ceil_div(self.c, LANES) * LANES
    }
    pub fn pixels(&self) -> usize {
        self.h * self.w
    }
    /// INT8 size in 64-byte units.
    pub fn units(&self) -> u32 {
        (self.cp() / LANES * self.pixels()) as u32
    }
    /// The code the device pads this image with.
    pub fn pad_code(&self) -> i8 {
        self.zp.round_ties_even().clamp(-128.0, 127.0) as i8
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolKind {
    Max,
    Avg,
}

#[derive(Clone, Debug)]
pub struct Conv {
    pub x: usize,
    pub y: usize,
    pub spec: ConvSpec,
    /// [n][ky][kx][c] ([n][ky][kx] depthwise)
    pub q: Vec<i8>,
    /// per-channel scale and bias as stored (already in the output code domain for INT8 results
    /// with no table)
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
    pub act: ConvAct,
    /// residual image and its multiplier (word 21)
    pub residual: Option<(usize, f32)>,
    pub int8_out: bool,
    /// a global average pool fused after the convolution: the result is one pixel, the mean
    /// of the codes of every output pixel, in the convolution's own quantization [R]
    pub gap: bool,
}

/// INT8 to INT8 requantization of a one-pixel image: `code' = r(code x scale + off)` (class
/// `0x808`, word 13 `0x88`), as DEEPX's compiler requantizes a fused average to its own range [R].
#[derive(Clone, Debug)]
pub struct Requant {
    pub x: usize,
    pub y: usize,
    pub scale: f32,
    pub off: f32,
}

#[derive(Clone, Debug)]
pub struct Pool {
    pub x: usize,
    pub y: usize,
    pub kind: PoolKind,
    pub k: usize,
    pub s: usize,
    pub p: usize,
}

#[derive(Clone, Debug)]
pub enum Op {
    Conv(Box<Conv>),
    Pool(Pool),
    Requant(Requant),
}

impl Op {
    fn output(&self) -> usize {
        match self {
            Op::Conv(c) => c.y,
            Op::Pool(p) => p.y,
            Op::Requant(r) => r.y,
        }
    }
    fn inputs(&self) -> Vec<usize> {
        match self {
            Op::Conv(c) => std::iter::once(c.x).chain(c.residual.map(|r| r.0)).collect(),
            Op::Pool(p) => vec![p.x],
            Op::Requant(r) => vec![r.x],
        }
    }
}

/// A graph on one image input: tensor 0 is the input after its conversion with (inv, off).
#[derive(Clone, Debug)]
pub struct CnnGraph {
    pub images: Vec<Image>,
    pub inv: f32,
    pub off: f32,
    pub ops: Vec<Op>,
    /// The input is a packed uint8 RGB image `[H][W][3]` (image 0 has 3 channels): the device
    /// converts its bytes with (inv, off) and formats it to one pixel per 64 bytes [R].
    pub rgb: bool,
}

impl CnnGraph {
    pub fn output(&self) -> &Image {
        &self.images[self.ops.last().map_or(0, Op::output)]
    }
    fn check(&self) -> Result<(), TargetError> {
        let Some(Op::Conv(last)) = self.ops.last() else {
            return unsupported("graphs that do not end with a convolution");
        };
        if last.int8_out || last.spec.n < LANES {
            return unsupported("a last convolution with an INT8 result or fewer than 64 outputs");
        }
        let mut written = vec![false; self.images.len()];
        written[0] = true;
        for (i, op) in self.ops.iter().enumerate() {
            for x in op.inputs() {
                if !written.get(x).copied().unwrap_or(false) {
                    return Err(TargetError::Invalid(format!("op {i} reads image {x} before it is written")));
                }
            }
            let y = op.output();
            if y >= written.len() || written[y] {
                return Err(TargetError::Invalid(format!("op {i} writes image {y} twice or out of range")));
            }
            written[y] = true;
            if let Op::Conv(c) = op
                && i + 1 < self.ops.len()
                && !c.int8_out
            {
                return unsupported("FP32 results inside the graph");
            }
        }
        Ok(())
    }
}

/// Plan of a pooling layer: output rows split between the PEs like a convolution's.
#[derive(Clone, Debug)]
pub struct PoolPlan {
    pub cp: usize,
    pub h: usize,
    pub w: usize,
    pub ho: usize,
    pub wo: usize,
    pub out_rows: [(usize, usize); 2],
    pub in_rows: [(usize, usize); 2],
    /// SRAM banks: PE0's input and output, PE1's input and output
    pub banks: [u32; 4],
}

/// Passes of a pooling layer: one command when each PE's input fits a bank, else the fewest
/// double-buffered passes over each PE's half of the rows whose two bank sets fit SRAM [R].
pub fn pool_passes(x: &Image, p: &Pool) -> Result<Vec<PoolPlan>, TargetError> {
    let one = pool_plan(x, p)?;
    let bank = crate::m1a::BANK_BYTES;
    let inb = |pp: &PoolPlan, pe: usize| crate::m1a::banks((pp.in_rows[pe].1 - pp.in_rows[pe].0) * pp.w * pp.cp);
    if (0..2).all(|pe| inb(&one, pe) <= 1) {
        return Ok(vec![one]);
    }
    let half = one.out_rows[0].1;
    if one.out_rows[1].1 - one.out_rows[1].0 != half {
        return unsupported("pooling passes over an odd number of rows");
    }
    let rows = |pp: &PoolPlan, (a, b): (usize, usize)| ((a * p.s).saturating_sub(p.p), ((b - 1) * p.s + p.k - p.p).min(pp.h));
    for np in 2..=half {
        let (base, extra) = (half / np, half % np);
        let mut steps = Vec::new();
        let (mut ib, mut ob) = (0, 0);
        let mut a = 0;
        for i in 0..np {
            let r = base + usize::from(i < extra);
            let mut q = one.clone();
            q.out_rows = [(a, a + r), (half + a, half + a + r)];
            q.in_rows = [rows(&q, q.out_rows[0]), rows(&q, q.out_rows[1])];
            for pe in 0..2 {
                ib = ib.max(inb(&q, pe));
                ob = ob.max(crate::m1a::banks(r * q.wo * q.cp));
            }
            steps.push(q);
            a += r;
        }
        let set = 2 * (ib + ob);
        if 2 * set > SRAM_BANKS || ib * bank > 4 * bank {
            continue;
        }
        for (i, q) in steps.iter_mut().enumerate() {
            let b0 = ((i % 2) * set) as u32;
            let (ib, ob) = (ib as u32, ob as u32);
            q.banks = [b0, b0 + ib, b0 + ib + ob, b0 + 2 * ib + ob];
        }
        return Ok(steps);
    }
    unsupported("pooling an image too large for passes")
}

pub fn pool_plan(x: &Image, p: &Pool) -> Result<PoolPlan, TargetError> {
    let (h, w, k, s, pad) = (x.h, x.w, p.k, p.s, p.p);
    if k == 0 || s == 0 || pad >= k || h + 2 * pad < k || w + 2 * pad < k {
        return Err(TargetError::Invalid(format!("pooling {k}x{k} stride {s} pad {pad} on {h}x{w}")));
    }
    let ho = (h + 2 * pad - k) / s + 1;
    let wo = (w + 2 * pad - k) / s + 1;
    if ho < 2 {
        return unsupported("pooling to fewer than two output rows");
    }
    let half = ho.div_ceil(2);
    let out_rows = [(0, half), (half, ho)];
    let rows = |(a, b): (usize, usize)| ((a * s).saturating_sub(pad), ((b - 1) * s + k - pad).min(h));
    Ok(PoolPlan { cp: x.cp(), h, w, ho, wo, out_rows, in_rows: [rows(out_rows[0]), rows(out_rows[1])], banks: [0, 1, 2, 3] })
}

/// One pooling command (class `0x808`, word 10 the kind, 11 the window size, 12 the average's
/// reciprocal in Q24) [R].
pub fn pool_command(pp: &PoolPlan, p: &Pool, layer: u32, in_at: u32, pad_code: i8) -> Command {
    let mut x = Command::default();
    let cp = pp.cp as u32;
    x.set(0, CLS_CONV_INT8);
    let batch = p.kind == PoolKind::Avg && p.k == p.s && p.p == 0;
    x.set(1, if batch { 0x2040_2100 } else { 0x2000_0100 });
    x.set_halves(2, layer, 0);
    x.set(10, if p.kind == PoolKind::Max { 0x8000_0000 } else { 0xC000_0000 });
    x.set(11, (p.k * p.k) as u32);
    if p.kind == PoolKind::Avg {
        x.set(12, ((1u64 << 24) as f64 / (p.k * p.k) as f64).round() as u32);
    }
    let [i0, o0, i1, o1] = pp.banks;
    x.set(120, 0x3F00_3F00 | (o0 << 16) | i0);
    x.set(205, 0x3F00_3F00 | (o1 << 16) | i1);
    x.set(125, 1);
    x.set(210, 1);
    let blocks = cp / LANES as u32;
    for pe in 0..2 {
        let o = 85 * pe;
        let (a, b) = pp.out_rows[pe];
        let (ra, rb) = pp.in_rows[pe];
        let px = ((b - a) * pp.wo) as u32;
        let inpx = ((rb - ra) * pp.w) as u32;
        x.set(83 + o, px * 64);
        x.set(92 + o, 0x8001_0001);
        x.set(94 + o, (cp << 16) | cp);
        x.set(95 + o, (((b - a) as u32) << 16) | pp.wo as u32);
        x.set(96 + o, px);
        x.set(97 + o, (cp << 16) | (rb - ra) as u32);
        x.set(98 + o, ((pp.w as u32) << 16) | cp);
        x.set(99 + o, (1 << 16) | ((p.k as u32) << 11) | ((p.k as u32) << 6));
        let pd = p.p as u32;
        let top = a * p.s < p.p;
        let bottom = (b - 1) * p.s + p.k > pp.h + p.p;
        let right = (pp.wo - 1) * p.s + p.k > pp.w + p.p;
        x.set(
            100 + o,
            if p.p > 0 || right || bottom || p.kind == PoolKind::Max {
                ((pad_code as u8 as u32) << 24)
                    | if right { pd << 18 } else { 0 }
                    | (pd << 12)
                    | if top { pd } else { 0 }
                    | if bottom { pd << 6 } else { 0 }
            } else {
                0
            },
        );
        x.set(101 + o, ((2 * p.s as u32) << 4) | p.s as u32);
        x.set(102 + o, 0x41_0000);
        x.set(113 + o, 0x2000_0000);
        x.set(116 + o, px * blocks);
        x.set(118 + o, 0x1E00);
        x.set(119 + o, (1u32 << 30) / pp.wo as u32 + 1);
        x.set(134 + o, 0xC000_0000 | (blocks << 16) | inpx);
        x.set(135 + o, if blocks > 1 { (pp.h * pp.w) as u32 } else { inpx });
        x.set(136 + o, in_at + (ra * pp.w) as u32);
        x.set(137 + o, inpx);
        x.set(138 + o, sram(if pe == 0 { i0 } else { i1 }));
    }
    x
}

/// Store words of a pooling pass's result (139-143, PE1 224-228).
fn pool_store_words(x: &mut Command, pp: &PoolPlan, out_at: u32) {
    let blocks = (pp.cp / LANES) as u32;
    let opx = (pp.ho * pp.wo) as u32;
    for pe in 0..2 {
        let o = 85 * pe;
        let (a, b) = pp.out_rows[pe];
        let px = ((b - a) * pp.wo) as u32;
        x.set(139 + o, ((0x4000 | blocks) << 16) | px);
        x.set(140 + o, if blocks > 1 { opx } else { px });
        x.set(141 + o, out_at + (a * pp.wo) as u32);
        x.set(142 + o, px);
        x.set(143 + o, sram(pp.banks[2 * pe + 1]));
    }
}

fn pool_store(pp: &PoolPlan, layer: u32, out_at: u32) -> Command {
    let mut x = Command::default();
    x.set(0, crate::m1a::CLS_STORE_INPUT);
    x.set_halves(2, layer, 0);
    x.set(94, (pp.cp as u32) << 16);
    x.set(179, (pp.cp as u32) << 16);
    x.set(120, 0x3F3F_3F3F);
    x.set(205, 0x3F3F_3F3F);
    x.set(125, 2);
    x.set(210, 2);
    pool_store_words(&mut x, pp, out_at);
    x
}

/// The requantization of a one-pixel INT8 image of `cp` stored channels [R].
pub fn requant_command(cp: usize, layer: u32, in_at: u32, scale: f32, off: f32) -> Command {
    let (c, u) = (cp as u32, (cp / LANES) as u32);
    let mut x = Command::default();
    x.set(0, CLS_CONV_INT8);
    x.set(1, 0x2040_2000);
    x.set_halves(2, layer, 0);
    x.set(13, 0x88);
    x.set(14, 0x7F);
    x.set(15, 0xFFFF_FF80);
    x.set_f32(17, scale);
    x.set_f32(18, off);
    for (i, v) in [
        (83, 0x40),
        (85, u << 16),
        (92, 0x8001_0004),
        (94, (c << 16) | c),
        (95, 0x1_0001),
        (96, 1),
        (97, (c << 16) | 1),
        (98, 0x1_0000),
        (101, 0x21),
        (102, 0x41_0000),
        (113, 0x2000_0000),
        (116, u),
        (118, 0x1E00),
        (119, 0x4000_0001),
        (120, 0x3F01_3F00),
        (125, 1),
        (134, 0xC001_0000 | u),
        (135, u),
        (136, in_at),
        (137, u),
        (138, sram(0)),
        (177, 0x8001_0000),
        (179, 0x40_0000),
        (187, 0x41_0000),
        (205, 0x3F3F_3F3F),
    ] {
        x.set(i, v);
    }
    x
}

fn requant_store(cp: usize, layer: u32, out_at: u32) -> Command {
    let u = (cp / LANES) as u32;
    let mut x = Command::default();
    x.set(0, crate::m1a::CLS_STORE_INPUT);
    x.set_halves(2, layer, 0);
    for (i, v) in [
        (94, (cp as u32) << 16),
        (120, 0x3F3F_3F3F),
        (125, 2),
        (139, 0x4001_0000 | u),
        (140, u),
        (141, out_at),
        (142, u),
        (143, sram(1)),
        (205, 0x3F3F_3F3F),
    ] {
        x.set(i, v);
    }
    x
}

/// Rows per command of a packed RGB image: the most whose bytes fill 64-byte units and stay within
/// `limit` bytes of SRAM per pixel byte count `per_px`.
fn rgb_rows(w: usize, h: usize, per_px: usize, limit: usize) -> Result<usize, TargetError> {
    let mut r = (limit / (per_px * w)).min(h);
    while r > 0 && !(3 * w * r).is_multiple_of(LANES) {
        r -= 1;
    }
    if r == 0 { unsupported("packed RGB rows that do not fill 64-byte units") } else { Ok(r) }
}

/// The commands of a packed RGB input [R]: byte conversion of row groups (class `0x808`, word 13
/// `0x88`, one PE, layer 0) into a packed INT8 copy in the OUTPUT region, then the formatter
/// (class `0x8`, word 81 `0x8000_0000`, layer 1) that writes one pixel per 64 bytes at `img_at`.
fn rgb_input(cmds: &mut Vec<Command>, arena: &mut Arena, x0: &Image, img_at: u32, inv: f32, off: f32) -> Result<(), TargetError> {
    let (h, w) = (x0.h, x0.w);
    if !(3 * h * w).is_multiple_of(LANES) {
        return unsupported("a packed RGB image whose bytes do not fill 64-byte units");
    }
    let packed = (3 * h * w / LANES) as u32;
    let packed_at = arena.alloc(packed);
    let bank = crate::m1a::BANK_BYTES;
    // conversion: in and out of 3 bytes per pixel, four banks each
    let rc = rgb_rows(w, h, 3, 4 * bank)?;
    let mut a = 0;
    while a < h {
        let r = rc.min(h - a);
        let (px, u) = ((r * w) as u32, (3 * r * w / LANES) as u32);
        let inb = crate::m1a::banks(3 * r * w) as u32;
        let mut x = Command::default();
        x.set(0, CLS_CONV_INT8);
        x.set(1, 0x0040_2000);
        x.set(13, 0x88);
        x.set(14, 0x7F);
        x.set(15, 0xFFFF_FF80);
        x.set_f32(17, inv);
        x.set_f32(18, off);
        for (i, v) in [
            (83, px * 64),
            (85, u << 16),
            (92, 0x8001_0004),
            (94, 0x40_0040),
            (95, ((r as u32) << 16) | w as u32),
            (96, px),
            (97, (3 << 16) | r as u32),
            (98, (w as u32) << 16),
            (101, 0x21),
            (102, 0x41_0000),
            (113, 0x2000_0000),
            (116, u),
            (118, 0x1E00),
            (119, (1u32 << 30) / w as u32 + 1),
            (120, 0x3F00_3F00 | (inb << 16)),
            (125, 1),
            (134, 0x4001_0000 | u),
            (135, u),
            (136, (3 * a * w / LANES) as u32),
            (137, u),
            (138, sram(0)),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
            (205, 0x3F3F_3F3F),
        ] {
            x.set(i, v);
        }
        cmds.push(x);
        let mut st = Command::default();
        for (i, v) in [
            (0, crate::m1a::CLS_STORE_INPUT),
            (94, 0x40_0000),
            (120, 0x3F3F_3F3F),
            (125, 2),
            (139, 0x4001_0000 | u),
            (140, u),
            (141, packed_at + (3 * a * w / LANES) as u32),
            (142, u),
            (143, sram(inb)),
            (205, 0x3F3F_3F3F),
        ] {
            st.set(i, v);
        }
        cmds.push(st);
        a += r;
    }
    // formatter: 3 bytes in, 64 out per pixel, at most four banks of output
    let rf = rgb_rows(w, h, 64, 4 * bank)?;
    let mut a = 0;
    while a < h {
        let r = rf.min(h - a);
        let (px, u) = ((r * w) as u32, (3 * r * w / LANES) as u32);
        let inb = crate::m1a::banks(3 * r * w) as u32;
        let mut x = Command::default();
        x.set(0, 0x8);
        x.set(1, 0x2000_0000);
        x.set_halves(2, 1, 0);
        for (i, v) in [
            (81, 0x8000_0000),
            (92, 0x8001_0005),
            (94, 0x3_0040),
            (95, ((r as u32) << 16) | w as u32),
            (96, px),
            (97, (3 << 16) | r as u32),
            (98, (w as u32) << 16),
            (102, 0x41_0000),
            (113, 0x2000_0000),
            (116, px),
            (120, 0x3F00_3F00 | (inb << 16)),
            (125, 1),
            (134, 0xC001_0000 | u),
            (135, u),
            (136, packed_at + (3 * a * w / LANES) as u32),
            (137, u),
            (138, sram(0)),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
            (205, 0x3F3F_3F3F),
        ] {
            x.set(i, v);
        }
        cmds.push(x);
        let mut st = Command::default();
        st.set_halves(2, 1, 0);
        for (i, v) in [
            (0, crate::m1a::CLS_STORE_INPUT),
            (94, 0x40_0000),
            (120, 0x3F3F_3F3F),
            (125, 2),
            (139, 0x4001_0000 | px),
            (140, px),
            (141, img_at + (a * w) as u32),
            (142, px),
            (143, sram(inb)),
            (205, 0x3F3F_3F3F),
        ] {
            st.set(i, v);
        }
        cmds.push(st);
        a += r;
    }
    arena.release(packed_at, packed);
    Ok(())
}

/// First-fit allocation of the OUTPUT region in 64-byte units.
struct Arena {
    free: Vec<(u32, u32)>,
    top: u32,
}

impl Arena {
    fn alloc(&mut self, n: u32) -> u32 {
        if let Some(i) = self.free.iter().position(|&(_, len)| len >= n) {
            let (at, len) = self.free[i];
            if len == n {
                self.free.remove(i);
            } else {
                self.free[i] = (at + n, len - n);
            }
            return at;
        }
        let at = self.top;
        self.top += n;
        at
    }
    fn release(&mut self, at: u32, n: u32) {
        self.free.push((at, n));
        self.free.sort_unstable();
        let mut merged: Vec<(u32, u32)> = Vec::new();
        for (a, l) in self.free.drain(..) {
            match merged.last_mut() {
                Some((pa, pl)) if *pa + *pl == a => *pl += l,
                _ => merged.push((a, l)),
            }
        }
        self.free = merged;
    }
}

/// The command stream, weight section and memory map of a graph.
pub fn compile(g: &CnnGraph) -> Result<NpuGraph, TargetError> {
    g.check()?;
    let out_c = g.output().c;
    // an FP32 result whose last 64-channel group is partial computes whole groups (zero weights,
    // scale and bias); the output keeps its channel count with rows of whole groups
    let padded;
    let g = match g.ops.last() {
        Some(Op::Conv(c)) if !c.int8_out && c.spec.n % LANES != 0 => {
            let mut p = g.clone();
            let np = c.spec.n.next_multiple_of(LANES);
            let row = c.q.len() / c.spec.n;
            if let Some(Op::Conv(pc)) = p.ops.last_mut() {
                pc.spec.n = np;
                pc.q.resize(np * row, 0);
                pc.scale.resize(np, 0.0);
                pc.bias.resize(np, 0.0);
            }
            p.images[c.y].c = np;
            padded = p;
            &padded
        }
        _ => g,
    };
    let x0 = &g.images[0];
    let first = match &g.ops[0] {
        Op::Conv(c) => c.spec,
        _ => return unsupported("graphs that start with pooling"),
    };
    if first.c != x0.c || first.h != x0.h || first.w != x0.w {
        return Err(TargetError::Invalid("the first convolution must read the input image".into()));
    }
    let in_plan = if g.rgb { m1a_conv::input_plan(LANES, x0.h, x0.w)? } else { m1a_conv::input_plan(x0.c, x0.h, x0.w)? };
    let plans: Vec<Option<Vec<ConvPlan>>> = g
        .ops
        .iter()
        .map(|op| match op {
            Op::Conv(c) => conv_steps_gap(c.spec, c.residual.is_some(), c.int8_out, c.gap).map(Some),
            Op::Pool(_) | Op::Requant(_) => Ok(None),
        })
        .collect::<Result<_, _>>()?;
    // last use of every image
    let mut last = vec![0usize; g.images.len()];
    for (i, op) in g.ops.iter().enumerate() {
        for x in op.inputs() {
            last[x] = i;
        }
    }
    let out = g.output();
    let lanes_out = ceil_div(out.c, LANES) * LANES;
    let out_units = (out.pixels() * lanes_out * 4 / 64) as u32;
    let mut arena = Arena { free: Vec::new(), top: out_units };
    let mut at = vec![0u32; g.images.len()];
    at[0] = arena.alloc(x0.units());
    // weight section: every scale, then every bias, then every layer's weights
    let convs: Vec<&Conv> = g.ops.iter().filter_map(|o| if let Op::Conv(c) = o { Some(&**c) } else { None }).collect();
    let padded = |n: usize| ceil_div(n, 16) * 16;
    let mut wsec: Vec<u8> = Vec::new();
    let mut scale_src = Vec::new();
    for c in &convs {
        scale_src.push(units(wsec.len()));
        for i in 0..padded(c.spec.n) {
            wsec.extend(c.scale.get(i).copied().unwrap_or(0.0).to_le_bytes());
        }
    }
    let mut bias_src = Vec::new();
    for c in &convs {
        bias_src.push(units(wsec.len()));
        for i in 0..padded(c.spec.n) {
            wsec.extend(c.bias.get(i).copied().unwrap_or(crate::m1a::PAD_BIAS).to_le_bytes());
        }
    }
    let mut weight_src = Vec::new();
    for (c, p) in convs.iter().zip(plans.iter().flatten().map(|v| &v[0])) {
        if c.q.len() != c.spec.n * q_row(p) || c.scale.len() != c.spec.n || c.bias.len() != c.spec.n {
            return Err(TargetError::Invalid(format!("convolution {:?}: weights, scales or biases of the wrong size", c.spec)));
        }
        weight_src.push(units(wsec.len()));
        wsec.extend(pack_rows(p, &c.q));
        wsec.resize(wsec.len().next_multiple_of(64), 0);
    }
    let mut cmds = Vec::new();
    let passes = input_passes(x0.c, x0.h, x0.w);
    if g.rgb {
        rgb_input(&mut cmds, &mut arena, x0, at[0], g.inv, g.off)?;
    } else if passes.len() == 1 {
        cmds.push(input_convert(&in_plan, g.inv, g.off));
        cmds.push(store_input_at(&in_plan, at[0]));
    } else {
        // passes of rows, double-buffered: each conversion stores the previous one's rows [R]
        let row_at = |r: (usize, usize)| at[0] + (r.0 * x0.w) as u32;
        for (i, &r) in passes.iter().enumerate() {
            let prev = if i > 0 { Some((passes[i - 1], row_at(passes[i - 1]))) } else { None };
            cmds.push(input_convert_pass(&in_plan, g.inv, g.off, r, i % 2, prev));
        }
        let last = *passes.last().unwrap();
        cmds.push(store_input_rows(&in_plan, last, (passes.len() - 1) % 2, row_at(last)));
    }
    let mut layer = 3u32;
    let mut ci = 0;
    for (i, op) in g.ops.iter().enumerate() {
        let y = op.output();
        let img = &g.images[y];
        let is_last = i + 1 == g.ops.len();
        at[y] = if is_last { 0 } else { arena.alloc(img.units()) };
        match op {
            Op::Conv(c) => {
                let steps = plans[i].as_ref().unwrap();
                let p = &steps[0];
                let (sx, sy) = (&g.images[c.x], img);
                let (oh, ow) = if c.gap { (1, 1) } else { (p.ho, p.wo) };
                if (sx.c, sx.h, sx.w) != (c.spec.c, c.spec.h, c.spec.w) || (sy.c, sy.h, sy.w) != (c.spec.n, oh, ow) {
                    return Err(TargetError::Invalid(format!("convolution {:?} on images {sx:?} -> {sy:?}", c.spec)));
                }
                let io = ConvIo {
                    layer,
                    input_at: at[c.x],
                    out_at: at[y],
                    int8_out: c.int8_out,
                    pad_code: sx.pad_code(),
                    weight_src: weight_src[ci],
                    scale_src: scale_src[ci],
                    bias_src: bias_src[ci],
                    act: c.act.clone(),
                    residual: c.residual.map(|(r, m)| (at[r], m)),
                };
                if let ConvAct::Table(t) = &c.act {
                    t.check()?;
                }
                let mut prev: Option<&ConvPlan> = None;
                for st in steps {
                    if st.prefetch {
                        cmds.push(prefetch_command(st, &io));
                    }
                    cmds.push(conv_command(st, &io, prev.map(|q| (q, at[y]))));
                    prev = Some(st);
                }
                let last = steps.last().unwrap();
                cmds.push(if c.int8_out { store_int8(last, layer, at[y]) } else { store_f32(last, layer, at[y]) });
                ci += 1;
            }
            Op::Pool(pl) => {
                let sx = &g.images[pl.x];
                let passes = pool_passes(sx, pl)?;
                let pp = &passes[0];
                if (img.c, img.h, img.w) != (sx.c, pp.ho, pp.wo) {
                    return Err(TargetError::Invalid(format!("pooling {pl:?} on {sx:?} -> {img:?}")));
                }
                let pad = if pl.kind == PoolKind::Max { -128 } else { sx.pad_code() };
                for (i, pp) in passes.iter().enumerate() {
                    let mut x = pool_command(pp, pl, layer, at[pl.x], pad);
                    if i > 0 {
                        pool_store_words(&mut x, &passes[i - 1], at[y]);
                    }
                    cmds.push(x);
                }
                cmds.push(pool_store(passes.last().unwrap(), layer, at[y]));
            }
            Op::Requant(r) => {
                let sx = &g.images[r.x];
                if (sx.h, sx.w) != (1, 1) || (img.c, img.h, img.w) != (sx.c, 1, 1) {
                    return unsupported("requantizing images of more than one pixel");
                }
                cmds.push(requant_command(sx.cp(), layer, at[r.x], r.scale, r.off));
                cmds.push(requant_store(sx.cp(), layer, at[y]));
            }
        }
        layer += 1;
        for x in op.inputs() {
            if last[x] == i && x != y {
                arena.release(at[x], g.images[x].units());
            }
        }
    }
    for (i, c) in cmds.iter_mut().enumerate() {
        c.set_halves(2, c.high(2), i as u32);
        c.seal();
    }
    let rmap = encode(&mut cmds, false);
    let n_cmds = cmds.len();
    let input_bytes = if g.rgb { 3 * x0.pixels() } else { 4 * x0.pixels() * x0.cp() };
    let _ = SRAM_BANKS;
    Ok(NpuGraph {
        memory: vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: wsec.len() },
            MemRegion { name: "INPUT", size: input_bytes },
            MemRegion { name: "OUTPUT", size: arena.top as usize * 64 },
            MemRegion { name: "TEMP", size: 0 },
        ],
        commands: n_cmds,
        layers: layer as usize,
        input: TensorLayout {
            shape_encoded: vec![1, x0.h, x0.w, x0.c],
            align_unit: 64,
            transpose: if g.rgb { None } else { Some("CHANNEL_FIRST_TO_LAST") },
            size: input_bytes,
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: if g.rgb { crate::PACKED_RGB } else { None },
        },
        output: TensorLayout {
            shape_encoded: vec![1, out.h, out.w, out_c],
            align_unit: if out_c <= LANES { 16 } else { 64 },
            transpose: Some("CHANNEL_LAST_TO_FIRST"),
            size: out_units as usize * 64,
            name_encoded: "%9",
            region: "OUTPUT",
            formatted: None,
        },
        rmap,
        weight: wsec,
        own_lowering: None,
    })
}

// ---------------------------------------------------------------------------------------------
// Host model

/// An INT8 image `[h][w][c]` (unpadded channels).
#[derive(Clone, Debug)]
pub struct Codes {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub v: Vec<i8>,
}

fn pwl(t: &Pwl, x: f32) -> f32 {
    let seg = t.breaks.iter().take_while(|&&b| b <= x).count();
    r15(r15(t15(t.slope[seg]) * x) + t15(t.icpt[seg]))
}

/// The device's arithmetic for one convolution: returns codes (INT8 result) or FP32 `[h][w][n]`.
pub fn conv_host(c: &Conv, x: &Codes, pad: i8, residual: Option<&Codes>) -> (Option<Codes>, Vec<f32>) {
    let ConvSpec { n, k, s, depthwise, .. } = c.spec;
    let pd = (k / 2) as isize;
    let ho = (x.h + 2 * pd as usize - k) / s + 1;
    let wo = (x.w + 2 * pd as usize - k) / s + 1;
    let kk = if depthwise { k * k } else { k * k * x.c };
    let mut f = vec![0f32; ho * wo * n];
    let mut codes = vec![0i8; ho * wo * n];
    for oy in 0..ho {
        for ox in 0..wo {
            for o in 0..n {
                let mut acc: i64 = 0;
                for ky in 0..k {
                    for kx in 0..k {
                        let iy = (oy * s) as isize + ky as isize - pd;
                        let ix = (ox * s) as isize + kx as isize - pd;
                        let inside = iy >= 0 && ix >= 0 && (iy as usize) < x.h && (ix as usize) < x.w;
                        let base = if inside { (iy as usize * x.w + ix as usize) * x.c } else { 0 };
                        if depthwise {
                            let v = if inside { x.v[base + o] } else { pad };
                            acc += c.q[o * kk + ky * k + kx] as i64 * v as i64;
                        } else {
                            let wrow = o * kk + (ky * k + kx) * x.c;
                            for ch in 0..x.c {
                                let v = if inside { x.v[base + ch] } else { pad };
                                acc += c.q[wrow + ch] as i64 * v as i64;
                            }
                        }
                    }
                }
                let mut y = r15(r15(t15(c.scale[o]) * r15(acc as f32)) + t15(c.bias[o]));
                if let (Some(r), Some((_, m))) = (residual, c.residual) {
                    let rv = r.v[(oy * wo + ox) * n + o] as f32;
                    y = r15(y + r15(t15(m) * rv));
                }
                y = match &c.act {
                    ConvAct::None => y,
                    ConvAct::Relu { floor } => y.max(*floor),
                    ConvAct::Relu6 { floor, ceil } => y.max(*floor).min(*ceil),
                    ConvAct::Table(t) => pwl(t, y),
                };
                let i = (oy * wo + ox) * n + o;
                f[i] = y;
                codes[i] = y.round_ties_even().clamp(-128.0, 127.0) as i8;
            }
        }
    }
    if !c.int8_out {
        return (None, f);
    }
    let out = Codes { h: ho, w: wo, c: n, v: codes };
    if c.gap {
        // the fused average of every pixel's code, as a pooling window over the whole image
        return (Some(average(&out)), f);
    }
    (Some(out), f)
}

/// The mean of every pixel's code per channel: the sum times the Q24 reciprocal of the pixel
/// count, rounded half away from zero (as average pooling).
fn average(x: &Codes) -> Codes {
    let px = x.h * x.w;
    let recip = ((1u64 << 24) as f64 / px as f64).round() / (1u64 << 24) as f64;
    let v = (0..x.c)
        .map(|ch| {
            let sum: i32 = (0..px).map(|p| x.v[p * x.c + ch] as i32).sum();
            (sum as f64 * recip).round().clamp(-128.0, 127.0) as i8
        })
        .collect();
    Codes { h: 1, w: 1, c: x.c, v }
}

/// The device's requantization of codes: `r15(r15(code x scale) + off)` rounded half to even.
pub fn requant_host(r: &Requant, x: &Codes) -> Codes {
    let v = x.v.iter().map(|&c| r15(r15(c as f32 * t15(r.scale)) + t15(r.off)).round_ties_even().clamp(-128.0, 127.0) as i8).collect();
    Codes { v, ..x.clone() }
}

pub fn pool_host(p: &Pool, x: &Codes, pad: i8) -> Codes {
    let ho = (x.h + 2 * p.p - p.k) / p.s + 1;
    let wo = (x.w + 2 * p.p - p.k) / p.s + 1;
    let recip = ((1u64 << 24) as f64 / (p.k * p.k) as f64).round() as f32 / (1u32 << 24) as f32;
    let mut v = vec![0i8; ho * wo * x.c];
    for oy in 0..ho {
        for ox in 0..wo {
            for ch in 0..x.c {
                let mut m = i32::MIN;
                let mut sum = 0i32;
                for ky in 0..p.k {
                    for kx in 0..p.k {
                        let iy = (oy * p.s + ky) as isize - p.p as isize;
                        let ix = (ox * p.s + kx) as isize - p.p as isize;
                        let inside = iy >= 0 && ix >= 0 && (iy as usize) < x.h && (ix as usize) < x.w;
                        let val = if inside { x.v[(iy as usize * x.w + ix as usize) * x.c + ch] as i32 } else { pad as i32 };
                        m = m.max(val);
                        sum += val;
                    }
                }
                v[(oy * wo + ox) * x.c + ch] = match p.kind {
                    PoolKind::Max => m as i8,
                    // sum times the Q24 reciprocal, rounded half away from zero (fit to silicon)
                    PoolKind::Avg => (sum as f64 * recip as f64).round().clamp(-128.0, 127.0) as i8,
                };
            }
        }
    }
    Codes { h: ho, w: wo, c: x.c, v }
}

/// Host model of the whole graph on one NCHW FP32 input; returns the NCHW FP32 output.
pub fn emulate(g: &CnnGraph, x: &[f32]) -> Result<Vec<f32>, TargetError> {
    g.check()?;
    let x0 = &g.images[0];
    if x.len() != x0.c * x0.pixels() {
        return Err(TargetError::Invalid(format!("input of {} values, expected {}", x.len(), x0.c * x0.pixels())));
    }
    let mut v = vec![0i8; x.len()];
    if g.rgb {
        // packed [H][W][3] bytes (given as floats), converted byte by byte
        for (c, &u) in v.iter_mut().zip(x) {
            *c = quantize_input(u, g.inv, g.off);
        }
    } else {
        for ch in 0..x0.c {
            for p in 0..x0.pixels() {
                v[p * x0.c + ch] = quantize_input(x[ch * x0.pixels() + p], g.inv, g.off);
            }
        }
    }
    let mut codes: Vec<Option<Codes>> = vec![None; g.images.len()];
    codes[0] = Some(Codes { h: x0.h, w: x0.w, c: x0.c, v });
    let mut out = Vec::new();
    for op in &g.ops {
        match op {
            Op::Conv(c) => {
                let xin = codes[c.x].as_ref().unwrap();
                let res = c.residual.map(|(r, _)| codes[r].as_ref().unwrap());
                let (q, f) = conv_host(c, xin, g.images[c.x].pad_code(), res);
                if c.int8_out {
                    codes[c.y] = q;
                } else {
                    out = f;
                }
            }
            Op::Pool(p) => {
                let xin = codes[p.x].as_ref().unwrap();
                let pad = if p.kind == PoolKind::Max { -128 } else { g.images[p.x].pad_code() };
                codes[p.y] = Some(pool_host(p, xin, pad));
            }
            Op::Requant(r) => {
                codes[r.y] = Some(requant_host(r, codes[r.x].as_ref().unwrap()));
            }
        }
    }
    // [h][w][n] -> NCHW
    let o = g.output();
    let mut y = vec![0f32; out.len()];
    for p in 0..o.pixels() {
        for ch in 0..o.c {
            y[ch * o.pixels() + p] = out[p * o.c + ch];
        }
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(h: usize, w: usize, c: usize, v: Vec<i8>) -> Codes {
        Codes { h, w, c, v }
    }

    /// The device rounds the average half away from zero (silicon, FORMAT.md section 4d).
    #[test]
    fn average_pool_rounds_half_away_from_zero() {
        let p = Pool { x: 0, y: 1, kind: PoolKind::Avg, k: 2, s: 2, p: 0 };
        let up = pool_host(&p, &codes(2, 2, 1, vec![1, 1, 0, 0]), 0);
        let down = pool_host(&p, &codes(2, 2, 1, vec![-1, -1, 0, 0]), 0);
        assert_eq!((up.v[0], down.v[0]), (1, -1));
        let m = Pool { kind: PoolKind::Max, k: 3, s: 1, p: 1, ..p };
        let r = pool_host(&m, &codes(2, 2, 1, vec![-5, 7, 3, -128]), -128);
        assert_eq!(r.v, vec![7, 7, 7, 7]);
    }

    /// A fused global average rounds the mean code half away from zero; the requantization
    /// after it rounds half to even and clamps.
    #[test]
    fn fused_average_and_requantization() {
        assert_eq!(average(&codes(2, 2, 2, vec![1, -1, 2, -2, 3, -3, 4, -4])).v, vec![3, -3]);
        let r = Requant { x: 0, y: 1, scale: 2.0, off: -10.0 };
        assert_eq!(requant_host(&r, &codes(1, 1, 3, vec![10, 100, -128])).v, vec![10, 127, -128]);
    }

    /// A 1x1 convolution with an INT8 result: scale, bias, ReLU floor and rounding as on the device.
    #[test]
    fn int8_convolution_clamps_in_the_code_domain() {
        let spec = ConvSpec { c: 16, n: 16, h: 2, w: 2, k: 1, s: 1, depthwise: false };
        let mut q = vec![0i8; 16 * 16];
        for o in 0..16 {
            q[o * 16 + o] = 2; // y[o] = 2 x[o]
        }
        let c = Conv {
            x: 0,
            y: 1,
            spec,
            q,
            scale: vec![0.5; 16],
            bias: vec![-10.0; 16],
            act: ConvAct::Relu { floor: -8.0 },
            residual: None,
            int8_out: true,
            gap: false,
        };
        let x = codes(2, 2, 16, (0..64).map(|i| (i % 16) as i8 - 4).collect());
        let (y, _) = conv_host(&c, &x, 0, None);
        let y = y.unwrap();
        for (i, &v) in y.v.iter().enumerate() {
            let xv = (i % 16) as f32 - 4.0;
            assert_eq!(v as f32, (xv - 10.0).max(-8.0), "output {i}");
        }
    }
}
