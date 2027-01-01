// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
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

pub(crate) mod attention;
pub use attention::{Attention, Head};

use crate::m1a::{BANK_UNITS, DMA, LANES, SRAM_BANKS, ceil_div, sram, units};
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

/// Round an exact value to 15 mantissa bits, ties to even. The device rounds the exact result of
/// each FP24 multiply and add once (silicon, FORMAT.md section 4d); rounding an f32 result again
/// would round twice and miss by one FP24 step where the f32 rounding lands on a tie.
pub fn r24(x: f64) -> f32 {
    let u = x.to_bits();
    let lsb = (u >> 37) & 1;
    f64::from_bits((u + (1u64 << 36) - 1 + lsb) & !((1u64 << 37) - 1)) as f32
}

/// FP24 has no denormals: a magnitude below 2^-126 reads as a zero of the same sign.
///
/// DX-M1 recordings show this for constants, stored values and intermediate results of the
/// accumulator, the elementwise operations and the activation table, and for the sign wherever it
/// reaches an output. A denormal table breakpoint is not covered by a recording.
pub fn flush24(x: f32) -> f32 {
    if x.is_subnormal() { 0.0f32.copysign(x) } else { x }
}

/// FP24 product of two FP24 values, rounded once.
///
/// A product that underflows is +0, whatever its sign; a product with a zero keeps its sign.
/// Recordings show both for products of two operands in SRAM, down to about 2^-136. Below that, and
/// elsewhere, where an addition follows and hides the sign, it is an assumption.
pub fn mul24(a: f32, b: f32) -> f32 {
    // FP64 holds the product exactly, FP32 may already have lost it
    let exact = f64::from(flush24(a)) * f64::from(flush24(b));
    let y = r24(exact);
    if exact != 0.0 && y.abs() < f32::MIN_POSITIVE { 0.0 } else { y }
}

/// FP24 sum of two FP24 values, rounded once. A sum that underflows is a zero of its sign: without
/// denormals both values are multiples of 2^-141, so FP32 still holds every sum other than zero.
pub fn add24(a: f32, b: f32) -> f32 {
    flush24(r24(f64::from(flush24(a)) + f64::from(flush24(b))))
}

/// The device's input conversion of one value (FORMAT.md section 2.1).
pub fn quantize_input(x: f32, inv: f32, off: f32) -> i8 {
    add24(mul24(t15(x), t15(inv)), t15(off)).round_ties_even().clamp(-128.0, 127.0) as i8
}

fn unsupported<T>(what: impl Into<String>) -> Result<T, TargetError> {
    Err(TargetError::Unsupported { target: "M1A", what: what.into() })
}

/// An image tensor of the graph. INT8 images carry their quantization: real = (code - zp) * scale.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Image {
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub scale: f32,
    pub zp: f32,
    /// Stored inside another image, this many 64-byte units from its start: a part of a
    /// concatenation (whole 64-channel blocks of the same size), or a tensor in a byte input.
    pub parent: Option<(usize, u32)>,
    /// An FP32 result `[h w][lanes]` (a graph output) instead of INT8 blocks.
    pub fp32: bool,
    /// Read-only INT8 data in 64-channel block order, copied from WEIGHT before use.
    pub constant: Option<Vec<i8>>,
}

impl Image {
    /// Stored channels (a multiple of 64).
    pub fn cp(&self) -> usize {
        ceil_div(self.c, LANES) * LANES
    }
    pub fn pixels(&self) -> usize {
        self.h * self.w
    }
    /// Size in 64-byte units: INT8 blocks, or FP32 rows of whole 64-channel groups.
    pub fn units(&self) -> u32 {
        if self.fp32 { (self.pixels() * self.cp() * 4 / 64) as u32 } else { (self.cp() / LANES * self.pixels()) as u32 }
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
    /// the residual adds after the activation (word 13 `0x4000`; else before it, `0x6000`) [R]
    pub post_add: bool,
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

/// Nearest-neighbour upsampling by two (ONNX Resize nearest, scale 2): a class `0x808` command
/// with a 2x2 window and stride 2 that requantizes with scale 1 [R].
#[derive(Clone, Debug)]
pub struct Resize {
    pub x: usize,
    pub y: usize,
}

#[derive(Clone, Debug)]
pub enum Op {
    Attention(Attention),
    Conv(Box<Conv>),
    Pool(Pool),
    Requant(Requant),
    Resize(Resize),
}

impl Op {
    pub fn output(&self) -> usize {
        match self {
            Op::Attention(a) => a.y,
            Op::Conv(c) => c.y,
            Op::Pool(p) => p.y,
            Op::Requant(r) => r.y,
            Op::Resize(r) => r.y,
        }
    }
    pub fn inputs(&self) -> Vec<usize> {
        match self {
            Op::Attention(a) => vec![a.q, a.k, a.v],
            Op::Conv(c) => std::iter::once(c.x).chain(c.residual.map(|r| r.0)).collect(),
            Op::Pool(p) => vec![p.x],
            Op::Requant(r) => vec![r.x],
            Op::Resize(r) => vec![r.x],
        }
    }
}

/// An RGB input whose first convolution reads patches the device forms [R]: the host pads each
/// image row to 64 bytes (`PRE_IM2COL`), a byte conversion writes the codes to the OUTPUT region,
/// and the formatter writes one pixel of `3 k^2` lanes (taps outer, colors inner, rounded up to
/// 64) per output pixel of that convolution. Image 0 of the graph is then this patch image and
/// the first convolution a 1x1 convolution over it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Im2col {
    /// the RGB image
    pub h: usize,
    pub w: usize,
    /// the first convolution's kernel, stride and padding (each side)
    pub k: usize,
    pub s: usize,
    pub pad: usize,
}

impl Im2col {
    pub fn ho(&self) -> usize {
        (self.h + 2 * self.pad - self.k) / self.s + 1
    }
    pub fn wo(&self) -> usize {
        (self.w + 2 * self.pad - self.k) / self.s + 1
    }
    /// Bytes of one host row (three bytes per pixel, padded to 64).
    pub fn pitch(&self) -> usize {
        (3 * self.w).next_multiple_of(LANES)
    }
    /// Lanes of one patch pixel.
    pub fn lanes(&self) -> usize {
        (3 * self.k * self.k).next_multiple_of(LANES)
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
    /// The input is a flat byte region (image 0: 64 channels, one row of `w` 64-byte units) that
    /// the device converts to codes `u - 128` in place; the tensors read from it are images
    /// stored inside image 0 (codes of another graph, passed through the host).
    pub bytes_in: bool,
    /// With `rgb`: the device forms the first convolution's patches (image 0 is the patch image).
    pub im2col: Option<Im2col>,
    /// Keep images in SRAM between the one-command convolutions that write and read them,
    /// instead of storing and loading them (DEEPX's compiler at its default level) [R].
    pub resident: bool,
    /// Images written at the start of the OUTPUT region in this order, read back as one FP32
    /// `[1, words]` output (INT8 images as their bytes); empty: the last convolution's FP32
    /// result as an NCHW output.
    pub outputs: Vec<usize>,
}

impl CnnGraph {
    pub fn output(&self) -> &Image {
        &self.images[self.ops.last().map_or(0, Op::output)]
    }
    /// The image that stores image i (itself unless it is part of another).
    pub fn root(&self, mut i: usize) -> usize {
        while let Some((p, _)) = self.images[i].parent {
            i = p;
        }
        i
    }
    /// Images stored directly inside image i.
    pub fn children(&self, i: usize) -> Vec<usize> {
        (0..self.images.len()).filter(|&j| self.images[j].parent.map(|p| p.0) == Some(i)).collect()
    }
    /// Units from the start of the root image to image i.
    fn offset(&self, mut i: usize) -> u32 {
        let mut o = 0;
        while let Some((p, u)) = self.images[i].parent {
            o += u;
            i = p;
        }
        o
    }
    /// Images whose codes come from the input (image 0, or the parts of a byte input that no
    /// operation writes).
    fn input_leaves(&self) -> Vec<usize> {
        if !self.bytes_in {
            return vec![0];
        }
        let written: Vec<usize> = self.ops.iter().map(Op::output).collect();
        (1..self.images.len()).filter(|&i| self.root(i) == 0 && self.children(i).is_empty() && !written.contains(&i)).collect()
    }
    fn check(&self) -> Result<(), TargetError> {
        if self.outputs.is_empty() {
            let Some(Op::Conv(last)) = self.ops.last() else {
                return unsupported("graphs that do not end with a convolution");
            };
            if last.int8_out || last.spec.n < LANES {
                return unsupported("a last convolution with an INT8 result or fewer than 64 outputs");
            }
        }
        for &o in &self.outputs {
            if self.images.get(o).is_none_or(|im| im.parent.is_some()) {
                return Err(TargetError::Invalid(format!("output image {o} is missing or part of another image")));
            }
        }
        for (i, im) in self.images.iter().enumerate() {
            if let Some(data) = &im.constant
                && (i == 0
                    || im.parent.is_some()
                    || im.fp32
                    || self.outputs.contains(&i)
                    || !self.children(i).is_empty()
                    || data.len() != im.units() as usize * 64)
            {
                return Err(TargetError::Invalid(format!("invalid constant image {i}")));
            }
            if let Some((p, u)) = im.parent {
                let pi = &self.images[p];
                let fits = if p == 0 && self.bytes_in {
                    u + im.units() <= pi.units()
                } else {
                    (pi.h, pi.w) == (im.h, im.w) && (u as usize).is_multiple_of(im.pixels().max(1)) && u + im.units() <= pi.units()
                };
                let mut depth = 0;
                let mut j = i;
                while let Some((q, _)) = self.images[j].parent {
                    j = q;
                    depth += 1;
                    if depth > self.images.len() {
                        return Err(TargetError::Invalid(format!("image {i} is stored inside itself")));
                    }
                }
                if !fits || im.fp32 || pi.fp32 {
                    return Err(TargetError::Invalid(format!("image {i} does not fit image {p} at {u}")));
                }
            }
        }
        // an image is written when every image stored inside it is
        let mut written: Vec<bool> = self.images.iter().map(|im| im.constant.is_some()).collect();
        for i in self.input_leaves() {
            written[i] = true;
        }
        let ready = |w: &Vec<bool>, x: usize| -> bool {
            let mut stack = vec![x];
            while let Some(i) = stack.pop() {
                let ch = self.children(i);
                if ch.is_empty() {
                    if !w[i] {
                        return false;
                    }
                } else {
                    stack.extend(ch);
                }
            }
            true
        };
        for (i, op) in self.ops.iter().enumerate() {
            for x in op.inputs() {
                if x >= written.len() || !ready(&written, x) {
                    return Err(TargetError::Invalid(format!("op {i} reads image {x} before it is written")));
                }
            }
            let y = op.output();
            if y >= written.len() || written[y] || !self.children(y).is_empty() {
                return Err(TargetError::Invalid(format!("op {i} writes image {y} twice, out of range or as a whole")));
            }
            written[y] = true;
            if let Op::Conv(c) = op {
                let out = if self.outputs.is_empty() { i + 1 == self.ops.len() } else { self.outputs.contains(&y) };
                if !c.int8_out && !out {
                    return unsupported("FP32 results that are not graph outputs");
                }
                if c.int8_out == self.images[y].fp32 && !(self.outputs.is_empty() && !c.int8_out) {
                    return Err(TargetError::Invalid(format!("image {y}: FP32 flag and the convolution's result differ")));
                }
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
        let top = p.p.saturating_sub(a * p.s) as u32;
        let bottom = (b - 1) * p.s + p.k > pp.h + p.p;
        let right = (pp.wo - 1) * p.s + p.k > pp.w + p.p;
        x.set(
            100 + o,
            if p.p > 0 || right || bottom || p.kind == PoolKind::Max {
                ((pad_code as u8 as u32) << 24) | if right { pd << 18 } else { 0 } | (pd << 12) | top | if bottom { pd << 6 } else { 0 }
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

/// Plan of a nearest x2 upsampling: each PE upsamples half of the input rows in one command.
pub fn resize_plan(x: &Image) -> Result<PoolPlan, TargetError> {
    let (h, w, cp) = (x.h, x.w, x.cp());
    if h < 2 || !h.is_multiple_of(2) {
        return unsupported("upsampling an odd number of rows");
    }
    let half = h / 2;
    let ib = crate::m1a::banks(half * w * cp) as u32;
    let ob = crate::m1a::banks(4 * half * w * cp) as u32;
    if 2 * (ib + ob) > SRAM_BANKS as u32 {
        return unsupported("upsampling an image too large for one command");
    }
    Ok(PoolPlan {
        cp,
        h,
        w,
        ho: 2 * h,
        wo: 2 * w,
        out_rows: [(0, h), (h, 2 * h)],
        in_rows: [(0, half), (half, h)],
        banks: [0, ib, ib + ob, 2 * ib + ob],
    })
}

/// Passes of a nearest x2 upsampling: one command when each PE's input and output fit four banks,
/// else the fewest passes over each PE's half of the input rows whose two bank sets (input, then
/// output, of each PE) fit SRAM, the first passes one row longer; each pass stores the previous
/// one's rows, as a pooling's passes do [R].
pub fn resize_passes(x: &Image) -> Result<Vec<PoolPlan>, TargetError> {
    let one = resize_plan(x)?;
    let banks = crate::m1a::banks;
    let (w, cp) = (x.w, x.cp());
    let need = |rows: usize| (banks(rows * w * cp), banks(4 * rows * w * cp));
    let half = x.h / 2;
    let (ib, ob) = need(half);
    if ib + ob <= 4 {
        return Ok(vec![one]);
    }
    for np in 2..=half {
        let runs = split_rows(half, half.div_ceil(np));
        let (ib, ob) = need(runs[0]);
        let set = 2 * (ib + ob);
        if 2 * set > SRAM_BANKS || ib + ob > 4 {
            continue;
        }
        let mut a = 0;
        let mut out = Vec::new();
        for (i, &r) in runs.iter().enumerate() {
            let mut q = one.clone();
            q.in_rows = [(a, a + r), (half + a, half + a + r)];
            q.out_rows = q.in_rows.map(|(lo, hi)| (2 * lo, 2 * hi));
            let b0 = ((i % 2) * set) as u32;
            let (ib, ob) = (ib as u32, ob as u32);
            q.banks = [b0, b0 + ib, b0 + ib + ob, b0 + 2 * ib + ob];
            out.push(q);
            a += r;
        }
        return Ok(out);
    }
    unsupported("upsampling an image too large for passes")
}

/// One nearest x2 upsampling command: class `0x808`, word 1 `0x2040_2080`, word 13 `0x188` with
/// scale 1 (words 17 and 21) and offset 0 (16 and 18), a 2x2 window of stride 2 over the output
/// rows (words 95-99), and the input rows of each PE as a pooling's [R].
pub fn resize_command(rp: &PoolPlan, layer: u32, in_at: u32) -> Command {
    let mut x = Command::default();
    let cp = rp.cp as u32;
    let blocks = cp / LANES as u32;
    x.set(0, CLS_CONV_INT8);
    x.set(1, 0x2040_2080);
    x.set_halves(2, layer, 0);
    x.set(13, 0x188);
    x.set(14, 0x7F);
    x.set(15, 0xFFFF_FF80);
    x.set_f32(17, 1.0);
    x.set_f32(21, 1.0);
    let [i0, o0, i1, o1] = rp.banks;
    x.set(120, 0x3F00_3F00 | (o0 << 16) | i0);
    x.set(205, 0x3F00_3F00 | (o1 << 16) | i1);
    x.set(125, 1);
    x.set(210, 1);
    for pe in 0..2 {
        let o = 85 * pe;
        let (a, b) = rp.out_rows[pe];
        let (ra, rb) = rp.in_rows[pe];
        let rows = (b - a) as u32;
        let px = rows * rp.wo as u32;
        let inpx = ((rb - ra) * rp.w) as u32;
        x.set(83 + o, px * 64);
        x.set(92 + o, 0x8001_0001);
        x.set(94 + o, (cp << 16) | cp);
        x.set(95 + o, (rows << 16) | rp.wo as u32);
        x.set(96 + o, px);
        x.set(97 + o, (cp << 16) | rows);
        x.set(98 + o, ((rp.wo as u32) << 16) | cp);
        x.set(99 + o, (cp << 16) | (2 << 11) | (2 << 6));
        x.set(101 + o, 0x42);
        x.set(102 + o, 0x41_0000);
        x.set(113 + o, 0x2000_0000);
        x.set(116 + o, px * blocks);
        x.set(118 + o, 0x1E00);
        x.set(119 + o, (1u32 << 30) / rp.wo as u32 + 1);
        x.set(134 + o, 0xC000_0000 | (blocks << 16) | inpx);
        x.set(135 + o, if blocks > 1 { (rp.h * rp.w) as u32 } else { inpx });
        x.set(136 + o, in_at + (ra * rp.w) as u32);
        x.set(137 + o, inpx);
        x.set(138 + o, sram(if pe == 0 { i0 } else { i1 }));
    }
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

/// Conversion of packed bytes (rows of `w` three-byte pixels) to INT8 codes `u x inv + off` in
/// row groups (class `0x808`, word 13 `0x88`, one PE, layer 0), stored at `dst` [R] [S].
fn byte_convert(cmds: &mut Vec<Command>, h: usize, w: usize, dst: u32, inv: f32, off: f32) -> Result<(), TargetError> {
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
            (141, dst + (3 * a * w / LANES) as u32),
            (142, u),
            (143, sram(inb)),
            (205, 0x3F3F_3F3F),
        ] {
            st.set(i, v);
        }
        cmds.push(st);
        a += r;
    }
    Ok(())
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
    byte_convert(cmds, h, w, packed_at, inv, off)?;
    let bank = crate::m1a::BANK_BYTES;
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

/// Split `total` rows into the fewest runs of at most `max`, the first runs one row longer.
fn split_rows(total: usize, max: usize) -> Vec<usize> {
    let n = total.div_ceil(max.max(1));
    (0..n).map(|i| total / n + usize::from(i < total % n)).collect()
}

/// Rewrite an RGB graph whose first convolution qualifies to read the patches of [`Im2col`]:
/// a dense 3x3 or 7x7 convolution of the input alone, stride 1 or 2, on an image at least 96
/// pixels wide with an even number of rows and output rows. DEEPX's compiler forms the patches
/// on the device for such stems and keeps the 64-byte formatter for narrower images and 5x5
/// kernels [R].
pub fn im2col_stem(g: &mut CnnGraph) -> bool {
    if !g.rgb || g.bytes_in || g.im2col.is_some() {
        return false;
    }
    let x0 = g.images[0].clone();
    let Some(Op::Conv(c)) = g.ops.first() else { return false };
    let sp = c.spec;
    if c.x != 0 || sp.depthwise || sp.c != 3 || !matches!(sp.k, 3 | 7) || !matches!(sp.s, 1 | 2) || c.residual.is_some() || c.gap {
        return false;
    }
    if x0.w < 96 || !x0.w.is_multiple_of(4) || !x0.h.is_multiple_of(2) || g.ops.iter().skip(1).any(|o| o.inputs().contains(&0)) {
        return false;
    }
    let ic = Im2col { h: x0.h, w: x0.w, k: sp.k, s: sp.s, pad: sp.k / 2 };
    if !ic.ho().is_multiple_of(2) || ic.pitch() / LANES >= 512 || formatter_rows(&ic).is_err() {
        return false;
    }
    let k2 = 3 * sp.k * sp.k;
    g.images[0] = Image { c: k2, h: ic.ho(), w: ic.wo(), ..x0 };
    if let Some(Op::Conv(c)) = g.ops.first_mut() {
        c.spec = ConvSpec { c: k2, h: ic.ho(), w: ic.wo(), k: 1, s: 1, ..sp };
    }
    g.im2col = Some(ic);
    true
}

/// Output rows of each formatter command (per PE): each PE forms half of the rows, in the fewest
/// commands whose patches fit three banks [R].
fn formatter_rows(ic: &Im2col) -> Result<Vec<usize>, TargetError> {
    let bank = crate::m1a::BANK_BYTES;
    let mut max = 3 * bank / (ic.wo() * ic.lanes());
    while max > 0 && ((max - 1) * ic.s + ic.k) * ic.pitch() > bank {
        max -= 1;
    }
    if max == 0 {
        return unsupported("an RGB image whose patch rows do not fit the formatter's banks");
    }
    Ok(split_rows(ic.ho() / 2, max))
}

/// Constants of the uint8 conversion (word 13 `0x188`) for codes `u x inv + off`: the device
/// computes `u x word 17 + word 16` on the raw byte, as the `0x88` conversion with words 17 and
/// 18 (a multiplier of 255 saturated every code on a DX-M1); DEEPX's compiler repeats the pair
/// in words 21 and 18 [R] [S].
fn u8_conversion(inv: f32, off: f32) -> (f32, f32) {
    (inv, off)
}

/// SRAM banks of a streamed stem: the formatter's input and patch banks of each PE (PE0 input,
/// PE0 patches, PE1 input, PE1 patches) and the stem convolution's two output sets; with `conv`
/// the converted rows stay in the input banks (each PE's rows and own rows).
#[derive(Clone, Copy, Debug)]
struct StemStream {
    fmt: [u32; 4],
    out: [[u32; 2]; 2],
    conv: Option<(PeRows, PeRows)>,
}

/// Rows [start, end) of each PE.
type PeRows = [(usize, usize); 2];

/// The converted RGB rows each PE's formatter commands read when they stay in SRAM, one bank per
/// PE, as DEEPX's compiler keeps them at its default level [R]: each PE converts its half of the
/// rows into its bank, below the rows its formatter reads from the other half (copied from the
/// other PE's bank); returns each PE's rows and own rows.
fn converted_parts(ic: &Im2col) -> Option<(PeRows, PeRows)> {
    let half_out = ic.ho() / 2;
    let hi0 = ((half_out - 1) * ic.s + ic.k).saturating_sub(ic.pad).min(ic.h);
    let lo1 = (half_out * ic.s).saturating_sub(ic.pad);
    let (rows, own) = ([(0, hi0), (lo1, ic.h)], [(0, ic.h / 2), (ic.h / 2, ic.h)]);
    let fits = rows.iter().all(|r| (r.1 - r.0) * ic.pitch() <= crate::m1a::BANK_BYTES);
    (fits && hi0 >= ic.h / 2 && lo1 <= ic.h / 2).then_some((rows, own))
}

/// Banks per PE of a streamed stem's formatter input and patches.
fn stem_fmt_banks(ic: &Im2col) -> Option<(usize, usize)> {
    let runs = formatter_rows(ic).ok()?;
    let fi = if converted_parts(ic).is_some() { 1 } else { crate::m1a::banks(((runs[0] - 1) * ic.s + ic.k) * ic.pitch()) };
    Some((fi, crate::m1a::banks(runs[0] * ic.wo() * ic.lanes())))
}

/// Whether the stem streams (resident images on, the stem's passes the formatter's commands, its
/// result not resident itself) and its banks: weights from bank 0, then each PE's formatter
/// banks, then the convolution's two output sets.
fn stem_stream(
    g: &CnnGraph,
    ic: &Im2col,
    plans: &[Option<Vec<ConvPlan>>],
    op_banks: &[Option<OpBanks>],
    resident: &[Option<Resident>],
) -> Option<StemStream> {
    if !g.resident {
        return None;
    }
    let (Some(Op::Conv(c)), Some(Some(steps))) = (g.ops.first(), plans.first()) else { return None };
    if c.x != 0 || c.residual.is_some() || c.gap {
        return None;
    }
    if !stem_passes_match(g, ic, plans) {
        return None;
    }
    let banks = crate::m1a::banks;
    let p = &steps[0];
    let wb = p.w_banks(p.n16()) as u32;
    let (fi, fo) = stem_fmt_banks(ic)?;
    let (fi, fo) = (fi as u32, fo as u32);
    let ob = banks(p.pixels(0) * p.pe_lanes(0) * if c.int8_out { 1 } else { 4 }) as u32;
    let base = wb + 2 * (fi + fo);
    // a resident result takes its own banks (from the top); else two output sets follow
    let top = match (op_banks.first().copied().flatten(), resident.get(c.y).and_then(Option::as_ref)) {
        (Some(_), Some(r)) => r.bank.iter().copied().min().unwrap_or(0) as u32,
        (None, None) => SRAM_BANKS as u32 - 4 * ob,
        _ => return None,
    };
    if base > top {
        return None;
    }
    // the conversion loads each PE's own rows into its patch banks
    let conv = converted_parts(ic).filter(|(_, own)| own.iter().all(|r| banks((r.1 - r.0) * ic.pitch()) as u32 <= fo));
    Some(StemStream { fmt: [wb, wb + fi, wb + fi + fo, wb + 2 * fi + fo], out: [[base, base + ob], [base + 2 * ob, base + 3 * ob]], conv })
}

/// The stem convolution runs in passes of the formatter's rows (both PEs, one formatter command
/// per pass).
fn stem_passes_match(g: &CnnGraph, ic: &Im2col, plans: &[Option<Vec<ConvPlan>>]) -> bool {
    let (Some(Op::Conv(c)), Some(Some(steps)), Ok(runs)) = (g.ops.first(), plans.first(), formatter_rows(ic)) else { return false };
    if c.x != 0 || c.residual.is_some() || c.gap || steps.len() != runs.len() {
        return false;
    }
    let half = ic.ho() / 2;
    let mut a = 0;
    for (st, &r) in steps.iter().zip(&runs) {
        if st.out_rows != [(a, a + r), (half + a, half + a + r)] || st.single() || st.chan_split || st.prefetch || st.own_weights {
            return false;
        }
        a += r;
    }
    true
}

/// The host-padded RGB bytes converted to codes in the OUTPUT region at `dst` (rows of
/// `pitch` bytes): class `0x808`, word 13 `0x188`, each PE converting half of the rows in
/// double-buffered passes of at most two banks [R].
fn byte_convert_rows(cmds: &mut Vec<Command>, ic: &Im2col, dst: u32, inv: f32, off: f32) {
    let bank = crate::m1a::BANK_BYTES;
    let (h, w, pu) = (ic.h, ic.w, (ic.pitch() / LANES) as u32);
    let half = h / 2;
    let runs = split_rows(half, 2 * bank / ic.pitch());
    let b = crate::m1a::banks(runs[0] * ic.pitch()) as u32;
    // set j, PE p: input at 2 b (2 j + p), output b banks above it
    let bank_of = |j: usize, p: usize| 2 * b * (2 * j as u32 + p as u32);
    let mut a = 0;
    let mut prev: Option<(usize, usize)> = None;
    for (i, &r) in runs.iter().enumerate() {
        let (px, u) = ((r * w) as u32, r as u32 * pu);
        let mut x = Command::default();
        x.set(0, CLS_CONV_INT8);
        x.set(1, 0x0040_2000);
        x.set(13, 0x188);
        x.set(14, 0x7F);
        x.set(15, 0xFFFF_FF80);
        x.set_f32(16, off);
        x.set_f32(17, inv);
        x.set_f32(18, off);
        x.set_f32(21, inv);
        for pe in 0..2 {
            let o = 85 * pe;
            let row0 = pe * half + a;
            let ib = bank_of(i % 2, pe);
            for (k, v) in [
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
                (125, 1),
                (134, 0x4001_0000 | u),
                (135, u),
                (136, row0 as u32 * pu),
                (137, u),
                (138, sram(ib)),
            ] {
                x.set(k + o, v);
            }
            x.set(120 + o, 0x3F00_3F00 | ((ib + b) << 16) | ib);
            if let Some((pa, pr)) = prev {
                converted_rows_store(&mut x, o, pr as u32 * pu, dst + (pe * half + pa) as u32 * pu, bank_of((i + 1) % 2, pe) + b);
            }
        }
        cmds.push(x);
        prev = Some((a, r));
        a += r;
    }
    let mut st = Command::default();
    st.set(0, crate::m1a::CLS_STORE_INPUT);
    let (pa, pr) = prev.unwrap();
    for pe in 0..2 {
        let o = 85 * pe;
        st.set(94 + o, 0x40_0000);
        st.set(120 + o, 0x3F3F_3F3F);
        st.set(125 + o, 2);
        converted_rows_store(&mut st, o, pr as u32 * pu, dst + (pe * half + pa) as u32 * pu, bank_of((runs.len() - 1) % 2, pe) + b);
    }
    cmds.push(st);
}

/// The conversion of a streamed stem whose converted rows stay in SRAM: one command, each PE
/// converting its own rows (loaded into its patch banks) into its formatter input bank below the
/// rows it takes from the other PE [R].
fn byte_convert_resident(cmds: &mut Vec<Command>, ic: &Im2col, inv: f32, off: f32, sb: &StemStream) {
    let Some((rows, own)) = sb.conv else { return };
    let (w, pu) = (ic.w, (ic.pitch() / LANES) as u32);
    let mut x = Command::default();
    x.set(0, CLS_CONV_INT8);
    x.set(1, 0x0040_2000);
    x.set(13, 0x188);
    x.set(14, 0x7F);
    x.set(15, 0xFFFF_FF80);
    x.set_f32(16, off);
    x.set_f32(17, inv);
    x.set_f32(18, off);
    x.set_f32(21, inv);
    for pe in 0..2 {
        let o = 85 * pe;
        let r = own[pe].1 - own[pe].0;
        let (px, u) = ((r * w) as u32, r as u32 * pu);
        let (ib, ob) = (sb.fmt[2 * pe + 1], sb.fmt[2 * pe]);
        for (k, v) in [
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
            (125, 5),
            (134, 0x4001_0000 | u),
            (135, u),
            (136, own[pe].0 as u32 * pu),
            (137, u),
            (138, sram(ib)),
        ] {
            x.set(k + o, v);
        }
        x.set(120 + o, 0x3F00_3F00 | (ob << 16) | ib);
        let at = (own[pe].0 - rows[pe].0) as u32 * pu;
        if at > 0 {
            x.set(104 + o, at);
        }
    }
    cmds.push(x);
}

fn converted_rows_store(x: &mut Command, o: usize, u: u32, at: u32, bank: u32) {
    x.set(139 + o, 0x4001_0000 | u);
    x.set(140 + o, u);
    x.set(141 + o, at);
    x.set(142 + o, u);
    x.set(143 + o, sram(bank));
}

/// The formatter that writes the patch image at `img_at` from the converted rows at `src`
/// (class `0x8`, then `0x808` with the store of the previous command, layer 1): each PE forms half
/// of the output rows, double-buffered, the patch pixels `lanes` bytes wide in blocks of 64 [R].
fn im2col_format(cmds: &mut Vec<Command>, ic: &Im2col, src: u32, img_at: u32, pad_code: i8) -> Result<(), TargetError> {
    im2col_commands(cmds, ic, src, img_at, pad_code, None, None)
}

/// The formatter's commands; with `stream` (each PE's input and patch banks) every command
/// leaves its patches in SRAM for the stem convolution that follows it (class `0x8`, no store,
/// word 125 bit 2), as DEEPX's compiler does at its default level [R]. With `rows_in` (the rows of
/// each PE's input bank) the converted rows are already there: no load, the first row at an offset
/// (words 103, 188) [R].
fn im2col_commands(
    cmds: &mut Vec<Command>,
    ic: &Im2col,
    src: u32,
    img_at: u32,
    pad_code: i8,
    stream: Option<[u32; 4]>,
    rows_in: Option<[(usize, usize); 2]>,
) -> Result<(), TargetError> {
    let pu = ic.pitch() / LANES;
    if ic.w == 0 || !(3 * ic.w).is_multiple_of(4) || pu >= 512 {
        return unsupported(format!("im2col RGB width {} (row pitch {pu} units)", ic.w));
    }
    let runs = formatter_rows(ic)?;
    let (ho, wo, k, s, pad) = (ic.ho(), ic.wo(), ic.k, ic.s, ic.pad);
    let (pu, lanes) = (pu as u32, ic.lanes() as u32);
    let segs = lanes / LANES as u32;
    let half = ho / 2;
    let in_rows = |a: usize, b: usize| {
        let lo = (a * s) as isize - pad as isize;
        let hi = ((b - 1) * s + k) as isize - pad as isize - 1;
        let (c0, c1) = (lo.max(0) as usize, (hi.min(ic.h as isize - 1)) as usize);
        (c0, c1 + 1 - c0, (-lo).max(0) as u32, (hi - (ic.h as isize - 1)).max(0) as u32)
    };
    let ib = crate::m1a::banks(((runs[0] - 1) * s + k) * ic.pitch()) as u32;
    let ob = crate::m1a::banks(runs[0] * wo * lanes as usize) as u32;
    let bank_of = |j: usize, p: usize| (ib + ob) * (2 * j as u32 + p as u32);
    let right = (((wo - 1) * s + k) as isize - pad as isize - ic.w as isize).max(0) as u32;
    // the row pitch in units, and a quarter of the bytes of a row's last unit [R]
    let last = ((3 * ic.w - 1) % LANES + 1) as u32 / 4;
    let w77 = ((0x8000 | (pu << 6) | last) << 16) | (pu << 5);
    let store = |x: &mut Command, o: usize, a: usize, r: usize, bank: u32| {
        let px = (r * wo) as u32;
        x.set(139 + o, ((0x4000 | segs) << 16) | px);
        x.set(140 + o, if segs > 1 { (ho * wo) as u32 } else { px });
        x.set(141 + o, img_at + (a * wo) as u32);
        x.set(142 + o, px);
        x.set(143 + o, sram(bank));
    };
    let mut a = 0;
    let mut prev: Option<(usize, usize)> = None;
    for (i, &r) in runs.iter().enumerate() {
        let px = (r * wo) as u32;
        let mut x = Command::default();
        let stores = prev.is_some() && stream.is_none();
        x.set(0, if stores { CLS_CONV_INT8 } else { 0x8 });
        x.set(1, 0x2000_0000);
        x.set_halves(2, 1, 0);
        for pe in 0..2 {
            let o = 85 * pe;
            let oa = pe * half + a;
            let (r0, nr, top, bottom) = in_rows(oa, oa + r);
            let u = nr as u32 * pu;
            let bi = stream.map_or(bank_of(i % 2, pe), |b| b[2 * pe]);
            for (j, v) in [
                (77, w77),
                (79, (px << 16) | (2 * px)),
                (80, ((wo as u32) << 16) | r as u32),
                (92, 0x8001_0007),
                (94, (if stores { lanes } else { 3 * (k * k) as u32 } << 16) | lanes),
                (95, ((r as u32) << 16) | wo as u32),
                (96, px),
                (97, (3 << 16) | nr as u32),
                (98, (ic.w as u32) << 16),
                (99, (3 << 16) | ((k as u32) << 11) | ((k as u32) << 6)),
                (100, ((pad_code as u8 as u32) << 24) | (right << 18) | ((pad as u32) << 12) | (bottom << 6) | top),
                (101, ((2 * s as u32) << 4) | s as u32),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, px * segs),
                (125, 1),
                (134, 0xC001_0000 | u),
                (135, u),
                (136, src + r0 as u32 * pu),
                (137, u),
                (138, sram(bi)),
            ] {
                x.set(j + o, v);
            }
            let bo = stream.map_or(bi + ib, |b| b[2 * pe + 1]);
            x.set(120 + o, 0x3F00_3F00 | (bo << 16) | bi);
            if let Some(rin) = rows_in {
                for j in 134..139 {
                    x.set(j + o, 0);
                }
                let at = (r0 - rin[pe].0) as u32 * pu;
                if at > 0 {
                    x.set(103 + o, at);
                }
            }
            if let Some((pa, pr)) = prev.filter(|_| stores) {
                store(&mut x, o, pe * half + pa, pr, bank_of((i + 1) % 2, pe) + ib);
            }
            if stream.is_some() {
                // patches of several 64-lane blocks give their width in word 98 here [R]
                if segs > 1 {
                    x.set(98 + o, ((ic.w as u32) << 16) | lanes);
                }
                x.set(125 + o, 5);
            }
        }
        cmds.push(x);
        prev = Some((a, r));
        a += r;
    }
    if stream.is_some() {
        return Ok(());
    }
    let (pa, pr) = prev.unwrap();
    let mut st = Command::default();
    st.set(0, crate::m1a::CLS_STORE_INPUT);
    st.set_halves(2, 1, 0);
    for pe in 0..2 {
        let o = 85 * pe;
        st.set(94 + o, lanes << 16);
        st.set(120 + o, 0x3F3F_3F3F);
        st.set(125 + o, 2);
        store(&mut st, o, pe * half + pa, pr, bank_of((runs.len() - 1) % 2, pe) + ib);
    }
    cmds.push(st);
    Ok(())
}

/// The patches of the first convolution from the codes of an `[h][w][3]` image: lane
/// `(ky k + kx) 3 + color` of each output pixel, `pad` outside the image.
pub fn im2col_host(ic: &Im2col, x: &[i8], pad: i8) -> Codes {
    let (ho, wo, k) = (ic.ho(), ic.wo(), ic.k);
    let c = 3 * k * k;
    let mut v = vec![pad; ho * wo * c];
    for oy in 0..ho {
        for ox in 0..wo {
            for ky in 0..k {
                for kx in 0..k {
                    let iy = (oy * ic.s + ky) as isize - ic.pad as isize;
                    let ix = (ox * ic.s + kx) as isize - ic.pad as isize;
                    if iy < 0 || ix < 0 || iy as usize >= ic.h || ix as usize >= ic.w {
                        continue;
                    }
                    let src = (iy as usize * ic.w + ix as usize) * 3;
                    let dst = (oy * wo + ox) * c + (ky * k + kx) * 3;
                    v[dst..dst + 3].copy_from_slice(&x[src..src + 3]);
                }
            }
        }
    }
    Codes { h: ho, w: wo, c, v }
}

/// An image kept in SRAM between the convolutions that write and read it [R]: each PE's part in
/// its own banks as `[blocks][rows][w][64]`, the rows a 3x3 reader of the other PE's rows needs
/// copied around them (class 0 SRAM-to-SRAM copies) before that reader runs.
#[derive(Clone, Debug)]
struct Resident {
    /// rows of each PE's part (its own rows and the copied ones)
    rows: [(usize, usize); 2],
    /// rows each PE writes
    own: [(usize, usize); 2],
    bank: [usize; 2],
    nb: [usize; 2],
}

impl Resident {
    fn stride(&self, pe: usize, w: usize) -> usize {
        (self.rows[pe].1 - self.rows[pe].0) * w
    }
}

/// SRAM banks of one convolution that reads or writes a resident image, or runs while one is
/// live: the weights from bank 0, then the input, output and residual of each PE.
#[derive(Clone, Copy, Debug)]
struct OpBanks {
    input: [usize; 2],
    output: [usize; 2],
    residual: [usize; 2],
    /// a fused pair's buffer of intermediate rows
    buf: [usize; 2],
}

/// A one-command convolution whose PEs split the output rows evenly (the form an SRAM-resident
/// image is written and read by).
fn resident_form(p: &ConvPlan) -> bool {
    p.fetch
        && p.load
        && !p.chan_split
        && !p.own_weights
        && !p.gap
        && !p.single()
        && p.out_rows[0].0 == 0
        && p.out_rows[0].1 == p.out_rows[1].0
        && p.out_rows[1].1 == p.ho
}

/// The free run of `n` banks nearest the top (or the bottom, from `floor`) of SRAM.
fn free_run(used: &[bool; SRAM_BANKS], n: usize, top: bool, floor: usize) -> Option<usize> {
    if n == 0 {
        return Some(floor);
    }
    let fits = |a: usize| a + n <= SRAM_BANKS && (a..a + n).all(|b| !used[b]);
    if top { (floor..=SRAM_BANKS.saturating_sub(n)).rev().find(|&a| fits(a)) } else { (floor..SRAM_BANKS).find(|&a| fits(a)) }
}

/// Rows and SRAM needs of one operation that can read or write resident images: a one-command
/// convolution, or a pooling in one command (both PEs, half of the rows each).
#[derive(Clone, Debug)]
struct Rw {
    out_rows: [(usize, usize); 2],
    in_rows: [(usize, usize); 2],
    /// weight banks (from bank 0)
    wb: usize,
    in_bytes: [usize; 2],
    out_bytes: [usize; 2],
    res_bytes: [usize; 2],
    /// a fused pair's buffer of intermediate rows
    buf_bytes: [usize; 2],
}

impl Rw {
    fn conv(p: &ConvPlan, int8_out: bool) -> Rw {
        let f = |pe: usize| p.pixels(pe) * p.pe_lanes(pe);
        Rw {
            out_rows: p.out_rows,
            in_rows: p.in_rows,
            wb: p.w_banks(p.n16()),
            in_bytes: [0, 1].map(|pe| p.in_pixels(pe) * p.cp),
            out_bytes: [0, 1].map(|pe| f(pe) * if int8_out { 1 } else { 4 }),
            res_bytes: [0, 1].map(f),
            buf_bytes: [0; 2],
        }
    }
    fn pool(pp: &PoolPlan) -> Rw {
        Rw {
            out_rows: pp.out_rows,
            in_rows: pp.in_rows,
            wb: 0,
            in_bytes: [0, 1].map(|pe| (pp.in_rows[pe].1 - pp.in_rows[pe].0) * pp.w * pp.cp),
            out_bytes: [0, 1].map(|pe| (pp.out_rows[pe].1 - pp.out_rows[pe].0) * pp.wo * pp.cp),
            res_bytes: [0; 2],
            buf_bytes: [0; 2],
        }
    }
}

/// Largest SRAM buffer, in banks per PE, that a fused pair's passes hand their intermediate rows
/// through.
const FUSED_BUF_BANKS: usize = 2;

/// One pass of a fused pair: the second layer's output rows and the rows of the intermediate
/// image the first layer computes for them, per PE.
#[derive(Clone, Debug)]
struct FusedPass {
    out: [(usize, usize); 2],
    mid: [(usize, usize); 2],
}

/// A 1x1 convolution (A) whose result only the next layer, a 3x3 convolution (B), reads, run
/// together in passes over B's output rows: each pass of A writes the rows of its result that the
/// same pass of B reads into an SRAM buffer, so the intermediate image never goes to DRAM (DEEPX's
/// compiler streams its 3-channel stem the same way) [R].
#[derive(Clone, Debug)]
struct Fused {
    a: ConvPlan,
    b: ConvPlan,
    passes: Vec<FusedPass>,
    /// A's input, the intermediate image and B's output
    x: usize,
    mid: usize,
    out: usize,
}

impl Fused {
    fn rw(&self, g: &CnnGraph) -> Rw {
        let x = &g.images[self.x];
        let mid = &g.images[self.mid];
        let span = |pe: usize| {
            let lo = self.passes.iter().map(|p| p.mid[pe].0).min().unwrap_or(0);
            let hi = self.passes.iter().map(|p| p.mid[pe].1).max().unwrap_or(0);
            (lo, hi)
        };
        let rows = |r: (usize, usize)| r.1 - r.0;
        let most = |f: &dyn Fn(&FusedPass) -> usize| self.passes.iter().map(f).max().unwrap_or(0);
        Rw {
            out_rows: [(0, self.b.ho / 2), (self.b.ho / 2, self.b.ho)],
            in_rows: [span(0), span(1)],
            wb: self.a.w_banks(self.a.n16()) + self.b.w_banks(self.b.n16()),
            in_bytes: [0, 1].map(|pe| most(&|p| rows(p.mid[pe])) * x.w * x.cp()),
            out_bytes: [0, 1].map(|pe| most(&|p| rows(p.out[pe])) * self.b.wo * self.b.cp_out()),
            res_bytes: [0; 2],
            buf_bytes: [0, 1].map(|pe| most(&|p| rows(p.mid[pe])) * mid.w * mid.cp()),
        }
    }
}

/// The fused pair that starts at operation `i`, when its intermediate image is not resident.
fn fused_pair(g: &CnnGraph, i: usize, resident: &[Option<Resident>], outputs: &[usize]) -> Option<Fused> {
    let (Some(Op::Conv(a)), Some(Op::Conv(b))) = (g.ops.get(i), g.ops.get(i + 1)) else { return None };
    if i == 0 && g.im2col.is_some() {
        // the patch stem streams from the formatter instead
        return None;
    }
    let (sa, sb) = (a.spec, b.spec);
    let plain = |c: &Conv| c.int8_out && c.residual.is_none() && !c.gap;
    if !plain(a) || !plain(b) || sa.k != 1 || sa.s != 1 || sa.depthwise || sb.k != 3 || b.x != a.y || resident[a.y].is_some() {
        return None;
    }
    let t = a.y;
    if g.root(t) != t || !g.children(t).is_empty() || outputs.contains(&t) || g.ops.iter().filter(|o| o.inputs().contains(&t)).count() != 1
    {
        return None;
    }
    let ap = m1a_conv::conv_plan_resident(sa, false, true).ok().filter(resident_form)?;
    let bp = m1a_conv::conv_plan_resident(sb, false, true).ok().filter(resident_form)?;
    if !bp.ho.is_multiple_of(2) {
        return None;
    }
    let (h, half) = (sb.h, bp.ho / 2);
    let mid_cp = g.images[t].cp();
    // the fewest passes whose intermediate rows fit the buffer; both PEs compute the same number
    // of rows in each pass (the first PE's first pass and the second's last one more than they
    // need, the rows next to the ones they read)
    for np in 2..=half {
        let mut passes = Vec::new();
        let mut c = 0;
        let mut fits = true;
        for d in split_rows(half, half.div_ceil(np)) {
            let out = [(c, c + d), (half + c, half + c + d)];
            let need = out.map(|o| m1a_conv::rows_for(&bp, o));
            let m = need.iter().map(|r| r.1 - r.0).max().unwrap();
            let mid = need.map(|(lo, hi)| if lo + m <= h { (lo, lo + m) } else { (hi - m, hi) });
            if m * sb.w * mid_cp > FUSED_BUF_BANKS * crate::m1a::BANK_BYTES {
                fits = false;
                break;
            }
            passes.push(FusedPass { out, mid });
            c += d;
        }
        if fits && passes.len() >= 2 {
            return Some(Fused { a: ap, b: bp, passes, x: a.x, mid: t, out: b.y });
        }
    }
    None
}

/// Which images stay in SRAM and the banks of the operations around them: every image a
/// one-command convolution or pooling writes and only such operations read (a convolution as
/// input or residual) with a layout all its readers share, while the banks fit; an image that
/// does not fit is dropped and the plan repeated. `stem_banks`: the banks per PE a streamed stem
/// convolution reads its patches from (instead of a loaded input).
fn plan_resident(
    g: &CnnGraph,
    rw: &[Option<Rw>],
    roots: &[usize],
    outputs: &[usize],
    stem_banks: Option<usize>,
    fused: &[Option<Fused>],
) -> (Vec<Option<Resident>>, Vec<Option<OpBanks>>) {
    let n_img = g.images.len();
    let n_ops = g.ops.len();
    let simple = |i: usize| -> Option<&Rw> { rw[i].as_ref() };
    // a fused pair runs at its first operation and writes the second one's image
    let tail = |i: usize| i > 0 && fused.get(i - 1).is_some_and(Option::is_some);
    let out_of = |i: usize| fused.get(i).and_then(Option::as_ref).map_or(g.ops[i].output(), |f| f.out);
    let mut banned = vec![false; n_img];
    'again: loop {
        let mut res: Vec<Option<Resident>> = vec![None; n_img];
        for (i, op) in g.ops.iter().enumerate() {
            if tail(i) {
                continue;
            }
            let y = out_of(i);
            let int8 = match op {
                Op::Conv(c) => c.int8_out,
                Op::Pool(_) => true,
                _ => false,
            };
            if banned[y] || !int8 || y == 0 || roots[y] != y || !g.children(y).is_empty() || outputs.contains(&y) {
                continue;
            }
            let Some(p) = simple(i) else { continue };
            let own = p.out_rows;
            let mut rows = own;
            let mut readers = Vec::new();
            let mut ok = true;
            for (j, oj) in g.ops.iter().enumerate() {
                if !oj.inputs().contains(&y) {
                    continue;
                }
                let Some(q) = simple(j) else {
                    ok = false;
                    break;
                };
                let (as_x, as_r) = match oj {
                    Op::Conv(cj) => (cj.x == y, cj.residual.map(|r| r.0) == Some(y)),
                    _ => (true, false),
                };
                if as_x {
                    for pe in 0..2 {
                        rows[pe] = (rows[pe].0.min(q.in_rows[pe].0), rows[pe].1.max(q.in_rows[pe].1));
                    }
                }
                if as_r && q.out_rows != own {
                    ok = false;
                }
                readers.push((q, as_x, as_r));
            }
            // every reader starts at its part's first row, a residual reads parts without copied
            // rows, and the copied rows are rows the other PE writes
            ok &= !readers.is_empty()
                && readers
                    .iter()
                    .all(|(q, as_x, as_r)| (!as_x || (0..2).all(|pe| q.in_rows[pe].0 == rows[pe].0)) && (!as_r || rows == own))
                && rows[0].0 == own[0].0
                && rows[1].1 == own[1].1
                && rows[0].1 <= own[1].1
                && rows[1].0 >= own[0].0
                && rows[0].1 - own[0].1 <= 1
                && own[1].0 - rows[1].0 <= 1;
            if !ok {
                continue;
            }
            let im = &g.images[y];
            let nb = [0, 1].map(|pe| crate::m1a::banks(im.cp() * (rows[pe].1 - rows[pe].0) * im.w));
            res[y] = Some(Resident { rows, own, bank: [0; 2], nb });
        }
        // banks over the schedule: weights from bank 0, resident images from the top, the
        // loaded inputs and stored outputs of the other images from the bottom
        let mut last = vec![0usize; n_img];
        for (i, op) in g.ops.iter().enumerate() {
            for x in op.inputs() {
                last[x] = i;
            }
        }
        let mut used = [false; SRAM_BANKS];
        let mut live: Vec<usize> = Vec::new();
        let mut ob: Vec<Option<OpBanks>> = vec![None; n_ops];
        for (i, op) in g.ops.iter().enumerate() {
            if tail(i) {
                continue;
            }
            let touches = op.inputs().iter().any(|&x| res[x].is_some()) || res[out_of(i)].is_some();
            let Some(p) = simple(i).filter(|_| touches || !live.is_empty()) else {
                if let Some(&y) = live.last() {
                    banned[y] = true;
                    continue 'again;
                }
                continue;
            };
            let (x, y) = (op.inputs()[0], out_of(i));
            let residual = match op {
                Op::Conv(c) => c.residual.map(|r| r.0),
                _ => None,
            };
            let mut taken = used;
            let wb = p.wb;
            if let Some(l) =
                live.iter().copied().find(|&l| res[l].as_ref().is_some_and(|r| r.bank.iter().zip(r.nb).any(|(&b, n)| b < wb && n > 0)))
            {
                banned[l] = true;
                continue 'again;
            }
            for t in taken.iter_mut().take(wb) {
                *t = true;
            }
            let temp = |taken: &mut [bool; SRAM_BANKS], n: usize| -> Option<usize> {
                let a = free_run(taken, n, false, wb)?;
                for t in taken.iter_mut().skip(a).take(n) {
                    *t = true;
                }
                Some(a)
            };
            let out_res = res[y].is_some();
            // a residual image this is the last reader of, stored the way the result is: the result
            // takes its banks (each output element replaces the residual element it adds)
            let inplace = residual.filter(|&rid| {
                rid != x
                    && last[rid] == i
                    && !outputs.contains(&rid)
                    && (g.images[rid].cp(), g.images[rid].h, g.images[rid].w) == (g.images[y].cp(), g.images[y].h, g.images[y].w)
                    && matches!((&res[rid], &res[y]), (Some(a), Some(b)) if a.rows == b.rows && a.own == b.own && a.nb == b.nb)
            });
            let fail = |banned: &mut Vec<bool>, live: &[usize]| {
                let v = if out_res { y } else { *live.last().unwrap_or(&x) };
                banned[v] = true;
            };
            let mut banks = OpBanks { input: [0; 2], output: [0; 2], residual: [0x3F; 2], buf: [0x3F; 2] };
            for pe in 0..2 {
                let need = match (i, stem_banks) {
                    (0, Some(n)) => n,
                    _ => crate::m1a::banks(p.in_bytes[pe]),
                };
                banks.input[pe] = match &res[x] {
                    Some(r) => r.bank[pe],
                    None => match temp(&mut taken, need) {
                        Some(a) => a,
                        None => {
                            fail(&mut banned, &live);
                            continue 'again;
                        }
                    },
                };
                if let Some(rid) = residual {
                    banks.residual[pe] = match &res[rid] {
                        Some(r) => r.bank[pe],
                        None => match temp(&mut taken, crate::m1a::banks(p.res_bytes[pe])) {
                            Some(a) => a,
                            None => {
                                fail(&mut banned, &live);
                                continue 'again;
                            }
                        },
                    };
                }
                if p.buf_bytes[pe] > 0 {
                    let Some(a) = temp(&mut taken, crate::m1a::banks(p.buf_bytes[pe])) else {
                        fail(&mut banned, &live);
                        continue 'again;
                    };
                    banks.buf[pe] = a;
                }
            }
            if let Some(rid) = inplace {
                let bank = res[rid].as_ref().unwrap().bank;
                res[y].as_mut().unwrap().bank = bank;
                banks.output = bank;
                live.push(y);
            } else if let Some(r) = res[y].as_mut() {
                for pe in 0..2 {
                    let Some(a) = free_run(&taken, r.nb[pe], true, wb) else {
                        banned[y] = true;
                        continue 'again;
                    };
                    for b in a..a + r.nb[pe] {
                        taken[b] = true;
                        used[b] = true;
                    }
                    r.bank[pe] = a;
                    banks.output[pe] = a;
                }
                live.push(y);
            } else {
                for (pe, out) in banks.output.iter_mut().enumerate() {
                    let Some(a) = temp(&mut taken, crate::m1a::banks(p.out_bytes[pe])) else {
                        fail(&mut banned, &live);
                        continue 'again;
                    };
                    *out = a;
                }
            }
            ob[i] = Some(banks);
            // release the images this was the last reader of
            for x in op.inputs() {
                if last[x] == i
                    && let Some(r) = &res[x]
                {
                    // the banks of a residual the result replaced stay taken
                    if inplace != Some(x) {
                        for pe in 0..2 {
                            for u in used.iter_mut().skip(r.bank[pe]).take(r.nb[pe]) {
                                *u = false;
                            }
                        }
                    }
                    live.retain(|&l| l != x);
                }
            }
        }
        return (res, ob);
    }
}

/// The class 0 SRAM-to-SRAM copies of the rows a resident image's parts take from each other
/// (PE0's rows below its own, then PE1's rows above its own) [R].
fn halo_copies(r: &Resident, im: &Image, layer: u32) -> Vec<Command> {
    let w = im.w;
    let blocks = (im.cp() / LANES) as u32;
    let mut out = Vec::new();
    // (destination PE, rows) copied from the other PE's part
    let runs = [(0usize, (r.own[0].1, r.rows[0].1)), (1usize, (r.rows[1].0, r.own[1].0))];
    for (pe, (a, b)) in runs {
        if b <= a {
            continue;
        }
        let src = 1 - pe;
        let mut x = Command::default();
        x.set_halves(2, layer, 0);
        x.set(120, 0x3F3F_3F3F);
        x.set(205, 0x3F3F_3F3F);
        x.set(134, 0xD000_0000 | (blocks << 16) | ((b - a) * w) as u32);
        x.set(135, r.stride(src, w) as u32);
        x.set(136, sram(r.bank[src] as u32) + ((a - r.rows[src].0) * w) as u32);
        x.set(137, r.stride(pe, w) as u32);
        x.set(138, sram(r.bank[pe] as u32) + ((a - r.rows[pe].0) * w) as u32);
        out.push(x);
    }
    out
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
    compile_with(g, false).map(|(n, _)| n)
}

/// The graph and each image's place in 64-byte units of the OUTPUT region.
pub fn compile_placed(g: &CnnGraph) -> Result<(NpuGraph, Vec<u32>), TargetError> {
    compile_with(g, false)
}

/// A graph for comparing every intermediate image with the host model on the device: no image
/// reuses another's place, and the output is the whole OUTPUT region as `[1, units x 16]` FP32
/// words. Returns the graph and each image's place in 64-byte units.
pub fn compile_probe(g: &CnnGraph) -> Result<(NpuGraph, Vec<u32>), TargetError> {
    compile_with(g, true)
}

fn compile_with(g: &CnnGraph, keep: bool) -> Result<(NpuGraph, Vec<u32>), TargetError> {
    g.check()?;
    let out_c = g.output().c;
    // an FP32 result whose last 64-channel group is partial computes whole groups (zero weights,
    // scale and bias); the output keeps its channel count with rows of whole groups. A graph
    // output of more than 64 dense channels (multiples of 16) instead fetches the partial group
    // behind a prefetch command, as DEEPX's compiler does for YOLO11n's class heads [R]
    let mut padded = g.clone();
    for op in &padded.ops {
        if let Op::Conv(c) = op
            && !c.int8_out
        {
            padded.images[c.y].fp32 = true;
        }
    }
    for (i, op) in padded.ops.iter_mut().enumerate() {
        if let Op::Conv(c) = op
            && !c.int8_out
            && !c.spec.n.is_multiple_of(LANES)
            && (i + 1 == g.ops.len() || g.outputs.contains(&c.y))
            && !(g.outputs.contains(&c.y) && c.spec.n > LANES && c.spec.n.is_multiple_of(16) && !c.spec.depthwise)
        {
            let np = c.spec.n.next_multiple_of(LANES);
            let row = c.q.len() / c.spec.n;
            c.spec.n = np;
            c.q.resize(np * row, 0);
            c.scale.resize(np, 0.0);
            c.bias.resize(np, 0.0);
            padded.images[c.y].c = np;
        }
    }
    let g = &padded;
    let x0 = &g.images[0];
    if g.bytes_in {
        if x0.c != LANES || x0.h != 1 || x0.fp32 || x0.w == 0 || !x0.w.is_multiple_of(3) {
            return unsupported(format!(
                "bytes_in input must be 64-channel INT8 with height 1 and width a positive multiple of 3 units, got {}x{}x{}",
                x0.c, x0.h, x0.w
            ));
        }
    } else {
        let first = match &g.ops[0] {
            Op::Conv(c) => c.spec,
            _ => return unsupported("graphs that start with pooling"),
        };
        if first.c != x0.c || first.h != x0.h || first.w != x0.w {
            return Err(TargetError::Invalid("the first convolution must read the input image".into()));
        }
    }
    // Conversion is pointwise. For a long one-row filter or an input too large
    // for any previous one-row plan (at most three banks plus one output bank),
    // let the row-pass converter split it at pixel boundaries. The external layout
    // and the distance between successive 64-channel blocks stay unchanged.
    let in_plan = if g.rgb || g.bytes_in {
        m1a_conv::input_plan(LANES, x0.h, x0.w)?
    } else if x0.h == 1 && (x0.units() > 3 * BANK_UNITS || matches!(&g.ops[0], Op::Conv(c) if c.spec.k == 3)) {
        m1a_conv::input_plan(x0.c, x0.w, 1)?
    } else {
        m1a_conv::input_plan(x0.c, x0.h, x0.w)?
    };
    let plans: Vec<Option<Vec<ConvPlan>>> = g
        .ops
        .iter()
        .map(|op| match op {
            Op::Conv(c) => conv_steps_gap(c.spec, c.residual.is_some(), c.int8_out, c.gap).map(Some),
            Op::Pool(_) | Op::Requant(_) | Op::Resize(_) | Op::Attention(_) => Ok(None),
        })
        .collect::<Result<_, _>>()?;
    // each stored image (a root) lives from the first operation that writes a part of it to the
    // last that reads a part of it; the outputs come first in the region and stay
    let n_img = g.images.len();
    let roots: Vec<usize> = (0..n_img).map(|i| g.root(i)).collect();
    let mut first_write = vec![usize::MAX; n_img];
    let mut last = vec![0usize; n_img];
    for (i, op) in g.ops.iter().enumerate() {
        for x in op.inputs() {
            last[roots[x]] = i;
        }
        let r = roots[op.output()];
        first_write[r] = first_write[r].min(i);
    }
    let outputs: Vec<usize> = if g.outputs.is_empty() { vec![g.ops.last().map_or(0, Op::output)] } else { g.outputs.clone() };
    let mut at = vec![0u32; n_img];
    let mut placed = vec![false; n_img];
    let mut top = 0u32;
    for &o in &outputs {
        at[o] = top;
        placed[o] = true;
        top += g.images[o].units();
    }
    let out_units = top;
    let mut arena = Arena { free: Vec::new(), top };
    // one-command plans of the convolutions that may read or write SRAM-resident images
    let single: Vec<Option<ConvPlan>> = g
        .ops
        .iter()
        .zip(&plans)
        .map(|(op, st)| match (op, st) {
            (Op::Conv(_), Some(st)) if st.len() == 1 && resident_form(&st[0]) => Some(st[0].clone()),
            (Op::Conv(c), Some(_)) if !c.gap => {
                m1a_conv::conv_plan_resident(c.spec, c.residual.is_some(), c.int8_out).ok().filter(resident_form)
            }
            _ => None,
        })
        .collect();
    let mut rw: Vec<Option<Rw>> = g
        .ops
        .iter()
        .zip(&single)
        .map(|(op, sp)| match op {
            Op::Conv(c) => sp.as_ref().map(|p| Rw::conv(p, c.int8_out)),
            Op::Pool(pl) => pool_plan(&g.images[pl.x], pl)
                .ok()
                .filter(|pp| pp.out_rows[0].1 - pp.out_rows[0].0 == pp.out_rows[1].1 - pp.out_rows[1].0)
                .map(|pp| Rw::pool(&pp)),
            _ => None,
        })
        .collect();
    // a streamed stem convolution reads its patches from the formatter's banks
    let stem_banks = g.im2col.filter(|ic| stem_passes_match(g, ic, &plans)).and_then(|ic| stem_fmt_banks(&ic)).map(|(fi, fo)| fi + fo);
    let mut fused: Vec<Option<Fused>> = vec![None; g.ops.len()];
    let (mut resident, mut op_banks) = if g.resident && !keep {
        plan_resident(g, &rw, &roots, &outputs, stem_banks, &fused)
    } else {
        (vec![None; n_img], vec![None; g.ops.len()])
    };
    if g.resident && !keep {
        // a 1x1 convolution whose result stays in DRAM and only the next 3x3 convolution reads:
        // run the two in passes through an SRAM buffer, and plan again
        for i in 0..g.ops.len() {
            if i == 0 || fused[i - 1].is_none() {
                fused[i] = fused_pair(g, i, &resident, &outputs);
            }
        }
        if fused.iter().any(Option::is_some) {
            for i in 0..g.ops.len() {
                if let Some(f) = &fused[i] {
                    rw[i] = Some(f.rw(g));
                    rw[i + 1] = None;
                }
            }
            (resident, op_banks) = plan_resident(g, &rw, &roots, &outputs, stem_banks, &fused);
        }
    }
    if let (Some(ic), Some(_)) = (g.im2col, stem_banks)
        && op_banks[0].is_some()
        && stem_stream(g, &ic, &plans, &op_banks, &resident).is_none()
    {
        // the stem does not stream after all: plan its result as a loaded convolution's
        (resident, op_banks) = plan_resident(g, &rw, &roots, &outputs, None, &fused);
    }
    // a pair the plan gave no SRAM runs as two layers
    for i in 0..g.ops.len() {
        if op_banks[i].is_none() {
            fused[i] = None;
        }
    }
    let mut halo_done = vec![false; n_img];
    // with resident images, the stem's patches go from the formatter to the stem convolution in
    // SRAM, one formatter command before each pass of the convolution
    let mut stem: Option<(Vec<Command>, StemStream, u32, u32)> = None;
    // the place of every image stored inside root r
    let place_parts = |at: &mut Vec<u32>, r: usize| {
        for i in 0..n_img {
            if roots[i] == r && i != r {
                at[i] = at[r] + g.offset(i);
            }
        }
    };
    at[0] = arena.alloc(x0.units());
    placed[0] = true;
    place_parts(&mut at, 0);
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
    // Stage read-only residuals before the input conversion starts using SRAM.
    for (i, im) in g.images.iter().enumerate() {
        let Some(data) = &im.constant else { continue };
        at[i] = arena.alloc(im.units());
        placed[i] = true;
        let source = units(wsec.len());
        wsec.extend(data.iter().map(|&v| v as u8));
        for offset in (0..im.units()).step_by(BANK_UNITS as usize) {
            let len = (im.units() - offset).min(BANK_UNITS);
            let mut fetch = Command::default();
            fetch.set(120, 0x3F3F_3F3F);
            fetch.set(205, 0x3F3F_3F3F);
            fetch.set(125, 0x40);
            fetch.set(130, DMA);
            fetch.set_halves(131, len, len);
            fetch.set(132, source + offset);
            fetch.set(133, sram(0));
            cmds.push(fetch);
            let mut store = Command::default();
            store.set(0, crate::m1a::CLS_STORE_INPUT);
            store.set(120, 0x3F3F_3F3F);
            store.set(205, 0x3F3F_3F3F);
            store.set(125, 2);
            crate::m1a::store(&mut store, 139, len, at[i] + offset, sram(0));
            cmds.push(store);
        }
    }
    let passes = input_passes(in_plan.spec.c, in_plan.spec.h, in_plan.spec.w);
    if g.bytes_in {
        // the bytes as rows of 64 three-byte pixels, converted in place
        byte_convert(&mut cmds, x0.w / 3, 64, at[0], g.inv, g.off)?;
    } else if let Some(ic) = g.im2col {
        let (inv, off) = u8_conversion(g.inv, g.off);
        match stem_stream(g, &ic, &plans, &op_banks, &resident) {
            Some(sb) if sb.conv.is_some() => {
                // the converted rows stay in SRAM; each PE copies the rows it reads from the other
                let (rows, own) = sb.conv.unwrap();
                byte_convert_resident(&mut cmds, &ic, inv, off, &sb);
                let r = Resident { rows, own, bank: [sb.fmt[0] as usize, sb.fmt[2] as usize], nb: [1, 1] };
                let im = Image { c: LANES, h: ic.h, w: ic.pitch() / LANES, ..Default::default() };
                cmds.extend(halo_copies(&r, &im, 1));
                let mut f = Vec::new();
                im2col_commands(&mut f, &ic, 0, at[0], x0.pad_code(), Some(sb.fmt), Some(rows))?;
                stem = Some((f, sb, 0, 0));
            }
            Some(sb) => {
                let packed = (ic.h * ic.pitch() / LANES) as u32;
                let packed_at = arena.alloc(packed);
                byte_convert_rows(&mut cmds, &ic, packed_at, inv, off);
                let mut f = Vec::new();
                im2col_commands(&mut f, &ic, packed_at, at[0], x0.pad_code(), Some(sb.fmt), None)?;
                stem = Some((f, sb, packed_at, packed));
            }
            None => {
                let packed = (ic.h * ic.pitch() / LANES) as u32;
                let packed_at = arena.alloc(packed);
                byte_convert_rows(&mut cmds, &ic, packed_at, inv, off);
                im2col_format(&mut cmds, &ic, packed_at, at[0], x0.pad_code())?;
                arena.release(packed_at, packed);
            }
        }
    } else if g.rgb {
        rgb_input(&mut cmds, &mut arena, x0, at[0], g.inv, g.off)?;
    } else if passes.len() == 1 {
        let inb = crate::m1a::banks(4 * in_plan.spec.h * in_plan.spec.w * in_plan.cp);
        let outb = crate::m1a::banks(in_plan.spec.h * in_plan.spec.w * in_plan.cp);
        if inb + outb > SRAM_BANKS {
            return unsupported(format!("input conversion needs {} SRAM banks ({inb} FP32 + {outb} INT8, limit {SRAM_BANKS})", inb + outb));
        }
        cmds.push(input_convert(&in_plan, g.inv, g.off));
        cmds.push(store_input_at(&in_plan, at[0]));
    } else {
        let max_rows = passes.iter().map(|(a, b)| b - a).max().unwrap_or(0);
        let inb = crate::m1a::banks(4 * max_rows * in_plan.spec.w * in_plan.cp);
        let outb = crate::m1a::banks(max_rows * in_plan.spec.w * in_plan.cp);
        if 2 * (inb + outb) > SRAM_BANKS {
            return unsupported(format!(
                "multi-pass input conversion needs {} SRAM banks (2 x ({inb} FP32 + {outb} INT8), limit {SRAM_BANKS})",
                2 * (inb + outb)
            ));
        }
        // passes of rows, double-buffered: each conversion stores the previous one's rows [R]
        let row_at = |r: (usize, usize)| at[0] + (r.0 * in_plan.spec.w) as u32;
        for (i, &r) in passes.iter().enumerate() {
            let prev = if i > 0 { Some((passes[i - 1], row_at(passes[i - 1]))) } else { None };
            cmds.push(input_convert_pass(&in_plan, g.inv, g.off, r, i % 2, prev));
        }
        let last = *passes.last().unwrap();
        cmds.push(store_input_rows(&in_plan, last, (passes.len() - 1) % 2, row_at(last)));
    }
    // DEEPX's compiler numbers the layer after the formatter 2 [R]
    let mut layer = if g.im2col.is_some() { 2u32 } else { 3 };
    let mut ci = 0;
    for (i, op) in g.ops.iter().enumerate() {
        if layer > u16::MAX as u32 {
            return unsupported("graph has too many layers");
        }
        let pair = fused[i].as_ref();
        let pair_tail = i > 0 && fused[i - 1].is_some();
        let y = pair.map_or(op.output(), |f| f.out);
        let img = &g.images[y];
        let ry = roots[y];
        let first_cmd = cmds.len();
        if !placed[ry] {
            at[ry] = arena.alloc(g.images[ry].units());
            placed[ry] = true;
            place_parts(&mut at, ry);
        }
        match op {
            // the second layer of a fused pair ran with the first
            Op::Conv(_) if pair_tail => ci += 1,
            Op::Conv(a) if pair.is_some() => {
                let f = pair.unwrap();
                let Some(Op::Conv(b)) = g.ops.get(i + 1) else { unreachable!("a fused pair ends with a convolution") };
                let ob = op_banks[i].unwrap();
                let io = |c: &Conv, k: usize, layer: u32, input_at: u32, out_at: u32, pad_code: i8| ConvIo {
                    layer,
                    input_at,
                    out_at,
                    int8_out: true,
                    pad_code,
                    weight_src: weight_src[k],
                    scale_src: scale_src[k],
                    bias_src: bias_src[k],
                    act: c.act.clone(),
                    residual: None,
                    post_add: false,
                };
                let io_a = io(a, ci, layer, at[a.x], 0, g.images[a.x].pad_code());
                let io_b = io(b, ci + 1, layer + 1, 0, at[f.out], g.images[f.mid].pad_code());
                for c in [a, b] {
                    if let ConvAct::Table(t) = &c.act {
                        t.check()?;
                    }
                }
                if let Some(r) = &resident[a.x]
                    && !halo_done[a.x]
                {
                    cmds.extend(halo_copies(r, &g.images[a.x], layer));
                    halo_done[a.x] = true;
                }
                let wa = f.a.w_banks(f.a.n16());
                let (wx, wm) = (g.images[a.x].w, g.images[f.mid].w);
                let skip_words = |x: &mut Command, o: usize, skip: usize| {
                    if skip > 0 {
                        x.set(101 + o, ((skip as u32) << 16) | (x.get(101 + o) & 0xFFFF));
                    }
                };
                for (k, ps) in f.passes.iter().enumerate() {
                    // A: the intermediate rows of this pass into the buffer (kept in SRAM)
                    let mut pa = f.a.clone();
                    pa.out_rows = ps.mid;
                    pa.in_rows = ps.mid;
                    pa.weight_bank = 0;
                    pa.in_bank = ob.input;
                    pa.out_bank = ob.buf;
                    pa.fetch = k == 0;
                    pa.first = true;
                    pa.load = resident[a.x].is_none();
                    // a partial last group: the first pass's prefetch command fetches the full
                    // groups and loads the scales; later passes load the scales themselves (the
                    // second layer's passes replace them)
                    pa.prefetch &= k == 0;
                    if pa.prefetch {
                        let mut pf = prefetch_command(&pa, &io_a);
                        if resident[a.x].is_some() {
                            for pe in 0..2 {
                                for w in 134 + 85 * pe..139 + 85 * pe {
                                    pf.set(w, 0);
                                }
                            }
                        }
                        cmds.push(pf);
                    }
                    let mut xa = conv_command(&pa, &io_a, None);
                    for pe in 0..2 {
                        let o = 85 * pe;
                        xa.set(125 + o, xa.get(125 + o) | 4);
                        if let Some(r) = &resident[a.x] {
                            let off = (ps.mid[pe].0 - r.rows[pe].0) * wx;
                            if off > 0 {
                                xa.set(103 + o, off as u32);
                            }
                            if g.images[a.x].cp() > LANES {
                                skip_words(&mut xa, o, r.stride(pe, wx) - pa.in_pixels(pe));
                            }
                        }
                    }
                    cmds.push(xa);
                    // B: this pass's output rows from the buffer
                    let mut pb = f.b.clone();
                    pb.out_rows = ps.out;
                    pb.in_rows = ps.out.map(|r| m1a_conv::rows_for(&f.b, r));
                    pb.weight_bank = wa;
                    pb.in_bank = ob.buf;
                    pb.out_bank = ob.output;
                    pb.fetch = k == 0;
                    pb.first = true;
                    pb.load = false;
                    pb.prefetch &= k == 0;
                    if pb.prefetch {
                        let mut pf = prefetch_command(&pb, &io_b);
                        for pe in 0..2 {
                            for w in 134 + 85 * pe..139 + 85 * pe {
                                pf.set(w, 0);
                            }
                        }
                        cmds.push(pf);
                    }
                    let mut xb = conv_command(&pb, &io_b, None);
                    for pe in 0..2 {
                        let o = 85 * pe;
                        let off = (pb.in_rows[pe].0 - ps.mid[pe].0) * wm;
                        if off > 0 {
                            xb.set(103 + o, off as u32);
                        }
                        if g.images[f.mid].cp() > LANES {
                            skip_words(&mut xb, o, (ps.mid[pe].1 - ps.mid[pe].0) * wm - pb.in_pixels(pe));
                        }
                        if let Some(r) = &resident[f.out] {
                            xb.set(125 + o, xb.get(125 + o) | 4);
                            let px = pb.pixels(pe);
                            let (stride, off) = (r.stride(pe, pb.wo), (ps.out[pe].0 - r.rows[pe].0) * pb.wo);
                            if stride != px || off > 0 {
                                xb.set(113 + o, 0x2000_0000 | px as u32);
                                xb.set(114 + o, stride as u32);
                                if off > 0 {
                                    xb.set(104 + o, off as u32);
                                }
                            }
                        }
                    }
                    cmds.push(xb);
                    if resident[f.out].is_none() {
                        cmds.push(store_int8(&pb, layer + 1, at[f.out]));
                    }
                }
                ci += 1;
            }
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
                    post_add: c.post_add,
                };
                if let ConvAct::Table(t) = &c.act {
                    t.check()?;
                }
                if let (0, Some((fmts, sb, packed_at, packed))) = (i, stem.take()) {
                    let mut prev: Option<ConvPlan> = None;
                    let bank_units = crate::m1a::BANK_UNITS as usize;
                    for (k, st) in steps.iter().enumerate() {
                        cmds.push(fmts[k].clone());
                        let mut st2 = st.clone();
                        st2.weight_bank = 0;
                        st2.in_bank = [sb.fmt[1] as usize, sb.fmt[3] as usize];
                        // each pass writes its rows into the resident image (bank and offset of its
                        // first row) or into alternating output sets stored by the next pass [R]
                        let mut off = [0usize; 2];
                        if let Some(r) = &resident[y] {
                            for pe in 0..2 {
                                let o = (st.out_rows[pe].0 - r.rows[pe].0) * st.wo;
                                st2.out_bank[pe] = r.bank[pe] + o / bank_units;
                                off[pe] = o % bank_units;
                            }
                        } else {
                            st2.out_bank = sb.out[k % 2].map(|b| b as usize);
                        }
                        let store_prev = if resident[y].is_some() { None } else { prev.as_ref().map(|q| (q, at[y])) };
                        let mut x = conv_command(&st2, &io, store_prev);
                        for k in (134..139).chain(219..224) {
                            x.set(k, 0);
                        }
                        if let Some(r) = &resident[y] {
                            for (pe, &of) in off.iter().enumerate() {
                                let o = 85 * pe;
                                x.set(125 + o, x.get(125 + o) | 4);
                                if of > 0 {
                                    x.set(104 + o, of as u32);
                                }
                                if st.pe_lanes(pe) > LANES {
                                    x.set(113 + o, 0x2000_0000 | st.pixels(pe) as u32);
                                    x.set(114 + o, r.stride(pe, st.wo) as u32);
                                }
                            }
                        }
                        cmds.push(x);
                        prev = Some(st2);
                    }
                    if resident[y].is_none() {
                        let last = prev.unwrap();
                        cmds.push(if c.int8_out { store_int8(&last, layer, at[y]) } else { store_f32(&last, layer, at[y]) });
                    }
                    if packed > 0 {
                        arena.release(packed_at, packed);
                    }
                    ci += 1;
                } else if let Some(ob) = op_banks[i] {
                    // a one-command convolution around SRAM-resident images [R]
                    let mut st = single[i].clone().unwrap();
                    st.weight_bank = 0;
                    st.in_bank = ob.input;
                    st.out_bank = ob.output;
                    if c.residual.is_some() {
                        st.res_bank = ob.residual;
                    }
                    if let Some(r) = &resident[c.x]
                        && !halo_done[c.x]
                    {
                        cmds.extend(halo_copies(r, &g.images[c.x], layer));
                        halo_done[c.x] = true;
                    }
                    if st.prefetch {
                        // the prefetch loads the input and residual the resident images replace
                        let mut pf = prefetch_command(&st, &io);
                        for pe in 0..2 {
                            if resident[c.x].is_some() {
                                let (base, n) = if c.residual.is_some() { (126 + 85 * pe, 4) } else { (134 + 85 * pe, 5) };
                                for k in base..base + n {
                                    pf.set(k, 0);
                                }
                            }
                            if let Some((rid, _)) = c.residual
                                && resident[rid].is_some()
                            {
                                for k in 134 + 85 * pe..139 + 85 * pe {
                                    pf.set(k, 0);
                                }
                            }
                        }
                        cmds.push(pf);
                    }
                    let mut x = conv_command(&st, &io, None);
                    let w_in = g.images[c.x].w;
                    for pe in 0..2 {
                        let o = 85 * pe;
                        if let Some(r) = &resident[c.x] {
                            let base = if c.residual.is_some() { 126 + 85 * pe } else { 134 + o };
                            let n = if c.residual.is_some() { 4 } else { 5 };
                            for k in base..base + n {
                                x.set(k, 0);
                            }
                            let skip = r.stride(pe, w_in) - st.in_pixels(pe);
                            if skip > 0 {
                                x.set(101 + o, ((skip as u32) << 16) | (x.get(101 + o) & 0xFFFF));
                            }
                        }
                        if let Some((rid, _)) = c.residual
                            && resident[rid].is_some()
                        {
                            for k in 134 + o..139 + o {
                                x.set(k, 0);
                            }
                        }
                        if let Some(r) = &resident[y] {
                            x.set(125 + o, x.get(125 + o) | 4);
                            let px = st.pixels(pe);
                            let (stride, off) = (r.stride(pe, st.wo), (r.own[pe].0 - r.rows[pe].0) * st.wo);
                            if stride != px || off > 0 {
                                x.set(113 + o, 0x2000_0000 | px as u32);
                                x.set(114 + o, stride as u32);
                                if off > 0 {
                                    x.set(104 + o, off as u32);
                                }
                            }
                        }
                    }
                    cmds.push(x);
                    if resident[y].is_none() {
                        cmds.push(if c.int8_out { store_int8(&st, layer, at[y]) } else { store_f32(&st, layer, at[y]) });
                    }
                    ci += 1;
                } else {
                    // Multi-step PE0-only temporal convolutions reuse the input/residual banks and
                    // reload weights/scales across tiles on one PE; drain each step with a
                    // standalone store (w125 = 0) and set w125 bit 2 (0x4) before any tile reload.
                    let temporal = steps.len() > 1 && steps[0].single();
                    let mut prev: Option<&ConvPlan> = None;
                    for (k, st) in steps.iter().enumerate() {
                        if st.prefetch {
                            cmds.push(prefetch_command(st, &io));
                        }
                        let attach_prev = if temporal { None } else { prev.map(|q| (q, at[y])) };
                        let mut cmd = conv_command(st, &io, attach_prev);
                        if temporal && steps.get(k + 1).is_some_and(|n| n.fetch || n.first) {
                            cmd.set(125, cmd.get(125) | 4);
                        }
                        cmds.push(cmd);
                        if temporal && k + 1 < steps.len() {
                            let mut st_cmd = if c.int8_out { store_int8(st, layer, at[y]) } else { store_f32(st, layer, at[y]) };
                            st_cmd.set(125, 0);
                            cmds.push(st_cmd);
                        }
                        prev = Some(st);
                    }
                    let last = steps.last().unwrap();
                    cmds.push(if c.int8_out { store_int8(last, layer, at[y]) } else { store_f32(last, layer, at[y]) });
                    ci += 1;
                }
            }
            Op::Pool(pl) if op_banks[i].is_some() => {
                // one pooling command around SRAM-resident images [R]
                let ob = op_banks[i].unwrap();
                let sx = &g.images[pl.x];
                let mut pp = pool_plan(sx, pl)?;
                if (img.c, img.h, img.w) != (sx.c, pp.ho, pp.wo) {
                    return Err(TargetError::Invalid(format!("pooling {pl:?} on {sx:?} -> {img:?}")));
                }
                pp.banks = [ob.input[0], ob.output[0], ob.input[1], ob.output[1]].map(|b| b as u32);
                let pad = if pl.kind == PoolKind::Max { -128 } else { sx.pad_code() };
                if let Some(r) = &resident[pl.x]
                    && !halo_done[pl.x]
                {
                    cmds.extend(halo_copies(r, sx, layer));
                    halo_done[pl.x] = true;
                }
                let mut x = pool_command(&pp, pl, layer, at[pl.x], pad);
                for pe in 0..2 {
                    let o = 85 * pe;
                    if let Some(r) = &resident[pl.x] {
                        for k in 134 + o..139 + o {
                            x.set(k, 0);
                        }
                        let skip = r.stride(pe, sx.w) - (pp.in_rows[pe].1 - pp.in_rows[pe].0) * sx.w;
                        if skip > 0 {
                            x.set(101 + o, ((skip as u32) << 16) | (x.get(101 + o) & 0xFFFF));
                        }
                    }
                    if let Some(r) = &resident[y] {
                        x.set(125 + o, x.get(125 + o) | 4);
                        let px = (pp.out_rows[pe].1 - pp.out_rows[pe].0) * pp.wo;
                        let (stride, off) = (r.stride(pe, pp.wo), (r.own[pe].0 - r.rows[pe].0) * pp.wo);
                        if stride != px || off > 0 {
                            x.set(113 + o, 0x2000_0000 | px as u32);
                            x.set(114 + o, stride as u32);
                            if off > 0 {
                                x.set(104 + o, off as u32);
                            }
                        }
                    }
                }
                cmds.push(x);
                if resident[y].is_none() {
                    cmds.push(pool_store(&pp, layer, at[y]));
                }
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
            Op::Attention(a) => a.emit(&g.images, &at, &mut arena, &mut cmds, &mut layer, &mut wsec)?,
            Op::Requant(r) => {
                let sx = &g.images[r.x];
                if (sx.h, sx.w) != (1, 1) || (img.c, img.h, img.w) != (sx.c, 1, 1) {
                    return unsupported("requantizing images of more than one pixel");
                }
                cmds.push(requant_command(sx.cp(), layer, at[r.x], r.scale, r.off));
                cmds.push(requant_store(sx.cp(), layer, at[y]));
            }
            Op::Resize(r) => {
                let sx = &g.images[r.x];
                if (img.c, img.h, img.w) != (sx.c, 2 * sx.h, 2 * sx.w) {
                    return Err(TargetError::Invalid(format!("resize {sx:?} -> {img:?}")));
                }
                let passes = resize_passes(sx)?;
                for (k, rp) in passes.iter().enumerate() {
                    let mut x = resize_command(rp, layer, at[r.x]);
                    if k > 0 {
                        pool_store_words(&mut x, &passes[k - 1], at[y]);
                    }
                    cmds.push(x);
                }
                cmds.push(pool_store(passes.last().unwrap(), layer, at[y]));
            }
        }
        // a part of a concatenation that only the whole image is read through: the stores of a
        // convolution or upsampling (the layer's last command and the stores inside its passes)
        // give the whole image's channels in word 94 (PE1 179); a pooling's keep its own [R]
        if let Some((pi, _)) = img.parent
            && !(g.bytes_in && pi == 0)
            && !matches!(op, Op::Pool(_))
            && !g.ops.iter().any(|o| o.inputs().contains(&y))
        {
            let cp = (g.images[pi].cp() as u32) << 16;
            for st in cmds[first_cmd..].iter_mut() {
                for (w, st_w) in [(94, 139), (179, 224)] {
                    if st.get(st_w) != 0 && st.get(w) != 0 {
                        st.set(w, cp | (st.get(w) & 0xFFFF));
                    }
                }
            }
        }
        layer += 1;
        let mut done: Vec<usize> = op.inputs().iter().map(|&x| roots[x]).collect();
        done.sort_unstable();
        done.dedup();
        for r in done {
            if !keep && last[r] == i && r != ry && !outputs.contains(&r) && placed[r] {
                arena.release(at[r], g.images[r].units());
            }
        }
    }
    if let Some(reason) = cmds.iter().find_map(crate::m1a_check::unsupported_row_linear) {
        return unsupported(reason);
    }
    if cmds.len() > u16::MAX as usize + 1 {
        return unsupported(format!("graph has {} commands (limit 65536)", cmds.len()));
    }
    for (i, c) in cmds.iter_mut().enumerate() {
        c.set_halves(2, c.high(2), i as u32);
        c.seal();
    }
    let rmap = encode(&mut cmds, false);
    let n_cmds = cmds.len();
    let input_bytes = if g.bytes_in {
        64 * x0.w
    } else if let Some(ic) = g.im2col {
        ic.h * ic.pitch()
    } else if g.rgb {
        3 * x0.pixels()
    } else {
        4 * x0.pixels() * x0.cp()
    };
    let region = arena.top as usize * 64;
    let out = g.output();
    let output = if keep || !g.outputs.is_empty() {
        let size = if keep { region } else { out_units as usize * 64 };
        TensorLayout {
            shape_encoded: vec![1, size / 4],
            align_unit: 16,
            transpose: None,
            size,
            name_encoded: "%9",
            region: "OUTPUT",
            formatted: None,
        }
    } else {
        TensorLayout {
            shape_encoded: vec![1, out.h, out.w, out_c],
            align_unit: if out_c <= LANES { 16 } else { 64 },
            transpose: Some("CHANNEL_LAST_TO_FIRST"),
            size: out_units as usize * 64,
            name_encoded: "%9",
            region: "OUTPUT",
            formatted: None,
        }
    };
    let graph = NpuGraph {
        memory: vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: wsec.len() },
            MemRegion { name: "INPUT", size: input_bytes },
            MemRegion { name: "OUTPUT", size: region },
            MemRegion { name: "TEMP", size: 0 },
        ],
        commands: n_cmds,
        layers: layer as usize,
        input: TensorLayout {
            shape_encoded: match g.im2col {
                Some(ic) => vec![1, ic.h, ic.w, 3],
                None if g.bytes_in => vec![1, x0.w / 3, 64, 3],
                None => vec![1, x0.h, x0.w, x0.c],
            },
            align_unit: 64,
            transpose: if g.rgb || g.bytes_in { None } else { Some("CHANNEL_FIRST_TO_LAST") },
            size: input_bytes,
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: if g.im2col.is_some() {
                crate::PADDED_RGB
            } else if g.rgb || g.bytes_in {
                crate::PACKED_RGB
            } else {
                None
            },
        },
        output,
        rmap,
        weight: wsec,
        own_lowering: None,
    };
    Ok((graph, at))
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
    let x = flush24(x);
    let seg = t.breaks.iter().take_while(|&&b| flush24(t15(b)) <= x).count();
    add24(mul24(t15(t.slope[seg]), x), t15(t.icpt[seg]))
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
                let mut y = add24(mul24(t15(c.scale[o]), r24(acc as f64)), t15(c.bias[o]));
                let res_add = |y: f32| match (residual, c.residual) {
                    (Some(r), Some((_, m))) => add24(y, mul24(t15(m), r.v[(oy * wo + ox) * n + o] as f32)),
                    _ => y,
                };
                if !c.post_add {
                    y = res_add(y);
                }
                y = match &c.act {
                    ConvAct::None => y,
                    ConvAct::Relu { floor } => y.max(*floor),
                    ConvAct::Relu6 { floor, ceil } => y.max(*floor).min(*ceil),
                    ConvAct::Table(t) => pwl(t, y),
                };
                if c.post_add {
                    y = res_add(y);
                }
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

/// The device's requantization of codes: `code x scale + off` in FP24, rounded half to even.
pub fn requant_host(r: &Requant, x: &Codes) -> Codes {
    let v = x.v.iter().map(|&c| add24(mul24(c as f32, t15(r.scale)), t15(r.off)).round_ties_even().clamp(-128.0, 127.0) as i8).collect();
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
    emulate_trace(g, x).map(|t| t.out)
}

/// Every image of one host-model run: the codes of each INT8 image and, for each convolution's
/// result, its values before rounding (`[h][w][n]`, before a fused average).
#[derive(Clone, Debug)]
pub struct Trace {
    pub codes: Vec<Option<Codes>>,
    pub pre: Vec<Option<Vec<f32>>>,
    /// FP32 results of graph outputs (`[h w][n]`), when the graph lists its outputs
    pub fp32: Vec<Option<Vec<f32>>>,
    /// the NCHW FP32 output
    pub out: Vec<f32>,
}

pub fn emulate_trace(g: &CnnGraph, x: &[f32]) -> Result<Trace, TargetError> {
    g.check()?;
    let x0 = &g.images[0];
    let n_img = g.images.len();
    let mut codes: Vec<Option<Codes>> = vec![None; n_img];
    let mut pre: Vec<Option<Vec<f32>>> = vec![None; n_img];
    let mut fp32: Vec<Option<Vec<f32>>> = vec![None; n_img];
    if g.bytes_in {
        // a flat byte region; the tensors in it are INT8 blocks at their places
        if x.len() != 64 * x0.w {
            return Err(TargetError::Invalid(format!("input of {} bytes, expected {}", x.len(), 64 * x0.w)));
        }
        let b: Vec<i8> = x.iter().map(|&u| quantize_input(u, g.inv, g.off)).collect();
        for i in g.input_leaves() {
            codes[i] = Some(from_blocks(&b[g.offset(i) as usize * 64..], &g.images[i]));
        }
    } else if let Some(ic) = g.im2col {
        // packed [H][W][3] bytes (given as floats), converted byte by byte, then the patches
        if x.len() != 3 * ic.h * ic.w {
            return Err(TargetError::Invalid(format!("input of {} values, expected {}", x.len(), 3 * ic.h * ic.w)));
        }
        let v: Vec<i8> = x.iter().map(|&u| quantize_input(u, g.inv, g.off)).collect();
        codes[0] = Some(im2col_host(&ic, &v, x0.pad_code()));
    } else {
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
        codes[0] = Some(Codes { h: x0.h, w: x0.w, c: x0.c, v });
    }
    for (i, im) in g.images.iter().enumerate() {
        if let Some(data) = &im.constant {
            codes[i] = Some(from_blocks(data, im));
        }
    }
    let mut out = Vec::new();
    for (i, op) in g.ops.iter().enumerate() {
        match op {
            Op::Conv(c) => {
                let xin = gather(g, &codes, c.x);
                let res = c.residual.map(|(r, _)| gather(g, &codes, r));
                let (q, f) = conv_host(c, &xin, g.images[c.x].pad_code(), res.as_ref());
                if c.int8_out {
                    codes[c.y] = q;
                    pre[c.y] = Some(f);
                } else if g.outputs.is_empty() && i + 1 == g.ops.len() {
                    out = f;
                } else {
                    fp32[c.y] = Some(f);
                }
            }
            Op::Pool(p) => {
                let xin = gather(g, &codes, p.x);
                let pad = if p.kind == PoolKind::Max { -128 } else { g.images[p.x].pad_code() };
                codes[p.y] = Some(pool_host(p, &xin, pad));
            }
            Op::Attention(_) => return unsupported("attention in the CNN host emulator (use dxcc-sim)"),
            Op::Requant(r) => {
                codes[r.y] = Some(requant_host(r, &gather(g, &codes, r.x)));
            }
            Op::Resize(r) => {
                codes[r.y] = Some(resize_host(&gather(g, &codes, r.x)));
            }
        }
    }
    // [h][w][n] -> NCHW
    let o = g.output();
    let mut y = vec![0f32; out.len()];
    if !out.is_empty() {
        for p in 0..o.pixels() {
            for ch in 0..o.c {
                y[ch * o.pixels() + p] = out[p * o.c + ch];
            }
        }
    }
    Ok(Trace { codes, pre, fp32, out: y })
}

/// Codes of an INT8 image stored as blocks `[cp / 64][h w][64]` from the start of `b`.
pub fn from_blocks(b: &[i8], im: &Image) -> Codes {
    let px = im.pixels();
    let mut v = vec![0i8; px * im.c];
    for p in 0..px {
        for ch in 0..im.c {
            v[p * im.c + ch] = b[(ch / LANES) * px * LANES + p * LANES + ch % LANES];
        }
    }
    Codes { h: im.h, w: im.w, c: im.c, v }
}

/// The codes of image i: its own, or those of the images stored inside it at their channels
/// (64 per block; channels no part covers read 0).
fn gather(g: &CnnGraph, codes: &[Option<Codes>], i: usize) -> Codes {
    let parts = g.children(i);
    if parts.is_empty() {
        return codes[i].clone().unwrap_or_else(|| panic!("image {i} read before it is written"));
    }
    let im = &g.images[i];
    let px = im.pixels();
    let mut v = vec![0i8; px * im.c];
    for ch in parts {
        let k = gather(g, codes, ch);
        let lane0 = g.images[ch].parent.unwrap().1 as usize / px * LANES;
        for p in 0..px {
            for j in 0..k.c.min(im.c - lane0) {
                v[p * im.c + lane0 + j] = k.v[p * k.c + j];
            }
        }
    }
    Codes { h: im.h, w: im.w, c: im.c, v }
}

/// Nearest-neighbour upsampling by two.
pub fn resize_host(x: &Codes) -> Codes {
    let (h, w) = (2 * x.h, 2 * x.w);
    let mut v = vec![0i8; h * w * x.c];
    for y in 0..h {
        for xx in 0..w {
            let s = ((y / 2) * x.w + xx / 2) * x.c;
            v[(y * w + xx) * x.c..(y * w + xx + 1) * x.c].copy_from_slice(&x.v[s..s + x.c]);
        }
    }
    Codes { h, w, c: x.c, v }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_command_index_overflow() {
        let spec = ConvSpec { c: 2048, n: 2048, h: 1, w: 265000, k: 3, s: 1, depthwise: false };
        let im = Image { c: spec.c, h: 1, w: spec.w, scale: 1.0, zp: 0.0, ..Default::default() };
        let mut op = conv_of(0, 1, spec, None);
        if let Op::Conv(c) = &mut op {
            c.int8_out = false;
        }
        let g = graph(vec![im.clone(), im], vec![op]);
        let err = compile(&g).unwrap_err();
        assert!(matches!(&err, TargetError::Unsupported { what, .. } if what.contains("commands")), "{err}");
    }

    fn codes(h: usize, w: usize, c: usize, v: Vec<i8>) -> Codes {
        Codes { h, w, c, v }
    }

    /// FP24 products and sums round once from the exact value, ties to even: 1.5071564 (product
    /// of an FP24 scale and a rounded accumulator, a hair above the midpoint of two FP24 values)
    /// rounds up, where rounding its f32 value again would round to the even neighbour below.
    #[test]
    fn fp24_operations_round_once() {
        assert_eq!(r24(1.0 + 3.0 / 65536.0), 1.0 + 4.0 / 65536.0);
        assert_eq!(r24(1.0 + 1.0 / 65536.0), 1.0);
        assert_eq!(r24(-(1.0 + 3.0 / 65536.0)), -(1.0 + 4.0 / 65536.0));
        // a hair above a tie: once-rounded goes up; f32 first lands on the tie and goes down
        let x = 1.0 + 1.0 / 65536.0 + 1.0 / (1u64 << 40) as f64;
        assert_eq!(r24(x), 1.0 + 2.0 / 65536.0);
        assert_eq!(r15(x as f32), 1.0);
        assert_eq!(add24(1.5, -1.25), 0.25);
        assert_eq!(mul24(3.0, 0.5), 1.5);
    }

    #[test]
    fn fp24_has_no_denormals() {
        let min = f32::MIN_POSITIVE;
        let same = |x: f32, want: f32| assert_eq!(x.to_bits(), want.to_bits(), "{x:e} instead of {want:e}");
        // operands read as zeros of their sign
        same(flush24(0.5 * min), 0.0);
        same(flush24(-0.5 * min), -0.0);
        same(mul24(0.5 * min, 1e30), 0.0);
        same(mul24(-0.5 * min, 1e30), -0.0);
        same(add24(-0.5 * min, -0.0), -0.0);
        same(add24(-0.5 * min, 0.0), 0.0);
        same(add24(-0.5 * min, 4.0 * min), 4.0 * min);
        // a sum of normal values keeps its sign, a product does not
        same(add24(1.5 * min, -min), 0.0);
        same(add24(min, -1.5 * min), -0.0);
        same(mul24(min, 0.5), 0.0);
        same(mul24(-min, 0.5), 0.0);
        // also where FP32 has no value left for the product
        same(mul24(-1e-30, 1e-30), 0.0);
        same(mul24(1e-30, -1e-30), 0.0);
        same(mul24(-min, min), 0.0);
        // the smallest sum
        let ulp = min / 32768.0;
        same(add24(min, -(min + ulp)), -0.0);
        same(add24(min + ulp, -min), 0.0);
        // a true zero is no underflow
        same(mul24(0.0, -1.0), -0.0);
        // the limit itself stays, also when only rounding reaches it
        same(mul24(-min, 1.0), -min);
        let step = 1.0 / 32768.0;
        same(mul24(min * (1.0 + step), 1.0 - step), min);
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

    /// Nearest upsampling repeats each pixel 2x2; a concatenation reads its parts at their
    /// 64-channel blocks.
    #[test]
    fn upsampling_and_concatenation_parts() {
        let r = resize_host(&codes(1, 2, 1, vec![3, -4]));
        assert_eq!((r.h, r.w, r.v.clone()), (2, 4, vec![3, 3, -4, -4, 3, 3, -4, -4]));
        let im = |c: usize, parent: Option<(usize, u32)>| Image { c, h: 1, w: 2, scale: 1.0, parent, ..Default::default() };
        let g = CnnGraph {
            images: vec![im(16, None), im(80, None), im(16, Some((1, 0))), im(16, Some((1, 2)))],
            inv: 1.0,
            off: 0.0,
            ops: Vec::new(),
            rgb: false,
            im2col: None,
            resident: false,
            bytes_in: false,
            outputs: Vec::new(),
        };
        let mut k: Vec<Option<Codes>> = vec![None; 4];
        k[2] = Some(codes(1, 2, 16, (0..32).map(|i| i as i8).collect()));
        k[3] = Some(codes(1, 2, 16, (0..32).map(|i| -(i as i8)).collect()));
        let c = gather(&g, &k, 1);
        assert_eq!((c.c, c.v[5], c.v[64 + 5], c.v[20], c.v[80 + 64 + 3]), (80, 5, -5, 0, -19));
    }

    /// Upsampling 40 x 40 x 128 to 80 x 80 needs five banks per PE in one command: two passes of
    /// 10 input rows per PE, two alternating bank sets (input, output of each PE), as DEEPX's
    /// compiler runs YOLO11n's 80 x 80 upsampling [R]; 20 x 20 x 256 stays one command.
    #[test]
    fn upsampling_passes() {
        let im = |c: usize, h: usize| Image { c, h, w: h, scale: 1.0, zp: 0.0, ..Default::default() };
        assert_eq!(resize_passes(&im(256, 20)).unwrap().len(), 1);
        let p = resize_passes(&im(128, 40)).unwrap();
        assert_eq!(
            p.iter().map(|q| (q.in_rows, q.out_rows, q.banks)).collect::<Vec<_>>(),
            vec![([(0, 10), (20, 30)], [(0, 20), (40, 60)], [0, 1, 3, 4]), ([(10, 20), (30, 40)], [(20, 40), (60, 80)], [6, 7, 9, 10]),]
        );
    }

    /// An FP32 graph output of 80 channels: a prefetch command fetches the full group and the
    /// convolution the partial one (16 channels, word 125 `0x841`) behind it [R].
    #[test]
    fn fp32_output_with_a_partial_group() {
        let im = |c: usize| Image { c, h: 8, w: 8, scale: 1.0, zp: 0.0, ..Default::default() };
        let mut head = conv_of(1, 2, ConvSpec { c: 64, n: 80, h: 8, w: 8, k: 1, s: 1, depthwise: false }, None);
        if let Op::Conv(c) = &mut head {
            c.int8_out = false;
        }
        let mut g = graph(
            vec![im(64), im(64), Image { fp32: true, ..im(80) }],
            vec![conv_of(0, 1, ConvSpec { c: 64, n: 64, h: 8, w: 8, k: 1, s: 1, depthwise: false }, None), head],
        );
        g.resident = false;
        g.outputs = vec![2];
        let cmds = words(&compile(&g).unwrap());
        let layer = |c: &Command| c.high(2);
        let head: Vec<&Command> = cmds.iter().filter(|c| layer(c) == 4).collect();
        assert_eq!(head[0].get(0), 0, "prefetch first");
        let conv = head.iter().find(|c| c.get(0) == crate::m1a::CLS_LINEAR).unwrap();
        assert_eq!(conv.get(125), 0x841);
    }

    /// The device truncates breakpoints to FP24: 0.4 becomes 0.39999390, which opens the next segment.
    #[test]
    fn table_breakpoints_are_fp24() {
        let mut t = Pwl { breaks: [100.0; 15], slope: [0.0; 16], icpt: [2.0; 16] };
        (t.breaks[0], t.icpt[0]) = (0.4, 1.0);
        let edge = t15(0.4);
        assert!(edge < 0.4);
        assert_eq!(pwl(&t, edge), 2.0);
        assert_eq!(pwl(&t, f32::from_bits(edge.to_bits() - 0x100)), 1.0);
    }

    /// A residual after a table activation adds to the table's output (word 13 0x4000).
    #[test]
    fn residual_after_the_activation() {
        let spec = ConvSpec { c: 16, n: 16, h: 1, w: 1, k: 1, s: 1, depthwise: false };
        let t = Pwl { breaks: [100.0; 15], slope: [0.5; 16], icpt: [0.0; 16] };
        let mut c = Conv {
            x: 0,
            y: 1,
            spec,
            q: vec![0; 256],
            scale: vec![1.0; 16],
            bias: vec![-8.0; 16],
            act: ConvAct::Table(t),
            residual: Some((2, 1.0)),
            post_add: true,
            int8_out: true,
            gap: false,
        };
        let r = codes(1, 1, 16, vec![6; 16]);
        let (y, _) = conv_host(&c, &codes(1, 1, 16, vec![0; 16]), 0, Some(&r));
        assert_eq!(y.unwrap().v[0], 2); // 0.5 * -8 + 6
        c.post_add = false;
        let (y, _) = conv_host(&c, &codes(1, 1, 16, vec![0; 16]), 0, Some(&r));
        assert_eq!(y.unwrap().v[0], -1); // 0.5 * (-8 + 6)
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
            post_add: false,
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

    /// The patch image of a 3x3 stride-2 stem: lane `(ky 3 + kx) 3 + color`, the pad code outside.
    #[test]
    fn im2col_patches_and_formatter_rows() {
        let ic = Im2col { h: 4, w: 4, k: 3, s: 2, pad: 1 };
        let x: Vec<i8> = (0..48).map(|i| i as i8).collect();
        let p = im2col_host(&ic, &x, -7);
        assert_eq!((p.h, p.w, p.c), (2, 2, 27));
        // output pixel (1, 1) reads rows 1..4 and columns 1..4: tap (0, 0) is input (1, 1)
        let px = &p.v[3 * 27..4 * 27];
        assert_eq!(&px[0..3], &x[(4 + 1) * 3..(4 + 1) * 3 + 3]);
        // output pixel (0, 0): tap (0, 0) is above the image
        assert_eq!(&p.v[0..3], &[-7, -7, -7]);
        // rows per formatter command as in DEEPX's compiles of 640 x 480 and 7x7 stems [R]
        let yolo = Im2col { h: 480, w: 640, k: 3, s: 2, pad: 1 };
        assert_eq!(formatter_rows(&yolo).unwrap(), vec![18, 17, 17, 17, 17, 17, 17]);
        let r50 = Im2col { h: 224, w: 224, k: 7, s: 2, pad: 3 };
        assert_eq!((r50.pitch(), r50.lanes()), (704, 192));
        assert_eq!(formatter_rows(&r50).unwrap(), vec![14; 4]);
        assert_eq!(split_rows(320, 136), vec![107, 107, 106]);
    }

    fn conv_of(x: usize, y: usize, spec: ConvSpec, residual: Option<usize>) -> Op {
        let row = spec.c * spec.k * spec.k;
        Op::Conv(Box::new(Conv {
            x,
            y,
            spec,
            q: vec![1; spec.n * row],
            scale: vec![1.0; spec.n],
            bias: vec![0.0; spec.n],
            act: ConvAct::None,
            residual: residual.map(|r| (r, 1.0)),
            post_add: false,
            int8_out: true,
            gap: false,
        }))
    }

    /// A bottleneck on 14 x 14: with residency the middle images stay in SRAM (no store or load
    /// between the convolutions) and the 3x3 input gets its two halo copies; the host model is
    /// unchanged.
    #[test]
    fn resident_bottleneck() {
        let im = |c: usize| Image { c, h: 14, w: 14, scale: 1.0, zp: 0.0, ..Default::default() };
        let s1 = |c: usize, n: usize, k: usize| ConvSpec { c, n, h: 14, w: 14, k, s: 1, depthwise: false };
        let mut last = conv_of(4, 5, s1(256, 64, 1), None);
        if let Op::Conv(c) = &mut last {
            c.int8_out = false;
        }
        let mut g = CnnGraph {
            images: vec![im(256), im(64), im(64), im(256), im(256), Image { fp32: true, ..im(64) }],
            inv: 1.0,
            off: 0.0,
            ops: vec![conv_of(0, 1, s1(256, 64, 1), None), conv_of(1, 2, s1(64, 64, 3), None), conv_of(2, 3, s1(64, 256, 1), None)],
            rgb: false,
            bytes_in: false,
            im2col: None,
            resident: false,
            outputs: Vec::new(),
        };
        // image 3 plus the input as the residual, then an FP32 tail
        if let Op::Conv(c) = &mut g.ops[2] {
            c.residual = Some((0, 1.0));
            c.y = 4;
        }
        g.images[3] = im(256);
        g.ops.push(last);
        let plain = compile(&g).unwrap();
        g.resident = true;
        let res = compile(&g).unwrap();
        let classes = |n: &NpuGraph| -> Vec<u32> {
            let cmds = dxcc_command::decode(&n.rmap).unwrap();
            cmds.iter().map(|c| c.get(0)).collect()
        };
        let (a, b) = (classes(&plain), classes(&res));
        let stores = |v: &[u32]| v.iter().filter(|&&c| c == crate::m1a::CLS_STORE_INPUT).count();
        let copies = b.iter().filter(|&&c| c == 0).count();
        assert!(stores(&b) < stores(&a), "{a:x?} / {b:x?}");
        assert_eq!(copies, 2, "{b:x?}");
        let x: Vec<f32> = (0..256 * 196).map(|i| ((i * 7919) % 255) as f32 / 255.0 - 0.5).collect();
        let mut gp = g.clone();
        gp.resident = false;
        assert_eq!(emulate(&g, &x).unwrap(), emulate(&gp, &x).unwrap());
    }

    fn graph(images: Vec<Image>, ops: Vec<Op>) -> CnnGraph {
        CnnGraph { images, inv: 1.0, off: 0.0, ops, rgb: false, bytes_in: false, im2col: None, resident: true, outputs: Vec::new() }
    }

    fn words(n: &NpuGraph) -> Vec<Command> {
        dxcc_command::decode(&n.rmap).unwrap()
    }

    fn check(n: &NpuGraph) -> Vec<String> {
        let size = |m: &str| n.memory.iter().find(|x| x.name == m).unwrap().size as u64;
        let r = crate::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
        crate::m1a_check::check(&words(n), &r)
    }

    /// Partial weight groups that count one bank more than their bytes, in every kind of plan: one
    /// command, passes over rows, images kept in SRAM and a fused pair. No image lies in that bank.
    #[test]
    fn partial_weight_groups_in_every_plan() {
        let im = |c: usize, h: usize, w: usize| Image { c, h, w, scale: 1.0, zp: 0.0, ..Default::default() };
        let sp = |c: usize, n: usize, h: usize, w: usize, k: usize, s: usize| ConvSpec { c, n, h, w, k, s, depthwise: false };
        let tail = |x: usize, y: usize, s: ConvSpec| {
            let mut last = conv_of(x, y, s, None);
            if let Op::Conv(c) = &mut last {
                c.int8_out = false;
            }
            last
        };
        let two = |n: usize, h: usize, w: usize| {
            let (a, b) = (h / 2, w / 2);
            let ops = vec![conv_of(0, 1, sp(512, n, h, w, 3, 2), None), tail(1, 2, sp(n, 64, a, b, 1, 1))];
            graph(vec![im(512, h, w), im(n, a, b), Image { fp32: true, ..im(64, a, b) }], ops)
        };
        let partial = |c: &Command| c.get(130) != 0 && c.get(125) >> 11 & 7 != 0;
        for n in [80, 96, 112] {
            for (h, w) in [(32, 40), (64, 80)] {
                let mut g = two(n, h, w);
                for resident in [false, true] {
                    g.resident = resident;
                    let out = compile(&g).unwrap();
                    assert!(words(&out).iter().any(partial));
                    assert_eq!(check(&out), Vec::<String>::new(), "{n} outputs, {h} x {w}, resident {resident}");
                }
            }
        }
        // the 96 outputs and their input stay in SRAM
        let g = graph(
            vec![im(64, 14, 14), im(512, 14, 14), im(96, 14, 14), Image { fp32: true, ..im(64, 14, 14) }],
            vec![
                conv_of(0, 1, sp(64, 512, 14, 14, 1, 1), None),
                conv_of(1, 2, sp(512, 96, 14, 14, 3, 1), None),
                tail(2, 3, sp(96, 64, 14, 14, 1, 1)),
            ],
        );
        let out = compile(&g).unwrap();
        assert!(words(&out).iter().all(|c| !partial(c) || c.get(139) == 0));
        assert!(!words(&out).iter().any(|c| c.high(2) > 3 && c.get(0) == crate::m1a::CLS_STORE_INPUT), "resident");
        assert_eq!(check(&out), Vec::<String>::new());
        // a fused pair: the expanded image passes through an SRAM buffer
        let g = graph(
            vec![im(64, 56, 56), im(512, 56, 56), im(96, 28, 28), Image { fp32: true, ..im(64, 28, 28) }],
            vec![
                conv_of(0, 1, sp(64, 512, 56, 56, 1, 1), None),
                conv_of(1, 2, sp(512, 96, 56, 56, 3, 2), None),
                tail(2, 3, sp(96, 64, 28, 28, 1, 1)),
            ],
        );
        let banks_of = |g: &CnnGraph| fused_pair(g, 0, &[None, None, None, None], &[3]).expect("fused").rw(g).wb;
        assert_eq!(banks_of(&g), 1 + 5);
        let out = compile(&g).unwrap();
        assert!(words(&out).iter().filter(|c| c.get(0) == CLS_CONV_INT8 && matches!(c.high(2), 3 | 4)).count() >= 4, "in passes");
        assert_eq!(check(&out), Vec::<String>::new());
        // the partial group in the first of the pair: the second one's weights start behind all of it
        let g = graph(
            vec![im(448, 56, 56), im(288, 56, 56), im(64, 28, 28), Image { fp32: true, ..im(64, 28, 28) }],
            vec![
                conv_of(0, 1, sp(448, 288, 56, 56, 1, 1), None),
                conv_of(1, 2, sp(288, 64, 56, 56, 3, 2), None),
                tail(2, 3, sp(64, 64, 28, 28, 1, 1)),
            ],
        );
        assert_eq!(banks_of(&g), 2 + 2);
        let out = compile(&g).unwrap();
        assert_eq!(check(&out), Vec::<String>::new());
        let cmds = words(&out);
        let second: Vec<&Command> = cmds.iter().filter(|c| c.get(0) == CLS_CONV_INT8 && c.high(2) == 4).collect();
        assert!(second.len() >= 2, "in passes");
        assert!(second.iter().all(|c| c.get(120) >> 8 & 0xFF == 2));
    }

    /// A residual block on 56 x 56 x 256 whose residual image is not read afterwards: the
    /// result takes the residual's banks (word 120: output bank = residual bank) and nothing of
    /// the block goes to DRAM.
    #[test]
    fn residual_result_in_place() {
        let im = |c: usize| Image { c, h: 56, w: 56, scale: 1.0, zp: 0.0, ..Default::default() };
        let s1 = |c: usize, n: usize, k: usize| ConvSpec { c, n, h: 56, w: 56, k, s: 1, depthwise: false };
        let mut last = conv_of(4, 5, s1(256, 64, 1), None);
        if let Op::Conv(c) = &mut last {
            c.int8_out = false;
        }
        let g = graph(
            vec![im(64), im(256), im(64), im(64), im(256), Image { fp32: true, ..im(64) }, im(64)],
            vec![
                conv_of(0, 1, s1(64, 256, 1), None),
                conv_of(1, 6, s1(256, 64, 1), None),
                conv_of(6, 2, s1(64, 64, 3), None),
                conv_of(2, 4, s1(64, 256, 1), Some(1)),
                last,
            ],
        );
        let cmds = words(&compile(&g).unwrap());
        let layer = |c: &Command| c.high(2);
        // layers 3.. are the four INT8 convolutions: no store and no load among them
        let block: Vec<&Command> = cmds.iter().filter(|c| (4..=6).contains(&layer(c))).collect();
        assert!(block.iter().all(|c| c.get(0) != crate::m1a::CLS_STORE_INPUT && c.get(134) >> 28 != 0xC), "{block:x?}");
        let res = cmds.iter().find(|c| c.get(0) == CLS_CONV_INT8 && layer(c) == 6).unwrap();
        for w in [120, 205] {
            assert_eq!(res.get(w) >> 24, (res.get(w) >> 16) & 0xFF, "word {w}: {:x}", res.get(w));
        }
    }

    /// A 1x1 expansion on 112 x 112 whose result does not fit SRAM, read by a 3x3 stride-2
    /// depthwise layer: the two run in alternating passes through an SRAM buffer (the expanded
    /// image never goes to DRAM), each pass of the first reading its rows of the resident input
    /// at an offset and each pass of the second writing its rows of the resident result at one;
    /// the host model does not change.
    #[test]
    fn fused_expansion_and_depthwise_passes() {
        let im = |c: usize, h: usize| Image { c, h, w: h, scale: 1.0, zp: 0.0, ..Default::default() };
        let sp = |c: usize, n: usize, h: usize, k: usize, s: usize, dw: bool| ConvSpec { c, n, h, w: h, k, s, depthwise: dw };
        let mut dw = conv_of(2, 3, sp(96, 96, 112, 3, 2, true), None);
        if let Op::Conv(c) = &mut dw {
            c.q = vec![1; 96 * 9];
        }
        let mut last = conv_of(3, 4, sp(96, 64, 56, 1, 1, false), None);
        if let Op::Conv(c) = &mut last {
            c.int8_out = false;
        }
        let g = graph(
            vec![im(64, 112), im(16, 112), im(96, 112), im(96, 56), Image { fp32: true, ..im(64, 56) }],
            vec![conv_of(0, 1, sp(64, 16, 112, 1, 1, false), None), conv_of(1, 2, sp(16, 96, 112, 1, 1, false), None), dw, last],
        );
        let cmds = words(&compile(&g).unwrap());
        let layer = |c: &Command| c.high(2);
        let seq: Vec<u32> = cmds.iter().filter(|c| c.get(0) == CLS_CONV_INT8 && matches!(layer(c), 4 | 5)).map(layer).collect();
        assert!(seq.len() >= 4 && seq.chunks(2).all(|p| p == [4, 5]), "{seq:?}");
        assert!(cmds.iter().filter(|c| matches!(layer(c), 3..=5)).all(|c| c.get(0) != crate::m1a::CLS_STORE_INPUT && c.get(139) == 0));
        // later passes read the resident input and write the resident result at an offset
        let passes: Vec<&Command> = cmds.iter().filter(|c| c.get(0) == CLS_CONV_INT8 && matches!(layer(c), 4 | 5)).collect();
        assert!(passes[2].get(103) > 0 && passes[2].get(188) > 0 && passes[3].get(104) > 0 && passes[3].get(189) > 0);
        let x: Vec<f32> = (0..64 * 112 * 112usize).map(|i| ((i * 7919) % 255) as f32 / 255.0 - 0.5).collect();
        let mut gp = g.clone();
        gp.resident = false;
        assert_eq!(emulate(&g, &x).unwrap(), emulate(&gp, &x).unwrap());
    }

    #[test]
    fn the_second_half_pads_only_the_rows_above_the_image() {
        let im2 = Image { c: 64, h: 2, w: 2, scale: 1.0, zp: 0.0, ..Default::default() };
        let p1 = Pool { x: 0, y: 1, kind: PoolKind::Max, k: 5, s: 1, p: 2 };
        let pp1 = pool_plan(&im2, &p1).unwrap();
        let cmd1 = pool_command(&pp1, &p1, 3, 0, -128);
        assert_eq!(cmd1.get(185) & 0x3F, 1, "PE1 top pad for 2x2 k=5 s=1 p=2");
    }

    #[test]
    fn im2col_refuses_widths_the_word_cannot_hold() {
        let im = |c: usize, h: usize, w: usize| Image { c, h, w, scale: 1.0, zp: 0.0, ..Default::default() };
        let mut stem = conv_of(0, 1, ConvSpec { c: 3, n: 64, h: 96, w: 98, k: 3, s: 2, depthwise: false }, None);
        if let Op::Conv(c) = &mut stem {
            c.int8_out = false;
        }
        let mut g = CnnGraph {
            images: vec![im(3, 96, 98), Image { fp32: true, ..im(64, 48, 49) }],
            inv: 1.0,
            off: -128.0,
            ops: vec![stem],
            rgb: true,
            bytes_in: false,
            im2col: None,
            resident: false,
            outputs: Vec::new(),
        };
        assert!(!im2col_stem(&mut g), "im2col_stem must reject width 98 whose RGB row bytes are not a multiple of 4");

        let mut patch_conv = conv_of(0, 1, ConvSpec { c: 27, n: 64, h: 48, w: 49, k: 1, s: 1, depthwise: false }, None);
        if let Op::Conv(c) = &mut patch_conv {
            c.int8_out = false;
        }
        let direct = CnnGraph {
            images: vec![im(27, 48, 49), Image { fp32: true, ..im(64, 48, 49) }],
            inv: 1.0,
            off: -128.0,
            ops: vec![patch_conv],
            rgb: true,
            bytes_in: false,
            im2col: Some(Im2col { h: 96, w: 98, k: 3, s: 2, pad: 1 }),
            resident: false,
            outputs: Vec::new(),
        };
        assert!(compile(&direct).is_err(), "compile must reject Im2col width 98 instead of truncating word 77");
    }

    #[test]
    fn byte_input_shapes_are_checked() {
        let im = |c: usize, h: usize, w: usize| Image { c, h, w, scale: 1.0, zp: 0.0, ..Default::default() };
        let mut conv = conv_of(1, 2, ConvSpec { c: 64, n: 64, h: 2, w: 2, k: 1, s: 1, depthwise: false }, None);
        if let Op::Conv(c) = &mut conv {
            c.int8_out = false;
        }
        let g = CnnGraph {
            images: vec![im(64, 1, 4), Image { parent: Some((0, 0)), ..im(64, 2, 2) }, Image { fp32: true, ..im(64, 2, 2) }],
            inv: 1.0,
            off: -128.0,
            ops: vec![conv],
            rgb: false,
            bytes_in: true,
            im2col: None,
            resident: false,
            outputs: Vec::new(),
        };
        if let Ok(out) = compile(&g) {
            let encoded_bytes: usize = out.input.shape_encoded.iter().product();
            assert_eq!(encoded_bytes, out.input.size, "bytes_in input.shape_encoded disagrees with input.size");
            let mut stored_units = 0u32;
            for c in words(&out).iter().filter(|c| c.high(2) == 0) {
                for w in [139, 224] {
                    if c.get(w) != 0 {
                        stored_units += (c.high(w) & 0x3FFF) * c.low(w);
                    }
                }
            }
            assert_eq!(stored_units, 4, "bytes_in must convert all 4 input units");
        }
    }

    #[test]
    fn input_conversion_stays_in_sram() {
        let im = |c: usize, h: usize, w: usize| Image { c, h, w, scale: 1.0, zp: 0.0, ..Default::default() };
        let mut tail = conv_of(1, 2, ConvSpec { c: 64, n: 64, h: 1, w: 2048, k: 1, s: 1, depthwise: false }, None);
        if let Op::Conv(c) = &mut tail {
            c.int8_out = false;
        }
        let g = graph(
            vec![im(64, 2, 4096), im(64, 1, 2048), Image { fp32: true, ..im(64, 1, 2048) }],
            vec![conv_of(0, 1, ConvSpec { c: 64, n: 64, h: 2, w: 4096, k: 1, s: 2, depthwise: false }, None), tail],
        );
        match compile(&g) {
            Ok(out) => assert_eq!(check(&out), Vec::<String>::new()),
            Err(TargetError::Unsupported { .. }) => {}
            Err(e) => panic!("unexpected error: {e}"),
        }
    }

    #[test]
    fn temporal_steps_drain_and_set_reload_bit() {
        let im = |c: usize, w: usize| Image { c, h: 1, w, scale: 1.0, zp: 0.0, ..Default::default() };
        let spec = ConvSpec { c: 1024, n: 128, h: 1, w: 260, k: 3, s: 2, depthwise: false };
        let mut conv = conv_of(0, 1, spec, None);
        if let Op::Conv(c) = &mut conv {
            c.int8_out = false;
        }
        let g = graph(vec![im(1024, 260), Image { fp32: true, ..im(128, 130) }], vec![conv]);
        let out = compile(&g).unwrap();
        assert_eq!(check(&out), Vec::<String>::new());
        let cmds = words(&out);
        assert_eq!(crate::m1a_check::unverified(&cmds), Vec::<String>::new());

        let layer_cmds: Vec<_> = cmds.iter().filter(|c| c.high(2) == 3).collect();
        // 2 channel tiles x 2 column tiles = 4 computes, each followed by a standalone store.
        assert_eq!(layer_cmds.len(), 8);
        for pair in layer_cmds.as_chunks::<2>().0 {
            assert_eq!(pair[0].get(0), crate::m1a::CLS_LINEAR);
            assert_eq!(pair[0].get(139), 0, "temporal step must not attach previous store");
            assert_eq!(pair[1].get(0), crate::m1a::CLS_STORE);
        }
        // Intermediate stores have w125 = 0; final closing store has w125 = 2.
        assert_eq!(layer_cmds[1].get(125), 0);
        assert_eq!(layer_cmds[3].get(125), 0);
        assert_eq!(layer_cmds[5].get(125), 0);
        assert_eq!(layer_cmds[7].get(125), 2);
        // Step 1 precedes tile 2's weight/scale reload (step 2) and must set w125 bit 2 (0x4).
        assert_eq!(layer_cmds[0].get(125), 0x41);
        assert_eq!(layer_cmds[2].get(125), 0x05);
        assert_eq!(layer_cmds[4].get(125), 0x41);
        assert_eq!(layer_cmds[6].get(125), 0x01);
    }
}
