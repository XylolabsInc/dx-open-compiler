// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! One convolution layer on M1A: 1x1 and 3x3 kernels (padding k/2), stride 1 or 2, the output
//! rows split evenly between the two processing elements, which share the weights.
//!
//! Learned from our reference compiles (tools/oracle/vision_refs.py) the same way as the linear
//! lowering: four commands (input conversion, store of the INT8 input, the convolution, the store
//! of both halves). SRAM: the smaller of {weights, larger input half} goes first; buffers take
//! whole banks.
//!
//! Odd output row counts with 64 outputs and a 3x3 kernel run on one processing element.
//!
//! 16, 32 or 48 outputs compute 64 lanes into a scratch area and copy the valid channels out.
//!
//! Not yet: odd output rows with more outputs (a channel split) or a 1x1 kernel, other output
//! widths below 64, 3-channel inputs, depthwise kernels, images large enough to need several passes.

use crate::m1a::{BANK_BYTES, BANK_UNITS, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, LANES, banks, ceil_div};
use crate::{ConvData, ConvSpec, MemRegion, NpuGraph, TargetError, TensorLayout, Unpacked};
use dxcc_command::{Command, encode};

const BASE: u32 = 0x400_0000;
/// A convolution (or pooling) command whose result is requantized to INT8 for the next layer.
pub const CLS_CONV_INT8: u32 = 0x808;
/// Largest number of FP32 output pixels per processing element in a single pass (one bank).
const MAX_PIXELS: usize = 512;

fn unsupported<T>(what: impl Into<String>) -> Result<T, TargetError> {
    Err(TargetError::Unsupported { target: "M1A", what: what.into() })
}

/// Shapes, row ranges and SRAM placement of one layer.
#[derive(Clone, Debug)]
pub struct ConvPlan {
    pub spec: ConvSpec,
    /// input channels as stored (a multiple of 64)
    pub cp: usize,
    pub pad: usize,
    pub ho: usize,
    pub wo: usize,
    /// output rows [start, end) of each processing element
    pub out_rows: [(usize, usize); 2],
    /// input rows [start, end) each processing element reads
    pub in_rows: [(usize, usize); 2],
    pub weight_bank: usize,
    pub in_bank: [usize; 2],
    pub out_bank: [usize; 2],
    /// bank of each PE's residual operand (graphs with a fused addition)
    pub res_bank: [usize; 2],
    /// Both PEs compute every output row, PE0 the first `chans[0]` output channels and PE1 the rest
    /// (odd row counts with 128 or more outputs); PE1 then has its own weights at `weight_bank1`.
    pub chan_split: bool,
    pub chans: [usize; 2],
    pub weight_bank1: usize,
    /// banks taken by the FP32 input while it is converted
    pub stage_banks: usize,
}

impl ConvPlan {
    pub fn k_bytes(&self) -> usize {
        let s = self.spec;
        if s.depthwise { s.k * s.k } else { s.c * s.k * s.k }
    }
    /// Input channels each filter reads.
    pub fn c_filter(&self) -> usize {
        if self.spec.depthwise { 1 } else { self.spec.c }
    }
    pub fn weight_bytes(&self) -> usize {
        8 * self.spec.n + self.k_bytes() * self.spec.n
    }
    pub fn input_bytes(&self) -> usize {
        4 * self.spec.h * self.spec.w * self.cp
    }
    pub fn out_fp32_bytes(&self) -> usize {
        4 * self.ho * self.wo * self.spec.n
    }
    pub fn output_arena_bytes(&self) -> usize {
        let scratch = if self.compact() { 4 * LANES * self.ho * self.wo } else { 0 };
        self.out_fp32_bytes() + self.spec.h * self.spec.w * self.cp + scratch
    }
    /// Fewer than 64 outputs: both halves go to a 64-lane FP32 scratch area and an elementwise
    /// command copies the valid channels to the output (as for narrow linear layers).
    pub fn compact(&self) -> bool {
        self.spec.n < LANES
    }
    /// Output lanes the convolution computes.
    pub fn lanes(&self) -> usize {
        self.spec.n.max(LANES)
    }
    /// Where the scratch area starts in the output region, in 64-byte units.
    fn scratch_units(&self) -> u32 {
        (self.ho * self.wo * self.spec.n / 16 + self.spec.h * self.spec.w * self.cp / LANES) as u32
    }
    /// One processing element computes every output row (odd row counts).
    pub fn single(&self) -> bool {
        self.out_rows[1].1 == 0
    }
    /// Output channels as stored in an INT8 result (a multiple of 64).
    pub fn cp_out(&self) -> usize {
        ceil_div(self.spec.n, LANES) * LANES
    }
    pub fn pixels(&self, pe: usize) -> usize {
        (self.out_rows[pe].1 - self.out_rows[pe].0) * self.wo
    }
    pub fn in_pixels(&self, pe: usize) -> usize {
        (self.in_rows[pe].1 - self.in_rows[pe].0) * self.spec.w
    }
}

pub fn conv_plan(spec: ConvSpec) -> Result<ConvPlan, TargetError> {
    conv_plan_with(spec, false, false)
}

/// The part of a plan the input conversion and its store use (an image of c channels).
pub fn input_plan(c: usize, h: usize, w: usize) -> Result<ConvPlan, TargetError> {
    if c < 16 || !c.is_multiple_of(16) {
        return unsupported(format!("{c} input channels"));
    }
    let cp = ceil_div(c, LANES) * LANES;
    if 4 * h * w * cp > 16 * BANK_BYTES {
        return unsupported("input images larger than 16 SRAM banks (several conversion passes)");
    }
    Ok(ConvPlan {
        spec: ConvSpec { c, n: LANES, h, w, k: 1, s: 1, depthwise: false },
        cp,
        pad: 0,
        ho: h,
        wo: w,
        out_rows: [(0, h), (0, 0)],
        in_rows: [(0, h), (0, 0)],
        weight_bank: 0,
        in_bank: [0; 2],
        out_bank: [0; 2],
        res_bank: [0x3F; 2],
        chan_split: false,
        chans: [LANES, 0],
        weight_bank1: 0x3F,
        stage_banks: banks(4 * h * w * cp),
    })
}

/// The plan of a convolution; `residual` reserves a bank per PE for an operand added to the result.
/// An INT8 result takes a quarter of the SRAM of an FP32 one, so `int8_out` plans larger passes.
pub fn conv_plan_with(spec: ConvSpec, residual: bool, int8_out: bool) -> Result<ConvPlan, TargetError> {
    let ConvSpec { c, n, h, w, k, s, depthwise } = spec;
    if depthwise && (n != c || k != 3 || n < LANES) {
        return unsupported("depthwise convolutions other than 3x3, one filter per channel, 64 or more channels");
    }
    if !(k == 1 || k == 3) || !(s == 1 || s == 2) {
        return unsupported(format!("{k}x{k} kernels with stride {s}"));
    }
    if c < 16 || !c.is_multiple_of(16) || (c > 256 && !int8_out) {
        return unsupported(format!("{c} input channels"));
    }
    if !(n.is_multiple_of(LANES) || n.is_multiple_of(16) && n < LANES) || (n > 256 && !int8_out) {
        return unsupported(format!("{n} output channels (16, 32, 48 or multiples of 64; up to 256 with an FP32 result)"));
    }
    let pad = k / 2;
    let ho = (h + 2 * pad - k) / s + 1;
    let wo = (w + 2 * pad - k) / s + 1;
    let units = ceil_div(n, LANES);
    // odd row counts: 128 or more outputs split their channels between the PEs, fewer run on PE0
    let chan_split = ho % 2 != 0 && units >= 2 && !depthwise;
    let single = ho % 2 != 0 && !chan_split;
    if h < 2 || (single && (n > LANES || depthwise && !(k == 3 && n == LANES))) || (chan_split && residual) {
        return unsupported(format!("{ho} output rows with {n} outputs and a {k}x{k} kernel"));
    }
    let chans = if chan_split { [units.div_ceil(2) * LANES, n - units.div_ceil(2) * LANES] } else { [n, 0] };
    let half = ho / 2;
    let out_rows = if chan_split {
        [(0, ho), (0, ho)]
    } else if single {
        [(0, ho), (0, 0)]
    } else {
        [(0, half), (half, ho)]
    };
    let rows = |(a, b): (usize, usize)| {
        let lo = (a * s).saturating_sub(pad);
        let hi = ((b - 1) * s + k - pad).min(h);
        (lo, hi)
    };
    let in_rows = if single || chan_split { [rows(out_rows[0]), (0, 0)] } else { [rows(out_rows[0]), rows(out_rows[1])] };
    let cp = ceil_div(c, LANES) * LANES;
    let mut p = ConvPlan {
        spec,
        cp,
        pad,
        ho,
        wo,
        out_rows,
        in_rows,
        weight_bank: 0,
        in_bank: [0; 2],
        out_bank: [0; 2],
        res_bank: [0x3F; 2],
        chan_split,
        chans,
        weight_bank1: 0x3F,
        stage_banks: banks(4 * h * w * cp),
    };
    if !int8_out && p.pixels(0) > MAX_PIXELS {
        return unsupported(format!("{} output pixels per processing element (several passes)", p.pixels(0)));
    }
    let insz = (0..2).map(|i| p.in_pixels(i) * cp).max().unwrap();
    if chan_split {
        // input, PE0's output and weights, then PE1's output and weights [R]
        let wb0 = banks(p.k_bytes() * chans[0]);
        p.in_bank = [0, 0x3F];
        p.out_bank = [1, 2 + wb0];
        p.weight_bank = 2;
        p.weight_bank1 = 3 + wb0;
        let ob = |ch: usize| banks(p.pixels(0) * ch * if int8_out { 1 } else { 4 });
        let top = p.weight_bank1 + banks(p.k_bytes() * chans[1]);
        if insz > BANK_BYTES || ob(chans[0]) > 1 || top > crate::m1a::SRAM_BANKS {
            return unsupported("a channel split whose buffers do not fit (output-channel tiles)");
        }
        return Ok(p);
    }
    let wb = banks(p.weight_bytes());
    // the weights (at 64 lanes even when fewer outputs are valid) go first unless they are larger
    // than the larger PE input (fit to 447 reference convolutions, 2 exceptions with 16-channel inputs)
    let wsram = p.k_bytes() * p.lanes();
    // one PE: the weights go first unless they exceed twice its input (fit to 30 single-PE references)
    if single && wsram <= 2 * insz {
        p.weight_bank = 0;
        p.in_bank = [wb, 0];
        p.out_bank = [wb + 1, 0];
    } else if single {
        p.in_bank = [0, 0];
        p.out_bank = [1, 0];
        p.weight_bank = 2;
    } else if wsram > insz && residual {
        p.in_bank = [0, 1];
        p.out_bank[0] = 2;
        p.res_bank[0] = 3;
        p.weight_bank = 4;
        p.out_bank[1] = 4 + wb;
        p.res_bank[1] = 5 + wb;
    } else if wsram > insz {
        p.in_bank = [0, 1];
        p.out_bank[0] = 2;
        p.weight_bank = 3;
        p.out_bank[1] = 3 + wb;
    } else if residual {
        return unsupported("a fused addition when the weights are placed before the inputs");
    } else {
        p.weight_bank = 0;
        p.in_bank[0] = wb;
        p.out_bank[0] = wb + 1;
        p.in_bank[1] = wb + 2;
        p.out_bank[1] = wb + 3;
    }
    let outsz = p.pixels(0) * p.lanes();
    let top = p.out_bank[1].max(p.weight_bank + wb).max(if residual { p.res_bank[1] } else { 0 });
    if insz > BANK_BYTES || outsz > BANK_BYTES || top + banks(outsz) > crate::m1a::SRAM_BANKS {
        return unsupported("buffers larger than one SRAM bank");
    }
    Ok(p)
}

fn sram(bank: usize) -> u32 {
    BASE + bank as u32 * BANK_UNITS
}

pub fn input_convert(p: &ConvPlan, inv: f32, off: f32) -> Command {
    let ConvSpec { c, h, w, .. } = p.spec;
    let (px, cp) = ((h * w) as u32, p.cp as u32);
    let mut x = Command::default();
    let set = |x: &mut Command, i: usize, v: u32| x.set(i, v);
    set(&mut x, 0, CLS_INPUT_CONVERT);
    set(&mut x, 1, if c % LANES == 0 { 0x4040_2000 } else { 0x4000_0000 });
    set(&mut x, 2, 0x1_0000);
    set(&mut x, 13, 0x60_0088);
    set(&mut x, 14, 0x7F);
    set(&mut x, 15, 0xFFFF_FF80);
    x.set_f32(17, inv);
    x.set_f32(18, off);
    set(&mut x, 83, (px << 6) | 1);
    set(&mut x, 85, ((px * cp / 16) << 16) | 4);
    set(&mut x, 86, ((cp / 16) << 16) | px);
    set(&mut x, 87, 0x4_0000);
    set(&mut x, 92, 0x8001_0004);
    set(&mut x, 94, (cp << 16) | cp);
    set(&mut x, 95, (px << 16) | 1);
    set(&mut x, 96, px);
    set(&mut x, 97, ((c as u32) << 16) | px);
    set(&mut x, 98, 0x1_0000);
    set(&mut x, 101, 0x21);
    set(&mut x, 102, 0x41_0000);
    set(&mut x, 113, 0x2000_0000);
    set(&mut x, 116, px * cp / 64);
    set(&mut x, 118, 0x1E00);
    set(&mut x, 119, 0x4000_0001);
    set(&mut x, 120, 0x3F00_3F00 | ((p.stage_banks as u32) << 16));
    set(&mut x, 125, 1);
    set(&mut x, 134, 0x4001_0000 | (px * cp / 16));
    set(&mut x, 135, px * cp / 16);
    set(&mut x, 137, px * cp / 16);
    set(&mut x, 138, BASE);
    for (i, v) in
        [(168, 1), (170, 0x1_0001), (171, 1), (172, 1), (173, 0x1_0000), (177, 0x1_0004), (187, 0x41_0000), (198, 0x4000_0001), (200, 1)]
    {
        set(&mut x, i, v);
    }
    set(&mut x, 201, px * cp / 64);
    set(&mut x, 205, 0x3F3F_3F3F);
    set(&mut x, 210, 1);
    x
}

fn store_input(p: &ConvPlan) -> Command {
    store_input_at(p, (p.ho * p.wo * p.spec.n / 16) as u32)
}

/// Store of the converted INT8 input image at `at` (units of the OUTPUT region).
pub fn store_input_at(p: &ConvPlan, at: u32) -> Command {
    let ConvSpec { h, w, .. } = p.spec;
    let (px, cp) = ((h * w) as u32, p.cp as u32);
    let mut x = Command::default();
    x.set(0, CLS_STORE_INPUT);
    x.set(2, 0x1_0001);
    x.set(94, cp << 16);
    x.set(120, 0x3F3F_3F3F);
    x.set(125, 2);
    x.set(139, 0x4001_0000 | (px * cp / 64));
    x.set(140, px * cp / 64);
    x.set(141, at);
    x.set(142, px * cp / 64);
    x.set(143, sram(p.stage_banks));
    x.set(205, 0x3F3F_3F3F);
    x
}

/// Word 1. A 1x1 kernel batches pixels; with an INT8 result DEEPX's compiler batches only 16-channel
/// inputs with 64 outputs, by 4 (the other INT8-result 1x1 layers of our references do not batch).
/// A fused addition into more than 64 outputs batches by 4 as well (a DX-M1 stalled on such a
/// layer without batching, S23).
fn mode_for(p: &ConvPlan, int8_out: bool, residual: bool) -> u32 {
    if p.chan_split {
        return 0x2000_0800;
    }
    if p.single() && p.spec.k == 1 && !p.spec.depthwise && !int8_out {
        // one PE, 1x1: 64-channel inputs batch by 4 [R]
        return 0x2000_0800 | if p.spec.c == LANES { 0x0040_2000 } else { 0 };
    }
    if int8_out && p.spec.k == 1 && !p.spec.depthwise && !p.single() {
        let batch = (p.spec.c == 16 && p.spec.n == LANES) || (residual && p.cp_out() > LANES);
        return 0x2000_0200 | if batch { 0x0040_2000 } else { 0 };
    }
    let ConvSpec { c, k, depthwise, .. } = p.spec;
    if depthwise {
        // per-channel filters always batch pixels: 4 on one PE, else 8 for tiny halves, else 6
        let f = if p.single() {
            4
        } else if p.pixels(0) <= 4 {
            8
        } else {
            6
        };
        return 0x2000_2000 | if p.single() { 0 } else { 0x200 } | (f << 20);
    }
    if p.single() {
        return 0x2000_0800;
    }
    let mut m = 0x2000_0200;
    if k == 1 {
        let cap = (512 / c).min(16);
        let f = cap.min(ceil_div(p.pixels(0) * 16, c));
        if f >= 4 {
            m |= 0x2000 | ((f as u32) << 20);
        }
    }
    m
}

/// What a convolution command does after the multiply in a graph of several layers.
#[derive(Clone, Debug, PartialEq)]
pub enum ConvAct {
    None,
    /// max(y, floor) in the output's code domain (word 19/20)
    Relu {
        floor: f32,
    },
    /// min(max(y, floor), ceil) in the output's code domain (words 19/20 and 23)
    Relu6 {
        floor: f32,
        ceil: f32,
    },
    /// a 16-segment table applied to y (word 13 0x1000, words 24-70)
    Table(crate::m1a_graph::Pwl),
}

/// Placement and options of one convolution command inside a graph (`compile_conv` uses
/// [`ConvIo::single`]): DRAM positions in 64-byte units of the OUTPUT region, weight-section
/// positions, the output form and what is fused after the multiply.
#[derive(Clone, Debug, PartialEq)]
pub struct ConvIo {
    pub layer: u32,
    /// INT8 input, blocks `[cp / 64][h w][64]`
    pub input_at: u32,
    /// INT8 output (blocks of 64 channels) or FP32 output (`[pixels][lanes]`)
    pub out_at: u32,
    pub int8_out: bool,
    /// INT8 code the input is padded with (its zero point)
    pub pad_code: i8,
    pub weight_src: u32,
    pub scale_src: u32,
    pub bias_src: u32,
    pub act: ConvAct,
    /// INT8 tensor added to the result (same layout as an INT8 output) and its multiplier (word 21)
    pub residual: Option<(u32, f32)>,
}

impl ConvIo {
    /// The single-layer graph of [`compile_conv`]: INT8 input stored after the FP32 output.
    pub fn single(p: &ConvPlan) -> ConvIo {
        let n = p.spec.n;
        ConvIo {
            layer: 3,
            input_at: (p.ho * p.wo * n / 16) as u32,
            out_at: 0,
            int8_out: false,
            pad_code: -1,
            weight_src: (n / 8) as u32,
            scale_src: 0,
            bias_src: (n / 16) as u32,
            act: ConvAct::None,
            residual: None,
        }
    }
}

/// Word 13 of a convolution command [R] (FORMAT.md section 4d).
fn conv_op_bits(p: &ConvPlan, io: &ConvIo) -> u32 {
    let mut v = 0x1_0280;
    v |= match io.act {
        ConvAct::None => 0,
        ConvAct::Relu { .. } => 0x400,
        ConvAct::Relu6 { .. } => 0xC00,
        ConvAct::Table(_) => 0x1000,
    };
    if io.residual.is_some() {
        v |= 0x6000;
    }
    if io.int8_out {
        v |= if io.residual.is_some() || p.single() { 0x8 } else { 0x10E };
        if p.compact() && !p.single() {
            v |= 1;
        }
    }
    v
}

fn convolution(p: &ConvPlan) -> Command {
    conv_command(p, &ConvIo::single(p))
}

/// One convolution command (class `0x2008`, or `0x808` with an INT8 result).
pub fn conv_command(p: &ConvPlan, io: &ConvIo) -> Command {
    let ConvSpec { c, n, h, w, k, s, .. } = p.spec;
    let (n32, c32, k32, s32) = (n as u32, c as u32, k as u32, s as u32);
    let nl = p.lanes() as u32;
    let mut x = Command::default();
    x.set(0, if io.int8_out { CLS_CONV_INT8 } else { CLS_LINEAR });
    x.set(1, mode_for(p, io.int8_out, io.residual.is_some()));
    x.set_halves(2, io.layer, 0);
    x.set(13, conv_op_bits(p, io));
    if io.int8_out {
        x.set(14, 0x7F);
        x.set(15, 0xFFFF_FF80);
    }
    let pe1_requant = io.int8_out && io.residual.is_none() && !p.single();
    match &io.act {
        ConvAct::None => {}
        // word 20 holds the floor; word 19 repeats it when PE1 requantizes through the second
        // scale memories (two PEs, INT8 result, no addition) [R]
        ConvAct::Relu { floor } => {
            x.set_f32(19, if pe1_requant { *floor } else { 0.0 });
            x.set_f32(20, *floor);
        }
        ConvAct::Relu6 { floor, ceil } => {
            x.set_f32(19, if pe1_requant { *floor } else { 0.0 });
            x.set_f32(20, *floor);
            x.set_f32(23, *ceil);
        }
        ConvAct::Table(t) => t.write(&mut x),
    }
    if let Some((_, m)) = io.residual {
        x.set_f32(21, m);
    }
    x.set(125, if p.compact() { 0x41 | ((n32 / 16) << 11) } else { 0x41 });
    x.set(130, 0x4001);
    let n0 = if p.chan_split { p.chans[0] } else { n };
    let kq = (p.c_filter() * k * k * n0 / LANES) as u32;
    x.set(131, (kq << 16) | kq);
    if p.chan_split {
        // PE1 fetches the weights of its own output channels
        let kq1 = (p.c_filter() * k * k * p.chans[1] / LANES) as u32;
        x.set(215, 0x4001);
        x.set(216, (kq1 << 16) | kq1);
        x.set(217, io.weight_src + kq);
        x.set(218, sram(p.weight_bank1));
    }
    x.set(132, io.weight_src);
    x.set(133, sram(p.weight_bank));
    x.set(136, io.input_at);
    let load = |x: &mut Command, at: usize, ch: u32, first: u32, mem: u32| {
        x.set(at, 0x2000_0000 | ((ch / 32) << 16) | if ch < 32 { 0xC000 } else { 0x4000 } | (ch / 16));
        x.set(at + 1, 0x1100_0000 | ((ch / 16) << 12) | (ch / 16));
        x.set(at + 2, io.scale_src + first / 16);
        x.set(at + 3, mem);
        x.set(at + 4, io.bias_src + first / 16);
        x.set(at + 5, mem + 0x400_0000);
    };
    let fp32_split = p.chan_split && !io.int8_out;
    load(&mut x, 144, if fp32_split { n32 } else { n0 as u32 }, 0, 0x800_0000);
    if fp32_split {
        x.set(192, (n0 / 32) as u32);
        x.set(193, (n0 / 32) as u32);
    }
    if io.int8_out && io.residual.is_none() && !p.single() {
        // PE1's scales and biases, into the next two scale memories (its own channels when split)
        let (ch, first) = if p.chan_split { (p.chans[1] as u32, n0 as u32) } else { (n32, 0) };
        load(&mut x, 150, ch, first, 0x1000_0000);
    }
    let res_bank = |pe: usize| if io.residual.is_some() { p.res_bank[pe] as u32 } else { 0x3F };
    x.set(120, (res_bank(0) << 24) | ((p.out_bank[0] as u32) << 16) | ((p.weight_bank as u32) << 8) | p.in_bank[0] as u32);
    let chunk = if p.spec.depthwise {
        1
    } else if c == 16 {
        16
    } else {
        32
    };
    let pes = if p.single() { 1 } else { 2 };
    if p.single() {
        x.set(177, 0x8001_0000);
        x.set(179, nl << 16);
        x.set(187, 0x41_0000);
        x.set(205, 0x3F3F_3F3F);
    } else if p.chan_split {
        x.set(205, (0x3F << 24) | ((p.out_bank[1] as u32) << 16) | ((p.weight_bank1 as u32) << 8) | 0x3F);
        x.set(210, 0x41);
    } else {
        x.set(205, (res_bank(1) << 24) | ((p.out_bank[1] as u32) << 16) | (0x3F << 8) | p.in_bank[1] as u32);
        x.set(210, 1);
    }
    for pe in 0..pes {
        let o = 85 * pe;
        let (a, b) = p.out_rows[pe];
        let (ra, rb) = p.in_rows[pe];
        let px = p.pixels(pe);
        let inpx = p.in_pixels(pe) as u32;
        let r = (px - 1) % chunk + 1;
        let px32 = px as u32;
        let nlp = if p.chan_split { p.chans[pe] as u32 } else { nl };
        let (ra, rb) = if p.chan_split { p.in_rows[0] } else { (ra, rb) };
        x.set(83 + o, px32 * 64);
        x.set(92 + o, if p.spec.depthwise { 0x8001_0101 } else { 0x8100_0100 | ((px.min(chunk) as u32) << 16) });
        x.set(93 + o, ((r as u32) << 26) | (px - r) as u32);
        x.set(94 + o, (nl << 16) | nlp);
        x.set(95 + o, (((b - a) as u32) << 16) | p.wo as u32);
        x.set(96 + o, px32);
        x.set(97 + o, (c32 << 16) | (rb - ra) as u32);
        x.set(98 + o, ((w as u32) << 16) | nlp);
        x.set(99 + o, ((p.c_filter() as u32) << 16) | (k32 << 11) | (k32 << 6));
        if k > 1 {
            let top = a * s < p.pad;
            let bottom = (b - 1) * s + k > h + p.pad;
            let right = (p.wo - 1) * s + k > w + p.pad;
            let pd = p.pad as u32;
            x.set(
                100 + o,
                ((io.pad_code as u8 as u32) << 24)
                    | if right { pd << 18 } else { 0 }
                    | (pd << 12)
                    | if top { pd } else { 0 }
                    | if bottom { pd << 6 } else { 0 },
            );
        }
        x.set(101 + o, ((2 * s32) << 4) | s32);
        x.set(102 + o, 0x41_0000);
        if io.int8_out {
            x.set(113 + o, 0x2000_0000);
            x.set(116 + o, px32 * nlp.div_ceil(LANES as u32));
            x.set(118 + o, 0x1E00);
        } else {
            x.set(113 + o, if n == LANES { 0x2000_0004 } else { 0x4000_0004 });
            x.set(114 + o, nlp / 16);
            x.set(115 + o, if n != LANES { px32 * 4 } else { 0 });
            x.set(116 + o, if n != LANES { 0x4_0000 } else { 0 } | (px32 * nlp / 16));
            x.set(118 + o, 0x1E04);
        }
        x.set(119 + o, (1u32 << 30) / p.wo as u32 + 1);
        let mut blocks = (p.cp / LANES) as u32;
        let mut inpx = inpx;
        let mut stride = if p.cp > LANES { (inpx * blocks).min((h * w) as u32) } else { inpx };
        if (rb - ra) == h && blocks > 1 && io.residual.is_none() {
            // a PE that reads every row loads all blocks as one run [R]
            inpx *= blocks;
            stride = inpx;
            blocks = 1;
        }
        let in_at = io.input_at + (p.in_rows[pe].0 * w) as u32;
        if let Some((res_at, _)) = io.residual {
            // the convolution input moves to the second-operand load; the main load reads the
            // residual over this PE's output pixels
            let opx = px32;
            let ostride = if p.cp_out() > LANES { (opx * (p.cp_out() / LANES) as u32).min((p.ho * p.wo) as u32) } else { opx };
            x.set(126 + o, (0x0300 | blocks) << 16 | inpx);
            x.set(127 + o, stride);
            x.set(128 + o, in_at);
            x.set(129 + o, sram(p.in_bank[pe]));
            x.set(134 + o, 0xC000_0000 | (((p.cp_out() / LANES) as u32) << 16) | opx);
            x.set(135 + o, ostride);
            x.set(136 + o, res_at + (p.out_rows[pe].0 * p.wo) as u32);
            x.set(137 + o, opx);
            x.set(138 + o, sram(p.res_bank[pe]));
        } else if pe == 1 && p.chan_split {
            // PE1 reads PE0's copy of the input
        } else {
            x.set(134 + o, 0xC000_0000 | (blocks << 16) | inpx);
            x.set(135 + o, stride);
            if pe == 1 {
                x.set(221, in_at);
            }
            x.set(137 + o, inpx);
            x.set(138 + o, sram(p.in_bank[pe]));
        }
    }
    x
}

/// Store of a convolution's INT8 result (class `0x800`): each PE's output rows, one segment per
/// block of 64 channels, blocks `ho wo` pixels apart.
pub fn store_int8(p: &ConvPlan, layer: u32, out_at: u32) -> Command {
    let blocks = (p.cp_out() / LANES) as u32;
    let opx = (p.ho * p.wo) as u32;
    let mut x = Command::default();
    x.set(0, CLS_STORE_INPUT);
    x.set_halves(2, layer, 0);
    x.set(94, (p.cp_out() as u32) << 16);
    x.set(120, 0x3F3F_3F3F);
    x.set(125, 2);
    x.set(205, 0x3F3F_3F3F);
    let pes = if p.single() { 1 } else { 2 };
    if !p.single() {
        x.set(179, (p.cp_out() as u32) << 16);
        x.set(210, 2);
    }
    for pe in 0..pes {
        let o = 85 * pe;
        let px = p.pixels(pe) as u32;
        let (blocks, first) = if p.chan_split {
            ((p.chans[pe] / LANES) as u32, if pe == 1 { (p.chans[0] / LANES) as u32 * opx } else { 0 })
        } else {
            (blocks, (p.out_rows[pe].0 * p.wo) as u32)
        };
        let (blocks, px) = if px == opx && blocks > 1 { (1, px * blocks) } else { (blocks, px) };
        x.set(139 + o, ((0x4000 | blocks) << 16) | px);
        x.set(140 + o, if blocks > 1 { opx } else { px });
        x.set(141 + o, out_at + first);
        x.set(142 + o, px);
        x.set(143 + o, sram(p.out_bank[pe]));
    }
    x
}

fn store_output(p: &ConvPlan) -> Command {
    // DRAM destination of each half (units): the output, or the scratch area when compacting
    let base = if p.compact() { p.scratch_units() } else { 0 };
    store_f32(p, 3, base)
}

/// Store of a convolution's FP32 result (class `0x2000`), PE0's rows then PE1's at `out_at`.
pub fn store_f32(p: &ConvPlan, layer: u32, out_at: u32) -> Command {
    let n = p.lanes() as u32;
    if p.chan_split {
        // each PE writes its channels of every pixel row: px segments, rows of n FP32 apart
        let px = (p.ho * p.wo) as u32;
        let mut x = Command::default();
        x.set(0, CLS_STORE);
        x.set_halves(2, layer, 0);
        x.set(94, n << 16);
        x.set(179, n << 16);
        x.set(120, 0x3F3F_3F3F);
        x.set(205, 0x3F3F_3F3F);
        x.set(125, 2);
        x.set(210, 2);
        for pe in 0..2 {
            let o = 85 * pe;
            let ch = p.chans[pe] as u32;
            x.set(139 + o, ((0x4000 | px) << 16) | (ch / 16));
            x.set(140 + o, n / 16);
            x.set(141 + o, out_at + if pe == 1 { p.chans[0] as u32 / 16 } else { 0 });
            x.set(142 + o, ch / 16);
            x.set(143 + o, sram(p.out_bank[pe]));
        }
        return x;
    }
    let size = |pe: usize| (p.pixels(pe) as u32) * n / 16;
    let base = out_at;
    let mut x = Command::default();
    x.set(0, CLS_STORE);
    x.set_halves(2, layer, 0);
    x.set(94, n << 16);
    x.set(120, 0x3F3F_3F3F);
    x.set(125, 2);
    x.set(139, 0x4001_0000 | size(0));
    x.set(140, size(0));
    x.set(141, base);
    x.set(142, size(0));
    x.set(143, sram(p.out_bank[0]));
    x.set(205, 0x3F3F_3F3F);
    if !p.single() {
        x.set(179, n << 16);
        x.set(210, 2);
        x.set(224, 0x4001_0000 | size(1));
        x.set(225, size(1));
        x.set(226, base + size(0));
        x.set(227, size(1));
        x.set(228, sram(p.out_bank[1]));
    }
    x
}

/// Copy the valid channels of the 64-lane scratch area to the output (multiply by 1.0).
fn compact_copy(p: &ConvPlan) -> Command {
    let n = p.spec.n as u32;
    let po = (p.ho * p.wo) as u32;
    let mut x = Command::default();
    for (i, v) in [
        (0, crate::m1a::CLS_ELEMENTWISE),
        (1, 0x4000_0000),
        (2, 0x5_0004),
        (13, 0x80),
        (83, 1),
        (85, ((po * n / 16) << 16) | (n / 16)),
        (86, 0x4_0000 | po),
        (92, 0x8001_0004),
        (94, (LANES as u32) << 16),
        (102, 0x41_0000),
        (116, po * n / 16),
        (118, 4),
        (120, 0x3F01_3F00),
        (125, 1),
        (134, 0xC001_0000 | (po * 4)),
        (135, po * 4),
        (136, p.scratch_units()),
        (137, po * 4),
        (138, BASE),
        (168, 1),
        (170, 0x1_0001),
        (171, 1),
        (172, 1),
        (173, 0x1_0000),
        (177, 0x1_0004),
        (187, 0x41_0000),
        (198, 0x4000_0001),
        (200, 1),
        (201, po * n / 16),
        (205, 0x3F3F_3F3F),
        (210, 1),
    ] {
        x.set(i, v);
    }
    x.set_f32(17, 1.0);
    x
}

fn compact_store(p: &ConvPlan) -> Command {
    let size = (p.ho * p.wo * p.spec.n / 16) as u32;
    let mut x = Command::default();
    for (i, v) in [
        (0, CLS_STORE),
        (2, 0x5_0005),
        (94, (LANES as u32) << 16),
        (120, 0x3F3F_3F3F),
        (125, 2),
        (139, 0x4001_0000 | size),
        (140, size),
        (142, size),
        (143, sram(1)),
        (205, 0x3F3F_3F3F),
    ] {
        x.set(i, v);
    }
    x
}

/// Weights as the linear layers store them: FP32 prefix scales and biases, then per group of 64
/// outputs the K rows (kernel taps outer, input channels inner) of 64 bytes.
pub fn pack_conv_weights(p: &ConvPlan, d: &ConvData) -> Result<Vec<u8>, TargetError> {
    let (n, kk) = (p.spec.n, p.k_bytes());
    if d.q.len() != n * kk || d.scale.len() != n || d.bias.len() != n {
        return Err(TargetError::Invalid(format!("expected q {n}x{kk}, scale and bias of {n}")));
    }
    let mut out = Vec::with_capacity(p.weight_bytes());
    for v in d.scale.iter().chain(d.bias) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for g in 0..ceil_div(n, LANES) {
        let lanes = (n - g * LANES).min(LANES);
        for r in 0..kk {
            for lane in 0..lanes {
                out.push(d.q[(g * LANES + lane) * kk + r] as u8);
            }
        }
    }
    Ok(out)
}

pub fn unpack_conv_weights(p: &ConvPlan, blob: &[u8]) -> Result<Unpacked, TargetError> {
    let (n, kk) = (p.spec.n, p.k_bytes());
    if blob.len() != p.weight_bytes() {
        return Err(TargetError::Invalid(format!("weight section of {} bytes, expected {}", blob.len(), p.weight_bytes())));
    }
    let f = |o: usize| f32::from_le_bytes(blob[o..o + 4].try_into().unwrap());
    let scale = (0..n).map(|i| f(4 * i)).collect();
    let bias = (0..n).map(|i| f(4 * (n + i))).collect();
    let mut q = vec![0i8; n * kk];
    for ch in 0..n {
        let (g, lane) = (ch / LANES, ch % LANES);
        let lanes = (n - g * LANES).min(LANES);
        for r in 0..kk {
            q[ch * kk + r] = blob[8 * n + g * kk * LANES + r * lanes + lane] as i8;
        }
    }
    Ok((q, scale, bias))
}

pub fn compile_conv(spec: ConvSpec, d: &ConvData) -> Result<NpuGraph, TargetError> {
    let p = conv_plan(spec)?;
    let mut cmds = vec![input_convert(&p, d.inv, d.off), store_input(&p), convolution(&p), store_output(&p)];
    if p.compact() {
        cmds.push(compact_copy(&p));
        cmds.push(compact_store(&p));
    }
    for (i, c) in cmds.iter_mut().enumerate() {
        c.set_halves(2, c.high(2), i as u32);
        c.seal();
    }
    let rmap = encode(&mut cmds, false);
    let weight = pack_conv_weights(&p, d)?;
    let ConvSpec { c, n, h, w, .. } = spec;
    Ok(NpuGraph {
        memory: vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: weight.len() },
            MemRegion { name: "INPUT", size: p.input_bytes() },
            MemRegion { name: "OUTPUT", size: p.output_arena_bytes() },
            MemRegion { name: "TEMP", size: 0 },
        ],
        commands: cmds.len(),
        layers: if p.compact() { 7 } else { 4 },
        input: TensorLayout {
            shape_encoded: vec![1, h, w, c],
            align_unit: 64,
            transpose: Some("CHANNEL_FIRST_TO_LAST"),
            size: p.input_bytes(),
            name_encoded: "%arg0",
            region: "INPUT",
            formatted: None,
        },
        output: TensorLayout {
            shape_encoded: vec![1, p.ho, p.wo, n],
            align_unit: if n <= LANES { 16 } else { 64 },
            transpose: Some("CHANNEL_LAST_TO_FIRST"),
            size: p.out_fp32_bytes(),
            name_encoded: if p.compact() { "%12" } else { "%9" },
            region: "OUTPUT",
            formatted: None,
        },
        rmap,
        weight,
        own_lowering: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmds(spec: ConvSpec) -> Vec<Command> {
        let p = conv_plan(spec).unwrap();
        vec![input_convert(&p, 127.498_05, -0.501_937_87), store_input(&p), convolution(&p), store_output(&p)]
    }

    /// Words of two of our reference compiles (3x3 stride 2 on 8x4; 1x1 on 14x14).
    #[test]
    fn command_words_match_reference_compiles() {
        let c = cmds(ConvSpec { c: 64, n: 64, h: 8, w: 4, k: 3, s: 2, depthwise: false });
        let conv = &c[2];
        for (i, v) in [
            (1, 0x2000_0200),
            (95, 0x2_0002),
            (97, 0x40_0004),
            (182, 0x40_0005),
            (100, 0xFF00_1001),
            (185, 0xFF00_1000),
            (101, 0x42),
            (119, 0x2000_0001),
            (120, 0x3F02_0300),
            (205, 0x3F04_3F01),
            (221, 0x2C),
            (131, 0x240_0240),
        ] {
            assert_eq!(conv.get(i), v, "word {i}");
        }
        assert_eq!(c[3].get(228), 0x400_2000);
        let c = cmds(ConvSpec { c: 64, n: 64, h: 14, w: 14, k: 1, s: 1, depthwise: false });
        for (i, v) in [(1, 0x2080_2200), (93, 0x800_0060), (119, 0x492_4925), (120, 0x3F02_0001), (205, 0x3F04_3F03), (133, 0x400_0000)] {
            assert_eq!(c[2].get(i), v, "word {i}");
        }
        assert_eq!(c[0].get(85), 0x310_0004);
    }

    #[test]
    fn refuses_what_is_not_lowered_yet() {
        assert!(conv_plan(ConvSpec { c: 64, n: 64, h: 8, w: 8, k: 5, s: 1, depthwise: false }).is_err());
        assert!(conv_plan(ConvSpec { c: 3, n: 64, h: 8, w: 8, k: 3, s: 1, depthwise: false }).is_err());
        assert!(conv_plan(ConvSpec { c: 64, n: 24, h: 8, w: 8, k: 1, s: 1, depthwise: false }).is_err());
        assert!(conv_plan(ConvSpec { c: 64, n: 64, h: 56, w: 56, k: 3, s: 1, depthwise: false }).is_err());
    }
}
