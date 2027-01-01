// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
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
//! Dense one-row layers can tile both output channels and time. Each time tile loads the
//! input interval reached by its windows, including any overlap with adjacent tiles.

use crate::m1a::{
    BANK_BYTES, BANK_UNITS, BIAS_OFFSET, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, LANES, SCALE_BASES,
    SCALE_CHANNELS_PER_PE, SRAM_BANKS, banks, ceil_div, scale_descriptor,
};
use crate::{ConvData, ConvSpec, MemRegion, NpuGraph, TargetError, TensorLayout, Unpacked};
use dxcc_command::{Command, encode};

const BASE: u32 = 0x400_0000;
/// A convolution (or pooling) command whose result is requantized to INT8 for the next layer.
pub const CLS_CONV_INT8: u32 = 0x808;

fn unsupported<T>(what: impl Into<String>) -> Result<T, TargetError> {
    Err(TargetError::Unsupported { target: "M1A", what: what.into() })
}

/// Shapes, spatial ranges, output channels and SRAM placement of one convolution command.
/// See [`conv_steps`] for the schedules for layers that need more than one command.
#[derive(Clone, Debug)]
pub struct ConvPlan {
    pub spec: ConvSpec,
    /// input channels as stored (a multiple of 64)
    pub cp: usize,
    /// input channels each filter reads: c below 64 channels, else the stored count (the
    /// padding channels get zero weights) [R]
    pub ce: usize,
    pub pad: usize,
    pub ho: usize,
    pub wo: usize,
    /// output rows [start, end) of each processing element in this command
    pub out_rows: [(usize, usize); 2],
    /// input rows [start, end) each processing element reads
    pub in_rows: [(usize, usize); 2],
    /// Column intervals of this command. The full widths remain the DRAM block pitches
    /// for one-row layers, even when only part of a block is in SRAM.
    pub in_cols: (usize, usize),
    pub out_cols: (usize, usize),
    pub weight_bank: usize,
    pub in_bank: [usize; 2],
    pub out_bank: [usize; 2],
    /// bank of each PE's residual operand (graphs with a fused addition)
    pub res_bank: [usize; 2],
    /// Both PEs compute every output row, each its own output channels (odd row counts with 128
    /// or more outputs); PE1 then has its own weights at `weight_bank1`.
    pub chan_split: bool,
    /// output channels each PE computes in this command (a multiple of 64 but for the layer's last
    /// group, which counts its channels rounded up to 16) and the first of them
    pub chans: [usize; 2],
    pub ch0: [usize; 2],
    pub weight_bank1: usize,
    /// banks taken by the FP32 input while it is converted
    pub stage_banks: usize,
    /// this command fetches its weights; later passes over rows reuse them [R]
    pub fetch: bool,
    /// this command loads its input; later output-channel tiles reuse it [R]
    pub load: bool,
    /// a prefetch command (class 0) before this one loads the input, the full 64-channel groups
    /// and the scales; this command fetches the partial group [R]
    pub prefetch: bool,
    /// First channel held by each PE's scale memory and the number of channels loaded.
    pub mem0: [usize; 2],
    pub mem_n: [usize; 2],
    /// First command of the layer or a new set of scales.
    pub first: bool,
    /// a global average pool fused after the convolution: one PE computes every row of its
    /// channels and the result is one pixel [R]
    pub gap: bool,
    /// An odd row count split ceil / floor between the PEs (4 and 3 of 7), each PE with its own
    /// copy of the weights (PE1 fetches through words 215-218) [R].
    pub own_weights: bool,
}

/// Largest weight section of one output-channel tile, both PEs together: a quarter of the 18
/// SRAM banks (fit to our tiled reference compiles) [R].
pub const TILE_WEIGHT_BYTES: usize = SRAM_BANKS * BANK_BYTES / 4;
/// Largest weight section of each PE in a tile when the PEs split the output channels: three
/// banks (fit to the same compiles) [R].
pub const SPLIT_TILE_WEIGHT_BYTES: usize = 3 * BANK_BYTES;

impl ConvPlan {
    /// Weight bytes of one 64-channel group (a depthwise group always takes 64 lanes).
    pub fn k_bytes(&self) -> usize {
        let s = self.spec;
        if s.depthwise { s.k * s.k } else { self.ce * s.k * s.k }
    }
    /// Input channels each filter reads.
    pub fn c_filter(&self) -> usize {
        if self.spec.depthwise { 1 } else { self.ce }
    }
    /// Output channels rounded up to 16 (the weight section and the scales cover these).
    pub fn n16(&self) -> usize {
        self.spec.n.next_multiple_of(16)
    }
    /// Bytes of the single-layer weight section: scales, biases and [`pack_rows`].
    pub fn weight_bytes(&self) -> usize {
        8 * self.spec.n + self.w_bytes(self.n16())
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
    /// Fewer than 64 outputs with an FP32 result: both halves go to a 64-lane FP32 scratch area
    /// and an elementwise command copies the valid channels to the output (as for narrow linear
    /// layers).
    pub fn compact(&self) -> bool {
        self.spec.n < LANES
    }
    /// Output lanes of the layer (its channels rounded up to 64).
    pub fn lanes(&self) -> usize {
        lanes_of(self.spec.n)
    }
    /// Output lanes a PE computes in this command.
    pub fn pe_lanes(&self, pe: usize) -> usize {
        lanes_of(self.chans[pe])
    }
    /// Where the scratch area starts in the output region, in 64-byte units.
    fn scratch_units(&self) -> u32 {
        (self.ho * self.wo * self.spec.n / 16 + self.spec.h * self.spec.w * self.cp / LANES) as u32
    }
    /// One processing element computes every output row (odd row counts).
    pub fn single(&self) -> bool {
        self.out_rows[1].1 == 0 && !self.chan_split
    }
    /// Output channels as stored in an INT8 result (a multiple of 64).
    pub fn cp_out(&self) -> usize {
        ceil_div(self.spec.n, LANES) * LANES
    }
    pub fn pixels(&self, pe: usize) -> usize {
        (self.out_rows[pe].1 - self.out_rows[pe].0) * (self.out_cols.1 - self.out_cols.0)
    }
    pub fn in_pixels(&self, pe: usize) -> usize {
        (self.in_rows[pe].1 - self.in_rows[pe].0) * (self.in_cols.1 - self.in_cols.0)
    }
    fn output_start(&self, pe: usize) -> usize {
        self.out_rows[pe].0 * self.wo + self.out_cols.0
    }
    /// SRAM bytes of a PE's input, output and residual in this command.
    fn in_bytes(&self, pe: usize) -> usize {
        if self.spec.depthwise && self.chan_split {
            return self.in_pixels(pe) * lanes_of(self.chans[pe]);
        }
        self.in_pixels(pe) * self.cp
    }
    fn out_bytes(&self, pe: usize, int8_out: bool) -> usize {
        let px = if self.gap { usize::from(self.pixels(pe) > 0) } else { self.pixels(pe) };
        px * self.pe_lanes(pe) * if int8_out { 1 } else { 4 }
    }
    fn res_bytes(&self, pe: usize) -> usize {
        self.pixels(pe) * self.pe_lanes(pe)
    }
    /// Weight bytes in SRAM of a PE's channels (whole 64-lane groups; the last group of a dense
    /// layer only its channels rounded up to 16).
    pub fn w_bytes(&self, ch: usize) -> usize {
        self.k_bytes() * fetched(self, ch.next_multiple_of(16))
    }

    /// SRAM banks of a PE's weights. A partial last group counts as a whole one: where the
    /// difference reaches another bank, our reference compiles keep images out of that bank (8 layer
    /// forms). With an image there, one test graph hung a DX-M1 and another returned wrong values.
    pub fn w_banks(&self, ch: usize) -> usize {
        banks(self.k_bytes() * lanes_of(ch))
    }
}

fn lanes_of(ch: usize) -> usize {
    ceil_div(ch, LANES).max(1) * LANES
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
    let mut p = blank(ConvSpec { c, n: LANES, h, w, k: 1, s: 1, depthwise: false });
    p.cp = cp;
    p.ce = cp;
    p.ho = h;
    p.wo = w;
    p.out_rows = [(0, h), (0, 0)];
    p.in_rows = [(0, h), (0, 0)];
    p.chans = [LANES, 0];
    p.stage_banks = banks(4 * h * w * cp).min(16);
    Ok(p)
}

/// Rows of the input conversion per command: the whole image when it fits 7 banks as FP32,
/// else the fewest passes of at most 7 banks, of equal row counts (the first ones one row
/// longer), double-buffered [R].
pub fn input_passes(c: usize, h: usize, w: usize) -> Vec<(usize, usize)> {
    let cp = ceil_div(c, LANES) * LANES;
    let row = 4 * w * cp;
    if row * h <= 7 * BANK_BYTES {
        return vec![(0, h)];
    }
    let per = (7 * BANK_BYTES / row).max(1);
    let n = h.div_ceil(per);
    let (base, extra) = (h / n, h % n);
    let mut out = Vec::new();
    let mut a = 0;
    for i in 0..n {
        let r = base + usize::from(i < extra);
        out.push((a, a + r));
        a += r;
    }
    out
}

fn blank(spec: ConvSpec) -> ConvPlan {
    ConvPlan {
        spec,
        cp: 0,
        ce: 0,
        pad: 0,
        ho: 0,
        wo: 0,
        out_rows: [(0, 0); 2],
        in_rows: [(0, 0); 2],
        in_cols: (0, spec.w),
        out_cols: (0, spec.w),
        weight_bank: 0,
        in_bank: [0; 2],
        out_bank: [0; 2],
        res_bank: [0x3F; 2],
        chan_split: false,
        chans: [0; 2],
        ch0: [0; 2],
        weight_bank1: 0x3F,
        stage_banks: 0,
        fetch: true,
        load: true,
        prefetch: false,
        mem0: [0; 2],
        mem_n: [0; 2],
        first: true,
        gap: false,
        own_weights: false,
    }
}

/// Shape checks and the parts of a plan every command of the layer shares.
fn base_plan(spec: ConvSpec, int8_out: bool, gap: bool) -> Result<ConvPlan, TargetError> {
    let ConvSpec { c, n, h, w, k, s, depthwise } = spec;
    if depthwise && (n != c || k != 3) {
        return unsupported("depthwise convolutions other than 3x3 with one filter per channel");
    }
    // a 3-channel image (the formatted RGB input) also takes 5x5 and 7x7 kernels [R]
    let stem = c == 3 && !depthwise;
    if !(k == 1 || k == 3 || stem && (k == 5 || k == 7)) || !(s == 1 || s == 2) {
        return unsupported(format!("{k}x{k} kernels with stride {s}"));
    }
    // the patches of a 3x3 or 7x7 RGB stem formed on the device (27 or 147 lanes) [R]
    let patches = k == 1 && !depthwise && (c == 27 || c == 147);
    if (c < 8 && !stem) || !(c.is_multiple_of(8) || stem || patches) {
        return unsupported(format!("{c} input channels"));
    }
    if n < 8 || !n.is_multiple_of(8) || (!int8_out && !n.is_multiple_of(16)) {
        return unsupported(format!("{n} output channels (an FP32 result takes multiples of 16)"));
    }
    if depthwise && n < LANES && !n.is_multiple_of(16) {
        return unsupported(format!("a depthwise convolution over {n} channels"));
    }
    if h == 0 || w == 0 {
        return unsupported("empty convolution images");
    }
    let pad = k / 2;
    let mut p = blank(spec);
    p.cp = ceil_div(c, LANES) * LANES;
    p.ce = if c < LANES { c } else { p.cp };
    p.pad = pad;
    p.ho = (h + 2 * pad - k) / s + 1;
    p.wo = (w + 2 * pad - k) / s + 1;
    p.out_cols = (0, p.wo);
    p.stage_banks = banks(4 * h * w * p.cp).min(16);
    if h == 1 && !((k == 1 && s == 1) || (k == 3 && !depthwise && !gap && !stem)) {
        return unsupported("images of one row");
    }
    if gap && !int8_out {
        return unsupported("a global average pool with an FP32 result");
    }
    p.gap = gap;
    Ok(p)
}

/// Input rows [start, end) the output rows [a, b) of a plan read (its padding excluded).
pub fn rows_for(p: &ConvPlan, rows: (usize, usize)) -> (usize, usize) {
    input_interval(p, rows, p.spec.h)
}

/// Union of the input windows of [a, b) along one spatial axis, clipped to the image.
fn input_interval(p: &ConvPlan, (a, b): (usize, usize), extent: usize) -> (usize, usize) {
    if b == 0 {
        return (0, 0);
    }
    let lo = (a * p.spec.s).saturating_sub(p.pad);
    let hi = ((b - 1) * p.spec.s + p.spec.k - p.pad).min(extent);
    (lo, hi)
}

/// The plan of a convolution in one command; `residual` reserves a bank per PE for an operand
/// added to the result. An INT8 result takes a quarter of the SRAM of an FP32 one, so `int8_out`
/// plans larger passes.
pub fn conv_plan_with(spec: ConvSpec, residual: bool, int8_out: bool) -> Result<ConvPlan, TargetError> {
    conv_plan_gap(spec, residual, int8_out, false)
}

/// [`conv_plan_with`] with a global average pool fused after the convolution (`gap`).
pub fn conv_plan_gap(spec: ConvSpec, residual: bool, int8_out: bool, gap: bool) -> Result<ConvPlan, TargetError> {
    conv_plan_rows(spec, residual, int8_out, gap, true, false)
}

/// A one-command plan whose PE buffers need not fit four banks: the form a convolution between
/// SRAM-resident images takes, whose banks the graph assigns (DEEPX's compiler runs such layers in
/// one command at its default level) [R].
pub fn conv_plan_resident(spec: ConvSpec, residual: bool, int8_out: bool) -> Result<ConvPlan, TargetError> {
    conv_plan_rows(spec, residual, int8_out, false, false, true)
}

fn conv_plan_rows(spec: ConvSpec, residual: bool, int8_out: bool, gap: bool, allow43: bool, relax: bool) -> Result<ConvPlan, TargetError> {
    let mut p = base_plan(spec, int8_out, gap)?;
    let ConvSpec { n, depthwise, .. } = spec;
    let (ho, n16) = (p.ho, p.n16());
    let units = ceil_div(n, LANES);
    // odd row counts (or a fused average): 128 or more outputs split their channels between the
    // PEs, fewer run on PE0
    let whole = ho % 2 != 0 || gap;
    let chan_split = whole && units >= 2;
    // one full group of 64 dense outputs over an odd row count: rows ceil / floor [R]
    // (inputs of fewer than 64 channels in our references; wider ones mostly stay on one PE)
    let rows43 = allow43 && whole && !gap && !depthwise && !residual && n == LANES && ho >= 3 && p.ce < LANES;
    let single = whole && !chan_split && !rows43;
    if (single && n > LANES) || (chan_split && residual && depthwise) {
        return unsupported(format!("{ho} output rows with {n} outputs and a {k}x{k} kernel", k = spec.k));
    }

    p.chan_split = chan_split;
    if rows43 {
        let top = ho.div_ceil(2);
        p.chans = [n16, n16];
        p.mem_n = p.chans;
        p.out_rows = [(0, top), (top, ho)];
        p.in_rows = [rows_for(&p, p.out_rows[0]), rows_for(&p, p.out_rows[1])];
        p.own_weights = true;
        // both weight copies first when they are no larger than a PE's input, then each PE's
        // input and output; else both inputs, then PE0's output and weights, PE1's output and
        // weights [R]
        let insz = (0..2).map(|i| p.in_bytes(i)).max().unwrap();
        let ib = banks(insz);
        let ob = (0..2).map(|i| banks(p.out_bytes(i, int8_out))).max().unwrap();
        let wb = p.w_banks(n16);
        if p.k_bytes() * p.lanes() <= insz {
            p.weight_bank = 0;
            p.weight_bank1 = wb;
            p.in_bank = [2 * wb, 2 * wb + ib + ob];
            p.out_bank = [2 * wb + ib, 2 * wb + 2 * ib + ob];
        } else {
            p.in_bank = [0, ib];
            p.out_bank = [2 * ib, 2 * ib + ob + wb];
            p.weight_bank = 2 * ib + ob;
            p.weight_bank1 = 2 * ib + 2 * ob + wb;
        }
        if ib + ob > 4 || 2 * (ib + ob + wb) > SRAM_BANKS || p.w_bytes(n16) > TILE_WEIGHT_BYTES {
            return conv_plan_rows(spec, residual, int8_out, gap, false, relax);
        }
        return Ok(p);
    }
    let u0 = units.div_ceil(2) * LANES;
    p.chans = if chan_split {
        [u0, n16 - u0]
    } else if single {
        [n16, 0]
    } else {
        [n16, n16]
    };
    p.ch0 = if chan_split { [0, u0] } else { [0, 0] };
    p.mem0 = p.ch0;
    p.mem_n = p.chans;
    let half = ho / 2;
    p.out_rows = if chan_split {
        [(0, ho), (0, ho)]
    } else if single {
        [(0, ho), (0, 0)]
    } else {
        [(0, half), (half, ho)]
    };
    p.in_rows = if single || chan_split {
        [rows_for(&p, p.out_rows[0]), (0, 0)]
    } else {
        [rows_for(&p, p.out_rows[0]), rows_for(&p, p.out_rows[1])]
    };
    p.check_scale_capacity(residual, int8_out)?;
    p.check_residual_load(residual)?;
    if p.prefetch_needed(chan_split) {
        p.prefetch = true;
    }
    let insz = (0..2).map(|i| p.in_bytes(i)).max().unwrap();
    if chan_split && depthwise {
        // each PE filters its own channels from its own input blocks: both weights, then each
        // PE's input and output [R]
        p.in_rows = [p.in_rows[0], p.in_rows[0]];
        let (wb0, wb1) = (p.w_banks(p.chans[0]), p.w_banks(p.chans[1]));
        let (ib0, ib1) = (banks(p.in_bytes(0)), banks(p.in_bytes(1)));
        let (ob0, ob1) = (banks(p.out_bytes(0, int8_out)), banks(p.out_bytes(1, int8_out)));
        p.weight_bank = 0;
        p.weight_bank1 = wb0;
        p.in_bank = [wb0 + wb1, wb0 + wb1 + ib0 + ob0];
        p.out_bank = [p.in_bank[0] + ib0, p.in_bank[1] + ib1];
        if ib0.max(ob0) > 2 || p.out_bank[1] + ob1 > SRAM_BANKS || !int8_out {
            return unsupported("a depthwise channel split whose buffers do not fit");
        }
        return Ok(p);
    }
    if chan_split {
        // input, PE0's output (residual) and weights, then PE1's output (residual) and
        // weights [R]
        let wb0 = p.w_banks(p.chans[0]);
        let rb = usize::from(residual);
        p.in_bank = [0, 0x3F];
        p.out_bank = [1, 2 + rb + wb0];
        p.weight_bank = 2 + rb;
        p.weight_bank1 = 3 + 2 * rb + wb0;
        if residual {
            p.res_bank = [2, 3 + rb + wb0];
        }
        let top = p.weight_bank1 + p.w_banks(p.chans[1]);
        if insz > BANK_BYTES
            || p.out_bytes(0, int8_out) > BANK_BYTES
            || (residual && p.res_bytes(0) > BANK_BYTES)
            || top > SRAM_BANKS
            || p.w_bytes(p.chans[0]) > SPLIT_TILE_WEIGHT_BYTES
            || mixed_partial(&p, p.chans[1])
        {
            return unsupported("a channel split whose buffers do not fit (output-channel tiles)");
        }
        return Ok(p);
    }
    let wb = p.w_banks(n16);
    let outsz = p.out_bytes(0, int8_out).max(p.out_bytes(1, int8_out));
    let (inb, outb) = (banks(insz), banks(outsz));
    let resb = if residual { banks((0..2).map(|i| p.res_bytes(i)).max().unwrap()) } else { 0 };
    // one command when a PE's buffers fit four banks [R]
    if (inb + outb + resb > 4 && !relax) || p.w_bytes(n16) > TILE_WEIGHT_BYTES {
        return unsupported("buffers larger than two SRAM banks (passes or tiles)");
    }
    // the weights (at 64 lanes even when fewer outputs are valid) go first unless they are larger
    // than the larger PE input (fit to 447 reference convolutions, 2 exceptions with 16-channel inputs)
    let wsram = p.k_bytes() * p.lanes();
    // one PE: the weights go first unless they exceed twice its input (fit to 30 single-PE references)
    if single && wsram <= 2 * insz {
        p.weight_bank = 0;
        p.in_bank = [wb, 0];
        p.out_bank = [wb + inb, 0];
    } else if single {
        p.in_bank = [0, 0];
        p.out_bank = [inb, 0];
        p.weight_bank = inb + outb;
    } else if wsram > insz {
        // both inputs, PE0's output (and residual), the weights, PE1's output (and residual)
        p.in_bank = [0, inb];
        p.out_bank[0] = 2 * inb;
        p.weight_bank = 2 * inb + outb + resb;
        p.out_bank[1] = p.weight_bank + wb;
        if residual {
            p.res_bank = [2 * inb + outb, p.out_bank[1] + outb];
        }
    } else {
        // the weights, then each PE's input, output (and residual)
        let per = inb + outb + resb;
        p.weight_bank = 0;
        p.in_bank = [wb, wb + per];
        p.out_bank = [wb + inb, wb + per + inb];
        if residual {
            p.res_bank = [wb + inb + outb, wb + per + inb + outb];
        }
    }
    let top = p.out_bank[1].max(p.out_bank[0]) + outb;
    let top = top.max(p.weight_bank + wb).max(if residual { p.res_bank[1] + resb } else { 0 });
    if top > SRAM_BANKS && !relax {
        return unsupported("buffers that do not fit SRAM in one command");
    }
    Ok(p)
}

/// Every command of one convolution layer: one when its buffers fit, else output-channel tiles
/// (weights over a quarter of SRAM; the input stays, two sets of output and weight banks
/// alternate) or passes over output rows (large images; the weights stay, two sets of input,
/// output and residual banks alternate), as in our reference compiles [R]. A dense
/// one-row layer can fall back to tiling both output channels and columns.
pub fn conv_steps(spec: ConvSpec, residual: bool, int8_out: bool) -> Result<Vec<ConvPlan>, TargetError> {
    conv_steps_gap(spec, residual, int8_out, false)
}

/// [`conv_steps`] with a global average pool fused after the convolution (`gap`).
pub fn conv_steps_gap(spec: ConvSpec, residual: bool, int8_out: bool, gap: bool) -> Result<Vec<ConvPlan>, TargetError> {
    let one = conv_plan_gap(spec, residual, int8_out, gap);
    if one.is_ok() {
        return one.map(|p| vec![p]);
    }
    let b = base_plan(spec, int8_out, gap)?;
    let units = ceil_div(spec.n, LANES);
    let odd = b.ho % 2 != 0 || gap;
    // tiles because of the weights (or an odd row count), else tiles of at least two groups
    // whose outputs fit a bank when they take no more commands than passes over the rows [R]
    let forced = b.w_bytes(b.n16()) > TILE_WEIGHT_BYTES || (odd && units >= 2);
    let (w_banks, own_banks) = (b.w_banks(b.n16()), banks(b.w_bytes(b.n16())));
    let t = tiles(b.clone(), residual, int8_out, !forced);
    if t.is_err() && spec.h == 1 && !spec.depthwise && !gap {
        return temporal_steps(b, residual, int8_out);
    }
    let r = if odd { unsupported("passes over an odd number of rows") } else { passes(b, residual, int8_out) };
    match (t, r) {
        (Ok(t), Ok(r)) => Ok(if t.len() <= r.len() { t } else { r }),
        (Ok(t), Err(_)) => Ok(t),
        (Err(_), Ok(r)) => Ok(r),
        (Err(_), Err(_)) => match one {
            Err(TargetError::Unsupported { what, .. }) if w_banks > own_banks => unsupported(format!(
                "{what} (a partial last group of 64 channels counts as whole: {w_banks} weight banks, not {own_banks})"
            )),
            one => one.map(|p| vec![p]),
        },
    }
}

/// Keep one dense weight tile on PE0 across all its time steps. With no second PE
/// or second weight copy, even a single group larger than TILE_WEIGHT_BYTES can fit
/// (e.g. 64 x 1280 x 3 x 3 takes six banks). Alternate output buffers so the next
/// command can drain the previous result, including across weight tile boundaries.
fn temporal_steps(mut p: ConvPlan, residual: bool, int8_out: bool) -> Result<Vec<ConvPlan>, TargetError> {
    let ConvSpec { s, k, w, .. } = p.spec;
    const BUFFER: usize = 2 * BANK_BYTES;
    let input_pixels = BUFFER / p.cp;
    if input_pixels < k.min(w) || p.lanes() > u16::MAX as usize || p.cp > u16::MAX as usize {
        return unsupported("a temporal convolution window that does not fit");
    }
    let by_input = if input_pixels >= w { p.wo } else { (input_pixels - k) / s + 1 };
    let groups = (TILE_WEIGHT_BYTES / p.w_bytes(LANES)).clamp(1, SCALE_CHANNELS_PER_PE / LANES);
    // A partial last group has its own fetch descriptor.
    let channels = if p.n16().is_multiple_of(LANES) { (groups * LANES).min(p.lanes()) } else { LANES };
    let out_pixel = channels * if int8_out { 1 } else { 4 };
    let width = by_input.min(BUFFER / out_pixel);
    let wb = p.w_banks(channels);
    let ib = banks(((width - 1) * s + k).min(w) * p.cp);
    let rb = if residual { banks(width * channels) } else { 0 };
    let ob = banks(width * out_pixel);
    if wb + ib + rb + 2 * ob > SRAM_BANKS || (residual && p.cp / LANES > 0x3f) {
        return unsupported("temporal convolution exceeds SRAM or residual load limits");
    }
    p.out_rows[0] = (0, 1);
    p.in_rows[0] = (0, 1);
    p.in_bank[0] = wb;
    if residual {
        p.res_bank[0] = wb + ib;
    }
    let mut steps = Vec::new();
    for first in (0..p.n16()).step_by(channels) {
        let count = channels.min(p.n16() - first);
        p.ch0[0] = first;
        p.chans[0] = count;
        p.mem0 = p.ch0;
        p.mem_n = p.chans;
        for a in (0..p.wo).step_by(width) {
            let b = (a + width).min(p.wo);
            p.out_cols = (a, b);
            p.in_cols = input_interval(&p, p.out_cols, w);
            p.out_bank[0] = wb + ib + rb + (steps.len() % 2) * ob;
            p.first = a == 0;
            p.fetch = p.first;
            steps.push(p.clone());
        }
    }
    Ok(steps)
}

/// Output-channel tiles: the fewest whose weights fit [`TILE_WEIGHT_BYTES`] and whose two bank
/// sets fit SRAM; 64-channel groups spread over the tiles, larger tiles first [R].
fn tiles(b: ConvPlan, residual: bool, int8_out: bool, by_size: bool) -> Result<Vec<ConvPlan>, TargetError> {
    let n16 = b.n16();
    let units = ceil_div(b.spec.n, LANES);
    let chan_split = !b.ho.is_multiple_of(2) || b.gap;
    if b.spec.depthwise || b.prefetch_needed(chan_split) || (b.gap && !chan_split) {
        return unsupported("output-channel tiles of this layer");
    }
    // channels of each PE: halves of the 64-channel groups (PE0 the larger) or all of them
    let pe_units = if chan_split { [units.div_ceil(2), units / 2] } else { [units, 0] };
    let pe_first = [0, pe_units[0] * LANES];
    let pe_end = |pe: usize| if pe == 1 || !chan_split { n16 } else { pe_units[0] * LANES };
    let rows = if chan_split { [(0, b.ho), (0, b.ho)] } else { [(0, b.ho / 2), (b.ho / 2, b.ho)] };
    let mut p = b;
    p.chan_split = chan_split;
    p.out_rows = rows;
    p.in_rows = if chan_split { [rows_for(&p, rows[0]), (0, 0)] } else { [rows_for(&p, rows[0]), rows_for(&p, rows[1])] };
    p.mem0 = if chan_split { pe_first } else { [0, 0] };
    p.mem_n = if chan_split { [pe_units[0] * LANES, n16 - pe_units[0] * LANES] } else { [n16, n16] };
    p.check_scale_capacity(residual, int8_out)?;
    p.check_residual_load(residual)?;
    for t in 2..=units.max(2) {
        let split = |pe: usize| -> Vec<(usize, usize)> {
            let u = pe_units[pe];
            let mut v = Vec::new();
            let mut first = pe_first[pe];
            for i in 0..t.min(u) {
                let cnt = u / t.min(u) + usize::from(i < u % t.min(u));
                let end = (first + cnt * LANES).min(pe_end(pe));
                v.push((first, end - first));
                first += cnt * LANES;
            }
            v
        };
        let pe0 = split(0);
        let pe1 = if chan_split { split(1) } else { pe0.clone() };
        if pe0.len() != t || pe1.len() != t {
            continue;
        }
        if pe0.iter().chain(&pe1).any(|&(_, c)| mixed_partial(&p, c)) {
            continue;
        }
        if by_size && pe0.iter().chain(&pe1).any(|&(_, c)| c < 2 * LANES) {
            break;
        }
        let wmax = |v: &[(usize, usize)]| v.iter().map(|&(_, c)| p.w_bytes(c)).max().unwrap_or(0);
        let (w0, w1) = (wmax(&pe0), if chan_split { wmax(&pe1) } else { 0 });
        if (!chan_split && w0 > TILE_WEIGHT_BYTES) || w0.max(w1) > SPLIT_TILE_WEIGHT_BYTES && chan_split {
            continue;
        }
        let omax = |v: &[(usize, usize)], pe: usize| {
            let mut q = p.clone();
            v.iter()
                .map(|&(_, c)| {
                    q.chans[pe] = c;
                    q.out_bytes(pe, int8_out)
                })
                .max()
                .unwrap_or(0)
        };
        let (ob0, ob1) = (banks(omax(&pe0, 0)), banks(omax(&pe1, 1)));
        if by_size && ob0.max(ob1) > 1 {
            continue;
        }
        let wbanks = |v: &[(usize, usize)]| v.iter().map(|&(_, c)| p.w_banks(c)).max().unwrap_or(0);
        let (wb0, wb1) = (wbanks(&pe0), if chan_split { wbanks(&pe1) } else { 0 });
        let rmax = |v: &[(usize, usize)], pe: usize| {
            let mut q = p.clone();
            v.iter()
                .map(|&(_, c)| {
                    q.chans[pe] = c;
                    q.res_bytes(pe)
                })
                .max()
                .unwrap_or(0)
        };
        let rb = if residual { if p.gap { [banks(rmax(&pe0, 0)), banks(rmax(&pe1, 1))] } else { [ob0, ob1] } } else { [0, 0] };
        let ib = banks((0..2).map(|i| p.in_bytes(i)).max().unwrap());
        if ib > 2 || ob0 > 2 {
            return unsupported("output-channel tiles of an image larger than two banks");
        }
        // banks: the input (one per PE when the rows are split), then per set: PE0's output,
        // residual and weights, PE1's output, residual and weights (shared weights: PE1 none);
        // an FP32 result under a channel split loads the input into each set [R]
        let per_set_in = chan_split && !int8_out;
        let inb = if per_set_in {
            0
        } else if chan_split {
            ib
        } else {
            2 * ib
        };
        let set = if chan_split { ob0 + rb[0] + wb0 + ob1 + rb[1] + wb1 } else { ob0 + rb[0] + wb0 + ob1 + rb[1] };
        let set = set + if per_set_in { ib } else { 0 };
        if inb + 2 * set > SRAM_BANKS {
            continue;
        }
        let mut out = Vec::new();
        for i in 0..t {
            let mut q = p.clone();
            let mut base = inb + (i % 2) * set;
            q.in_bank = if chan_split { [0, 0x3F] } else { [0, ib] };
            if per_set_in {
                q.in_bank = [base, 0x3F];
                base += ib;
            }
            q.out_bank[0] = base;
            q.res_bank = [0x3F; 2];
            if residual {
                q.res_bank[0] = base + ob0;
            }
            q.weight_bank = base + ob0 + rb[0];
            q.out_bank[1] = q.weight_bank + wb0;
            if residual {
                q.res_bank[1] = q.out_bank[1] + ob1;
            }
            if chan_split {
                q.weight_bank1 = q.out_bank[1] + ob1 + rb[1];
            }
            q.chans = [pe0[i].1, pe1[i].1];
            q.ch0 = [pe0[i].0, pe1[i].0];
            q.first = i == 0;
            q.fetch = true;
            q.load = i == 0 || per_set_in;
            out.push(q);
        }
        return Ok(out);
    }
    unsupported("output-channel tiles that do not fit SRAM")
}

impl ConvPlan {
    /// The number of channels each scale load writes. In a shared channel split, PE1 reads
    /// PE0's memory, which therefore holds every channel.
    fn scale_channels(&self, residual: bool, int8_out: bool) -> [usize; 2] {
        if int8_out && !residual && !self.single() { self.mem_n } else { [if self.chan_split { self.n16() } else { self.mem_n[0] }, 0] }
    }

    fn check_scale_capacity(&self, residual: bool, int8_out: bool) -> Result<(), TargetError> {
        if self.scale_channels(residual, int8_out).into_iter().any(|n| n > 2 * SCALE_CHANNELS_PER_PE) {
            return unsupported("convolution exceeds scale memory");
        }
        Ok(())
    }

    fn input_is_contiguous(&self, pe: usize) -> bool {
        let (a, b) = self.in_rows[pe];
        b - a == self.spec.h && self.in_cols == (0, self.spec.w)
    }

    fn check_residual_load(&self, residual: bool) -> Result<(), TargetError> {
        let pes = if self.single() || self.chan_split { 1 } else { 2 };
        if residual && self.cp / LANES > 0x3f && (0..pes).any(|pe| !self.input_is_contiguous(pe)) {
            return unsupported("convolution exceeds residual input load block count");
        }
        Ok(())
    }

    /// The layer's last 64-channel group is partial and shares a tile with full groups.
    fn prefetch_needed(&self, chan_split: bool) -> bool {
        !chan_split && self.n16() > LANES && partial(self) != 0
    }
}

/// Passes over output rows: each PE's half of the rows in the fewest passes (at least two) whose
/// two bank sets fit SRAM after the weights; the first passes take one row more [R].
fn passes(mut b: ConvPlan, residual: bool, int8_out: bool) -> Result<Vec<ConvPlan>, TargetError> {
    let n16 = b.n16();
    let half = b.ho / 2;
    let wb = b.w_banks(n16);
    if b.w_bytes(n16) > TILE_WEIGHT_BYTES {
        return unsupported("row passes with output-channel tiles");
    }
    b.chans = [n16, n16];
    b.mem_n = b.chans;
    b.check_scale_capacity(residual, int8_out)?;
    for np in 2..=half {
        let (base, extra) = (half / np, half % np);
        let mut cuts = Vec::new();
        let mut a = 0;
        for i in 0..np {
            let r = base + usize::from(i < extra);
            cuts.push((a, a + r));
            a += r;
        }
        let mut steps = Vec::new();
        let mut need = [0usize; 3];
        for &(a, e) in &cuts {
            let mut q = b.clone();
            q.out_rows = [(a, e), (half + a, half + e)];
            q.in_rows = [rows_for(&q, q.out_rows[0]), rows_for(&q, q.out_rows[1])];
            q.check_residual_load(residual)?;
            for pe in 0..2 {
                need[0] = need[0].max(banks(q.in_bytes(pe)));
                need[1] = need[1].max(banks(q.out_bytes(pe, int8_out)));
                need[2] = need[2].max(if residual { banks(q.res_bytes(pe)) } else { 0 });
            }
            steps.push(q);
        }
        let set = 2 * (need[0] + need[1] + need[2]);
        if wb + 2 * set > SRAM_BANKS {
            continue;
        }
        let prefetch = b.prefetch_needed(false);
        for (i, q) in steps.iter_mut().enumerate() {
            let base = wb + (i % 2) * set;
            q.weight_bank = 0;
            q.in_bank = [base, base + set / 2];
            q.out_bank = [base + need[0], base + set / 2 + need[0]];
            q.res_bank = if residual { [base + need[0] + need[1], base + set / 2 + need[0] + need[1]] } else { [0x3F; 2] };
            q.first = i == 0;
            q.fetch = i == 0;
            q.load = true;
            q.prefetch = prefetch && i == 0;
        }
        return Ok(steps);
    }
    unsupported("an image too large for passes over its rows")
}

fn sram(bank: usize) -> u32 {
    BASE + bank as u32 * BANK_UNITS
}

/// The input conversion of an image (class `0x820`), the whole image or the rows `rows` of it
/// into bank set `set`, storing the previous pass's INT8 rows (`prev`: rows and DRAM position,
/// units of the OUTPUT region) [R].
pub fn input_convert_pass(
    p: &ConvPlan,
    inv: f32,
    off: f32,
    rows: (usize, usize),
    set: usize,
    prev: Option<((usize, usize), u32)>,
) -> Command {
    let ConvSpec { c, w, .. } = p.spec;
    let cp = p.cp as u32;
    let px = ((rows.1 - rows.0) * w) as u32;
    let (inb, outb) = conversion_banks(p, rows);
    let mut x = Command::default();
    let set_w = |x: &mut Command, i: usize, v: u32| x.set(i, v);
    set_w(&mut x, 0, CLS_INPUT_CONVERT);
    set_w(&mut x, 1, if c >= LANES { 0x4040_2000 } else { 0x4000_0000 });
    set_w(&mut x, 2, 0x1_0000);
    set_w(&mut x, 13, 0x60_0088);
    set_w(&mut x, 14, 0x7F);
    set_w(&mut x, 15, 0xFFFF_FF80);
    x.set_f32(17, inv);
    x.set_f32(18, off);
    set_w(&mut x, 83, (px << 6) | 1);
    set_w(&mut x, 85, ((px * cp / 16) << 16) | 4);
    set_w(&mut x, 86, ((cp / 16) << 16) | px);
    set_w(&mut x, 87, 0x4_0000);
    set_w(&mut x, 92, 0x8001_0004);
    set_w(&mut x, 94, (cp << 16) | cp);
    set_w(&mut x, 95, (px << 16) | 1);
    set_w(&mut x, 96, px);
    // 64 or more channels convert at the stored width [R]
    let cc = if c >= LANES { cp } else { c as u32 };
    set_w(&mut x, 97, (cc << 16) | px);
    set_w(&mut x, 98, 0x1_0000);
    set_w(&mut x, 101, 0x21);
    set_w(&mut x, 102, 0x41_0000);
    set_w(&mut x, 113, 0x2000_0000);
    set_w(&mut x, 116, px * cp / 64);
    set_w(&mut x, 118, 0x1E00);
    set_w(&mut x, 119, 0x4000_0001);
    let base = set * (inb + outb);
    set_w(&mut x, 120, 0x3F00_3F00 | (((base + inb) as u32) << 16) | base as u32);
    set_w(&mut x, 125, 1);
    set_w(&mut x, 134, 0x4001_0000 | (px * cp / 16));
    set_w(&mut x, 135, px * cp / 16);
    if rows.0 > 0 {
        set_w(&mut x, 136, (rows.0 * w) as u32 * cp / 16);
    }
    set_w(&mut x, 137, px * cp / 16);
    set_w(&mut x, 138, sram(base));
    for (i, v) in
        [(168, 1), (170, 0x1_0001), (171, 1), (172, 1), (173, 0x1_0000), (177, 0x1_0004), (187, 0x41_0000), (198, 0x4000_0001), (200, 1)]
    {
        set_w(&mut x, i, v);
    }
    set_w(&mut x, 201, px * cp / 64);
    set_w(&mut x, 205, 0x3F3F_3F3F);
    set_w(&mut x, 210, 1);
    if let Some((r, at)) = prev {
        let pbase = (1 - set) * (inb + outb);
        converted_store(&mut x, p, r, at, sram(pbase + inb));
    }
    x
}

/// Store words of converted INT8 rows: one run when the pass covers the image, else one segment
/// per block of 64 channels, blocks `h w` pixels apart [R].
fn converted_store(x: &mut Command, p: &ConvPlan, r: (usize, usize), at: u32, from: u32) {
    let blocks = (p.cp / LANES) as u32;
    let px = ((r.1 - r.0) * p.spec.w) as u32;
    let (blocks, px) = if r.1 - r.0 == p.spec.h { (1, px * blocks) } else { (blocks, px) };
    x.set(139, ((0x4000 | blocks) << 16) | px);
    x.set(140, if blocks > 1 { (p.spec.h * p.spec.w) as u32 } else { px });
    x.set(141, at);
    x.set(142, px);
    x.set(143, from);
}

/// FP32 and INT8 banks of one conversion pass (the largest pass of the image).
fn conversion_banks(p: &ConvPlan, rows: (usize, usize)) -> (usize, usize) {
    let passes = input_passes(p.spec.c, p.spec.h, p.spec.w);
    if passes.len() == 1 {
        return (p.stage_banks, 0);
    }
    let r = passes.iter().map(|(a, b)| b - a).max().unwrap_or(rows.1 - rows.0);
    (banks(4 * r * p.spec.w * p.cp), banks(r * p.spec.w * p.cp))
}

pub fn input_convert(p: &ConvPlan, inv: f32, off: f32) -> Command {
    input_convert_pass(p, inv, off, (0, p.spec.h), 0, None)
}

/// Store of the last conversion pass (rows `rows`, written at `at` units).
pub fn store_input_rows(p: &ConvPlan, rows: (usize, usize), set: usize, at: u32) -> Command {
    let (inb, outb) = conversion_banks(p, rows);
    let mut x = Command::default();
    x.set(0, CLS_STORE_INPUT);
    x.set(2, 0x1_0001);
    x.set(94, (p.cp as u32) << 16);
    x.set(120, 0x3F3F_3F3F);
    x.set(125, 2);
    converted_store(&mut x, p, rows, at, sram(set * (inb + outb) + inb));
    x.set(205, 0x3F3F_3F3F);
    x
}

fn store_input(p: &ConvPlan) -> Command {
    store_input_at(p, (p.ho * p.wo * p.spec.n / 16) as u32)
}

/// Store of the converted INT8 input image at `at` (units of the OUTPUT region).
pub fn store_input_at(p: &ConvPlan, at: u32) -> Command {
    store_input_rows(p, (0, p.spec.h), 0, at)
}

/// Word 1. A 1x1 kernel batches pixels; with an INT8 result DEEPX's compiler batches only 16-channel
/// inputs with 64 outputs, by 4 (the other INT8-result 1x1 layers of our references do not batch).
/// A fused addition into more than 64 outputs batches by 4 as well (a DX-M1 stalled on such a
/// layer without batching, S23).
fn mode_for(p: &ConvPlan, int8_out: bool, residual: bool) -> u32 {
    if p.own_weights {
        // rows split 4 / 3: batch pixels as a 1x1 kernel does, no row-split bit [R]
        let f = batch_1x1(p).max(4);
        return 0x2000_2000 | ((f as u32) << 20);
    }
    if p.gap {
        // a fused global average: 0x100, with 0x800 for one PE over an odd row count or a
        // channel split, else 0x200 [R]
        return if p.single() && p.ho.is_multiple_of(2) { 0x2000_0300 } else { 0x2000_0900 };
    }
    if p.chan_split && !p.spec.depthwise {
        // One FP32 output row uses the same strided dual-PE MAC as a projection.
        if !int8_out && p.spec.k == 1 && p.ce == LANES && p.ho == 1 {
            return crate::m1a::linear_mode(8);
        }
        return 0x2000_0800;
    }
    if p.single() && p.spec.k == 1 && !p.spec.depthwise && !int8_out {
        // one PE, 1x1: 64-channel inputs batch by 4 (not a single pixel) [R]
        return 0x2000_0800 | if p.ce == LANES && batch_1x1(p) >= 4 { 0x0040_2000 } else { 0 };
    }
    if int8_out && p.spec.k == 1 && !p.spec.depthwise && !p.single() {
        // a fused addition into more than 64 outputs batches by 4 where the 1x1 batch rule
        // allows 8 or more (64-channel inputs; a DX-M1 stalled on such a layer without
        // batching, S23) [R]
        let batch = (p.ce <= 32 && p.spec.n >= LANES && !residual) || (residual && p.cp_out() > LANES && batch_1x1(p) >= 8);
        return 0x2000_0200 | if batch { 0x0040_2000 } else { 0 };
    }
    let ConvSpec { k, depthwise, .. } = p.spec;
    if depthwise && p.spec.n < LANES {
        // fewer than 64 channels: no batch [R]
        return if p.single() { 0x2000_0000 } else { 0x2000_0200 };
    }
    if depthwise {
        // per-channel filters always batch pixels: 4 on one PE, else 8 for tiny halves, else 6;
        // a channel split drops the row-split bit [R]
        let f = if p.single() {
            4
        } else if p.pixels(0) <= 4 {
            8
        } else {
            6
        };
        return 0x2000_2000 | if p.single() || p.chan_split { 0 } else { 0x200 } | (f << 20);
    }
    if p.single() {
        return 0x2000_0800;
    }
    let mut m = 0x2000_0200;
    if p.ce < 8 {
        // a 3-channel stem batches by 4 [R]
        return m | 0x0040_2000;
    }
    if k == 1 {
        let f = batch_1x1(p);
        if f >= 4 {
            m |= 0x2000 | ((f as u32) << 20);
        }
    }
    m
}

/// The pixel batch of a 1x1 kernel: 512 / C rounded up to a power of two, at most 16, and at
/// most 16 x the PE's pixels / C [R].
fn batch_1x1(p: &ConvPlan) -> usize {
    crate::m1a::pixel_batch(p.ce, p.pixels(0))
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
    /// the residual adds after the activation (a table), word 13 `0x4000` [R]
    pub post_add: bool,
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
            post_add: false,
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
        v |= if io.post_add { 0x4000 } else { 0x6000 };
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
    conv_command(p, &ConvIo::single(p), None)
}

/// Lanes a fetch of `ch` output channels moves: depthwise groups whole, dense ones their
/// channels (rounded up to 16), a partial group whole when its rows would not fill 64-byte
/// units (K = 27 of a 3x3 stem) [R].
fn fetched(p: &ConvPlan, ch: usize) -> usize {
    if p.spec.depthwise {
        return lanes_of(ch);
    }
    let r = ch % LANES;
    ch - r + if r != 0 && !(p.k_bytes() * r).is_multiple_of(LANES) { LANES } else { r }
}

/// The partial 64-channel group of a dense layer (its lanes in the weight section), or 0.
fn partial(p: &ConvPlan) -> usize {
    if p.spec.depthwise {
        0
    } else {
        let lanes = fetched(p, p.n16() % LANES);
        if lanes < LANES { lanes } else { 0 }
    }
}

/// Whether fetching `ch` channels would combine full 64-lane groups with a partial last group.
fn mixed_partial(p: &ConvPlan, ch: usize) -> bool {
    let lanes = fetched(p, ch);
    lanes > LANES && !lanes.is_multiple_of(LANES)
}

/// Scale and bias loads of one scale memory (words `at`..`at + 5`).
fn scale_load(x: &mut Command, io: &ConvIo, at: usize, ch: u32, first: u32, mem: u32) {
    x.set(
        at,
        0x2000_0000
            | ((ch / 32) << 16)
            | if ch < 32 { 0xC000 } else { 0x4000 }
            | (ch / 16)
            | if (ch / 16) % 2 == 1 && ch > 32 { 0x8000 } else { 0 },
    );
    x.set(at + 1, scale_descriptor(1, ch / 16));
    x.set(at + 2, io.scale_src + first / 16);
    x.set(at + 3, mem);
    x.set(at + 4, io.bias_src + first / 16);
    x.set(at + 5, mem + BIAS_OFFSET);
}

/// PE1 requantizes through its own scale memories (INT8 result, two PEs, no addition) [R].
fn pe1_own_scales(p: &ConvPlan, io: &ConvIo) -> bool {
    io.int8_out && io.residual.is_none() && !p.single()
}

/// The layer's scale and bias loads (its first command, or its prefetch command).
fn scale_loads(x: &mut Command, p: &ConvPlan, io: &ConvIo) {
    let [n0, n1] = p.scale_channels(io.residual.is_some(), io.int8_out);
    scale_load(x, io, 144, n0 as u32, p.mem0[0] as u32, SCALE_BASES[0]);
    if n1 != 0 {
        scale_load(x, io, 150, n1 as u32, p.mem0[1] as u32, SCALE_BASES[1]);
    }
}

/// Input loads of a command (or of its prefetch command).
fn input_loads(x: &mut Command, p: &ConvPlan, io: &ConvIo) {
    let ConvSpec { h, w, .. } = p.spec;
    let pes = if p.single() { 1 } else { 2 };
    for pe in 0..pes {
        let o = 85 * pe;
        let dw_split = p.chan_split && p.spec.depthwise;
        if pe == 1 && p.chan_split && !dw_split {
            // PE1 reads PE0's copy of the input
            continue;
        }
        let (ra, _) = p.in_rows[pe];
        // a depthwise channel split reads only the PE's own channel blocks
        let mut blocks = if dw_split { p.pe_lanes(pe) / LANES } else { p.cp / LANES } as u32;
        let mut inpx = p.in_pixels(pe) as u32;
        let mut stride = if blocks > 1 { (h * w) as u32 } else { inpx };
        if p.input_is_contiguous(pe) && blocks > 1 {
            // a PE that reads every row loads all blocks as one run [R]
            inpx *= blocks;
            stride = inpx;
            blocks = 1;
        }
        let first_block = if dw_split { (p.ch0[pe] / LANES * h * w) as u32 } else { 0 };
        let in_at = io.input_at + first_block + (ra * w + p.in_cols.0) as u32;
        if io.residual.is_some() {
            // the convolution input moves to the second-operand load [R]
            let at = if pe == 0 { 126 } else { 211 };
            x.set(at, (0x0300 | blocks) << 16 | inpx);
            x.set(at + 1, stride);
            x.set(at + 2, in_at);
            x.set(at + 3, sram(p.in_bank[pe]));
        } else {
            x.set(134 + o, 0xC000_0000 | (blocks << 16) | inpx);
            x.set(135 + o, stride);
            x.set(136 + o, in_at);
            x.set(137 + o, inpx);
            x.set(138 + o, sram(p.in_bank[pe]));
        }
    }
}

/// With a fused addition the main load of each PE reads the residual over its output pixels
/// and channels (every tile) [R].
fn residual_loads(x: &mut Command, p: &ConvPlan, io: &ConvIo) {
    let Some((res_at, _)) = io.residual else { return };
    let opx = (p.ho * p.wo) as u32;
    let pes = if p.single() { 1 } else { 2 };
    for pe in 0..pes {
        let o = 85 * pe;
        let px = p.pixels(pe) as u32;
        let (mut blocks, mut n) = ((p.pe_lanes(pe) / LANES) as u32, px);
        if px == opx && blocks > 1 {
            (n, blocks) = (px * blocks, 1);
        }
        x.set(134 + o, 0xC000_0000 | (blocks << 16) | n);
        x.set(135 + o, if blocks > 1 { opx } else { n });
        x.set(136 + o, res_at + (p.ch0[pe] / LANES) as u32 * opx + p.output_start(pe) as u32);
        x.set(137 + o, n);
        x.set(138 + o, sram(p.res_bank[pe]));
    }
}

/// The class 0 command before a layer whose last 64-channel group is partial: it loads the
/// input and the scales and fetches the full groups; the convolution then fetches the partial
/// group behind them [R].
pub fn prefetch_command(p: &ConvPlan, io: &ConvIo) -> Command {
    let mut x = Command::default();
    x.set_halves(2, io.layer, 0);
    x.set(120, 0x3F3F_3F3F);
    x.set(205, 0x3F3F_3F3F);
    x.set(125, 0x40);
    let full = (p.n16() / LANES * LANES) as u32;
    let kq = p.k_bytes() as u32 * full / LANES as u32;
    x.set(130, 0x4001);
    x.set(131, (kq << 16) | kq);
    x.set(132, io.weight_src);
    x.set(133, sram(p.weight_bank));
    residual_loads(&mut x, p, io);
    input_loads(&mut x, p, io);
    scale_loads(&mut x, p, io);
    x
}

/// One convolution command (class `0x2008`, or `0x808` with an INT8 result); `prev` is the
/// previous command of the layer, whose result this one stores (double-buffered steps).
pub fn conv_command(p: &ConvPlan, io: &ConvIo, prev: Option<(&ConvPlan, u32)>) -> Command {
    let ConvSpec { h, w, k, s, .. } = p.spec;
    let iw = p.in_cols.1 - p.in_cols.0;
    let ow = p.out_cols.1 - p.out_cols.0;
    let (k32, s32) = (k as u32, s as u32);
    let nl = p.lanes() as u32;
    let kk = p.k_bytes() as u32;
    let mut x = Command::default();
    x.set(0, if io.int8_out { CLS_CONV_INT8 } else { CLS_LINEAR });
    x.set(1, mode_for(p, io.int8_out, io.residual.is_some()));
    x.set_halves(2, io.layer, 0);
    x.set(13, conv_op_bits(p, io));
    if io.int8_out {
        x.set(14, 0x7F);
        x.set(15, 0xFFFF_FF80);
    }
    let pe1_requant = pe1_own_scales(p, io);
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
    // the weight fetch: this command's tile (PE0's channels), or the partial group after a
    // prefetch command
    let part = partial(p);
    let slot_partial = if p.prefetch {
        part
    } else if fetched(p, p.chans[0]) < LANES && !p.spec.depthwise {
        p.chans[0]
    } else {
        0
    };
    let fp32_compact = p.compact() && !io.int8_out;
    x.set(
        125,
        if !p.fetch {
            1
        } else if fp32_compact {
            0x41 | ((p.spec.n as u32 / 16) << 11)
        } else {
            0x41 | ((slot_partial as u32 / 16) << 11)
        },
    );
    if p.fetch {
        x.set(130, 0x4001);
        let group = |ch: usize| (ch / LANES) as u32 * kk;
        if p.prefetch {
            let full = p.n16() / LANES * LANES;
            let kq = kk * part as u32 / LANES as u32;
            x.set(131, (kq << 16) | kq);
            x.set(132, io.weight_src + group(full));
            x.set(133, sram(p.weight_bank) + group(full));
        } else {
            let kq = kk * fetched(p, p.chans[0]) as u32 / LANES as u32;
            x.set(131, (kq << 16) | kq);
            x.set(132, io.weight_src + group(p.ch0[0]));
            x.set(133, sram(p.weight_bank));
        }
        if p.chan_split || p.own_weights {
            // PE1 fetches the weights of its own output channels (its own copy under a 4 / 3 row split)
            let kq1 = kk * fetched(p, p.chans[1]) as u32 / LANES as u32;
            x.set(215, 0x4001);
            x.set(216, (kq1 << 16) | kq1);
            x.set(217, io.weight_src + group(p.ch0[1]));
            x.set(218, sram(p.weight_bank1));
        }
    }
    if p.first && !p.prefetch {
        scale_loads(&mut x, p, io);
    }
    if p.chan_split && !pe1_requant {
        // PE1's channels in PE0's scale memory
        x.set(192, (p.ch0[1] / 32) as u32);
        x.set(193, (p.ch0[1] / 32) as u32);
    }
    // scale memory positions of this tile's channels
    let off0 = ((p.ch0[0] - p.mem0[0]) / 32) as u32;
    if off0 > 0 {
        x.set(107, off0);
        x.set(108, off0);
    }
    if p.chan_split && pe1_requant {
        let off1 = ((p.ch0[1] - p.mem0[1]) / 32) as u32;
        if off1 > 0 {
            x.set(194, off1);
            x.set(195, off1);
        }
    } else if !p.single() && !p.chan_split && off0 > 0 {
        x.set(if pe1_requant { 194 } else { 192 }, off0);
        x.set(if pe1_requant { 195 } else { 193 }, off0);
    }
    if p.gap {
        let px = (p.ho * p.wo) as u32;
        x.set(10, 0x4000_0000);
        x.set(11, px);
        x.set(12, ((1u64 << 24) as f64 / px as f64).round() as u32);
    }
    let res_bank = |pe: usize| if io.residual.is_some() { p.res_bank[pe] as u32 } else { 0x3F };
    x.set(120, (res_bank(0) << 24) | ((p.out_bank[0] as u32) << 16) | ((p.weight_bank as u32) << 8) | p.in_bank[0] as u32);
    let chunk = if p.spec.depthwise { 1 } else { p.ce.min(32) };
    let pes = if p.single() { 1 } else { 2 };
    if p.single() {
        x.set(177, 0x8001_0000);
        // The idle PE has no output store and always names a single group.
        x.set_halves(179, LANES as u32, 0);
        x.set(187, 0x41_0000);
        x.set(205, 0x3F3F_3F3F);
    } else if p.chan_split {
        let in1 = if p.spec.depthwise { p.in_bank[1] as u32 } else { 0x3F };
        x.set(205, (res_bank(1) << 24) | ((p.out_bank[1] as u32) << 16) | ((p.weight_bank1 as u32) << 8) | in1);
        let part1 = if !fetched(p, p.chans[1]).is_multiple_of(LANES) { p.chans[1] % LANES } else { 0 };
        x.set(210, if p.fetch { 0x41 | ((part1 as u32 / 16) << 11) } else { 1 });
    } else if p.own_weights {
        x.set(205, (res_bank(1) << 24) | ((p.out_bank[1] as u32) << 16) | ((p.weight_bank1 as u32) << 8) | p.in_bank[1] as u32);
        x.set(210, if p.fetch { 0x41 } else { 1 });
    } else {
        x.set(205, (res_bank(1) << 24) | ((p.out_bank[1] as u32) << 16) | (0x3F << 8) | p.in_bank[1] as u32);
        x.set(210, 1);
    }
    for pe in 0..pes {
        let o = 85 * pe;
        let (a, b) = p.out_rows[pe];
        let px = p.pixels(pe);
        let r = (px - 1) % chunk + 1;
        let px32 = px as u32;
        let nlp = p.pe_lanes(pe) as u32;
        let (ra, rb) = if p.chan_split { p.in_rows[0] } else { p.in_rows[pe] };
        x.set(83 + o, px32 * 64);
        x.set(92 + o, if p.spec.depthwise { 0x8001_0101 } else { 0x8100_0100 | ((px.min(chunk) as u32) << 16) });
        x.set(93 + o, ((r as u32) << 26) | (px - r) as u32);
        x.set(94 + o, (nl << 16) | nlp);
        x.set(95 + o, (((b - a) as u32) << 16) | ow as u32);
        x.set(96 + o, px32);
        // a depthwise filter reads the channels it filters (the PE's own under a channel split)
        let cin = if p.spec.depthwise { p.chans[pe] } else { p.ce } as u32;
        x.set(97 + o, (cin << 16) | (rb - ra) as u32);
        x.set(98 + o, ((iw as u32) << 16) | nlp);
        x.set(99 + o, ((p.c_filter() as u32) << 16) | (k32 << 11) | (k32 << 6));
        if k > 1 {
            // padding of each side: the rows and columns the windows reach outside the image [R]
            let top = p.pad.saturating_sub(a * s) as u32;
            let bottom = ((b - 1) * s + k).saturating_sub(h + p.pad).min(p.pad) as u32;
            let left = p.pad.saturating_sub(p.out_cols.0 * s) as u32;
            let right = ((p.out_cols.1 - 1) * s + k).saturating_sub(w + p.pad).min(p.pad) as u32;
            x.set(100 + o, ((io.pad_code as u8 as u32) << 24) | (right << 18) | (left << 12) | top | (bottom << 6));
        }
        x.set(101 + o, ((2 * s32) << 4) | s32);
        x.set(102 + o, 0x41_0000);
        if io.int8_out {
            x.set(113 + o, 0x2000_0000);
            x.set(116 + o, if p.gap { 1 } else { px32 } * nlp.div_ceil(LANES as u32));
            x.set(118 + o, 0x1E00);
        } else {
            // the strided form for wider results and for a single output row [R]
            let wide = nl != LANES as u32 || p.ho == 1;
            x.set(113 + o, if wide { 0x4000_0004 } else { 0x2000_0004 });
            x.set(114 + o, nlp / 16);
            x.set(115 + o, if wide { px32 * 4 } else { 0 });
            x.set(116 + o, if wide { 0x4_0000 } else { 0 } | (px32 * nlp / 16));
            x.set(118 + o, 0x1E04);
        }
        x.set(119 + o, (1u32 << 30) / ow as u32 + 1);
    }
    if !p.prefetch {
        residual_loads(&mut x, p, io);
        if p.load {
            input_loads(&mut x, p, io);
        }
    }
    if let Some((q, at)) = prev {
        if io.int8_out {
            store_int8_words(&mut x, q, at);
        } else {
            store_f32_words(&mut x, q, at);
        }
    }
    x
}

/// Store words (139-143, PE1 224-228) of a step's INT8 result: each PE's output rows, one
/// segment per block of 64 channels, blocks `ho wo` pixels apart.
fn store_int8_words(x: &mut Command, p: &ConvPlan, out_at: u32) {
    // a fused global average writes one pixel
    let opx = if p.gap { 1 } else { (p.ho * p.wo) as u32 };
    let pes = if p.single() { 1 } else { 2 };
    for pe in 0..pes {
        let o = 85 * pe;
        let px = if p.gap { 1 } else { p.pixels(pe) as u32 };
        let blocks = (p.pe_lanes(pe) / LANES) as u32;
        let first = (p.ch0[pe] / LANES) as u32 * opx + p.output_start(pe) as u32;
        let (blocks, px) = if px == opx && blocks > 1 { (1, px * blocks) } else { (blocks, px) };
        x.set(139 + o, ((0x4000 | blocks) << 16) | px);
        x.set(140 + o, if blocks > 1 { opx } else { px });
        x.set(141 + o, out_at + first);
        x.set(142 + o, px);
        x.set(143 + o, sram(p.out_bank[pe]));
    }
}

/// Store of a convolution's INT8 result (class `0x800`).
pub fn store_int8(p: &ConvPlan, layer: u32, out_at: u32) -> Command {
    let mut x = Command::default();
    x.set(0, CLS_STORE_INPUT);
    x.set_halves(2, layer, 0);
    x.set(94, (p.cp_out() as u32) << 16);
    x.set(120, 0x3F3F_3F3F);
    x.set(125, 2);
    x.set(205, 0x3F3F_3F3F);
    if !p.single() {
        x.set(179, (p.cp_out() as u32) << 16);
        x.set(210, 2);
    }
    store_int8_words(&mut x, p, out_at);
    x
}

fn store_output(p: &ConvPlan) -> Command {
    // DRAM destination of each half (units): the output, or the scratch area when compacting
    let base = if p.compact() { p.scratch_units() } else { 0 };
    store_f32(p, 3, base)
}

/// Store words of a step's FP32 result: rows of `lanes` FP32 per pixel; under a channel split
/// each PE writes its channels of every pixel (px segments, rows of the layer's lanes apart).
fn store_f32_words(x: &mut Command, p: &ConvPlan, out_at: u32) {
    let n = p.lanes() as u32;
    let pes = if p.single() { 1 } else { 2 };
    for pe in 0..pes {
        let o = 85 * pe;
        let ch = p.pe_lanes(pe) as u32;
        let px = p.pixels(pe) as u32;
        let row_off = p.output_start(pe) as u32 * (n / 16);
        if p.chan_split || ch < n {
            // a channel split or an output-channel tile writes its channels of each pixel,
            // rows of the layer's lanes apart
            x.set(139 + o, ((0x4000 | px) << 16) | (ch / 16));
            x.set(140 + o, n / 16);
            x.set(141 + o, out_at + row_off + p.ch0[pe] as u32 / 16);
            x.set(142 + o, ch / 16);
            x.set(143 + o, sram(p.out_bank[pe]));
        } else {
            let size = px * (n / 16);
            x.set(139 + o, 0x4001_0000 | size);
            x.set(140 + o, size);
            x.set(141 + o, out_at + row_off);
            x.set(142 + o, size);
            x.set(143 + o, sram(p.out_bank[pe]));
        }
    }
}

/// Store of a convolution's FP32 result (class `0x2000`), PE0's rows then PE1's at `out_at`.
pub fn store_f32(p: &ConvPlan, layer: u32, out_at: u32) -> Command {
    let n = p.lanes() as u32;
    let mut x = Command::default();
    x.set(0, CLS_STORE);
    x.set_halves(2, layer, 0);
    x.set(94, n << 16);
    x.set(120, 0x3F3F_3F3F);
    x.set(125, 2);
    x.set(205, 0x3F3F_3F3F);
    if !p.single() {
        x.set(179, n << 16);
        x.set(210, 2);
    }
    store_f32_words(&mut x, p, out_at);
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

/// Weight bytes of one output channel in the logical layout `[taps][c]` (`[taps]` depthwise).
pub fn q_row(p: &ConvPlan) -> usize {
    let s = p.spec;
    if s.depthwise { s.k * s.k } else { s.c * s.k * s.k }
}

/// Weights as the device reads them: per group of 64 outputs, the K rows (kernel taps outer,
/// input channels inner, zero rows for the padding channels up to [`ConvPlan::ce`]) of the
/// group's lanes: 64, or for the last group of a dense layer its channels rounded up to 16
/// (zero lanes past n); a depthwise group always takes 64 lanes [R].
pub fn pack_rows(p: &ConvPlan, q: &[i8]) -> Vec<u8> {
    let n = p.spec.n;
    let (taps, c, ce) = (p.spec.k * p.spec.k, if p.spec.depthwise { 1 } else { p.spec.c }, p.c_filter());
    let row = q_row(p);
    let n16 = p.n16();
    let mut out = Vec::with_capacity(lanes_of(n) * taps * ce);
    for g in 0..ceil_div(n, LANES) {
        let lanes = fetched(p, (n16 - g * LANES).min(LANES));
        for t in 0..taps {
            for ci in 0..ce {
                for lane in 0..lanes {
                    let ch = g * LANES + lane;
                    out.push(if ch < n && ci < c { q[ch * row + t * c + ci] as u8 } else { 0 });
                }
            }
        }
    }
    out
}

/// Weights as the linear layers store them: FP32 prefix scales and biases, then the rows of
/// [`pack_rows`].
pub fn pack_conv_weights(p: &ConvPlan, d: &ConvData) -> Result<Vec<u8>, TargetError> {
    let (n, row) = (p.spec.n, q_row(p));
    if d.q.len() != n * row || d.scale.len() != n || d.bias.len() != n {
        return Err(TargetError::Invalid(format!("expected q {n}x{row}, scale and bias of {n}")));
    }
    let mut out = Vec::new();
    for v in d.scale.iter().chain(d.bias) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend(pack_rows(p, d.q));
    Ok(out)
}

pub fn unpack_conv_weights(p: &ConvPlan, blob: &[u8]) -> Result<Unpacked, TargetError> {
    let (n, row) = (p.spec.n, q_row(p));
    let (taps, c, ce) = (p.spec.k * p.spec.k, if p.spec.depthwise { 1 } else { p.spec.c }, p.c_filter());
    let rows = pack_rows(p, &vec![0i8; n * row]).len();
    if blob.len() != 8 * n + rows {
        return Err(TargetError::Invalid(format!("weight section of {} bytes, expected {}", blob.len(), 8 * n + rows)));
    }
    let f = |o: usize| f32::from_le_bytes(blob[o..o + 4].try_into().unwrap());
    let scale = (0..n).map(|i| f(4 * i)).collect();
    let bias = (0..n).map(|i| f(4 * (n + i))).collect();
    let mut q = vec![0i8; n * row];
    let mut at = 8 * n;
    for g in 0..ceil_div(n, LANES) {
        let lanes = fetched(p, (p.n16() - g * LANES).min(LANES));
        for t in 0..taps {
            for ci in 0..ce {
                for lane in 0..lanes {
                    let ch = g * LANES + lane;
                    if ch < n && ci < c {
                        q[ch * row + t * c + ci] = blob[at] as i8;
                    }
                    at += 1;
                }
            }
        }
    }
    Ok((q, scale, bias))
}

pub fn compile_conv(spec: ConvSpec, d: &ConvData) -> Result<NpuGraph, TargetError> {
    let p = conv_plan(spec)?;
    if p.compact() && p.ho * p.wo * 4 > BANK_UNITS as usize {
        return unsupported(format!("compacting {}x{} output with {} channels exceeds one SRAM bank", p.ho, p.wo, p.spec.n));
    }
    let mac = convolution(&p);
    if let Some(reason) = crate::m1a_check::unsupported_row_linear(&mac) {
        return unsupported(reason);
    }
    if input_passes(p.spec.c, p.spec.h, p.spec.w).len() > 1 {
        return unsupported(format!("a {}x{}x{} input needs more than one conversion pass", p.spec.c, p.spec.h, p.spec.w));
    }
    let mut cmds = vec![input_convert(&p, d.inv, d.off), store_input(&p), mac, store_output(&p)];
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

    #[test]
    fn one_row_channel_split_batches_k64_fp32_only() {
        let spec = ConvSpec { c: 64, n: 768, h: 1, w: 12, k: 1, s: 1, depthwise: false };
        for (s, int8, mode) in [
            (spec, false, 0x2080_2800),
            (ConvSpec { w: 1, ..spec }, false, 0x2080_2800),
            (spec, true, 0x2000_0800),
            (ConvSpec { c: 128, ..spec }, false, 0x2000_0800),
            (ConvSpec { h: 3, ..spec }, false, 0x2000_0800),
        ] {
            for p in conv_steps(s, false, int8).unwrap() {
                assert!(p.chan_split);
                let io = ConvIo { int8_out: int8, ..ConvIo::single(&p) };
                assert_eq!(conv_command(&p, &io, None).get(1), mode, "{s:?}, int8={int8}");
            }
        }
    }

    #[test]
    fn wide_one_row_layers_reload_scales_per_channel_tile() {
        for (w, c, n, int8) in [(1, 64, 4160, false), (189, 1280, 10240, false), (64, 256, 8320, true)] {
            let spec = ConvSpec { c, n, h: 1, w, k: 1, s: 1, depthwise: false };
            let steps = conv_steps(spec, false, int8).unwrap();
            assert!(steps.iter().filter(|p| p.first).count() > 1, "{spec:?}");
            for p in steps.iter().filter(|p| p.first) {
                let io = ConvIo { int8_out: int8, ..ConvIo::single(p) };
                let cmd = conv_command(p, &io, None);
                for at in [144, 150] {
                    assert!((cmd.low(at) & 0x3fff) as usize * 16 <= 2 * SCALE_CHANNELS_PER_PE, "{spec:?}, word {at}");
                }
            }
        }
        let fits = ConvSpec { c: 16, n: 4096, h: 1, w: 1, k: 1, s: 1, depthwise: false };
        assert!(conv_plan(fits).is_ok());
        assert!(conv_plan_with(ConvSpec { n: 8192, ..fits }, false, true).is_ok());
    }

    #[test]
    fn residual_load_rejects_only_unencodable_block_count() {
        let dense = ConvSpec { c: 4096, n: 4096, h: 2, w: 2, k: 1, s: 1, depthwise: false };
        assert!(conv_steps(dense, true, false).unwrap_err().to_string().contains("block count"));

        let full = ConvSpec { k: 3, depthwise: true, ..dense };
        let p = conv_plan_with(full, true, true).unwrap();
        let io = ConvIo { int8_out: true, residual: Some((1000, 1.)), ..ConvIo::single(&p) };
        let cmd = conv_command(&p, &io, None);
        assert_eq!((cmd.high(126), cmd.high(211)), (0x0301, 0x0301));

        let partial = ConvSpec { h: 4, ..full };
        assert!(conv_plan_with(partial, true, true).unwrap_err().to_string().contains("block count"));
        assert!(passes(base_plan(partial, true, false).unwrap(), true, true).unwrap_err().to_string().contains("block count"));
        let fits = ConvSpec { c: 4032, n: 4032, ..partial };
        let p = conv_plan_with(fits, true, true).unwrap();
        let cmd = conv_command(&p, &io, None);
        assert_eq!((cmd.high(126), cmd.high(211)), (0x033f, 0x033f));
    }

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

    /// Layers too large for one command, planned as in our reference compiles.
    #[test]
    fn large_layers_run_as_passes_or_tiles() {
        // 3x3 stride 2 on 112x112: two passes per PE, the weights fetched once
        let s = conv_steps(ConvSpec { c: 64, n: 64, h: 112, w: 112, k: 3, s: 2, depthwise: false }, false, true).unwrap();
        assert_eq!(s.len(), 2);
        assert!(s[0].fetch && !s[1].fetch && s[1].load);
        // 3x3 512 -> 512 on 14x14: four tiles of 128 channels that keep the input
        let t = conv_steps(ConvSpec { c: 512, n: 512, h: 14, w: 14, k: 3, s: 1, depthwise: false }, false, true).unwrap();
        assert_eq!(t.iter().map(|p| p.chans[0]).collect::<Vec<_>>(), vec![128; 4]);
        assert!(t[0].load && !t[1].load && t.iter().all(|p| p.fetch));
        // odd row counts: a channel split, one group per PE in each of four tiles
        let c = conv_steps(ConvSpec { c: 512, n: 512, h: 7, w: 7, k: 3, s: 1, depthwise: false }, false, true).unwrap();
        assert!(c.len() == 4 && c.iter().all(|p| p.chan_split && p.chans == [64, 64]));
        // 96 outputs: a prefetch command fetches the full group, the convolution the partial one
        let p = conv_steps(ConvSpec { c: 64, n: 96, h: 14, w: 14, k: 3, s: 1, depthwise: false }, false, true).unwrap();
        assert!(p.len() == 1 && p[0].prefetch);
    }

    /// 96 outputs of a 512-channel input: the partial group counts as a whole one, so no image lies
    /// in the bank after its bytes.
    #[test]
    fn images_stay_out_of_a_partial_weight_group() {
        let spec = ConvSpec { c: 512, n: 96, h: 64, w: 80, k: 3, s: 2, depthwise: false };
        for int8_out in [true, false] {
            let steps = conv_steps(spec, false, int8_out).unwrap();
            let p = &steps[0];
            assert!(p.prefetch);
            assert_eq!((banks(p.w_bytes(96)), p.w_banks(96)), (4, 5));
            for q in &steps {
                let weights = q.weight_bank..q.weight_bank + 5;
                for b in q.in_bank.into_iter().chain(q.out_bank) {
                    assert!(b == 0x3F || !weights.contains(&b), "bank {b}: {q:?}");
                }
            }
        }
        // no room for whole groups: refused, and the message mentions them
        let e = conv_steps(ConvSpec { c: 768, n: 80, ..spec }, false, true).unwrap_err();
        assert!(format!("{e:?}").contains("partial last group"), "{e:?}");
    }

    /// A step's images, and those of the step computed beside it, stay out of its weight banks.
    #[test]
    fn weight_banks_hold_no_images_over_a_grid() {
        let mut plans = 0;
        for c in [64, 256, 512, 768] {
            for n in [80, 96, 112, 160, 224, 304] {
                for (h, w) in [(7, 7), (13, 20), (14, 14), (32, 40), (64, 80)] {
                    for (k, s, int8_out) in [(1, 1, true), (3, 1, true), (3, 2, true), (3, 1, false), (3, 2, false)] {
                        let Ok(steps) = conv_steps(ConvSpec { c, n, h, w, k, s, depthwise: false }, false, int8_out) else { continue };
                        plans += 1;
                        for (i, p) in steps.iter().enumerate() {
                            let mut weights: Vec<usize> = (p.weight_bank..).take(p.w_banks(p.chans[0])).collect();
                            if p.chan_split || p.own_weights {
                                weights.extend((p.weight_bank1..).take(p.w_banks(p.chans[1])));
                            }
                            for q in &steps[i.saturating_sub(1)..(i + 2).min(steps.len())] {
                                let mut images = q.out_bank.to_vec();
                                images.extend(q.in_bank);
                                assert!(!images.iter().any(|b| weights.contains(b)), "{:?} step {i}: {p:?} {q:?}", p.spec);
                            }
                        }
                    }
                }
            }
        }
        assert!(plans >= 400, "{plans}");
    }

    /// An odd row count with one group of 64 outputs and a narrow input: rows 4 / 3, PE1 with
    /// its own weights (as DEEPX's compiler plans it); a 64-channel input stays on one PE.
    #[test]
    fn odd_rows_split_four_three() {
        let p = conv_plan_with(ConvSpec { c: 32, n: 64, h: 14, w: 14, k: 3, s: 2, depthwise: false }, false, true).unwrap();
        assert!(p.own_weights && !p.single() && p.out_rows == [(0, 4), (4, 7)]);
        assert_eq!(mode_for(&p, true, false), 0x20e0_2000);
        let q = conv_plan_with(ConvSpec { c: 64, n: 64, h: 7, w: 7, k: 1, s: 1, depthwise: false }, false, false).unwrap();
        assert!(q.single() && !q.own_weights);
    }

    #[test]
    fn refuses_what_is_not_lowered_yet() {
        assert!(conv_plan(ConvSpec { c: 64, n: 64, h: 8, w: 8, k: 5, s: 1, depthwise: false }).is_err());
        assert!(conv_plan(ConvSpec { c: 3, n: 64, h: 8, w: 8, k: 5, s: 3, depthwise: false }).is_err());
        assert!(conv_plan(ConvSpec { c: 64, n: 24, h: 8, w: 8, k: 1, s: 1, depthwise: false }).is_err());
        assert!(conv_plan(ConvSpec { c: 64, n: 64, h: 56, w: 56, k: 3, s: 1, depthwise: false }).is_err());
    }

    #[test]
    fn a_large_input_is_refused_or_converted_in_bounds() {
        for (c, w) in [(64, 64), (256, 32)] {
            let spec = ConvSpec { c, n: 64, h: 64, w, k: 3, s: 2, depthwise: false };
            let q = vec![1i8; spec.n * spec.c * spec.k * spec.k];
            let scale = vec![1.0f32; spec.n];
            let bias = vec![0.0f32; spec.n];
            let data = ConvData { q: &q, scale: &scale, bias: &bias, inv: 1.0, off: 0.0 };
            let graph = match compile_conv(spec, &data) {
                Ok(g) => g,
                Err(TargetError::Unsupported { .. }) => continue,
                Err(e) => panic!("{spec:?}: unexpected error {e}"),
            };
            let cmds = dxcc_command::decode(&graph.rmap).unwrap();
            let size = |name: &str| graph.memory.iter().find(|m| m.name == name).unwrap().size as u64;
            let regions = crate::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
            assert_eq!(crate::m1a_check::check(&cmds, &regions), Vec::<String>::new(), "{spec:?}");
            let converts: Vec<&Command> = cmds.iter().filter(|cmd| cmd.get(0) == CLS_INPUT_CONVERT).collect();
            assert!(!converts.is_empty(), "{spec:?}");
            let limit = SRAM_BANKS as u32 * BANK_UNITS;
            for cmd in converts {
                let in_bank = cmd.get(120) & 0xFF;
                let out_bank = (cmd.get(120) >> 16) & 0xFF;
                let in_start = in_bank * BANK_UNITS;
                let in_end = in_start + cmd.low(134);
                let out_start = out_bank * BANK_UNITS;
                let out_end = out_start + cmd.get(116);
                assert!(in_end <= limit && out_end <= limit, "{spec:?}: input conversion exceeds SRAM");
                assert!(
                    in_end <= out_start || out_end <= in_start,
                    "{spec:?}: input conversion SRAM overlaps ({in_start:#x}..{in_end:#x} vs {out_start:#x}..{out_end:#x})"
                );
            }
        }
    }

    #[test]
    fn compaction_scratch_stays_in_its_bank() {
        let spec = ConvSpec { c: 16, n: 16, h: 32, w: 32, k: 1, s: 1, depthwise: false };
        let q = vec![1i8; spec.n * spec.c * spec.k * spec.k];
        let scale = vec![1.0f32; spec.n];
        let bias = vec![0.0f32; spec.n];
        let data = ConvData { q: &q, scale: &scale, bias: &bias, inv: 1.0, off: 0.0 };
        let graph = match compile_conv(spec, &data) {
            Ok(g) => g,
            Err(TargetError::Unsupported { .. }) => return,
            Err(e) => panic!("unexpected error {e}"),
        };
        let cmds = dxcc_command::decode(&graph.rmap).unwrap();
        let size = |name: &str| graph.memory.iter().find(|m| m.name == name).unwrap().size as u64;
        let regions = crate::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
        assert_eq!(crate::m1a_check::check(&cmds, &regions), Vec::<String>::new());
        let elems: Vec<&Command> = cmds.iter().filter(|cmd| cmd.get(0) == crate::m1a::CLS_ELEMENTWISE).collect();
        assert!(!elems.is_empty());
        let limit = SRAM_BANKS as u32 * BANK_UNITS;
        for cmd in elems {
            let in_bank = cmd.get(120) & 0xFF;
            let out_bank = (cmd.get(120) >> 16) & 0xFF;
            let in_units = if cmd.get(134) != 0 { cmd.low(134) } else { cmd.high(86) * cmd.low(86) };
            let out_units = cmd.low(116);
            assert!((1..=BANK_UNITS).contains(&out_units), "compact_copy output units {out_units} exceed bank");
            let in_start = in_bank * BANK_UNITS;
            let in_end = in_start + in_units;
            let out_start = out_bank * BANK_UNITS;
            let out_end = out_start + out_units;
            assert!(in_end <= limit && out_end <= limit, "compact_copy exceeds SRAM");
            assert!(
                in_end <= out_start || out_end <= in_start,
                "compact_copy SRAM overlaps ({in_start:#x}..{in_end:#x} vs {out_start:#x}..{out_end:#x})"
            );
        }
    }

    #[test]
    fn residual_banks_hold_the_residual() {
        for spec in [
            ConvSpec { c: 64, n: 256, h: 32, w: 64, k: 1, s: 1, depthwise: false },
            ConvSpec { c: 64, n: 2048, h: 32, w: 64, k: 3, s: 1, depthwise: false },
        ] {
            let steps = match conv_steps_gap(spec, true, true, true) {
                Ok(s) => s,
                Err(TargetError::Unsupported { .. }) => continue,
                Err(e) => panic!("{spec:?}: unexpected error {e}"),
            };
            for p in &steps {
                let mut spans = vec![
                    ("in0", p.in_bank[0], banks(p.in_bytes(0))),
                    ("out0", p.out_bank[0], banks(p.out_bytes(0, true))),
                    ("res0", p.res_bank[0], banks(p.res_bytes(0))),
                    ("w0", p.weight_bank, p.w_banks(p.chans[0])),
                ];
                if !p.single() {
                    if !p.chan_split || p.spec.depthwise {
                        spans.push(("in1", p.in_bank[1], banks(p.in_bytes(1))));
                    }
                    spans.push(("out1", p.out_bank[1], banks(p.out_bytes(1, true))));
                    spans.push(("res1", p.res_bank[1], banks(p.res_bytes(1))));
                    if p.chan_split || p.own_weights {
                        spans.push(("w1", p.weight_bank1, p.w_banks(p.chans[1])));
                    }
                }
                for (i, &(na, a0, al)) in spans.iter().enumerate() {
                    assert!(a0 + al <= SRAM_BANKS, "{spec:?}: {na} banks {a0}..{} exceed {SRAM_BANKS}", a0 + al);
                    for &(nb, b0, bl) in &spans[i + 1..] {
                        assert!(a0 + al <= b0 || b0 + bl <= a0, "{spec:?}: {na} ({a0}..{}) overlaps {nb} ({b0}..{})", a0 + al, b0 + bl);
                    }
                }
            }
        }
    }

    #[test]
    fn channel_split_fetches_partial_weight_groups_alone() {
        let single = ConvSpec { c: 64, n: 208, h: 3, w: 4, k: 1, s: 1, depthwise: false };
        assert!(matches!(conv_plan_with(single, false, true), Err(TargetError::Unsupported { .. })));

        for (spec, expected_tiles) in [(single, 2), (ConvSpec { c: 256, n: 464, h: 7, w: 7, k: 3, s: 1, depthwise: false }, 3)] {
            let steps = conv_steps(spec, false, true).unwrap();
            assert_eq!(steps.len(), expected_tiles, "{spec:?}");
            for p in &steps {
                let io = ConvIo { int8_out: true, ..ConvIo::single(p) };
                let cmd = conv_command(p, &io, None);
                for (desc_w, len_w, ctrl_w) in [(130, 131, 125), (215, 216, 210)] {
                    if cmd.get(desc_w) != 0 {
                        let ctrl = cmd.get(ctrl_w);
                        assert_eq!(ctrl & !0x18fd, 0, "{spec:?}: invalid bits in word {ctrl_w} ({ctrl:#x})");
                        let part_lanes = ((ctrl >> 11) & 3) as usize * 16;
                        let fetched_bytes = cmd.high(len_w) as usize * 64;
                        if part_lanes != 0 {
                            assert_eq!(
                                fetched_bytes,
                                p.k_bytes() * part_lanes,
                                "{spec:?}: word {ctrl_w} partial {part_lanes} lanes disagrees with {fetched_bytes} fetched bytes"
                            );
                        } else {
                            assert!(
                                fetched_bytes.is_multiple_of(p.k_bytes() * LANES),
                                "{spec:?}: full fetch of {fetched_bytes} bytes is not whole 64-lane groups"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn full_padded_last_group_does_not_prefetch_or_set_bit_13() {
        for (spec, int8_out) in [
            (ConvSpec { c: 3, n: 80, h: 8, w: 8, k: 3, s: 1, depthwise: false }, true),
            (ConvSpec { c: 3, n: 96, h: 8, w: 8, k: 3, s: 1, depthwise: false }, false),
            (ConvSpec { c: 27, n: 80, h: 8, w: 8, k: 1, s: 1, depthwise: false }, true),
            (ConvSpec { c: 3, n: 80, h: 128, w: 128, k: 3, s: 1, depthwise: false }, true),
        ] {
            let steps = conv_steps(spec, false, int8_out).unwrap();
            assert!(!steps.is_empty(), "{spec:?}");
            for p in &steps {
                assert!(!p.prefetch, "{spec:?}: full-padded last group must not prefetch");
                let io = ConvIo { int8_out, ..ConvIo::single(p) };
                let cmd = conv_command(p, &io, None);
                if cmd.get(130) != 0 {
                    let w125 = cmd.get(125);
                    assert_eq!(w125, 0x41, "{spec:?}: expected 0x41 in word 125, got {w125:#x}");
                    assert_eq!(
                        cmd.high(131) as usize * 64,
                        p.k_bytes() * p.pe_lanes(0),
                        "{spec:?}: fetch length must cover whole 64-lane groups"
                    );
                }
            }
        }
        let partial_spec = ConvSpec { c: 16, n: 80, h: 8, w: 8, k: 3, s: 1, depthwise: false };
        let steps = conv_steps(partial_spec, false, true).unwrap();
        assert_eq!(steps.len(), 1);
        assert!(steps[0].prefetch);
        let io = ConvIo { int8_out: true, ..ConvIo::single(&steps[0]) };
        let cmd = conv_command(&steps[0], &io, None);
        assert_eq!(cmd.get(125), 0x841);
        assert_eq!(cmd.high(131) as usize * 64, steps[0].k_bytes() * 16);
    }
}
