// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Graphs of several layers on M1A: linear layers over one or two pixels, elementwise commands on
//! FP32 tensors, quantizers from FP32 tensors to INT8 and a dequantizer. Each tensor sits at an
//! explicit position of the OUTPUT region (64-byte units); the graph output is the tensor at 0.
//!
//! The word layouts come from reference compiles of small graphs (tools/oracle/fusion_refs.py):
//! constant and tensor operands, Sigmoid and SiLU, elementwise chains, elementwise results that
//! feed a linear layer, and linear layers over [1, K, 1, 2] inputs. Every elementwise command reads
//! FP32 operands from DRAM into SRAM bank 0 (and bank 2 for a second operand), writes its result
//! to bank 1, and is followed by a store; intermediate results stay FP32 (`ELEMENTWISE` and
//! `STORE`), so a chain of elementwise commands never requantizes.

use crate::m1a::{
    self, CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, DMA_INT8_IN, LANES, NO_EVENT, NONE4, Placement, sram,
    store, units, unsupported,
};
use crate::m1a_pack::{self, Width, Widths};
use crate::m1a_rows;
use crate::{LinearSpec, MemRegion, NpuGraph, TargetError, TensorLayout};
use dxcc_command::{Command, encode};

/// OPAQUE descriptor class of an elementwise command's second operand load.
const DMA_SECOND: u32 = 0x0301;

/// A piecewise-linear activation: 15 ascending breakpoints, then the slope and intercept of each
/// of the 16 segments (segment i covers breaks[i - 1] <= x < breaks[i]).
#[derive(Clone, Debug, PartialEq)]
pub struct Pwl {
    pub breaks: [f32; 15],
    pub slope: [f32; 16],
    pub icpt: [f32; 16],
}

impl Pwl {
    /// y = slope * x on every segment.
    pub fn linear(slope: f32) -> Pwl {
        Pwl { breaks: std::array::from_fn(|i| i as f32 - 7.0), slope: [slope; 16], icpt: [0.0; 16] }
    }
    pub(crate) fn write(&self, c: &mut Command) {
        for (i, v) in self.breaks.iter().enumerate() {
            c.set_f32(24 + i, *v);
        }
        for i in 0..16 {
            c.set_f32(39 + i, self.slope[i]);
            c.set_f32(55 + i, self.icpt[i]);
        }
    }
    pub(crate) fn check(&self) -> Result<(), TargetError> {
        let finite = self.breaks.iter().chain(&self.slope).chain(&self.icpt).all(|v| v.is_finite());
        if !finite || self.breaks.windows(2).any(|w| w[0] > w[1]) {
            return Err(TargetError::Invalid("activation table: breakpoints must be finite and ascending".into()));
        }
        Ok(())
    }
}

/// A tensor in the OUTPUT region (or, with `input`, the FP32 graph input in the INPUT region):
/// `ch` FP32 or INT8 values starting at unit `at`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub at: u32,
    pub ch: usize,
    pub int8: bool,
    pub input: bool,
}

impl Tensor {
    pub fn units(&self) -> u32 {
        units(if self.int8 { self.ch } else { 4 * self.ch })
    }
    /// Channels [from, from + ch) of this tensor.
    pub fn slice(&self, from: usize, ch: usize) -> Tensor {
        assert!(from + ch <= self.ch && from.is_multiple_of(LANES), "slice out of range or unaligned");
        Tensor { at: self.at + units(if self.int8 { from } else { 4 * from }), ch, ..*self }
    }
    /// Row r of a tensor holding `rows` rows back to back.
    pub fn row(&self, r: usize, rows: usize) -> Tensor {
        let ch = self.ch / rows;
        self.slice(r * ch, ch)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Mul,
}

impl Binary {
    /// Operation bits of word 13.
    fn bits(self) -> u32 {
        match self {
            Binary::Add => 0x6000,
            Binary::Mul => 0xA000,
        }
    }
}

/// The second operand of an elementwise command.
#[derive(Clone, Copy)]
enum Second<'a> {
    None,
    Tensor(&'a Tensor),
    /// FP32 constants at this unit of the weight section
    Weight(u32),
}

/// Builds the command stream, weight section and memory map of one graph.
pub struct GraphBuilder {
    cmds: Vec<Command>,
    weight: Vec<u8>,
    layer: u32,
    top: u32,
    input: Option<(usize, usize)>,
    output: Tensor,
    /// Descriptions of the graph input and output when they are not rank-2 FP32 vectors.
    input_layout: Option<TensorLayout>,
    output_layout: Option<TensorLayout>,
    /// Weight width of the linear layers added next, and the (layer, width) of every packed one.
    bits: u8,
    packed: Vec<(u32, u8)>,
}

/// An INT8 tensor over `pixels` pixels stored in blocks of 64 channels, `[K / 64][pixels][64]`,
/// in the OUTPUT region (or, with `input`, the graph input): the input layout of a linear layer
/// over many pixels (see [`m1a_rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blocks {
    pub at: u32,
    pub k: usize,
    pub pixels: usize,
    pub input: bool,
}

/// FP32 values one elementwise command takes per operand (one SRAM bank).
pub const ELEMENTWISE_CHUNK: usize = m1a::BANK_UNITS as usize * m1a::UNIT / 4;

/// Values one quantizer or dequantizer takes: these commands carry the channel count in 16-bit
/// halves, and a count of 32768 gave wrong results on a DX-M1.
pub const QUANT_CHUNK: usize = ELEMENTWISE_CHUNK / 2;

/// Ranges (start, length) of at most `step` values covering `total`.
fn chunks_of(total: usize, step: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..total).step_by(step).map(move |from| (from, step.min(total - from)))
}

/// Ranges (start, length) of at most [`ELEMENTWISE_CHUNK`] values covering `total`.
fn chunks(total: usize) -> impl Iterator<Item = (usize, usize)> {
    chunks_of(total, ELEMENTWISE_CHUNK)
}

impl GraphBuilder {
    /// A graph whose output is `out_ch` FP32 values at the start of the OUTPUT region.
    pub fn new(out_ch: usize) -> GraphBuilder {
        let output = Tensor { at: 0, ch: out_ch, int8: false, input: false };
        GraphBuilder {
            cmds: Vec::new(),
            weight: Vec::new(),
            layer: 0,
            top: output.units(),
            input: None,
            output,
            input_layout: None,
            output_layout: None,
            bits: 8,
            packed: Vec::new(),
        }
    }

    /// Weight width of the linear layers added from now on: 8 stores INT8, 6, 4 and 2 store
    /// packed weights (see [`m1a_pack`]), whose values must lie on that width's grid.
    pub fn weight_bits(&mut self, bits: u8) -> Result<(), TargetError> {
        if !m1a_pack::WIDTHS.contains(&bits) {
            return Err(TargetError::Invalid(format!("weight width {bits} (2, 4, 6 or 8)")));
        }
        self.bits = bits;
        Ok(())
    }

    /// A new linear layer's id; it is packed at finish when the current width is below 8.
    fn linear_layer(&mut self) -> u32 {
        let l = self.next_layer();
        if self.bits != 8 {
            self.packed.push((l, self.bits));
        }
        l
    }

    pub fn output(&self) -> Tensor {
        self.output
    }
    fn alloc(&mut self, ch: usize, int8: bool) -> Result<Tensor, TargetError> {
        if ch == 0 || !ch.is_multiple_of(LANES) {
            return unsupported(format!("tensors of {ch} channels (multiples of 64 only)"));
        }
        let t = Tensor { at: self.top, ch, int8, input: false };
        self.top += t.units();
        Ok(t)
    }

    /// The graph input: a rank-2 [1, K] FP32 vector that elementwise commands read straight from
    /// the INPUT region (no INT8 conversion). Slices of it are separate operands.
    pub fn input_f32(&mut self, k: usize) -> Result<Tensor, TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the graph input must come first, once".into()));
        }
        if k == 0 || !k.is_multiple_of(LANES) {
            return unsupported(format!("graph inputs of {k} channels (multiples of 64 only)"));
        }
        self.input = Some((k, 4 * k));
        Ok(Tensor { at: 0, ch: k, int8: false, input: true })
    }

    /// FP32 values appended to the weight section on a 64-byte boundary; their position in units.
    fn constant(&mut self, v: &[f32]) -> u32 {
        self.weight.resize(self.weight.len().next_multiple_of(m1a::UNIT), 0);
        let at = units(self.weight.len());
        self.weight.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        self.weight.resize(self.weight.len().next_multiple_of(m1a::UNIT), 0);
        at
    }
    pub fn alloc_f32(&mut self, ch: usize) -> Result<Tensor, TargetError> {
        self.alloc(ch, false)
    }
    pub fn alloc_i8(&mut self, ch: usize) -> Result<Tensor, TargetError> {
        self.alloc(ch, true)
    }
    fn next_layer(&mut self) -> u32 {
        let l = self.layer;
        self.layer += 1;
        l
    }
    fn push(&mut self, mut c: Command, layer: u32) {
        c.set_halves(2, layer, self.cmds.len() as u32);
        self.cmds.push(c);
    }

    /// The graph input: a rank-2 [1, K] FP32 vector converted to INT8 with (inv, off) into `dst`.
    pub fn input_flat(&mut self, k: usize, inv: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the input conversion must come first, once".into()));
        }
        if !dst.int8 || dst.ch != k || !k.is_multiple_of(LANES) {
            return Err(TargetError::Invalid(format!("input of {k} channels into {dst:?}")));
        }
        let p = m1a::plan(LinearSpec { k, n: LANES, flat_input: true })?;
        let layer = self.next_layer();
        self.push(m1a::input_convert(&p, inv, off), layer);
        let mut st = m1a::store_input(&p);
        st.set(141, dst.at);
        self.push(st, layer);
        self.input = Some((k, m1a::ceil_div(k, LANES) * LANES * 4));
        Ok(())
    }

    /// The graph input: `pixels` rank-2 FP32 vectors of K back to back ([1, pixels * K]), converted
    /// to INT8 with (inv, off) into `dst` in the layout a linear layer over `pixels` reads.
    pub fn input_pixels(&mut self, k: usize, pixels: usize, inv: f32, off: f32, dst: Tensor) -> Result<(), TargetError> {
        if pixels == 1 {
            return self.input_flat(k, inv, off, dst);
        }
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the input conversion must come first, once".into()));
        }
        if !dst.int8 || dst.ch != k * pixels || !k.is_multiple_of(LANES) {
            return Err(TargetError::Invalid(format!("input of {pixels} x {k} channels into {dst:?}")));
        }
        let (kc, px, k32) = ((k / LANES) as u32, pixels as u32, k as u32);
        let layer = self.next_layer();
        let mut c = Command::default();
        c.set(0, CLS_INPUT_CONVERT);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, 0x60_0088); // OPAQUE conversion flags
        c.set(14, 0x7F);
        c.set(15, 0xFFFF_FF80); // INT8 clamp 127 / -128
        c.set_f32(17, inv);
        c.set_f32(18, off);
        c.set(83, 0x81); // OPAQUE
        c.set_halves(85, 4 * kc * px, 4);
        c.set_halves(86, 4 * kc, px);
        c.set(87, 0x4_0000);
        c.set(92, 0x8001_0004); // OPAQUE
        c.set_halves(94, k32, k32);
        c.set_halves(95, px, 1);
        c.set(96, px);
        c.set_halves(97, k32, px);
        c.set(98, 0x1_0000);
        c.set(101, 0x21); // OPAQUE
        c.set(102, 0x41_0000); // OPAQUE
        c.set(113, 0x2000_0000);
        c.set(116, kc * px);
        c.set(118, 0x1E00); // OPAQUE
        c.set(119, 0x4000_0001); // OPAQUE
        c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
        c.set(125, 1);
        c.set_halves(134, m1a::DMA, 4 * kc * px); // FP32 input, 64-byte units
        c.set(135, 4 * kc * px);
        c.set(137, 4 * kc * px);
        c.set(138, sram(0));
        Self::second_block(&mut c, kc * px);
        c.set(205, NONE4); // no PE1 banks
        self.push(c, layer);
        let mut st = Command::default();
        st.set(0, CLS_STORE_INPUT);
        st.set_halves(94, k32, 0);
        st.set(120, NONE4);
        st.set(125, 2);
        store(&mut st, 139, kc * px, dst.at, sram(1));
        st.set(205, NONE4);
        self.push(st, layer);
        self.input = Some((k * pixels, k * pixels * 4));
        Ok(())
    }

    /// y = S (W x) + b over `pixels` input vectors stored back to back in `x` (INT8), written to
    /// `out` as `pixels` FP32 rows of N. q is N x K row-major.
    pub fn linear(&mut self, x: Tensor, pixels: usize, q: &[i8], s: &[f32], b: &[f32], out: Tensor) -> Result<(), TargetError> {
        if !x.int8 || out.int8 || x.input || out.input || !x.ch.is_multiple_of(pixels) || !out.ch.is_multiple_of(pixels) {
            return Err(TargetError::Invalid(format!("linear from {x:?} to {out:?} over {pixels} pixels")));
        }
        let (k, n) = (x.ch / pixels, out.ch / pixels);
        let base = units(self.weight.len());
        let nq = m1a::ceil_div(n, 16) * 16;
        let layer = self.linear_layer();
        let place = Placement {
            layer: Some(layer),
            dram_in: Some(x.at),
            dram_out: Some(out.at),
            weights: Some((base, base + (nq / 16) as u32, base + units(8 * nq))),
        };
        let p = m1a::plan_placed(LinearSpec { k, n, flat_input: false }, pixels, place)?;
        self.weight.extend(m1a::pack_weights(&p, q, s, b)?);
        for c in m1a::tile_commands(&p, self.cmds.len()) {
            self.cmds.push(c);
        }
        Ok(())
    }

    /// The graph input as INT8 blocks over `pixels` pixels of K channels: the device's own INT8
    /// values, written by the host (the `FORMATTED` encoding of DEEPX's uint8-input graphs).
    /// `layout` describes it to the runtime (logical shape and encoding).
    pub fn input_blocks(&mut self, k: usize, pixels: usize, layout: TensorLayout) -> Result<Blocks, TargetError> {
        if self.input.is_some() || !self.cmds.is_empty() {
            return Err(TargetError::Invalid("the graph input must come first, once".into()));
        }
        if k == 0 || !k.is_multiple_of(LANES) || layout.size != k * pixels {
            return Err(TargetError::Invalid(format!("blocked input of {pixels} x {k} channels described as {layout:?}")));
        }
        self.input = Some((k * pixels, k * pixels));
        self.input_layout = Some(layout);
        Ok(Blocks { at: 0, k, pixels, input: true })
    }

    pub fn alloc_blocks(&mut self, k: usize, pixels: usize) -> Result<Blocks, TargetError> {
        let t = self.alloc_i8(k * pixels)?;
        Ok(Blocks { at: t.at, k, pixels, input: false })
    }

    /// Describe the graph output to the runtime instead of as a rank-2 FP32 vector.
    pub fn output_layout(&mut self, layout: TensorLayout) {
        self.output_layout = Some(layout);
    }

    /// y = S (W x) + b for pixels [first, first + count) of the blocked INT8 tensor `x`, written
    /// to `out` as `count` FP32 rows of N (q is N x K row-major), tiled as DEEPX tiles its
    /// many-pixel compiles.
    pub fn linear_rows(&mut self, x: Blocks, px: (usize, usize), w: (&[i8], &[f32], &[f32]), out: Tensor) -> Result<(), TargetError> {
        self.linear_rows_split(x, px, w, (out, None))
    }

    /// As [`Self::linear_rows`], with the rows from pixel `s` on (counted from `first`) written
    /// to the second tensor instead: `outs` = (rows before s, Some((s, rows from s))).
    pub fn linear_rows_split(
        &mut self,
        x: Blocks,
        (first, count): (usize, usize),
        (q, s, b): (&[i8], &[f32], &[f32]),
        (out, second): (Tensor, Option<(usize, Tensor)>),
    ) -> Result<(), TargetError> {
        let rows = second.map_or(count, |(s, _)| s);
        if first + count > x.pixels || out.int8 || out.input || rows == 0 || rows > count || !out.ch.is_multiple_of(rows) {
            return Err(TargetError::Invalid(format!("linear over pixels {first}+{count} of {x:?} into {out:?}")));
        }
        let (k, n) = (x.k, out.ch / rows);
        let mut p = m1a_rows::plan_rows(k, n, count)?;
        if let Some((s, _)) = second
            && 2 * s == count
            && !(0..p.groups.len()).any(|g| p.groups[..g].iter().sum::<usize>() == s)
        {
            // halves that do not meet at a group boundary: the half's groups, once per half
            let mut h = m1a_rows::plan_rows(k, n, s)?;
            h.groups = h.groups.repeat(2);
            h.pixels = count;
            p = h;
        }
        let split = match second {
            None => None,
            Some((s, t)) => {
                let starts: Vec<usize> = (0..p.groups.len()).map(|g| p.groups[..g].iter().sum()).collect();
                if t.int8 || t.input || t.ch != (count - s) * n || !starts.contains(&s) {
                    return unsupported(format!("rows from pixel {s} into {t:?}: not a pixel-group boundary of {:?}", p.groups));
                }
                Some((s, t.at))
            }
        };
        let base = units(self.weight.len());
        p.place = m1a_rows::RowPlace {
            layer: self.linear_layer(),
            input: (x.at, x.pixels, first, x.input),
            output: (out.at, units(4 * n)),
            split,
            weights: (base, base + (n / 16) as u32, base + units(8 * n)),
        };
        self.weight.extend(m1a::pack_kn(n, k, k, q, s, b)?);
        for c in m1a_rows::commands(&p, self.cmds.len()) {
            self.cmds.push(c);
        }
        Ok(())
    }

    /// INT8 blocks of `count` FP32 rows of K channels (`src`, OUTPUT region): q = clamp(round(
    /// r15(r15(t15(x) inv) + off))) into pixels [first, first + count) of `dst`, a few pixels
    /// per command (one layer per command and its store).
    pub fn convert_rows(
        &mut self,
        src: Tensor,
        count: usize,
        (inv, off): (f32, f32),
        dst: Blocks,
        first: usize,
    ) -> Result<(), TargetError> {
        let k = dst.k;
        if src.int8 || src.input || dst.input || src.ch != count * k || first + count > dst.pixels {
            return Err(TargetError::Invalid(format!("conversion of {src:?} ({count} rows) into {dst:?} from pixel {first}")));
        }
        let mut done = 0;
        for gs in m1a_rows::conversion_groups(k, count)? {
            let layer = self.next_layer();
            let (c, bank) = m1a_rows::convert(k, gs, (src.at + units(4 * k * done), true), inv, off);
            self.push(c, layer);
            self.push(m1a_rows::store_blocks(k, gs, bank, (dst.at, dst.pixels, first + done)), layer);
            done += gs;
        }
        Ok(())
    }

    /// Results, second operands and quantizer operands live in the OUTPUT region.
    fn check_written(ts: &[&Tensor]) -> Result<(), TargetError> {
        if ts.iter().any(|t| t.input) {
            return Err(TargetError::Invalid(format!("{ts:?}: only a first elementwise operand may read the INPUT region")));
        }
        Ok(())
    }

    /// As [`Self::linear`] with K cut into `parts` equal slices (multiples of 64 channels): one
    /// linear layer per slice, each into its own FP32 tensor, then FP32 adds into `out`. A layer
    /// with a wide input then gets the double-buffered tiling of its narrower slices.
    pub fn linear_split(
        &mut self,
        x: Tensor,
        pixels: usize,
        (q, s, b): (&[i8], &[f32], &[f32]),
        out: Tensor,
        parts: usize,
    ) -> Result<(), TargetError> {
        if parts <= 1 {
            return self.linear(x, pixels, q, s, b, out);
        }
        let (k, n) = (x.ch / pixels.max(1), out.ch / pixels.max(1));
        let kp = k / parts;
        if kp * parts != k || !kp.is_multiple_of(LANES) || q.len() != n * k {
            return unsupported(format!("splitting K={k} into {parts} slices of a multiple of 64 channels"));
        }
        let zeros = vec![0.0; b.len()];
        let mut acc: Option<Tensor> = None;
        for j in 0..parts {
            let qj: Vec<i8> = (0..n).flat_map(|r| q[r * k + j * kp..r * k + (j + 1) * kp].iter().copied()).collect();
            let yj = self.alloc_f32(out.ch)?;
            self.linear(x.slice(pixels * j * kp, pixels * kp), pixels, &qj, s, if j == 0 { b } else { &zeros }, yj)?;
            acc = Some(match acc {
                None => yj,
                Some(a) => {
                    let sum = if j + 1 == parts { out } else { self.alloc_f32(out.ch)? };
                    self.binary(Binary::Add, a, yj, sum)?;
                    sum
                }
            });
        }
        Ok(())
    }

    fn check_f32(ts: &[&Tensor], ch: usize) -> Result<(), TargetError> {
        if ts.iter().any(|t| t.int8 || t.ch != ch) {
            return Err(TargetError::Invalid(format!("elementwise operands {ts:?} must be FP32 of {ch} channels")));
        }
        if units(4 * ch) > m1a::BANK_UNITS {
            return unsupported(format!("elementwise commands over {ch} channels (one SRAM bank per operand)"));
        }
        Ok(())
    }

    /// Words shared by the elementwise, quantizer and dequantizer commands.
    fn common(c: &mut Command) {
        c.set(92, 0x8001_0004); // OPAQUE
        c.set(102, 0x41_0000); // OPAQUE
        c.set(125, 1);
        c.set(205, NONE4);
    }

    /// Second-block words of the elementwise and quantizer commands (OPAQUE).
    fn second_block(c: &mut Command, last: u32) {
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
        c.set(210, 1);
    }

    /// Operand loads: the first operand into bank 0 (unary) or bank 2 (binary), the second into
    /// bank 0; a constant operand instead comes from the weight section into bank 2 and the first
    /// operand stays in bank 0. A first operand in the INPUT region loads with descriptor class
    /// 0x4001 (as the input conversion's FP32 load), one in the OUTPUT region with 0xC001.
    fn loads(c: &mut Command, a: &Tensor, b: Second) {
        let u = a.units();
        let first = match b {
            Second::None => NO_EVENT,
            Second::Tensor(b) => {
                c.set_halves(126, DMA_SECOND, u);
                c.set(127, u);
                c.set(128, b.at);
                c.set(129, sram(0));
                2
            }
            Second::Weight(at) => {
                c.set(130, m1a::DMA);
                c.set_halves(131, u, u);
                c.set(132, at);
                c.set(133, sram(2));
                2
            }
        };
        c.set_halves(134, if a.input { m1a::DMA } else { DMA_INT8_IN }, u);
        c.set(135, u);
        c.set(136, a.at);
        c.set(137, u);
        c.set(138, sram(if matches!(b, Second::Tensor(_)) { 2 } else { 0 }));
        c.set_bytes(120, [0, NO_EVENT, 1, first]);
    }

    fn store_after(&mut self, out: &Tensor, layer: u32, int8: bool) {
        self.store_strided(out, out.ch, layer, int8, None);
    }

    /// Store of `ch` values from SRAM bank 1; with `plane = (i, n)` the 64-value groups go to
    /// plane i of n planes interleaved every 64 values in `out` (one unit each, n units apart).
    fn store_strided(&mut self, out: &Tensor, ch: usize, layer: u32, int8: bool, plane: Option<(usize, usize)>) {
        let mut c = Command::default();
        c.set(0, if int8 { CLS_STORE_INPUT } else { CLS_STORE });
        c.set_halves(94, ch as u32, 0);
        c.set(120, NONE4);
        c.set(125, 2);
        match plane {
            None => store(&mut c, 139, out.units(), out.at, sram(1)),
            Some((i, n)) => {
                c.set_halves(139, 0x4000 | (ch / LANES) as u32, 1);
                c.set(140, n as u32);
                c.set(141, out.at + i as u32);
                c.set(142, 1);
                c.set(143, sram(1));
            }
        }
        c.set(205, NONE4);
        self.push(c, layer);
    }

    /// FP32 elementwise command (w13 op flags, scales w17 / w21) plus its store.
    fn elementwise(&mut self, flags: u32, a: &Tensor, b: Second, s: f32, pwl: Option<&Pwl>, out: &Tensor) {
        let u = a.units();
        let mut c = Command::default();
        c.set(0, CLS_ELEMENTWISE);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, flags);
        c.set_f32(17, s);
        if let Some(p) = pwl {
            p.write(&mut c);
        }
        c.set(83, 1);
        c.set_halves(85, u, u);
        c.set_halves(86, u, 1);
        if !matches!(b, Second::None) {
            c.set_f32(21, 1.0);
            c.set(87, 1);
            c.set_halves(88, u, u);
            c.set(89, 0x1_0000);
        }
        Self::common(&mut c);
        if matches!(b, Second::Weight(_)) {
            c.set(125, 0x41); // as a linear tile that fetches weights
        }
        c.set_halves(94, LANES as u32, 0);
        c.set(113, 0x2000_0000 | u);
        c.set(114, u);
        c.set(115, 1);
        c.set(116, u);
        c.set(118, 4); // OPAQUE
        Self::loads(&mut c, a, b);
        Self::second_block(&mut c, u);
        let layer = self.next_layer();
        self.push(c, layer);
        self.store_after(out, layer, false);
    }

    /// The graph input: a rank-2 [1, K] FP32 vector kept in FP32 as out = s * x, read by an
    /// elementwise command straight from the INPUT region (no INT8 conversion).
    pub fn input_scaled(&mut self, k: usize, s: f32, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&out], k)?;
        let x = self.input_f32(k)?;
        self.scale(x, s, out)
    }

    /// out = s * a (FP32).
    pub fn scale(&mut self, a: Tensor, s: f32, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &out], a.ch)?;
        Self::check_written(&[&out])?;
        self.elementwise(0x80, &a, Second::None, s, None, &out);
        Ok(())
    }

    /// out = a op b (FP32). `b` must lie in the OUTPUT region.
    pub fn binary(&mut self, op: Binary, a: Tensor, b: Tensor, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &b, &out], a.ch)?;
        Self::check_written(&[&b, &out])?;
        self.elementwise(op.bits() | 0x80, &a, Second::Tensor(&b), 1.0, None, &out);
        Ok(())
    }

    /// out = a * c (FP32) with `c` a constant of one value per channel, stored in the weight
    /// section and fetched by the command itself (as DEEPX's compiler feeds the per-channel
    /// multipliers of a depthwise 1 x 1 convolution).
    pub fn mul_const(&mut self, a: Tensor, c: &[f32], out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &out], a.ch)?;
        Self::check_written(&[&out])?;
        if c.len() != a.ch || c.iter().any(|v| !v.is_finite()) {
            return Err(TargetError::Invalid(format!("constant of {} values for {} channels", c.len(), a.ch)));
        }
        let at = self.constant(c);
        self.elementwise(Binary::Mul.bits() | 0x80, &a, Second::Weight(at), 1.0, None, &out);
        Ok(())
    }

    /// out = pwl(a) (FP32).
    pub fn act(&mut self, a: Tensor, pwl: &Pwl, out: Tensor) -> Result<(), TargetError> {
        Self::check_f32(&[&a, &out], a.ch)?;
        Self::check_written(&[&out])?;
        pwl.check()?;
        self.elementwise(0x1080, &a, Second::None, 1.0, Some(pwl), &out);
        Ok(())
    }

    /// INT8 quantizer from FP32 DRAM operands: q = clamp(round(f(a, b) + off)) with f a binary
    /// operation or an activation table, then its store.
    fn quantizer(
        &mut self,
        flags: u32,
        a: &Tensor,
        b: Option<&Tensor>,
        off: f32,
        pwl: Option<&Pwl>,
        (out, plane): (&Tensor, Option<(usize, usize)>),
    ) {
        let q = units(a.ch);
        let (u, ch) = (a.units(), a.ch as u32);
        let mut c = Command::default();
        c.set(0, CLS_INPUT_CONVERT);
        c.set(1, 0x4040_2000); // OPAQUE
        c.set(13, flags);
        c.set(14, 0x7F);
        c.set(15, 0xFFFF_FF80); // INT8 clamp 127 / -128
        c.set_f32(17, 1.0);
        if let Some(p) = pwl {
            p.write(&mut c);
        }
        c.set(83, 0x41);
        c.set_halves(85, u, 4);
        c.set_halves(86, u, 1);
        if b.is_some() {
            c.set_f32(19, off);
            c.set_f32(21, 1.0);
            c.set(87, 0x4_0001);
            c.set_halves(88, 4, u);
            c.set(89, 0x1_0004);
        } else {
            c.set(87, 0x4_0000);
        }
        Self::common(&mut c);
        c.set_halves(94, ch, ch);
        c.set(95, 0x1_0001); // OPAQUE (1 x 1 spatial)
        c.set(96, 1);
        c.set_halves(97, ch, 1);
        c.set(98, 0x1_0000);
        c.set(101, 0x21); // OPAQUE
        c.set(113, 0x2000_0000);
        c.set(116, q);
        c.set(118, 0x1E00); // OPAQUE
        c.set(119, 0x4000_0001); // OPAQUE
        Self::loads(&mut c, a, b.map_or(Second::None, Second::Tensor));
        Self::second_block(&mut c, q);
        let layer = self.next_layer();
        self.push(c, layer);
        self.store_strided(out, a.ch, layer, true, plane);
    }

    /// `out` takes the quantizer's result: the same channel count, or `n` interleaved planes.
    fn check_q(a: &[&Tensor], out: &Tensor, plane: Option<(usize, usize)>) -> Result<(), TargetError> {
        let ch = a[0].ch;
        Self::check_f32(a, ch)?;
        Self::check_written(a)?;
        Self::check_written(&[out])?;
        let want = plane.map_or(ch, |(i, n)| if i < n { n * ch } else { 0 });
        if !out.int8 || out.ch != want {
            return Err(TargetError::Invalid(format!("quantizer output {out:?} must be INT8 of {want} channels")));
        }
        Ok(())
    }

    /// out = clamp(round(a op b + off)) as INT8.
    pub fn quant_binary(&mut self, op: Binary, a: Tensor, b: Tensor, off: f32, out: Tensor) -> Result<(), TargetError> {
        self.quant_binary_plane(op, a, b, off, out, None)
    }

    /// As [`Self::quant_binary`], into plane i of n planes interleaved every 64 channels of `out`
    /// (the input layout of a linear layer over n pixels) when `plane` is `Some((i, n))`.
    pub fn quant_binary_plane(
        &mut self,
        op: Binary,
        a: Tensor,
        b: Tensor,
        off: f32,
        out: Tensor,
        plane: Option<(usize, usize)>,
    ) -> Result<(), TargetError> {
        Self::check_q(&[&a, &b], &out, plane)?;
        self.quantizer(0x60_0088 | op.bits(), &a, Some(&b), off, None, (&out, plane));
        Ok(())
    }

    /// out = clamp(round(pwl(a))) as INT8, optionally into plane i of n interleaved planes.
    pub fn quant_act(&mut self, a: Tensor, pwl: &Pwl, out: Tensor, plane: Option<(usize, usize)>) -> Result<(), TargetError> {
        Self::check_q(&[&a], &out, plane)?;
        pwl.check()?;
        self.quantizer(0x60_1088, &a, None, 0.0, Some(pwl), (&out, plane));
        Ok(())
    }

    /// out = s * a + off (INT8 to FP32).
    pub fn dequant(&mut self, a: Tensor, s: f32, off: f32, out: Tensor) -> Result<(), TargetError> {
        if !a.int8 || out.int8 || a.ch != out.ch || a.input || out.input {
            return Err(TargetError::Invalid(format!("dequantize {a:?} into {out:?}")));
        }
        Self::check_f32(&[&out], out.ch)?;
        let (q, u, ch) = (a.units(), out.units(), a.ch as u32);
        let mut c = Command::default();
        c.set(0, CLS_LINEAR);
        c.set(1, 0x2080_2000); // OPAQUE (no weights)
        c.set(13, 0x80);
        c.set_f32(17, s);
        c.set_f32(18, off);
        c.set(83, 0x40);
        c.set_halves(85, q, 0);
        c.set(92, 0x8001_0004); // OPAQUE
        c.set_halves(94, ch, ch);
        c.set(95, 0x1_0001); // OPAQUE (1 x 1 spatial)
        c.set(96, 1);
        c.set_halves(97, ch, 1);
        c.set(98, 0x1_0000);
        c.set(101, 0x21); // OPAQUE
        c.set(102, 0x41_0000); // OPAQUE
        c.set(113, 0x4000_0004);
        c.set(114, u);
        c.set(115, 4);
        c.set_halves(116, 4, u);
        c.set(118, 0x1E04); // OPAQUE
        c.set(119, 0x4000_0001); // OPAQUE
        c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
        c.set(125, 1);
        c.set_halves(134, DMA_INT8_IN, q);
        c.set(135, q);
        c.set(136, a.at);
        c.set(137, q);
        c.set(138, sram(0));
        c.set(177, 0x8001_0000); // OPAQUE idle-PE marker
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
        let layer = self.next_layer();
        self.push(c, layer);
        self.store_after(&out, layer, false);
        Ok(())
    }

    /// The finished graph: packed layers rewritten (see [`Self::weight_bits`]), commands sealed,
    /// memory regions sized, a rank-2 input and output unless [`Self::input_blocks`] or
    /// [`Self::output_layout`] described them.
    pub fn finish(mut self) -> Result<NpuGraph, TargetError> {
        let (k, input_bytes) = self.input.ok_or_else(|| TargetError::Invalid("graph without an input conversion".into()))?;
        if !self.packed.is_empty() {
            let widths = Widths { layers: self.packed.iter().map(|&(l, b)| (l, Width::Bits(b))).collect(), ..Widths::default() };
            let (weight, _) = m1a_pack::pack(&mut self.cmds, &self.weight, &widths, true)?;
            self.weight = weight;
        }
        for c in &mut self.cmds {
            c.seal();
        }
        let rmap = encode(&mut self.cmds, false);
        let out = self.output;
        let memory = vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: self.weight.len() },
            MemRegion { name: "INPUT", size: input_bytes },
            MemRegion { name: "OUTPUT", size: self.top as usize * m1a::UNIT },
            MemRegion { name: "TEMP", size: 0 },
        ];
        let rank2 = |ch: usize, bytes: usize, name_encoded, region| TensorLayout {
            shape_encoded: vec![1, ch],
            align_unit: 64,
            transpose: None,
            size: bytes,
            name_encoded,
            region,
            formatted: None,
        };
        Ok(NpuGraph {
            commands: self.cmds.len(),
            layers: self.layer as usize,
            input: self.input_layout.unwrap_or_else(|| rank2(k, input_bytes, "%arg0", "INPUT")),
            output: self.output_layout.unwrap_or_else(|| rank2(out.ch, 4 * out.ch, "%out", "OUTPUT")),
            rmap,
            weight: self.weight,
            memory,
            own_lowering: Some("graph built by dxcc's graph builder"),
        })
    }
}

/// A gated feed-forward block y = W2 (SiLU(W1 x) * (W3 x)) with two-plane INT8 inputs to both
/// linear layers. The host passes [x_hi, k * r] (r = x - x_hi, x_hi on the grid of 1 / inv_x);
/// the device splits the down-projection input the same way:
///
/// ```text
/// [x_hi | k r] --convert(inv_x)--> INT8 planes --W13, 2 px--> [g u]_hi, [g u]_lo
/// gu = hi + lo / k;  sg = silu(g);  p = sg * u          (u rows carry inv_p, so p is in steps)
/// q_hi = round(sg * u);  d = -q_hi;  q_lo = round(k (p + d))
/// [q_hi | q_lo] --W2, 2 px--> y_hi, y_lo;  y = y_hi + y_lo / k
/// ```
pub struct TwoPlaneFfn<'a> {
    /// model width (gate/up input, down output) and FFN width
    pub d: usize,
    pub f: usize,
    pub k: f32,
    pub inv_x: f32,
    /// [2f x d]: gate rows, then up rows; per-row scales (up rows already multiplied by inv_p)
    pub q13: &'a [i8],
    pub s13: &'a [f32],
    /// [d x f] and per-row scales (with 1 / inv_p)
    pub q2: &'a [i8],
    pub s2: &'a [f32],
    /// Optional per-row biases of the two linear layers (prefix B; every plane adds them, so a
    /// bias b on the combined output is stored as b k / (k + 1)); `None` stores zeros.
    pub b13: Option<&'a [f32]>,
    pub b2: Option<&'a [f32]>,
    pub silu: &'a Pwl,
    /// Split x into its two planes on the device (graph input [1, d]); otherwise the host passes
    /// [x_hi, k r] ([1, 2d]).
    pub device_split: bool,
    /// Cut the down projection's input into this many slices (see [`GraphBuilder::linear_split`]);
    /// 0 or 1 keeps one linear layer.
    pub down_split: usize,
    /// Weight widths of the gate/up and down projections: 8 for INT8, or 6, 4, 2 for packed
    /// weights (q13 and q2 must then lie on that width's grid).
    pub wbits: [u8; 2],
}

/// Where [`two_plane_ffn_until`] stops: the graph then outputs that intermediate as FP32 (for
/// checks on the device). `Planes` outputs the two INT8 planes of the down-projection input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FfnStage {
    XPlanes,
    GateUp,
    Combined,
    Silu,
    Product,
    Planes,
    Down,
    Out,
}

pub fn two_plane_ffn(m: &TwoPlaneFfn) -> Result<NpuGraph, TargetError> {
    two_plane_ffn_until(m, FfnStage::Out)
}

pub fn two_plane_ffn_until(m: &TwoPlaneFfn, stop: FfnStage) -> Result<NpuGraph, TargetError> {
    use FfnStage::*;
    let (d, f) = (m.d, m.f);
    if m.q13.len() != 2 * f * d || m.s13.len() != 2 * f || m.q2.len() != d * f || m.s2.len() != d {
        return Err(TargetError::Invalid(format!("two-plane FFN tensors do not match d={d}, f={f}")));
    }
    let out_ch = match stop {
        XPlanes => 2 * d,
        GateUp => 4 * f,
        Combined | Planes => 2 * f,
        Silu | Product => f,
        Down => 2 * d,
        Out => d,
    };
    let mut g = GraphBuilder::new(out_ch);
    // the stage's result goes to the graph output, earlier ones to fresh tensors
    let dst = |g: &mut GraphBuilder, s: FfnStage, ch: usize| if s == stop { Ok(g.output()) } else { g.alloc_f32(ch) };
    let xin = g.alloc_i8(2 * d)?;
    if m.device_split {
        // xs = inv_x x; q_hi = round(xs); q_lo = round(k (xs - q_hi)), interleaved every 64 channels
        let xs = g.alloc_f32(d)?;
        g.input_scaled(d, m.inv_x, xs)?;
        split_planes(&mut g, xs, m.k, xin)?;
        if stop == XPlanes {
            let out = g.output();
            g.dequant(xin, 1.0, 0.0, out)?;
            return g.finish();
        }
    } else {
        g.input_pixels(d, 2, m.inv_x, 0.0, xin)?;
    }
    let gu2 = dst(&mut g, GateUp, 4 * f)?;
    let zero13 = vec![0.0; 2 * f];
    g.weight_bits(m.wbits[0])?;
    g.linear(xin, 2, m.q13, m.s13, m.b13.unwrap_or(&zero13), gu2)?;
    g.weight_bits(8)?;
    if stop == GateUp {
        return g.finish();
    }
    let lo = g.alloc_f32(2 * f)?;
    g.scale(gu2.row(1, 2), 1.0 / m.k, lo)?;
    let gu = dst(&mut g, Combined, 2 * f)?;
    g.binary(Binary::Add, gu2.row(0, 2), lo, gu)?;
    if stop == Combined {
        return g.finish();
    }
    let (gate, up) = (gu.slice(0, f), gu.slice(f, f));
    let sg = dst(&mut g, Silu, f)?;
    g.act(gate, m.silu, sg)?;
    if stop == Silu {
        return g.finish();
    }
    let p = dst(&mut g, Product, f)?;
    g.binary(Binary::Mul, sg, up, p)?;
    if stop == Product {
        return g.finish();
    }
    // the down projection reads its two planes interleaved every 64 channels
    let planes = g.alloc_i8(2 * f)?;
    split_product(&mut g, (sg, up), p, m.k, planes)?;
    if stop == Planes {
        let out = g.output();
        g.dequant(planes, 1.0, 0.0, out)?;
        return g.finish();
    }
    let y2 = dst(&mut g, Down, 2 * d)?;
    let zero2 = vec![0.0; d];
    g.weight_bits(m.wbits[1])?;
    g.linear_split(planes, 2, (m.q2, m.s2, m.b2.unwrap_or(&zero2)), y2, m.down_split)?;
    g.weight_bits(8)?;
    if stop == Down {
        return g.finish();
    }
    let ylo = g.alloc_f32(d)?;
    g.scale(y2.row(1, 2), 1.0 / m.k, ylo)?;
    let out = g.output();
    g.binary(Binary::Add, y2.row(0, 2), ylo, out)?;
    g.finish()
}

/// How a many-row graph describes its input and output to the runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowsIo {
    /// DEEPX's forms: a `FORMATTED` INT8 input `[1, D, 2, M]` (the planes as two rows of M
    /// pixels) and an FP32 output `[1, D, 1, M]`, both stored channel-last.
    Formatted,
    /// The same bytes as rank-2 FP32 vectors (`[1, 2 D M / 4]` in, `[1, M D]` out), for runtimes
    /// that copy tensors as they are.
    Raw,
}

/// Scale and bias of a `FORMATTED` INT8 input: the host's uint8 value u stands for the INT8
/// value u - 128 (DEEPX's compiler writes 1 - 2^-16 and -128).
pub const FORMATTED_SCALE_BIAS: (f64, f64) = (1.0 - 1.0 / 65536.0, -128.0);

/// Logical shapes of the input and output of [`two_plane_ffn_rows`].
pub fn ffn_rows_shapes(d: usize, rows: usize, io: RowsIo, out_ch: usize) -> (Vec<usize>, Vec<usize>) {
    match io {
        RowsIo::Formatted => (vec![1, d, 2, rows], vec![1, out_ch / rows, 1, rows]),
        RowsIo::Raw => (vec![1, 2 * d * rows / 4], vec![1, out_ch]),
    }
}

/// The feed-forward block of [`TwoPlaneFfn`] over `rows` tokens at once (a prefill block). The
/// host writes both INT8 planes of every token, q_hi = round(xs) and q_lo = round(k (xs - q_hi))
/// with xs = x inv_x, as blocks over 2 M pixels (pixel p < M: plane 0 of token p; p >= M: plane 1
/// of token p - M). The FFN width goes through in chunks of `chunk` channels, so the scratch
/// holds one chunk's rows and the OUTPUT region stays small:
///
/// ```text
/// per chunk of channels:  x blocks --W1, 2M px--> g rows (hi | lo);  --W3--> u rows (hi | lo)
///                         elementwise, one SRAM bank at a time: g = hi + lo / k;  u = hi + lo / k;
///                         p = silu(g) * u;  r = p - round(p)
///                         round(p), round(k r) --convert--> the chunk's blocks of the down input
/// down input --W2, pixels < M--> output rows;  --W2, pixels >= M--> lo rows (in the dead scratch)
/// output += lo / k  ->  rows [M][D]
/// ```
///
/// `stop` may end the graph after the gate/up rows (`GateUp`: [g | u] rows) or the product
/// (`Product`), both with one chunk only, or after the down projection (`Down`: hi and lo rows).
pub fn two_plane_ffn_rows(m: &TwoPlaneFfn, rows: usize, chunk: usize, stop: FfnStage, io: RowsIo) -> Result<NpuGraph, TargetError> {
    use FfnStage::*;
    let (d, f) = (m.d, m.f);
    if m.q13.len() != 2 * f * d || m.s13.len() != 2 * f || m.q2.len() != d * f || m.s2.len() != d {
        return Err(TargetError::Invalid(format!("two-plane FFN tensors do not match d={d}, f={f}")));
    }
    let chunk = chunk.min(f);
    if rows < 2 || !f.is_multiple_of(LANES) || !d.is_multiple_of(LANES) || chunk < 2 * LANES || !chunk.is_multiple_of(LANES) {
        return unsupported(format!("a {rows}-row feed-forward block with d={d}, f={f} in chunks of {chunk}"));
    }
    if matches!(stop, GateUp | Product) && chunk != f {
        return unsupported("the gate-up and product stages of a block in several chunks");
    }
    let a = rows * f; // values of one plane's gate (or up) rows
    let out_ch = match stop {
        GateUp => 4 * a,
        Product => a,
        Down => 2 * rows * d,
        Out => rows * d,
        s => return unsupported(format!("stage {s:?} of a many-row feed-forward block")),
    };
    let mut g = GraphBuilder::new(out_ch);
    let (in_shape, out_shape) = ffn_rows_shapes(d, rows, io, out_ch);
    let (input, output) = match io {
        RowsIo::Formatted => (
            TensorLayout {
                shape_encoded: vec![1, 2, rows, d],
                align_unit: 64,
                transpose: Some("CHANNEL_FIRST_TO_LAST"),
                size: 2 * rows * d,
                name_encoded: "%arg0",
                region: "INPUT",
                formatted: Some(FORMATTED_SCALE_BIAS),
            },
            TensorLayout {
                shape_encoded: vec![1, 1, rows, out_shape[1]],
                align_unit: 64,
                transpose: Some("CHANNEL_LAST_TO_FIRST"),
                size: 4 * out_ch,
                name_encoded: "%out",
                region: "OUTPUT",
                formatted: None,
            },
        ),
        RowsIo::Raw => (
            TensorLayout {
                shape_encoded: in_shape,
                align_unit: 64,
                transpose: None,
                size: 2 * rows * d,
                name_encoded: "%arg0",
                region: "INPUT",
                formatted: None,
            },
            TensorLayout {
                shape_encoded: out_shape,
                align_unit: 64,
                transpose: None,
                size: 4 * out_ch,
                name_encoded: "%out",
                region: "OUTPUT",
                formatted: None,
            },
        ),
    };
    g.output_layout(output);
    let x = g.input_blocks(d, 2 * rows, input)?;
    let out = g.output();
    let q = g.alloc_blocks(f, 2 * rows)?;
    // one scratch block, carved per chunk and reused for the down projection's lo rows
    let (n, cc) = (rows * d, ELEMENTWISE_CHUNK.min(rows * chunk));
    let per_chunk = 6 * rows * chunk + 3 * cc + cc / 4;
    let scratch = g.alloc_f32((per_chunk.max(n + ELEMENTWISE_CHUNK.min(n))).next_multiple_of(LANES))?;
    let carve = |off: &mut u32, ch: usize, int8: bool| {
        let t = Tensor { at: scratch.at + *off, ch, int8, input: false };
        *off += t.units();
        t
    };
    let zero13 = vec![0.0; 2 * f];
    let b13 = m.b13.unwrap_or(&zero13);
    let inv_k = 1.0 / m.k;
    let px = (0, 2 * rows);
    for c0 in (0..f).step_by(chunk) {
        let c = chunk.min(f - c0);
        let ac = rows * c;
        let mut off = 0;
        let (g2, u2) = if stop == GateUp {
            (out.slice(0, 2 * a), out.slice(2 * a, 2 * a))
        } else {
            (carve(&mut off, 2 * ac, false), carve(&mut off, 2 * ac, false))
        };
        let p = if stop == Product { out } else { carve(&mut off, ac, false) };
        let r = carve(&mut off, ac, false);
        let cc = ELEMENTWISE_CHUNK.min(ac);
        let (t1, t2, t3, h) =
            (carve(&mut off, cc, false), carve(&mut off, cc, false), carve(&mut off, cc, false), carve(&mut off, cc, true));
        let (w1, w3) = (&m.q13[c0 * d..(c0 + c) * d], &m.q13[(f + c0) * d..(f + c0 + c) * d]);
        g.weight_bits(m.wbits[0])?;
        g.linear_rows(x, px, (w1, &m.s13[c0..c0 + c], &b13[c0..c0 + c]), g2)?;
        g.linear_rows(x, px, (w3, &m.s13[f + c0..f + c0 + c], &b13[f + c0..f + c0 + c]), u2)?;
        g.weight_bits(8)?;
        if stop == GateUp {
            return g.finish();
        }
        for (from, ch) in chunks(ac) {
            let (t1, t2, t3, h) = (t1.slice(0, ch), t2.slice(0, ch), t3.slice(0, ch), h.slice(0, ch));
            let pc = p.slice(from, ch);
            g.scale(g2.slice(ac + from, ch), inv_k, t1)?;
            g.binary(Binary::Add, g2.slice(from, ch), t1, t2)?;
            g.scale(u2.slice(ac + from, ch), inv_k, t1)?;
            g.binary(Binary::Add, u2.slice(from, ch), t1, t3)?;
            g.act(t2, m.silu, t1)?;
            g.binary(Binary::Mul, t1, t3, pc)?;
            if stop != Product {
                for (at, n) in chunks_of(ch, QUANT_CHUNK) {
                    g.quant_act(pc.slice(at, n), &Pwl::linear(1.0), h.slice(0, n), None)?;
                    g.dequant(h.slice(0, n), -1.0, 0.0, t2.slice(at, n))?;
                }
                g.binary(Binary::Add, pc, t2, r.slice(from, ch))?;
            }
        }
        if stop == Product {
            return g.finish();
        }
        // the chunk's channels are blocks c0 / 64 .. of the down input
        let qc = Blocks { at: q.at + units(c0 * 2 * rows), k: c, pixels: 2 * rows, input: false };
        g.convert_rows(p, rows, (1.0, 0.0), qc, 0)?;
        g.convert_rows(r, rows, (m.k, 0.0), qc, rows)?;
    }
    let zero2 = vec![0.0; d];
    let w2 = (m.q2, m.s2, m.b2.unwrap_or(&zero2));
    let mut off = 0;
    let lo = if stop == Down { out.slice(n, n) } else { carve(&mut off, n, false) };
    let hi = if stop == Down { out.slice(0, n) } else { out };
    g.weight_bits(m.wbits[1])?;
    if g.linear_rows_split(q, px, w2, (hi, Some((rows, lo)))).is_err() {
        // the planes do not meet at a pixel-group boundary: two layers (the weights stored twice)
        g.linear_rows(q, (0, rows), w2, hi)?;
        g.linear_rows(q, (rows, rows), w2, lo)?;
    }
    if stop == Down {
        return g.finish();
    }
    let t1 = carve(&mut off, ELEMENTWISE_CHUNK.min(n), false);
    for (from, ch) in chunks(n) {
        let t1 = t1.slice(0, ch);
        g.scale(lo.slice(from, ch), inv_k, t1)?;
        g.binary(Binary::Add, out.slice(from, ch), t1, out.slice(from, ch))?;
    }
    g.finish()
}

/// Planes 0 and 1 of `planes` (interleaved every 64 channels): q_hi = round(xs) and
/// q_lo = round(k (xs - q_hi)) of an FP32 tensor in quantization steps.
fn split_planes(g: &mut GraphBuilder, xs: Tensor, k: f32, planes: Tensor) -> Result<(), TargetError> {
    let d = xs.ch;
    g.quant_act(xs, &Pwl::linear(1.0), planes, Some((0, 2)))?;
    let xh = g.alloc_i8(d)?;
    g.quant_act(xs, &Pwl::linear(1.0), xh, None)?;
    let dx = g.alloc_f32(d)?;
    g.dequant(xh, -1.0, 0.0, dx)?;
    let rx = g.alloc_f32(d)?;
    g.binary(Binary::Add, xs, dx, rx)?;
    g.quant_act(rx, &Pwl::linear(k), planes, Some((1, 2)))
}

/// As [`split_planes`] for a product p = a * b already computed: the quantizers multiply a and b
/// themselves, the remainder uses p.
fn split_product(g: &mut GraphBuilder, (a, b): (Tensor, Tensor), p: Tensor, k: f32, planes: Tensor) -> Result<(), TargetError> {
    let d = p.ch;
    g.quant_binary_plane(Binary::Mul, a, b, 0.0, planes, Some((0, 2)))?;
    let hi = g.alloc_i8(d)?;
    g.quant_binary(Binary::Mul, a, b, 0.0, hi)?;
    let dq = g.alloc_f32(d)?;
    g.dequant(hi, -1.0, 0.0, dq)?;
    let r = g.alloc_f32(d)?;
    g.binary(Binary::Add, p, dq, r)?;
    g.quant_act(r, &Pwl::linear(k), planes, Some((1, 2)))
}

/// y = hi + lo / k of a two-pixel linear output `y2` ([hi rows | lo rows]) into `out`.
fn combine_planes(g: &mut GraphBuilder, y2: Tensor, k: f32, out: Tensor) -> Result<(), TargetError> {
    let lo = g.alloc_f32(y2.ch / 2)?;
    g.scale(y2.row(1, 2), 1.0 / k, lo)?;
    g.binary(Binary::Add, y2.row(0, 2), lo, out)
}

/// The LFM3 ShortConv operator of one layer as one graph:
///
/// ```text
/// input [x | s_0 .. s_{T-2}]   x = normalized state times the in_proj input scales,
///                              s_t = B*x of position p - (T-1) + t (zero before the start)
/// xs = inv_x x -> planes --W_in, 2 px--> [B C X]_hi, _lo;  [B C X] = hi + lo / k
/// bx = B * X;  conv = sum_t c_t s_t + c_{T-1} bx         (per-channel taps c, FP32)
/// z = C * conv (C rows carry inv_z) -> planes --W_out, 2 px--> y = hi + lo / k
/// output [y | bx]
/// ```
pub struct TwoPlaneShortConv<'a> {
    /// model width
    pub d: usize,
    pub k: f32,
    pub inv_x: f32,
    /// [3d x d]: B rows, C rows (scales already multiplied by inv_z), X rows; per-row scales
    pub q_in: &'a [i8],
    pub s_in: &'a [f32],
    /// [d x d] and per-row scales (with 1 / inv_z)
    pub q_out: &'a [i8],
    pub s_out: &'a [f32],
    /// [T x d], tap-major; tap T-1 multiplies the current B*x
    pub taps: &'a [f32],
    /// Weight widths of in_proj and out_proj: 8 for INT8, or 6, 4, 2 for packed weights.
    pub wbits: [u8; 2],
}

/// Where [`two_plane_short_conv_until`] stops; the graph then outputs that intermediate as FP32.
/// `Planes` outputs the two INT8 planes of the out_proj input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConvStage {
    InProj,
    Combined,
    Conv,
    Product,
    Planes,
    Out,
}

pub fn two_plane_short_conv(m: &TwoPlaneShortConv) -> Result<NpuGraph, TargetError> {
    two_plane_short_conv_until(m, ConvStage::Out)
}

pub fn two_plane_short_conv_until(m: &TwoPlaneShortConv, stop: ConvStage) -> Result<NpuGraph, TargetError> {
    use ConvStage::*;
    let d = m.d;
    let taps = m.taps.len().checked_div(d).unwrap_or(0);
    if m.q_in.len() != 3 * d * d
        || m.s_in.len() != 3 * d
        || m.q_out.len() != d * d
        || m.s_out.len() != d
        || taps < 3
        || taps * d != m.taps.len()
    {
        return Err(TargetError::Invalid(format!("ShortConv tensors do not match d={d} with at least 3 taps")));
    }
    let out_ch = match stop {
        InProj => 6 * d,
        Combined => 3 * d,
        Conv | Product => d,
        Planes | Out => 2 * d,
    };
    let mut g = GraphBuilder::new(out_ch);
    let dst = |g: &mut GraphBuilder, s: ConvStage, ch: usize| if s == stop { Ok(g.output()) } else { g.alloc_f32(ch) };
    let input = g.input_f32(taps * d)?;
    let (x, state) = (input.slice(0, d), input.slice(d, (taps - 1) * d));
    let xin = g.alloc_i8(2 * d)?;
    let xs = g.alloc_f32(d)?;
    g.scale(x, m.inv_x, xs)?;
    split_planes(&mut g, xs, m.k, xin)?;
    let bcx2 = dst(&mut g, InProj, 6 * d)?;
    g.weight_bits(m.wbits[0])?;
    g.linear(xin, 2, m.q_in, m.s_in, &vec![0.0; 3 * d], bcx2)?;
    g.weight_bits(8)?;
    if stop == InProj {
        return g.finish();
    }
    let bcx = dst(&mut g, Combined, 3 * d)?;
    combine_planes(&mut g, bcx2, m.k, bcx)?;
    if stop == Combined {
        return g.finish();
    }
    let (b, c, xx) = (bcx.slice(0, d), bcx.slice(d, d), bcx.slice(2 * d, d));
    let bx = if stop == Out { g.output().slice(d, d) } else { g.alloc_f32(d)? };
    g.binary(Binary::Mul, b, xx, bx)?;
    // the state taps in one command; the rows then sum pairwise, the current tap joining the
    // partial sums as one more row
    let rows = taps - 1;
    let prod = g.alloc_f32(rows * d)?;
    g.mul_const(state, &m.taps[..rows * d], prod)?;
    let mut n = rows / 2 + rows % 2 + 1;
    let mut acc = g.alloc_f32(n * d)?;
    let half = rows / 2;
    g.binary(Binary::Add, prod.slice(0, half * d), prod.slice(half * d, half * d), acc.slice(0, half * d))?;
    if rows % 2 == 1 {
        g.scale(prod.slice(2 * half * d, d), 1.0, acc.slice(half * d, d))?;
    }
    g.mul_const(bx, &m.taps[rows * d..], acc.slice((n - 1) * d, d))?;
    while n > 1 {
        let h = n / 2;
        let next = if n == 2 { dst(&mut g, Conv, d)? } else { g.alloc_f32((h + n % 2) * d)? };
        g.binary(Binary::Add, acc.slice(0, h * d), acc.slice(h * d, h * d), next.slice(0, h * d))?;
        if n % 2 == 1 {
            g.scale(acc.slice(2 * h * d, d), 1.0, next.slice(h * d, d))?;
        }
        acc = next;
        n = h + n % 2;
    }
    let conv = acc;
    if stop == Conv {
        return g.finish();
    }
    let z = dst(&mut g, Product, d)?;
    g.binary(Binary::Mul, c, conv, z)?;
    if stop == Product {
        return g.finish();
    }
    let planes = g.alloc_i8(2 * d)?;
    split_product(&mut g, (c, conv), z, m.k, planes)?;
    if stop == Planes {
        let out = g.output();
        g.dequant(planes, 1.0, 0.0, out)?;
        return g.finish();
    }
    let y2 = g.alloc_f32(2 * d)?;
    g.weight_bits(m.wbits[1])?;
    g.linear(planes, 2, m.q_out, m.s_out, &vec![0.0; d], y2)?;
    let y = g.output().slice(0, d);
    combine_planes(&mut g, y2, m.k, y)?;
    g.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m1a::{plan_placed, tile_commands};

    /// Nonzero words of command `c` must equal `want` (other words zero), checksum aside.
    fn words(c: &Command, want: &[(usize, u32)]) {
        for (i, v) in c.nonzero() {
            if i == 237 || (24..=70).contains(&i) {
                continue;
            }
            let w = want.iter().find(|(j, _)| *j == i).map(|(_, v)| *v);
            assert_eq!(Some(v), w, "word {i}: {v:#x}");
        }
        for (i, v) in want {
            assert_eq!(c.get(*i), *v, "word {i}");
        }
    }

    #[test]
    fn elementwise_words_match_reference_compiles() {
        // 7680 FP32 channels (480 units): our LFM3-size reference graph, unary scale by 1/256 of
        // the tensor at 0xA20 into 0, then an add of 0x840 and 0 into 0x3C0.
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0xA20, ch: 7680, int8: false, input: false };
        let o = Tensor { at: 0, ch: 7680, int8: false, input: false };
        g.scale(a, 1.0 / 256.0, o).unwrap();
        let common = [
            (0, 0x2020),
            (1, 0x4040_2000),
            (83, 1),
            (85, 0x1E0_01E0),
            (86, 0x1E0_0001),
            (92, 0x8001_0004),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x2000_01E0),
            (114, 0x1E0),
            (115, 1),
            (116, 0x1E0),
            (118, 4),
            (125, 1),
            (134, 0xC001_01E0),
            (135, 0x1E0),
            (137, 0x1E0),
            (168, 1),
            (170, 0x1_0001),
            (171, 1),
            (172, 1),
            (173, 0x1_0000),
            (177, 0x1_0004),
            (187, 0x41_0000),
            (198, 0x4000_0001),
            (200, 1),
            (201, 0x1E0),
            (205, NONE4),
            (210, 1),
        ];
        let mut w: Vec<(usize, u32)> = common.to_vec();
        w.extend([(13, 0x80), (17, 0x3B80_0000), (120, 0x3F01_3F00), (136, 0xA20), (138, 0x400_0000)]);
        words(&g.cmds[0], &w);
        words(
            &g.cmds[1],
            &[
                (0, 0x2000),
                (2, 1),
                (94, 0x1E00_0000),
                (120, NONE4),
                (125, 2),
                (139, 0x4001_01E0),
                (140, 0x1E0),
                (142, 0x1E0),
                (143, 0x400_0800),
                (205, NONE4),
            ],
        );
        let b = Tensor { at: 0x840, ch: 7680, int8: false, input: false };
        let o2 = Tensor { at: 0x3C0, ch: 7680, int8: false, input: false };
        g.binary(Binary::Add, o, b, o2).unwrap();
        let mut w: Vec<(usize, u32)> = common.to_vec();
        w.extend([
            (2, 0x1_0002),
            (13, 0x6080),
            (17, 0x3F80_0000),
            (21, 0x3F80_0000),
            (87, 1),
            (88, 0x1E0_01E0),
            (89, 0x1_0000),
            (120, 0x0201_3F00),
            (126, 0x0301_01E0),
            (127, 0x1E0),
            (128, 0x840),
            (129, 0x400_0000),
            (138, 0x400_1000),
        ]);
        words(&g.cmds[2], &w);
    }

    #[test]
    fn quantizer_words_match_reference_compiles() {
        // 7680 channels: binary multiply of 0x1E0 (second operand) and 0 into INT8 at 0x3C0.
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0, ch: 7680, int8: false, input: false };
        let b = Tensor { at: 0x1E0, ch: 7680, int8: false, input: false };
        let o = Tensor { at: 0x3C0, ch: 7680, int8: true, input: false };
        g.quant_binary(Binary::Mul, a, b, 11.106_689, o).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x820),
                (1, 0x4040_2000),
                (13, 0x60_A088),
                (14, 0x7F),
                (15, 0xFFFF_FF80),
                (17, 0x3F80_0000),
                (19, 0x4131_B500),
                (21, 0x3F80_0000),
                (83, 0x41),
                (85, 0x1E0_0004),
                (86, 0x1E0_0001),
                (87, 0x4_0001),
                (88, 0x4_01E0),
                (89, 0x1_0004),
                (92, 0x8001_0004),
                (94, 0x1E00_1E00),
                (95, 0x1_0001),
                (96, 1),
                (97, 0x1E00_0001),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, 0x78),
                (118, 0x1E00),
                (119, 0x4000_0001),
                (120, 0x0201_3F00),
                (125, 1),
                (126, 0x0301_01E0),
                (127, 0x1E0),
                (128, 0x1E0),
                (129, 0x400_0000),
                (134, 0xC001_01E0),
                (135, 0x1E0),
                (137, 0x1E0),
                (138, 0x400_1000),
                (168, 1),
                (170, 0x1_0001),
                (171, 1),
                (172, 1),
                (173, 0x1_0000),
                (177, 0x1_0004),
                (187, 0x41_0000),
                (198, 0x4000_0001),
                (200, 1),
                (201, 0x78),
                (205, NONE4),
                (210, 1),
            ],
        );
        words(
            &g.cmds[1],
            &[
                (0, 0x800),
                (2, 1),
                (94, 0x1E00_0000),
                (120, NONE4),
                (125, 2),
                (139, 0x4001_0078),
                (140, 0x78),
                (141, 0x3C0),
                (142, 0x78),
                (143, 0x400_0800),
                (205, NONE4),
            ],
        );
    }

    #[test]
    fn two_pixel_input_words_match_reference_compiles() {
        // [1, 2048, 1, 2] input: FP32 conversion and the INT8 store at 0x780.
        let mut g = GraphBuilder::new(30720);
        let dst = Tensor { at: 0x780, ch: 4096, int8: true, input: false };
        g.input_pixels(2048, 2, f32::from_bits(0x42FE_FF00), f32::from_bits(0xBF00_7F00), dst).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x820),
                (1, 0x4040_2000),
                (13, 0x60_0088),
                (14, 0x7F),
                (15, 0xFFFF_FF80),
                (17, 0x42FE_FF00),
                (18, 0xBF00_7F00),
                (83, 0x81),
                (85, 0x100_0004),
                (86, 0x80_0002),
                (87, 0x4_0000),
                (92, 0x8001_0004),
                (94, 0x800_0800),
                (95, 0x2_0001),
                (96, 2),
                (97, 0x800_0002),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, 0x40),
                (118, 0x1E00),
                (119, 0x4000_0001),
                (120, 0x3F01_3F00),
                (125, 1),
                (134, 0x4001_0100),
                (135, 0x100),
                (137, 0x100),
                (138, 0x400_0000),
                (168, 1),
                (170, 0x1_0001),
                (171, 1),
                (172, 1),
                (173, 0x1_0000),
                (177, 0x1_0004),
                (187, 0x41_0000),
                (198, 0x4000_0001),
                (200, 1),
                (201, 0x40),
                (205, NONE4),
                (210, 1),
            ],
        );
        words(
            &g.cmds[1],
            &[
                (0, 0x800),
                (2, 1),
                (94, 0x800_0000),
                (120, NONE4),
                (125, 2),
                (139, 0x4001_0040),
                (140, 0x40),
                (141, 0x780),
                (142, 0x40),
                (143, 0x400_0800),
                (205, NONE4),
            ],
        );
    }

    #[test]
    fn interleaved_plane_store_matches_reference_compiles() {
        // A store of 2048 INT8 values as plane 1 of 2 (the row-interleaved input store of our
        // [1, 2048, 2, 1] reference, PE1 half).
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0x10, ch: 2048, int8: false, input: false };
        let planes = Tensor { at: 0, ch: 4096, int8: true, input: false };
        g.quant_act(a, &Pwl::linear(1.0), planes, Some((1, 2))).unwrap();
        let st = &g.cmds[1];
        for (i, v) in [(139, 0x4020_0001), (140, 2), (141, 1), (142, 1), (143, 0x400_0800)] {
            assert_eq!(st.get(i), v, "word {i}");
        }
    }

    #[test]
    fn every_command_names_its_banks() {
        // Words 120 and 205 hold each PE's SRAM banks; an unused PE must say so (0x3F bytes), or
        // the device waits on it.
        let (d, f) = (128, 256);
        let (q13, q2) = (vec![1i8; 2 * f * d], vec![1i8; d * f]);
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: false,
            down_split: 1,
            wbits: [8, 8],
        };
        let g = two_plane_ffn(&m).unwrap();
        for (i, c) in dxcc_command::decode(&g.rmap).unwrap().iter().enumerate() {
            assert_ne!(c.get(120), 0, "command {i}: word 120");
            assert_ne!(c.get(205), 0, "command {i}: word 205");
        }
    }

    #[test]
    fn dequantizer_words_match_reference_compiles() {
        // 2048 channels: INT8 at 0x80 to FP32 at 0x120.
        let mut g = GraphBuilder::new(64);
        let a = Tensor { at: 0x80, ch: 2048, int8: true, input: false };
        let o = Tensor { at: 0x120, ch: 2048, int8: false, input: false };
        g.dequant(a, f32::from_bits(0x3C00_8100), f32::from_bits(0x3B81_0100), o).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x2008),
                (1, 0x2080_2000),
                (13, 0x80),
                (17, 0x3C00_8100),
                (18, 0x3B81_0100),
                (83, 0x40),
                (85, 0x20_0000),
                (92, 0x8001_0004),
                (94, 0x800_0800),
                (95, 0x1_0001),
                (96, 1),
                (97, 0x800_0001),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x4000_0004),
                (114, 0x80),
                (115, 4),
                (116, 0x4_0080),
                (118, 0x1E04),
                (119, 0x4000_0001),
                (120, 0x3F01_3F00),
                (125, 1),
                (134, 0xC001_0020),
                (135, 0x20),
                (136, 0x80),
                (137, 0x20),
                (138, 0x400_0000),
                (177, 0x8001_0000),
                (179, 0x40_0000),
                (187, 0x41_0000),
                (205, NONE4),
            ],
        );
    }

    #[test]
    fn two_pixel_linear_words_match_reference_compiles() {
        // K = 7680, N = 2048 over two pixels (single-buffered): INT8 input at 0x100, output at 0,
        // weights after 0x80 units of scales and biases.
        let place = Placement { layer: Some(3), dram_in: Some(0x100), dram_out: Some(0), weights: None };
        let p = plan_placed(LinearSpec { k: 7680, n: 2048, flat_input: false }, 2, place).unwrap();
        let cmds = tile_commands(&p, 2);
        assert_eq!(cmds.len(), 32);
        let (c, s) = (&cmds[0], &cmds[1]);
        for (i, v) in [
            (2, 0x3_0002),
            (83, 0x80),
            (92, 0x8102_0100),
            (93, 0x800_0000),
            (95, 0x1_0002),
            (96, 2),
            (119, 0x2000_0001),
            (131, 0x1E00_1E00),
            (132, 0x100),
            (134, 0xC001_00F0),
            (135, 0xF0),
            (136, 0x100),
            (137, 0xF0),
            (217, 0x1E100),
        ] {
            assert_eq!(c.get(i), v, "tile word {i}");
        }
        for (i, v) in [
            (139, 0x4002_0004),
            (140, 0x80),
            (141, 0),
            (142, 4),
            (143, 0x400_0800),
            (224, 0x4002_0004),
            (225, 0x80),
            (226, 0x40),
            (227, 4),
            (228, 0x400_3000),
        ] {
            assert_eq!(s.get(i), v, "store word {i}");
        }
        // K = 2048, N = 15360, double-buffered: the second tile stores the first tile's two rows.
        let place = Placement { layer: Some(3), dram_in: Some(0x780), dram_out: Some(0), weights: None };
        let p = plan_placed(LinearSpec { k: 2048, n: 15360, flat_input: false }, 2, place).unwrap();
        let cmds = tile_commands(&p, 2);
        assert_eq!(cmds.len(), 41);
        for (i, v) in [(139, 0x4002_000C), (140, 0x3C0), (141, 0), (142, 0xC), (224, 0x4002_000C), (225, 0x3C0), (226, 0x1E0)] {
            assert_eq!(cmds[1].get(i), v, "tile 1 word {i}");
        }
    }

    #[test]
    fn two_plane_ffn_builds() {
        let (d, f) = (128, 256);
        let q13 = vec![1i8; 2 * f * d];
        let q2 = vec![1i8; d * f];
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: false,
            down_split: 1,
            wbits: [8, 8],
        };
        let g = two_plane_ffn(&m).unwrap();
        assert_eq!(g.rmap.len(), g.commands * 960);
        assert_eq!(g.input.size, 4 * 2 * d);
        assert!(two_plane_ffn(&TwoPlaneFfn { d: 100, ..m }).is_err());
    }

    #[test]
    fn constant_multiply_words_match_reference_compiles() {
        // 2048 FP32 channels at 0x9A0 times 2048 constants from the weight section, into 0: the
        // per-channel multiply of a depthwise 1 x 1 convolution in DEEPX's compile of an LFM3
        // ShortConv graph (there the constants sit at unit 0xC400 of the weight section).
        let mut g = GraphBuilder::new(2048);
        let a = Tensor { at: 0x9A0, ch: 2048, int8: false, input: false };
        let o = Tensor { at: 0, ch: 2048, int8: false, input: false };
        let k: Vec<f32> = (0..2048).map(|i| i as f32 / 64.0).collect();
        g.mul_const(a, &k, o).unwrap();
        words(
            &g.cmds[0],
            &[
                (0, 0x2020),
                (1, 0x4040_2000),
                (13, 0xA080),
                (17, 0x3F80_0000),
                (21, 0x3F80_0000),
                (83, 1),
                (85, 0x80_0080),
                (86, 0x80_0001),
                (87, 1),
                (88, 0x80_0080),
                (89, 0x1_0000),
                (92, 0x8001_0004),
                (94, 0x40_0000),
                (102, 0x41_0000),
                (113, 0x2000_0080),
                (114, 0x80),
                (115, 1),
                (116, 0x80),
                (118, 4),
                (120, 0x0201_3F00),
                (125, 0x41),
                (130, 0x4001),
                (131, 0x80_0080),
                (134, 0xC001_0080),
                (135, 0x80),
                (136, 0x9A0),
                (137, 0x80),
                (138, 0x400_0000),
                (133, 0x400_1000),
                (168, 1),
                (170, 0x1_0001),
                (171, 1),
                (172, 1),
                (173, 0x1_0000),
                (177, 0x1_0004),
                (187, 0x41_0000),
                (198, 0x4000_0001),
                (200, 1),
                (201, 0x80),
                (205, NONE4),
                (210, 1),
            ],
        );
        assert_eq!(g.weight.len(), 4 * 2048);
        assert_eq!(&g.weight[4..8], &(1.0f32 / 64.0).to_le_bytes());
    }

    #[test]
    fn input_slices_load_from_the_input_region() {
        let mut g = GraphBuilder::new(2048);
        let x = g.input_f32(3 * 2048).unwrap();
        let o = g.output();
        g.mul_const(x.slice(2048, 2048), &[1.0; 2048], o).unwrap();
        assert_eq!(g.cmds[0].get(134), 0x4001_0080);
        assert_eq!(g.cmds[0].get(136), 0x80);
        // a result, second operand or quantizer operand in the INPUT region is refused
        let t = g.alloc_f32(2048).unwrap();
        assert!(g.binary(Binary::Add, t, x.slice(0, 2048), o).is_err());
        assert!(g.scale(t, 1.0, x.slice(0, 2048)).is_err());
        let q = g.alloc_i8(2048).unwrap();
        assert!(g.quant_act(x.slice(0, 2048), &Pwl::linear(1.0), q, None).is_err());
    }

    fn short_conv_parts(d: usize) -> (Vec<i8>, Vec<i8>, Vec<f32>) {
        (vec![1i8; 3 * d * d], vec![1i8; d * d], (0..7 * d).map(|i| (i % 7) as f32 * 0.125).collect())
    }

    #[test]
    fn short_conv_builds_and_passes_the_checks() {
        let d = 256;
        let (qi, qo, taps) = short_conv_parts(d);
        let m = TwoPlaneShortConv {
            d,
            k: 256.0,
            inv_x: 10.0,
            q_in: &qi,
            s_in: &vec![0.01; 3 * d],
            q_out: &qo,
            s_out: &vec![0.01; d],
            taps: &taps,
            wbits: [8, 8],
        };
        for stop in [ConvStage::InProj, ConvStage::Combined, ConvStage::Conv, ConvStage::Product, ConvStage::Planes, ConvStage::Out] {
            let g = two_plane_short_conv_until(&m, stop).unwrap();
            assert_eq!(g.input.size, 4 * 7 * d);
            let size = |n: &str| g.memory.iter().find(|r| r.name == n).unwrap().size as u64;
            let r = crate::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
            let cmds = dxcc_command::decode(&g.rmap).unwrap();
            assert_eq!(crate::m1a_check::check(&cmds, &r), Vec::<String>::new(), "{stop:?}");
        }
        let g = two_plane_short_conv(&m).unwrap();
        assert_eq!(g.output.size, 4 * 2 * d);
        // two constant fetches: the six state taps in one command, the current tap in another
        let cmds = dxcc_command::decode(&g.rmap).unwrap();
        let fetches: Vec<_> = cmds.iter().filter(|c| c.get(0) == crate::m1a::CLS_ELEMENTWISE && c.get(130) != 0).collect();
        assert_eq!(fetches.len(), 2);
        assert_eq!(fetches[0].get(131) >> 16, (6 * d / 16) as u32);
        assert_eq!(fetches[0].get(136), (d / 16) as u32, "state rows start after x in the INPUT region");
        assert!(two_plane_short_conv(&TwoPlaneShortConv { taps: &taps[..2 * d], ..m }).is_err());
    }

    #[test]
    fn split_down_projection_builds() {
        let (d, f) = (128, 512);
        let (q13, q2) = (vec![1i8; 2 * f * d], vec![1i8; d * f]);
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: true,
            down_split: 2,
            wbits: [8, 8],
        };
        let g = two_plane_ffn(&m).unwrap();
        let one = two_plane_ffn(&TwoPlaneFfn { down_split: 1, ..m }).unwrap();
        // one more linear layer and one more add (with its store)
        assert_eq!(g.layers, one.layers + 2);
        let size = |n: &str| g.memory.iter().find(|r| r.name == n).unwrap().size as u64;
        let r = crate::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
        assert_eq!(crate::m1a_check::check(&dxcc_command::decode(&g.rmap).unwrap(), &r), Vec::<String>::new());
        assert!(two_plane_ffn(&TwoPlaneFfn { down_split: 3, ..m }).is_err());
    }

    #[test]
    fn packed_widths_build_what_the_packer_writes() {
        use crate::m1a_pack::{Width, Widths, pack};
        let (d, f) = (128, 512);
        // gate/up rows on the 4-bit grid, down rows on the 6-bit grid
        let q13: Vec<i8> = (0..2 * f * d).map(|i| (i * 7 % 16) as i8 - 8).collect();
        let q2: Vec<i8> = (0..d * f).map(|i| (i * 5 % 64) as i8 - 32).collect();
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: true,
            down_split: 2,
            wbits: [8, 8],
        };
        let check = |g: &NpuGraph| {
            let size = |n: &str| g.memory.iter().find(|r| r.name == n).unwrap().size as u64;
            assert_eq!(size("WEIGHT"), g.weight.len() as u64);
            let r = crate::m1a_check::Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
            assert_eq!(crate::m1a_check::check(&dxcc_command::decode(&g.rmap).unwrap(), &r), Vec::<String>::new());
        };
        let int8 = two_plane_ffn(&m).unwrap();
        let mut cmds = dxcc_command::decode(&int8.rmap).unwrap();
        let (weight, rep) = pack(&mut cmds, &int8.weight, &Widths::all(Width::Auto), true).unwrap();
        assert!(rep.compacted && rep.moved_blocks == 2);
        let packed = two_plane_ffn(&TwoPlaneFfn { wbits: [4, 6], ..m }).unwrap();
        check(&packed);
        assert_eq!((packed.rmap, packed.weight.len()), (encode(&mut cmds, true), weight.len()));
        assert_eq!(packed.weight, weight);
        assert_eq!(weight.len(), int8.weight.len() - (2 * f * d) / 2 - (d * f) / 4);
        // the many-row block takes the same widths
        let rows = two_plane_ffn_rows(&TwoPlaneFfn { wbits: [4, 6], ..m }, 128, 256, FfnStage::Out, RowsIo::Formatted).unwrap();
        check(&rows);
        // values off the grid or an unknown width are refused
        assert!(two_plane_ffn(&TwoPlaneFfn { wbits: [2, 6], ..m }).is_err());
        assert!(two_plane_ffn(&TwoPlaneFfn { wbits: [4, 5], ..m }).is_err());
    }
}
