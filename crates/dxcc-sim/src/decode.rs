// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::cell::Cell;

use dxcc_command::{CHECKSUM_WORD, Command, WORDS};
use dxcc_target::m1a::{
    BANK_BYTES, BANK_UNITS, BIAS_OFFSET, CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, LANES, SCALE_BASES,
    SRAM_BANKS, UNIT,
};
use dxcc_target::m1a_conv::CLS_CONV_INT8;
use dxcc_target::{m1a_graph::Pwl, m1a_pack};

use crate::{Error, Result, fp24};

const SRAM_BASE: usize = 0x400_0000;
const NONE: usize = 0x3f;
const NO_BANKS: u32 = 0x3f3f_3f3f;
const PE1: usize = 85;
/// Class of the commands that format RGB codes and store nothing.
const CLS_FORMAT: u32 = 0x8;
/// Colors of an RGB pixel, and lanes of a 3x3 patch of them.
const RGB: usize = 3;
const PATCH_LANES: usize = 9 * RGB;
pub(crate) const SRAM_BYTES: usize = SRAM_BANKS * BANK_BYTES;
pub(crate) const PREFIX_CHANNELS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    F32,
    I8,
    /// Image bytes as the host sends them.
    U8,
    Weight,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Region {
    Input,
    Output,
}

#[derive(Debug)]
pub(crate) struct Transfer {
    pub(crate) word: usize,
    pub(crate) region: Region,
    pub(crate) dram: usize,
    pub(crate) stride: usize,
    pub(crate) sram: usize,
    pub(crate) count: usize,
    pub(crate) bytes: usize,
    /// An untyped DMA descriptor copies the tag from its source.
    pub(crate) kind: Option<Kind>,
}

impl Transfer {
    pub(crate) fn total(&self) -> usize {
        self.count * self.bytes
    }
}

#[derive(Debug)]
pub(crate) struct Fetch {
    pub(crate) command: usize,

    pub(crate) word: usize,
    pub(crate) source: usize,
    pub(crate) dest: usize,
    pub(crate) len: usize,
    pub(crate) bits: u8,
    pub(crate) partial: usize,
}

#[derive(Debug)]
pub(crate) struct Prefix {
    pub(crate) layer: usize,
    pub(crate) mem: usize,
    pub(crate) scale: usize,
    pub(crate) bias: usize,
    pub(crate) count: usize,
    pub(crate) len: usize,
    pub(crate) stride: usize,
}

#[derive(Debug)]
pub(crate) enum Function {
    Affine(f32, f32),
    Scale(f32),
    Add,
    Mul,
    Table(Box<Pwl>),
}

impl Function {
    pub(crate) fn eval(&self, a: f32, b: f32) -> f32 {
        match self {
            Self::Affine(s, off) => fp24::affine(a, *s, *off),
            Self::Scale(s) => fp24::mul(a, *s),
            Self::Add => fp24::add(a, b),
            Self::Mul => fp24::mul(a, b),
            Self::Table(table) => {
                let a = fp24::flush(a);
                let seg = table.breaks.partition_point(|&v| v <= a);
                fp24::affine(a, table.slope[seg], table.icpt[seg])
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct Convert {
    pub(crate) pixels: usize,
    pub(crate) pitch: usize,
    pub(crate) source: usize,
    pub(crate) dest: usize,
    pub(crate) function: Function,
}

#[derive(Debug)]
pub(crate) struct Transpose {
    pub(crate) source: usize,
    pub(crate) dest: usize,
    pub(crate) rows: usize,
    pub(crate) columns: usize,
}

impl Transpose {
    pub(crate) fn output_bytes(&self) -> usize {
        self.rows.div_ceil(16) * self.columns * UNIT
    }
}

#[derive(Debug)]
pub(crate) enum VectorOperand {
    Tensor(usize),
    Constant(usize),
}

#[derive(Debug)]
pub(crate) struct Vector {
    pub(crate) source: usize,
    pub(crate) dest: usize,
    pub(crate) count: usize,
    pub(crate) valid: usize,
    pub(crate) function: Function,
    pub(crate) second: Option<VectorOperand>,
    /// Factors of the first and second operand of an addition or product.
    pub(crate) scales: (f32, f32),
    pub(crate) input_kind: Kind,
    pub(crate) output_kind: Kind,
    pub(crate) source_row: usize,
    pub(crate) dest_row: usize,
    pub(crate) offset: f32,
}

impl Vector {
    pub(crate) fn read_count(&self) -> usize {
        self.count.checked_div(self.dest_row).map_or(self.valid, |rows| rows * self.source_row)
    }
}

#[derive(Debug)]
pub(crate) struct Window {
    pub(crate) input_h: usize,
    pub(crate) input_w: usize,
    pub(crate) out_h: usize,
    pub(crate) out_w: usize,
    pub(crate) kernel: usize,
    pub(crate) stride: usize,
    pub(crate) padding: [usize; 4],
    pub(crate) pad_code: i8,
}

impl Window {
    pub(crate) fn pixels(&self) -> usize {
        self.out_h * self.out_w
    }

    pub(crate) fn input_pixels(&self) -> usize {
        self.input_h * self.input_w
    }
}

#[derive(Debug)]
pub(crate) struct Pe {
    pub(crate) base: usize,
    pub(crate) source: usize,
    pub(crate) weights: usize,
    pub(crate) dest: usize,
    pub(crate) prefix_mem: usize,
    pub(crate) scale_pos: usize,
    pub(crate) channels: usize,
    pub(crate) filter_channels: usize,
    pub(crate) outputs: usize,
    pub(crate) window: Window,
    pub(crate) residual: Option<usize>,
    pub(crate) residual_stride: usize,
    /// Pixels from one block of 64 input channels to the next. Rows that this PE does not read can lie between them.
    pub(crate) in_stride: usize,
    /// The same for the result, when the image keeps room for a row of the other PE.
    pub(crate) out_stride: Option<usize>,
}

impl Pe {
    pub(crate) fn pixels(&self) -> usize {
        self.window.pixels()
    }

    pub(crate) fn weight_rows(&self) -> usize {
        self.filter_channels * self.window.kernel * self.window.kernel
    }

    pub(crate) fn input_segments(&self) -> impl Iterator<Item = (usize, usize)> {
        segments(self.source, self.in_stride * LANES, self.channels.div_ceil(LANES), self.window.input_pixels() * LANES)
    }

    pub(crate) fn residual_segments(&self) -> impl Iterator<Item = (usize, usize)> {
        self.residual.into_iter().flat_map(|at| segments(at, self.residual_stride * LANES, self.outputs / LANES, self.pixels() * LANES))
    }

    fn result_segments(&self, kind: Kind, average: bool) -> impl Iterator<Item = (usize, usize)> {
        let pixels = if average { 1 } else { self.pixels() };
        let (stride, blocks, bytes) = match self.out_stride {
            Some(stride) => (stride * LANES, self.outputs / LANES, pixels * LANES),
            None => (0, 1, pixels * self.outputs * if kind == Kind::F32 { 4 } else { 1 }),
        };
        segments(self.dest, stride, blocks, bytes)
    }
}

#[derive(Debug)]
pub(crate) struct ImagePe {
    pub(crate) source: usize,
    pub(crate) dest: usize,
    pub(crate) channels: usize,
    pub(crate) window: Window,
}

#[derive(Debug)]
pub(crate) enum ImageOp {
    MaxPool,
    AveragePool(u32),
    Upsample { scale: f32, offset: f32 },
}

#[derive(Debug)]
pub(crate) struct Image {
    pub(crate) pes: Vec<ImagePe>,
    pub(crate) op: ImageOp,
}

/// One PE's operand and result for work that takes `count` items in order.
#[derive(Debug)]
pub(crate) struct Span {
    pub(crate) source: usize,
    pub(crate) dest: usize,
    pub(crate) count: usize,
}

/// Segmented transfer within SRAM. Strides and lengths are in bytes.
#[derive(Debug)]
pub(crate) struct SramCopy {
    pub(crate) word: usize,
    pub(crate) source: usize,
    pub(crate) source_stride: usize,
    pub(crate) dest: usize,
    pub(crate) dest_stride: usize,
    pub(crate) blocks: usize,
    pub(crate) bytes: usize,
    pub(crate) kind: Option<Kind>,
}

impl SramCopy {
    fn segments(&self, source: bool) -> impl Iterator<Item = (usize, usize)> {
        let (base, stride) = if source { (self.source, self.source_stride) } else { (self.dest, self.dest_stride) };
        segments(base, stride, self.blocks, self.bytes)
    }
}

#[derive(Debug)]
pub(crate) enum Activation {
    None,
    Clamp { floor: f32, ceil: f32 },
    Table(Function),
}

#[derive(Debug)]
pub(crate) struct Dot {
    pub(crate) layer: usize,
    pub(crate) pes: Vec<Pe>,
    pub(crate) kind: Kind,
    pub(crate) activation: Activation,
    pub(crate) residual: Option<(f32, bool)>,
    pub(crate) average: Option<u32>,
}

impl Dot {
    pub(crate) fn result_segments(&self) -> impl Iterator<Item = (usize, usize)> {
        self.pes.iter().flat_map(|p| p.result_segments(self.kind, self.average.is_some()))
    }
}

#[derive(Debug)]
pub(crate) enum Compute {
    None,
    Convert(Convert),
    Vector(Vector),
    Transpose(Transpose),
    Sram(crate::sram::Alu),
    Dot(Dot),
    Image(Image),
    /// UINT8 bytes to INT8 codes, `byte - 128`.
    Bytes(Vec<Span>),
    /// Packed RGB codes to one pixel per 64 lanes.
    Pixels(Span),
    /// RGB rows to one 3x3 patch per 64 lanes.
    Patches(Vec<ImagePe>),
    Copy(Vec<SramCopy>),
}

#[derive(Debug)]
pub(crate) struct Step {
    pub(crate) index: usize,
    pub(crate) fields: Vec<usize>,
    pub(crate) kind: &'static str,
    pub(crate) loads: Vec<Transfer>,
    pub(crate) stores: Vec<Transfer>,
    pub(crate) fetches: Vec<Fetch>,
    pub(crate) prefixes: Vec<Prefix>,
    pub(crate) compute: Compute,
}

#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub(crate) input: usize,
    pub(crate) input_kind: Kind,
    pub(crate) output: usize,
    pub(crate) weights: usize,
}

struct Words<'a> {
    index: usize,
    cmd: &'a Command,
    used: [Cell<bool>; WORDS],
    limits: Limits,
}

impl Words<'_> {
    fn raw(&self, word: usize) -> u32 {
        self.cmd.get(word)
    }

    fn word(&self, word: usize) -> u32 {
        self.used[word].set(true);
        self.raw(word)
    }

    fn u(&self, word: usize) -> usize {
        self.word(word) as usize
    }

    fn high(&self, word: usize) -> usize {
        self.u(word) >> 16
    }

    fn low(&self, word: usize) -> usize {
        self.u(word) & 0xffff
    }

    fn finite(&self, word: usize) -> Result<f32> {
        let v = f32::from_bits(self.word(word));
        self.ensure(word, v.is_finite(), "expected a finite FP32 constant")?;
        Ok(v)
    }

    fn ensure(&self, word: usize, ok: bool, reason: impl Into<String>) -> Result<()> {
        if ok { Ok(()) } else { Err(self.error(word, reason)) }
    }

    fn error(&self, word: usize, reason: impl Into<String>) -> Error {
        Error::Command { command: self.index, word, reason: reason.into() }
    }

    fn expect(&self, word: usize, want: usize) -> Result<()> {
        let found = self.u(word);
        if found != want {
            return Err(self.error(word, format!("expected {want:#x}, found {found:#x}")));
        }
        Ok(())
    }

    fn one_of(&self, word: usize, allowed: &[u32]) -> Result<()> {
        let v = self.word(word);
        self.ensure(word, allowed.contains(&v), format!("unsupported value {v:#x}"))
    }

    fn extent(&self, word: usize, at: usize, len: usize, limit: usize, name: &str) -> Result<()> {
        self.ensure(
            word,
            len > 0 && at.checked_add(len).is_some_and(|end| end <= limit),
            format!("{name} range {at:#x}+{len:#x} exceeds {limit:#x} bytes"),
        )
    }

    fn sram(&self, word: usize, len: usize) -> Result<usize> {
        let address = self.u(word);
        let offset = address.checked_sub(SRAM_BASE).ok_or_else(|| self.error(word, "expected a 64-byte SRAM unit address"))? * UNIT;
        self.extent(word, offset, len, SRAM_BYTES, "SRAM")?;
        Ok(offset)
    }

    fn banks(&self, word: usize) -> Result<[usize; 4]> {
        let banks = self.word(word).to_le_bytes().map(usize::from);
        self.ensure(word, banks.iter().all(|&b| b < SRAM_BANKS || b == NONE), "unknown SRAM bank")?;
        Ok(banks)
    }

    fn no_banks(&self) -> Result<()> {
        self.expect(120, NO_BANKS as usize)?;
        self.expect(205, NO_BANKS as usize)
    }

    fn bank(&self, word: usize, bank: usize, len: usize) -> Result<usize> {
        self.ensure(word, bank < SRAM_BANKS, "missing SRAM bank")?;
        let at = bank * BANK_BYTES;
        self.extent(word, at, len, SRAM_BYTES, "SRAM")?;
        Ok(at)
    }

    fn main_load(&self, word: usize, kind: Kind) -> Result<Option<Transfer>> {
        if self.raw(word) == 0 {
            return Ok(None);
        }
        let (region, count) = match (self.high(word), kind) {
            (0x4001, Kind::F32) if self.limits.input_kind == Kind::F32 => (Region::Input, 1),
            (0x4001, Kind::U8) if self.limits.input_kind == Kind::U8 => (Region::Input, 1),
            (cls @ 0x4001..=0x4fff, Kind::I8) if self.limits.input_kind == Kind::I8 => (Region::Input, cls & 0xfff),
            (0xc001, Kind::F32) => (Region::Output, 1),
            (cls @ 0xc001..=0xcfff, Kind::I8) => (Region::Output, cls & 0xfff),
            (cls, _) => return Err(self.error(word, format!("unsupported main load descriptor {cls:#x}"))),
        };
        let units = self.low(word);
        self.expect(word + 3, units)?;
        self.transfer(word, region, count, units, word + 4, kind).map(Some)
    }

    fn second_load(&self, word: usize, kind: Kind) -> Result<Option<Transfer>> {
        if self.raw(word) == 0 {
            return Ok(None);
        }
        let cls = self.high(word);
        self.ensure(word, (0x301..=0x3ff).contains(&cls), "unsupported second operand load descriptor")?;
        self.transfer(word, Region::Output, cls & 0xff, self.low(word), word + 3, kind).map(Some)
    }

    fn store(&self, word: usize, kind: Kind) -> Result<Option<Transfer>> {
        if self.raw(word) == 0 {
            return Ok(None);
        }
        let cls = self.high(word);
        self.ensure(word, (0x4001..=0x7fff).contains(&cls), "unsupported store descriptor")?;
        let units = self.low(word);
        self.expect(word + 3, units)?;
        self.transfer(word, Region::Output, cls & 0x3fff, units, word + 4, kind).map(Some)
    }

    fn transfer(&self, word: usize, region: Region, count: usize, units: usize, sram_word: usize, kind: Kind) -> Result<Transfer> {
        let stride = self.u(word + 1) * UNIT;
        let dram = self.u(word + 2) * UNIT;
        let bytes = units * UNIT;
        self.ensure(word + 1, stride >= bytes, "DMA segments overlap")?;
        let (limit, name) = match region {
            Region::Input => (self.limits.input, "INPUT"),
            Region::Output => (self.limits.output, "OUTPUT"),
        };
        self.extent(word + 2, dram, (count - 1) * stride + bytes, limit, name)?;
        let sram = self.sram(sram_word, count * bytes)?;
        Ok(Transfer { word, region, dram, stride, sram, count, bytes, kind: Some(kind) })
    }

    fn fetch(&self, base: usize, is_constant: bool) -> Result<Option<Fetch>> {
        let word = 130 + base;
        if self.raw(word) == 0 {
            return Ok(None);
        }
        self.expect(word, 0x4001)?;
        let ctrl = self.word(125 + base);
        let bits = m1a_pack::width(ctrl).ok_or_else(|| self.error(125 + base, "unsupported weight width"))?;
        let partial = ((ctrl >> 11) & 3) as usize * 16;
        if is_constant {
            self.one_of(125 + base, &[0x41, 0x45])?;
        } else {
            self.ensure(
                125 + base,
                ctrl & !0x18fd == 0 && (partial == 0 || bits == 8),
                "unsupported weight fetch flags or packed partial group",
            )?;
        }
        let units = self.high(word + 1);
        self.ensure(word + 1, units == self.low(word + 1), "weight fetch length halves differ")?;
        let len = units * UNIT;
        let source = self.u(word + 2) * UNIT;
        self.extent(word + 2, source, len, self.limits.weights, "WEIGHT")?;
        let dest = self.sram(word + 3, len)?;
        Ok(Some(Fetch { command: self.index, word, source, dest, len, bits, partial }))
    }

    fn prefix(&self, word: usize) -> Result<Option<Prefix>> {
        if self.raw(word) == 0 {
            return Ok(None);
        }
        let units = self.low(word) & 0x3fff;
        self.expect(word, (0x2000 | (units / 2)) << 16 | 0x4000 | ((units & 1) << 15) | units)?;
        let descriptors = self.u(word + 1);
        let count = match descriptors >> 24 {
            0x11 => 1,
            0x22 if word == 144 => 2,
            _ => return Err(self.error(word + 1, "unsupported scale/bias load segment count")),
        };
        let stride = descriptors & 0xfff;
        self.ensure(word + 1, ((descriptors >> 12) & 0xfff) == stride && stride >= units, "unsupported scale/bias load stride")?;
        self.ensure(word, units > 0 && count * units * 16 <= PREFIX_CHANNELS, "scale/bias load exceeds scale memory")?;
        let mem = usize::from(word == 150);
        let base = SCALE_BASES[mem] as usize;
        self.expect(word + 3, base)?;
        self.expect(word + 5, base + BIAS_OFFSET as usize)?;
        let (scale, bias) = (self.u(word + 2) * UNIT, self.u(word + 4) * UNIT);
        let size = ((count - 1) * stride + units) * UNIT;
        self.extent(word + 2, scale, size, self.limits.weights, "scale source")?;
        self.extent(word + 4, bias, size, self.limits.weights, "bias source")?;
        Ok(Some(Prefix { layer: self.high(2), mem, scale, bias, count, len: units * UNIT, stride: stride * UNIT }))
    }

    fn pwl(&self) -> Result<Box<Pwl>> {
        let mut t = Pwl::linear(1.0);
        for (i, break_at) in t.breaks.iter_mut().enumerate() {
            *break_at = fp24::flush(fp24::truncate(self.finite(24 + i)?));
        }
        for i in 0..16 {
            t.slope[i] = fp24::truncate(self.finite(39 + i)?);
            t.icpt[i] = fp24::truncate(self.finite(55 + i)?);
        }
        for (i, w) in t.breaks.windows(2).enumerate() {
            self.ensure(25 + i, w[0] <= w[1], "activation breakpoints are out of order")?;
        }
        Ok(Box::new(t))
    }

    fn clamp(&self) -> Result<()> {
        self.expect(14, 127)?;
        self.expect(15, 0xffff_ff80)
    }

    fn common_vector_pe(&self, units: usize) -> Result<()> {
        for (w, v) in [
            (92, 0x8001_0004),
            (102, 0x41_0000),
            (168, 1),
            (170, 0x1_0001),
            (171, 1),
            (172, 1),
            (173, 0x1_0000),
            (177, 0x1_0004),
            (187, 0x41_0000),
            (198, 0x4000_0001),
            (200, 1),
            (201, units),
            (205, NO_BANKS as usize),
            (210, 1),
        ] {
            self.expect(w, v)?;
        }
        Ok(())
    }

    fn convert(&self, flags: u32, load: &Transfer) -> Result<Convert> {
        self.clamp()?;
        self.one_of(1, &[0x4040_2000, 0x4000_0000])?;
        self.expect(125, 1)?;
        let scale = self.finite(17)?;
        let offset = self.finite(18)?;
        let nchw_scalar = flags == 0x60_0188;
        if nchw_scalar {
            self.expect(16, offset.to_bits() as usize)?;
            self.expect(21, scale.to_bits() as usize)?;
        }
        let pixels = self.u(96);
        let pitch = self.low(94);
        let valid = self.high(97);
        self.ensure(96, pixels > 0 && pixels <= 0xffff, "invalid pixel count")?;
        self.ensure(94, pitch > 0 && pitch.is_multiple_of(LANES), "expected 64-aligned conversion pitch")?;
        self.ensure(97, valid > 0 && valid <= pitch && self.low(97) == pixels, "unsupported conversion input shape")?;
        self.ensure(94, self.high(94) == if nchw_scalar { LANES } else { pitch }, "unsupported conversion output shape")?;
        self.expect(95, pixels << 16 | 1)?;
        self.expect(98, 0x1_0000)?;
        self.expect(101, 0x21)?;
        self.expect(118, 0x1e00)?;
        self.expect(119, 0x4000_0001)?;
        let size = pixels * pitch;
        let units = size / UNIT;
        self.common_vector_pe(units)?;
        self.ensure(134, load.count == 1 && load.total() == 4 * size, "FP32 transfer size differs from conversion shape")?;
        if nchw_scalar {
            self.expect(83, 0x40)?;
            self.expect(85, (4 * units) << 16)?;
            self.expect(113, 0x4000_0001)?;
            self.expect(114, 1)?;
            self.expect(115, units)?;
            self.expect(116, 0x1_0000 | units)?;
        } else {
            self.ensure(83, self.u(83) == pixels * 64 + 1 || (pixels == 2 && self.u(83) == 0x81), "unsupported conversion PE dimensions")?;
            self.expect(85, ((4 * units) << 16) | 4)?;
            self.expect(86, ((pitch / 16) << 16) | pixels)?;
            self.expect(87, 0x4_0000)?;
            self.expect(113, 0x2000_0000)?;
            self.expect(116, units)?;
        }
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && extra == NONE && input * BANK_BYTES == load.sram, "unsupported conversion banks")?;
        let dest = self.bank(120, output, size)?;
        Ok(Convert { pixels, pitch, source: load.sram, dest, function: Function::Affine(fp24::truncate(scale), fp24::truncate(offset)) })
    }

    fn vector(&self, op: u32, load: Option<&Transfer>, second: Option<&Transfer>, constant: Option<&Fetch>) -> Result<Vector> {
        let is_elementwise = self.raw(0) == CLS_ELEMENTWISE;
        let is_quant = self.raw(0) == CLS_INPUT_CONVERT;
        let is_dequant = self.raw(0) == CLS_LINEAR;
        let is_requant = self.raw(0) == CLS_CONV_INT8;
        let pitched = is_elementwise && op == 0xa080 && self.raw(1) == 0x4000_0000;
        let resident_quant = is_quant && constant.is_some();
        if pitched {
            self.ensure(126, second.is_none(), "pitched product forbids a second operand load")?;
            self.ensure(130, constant.is_some(), "pitched product requires a constant fetch")?;
            for word in [139, 224] {
                self.ensure(word, self.raw(word) == 0, "pitched product keeps its result in SRAM")?;
            }
        }
        let [first_bank, weight, out_bank, extra] = self.banks(120)?;
        let (in_kind, out_kind) =
            (if is_dequant || is_requant { Kind::I8 } else { Kind::F32 }, if is_quant || is_requant { Kind::I8 } else { Kind::F32 });
        let mut scales = (1.0, 1.0);
        let mut pitch = None;
        // A table may preload the multiplier of the next command into a bank it does not use.
        let preload = op == 0x1080 && second.is_some();
        let offset;
        let (count, valid, function) = if is_dequant || is_requant {
            self.expect(1, if is_dequant { 0x2080_2000 } else { 0x2040_2000 })?;
            self.expect(13, if is_dequant { 0x80 } else { 0x88 })?;
            self.expect(83, 0x40)?;
            let count = self.low(94);
            self.shape_vector(count, count)?;
            self.expect(85, (count / 64) << 16)?;
            self.expect(92, 0x8001_0004)?;
            self.expect(102, 0x41_0000)?;
            if is_dequant {
                self.expect(113, 0x4000_0004)?;
                self.expect(114, count / 16)?;
                self.expect(115, 4)?;
                self.expect(116, 0x4_0000 | (count / 16))?;
                self.expect(118, 0x1e04)?;
            } else {
                self.clamp()?;
                self.expect(113, 0x2000_0000)?;
                self.expect(116, count / 64)?;
                self.expect(118, 0x1e00)?;
            }
            self.one_of(125, if load.is_some() { &[1] } else { &[1, 5] })?;
            self.expect(177, 0x8001_0000)?;
            self.expect(179, 0x40_0000)?;
            self.expect(187, 0x41_0000)?;
            self.expect(205, NO_BANKS as usize)?;
            offset = 0.0;
            (count, count, Function::Affine(fp24::truncate(self.finite(17)?), fp24::truncate(self.finite(18)?)))
        } else if is_quant {
            self.expect(1, if resident_quant { 0x4000_0000 } else { 0x4040_2000 })?;
            self.clamp()?;
            self.expect(125, if resident_quant { 0x41 } else { 1 })?;
            self.expect(83, 0x41)?;
            let count = self.low(94);
            let valid = if resident_quant { self.high(97) } else { count };
            self.shape_vector(count, valid)?;
            let u = count / 16;
            self.expect(85, u << 16 | 4)?;
            self.expect(86, u << 16 | 1)?;
            self.expect(113, 0x2000_0000)?;
            self.expect(116, count / 64)?;
            self.expect(118, 0x1e00)?;
            self.common_vector_pe(count / 64)?;
            if op == 0x60_1088 {
                self.expect(17, 1.0f32.to_bits() as usize)?;
                self.expect(87, 0x4_0000)?;
                offset = 0.0;
                (count, valid, Function::Table(self.pwl()?))
            } else {
                scales = self.binary_scales(op)?;
                if resident_quant {
                    self.ensure(17, scales == (1.0, 1.0), "resident addition takes unit operand factors")?;
                }
                self.expect(87, 0x4_0001)?;
                self.expect(88, 0x4_0000 | u)?;
                self.expect(89, 0x1_0004)?;
                offset = self.finite(19)?;
                (count, valid, if op == 0x60_6088 { Function::Add } else { Function::Mul })
            }
        } else {
            self.expect(1, if pitched { 0x4000_0000 } else { 0x4040_2000 })?;
            self.expect(83, 1)?;
            self.expect(94, 0x40_0000)?;
            self.expect(118, 4)?;
            self.expect(
                125,
                if pitched {
                    0x45
                } else if constant.is_some() {
                    0x41
                } else {
                    1
                },
            )?;
            let u = self.u(116);
            self.ensure(116, u > 0 && u <= BANK_UNITS as usize, "unsupported elementwise length")?;
            self.common_vector_pe(u)?;
            offset = 0.0;
            if pitched {
                let row = self.high(86);
                self.ensure(
                    86,
                    (u..=BANK_UNITS as usize).contains(&row),
                    "operand row pitch is smaller than the result or exceeds a bank",
                )?;
                pitch = Some(row);
            }
            let row = pitch.unwrap_or(u);
            self.expect(85, u << 16 | u)?;
            self.expect(86, row << 16 | 1)?;
            self.expect(113, 0x2000_0000 | u)?;
            self.expect(114, row)?;
            self.expect(115, 1)?;
            if matches!(op, 0x6080 | 0xa080) {
                scales = self.binary_scales(op)?;
                self.expect(87, 1)?;
                self.expect(88, u << 16 | row)?;
                self.expect(89, 0x1_0000)?;
            }
            if op == 0x1080 {
                self.expect(17, 1.0f32.to_bits() as usize)?;
            }
            let fnc = match op {
                0x80 => Function::Scale(fp24::truncate(self.finite(17)?)),
                0x1080 => Function::Table(self.pwl()?),
                0x6080 => Function::Add,
                0xa080 => Function::Mul,
                _ => return Err(self.error(13, "unknown elementwise operation")),
            };
            (u * 16, u * 16, fnc)
        };

        let binary = matches!(function, Function::Add | Function::Mul);
        let count = pitch.map_or(count, |row| row * 16);
        let input_bytes = valid * if in_kind == Kind::I8 { 1 } else { 4 };
        let output_bytes = count * if out_kind == Kind::I8 { 1 } else { 4 };
        self.ensure(120, first_bank < SRAM_BANKS && weight == NONE, "unsupported vector operand banks")?;
        let source = self.bank(120, if second.is_some() && !preload { extra } else { first_bank }, input_bytes)?;
        if let Some(load) = load {
            self.ensure(
                134,
                !resident_quant && load.count == 1 && load.total() == pitch.map_or(input_bytes, |u| u * UNIT),
                "operand load disagrees with the vector shape or residency",
            )?;
            self.ensure(138, load.sram == source, "first operand loads into the wrong bank")?;
        } else {
            self.ensure(134, resident_quant || is_requant || is_dequant, "missing vector input")?;
        }
        let operand = match (binary, second, constant) {
            (false, None, None) => {
                self.ensure(120, extra == NONE, "unexpected second operand bank")?;
                None
            }
            (false, Some(b), None) if preload => {
                let bank = b.sram / BANK_BYTES;
                self.ensure(
                    129,
                    extra == NONE
                        && b.count == 1
                        && b.total() == input_bytes
                        && b.sram.is_multiple_of(BANK_BYTES)
                        && bank != first_bank
                        && bank != out_bank,
                    "preload overlaps the table operands",
                )?;
                None
            }
            (true, Some(b), None) => {
                self.ensure(
                    126,
                    b.count == 1 && b.total() == input_bytes && b.sram == first_bank * BANK_BYTES,
                    "unsupported second-operand layout",
                )?;
                Some(VectorOperand::Tensor(b.sram))
            }
            (true, None, Some(f)) if pitched || resident_quant => {
                let bytes = pitch.map_or(count * 4, |u| u * UNIT);
                self.ensure(131, f.len == bytes, "FP32 constant length differs from the operand pitch")?;
                self.ensure(133, f.dest == self.bank(120, extra, bytes)?, "FP32 constant loads into the wrong bank")?;
                Some(VectorOperand::Constant(f.dest))
            }
            (true, None, Some(f)) if op == 0xa080 => {
                self.ensure(
                    131,
                    f.len == input_bytes && f.dest == self.bank(120, extra, input_bytes)?,
                    "unsupported FP32 constant layout",
                )?;
                Some(VectorOperand::Constant(f.dest))
            }
            _ => return Err(self.error(126, "missing or unexpected second operand")),
        };
        Ok(Vector {
            source,
            dest: self.bank(120, out_bank, output_bytes)?,
            count,
            valid,
            function,
            second: operand,
            scales,
            input_kind: in_kind,
            output_kind: out_kind,
            source_row: 0,
            dest_row: 0,
            offset,
        })
    }

    fn compact_vector(&self, load: Option<&Transfer>) -> Result<Vector> {
        self.expect(1, 0x4000_0000)?;
        let packed = self.raw(83) == 0;
        let strided = !packed && self.raw(113) != 0;
        self.expect(83, usize::from(!packed))?;
        self.expect(94, 0x40_0000)?;
        self.expect(118, 4)?;
        let units = if strided { self.low(116) } else { self.u(116) };
        self.ensure(116, (1..=BANK_UNITS as usize).contains(&units), "invalid FP32 vector length")?;
        self.common_vector_pe(units)?;
        self.expect(17, 1.0f32.to_bits() as usize)?;
        let (source_row, dest_row, input_units, output_units) = if packed {
            self.expect(125, 1)?;
            self.expect(85, units << 16)?;
            self.expect(113, 0x2000_0000 | units)?;
            let padded = units.next_multiple_of(4);
            self.expect(114, padded)?;
            (0, 0, units, padded)
        } else {
            self.one_of(125, &[1, 5])?;
            let rows = self.low(86);
            self.ensure(86, rows > 0, "empty compact copy")?;
            self.expect(86, 0x4_0000 | rows)?;
            let used = self.low(85);
            self.ensure(85, (1..=3).contains(&used) && used * rows == units, "invalid compact copy extent")?;
            self.expect(85, units << 16 | used)?;
            if strided {
                self.expect(125, 5)?;
                self.expect(87, 0x4_0000)?;
                self.expect(113, 0x4000_0000 | used)?;
                self.expect(114, used)?;
                self.expect(115, rows)?;
                self.expect(116, rows << 16 | units)?;
            }
            (64, used * 16, rows * 4, units)
        };
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && extra == NONE, "unexpected FP32 copy bank")?;
        let source = self.bank(120, input, input_units * UNIT)?;
        if let Some(load) = load {
            self.ensure(134, !packed && load.count == 1 && load.total() == input_units * UNIT, "load differs from compact copy input")?;
            self.ensure(138, load.sram == source, "compact copy input loads into the wrong bank")?;
        }
        let dest = self.bank(120, output, output_units * UNIT)?;
        self.ensure(120, disjoint((source, input_units * UNIT), (dest, output_units * UNIT)), "FP32 copy operands overlap")?;
        Ok(Vector {
            source,
            dest,
            count: output_units * 16,
            valid: units * 16,
            function: Function::Scale(1.0),
            second: None,
            scales: (1.0, 1.0),
            input_kind: Kind::F32,
            output_kind: Kind::F32,
            source_row,
            dest_row,
            offset: 0.0,
        })
    }

    fn alu(&self, op: u32) -> Result<crate::sram::Alu> {
        use crate::sram::{Alu, MAX_SUM, Op, SUM_BLOCK};
        let [a, weight, d, b] = self.banks(120)?;
        self.ensure(120, weight == NONE && a != d && b != d && a != b, "conflicting ALU banks")?;
        for (w, v) in [
            (94, 0x40_0000),
            (102, 0x41_0000),
            (118, 4),
            (125, 1),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
            (205, NO_BANKS as usize),
        ] {
            self.expect(w, v)?;
        }
        let units = self.u(116);
        self.ensure(116, (1..=BANK_UNITS as usize).contains(&units), "invalid SRAM vector length")?;
        let mut count = units * 16;
        let mut row = 1;
        let mut repeat = count;
        let mut scale = 1.;
        let mut other = 1.;
        let mut bias = 0.;
        let operation = if op == 0 {
            self.expect(1, 0x4080_2000)?;
            self.expect(92, 0x8001_000a)?;
            self.expect(116, 1)?;
            let n = self.u(121) & 0xfff;
            let rows = self.low(122);
            self.ensure(121, n > 0 && matches!(rows, 1 | 16) && n * rows <= BANK_UNITS as usize, "invalid reduction")?;
            let width = n * 16;
            self.ensure(
                121,
                width == 16 || width.is_multiple_of(SUM_BLOCK) && width <= MAX_SUM,
                "no recording covers a sum of this width",
            )?;
            self.expect(121, (4 << 24) | (n << 12) | n)?;
            self.expect(122, ((n * rows) << 16) | rows)?;
            count = width * rows;
            Op::Sum { width }
        } else {
            self.expect(1, 0x4000_0000)?;
            self.expect(92, 0x8001_0004)?;
            self.expect(85, units << 16)?;
            scale = fp24::truncate(self.finite(17)?);
            bias = fp24::truncate(self.finite(18)?);
            if b != NONE || op == 0xa0 {
                other = fp24::truncate(self.finite(21)?);
            }
            if b != NONE {
                if self.raw(75) != 0 {
                    row = self.low(75);
                    self.ensure(
                        75,
                        // The length in units has 8 bits.
                        (1..=0xff).contains(&(row / 16)) && row.is_multiple_of(16) && count.is_multiple_of(row) && count / row <= 16,
                        "invalid broadcast",
                    )?;
                    self.expect(75, (1 << 24) | ((row / 16) << 16) | row)?;
                    repeat = count / row;
                } else if self.raw(87) != 0 {
                    self.expect(87, 1)?;
                    repeat = self.high(88) * 16;
                    self.ensure(88, repeat != 0 && count.is_multiple_of(repeat), "invalid repeat")?;
                    self.expect(88, (repeat / 16) << 16)?;
                    self.expect(89, (count / repeat) << 16)?;
                } else {
                    self.expect(116, 1)?;
                }
            }
            match op {
                0x80 => Op::Affine,
                0xa0 => {
                    self.ensure(17, (scale, bias, other) == (1.0, 0.0, 1.0), "a square takes no factors")?;
                    Op::Square
                }
                0x8080 => Op::Multiply,
                0x1080 | 0x5080 => {
                    // The range reduction of the reciprocal root: exponents move by 10, results by 5.
                    self.expect(71, 1)?;
                    self.expect(72, self.u(38) >> 8)?;
                    self.expect(73, self.u(24) >> 8)?;
                    self.expect(74, 0x0a05_f6fb)?;
                    Op::Table(Function::Table(self.pwl()?))
                }
                _ => return Err(self.error(13, "unknown SRAM operation")),
            }
        };
        self.ensure(120, (b != NONE) == matches!(op, 0x8080 | 0x5080), "wrong SRAM operand count")?;
        Ok(Alu {
            src: self.bank(120, a, count * 4)?,
            dst: self.bank(120, d, units * 64)?,
            count,
            rhs: if b == NONE { None } else { Some(self.bank(120, b, repeat * 4)?) },
            row,
            repeat,
            scale,
            bias,
            other,
            op: operation,
        })
    }

    /// Words 17 and 21 scale the operands in the first and last bank of word 120. An operation with
    /// two DRAM operands loads its first one into the last bank.
    /// Only additions of two DRAM operands have recordings with factors other than one.
    fn binary_scales(&self, op: u32) -> Result<(f32, f32)> {
        let (second, first) = (fp24::truncate(self.finite(17)?), fp24::truncate(self.finite(21)?));
        self.ensure(17, op & 0xe000 == 0x6000 || (first, second) == (1.0, 1.0), "a product takes no operand factors")?;
        Ok((first, second))
    }

    fn shape_vector(&self, count: usize, valid: usize) -> Result<()> {
        self.ensure(94, count > 0 && count <= 16_384 && count.is_multiple_of(LANES), "unsupported quantizer vector length")?;
        self.expect(94, count << 16 | count)?;
        self.expect(95, 0x1_0001)?;
        self.expect(96, 1)?;
        self.ensure(97, (1..=count).contains(&valid), "valid channels exceed the vector length")?;
        self.expect(97, valid << 16 | 1)?;
        self.expect(98, 0x1_0000)?;
        self.expect(101, 0x21)?;
        self.expect(119, 0x4000_0001)
    }

    fn transpose(&self) -> Result<(Transpose, Option<Transfer>)> {
        self.expect(1, 0x2000_0000)?;
        self.expect(4, 0x8000_0000)?;
        let rows = self.high(5);
        self.ensure(5, rows > 0, "empty FP32 transpose")?;
        self.expect(5, rows << 16)?;
        let columns = self.u(114);
        self.ensure(
            114,
            (1..=BANK_UNITS as usize).contains(&columns) && (rows == 1 || columns == 1),
            "expected a row or column transpose",
        )?;
        let input_units = columns.div_ceil(16);
        let chunk = if rows == 1 { columns.min(16) } else { 16 };
        self.expect(6, (2 * chunk) << 24 | input_units << 16)?;
        self.expect(92, 0x8001_0008)?;
        self.expect(94, 0x40_0000)?;
        self.expect(102, 0x41_0000)?;
        self.expect(113, 0x2000_0000 | (input_units * 16))?;
        self.expect(118, 4)?;
        let load = self.main_load(134, Kind::F32)?;
        self.one_of(125, if load.is_some() { &[1] } else { &[1, 5] })?;
        self.idle_pe1()?;
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && extra == NONE, "unexpected FP32 transpose bank")?;
        let input_bytes = rows * input_units * UNIT;
        let source = self.bank(120, input, input_bytes)?;
        let output_bytes = rows.div_ceil(16) * columns * UNIT;
        let dest = self.bank(120, output, output_bytes)?;
        self.ensure(120, disjoint((source, input_bytes), (dest, output_bytes)), "FP32 transpose operands overlap")?;
        if let Some(load) = &load {
            self.ensure(134, load.sram == source && load.total() == input_bytes, "FP32 transpose load differs from its input")?;
        }
        Ok((Transpose { source, dest, rows, columns }, load))
    }

    fn copy_transposed(&self) -> Result<SramCopy> {
        self.expect(1, 0x2040_2000)?;
        self.clamp()?;
        self.expect(17, 1.0f32.to_bits() as usize)?;
        self.expect(83, 1)?;
        let units = self.high(85);
        self.ensure(85, (1..=BANK_UNITS as usize).contains(&units), "invalid FP32 column length")?;
        self.expect(85, units << 16 | units)?;
        self.expect(86, units << 16 | 1)?;
        self.expect(87, units << 16)?;
        self.expect(92, 0x8001_0004)?;
        self.expect(94, 0x40_0000)?;
        self.expect(102, 0x41_0000)?;
        self.expect(113, 0x4000_0001)?;
        self.expect(114, 1)?;
        self.expect(115, units)?;
        self.expect(116, units << 16 | units)?;
        self.expect(125, 5)?;
        self.idle_pe1()?;
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && extra == NONE, "unexpected FP32 copy bank")?;
        let bytes = units * UNIT;
        let source = self.bank(120, input, bytes)?;
        let dest = self.bank(120, output, bytes)?;
        self.ensure(120, disjoint((source, bytes), (dest, bytes)), "FP32 copy operands overlap")?;
        Ok(SramCopy { word: 120, source, source_stride: bytes, dest, dest_stride: bytes, blocks: 1, bytes, kind: Some(Kind::F32) })
    }

    fn dot(&self, op: u32, kind: Kind) -> Result<Dot> {
        let mode = self.word(1);
        let average = if self.raw(10) == 0x4000_0000 {
            self.expect(10, 0x4000_0000)?;
            self.ensure(0, kind == Kind::I8, "global average requires INT8 results")?;
            self.one_of(1, &[0x2000_0300, 0x2000_0900])?;
            Some(self.reciprocal(self.u(11))?)
        } else {
            None
        };
        let batch = (mode >> 20) & 0x1f;
        let base = mode & !0x01f0_0000;
        self.ensure(
            1,
            average.is_some()
                || matches!(base, 0x2000_0000 | 0x2000_0200 | 0x2000_0800 | 0x2000_2000 | 0x2000_2200 | 0x2000_2800)
                    && (batch == 0 || (4..=16).contains(&batch) && base & 0x2000 != 0),
            "unsupported linear/convolution mode",
        )?;
        self.ensure(13, op & !0x7d0f == 0x1_0280, format!("unsupported linear/convolution flags {op:#x}"))?;
        let suffix = op & 0x10f;
        let int8 = kind == Kind::I8;
        // Bit 0 marks a partial last group on two PEs. With a residual, both PEs share one scale memory.
        let known = if int8 { matches!(suffix, 8 | 0x10e | 0x10f) || (suffix == 9 && op & 0x4000 != 0) } else { suffix == 0 };
        self.ensure(13, known, "unexpected quantization flags")?;
        if int8 {
            self.clamp()?;
        }
        let secondary_prefix = matches!(suffix, 0x10e | 0x10f);
        let residual = match op & 0x6000 {
            0 => None,
            f @ (0x4000 | 0x6000) => Some((fp24::truncate(self.finite(21)?), f == 0x4000)),
            _ => return Err(self.error(13, "unsupported residual operand order")),
        };
        let activation = match op & 0x1c00 {
            0 => Activation::None,
            f @ (0x400 | 0xc00) => {
                let floor = self.finite(20)?;
                if secondary_prefix {
                    self.expect(19, floor.to_bits() as usize)?;
                }
                let ceil = if f == 0xc00 { self.finite(23)? } else { f32::INFINITY };
                self.ensure(23, floor <= ceil, "activation ceiling is below floor")?;
                Activation::Clamp { floor, ceil }
            }
            0x1000 => Activation::Table(Function::Table(self.pwl()?)),
            _ => return Err(self.error(13, "unsupported linear/convolution activation")),
        };
        let first_banks = self.banks(120)?;
        let mut pes = Vec::new();
        for block in [0, PE1] {
            let banks = self.banks(120 + block)?;
            if block != 0 && banks == [NONE; 4] {
                self.expect(177, 0x8001_0000)?;
                self.ensure(179, self.low(179) == 0, "idle PE has output channels")?;
                self.expect(187, 0x41_0000)?;
                if self.raw(215) == 0 {
                    self.one_of(210, if self.raw(125) & 4 != 0 { &[0, 4] } else { &[0] })?;
                }
                continue;
            }
            pes.push(self.pe(block, banks, first_banks, kind, secondary_prefix && block != 0, residual.is_some(), average.is_some())?);
        }
        if average.is_some() {
            self.ensure(11, pes.iter().all(|p| p.pixels() == self.u(11)), "global average PEs must each cover all pixels")?;
        }
        for (i, pe) in pes.iter().enumerate() {
            let result = || pe.result_segments(kind, average.is_some());
            for input in &pes {
                self.ensure(120 + pe.base, disjoint_segments(result(), input.input_segments()), "convolution result overlaps an input")?;
                self.ensure(
                    120 + pe.base,
                    disjoint_segments(result(), input.residual_segments()),
                    "convolution result overlaps a residual",
                )?;
            }
            for other in &pes[..i] {
                self.ensure(
                    120 + pe.base,
                    disjoint_segments(result(), other.result_segments(kind, average.is_some())),
                    "convolution results overlap",
                )?;
            }
        }
        Ok(Dot { layer: self.high(2), pes, kind, activation, residual, average })
    }

    #[allow(clippy::too_many_arguments)]
    fn pe(
        &self,
        b: usize,
        banks: [usize; 4],
        first: [usize; 4],
        kind: Kind,
        secondary_prefix: bool,
        residual: bool,
        average: bool,
    ) -> Result<Pe> {
        let [input, weight, output, rbank] = banks;
        let out_h = self.high(95 + b);
        let out_w = self.low(95 + b);
        let px = self.u(96 + b);
        self.ensure(96 + b, px > 0 && px == out_h * out_w && px <= 0x3ff_ffff, "invalid output pixel geometry")?;
        self.expect(83 + b, px * 64)?;
        let outputs = self.low(94 + b);
        let total = self.high(94 + b);
        self.ensure(
            94 + b,
            outputs > 0 && outputs <= total && total.is_multiple_of(LANES) && outputs.is_multiple_of(LANES),
            "invalid output channel geometry",
        )?;
        let channels = self.high(97 + b);
        let input_h = self.low(97 + b);
        let input_w = self.high(98 + b);
        self.ensure(97 + b, channels > 0 && input_h > 0, "invalid input geometry")?;
        self.ensure(98 + b, input_w > 0 && self.low(98 + b) == outputs, "invalid input width or repeated output length")?;
        let filter_channels = self.high(99 + b);
        let shape = self.low(99 + b);
        let kernel = (shape >> 6) & 31;
        let depthwise = filter_channels == 1 && channels != 1;
        self.ensure(
            99 + b,
            (matches!(kernel, 1 | 3) || kernel == 5 && depthwise && kind == Kind::I8)
                && shape == kernel << 11 | kernel << 6
                && (filter_channels == channels || (filter_channels == 1 && channels <= outputs)),
            "unsupported filter geometry",
        )?;
        let chunk = self.u(92 + b);
        let size = (chunk >> 16) & 0xff;
        if depthwise {
            self.expect(92 + b, 0x8001_0101)?;
        } else {
            self.ensure(92 + b, chunk & 0xff00_ffff == 0x8100_0100 && size > 0 && size <= 32 && size <= px, "unsupported pixel chunk")?;
        }
        let rem = (px - 1) % size + 1;
        self.expect(93 + b, rem << 26 | (px - rem))?;
        let pad = self.word(100 + b);
        let padding = std::array::from_fn(|i| ((pad >> (6 * i)) & 0x3f) as usize);
        self.ensure(100 + b, padding.iter().all(|&v| v <= kernel / 2), "unsupported convolution padding")?;
        let stride = self.low(101 + b) & 0xf;
        self.ensure(101 + b, matches!(stride, 1 | 2), "unsupported stride")?;
        // Each resident block can include rows outside this PE's window.
        let resident = kind == Kind::I8 && !average;
        let skip = self.high(101 + b);
        self.ensure(
            101 + b,
            skip == 0 || (resident && skip.is_multiple_of(input_w) && (kernel == 1 || skip / input_w <= kernel / 2)),
            "unsupported gap between input blocks",
        )?;
        self.expect(101 + b, skip << 16 | (stride * 2) << 4 | stride)?;
        // A load packs its blocks, so only an image already in SRAM has gaps. PE1 can share PE0's input.
        let load_word = if residual { 126 } else { 134 };
        let shares_input = b != 0 && (input == NONE || input == first[0]);
        let loads = self.raw(load_word + b) != 0 || (shares_input && self.raw(load_word) != 0);
        self.ensure(101 + b, skip == 0 || !loads, "a gap between input blocks that this command loads")?;
        let input_offset = self.u(103 + b);
        self.ensure(
            103 + b,
            input_offset == 0 || (resident && !loads && input_offset.is_multiple_of(input_w)),
            "input offset requires resident rows",
        )?;
        let [top, bottom, left, right] = padding;
        self.ensure(
            95 + b,
            (out_w - 1) * stride + kernel <= input_w + left + right && (out_h - 1) * stride + kernel <= input_h + top + bottom,
            "convolution window exceeds the loaded image and padding",
        )?;
        let residual_gap = if residual && resident { self.low(102 + b) } else { 0 };
        self.expect(102 + b, 0x41_0000 | residual_gap)?;
        self.expect(119 + b, (1 << 30) / out_w + 1)?;
        let pword = if secondary_prefix { 109 + b } else { 107 + b };
        let pos = self.u(pword);
        self.expect(pword + 1, pos)?;
        self.ensure(pword, pos * 32 + outputs <= PREFIX_CHANNELS, "tile exceeds scale memory")?;
        let int8 = kind == Kind::I8;
        let (mut out_stride, mut out_offset) = (None, 0);
        if int8 {
            out_offset = self.u(104 + b);
            self.ensure(104 + b, resident || out_offset == 0, "global average has no output offset")?;
            if resident && self.raw(113 + b) != 0x2000_0000 {
                // The result stays in SRAM with gaps between its channel blocks.
                self.ensure(113 + b, px <= 0xffff, "too many pixels for a result with a stride")?;
                self.expect(113 + b, 0x2000_0000 | px)?;
                let stride = self.u(114 + b);
                self.ensure(114 + b, stride >= px && stride.is_multiple_of(out_w), "invalid result block pitch")?;
                self.ensure(125 + b, self.raw(125 + b) & 4 != 0, "a result with a stride must stay in SRAM")?;
                self.ensure(
                    104 + b,
                    out_offset <= stride - px && out_offset.is_multiple_of(out_w),
                    "result offset lies outside its block",
                )?;
                out_stride = Some(stride);
            } else {
                self.expect(113 + b, 0x2000_0000)?;
            }
            self.expect(116 + b, (if average { 1 } else { px }) * (outputs / 64))?;
            self.expect(118 + b, 0x1e00)?;
        } else {
            self.one_of(113 + b, &[0x2000_0004, 0x4000_0004])?;
            let wide = self.raw(113 + b) == 0x4000_0004;
            self.expect(114 + b, outputs / 16)?;
            self.expect(115 + b, if wide { px * 4 } else { 0 })?;
            self.expect(116 + b, (if wide { 0x4_0000 } else { 0 }) | (px * (outputs / 16)))?;
            self.expect(118 + b, 0x1e04)?;
        }
        let ctrl = self.word(125 + b);
        let width = m1a_pack::width_field(ctrl);
        self.ensure(
            125 + b,
            ctrl & !0x18fd == 0
                && ctrl & 1 == 1
                && (width == 0 || m1a_pack::width(ctrl).is_some())
                && (width > 0) == (self.raw(130 + b) != 0),
            "unsupported compute control flags",
        )?;
        let in_px = input_h * input_w;
        let in_stride = in_px + skip;
        self.ensure(103 + b, channels <= LANES || input_offset + in_px <= in_stride, "input offset lies outside its block")?;
        let input_bytes = ((channels.div_ceil(LANES) - 1) * in_stride + in_px) * LANES;
        let source = self.bank(120 + b, if input == NONE { first[0] } else { input }, input_bytes)? + input_offset * LANES;
        self.extent(103 + b, source, input_bytes, SRAM_BYTES, "SRAM input")?;
        let weights = self.bank(120 + b, if weight == NONE { first[1] } else { weight }, UNIT)?;
        let output_bytes = if let Some(stride) = out_stride {
            ((outputs / LANES - 1) * stride + px) * LANES
        } else {
            (if average { 1 } else { px }) * outputs * if int8 { 1 } else { 4 }
        };
        let dest = self.bank(120 + b, output, output_bytes)? + out_offset * LANES;
        self.extent(104 + b, dest, output_bytes, SRAM_BYTES, "SRAM result")?;
        let residual = if residual {
            let offset = self.u(106 + b);
            self.ensure(
                102 + b,
                residual_gap == 0 || (self.raw(134 + b) == 0 && residual_gap.is_multiple_of(out_w)),
                "residual block gaps require resident rows",
            )?;
            self.ensure(
                106 + b,
                offset == 0 || (resident && self.raw(134 + b) == 0 && offset.is_multiple_of(out_w)),
                "residual offset requires resident rows",
            )?;
            let len = ((outputs / LANES - 1) * (px + residual_gap) + px) * LANES;
            let at = self.bank(120 + b, rbank, len)? + offset * LANES;
            self.extent(106 + b, at, len, SRAM_BYTES, "SRAM residual")?;
            Some(at)
        } else {
            self.ensure(120 + b, rbank == NONE, "unexpected residual bank")?;
            None
        };
        Ok(Pe {
            base: b,
            source,
            weights,
            dest,
            prefix_mem: usize::from(secondary_prefix),
            scale_pos: pos * 32,
            channels,
            filter_channels,
            outputs,
            residual,
            residual_stride: px + residual_gap,
            in_stride,
            out_stride,
            window: Window { input_h, input_w, out_h, out_w, kernel, stride, padding, pad_code: (pad >> 24) as i8 },
        })
    }

    /// Words of a PE1 that takes no part in an RGB command.
    fn idle_pe1(&self) -> Result<()> {
        for (w, v) in [(177, 0x8001_0000), (179, 0x40_0000), (187, 0x41_0000), (205, NO_BANKS as usize)] {
            self.expect(w, v)?;
        }
        Ok(())
    }

    /// Output rows and pixels of one PE of an RGB command.
    fn rgb_shape(&self, b: usize) -> Result<(usize, usize, usize)> {
        let (rows, width, px) = (self.high(95 + b), self.low(95 + b), self.u(96 + b));
        self.ensure(96 + b, px > 0 && px == rows * width, "invalid RGB pixel geometry")?;
        Ok((rows, width, px))
    }

    /// The load, source and result banks of one PE of an RGB command.
    fn rgb_banks(&self, b: usize, kind: Kind, input: usize, output: usize) -> Result<(Transfer, usize)> {
        let load = self.main_load(134 + b, kind)?.ok_or_else(|| self.error(134 + b, "missing RGB input"))?;
        let [source, weight, dest, extra] = self.banks(120 + b)?;
        self.ensure(120 + b, weight == NONE && extra == NONE, "unexpected bank on an RGB command")?;
        self.ensure(134 + b, load.count == 1 && load.total() == input, "load size differs from the RGB rows")?;
        self.ensure(138 + b, load.sram == self.bank(120 + b, source, input)?, "load destination disagrees with operand bank")?;
        Ok((load, self.bank(120 + b, dest, output)?))
    }

    /// The operands and results of both PEs, as (start, length), must not share SRAM.
    fn rgb_apart(&self, areas: &[(usize, usize)]) -> Result<()> {
        for (i, &(at, len)) in areas.iter().enumerate() {
            let apart = areas[..i].iter().all(|&(other, size)| at + len <= other || other + size <= at);
            self.ensure(120 + i / 2 * PE1, apart, "operands or results of an RGB command overlap")?;
        }
        Ok(())
    }

    /// UINT8 image bytes to INT8 codes. Every recorded graph subtracts 128, so other constants are refused.
    fn image_bytes(&self, op: u32) -> Result<(Vec<Transfer>, Vec<Span>)> {
        let (one, off) = (1f32.to_bits() as usize, (-128f32).to_bits() as usize);
        self.expect(1, 0x0040_2000)?;
        self.clamp()?;
        self.expect(17, one)?;
        self.expect(18, off)?;
        let both = op == 0x188;
        if both {
            self.expect(16, off)?;
            self.expect(21, one)?;
        } else {
            self.idle_pe1()?;
        }
        let (mut loads, mut spans) = (Vec::new(), Vec::new());
        for &b in if both { &[0, PE1][..] } else { &[0] } {
            let (rows, width, px) = self.rgb_shape(b)?;
            let count = RGB * px;
            self.ensure(95 + b, count.is_multiple_of(UNIT), "RGB rows do not fill 64-byte units")?;
            self.ensure(95 + b, !both || (RGB * width).is_multiple_of(UNIT), "padded RGB rows are unsupported")?;
            let units = count / UNIT;
            for (w, v) in [
                (83, px * 64),
                (85, units << 16),
                (92, 0x8001_0004),
                (94, 0x40_0040),
                (97, RGB << 16 | rows),
                (98, width << 16),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, units),
                (118, 0x1e00),
                (119, (1 << 30) / width + 1),
                (125, 1),
            ] {
                self.expect(w + b, v)?;
            }
            let (load, dest) = self.rgb_banks(b, Kind::U8, count, count)?;
            spans.push(Span { source: load.sram, dest, count });
            loads.push(load);
        }
        self.rgb_apart(&spans.iter().flat_map(|s| [(s.source, s.count), (s.dest, s.count)]).collect::<Vec<_>>())?;
        Ok((loads, spans))
    }

    /// Packed RGB codes to one pixel per 64 lanes.
    fn pixels(&self) -> Result<(Transfer, Span)> {
        let (rows, width, px) = self.rgb_shape(0)?;
        let bytes = RGB * px;
        self.ensure(95, bytes.is_multiple_of(UNIT), "RGB rows do not fill 64-byte units")?;
        for (w, v) in [
            (1, 0x2000_0000),
            (81, 0x8000_0000),
            (92, 0x8001_0005),
            (94, RGB << 16 | LANES),
            (97, RGB << 16 | rows),
            (98, width << 16),
            (102, 0x41_0000),
            (113, 0x2000_0000),
            (116, px),
            (125, 1),
        ] {
            self.expect(w, v)?;
        }
        self.idle_pe1()?;
        let (load, dest) = self.rgb_banks(0, Kind::I8, bytes, px * LANES)?;
        let source = load.sram;
        self.rgb_apart(&[(source, bytes), (dest, px * LANES)])?;
        Ok((load, Span { source, dest, count: px }))
    }

    /// RGB rows to the 3x3 patches of a stem with stride 2, the only patches in the recorded graphs.
    fn patches(&self) -> Result<(Vec<Transfer>, Vec<ImagePe>)> {
        self.expect(1, 0x2000_0000)?;
        // The first command has no earlier result to store, and another class.
        let first = self.raw(0) == CLS_FORMAT;
        let (mut loads, mut pes) = (Vec::new(), Vec::new());
        for b in [0, PE1] {
            self.ensure(139 + b, (self.raw(139 + b) == 0) == first, "a patch command stores the patches of the one before it")?;
            let (out_h, out_w, px) = self.rgb_shape(b)?;
            self.ensure(96 + b, 2 * px <= 0xffff, "too many patches in one command")?;
            let (input_h, input_w) = (self.low(97 + b), self.high(98 + b));
            self.ensure(98 + b, input_h > 0 && input_w > 0, "empty RGB image")?;
            self.ensure(98 + b, (RGB * input_w).is_multiple_of(UNIT), "padded RGB rows are unsupported")?;
            let units = RGB * input_w / UNIT;
            for (w, v) in [
                (77, (0x8000 | units << 6 | (UNIT / 4)) << 16 | units << 5),
                (79, px << 16 | (2 * px)),
                (80, out_w << 16 | out_h),
                (92, 0x8001_0007),
                (94, if first { PATCH_LANES } else { LANES } << 16 | LANES),
                (97, RGB << 16 | input_h),
                (98, input_w << 16),
                (99, RGB << 16 | 3 << 11 | 3 << 6),
                (101, 0x42),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, px),
                (125, 1),
            ] {
                self.expect(w + b, v)?;
            }
            let pad = self.word(100 + b);
            let padding = std::array::from_fn(|i| ((pad >> (6 * i)) & 0x3f) as usize);
            let [top, bottom, left, right] = padding;
            self.ensure(
                100 + b,
                padding.iter().all(|&p| p <= 1)
                    && 2 * (out_w - 1) + 3 <= input_w + left + right
                    && 2 * (out_h - 1) + 3 <= input_h + top + bottom,
                "patches exceed the RGB rows and padding",
            )?;
            let (load, dest) = self.rgb_banks(b, Kind::I8, input_h * units * UNIT, px * LANES)?;
            pes.push(ImagePe {
                source: load.sram,
                dest,
                channels: RGB,
                window: Window { input_h, input_w, out_h, out_w, kernel: 3, stride: 2, padding, pad_code: (pad >> 24) as i8 },
            });
            loads.push(load);
        }
        let areas = |pe: &ImagePe| [(pe.source, RGB * pe.window.input_pixels()), (pe.dest, LANES * pe.window.pixels())];
        self.rgb_apart(&pes.iter().flat_map(areas).collect::<Vec<_>>())?;
        Ok((loads, pes))
    }

    fn sram_copy(
        &self,
        descriptor: usize,
        blocks: usize,
        units: usize,
        source: (usize, usize, usize),
        dest: (usize, usize, usize),
        kind: Option<Kind>,
    ) -> Result<SramCopy> {
        self.ensure(descriptor, blocks > 0 && units > 0, "empty SRAM copy")?;
        let (source_word, from_word, from) = source;
        let (dest_word, to_word, to) = dest;
        self.ensure(from_word, from >= units, "source blocks of an SRAM copy overlap")?;
        self.ensure(to_word, to >= units, "destination blocks of an SRAM copy overlap")?;
        let span = |stride: usize| ((blocks - 1) * stride + units) * UNIT;
        let copy = SramCopy {
            word: source_word,
            source: self.sram(source_word, span(from))?,
            source_stride: from * UNIT,
            dest: self.sram(dest_word, span(to))?,
            dest_stride: to * UNIT,
            blocks,
            bytes: units * UNIT,
            kind,
        };
        let apart = copy.segments(true).all(|a| copy.segments(false).all(|b| disjoint(a, b)));
        self.ensure(dest_word, apart, "source and destination of an SRAM copy overlap")?;
        Ok(copy)
    }

    fn sram_copies(&self, b: usize) -> Result<Vec<SramCopy>> {
        let mut copies = Vec::new();
        let ctl = if self.raw(130 + b) != 0 { 0x40 } else { 0 };
        self.expect(125 + b, ctl)?;
        // Later channels can consume data written by an earlier one.
        if self.raw(126 + b) != 0 {
            let cls = self.high(126 + b);
            self.ensure(126 + b, (0x341..=0x37f).contains(&cls), "unsupported second-channel SRAM copy descriptor")?;
            let units = self.low(126 + b);
            copies.push(self.sram_copy(
                126 + b,
                cls & 0x3f,
                units,
                (128 + b, 127 + b, self.u(127 + b)),
                (129 + b, 126 + b, units),
                None,
            )?);
        }
        if self.raw(130 + b) != 0 {
            let cls = self.u(130 + b);
            self.ensure(130 + b, (0x5001..=0x5fff).contains(&cls), "unsupported weight-channel SRAM copy descriptor")?;
            let units = self.high(131 + b);
            copies.push(self.sram_copy(
                130 + b,
                cls & 0xfff,
                units,
                (132 + b, 131 + b, self.low(131 + b)),
                (133 + b, 131 + b, units),
                Some(Kind::I8),
            )?);
        }
        if self.raw(134 + b) != 0 {
            let cls = self.high(134 + b);
            self.ensure(134 + b, (0xd001..=0xd0ff).contains(&cls), "unsupported main-channel SRAM copy descriptor")?;
            self.ensure(134 + b, self.raw(136 + b) != 0 || self.raw(138 + b) != 0, "main-channel SRAM copy lacks addresses")?;
            copies.push(self.sram_copy(
                134 + b,
                cls & 0xff,
                self.low(134 + b),
                (136 + b, 135 + b, self.u(135 + b)),
                (138 + b, 137 + b, self.u(137 + b)),
                Some(Kind::I8),
            )?);
        }
        Ok(copies)
    }

    fn reciprocal(&self, values: usize) -> Result<u32> {
        self.ensure(11, (1..=0x1_000000).contains(&values), "invalid average window size")?;
        let recip = ((1 << 24) + values / 2) / values;
        self.expect(12, recip)?;
        Ok(recip as u32)
    }

    fn image(&self, op: u32) -> Result<Image> {
        let resize = op == 0x188;
        let fnc = if resize {
            self.expect(1, 0x2040_2080)?;
            self.clamp()?;
            let scale = self.finite(17)?;
            let offset = self.finite(18)?;
            self.expect(16, offset.to_bits() as usize)?;
            self.expect(21, scale.to_bits() as usize)?;
            ImageOp::Upsample { scale: fp24::truncate(scale), offset: fp24::truncate(offset) }
        } else {
            self.one_of(1, &[0x2040_2100, 0x2000_0100])?;
            match self.word(10) {
                0x8000_0000 => ImageOp::MaxPool,
                0xc000_0000 => ImageOp::AveragePool(self.reciprocal(self.u(11))?),
                _ => return Err(self.error(10, "unsupported pooling operation")),
            }
        };
        let mut pes = Vec::with_capacity(2);
        for b in [0, PE1] {
            let [input, weight, output, extra] = self.banks(120 + b)?;
            self.ensure(120 + b, weight == NONE && extra == NONE, "pool/resize does not take other SRAM operands")?;
            let (out_h, out_w, px) = (self.high(95 + b), self.low(95 + b), self.u(96 + b));
            self.ensure(96 + b, px > 0 && px == out_h * out_w && px <= 0x3ff_ffff, "invalid pool/resize output shape")?;
            self.expect(83 + b, 64 * px)?;
            self.expect(92 + b, 0x8001_0001)?;
            let channels = self.high(97 + b);
            self.ensure(97 + b, channels > 0 && channels.is_multiple_of(LANES), "pool/resize channels must be 64-aligned")?;
            self.expect(94 + b, channels << 16 | channels)?;
            let (mut input_h, mut input_w) = (self.low(97 + b), self.high(98 + b));
            self.ensure(98 + b, input_h > 0 && input_w > 0 && self.low(98 + b) == channels, "invalid pool/resize input shape")?;
            let pad = self.word(100 + b);
            let padding = std::array::from_fn(|i| ((pad >> (6 * i)) & 0x3f) as usize);
            let kernel;
            let stride;
            if resize {
                self.ensure(
                    98 + b,
                    input_h == out_h && input_w == out_w && out_h.is_multiple_of(2) && out_w.is_multiple_of(2),
                    "nearest x2 command dimensions must describe a doubled image",
                )?;
                input_h /= 2;
                input_w /= 2;
                self.expect(99 + b, channels << 16 | 2 << 11 | 2 << 6)?;
                self.expect(100 + b, 0)?;
                self.expect(101 + b, 0x42)?;
                (kernel, stride) = (2, 2);
            } else {
                kernel = (self.low(99 + b) >> 6) & 31;
                self.ensure(99 + b, kernel > 0, "empty pooling window")?;
                self.expect(99 + b, 1 << 16 | kernel << 11 | kernel << 6)?;
                self.expect(11, kernel * kernel)?;
                stride = self.low(101 + b) & 15;
                self.ensure(101 + b, stride > 0, "empty pooling stride")?;
                self.expect(101 + b, (stride * 2) << 4 | stride)?;
                let [top, bottom, left, right] = padding;
                self.ensure(
                    100 + b,
                    padding.iter().all(|&p| p < kernel)
                        && (out_w - 1) * stride + kernel <= input_w + left + right
                        && (out_h - 1) * stride + kernel <= input_h + top + bottom,
                    "pooling window exceeds input and padding",
                )?;
                if matches!(fnc, ImageOp::MaxPool) {
                    self.ensure(100 + b, pad >> 24 == 0x80, "max pool padding must use the minimum code")?;
                }
            }
            self.expect(102 + b, 0x41_0000)?;
            self.expect(113 + b, 0x2000_0000)?;
            self.expect(116 + b, px * channels / LANES)?;
            self.expect(118 + b, 0x1e00)?;
            self.expect(119 + b, (1 << 30) / out_w + 1)?;
            self.expect(125 + b, 1)?;
            pes.push(ImagePe {
                source: self.bank(120 + b, input, channels * input_h * input_w)?,
                dest: self.bank(120 + b, output, channels * px)?,
                channels,
                window: Window { input_h, input_w, out_h, out_w, kernel, stride, padding, pad_code: (pad >> 24) as i8 },
            });
        }
        Ok(Image { pes, op: fnc })
    }
}

fn segments(base: usize, stride: usize, blocks: usize, bytes: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..blocks).map(move |i| (base + i * stride, bytes))
}

pub(crate) fn disjoint((a, len_a): (usize, usize), (b, len_b): (usize, usize)) -> bool {
    a + len_a <= b || b + len_b <= a
}

/// Compare two lists of segments ordered by their start addresses.
fn disjoint_segments(mut a: impl Iterator<Item = (usize, usize)>, mut b: impl Iterator<Item = (usize, usize)>) -> bool {
    let (mut left, mut right) = (a.next(), b.next());
    while let (Some(x), Some(y)) = (left, right) {
        if x.0 + x.1 <= y.0 {
            left = a.next();
        } else if y.0 + y.1 <= x.0 {
            right = b.next();
        } else {
            return false;
        }
    }
    true
}

impl Step {
    /// SRAM that the loads, fetches and results of this command overwrite, as (start, length).
    pub(crate) fn writes(&self) -> Vec<(usize, usize)> {
        let size = |kind: Kind| if kind == Kind::F32 { 4 } else { 1 };
        let mut areas: Vec<_> = self.loads.iter().map(|l| (l.sram, l.total())).collect();
        areas.extend(self.fetches.iter().map(|f| (f.dest, f.len)));
        match &self.compute {
            Compute::Convert(c) => areas.push((c.dest, c.pixels * c.pitch)),
            Compute::Vector(v) => areas.push((v.dest, v.count * size(v.output_kind))),
            Compute::Transpose(t) => areas.push((t.dest, t.output_bytes())),
            Compute::Copy(copies) => areas.extend(copies.iter().flat_map(|c| c.segments(false))),
            Compute::Sram(a) => {
                let values = if let crate::sram::Op::Sum { width } = a.op { (a.count / width).next_multiple_of(16) } else { a.count };
                areas.push((a.dst, 4 * values));
            }
            Compute::Image(i) => areas.extend(i.pes.iter().map(|p| (p.dest, p.channels * p.window.pixels()))),
            Compute::Dot(d) => areas.extend(d.result_segments()),
            // RGB commands have their own list, with the operands too.
            Compute::None | Compute::Bytes(_) | Compute::Pixels(_) | Compute::Patches(_) => {}
        }
        areas
    }
}

/// Operand and result of each PE of an RGB command, as (start, length) in SRAM.
fn rgb_areas(compute: &Compute) -> Vec<(usize, usize)> {
    match compute {
        Compute::Bytes(spans) => spans.iter().flat_map(|s| [(s.source, s.count), (s.dest, s.count)]).collect(),
        Compute::Pixels(s) => vec![(s.source, RGB * s.count), (s.dest, LANES * s.count)],
        Compute::Patches(pes) => {
            pes.iter().flat_map(|pe| [(pe.source, RGB * pe.window.input_pixels()), (pe.dest, LANES * pe.window.pixels())]).collect()
        }
        _ => Vec::new(),
    }
}

pub(crate) fn decode(index: usize, cmd: &Command, limits: Limits) -> Result<Step> {
    let w = Words { index, cmd, used: std::array::from_fn(|_| Cell::new(false)), limits };
    w.ensure(CHECKSUM_WORD, cmd.checksum_ok(), "bad command checksum")?;
    w.expect(238, 0)?;
    w.expect(239, 0)?;
    w.ensure(2, w.low(2) == index & 0xffff, "command number disagrees with stream position")?;
    if let Some(reason) = dxcc_target::m1a_check::unsupported_row_linear(cmd) {
        return Err(w.error(1, reason));
    }
    let class = w.word(0);
    let mut step = Step {
        index,
        fields: Vec::new(),
        kind: "",
        loads: Vec::new(),
        stores: Vec::new(),
        fetches: Vec::new(),
        prefixes: Vec::new(),
        compute: Compute::None,
    };
    let output_kind;
    match class {
        CLS_STORE_INPUT | CLS_STORE => {
            w.no_banks()?;
            step.kind = if class == CLS_STORE_INPUT { "store-int8" } else { "store-float32" };
            output_kind = if class == CLS_STORE_INPUT { Kind::I8 } else { Kind::F32 };
            for b in [0, PE1] {
                w.ensure(94 + b, w.low(94 + b) == 0, "unexpected compute lanes on store")?;
                w.one_of(125 + b, &[0, 2])?;
            }
        }
        0 if [0, PE1]
            .into_iter()
            .any(|b| [128, 132, 136].into_iter().any(|word| w.raw(word + b) as usize >= SRAM_BASE) || w.raw(134 + b) >> 24 == 0xd0) =>
        {
            w.no_banks()?;
            let mut copies = w.sram_copies(0)?;
            let other = w.sram_copies(PE1)?;
            w.ensure(126, !(copies.is_empty() && other.is_empty()), "SRAM prefetch has no transfer")?;
            for c in &other {
                let apart = copies.iter().all(|a| {
                    c.segments(false).all(|d| a.segments(true).chain(a.segments(false)).all(|s| disjoint(d, s)))
                        && c.segments(true).all(|s| a.segments(false).all(|d| disjoint(s, d)))
                });
                w.ensure(c.word, apart, "SRAM copies in different PEs overlap")?;
            }
            copies.extend(other);
            step.kind = "copy-sram";
            output_kind = Kind::I8;
            step.compute = Compute::Copy(copies);
        }
        CLS_FORMAT => {
            w.expect(13, 0)?;
            output_kind = Kind::I8;
            if w.raw(81) != 0 {
                let (load, span) = w.pixels()?;
                step.loads.push(load);
                step.compute = Compute::Pixels(span);
                step.kind = "format-rgb-pixels";
            } else {
                let (loads, pes) = w.patches()?;
                step.loads = loads;
                step.compute = Compute::Patches(pes);
                step.kind = "format-rgb-patches";
            }
        }
        0 => {
            w.no_banks()?;
            step.kind = "prefetch";
            output_kind = Kind::F32;
            // Vector prefetches load a row into bank 1 or 6. A second
            // operand may come from OUTPUT or the raw gamma table in bank 4.
            let vector = w.raw(134) != 0
                && w.raw(144) == 0
                && w.raw(150) == 0
                && w.raw(215) == 0
                && w.raw(126) == 0
                && w.raw(211) == 0
                && (w.raw(219) == 0
                    || (w.raw(130) == 0 && w.raw(219) >> 16 == 0xc001 && w.raw(223) as usize == SRAM_BASE + 4 * BANK_UNITS as usize))
                && (w.raw(130) == 0 || w.raw(133) as usize == SRAM_BASE + 4 * BANK_UNITS as usize)
                && [1, 6].iter().any(|&b| w.raw(138) as usize == SRAM_BASE + b * BANK_UNITS as usize);
            let output_rows = [0, PE1]
                .into_iter()
                .all(|b| matches!(w.raw(134 + b) >> 16, 0 | 0xc001) && matches!(w.raw(126 + b) >> 16, 0 | 0x301) && w.raw(130 + b) == 0)
                && w.raw(144) == 0
                && w.raw(150) == 0
                && [126, 134, 211, 219].into_iter().any(|word| w.raw(word) != 0);
            for b in [0, PE1] {
                w.one_of(125 + b, &[0, 0x40])?;
                let kind = if vector || output_rows { Kind::F32 } else { Kind::I8 };
                step.loads.extend(w.main_load(134 + b, kind)?);
                step.loads.extend(w.second_load(126 + b, kind)?);
                step.fetches.extend(w.fetch(b, false)?);
            }
            step.prefixes.extend(w.prefix(144)?);
            step.prefixes.extend(w.prefix(150)?);
            if vector {
                step.kind = "prefetch-vector";
                w.ensure(134, step.loads.iter().all(|l| l.count == 1 && l.bytes <= BANK_BYTES), "invalid vector prefetch")?;
            }
            if output_rows {
                step.kind = "prefetch-output";
                w.expect(125, 0)?;
                w.expect(210, 0)?;
                for transfer in &mut step.loads {
                    transfer.kind = None;
                }
            }
            w.ensure(
                130,
                vector || output_rows || !step.fetches.is_empty() || !step.prefixes.is_empty(),
                "unsupported prefetch without weights or scales",
            )?;
        }
        CLS_INPUT_CONVERT | CLS_ELEMENTWISE | CLS_LINEAR | CLS_CONV_INT8 => {
            let op = w.word(13);
            match (class, op) {
                (CLS_ELEMENTWISE, _) if w.raw(83) == 0 && w.raw(113) == 0 => {
                    step.compute = Compute::Sram(w.alu(op)?);
                    step.kind = "sram-alu";
                    output_kind = Kind::F32;
                }
                (CLS_ELEMENTWISE, 0x80) if w.raw(1) == 0x4000_0000 => {
                    let load = w.main_load(134, Kind::F32)?;
                    output_kind = Kind::F32;
                    step.compute = Compute::Vector(w.compact_vector(load.as_ref())?);
                    step.loads.extend(load);
                    step.kind = if w.raw(83) == 0 { "pad-output-float32" } else { "compact-output" };
                }
                (CLS_LINEAR, 0) => {
                    let (transpose, load) = w.transpose()?;
                    output_kind = Kind::F32;
                    step.compute = Compute::Transpose(transpose);
                    step.loads.extend(load);
                    step.kind = "transpose-float32";
                }
                (CLS_CONV_INT8, 0x88) if w.raw(83) == 1 => {
                    output_kind = Kind::F32;
                    step.compute = Compute::Copy(vec![w.copy_transposed()?]);
                    step.kind = "copy-transposed-float32";
                }
                (CLS_CONV_INT8, 0x88 | 0x188) if w.raw(1) == 0x0040_2000 => {
                    output_kind = Kind::I8;
                    let (loads, spans) = w.image_bytes(op)?;
                    step.loads = loads;
                    step.compute = Compute::Bytes(spans);
                    step.kind = "convert-uint8-to-int8";
                }
                (CLS_CONV_INT8, 0) if w.raw(1) == 0x2000_0000 => {
                    output_kind = Kind::I8;
                    let (loads, pes) = w.patches()?;
                    step.loads = loads;
                    step.compute = Compute::Patches(pes);
                    step.kind = "format-rgb-patches";
                }
                (CLS_INPUT_CONVERT, 0x60_0088 | 0x60_0188) => {
                    let a = w.main_load(134, Kind::F32)?.ok_or_else(|| w.error(134, "missing conversion input"))?;
                    step.compute = Compute::Convert(w.convert(op, &a)?);
                    step.loads.push(a);
                    step.kind = "convert-float32-to-int8";
                    output_kind = Kind::I8;
                }
                (CLS_INPUT_CONVERT, 0x60_1088 | 0x60_6088 | 0x60_a088)
                | (CLS_ELEMENTWISE, 0x80 | 0x1080 | 0x6080 | 0xa080)
                | (CLS_LINEAR, 0x80)
                | (CLS_CONV_INT8, 0x88) => {
                    output_kind = if matches!(class, CLS_INPUT_CONVERT | CLS_CONV_INT8) { Kind::I8 } else { Kind::F32 };
                    let in_kind = if matches!(class, CLS_LINEAR | CLS_CONV_INT8) { Kind::I8 } else { Kind::F32 };
                    let a = w.main_load(134, in_kind)?;
                    let b = w.second_load(126, Kind::F32)?;
                    let f = if matches!((class, op), (CLS_ELEMENTWISE, 0xa080) | (CLS_INPUT_CONVERT, 0x60_6088)) {
                        w.fetch(0, true)?
                    } else {
                        None
                    };
                    step.compute = Compute::Vector(w.vector(op, a.as_ref(), b.as_ref(), f.as_ref())?);
                    step.loads.extend(a);
                    step.loads.extend(b);
                    step.fetches.extend(f);
                    step.kind = match (class, op) {
                        (CLS_LINEAR, _) => "dequantize-int8-to-float32",
                        (CLS_CONV_INT8, _) => "requantize-int8",
                        (CLS_INPUT_CONVERT, _) => "quantize-vector",
                        (_, 0x80) => "scale",
                        (_, 0x1080) => "activation-table",
                        (_, 0x6080) => "add",
                        (_, 0xa080) if !step.fetches.is_empty() => "multiply-constant",
                        _ => "multiply",
                    };
                }
                (CLS_CONV_INT8, 0 | 0x188) => {
                    output_kind = Kind::I8;
                    let image = w.image(op)?;
                    step.kind = match image.op {
                        ImageOp::MaxPool => "max-pool",
                        ImageOp::AveragePool(_) => "average-pool",
                        ImageOp::Upsample { .. } => "upsample-nearest-x2",
                    };
                    for (b, pe) in [0, PE1].into_iter().zip(&image.pes) {
                        if let Some(a) = w.main_load(134 + b, Kind::I8)? {
                            w.ensure(
                                138 + b,
                                a.sram == pe.source && a.total() == pe.channels * pe.window.input_pixels(),
                                "transfer differs from the pooling/resize input geometry",
                            )?;
                            step.loads.push(a);
                        }
                    }
                    step.compute = Compute::Image(image);
                }
                (CLS_LINEAR | CLS_CONV_INT8, f) if f & 0x1_0280 == 0x1_0280 => {
                    output_kind = if class == CLS_CONV_INT8 { Kind::I8 } else { Kind::F32 };
                    let dot = w.dot(op, output_kind)?;
                    step.kind = if dot.average.is_some() {
                        "convolution-global-average"
                    } else if dot.pes.iter().any(|pe| pe.window.kernel != 1 || pe.window.out_h != 1 || pe.window.stride != 1) {
                        if class == CLS_CONV_INT8 { "convolution-int8" } else { "convolution-float32" }
                    } else if class == CLS_CONV_INT8 {
                        "linear-int8"
                    } else {
                        "linear-float32"
                    };
                    for b in [0, PE1] {
                        if let Some(pe) = dot.pes.iter().find(|pe| pe.base == b) {
                            if let Some(a) = w.main_load(134 + b, Kind::I8)? {
                                w.ensure(
                                    138 + b,
                                    a.sram == pe.residual.unwrap_or(pe.source),
                                    "load destination disagrees with operand bank",
                                )?;
                                step.loads.push(a);
                            }
                            if pe.residual.is_some()
                                && let Some(s) = w.second_load(126 + b, Kind::I8)?
                            {
                                w.ensure(129 + b, s.sram == pe.source, "load destination disagrees with convolution input bank")?;
                                step.loads.push(s);
                            }
                        }
                        step.fetches.extend(w.fetch(b, false)?);
                    }
                    step.prefixes.extend(w.prefix(144)?);
                    if matches!(op & 0x10f, 0x10e | 0x10f) {
                        step.prefixes.extend(w.prefix(150)?);
                    }
                    step.compute = Compute::Dot(dot);
                }
                _ => return Err(w.error(13, format!("unsupported operation {op:#x} for class {class:#x}"))),
            }
        }
        _ => return Err(w.error(0, format!("unsupported command class {class:#x}"))),
    }
    let mut dma_writes = Vec::new();
    let loads = step.loads.iter().map(|l| (l.word, (l.sram, l.total())));
    let fetches = step.fetches.iter().map(|f| (f.word + 3, (f.dest, f.len)));
    for (word, area) in loads.chain(fetches) {
        w.ensure(word, dma_writes.iter().all(|&other| disjoint(area, other)), "load or fetch destinations overlap")?;
        dma_writes.push(area);
    }
    if class != 0 {
        for b in [0, PE1] {
            step.stores.extend(w.store(139 + b, output_kind)?);
        }
        // Whether the card reads a store's source before the same command overwrites it is not recorded.
        // No recording does that, and no published command that the simulator accepts.
        let written = [step.writes(), rgb_areas(&step.compute)].concat();
        for store in &step.stores {
            let apart = written.iter().all(|&area| disjoint((store.sram, store.total()), area));
            w.ensure(store.word + 4, apart, "the stored result and the SRAM this command writes overlap")?;
        }
        if matches!(class, CLS_STORE | CLS_STORE_INPUT) {
            w.ensure(139, !step.stores.is_empty(), "store has no transfer")?;
        }
    }
    if let [a, b] = step.fetches.as_slice() {
        w.ensure(210, a.bits == b.bits, "different packed widths in one command are unsupported")?;
    }
    for (word, value) in cmd.nonzero() {
        if !w.used[word].get() {
            return Err(w.error(word, format!("unsupported word value {value:#x} for {}", step.kind)));
        }
    }
    step.fields = (0..CHECKSUM_WORD).filter(|&word| w.used[word].get()).collect();
    Ok(step)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The device truncates breakpoints to FP24 before it compares: 0.4 becomes 0.39999390.
    #[test]
    fn table_breakpoints_are_fp24() {
        let mut cmd = Command::default();
        for (i, b) in [-0.4, 0.4].into_iter().chain([100.0; 13]).enumerate() {
            cmd.set_f32(24 + i, b);
        }
        for i in 0..16 {
            cmd.set_f32(55 + i, i as f32);
        }
        let limits = Limits { input: 0, input_kind: Kind::F32, output: 0, weights: 0 };
        let w = Words { index: 0, cmd: &cmd, used: std::array::from_fn(|_| Cell::new(false)), limits };
        let table = Function::Table(w.pwl().unwrap());
        let edge = fp24::truncate(0.4);
        let step = |x: f32, n: i32| f32::from_bits(x.to_bits().wrapping_add_signed(n * 0x100));
        assert!(edge < 0.4);
        assert_eq!([step(edge, -1), edge, step(edge, 1)].map(|x| table.eval(x, 0.0)), [1.0, 2.0, 2.0]);
        assert_eq!([step(-edge, 1), -edge, step(-edge, -1)].map(|x| table.eval(x, 0.0)), [0.0, 1.0, 1.0]);
    }

    /// Elementwise scale, addition and product, and the parts of a table, without denormals.
    #[test]
    fn vector_functions_have_no_denormals() {
        let min = f32::MIN_POSITIVE;
        let same = |x: f32, want: f32| assert_eq!(x.to_bits(), want.to_bits(), "{x:e} instead of {want:e}");
        same(Function::Scale(0.5 * min).eval(1e30, 0.0), 0.0);
        same(Function::Scale(1e30).eval(-0.5 * min, 0.0), -0.0);
        same(Function::Add.eval(1.5 * min, -min), 0.0);
        same(Function::Add.eval(min, -1.5 * min), -0.0);
        same(Function::Mul.eval(1e-20, -1e-20), 0.0);
        same(Function::Mul.eval(0.0, -1.0), -0.0);
        let table = |slope: f32, icpt: f32| {
            let mut t = Pwl::linear(slope);
            t.icpt = [icpt; 16];
            Function::Table(Box::new(t))
        };
        same(table(0.0, 0.5 * min).eval(1.0, 0.0), 0.0);
        same(table(0.5 * min, 0.0).eval(100.0, 0.0), 0.0);
        same(table(min, 0.0).eval(0.5, 0.0), 0.0);
        same(table(min, 0.0).eval(-4.0, 0.0), -4.0 * min);
        // the zero of a denormal input takes the segment of 0, whatever its sign
        let mut t = Pwl::linear(0.0);
        t.icpt = std::array::from_fn(|i| i as f32);
        let t = Function::Table(Box::new(t));
        assert_eq!([0.5 * min, 0.0, -0.0, -0.5 * min].map(|x| t.eval(x, 0.0)), [8.0; 4]);
        assert_eq!(t.eval(-min, 0.0), 7.0);
    }
}
