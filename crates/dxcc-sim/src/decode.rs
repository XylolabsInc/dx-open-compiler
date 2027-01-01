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

pub(crate) mod walk;

const SRAM_BASE: usize = 0x400_0000;
const NONE: usize = 0x3f;
const NO_BANKS: u32 = 0x3f3f_3f3f;
const PE1: usize = 85;
/// Class of the commands that format RGB codes and store nothing.
const CLS_FORMAT: u32 = 0x8;
/// Word 1 of DX-COM's depthwise 3x3 filter with stride 2 and a fused global average (no DX-M1 record).
const DEPTHWISE_AVERAGE: u32 = 0x22c0_2100;
/// Colors of an RGB pixel.
const RGB: usize = 3;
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
    pub(crate) sram_stride: usize,
    pub(crate) count: usize,
    pub(crate) bytes: usize,
    /// An untyped DMA descriptor copies the tag from its source.
    pub(crate) kind: Option<Kind>,
    /// A short PE1 tile can leave one padded row outside the transfer.
    pub(crate) padding: usize,
}

impl Transfer {
    pub(crate) fn total(&self) -> usize {
        self.count * self.bytes
    }

    fn sram_segments(&self) -> impl Iterator<Item = (usize, usize)> {
        segments(self.sram, self.sram_stride, self.count, self.bytes)
    }

    /// SRAM that one block of a load defines. Where the pitch leaves room for whole groups of 64
    /// units, the rest of the last group is unknown. Shorter gaps keep what earlier copies put there.
    pub(crate) fn block_bytes(&self) -> usize {
        let padded = self.bytes.next_multiple_of(LANES * UNIT);
        if self.sram_stride >= padded { padded } else { self.bytes }
    }

    fn load_extent(&self) -> usize {
        (self.count - 1) * self.sram_stride + self.block_bytes() + self.padding
    }

    fn load_segments(&self) -> impl Iterator<Item = (usize, usize)> {
        segments(self.sram, self.sram_stride, self.count, self.block_bytes() + self.padding)
    }

    fn dram_segments(&self) -> impl Iterator<Item = (usize, usize)> {
        segments(self.dram, self.stride, self.count, self.bytes)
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
    pub(crate) float: bool,
}

#[derive(Debug)]
pub(crate) struct Prefix {
    pub(crate) layer: usize,
    pub(crate) mem: usize,
    pub(crate) scale: usize,
    /// `None` leaves the biases in scale memory alone.
    pub(crate) bias: Option<usize>,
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
    /// A table over scaled values: scale, offset, table.
    ScaledTable(f32, f32, Box<Pwl>),
}

impl Function {
    pub(crate) fn eval(&self, a: f32, b: f32) -> f32 {
        match self {
            Self::Affine(s, off) => fp24::affine(a, *s, *off),
            Self::Scale(s) => fp24::mul(a, *s),
            Self::Add => fp24::add(a, b),
            Self::Mul => fp24::mul(a, b),
            Self::Table(table) => look_up(table, a),
            Self::ScaledTable(s, off, table) => look_up(table, fp24::affine(a, *s, *off)),
        }
    }
}

fn look_up(table: &Pwl, a: f32) -> f32 {
    let a = fp24::flush(a);
    let seg = table.breaks.partition_point(|&v| v <= a);
    fp24::affine(a, table.slope[seg], table.icpt[seg])
}

#[derive(Debug)]
pub(crate) struct Convert {
    pub(crate) pixels: usize,
    pub(crate) pitch: usize,
    pub(crate) valid: usize,
    pub(crate) source: usize,
    pub(crate) source_word: usize,
    pub(crate) dest: usize,
    pub(crate) input_kind: Kind,
    pub(crate) output_kind: Kind,
    pub(crate) function: Function,
    pub(crate) constant: Option<(usize, f32)>,
    pub(crate) block_pitch: usize,
    pub(crate) pixel_major: bool,
}

impl Convert {
    pub(crate) fn result_layout(&self) -> (usize, usize, usize) {
        // The tiled quantizer writes only its rows. Other tiles can already occupy the gaps.
        if self.block_pitch != self.pixels {
            (self.pixels * UNIT, self.block_pitch * UNIT, self.pitch / LANES)
        } else {
            let bytes = self.pixels * self.pitch * if self.output_kind == Kind::F32 { 4 } else { 1 };
            (bytes, bytes, 1)
        }
    }
}

#[derive(Debug)]
pub(crate) struct Transpose {
    pub(crate) source: usize,
    pub(crate) dest: usize,
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    pub(crate) groups: usize,
    pub(crate) kind: Kind,
    /// Places of the result units if they do not follow each other.
    pub(crate) placement: Option<walk::Walk>,
    assembled_rows: usize,
}

impl Transpose {
    pub(crate) fn lanes(&self) -> usize {
        if self.kind == Kind::F32 { 16 } else { LANES }
    }

    pub(crate) fn output_bytes(&self) -> usize {
        self.groups * self.rows.div_ceil(self.lanes()) * self.columns * UNIT
    }
}

#[derive(Debug)]
pub(crate) struct VectorRows {
    pub(crate) width: usize,
    pub(crate) input_pitch: usize,
    pub(crate) output_pitch: usize,
    pub(crate) probabilities: bool,
}

#[derive(Debug)]
pub(crate) struct VectorLayout {
    pub(crate) width: usize,
    pub(crate) rows: usize,
    /// Strides between rows and between groups of rows, in values.
    pub(crate) input: [usize; 2],
    pub(crate) output: [usize; 2],
}

#[derive(Debug)]
pub(crate) struct Vector {
    pub(crate) source: usize,
    pub(crate) dest: usize,
    pub(crate) count: usize,
    pub(crate) valid: usize,
    pub(crate) function: Function,
    pub(crate) second: Option<usize>,
    /// Factors of the first and second operand of an addition or product.
    pub(crate) scales: (f32, f32),
    pub(crate) output_kind: Kind,
    pub(crate) rows: Option<VectorLayout>,
    pub(crate) period: Option<usize>,
    pub(crate) offset: f32,
}

impl Vector {
    pub(crate) fn read_count(&self) -> usize {
        self.period.unwrap_or_else(|| self.operand_count())
    }

    pub(crate) fn operand_count(&self) -> usize {
        self.rows.as_ref().map_or(self.valid, |r| {
            let groups = self.valid / (r.width * r.rows);
            (r.rows - 1) * r.input[0] + (groups - 1) * r.input[1] + r.width
        })
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Window {
    pub(crate) input_h: usize,
    pub(crate) input_w: usize,
    pub(crate) out_h: usize,
    pub(crate) out_w: usize,
    pub(crate) kernel: [usize; 2],
    pub(crate) stride: [usize; 2],
    pub(crate) dilation: usize,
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

    pub(crate) fn taps(&self) -> usize {
        self.kernel[0] * self.kernel[1]
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Pe {
    pub(crate) base: usize,
    pub(crate) source: usize,
    pub(crate) weights: usize,
    pub(crate) dest: usize,
    /// Scale memories that hold the scales and the biases.
    pub(crate) scale_mem: usize,
    pub(crate) bias_mem: usize,
    pub(crate) scale_pos: usize,
    pub(crate) channels: usize,
    pub(crate) filter_channels: usize,
    pub(crate) outputs: usize,
    pub(crate) window: Window,
    pub(crate) residual: Option<usize>,
    pub(crate) residual_stride: usize,
    /// Pixels from one block of 64 input channels to the next. Rows that this PE does not read can lie between them.
    pub(crate) in_stride: usize,
    /// Result pitch in units, between INT8 blocks or FP32 pixels.
    pub(crate) out_stride: Option<usize>,
    pub(crate) out_interleaved: bool,
    /// Words of a place in the input or result that only the other tiles of the layer explain.
    pub(crate) loose_input: Option<(usize, &'static str)>,
    pub(crate) loose_result: Option<(usize, &'static str)>,
}

impl Pe {
    pub(crate) fn pixels(&self) -> usize {
        self.window.pixels()
    }

    pub(crate) fn weight_rows(&self) -> usize {
        self.filter_channels * self.window.taps()
    }

    pub(crate) fn input_segments(&self) -> impl Iterator<Item = (usize, usize)> {
        segments(self.source, self.in_stride * LANES, self.channels.div_ceil(LANES), self.window.input_pixels() * LANES)
    }

    pub(crate) fn residual_segments(&self) -> impl Iterator<Item = (usize, usize)> {
        self.residual.into_iter().flat_map(|at| segments(at, self.residual_stride * LANES, self.outputs / LANES, self.pixels() * LANES))
    }

    pub(crate) fn result_layout(&self, kind: Kind, average: bool) -> (usize, usize, usize) {
        // Driving MAC tiles write separate channel slices of an assembled row or block.
        // The intervening units can belong to another tile in the recorded stream.
        let pixels = if average { 1 } else { self.pixels() };
        match (kind, self.out_stride) {
            (Kind::I8, Some(stride)) => (pixels * LANES, stride * UNIT, self.outputs / LANES),
            (Kind::F32, Some(stride)) => (self.outputs * 4, stride * UNIT, pixels),
            _ => {
                let bytes = pixels * self.outputs * if kind == Kind::F32 { 4 } else { 1 };
                (bytes, bytes, 1)
            }
        }
    }

    fn result_segments(&self, kind: Kind, average: bool) -> impl Iterator<Item = (usize, usize)> {
        let (bytes, pitch, count) = self.result_layout(kind, average);
        segments(self.dest, pitch, count, bytes)
    }
}

#[derive(Debug)]
pub(crate) struct ImagePe {
    pub(crate) source: usize,
    pub(crate) dest: usize,
    pub(crate) channels: usize,
    pub(crate) window: Window,
}

impl ImagePe {
    pub(crate) fn patch_channels(&self) -> usize {
        self.channels * self.window.taps()
    }

    pub(crate) fn patch_bytes(&self) -> usize {
        self.patch_channels().next_multiple_of(LANES) * self.window.pixels()
    }
}

#[derive(Debug)]
pub(crate) enum ImageOp {
    MaxPool,
    AveragePool(u32),
    GlobalAverage(u32),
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
    pub(crate) affine: Option<(f32, f32)>,
    pub(crate) tensor_weights: bool,
    pub(crate) biased: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DotOperand {
    Image,
    Residual,
    Matrix,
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
    CompactPair {
        vectors: [Vector; 2],
        padding: usize,
    },
    Transpose(Transpose),
    Sram(Vec<crate::sram::Alu>),
    Dot(Dot),
    Image(Image),
    /// UINT8 bytes to INT8 codes, `byte - 128`.
    Bytes(Vec<Span>),
    /// Packed RGB codes to one pixel per 64 lanes.
    Pixels(Span),
    /// SRAM that a dequantization with scale 0 prepares for later writes: (start, length).
    Blank(usize, usize),
    /// RGB rows to patches in blocks of 64 lanes.
    Patches(Vec<ImagePe>),
    Copy(Vec<SramCopy>),
    Walk(walk::Walked),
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

/// The part of the INPUT region that one tensor takes, in bytes.
#[derive(Clone, Debug)]
pub(crate) struct InputRange {
    pub(crate) at: usize,
    pub(crate) len: usize,
    pub(crate) kind: Kind,
}

#[derive(Clone, Debug)]
pub(crate) struct Limits {
    pub(crate) input: usize,
    pub(crate) inputs: Vec<InputRange>,
    pub(crate) padded_rgb_width: Option<usize>,
    pub(crate) output: usize,
    pub(crate) weights: usize,
}

impl Limits {
    #[cfg(test)]
    pub(crate) fn of_one(kind: Kind, input: usize, padded_rgb_width: Option<usize>, output: usize, weights: usize) -> Self {
        Self { input, inputs: vec![InputRange { at: 0, len: input, kind }], padded_rgb_width, output, weights }
    }

    /// The common kind of the input tensors that a range touches. A range outside all of them, which the
    /// extent check refuses, gets the common kind of all inputs.
    fn input_kind(&self, at: usize, len: usize) -> Option<Kind> {
        let common = |mut kinds: Box<dyn Iterator<Item = Kind> + '_>| {
            let first = kinds.next()?;
            Some(kinds.all(|kind| kind == first).then_some(first))
        };
        let touched = self.inputs.iter().filter(|r| !disjoint((at, len), (r.at, r.len))).map(|r| r.kind);
        common(Box::new(touched)).or_else(|| common(Box::new(self.inputs.iter().map(|r| r.kind))))?
    }
}

struct Words<'a> {
    index: usize,
    cmd: &'a Command,
    next: Option<&'a Command>,
    used: [Cell<bool>; WORDS],
    limits: &'a Limits,
}

impl<'a> Words<'a> {
    fn new(index: usize, cmd: &'a Command, next: Option<&'a Command>, limits: &'a Limits) -> Self {
        Self { index, cmd, next, used: std::array::from_fn(|_| Cell::new(false)), limits }
    }

    fn header(&self) -> Result<()> {
        self.ensure(CHECKSUM_WORD, self.cmd.checksum_ok(), "bad command checksum")?;
        self.expect(238, 0)?;
        self.expect(239, 0)?;
        self.ensure(2, self.low(2) == self.index & 0xffff, "command number disagrees with stream position")
    }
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

    fn units(&self, word: usize) -> Result<usize> {
        self.u(word).checked_mul(UNIT).ok_or_else(|| self.error(word, "64-byte unit offset overflows"))
    }

    fn sram(&self, word: usize, len: usize) -> Result<usize> {
        let address = self.u(word);
        let offset = address
            .checked_sub(SRAM_BASE)
            .and_then(|units| units.checked_mul(UNIT))
            .ok_or_else(|| self.error(word, "expected a 64-byte SRAM unit address"))?;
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
            (0x4001, Kind::F32 | Kind::U8) if self.loads_input(word, 1) == Some(kind) => (Region::Input, 1),
            (cls @ 0x4001..=0x4fff, Kind::I8) if self.loads_input(word, cls & 0xfff) == Some(kind) => (Region::Input, cls & 0xfff),
            (0xc001, Kind::F32) => (Region::Output, 1),
            (cls @ 0xc001..=0xcfff, Kind::I8) => (Region::Output, cls & 0xfff),
            (cls, _) => return Err(self.error(word, format!("unsupported main load descriptor {cls:#x}"))),
        };
        let units = self.low(word);
        self.expect(word + 3, units)?;
        self.transfer(word, region, count, units, (word + 4, units), kind).map(Some)
    }

    /// The kind of the input tensor that `count` segments of a load read.
    fn loads_input(&self, word: usize, count: usize) -> Option<Kind> {
        let [units, stride, at] = [self.low(word), self.u(word + 1), self.u(word + 2)];
        let len = (count - 1).checked_mul(stride)?.checked_add(units)?;
        self.limits.input_kind(at.checked_mul(UNIT)?, len.checked_mul(UNIT)?)
    }

    fn padded_int8_prefetch(&self) -> Result<Transfer> {
        self.expect(125, 0)?;
        let units = self.low(134);
        self.ensure(134, units != 0, "empty DMA transfer")?;
        let pitch = self.u(137);
        self.expect(135, units)?;
        self.ensure(137, pitch > units, "SRAM blocks of a padded load overlap")?;
        let load = self.transfer(134, Region::Output, self.high(134) & 0xfff, units, (138, pitch), Kind::I8)?;
        self.extent(138, load.sram, load.load_extent(), SRAM_BYTES, "padded SRAM load")?;
        Ok(load)
    }

    fn second_load(&self, word: usize, kind: Kind) -> Result<Option<Transfer>> {
        if self.raw(word) == 0 {
            return Ok(None);
        }
        let cls = self.high(word);
        let region = match cls {
            0x101 if self.loads_input(word, 1) == Some(kind) => Region::Input,
            0x301..=0x3ff => Region::Output,
            _ => return Err(self.error(word, "unsupported second operand load descriptor")),
        };
        let units = self.low(word);
        self.transfer(word, region, cls & 0xff, units, (word + 3, units), kind).map(Some)
    }

    fn store(&self, word: usize, kind: Kind) -> Result<Option<Transfer>> {
        if self.raw(word) == 0 {
            return Ok(None);
        }
        let cls = self.high(word);
        self.ensure(word, (0x4001..=0x7fff).contains(&cls), "unsupported store descriptor")?;
        let count = cls & 0x3fff;
        let units = self.low(word);
        let pitch = self.u(word + 3);
        if count == 1 {
            self.ensure(word + 3, pitch == units, "single-segment SRAM store pitch differs from its length")?;
        } else {
            self.ensure(word + 3, pitch >= units, "SRAM store segments overlap")?;
        }
        self.transfer(word, Region::Output, count, units, (word + 4, pitch), kind).map(Some)
    }

    fn transfer(&self, word: usize, region: Region, count: usize, units: usize, sram: (usize, usize), kind: Kind) -> Result<Transfer> {
        self.ensure(word, count != 0 && units != 0, "empty DMA transfer")?;
        let stride = self.units(word + 1)?;
        let dram = self.units(word + 2)?;
        let bytes = units * UNIT;
        self.ensure(word + 1, stride >= bytes, "DMA segments overlap")?;
        let (limit, name) = match region {
            Region::Input => (self.limits.input, "INPUT"),
            Region::Output => (self.limits.output, "OUTPUT"),
        };
        let span = |word, pitch: usize| {
            (count - 1)
                .checked_mul(pitch)
                .and_then(|extent| extent.checked_add(bytes))
                .ok_or_else(|| self.error(word, "DMA transfer extent overflows"))
        };
        self.extent(word + 2, dram, span(word + 1, stride)?, limit, name)?;
        let sram_stride = sram.1.checked_mul(UNIT).ok_or_else(|| self.error(sram.0, "DMA SRAM pitch overflows"))?;
        let sram = self.sram(sram.0, span(sram.0, sram_stride)?)?;
        Ok(Transfer { word, region, dram, stride, sram, sram_stride, count, bytes, kind: Some(kind), padding: 0 })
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
        let source = self.units(word + 2)?;
        self.extent(word + 2, source, len, self.limits.weights, "WEIGHT")?;
        let dest = self.sram(word + 3, len)?;
        Ok(Some(Fetch { command: self.index, word, source, dest, len, bits, partial, float: is_constant }))
    }

    fn prefix(&self, word: usize) -> Result<Option<Prefix>> {
        if self.raw(word) == 0 {
            return Ok(None);
        }
        let scales_only = word == 150 && self.raw(0) == CLS_CONV_INT8 && self.raw(13) & 0x10f == 0xc;
        let biased = (self.raw(13) & 0x1_0000 != 0 || self.raw(0) == 0) && !scales_only;
        let units = if biased { self.low(word) & 0x3fff } else { (self.high(word) & 0x1fff) * 2 };
        let bias = if biased { 0x4000 | ((units & 1) << 15) | units } else { 0 };
        self.expect(word, (0x2000 | (units / 2)) << 16 | bias)?;
        let descriptors = self.u(word + 1);
        let count = match descriptors >> 24 {
            0x11 if biased => 1,
            0x10 if !biased => 1,
            0x22 if biased && word == 144 => 2,
            _ => return Err(self.error(word + 1, "unsupported scale/bias load segment count")),
        };
        let stride = descriptors >> 12 & 0xfff;
        self.ensure(
            word + 1,
            descriptors & 0xfff == if biased { stride } else { 0 } && stride >= units,
            "unsupported scale/bias load stride",
        )?;
        self.ensure(word, units > 0 && count * units * 16 <= PREFIX_CHANNELS, "scale/bias load exceeds scale memory")?;
        let mem = usize::from(word == 150);
        let base = SCALE_BASES[mem] as usize;
        let limit = "dxcc-sim only runs scale loads to the start of a scale memory (a limit of the simulator)";
        self.ensure(word + 3, self.u(word + 3) == base, limit)?;
        self.expect(word + 5, if biased { base + BIAS_OFFSET as usize } else { 0 })?;
        self.ensure(word + 4, biased || self.raw(word + 4) == 0, "bias address without a bias load")?;
        let (scale, bias) = (self.units(word + 2)?, self.units(word + 4)?);
        let size = ((count - 1) * stride + units) * UNIT;
        self.extent(word + 2, scale, size, self.limits.weights, "scale source")?;
        self.extent(word + 4, bias, size, self.limits.weights, "bias source")?;
        Ok(Some(Prefix { layer: self.high(2), mem, scale, bias: biased.then_some(bias), count, len: units * UNIT, stride: stride * UNIT }))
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

    fn convert(&self, flags: u32, load: Option<&Transfer>, constant: Option<&Fetch>) -> Result<Convert> {
        let dequant = self.raw(0) == CLS_LINEAR;
        let requant = self.raw(0) == CLS_CONV_INT8;
        let nchw_scalar = flags == 0x60_0188;
        let pixel_major = nchw_scalar && self.raw(113) == 1;
        let (input_kind, output_kind) = if dequant {
            self.expect(1, 0x2080_2000)?;
            (Kind::I8, Kind::F32)
        } else if requant {
            self.expect(1, 0x2040_2000)?;
            self.clamp()?;
            (Kind::I8, Kind::I8)
        } else {
            self.clamp()?;
            self.one_of(1, if flags == 0x60_1088 { &[0x4040_2000] } else { &[0x4040_2000, 0x4000_0000] })?;
            (Kind::F32, Kind::I8)
        };
        self.one_of(
            125,
            if constant.is_some() {
                &[0x41, 0x45]
            } else if nchw_scalar {
                &[1]
            } else {
                &[1, 5]
            },
        )?;
        let function = if flags == 0x60_1088 {
            self.expect(17, 1.0f32.to_bits() as usize)?;
            Function::Table(self.pwl()?)
        } else if constant.is_some() {
            self.ensure(17, self.binary_scales(flags)? == (1., 1.), "constant addition takes unit operand factors")?;
            Function::Add
        } else {
            let scale = self.finite(17)?;
            let offset = self.finite(18)?;
            if nchw_scalar {
                self.expect(16, offset.to_bits() as usize)?;
                self.expect(21, scale.to_bits() as usize)?;
            }
            let (scale, offset) = (fp24::truncate(scale), fp24::truncate(offset));
            if flags == 0x1088 { Function::ScaledTable(scale, offset, self.pwl()?) } else { Function::Affine(scale, offset) }
        };
        let pixels = self.u(96);
        let pitch = self.low(94);
        let valid = self.high(97);
        self.ensure(96, pixels > 0 && pixels <= 0xffff, "invalid pixel count")?;
        self.ensure(94, pitch > 0 && pitch.is_multiple_of(LANES), "expected 64-aligned conversion pitch")?;
        let rows = if pixel_major { 1 } else { pixels };
        let cols = if pixel_major { pixels } else { 1 };
        self.ensure(97, valid > 0 && valid <= pitch && self.low(97) == rows, "unsupported conversion input shape")?;
        self.ensure(94, self.high(94) == if nchw_scalar { LANES } else { pitch }, "unsupported conversion output shape")?;
        self.expect(95, rows << 16 | cols)?;
        self.expect(98, cols << 16)?;
        self.expect(101, 0x21)?;
        self.expect(118, if dequant { 0x1e04 } else { 0x1e00 })?;
        self.expect(119, (1 << 30) / cols + 1)?;
        let size = pixels * pitch;
        let units = size / UNIT;
        // The result can keep the order of FP32 values: pixel after pixel, each with all its channels.
        let plain = input_kind == Kind::F32 && !nchw_scalar && constant.is_none() && self.raw(113) == 1;
        let mut block_pitch = pixels;
        let mut out_offset = 0;
        if input_kind == Kind::I8 {
            self.idle_pe1()?;
            self.expect(92, 0x8001_0004)?;
            self.expect(102, 0x41_0000)?;
            self.expect(83, pixels * LANES)?;
            self.expect(85, units << 16)?;
            if dequant {
                self.expect(113, 0x4000_0004)?;
                self.expect(114, pitch / 16)?;
                self.expect(115, pixels * 4)?;
                self.expect(116, 0x4_0000 | (4 * units))?;
            } else if self.raw(113) == 0x4000_0001 {
                self.expect(114, pitch / LANES)?;
                self.expect(115, pixels)?;
                self.expect(116, 0x1_0000 | units)?;
                self.ensure(94, pitch == LANES, "pixel-major requantization expects one channel block")?;
                self.expect(113, 0x4000_0001)?;
            } else {
                self.expect(113, 0x2000_0000)?;
                self.expect(116, units)?;
            }
        } else if nchw_scalar {
            self.common_vector_pe(units)?;
            self.expect(83, if pixel_major { pixels * LANES } else { LANES })?;
            self.expect(85, (4 * units) << 16)?;
            if pixel_major {
                self.expect(113, 1)?;
                self.expect(116, units)?;
            } else {
                self.expect(113, 0x4000_0001)?;
                self.expect(114, 1)?;
                self.expect(115, units)?;
                self.expect(116, 0x1_0000 | units)?;
            }
        } else {
            self.common_vector_pe(units)?;
            let height = self.u(83) == pixels * 64 + usize::from(!plain) || !plain && pixels == 2 && self.u(83) == 0x81;
            self.ensure(83, height, "unsupported conversion PE dimensions")?;
            self.expect(85, ((4 * units) << 16) | if plain { 0 } else { 4 })?;
            if plain {
                self.expect(1, if pitch == LANES { 0x4000_0000 } else { 0x4040_2000 })?;
                self.expect(113, 1)?;
                out_offset = self.units(104)? / UNIT;
            } else {
                self.expect(86, ((pitch / 16) << 16) | pixels)?;
                self.expect(87, 0x4_0000 | usize::from(constant.is_some()))?;
                if constant.is_some() {
                    self.expect(88, 0x4_0000 | (pitch / 16))?;
                    self.expect(89, pixels << 16 | 4)?;
                }
                if flags == 0x60_0088 && self.raw(1) == 0x4040_2000 && self.raw(113) != 0x2000_0000 {
                    self.expect(113, 0x2000_0000 | pixels)?;
                    block_pitch = self.u(114);
                    self.ensure(114, (pixels + 1..=SRAM_BYTES / UNIT).contains(&block_pitch), "invalid conversion block pitch")?;
                    out_offset = self.u(104);
                    self.ensure(104, out_offset % block_pitch <= block_pitch - pixels, "conversion offset crosses a block")?;
                } else {
                    self.expect(113, 0x2000_0000)?;
                }
            }
            self.expect(116, units)?;
        }
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && (extra != NONE) == constant.is_some(), "unsupported conversion banks")?;
        if constant.is_some() {
            let legacy = self.raw(1) == 0x4000_0000 && pixels == 1;
            self.expect(1, if legacy { 0x4000_0000 } else { 0x4040_2000 })?;
            self.expect(125, if legacy { 0x41 } else { 0x45 })?;
        }
        if flags == 0x60_1088 && pixels == 1 {
            self.expect(97, pitch << 16 | 1)?;
            if load.is_some() {
                self.expect(125, 1)?;
            }
        }
        let in_size = if input_kind == Kind::F32 { 4 } else { 1 };
        let source = self.bank(120, input, in_size * size)?;
        let constant = if let Some(fetch) = constant {
            self.ensure(131, fetch.len == 4 * size, "FP32 constant differs from the quantizer shape")?;
            self.ensure(
                133,
                fetch.dest == self.bank(120, extra, 4 * size)? && disjoint((source, 4 * size), (fetch.dest, fetch.len)),
                "invalid quantizer constant bank",
            )?;
            Some((fetch.dest, self.finite(19)?))
        } else {
            None
        };
        if let Some(load) = load {
            self.ensure(
                134,
                load.total() == in_size * size && (input_kind == Kind::I8 || load.count == 1),
                "transfer size differs from conversion shape",
            )?;
            self.ensure(138, load.sram == source, "conversion loads into the wrong bank")?;
        } else {
            self.ensure(134, !nchw_scalar, "missing conversion input")?;
        }
        let mut conversion = Convert {
            pixels,
            pitch,
            valid,
            source,
            source_word: load.map_or(120, |t| t.word + 4),
            dest: 0,
            input_kind,
            output_kind,
            function,
            constant,
            block_pitch,
            pixel_major: pixel_major || plain,
        };
        let (bytes, stride, blocks) = conversion.result_layout();
        let extent = (blocks - 1) * stride + bytes;
        let dest = self.bank(120, output, extent)? + out_offset * UNIT;
        self.extent(104, dest, extent, SRAM_BYTES, "SRAM conversion result")?;
        let results = || segments(dest, stride, blocks, bytes);
        self.ensure(120, results().all(|r| disjoint((source, in_size * size), r)), "conversion operands overlap")?;
        if let Some((at, _)) = constant {
            self.ensure(120, results().all(|r| disjoint((at, 4 * size), r)), "conversion result overlaps its constant")?;
        }
        conversion.dest = dest;
        Ok(conversion)
    }

    fn vector(&self, op: u32, load: Option<&Transfer>, second: Option<&Transfer>, constant: Option<&Fetch>) -> Result<Vector> {
        let is_quant = self.raw(0) == CLS_INPUT_CONVERT;
        let pitched = !is_quant && matches!(op, 0x6080 | 0xa080) && self.raw(1) == 0x4000_0000;
        let constant_add = op == 0x6080 && !pitched && constant.is_some();
        if pitched {
            self.ensure(126, second.is_none(), "pitched operation forbids a second operand load")?;
            self.ensure(130, constant.is_some(), "pitched operation requires a constant fetch")?;
            for word in [139, 224] {
                self.ensure(word, self.raw(word) == 0, "pitched operation keeps its result in SRAM")?;
            }
        }
        let [first_bank, weight, out_bank, extra] = self.banks(120)?;
        let out_kind = if is_quant { Kind::I8 } else { Kind::F32 };
        let mut scales = (1.0, 1.0);
        let mut input_extent = 0;
        let mut output_extent = 0;
        let mut period = None;
        let mut layout = None;
        // A table may preload the multiplier of the next command into a bank it does not use.
        let preload = op == 0x1080 && second.is_some();
        let offset;
        let (count, function) = if is_quant {
            self.expect(1, 0x4040_2000)?;
            self.clamp()?;
            self.expect(125, 1)?;
            self.expect(83, 0x41)?;
            let count = self.low(94);
            self.shape_vector(count)?;
            let u = count / 16;
            self.expect(85, u << 16 | 4)?;
            self.expect(86, u << 16 | 1)?;
            self.expect(113, 0x2000_0000)?;
            self.expect(116, count / 64)?;
            self.expect(118, 0x1e00)?;
            self.common_vector_pe(count / 64)?;
            scales = self.binary_scales(op)?;
            self.expect(87, 0x4_0001)?;
            self.expect(88, 0x4_0000 | u)?;
            self.expect(89, 0x1_0004)?;
            offset = self.finite(19)?;
            (count, if op == 0x60_6088 { Function::Add } else { Function::Mul })
        } else {
            self.expect(1, if pitched { 0x4000_0000 } else { 0x4040_2000 })?;
            self.expect(83, 1)?;
            self.expect(118, 4)?;
            if pitched {
                self.expect(125, 0x45)?;
            } else {
                self.one_of(
                    125,
                    if constant.is_some() {
                        if load.is_none() { &[0x41, 0x45] } else { &[0x41] }
                    } else if matches!(op, 0x6080 | 0xa080) && (load.is_none() || second.is_none()) || op == 0x80 && load.is_none() {
                        &[1, 5]
                    } else {
                        &[1]
                    },
                )?;
            }
            let u = self.u(116);
            self.ensure(
                116,
                u > 0 && u <= if constant_add { SRAM_BYTES / UNIT } else { BANK_UNITS as usize },
                "unsupported elementwise length",
            )?;
            self.common_vector_pe(u)?;
            offset = 0.0;
            let (width, rows) = (self.low(85), self.low(86));
            self.ensure(85, width > 0 && width * rows == u, "invalid elementwise row shape")?;
            if constant_add && self.raw(139) != 0 {
                self.expect(94, (16 * width) << 16)?;
            } else {
                self.expect(94, 0x40_0000)?;
            }
            if pitched {
                let row = self.high(86);
                self.ensure(
                    86,
                    (width..=BANK_UNITS as usize).contains(&row),
                    "operand row pitch is smaller than the result or exceeds a bank",
                )?;
                self.ensure(86, op != 0xa080 || rows == 1, "pitched constant product expects one row")?;
                let output_pitch = if op == 0xa080 { row } else { width };
                input_extent = row * rows * UNIT;
                output_extent = output_pitch * rows * UNIT;
                layout = Some(VectorLayout { width: width * 16, rows, input: [row * 16, 0], output: [output_pitch * 16, 0] });
            }
            let row = if pitched { self.high(86) } else { width };
            self.expect(85, u << 16 | width)?;
            self.expect(86, row << 16 | rows)?;
            self.expect(113, 0x2000_0000 | width)?;
            self.expect(114, if pitched && op == 0xa080 { row } else { width })?;
            self.expect(115, rows)?;
            if matches!(op, 0x6080 | 0xa080) {
                if constant_add {
                    self.expect(17, 1.0f32.to_bits() as usize)?;
                    self.expect(21, 1.0f32.to_bits() as usize)?;
                } else {
                    scales = self.binary_scales(op)?;
                }
                self.expect(87, 1)?;
                let repeat = rows > 1 && constant.is_none() && self.low(88) == 0;
                self.expect(88, width << 16 | if repeat { 0 } else { row })?;
                period = repeat.then_some(width * 16);
                self.expect(89, rows << 16)?;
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
            (u * 16, fnc)
        };

        let binary = matches!(function, Function::Add | Function::Mul);
        let input_bytes = 4 * period.unwrap_or(count);
        let input_extent = if pitched { input_extent } else { input_bytes };
        let output_bytes = if pitched { output_extent } else { count * if out_kind == Kind::I8 { 1 } else { 4 } };
        self.ensure(120, first_bank < SRAM_BANKS && weight == NONE, "unsupported vector operand banks")?;
        let source = self.bank(120, if binary && constant.is_none() { extra } else { first_bank }, input_extent)?;
        if let Some(load) = load {
            self.ensure(134, load.count == 1 && load.total() == input_extent, "operand load disagrees with the vector shape")?;
            self.ensure(134, !constant_add || matches!(load.region, Region::Output), "constant add loads its tensor from OUTPUT")?;
            self.ensure(138, load.sram == source, "first operand loads into the wrong bank")?;
        } else {
            self.ensure(134, matches!(op, 0x80 | 0x6080) || op == 0xa080 && constant.is_none(), "missing vector input")?;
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
                    b.count == 1 && b.total() == count * 4 && b.sram == self.bank(120, first_bank, count * 4)?,
                    "unsupported second-operand layout",
                )?;
                Some(b.sram)
            }
            (true, None, None) if !is_quant => Some(self.bank(120, first_bank, count * 4)?),
            (true, None, Some(f)) if pitched => {
                self.ensure(131, f.len == input_extent, "FP32 constant length differs from the operand pitch")?;
                self.ensure(133, f.dest == self.bank(120, extra, input_extent)?, "FP32 constant loads into the wrong bank")?;
                Some(f.dest)
            }
            (true, None, Some(f)) if op == 0xa080 || constant_add => {
                self.ensure(
                    131,
                    f.len == input_bytes && f.dest == self.bank(120, extra, input_bytes)?,
                    "unsupported FP32 constant layout",
                )?;
                Some(f.dest)
            }
            _ => return Err(self.error(126, "missing or unexpected second operand")),
        };
        let dest = self.bank(120, out_bank, output_bytes)?;
        self.ensure(120, disjoint((source, input_extent), (dest, output_bytes)), "vector result overlaps its first operand")?;
        if let Some(rhs) = operand {
            let rhs_bytes = if pitched { input_extent } else { count * 4 };
            self.ensure(120, disjoint((rhs, rhs_bytes), (dest, output_bytes)), "vector result overlaps its second operand")?;
            // A load or fetch writes its operand before evaluation. The other operand must survive it.
            if load.is_some() || second.is_some() || constant.is_some() {
                self.ensure(120, disjoint((source, input_extent), (rhs, rhs_bytes)), "vector operands overlap a load or fetch")?;
            }
        }
        Ok(Vector {
            source,
            dest,
            count: if pitched { output_bytes / 4 } else { count },
            valid: count,
            function,
            second: operand,
            scales,
            output_kind: out_kind,
            rows: layout,
            period,
            offset,
        })
    }

    /// Units of a copy that keeps their order. Its source is one row, or rows without gaps, and the
    /// layout of the result, if there is one, puts unit after unit.
    fn plain_units(&self) -> Option<usize> {
        let (units, row) = (self.high(85), self.low(85));
        let (pitch, rows) = (self.high(86), self.low(86));
        let step = self.high(87);
        let source = self.raw(83) == 1
            && units > 0
            && row * rows == units
            && (rows == 1 && pitch >= row || pitch == row)
            && self.low(87) == 0
            && [row, pitch, units].contains(&step);
        let (a, b, n) = (self.u(114), self.u(115), self.high(116));
        let result = match self.raw(113) {
            0 => a == 0 && b == 0 && n == 0,
            // one column of `units` rows, whose pitch `n` can leave room for more of them, or one row
            0x4000_0001 => a == 1 && b == units && (n == 1 || n >= units) || (a, b, n) == (units, 1, 1) || units == 1 && b == 1 && a == n,
            _ => false,
        };
        (source && result && self.low(116) == units).then_some(units)
    }

    /// The operands of such a copy, which can start inside their banks.
    fn plain_copy(&self, units: usize) -> Result<(usize, usize)> {
        for word in [83, 85, 86, 87, 113, 114, 115, 116] {
            self.word(word);
        }
        let (from, to) = (self.units(84)?, self.units(104)?);
        self.one_of(103, &[0, self.raw(84)])?;
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && extra == NONE, "unexpected copy bank")?;
        let bytes = units * UNIT;
        let (source, dest) = (self.bank(120, input, bytes)? + from, self.bank(120, output, bytes)? + to);
        self.extent(84, source, bytes, SRAM_BYTES, "SRAM input")?;
        self.extent(104, dest, bytes, SRAM_BYTES, "SRAM result")?;
        self.ensure(120, disjoint((source, bytes), (dest, bytes)), "copy operands overlap")?;
        Ok((source, dest))
    }

    /// Copy columns of 64-byte units out of rows of `pitch` units. Pixels of `width` units each, in
    /// row order, become `width` blocks with their pixels in column order.
    fn gather_columns(&self) -> Result<Vec<SramCopy>> {
        let (units, width) = (self.high(85), self.low(85));
        let (pitch, rows) = (self.high(86), self.low(86));
        self.ensure(85, width > 1 && rows > 0 && pitch * rows == units, "invalid copy length")?;
        self.ensure(86, pitch.is_multiple_of(width), "copied columns do not fill the source row")?;
        self.expect(83, 1)?;
        self.expect(85, units << 16 | width)?;
        self.expect(86, pitch << 16 | rows)?;
        self.expect(87, width << 16)?;
        self.expect(113, 0x4000_0001)?;
        self.expect(114, units / width)?;
        self.expect(115, width)?;
        self.expect(116, 0x1_0000 | units)?;
        self.expect(125, 1)?;
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && extra == NONE, "unexpected copy bank")?;
        let bytes = units * UNIT;
        let (source, dest) = (self.bank(120, input, bytes)?, self.bank(120, output, bytes)?);
        self.ensure(120, disjoint((source, bytes), (dest, bytes)), "copy operands overlap")?;
        let copy = |column: usize| SramCopy {
            word: 120,
            source: source + column * UNIT,
            source_stride: pitch * UNIT,
            dest: dest + (column % width * (units / width) + column / width * rows) * UNIT,
            dest_stride: UNIT,
            blocks: rows,
            bytes: UNIT,
            kind: Some(Kind::I8),
        };
        Ok((0..pitch).map(copy).collect())
    }

    fn compact_vector(&self, b: usize, paired: bool, load: Option<&Transfer>) -> Result<Vector> {
        if let Some(units) = self.plain_units().filter(|_| !paired && self.raw(113) == 0x4000_0001) {
            self.expect(1, 0x4000_0000)?;
            self.expect(17, 1.0f32.to_bits() as usize)?;
            self.expect(118, 4)?;
            self.expect(94, 0x40_0000)?;
            self.expect(125, 5)?;
            self.common_vector_pe(units)?;
            let (source, dest) = self.plain_copy(units)?;
            if let Some(load) = load {
                // the load can bring the whole row, with units that the copy leaves out
                let row = self.high(86) * self.low(86);
                self.ensure(134, load.count == 1 && [units, row].contains(&(load.total() / UNIT)), "load differs from the copy size")?;
                self.ensure(138, load.sram == source, "copy input loads into the wrong bank")?;
            }
            let count = units * 16;
            return Ok(Vector {
                source,
                dest,
                count,
                valid: count,
                function: Function::Scale(1.0),
                second: None,
                scales: (1.0, 1.0),
                output_kind: Kind::F32,
                rows: None,
                period: None,
                offset: 0.0,
            });
        }
        self.expect(1, 0x4000_0000)?;
        self.expect(17, 1.0f32.to_bits() as usize)?;
        let packed = self.raw(83 + b) == 0;
        let strided = !packed && self.raw(113 + b) >> 28 == 4;
        let interleaved = !packed && self.raw(113 + b) >> 28 == 2;
        self.expect(83 + b, usize::from(!packed))?;
        self.expect(118 + b, 4)?;
        let units = if strided { self.low(116 + b) } else { self.u(116 + b) };
        self.ensure(116 + b, (1..=BANK_UNITS as usize).contains(&units), "invalid FP32 vector length")?;
        if paired {
            self.expect(83 + b, 1)?;
            self.expect(113 + b, 0)?;
            self.expect(92 + b, 0x8001_0004)?;
            self.expect(102 + b, 0x41_0000)?;
            self.expect(125 + b, 1)?;
            self.ensure(
                134 + b,
                load.map_or(self.raw(120 + b) & 255 == if b == 0 { 12 } else { 14 }, |t| matches!(t.region, Region::Output)),
                "paired compaction needs an OUTPUT load or resident scores",
            )?;
            let store_channels = if self.raw(139 + b) == 0 { LANES } else { 16 * self.high(86 + b) };
            self.expect(94 + b, store_channels << 16)?;
        } else {
            self.expect(94, 0x40_0000)?;
            self.common_vector_pe(units)?;
        }
        let (width, input_strides, output_strides, rows, output_units) = if packed {
            self.expect(85, units << 16)?;
            let width = self.low(113);
            self.ensure(113, width > 0 && units.is_multiple_of(width), "invalid row width for FP32 expansion")?;
            self.expect(113, 0x2000_0000 | width)?;
            let rows = units / width;
            self.one_of(125, if rows == 1 { &[1, 5] } else { &[5] })?;
            let padded = width.next_multiple_of(4);
            self.expect(114, padded)?;
            (width, [width, 0], [padded, 0], rows, padded * rows)
        } else {
            self.one_of(125 + b, &[1, 5])?;
            let pitch = self.high(86 + b);
            let rows = self.low(86 + b);
            self.ensure(86 + b, rows > 0, "empty compact copy")?;
            self.ensure(86 + b, (4..=BANK_UNITS as usize).contains(&pitch), "invalid source pitch for FP32 compaction")?;
            let used = self.low(85 + b);
            self.ensure(85 + b, (1..=pitch).contains(&used) && units.is_multiple_of(used * rows), "invalid compact copy extent")?;
            let groups = units / (used * rows);
            self.ensure(86 + b, used * groups <= pitch, "FP32 copy groups exceed the input pitch")?;
            self.expect(85 + b, units << 16 | used)?;
            if paired {
                self.ensure(85 + b, groups == 1 && pitch == used.next_multiple_of(4), "invalid paired compaction row pitch")?;
                self.expect(87 + b, 0)?;
            }
            if strided {
                self.ensure(85, groups == 1, "the strided layout supports one group")?;
                self.expect(125, 5)?;
                self.expect(87, pitch << 16)?;
                self.expect(113, 0x4000_0000 | used)?;
                self.expect(114, used)?;
                self.expect(115, rows)?;
                self.expect(116, rows << 16 | units)?;
            } else if groups == 1 {
                self.one_of(87 + b, &[0, (used << 16) as u32])?;
            } else {
                self.expect(87 + b, used << 16)?;
            }
            if interleaved {
                let row = rows * used;
                self.expect(113, 0x2000_0000 | row)?;
                self.expect(114, row)?;
            }
            (used, [pitch, used], [used, rows * used], rows, units)
        };
        let [input, weight, output, extra] = self.banks(120 + b)?;
        self.ensure(120 + b, weight == NONE && extra == NONE, "unexpected FP32 copy bank")?;
        let layout = VectorLayout { width: width * 16, rows, input: input_strides.map(|u| u * 16), output: output_strides.map(|u| u * 16) };
        let source_offset = self.units(84 + b)?;
        let dest_offset = self.units(104 + b)?;
        self.ensure(84 + b, source_offset == 0 || !packed && load.is_none(), "source offset requires a resident FP32 copy")?;
        self.ensure(104 + b, dest_offset == 0 || !packed && self.raw(125 + b) == 5, "destination offset requires a resident FP32 result")?;
        let input_units = input_strides[0] * rows;
        let source = self.bank(120 + b, input, input_units * UNIT)? + source_offset;
        self.extent(84 + b, source, input_units * UNIT, SRAM_BYTES, "SRAM input")?;
        if let Some(load) = load {
            self.ensure(134 + b, !packed && load.count == 1 && load.total() == input_units * UNIT, "load differs from compact copy input")?;
            self.ensure(138 + b, load.sram == source, "compact copy input loads into the wrong bank")?;
        }
        let dest = self.bank(120 + b, output, output_units * UNIT)? + dest_offset;
        self.extent(104 + b, dest, output_units * UNIT, SRAM_BYTES, "SRAM result")?;
        self.ensure(120 + b, disjoint((source, input_units * UNIT), (dest, output_units * UNIT)), "FP32 copy operands overlap")?;
        Ok(Vector {
            source,
            dest,
            count: output_units * 16,
            valid: units * 16,
            function: Function::Scale(1.0),
            second: None,
            scales: (1.0, 1.0),
            output_kind: Kind::F32,
            rows: Some(layout),
            period: None,
            offset: 0.0,
        })
    }

    fn alu(&self, op: u32, pe: usize) -> Result<crate::sram::Alu> {
        use crate::sram::{Alu, MAX_SUM, Op, SUM_BLOCK};
        let banks = 120 + pe;
        let [a, weight, d, b] = self.banks(banks)?;
        self.ensure(banks, weight == NONE && a != d && b != d && a != b, "conflicting ALU banks")?;
        for (w, v) in [(83, 0), (94, 0x40_0000), (102, 0x41_0000), (118, 4)] {
            self.expect(w + pe, v)?;
        }
        let units = self.u(116 + pe);
        self.ensure(116 + pe, (1..=BANK_UNITS as usize).contains(&units), "invalid SRAM vector length")?;
        let mut count = units * 16;
        let mut row = 1;
        let mut repeat = count;
        let mut scale = 1.;
        let mut other = 1.;
        let mut bias = 0.;
        let mut layout = None;
        let operation = if op == 0 {
            self.expect(1, 0x4080_2000)?;
            self.expect(92 + pe, 0x8001_000a)?;
            self.expect(125 + pe, if self.raw(130 + pe) == 0 { 1 } else { 0x41 })?;
            let mode = self.u(121 + pe) >> 24;
            let width = self.u(121 + pe) >> 8 & 0xffff;
            let n = width.div_ceil(16);
            let rows = self.low(122 + pe);
            self.ensure(121 + pe, (1..=0xff).contains(&n), "invalid reduction pitch")?;
            self.ensure(122 + pe, rows > 0 && n * rows <= BANK_UNITS as usize, "invalid reduction extent")?;
            self.one_of(121 + pe, &[(4 << 24 | width << 8 | n) as u32, (5 << 24 | width << 8 | n) as u32])?;
            self.expect(116 + pe, rows.div_ceil(16))?;
            let softmax = self.softmax_width(width);
            self.ensure(
                121 + pe,
                match mode {
                    4 => matches!(width, 9 | 10 | 16) || width.is_multiple_of(SUM_BLOCK) && width <= MAX_SUM || softmax,
                    5 => matches!(width, 9 | 10) || softmax,
                    _ => false,
                },
                if mode == 5 { "no recording covers a maximum of this width" } else { "no recording covers a sum of this width" },
            )?;
            if self.raw(177) == 0x8001_0000 {
                self.ensure(122 + pe, matches!(rows, 1 | 16), "unsupported single-PE reduction row count")?;
            }
            self.expect(122 + pe, ((n * rows) << 16) | rows)?;
            count = n * 16 * rows;
            Op::Reduce { width, max: mode == 5 }
        } else {
            self.expect(1, 0x4000_0000)?;
            self.expect(92 + pe, 0x8001_0004)?;
            let requested = self.high(85 + pe);
            let short = pe == PE1
                && op == 0x8080
                && self.raw(113 + pe) != 0
                && self.softmax_width(self.low(75))
                && requested == units + self.low(75).div_ceil(16)
                && requested == self.high(85);
            self.expect(85 + pe, (if short { requested } else { units }) << 16)?;
            self.one_of(125 + pe, if op == 0x4080 || op == 0x8080 && self.raw(113 + pe) != 0 { &[1, 5] } else { &[1] })?;
            if matches!(op, 0x4080 | 0xc080) {
                // Single-PE plane packing adds a scaled source to a
                // dequantized high plane. Broadcast and paired adds stay strict.
                if op == 0x4080 && self.raw(205) == NO_BANKS && self.raw(75) == 0 && b == 13 && d == 14 && self.raw(87) == 1 {
                    self.one_of(17, &[1.0f32.to_bits(), 1000.0f32.to_bits(), 31750.0f32.to_bits()])?;
                    scale = fp24::truncate(self.finite(17)?);
                } else {
                    self.expect(17, 1.0f32.to_bits() as usize)?;
                }
                self.expect(18, 0)?;
            } else {
                scale = fp24::truncate(self.finite(17)?);
                bias = fp24::truncate(self.finite(18)?);
            }
            if op == 0x4080 {
                self.expect(21, 1.0f32.to_bits() as usize)?;
            } else if b != NONE || op == 0xa0 {
                other = fp24::truncate(self.finite(21)?);
            }
            if b != NONE {
                if self.raw(75) != 0 {
                    let width = self.low(75);
                    let softmax = matches!(op, 0xc080 | 0x8080) && self.softmax_width(width);
                    row = width.next_multiple_of(16);
                    self.ensure(
                        75,
                        (matches!(width, 9 | 10) || width.is_multiple_of(16) || softmax)
                            && (1..=0xff).contains(&(row / 16))
                            && count.is_multiple_of(row)
                            && (self.raw(177) != 0x8001_0000 || count / row <= 16),
                        "invalid broadcast",
                    )?;
                    self.expect(75, (1 << 24) | ((row / 16) << 16) | width)?;
                    repeat = count / row;
                    let mut output_pitch = row;
                    if op == 0x8080 && self.raw(113 + pe) != 0 {
                        let live = matches!(width, 9 | 10) || softmax;
                        self.ensure(75, live, "padded broadcast result expects nine or ten live values or a softmax row")?;
                        if softmax {
                            self.expect(125 + pe, 1)?;
                        } else if width == 9 && self.raw(205) != NO_BANKS {
                            self.one_of(125 + pe, &[1, 5])?;
                        } else {
                            self.expect(125 + pe, 5)?;
                        }
                        self.expect(113 + pe, 0x2000_0000 | (row / 16))?;
                        output_pitch = row.next_multiple_of(64);
                        self.expect(114 + pe, output_pitch / 16)?;
                    }
                    layout = Some(VectorRows {
                        width,
                        input_pitch: row,
                        output_pitch,
                        probabilities: op == 0x8080 && softmax && self.raw(113 + pe) != 0,
                    });
                } else if self.raw(87 + pe) != 0 {
                    self.expect(87 + pe, 1)?;
                    repeat = self.high(88 + pe) * 16;
                    self.ensure(88 + pe, repeat != 0 && count.is_multiple_of(repeat), "invalid repeat")?;
                    self.expect(88 + pe, (repeat / 16) << 16)?;
                    self.expect(89 + pe, (count / repeat) << 16)?;
                } else if self.raw(205) == NO_BANKS {
                    self.expect(116 + pe, 1)?;
                }
            }
            match op {
                0x80 => Op::Affine,
                0xa0 => {
                    self.ensure(17, (scale, bias, other) == (1.0, 0.0, 1.0), "a square takes no factors")?;
                    Op::Square
                }
                0x4080 => Op::Add,
                0xc080 => Op::Subtract,
                0x8080 => Op::Multiply,
                0x1080 | 0x5080 => {
                    // The frame FFN uses three unshifted tables on one PE.
                    // A shifted normalization table must still provide its controls.
                    let frame_table = self.raw(177) == 0x8001_0000 && a == 0 && (2..=4).contains(&d) && (72..=74).all(|i| self.raw(i) == 0);
                    let shifts = if op == 0x1080 && self.raw(71) == 0 && (self.raw(177) == 0x8001_0004 || frame_table) {
                        None
                    } else {
                        self.expect(71, 1)?;
                        self.expect(72, self.u(38) >> 8)?;
                        self.expect(73, self.u(24) >> 8)?;
                        self.one_of(
                            74,
                            if op == 0x1080 && self.raw(205) != NO_BANKS { &[0x0a05_f6fb, 0x0404_fcfc] } else { &[0x0a05_f6fb] },
                        )?;
                        Some(self.word(74).to_be_bytes().map(|v| v as i8))
                    };
                    Op::Table { function: Function::Table(self.pwl()?), shifts }
                }
                _ => return Err(self.error(13, "unknown SRAM operation")),
            }
        };
        self.ensure(banks, (b != NONE) == matches!(op, 0x4080 | 0x5080 | 0x8080 | 0xc080), "wrong SRAM operand count")?;
        let alu = Alu {
            src: self.bank(banks, a, count * 4)?,
            dst: d * BANK_BYTES,
            count,
            rhs: if b == NONE { None } else { Some(self.bank(banks, b, repeat * 4)?) },
            row,
            repeat,
            scale,
            bias,
            other,
            op: operation,
            layout,
            word: banks,
        };
        self.bank(banks, d, alu.output_count() * 4)?;
        Ok(alu)
    }

    fn softmax_width(&self, width: usize) -> bool {
        self.raw(205) != NO_BANKS && (softmax_width(width) || width == 9 && self.raw(125) == 1 && self.raw(210) == 1)
    }

    /// Words 17 and 21 scale the operands in the first and last bank of word 120. An operation with
    /// two DRAM operands loads its first one into the last bank.
    /// Only additions of two DRAM operands have recordings with factors other than one.
    fn binary_scales(&self, op: u32) -> Result<(f32, f32)> {
        let (second, first) = (fp24::truncate(self.finite(17)?), fp24::truncate(self.finite(21)?));
        self.ensure(17, op & 0xe000 == 0x6000 || (first, second) == (1.0, 1.0), "a product takes no operand factors")?;
        Ok((first, second))
    }

    fn shape_vector(&self, count: usize) -> Result<()> {
        self.ensure(94, count > 0 && count <= 16_384 && count.is_multiple_of(LANES), "unsupported quantizer vector length")?;
        self.expect(94, count << 16 | count)?;
        self.expect(95, 0x1_0001)?;
        self.expect(96, 1)?;
        self.expect(97, count << 16 | 1)?;
        self.expect(98, 0x1_0000)?;
        self.expect(101, 0x21)?;
        self.expect(119, 0x4000_0001)
    }

    fn transpose(&self, kind: Kind) -> Result<(Transpose, Option<Transfer>)> {
        self.expect(1, 0x2000_0000)?;
        self.expect(4, 0x8000_0000)?;
        let rows = self.high(5);
        self.ensure(5, rows > 0, "empty FP32 transpose")?;
        self.expect(5, rows << 16)?;
        let columns = self.u(114);
        self.ensure(
            114,
            match kind {
                // rows of more than one unit are only known as single rows
                Kind::F32 => (1..=SRAM_BYTES / UNIT).contains(&columns) && (rows == 1 || columns <= 16),
                _ => (1..=BANK_UNITS as usize).contains(&columns),
            },
            if kind == Kind::F32 { "expected one row, or rows of one unit" } else { "invalid transpose width" },
        )?;
        let lanes = if kind == Kind::F32 { 16 } else { LANES };
        // the high byte counts half lanes and is even, so bit 24 belongs to the unit count
        let group_units = (self.u(6) >> 16) & 0x1ff;
        let blocked = kind == Kind::I8 && self.raw(113) == 0x4000_0040;
        if blocked {
            self.ensure(114, group_units > 1, "invalid blocked transpose dimensions")?;
        }
        // One contiguous load can bring the rows of many images, whose blocks the result loops then sort.
        let sorted = blocked && columns != group_units * LANES;
        let columns = if sorted {
            self.ensure(5, rows == LANES, "a sorted transpose has whole blocks")?;
            LANES
        } else if blocked {
            self.ensure(114, rows <= LANES && columns == group_units * LANES, "invalid blocked transpose dimensions")?;
            self.expect(115, LANES)?;
            self.expect(116, LANES << 16 | columns)?;
            LANES
        } else {
            columns
        };
        let input_units = columns.div_ceil(lanes);
        self.ensure(6, group_units >= input_units && group_units.is_multiple_of(input_units), "invalid transpose group count")?;
        let groups = group_units / input_units;
        let chunk = if rows > 1 && columns == 1 && self.u(6) >> 24 != 2 { lanes } else { (columns - 1) % lanes + 1 };
        let last_chunk = (2 * chunk) << 24 | group_units << 16;
        if kind == Kind::F32 && rows == 1 && columns > lanes {
            // Earlier FP32 row descriptors name the full chunk. Driving heads name the last one.
            let full_chunk = (2 * lanes) << 24 | group_units << 16;
            self.one_of(6, &[last_chunk as u32, full_chunk as u32])?;
        } else {
            self.expect(6, last_chunk)?;
        }
        self.expect(92, 0x8001_0008)?;
        let assembled_rows = self.high(94);
        let assembly = kind == Kind::I8 && self.raw(125) == 1 && self.raw(139) != 0;
        self.ensure(
            94,
            assembled_rows == LANES || assembly && assembled_rows > LANES && assembled_rows.is_multiple_of(LANES),
            "unsupported transpose store height",
        )?;
        self.expect(94, assembled_rows << 16)?;
        self.expect(102, 0x41_0000)?;
        self.expect(113, if blocked { 0x4000_0040 } else { 0x2000_0000 | (input_units * lanes) })?;
        self.expect(118, if kind == Kind::F32 { 4 } else { 0 })?;
        let load = self.main_load(134, kind)?;
        self.one_of(
            125,
            match (kind, load.is_some()) {
                (Kind::F32, _) | (Kind::I8, true) => &[1, 5],
                _ => &[5],
            },
        )?;
        if kind == Kind::I8 && !blocked && load.is_some() && self.raw(125) == 5 {
            self.one_of(210, &[0, 4])?;
        }
        // INT8 transpose can load the matrix from OUTPUT with bit 2 set.
        if kind == Kind::I8
            && let Some(load) = &load
        {
            self.ensure(134, matches!(load.region, Region::Output), "INT8 transpose loads only from OUTPUT")?;
        }
        if sorted {
            self.ensure(134, load.as_ref().is_some_and(|l| l.count == 1), "a sorted transpose needs one contiguous load")?;
        } else if blocked {
            self.ensure(
                134,
                load.as_ref().is_some_and(|l| l.count == groups && l.bytes == rows * UNIT || l.count == 1 && rows == 1),
                "blocked transpose needs one load segment per channel block",
            )?;
        }
        self.idle_pe1()?;
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && extra == NONE, "unexpected transpose bank")?;
        let input_bytes = rows * group_units * UNIT;
        let source = self.bank(120, input, input_bytes)?;
        let output_bytes = groups * rows.div_ceil(lanes) * columns * UNIT;
        let dest = self.bank(120, output, output_bytes)?;
        let placement = if sorted {
            let mut walk = self.result_walk(output_bytes / UNIT, false)?;
            self.place(120, output, &mut walk)?;
            self.ensure(114, walk.segments() == [(dest, output_bytes)], "the blocks of a sorted transpose leave gaps")?;
            Some(walk)
        } else {
            None
        };
        self.ensure(
            120,
            disjoint((source, input_bytes), (dest, output_bytes)),
            if kind == Kind::F32 { "FP32 transpose operands overlap" } else { "INT8 transpose operands overlap" },
        )?;
        if let Some(load) = &load {
            self.ensure(134, load.sram == source && load.total() == input_bytes, "transpose load differs from its input")?;
        }
        Ok((Transpose { source, dest, rows, columns, groups, kind, placement, assembled_rows }, load))
    }

    /// A dequantization to FP32 whose scale (word 17) is 0. The live values follow in later commands.
    /// No recording shows what the other lanes keep, so none of the area is known.
    fn blank(&self) -> Result<Compute> {
        self.expect(1, 0x2080_2000)?;
        for (word, value) in [(17, 0), (83, 1), (92, 0x8001_0004), (94, 0x40_0000), (102, 0x41_0000), (118, 4)] {
            self.expect(word, value)?;
        }
        self.one_of(125, &[1, 5])?;
        self.one_of(210, &[0, 4])?;
        self.idle_pe1()?;
        let units = self.u(116);
        self.ensure(116, units > 0 && units.is_multiple_of(4), "the result of a blank dequantization has groups of four units")?;
        self.expect(85, (units / 4) << 16 | 1)?;
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && extra == NONE, "unexpected bank of a blank dequantization")?;
        let source = (self.bank(120, input, units / 4 * UNIT)?, units / 4 * UNIT);
        let dest = (self.bank(120, output, units * UNIT)?, units * UNIT);
        self.ensure(120, disjoint(source, dest), "operands of a blank dequantization overlap")?;
        Ok(Compute::Blank(dest.0, dest.1))
    }

    fn copy_units(&self, step: &mut Step) -> Result<Kind> {
        self.expect(1, 0x2040_2000)?;
        self.clamp()?;
        self.expect(17, 1.0f32.to_bits() as usize)?;
        self.expect(92, 0x8001_0004)?;
        self.expect(94, 0x40_0000)?;
        self.expect(102, 0x41_0000)?;
        self.idle_pe1()?;
        if let Some(units) = self.plain_units().filter(|_| self.raw(113) != 0 || self.low(85) > 1) {
            self.one_of(125, if self.raw(113) == 0 { &[1, 5] } else { &[5] })?;
            let (source, dest) = self.plain_copy(units)?;
            // both kinds of tensors use this copy: a result layout comes with FP32
            let kind = if self.raw(113) == 0 { Kind::I8 } else { Kind::F32 };
            step.compute = Compute::Copy(unit_transpose(source, dest, 1, units, kind));
            step.kind = if kind == Kind::I8 { "copy-int8" } else { "copy-transposed-float32" };
            return Ok(kind);
        }
        if self.raw(113) == 0x4000_0001 && self.raw(83) == 1 {
            step.compute = Compute::Copy(self.gather_columns()?);
            step.kind = "gather-int8-columns";
            return Ok(Kind::I8);
        }
        let units = self.high(85);
        let (rows, cols, kind, load, name, operation) = if self.raw(83) == 0 {
            self.expect(113, 0x4000_0001)?;
            let (rows, cols) = (self.u(114), self.u(115));
            self.ensure(114, rows > 0 && cols > 0 && rows.checked_mul(cols) == Some(units), "invalid INT8 interleave geometry")?;
            self.expect(85, units << 16)?;
            self.expect(116, 0x1_0000 | units)?;
            (rows, cols, Kind::I8, None, "INT8 interleave", "interleave-int8-units")
        } else {
            self.expect(83, 1)?;
            self.ensure(85, (1..=BANK_UNITS as usize).contains(&units), "invalid copy length")?;
            self.expect(113, 0)?;
            self.expect(85, units << 16 | 1)?;
            let (cols, rows) = (self.high(86), self.low(86));
            self.ensure(86, cols * rows == units, "INT8 copy rows disagree with the transfer size")?;
            self.expect(87, 0x1_0000)?;
            self.expect(116, units)?;
            (rows, cols, Kind::I8, self.main_load(134, Kind::I8)?, "INT8 copy", "copy-int8-rows")
        };
        let [input, weight, output, extra] = self.banks(120)?;
        self.ensure(120, weight == NONE && extra == NONE, format!("unexpected {name} bank"))?;
        let bytes = units * UNIT;
        let source = self.bank(120, input, bytes)?;
        let dest = self.bank(120, output, bytes)?;
        self.ensure(120, disjoint((source, bytes), (dest, bytes)), format!("{name} operands overlap"))?;
        self.one_of(125, if load.as_ref().is_some_and(|l| matches!(l.region, Region::Output) && l.count == 1) { &[1, 5] } else { &[5] })?;
        if let Some(load) = &load {
            self.ensure(134, load.total() == bytes, "INT8 load differs from the copy size")?;
            self.ensure(138, load.sram == source, "INT8 copy loads into the wrong bank")?;
        }
        step.loads.extend(load);
        step.compute = Compute::Copy(unit_transpose(source, dest, rows, cols, kind));
        step.kind = operation;
        Ok(kind)
    }

    fn dot(&self, op: u32, kind: Kind) -> Result<Dot> {
        let mode = self.word(1);
        let wide_matrix = wide_tensor_matrix(kind, mode, op, self.high(99), self.low(94));
        let fixed_affine = kind == Kind::I8 && fixed_affine_mac(mode, op);
        let affine = match (kind, mode, op) {
            (Kind::F32, 0x2000_0000, 0x80) => Some((fp24::truncate(self.finite(17)?), 0.0)),
            (Kind::F32, _, _) if wide_matrix => Some((fp24::truncate(self.finite(17)?), 0.0)),
            (Kind::I8, 0x2100_2000 | 0x2000_0800 | 0x2000_0200, 0x188) => {
                let scale = self.finite(17)?;
                let offset = self.finite(18)?;
                self.expect(16, offset.to_bits() as usize)?;
                self.expect(21, scale.to_bits() as usize)?;
                Some((fp24::truncate(scale), fp24::truncate(offset)))
            }
            (Kind::I8, _, _) if fixed_affine => {
                let scale = self.finite(17)?;
                let offset = self.finite(18)?;
                if op & 1 != 0 {
                    self.expect(16, offset.to_bits() as usize)?;
                    self.expect(21, scale.to_bits() as usize)?;
                }
                Some((fp24::truncate(scale), fp24::truncate(offset)))
            }
            _ => None,
        };
        let tensor_weights = affine.is_some() && mode != 0x2000_0800 && !fixed_affine;
        // An FP32 layer without bit 16 scales each channel and adds nothing.
        let biased = affine.is_some() || (kind, mode, op) != (Kind::F32, 0x2000_0000, 0x280);
        let average = if self.raw(10) == 0x4000_0000 {
            self.expect(10, 0x4000_0000)?;
            self.ensure(0, kind == Kind::I8, "global average requires INT8 results")?;
            self.one_of(1, &[0x2000_0300, 0x2000_0900, DEPTHWISE_AVERAGE])?;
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
        self.ensure(13, affine.is_some() || op & !0x7d0f == 0x1_0280 || !biased, format!("unsupported linear/convolution flags {op:#x}"))?;
        let suffix = op & 0x10f;
        let int8 = kind == Kind::I8;
        // Bit 0 marks a partial last group on two PEs. With a residual, both PEs share one scale memory.
        // Bit 2 alone gives PE1 its own scales, and both PEs share the biases.
        let known = if int8 { matches!(suffix, 8 | 0xc | 0x10e | 0x10f) || (suffix == 9 && op & 0x4000 != 0) } else { suffix == 0 };
        self.ensure(13, affine.is_some() || known, "unexpected quantization flags")?;
        if int8 {
            self.clamp()?;
        }
        let secondary_prefix = matches!(suffix, 0x10e | 0x10f);
        let shared_bias = suffix == 0xc && affine.is_none();
        let residual = match op & 0x6000 {
            0 => None,
            f @ (0x4000 | 0x6000) => Some((fp24::truncate(self.finite(21)?), f == 0x4000)),
            _ => return Err(self.error(13, "unsupported residual operand order")),
        };
        let activation = match op & 0x1c00 {
            0 => Activation::None,
            f @ (0x400 | 0xc00) => {
                let floor = self.finite(20)?;
                if secondary_prefix || fixed_affine && op & 1 != 0 {
                    self.expect(19, floor.to_bits() as usize)?;
                }
                let ceil = if f == 0xc00 { self.finite(23)? } else { f32::INFINITY };
                self.ensure(23, floor <= ceil, "activation ceiling is below floor")?;
                // The words of a table (24 to 70) have no effect without its flag 0x1000.
                (24..=70).for_each(|word| self.used[word].set(true));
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
                self.ensure(
                    179,
                    self.high(179) == LANES || self.raw(224) != 0 && self.high(179) == self.high(94),
                    "invalid idle PE channel descriptor",
                )?;
                self.expect(187, 0x41_0000)?;
                if self.raw(215) == 0 {
                    self.one_of(210, if self.raw(125) & 4 != 0 { &[0, 4] } else { &[0] })?;
                }
                continue;
            }
            let mut pe = self.pe(
                block,
                banks,
                first_banks,
                kind,
                secondary_prefix && block != 0,
                residual.is_some(),
                average.is_some(),
                tensor_weights,
                biased,
            )?;
            if shared_bias {
                self.expect(109 + block, pe.scale_pos / 32)?;
                pe.scale_mem = usize::from(block != 0);
            }
            if affine.is_some() {
                self.ensure(
                    99 + block,
                    pe.window.kernel == [1, 1]
                        && pe.filter_channels == pe.channels
                        && (wide_matrix
                            || mode == 0x2000_0800 && !fixed_affine && pe.pixels() == 1
                            || (fixed_affine || pe.channels <= LANES) && pe.outputs == LANES),
                    "unsupported affine MAC geometry",
                )?;
                self.expect(107 + block, 0)?;
                self.expect(108 + block, 0)?;
            }
            pes.push(pe);
        }
        if average.is_some() {
            self.ensure(11, pes.iter().all(|p| p.pixels() == self.u(11)), "global average PEs must each cover all pixels")?;
            // DX-COM's only fused average behind a filter larger than 1x1; the PEs split the channels.
            let depthwise =
                |p: &Pe| p.filter_channels == 1 && p.channels == p.outputs && p.window.kernel == [3, 3] && p.window.stride == [2, 2];
            let known = if mode == DEPTHWISE_AVERAGE {
                pes.len() == 2 && pes.iter().all(depthwise)
            } else {
                !pes.iter().any(|p| p.filter_channels == 1 && p.channels != 1)
            };
            self.ensure(1, known, "unsupported convolution before a global average")?;
        }
        let mut gaps = Vec::new();
        for (i, pe) in pes.iter().enumerate() {
            let w = &pe.window;
            let gap_rows = (pe.in_stride - w.input_pixels()) / w.input_w;
            if w.kernel[0] != 1 && gap_rows != 0 {
                // The 7x7 split keeps the full block pitch on the first PE and packs the bottom
                // tile on the other. The last strided window can use less than the full bottom pad.
                let stride = w.stride[0];
                let filter = (w.kernel[0] - 1) * w.dilation + 1;
                let last_head = (w.out_h - 1) * stride + filter;
                let tail = (w.kernel == [7, 7] && w.padding[0] == filter / 2 && w.padding[1] == 0 && last_head == w.input_h + w.padding[0])
                    .then(|| {
                        pes.iter().find(|other| {
                            let tail = &other.window;
                            let last_tail = (tail.out_h - 1) * stride + filter;
                            other.base != pe.base
                                && pe.channels > LANES
                                && pe.channels == other.channels
                                && pe.filter_channels == other.filter_channels
                                && pe.outputs == other.outputs
                                && tail.kernel == w.kernel
                                && tail.dilation == w.dilation
                                && tail.stride == w.stride
                                && tail.input_w == w.input_w
                                && tail.out_w == w.out_w
                                && tail.pad_code == w.pad_code
                                && tail.padding[0] == 0
                                && tail.padding[2..] == w.padding[2..]
                                && last_tail == tail.input_h + tail.padding[1]
                                && (tail.padding[1]..tail.padding[1] + stride).contains(&w.padding[0])
                                && other.in_stride == tail.input_pixels()
                        })
                    })
                    .flatten();
                let split = tail.map_or(gap_rows <= (filter - 1).div_ceil(2), |tail| {
                    (w.out_h * stride)
                        .checked_sub(w.padding[0])
                        .is_some_and(|start| start < w.input_h && start + tail.window.input_h == w.input_h + gap_rows)
                });
                gaps.push((i, split));
            }
            let result = || pe.result_segments(kind, average.is_some());
            for input in &pes {
                if tensor_weights {
                    self.ensure(
                        120 + pe.base,
                        result().all(|area| disjoint(area, (input.weights, input.weight_rows() * input.outputs))),
                        "convolution result overlaps a matrix operand",
                    )?;
                }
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
        for (i, _) in gaps.into_iter().filter(|(_, split)| !split) {
            let word = 101 + pes[i].base;
            pes[i].loose_input.get_or_insert((word, "unsupported gap between input blocks"));
        }
        Ok(Dot { layer: self.high(2), pes, kind, activation, residual, average, affine, tensor_weights, biased })
    }

    fn dot_loads(&self, dot: &Dot, step: &mut Step) -> Result<()> {
        use DotOperand::{Image, Matrix, Residual};
        let wide_matrix = wide_tensor_matrix(dot.kind, self.raw(1), self.raw(13), self.high(99), self.low(94));
        for b in [0, PE1] {
            let main = self.main_load(134 + b, Kind::I8)?;
            let Some(pe) = dot.pes.iter().find(|p| p.base == b) else {
                let second = if dot.residual.is_some() { self.second_load(126 + b, Kind::I8)? } else { None };
                self.ensure(134 + b, second.is_none() || main.is_some(), "idle residual prefetch needs both operands")?;
                if let Some(load) = main {
                    self.ensure(134 + b, self.next_mac_load(dot, &load, second.is_some()), "unexpected prefetch on an idle MAC PE")?;
                    self.check_dot_load(dot, &load, None)?;
                    step.loads.push(load);
                }
                if let Some(load) = second {
                    self.ensure(126 + b, self.next_mac_load(dot, &load, false), "unexpected image prefetch on an idle MAC PE")?;
                    self.check_dot_load(dot, &load, None)?;
                    step.loads.push(load);
                }
                continue;
            };
            if dot.tensor_weights && (!wide_matrix || main.as_ref().is_some_and(|load| load.sram == pe.weights)) {
                let load = main.ok_or_else(|| self.error(134 + b, "missing INT8 matrix operand"))?;
                self.ensure(
                    134 + b,
                    load.count == 1 && load.total() == pe.weight_rows() * pe.outputs,
                    "INT8 matrix load differs from the weight geometry",
                )?;
                self.ensure(138 + b, load.sram == pe.weights, "INT8 matrix loads into the wrong bank")?;
                self.check_dot_load(dot, &load, Some((pe, Matrix)))?;
                step.loads.push(load);
            } else if let Some(load) = main {
                let role = if pe.residual == Some(load.sram) {
                    Some((pe, Residual))
                } else if pe.source == load.sram {
                    Some((pe, Image))
                } else {
                    dot.pes.iter().find(|p| p.source == load.sram).map(|p| (p, Image))
                };
                self.ensure(
                    138 + b,
                    role.is_some() || !dot.tensor_weights && self.next_mac_load(dot, &load, false),
                    "load destination disagrees with operand bank",
                )?;
                self.ensure(138 + b, !wide_matrix || load.sram == pe.source, "shared matrix load must supply its own image")?;
                self.check_dot_load(dot, &load, role)?;
                step.loads.push(load);
            }
            if (pe.residual.is_some() || dot.tensor_weights)
                && let Some(load) = self.second_load(126 + b, Kind::I8)?
            {
                // Like the main channel, this one can bring the other PE's image.
                let target = std::iter::once(pe).chain(&dot.pes).find(|p| p.source == load.sram && (!dot.tensor_weights || p.base == b));
                self.ensure(129 + b, target.is_some(), "load destination disagrees with convolution input bank")?;
                self.check_dot_load(dot, &load, target.map(|p| (p, Image)))?;
                step.loads.push(load);
            }
        }
        Ok(())
    }

    fn next_mac_load(&self, dot: &Dot, load: &Transfer, residual: bool) -> bool {
        // The next PE0 tile's image can use either main DMA slot. In the tiled INT8
        // form and the residual pair, idle PE1 fetches the next tile's packed weights.
        dot.pes.len() == 1
            && self.raw(215) != 0
            && self.next.is_some_and(|next| {
                let [bank, weights, _, residual_bank] = next.get(120).to_le_bytes();
                let pixels = next.low(97) as usize * next.high(98) as usize;
                let groups = (next.high(97) as usize).div_ceil(LANES);
                let class = if dot.kind == Kind::F32 { CLS_LINEAR } else { CLS_CONV_INT8 };
                let residual_pass = dot.kind == Kind::F32 && dot.residual.is_some() && next.get(13) & 0x1_6280 == 0x1_6280;
                let (bank, pixels, groups, packed) = if residual {
                    (
                        residual_bank,
                        next.get(96) as usize,
                        next.low(94) as usize / LANES,
                        residual_pass && next.get(106) == 0 && next.low(102) == 0,
                    )
                } else {
                    (bank, pixels, groups, next.get(103) == 0 && next.high(101) == 0)
                };
                let legacy = residual_pass && load.word == 219 && !residual;
                let kernel = next.low(99) as usize;
                let rows = next.high(99) as usize * (kernel >> 11) * (kernel >> 6 & 31);
                let tiled = (dot.residual.is_none() || residual_pass)
                    && next.get(13) & 0x280 == 0x280
                    && next.get(205) == NO_BANKS
                    && next.get(130) == 0
                    && self.raw(210) & !4 == 0x40
                    && self.raw(218) as usize == SRAM_BASE + usize::from(weights) * BANK_UNITS as usize
                    && (self.raw(216) >> 16) as usize * UNIT == rows * next.low(94) as usize
                    && (load.count == 1 || load.count == groups && load.bytes == pixels * LANES);
                next.get(0) == class
                    && (legacy || tiled)
                    && next.high(2) as usize == dot.layer
                    && usize::from(bank) * BANK_BYTES == load.sram
                    && packed
                    && next.get(126) == 0
                    && next.get(134) == 0
                    && load.total() == pixels * groups * LANES
            })
    }

    fn check_dot_load(&self, dot: &Dot, load: &Transfer, role: Option<(&Pe, DotOperand)>) -> Result<()> {
        use DotOperand::{Image, Matrix, Residual};
        let area = (load.sram, load.total());
        if let Some((pe, role)) = role {
            let expected = match role {
                Image => pe.window.input_pixels() * pe.channels.next_multiple_of(LANES),
                Residual => pe.pixels() * pe.outputs,
                Matrix => pe.weight_rows() * pe.outputs,
            };
            self.ensure(load.word, area.1 == expected, "convolution load differs from the operand extent")?;
            if role != Matrix {
                let offset = if role == Image { 103 } else { 106 };
                self.expect(offset + pe.base, 0)?;
            }
        }
        for pe in &dot.pes {
            // Both PEs can share an input supplied by one load. It must cover that entire operand.
            let covered = |(at, len): (usize, usize)| at >= area.0 && at + len <= area.0 + area.1;
            let image = role.is_some_and(|(_, r)| r == Image) && area.0 == pe.source && pe.input_segments().all(covered);
            let residual = role.is_some_and(|(_, r)| r == Residual) && Some(area.0) == pe.residual && pe.residual_segments().all(covered);
            let weights = (pe.weights, pe.weight_rows() * pe.outputs);
            let matrix = role.is_some_and(|(_, r)| r == Matrix) && area.0 == pe.weights && covered(weights);
            self.ensure(
                load.word,
                (image || pe.input_segments().all(|input| disjoint(area, input)))
                    && (residual || pe.residual_segments().all(|input| disjoint(area, input)))
                    && (!dot.tensor_weights || matrix || disjoint(area, weights)),
                "convolution load overlaps another operand",
            )?;
        }
        Ok(())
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
        tensor_weights: bool,
        biased: bool,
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
        let kernel = [shape >> 11, (shape >> 6) & 31];
        let depthwise = filter_channels == 1 && channels != 1;
        let supported = match kernel {
            [1, 1] | [3, 3] => true,
            [1, 3] | [7, 7] => !depthwise,
            [5, 5] => depthwise && kind == Kind::I8,
            [6, 6] => filter_channels == RGB,
            _ => false,
        };
        self.ensure(
            99 + b,
            supported && shape & 63 == 0 && (filter_channels == channels || filter_channels == 1 && channels <= outputs),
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
        let dilation = self.high(102 + b) & 63;
        self.ensure(
            102 + b,
            dilation == 1 || matches!(dilation, 2 | 4) && kernel == [3, 3] && !depthwise && kind == Kind::I8,
            "unsupported convolution dilation",
        )?;
        let effective = kernel.map(|k| (k - 1) * dilation + 1);
        self.ensure(100 + b, padding.iter().enumerate().all(|(i, &v)| v <= effective[i / 2] / 2), "unsupported convolution padding")?;
        let stride = [(self.low(101 + b) >> 5) & 7, self.low(101 + b) & 0xf];
        self.ensure(
            101 + b,
            matches!(
                (kernel, kind, stride),
                ([1, 1] | [3, 3] | [5, 5], _, [1, 1] | [2, 2])
                    | ([1, 3], Kind::I8, [1, 1])
                    | ([1, 3], Kind::F32, [1, 2])
                    | ([6, 6], Kind::I8, [2, 2])
                    | ([7, 7], Kind::I8, [1, 1] | [2, 2])
                    | ([7, 7], Kind::F32, [1, 1])
            ),
            "unsupported stride",
        )?;
        // Each resident block can include rows outside this PE's window.
        let resident = !average;
        let skip = self.high(101 + b);
        self.ensure(101 + b, skip == 0 || resident && skip.is_multiple_of(input_w), "unsupported gap between input blocks")?;
        self.expect(101 + b, skip << 16 | stride[0] << 5 | stride[1])?;
        // A load packs its blocks, so only an image already in SRAM has gaps. PE1 can share PE0's input.
        let input_bank = if input == NONE { first[0] } else { input };
        let writes_input = |slot| {
            let residual_bank = (self.raw(120 + slot) >> 24) as usize;
            let residual_addr = SRAM_BASE + residual_bank * BANK_UNITS as usize;
            let to_residual = residual && self.raw(138 + slot) as usize == residual_addr;
            self.raw(126 + slot) != 0 || (!tensor_weights && self.raw(134 + slot) != 0 && !to_residual)
        };
        let loads = writes_input(b) || (b != 0 && input_bank == first[0] && writes_input(0));
        let loads_residual = self.raw(134 + b) != 0 && self.raw(138 + b) as usize == SRAM_BASE + rbank * BANK_UNITS as usize;
        self.ensure(101 + b, skip == 0 || !loads, "a gap between input blocks that this command loads")?;
        let input_offset = self.u(103 + b);
        // Before a fused average, PE1 can read the second half of the channels from a copy of the whole image.
        let channel_split = average && depthwise && b != 0;
        self.ensure(
            103 + b,
            input_offset == 0
                || (resident && !loads)
                || (channel_split && !loads && input_offset == (total - outputs) / LANES * input_h * input_w),
            "input offset requires resident rows",
        )?;
        // An image can start in an earlier bank than the one that the offset counts from.
        let loose_input =
            (!input_offset.is_multiple_of(input_w)).then_some((103 + b, "input offset does not start a row of the layer's image"));
        let mut loose_result = None;
        let [top, bottom, left, right] = padding;
        self.ensure(
            95 + b,
            (out_w - 1) * stride[1] + effective[1] <= input_w + left + right
                && (out_h - 1) * stride[0] + effective[0] <= input_h + top + bottom,
            "convolution window exceeds the loaded image and padding",
        )?;
        let residual_gap = if residual && resident { self.low(102 + b) } else { 0 };
        self.expect(102 + b, (dilation << 6 | dilation) << 16 | residual_gap)?;
        self.expect(119 + b, (1 << 30) / out_w + 1)?;
        let pword = if secondary_prefix { 109 + b } else { 107 + b };
        let pos = self.u(pword);
        // a layer without biases can leave out their position
        self.expect(pword + 1, if biased || self.raw(pword + 1) != 0 { pos } else { 0 })?;
        self.ensure(pword, pos * 32 + outputs <= PREFIX_CHANNELS, "tile exceeds scale memory")?;
        let int8 = kind == Kind::I8;
        let mut out_stride = None;
        let out_offset = self.u(104 + b);
        let out_interleaved = int8 && self.raw(113 + b) == 0x4000_0001;
        if int8 {
            self.ensure(104 + b, resident || out_offset == 0, "global average has no output offset")?;
            if out_interleaved {
                self.ensure(
                    104 + b,
                    resident && out_offset.is_multiple_of(outputs / LANES),
                    "pixel-major INT8 output offset must name a row",
                )?;
                self.expect(113 + b, 0x4000_0001)?;
                self.expect(114 + b, outputs / LANES)?;
                self.expect(115 + b, px)?;
            } else if resident && self.raw(113 + b) != 0x2000_0000 {
                // The pitch can also be larger when a later store reads the blocks separately.
                self.ensure(113 + b, px <= 0xffff, "too many pixels for a result with a stride")?;
                self.expect(113 + b, 0x2000_0000 | px)?;
                let stride = self.u(114 + b);
                self.ensure(114 + b, stride >= px && stride.is_multiple_of(out_w), "invalid result block pitch")?;
                let within = out_offset.is_multiple_of(out_w)
                    && (out_offset % stride <= stride - px || kernel == [1, 1] && stride > px && self.raw(125 + b) & 4 != 0);
                if !within {
                    loose_result = Some((104 + b, "result offset lies outside its block"));
                }
                out_stride = Some(stride);
            } else {
                self.expect(113 + b, 0x2000_0000)?;
            }
            self.expect(116 + b, (usize::from(out_interleaved) << 16) | ((if average { 1 } else { px }) * (outputs / 64)))?;
            self.expect(118 + b, 0x1e00)?;
        } else {
            self.one_of(113 + b, if px == 1 { &[0x2000_0000, 0x2000_0004, 0x4000_0004] } else { &[0x2000_0004, 0x4000_0004] })?;
            let wide = self.raw(113 + b) == 0x4000_0004;
            let units = outputs / 16;
            let linear = self.raw(113 + b) == 0x2000_0000;
            let pitch = if linear { units } else { self.u(114 + b) };
            self.ensure(114 + b, pitch == units || wide && pitch == total / 16, "invalid FP32 result row pitch")?;
            out_stride = (pitch != units).then_some(pitch);
            self.expect(115 + b, if wide { px * 4 } else { 0 })?;
            self.expect(116 + b, (if wide { 0x4_0000 } else { 0 }) | (px * (outputs / 16)))?;
            self.expect(118 + b, 0x1e04)?;
            self.ensure(104 + b, out_offset == 0 || wide && out_offset % pitch <= pitch - units, "FP32 result tile crosses a row")?;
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
        self.ensure(
            103 + b,
            channels <= LANES || channel_split || input_offset + in_px <= in_stride,
            "input offset lies outside its block",
        )?;
        let input_bytes = ((channels.div_ceil(LANES) - 1) * in_stride + in_px) * LANES;
        let source = self.bank(120 + b, input_bank, input_bytes)? + input_offset * LANES;
        self.extent(103 + b, source, input_bytes, SRAM_BYTES, "SRAM input")?;
        let weight_bytes = if tensor_weights { filter_channels * kernel[0] * kernel[1] * outputs } else { UNIT };
        let weights = self.bank(120 + b, if weight == NONE { first[1] } else { weight }, weight_bytes)?;
        let output_bytes = if let Some(stride) = out_stride {
            if int8 { ((outputs / LANES - 1) * stride + px) * UNIT } else { (px - 1) * stride * UNIT + outputs * 4 }
        } else {
            (if average { 1 } else { px }) * outputs * if int8 { 1 } else { 4 }
        };
        let dest = self.bank(120 + b, output, output_bytes)? + out_offset * LANES;
        self.extent(104 + b, dest, output_bytes, SRAM_BYTES, "SRAM result")?;
        if let Some(pitch) = out_stride.filter(|_| int8 && ctrl & 4 == 0) {
            let groups = outputs / LANES;
            let joined = self.next.is_some_and(|next| {
                if next.high(2) as usize != self.high(2) {
                    return false;
                }
                let store = [0, PE1].into_iter().any(|slot| {
                    next.get(139 + slot) as usize == ((0x4000 | groups) << 16) | px
                        && next.get(142 + slot) as usize == pitch
                        && next.get(143 + slot) as usize == SRAM_BASE + dest / UNIT
                });
                let next_banks = next.get(120 + b).to_le_bytes();
                let tile = next.get(0) == CLS_CONV_INT8
                    && next.get(113 + b) as usize == 0x2000_0000 | px
                    && next.low(95 + b) as usize == out_w
                    && next.get(114 + b) as usize == pitch
                    && usize::from(next_banks[2]) == output
                    && next.get(104 + b) as usize == out_offset + groups * pitch;
                // another MAC of the layer that keeps its result in another bank, before a copy moves
                // its rows into the gaps
                let other = next.get(0) == CLS_CONV_INT8
                    && next.get(13) & 0x1_0280 == 0x1_0280
                    && next.get(125 + b) & 4 != 0
                    && usize::from(next_banks[2]) < SRAM_BANKS
                    && usize::from(next_banks[2]) != output;
                store || tile || other
            });
            if !joined {
                loose_result = loose_result.or(Some((125 + b, "strided result needs residency or a following store or channel tile")));
            }
        }
        let residual = if residual {
            let offset = self.u(106 + b);
            self.ensure(
                102 + b,
                residual_gap == 0 || (!loads_residual && residual_gap.is_multiple_of(out_w)),
                "residual block gaps require resident rows",
            )?;
            self.ensure(
                106 + b,
                offset == 0 || (resident && !loads_residual && offset.is_multiple_of(out_w)),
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
            scale_mem: usize::from(secondary_prefix),
            bias_mem: usize::from(secondary_prefix),
            scale_pos: pos * 32,
            channels,
            filter_channels,
            outputs,
            residual,
            residual_stride: px + residual_gap,
            in_stride,
            out_stride,
            out_interleaved,
            loose_input,
            loose_result,
            window: Window { input_h, input_w, out_h, out_w, kernel, stride, dilation, padding, pad_code: (pad >> 24) as i8 },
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
            let pitch = (RGB * width).next_multiple_of(UNIT);
            let padded = both && pitch != RGB * width;
            self.ensure(95 + b, padded.then_some(width) == self.limits.padded_rgb_width, "RGB row pitch disagrees with INPUT")?;
            let count = if both { pitch * rows } else { RGB * px };
            self.ensure(95 + b, count.is_multiple_of(UNIT), "RGB rows do not fill 64-byte units")?;
            self.ensure(85 + b, count / UNIT <= 0xffff, "RGB transfer has too many units")?;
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
            self.ensure(136 + b, !padded || load.dram.is_multiple_of(pitch), "padded RGB load must start at a row")?;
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

    /// RGB rows to the patches of a stride-2 stem.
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
            let live = RGB * input_w;
            let units = live.div_ceil(UNIT);
            self.ensure(77 + b, units < 512 && live.is_multiple_of(4), "RGB row pitch or last-unit count is unsupported")?;
            let last = ((live - 1) % UNIT + 1) / 4;
            let kernel = (self.low(99 + b) >> 6) & 31;
            self.ensure(99 + b, matches!(kernel, 3 | 6 | 7), "unsupported RGB patch geometry")?;
            let taps = RGB * kernel * kernel;
            let lanes = taps.next_multiple_of(LANES);
            for (w, v) in [
                (77, (0x8000 | units << 6 | last) << 16 | units << 5),
                (79, px << 16 | (2 * px)),
                (80, out_w << 16 | out_h),
                (92, 0x8001_0007),
                (94, (if first { taps } else { lanes }) << 16 | lanes),
                (97, RGB << 16 | input_h),
                (98, input_w << 16),
                (99, RGB << 16 | kernel << 11 | kernel << 6),
                (101, 0x42),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, px * (lanes / LANES)),
                (125, 1),
            ] {
                self.expect(w + b, v)?;
            }
            let pad = self.word(100 + b);
            let padding = std::array::from_fn(|i| ((pad >> (6 * i)) & 0x3f) as usize);
            let [top, bottom, left, right] = padding;
            self.ensure(
                100 + b,
                padding.iter().all(|&p| p <= kernel / 2)
                    && 2 * (out_w - 1) + kernel <= input_w + left + right
                    && 2 * (out_h - 1) + kernel <= input_h + top + bottom,
                "patches exceed the RGB rows and padding",
            )?;
            let (load, dest) = self.rgb_banks(b, Kind::I8, input_h * units * UNIT, px * lanes)?;
            pes.push(ImagePe {
                source: load.sram,
                dest,
                channels: RGB,
                window: Window {
                    input_h,
                    input_w,
                    out_h,
                    out_w,
                    kernel: [kernel; 2],
                    stride: [2; 2],
                    dilation: 1,
                    padding,
                    pad_code: (pad >> 24) as i8,
                },
            });
            loads.push(load);
        }
        let areas = |(pe, load): (&ImagePe, &Transfer)| [(pe.source, load.total()), (pe.dest, pe.patch_bytes())];
        self.rgb_apart(&pes.iter().zip(&loads).flat_map(areas).collect::<Vec<_>>())?;
        Ok((loads, pes))
    }

    fn sram_copy(
        &self,
        descriptor: usize,
        blocks: usize,
        units: usize,
        source: (usize, usize, usize),
        dest: (usize, usize, usize),
    ) -> Result<SramCopy> {
        self.ensure(descriptor, blocks > 0 && units > 0, "empty SRAM copy")?;
        let (source_word, from_word, from) = source;
        let (dest_word, to_word, to) = dest;
        // Two three-row source windows of a main copy can share one row.
        let shares = matches!(descriptor, 134 | 219) && blocks == 2 && from > 0 && 3 * from == 2 * units;
        self.ensure(from_word, from >= units || shares, "source blocks of an SRAM copy overlap")?;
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
            kind: None,
        };
        let apart = disjoint_segments(copy.segments(true), copy.segments(false));
        self.ensure(dest_word, apart, "source and destination of an SRAM copy overlap")?;
        Ok(copy)
    }

    fn sram_copies(&self, b: usize) -> Result<Vec<SramCopy>> {
        let mut copies = Vec::new();
        let ctl = if self.raw(130 + b) != 0 { 0x40 } else { 0 };
        self.expect(125 + b, ctl)?;
        // The driver-monitoring and driving streams chain these channels in order.
        // A later channel may read an earlier destination or overwrite an already-read source. The third
        // one may overwrite the first one's blocks once the second has copied them.
        if self.raw(126 + b) != 0 {
            let cls = self.high(126 + b);
            self.ensure(126 + b, (0x341..=0x37f).contains(&cls), "unsupported second-channel SRAM copy descriptor")?;
            let units = self.low(126 + b);
            copies.push(self.sram_copy(126 + b, cls & 0x3f, units, (128 + b, 127 + b, self.u(127 + b)), (129 + b, 126 + b, units))?);
        }
        if self.raw(130 + b) != 0 {
            let cls = self.u(130 + b);
            self.ensure(130 + b, (0x5001..=0x5fff).contains(&cls), "unsupported weight-channel SRAM copy descriptor")?;
            let units = self.high(131 + b);
            copies.push(self.sram_copy(130 + b, cls & 0xfff, units, (132 + b, 131 + b, self.low(131 + b)), (133 + b, 131 + b, units))?);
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
            )?);
        }
        let moves =
            |c: &SramCopy, p: &SramCopy| (c.source, c.source_stride, c.blocks, c.bytes) == (p.dest, p.dest_stride, p.blocks, p.bytes);
        for (i, copy) in copies.iter().enumerate() {
            self.ensure(
                copy.word,
                copies[..i].iter().enumerate().all(|(j, prior)| {
                    copies[j + 1..i].iter().any(|c| moves(c, prior)) || disjoint_segments(copy.segments(false), prior.segments(false))
                }),
                "SRAM copy destinations overlap",
            )?;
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
                0x4000_0000 => {
                    self.expect(1, 0x2000_0100)?;
                    ImageOp::GlobalAverage(self.reciprocal(self.u(11))?)
                }
                _ => return Err(self.error(10, "unsupported pooling operation")),
            }
        };
        let global = matches!(fnc, ImageOp::GlobalAverage(_));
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
            let total = if global { self.high(94 + b) } else { channels };
            self.ensure(94 + b, total >= channels && total.is_multiple_of(LANES), "invalid pooled channel span")?;
            self.expect(94 + b, total << 16 | channels)?;
            let (mut input_h, mut input_w) = (self.low(97 + b), self.high(98 + b));
            self.ensure(98 + b, input_h > 0 && input_w > 0, "invalid pool/resize input shape")?;
            self.expect(98 + b, input_w << 16 | if global { 0 } else { channels })?;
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
            } else if global {
                self.expect(95 + b, 0x1_0001)?;
                self.expect(11, input_h * input_w)?;
                self.expect(100 + b, 0)?;
                self.expect(101 + b, 0x21)?;
                self.ensure(
                    103 + b,
                    self.raw(134 + b) == 0 || self.raw(103 + b) == 0,
                    "global average loads its image to the start of a bank",
                )?;
                (kernel, stride) = (0, 1);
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
            self.one_of(
                125 + b,
                if !global {
                    &[1]
                } else if self.raw(134 + b) == 0 {
                    &[5]
                } else {
                    &[1, 5]
                },
            )?;
            let input_bytes = channels * input_h * input_w;
            let mut source = self.bank(120 + b, input, input_bytes)?;
            if global {
                let offset = self.u(103 + b);
                let pixels = input_h * input_w;
                self.ensure(
                    103 + b,
                    offset.is_multiple_of(pixels) && offset / pixels <= (total - channels) / LANES,
                    "invalid global average channel offset",
                )?;
                source += offset * LANES;
                self.extent(103 + b, source, input_bytes, SRAM_BYTES, "SRAM pool input")?;
            }
            pes.push(ImagePe {
                source,
                dest: self.bank(120 + b, output, channels * px)?,
                channels,
                window: Window {
                    input_h,
                    input_w,
                    out_h,
                    out_w,
                    kernel: [kernel; 2],
                    stride: [stride; 2],
                    dilation: 1,
                    padding,
                    pad_code: (pad >> 24) as i8,
                },
            });
        }
        for (i, pe) in pes.iter().enumerate() {
            let dest = (pe.dest, pe.channels * pe.window.pixels());
            for other in &pes {
                self.ensure(
                    120 + i * PE1,
                    disjoint(dest, (other.source, other.channels * other.window.input_pixels())),
                    "pool/resize result overlaps an input",
                )?;
            }
            for prior in &pes[..i] {
                self.ensure(
                    120 + i * PE1,
                    disjoint(dest, (prior.dest, prior.channels * prior.window.pixels())),
                    "pool/resize results overlap",
                )?;
            }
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

fn unit_transpose(source: usize, dest: usize, rows: usize, cols: usize, kind: Kind) -> Vec<SramCopy> {
    if rows == 1 || cols == 1 {
        let bytes = rows * cols * UNIT;
        return vec![SramCopy { word: 120, source, source_stride: bytes, dest, dest_stride: bytes, blocks: 1, bytes, kind: Some(kind) }];
    }
    (0..cols)
        .map(|c| SramCopy {
            word: 120,
            source: source + c * UNIT,
            source_stride: cols * UNIT,
            dest: dest + c * rows * UNIT,
            dest_stride: UNIT,
            blocks: rows,
            bytes: UNIT,
            kind: Some(kind),
        })
        .collect()
}

impl Step {
    pub(crate) fn bind_split_prefetch(&mut self, next: &Self) -> Result<()> {
        let Compute::Sram(ops) = &next.compute else { return Ok(()) };
        let [a, b] = ops.as_slice() else { return Ok(()) };
        if let Compute::CompactPair { vectors, .. } = &self.compute {
            let [full, short] = vectors;
            let (crate::sram::Op::Reduce { width, max: true }, crate::sram::Op::Reduce { width: other, max: true }) = (&a.op, &b.op) else {
                return Ok(());
            };
            let row = width.next_multiple_of(16);
            if width == other
                && a.count == b.count
                && a.src == full.dest
                && b.src == short.dest
                && full.count == a.count
                && short.count + row == b.count
            {
                let at = short.dest + 4 * short.count;
                let tail = (at, 4 * row);
                if at + 4 * row > SRAM_BYTES
                    || self.writes().iter().any(|&area| !disjoint(tail, area))
                    || self.stores.iter().flat_map(Transfer::sram_segments).any(|area| !disjoint(tail, area))
                {
                    return Err(Error::Command {
                        command: self.index,
                        word: 205,
                        reason: "short compaction padding exceeds SRAM or overlaps a write".into(),
                    });
                }
                if let Compute::CompactPair { padding, .. } = &mut self.compute {
                    *padding = 4 * row;
                }
            }
            return Ok(());
        }
        let crate::sram::Op::Reduce { width, max: false } = b.op else { return Ok(()) };
        let row_bytes = 4 * width.next_multiple_of(16);
        let capacity = 4 * b.count;
        if a.count != b.count || !matches!(a.op, crate::sram::Op::Reduce { width: n, max: false } if n == width) {
            return Ok(());
        }
        let input = |l: &Transfer, word, src| matches!(l.region, Region::Output) && l.count == 1 && l.word == word && l.sram == src;
        let Some(full) = self.loads.iter().find(|l| input(l, 134, a.src) && l.bytes == capacity) else { return Ok(()) };
        let Some(short) = self.loads.iter().position(|l| input(l, 219, b.src) && l.bytes + row_bytes == capacity) else { return Ok(()) };
        let error = |word, reason: &str| Error::Command { command: self.index, word, reason: reason.into() };
        if self.loads.len() != 2 || full.dram + full.bytes != self.loads[short].dram {
            return Err(error(221, "split sum prefetch needs contiguous OUTPUT rows"));
        }
        let at = b.src + self.loads[short].bytes;
        if at + row_bytes > SRAM_BYTES || self.writes().iter().any(|&area| !disjoint((at, row_bytes), area)) {
            return Err(error(223, "split sum padding exceeds SRAM or overlaps a write"));
        }
        // The following sums describe one more PE1 row than this pair of loads supplies.
        // Later stores and copies in the driving streams consume only the loaded rows.
        self.loads[short].kind = Some(Kind::F32);
        self.loads[short].padding = row_bytes;
        Ok(())
    }

    /// SRAM that the loads, fetches and results of this command overwrite, as (start, length).
    pub(crate) fn writes(&self) -> Vec<(usize, usize)> {
        let mut areas: Vec<_> = self.loads.iter().flat_map(Transfer::load_segments).collect();
        areas.extend(self.fetches.iter().map(|f| (f.dest, f.len)));
        areas.extend(self.results());
        if let Compute::Walk(walk) = &self.compute {
            areas.extend(walk.result.gaps().into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (from, to - from)));
        }
        areas
    }

    fn results(&self) -> Vec<(usize, usize)> {
        let size = |kind: Kind| if kind == Kind::F32 { 4 } else { 1 };
        let mut areas = Vec::new();
        match &self.compute {
            Compute::Convert(c) => {
                let (bytes, stride, blocks) = c.result_layout();
                areas.extend(segments(c.dest, stride, blocks, bytes));
            }
            Compute::Vector(v) => areas.push((v.dest, v.count * size(v.output_kind))),
            Compute::CompactPair { vectors, .. } => areas.extend(vectors.iter().map(|v| (v.dest, v.count * 4))),
            Compute::Transpose(t) => areas.push((t.dest, t.output_bytes())),
            Compute::Copy(copies) => areas.extend(copies.iter().flat_map(|c| c.segments(false))),
            Compute::Sram(ops) => areas.extend(ops.iter().map(|a| (a.dst, 4 * a.output_count()))),
            Compute::Image(i) => areas.extend(i.pes.iter().map(|p| (p.dest, p.channels * p.window.pixels()))),
            Compute::Dot(d) => areas.extend(d.result_segments()),
            Compute::Bytes(spans) => areas.extend(spans.iter().map(|s| (s.dest, s.count))),
            Compute::Pixels(s) => areas.push((s.dest, LANES * s.count)),
            Compute::Blank(at, len) => areas.push((*at, *len)),
            Compute::Patches(pes) => areas.extend(pes.iter().map(|p| (p.dest, p.patch_bytes()))),
            Compute::Walk(w) => areas.extend(w.result.segments()),
            Compute::None => {}
        }
        areas
    }
}

fn softmax_width(width: usize) -> bool {
    matches!(width, 189 | 784 | 1200 | 1500)
}

pub(crate) fn check_softmax(steps: &[Step], commands: &[Command]) -> Result<()> {
    use crate::sram::Op::{Multiply, Reduce, Square, Subtract, Table};

    let mut i = 0;
    while let Some(step) = steps.get(i) {
        let error = |word, reason: &str| Error::Command { command: i, word, reason: reason.into() };
        let Compute::CompactPair { vectors, .. } = &step.compute else {
            if let Compute::Sram(ops) = &step.compute
                && ops.iter().any(|a| {
                    matches!(a.op, Reduce { width, .. } if softmax_width(width))
                        || a.layout.as_ref().is_some_and(|r| softmax_width(r.width))
                })
            {
                return Err(error(13, "softmax operation outside a paired softmax sequence"));
            }
            i += 1;
            continue;
        };
        // A nine-element softmax shares the compact pitch of a plain 16-lane copy.
        let narrow_softmax = commands
            .get(i + 1)
            .is_some_and(|next| next.high(2) == commands[i].high(2) && next.get(121) == 0x0500_0901 && next.get(206) == 0x0500_0901);
        if !narrow_softmax && vectors.iter().all(|v| v.rows.as_ref().is_some_and(|r| r.width == 16)) {
            i += 1;
            continue;
        }
        let squares = if commands.get(i + 4).is_some_and(|c| c.get(13) == 0xa0) { 3 } else { 0 };
        let refine = squares != 0 && commands.get(i + 6 + squares).is_some_and(|c| c.get(75) == 0);
        let end = i + 7 + squares + if refine { 2 } else { 0 };
        let Some(stages) = steps.get(i + 1..end) else {
            return Err(error(83, "paired softmax sequence is incomplete"));
        };
        if commands[i + 1..end].iter().any(|c| c.high(2) != commands[i].high(2)) {
            return Err(error(2, "paired softmax stages disagree on the layer"));
        }
        for (pe, compact) in vectors.iter().enumerate() {
            let op = |j: usize| match &stages[j].compute {
                Compute::Sram(ops) if ops.len() == 2 => ops.get(pe),
                _ => None,
            };
            let ops = [0, 1, 2, 3 + squares, 4 + squares, stages.len() - 1].map(op);
            let [Some(max), Some(sub), Some(exp), Some(sum), Some(recip), Some(mul)] = ops else {
                return Err(error(83 + pe * PE1, "paired softmax needs both PEs at every stage"));
            };
            let Reduce { width, max: true } = max.op else {
                return Err(error(121 + pe * PE1, "paired softmax starts with a maximum"));
            };
            let pitch = width.next_multiple_of(16);
            let short = pe == 1 && compact.count + pitch == max.count;
            let geometry = (softmax_width(width) || narrow_softmax && width == 9)
                && commands[i + 1].get(121) == commands[i + 1].get(206)
                && commands[i + 1].get(122) == commands[i + 1].get(207)
                && compact.rows.as_ref().is_some_and(|r| r.width == pitch)
                && (compact.count == max.count || short)
                && [sub.count, exp.count, sum.count] == [max.count; 3]
                && recip.count == sum.output_count()
                && mul.count == compact.count;
            if !geometry {
                return Err(error(85 + pe * PE1, "paired softmax stages disagree on the row width or count"));
            }
            let layout = |r: &VectorRows, output_pitch, probabilities| {
                r.width == width && r.input_pitch == pitch && r.output_pitch == output_pitch && r.probabilities == probabilities
            };
            if !matches!(sub.op, Subtract)
                || !sub.layout.as_ref().is_some_and(|r| layout(r, pitch, false))
                || !matches!(exp.op, Table { shifts: None, .. })
                || !matches!(sum.op, Reduce { width: w, max: false } if w == width)
                || !matches!(recip.op, Table { shifts: Some([4, 4, -4, -4]), .. })
                || !matches!(mul.op, Multiply)
                || !mul.layout.as_ref().is_some_and(|r| layout(r, pitch.next_multiple_of(64), true))
            {
                return Err(error(13, "paired softmax stages disagree on the operation or layout"));
            }
            let mut num = exp.dst;
            for stage in 3..3 + squares {
                let Some(sq) = op(stage) else {
                    return Err(error(13, "paired softmax square needs both PEs"));
                };
                if !matches!(width, 784 | 1200) || !matches!(sq.op, Square) || sq.src != num || sq.count != max.count {
                    return Err(error(13, "invalid paired softmax square"));
                }
                num = sq.dst;
            }
            let mut inverse = recip.dst;
            if refine {
                let (Some(product), Some(update)) = (op(5 + squares), op(6 + squares)) else {
                    return Err(error(13, "paired reciprocal refinement needs both PEs"));
                };
                let valid = |alu: &crate::sram::Alu, src, scale, bias| {
                    matches!(alu.op, Multiply)
                        && alu.count == recip.count
                        && alu.layout.is_none()
                        && alu.repeat == alu.count
                        && alu.src == src
                        && alu.rhs == Some(recip.dst)
                        && (alu.scale, alu.bias, alu.other) == (scale, bias, 1.)
                };
                if !valid(product, sum.dst, 1., 0.) || !valid(update, product.dst, -1., 2.) || [product.dst, update.dst].contains(&num) {
                    return Err(error(13, "invalid paired reciprocal refinement"));
                }
                inverse = update.dst;
            }
            if [max.src, sub.src, exp.src, sum.src, recip.src, mul.src] != [compact.dest, max.src, sub.dst, num, sum.dst, num]
                || sub.rhs != Some(max.dst)
                || mul.rhs != Some(inverse)
            {
                return Err(error(120 + pe * PE1, "paired softmax stages disagree on operand banks"));
            }
        }
        let one = 1f32.to_bits();
        for (stage, factor) in [(2, one), (3, 0), (5 + squares, 0), (stages.len(), one)] {
            let words = &commands[i + stage];
            if words.get(17) != one || words.get(18) != 0 || words.get(21) != factor {
                return Err(Error::Command { command: i + stage, word: 17, reason: "paired softmax stages take unit factors".into() });
            }
        }
        if stages.iter().any(|stage| !stage.fetches.is_empty()) {
            return Err(error(130, "paired softmax uses resident operands"));
        }
        i = end;
    }
    Ok(())
}

pub(crate) fn check_transpose_stores(steps: &[Step], commands: &[Command]) -> Result<()> {
    let mut index = 0;
    while let Some(step) = steps.get(index) {
        let Compute::Transpose(t) = &step.compute else {
            index += 1;
            continue;
        };
        if t.assembled_rows == LANES {
            index += 1;
            continue;
        }
        let error = |command, word, reason: &str| Error::Command { command, word, reason: reason.into() };
        let tiles = t.assembled_rows / LANES;
        let Some(first) = index.checked_sub(1).and_then(|i| steps.get(i)) else {
            return Err(error(index, 94, "transpose assembly has no first tile"));
        };
        let Some(run) = steps.get(index..index + tiles) else {
            return Err(error(index, 94, "transpose assembly exceeds the command stream"));
        };
        if !first.stores.is_empty() {
            return Err(error(index, 94, "transpose assembly must start before its first store"));
        }
        let mut end = None;
        for (n, (previous, current)) in std::iter::once(first).chain(run).zip(run).enumerate() {
            let i = current.index;
            let last = n + 1 == tiles;
            let Compute::Transpose(p) = &previous.compute else {
                return Err(error(i, 94, "transpose assembly is missing a tile"));
            };
            let matching_tile = p.kind == Kind::I8 && p.columns == t.columns && p.groups == t.groups && (1..=LANES).contains(&p.rows);
            if !matching_tile
                || !last && p.rows != LANES
                || commands[i].high(2) != commands[previous.index].high(2)
                || commands[i].high(94) as usize != t.assembled_rows
                || last && current.kind != "store-int8"
            {
                return Err(error(i, 94, "transpose assembly height or tile sequence disagrees"));
            }
            let [store] = current.stores.as_slice() else {
                return Err(error(i, 139, "transpose assembly stores one earlier tile"));
            };
            if store.word != 139 || store.count != 1 || store.sram != p.dest || store.bytes != p.output_bytes() {
                return Err(error(i, 139, "transpose store differs from the earlier tile"));
            }
            if end.is_some_and(|end| store.dram != end) {
                return Err(error(i, 141, "transpose assembly stores must be contiguous"));
            }
            end = Some(store.dram + store.bytes);
        }
        index += tiles;
    }
    Ok(())
}

pub(crate) fn check_shifted_mac_tiles(steps: &[Step], commands: &[Command]) -> Result<()> {
    for (i, step) in steps.iter().enumerate() {
        let Compute::Dot(dot) = &step.compute else { continue };
        if dot.kind != Kind::I8 {
            continue;
        }
        for pe in &dot.pes {
            let Some(pitch) = pe.out_stride else { continue };
            if pe.loose_result.is_some() || commands[i].get(104 + pe.base) as usize % pitch + pe.pixels() <= pitch {
                continue;
            }
            let neighbor = |index: usize| match &steps[index].compute {
                Compute::Dot(other) if other.layer == dot.layer && other.kind == Kind::I8 => other.pes.iter().find(|p| {
                    p.base == pe.base
                        && p.out_stride == Some(pitch)
                        && p.outputs == pe.outputs
                        && p.scale_pos == pe.scale_pos
                        && p.scale_mem == pe.scale_mem
                        && p.window.kernel == [1, 1]
                        && commands[index].get(125 + p.base) & 4 != 0
                }),
                _ => None,
            };
            let extent = pitch * UNIT;
            let mut first = pe.dest;
            let mut end = pe.dest + pe.pixels() * UNIT;
            for index in (0..i).rev() {
                let Some(p) = neighbor(index).filter(|p| p.dest + p.pixels() * UNIT == first && end - p.dest <= extent) else {
                    break;
                };
                first = p.dest;
            }
            for index in i + 1..steps.len() {
                let Some(p) = neighbor(index).filter(|p| p.dest == end && end - first + p.pixels() * UNIT <= extent) else {
                    break;
                };
                end += p.pixels() * UNIT;
            }
            if end - first != extent {
                return Err(Error::Command {
                    command: i,
                    word: 104 + pe.base,
                    reason: "result crosses a bank-relative block without a complete tile at the shifted pitch".into(),
                });
            }
        }
    }
    Ok(())
}

/// Check the tiles whose input or result starts at a place that their own command does not explain.
///
/// DX-COM splits an image into rows for several commands. The addresses count from a bank, but the image can
/// start in an earlier one, so an offset need not be a multiple of the row width. The other tiles of the layer
/// then have to supply the image: a result continues the earlier tiles until they fill the block, and an input
/// lies whole rows away from the regular input of another tile.
pub(crate) fn check_loose_tiles(steps: &[Step]) -> Result<()> {
    let tile = |index: usize, layer: usize, base: usize| match steps.get(index).map(|s| &s.compute) {
        Some(Compute::Dot(d)) if d.layer == layer && d.kind == Kind::I8 => d.pes.iter().find(|p| p.base == base),
        _ => None,
    };
    let near = |i: usize| i.saturating_sub(TILES)..(i + TILES).min(steps.len());
    for (i, step) in steps.iter().enumerate() {
        let Compute::Dot(dot) = &step.compute else { continue };
        for pe in &dot.pes {
            let error = |(word, reason): (usize, &str)| Error::Command { command: i, word, reason: reason.into() };
            if let Some(cause) = pe.loose_result {
                let run = |p: &Pe| (p.dest, p.dest + p.pixels() * UNIT);
                let same = |p: &Pe| p.out_stride == pe.out_stride && p.outputs == pe.outputs && p.window.out_w == pe.window.out_w;
                let (mut first, mut end) = run(pe);
                let extent = pe.out_stride.map_or(0, |pitch| pitch * UNIT);
                for index in (0..i).rev() {
                    let Some(p) = tile(index, dot.layer, pe.base).filter(|p| same(p) && run(p).1 == first && end - first < extent) else {
                        break;
                    };
                    first = p.dest;
                }
                for index in i + 1..steps.len() {
                    let Some(p) = tile(index, dot.layer, pe.base).filter(|p| same(p) && p.dest == end && end - first < extent) else {
                        break;
                    };
                    end = run(p).1;
                }
                if end - first != extent {
                    return Err(error(cause));
                }
            }
            if let Some(cause) = pe.loose_input {
                let row = pe.window.input_w * LANES;
                let explained = near(i).filter(|&index| index != i).filter_map(|index| tile(index, dot.layer, pe.base)).any(|p| {
                    p.loose_input.is_none_or(|(word, _)| word == 101 + p.base)
                        && p.window.input_w == pe.window.input_w
                        && p.channels == pe.channels
                        && p.source != pe.source
                        && p.source.abs_diff(pe.source).is_multiple_of(row)
                        && (pe.channels <= LANES || p.in_stride.abs_diff(pe.in_stride).is_multiple_of(pe.window.input_w))
                });
                if !explained {
                    return Err(error(cause));
                }
            }
        }
    }
    Ok(())
}

/// Commands before and after a tile among which the other tiles of its layer are sought.
const TILES: usize = 64;

fn validate_transfers(w: &Words, step: &Step) -> Result<()> {
    let mut results = step.results();
    results.sort_unstable();
    for (i, load) in step.loads.iter().enumerate() {
        w.ensure(
            load.word,
            step.loads[..i].iter().all(|other| disjoint_segments(load.load_segments(), other.load_segments())),
            "load or fetch destinations overlap",
        )?;
        w.ensure(load.word, disjoint_segments(load.load_segments(), results.iter().copied()), "load or fetch overlaps a result")?;
    }
    for (i, fetch) in step.fetches.iter().enumerate() {
        let area = (fetch.dest, fetch.len);
        w.ensure(
            fetch.word + 3,
            step.fetches[..i].iter().all(|other| disjoint(area, (other.dest, other.len)))
                && step.loads.iter().all(|load| disjoint_segments(load.load_segments(), [area].into_iter())),
            "load or fetch destinations overlap",
        )?;
        w.ensure(fetch.word + 3, results.iter().all(|&result| disjoint(area, result)), "load or fetch overlaps a result")?;
    }
    if let Compute::Dot(dot) = &step.compute {
        for f in &step.fetches {
            let area = (f.dest, f.len);
            w.ensure(
                f.word + 3,
                dot.pes.iter().all(|p| p.input_segments().chain(p.residual_segments()).all(|input| disjoint(area, input))),
                "weight fetch overlaps a convolution operand",
            )?;
        }
    }
    if let [a, b] = step.fetches.as_slice() {
        w.ensure(210, a.bits == b.bits, "different packed widths in one command are unsupported")?;
    }
    let written = step.writes();
    for (i, store) in step.stores.iter().enumerate() {
        // Embedded stores read earlier tiles. The recordings have no store over a current SRAM write.
        w.ensure(
            store.word + 4,
            store.sram_segments().all(|a| written.iter().all(|&b| disjoint(a, b))),
            "the stored result and the SRAM this command writes overlap",
        )?;
        w.ensure(
            store.word + 2,
            step.stores[..i].iter().all(|other| disjoint_segments(store.dram_segments(), other.dram_segments())),
            "OUTPUT stores overlap",
        )?;
        w.ensure(
            store.word + 2,
            step.loads
                .iter()
                .filter(|t| matches!(t.region, Region::Output))
                .all(|load| disjoint_segments(store.dram_segments(), load.dram_segments())),
            "OUTPUT store overlaps a load",
        )?;
    }
    Ok(())
}

fn fixed_affine_mac(mode: u32, op: u32) -> bool {
    matches!((mode, op), (0x2000_0800, 0x1088) | (0x2000_0200, 0x1189) | (0x2100_2000, 0x589))
}

fn wide_fp32_matrix(mode: u32, op: u32) -> bool {
    op == 0x80 && matches!(mode, 0x2040_2000 | 0x2080_2200 | 0x2000_0200)
}

fn wide_tensor_matrix(kind: Kind, mode: u32, op: u32, inputs: usize, outputs: usize) -> bool {
    match kind {
        Kind::F32 => wide_fp32_matrix(mode, op),
        Kind::I8 => op == 0x188 && (mode == 0x2000_0200 || mode == 0x2100_2000 && (inputs > LANES || outputs > LANES)),
        _ => false,
    }
}

fn start(index: usize) -> Step {
    Step {
        index,
        fields: Vec::new(),
        kind: "",
        loads: Vec::new(),
        stores: Vec::new(),
        fetches: Vec::new(),
        prefixes: Vec::new(),
        compute: Compute::None,
    }
}

/// Check the transfers of a step, and that every nonzero word of its command has a meaning.
fn finish(w: &Words, mut step: Step) -> Result<Step> {
    validate_transfers(w, &step)?;
    for (word, value) in w.cmd.nonzero() {
        if !w.used[word].get() {
            return Err(w.error(word, format!("unsupported word value {value:#x} for {}", step.kind)));
        }
    }
    step.fields = (0..CHECKSUM_WORD).filter(|&word| w.used[word].get()).collect();
    Ok(step)
}

/// Decode a command by the forms that recordings cover, else by its loops if it is elementwise.
pub(crate) fn decode(index: usize, cmd: &Command, next: Option<&Command>, limits: &Limits) -> Result<Step> {
    recorded(index, cmd, next, limits).or_else(|error| {
        let other = if cmd.get(0) == 0 { input_prefetch(index, cmd, next, limits) } else { walk::decode(index, cmd, limits) };
        other.and_then(Result::ok).ok_or(error)
    })
}

/// Decode a command without the general walks and without the other tiles of its layer.
#[cfg(test)]
pub(crate) fn decode_alone(index: usize, cmd: &Command, next: Option<&Command>, limits: &Limits) -> Result<Step> {
    let step = recorded(index, cmd, next, limits)?;
    check_loose_tiles(std::slice::from_ref(&step))?;
    Ok(step)
}

/// Decode a tensor prefetch from INPUT or a blocked probability gather. The tensors keep their kinds.
fn input_prefetch(index: usize, cmd: &Command, next: Option<&Command>, limits: &Limits) -> Option<Result<Step>> {
    let from_input = |b: usize| cmd.get(134 + b) >> 28 == 4 || cmd.get(126 + b) >> 16 == 0x101;
    // A vision probability plane is packed by gathering one 64-byte
    // column block per row and storing those exact bytes contiguously.
    let rows = cmd.high(134) & 0xfff;
    let column = matches!(rows, 784 | 1200)
        && cmd.high(134) == 0xc000 | rows
        && cmd.low(134) == 1
        && cmd.get(135) == rows.div_ceil(64)
        && cmd.get(137) == 1
        && next.is_some_and(|c| c.get(0) == CLS_STORE_INPUT && c.get(139) == 0x4001_0000 | rows && c.get(143) == cmd.get(138));
    if !column && ![0, PE1].into_iter().any(from_input) {
        return None;
    }
    let w = Words::new(index, cmd, None, limits);
    let mut step = start(index);
    step.kind = if column { "prefetch-output" } else { "prefetch-input" };
    Some((|| {
        w.header()?;
        w.expect(0, 0)?;
        w.no_banks()?;
        for b in [0, PE1] {
            w.expect(125 + b, if w.raw(130 + b) == 0 { 0 } else { 0x40 })?;
            if let Some(mut fetch) = w.fetch(b, false)? {
                // an FP32 constant that the next command stores together with its neighbors
                let end = (fetch.dest + fetch.len) / UNIT;
                let stored = |n: &Command| {
                    let at = (n.get(143) as usize).wrapping_sub(SRAM_BASE);
                    n.get(0) == CLS_STORE
                        && n.high(139) == 0x4001
                        && at <= fetch.dest / UNIT
                        && end <= at.saturating_add(n.low(139) as usize)
                };
                w.ensure(130 + b, next.is_some_and(stored), "no command stores the constant beside an input load")?;
                fetch.float = true;
                step.fetches.push(fetch);
            }
            if w.raw(134 + b) != 0 {
                let (cls, units, pitch) = (w.high(134 + b), w.low(134 + b), w.u(137 + b));
                let region = match cls >> 12 {
                    4 => Region::Input,
                    0xc => Region::Output,
                    _ => return Err(w.error(134 + b, format!("unsupported main load descriptor {cls:#x}"))),
                };
                w.ensure(137 + b, pitch >= units, "SRAM blocks of a padded load overlap")?;
                let load = w.transfer(134 + b, region, cls & 0xfff, units, (138 + b, pitch), Kind::I8)?;
                w.extent(138 + b, load.sram, load.load_extent(), SRAM_BYTES, "padded SRAM load")?;
                step.loads.push(load);
            }
            if w.raw(126 + b) != 0 {
                let (cls, units) = (w.high(126 + b), w.low(126 + b));
                let region = match cls {
                    0x101 => Region::Input,
                    0x301 => Region::Output,
                    _ => return Err(w.error(126 + b, "unsupported second operand load descriptor")),
                };
                step.loads.push(w.transfer(126 + b, region, 1, units, (129 + b, units), Kind::I8)?);
            }
        }
        step.loads.iter_mut().for_each(|load| load.kind = None);
        finish(&w, step)
    })())
}

/// Decode a command by the forms that recordings cover and their direct relatives.
fn recorded(index: usize, cmd: &Command, next: Option<&Command>, limits: &Limits) -> Result<Step> {
    let w = Words::new(index, cmd, next, limits);
    w.header()?;
    if let Some(reason) = dxcc_target::m1a_check::unsupported_row_linear(cmd) {
        return Err(w.error(1, reason));
    }
    let class = w.word(0);
    let mut step = start(index);
    let output_kind;
    match class {
        CLS_STORE_INPUT | CLS_STORE => {
            w.no_banks()?;
            step.kind = if class == CLS_STORE_INPUT { "store-int8" } else { "store-float32" };
            output_kind = if class == CLS_STORE_INPUT { Kind::I8 } else { Kind::F32 };
            for b in [0, PE1] {
                let align = if output_kind == Kind::I8 { LANES } else { 16 };
                w.ensure(94 + b, w.low(94 + b) == 0 && w.high(94 + b).is_multiple_of(align), "invalid store channel descriptor")?;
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
                    disjoint_segments(c.segments(false), a.segments(true))
                        && disjoint_segments(c.segments(false), a.segments(false))
                        && disjoint_segments(c.segments(true), a.segments(false))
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
        0 if (0xc002..=0xcfff).contains(&(w.raw(134) >> 16)) && w.raw(137) != w.raw(134) & 0xffff => {
            w.no_banks()?;
            step.kind = "prefetch-padded-int8";
            output_kind = Kind::I8;
            step.loads.push(w.padded_int8_prefetch()?);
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
            let tensor_rows = [0, PE1].into_iter().all(|b| {
                matches!(w.raw(134 + b) >> 16, 0 | 0xc001) && matches!(w.raw(126 + b) >> 16, 0 | 0x101 | 0x301) && w.raw(130 + b) == 0
            }) && w.raw(144) == 0
                && w.raw(150) == 0
                && [126, 134, 211, 219].into_iter().any(|word| w.raw(word) != 0);
            for b in [0, PE1] {
                w.one_of(125 + b, &[0, 0x40])?;
                let kind = if vector || tensor_rows { Kind::F32 } else { Kind::I8 };
                step.loads.extend(w.main_load(134 + b, kind)?);
                step.loads.extend(w.second_load(126 + b, kind)?);
                if let Some(mut fetch) = w.fetch(b, false)? {
                    // The final driving concatenation appends FP32 WEIGHT data to disjoint OUTPUT slices.
                    if !fetch.dest.is_multiple_of(BANK_BYTES)
                        && w.raw(126 + b) >> 16 == 0x301
                        && w.raw(134 + b) >> 16 == 0xc001
                        && w.raw(144) == 0
                        && w.raw(150) == 0
                    {
                        w.expect(125 + b, 0x40)?;
                        let secondary = step
                            .loads
                            .iter()
                            .find(|l| l.word == 126 + b)
                            .ok_or_else(|| w.error(126 + b, "missing secondary concatenation load"))?;
                        let main = step
                            .loads
                            .iter()
                            .find(|l| l.word == 134 + b)
                            .ok_or_else(|| w.error(134 + b, "missing main concatenation load"))?;
                        w.ensure(129 + b, secondary.sram.is_multiple_of(BANK_BYTES), "concatenation must start at a bank")?;
                        w.ensure(
                            133 + b,
                            secondary.sram + secondary.total() <= main.sram && main.sram + main.total() <= fetch.dest,
                            "concatenation slices or constant are out of order",
                        )?;
                        fetch.float = true;
                    }
                    // FP32 constants that the next command stores and later ones copy inside SRAM
                    fetch.float |= next.is_some_and(|n| {
                        n.get(0) == CLS_STORE
                            && n.high(139) == 0x4001
                            && n.low(139) as usize * UNIT == fetch.len
                            && n.get(143) as usize == SRAM_BASE + fetch.dest / UNIT
                    });
                    step.fetches.push(fetch);
                }
            }
            step.prefixes.extend(w.prefix(144)?);
            step.prefixes.extend(w.prefix(150)?);
            if vector {
                step.kind = "prefetch-vector";
                w.ensure(134, step.loads.iter().all(|l| l.count == 1 && l.bytes <= BANK_BYTES), "invalid vector prefetch")?;
            }
            if tensor_rows {
                step.kind = "prefetch-output";
                w.expect(125, 0)?;
                w.expect(210, 0)?;
            }
            for transfer in &mut step.loads {
                if matches!(transfer.region, Region::Output) {
                    let fp32 = vector && !tensor_rows || step.fetches.iter().any(|f| f.float && f.word.abs_diff(transfer.word) == 4);
                    transfer.kind = fp32.then_some(Kind::F32);
                }
            }
            w.ensure(
                130,
                vector || tensor_rows || !step.fetches.is_empty() || !step.prefixes.is_empty(),
                "unsupported prefetch without weights or scales",
            )?;
        }
        CLS_INPUT_CONVERT | CLS_ELEMENTWISE | CLS_LINEAR | CLS_CONV_INT8 => {
            let op = w.word(13);
            match (class, op) {
                (CLS_ELEMENTWISE, _) if w.raw(83) == 0 && (w.raw(113) == 0 || op == 0x8080) => {
                    let a = w.alu(op, 0)?;
                    let mut alus = vec![a];
                    if w.raw(205) == NO_BANKS {
                        w.idle_pe1()?;
                    } else {
                        let b = w.alu(op, PE1)?;
                        w.ensure(
                            205,
                            disjoint((alus[0].dst, 4 * alus[0].output_count()), (b.dst, 4 * b.output_count())),
                            "ALU results overlap",
                        )?;
                        alus.push(b);
                    }
                    for a in &alus {
                        for other in &alus {
                            let result = (a.dst, 4 * a.output_count());
                            let apart = disjoint(result, (other.src, other.count * 4))
                                && other.rhs.is_none_or(|at| disjoint(result, (at, other.repeat * 4)));
                            w.ensure(a.word, apart, "ALU result overlaps an operand")?;
                        }
                    }
                    for (i, a) in alus.iter().enumerate() {
                        if matches!(a.op, crate::sram::Op::Reduce { .. })
                            && let Some(load) = w.main_load(134 + i * PE1, Kind::F32)?
                        {
                            w.ensure(
                                138 + i * PE1,
                                load.sram == a.src && load.total() == a.count * 4,
                                "load differs from the operand of a reduction",
                            )?;
                            step.loads.push(load);
                        }
                        if let Some(f) = w.fetch(i * PE1, true)? {
                            let crate::sram::Op::Reduce { width, max: false } = a.op else {
                                return Err(w.error(130 + i * PE1, "only a sum prefetches an FP32 constant"));
                            };
                            w.ensure(
                                131 + i * PE1,
                                f.len == width.next_multiple_of(16) * 4,
                                "FP32 constant differs from the reduction row",
                            )?;
                            let area = (f.dest, f.len);
                            let apart = alus
                                .iter()
                                .all(|a| disjoint(area, (a.src, a.count * 4)) && a.rhs.is_none_or(|at| disjoint(area, (at, a.repeat * 4))));
                            w.ensure(133 + i * PE1, apart, "FP32 constant fetch overlaps an ALU operand")?;
                            step.fetches.push(f);
                        }
                    }
                    step.compute = Compute::Sram(alus);
                    step.kind = "sram-alu";
                    output_kind = Kind::F32;
                }
                (CLS_ELEMENTWISE, 0x80) if w.raw(1) == 0x4000_0000 => {
                    let load = w.main_load(134, Kind::F32)?;
                    output_kind = Kind::F32;
                    if w.raw(205) != NO_BANKS {
                        let other = w.main_load(219, Kind::F32)?;
                        let a = w.compact_vector(0, true, load.as_ref())?;
                        let b = w.compact_vector(PE1, true, other.as_ref())?;
                        w.ensure(205, disjoint((a.dest, a.count * 4), (b.dest, b.count * 4)), "compaction results overlap")?;
                        step.compute = Compute::CompactPair { vectors: [a, b], padding: 0 };
                        step.loads.extend(other);
                    } else {
                        step.compute = Compute::Vector(w.compact_vector(0, false, load.as_ref())?);
                    }
                    step.loads.extend(load);
                    step.kind = if w.raw(83) == 0 { "pad-output-float32" } else { "compact-output" };
                }
                (CLS_LINEAR | CLS_CONV_INT8, 0) if w.raw(4) != 0 => {
                    output_kind = if class == CLS_LINEAR { Kind::F32 } else { Kind::I8 };
                    let (transpose, load) = w.transpose(output_kind)?;
                    step.compute = Compute::Transpose(transpose);
                    step.loads.extend(load);
                    step.kind = if output_kind == Kind::F32 { "transpose-float32" } else { "transpose-int8" };
                }
                (CLS_CONV_INT8, 0x88) if w.raw(83) == 1 || w.raw(83) == 0 && w.raw(113) == 0x4000_0001 && w.raw(95) == 0 => {
                    output_kind = w.copy_units(&mut step)?;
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
                (CLS_INPUT_CONVERT, 0x60_0088 | 0x60_0188 | 0x60_1088) => {
                    let a = w.main_load(134, Kind::F32)?;
                    step.compute = Compute::Convert(w.convert(op, a.as_ref(), None)?);
                    step.loads.extend(a);
                    step.kind = if op == 0x60_1088 { "quantize-vector" } else { "convert-float32-to-int8" };
                    output_kind = Kind::I8;
                }
                (CLS_INPUT_CONVERT, 0x60_6088) if w.raw(130) != 0 => {
                    let f = w.fetch(0, true)?.ok_or_else(|| w.error(130, "missing FP32 constant fetch"))?;
                    step.compute = Compute::Convert(w.convert(op, None, Some(&f))?);
                    step.fetches.push(f);
                    step.kind = "quantize-add-constant";
                    output_kind = Kind::I8;
                }
                (CLS_LINEAR, 0x80) if w.raw(1) == 0x2080_2000 && w.raw(83) != 1 => {
                    let a = w.main_load(134, Kind::I8)?;
                    step.compute = Compute::Convert(w.convert(op, a.as_ref(), None)?);
                    step.loads.extend(a);
                    step.kind = "dequantize-int8-to-float32";
                    output_kind = Kind::F32;
                }
                (CLS_LINEAR, 0x80) if w.raw(1) == 0x2080_2000 => {
                    step.compute = w.blank()?;
                    step.kind = "blank-float32";
                    output_kind = Kind::F32;
                }
                (CLS_CONV_INT8, 0x88 | 0x1088) if op == 0x88 || w.raw(1) == 0x2040_2000 => {
                    let a = w.main_load(134, Kind::I8)?;
                    step.compute = Compute::Convert(w.convert(op, a.as_ref(), None)?);
                    step.loads.extend(a);
                    step.kind = "requantize-int8";
                    output_kind = Kind::I8;
                }
                (CLS_INPUT_CONVERT, 0x60_6088 | 0x60_a088) | (CLS_ELEMENTWISE, 0x80 | 0x1080 | 0x6080 | 0xa080) => {
                    output_kind = if class == CLS_INPUT_CONVERT { Kind::I8 } else { Kind::F32 };
                    let a = w.main_load(134, Kind::F32)?;
                    let b = w.second_load(126, Kind::F32)?;
                    let f = if class == CLS_ELEMENTWISE && matches!(op, 0x6080 | 0xa080) { w.fetch(0, true)? } else { None };
                    step.compute = Compute::Vector(w.vector(op, a.as_ref(), b.as_ref(), f.as_ref())?);
                    step.loads.extend(a);
                    step.loads.extend(b);
                    step.fetches.extend(f);
                    step.kind = match (class, op) {
                        (CLS_INPUT_CONVERT, _) => "quantize-vector",
                        (_, 0x80) => "scale",
                        (_, 0x1080) => "activation-table",
                        (_, 0x6080) if !step.fetches.is_empty() => "add-constant",
                        (_, 0x6080) => "add",
                        (_, 0xa080) if !step.fetches.is_empty() => "multiply-constant",
                        _ => "multiply",
                    };
                }
                (CLS_CONV_INT8, 0 | 0x188) if !matches!(w.raw(1), 0x2100_2000 | 0x2000_0800 | 0x2000_0200) => {
                    output_kind = Kind::I8;
                    let image = w.image(op)?;
                    step.kind = match image.op {
                        ImageOp::MaxPool => "max-pool",
                        ImageOp::AveragePool(_) => "average-pool",
                        ImageOp::GlobalAverage(_) => "global-average-pool",
                        ImageOp::Upsample { .. } => "upsample-nearest-x2",
                    };
                    for (b, pe) in [0, PE1].into_iter().zip(&image.pes) {
                        if let Some(a) = w.main_load(134 + b, Kind::I8)? {
                            w.ensure(
                                138 + b,
                                a.sram == pe.source && a.total() == pe.channels * pe.window.input_pixels(),
                                "transfer differs from the pooling/resize input geometry",
                            )?;
                            for input in &image.pes {
                                let extent = input.channels * input.window.input_pixels();
                                w.ensure(
                                    138 + b,
                                    (a.sram == input.source && extent <= a.total())
                                        || disjoint((a.sram, a.total()), (input.source, extent)),
                                    "pool/resize load overlaps a resident input",
                                )?;
                            }
                            step.loads.push(a);
                        }
                    }
                    step.compute = Compute::Image(image);
                }
                (CLS_LINEAR | CLS_CONV_INT8, f)
                    if f & 0x1_0280 == 0x1_0280
                        || class == CLS_LINEAR && f == 0x280
                        || class == CLS_LINEAR && (f == 0x80 && w.raw(1) == 0x2000_0000 || wide_fp32_matrix(w.raw(1), f))
                        || class == CLS_CONV_INT8
                            && (f == 0x188 && matches!(w.raw(1), 0x2100_2000 | 0x2000_0800 | 0x2000_0200)
                                || fixed_affine_mac(w.raw(1), f)) =>
                {
                    output_kind = if class == CLS_CONV_INT8 { Kind::I8 } else { Kind::F32 };
                    let dot = w.dot(op, output_kind)?;
                    step.kind = if dot.tensor_weights {
                        "tensor-matmul"
                    } else if dot.affine.is_some() {
                        "affine-linear"
                    } else if dot.average.is_some() {
                        "convolution-global-average"
                    } else if dot.pes.iter().any(|pe| pe.window.kernel != [1, 1] || pe.window.out_h != 1 || pe.window.stride != [1, 1]) {
                        if class == CLS_CONV_INT8 { "convolution-int8" } else { "convolution-float32" }
                    } else if class == CLS_CONV_INT8 {
                        "linear-int8"
                    } else {
                        "linear-float32"
                    };
                    w.dot_loads(&dot, &mut step)?;
                    for b in [0, PE1] {
                        if dot.tensor_weights {
                            w.expect(130 + b, 0)?;
                        } else {
                            step.fetches.extend(w.fetch(b, false)?);
                        }
                    }
                    if dot.affine.is_none() {
                        step.prefixes.extend(w.prefix(144)?);
                        if matches!(op & 0x10f, 0xc | 0x10e | 0x10f) {
                            step.prefixes.extend(w.prefix(150)?);
                        }
                    }
                    step.compute = Compute::Dot(dot);
                }
                _ => return Err(w.error(13, format!("unsupported operation {op:#x} for class {class:#x}"))),
            }
        }
        _ => return Err(w.error(0, format!("unsupported command class {class:#x}"))),
    }
    if class != 0 {
        for b in [0, PE1] {
            step.stores.extend(w.store(139 + b, output_kind)?);
        }
        if matches!(class, CLS_STORE | CLS_STORE_INPUT) {
            w.ensure(139, !step.stores.is_empty(), "store has no transfer")?;
        }
    }
    finish(&w, step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_bias_load_leaves_pe1_with_its_own_scales() {
        let mut cmd = Command::default();
        for (word, value) in [
            (0, CLS_CONV_INT8),
            (13, 0x1_028c),
            (144, 0x2002_4004),
            (145, 0x1100_4004),
            (146, 0),
            (147, SCALE_BASES[0]),
            (148, 8),
            (149, SCALE_BASES[0] + BIAS_OFFSET),
            (150, 0x2002_0000),
            (151, 0x1000_4000),
            (152, 4),
            (153, SCALE_BASES[1]),
        ] {
            cmd.set(word, value);
        }
        let limits = Limits::of_one(Kind::F32, 0, None, 0, 12 * UNIT);
        let w = Words::new(0, &cmd, None, &limits);
        let first = w.prefix(144).unwrap().unwrap();
        let second = w.prefix(150).unwrap().unwrap();
        assert_eq!((first.mem, first.scale, first.bias), (0, 0, Some(8 * UNIT)));
        assert_eq!((second.mem, second.scale, second.bias), (1, 4 * UNIT, None));
        cmd.set(154, 8);
        assert!(Words::new(0, &cmd, None, &limits).prefix(150).is_err());
    }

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
        let limits = Limits::of_one(Kind::F32, 0, None, 0, 0);
        let w = Words { index: 0, cmd: &cmd, next: None, used: std::array::from_fn(|_| Cell::new(false)), limits: &limits };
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
