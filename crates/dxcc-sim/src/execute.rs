// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::collections::BTreeMap;

use dxcc_target::m1a::{LANES, UNIT};
use dxcc_target::m1a_pack::unpack_rows;

use crate::decode::walk::{Walk, Walked, Work};
use crate::decode::{
    Activation, Compute, Convert, Dot, Fetch, Function, ImageOp, ImagePe, Kind, PREFIX_CHANNELS, Pe, Prefix, Region, SRAM_BYTES, Step,
    Transfer, Transpose, Vector, Window, disjoint,
};
use crate::metadata::Io;
use crate::sram::Alu;
use crate::{Error, Graph, Program, ProgramOutput, Result, fp24};

fn buffer<T: Clone>(value: T, size: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(size).map_err(|e| Error::Format(format!("cannot allocate {size} elements: {e}")))?;
    v.resize(size, value);
    Ok(v)
}

/// Every lane of a 64-byte unit has a known value.
const KNOWN: u64 = u64::MAX;

/// Memory in 64-byte units. Some lanes hold what an earlier graph left on the card, such as the
/// lanes past the last channel of a narrow image. Those are clear in `lanes` for INT8 codes and
/// NaN for FP32 values, and a command or output that depends on them is refused.
struct Memory {
    bytes: Vec<u8>,
    tags: Vec<Option<Kind>>,
    lanes: Vec<u64>,
    /// Unknown softmax padding that is outside the logical value MAC.
    excluded: BTreeMap<usize, u64>,
}

impl Memory {
    fn new(bytes: usize) -> Result<Self> {
        let units = bytes.div_ceil(UNIT);
        Ok(Self { bytes: buffer(0, bytes)?, tags: buffer(None, units)?, lanes: buffer(KNOWN, units)?, excluded: BTreeMap::new() })
    }

    /// Bytes of one kind and the known lanes of each unit.
    fn read_lanes(&self, at: usize, len: usize, kind: Kind) -> Option<(&[u8], &[u64])> {
        let units = at / UNIT..(at + len).div_ceil(UNIT);
        let same = self.tags.get(units.clone())?.iter().all(|&tag| tag == Some(kind));
        if same { Some((self.bytes.get(at..at + len)?, &self.lanes[units])) } else { None }
    }

    fn read(&self, at: usize, len: usize, kind: Kind) -> Option<&[u8]> {
        self.read_lanes(at, len, kind).filter(|(_, lanes)| lanes.iter().all(|&l| l == KNOWN)).map(|(bytes, _)| bytes)
    }

    fn tensor_kind(&self, at: usize) -> Option<Kind> {
        self.tags.get(at / UNIT).copied().flatten().filter(|k| matches!(k, Kind::F32 | Kind::I8))
    }

    /// A flat output, which can mix FP32 values and INT8 images.
    fn read_words(&self, at: usize, len: usize) -> Option<&[u8]> {
        let tags = self.tags.get(at / UNIT..(at + len).div_ceil(UNIT))?;
        tags.iter().all(|tag| matches!(tag, Some(Kind::F32 | Kind::I8))).then(|| self.bytes.get(at..at + len)).flatten()
    }

    /// Whether every byte of one output word is known.
    fn known_word(&self, at: usize) -> bool {
        match self.tags[at / UNIT] {
            Some(Kind::I8) => (self.lanes[at / UNIT] >> (at % UNIT)) & 0xf == 0xf,
            _ => !f32_at(&self.bytes[at..], 0).is_nan(),
        }
    }

    fn write(&mut self, at: usize, bytes: &[u8], kind: Kind) {
        self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
        let units = at / UNIT..(at + bytes.len()).div_ceil(UNIT);
        self.tags[units.clone()].fill(Some(kind));
        self.lanes[units.clone()].fill(KNOWN);
        self.excluded.extract_if(units, |_, _| true).for_each(drop);
    }

    fn write_lanes(&mut self, at: usize, bytes: &[u8], kind: Kind, lanes: &[u64]) {
        self.write(at, bytes, kind);
        self.lanes[at / UNIT..at / UNIT + lanes.len()].copy_from_slice(lanes);
    }

    fn mark_rgb_padding(&mut self, at: usize, len: usize, width: usize) {
        let active = width * 3;
        let pitch = active.div_ceil(UNIT);
        for unit in self.lanes[at / UNIT..(at + len) / UNIT].iter_mut().skip(pitch - 1).step_by(pitch) {
            *unit &= live_lanes(active % UNIT);
        }
    }

    /// The host sends no codes for the lanes after the last channel of a quantized tensor.
    fn mark_channel_padding(&mut self, io: &Io) {
        let start = io.offset / UNIT + io.channels / LANES * io.pixels;
        let end = (io.offset + io.size) / UNIT;
        self.lanes[start..end].fill(live_lanes(io.channels % LANES));
    }

    fn mark_unknown_input(&mut self, unknown: &[u64]) {
        for (unit, (bytes, &mask)) in self.bytes.chunks_mut(UNIT).zip(unknown).enumerate().filter(|&(_, (_, &mask))| mask != 0) {
            if self.tags[unit] != Some(Kind::F32) {
                self.lanes[unit] &= !mask;
                continue;
            }
            for (i, word) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                if mask >> (i * 4) & 0xf != 0 {
                    *word = f32::NAN.to_le_bytes();
                }
            }
        }
    }

    fn into_output(mut self) -> Result<ProgramOutput> {
        let mut unknown = buffer(0, self.tags.len())?;
        for (unit, (bytes, mask)) in self.bytes.chunks_mut(UNIT).zip(&mut unknown).enumerate() {
            *mask = match self.tags[unit] {
                Some(Kind::F32) => {
                    let excluded = self.excluded.get(&unit).copied().unwrap_or(0);
                    bytes.as_chunks::<4>().0.iter().enumerate().fold(0, |m, (i, &word)| {
                        if f32::from_le_bytes(word).is_nan() || excluded >> i & 1 != 0 { m | (0xf << (4 * i)) } else { m }
                    })
                }
                Some(Kind::I8 | Kind::U8) => !self.lanes[unit],
                _ => KNOWN,
            } & live_lanes(bytes.len());
            if *mask == live_lanes(bytes.len()) {
                bytes.fill(0xff);
                continue;
            }
            let mut pending = *mask;
            while pending != 0 {
                bytes[pending.trailing_zeros() as usize] = 0xff;
                pending &= pending - 1;
            }
        }
        Ok(ProgramOutput { bytes: self.bytes, unknown })
    }

    fn exclusions(&self, at: usize, len: usize) -> impl Iterator<Item = (usize, u64)> + '_ {
        let start = at / UNIT;
        self.excluded.range(start..(at + len).div_ceil(UNIT)).map(move |(&unit, &mask)| (unit - start, mask))
    }
}

fn known(lanes: &[u64], i: usize) -> bool {
    (lanes[i / LANES] >> (i % LANES)) & 1 != 0
}

fn live_lanes(count: usize) -> u64 {
    if count == 0 { 0 } else { KNOWN >> (LANES - count) }
}

fn mark(lanes: &mut [u64], i: usize, known: bool) {
    let bit = 1 << (i % LANES);
    if known { lanes[i / LANES] |= bit } else { lanes[i / LANES] &= !bit }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Coefficient {
    scale: f32,
    layer: usize,
    bias: Option<(f32, usize)>,
}

#[cfg(test)]
impl Coefficient {
    fn loaded(scale: f32, bias: f32, layer: usize) -> Self {
        Self { scale, layer, bias: Some((bias, layer)) }
    }
}

struct Machine<'a> {
    input: Memory,
    output: Memory,
    sram: Memory,
    weights: &'a [u8],
    tiles: BTreeMap<usize, &'a Fetch>,
    vector_padding: BTreeMap<usize, (usize, usize)>,
    store_padding: Option<&'a Walk>,
    /// Scale, bias and the layer that loaded them.
    prefix: [Vec<Option<Coefficient>>; 2],
    /// A table has returned a zero whose exponent wrapped, so later products may overflow.
    wrapped: bool,
    command: usize,
}

fn f32_at(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
}

fn io_at(io: &Io, pixel: usize, channel: usize) -> usize {
    4 * (pixel * io.row + channel)
}

impl Graph {
    pub(crate) fn execute(&self, inputs: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Result<Vec<Vec<f32>>> {
        let m = self.program.execute(&self.weights, |input| {
            for (io, bytes) in self.inputs.iter().zip(inputs) {
                input.write(io.offset, bytes.as_ref(), io.kind);
                if io.quantizer.is_some() {
                    input.mark_channel_padding(io);
                }
                if io.kind == Kind::U8 && io.size != io.elements() {
                    input.mark_rgb_padding(io.offset, io.size, io.shape[2]);
                }
            }
        })?;
        self.outputs.iter().map(|io| m.read_output(io)).collect()
    }
}

impl Program {
    /// Run one encoded INPUT frame using borrowed WEIGHT bytes. Both slices must match the decoded extents.
    ///
    /// Every run starts with an unwritten OUTPUT region, so earlier contents of that memory are unknown to it.
    /// The caller keeps the three regions disjoint. A NaN in FP32 INPUT counts as unknown.
    pub fn run(&self, weights: &[u8], input: &[u8]) -> Result<ProgramOutput> {
        self.run_with_unknown_input(weights, input, &[])
    }

    /// As [`Self::run`], with unknown bytes carried from a previous execution.
    /// The mask is empty or has one word per 64 input bytes, in [`ProgramOutput::unknown`] order.
    pub fn run_with_unknown_input(&self, weights: &[u8], input: &[u8], unknown: &[u64]) -> Result<ProgramOutput> {
        let limits = &self.limits;
        for (name, actual, expected) in [("INPUT", input.len(), limits.input), ("WEIGHT", weights.len(), limits.weights)] {
            if actual != expected {
                return Err(Error::Input(format!("{name} has {actual} bytes, expected {expected}")));
            }
        }
        if !unknown.is_empty() && unknown.len() != input.len().div_ceil(UNIT) {
            return Err(Error::Input("unknown byte mask disagrees with INPUT size".into()));
        }
        let m = self.execute(weights, |memory| {
            for r in &limits.inputs {
                memory.write(r.at, &input[r.at..r.at + r.len], r.kind);
            }
            memory.mark_unknown_input(unknown);
            if let Some(width) = limits.padded_rgb_width {
                memory.mark_rgb_padding(0, input.len(), width);
            }
        })?;
        m.output.into_output()
    }

    fn execute<'a>(&'a self, weights: &'a [u8], fill: impl FnOnce(&mut Memory)) -> Result<Machine<'a>> {
        let mut m = Machine {
            input: Memory::new(self.limits.input)?,
            output: Memory::new(self.limits.output)?,
            sram: Memory::new(SRAM_BYTES)?,
            weights,
            tiles: BTreeMap::new(),
            vector_padding: BTreeMap::new(),
            store_padding: None,
            prefix: std::array::from_fn(|_| vec![None; PREFIX_CHANNELS]),
            wrapped: false,
            command: 0,
        };
        fill(&mut m.input);
        for step in &self.steps {
            m.run(step)?;
        }
        Ok(m)
    }
}

impl<'a> Machine<'a> {
    fn read_output(&self, io: &Io) -> Result<Vec<f32>> {
        // A flat output can pack INT8 images, whose bytes the host reads as FP32 words.
        let (at, size) = (io.offset, io.size);
        let bytes = if io.shape.len() == 2 { self.output.read_words(at, size) } else { self.output.read(at, size, Kind::F32) }
            .ok_or_else(|| self.error(141, format!("graph output {:?} is not fully written at {at:#x}+{size:#x}", io.name)))?;
        let mut out = vec![0.0; io.elements()];
        for p in 0..io.pixels {
            for c in 0..io.channels {
                let word = io_at(io, p, c);
                if !self.output.known_word(at + word) {
                    return Err(self.error(141, format!("no command defines output channel {c} of pixel {p} of {:?}", io.name)));
                }
                out[io.logical_index(p, c)] = f32_at(bytes, word / 4);
            }
        }
        Ok(out)
    }
    fn error(&self, word: usize, reason: impl Into<String>) -> Error {
        Error::Command { command: self.command, word, reason: reason.into() }
    }

    fn sram(&self, at: usize, len: usize, kind: Kind, word: usize) -> Result<&[u8]> {
        self.sram.read(at, len, kind).ok_or_else(|| self.error(word, format!("SRAM {at:#x}+{len:#x} has no complete {kind:?} operand")))
    }

    /// Forget the weight tiles that a write covers.
    fn drop_tiles(&mut self, at: usize, len: usize) {
        self.tiles.retain(|&start, f| start >= at + len || start + f.len <= at);
        self.vector_padding.retain(|&start, &mut (_, end)| start >= at + len || end <= at);
    }

    fn write_sram(&mut self, at: usize, bytes: &[u8], kind: Kind) {
        self.drop_tiles(at, bytes.len());
        self.sram.write(at, bytes, kind);
    }

    fn write_sram_lanes(&mut self, at: usize, bytes: &[u8], kind: Kind, lanes: &[u64]) {
        self.drop_tiles(at, bytes.len());
        self.sram.write_lanes(at, bytes, kind, lanes);
    }

    fn sram_lanes(&self, at: usize, len: usize, kind: Kind, word: usize) -> Result<(&[u8], &[u64])> {
        self.sram
            .read_lanes(at, len, kind)
            .ok_or_else(|| self.error(word, format!("SRAM {at:#x}+{len:#x} has no complete {kind:?} operand")))
    }

    fn run(&mut self, step: &'a Step) -> Result<()> {
        self.command = step.index;
        for st in &step.stores {
            self.store(st)?;
        }
        self.store_padding = None;
        for ld in &step.loads {
            self.load(ld)?;
        }
        for f in &step.fetches {
            let bytes = &self.weights[f.source..f.source + f.len];
            if f.float && (0..f.len / 4).any(|i| !f32_at(bytes, i).is_finite()) {
                return Err(self.error(f.word + 2, "a constant operand is not finite"));
            }
            self.write_sram(f.dest, bytes, if f.float { Kind::F32 } else { Kind::Weight });
            if !f.float {
                self.tiles.insert(f.dest, f);
            }
        }
        for p in &step.prefixes {
            self.load_prefix(p);
        }
        match &step.compute {
            Compute::None => {}
            Compute::Convert(c) => self.convert(c)?,
            Compute::Vector(v) => self.vector(v)?,
            Compute::CompactPair { vectors, padding } => {
                for v in vectors {
                    self.vector(v)?;
                }
                if *padding != 0 {
                    self.pad_vector_operand(vectors[1].dest, vectors[1].count * 4, *padding);
                }
            }
            Compute::Transpose(t) => self.transpose(t)?,
            Compute::Sram(ops) => {
                let out = ops.iter().map(|op| self.alu_result(op)).collect::<Result<Vec<_>>>()?;
                for (op, (values, wrapped)) in ops.iter().zip(out) {
                    self.wrapped |= wrapped;
                    self.write_sram(op.dst, &values.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>(), Kind::F32);
                    if let Some(layout) = op.layout.as_ref().filter(|r| r.probabilities) {
                        let pitch = layout.output_pitch / 16;
                        for row in 0..op.count / layout.input_pitch {
                            for unit in layout.width / 16..pitch {
                                let live = layout.width.saturating_sub(unit * 16);
                                self.sram.excluded.insert(op.dst / UNIT + row * pitch + unit, 0xffff & !live_lanes(live));
                            }
                        }
                    }
                }
            }
            Compute::Image(img) => {
                let out = img.pes.iter().enumerate().map(|(i, pe)| self.image(&img.op, pe, 120 + 85 * i)).collect::<Result<Vec<_>>>()?;
                for (pe, (bytes, lanes)) in img.pes.iter().zip(out) {
                    self.write_sram_lanes(pe.dest, &bytes, Kind::I8, &lanes);
                }
            }
            Compute::Dot(d) => {
                // Both PEs read the current operands before either one writes its result.
                let out = d.pes.iter().map(|pe| self.dot(d, pe)).collect::<Result<Vec<_>>>()?;
                for (pe, (bytes, lanes)) in d.pes.iter().zip(out) {
                    let (len, pitch, _) = pe.result_layout(d.kind, d.average.is_some());
                    for (i, (block, lanes)) in bytes.chunks_exact(len).zip(lanes.chunks_exact(len / UNIT)).enumerate() {
                        self.write_sram_lanes(pe.dest + i * pitch, block, d.kind, lanes);
                    }
                }
            }
            Compute::Bytes(spans) => {
                for s in spans {
                    let (input, lanes) = self.sram_lanes(s.source, s.count, Kind::U8, 120)?;
                    let bytes: Vec<_> = input.iter().map(|b| b ^ 0x80).collect();
                    let lanes = lanes.to_vec();
                    self.write_sram_lanes(s.dest, &bytes, Kind::I8, &lanes);
                }
            }
            Compute::Pixels(s) => {
                let mut out = vec![0; s.count * LANES];
                let codes = self.sram(s.source, 3 * s.count, Kind::I8, 120)?;
                for (to, from) in out.as_chunks_mut::<LANES>().0.iter_mut().zip(codes.as_chunks::<3>().0) {
                    to[..3].copy_from_slice(from);
                }
                self.write_sram_lanes(s.dest, &out, Kind::I8, &vec![(1 << 3) - 1; s.count]);
            }
            Compute::Blank(at, len) => self.write_sram_lanes(*at, &vec![0; *len], Kind::I8, &vec![0; len / UNIT]),
            Compute::Patches(pes) => {
                let out = pes.iter().enumerate().map(|(i, pe)| self.patches(pe, 120 + 85 * i)).collect::<Result<Vec<_>>>()?;
                for (pe, bytes) in pes.iter().zip(out) {
                    let masks: Vec<_> = (0..pe.patch_channels())
                        .step_by(LANES)
                        .flat_map(|ch| vec![live_lanes((pe.patch_channels() - ch).min(LANES)); pe.window.pixels()])
                        .collect();
                    self.write_sram_lanes(pe.dest, &bytes, Kind::I8, &masks);
                }
            }
            Compute::Walk(w) => {
                self.walk(w)?;
                if matches!(w.work, Work::Float) && matches!(w.function, Function::Scale(1.0)) && w.floor.is_none() {
                    self.store_padding = Some(&w.result);
                }
            }
            Compute::Copy(copies) => {
                for c in copies {
                    let kind = c
                        .kind
                        .or_else(|| self.sram.tensor_kind(c.source))
                        .ok_or_else(|| self.error(c.word, "SRAM copy has no typed source"))?;
                    for i in 0..c.blocks {
                        let (block, lanes) = self.sram_lanes(c.source + i * c.source_stride, c.bytes, kind, c.word)?;
                        let (block, lanes) = (block.to_vec(), lanes.to_vec());
                        self.write_sram_lanes(c.dest + i * c.dest_stride, &block, kind, &lanes);
                    }
                }
            }
        }
        Ok(())
    }

    fn load(&mut self, t: &Transfer) -> Result<()> {
        let m = match t.region {
            Region::Input => &self.input,
            Region::Output => &self.output,
        };
        let kind = t.kind.or_else(|| m.tensor_kind(t.dram)).ok_or_else(|| self.error(t.word + 2, "prefetch has no typed source"))?;
        let mut rows = Vec::with_capacity(t.total());
        let mut lanes = Vec::with_capacity(t.total() / UNIT);
        let mut excluded = Vec::new();
        for i in 0..t.count {
            let at = t.dram + i * t.stride;
            let (row, known) = m
                .read_lanes(at, t.bytes, kind)
                .ok_or_else(|| self.error(t.word + 2, format!("no complete {kind:?} operand in {:?} at byte {at:#x}", t.region)))?;
            rows.extend_from_slice(row);
            lanes.extend_from_slice(known);
            let dest = (t.sram + i * t.sram_stride) / UNIT;
            excluded.extend(m.exclusions(at, t.bytes).map(|(unit, mask)| (dest + unit, mask)));
        }
        if t.sram_stride == t.bytes {
            self.write_sram_lanes(t.sram, &rows, kind, &lanes);
        } else {
            let len = t.block_bytes();
            let mut block = if kind == Kind::F32 { f32::NAN.to_le_bytes().repeat(len / 4) } else { vec![0; len] };
            let mut masks = vec![0; len / UNIT];
            for (i, (row, known)) in rows.chunks_exact(t.bytes).zip(lanes.chunks_exact(t.bytes / UNIT)).enumerate() {
                block[..row.len()].copy_from_slice(row);
                masks[..known.len()].copy_from_slice(known);
                self.write_sram_lanes(t.sram + i * t.sram_stride, &block, kind, &masks);
            }
        }
        self.sram.excluded.extend(excluded);
        if t.padding != 0 {
            self.pad_vector_operand(t.sram, t.total(), t.padding);
        }
        Ok(())
    }

    fn pad_vector_operand(&mut self, start: usize, written: usize, padding: usize) {
        let tail = start + written;
        let end = tail + padding;
        self.drop_tiles(tail, padding);
        self.sram.tags[tail / UNIT..end / UNIT].fill(None);
        self.sram.excluded.extract_if(tail / UNIT..end / UNIT, |_, _| true).for_each(drop);
        self.vector_padding.insert(start, (written, end));
    }

    fn store(&mut self, t: &Transfer) -> Result<()> {
        let kind = t.kind.or_else(|| self.sram.tensor_kind(t.sram)).ok_or_else(|| self.error(t.word, "store has no operand type"))?;
        // A contiguous tensor can move unchanged from the preceding raw WEIGHT fetch.
        let source_kind = if matches!(kind, Kind::F32 | Kind::I8)
            && t.sram_stride == t.bytes
            && self.tiles.get(&t.sram).is_some_and(|f| f.bits == 8 && f.partial == 0 && f.len == t.total() && f.command + 1 == self.command)
        {
            Kind::Weight
        } else {
            kind
        };
        // The following flat store can carry FP32 row padding as unknown without changing SRAM.
        let padding = self.store_padding.filter(|w| kind == Kind::F32 && w.has_flat_fp32_store(t));
        let (count, bytes, sram_stride, stride) =
            if padding.is_some() { (t.bytes / UNIT, UNIT, UNIT, UNIT) } else { (t.count, t.bytes, t.sram_stride, t.stride) };
        let unknown = [f32::NAN.to_le_bytes(); UNIT / 4];
        for i in 0..count {
            let at = t.sram + i * sram_stride;
            let (row, lanes) = match self.sram.read_lanes(at, bytes, source_kind) {
                Some(row) => row,
                None if padding.is_some_and(|w| w.is_row_padding(at)) => (unknown.as_flattened(), &[KNOWN][..]),
                None => return Err(self.error(t.word + 4, format!("store reads absent or differently typed SRAM data at {at:#x}"))),
            };
            let dest = t.dram + i * stride;
            self.output.write_lanes(dest, row, kind, lanes);
            self.output.excluded.extend(self.sram.exclusions(at, bytes).map(|(unit, mask)| (dest / UNIT + unit, mask)));
        }
        Ok(())
    }

    fn load_prefix(&mut self, p: &Prefix) {
        let channels = p.len / 4;
        for i in 0..p.count {
            let s = p.scale + i * p.stride;
            for ch in 0..channels {
                let slot = &mut self.prefix[p.mem][i * channels + ch];
                let bias = match p.bias {
                    Some(b) => Some((f32_at(&self.weights[b + i * p.stride..], ch), p.layer)),
                    None => slot.and_then(|old| old.bias),
                };
                *slot = Some(Coefficient { scale: f32_at(&self.weights[s..], ch), layer: p.layer, bias });
            }
        }
    }

    fn convert(&mut self, c: &Convert) -> Result<()> {
        let count = c.pixels * c.pitch;
        if c.output_kind == Kind::F32 {
            let (src, lanes) = self.sram_lanes(c.source, count, Kind::I8, c.source_word)?;
            let mut dst = f32::NAN.to_le_bytes().repeat(count);
            for p in 0..c.pixels {
                for ch in 0..c.valid {
                    let at = (ch / LANES * c.pixels + p) * LANES + ch % LANES;
                    if known(lanes, at) {
                        let value = c.function.eval(f32::from(src[at] as i8), 0.0);
                        if !value.is_finite() {
                            return Err(self.error(13, "dequantization produced a non-finite result"));
                        }
                        let to = (p * c.pitch + ch) * 4;
                        dst[to..to + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
            self.write_sram(c.dest, &dst, Kind::F32);
            return Ok(());
        }
        let constant = c.constant.map(|(at, off)| self.sram(at, 4 * count, Kind::F32, 133).map(|bytes| (bytes, off))).transpose()?;
        let size = if c.input_kind == Kind::I8 { count } else { 4 * count };
        let (src, src_lanes) = self.sram_lanes(c.source, size, c.input_kind, c.source_word)?;
        let mut dst = vec![0; count];
        let mut lanes = vec![0; count / LANES];
        for p in 0..c.pixels {
            for ch in 0..c.valid {
                let at = (ch / LANES * c.pixels + p) * LANES + ch % LANES;
                let x = if c.input_kind == Kind::I8 {
                    if !known(src_lanes, at) {
                        continue;
                    }
                    f32::from(src[at] as i8)
                } else {
                    fp24::truncate(f32_at(src, p * c.pitch + ch))
                };
                if x.is_infinite() {
                    return Err(self.error(13, "no recording covers an infinite operand of a conversion"));
                }
                if x.is_nan() {
                    continue;
                }
                let y = if let Some((b, offset)) = constant {
                    let value = c.function.eval(x, fp24::truncate(f32_at(b, p * c.pitch + ch)));
                    if offset == 0.0 { value } else { fp24::add(value, offset) }
                } else {
                    c.function.eval(x, 0.0)
                };
                if !y.is_finite() {
                    return Err(self.error(13, "a conversion overflows"));
                }
                let to = if c.pixel_major { p * c.pitch + ch } else { at };
                dst[to] = fp24::code(y) as u8;
                mark(&mut lanes, to, true);
            }
        }
        let (bytes, stride, _) = c.result_layout();
        let mut excluded = BTreeMap::new();
        if c.input_kind == Kind::F32 && matches!(c.function, crate::decode::Function::Affine(_, 0.0)) {
            // Zero-offset quantization preserves the logical exclusion. The physical codes
            // stay unknown, including the lanes beyond the quantizer's live channel count.
            for (unit, mask) in self.sram.exclusions(c.source, 4 * count) {
                for lane in (0..16).filter(|&lane| mask & (1 << lane) != 0) {
                    let value = unit * 16 + lane;
                    let (p, ch) = (value / c.pitch, value % c.pitch);
                    let at = if c.pixel_major { value } else { (ch / LANES * c.pixels + p) * LANES + ch % LANES };
                    let phys = c.dest + at / bytes * stride + at % bytes;
                    *excluded.entry(phys / UNIT).or_insert(0) |= 1 << (phys % UNIT);
                }
            }
        }
        for (i, (codes, known)) in dst.chunks_exact(bytes).zip(lanes.chunks_exact(bytes / UNIT)).enumerate() {
            self.write_sram_lanes(c.dest + i * stride, codes, Kind::I8, known);
        }
        self.sram.excluded.extend(excluded);
        Ok(())
    }

    fn alu_result(&self, op: &Alu) -> Result<(Vec<f32>, bool)> {
        let lhs = self.fp24_operand(op.src, op.count, op.word)?;
        let rhs = op.rhs.map(|a| self.fp24_operand(a, op.repeat, op.word)).transpose()?.unwrap_or_default();
        op.eval(&lhs, &rhs, self.wrapped).map_err(|reason| self.error(13, reason))
    }

    /// FP32 values in SRAM, computed or fetched whole from the WEIGHT region, as the ALU reads them.
    fn fp24_operand(&self, addr: usize, count: usize, word: usize) -> Result<Vec<f32>> {
        if let Some(&(live, _)) = self.vector_padding.get(&addr).filter(|(_, end)| addr + 4 * count <= *end) {
            let bytes = self.sram(addr, live.min(4 * count), Kind::F32, word)?;
            let mut values: Vec<_> = (0..bytes.len() / 4).map(|i| fp24::truncate(f32_at(bytes, i))).collect();
            values.resize(count, f32::NAN);
            return Ok(values);
        }
        if let Some(bytes) = self.sram.read(addr, 4 * count, Kind::F32) {
            return Ok((0..count).map(|i| fp24::truncate(f32_at(bytes, i))).collect());
        }
        let bytes = self
            .tiles
            .get(&addr)
            .filter(|f| f.bits == 8 && f.partial == 0 && f.len == 4 * count)
            .and_then(|_| self.sram.read(addr, 4 * count, Kind::Weight))
            .ok_or_else(|| self.error(word, "uninitialized SRAM operand"))?;
        let values: Vec<_> = (0..count).map(|i| fp24::truncate(f32_at(bytes, i))).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(self.error(word, "a constant operand is not finite"));
        }
        Ok(values)
    }

    fn vector(&mut self, v: &Vector) -> Result<()> {
        let in_count = v.read_count();
        let first = self.sram(v.source, 4 * in_count, Kind::F32, 120)?;
        let second = v.second.map(|at| self.sram(at, 4 * v.operand_count(), Kind::F32, 120)).transpose()?;
        let mut dst = if v.output_kind == Kind::F32 { f32::NAN.to_le_bytes().repeat(v.count) } else { vec![0; v.count] };
        let mut lanes = vec![0; v.count.div_ceil(LANES)];
        // DX-M1's FP32 vector multiply and scale write zero products as +0.
        let clear_zero_sign = matches!(v.function, Function::Mul | Function::Scale(_));
        for i in 0..v.valid {
            let (at, out) = v.rows.as_ref().map_or((i, i), |r| {
                let (row, group, lane) = (i / r.width % r.rows, i / (r.width * r.rows), i % r.width);
                (row * r.input[0] + group * r.input[1] + lane, row * r.output[0] + group * r.output[1] + lane)
            });
            let a = fp24::truncate(f32_at(first, at % in_count));
            let b = second.map(|b| fp24::truncate(f32_at(b, at)));
            if a.is_infinite() || b.is_some_and(f32::is_infinite) {
                return Err(self.error(13, "no recording covers an infinite vector operand"));
            }
            if a.is_nan() || b.is_some_and(f32::is_nan) {
                continue;
            }
            let y = match b {
                Some(b) => v.function.eval(fp24::mul(a, v.scales.0), fp24::mul(b, v.scales.1)),
                None => v.function.eval(a, 0.0),
            };
            let y = if v.offset != 0.0 { fp24::add(y, v.offset) } else { y };
            if !y.is_finite() {
                return Err(self.error(13, "vector arithmetic produced a non-finite result"));
            }
            if v.output_kind == Kind::I8 {
                dst[out] = fp24::code(y) as u8;
                mark(&mut lanes, out, true);
            } else {
                let y = if clear_zero_sign && y == 0.0 { 0.0 } else { y };
                dst[4 * out..4 * out + 4].copy_from_slice(&y.to_le_bytes());
            }
        }
        if v.output_kind == Kind::I8 {
            self.write_sram_lanes(v.dest, &dst, v.output_kind, &lanes);
        } else {
            self.write_sram(v.dest, &dst, v.output_kind);
        }
        Ok(())
    }

    fn walk(&mut self, w: &Walked) -> Result<()> {
        let units = w.result.units();
        if let Work::Copy = w.work {
            let mut moved = Vec::with_capacity(units);
            for i in 0..units {
                let at = w.first.unit(i);
                let kind = self.sram.tensor_kind(at).ok_or_else(|| self.error(120, "SRAM copy has no typed source"))?;
                let (bytes, lanes) = self.sram_lanes(at, UNIT, kind, 120)?;
                moved.push((bytes.to_vec(), kind, lanes[0], self.sram.excluded.get(&(at / UNIT)).copied()));
            }
            if let Some((_, kind, _, _)) = moved.first() {
                self.mark_gaps(&w.result, *kind);
            }
            for (i, (bytes, kind, lanes, excluded)) in moved.into_iter().enumerate() {
                let to = w.result.unit(i);
                self.write_sram_lanes(to, &bytes, kind, &[lanes]);
                self.sram.excluded.extend(excluded.map(|mask| (to / UNIT, mask)));
            }
            return Ok(());
        }
        // sixteen values of each operand to sixteen results, NaN for an unknown one
        let values = |unit: usize| -> Result<[f32; 16]> {
            let first = self.sram(w.first.unit(unit), UNIT, Kind::F32, 120)?;
            let second = w.second.as_ref().map(|b| self.sram(b.unit(unit), UNIT, Kind::F32, 120)).transpose()?;
            let mut out = [f32::NAN; 16];
            for (i, out) in out.iter_mut().enumerate() {
                let a = fp24::truncate(f32_at(first, i));
                let b = second.map_or(0.0, |b| fp24::truncate(f32_at(b, i)));
                if a.is_infinite() || b.is_infinite() {
                    return Err(self.error(13, "no recording covers an infinite vector operand"));
                }
                if a.is_nan() || b.is_nan() {
                    continue;
                }
                let y = match second {
                    Some(_) => w.function.eval(fp24::mul(a, w.scales.0), fp24::mul(b, w.scales.1)),
                    None => w.function.eval(a, 0.0),
                };
                let y = if w.offset != 0.0 { fp24::add(y, w.offset) } else { y };
                if !y.is_finite() {
                    return Err(self.error(13, "vector arithmetic produced a non-finite result"));
                }
                *out = w.floor.filter(|&floor| y < floor).unwrap_or(y);
            }
            Ok(out)
        };
        let mut results = Vec::with_capacity(units);
        for i in 0..units {
            let mut unit = [0; UNIT];
            let mut lanes = KNOWN;
            if let Work::Codes(codes) = &w.work {
                lanes = 0;
                let live = codes.valid.saturating_sub(codes.channel(i)).min(LANES);
                for part in 0..live.div_ceil(16) {
                    for (lane, y) in values(4 * i + part)?.into_iter().enumerate().take(live - 16 * part) {
                        if !y.is_nan() {
                            unit[16 * part + lane] = fp24::code(y) as u8;
                            lanes |= 1 << (16 * part + lane);
                        }
                    }
                }
            } else {
                for (to, y) in unit.as_chunks_mut::<4>().0.iter_mut().zip(values(i)?) {
                    *to = y.to_le_bytes();
                }
            }
            results.push((unit, lanes));
        }
        let kind = if matches!(w.work, Work::Codes(_)) { Kind::I8 } else { Kind::F32 };
        self.mark_gaps(&w.result, kind);
        for (i, (unit, lanes)) in results.into_iter().enumerate() {
            self.write_sram_lanes(w.result.unit(i), &unit, kind, &[lanes]);
        }
        Ok(())
    }

    /// A store can take the units between rows along. Mark empty units as padding and leave
    /// resident data intact so a store that crosses a different type still fails its type check.
    fn mark_gaps(&mut self, result: &Walk, kind: Kind) {
        let unknown = if kind == Kind::F32 { f32::NAN.to_le_bytes().repeat(16) } else { vec![0; UNIT] };
        for at in result.gaps().into_iter().flat_map(|(from, to)| (from..to).step_by(UNIT)) {
            if self.sram.tags[at / UNIT].is_none() {
                self.write_sram_lanes(at, &unknown, kind, &[if kind == Kind::F32 { KNOWN } else { 0 }]);
            }
        }
    }

    fn transpose(&mut self, t: &Transpose) -> Result<()> {
        let lanes = t.lanes();
        let size = UNIT / lanes;
        let in_pitch = t.columns.next_multiple_of(lanes);
        let out_pitch = t.rows.next_multiple_of(lanes);
        let (src, known_lanes) = self.sram_lanes(t.source, size * t.groups * t.rows * in_pitch, t.kind, 120)?;
        let mut dst = if t.kind == Kind::F32 { f32::NAN.to_le_bytes().repeat(t.output_bytes() / 4) } else { vec![0; t.output_bytes()] };
        let mut result_lanes = vec![0; t.output_bytes() / UNIT];
        for g in 0..t.groups {
            for r in 0..t.rows {
                for c in 0..t.columns {
                    let from = (g * t.rows + r) * in_pitch + c;
                    let to = (g * t.columns + c) * out_pitch + r;
                    dst[size * to..size * (to + 1)].copy_from_slice(&src[size * from..size * (from + 1)]);
                    if t.kind == Kind::I8 {
                        mark(&mut result_lanes, to, known(known_lanes, from));
                    }
                }
            }
        }
        if let Some(walk) = &t.placement {
            for (i, (unit, lanes)) in dst.as_chunks::<UNIT>().0.iter().zip(&result_lanes).enumerate() {
                self.write_sram_lanes(walk.unit(i), unit, t.kind, &[*lanes]);
            }
        } else if t.kind == Kind::I8 {
            self.write_sram_lanes(t.dest, &dst, t.kind, &result_lanes);
        } else {
            self.write_sram(t.dest, &dst, t.kind);
        }
        Ok(())
    }

    fn tile_groups(&self, op: &Dot, pe: &Pe) -> Result<Vec<(usize, Vec<i8>)>> {
        let rows = pe.weight_rows();
        let mut groups = Vec::new();
        let mut at = pe.weights;
        while groups.len() < pe.outputs / LANES {
            let f = self
                .tiles
                .range(..=at)
                .next_back()
                .map(|(_, f)| *f)
                .filter(|f| at < f.dest + f.len)
                .ok_or_else(|| self.error(120 + pe.base, format!("no weight fetch at SRAM byte {at:#x}")))?;
            let full_group = rows * usize::from(f.bits) * LANES / 8;
            let remaining = pe.outputs / LANES - groups.len();
            let (group_count, lanes, group_bytes) = if f.partial == 0 {
                let offset = at - f.dest;
                if !f.len.is_multiple_of(full_group) || !offset.is_multiple_of(full_group) {
                    return Err(Error::Command {
                        command: f.command,
                        word: f.word + 1,
                        reason: "fetched bytes do not hold whole weight groups".into(),
                    });
                }
                let available = (f.len - offset) / full_group;
                // One driving fetch packs consecutive full groups for the two PEs.
                // Both banks must partition that fetch at the same group boundary.
                // A later fetch can supply the remaining groups, including a partial last group.
                if offset != 0 || available > remaining {
                    let shared = op.pes.iter().filter(|other| other.base != pe.base && other.weight_rows() == rows).any(|other| {
                        let size = other.outputs / LANES * full_group;
                        if offset != 0 {
                            other.weights == f.dest && size == offset
                        } else {
                            other.weights == at + remaining * full_group && size >= (available - remaining) * full_group
                        }
                    });
                    if !shared {
                        return Err(Error::Command {
                            command: f.command,
                            word: f.word + 1,
                            reason: "fetched weight groups do not match the tile output channels".into(),
                        });
                    }
                }
                (available.min(remaining), LANES, full_group)
            } else if at == f.dest && f.len == rows * f.partial {
                (1, f.partial, f.len)
            } else {
                return Err(Error::Command {
                    command: f.command,
                    word: f.word + 1,
                    reason: "fetched bytes do not match the partial weight group".into(),
                });
            };
            if lanes < LANES && groups.len() + 1 != pe.outputs / LANES {
                return Err(Error::Command {
                    command: f.command,
                    word: f.word + 1,
                    reason: "fetched weight groups do not match the tile output channels".into(),
                });
            }
            let used_bytes = group_count * group_bytes;
            if op.result_segments().any(|area| !disjoint(area, (at, used_bytes))) {
                return Err(self.error(120 + pe.base, "convolution result overlaps a weight tile"));
            }
            let s = self.sram(at, used_bytes, Kind::Weight, 120 + pe.base)?;
            for g in s.chunks_exact(group_bytes) {
                let codes = if f.bits == 8 { g.iter().map(|&v| v as i8).collect() } else { unpack_rows(g, f.bits) };
                groups.push((lanes, codes));
            }
            at += group_count * group_bytes;
        }
        Ok(groups)
    }

    fn image(&self, op: &ImageOp, pe: &ImagePe, word: usize) -> Result<(Vec<u8>, Vec<u64>)> {
        let w = &pe.window;
        let in_px = w.input_pixels();
        let out_px = w.pixels();
        let (bytes, in_lanes) = self.sram_lanes(pe.source, in_px * pe.channels, Kind::I8, word)?;
        // A lane is known in the result if it is known in every input pixel.
        let lanes = in_lanes.chunks_exact(in_px).flat_map(|block| vec![block.iter().fold(KNOWN, |all, l| all & l); out_px]).collect();
        let mut out = vec![0; out_px * pe.channels];
        for y in 0..w.out_h {
            for x in 0..w.out_w {
                let p = y * w.out_w + x;
                for c in 0..pe.channels {
                    let code = match *op {
                        ImageOp::Upsample { scale, offset } => {
                            let i = (y / 2) * w.input_w + x / 2;
                            fp24::code(fp24::affine(f32::from(code_at(bytes, in_px, Some(i), c, w.pad_code)), scale, offset))
                        }
                        ImageOp::GlobalAverage(recip) => {
                            let sum = (0..in_px).map(|i| i32::from(code_at(bytes, in_px, Some(i), c, w.pad_code))).sum();
                            average_code(sum, recip)
                        }
                        ImageOp::MaxPool | ImageOp::AveragePool(_) => {
                            let mut sum = 0;
                            let mut max = i8::MIN;
                            for ky in 0..w.kernel[0] {
                                for kx in 0..w.kernel[1] {
                                    let i = input_pixel(w, y, x, ky, kx);
                                    let v = code_at(bytes, in_px, i, c, w.pad_code);
                                    sum += i32::from(v);
                                    max = max.max(v);
                                }
                            }
                            if let ImageOp::AveragePool(recip) = *op { average_code(sum, recip) } else { max }
                        }
                    };
                    out[(c / LANES * out_px + p) * LANES + c % LANES] = code as u8;
                }
            }
        }
        Ok((out, lanes))
    }

    /// Each patch is arranged by tap, then color, in blocks of 64 channels.
    fn patches(&self, pe: &ImagePe, word: usize) -> Result<Vec<u8>> {
        let (w, colors) = (&pe.window, pe.channels);
        let live = w.input_w * colors;
        let pitch = live.next_multiple_of(UNIT);
        let (rows, masks) = self.sram_lanes(pe.source, w.input_h * pitch, Kind::I8, word)?;
        let tail = live_lanes(live - (pitch - UNIT));
        for row in masks.chunks_exact(pitch / UNIT) {
            let (&last, full) = row.split_last().unwrap();
            if last & tail != tail || full.iter().any(|&mask| mask != KNOWN) {
                return Err(self.error(word, "an RGB row has unknown pixels"));
            }
        }
        let pixels = w.pixels();
        let mut out = vec![0; pe.patch_bytes()];
        for p in 0..pixels {
            for tap in 0..w.taps() {
                let src = input_pixel(w, p / w.out_w, p % w.out_w, tap / w.kernel[1], tap % w.kernel[1])
                    .map(|i| i / w.input_w * pitch + i % w.input_w * colors);
                for color in 0..colors {
                    let ch = tap * colors + color;
                    let at = (ch / LANES * pixels + p) * LANES + ch % LANES;
                    out[at] = src.map_or(w.pad_code as u8, |at| rows[at + color]);
                }
            }
        }
        Ok(out)
    }

    /// Blocks of 64 channels whose starts are `pe.in_stride` pixels apart. The rows between them need not exist.
    /// Narrow parts of a concatenation have unknown lanes. A layer may read them only with zero weights.
    fn conv_input(&self, pe: &Pe, groups: &[(usize, Vec<i8>)], complete: bool, excluded: &[u64]) -> Result<&[u8]> {
        let (len, last) = (pe.window.input_pixels() * LANES, pe.channels.div_ceil(LANES) - 1);
        for (i, (at, bytes)) in pe.input_segments().enumerate() {
            let (_, lanes) = self.sram_lanes(at, bytes, Kind::I8, 120 + pe.base)?;
            let all = lanes.iter().enumerate().fold(KNOWN, |all, (p, l)| all & (l | excluded.get(i * pe.in_stride + p).unwrap_or(&0)));
            for c in (i * LANES..pe.channels.min((i + 1) * LANES)).filter(|c| (all >> (c % LANES)) & 1 == 0) {
                let weighted = if pe.filter_channels == pe.channels {
                    groups.iter().any(|(n, w)| w.chunks_exact(n * pe.channels).any(|tap| tap[c * n..(c + 1) * n].iter().any(|&w| w != 0)))
                } else {
                    let (n, w) = &groups[c / LANES];
                    c % LANES < *n && w.chunks_exact(*n).any(|tap| tap[c % LANES] != 0)
                };
                if complete || weighted {
                    return Err(self.error(97 + pe.base, format!("no command defines input channel {c}")));
                }
            }
        }
        Ok(&self.sram.bytes[pe.source..pe.source + last * pe.in_stride * LANES + len])
    }

    /// Scale and bias of each output lane, or `None` for an unknown lane.
    ///
    /// A lane past the weights can find the values of an earlier layer at its place in scale memory.
    /// Recorded YOLO11n outputs show that the card then returns the old bias. They show it only for
    /// FP32 results with biases and without an activation or residual, so such lanes of other results
    /// are unknown.
    fn coefficients(&self, op: &Dot, pe: &Pe, groups: &[(usize, Vec<i8>)]) -> Result<Vec<Option<(f32, f32)>>> {
        let returns_bias = op.biased
            && op.kind == Kind::F32
            && matches!(pe.window.kernel, [1, 1] | [3, 3])
            && matches!(op.activation, Activation::None)
            && op.residual.is_none();
        let mut coeff = Vec::with_capacity(pe.outputs);
        for (g, (lanes, weights)) in groups.iter().enumerate() {
            for l in 0..LANES {
                let channel = g * LANES + l;
                let ch = pe.scale_pos + channel;
                let loaded = self.prefix[pe.scale_mem][ch].map(|slot| {
                    let b = if !op.biased {
                        0.0
                    } else if pe.bias_mem == pe.scale_mem {
                        slot.bias.map_or(f32::NAN, |(bias, _)| bias)
                    } else {
                        self.prefix[pe.bias_mem][ch]
                            .and_then(|source| source.bias)
                            .filter(|&(_, layer)| layer == op.layer)
                            .map_or(f32::NAN, |(bias, _)| bias)
                    };
                    (slot.scale, b, slot.layer)
                });
                // one filter channel for one input channel is a dense layer
                let padded_depthwise = pe.filter_channels != pe.channels && channel >= pe.channels;
                let weighted = l < *lanes && weights.chunks_exact(*lanes).any(|row| row[l] != 0);
                // A full weight group can also be padded with zeros. Then this layer loaded no scale for the lane.
                let past = l >= *lanes || (!weighted && loaded.is_some_and(|(_, _, layer)| layer != op.layer));
                // a lane whose values are dropped below may hold anything, also what an earlier layer left
                if padded_depthwise || past && !returns_bias {
                    coeff.push(None);
                    continue;
                }
                if loaded.map_or(weighted && !padded_depthwise, |(s, b, _)| !s.is_finite() || !b.is_finite()) {
                    return Err(self.error(107 + pe.base, format!("no finite scale/bias at channel {ch}")));
                }
                coeff.push(loaded.filter(|_| !padded_depthwise && (!past || returns_bias)).map(|(s, b, _)| (s, b)));
            }
        }
        Ok(coeff)
    }

    /// The result of one PE and the known lanes of each 64-byte unit.
    fn dot(&self, op: &Dot, pe: &Pe) -> Result<(Vec<u8>, Vec<u64>)> {
        let pixels = pe.pixels();
        let w = &pe.window;
        let masked = op.tensor_weights && op.kind == Kind::I8 && pe.channels > LANES;
        let mut excluded = Vec::new();
        if masked {
            let units = (pe.channels.div_ceil(LANES) - 1) * pe.in_stride + w.input_pixels();
            for (unit, mask) in self.sram.exclusions(pe.source, units * UNIT) {
                excluded.resize(units, 0);
                excluded[unit] = mask;
            }
        }
        let (groups, matrix_lanes, matrix_rows) = if op.tensor_weights {
            let rows = pe.weight_rows();
            let (bytes, lanes) = self.sram_lanes(pe.weights, rows * pe.outputs, Kind::I8, 120 + pe.base)?;
            let mut valid = Vec::new();
            let groups = bytes
                .chunks_exact(rows * LANES)
                .zip(lanes.chunks_exact(rows))
                .map(|(block, row_masks)| {
                    let all = if masked { KNOWN } else { row_masks.iter().fold(KNOWN, |all, l| all & l) };
                    valid.push(all);
                    let weights = block
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| {
                            let mask = if masked { row_masks[i / LANES] } else { all };
                            if (mask >> (i % LANES)) & 1 != 0 { x as i8 } else { 0 }
                        })
                        .collect();
                    (LANES, weights)
                })
                .collect();
            (groups, valid, masked.then_some(lanes))
        } else {
            (self.tile_groups(op, pe)?, vec![KNOWN; pe.outputs / LANES], None)
        };
        let input = self.conv_input(pe, &groups, masked, &excluded)?;
        let residual =
            pe.residual_segments().map(|(at, len)| self.sram_lanes(at, len, Kind::I8, 120 + pe.base)).collect::<Result<Vec<_>>>()?;
        let coeff = if let Some(affine) = op.affine {
            groups
                .iter()
                .zip(matrix_lanes)
                .flat_map(|(&(lanes, _), mask)| {
                    let valid = live_lanes(lanes) & mask;
                    (0..LANES).map(move |ch| ((valid >> ch) & 1 != 0).then_some(affine))
                })
                .collect()
        } else {
            self.coefficients(op, pe, &groups)?
        };
        let mut dst = vec![0; pixels * pe.outputs * if op.kind == Kind::F32 { 4 } else { 1 }];
        let mut known_lanes = vec![KNOWN; dst.len() / UNIT];
        let mut patch = Vec::with_capacity(pe.weight_rows());
        for oy in 0..w.out_h {
            for ox in 0..w.out_w {
                let pixel = oy * w.out_w + ox;
                if pe.filter_channels == pe.channels {
                    patch.clear();
                    for ky in 0..w.kernel[0] {
                        for kx in 0..w.kernel[1] {
                            let index = input_pixel(w, oy, ox, ky, kx);
                            patch.extend((0..pe.channels).map(|c| {
                                // Final speech outputs agree with a contraction over the live
                                // softmax columns. Excluded bytes never become known zero codes.
                                let omitted = index.is_some_and(|p| {
                                    excluded.get(c / LANES * pe.in_stride + p).is_some_and(|mask| mask >> (c % LANES) & 1 != 0)
                                });
                                if omitted { 0 } else { code_at(input, pe.in_stride, index, c, w.pad_code) }
                            }));
                        }
                    }
                }
                for (g, (lanes, weights)) in groups.iter().enumerate() {
                    let residual = residual.get(g).copied();
                    let mut acc = [0_i64; LANES];
                    let mut live = KNOWN;
                    if let Some(masks) = matrix_rows {
                        let rows = pe.weight_rows();
                        for (&x, &mask) in patch.iter().zip(&masks[g * rows..(g + 1) * rows]) {
                            if x != 0 {
                                live &= mask;
                            }
                        }
                    }
                    if pe.filter_channels == pe.channels {
                        for (&x, row) in patch.iter().zip(weights.chunks_exact(*lanes)) {
                            for (a, &w) in acc.iter_mut().zip(row) {
                                *a += i64::from(w) * i64::from(x);
                            }
                        }
                    } else {
                        for ky in 0..w.kernel[0] {
                            for kx in 0..w.kernel[1] {
                                let i = input_pixel(w, oy, ox, ky, kx);
                                let row = (ky * w.kernel[1] + kx) * lanes;
                                for l in 0..*lanes {
                                    let c = g * LANES + l;
                                    if c < pe.channels {
                                        let x = code_at(input, pe.in_stride, i, c, w.pad_code);
                                        acc[l] += i64::from(weights[row + l]) * i64::from(x);
                                    }
                                }
                            }
                        }
                    }
                    for (l, acc) in acc.into_iter().enumerate() {
                        let ch = g * LANES + l;
                        let blocked = if pe.out_interleaved { pixel * pe.outputs + ch } else { (g * pixels + pixel) * LANES + l };
                        let in_block = pixel * LANES + l;
                        let at = 4 * (pixel * pe.outputs + ch);
                        let Some((s, b)) =
                            coeff[ch].filter(|_| (live >> l) & 1 != 0 && residual.is_none_or(|(_, lanes)| known(lanes, in_block)))
                        else {
                            if op.kind == Kind::I8 {
                                mark(&mut known_lanes, blocked, false);
                            } else {
                                dst[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
                            }
                            continue;
                        };
                        let mut y = fp24::mac_output(acc, s, b);
                        let residual_value =
                            op.residual.zip(residual).map(|((m, after), (r, _))| (fp24::mul(m, f32::from(r[in_block] as i8)), after));
                        if let Some((r, false)) = residual_value {
                            y = fp24::add(y, r);
                        }
                        y = match &op.activation {
                            Activation::None => y,
                            Activation::Clamp { floor, ceil } => y.clamp(*floor, *ceil),
                            Activation::Table(f) => f.eval(y, 0.0),
                        };
                        if let Some((r, true)) = residual_value {
                            y = fp24::add(y, r);
                        }
                        if y.is_nan() || ((op.kind == Kind::F32 || op.affine.is_some()) && !y.is_finite()) {
                            return Err(self.error(13, "MAC output arithmetic produced a non-finite result"));
                        }
                        if op.kind == Kind::I8 {
                            dst[blocked] = fp24::code(y) as u8;
                        } else {
                            dst[at..at + 4].copy_from_slice(&y.to_le_bytes());
                        }
                    }
                }
            }
        }
        if let Some(recip) = op.average {
            let mut averaged = vec![0; pe.outputs];
            for g in 0..pe.outputs / LANES {
                for l in 0..LANES {
                    let sum = (0..pixels).map(|p| i32::from(dst[(g * pixels + p) * LANES + l] as i8)).sum();
                    averaged[g * LANES + l] = average_code(sum, recip) as u8;
                }
            }
            let lanes = known_lanes.chunks_exact(pixels).map(|block| block.iter().fold(KNOWN, |all, l| all & l)).collect();
            return Ok((averaged, lanes));
        }
        Ok((dst, known_lanes))
    }
}

fn input_pixel(pe: &Window, oy: usize, ox: usize, ky: usize, kx: usize) -> Option<usize> {
    let y = (oy * pe.stride[0] + ky * pe.dilation).checked_sub(pe.padding[0])?;
    let x = (ox * pe.stride[1] + kx * pe.dilation).checked_sub(pe.padding[2])?;
    (y < pe.input_h && x < pe.input_w).then_some(y * pe.input_w + x)
}

/// The code of one channel, with blocks of 64 channels `stride` pixels apart.
fn code_at(src: &[u8], stride: usize, pixel: Option<usize>, ch: usize, pad: i8) -> i8 {
    pixel.map_or(pad, |p| src[((ch / LANES) * stride + p) * LANES + ch % LANES] as i8)
}

fn average_code(sum: i32, recip: u32) -> i8 {
    (f64::from(sum) * (f64::from(recip) / f64::from(1 << 24))).round().clamp(-128.0, 127.0) as i8
}

#[cfg(test)]
mod tests {
    mod layouts;
    mod speech;

    use super::*;
    use crate::decode::{Function, Limits, SramCopy, decode, decode_alone};
    use crate::sram::Op;
    use dxcc_command::Command;
    use dxcc_target::m1a::BANK_BYTES;

    const OUT: usize = 1 << 17;
    const TILE: usize = 2 << 17;
    const RESIDUAL: usize = 3 << 17;

    const BASE: u32 = 0x400_0000;
    const NONE: u32 = 0x3f3f_3f3f;
    const ONE: u32 = 1.0f32.to_bits();

    fn machine<'a>() -> Machine<'a> {
        Machine {
            input: Memory::new(0).unwrap(),
            output: Memory::new(0).unwrap(),
            sram: Memory::new(SRAM_BYTES).unwrap(),
            weights: &[],
            tiles: BTreeMap::new(),
            prefix: std::array::from_fn(|_| vec![None; PREFIX_CHANNELS]),
            wrapped: false,
            vector_padding: BTreeMap::new(),
            store_padding: None,
            command: 0,
        }
    }

    fn command(fields: &[(usize, u32)]) -> Command {
        let mut cmd = Command::default();
        cmd.set(205, NONE);
        for &(word, value) in fields {
            cmd.set(word, value);
        }
        cmd
    }

    fn vector_command(units: u32, fields: &[(usize, u32)]) -> Command {
        let mut cmd = command(&[]);
        for (word, value) in [
            (92, 0x8001_0004),
            (94, 0x40_0000),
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
            (210, 1),
        ] {
            cmd.set(word, value);
        }
        for &(word, value) in fields {
            cmd.set(word, value);
        }
        cmd
    }

    fn decoded(cmd: &mut Command) -> Result<Step> {
        decoded_before(cmd, None)
    }

    fn decoded_before(cmd: &mut Command, next: Option<&Command>) -> Result<Step> {
        decode_alone(cmd.low(2) as usize, cmd.seal(), next, &Limits::of_one(Kind::F32, 512, None, 512, 8192))
    }

    fn rejects(cmd: &Command, edits: &[(usize, u32)], word: usize, message: &str) {
        let mut cmd = cmd.clone();
        for &(at, value) in edits {
            cmd.set(at, value);
        }
        let step = decoded(&mut cmd);
        let error = step.map(|s| s.kind).expect_err(&format!("{edits:?} decoded"));
        assert!(matches!(&error, Error::Command { word: at, reason, .. } if *at == word && reason.contains(message)), "{edits:?}: {error}");
    }

    fn rejects_words(cmd: &Command, edits: &[(usize, u32, &str)]) {
        for &(word, value, message) in edits {
            rejects(cmd, &[(word, value)], word, message);
        }
    }

    fn without(lane: usize) -> u64 {
        KNOWN & !(1 << lane)
    }

    fn window(h: usize, out: usize) -> Window {
        Window {
            input_h: h,
            input_w: 1,
            out_h: out,
            out_w: 1,
            kernel: [h / out; 2],
            stride: [h / out; 2],
            dilation: 1,
            padding: [0; 4],
            pad_code: 0,
        }
    }

    /// FP32 values of one unit group with an unknown lane 5.
    fn values() -> Vec<u8> {
        (0..64).flat_map(|i| if i == 5 { f32::NAN } else { i as f32 }.to_le_bytes()).collect()
    }

    #[test]
    fn conversion_keeps_unknown_lanes() {
        let mut m = machine();
        m.write_sram(0, &values(), Kind::F32);
        m.convert(&Convert {
            pixels: 1,
            pitch: 64,
            valid: 64,
            source: 0,
            source_word: 120,
            dest: OUT,
            input_kind: Kind::F32,
            output_kind: Kind::I8,
            constant: None,
            function: Function::Affine(1.0, 0.0),
            block_pitch: 1,
            pixel_major: false,
        })
        .unwrap();
        assert_eq!(m.sram.lanes[OUT / UNIT], without(5));
    }

    #[test]
    fn infinite_operands_and_results_are_refused() {
        let fill = |v: f32| [1.0, v].into_iter().chain([1.0; 62]).flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        let load = |first: f32, second: f32| {
            let mut m = machine();
            m.write_sram(0, &fill(first), Kind::F32);
            m.write_sram(RESIDUAL, &fill(second), Kind::F32);
            m
        };
        let convert = |scale| Convert {
            pixels: 1,
            pitch: 64,
            valid: 64,
            source: 0,
            source_word: 120,
            dest: OUT,
            input_kind: Kind::F32,
            output_kind: Kind::I8,
            constant: None,
            function: Function::Affine(scale, 0.0),
            block_pitch: 1,
            pixel_major: false,
        };
        load(3e38, 1.0).convert(&convert(1.0)).unwrap();
        load(f32::INFINITY, 1.0).convert(&convert(1.0)).unwrap_err();
        load(3e38, 1.0).convert(&convert(2.0)).unwrap_err();

        for output_kind in [Kind::I8, Kind::F32] {
            let add = Vector {
                source: 0,
                dest: OUT,
                count: 64,
                valid: 64,
                function: Function::Add,
                second: Some(RESIDUAL),
                scales: (1.0, 1.0),
                output_kind,
                rows: None,
                period: None,
                offset: 0.0,
            };
            load(3e38, 1.0).vector(&add).unwrap();
            for (a, b) in [(f32::INFINITY, 1.0), (1.0, f32::INFINITY), (3e38, 3e38)] {
                load(a, b).vector(&add).unwrap_err();
            }
        }
    }

    #[test]
    fn sram_products_overflow_only_after_a_wrapped_table() {
        let alu = |op, rhs| Alu {
            src: 0,
            dst: OUT,
            count: 64,
            rhs,
            row: 1,
            repeat: 64,
            scale: 1.0,
            bias: 0.0,
            other: 1.0,
            op,
            layout: None,
            word: 120,
        };
        let run = |m: &mut Machine, op| {
            m.run(Box::leak(Box::new(Step {
                index: 0,
                fields: Vec::new(),
                kind: "sram-alu",
                loads: Vec::new(),
                stores: Vec::new(),
                fetches: Vec::new(),
                prefixes: Vec::new(),
                compute: Compute::Sram(vec![op]),
            })))
        };
        let load = |v: f32| {
            let mut m = machine();
            m.write_sram(0, &v.to_le_bytes().repeat(64), Kind::F32);
            m
        };
        // breakpoints up to 1, and zeros outside
        let mut table = dxcc_target::m1a_graph::Pwl::linear(0.0);
        table.breaks = std::array::from_fn(|i| 2f32.powi(i as i32 - 14));
        let table = || Op::Table { function: Function::Table(Box::new(table.clone())), shifts: Some([10, 5, -10, -5]) };

        run(&mut load(1e30), alu(Op::Multiply, Some(0))).unwrap_err();
        for op in [Op::Affine, Op::Square, Op::Reduce { width: 64, max: false }, table()] {
            let mut m = load(f32::INFINITY);
            m.wrapped = true;
            run(&mut m, alu(op, None)).unwrap_err();
        }

        let mut m = load(3000.0);
        run(&mut m, alu(table(), None)).unwrap();
        assert!(m.wrapped);
        m.write_sram(0, &1e30f32.to_le_bytes().repeat(64), Kind::F32);
        run(&mut m, alu(Op::Multiply, Some(OUT))).unwrap();
        assert_eq!(f32_at(m.sram(OUT, 256, Kind::F32, 0).unwrap(), 0), f32::INFINITY);
        // no recording adds a wrapped zero to another table
        run(&mut load(3000.0), alu(table(), Some(0))).unwrap_err();
    }

    #[test]
    fn constants_from_the_weights_are_finite() {
        let fetch = Fetch { command: 0, word: 130, source: 0, dest: 0, len: 256, bits: 8, partial: 0, float: false };
        for (v, ok) in [(2.0f32, true), (f32::INFINITY, false), (f32::NAN, false)] {
            let mut m = machine();
            m.write_sram(0, &v.to_le_bytes().repeat(64), Kind::Weight);
            m.tiles.insert(0, &fetch);
            assert_eq!(m.fp24_operand(0, 64, 120).is_ok(), ok, "{v}");
        }
    }

    #[test]
    fn vectors_keep_unknown_lanes() {
        let vector = Vector {
            source: 0,
            dest: OUT,
            count: 64,
            valid: 64,
            function: Function::Affine(1.0, 0.0),
            second: None,
            scales: (1.0, 1.0),
            output_kind: Kind::I8,
            rows: None,
            period: None,
            offset: 0.0,
        };
        let mut m = machine();
        m.write_sram(0, &values(), Kind::F32);
        m.vector(&vector).unwrap();
        assert_eq!(m.sram.lanes[OUT / UNIT], without(5));
    }

    #[test]
    fn pooling_loses_a_lane_that_one_pixel_lacks() {
        let mut m = machine();
        m.write_sram_lanes(0, &[1; 128], Kind::I8, &[KNOWN, without(5)]);
        let pe = ImagePe { source: 0, dest: OUT, channels: 64, window: window(2, 1) };
        assert_eq!(m.image(&ImageOp::MaxPool, &pe, 120).unwrap().1, [without(5)]);
    }

    #[test]
    fn sram_copies_carry_unknown_lanes() {
        let mut m = machine();
        m.write_sram_lanes(0, &[1; 128], Kind::I8, &[without(5), without(6)]);
        let copy =
            SramCopy { word: 136, source: 0, source_stride: 64, dest: OUT, dest_stride: 128, blocks: 2, bytes: 64, kind: Some(Kind::I8) };
        let step = Step {
            index: 0,
            fields: Vec::new(),
            kind: "copy-sram",
            loads: Vec::new(),
            stores: Vec::new(),
            fetches: Vec::new(),
            prefixes: Vec::new(),
            compute: Compute::Copy(vec![copy]),
        };
        m.run(&step).unwrap();
        assert_eq!((m.sram.lanes[OUT / UNIT], m.sram.lanes[OUT / UNIT + 2]), (without(5), without(6)));
    }

    /// DX-COM moves two blocks through one scratch block in a command.
    #[test]
    fn prefetch_channels_share_a_scratch_block() {
        let mut cmd = command(&[
            (120, NONE),
            (125, 0x40),
            (126, 0x341_0001),
            (127, 1),
            (128, BASE + 2),
            (129, BASE),
            (130, 0x5001),
            (131, 0x1_0001),
            (132, BASE),
            (133, BASE + 8),
            (134, 0xd001_0001),
            (135, 1),
            (136, BASE + 3),
            (137, 1),
            (138, BASE),
        ]);
        let step = decoded(&mut cmd).unwrap();
        let mut m = machine();
        m.write_sram_lanes(2 * UNIT, &[2; UNIT], Kind::I8, &[KNOWN]);
        m.write_sram_lanes(3 * UNIT, &[3; UNIT], Kind::I8, &[KNOWN]);
        m.run(&step).unwrap();
        assert_eq!(m.sram.read(8 * UNIT, UNIT, Kind::I8).unwrap(), &[2; UNIT]);
        assert_eq!(m.sram.read(0, UNIT, Kind::I8).unwrap(), &[3; UNIT]);
        // the second channel copies another block, or only a part
        rejects(&cmd, &[(132, BASE + 1)], 136, "SRAM copy destinations overlap");
        rejects(&cmd, &[(126, 0x342_0001)], 136, "SRAM copy destinations overlap");
    }

    #[test]
    fn prefetch_channels_chain_strided_copies_on_pe1() {
        let mut cmd = command(&[
            (120, NONE),
            (210, 0x40),
            (211, 0x342_0001),
            (212, 2),
            (213, BASE),
            (214, BASE + 6),
            (215, 0x5002),
            (216, 0x1_0002),
            (217, BASE + 6),
            (218, BASE + 10),
            (219, 0xd002_0001),
            (220, 1),
            (221, BASE + 10),
            (222, 2),
            (223, BASE + 14),
        ]);
        let step = decoded(&mut cmd).unwrap();
        assert_eq!(step.writes(), [6, 7, 10, 11, 14, 16].map(|i| (i * UNIT, UNIT)));
        rejects_words(
            &cmd,
            &[(125, 0x40, "expected 0x0"), (210, 0, "expected 0x40"), (223, BASE + 11, "SRAM copy overlap"), (167, 1, "unsupported word")],
        );
        rejects(&cmd, &[(223, BASE + 6)], 221, "SRAM copy destinations overlap");
        let mut both = cmd.clone();
        for (word, value) in [(126, 0x341_0001), (127, 1), (128, BASE + 30), (129, BASE + 1)] {
            both.set(word, value);
        }
        decoded(&mut both).unwrap();
        rejects(&both, &[(129, BASE + 2)], 213, "SRAM copies in different PEs overlap");
        rejects(&both, &[(129, BASE + 6)], 213, "SRAM copies in different PEs overlap");
        rejects(&both, &[(128, BASE + 6)], 213, "SRAM copies in different PEs overlap");
        let mut m = machine();
        assert!(matches!(m.run(&step), Err(Error::Command { word: 213, .. })));
        for kind in [Kind::I8, Kind::F32] {
            for (unit, code) in [(0, 7), (2, 13), (8, 21)] {
                m.write_sram(unit * UNIT, &[code; UNIT], kind);
            }
            m.run(&step).unwrap();
            for (unit, code) in [(6, 7), (7, 13), (14, 7), (16, 21)] {
                assert_eq!(m.sram.read(unit * UNIT, UNIT, kind).unwrap(), [code; UNIT]);
            }
            assert!(m.sram.read(15 * UNIT, UNIT, kind).is_none());
        }
        m.write_sram(2 * UNIT, &[0; UNIT], Kind::I8);
        assert!(matches!(m.run(&step), Err(Error::Command { word: 213, reason, .. }) if reason.contains("no complete F32")));
        m.write_sram(2 * UNIT, &[0; UNIT], Kind::F32);
        m.write_sram(8 * UNIT, &[0; UNIT], Kind::I8);
        assert!(matches!(m.run(&step), Err(Error::Command { word: 217, reason, .. }) if reason.contains("no complete F32")));
        for kind in [Kind::U8, Kind::Weight] {
            m.write_sram(0, &[0; UNIT], kind);
            assert!(matches!(m.run(&step), Err(Error::Command { word: 213, reason, .. }) if reason.contains("no typed source")));
        }
    }

    #[test]
    fn output_prefetch_preserves_each_source_type() {
        let mut cmd = command(&[
            (120, NONE),
            (126, 0x301_0001),
            (127, 1),
            (128, 1),
            (129, BASE + 4),
            (134, 0xc001_0001),
            (135, 1),
            (137, 1),
            (138, BASE + 5),
        ]);
        let step = decoded(&mut cmd).unwrap();
        rejects_words(&cmd, &[(125, 0x40, "expected 0x0"), (210, 0x40, "expected 0x0")]);
        rejects(&cmd, &[(129, BASE + 5)], 126, "load or fetch destinations overlap");
        rejects(&cmd, &[(126, 0x301_0002), (127, 2)], 126, "load or fetch destinations overlap");
        let mut m = machine();
        m.output = Memory::new(2 * UNIT).unwrap();
        m.output.write(0, &[7; UNIT], Kind::I8);
        assert!(matches!(m.run(&step), Err(Error::Command { word: 128, .. })));
        m.output.write(UNIT, &[0; UNIT], Kind::F32);
        m.run(&step).unwrap();
        assert!(m.sram(4 * UNIT, UNIT, Kind::F32, 129).is_ok());
        assert!(m.sram(5 * UNIT, UNIT, Kind::I8, 138).is_ok());
        assert!(m.sram(5 * UNIT, UNIT, Kind::F32, 138).is_err());

        let mut vector = command(&[
            (120, NONE),
            (125, 0x40),
            (130, 0x4001),
            (131, 0x1_0001),
            (133, BASE + 0x2000),
            (134, 0xc001_0001),
            (135, 1),
            (137, 1),
            (138, BASE + 0x800),
        ]);
        decoded(&mut vector).unwrap();
        rejects_words(&vector, &[(133, BASE + 0x800, "load or fetch destinations overlap")]);
    }

    #[test]
    fn pitched_product_feeds_only_the_valid_channels_of_a_resident_quantizer() {
        let mut product = vector_command(
            1,
            &[
                (0, 0x2020),
                (1, 0x4000_0000),
                (13, 0xa080),
                (17, ONE),
                (21, ONE),
                (83, 1),
                (85, 0x1_0001),
                (86, 0x4_0001),
                (87, 1),
                (88, 0x1_0004),
                (89, 0x1_0000),
                (113, 0x2000_0001),
                (114, 4),
                (115, 1),
                (116, 1),
                (118, 4),
                (120, 0x0102_3f00),
                (125, 0x45),
                (130, 0x4001),
                (131, 0x4_0004),
                (133, BASE + 0x800),
                (134, 0x4001_0004),
                (135, 4),
                (137, 4),
                (138, BASE),
            ],
        );
        let mul = decoded(&mut product).unwrap();
        assert_eq!(mul.writes(), [(0, 4 * UNIT), (BANK_BYTES, 4 * UNIT), (2 * BANK_BYTES, 4 * UNIT)]);
        rejects_words(
            &product,
            &[
                (17, 2.0f32.to_bits(), "a product takes no operand factors"),
                (86, 1, "operand row pitch"),
                (86, 0x801_0001, "operand row pitch"),
                (125, 0x41, "expected 0x45"),
                (130, 0, "requires a constant fetch"),
                (131, 0x1_0001, "FP32 constant length"),
                (133, BASE + 0x1800, "FP32 constant loads into the wrong bank"),
                (134, 0, "missing vector input"),
                (138, BASE + 1, "first operand loads into the wrong bank"),
            ],
        );
        rejects(
            &product,
            &[(120, 0x0002_3f01), (126, 0x301_0001), (127, 1), (129, BASE + 0x800), (130, 0), (131, 0), (133, 0)],
            126,
            "forbids a second operand load",
        );
        for word in [139, 224] {
            rejects(
                &product,
                &[(word, 0x4001_0001), (word + 1, 1), (word + 3, 1), (word + 4, BASE + 0x1800)],
                word,
                "pitched operation keeps its result in SRAM",
            );
        }
        let mut stored = product.clone();
        for (word, value) in [(139, 0x4001_0001), (140, 1), (142, 1), (143, BASE + 0x1800)] {
            stored.set(word, value);
        }
        assert!(decode(0, stored.seal(), None, &Limits::of_one(Kind::F32, 512, None, 512, 8192)).is_err());
        let mut quant = vector_command(
            1,
            &[
                (0, 0x820),
                (1, 0x4000_0000),
                (2, 1),
                (13, 0x60_6088),
                (14, 127),
                (15, 0xffff_ff80),
                (17, ONE),
                (21, ONE),
                (83, 0x41),
                (85, 0x4_0004),
                (86, 0x4_0001),
                (87, 0x4_0001),
                (88, 0x4_0004),
                (89, 0x1_0004),
                (95, 0x1_0001),
                (96, 1),
                (97, 0x2_0001),
                (98, 0x1_0000),
                (101, 0x21),
                (113, 0x2000_0000),
                (116, 1),
                (118, 0x1e00),
                (119, 0x4000_0001),
                (120, 0x0100_3f02),
                (125, 0x41),
                (130, 0x4001),
                (131, 0x4_0004),
                (132, 4),
                (133, BASE + 0x800),
            ],
        );
        quant.set(94, 0x40_0040);
        let add = decoded(&mut quant).unwrap();
        rejects_words(
            &quant,
            &[
                (17, 2.0f32.to_bits(), "constant addition takes unit operand factors"),
                (97, 1, "unsupported conversion input shape"),
                (97, 0x41_0001, "unsupported conversion input shape"),
                (131, 0x1_0001, "FP32 constant differs from the quantizer shape"),
                (133, BASE + 0x1800, "invalid quantizer constant bank"),
            ],
        );
        rejects(&quant, &[(134, 0x4001_0004), (135, 4), (137, 4), (138, BASE + 0x1000)], 134, "unsupported word");
        let weights: Vec<_> = [2.0f32; 64].into_iter().chain([1.0; 64]).flat_map(f32::to_le_bytes).collect();
        let src: Vec<_> = (0..64).flat_map(|x| (x as f32).to_le_bytes()).collect();
        let mut m = machine();
        m.weights = &weights;
        m.input = Memory::new(4 * UNIT).unwrap();
        m.input.write(0, &src, Kind::F32);
        assert!(matches!(m.run(&add), Err(Error::Command { word: 120, .. })));
        m.write_sram(2 * BANK_BYTES, &src, Kind::F32);
        m.run(&mul).unwrap();
        let result = m.sram.read(2 * BANK_BYTES, 4 * UNIT, Kind::F32).unwrap();
        assert!((0..16).all(|i| f32_at(result, i) == 2.0 * i as f32));
        assert!((16..64).all(|i| f32_at(result, i).is_nan()));
        m.run(&add).unwrap();
        let (codes, lanes) = m.sram.read_lanes(0, UNIT, Kind::I8).unwrap();
        assert_eq!((&codes[..2], lanes), (&[1, 3][..], &[3][..]));
    }

    #[test]
    fn transpose_spreads_and_gathers_values_with_unknown_padding() {
        let mut transpose = command(&[
            (0, 0x2008),
            (1, 0x2000_0000),
            (4, 0x8000_0000),
            (5, 0x1_0000),
            (6, 0x0601_0000),
            (92, 0x8001_0008),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x2000_0010),
            (114, 3),
            (118, 4),
            (120, 0x3f01_3f00),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let spread = decoded(&mut transpose).unwrap();
        assert_eq!(spread.writes(), [(BANK_BYTES, 3 * UNIT)]);
        rejects_words(
            &transpose,
            &[
                (5, 0, "empty FP32 transpose"),
                (114, 0, "expected one row, or rows of one unit"),
                (120, 0x3f00_3f00, "transpose operands overlap"),
            ],
        );
        let mut loaded = transpose.clone();
        for (word, value) in [(125, 1), (134, 0x4001_0001), (135, 1), (137, 1), (138, BASE)] {
            loaded.set(word, value);
        }
        decoded(&mut loaded).unwrap();
        rejects(&loaded, &[(138, BASE + 1)], 134, "transpose load differs from its input");
        rejects(&loaded, &[(134, 0x4001_0002), (135, 2), (137, 2)], 134, "transpose load differs from its input");
        transpose.set(5, 0x3_0000);
        transpose.set(6, 0x2001_0000);
        transpose.set(114, 1);
        transpose.set(120, 0x3f03_3f02);
        let gather = decoded(&mut transpose).unwrap();
        assert_eq!(gather.writes(), [(3 * BANK_BYTES, UNIT)]);
        rejects_words(&transpose, &[(6, 0x0401_0000, "expected 0x20010000")]);
        rejects(&transpose, &[(5, 0x801_0000), (120, 0x3f01_3f00)], 120, "transpose operands overlap");
        rejects(
            &transpose,
            &[(139, 0x4001_0001), (140, 1), (142, 1), (143, BASE + 0x1800)],
            143,
            "stored result and the SRAM this command writes overlap",
        );

        let mut copy = command(&[
            (0, 0x808),
            (1, 0x2040_2000),
            (13, 0x88),
            (14, 127),
            (15, 0xffff_ff80),
            (17, ONE),
            (83, 1),
            (85, 0x3_0003),
            (86, 0x3_0001),
            (87, 0x3_0000),
            (92, 0x8001_0004),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x4000_0001),
            (114, 1),
            (115, 3),
            (116, 0x3_0003),
            (120, 0x3f02_3f01),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        rejects(&copy, &[(120, 0x3f01_3f01)], 120, "copy operands overlap");
        for value in [3, 0x2_0003, 0x3_0002] {
            let mut wrong = copy.clone();
            wrong.set(116, value);
            assert!(decoded(&mut wrong).is_err());
        }
        let copy = decoded(&mut copy).unwrap();
        assert_eq!(copy.writes(), [(2 * BANK_BYTES, 3 * UNIT)]);
        let mut pad = vector_command(
            1,
            &[
                (0, 0x2020),
                (1, 0x4000_0000),
                (13, 0x80),
                (17, ONE),
                (85, 0x1_0000),
                (113, 0x2000_0001),
                (114, 4),
                (116, 1),
                (118, 4),
                (120, 0x3f04_3f03),
                (125, 1),
            ],
        );
        rejects_words(
            &pad,
            &[(17, 2.0f32.to_bits(), "expected 0x3f800000"), (114, 3, "expected 0x4"), (120, 0x3f03_3f03, "FP32 copy operands overlap")],
        );
        rejects(&pad, &[(134, 0x4001_0001), (135, 1), (137, 1), (138, BASE + 0x1800)], 134, "load differs from compact copy input");
        let pad = decoded(&mut pad).unwrap();
        let mut m = machine();
        let x = std::array::from_fn::<_, 16, _>(|i| i as f32 + 1.0);
        m.write_sram(0, &x.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>(), Kind::F32);
        for step in [&spread, &copy, &gather, &pad] {
            m.run(step).unwrap();
        }
        let got = m.sram.read(4 * BANK_BYTES, 4 * UNIT, Kind::F32).unwrap();
        assert_eq!([f32_at(got, 0), f32_at(got, 1), f32_at(got, 2)], [1.0, 2.0, 3.0]);
        assert!((3..64).all(|i| f32_at(got, i).is_nan()));
    }

    #[test]
    fn compact_and_affine_vectors_read_resident_rows() {
        let mut compact = vector_command(
            2,
            &[
                (0, 0x2020),
                (1, 0x4000_0000),
                (13, 0x80),
                (17, ONE),
                (83, 1),
                (85, 0x2_0001),
                (86, 0x4_0002),
                (87, 0x4_0000),
                (113, 0x4000_0001),
                (114, 1),
                (115, 2),
                (116, 0x2_0002),
                (118, 4),
                (120, 0x3f01_3f00),
                (125, 5),
            ],
        );
        let strided = decoded(&mut compact).unwrap();
        rejects_words(
            &compact,
            &[
                (85, 0x2_0002, "invalid compact copy extent"),
                (86, 0x4_0000, "empty compact copy"),
                (114, 2, "expected 0x1"),
                (120, 0x3f00_3f00, "FP32 copy operands overlap"),
                (125, 1, "expected 0x5"),
            ],
        );
        let mut loaded = compact.clone();
        for (word, value) in [(134, 0x4001_0008), (135, 8), (137, 8), (138, BASE)] {
            loaded.set(word, value);
        }
        decoded(&mut loaded).unwrap();
        rejects_words(&loaded, &[(138, BASE + 1, "compact copy input loads into the wrong bank")]);
        rejects(&loaded, &[(134, 0x4001_0004), (135, 4), (137, 4)], 134, "load differs from compact copy input");
        rejects(&loaded, &[(84, 1), (138, BASE + 1)], 84, "source offset requires a resident FP32 copy");
        for word in [87, 113, 114, 115] {
            compact.set(word, 0);
        }
        compact.set(116, 2);
        let contiguous = decoded(&mut compact).unwrap();
        let mut m = machine();
        let x: Vec<_> = (0..128).flat_map(|i| (i as f32).to_le_bytes()).collect();
        m.write_sram(0, &x, Kind::F32);
        for step in [&strided, &contiguous] {
            m.run(step).unwrap();
            let row = m.sram.read(BANK_BYTES, 2 * UNIT, Kind::F32).unwrap();
            assert_eq!((f32_at(row, 15), f32_at(row, 16)), (15.0, 64.0));
        }

        let mut affine = command(&[
            (0, 0x2008),
            (1, 0x2080_2000),
            (13, 0x80),
            (17, 2.0f32.to_bits()),
            (18, ONE),
            (83, 0x40),
            (85, 0x1_0000),
            (92, 0x8001_0004),
            (94, 0x40_0040),
            (95, 0x1_0001),
            (96, 1),
            (97, 0x40_0001),
            (98, 0x1_0000),
            (101, 0x21),
            (102, 0x41_0000),
            (113, 0x4000_0004),
            (114, 4),
            (115, 4),
            (116, 0x4_0004),
            (118, 0x1e04),
            (119, 0x4000_0001),
            (120, 0x3f01_3f00),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let dequant = decoded(&mut affine).unwrap();
        let check_load = |mut loaded: Command| {
            for (word, value) in [(134, 0xc001_0001), (135, 1), (137, 1), (138, BASE)] {
                loaded.set(word, value);
            }
            for control in [1, 5] {
                loaded.set(125, control);
                decoded(&mut loaded).unwrap();
            }
            rejects_words(&loaded, &[(125, 0, "unsupported value 0x0"), (138, BASE + 1, "conversion loads into the wrong bank")]);
        };
        check_load(affine.clone());
        affine.set(0, 0x808);
        affine.set(1, 0x2040_2000);
        affine.set(13, 0x88);
        affine.set(14, 127);
        affine.set(15, 0xffff_ff80);
        affine.set(113, 0x2000_0000);
        affine.set(114, 0);
        affine.set(115, 0);
        affine.set(116, 1);
        affine.set(118, 0x1e00);
        let requant = decoded(&mut affine).unwrap();
        check_load(affine.clone());
        assert!(matches!(m.run(&dequant), Err(Error::Command { word: 120, .. })));
        m.write_sram(0, &[3; UNIT], Kind::I8);
        m.run(&dequant).unwrap();
        assert_eq!(f32_at(m.sram.read(BANK_BYTES, 4 * UNIT, Kind::F32).unwrap(), 0), 7.0);
        m.run(&requant).unwrap();
        assert_eq!(m.sram.read(BANK_BYTES, UNIT, Kind::I8).unwrap(), [7; UNIT]);
        for (word, value) in [
            (83, 128),
            (85, 0x0002_0000),
            (95, 0x0002_0001),
            (96, 2),
            (97, 0x0040_0002),
            (113, 0x4000_0001),
            (114, 1),
            (115, 2),
            (116, 0x0001_0002),
        ] {
            affine.set(word, value);
        }
        let pixel_major = decoded(&mut affine).unwrap();
        rejects_words(&affine, &[(115, 1, "expected 0x2")]);
        m.write_sram(0, &[[3; UNIT], [5; UNIT]].concat(), Kind::I8);
        m.run(&pixel_major).unwrap();
        assert_eq!(m.sram.read(BANK_BYTES, 2 * UNIT, Kind::I8).unwrap(), [[7; UNIT], [11; UNIT]].concat());
    }

    fn depthwise_five_command() -> Command {
        command(&[
            (0, 0x808),
            (1, 0x2000_0000),
            (13, 0x1_6288),
            (14, 127),
            (15, 0xffff_ff80),
            (21, ONE),
            (83, 128),
            (92, 0x8001_0101),
            (93, 0x400_0001),
            (94, 0x80_0080),
            (95, 0x2_0001),
            (96, 2),
            (97, 0x80_0003),
            (98, 0x1_0080),
            (99, 0x1_2940),
            (100, 2 << 18 | 2 << 12 | 1 << 6 | 2),
            (101, 0x2_0021),
            (102, 0x41_0002),
            (103, 1),
            (104, 1),
            (106, 1),
            (113, 0x2000_0002),
            (114, 5),
            (116, 4),
            (118, 0x1e00),
            (119, 0x4000_0001),
            (120, 0x0302_0001),
            (125, 0x45),
            (130, 0x4001),
            (131, 0x32_0032),
            (133, BASE),
            (144, 0x2004_4008),
            (145, 0x1100_8008),
            (146, 50),
            (147, 0x0800_0000),
            (148, 58),
            (149, 0x0c00_0000),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ])
    }

    #[test]
    fn resident_convolution_checks_geometry_and_extents() {
        let conv = depthwise_five_command();
        let past_sram = (SRAM_BYTES / UNIT) as u32;
        rejects_words(
            &conv,
            &[
                (103, 3, "input offset lies outside its block"),
                (104, 4, "result offset lies outside its block"),
                (106, past_sram, "SRAM residual range"),
                (114, 1, "invalid result block pitch"),
                (120, 0x0301_0001, "convolution result overlaps an input"),
                (120, 0x0303_0001, "convolution result overlaps a residual"),
                (125, 0x41, "strided result needs residency"),
                (210, 1, "unsupported value 0x1"),
            ],
        );
        rejects(&conv, &[(97, 0x40_0003), (103, past_sram)], 103, "SRAM input range");
        rejects(&conv, &[(104, past_sram), (113, 0x2000_0000), (114, 0)], 104, "SRAM result range");
        rejects(&conv, &[(92, 0x8101_0100), (99, 0x80_2940)], 99, "unsupported filter geometry");

        let mut in_gap = conv.clone();
        for (word, value) in [(103, 0), (104, 3), (120, 0x0301_0001)] {
            in_gap.set(word, value);
        }
        decoded(&mut in_gap).unwrap();
        rejects(&in_gap, &[(104, 2)], 120, "convolution result overlaps an input");

        let mut float = conv.clone();
        for (word, value) in [
            (0, 0x2008),
            (13, 0x1_0280),
            (14, 0),
            (15, 0),
            (21, 0),
            (99, 0x1_18c0),
            (100, 0x04_1041),
            (101, 0x21),
            (102, 0x41_0000),
            (103, 0),
            (104, 0),
            (106, 0),
            (113, 0x2000_0004),
            (114, 8),
            (116, 16),
            (118, 0x1e04),
            (120, 0x3f02_0001),
            (125, 0x41),
        ] {
            float.set(word, value);
        }
        decoded(&mut float).unwrap();
        rejects_words(&float, &[(99, 0x1_2940, "unsupported filter geometry"), (210, 4, "unsupported value 0x4")]);

        let mut wide = conv.clone();
        for (word, value) in [
            (83, 256),
            (93, 0x400_0003),
            (95, 0x2_0002),
            (96, 4),
            (98, 0x2_0080),
            (100, 2 << 18 | 2 << 12 | 2 << 6 | 2),
            (103, 2),
            (104, 2),
            (106, 2),
            (113, 0x2000_0004),
            (114, 6),
            (116, 8),
            (119, 0x2000_0001),
        ] {
            wide.set(word, value);
        }
        decoded(&mut wide).unwrap();
        rejects_words(
            &wide,
            &[
                (101, 0x1_0021, "unsupported gap between input blocks"),
                (102, 0x41_0001, "residual block gaps require resident rows"),
                (103, 1, "input offset does not start a row"),
                (106, 1, "residual offset requires resident rows"),
            ],
        );
        let load = [(134, 0xc001_0004), (135, 4), (137, 4), (138, BASE + 0x1800)];
        rejects(&conv, &load, 102, "residual block gaps require resident rows");
        let mut no_gap = conv.clone();
        no_gap.set(102, 0x41_0000);
        rejects(&no_gap, &load, 106, "residual offset requires resident rows");
    }

    #[test]
    fn depthwise_five_uses_resident_input_residual_and_result_pitches() {
        let mut conv = depthwise_five_command();
        let step = decoded(&mut conv).unwrap();
        let mut both = conv.clone();
        for word in 83..=125 {
            both.set(word + 85, conv.get(word));
        }
        both.set(189, 3);
        both.set(205, 0x0302_3f3f);
        both.set(210, 5);
        let interleaved = decoded(&mut both).unwrap();
        assert_eq!(interleaved.writes()[1..], [1, 6, 3, 8].map(|i| (2 * BANK_BYTES + i * UNIT, 2 * UNIT)),);
        rejects(&both, &[(189, 2)], 205, "convolution results overlap");
        rejects(&both, &[(205, 0x0302_3f02)], 120, "convolution result overlaps an input");

        for (word, value) in [
            (13, 0x1_0288),
            (21, 0),
            (101, 0x21),
            (102, 0x41_0000),
            (103, 0),
            (106, 0),
            (120, 0x3f02_0001),
            (187, 0x41_0000),
            (188, 0),
            (191, 0),
            (205, 0x3f02_3f3f),
            (219, 0xc001_0006),
            (220, 6),
            (222, 6),
            (223, BASE + 0x800),
        ] {
            both.set(word, value);
        }
        both.set(186, 0x21);
        decoded(&mut both).unwrap();
        rejects_words(&both, &[(186, 0x2_0021, "a gap between input blocks that this command loads")]);
        rejects(&both, &[(219, 0xc001_0007), (220, 7), (222, 7)], 219, "convolution load differs from the operand extent");
        rejects(&both, &[(101, 0x1_0021), (103, 1)], 219, "convolution load overlaps another operand");

        conv.set(125, 0x41);
        conv.set(113, 0x2000_0000);
        conv.set(114, 0);
        conv.set(104, 9);
        let contiguous = decoded(&mut conv).unwrap();

        let mut weights = vec![0; 66 * UNIT];
        weights[12 * UNIT..13 * UNIT].fill(1);
        weights[37 * UNIT..38 * UNIT].fill(1);
        for word in weights[50 * UNIT..58 * UNIT].as_chunks_mut::<4>().0 {
            *word = ONE.to_le_bytes();
        }
        let mut m = machine();
        m.weights = &weights;
        for (base, unit, len, v) in [(1, 1, 3, 2), (1, 6, 3, 5), (3, 1, 2, 10), (3, 5, 2, 20)] {
            m.write_sram(base * BANK_BYTES + unit * UNIT, &vec![v; len * UNIT], Kind::I8);
        }
        m.run(&step).unwrap();
        let result = 2 * BANK_BYTES;
        assert_eq!(m.sram.read(result + UNIT, 2 * UNIT, Kind::I8).unwrap(), [12; 2 * UNIT]);
        assert_eq!(m.sram.read(result + 6 * UNIT, 2 * UNIT, Kind::I8).unwrap(), [25; 2 * UNIT]);
        assert!(m.sram.read(result + 3 * UNIT, UNIT, Kind::I8).is_none());
        m.run(&interleaved).unwrap();
        assert_eq!(m.sram.read(result + 3 * UNIT, 2 * UNIT, Kind::I8).unwrap(), [12; 2 * UNIT]);
        assert_eq!(m.sram.read(result + 8 * UNIT, 2 * UNIT, Kind::I8).unwrap(), [25; 2 * UNIT]);
        m.run(&contiguous).unwrap();
        assert_eq!(m.sram.read(result + 11 * UNIT, 2 * UNIT, Kind::I8).unwrap(), [25; 2 * UNIT]);

        for (word, value) in [(13, 0x1_038e), (21, 0), (102, 0x41_0000), (106, 0), (120, 0x3f02_0001), (125, 0x45), (210, 4)] {
            conv.set(word, value);
        }
        for word in 144..150 {
            conv.set(word + 6, conv.get(word));
        }
        conv.set(153, 0x1000_0000);
        conv.set(155, 0x1400_0000);
        let idle = decoded(&mut conv).unwrap();
        assert_eq!(idle.prefixes[1].mem, 1);
        conv.set(210, 0x40);
        conv.set(215, 0x4001);
        conv.set(216, 0x32_0032);
        conv.set(218, BASE + 0x2000);
        assert_eq!(decoded(&mut conv).unwrap().fetches.len(), 2);
        rejects_words(&conv, &[(218, BASE, "load or fetch destinations overlap")]);
    }

    /// A 1x1 layer of 64 zero-weight channels on two pixels. `lanes` have weights, and layer 1 loaded every scale.
    fn layer(lanes: usize, layer: usize, kind: Kind) -> (Machine<'static>, Dot) {
        let mut m = machine();
        m.write_sram(0, &[1; 128], Kind::I8);
        m.write_sram(TILE, &vec![0; 64 * lanes], Kind::Weight);
        let fetch = Fetch { command: 0, word: 130, source: 0, dest: TILE, len: 64 * lanes, bits: 8, partial: lanes % 64, float: false };
        m.tiles.insert(TILE, Box::leak(Box::new(fetch)));
        m.prefix[0].fill(Some(Coefficient::loaded(1.0, 2.0, 1)));
        let pe = Pe {
            base: 0,
            source: 0,
            weights: TILE,
            dest: OUT,
            scale_mem: 0,
            bias_mem: 0,
            scale_pos: 0,
            channels: 64,
            filter_channels: 64,
            outputs: 64,
            window: window(2, 2),
            residual: None,
            residual_stride: 2,
            in_stride: 2,
            out_stride: None,
            out_interleaved: false,
            loose_input: None,
            loose_result: None,
        };
        (
            m,
            Dot {
                layer,
                pes: vec![pe],
                kind,
                activation: Activation::None,
                residual: None,
                average: None,
                affine: None,
                tensor_weights: false,
                biased: true,
            },
        )
    }

    #[test]
    fn residuals_and_global_averages_keep_unknown_lanes() {
        let (mut m, mut op) = layer(64, 1, Kind::I8);
        m.write_sram_lanes(RESIDUAL, &[1; 128], Kind::I8, &[KNOWN, without(5)]);
        op.residual = Some((1.0, false));
        op.pes[0].residual = Some(RESIDUAL);
        assert_eq!(m.dot(&op, &op.pes[0]).unwrap().1, [KNOWN, without(5)]);
        op.average = Some(1 << 23);
        assert_eq!(m.dot(&op, &op.pes[0]).unwrap().1, [without(5)]);
        op.pes[0].dest = TILE + 63 * UNIT;
        assert!(
            matches!(m.dot(&op, &op.pes[0]), Err(Error::Command { word: 120, reason, .. }) if reason.contains("overlaps a weight tile"))
        );
    }

    #[test]
    fn pe1_dot_uses_its_own_scale_and_only_a_current_shared_bias() {
        let (mut m, mut op) = layer(64, 2, Kind::I8);
        m.sram.write(TILE, &[1; 64 * 64], Kind::Weight);
        let values = [0.25f32, 0.125, 3.0, 7.0].map(|v| v.to_le_bytes().repeat(64)).concat();
        m.weights = &values;
        let plane = |layer, mem, scale, bias| Prefix { layer, mem, scale, bias, count: 1, len: 256, stride: 256 };
        m.load_prefix(&plane(2, 0, 0, Some(512)));
        // PE1 has a stale local bias of 7. Its own scale is 1/8 and the shared bias is 3.
        m.load_prefix(&plane(1, 1, 256, Some(768)));
        m.load_prefix(&plane(2, 1, 256, None));
        let pe = &mut op.pes[0];
        pe.base = 85;
        pe.scale_mem = 1;
        pe.bias_mem = 0;
        let (y, known) = m.dot(&op, &op.pes[0]).unwrap();
        assert_eq!(y, [11; 128]);
        assert_eq!(known, [KNOWN; 2]);

        m.load_prefix(&plane(1, 0, 0, Some(512)));
        assert!(m.dot(&op, &op.pes[0]).is_err());
        m.load_prefix(&plane(2, 0, 0, None));
        assert!(m.dot(&op, &op.pes[0]).is_err());
    }

    #[test]
    fn only_plain_fp32_results_return_the_bias_of_an_earlier_layer() {
        const FIRST_16: u64 = (1 << 16) - 1;
        // Layer 1 loaded the scales, so all lanes of its own full group are known.
        let (m, op) = layer(64, 1, Kind::I8);
        assert_eq!(m.dot(&op, &op.pes[0]).unwrap().1, [KNOWN; 2]);
        // Layer 2 reads the old values: past a partial group, and in a full group padded with zeros.
        for lanes in [16, 64] {
            let own = |m: &mut Machine| m.prefix[0][..16].fill(Some(Coefficient::loaded(1.0, 3.0, 2)));
            let (mut m, op) = layer(lanes, 2, Kind::I8);
            own(&mut m);
            assert_eq!(m.dot(&op, &op.pes[0]).unwrap().1, [FIRST_16; 2]);

            let (mut m, mut op) = layer(lanes, 2, Kind::F32);
            own(&mut m);
            m.write_sram(RESIDUAL, &[0; 128], Kind::I8);
            let run = |op: &Dot| {
                let out = m.dot(op, &op.pes[0]).unwrap().0;
                (0..64).map(|i| f32_at(&out, i)).collect::<Vec<_>>()
            };
            assert!(run(&op).iter().enumerate().all(|(i, &y)| y == if i < 16 { 3.0 } else { 2.0 }));
            op.activation = Activation::Clamp { floor: 0.0, ceil: 9.0 };
            assert!(run(&op).iter().enumerate().all(|(i, y)| y.is_nan() == (i >= 16)));
            op.activation = Activation::None;
            op.residual = Some((1.0, false));
            op.pes[0].residual = Some(RESIDUAL);
            assert!(run(&op).iter().enumerate().all(|(i, y)| y.is_nan() == (i >= 16)));
        }
    }
    #[test]
    fn fp32_compaction_and_expansion_use_each_row_pitch() {
        let mut compact = vector_command(
            4,
            &[
                (0, 0x2020),
                (1, 0x4000_0000),
                (13, 0x80),
                (17, ONE),
                (83, 1),
                (85, 0x4_0002),
                (86, 0x8_0002),
                (87, 0x2_0000),
                (116, 4),
                (118, 4),
                (120, 0x3f01_3f00),
                (125, 5),
            ],
        );
        let c = decoded(&mut compact).unwrap();
        compact.set(87, 0x3_0000);
        assert!(matches!(decoded(&mut compact), Err(Error::Command { word: 87, .. })));
        let expand = decoded(&mut vector_command(
            4,
            &[
                (0, 0x2020),
                (1, 0x4000_0000),
                (13, 0x80),
                (17, ONE),
                (85, 0x4_0000),
                (113, 0x2000_0002),
                (114, 4),
                (116, 4),
                (118, 4),
                (120, 0x3f02_3f01),
                (125, 5),
            ],
        ))
        .unwrap();
        let mut m = machine();
        let x: Vec<_> = (0..256).flat_map(|i| (i as f32).to_le_bytes()).collect();
        m.write_sram(0, &x, Kind::F32);
        m.run(&c).unwrap();
        m.run(&expand).unwrap();
        let bytes = m.sram.read(2 * BANK_BYTES, 8 * UNIT, Kind::F32).unwrap();
        assert_eq!([0, 31, 64, 95].map(|i| f32_at(bytes, i)), [0.0, 31.0, 128.0, 159.0]);
        assert!([32, 63, 96, 127].iter().all(|&i| f32_at(bytes, i).is_nan()));
    }

    #[test]
    fn affine_input_conversion_can_read_resident_fp32_rows() {
        let mut cmd = vector_command(
            2,
            &[
                (0, 0x820),
                (1, 0x4000_0000),
                (13, 0x60_0088),
                (14, 127),
                (15, 0xffff_ff80),
                (17, ONE),
                (83, 129),
                (85, 0x8_0004),
                (86, 0x4_0002),
                (87, 0x4_0000),
                (94, 0x40_0040),
                (95, 0x2_0001),
                (96, 2),
                (97, 0x3_0002),
                (98, 0x1_0000),
                (101, 0x21),
                (113, 0x2000_0000),
                (116, 2),
                (118, 0x1e00),
                (119, 0x4000_0001),
                (120, 0x3f01_3f00),
                (125, 5),
            ],
        );
        let step = decoded(&mut cmd).unwrap();
        rejects_words(&cmd, &[(97, 0x0041_0002, "unsupported conversion input shape"), (120, 0x3f00_3f00, "conversion operands overlap")]);
        rejects(&cmd, &[(134, 0x4001_0004), (135, 4), (137, 4), (138, BASE)], 134, "transfer size differs from conversion shape");
        rejects(
            &cmd,
            &[(134, 0xc001_0008), (135, 8), (137, 8), (138, BASE), (139, 0x4001_0001), (140, 1), (142, 1), (143, BASE + 0x1800)],
            141,
            "OUTPUT store overlaps a load",
        );
        let mut m = machine();
        assert!(matches!(m.run(&step), Err(Error::Command { word: 120, .. })));
        let x: Vec<_> = (0..128).flat_map(|i| (i as f32).to_le_bytes()).collect();
        m.write_sram(0, &x, Kind::F32);
        m.run(&step).unwrap();
        let (out, lanes) = m.sram_lanes(BANK_BYTES, 2 * UNIT, Kind::I8, 120).unwrap();
        assert_eq!((&out[..3], &out[64..67]), (&[0, 1, 2][..], &[64, 65, 66][..]));
        assert_eq!(lanes, [7, 7]);

        for (word, value) in [(1, 0x4040_2000), (13, 0x60_1088), (54, ONE), (70, ONE)] {
            cmd.set(word, value);
        }
        let table = decoded(&mut cmd).unwrap();
        rejects_words(&cmd, &[(17, 2.0f32.to_bits(), "expected 0x3f800000")]);
        m.run(&table).unwrap();
        let (out, lanes) = m.sram_lanes(BANK_BYTES, 2 * UNIT, Kind::I8, 120).unwrap();
        assert_eq!((&out[..3], &out[64..67]), (&[1, 2, 3][..], &[65, 66, 67][..]));
        assert_eq!(lanes, [7, 7]);
    }

    #[test]
    fn int8_copies_transpose_units_from_dram_or_sram() {
        let mut cmd = command(&[
            (0, 0x808),
            (1, 0x2040_2000),
            (13, 0x88),
            (14, 127),
            (15, 0xffff_ff80),
            (17, ONE),
            (83, 1),
            (85, 0x6_0001),
            (86, 0x3_0002),
            (87, 0x1_0000),
            (92, 0x8001_0004),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (116, 6),
            (120, 0x3f01_3f00),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let resident = decoded(&mut cmd).unwrap();
        rejects(&cmd, &[(125, 1)], 125, "unsupported value");
        for (word, value) in [(134, 0xc001_0006), (135, 6), (137, 6), (138, BASE)] {
            cmd.set(word, value);
        }
        let loaded = decoded(&mut cmd).unwrap();
        cmd.set(125, 1);
        let dram_only = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (86, 0x0003_0000, "INT8 copy rows disagree"),
                (87, 0x0002_0000, "expected 0x10000"),
                (138, BASE + 1, "INT8 copy loads into the wrong bank"),
            ],
        );
        let mut short = cmd.clone();
        for (word, value) in [(134, 0xc001_0005), (135, 5), (137, 5)] {
            short.set(word, value);
        }
        assert!(decoded(&mut short).unwrap_err().to_string().contains("INT8 load differs from the copy size"));
        rejects(&cmd, &[(134, 0xc002_0003), (135, 3), (137, 3)], 125, "unsupported value");
        let mut m = machine();
        assert!(matches!(m.run(&resident), Err(Error::Command { word: 120, .. })));
        let x = (0..6).flat_map(|i| [0xab + i; UNIT]).collect::<Vec<_>>();
        m.output = Memory::new(x.len()).unwrap();
        m.output.write(0, &x, Kind::I8);
        for step in [&loaded, &resident, &dram_only] {
            m.run(step).unwrap();
            let out = m.sram.read(BANK_BYTES, x.len(), Kind::I8).unwrap();
            assert_eq!([0, 1, 2, 3, 4, 5].map(|i| out[i * UNIT]), [0xab, 0xae, 0xac, 0xaf, 0xad, 0xb0]);
        }
    }

    #[test]
    fn grouped_int8_transpose_and_interleave_preserve_lane_validity() {
        let mut cmd = command(&[
            (0, 0x808),
            (1, 0x2000_0000),
            (4, 0x8000_0000),
            (5, 0x3_0000),
            (6, 0x0402_0000),
            (92, 0x8001_0008),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x2000_0040),
            (114, 2),
            (120, 0x3f01_3f00),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let transpose = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (6, 0x0400_0000, "invalid transpose group count"),
                (113, 0x2000_0080, "expected 0x20000040"),
                (120, 0x3f00_3f00, "INT8 transpose operands overlap"),
                (125, 1, "unsupported value"),
                (210, 4, "unsupported word"),
            ],
        );
        for (word, value) in [(134, 0xc001_0006), (135, 6), (137, 6), (138, BASE)] {
            cmd.set(word, value);
        }
        cmd.set(210, 4);
        let loaded = decoded(&mut cmd).unwrap();
        rejects(&cmd, &[(210, 8)], 210, "unsupported value");
        rejects(&cmd, &[(138, BASE + 1)], 134, "transpose load differs from its input");
        cmd.set(134, 0x4001_0006);
        let limits = Limits::of_one(Kind::I8, 512, None, 512, 8192);
        let error = decode(0, cmd.seal(), None, &limits).expect_err("INT8 transpose accepted an INPUT load");
        assert!(matches!(&error, Error::Command { word: 134, reason, .. } if reason == "INT8 transpose loads only from OUTPUT"), "{error}");
        let mut cmd = command(&[
            (0, 0x808),
            (1, 0x2040_2000),
            (13, 0x88),
            (14, 127),
            (15, 0xffff_ff80),
            (17, ONE),
            (85, 0x4_0000),
            (92, 0x8001_0004),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x4000_0001),
            (114, 2),
            (115, 2),
            (116, 0x1_0004),
            (120, 0x3f02_3f01),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let interleave = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (114, 3, "invalid INT8 interleave geometry"),
                (116, 4, "expected 0x10004"),
                (120, 0x3f01_3f01, "INT8 interleave operands overlap"),
            ],
        );
        let mut m = machine();
        let mut x = [0; 6 * UNIT];
        for (i, row) in x.as_chunks_mut::<UNIT>().0.iter_mut().enumerate() {
            row[..2].copy_from_slice(&[i as u8, 10 + i as u8]);
        }
        m.write_sram_lanes(0, &x, Kind::I8, &[3, 1, 3, 3, 3, 3]);
        m.write_sram(BANK_BYTES, &[99; 4 * UNIT], Kind::I8);
        m.run(&transpose).unwrap();
        m.output = Memory::new(x.len()).unwrap();
        m.output.write_lanes(0, &x, Kind::I8, &[3, 1, 3, 3, 3, 3]);
        m.run(&loaded).unwrap();
        m.run(&interleave).unwrap();
        let (out, lanes) = m.sram_lanes(2 * BANK_BYTES, 4 * UNIT, Kind::I8, 120).unwrap();
        let rows: Vec<_> = out.as_chunks::<UNIT>().0.iter().map(|row| &row[..3]).collect();
        assert_eq!(rows, [&[0, 1, 2], &[3, 4, 5], &[10, 11, 12], &[13, 14, 15]]);
        assert_eq!(lanes, [7, 7, 5, 7]);
    }

    #[test]
    fn dense_seven_uses_kernel_taps_at_both_strides() {
        let mut conv = command(&[
            (0, 0x808),
            (1, 0x2000_0000),
            (13, 0x1_0288),
            (14, 127),
            (15, 0xffff_ff80),
            (83, 128),
            (92, 0x8102_0100),
            (93, 0x800_0000),
            (94, 0x40_0040),
            (95, 0x1_0002),
            (96, 2),
            (97, 0x2_0007),
            (98, 0x9_0040),
            (99, 0x2_39c0),
            (102, 0x41_0000),
            (113, 0x2000_0000),
            (116, 2),
            (118, 0x1e00),
            (119, 0x2000_0001),
            (120, 0x3f01_0200),
            (125, 0x41),
            (130, 0x4001),
            (131, 0x62_0062),
            (133, BASE + 0x1000),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let mut weights = vec![0; 98 * UNIT];
        weights[48 * UNIT..49 * UNIT].fill(1);
        weights[97 * UNIT..98 * UNIT].fill(2);
        conv.set(101, 0x21);
        rejects_words(
            &conv,
            &[
                (99, 0x2_4200, "unsupported filter geometry"),
                (100, 4, "unsupported convolution padding"),
                (101, 0, "unsupported stride"),
                (92, 0x8100_0100, "unsupported pixel chunk"),
            ],
        );
        rejects(&conv, &[(92, 0x8001_0101), (93, 0x0400_0001), (99, 0x1_39c0), (131, 0x31_0031)], 99, "unsupported filter geometry");
        for (stride, want) in [(1, 21), (2, 24)] {
            conv.set(101, 0x21 * stride);
            let step = decoded(&mut conv).unwrap();
            let mut m = machine();
            m.weights = &weights;
            let mut input = [0; 7 * 9 * UNIT];
            for (i, row) in input.as_chunks_mut::<UNIT>().0.iter_mut().enumerate() {
                row[..2].fill((i % 9) as u8 + 1);
            }
            m.write_sram(0, &input, Kind::I8);
            m.prefix[0].fill(Some(Coefficient::loaded(1.0, 0.0, 0)));
            m.run(&step).unwrap();
            let bytes = m.sram.read(OUT, 2 * UNIT, Kind::I8).unwrap();
            assert_eq!(&bytes[..UNIT], &[18; UNIT]);
            assert_eq!(&bytes[UNIT..], &[want; UNIT]);
        }
    }

    #[test]
    fn store_segments_use_their_own_sram_and_dram_pitches() {
        let mut cmd = command(&[(0, 0x800), (120, NONE), (125, 2), (139, 0x4002_0001), (140, 2), (142, 3), (143, BASE)]);
        let step = decoded(&mut cmd).unwrap();
        let mut m = machine();
        m.output = Memory::new(3 * UNIT).unwrap();
        m.write_sram(0, &[11; UNIT], Kind::I8);
        assert!(matches!(m.run(&step), Err(Error::Command { word: 143, .. })));
        m.write_sram(3 * UNIT, &[17; UNIT], Kind::I8);
        m.run(&step).unwrap();
        assert_eq!(m.output.read(0, UNIT, Kind::I8).unwrap(), [11; UNIT]);
        assert_eq!(m.output.read(2 * UNIT, UNIT, Kind::I8).unwrap(), [17; UNIT]);
        assert!(m.output.read(UNIT, UNIT, Kind::I8).is_none());
        rejects_words(
            &cmd,
            &[
                (140, 0, "DMA segments overlap"),
                (141, 7, "OUTPUT range"),
                (142, 0, "SRAM store segments overlap"),
                (94, 0x41_0000, "invalid store channel descriptor"),
            ],
        );
        rejects(&cmd, &[(224, 0x4001_0001), (225, 1), (227, 1), (228, BASE + 1)], 226, "OUTPUT stores overlap");
        for b in [0, 85] {
            let mut single = command(&[(0, 0x800), (120, NONE), (139 + b, 0x4001_0002), (140 + b, 2), (142 + b, 2), (143 + b, BASE)]);
            decoded(&mut single).unwrap();
            rejects_words(&single, &[(142 + b, 3, "single-segment SRAM store pitch differs from its length")]);
        }
    }

    #[test]
    fn standalone_global_average_reads_each_pe_channel_slice() {
        let mut cmd = command(&[(0, 0x808), (1, 0x2000_0100), (10, 0x4000_0000), (11, 2), (12, 1 << 23)]);
        for b in [0, 85] {
            for (word, value) in [
                (83, 64),
                (92, 0x8001_0001),
                (94, 0x80_0040),
                (95, 0x1_0001),
                (96, 1),
                (97, 0x40_0002),
                (98, 0x1_0000),
                (101, 0x21),
                (102, 0x41_0000),
                (113, 0x2000_0000),
                (116, 1),
                (118, 0x1e00),
                (119, 0x4000_0001),
                (125, 5),
            ] {
                cmd.set(word + b, value);
            }
        }
        cmd.set(120, 0x3f01_3f00);
        cmd.set(205, 0x3f02_3f00);
        cmd.set(188, 2);
        let step = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (11, 0, "invalid average window size"),
                (12, 0, "expected 0x800000"),
                (188, 3, "invalid global average channel offset"),
                (188, 4, "invalid global average channel offset"),
                (205, 0x3f00_3f00, "pool/resize result overlaps an input"),
                (205, 0x3f01_3f00, "pool/resize results overlap"),
            ],
        );
        let mut m = machine();
        for (i, x) in [0, 3, -2, -3].into_iter().enumerate() {
            m.write_sram(i * UNIT, &[x as u8; UNIT], Kind::I8);
        }
        m.run(&step).unwrap();
        assert_eq!(m.sram.read(BANK_BYTES, UNIT, Kind::I8).unwrap(), [2; UNIT]);
        assert_eq!(m.sram.read(2 * BANK_BYTES, UNIT, Kind::I8).unwrap(), [(-3i8) as u8; UNIT]);
    }

    #[test]
    fn strided_result_without_residency_needs_a_matching_store_or_tile() {
        let mut cmd = depthwise_five_command();
        cmd.set(125, 0x41);
        let mut store = command(&[(0, 0x800), (2, 1), (120, NONE), (139, 0x4002_0002), (140, 2), (142, 5), (143, BASE + 0x1001)]);
        let step = decoded_before(&mut cmd, Some(store.seal())).unwrap();
        assert_eq!(step.writes()[1..], [(TILE + UNIT, 2 * UNIT), (TILE + 6 * UNIT, 2 * UNIT)]);
        for (word, value) in [(2, 0x0001_0001), (142, 4), (143, BASE + 0x1000)] {
            let mut wrong = store.clone();
            wrong.set(word, value);
            assert!(matches!(decoded_before(&mut cmd, Some(wrong.seal())), Err(Error::Command { word: 125, .. })));
        }
        let mut tile = cmd.clone();
        tile.set(2, 1);
        tile.set(104, 11);
        decoded_before(&mut cmd, Some(tile.seal())).unwrap();
        tile.set(104, 10);
        assert!(matches!(decoded_before(&mut cmd, Some(tile.seal())), Err(Error::Command { word: 125, .. })));
        // another MAC that keeps its result in a bank of its own
        let output = cmd.get(120).to_le_bytes()[2];
        let banks = |bank: u8| {
            let mut b = cmd.get(120).to_le_bytes();
            b[2] = bank;
            u32::from_le_bytes(b)
        };
        let mut mac = tile.clone();
        mac.set(125, 5);
        mac.set(120, banks(output + 1));
        decoded_before(&mut cmd.clone(), Some(mac.seal())).unwrap();
        for (word, value) in [(125, 1), (13, 0x88), (120, banks(output)), (120, banks(0x3f)), (2, 0x1_0001)] {
            let mut wrong = mac.clone();
            wrong.set(word, value);
            assert!(matches!(decoded_before(&mut cmd.clone(), Some(wrong.seal())), Err(Error::Command { word: 125, .. })));
        }
    }

    #[test]
    fn grouped_fp32_rows_transpose_chunks_and_use_unit_offsets() {
        let mut cmd = vector_command(
            8,
            &[
                (0, 0x2020),
                (1, 0x4000_0000),
                (13, 0x80),
                (17, ONE),
                (83, 1),
                (84, 1),
                (85, 0x8_0002),
                (86, 0x4_0002),
                (87, 0x2_0000),
                (104, 2),
                (116, 8),
                (118, 4),
                (120, 0x3f01_3f00),
                (125, 5),
            ],
        );
        let first = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (17, ONE + 1, "expected 0x3f800000"),
                (84, u32::MAX, "SRAM input range"),
                (104, u32::MAX, "SRAM result range"),
                (86, 0x0004_0000, "empty compact copy"),
                (86, 0x0004_0001, "FP32 copy groups exceed the input pitch"),
                (87, 0, "expected 0x20000"),
            ],
        );
        rejects(&cmd, &[(125, 1)], 104, "destination offset requires a resident FP32 result");
        for (word, v) in [(84, 2), (104, 0), (113, 0x2000_0004), (114, 4), (120, 0x3f02_3f01)] {
            cmd.set(word, v);
        }
        let second = decoded(&mut cmd).unwrap();
        rejects_words(&cmd, &[(114, 3, "expected 0x4")]);
        let mut m = machine();
        let x: Vec<_> = (0..128).flat_map(|i| (i as f32).to_le_bytes()).collect();
        m.write_sram(UNIT, &x, Kind::F32);
        m.run(&first).unwrap();
        let out = m.sram.read(BANK_BYTES + 2 * UNIT, 8 * UNIT, Kind::F32).unwrap();
        assert_eq!([0, 32, 64, 96].map(|i| f32_at(out, i)), [0., 64., 32., 96.]);
        m.run(&second).unwrap();
        assert_eq!(m.sram.read(2 * BANK_BYTES, 8 * UNIT, Kind::F32).unwrap(), x);
    }

    #[test]
    fn secondary_prefetch_reads_fp32_input() {
        let mut cmd = command(&[(120, NONE), (126, 0x0101_0001), (127, 1), (128, 2), (129, BASE)]);
        let step = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (126, 0x0101_0000, "empty DMA transfer"),
                (128, 8, "INPUT range"),
                (129, BASE - 1, "expected a 64-byte SRAM unit address"),
                (129, BASE + 18 * 0x800, "SRAM range"),
                (124, 1, "unsupported word"),
            ],
        );
        let mut m = machine();
        m.input = Memory::new(3 * UNIT).unwrap();
        m.input.write(2 * UNIT, &1.5f32.to_le_bytes().repeat(16), Kind::F32);
        m.run(&step).unwrap();
        let bytes = m.sram.read(0, UNIT, Kind::F32).unwrap();
        assert_eq!(f32_at(bytes, 15), 1.5);
    }

    #[test]
    fn concatenation_prefetch_tags_the_constant_and_sram_copies_preserve_it() {
        let mut cmd = command(&[
            (120, NONE),
            (125, 0x40),
            (126, 0x0301_0001),
            (127, 1),
            (129, BASE),
            (130, 0x4001),
            (131, 0x1_0001),
            (133, BASE + 2),
            (134, 0xc001_0001),
            (135, 1),
            (136, 1),
            (137, 1),
            (138, BASE + 1),
        ]);
        let load = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (129, BASE + 1, "concatenation must start at a bank"),
                (131, 0x0001_0002, "weight fetch length halves differ"),
                (132, 128, "WEIGHT range"),
                (133, BASE + 1, "concatenation slices or constant are out of order"),
            ],
        );
        let copy = decoded(&mut command(&[
            (120, NONE),
            (125, 0x40),
            (130, 0x5001),
            (131, 0x1_0001),
            (132, BASE + 2),
            (133, BASE + 4),
            (134, 0xd001_0001),
            (135, 1),
            (136, BASE + 4),
            (137, 1),
            (138, BASE + 5),
        ]))
        .unwrap();
        let mut m = machine();
        let weight = 3.0f32.to_le_bytes().repeat(16);
        m.weights = &weight;
        m.output = Memory::new(2 * UNIT).unwrap();
        m.output.write(0, &[0; 2 * UNIT], Kind::I8);
        assert!(matches!(m.run(&load), Err(Error::Command { word: 136, .. })));
        m.output.write(0, &[0; 2 * UNIT], Kind::F32);
        let invalid = f32::NAN.to_le_bytes().repeat(16);
        m.weights = &invalid;
        assert!(matches!(m.run(&load), Err(Error::Command { word: 132, .. })));
        m.weights = &weight;
        m.run(&load).unwrap();
        m.run(&copy).unwrap();
        assert_eq!(m.sram.read(5 * UNIT, UNIT, Kind::F32).unwrap(), weight);
        assert!(m.sram.read(5 * UNIT, UNIT, Kind::I8).is_none());
    }

    #[test]
    fn vector_add_repeats_one_operand_or_reads_pitched_constant_rows() {
        let mut cmd = vector_command(
            2,
            &[
                (0, 0x2020),
                (1, 0x4040_2000),
                (13, 0x6080),
                (17, ONE),
                (21, ONE),
                (83, 1),
                (85, 0x2_0001),
                (86, 0x1_0002),
                (87, 1),
                (88, 0x1_0000),
                (89, 0x2_0000),
                (113, 0x2000_0001),
                (114, 1),
                (115, 2),
                (116, 2),
                (118, 4),
                (120, 0x0201_3f00),
                (125, 5),
            ],
        );
        let repeat = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (85, 0x0002_0002, "invalid elementwise row shape"),
                (89, 0x0001_0000, "expected 0x20000"),
                (120, 0x0101_3f00, "vector result overlaps its first operand"),
                (120, 0x0200_3f00, "vector result overlaps its second operand"),
            ],
        );
        for (word, v) in
            [(1, 0x4000_0000), (86, 0x4_0002), (88, 0x1_0004), (125, 0x45), (130, 0x4001), (131, 0x8_0008), (133, BASE + 0x1000)]
        {
            cmd.set(word, v);
        }
        let pitched = decoded(&mut cmd).unwrap();
        rejects_words(&cmd, &[(114, 4, "expected 0x1"), (131, 0x0007_0007, "FP32 constant length differs from the operand pitch")]);
        rejects(&cmd, &[(120, 0x0001_3f00), (133, BASE)], 120, "vector operands overlap a load or fetch");
        let mut m = machine();
        let x: Vec<_> = (0..128).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let constant = 2.5f32.to_le_bytes().repeat(128);
        m.weights = &constant;
        m.write_sram(0, &x, Kind::F32);
        m.write_sram(2 * BANK_BYTES, &0.5f32.to_le_bytes().repeat(16), Kind::F32);
        m.run(&repeat).unwrap();
        assert_eq!(f32_at(m.sram.read(BANK_BYTES, 2 * UNIT, Kind::F32).unwrap(), 16), 16.5);
        m.run(&pitched).unwrap();
        assert_eq!(f32_at(m.sram.read(BANK_BYTES, 2 * UNIT, Kind::F32).unwrap(), 16), 66.5);
    }

    #[test]
    fn sram_broadcast_checks_the_live_width_and_clears_expanded_padding() {
        let mut cmd = command(&[
            (0, 0x2020),
            (1, 0x4000_0000),
            (13, 0x8080),
            (17, ONE),
            (21, ONE),
            (75, 0x0101_0009),
            (85, 0x0002_0000),
            (92, 0x8001_0004),
            (94, 0x0040_0000),
            (102, 0x0041_0000),
            (113, 0x2000_0001),
            (114, 4),
            (116, 2),
            (118, 4),
            (120, 0x0102_3f00),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x0040_0000),
            (187, 0x0041_0000),
        ]);
        let step = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (75, 0x0101_0000, "invalid broadcast"),
                (75, 0x0101_0010, "padded broadcast result expects nine or ten live values"),
                (114, 3, "expected 0x4"),
                (125, 1, "expected 0x5"),
            ],
        );
        for word in [113, 114] {
            cmd.set(word, 0);
        }
        cmd.set(125, 1);
        let add_subtract = [0x4080, 0xc080].map(|op| {
            cmd.set(13, op);
            rejects_words(&cmd, &[(17, ONE + 1, "expected 0x3f800000"), (18, 1, "expected 0x0")]);
            if op == 0x4080 {
                rejects_words(&cmd, &[(21, ONE + 1, "expected 0x3f800000")]);
            } else {
                cmd.set_f32(21, 0.5);
            }
            decoded(&mut cmd).unwrap()
        });
        let mut m = machine();
        m.write_sram(0, &4.0f32.to_le_bytes().repeat(32), Kind::F32);
        let mut bias = 0.0f32.to_le_bytes().repeat(16);
        bias[..4].copy_from_slice(&2.0f32.to_le_bytes());
        bias[4..8].copy_from_slice(&3.0f32.to_le_bytes());
        m.write_sram(OUT, &bias, Kind::F32);
        m.write_sram(TILE, &99.0f32.to_le_bytes().repeat(128), Kind::F32);
        m.run(&step).unwrap();
        let result = m.sram.read(TILE, 8 * UNIT, Kind::F32).unwrap();
        for (i, want) in [8.0, 12.0].into_iter().enumerate() {
            assert!((0..9).all(|j| f32_at(result, 64 * i + j) == want));
            assert!((9..64).all(|j| f32_at(result, 64 * i + j).is_nan()));
        }
        for (step, expected) in add_subtract.iter().zip([[6., 7.], [3., 2.5]]) {
            m.run(step).unwrap();
            let row = m.sram.read(TILE, 2 * UNIT, Kind::F32).unwrap();
            assert_eq!([0, 16].map(|i| f32_at(row, i)), expected);
            assert!(f32_at(row, 9).is_nan() && f32_at(row, 25).is_nan());
        }
    }

    #[test]
    fn paired_sram_tables_check_range_reduction_words() {
        let mut cmd = command(&[(0, 0x2020), (1, 0x4000_0000), (13, 0x1080), (17, ONE), (120, 0x3f02_3f00), (205, 0x3f03_3f01)]);
        for b in [0, 85] {
            for (word, value) in [(85, 0x0001_0000), (92, 0x8001_0004), (94, 0x0040_0000), (102, 0x0041_0000), (116, 1), (118, 4), (125, 1)]
            {
                cmd.set(word + b, value);
            }
        }
        for i in 0..15 {
            cmd.set_f32(24 + i, i as f32 + 1.0);
        }
        for word in 55..71 {
            cmd.set_f32(word, 2.0);
        }
        let plain = decoded(&mut cmd).unwrap();
        rejects_words(&cmd, &[(74, 0x0404_fcfc, "unsupported word")]);
        for (word, value) in [(71, 1), (72, cmd.get(38) >> 8), (73, cmd.get(24) >> 8), (74, 0x0404_fcfc)] {
            cmd.set(word, value);
        }
        let shifted = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[(72, 0, "expected 0x417000"), (74, 0x0404_fcfd, "unsupported value"), (177, 0x8001_000a, "expected 0x80010004")],
        );
        let mut m = machine();
        let operand = [0.5f32, 5.0, 16.0].into_iter().chain([0.0; 13]).flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        m.write_sram(0, &operand, Kind::F32);
        m.write_sram(OUT, &operand, Kind::F32);
        for (step, expected) in [(&plain, [2.0; 3]), (&shifted, [32.0, 2.0, 0.125])] {
            m.run(step).unwrap();
            for bank in [TILE, RESIDUAL] {
                let result = m.sram.read(bank, UNIT, Kind::F32).unwrap();
                assert_eq!([0, 1, 2].map(|i| f32_at(result, i)), expected);
            }
        }
    }

    #[test]
    fn row_constants_quantize_into_blocks_and_dequantize_back_to_rows() {
        let mut cmd = vector_command(
            4,
            &[
                (0, 0x820),
                (1, 0x4040_2000),
                (13, 0x60_6088),
                (14, 127),
                (15, 0xffff_ff80),
                (17, ONE),
                (21, ONE),
                (83, 129),
                (85, 0x10_0004),
                (86, 0x8_0002),
                (87, 0x4_0001),
                (88, 0x4_0008),
                (89, 0x2_0004),
                (94, 0x80_0080),
                (95, 0x2_0001),
                (96, 2),
                (97, 0x80_0002),
                (98, 0x1_0000),
                (101, 0x21),
                (113, 0x2000_0000),
                (116, 4),
                (118, 0x1e00),
                (119, 0x4000_0001),
                (120, 0x0201_3f00),
                (125, 0x45),
                (130, 0x4001),
                (131, 0x10_0010),
                (133, BASE + 0x1000),
            ],
        );
        let quantize = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (88, 0x0004_0004, "expected 0x40008"),
                (89, 0x0001_0004, "expected 0x20004"),
                (125, 0x41, "expected 0x45"),
                (120, 0x0202_3f00, "conversion result overlaps its constant"),
            ],
        );
        let dequantize = decoded(&mut command(&[
            (0, 0x2008),
            (1, 0x2080_2000),
            (13, 0x80),
            (17, 0.5f32.to_bits()),
            (83, 128),
            (85, 0x4_0000),
            (92, 0x8001_0004),
            (94, 0x80_0080),
            (95, 0x2_0001),
            (96, 2),
            (97, 0x80_0002),
            (98, 0x1_0000),
            (101, 0x21),
            (102, 0x41_0000),
            (113, 0x4000_0004),
            (114, 8),
            (115, 8),
            (116, 0x4_0010),
            (118, 0x1e04),
            (119, 0x4000_0001),
            (120, 0x3f03_3f01),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]))
        .unwrap();
        let mut m = machine();
        let x: Vec<_> = [2.0f32, 4.0, 6.0, 8.0].into_iter().flat_map(|x| x.to_le_bytes().repeat(64)).collect();
        let b: Vec<_> = [1.0f32, 2.0, 3.0, 4.0].into_iter().flat_map(|x| x.to_le_bytes().repeat(64)).collect();
        m.weights = &b;
        m.write_sram(0, &x, Kind::F32);
        m.run(&quantize).unwrap();
        let codes = m.sram.read(BANK_BYTES, 4 * UNIT, Kind::I8).unwrap();
        assert_eq!([0, 64, 128, 192].map(|i| codes[i]), [3, 9, 6, 12]);
        m.run(&dequantize).unwrap();
        let values = m.sram.read(3 * BANK_BYTES, 16 * UNIT, Kind::F32).unwrap();
        assert_eq!([0, 64, 128, 192].map(|i| f32_at(values, i)), [1.5, 3.0, 4.5, 6.0]);
    }

    #[test]
    fn fp32_transpose_uses_the_last_chunk_width() {
        let mut cmd = command(&[
            (0, 0x2008),
            (1, 0x2000_0000),
            (4, 0x8000_0000),
            (5, 0x1_0000),
            (6, 0x0602_0000),
            (92, 0x8001_0008),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (113, 0x2000_0020),
            (114, 19),
            (118, 4),
            (120, 0x3f01_3f00),
            (125, 1),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let step = decoded(&mut cmd).unwrap();
        cmd.set(6, 0x2002_0000);
        decoded(&mut cmd).unwrap(); // Earlier row encodings name the full chunk.
        rejects_words(&cmd, &[(6, 0x0802_0000, "unsupported value")]);
        let mut m = machine();
        let x: Vec<_> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
        m.write_sram(0, &x, Kind::F32);
        m.run(&step).unwrap();
        assert_eq!(f32_at(m.sram.read(BANK_BYTES + 18 * UNIT, UNIT, Kind::F32).unwrap(), 0), 18.);
        assert!(m.sram.read(BANK_BYTES + 19 * UNIT, UNIT, Kind::F32).is_none());
    }

    #[test]
    fn a_scale_of_zero_leaves_a_blank_area() {
        let mut cmd = command(&[
            (0, 0x2008),
            (1, 0x2080_2000),
            (13, 0x80),
            (83, 1),
            (85, 0x1_0001),
            (92, 0x8001_0004),
            (94, 0x40_0000),
            (102, 0x41_0000),
            (116, 4),
            (118, 4),
            (120, 0x3f01_3f00),
            (125, 5),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
            (210, 4),
        ]);
        let step = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (17, 0x3f80_0000, "expected 0x0"),
                (116, 5, "groups of four"),
                (85, 0x0004_0001, "expected 0x10001"),
                (210, 1, "unsupported value"),
                (120, 0x3f00_3f00, "operands of a blank dequantization overlap"),
            ],
        );
        // It needs no source values and hides what the area held before.
        let mut m = machine();
        m.write_sram(OUT, &[9; 4 * UNIT], Kind::I8);
        m.run(&step).unwrap();
        assert_eq!(m.sram_lanes(OUT, 4 * UNIT, Kind::I8, 120).unwrap().1, [0; 4]);
    }

    #[test]
    fn int8_mac_can_write_channel_groups_consecutively_per_pixel() {
        let cmd = &mut command(&[
            (0, 0x808),
            (1, 0x2000_0000),
            (13, 0x1_0288),
            (14, 127),
            (15, 0xffff_ff80),
            (83, 128),
            (92, 0x8102_0100),
            (93, 0x800_0000),
            (94, 0x80_0080),
            (95, 0x2_0001),
            (96, 2),
            (97, 0x2_0002),
            (98, 0x1_0080),
            (99, 0x2_0840),
            (101, 0x21),
            (102, 0x41_0000),
            (113, 0x4000_0001),
            (114, 2),
            (115, 2),
            (116, 0x1_0004),
            (118, 0x1e00),
            (119, 0x4000_0001),
            (120, 0x3f01_0200),
            (125, 0x41),
            (130, 0x4001),
            (131, 0x4_0004),
            (133, BASE + 0x1000),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let step = decoded(cmd).unwrap();
        rejects_words(
            cmd,
            &[
                (104, 1, "pixel-major INT8 output offset must name a row"),
                (114, 3, "expected 0x2"),
                (115, 1, "expected 0x2"),
                (116, 4, "expected 0x10004"),
            ],
        );
        let weights = [[1; UNIT], [0; UNIT], [3; UNIT], [0; UNIT]].concat();
        let mut m = machine();
        m.weights = &weights;
        m.write_sram(0, &[[2; UNIT], [3; UNIT]].concat(), Kind::I8);
        m.prefix[0].fill(Some(Coefficient::loaded(1.0, 0.0, 0)));
        m.run(&step).unwrap();
        let out = m.sram.read(OUT, 4 * UNIT, Kind::I8).unwrap();
        assert_eq!([0, 1, 2, 3].map(|i| out[i * UNIT]), [2, 6, 3, 9]);
    }

    #[test]
    fn fp32_mac_loads_its_input_beside_a_pitched_residual() {
        let mut cmd = command(&[
            (0, 0x2008),
            (1, 0x2000_0000),
            (13, 0x1_6280),
            (21, ONE),
            (83, 128),
            (92, 0x8102_0100),
            (93, 0x800_0000),
            (94, 0x80_0080),
            (95, 0x2_0001),
            (96, 2),
            (97, 0x40_0002),
            (98, 0x1_0080),
            (99, 0x40_0840),
            (101, 0x21),
            (102, 0x41_0001),
            (113, 0x4000_0004),
            (114, 8),
            (115, 8),
            (116, 0x4_0010),
            (118, 0x1e04),
            (119, 0x4000_0001),
            (120, 0x0301_0200),
            (125, 0x41),
            (130, 0x4001),
            (131, 0x80_0080),
            (133, BASE + 0x1000),
            (134, 0xc001_0002),
            (135, 2),
            (137, 2),
            (138, BASE),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
            (210, 0x40),
            (215, 0x4001),
            (216, 0x80_0080),
            (218, BASE + 0x2800),
            (219, 0xc001_0002),
            (220, 2),
            (221, 2),
            (222, 2),
            (223, BASE + 0x2000),
        ]);
        let mut next = cmd.clone();
        for (word, value) in [(2, 1), (120, 0x0301_0204), (126, 0), (134, 0)] {
            next.set(word, value);
        }
        let step = decoded_before(&mut cmd, Some(next.seal())).unwrap();
        rejects(&cmd, &[], 219, "unexpected prefetch");
        let mut wrong = cmd.clone();
        wrong.set(223, BASE + 0x2001);
        assert!(matches!(decoded_before(&mut wrong, Some(&next)), Err(Error::Command { word: 219, .. })));
        rejects_words(&cmd, &[(104, 1, "FP32 result tile crosses a row"), (114, 7, "invalid FP32 result row pitch")]);
        let mut pair = cmd.clone();
        for (word, value) in [
            (211, 0x0301_0002),
            (212, 2),
            (213, 0),
            (214, BASE + 0x2000),
            (219, 0xc002_0002),
            (220, 2),
            (221, 2),
            (222, 2),
            (223, BASE + 0x3000),
        ] {
            pair.set(word, value);
        }
        let mut consumer = next.clone();
        consumer.set(120, 0x0601_0504);
        consumer.set(102, 0x41_0000);
        consumer.set(130, 0);
        let joined = decoded_before(&mut pair, Some(consumer.seal())).unwrap();
        assert!(joined.loads.iter().any(|l| l.word == 211 && l.sram == 4 * BANK_BYTES));
        assert!(joined.loads.iter().any(|l| l.word == 219 && l.sram == 6 * BANK_BYTES));
        pair.set(214, BASE + 0x2001);
        assert!(matches!(decoded_before(&mut pair, Some(&consumer)), Err(Error::Command { word: 211, .. })));

        let weights = [0; 128 * UNIT];
        let mut m = machine();
        m.weights = &weights;
        m.output = Memory::new(4 * UNIT).unwrap();
        m.output.write(0, &[11; 4 * UNIT], Kind::I8);
        m.prefix[0].fill(Some(Coefficient::loaded(1.0, 0.0, 0)));
        for (unit, value) in [(0, 1), (1, 2), (3, 3), (4, 4)] {
            m.write_sram(3 * BANK_BYTES + unit * UNIT, &[value; UNIT], Kind::I8);
        }
        m.run(&step).unwrap();
        let out = m.sram.read(OUT, 16 * UNIT, Kind::F32).unwrap();
        assert_eq!([0, 64, 128, 192].map(|i| f32_at(out, i)), [1., 3., 2., 4.]);
        assert_eq!(m.sram.read(4 * BANK_BYTES, 2 * UNIT, Kind::I8).unwrap(), [11; 2 * UNIT]);
    }

    #[test]
    fn two_pe_reductions_read_live_columns_before_writing() {
        let mut cmd = command(&[(0, 0x2020), (1, 0x4080_2000), (120, 0x3f02_3f00), (205, 0x3f03_3f01)]);
        for b in [0, 85] {
            for (word, v) in
                [(92, 0x8001_000a), (94, 0x40_0000), (102, 0x41_0000), (116, 1), (118, 4), (121, 0x0500_0901), (122, 0x2_0002), (125, 1)]
            {
                cmd.set(word + b, v);
            }
        }
        let max = decoded(&mut cmd).unwrap();
        cmd.set(121, 0x0400_0901);
        cmd.set(206, 0x0400_0901);
        let sum = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (121, 0x0400_0801, "no recording covers a sum of this width"),
                (121, 0x0500_1001, "no recording covers a maximum of this width"),
                (121, 0x0400_0902, "unsupported value"),
                (122, 0x0002_0000, "invalid reduction extent"),
                (205, 0x3f02_3f01, "ALU results overlap"),
            ],
        );
        rejects(&cmd, &[(205, 0x3f03_3f02)], 120, "ALU result overlaps an operand");
        for (word, value) in [(125, 0x41), (130, 0x4001), (131, 0x0001_0001), (133, BASE + 0x2000)] {
            cmd.set(word, value);
        }
        let fetch = decoded(&mut cmd).unwrap();
        assert_eq!(fetch.fetches[0].len, UNIT);
        rejects_words(
            &cmd,
            &[
                (131, 0x0002_0002, "FP32 constant differs from the reduction row"),
                (133, BASE + 0x800, "FP32 constant fetch overlaps an ALU operand"),
                (133, BASE + 0x1000, "load or fetch overlaps a result"),
            ],
        );
        let mut m = machine();
        for (bank, rows) in [(0, [1., 2.]), (1, [3., 4.])] {
            let x: Vec<_> =
                rows.into_iter().flat_map(|v| (0..16).flat_map(move |i| (if i < 9 { v } else { 99.0f32 }).to_le_bytes())).collect();
            m.write_sram(bank * BANK_BYTES, &x, Kind::F32);
        }
        m.run(&max).unwrap();
        let row = |m: &Machine, bank| {
            let bytes = m.sram.read(bank * BANK_BYTES, UNIT, Kind::F32).unwrap();
            std::array::from_fn::<_, 16, _>(|i| f32_at(bytes, i))
        };
        assert_eq!(row(&m, 2)[..2], [1., 2.]);
        assert_eq!(row(&m, 3)[..2], [3., 4.]);
        assert!(row(&m, 3)[2..].iter().all(|x| x.is_nan()));
        m.run(&sum).unwrap();
        assert_eq!(row(&m, 2)[..2], [9., 18.]);
        assert_eq!(row(&m, 3)[..2], [27., 36.]);
        assert_eq!(row(&m, 3)[2..], [0.; 14]);
    }

    #[test]
    fn tensor_matrix_product_uses_int8_weights_and_pitched_fp32_rows() {
        let mut cmd = command(&[
            (0, 0x2008),
            (1, 0x2000_0000),
            (13, 0x80),
            (17, 0.5f32.to_bits()),
            (83, 128),
            (92, 0x8102_0100),
            (93, 0x800_0000),
            (94, 0x80_0040),
            (95, 0x2_0001),
            (96, 2),
            (97, 0x2_0002),
            (98, 0x1_0040),
            (99, 0x2_0840),
            (101, 0x21),
            (102, 0x41_0000),
            (104, 4),
            (113, 0x4000_0004),
            (114, 8),
            (115, 8),
            (116, 0x4_0008),
            (118, 0x1e04),
            (119, 0x4000_0001),
            (120, 0x3f01_0200),
            (125, 5),
            (126, 0x0301_0002),
            (127, 2),
            (129, BASE),
            (134, 0xc001_0002),
            (135, 2),
            (136, 2),
            (137, 2),
            (138, BASE + 0x1000),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let step = decoded(&mut cmd).unwrap();
        rejects_words(
            &cmd,
            &[
                (134, 0, "missing INT8 matrix operand"),
                (138, BASE + 0x1001, "INT8 matrix loads into the wrong bank"),
                (129, BASE + 1, "load destination disagrees with convolution input bank"),
            ],
        );
        rejects(&cmd, &[(134, 0xc001_0001), (135, 1), (137, 1)], 134, "INT8 matrix load differs from the weight geometry");
        rejects(&cmd, &[(120, 0x3f02_0200), (104, 0)], 120, "convolution result overlaps a matrix operand");
        let mut m = machine();
        m.output = Memory::new(4 * UNIT).unwrap();
        let mut input = [0; 2 * UNIT];
        input[..2].copy_from_slice(&[2, 3]);
        input[UNIT..UNIT + 2].copy_from_slice(&[4, 1]);
        m.output.write(0, &input, Kind::I8);
        m.output.write_lanes(2 * UNIT, &[[4; UNIT], [2; UNIT]].concat(), Kind::I8, &[KNOWN, without(2)]);
        m.run(&step).unwrap();
        assert!(m.sram.read(BANK_BYTES, UNIT, Kind::F32).is_none());
        for (unit, answer) in [(4, 7.), (12, 9.)] {
            let row = m.sram.read(BANK_BYTES + unit * UNIT, 4 * UNIT, Kind::F32).unwrap();
            assert_eq!(f32_at(row, 0), answer);
            assert!(f32_at(row, 2).is_nan());
        }
        for (word, value) in [
            (0, 0x808),
            (1, 0x2100_2000),
            (13, 0x188),
            (14, 127),
            (15, 0xffff_ff80),
            (16, ONE),
            (18, ONE),
            (21, 0.5f32.to_bits()),
            (104, 0),
            (113, 0x2000_0000),
            (114, 0),
            (115, 0),
            (116, 2),
            (118, 0x1e00),
        ] {
            cmd.set(word, value);
        }
        let int8 = decoded(&mut cmd).unwrap();
        rejects_words(&cmd, &[(16, 0, "expected 0x3f800000"), (21, ONE, "expected 0x3f000000")]);
        m.run(&int8).unwrap();
        let (result, lanes) = m.sram_lanes(OUT, 2 * UNIT, Kind::I8, 120).unwrap();
        assert_eq!([result[0], result[UNIT]], [8, 10]);
        assert_eq!(lanes, [without(2); 2]);

        for (word, value) in [
            (1, 0x2000_0800),
            (125, 0x41),
            (126, 0),
            (127, 0),
            (129, 0),
            (130, 0x4001),
            (131, 0x0002_0002),
            (133, BASE + 0x1000),
            (134, 0),
            (135, 0),
            (136, 0),
            (137, 0),
            (138, 0),
        ] {
            cmd.set(word, value);
        }
        let packed = decoded(&mut cmd).unwrap();
        let weights = [[4; UNIT], [2; UNIT]].concat();
        // Recreate the machine so its borrowed weights outlive the last run.
        let mut m = machine();
        m.weights = &weights;
        m.write_sram(0, &input, Kind::I8);
        m.run(&packed).unwrap();
        let (result, lanes) = m.sram_lanes(OUT, 2 * UNIT, Kind::I8, 120).unwrap();
        assert_eq!([result[0], result[UNIT]], [8, 10]);
        assert_eq!(lanes, [KNOWN; 2]);
    }

    #[test]
    fn split_vector_prefetch_marks_only_the_declared_short_tile_padding() {
        let mut prefetch = command(&[
            (120, NONE),
            (134, 0xc001_0002),
            (135, 2),
            (137, 2),
            (138, BASE),
            (219, 0xc001_0001),
            (220, 1),
            (221, 2),
            (222, 1),
            (223, BASE + 0x800),
        ]);
        let mut load = decoded(&mut prefetch).unwrap();
        let mut cmd = command(&[(0, 0x2020), (1, 0x4080_2000), (120, 0x3f02_3f00), (205, 0x3f03_3f01)]);
        for b in [0, 85] {
            for (word, v) in
                [(92, 0x8001_000a), (94, 0x40_0000), (102, 0x41_0000), (116, 1), (118, 4), (121, 0x0400_1001), (122, 0x2_0002), (125, 1)]
            {
                cmd.set(word + b, v);
            }
        }
        let sum = decoded(&mut cmd).unwrap();
        load.bind_split_prefetch(&sum).unwrap();
        prefetch.set(221, 3);
        let mut noncontiguous = decoded(&mut prefetch).unwrap();
        assert!(matches!(noncontiguous.bind_split_prefetch(&sum), Err(Error::Command { word: 221, .. })));
        let mut m = machine();
        m.output = Memory::new(3 * UNIT).unwrap();
        m.output.write(0, &2.0f32.to_le_bytes().repeat(48), Kind::F32);
        m.write_sram(BANK_BYTES + UNIT, &99.0f32.to_le_bytes().repeat(16), Kind::F32);
        assert!(matches!(m.run(&sum), Err(Error::Command { word: 120, .. })));
        m.run(&load).unwrap();
        m.run(&sum).unwrap();
        let out = m.sram.read(3 * BANK_BYTES, UNIT, Kind::F32).unwrap();
        assert_eq!(f32_at(out, 0), 32.0);
        assert!(f32_at(out, 1).is_nan());
        assert!(m.sram.read(BANK_BYTES + UNIT, UNIT, Kind::F32).is_none());
        m.write_sram(BANK_BYTES + UNIT, &[7; UNIT], Kind::I8);
        assert!(matches!(m.run(&sum), Err(Error::Command { word: 205, .. })));
    }

    #[test]
    fn weight_groups_can_start_inside_a_fetch() {
        let (_, mut d) = layer(64, 1, Kind::F32);
        let mut bytes = vec![1; 128 * UNIT];
        bytes[64 * UNIT..].fill(2);
        let f = Fetch { command: 0, word: 130, source: 0, dest: TILE, len: bytes.len(), bits: 8, partial: 0, float: false };
        let mut m = machine();
        m.write_sram(TILE, &bytes, Kind::Weight);
        let incomplete = Fetch { len: 65 * UNIT, ..f };
        m.tiles.insert(TILE, &incomplete);
        assert!(matches!(m.tile_groups(&d, &d.pes[0]), Err(Error::Command { word: 131, .. })));
        m.tiles.insert(TILE, &f);
        assert!(matches!(m.tile_groups(&d, &d.pes[0]), Err(Error::Command { word: 131, .. })));
        let mut other = d.pes[0].clone();
        other.base = 85;
        other.weights += 64 * UNIT;
        d.pes.push(other);
        assert_eq!(m.tile_groups(&d, &d.pes[0]).unwrap()[0].1, vec![1; 64 * UNIT]);
        assert_eq!(m.tile_groups(&d, &d.pes[1]).unwrap()[0].1, vec![2; 64 * UNIT]);
        d.pes[1].weights += UNIT;
        assert!(matches!(m.tile_groups(&d, &d.pes[1]), Err(Error::Command { word: 131, .. })));

        let partial = Fetch { len: 32 * UNIT, partial: 32, ..f };
        m.tiles.insert(TILE, &partial);
        d.pes[0].weights += UNIT;
        assert!(matches!(m.tile_groups(&d, &d.pes[0]), Err(Error::Command { word: 131, .. })));
    }

    #[test]
    fn one_input_channel_keeps_all_lanes_of_a_dense_layer() {
        let mut conv = command(&[
            (0, 0x808),
            (1, 0x2000_0000),
            (13, 0x1_0288),
            (14, 127),
            (15, 0xffff_ff80),
            (83, 64),
            (92, 0x8101_0100),
            (93, 0x0400_0000),
            (94, 0x40_0040),
            (95, 0x1_0001),
            (96, 1),
            (97, 0x1_0001),
            (98, 0x1_0040),
            (99, 0x1_0840),
            (101, 0x21),
            (102, 0x41_0000),
            (113, 0x2000_0000),
            (116, 1),
            (118, 0x1e00),
            (119, 0x4000_0001),
            (120, 0x3f01_0200),
            (125, 0x41),
            (130, 0x4001),
            (131, 0x1_0001),
            (133, BASE + 0x1000),
            (177, 0x8001_0000),
            (179, 0x40_0000),
            (187, 0x41_0000),
        ]);
        let step = decoded(&mut conv).unwrap();
        let weights = [2u8; UNIT];
        let mut m = machine();
        m.weights = &weights;
        m.write_sram(0, &[3u8; UNIT], Kind::I8);
        for (ch, slot) in m.prefix[0][..LANES].iter_mut().enumerate() {
            *slot = Some(Coefficient::loaded(1.0, ch as f32, 0));
        }
        m.run(&step).unwrap();
        let (out, lanes) = m.sram_lanes(OUT, UNIT, Kind::I8, 120).unwrap();
        assert_eq!(lanes, [KNOWN]);
        let expected: Vec<u8> = (0..LANES).map(|ch| (6 + ch) as u8).collect();
        assert_eq!(out, expected.as_slice());
    }

    #[test]
    fn old_scales_in_dropped_lanes_do_not_fail() {
        let (mut m, op) = layer(32, 2, Kind::I8);
        m.prefix[0].fill(None);
        let values = [1.0f32, 3.0].map(|v| v.to_le_bytes().repeat(64)).concat();
        m.weights = &values;
        // Layer 1 loaded 64 scales without biases, leaving slot.bias == None in lanes 32..64.
        m.load_prefix(&Prefix { layer: 1, mem: 0, scale: 0, bias: None, count: 1, len: 256, stride: 256 });
        // Layer 2 loads scales and biases only for its 32 live output lanes.
        m.load_prefix(&Prefix { layer: 2, mem: 0, scale: 0, bias: Some(256), count: 1, len: 128, stride: 128 });
        let (y, known) = m.dot(&op, &op.pes[0]).unwrap();
        assert_eq!(known, [(1u64 << 32) - 1; 2]);
        assert_eq!(&y[..32], &[3u8; 32]);
        assert_eq!(&y[64..96], &[3u8; 32]);
    }
}
