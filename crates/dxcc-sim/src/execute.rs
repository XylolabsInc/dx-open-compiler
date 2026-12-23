// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::collections::BTreeMap;

use dxcc_target::m1a::{LANES, UNIT};
use dxcc_target::m1a_pack::unpack_rows;

use crate::decode::{
    Activation, Compute, Convert, Dot, Fetch, ImageOp, ImagePe, Kind, PREFIX_CHANNELS, Pe, Prefix, Region, SRAM_BYTES, Span, Step,
    Transfer, Transpose, Vector, VectorOperand, Window, disjoint,
};
use crate::metadata::Io;
use crate::sram::{Alu, Op, WRAPPED};
use crate::{Error, Graph, Result, fp24};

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
}

impl Memory {
    fn new(bytes: usize) -> Result<Self> {
        let units = bytes.div_ceil(UNIT);
        Ok(Self { bytes: buffer(0, bytes)?, tags: buffer(None, units)?, lanes: buffer(KNOWN, units)? })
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
        self.lanes[units].fill(KNOWN);
    }

    fn write_lanes(&mut self, at: usize, bytes: &[u8], kind: Kind, lanes: &[u64]) {
        self.write(at, bytes, kind);
        self.lanes[at / UNIT..at / UNIT + lanes.len()].copy_from_slice(lanes);
    }
}

fn known(lanes: &[u64], i: usize) -> bool {
    (lanes[i / LANES] >> (i % LANES)) & 1 != 0
}

fn mark(lanes: &mut [u64], i: usize, known: bool) {
    let bit = 1 << (i % LANES);
    if known { lanes[i / LANES] |= bit } else { lanes[i / LANES] &= !bit }
}

struct Machine<'a> {
    input: Memory,
    output: Memory,
    sram: Memory,
    weights: &'a [u8],
    tiles: BTreeMap<usize, &'a Fetch>,
    /// Scale, bias and the layer that loaded them.
    prefix: [Vec<Option<(f32, f32, usize)>>; 2],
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
    pub(crate) fn execute(&self, inputs: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Result<Vec<f32>> {
        let mut m = Machine {
            input: Memory::new(self.input_bytes)?,
            output: Memory::new(self.output_bytes)?,
            sram: Memory::new(SRAM_BYTES)?,
            weights: &self.weights,
            tiles: BTreeMap::new(),
            prefix: std::array::from_fn(|_| vec![None; PREFIX_CHANNELS]),
            wrapped: false,
            command: 0,
        };
        for (io, bytes) in self.inputs.iter().zip(inputs) {
            m.input.write(io.offset, bytes.as_ref(), io.kind);
        }
        for step in &self.steps {
            m.run(step)?;
        }
        // A flat output can pack INT8 images, whose bytes the host reads as FP32 words.
        let (at, size) = (self.output.offset, self.output.size);
        let bytes = if self.output.shape.len() == 2 { m.output.read_words(at, size) } else { m.output.read(at, size, Kind::F32) }
            .ok_or_else(|| m.error(141, "graph output is not fully written"))?;
        let mut out = vec![0.0; self.output.elements()];
        for p in 0..self.output.pixels {
            for c in 0..self.output.channels {
                let word = io_at(&self.output, p, c);
                if !m.output.known_word(at + word) {
                    return Err(m.error(141, format!("no command defines output channel {c} of pixel {p}")));
                }
                out[self.output.logical_index(p, c)] = f32_at(bytes, word / 4);
            }
        }
        Ok(out)
    }
}

impl<'a> Machine<'a> {
    fn error(&self, word: usize, reason: impl Into<String>) -> Error {
        Error::Command { command: self.command, word, reason: reason.into() }
    }

    fn sram(&self, at: usize, len: usize, kind: Kind, word: usize) -> Result<&[u8]> {
        self.sram.read(at, len, kind).ok_or_else(|| self.error(word, format!("SRAM {at:#x}+{len:#x} has no complete {kind:?} operand")))
    }

    /// Forget the weight tiles that a write covers.
    fn drop_tiles(&mut self, at: usize, len: usize) {
        self.tiles.retain(|&start, f| start >= at + len || start + f.len <= at);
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
        for ld in &step.loads {
            self.load(ld)?;
        }
        for f in &step.fetches {
            self.write_sram(f.dest, &self.weights[f.source..f.source + f.len], Kind::Weight);
            self.tiles.insert(f.dest, f);
        }
        for p in &step.prefixes {
            self.load_prefix(p);
        }
        match &step.compute {
            Compute::None => {}
            Compute::Convert(c) => self.convert(c)?,
            Compute::Vector(v) => self.vector(v)?,
            Compute::Transpose(t) => self.transpose(t)?,
            Compute::Sram(op) => self.alu(op)?,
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
                    match pe.out_stride {
                        Some(stride) => {
                            let blocks = bytes.chunks_exact(pe.pixels() * LANES).zip(lanes.chunks_exact(pe.pixels()));
                            for (i, (block, lanes)) in blocks.enumerate() {
                                self.write_sram_lanes(pe.dest + i * stride * LANES, block, d.kind, lanes);
                            }
                        }
                        None => self.write_sram_lanes(pe.dest, &bytes, d.kind, &lanes),
                    }
                }
            }
            Compute::Bytes(spans) => {
                let codes = |s: &Span| Ok(self.sram(s.source, s.count, Kind::U8, 120)?.iter().map(|b| b ^ 0x80).collect::<Vec<_>>());
                let out = spans.iter().map(codes).collect::<Result<Vec<_>>>()?;
                for (s, bytes) in spans.iter().zip(out) {
                    self.write_sram(s.dest, &bytes, Kind::I8);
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
            Compute::Patches(pes) => {
                let out = pes.iter().enumerate().map(|(i, pe)| self.patches(pe, 120 + 85 * i)).collect::<Result<Vec<_>>>()?;
                for (pe, bytes) in pes.iter().zip(out) {
                    let lanes = pe.channels * pe.window.kernel * pe.window.kernel;
                    self.write_sram_lanes(pe.dest, &bytes, Kind::I8, &vec![(1 << lanes) - 1; pe.window.pixels()]);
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
        for i in 0..t.count {
            let at = t.dram + i * t.stride;
            let (row, known) = m
                .read_lanes(at, t.bytes, kind)
                .ok_or_else(|| self.error(t.word + 2, format!("no complete {kind:?} operand in {:?} at byte {at:#x}", t.region)))?;
            rows.extend_from_slice(row);
            lanes.extend_from_slice(known);
        }
        self.write_sram_lanes(t.sram, &rows, kind, &lanes);
        Ok(())
    }

    fn store(&mut self, t: &Transfer) -> Result<()> {
        let kind = t.kind.ok_or_else(|| self.error(t.word, "store has no operand type"))?;
        let (all, lanes) = self
            .sram
            .read_lanes(t.sram, t.total(), kind)
            .or_else(|| {
                // An FP32 row moves unchanged from the WEIGHT fetch of the previous command to this store.
                self.tiles
                    .get(&t.sram)
                    .filter(|f| kind == Kind::F32 && f.bits == 8 && f.partial == 0 && f.len == t.total() && f.command + 1 == self.command)
                    .and_then(|_| self.sram.read_lanes(t.sram, t.total(), Kind::Weight))
            })
            .ok_or_else(|| self.error(t.word + 4, "store reads absent or differently typed SRAM data"))?;
        for (i, (row, lanes)) in all.chunks_exact(t.bytes).zip(lanes.chunks_exact(t.bytes / UNIT)).enumerate() {
            self.output.write_lanes(t.dram + i * t.stride, row, kind, lanes);
        }
        Ok(())
    }

    fn load_prefix(&mut self, p: &Prefix) {
        let channels = p.len / 4;
        for i in 0..p.count {
            let s = p.scale + i * p.stride;
            let b = p.bias + i * p.stride;
            for ch in 0..channels {
                self.prefix[p.mem][i * channels + ch] = Some((f32_at(&self.weights[s..], ch), f32_at(&self.weights[b..], ch), p.layer));
            }
        }
    }

    fn convert(&mut self, c: &Convert) -> Result<()> {
        let count = c.pixels * c.pitch;
        let src = self.sram(c.source, 4 * count, Kind::F32, 138)?;
        let mut dst = vec![0; count];
        let mut lanes = vec![KNOWN; count / LANES];
        for block in 0..c.pitch / LANES {
            for p in 0..c.pixels {
                for lane in 0..LANES {
                    let x = fp24::truncate(f32_at(src, p * c.pitch + block * LANES + lane));
                    if x.is_infinite() {
                        return Err(self.error(13, "no recording covers an infinite operand of a conversion"));
                    }
                    let y = c.function.eval(x, 0.0);
                    if !x.is_nan() && !y.is_finite() {
                        return Err(self.error(13, "a conversion overflows"));
                    }
                    let at = (block * c.pixels + p) * LANES + lane;
                    dst[at] = fp24::code(y) as u8;
                    mark(&mut lanes, at, !x.is_nan());
                }
            }
        }
        self.write_sram_lanes(c.dest, &dst, Kind::I8, &lanes);
        Ok(())
    }

    fn alu(&mut self, op: &Alu) -> Result<()> {
        let rhs = op.rhs.map(|a| self.fp24_operand(a, op.repeat)).transpose()?.unwrap_or_default();
        let lhs = self.fp24_operand(op.src, op.count)?;
        let unknown = lhs.iter().chain(&rhs).any(|x| x.is_nan());
        let mut out = op.eval(&lhs, &rhs);
        self.wrapped |= matches!(op.op, Op::Table(_)) && out.iter().any(|v| v.abs() == WRAPPED);
        // A recorded RMSNorm ends in infinities. Products that overflow after a wrapped table explain them.
        let product = self.wrapped && matches!(op.op, Op::Multiply);
        if out.iter().any(|x| if x.is_nan() { !unknown } else { x.is_infinite() && !product }) {
            return Err(self.error(13, "non-finite SRAM result"));
        }
        // A sum produces one value per row. The other lanes of its last unit are zero in a recording.
        out.resize(out.len().next_multiple_of(16), 0.);
        self.write_sram(op.dst, &out.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>(), Kind::F32);
        Ok(())
    }

    /// FP32 values in SRAM, computed or fetched whole from the WEIGHT region, as the ALU reads them.
    fn fp24_operand(&self, addr: usize, count: usize) -> Result<Vec<f32>> {
        if let Some(bytes) = self.sram.read(addr, 4 * count, Kind::F32) {
            return Ok((0..count).map(|i| fp24::truncate(f32_at(bytes, i))).collect());
        }
        let bytes = self
            .tiles
            .get(&addr)
            .filter(|f| f.bits == 8 && f.partial == 0 && f.len == 4 * count)
            .and_then(|_| self.sram.read(addr, 4 * count, Kind::Weight))
            .ok_or_else(|| self.error(120, "uninitialized SRAM operand"))?;
        let values: Vec<f32> = (0..count).map(|i| fp24::truncate(f32_at(bytes, i))).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(self.error(120, "a constant operand is not finite"));
        }
        Ok(values)
    }

    fn vector(&mut self, v: &Vector) -> Result<()> {
        let compact = v.dest_row != 0;
        let in_count = v.read_count();
        let in_bytes = in_count * if v.input_kind == Kind::I8 { 1 } else { 4 };
        let (first, first_lanes) = self.sram_lanes(v.source, in_bytes, v.input_kind, 120)?;
        let second = match v.second {
            Some(VectorOperand::Tensor(at)) => Some(self.fp24_operand(at, in_count)?),
            Some(VectorOperand::Constant(at)) => {
                let bytes = self.sram(at, 4 * in_count, Kind::Weight, 133)?;
                Some((0..in_count).map(|i| fp24::truncate(f32_at(bytes, i))).collect())
            }
            None => None,
        };
        let mut dst = Vec::with_capacity(v.count * if v.output_kind == Kind::F32 { 4 } else { 1 });
        let mut lanes = vec![0; v.count.div_ceil(LANES)];
        for i in 0..v.valid {
            let at = if compact { i / v.dest_row * v.source_row + i % v.dest_row } else { i };
            let a = match v.input_kind {
                Kind::I8 if known(first_lanes, at) => f32::from(first[at] as i8),
                Kind::I8 => f32::NAN,
                _ => fp24::truncate(f32_at(first, at)),
            };
            let unknown = a.is_nan() || second.as_ref().is_some_and(|b| b[at].is_nan());
            if a.is_infinite() || second.as_ref().is_some_and(|b| b[at].is_infinite()) {
                return Err(self.error(13, "no recording covers an infinite vector operand"));
            }
            let y = match &second {
                Some(b) => v.function.eval(fp24::mul(a, v.scales.0), fp24::mul(b[at], v.scales.1)),
                None => v.function.eval(a, 0.0),
            };
            let y = if v.offset != 0.0 { fp24::add(y, v.offset) } else { y };
            if !unknown && !y.is_finite() {
                return Err(self.error(13, "vector arithmetic produced a non-finite result"));
            }
            if v.output_kind == Kind::I8 {
                dst.push(fp24::code(y) as u8);
                mark(&mut lanes, i, !unknown);
            } else {
                dst.extend(y.to_le_bytes());
            }
        }
        if v.output_kind == Kind::I8 {
            dst.resize(v.count, 0);
            self.write_sram_lanes(v.dest, &dst, v.output_kind, &lanes);
        } else {
            dst.extend((v.valid..v.count).flat_map(|_| f32::NAN.to_le_bytes()));
            self.write_sram(v.dest, &dst, v.output_kind);
        }
        Ok(())
    }

    fn transpose(&mut self, t: &Transpose) -> Result<()> {
        let in_pitch = t.columns.next_multiple_of(16);
        let out_pitch = t.rows.next_multiple_of(16);
        let src = self.sram(t.source, 4 * t.rows * in_pitch, Kind::F32, 120)?;
        let mut dst: Vec<_> = (0..t.output_bytes() / 4).flat_map(|_| f32::NAN.to_le_bytes()).collect();
        for r in 0..t.rows {
            for c in 0..t.columns {
                let from = 4 * (r * in_pitch + c);
                let to = 4 * (c * out_pitch + r);
                dst[to..to + 4].copy_from_slice(&src[from..from + 4]);
            }
        }
        self.write_sram(t.dest, &dst, Kind::F32);
        Ok(())
    }

    fn tile_groups(&self, op: &Dot, pe: &Pe) -> Result<Vec<(usize, Vec<i8>)>> {
        let rows = pe.weight_rows();
        let mut groups = Vec::new();
        let mut at = pe.weights;
        while groups.len() < pe.outputs / LANES {
            let f = self.tiles.get(&at).ok_or_else(|| self.error(120 + pe.base, format!("no weight fetch at SRAM byte {at:#x}")))?;
            let full_group = rows * usize::from(f.bits) * LANES / 8;
            let (group_count, lanes) = if f.partial == 0 {
                if !f.len.is_multiple_of(full_group) {
                    return Err(Error::Command {
                        command: f.command,
                        word: f.word + 1,
                        reason: "fetched bytes do not hold whole weight groups".into(),
                    });
                }
                (f.len / full_group, LANES)
            } else if f.len == rows * f.partial {
                (1, f.partial)
            } else {
                return Err(Error::Command {
                    command: f.command,
                    word: f.word + 1,
                    reason: "fetched bytes do not match the partial weight group".into(),
                });
            };
            if groups.len() + group_count > pe.outputs / LANES || (lanes < LANES && groups.len() + 1 != pe.outputs / LANES) {
                return Err(Error::Command {
                    command: f.command,
                    word: f.word + 1,
                    reason: "fetched weight groups do not match the tile output channels".into(),
                });
            }
            let group_bytes = f.len / group_count;
            if op.result_segments().any(|area| !disjoint(area, (at, f.len))) {
                return Err(self.error(120 + pe.base, "convolution result overlaps a weight tile"));
            }
            let s = self.sram(at, f.len, Kind::Weight, 120 + pe.base)?;
            for g in s.chunks_exact(group_bytes) {
                let codes = if f.bits == 8 { g.iter().map(|&v| v as i8).collect() } else { unpack_rows(g, f.bits) };
                groups.push((lanes, codes));
            }
            at += f.len;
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
                        ImageOp::MaxPool | ImageOp::AveragePool(_) => {
                            let mut sum = 0;
                            let mut max = i8::MIN;
                            for ky in 0..w.kernel {
                                for kx in 0..w.kernel {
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

    /// One 3x3 patch per output pixel in lanes `(ky 3 + kx) 3 + color`, with the pad code outside the image.
    fn patches(&self, pe: &ImagePe, word: usize) -> Result<Vec<u8>> {
        let (w, colors) = (&pe.window, pe.channels);
        let rows = self.sram(pe.source, w.input_pixels() * colors, Kind::I8, word)?;
        let mut out = vec![0; w.pixels() * LANES];
        for (p, lanes) in out.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
            for (tap, to) in lanes.chunks_exact_mut(colors).take(w.kernel * w.kernel).enumerate() {
                match input_pixel(w, p / w.out_w, p % w.out_w, tap / w.kernel, tap % w.kernel) {
                    Some(i) => to.copy_from_slice(&rows[i * colors..(i + 1) * colors]),
                    None => to.fill(w.pad_code as u8),
                }
            }
        }
        Ok(out)
    }

    /// Blocks of 64 channels whose starts are `pe.in_stride` pixels apart. The rows between them need not exist.
    /// Narrow parts of a concatenation have unknown lanes. A layer may read them only with zero weights.
    fn conv_input(&self, pe: &Pe, groups: &[(usize, Vec<i8>)]) -> Result<&[u8]> {
        let (len, last) = (pe.window.input_pixels() * LANES, pe.channels.div_ceil(LANES) - 1);
        for (i, (at, bytes)) in pe.input_segments().enumerate() {
            let (_, lanes) = self.sram_lanes(at, bytes, Kind::I8, 120 + pe.base)?;
            let all = lanes.iter().fold(KNOWN, |all, l| all & l);
            for c in (i * LANES..pe.channels.min((i + 1) * LANES)).filter(|c| (all >> (c % LANES)) & 1 == 0) {
                let weighted = if pe.filter_channels == pe.channels {
                    groups.iter().any(|(n, w)| w.chunks_exact(n * pe.channels).any(|tap| tap[c * n..(c + 1) * n].iter().any(|&w| w != 0)))
                } else {
                    let (n, w) = &groups[c / LANES];
                    c % LANES < *n && w.chunks_exact(*n).any(|tap| tap[c % LANES] != 0)
                };
                if weighted {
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
    /// FP32 results without an activation or residual, so such lanes of other results are unknown.
    fn coefficients(&self, op: &Dot, pe: &Pe, groups: &[(usize, Vec<i8>)]) -> Result<Vec<Option<(f32, f32)>>> {
        let returns_bias = op.kind == Kind::F32 && matches!(op.activation, Activation::None) && op.residual.is_none();
        let mut coeff = Vec::with_capacity(pe.outputs);
        for (g, (lanes, weights)) in groups.iter().enumerate() {
            for l in 0..LANES {
                let channel = g * LANES + l;
                let ch = pe.scale_pos + channel;
                let loaded = self.prefix[pe.prefix_mem][ch];
                let padded_depthwise = pe.filter_channels == 1 && channel >= pe.channels;
                let weighted = l < *lanes && weights.chunks_exact(*lanes).any(|row| row[l] != 0);
                if loaded.map_or(weighted && !padded_depthwise, |(s, b, _)| !s.is_finite() || !b.is_finite()) {
                    return Err(self.error(107 + pe.base, format!("no finite scale/bias at channel {ch}")));
                }
                // A full weight group can also be padded with zeros. Then this layer loaded no scale for the lane.
                let past = l >= *lanes || (!weighted && loaded.is_some_and(|(_, _, layer)| layer != op.layer));
                coeff.push(loaded.filter(|_| !padded_depthwise && (!past || returns_bias)).map(|(s, b, _)| (s, b)));
            }
        }
        Ok(coeff)
    }

    /// The result of one PE and the known lanes of each 64-byte unit.
    fn dot(&self, op: &Dot, pe: &Pe) -> Result<(Vec<u8>, Vec<u64>)> {
        let pixels = pe.pixels();
        let w = &pe.window;
        let groups = self.tile_groups(op, pe)?;
        let input = self.conv_input(pe, &groups)?;
        let residual =
            pe.residual_segments().map(|(at, len)| self.sram_lanes(at, len, Kind::I8, 120 + pe.base)).collect::<Result<Vec<_>>>()?;
        let coeff = self.coefficients(op, pe, &groups)?;
        let mut dst = vec![0; pixels * pe.outputs * if op.kind == Kind::F32 { 4 } else { 1 }];
        let mut known_lanes = vec![KNOWN; dst.len() / UNIT];
        let mut patch = Vec::with_capacity(pe.weight_rows());
        for oy in 0..w.out_h {
            for ox in 0..w.out_w {
                let pixel = oy * w.out_w + ox;
                if pe.filter_channels == pe.channels {
                    patch.clear();
                    for ky in 0..w.kernel {
                        for kx in 0..w.kernel {
                            let index = input_pixel(w, oy, ox, ky, kx);
                            patch.extend((0..pe.channels).map(|c| code_at(input, pe.in_stride, index, c, w.pad_code)));
                        }
                    }
                }
                for (g, (lanes, weights)) in groups.iter().enumerate() {
                    let residual = residual.get(g).copied();
                    let mut acc = [0_i64; LANES];
                    if pe.filter_channels == pe.channels {
                        for (&x, row) in patch.iter().zip(weights.chunks_exact(*lanes)) {
                            for (a, &w) in acc.iter_mut().zip(row) {
                                *a += i64::from(w) * i64::from(x);
                            }
                        }
                    } else {
                        for ky in 0..w.kernel {
                            for kx in 0..w.kernel {
                                let i = input_pixel(w, oy, ox, ky, kx);
                                let row = (ky * w.kernel + kx) * lanes;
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
                        let blocked = (g * pixels + pixel) * LANES + l;
                        let in_block = pixel * LANES + l;
                        let at = 4 * (pixel * pe.outputs + ch);
                        let Some((s, b)) = coeff[ch].filter(|_| residual.is_none_or(|(_, lanes)| known(lanes, in_block))) else {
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
                        if y.is_nan() || (op.kind == Kind::F32 && !y.is_finite()) {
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
    let y = (oy * pe.stride + ky).checked_sub(pe.padding[0])?;
    let x = (ox * pe.stride + kx).checked_sub(pe.padding[2])?;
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
    use super::*;
    use crate::decode::{Function, Limits, SramCopy, decode};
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
        let mut cmd = command(fields);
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
        cmd
    }

    fn decoded(cmd: &mut Command) -> Result<Step> {
        decode(cmd.low(2) as usize, cmd.seal(), Limits { input: 512, input_kind: Kind::F32, output: 512, weights: 8192 })
    }

    fn rejects(cmd: &Command, edits: &[(usize, u32)], word: usize, message: &str) {
        let mut cmd = cmd.clone();
        for &(at, value) in edits {
            cmd.set(at, value);
        }
        let error = decoded(&mut cmd).expect_err("invalid command decoded");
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
        Window { input_h: h, input_w: 1, out_h: out, out_w: 1, kernel: h / out, stride: h / out, padding: [0; 4], pad_code: 0 }
    }

    /// FP32 values of one unit group with an unknown lane 5.
    fn values() -> Vec<u8> {
        (0..64).flat_map(|i| if i == 5 { f32::NAN } else { i as f32 }.to_le_bytes()).collect()
    }

    #[test]
    fn conversion_keeps_unknown_lanes() {
        let mut m = machine();
        m.write_sram(0, &values(), Kind::F32);
        m.convert(&Convert { pixels: 1, pitch: 64, source: 0, dest: OUT, function: Function::Affine(1.0, 0.0) }).unwrap();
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
        let convert = |scale| Convert { pixels: 1, pitch: 64, source: 0, dest: OUT, function: Function::Affine(scale, 0.0) };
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
                second: Some(VectorOperand::Tensor(RESIDUAL)),
                scales: (1.0, 1.0),
                input_kind: Kind::F32,
                output_kind,
                source_row: 0,
                dest_row: 0,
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
        let alu = |op, rhs| Alu { src: 0, dst: OUT, count: 64, rhs, row: 1, repeat: 64, scale: 1.0, bias: 0.0, other: 1.0, op };
        let load = |v: f32| {
            let mut m = machine();
            m.write_sram(0, &v.to_le_bytes().repeat(64), Kind::F32);
            m
        };
        // breakpoints up to 1, and zeros outside
        let mut table = dxcc_target::m1a_graph::Pwl::linear(0.0);
        table.breaks = std::array::from_fn(|i| 2f32.powi(i as i32 - 14));
        let table = || Op::Table(Function::Table(Box::new(table.clone())));

        load(1e30).alu(&alu(Op::Multiply, Some(0))).unwrap_err();
        for op in [Op::Affine, Op::Square, Op::Sum { width: 64 }, table()] {
            let mut m = load(f32::INFINITY);
            m.wrapped = true;
            m.alu(&alu(op, None)).unwrap_err();
        }

        let mut m = load(3000.0);
        m.alu(&alu(table(), None)).unwrap();
        assert!(m.wrapped);
        m.write_sram(0, &1e30f32.to_le_bytes().repeat(64), Kind::F32);
        m.alu(&alu(Op::Multiply, Some(OUT))).unwrap();
        assert_eq!(f32_at(m.sram(OUT, 256, Kind::F32, 0).unwrap(), 0), f32::INFINITY);
        // no recording adds a wrapped zero to another table
        load(3000.0).alu(&alu(table(), Some(0))).unwrap_err();
    }

    #[test]
    fn constants_from_the_weights_are_finite() {
        let fetch = Fetch { command: 0, word: 130, source: 0, dest: 0, len: 256, bits: 8, partial: 0 };
        for (v, ok) in [(2.0f32, true), (f32::INFINITY, false), (f32::NAN, false)] {
            let mut m = machine();
            m.write_sram(0, &v.to_le_bytes().repeat(64), Kind::Weight);
            m.tiles.insert(0, &fetch);
            assert_eq!(m.fp24_operand(0, 64).is_ok(), ok, "{v}");
        }
    }

    #[test]
    fn vectors_keep_unknown_lanes() {
        let vector = |input_kind, output_kind| Vector {
            source: 0,
            dest: OUT,
            count: 64,
            valid: 64,
            function: Function::Affine(1.0, 0.0),
            second: None,
            scales: (1.0, 1.0),
            input_kind,
            output_kind,
            source_row: 0,
            dest_row: 0,
            offset: 0.0,
        };
        let mut m = machine();
        m.write_sram(0, &values(), Kind::F32);
        m.vector(&vector(Kind::F32, Kind::I8)).unwrap();
        assert_eq!(m.sram.lanes[OUT / UNIT], without(5));
        m.write_sram_lanes(0, &[1; 64], Kind::I8, &[without(5)]);
        m.vector(&vector(Kind::I8, Kind::F32)).unwrap();
        let out = m.sram.read(OUT, 256, Kind::F32).unwrap();
        assert!((0..64).all(|i| f32_at(out, i).is_nan() == (i == 5)));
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
        for (unit, code) in [(0, 7), (2, 13), (8, 21)] {
            m.write_sram(unit * UNIT, &[code; UNIT], Kind::I8);
        }
        m.run(&step).unwrap();
        for (unit, code) in [(6, 7), (7, 13), (14, 7), (16, 21)] {
            assert_eq!(m.sram.read(unit * UNIT, UNIT, Kind::I8).unwrap(), [code; UNIT]);
        }
        assert!(m.sram.read(15 * UNIT, UNIT, Kind::I8).is_none());
        m.write_sram(2 * UNIT, &[0; UNIT], Kind::F32);
        assert!(matches!(m.run(&step), Err(Error::Command { word: 213, reason, .. }) if reason.contains("no complete I8")));
        for unit in [0, 8] {
            m.write_sram(unit * UNIT, &[0; UNIT], Kind::F32);
        }
        assert!(matches!(m.run(&step), Err(Error::Command { word: 217, reason, .. }) if reason.contains("no complete I8")));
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
                "pitched product keeps its result in SRAM",
            );
        }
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
                (17, 2.0f32.to_bits(), "resident addition takes unit operand factors"),
                (97, 1, "valid channels exceed the vector length"),
                (97, 0x41_0001, "valid channels exceed the vector length"),
                (131, 0x1_0001, "FP32 constant length"),
                (133, BASE + 0x1800, "FP32 constant loads into the wrong bank"),
            ],
        );
        rejects(
            &quant,
            &[(134, 0x4001_0004), (135, 4), (137, 4), (138, BASE + 0x1000)],
            134,
            "operand load disagrees with the vector shape or residency",
        );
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
                (114, 0, "expected a row or column transpose"),
                (120, 0x3f00_3f00, "transpose operands overlap"),
            ],
        );
        rejects(&transpose, &[(5, 0x2_0000)], 114, "expected a row or column transpose");
        let mut loaded = transpose.clone();
        for (word, value) in [(125, 1), (134, 0x4001_0001), (135, 1), (137, 1), (138, BASE)] {
            loaded.set(word, value);
        }
        decoded(&mut loaded).unwrap();
        rejects_words(&loaded, &[(125, 5, "unsupported value 0x5")]);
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
        rejects_words(&copy, &[(116, 3, "expected 0x30003"), (120, 0x3f01_3f01, "FP32 copy operands overlap")]);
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
            for (word, value) in [(125, 1), (134, 0xc001_0001), (135, 1), (137, 1), (138, BASE)] {
                loaded.set(word, value);
            }
            decoded(&mut loaded).unwrap();
            rejects_words(&loaded, &[(125, 5, "unsupported value 0x5")]);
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
        check_load(affine);
        assert!(matches!(m.run(&dequant), Err(Error::Command { word: 120, .. })));
        m.write_sram(0, &[3; UNIT], Kind::I8);
        m.run(&dequant).unwrap();
        assert_eq!(f32_at(m.sram.read(BANK_BYTES, 4 * UNIT, Kind::F32).unwrap(), 0), 7.0);
        m.run(&requant).unwrap();
        assert_eq!(m.sram.read(BANK_BYTES, UNIT, Kind::I8).unwrap(), [7; UNIT]);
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
                (125, 0x41, "a result with a stride must stay in SRAM"),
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
                (103, 1, "input offset requires resident rows"),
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
        let fetch = Fetch { command: 0, word: 130, source: 0, dest: TILE, len: 64 * lanes, bits: 8, partial: lanes % 64 };
        m.tiles.insert(TILE, Box::leak(Box::new(fetch)));
        m.prefix[0].fill(Some((1.0, 2.0, 1)));
        let pe = Pe {
            base: 0,
            source: 0,
            weights: TILE,
            dest: OUT,
            prefix_mem: 0,
            scale_pos: 0,
            channels: 64,
            filter_channels: 64,
            outputs: 64,
            window: window(2, 2),
            residual: None,
            residual_stride: 2,
            in_stride: 2,
            out_stride: None,
        };
        (m, Dot { layer, pes: vec![pe], kind, activation: Activation::None, residual: None, average: None })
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
    fn only_plain_fp32_results_return_the_bias_of_an_earlier_layer() {
        const FIRST_16: u64 = (1 << 16) - 1;
        // Layer 1 loaded the scales, so all lanes of its own full group are known.
        let (m, op) = layer(64, 1, Kind::I8);
        assert_eq!(m.dot(&op, &op.pes[0]).unwrap().1, [KNOWN; 2]);
        // Layer 2 reads the old values: past a partial group, and in a full group padded with zeros.
        for lanes in [16, 64] {
            let own = |m: &mut Machine| m.prefix[0][..16].fill(Some((1.0, 3.0, 2)));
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
}
