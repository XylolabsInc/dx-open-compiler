// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::collections::BTreeMap;

use dxcc_target::m1a::{LANES, UNIT};
use dxcc_target::m1a_pack::unpack_rows;

use crate::decode::{
    Activation, Compute, Convert, Dot, Fetch, ImageOp, ImagePe, Kind, PREFIX_CHANNELS, Pe, Prefix, Region, SRAM_BYTES, Span, Step,
    Transfer, Vector, Window,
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
    pub(crate) fn execute_f32(&self, values: &[f32]) -> Result<Vec<f32>> {
        let mut bytes = vec![0; self.input.size];
        for p in 0..self.input.pixels {
            for c in 0..self.input.channels {
                let at = io_at(&self.input, p, c);
                let v = values[self.input.logical_index(p, c)];
                bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        self.execute(&bytes)
    }

    pub(crate) fn execute(&self, input: &[u8]) -> Result<Vec<f32>> {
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
        m.input.write(self.input.offset, input, self.input.kind);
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
            Compute::Copy(c) => {
                for i in 0..c.blocks {
                    let (block, lanes) = self.sram_lanes(c.source + i * c.source_stride, c.bytes, Kind::I8, 136)?;
                    let (block, lanes) = (block.to_vec(), lanes.to_vec());
                    self.write_sram_lanes(c.dest + i * c.dest_stride, &block, Kind::I8, &lanes);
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
        let mut rows = Vec::with_capacity(t.total());
        let mut lanes = Vec::with_capacity(t.total() / UNIT);
        for i in 0..t.count {
            let at = t.dram + i * t.stride;
            let (row, known) = m
                .read_lanes(at, t.bytes, t.kind)
                .ok_or_else(|| self.error(t.word + 2, format!("no complete {:?} operand in {:?} at byte {at:#x}", t.kind, t.region)))?;
            rows.extend_from_slice(row);
            lanes.extend_from_slice(known);
        }
        self.write_sram_lanes(t.sram, &rows, t.kind, &lanes);
        Ok(())
    }

    fn store(&mut self, t: &Transfer) -> Result<()> {
        let (all, lanes) = self
            .sram
            .read_lanes(t.sram, t.total(), t.kind)
            .or_else(|| {
                // An FP32 row moves unchanged from the WEIGHT fetch of the previous command to this store.
                self.tiles
                    .get(&t.sram)
                    .filter(|f| t.kind == Kind::F32 && f.bits == 8 && f.partial == 0 && f.len == t.total() && f.command + 1 == self.command)
                    .and_then(|_| self.sram.read_lanes(t.sram, t.total(), Kind::Weight))
            })
            .ok_or_else(|| self.error(t.word + 4, "store reads absent or differently typed SRAM data"))?;
        for (i, (row, lanes)) in all.chunks_exact(t.bytes).zip(lanes.chunks_exact(t.bytes / UNIT)).enumerate() {
            self.output.write_lanes(t.dram + i * t.stride, row, t.kind, lanes);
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
        let in_count = if compact { v.count / v.dest_row * v.source_row } else { v.count };
        let in_bytes = in_count * if v.input_kind == Kind::I8 { 1 } else { 4 };
        let (first, first_lanes) = self.sram_lanes(v.source, in_bytes, v.input_kind, 120)?;
        let second = v.second.map(|at| self.fp24_operand(at, in_count)).transpose()?;
        let mut dst = Vec::with_capacity(v.count * if v.output_kind == Kind::F32 { 4 } else { 1 });
        let mut lanes = vec![KNOWN; v.count.div_ceil(LANES)];
        for i in 0..v.count {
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
            self.write_sram_lanes(v.dest, &dst, v.output_kind, &lanes);
        } else {
            self.write_sram(v.dest, &dst, v.output_kind);
        }
        Ok(())
    }

    fn tile_groups(&self, pe: &Pe) -> Result<Vec<(usize, Vec<i8>)>> {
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
        for i in 0..=last {
            let (_, lanes) = self.sram_lanes(pe.source + i * pe.in_stride * LANES, len, Kind::I8, 120 + pe.base)?;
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
        let groups = self.tile_groups(pe)?;
        let input = self.conv_input(pe, &groups)?;
        let residual = pe.residual.map(|at| self.sram_lanes(at, pe.outputs * pixels, Kind::I8, 120 + pe.base)).transpose()?;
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
                        let at = 4 * (pixel * pe.outputs + ch);
                        let Some((s, b)) = coeff[ch].filter(|_| residual.is_none_or(|(_, lanes)| known(lanes, blocked))) else {
                            if op.kind == Kind::I8 {
                                mark(&mut known_lanes, blocked, false);
                            } else {
                                dst[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
                            }
                            continue;
                        };
                        let mut y = fp24::mac_output(acc, s, b);
                        let residual_value =
                            op.residual.zip(residual).map(|((m, after), (r, _))| (fp24::mul(m, f32::from(r[blocked] as i8)), after));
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
    use crate::decode::{Function, SramCopy};

    const OUT: usize = 1 << 17;
    const TILE: usize = 2 << 17;
    const RESIDUAL: usize = 3 << 17;

    fn machine() -> Machine<'static> {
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
                function: Function::Add,
                second: Some(RESIDUAL),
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
        let copy = SramCopy { source: 0, source_stride: 64, dest: OUT, dest_stride: 128, blocks: 2, bytes: 64 };
        let step = Step {
            index: 0,
            fields: Vec::new(),
            kind: "copy-sram",
            loads: Vec::new(),
            stores: Vec::new(),
            fetches: Vec::new(),
            prefixes: Vec::new(),
            compute: Compute::Copy(copy),
        };
        // The machine borrows its steps for as long as it runs.
        m.run(Box::leak(Box::new(step))).unwrap();
        assert_eq!((m.sram.lanes[OUT / UNIT], m.sram.lanes[OUT / UNIT + 2]), (without(5), without(6)));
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
