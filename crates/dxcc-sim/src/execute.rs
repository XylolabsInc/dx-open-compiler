// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

use std::collections::BTreeMap;

use dxcc_target::m1a::{LANES, PAD_BIAS, UNIT};
use dxcc_target::m1a_pack::unpack_rows;

use crate::decode::{
    Activation, Compute, Convert, Dot, Fetch, ImageOp, ImagePe, Kind, PREFIX_CHANNELS, Pe, Prefix, Region, SRAM_BYTES, Step, Transfer,
    Vector, Window,
};
use crate::metadata::Io;
use crate::{Error, Graph, Result, fp24};

fn buffer<T: Clone>(value: T, size: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(size).map_err(|e| Error::Format(format!("cannot allocate {size} elements: {e}")))?;
    v.resize(size, value);
    Ok(v)
}

struct Memory {
    bytes: Vec<u8>,
    tags: Vec<Option<Kind>>,
}

impl Memory {
    fn new(bytes: usize) -> Result<Self> {
        Ok(Self { bytes: buffer(0, bytes)?, tags: buffer(None, bytes.div_ceil(UNIT))? })
    }

    fn read(&self, at: usize, len: usize, kind: Kind) -> Option<&[u8]> {
        self.tags
            .get(at / UNIT..(at + len).div_ceil(UNIT))?
            .iter()
            .all(|&tag| tag == Some(kind))
            .then(|| self.bytes.get(at..at + len))
            .flatten()
    }

    fn write(&mut self, at: usize, bytes: &[u8], kind: Kind) {
        self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
        self.tags[at / UNIT..(at + bytes.len()).div_ceil(UNIT)].fill(Some(kind));
    }
}

struct Machine<'a> {
    input: Memory,
    output: Memory,
    sram: Memory,
    weights: &'a [u8],
    tiles: BTreeMap<usize, &'a Fetch>,
    prefix: [Vec<Option<(f32, f32)>>; 2],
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
            command: 0,
        };
        m.input.write(self.input.offset, input, self.input.kind);
        for step in &self.steps {
            m.run(step)?;
        }
        let bytes = m
            .output
            .read(self.output.offset, self.output.size, Kind::F32)
            .ok_or_else(|| m.error(141, "graph output is not fully written as FP32"))?;
        let mut out = vec![0.0; self.output.elements()];
        for p in 0..self.output.pixels {
            for c in 0..self.output.channels {
                out[self.output.logical_index(p, c)] = f32_at(bytes, io_at(&self.output, p, c) / 4);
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

    fn write_sram(&mut self, at: usize, bytes: &[u8], kind: Kind) {
        let end = at + bytes.len();
        self.tiles.retain(|&start, f| start >= end || start + f.len <= at);
        self.sram.write(at, bytes, kind);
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
            Compute::Sram(op) => {
                let rhs = op.rhs.map(|a| self.fp24_operand(a, op.repeat)).transpose()?.unwrap_or_default();
                let mut out = op.eval(&self.fp24_operand(op.src, op.count)?, &rhs);
                if out.iter().any(|x| !x.is_finite()) {
                    return Err(self.error(13, "non-finite SRAM result"));
                }
                out.resize(out.len().next_multiple_of(16), 0.);
                self.write_sram(op.dst, &out.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>(), Kind::F32);
            }
            Compute::Image(img) => {
                let out = img.pes.iter().enumerate().map(|(i, pe)| self.image(&img.op, pe, 120 + 85 * i)).collect::<Result<Vec<_>>>()?;
                for (pe, bytes) in img.pes.iter().zip(out) {
                    self.write_sram(pe.dest, &bytes, Kind::I8);
                }
            }
            Compute::Dot(d) => {
                // Both PEs read the current operands before either one writes its result.
                let out = d.pes.iter().map(|pe| self.dot(d, pe)).collect::<Result<Vec<_>>>()?;
                for (pe, bytes) in d.pes.iter().zip(out) {
                    self.write_sram(pe.dest, &bytes, d.kind);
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
        for i in 0..t.count {
            let at = t.dram + i * t.stride;
            let row = m
                .read(at, t.bytes, t.kind)
                .ok_or_else(|| self.error(t.word + 2, format!("no complete {:?} operand in {:?} at byte {at:#x}", t.kind, t.region)))?;
            rows.extend_from_slice(row);
        }
        self.write_sram(t.sram, &rows, t.kind);
        Ok(())
    }

    fn store(&mut self, t: &Transfer) -> Result<()> {
        let all = self
            .sram
            .read(t.sram, t.total(), t.kind)
            .or_else(|| {
                // An FP32 row moves unchanged from the WEIGHT fetch of the previous command to this store.
                self.tiles
                    .get(&t.sram)
                    .filter(|f| t.kind == Kind::F32 && f.bits == 8 && f.partial == 0 && f.len == t.total() && f.command + 1 == self.command)
                    .and_then(|_| self.sram.read(t.sram, t.total(), Kind::Weight))
            })
            .ok_or_else(|| self.error(t.word + 4, "store reads absent or differently typed SRAM data"))?;
        for (i, row) in all.chunks_exact(t.bytes).enumerate() {
            self.output.write(t.dram + i * t.stride, row, t.kind);
        }
        Ok(())
    }

    fn load_prefix(&mut self, p: &Prefix) {
        let channels = p.len / 4;
        for i in 0..p.count {
            let s = p.scale + i * p.stride;
            let b = p.bias + i * p.stride;
            for ch in 0..channels {
                self.prefix[p.mem][i * channels + ch] = Some((f32_at(&self.weights[s..], ch), f32_at(&self.weights[b..], ch)));
            }
        }
    }

    fn convert(&mut self, c: &Convert) -> Result<()> {
        let count = c.pixels * c.pitch;
        let src = self.sram(c.source, 4 * count, Kind::F32, 138)?;
        let mut dst = vec![0; count];
        for block in 0..c.pitch / LANES {
            for p in 0..c.pixels {
                for lane in 0..LANES {
                    let x = fp24::truncate(f32_at(src, p * c.pitch + block * LANES + lane));
                    let y = c.function.eval(x, 0.0);
                    dst[(block * c.pixels + p) * LANES + lane] = fp24::code(y) as u8;
                }
            }
        }
        self.write_sram(c.dest, &dst, Kind::I8);
        Ok(())
    }

    /// FP32 values in SRAM, computed or fetched whole from the WEIGHT region, as the ALU reads them.
    fn fp24_operand(&self, addr: usize, count: usize) -> Result<Vec<f32>> {
        let bytes = self
            .sram
            .read(addr, 4 * count, Kind::F32)
            .or_else(|| {
                let fetch = self.tiles.get(&addr)?;
                let whole = fetch.bits == 8 && fetch.partial == 0 && fetch.len == 4 * count;
                whole.then(|| self.sram.read(addr, 4 * count, Kind::Weight)).flatten()
            })
            .ok_or_else(|| self.error(120, "uninitialized SRAM operand"))?;
        Ok((0..count).map(|i| fp24::truncate(f32_at(bytes, i))).collect())
    }

    fn vector(&mut self, v: &Vector) -> Result<()> {
        let compact = v.dest_row != 0;
        let in_count = if compact { v.count / v.dest_row * v.source_row } else { v.count };
        let in_bytes = in_count * if v.input_kind == Kind::I8 { 1 } else { 4 };
        let first = self.sram(v.source, in_bytes, v.input_kind, 120)?;
        let second = v.second.map(|at| self.fp24_operand(at, in_count)).transpose()?;
        let mut dst = Vec::with_capacity(v.count * if v.output_kind == Kind::F32 { 4 } else { 1 });
        for i in 0..v.count {
            let at = if compact { i / v.dest_row * v.source_row + i % v.dest_row } else { i };
            let a = if v.input_kind == Kind::I8 { f32::from(first[at] as i8) } else { f32_at(first, at) };
            let a = if v.input_kind == Kind::I8 { a } else { fp24::truncate(a) };
            let y = match &second {
                Some(b) => v.function.eval(fp24::mul(a, v.scales.0), fp24::mul(b[at], v.scales.1)),
                None => v.function.eval(a, 0.0),
            };
            let y = if v.offset != 0.0 { fp24::add(y, v.offset) } else { y };
            if y.is_nan() || (v.output_kind == Kind::F32 && !y.is_finite()) {
                return Err(self.error(13, "vector arithmetic produced a non-finite result"));
            }
            if v.output_kind == Kind::I8 {
                dst.push(fp24::code(y) as u8);
            } else {
                dst.extend(y.to_le_bytes());
            }
        }
        self.write_sram(v.dest, &dst, v.output_kind);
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

    fn image(&self, op: &ImageOp, pe: &ImagePe, word: usize) -> Result<Vec<u8>> {
        let w = &pe.window;
        let in_px = w.input_pixels();
        let out_px = w.pixels();
        let bytes = self.sram(pe.source, in_px * pe.channels, Kind::I8, word)?;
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
        Ok(out)
    }

    fn dot(&self, op: &Dot, pe: &Pe) -> Result<Vec<u8>> {
        let pixels = pe.pixels();
        let w = &pe.window;
        let in_pixels = w.input_pixels();
        let input = self.sram(pe.source, pe.channels.next_multiple_of(LANES) * in_pixels, Kind::I8, 120 + pe.base)?;
        let groups = self.tile_groups(pe)?;
        let residual = pe.residual.map(|at| self.sram(at, pe.outputs * pixels, Kind::I8, 120 + pe.base)).transpose()?;
        let mut coeff = Vec::with_capacity(pe.outputs);
        for (g, (lanes, _)) in groups.iter().enumerate() {
            for l in 0..LANES {
                let channel = g * LANES + l;
                let padded_depthwise = pe.filter_channels == 1 && channel >= pe.channels;
                if l < *lanes && !padded_depthwise {
                    let ch = pe.scale_pos + channel;
                    let sb = self.prefix[pe.prefix_mem][ch]
                        .filter(|&(s, b)| s.is_finite() && b.is_finite())
                        .ok_or_else(|| self.error(107 + pe.base, format!("no finite scale/bias at channel {ch}")))?;
                    coeff.push(sb);
                } else {
                    coeff.push((0.0, PAD_BIAS));
                }
            }
        }
        let mut dst = vec![0; pixels * pe.outputs * if op.kind == Kind::F32 { 4 } else { 1 }];
        let mut patch = Vec::with_capacity(pe.weight_rows());
        for oy in 0..w.out_h {
            for ox in 0..w.out_w {
                let pixel = oy * w.out_w + ox;
                if pe.filter_channels == pe.channels {
                    patch.clear();
                    for ky in 0..w.kernel {
                        for kx in 0..w.kernel {
                            let index = input_pixel(w, oy, ox, ky, kx);
                            patch.extend((0..pe.channels).map(|c| code_at(input, in_pixels, index, c, w.pad_code)));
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
                                        let x = code_at(input, in_pixels, i, c, w.pad_code);
                                        acc[l] += i64::from(weights[row + l]) * i64::from(x);
                                    }
                                }
                            }
                        }
                    }
                    for (l, acc) in acc.into_iter().enumerate() {
                        let ch = g * LANES + l;
                        let blocked = (g * pixels + pixel) * LANES + l;
                        let (s, b) = coeff[ch];
                        let mut y = fp24::mac_output(acc, s, b);
                        let residual_value =
                            op.residual.zip(residual).map(|((m, after), r)| (fp24::mul(m, f32::from(r[blocked] as i8)), after));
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
                            let i = 4 * (pixel * pe.outputs + ch);
                            dst[i..i + 4].copy_from_slice(&y.to_le_bytes());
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
            return Ok(averaged);
        }
        Ok(dst)
    }
}

fn input_pixel(pe: &Window, oy: usize, ox: usize, ky: usize, kx: usize) -> Option<usize> {
    let y = (oy * pe.stride + ky).checked_sub(pe.padding[0])?;
    let x = (ox * pe.stride + kx).checked_sub(pe.padding[2])?;
    (y < pe.input_h && x < pe.input_w).then_some(y * pe.input_w + x)
}

fn code_at(src: &[u8], pixels: usize, pixel: Option<usize>, ch: usize, pad: i8) -> i8 {
    pixel.map_or(pad, |p| src[((ch / LANES) * pixels + p) * LANES + ch % LANES] as i8)
}

fn average_code(sum: i32, recip: u32) -> i8 {
    (f64::from(sum) * (f64::from(recip) / f64::from(1 << 24))).round().clamp(-128.0, 127.0) as i8
}
