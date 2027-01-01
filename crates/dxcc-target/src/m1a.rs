// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! DX-M1, chip version "M1A" in its 4K-MAC configuration ("M1A_4K").
//!
//! Constant fields whose meaning is unknown are marked OPAQUE.
//!
//! Lowering of one linear layer y = W x + b (W is N x K):
//!
//! ```text
//! cmd 0      input conversion: load K FP32 values, convert to INT8 with (inv, off)
//! cmd 1      store the INT8 input to DRAM, after the FP32 output area
//! cmd 2..    one command per output tile: fetch the tile's INT8 weights for both processing
//!            elements, multiply, apply per-channel scale and bias. Double-buffered plans also
//!            store the previous tile's outputs; single-buffered plans add a store per tile.
//! last       store the last tile's outputs
//! ```
//!
//! Output channels are split between two processing elements, PE0 and PE1 (PE0 takes the larger
//! half). DEEPX's GPL driver headers name two PEs in their busy bits; mapping the two command blocks
//! to PE0 and PE1 is our inference.

use crate::{HwConfig, LinearData, LinearSpec, MemRegion, NpuGraph, Target, TargetError, TensorLayout, Unpacked};
use dxcc_command::{Command, decode, encode};

pub(crate) mod batch;
pub use batch::compile_linear_batched;

pub const LANES: usize = 64;
pub const UNIT: usize = 64;
pub const BANK_UNITS: u32 = 0x800;
pub const BANK_BYTES: usize = BANK_UNITS as usize * UNIT;
/// SRAM banks the tiling may use: bank 0 for the input, then per buffer an output bank and the
/// weight banks of one tile (fit to every reference compile, see FORMAT.md section 4).
pub const SRAM_BANKS: usize = 18;
/// Per-channel scale/bias entries one load holds for each PE.
pub const SCALE_CHANNELS_PER_PE: usize = 2048;
/// Commands select PE0 scale and bias memory with tags 2 and 3 in bits 31:26,
/// and PE1 scale and bias memory with tags 4 and 5.
pub const BIAS_OFFSET: u32 = 1 << 26;
pub const SCALE_BASES: [u32; 2] = [2 * BIAS_OFFSET, 4 * BIAS_OFFSET];
pub(crate) const SRAM_BASE: u32 = 0x400_0000;
pub(crate) const DMA: u32 = 0x4001; // OPAQUE descriptor class of stores, weight fetches and the FP32 input load
pub(crate) const DMA_INT8_IN: u32 = 0xC001; // OPAQUE descriptor class of the INT8 input load
pub(crate) const NO_EVENT: u8 = 0x3F;
pub(crate) const NONE4: u32 = 0x3F3F_3F3F;

pub const CLS_INPUT_CONVERT: u32 = 0x820;
pub const CLS_STORE_INPUT: u32 = 0x800;
pub const CLS_LINEAR: u32 = 0x2008;
pub const CLS_STORE: u32 = 0x2000;

const NAME: &str = "M1A";

pub(crate) fn unsupported<T>(what: impl Into<String>) -> Result<T, TargetError> {
    Err(TargetError::Unsupported { target: NAME, what: what.into() })
}

pub fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

pub fn banks(bytes: usize) -> usize {
    bytes.div_ceil(BANK_BYTES)
}

/// Split `total` into `parts` integers that differ by at most one, larger first.
pub fn split_even(total: usize, parts: usize) -> Vec<usize> {
    let (base, extra) = (total / parts, total % parts);
    (0..parts).map(|i| base + usize::from(i < extra)).collect()
}

/// Give the PE1 segment of every two-segment scale load the channels of its own tiles. They don't lie
/// where PE0's do if PE0 has one 64-channel group more, and the last segment can be longer than what is
/// left of `n` channels: it then starts earlier, so that it never reads past the scales or biases. A
/// layer on PE0 alone loads one segment.
pub(crate) fn fix_scale_loads(n: usize, pe0: &[usize], pe1: &[usize], loads: &mut [ScaleLoad], scale_pos: &mut [(usize, usize)]) {
    let p0: usize = pe0.iter().sum();
    let one_pe = pe1.iter().all(|&b| b == 0);
    for i in 0..loads.len() {
        // the tiles that read this load
        let end = loads.get(i + 1).map_or(pe0.len(), |next| next.tile);
        let load = &mut loads[i];
        if load.count != 2 {
            continue;
        }
        if one_pe {
            (load.count, load.stride) = (1, load.len);
            continue;
        }
        let first = p0 + pe1[..load.tile].iter().sum::<usize>();
        let src = first.min(n - load.len);
        // positions count in steps of 32 channels; m1a_check refuses a load that stays too long
        let src = if (first - src).is_multiple_of(32) { src } else { first };
        load.stride = src - load.src;
        for (_, pos) in &mut scale_pos[load.tile..end] {
            *pos += first - src;
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub k: usize,
    pub n: usize,
    pub flat_input: bool,
    /// 64-channel chunks of the input
    pub kc: usize,
    /// input width in the conversion command's shape fields
    pub kq: usize,
    /// weight rows per output channel
    pub kw: usize,
    pub pe0: Vec<usize>,
    pub pe1: Vec<usize>,
    pub out_align: usize,
    pub double_buffered: bool,
    /// Tiles wider than one scale load: each tile is preceded by a prefetch command that fetches
    /// its weights and PE0's scales, and the tile command loads PE1's scales.
    pub wide: bool,
    /// scale/bias loads, issued by the tile command named in each
    pub loads: Vec<ScaleLoad>,
    /// per tile: scale-memory position of the PE0 and PE1 tile's first channel
    pub scale_pos: Vec<(usize, usize)>,
    /// (out bank, first weight bank) per (PE, parity). Output parity follows compute commands,
    /// while weight parity follows channel tiles.
    buffers: Vec<((usize, usize), (u32, u32))>,
    /// Pixels sharing weights. INT8 data is grouped by 64 channels, then pixel.
    pub pixels: usize,
    /// Position in a multi-layer graph; the default is the single-layer layout.
    pub place: Placement,
}

/// Where a linear layer sits in a multi-layer graph. DRAM offsets are 64-byte units in the OUTPUT
/// region and weight-section offsets 64-byte units; `None` keeps the single-layer layout (output at
/// 0, INT8 input after it, scales, biases and weights of this layer alone).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Placement {
    pub layer: Option<u32>,
    pub dram_in: Option<u32>,
    pub dram_out: Option<u32>,
    /// scale, bias and INT8 weight positions in the weight section
    pub weights: Option<(u32, u32, u32)>,
}

impl Plan {
    fn fix_scale_loads(&mut self) {
        fix_scale_loads(self.nq(), &self.pe0, &self.pe1, &mut self.loads, &mut self.scale_pos);
    }

    /// Refuse a layer whose commands would be wrong or have no evidence. Reading a file needs only the
    /// layout, so `plan` itself accepts it.
    fn check_supported(&self) -> Result<(), TargetError> {
        let (k, n, last) = (self.k, self.n, self.tiles() - 1);
        if !(self.nq() * self.kw).is_multiple_of(UNIT) {
            // a fetch moves whole 64-byte units; a partial group of this size would lose its last rows
            return unsupported(format!("K={k}, N={n}: the partial output group is not a whole number of {UNIT}-byte units"));
        }
        if n > 65472 {
            // the output count of a command is a 16-bit field
            return unsupported(format!("K={k}, N={n}: more than 65472 outputs; split the outputs into layers"));
        }
        if n > LANES && self.partial() > 0 && self.pe1[last] == 0 {
            // the partial group is fetched on PE1 in the last tile
            return unsupported(format!("K={k}, N={n}: the last tile has no outputs for PE1, where a partial group belongs"));
        }
        if let Some(t) = (0..=last).find(|&t| split_load(self, t)) {
            // The offsets of PE1's load were fitted to compiles of DX-COM 2.5.1, and PE1 reads from position 0.
            // On a DX-M1 two such layers gave PE1's outputs the scales of PE0 [R].
            return unsupported(format!(
                "K={k}, N={n}: tile {t} needs scale loads of its own, and the DX-M1 then gives some outputs the scales of others; split the outputs into layers of at most 4096"
            ));
        }
        Ok(())
    }

    fn place(&mut self, pixels: usize, place: Placement) {
        self.pixels = pixels;
        self.place = place;
    }

    pub fn tiles(&self) -> usize {
        self.pe0.len()
    }
    pub fn kp(&self) -> usize {
        self.kc * LANES
    }
    pub fn np(&self) -> usize {
        ceil_div(self.n, LANES) * LANES
    }
    /// Output channels kept in the weight section and the scale/bias prefix (N rounded up to 16).
    pub fn nq(&self) -> usize {
        ceil_div(self.n, 16) * 16
    }
    /// Valid channels of the last 64-channel group (0 when it is full).
    pub fn partial(&self) -> usize {
        self.nq() % LANES
    }
    /// The last tile's PE1 part ends with a partial group.
    fn partial_tile(&self, t: usize) -> bool {
        self.partial() > 0 && t + 1 == self.tiles() && self.pe1[t] > 0
    }
    /// Full 64-channel groups in PE1's part of tile t.
    fn pe1_full(&self, t: usize) -> usize {
        if self.partial_tile(t) { self.pe1[t] - LANES } else { self.pe1[t] }
    }
    /// The tile needs a prefetch command: wide tiles, and a last tile with three weight transfers.
    fn prefetched(&self, t: usize) -> bool {
        self.wide || (self.partial_tile(t) && self.pe1_full(t) > 0)
    }
    pub fn pe1_active(&self) -> bool {
        self.pe1.iter().any(|&b| b > 0)
    }
    pub fn p0(&self) -> usize {
        self.pe0.iter().sum()
    }
    pub fn out_fp32_bytes(&self) -> usize {
        4 * ceil_div(self.n, self.out_align) * self.out_align
    }
    pub fn input_bytes(&self) -> usize {
        4 * self.kp()
    }
    pub fn output_arena_bytes(&self) -> usize {
        self.out_fp32_bytes() + self.kp() + if self.compact() { 4 * LANES } else { 0 }
    }
    /// Fewer than 64 outputs: the tile's 64 FP32 results go to a scratch area and an elementwise
    /// command copies the valid channels to the output.
    pub fn compact(&self) -> bool {
        self.n < LANES
    }
    /// Scratch area for the uncompacted tile, 64-byte units into the OUTPUT region.
    fn scratch_units(&self) -> u32 {
        units(self.out_fp32_bytes()) + self.kc as u32
    }
    pub fn weight_bytes(&self) -> usize {
        8 * self.nq() + self.nq() * self.kw
    }
    pub fn layer(&self) -> u32 {
        self.place.layer.unwrap_or(if self.flat_input { 2 } else { 1 })
    }
    fn px(&self) -> u32 {
        self.pixels as u32
    }
    fn dram_in(&self) -> u32 {
        self.place.dram_in.unwrap_or(units(self.out_fp32_bytes()))
    }
    fn dram_out(&self) -> u32 {
        self.place.dram_out.unwrap_or(0)
    }
    /// Scale, bias and INT8 weight sources in the weight section, 64-byte units.
    fn weight_srcs(&self) -> (u32, u32, u32) {
        self.place.weights.unwrap_or((0, (self.nq() / 16) as u32, (8 * self.nq() / UNIT) as u32))
    }
    /// Units of one pixel's FP32 output row.
    fn row_units(&self) -> u32 {
        units(4 * self.np())
    }
    pub fn layer_count(&self) -> usize {
        if self.compact() {
            5
        } else if self.flat_input {
            4
        } else {
            2
        }
    }
    fn parity(&self, t: usize) -> usize {
        if self.double_buffered { t % 2 } else { 0 }
    }
    fn buffer(&self, pe: usize, parity: usize) -> (u32, u32) {
        self.buffers.iter().find(|(k, _)| *k == (pe, parity)).map(|(_, v)| *v).expect("buffer")
    }
}

/// One load of per-channel scale and bias into the scale memory: `count` segments of `len`
/// channels, `stride` channels apart in DRAM, the first starting at channel `src`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleLoad {
    pub tile: usize,
    pub count: usize,
    pub len: usize,
    pub stride: usize,
    pub src: usize,
}

/// Schedule the scale/bias loads the way our reference compiles do. `pe1` holds the channels the
/// prefix really has (a partial last group counts its valid channels); `own` marks tiles that need
/// a load of their own (tiles with a prefetch command).
pub(crate) fn schedule_scales(nq: usize, pe0: &[usize], pe1: &[usize], own: &[bool]) -> (Vec<ScaleLoad>, Vec<(usize, usize)>) {
    let t = pe0.len();
    let p0: usize = pe0.iter().sum();
    let before = |v: &[usize], i: usize| v[..i].iter().sum::<usize>();
    // Everything fits: one segment of all channels.
    if p0 <= SCALE_CHANNELS_PER_PE {
        let pos = (0..t).map(|i| (before(pe0, i), p0 + before(pe1, i))).collect();
        return (vec![ScaleLoad { tile: 0, count: 1, len: nq, stride: nq, src: 0 }], pos);
    }
    // Two-segment loads: consecutive tiles while each PE's channels fit; a tile with a prefetch
    // command gets a load of its own.
    let mut groups = Vec::new();
    let (mut first, mut used) = (0, 0);
    for (i, &a) in pe0.iter().enumerate() {
        if i > first && (used + a > SCALE_CHANNELS_PER_PE || own[i]) {
            groups.push((first, i));
            first = i;
            used = 0;
        }
        used += a;
    }
    groups.push((first, t));
    // Contiguous alternative: all of PE0, then as many PE1 tiles as fit the scale memory; the
    // reference compiles take it when its first load covers at least as many tiles.
    let total = 2 * SCALE_CHANNELS_PER_PE;
    let mut m = 0;
    while m < t && p0 + before(pe1, m + 1) <= total {
        m += 1;
    }
    if t > 1 && m >= 1 && m >= groups[0].1 - groups[0].0 {
        let len = p0 + before(pe1, m);
        let mut loads = vec![ScaleLoad { tile: 0, count: 1, len, stride: len, src: 0 }];
        let mut pos: Vec<(usize, usize)> = (0..m).map(|i| (before(pe0, i), p0 + before(pe1, i))).collect();
        if m < t {
            let rest: usize = pe1[m..].iter().sum();
            loads.push(ScaleLoad { tile: m, count: 1, len: rest, stride: rest, src: p0 + before(pe1, m) });
            pos.extend((m..t).map(|i| (before(pe0, i), before(pe1, i) - before(pe1, m))));
        }
        return (loads, pos);
    }
    let mut loads = Vec::new();
    let mut pos = Vec::new();
    for &(f, e) in &groups {
        let len: usize = pe0[f..e].iter().sum();
        loads.push(ScaleLoad { tile: f, count: 2, len, stride: p0, src: before(pe0, f) });
        pos.extend((f..e).map(|i| (before(pe0, i) - before(pe0, f), len + before(pe1, i) - before(pe1, f))));
    }
    (loads, pos)
}

/// Tile a linear layer the way our reference compiles do.
pub fn plan(spec: LinearSpec) -> Result<Plan, TargetError> {
    plan_inner(spec, Schedule::Decode)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Schedule {
    Decode,
    Placed,
    Prefill,
}

fn plan_inner(spec: LinearSpec, schedule: Schedule) -> Result<Plan, TargetError> {
    let stationary = schedule == Schedule::Prefill;
    let LinearSpec { k, n, flat_input } = spec;
    if k == 0 || n == 0 {
        return Err(TargetError::Invalid("empty layer".into()));
    }
    // far above anything the DRAM holds; it keeps the size arithmetic below in range
    if k > 1 << 24 || n > 1 << 24 {
        return Err(TargetError::Invalid(format!("layer {k} x {n} is too large")));
    }
    let kc = ceil_div(k, LANES);
    let kq = if k < LANES { k } else { kc * LANES };
    // Narrow inputs are not padded to 64 rows; the narrowest we compiled (K = 8) became 9 rows.
    let kw = if k < LANES { k.max(9) } else { kc * LANES };
    let units = ceil_div(n, LANES);
    let nq = ceil_div(n, 16) * 16;
    let unit_bytes = LANES * kw;
    // SRAM banks used by a plan whose largest tiles hold (a, b) 64-channel units on PE0 and PE1.
    let cost = |a: usize, b: usize, double: bool| {
        let per = (1 + banks(a * unit_bytes)) + if b > 0 { 1 + banks(b * unit_bytes) } else { 0 };
        1 + if double { 2 } else { 1 } * per
    };
    // Prefer two PEs, double-buffered; then two PEs with one buffer; then PE0 alone.
    let (u0, u1) = (ceil_div(units, 2), units / 2);
    let (u0, u1, double) = if !stationary && cost(1, u1.min(1), true) <= SRAM_BANKS {
        (u0, u1, true)
    } else if cost(1, u1.min(1), false) <= SRAM_BANKS {
        (u0, u1, false)
    } else {
        (units, 0, false)
    };
    if cost(1, u1.min(1), double) > SRAM_BANKS {
        return unsupported(format!("K={k}: one 64-channel tile does not fit SRAM; needs K splitting (phase 2)"));
    }
    let mut t = 1;
    // A tile's channels must also fit the scale memory (two halves of 4096 entries).
    // Stationary weights keep a tile's scales on both PEs across pixel chunks.
    let tile_cap = (if stationary { 1 } else { 2 }) * SCALE_CHANNELS_PER_PE / LANES;
    while cost(ceil_div(u0, t), ceil_div(u1, t), double) > SRAM_BANKS || ceil_div(u0, t) > tile_cap {
        t += 1;
    }
    // A short K group can fit a mix of prefetched and ordinary tiles.
    // For placed layers, narrow the widest tile to keep one scale schedule.
    let per_load = SCALE_CHANNELS_PER_PE / LANES;
    if u0 / t == per_load && !u0.is_multiple_of(t) {
        if schedule == Schedule::Decode {
            return unsupported(format!("K={k}, N={n}: a mix of wide and narrow tiles (phase 2)"));
        }
        t = u0.div_ceil(per_load);
    }
    let pe0: Vec<usize> = split_even(u0, t).into_iter().map(|u| u * LANES).collect();
    let pe1: Vec<usize> = if u1 > 0 { split_even(u1, t).into_iter().map(|u| u * LANES).collect() } else { vec![0; t] };
    let wide = pe0.iter().any(|&a| a > SCALE_CHANNELS_PER_PE);
    // The reference compiler lays rank-2 inputs out differently once a layer needs several tiles;
    // we keep the NCHW command form there (the input bytes are the same for a 1 x 1 image).
    let flat_input = flat_input && t == 1;
    let (loads, scale_pos) = if wide {
        // one prefetch (PE0) and one tile load (PE1) per tile; both tiles read scale position 0
        let mut loads = Vec::new();
        for i in 0..t {
            let s0: usize = pe0[..i].iter().sum();
            loads.push(ScaleLoad { tile: i, count: 1, len: pe0[i], stride: pe0[i], src: s0 });
        }
        (loads, vec![(0, 0); t])
    } else {
        // the last group may be partial: schedule with the channels the prefix really holds
        let mut pe1v = pe1.clone();
        if let Some(last) = pe1v.last_mut()
            && *last > 0
        {
            *last -= ceil_div(n, LANES) * LANES - nq;
        }
        let partial = nq % LANES;
        let own: Vec<bool> = (0..t).map(|i| partial > 0 && i + 1 == t && pe1[i] > LANES).collect();
        schedule_scales(nq, &pe0, &pe1v, &own)
    };
    let kwb = |c: usize| banks(c * kw) as u32;
    let w0 = kwb(*pe0.iter().max().unwrap());
    let w1 = kwb(*pe1.iter().max().unwrap());
    let pe1_active = u1 > 0;
    // SRAM: bank 0 holds the input. Then per buffer parity, PE0 then PE1: one output bank followed
    // by the weight banks of that PE's largest tile.
    let mut buffers = Vec::new();
    let mut cursor = 1u32;
    // In prefill the pixel tiler places the buffers after the weights.
    let copies = if stationary {
        0
    } else if t > 1 && double {
        2
    } else {
        1
    };
    for parity in 0..copies {
        for (pe, wb) in [(0, w0), (1, w1)] {
            if pe == 1 && !pe1_active {
                continue;
            }
            buffers.push(((pe, parity), (cursor, cursor + 1)));
            cursor += 1 + wb;
        }
    }
    let mut plan = Plan {
        k,
        n,
        flat_input,
        kc,
        kq,
        kw,
        pe0,
        pe1,
        out_align: if n <= 64 { 16 } else { 64 },
        double_buffered: double,
        wide,
        loads,
        scale_pos,
        buffers,
        pixels: 1,
        place: Placement::default(),
    };
    plan.fix_scale_loads();
    Ok(plan)
}

/// A linear layer over `pixels` input vectors that share its weights (1 or 2), placed in a graph.
pub fn plan_placed(spec: LinearSpec, pixels: usize, place: Placement) -> Result<Plan, TargetError> {
    if !(1..=2).contains(&pixels) {
        return unsupported(format!("{pixels} pixels per linear layer"));
    }
    let mut p = plan_inner(spec, Schedule::Placed)?;
    p.check_supported()?;
    if pixels > 1 && (p.compact() || p.flat_input || p.k < LANES) {
        return unsupported("two-pixel linear layers need K and N of at least 64 and an NCHW input");
    }
    p.place(pixels, place);
    Ok(p)
}

pub(crate) fn sram(bank: u32) -> u32 {
    SRAM_BASE | (bank * BANK_UNITS)
}

pub(crate) fn units(bytes: usize) -> u32 {
    bytes.div_ceil(UNIT) as u32
}

pub(crate) fn store(c: &mut Command, base: usize, n_units: u32, dram: u32, sram_src: u32) {
    c.set_halves(base, DMA, n_units);
    c.set(base + 1, n_units);
    c.set(base + 2, dram);
    c.set(base + 3, n_units);
    c.set(base + 4, sram_src);
}

pub(crate) fn input_convert(p: &Plan, inv: f32, off: f32) -> Command {
    let mut c = Command::default();
    let kc = p.kc as u32;
    c.set(0, CLS_INPUT_CONVERT);
    c.set(1, if p.k > 32 { 0x4040_2000 } else { 0x4000_0000 }); // OPAQUE (only K <= 32 differs)
    c.set(13, if p.flat_input { 0x60_0088 } else { 0x60_0188 }); // OPAQUE conversion flags
    c.set(14, 0x7F);
    c.set(15, 0xFFFF_FF80); // INT8 clamp 127 / -128
    c.set_f32(17, inv);
    c.set_f32(18, off);
    if p.flat_input {
        c.set(83, 0x41); // OPAQUE
        c.set_halves(85, 4 * kc, 4);
        c.set_halves(86, 4 * kc, 1);
        c.set(87, 0x4_0000);
    } else {
        c.set_f32(16, off);
        c.set_f32(21, inv);
        c.set(83, 0x40); // OPAQUE
        c.set_halves(85, 4 * kc, 0);
    }
    c.set(92, 0x8001_0004); // OPAQUE
    c.set_halves(94, if p.flat_input { p.kp() as u32 } else { LANES as u32 }, p.kp() as u32);
    c.set(95, 0x1_0001); // OPAQUE (1 x 1 spatial)
    c.set(96, 1);
    c.set_halves(97, p.kq as u32, 1);
    c.set(98, 0x1_0000);
    c.set(101, 0x21); // OPAQUE
    c.set(102, 0x41_0000); // OPAQUE
    if p.flat_input {
        c.set(113, 0x2000_0000);
        c.set(116, kc);
    } else {
        c.set(113, 0x4000_0001);
        c.set(114, 1);
        c.set(115, kc);
        c.set_halves(116, 1, kc);
    }
    c.set(118, 0x1E00); // OPAQUE
    c.set(119, 0x4000_0001); // OPAQUE
    c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]); // input bank 0 -> output bank 1
    c.set(125, 1);
    c.set_halves(134, DMA, 4 * kc); // FP32 input, 64-byte units
    c.set(135, 4 * kc);
    c.set(137, 4 * kc);
    c.set(138, sram(0));
    for (w, v) in
        [(168, 1), (170, 0x1_0001), (171, 1), (172, 1), (173, 0x1_0000), (177, 0x1_0004), (187, 0x41_0000), (198, 0x4000_0001), (200, 1)]
    {
        c.set(w, v); // OPAQUE second-block words of the conversion
    }
    c.set(201, kc);
    c.set(205, NONE4);
    c.set(210, 1);
    c
}

pub(crate) fn store_input(p: &Plan) -> Command {
    let mut c = Command::default();
    c.set(0, CLS_STORE_INPUT);
    c.set(2, 1);
    c.set_halves(94, if p.flat_input { p.kp() as u32 } else { LANES as u32 }, 0);
    c.set(120, NONE4);
    c.set(125, 2);
    store(&mut c, 139, p.kc as u32, units(p.out_fp32_bytes()), sram(1));
    c.set(205, NONE4);
    c
}

/// Shape fields of one PE block (PE1's block sits 85 words after PE0's, which starts at 83).
fn pe_block(c: &mut Command, base: usize, p: &Plan, outputs: usize, px: u32) {
    let (n, o, kw) = (p.np() as u32, outputs as u32, p.kw as u32);
    let tail = (px - 1) % 32 + 1;
    c.set(base + 9, 0x8100_0100 | px.min(32) << 16);
    c.set(base + 10, tail << 26 | (px - tail));
    c.set_halves(base + 11, n, o);
    c.set_halves(base + 12, 1, px); // 1 x px spatial
    c.set(base + 13, px);
    c.set_halves(base + 14, kw, 1);
    c.set_halves(base + 15, px, o);
    c.set_halves(base + 16, kw, 0x840); // low half OPAQUE
    c.set(base + 18, 0x21); // OPAQUE
    c.set(base + 19, 0x41_0000); // OPAQUE
    c.set(base + 35, 0x1E04); // OPAQUE
    c.set(base + 36, (1 << 30) / px + 1);
}

/// One channel tile may span several compute commands. Stores need the
/// *previous* command's rows and buffer, including across tile boundaries.
#[derive(Clone, Copy)]
struct Tile {
    t: usize,
    parity: usize,
    start: u32,
    rows: u32,
}

fn store_tile(c: &mut Command, p: &Plan, tile: Tile, pe: usize) {
    let Tile { t, parity, start, rows } = tile;
    let (ob, _) = p.buffer(pe, parity);
    let (base, chans, before) = if pe == 0 {
        (139, p.pe0[t], p.pe0[..t].iter().sum::<usize>())
    } else {
        (224, p.pe1[t], p.p0() + p.pe1[..t].iter().sum::<usize>())
    };
    let dst = if p.compact() { p.scratch_units() } else { p.dram_out() + start * p.row_units() + units(4 * before) };
    let u = units(4 * chans);
    if rows == 1 || u == p.row_units() {
        // one pixel, or rows that sit back to back: one contiguous segment
        store(c, base, u * rows, dst, sram(ob));
    } else {
        // one segment per pixel, a row apart in DRAM and back to back in SRAM
        c.set_halves(base, 0x4000 | rows, u);
        c.set(base + 1, p.row_units());
        c.set(base + 2, dst);
        c.set(base + 3, u);
        c.set(base + 4, sram(ob));
    }
}

fn scale_load(c: &mut Command, p: &Plan, count: u32, seg: u32, stride: u32, src: u32, dst: u32) {
    let (scales, biases, _) = p.weight_srcs();
    scale_load_at(c, (scales, biases), count, seg, stride, src, dst);
}

/// Scale and bias share the segment count and two 12-bit stride fields.
pub(crate) fn scale_descriptor(count: u32, stride: u32) -> u32 {
    ((count * 0x11) << 24) | (stride << 12) | stride
}

/// Scale and bias load from the given weight-section positions (64-byte units).
pub(crate) fn scale_load_at(c: &mut Command, (scales, biases): (u32, u32), count: u32, seg: u32, stride: u32, src: u32, dst: u32) {
    // FP32 scale and bias, 16 channels per 64-byte unit; bit 15 marks an odd unit count.
    c.set_halves(144, 0x2000 | (seg / 2), 0x4000 | ((seg & 1) << 15) | seg);
    c.set(145, scale_descriptor(count, stride));
    c.set(146, scales + src);
    c.set(147, SCALE_BASES[0] | dst); // scale memory
    c.set(148, biases + src);
    c.set(149, (SCALE_BASES[0] + BIAS_OFFSET) | dst); // bias memory
}

/// Weight transfers of tile t: PE0's channels on slot 0 and PE1's full groups on slot 1. Without a
/// prefetch command, a PE1 part that is only a partial group goes on slot 1 too.
fn weight_fetch(c: &mut Command, p: &Plan, t: usize, prefix_units: u32) {
    let kw = p.kw;
    let (_, wb0) = p.buffer(0, p.parity(t));
    let a = p.pe0[t];
    let before0: usize = p.pe0[..t].iter().sum();
    // with fewer than 64 outputs the only group is fetched with its valid channels
    let l0 = (if p.compact() { p.nq() } else { a } * kw / UNIT) as u32;
    c.set(130, DMA);
    c.set_halves(131, l0, l0);
    c.set(132, prefix_units + (before0 * kw / UNIT) as u32);
    c.set(133, sram(wb0));
    let full = p.pe1_full(t);
    let (_, wb1) = if p.pe1[t] > 0 { p.buffer(1, p.parity(t)) } else { (0, 0) };
    let before1 = p.p0() + p.pe1[..t].iter().sum::<usize>();
    if full > 0 {
        let l1 = (full * kw / UNIT) as u32;
        c.set(215, DMA);
        c.set_halves(216, l1, l1);
        c.set(217, prefix_units + (before1 * kw / UNIT) as u32);
        c.set(218, sram(wb1));
    } else if p.partial_tile(t) && !p.prefetched(t) {
        partial_fetch(c, p, 215, prefix_units, sram(wb1));
    }
}

/// The partial last group: `partial` lanes per input row, stored after all full groups.
fn partial_fetch(c: &mut Command, p: &Plan, base: usize, prefix_units: u32, dst: u32) {
    let len = (p.partial() * p.kw / UNIT) as u32;
    let src = prefix_units + ((p.nq() - p.partial()) * p.kw / UNIT) as u32;
    c.set(base, DMA);
    c.set_halves(base + 1, len, len);
    c.set(base + 2, src);
    c.set(base + 3, dst);
}

fn partial_flag(p: &Plan) -> u32 {
    ((p.partial() / 16) as u32) << 11
}

fn input_load(c: &mut Command, p: &Plan) {
    let u = p.kc as u32 * p.px();
    c.set_halves(134, DMA_INT8_IN, u);
    c.set(135, u);
    c.set(136, p.dram_in());
    c.set(137, u);
    c.set(138, sram(0));
}

/// Prefetch command (class 0) before a wide tile: weights of both PEs, the input on the first
/// tile, and PE0's scales.
fn prefetch(p: &Plan, t: usize, prefix_units: u32, index: usize) -> Command {
    let mut c = Command::default();
    c.set_halves(2, p.layer(), index as u32);
    c.set(120, NONE4);
    c.set(125, 0x40);
    weight_fetch(&mut c, p, t, prefix_units);
    if t == 0 {
        input_load(&mut c, p);
    }
    if let Some(l) = p.loads.iter().find(|l| l.tile == t) {
        if split_load(p, t) {
            // PE0's part here, PE1's part in the tile command
            let seg = (p.pe0[t] / 16) as u32;
            scale_load(&mut c, p, 1, seg, seg, (l.src / 16) as u32, 0);
        } else {
            scale_load(&mut c, p, l.count as u32, (l.len / 16) as u32, (l.stride / 16) as u32, (l.src / 16) as u32, 0);
        }
    }
    c.set(205, NONE4);
    if p.pe1_full(t) > 0 {
        c.set(210, 0x40);
    }
    c
}

/// A scale load issued at a prefetched tile is split between the prefetch (PE0) and the tile
/// command (PE1) when it serves only that tile.
fn split_load(p: &Plan, t: usize) -> bool {
    p.prefetched(t) && p.loads.iter().any(|l| l.tile == t && (p.wide || l.count == 2))
}

/// Pixel batch of a 1x1 kernel over `channels` inputs (word 1, bits 20 to 24): 512 / C rounded up to a power of
/// two, at most 16, and at most 16 x the PE's pixels / C. Below 4 the command does not batch.
pub(crate) fn pixel_batch(channels: usize, pixels: usize) -> usize {
    512usize.div_ceil(channels).next_power_of_two().min(16).min(ceil_div(pixels * 16, channels))
}

/// Unbatched K=64 decode shapes with matching DX-M1 output bytes: linear-chain,
/// ffn2-silu-w6-w4 and SmolVLA state_proj, respectively.
pub(super) fn verified_unbatched_k64(n: usize, pixels: usize) -> bool {
    matches!((n, pixels), (128, 1) | (256, 2) | (960, 2))
}

/// Choose per MAC. On DX-M1 the dual-PE K=64 action projection hung unbatched
/// at 13 pixels and returned wrong bytes even at 12. Batch 8 matched down to
/// the 10-pixel tail. Keep it on *every* group, including shorter tails.
pub(super) fn prefill_batch(k: usize, n: usize, pixels: usize) -> usize {
    if k == LANES && n > LANES {
        return 8;
    }
    let batch = pixel_batch(k, pixels);
    if k == LANES && n == LANES && batch >= 4 {
        4
    } else if n > LANES && batch >= 4 && batch == pixel_batch(k, 128) {
        batch
    } else {
        0
    }
}

pub(super) fn linear_mode(batch: usize) -> u32 {
    0x2000_0800 | if batch == 0 { 0 } else { 0x2000 | (batch as u32) << 20 }
}

fn linear(p: &Plan, tile: Tile, index: usize, batch_input: Option<u32>) -> Command {
    let mut c = Command::default();
    let Tile { t, parity, start, rows: px } = tile;
    let prefix_units = p.weight_srcs().2;
    let (a, b) = (p.pe0[t], p.pe1[t]);
    // In prefill, bit 2 ends the pixel loop of every tile, even with no new scale load. A layer with one
    // channel tile keeps its scales, and DX-COM 2.5.1 leaves the bit clear there.
    let boundary = if batch_input.is_some() { p.tiles() > 1 && start + px == p.px() } else { p.loads.iter().any(|l| l.tile == t + 1) };
    let reload = if boundary { 0x4 } else { 0 };
    // a load split between prefetch and tile command leaves both PEs reading from position 0
    let (pos0, pos1) = if split_load(p, t) { (0, 0) } else { p.scale_pos[t] };
    c.set(0, CLS_LINEAR);
    let batch = match batch_input {
        Some(_) => prefill_batch(p.k, p.n, px as usize),
        None if p.k == LANES && b > 0 && !verified_unbatched_k64(p.n, px as usize) => 8,
        None if p.k < 9 => 4,
        None => 0,
    };
    c.set(1, linear_mode(batch));
    c.set_halves(2, p.layer(), index as u32);
    c.set(13, 0x1_0280); // OPAQUE op flags (FP32 output, per-channel scale/bias)
    c.set(83, 0x40 * px);
    pe_block(&mut c, 83, p, a, px);
    c.set(107, (pos0 / 32) as u32);
    c.set(108, (pos0 / 32) as u32);
    if p.n != LANES || p.flat_input || (batch_input.is_some() && batch != 0) {
        c.set(113, 0x4000_0004);
        c.set(115, 4 * px);
        c.set_halves(116, 4, px * (a / 16) as u32);
    } else {
        c.set(113, 0x2000_0004);
        c.set(116, px * (a / 16) as u32);
    }
    c.set(114, (a / 16) as u32);
    let weight_parity = p.parity(t);
    let (ob0, _) = p.buffer(0, parity);
    let (_, wb0) = p.buffer(0, weight_parity);
    c.set_bytes(120, [batch_input.unwrap_or(0) as u8, wb0 as u8, ob0 as u8, NO_EVENT]);
    let pre = p.prefetched(t);
    // control: 0x1 compute, 0x40 weight fetch on this slot, partial flag when the slot's fetch is
    // the partial last group, 0x4 when the next tile reloads scales
    let mut ctrl0 = 0x1 | reload;
    let mut ctrl1 = 0x1 | reload;
    if !pre && start == 0 {
        ctrl0 |= 0x40;
        ctrl1 |= 0x40;
        if p.compact() {
            ctrl0 |= partial_flag(p);
        }
        if p.partial_tile(t) && p.pe1_full(t) == 0 {
            ctrl1 |= partial_flag(p);
        }
    } else if p.partial_tile(t) {
        ctrl0 |= 0x40 | partial_flag(p);
    }
    c.set(125, ctrl0);
    if pre {
        if p.partial_tile(t) {
            let (_, wb1) = p.buffer(1, weight_parity);
            partial_fetch(&mut c, p, 130, prefix_units, sram(wb1) + (p.pe1_full(t) * p.kw / UNIT) as u32);
        }
        if split_load(p, t) {
            // PE1's scales of this tile; source and destination offsets fit to our reference compiles
            let valid1 = if p.partial_tile(t) { p.pe1[t] - LANES + p.partial() } else { p.pe1[t] };
            let (s0, s1) = (p.pe0[t] / 16, valid1 / 16);
            let start1 = (p.p0() + p.pe1[..t].iter().sum::<usize>()) / 16;
            let tail = (valid1 - s1) as u32;
            scale_load(&mut c, p, 1, s1 as u32, s1 as u32, start1 as u32 + tail, s0 as u32 + tail);
        }
    } else if start == 0 {
        weight_fetch(&mut c, p, t, prefix_units);
        if t == 0 && batch_input.is_none() {
            input_load(&mut c, p);
        }
        if let Some(l) = p.loads.iter().find(|l| l.tile == t) {
            scale_load(&mut c, p, l.count as u32, (l.len / 16) as u32, (l.stride / 16) as u32, (l.src / 16) as u32, 0);
        }
    }
    if let Some(bank) = batch_input {
        batch::input_load(&mut c, p, tile, bank);
    }
    if b > 0 {
        c.set(168, 0x40 * px);
        pe_block(&mut c, 168, p, b, px);
        c.set(192, (pos1 / 32) as u32);
        c.set(193, (pos1 / 32) as u32);
        c.set(198, 0x4000_0004);
        c.set(199, (b / 16) as u32);
        c.set(200, 4 * px);
        c.set_halves(201, 4, px * (b / 16) as u32);
        let (ob1, _) = p.buffer(1, parity);
        let (_, wb1) = p.buffer(1, weight_parity);
        c.set_bytes(205, [NO_EVENT, wb1 as u8, ob1 as u8, NO_EVENT]);
        c.set(210, ctrl1);
    } else {
        c.set(177, 0x8001_0000); // OPAQUE idle-PE marker
        c.set_halves(179, LANES as u32, 0);
        c.set(187, 0x41_0000);
        c.set(205, NONE4);
    }
    c
}

fn store_results(c: &mut Command, p: &Plan, tile: Tile) {
    store_tile(c, p, tile, 0);
    if p.pe1[tile.t] > 0 {
        store_tile(c, p, tile, 1);
        if c.get(205) == NONE4 {
            // an idle PE1 names the layer's outputs only where it stores [R]
            c.set_halves(179, p.np() as u32, 0);
        }
    }
}

fn store_command(p: &Plan, tile: Tile, index: usize, last: bool) -> Command {
    let mut c = Command::default();
    c.set(0, CLS_STORE);
    c.set_halves(2, p.layer(), index as u32);
    c.set_halves(94, p.np() as u32, 0);
    c.set(120, NONE4);
    c.set(125, if last { 2 } else { 0 }); // 2 marks the layer's last command
    store_results(&mut c, p, tile);
    c.set(205, NONE4);
    if p.pe1[tile.t] > 0 {
        c.set_halves(179, p.np() as u32, 0);
        c.set(210, if last { 2 } else { 0 });
    }
    c
}

pub const CLS_ELEMENTWISE: u32 = 0x2020;
const COMPACT_LAYER: u32 = 3;

/// Elementwise multiply by 1.0 that reads the 64-channel scratch tile and keeps N channels.
fn compact_copy(p: &Plan, index: usize) -> Command {
    let mut c = Command::default();
    let q16 = (p.nq() / 16) as u32;
    c.set(0, CLS_ELEMENTWISE);
    c.set(1, 0x4000_0000); // OPAQUE
    c.set_halves(2, COMPACT_LAYER, index as u32);
    c.set(13, 0x80); // OPAQUE op flags
    c.set_f32(17, 1.0);
    c.set(83, 1);
    c.set_halves(85, q16, q16);
    c.set(86, 0x4_0001); // OPAQUE
    c.set(92, 0x8001_0004); // OPAQUE
    c.set_halves(94, LANES as u32, 0);
    c.set(102, 0x41_0000); // OPAQUE
    c.set(116, q16);
    c.set(118, 4); // OPAQUE
    c.set_bytes(120, [0, NO_EVENT, 1, NO_EVENT]);
    c.set(125, 1);
    c.set_halves(134, DMA_INT8_IN, 4);
    c.set(135, 4);
    c.set(136, p.scratch_units());
    c.set(137, 4);
    c.set(138, sram(0));
    for (w, v) in
        [(168, 1), (170, 0x1_0001), (171, 1), (172, 1), (173, 0x1_0000), (177, 0x1_0004), (187, 0x41_0000), (198, 0x4000_0001), (200, 1)]
    {
        c.set(w, v); // OPAQUE second-block words, as in the input conversion
    }
    c.set(201, q16);
    c.set(205, NONE4);
    c.set(210, 1);
    c
}

fn compact_store(p: &Plan, index: usize) -> Command {
    let mut c = Command::default();
    c.set(0, CLS_STORE);
    c.set_halves(2, COMPACT_LAYER, index as u32);
    c.set_halves(94, LANES as u32, 0);
    c.set(120, NONE4);
    c.set(125, 2);
    store(&mut c, 139, units(p.out_fp32_bytes()), 0, sram(1));
    c.set(205, NONE4);
    c
}

/// Command stream of one linear layer, without the input constants patched in yet.
pub fn commands(p: &Plan, inv: f32, off: f32) -> Vec<Command> {
    let mut cmds = vec![input_convert(p, inv, off), store_input(p)];
    cmds.extend(tile_commands(p, cmds.len()));
    if p.compact() {
        let idx = cmds.len();
        cmds.push(compact_copy(p, idx));
        let idx = cmds.len();
        cmds.push(compact_store(p, idx));
    }
    for c in &mut cmds {
        c.seal();
    }
    cmds
}

/// The tile commands of a linear layer (weight fetches, multiplies, stores), numbered from
/// `first`. They read the INT8 input at the plan's DRAM position and are not sealed.
pub fn tile_commands(p: &Plan, first: usize) -> Vec<Command> {
    let wsrc = p.weight_srcs().2;
    let mut cmds = Vec::new();
    let last = p.tiles() - 1;
    let tile = |t| Tile { t, parity: p.parity(t), start: 0, rows: p.px() };
    for t in 0..p.tiles() {
        if p.prefetched(t) {
            cmds.push(prefetch(p, t, wsrc, first + cmds.len()));
        }
        let mut c = linear(p, tile(t), first + cmds.len(), None);
        if t > 0 && p.double_buffered {
            store_results(&mut c, p, tile(t - 1));
        }
        cmds.push(c);
        if !p.double_buffered {
            cmds.push(store_command(p, tile(t), first + cmds.len(), t == last));
        }
    }
    if p.double_buffered {
        cmds.push(store_command(p, tile(last), first + cmds.len(), true));
    }
    cmds
}

/// Patch the input conversion constants of an existing stream (template reuse).
pub fn patch_input_constants(cmds: &mut [Command], flat_input: bool, inv: f32, off: f32) {
    let c = &mut cmds[0];
    c.set_f32(17, inv);
    c.set_f32(18, off);
    if !flat_input {
        c.set_f32(16, off);
        c.set_f32(21, inv);
    }
    c.seal();
}

/// Bias written for padding channels.
pub const PAD_BIAS: f32 = -2147483648.0;

/// Weight section: FP32 scale per channel, FP32 bias per channel (N rounded up to 16 channels;
/// padding channels get scale 0 and bias -2^31), then INT8 weights in groups of 64 output channels, each group stored
/// input-row-major. A partial last group stores only its channels (16, 32 or 48) per row.
pub fn pack_weights(p: &Plan, q: &[i8], s: &[f32], b: &[f32]) -> Result<Vec<u8>, TargetError> {
    pack_kn(p.n, p.k, p.kw, q, s, b)
}

/// [`pack_weights`] for n outputs over k inputs stored with kw rows per output channel.
pub(crate) fn pack_kn(n: usize, k: usize, kw: usize, q: &[i8], s: &[f32], b: &[f32]) -> Result<Vec<u8>, TargetError> {
    let nq = ceil_div(n, 16) * 16;
    if q.len() != n * k || s.len() != n || b.len() != n {
        return Err(TargetError::Invalid(format!("expected q {n}x{k}, scale and bias of {n}")));
    }
    let mut out = Vec::with_capacity(8 * nq + nq * kw);
    for v in s.iter().copied().chain(std::iter::repeat_n(0.0, nq - n)) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    // padded channels: scale 0 and bias -2^31, as in our reference compiles
    for v in b.iter().copied().chain(std::iter::repeat_n(PAD_BIAS, nq - n)) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for g in 0..ceil_div(nq, LANES) {
        let lanes = (nq - g * LANES).min(LANES);
        for r in 0..kw {
            for lane in 0..lanes {
                let ch = g * LANES + lane;
                out.push(if ch < n && r < k { q[ch * k + r] as u8 } else { 0 });
            }
        }
    }
    Ok(out)
}

pub fn unpack_weights(p: &Plan, blob: &[u8]) -> Result<Unpacked, TargetError> {
    let (n, k, kw, nq) = (p.n, p.k, p.kw, p.nq());
    if blob.len() != p.weight_bytes() {
        return Err(TargetError::Invalid(format!("weight section of {} bytes, expected {}", blob.len(), p.weight_bytes())));
    }
    let f = |o: usize| f32::from_le_bytes(blob[o..o + 4].try_into().unwrap());
    let s = (0..n).map(|i| f(4 * i)).collect();
    let b = (0..n).map(|i| f(4 * (nq + i))).collect();
    let base = 8 * nq;
    let mut q = vec![0i8; n * k];
    for ch in 0..n {
        let (g, lane) = (ch / LANES, ch % LANES);
        let lanes = (nq - g * LANES).min(LANES);
        for r in 0..k {
            q[ch * k + r] = blob[base + g * kw * LANES + r * lanes + lane] as i8;
        }
    }
    Ok((q, s, b))
}

pub struct M1a;

impl Target for M1a {
    fn name(&self) -> &'static str {
        NAME
    }
    fn npu_name(&self) -> &'static str {
        "M1A_4K"
    }
    fn mac_count(&self) -> u32 {
        4096
    }
    fn hw_config(&self) -> HwConfig {
        HwConfig { chip_version: "M1A", mac: 4, is_unsigned: false }
    }

    fn compile_linear(&self, spec: LinearSpec, d: &LinearData) -> Result<NpuGraph, TargetError> {
        let p = plan(spec)?;
        p.check_supported()?;
        let own_lowering = (spec.flat_input && !p.flat_input).then_some("rank-2 input over several tiles uses the NCHW command form");
        let mut cmds = commands(&p, d.inv, d.off);
        let rmap = encode(&mut cmds, false);
        let weight = pack_weights(&p, d.q, d.scale, d.bias)?;
        let memory = vec![
            MemRegion { name: "RMAP", size: rmap.len() },
            MemRegion { name: "WEIGHT", size: weight.len() },
            MemRegion { name: "INPUT", size: p.input_bytes() },
            MemRegion { name: "OUTPUT", size: p.output_arena_bytes() },
            MemRegion { name: "TEMP", size: 0 },
        ];
        let regions =
            crate::m1a_check::Regions { weight: weight.len() as u64, input: p.input_bytes() as u64, output: p.output_arena_bytes() as u64 };
        let found = [crate::m1a_check::check(&cmds, &regions), crate::m1a_check::emission_issues(&cmds)].concat();
        if let Some(issue) = found.first() {
            return unsupported(format!("K={}, N={}: {issue}", spec.k, spec.n));
        }
        let (k, n) = (spec.k, spec.n);
        let (in_shape, out_shape, tin, tout, out_name) = if spec.flat_input {
            (vec![1, k], vec![1, n], None, None, "%9")
        } else {
            (
                vec![1, 1, 1, k],
                vec![1, 1, 1, n],
                Some("CHANNEL_FIRST_TO_LAST"),
                Some("CHANNEL_LAST_TO_FIRST"),
                if p.compact() { "%10" } else { "%7" },
            )
        };
        Ok(NpuGraph {
            commands: cmds.len(),
            layers: p.layer_count(),
            input: TensorLayout {
                shape_encoded: in_shape,
                align_unit: 64,
                transpose: tin,
                size: p.input_bytes(),
                name_encoded: "%arg0",
                region: "INPUT",
                formatted: None,
            },
            output: TensorLayout {
                shape_encoded: out_shape,
                align_unit: p.out_align,
                transpose: tout,
                size: p.out_fp32_bytes(),
                name_encoded: out_name,
                region: "OUTPUT",
                formatted: None,
            },
            rmap,
            weight,
            memory,
            own_lowering,
        })
    }

    fn unpack_linear(&self, spec: LinearSpec, weight: &[u8]) -> Result<Unpacked, TargetError> {
        unpack_weights(&plan(spec)?, weight)
    }

    fn input_constants(&self, _spec: LinearSpec, rmap: &[u8]) -> Result<(f32, f32), TargetError> {
        let cmds = decode(rmap).map_err(|e| TargetError::Invalid(e.to_string()))?;
        let c = cmds.first().ok_or_else(|| TargetError::Invalid("empty command stream".into()))?;
        if c.get(0) != CLS_INPUT_CONVERT {
            return Err(TargetError::Invalid("first command is not an input conversion".into()));
        }
        Ok((c.f32(17), c.f32(18)))
    }

    fn patch_input_constants(&self, spec: LinearSpec, rmap: &mut [u8], inv: f32, off: f32) -> Result<(), TargetError> {
        let mut cmds = decode(&rmap[..dxcc_command::COMMAND_BYTES]).map_err(|e| TargetError::Invalid(e.to_string()))?;
        if cmds[0].get(0) != CLS_INPUT_CONVERT {
            return Err(TargetError::Invalid("first command is not an input conversion".into()));
        }
        patch_input_constants(&mut cmds, plan(spec)?.flat_input, inv, off);
        rmap[..dxcc_command::COMMAND_BYTES].copy_from_slice(&encode(&mut cmds, false));
        Ok(())
    }

    fn pack_linear(&self, spec: LinearSpec, d: &LinearData) -> Result<Vec<u8>, TargetError> {
        pack_weights(&plan(spec)?, d.q, d.scale, d.bias)
    }

    fn compile_conv(&self, spec: crate::ConvSpec, d: &crate::ConvData) -> Result<NpuGraph, TargetError> {
        crate::m1a_conv::compile_conv(spec, d)
    }

    fn unpack_conv(&self, spec: crate::ConvSpec, weight: &[u8]) -> Result<Unpacked, TargetError> {
        crate::m1a_conv::unpack_conv_weights(&crate::m1a_conv::conv_plan(spec)?, weight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tile finds the scales of its own channels: an odd number of groups with a partial one, a
    /// layer on PE0 alone, and a last load that starts earlier.
    #[test]
    fn scale_loads_match_their_tiles() {
        use crate::m1a_check::{Regions, check, unverified};
        let shapes = [(192, 20000), (14400, 4224), (1024, 8256), (1024, 8192), (4096, 4256)];
        // two loads in a row start earlier
        let twice = (2112..=3072).step_by(64).flat_map(|k| (2..=5).map(move |j| (k, 4096 * j + 32)));
        for (k, n) in shapes.into_iter().chain(twice) {
            let p = plan(LinearSpec { k, n, flat_input: false }).unwrap();
            assert!(p.loads.len() > 1 && p.loads[0].count == if p.pe1_active() { 2 } else { 1 }, "{k}x{n}");
            let mut memory = Vec::new();
            let (mut channel0, mut channel1) = (0, p.p0());
            for t in 0..p.tiles() {
                if let Some(l) = p.loads.iter().find(|l| l.tile == t) {
                    memory = (0..l.count).flat_map(|i| (0..l.len).map(move |c| l.src + i * l.stride + c)).collect();
                }
                let (a, b) = p.scale_pos[t];
                for (at, channel, count) in [(a, channel0, p.pe0[t]), (b, channel1, p.pe1[t])] {
                    let own = |i: usize| channel + i >= p.nq() || memory.get(at + i) == Some(&(channel + i));
                    assert!(split_load(&p, t) || (0..count).all(own), "{k}x{n} tile {t}");
                }
                channel0 += p.pe0[t];
                channel1 += p.pe1[t];
            }
            let r = Regions { weight: p.weight_bytes() as u64, input: p.input_bytes() as u64, output: p.output_arena_bytes() as u64 };
            let cmds = commands(&p, 1.0, 0.0);
            let issues = [check(&cmds, &r), unverified(&cmds)].concat();
            assert_eq!(issues.is_empty(), p.check_supported().is_ok(), "{k}x{n}: {issues:?}");
        }
    }

    /// The offsets that compiles of DX-COM 2.5.1 showed, for a last tile and for a wide one. No layer is
    /// compiled with them: the card gives wrong outputs.
    #[test]
    fn a_tile_with_scale_loads_of_its_own_keeps_the_offsets_of_dx_com() {
        for (k, n, tile, load) in [(1024, 10000, 13, [863, 275, 1488]), (64, 4160, 0, [2052, 2052, 2312])] {
            let p = plan(LinearSpec { k, n, flat_input: false }).unwrap();
            let cmds = commands(&p, 1.0, 0.0);
            let c = cmds.iter().filter(|c| c.get(0) == CLS_LINEAR).nth(tile).unwrap();
            assert_eq!([c.get(146), c.get(147) - SCALE_BASES[0], c.get(148)], load, "{k}x{n}");
            assert_eq!(c.get(149), c.get(147) + BIAS_OFFSET);
            assert!(p.check_supported().is_err());
        }
    }

    #[test]
    fn weights_of_a_refused_layer_can_still_be_read() {
        let (k, n) = (6144, 144);
        let spec = LinearSpec { k, n, flat_input: false };
        let q: Vec<i8> = (0..k * n).map(|i| (i % 251) as i8).collect();
        let (s, b): (Vec<f32>, Vec<f32>) = (0..n).map(|i| (i as f32, -(i as f32))).unzip();
        let p = plan(spec).unwrap();
        assert!(p.check_supported().is_err());
        assert!(M1a.unpack_linear(spec, &pack_weights(&p, &q, &s, &b).unwrap()).unwrap() == (q, s, b));
    }

    #[test]
    fn compile_refuses_layers_without_a_known_form() {
        let refused = |k: usize, n: usize| {
            let data = LinearData { q: &vec![1; k * n], scale: &vec![1.0; n], bias: &vec![0.0; n], inv: 1.0, off: 0.0 };
            M1a.compile_linear(LinearSpec { k, n, flat_input: false }, &data).unwrap_err().to_string()
        };
        // the last tile has nothing for PE1, or PE1 has nothing at all
        assert!(refused(6144, 144).contains("no outputs for PE1"));
        assert!(refused(14400, 80).contains("no outputs for PE1"));
        // a last tile, or every tile, with scale loads of its own
        assert!(refused(1024, 10000).contains("tile 13 needs scale loads of its own"));
        assert!(refused(64, 4160).contains("tile 0 needs scale loads of its own"));
        // the way out that the message names, for every K that can run into this
        for k in [8, 16, 32, 48].into_iter().chain((64..=7168).step_by(64)) {
            for n in (16..=2 * SCALE_CHANNELS_PER_PE).step_by(16) {
                let p = plan(LinearSpec { k, n, flat_input: false }).unwrap();
                assert!((0..p.tiles()).all(|t| !split_load(&p, t)), "{k}x{n}");
            }
        }
        // the last scale load would have to start 48 channels earlier, but positions count in 32
        assert!(refused(3072, 4176).contains("units past the layer's"));
    }

    fn tiles(k: usize, n: usize) -> Vec<(usize, usize)> {
        let p = plan(LinearSpec { k, n, flat_input: false }).unwrap();
        p.pe0.iter().copied().zip(p.pe1.iter().copied()).collect()
    }

    #[test]
    fn tiling_matches_reference_compiles() {
        assert_eq!(tiles(64, 64), vec![(64, 0)]);
        assert_eq!(tiles(576, 576), vec![(320, 256)]);
        assert_eq!(tiles(1024, 1024), vec![(256, 256), (256, 256)]);
        assert_eq!(tiles(2048, 448), vec![(128, 128), (128, 64)]);
        assert_eq!(tiles(4096, 576), vec![(128, 64), (64, 64), (64, 64), (64, 64)]);
        assert_eq!(tiles(2048, 2048), vec![(192, 192); 4].into_iter().chain(vec![(128, 128); 2]).collect::<Vec<_>>());
        let p = plan(LinearSpec { k: 8192, n: 1024, flat_input: false }).unwrap();
        assert!(!p.double_buffered && p.tiles() == 8);
        let p = plan(LinearSpec { k: 1024, n: 6144, flat_input: false }).unwrap();
        assert_eq!(p.loads.iter().map(|l| (l.tile, l.count, l.len)).collect::<Vec<_>>(), vec![(0, 2, 1920), (5, 2, 1152)]);
    }

    #[test]
    fn single_tile_command_words() {
        // Our k64_n64 reference compile, command 2, non-zero words other than the checksum.
        let p = plan(LinearSpec { k: 64, n: 64, flat_input: false }).unwrap();
        let cmds = commands(&p, 127.498_05, -0.501_937_9);
        let c = &cmds[2];
        assert_eq!(c.get(94), 0x40_0040);
        assert_eq!(c.get(131), 0x40_0040);
        assert_eq!(c.get(132), 8);
        assert_eq!(c.get(144), 0x2002_4004);
        assert_eq!(c.get(145), (0x11 << 24) | (4 << 12) | 4);
        assert_eq!(cmds.len(), 4);
        assert!(cmds.iter().all(|c| c.checksum_ok()));
    }

    #[test]
    fn pack_unpack() {
        let p = plan(LinearSpec { k: 72, n: 128, flat_input: false }).unwrap();
        let q: Vec<i8> = (0..128 * 72).map(|i| (i % 251) as i8).collect();
        let s: Vec<f32> = (0..128).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..128).map(|i| -(i as f32)).collect();
        let blob = pack_weights(&p, &q, &s, &b).unwrap();
        assert_eq!(blob.len(), 8 * 128 + 128 * 128);
        let (q2, s2, b2) = unpack_weights(&p, &blob).unwrap();
        assert_eq!((q2, s2, b2), (q, s, b));
    }

    #[test]
    fn partial_weight_groups_are_fetched_whole() {
        for (k, n) in [(10, 16), (10, 80)] {
            let spec = LinearSpec { k, n, flat_input: false };
            let data = LinearData { q: &vec![1; k * n], scale: &vec![1.0; n], bias: &vec![0.0; n], inv: 1.0, off: 0.0 };
            let ng = match M1a.compile_linear(spec, &data) {
                Ok(ng) => ng,
                Err(TargetError::Unsupported { .. }) => continue,
                Err(e) => panic!("K={k}, N={n}: unexpected error: {e}"),
            };
            let cmds = decode(&ng.rmap).unwrap();
            let linear_cmds: Vec<_> = cmds.iter().filter(|c| c.get(0) == CLS_LINEAR).collect();
            assert!(!linear_cmds.is_empty(), "K={k}, N={n}: expected a linear command");
            for c in linear_cmds {
                for (ctrl_w, fetch_w, len_w, src_w, n_w, k_w) in [(125, 130, 131, 132, 94, 99), (210, 215, 216, 217, 179, 184)] {
                    if c.get(fetch_w) == 0 {
                        continue;
                    }
                    let partial = ((c.get(ctrl_w) >> 11) & 7) as usize * 16;
                    let pe_outputs = c.low(n_w) as usize;
                    let rows = c.high(k_w) as usize;
                    let fetched_bytes = c.high(len_w) as usize * UNIT;
                    let expected_lanes = if partial == 0 { pe_outputs } else { pe_outputs - LANES + partial };
                    assert_eq!(
                        fetched_bytes,
                        rows * expected_lanes,
                        "K={k}, N={n}: fetched {fetched_bytes} bytes for {rows}x{expected_lanes} weight group"
                    );
                    let src_bytes = c.get(src_w) as usize * UNIT;
                    assert!(src_bytes + fetched_bytes <= ng.weight.len(), "K={k}, N={n}: fetch exceeds weight section");
                }
            }
        }
    }

    #[test]
    fn oversized_layers_are_errors() {
        for (k, n) in [(2048, 65536), (4096, 65473)] {
            let spec = LinearSpec { k, n, flat_input: false };
            let res = plan_placed(spec, 1, Placement::default());
            assert!(matches!(res, Err(TargetError::Unsupported { .. })), "K={k}, N={n} should be rejected as unsupported, got {res:?}");
        }
        for (k, n) in [(usize::MAX, 64), (64, usize::MAX)] {
            let res = plan(LinearSpec { k, n, flat_input: false });
            assert!(
                matches!(res, Err(TargetError::Unsupported { .. } | TargetError::Invalid(_))),
                "K={k}, N={n} should return Err instead of overflowing, got {res:?}"
            );
        }
    }
}
