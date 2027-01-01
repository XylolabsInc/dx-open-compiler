// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Static checks of an M1A command stream before it runs on a device. A malformed command can
//! leave the NPU waiting forever (one with an unset PE1 bank word did), so every graph we build
//! by hand passes these first. The reference compiles (tools/oracle) and recorded silicon
//! runs inform the checks below.
//!
//! - word 237 is the XOR of words 0..237, words 238 and 239 are zero;
//! - words 120 and 205 (the SRAM banks of PE0 and PE1) are set, each byte a bank below 18 or 0x3F;
//!   compute commands name an input and an output bank for PE0; stores and prefetches name none;
//! - commands with operation flags enable the input block unless they have a recognized
//!   SRAM or layout instruction. A PE with named banks must be active, and a linear tile
//!   whose PE1 names no banks carries the idle-PE marker;
//! - every SRAM address a descriptor uses lies inside the 18 banks, and the main load of a compute
//!   command lands in a bank that it names for that PE or for PE0. Elsewhere it has to be an operand
//!   of the other PE or of the next command that computes, apart from everything this one uses;
//! - every DRAM range (input and operand loads, stores, weight fetches, scale and bias loads) lies
//!   inside its memory region;
//! - a prefetch either loads from DRAM or copies inside SRAM; a copy's source and destination lie
//!   inside the banks and apart, and no two of its transfers land on each other, except in scratch
//!   space whose data the PE has copied on;
//! - PE0's operands of an elementwise command have one size, and a command that loads two images
//!   (a residual or a product of two tensors) loads the sizes of its K, N, input and output pixels;
//! - a weight fetch's width field (bits 4-7 of word 125 or 210) is at most 4, and a packed fetch
//!   (2, 4 or 6 bits, see [`crate::m1a_pack`]) sits on a linear command, has equal length halves
//!   and fetches exactly its tile: n x K x width / 8 bytes;
//! - a partial 64-channel weight group (bits 11-13 of word 125 or 210) takes the SRAM of a whole
//!   one, and no image of the command lies in a bank that this reaches;
//! - in a layer that stores its scales in front of its biases, no scale load reads past the last
//!   scale into the biases: a tile would then use another channel's values.
//! - an unbatched PE0-only dense 1x1 row linear with strided FP32 output and stored K below 64
//!   is refused for multiple pixels after a firmware timeout on that form.

use crate::m1a::{
    BANK_UNITS, BIAS_OFFSET, CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, LANES, NONE4, SCALE_BASES,
    SCALE_CHANNELS_PER_PE, SRAM_BANKS, UNIT,
};
use crate::m1a_pack::{width, width_field};
use dxcc_command::Command;

/// Classes of the linear command with an INT8 output (also data movement) and of the convolution
/// over a 3-channel image, in our references.
const CLS_LINEAR_INT8: u32 = 0x808;
/// 64-byte units of a scale memory: 4,096 FP32 values
const SCALE_UNITS: u64 = 2 * SCALE_CHANNELS_PER_PE as u64 / 16;
const CLS_FIRST_CONV: u32 = 0x8;
const CLS_PREFETCH: u32 = 0x0;
const SRAM_BASE: u64 = 0x400_0000;

/// Memory region sizes in bytes (rmap_info `memory`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Regions {
    pub weight: u64,
    pub input: u64,
    pub output: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Region {
    Weight,
    Input,
    Output,
}

fn bank_bytes(w: u32) -> [u8; 4] {
    w.to_le_bytes()
}

fn named(w: u32) -> impl Iterator<Item = u64> {
    bank_bytes(w).into_iter().filter(|&b| b != 0x3F).map(u64::from)
}

/// The unsupported command form observed on a 64-pixel DX-M1 probe. A small stored K is valid
/// for scalar linears and for the batched channel split used by a working 64-pixel graph.
pub fn unsupported_row_linear(c: &Command) -> Option<String> {
    let k = c.high(99);
    let pixels = c.low(95);
    if c.get(0) == CLS_LINEAR
        && c.get(1) == 0x2000_0800 // unbatched
        && c.get(205) == NONE4 // PE1 is idle
        && c.high(95) == 1
        && pixels > 1
        && c.get(113) == 0x4000_0004 // strided FP32 output
        && c.low(99) == 0x0840 // 1x1 kernel
        && (1..LANES as u32).contains(&k)
        && k == c.high(97) // dense
        && c.low(101) == 0x21
    {
        return Some(format!(
            "unbatched PE0-only 1x1 row linear with strided FP32 output, stored K={k} and {pixels} pixels \
             (this command form timed out on DX-M1)"
        ));
    }
    None
}

/// Word 83 (168 on PE1) controls the input block. The FP32 ALU can run
/// from SRAM alone. Each PE still needs its own enable, shape and banks.
fn sram_alu(c: &Command, pe: usize) -> bool {
    let w = |i: usize| c.get(i + pe);
    let [src, weight, dst, rhs] = bank_bytes(w(120));
    let u = w(116);
    if c.get(0) != CLS_ELEMENTWISE
        || w(83) != 0
        || w(126) != 0
        || w(134) != 0 && !loaded_reduction(c)
        || src == 0x3f
        || dst == 0x3f
        || weight != 0x3f
        || w(94) != 0x40_0000
        || w(102) != 0x41_0000
        || w(118) != 4
        || !(1..=BANK_UNITS).contains(&u)
    {
        return false;
    }
    // the result has a bank of its own among those of both PEs
    let banks = [bank_bytes(c.get(120)), bank_bytes(c.get(205))].concat();
    if banks.iter().filter(|&&b| b == dst).count() != 1 {
        return false;
    }
    if c.get(1) == 0x4080_2000 {
        // Word 121 holds the live values of a row and its length in units. That length has 8 bits, so
        // a row has at most 255 x 16 values. Mode 4 is a sum, mode 5 a maximum.
        let (mode, live, width) = (w(121) >> 24, w(121) >> 8 & 0xffff, w(121) & 0xff);
        let rows = w(122) & 0xffff;
        return c.get(13) == 0
            && w(113) == 0
            && w(92) == 0x8001_000a
            && u == rows.div_ceil(16)
            && rhs == 0x3f
            && matches!(w(125), 1 | 0x41)
            && matches!(mode, 4 | 5)
            && width > 0
            && width == live.div_ceil(16)
            && rows > 0
            && width * rows <= BANK_UNITS
            && w(122) >> 16 == width * rows;
    }
    if c.get(1) != 0x4000_0000 || w(92) != 0x8001_0004 {
        return false;
    }
    // A broadcast repeats a scalar per row of w75.low live values. A vector operand repeats
    // a row of w88.hi units w89.hi times. Scalar Newton steps use neither.
    let broadcast = c.low(75).div_ceil(16);
    let rhs_shape = match (c.get(75), w(87)) {
        (0, 0) => w(88) == 0 && w(89) == 0,
        (0, 1) => w(88) & 0xffff == 0 && w(89) & 0xffff == 0 && (w(88) >> 16) * (w(89) >> 16) == u,
        // Like the length in word 121, this one has 8 bits.
        (_, 0) => (1..=0xff).contains(&broadcast) && u.is_multiple_of(broadcast) && c.get(75) == (1 << 24) | (broadcast << 16) | c.low(75),
        _ => false,
    };
    if !rhs_shape {
        return false;
    }
    let op = c.get(13);
    // The product of a broadcast can leave its rows at a pitch of whole 64-value groups. PE1's
    // shorter part then names the length of PE0's.
    if w(113) != 0 {
        let short = pe != 0 && w(85) == c.get(85) && w(85) >> 16 == u + broadcast;
        // The rows can reach past the result's bank, but not into a bank that the command names.
        let units = u64::from(u / broadcast.max(1)) * u64::from(w(114));
        let last = u64::from(dst) + units.div_ceil(u64::from(BANK_UNITS)).max(1) - 1;
        let free = named(c.get(120)).chain(named(c.get(205))).all(|b| b <= u64::from(dst) || b > last);
        return op == 0x8080
            && rhs != 0x3f
            && broadcast != 0
            && (w(85) == u << 16 || short)
            && w(113) == 0x2000_0000 | broadcast
            && w(114) == broadcast.next_multiple_of(4)
            && matches!(w(125), 1 | 5)
            && last < SRAM_BANKS as u64
            && free;
    }
    if w(85) != u << 16 || !(w(125) == 1 || w(125) == 5 && op == 0x4080) {
        return false;
    }
    match op {
        0x80 | 0xa0 | 0x1080 => rhs == 0x3f,
        // two whole vectors only occur with both PEs at work
        0x4080 | 0x5080 | 0x8080 | 0xc080 => rhs != 0x3f && (u == 1 || broadcast != 0 || w(87) == 1 || c.get(205) != NONE4),
        _ => false,
    }
}

/// A two-PE maximum over adjacent DRAM blocks, each with 36 rows of nine values.
fn loaded_reduction(c: &Command) -> bool {
    c.get(1) == 0x4080_2000
        && c.get(120) == 0x3f00_3f04
        && c.get(205) == 0x3f02_3f06
        && c.get(136).checked_add(0x24) == Some(c.get(221))
        && [0, 85].into_iter().all(|pe| {
            [(121, 0x0500_0901), (122, 0x0024_0024), (125, 1), (134, 0xc001_0024), (135, 0x24), (137, 0x24)]
                .into_iter()
                .all(|(word, value)| c.get(word + pe) == value)
                && c.get(138 + pe) == SRAM_BASE as u32 + if pe == 0 { 0x2000 } else { 0x3000 }
                && [84, 85, 86, 87, 88, 89, 103, 104, 106, 114, 115, 126, 130, 139].into_iter().all(|word| c.get(word + pe) == 0)
        })
        && c.get(144) == 0
        && c.get(150) == 0
}

/// The shorter load brings one row of the second operand. The first operand and result are dense
/// tensors of the same size. Each lives entirely in its own bank.
fn repeats_row(c: &Command, whole: u64) -> bool {
    let (run, rows) = match c.get(13) {
        0x6080 => (0x20, 9),
        0xa080 => (0x40, 0x20),
        _ => return false,
    };
    let tensor = run * rows;
    c.get(0) == CLS_ELEMENTWISE
        && c.get(1) == 0x4040_2000
        && whole == u64::from(tensor)
        && [
            (17, 1.0f32.to_bits()),
            (21, 1.0f32.to_bits()),
            (83, 1),
            (84, 0),
            (85, tensor << 16 | run),
            (86, run << 16 | rows),
            (87, 1),
            (88, run << 16),
            (89, rows << 16),
            (92, 0x8001_0004),
            (94, 0x0040_0000),
            (102, 0x0041_0000),
            (103, 0),
            (104, 0),
            (106, 0),
            (113, 0x2000_0000 | run),
            (114, run),
            (115, rows),
            (116, tensor),
            (118, 4),
            (119, 0),
            (120, 0x0201_3f00),
            (121, 0),
            (122, 0),
            (125, 1),
            (126, 0x0301_0000 | tensor),
            (127, tensor),
            (129, SRAM_BASE as u32),
            (130, 0),
            (134, 0xc001_0000 | run),
            (135, run),
            (137, run),
            (138, SRAM_BASE as u32 + 2 * BANK_UNITS),
            (139, 0),
            (144, 0),
            (150, 0),
            (168, 1),
            (170, 0x0001_0001),
            (171, 1),
            (172, 1),
            (173, 0x0001_0000),
            (177, 0x0001_0004),
            (187, 0x0041_0000),
            (198, 0x4000_0001),
            (200, 1),
            (201, tensor),
            (205, NONE4),
            (210, 1),
            (211, 0),
            (215, 0),
            (219, 0),
            (224, 0),
        ]
        .into_iter()
        .all(|(word, value)| c.get(word) == value)
}

/// Both spatial tiles use the same 192 biases. PE0 loads those biases alongside its scales;
/// PE1 loads the same-sized scale table into its own memory.
fn shared_biases(c: &Command) -> bool {
    c.get(0) == CLS_LINEAR_INT8
        && c.get(1) == 0x2000_0200
        && c.get(13) == 0x1_728c
        && [
            (144, 0x200b_4016),
            (145, 0x1101_6016),
            (147, SCALE_BASES[0]),
            (149, SCALE_BASES[0] + BIAS_OFFSET),
            (150, 0x200b_0000),
            (151, 0x1001_6000),
            (153, SCALE_BASES[1]),
            (154, 0),
            (155, 0),
            (120, 0x0302_0400),
            (125, 0x41),
            (130, 0x4001),
            (131, 0x18c0_18c0),
            (133, SRAM_BASE as u32 + 4 * BANK_UNITS),
            (129, SRAM_BASE as u32),
            (138, SRAM_BASE as u32 + 3 * BANK_UNITS),
            (205, 0x0908_3f01),
            (210, 1),
            (214, SRAM_BASE as u32 + BANK_UNITS),
            (215, 0),
            (223, SRAM_BASE as u32 + 9 * BANK_UNITS),
        ]
        .into_iter()
        .all(|(word, value)| c.get(word) == value)
        && [0, 85].into_iter().all(|pe| {
            [
                (83, 0x400),
                (92, 0x8110_0100),
                (93, 0x4000_0000),
                (94, 0x0180_00c0),
                (95, 0x0002_0008),
                (96, 16),
                (97, 0x0840_0002),
                (98, 0x0008_00c0),
                (99, 0x0840_0840),
                (101, 0x21),
                (102, 0x0041_0000),
                (103, 0),
                (104, 0),
                (106, 0),
                (107, 0),
                (108, 0),
                (109, 0),
                (113, 0x2000_0000),
                (114, 0),
                (115, 0),
                (116, 0x30),
                (118, 0x1e00),
                (119, 0x0800_0001),
                (126, 0x0321_0010),
                (127, 0x20),
                (134, 0xc003_0010),
                (135, 0x20),
                (137, 0x10),
                (139, 0),
            ]
            .into_iter()
            .all(|(word, value)| c.get(word + pe) == value)
        })
        && c.get(128).checked_add(0x10) == Some(c.get(213))
        && c.get(136).checked_add(0x10) == Some(c.get(221))
        && c.get(146).checked_add(22).is_some_and(|end| end <= c.get(148))
        && c.get(148).checked_add(22).is_some_and(|end| end <= c.get(152))
        && c.get(152).checked_add(22).is_some_and(|end| end <= c.get(132))
}

/// Layout copies in the FFN and QKV probes use a loop descriptor in
/// place of the usual input block. A disabled ordinary load is invalid.
fn layout_copy(c: &Command) -> bool {
    if !matches!(c.get(125), 1 | 5) || c.get(92) != 0x8001_0004 || c.low(85) != 0 || c.high(85) == 0 || c.get(126) != 0 {
        return false;
    }
    match (c.get(0), c.get(1), c.get(13)) {
        (CLS_LINEAR_INT8, 0x2040_2000, 0x88) => {
            c.get(134) == 0
                && c.get(113) == 0x4000_0001
                && c.get(114) != 0
                && c.get(114).checked_mul(c.get(115)) == Some(c.high(85))
                && c.get(116) == 0x1_0000 | c.high(85)
        }
        (CLS_ELEMENTWISE, 0x4000_0000, 0x80) => {
            c.get(113) >> 28 == 2
                && c.get(114) != 0
                && c.get(116) == c.high(85)
                && c.get(168) == 1
                && c.get(201) == c.get(116)
                && c.get(210) == 1
        }
        _ => false,
    }
}

struct Checker<'a> {
    r: &'a Regions,
    issues: Vec<String>,
    i: usize,
}

impl Checker<'_> {
    fn fail(&mut self, msg: String) {
        self.issues.push(format!("command {}: {msg}", self.i));
    }

    fn dram(&mut self, what: &str, region: Region, at: u32, units: u64) {
        let (name, bytes) = match region {
            Region::Weight => ("WEIGHT", self.r.weight),
            Region::Input => ("INPUT", self.r.input),
            Region::Output => ("OUTPUT", self.r.output),
        };
        let end = (u64::from(at) + units) * UNIT as u64;
        if units == 0 || end > bytes {
            self.fail(format!("{what}: DRAM units {at:#x}+{units:#x} outside {name} ({bytes} B)"));
        }
    }

    fn sram(&mut self, what: &str, addr: u32, units: u64) {
        let top = SRAM_BASE + SRAM_BANKS as u64 * u64::from(BANK_UNITS);
        let a = u64::from(addr);
        if a < SRAM_BASE || a + units > top {
            self.fail(format!("{what}: SRAM {addr:#x}+{units:#x} outside the {SRAM_BANKS} banks"));
        }
    }

    /// Copies inside SRAM and the places where all channels of a prefetch write. The channels of a PE
    /// run in order: a later one can read what an earlier one wrote, and the third can overwrite the
    /// first one's block once the second has copied it. The two PEs run at once.
    fn prefetch(&mut self, c: &Command) {
        let all: Vec<Channel> = channels(c, 0).chain(channels(c, 1)).collect();
        let copies = all.iter().filter(|t| t.from.is_some()).count();
        if copies != 0 && copies != all.len() {
            self.fail("a prefetch both copies inside SRAM and loads from DRAM".into());
        }
        for t in &all {
            let Some(from) = t.from.as_ref() else { continue };
            let what = format!("PE{} {} copy", t.pe, t.what);
            // Two three-row source windows can share one row. The destination blocks stay disjoint.
            let shares = t.pe == 0 && t.what == "main" && from.shared_row() && matches!(t.to.stride, 0x6f47 | 0x7016);
            if !t.known || !(from.valid() || shares) || !t.to.valid() {
                self.fail(format!(
                    "{what}: invalid descriptor ({} blocks of {:#x} units, {:#x} and {:#x} apart)",
                    from.blocks, from.units, from.stride, t.to.stride
                ));
                continue;
            }
            self.area(&format!("{what} source"), from);
            self.area(&format!("{what} destination"), &t.to);
            if !from.apart(&t.to) {
                self.fail(format!("{what}: source and destination overlap"));
            }
        }
        for pe in [0, 1] {
            let ctl = if c.get(130 + 85 * pe) != 0 { 0x40 } else { 0 };
            if all.iter().any(|t| t.pe == pe && t.from.is_some()) && c.get(125 + 85 * pe) != ctl {
                self.fail(format!("PE{pe} control word {:#x} of an SRAM copy is not {ctl:#x}", c.get(125 + 85 * pe)));
            }
        }
        for (i, a) in all.iter().enumerate().filter(|(_, a)| a.to.valid()) {
            for (j, b) in all.iter().enumerate().skip(i + 1).filter(|(_, b)| b.to.valid()) {
                // scratch space: the channel between the two has copied the block on
                let moved = a.pe == b.pe && all[i + 1..j].iter().any(|t| t.from == Some(a.to));
                if !moved && !a.to.apart(&b.to) {
                    self.fail(format!("PE{} {} and PE{} {} transfers land on each other", a.pe, a.what, b.pe, b.what));
                }
                let reads = |x: &Channel, y: &Channel| x.from.as_ref().is_some_and(|f| f.blocks > 0 && f.units > 0 && !f.apart(&y.to));
                if a.pe != b.pe && (reads(a, b) || reads(b, a)) {
                    self.fail("one PE of a prefetch reads what the other writes".into());
                }
            }
        }
    }

    fn area(&mut self, what: &str, a: &Area) {
        match u32::try_from(a.at) {
            Ok(at) => self.sram(what, at, (a.blocks - 1) * a.stride + a.units),
            Err(_) => self.fail(format!("{what}: SRAM address {:#x}", a.at)),
        }
    }

    /// Loads of a command with a kernel (word 99) that takes two images: its own input and either the
    /// image to add to its N channels or, without a residual, the K x N matrix of a product of two
    /// tensors. The bank tells which PE's operand a load brings.
    fn two_operands(&mut self, c: &Command, residual: bool) {
        let issue = if residual { "residual loads do not match K and N" } else { "loads of a tensor product do not match K and N" };
        if !residual && c.get(13) != if c.get(0) == CLS_LINEAR { 0x80 } else { 0x188 } {
            self.fail("a command loads two operands but neither adds nor multiplies them".into());
        }
        if c.get(126) != 0 && c.get(134) == 0 {
            self.fail(issue.into());
        }
        // (address, units) of each PE's input and of its other operand
        let place = |b: u8, offset: u32| SRAM_BASE + u64::from(b) * u64::from(BANK_UNITS) + u64::from(offset);
        let operands: Vec<[(u64, u64); 2]> = [0, 85]
            .into_iter()
            .filter(|&b| c.get(120 + b) != NONE4)
            .map(|b| {
                let [input, matrix, _, added] = bank_bytes(c.get(120 + b));
                let (k, n) = (u64::from(c.high(97 + b)), u64::from(c.low(94 + b)));
                let image = k.div_ceil(64) * u64::from(c.low(97 + b)) * u64::from(c.high(98 + b));
                let other = if residual {
                    (place(added, c.get(106 + b)), n.div_ceil(64) * u64::from(c.get(96 + b)))
                } else {
                    (place(matrix, 0), (k * n).div_ceil(64))
                };
                [(place(input, c.get(103 + b)), image), other]
            })
            .collect();
        for (word, count, sram) in [(126, 0x3f, 129), (134, 0x3fff, 138), (211, 0x3f, 214), (219, 0x3fff, 223)] {
            // The channels of an idle PE1 load for the next command.
            if c.get(word) == 0 || word > 134 && c.get(205) == NONE4 {
                continue;
            }
            let (blocks, units) = (c.high(word) & count, c.low(word));
            let load = (u64::from(c.get(sram)), u64::from(blocks) * u64::from(units));
            // The second channels bring an input. PE0's main one brings its other operand or PE1's input.
            let fits = operands.iter().enumerate().any(|(pe, [input, other])| match word {
                126 | 211 => load == *input,
                134 => load == *other || pe == 1 && load == *input,
                _ => load == *input || load == *other,
            });
            if !fits {
                self.fail(issue.into());
            }
        }
    }

    /// The loads of a command that computes run at the same time.
    fn loads_apart(&mut self, c: &Command) {
        let mut loads: Vec<(usize, Area)> = Vec::new();
        for (word, count) in [(126, 0x3f), (134, 0x3fff), (211, 0x3f), (219, 0x3fff)] {
            let second = matches!(word, 126 | 211);
            let (at, stride) = if second { (c.get(word + 3), c.low(word)) } else { (c.get(word + 4), c.get(word + 3)) };
            let area = Area::new(at, c.high(word) & count, stride, c.low(word));
            if c.get(word) == 0 || !area.valid() {
                continue; // nothing, or reported elsewhere
            }
            for (other, a) in &loads {
                if !a.apart(&area) {
                    self.fail(format!("loads of words {other} and {word} land on each other"));
                }
            }
            loads.push((word, area));
        }
    }

    fn bank_of(addr: u32) -> u64 {
        (u64::from(addr).saturating_sub(SRAM_BASE)) / u64::from(BANK_UNITS)
    }
}

/// `blocks` of `units` units, `stride` apart, at an SRAM address.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Area {
    at: u64,
    blocks: u64,
    stride: u64,
    units: u64,
}

impl Area {
    fn new(at: u32, blocks: u32, stride: u32, units: u32) -> Self {
        Self { at: at.into(), blocks: blocks.into(), stride: stride.into(), units: units.into() }
    }

    fn valid(&self) -> bool {
        self.blocks > 0 && self.units > 0 && self.stride >= self.units
    }

    fn shared_row(&self) -> bool {
        self.blocks == 2 && self.units == 0xcf && self.stride == 0x8a
    }

    /// The SRAM banks that the blocks touch, one bit each.
    fn banks(&self) -> u32 {
        let Some(at) = self.at.checked_sub(SRAM_BASE).filter(|_| self.blocks > 0 && self.units > 0) else { return 0 };
        let bank = u64::from(BANK_UNITS);
        let end = SRAM_BANKS as u64 * bank;
        // blocks at most a bank apart leave no bank out
        let (n, step, len) = if self.stride <= bank {
            (1, bank, (self.blocks - 1) * self.stride + self.units)
        } else {
            (self.blocks, self.stride, self.units)
        };
        (0..n).map(|i| at + i * step).take_while(|&from| from < end).fold(0, |all, from| {
            let last = (from + len - 1).min(end - 1) / bank;
            (from / bank..=last).fold(all, |all, b| all | 1 << b)
        })
    }

    /// Whether two valid areas share no unit.
    fn apart(&self, other: &Self) -> bool {
        let (mut i, mut j) = (0, 0);
        while i < self.blocks && j < other.blocks {
            let (a, b) = (self.at + i * self.stride, other.at + j * other.stride);
            if a + self.units <= b {
                i += 1;
            } else if b + other.units <= a {
                j += 1;
            } else {
                return false;
            }
        }
        true
    }
}

/// The banks that a PE names: input, weights, result and second operand. An active PE1 without an input
/// or weights of its own uses those of PE0.
fn banks(c: &Command, off: usize) -> [u8; 4] {
    let (mut own, first) = (bank_bytes(c.get(120 + off)), bank_bytes(c.get(120)));
    if c.get(120 + off) != NONE4 {
        for i in [0, 1] {
            own[i] = if own[i] == 0x3F { first[i] } else { own[i] };
        }
    }
    own
}

/// Whether the commands of a class can have a kernel (word 99), whose words give the sizes of all operands.
fn kernel_class(cls: u32) -> bool {
    matches!(cls, CLS_LINEAR | CLS_LINEAR_INT8 | CLS_FIRST_CONV)
}

fn has_kernel(c: &Command, off: usize) -> bool {
    kernel_class(c.get(0)) && c.high(99 + off) != 0
}

/// The operands that a PE reads: the blocks of each one for a command with a kernel (word 99), or only
/// its bank without one.
fn operands(c: &Command, off: usize) -> Vec<(u64, Option<Area>)> {
    if c.get(120 + off) == NONE4 {
        return Vec::new();
    }
    let kernel = has_kernel(c, off);
    let place = |bank: u8| SRAM_BASE + u64::from(bank) * u64::from(BANK_UNITS);
    // blocks of 64 channels, `gap` units apart
    let image = |bank: u8, word: usize, channels: u32, px: u64, gap: u32| {
        let at = place(bank) + if kernel { u64::from(c.get(word + off)) } else { 0 };
        let area = Area { at, blocks: channels.div_ceil(64).into(), stride: px.saturating_add(gap.into()), units: px };
        (bank != 0x3F).then_some((at, kernel.then_some(area)))
    };
    let [input, matrix, _, other] = banks(c, off);
    let px = u64::from(c.low(97 + off)) * u64::from(c.high(98 + off));
    let mut all = Vec::new();
    all.extend(image(input, 103, c.high(97 + off), px, c.high(101 + off)));
    all.extend(image(other, 106, c.low(94 + off), c.get(96 + off).into(), c.low(102 + off)));
    if matrix != 0x3F && kernel && tensor_product(c) {
        let units = (u64::from(c.high(97 + off)) * u64::from(c.low(94 + off))).div_ceil(64);
        all.push((place(matrix), Some(Area { at: place(matrix), blocks: 1, stride: units, units })));
    }
    all
}

/// The product of two tensors: its matrix is an operand, not weights.
fn tensor_product(c: &Command) -> bool {
    c.get(13) == 0x80 || c.get(13) == 0x188 && c.get(1) != 0x2000_0800
}

/// What the DMA channels of a command write to SRAM, and what they read there.
fn transfers(c: &Command) -> (Vec<Area>, Vec<Area>) {
    let (mut written, mut read) = (Vec::new(), Vec::new());
    for off in [0, 85] {
        let w = |i: usize| c.get(i + off);
        let (h, units) = (c.high(126 + off), c.low(126 + off));
        written.push(Area::new(w(129), h & 0x3f, units, units));
        written.push(Area::new(w(133), w(130) & 0xfff, c.high(131 + off), c.high(131 + off)));
        let (h, copy) = (c.high(134 + off), c.high(134 + off) >> 8 == 0xD0);
        written.push(Area::new(w(138), if copy { h & 0xff } else { h & 0x3fff }, w(137), c.low(134 + off)));
        read.push(Area::new(w(143), c.high(139 + off) & 0x3fff, w(142).max(c.low(139 + off)), c.low(139 + off)));
        // copies inside SRAM
        read.push(Area::new(w(128), h_copy(w(128), c.high(126 + off) & 0x3f), w(127), units));
        read.push(Area::new(w(132), h_copy(w(132), w(130) & 0xfff), c.low(131 + off), c.high(131 + off)));
        read.push(Area::new(w(136), if copy { h & 0xff } else { 0 }, w(135), c.low(134 + off)));
    }
    written.retain(Area::valid);
    read.retain(|a| a.valid() || a.shared_row());
    (written, read)
}

/// The blocks of a copy whose source address lies in SRAM, or none.
fn h_copy(source: u32, blocks: u32) -> u32 {
    if u64::from(source) >= SRAM_BASE { blocks } else { 0 }
}

/// Why command `i` may not load `load` into a bank that it doesn't name for this PE. DX-COM does this
/// for an operand of the other PE and for one of the next command that computes [R].
fn early_load(cmds: &[Command], i: usize, load: &Area) -> Option<&'static str> {
    let c = &cmds[i];
    // one of the operands that start there has the size of the load, and none is larger
    let brings = |c: &Command, off: &[usize]| {
        let packed = |a: &Area| a.blocks == 1 || a.stride == a.units;
        let total = |a: &Area| a.blocks * a.units;
        let same = |a: &Area| a == load || packed(a) && packed(load) && total(a) == total(load);
        let within = |a: &Area| {
            packed(a) && packed(load) && total(a) <= total(load)
                || (a.blocks == 1 || a.stride == load.stride) && a.blocks <= load.blocks && a.units <= load.units
        };
        let there: Vec<_> = off.iter().flat_map(|&off| operands(c, off)).filter(|(at, _)| *at == load.at).map(|(_, area)| area).collect();
        there.iter().any(|a| a.as_ref().is_none_or(same)) && there.iter().flatten().all(within)
    };
    if !load.valid() {
        return Some("and is invalid");
    }
    // PE0 can read from the same address through an offset
    let here = brings(c, &[85]) && brings(c, &[0, 85]);
    // without a kernel, a PE that names banks can read more than images() counts
    let sized = |off: usize| has_kernel(c, off);
    if !sized(0) && !sized(85) || [0, 85].into_iter().any(|off| c.get(120 + off) != NONE4 && !sized(off)) {
        return Some("and doesn't show how much SRAM it uses itself");
    }
    if !here {
        // the commands up to the one that uses the load leave it alone
        let next = cmds[i + 1..].iter().position(|c| c.get(120) != NONE4 || c.get(205) != NONE4).map(|n| i + 1 + n);
        let Some(next) = next.filter(|&n| brings(&cmds[n], &[0, 85])) else {
            return Some("and is no operand of the other PE or the next command");
        };
        let touched = cmds[i + 1..=next].iter().any(|c| {
            let (written, read) = transfers(c);
            written.iter().any(|a| !a.apart(load)) || c.get(120) == NONE4 && read.iter().any(|a| !a.apart(load))
        });
        if touched {
            return Some("and another transfer takes its place");
        }
    }
    // what this command reads and writes itself
    let mut own: Vec<Area> = images(c);
    if here {
        own.retain(|a| a.at != load.at);
    }
    for off in [0, 85] {
        let bank = u64::from(banks(c, off)[1]);
        let kernel = |shift: u32| u64::from(c.get(99 + off) >> shift & 31).max(1);
        let units = u64::from(c.high(99 + off)) * kernel(6) * kernel(11) * u64::from(c.low(94 + off)).div_ceil(64);
        if bank != 0x3F && units != 0 && !tensor_product(c) {
            own.push(Area { at: SRAM_BASE + bank * u64::from(BANK_UNITS), blocks: 1, stride: units, units });
        }
        // the matrix of a product of two tensors, which images() leaves out
        own.extend(operands(c, off).into_iter().filter_map(|(at, area)| area.filter(|_| !here || at != load.at)));
        let len = c.high(131 + off);
        own.push(Area::new(c.get(133 + off), c.get(130 + off) & 0xfff, len, len));
    }
    own.extend(transfers(c).1);
    own.iter().any(|a| (a.valid() || a.shared_row()) && !a.apart(load)).then_some("over data that the command uses")
}

/// One DMA channel of a prefetch: the second operand's, the weights' or the main one.
struct Channel {
    pe: usize,
    what: &'static str,
    /// the class in the descriptor fits the kind of transfer
    known: bool,
    /// SRAM source of a copy, `None` for a load from DRAM
    from: Option<Area>,
    to: Area,
}

fn channels(c: &Command, pe: usize) -> impl Iterator<Item = Channel> {
    let base = 85 * pe;
    let second = (c.get(126 + base) != 0).then(|| {
        let (h, units, stride, source) = (c.high(126 + base), c.low(126 + base), c.get(127 + base), c.get(128 + base));
        let copy = u64::from(source) >= SRAM_BASE;
        let known = if copy { h & !0x3f == 0x340 } else { matches!(h & !0x3f, 0x100 | 0x300) };
        let from = copy.then(|| Area::new(source, h & 0x3f, stride, units));
        // the block count and stride of a load from DRAM show in `known`, too
        let known = known && h & 0x3f != 0 && stride >= units;
        Channel { pe, what: "second operand", known, from, to: Area::new(c.get(129 + base), h & 0x3f, units, units) }
    });
    let weights = (c.get(130 + base) != 0).then(|| {
        let (v, units, source) = (c.get(130 + base), c.high(131 + base), c.get(132 + base));
        let copy = u64::from(source) >= SRAM_BASE;
        let blocks = if copy { v & 0xfff } else { 1 };
        let from = copy.then(|| Area::new(source, blocks, c.low(131 + base), units));
        Channel { pe, what: "weight", known: !copy || v & !0xfff == 0x5000, from, to: Area::new(c.get(133 + base), blocks, units, units) }
    });
    let main = (c.get(134 + base) != 0).then(|| {
        let (h, units) = (c.high(134 + base), c.low(134 + base));
        let copy = h >> 8 == 0xD0;
        let blocks = if copy { h & 0xff } else { h & 0x3fff };
        let from = copy.then(|| Area::new(c.get(136 + base), blocks, c.get(135 + base), units));
        Channel { pe, what: "main", known: true, from, to: Area::new(c.get(138 + base), blocks, c.get(137 + base), units) }
    });
    [second, weights, main].into_iter().flatten()
}

/// Finds images in the SRAM that a partial weight group takes from them. Such a group has fewer than
/// 64 channels (their number / 16 in bits 11 to 13 of word 125 or 210), but the DX-M1 uses the room of
/// a whole one [R]: with an image of the same command there, one graph hung the card and another
/// returned wrong values without an error. Recorded graphs with other weights in the room, or with
/// data that an earlier command left there for a later one, returned the right values.
#[derive(Default)]
pub struct PartialGroups {
    /// SRAM units of fetched weights whose last group is partial: start, end, end of a whole group.
    held: Vec<(u64, u64, u64)>,
}

impl PartialGroups {
    /// Look at the next command of a stream.
    pub fn check(&mut self, c: &Command) -> Option<String> {
        let unit = |addr: u32| u64::from(addr).checked_sub(SRAM_BASE);
        let kernel = |off: usize, shift: u32| u64::from(c.get(99 + off) >> shift & 31).max(1);
        let group = |off: usize| u64::from(c.high(99 + off)) * kernel(off, 6) * kernel(off, 11);
        let mut used = Vec::new();
        for pe in [0, 1] {
            let off = 85 * pe;
            let len = u64::from(c.get(130 + off) & 0xfff) * u64::from(c.high(131 + off));
            let (Some(at), false) = (unit(c.get(133 + off)), len == 0 || unit(c.get(132 + off)).is_some()) else { continue };
            self.held.retain(|&(a, b, _)| at + len <= a || b <= at);
            if at + len > SRAM_BANKS as u64 * u64::from(BANK_UNITS) {
                continue; // refused elsewhere
            }
            // fetched alone, a group of n x 16 channels grows by 4 / n
            if let Some(alone) = (len * 4).checked_div(u64::from(c.get(125 + off) >> 11 & 7)) {
                // an idle PE1 has no kernel words; what it fetches for the next tile is the partial group alone
                let whole = if group(off) == 0 { alone } else { len.next_multiple_of(group(off)) };
                self.held.push((at, at + len, at + whole));
                used.push((pe, (at, at + len, at + whole)));
            }
        }
        for pe in [0, 1] {
            // weights that this command uses again, or PE1 those of PE0; a product of two tensors has none
            let off = 85 * pe;
            let bank = u64::from(banks(c, off)[1]);
            let fetched = c.get(130 + off) != 0 && bank_bytes(c.get(120 + off))[1] != 0x3F;
            if bank == 0x3F || fetched || tensor_product(c) {
                continue;
            }
            let start = bank * u64::from(BANK_UNITS);
            let end = start + group(off) * u64::from(c.low(94 + off)).div_ceil(64);
            used.extend(self.held.iter().filter(|&&(a, b, _)| a < end && start < b).map(|&held| (pe, held)));
        }
        if used.is_empty() {
            return None;
        }
        let images = images(c).iter().fold(0, |all, a| all | a.banks());
        let moved = [0, 85].into_iter().flat_map(|off| {
            [(126, 0x3f, 0, 129), (134, 0x3fff, 137, 138), (139, 0x3fff, 142, 143)].map(|(word, count, stride, sram)| {
                let units = c.low(word + off);
                let stride = if stride == 0 { units } else { c.get(stride + off) };
                Area::new(c.get(sram + off), c.high(word + off) & count, stride, units).banks()
            })
        });
        let moved = moved.fold(0, |all, banks| all | banks);
        used.into_iter().filter(|(_, (_, end, whole))| whole > end).find_map(|(pe, (_, end, whole))| {
            let room = Area { at: SRAM_BASE + end, blocks: 1, stride: whole - end, units: whole - end }.banks();
            let (hit, what) = if room & images != 0 { (room & images, "holds an image") } else { (room & moved, "a load or store uses") };
            (hit != 0).then(|| format!("PE{pe} partial weight group reaches bank {}, which {what}", hit.trailing_zeros()))
        })
    }
}

/// The result of PE0 (`off` 0) or PE1 (85). Word 116 holds its units. Words 113 and 114 give the length
/// and pitch of INT8 blocks with gaps, or the pitch of FP32 rows, one per pixel.
fn result(c: &Command, off: usize) -> Option<Area> {
    let bank = bank_bytes(c.get(120 + off))[2];
    let at = SRAM_BASE + u64::from(bank) * u64::from(BANK_UNITS) + u64::from(c.get(104 + off));
    let (units, run, pitch) = (c.low(116 + off).max(1), c.low(113 + off), c.get(114 + off));
    let row = c.low(94 + off) / 16;
    let gaps = |len: u32| len > 0 && pitch > len && units.is_multiple_of(len);
    let len = match c.get(113 + off) >> 28 {
        4 if run == 4 && gaps(row) => row,
        2 if (run != 4 || c.get(0) != CLS_LINEAR) && gaps(run) => run,
        _ => units,
    };
    let stride = if len == units { units } else { pitch };
    (bank != 0x3F).then(|| Area { at, blocks: (units / len).into(), stride: stride.into(), units: len.into() })
}

/// The images that a command with a kernel (word 99) reads and writes, block by block. Without one, an
/// operand's size is not in one place, so it counts as a whole bank.
fn images(c: &Command) -> Vec<Area> {
    let mut all = Vec::new();
    for off in [0, 85] {
        if c.get(120 + off) == NONE4 {
            continue;
        }
        let kernel = has_kernel(c, off);
        // blocks of 64 channels, `gap` units apart; an image without a size still takes its place
        let image = |bank: u8, offset: usize, channels: u32, px: u64, gap: u32| {
            let bank_units = u64::from(BANK_UNITS);
            let (at, units) = (SRAM_BASE + u64::from(bank) * bank_units, px.max(1));
            let stride = units.saturating_add(gap.into());
            let area = if kernel {
                Area { at: at + u64::from(c.get(offset + off)), blocks: channels.div_ceil(64).max(1).into(), stride, units }
            } else {
                Area { at, blocks: 1, stride: bank_units, units: bank_units }
            };
            (bank != 0x3F).then_some(area)
        };
        // PE1 can read PE0's image from an offset of its own
        let [input, _, _, other] = banks(c, off);
        let px = u64::from(c.low(97 + off)) * u64::from(c.high(98 + off));
        all.extend(image(input, 103, c.high(97 + off), px, c.high(101 + off)));
        all.extend(image(other, 106, c.low(94 + off), c.get(96 + off).into(), c.low(102 + off)));
        all.extend(result(c, off));
    }
    all
}

/// The values of scale memory that the scale load (word 144) of command `i` fills, if it doesn't start at
/// the beginning and no tile of the layer from there on reads any of them. The DX-M1 takes a tile's
/// scales from the position in words 107 and 192, wherever a load went: two layers with PE1's scales
/// loaded elsewhere gave PE1's outputs the scales of PE0 [R].
fn unread_scales(cmds: &[Command], i: usize) -> Option<std::ops::Range<u64>> {
    let (c, unit) = (&cmds[i], 16);
    let seg = u64::from(c.low(144) & 0x3FFF);
    let first = u64::from(c.get(147).checked_sub(SCALE_BASES[0])?) * unit;
    let filled = first..first + u64::from(c.get(145) >> 24) / 0x11 * seg * unit;
    if first == 0 || filled.is_empty() || c.get(147) >= SCALE_BASES[0] + BIAS_OFFSET {
        return None;
    }
    let reads = |t: &Command| {
        let hit = |off: usize| {
            let at = u64::from(t.get(107 + off)) * 32;
            t.get(120 + off) != NONE4 && at < filled.end && filled.start < at + u64::from(t.low(94 + off))
        };
        matches!(t.get(0), CLS_LINEAR | CLS_LINEAR_INT8) && (hit(0) || hit(85))
    };
    let layer = |t: &&Command| t.high(2) == c.high(2);
    (!cmds[i..].iter().take_while(layer).any(reads)).then_some(filled)
}

/// Observed PE0 results when a standalone SRAM DMA reads the immediately
/// preceding, unsynchronized producer. Other copy schedules are independent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SramCopyHazard {
    StaleSum,
    AffineDoubling,
    BroadcastHalf,
    AddHalf,
}

impl SramCopyHazard {
    pub fn reason(self) -> &'static str {
        match self {
            Self::StaleSum => "SRAM copy reads the old bank contents after a long PE0 sum on DX-M1",
            Self::AffineDoubling => "intra-bank SRAM doubling from 1 to 128 units after a PE0 affine hangs DX-M1",
            Self::BroadcastHalf => "upper-half SRAM copy after a large PE0 broadcast product hangs DX-M1",
            Self::AddHalf => "upper-half SRAM copy after a 256-unit PE0 add hangs DX-M1",
        }
    }
}

/// Restrict the timing model to the single-block copies measured on DX-M1.
pub fn sram_copy_hazard(alu: &Command, following: &[Command]) -> Option<SramCopyHazard> {
    let copy = following.first()?;
    if copy.get(0) != CLS_PREFETCH
        || copy.high(134) != 0xd001
        || copy.get(126) != 0
        || copy.get(211) != 0
        || copy.get(219) != 0
        || alu.high(2) != copy.high(2)
        || alu.get(205) != NONE4
        || alu.get(125) != 1
        || !sram_alu(alu, 0)
    {
        return None;
    }
    let [src, _, dst, _] = bank_bytes(alu.get(120));
    let base = crate::m1a::sram(u32::from(dst));
    let (from, to) = (copy.get(136), copy.get(138));
    match (alu.get(13), alu.get(116), copy.low(134)) {
        // With 64-word alignment, the first stale result was at 832
        // after a good 768. Limit the model to the tested chunk size.
        (0, 1, 1)
            if alu.get(121) >> 24 == 4
                && alu.low(122) == 1
                && (52..=128).contains(&alu.high(122))
                && alu.high(122).is_multiple_of(4)
                && alu.get(121) >> 8 & 0xffff == alu.high(122) * 16
                && from == base
                && ![src, dst].contains(&(Checker::bank_of(to) as u8)) =>
        {
            Some(SramCopyHazard::StaleSum)
        }
        // Match the measured gate expansion as a sequence. Shorter
        // expansions also occur in working padding and transpose paths.
        (0x80, 1, 1) => {
            let doubling = following.get(..7)?.iter().zip([1, 2, 4, 8, 16, 32, 64]).all(|(c, len)| {
                c.get(0) == CLS_PREFETCH
                    && c.high(2) == alu.high(2)
                    && c.get(134) == 0xd001_0000 | len
                    && c.get(136) == base
                    && c.get(138) == base + len
            });
            doubling.then_some(SramCopyHazard::AffineDoubling)
        }
        (0x8080, 256, 128) if alu.get(75) == 0x0110_0100 && from == base + 128 => Some(SramCopyHazard::BroadcastHalf),
        (0x8080, 512, 256) if alu.get(75) == 0x0120_0200 && from == base + 256 => Some(SramCopyHazard::BroadcastHalf),
        (0x4080, 256, 128)
            if alu.get(87) == 1 && alu.get(88) == 256 << 16 && alu.get(89) == 1 << 16 && from == base + 128 =>
        {
            Some(SramCopyHazard::AddHalf)
        }
        _ => None,
    }
}

/// Forms without a card match, including known wrong outputs and DX-M1 hangs:
/// - scale and bias loads that don't start at the beginning of their memory;
/// - unbatched PE0-only 64x64 at 13 or more pixels (monitoring_prep), and dual-PE
///   K=64 strided FP32 rows without matching card bytes for this mode, N and pixel count;
/// - multi-step PE0-only 1xW temporal convolution chains (several pixels, reloading an operand
///   bank) that attach a store or reload weights and scales without word 125 bit 2 (0x4) on the
///   preceding compute (`temporal_steps` hang);
/// - intra-bank SRAM copies (0xD0xx) reading a bank written by an unsynchronized dual-PE SRAM ALU
///   command in the same layer (Ling router z16 doubling hang);
/// - immediate PE0 SRAM copies covered by [`sram_copy_hazard`].
pub fn unverified(cmds: &[Command]) -> Vec<String> {
    warnings(cmds, true)
}

/// Allow new batch-8 lengths to be compiled for simulation and card probes.
/// Validation still reports them until their output bytes match on DX-M1.
pub(crate) fn emission_issues(cmds: &[Command]) -> Vec<String> {
    warnings(cmds, false)
}

fn warnings(cmds: &[Command], report_unproven_batch8: bool) -> Vec<String> {
    #[derive(Clone, Copy)]
    struct Pe0Mac {
        i: usize,
        layer: u32,
        in_bank: u8,
        res_bank: u8,
        w: u32,
        ctrl: u32,
    }
    let mut found = Vec::new();
    // Preceding PE0-only 1xW MAC in the same layer.
    let mut prev_pe0_mac: Option<Pe0Mac> = None;
    // (layer, cmd_index, dst_bank) of dual-PE SRAM ALU outputs written without w125/w210 bit 2.
    let mut unsynced_2pe_alu: Vec<(u32, usize, u64)> = Vec::new();
    for (i, c) in cmds.iter().enumerate() {
        let layer = c.high(2);
        if i > 0
            && let Some(hazard) = sram_copy_hazard(&cmds[i - 1], &cmds[i..])
        {
            found.push(format!("command {i}: {}", hazard.reason()));
        }
        if unread_scales(cmds, i).is_none() {
            for (pe, at) in [(0, 144), (1, 150)] {
                // scales and biases (low half), or scales alone
                let (count, seg) = match c.low(at) & 0x3FFF {
                    0 => (u64::from(c.get(at + 1) >> 28), u64::from(c.high(at) & 0x1FFF) * 2),
                    seg => (u64::from(c.get(at + 1) >> 24) / 0x11, seg.into()),
                };
                let units = count * seg;
                let loads = [("scale", at + 3, 0, true), ("bias", at + 5, BIAS_OFFSET, c.low(at) & 0x3FFF != 0)];
                for (what, word, offset, used) in loads {
                    let addr = c.get(word);
                    let known = |base: u32| addr == base + offset && units <= SCALE_UNITS;
                    if used && units > 0 && !SCALE_BASES.into_iter().any(known) {
                        let load = format!("{}{what} load {addr:#x}+{units:#x}", if pe == 0 { "" } else { "PE1 " });
                        found.push(format!(
                            "command {i}: {load} doesn't start at the beginning of its memory, a form that we haven't run on a card"
                        ));
                    }
                }
            }
        }
        if c.get(0) == CLS_LINEAR && c.high(95) == 1 && c.low(99) == 0x0840 && c.high(99) == LANES as u32 {
            let (n, pixels, mode) = (c.high(94), c.low(95), c.get(1));
            if c.get(205) == NONE4 && n == LANES as u32 && c.low(94) == n && mode == 0x2000_0800 && pixels >= 13 {
                found.push(format!(
                    "command {i}: unbatched PE0-only 64x64 1x1 linear over {pixels} pixels hangs DX-M1; batch by 4 (word 1 = 0x2040_2800) with strided FP32 output"
                ));
            } else if c.get(205) != NONE4
                && mode & 0x0800 != 0 // channels split across PEs, not separate image rows
                && c.get(113) == 0x4000_0004
                && c.get(198) == 0x4000_0004
            {
                let shape = || format!("command {i}: dual-PE 64x{n} 1x1 linear over {pixels} pixels");
                if mode == 0x2080_2800 {
                    // SmolVLA action_in and the two all-batch-8 probes, including both tails.
                    if report_unproven_batch8 && !matches!((n, pixels), (768, 10..=12 | 29 | 64)) {
                        found.push(format!("{} with batch 8 has no DX-M1 byte match yet", shape()));
                    }
                } else if mode != 0x2000_0800 || !crate::m1a::verified_unbatched_k64(n as usize, pixels as usize) {
                    found.push(format!(
                        "{} with mode {mode:#010x} risks wrong output or a DX-M1 hang; use batch 8 (word 1 = 0x2080_2800)",
                        shape()
                    ));
                }
            }
        }
        // Multi-step PE0-only 1xW temporal convolution without drain or without w125 bit 2 (0x4)
        // before a weight+scale tile reload (enc.front temporal_steps hang).
        let is_mac = matches!(c.get(0), CLS_LINEAR | CLS_LINEAR_INT8) && c.high(99) != 0;
        let closes_layer = matches!(c.get(0), CLS_STORE | CLS_STORE_INPUT) && c.get(125) == 2;
        if is_mac {
            if c.get(205) == NONE4 && c.high(95) == 1 {
                let w = c.low(95);
                if let Some(prev) = prev_pe0_mac
                    && prev.layer == layer
                    && (prev.w > 1 || w > 1)
                {
                    let loads_bank = |word: usize| {
                        let addr = c.get(word);
                        u64::from(addr) >= SRAM_BASE && {
                            let b = Checker::bank_of(addr);
                            b == u64::from(prev.in_bank) || (prev.res_bank != 0x3F && b == u64::from(prev.res_bank))
                        }
                    };
                    let reuses_operand = (c.get(134) != 0 && loads_bank(138)) || (c.get(126) != 0 && loads_bank(129));
                    if reuses_operand && c.get(139) != 0 {
                        found.push(format!(
                            "command {i}: PE0-only 1xW MAC attaches a store while reloading an operand bank of command {}, which hangs DX-M1; drain with a standalone store",
                            prev.i
                        ));
                    }
                    if reuses_operand && c.get(130) != 0 && c.get(144) != 0 && prev.ctrl & 4 == 0 {
                        found.push(format!(
                            "command {i}: PE0-only 1xW MAC reloads weights and scales without word 125 bit 2 (0x4) on command {}, which hangs DX-M1",
                            prev.i
                        ));
                    }
                }
                let b0 = bank_bytes(c.get(120));
                prev_pe0_mac = Some(Pe0Mac { i, layer, in_bank: b0[0], res_bank: b0[3], w, ctrl: c.get(125) });
            } else {
                prev_pe0_mac = None;
            }
        } else if closes_layer || prev_pe0_mac.is_some_and(|p| p.layer != layer) {
            prev_pe0_mac = None;
        }
        // Dual-PE SRAM ALU without sync bit (0x4) followed by an intra-bank SRAM copy of its output.
        if unsynced_2pe_alu.first().is_some_and(|&(l, _, _)| l != layer) {
            unsynced_2pe_alu.clear();
        }
        if c.get(0) == CLS_ELEMENTWISE && c.get(83) == 0 && c.get(205) != NONE4 {
            let b0 = bank_bytes(c.get(120));
            let b1 = bank_bytes(c.get(205));
            for (dst, ctrl) in [(b0[2], c.get(125)), (b1[2], c.get(210))] {
                if dst != 0x3F {
                    unsynced_2pe_alu.retain(|&(_, _, b)| b != u64::from(dst));
                    if ctrl & 4 == 0 {
                        unsynced_2pe_alu.push((layer, i, u64::from(dst)));
                    }
                }
            }
        } else if c.get(0) == CLS_PREFETCH {
            for base in [134usize, 219] {
                if c.high(base) >> 8 == 0xD0 {
                    let src_bank = Checker::bank_of(c.get(base + 2));
                    let dst_bank = Checker::bank_of(c.get(base + 4));
                    if src_bank == dst_bank
                        && let Some(&(_, alu_i, _)) = unsynced_2pe_alu.iter().find(|&&(_, _, b)| b == src_bank)
                    {
                        found.push(format!(
                            "command {i}: intra-bank SRAM copy in bank {src_bank} after unsynchronized dual-PE SRAM ALU command {alu_i} hangs DX-M1; prefetch constants directly instead"
                        ));
                    }
                }
            }
        } else if closes_layer {
            unsynced_2pe_alu.clear();
        }
    }
    found
}

/// Every rule above that `cmds` breaks, one line per problem (empty when the stream passes).
pub fn check(cmds: &[Command], r: &Regions) -> Vec<String> {
    let mut k = Checker { r, issues: Vec::new(), i: 0 };
    if cmds.is_empty() {
        k.issues.push("empty command stream".into());
    }
    // (layer, scale units, first scale unit) of the layer whose scales were loaded last
    let mut scales: Option<(u32, u64, u64)> = None;
    let mut groups = PartialGroups::default();
    for (i, c) in cmds.iter().enumerate() {
        k.i = i;
        let cls = c.get(0);
        if !c.checksum_ok() || c.get(238) != 0 || c.get(239) != 0 {
            k.fail("checksum (word 237) or trailing words 238/239".into());
        }
        let compute = matches!(cls, CLS_INPUT_CONVERT | CLS_LINEAR | CLS_ELEMENTWISE | CLS_LINEAR_INT8 | CLS_FIRST_CONV);
        if !compute && !matches!(cls, CLS_STORE | CLS_STORE_INPUT | CLS_PREFETCH) {
            k.fail(format!("unknown command class {cls:#x}"));
            continue;
        }
        for (pe, off) in [(0, 0), (1, 85)] {
            if !kernel_class(cls) && c.high(99 + off) != 0 {
                k.fail(format!("word {}: PE{pe} has a kernel, which class {cls:#x} doesn't use", 99 + off));
            }
        }
        if let Some(reason) = unsupported_row_linear(c) {
            k.fail(format!("word 1: {reason}"));
        }
        let (b0, b1) = (c.get(120), c.get(205));
        for (w, v) in [(120, b0), (205, b1)] {
            if v == 0 {
                k.fail(format!("word {w} (SRAM banks) is unset"));
            } else if bank_bytes(v).iter().any(|&b| b != 0x3F && b as usize >= SRAM_BANKS) {
                k.fail(format!("word {w} names a bank beyond {SRAM_BANKS}: {v:#010x}"));
            }
        }
        if compute {
            let b = bank_bytes(b0);
            if b[0] == 0x3F || b[2] == 0x3F {
                k.fail(format!("word 120 names no input or output bank for PE0: {b0:#010x}"));
            }
            let reduction = cls == CLS_ELEMENTWISE && c.get(1) == 0x4080_2000;
            let resident = sram_alu(c, 0);
            if reduction && !resident {
                k.fail("invalid SRAM reduction shape or PE0 block".into());
            } else if c.get(13) != 0 && c.get(83) == 0 && !resident && !layout_copy(c) {
                k.fail("PE0 block (word 83) disabled without a valid SRAM or layout operation".into());
            }
            // a formatter block has no word 83/168 but its row-pitch word 77/162 [R];
            // a resident dual-PE SRAM ALU op leaves word 168 clear and has the same fields on PE1
            let works = if resident { sram_alu(c, 85) } else { c.get(168) != 0 || c.get(162) != 0 };
            if b1 != NONE4 && (c.get(210) == 0 || !works) {
                k.fail("PE1 names banks but its block (words 168, 210) is disabled".into());
            }
            if (resident || matches!(cls, CLS_LINEAR | CLS_LINEAR_INT8 | CLS_FIRST_CONV)) && b1 == NONE4 && c.get(177) != 0x8001_0000 {
                k.fail("command with an idle PE1 lacks the idle marker (word 177)".into());
            }
        } else if b0 != NONE4 || b1 != NONE4 {
            k.fail("stores and prefetches name no SRAM banks (words 120, 205 = 0x3F3F3F3F)".into());
        }
        if cls == CLS_PREFETCH {
            k.prefetch(c);
        }
        let copies = |at: usize| cls == CLS_PREFETCH && u64::from(c.get(at)) >= SRAM_BASE;
        // loads: PE0 at 134, PE1 at 219 (INPUT region for the graph input, else OUTPUT); a load of
        // several segments (blocked INT8 inputs) reads `count` segments `stride` units apart
        for (base, banks, pe) in [(134, b0, 0), (219, b1, 1)] {
            let h = c.high(base);
            if h == 0 {
                continue;
            }
            if h >> 8 == 0xD0 {
                if cls == CLS_PREFETCH {
                    continue; // checked above
                }
                // an SRAM-to-SRAM copy (class 0xD0): `count` segments, source and destination
                // strides at words +1 and +3, both addresses in SRAM [R]
                let (count, seg) = (u64::from(h & 0xFF).max(1), u64::from(c.low(base)));
                k.sram(&format!("PE{pe} copy source"), c.get(base + 2), (count - 1) * u64::from(c.get(base + 1)) + seg);
                k.sram(&format!("PE{pe} copy destination"), c.get(base + 4), (count - 1) * u64::from(c.get(base + 3)) + seg);
                if compute {
                    k.fail(format!("PE{pe} SRAM copy on a compute command"));
                }
                continue;
            }
            let count = u64::from(h & 0x3FFF);
            let len = u64::from(c.low(base));
            let stride = u64::from(c.get(base + 1));
            let sram_stride = u64::from(c.get(base + 3));
            if count == 0 || len == 0 || stride < len || sram_stride < len {
                k.fail(format!("PE{pe} load is empty or its segments overlap"));
            }
            // The stride need not equal the segment length. Check the
            // end of the last segment, even for a nonzero INPUT offset.
            let extent = |step| count.saturating_sub(1) * step + len;
            let region = if h & 0x8000 != 0 { Region::Output } else { Region::Input };
            k.dram(&format!("PE{pe} load"), region, c.get(base + 2), extent(stride).max(stride));
            k.sram(&format!("PE{pe} load"), c.get(base + 4), extent(sram_stride).max(sram_stride));
            let bank = Checker::bank_of(c.get(base + 4));
            if compute && !named(banks).any(|b| b == bank) && !named(b0).any(|b| b == bank) {
                let load = Area::new(c.get(base + 4), count as u32, sram_stride as u32, len as u32);
                if let Some(issue) = early_load(cmds, i, &load) {
                    k.fail(format!("PE{pe} load lands in bank {bank}, which the command does not name, {issue}"));
                }
            }
        }
        // second load of a prefetch, or second operand of an elementwise command or quantizer, whose
        // operands have one size, or the input of a command with a kernel (see `two_operands`)
        let residual = matches!(cls, CLS_LINEAR | CLS_LINEAR_INT8) && c.get(13) & 0x1_4200 == 0x1_4200;
        let kernel = residual || c.get(99) != 0;
        for (base, pe) in [(126, 0), (211, 1)] {
            let h = c.high(base);
            if c.get(base) == 0 || copies(base + 2) {
                continue;
            }
            let (blocks, units, stride) = (u64::from(h & 0x3f), u64::from(c.low(base)), u64::from(c.get(base + 1)));
            // INPUT is possible on commands that compute, too: DX-COM's driving graphs have it
            let region = if h & !0x3f == 0x100 { Region::Input } else { Region::Output };
            if matches!(region, Region::Output) && h & !0x3f != 0x300 || blocks == 0 || units == 0 || stride < units {
                k.fail(format!("PE{pe} second operand: invalid descriptor {:#010x}, {stride:#x} apart", c.get(base)));
                continue;
            }
            k.dram(&format!("PE{pe} second operand"), region, c.get(base + 2), (blocks - 1) * stride + units);
            k.sram(&format!("PE{pe} second operand"), c.get(base + 3), blocks * units);
            let main = u64::from(c.high(134) & 0x3fff) * u64::from(c.low(134));
            if pe == 0
                && !kernel
                && compute
                && (cls == CLS_LINEAR || c.get(130) == 0)
                && blocks * units != main
                && !repeats_row(c, blocks * units)
            {
                k.fail(format!("operands of different sizes ({:#x} and {main:#x} units)", blocks * units));
            }
        }
        if compute {
            k.loads_apart(c);
            for a in images(c) {
                k.area("image", &a);
            }
        }
        if compute && kernel && (c.get(126) != 0 || c.get(211) != 0) {
            k.two_operands(c, residual);
        }
        // stores: (0x4000 | segments) << 16 | segment units, then stride, DRAM, units, SRAM
        for (base, pe) in [(139, 0), (224, 1)] {
            let h = c.high(base);
            if h == 0 {
                continue;
            }
            let (count, seg) = (u64::from(h & 0x3FFF), u64::from(c.low(base)));
            // segments `stride` apart, in DRAM (word base + 1) and in SRAM (word base + 3)
            let (dram_stride, sram_stride) = (u64::from(c.get(base + 1)), u64::from(c.get(base + 3)));
            if count == 0 || seg == 0 || count > 1 && (dram_stride < seg || sram_stride < seg) {
                k.fail(format!("PE{pe} store has an invalid descriptor"));
                continue;
            }
            k.dram(&format!("PE{pe} store"), Region::Output, c.get(base + 2), (count - 1) * dram_stride + seg);
            k.sram(&format!("PE{pe} store"), c.get(base + 4), (count - 1) * sram_stride + seg);
        }
        if let Some(issue) = groups.check(c) {
            k.fail(issue);
        }
        // weight fetches: length in the high half of the second word; the width in the PE's
        // control word, with the tile shape (outputs, input rows) at 94 / 99 (PE1 85 words on)
        for (base, pe) in [(130, 0), (215, 1)] {
            if c.get(base) == 0 || copies(base + 2) {
                continue;
            }
            // `count` segments, whose stride follows their length, packed in SRAM
            let (count, seg, stride) = (u64::from(c.get(base) & 0xfff), u64::from(c.high(base + 1)), u64::from(c.low(base + 1)));
            if c.get(base) & !0xfff != 0x4000 || count == 0 || count > 1 && stride < seg {
                k.fail(format!("PE{pe} weight fetch has an unknown descriptor {:#x}, {:#x}", c.get(base), c.get(base + 1)));
            }
            let len = count * seg;
            k.dram(&format!("PE{pe} weight fetch"), Region::Weight, c.get(base + 2), count.saturating_sub(1) * stride + seg);
            k.sram(&format!("PE{pe} weight fetch"), c.get(base + 3), len);
            let off = 85 * pe;
            let field = width_field(c.get(125 + off));
            if field != 0 && width(c.get(125 + off)).is_none() {
                k.fail(format!("PE{pe} weight width field {field} (2, 4, 5, 6, 7 or 8 bits)"));
            } else if field > 0 && field < 8 {
                let bits = u64::from(field);
                let (n, rows) = (u64::from(c.low(94 + off)), u64::from(c.high(99 + off)));
                if cls != CLS_LINEAR {
                    k.fail(format!("PE{pe} packed weights on a command of class {cls:#x}"));
                }
                if c.low(base + 1) != c.high(base + 1)
                    || n == 0
                    || !n.is_multiple_of(LANES as u64)
                    || n * rows * bits != 8 * UNIT as u64 * len
                {
                    k.fail(format!("PE{pe} {bits}-bit weight fetch of {len:#x} units does not match its {n} x {rows} tile"));
                }
            }
        }
        if let Some(filled) = unread_scales(cmds, i) {
            let (a, b) = (filled.start, filled.end - 1);
            k.fail(format!(
                "scale load fills values {a} to {b} of scale memory, but no tile reads them: some outputs get the scales of others"
            ));
        }
        // scale and bias loads (PE0 at 144..150, PE1 at 150..156): segments of `seg` 64-byte units, `stride` apart
        for (pe, base) in [144usize, 150].into_iter().enumerate() {
            if c.get(base) != 0 {
                let seg = u64::from(c.low(base) & 0x3FFF);
                // word base + 1: scale and bias segment counts, then the scale and the bias stride
                let w = c.get(base + 1);
                let (count, bias_count) = (u64::from(w >> 28), u64::from(w >> 24 & 0xF));
                let (scale_stride, stride) = (u64::from(w >> 12 & 0xFFF), u64::from(w & 0xFFF));
                let extent = count.saturating_sub(1) * scale_stride + seg;
                let bias_extent = bias_count.saturating_sub(1) * stride + seg;
                // A layer with a scale per channel (flag 0x200 of word 13) but without biases (0x1_0000)
                // loads its scales alone. The upper half of each word describes them, as in a load of both.
                // With 0xC in the low digit of word 13, PE0's load brings the biases of both PEs, and PE1's
                // only the scales of PE1.
                let shared_biases = pe == 1 && shared_biases(c);
                if c.low(base) == 0 && (c.get(13) & 0x1_0200 == 0x200 || shared_biases) {
                    let (seg, count) = (u64::from(c.high(base) & 0x1FFF) * 2, u64::from(c.get(base + 1) >> 28));
                    let stride = u64::from(c.get(base + 1) >> 12 & 0xFFF);
                    let known =
                        c.high(base) >> 13 == 1 && c.get(base + 1) & 0x0F00_0FFF == 0 && c.get(base + 4) == 0 && c.get(base + 5) == 0;
                    // two segments at most, one on the second descriptor, in the units of one scale memory
                    if !known || seg == 0 || !(1..=2 - pe as u64).contains(&count) || stride < seg || count * seg > SCALE_UNITS {
                        k.fail(format!("PE{pe} scale load without biases has an invalid descriptor"));
                        continue;
                    }
                    let what = if pe == 0 { "scale load" } else { "PE1 scale load" };
                    k.dram(what, Region::Weight, c.get(base + 2), (count - 1) * stride + seg);
                    continue;
                }
                if count != bias_count {
                    k.fail(format!("PE{pe} scale and bias loads have {count} and {bias_count} segments"));
                }
                if seg == 0 || count == 0 {
                    k.fail(format!("PE{pe} scale and bias load is empty"));
                }
                if count * seg > SCALE_UNITS {
                    k.fail(format!("PE{pe} scale and bias load exceeds scale memory"));
                }
                k.dram(if pe == 0 { "scale load" } else { "PE1 scale load" }, Region::Weight, c.get(base + 2), extent);
                k.dram(if pe == 0 { "bias load" } else { "PE1 bias load" }, Region::Weight, c.get(base + 4), bias_extent);
                // The biases follow the scales, so their distance is the number of scale units. The
                // first load of a layer starts at its first scale. Not covered: layers stored the
                // other way round (some DX-COM graphs), and loads into the middle of scale memory
                // after a prefetch, whose offsets follow DX-COM (FORMAT.md section 6).
                let (at, bias) = (u64::from(c.get(base + 2)), u64::from(c.get(base + 4)));
                if pe == 0 && bias > at && c.get(base + 3) == SCALE_BASES[0] {
                    let (layer, len) = (c.high(2), bias - at);
                    let first = match scales {
                        Some((l, n, first)) if (l, n) == (layer, len) => first,
                        _ => at,
                    };
                    scales = Some((layer, len, first));
                    if at + extent > first + len {
                        k.fail(format!("scale load ends {:#x} units past the layer's {len:#x} units of scales", at + extent - first - len));
                    }
                }
            }
        }
    }
    k.issues
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::m1a_graph::{Pwl, TwoPlaneFfn, two_plane_ffn};

    #[test]
    fn combined_scale_and_bias_segments_must_fit_scale_memory() {
        use crate::ConvSpec;
        use crate::m1a::scale_load_at;
        use crate::m1a_conv::{ConvIo, conv_command, conv_plan};

        let p = conv_plan(ConvSpec { c: 64, n: 64, h: 2, w: 2, k: 1, s: 1, depthwise: false }).unwrap();
        let cmd = conv_command(&p, &ConvIo::single(&p), None);
        let r = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        for (count, seg) in [(1, 256), (2, 128), (1, 257), (2, 129)] {
            let mut cmd = cmd.clone();
            scale_load_at(&mut cmd, (0, 1024), count, seg, seg, 0, 0);
            cmd.seal();
            let issues = check(&[cmd], &r);
            if u64::from(count * seg) <= SCALE_UNITS {
                assert!(issues.is_empty(), "{issues:?}");
            } else {
                assert!(issues.iter().any(|i| i.contains("scale and bias load exceeds scale memory")), "{issues:?}");
            }
        }
    }

    fn ffn() -> (Vec<Command>, Regions) {
        let (d, f) = (128, 256);
        let (q13, q2) = (vec![1i8; 2 * f * d], vec![1i8; d * f]);
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            off_x: 0.0,
            one_plane_in: false,
            one_plane_down: false,
            b13: None,
            b2: None,
            down_k_split: 1,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            silu: &silu,
            device_split: false,
            wbits: [8, 8],
            compact_ops: false,
        };
        let g = two_plane_ffn(&m).unwrap();
        let size = |n: &str| g.memory.iter().find(|m| m.name == n).unwrap().size as u64;
        (dxcc_command::decode(&g.rmap).unwrap(), Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") })
    }

    #[test]
    fn our_graphs_pass() {
        let (cmds, r) = ffn();
        assert_eq!(check(&cmds, &r), Vec::<String>::new());
        let p = crate::m1a::plan(crate::LinearSpec { k: 2048, n: 7680, flat_input: false }).unwrap();
        let cmds = crate::m1a::commands(&p, 1.0, 0.0);
        let r = Regions { weight: p.weight_bytes() as u64, input: p.input_bytes() as u64, output: p.output_arena_bytes() as u64 };
        assert_eq!(check(&cmds, &r), Vec::<String>::new());
    }

    #[test]
    fn many_row_graph_passes() {
        use crate::m1a_graph::{FfnStage, RowsIo, two_plane_ffn_rows};
        let (d, f, rows) = (256, 640, 128);
        let (q13, q2) = (vec![1i8; 2 * f * d], vec![1i8; d * f]);
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            off_x: 0.0,
            one_plane_in: false,
            one_plane_down: false,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: false,
            down_k_split: 1,
            wbits: [8, 8],
            compact_ops: false,
        };
        for stop in [FfnStage::GateUp, FfnStage::Product, FfnStage::Down, FfnStage::Out] {
            let g = two_plane_ffn_rows(&m, rows, f, stop, RowsIo::Formatted).unwrap();
            let size = |n: &str| g.memory.iter().find(|m| m.name == n).unwrap().size as u64;
            let r = Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
            assert_eq!((g.input.size, g.input.formatted.is_some()), (2 * rows * d, true));
            assert_eq!(check(&dxcc_command::decode(&g.rmap).unwrap(), &r), Vec::<String>::new(), "{stop:?}");
        }
        // a blocked load reaching past its region is caught
        let g = two_plane_ffn_rows(&m, rows, 256, FfnStage::Out, RowsIo::Raw).unwrap();
        let r = Regions { weight: u64::MAX, input: (2 * rows * d - 64) as u64, output: u64::MAX };
        assert!(!check(&dxcc_command::decode(&g.rmap).unwrap(), &r).is_empty());
    }

    /// Outputs with an odd number of 64-channel groups in two-segment scale loads: every tile must
    /// find its own channels in scale memory, and the uncorrected loads must fail the check.
    #[test]
    fn odd_group_row_scales_match_their_tiles() {
        use crate::m1a::schedule_scales;
        use crate::m1a_rows::{RowPlan, commands, plan_rows};
        let sources = |p: &RowPlan| {
            let mut memory = Vec::new();
            let (mut channel0, mut channel1) = (0, p.pe0.iter().sum::<usize>());
            let mut wrong = 0;
            for t in 0..p.tiles() {
                if let Some(l) = p.loads.iter().find(|l| l.tile == t) {
                    memory = (0..l.count).flat_map(|i| (0..l.len).map(move |c| l.src + i * l.stride + c)).collect();
                }
                let (a, b) = p.scale_pos[t];
                for (at, channel, n) in [(a, channel0, p.pe0[t]), (b, channel1, p.pe1[t])] {
                    wrong += usize::from(!(0..n).all(|i| memory.get(at + i) == Some(&(channel + i))));
                }
                channel0 += p.pe0[t];
                channel1 += p.pe1[t];
            }
            assert_eq!(channel1, p.n);
            wrong
        };
        for (k, n, pixels) in [(1024, 6208, 128), (2560, 16320, 256), (4096, 12352, 256), (2048, 16448, 256), (2560, 19520, 256)] {
            let mut p = plan_rows(k, n, pixels).unwrap();
            let r = Regions { weight: (n * (8 + k)) as u64, input: 0, output: 1 << 40 };
            let stream = |p: &RowPlan| {
                let mut cmds = commands(p, 0);
                for c in &mut cmds {
                    c.seal();
                }
                cmds
            };
            assert_eq!((sources(&p), check(&stream(&p), &r)), (0, Vec::new()), "{k}x{n}");
            (p.loads, p.scale_pos) = schedule_scales(n, &p.pe0, &p.pe1, &vec![false; p.tiles()]);
            assert!(sources(&p) > 0, "{k}x{n}");
            let issues = check(&stream(&p), &r);
            assert!(!issues.is_empty() && issues.iter().all(|i| i.contains("scale load ends 0x4 units past")), "{k}x{n}: {issues:?}");
        }
    }

    #[test]
    fn device_split_graph_passes() {
        let (d, f) = (128, 256);
        let (q13, q2) = (vec![1i8; 2 * f * d], vec![1i8; d * f]);
        let silu = Pwl::linear(1.0);
        let m = TwoPlaneFfn {
            d,
            f,
            k: 256.0,
            inv_x: 10.0,
            off_x: 0.0,
            one_plane_in: false,
            one_plane_down: false,
            b13: None,
            b2: None,
            down_k_split: 1,
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            silu: &silu,
            device_split: true,
            wbits: [8, 8],
            compact_ops: false,
        };
        let g = two_plane_ffn(&m).unwrap();
        let size = |n: &str| g.memory.iter().find(|m| m.name == n).unwrap().size as u64;
        let r = Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
        assert_eq!(g.input.size, 4 * d);
        assert_eq!(check(&dxcc_command::decode(&g.rmap).unwrap(), &r), Vec::<String>::new());
    }

    #[test]
    fn sram_instructions_still_require_valid_shapes_banks_and_descriptors() {
        let g = crate::m1a_graph::rmsnorm(&[1.; 1024], 1e-6).unwrap();
        let cmds = dxcc_command::decode(&g.rmap).unwrap();
        let regions = Regions { input: 4096, output: 4096, weight: 4096 };
        assert!(check(&cmds, &regions).is_empty());
        for (index, word, value, issue) in [
            (0, 83, 0, "PE0 block"),
            (0, 134, 0x4002_0040, "outside INPUT"),
            (0, 134, 0x4001_0041, "outside INPUT"),
            (2, 132, 1, "outside WEIGHT"),
            (2, 136, 1, "outside OUTPUT"),
            (2, 138, 0x0400_9000, "outside the 18 banks"),
            (3, 205, 0, "word 205"),
            (3, 177, 0, "idle marker"),
            (4, 121, 0x404_0041, "reduction"),
            (4, 122, 0x40_0002, "reduction"),
            (5, 205, 0x3f03_3f02, "PE1 names banks"),
            (12, 75, 0, "PE0 block"),
            (12, 120, 0x3f06_3f01, "PE0 block"),
            (13, 120, 0x1201_3f06, "beyond 18"),
            (13, 88, 0x41_0000, "PE0 block"),
            (14, 141, 1, "outside OUTPUT"),
            (14, 239, 1, "trailing"),
        ] {
            let mut bad = cmds.clone();
            bad[index].set(word, value);
            bad[index].seal();
            let errors = check(&bad, &regions);
            assert!(errors.iter().any(|e| e.contains(issue)), "cmd {index} word {word}: {errors:?}");
        }
    }

    /// 32 of 64 lanes fetched from the middle of bank 2 end inside it, a whole group in bank 3; a
    /// whole group and 32 lanes of a second one that end with bank 2 need half a group more.
    #[test]
    fn a_partial_weight_group_keeps_its_banks_free_of_images() {
        let (cmds, r) = ffn();
        let i = cmds.iter().position(|c| c.get(0) == CLS_LINEAR && c.get(130) != 0).unwrap();
        let mut c = cmds[i].clone();
        c.set(125, 0x41 | 2 << 11);
        c.set(99, 0x800 << 16 | 1 << 11 | 1 << 6);
        let hit_at = |len: u32, at: u32, word: usize, v: u32| {
            let mut c = c.clone();
            c.set(131, len << 16 | len);
            c.set(133, SRAM_BASE as u32 + 2 * BANK_UNITS + at);
            c.set(120, 0x3F06_0205);
            c.set(205, 0x3F07_3F08);
            c.set(word, v);
            c.seal();
            check(&[c], &r).iter().any(|e| e.contains("partial weight group"))
        };
        let hit = |word: usize, v: u32| hit_at(0x400, 0x200, word, v);
        assert!(!hit(205, 0x3F07_3F08));
        assert!(hit(120, 0x3F06_0203)); // PE0's input
        assert!(hit(205, 0x3F03_3F08)); // PE1's output
        assert!(!hit(205, 0x3F04_3F08));
        // 0xC00 units from bank 2 end in bank 3, the whole 0x1000 units too: bank 4 stays free
        assert!(!hit_at(0xC00, 0, 205, 0x3F04_3F08));
        assert!(hit_at(0xC00, 0x400, 205, 0x3F04_3F08));
    }

    #[test]
    fn refuses_broken_streams() {
        let (cmds, r) = ffn();
        // the PE1 bank word left unset (what hung a device)
        let mut bad = cmds.clone();
        bad[0].set(205, 0);
        bad[0].seal();
        assert!(check(&bad, &r).iter().any(|e| e.contains("word 205")));
        // stale checksum
        let mut bad = cmds.clone();
        let v = bad[3].get(141);
        bad[3].set(141, v + 1);
        assert!(check(&bad, &r).iter().any(|e| e.contains("checksum")));
        // a store beyond the OUTPUT region
        let mut bad = cmds.clone();
        bad[1].set(141, (r.output / UNIT as u64) as u32);
        bad[1].seal();
        assert!(check(&bad, &r).iter().any(|e| e.contains("outside OUTPUT")));
        // a weight fetch beyond the WEIGHT region
        let mut bad = cmds.clone();
        let t = bad.iter().position(|c| c.get(130) != 0).unwrap();
        bad[t].set(132, (r.weight / UNIT as u64) as u32);
        bad[t].seal();
        assert!(check(&bad, &r).iter().any(|e| e.contains("outside WEIGHT")));
        // PE1 banks named but its block disabled
        let mut bad = cmds.clone();
        let t = bad.iter().position(|c| c.get(205) != NONE4 && c.get(168) != 0).unwrap();
        bad[t].set(168, 0);
        bad[t].seal();
        assert!(check(&bad, &r).iter().any(|e| e.contains("PE1 names banks")));
    }

    #[test]
    fn packed_streams() {
        use crate::m1a_pack::{Width, Widths, pack};
        let (cmds, r) = ffn();
        let mut c = cmds.clone();
        // the weight section of ffn() is not needed beyond its size: ones pack at 2 bits
        let weight = vec![1u8; r.weight as usize];
        let (w, rep) = pack(&mut c, &weight, &Widths::all(Width::Auto), true).unwrap();
        assert!(rep.compacted && !rep.commands.is_empty());
        let rp = Regions { weight: w.len() as u64, ..r };
        assert_eq!(check(&c, &rp), Vec::<String>::new());
        let t = rep.commands[0].0;
        // a fetch length that no longer matches the tile
        let mut bad = c.clone();
        let len = bad[t].high(131);
        bad[t].set_halves(131, len - 1, len - 1);
        bad[t].seal();
        assert!(check(&bad, &rp).iter().any(|e| e.contains("does not match")));
        // unequal halves
        let mut bad = c.clone();
        bad[t].set_halves(131, len, len + 1);
        bad[t].seal();
        assert!(check(&bad, &rp).iter().any(|e| e.contains("does not match")));
        // width fields the device does not decode: 3 and 1 bits, or beyond 8
        for field in [1u32, 3, 9, 10] {
            let mut bad = c.clone();
            let v = bad[t].get(125);
            bad[t].set(125, (v & !(0xFF << 3)) | (field << 3));
            bad[t].seal();
            assert!(check(&bad, &rp).iter().any(|e| e.contains(&format!("width field {field} "))), "field {field}");
        }
    }

    fn command(words: &[(usize, u32)]) -> Command {
        let mut c = Command::default();
        for &(i, v) in words {
            c.set(i, v);
        }
        c.seal();
        c
    }

    /// The command passes, and each edit of it (word, value) gives an issue that contains the text.
    fn accepts_and_refuses(words: &[(usize, u32)], edits: &[(usize, u32, &str)]) {
        let r = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        let c = command(words);
        assert_eq!(check(std::slice::from_ref(&c), &r), Vec::<String>::new());
        for &(word, value, issue) in edits {
            let mut bad = c.clone();
            bad.set(word, value);
            bad.seal();
            let issues = check(&[bad], &r);
            assert!(issues.iter().any(|i| i.contains(issue)), "word {word} = {value:#x}: {issues:?}");
        }
    }

    const IDLE: [(usize, u32); 2] = [(120, NONE4), (205, NONE4)];

    #[test]
    fn a_prefetch_copies_inside_sram_on_three_channels() {
        // 4 blocks of 8 units, 16 apart, packed; then one block each on the other two channels
        let words = [
            (125, 0x40),
            (126, 0x344_0008),
            (127, 16),
            (128, 0x400_0000),
            (129, 0x400_0800),
            (130, 0x5001),
            (131, 0x40_0040),
            (132, 0x400_1000),
            (133, 0x400_1800),
            (134, 0xD001_0010),
            (135, 16),
            (136, 0x400_2000),
            (137, 16),
            (138, 0x400_2800),
        ];
        accepts_and_refuses(
            &[&IDLE[..], &words].concat(),
            &[
                (128, 0x400_8FF0, "second operand copy source"),
                (129, 0x400_8FF0, "second operand copy destination"),
                (129, 0x400_0010, "source and destination overlap"),
                (129, 0x100, "second operand copy destination"),
                (127, 7, "second operand copy: invalid descriptor"),
                (126, 0x340_0008, "second operand copy: invalid descriptor"),
                (126, 0x304_0008, "second operand copy: invalid descriptor"),
                (132, 0x400_8FF0, "weight copy source"),
                (133, 0x400_8FF0, "weight copy destination"),
                (133, 0x400_1020, "source and destination overlap"),
                (133, 0x400_0800, "second operand and PE0 weight transfers land on each other"),
                (130, 0x4001, "weight copy: invalid descriptor"),
                (131, 0x40_0020, "weight copy: invalid descriptor"),
                (134, 0xD000_0010, "main copy: invalid descriptor"),
                (135, 15, "main copy: invalid descriptor"),
                (138, 0x400_8FF8, "main copy destination"),
                (138, 0x400_2008, "source and destination overlap"),
                (138, 0x400_1838, "weight and PE0 main transfers land on each other"),
                (134, 0xC001_0010, "both copies inside SRAM and loads from DRAM"),
                (128, 0x100, "both copies inside SRAM and loads from DRAM"),
                (125, 0, "control word"),
                (125, 0x30, "control word"),
                (125, 0x41, "control word"),
            ],
        );
        // A later channel can read what an earlier one wrote. The other PE cannot.
        let chain = [(126, 0x341_0008), (127, 8), (128, 0x400_0000), (129, 0x400_0800)];
        let next = [(125, 0x40), (130, 0x5001), (131, 0x8_0008), (132, 0x400_0800), (133, 0x400_1000)];
        accepts_and_refuses(&[&IDLE[..], &chain, &next].concat(), &[]);
        // DX-COM moves two blocks through one scratch block
        let main = [(134, 0xD001_0008), (135, 8), (136, 0x400_0010), (137, 8), (138, 0x400_0800)];
        accepts_and_refuses(
            &[&IDLE[..], &chain, &next, &main].concat(),
            &[
                (132, 0x400_0801, "second operand and PE0 main transfers land on each other"),
                (131, 0x7_0008, "second operand and PE0 main transfers land on each other"),
                (133, 0x400_0804, "source and destination overlap"),
            ],
        );
        let next = [(211, 0x341_0008), (212, 8), (213, 0x400_1000), (214, 0x400_1800)];
        accepts_and_refuses(
            &[&IDLE[..], &chain, &next].concat(),
            &[
                (213, 0x400_0800, "reads what the other writes"),
                (214, 0x400_0000, "reads what the other writes"),
                (214, 0x400_0807, "land on each other"),
            ],
        );
        // the longest copy of the weight channel takes linear time
        let long = [(125, 0x40), (130, 0x5FFF), (131, 0x1_0001), (132, 0x400_0000), (133, 0x400_1000)];
        accepts_and_refuses(&[&IDLE[..], &long].concat(), &[(133, 0x400_0FFE, "source and destination overlap")]);
        // An SRAM address stays an error on every command that computes.
        let mut c = command(&[&IDLE[..], &words].concat());
        c.set(0, CLS_ELEMENTWISE);
        c.set(120, 0x3F02_3F01);
        c.set(177, 0x8001_0000);
        c.seal();
        let issues = check(&[c], &Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 });
        assert!(issues.iter().any(|i| i.contains("second operand: invalid descriptor")), "{issues:?}");
        assert!(issues.iter().any(|i| i.contains("weight fetch: DRAM units 0x4001000")), "{issues:?}");
    }

    #[test]
    fn a_prefetch_joins_two_parts_of_different_sizes() {
        let words = [
            (126, 0x301_0008),
            (127, 8),
            (128, 0x100),
            (129, 0x400_0000),
            (134, 0xC001_0020),
            (135, 0x20),
            (136, 0x200),
            (137, 0x20),
            (138, 0x400_0008),
        ];
        accepts_and_refuses(
            &[&IDLE[..], &words].concat(),
            &[
                (127, 0, "invalid descriptor"),
                (127, 7, "invalid descriptor"),
                (126, 0x300_0008, "invalid descriptor"),
                (126, 0x344_0008, "invalid descriptor"),
                (126, 0x37F_0100, "invalid descriptor"),
                (126, 0x1_0008, "invalid descriptor"),
                (137, 1, "segments overlap"),
                (138, 0x400_0007, "land on each other"),
                (129, 0x400_0010, "land on each other"),
                (128, 0x3FF9, "second operand: DRAM units"),
                (126, 0x301_0010, "land on each other"),
                (136, 0x3FF0, "PE0 load: DRAM units"),
                (129, 0x400_8FF9, "second operand: SRAM"),
            ],
        );
        // class 0x101 reads INPUT
        let c = command(&[&IDLE[..], &words, &[(126, 0x101_0008)]].concat());
        let issues = check(&[c], &Regions { weight: 0, input: 0x4000, output: 1 << 20 });
        assert!(issues.iter().any(|i| i.contains("outside INPUT")), "{issues:?}");
    }

    /// Shape and banks of the FP32 ALU on both PEs, working from SRAM.
    fn alu(op: u32, mode: u32, units: u32) -> Vec<(usize, u32)> {
        let format = if mode == 0x4080_2000 { 0x8001_000A } else { 0x8001_0004 };
        let mut words = vec![(0, CLS_ELEMENTWISE), (1, mode), (13, op)];
        for pe in [0, 85] {
            words.extend([(92, format), (94, 0x40_0000), (102, 0x41_0000), (116, units), (118, 4), (125, 1)].map(|(i, v)| (i + pe, v)));
        }
        words
    }

    #[test]
    fn row_reductions_of_any_live_width_pass() {
        // 36 rows of 9 live values: a sum on PE0, a maximum on PE1
        let words = [(121, 0x400_0901), (122, 0x24_0024), (206, 0x500_0901), (207, 0x24_0024), (120, 0x3F01_3F00), (205, 0x3F03_3F02)];
        accepts_and_refuses(
            &[&alu(0, 0x4080_2000, 3)[..], &words].concat(),
            &[
                (121, 0x600_0901, "reduction"),
                (121, 0x400_0902, "reduction"),
                (121, 0x400_0001, "reduction"),
                (122, 0x23_0024, "reduction"),
                (116, 2, "reduction"),
                (113, 0x2000_0001, "reduction"),
                (120, 0x0401_3F00, "reduction"),
                (168, 1, "PE1 names banks"),
                (206, 0x500_0902, "PE1 names banks"),
                (207, 0x24_0000, "PE1 names banks"),
                (201, 4, "PE1 names banks"),
            ],
        );
    }

    #[test]
    fn a_partial_weight_group_counts_real_addresses_reuse_and_transfers() {
        // K = 3072 with 32 channels: 0x600 units in bank 1; a whole group has 0xC00 and reaches bank 2
        let base = [
            (0, CLS_LINEAR),
            (13, 0x1_0280),
            (94, 0x40_0040),
            (97, 0xC00 << 16 | 1),
            (98, 0x1_0040),
            (99, 0xC00 << 16 | 0x840),
            (120, 0x3F03_0100),
            (125, 0x1041),
            (130, 0x4001),
            (131, 0x600_0600),
            (133, 0x400_0800),
            (205, NONE4),
        ];
        let reach = |stream: &[&[(usize, u32)]]| {
            let mut groups = PartialGroups::default();
            stream.iter().filter_map(|words| groups.check(&command(&[&base[..], words].concat()))).last()
        };
        assert_eq!(reach(&[&[]]), None);
        let bank_2 = Some("PE0 partial weight group reaches bank 2, which holds an image".to_string());
        // the result or the input there, by its bank or by an offset
        assert_eq!(reach(&[&[(120, 0x3F02_0100)]]), bank_2);
        assert_eq!(reach(&[&[(120, 0x3F00_0104), (104, 0x1000)]]), bank_2);
        assert_eq!(reach(&[&[(120, 0x3F03_0100), (103, 0x1000)]]), bank_2);
        assert_eq!(reach(&[&[(120, 0x3F02_0100), (104, 0x800)]]), None);
        // a result behind the weights in bank 1, and 16 rows of 4 units, 0x80 apart, that run into the room
        let bank_1 = Some("PE0 partial weight group reaches bank 1, which holds an image".to_string());
        assert_eq!(reach(&[&[(120, 0x3F01_0100), (104, 0x600), (116, 4)]]), bank_1);
        let rows = [(120, 0x3F00_0104), (96, 0x10), (113, 0x4000_0004), (114, 0x80), (116, 0x4_0040)];
        assert_eq!(reach(&[&rows]), None);
        assert_eq!(reach(&[&[&rows[..], &[(104, 0x700)]].concat()]), bank_1);
        // the second block of an input with a gap between its blocks
        let gap = [(97, 0x80_0010), (98, 0x10_0040), (101, 0x1000_0021)];
        assert_eq!(reach(&[&[&gap[..], &[(120, 0x3F05_0100)]].concat()]), bank_2);
        assert_eq!(reach(&[&[&gap[..], &[(120, 0x3F05_0100), (101, 0x2000_0021)]].concat()]), None);
        // an input without a size still counts, an absurd one doesn't overflow, and none leaves the banks
        assert_eq!(reach(&[&[(120, 0x3F03_0102), (97, 0xC00 << 16)]]), bank_2);
        assert!(reach(&[&[(120, 0x0503_0100), (96, u32::MAX), (102, 0x41_0001)]]).is_none());
        let r = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        let outside =
            |words: &[(usize, u32)]| check(&[command(&[&base[..], words].concat())], &r).iter().any(|i| i.contains("image: SRAM"));
        assert!(!outside(&[]));
        assert!(outside(&[(104, 0x9000)]));
        assert!(outside(&[(103, 0x9000)]));
        assert!(outside(&[(120, 0x0503_0100), (96, u32::MAX), (102, 0x41_0001)]));
        // PE1 reads PE0's input from an offset of its own
        let shared = [(120, 0x3F03_0102), (97, 0x40_0010), (98, 0x10_0040), (103, 0x800), (182, 0x40_0010), (183, 0x10_0040)];
        let shared = [&shared[..], &[(184, 0xC00_0840), (205, 0x3F04_053F)]].concat();
        assert_eq!(reach(&[&[&shared[..], &[(188, 0x800)]].concat()]), None);
        assert_eq!(reach(&[&shared]), bank_2);
        // a load, a store, an operand of PE1
        let moved = Some("PE0 partial weight group reaches bank 2, which a load or store uses".to_string());
        let beside = Some("PE0 partial weight group reaches bank 1, which a load or store uses".to_string());
        assert_eq!(reach(&[&[(134, 0xC002_0010), (137, 0x800), (138, 0x400_0010)]]), beside);
        assert_eq!(reach(&[&[(134, 0xC002_0010), (137, 0x1000), (138, 0x400_0010)]]), moved);
        assert_eq!(reach(&[&[(134, 0xC002_0010), (137, 0x2000), (138, 0x400_0010)]]), None);
        assert_eq!(reach(&[&[(211, 0x301_0010), (214, 0x400_1000)]]), moved);
        assert_eq!(reach(&[&[(139, 0x4001_0004), (142, 4), (143, 0x400_1000)]]), moved);
        assert_eq!(reach(&[&[(205, 0x3F05_3F02)]]), bank_2);
        // a later command uses the weights again and doesn't name the group as partial
        let again = [(125, 1), (130, 0), (131, 0), (133, 0)];
        assert_eq!(reach(&[&[], &again]), None);
        assert_eq!(reach(&[&[], &[&again[..], &[(120, 0x3F02_0100)]].concat()]), bank_2);
        // INT8 weights with one scale for the layer; a product of two tensors has no weights to use again
        let affine = |op: u32, mode: u32| [&again[..], &[(0, CLS_LINEAR_INT8), (1, mode), (13, op), (120, 0x3F02_0100)]].concat();
        assert_eq!(reach(&[&[], &affine(0x1088, 0x2000_0800)]), bank_2);
        assert_eq!(reach(&[&[], &affine(0x188, 0x2000_0800)]), bank_2);
        assert_eq!(reach(&[&[], &affine(0x188, 0x2000_0200)]), None);
        // PE1 with the weights of PE0 and as many or more outputs
        let k = [(97, 0x600 << 16 | 1), (99, 0x600 << 16 | 0x840)];
        let second = [&k[..], &[(131, 0x300_0300), (133, 0x400_0E00)]].concat();
        let pe1 = [(182, 0x600 << 16 | 1), (183, 0x1_0040), (184, 0x600 << 16 | 0x840), (120, 0x3F02_0100), (205, 0x3F05_3F00)];
        let shared = |outputs: u32| [&k[..], &again, &pe1, &[(179, 0x40_0000 | outputs)]].concat();
        assert_eq!(reach(&[&second, &shared(0x40)]), None);
        assert_eq!(reach(&[&second, &shared(0x80)]), bank_2.clone().map(|s| s.replace("PE0", "PE1")));
        // other weights replaced them before
        let full = [(125, 0x41), (131, 0x400_0400), (133, 0x400_0800)];
        assert_eq!(reach(&[&[], &full, &[&again[..], &[(120, 0x3F02_0100)]].concat()]), None);
        // an idle PE1 fetches the group for the next command
        let idle = [(125, 1), (130, 0), (210, 0x1040), (215, 0x4001), (216, 0x20_0020), (218, 0x400_0FE0)];
        let bank_2 = bank_2.map(|s| s.replace("PE0", "PE1"));
        assert_eq!(reach(&[&idle]), None);
        assert_eq!(reach(&[&[&idle[..], &[(120, 0x3F02_0100)]].concat()]), bank_2);
    }

    #[test]
    fn a_load_can_bring_an_operand_of_the_next_command() {
        let r = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        let at = |bank: u32| SRAM_BASE as u32 + bank * BANK_UNITS;
        // 192 x 9 x 32 pixels are three blocks of 0x120 units
        let load = |bank: u32| [(134, 0xC003_0120), (135, 0x120), (136, 0x100), (137, 0x120), (138, at(bank))];
        // input in bank 0, 0xD80 units of weights in banks 1 and 2, 0x900 units of results in banks 4 and 5
        let base = [&kernel(0x1_0280, 192)[..], &[(116, 0x4_0900), (120, 0x3F04_0100)]].concat();
        let run = |stream: &[&[(usize, u32)]]| {
            let commands = stream.iter().enumerate().map(|(i, words)| {
                let prefetch = words.first() == Some(&(0, CLS_PREFETCH));
                let mut c = command(&if prefetch { [&IDLE[..], words].concat() } else { [&base[..], words].concat() });
                c.set(2, i as u32);
                c.seal();
                c
            });
            let issues = check(&commands.collect::<Vec<_>>(), &r);
            issues.into_iter().find_map(|s| s.split_once("does not name, ").map(|(_, why)| why.to_string()))
        };
        let refused = |stream: &[&[(usize, u32)]], why: &str| assert_eq!(run(stream).as_deref(), Some(why), "{stream:x?}");
        let none = "and is no operand of the other PE or the next command";
        let over = "over data that the command uses";
        let next = |banks: u32| [(120, banks)];
        // the input of the next command, or of PE1
        assert_eq!(run(&[&load(6), &next(0x3F04_0106)]), None);
        let pe1 = [(182, 192 << 16 | 9), (183, 0x20_0080), (184, 192 << 16 | 0x18C0), (205, 0x3F07_3F06)];
        assert_eq!(run(&[&[&load(6)[..], &pe1].concat()]), None);
        // PE0's input starts there too, at an offset from bank 5, and is as large or larger
        let both =
            |rows: u32| [&load(6)[..], &pe1, &[(97, 192 << 16 | rows), (103, 0x800), (120, 0x3F03_0105), (205, 0x3F08_3F06)]].concat();
        assert_eq!(run(&[&both(9)]), None);
        refused(&[&both(0x12)], none);
        // nobody reads it: no user, a result there, weights there
        refused(&[&load(6), &[]], none);
        refused(&[&load(6), &next(0x3F06_0100)], none);
        refused(&[&load(6), &next(0x3F04_0600)], none);
        // another start or another size
        refused(&[&[&load(6)[..], &[(138, at(6) + 0x40)]].concat(), &next(0x3F04_0106)], none);
        refused(&[&[&load(6)[..], &[(134, 0xC004_0120)]].concat(), &next(0x3F04_0106)], none);
        // both PEs read one matrix, PE1 less of it than PE0: the load brings what PE0 needs
        let product = [
            (13, 0x80),
            (94, 0x80_0080),
            (97, 0x40_0001),
            (98, 0x1_0080),
            (99, 0x40_0840),
            (120, 0x3F04_0601),
            (168, 1),
            (179, 0x80_0040),
            (182, 0x40_0001),
            (183, 0x1_0040),
            (184, 0x40_0840),
            (205, 0x3F08_3F07),
            (210, 1),
        ];
        let part = |units: u32| [&load(6)[..], &[(134, 0xC001_0000 | units), (135, units), (137, units)]].concat();
        assert_eq!(run(&[&part(0x80), &product]), None);
        refused(&[&part(0x40), &product], none);
        // over this command's weights, fetched here or before, its input, its result, or what it stores
        refused(&[&load(2), &next(0x3F04_0102)], over);
        let fetch = [(125, 0x41), (130, 0x4001), (131, 0xD80_0D80), (133, at(1))];
        refused(&[&[&load(2)[..], &fetch].concat(), &next(0x3F04_0102)], over);
        refused(&[&[&load(5)[..], &[(97, 192 << 16 | 0x18), (120, 0x3F07_0104), (116, 0x4_0100)]].concat(), &next(0x3F07_0105)], over);
        refused(&[&load(5), &next(0x3F07_0105)], over);
        refused(
            &[&[&load(6)[..], &[(139, 0x4001_0010), (140, 0x10), (141, 0x300), (142, 0x10), (143, at(6))]].concat(), &next(0x3F04_0106)],
            over,
        );
        // weights that an idle PE1 fetches for the next command
        let idle = [(215, 0x4001), (216, 0x40_0040), (218, at(6) + 0x100)];
        refused(&[&[&load(6)[..], &idle].concat(), &next(0x3F04_0106)], over);
        // blocks at another pitch than the next command reads them
        refused(&[&[&load(6)[..], &[(137, 0x800)]].concat(), &next(0x3F04_0806)], none);
        let gap = [(101, 0x40_0021), (120, 0x3F04_0806)];
        refused(&[&load(6), &gap], none);
        assert_eq!(run(&[&[&load(6)[..], &[(137, 0x160)]].concat(), &gap]), None);
        // over weights that are there already, while the command fetches others
        let other = [(125, 0x41), (130, 0x4001), (131, 0x120_0120), (133, at(9))];
        refused(&[&[&load(2)[..], &other].concat(), &next(0x3F04_0802)], over);
        // over the matrix of this command's product of two tensors
        let tensors = [(13, 0x80), (94, 0xC0_00C0), (97, 0x400_0001), (98, 0x1_00C0), (99, 0x400_0840)];
        refused(&[&[&load(2)[..], &tensors].concat(), &next(0x3F04_0802)], over);
        // a command without a kernel doesn't show how much it reads
        let quantizer = [(0, CLS_INPUT_CONVERT), (1, 0x4040_2000), (13, 0x60_0088), (99, 0), (120, 0x3F04_3F00)];
        let unknown = "and doesn't show how much SRAM it uses itself";
        refused(&[&[&load(1)[..], &quantizer].concat(), &next(0x3F04_0801)], unknown);
        let half = [(168, 1), (205, 0x3F08_3F05), (210, 1)];
        refused(&[&[&load(6)[..], &half].concat(), &next(0x3F04_0106)], unknown);
        // the kernel word of a quantizer says nothing
        let stray = [&quantizer[..], &[(85, 0x1000_0004), (97, 0x80_0200), (98, 0x1_0000), (99, 0x1_0840)]].concat();
        refused(&[&[&load(1)[..], &stray, &[(113, 0x2000_0000), (116, 0x400)]].concat(), &next(0x3F04_0801)], unknown);
        // PE1 uses more of PE0's weights than PE0 does
        let few = [(94, 0x80_0040), (168, 1), (182, 192 << 16 | 9), (183, 0x20_0080), (184, 192 << 16 | 0x18C0), (210, 1)];
        let shared = |outputs: u32| [&load(2)[..], &few, &[(179, 0x80_0000 | outputs), (205, 0x3F08_3F07)]].concat();
        refused(&[&shared(0x80), &next(0x3F04_0802)], over);
        assert_eq!(run(&[&shared(0x40), &next(0x3F04_0802)]), None);
        let bare = [(99, 0), (120, NONE4)];
        refused(&[&[&load(6)[..], &bare].concat(), &next(0x3F04_0106)], unknown);
        // A prefetch whose two source windows share a row still reads the early load.
        let shared_read = [(0, CLS_PREFETCH), (134, 0xD002_00CF), (135, 0x8A), (136, at(6)), (137, 0x6F47), (138, at(0))];
        refused(&[&load(6), &shared_read, &next(0x3F04_0106)], "and another transfer takes its place");
        // a prefetch or the next command itself loads there again
        let again = [&[(0, CLS_PREFETCH)][..], &load(6)].concat();
        refused(&[&load(6), &again, &next(0x3F04_0106)], "and another transfer takes its place");
        let elsewhere = [&[(0, CLS_PREFETCH)][..], &load(8)].concat();
        assert_eq!(run(&[&load(6), &elsewhere, &next(0x3F04_0106)]), None);
        refused(&[&load(6), &[&load(6)[..], &next(0x3F04_0106)].concat()], "and another transfer takes its place");
    }

    #[test]
    fn a_scale_load_that_no_tile_reads_is_refused_and_another_unusual_one_a_warning() {
        let stream = |k: usize, n: usize| {
            let p = crate::m1a::plan(crate::LinearSpec { k, n, flat_input: false }).unwrap();
            let r = Regions { weight: p.weight_bytes() as u64, input: p.input_bytes() as u64, output: p.output_arena_bytes() as u64 };
            (crate::m1a::commands(&p, 1.0, 0.0), r)
        };
        // the scales and the biases each have two memories
        let (mut cmds, r) = stream(2048, 1024);
        let i = cmds.iter().position(|c| c.get(144) != 0).unwrap();
        for (word, base) in
            [(147, SCALE_BASES[0]), (147, SCALE_BASES[1]), (149, SCALE_BASES[0] + BIAS_OFFSET), (149, SCALE_BASES[1] + BIAS_OFFSET)]
        {
            let own = cmds[i].get(word);
            for (at, warned) in [(base, 0), (base + 1, 1), (base + 192, 1), (base + 256, 1), (base - 1, 1)] {
                cmds[i].set(word, at);
                cmds[i].seal();
                // the outputs read values 0 to 1,023, so scales behind them serve nobody
                let unread = word == 147 && base == SCALE_BASES[0] && at >= base + 64;
                let found = (unverified(&cmds).len(), check(&cmds, &r).len());
                assert_eq!(found, if unread { (0, 1) } else { (warned, 0) }, "word {word} = {at:#x}");
            }
            cmds[i].set(word, own);
        }
        // the form that `Plan::check_supported` refuses: a last tile, and every tile. The first two ran on a card
        for (k, n, values) in
            [(2048, 4240, "1328 to 1407"), (1088, 4528, "3856 to 4095"), (1024, 10000, "4400 to 4671"), (64, 8192, "65536 to 69631")]
        {
            let (mut cmds, r) = stream(k, n);
            let issues = check(&cmds, &r);
            assert!(issues.len() == 1 && issues[0].contains(values), "{k}x{n}: {issues:?}");
            assert!(emission_issues(&cmds).is_empty());
            // a tile that reads from the place of the load is only unusual
            let i = cmds.iter().position(|c| c.get(0) == CLS_LINEAR && c.get(147) > SCALE_BASES[0]).unwrap();
            let at = (cmds[i].get(147) - SCALE_BASES[0]) / 2;
            cmds[i].set(192, at);
            cmds[i].seal();
            assert_eq!((check(&cmds, &r).len(), emission_issues(&cmds).len()), (0, 2), "{k}x{n}");
        }
    }

    #[test]
    fn only_some_classes_have_a_kernel() {
        let r = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        let kernel = |words: &[(usize, u32)]| check(&[command(words)], &r).iter().any(|i| i.contains("has a kernel"));
        for (cls, refused) in [(CLS_LINEAR, false), (CLS_LINEAR_INT8, false), (CLS_INPUT_CONVERT, true), (CLS_ELEMENTWISE, true)] {
            assert!(!kernel(&[(0, cls)]));
            assert_eq!(kernel(&[(0, cls), (99, 0x40_0840)]), refused);
            assert_eq!(kernel(&[(0, cls), (184, 0x40_0840)]), refused);
        }
    }

    #[test]
    fn a_quantizer_result_can_have_gaps_between_blocks_of_four_pixels() {
        let words = [(0, CLS_INPUT_CONVERT), (113, 0x2000_0004), (114, 0x800), (116, 8), (120, 0x3F02_3F00), (205, NONE4)];
        let area = result(&command(&words), 0).unwrap();
        assert_eq!((area.blocks, area.stride, area.units), (2, 0x800, 4));
    }

    #[test]
    fn weights_can_come_in_strided_segments() {
        // 16 segments of 64 units, 128 apart
        let fetch = [(125, 1), (130, 0x4010), (131, 0x40_0080), (132, 0x40), (133, 0x400_1000)];
        accepts_and_refuses(
            &[&kernel(0x1_0280, 192)[..], &fetch].concat(),
            &[
                (130, 0x5010, "unknown descriptor"),
                (130, 0x4000, "unknown descriptor"),
                (131, 0x40_003F, "unknown descriptor"),
                (132, 0x3881, "weight fetch: DRAM units"),
                (133, 0x400_8C01, "weight fetch: SRAM"),
            ],
        );
    }

    #[test]
    fn two_operands_of_a_sum_load_apart() {
        let sum = [
            (0, CLS_ELEMENTWISE),
            (1, 0x4040_2000),
            (13, 0x6080),
            (83, 1),
            (120, 0x0102_3F00),
            (126, 0x301_0004),
            (127, 4),
            (128, 0x100),
            (129, 0x400_0000),
            (134, 0xC001_0004),
            (135, 4),
            (136, 0x200),
            (137, 4),
            (138, 0x400_0800),
            (205, NONE4),
        ];
        accepts_and_refuses(
            &sum,
            &[
                (138, 0x400_0003, "words 126 and 134 land on each other"),
                (135, 3, "segments overlap"),
                (137, 3, "segments overlap"),
                (134, 0xC001_0003, "different sizes"),
            ],
        );
    }

    #[test]
    fn sram_arithmetic_takes_whole_and_broadcast_operands() {
        let both = [(85, 0x24_0000), (170, 0x24_0000), (120, 0x0201_3F00), (205, 0x0504_3F03)];
        // whole vectors on both PEs
        let whole = [&alu(0x8080, 0x4000_0000, 0x24)[..], &both].concat();
        accepts_and_refuses(
            &whole,
            &[
                (85, 0x25_0000, "PE0 block"),
                (120, 0x3F01_3F00, "PE0 block"),
                (170, 0x25_0000, "PE1 names banks"),
                (201, 0x23, "PE1 names banks"),
                (120, 0x0101_3F00, "PE0 block"),
                (205, 0x0501_3F03, "PE0 block"),
            ],
        );
        // a scalar per row of 9 live values, with the rows left apart for the store
        let spread = [(75, 0x101_0009), (113, 0x2000_0001), (114, 4), (125, 5), (198, 0x2000_0001), (199, 4), (210, 5)];
        accepts_and_refuses(
            &[&whole[..], &spread].concat(),
            &[
                (75, 0x101_0019, "PE0 block"),
                (75, 0x105_0050, "PE0 block"),
                (113, 0x2000_0002, "PE0 block"),
                (114, 1, "PE0 block"),
                (114, 0, "PE0 block"),
                (13, 0x4080, "PE0 block"),
                (125, 3, "PE0 block"),
                (199, 5, "PE1 names banks"),
                (120, 0x0101_3F00, "PE0 block"),
                (205, 0x0501_3F03, "PE0 block"),
            ],
        );
        // PE1 has one row less and names PE0's length
        let short = [(116, 0x24), (170, 0x24_0000), (201, 0x23)];
        accepts_and_refuses(&[&whole[..], &spread, &short].concat(), &[(201, 0x22, "PE1 names banks")]);
        // PE1 enabled without a shape
        let mut c = command(&whole);
        for (word, value) in [(168, 1), (170, 0), (177, 0), (179, 0), (187, 0), (201, 0), (203, 0)] {
            c.set(word, value);
        }
        c.seal();
        assert!(check(&[c], &Regions::default()).iter().any(|i| i.contains("PE1 names banks")));
        // 0x800 rows spread over four banks from bank 13, where the command names no other bank
        let wide = [
            &alu(0x8080, 0x4000_0000, 0x800)[..],
            &[(75, 0x101_0010), (85, 0x800_0000), (113, 0x2000_0001), (114, 4), (125, 5)],
            &[(120, 0x010D_3F00), (177, 0x8001_0000), (205, NONE4)],
        ]
        .concat();
        accepts_and_refuses(&wide, &[(120, 0x010F_3F00, "PE0 block"), (120, 0x0111_3F00, "PE0 block"), (120, 0x0E0D_3F00, "PE0 block")]);
    }

    #[test]
    fn a_layout_copy_can_belong_to_a_later_store() {
        let words = [
            (0, CLS_LINEAR_INT8),
            (1, 0x2040_2000),
            (13, 0x88),
            (85, 0x4_0000),
            (92, 0x8001_0004),
            (113, 0x4000_0001),
            (114, 1),
            (115, 4),
            (116, 0x1_0004),
            (120, 0x3F0E_3F00),
            (125, 5),
            (177, 0x8001_0000),
            (205, NONE4),
        ];
        accepts_and_refuses(&words, &[(125, 3, "PE0 block"), (115, 5, "PE0 block"), (85, 0, "PE0 block"), (114, 2, "PE0 block")]);
    }

    /// A command with a kernel: 128 outputs and `k` inputs over 9 x 32 input and 8 x 32 output pixels.
    fn kernel(op: u32, k: u32) -> Vec<(usize, u32)> {
        vec![
            (0, CLS_LINEAR),
            (1, 0x2000_0200),
            (13, op),
            (83, 0x4000),
            (94, 0x80_0080),
            (95, 0x8_0020),
            (96, 0x100),
            (97, k << 16 | 9),
            (98, 0x20 << 16 | 0x80),
            (99, k << 16 | 0x18C0),
            (113, 0x2000_0004),
            (120, 0x0302_0001),
            (125, 1),
            (177, 0x8001_0000),
            (205, NONE4),
        ]
    }

    #[test]
    fn a_residual_loads_the_input_and_the_output_image() {
        // 192 inputs: three blocks of 288 units, 512 apart. Residual: two blocks of 256 units
        let loads = [
            (126, 0x303_0120),
            (127, 0x200),
            (128, 0x800),
            (129, 0x400_0800),
            (134, 0xC002_0100),
            (135, 0x100),
            (136, 0x200),
            (137, 0x100),
            (138, 0x400_1800),
        ];
        accepts_and_refuses(
            &[&kernel(0x1_6280, 192)[..], &loads].concat(),
            &[
                (126, 0x302_0120, "residual loads"),
                (126, 0x303_0100, "residual loads"),
                (127, 0x11F, "invalid descriptor"),
                (134, 0xC001_0100, "residual loads"),
                (129, 0x400_0810, "residual loads"),
                (137, 0xFF, "segments overlap"),
                (138, 0x400_1000, "residual loads"),
                (134, 0xC002_0080, "residual loads"),
                (97, 256 << 16 | 9, "residual loads"),
                (94, 0x40_0040, "residual loads"),
                (127, 0, "invalid descriptor"),
                (134, 0, "residual loads"),
                (129, 0x400_5000, "residual loads"),
                (13, 0x1_0280, "neither adds nor multiplies"),
                (128, 0x3B00, "second operand: DRAM units"),
                (129, 0x400_8F00, "second operand: SRAM"),
            ],
        );
        // an idle PE1 loads for the next command, but not over what PE0 loads
        let idle = [(211, 0x301_0120), (212, 0x120), (213, 0x800), (214, 0x400_2000)];
        accepts_and_refuses(
            &[&kernel(0x1_6280, 192)[..], &loads, &idle].concat(),
            &[(214, 0x400_0800, "words 126 and 211 land on each other"), (214, 0x400_1880, "words 134 and 211 land on each other")],
        );
        // both channels bring the input image, or the main one a small part into the result's bank
        for edits in [
            [(134, 0xC003_0120), (135, 0x200), (136, 0x200), (137, 0x120), (138, 0x400_0800)],
            [(134, 0xC001_0001), (135, 1), (136, 0x200), (137, 1), (138, 0x400_1000)],
        ] {
            let mut c = command(&[&kernel(0x1_6280, 192)[..], &loads].concat());
            for (word, value) in edits {
                c.set(word, value);
            }
            c.seal();
            let r = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
            assert!(check(&[c], &r).iter().any(|i| i.contains("residual loads")));
        }
        // the residual flags are enough: word 99 can be clear
        accepts_and_refuses(
            &[&kernel(0x1_6280, 192)[..], &loads, &[(99, 0)]].concat(),
            &[(134, 0xC001_0100, "residual loads"), (126, 0x302_0120, "residual loads")],
        );
    }

    #[test]
    fn a_product_of_two_tensors_loads_both() {
        // 192 x 128 values are 384 units
        let loads = [
            (126, 0x303_0120),
            (127, 0x120),
            (128, 0x800),
            (129, 0x400_0800),
            (134, 0xC001_0180),
            (135, 0x180),
            (136, 0x200),
            (137, 0x180),
            (138, 0x400_0000),
        ];
        accepts_and_refuses(
            &[&kernel(0x80, 192)[..], &loads].concat(),
            &[
                (134, 0xC001_0100, "tensor product"),
                (126, 0x301_0120, "tensor product"),
                (94, 0x40_0040, "tensor product"),
                (13, 0x1_0280, "neither adds nor multiplies"),
            ],
        );
    }

    #[test]
    fn scales_can_come_without_biases() {
        let words = [
            (0, CLS_LINEAR),
            (1, 0x2000_0000),
            (13, 0x280),
            (83, 0x140),
            (120, 0x3F02_0001),
            (125, 1),
            (144, 0x2010_0000),
            (145, 0x1002_0000),
            (146, 0x970),
            (147, 0x800_0000),
            (177, 0x8001_0000),
            (205, NONE4),
        ];
        accepts_and_refuses(
            &words,
            &[
                (13, 0x1_0280, "outside WEIGHT"), // the layer adds biases
                (145, 0x1002_0020, "without biases"),
                (145, 0x1001_F000, "without biases"),
                (13, 0, "load is empty"),
                (145, 0x0002_0000, "without biases"),
                (145, 0x3002_0000, "without biases"),
                (144, 0x2000_0000, "without biases"),
                (144, 0xE010_0000, "without biases"),
                (148, 1, "without biases"),
                (146, 0x3FF0, "scale load: DRAM units"),
            ],
        );
    }

    #[test]
    fn a_sum_can_repeat_one_loaded_row() {
        // the 0x120 units of nine rows less one row of 0x20 units
        let words = [
            (0, CLS_ELEMENTWISE),
            (1, 0x4040_2000),
            (13, 0x6080),
            (17, 1.0f32.to_bits()),
            (21, 1.0f32.to_bits()),
            (83, 1),
            (85, 0x120_0020),
            (86, 0x20_0009),
            (87, 1),
            (88, 0x20_0000),
            (89, 0x9_0000),
            (92, 0x8001_0004),
            (94, 0x0040_0000),
            (102, 0x0041_0000),
            (113, 0x2000_0020),
            (114, 0x20),
            (115, 9),
            (116, 0x120),
            (118, 4),
            (120, 0x0201_3F00),
            (125, 1),
            (126, 0x301_0120),
            (127, 0x120),
            (128, 0x637),
            (129, 0x400_0000),
            (134, 0xC001_0020),
            (135, 0x20),
            (136, 0x1F),
            (137, 0x20),
            (138, 0x400_1000),
            (168, 1),
            (170, 0x0001_0001),
            (171, 1),
            (172, 1),
            (173, 0x0001_0000),
            (177, 0x0001_0004),
            (187, 0x0041_0000),
            (198, 0x4000_0001),
            (200, 1),
            (201, 0x120),
            (205, NONE4),
            (210, 1),
        ];
        let mut overlap = words.to_vec();
        overlap.extend([
            (126, 0x301_0900),
            (127, 0x900),
            (85, 0x0900_0100),
            (88, 0x0100_0000),
            (89, 0x0009_0000),
            (116, 0x900),
            (134, 0xC001_0100),
            (135, 0x100),
            (137, 0x100),
        ]);
        let r = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        for (name, edits) in [
            ("first operand reaches the result bank", overlap.as_slice()),
            ("broadcast load replaces the result", &[(138, 0x400_0800)]),
            ("first operand pitch exceeds the load", &[(86, 0x0040_0009)]),
            ("first operand offset exceeds the load", &[(84, 0x100)]),
            ("unknown broadcast operation", &[(13, 0xDEAD_6080)]),
        ] {
            assert!(!check(&[command(&[&words[..], edits].concat())], &r).is_empty(), "{name}");
        }
        let sizes = "different sizes";
        accepts_and_refuses(
            &words,
            &[
                (87, 0, sizes),
                (88, 0x20_0020, sizes),
                (88, 0x10_0000, sizes),
                (89, 0x8_0000, sizes),
                (116, 0x100, sizes),
                (126, 0x301_0100, sizes),
                (134, 0xC001_0010, sizes),
            ],
        );
    }

    #[test]
    fn both_pes_can_take_their_biases_from_one_load() {
        let words = [
            (0, 0x808),
            (1, 0x20000200),
            (13, 0x1728c),
            (14, 0x7f),
            (15, 0xffffff80),
            (83, 0x400),
            (92, 0x81100100),
            (93, 0x40000000),
            (94, 0x18000c0),
            (95, 0x20008),
            (96, 0x10),
            (97, 0x8400002),
            (98, 0x800c0),
            (99, 0x8400840),
            (101, 0x21),
            (102, 0x410000),
            (113, 0x20000000),
            (116, 0x30),
            (118, 0x1e00),
            (119, 0x8000001),
            (120, 0x3020400),
            (125, 0x41),
            (126, 0x3210010),
            (127, 0x20),
            (128, 0x580),
            (129, 0x4000000),
            (130, 0x4001),
            (131, 0x18c018c0),
            (132, 0x2000),
            (133, 0x4002000),
            (134, 0xc0030010),
            (135, 0x20),
            (136, 0xa0),
            (137, 0x10),
            (138, 0x4001800),
            (144, 0x200b4016),
            (145, 0x11016016),
            (146, 0xcac),
            (147, 0x8000000),
            (148, 0x1a70),
            (149, 0xc000000),
            (150, 0x200b0000),
            (151, 0x10016000),
            (152, 0x1b88),
            (153, 0x10000000),
            (168, 0x400),
            (177, 0x81100100),
            (178, 0x40000000),
            (179, 0x18000c0),
            (180, 0x20008),
            (181, 0x10),
            (182, 0x8400002),
            (183, 0x800c0),
            (184, 0x8400840),
            (186, 0x21),
            (187, 0x410000),
            (198, 0x20000000),
            (201, 0x30),
            (203, 0x1e00),
            (204, 0x8000001),
            (205, 0x9083f01),
            (210, 0x1),
            (211, 0x3210010),
            (212, 0x20),
            (213, 0x590),
            (214, 0x4000800),
            (219, 0xc0030010),
            (220, 0x20),
            (221, 0xb0),
            (222, 0x10),
            (223, 0x4004800),
        ];
        let empty = "PE1 scale and bias load is empty";
        let r = Regions { weight: 2 << 20, input: 1 << 20, output: 1 << 20 };
        let issues = |edits: &[(usize, u32)]| check(&[command(&[&words[..], edits].concat())], &r);
        let scales = |issues: &[String]| issues.iter().filter(|i| i.contains("scale") || i.contains("bias")).cloned().collect::<Vec<_>>();
        assert_eq!(issues(&[]), Vec::<String>::new());
        assert!(issues(&[(13, 0x1_7280)]).iter().any(|i| i.contains(empty)));
        assert!(issues(&[(144, 0x200B_0000)]).iter().any(|i| i.contains(empty)));
        assert!(issues(&[(151, 0x1000_A000)]).iter().any(|i| i.contains(empty)));
        assert!(issues(&[(154, 1)]).iter().any(|i| i.contains(empty)));
        for (name, edits) in [
            ("oversized PE1 scales", &[(144, 0x2001_4002), (145, 0x1100_2002), (150, 0x2080_0000), (151, 0x1010_0000)][..]),
            ("overlapping scale destinations", &[(153, SCALE_BASES[0])]),
            ("FP32 linear", &[(0, CLS_LINEAR)]),
            ("unseen operation", &[(13, 0x1_030C)]),
        ] {
            assert!(!scales(&issues(edits)).is_empty(), "{name}");
        }
    }

    #[test]
    fn a_reduction_can_load_its_rows() {
        // 36 rows of nine values: the maximum on PE0, the maximum of other rows on PE1
        let load = |at: u32, source| [(134, 0xC001_0024), (135, 0x24), (136, source), (137, 0x24), (138, at)];
        let mut words = alu(0, 0x4080_2000, 3);
        words.extend([(121, 0x500_0901), (122, 0x24_0024), (206, 0x500_0901), (207, 0x24_0024)]);
        words.extend([(120, 0x3F00_3F04), (205, 0x3F02_3F06)]);
        words.extend(load(0x400_2000, 0x60));
        words.extend(load(0x400_3000, 0x84).map(|(i, v)| (i + 85, v)));
        let r = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        for pe in [0, 85] {
            let at = 0x400_2000 + (pe != 0) as u32 * 0x1000;
            let fetch = [(125, 0x41), (130, 0x4001), (131, 0x24_0024), (132, 0), (133, at)];
            let bad = command(&[&words[..], &fetch.map(|(i, v)| (i + pe, v))].concat());
            assert!(!check(&[bad], &r).is_empty(), "weight fetch overlaps PE{}'s reduction input", pe / 85);
        }
        accepts_and_refuses(
            &words,
            &[
                (134, 0xC001_0020, "reduction"),
                (134, 0x8001_0024, "reduction"),
                (137, 0x40, "reduction"),
                (138, 0x400_2010, "reduction"),
                (138, 0x400_1800, "reduction"),
                (122, 0x23_0023, "reduction"),
                (219, 0xC001_0020, "PE1 names banks"),
                (223, 0x400_2800, "PE1 names banks"),
            ],
        );
    }

    #[test]
    fn a_copy_can_read_units_twice() {
        let words = [(134, 0xD002_00CF), (135, 0x8A), (136, 0x400_840B), (137, 0x6F47), (138, 0x400_0000)];
        accepts_and_refuses(
            &[&IDLE[..], &words].concat(),
            &[
                (134, 0xD003_00CF, "main copy: invalid descriptor"),
                (135, 0, "main copy: invalid descriptor"),
                (137, 0x8A, "main copy: invalid descriptor"),
                (138, 0x400_8400, "overlap"),
            ],
        );
    }

    #[test]
    fn store_strides_are_checked() {
        let r = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        let base = [
            (0, CLS_STORE),
            (120, NONE4),
            (125, 2),
            (139, 0x4002_0010),
            (140, 0x10),
            (141, 0),
            (142, 0x10),
            (143, 0x400_8800),
            (205, NONE4),
        ];
        assert!(check(&[command(&base)], &r).is_empty());

        let mut oob_sram = command(&base);
        oob_sram.set(142, 0x1000);
        oob_sram.seal();
        assert!(!check(&[oob_sram], &r).is_empty(), "multi-segment store with out-of-bounds SRAM stride should be rejected");

        let mut zero_segments = command(&base);
        zero_segments.set(139, 0x4000_0010);
        zero_segments.seal();
        assert!(!check(&[zero_segments], &r).is_empty(), "0-segment store should be rejected");
    }

    #[test]
    fn combined_loads_check_both_counts_and_strides() {
        use crate::ConvSpec;
        use crate::m1a::scale_load_at;
        use crate::m1a_conv::{ConvIo, conv_command, conv_plan};

        let p = conv_plan(ConvSpec { c: 64, n: 64, h: 2, w: 2, k: 1, s: 1, depthwise: false }).unwrap();
        let base = conv_command(&p, &ConvIo::single(&p), None);

        let r_small = Regions { weight: 0x100 * UNIT as u64, input: 1 << 20, output: 1 << 20 };
        let mut bad_stride = base.clone();
        scale_load_at(&mut bad_stride, (0, 0x10), 2, 4, 4, 0, 0);
        bad_stride.seal();
        assert!(check(std::slice::from_ref(&bad_stride), &r_small).is_empty());
        bad_stride.set(145, 0x22FF_F004);
        bad_stride.seal();
        assert!(!check(&[bad_stride], &r_small).is_empty(), "combined scale/bias load with out-of-bounds scale stride should be rejected");

        let r_big = Regions { weight: 1 << 20, input: 1 << 20, output: 1 << 20 };
        let mut bad_count = base;
        scale_load_at(&mut bad_count, (0, 1024), 1, 256, 256, 0, 0);
        bad_count.seal();
        assert!(check(std::slice::from_ref(&bad_count), &r_big).is_empty());
        bad_count.set(145, 0x2110_0100);
        bad_count.seal();
        assert!(
            !check(&[bad_count], &r_big).is_empty(),
            "combined scale/bias load with mismatched count nibbles exceeding SCALE_UNITS should be rejected"
        );
    }

    #[test]
    fn hang_forms_emit_unverified_warnings() {
        use crate::m1a::sram;

        // 1. Unbatched PE0-only 64x64 1x1 linear over >= 13 pixels warns; batch-4 form passes.
        let mut lin = command(&[
            (0, CLS_LINEAR),
            (1, 0x2000_0800),
            (2, 0x0003_0000),
            (13, 0x1_0280),
            (94, 0x0040_0040),
            (95, 0x0001_0080),
            (96, 128),
            (99, 0x0040_0840),
            (120, 0x3F02_0001),
            (125, 0x41),
            (205, NONE4),
        ]);
        let w = unverified(std::slice::from_ref(&lin));
        assert!(w.iter().any(|s| s.contains("unbatched PE0-only 64x64")), "{w:?}");
        lin.set(1, 0x2040_2800);
        lin.seal();
        assert!(unverified(&[lin]).is_empty());

        // 2. Multi-step PE0-only 1xW temporal MAC attaching a store while reloading an operand
        //    bank, or reloading weights and scales without w125 bit 2 (0x4) on the preceding step.
        //    Single-pixel and 2-pixel linear tile streams that keep their input resident do not warn.
        let step0 = command(&[
            (0, CLS_LINEAR_INT8),
            (1, 0x2000_0800),
            (2, 0x0003_0000),
            (13, 0x1_0288),
            (95, 0x0001_0040),
            (99, 0x0080_18C0),
            (120, 0x3F07_0005),
            (125, 0x41),
            (130, 0x4001),
            (134, 0xC001_0040),
            (138, sram(5)),
            (205, NONE4),
        ]);
        let step1_attached = command(&[
            (0, CLS_LINEAR_INT8),
            (1, 0x2000_0800),
            (2, 0x0003_0001),
            (13, 0x1_0288),
            (95, 0x0001_0040),
            (99, 0x0080_18C0),
            (120, 0x3F08_0005),
            (125, 0x01),
            (134, 0xC001_0040),
            (138, sram(5)),
            (139, 0x4001_0040),
            (143, sram(7)),
            (205, NONE4),
        ]);
        let w = unverified(&[step0.clone(), step1_attached]);
        assert!(w.iter().any(|s| s.contains("attaches a store while reloading")), "{w:?}");

        let mid_store =
            command(&[(0, CLS_STORE_INPUT), (2, 0x0003_0001), (120, NONE4), (125, 0), (139, 0x4001_0040), (143, sram(7)), (205, NONE4)]);
        let tile2 = command(&[
            (0, CLS_LINEAR_INT8),
            (1, 0x2000_0800),
            (2, 0x0003_0002),
            (13, 0x1_0288),
            (95, 0x0001_0040),
            (99, 0x0080_18C0),
            (120, 0x3F08_0005),
            (125, 0x41),
            (130, 0x4001),
            (134, 0xC001_0040),
            (138, sram(5)),
            (144, 0x2002_4004),
            (145, 0x1100_4004),
            (147, SCALE_BASES[0]),
            (149, SCALE_BASES[0] + BIAS_OFFSET),
            (205, NONE4),
        ]);
        let w = unverified(&[step0.clone(), mid_store.clone(), tile2.clone()]);
        assert!(w.iter().any(|s| s.contains("without word 125 bit 2")), "{w:?}");
        let mut step0_fixed = step0;
        step0_fixed.set(125, 0x45);
        step0_fixed.seal();
        assert!(unverified(&[step0_fixed, mid_store, tile2]).is_empty());

        for px in [1u32, 2] {
            let lin_t0 = command(&[
                (0, CLS_LINEAR),
                (1, 0x2000_0800),
                (2, 0x0002_0000),
                (13, 0x1_0280),
                (95, 0x0001_0000 | px),
                (99, 0x4040_0840),
                (120, 0x3F01_0200),
                (125, 0x41),
                (130, 0x4001),
                (134, 0xC001_0202),
                (138, sram(0)),
                (144, 0x2004_4008),
                (145, 0x1100_8008),
                (147, SCALE_BASES[0]),
                (149, SCALE_BASES[0] + BIAS_OFFSET),
                (205, NONE4),
            ]);
            let lin_mid =
                command(&[(0, CLS_STORE), (2, 0x0002_0001), (120, NONE4), (125, 0), (139, 0x4001_0008), (143, sram(1)), (205, NONE4)]);
            let lin_t1 = command(&[
                (0, CLS_LINEAR),
                (1, 0x2000_0800),
                (2, 0x0002_0002),
                (13, 0x1_0280),
                (95, 0x0001_0000 | px),
                (99, 0x4040_0840),
                (120, 0x3F01_0200),
                (125, 0x41),
                (130, 0x4001),
                (205, NONE4),
            ]);
            assert!(unverified(&[lin_t0, lin_mid, lin_t1]).is_empty(), "px={px}");
        }

        // 3. Dual-PE SRAM ALU without sync bit followed by an intra-bank SRAM copy warns;
        //    inter-bank copy or single-PE ALU does not.
        let z16 = command(&[
            (0, CLS_ELEMENTWISE),
            (1, 0x4000_0000),
            (2, 0x0004_0000),
            (13, 0x80),
            (120, 0x3F06_3F05),
            (125, 1),
            (205, 0x3F10_3F0F),
            (210, 1),
        ]);
        let intra = command(&[
            (0, CLS_PREFETCH),
            (2, 0x0004_0001),
            (120, NONE4),
            (134, 0xD001_0010),
            (135, 16),
            (136, sram(6)),
            (137, 16),
            (138, sram(6) + 16),
            (205, NONE4),
        ]);
        let w = unverified(&[z16.clone(), intra.clone()]);
        assert!(w.iter().any(|s| s.contains("intra-bank SRAM copy in bank 6")), "{w:?}");

        let inter = command(&[
            (0, CLS_PREFETCH),
            (2, 0x0004_0001),
            (120, NONE4),
            (134, 0xD001_0010),
            (135, 16),
            (136, sram(6)),
            (137, 16),
            (138, sram(9)),
            (205, NONE4),
        ]);
        assert!(unverified(&[z16.clone(), inter]).is_empty());

        let mut z16_1pe = z16;
        z16_1pe.set(205, NONE4);
        z16_1pe.set(210, 0);
        z16_1pe.seal();
        assert!(unverified(&[z16_1pe, intra]).is_empty());
    }
}
