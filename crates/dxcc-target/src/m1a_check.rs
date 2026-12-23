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
//! - every SRAM address a descriptor uses lies inside the 18 banks, and loads land in a bank the
//!   command names for that PE;
//! - every DRAM range (input and operand loads, stores, weight fetches, scale and bias loads) lies
//!   inside its memory region;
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
    BANK_UNITS, CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, LANES, NONE4, SCALE_BASES, SRAM_BANKS, UNIT,
};
use crate::m1a_pack::{width, width_field};
use dxcc_command::Command;

/// Classes of the linear command with an INT8 output (also data movement) and of the convolution
/// over a 3-channel image, in our references.
const CLS_LINEAR_INT8: u32 = 0x808;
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
        || w(113) != 0
        || w(126) != 0
        || w(134) != 0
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
    if c.get(1) == 0x4080_2000 {
        // The row length in units has 8 bits, so a row has at most 255 x 16 values.
        let width = w(121) & 0xff;
        let rows = w(122) & 0xffff;
        return c.get(13) == 0
            && w(92) == 0x8001_000a
            && u == 1
            && rhs == 0x3f
            && matches!(w(125), 1 | 0x41)
            && width > 0
            && (1..=16).contains(&rows)
            && w(121) == (4 << 24) | (width << 12) | width
            && width * rows <= BANK_UNITS
            && w(122) >> 16 == width * rows;
    }
    if c.get(1) != 0x4000_0000 || w(92) != 0x8001_0004 || w(125) != 1 || w(85) != u << 16 {
        return false;
    }
    // A broadcast repeats a scalar per row. A vector operand repeats
    // a row of w88.hi units w89.hi times. Scalar Newton steps use neither.
    let broadcast = c.low(75) / 16;
    let rhs_shape = match (c.get(75), w(87)) {
        (0, 0) => w(88) == 0 && w(89) == 0,
        (0, 1) => w(88) & 0xffff == 0 && w(89) & 0xffff == 0 && (w(88) >> 16) * (w(89) >> 16) == u,
        // Like the length in word 121, this one has 8 bits.
        (_, 0) => {
            (1..=0xff).contains(&broadcast) && u.is_multiple_of(broadcast) && c.get(75) == (1 << 24) | (broadcast << 16) | (broadcast * 16)
        }
        _ => false,
    };
    if !rhs_shape {
        return false;
    }
    match c.get(13) {
        0x80 | 0xa0 | 0x1080 => rhs == 0x3f,
        0x4080 | 0x5080 | 0x8080 | 0xc080 => rhs != 0x3f && (u == 1 || broadcast != 0 || w(87) == 1),
        _ => false,
    }
}

/// Layout copies in the FFN and QKV probes use a loop descriptor in
/// place of the usual input block. A disabled ordinary load is invalid.
fn layout_copy(c: &Command) -> bool {
    if c.get(125) != 1 || c.get(92) != 0x8001_0004 || c.low(85) != 0 || c.high(85) == 0 || c.get(126) != 0 {
        return false;
    }
    match (c.get(0), c.get(1), c.get(13)) {
        (CLS_LINEAR_INT8, 0x2040_2000, 0x88) => {
            c.get(134) == 0
                && c.get(113) == 0x4000_0001
                && c.get(114) == 1
                && c.get(115) == c.high(85)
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

    fn bank_of(addr: u32) -> u64 {
        (u64::from(addr).saturating_sub(SRAM_BASE)) / u64::from(BANK_UNITS)
    }
}

/// Every rule above that `cmds` breaks, one line per problem (empty when the stream passes).
pub fn check(cmds: &[Command], r: &Regions) -> Vec<String> {
    let mut k = Checker { r, issues: Vec::new(), i: 0 };
    if cmds.is_empty() {
        k.issues.push("empty command stream".into());
    }
    // (layer, scale units, first scale unit) of the layer whose scales were loaded last
    let mut scales: Option<(u32, u64, u64)> = None;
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
            // a resident dual-PE SRAM ALU op also leaves word 168 clear
            if b1 != NONE4 && (c.get(210) == 0 || (c.get(168) == 0 && c.get(162) == 0 && !(resident && sram_alu(c, 85)))) {
                k.fail("PE1 names banks but its block (words 168, 210) is disabled".into());
            }
            if (resident || matches!(cls, CLS_LINEAR | CLS_LINEAR_INT8 | CLS_FIRST_CONV)) && b1 == NONE4 && c.get(177) != 0x8001_0000 {
                k.fail("command with an idle PE1 lacks the idle marker (word 177)".into());
            }
        } else if b0 != NONE4 || b1 != NONE4 {
            k.fail("stores and prefetches name no SRAM banks (words 120, 205 = 0x3F3F3F3F)".into());
        }
        // loads: PE0 at 134, PE1 at 219 (INPUT region for the graph input, else OUTPUT); a load of
        // several segments (blocked INT8 inputs) reads `count` segments `stride` units apart
        for (base, banks, pe) in [(134, b0, 0), (219, b1, 1)] {
            let h = c.high(base);
            if h == 0 {
                continue;
            }
            if h >> 8 == 0xD0 {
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
            if count == 0 || len == 0 || stride == 0 || sram_stride == 0 {
                k.fail(format!("PE{pe} load has an empty descriptor"));
            }
            // The stride need not equal the segment length. Check the
            // end of the last segment, even for a nonzero INPUT offset.
            let extent = |step| count.saturating_sub(1) * step + len;
            let region = if h & 0x8000 != 0 { Region::Output } else { Region::Input };
            k.dram(&format!("PE{pe} load"), region, c.get(base + 2), extent(stride).max(stride));
            k.sram(&format!("PE{pe} load"), c.get(base + 4), extent(sram_stride).max(sram_stride));
            let bank = Checker::bank_of(c.get(base + 4));
            if compute && !named(banks).any(|b| b == bank) && !named(b0).any(|b| b == bank) {
                k.fail(format!("PE{pe} load lands in bank {bank}, which the command does not name"));
            }
        }
        // second operand of an elementwise command, quantizer, or fused linear; a convolution with
        // a fused addition reads its own input (with the rows around it) through this descriptor
        // (word 99 holds its kernel; passes after the first fetch no weights)
        let conv_add = cls != CLS_LINEAR && (c.get(130) != 0 || c.get(99) != 0);
        for (base, pe) in [(126, 0), (211, 1)] {
            if c.high(base) == 0 {
                continue;
            }
            let units = if conv_add { u64::from(c.low(base)) } else { u64::from(c.get(base + 1)) };
            k.dram(&format!("PE{pe} second operand"), Region::Output, c.get(base + 2), units);
            k.sram(&format!("PE{pe} second operand"), c.get(base + 3), units);
            if pe == 0 && cls == CLS_LINEAR && c.get(13) == 0x1_6280 {
                // In a linear plus residual, operand 2 holds the full
                // INT8 K vector. The other load is only this PE's N tile.
                let width = c.high(97).div_ceil(64);
                let n = c.low(94).div_ceil(64);
                if c.low(126) != width || c.get(127) != width || c.low(134) != n || c.get(135) != n {
                    k.fail("linear residual loads do not match K and N".into());
                }
            } else if pe == 0 && !conv_add && units != u64::from(c.get(135)) {
                k.fail(format!("operands of different sizes ({units:#x} and {:#x} units)", c.get(135)));
            }
        }
        // stores: (0x4000 | segments) << 16 | segment units, then stride, DRAM, units, SRAM
        for (base, pe) in [(139, 0), (224, 1)] {
            let h = c.high(base);
            if h == 0 {
                continue;
            }
            let (count, seg) = (u64::from(h & 0x3FFF), u64::from(c.low(base)));
            let extent = if count > 1 { (count - 1) * u64::from(c.get(base + 1)) + seg } else { seg };
            k.dram(&format!("PE{pe} store"), Region::Output, c.get(base + 2), extent);
            k.sram(&format!("PE{pe} store"), c.get(base + 4), count * seg);
        }
        // weight fetches: length in the high half of the second word; the width in the PE's
        // control word, with the tile shape (outputs, input rows) at 94 / 99 (PE1 85 words on)
        for (base, pe) in [(130, 0), (215, 1)] {
            if c.get(base) == 0 {
                continue;
            }
            let len = u64::from(c.high(base + 1));
            k.dram(&format!("PE{pe} weight fetch"), Region::Weight, c.get(base + 2), len);
            k.sram(&format!("PE{pe} weight fetch"), c.get(base + 3), len);
            let off = 85 * pe;
            // a partial group (its channels / 16 in the control word) counts as 64 channels; the fetch
            // may hold whole groups in front of it
            let kernel = |shift: u32| u64::from(c.get(99 + off) >> shift & 31).max(1);
            let group = u64::from(c.high(99 + off)) * kernel(6) * kernel(11);
            if c.get(125 + off) >> 11 & 7 != 0 && len > 0 && group > 0 {
                let from = c.get(base + 3);
                let last = |units: u64| Checker::bank_of(from + units as u32 - 1);
                let extra = last(len) + 1..=last(len.next_multiple_of(group));
                let (p0, p1) = (bank_bytes(b0), bank_bytes(b1));
                // every bank byte but the weights'
                let images = [p0[0], p0[2], p0[3], p1[0], p1[2], p1[3]];
                if let Some(b) = images.into_iter().map(u64::from).find(|b| *b != 0x3F && extra.contains(b)) {
                    k.fail(format!("PE{pe} partial weight group reaches bank {b}, which holds an image"));
                }
            }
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
        // scale and bias loads (PE0 at 144..150, PE1 at 150..156): segments of `seg` 64-byte units, `stride` apart
        for (pe, base) in [144usize, 150].into_iter().enumerate() {
            if c.get(base) != 0 {
                let seg = u64::from(c.low(base) & 0x3FFF);
                let count = u64::from(c.get(base + 1) >> 24) / 0x11;
                let stride = u64::from(c.get(base + 1) & 0xFFF);
                let extent = count.saturating_sub(1) * stride + seg;
                k.dram(if pe == 0 { "scale load" } else { "PE1 scale load" }, Region::Weight, c.get(base + 2), extent);
                k.dram(if pe == 0 { "bias load" } else { "PE1 bias load" }, Region::Weight, c.get(base + 4), extent);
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
}
