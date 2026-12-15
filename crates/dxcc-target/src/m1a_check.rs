// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (Xylolabs Inc.)
//! Static checks of an M1A command stream before it runs on a device. A malformed command can
//! leave the NPU waiting forever (one with an unset PE1 bank word did), so every graph we build
//! by hand passes these first. The rules hold for every reference compile we have
//! (tools/oracle); a stream that breaks one is refused.
//!
//! - word 237 is the XOR of words 0..237, words 238 and 239 are zero;
//! - words 120 and 205 (the SRAM banks of PE0 and PE1) are set, each byte a bank below 18 or 0x3F;
//!   compute commands name an input and an output bank for PE0; stores and prefetches name none;
//! - a command with operation flags (word 13) enables its PE0 block (word 83), PE1's block
//!   (words 168, 210) is enabled when PE1's bank word names banks, and a linear tile whose PE1
//!   names no banks carries the idle-PE marker;
//! - every SRAM address a descriptor uses lies inside the 18 banks, and loads land in a bank the
//!   command names for that PE;
//! - every DRAM range (input and operand loads, stores, weight fetches, scale and bias loads) lies
//!   inside its memory region.

use crate::m1a::{BANK_UNITS, CLS_ELEMENTWISE, CLS_INPUT_CONVERT, CLS_LINEAR, CLS_STORE, CLS_STORE_INPUT, NONE4, SRAM_BANKS, UNIT};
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
            if c.get(13) != 0 && c.get(83) == 0 {
                k.fail("PE0 block (word 83) disabled on a command with operation flags (word 13)".into());
            }
            if b1 != NONE4 && (c.get(168) == 0 || c.get(210) == 0) {
                k.fail("PE1 names banks but its block (words 168, 210) is disabled".into());
            }
            if matches!(cls, CLS_LINEAR | CLS_LINEAR_INT8 | CLS_FIRST_CONV) && b1 == NONE4 && c.get(177) != 0x8001_0000 {
                k.fail("linear command with an idle PE1 lacks the idle marker (word 177)".into());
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
            let count = u64::from(h & 0x3FFF);
            let (extent, sram_units) = if count > 1 {
                let seg = u64::from(c.low(base));
                ((count - 1) * u64::from(c.get(base + 1)) + seg, count * seg)
            } else {
                (u64::from(c.get(base + 1)), u64::from(c.get(base + 1)))
            };
            let region = if h & 0x8000 != 0 { Region::Output } else { Region::Input };
            k.dram(&format!("PE{pe} load"), region, c.get(base + 2), extent);
            k.sram(&format!("PE{pe} load"), c.get(base + 4), sram_units);
            let bank = Checker::bank_of(c.get(base + 4));
            if compute && !named(banks).any(|b| b == bank) && !named(b0).any(|b| b == bank) {
                k.fail(format!("PE{pe} load lands in bank {bank}, which the command does not name"));
            }
        }
        // second operand of an elementwise command or quantizer
        if c.high(126) != 0 {
            let units = u64::from(c.get(127));
            k.dram("second operand", Region::Output, c.get(128), units);
            k.sram("second operand", c.get(129), units);
            if units != u64::from(c.get(135)) {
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
        // weight fetches: length in the high half of the second word
        for (base, pe) in [(130, 0), (215, 1)] {
            if c.get(base) == 0 {
                continue;
            }
            let len = u64::from(c.high(base + 1));
            k.dram(&format!("PE{pe} weight fetch"), Region::Weight, c.get(base + 2), len);
            k.sram(&format!("PE{pe} weight fetch"), c.get(base + 3), len);
        }
        // scale and bias loads: segments of `seg` 64-byte units, `stride` apart
        if c.get(144) != 0 {
            let seg = u64::from(c.low(144) & 0x3FFF);
            let count = u64::from(c.get(145) >> 24) / 0x11;
            let stride = u64::from(c.get(145) & 0xFFF);
            let extent = count.saturating_sub(1) * stride + seg;
            k.dram("scale load", Region::Weight, c.get(146), extent);
            k.dram("bias load", Region::Weight, c.get(148), extent);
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
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: false,
            down_split: 1,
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
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: false,
            down_split: 1,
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
            q13: &q13,
            s13: &vec![0.01; 2 * f],
            q2: &q2,
            s2: &vec![0.01; d],
            b13: None,
            b2: None,
            silu: &silu,
            device_split: true,
            down_split: 1,
        };
        let g = two_plane_ffn(&m).unwrap();
        let size = |n: &str| g.memory.iter().find(|m| m.name == n).unwrap().size as u64;
        let r = Regions { weight: size("WEIGHT"), input: size("INPUT"), output: size("OUTPUT") };
        assert_eq!(g.input.size, 4 * d);
        assert_eq!(check(&dxcc_command::decode(&g.rmap).unwrap(), &r), Vec::<String>::new());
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
}
