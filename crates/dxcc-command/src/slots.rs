// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Several copies ("slots") of one block in one command stream. Every slot reads the same INPUT,
//! its own section of a table under one WEIGHT base, and its own part of OUTPUT.
//!
//! The block's OUTPUT region holds its output tensor first (`output_units` 64-byte units from 0)
//! and scratch after it. Slot `s` writes its output at unit `s * output_units`, so the outputs of
//! all slots form one tensor, and keeps its scratch at `slots * output_units + s * scratch`.
//! Slot `s` reads table section `experts[s]`: its WEIGHT sources move by `experts[s] * stride`.
//! A slot runs another section once [`patch_slot`] moves the sources of its few weight-reading
//! commands; nothing else in the stream depends on the section.

use std::collections::BTreeSet;

use crate::{Command, Error, WEIGHT_SOURCES, relocate_weight_sources};

/// The DRAM side of one OUTPUT-region transfer: the word holding its first 64-byte unit and the
/// number of units it spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutputTransfer {
    pub word: usize,
    pub units: u64,
}

/// Every OUTPUT-region transfer of a command, read as the simulator and the static checks read
/// them: loads at 134 / 219 whose descriptor has bit 15 set (an SRAM copy, `0xD0xx`, has no DRAM
/// side; without bit 15 the load reads INPUT), second-operand loads at 126 / 211 and stores at
/// 139 / 224. Each descriptor's high half holds the segment count, its low half the segment
/// length, the next word the stride and the word after that the DRAM unit.
pub fn output_transfers(c: &Command) -> Vec<OutputTransfer> {
    let span = |count: u64, base: usize| {
        let len = u64::from(c.low(base));
        if count > 1 { (count - 1) * u64::from(c.get(base + 1)) + len } else { len }
    };
    let mut out = Vec::new();
    for base in [134, 219] {
        let h = c.high(base);
        if h != 0 && h >> 8 != 0xD0 && h & 0x8000 != 0 {
            out.push(OutputTransfer { word: base + 2, units: span(u64::from(h & 0x3FFF), base) });
        }
    }
    for base in [126, 211] {
        let h = c.high(base);
        if h != 0 {
            out.push(OutputTransfer { word: base + 2, units: span(u64::from(h & 0xFF), base) });
        }
    }
    for base in [139, 224] {
        let h = c.high(base);
        if h != 0 {
            out.push(OutputTransfer { word: base + 2, units: span(u64::from(h & 0x3FFF), base) });
        }
    }
    out
}

/// Where the slots of a block live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotLayout {
    pub slots: usize,
    /// The block's output tensor at the start of its OUTPUT region, in 64-byte units.
    pub output_units: u64,
    /// The block's whole OUTPUT region, in 64-byte units.
    pub region_units: u64,
    /// Distance between table sections, in 64-byte units.
    pub stride_units: u64,
}

impl SlotLayout {
    /// OUTPUT units of the slot stream.
    pub fn total_units(&self) -> u64 {
        self.slots as u64 * self.region_units
    }

    /// Where slot `slot` keeps the block's OUTPUT range `[first, first + units)`.
    pub fn place(&self, slot: usize, first: u64, units: u64) -> Option<u64> {
        let (out, slots, slot) = (self.output_units, self.slots as u64, slot as u64);
        if first + units <= out {
            Some(first + slot * out)
        } else if first >= out && first + units <= self.region_units {
            Some(slots * out + slot * (self.region_units - out) + (first - out))
        } else {
            None
        }
    }
}

fn layout_error(what: impl Into<String>) -> Error {
    Error::Layout(what.into())
}

/// The table section every WEIGHT source of `block` reads, given sections `stride_units` apart.
/// Fails when the block reads no WEIGHT or reads several sections.
pub fn slot_expert(block: &[Command], stride_units: u64) -> Result<usize, Error> {
    if stride_units == 0 {
        return Err(layout_error("zero table stride"));
    }
    let mut found = None;
    for c in block {
        for (descriptor, sources) in WEIGHT_SOURCES {
            if c.get(descriptor) == 0 {
                continue;
            }
            for &w in sources {
                let e = u64::from(c.get(w)) / stride_units;
                if found.is_some_and(|f| f != e) {
                    return Err(layout_error(format!("word {w} reads table section {e}, other words read {}", found.unwrap())));
                }
                found = Some(e);
            }
        }
    }
    found.map(|e| e as usize).ok_or_else(|| layout_error("the block reads no WEIGHT"))
}

/// `layout.slots` copies of `block` in one stream; slot `s` reads table section `experts[s]`.
/// `block` must read section 0 (its own WEIGHT region). Command numbers (word 2, low half) run on
/// through the stream and each slot's layer ids (word 2, high half) follow the previous slot's.
pub fn build_slots(block: &[Command], layout: &SlotLayout, experts: &[usize]) -> Result<Vec<Command>, Error> {
    let n = block.len();
    if n == 0 || layout.slots == 0 || experts.len() != layout.slots {
        return Err(layout_error(format!("{} expert ids for {} slots of {n} commands", experts.len(), layout.slots)));
    }
    if layout.output_units == 0 || layout.output_units > layout.region_units {
        return Err(layout_error("the output tensor must lie at the start of the OUTPUT region"));
    }
    if slot_expert(block, layout.stride_units)? != 0 {
        return Err(layout_error("the block must read table section 0"));
    }
    let layers = block.iter().map(|c| c.high(2)).max().unwrap() + 1;
    if layout.slots * n > 0x1_0000 || layout.slots as u64 * u64::from(layers) > 0x1_0000 {
        return Err(layout_error(format!("{} slots of {n} commands and {layers} layers overflow word 2", layout.slots)));
    }
    let mut out = Vec::with_capacity(layout.slots * n);
    for (s, &expert) in experts.iter().enumerate() {
        let start = out.len();
        for (i, c) in block.iter().enumerate() {
            let mut c = c.clone();
            c.set_halves(2, c.high(2) + s as u32 * layers, (s * n + i) as u32);
            for t in output_transfers(&c) {
                let at = layout.place(s, u64::from(c.get(t.word)), t.units).ok_or_else(|| Error::Range {
                    word: t.word,
                    what: format!("command {i}: OUTPUT unit {} + {} lies across the output tensor's end", c.get(t.word), t.units),
                })?;
                let at = u32::try_from(at).map_err(|_| Error::Range { word: t.word, what: format!("OUTPUT unit {at}") })?;
                c.set(t.word, at);
            }
            c.seal();
            out.push(c);
        }
        let delta = (expert as u64).checked_mul(layout.stride_units).and_then(|d| i64::try_from(d).ok());
        let delta = delta.ok_or_else(|| layout_error(format!("table section {expert} overflows")))?;
        relocate_weight_sources(&mut out[start..], delta)?;
    }
    Ok(out)
}

/// The commands of slot `slot` that a section change rewrites, and the source words in them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlotPatch {
    pub records: Vec<usize>,
    pub words: usize,
}

/// Point slot `slot` (commands `slot * per_slot ..`) of a slot stream at table section `expert`,
/// sections `stride_units` 64-byte units apart: move its WEIGHT sources and reseal the commands
/// holding them. The records and word count are the same for every section.
pub fn patch_slot(commands: &mut [Command], per_slot: usize, slot: usize, expert: usize, stride_units: u64) -> Result<SlotPatch, Error> {
    let range = slot.checked_mul(per_slot).map(|a| a..a + per_slot).filter(|r| per_slot > 0 && r.end <= commands.len());
    let range = range.ok_or_else(|| layout_error(format!("slot {slot} of {per_slot} commands is outside {}", commands.len())))?;
    let current = slot_expert(&commands[range.clone()], stride_units)?;
    let delta = (expert as i128 - current as i128) * i128::from(stride_units);
    let delta = i64::try_from(delta).map_err(|_| layout_error(format!("table section {expert} overflows")))?;
    let mut patch = SlotPatch { records: Vec::new(), words: 0 };
    for i in range {
        let words = relocate_weight_sources(std::slice::from_mut(&mut commands[i]), delta)?;
        let live = WEIGHT_SOURCES.iter().filter(|(d, _)| commands[i].get(*d) != 0).map(|(_, s)| s.len()).sum::<usize>();
        debug_assert_eq!(words, live);
        if live > 0 {
            patch.records.push(i);
            patch.words += live;
        }
    }
    Ok(patch)
}

/// Words in which any slot's commands differ from the block's commands at the same position.
pub fn differing_words(block: &[Command], slots: &[Command]) -> BTreeSet<usize> {
    let mut words = BTreeSet::new();
    if block.is_empty() {
        return words;
    }
    for (i, c) in slots.iter().enumerate() {
        let b = &block[i % block.len()];
        words.extend((0..crate::WORDS).filter(|&w| b.get(w) != c.get(w)));
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A store of 2 units to OUTPUT unit `dst`, a load of 2 units from OUTPUT unit `src`, and a
    /// weight fetch with scales from `w`.
    fn command(index: u32, dst: u32, src: u32, w: u32) -> Command {
        let mut c = Command::default();
        c.set(0, 0x2008);
        c.set_halves(2, index, index);
        c.set_halves(134, 0xC001, 2);
        c.set(135, 2);
        c.set(136, src);
        c.set_halves(139, 0x4001, 2);
        c.set(140, 2);
        c.set(141, dst);
        c.set(130, 0x4001);
        c.set(132, w);
        c.set(144, 0x2001_4002);
        c.set(146, w + 1);
        c.set(148, w + 2);
        c.seal();
        c
    }

    #[test]
    fn slots_get_their_own_outputs_scratch_and_sections() {
        // output tensor at units 0..4, scratch 4..10
        let block = vec![command(0, 4, 0, 1), command(1, 0, 6, 3), command(2, 2, 8, 5)];
        let layout = SlotLayout { slots: 3, output_units: 4, region_units: 10, stride_units: 100 };
        let slots = build_slots(&block, &layout, &[7, 0, 2]).unwrap();
        assert_eq!(slots.len(), 9);
        assert!(slots.iter().all(Command::checksum_ok));
        for (s, base) in [(0, 700), (1, 0), (2, 200)] {
            let c = &slots[3 * s..3 * s + 3];
            assert_eq!(c.iter().map(|c| c.low(2) as usize).collect::<Vec<_>>(), [3 * s, 3 * s + 1, 3 * s + 2]);
            assert_eq!(c[1].high(2) as usize, 3 * s + 1);
            // outputs at 4 s, scratch at 12 + 6 s
            let scratch = 12 + 6 * s as u32;
            assert_eq!([c[0].get(141), c[1].get(141), c[2].get(141)], [scratch, 4 * s as u32, 4 * s as u32 + 2]);
            assert_eq!([c[0].get(136), c[1].get(136), c[2].get(136)], [4 * s as u32, scratch + 2, scratch + 4]);
            assert_eq!([c[0].get(132), c[1].get(146), c[2].get(148)], [base + 1, base + 4, base + 7]);
            assert_eq!(slot_expert(c, 100).unwrap(), base as usize / 100);
        }
        let words = differing_words(&block, &slots);
        assert_eq!(words.into_iter().collect::<Vec<_>>(), [2, 132, 136, 141, 146, 148, 237]);

        let mut patched = slots.clone();
        let p = patch_slot(&mut patched, 3, 1, 5, 100).unwrap();
        assert_eq!(p, SlotPatch { records: vec![3, 4, 5], words: 9 });
        assert_eq!(patched[..3], slots[..3]);
        assert_eq!(patched[6..], slots[6..]);
        assert_eq!(slot_expert(&patched[3..6], 100).unwrap(), 5);
        assert_eq!(patched, build_slots(&block, &layout, &[7, 5, 2]).unwrap());
        patch_slot(&mut patched, 3, 1, 0, 100).unwrap();
        assert_eq!(patched, slots);
        assert!(patch_slot(&mut patched, 3, 3, 0, 100).is_err());
    }

    #[test]
    fn bad_layouts_are_refused() {
        let block = vec![command(0, 4, 0, 1)];
        let layout = SlotLayout { slots: 2, output_units: 4, region_units: 10, stride_units: 100 };
        assert!(build_slots(&block, &layout, &[0]).is_err());
        // a store across the output tensor's end
        assert!(build_slots(&[command(0, 3, 0, 1)], &layout, &[0, 1]).is_err());
        // a block that reads past its own section
        assert!(build_slots(&[command(0, 4, 0, 150)], &layout, &[0, 1]).is_err());
        let mut two = vec![command(0, 4, 0, 1), command(1, 4, 0, 1)];
        two[1].set(132, 120);
        two[1].seal();
        assert!(slot_expert(&two, 100).is_err());
        assert!(slot_expert(&[Command::default()], 100).is_err());
    }

    #[test]
    fn transfers_follow_the_descriptors() {
        let mut c = Command::default();
        c.set_halves(134, 0xC001, 4); // OUTPUT load
        c.set_halves(219, 0xC003, 2); // three OUTPUT segments, stride 5
        c.set(220, 5);
        c.set_halves(126, 0x301, 3); // second operand
        c.set_halves(224, 0x4001, 1); // PE1 store
        let t = |word, units| OutputTransfer { word, units };
        assert_eq!(output_transfers(&c), [t(136, 4), t(221, 12), t(128, 3), t(226, 1)]);
        c.set_halves(134, 0xD001, 4); // SRAM copy
        assert_eq!(output_transfers(&c), [t(221, 12), t(128, 3), t(226, 1)]);
        c.set_halves(134, 0x4001, 4); // INPUT load
        assert_eq!(output_transfers(&c).len(), 3);
    }
}
