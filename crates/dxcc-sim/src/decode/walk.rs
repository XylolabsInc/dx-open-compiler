// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

//! Elementwise commands whose operands and result are walks over 64-byte units.
//!
//! Every elementwise command names three nested loops for its operands and three for its result. The other
//! decoders read the combinations of loops that recordings cover. This one reads the loops themselves, for
//! operands that are longer than a bank, start inside a bank, repeat a row or leave gaps. DX-COM writes such
//! commands into the published openpilot graphs. No card recording covers them.

use super::{
    BANK_BYTES, CLS_CONV_INT8, CLS_ELEMENTWISE, CLS_INPUT_CONVERT, Command, Compute, Fetch, Function, Kind, LANES, Limits, NO_BANKS, NONE,
    PE1, Region, Result, SRAM_BANKS, SRAM_BYTES, Step, Transfer, UNIT, Words, disjoint, disjoint_segments, finish, fp24, start,
};

/// `groups` groups of `rows` runs of `run` units each. Lengths and distances are in units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Walk {
    /// Byte address of the first unit.
    start: usize,
    run: usize,
    rows: usize,
    pitch: usize,
    groups: usize,
    step: usize,
}

impl Walk {
    fn linear(units: usize) -> Self {
        Self { start: 0, run: units, rows: 1, pitch: units, groups: 1, step: units }
    }

    pub(crate) fn units(&self) -> usize {
        self.run * self.rows * self.groups
    }

    /// Byte address of unit `i` in the order of the walk.
    pub(crate) fn unit(&self, i: usize) -> usize {
        let (run, lane) = (i / self.run, i % self.run);
        self.start + (run / self.rows * self.step + run % self.rows * self.pitch + lane) * UNIT
    }

    /// Units from the first one to the end of the farthest one.
    fn reach(&self) -> usize {
        (self.groups - 1) * self.step + (self.rows - 1) * self.pitch + self.run
    }

    /// The runs by address, joined where they meet.
    pub(crate) fn segments(&self) -> Vec<(usize, usize)> {
        let mut runs: Vec<_> = (0..self.units()).step_by(self.run).map(|i| (self.unit(i), self.run * UNIT)).collect();
        runs.sort_unstable();
        runs.dedup_by(|next, last| {
            let meet = next.0 <= last.0 + last.1;
            if meet {
                last.1 = last.1.max(next.0 + next.1 - last.0);
            }
            meet
        });
        runs
    }

    /// Byte ranges between the runs and behind the last one, up to its pitch.
    pub(crate) fn gaps(&self) -> Vec<(usize, usize)> {
        let runs = self.segments();
        let mut gaps: Vec<_> = runs.windows(2).map(|w| (w[0].0 + w[0].1, w[1].0)).collect();
        // a result can fill the second part of each pitch
        let lead = self.start % BANK_BYTES / UNIT % self.pitch.max(1);
        let end = runs.last().map_or(0, |run| run.0 + run.1);
        gaps.push((end, (end + self.pitch.saturating_sub(lead + self.run) * UNIT).min(SRAM_BYTES)));
        gaps
    }

    /// The recorded four-unit FP32 rows are stored as a single padded block.
    pub(crate) fn has_flat_fp32_store(&self, t: &Transfer) -> bool {
        self.run == 1
            && self.pitch == 4
            && self.groups == 1
            && matches!(self.rows, 0x40a | 0x800 | 0x80a)
            && t.sram == self.start
            && t.count == 1
            && t.bytes == self.rows * self.pitch * UNIT
    }

    pub(crate) fn is_row_padding(&self, at: usize) -> bool {
        (at - self.start) / UNIT % self.pitch >= self.run
    }

    /// Whether no unit occurs twice.
    fn is_distinct(&self) -> bool {
        self.segments().iter().map(|&(_, len)| len).sum::<usize>() == self.units() * UNIT
    }
}

/// How a quantizer packs four FP32 units into one unit of codes.
#[derive(Debug)]
pub(crate) struct Codes {
    pub(crate) pixels: usize,
    /// Units of codes per pixel.
    pub(crate) blocks: usize,
    /// Channels with a value. The other lanes of the last block are unknown.
    pub(crate) valid: usize,
    /// Pixel after pixel, instead of block after block.
    pub(crate) pixel_major: bool,
}

impl Codes {
    /// The first channel in unit `i` of the result.
    pub(crate) fn channel(&self, i: usize) -> usize {
        LANES * if self.pixel_major { i % self.blocks } else { i / self.pixels }
    }
}

#[derive(Debug)]
pub(crate) enum Work {
    /// Move units of either tensor kind.
    Copy,
    Float,
    Codes(Codes),
}

#[derive(Debug)]
pub(crate) struct Walked {
    pub(crate) first: Walk,
    pub(crate) second: Option<Walk>,
    pub(crate) result: Walk,
    pub(crate) work: Work,
    pub(crate) function: Function,
    /// Factors of the first and second operand.
    pub(crate) scales: (f32, f32),
    /// Added to the value of a function with two operands.
    pub(crate) offset: f32,
    /// Smaller values become this one.
    pub(crate) floor: Option<f32>,
}

impl Words<'_> {
    /// Loops of the first operand (words 83 to 87) over `units` units.
    fn first_walk(&self, units: usize) -> Result<Walk> {
        self.ensure(85, units > 0 && self.high(85) == units, "operand and result of a walk differ in length")?;
        let walk = if self.raw(83) & 1 == 0 {
            self.expect(85, units << 16)?;
            Walk::linear(units)
        } else {
            let (run, rows, pitch, step) = (self.low(85), self.low(86), self.high(86), self.high(87));
            self.ensure(85, run > 0 && rows > 0 && units.is_multiple_of(run * rows), "operand loops do not divide the length")?;
            let groups = units / (run * rows);
            self.ensure(86, rows == 1 || pitch > 0, "a repeated row needs the second operand")?;
            self.ensure(87, groups == 1 || step > 0, "groups of an operand have no distance")?;
            Walk { start: self.units(84)?, run, rows, pitch, groups, step }
        };
        self.one_of(103, &[0, self.raw(84)])?;
        Ok(walk)
    }

    /// Loops of the second operand (words 88 and 89). A pitch of zero repeats one row.
    fn second_walk(&self, units: usize, blocked: bool) -> Result<Walk> {
        let (run, pitch, rows) = (self.high(88), self.low(88), self.high(89));
        self.ensure(88, run > 0 && rows > 0 && units.is_multiple_of(run * rows), "second operand loops do not divide the length")?;
        let groups = units / (run * rows);
        // groups of a blocked quantizer follow each other after one run of four units
        self.expect(89, rows << 16 | if blocked { 4 } else { 0 })?;
        self.ensure(89, groups == 1 || blocked && run == 4, "groups of the second operand have no distance")?;
        Ok(Walk { start: 0, run, rows, pitch, groups, step: run })
    }

    /// Loops of the result (words 104 and 113 to 116) over `units` units.
    pub(super) fn result_walk(&self, units: usize, codes: bool) -> Result<Walk> {
        let (mode, run) = (self.raw(113) >> 28, self.low(113));
        let mut walk = match (self.word(113), mode) {
            (0 | 0x2000_0000, _) => Walk::linear(units),
            (1, _) if codes => Walk::linear(units),
            (word, 2) if word & 0x0fff_0000 == 0 => {
                self.ensure(113, units.is_multiple_of(run), "result rows do not divide the length")?;
                let rows = units / run;
                self.one_of(115, &[0, rows as u32])?;
                Walk { start: 0, run, rows, pitch: self.u(114), groups: 1, step: 0 }
            }
            (word, 4) if word & 0x0fff_0000 == 0 && run > 0 => {
                let inner = self.u(115);
                let whole = inner > 0 && inner.is_multiple_of(run) && units.is_multiple_of(inner);
                self.ensure(115, whole, "result loops do not divide the length")?;
                Walk { start: 0, run, rows: inner / run, pitch: self.u(114), groups: units / inner, step: self.high(116) }
            }
            _ => return Err(self.error(113, "unknown result loops of a walk")),
        };
        self.expect(116, if mode == 4 { walk.step << 16 } else { 0 } | units)?;
        walk.start = self.units(104)?;
        self.ensure(113, walk.is_distinct(), "result loops visit a unit twice")?;
        Ok(walk)
    }

    /// Place a walk in its SRAM bank.
    pub(super) fn place(&self, word: usize, bank: usize, walk: &mut Walk) -> Result<()> {
        self.ensure(word, bank < SRAM_BANKS, "missing SRAM bank")?;
        walk.start += bank * BANK_BYTES;
        self.extent(word, walk.start, walk.reach() * UNIT, SRAM_BYTES, "SRAM walk")
    }

    /// A load to the start of an operand's bank that brings every unit the walk reads.
    fn brings(&self, word: usize, bank: usize, walk: &Walk, sram: usize, bytes: usize) -> Result<()> {
        self.ensure(word, sram == bank * BANK_BYTES, "a walk's operand loads into the wrong bank")?;
        let end = walk.start - sram + walk.reach() * UNIT;
        let slack = walk.pitch.max(walk.step).max(walk.run) * UNIT;
        self.ensure(word, (end..=end + slack).contains(&bytes), "load differs from the operand of a walk")
    }

    /// The main load, whose tensor kind a copy takes from its source.
    fn walk_load(&self, kind: Option<Kind>) -> Result<Option<Transfer>> {
        if let Some(kind) = kind {
            return self.main_load(134, kind);
        }
        if self.raw(134) == 0 {
            return Ok(None);
        }
        let cls = self.high(134);
        let (region, count) = match cls >> 12 {
            4 => (Region::Input, cls & 0xfff),
            0xc => (Region::Output, cls & 0xfff),
            _ => return Err(self.error(134, format!("unsupported main load descriptor {cls:#x}"))),
        };
        let units = self.low(134);
        self.expect(137, units)?;
        let mut load = self.transfer(134, region, count, units, (138, units), Kind::I8)?;
        load.kind = None;
        Ok(Some(load))
    }

    fn walk_shape(&self, op: u32) -> Result<(usize, Codes)> {
        let (pixels, channels, valid) = (self.u(96), self.low(94), self.high(97));
        self.ensure(96, pixels > 0 && pixels <= 0xffff, "invalid pixel count")?;
        self.ensure(94, channels > 0 && channels.is_multiple_of(LANES), "expected 64-aligned conversion pitch")?;
        self.ensure(97, valid > 0 && valid <= channels, "unsupported conversion input shape")?;
        self.expect(94, channels << 16 | channels)?;
        self.expect(95, pixels << 16 | 1)?;
        self.expect(97, valid << 16 | pixels)?;
        self.expect(98, 0x1_0000)?;
        self.expect(101, 0x21)?;
        self.expect(119, 0x4000_0001)?;
        let strided = self.raw(83) & 1;
        self.expect(83, (pixels * LANES) | strided as usize)?;
        let blocks = channels / LANES;
        let pixel_major = self.raw(113) == 1;
        // The loops of the first operand put the channel blocks in the order of the result.
        self.ensure(83, pixel_major != (strided == 1), "operand and result of a quantizer differ in their pixel order")?;
        if strided == 1 {
            self.expect(86, (channels / 16) << 16 | pixels)?;
            self.expect(87, 0x4_0000 | usize::from(op & 0xe000 >= 0x6000))?;
            self.ensure(85, self.low(85) == 4, "a quantizer packs four units into one")?;
        }
        Ok((pixels * blocks, Codes { pixels, blocks, valid, pixel_major }))
    }

    fn walked(&self, op: u32, step: &mut Step) -> Result<Kind> {
        let class = self.raw(0);
        let codes = class == CLS_INPUT_CONVERT;
        let copy = class == CLS_CONV_INT8;
        self.one_of(1, if copy { &[0x2040_2000] } else { &[0x4000_0000, 0x4040_2000] })?;
        let (units, work) = if codes {
            self.clamp()?;
            self.expect(118, 0x1e00)?;
            let (units, codes) = self.walk_shape(op)?;
            (units, Work::Codes(codes))
        } else {
            self.one_of(83, &[0, 1])?;
            self.ensure(
                94,
                self.low(94) == 0 && self.high(94).is_multiple_of(if copy { LANES } else { 16 }),
                "invalid store channel count",
            )?;
            (self.low(116), if copy { Work::Copy } else { Work::Float })
        };
        if copy {
            self.clamp()?;
            self.expect(92, 0x8001_0004)?;
            self.expect(102, 0x41_0000)?;
            self.idle_pe1()?;
        } else {
            self.common_vector_pe(units)?;
            if !codes {
                self.expect(118, 4)?;
            }
        }
        let function_bits = match (class, op) {
            (CLS_ELEMENTWISE, 0) | (CLS_CONV_INT8, 0x88) => 0,
            (CLS_ELEMENTWISE, 0x80 | 0x480 | 0x1080 | 0x6080 | 0xa080) => op ^ 0x80,
            (CLS_INPUT_CONVERT, 0x60_0088 | 0x60_0488 | 0x60_1088 | 0x60_6088 | 0x60_a088) => op ^ 0x60_0088,
            _ => return Err(self.error(13, "unknown elementwise operation")),
        };
        let binary = matches!(function_bits, 0x6000 | 0xa000);
        let scale = |word| -> Result<f32> { Ok(fp24::truncate(self.finite(word)?)) };
        let (mut scales, mut offset, mut floor) = ((1.0, 1.0), 0.0, None);
        let function = match function_bits {
            0 | 0x400 => {
                if op & 0x400 != 0 {
                    floor = Some(scale(20)?);
                }
                let (scale, offset) = (scale(17)?, scale(18)?);
                self.ensure(17, !copy || (scale, offset) == (1.0, 0.0), "a copy takes no factors")?;
                if offset == 0.0 && !codes { Function::Scale(scale) } else { Function::Affine(scale, offset) }
            }
            0x1000 => {
                self.expect(17, 1.0f32.to_bits() as usize)?;
                Function::Table(self.pwl()?)
            }
            0x6000 | 0xa000 => {
                scales = self.binary_scales(op)?;
                // word 17 scales the first bank, which is the first operand here
                scales = (scales.1, scales.0);
                offset = scale(19)?;
                self.ensure(19, codes || offset == 0.0, "an FP32 operation takes no offset")?;
                if op & 0xe000 == 0x6000 { Function::Add } else { Function::Mul }
            }
            _ => return Err(self.error(13, "unknown elementwise operation")),
        };
        let packed = if codes { 4 } else { 1 };
        let mut first = self.first_walk(packed * units)?;
        let mut second = None;
        if binary {
            self.ensure(87, self.low(87) == 1, "missing second operand")?;
            second = Some(self.second_walk(packed * units, codes && self.raw(83) & 1 == 1)?);
        } else {
            self.ensure(87, self.low(87) == 0, "unexpected second operand")?;
        }
        let mut result = self.result_walk(units, codes)?;
        let [a, weight, d, b] = self.banks(120)?;
        self.ensure(120, weight == NONE && (b != NONE) == binary, "unexpected bank of a walk")?;
        self.place(120, a, &mut first)?;
        self.place(120, d, &mut result)?;
        let results = result.segments();
        let clear = |walk: &Walk| disjoint_segments(walk.segments().into_iter(), results.iter().copied());
        self.ensure(120, clear(&first), "result of a walk overlaps its first operand")?;
        if let Some(second) = &mut second {
            self.place(120, b, second)?;
            self.ensure(120, clear(second), "result of a walk overlaps its second operand")?;
        }

        let main = self.walk_load((!copy).then_some(Kind::F32))?;
        let constant: Option<Fetch> = if binary { self.fetch(0, true)? } else { None };
        let other = if binary { self.second_load(126, Kind::F32)? } else { None };
        let fetches = if constant.is_some() { 0x40 } else { 0 };
        self.one_of(125, &[1 | fetches, 5 | fetches])?;
        // Two loads bring the second operand first. A constant is the second operand.
        if let (Some(load), Some(second)) = (&main, second.as_ref().filter(|_| constant.is_none())) {
            self.brings(134, b, second, load.sram, load.total())?;
        } else if let Some(load) = &main {
            self.brings(134, a, &first, load.sram, load.total())?;
        }
        if let Some(load) = &other {
            self.ensure(126, constant.is_none(), "a walk has one second operand")?;
            self.brings(126, a, &first, load.sram, load.total())?;
        }
        if let (Some(fetch), Some(second)) = (&constant, &second) {
            self.brings(130, b, second, fetch.dest, fetch.len)?;
        }
        if let Some(second) = second.as_ref().filter(|_| main.is_some() || other.is_some() || constant.is_some()) {
            let first_runs = first.segments();
            let second_runs = second.segments();
            let apart = disjoint((first.start, first.reach() * UNIT), (second.start, second.reach() * UNIT))
                && main.as_ref().is_none_or(|load| {
                    let resident = if constant.is_some() { &second_runs } else { &first_runs };
                    disjoint_segments(load.load_segments(), resident.iter().copied())
                })
                && other.as_ref().is_none_or(|load| disjoint_segments(load.load_segments(), second_runs.iter().copied()))
                && constant.as_ref().is_none_or(|fetch| first_runs.iter().all(|&a| disjoint(a, (fetch.dest, fetch.len))));
            self.ensure(120, apart, "operands of a walk overlap a load or fetch")?;
        }
        step.loads.extend(main);
        step.loads.extend(other);
        step.fetches.extend(constant);
        step.kind = match (&work, &function) {
            (Work::Copy, _) => "walk-copy",
            (Work::Codes(_), _) => "walk-quantize",
            (_, Function::Table(_)) => "walk-table",
            (_, Function::Add) => "walk-add",
            (_, Function::Mul) => "walk-multiply",
            _ => "walk-scale",
        };
        step.compute = Compute::Walk(Walked { first, second, result, work, function, scales, offset, floor });
        Ok(if codes || copy { Kind::I8 } else { Kind::F32 })
    }
}

/// Decode an elementwise command by its loops, or `None` if the command does another kind of work.
pub(super) fn decode(index: usize, cmd: &Command, limits: &Limits) -> Option<Result<Step>> {
    let op = cmd.get(13);
    let pitched = cmd.get(0) == CLS_ELEMENTWISE && cmd.get(1) == 0x4000_0000 && matches!(op, 0x6080 | 0xa080);
    // The recorded pitched form has equal operand row pitches. Its output stays in SRAM.
    // Long products with a repeated constant row are different walks, and can store earlier work.
    let equal_pitches = cmd.low(85) == cmd.high(88) && cmd.high(86) == cmd.low(88);
    if pitched && (cmd.get(125) == 0x45 || equal_pitches && (op == 0x6080 || cmd.low(86) == 1) && cmd.get(139) != 0) {
        return None;
    }
    let known = match cmd.get(0) {
        CLS_ELEMENTWISE => cmd.get(83) != 0 || op == 0x80 && cmd.get(113) != 0,
        CLS_INPUT_CONVERT => op >> 16 == 0x60 && op & 0x100 == 0,
        CLS_CONV_INT8 => op == 0x88 && cmd.get(1) == 0x2040_2000 && cmd.get(95) == 0,
        _ => false,
    };
    if !known || cmd.get(205) != NO_BANKS || cmd.get(139 + PE1) != 0 {
        return None;
    }
    let w = Words::new(index, cmd, None, limits);
    let mut step = start(index);
    Some((|| {
        w.header()?;
        let class = w.word(0);
        let kind = w.walked(w.word(13), &mut step)?;
        step.stores.extend(w.store(139, kind)?);
        if class == CLS_CONV_INT8 {
            // An earlier result of either kind leaves with a copy.
            step.stores.iter_mut().for_each(|store| store.kind = None);
        }
        finish(&w, step)
    })())
}
