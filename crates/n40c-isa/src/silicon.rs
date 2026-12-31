// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Static checks for the PCIe NPU card counted-loop, DMA and SRAM region rules.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::Instruction;
use crate::scalar::{ScalarRegisters, alu_result, branch_registers};

pub const SRAM_REGION_MIN_ALIGN: u32 = 0x1000;
// Each local core has a 256-byte register block. The kick register is at byte 8.
const LOCAL_CORE_MMIO_WINDOW: u32 = 0x1030 << 16;
const LOCAL_CORE_STRIDE: u32 = 0x100;
const ALL_LOCAL_CORES_MASK: u8 = 0b1111;
const FIRST_KICK_ROUND: u8 = 1 << 4;
pub const LOCAL_CORE_KICK_MMIO_BASE: u32 = LOCAL_CORE_MMIO_WINDOW + 8;

fn is_potential_local_kick(word: Instruction) -> bool {
    word.major_opcode() == 0x0c && (word.hi >> 21) & 7 == 3 && word.lo & 0x0001_0f0f == 0
}

/// Address of a local core's kick register, when the DMA word is an MMIO write.
pub fn local_core_kick(word: Instruction, dst: u32) -> Option<usize> {
    if !is_potential_local_kick(word) {
        return None;
    }
    let offset = dst.checked_sub(LOCAL_CORE_KICK_MMIO_BASE)?;
    (offset < 4 * LOCAL_CORE_STRIDE && offset.is_multiple_of(LOCAL_CORE_STRIDE))
        .then_some((offset / LOCAL_CORE_STRIDE) as usize)
}

fn controller_local_wait_kind(word: Instruction) -> Option<&'static str> {
    if word.hi != 0x7000_0000 {
        return None;
    }
    match word.lo {
        0x0010_03c8 => Some("start"),
        0x0011_03d0 | 0x0410_03d0 => Some("done"),
        _ => None,
    }
}

/// `DMA_SYNC` on unit 0.
pub fn is_dma_sync_u0(w: &Instruction) -> bool {
    w.hi == 0x0c00_0000 && matches!(w.lo, 0x0001_0000 | 0x0001_0001)
}

pub fn sub_line_strided(line: u32, lines: u32, src_stride: u32, dst_stride: u32) -> bool {
    line > 0 && line < 64 && lines > 1 && (src_stride != line || dst_stride != line)
}

/// PCIe NPU card region addresses use 1 MiB slots, with one additional address on channels 3 and E.
/// Channels whose `SRAM_08` words open and close an input region.
const INPUT_REGION_CHANNELS: [u32; 2] = [0x9, 0xa];
/// Number of hardware input SRAM region slots (valid input region IDs are 0..4).
pub const INPUT_REGION_NUMBERS: u32 = 4;

/// Whether an `SRAM_08` word names a valid input region number (`0..INPUT_REGION_NUMBERS`). Other
/// channels number their regions by output step and are not limited here.
fn input_region_number_ok(w: Instruction, regs: &Registers) -> bool {
    !INPUT_REGION_CHANNELS.contains(&((w.hi >> 20) & 15))
        || regs[w.sram_region_number_register()].is_some_and(|n| n < INPUT_REGION_NUMBERS)
}

pub fn sram_region_precedented(ch: u32, addr: u32) -> bool {
    addr.is_multiple_of(0x10_0000) || (addr == 0x0010_1000 && matches!(ch, 0x3 | 0xe))
}

type Registers = [Option<u32>; 64];
type LoopEdge = (usize, usize);
type Successors = [Option<usize>; 2];

fn kick_scalar_effect(word: Instruction, regs: &mut Registers) -> bool {
    let op = word.major_opcode();
    let ScalarRegisters {
        dst,
        dst_hi,
        src,
        src2,
        sub,
    } = ScalarRegisters::decode(op, word.hi, word.lo);
    match op {
        0x20 => regs[dst] = Some(word.lo),
        0x24 => {
            regs[dst_hi] = Some(word.lo >> 16);
            regs[dst] = Some(word.lo & 0xffff);
        }
        0x2c => {
            let (a, b) = (regs[src], regs[src2]);
            regs[dst] = a;
            regs[dst_hi] = b;
        }
        0x2e => regs[dst] = regs[src],
        0x48 | 0x49 | 0x4c | 0x4d => {
            let rhs = if op < 0x4c { Some(word.lo) } else { regs[src2] };
            regs[dst] = regs[src]
                .zip(rhs)
                .and_then(|(a, b)| alu_result(op, sub, a, b));
        }
        // Single-destination unmodeled scalar/control opcodes.
        0x28 | 0x30 | 0x32 | 0x34 | 0x36 | 0x50 | 0x54 | 0x56 | 0x77 => regs[dst] = None,
        // Known opcodes that do not modify scalar registers.
        0x00
        | 0x02
        | 0x04..=0x06
        | 0x08
        | 0x0c
        | 0x10..=0x1b
        | 0x68
        | 0x6a
        | 0x6b
        | 0x6c
        | 0x70
        | 0x7c => {}
        // Unknown instructions may write any register or change control flow.
        _ => {
            regs[2..].fill(None);
            return false;
        }
    }
    regs[0] = Some(0);
    regs[1] = Some(1);
    true
}

fn scalar_effect(word: Instruction, regs: &mut Registers) {
    let op = word.major_opcode();
    let ScalarRegisters {
        dst,
        dst_hi,
        src,
        src2,
        sub,
    } = ScalarRegisters::decode(op, word.hi, word.lo);
    match op {
        0x20 => regs[dst] = Some(word.lo),
        0x24 => {
            regs[dst_hi] = Some(word.lo >> 16);
            regs[dst] = Some(word.lo & 0xffff);
        }
        0x2c => {
            let (a, b) = (regs[src], regs[src2]);
            regs[dst] = a;
            regs[dst_hi] = b;
        }
        0x2e => regs[dst] = regs[src],
        0x48 | 0x49 | 0x4c | 0x4d => {
            let rhs = if op < 0x4c { Some(word.lo) } else { regs[src2] };
            regs[dst] = regs[src]
                .zip(rhs)
                .and_then(|(a, b)| alu_result(op, sub, a, b));
        }
        0x28 | 0x30 | 0x32 | 0x34 | 0x36 | 0x50 | 0x54 | 0x56 => regs[dst] = None,
        _ => {}
    }
    regs[0] = Some(0);
    regs[1] = Some(1);
}

fn successors(i: usize, w: Instruction, regs: Option<&Registers>) -> Successors {
    let next = Some(i + 1);
    let target = w.lo.is_multiple_of(8).then_some((w.lo / 8) as usize);
    match w.major_opcode() {
        0x7c => [None, None],
        0x00 if w.hi == 0 && w.lo == 0 => [None, None],
        0x68 if w.hi == 0x6800_0000 => [target, None],
        0x68 if w.hi != 0x6800_0040 || w.lo != 0 => [None, None],
        op @ (0x6a | 0x6b) => {
            let [a, b] = branch_registers(w.hi);
            let known = if a == b {
                Some(op == 0x6a)
            } else {
                let value = |r| match r {
                    0 => Some(0),
                    1 => Some(1),
                    _ => regs.and_then(|rset| rset[r]),
                };
                value(a)
                    .zip(value(b))
                    .map(|(a, b)| if op == 0x6a { a == b } else { a < b })
            };
            [
                if known != Some(false) { target } else { None },
                if known != Some(true) { next } else { None },
            ]
        }
        _ => [next, None],
    }
}

/// Find a reachable conditional back edge on a cycle through `start`. Following edges rather
/// than the byte layout permits branches over padding and terminators.
pub fn counted_loop_at(
    start: usize,
    word_at: impl Fn(usize) -> Option<Instruction>,
) -> Option<LoopEdge> {
    let mut predecessors: HashMap<usize, Vec<usize>> = HashMap::from([(start, vec![])]);
    let mut pending = vec![start];
    let mut back_edges = Vec::new();
    while let Some(i) = pending.pop() {
        let Some(w) = word_at(i) else {
            continue;
        };
        // Match the VM even for a one-iteration loop or a data-dependent
        // forward branch. Only hardwired predicates are invariant here.
        let [first, second] = successors(i, w, None);
        if matches!(w.major_opcode(), 0x6a | 0x6b)
            && let Some(target) = first.filter(|&target| target <= i)
        {
            back_edges.push((target, i));
        }
        for to in [first, second].into_iter().flatten() {
            use std::collections::hash_map::Entry;
            match predecessors.entry(to) {
                Entry::Occupied(mut entry) => entry.get_mut().push(i),
                Entry::Vacant(entry) => {
                    entry.insert(vec![i]);
                    pending.push(to);
                }
            }
        }
    }
    if back_edges.is_empty() {
        return None;
    }
    let mut reaches_start = HashSet::from([start]);
    pending.push(start);
    while let Some(i) = pending.pop() {
        for &predecessor in &predecessors[&i] {
            if reaches_start.insert(predecessor) {
                pending.push(predecessor);
            }
        }
    }
    back_edges
        .into_iter()
        .find(|(target, _)| reaches_start.contains(target))
}

fn register_states(
    words: &[Instruction],
    entry: usize,
    initial_regs: Option<&[u32; 64]>,
) -> Vec<Option<Registers>> {
    register_states_with(words, entry, initial_regs, scalar_effect)
}

fn kick_register_states(
    words: &[Instruction],
    entry: usize,
    initial_regs: Option<&[u32; 64]>,
) -> Vec<Option<Registers>> {
    register_states_with(words, entry, initial_regs, |word, regs| {
        kick_scalar_effect(word, regs);
    })
}

fn register_states_with(
    words: &[Instruction],
    entry: usize,
    initial_regs: Option<&[u32; 64]>,
    effect: fn(Instruction, &mut Registers),
) -> Vec<Option<Registers>> {
    let mut states = vec![None; words.len()];
    let Some(initial) = states.get_mut(entry) else {
        return states;
    };
    let mut regs = initial_regs.map_or([None; 64], |regs| regs.map(Some));
    regs[0] = Some(0);
    regs[1] = Some(1);
    *initial = Some(regs);
    let mut pending = VecDeque::from([entry]);
    while let Some(i) = pending.pop_front() {
        let Some(mut regs) = states[i] else {
            continue;
        };
        let w = words[i];
        effect(w, &mut regs);
        for to in successors(i, w, Some(&regs)).into_iter().flatten() {
            let Some(incoming) = states.get_mut(to) else {
                continue;
            };
            if let Some(current) = incoming {
                let mut changed = false;
                for (old, new) in current.iter_mut().zip(regs) {
                    if old.is_some() && *old != new {
                        *old = None;
                        changed = true;
                    }
                }
                if changed {
                    pending.push_back(to);
                }
            } else {
                *incoming = Some(regs);
                pending.push_back(to);
            }
        }
    }
    states
}

fn loop_in_stream(
    words: &[Instruction],
    states: &[Option<Registers>],
    hit: impl Fn(&Instruction) -> bool,
) -> Option<(usize, usize, usize)> {
    if !words
        .iter()
        .enumerate()
        .any(|(i, w)| matches!(w.major_opcode(), 0x6a | 0x6b) && (w.lo / 8) as usize <= i)
    {
        return None;
    }
    words.iter().enumerate().find_map(|(i, word)| {
        if states[i].is_none() || !hit(word) {
            return None;
        }
        counted_loop_at(i, |j| words.get(j).copied()).map(|(target, branch)| (target, branch, i))
    })
}

// A standalone FF40 has no bootstrap to inspect. Include the standard post-DMA
// entry even when the warm start jumps immediately or uses a conditional branch.
fn stream_states(words: &[Instruction]) -> impl Iterator<Item = Vec<Option<Registers>>> + '_ {
    std::iter::once(register_states(words, 0, Some(&[0; 64])))
        .chain(has_cold_entry(words).then(|| register_states(words, 7, None)))
}

pub fn fence_in_counted_loop(words: &[Instruction]) -> Option<(usize, usize, usize)> {
    stream_states(words)
        .find_map(|states| loop_in_stream(words, &states, |w| w.major_opcode() == 0x6c))
}

pub fn dma_sync_u0_in_counted_loop(words: &[Instruction]) -> Option<(usize, usize, usize)> {
    stream_states(words).find_map(|states| loop_in_stream(words, &states, is_dma_sync_u0))
}

fn unsafe_dma(w: Instruction, regs: &Registers, global: bool) -> bool {
    if w.major_opcode() != 0x0c || w.lo & 0x0001_0000 != 0 {
        return false;
    }
    let dst = ((w.lo >> 23) & 63) as usize;
    if global
        && regs[dst]
            .and_then(|addr| local_core_kick(w, addr))
            .is_some()
    {
        return false;
    }
    let line = ((w.hi >> 3) & 63) as usize;
    let lines = (((w.hi & 7) << 3) | (w.lo >> 29)) as usize;
    let src_stride = ((w.hi >> 9) & 63) as usize;
    let dst_stride = ((w.lo >> 17) & 63) as usize;
    match [line, lines, src_stride, dst_stride].map(|reg| regs[reg]) {
        [Some(l), Some(n), Some(s), Some(d)] => sub_line_strided(l, n, s, d),
        _ => {
            let equals_line = |r| r == line || (regs[line].is_some() && regs[r] == regs[line]);
            !(regs[line].is_some_and(|l| l == 0 || l >= 64)
                || regs[lines].is_some_and(|n| n <= 1)
                || (equals_line(src_stride) && equals_line(dst_stride)))
        }
    }
}

fn descriptor_hits(
    words: &[Instruction],
    hit: impl Fn(Instruction, &Registers) -> bool,
) -> Vec<usize> {
    let mut hits = std::collections::BTreeSet::new();
    for states in stream_states(words) {
        for (i, (word, regs)) in words.iter().zip(states).enumerate() {
            if regs.is_some_and(|r| hit(*word, &r)) {
                hits.insert(i);
            }
        }
    }
    hits.into_iter().collect()
}

pub fn find_sub_line_strided_dmas(words: &[Instruction]) -> Vec<usize> {
    let global = is_controller(words);
    descriptor_hits(words, |w, regs| unsafe_dma(w, regs, global))
}

pub fn find_unaligned_sram_regions(words: &[Instruction]) -> Vec<usize> {
    descriptor_hits(words, |w, regs| {
        w.major_opcode() == 0x08
            && !regs[w.sram_region_address_register()]
                .is_some_and(|a| a.is_multiple_of(SRAM_REGION_MIN_ALIGN))
    })
}

pub fn find_unprecedented_sram_regions(words: &[Instruction]) -> Vec<usize> {
    descriptor_hits(words, |w, regs| {
        w.major_opcode() == 0x08
            && !regs[w.sram_region_address_register()]
                .is_some_and(|a| sram_region_precedented((w.hi >> 20) & 15, a))
    })
}

pub fn find_input_regions_out_of_range(words: &[Instruction]) -> Vec<usize> {
    descriptor_hits(words, |w, regs| {
        w.major_opcode() == 0x08 && !input_region_number_ok(w, regs)
    })
}

pub fn is_controller(words: &[Instruction]) -> bool {
    words
        .iter()
        .any(|w| *w == Instruction::new(0x0c00_0000, 0x0101_0801))
}

/// Word 7 is the first fetch after a standard FF14 load, regardless of
/// how the resident FF40 enters its warm path.
pub fn has_cold_entry(words: &[Instruction]) -> bool {
    words.len() > 7
}

/// Whether word 7 is a separate FF40 cold entry rather than a continuation of word 0.
/// Standard FF40 streams place a warm-entry branch in words `0..7` that skips past a `FENCE`
/// at word 7 (where the FF14 IMEM load finishes).
pub fn has_ff40_cold_entry(words: &[Instruction]) -> bool {
    if words.get(7) != Some(&Instruction::fence()) {
        return false;
    }
    let warm = kick_register_states(words, 0, None);
    if warm[7].is_some() {
        return false;
    }
    (0..7).any(|i| {
        warm[i].is_some()
            && successors(i, words[i], warm[i].as_ref())
                .into_iter()
                .flatten()
                .any(|to| to >= 8)
    })
}

/// Controls whether the static cluster-kick check runs for an entry and which initial scalar
/// registers it may treat as known (`None` leaves `r2..r63` unknown, e.g. at warm re-entry).
#[derive(Clone, Copy)]
pub enum KickCheck<'a> {
    Skip,
    Run { initial_regs: Option<&'a [u32; 64]> },
}

pub fn validate_stream(
    words: &[Instruction],
    bootstrap: bool,
    global: bool,
    mut error: impl FnMut(usize, String),
) {
    let mut issues = std::collections::BTreeMap::new();
    let mut record = |i, issue| {
        issues.insert(i, issue);
    };
    let warm_kick = if global && !bootstrap {
        KickCheck::Run { initial_regs: None }
    } else {
        KickCheck::Skip
    };
    validate_entry_with_kick_check(words, 0, Some(&[0; 64]), global, warm_kick, &mut record);
    if !bootstrap && has_cold_entry(words) {
        let cold_kick = if global && has_ff40_cold_entry(words) {
            KickCheck::Run { initial_regs: None }
        } else {
            KickCheck::Skip
        };
        validate_entry_with_kick_check(words, 7, None, global, cold_kick, &mut record);
    }
    for (i, issue) in issues {
        error(i, issue);
    }
}

fn possible_kick_effect(word: Instruction, regs: &Registers) -> u8 {
    if !is_potential_local_kick(word) {
        return 0;
    }
    let dst_reg = ((word.lo >> 23) & 63) as usize;
    let val_reg = ((word.hi >> 3) & 63) as usize;
    match (regs[dst_reg], regs[val_reg]) {
        (Some(dst), Some(1)) => local_core_kick(word, dst).map_or(0, |c| 1 << c),
        (Some(_), Some(_)) => 0,
        (Some(dst), None) => local_core_kick(word, dst).map_or(0, |c| 1 << c),
        (None, Some(1) | None) => ALL_LOCAL_CORES_MASK,
        (None, Some(_)) => 0,
    }
}

/// Forward may-analysis over reachable words from `entry`: bit `c` is set when some path executes
/// a pulse-1 kick for local core `c`, or a potential kick whose target/value cannot be ruled out.
/// Each done wait clears the mask and the first-round bit. A later round with no kicks may
/// reuse its workers. An unknown opcode suppresses the kick check through the next done wait.
///
/// Joins use bitwise OR, so this static check cannot see:
/// - a core started only *after* a `start` wait inside a loop (the back-edge ORs the late kick
///   into the `start` wait mask, hiding the incomplete first iteration),
/// - disjoint core subsets started on separate arms of a conditional branch.
///
/// A later round that starts only some of the cores again is reported, even if the others are
/// still running; the VM refuses it too. The VM also zeroes the registers on every call, so a
/// warm call that relies on registers of the cold call doesn't run there.
///
/// A start or done wait on a branch that is never taken can still be reported if its condition
/// is unknown. The VM checks the waits it executes.
fn possible_kicked_masks(
    words: &[Instruction],
    entry: usize,
    states: &[Option<Registers>],
) -> Vec<Option<u8>> {
    let mut masks = vec![None; words.len()];
    if states.get(entry).and_then(|s| *s).is_none() {
        return masks;
    }
    masks[entry] = Some(FIRST_KICK_ROUND);
    let mut pending = VecDeque::from([entry]);
    while let Some(i) = pending.pop_front() {
        let (Some(mask), Some(regs)) = (masks[i], states[i]) else {
            continue;
        };
        let w = words[i];
        let mut after_regs = regs;
        let known_opcode = kick_scalar_effect(w, &mut after_regs);
        let out_mask = if controller_local_wait_kind(w) == Some("done") {
            0
        } else if !known_opcode {
            mask | ALL_LOCAL_CORES_MASK
        } else {
            mask | possible_kick_effect(w, &regs)
        };
        for to in successors(i, w, Some(&after_regs)).into_iter().flatten() {
            if states.get(to).and_then(|s| *s).is_none() {
                continue;
            }
            match masks[to] {
                Some(old) => {
                    let joined = old | out_mask;
                    if joined != old {
                        masks[to] = Some(joined);
                        pending.push_back(to);
                    }
                }
                None => {
                    masks[to] = Some(out_mask);
                    pending.push_back(to);
                }
            }
        }
    }
    masks
}

/// Validate one execution path with the register file at the given entry word.
/// Without an FF14 trace, only r0 and r1 are known on cold entry.
pub fn validate_entry(
    words: &[Instruction],
    entry: usize,
    initial_regs: Option<&[u32; 64]>,
    global: bool,
    error: impl FnMut(usize, String),
) {
    let kick = if global {
        KickCheck::Run {
            initial_regs: (entry != 0).then_some(initial_regs).flatten(),
        }
    } else {
        KickCheck::Skip
    };
    validate_entry_with_kick_check(words, entry, initial_regs, global, kick, error);
}

/// Like [`validate_entry`], with explicit control over whether the cluster-kick check runs and
/// which initial scalar registers it may treat as known.
pub fn validate_entry_with_kick_check(
    words: &[Instruction],
    entry: usize,
    initial_regs: Option<&[u32; 64]>,
    global: bool,
    kick_check: KickCheck<'_>,
    mut error: impl FnMut(usize, String),
) {
    let states = register_states(words, entry, initial_regs);
    for (i, (w, regs)) in words.iter().copied().zip(&states).enumerate() {
        let Some(regs) = regs else { continue };
        let issue = match w.major_opcode() {
            0x08 => {
                if let Some(addr) = regs[w.sram_region_address_register()] {
                    if !addr.is_multiple_of(SRAM_REGION_MIN_ALIGN) {
                        Some(format!(
                            "rule 3: SRAM_08 region {addr:#x} is below 4 KiB alignment"
                        ))
                    } else if !sram_region_precedented((w.hi >> 20) & 15, addr) {
                        Some(format!(
                            "rule 3: SRAM_08 region {addr:#x} is not a valid region base on this channel"
                        ))
                    } else if !input_region_number_ok(w, regs) {
                        Some(format!(
                            "rule 3: SRAM_08 input region number must be known and below {INPUT_REGION_NUMBERS}"
                        ))
                    } else {
                        None
                    }
                } else {
                    Some("rule 3: cannot prove SRAM_08 region address safe".into())
                }
            }
            0x0c if unsafe_dma(w, regs, global) => {
                Some("rule 2: sub-line strided DMA transfer or unresolved geometry".into())
            }
            _ => None,
        };
        if let Some(issue) = issue {
            error(i, issue);
        }
    }
    if let KickCheck::Run {
        initial_regs: kick_initial_regs,
    } = kick_check
    {
        let kick_states = kick_register_states(words, entry, kick_initial_regs);
        let kicked = possible_kicked_masks(words, entry, &kick_states);
        for (i, (&w, &mask)) in words.iter().zip(&kicked).enumerate() {
            let Some(barrier) = controller_local_wait_kind(w) else {
                continue;
            };
            let Some(mask) = mask else {
                continue;
            };
            let cores = mask & ALL_LOCAL_CORES_MASK;
            if cores != ALL_LOCAL_CORES_MASK && (cores != 0 || mask & FIRST_KICK_ROUND != 0) {
                let missing = (0..4usize)
                    .filter(|&c| (cores & (1 << c)) == 0)
                    .map(|c| format!("hc{c}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                error(
                    i,
                    format!(
                        "cluster controller reached {barrier} barrier wait without starting all four local cores (missing: {missing})"
                    ),
                );
            }
        }
    }
    for (rule, unit, hit) in [
        (
            1,
            "FENCE",
            (|w: &Instruction| w.major_opcode() == 0x6c) as fn(&Instruction) -> bool,
        ),
        (4, "u0 DMA_SYNC", is_dma_sync_u0),
    ] {
        if let Some((target, branch, i)) = loop_in_stream(words, &states, hit) {
            error(
                i,
                format!("rule {rule}: {unit} inside the counted loop [{target}, {branch}]"),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn issues(words: &[Instruction], controller: bool) -> Vec<String> {
        let mut issues = Vec::new();
        validate_stream(words, false, controller, |_, message| issues.push(message));
        issues
    }

    #[test]
    fn cold_checks_ignore_the_warm_branch_encoding() {
        let mut words = vec![Instruction::halt(); 8];
        words[0] = Instruction::branch(0, 8);
        words[6] = Instruction::branch_eq(1, 1, 8);
        words[7] = Instruction::sram_region(3, 0, 0, 0, 1, 36);
        assert_eq!(find_unaligned_sram_regions(&words), [7]);
        assert_eq!(find_unprecedented_sram_regions(&words), [7]);
        assert!(issues(&words, false)[0].contains("rule 3"));
        words[7] = Instruction::movi(8, 2);
        words.push(Instruction::new(0x0c60_0009, 0x0200_0000));
        assert_eq!(find_sub_line_strided_dmas(&words), [8]);
        assert!(issues(&words, false)[0].contains("rule 2"));
        words[7] = Instruction::fence();
        words[8] = Instruction::branch_eq(1, 1, 56);
        assert_eq!(fence_in_counted_loop(&words), Some((7, 8, 7)));
        assert!(issues(&words, false)[0].contains("rule 1"));
        words[7] = Instruction::dma_sync(0);
        assert_eq!(dma_sync_u0_in_counted_loop(&words), Some((7, 8, 7)));
        assert!(issues(&words, false)[0].contains("rule 4"));
    }

    #[test]
    fn unknown_scalar_writes_invalidate_the_address() {
        for op in [0x28, 0x30, 0x32, 0x34, 0x36, 0x50, 0x54, 0x56] {
            let words = [
                Instruction::movi(28, 0x10_0000),
                Instruction::new(op << 24 | 28, 0),
                Instruction::sram_region(3, 0, 0, 0, 28, 36),
            ];
            assert!(issues(&words, false)[0].contains("cannot prove SRAM_08"));
        }
    }

    #[test]
    fn loop_guard_matches_vm_on_forward_conditional_edges() {
        let words = [
            Instruction::movi(10, 2),
            Instruction::fence(),
            Instruction::branch_eq(10, 1, 32),
            Instruction::halt(),
            Instruction::branch_lt(1, 10, 8),
        ];
        assert_eq!(counted_loop_at(1, |i| words.get(i).copied()), Some((1, 4)));
        assert_eq!(fence_in_counted_loop(&words), Some((1, 4, 1)));
    }

    #[test]
    fn sram_uses_six_address_bits_and_tracks_alu_branches_and_constants() {
        let region = Instruction::sram_region(3, 0, 0, 2, 28, 36);
        let mut words = [
            Instruction::movi(1, 64),
            Instruction::movi(28, 0x10_0000),
            Instruction::branch_eq(0, 1, 40),
            Instruction::alu_imm(0, 28, 28, 64),
            region,
            Instruction::halt(),
        ];
        assert_eq!(region.sram_region_address_register(), 28);
        assert_eq!(find_unaligned_sram_regions(&words), [4]);
        assert_eq!(find_unprecedented_sram_regions(&words), [4]);
        assert!(issues(&words, false)[0].contains("rule 3"));

        words[2] = Instruction::branch_eq(1, 1, 32);
        assert!(find_unaligned_sram_regions(&words).is_empty());
        assert!(find_unprecedented_sram_regions(&words).is_empty());
        assert!(issues(&words, false).is_empty());
    }

    #[test]
    fn lifted_dma_rule_distinguishes_controller_kick_and_transfer() {
        let kick = Instruction::new(0x0c60_0009, 0x0200_0000);
        let words = [
            Instruction::movi(4, LOCAL_CORE_KICK_MMIO_BASE),
            Instruction::movi(8, 2),
            kick,
            Instruction::halt(),
        ];
        assert!(issues(&words, true).is_empty());
        assert!(issues(&words, false)[0].contains("rule 2"));
    }

    #[test]
    fn guarded_loop_can_jump_over_halt_or_padding() {
        for guarded in [Instruction::fence(), Instruction::dma_sync(0)] {
            let mut words = [
                Instruction::movi(10, 2),
                guarded,
                Instruction::branch(0, 40),
                Instruction::halt(),
                Instruction::zero_pad(),
                Instruction::branch_lt(1, 10, 8),
                Instruction::halt(),
            ];
            let edges = |words: &[Instruction]| counted_loop_at(1, |i| words.get(i).copied());
            assert_eq!(edges(&words), Some((1, 5)));
            assert_eq!(issues(&words, false).len(), 1);
            words[2] = Instruction::branch(0, 48);
            assert_eq!(edges(&words), None);
            assert!(issues(&words, false).is_empty());
        }
    }

    #[test]
    fn unresolved_region_at_loop_join_fails_validation() {
        let words = [
            Instruction::movi(10, 2),
            Instruction::movi(28, 0x10_0000),
            Instruction::sram_region(3, 0, 0, 0, 28, 36),
            Instruction::alu_imm(0, 28, 28, 64),
            Instruction::alu_imm(0, 11, 11, 1),
            Instruction::branch_lt(11, 10, 16),
            Instruction::halt(),
        ];
        assert!(issues(&words, false)[0].contains("cannot prove SRAM_08"));
    }

    fn controller_stream(body: &[Instruction]) -> Vec<Instruction> {
        let mut words = vec![
            Instruction::branch(0, 64),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::fence(),
        ];
        words.extend_from_slice(body);
        words
    }

    fn kick_word(val_reg: u8, dst_reg: u8) -> Instruction {
        Instruction::dma_2d(3, 0, 0, val_reg, 0, dst_reg, 0, 0, 0)
    }

    #[test]
    fn controller_start_and_done_barriers_require_all_four_local_kicks() {
        for done_wait in [
            Instruction::global_barrier(0, 0x0011, 0x03d0),
            Instruction::global_barrier(0, 0x0410, 0x03d0),
        ] {
            let mut body = Vec::new();
            for c in 0..4u8 {
                body.push(Instruction::movi(
                    11 + c,
                    LOCAL_CORE_KICK_MMIO_BASE + (u32::from(c) << 8),
                ));
            }
            body.push(Instruction::movi(10, 8));
            for c in 0..4u8 {
                body.push(kick_word(10, 11 + c));
                body.push(kick_word(1, 11 + c));
                body.push(kick_word(0, 11 + c));
            }
            body.push(Instruction::global_barrier(0, 0x0010, 0x03c8));
            body.push(done_wait);
            body.push(Instruction::halt());

            assert!(issues(&controller_stream(&body), true).is_empty());

            // Missing core 2 pulse-1 kick fails at both start and done barriers.
            let mut missing = body.clone();
            missing.retain(|&w| w != kick_word(1, 13));
            let errs = issues(&controller_stream(&missing), true);
            assert_eq!(errs.len(), 2, "{errs:?}");
            assert!(errs[0].contains("start") && errs[0].contains("hc2"));
            assert!(errs[1].contains("done") && errs[1].contains("hc2"));

            // Non-1 pulse value does not count as starting core 1.
            let mut non_one = body.clone();
            for w in &mut non_one {
                if *w == kick_word(1, 12) {
                    *w = kick_word(10, 12);
                }
            }
            let errs = issues(&controller_stream(&non_one), true);
            assert_eq!(errs.len(), 2, "{errs:?}");
            assert!(errs.iter().all(|e| e.contains("hc1")), "{errs:?}");

            // Wrong kick address for core 2 fails.
            let mut wrong_addr = body;
            wrong_addr[2] = Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x204);
            let errs = issues(&controller_stream(&wrong_addr), true);
            assert_eq!(errs.len(), 2, "{errs:?}");
            assert!(errs.iter().all(|e| e.contains("hc2")), "{errs:?}");
        }
    }

    #[test]
    fn controller_kick_check_abstains_on_unknown_address_or_value() {
        // Unknown kick address with pulse 1 must not trigger a false alarm.
        let unknown_addr = controller_stream(&[
            Instruction::new(0x2800_0000 | 11, 0),
            kick_word(1, 11),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::halt(),
        ]);
        assert!(issues(&unknown_addr, true).is_empty());

        // Loop incrementing r11 across the four kick registers widens r11 to unknown; no false alarm.
        let loop_kicks = controller_stream(&[
            Instruction::movi(10, 0),
            Instruction::movi(12, 4),
            Instruction::movi(11, LOCAL_CORE_KICK_MMIO_BASE),
            kick_word(1, 11),
            Instruction::alu_imm(0, 11, 11, LOCAL_CORE_STRIDE),
            Instruction::alu_imm(0, 10, 10, 1),
            Instruction::branch_lt(10, 12, (8 + 3) * 8),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::halt(),
        ]);
        assert!(issues(&loop_kicks, true).is_empty());

        // Known core 0 kick address with unknown pulse value abstains when cores 1..3 are kicked.
        let unknown_val = controller_stream(&[
            Instruction::movi(11, LOCAL_CORE_KICK_MMIO_BASE),
            Instruction::movi(12, LOCAL_CORE_KICK_MMIO_BASE + 0x100),
            Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x200),
            Instruction::movi(14, LOCAL_CORE_KICK_MMIO_BASE + 0x300),
            Instruction::new(0x2800_0000 | 10, 0),
            kick_word(10, 11),
            kick_word(1, 12),
            kick_word(1, 13),
            kick_word(1, 14),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::halt(),
        ]);
        assert!(issues(&unknown_val, true).is_empty());

        // Known WRONG address with unknown pulse value still cannot start core 0.
        let wrong_addr_unknown_val = controller_stream(&[
            Instruction::movi(11, 16),
            Instruction::movi(12, LOCAL_CORE_KICK_MMIO_BASE + 0x100),
            Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x200),
            Instruction::movi(14, LOCAL_CORE_KICK_MMIO_BASE + 0x300),
            Instruction::new(0x2800_0000 | 10, 0),
            kick_word(10, 11),
            kick_word(1, 12),
            kick_word(1, 13),
            kick_word(1, 14),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::halt(),
        ]);
        let errs = issues(&wrong_addr_unknown_val, true);
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(errs[0].contains("hc0"));

        // Unknown address with known pulse != 1 cannot start any core.
        let unknown_addr_pulse_8 = controller_stream(&[
            Instruction::movi(10, 8),
            Instruction::new(0x2800_0000 | 11, 0),
            kick_word(10, 11),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::halt(),
        ]);
        let errs = issues(&unknown_addr_pulse_8, true);
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(errs[0].contains("hc0") && errs[0].contains("hc3"));
    }

    #[test]
    fn controller_kick_check_catches_broadcast_loop_overwriting_r10_and_r11() {
        for count in [0u32, 1, 16] {
            let mut body = Vec::new();
            for c in 0..4u8 {
                body.push(Instruction::movi(
                    11 + c,
                    LOCAL_CORE_KICK_MMIO_BASE + (u32::from(c) << 8),
                ));
            }
            body.push(Instruction::movi(10, 8));
            // Faulty broadcast copy loop reusing r10 (counter) and r11 (limit).
            body.push(Instruction::movi(10, 0));
            body.push(Instruction::movi(11, count));
            let branch_idx = body.len();
            body.push(Instruction::branch(0, 0));
            let loop_start = 8 + body.len();
            body.push(Instruction::alu_add_imm(10, 10, 1));
            body.push(Instruction::branch_lt(10, 11, (loop_start * 8) as u32));
            let target = if count == 0 {
                (8 + body.len()) * 8
            } else {
                loop_start * 8
            };
            body[branch_idx] = Instruction::branch(0, target as u32);
            for c in 0..4u8 {
                body.push(kick_word(10, 11 + c));
                body.push(kick_word(1, 11 + c));
                body.push(kick_word(0, 11 + c));
            }
            body.push(Instruction::global_barrier(0, 0x0010, 0x03c8));
            body.push(Instruction::halt());

            let errs = issues(&controller_stream(&body), true);
            assert_eq!(errs.len(), 1, "count={count}: {errs:?}");
            assert!(
                errs[0].contains("hc0") && !errs[0].contains("hc1"),
                "count={count}: {errs:?}"
            );
        }
    }

    #[test]
    fn controller_kick_check_allows_warm_entry_reusing_cold_registers() {
        // Warm entry (word 0) jumps straight to word 13, reusing r11..r14 loaded on the cold path.
        let mut words = vec![
            Instruction::branch(0, 13 * 8),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::halt(),
            Instruction::fence(),
            Instruction::movi(11, LOCAL_CORE_KICK_MMIO_BASE),
            Instruction::movi(12, LOCAL_CORE_KICK_MMIO_BASE + 0x100),
            Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x200),
            Instruction::movi(14, LOCAL_CORE_KICK_MMIO_BASE + 0x300),
            Instruction::movi(10, 8),
            kick_word(1, 11),
            kick_word(1, 12),
            kick_word(1, 13),
            kick_word(1, 14),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::global_barrier(0, 0x0011, 0x03d0),
            Instruction::halt(),
        ];
        assert!(issues(&words, true).is_empty());
        let mut warm_only = Vec::new();
        validate_entry(&words, 0, Some(&[0; 64]), true, |_, msg| {
            warm_only.push(msg);
        });
        assert!(warm_only.is_empty(), "{warm_only:?}");

        // Cold path still catches a wrong address loaded there.
        words[10] = Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x204);
        let errs = issues(&words, true);
        assert_eq!(errs.len(), 2, "{errs:?}");
        assert!(errs.iter().all(|e| e.contains("hc2")), "{errs:?}");
    }

    #[test]
    fn controller_kick_check_abstains_after_unknown_register_writing_opcode() {
        for unknown_op in [
            Instruction::new(0x5100_0000 | 11, 0),
            Instruction::ctrl_77(11, 0),
            // Unknown opcode writing a non-dst field (e.g. dst_hi = 11).
            Instruction::new(0x5200_0000 | (11 << 6), 0),
        ] {
            let stream = controller_stream(&[
                Instruction::movi(11, 16),
                Instruction::movi(12, LOCAL_CORE_KICK_MMIO_BASE + 0x100),
                Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x200),
                Instruction::movi(14, LOCAL_CORE_KICK_MMIO_BASE + 0x300),
                unknown_op,
                kick_word(1, 11),
                kick_word(1, 12),
                kick_word(1, 13),
                kick_word(1, 14),
                Instruction::global_barrier(0, 0x0010, 0x03c8),
                Instruction::halt(),
            ]);
            assert!(issues(&stream, true).is_empty(), "op={unknown_op:?}");
        }
    }

    #[test]
    fn controller_kick_check_resumes_after_done_wait_following_an_unknown_opcode() {
        let stream = controller_stream(&[
            Instruction::new(0x5200_0000, 0),
            Instruction::movi(11, LOCAL_CORE_KICK_MMIO_BASE),
            kick_word(1, 11),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::global_barrier(0, 0x0011, 0x03d0),
            Instruction::movi(11, LOCAL_CORE_KICK_MMIO_BASE),
            kick_word(1, 11),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::halt(),
        ]);
        let errs = issues(&stream, true);
        assert_eq!(errs.len(), 1, "{errs:?}");
        assert!(errs[0].contains("start") && errs[0].contains("hc3"));
    }

    #[test]
    fn controller_kick_check_allows_stream_without_word7_entry() {
        // Straight-line standalone controller stream without an 8-word FF40 warm trampoline:
        // hc0..hc2 are started before word 7 and hc3 after word 7.
        let mut straight = vec![
            Instruction::movi(11, LOCAL_CORE_KICK_MMIO_BASE),
            Instruction::movi(12, LOCAL_CORE_KICK_MMIO_BASE + 0x100),
            Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x200),
            kick_word(1, 11),
            kick_word(1, 12),
            kick_word(1, 13),
            Instruction::nop_stall(),
            Instruction::movi(14, LOCAL_CORE_KICK_MMIO_BASE + 0x300),
            kick_word(1, 14),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::global_barrier(0, 0x0011, 0x03d0),
            Instruction::halt(),
        ];
        assert!(issues(&straight, true).is_empty());

        // Even a FENCE at word 7 is not a separate cold entry when word 0 falls through to it.
        let mut with_fence = straight.clone();
        with_fence.insert(7, Instruction::fence());
        assert!(issues(&with_fence, true).is_empty());

        // Missing a kick in such a stream is still caught from entry 0.
        straight[5] = Instruction::nop_stall();
        let errs = issues(&straight, true);
        assert_eq!(errs.len(), 2, "{errs:?}");
        assert!(errs[0].contains("start") && errs[0].contains("hc2"));
        assert!(errs[1].contains("done") && errs[1].contains("hc2"));
    }

    #[test]
    fn controller_kick_check_clears_started_cores_after_done_wait() {
        let mut two_rounds = vec![
            Instruction::movi(11, LOCAL_CORE_KICK_MMIO_BASE),
            Instruction::movi(12, LOCAL_CORE_KICK_MMIO_BASE + 0x100),
            Instruction::movi(13, LOCAL_CORE_KICK_MMIO_BASE + 0x200),
            Instruction::movi(14, LOCAL_CORE_KICK_MMIO_BASE + 0x300),
            // Round 1
            kick_word(1, 11),
            kick_word(1, 12),
            kick_word(1, 13),
            kick_word(1, 14),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::global_barrier(0, 0x0011, 0x03d0),
            // Round 2
            kick_word(1, 11),
            kick_word(1, 12),
            kick_word(1, 13),
            kick_word(1, 14),
            Instruction::global_barrier(0, 0x0010, 0x03c8),
            Instruction::global_barrier(0, 0x0011, 0x03d0),
            Instruction::halt(),
        ];
        assert!(issues(&controller_stream(&two_rounds), true).is_empty());

        // Dropping core 2's kick in round 2 must fail even though round 1 started all four.
        two_rounds[12] = Instruction::nop_stall();
        let errs = issues(&controller_stream(&two_rounds), true);
        assert_eq!(errs.len(), 2, "{errs:?}");
        assert!(errs[0].contains("start") && errs[0].contains("hc2"));
        assert!(errs[1].contains("done") && errs[1].contains("hc2"));
    }
}
