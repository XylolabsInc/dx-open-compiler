// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Start-up, completion and program-loader code for PCIe NPU card cores, and the USB NPU stick forms.
//!
//! Every engine waits for credits before it runs: a self credit means "my previous operation is
//! done", and a credit from another engine means "your input is ready" or "a buffer is free".
//! After reset no engine holds any. The start-up code hands out exactly the credits a GEMM body
//! consumes first; the completion code collects the last ones and rings the doorbell.

use crate::isa::{
    DEP_AUX, DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG, DEP_MAC_OUT, DEP_MAC1,
    DEP_SFU, DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT, DEP_VEC, Instruction, SRAM_ACT_0A, SRAM_ACT_0B,
    SRAM_ACT_1A, SRAM_ACT_1B, SRAM_ACT_2A, SRAM_DONE_DOORBELL, SRAM_DUMMY_SCRATCH,
    SRAM_GLOBAL_IMEM_BASE, SRAM_IMEM_BASE,
};

/// Scoreboard bit of the cluster barrier (`0x70`) on a local core.
pub const DEP_CLUSTER_BARRIER: u16 = 0x0800;
/// `MAC_EXEC` flag that steps the engine without reading or writing data.
pub const MAC_FLAG_NO_OP: u8 = 0x20;

const CH_MAC_FEED: u8 = 0x9;
const CH_MAC_WEIGHT: u8 = 0x5;
const CH_MAC_OUT: u8 = 0x3;

/// Write all nine MAC rules. `feed` and `weight` are what the first step of each half waits for,
/// `weight_last` what the weight half's last step waits for, `out` what the output stage's first
/// step waits for, and `tell` who hears about the output stage's last step.
fn mac_rules(
    v: &mut Vec<Instruction>,
    (feed, weight, weight_last, out): (u16, u16, u16, u16),
    tell: u16,
) {
    let mut rule = |ch, first: u16, last: u16, own: u16, tell_last: u16| {
        v.push(Instruction::dep_first(ch, 0, own, first));
        v.push(Instruction::dep_mid(ch, 0, own, own));
        v.push(Instruction::dep_last(ch, 0, own | tell_last, last));
    };
    rule(CH_MAC_FEED, feed, DEP_MAC_ENG, DEP_MAC_ENG, 0);
    // The weight half's last step also tells the weight loader that a bank is free.
    rule(
        CH_MAC_WEIGHT,
        weight,
        weight_last,
        DEP_MAC_ENG,
        DEP_DMA_SYS_LOAD,
    );
    rule(CH_MAC_OUT, out, DEP_MAC_OUT, DEP_MAC_OUT, tell);
}

/// Hand out the credits a GEMM body needs, no fewer and no more. A missing credit stops the core;
/// a spare one lets an engine run ahead of its input.
///
/// The two halves of the MAC keep a fixed distance: the weights may run two steps ahead of the
/// activation feed, and the feed holds no spare "weights are ready" credit. A spare credit there
/// mis-pairs each activation step with the weight tile of the preceding step.
///
/// Each of the two no-op MACs frees one weight bank for double-buffering so weight loads can
/// overlap MAC execution rather than serializing behind it.
///
/// `in_cluster` makes the first load also wait for the cluster start barrier. VEC and SFU get no
/// credit here; a body that uses them starts with [`start_all_engines`].
pub fn start_engines(in_cluster: bool) -> Vec<Instruction> {
    let mut v = no_op_operands();
    v.extend(step_macs());
    v.extend(open_gate(in_cluster, 0));
    v
}

/// [`start_engines`] for bodies that also use VEC or SFU: gives those two engines their first
/// credit with a one-line copy and a one-line fill.
pub fn start_all_engines(in_cluster: bool) -> Vec<Instruction> {
    const R_COPY_FROM: u8 = 4;
    const R_COPY_TO: u8 = 5;
    const R_FILL: u8 = 7;
    let mut v = no_op_operands();
    v.extend(step_macs());
    v.extend([
        Instruction::movi(R_COPY_FROM, SRAM_ACT_0B),
        Instruction::movi(R_COPY_TO, SRAM_ACT_1B),
        Instruction::movi(R_FILL, SRAM_ACT_2A),
        Instruction::dep_first(0, 0, DEP_VEC | DEP_DMA_ACT_LOAD, 0),
        Instruction::vec_exec_10([0, 1, 1, R_COPY_FROM, R_COPY_TO, 1, 1, 0, 0, 0], 0),
        Instruction::dep_first(0, 0, DEP_SFU | DEP_DMA_ACT_LOAD, 0),
        Instruction::sfu_exec_10([0, 1, 1, 0, R_FILL, 0, 1, R_FILL, 1, 0], 0x10),
    ]);
    v.extend(open_gate(in_cluster, DEP_VEC | DEP_SFU));
    v
}

const R_STEP: u8 = 2;
const R_ROWS: u8 = 3;
/// Credits carry their source engine, so only a MAC can create the MAC ones.
const NO_OP_MAC: Instruction =
    Instruction::mac_exec_10([0, R_ROWS, 1, 0, 0, 0, 0, 0, R_STEP, 0], MAC_FLAG_NO_OP);

fn no_op_operands() -> Vec<Instruction> {
    vec![
        // Pointer registers a MAC uses for ports the body leaves idle.
        Instruction::movi(48, SRAM_DUMMY_SCRATCH),
        Instruction::movi(49, SRAM_DUMMY_SCRATCH),
        Instruction::movi(55, SRAM_DUMMY_SCRATCH),
        // Operands of the no-op MAC: valid addresses, two rows, one step.
        Instruction::movi(58, SRAM_ACT_0A),
        Instruction::movi(59, SRAM_ACT_1A),
        Instruction::movi_pair(60, 61, 128, 64),
        // r51 = 1: a normal step, not a replay of resident weights.
        Instruction::movi_pair(51, R_ROWS, 1, 2),
        Instruction::movi(R_STEP, 0x0100_0000),
    ]
}

/// Both no-op MACs, with the rules for each. The sync unit between loads and the MAC gets its own
/// credit in between.
fn step_macs() -> Vec<Instruction> {
    let mut v = Vec::new();
    // The feed's first step waits for the weights' first step, not the other way round.
    mac_rules(&mut v, (DEP_MAC1, 0, DEP_MAC_ENG, 0), 0);
    v.push(NO_OP_MAC);
    // Every rule is written again, so nothing depends on the hardware keeping the first set. Only
    // this MAC tells the MAC-to-store sync unit that it is done.
    let second = (DEP_MAC_ENG, DEP_MAC1, DEP_MAC_ENG, DEP_MAC_OUT);
    mac_rules(&mut v, second, DEP_SYNC_MAC_OUT);
    v.extend([
        Instruction::dep_first(0, 0, DEP_SYNC_ACT_MAC, 0),
        Instruction::dma_sync(3),
        NO_OP_MAC,
    ]);
    v
}

/// The MAC-to-store sync unit follows the MAC, then the first load may start.
fn open_gate(in_cluster: bool, also: u16) -> [Instruction; 4] {
    let mut gate = starts_first_load(in_cluster);
    gate.lo |= u32::from(also);
    [
        Instruction::dep_first(0, 0, DEP_SYNC_MAC_OUT | DEP_DMA_ACT_LOAD, DEP_MAC_OUT),
        Instruction::dma_sync(4),
        gate,
        Instruction::dma_sync(0),
    ]
}

/// Words 0 up to the common start-up of a USB NPU stick Single program. Word 0 is the entry of every
/// later call and word 7 the first one after the loader, which has already given the system unit
/// its credit.
pub fn open_npu40u_single() -> Vec<Instruction> {
    let own = |unit, bit| {
        [
            Instruction::dep_first(0, 0, bit, 0),
            Instruction::dma_sync(unit),
        ]
    };
    let mut v = vec![Instruction::nop_stall(); 8];
    v[7] = Instruction::fence();
    v.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    v.extend(own(5, DEP_DMA_STORE));
    v.extend(own(0, DEP_DMA_ACT_LOAD));
    let to_common = v.len();
    v.push(Instruction::nop_stall());
    v[6] = Instruction::branch(0, v.len() as u32 * 8);
    v.push(Instruction::movi(55, SRAM_DUMMY_SCRATCH));
    v.extend(own(1, DEP_DMA_SYS_LOAD));
    v.extend(own(5, DEP_DMA_STORE));
    v.extend(own(0, DEP_DMA_ACT_LOAD));
    v[to_common] = Instruction::branch(0, v.len() as u32 * 8);
    v
}

/// The end of the start-up of a USB NPU stick program, or the first word that doesn't belong there.
///
/// All published programs start with the same words, so a program is compared with them and not
/// judged by its credits: six padding words, a branch to the warm part and the fence of the loader.
/// The cold part may load parameters and tables. Both parts lead to more such loads or none, then
/// to the words of [`start_npu40u`].
pub fn npu40u_start(words: &[Instruction]) -> Result<usize, usize> {
    let credits = |unit, bit| {
        [
            Instruction::dep_first(0, 0, bit, 0),
            Instruction::dma_sync(unit),
        ]
    };
    let expect = |at: usize, wanted: &[Instruction]| {
        for (i, word) in wanted.iter().enumerate() {
            if words.get(at + i) != Some(word) {
                return Err(at + i);
            }
        }
        Ok(at + wanted.len())
    };
    // Constants for registers, and loads of parameters and tables by unit 1, each of which takes the
    // credit of the last one.
    let preparation = |at: usize, constants: &mut [u32; 64]| {
        let word = words.get(at)?;
        let (first, second) = ((word.hi >> 6 & 63) as usize, (word.hi & 63) as usize);
        let load = Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD);
        // Registers 0 and 1 are hardwired.
        match word.hi >> 6 {
            0x0080_0000 if second > 1 => constants[second] = word.lo,
            0x0090_0000..0x0090_0040 if first > 1 && second > 1 => {
                (constants[first], constants[second]) = (word.lo >> 16, word.lo & 0xffff);
            }
            _ if *word == load => {
                let dma = words.get(at + 1)?;
                let target = constants[(dma.lo >> 23 & 63) as usize];
                // From DDR to the memory of the core, and neither a sync nor the doorbell.
                let plain = dma.hi >> 21 == 0x0c20_0000 >> 21 && dma.lo & 0x0001_ffff == 0x0800;
                return (plain && [crate::SRAM_PARAM_BASE, crate::SRAM_LUT_BASE].contains(&target))
                    .then_some(2);
            }
            _ => return None,
        }
        Some(1)
    };
    let start = start_npu40u();
    let mut at = 8;
    let mut constants = [0; 64];
    while let Some(taken) = preparation(at, &mut constants) {
        at += taken;
    }
    at = expect(at, &credits(5, DEP_DMA_STORE))?;
    at = expect(at, &credits(0, DEP_DMA_ACT_LOAD))?;
    let common = at + 8;
    expect(at, &[Instruction::branch(0, common as u32 * 8)])?;
    let mut opening = [Instruction::nop_stall(); 8];
    opening[6] = Instruction::branch(0, (at as u32 + 1) * 8);
    opening[7] = Instruction::fence();
    expect(0, &opening)?;
    at = expect(at + 1, &[Instruction::movi(55, SRAM_DUMMY_SCRATCH)])?;
    at = expect(at, &credits(1, DEP_DMA_SYS_LOAD))?;
    at = expect(at, &credits(5, DEP_DMA_STORE))?;
    at = expect(at, &credits(0, DEP_DMA_ACT_LOAD))?;
    // A warm call never ran the cold part.
    let mut constants = [0; 64];
    while !words[at..].starts_with(&start) {
        // Where the start-up goes wrong, not where it begins.
        at += preparation(at, &mut constants).ok_or_else(|| {
            let known = words[..at].windows(4).rposition(|part| part == &start[..4]);
            known.map_or(at, |from| expect(from, &start).err().unwrap_or(at))
        })?;
    }
    Ok(at + start.len())
}

/// Releases the first activation load of a USB NPU stick program once every engine has started.
pub const NPU40U_FIRST_LOAD_GATE: Instruction = Instruction::dep_first(
    0,
    0,
    DEP_DMA_ACT_LOAD,
    DEP_VEC | DEP_SFU | DEP_DMA_ACT_LOAD | DEP_DMA_SYS_LOAD | DEP_AUX | DEP_SYNC_MAC_OUT,
);

/// Start every USB NPU stick engine. A MAC has one FIRST rule per channel here, where PCIe NPU card has a FIRST
/// and a LAST one, and the no-op MACs have no rows. The weights lead the feed by the credits that
/// the first weight rule waits for, so the feed never signals them.
pub fn start_npu40u() -> Vec<Instruction> {
    const R_STEP: u8 = 6;
    let no_op = Instruction::mac_exec_10([0, 0, 0, 0, 0, 0, 0, 0, R_STEP, 0], MAC_FLAG_NO_OP);
    let rule = |channel, signal, wait| Instruction::dep_first(channel, 0, signal, wait);
    let (feed, weight, out) = (0x0001, DEP_MAC1, DEP_MAC_OUT);
    let (act, sys) = (DEP_DMA_ACT_LOAD, DEP_DMA_SYS_LOAD);
    let (load_sync, mac_sync) = (DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT);
    vec![
        Instruction::movi(48, SRAM_DUMMY_SCRATCH),
        Instruction::movi(49, SRAM_DUMMY_SCRATCH),
        Instruction::movi(55, SRAM_DUMMY_SCRATCH),
        Instruction::movi(51, 1),
        rule(CH_MAC_WEIGHT, feed | weight | sys, 0),
        rule(CH_MAC_FEED, feed | sys, weight | load_sync),
        rule(CH_MAC_OUT, out | sys | mac_sync, 0),
        rule(0, feed | load_sync, 0),
        Instruction::dma_sync(3),
        rule(0, feed | weight | mac_sync, out),
        Instruction::dma_sync(4),
        Instruction::movi(R_STEP, 0x0100_0000),
        Instruction::movi(58, SRAM_ACT_0A),
        Instruction::movi(60, 2),
        Instruction::movi(59, SRAM_ACT_1A),
        Instruction::movi(61, 1),
        no_op,
        rule(CH_MAC_WEIGHT, feed | weight | sys, weight | mac_sync),
        rule(CH_MAC_FEED, feed | sys, feed | weight | mac_sync),
        rule(CH_MAC_OUT, out | sys | mac_sync, out),
        rule(0, act | mac_sync, out | mac_sync),
        Instruction::dma_sync(4),
        no_op,
        rule(0, act | DEP_AUX, 0),
        Instruction::vec_exec_10([0; 10], 0x10),
        rule(0, DEP_VEC | act, 0),
        Instruction::vec_exec_10([0; 10], 0x20),
        rule(0, DEP_SFU | act, 0),
        Instruction::sfu_exec_10([0; 10], 0),
        rule(0, act | sys, sys),
        Instruction::dma_sync(1),
        NPU40U_FIRST_LOAD_GATE,
        Instruction::dma_sync(0),
        Instruction::dep_last(CH_MAC_FEED, 0, DEP_MAC_ENG, DEP_MAC_ENG),
        Instruction::ctrl_77(45, 0),
        Instruction::ctrl_77(44, 1),
    ]
}

/// The dependency word that releases the first activation load: the engines are started, and in a
/// cluster program every core has reached the start barrier.
pub const fn starts_first_load(in_cluster: bool) -> Instruction {
    let barrier = if in_cluster { DEP_CLUSTER_BARRIER } else { 0 };
    Instruction::dep_first(0, 0, DEP_DMA_ACT_LOAD, DEP_SYNC_MAC_OUT | barrier)
}

/// Whether `w` is the gate of [`start_engines`]. A start-up that also starts VEC or SFU adds their
/// bits to the wait, and older streams may also wait for the load unit's own credit.
pub fn is_first_load_gate(w: Instruction, in_cluster: bool) -> bool {
    let gate = starts_first_load(in_cluster);
    let extra = u32::from(DEP_VEC | DEP_SFU | DEP_DMA_ACT_LOAD);
    w.hi == gate.hi && w.lo & !extra == gate.lo
}

/// Zero-length system-unit transfer to the address in `r`: a doorbell write.
const fn ring(r: u8) -> Instruction {
    Instruction::dma_xfer(0x20_0000, ((r as u32) << 23) | 0x0001_0800)
}

/// Wait for the last store, then ring the core's doorbell. The caller appends `FENCE` and `HALT`.
pub fn finish_single() -> Vec<Instruction> {
    const R_BELL: u8 = 2;
    vec![
        // r54 names the activation region of a transfer; keep the doorbell off the output slot.
        Instruction::movi(54, SRAM_DUMMY_SCRATCH),
        Instruction::movi(R_BELL, SRAM_DONE_DOORBELL),
        Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_STORE),
        Instruction::dma_sync(5),
        Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD | DEP_DMA_STORE),
        ring(R_BELL),
    ]
}

/// USB NPU stick Single completion. Drain the last store, return its credit, then ring once under
/// the system-load credit. Retire the doorbell under two instruction fences before halt.
pub fn finish_npu40u_single() -> Vec<Instruction> {
    npu40u_completion(2)
}

/// [`finish_npu40u_single`] with the doorbell's address in register `bell`.
pub(crate) fn npu40u_completion(bell: u8) -> Vec<Instruction> {
    let mut words = vec![
        Instruction::movi(54, SRAM_DUMMY_SCRATCH),
        Instruction::dep_first(0, 0, DEP_DMA_STORE | DEP_DMA_SYS_LOAD, DEP_DMA_STORE),
        Instruction::dma_sync(5),
        Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD | DEP_DMA_STORE),
        Instruction::movi(bell, SRAM_DONE_DOORBELL),
        ring(bell),
        Instruction::fence(),
        Instruction::fence(),
    ];
    words.extend([Instruction::halt(); 7]);
    words
}

/// Finish a local core of a cluster program: collect the last MAC output (when `after_mac`) and
/// the last store in one wait, ring, meet the global core at the barrier, and ring again.
pub fn finish_local(after_mac: bool) -> Vec<Instruction> {
    const R_BELL: u8 = 2;
    let mut v = vec![
        Instruction::movi(54, SRAM_DUMMY_SCRATCH),
        Instruction::movi(R_BELL, SRAM_DONE_DOORBELL),
    ];
    let mut last = DEP_DMA_SYS_LOAD | DEP_DMA_STORE;
    if after_mac {
        v.push(Instruction::dep_first(
            0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_SYNC_MAC_OUT,
        ));
        v.push(Instruction::dma_sync(4));
        last |= DEP_SYNC_MAC_OUT;
    }
    v.extend([
        Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_STORE),
        Instruction::dma_sync(5),
        Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD | DEP_CLUSTER_BARRIER, last),
        ring(R_BELL),
        Instruction::fence(),
        Instruction::global_barrier(0, 0x1840, 0x0840),
        Instruction::dep_first(
            0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_DMA_SYS_LOAD | DEP_CLUSTER_BARRIER,
        ),
        ring(R_BELL),
        Instruction::fence(),
    ]);
    v
}

/// The 128-byte program that copies a core's code from DDR into its instruction memory.
///
/// The copy overwrites this loader from word 0, so the fence sits at word 7: the next word the
/// core runs is word 8 of the new program, its cold entry. Until the new word 8 is visible the
/// core spins on the branch there. Relocation patches word 1 (address) and word 6 (transfer).
pub fn program_loader(ddr_offset: u32, len_bytes: usize, global_core: bool) -> [u8; 128] {
    const R_SRC: u8 = 2;
    const R_DST: u8 = 3;
    const R_LINE: u8 = 4;
    const R_LINES: u8 = 5;
    let pages = len_bytes.div_ceil(4096).clamp(1, u16::MAX as usize) as u16;
    let (imem, unit, own, dst_bank) = if global_core {
        (SRAM_GLOBAL_IMEM_BASE, 0, 0x0001, 1)
    } else {
        (SRAM_IMEM_BASE, 1, DEP_DMA_SYS_LOAD, 0)
    };
    let words = [
        Instruction::movi_pair(R_LINE, R_LINES, 4096, pages),
        Instruction::movi(R_SRC, ddr_offset),
        Instruction::movi(R_DST, imem),
        Instruction::dep_first(0, 0, own, 0),
        Instruction::nop_stall(),
        Instruction::nop_stall(),
        Instruction::dma_2d(
            unit, R_SRC, R_LINE, R_LINE, R_LINES, R_DST, R_LINE, 8, dst_bank,
        ),
        Instruction::fence(),
        Instruction::branch(0, 0x40),
    ];
    let mut out = [0u8; 128];
    for (slot, w) in out.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        *slot = w.to_le_bytes();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, VecDeque};

    #[test]
    fn a_npu40u_program_starts_with_the_published_words() {
        let load = [
            Instruction::movi(22, 0x0090_0000),
            Instruction::movi_pair(7, 6, 32, 4096),
            Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD),
            Instruction::dma_load_1d(26, 22, 7, 6),
        ];
        // As this compiler writes it, and with the loads where the published files have them.
        let ours = open_npu40u_single();
        let mut published = ours.clone();
        published.splice(9..9, load);
        published[6] = Instruction::branch(0, 18 * 8);
        published[17] = Instruction::branch(0, 25 * 8);
        for (opening, extra, cold) in [(&ours, &load[..], 0), (&published, &[][..], 4)] {
            let mut words = opening.clone();
            words.extend(extra);
            let common = opening.len()..words.len();
            words.extend(start_npu40u());
            let end = words.len();
            words.push(Instruction::halt());
            assert_eq!(npu40u_start(&words), Ok(end));
            // No bit of any other word may differ, and no word may be missing or there twice.
            for at in (0..end).filter(|at| !(8..9 + cold).contains(at) && !common.contains(at)) {
                for bit in 0..64 {
                    let mut wrong = words.clone();
                    if bit < 32 {
                        wrong[at].lo ^= 1 << bit;
                    } else {
                        wrong[at].hi ^= 1 << (bit - 32);
                    }
                    assert!(npu40u_start(&wrong).is_err(), "bit {bit} of word {at}");
                }
                let mut short = words.clone();
                short.remove(at);
                assert!(npu40u_start(&short).is_err(), "without word {at}");
                let mut double = words.clone();
                double.insert(at, words[at]);
                // The first word sets a register, and a copy of the last one comes after the end.
                let harmless = at == common.end || at == end - 1;
                assert_eq!(npu40u_start(&double).is_ok(), harmless, "word {at} twice");
            }
            for len in 0..end {
                assert!(npu40u_start(&words[..len]).is_err(), "{len} words");
            }
            // What may stand between the two parts.
            for word in [
                Instruction::movi(0, 1),
                Instruction::movi_pair(5, 1, 0, 0),
                Instruction::dma_sync(1),
                Instruction::dma_sync(2),
                Instruction::fence(),
                Instruction::halt(),
                Instruction::branch(0, 0),
                Instruction::branch_eq(0, 1, 0),
                Instruction::new(0x7000_0000, 0x0840_0840),
                Instruction::new(0x3002_402e, 0x0003_0103),
            ] {
                let mut wrong = words.clone();
                wrong.insert(common.end, word);
                assert_eq!(npu40u_start(&wrong), Err(common.end), "{word:?}");
            }
            // A load may not replace the program.
            for target in [0x0080_0000, 0x0081_0000, 0] {
                let mut over = words.clone();
                let mut again = load;
                again[0] = Instruction::movi(22, target);
                over.splice(common.end..common.end, again);
                assert_eq!(npu40u_start(&over), Err(common.end + 2), "{target:#x}");
            }
            // Nor may it rely on a register that only the cold part sets.
            let mut stale = words.clone();
            stale.splice(common.start..common.start, [load[2], load[3]]);
            assert_eq!(npu40u_start(&stale), Err(common.start));
            // The doorbell isn't a load.
            let mut early = words.clone();
            let doorbell = Instruction::new(0x0c20_0000, 0x0001_0800);
            early.splice(common.end..common.end, [load[2], doorbell]);
            assert_eq!(npu40u_start(&early), Err(common.end));
        }
    }

    const FEED: usize = 0;
    const WEIGHT: usize = 1;
    const OUT: usize = 2;

    /// Credits `(holder, source) -> count` once `words` has run, counting every step of a no-op
    /// MAC on its feed, weight and output side. Panics if a unit is left waiting.
    fn credits(words: &[Instruction], in_cluster: bool) -> BTreeMap<(usize, usize), i32> {
        // What the opening hands over: the own credits of `u=1` and `u=5`. The start-up gives
        // `u=0` its own.
        let mut have: BTreeMap<(usize, usize), i32> = [((6, 6), 1), ((10, 10), 1)].into();
        if in_cluster {
            have.extend([((5, 11), 1), ((11, 11), 1)]);
        }
        let mut queue: BTreeMap<usize, VecDeque<(u16, u16)>> = BTreeMap::new();
        let mut rules = [[(0u16, 0u16); 3]; 16];
        let mut next = (0, 0);
        let mut regs = [0u32; 64];
        regs[1] = 1;
        for w in words {
            let pair = ((w.lo >> 16) as u16, w.lo as u16);
            let channel = (w.hi >> 20) as usize & 15;
            match w.major_opcode() {
                0x20 => regs[w.hi as usize & 63] = w.lo,
                0x24 => {
                    regs[(w.hi >> 6) as usize & 63] = w.lo >> 16;
                    regs[w.hi as usize & 63] = w.lo & 0xffff;
                }
                op @ 4..=6 if channel > 0 => rules[channel][op as usize - 4] = pair,
                4 => next = pair,
                0x0c => {
                    let unit = [5, 6, 7, 8, 9, 10][(w.hi >> 21) as usize & 7];
                    queue.entry(unit).or_default().push_back(next);
                }
                0x10..=0x13 => {
                    let rows =
                        regs[((u64::from(w.hi) << 32 | u64::from(w.lo)) >> 48) as usize & 31];
                    for (channel, unit) in [(9, FEED), (5, WEIGHT), (3, OUT)] {
                        let [first, _, last] = rules[channel];
                        let steps = match rows {
                            0 => &[first][..],
                            2 => &[first, last],
                            _ => panic!("the no-op MAC takes a first and a last step"),
                        };
                        queue.entry(unit).or_default().extend(steps);
                    }
                }
                0x14..=0x17 if w.lo as u8 == 0x10 => queue.entry(7).or_default().push_back(next),
                0x14..=0x17 => queue.entry(3).or_default().push_back(next),
                0x18..=0x1b => queue.entry(4).or_default().push_back(next),
                _ => {}
            }
            loop {
                let ready = queue.iter().find_map(|(&unit, q)| {
                    let &(_, wait) = q.front()?;
                    let all = (0..14)
                        .filter(|b| wait >> b & 1 == 1)
                        .all(|b| have.get(&(unit, b)).copied().unwrap_or(0) > 0);
                    all.then_some(unit)
                });
                let Some(unit) = ready else { break };
                let (signal, wait) = queue.get_mut(&unit).unwrap().pop_front().unwrap();
                for b in (0..14).filter(|b| wait >> b & 1 == 1) {
                    *have.get_mut(&(unit, b)).unwrap() -= 1;
                }
                for b in (0..14).filter(|b| signal >> b & 1 == 1) {
                    *have.entry((b, unit)).or_default() += 1;
                }
            }
        }
        assert!(
            queue.values().all(VecDeque::is_empty),
            "a unit never got its credits"
        );
        have.retain(|_, n| *n != 0);
        have
    }

    #[test]
    fn bodies_start_with_exactly_the_credits_they_wait_for() {
        for in_cluster in [false, true] {
            for words in [start_engines(in_cluster), start_all_engines(in_cluster)] {
                let have = credits(&words, in_cluster);
                let count = |holder, source| have.get(&(holder, source)).copied().unwrap_or(0);
                // The weights lead the feed by two steps, and the feed holds nothing spare.
                assert_eq!(count(WEIGHT, FEED), 2);
                assert_eq!(count(FEED, WEIGHT), 0);
                for unit in [FEED, WEIGHT, OUT, 5, 6, 8, 9, 10] {
                    assert_eq!(count(unit, unit), 1, "unit {unit}");
                }
                // Both weight banks are free, so weights load while the MAC works.
                assert_eq!(count(6, WEIGHT), 2);
                // Nothing is left that would let the first load or the first MAC run early.
                for (holder, source) in [(5, 9), (5, 11), (FEED, 8), (OUT, 8), (9, OUT)] {
                    assert_eq!(count(holder, source), 0, "{holder} <- {source}");
                }
            }
        }
    }

    /// Words 31 to 73 of the four USB NPU stick files Vendor has published (one embedding model and
    /// three decoders). They differ in no bit.
    const PUBLISHED_NPU40U_START: [(u32, u32); 43] = [
        (0x2000_0037, 0x0060_0040),
        (0x0400_0000, 0x0040_0000),
        (0x0c20_0000, 0x0001_0000),
        (0x0400_0000, 0x0400_0000),
        (0x0ca0_0000, 0x0001_0000),
        (0x0400_0000, 0x0020_0000),
        (0x0c00_0000, 0x0001_0000),
        (0x2000_0030, 0x0060_0040),
        (0x2000_0031, 0x0060_0040),
        (0x2000_0037, 0x0060_0040),
        (0x2000_0033, 0x0000_0001),
        (0x0450_0000, 0x0043_0000),
        (0x0490_0000, 0x0041_0102),
        (0x0430_0000, 0x0244_0000),
        (0x0400_0000, 0x0101_0000),
        (0x0c60_0000, 0x0001_0000),
        (0x0400_0000, 0x0203_0004),
        (0x0c80_0000, 0x0001_0000),
        (0x2000_0006, 0x0100_0000),
        (0x2000_003a, 0x0000_0000),
        (0x2000_003c, 0x0000_0002),
        (0x2000_003b, 0x0010_0000),
        (0x2000_003d, 0x0000_0001),
        (0x1000_0000, 0x0000_c020),
        (0x0450_0000, 0x0043_0202),
        (0x0490_0000, 0x0041_0203),
        (0x0430_0000, 0x0244_0004),
        (0x0400_0000, 0x0220_0204),
        (0x0c80_0000, 0x0001_0000),
        (0x1000_0000, 0x0000_c020),
        (0x0400_0000, 0x00a0_0000),
        (0x1400_0000, 0x0000_0010),
        (0x0400_0000, 0x0028_0000),
        (0x1400_0000, 0x0000_0020),
        (0x0400_0000, 0x0030_0000),
        (0x1800_0000, 0x0000_0000),
        (0x0400_0000, 0x0060_0040),
        (0x0c20_0000, 0x0001_0000),
        (0x0400_0000, 0x0020_02f8),
        (0x0c00_0000, 0x0001_0000),
        (0x0690_0000, 0x0003_0003),
        (0x7700_002d, 0x0000_0000),
        (0x7700_002c, 0x0000_0001),
    ];

    #[test]
    fn npu40u_starts_like_the_published_files() {
        let words: Vec<_> = open_npu40u_single()
            .into_iter()
            .chain(start_npu40u())
            .collect();
        let jump = |at: usize| words[at].lo as usize / 8;
        let published = PUBLISHED_NPU40U_START.map(|(hi, lo)| Instruction { hi, lo });
        assert_eq!(words[jump(6)..], published);
        // The first call skips the warm part: its loader has given the system unit a credit.
        assert_eq!(jump(jump(6) - 1), jump(6) + 7);
        assert_eq!(words[7], Instruction::fence());
        assert!(words[..6].iter().all(|w| *w == Instruction::nop_stall()));
    }

    #[test]
    fn npu40u_engines_start_with_one_credit_each() {
        // The opening gives the activation load its own credit as well.
        let mut words = open_npu40u_single()[19..].to_vec();
        words.extend(&start_npu40u()[..33]);
        let have = credits(&words, false);
        let mut want = BTreeMap::from([((6, FEED), 2), ((6, WEIGHT), 2), ((6, OUT), 2)]);
        want.extend([FEED, WEIGHT, OUT, 3, 4, 5, 6, 7, 8, 9, 10].map(|unit| ((unit, unit), 1)));
        assert_eq!(have, want);
    }

    #[test]
    fn a_feed_that_does_not_wait_for_the_weights_is_caught() {
        // A spare feed credit: the feed's first step waits for nothing, mis-pairing activation and weight steps.
        let mut words = start_engines(false);
        let rule = Instruction::dep_first(CH_MAC_FEED, 0, DEP_MAC_ENG, DEP_MAC1);
        let at = words.iter().position(|w| *w == rule).unwrap();
        words[at] = Instruction::dep_first(CH_MAC_FEED, 0, DEP_MAC_ENG, 0);
        assert_eq!(credits(&words, false).get(&(FEED, WEIGHT)), Some(&1));
    }

    #[test]
    fn only_the_full_form_starts_vec_and_sfu() {
        let has = |words: &[Instruction], unit| credits(words, false).contains_key(&(unit, unit));
        for unit in [3, 4] {
            assert!(!has(&start_engines(false), unit));
            assert!(has(&start_all_engines(false), unit));
        }
        for words in [start_engines(true), start_all_engines(true)] {
            assert_eq!(
                words
                    .iter()
                    .filter(|w| is_first_load_gate(**w, true))
                    .count(),
                1
            );
            assert!(!words.iter().any(|w| is_first_load_gate(*w, false)));
        }
    }

    #[test]
    fn the_bell_waits_for_the_last_store() {
        let bell = |words: &[Instruction]| {
            let at = words
                .iter()
                .position(|w| w.major_opcode() == 0x0c && w.lo & 0x1_0800 == 0x1_0800)
                .unwrap();
            (words[at - 1].lo & 0xffff) as u16
        };
        let store = DEP_DMA_SYS_LOAD | DEP_DMA_STORE;
        assert_eq!(bell(&finish_single()), store);
        assert_eq!(bell(&finish_local(false)), store);
        assert_eq!(bell(&finish_local(true)), store | DEP_SYNC_MAC_OUT);
        for words in [finish_single(), finish_local(false), finish_local(true)] {
            assert_eq!(words[0], Instruction::movi(54, SRAM_DUMMY_SCRATCH));
        }
    }

    #[test]
    fn the_loader_ends_right_before_the_cold_entry() {
        for global_core in [false, true] {
            let words = crate::decode_stream(&program_loader(0x1000, 8193, global_core)).unwrap();
            // Relocation patches the address in word 1 and the transfer in word 6.
            assert_eq!(words[1].lo, 0x1000);
            assert_eq!(words[6].major_opcode(), 0x0c);
            assert_eq!(words[0].lo, 4096 << 16 | 3);
            assert_eq!(words[7], Instruction::fence());
            assert_eq!(words[8], Instruction::branch(0, 0x40));
        }
    }
}
