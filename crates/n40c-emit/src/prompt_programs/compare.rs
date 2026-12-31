// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Whether two versions of a program do the same.

use n40c_container::{BlobKind, InbEntry, N40File};
use n40c_isa::Instruction;
use n40c_sim::dma::{DmaDecoded, decode_dma_op};
use n40c_sim::vm::rule5::instruction_blobs_variant;

use super::{ensure, err, program_words};
use crate::Result;

/// Whether `entry` is the program of a local core. The cluster controller is the one that rings
/// the completion doorbell.
pub fn is_core_program(entry: &InbEntry) -> bool {
    entry.blob.kind == BlobKind::Instructions
        && !program_words(entry)
            .iter()
            .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801)
}

/// Demand four core programs, their controller and its loader for each of `clusters` clusters.
pub fn check_clusters(entries: &[&InbEntry], clusters: usize) -> Result<()> {
    ensure!(
        entries.len() == clusters * 6,
        "expected six programs per cluster, found {} for {clusters} clusters",
        entries.len()
    );
    for cluster in entries.chunks(6) {
        let (cores, rest) = cluster.split_at(4);
        ensure!(
            cores.iter().all(|e| is_core_program(e))
                && rest[0].blob.kind == BlobKind::Instructions
                && !is_core_program(rest[0])
                && rest[1].blob.kind == BlobKind::Bootstrap
                && cluster.iter().all(|e| e.blob.locs.len() == 1),
            "unexpected order of the programs of a cluster"
        );
        // The controller loads its cores in order, each from its own program.
        let loads: Vec<_> = cores
            .iter()
            .map(|core| {
                let addr = core.blob.locs[0].npu_addr;
                let mut patches = rest[0].patches.iter().filter(|p| p.base_addr == addr);
                match (patches.next(), patches.next()) {
                    (Some(p), None) if p.dma_load_sites.len() == 1 => Some(p.dma_load_sites[0]),
                    _ => None,
                }
            })
            .collect();
        ensure!(
            loads.iter().all(Option::is_some) && loads.is_sorted(),
            "a controller does not load the four programs of its cluster"
        );
    }
    Ok(())
}

/// Demand that a pack's program entries and the compiled ones have the same order, so that they
/// can be compared in pairs.
pub fn check_order(old: &[InbEntry], new: &[InbEntry]) -> Result<()> {
    let place = |e: &InbEntry| {
        let locs = e.blob.locs.iter();
        let locs = locs.map(|l| (l.core_id, l.cluster_id, l.mode_mask, l.mem_flags));
        (
            e.variant_id,
            e.blob.kind,
            is_core_program(e),
            locs.collect::<Vec<_>>(),
        )
    };
    ensure!(
        old.len() == new.len() && old.iter().zip(new).all(|(a, b)| place(a) == place(b)),
        "the pack's programs are divided over the cores in another way"
    );
    Ok(())
}

type Command = (Instruction, [u32; 64], usize);

/// Execute the scalar words of a core program from its cold or warm entry. Every other word comes
/// back in the order of issue, with the registers at that point and its position.
fn commands(words: &[Instruction], warm: bool) -> Result<Vec<Command>> {
    let mut out = Vec::new();
    visit_commands(words, warm, |command| {
        out.push(command);
        Ok(())
    })?;
    Ok(out)
}

fn visit_commands(
    words: &[Instruction],
    warm: bool,
    mut visit: impl FnMut(Command) -> Result<()>,
) -> Result<()> {
    let mut r = [0u32; 64];
    r[1] = 1;
    let mut pc = if warm { 0 } else { 8 };
    for _ in 0..4_000_000 {
        let at = pc;
        let word = *words
            .get(pc)
            .ok_or_else(|| err("a program runs off its end"))?;
        pc += 1;
        let (hi, lo) = (word.hi, word.lo);
        let (rd, rs) = ((hi & 63) as usize, ((hi >> 6) & 63) as usize);
        ensure!(
            !matches!(word.major_opcode(), 0x68..=0x6b) || lo.is_multiple_of(8),
            "word {at} jumps to an unaligned address"
        );
        match word.major_opcode() {
            0x20 => r[rd] = lo,
            0x24 => {
                r[rs] = lo >> 16;
                r[rd] = lo & 0xffff;
            }
            0x2e => r[rd] = r[(lo >> 26) as usize],
            0x48 if (hi >> 20) & 15 <= 1 => r[rd] = r[rs].wrapping_add(lo),
            0x68 if hi == 0x6800_0000 => pc = (lo / 8) as usize,
            0x6b => {
                if r[rs] < r[rd] {
                    pc = (lo / 8) as usize;
                }
            }
            0x2c | 0x48 | 0x49 | 0x4c | 0x4d | 0x68 | 0x6a => {
                return Err(err(format!(
                    "word {at} is a scalar word this check does not follow"
                )));
            }
            op => {
                visit((word, r, at))?;
                if op == 0x7c {
                    return Ok(());
                }
            }
        }
        r[0] = 0;
        r[1] = 1;
    }
    Err(err("a program does not end"))
}

/// Count the DDR bytes transferred on warm entry, including controller and worker streams.
/// No weights or activation values are needed to follow a GEMM's scalar schedule.
pub fn warm_ddr_bytes(n40: &N40File, variant: Option<u32>) -> Result<(u64, u64)> {
    let (mut reads, mut writes) = (0u64, 0u64);
    let mut blobs = instruction_blobs_variant(n40, variant).peekable();
    ensure!(blobs.peek().is_some(), "no instructions for this variant");
    for blob in blobs {
        let words = n40c_isa::decode_stream(&blob.data).map_err(err)?;
        let global = n40c_isa::silicon::is_controller(&words);
        visit_commands(&words, true, |(word, regs, pc)| {
            if word.major_opcode() != 0x0c {
                return Ok(());
            }
            let dma = decode_dma_op("GEMM", (pc * 8) as u32, word.hi, word.lo, &regs, global)
                .map_err(|e| err(e.to_string()))?;
            if let DmaDecoded::Transfer2d {
                chunk_len_reg,
                num_lines_reg,
                bank_src,
                bank_dst,
                ..
            } = dma
            {
                let bytes = (u64::from(regs[chunk_len_reg as usize])
                    * u64::from(regs[num_lines_reg as usize]))
                .checked_mul(blob.locs.len().max(1) as u64)
                .ok_or_else(|| err("DMA byte count overflows"))?;
                if bank_src >= 8 {
                    reads = reads
                        .checked_add(bytes)
                        .ok_or_else(|| err("DDR reads overflow"))?;
                }
                if bank_dst >= 8 {
                    writes = writes
                        .checked_add(bytes)
                        .ok_or_else(|| err("DDR writes overflow"))?;
                }
            }
            Ok(())
        })?;
    }
    Ok((reads, writes))
}

/// The words of `entry` with every data area moved to another address and DDR bank.
fn moved(entry: &InbEntry) -> Result<Vec<Instruction>> {
    let mut words = program_words(entry);
    let mut bases: Vec<_> = entry.patches.iter().map(|p| p.base_addr).collect();
    bases.sort_unstable();
    for patch in &entry.patches {
        let index = bases.partition_point(|&b| b < patch.base_addr) as u32;
        let bank = 8 + ((patch.base_addr >> 32) as u32 + 1) % 4;
        for &site in &patch.movi_sites {
            let word = words
                .get_mut(site as usize)
                .ok_or_else(|| err("patch out of range"))?;
            ensure!(word.major_opcode() == 0x20, "address patch on another word");
            word.lo = word.lo.wrapping_add((index + 1) << 24);
        }
        for (sites, shift) in [(&patch.dma_load_sites, 8), (&patch.dma_store_sites, 0)] {
            for &site in sites {
                let word = words
                    .get_mut(site as usize)
                    .ok_or_else(|| err("patch out of range"))?;
                ensure!(word.major_opcode() == 0x0c, "bank patch on another word");
                word.lo = word.lo & !(15 << shift) | bank << shift;
            }
        }
    }
    Ok(words)
}

/// Demand that both programs issue the same words with the same registers, cold and warm, where
/// they stand and after a relocation. Order and number of the register writes between two words
/// may differ, and so may r34 and r35 at the dependency and sync words, which read no register.
pub fn same_program(old: &InbEntry, new: &InbEntry) -> Result<()> {
    let bases = |e: &InbEntry| {
        let mut bases: Vec<_> = e.patches.iter().map(|p| p.base_addr).collect();
        bases.sort_unstable();
        bases
    };
    ensure!(
        bases(old) == bases(new),
        "the address patches start from other addresses"
    );
    for (place, a, b) in [
        ("in place", program_words(old), program_words(new)),
        ("relocated", moved(old)?, moved(new)?),
    ] {
        for (entry, warm) in [("cold", false), ("warm", true)] {
            let (a, b) = (commands(&a, warm)?, commands(&b, warm)?);
            let reads_none = |w: Instruction| {
                matches!(w.major_opcode(), 0x04..=0x06)
                    || w.major_opcode() == 0x0c
                        && w.hi & 0x001f_ffff == 0
                        && matches!(w.lo, 0x0001_0000 | 0x0001_0001)
            };
            let equal = |x: &Command, y: &Command| {
                x.0 == y.0
                    && (0..64).all(|i| x.1[i] == y.1[i] || matches!(i, 34 | 35) && reads_none(x.0))
            };
            if let Some((x, y)) = a.iter().zip(&b).find(|(x, y)| !equal(x, y)) {
                return Err(err(format!(
                    "{place}, {entry}: original word {} {:?}, compiled word {} {:?}, registers {}",
                    x.2,
                    x.0.decode(),
                    y.2,
                    y.0.decode(),
                    if x.1 == y.1 { "equal" } else { "differ" }
                )));
            }
            ensure!(
                a.len() == b.len(),
                "{place}, {entry}: {} words issued, compiled program {}",
                a.len(),
                b.len()
            );
        }
    }
    Ok(())
}
