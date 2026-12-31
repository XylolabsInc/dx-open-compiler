// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Address and relocation contract for the direct Single USB NPU stick simulator profile.

use std::{collections::BTreeMap, fmt, ops::Range};

use n40c_container::{
    NPU40_DRAM_BASE_ADDR, NPU40_IMEM_C0_LOCAL0, BlobKind, Bundle, RlcPatch,
    TARGET_ARCH_NPU40U_RB_USB,
};

use crate::{
    SRAM_DONE_DOORBELL, SRAM_IMEM_BASE, SRAM_LUT_BASE, SRAM_PARAM_BASE, SRAM_WEIGHT_B0,
    SRAM_WEIGHT_B1, decode_stream, encode_stream,
    ledger::{check_bundle, program_group},
    npu40u_trace::{Sites, check_transfers},
};

pub const NPU40U_DDR_BASE: u64 = NPU40_DRAM_BASE_ADDR;
pub const NPU40U_DDR_BYTES: u64 = 1 << 32;
pub const NPU40U_SHARED_BASE: u32 = 0x0900_0000;
pub const NPU40U_SHARED_BYTES: u32 = 1 << 20;
pub const NPU40U_LOCAL_SLOT_BYTES: u32 = 1 << 17;
pub const NPU40U_IMEM_BYTES: u32 = SRAM_DONE_DOORBELL - SRAM_IMEM_BASE;

/// Why the transfers of a program could not be checked to its end. The simulator runs neither kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    /// It does something that is wrong wherever it runs.
    Refused(String),
    /// It uses a form this tracer does not know, as large programs that load their code in parts
    /// do. Nothing is known about the transfers behind it.
    Unknown(String),
}

impl From<String> for Stop {
    fn from(message: String) -> Self {
        Self::Refused(message)
    }
}

impl From<&str> for Stop {
    fn from(message: &str) -> Self {
        Self::Refused(message.into())
    }
}

impl From<Stop> for String {
    fn from(stop: Stop) -> Self {
        stop.to_string()
    }
}

impl std::error::Error for Stop {}

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (Self::Refused(message) | Self::Unknown(message)) = self;
        f.write_str(message)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AddressSpace {
    Ddr,
    LocalData,
    Shared,
    Imem,
}

fn within(span: &Range<u64>, start: u32, len: u32) -> bool {
    span.start >= u64::from(start) && span.end <= u64::from(start) + u64::from(len)
}

/// Check the entire 2D span before executing the first transfer line.
pub fn checked_span(
    space: AddressSpace,
    start: u32,
    stride: u32,
    line_bytes: u32,
    lines: u32,
    ddr_bytes: u64,
) -> Result<Range<u64>, String> {
    if lines == 0 || line_bytes == 0 {
        return Err("DMA span has zero length or line count".into());
    }
    let base = u64::from(start);
    let end = base
        .checked_add(u64::from(lines - 1) * u64::from(stride))
        .and_then(|last| last.checked_add(u64::from(line_bytes)))
        .ok_or("DMA span arithmetic overflow")?;
    let span = base..end;
    let fits = match space {
        AddressSpace::Ddr => end <= ddr_bytes.min(NPU40U_DDR_BYTES),
        AddressSpace::Shared => within(&span, NPU40U_SHARED_BASE, NPU40U_SHARED_BYTES),
        AddressSpace::Imem => within(&span, SRAM_IMEM_BASE, NPU40U_IMEM_BYTES),
        AddressSpace::LocalData => {
            let act_or_scratch = [
                0, 0x10_0000, 0x20_0000, 0x30_0000, 0x40_0000, 0x50_0000, 0x60_0000,
            ];
            act_or_scratch
                .into_iter()
                .chain([
                    SRAM_PARAM_BASE,
                    SRAM_LUT_BASE,
                    SRAM_WEIGHT_B0,
                    SRAM_WEIGHT_B1,
                ])
                .any(|slot| within(&span, slot, NPU40U_LOCAL_SLOT_BYTES))
        }
    };
    fits.then_some(span)
        .ok_or_else(|| format!("{space:?} span [{base:#x}, {end:#x}) exceeds its aperture"))
}

/// Check the completion sequence of the simulator's direct USB NPU stick subset. This accounts for
/// the end of the body.
pub fn check_completion(words: &[crate::Instruction]) -> Result<(), String> {
    let end = words
        .iter()
        .rposition(|w| *w != crate::Instruction::zero_pad())
        .map_or(0, |last| last + 1);
    // Any free register may hold the doorbell's address: ours is r2, that of the published files r7.
    let complete =
        (2..48).any(|bell| words[..end].ends_with(&crate::startup::npu40u_completion(bell)));
    if !complete {
        return Err(
            "USB NPU stick completion requires a store drain, one doorbell, two fences and halt".into(),
        );
    }
    let bells = words
        .iter()
        .filter(|word| word.hi == 0x0c20_0000 && word.lo & 0x0001_0fff == 0x0001_0800)
        .count();
    if bells != 1 {
        return Err(format!(
            "USB NPU stick Single requires one completion doorbell, found {bells}"
        ));
    }
    Ok(())
}

fn shifted_ddr(addr: u64, len: u64, delta: i128, ddr_bytes: u64) -> Result<u64, String> {
    let offset = addr
        .checked_sub(NPU40U_DDR_BASE)
        .ok_or("non-DDR address")?;
    let shifted = i128::from(offset) + delta;
    if len == 0
        || shifted < 0
        || shifted + i128::from(len) > i128::from(ddr_bytes.min(NPU40U_DDR_BYTES))
    {
        return Err(format!(
            "DDR span at {addr:#x} ({len} B) exceeds the relocated grant"
        ));
    }
    Ok(NPU40U_DDR_BASE + shifted as u64)
}

/// Everything the simulator asks of a bundle before it runs it.
pub fn check_executable(bundle: &Bundle) -> Result<(), Stop> {
    for blob in &bundle.blobs {
        if blob.kind == BlobKind::Instructions {
            check_completion(&decode_stream(&blob.data).map_err(|e| e.to_string())?)?;
        }
    }
    relocate_bundle(bundle, 0, NPU40U_DDR_BYTES).map(drop)
}

/// Prepare every program before changing simulated memory. The grant is one virtual DDR bank.
/// Inspection of unsupported forms uses the structural ledger without this execution check.
pub fn relocate_bundle(
    bundle: &Bundle,
    delta: i128,
    ddr_bytes: u64,
) -> Result<BTreeMap<usize, Vec<u8>>, Stop> {
    check_bundle(bundle, TARGET_ARCH_NPU40U_RB_USB, 7)?;
    let mut programs = BTreeMap::new();
    let mut spans = Vec::new();
    let mut regions = Vec::new();
    for t in bundle.inputs.iter().chain(&bundle.outputs) {
        let len = t
            .padded_shape
            .into_iter()
            .try_fold(1u64, |a, b| a.checked_mul(u64::from(b)))
            .ok_or("tensor extent overflow")?;
        let loc = t.locs.first().ok_or("tensor has no placement")?;
        if t.locs.len() != 1 || (loc.core_id, loc.cluster_id, loc.mode_mask) != (1, 1, 0x20) {
            return Err("tensor does not have one USB NPU stick Single placement".into());
        }
        let start = shifted_ddr(loc.npu_addr, len, delta, ddr_bytes)?;
        spans.push((start..start + len, start + len, false));
    }
    for cache in &bundle.cad {
        let [loc] = cache.locs.as_slice() else {
            return Err("cache must have exactly one placement".into());
        };
        if (loc.core_id, loc.cluster_id, loc.mode_mask) != (1, 1, 0x20) {
            return Err("cache does not have a USB NPU stick Single placement".into());
        }
        let len = cache
            .byte_size
            .checked_mul(u64::from(cache.slots))
            .ok_or("cache size overflow")?;
        let start = shifted_ddr(loc.npu_addr, len, delta, ddr_bytes)?;
        spans.push((start..start + len, start + len, false));
    }
    let mut imem_count = 0;
    let mut body_count = 0;
    // What can't be checked. Everything else still has to be in order.
    let mut unknown = Vec::new();
    let mut shared = 0;
    for (idx, blob) in bundle.blobs.iter().enumerate() {
        let program = matches!(blob.kind, BlobKind::Instructions | BlobKind::Bootstrap);
        if blob.locs.is_empty() || program && blob.locs.len() != 1 {
            return Err("blob must have exactly one placement".into());
        }
        shared += usize::from(blob.locs.len() > 1);
        for loc in &blob.locs {
            if (loc.core_id, loc.cluster_id, loc.mode_mask) != (1, 1, 0x20) {
                return Err("blob does not have a USB NPU stick Single placement".into());
            }
            if blob.kind == BlobKind::Bootstrap {
                imem_count += 1;
                if loc.npu_addr != NPU40_IMEM_C0_LOCAL0 || blob.data.len() != 128 {
                    return Err("invalid USB NPU stick USB loader placement or size".into());
                }
                continue;
            }
            if let BlobKind::Unknown(_) = blob.kind {
                return Err("unsupported USB NPU stick USB payload kind".into());
            }
            let len = blob.data.len() as u64;
            let start = shifted_ddr(loc.npu_addr, len, delta, ddr_bytes)?;
            // Loaders copy whole pages, so a region of the body may go on to the end of its last page.
            let paged = blob.kind == BlobKind::Instructions && loc.npu_addr.is_multiple_of(4096);
            let reach = if paged {
                len.next_multiple_of(4096)
            } else {
                len
            };
            spans.push((
                start..start + len,
                start + reach,
                blob.kind == BlobKind::Instructions,
            ));
        }
        if program {
            body_count += usize::from(blob.kind == BlobKind::Instructions);
            let group = program_group(bundle, blob).ok_or("missing program relocation group")?;
            for region in &group.regions {
                if region.size != 0 {
                    let start = shifted_ddr(region.npu_addr, region.size, delta, ddr_bytes)?;
                    regions.push(start..start + region.size);
                }
            }
            let buffers = group
                .regions
                .iter()
                .filter(|region| region.size != 0)
                .map(|region| region.npu_addr..region.npu_addr + region.size)
                .collect();
            match relocate_stream(
                &blob.data,
                &group.patches,
                &buffers,
                body_place(bundle)?,
                blob.kind == BlobKind::Bootstrap,
                delta,
                ddr_bytes,
            ) {
                Ok(program) => drop(programs.insert(idx, program)),
                Err(Stop::Unknown(message)) => unknown.push(message),
                Err(refused) => return Err(refused),
            }
        }
    }
    spans.sort_by_key(|(span, ..)| span.start);
    if spans.windows(2).any(|pair| pair[0].0.end > pair[1].0.start) {
        return Err("overlapping USB NPU stick DDR blobs".into());
    }
    // The published files place equal tables at several addresses, and their regions may hold several
    // buffers or none. In a program that can be followed to its end, that would hide a transfer beyond
    // a buffer.
    let followed = unknown.is_empty();
    if followed && shared != 0 {
        return Err("blob must have exactly one placement".into());
    }
    let mut arenas = 0;
    for region in regions {
        let inside: Vec<_> = spans
            .iter()
            .filter(|(span, ..)| span.start < region.end && region.start < span.end)
            .collect();
        let one = matches!(&inside[..], [(span, reach, _)]
            if span.start <= region.start && region.end <= *reach);
        if !one && (followed || inside.iter().any(|(.., code)| *code)) {
            return Err("a relocation region has to lie in one buffer".into());
        }
        arenas += usize::from(!one);
    }
    if shared != 0 {
        unknown.push(format!("{shared} blobs have several placements"));
    }
    if arenas != 0 {
        unknown.push(format!(
            "{arenas} relocation regions are not one buffer each, and transfers are checked against \
             the region only"
        ));
    }
    if imem_count != 1 || body_count != 1 {
        return Err("USB NPU stick Single requires one body and one loader".into());
    }
    if unknown.is_empty() {
        Ok(programs)
    } else {
        Err(Stop::Unknown(unknown.join("; ")))
    }
}

/// Address and size of the body.
fn body_place(bundle: &Bundle) -> Result<(u64, u64), String> {
    let body = bundle
        .blobs
        .iter()
        .find(|blob| blob.kind == BlobKind::Instructions);
    body.and_then(|blob| Some((blob.locs.first()?.npu_addr, blob.data.len() as u64)))
        .ok_or_else(|| "USB NPU stick Single requires one body and one loader".into())
}

/// Buffers a patch base may address, as compile-time address ranges.
type Buffers = Vec<Range<u64>>;

/// Move one program by `delta` and prove that each of its DDR transfers stays in the buffer its
/// patch names. `body` is the address and size of the body.
fn relocate_stream(
    bytes: &[u8],
    patches: &[RlcPatch],
    buffers: &Buffers,
    (base, len): (u64, u64),
    loader: bool,
    delta: i128,
    ddr_bytes: u64,
) -> Result<Vec<u8>, Stop> {
    let mut words = decode_stream(bytes).map_err(|err| err.to_string())?;
    let mut sites = Sites::default();
    for patch in patches {
        shifted_ddr(patch.base_addr, 1, delta, ddr_bytes)?;
        for (map, list) in [
            (&mut sites.movi, &patch.movi_sites),
            (&mut sites.source, &patch.dma_load_sites),
            (&mut sites.destination, &patch.dma_store_sites),
        ] {
            map.extend(list.iter().map(|&word| (word as usize, patch.base_addr)));
        }
    }
    for (&index, &base) in &sites.movi {
        let word = words
            .get_mut(index)
            .filter(|word| word.major_opcode() == 0x20)
            .ok_or_else(|| format!("L0 word {index} is not an immediate load"))?;
        if word.hi & 63 <= 1 {
            return Err(format!("L0 patches hardwired register at word {index}").into());
        }
        let old = (base & !0xffff_ffff) | u64::from(word.lo);
        let addr = shifted_ddr(old, 1, delta, ddr_bytes)?;
        word.lo = u32::try_from(addr - NPU40U_DDR_BASE)
            .map_err(|_| "L0 offset narrows across the DDR bank")?;
    }
    let extent = |base: u64| {
        let buffer = buffers.iter().find(|buffer| buffer.contains(&base))?;
        let start = shifted_ddr(buffer.start, buffer.end - buffer.start, delta, ddr_bytes).ok()?;
        let start = start - NPU40U_DDR_BASE;
        Some(start..start + (buffer.end - buffer.start))
    };
    let start = shifted_ddr(base, len, delta, ddr_bytes)? - NPU40U_DDR_BASE;
    let body = (base, start..start + len);
    // Word 0 is the entry of the loader and of a repeated call. A body that has just been copied
    // is entered at its fence in word 7, or at word 8 when the fence of the loader still ran.
    let entries: &[usize] = if loader { &[0] } else { &[0, 7, 8] };
    let mut unknown = None;
    for &entry in entries {
        let at = |message| format!("from word {entry}: {message}");
        match check_transfers(&words, entry, loader, &body, &sites, extent) {
            Ok(()) => {}
            // A loader is short. It has no reason to use an operation nobody knows.
            Err(Stop::Unknown(message)) if !loader => unknown = unknown.or(Some(at(message))),
            Err(Stop::Refused(message) | Stop::Unknown(message)) => {
                return Err(Stop::Refused(at(message)));
            }
        }
    }
    match unknown {
        Some(message) => Err(Stop::Unknown(message)),
        None => Ok(encode_stream(&words)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Instruction, encode_stream};

    #[test]
    fn npu40u_completion_detects_missing_or_repeated_dependencies() {
        let tail = crate::startup::finish_npu40u_single();
        check_completion(&tail).unwrap();
        for index in [1, 2, 3, 5, 6, 7] {
            let mut missing = tail.clone();
            missing.remove(index);
            assert!(check_completion(&missing).is_err(), "missing word {index}");
            let mut duplicate = tail.clone();
            duplicate.insert(index + 1, tail[index]);
            assert!(
                check_completion(&duplicate).is_err(),
                "duplicate word {index}"
            );
        }
        // The published files keep the doorbell's address in r7. The ring has to use the register
        // that was loaded.
        let published = crate::startup::npu40u_completion(7);
        check_completion(&published).unwrap();
        check_completion(&crate::startup::npu40u_completion(47)).unwrap();
        for index in [4, 5] {
            let mut mixed = tail.clone();
            mixed[index] = published[index];
            assert!(check_completion(&mixed).is_err(), "mixed word {index}");
        }
        let mut duplicate_bell = vec![tail[5]];
        duplicate_bell.extend(&tail);
        assert!(check_completion(&duplicate_bell).is_err());
    }

    #[test]
    fn address_edges_cover_the_grant_holes_and_reserved_slots() {
        let checked = |space, start, len| checked_span(space, start, 0, len, 1, 4096);
        for (area, end) in [
            (AddressSpace::Ddr, 4096),
            (
                AddressSpace::Shared,
                NPU40U_SHARED_BASE + NPU40U_SHARED_BYTES,
            ),
            (AddressSpace::Imem, SRAM_DONE_DOORBELL),
            (
                AddressSpace::LocalData,
                SRAM_LUT_BASE + NPU40U_LOCAL_SLOT_BYTES,
            ),
            (
                AddressSpace::LocalData,
                SRAM_WEIGHT_B0 + NPU40U_LOCAL_SLOT_BYTES,
            ),
            (
                AddressSpace::LocalData,
                SRAM_WEIGHT_B1 + NPU40U_LOCAL_SLOT_BYTES,
            ),
        ] {
            assert!(checked(area, end - 1, 1).is_ok());
            assert!(checked(area, end - 1, 2).is_err());
        }
        for start in [
            0x0002_0000,
            SRAM_IMEM_BASE,
            SRAM_DONE_DOORBELL,
            NPU40U_SHARED_BASE,
        ] {
            assert!(checked(AddressSpace::LocalData, start, 1).is_err());
        }
        assert!(checked_span(AddressSpace::Ddr, u32::MAX, 1, 1, 2, NPU40U_DDR_BYTES).is_err());
        assert!(
            checked_span(
                AddressSpace::Ddr,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                NPU40U_DDR_BYTES
            )
            .is_err()
        );
    }

    fn relocate(
        data: &[u8],
        patches: &[RlcPatch],
        buffer: Range<u64>,
        delta: i128,
    ) -> Result<Vec<u8>, Stop> {
        // No patch of these tests names the body.
        let body = (BASE + 64, 64);
        let bank = NPU40U_DDR_BYTES;
        relocate_stream(data, patches, &vec![buffer], body, false, delta, bank)
    }

    const BASE: u64 = NPU40U_DDR_BASE;

    /// A body that sets `len` = r4, the destination r3 = 0 and `one line` = r1, runs `middle` and halts. `middle` starts
    /// at word 9. Both entries lead there.
    fn body(middle: &[Instruction]) -> Vec<Instruction> {
        let mut words = vec![Instruction::nop_stall(); 6];
        words.extend([
            Instruction::branch(0, 64),
            Instruction::fence(),
            Instruction::movi_pair(4, 3, 4096, 0),
        ]);
        words.extend(middle);
        words.push(Instruction::halt());
        words
    }

    fn load(reg: u8) -> Instruction {
        Instruction::dma_load_1d(reg, 3, 1, 4)
    }

    /// Check a loader that copies a body of 4 KiB from offset 0x1000. Its buffer has 34 pages.
    fn loader(words: &[[u32; 2]]) -> Result<(), Stop> {
        let mut data: Vec<u8> = words
            .iter()
            .flat_map(|&[hi, lo]| Instruction::new(hi, lo).to_le_bytes())
            .collect();
        data.resize(128, 0);
        let at = |op: u32| words.iter().position(|w| w[0] >> 24 == op).unwrap() as u32;
        let start = BASE + 0x1000;
        let buffer = start..start + 34 * 4096;
        let patch = RlcPatch {
            base_addr: start,
            movi_sites: vec![words.iter().position(|w| w[1] == 0x1000).unwrap() as u32],
            dma_load_sites: vec![at(0x0c)],
            dma_store_sites: vec![],
        };
        relocate_stream(
            &data,
            &[patch],
            &vec![buffer],
            (start, 4096),
            true,
            0,
            NPU40U_DDR_BYTES,
        )
        .map(drop)
    }

    #[test]
    fn a_loader_hands_over_at_the_word_that_the_body_expects() {
        let ours: Vec<[u32; 2]> = crate::startup::program_loader(0x1000, 4096, false)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| Instruction::from_le_bytes(*b))
            .map(|w| [w.hi, w.lo])
            .take(9)
            .collect();
        loader(&ours).unwrap();
        // The other order seen in public files: over word 8 to word 1, and back there after the copy.
        let around = [
            [0x6800_0000, 0x40],
            [0x2000_0008, 0x1000],
            [0x6800_0040, 0],
            [0x2400_0187, 0x1000_0001],
            [0x2000_0009, SRAM_IMEM_BASE],
            [0x0400_0000, 0x0040_0000],
            [0x0c24_0c30, 0xe48c_0800],
            [0x6c00_0000, 0],
            [0x6800_0000, 8],
        ];
        loader(&around).unwrap();

        let mut late = ours.clone();
        late.insert(6, [0x6800_0040, 0]);
        late[9][1] = 9 * 8;
        assert!(loader(&late).is_err(), "the copy ends inside the new body");
        let mut open = ours.clone();
        open[7] = [0x6800_0040, 0];
        assert!(loader(&open).is_err(), "no fence after the copy");
        let mut none = ours.clone();
        none[5] = [0x6800_0000, 5 * 8];
        assert!(loader(&none).is_err(), "the loader never copies");
        let mut part = ours.clone();
        part[0] = [0x2400_0105, 64 << 16 | 1];
        assert!(
            loader(&part).is_err(),
            "words 8 to 15 stay those of the loader"
        );
        let mut two = ours.clone();
        two[0] = [0x2400_0105, 4096 << 16 | 2];
        loader(&two).unwrap();
        two[0][1] = 4096 << 16 | 32;
        loader(&two).unwrap();
        two[0][1] = 4096 << 16 | 33;
        assert!(
            loader(&two).is_err(),
            "more than program memory and its doorbell page"
        );
        two[0][1] = 4096 << 16 | 2;
        let r2 = Instruction::dma_2d(1, 2, 4, 4, 5, 3, 2, 8, 0);
        two[6] = [r2.hi, r2.lo];
        assert!(loader(&two).is_err(), "a stride that moves with the body");
        let mut elsewhere = ours;
        elsewhere[2][1] = SRAM_LUT_BASE;
        assert!(loader(&elsewhere).is_err(), "the copy misses word 0");
    }

    #[test]
    fn every_entry_of_the_body_is_followed() {
        let mut words = vec![Instruction::halt()];
        words.resize(7, Instruction::nop_stall());
        // Word 7 leaves at once. A core that enters at word 8 loads past the buffer.
        words.extend([
            Instruction::halt(),
            Instruction::movi(10, 0),
            Instruction::movi_pair(4, 3, 8192, 0),
            load(10),
            Instruction::halt(),
        ]);
        let patch = RlcPatch {
            base_addr: BASE,
            movi_sites: vec![8],
            dma_load_sites: vec![10],
            dma_store_sites: vec![],
        };
        assert!(relocate(&encode_stream(&words), &[patch], BASE..BASE + 4096, 0).is_err());
    }

    #[test]
    fn a_body_does_not_load_code() {
        let program = |to: u32| {
            [
                Instruction::movi(10, 0),
                Instruction::movi(3, to),
                Instruction::alu_add_imm(3, 3, 128),
                load(10),
            ]
        };
        let run = |to| moved(&program(to), &[9], &[12], (0, 4096), 0);
        assert!(run(SRAM_PARAM_BASE).is_ok());
        assert!(run(SRAM_IMEM_BASE).is_err());
        assert!(run(SRAM_IMEM_BASE - 4096).is_err(), "the end reaches it");
        assert!(
            run(SRAM_DONE_DOORBELL - 128).is_err(),
            "data is no doorbell"
        );

        // Two lines whose second one starts at `from + step`.
        let lines = |from, step| {
            let program = [
                Instruction::movi(10, 0),
                Instruction::movi(3, from),
                Instruction::movi(6, step),
                Instruction::movi(5, 2),
                Instruction::dma_2d(1, 10, 4, 4, 5, 3, 6, 8, 0),
            ];
            moved(&program, &[9], &[13], (0, 8192), 0)
        };
        assert!(lines(SRAM_PARAM_BASE, 4096).is_ok());
        assert!(lines(0x0090_0000, 0u32.wrapping_sub(0x0010_0000)).is_err());
    }

    #[test]
    fn a_program_that_loads_its_next_part_is_followed_up_to_there() {
        // Where the published files put it: 64 lines or more behind the first 64 KiB.
        let run = |code: u64, to, then| {
            let program = [
                Instruction::movi(10, 0),
                Instruction::movi(3, to),
                load(10),
                then,
            ];
            let patch = RlcPatch {
                base_addr: BASE,
                movi_sites: vec![9],
                dma_load_sites: vec![11],
                dma_store_sites: vec![],
            };
            let data = encode_stream(&body(&program));
            let buffer = BASE..BASE + 4096;
            let place = (code, 4096);
            relocate_stream(
                &data,
                &[patch],
                &vec![buffer],
                place,
                false,
                0,
                NPU40U_DDR_BYTES,
            )
        };
        let next = SRAM_IMEM_BASE + 0x1_0000;
        let halt = Instruction::halt();
        assert!(matches!(run(BASE, next, halt), Err(Stop::Unknown(_))));
        // Not from the body, or over the doorbell.
        assert!(matches!(
            run(BASE + 4096, next, halt),
            Err(Stop::Refused(_))
        ));
        let bell = SRAM_DONE_DOORBELL - 128;
        assert!(matches!(run(BASE, bell, halt), Err(Stop::Refused(_))));
        // An operation without a known meaning ends the check as well, but no error before it does.
        let odd = Instruction::new(0x3002_402e, 0x0003_0103);
        assert!(matches!(
            run(BASE, SRAM_LUT_BASE, odd),
            Err(Stop::Unknown(_))
        ));
        assert!(run(BASE, 0, halt).is_ok());
    }

    #[test]
    fn an_unknown_operation_hides_no_later_fault() {
        let run = |words: &[Instruction], loader| {
            let place = (BASE, 4096);
            let data = encode_stream(words);
            relocate_stream(&data, &[], &vec![], place, loader, 0, NPU40U_DDR_BYTES)
        };
        // Word 6 goes around the cold part, and what both share has an operation nobody knows.
        let odd = Instruction::new(0x3002_402e, 0x0003_0103);
        let mut words = vec![Instruction::movi(5, 0); 6];
        words.extend([
            Instruction::new(0x6800_0000, 10 * 8),
            Instruction::fence(),
            Instruction::movi(5, 0),
            Instruction::movi(5, 0),
            odd,
        ]);
        assert!(matches!(run(&words, false), Err(Stop::Unknown(_))));
        // The cold part ends in padding.
        words[8] = Instruction::zero_pad();
        assert!(matches!(run(&words, false), Err(Stop::Refused(_))));
        // A loader has to be known in full, and so has the form of a branch.
        assert!(matches!(run(&[odd; 16], true), Err(Stop::Refused(_))));
        words[8] = Instruction::new(0x6800_0040, 8);
        assert!(matches!(run(&words, false), Err(Stop::Refused(_))));
    }

    #[test]
    fn a_program_that_passes_passes_at_every_address() {
        // Fine at offset 0. From 2 GiB on, r11 wraps and the branch goes the other way.
        let program = [
            Instruction::movi(10, 0),
            Instruction::movi(11, 0),
            Instruction::alu_add_imm(11, 11, 1 << 30),
            Instruction::alu_add_imm(11, 11, 1 << 30),
            Instruction::branch_lt(11, 10, 15 * 8),
            Instruction::halt(),
            Instruction::alu_add_imm(10, 10, 4096),
            load(10),
        ];
        assert!(moved(&program, &[9, 10], &[16], (0, 4096), 0).is_err());
    }

    #[test]
    fn a_pointer_that_wraps_decides_no_branch() {
        // The core sees r11 come back to 0, equal to r10. Then it loads past the buffer.
        let wraps = [
            Instruction::movi(10, 0),
            Instruction::movi(11, 0),
            Instruction::movi(12, 1 << 31),
            Instruction::alu_reg_4c(0, 11, 11, 12),
            Instruction::alu_reg_4c(0, 11, 11, 12),
            Instruction::branch_eq(10, 11, 16 * 8),
            Instruction::halt(),
            Instruction::alu_add_imm(10, 10, 4096),
            load(10),
        ];
        assert!(moved(&wraps, &[9, 10], &[17], (0, 4096), 0).is_err());
        // Below zero, the core compares a large unsigned number.
        let below = [
            Instruction::movi(10, 0),
            Instruction::movi(11, 0),
            Instruction::alu_add_imm(11, 11, 0xffff_f000),
            Instruction::branch_lt(11, 10, 15 * 8),
            Instruction::alu_add_imm(10, 10, 4096),
            load(10),
        ];
        assert!(moved(&below, &[9, 10], &[14], (0, 4096), 0).is_err());
    }

    /// Relocate `body(middle)` with one buffer at `start` of `size` bytes.
    fn moved(
        middle: &[Instruction],
        movi: &[u32],
        loads: &[u32],
        (start, size): (u64, u64),
        delta: i128,
    ) -> Result<Vec<u8>, Stop> {
        let patch = RlcPatch {
            base_addr: BASE + start,
            movi_sites: movi.to_vec(),
            dma_load_sites: loads.to_vec(),
            dma_store_sites: vec![],
        };
        let data = encode_stream(&body(middle));
        relocate(&data, &[patch], BASE + start..BASE + start + size, delta)
    }

    #[test]
    fn a_pointer_step_past_the_bank_or_the_buffer_is_refused() {
        // Three loads of 4 KiB, r10 stepping by 4 KiB.
        let three = |start: u32| {
            [
                Instruction::movi(10, start),
                Instruction::movi(20, 0),
                Instruction::movi(21, 3),
                load(10),
                Instruction::alu_add_imm(10, 10, 4096),
                Instruction::alu_add_imm(20, 20, 1),
                Instruction::branch_lt(20, 21, 12 * 8),
            ]
        };
        let run = |start: u32, size, delta| {
            moved(&three(start), &[9], &[12], (u64::from(start), size), delta)
        };
        assert!(run(0, 3 * 4096, 0).is_ok());
        // The last placement that fits ends exactly at the end of the bank.
        let top = i128::from(NPU40U_DDR_BYTES) - 3 * 4096;
        assert!(run(0, 3 * 4096, top).is_ok());
        assert!(run(0, 3 * 4096, top + 1).is_err());
        assert!(
            run(0xffff_e000, 2 * 4096, 0).is_err(),
            "third load wraps to offset 0"
        );
        assert!(run(0, 2 * 4096, 0).is_err(), "third load leaves the buffer");
    }

    #[test]
    fn a_double_move_carries_both_registers() {
        let program = |used| {
            [
                Instruction::movi(10, 0),
                Instruction::movi(11, 64),
                Instruction::mov_pair(12, 10, 13, 11),
                load(used),
            ]
        };
        assert!(moved(&program(12), &[9], &[12], (0, 4096), 0).is_ok());
        assert!(moved(&program(13), &[9], &[12], (0, 4096), 0).is_err());
    }

    #[test]
    fn branches_decide_which_address_is_loaded() {
        let program = [
            Instruction::movi(10, 0),
            Instruction::branch(0, 12 * 8),
            Instruction::movi(10, 0),
            load(10),
        ];
        assert!(moved(&program, &[9], &[12], (0, 4096), 0).is_ok());
        assert!(
            moved(&program, &[11], &[12], (0, 4096), 0).is_err(),
            "the patched word is never executed"
        );
        let unknown = [
            Instruction::movi(10, 0),
            Instruction::branch_lt(30, 1, 12 * 8),
            Instruction::movi(10, 0),
            load(10),
        ];
        assert!(moved(&unknown, &[9, 11], &[12], (0, 4096), 0).is_err());
    }
}
