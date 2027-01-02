// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Structural relocation checks independent of the execution and scoreboard models.

use n40c_container::{
    BinBlob, BlobKind, Bundle, RlcGroup, RlcPatch, RlcTargetBlob, TARGET_ARCH_NPU40U_RB_USB,
    TailSection,
};
use std::collections::BTreeSet;

fn is_program(blob: &BinBlob) -> bool {
    matches!(blob.kind, BlobKind::Instructions | BlobKind::Bootstrap)
}

pub fn check_bundle(bundle: &Bundle, target: u32, version: u16) -> Result<(), String> {
    let usb = target == TARGET_ARCH_NPU40U_RB_USB;
    if usb
        && !matches!(bundle.cores.as_slice(), [core]
            if (core.core_id, core.cluster_id, core.mode_mask) == (1, 1, 0x20))
    {
        return Err("USB NPU stick USB requires exactly one Single core placement".into());
    }
    match (&bundle.tail, version) {
        (TailSection::V7Rlc(groups), 7) => {
            let programs = bundle
                .blobs
                .iter()
                .filter(|b| is_program(b))
                .collect::<Vec<_>>();
            for group in groups {
                if group.target_blobs.is_empty() && !group.patches.is_empty() {
                    return Err("relocation group specifies patches with no target program".into());
                }
                for target in &group.target_blobs {
                    let blob = target_program(&programs, target, usb)?;
                    check_sites(blob, &group.patches)?;
                }
            }
            if usb {
                for blob in programs {
                    let loc = blob.locs.first().ok_or("program with no placement")?;
                    let slot = if blob.kind == BlobKind::Bootstrap {
                        16
                    } else {
                        0
                    };
                    let matches = groups
                        .iter()
                        .flat_map(|g| &g.target_blobs)
                        .filter(|t| (t.blob_addr, t.blob_slot) == (loc.npu_addr, slot))
                        .count();
                    if matches != 1 {
                        return Err(format!(
                            "USB NPU stick USB needs one relocation group for slot {slot}"
                        ));
                    }
                }
            }
        }
        (TailSection::V8InbIvg { inb, ivg }, 8) => {
            for entry in inb {
                if !is_program(&entry.blob) {
                    return Err("INB entry does not contain a program".into());
                }
                check_sites(&entry.blob, &entry.patches)?;
            }
            for variant in ivg.iter().flat_map(|mode| &mode.variants) {
                if !inb
                    .iter()
                    .any(|entry| entry.variant_id == variant.variant_idx)
                {
                    return Err(format!(
                        "IVG references missing INB variant {}",
                        variant.variant_idx
                    ));
                }
            }
        }
        _ => return Err(format!("relocation tail does not match N40v{version}")),
    }
    for blob in bundle.blobs.iter().filter(|b| is_program(b)) {
        if blob.data.is_empty() || !blob.data.len().is_multiple_of(8) {
            return Err("unaligned or empty instruction stream".into());
        }
    }
    Ok(())
}

pub(crate) fn target_program<'a>(
    programs: &[&'a BinBlob],
    target: &RlcTargetBlob,
    usb: bool,
) -> Result<&'a BinBlob, String> {
    let mut matches = programs.iter().copied().filter(|blob| {
        blob.locs.iter().any(|loc| {
            loc.npu_addr == target.blob_addr
                && if usb {
                    loc.mode_mask == 0x20
                        && target.blob_slot
                            == if blob.kind == BlobKind::Bootstrap {
                                16
                            } else {
                                0
                            }
                } else {
                    target.blob_slot < 32
                        && (target.blob_slot & 15 == loc.mode_mask & 15
                            || (target.blob_slot == 0x14
                                && loc.mode_mask == 0x20
                                && blob.kind == BlobKind::Bootstrap))
                }
        })
    });
    match (matches.next(), matches.next()) {
        (Some(blob), None) => Ok(blob),
        _ => Err(format!(
            "malformed or ambiguous relocation slot {} at {:#x}",
            target.blob_slot, target.blob_addr
        )),
    }
}

pub(crate) fn program_group<'a>(bundle: &'a Bundle, blob: &BinBlob) -> Option<&'a RlcGroup> {
    let TailSection::V7Rlc(groups) = &bundle.tail else {
        return None;
    };
    let slot = if blob.kind == BlobKind::Bootstrap {
        16
    } else {
        0
    };
    groups.iter().find(|g| {
        g.target_blobs
            .iter()
            .any(|t| t.blob_slot == slot && blob.locs.iter().any(|loc| loc.npu_addr == t.blob_addr))
    })
}

fn check_sites(blob: &BinBlob, patches: &[RlcPatch]) -> Result<(), String> {
    if blob.data.is_empty() || !blob.data.len().is_multiple_of(8) {
        return Err("unaligned or empty instruction stream".into());
    }
    let mut sites = BTreeSet::new();
    for patch in patches {
        for (side, list) in [
            (0, &patch.movi_sites),
            (1, &patch.dma_load_sites),
            (2, &patch.dma_store_sites),
        ] {
            for &word in list {
                let bytes = blob
                    .data
                    .as_chunks::<8>()
                    .0
                    .get(word as usize)
                    .ok_or_else(|| format!("L{side} relocation word {word} is out of span"))?;
                if !sites.insert((side, word)) {
                    return Err(format!("duplicate L{side} relocation at word {word}"));
                }
                let inst = crate::Instruction::from_le_bytes(*bytes);
                let op = (inst.hi >> 24) as u8;
                let lo = inst.lo;
                let expected = match side {
                    0 => op == 0x20,
                    1 => op == 0x0c && (lo >> 8) & 15 == (patch.base_addr >> 32) as u32,
                    2 => op == 0x0c && lo & 15 == (patch.base_addr >> 32) as u32,
                    _ => unreachable!(),
                };
                if !expected {
                    return Err(format!(
                        "L{side} relocation at word {word} has wrong opcode or address side"
                    ));
                }
            }
        }
    }
    Ok(())
}
