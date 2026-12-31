// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Simulation-only single-tile USB NPU stick experiment. No shared-memory or weightGrid path.
//! The wire ID comes from USB NPU stick container headers.
use super::{MacProbeCfg, build_one_mac, quarter_params_64};
use crate::probes::PatchBuilder;
use n40c_container::{
    NPU40_DRAM_BASE_ADDR, MmaEntry, N40File, RlcPatch, TARGET_ARCH_NPU40U_RB_USB, TailSection,
};
use n40c_isa::{
    DEP_CH3_COMMIT_FLAG, DEP_DMA_SYS_LOAD, DEP_MAC_OUT, DEP_MAC0, DEP_MAC1, DEP_SYNC_ACT_MAC,
    DEP_SYNC_MAC_OUT, Instruction, MAC_WEIGHT_W4_FLAG, SRAM_DUMMY_SCRATCH, SRAM_LUT_BASE,
    SRAM_PARAM_BASE,
    startup::{open_npu40u_single, start_npu40u},
};
use n40c_quant::{pack_weights_npu40_int4_with_interleave, pack_weights_npu40_int8};
use serde_json::json;

#[derive(Clone, Copy, Debug)]
pub enum Kernel {
    LinearW8,
    Conv3x3W4,
}

/// Inputs are signed bytes, HWC. Weights are OIHW. Both widths use floor((acc + 2) / 4).
/// Fixed geometries keep a single live tile per buffer and never touch the cluster aperture.
pub fn emit(kernel: Kernel, weights: &[i8]) -> Result<N40File, &'static str> {
    let conv = matches!(kernel, Kernel::Conv3x3W4);
    let (name, side, taps) = if conv {
        ("conv", 4, 9)
    } else {
        ("linear", 1, 1)
    };
    if weights.len() != 64 * 64 * taps {
        return Err("wrong OIHW extent");
    }
    let packed = if conv {
        if weights.iter().any(|w| !(-8..=7).contains(w)) {
            return Err("weight outside signed W4");
        }
        pack_weights_npu40_int4_with_interleave(weights, 64, 64, 3, 3, false)
    } else {
        pack_weights_npu40_int8(weights, 64, 64, 1, 1, false)
    };
    let shape = [side, side, 64];
    let mut file = build_one_mac(
        MacProbeCfg {
            name,
            description: "USB NPU stick simulator only",
            diagnostic: false,
            in_hwc: shape,
            out_hwc: shape,
            input_i8: vec![],
            expected_i8: vec![],
            weights_blob: packed,
            w_line_bytes: if conv { 2048 } else { 4096 },
            w_lines: taps as u16,
            params_blob: quarter_params_64(),
            lut_blob: None,
            mac_reg4: if conv { 64 } else { 0 },
            mac_reg5: 64,
            mac_reg6: if conv { MAC_WEIGHT_W4_FLAG } else { 0 },
            mac_reg7: if conv { 0x0101_0101 } else { 0 },
            mac_reg8: if conv { 0x0202_0000 } else { 0 },
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0,
            mac_hw_override: None,
        },
        true,
    )
    .probe
    .n40;
    file.header.target_arch = TARGET_ARCH_NPU40U_RB_USB;
    file.header.compiler_major = env!("CARGO_PKG_VERSION_MAJOR").parse().unwrap();
    file.header.compiler_minor = env!("CARGO_PKG_VERSION_MINOR").parse().unwrap();
    file.header.compiler_patch = env!("CARGO_PKG_VERSION_PATCH").parse().unwrap();
    let mut meta = file.mma[0].decode_json().map_err(|_| "probe metadata")?;
    meta.as_object_mut()
        .ok_or("metadata shape")?
        .remove("n40c_sim");
    meta["provenance"]["targetDevice"] = json!("npu40u-rb-usb");
    meta["provenance"]["version"] = json!(env!("CARGO_PKG_VERSION"));
    meta["provenance"]["compile"]["config"]["inferenceScheme"] = json!("single");
    meta["sg1"]["programStatus"] = json!("experimental-simulator-only");
    file.mma[0] = MmaEntry::from_json(file.mma[0].schema_flags, &meta);
    let TailSection::V7Rlc(groups) = &mut file.bundles[0].tail else {
        return Err("expected v7");
    };
    groups[1].target_blobs[0].blob_slot = 0x10;
    file.recompute_checksums();
    Ok(file)
}

/// Opening and start-up of a program that loads parameters or a table first, each as
/// `(address, bytes)`.
pub(crate) fn emit_prologue(
    words: &mut Vec<Instruction>,
    patches: &mut PatchBuilder,
    params: Option<(u64, usize)>,
    table: Option<(u64, usize)>,
) {
    words.extend(open_npu40u_single());
    words.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    for (blob, place, source, target) in [
        (params, SRAM_PARAM_BASE, 26, 22),
        (table, SRAM_LUT_BASE, 27, 23),
    ] {
        let Some((address, bytes)) = blob else {
            continue;
        };
        let line = bytes.next_multiple_of(64).min(4096);
        words.push(Instruction::movi(target, place));
        patches.movi(address, words.len());
        words.extend([
            Instruction::movi(source, (address - NPU40_DRAM_BASE_ADDR) as u32),
            Instruction::movi_pair(7, 6, bytes.div_ceil(line) as u16, line as u16),
            Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD),
        ]);
        patches.dma_load(address, words.len());
        words.push(Instruction::dma_load_1d(source, target, 7, 6));
    }
    words.push(Instruction::movi(62, 0));
    words.extend(start_npu40u());
    words.push(Instruction::movi(5, 0));
}

/// Turn the rules an PCIe NPU card MAC takes per channel (FIRST, MID, LAST) into the single FIRST rule of a
/// USB NPU stick MAC, as in the files Vendor has published: it has the wait of the FIRST and the signal
/// of the LAST word. The feed no longer signals the weights, and they no longer wait for it.
/// A parameter reload between two passes gets a step of its own for each engine, as there: the load,
/// an empty system load, an empty activation load, and one more that frees the feed and the output
/// unit. The next feed rule waits for that last one too.
/// Flag 0x4_0000 of the output rule is set as there: in the rules that wait for the output unit and
/// the load sync and for nothing else. What it does is not known.
///
/// Branches and relocation sites follow the words they belong to.
pub(crate) fn single_step_rules(words: &mut Vec<Instruction>, patches: &mut [RlcPatch]) {
    let mut kept = Vec::with_capacity(words.len());
    // Where each old word is now. A deleted word stands for the next one that is kept.
    let mut place = Vec::with_capacity(words.len() + 1);
    let mut left = words.iter().copied().peekable();
    let mut in_body = false;
    let (mut reload, mut feed_waits) = (false, false);
    while let Some(word) = left.next() {
        place.push(kept.len() as u32);
        let channel = (word.hi >> 20 & 15) as u8;
        if in_body && word.hi == 0x0400_0000 {
            let (signal, wait) = ((word.lo >> 16) as u16, word.lo as u16);
            if signal == DEP_DMA_SYS_LOAD | DEP_SYNC_ACT_MAC
                && wait == DEP_DMA_SYS_LOAD | DEP_SYNC_MAC_OUT
            {
                reload = true;
                kept.push(Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, wait));
                continue;
            }
            if reload && wait == DEP_DMA_SYS_LOAD | DEP_SYNC_ACT_MAC {
                reload = false;
                kept.extend([
                    Instruction::dep_first(0, 0, wait, DEP_DMA_SYS_LOAD),
                    Instruction::dma_sync(1),
                    Instruction::dep_first(0, 0, DEP_SYNC_ACT_MAC, wait),
                ]);
                if signal != DEP_SYNC_ACT_MAC {
                    assert_eq!(signal, DEP_SYNC_ACT_MAC | DEP_MAC_OUT, "reload rule");
                    feed_waits = true;
                    kept.extend([
                        Instruction::dma_sync(3),
                        Instruction::dep_first(0, 0, signal | DEP_MAC0, DEP_SYNC_ACT_MAC),
                    ]);
                }
                continue;
            }
        }
        // The start-up has its final form. It ends with the LAST rule of the feed.
        if !in_body || word.major_opcode() != 4 || !matches!(channel, 3 | 5 | 9) {
            in_body |= word.major_opcode() == 6;
            kept.push(word);
            continue;
        }
        let mut last = None;
        while let Some(next) = left.next_if(|next| {
            matches!(next.major_opcode(), 5 | 6) && next.hi & 0xff_ffff == word.hi & 0xff_ffff
        }) {
            place.push(kept.len() as u32);
            last = Some(next);
        }
        let last = last.expect("a MAC rule without its LAST word");
        assert_eq!(last.major_opcode(), 6, "a MAC rule without its LAST word");
        let (mut signal, mut wait) = ((last.lo >> 16) as u16, word.lo as u16);
        match channel {
            9 => {
                signal &= !DEP_MAC1;
                if std::mem::take(&mut feed_waits) {
                    assert_eq!(wait & DEP_SYNC_ACT_MAC, 0, "the feed waits twice");
                    wait |= DEP_SYNC_ACT_MAC;
                }
            }
            5 => wait &= !DEP_MAC0,
            _ => {}
        }
        let later_pass = channel == 3 && wait == DEP_MAC_OUT | DEP_SYNC_ACT_MAC;
        let flags = if later_pass { DEP_CH3_COMMIT_FLAG } else { 0 };
        kept.push(Instruction::dep_first(channel, flags, signal, wait));
    }
    assert!(!reload && !feed_waits, "an unfinished parameter reload");
    place.push(kept.len() as u32);
    for word in &mut kept {
        let stall = *word == Instruction::nop_stall();
        if matches!(word.major_opcode(), 0x68 | 0x6a | 0x6b) && !stall {
            word.lo = place[word.lo as usize / 8] * 8;
        }
    }
    for patch in patches {
        for site in patch
            .movi_sites
            .iter_mut()
            .chain(&mut patch.dma_load_sites)
            .chain(&mut patch.dma_store_sites)
        {
            *site = place[*site as usize];
        }
    }
    while kept.last() == Some(&Instruction::zero_pad()) {
        kept.pop();
    }
    kept.resize(kept.len().next_multiple_of(8), Instruction::zero_pad());
    *words = kept;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_parameter_reload_takes_the_published_steps() {
        let first = |channel, signal, wait| Instruction::dep_first(channel, 0, signal, wait);
        let last = |channel, signal, wait| Instruction::dep_last(channel, 0, signal, wait);
        let (load, bump) = (
            Instruction::dma_load_1d(33, 34, 35, 36),
            Instruction::movi(7, 0x940),
        );
        let mut words = vec![
            last(9, 0x3, 0x3),
            first(0, 0x140, 0x240),
            load,
            bump,
            first(0, 0x104, 0x140),
            Instruction::dma_sync(3),
            first(9, 0x3, 0x3),
            last(9, 0x3, 0x3),
            first(9, 0x3, 0x3),
            last(9, 0x3, 0x3),
        ];
        single_step_rules(&mut words, &mut []);
        let want = [
            last(9, 0x3, 0x3),
            first(0, 0x40, 0x240),
            load,
            bump,
            first(0, 0x140, 0x40),
            Instruction::dma_sync(1),
            first(0, 0x100, 0x140),
            Instruction::dma_sync(3),
            first(0, 0x105, 0x100),
            Instruction::dma_sync(3),
            // Only the pass right after the reload waits for it.
            first(9, 0x1, 0x103),
            first(9, 0x1, 0x3),
        ];
        assert_eq!(words[..want.len()], want);
    }

    #[test]
    fn rules_shrink_and_everything_that_points_at_a_word_follows_it() {
        let rule = |word: fn(u8, u32, u16, u16) -> Instruction, channel, signal, wait| {
            word(channel, 0, signal, wait)
        };
        let (first, mid, last) = (
            Instruction::dep_first,
            Instruction::dep_mid,
            Instruction::dep_last,
        );
        let mut words = start_npu40u();
        let start = words.len();
        words.extend([
            // Loop entry on a rule, then a relocated word behind the deleted ones.
            rule(first, 9, 0x3, 0x103),
            rule(last, 9, 0x3, 0x3),
            rule(first, 5, 0x3, 0x43),
            rule(mid, 5, 0x3, 0x3),
            rule(last, 5, 0x43, 0x3),
            first(3, 0x4_0000, 0x4, 0xc104),
            last(3, 0x4_0000, 0x204, 0x4),
            rule(first, 3, 0x4, 0x104),
            rule(last, 3, 0x204, 0x4),
            Instruction::movi(46, 0x1000),
            Instruction::branch_lt(5, 6, start as u32 * 8),
            Instruction::halt(),
        ]);
        let mut patches = [RlcPatch {
            base_addr: 0,
            movi_sites: vec![start as u32 + 9],
            dma_load_sites: vec![],
            dma_store_sites: vec![],
        }];
        single_step_rules(&mut words, &mut patches);
        assert_eq!(words[..start], start_npu40u());
        assert_eq!(
            words[start..start + 7],
            [
                // The rules of the first body MAC in the published embedding file.
                rule(first, 9, 0x1, 0x103),
                rule(first, 5, 0x43, 0x42),
                rule(first, 3, 0x204, 0xc104),
                // Its second pass has this one.
                first(3, 0x4_0000, 0x204, 0x104),
                Instruction::movi(46, 0x1000),
                Instruction::branch_lt(5, 6, start as u32 * 8),
                Instruction::halt(),
            ]
        );
        assert_eq!(patches[0].movi_sites, [start as u32 + 4]);
        assert_eq!(words.len() % 8, 0);
    }
}
