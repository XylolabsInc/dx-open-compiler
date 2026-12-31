// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

//! Batched one-window PCIe NPU card SFU/VEC forms for the USB NPU stick functional simulator.

use n40c_container::{
    NPU40_DRAM_BASE_ADDR, BinBlob, BlobKind, N40File, TailSection, TargetProfile,
};
use n40c_isa::{
    DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_SFU, DEP_SRAM_REGION, Instruction, SRAM_ACT_1A,
    SRAM_ACT_2A,
    isa::DEP_AUX,
    npu40u::{NPU40U_DDR_BYTES, NPU40U_LOCAL_SLOT_BYTES, relocate_bundle},
    startup::finish_npu40u_single,
};

use crate::{
    offload::{BINARY_RECORD_LINES, BinaryLane, F3Table, SFU_E0, binary_record},
    probes::{PatchBuilder, ProbeArena, build_probe_n40, identity_sim_plan, single_loc},
    probes_p2::npu40u::emit_prologue,
};

pub enum Window<'a> {
    /// P2-14, one 64-lane split-plane unary operation.
    Unary(&'a F3Table),
    /// One-row E0 weighted sum with split planes. Y is in-place at the destination.
    WeightedSum(&'a [[BinaryLane; 64]]),
    /// P2-08b, 5×2×64 to 2×2×64, signed max over vertical windows [0,2] and [2,4].
    MaxPool,
}

pub fn compile(window: Window<'_>, blocks: usize) -> Result<N40File, String> {
    // Keep one control loop and one pair of local windows across the raw DDR tensors.
    if !(1..=4096).contains(&blocks) {
        return Err("USB NPU stick math expects 1–4096 blocks".into());
    }
    let (name, engine, in_bytes, out_bytes, mut lut) = match window {
        Window::Unary(table) => (table.function.name(), DEP_SFU, 128, 128, table.record()),
        Window::WeightedSum(lanes) => {
            if lanes.len() != blocks
                || blocks * BINARY_RECORD_LINES * 64 > NPU40U_LOCAL_SLOT_BYTES as usize
            {
                return Err("USB NPU stick E0 coefficient panels exceed one LUT slot".into());
            }
            let mut record = Vec::with_capacity(blocks * BINARY_RECORD_LINES * 64);
            for block in lanes {
                record.extend_from_slice(binary_record(block)?.as_flattened());
            }
            ("weighted-sum", DEP_SFU, 256, 128, record)
        }
        // Vector operations with flags below 0x20 run on a unit of their own here.
        Window::MaxPool => ("max-pool", DEP_AUX, 640, 256, Vec::new()),
    };
    let mut arena = ProbeArena::new();
    let in_addr = arena.alloc(blocks * in_bytes, 4096, 1);
    let out_addr = arena.alloc(blocks * out_bytes, 4096, 2);
    let mut blobs = Vec::new();
    let lut_ref = if lut.is_empty() {
        None
    } else {
        let line = lut.len().min(4096);
        lut.resize(lut.len().div_ceil(line) * line, 0);
        let length = lut.len();
        let addr = arena.alloc(length, 4096, 6);
        blobs.push(BinBlob::new(BlobKind::Lut, vec![single_loc(addr)], lut));
        Some((addr, length))
    };
    let mut words = Vec::new();
    let mut patches = PatchBuilder::default();
    emit_prologue(&mut words, &mut patches, None, lut_ref);

    const X: u8 = 28;
    const DEST: u8 = 29;
    const LUT: u8 = 24;
    const IN: u8 = 46;
    const OUT: u8 = 47;
    const Y_IN: u8 = 43;
    const LEFT: u8 = 10;
    const X_LEN: u8 = 41;
    const OUT_LEN: u8 = 42;
    const LOAD: u8 = 35;
    const STORE: u8 = 37;
    const ENGINE: u8 = 44;
    let weighted = matches!(window, Window::WeightedSum(_));
    let x_bytes = if weighted { in_bytes / 2 } else { in_bytes } as u32;
    let y_bytes = out_bytes as u32;
    words.extend([
        Instruction::movi(X, SRAM_ACT_2A),
        Instruction::movi(DEST, SRAM_ACT_1A),
        Instruction::movi(X_LEN, x_bytes),
        Instruction::movi(OUT_LEN, y_bytes),
        Instruction::movi(LOAD, u32::from(DEP_DMA_ACT_LOAD)),
        Instruction::movi(STORE, u32::from(DEP_DMA_STORE)),
        Instruction::movi(ENGINE, u32::from(engine)),
        Instruction::movi(LUT, 0),
        Instruction::movi(LEFT, blocks as u32),
        Instruction::movi(62, 0),
        Instruction::dep_first(0, 0, DEP_DMA_STORE | DEP_DMA_ACT_LOAD, DEP_DMA_STORE),
        Instruction::dma_sync(5),
    ]);
    patches.movi(in_addr, words.len());
    words.push(Instruction::movi(
        IN,
        (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    patches.movi(out_addr, words.len());
    words.push(Instruction::movi(
        OUT,
        (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    let loop_pc = (words.len() * 8) as u32;
    words.extend([
        Instruction::sram_region(0x9, 0, LOAD, 0, X, X_LEN),
        Instruction::movi(54, SRAM_ACT_2A),
        Instruction::movi(56, x_bytes),
        Instruction::dep_first(
            0,
            0,
            DEP_DMA_ACT_LOAD | if weighted { 0 } else { engine },
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_DMA_STORE,
        ),
    ]);
    patches.dma_load(in_addr, words.len());
    words.push(Instruction::dma_load_1d_contig(0, IN, X_LEN, X));
    if weighted {
        words.extend([
            Instruction::alu_add_imm(Y_IN, IN, x_bytes),
            Instruction::sram_region(0x9, 0, LOAD, 0, DEST, OUT_LEN),
            Instruction::movi(54, SRAM_ACT_1A),
            Instruction::movi(56, y_bytes),
            Instruction::dep_first(
                0,
                0,
                engine | DEP_DMA_ACT_LOAD,
                DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
            ),
        ]);
        patches.dma_load(in_addr, words.len());
        words.push(Instruction::dma_load_1d_contig(0, Y_IN, OUT_LEN, DEST));
    }
    let (source_channel, dest_channel, dest_users) = match window {
        Window::Unary(_) => (4, 7, 0),
        Window::WeightedSum(_) => (5, 7, ENGINE),
        Window::MaxPool => (0, 3, ENGINE),
    };
    words.extend([
        Instruction::sram_region(
            source_channel,
            0,
            if weighted || engine == DEP_AUX {
                0
            } else {
                ENGINE
            },
            0,
            X,
            X_LEN,
        ),
        Instruction::sram_region(dest_channel, 0, dest_users, 0, DEST, OUT_LEN),
        Instruction::movi(54, SRAM_ACT_2A),
        Instruction::movi(55, SRAM_ACT_1A),
        Instruction::movi(56, x_bytes),
        Instruction::movi(57, y_bytes),
        Instruction::movi(63, if engine == DEP_SFU { 0x0001_0001 } else { 0 }),
        Instruction::dep_first(
            0,
            0,
            engine | DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | engine,
        ),
    ]);
    match window {
        Window::Unary(_) => words.push(Instruction::sfu_exec_10(
            [LUT, 1, 1, X, DEST, 1, 1, 0, 0, 0],
            0xf3,
        )),
        Window::WeightedSum(_) => words.push(Instruction::sfu_exec_10(
            [LUT, 1, 1, X, DEST, 1, 1, DEST, 1, 0],
            SFU_E0,
        )),
        Window::MaxPool => words.extend([
            Instruction::movi_pair(26, 27, 2, 5),
            Instruction::movi(31, 0x0002_0001),
            Instruction::vec_exec_10([0, 26, 27, X, DEST, 26, 26, 0, 31, 0], 0),
        ]),
    }
    words.extend([
        Instruction::sram_region(0xe, 0, STORE, 0, DEST, OUT_LEN),
        Instruction::movi(54, SRAM_ACT_1A),
        Instruction::movi(56, y_bytes),
        Instruction::dep_first(
            0,
            0,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_STORE | engine,
        ),
    ]);
    patches.dma_store(out_addr, words.len());
    words.push(Instruction::dma_store_1d_contig(DEST, OUT_LEN, OUT));
    if weighted {
        words.push(Instruction::alu_add_imm(
            LUT,
            LUT,
            BINARY_RECORD_LINES as u32,
        ));
    }
    words.extend([
        Instruction::alu_add_imm(IN, IN, in_bytes as u32),
        Instruction::alu_add_imm(OUT, OUT, out_bytes as u32),
        Instruction::alu_add_imm(LEFT, LEFT, u32::MAX),
        Instruction::branch_lt(0, LEFT, loop_pc),
    ]);
    words.extend(finish_npu40u_single());

    let out_shape = [1, 1, (out_bytes * blocks) as u32];
    let mut file = build_probe_n40(
        name,
        [1, 1, (in_bytes * blocks) as u32],
        out_shape,
        &mut arena,
        in_addr,
        out_addr,
        blobs,
        &words,
        patches.finish(),
        identity_sim_plan(out_bytes * blocks),
    );
    file.header.target_arch = TargetProfile::Npu40uRbUsb.wire_id();
    if let TailSection::V7Rlc(groups) = &mut file.bundles[0].tail {
        groups[1].target_blobs[0].blob_slot = 16;
    }
    let mut meta = file.mma[0].decode_json().map_err(|err| err.to_string())?;
    meta["sg1"]["programStatus"] = "experimental-simulator-only".into();
    meta["provenance"]["targetDevice"] = "npu40u-rb-usb".into();
    file.mma[0] = n40c_container::MmaEntry::from_json(file.mma[0].schema_flags, &meta);
    relocate_bundle(&file.bundles[0], 0, NPU40U_DDR_BYTES)?;
    file.recompute_checksums();
    Ok(file)
}
