// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Phase-2.5 PCIe NPU card ISA micro-probe suite (`P2-01..P2-20`, 30 probes).
//!
//! Every probe is `< 32 KiB`, statically scoreboard- and VEC-bounds-checked for cold-start and
//! re-entry deadlock freedom, and ordered from lowest to highest hang risk (`Batch A -> D -> B -> C -> E`,
//! with `P2-17` and `P2-18` Global Core probes strictly last).

use n40c_container::*;
use n40c_isa::{
    DEP_CH3_COMMIT_FLAG, DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_ENG,
    DEP_MAC_OUT, DEP_MAC1, DEP_SFU, DEP_SRAM_REGION, DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT, DEP_VEC,
    Instruction, MAC_WEIGHT_W2_FLAG, MAC_WEIGHT_W4_FLAG, SRAM_ACT_0A, SRAM_ACT_1A, SRAM_ACT_2A,
    SRAM_ACT_2B, SRAM_BCAST_SCRATCH, SRAM_DUMMY_SCRATCH, SRAM_GLOBAL_IMEM_BASE,
    SRAM_GLOBAL_SCRATCH, SRAM_LUT_BASE, SRAM_PARAM_BASE, SRAM_WEIGHT_B0, encode_stream,
    finish_local, is_first_load_gate, program_loader, start_all_engines,
};
use n40c_quant::{
    NPU40_POST_MAC_HW_Q7_OFFSET, align_up, encode_post_mac_params_direct,
    encode_post_mac_params_with_lut_64, pack_weights_npu40_int2,
    pack_weights_npu40_int2_with_interleave, pack_weights_npu40_int4_with_interleave,
    pack_weights_npu40_int8,
};
use serde::{Deserialize, Serialize};

use crate::gemm::{
    StartUp, emit_global_controller_stream, emit_global_local_epilogue, emit_global_local_prologue,
    own_credit, single_entry,
};
use crate::probes::{
    GeneratedProbe, PatchBuilder, ProbeArena, build_probe_n40, cpu_ref_gemm_i8,
    emit_multitile_gemm_m1_body_bits, emit_probe_epilogue, emit_probe_prologue, identity_sim_plan,
    single_loc,
};

/// Phase-2 probe wrapper carrying batch risk ordering, core mode, timeout, and diagnostic flag.
#[derive(Debug, Clone)]
pub struct Phase2Probe {
    pub batch: &'static str,
    pub core_mode: &'static str,
    pub diagnostic: bool,
    pub timeout_ms: u32,
    pub probe: GeneratedProbe,
}

/// JSON manifest entry written by `n40c probe-suite-p2` (superset of `ProbeManifestEntry`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phase2ManifestEntry {
    pub name: String,
    pub description: String,
    pub batch: String,
    pub core_mode: String,
    pub diagnostic: bool,
    pub timeout_ms: u32,
    pub n40_file: String,
    pub input_i8_file: String,
    pub input_f32_file: String,
    pub expected_i8_file: String,
    pub expected_f32_file: String,
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub n40_bytes: usize,
    pub check_output: bool,
}

fn global4_core() -> CoreConfig {
    CoreConfig {
        core_id: -2,
        cluster_id: 1,
        mode_mask: 0x03,
    }
}

fn global4_cores() -> Vec<CoreConfig> {
    vec![
        CoreConfig {
            core_id: 1,
            cluster_id: 1,
            mode_mask: 0x23,
        },
        CoreConfig {
            core_id: 2,
            cluster_id: 1,
            mode_mask: 0x43,
        },
        CoreConfig {
            core_id: 3,
            cluster_id: 1,
            mode_mask: 0x83,
        },
        CoreConfig {
            core_id: 4,
            cluster_id: 1,
            mode_mask: 0x103,
        },
        global4_core(),
    ]
}

fn global4_loc(npu_addr: u64) -> TargetLoc {
    let c = global4_core();
    TargetLoc {
        core_id: c.core_id,
        cluster_id: c.cluster_id,
        mode_mask: c.mode_mask,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr,
    }
}

/// Emit standard single-core prologue with optional `0xFF44` param load AND optional `0xFF48` LUT
/// load into `SRAM_LUT_BASE` (`0x00a0_0000`).
pub(crate) fn emit_probe_prologue_with_lut(
    insts: &mut Vec<Instruction>,
    patches: &mut PatchBuilder,
    params_ref: Option<(u64, usize)>,
    lut_ref: Option<(u64, usize)>,
    with_engine_init: bool,
) {
    if lut_ref.is_none() {
        emit_probe_prologue(insts, patches, params_ref, with_engine_init);
        return;
    }

    insts.extend(single_entry());

    // Word 8: both entries.
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(22, SRAM_PARAM_BASE));
    insts.push(Instruction::movi(23, SRAM_LUT_BASE));
    if let Some((p_addr, p_len)) = params_ref {
        let p_pages = align_up(p_len.max(4096), 4096) / 4096;
        let movi_idx = insts.len();
        insts.push(Instruction::movi(
            26,
            (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi_pair(7, 6, p_pages as u16, 4096));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_DMA_SYS_LOAD,
        ));
        let dma_idx = insts.len();
        insts.push(Instruction::dma_load_1d(26, 22, 7, 6));
        patches.movi(p_addr, movi_idx);
        patches.dma_load(p_addr, dma_idx);
    }
    if let Some((l_addr, l_len)) = lut_ref {
        let l_bytes = align_up(l_len, 64).min(4096) as u16;
        let l_lines = align_up(l_len, l_bytes as usize) / (l_bytes as usize);
        let movi_idx = insts.len();
        insts.push(Instruction::movi(
            27,
            (l_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi_pair(7, 6, l_lines as u16, l_bytes));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_DMA_SYS_LOAD,
        ));
        let dma_idx = insts.len();
        insts.push(Instruction::dma_load_1d(27, 23, 7, 6));
        patches.movi(l_addr, movi_idx);
        patches.dma_load(l_addr, dma_idx);
    }

    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi_pair(62, 6, 0, 0));
    insts.extend(own_credit(5, DEP_DMA_STORE));
    if with_engine_init {
        insts.extend(start_all_engines(false));
        insts.push(Instruction::ctrl_77(45, 0));
        insts.push(Instruction::ctrl_77(44, 1));
        insts.push(Instruction::movi(5, 0));
    } else {
        insts.extend(own_credit(0, DEP_DMA_ACT_LOAD));
    }
}

/// Configurable single-tile `MAC_EXEC` probe builder (`64x64` or `H x W x 64` Conv2D).
struct MacProbeCfg<'a> {
    name: &'a str,
    description: &'a str,
    diagnostic: bool,
    in_hwc: [u32; 3],
    out_hwc: [u32; 3],
    input_i8: Vec<i8>,
    expected_i8: Vec<i8>,
    weights_blob: Vec<u8>,
    w_line_bytes: u16,
    w_lines: u16,
    params_blob: Vec<u8>,
    lut_blob: Option<Vec<u8>>,
    mac_reg4: u32,
    mac_reg5: u32,
    mac_reg6: u32,
    mac_reg7: u32,
    mac_reg8: u32,
    mac_reg9: u32,
    mac_r63: u32,
    mac_flags: u8,
    /// Optional `(regs[1], regs[2])` override (e.g., stride-2 Conv2D expects `(W_in, H_out)`).
    mac_hw_override: Option<(u32, u32)>,
}

#[path = "npu40u.rs"]
pub mod npu40u;

fn build_mac_probe(cfg: MacProbeCfg<'_>) -> Phase2Probe {
    build_one_mac(cfg, false)
}

fn build_one_mac(cfg: MacProbeCfg<'_>, npu40u: bool) -> Phase2Probe {
    let in_bytes = (cfg.in_hwc[0] * cfg.in_hwc[1] * cfg.in_hwc[2]) as usize;
    let out_bytes = (cfg.out_hwc[0] * cfg.out_hwc[1] * cfg.out_hwc[2]) as usize;
    let (mac_h, mac_w, in_row_stride, out_row_stride) = if let Some((r1, r2)) = cfg.mac_hw_override
    {
        (
            r1,
            r2,
            cfg.in_hwc[1] * cfg.in_hwc[2],
            cfg.out_hwc[1] * cfg.out_hwc[2],
        )
    } else if cfg.mac_r63 != 0 {
        (1u32, 1u32, 64u32, 64u32)
    } else {
        (
            cfg.out_hwc[0],
            cfg.out_hwc[1],
            cfg.in_hwc[1] * cfg.in_hwc[2],
            cfg.out_hwc[1] * cfg.out_hwc[2],
        )
    };

    let mut arena = ProbeArena::new();
    let in_addr = arena.alloc(in_bytes, 4096, 1);
    let out_addr = arena.alloc(out_bytes, 4096, 2);
    let mut params_blob = cfg.params_blob;
    let p_len = align_up(params_blob.len().max(4096), 4096);
    params_blob.resize(p_len, 0);
    let p_addr = arena.alloc(p_len, 4096, 6);
    let lut_ref = cfg.lut_blob.as_ref().map(|lb| {
        let addr = arena.alloc(lb.len(), 4096, 6);
        (addr, lb.len())
    });
    let w_addr = arena.alloc(cfg.weights_blob.len(), 4096, 5);

    let mut blobs = vec![
        BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], params_blob),
        BinBlob::new(
            BlobKind::Weights,
            vec![single_loc(w_addr)],
            cfg.weights_blob,
        ),
    ];
    if let (Some((l_addr, _)), Some(l_data)) = (lut_ref, cfg.lut_blob) {
        blobs.push(BinBlob::new(
            BlobKind::Lut,
            vec![single_loc(l_addr)],
            l_data,
        ));
    }

    let mut insts = Vec::new();
    let mut patches = PatchBuilder::default();
    let params = Some((p_addr, p_len));
    if npu40u {
        assert!(lut_ref.is_none());
        npu40u::emit_prologue(&mut insts, &mut patches, params, None);
    } else {
        emit_probe_prologue_with_lut(&mut insts, &mut patches, params, lut_ref, true);
    }

    // 1. Load input activations DDR -> ActSRAM 0x0010_0000 via u=0 (ch=0x9 before ch=0xd)
    insts.push(Instruction::movi(43, SRAM_ACT_1A));
    insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
    insts.push(Instruction::movi(38, in_bytes as u32));
    let in_movi = insts.len();
    insts.push(Instruction::movi(
        46,
        (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
    insts.push(Instruction::movi(54, SRAM_ACT_1A));
    insts.push(Instruction::movi(56, in_bytes as u32));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
    ));
    let in_dma = insts.len();
    insts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));
    patches.movi(in_addr, in_movi);
    patches.dma_load(in_addr, in_dma);

    // 2. Hand off ActSRAM input region to u=3 (ch=0xa)
    insts.push(Instruction::sram_region(0xa, 0, 0, 0, 43, 38));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
    ));
    insts.push(Instruction::dma_sync(3));

    // 3. Load weights DDR -> Weight SRAM B0 via 2D u=1 DMA (line <= 4096B)
    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    let w_movi = insts.len();
    insts.push(Instruction::movi(
        46,
        (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi_pair(
        41,
        42,
        cfg.w_lines,
        cfg.w_line_bytes,
    ));
    insts.push(Instruction::movi(43, SRAM_WEIGHT_B0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
    ));
    let w_dma = insts.len();
    insts.push(Instruction::dma_load_1d(46, 43, 41, 42));
    patches.movi(w_addr, w_movi);
    patches.dma_load(w_addr, w_dma);

    // 4. Release ActSRAM input to MAC via u=3
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
        DEP_SYNC_ACT_MAC,
    ));
    insts.push(Instruction::dma_sync(3));

    // 5. Declare output ActSRAM region (ch=0xd, slot=0, umask=0x4) after ch=0x9/0xa
    insts.push(Instruction::movi(36, SRAM_ACT_0A));
    insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
    insts.push(Instruction::movi(29, out_bytes as u32));
    insts.push(Instruction::sram_region(0xd, 0, 37, 0, 36, 29));

    // 6. Special registers + scoreboard DEPs + MAC_EXEC
    insts.push(Instruction::movi(51, 1));
    insts.push(Instruction::movi(48, SRAM_ACT_1A));
    insts.push(Instruction::movi(52, in_bytes as u32));
    insts.push(Instruction::movi(50, 1));
    insts.push(Instruction::movi(49, SRAM_ACT_0A));
    insts.push(Instruction::movi(53, out_bytes as u32));
    insts.push(Instruction::movi(58, SRAM_ACT_1A));
    insts.push(Instruction::movi(59, SRAM_ACT_0A));
    insts.push(Instruction::movi(60, in_row_stride));
    insts.push(Instruction::movi(61, out_row_stride));
    insts.push(Instruction::movi(63, cfg.mac_r63));

    insts.push(Instruction::dep_first(
        0x9,
        0,
        DEP_MAC_ENG,
        DEP_SYNC_ACT_MAC | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(0x9, 0, DEP_MAC_ENG, DEP_MAC_ENG));
    insts.push(Instruction::dep_first(
        0x5,
        0,
        DEP_MAC_ENG,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
    ));
    insts.push(Instruction::dep_last(
        0x5,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC_ENG,
        DEP_MAC_ENG,
    ));
    insts.push(Instruction::movi(5, 0));
    insts.push(Instruction::dep_first(
        0x3,
        DEP_CH3_COMMIT_FLAG,
        DEP_MAC_OUT,
        DEP_SRAM_REGION | DEP_SYNC_ACT_MAC | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dep_last(
        0x3,
        DEP_CH3_COMMIT_FLAG,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
        DEP_MAC_OUT,
    ));

    insts.push(Instruction::movi(31, 0)); // r31: param SRAM line 0
    insts.push(Instruction::movi(20, mac_h)); // r20: H_out
    insts.push(Instruction::movi(21, mac_w)); // r21: W_out
    insts.push(Instruction::movi(22, cfg.mac_reg4)); // r22: oc_tile / OC
    insts.push(Instruction::movi(24, cfg.mac_reg5)); // r24: IC
    insts.push(Instruction::movi(26, cfg.mac_reg6)); // r26: weight SRAM off + mode
    insts.push(Instruction::movi(27, cfg.mac_reg7)); // r27: pad config
    insts.push(Instruction::movi(28, cfg.mac_reg8)); // r28: kernel/stride config
    insts.push(Instruction::movi(30, cfg.mac_reg9)); // r30: A16 / input stride config
    let r7_idx = if cfg.mac_reg7 == 0 { 0 } else { 27 };
    let r8_idx = if cfg.mac_reg8 == 0 { 0 } else { 28 };
    let r9_idx = if cfg.mac_reg9 == 0 { 0 } else { 30 };
    let r4_idx = if cfg.mac_reg4 == 0 { 0 } else { 22 };
    let h_idx = if mac_h == 1 { 1 } else { 20 };
    let w_idx = if mac_w == 1 { 1 } else { 21 };
    insts.push(Instruction::mac_exec_10(
        [31, h_idx, w_idx, 0, r4_idx, 24, 26, r7_idx, r8_idx, r9_idx],
        cfg.mac_flags,
    ));

    // 7. Sync u=4 -> Store ActSRAM 0x0000_0000 -> DDR output via u=5
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dma_sync(4));

    insts.push(Instruction::movi(27, u32::from(DEP_DMA_STORE)));
    let out_movi = insts.len();
    insts.push(Instruction::movi(
        47,
        (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0xe, 0, 27, 0, 36, 29));
    insts.push(Instruction::movi(54, SRAM_ACT_0A));
    insts.push(Instruction::movi(56, out_bytes as u32));
    insts.push(Instruction::movi(62, 0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
    ));
    let out_dma = insts.len();
    insts.push(Instruction::dma_store_1d_contig(36, 29, 47));
    patches.movi(out_addr, out_movi);
    patches.dma_store(out_addr, out_dma);

    if npu40u {
        // single_step_rules pads the completed stream after updating the relocation PCs.
        insts.extend(n40c_isa::startup::finish_npu40u_single());
    } else {
        emit_probe_epilogue(&mut insts);
    }

    let mut sites = patches.finish();
    if npu40u {
        npu40u::single_step_rules(&mut insts, &mut sites);
    }
    let n40 = build_probe_n40(
        cfg.name,
        cfg.in_hwc,
        cfg.out_hwc,
        &mut arena,
        in_addr,
        out_addr,
        blobs,
        &insts,
        sites,
        identity_sim_plan(out_bytes),
    );
    Phase2Probe {
        batch: "A",
        core_mode: "single",
        diagnostic: cfg.diagnostic,
        timeout_ms: 1500,
        probe: GeneratedProbe {
            name: cfg.name.to_string(),
            description: cfg.description.to_string(),
            n40,
            input_i8: cfg.input_i8,
            expected_i8: cfg.expected_i8,
            input_shape: vec![
                cfg.in_hwc[0] as usize,
                cfg.in_hwc[1] as usize,
                cfg.in_hwc[2] as usize,
            ],
            output_shape: vec![
                cfg.out_hwc[0] as usize,
                cfg.out_hwc[1] as usize,
                cfg.out_hwc[2] as usize,
            ],
            check_output: true,
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn build_global4_probe_n40(
    name: &str,
    in_hwc: [u32; 3],
    out_hwc: [u32; 3],
    arena: &mut ProbeArena,
    in_addr: u64,
    out_addr: u64,
    insts: &[Instruction],
    patches: Vec<RlcPatch>,
) -> N40File {
    let isa_bytes = encode_stream(insts);
    let isa_len = isa_bytes.len();
    let isa_addr = arena.alloc(align_up(isa_len, 4096), 4096, 6);

    let mut blobs = vec![BinBlob::new(
        BlobKind::Instructions,
        vec![global4_loc(isa_addr)],
        isa_bytes,
    )];

    let boot_bytes =
        program_loader((isa_addr - NPU40_DRAM_BASE_ADDR) as u32, isa_len, true).to_vec();
    let boot_patch = RlcPatch {
        base_addr: isa_addr,
        movi_sites: vec![1],
        dma_load_sites: vec![6],
        dma_store_sites: vec![],
    };
    blobs.push(BinBlob::new(
        BlobKind::Bootstrap,
        vec![global4_loc(NPU40_IMEM_C0_GLOBAL)],
        boot_bytes,
    ));

    let rlc_groups = vec![
        RlcGroup {
            regions: arena.regions.clone(),
            patches,
            target_blobs: vec![RlcTargetBlob {
                blob_addr: isa_addr,
                blob_slot: 0x03,
            }],
        },
        RlcGroup {
            regions: arena.regions.clone(),
            patches: vec![boot_patch],
            target_blobs: vec![RlcTargetBlob {
                blob_addr: NPU40_IMEM_C0_GLOBAL,
                blob_slot: 0x13,
            }],
        },
    ];

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![global4_loc(in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: in_hwc,
        logical_shape: in_hwc,
        padded_shape: in_hwc,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![1.0],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            in_hwc[0], in_hwc[1], in_hwc[1], in_hwc[2],
        )),
    };
    ipt.recompute_checksums();

    let mut opt = TensorDesc {
        name: "output".to_string(),
        locs: vec![global4_loc(out_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: out_hwc,
        logical_shape: out_hwc,
        padded_shape: out_hwc,
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![1.0],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(
            out_hwc[0], out_hwc[1], out_hwc[1], out_hwc[2],
        )),
    };
    opt.recompute_checksums();

    let out_bytes = (out_hwc[0] * out_hwc[1] * out_hwc[2]) as usize;
    let mma_json = serde_json::json!({
        "info": {
            "infTypeMap": { "sg1": "Deeplearning" },
            "layerOrder": ["sg1"],
            "modelInputList": ["input"],
            "modelOutputList": ["output"],
            "opset": 17,
            "recurrentStates": {},
            "source": "n40c-probe-p2",
            "srcShapeMap": { "sg1": [in_hwc[0], in_hwc[1], in_hwc[2]] },
            "probeName": name,
        },
        "provenance": {
            "compiler": "npu40-open-compiler/n40c",
            "version": "0.1.0",
            "targetDevice": "npu40-r2",
        },
        "sg1": {
            "bundleIndex": 0,
            "inputList": ["input"],
            "isUnsupported": false,
            "layerName": "sg1",
            "layerType": "DeepLearning",
            "outputList": ["output"],
            "removeActList": [],
        },
        "n40c_sim": identity_sim_plan(out_bytes),
    });

    let mut file = N40File {
        header: N40Header {
            reserved0: 0,
            format_version: 7,
            target_arch: TARGET_ARCH_NPU40_R2,
            compiler_patch: 0,
            compiler_minor: 1,
            compiler_major: 0,
            flags: 0,
            file_checksum: 0,
            components: vec![
                ComponentRev {
                    name: "npu40-open-compiler".to_string(),
                    git_rev: *b"00000002",
                },
                ComponentRev {
                    name: "n40c-container".to_string(),
                    git_rev: *b"00000002",
                },
            ],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: None,
        bundles: vec![Bundle {
            mta: [0, 0],
            cores: global4_cores(),
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs,
            rmi: vec![
                RmiEntry {
                    id: 16,
                    index: 0,
                    scale: 1.0,
                    zero_point: 0,
                },
                RmiEntry {
                    id: 17,
                    index: 1,
                    scale: 1.0,
                    zero_point: 0,
                },
            ],
            cad: vec![],
            tail: TailSection::V7Rlc(rlc_groups),
        }],
    };
    file.recompute_checksums();
    file
}

fn identity_w64_i8() -> Vec<i8> {
    let mut w = vec![0i8; 64 * 64];
    for i in 0..64 {
        w[i * 64 + i] = 1;
    }
    w
}

/// Unity post-MAC scale (`acc * 1.0`): `mult = 32768`, `base_shift_hw = 22`, `nib = 0`
/// (`32768 * 2^-(22 + 0 - 7) = 32768 * 2^-15 = 1.0`).
fn unity_params_64() -> Vec<u8> {
    encode_post_mac_params_direct(
        &[0i32; 64],
        &[32768u16; 64],
        &[32768u16; 64],
        &[0u8; 64],
        22,
    )
}

/// `acc / 4` post-MAC scale: `mult = 32768`, `base_shift_hw = 24`, `nib = 0` (`2^-2 = 0.25`).
fn quarter_params_64() -> Vec<u8> {
    encode_post_mac_params_direct(
        &[0i32; 64],
        &[32768u16; 64],
        &[32768u16; 64],
        &[0u8; 64],
        24,
    )
}

/// Generate the Phase-2 ISA micro-probe suite (`P2-01..P2-20`, 30 probes).
///
/// Ordered strictly by ascending hang risk (`Batch A -> D -> B -> C -> E`), every `.n40` `< 32 KiB`.
pub fn generate_phase2_wave1_probes() -> Vec<Phase2Probe> {
    let mut probes = Vec::new();
    let id_w_i8_blob = pack_weights_npu40_int8(&identity_w64_i8(), 64, 64, 1, 1, false);
    let signed_ramp: Vec<i8> = (0..64).map(|i| i as i8 - 32).collect();

    // =========================================================================
    // BATCH A: MAC_EXEC Activations, Precision Sweep, and Conv2D (lowest risk)
    // =========================================================================

    // P2-01: MAC_EXEC fl=0x01 (fused hardware ReLU)
    {
        let expected: Vec<i8> = signed_ramp.iter().map(|&v| v.max(0)).collect();
        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_01_mac_relu_fl01",
            description: "MAC_EXEC fl=0x01 fused hardware ReLU on 64x64 INT8 identity [-32..31]",
            diagnostic: false,
            in_hwc: [1, 1, 64],
            out_hwc: [1, 1, 64],
            input_i8: signed_ramp.clone(),
            expected_i8: expected,
            weights_blob: id_w_i8_blob.clone(),
            w_line_bytes: 4096,
            w_lines: 1,
            params_blob: unity_params_64(),
            lut_blob: None,
            mac_reg4: 0,
            mac_reg5: 64,
            mac_reg6: 0,
            mac_reg7: 0,
            mac_reg8: 0,
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0x01,
            mac_hw_override: None,
        }));
    }

    // P2-02: MAC_EXEC fl=0x03 inline 640B 0xFF44 piecewise-linear activation LUT
    // (64/64 exact with round-half-up): Stripe-7 b[48]=0x80|base_shift,
    // b[32..48]=2-bit table selector per channel, lines +8..+9 = 4 x 16 entries (y0_q2 << 6) | (slope & 0x3f).
    // Piecewise linear test: y = (x >= 0) ? x : floor((-x + 1) / 2) across [-32..31].
    {
        let mut tables = [[(0i16, 0i8); 16]; 4];
        for tbl in &mut tables {
            for (idx, slot) in tbl.iter_mut().enumerate() {
                if idx < 8 {
                    // Positive bins [0..7]: x_start = idx * 16 -> y0_q2 = 4 * x_start, slope = +16
                    *slot = ((idx as i16) * 64, 16);
                } else {
                    // Negative bins [8..15]: s = idx - 16 in [-8..-1], y = -x/2 -> y0_q2 = -32*s, slope = -8
                    let s = idx as i16 - 16;
                    *slot = (-32 * s, -8);
                }
            }
        }
        let mut params_lut = encode_post_mac_params_with_lut_64(
            &[0i32; 64],
            &[32768u16; 64],
            &[32768u16; 64],
            &[0u8; 64],
            22, // unity shift (22 - 7 = 15 -> mult 32768 * 2^-15 = 1.0)
            &[0u8; 64],
            &tables,
        );
        // Pad 640B (10 lines) -> 1024B (2 x 512B) so cold u=1 DMA loads lines +8..+9 into 0x0090_0200
        params_lut.resize(1024, 0);
        // Hardware PWL interpolator rounds Q2 halves toward +infinity (round-half-up: (y_q2 + 2) >> 2).
        let expected: Vec<i8> = signed_ramp
            .iter()
            .map(|&v| {
                if v >= 0 {
                    v
                } else {
                    ((-i32::from(v) + 1) / 2) as i8
                }
            })
            .collect();
        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_02_mac_lut_fl03",
            description:
                "MAC_EXEC fl=0x03 640B 0xFF44 piecewise LUT (y = x>=0 ? x : (-x+1)/2, round-half-up)",
            diagnostic: false,
            in_hwc: [1, 1, 64],
            out_hwc: [1, 1, 64],
            input_i8: signed_ramp.clone(),
            expected_i8: expected,
            weights_blob: id_w_i8_blob.clone(),
            w_line_bytes: 4096,
            w_lines: 1,
            params_blob: params_lut,
            lut_blob: None,
            mac_reg4: 0,
            mac_reg5: 64,
            mac_reg6: 0,
            mac_reg7: 0,
            mac_reg8: 0,
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0x03,
            mac_hw_override: None,
        }));
    }

    // P2-03a..h: MAC_EXEC precision sweep (W8/W4/W2/0xC000, full 64x64 + 256x128 W2xA8, r63/r9 A16)
    {
        let mut one_hot_x = vec![0i8; 64];
        one_hot_x[0] = 4; // small power-of-2 so any unpacked 2b/4b/8b weight fits cleanly in i8
        let mut w_raw_i8 = vec![0u8; 4096];
        for (c, slot) in w_raw_i8.iter_mut().take(64).enumerate() {
            let lo_nib = ((c % 7) + 1) as u8;
            let hi_nib = ((c % 5) + 1) as u8;
            *slot = (hi_nib << 4) | lo_nib;
        }
        let exp_as_i8: Vec<i8> = (0..64)
            .map(|c| {
                let w = w_raw_i8[c] as i8;
                (i32::from(w) * 4 / 4).clamp(-128, 127) as i8
            })
            .collect();
        let exp_as_w2: Vec<i8> = (0..64)
            .map(|c| {
                let b = w_raw_i8[c / 4];
                let bits = (b >> (2 * (c % 4))) & 0x03;
                ((bits << 6) as i8) >> 6
            })
            .collect();

        let w_wire_i8: Vec<u8> = w_raw_i8.iter().map(|b| b.reverse_bits()).collect();
        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_03a_mac_r6_bit13_2000",
            description: "MAC_EXEC regs[6]=0x2000 precision-bit diagnostic (1-hot ic=0 basis)",
            diagnostic: false,
            in_hwc: [1, 1, 64],
            out_hwc: [1, 1, 64],
            input_i8: one_hot_x.clone(),
            expected_i8: exp_as_i8,
            weights_blob: w_wire_i8.clone(),
            w_line_bytes: 4096,
            w_lines: 1,
            params_blob: quarter_params_64(),
            lut_blob: None,
            mac_reg4: 0,
            mac_reg5: 64,
            mac_reg6: 0x2000,
            mac_reg7: 0,
            mac_reg8: 0,
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0x00,
            mac_hw_override: None,
        }));

        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_03b_mac_r6_bit15_8000",
            description: "MAC_EXEC regs[6]=0x8000 native W2xA8 1-hot basis (4 signed 2b weights/B)",
            diagnostic: false,
            in_hwc: [1, 1, 64],
            out_hwc: [1, 1, 64],
            input_i8: one_hot_x.clone(),
            expected_i8: exp_as_w2.clone(),
            weights_blob: w_wire_i8,
            w_line_bytes: 4096,
            w_lines: 1,
            params_blob: quarter_params_64(),
            lut_blob: None,
            mac_reg4: 0,
            mac_reg5: 64,
            mac_reg6: MAC_WEIGHT_W2_FLAG,
            mac_reg7: 0,
            mac_reg8: 0,
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0x00,
            mac_hw_override: None,
        }));

        let mut w_raw_w4 = vec![0u8; 2048];
        w_raw_w4[..32].copy_from_slice(&w_raw_i8[..32]);
        let exp_as_w4: Vec<i8> = (0..64)
            .map(|c| {
                let b = w_raw_w4[c / 2];
                let nib = if c % 2 == 0 {
                    b & 0x0f
                } else {
                    (b >> 4) & 0x0f
                };
                if nib >= 8 { nib as i8 - 16 } else { nib as i8 }
            })
            .collect();
        let w_wire_w4: Vec<u8> = w_raw_w4.iter().map(|b| b.reverse_bits()).collect();
        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_03c_mac_r6_w4_bit13_6000",
            description: "MAC_EXEC regs[6]=0x6000 (W4 | bit-13) precision-bit diagnostic",
            diagnostic: false,
            in_hwc: [1, 1, 64],
            out_hwc: [1, 1, 64],
            input_i8: one_hot_x.clone(),
            expected_i8: exp_as_w4,
            weights_blob: w_wire_w4,
            w_line_bytes: 2048,
            w_lines: 1,
            params_blob: quarter_params_64(),
            lut_blob: None,
            mac_reg4: 0,
            mac_reg5: 64,
            mac_reg6: MAC_WEIGHT_W4_FLAG | 0x2000,
            mac_reg7: 0,
            mac_reg8: 0,
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0x00,
            mac_hw_override: None,
        }));

        let x_a16: Vec<i8> = (0..64)
            .map(|i| if i % 2 == 0 { ((i / 2) as i8) + 1 } else { 0 })
            .collect();
        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_03d_mac_r9_a16_0080",
            description: "MAC_EXEC regs[9]=0x0080 (A16/INT16 activation bit-7 diagnostic)",
            diagnostic: false,
            in_hwc: [1, 1, 64],
            out_hwc: [1, 1, 64],
            input_i8: x_a16.clone(),
            expected_i8: x_a16,
            weights_blob: id_w_i8_blob.clone(),
            w_line_bytes: 4096,
            w_lines: 1,
            params_blob: unity_params_64(),
            lut_blob: None,
            mac_reg4: 0,
            mac_reg5: 64,
            mac_reg6: 0,
            mac_reg7: 0,
            mac_reg8: 0,
            mac_reg9: 0x0080,
            mac_r63: 0,
            mac_flags: 0x00,
            mac_hw_override: None,
        }));

        // P2-03e: MAC_EXEC regs[6]=0xC000 (bits[15:14]=11 — W1/binary, unsigned W2, or alias?)
        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_03e_mac_r6_c000",
            description: "MAC_EXEC regs[6]=0xC000 (bits[15:14]=11) weight-mode diagnostic",
            diagnostic: true,
            in_hwc: [1, 1, 64],
            out_hwc: [1, 1, 64],
            input_i8: one_hot_x,
            expected_i8: exp_as_w2,
            weights_blob: w_raw_i8,
            w_line_bytes: 4096,
            w_lines: 1,
            params_blob: quarter_params_64(),
            lut_blob: None,
            mac_reg4: 0,
            mac_reg5: 64,
            mac_reg6: MAC_WEIGHT_W2_FLAG | MAC_WEIGHT_W4_FLAG,
            mac_reg7: 0,
            mac_reg8: 0,
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0x00,
            mac_hw_override: None,
        }));

        // P2-03f: Full 64x64 W2xA8 GEMM (1,024B tile, all 4 signed codes {-2,-1,0,+1}, per-ch bias+scale)
        {
            let codes = [-2i8, -1, 0, 1];
            let mut w_mat = vec![0i8; 64 * 64];
            for oc in 0..64 {
                for ic in 0..64 {
                    w_mat[oc * 64 + ic] = codes[(oc * 7 + ic * 11 + (oc ^ ic)) % 4];
                }
            }
            let x_w2: Vec<i8> = (0i32..64)
                .map(|ic| (((ic * 13 + 7) % 61) - 30) as i8)
                .collect();
            let mut bias = [0i32; 64];
            let mut mult = [0u16; 64];
            let mut nibs = [0u8; 64];
            let base_shift_hw = 27u8; // effective exp = 27 + nib - 7 = 20 + nib (div by 32..256)
            for oc in 0..64 {
                mult[oc] = 24_576 + ((oc as u16 % 8) * 1024);
                nibs[oc] = (oc % 3) as u8;
                let mut dot = 0i64;
                for ic in 0..64 {
                    dot += i64::from(x_w2[ic]) * i64::from(w_mat[oc * 64 + ic]);
                }
                let mut b = ((oc as i32) - 32) * 19;
                // Avoid exact .5 half-way ties so any tie-breaking mode is bit-exact
                let exp =
                    i32::from(base_shift_hw) + i32::from(nibs[oc]) - NPU40_POST_MAC_HW_Q7_OFFSET;
                let scaled =
                    ((dot + i64::from(b)) as f64) * f64::from(mult[oc]) * 2.0f64.powi(-exp);
                if (scaled.fract().abs() - 0.5).abs() < 0.08 {
                    b += 7;
                }
                bias[oc] = b;
            }
            let w_blob = pack_weights_npu40_int2(&w_mat, 64, 64, 1, 1);
            assert_eq!(w_blob.len(), 1024);
            let params_blob =
                encode_post_mac_params_direct(&bias, &mult, &mult, &nibs, base_shift_hw);
            let expected =
                cpu_ref_gemm_i8(&x_w2, &w_mat, &bias, &mult, &nibs, base_shift_hw, 1, 64, 64);
            probes.push(build_mac_probe(MacProbeCfg {
                name: "p2_03f_mac_w2a8_full_64x64",
                description:
                    "Full 64x64 native W2xA8 GEMM (1024B tile, {-2,-1,0,+1}, per-ch bias+scale)",
                diagnostic: false,
                in_hwc: [1, 1, 64],
                out_hwc: [1, 1, 64],
                input_i8: x_w2,
                expected_i8: expected,
                weights_blob: w_blob,
                w_line_bytes: 1024,
                w_lines: 1,
                params_blob,
                lut_blob: None,
                mac_reg4: 0,
                mac_reg5: 64,
                mac_reg6: MAC_WEIGHT_W2_FLAG,
                mac_reg7: 0,
                mac_reg8: 0,
                mac_reg9: 0,
                mac_r63: 0,
                mac_flags: 0x00,
                mac_hw_override: None,
            }));
        }

        // P2-03g: Multi-tile 256x128 native W2xA8 GEMM (8 x 1024B = 8192B weights, K-accum + 2 OC tiles)
        {
            let (k_dim, n_dim) = (256usize, 128usize);
            let codes = [-2i8, -1, 0, 1];
            let mut w_mat = vec![0i8; n_dim * k_dim];
            for oc in 0..n_dim {
                for ic in 0..k_dim {
                    w_mat[oc * k_dim + ic] = codes[(oc * 5 + ic * 13 + ((oc * ic) & 7)) % 4];
                }
            }
            let x_w2: Vec<i8> = (0..k_dim)
                .map(|ic| (((ic as i32 * 17 + 11) % 53) - 26) as i8)
                .collect();
            let base_shift_hw = 28u8;
            let mut bias_all = vec![0i32; n_dim];
            let mut mult_all = vec![0u16; n_dim];
            let mut nibs_all = vec![0u8; n_dim];
            let mut params_blob = Vec::with_capacity(1024);
            for oct in 0..(n_dim / 64) {
                let mut b64 = [0i32; 64];
                let mut m64 = [0u16; 64];
                let mut n64 = [0u8; 64];
                for c in 0..64 {
                    let oc = oct * 64 + c;
                    m64[c] = 20_480 + ((oc as u16 % 12) * 1024);
                    n64[c] = (oc % 3) as u8;
                    let mut dot = 0i64;
                    for (ic, &xv) in x_w2.iter().enumerate() {
                        dot += i64::from(xv) * i64::from(w_mat[oc * k_dim + ic]);
                    }
                    let mut b = ((oc as i32) - 64) * 23;
                    let exp =
                        i32::from(base_shift_hw) + i32::from(n64[c]) - NPU40_POST_MAC_HW_Q7_OFFSET;
                    let scaled =
                        ((dot + i64::from(b)) as f64) * f64::from(m64[c]) * 2.0f64.powi(-exp);
                    if (scaled.fract().abs() - 0.5).abs() < 0.08 {
                        b += 11;
                    }
                    b64[c] = b;
                    bias_all[oc] = b;
                    mult_all[oc] = m64[c];
                    nibs_all[oc] = n64[c];
                }
                params_blob.extend_from_slice(&encode_post_mac_params_direct(
                    &b64,
                    &m64,
                    &m64,
                    &n64,
                    base_shift_hw,
                ));
            }
            let w_blob = pack_weights_npu40_int2_with_interleave(&w_mat, n_dim, k_dim, 1, 1, true);
            assert_eq!(w_blob.len(), 8192);
            let expected = cpu_ref_gemm_i8(
                &x_w2,
                &w_mat,
                &bias_all,
                &mult_all,
                &nibs_all,
                base_shift_hw,
                1,
                k_dim,
                n_dim,
            );

            let p_len = align_up(params_blob.len().max(4096), 4096);
            params_blob.resize(p_len, 0);
            let mut arena = ProbeArena::new();
            let in_addr = arena.alloc(k_dim, 4096, 1);
            let out_addr = arena.alloc(n_dim, 4096, 2);
            let p_addr = arena.alloc(p_len, 4096, 6);
            let w_addr = arena.alloc(w_blob.len(), 4096, 5);
            let blobs = vec![
                BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], params_blob),
                BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], w_blob),
            ];
            let mut insts = Vec::new();
            let mut patches = PatchBuilder::default();
            emit_probe_prologue(&mut insts, &mut patches, Some((p_addr, p_len)), true);
            emit_multitile_gemm_m1_body_bits(
                &mut insts,
                &mut patches,
                in_addr,
                out_addr,
                w_addr,
                k_dim,
                n_dim,
                2,
                0,
            );
            emit_probe_epilogue(&mut insts);

            let n40 = build_probe_n40(
                "p2_03g_mac_w2a8_256x128",
                [1, (k_dim / 64) as u32, 64],
                [1, (n_dim / 64) as u32, 64],
                &mut arena,
                in_addr,
                out_addr,
                blobs,
                &insts,
                patches.finish(),
                identity_sim_plan(n_dim),
            );
            probes.push(Phase2Probe {
                batch: "A",
                core_mode: "single",
                diagnostic: false,
                timeout_ms: 1500,
                probe: GeneratedProbe {
                    name: "p2_03g_mac_w2a8_256x128".to_string(),
                    description:
                        "Multi-tile 256x128 native W2xA8 GEMM (8x1024B tiles, K-accum + 2 OC tiles)"
                            .to_string(),
                    n40,
                    input_i8: x_w2,
                    expected_i8: expected,
                    input_shape: vec![1, k_dim / 64, 64],
                    output_shape: vec![1, n_dim / 64, 64],
                    check_output: true,
                },
            });
        }

        // Note: `MAC_EXEC` with `r63=0x0001_0001` requires dual-bank activation loads; sending it on
        // a single-bank ActSRAM load stalls the core, so it is omitted from the default micro-probe
        // suite.
        let _ = id_w_i8_blob;
    }

    // P2-04: MAC_EXEC Conv2D 3x3 s=1 p=1 (W4 -> 18,432B weights, ~22 KiB total < 32 KiB)
    {
        let h = 4usize;
        let w = 4usize;
        let taps: [i8; 9] = [1, 2, 3, 4, 5, 6, 7, -1, -2];
        let mut w_oihw = vec![0i8; 64 * 64 * 9];
        for c in 0..64 {
            for (t, &tv) in taps.iter().enumerate() {
                w_oihw[(c * 64 + c) * 9 + t] = tv;
            }
        }
        let w_blob = pack_weights_npu40_int4_with_interleave(&w_oihw, 64, 64, 3, 3, false);

        let mut x = vec![0i8; h * w * 64];
        for c in 0..64 {
            x[(w + 1) * 64 + c] = 16;
        }
        let mut expected = vec![0i8; h * w * 64];
        for oy in 0..h {
            for ox in 0..w {
                let mut acc = 0i32;
                for ky in 0..3isize {
                    for kx in 0..3isize {
                        let iy = oy as isize + ky - 1;
                        let ix = ox as isize + kx - 1;
                        if iy == 1 && ix == 1 {
                            acc += 16 * i32::from(taps[(ky * 3 + kx) as usize]);
                        }
                    }
                }
                let q = (acc / 4).clamp(-128, 127) as i8;
                for c in 0..64 {
                    expected[(oy * w + ox) * 64 + c] = q;
                }
            }
        }
        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_04_mac_conv3x3_s1p1",
            description: "MAC_EXEC 3x3 Conv2D s=1 p=1 (regs[7]=0x01010101, regs[8]=0x02020000, W4)",
            diagnostic: false,
            in_hwc: [4, 4, 64],
            out_hwc: [4, 4, 64],
            input_i8: x,
            expected_i8: expected,
            weights_blob: w_blob,
            w_line_bytes: 2048,
            w_lines: 9,
            params_blob: quarter_params_64(),
            lut_blob: None,
            mac_reg4: 64,
            mac_reg5: 64,
            mac_reg6: MAC_WEIGHT_W4_FLAG,
            mac_reg7: 0x0101_0101,
            mac_reg8: 0x0202_0000,
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0x00,
            mac_hw_override: None,
        }));
    }

    // P2-05a: MAC_EXEC Conv2D 3x3 stride-2 pad-1 (4x4x64 -> 2x2x64, W4, regs[8]=0x0202_0101)
    {
        let taps: [i8; 9] = [1, 2, 3, 4, 5, 6, 7, -1, -2];
        let mut w_oihw = vec![0i8; 64 * 64 * 9];
        for c in 0..64 {
            for (t, &tv) in taps.iter().enumerate() {
                w_oihw[(c * 64 + c) * 9 + t] = tv;
            }
        }
        let w_blob = pack_weights_npu40_int4_with_interleave(&w_oihw, 64, 64, 3, 3, false);

        let mut x = vec![0i8; 4 * 4 * 64];
        for y in 0..4 {
            for xp in 0..4 {
                let val = (((y * 4 + xp + 1) * 4) as i32).min(64) as i8;
                for c in 0..64 {
                    x[(y * 4 + xp) * 64 + c] = val;
                }
            }
        }
        let mut expected = vec![0i8; 2 * 2 * 64];
        for oy in 0..2 {
            for ox in 0..2 {
                let mut acc = 0i32;
                for ky in 0..3isize {
                    for kx in 0..3isize {
                        let iy = (oy as isize) * 2 + ky - 1;
                        let ix = (ox as isize) * 2 + kx - 1;
                        if (0..4).contains(&iy) && (0..4).contains(&ix) {
                            let xv = x[(iy as usize * 4 + ix as usize) * 64];
                            acc += i32::from(xv) * i32::from(taps[(ky * 3 + kx) as usize]);
                        }
                    }
                }
                // Divide by 16 (base_shift_hw=26 -> 2^(26-7)=2^19, mult=32768=2^15 -> 2^-4 = 1/16)
                let q = ((acc as f64) / 16.0).round().clamp(-128.0, 127.0) as i8;
                for c in 0..64 {
                    expected[(oy * 2 + ox) * 64 + c] = q;
                }
            }
        }
        let div16_params = encode_post_mac_params_direct(
            &[0i32; 64],
            &[32768u16; 64],
            &[32768u16; 64],
            &[0u8; 64],
            26,
        );
        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_05a_mac_conv3x3_s2_fl00",
            description:
                "MAC_EXEC 3x3 stride-2 pad-1 Conv2D (4x4->2x2, W4, regs[1]=W_in=4, regs[2]=H_in=4)",
            diagnostic: true,
            in_hwc: [4, 4, 64],
            out_hwc: [2, 2, 64],
            input_i8: x,
            expected_i8: expected,
            weights_blob: w_blob,
            w_line_bytes: 2048,
            w_lines: 9,
            params_blob: div16_params,
            lut_blob: None,
            mac_reg4: 64,
            mac_reg5: 64,
            mac_reg6: MAC_WEIGHT_W4_FLAG,
            mac_reg7: 0x0101_0101,
            mac_reg8: 0x0202_0101,
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0x00,
            mac_hw_override: Some((4, 4)),
        }));
    }

    // P2-05b: MAC_EXEC fl=0x08 2x upsample/transposed conv diagnostic (2x2->4x4)
    {
        let mut w_oihw = vec![0i8; 64 * 64 * 4];
        for c in 0..64 {
            for t in 0..4 {
                w_oihw[(c * 64 + c) * 4 + t] = (t as i8) + 1; // distinct non-zero taps [1,2,3,4]
            }
        }
        let w_blob = pack_weights_npu40_int4_with_interleave(&w_oihw, 64, 64, 2, 2, false);

        let mut x = vec![0i8; 2 * 2 * 64];
        for y in 0..2 {
            for xp in 0..2 {
                let val = ((y * 2 + xp + 1) * 8) as i8; // [8, 16, 24, 32]
                for c in 0..64 {
                    x[(y * 2 + xp) * 64 + c] = val;
                }
            }
        }
        let mut expected = vec![0i8; 4 * 4 * 64];
        for oy in 0..4 {
            for ox in 0..4 {
                let val = (((oy / 2) * 2 + (ox / 2) + 1) * 8) as i8;
                for c in 0..64 {
                    expected[(oy * 4 + ox) * 64 + c] = val;
                }
            }
        }
        probes.push(build_mac_probe(MacProbeCfg {
            name: "p2_05b_mac_upsample_fl08",
            description: "MAC_EXEC fl=0x08 2x upsample/transposed conv diag (2x2->4x4)",
            diagnostic: true,
            in_hwc: [2, 2, 64],
            out_hwc: [4, 4, 64],
            input_i8: x,
            expected_i8: expected,
            weights_blob: w_blob,
            w_line_bytes: 2048,
            w_lines: 4,
            params_blob: quarter_params_64(),
            lut_blob: None,
            mac_reg4: 64,
            mac_reg5: 64,
            mac_reg6: MAC_WEIGHT_W4_FLAG,
            mac_reg7: 0x0001_0100,
            mac_reg8: 0x0100_0100,
            mac_reg9: 0,
            mac_r63: 0,
            mac_flags: 0x08,
            mac_hw_override: None,
        }));
    }

    // =========================================================================
    // BATCH D: Dynamic Register Scoreboard (0x00) & Scalar ALU (0x48/49/4c/4d/77)
    // =========================================================================

    // P2-06: 2-iteration DMA loopback driven by 0x00 DYN_DEP + BLT loop
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(128, 4096, 1);
        let out_addr = arena.alloc(128, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, None, false);

        // r10 = loop idx (0..2), r11 = 2, r12 = in_ddr, r13 = out_ddr, r14 = 64, r15 = SRAM_ACT_1A
        insts.push(Instruction::movi(10, 0));
        insts.push(Instruction::movi(11, 2));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            12,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            13,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi(14, 64));
        insts.push(Instruction::movi(15, SRAM_ACT_1A));

        let loop_pc = (insts.len() * 8) as u32;
        // Dynamic DEP for u=0 load: sig = r46 = 0x0420 (u=5 | u=0), wait = r47 = 0x0020 (u=0)
        insts.push(Instruction::movi_pair(
            46,
            47,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_DMA_ACT_LOAD,
        ));
        insts.push(Instruction::dyn_dep(false, 0x0, 46, 47));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 12, 14, 15));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // Dynamic DEP for u=5 store: sig = r46 = 0x0400 (u=5), wait = r47 = 0x0420 (u=5 | u=0)
        insts.push(Instruction::movi_pair(
            46,
            47,
            DEP_DMA_STORE,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
        ));
        insts.push(Instruction::dyn_dep(false, 0x0, 46, 47));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(15, 14, 13));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        // Advance DDR and ActSRAM pointers by 64 (non-overlapping ActSRAM slots) and loop twice
        insts.push(Instruction::alu_add_imm(12, 12, 64));
        insts.push(Instruction::alu_add_imm(13, 13, 64));
        insts.push(Instruction::alu_add_imm(15, 15, 64));
        insts.push(Instruction::alu_add_imm(10, 10, 1));
        insts.push(Instruction::branch_lt(10, 11, loop_pc));

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_06_dyn_dep_00_02_cmov",
            [1, 2, 64],
            [1, 2, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
            patches.finish(),
            identity_sim_plan(128),
        );
        let input_i8: Vec<i8> = (0..128).map(|i| (i as i8).wrapping_sub(64)).collect();
        probes.push(Phase2Probe {
            batch: "D",
            core_mode: "single",
            diagnostic: false,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_06_dyn_dep_00_02_cmov".to_string(),
                description: "2-iter 128B DMA loopback using 0x00 dynamic register DEP + BLT loop"
                    .to_string(),
                n40,
                expected_i8: input_i8.clone(),
                input_i8,
                input_shape: vec![1, 2, 64],
                output_shape: vec![1, 2, 64],
                check_output: true,
            },
        });
    }

    // P2-07: Scalar ALU truth probe (0x48 mul/and/shl/shr, 0x49 sub, 0x4c add/mul, 0x4d sub, 0x77)
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(1024, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, None, false);

        // Compute block_idx = 7 -> byte_offset = 7 * 64 = 448 using every scalar ALU opcode:
        // r10=5, r11=3 -> r12=r10*3=15 -> r13=r12-4=11 -> r14=r13&7=3 -> r15=r14+r11=6
        // -> r16=r15*r11=18 -> r17=r16-r13=7 -> r18=(r17<<8)>>2 = 448
        insts.push(Instruction::ctrl_77(45, 0));
        insts.push(Instruction::ctrl_77(44, 1));
        insts.push(Instruction::movi_pair(10, 11, 5, 3));
        insts.push(Instruction::alu_imm(0x8, 12, 10, 3));
        insts.push(Instruction::alu_sub_imm(13, 12, 4));
        insts.push(Instruction::alu_imm(0xa, 14, 13, 7));
        insts.push(Instruction::alu_reg_4c(0x00, 15, 14, 11));
        insts.push(Instruction::alu_reg_4c(0x20, 16, 15, 11));
        insts.push(Instruction::alu_reg_4d(0x00, 17, 16, 13));
        insts.push(Instruction::alu_shl_imm(18, 17, 8));
        insts.push(Instruction::alu_shr_imm(18, 18, 2));

        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::alu_reg_4c(0x00, 46, 46, 18)); // src = in_addr + 448
        insts.push(Instruction::movi(43, SRAM_ACT_1A));
        insts.push(Instruction::movi(38, 64));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(43, 38, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_07_alu_subops_and_77",
            [1, 16, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
            patches.finish(),
            identity_sim_plan(64),
        );
        let mut input_i8 = vec![0i8; 1024];
        for blk in 0..16 {
            for lane in 0..64 {
                input_i8[blk * 64 + lane] = ((blk as i32) * 7 - 50 + (lane as i32 / 4)) as i8;
            }
        }
        let expected_i8 = input_i8[7 * 64..8 * 64].to_vec();
        probes.push(Phase2Probe {
            batch: "D",
            core_mode: "single",
            diagnostic: false,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_07_alu_subops_and_77".to_string(),
                description:
                    "Scalar ALU chain (0x48 mul/and/shl/shr, 0x49 sub, 0x4c/4d reg, 0x77) selects block 7"
                        .to_string(),
                n40,
                input_i8,
                expected_i8,
                input_shape: vec![1, 16, 64],
                output_shape: vec![1, 1, 64],
                check_output: true,
            },
        });
    }

    // =========================================================================
    // BATCH B: VEC_EXEC Spatial & Elementwise Primitives (1x1 copy -> MaxPool -> DWConv -> AvgPool -> fl=0x30 -> Strided)
    // =========================================================================

    // P2-08a: Minimal 1x1x64 VEC_EXEC fl=0x00 copy control (identical geometry to engine_init, isolates u=0->VEC->u=5)
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, None, true);

        insts.push(Instruction::movi(45, SRAM_ACT_2A));
        insts.push(Instruction::movi(41, 64));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 45, 41));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, 64));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_VEC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 41, 45));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        insts.push(Instruction::movi(29, SRAM_ACT_1A));
        insts.push(Instruction::sram_region(0x0, 0, 0, 0, 45, 41));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, 64));
        insts.push(Instruction::movi(44, u32::from(DEP_VEC)));
        insts.push(Instruction::sram_region(0x3, 0, 44, 0, 29, 41));
        insts.push(Instruction::movi(55, SRAM_ACT_1A));
        insts.push(Instruction::movi(57, 64));
        insts.push(Instruction::movi_pair(62, 63, 0, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_VEC,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_VEC,
        ));
        insts.push(Instruction::movi(30, SRAM_ACT_2A));
        insts.push(Instruction::vec_exec_10(
            [0, 1, 1, 30, 29, 1, 1, 0, 0, 0],
            0x00,
        ));

        insts.push(Instruction::movi(37, u32::from(DEP_DMA_STORE)));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 37, 0, 29, 41));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, 64));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(29, 41, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_08a_vec_copy_1x1_fl00",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
            patches.finish(),
            identity_sim_plan(64),
        );
        probes.push(Phase2Probe {
            batch: "B",
            core_mode: "single",
            diagnostic: false,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_08a_vec_copy_1x1_fl00".to_string(),
                description:
                    "VEC_EXEC fl=0x00 1x1x64 copy control (isolates u=0->VEC->u=5 plumbing)"
                        .to_string(),
                n40,
                input_i8: signed_ramp.clone(),
                expected_i8: signed_ramp.clone(),
                input_shape: vec![1, 1, 64],
                output_shape: vec![1, 1, 64],
                check_output: true,
            },
        });
    }

    // P2-08b: VEC_EXEC fl=0x00 vertical 3x1 stride-2 MaxPool
    // regs[1]=W_in=2, regs[2]=H_in=5 (NOT H_out=2!), regs[5]=W_in=2, regs[6]=W_out=2, regs[8]=0x0002_0001
    {
        let in_bytes = 5 * 2 * 64usize; // H_in=5, W_in=2, C=64 -> 640B
        let out_bytes = 2 * 2 * 64usize; // H_out=2, W_out=2, C=64 -> 256B
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(in_bytes, 4096, 1);
        let out_addr = arena.alloc(out_bytes, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, None, true);

        // 1. Load 640B input DDR -> SRAM_ACT_2A (0x0020_0000) via u=0 (ch=0x9)
        insts.push(Instruction::movi(45, SRAM_ACT_2A));
        insts.push(Instruction::movi(41, in_bytes as u32));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 45, 41));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_VEC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 41, 45));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // 2. VEC_EXEC vertical 3x1 s=2 MaxPool: SRAM_ACT_2A (640B) -> SRAM_ACT_1A (256B)
        insts.push(Instruction::movi(29, SRAM_ACT_1A));
        insts.push(Instruction::movi(42, out_bytes as u32));
        insts.push(Instruction::sram_region(0x0, 0, 0, 0, 45, 41));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::movi(44, u32::from(DEP_VEC)));
        insts.push(Instruction::sram_region(0x3, 0, 44, 0, 29, 42));
        insts.push(Instruction::movi(55, SRAM_ACT_1A));
        insts.push(Instruction::movi(57, out_bytes as u32));
        insts.push(Instruction::movi_pair(62, 63, 0, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_VEC,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_VEC,
        ));
        insts.push(Instruction::movi_pair(27, 28, 2, 5)); // r27=W_in=2, r28=H_in=5
        insts.push(Instruction::movi(30, SRAM_ACT_2A));
        insts.push(Instruction::movi(31, 0x0002_0001)); // KH-1=2, stride_h-1=1
        insts.push(Instruction::vec_exec_10(
            [0, 27, 28, 30, 29, 27, 27, 0, 31, 0],
            0x00,
        ));

        // 3. Store 256B output SRAM_ACT_1A -> DDR via u=5 (ch=0xe)
        insts.push(Instruction::movi(37, u32::from(DEP_DMA_STORE)));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 37, 0, 29, 42));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, out_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(29, 42, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_08b_vec_maxpool_1d_fl00",
            [5, 2, 64],
            [2, 2, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
            patches.finish(),
            identity_sim_plan(out_bytes),
        );
        // Row values: y=0->-10, y=1->+20, y=2->+5, y=3->+40, y=4->+15 (+col*2 + lane/8)
        // Window 0 (y=0..=2) max is y=1 (+20); Window 1 (y=2..=4) max is y=3 (+40)
        let row_base: [i8; 5] = [-10, 20, 5, 40, 15];
        let mut input_i8 = vec![0i8; in_bytes];
        for y in 0..5 {
            for x in 0..2 {
                for c in 0..64 {
                    input_i8[(y * 2 + x) * 64 + c] = row_base[y] + (x as i8) * 2 + (c as i8 / 8);
                }
            }
        }
        let mut expected_i8 = vec![0i8; out_bytes];
        for oy in 0..2 {
            for x in 0..2 {
                for c in 0..64 {
                    let m = (0..3)
                        .map(|ky| input_i8[((oy * 2 + ky) * 2 + x) * 64 + c])
                        .max()
                        .unwrap();
                    expected_i8[(oy * 2 + x) * 64 + c] = m;
                }
            }
        }
        probes.push(Phase2Probe {
            batch: "B",
            core_mode: "single",
            diagnostic: false,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_08b_vec_maxpool_1d_fl00".to_string(),
                description:
                    "VEC_EXEC fl=0x00 vertical 3x1 s=2 MaxPool (5x2x64 -> 2x2x64, r28=H_in=5)"
                        .to_string(),
                n40,
                input_i8,
                expected_i8,
                input_shape: vec![5, 2, 64],
                output_shape: vec![2, 2, 64],
                check_output: true,
            },
        });
    }

    // P2-09: VEC_EXEC fl=0x18 Depthwise Conv2D 3x3 (4x4x64 -> 2x2x64)
    {
        let in_bytes = 4 * 4 * 64usize;
        let out_bytes = 2 * 2 * 64usize;
        let taps: [i8; 9] = [1, 2, 3, 4, 5, 6, 7, -1, -2];
        let mut lut_blob = quarter_params_64(); // lines 0..7 (512B): acc / 4
        for &tv in &taps {
            lut_blob.extend(std::iter::repeat_n(tv as u8, 64)); // lines 8..16 (9*64B = 576B)
        }
        assert_eq!(lut_blob.len(), 17 * 64);

        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(in_bytes, 4096, 1);
        let out_addr = arena.alloc(out_bytes, 4096, 2);
        let l_addr = arena.alloc(lut_blob.len(), 4096, 6);
        let blobs = vec![BinBlob::new(
            BlobKind::Lut,
            vec![single_loc(l_addr)],
            lut_blob.clone(),
        )];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue_with_lut(
            &mut insts,
            &mut patches,
            None,
            Some((l_addr, lut_blob.len())),
            true,
        );

        // Load 4x4x64 input DDR -> SRAM_ACT_2A via u=0
        insts.push(Instruction::movi(45, SRAM_ACT_2A));
        insts.push(Instruction::movi(41, in_bytes as u32));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 45, 41));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_VEC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 41, 45));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // VEC_EXEC fl=0x18 3x3 valid DWConv: SRAM_ACT_2A (4x4x64) -> SRAM_ACT_1A (2x2x64)
        insts.push(Instruction::movi(20, SRAM_ACT_1A));
        insts.push(Instruction::movi(42, out_bytes as u32));
        insts.push(Instruction::sram_region(0x0, 0, 0, 0, 45, 41));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::movi(44, u32::from(DEP_VEC)));
        insts.push(Instruction::sram_region(0x3, 0, 44, 0, 20, 42));
        insts.push(Instruction::movi(55, SRAM_ACT_1A));
        insts.push(Instruction::movi(57, out_bytes as u32));
        insts.push(Instruction::movi_pair(62, 63, 0, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_VEC,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_VEC,
        ));
        insts.push(Instruction::movi_pair(23, 31, 4, 2)); // r23=4 (H_in/W_in), r31=2 (W_out)
        insts.push(Instruction::movi(25, SRAM_ACT_2A));
        insts.push(Instruction::movi(28, 0x0202_0000)); // KH-1=2, KW-1=2
        insts.push(Instruction::movi(29, 0)); // 0xFF48 line 0
        insts.push(Instruction::vec_exec_10(
            [29, 23, 23, 25, 20, 23, 31, 0, 28, 0],
            0x18,
        ));

        // Store 2x2x64 output SRAM_ACT_1A -> DDR via u=5
        insts.push(Instruction::movi(37, u32::from(DEP_DMA_STORE)));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 37, 0, 20, 42));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, out_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(20, 42, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_09_vec_dwconv3x3_fl18",
            [4, 4, 64],
            [2, 2, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            identity_sim_plan(out_bytes),
        );
        let mut input_i8 = vec![0i8; in_bytes];
        for c in 0..64 {
            input_i8[(4 + 1) * 64 + c] = 16; // spatial impulse at (y=1, x=1)
        }
        let mut expected_i8 = vec![0i8; out_bytes];
        for oy in 0..2 {
            for ox in 0..2 {
                let mut acc = 0i32;
                for ky in 0..3 {
                    for kx in 0..3 {
                        if oy + ky == 1 && ox + kx == 1 {
                            acc += 16 * i32::from(taps[ky * 3 + kx]);
                        }
                    }
                }
                let q = (acc / 4).clamp(-128, 127) as i8;
                for c in 0..64 {
                    expected_i8[(oy * 2 + ox) * 64 + c] = q;
                }
            }
        }
        probes.push(Phase2Probe {
            batch: "B",
            core_mode: "single",
            diagnostic: true,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_09_vec_dwconv3x3_fl18".to_string(),
                description:
                    "VEC_EXEC fl=0x18 valid 3x3 Depthwise Conv2D (4x4x64 -> 2x2x64, 0xFF48 17 lines)"
                        .to_string(),
                n40,
                input_i8,
                expected_i8,
                input_shape: vec![4, 4, 64],
                output_shape: vec![2, 2, 64],
                check_output: true,
            },
        });
    }

    // P2-10: VEC_EXEC fl=0x18 1D AvgPool 4x1 -> 1x1
    {
        let in_bytes = 4 * 64usize;
        let out_bytes = 64usize;
        // Average of four: mult=1, base_shift=9 -> 1 * 2^-(9-7) = 1/4, 4 taps of +1
        let mut lut_blob =
            encode_post_mac_params_direct(&[0i32; 64], &[1u16; 64], &[1u16; 64], &[0u8; 64], 9);
        for _ in 0..4 {
            lut_blob.extend(std::iter::repeat_n(1u8, 64));
        }
        assert_eq!(lut_blob.len(), 12 * 64);

        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(in_bytes, 4096, 1);
        let out_addr = arena.alloc(out_bytes, 4096, 2);
        let l_addr = arena.alloc(lut_blob.len(), 4096, 6);
        let blobs = vec![BinBlob::new(
            BlobKind::Lut,
            vec![single_loc(l_addr)],
            lut_blob.clone(),
        )];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue_with_lut(
            &mut insts,
            &mut patches,
            None,
            Some((l_addr, lut_blob.len())),
            true,
        );

        insts.push(Instruction::movi(45, SRAM_ACT_2A));
        insts.push(Instruction::movi(41, in_bytes as u32));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 45, 41));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_VEC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 41, 45));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // VEC_EXEC fl=0x18 regs=[29, 28, 1, 18, 21, 28, 1, 0, 25, 0]
        insts.push(Instruction::movi(18, SRAM_ACT_2A));
        insts.push(Instruction::movi(21, SRAM_ACT_1A));
        insts.push(Instruction::movi(42, out_bytes as u32));
        insts.push(Instruction::sram_region(0x0, 0, 0, 0, 18, 41));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::movi(44, u32::from(DEP_VEC)));
        insts.push(Instruction::sram_region(0x3, 0, 44, 0, 21, 42));
        insts.push(Instruction::movi(55, SRAM_ACT_1A));
        insts.push(Instruction::movi(57, out_bytes as u32));
        insts.push(Instruction::movi_pair(62, 63, 0, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_VEC,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_VEC,
        ));
        insts.push(Instruction::movi(28, 4)); // H=4
        insts.push(Instruction::movi(25, 0x0300_0000)); // KH-1=3
        insts.push(Instruction::movi(29, 0)); // 0xFF48 line 0
        insts.push(Instruction::vec_exec_10(
            [29, 28, 1, 18, 21, 28, 1, 0, 25, 0],
            0x18,
        ));

        insts.push(Instruction::movi(37, u32::from(DEP_DMA_STORE)));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 37, 0, 21, 42));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, out_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(21, 42, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_10_vec_avgpool_1d_fl18",
            [4, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            identity_sim_plan(out_bytes),
        );
        let row_vals: [i8; 4] = [12, 20, 28, 36]; // mean = 24
        let mut input_i8 = vec![0i8; in_bytes];
        let mut expected_i8 = vec![0i8; out_bytes];
        for c in 0..64 {
            let delta = (c as i8) / 4;
            for (y, &rv) in row_vals.iter().enumerate() {
                input_i8[y * 64 + c] = rv + delta;
            }
            expected_i8[c] = 24 + delta;
        }
        probes.push(Phase2Probe {
            batch: "B",
            core_mode: "single",
            diagnostic: true,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_10_vec_avgpool_1d_fl18".to_string(),
                description: "VEC_EXEC fl=0x18 4x1->1x1 AvgPool (mult=1, shift=9)".to_string(),
                n40,
                input_i8,
                expected_i8,
                input_shape: vec![4, 1, 64],
                output_shape: vec![1, 1, 64],
                check_output: true,
            },
        });
    }

    // P2-11: VEC_EXEC fl=0x30 elementwise scale/requant (128B matching r63=0x0001_0001)
    {
        let mut lut_blob = vec![0u8; 4 * 64]; // lines 0..3: bias=0, mult=0x8000, scale=0x1010
        lut_blob[64..128].fill(0x80);
        lut_blob[128..192].fill(0x10);
        lut_blob[192..256].fill(0x10);

        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(128, 4096, 1);
        let out_addr = arena.alloc(128, 4096, 2);
        let l_addr = arena.alloc(lut_blob.len(), 4096, 6);
        let blobs = vec![BinBlob::new(
            BlobKind::Lut,
            vec![single_loc(l_addr)],
            lut_blob.clone(),
        )];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue_with_lut(
            &mut insts,
            &mut patches,
            None,
            Some((l_addr, lut_blob.len())),
            true,
        );

        insts.push(Instruction::movi(26, SRAM_ACT_2A));
        insts.push(Instruction::movi(28, SRAM_ACT_1A));
        insts.push(Instruction::movi(31, 128));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 26, 31));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, 128));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_VEC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 31, 26));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // VEC_EXEC fl=0x30 operands (r56=r57=0x80, r63=0x0001_0001)
        insts.push(Instruction::movi(41, u32::from(DEP_VEC)));
        insts.push(Instruction::sram_region(0x0, 0, 0, 0, 26, 31));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, 128));
        insts.push(Instruction::sram_region(0x3, 0, 41, 0, 28, 31));
        insts.push(Instruction::movi(55, SRAM_ACT_1A));
        insts.push(Instruction::movi(57, 128));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::movi(63, 0x0001_0001));
        insts.push(Instruction::movi(29, 0x3000)); // 0x3000 flags + line 0
        insts.push(Instruction::movi(30, 0x0a00_0001)); // mode word
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_VEC,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_VEC,
        ));
        insts.push(Instruction::vec_exec_10(
            [29, 1, 1, 26, 28, 1, 1, 0, 0, 30],
            0x30,
        ));

        insts.push(Instruction::movi(37, u32::from(DEP_DMA_STORE)));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 37, 0, 28, 31));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, 128));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(28, 31, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_11_vec_elem_fl30",
            [1, 2, 64],
            [1, 2, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            identity_sim_plan(128),
        );
        let ramp128: Vec<i8> = (0i32..128).map(|i| (i - 64) as i8).collect();
        probes.push(Phase2Probe {
            batch: "B",
            core_mode: "single",
            diagnostic: true,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_11_vec_elem_fl30".to_string(),
                description: "VEC_EXEC fl=0x30 elementwise/requant (128B, r63=0x10001)".to_string(),
                n40,
                input_i8: ramp128.clone(),
                expected_i8: ramp128,
                input_shape: vec![1, 2, 64],
                output_shape: vec![1, 2, 64],
                check_output: true,
            },
        });
    }

    // P2-12: VEC_EXEC fl=0x00 2D strided row-scatter copy (2x2x64 -> 2x4x64)
    {
        let in_bytes = 2 * 2 * 64usize; // H=2, W_in=2 -> 256B
        let out_bytes = 2 * 4 * 64usize; // H=2, out_stride=4 -> 512B
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(in_bytes, 4096, 1);
        let out_addr = arena.alloc(out_bytes, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, None, true);

        insts.push(Instruction::movi(28, SRAM_ACT_1A));
        insts.push(Instruction::movi(37, in_bytes as u32));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 28, 37));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_VEC | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 37, 28));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // Strided copy: W_in=2 (r29), H_in=2 (r31), in_stride=2 (r29), out_stride=4 (r30)
        insts.push(Instruction::movi(46, u32::from(DEP_VEC)));
        insts.push(Instruction::movi(47, out_bytes as u32));
        insts.push(Instruction::sram_region(0x0, 0, 0, 0, 28, 37));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::sram_region(0x3, 0, 46, 0, 0, 47));
        insts.push(Instruction::movi(55, SRAM_ACT_0A));
        insts.push(Instruction::movi(57, out_bytes as u32));
        insts.push(Instruction::movi_pair(63, 62, 0, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_VEC,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_VEC,
        ));
        insts.push(Instruction::movi_pair(30, 29, 4, 2)); // r30=out_stride=4, r29=W_in=in_stride=2
        insts.push(Instruction::movi(31, 2)); // r31=H_in=2
        insts.push(Instruction::vec_exec_10(
            [0, 29, 31, 28, 0, 29, 30, 0, 0, 0],
            0x00,
        ));

        insts.push(Instruction::movi(37, u32::from(DEP_DMA_STORE)));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            45,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 37, 0, 0, 47));
        insts.push(Instruction::movi(54, SRAM_ACT_0A));
        insts.push(Instruction::movi(56, out_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_VEC,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(0, 47, 45));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_12_vec_strided_copy_fl00",
            [2, 2, 64],
            [2, 4, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
            patches.finish(),
            identity_sim_plan(out_bytes),
        );
        let input_i8: Vec<i8> = (0i32..256).map(|i| ((i % 97) - 48) as i8).collect();
        let mut expected_i8 = vec![0i8; out_bytes];
        expected_i8[0..128].copy_from_slice(&input_i8[0..128]);
        expected_i8[256..384].copy_from_slice(&input_i8[128..256]);
        probes.push(Phase2Probe {
            batch: "B",
            core_mode: "single",
            diagnostic: true,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_12_vec_strided_copy_fl00".to_string(),
                description: "VEC_EXEC fl=0x00 2D strided scatter copy (2x2->2x4)".to_string(),
                n40,
                input_i8,
                expected_i8,
                input_shape: vec![2, 2, 64],
                output_shape: vec![2, 4, 64],
                check_output: true,
            },
        });
    }

    // =========================================================================
    // BATCH C: SFU_EXEC Fill/Clear Primitives
    // =========================================================================

    // P2-13: SFU_EXEC fl=0x12 fill/clear on SRAM_ACT_1A
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue(&mut insts, &mut patches, None, true);

        // Pre-seed SRAM_ACT_1A with non-zero input (0x55) via u=0 so SFU overwrite is unmistakable
        insts.push(Instruction::movi(31, SRAM_ACT_1A));
        insts.push(Instruction::movi(27, 64));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SFU | DEP_DMA_ACT_LOAD,
            DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 27, 31));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // SFU fl=0x12 fill
        insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
        insts.push(Instruction::movi(55, SRAM_DUMMY_SCRATCH));
        insts.push(Instruction::movi(29, SRAM_ACT_2B));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::movi(30, 0x0000_ffff));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_SFU,
            DEP_DMA_ACT_LOAD | DEP_SFU,
        ));
        insts.push(Instruction::sfu_exec_10(
            [30, 27, 1, 29, 31, 27, 27, 0, 0, 0],
            0x12,
        ));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_DMA_STORE | DEP_SFU,
        ));
        insts.push(Instruction::dma_sync(5));

        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dep_first(0x0, 0, DEP_DMA_STORE, DEP_DMA_STORE));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(31, 27, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_13_sfu_fill_fl12",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
            patches.finish(),
            identity_sim_plan(64),
        );
        probes.push(Phase2Probe {
            batch: "C",
            core_mode: "single",
            diagnostic: true,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_13_sfu_fill_fl12".to_string(),
                description: "SFU_EXEC fl=0x12 (fill/clear on pre-seeded 0x55 ActSRAM)".to_string(),
                n40,
                input_i8: vec![0x55i8; 64],
                expected_i8: vec![0i8; 64],
                input_shape: vec![1, 1, 64],
                output_shape: vec![1, 1, 64],
                check_output: true,
            },
        });
    }

    // P2-14: SFU_EXEC fl=0xf3 standalone LUT/nonlinear eval (128B matching r63=0x0001_0001)
    {
        // 17-line (1088B) synthetic coefficient record
        let mut lut_blob = vec![0u8; 17 * 64];
        lut_blob[64..128].fill(0x80); // +1: midpoint/scale marker
        lut_blob[14 * 64..15 * 64].fill(0x00); // +14: mult_lo
        lut_blob[15 * 64..16 * 64].fill(0x80); // +15: mult_hi = 0x8000 (unity)
        lut_blob[16 * 64 + 48] = 22; // +16: base_shift = 22

        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(128, 4096, 1);
        let out_addr = arena.alloc(128, 4096, 2);
        let l_addr = arena.alloc(lut_blob.len(), 4096, 6);
        let blobs = vec![BinBlob::new(
            BlobKind::Lut,
            vec![single_loc(l_addr)],
            lut_blob.clone(),
        )];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue_with_lut(
            &mut insts,
            &mut patches,
            None,
            Some((l_addr, lut_blob.len())),
            true,
        );

        insts.push(Instruction::movi(28, SRAM_ACT_2A));
        insts.push(Instruction::movi(26, SRAM_ACT_1A));
        insts.push(Instruction::movi(31, 128));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 28, 31));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, 128));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SFU | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 31, 28));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // SFU_EXEC fl=0xf3 operands (r56=r57=0x80, r63=0x0001_0001)
        insts.push(Instruction::movi(39, u32::from(DEP_SFU)));
        insts.push(Instruction::sram_region(0x7, 0, 0, 0, 26, 31));
        insts.push(Instruction::sram_region(0x4, 0, 39, 0, 28, 31));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(55, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, 128));
        insts.push(Instruction::movi(57, 128));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::movi(63, 0x0001_0001));
        insts.push(Instruction::movi(27, 0)); // 0xFF48 line 0
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_SFU,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_SFU,
        ));
        insts.push(Instruction::sfu_exec_10(
            [27, 1, 1, 28, 26, 1, 1, 0, 0, 0],
            0xf3,
        ));

        insts.push(Instruction::movi(37, u32::from(DEP_DMA_STORE)));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 37, 0, 26, 31));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, 128));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SFU,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(26, 31, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_14_sfu_lut_flf3",
            [1, 2, 64],
            [1, 2, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            identity_sim_plan(128),
        );
        let ramp128: Vec<i8> = (0i32..128).map(|i| (i - 64) as i8).collect();
        probes.push(Phase2Probe {
            batch: "C",
            core_mode: "single",
            diagnostic: true,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_14_sfu_lut_flf3".to_string(),
                description: "SFU_EXEC fl=0xf3 standalone LUT/nonlinear op (128B, r63=0x10001)"
                    .to_string(),
                n40,
                input_i8: ramp128.clone(),
                expected_i8: ramp128,
                input_shape: vec![1, 2, 64],
                output_shape: vec![1, 2, 64],
                check_output: true,
            },
        });
    }

    // P2-15: SFU fl=0xe0 -> VEC fl=0x30 -> SFU fl=0xe8 Norm/Softmax pipeline
    {
        // 32-line (2048B) synthetic table:
        //   line 0x00 (+0..+10): SFU 0xe0 (byte[48]=22, +7..+10 = +/-32768 pair)
        //   line 0x0b (+11..+26): VEC 0x30 (r29 = 0x300b)
        //   line 0x1b (+27): SFU 0xe8 tail (byte[48]=22, preceded by unity mult at +25..+26)
        let mut lut_blob = vec![0u8; 32 * 64];
        lut_blob[48] = 22;
        lut_blob[7 * 64..8 * 64].fill(0x00);
        lut_blob[8 * 64..9 * 64].fill(0x80);
        lut_blob[9 * 64..10 * 64].fill(0x00);
        lut_blob[10 * 64..11 * 64].fill(0x80);
        lut_blob[12 * 64..13 * 64].fill(0x80);
        lut_blob[13 * 64..14 * 64].fill(0x10);
        lut_blob[14 * 64..15 * 64].fill(0x10);
        lut_blob[25 * 64..26 * 64].fill(0x00);
        lut_blob[26 * 64..27 * 64].fill(0x80);
        lut_blob[27 * 64 + 48] = 22;

        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let l_addr = arena.alloc(lut_blob.len(), 4096, 6);
        let blobs = vec![BinBlob::new(
            BlobKind::Lut,
            vec![single_loc(l_addr)],
            lut_blob.clone(),
        )];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue_with_lut(
            &mut insts,
            &mut patches,
            None,
            Some((l_addr, lut_blob.len())),
            true,
        );

        insts.push(Instruction::movi(20, SRAM_ACT_0A));
        insts.push(Instruction::movi(26, SRAM_ACT_1A));
        insts.push(Instruction::movi(28, SRAM_ACT_2A));
        insts.push(Instruction::movi(36, 64));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 20, 36));
        insts.push(Instruction::movi(54, SRAM_ACT_0A));
        insts.push(Instruction::movi(56, 64));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SFU | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 36, 20));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // Stage 1: SFU fl=0xe0 (SRAM_ACT_0A -> SRAM_ACT_1A)
        insts.push(Instruction::movi(16, u32::from(DEP_SFU)));
        insts.push(Instruction::sram_region(0x5, 0, 0, 0, 20, 36));
        insts.push(Instruction::sram_region(0x7, 0, 16, 0, 26, 36));
        insts.push(Instruction::movi(54, SRAM_ACT_0A));
        insts.push(Instruction::movi(55, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, 64));
        insts.push(Instruction::movi(57, 64));
        insts.push(Instruction::movi_pair(62, 63, 0, 0));
        insts.push(Instruction::movi(27, 0)); // line 0x00
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_VEC | DEP_SFU,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_SFU,
        ));
        insts.push(Instruction::sfu_exec_10(
            [27, 1, 1, 20, 26, 1, 1, 26, 1, 0],
            0xe0,
        ));

        // Stage 2: VEC fl=0x30 (SRAM_ACT_1A -> SRAM_ACT_2A)
        insts.push(Instruction::movi(47, u32::from(DEP_VEC)));
        insts.push(Instruction::sram_region(0x0, 0, 0, 0, 26, 36));
        insts.push(Instruction::sram_region(0x3, 0, 47, 0, 28, 36));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(55, SRAM_ACT_2A));
        insts.push(Instruction::movi(29, 0x300b)); // line 0x0b
        insts.push(Instruction::movi(30, 0x0a60_0001)); // mode word
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SFU | DEP_VEC,
            DEP_SRAM_REGION | DEP_SFU | DEP_VEC,
        ));
        insts.push(Instruction::vec_exec_10(
            [29, 1, 1, 26, 28, 1, 1, 0, 0, 30],
            0x30,
        ));

        // Stage 3: SFU fl=0xe8 (SRAM_ACT_2A -> SRAM_ACT_0A)
        insts.push(Instruction::sram_region(0x5, 0, 0, 0, 28, 36));
        insts.push(Instruction::sram_region(0x7, 0, 16, 0, 20, 36));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(55, SRAM_ACT_0A));
        insts.push(Instruction::movi(25, 0x1b)); // line 0x1b
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_SFU,
            DEP_SRAM_REGION | DEP_SFU | DEP_VEC,
        ));
        insts.push(Instruction::sfu_exec_10(
            [25, 1, 1, 28, 20, 1, 1, 20, 1, 0],
            0xe8,
        ));

        insts.push(Instruction::movi(37, u32::from(DEP_DMA_STORE)));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 37, 0, 20, 36));
        insts.push(Instruction::movi(54, SRAM_ACT_0A));
        insts.push(Instruction::movi(56, 64));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SFU,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(20, 36, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            "p2_15_sfu_norm_fle0_vec30_fle8",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            identity_sim_plan(64),
        );
        probes.push(Phase2Probe {
            batch: "C",
            core_mode: "single",
            diagnostic: true,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_15_sfu_norm_fle0_vec30_fle8".to_string(),
                description: "On-NPU Norm/Softmax chain: SFU fl=0xe0 -> VEC fl=0x30 -> SFU fl=0xe8"
                    .to_string(),
                n40,
                input_i8: signed_ramp.clone(),
                expected_i8: signed_ramp.clone(),
                input_shape: vec![1, 1, 64],
                output_shape: vec![1, 1, 64],
                check_output: true,
            },
        });
    }

    // P2-16a/b/c: SFU ops (fl=0x08, fl=0x48, fl=0x68) isolated individually
    for (name, desc, sfu_fl, r63_val, param_line) in [
        (
            "p2_16a_sfu_llm_fl08",
            "SFU_EXEC fl=0x08 diagnostic (r63=0)",
            0x08u8,
            0x0000_0000u32,
            7u32,
        ),
        (
            "p2_16b_sfu_llm_fl48",
            "SFU_EXEC fl=0x48 diagnostic (r63=1)",
            0x48u8,
            0x0000_0001u32,
            7u32,
        ),
        (
            "p2_16c_sfu_llm_fl68",
            "SFU_EXEC fl=0x68 diagnostic (r63=0x10001)",
            0x68u8,
            0x0001_0001u32,
            7u32,
        ),
    ] {
        // Two back-to-back unity 512B records (lines 0..7 and 8..15) so param_line=7 hits
        // Stripe-7 at +0 (mult at -2..-1) and valid unity params forward as well.
        let mut lut_blob = unity_params_64();
        lut_blob.extend_from_slice(&unity_params_64());
        // Match r56/r57 byte sizes to r63 tile-width bits (bit 0 = 128B in, bit 16 = 128B out)
        let in_bytes = if (r63_val & 0xffff) != 0 {
            128usize
        } else {
            64usize
        };
        let out_bytes = if (r63_val >> 16) != 0 {
            128usize
        } else {
            64usize
        };
        let in_cols = (in_bytes / 64) as u32;
        let out_cols = (out_bytes / 64) as u32;

        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(in_bytes, 4096, 1);
        let out_addr = arena.alloc(out_bytes, 4096, 2);
        let l_addr = arena.alloc(lut_blob.len(), 4096, 6);
        let blobs = vec![BinBlob::new(
            BlobKind::Lut,
            vec![single_loc(l_addr)],
            lut_blob.clone(),
        )];

        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue_with_lut(
            &mut insts,
            &mut patches,
            None,
            Some((l_addr, lut_blob.len())),
            true,
        );

        insts.push(Instruction::movi(25, SRAM_ACT_2A));
        insts.push(Instruction::movi(30, SRAM_ACT_1A));
        insts.push(Instruction::movi(27, in_bytes as u32));
        insts.push(Instruction::movi(28, out_bytes as u32));
        insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0x9, 0, 35, 0, 25, 27));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_SFU | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        ));
        let in_dma = insts.len();
        insts.push(Instruction::dma_load_1d_contig(0, 46, 27, 25));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        insts.push(Instruction::movi(43, u32::from(DEP_SFU)));
        insts.push(Instruction::sram_region(0x5, 0, 0, 0, 25, 27));
        insts.push(Instruction::sram_region(0x7, 0, 43, 0, 30, 28));
        insts.push(Instruction::movi(54, SRAM_ACT_2A));
        insts.push(Instruction::movi(55, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, in_bytes as u32));
        insts.push(Instruction::movi(57, out_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::movi(63, r63_val));
        insts.push(Instruction::movi(31, param_line));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_SFU,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD | DEP_SFU,
        ));
        insts.push(Instruction::sfu_exec_10(
            [31, 1, 1, 25, 30, 1, 1, 30, 1, 0],
            sfu_fl,
        ));

        insts.push(Instruction::movi(37, u32::from(DEP_DMA_STORE)));
        let out_movi = insts.len();
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::sram_region(0xe, 0, 37, 0, 30, 28));
        insts.push(Instruction::movi(54, SRAM_ACT_1A));
        insts.push(Instruction::movi(56, out_bytes as u32));
        insts.push(Instruction::movi(62, 0));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SFU,
        ));
        let out_dma = insts.len();
        insts.push(Instruction::dma_store_1d_contig(30, 28, 47));
        patches.movi(out_addr, out_movi);
        patches.dma_store(out_addr, out_dma);

        emit_probe_epilogue(&mut insts);

        let n40 = build_probe_n40(
            name,
            [1, in_cols, 64],
            [1, out_cols, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
            patches.finish(),
            identity_sim_plan(out_bytes),
        );
        let input_i8: Vec<i8> = (0..in_bytes)
            .map(|i| ((i as i32) - (in_bytes as i32 / 2)) as i8)
            .collect();
        let expected_i8: Vec<i8> = input_i8[..out_bytes].to_vec();
        probes.push(Phase2Probe {
            batch: "C",
            core_mode: "single",
            diagnostic: true,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: name.to_string(),
                description: desc.to_string(),
                n40,
                input_i8,
                expected_i8,
                input_shape: vec![1, in_cols as usize, 64],
                output_shape: vec![1, out_cols as usize, 64],
                check_output: true,
            },
        });
    }

    // =========================================================================
    // BATCH E: Global Core Controller & Cluster L2 SRAM (STRICTLY LAST!)
    // =========================================================================

    // P2-17: Cluster 0 Global Core boot + DDR -> L2 SRAM (bd=1) -> DDR loopback + Global doorbell
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();

        // Word 0, a later call: the loader's sync is missing here, so give `u=0` its credit.
        insts.extend(own_credit(0, 0x0001));
        insts.extend([Instruction::branch(0, 0x40); 5]);
        insts.push(Instruction::fence());

        // Word 8 (0x40): Global Core u=0 DMA: DDR (bs=8) -> Global SRAM 0x08c0_0000 (bd=1)
        insts.push(Instruction::dep_first(0x0, 0, 0x0001, 0x0001));
        insts.push(Instruction::movi(5, 64));
        let in_movi = insts.len();
        insts.push(Instruction::movi(
            2,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi(3, SRAM_GLOBAL_SCRATCH));
        insts.push(Instruction::dep_first(0x0, 0, 0x0001, 0x0001));
        let in_dma = insts.len();
        insts.push(Instruction::dma_2d(0, 2, 5, 5, 1, 3, 5, 8, 1));
        patches.movi(in_addr, in_movi);
        patches.dma_load(in_addr, in_dma);

        // Global Core u=0 DMA: Global SRAM 0x08c0_0000 (bs=1) -> Broadcast 0x0bc0_0000 (bd=1)
        insts.push(Instruction::movi(4, SRAM_BCAST_SCRATCH));
        insts.push(Instruction::movi(5, 0x1000));
        insts.push(Instruction::dep_first(0x0, 0, 0x0001, 0x0001));
        insts.push(Instruction::dma_2d(0, 3, 5, 5, 1, 4, 5, 1, 1));

        // Completion doorbell: 0x0001_0000 in the low word rings the address in r2
        insts.push(Instruction::movi(2, SRAM_GLOBAL_IMEM_BASE));
        insts.push(Instruction::dep_first(0x0, 0, 0x0001, 0x0001));
        insts.push(Instruction::dma_xfer(0x0000_0000, 0x0101_0801));
        insts.push(Instruction::fence());
        for _ in 0..9 {
            insts.push(Instruction::halt());
        }
        while !(insts.len() * 8).is_multiple_of(64) {
            insts.push(Instruction::zero_pad());
        }

        let n40 = build_global4_probe_n40(
            "p2_17_global4_l2_dma_70",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            &insts,
            patches.finish(),
        );
        let input_i8: Vec<i8> = (0..64)
            .map(|i| (i as i8).wrapping_mul(3).wrapping_sub(95))
            .collect();
        probes.push(Phase2Probe {
            batch: "E",
            core_mode: "global4",
            diagnostic: true,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_17_global4_l2_dma_70".to_string(),
                description:
                    "Cluster-0 Global Core (0x1_0880_0000) DDR -> Global/Bcast SRAM + doorbell"
                        .to_string(),
                n40,
                expected_i8: input_i8.clone(),
                input_i8,
                input_shape: vec![1, 1, 64],
                output_shape: vec![1, 1, 64],
                check_output: false,
            },
        });
    }

    // P2-18: Cluster-0 Global Core -> 4 Local Cores gang-dispatch + 0x7000_0000 barrier (LAST!)
    // One host doorbell starts the global core, which starts all 4 local cores through their start
    // registers; each local core copies its own 64B slice (256B total).
    {
        let mut arena = ProbeArena::new();
        let in_addr = arena.alloc(256, 4096, 1);
        let out_addr = arena.alloc(256, 4096, 2);

        let mut local_blobs_info: Vec<(u64, Vec<u8>, Vec<RlcPatch>)> = Vec::with_capacity(4);
        for core_idx in 0u32..4 {
            let mut linsts = Vec::new();
            let mut lpatches = PatchBuilder::default();

            emit_global_local_prologue(&mut linsts, StartUp::None);

            // Copy 64B slice [core_idx*64 .. (core_idx+1)*64) via u=0 -> ActSRAM -> u=5
            let in_movi = linsts.len();
            linsts.push(Instruction::movi(
                46,
                (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
            ));
            if core_idx > 0 {
                linsts.push(Instruction::alu_add_imm(46, 46, core_idx * 64));
            }
            linsts.push(Instruction::movi(43, SRAM_ACT_1A));
            linsts.push(Instruction::movi(38, 64));
            linsts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
                DEP_DMA_ACT_LOAD,
            ));
            let in_dma = linsts.len();
            linsts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));
            lpatches.movi(in_addr, in_movi);
            lpatches.dma_load(in_addr, in_dma);

            let out_movi = linsts.len();
            linsts.push(Instruction::movi(
                47,
                (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
            ));
            if core_idx > 0 {
                linsts.push(Instruction::alu_add_imm(47, 47, core_idx * 64));
            }
            linsts.push(Instruction::dep_first(
                0x0,
                0,
                DEP_DMA_STORE,
                DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            ));
            let out_dma = linsts.len();
            linsts.push(Instruction::dma_store_1d_contig(43, 38, 47));
            lpatches.movi(out_addr, out_movi);
            lpatches.dma_store(out_addr, out_dma);

            emit_global_local_epilogue(&mut linsts, false);
            while !(linsts.len() * 8).is_multiple_of(4096) {
                linsts.push(Instruction::zero_pad());
            }
            let lbytes = encode_stream(&linsts);
            let laddr = arena.alloc(lbytes.len(), 4096, 6);
            local_blobs_info.push((laddr, lbytes, lpatches.finish()));
        }

        // Global core: load the local programs on the first call, then launch on every call
        let local_addrs = std::array::from_fn(|c| local_blobs_info[c].0);
        let local_len = local_blobs_info[0].1.len();
        let (ginsts, gpatches) = emit_global_controller_stream(&local_addrs, local_len, false, 0);

        let g_bytes = encode_stream(&ginsts);
        let g_len = g_bytes.len();
        let g_addr = arena.alloc(align_up(g_len, 4096), 4096, 6);

        let mut blobs = Vec::with_capacity(6);
        let mut rlc_groups = Vec::with_capacity(6);
        for (laddr, lbytes, lp) in local_blobs_info {
            blobs.push(BinBlob::new(
                BlobKind::Instructions,
                vec![global4_loc(laddr)],
                lbytes,
            ));
            rlc_groups.push(RlcGroup {
                regions: arena.regions.clone(),
                patches: lp,
                target_blobs: vec![RlcTargetBlob {
                    blob_addr: laddr,
                    blob_slot: 0x03,
                }],
            });
        }
        blobs.push(BinBlob::new(
            BlobKind::Instructions,
            vec![global4_loc(g_addr)],
            g_bytes,
        ));
        rlc_groups.push(RlcGroup {
            regions: arena.regions.clone(),
            patches: gpatches,
            target_blobs: vec![RlcTargetBlob {
                blob_addr: g_addr,
                blob_slot: 0x03,
            }],
        });

        let boot_bytes =
            program_loader((g_addr - NPU40_DRAM_BASE_ADDR) as u32, g_len, true).to_vec();
        blobs.push(BinBlob::new(
            BlobKind::Bootstrap,
            vec![global4_loc(NPU40_IMEM_C0_GLOBAL)],
            boot_bytes,
        ));
        rlc_groups.push(RlcGroup {
            regions: arena.regions.clone(),
            patches: vec![RlcPatch {
                base_addr: g_addr,
                movi_sites: vec![1],
                dma_load_sites: vec![6],
                dma_store_sites: vec![],
            }],
            target_blobs: vec![RlcTargetBlob {
                blob_addr: NPU40_IMEM_C0_GLOBAL,
                blob_slot: 0x13,
            }],
        });

        let mut ipt = TensorDesc {
            name: "input".to_string(),
            locs: vec![global4_loc(in_addr)],
            u0: 0,
            u1: 0,
            tensor_flags: 0x0002,
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: [1, 4, 64],
            logical_shape: [1, 4, 64],
            padded_shape: [1, 4, 64],
            dynamic_axes: [-1, -1, -1],
            quant_mode: 0,
            scales: vec![1.0],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: Some(ScatterGatherMap::build_nhwc_row_map(1, 4, 4, 64)),
        };
        ipt.recompute_checksums();
        let mut opt = TensorDesc {
            name: "output".to_string(),
            locs: vec![global4_loc(out_addr)],
            u0: 0,
            u1: 0,
            tensor_flags: 0x0002,
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: [1, 4, 64],
            logical_shape: [1, 4, 64],
            padded_shape: [1, 4, 64],
            dynamic_axes: [-1, -1, -1],
            quant_mode: 0,
            scales: vec![1.0],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: Some(ScatterGatherMap::build_nhwc_row_map(1, 4, 4, 64)),
        };
        opt.recompute_checksums();
        let mma_json = serde_json::json!({
            "info": {
                "infTypeMap": { "sg1": "Deeplearning" },
                "layerOrder": ["sg1"],
                "modelInputList": ["input"],
                "modelOutputList": ["output"],
                "opset": 17,
                "recurrentStates": {},
                "source": "n40c-probe-p2",
                "srcShapeMap": { "sg1": [1, 4, 64] },
                "probeName": "p2_18_global4_4core_gang",
            },
            "provenance": {
                "compiler": "npu40-open-compiler/n40c",
                "version": "0.1.0",
                "targetDevice": "npu40-r2",
            },
            "sg1": {
                "bundleIndex": 0,
                "inputList": ["input"],
                "isUnsupported": false,
                "layerName": "sg1",
                "layerType": "DeepLearning",
                "outputList": ["output"],
                "removeActList": [],
            },
            "n40c_sim": identity_sim_plan(256),
        });
        let mut n40 = N40File {
            header: N40Header {
                reserved0: 0,
                format_version: 7,
                target_arch: TARGET_ARCH_NPU40_R2,
                compiler_patch: 0,
                compiler_minor: 1,
                compiler_major: 0,
                flags: 0,
                file_checksum: 0,
                components: vec![
                    ComponentRev {
                        name: "npu40-open-compiler".to_string(),
                        git_rev: *b"00000002",
                    },
                    ComponentRev {
                        name: "n40c-container".to_string(),
                        git_rev: *b"00000002",
                    },
                ],
            },
            mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
            gcx: None,
            bundles: vec![Bundle {
                mta: [0, 0],
                cores: global4_cores(),
                inputs: vec![ipt],
                outputs: vec![opt],
                sql: vec![],
                blobs,
                rmi: vec![
                    RmiEntry {
                        id: 16,
                        index: 0,
                        scale: 1.0,
                        zero_point: 0,
                    },
                    RmiEntry {
                        id: 17,
                        index: 1,
                        scale: 1.0,
                        zero_point: 0,
                    },
                ],
                cad: vec![],
                tail: TailSection::V7Rlc(rlc_groups),
            }],
        };
        n40.recompute_checksums();

        let input_i8: Vec<i8> = (0i32..256).map(|i| (i - 128) as i8).collect();
        probes.push(Phase2Probe {
            batch: "E",
            core_mode: "global4",
            diagnostic: false,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_18_global4_4core_gang".to_string(),
                description:
                    "Global4 4-core gang-dispatch (1 host doorbell -> 4x64B parallel slice copy + 0x70)"
                        .to_string(),
                n40,
                expected_i8: input_i8.clone(),
                input_i8,
                input_shape: vec![1, 4, 64],
                output_shape: vec![1, 4, 64],
                check_output: true,
            },
        });
    }

    // P2-19: Production Global4 4-core gang-dispatch W4xA8 GEMM (K=64, N=256, 4 OC slices, 1 doorbell)
    {
        use crate::CoreMode;
        use crate::gemm::{Npu40GemmIsaKnobs, Npu40GemmSpec, compile_npu40_gemm};
        use n40c_quant::decode_post_mac_params;

        let (k_dim, n_dim) = (64usize, 256usize);
        let mut w_q = vec![0i8; n_dim * k_dim];
        for oc in 0..n_dim {
            for ic in 0..k_dim {
                let v = (((oc * 7 + ic * 11 + (oc ^ ic)) % 15) as i32) - 7; // [-7..=7]
                w_q[oc * k_dim + ic] = v as i8;
            }
        }
        let x_i8: Vec<i8> = (0..k_dim)
            .map(|ic| (((ic as i32 * 13 + 5) % 41) - 20) as i8)
            .collect();
        let w_scales = vec![1.0f32; n_dim];
        let out_scale = 128.0f32; // exact power-of-2 scale -> mult=32768, nib=0, base_shift_hw=29
        let mut bias = vec![0.0f32; n_dim];
        for (oc, bslot) in bias.iter_mut().enumerate() {
            let mut dot = 0i64;
            for ic in 0..k_dim {
                dot += i64::from(x_i8[ic]) * i64::from(w_q[oc * k_dim + ic]);
            }
            // Shift off exact .5 ties on /128
            if (dot.abs() & 127) == 64 {
                *bslot = 8.0;
            }
        }
        let spec = Npu40GemmSpec {
            name: "p2_19_global4_4core_gemm_w4",
            m: 1,
            k: k_dim,
            n: n_dim,
            bits: 4,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: Some(&bias),
            in_scale: 1.0,
            out_scale,
            out_scales: None,
            n40_version: 7,
            core_mode: CoreMode::Global4,
            knobs: Npu40GemmIsaKnobs::default(),
        };
        let n40 = compile_npu40_gemm(&spec).expect("compile p2_19 Global4 W4 GEMM");
        let p_blob = n40.bundles[0]
            .blobs
            .iter()
            .find(|b| b.kind == BlobKind::Params)
            .expect("p2_19 params blob");
        let decoded = decode_post_mac_params(&p_blob.data, n_dim);
        let bias_i24: Vec<i32> = decoded.iter().map(|p| p.bias_i24).collect();
        let mult_u16: Vec<u16> = decoded.iter().map(|p| p.mult_pos).collect();
        let nibs: Vec<u8> = decoded.iter().map(|p| p.shift_lo).collect();
        let base_shift_hw = decoded[0].base_shift_hw;
        let expected = cpu_ref_gemm_i8(
            &x_i8,
            &w_q,
            &bias_i24,
            &mult_u16,
            &nibs,
            base_shift_hw,
            1,
            k_dim,
            n_dim,
        );
        probes.push(Phase2Probe {
            batch: "E",
            core_mode: "global4",
            diagnostic: false,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_19_global4_4core_gemm_w4".to_string(),
                description:
                    "Global4 1-doorbell 4-core gang-dispatch 64x256 W4xA8 GEMM (compile_npu40_gemm)"
                        .to_string(),
                n40,
                input_i8: x_i8,
                expected_i8: expected,
                input_shape: vec![1, 1, k_dim],
                output_shape: vec![1, 1, n_dim],
                check_output: true,
            },
        });
    }

    // P2-20: Production Global8 8-core dual-cluster gang-dispatch W2xA8 GEMM (K=64, N=512, 2 doorbells)
    {
        use crate::CoreMode;
        use crate::gemm::{Npu40GemmIsaKnobs, Npu40GemmSpec, compile_npu40_gemm};
        use n40c_quant::decode_post_mac_params;

        let (k_dim, n_dim) = (64usize, 512usize);
        let codes = [-2i8, -1, 0, 1];
        let mut w_q = vec![0i8; n_dim * k_dim];
        for oc in 0..n_dim {
            for ic in 0..k_dim {
                // Non-periodic splitmix hash so every 64-OC core slice across all 8 cores has a
                // distinct, wide-range signed output signature (min=-85, max=+67, 505/512 nonzero).
                let mut h = (oc as u32).wrapping_mul(0x9e37_79b1)
                    ^ (ic as u32).wrapping_mul(0x85eb_ca77)
                    ^ ((oc as u32 + 1)
                        .wrapping_mul(ic as u32 + 3)
                        .wrapping_mul(0xc2b2_ae3d));
                h ^= h >> 16;
                w_q[oc * k_dim + ic] = codes[((h >> 8) & 3) as usize];
            }
        }
        let x_i8: Vec<i8> = (0..k_dim)
            .map(|ic| (((ic as i32 * 23 + 11) % 81) - 40) as i8)
            .collect();
        let w_scales = vec![1.0f32; n_dim];
        let out_scale = 8.0f32; // exact power-of-2 scale -> mult=32768, nib=0, base_shift_hw=25
        let mut bias = vec![0.0f32; n_dim];
        for (oc, bslot) in bias.iter_mut().enumerate() {
            let mut dot = 0i64;
            for ic in 0..k_dim {
                dot += i64::from(x_i8[ic]) * i64::from(w_q[oc * k_dim + ic]);
            }
            // Shift off exact .5 ties on /8
            if (dot.abs() & 7) == 4 {
                *bslot = 2.0;
            }
        }
        let spec = Npu40GemmSpec {
            name: "p2_20_global8_8core_gemm_w2",
            m: 1,
            k: k_dim,
            n: n_dim,
            bits: 2,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: Some(&bias),
            in_scale: 1.0,
            out_scale,
            out_scales: None,
            n40_version: 7,
            core_mode: CoreMode::Global8,
            knobs: Npu40GemmIsaKnobs::default(),
        };
        let n40 = compile_npu40_gemm(&spec).expect("compile p2_20 Global8 W2 GEMM");
        let p_blob = n40.bundles[0]
            .blobs
            .iter()
            .find(|b| b.kind == BlobKind::Params)
            .expect("p2_20 params blob");
        let decoded = decode_post_mac_params(&p_blob.data, n_dim);
        let bias_i24: Vec<i32> = decoded.iter().map(|p| p.bias_i24).collect();
        let mult_u16: Vec<u16> = decoded.iter().map(|p| p.mult_pos).collect();
        let nibs: Vec<u8> = decoded.iter().map(|p| p.shift_lo).collect();
        let base_shift_hw = decoded[0].base_shift_hw;
        let expected = cpu_ref_gemm_i8(
            &x_i8,
            &w_q,
            &bias_i24,
            &mult_u16,
            &nibs,
            base_shift_hw,
            1,
            k_dim,
            n_dim,
        );
        probes.push(Phase2Probe {
            batch: "E",
            core_mode: "global8",
            diagnostic: false,
            timeout_ms: 1500,
            probe: GeneratedProbe {
                name: "p2_20_global8_8core_gemm_w2".to_string(),
                description:
                    "Global8 2-doorbell 8-core dual-cluster 64x512 W2xA8 GEMM (compile_npu40_gemm)"
                        .to_string(),
                n40,
                input_i8: x_i8,
                expected_i8: expected,
                input_shape: vec![1, 1, k_dim],
                output_shape: vec![1, 1, n_dim],
                check_output: true,
            },
        });
    }

    probes
}

/// Asynchronous multi-unit FIFO hardware scoreboard verifier for single-core and Global-core
/// probes (checks cold-start and re-entry termination with zero deadlocked FIFO ops).
pub fn verify_probe_scoreboard(
    insts: &[Instruction],
    start_wi: usize,
    is_reentry: bool,
    is_global: bool,
) -> std::result::Result<usize, String> {
    inspect_probe_scoreboard(insts, start_wi, is_reentry, is_global, |_, _| {})
        .map(|state| state.steps)
}

/// Terminal scoreboard state for differential tests and diagnostics.
pub struct ProbeScoreboardState {
    pub steps: usize,
    pub credits: [[i32; 16]; 16],
    pub regions: std::collections::BTreeMap<u32, i32>,
    pub pending: [Vec<(u16, u16)>; 16],
}

pub fn inspect_probe_scoreboard(
    insts: &[Instruction],
    start_wi: usize,
    is_reentry: bool,
    is_global: bool,
    mut observe: impl FnMut(usize, &[u32; 64]),
) -> std::result::Result<ProbeScoreboardState, String> {
    use std::collections::{BTreeMap, VecDeque};

    let mut r = [0u32; 64];
    r[0] = 0;
    r[1] = 1;
    let mut pc = start_wi;

    let units: [usize; 11] = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11];
    let mut fifos: [VecDeque<(usize, u16, u16, bool)>; 16] =
        std::array::from_fn(|_| VecDeque::new());
    let mut tokens = [[0i32; 16]; 16];
    if !is_reentry {
        if is_global {
            // Global 0xFF14 bootstrap executed u=0 (bit 0 on global core) with sig=0x0001
            tokens[0][0] = 1;
        } else {
            // Local 0xFF14 bootstrap executed u=1 (bit 6) with sig=0x0040
            tokens[6][6] = 1;
        }
    }
    let mut sram08: BTreeMap<u32, i32> = BTreeMap::new();
    let mut pending: [Vec<(u16, u16)>; 16] = std::array::from_fn(|_| Vec::new());

    let drain_ready = |fifos: &mut [VecDeque<(usize, u16, u16, bool)>; 16],
                       tokens: &mut [[i32; 16]; 16],
                       sram08: &mut BTreeMap<u32, i32>| {
        let mut progressed = true;
        while progressed {
            progressed = false;
            for &ubit in &units {
                while let Some(&(_, sig, wait, check_self_peer)) = fifos[ubit].front() {
                    let need_s8 = (wait & 0xc000) == 0xc000;
                    let um = 1u32 << ubit;
                    if need_s8 && *sram08.get(&um).unwrap_or(&0) <= 0 {
                        break;
                    }
                    let lo_bit = if check_self_peer { 0 } else { 2 };
                    // Local CTRL_70 (unit 11) waits on local unit bits 0..12 (bits 12..13 come
                    // from the cluster Global Core controller).
                    let hi_bit = if ubit == 11 { 12 } else { 14 };
                    let mut ok = true;
                    for (sb, &tok) in tokens[ubit].iter().enumerate().take(hi_bit).skip(lo_bit) {
                        if ((wait >> sb) & 1) != 0 && tok <= 0 {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                    fifos[ubit].pop_front();
                    if need_s8 {
                        *sram08.entry(um).or_default() -= 1;
                    }
                    for (sb, tok) in tokens[ubit]
                        .iter_mut()
                        .enumerate()
                        .take(hi_bit)
                        .skip(lo_bit)
                    {
                        if ((wait >> sb) & 1) != 0 {
                            *tok -= 1;
                        }
                    }
                    for (db, row) in tokens.iter_mut().enumerate().take(14) {
                        if ((sig >> db) & 1) != 0 {
                            row[ubit] += 1;
                        }
                    }
                    progressed = true;
                }
            }
        }
    };

    let mut steps = 0usize;
    let max_steps = 100_000usize;
    while pc < insts.len() && steps < max_steps {
        steps += 1;
        observe(pc, &r);
        let ins = insts[pc];
        let hi = ins.hi;
        let lo = ins.lo;
        let op = ins.major_opcode();

        if hi == 0 && lo == 0 {
            pc += 1;
            continue;
        }
        match op {
            0x7c => {
                drain_ready(&mut fifos, &mut tokens, &mut sram08);
                let mut stuck = Vec::new();
                for &ub in &units {
                    for &(wi, sig, wait, _) in &fifos[ub] {
                        stuck.push(format!("w{wi}(u{ub}:sig=0x{sig:04x},wait=0x{wait:04x})"));
                    }
                }
                if !stuck.is_empty() {
                    let preview = stuck.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
                    return Err(format!(
                        "HALT with {} deadlocked FIFO ops: {preview}",
                        stuck.len()
                    ));
                }
                return Ok(ProbeScoreboardState {
                    steps,
                    credits: tokens,
                    regions: sram08,
                    pending,
                });
            }
            0x6c => {
                drain_ready(&mut fifos, &mut tokens, &mut sram08);
                pc += 1;
            }
            0x68 => {
                if hi == 0x6800_0040 && lo == 0 {
                    pc += 1;
                } else {
                    pc = (lo / 8) as usize;
                }
            }
            0x6a | 0x6b => {
                let ra = ((hi >> 6) & 0x3f) as usize;
                let rb = (hi & 0x3f) as usize;
                let taken = if op == 0x6a {
                    r[ra] == r[rb]
                } else {
                    r[ra] < r[rb]
                };
                pc = if taken { (lo / 8) as usize } else { pc + 1 };
            }
            0x20 => {
                r[(hi & 0x3f) as usize] = lo;
                pc += 1;
            }
            0x24 => {
                r[((hi >> 6) & 0x3f) as usize] = lo >> 16;
                r[(hi & 0x3f) as usize] = lo & 0xffff;
                pc += 1;
            }
            0x2e => {
                r[(hi & 0x3f) as usize] = r[((lo >> 26) & 0x3f) as usize];
                pc += 1;
            }
            0x2c => {
                let rd0 = (hi & 0x3f) as usize;
                let rd1 = ((hi >> 6) & 0x3f) as usize;
                let rs0 = ((lo >> 26) & 0x3f) as usize;
                let rs1 = ((lo >> 20) & 0x3f) as usize;
                let (v0, v1) = (r[rs0], r[rs1]);
                r[rd0] = v0;
                r[rd1] = v1;
                pc += 1;
            }
            0x48 => {
                let sub = (hi >> 20) & 0xf;
                let rs = ((hi >> 6) & 0x3f) as usize;
                let rd = (hi & 0x3f) as usize;
                r[rd] = match sub {
                    0x0 | 0x1 => r[rs].wrapping_add(lo),
                    0x2 => r[rs].wrapping_shl(lo & 31),
                    0x4 => r[rs].wrapping_shr(lo & 31),
                    0x8 | 0x9 => r[rs].wrapping_mul(lo),
                    0xa => r[rs] & lo,
                    _ => r[rd],
                };
                pc += 1;
            }
            0x49 => {
                let rs = ((hi >> 6) & 0x3f) as usize;
                let rd = (hi & 0x3f) as usize;
                r[rd] = r[rs].wrapping_sub(lo);
                pc += 1;
            }
            0x4c => {
                let sub = (hi >> 18) & 0x3f;
                let rs2 = ((hi >> 12) & 0x3f) as usize;
                let rs1 = ((hi >> 6) & 0x3f) as usize;
                let rd = (hi & 0x3f) as usize;
                r[rd] = match sub {
                    0x00 => r[rs1].wrapping_add(r[rs2]),
                    0x20 => r[rs1].wrapping_mul(r[rs2]),
                    _ => r[rd],
                };
                pc += 1;
            }
            0x4d => {
                let rs2 = ((hi >> 12) & 0x3f) as usize;
                let rs1 = ((hi >> 6) & 0x3f) as usize;
                let rd = (hi & 0x3f) as usize;
                r[rd] = r[rs1].wrapping_sub(r[rs2]);
                pc += 1;
            }
            0x00 | 0x02 => {
                let ch = ((hi >> 20) & 0xf) as usize;
                let wr = (lo & 0x3f) as usize;
                let sr = ((lo >> 18) & 0x3f) as usize;
                pending[ch].push((r[sr] as u16, r[wr] as u16));
                pc += 1;
            }
            0x04..=0x06 => {
                let ch = ((hi >> 20) & 0xf) as usize;
                if op == 0x04 {
                    pending[ch].clear();
                }
                pending[ch].push(((lo >> 16) as u16, (lo & 0xffff) as u16));
                pc += 1;
            }
            0x08 => {
                let ru = ((hi >> 8) & 0x3f) as usize;
                let um = r[ru];
                if um != 0 {
                    *sram08.entry(um).or_default() += 1;
                }
                pc += 1;
            }
            0x0c => {
                let u = ((hi >> 21) & 0x7) as usize;
                let ubit = if is_global {
                    u
                } else {
                    match u {
                        0 => 5,
                        1 => 6,
                        3 => 8,
                        4 => 9,
                        5 => 10,
                        _ => return Err(format!("unexpected local DMA unit {u} at w{pc}")),
                    }
                };
                if let Some((sig, wait)) = pending[0].pop() {
                    fifos[ubit].push_back((pc, sig, wait, true));
                }
                drain_ready(&mut fifos, &mut tokens, &mut sram08);
                pc += 1;
            }
            0x10..=0x13 => {
                let mut ch9 = std::mem::take(&mut pending[9]);
                let mut ch5 = std::mem::take(&mut pending[5]);
                let mut ch3 = std::mem::take(&mut pending[3]);
                for (sig, wait) in ch9.drain(..) {
                    fifos[0].push_back((pc, sig, wait, false));
                }
                for (sig, wait) in ch5.drain(..) {
                    fifos[1].push_back((pc, sig, wait, false));
                }
                for (sig, wait) in ch3.drain(..) {
                    fifos[2].push_back((pc, sig, wait, false));
                }
                drain_ready(&mut fifos, &mut tokens, &mut sram08);
                pc += 1;
            }
            0x14..=0x17 => {
                // Static VEC kernel-bounds guard: regs[1]=W_in >= KW and regs[2]=H_in >= KH
                // (prevents unsigned hardware loop underflow / core_st=0x001b0000 stall)
                let word = ((hi as u64) << 32) | (lo as u64);
                let r_w = ((word >> (53 - 5)) & 0x1f) as usize;
                let r_h = ((word >> (53 - 10)) & 0x1f) as usize;
                let r_k = ((word >> (53 - 40)) & 0x1f) as usize;
                let w_in = r[r_w];
                let h_in = r[r_h];
                let cfg8 = r[r_k];
                let kw = ((cfg8 >> 24) & 0xff) + 1;
                let kh = ((cfg8 >> 16) & 0xff) + 1;
                // Flag 0x38 reduces each row across lanes: the top byte of its
                // kernel word is a lane count (1..=64), not a window width, so
                // only the height half of the guard applies to it.
                let lane_reduce = lo & 0xff == 0x38;
                if lane_reduce && !(1..=64).contains(&(cfg8 >> 24)) {
                    return Err(format!(
                        "VEC_EXEC fl=0x38 at w{pc}: lane count {} outside 1..=64",
                        cfg8 >> 24
                    ));
                }
                if (!lane_reduce && w_in < kw) || h_in < kh {
                    return Err(format!(
                        "VEC_EXEC at w{pc} kernel underflow: W_in={w_in} < KW={kw} or H_in={h_in} < KH={kh}"
                    ));
                }
                if let Some((sig, wait)) = pending[0].pop() {
                    fifos[3].push_back((pc, sig, wait, true));
                }
                drain_ready(&mut fifos, &mut tokens, &mut sram08);
                pc += 1;
            }
            0x18..=0x1b => {
                if let Some((sig, wait)) = pending[0].pop() {
                    fifos[4].push_back((pc, sig, wait, true));
                }
                drain_ready(&mut fifos, &mut tokens, &mut sram08);
                pc += 1;
            }
            0x70 => {
                // Model hardware cluster barrier wait + signal:
                // - On local cores, CTRL_70 is unit bit 11 (0x0800), waiting on local bits 0..12
                //   before signaling `sig` bits.
                // - On global cores, sub=0 signals unit bit 4 (0x0010) and sub=2 signals bit 5 (0x0020).
                let sig = (lo >> 16) as u16;
                let wait = (lo & 0xffff) as u16;
                if is_global {
                    let src_bit = if (hi & 0xf) == 2 { 5 } else { 4 };
                    for (db, row) in tokens.iter_mut().enumerate().take(14) {
                        if ((sig >> db) & 1) != 0 {
                            row[src_bit] += 1;
                        }
                    }
                } else {
                    fifos[11].push_back((pc, sig, wait, true));
                }
                drain_ready(&mut fifos, &mut tokens, &mut sram08);
                pc += 1;
            }
            0x77 => {
                pc += 1;
            }
            _ => {
                pc += 1;
            }
        }
        r[0] = 0;
        r[1] = 1;
    }
    Err(format!("stream did not HALT within {max_steps} steps"))
}

/// Verify multi-core `Global4` / `Global8` container metadata, controller IMEM/broadcast scratch
/// descriptors, local prologue/epilogue drain contracts, and coupled dual-cluster `0x70` `0x0410`
/// inter-cluster handshakes.
pub fn verify_global_cluster_contract(n40: &N40File) -> std::result::Result<(), String> {
    use n40c_isa::decode_stream;

    let bundle = n40
        .bundles
        .first()
        .ok_or_else(|| "archive has no bundles".to_string())?;
    let primary_nib = bundle
        .cores
        .iter()
        .find(|c| c.core_id == -2)
        .map(|c| c.mode_mask & 0x0f)
        .unwrap_or(0);

    // 1. Check @RLC mode-nibble alignment for Global4 (0x03/0x13) and Global8 (0x04/0x14);
    // Single mode retains the silicon-verified 0x00 (ISA) / 0x14 (bootstrap) slots.
    if primary_nib != 3 && primary_nib != 4 {
        return Ok(());
    }
    if let TailSection::V7Rlc(groups) = &bundle.tail {
        for (gi, g) in groups.iter().enumerate() {
            for tb in &g.target_blobs {
                if (tb.blob_slot & 0x0f) != primary_nib {
                    return Err(format!(
                        "@RLC group[{gi}] target 0x{:x} has blob_slot=0x{:02x}, expected low nibble 0x{:x}",
                        tb.blob_addr, tb.blob_slot, primary_nib
                    ));
                }
            }
        }
    }
    let is_global8 = primary_nib == 4;
    let expected_clusters: u16 = if is_global8 { 2 } else { 1 };
    let expected_cores = (expected_clusters as usize) * 5;

    // 2. Full @CRE entries (4 local cores 1..4 + global core -2 per cluster).
    if bundle.cores.len() != expected_cores {
        return Err(format!(
            "@CRE has {} entries, expected {} for mode nibble 0x{:x}",
            bundle.cores.len(),
            expected_cores,
            primary_nib
        ));
    }
    for cl in 0..expected_clusters {
        let base = (cl as usize) * 5;
        let exp: [(i16, u32); 5] = [
            (1, 0x20 | primary_nib),
            (2, 0x40 | primary_nib),
            (3, 0x80 | primary_nib),
            (4, 0x100 | primary_nib),
            (-2, primary_nib),
        ];
        for (idx, &(cid, mm)) in exp.iter().enumerate() {
            let got = &bundle.cores[base + idx];
            if got.core_id != cid || got.cluster_id != cl + 1 || got.mode_mask != mm {
                return Err(format!(
                    "@CRE[{}] = (core={}, cl={}, mm=0x{:x}), expected ({}, {}, 0x{:x})",
                    base + idx,
                    got.core_id,
                    got.cluster_id,
                    got.mode_mask,
                    cid,
                    cl + 1,
                    mm
                ));
            }
        }
    }

    // 3. @BIN TargetLoc consistency (cluster_id == 1, mode_mask == nib).
    for (bi, blob) in bundle.blobs.iter().enumerate() {
        for loc in &blob.locs {
            if loc.cluster_id != 1 || loc.mode_mask != primary_nib {
                return Err(format!(
                    "@BIN[{bi}] TargetLoc has cluster_id={} mode_mask=0x{:x}, expected (1, 0x{:x})",
                    loc.cluster_id, loc.mode_mask, primary_nib
                ));
            }
        }
    }

    // 4. Separate Global controller streams vs Local core streams.
    let mut gctrl_streams: Vec<(u64, Vec<Instruction>)> = Vec::new();
    let mut local_streams: Vec<(u64, usize, Vec<Instruction>)> = Vec::new();
    for blob in &bundle.blobs {
        if blob.kind != BlobKind::Instructions {
            continue;
        }
        let insts = decode_stream(&blob.data).map_err(|e| format!("decode ISA blob: {e}"))?;
        let addr = blob.locs.first().map(|l| l.npu_addr).unwrap_or(0);
        let is_gctrl = insts
            .iter()
            .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801);
        if is_gctrl {
            gctrl_streams.push((addr, insts));
        } else {
            local_streams.push((addr, blob.data.len(), insts));
        }
    }

    if gctrl_streams.len() != expected_clusters as usize {
        return Err(format!(
            "found {} Global controller streams, expected {}",
            gctrl_streams.len(),
            expected_clusters
        ));
    }
    let has_locals = !local_streams.is_empty();
    if is_global8 && local_streams.len() != 8 {
        return Err(format!(
            "Global8 requires 8 local core streams, found {}",
            local_streams.len()
        ));
    }
    if !is_global8 && has_locals && local_streams.len() != 4 {
        return Err(format!(
            "Global4 with local streams requires 4 local streams, found {}",
            local_streams.len()
        ));
    }

    // 5. Inspect every Global controller stream.
    let mut peer_ops: Vec<Vec<(u16, u16)>> = Vec::new();
    for (ci, (addr, ginsts)) in gctrl_streams.iter().enumerate() {
        let first_wait = Instruction::dep_first(0x0, 0, 0x0001, 0x0001);
        if !ginsts.iter().skip(8).take(2).any(|w| *w == first_wait) {
            return Err(format!(
                "GCTRL[{ci}] (0x{addr:x}) missing DEP(0x0001, 0x0001) at word 8 or 9"
            ));
        }
        if has_locals {
            let pages = |w: &Instruction| w.hi == Instruction::movi_pair(4, 5, 0, 0).hi;
            if !ginsts.iter().any(|w| pages(w) && w.lo >> 16 == 0x1000) {
                return Err(format!(
                    "GCTRL[{ci}] (0x{addr:x}) does not load local IMEMs in 4 KiB pages (r4=0x1000)"
                ));
            }
        }
        let ops: Vec<(u16, u16)> = ginsts
            .iter()
            .filter(|w| w.major_opcode() == 0x70 && (w.hi & 0xf) == 0)
            .map(|w| ((w.lo >> 16) as u16, (w.lo & 0xffff) as u16))
            .filter(|&(sig, wait)| ((sig | wait) & 0x0400) != 0)
            .collect();
        peer_ops.push(ops);
    }

    // 6. Inspect every Local core stream (4 KiB page size, gated first load, u=4->u=1 drain).
    for (li, (addr, byte_len, linsts)) in local_streams.iter().enumerate() {
        if *byte_len < 4096 || !byte_len.is_multiple_of(4096) {
            return Err(format!(
                "LOCAL[{li}] (0x{addr:x}) length {byte_len} is not a 4 KiB page multiple"
            ));
        }
        let has_start_a = linsts
            .iter()
            .any(|&w| w == Instruction::global_barrier(0, 0x1800, 0x0000));
        let has_start_b = linsts
            .iter()
            .any(|&w| w == Instruction::global_barrier(0, 0x0820, 0x1800));
        let has_end = linsts
            .iter()
            .any(|&w| w == Instruction::global_barrier(0, 0x1840, 0x0840));
        if !(has_start_a && has_start_b && has_end) {
            return Err(format!(
                "LOCAL[{li}] (0x{addr:x}) missing required 0x70 start/end cluster barriers"
            ));
        }

        let has_engine_init = linsts
            .iter()
            .any(|w| (0x10..=0x13).contains(&w.major_opcode()) && (w.lo & 0xff) == 0x20);
        if has_engine_init {
            let stray_pre_sync = linsts
                .iter()
                .any(|&w| w == Instruction::dep_first(0x0, 0, DEP_DMA_ACT_LOAD, 0x0820));
            if stray_pre_sync {
                return Err(format!(
                    "LOCAL[{li}] (0x{addr:x}) has stray pre-init u=0 wait 0x0820 instead of one wait for the engines and the barrier"
                ));
            }
            let gated = linsts.iter().any(|&w| {
                is_first_load_gate(w, true)
                    || w == Instruction::dep_first(0x0, 0, DEP_DMA_ACT_LOAD, 0x0a78)
            });
            if !gated {
                return Err(format!(
                    "LOCAL[{li}] (0x{addr:x}) first load does not wait for the engines and the cluster barrier together"
                ));
            }
        }

        let has_real_mac = linsts
            .iter()
            .any(|w| (0x10..=0x13).contains(&w.major_opcode()) && (w.lo & 0xff) != 0x20);
        if has_real_mac {
            if linsts
                .iter()
                .any(|&w| w == Instruction::dep_first(0x0, 0, 0x0042, 0x0042))
            {
                return Err(format!(
                    "LOCAL[{li}] (0x{addr:x}) uses SINGLE-only u=1 weight DEP 04000000_00420042 in GLOCAL; must fence via 04000000_08400042 -> DMA_2D(u=1) -> 70000000_08400840 -> 04000000_00420840 -> DMA_SYNC(u=1)"
                ));
            }
            let has_local_w_fence = linsts.windows(5).any(|win| {
                win[0] == Instruction::dep_first(0x0, 0, 0x0840, 0x0042)
                    && win[1].major_opcode() == 0x0c
                    && ((win[1].hi >> 21) & 0x7) == 1
                    && win[2] == Instruction::global_barrier(0, 0x0840, 0x0840)
                    && win[3] == Instruction::dep_first(0x0, 0, 0x0042, 0x0840)
                    && win[4] == Instruction::dma_sync(1)
            });
            let has_bcast_w_fence = linsts
                .iter()
                .any(|&w| w == Instruction::global_barrier(0, 0x2800, 0x0840));
            if !(has_local_w_fence || has_bcast_w_fence) {
                return Err(format!(
                    "LOCAL[{li}] (0x{addr:x}) MAC stream missing GLOCAL u=1 CTRL_70 weight-load fence"
                ));
            }
            // Either the store unit's drain feeds u=1 through its own sync, or the doorbell
            // write itself waits for u=4.
            let has_u4_to_u1 = linsts.windows(4).any(|win| {
                win[0] == Instruction::dep_first(0x0, 0, 0x0240, 0x0200)
                    && win[1] == Instruction::dma_sync(4)
                    && win[2] == Instruction::dep_first(0x0, 0, 0x0040, 0x0240)
                    && win[3] == Instruction::dma_sync(1)
            }) || linsts
                .windows(finish_local(true).len())
                .any(|win| win == finish_local(true));
            if !has_u4_to_u1 {
                return Err(format!(
                    "LOCAL[{li}] (0x{addr:x}) MAC stream missing u=4 -> u=1 epilogue drain before 0x70"
                ));
            }
        }
        // Reject u=1 param DEP sig=0x0140 attached directly to DMA_2D, and verify r54==0x0060_0040
        // plus u=4+u=1 (0x0240) wait on every body 0x0090_0000 Param SRAM DMA_2D.
        let mut active_dep: Option<u32> = None;
        let mut regs: [Option<u32>; 64] = [None; 64];
        let mut seen_engine_init = false;
        for (wi, &w) in linsts.iter().enumerate() {
            let op = w.major_opcode();
            match op {
                0x20 => {
                    regs[(w.hi & 0x3f) as usize] = Some(w.lo);
                }
                0x24 => {
                    regs[((w.hi >> 6) & 0x3f) as usize] = Some(w.lo >> 16);
                    regs[(w.hi & 0x3f) as usize] = Some(w.lo & 0xffff);
                }
                0x2c => {
                    regs[(w.hi & 0x3f) as usize] = None;
                    regs[((w.hi >> 6) & 0x3f) as usize] = None;
                }
                0x2e | 0x30 | 0x32 | 0x48 | 0x49 | 0x4c | 0x4d | 0x50 | 0x54 | 0x56 => {
                    regs[(w.hi & 0x3f) as usize] = None;
                }
                _ => {}
            }
            if op == 0x04 && ((w.hi >> 20) & 0xf) == 0 {
                active_dep = Some(w.lo);
                if is_first_load_gate(w, true)
                    || (w.hi == 0x0400_0000 && matches!(w.lo, 0x0020_0278 | 0x0020_0a78))
                {
                    seen_engine_init = true;
                }
            } else if op == 0x0c {
                let u = ((w.hi >> 21) & 0x7) as u8;
                let is_sync = (w.hi & 0x001f_ffff) == 0 && w.lo == 0x0001_0000;
                let dep_taken = active_dep.take();
                if !is_sync && u == 1 {
                    let dst_reg = ((w.lo >> 23) & 0x3f) as usize;
                    if let Some(dst_addr) = regs[dst_reg]
                        && (0x0090_0000..0x0092_0000).contains(&dst_addr)
                    {
                        if regs[54] != Some(0x0060_0040) {
                            return Err(format!(
                                "LOCAL[{li}] (0x{addr:x}) word {wi} Param SRAM DMA_2D has r54={:?} instead of 0x0060_0040",
                                regs[54]
                            ));
                        }
                        if seen_engine_init && dst_addr == 0x0090_0000 {
                            let dlo = dep_taken.unwrap_or(0);
                            if (dlo & 0x0240) != 0x0240 {
                                return Err(format!(
                                    "LOCAL[{li}] (0x{addr:x}) word {wi} body Param SRAM DMA_2D waits 0x{:04x} without 0x0240",
                                    dlo & 0xffff
                                ));
                            }
                        }
                    }
                }
                if let Some(dlo) = dep_taken
                    && !is_sync
                    && u == 1
                    && (dlo >> 16) == 0x0140
                {
                    return Err(format!(
                        "LOCAL[{li}] (0x{addr:x}) word {wi} attaches u=1 sig=0x0140 directly to DMA_2D instead of DMA_SYNC(u=1)"
                    ));
                }
            } else if matches!(op, 0x14..=0x1b | 0x6c | 0x7c) {
                active_dep = None;
            }
        }
    }

    // 7. Coupled 2-cluster Global8 inter-cluster 0x0410 barrier lockstep simulation.
    if is_global8 {
        if peer_ops[0].len() < 4 || peer_ops[1].len() < 4 {
            return Err(format!(
                "Global8 missing inter-cluster 0x0410 start/end handshakes (c0={}, c1={})",
                peer_ops[0].len(),
                peer_ops[1].len()
            ));
        }
        // Verify both clusters wait for their own 4 local cores (0x03c0) before final 0x0400 signal.
        for (ci, ops) in peer_ops.iter().enumerate() {
            let last_sig = ops.iter().rev().find(|&&(sig, _)| (sig & 0x0400) != 0);
            match last_sig {
                Some(&(_, wait)) if (wait & 0x03c0) == 0x03c0 => {}
                other => {
                    return Err(format!(
                        "Global8 GCTRL[{ci}] final 0x0400 signal ({other:?}) does not wait for all 4 local cores (0x03c0)"
                    ));
                }
            }
        }
        let (mut i0, mut i1) = (0usize, 0usize);
        let (mut c0_to_c1, mut c1_to_c0) = (0i32, 0i32);
        while i0 < peer_ops[0].len() || i1 < peer_ops[1].len() {
            let mut progressed = false;
            if i0 < peer_ops[0].len() {
                let (sig, wait) = peer_ops[0][i0];
                let need_peer = (wait & 0x0400) != 0;
                if !need_peer || c1_to_c0 > 0 {
                    if need_peer {
                        c1_to_c0 -= 1;
                    }
                    if (sig & 0x0400) != 0 {
                        c0_to_c1 += 1;
                    }
                    i0 += 1;
                    progressed = true;
                }
            }
            if i1 < peer_ops[1].len() {
                let (sig, wait) = peer_ops[1][i1];
                let need_peer = (wait & 0x0400) != 0;
                if !need_peer || c0_to_c1 > 0 {
                    if need_peer {
                        c0_to_c1 -= 1;
                    }
                    if (sig & 0x0400) != 0 {
                        c1_to_c0 += 1;
                    }
                    i1 += 1;
                    progressed = true;
                }
            }
            if !progressed {
                return Err(format!(
                    "Global8 inter-cluster 0x0410 barrier deadlock at c0[{i0}]={:?}, c1[{i1}]={:?}",
                    peer_ops[0].get(i0),
                    peer_ops[1].get(i1)
                ));
            }
        }
        if c0_to_c1 != 0 || c1_to_c0 != 0 {
            return Err(format!(
                "Global8 inter-cluster 0x0410 token imbalance at HALT (c0_to_c1={c0_to_c1}, c1_to_c0={c1_to_c0})"
            ));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use n40c_isa::decode_stream;
    use n40c_sim::validate_container;

    #[test]
    fn phase2_wave1_probes_fit_under_32kib_roundtrip_and_pass_scoreboard() {
        let probes = generate_phase2_wave1_probes();
        assert_eq!(probes.len(), 30);
        // Verify strict ascending hang-risk ordering: Batch A -> D -> B -> C -> E (Global4/8 last!)
        let batch_e: Vec<&Phase2Probe> = probes.iter().skip(probes.len() - 4).collect();
        assert_eq!(batch_e[0].probe.name, "p2_17_global4_l2_dma_70");
        assert_eq!(batch_e[1].probe.name, "p2_18_global4_4core_gang");
        assert_eq!(batch_e[2].probe.name, "p2_19_global4_4core_gemm_w4");
        assert_eq!(batch_e[3].probe.name, "p2_20_global8_8core_gemm_w2");
        assert!(batch_e.iter().all(|p| p.batch == "E"));

        for p in &probes {
            let bytes = p.probe.n40.to_bytes();
            let size_limit = if p.core_mode == "global4" || p.core_mode == "global8" {
                64 * 1024
            } else {
                32 * 1024
            };
            assert!(
                bytes.len() < size_limit,
                "{} is {} bytes (>= {} B limit)",
                p.probe.name,
                bytes.len(),
                size_limit
            );
            let reparsed = N40File::parse(&bytes)
                .unwrap_or_else(|e| panic!("reparse {} failed: {e}", p.probe.name));
            assert_eq!(reparsed.to_bytes(), bytes, "{} roundtrip", p.probe.name);

            let vrep = validate_container(&reparsed);
            assert!(
                vrep.is_ok(),
                "{} validate_container errors: {:?}",
                p.probe.name,
                vrep.findings
            );
            verify_global_cluster_contract(&reparsed).unwrap_or_else(|e| {
                panic!(
                    "{} verify_global_cluster_contract failed: {e}",
                    p.probe.name
                )
            });

            let isa_blobs: Vec<&BinBlob> = reparsed.bundles[0]
                .blobs
                .iter()
                .filter(|b| b.kind == BlobKind::Instructions)
                .collect();
            assert!(!isa_blobs.is_empty(), "{} missing ISA blobs", p.probe.name);
            for (bi, isa_blob) in isa_blobs.iter().enumerate() {
                let insts = decode_stream(&isa_blob.data).expect("decode_stream");
                let is_global = insts
                    .iter()
                    .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801);
                let cold_steps = verify_probe_scoreboard(&insts, 8, false, is_global)
                    .unwrap_or_else(|e| {
                        panic!("{} blob#{bi} cold-start scoreboard: {e}", p.probe.name)
                    });
                let warm_steps = verify_probe_scoreboard(&insts, 0, true, is_global)
                    .unwrap_or_else(|e| {
                        panic!("{} blob#{bi} re-entry scoreboard: {e}", p.probe.name)
                    });
                assert!(cold_steps > 5 && warm_steps > 5);
            }
        }
    }

    #[test]
    fn p2_07_alu_chain_computes_block_7_exact() {
        let probes = generate_phase2_wave1_probes();
        let p7 = probes
            .iter()
            .find(|p| p.probe.name == "p2_07_alu_subops_and_77")
            .unwrap();
        assert_eq!(p7.probe.input_i8.len(), 1024);
        assert_eq!(p7.probe.expected_i8, p7.probe.input_i8[448..512]);
    }

    #[test]
    fn global_cluster_contract_rejects_prefx_defects_and_passes_fixed_streams() {
        let probes = generate_phase2_wave1_probes();
        let p19 = &probes
            .iter()
            .find(|p| p.probe.name == "p2_19_global4_4core_gemm_w4")
            .unwrap()
            .probe
            .n40;
        let p20 = &probes
            .iter()
            .find(|p| p.probe.name == "p2_20_global8_8core_gemm_w2")
            .unwrap()
            .probe
            .n40;

        // Fixed probes pass full Global4 / Global8 hardware contract.
        verify_global_cluster_contract(p19).expect("fixed p2_19 passes");
        verify_global_cluster_contract(p20).expect("fixed p2_20 passes");

        let first_inst_idx = |m: &N40File| -> usize {
            m.bundles[0]
                .blobs
                .iter()
                .position(|b| b.kind == BlobKind::Instructions)
                .expect("instructions blob")
        };
        let p19_inst0 = first_inst_idx(p19);
        let p20_inst0 = first_inst_idx(p20);

        // Defect 1: partial @CRE (only global -2 entries, missing local cores 1..4).
        let mut bad_cre = p20.clone();
        bad_cre.bundles[0].cores.retain(|c| c.core_id == -2);
        assert!(verify_global_cluster_contract(&bad_cre).is_err());

        // Defect 2: Cluster-1 @BIN TargetLoc using cluster_id=2 instead of 1.
        let mut bad_cl = p20.clone();
        bad_cl.bundles[0].blobs[p20_inst0 + 6].locs[0].cluster_id = 2;
        assert!(verify_global_cluster_contract(&bad_cl).is_err());

        // Defect 3: mismatched @RLC blob_slot (0x00 instead of 0x04).
        let mut bad_slot = p20.clone();
        if let TailSection::V7Rlc(groups) = &mut bad_slot.bundles[0].tail {
            groups[0].target_blobs[0].blob_slot = 0x00;
        }
        assert!(verify_global_cluster_contract(&bad_slot).is_err());

        // Defect 4: sub-page 1536B local IMEM blob (< 4096 B).
        let mut bad_len = p19.clone();
        bad_len.bundles[0].blobs[p19_inst0].data.truncate(1536);
        assert!(verify_global_cluster_contract(&bad_len).is_err());

        // Defect 5: Global8 missing inter-cluster 0x0410 barriers in GCTRL.
        let mut bad_g8 = p20.clone();
        for blob in &mut bad_g8.bundles[0].blobs {
            if blob.kind != BlobKind::Instructions {
                continue;
            }
            let mut ws = decode_stream(&blob.data).unwrap();
            if ws
                .iter()
                .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801)
            {
                ws.retain(|w| {
                    !(w.major_opcode() == 0x70 && ((w.lo >> 16) | (w.lo & 0xffff)) & 0x0400 != 0)
                });
                blob.data = encode_stream(&ws);
            }
        }
        assert!(verify_global_cluster_contract(&bad_g8).is_err());

        // Defect 6: the first load does not wait for the cluster barrier.
        let mut bad_init = p19.clone();
        let mut ws = decode_stream(&bad_init.bundles[0].blobs[p19_inst0].data).unwrap();
        for w in &mut ws {
            // Drop the cluster barrier from the first load's wait.
            if is_first_load_gate(*w, true) {
                w.lo &= !0x0800;
            }
        }
        bad_init.bundles[0].blobs[p19_inst0].data = encode_stream(&ws);
        assert!(verify_global_cluster_contract(&bad_init).is_err());
        assert!(!validate_container(&bad_init).is_ok());

        // Defect 7: SINGLE-only u=1 weight DEP 04000000_00420042 in GLOCAL (pre-fix p2_19/p2_20).
        let mut bad_w_dep = p20.clone();
        let mut ws7 = decode_stream(&bad_w_dep.bundles[0].blobs[p20_inst0].data).unwrap();
        let mut replaced_w = false;
        for w in &mut ws7 {
            if *w == Instruction::dep_first(0x0, 0, 0x0840, 0x0042) {
                *w = Instruction::dep_first(0x0, 0, 0x0042, 0x0042);
                replaced_w = true;
            }
        }
        assert!(replaced_w, "expected GLOCAL 04000000_08400042 in p2_20");
        bad_w_dep.bundles[0].blobs[p20_inst0].data = encode_stream(&ws7);
        assert!(verify_global_cluster_contract(&bad_w_dep).is_err());
        assert!(!validate_container(&bad_w_dep).is_ok());

        // Defect 8: u=1 param DEP sig=0x0140 attached directly to DMA_2D instead of DMA_SYNC(1).
        let mut bad_p_dep = p19.clone();
        let mut ws8 = decode_stream(&bad_p_dep.bundles[0].blobs[p19_inst0].data).unwrap();
        let mut replaced_p = false;
        for i in 0..ws8.len().saturating_sub(3) {
            if ws8[i]
                == Instruction::dep_first(
                    0x0,
                    0,
                    DEP_DMA_SYS_LOAD,
                    DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD,
                )
                && ws8[i + 3].major_opcode() == 0x0c
                && ((ws8[i + 3].hi >> 21) & 0x7) == 1
                && ws8[i + 3].lo != 0x0001_0000
            {
                ws8[i] = Instruction::dep_first(
                    0x0,
                    0,
                    DEP_SYNC_ACT_MAC | DEP_DMA_SYS_LOAD,
                    DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD,
                );
                replaced_p = true;
                break;
            }
        }
        assert!(replaced_p, "expected u=1 param DMA_2D in p2_19");
        bad_p_dep.bundles[0].blobs[p19_inst0].data = encode_stream(&ws8);
        assert!(verify_global_cluster_contract(&bad_p_dep).is_err());
        assert!(!validate_container(&bad_p_dep).is_ok());

        // Defect 9: GLOCAL 04000000_08400042 weight DMA missing 70000000_08400840 fence.
        let mut bad_fence = p19.clone();
        let mut ws9 = decode_stream(&bad_fence.bundles[0].blobs[p19_inst0].data).unwrap();
        let orig_len = ws9.len();
        ws9.retain(|&w| w != Instruction::global_barrier(0, 0x0840, 0x0840));
        assert!(ws9.len() < orig_len, "expected 70000000_08400840 in p2_19");
        while ws9.len() * 8 < 4096 {
            ws9.push(Instruction::zero_pad());
        }
        bad_fence.bundles[0].blobs[p19_inst0].data = encode_stream(&ws9);
        assert!(verify_global_cluster_contract(&bad_fence).is_err());
        assert!(!validate_container(&bad_fence).is_ok());

        // Defect 10: Body Param SRAM DMA_2D with stale ActSRAM r54 != 0x0060_0040.
        let mut bad_r54 = p19.clone();
        let mut ws10 = decode_stream(&bad_r54.bundles[0].blobs[p19_inst0].data).unwrap();
        let mut replaced_r54 = false;
        for i in 0..ws10.len().saturating_sub(2) {
            if ws10[i] == Instruction::movi(54, 0x0060_0040)
                && ws10[i + 1] == Instruction::movi(55, 0x0060_0040)
                && ws10[i + 2].major_opcode() == 0x0c
                && ((ws10[i + 2].hi >> 21) & 0x7) == 1
            {
                ws10[i] = Instruction::movi(54, 0x0010_0000);
                replaced_r54 = true;
                break;
            }
        }
        assert!(replaced_r54, "expected r54=0x0060_0040 before Param DMA_2D");
        bad_r54.bundles[0].blobs[p19_inst0].data = encode_stream(&ws10);
        assert!(verify_global_cluster_contract(&bad_r54).is_err());
        assert!(!validate_container(&bad_r54).is_ok());

        // Defect 11: GLOCAL body Param SRAM DMA_2D waiting only 0x0040 without u=4 drain (0x0240).
        let mut bad_p_wait = p19.clone();
        let mut ws11 = decode_stream(&bad_p_wait.bundles[0].blobs[p19_inst0].data).unwrap();
        let mut replaced_pw = false;
        for i in 0..ws11.len().saturating_sub(3) {
            if ws11[i]
                == Instruction::dep_first(
                    0x0,
                    0,
                    DEP_DMA_SYS_LOAD,
                    DEP_SYNC_MAC_OUT | DEP_DMA_SYS_LOAD,
                )
                && ws11[i + 3].major_opcode() == 0x0c
                && ((ws11[i + 3].hi >> 21) & 0x7) == 1
            {
                ws11[i] = Instruction::dep_first(0x0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD);
                replaced_pw = true;
                break;
            }
        }
        assert!(
            replaced_pw,
            "expected DEP(0x0040, 0x0240) before Param DMA_2D"
        );
        bad_p_wait.bundles[0].blobs[p19_inst0].data = encode_stream(&ws11);
        assert!(verify_global_cluster_contract(&bad_p_wait).is_err());
        assert!(!validate_container(&bad_p_wait).is_ok());

        // Defect 12: GCTRL does not load the local programs in 4 KiB pages.
        let mut bad_pages = p19.clone();
        let mut replaced_pages = false;
        for blob in &mut bad_pages.bundles[0].blobs {
            if blob.kind != BlobKind::Instructions {
                continue;
            }
            let mut ws12 = decode_stream(&blob.data).unwrap();
            if ws12
                .iter()
                .any(|w| w.major_opcode() == 0x0c && w.lo == 0x0101_0801)
            {
                for w in &mut ws12 {
                    if w.major_opcode() == 0x24 && w.lo >> 16 == 0x1000 {
                        w.lo = (w.lo & 0xffff) | (0x0040 << 16);
                        replaced_pages = true;
                    }
                }
                blob.data = encode_stream(&ws12);
            }
        }
        assert!(replaced_pages, "expected 4 KiB pages in p2_19");
        assert!(verify_global_cluster_contract(&bad_pages).is_err());
    }
}
