// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0

//! Bit-exact (`max_err == 0`) simulator regression tests for `n40c-sim` against host reference
//! implementations, multi-bank DDR relocations, `Global4`/`Global8` cluster barriers,
//! multi-subgraph chains, approximate latency/trace export, and strict unknown-opcode failures.

use n40c_calib::TensorF32;
use n40c_container::{
    BinBlob, BlobKind, Bundle, ComponentRev, CoreConfig, MmaEntry, N40File, N40Header,
    NPU40_DRAM_BASE_ADDR, NPU40_IMEM_C0_GLOBAL, NPU40_IMEM_C0_LOCAL0, NPU40_IMEM_C1_GLOBAL,
    RlcRegion, RmiEntry, ScatterGatherMap, TARGET_ARCH_NPU40_R2, TailSection, TargetLoc,
    TensorDesc,
};
use n40c_isa::{
    DEP_CH3_COMMIT_FLAG, DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_MAC_OUT, DEP_MAC1,
    DEP_SFU, DEP_SRAM_REGION, DEP_SYNC_ACT_MAC, DEP_SYNC_MAC_OUT, Instruction, MAC_WEIGHT_W4_FLAG,
    SRAM_ACT_0A, SRAM_ACT_0B, SRAM_ACT_1A, SRAM_ACT_1B, SRAM_ACT_2A, SRAM_ACT_2B,
    SRAM_DUMMY_SCRATCH, SRAM_LUT_BASE, SRAM_PARAM_BASE, SRAM_WEIGHT_B0, SRAM_WEIGHT_B1,
    encode_stream, finish_single, program_loader, start_all_engines,
};
use n40c_quant::{
    NPU40_POST_MAC_HW_Q7_OFFSET, align_up, decode_post_mac_params, encode_post_mac_params_direct,
    pack_weights_npu40_int4_with_interleave, pack_weights_npu40_int8,
};
use n40c_sim::{
    DDR_BANK_BYTES, LatencyExecMode, Npu40Vm, SimError, VmConfig, VmMode,
    encode_param_tile_64_with_lut, pack_weights_npu40_int2,
    pack_weights_npu40_int2_with_interleave, simulate_n40, write_chrome_trace,
};
use n40c_target::gemm::{
    StartUp, emit_global_controller_stream, emit_global_local_epilogue, emit_global_local_prologue,
};
use n40c_target::{
    CoreMode, Npu40GemmIsaKnobs, Npu40GemmSpec, compile_npu40_gemm, emit_ax31_shape_probes,
    generate_silicon_probe_suite,
};

const MAC_WEIGHT_W2_FLAG: u32 = 0x8000;

// --- Raw Phase-2 ISA word constructors ---

const fn vec_exec_10(regs: [u8; 10], flags: u8) -> Instruction {
    let mut word: u64 = 0b00_0101u64 << 58;
    let mut i = 0;
    while i < 10 {
        let shift = 53 - i * 5;
        word |= ((regs[i] as u64) & 0x1f) << shift;
        i += 1;
    }
    word |= flags as u64;
    Instruction::new((word >> 32) as u32, word as u32)
}

const fn sfu_exec_10(regs: [u8; 10], flags: u8) -> Instruction {
    let mut word: u64 = 0b00_0110u64 << 58;
    let mut i = 0;
    while i < 10 {
        let shift = 53 - i * 5;
        word |= ((regs[i] as u64) & 0x1f) << shift;
        i += 1;
    }
    word |= flags as u64;
    Instruction::new((word >> 32) as u32, word as u32)
}

const fn dyn_dep(is_last: bool, ch: u8, sig_reg: u8, wait_reg: u8) -> Instruction {
    let sr = (sig_reg as u64) & 0x3f;
    let wr = (wait_reg as u64) & 0x3f;
    let mut word: u64 = if is_last {
        0x0200_0000_0000_0000
    } else {
        0x0000_0000_0000_0000
    };
    word |= (((ch as u64) & 0xf) << 52)
        | (sr << 30)
        | (sr << 24)
        | (sr << 18)
        | (wr << 12)
        | (wr << 6)
        | wr;
    Instruction::new((word >> 32) as u32, word as u32)
}

const fn alu_imm(sub: u8, rd: u8, rs: u8, imm: u32) -> Instruction {
    Instruction::new(
        0x4800_0000
            | (((sub as u32) & 0xf) << 20)
            | ((((rs as u32) & 0x3f) << 6) | ((rd as u32) & 0x3f)),
        imm,
    )
}

const fn alu_sub_imm(rd: u8, rs: u8, imm: u32) -> Instruction {
    Instruction::new(
        0x4900_0000 | ((((rs as u32) & 0x3f) << 6) | ((rd as u32) & 0x3f)),
        imm,
    )
}

const fn alu_reg_4c(sub: u8, rd: u8, rs1: u8, rs2: u8) -> Instruction {
    Instruction::new(
        0x4c00_0000
            | (((sub as u32) & 0x3f) << 18)
            | (((rs2 as u32) & 0x3f) << 12)
            | (((rs1 as u32) & 0x3f) << 6)
            | ((rd as u32) & 0x3f),
        0,
    )
}

const fn alu_reg_4d(sub: u8, rd: u8, rs1: u8, rs2: u8) -> Instruction {
    Instruction::new(
        0x4d00_0000
            | (((sub as u32) & 0x3f) << 18)
            | (((rs2 as u32) & 0x3f) << 12)
            | (((rs1 as u32) & 0x3f) << 6)
            | ((rd as u32) & 0x3f),
        0,
    )
}

const fn ctrl_77(reg: u8, mode: u32) -> Instruction {
    Instruction::ctrl_77(reg, mode)
}

// --- Minimal probe builder helpers ---

struct TestArena {
    cursor: u64,
    regions: Vec<RlcRegion>,
}

impl TestArena {
    fn new() -> Self {
        Self {
            cursor: 0,
            regions: Vec::new(),
        }
    }

    fn alloc(&mut self, size: usize, align: usize, kind: u32) -> u64 {
        let a = align.max(64) as u64;
        let off = self.cursor.div_ceil(a) * a;
        let sz = (size.max(64) as u64).div_ceil(64) * 64;
        self.cursor = off + sz;
        let addr = NPU40_DRAM_BASE_ADDR + off;
        self.regions.push(RlcRegion {
            npu_addr: addr,
            size: sz,
            kind,
        });
        addr
    }
}

fn single_loc(addr: u64) -> TargetLoc {
    TargetLoc {
        core_id: 1,
        cluster_id: 1,
        mode_mask: 0x20,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr: addr,
    }
}

fn global_loc(mode_mask: u32, addr: u64) -> TargetLoc {
    TargetLoc {
        core_id: -2,
        cluster_id: 1,
        mode_mask,
        mem_flags: 0x3f,
        reserved: 0,
        npu_addr: addr,
    }
}

/// The own credit of one DMA unit.
fn own_credit(unit: u8, bit: u16) -> [Instruction; 2] {
    [
        Instruction::dep_first(0, 0, bit, 0),
        Instruction::dma_sync(unit),
    ]
}

fn emit_prologue(
    insts: &mut Vec<Instruction>,
    params_ref: Option<(u64, usize)>,
    lut_ref: Option<(u64, usize)>,
    with_engine_init: bool,
) {
    // Word 0, a later call: `u=1` gets its credit, then both calls run from word 8.
    insts.extend(own_credit(1, DEP_DMA_SYS_LOAD));
    insts.extend([Instruction::branch(0, 0x40); 5]);
    insts.push(Instruction::fence());

    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi(22, SRAM_PARAM_BASE));
    if let Some((p_addr, p_len)) = params_ref {
        let p_tiles = align_up(p_len, 512) / 512;
        insts.push(Instruction::movi(
            26,
            (p_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi_pair(7, 6, p_tiles as u16, 512));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_DMA_SYS_LOAD,
        ));
        insts.push(Instruction::dma_load_1d(26, 22, 7, 6));
    }
    if let Some((l_addr, l_len)) = lut_ref {
        let l_lines = align_up(l_len, 64) / 64;
        insts.push(Instruction::movi(23, SRAM_LUT_BASE));
        insts.push(Instruction::movi(
            27,
            (l_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi_pair(7, 6, l_lines as u16, 64));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_SYS_LOAD,
            DEP_DMA_SYS_LOAD,
        ));
        insts.push(Instruction::dma_load_1d(27, 23, 7, 6));
    }

    insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    insts.push(Instruction::movi_pair(62, 6, 0, 0));
    insts.extend(own_credit(5, DEP_DMA_STORE));
    if with_engine_init {
        insts.extend(start_all_engines(false));
    } else {
        insts.extend(own_credit(0, DEP_DMA_ACT_LOAD));
    }
}

fn emit_epilogue(insts: &mut Vec<Instruction>) {
    insts.extend(finish_single());
    insts.push(Instruction::fence());
    for _ in 0..7 {
        insts.push(Instruction::halt());
    }
    while !(insts.len() * 8).is_multiple_of(64) {
        insts.push(Instruction::zero_pad());
    }
}

#[allow(clippy::too_many_arguments)]
fn build_single_n40(
    name: &str,
    in_hwc: [u32; 3],
    out_hwc: [u32; 3],
    arena: &mut TestArena,
    in_addr: u64,
    out_addr: u64,
    mut blobs: Vec<BinBlob>,
    insts: &[Instruction],
) -> N40File {
    let isa_bytes = encode_stream(insts);
    let isa_len = isa_bytes.len();
    let isa_addr = arena.alloc(align_up(isa_len, 4096), 4096, 6);
    blobs.push(BinBlob::new(
        BlobKind::Instructions,
        vec![single_loc(isa_addr)],
        isa_bytes,
    ));
    let boot_bytes =
        program_loader((isa_addr - NPU40_DRAM_BASE_ADDR) as u32, isa_len, false).to_vec();
    blobs.push(BinBlob::new(
        BlobKind::Bootstrap,
        vec![single_loc(NPU40_IMEM_C0_LOCAL0)],
        boot_bytes,
    ));

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![single_loc(in_addr)],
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
        locs: vec![single_loc(out_addr)],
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

    let mma_json = serde_json::json!({
        "info": { "probeName": name, "layerOrder": ["sg1"] },
        "sg1": { "bundleIndex": 0, "isUnsupported": false }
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
            components: vec![ComponentRev {
                name: "n40c-sim-test".to_string(),
                git_rev: *b"00000001",
            }],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: None,
        bundles: vec![Bundle {
            mta: [0, 0],
            cores: vec![CoreConfig {
                core_id: 1,
                cluster_id: 1,
                mode_mask: 0x20,
            }],
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs,
            rmi: vec![RmiEntry {
                id: 16,
                index: 0,
                scale: 1.0,
                zero_point: 0,
            }],
            cad: vec![],
            tail: TailSection::V7Rlc(vec![]),
        }],
    };
    n40.recompute_checksums();
    n40
}

#[allow(clippy::too_many_arguments)]
fn build_mac_probe_n40(
    name: &str,
    in_hwc: [u32; 3],
    out_hwc: [u32; 3],
    weights_blob: Vec<u8>,
    w_line_bytes: u16,
    w_lines: u16,
    params_blob: Vec<u8>,
    mac_reg4: u32,
    mac_reg5: u32,
    mac_reg6: u32,
    mac_reg7: u32,
    mac_reg8: u32,
    mac_reg9: u32,
    mac_flags: u8,
    mac_hw_override: Option<(u32, u32)>,
) -> N40File {
    let in_bytes = (in_hwc[0] * in_hwc[1] * in_hwc[2]) as usize;
    let out_bytes = (out_hwc[0] * out_hwc[1] * out_hwc[2]) as usize;
    let (mac_h, mac_w) = mac_hw_override.unwrap_or((out_hwc[0], out_hwc[1]));
    let in_row_stride = in_hwc[1] * in_hwc[2];
    let out_row_stride = out_hwc[1] * out_hwc[2];

    let mut arena = TestArena::new();
    let in_addr = arena.alloc(in_bytes, 64, 1);
    let out_addr = arena.alloc(out_bytes, 64, 2);
    let p_len = params_blob.len();
    let p_addr = arena.alloc(p_len, 512, 4);
    let w_addr = arena.alloc(weights_blob.len(), 512, 3);
    let blobs = vec![
        BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], params_blob),
        BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], weights_blob),
    ];

    let mut insts = Vec::new();
    emit_prologue(&mut insts, Some((p_addr, p_len)), None, true);
    insts.push(Instruction::movi(36, SRAM_ACT_0A));
    insts.push(Instruction::movi(37, u32::from(DEP_MAC_OUT)));
    insts.push(Instruction::movi(29, out_bytes as u32));
    insts.push(Instruction::sram_region(0xd, 0, 37, 0, 36, 29));
    insts.push(Instruction::movi(43, SRAM_ACT_1A));
    insts.push(Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)));
    insts.push(Instruction::movi(38, in_bytes as u32));
    insts.push(Instruction::movi(
        46,
        (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0x9, 0, 35, 0, 43, 38));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
    ));
    insts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));
    insts.push(Instruction::sram_region(0xa, 0, 0, 0, 43, 38));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC,
        DEP_SYNC_ACT_MAC | DEP_DMA_ACT_LOAD,
    ));
    insts.push(Instruction::dma_sync(3));
    insts.push(Instruction::movi(
        46,
        (w_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::movi_pair(41, 42, w_lines, w_line_bytes));
    insts.push(Instruction::movi(43, SRAM_WEIGHT_B0));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
        DEP_DMA_SYS_LOAD | DEP_MAC1,
    ));
    insts.push(Instruction::dma_load_1d(46, 43, 41, 42));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_SYNC_ACT_MAC | DEP_MAC_OUT | 0x0001,
        DEP_SYNC_ACT_MAC,
    ));
    insts.push(Instruction::dma_sync(3));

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
    insts.push(Instruction::movi(63, 0));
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
    insts.push(Instruction::movi(31, 0));
    insts.push(Instruction::movi(20, mac_h));
    insts.push(Instruction::movi(21, mac_w));
    insts.push(Instruction::movi(22, mac_reg4));
    insts.push(Instruction::movi(24, mac_reg5));
    insts.push(Instruction::movi(26, mac_reg6));
    insts.push(Instruction::movi(27, mac_reg7));
    insts.push(Instruction::movi(28, mac_reg8));
    insts.push(Instruction::movi(30, mac_reg9));
    insts.push(Instruction::mac_exec_10(
        [
            31,
            if mac_h == 1 { 1 } else { 20 },
            if mac_w == 1 { 1 } else { 21 },
            0,
            if mac_reg4 == 0 { 0 } else { 22 },
            24,
            26,
            if mac_reg7 == 0 { 0 } else { 27 },
            if mac_reg8 == 0 { 0 } else { 28 },
            if mac_reg9 == 0 { 0 } else { 30 },
        ],
        mac_flags,
    ));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
        DEP_SYNC_MAC_OUT | DEP_MAC_OUT,
    ));
    insts.push(Instruction::dma_sync(4));
    insts.push(Instruction::movi(27, u32::from(DEP_DMA_STORE)));
    insts.push(Instruction::movi(
        47,
        (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
    ));
    insts.push(Instruction::sram_region(0xe, 0, 27, 0, 36, 29));
    insts.push(Instruction::dep_first(
        0x0,
        0,
        DEP_DMA_STORE,
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_SYNC_MAC_OUT,
    ));
    insts.push(Instruction::dma_store_1d_contig(36, 29, 47));
    emit_epilogue(&mut insts);

    build_single_n40(
        name, in_hwc, out_hwc, &mut arena, in_addr, out_addr, blobs, &insts,
    )
}

fn identity_w64_i8() -> Vec<i8> {
    let mut w = vec![0i8; 64 * 64];
    for i in 0..64 {
        w[i * 64 + i] = 1;
    }
    w
}

fn unity_params_64() -> Vec<u8> {
    encode_post_mac_params_direct(
        &[0i32; 64],
        &[32768u16; 64],
        &[32768u16; 64],
        &[0u8; 64],
        22,
    )
}

fn quarter_params_64() -> Vec<u8> {
    encode_post_mac_params_direct(
        &[0i32; 64],
        &[32768u16; 64],
        &[32768u16; 64],
        &[0u8; 64],
        24,
    )
}

#[allow(clippy::too_many_arguments)]
fn cpu_ref_gemm(
    x: &[i8],
    w: &[i8],
    bias_i24: &[i32],
    mult_pos: &[u16],
    shift_nibs: &[u8],
    base_shift_hw: u8,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<i8> {
    let mut out = vec![0i8; m * n];
    for r in 0..m {
        for o in 0..n {
            let mut acc = i64::from(bias_i24[o]);
            for j in 0..k {
                acc += i64::from(x[r * k + j]) * i64::from(w[o * k + j]);
            }
            let exp =
                i32::from(base_shift_hw) + i32::from(shift_nibs[o]) - NPU40_POST_MAC_HW_Q7_OFFSET;
            let scaled = (acc as f64) * f64::from(mult_pos[o]) * 2.0f64.powi(-exp);
            out[r * n + o] = scaled.round().clamp(-128.0, 127.0) as i8;
        }
    }
    out
}

// Exercise the same reference assertions with the native trace sink installed.
trait CapturedVm {
    fn execute_captured(
        &mut self,
        prog: &mut n40c_sim::LoadedProgram,
        inputs: &[&[i8]],
    ) -> Result<n40c_sim::VmRunResult, SimError>;

    fn run_captured(
        &mut self,
        n40: &N40File,
        inputs: &[&[i8]],
    ) -> Result<n40c_sim::VmRunResult, SimError>;
}

impl CapturedVm for Npu40Vm {
    fn execute_captured(
        &mut self,
        prog: &mut n40c_sim::LoadedProgram,
        inputs: &[&[i8]],
    ) -> Result<n40c_sim::VmRunResult, SimError> {
        n40c_sim::timing::capture(self, prog, inputs, &Default::default()).map(|(r, _)| r)
    }

    fn run_captured(
        &mut self,
        n40: &N40File,
        inputs: &[&[i8]],
    ) -> Result<n40c_sim::VmRunResult, SimError> {
        let mut prog = self.load_n40(n40)?;
        self.execute_captured(&mut prog, inputs)
    }
}

fn run_single_i8(n40: &N40File, input: &[i8]) -> Vec<i8> {
    let mut vm = Npu40Vm::new(VmConfig::default()).expect("new vm");
    vm.run_captured(n40, &[input]).expect("vm run").outputs[0]
        .data_i8
        .clone()
}

fn run_single_numerics_i8(n40: &N40File, input: &[i8]) -> Vec<i8> {
    let mut vm = Npu40Vm::new_for_numerics_test(VmConfig::default()).expect("new vm");
    let res = vm.run_captured(n40, &[input]).expect("vm run");
    res.outputs[0].data_i8.clone()
}

// =============================================================================
// 1. ALL 17 PHASE-1 REFERENCE PROBES (00..11, including A.X-3.1-Light shapes)
// =============================================================================

#[test]
fn phase1_all_17_reference_probes_bit_exact_and_warm_reentry() {
    let mut probes = generate_silicon_probe_suite();
    probes.extend(emit_ax31_shape_probes());
    assert_eq!(probes.len(), 17);

    for p in &probes {
        let mut vm = Npu40Vm::new(VmConfig::default()).expect("new vm");
        let mut prog = vm.load_n40(&p.n40).expect("load probe");
        let cold = vm
            .execute_captured(&mut prog, &[&p.input_i8])
            .unwrap_or_else(|e| panic!("probe {} cold failed: {e}", p.name));
        assert!(cold.latency.approximate);
        assert!(cold.latency.cold_start);

        if p.check_output {
            assert_eq!(
                cold.outputs[0].data_i8, p.expected_i8,
                "probe {} cold max_err != 0",
                p.name
            );
        }

        // Verify warm re-entry (0xFF40 already resident in IMEM) on representative probes
        if matches!(
            p.name.as_str(),
            "01a_dma_minimal"
                | "03_gemm_64x64_i8_known"
                | "04_gemm_64x64_w4_known"
                | "06_gemm_256x256_w4_tiled"
                | "07_gemm_256x256_loop_w4"
        ) {
            let warm = vm
                .execute_captured(&mut prog, &[&p.input_i8])
                .unwrap_or_else(|e| panic!("probe {} warm failed: {e}", p.name));
            assert!(!warm.latency.cold_start);
            assert!(
                warm.latency.total_us < cold.latency.total_us,
                "probe {} warm {:.2}us should be < cold {:.2}us",
                p.name,
                warm.latency.total_us,
                cold.latency.total_us
            );
            assert_eq!(
                warm.outputs[0].data_i8, p.expected_i8,
                "probe {} warm max_err != 0",
                p.name
            );
        }
    }
}

// =============================================================================
// 2. PHASE-2.5 MAC RELU (fl=0x01) + INLINE 640B 4x16 PWL LUT (fl=0x03)
// =============================================================================

#[test]
fn phase2_mac_relu_and_inline_640b_pwl_lut_bit_exact_against_reference() {
    let signed_ramp: Vec<i8> = (-32i8..32i8).collect();
    let id_w = pack_weights_npu40_int8(&identity_w64_i8(), 64, 64, 1, 1, false);

    // MAC ReLU (fl=0x01)
    let n40_relu = build_mac_probe_n40(
        "p2_01_mac_relu_fl01",
        [1, 1, 64],
        [1, 1, 64],
        id_w.clone(),
        4096,
        1,
        unity_params_64(),
        0,
        64,
        0,
        0,
        0,
        0,
        0x01,
        None,
    );
    let got_relu = run_single_numerics_i8(&n40_relu, &signed_ramp);
    let exp_relu: Vec<i8> = signed_ramp.iter().map(|&v| v.max(0)).collect();
    assert_eq!(got_relu, exp_relu);

    // MAC inline 640 B 4x16 PWL LUT (fl=0x03)
    let mut tables = [[(0i16, 0i8); 16]; 4];
    for tbl in &mut tables {
        for (idx, slot) in tbl.iter_mut().enumerate() {
            if idx < 8 {
                *slot = ((idx as i16) * 64, 16);
            } else {
                let s = idx as i16 - 16;
                *slot = (-32 * s, -8);
            }
        }
    }
    let mut params_lut = encode_param_tile_64_with_lut(
        &[0i32; 64],
        &[32768u16; 64],
        &[32768u16; 64],
        &[0u8; 64],
        22,
        &[0u8; 64],
        &tables,
    );
    params_lut.resize(1024, 0);
    let n40_lut = build_mac_probe_n40(
        "p2_02_mac_lut_fl03",
        [1, 1, 64],
        [1, 1, 64],
        id_w,
        4096,
        1,
        params_lut,
        0,
        64,
        0,
        0,
        0,
        0,
        0x03,
        None,
    );
    let got_lut = run_single_numerics_i8(&n40_lut, &signed_ramp);
    let exp_lut: Vec<i8> = signed_ramp
        .iter()
        .map(|&v| {
            if v >= 0 {
                v
            } else {
                ((-i32::from(v) + 1) / 2) as i8
            }
        })
        .collect();
    assert_eq!(got_lut, exp_lut);
}

// =============================================================================
// 3. PHASE-2.5 W2xA8 (p2_03a/b/c/d/f/g) BIT-EXACT AGAINST HOST REFERENCE
// =============================================================================

#[test]
fn phase2_w2a8_single_and_multitile_bit_exact_against_reference() {
    let mut one_hot_x = vec![0i8; 64];
    one_hot_x[0] = 4;
    let mut w_raw_i8 = vec![0u8; 4096];
    for (c, slot) in w_raw_i8.iter_mut().take(64).enumerate() {
        let lo_nib = ((c % 7) + 1) as u8;
        let hi_nib = ((c % 5) + 1) as u8;
        *slot = (hi_nib << 4) | lo_nib;
    }
    let w_wire_i8: Vec<u8> = w_raw_i8.iter().map(|b| b.reverse_bits()).collect();

    // p2_03a (regs[6]=0x2000 bit-13 no-op on W8)
    let n40_03a = build_mac_probe_n40(
        "p2_03a",
        [1, 1, 64],
        [1, 1, 64],
        w_wire_i8.clone(),
        4096,
        1,
        quarter_params_64(),
        0,
        64,
        0x2000,
        0,
        0,
        0,
        0x00,
        None,
    );
    let exp_03a: Vec<i8> = w_raw_i8[..64].iter().map(|&b| b as i8).collect();
    assert_eq!(run_single_numerics_i8(&n40_03a, &one_hot_x), exp_03a);

    // p2_03b (regs[6]=0x8000 native W2xA8 1-hot basis)
    let n40_03b = build_mac_probe_n40(
        "p2_03b",
        [1, 1, 64],
        [1, 1, 64],
        w_wire_i8.clone(),
        4096,
        1,
        quarter_params_64(),
        0,
        64,
        MAC_WEIGHT_W2_FLAG,
        0,
        0,
        0,
        0x00,
        None,
    );
    let exp_03b: Vec<i8> = w_raw_i8[..16]
        .iter()
        .flat_map(|&b| {
            [
                (((b & 0x03) << 6) as i8) >> 6,
                ((((b >> 2) & 0x03) << 6) as i8) >> 6,
                ((((b >> 4) & 0x03) << 6) as i8) >> 6,
                ((((b >> 6) & 0x03) << 6) as i8) >> 6,
            ]
        })
        .collect();
    assert_eq!(run_single_numerics_i8(&n40_03b, &one_hot_x), exp_03b);

    // p2_03c (regs[6]=0x6000 W4 | bit-13)
    let mut w_raw_w4 = vec![0u8; 2048];
    w_raw_w4[..32].copy_from_slice(&w_raw_i8[..32]);
    let w_wire_w4: Vec<u8> = w_raw_w4.iter().map(|b| b.reverse_bits()).collect();
    let n40_03c = build_mac_probe_n40(
        "p2_03c",
        [1, 1, 64],
        [1, 1, 64],
        w_wire_w4,
        2048,
        1,
        quarter_params_64(),
        0,
        64,
        MAC_WEIGHT_W4_FLAG | 0x2000,
        0,
        0,
        0,
        0x00,
        None,
    );
    let exp_03c: Vec<i8> = w_raw_w4[..32]
        .iter()
        .flat_map(|&b| [(((b & 0x0f) << 4) as i8) >> 4, (b as i8) >> 4])
        .collect();
    assert_eq!(run_single_numerics_i8(&n40_03c, &one_hot_x), exp_03c);

    // p2_03d (regs[9]=0x0080 preserves A8 identity)
    let x_a16: Vec<i8> = (0..64)
        .map(|i| if i % 2 == 0 { ((i / 2) as i8) + 1 } else { 0 })
        .collect();
    let id_w = pack_weights_npu40_int8(&identity_w64_i8(), 64, 64, 1, 1, false);
    let n40_03d = build_mac_probe_n40(
        "p2_03d",
        [1, 1, 64],
        [1, 1, 64],
        id_w,
        4096,
        1,
        unity_params_64(),
        0,
        64,
        0,
        0,
        0,
        0x0080,
        0x00,
        None,
    );
    assert_eq!(run_single_numerics_i8(&n40_03d, &x_a16), x_a16);

    // p2_03f: full 64x64 W2xA8 GEMM vs host reference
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
    let base_shift_hw = 27u8;
    for oc in 0..64 {
        mult[oc] = 24_576 + ((oc as u16 % 8) * 1024);
        nibs[oc] = (oc % 3) as u8;
        let mut dot = 0i64;
        for ic in 0..64 {
            dot += i64::from(x_w2[ic]) * i64::from(w_mat[oc * 64 + ic]);
        }
        let mut b = ((oc as i32) - 32) * 19;
        let exp = i32::from(base_shift_hw) + i32::from(nibs[oc]) - NPU40_POST_MAC_HW_Q7_OFFSET;
        let scaled = ((dot + i64::from(b)) as f64) * f64::from(mult[oc]) * 2.0f64.powi(-exp);
        if (scaled.fract().abs() - 0.5).abs() < 0.08 {
            b += 7;
        }
        bias[oc] = b;
    }
    let w_blob = pack_weights_npu40_int2(&w_mat, 64, 64, 1, 1);
    let p_blob = encode_post_mac_params_direct(&bias, &mult, &mult, &nibs, base_shift_hw);
    let exp_03f = cpu_ref_gemm(&x_w2, &w_mat, &bias, &mult, &nibs, base_shift_hw, 1, 64, 64);
    let n40_03f = build_mac_probe_n40(
        "p2_03f",
        [1, 1, 64],
        [1, 1, 64],
        w_blob,
        1024,
        1,
        p_blob,
        0,
        64,
        MAC_WEIGHT_W2_FLAG,
        0,
        0,
        0,
        0x00,
        None,
    );
    let got_03f = run_single_numerics_i8(&n40_03f, &x_w2);
    assert_eq!(got_03f, exp_03f);

    // p2_03g: Multi-tile 256x128 W2xA8 GEMM (Bank A/B K-accum + 2 OC tiles) vs host reference
    let (k_dim, n_dim) = (256usize, 128usize);
    let mut w256 = vec![0i8; n_dim * k_dim];
    for oc in 0..n_dim {
        for ic in 0..k_dim {
            w256[oc * k_dim + ic] = codes[(oc * 5 + ic * 13 + ((oc * ic) & 7)) % 4];
        }
    }
    let x256: Vec<i8> = (0..k_dim)
        .map(|ic| (((ic as i32 * 17 + 11) % 53) - 26) as i8)
        .collect();
    let base_sh_g = 28u8;
    let mut bias_all = vec![0i32; n_dim];
    let mut mult_all = vec![0u16; n_dim];
    let mut nibs_all = vec![0u8; n_dim];
    let mut p_blob_g = Vec::with_capacity(1024);
    for oct in 0..2 {
        let mut b64 = [0i32; 64];
        let mut m64 = [0u16; 64];
        let mut n64 = [0u8; 64];
        for c in 0..64 {
            let oc = oct * 64 + c;
            m64[c] = 20_480 + ((oc as u16 % 12) * 1024);
            n64[c] = (oc % 3) as u8;
            let mut dot = 0i64;
            for (ic, &xv) in x256.iter().enumerate() {
                dot += i64::from(xv) * i64::from(w256[oc * k_dim + ic]);
            }
            let mut b = ((oc as i32) - 64) * 23;
            let exp = i32::from(base_sh_g) + i32::from(n64[c]) - NPU40_POST_MAC_HW_Q7_OFFSET;
            let scaled = ((dot + i64::from(b)) as f64) * f64::from(m64[c]) * 2.0f64.powi(-exp);
            if (scaled.fract().abs() - 0.5).abs() < 0.08 {
                b += 11;
            }
            b64[c] = b;
            bias_all[oc] = b;
            mult_all[oc] = m64[c];
            nibs_all[oc] = n64[c];
        }
        p_blob_g.extend_from_slice(&encode_post_mac_params_direct(
            &b64, &m64, &m64, &n64, base_sh_g,
        ));
    }
    let w_blob_g = pack_weights_npu40_int2_with_interleave(&w256, n_dim, k_dim, 1, 1, true);
    let exp_03g = cpu_ref_gemm(
        &x256, &w256, &bias_all, &mult_all, &nibs_all, base_sh_g, 1, k_dim, n_dim,
    );

    let mut arena = TestArena::new();
    let in_addr = arena.alloc(k_dim, 64, 1);
    let out_addr = arena.alloc(n_dim, 64, 2);
    let p_addr = arena.alloc(p_blob_g.len(), 512, 4);
    let w_addr = arena.alloc(w_blob_g.len(), 512, 3);
    let blobs = vec![
        BinBlob::new(BlobKind::Params, vec![single_loc(p_addr)], p_blob_g),
        BinBlob::new(BlobKind::Weights, vec![single_loc(w_addr)], w_blob_g),
    ];
    let mut insts = Vec::new();
    emit_prologue(&mut insts, Some((p_addr, 1024)), None, true);
    // Strided gather even/odd K-tiles into ActSRAM 1A / 1B
    insts.push(Instruction::movi(27, 0x80));
    insts.push(Instruction::movi(29, 0x40));
    insts.push(Instruction::movi(23, 2)); // half_k = 2
    for parity in 0u32..2 {
        let sram_dst = if parity == 0 {
            SRAM_ACT_1A
        } else {
            SRAM_ACT_1B
        };
        insts.push(Instruction::movi(43, sram_dst));
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32 + parity * 64,
        ));
        insts.push(Instruction::dma_2d(0, 46, 27, 29, 23, 43, 29, 8, 0));
    }
    insts.push(Instruction::movi(24, 256));
    insts.push(Instruction::movi(25, 1 << 16));
    insts.push(Instruction::movi(30, 3));
    insts.push(Instruction::movi_pair(41, 42, 4, 1024));
    insts.push(Instruction::movi(60, 0x40));
    insts.push(Instruction::movi(61, 0x40));
    insts.push(Instruction::movi(63, 0));
    for oct in 0u32..2 {
        let out_sram = if oct % 2 == 0 {
            SRAM_ACT_0A
        } else {
            SRAM_ACT_0B
        };
        let w_bank_off: u32 = if oct % 2 == 0 { 0x0002_0000 } else { 0 };
        let w_sram_dst = if oct % 2 == 0 {
            SRAM_WEIGHT_B1
        } else {
            SRAM_WEIGHT_B0
        };
        insts.push(Instruction::movi(5, oct));
        insts.push(Instruction::movi(36, out_sram));
        insts.push(Instruction::movi(31, oct * 8));
        insts.push(Instruction::movi(
            46,
            (w_addr - NPU40_DRAM_BASE_ADDR) as u32 + oct * 4096,
        ));
        insts.push(Instruction::movi(43, w_sram_dst));
        insts.push(Instruction::dma_load_1d(46, 43, 41, 42));
        // Pass 1 (Bank A)
        insts.push(Instruction::movi(50, 0));
        insts.push(Instruction::movi(58, SRAM_ACT_1A));
        insts.push(Instruction::movi(59, out_sram));
        insts.push(Instruction::movi(
            26,
            (w_bank_off << 12) | MAC_WEIGHT_W2_FLAG,
        ));
        insts.push(Instruction::mac_exec_10(
            [31, 1, 23, 0, 5, 24, 26, 0, 25, 0],
            0x00,
        ));
        // Pass 2 (Bank B)
        insts.push(Instruction::movi(50, 1));
        insts.push(Instruction::movi(58, SRAM_ACT_1B));
        insts.push(Instruction::movi(
            26,
            ((w_bank_off + 2048) << 12) | MAC_WEIGHT_W2_FLAG,
        ));
        insts.push(Instruction::mac_exec_10(
            [31, 1, 23, 30, 5, 24, 26, 0, 25, 0],
            0x00,
        ));
        // Store 64B OC tile
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32 + oct * 64,
        ));
        insts.push(Instruction::dma_store_1d_contig(36, 29, 47));
    }
    emit_epilogue(&mut insts);

    let n40_03g = build_single_n40(
        "p2_03g",
        [1, 4, 64],
        [1, 2, 64],
        &mut arena,
        in_addr,
        out_addr,
        blobs,
        &insts,
    );
    let got_03g = run_single_numerics_i8(&n40_03g, &x256);
    assert_eq!(got_03g, exp_03g);
}

// =============================================================================
// 4. PHASE-2.5 2D 3x3 CONV2D (p2_04 s=1 p=1, p2_05a s=2 p=1)
// =============================================================================

#[test]
fn phase2_conv2d_3x3_bit_exact_against_reference() {
    let taps: [i8; 9] = [1, 2, 3, 4, 5, 6, 7, -1, -2];
    let mut w_oihw = vec![0i8; 64 * 64 * 9];
    for c in 0..64 {
        for (t, &tv) in taps.iter().enumerate() {
            w_oihw[(c * 64 + c) * 9 + t] = tv;
        }
    }
    let w_blob = pack_weights_npu40_int4_with_interleave(&w_oihw, 64, 64, 3, 3, false);

    // 3x3 Conv2D stride 1 pad 1
    let mut x = vec![0i8; 4 * 4 * 64];
    for c in 0..64 {
        x[(4 + 1) * 64 + c] = 16;
    }
    let mut exp_s1 = vec![0i8; 4 * 4 * 64];
    for oy in 0..4 {
        for ox in 0..4 {
            let mut acc = 0i32;
            for ky in 0..3isize {
                for kx in 0..3isize {
                    if oy as isize + ky - 1 == 1 && ox as isize + kx - 1 == 1 {
                        acc += 16 * i32::from(taps[(ky * 3 + kx) as usize]);
                    }
                }
            }
            let q = (acc / 4).clamp(-128, 127) as i8;
            for c in 0..64 {
                exp_s1[(oy * 4 + ox) * 64 + c] = q;
            }
        }
    }
    let n40_s1 = build_mac_probe_n40(
        "p2_04_mac_conv3x3_s1p1",
        [4, 4, 64],
        [4, 4, 64],
        w_blob.clone(),
        2048,
        9,
        quarter_params_64(),
        64,
        64,
        MAC_WEIGHT_W4_FLAG,
        0x0101_0101,
        0x0202_0000,
        0,
        0x00,
        None,
    );
    let got_s1 = run_single_numerics_i8(&n40_s1, &x);
    assert_eq!(got_s1, exp_s1);

    // 3x3 Conv2D stride 2 pad 1 (4x4 -> 2x2)
    let mut x_s2 = vec![0i8; 4 * 4 * 64];
    for y in 0..4 {
        for xp in 0..4 {
            let val = (((y * 4 + xp + 1) * 4) as i32).min(64) as i8;
            for c in 0..64 {
                x_s2[(y * 4 + xp) * 64 + c] = val;
            }
        }
    }
    let mut exp_s2 = vec![0i8; 2 * 2 * 64];
    for oy in 0..2 {
        for ox in 0..2 {
            let mut acc = 0i32;
            for ky in 0..3isize {
                for kx in 0..3isize {
                    let iy = (oy as isize) * 2 + ky - 1;
                    let ix = (ox as isize) * 2 + kx - 1;
                    if (0..4).contains(&iy) && (0..4).contains(&ix) {
                        acc += i32::from(x_s2[(iy as usize * 4 + ix as usize) * 64])
                            * i32::from(taps[(ky * 3 + kx) as usize]);
                    }
                }
            }
            let q = ((acc as f64) / 16.0).round().clamp(-128.0, 127.0) as i8;
            for c in 0..64 {
                exp_s2[(oy * 2 + ox) * 64 + c] = q;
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
    let n40_s2 = build_mac_probe_n40(
        "p2_05a_mac_conv3x3_s2_fl00",
        [4, 4, 64],
        [2, 2, 64],
        w_blob,
        2048,
        9,
        div16_params,
        64,
        64,
        MAC_WEIGHT_W4_FLAG,
        0x0101_0101,
        0x0202_0101,
        0,
        0x00,
        Some((4, 4)),
    );
    assert_eq!(run_single_numerics_i8(&n40_s2, &x_s2), exp_s2);
}

// =============================================================================
// 5. PHASE-2.5 DYN_DEP 0x00 + SCALAR ALU (0x48/49/4c/4d/77)
// =============================================================================

#[test]
fn phase2_dyn_dep_and_scalar_alu_bit_exact_against_reference() {
    // Dynamic dependency loop (128 B copy)
    {
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(128, 64, 1);
        let out_addr = arena.alloc(128, 64, 2);
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(Instruction::movi(10, 0));
        insts.push(Instruction::movi(11, 2));
        insts.push(Instruction::movi(
            12,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi(
            13,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::movi(14, 64));
        insts.push(Instruction::movi(15, SRAM_ACT_1A));
        let loop_pc = (insts.len() * 8) as u32;
        insts.push(Instruction::movi_pair(
            46,
            47,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_DMA_ACT_LOAD,
        ));
        insts.push(dyn_dep(false, 0x0, 46, 47));
        insts.push(Instruction::dma_load_1d_contig(0, 12, 14, 15));
        insts.push(Instruction::movi_pair(
            46,
            47,
            DEP_DMA_STORE,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
        ));
        insts.push(dyn_dep(false, 0x0, 46, 47));
        insts.push(Instruction::dma_store_1d_contig(15, 14, 13));
        insts.push(Instruction::alu_add_imm(12, 12, 64));
        insts.push(Instruction::alu_add_imm(13, 13, 64));
        insts.push(Instruction::alu_add_imm(15, 15, 64));
        insts.push(Instruction::alu_add_imm(10, 10, 1));
        insts.push(Instruction::branch_lt(10, 11, loop_pc));
        emit_epilogue(&mut insts);

        let n40 = build_single_n40(
            "p2_06",
            [1, 2, 64],
            [1, 2, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
        );
        let inp: Vec<i8> = (0..128).map(|i| (i as i8).wrapping_sub(64)).collect();
        let got = run_single_i8(&n40, &inp);
        assert_eq!(got, inp);
    }

    // Scalar ALU sub-ops + CTRL_77 (selects block 7 = bytes 448..512)
    {
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(1024, 64, 1);
        let out_addr = arena.alloc(64, 64, 2);
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(ctrl_77(45, 0));
        insts.push(ctrl_77(44, 1));
        insts.push(Instruction::movi_pair(10, 11, 5, 3));
        insts.push(alu_imm(0x8, 12, 10, 3)); // 15
        insts.push(alu_sub_imm(13, 12, 4)); // 11
        insts.push(alu_imm(0xa, 14, 13, 7)); // 3
        insts.push(alu_reg_4c(0x00, 15, 14, 11)); // 6
        insts.push(alu_reg_4c(0x20, 16, 15, 11)); // 18
        insts.push(alu_reg_4d(0x00, 17, 16, 13)); // 7
        insts.push(Instruction::alu_shl_imm(18, 17, 8)); // 1792
        insts.push(Instruction::alu_shr_imm(18, 18, 2)); // 448 = block 7
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(alu_reg_4c(0x00, 46, 46, 18));
        insts.push(Instruction::movi(43, SRAM_ACT_1A));
        insts.push(Instruction::movi(38, 64));
        insts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_store_1d_contig(43, 38, 47));
        emit_epilogue(&mut insts);

        let n40 = build_single_n40(
            "p2_07",
            [1, 16, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
        );
        let inp: Vec<i8> = (0..1024).map(|i| ((i / 4) - 113) as i8).collect();
        let got = run_single_i8(&n40, &inp);
        assert_eq!(got, inp[448..512]);
    }
}

// =============================================================================
// 6. PHASE-2.5 VEC (COPY, MAXPOOL, 3x3 DWCONV, AVGPOOL, STRIDED) + SFU FILL
// =============================================================================

#[test]
fn phase2_vec_and_sfu_ops_bit_exact_against_reference() {
    // VEC_EXEC fl=0x00 1x1x64 copy
    {
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(64, 64, 1);
        let out_addr = arena.alloc(64, 64, 2);
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, true);
        insts.push(Instruction::movi(45, SRAM_ACT_2A));
        insts.push(Instruction::movi(41, 64));
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_load_1d_contig(0, 46, 41, 45));
        insts.push(Instruction::movi(29, SRAM_ACT_1A));
        insts.push(Instruction::movi(30, SRAM_ACT_2A));
        insts.push(vec_exec_10([0, 1, 1, 30, 29, 1, 1, 0, 0, 0], 0x00));
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_store_1d_contig(29, 41, 47));
        emit_epilogue(&mut insts);
        let n40 = build_single_n40(
            "p2_08a",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
        );
        let inp: Vec<i8> = (-32i8..32i8).collect();
        assert_eq!(run_single_i8(&n40, &inp), inp);
    }

    // VEC_EXEC fl=0x00 vertical 3x1 s=2 MaxPool (5x2x64 -> 2x2x64)
    {
        let in_bytes = 5 * 2 * 64usize;
        let out_bytes = 2 * 2 * 64usize;
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(in_bytes, 64, 1);
        let out_addr = arena.alloc(out_bytes, 64, 2);
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, true);
        insts.push(Instruction::movi(45, SRAM_ACT_2A));
        insts.push(Instruction::movi(41, in_bytes as u32));
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_load_1d_contig(0, 46, 41, 45));
        insts.push(Instruction::movi(29, SRAM_ACT_1A));
        insts.push(Instruction::movi(42, out_bytes as u32));
        insts.push(Instruction::movi_pair(27, 28, 2, 5));
        insts.push(Instruction::movi(30, SRAM_ACT_2A));
        insts.push(Instruction::movi(31, 0x0002_0001));
        insts.push(vec_exec_10([0, 27, 28, 30, 29, 27, 27, 0, 31, 0], 0x00));
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_store_1d_contig(29, 42, 47));
        emit_epilogue(&mut insts);

        let n40 = build_single_n40(
            "p2_08b",
            [5, 2, 64],
            [2, 2, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
        );
        let row_base: [i8; 5] = [-10, 20, 5, 40, 15];
        let mut inp = vec![0i8; in_bytes];
        for y in 0..5 {
            for x in 0..2 {
                for c in 0..64 {
                    inp[(y * 2 + x) * 64 + c] = row_base[y] + (x as i8) * 2 + (c as i8 / 8);
                }
            }
        }
        let mut exp = vec![0i8; out_bytes];
        for oy in 0..2 {
            for x in 0..2 {
                for c in 0..64 {
                    exp[(oy * 2 + x) * 64 + c] = (0..3)
                        .map(|ky| inp[((oy * 2 + ky) * 2 + x) * 64 + c])
                        .max()
                        .unwrap();
                }
            }
        }
        let got = run_single_i8(&n40, &inp);
        assert_eq!(got, exp);
    }

    // VEC_EXEC fl=0x18 3x3 Depthwise Conv2D (4x4x64 -> 2x2x64, 0xFF48 17 lines)
    {
        let in_bytes = 4 * 4 * 64usize;
        let out_bytes = 2 * 2 * 64usize;
        let taps: [i8; 9] = [1, 2, 3, 4, 5, 6, 7, -1, -2];
        let mut lut_blob = quarter_params_64();
        for &tv in &taps {
            lut_blob.extend(std::iter::repeat_n(tv as u8, 64));
        }
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(in_bytes, 64, 1);
        let out_addr = arena.alloc(out_bytes, 64, 2);
        let l_addr = arena.alloc(lut_blob.len(), 256, 5);
        let blobs = vec![BinBlob::new(
            BlobKind::Lut,
            vec![single_loc(l_addr)],
            lut_blob.clone(),
        )];
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, Some((l_addr, lut_blob.len())), true);
        insts.push(Instruction::movi(45, SRAM_ACT_2A));
        insts.push(Instruction::movi(41, in_bytes as u32));
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_load_1d_contig(0, 46, 41, 45));
        insts.push(Instruction::movi(20, SRAM_ACT_1A));
        insts.push(Instruction::movi(42, out_bytes as u32));
        insts.push(Instruction::movi_pair(23, 31, 4, 2));
        insts.push(Instruction::movi(25, SRAM_ACT_2A));
        insts.push(Instruction::movi(28, 0x0202_0000));
        insts.push(Instruction::movi(29, 0));
        insts.push(vec_exec_10([29, 23, 23, 25, 20, 23, 31, 0, 28, 0], 0x18));
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_store_1d_contig(20, 42, 47));
        emit_epilogue(&mut insts);

        let n40 = build_single_n40(
            "p2_09",
            [4, 4, 64],
            [2, 2, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
        );
        let mut inp = vec![0i8; in_bytes];
        for c in 0..64 {
            inp[(4 + 1) * 64 + c] = 16;
        }
        let mut exp = vec![0i8; out_bytes];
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
                    exp[(oy * 2 + ox) * 64 + c] = q;
                }
            }
        }
        let got = run_single_i8(&n40, &inp);
        assert_eq!(got, exp);
    }

    // VEC_EXEC fl=0x18 4x1 -> 1x1 AvgPool
    {
        let in_bytes = 4 * 64usize;
        let out_bytes = 64usize;
        let mut lut_blob =
            encode_post_mac_params_direct(&[0i32; 64], &[1u16; 64], &[1u16; 64], &[0u8; 64], 9);
        for _ in 0..4 {
            lut_blob.extend(std::iter::repeat_n(1u8, 64));
        }
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(in_bytes, 64, 1);
        let out_addr = arena.alloc(out_bytes, 64, 2);
        let l_addr = arena.alloc(lut_blob.len(), 256, 5);
        let blobs = vec![BinBlob::new(
            BlobKind::Lut,
            vec![single_loc(l_addr)],
            lut_blob.clone(),
        )];
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, Some((l_addr, lut_blob.len())), true);
        insts.push(Instruction::movi(45, SRAM_ACT_2A));
        insts.push(Instruction::movi(41, in_bytes as u32));
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_load_1d_contig(0, 46, 41, 45));
        insts.push(Instruction::movi(18, SRAM_ACT_2A));
        insts.push(Instruction::movi(21, SRAM_ACT_1A));
        insts.push(Instruction::movi(42, out_bytes as u32));
        insts.push(Instruction::movi(28, 4));
        insts.push(Instruction::movi(25, 0x0300_0000));
        insts.push(Instruction::movi(29, 0));
        insts.push(vec_exec_10([29, 28, 1, 18, 21, 28, 1, 0, 25, 0], 0x18));
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_store_1d_contig(21, 42, 47));
        emit_epilogue(&mut insts);

        let n40 = build_single_n40(
            "p2_10",
            [4, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            blobs,
            &insts,
        );
        let row_vals: [i8; 4] = [12, 20, 28, 36];
        let mut inp = vec![0i8; in_bytes];
        let mut exp = vec![0i8; out_bytes];
        for c in 0..64 {
            let delta = (c as i8) / 4;
            for (y, &rv) in row_vals.iter().enumerate() {
                inp[y * 64 + c] = rv + delta;
            }
            exp[c] = 24 + delta;
        }
        let got = run_single_i8(&n40, &inp);
        assert_eq!(got, exp);
    }

    // VEC_EXEC fl=0x00 2D strided scatter copy (2x2x64 -> 2x4x64)
    {
        let in_bytes = 2 * 2 * 64usize;
        let out_bytes = 2 * 4 * 64usize;
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(in_bytes, 64, 1);
        let out_addr = arena.alloc(out_bytes, 64, 2);
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, true);
        insts.push(Instruction::movi(28, SRAM_ACT_1A));
        insts.push(Instruction::movi(37, in_bytes as u32));
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_load_1d_contig(0, 46, 37, 28));
        insts.push(Instruction::movi(47, out_bytes as u32));
        insts.push(Instruction::movi_pair(30, 29, 4, 2));
        insts.push(Instruction::movi(31, 2));
        insts.push(vec_exec_10([0, 29, 31, 28, 0, 29, 30, 0, 0, 0], 0x00));
        insts.push(Instruction::movi(
            45,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_store_1d_contig(0, 47, 45));
        emit_epilogue(&mut insts);

        let n40 = build_single_n40(
            "p2_12",
            [2, 2, 64],
            [2, 4, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
        );
        let inp: Vec<i8> = (0i32..256).map(|i| ((i % 97) - 48) as i8).collect();
        let got = run_single_i8(&n40, &inp);
        assert_eq!(&got[0..128], &inp[0..128]);
        assert_eq!(&got[256..384], &inp[128..256]);
    }

    // SFU_EXEC fl=0x12 zero-fill overwriting pre-seeded 0x55 in SRAM_ACT_1A
    {
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(64, 64, 1);
        let out_addr = arena.alloc(64, 64, 2);
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, true);
        insts.push(Instruction::movi(31, SRAM_ACT_1A));
        insts.push(Instruction::movi(27, 64));
        insts.push(Instruction::movi(
            46,
            (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_load_1d_contig(0, 46, 27, 31));
        insts.push(Instruction::movi(29, SRAM_ACT_2B));
        insts.push(Instruction::movi(30, 0x0000_ffff));
        insts.push(Instruction::dep_first(
            0x0,
            0,
            DEP_DMA_STORE | DEP_SFU,
            DEP_DMA_ACT_LOAD | DEP_SFU,
        ));
        insts.push(sfu_exec_10([30, 27, 1, 29, 31, 27, 27, 0, 0, 0], 0x12));
        insts.push(Instruction::movi(
            47,
            (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
        ));
        insts.push(Instruction::dma_store_1d_contig(31, 27, 47));
        emit_epilogue(&mut insts);

        let n40 = build_single_n40(
            "p2_13",
            [1, 1, 64],
            [1, 1, 64],
            &mut arena,
            in_addr,
            out_addr,
            vec![],
            &insts,
        );
        let got = run_single_i8(&n40, &[0x55i8; 64]);
        assert_eq!(got, vec![0i8; 64]);
    }
}

// =============================================================================
// 7. GLOBAL4 (4-CORE) & GLOBAL8 (8-CORE DUAL-CLUSTER) GANG-DISPATCH + 0x70 BARRIERS
// =============================================================================

/// The compiler's own cluster launch for programs whose local streams are `local_padded_len` bytes.
fn emit_global_controller(
    local_addrs: &[u64; 4],
    local_padded_len: usize,
    is_global8: bool,
    cluster_idx: usize,
) -> Vec<Instruction> {
    emit_global_controller_stream(local_addrs, local_padded_len, is_global8, cluster_idx).0
}

#[allow(clippy::too_many_arguments)]
fn build_global_gemm_n40(
    name: &str,
    is_global8: bool,
    k_dim: usize,
    n_dim: usize,
    bits: u8,
    w_packed: Vec<u8>,
    p_bytes: Vec<u8>,
) -> N40File {
    let n_clusters = if is_global8 { 2usize } else { 1usize };
    let mode_mask: u32 = if is_global8 { 0x04 } else { 0x03 };
    let tile_bytes: u32 = match bits {
        2 => 1024,
        4 => 2048,
        _ => 4096,
    };
    let reg6_flag: u32 = match bits {
        2 => MAC_WEIGHT_W2_FLAG,
        4 => MAC_WEIGHT_W4_FLAG,
        _ => 0,
    };
    let mut arena = TestArena::new();
    let in_addr = arena.alloc(k_dim, 4096, 1);
    let out_addr = arena.alloc(n_dim, 4096, 2);
    let w_addr = arena.alloc(w_packed.len(), 4096, 5);
    let p_addr = arena.alloc(p_bytes.len(), 4096, 6);

    let mut blobs = vec![
        BinBlob::new(
            BlobKind::Weights,
            vec![global_loc(mode_mask, w_addr)],
            w_packed,
        ),
        BinBlob::new(
            BlobKind::Params,
            vec![global_loc(mode_mask, p_addr)],
            p_bytes,
        ),
    ];

    let mut cores = Vec::new();
    for cl in 0..n_clusters {
        let cluster_id = (cl + 1) as u16;
        for c in 0..4u32 {
            cores.push(CoreConfig {
                core_id: (c + 1) as i16,
                cluster_id,
                mode_mask: (0x20 << c) | mode_mask,
            });
        }
        cores.push(CoreConfig {
            core_id: -2,
            cluster_id,
            mode_mask,
        });

        let mut local_addrs = [0u64; 4];
        for (c, local_slot) in local_addrs.iter_mut().enumerate() {
            let slice_idx = cl * 4 + c;
            let mut linsts = Vec::new();
            emit_global_local_prologue(&mut linsts, StartUp::All);
            // Load this core's 512B params, 64B input, 1 weight tile -> MAC -> store 64B slice
            linsts.push(Instruction::movi(22, SRAM_PARAM_BASE));
            linsts.push(Instruction::movi(
                44,
                (p_addr - NPU40_DRAM_BASE_ADDR) as u32 + (slice_idx * 512) as u32,
            ));
            linsts.push(Instruction::movi(42, 512));
            linsts.push(Instruction::dma_load_1d_contig(1, 44, 42, 22));

            linsts.push(Instruction::movi(43, SRAM_ACT_1A));
            linsts.push(Instruction::movi(38, 64));
            linsts.push(Instruction::movi(
                46,
                (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
            ));
            linsts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));

            linsts.push(Instruction::movi(
                46,
                (w_addr - NPU40_DRAM_BASE_ADDR) as u32 + (slice_idx as u32) * tile_bytes,
            ));
            linsts.push(Instruction::movi(42, tile_bytes));
            linsts.push(Instruction::movi(43, SRAM_WEIGHT_B0));
            linsts.push(Instruction::dma_load_1d_contig(1, 46, 42, 43));

            linsts.push(Instruction::movi(50, 1));
            linsts.push(Instruction::movi(58, SRAM_ACT_1A));
            linsts.push(Instruction::movi(59, SRAM_ACT_0A));
            linsts.push(Instruction::movi(60, 64));
            linsts.push(Instruction::movi(61, 64));
            linsts.push(Instruction::movi(63, 0));
            linsts.push(Instruction::movi(31, 0));
            linsts.push(Instruction::movi(24, 64));
            linsts.push(Instruction::movi(26, reg6_flag));
            linsts.push(Instruction::mac_exec_10(
                [31, 1, 1, 0, 0, 24, 26, 0, 0, 0],
                0x00,
            ));

            linsts.push(Instruction::movi(36, SRAM_ACT_0A));
            linsts.push(Instruction::movi(29, 64));
            linsts.push(Instruction::movi(
                47,
                (out_addr - NPU40_DRAM_BASE_ADDR) as u32 + (slice_idx * 64) as u32,
            ));
            linsts.push(Instruction::dma_store_1d_contig(36, 29, 47));
            emit_global_local_epilogue(&mut linsts, true);
            while linsts.len() * 8 < 4096 {
                linsts.push(Instruction::zero_pad());
            }
            let lbytes = encode_stream(&linsts);
            let laddr = arena.alloc(lbytes.len(), 4096, 6);
            *local_slot = laddr;
            blobs.push(BinBlob::new(
                BlobKind::Instructions,
                vec![global_loc(mode_mask, laddr)],
                lbytes,
            ));
        }

        let ginsts = emit_global_controller(&local_addrs, 4096, is_global8, cl);
        let gbytes = encode_stream(&ginsts);
        let glen = gbytes.len();
        let gaddr = arena.alloc(align_up(glen, 4096), 4096, 6);
        blobs.push(BinBlob::new(
            BlobKind::Instructions,
            vec![global_loc(mode_mask, gaddr)],
            gbytes,
        ));
        let boot_imem = if cl == 0 {
            NPU40_IMEM_C0_GLOBAL
        } else {
            NPU40_IMEM_C1_GLOBAL
        };
        let boot_bytes = program_loader((gaddr - NPU40_DRAM_BASE_ADDR) as u32, glen, true).to_vec();
        blobs.push(BinBlob::new(
            BlobKind::Bootstrap,
            vec![global_loc(mode_mask, boot_imem)],
            boot_bytes,
        ));
    }

    let mut ipt = TensorDesc {
        name: "input".to_string(),
        locs: vec![global_loc(mode_mask, in_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: [1, 1, k_dim as u32],
        logical_shape: [1, 1, k_dim as u32],
        padded_shape: [1, 1, k_dim as u32],
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![1.0],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(1, 1, 1, k_dim as u32)),
    };
    ipt.recompute_checksums();
    let mut opt = TensorDesc {
        name: "output".to_string(),
        locs: vec![global_loc(mode_mask, out_addr)],
        u0: 0,
        u1: 0,
        tensor_flags: 0x0002,
        dtype_code: 7,
        layout_ver: 1,
        orig_shape: [1, 1, n_dim as u32],
        logical_shape: [1, 1, n_dim as u32],
        padded_shape: [1, 1, n_dim as u32],
        dynamic_axes: [-1, -1, -1],
        quant_mode: 0,
        scales: vec![1.0],
        scales_checksum: 0,
        zero_points: vec![],
        zp_checksum: 0,
        copy_map: Some(ScatterGatherMap::build_nhwc_row_map(1, 1, 1, n_dim as u32)),
    };
    opt.recompute_checksums();

    let mma_json = serde_json::json!({
        "info": { "probeName": name, "layerOrder": ["sg1"] },
        "sg1": { "bundleIndex": 0, "isUnsupported": false }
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
            components: vec![ComponentRev {
                name: "n40c-sim-test".to_string(),
                git_rev: *b"00000001",
            }],
        },
        mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
        gcx: None,
        bundles: vec![Bundle {
            mta: [0, 0],
            cores,
            inputs: vec![ipt],
            outputs: vec![opt],
            sql: vec![],
            blobs,
            rmi: vec![],
            cad: vec![],
            tail: TailSection::V7Rlc(vec![]),
        }],
    };
    n40.recompute_checksums();
    n40
}

#[test]
fn phase2_global4_and_global8_multicluster_barriers_bit_exact_against_reference() {
    {
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(256, 64, 1);
        let out_addr = arena.alloc(256, 64, 2);
        let mut blobs = Vec::new();
        let mut local_addrs = [0u64; 4];
        for (core_idx, local_slot) in local_addrs.iter_mut().enumerate() {
            let mut linsts = Vec::new();
            emit_global_local_prologue(&mut linsts, StartUp::None);
            linsts.push(Instruction::movi(
                46,
                (in_addr - NPU40_DRAM_BASE_ADDR) as u32,
            ));
            if core_idx > 0 {
                linsts.push(Instruction::alu_add_imm(46, 46, (core_idx as u32) * 64));
            }
            linsts.push(Instruction::movi(43, SRAM_ACT_1A));
            linsts.push(Instruction::movi(38, 64));
            linsts.push(Instruction::dma_load_1d_contig(0, 46, 38, 43));
            linsts.push(Instruction::movi(
                47,
                (out_addr - NPU40_DRAM_BASE_ADDR) as u32,
            ));
            if core_idx > 0 {
                linsts.push(Instruction::alu_add_imm(47, 47, (core_idx as u32) * 64));
            }
            linsts.push(Instruction::dma_store_1d_contig(43, 38, 47));
            emit_global_local_epilogue(&mut linsts, false);
            let mut lbytes = encode_stream(&linsts);
            let padded_len = align_up(lbytes.len(), 4096);
            lbytes.resize(padded_len, 0);
            let laddr = arena.alloc(lbytes.len(), 4096, 6);
            *local_slot = laddr;
            blobs.push(BinBlob::new(
                BlobKind::Instructions,
                vec![global_loc(0x04, laddr)],
                lbytes,
            ));
        }
        let ginsts = emit_global_controller(&local_addrs, 4096, false, 0);
        let gbytes = encode_stream(&ginsts);
        let glen = gbytes.len();
        let gaddr = arena.alloc(align_up(glen, 4096), 4096, 6);
        blobs.push(BinBlob::new(
            BlobKind::Instructions,
            vec![global_loc(0x04, gaddr)],
            gbytes,
        ));
        let boot_bytes = program_loader((gaddr - NPU40_DRAM_BASE_ADDR) as u32, glen, true).to_vec();
        blobs.push(BinBlob::new(
            BlobKind::Bootstrap,
            vec![global_loc(0x04, NPU40_IMEM_C0_GLOBAL)],
            boot_bytes,
        ));
        let mut ipt = TensorDesc {
            name: "input".to_string(),
            locs: vec![global_loc(0x04, in_addr)],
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
            locs: vec![global_loc(0x04, out_addr)],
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
            "info": { "probeName": "p2_18_global4_4core_gang", "layerOrder": ["sg1"] },
            "sg1": { "bundleIndex": 0, "isUnsupported": false }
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
                components: vec![ComponentRev {
                    name: "n40c-sim-test".to_string(),
                    git_rev: *b"00000001",
                }],
            },
            mma: vec![MmaEntry::from_json(0x1fe0, &mma_json)],
            gcx: None,
            bundles: vec![Bundle {
                mta: [0, 0],
                cores: vec![
                    CoreConfig {
                        cluster_id: 0,
                        core_id: -2,
                        mode_mask: 0x04,
                    },
                    CoreConfig {
                        cluster_id: 0,
                        core_id: 1,
                        mode_mask: 0x04,
                    },
                    CoreConfig {
                        cluster_id: 0,
                        core_id: 2,
                        mode_mask: 0x04,
                    },
                    CoreConfig {
                        cluster_id: 0,
                        core_id: 3,
                        mode_mask: 0x04,
                    },
                    CoreConfig {
                        cluster_id: 0,
                        core_id: 4,
                        mode_mask: 0x04,
                    },
                ],
                inputs: vec![ipt],
                outputs: vec![opt],
                sql: vec![],
                blobs,
                rmi: vec![],
                cad: vec![],
                tail: TailSection::V7Rlc(vec![]),
            }],
        };
        n40.recompute_checksums();
        let input_i8: Vec<i8> = (0i32..256).map(|i| (i - 128) as i8).collect();
        let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
        let res = vm.run_captured(&n40, &[&input_i8]).unwrap();
        assert_eq!(res.mode, LatencyExecMode::Global4);
        assert_eq!(res.outputs[0].data_i8, input_i8);
    }

    // 1. Global4 4-core W4 GEMM vs host reference
    {
        let (k_dim, n_dim) = (64usize, 256usize);
        let mut w_q = vec![0i8; n_dim * k_dim];
        for oc in 0..n_dim {
            for ic in 0..k_dim {
                w_q[oc * k_dim + ic] = ((((oc * 7 + ic * 11 + (oc ^ ic)) % 15) as i32) - 7) as i8;
            }
        }
        let x_i8: Vec<i8> = (0..k_dim)
            .map(|ic| (((ic as i32 * 13 + 5) % 41) - 20) as i8)
            .collect();
        let mut bias_f32 = vec![0.0f32; n_dim];
        for (oc, slot) in bias_f32.iter_mut().enumerate() {
            let mut dot = 0i64;
            for ic in 0..k_dim {
                dot += i64::from(x_i8[ic]) * i64::from(w_q[oc * k_dim + ic]);
            }
            if (dot.abs() & 127) == 64 {
                *slot = 8.0;
            }
        }
        let w_packed = pack_weights_npu40_int4_with_interleave(&w_q, n_dim, k_dim, 1, 1, false);
        let (p_bytes, _) =
            n40c_quant::encode_post_mac_params(&bias_f32, 1.0, &vec![1.0; n_dim], 128.0, 1.0);
        let decoded = decode_post_mac_params(&p_bytes, n_dim);
        let bias_i24: Vec<i32> = decoded.iter().map(|p| p.bias_i24).collect();
        let mult_u16: Vec<u16> = decoded.iter().map(|p| p.mult_pos).collect();
        let nibs: Vec<u8> = decoded.iter().map(|p| p.shift_lo).collect();
        let expected = cpu_ref_gemm(
            &x_i8,
            &w_q,
            &bias_i24,
            &mult_u16,
            &nibs,
            decoded[0].base_shift_hw,
            1,
            k_dim,
            n_dim,
        );

        let n40 = build_global_gemm_n40(
            "p2_19_global4_4core_gemm_w4",
            false,
            k_dim,
            n_dim,
            4,
            w_packed,
            p_bytes,
        );
        let mut vm = Npu40Vm::new_for_numerics_test(VmConfig::default()).unwrap();
        let mut prog = vm.load_n40(&n40).unwrap();
        let cold = vm.execute_captured(&mut prog, &[&x_i8]).unwrap();
        assert_eq!(cold.mode, LatencyExecMode::Global4);
        assert_eq!(cold.timelines.len(), 5); // 1 global + 4 local cores
        assert_eq!(cold.outputs[0].data_i8, expected);

        // Warm re-entry on Global4 skips cold IMEM loads and matches bit-exact
        let warm = vm.execute_captured(&mut prog, &[&x_i8]).unwrap();
        assert_eq!(warm.outputs[0].data_i8, expected);
        assert!(warm.latency.total_us < cold.latency.total_us);
    }

    // 2. Global8 dual-cluster 8-core W2xA8 + 0x0410 inter-cluster barriers vs host reference
    {
        let (k_dim, n_dim) = (64usize, 512usize);
        let codes = [-2i8, -1, 0, 1];
        let mut w_q = vec![0i8; n_dim * k_dim];
        for oc in 0..n_dim {
            for ic in 0..k_dim {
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
        let mut bias_f32 = vec![0.0f32; n_dim];
        for (oc, slot) in bias_f32.iter_mut().enumerate() {
            let mut dot = 0i64;
            for ic in 0..k_dim {
                dot += i64::from(x_i8[ic]) * i64::from(w_q[oc * k_dim + ic]);
            }
            if (dot.abs() & 7) == 4 {
                *slot = 2.0;
            }
        }
        let w_packed = pack_weights_npu40_int2(&w_q, n_dim, k_dim, 1, 1);
        let (p_bytes, _) =
            n40c_quant::encode_post_mac_params(&bias_f32, 1.0, &vec![1.0; n_dim], 8.0, 1.0);
        let decoded = decode_post_mac_params(&p_bytes, n_dim);
        let bias_i24: Vec<i32> = decoded.iter().map(|p| p.bias_i24).collect();
        let mult_u16: Vec<u16> = decoded.iter().map(|p| p.mult_pos).collect();
        let nibs: Vec<u8> = decoded.iter().map(|p| p.shift_lo).collect();
        let expected = cpu_ref_gemm(
            &x_i8,
            &w_q,
            &bias_i24,
            &mult_u16,
            &nibs,
            decoded[0].base_shift_hw,
            1,
            k_dim,
            n_dim,
        );

        let n40 = build_global_gemm_n40(
            "p2_20_global8_8core_gemm_w2",
            true,
            k_dim,
            n_dim,
            2,
            w_packed,
            p_bytes,
        );
        let mut vm = Npu40Vm::new_for_numerics_test(VmConfig::default()).unwrap();
        let mut prog = vm.load_n40(&n40).unwrap();
        let cold = vm.execute_captured(&mut prog, &[&x_i8]).unwrap();
        assert_eq!(cold.mode, LatencyExecMode::Global8);
        assert_eq!(cold.timelines.len(), 10); // 2 global + 8 local cores
        assert_eq!(cold.outputs[0].data_i8, expected);
        let nonzero = cold.outputs[0].data_i8.iter().filter(|&&v| v != 0).count();
        assert!(
            nonzero >= 500,
            "expected >= 500 nonzero outputs, got {nonzero}"
        );
        let warm = vm.execute_captured(&mut prog, &[&x_i8]).unwrap();
        assert_eq!(warm.outputs[0].data_i8, expected);
    }
}

// =============================================================================
// 8. MULTI-BANK DDR RELOCATION, N40v8, AND MULTI-SUBGRAPH CHAIN
// =============================================================================

#[test]
fn multibank_ddr_relocation_n40v8_and_multi_subgraph_chain() {
    // Compile 4 distinct projections and place them across all 4 DDR banks (0..3 = 16 GiB span)
    // inside one shared Npu40Vm instance.
    let mut vm = Npu40Vm::new_for_numerics_test(VmConfig {
        ddr_banks: 4,
        ..VmConfig::default()
    })
    .unwrap();

    let mut cur_vec: Vec<i8> = (0..128).map(|i| (((i * 19 + 7) % 45) - 22) as i8).collect();

    for bank in 0usize..4 {
        let bits = if bank % 2 == 0 { 4 } else { 8 };
        let n40_ver = if bank >= 2 { 8 } else { 7 };
        let mut w_q = vec![0i8; 128 * 128];
        for o in 0..128 {
            for k in 0..128 {
                let raw = ((o * 17 + k * 23 + bank * 31) % 15) as i32 - 7;
                w_q[o * 128 + k] = raw as i8;
            }
        }
        let w_scales = vec![0.02f32; 128];
        let n40 = compile_npu40_gemm(&Npu40GemmSpec {
            name: &format!("layer_{bank}_proj"),
            m: 1,
            k: 128,
            n: 128,
            bits,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale: 0.05,
            out_scale: 0.05,
            out_scales: None,
            n40_version: n40_ver,
            core_mode: CoreMode::Single,
            knobs: Npu40GemmIsaKnobs::default(),
        })
        .expect("compile gemm");

        let reloc_addr = NPU40_DRAM_BASE_ADDR + (bank as u64) * DDR_BANK_BYTES + 0x0010_0000;
        let mut prog = vm
            .load_bundle(
                &n40.bundles[0],
                n40c_container::TargetProfile::Npu40R2,
                Some(reloc_addr),
            )
            .unwrap();
        let res = vm.execute_captured(&mut prog, &[&cur_vec]).unwrap();

        // Cross-check bit-exact against graph-level SimPlan on every subgraph
        let f_in = TensorF32 {
            shape: vec![1, 128],
            data: cur_vec.iter().map(|&v| f32::from(v) * 0.05).collect(),
        };
        let ref_f32 = simulate_n40(&n40, &f_in).unwrap();
        let ref_i8: Vec<i8> = ref_f32
            .data
            .iter()
            .map(|&v| (v / 0.05).round().clamp(-128.0, 127.0) as i8)
            .collect();
        assert_eq!(
            res.outputs[0].data_i8, ref_i8,
            "bank {bank} (N40v{n40_ver}, W{bits}) VM != SimPlan"
        );
        assert!(
            vm.ddr.bank_stats()[bank].read_bytes > 0,
            "bank {bank} had zero DDR reads"
        );
        assert!(
            vm.ddr.bank_stats()[bank].write_bytes > 0,
            "bank {bank} had zero DDR writes"
        );

        cur_vec = res.outputs[0].data_i8.clone();
    }

    // Sparse paged DDR covers 16 GiB across 4 banks using < 1 MiB host memory
    assert!(
        vm.ddr.resident_bytes() < 1024 * 1024,
        "sparse DDR resident bytes {} unexpectedly large",
        vm.ddr.resident_bytes()
    );
}

// =============================================================================
// 9. STRICT LOUD FAILURES (UNKNOWN OPCODES, SUB-OPS, UNDERFLOW, BARRIER DEADLOCK)
// =============================================================================

fn run_raw_local_stream(insts: &[Instruction]) -> Result<n40c_sim::VmRunResult, SimError> {
    trace_raw_local_stream(insts).map(|(result, _)| result)
}

fn trace_raw_local_stream(
    insts: &[Instruction],
) -> Result<(n40c_sim::VmRunResult, n40c_sim::timing::NativeTrace), SimError> {
    let mut arena = TestArena::new();
    let in_addr = arena.alloc(64, 64, 1);
    let out_addr = arena.alloc(64, 64, 2);
    let n40 = build_single_n40(
        "raw_fail_test",
        [1, 1, 64],
        [1, 1, 64],
        &mut arena,
        in_addr,
        out_addr,
        vec![],
        insts,
    );
    let mut vm = Npu40Vm::new_for_numerics_test(VmConfig::default())?;
    let mut prog = vm.load_n40(&n40)?;
    n40c_sim::timing::capture(&mut vm, &mut prog, &[&[0i8; 64]], &Default::default())
}

#[test]
fn captured_spatial_work_counts_valid_padded_taps() {
    use n40c_sim::timing::{Access, Op, Space, Work};
    let mut insts = Vec::new();
    emit_prologue(&mut insts, None, None, false);
    insts.extend([
        Instruction::movi(26, SRAM_ACT_1A),
        Instruction::movi(27, 0x0100_0100), // Top and left padding.
        Instruction::movi(28, 0x0101_0000), // 2x2 VEC on a 1x1 input.
        vec_exec_10([0, 1, 1, 0, 26, 1, 1, 27, 28, 0], 0),
        Instruction::movi(24, 64),
        Instruction::movi(28, 0x0102_0000), // 2x3 MAC on a 1x2 input.
        Instruction::movi(58, 0),
        Instruction::movi(59, SRAM_ACT_1A),
        Instruction::movi(60, 128),
        Instruction::movi(61, 64),
        Instruction::mac_exec_10([0, 1, 1, 0, 0, 24, 0, 27, 28, 0], 0),
    ]);
    emit_epilogue(&mut insts);
    let (_, trace) = trace_raw_local_stream(&insts).unwrap();
    let vec = trace.cores[0]
        .steps
        .iter()
        .find(|s| s.op == Op::Vec(0))
        .unwrap();
    assert!(matches!(
        vec.work,
        Work::Vec {
            pixels: 1,
            taps: 4,
            visits: 1,
            ..
        }
    ));
    let mac = trace.cores[0]
        .steps
        .iter()
        .find(|s| s.op == Op::Mac(0))
        .unwrap();
    assert!(matches!(
        mac.work,
        Work::Mac {
            tiles: 6,
            rows: 1,
            visits: 2,
            final_pass: true,
            ..
        }
    ));
    assert!(
        mac.spans
            .iter()
            .any(|s| s.access == Access::Read && s.space == Space::Act(0) && s.bytes == (0..128))
    );
}

#[test]
fn resident_weight_mode_ignores_reserved_offset_bits() {
    // A resident-qualified MAC_EXEC: regs[0..10] = [0, 1, 1, 0, 0, 64, reg6, 0, 0, 0],
    // flags 0, r50 = 1 and r63 = 0. Bits 16 and 19 do not alter resident decoding; bit 22 is rejected.
    let run = |reg6: u32| {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(Instruction::movi(1, 1));
        insts.push(Instruction::movi(50, 1));
        insts.push(Instruction::movi(63, 0));
        insts.push(Instruction::movi(24, 64));
        insts.push(Instruction::movi(26, reg6));
        insts.push(Instruction::mac_exec_10(
            [0, 1, 1, 0, 0, 24, 26, 0, 0, 0],
            0x00,
        ));
        emit_epilogue(&mut insts);
        run_raw_local_stream(&insts)
    };
    let bytes = |r: &n40c_sim::VmRunResult| -> Vec<Vec<i8>> {
        r.outputs.iter().map(|t| t.data_i8.clone()).collect()
    };
    for base in [0xC000, 0xE000] {
        let reference = run(base).expect("resident mode runs");
        for extra in [0x1_0000, 0x8_0000, 0x9_0000] {
            let got = run(base | extra).expect("offset bits 16/19 stay resident");
            assert_eq!(
                bytes(&got),
                bytes(&reference),
                "regs[6]=0x{:08x}",
                base | extra
            );
        }
        assert!(matches!(
            run(base | 0x40_0000),
            Err(SimError::UnsupportedSubOp {
                unit: "MAC_EXEC",
                ..
            })
        ));
    }
}

#[test]
fn cluster_l2_accesses_fail_as_unmapped() {
    // Global4 controller copies from scratch to broadcast succeed, while accesses touching the
    // unmapped cluster L2 address range return ClusterL2Unresponsive.
    let mut clean = 0;
    let mut refused = 0;
    for case in n40c_target::generate_arch_spm_probe_suite() {
        let probe = case.build(1).unwrap();
        let mut vm = Npu40Vm::new(VmConfig {
            mode: VmMode::Global4,
            ..VmConfig::default()
        })
        .unwrap();
        let input: Vec<_> = probe.raw_input.iter().map(|&b| b as i8).collect();
        let result = vm.run_n40_i8(&probe.n40, &[&input]);
        if probe.id.contains("_gs_bc_") {
            result.unwrap_or_else(|err| panic!("{}: {err}", probe.id));
            clean += 1;
        } else {
            assert!(
                matches!(result, Err(SimError::ClusterL2Unresponsive { .. })),
                "{}",
                probe.id
            );
            refused += 1;
        }
    }
    assert_eq!((clean, refused), (1, 7));
}

#[test]
fn strict_loud_failures_never_guess_or_noop() {
    {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        let expected_pc = (insts.len() * 8) as u32;
        insts.push(Instruction::zero_pad());
        emit_epilogue(&mut insts);
        assert!(
            matches!(run_raw_local_stream(&insts), Err(SimError::ZeroPadExecuted { pc, .. }) if pc == expected_pc)
        );
    }

    // 1. Unknown major opcode 0xfe -> SimError::UnknownOpcode with exact pc, opcode, raw_words
    {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        let bad_pc = (insts.len() * 8) as u32;
        insts.push(Instruction::new(0xfe12_3456, 0xdead_beef));
        emit_epilogue(&mut insts);
        let err = run_raw_local_stream(&insts).unwrap_err();
        match err {
            SimError::UnknownOpcode {
                pc,
                opcode,
                raw_words,
                ..
            } => {
                assert_eq!(pc, bad_pc);
                assert_eq!(opcode, 0xfe);
                assert_eq!(raw_words, [0xdead_beef, 0xfe12_3456]);
            }
            other => panic!("expected UnknownOpcode, got {other:?}"),
        }
    }

    // 2. Unimplemented PARAM_CFG (0x54) -> UnknownOpcode
    {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(Instruction::new(0x5400_0001, 0x0000_0000));
        emit_epilogue(&mut insts);
        assert!(matches!(
            run_raw_local_stream(&insts),
            Err(SimError::UnknownOpcode { opcode: 0x54, .. })
        ));
    }

    // 3. Unknown ALU_IMM (0x48) sub-opcode 0x0f -> UnsupportedSubOp
    {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(alu_imm(0x0f, 10, 11, 1));
        emit_epilogue(&mut insts);
        assert!(matches!(
            run_raw_local_stream(&insts),
            Err(SimError::UnsupportedSubOp {
                unit: "ALU_IMM(0x48)",
                ..
            })
        ));
    }

    // 4. Unsupported MAC_EXEC weight mode 0xC000 -> UnsupportedSubOp
    {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(Instruction::movi(24, 64));
        insts.push(Instruction::movi(26, 0xC000));
        insts.push(Instruction::mac_exec_10(
            [0, 1, 1, 0, 0, 24, 26, 0, 0, 0],
            0x00,
        ));
        emit_epilogue(&mut insts);
        assert!(matches!(
            run_raw_local_stream(&insts),
            Err(SimError::UnsupportedSubOp {
                unit: "MAC_EXEC",
                ..
            })
        ));
    }

    // 5. Unsupported MAC_EXEC flags 0x08 -> UnsupportedSubOp
    {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(Instruction::mac_exec_10(
            [0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            0x08,
        ));
        emit_epilogue(&mut insts);
        assert!(matches!(
            run_raw_local_stream(&insts),
            Err(SimError::UnsupportedSubOp {
                unit: "MAC_EXEC",
                ..
            })
        ));
    }

    // 6. Unsupported VEC_EXEC flags 0x30 -> UnsupportedSubOp
    {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(vec_exec_10([0, 1, 1, 0, 0, 1, 1, 0, 0, 0], 0x30));
        emit_epilogue(&mut insts);
        assert!(matches!(
            run_raw_local_stream(&insts),
            Err(SimError::UnsupportedSubOp {
                unit: "VEC_EXEC",
                ..
            })
        ));
    }

    // 7. VEC_EXEC kernel underflow (H_in=2 < KH=3) -> MalformedDescriptor
    {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(Instruction::movi_pair(27, 28, 2, 2)); // W_in=2, H_in=2
        insts.push(Instruction::movi(31, 0x0002_0001)); // KH=3 > H_in=2!
        insts.push(vec_exec_10([0, 27, 28, 0, 0, 27, 27, 0, 31, 0], 0x00));
        emit_epilogue(&mut insts);
        assert!(matches!(
            run_raw_local_stream(&insts),
            Err(SimError::MalformedDescriptor { .. })
        ));
    }

    // 8. Unsupported SFU_EXEC flags 0xF3 -> UnsupportedSubOp
    {
        let mut insts = Vec::new();
        emit_prologue(&mut insts, None, None, false);
        insts.push(sfu_exec_10([0, 1, 1, 0, 0, 1, 1, 0, 0, 0], 0xf3));
        emit_epilogue(&mut insts);
        assert!(matches!(
            run_raw_local_stream(&insts),
            Err(SimError::UnsupportedSubOp {
                unit: "SFU_EXEC",
                ..
            })
        ));
    }

    // 9. Deadlocked Global4 0x70 barrier (local cores omit start 0x70) -> SimError::Deadlock
    {
        let mut arena = TestArena::new();
        let in_addr = arena.alloc(64, 4096, 1);
        let out_addr = arena.alloc(64, 4096, 2);
        let mut blobs = Vec::new();
        let mut local_addrs = [0u64; 4];
        for slot in &mut local_addrs {
            let mut linsts = Vec::new();
            linsts.extend([Instruction::branch(0, 0x40); 7]);
            linsts.push(Instruction::fence());
            // Deliberately halt immediately without reaching 0x70 start barrier
            for _ in 0..7 {
                linsts.push(Instruction::halt());
            }
            while linsts.len() * 8 < 4096 {
                linsts.push(Instruction::zero_pad());
            }
            let lb = encode_stream(&linsts);
            let la = arena.alloc(lb.len(), 4096, 6);
            *slot = la;
            blobs.push(BinBlob::new(
                BlobKind::Instructions,
                vec![global_loc(0x03, la)],
                lb,
            ));
        }
        let ginsts = emit_global_controller(&local_addrs, 4096, false, 0);
        let gbytes = encode_stream(&ginsts);
        let glen = gbytes.len();
        let gaddr = arena.alloc(align_up(glen, 4096), 4096, 6);
        blobs.push(BinBlob::new(
            BlobKind::Instructions,
            vec![global_loc(0x03, gaddr)],
            gbytes,
        ));
        let boot_bytes = program_loader((gaddr - NPU40_DRAM_BASE_ADDR) as u32, glen, true).to_vec();
        blobs.push(BinBlob::new(
            BlobKind::Bootstrap,
            vec![global_loc(0x03, NPU40_IMEM_C0_GLOBAL)],
            boot_bytes,
        ));
        let mut ipt = TensorDesc {
            name: "input".to_string(),
            locs: vec![global_loc(0x03, in_addr)],
            u0: 0,
            u1: 0,
            tensor_flags: 0x0002,
            dtype_code: 7,
            layout_ver: 1,
            orig_shape: [1, 1, 64],
            logical_shape: [1, 1, 64],
            padded_shape: [1, 1, 64],
            dynamic_axes: [-1, -1, -1],
            quant_mode: 0,
            scales: vec![1.0],
            scales_checksum: 0,
            zero_points: vec![],
            zp_checksum: 0,
            copy_map: None,
        };
        ipt.recompute_checksums();
        let mut opt = ipt.clone();
        opt.name = "output".to_string();
        opt.locs = vec![global_loc(0x03, out_addr)];
        let n40 = N40File {
            header: N40Header {
                reserved0: 0,
                format_version: 7,
                target_arch: TARGET_ARCH_NPU40_R2,
                compiler_patch: 0,
                compiler_minor: 1,
                compiler_major: 0,
                flags: 0,
                file_checksum: 0,
                components: vec![],
            },
            mma: vec![],
            gcx: None,
            bundles: vec![Bundle {
                mta: [0, 0],
                cores: vec![CoreConfig {
                    core_id: -2,
                    cluster_id: 1,
                    mode_mask: 0x03,
                }],
                inputs: vec![ipt],
                outputs: vec![opt],
                sql: vec![],
                blobs,
                rmi: vec![],
                cad: vec![],
                tail: TailSection::V7Rlc(vec![]),
            }],
        };
        let mut vm = Npu40Vm::new_for_numerics_test(VmConfig {
            mode: VmMode::Global4,
            ..VmConfig::default()
        })
        .unwrap();
        assert!(matches!(
            vm.run_captured(&n40, &[&[0i8; 64]]),
            Err(SimError::Deadlock { .. })
        ));
    }
}

// =============================================================================
// 10. APPROXIMATE LATENCY DISCLAIMER & CHROME TRACE / PERFETTO JSON EXPORT
// =============================================================================

#[test]
fn approximate_latency_and_chrome_trace_export_valid_json() {
    let probes = generate_silicon_probe_suite();
    let p = probes
        .iter()
        .find(|p| p.name == "07_gemm_256x256_loop_w4")
        .expect("probe 07");

    let mut vm = Npu40Vm::new(VmConfig {
        record_trace: true,
        ..VmConfig::default()
    })
    .unwrap();
    let res = vm.run_captured(&p.n40, &[&p.input_i8]).unwrap();
    assert_eq!(res.outputs[0].data_i8, p.expected_i8);
    assert!(res.latency.approximate);
    assert!(
        res.latency
            .disclaimer
            .to_ascii_lowercase()
            .contains("approximate")
    );
    assert!(!res.trace_events.is_empty());

    let trace_path =
        std::env::temp_dir().join(format!("n40c_sim_trace_test_{}.json", std::process::id()));
    write_chrome_trace(&trace_path, &res.timelines, &res.trace_events, &res.latency).unwrap();
    let raw = std::fs::read_to_string(&trace_path).unwrap();
    let _ = std::fs::remove_file(&trace_path);

    let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed["approximate"], serde_json::Value::Bool(true));
    assert!(
        parsed["disclaimer"]
            .as_str()
            .unwrap()
            .to_ascii_lowercase()
            .contains("approximate")
    );
    let events = parsed["traceEvents"].as_array().unwrap();
    assert!(events.iter().any(|e| e["ph"] == "M"));
    assert!(events.iter().any(|e| e["ph"] == "X" && e["cat"] == "mac"));
    assert!(events.iter().any(|e| e["ph"] == "X" && e["cat"] == "dma"));
}

// =============================================================================
// 11. ALL 14 LAYER-0 skt/A.X-3.1-Light PROJECTIONS (7 SHAPES x W4A8 + W8A8)
// =============================================================================

#[test]
fn layer0_ax31_all_14_projections_bit_exact() {
    let projections: [(&str, usize, usize); 7] = [
        ("layer0_q_proj", 4096, 4096),
        ("layer0_k_proj", 4096, 4096),
        ("layer0_v_proj", 4096, 4096),
        ("layer0_o_proj", 4096, 4096),
        ("layer0_gate_proj", 4096, 10880),
        ("layer0_up_proj", 4096, 10880),
        ("layer0_down_proj", 10880, 4096),
    ];

    let x_4096: Vec<i8> = (0..4096)
        .map(|ic| (((ic * 13 + 7) % 31) - 15) as i8)
        .collect();
    let x_10880: Vec<i8> = (0..10880)
        .map(|ic| (((ic * 17 + 3) % 29) - 14) as i8)
        .collect();

    let mut total_w4_us = 0.0f64;
    let mut total_w8_us = 0.0f64;
    let mut checked = 0usize;

    for (proj_idx, &(name, k, n)) in projections.iter().enumerate() {
        let x_i8 = if k == 4096 { &x_4096 } else { &x_10880 };
        let w_scales = vec![0.02f32; n];
        let bias: Vec<f32> = (0..n)
            .map(|oc| ((((oc + proj_idx * 5) % 13) as f32) - 6.0) * 0.01)
            .collect();

        for &bits in &[4u8, 8u8] {
            let max_w = if bits == 4 { 7i32 } else { 40i32 };
            let span = 2 * max_w + 1;
            let mut w_q = vec![0i8; n * k];
            for oc in 0..n {
                let row = &mut w_q[oc * k..(oc + 1) * k];
                let seed = (oc as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add((proj_idx as u32 + 1) * 97 + u32::from(bits) * 13);
                for (ic, slot) in row.iter_mut().enumerate() {
                    let v = ((seed.wrapping_add((ic as u32).wrapping_mul(31)) >> 5) as i32) % span;
                    *slot = (v - max_w) as i8;
                }
            }

            let spec = Npu40GemmSpec {
                name,
                m: 1,
                k,
                n,
                bits,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: Some(&bias),
                in_scale: 0.05,
                out_scale: if bits == 4 { 0.25 } else { 1.0 },
                out_scales: None,
                n40_version: 7,
                core_mode: CoreMode::Single,
                knobs: Npu40GemmIsaKnobs::default(),
            };
            let n40 = compile_npu40_gemm(&spec).unwrap();
            let mut vm = Npu40Vm::new_for_numerics_test(VmConfig::default()).unwrap();
            let res = vm.run_captured(&n40, &[x_i8]).unwrap();

            // Cross-check against packed SimPlan reference (`max_err == 0`)
            let x_f32: Vec<f32> = x_i8.iter().map(|&v| f32::from(v) * 0.05).collect();
            let sim_in = TensorF32 {
                shape: vec![1, k],
                data: x_f32,
            };
            let sim_out = simulate_n40(&n40, &sim_in).unwrap();
            let out_scale = n40.bundles[0].outputs[0].scales[0];
            let sim_i8: Vec<i8> = sim_out
                .data
                .iter()
                .map(|&v| (v / out_scale).round().clamp(-128.0, 127.0) as i8)
                .collect();
            assert_eq!(
                res.outputs[0].data_i8, sim_i8,
                "{name} (W{bits}A8) VM vs SimPlan max_err != 0"
            );

            if bits == 4 {
                total_w4_us += res.latency.total_us;
            } else {
                total_w8_us += res.latency.total_us;
            }
            checked += 1;
        }
    }

    assert_eq!(checked, 14);
    assert!(
        total_w8_us > total_w4_us,
        "W8 Layer-0 ({total_w8_us:.1}us) should exceed W4 Layer-0 ({total_w4_us:.1}us)"
    );
}

// =============================================================================
// 12. SINGLE N40v7 COMPLIANCE: 4 INVARIANTS + MULTI-BANK @RLC + VM
// =============================================================================

#[test]
fn single_n40v7_compliance_all_17_probes_and_gemm_relocated() {
    use n40c_isa::decode_stream;
    use n40c_sim::validate_container;

    // 1. All 17 reference probes pass validate_container (0 errors, 0 warnings) and execute
    //    bit-exact on Npu40Vm both at default DDR base and @RLC-relocated across banks 1..3.
    let mut probes = generate_silicon_probe_suite();
    probes.extend(emit_ax31_shape_probes());
    assert_eq!(probes.len(), 17);

    let mut checked_ctrl77 = 0usize;
    let mut checked_4k_param = 0usize;

    for (idx, p) in probes.iter().enumerate() {
        let rep = validate_container(&p.n40);
        assert!(
            rep.is_ok() && rep.warnings().next().is_none(),
            "probe {} failed N40v7 compliance validation: {:?}",
            p.name,
            rep.findings
        );

        // Verify @RLC 4 KiB I/O alignment and kind=5/6 mapping on every probe
        if let TailSection::V7Rlc(groups) = &p.n40.bundles[0].tail {
            for g in groups {
                for r in &g.regions {
                    if r.kind == 1 || r.kind == 2 {
                        assert!(
                            r.npu_addr.is_multiple_of(4096),
                            "probe {} I/O region kind={} not 4 KiB aligned",
                            p.name,
                            r.kind
                        );
                    }
                }
            }
        }

        // Verify adjacent post-engine-init CTRL_77 r45=0 / r44=1 + movi(r5,0) and 4096 B param blob
        for blob in &p.n40.bundles[0].blobs {
            if blob.kind == BlobKind::Params {
                assert!(
                    blob.data.len() >= 4096 && blob.data.len().is_multiple_of(4096),
                    "probe {} param blob {}B is not a 4 KiB page multiple",
                    p.name,
                    blob.data.len()
                );
                checked_4k_param += 1;
            }
            if blob.kind == BlobKind::Instructions {
                let insts = decode_stream(&blob.data).expect("decode_stream");
                if let Some(ei_idx) = insts
                    .iter()
                    .position(|w| n40c_isa::is_first_load_gate(*w, false))
                {
                    let ei_end = ei_idx + 1;
                    assert_eq!(insts.get(ei_end + 1), Some(&Instruction::ctrl_77(45, 0)));
                    assert_eq!(insts.get(ei_end + 2), Some(&Instruction::ctrl_77(44, 1)));
                    assert_eq!(insts.get(ei_end + 3), Some(&Instruction::movi(5, 0)));
                    checked_ctrl77 += 1;
                }
            }
        }

        // Execute @RLC-relocated into rotating DDR bank 1..3 (with 4 KiB offset) + warm re-entry
        let target_bank = 1 + (idx % 3);
        let reloc_base = NPU40_DRAM_BASE_ADDR + (target_bank as u64) * DDR_BANK_BYTES + 0x0020_0000;
        let mut vm = Npu40Vm::new(VmConfig {
            ddr_banks: 4,
            relocate_ddr_base: Some(reloc_base),
            ..VmConfig::default()
        })
        .unwrap();
        let mut prog = vm.load_n40(&p.n40).unwrap();
        let cold = vm.execute_captured(&mut prog, &[&p.input_i8]).unwrap();
        let warm = vm.execute_captured(&mut prog, &[&p.input_i8]).unwrap();
        if p.check_output {
            assert_eq!(
                cold.outputs[0].data_i8, p.expected_i8,
                "probe {} relocated bank {target_bank} cold max_err != 0",
                p.name
            );
            assert_eq!(
                warm.outputs[0].data_i8, p.expected_i8,
                "probe {} relocated bank {target_bank} warm max_err != 0",
                p.name
            );
        }
    }
    assert!(checked_ctrl77 >= 12);
    assert!(checked_4k_param >= 12);

    // 2. Single-tile (64x64 W8 & W4, 4096 B param load) + multi-tile (256x256 W4) compile_npu40_gemm
    //    pass strict validate_container and execute bit-exact on Npu40Vm (cold + warm).
    for &(label, k, n, bits) in &[
        ("single_64x64_w8", 64usize, 64usize, 8u8),
        ("single_64x64_w4", 64, 64, 4),
        ("multi_256x256_w4", 256, 256, 4),
    ] {
        let max_w = if bits == 4 { 7i32 } else { 32i32 };
        let span = 2 * max_w + 1;
        let w_q: Vec<i8> = (0..(n * k))
            .map(|i| (((i as i32 * 29 + 11) % span) - max_w) as i8)
            .collect();
        let x_i8: Vec<i8> = (0..k)
            .map(|i| (((i as i32 * 13 + 5) % 31) - 15) as i8)
            .collect();
        let w_scales = vec![0.025f32; n];
        let bias: Vec<f32> = (0..n).map(|o| ((o % 7) as f32 - 3.0) * 0.02).collect();
        let spec = Npu40GemmSpec {
            name: label,
            m: 1,
            k,
            n,
            bits,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: Some(&bias),
            in_scale: 0.05,
            out_scale: 0.25,
            out_scales: None,
            n40_version: 7,
            core_mode: CoreMode::Single,
            knobs: Npu40GemmIsaKnobs::default(),
        };
        let n40 = compile_npu40_gemm(&spec).unwrap();
        let rep = validate_container(&n40);
        assert!(
            rep.is_ok() && rep.warnings().next().is_none(),
            "{label} failed validate_container: {:?}",
            rep.findings
        );

        let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
        let mut prog = vm.load_n40(&n40).unwrap();
        let cold = vm.execute_captured(&mut prog, &[&x_i8]).unwrap();
        let warm = vm.execute_captured(&mut prog, &[&x_i8]).unwrap();

        let sim_in = TensorF32 {
            shape: vec![1, k],
            data: x_i8.iter().map(|&v| f32::from(v) * 0.05).collect(),
        };
        let sim_out = simulate_n40(&n40, &sim_in).unwrap();
        let out_scale = n40.bundles[0].outputs[0].scales[0];
        let sim_i8: Vec<i8> = sim_out
            .data
            .iter()
            .map(|&v| (v / out_scale).round().clamp(-128.0, 127.0) as i8)
            .collect();
        assert_eq!(cold.outputs[0].data_i8, sim_i8, "{label} cold max_err != 0");
        assert_eq!(warm.outputs[0].data_i8, sim_i8, "{label} warm max_err != 0");
    }

    // 3. Malformed CTRL_77 (non-zero reserved bits in hi[23:6]) must fail loudly
    let mut bad_insts = Vec::new();
    emit_prologue(&mut bad_insts, None, None, false);
    bad_insts.push(Instruction::new(0x7700_0100, 0));
    emit_epilogue(&mut bad_insts);
    let bad_ctrl77 = run_raw_local_stream(&bad_insts);
    assert!(matches!(
        bad_ctrl77,
        Err(SimError::UnsupportedSubOp {
            unit: "CTRL_77",
            ..
        })
    ));
}

#[test]
fn phase2_emitted_probes_including_global4_and_global8_match_vm_bit_exact() {
    use n40c_target::generate_phase2_wave1_probes;

    let probes = generate_phase2_wave1_probes();
    assert_eq!(probes.len(), 30);

    let mut checked = 0usize;
    let mut saw_global = Vec::new();
    for p2 in &probes {
        if p2.diagnostic {
            continue;
        }
        let mut vm = Npu40Vm::new(VmConfig::default()).unwrap();
        let mut prog = vm.load_n40(&p2.probe.n40).unwrap();
        let cold = vm
            .execute_captured(&mut prog, &[&p2.probe.input_i8])
            .unwrap_or_else(|e| panic!("{} cold VM failed: {e}", p2.probe.name));
        let warm = vm
            .execute_captured(&mut prog, &[&p2.probe.input_i8])
            .unwrap_or_else(|e| panic!("{} warm VM failed: {e}", p2.probe.name));
        if p2.probe.check_output {
            assert_eq!(
                cold.outputs[0].data_i8, p2.probe.expected_i8,
                "{} cold output mismatch",
                p2.probe.name
            );
            assert_eq!(
                warm.outputs[0].data_i8, p2.probe.expected_i8,
                "{} warm output mismatch",
                p2.probe.name
            );
        }
        if matches!(p2.core_mode, "global4" | "global8") {
            saw_global.push(p2.probe.name.as_str());
        }
        checked += 1;
    }
    assert_eq!(checked, 16);
    assert_eq!(
        saw_global,
        vec![
            "p2_18_global4_4core_gang",
            "p2_19_global4_4core_gemm_w4",
            "p2_20_global8_8core_gemm_w2",
        ]
    );
}

// =============================================================================
// 13. A16/O16 (S8_PLANES_HI_LO + i30 ACCUMULATOR) GEMM EMITTER ALL MODES
// =============================================================================

#[test]
fn phase2a_a16_o16_gemm_emitter_all_modes_bit_exact_against_reference() {
    use n40c_quant::{
        NPU40_A16_MAX, NPU40_A16_MIN, NPU40_ACC_I30_MAX, NPU40_ACC_I30_MIN, NPU40_O16_SHIFT_DELTA,
        NPU40_POST_MAC_HW_Q7_OFFSET, NPU40_POST_MAC_SHIFT_OFFSET, decode_a16_s8s8_vec,
        decode_post_mac_params, encode_a16_s8s8_vec,
    };
    use n40c_sim::validate_container;
    use n40c_target::{CoreMode, Npu40GemmIsaKnobs, Npu40GemmSpec, compile_npu40_gemm};

    // Exhaustive compile_npu40_gemm check across all 4 activation modes, W8/W4, Single/Global4/Global8,
    // and single-tile (K=64), dual-bank (K=128/256), and multi-super-chunk (K=4096) shapes.
    let cases: &[(&str, usize, usize, u8, CoreMode)] = &[
        ("single_64x64_w8", 64, 64, 8, CoreMode::Single),
        ("single_64x64_w4", 64, 64, 4, CoreMode::Single),
        ("single_128x64_w8", 128, 64, 8, CoreMode::Single),
        ("single_128x128_w4", 128, 128, 4, CoreMode::Single),
        ("single_256x128_w4", 256, 128, 4, CoreMode::Single),
        ("single_4096x128_w4", 4096, 128, 4, CoreMode::Single),
        ("global4_256x256_w4", 256, 256, 4, CoreMode::Global4),
        ("global4_256x256_w8", 256, 256, 8, CoreMode::Global4),
        ("global8_256x512_w4", 256, 512, 4, CoreMode::Global8),
    ];

    for &(label, k, n, bits, mode) in cases {
        let max_w = if bits == 4 { 7i32 } else { 40i32 };
        let span = 2 * max_w + 1;
        let w_q: Vec<i8> = (0..(n * k))
            .map(|i| (((i as i32 * 29 + 11) % span) - max_w) as i8)
            .collect();
        let w_scales: Vec<f32> = (0..n).map(|o| 0.015 + ((o % 7) as f32) * 0.0025).collect();
        let out_scales_a8: Vec<f32> = (0..n).map(|o| 0.18 + ((o % 5) as f32) * 0.03).collect();

        for &(in_b, out_b) in &[(8u8, 8u8), (8, 16), (16, 8), (16, 16)] {
            let in_scale = if in_b == 16 {
                1.0 / 32_639.0
            } else {
                1.0 / 127.0
            };
            let out_scales: Vec<f32> = if out_b == 16 {
                out_scales_a8
                    .iter()
                    .map(|&s| s * (127.0 / 32_639.0))
                    .collect()
            } else {
                out_scales_a8.clone()
            };
            let knobs = Npu40GemmIsaKnobs::default().with_act_bits(in_b, out_b);
            let spec = Npu40GemmSpec {
                name: label,
                m: 1,
                k,
                n,
                bits,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale,
                out_scale: out_scales[0],
                out_scales: Some(&out_scales),
                n40_version: 7,
                core_mode: mode,
                knobs,
            };
            let n40 = compile_npu40_gemm(&spec)
                .unwrap_or_else(|e| panic!("{label} A{in_b}O{out_b} compile failed: {e}"));
            let rep = validate_container(&n40);
            assert!(
                rep.is_ok(),
                "{label} A{in_b}O{out_b} validation failed: {:?}",
                rep.findings
            );

            // Prepare input bytes & integer reference values
            let (in_raw_i8, x_vals): (Vec<i8>, Vec<i32>) = if in_b == 16 {
                let vals: Vec<i32> = (0..k)
                    .map(|i| {
                        (((i as i32 * 997 + 131) % 24_001) - 12_000)
                            .clamp(NPU40_A16_MIN, NPU40_A16_MAX)
                    })
                    .collect();
                let packed = encode_a16_s8s8_vec(&vals);
                let as_i8: Vec<i8> = packed.iter().map(|&b| b as i8).collect();
                assert_eq!(decode_a16_s8s8_vec(&packed, k), vals);
                (as_i8, vals)
            } else {
                let vals: Vec<i8> = (0..k)
                    .map(|i| (((i as i32 * 17 + 5) % 61) - 30) as i8)
                    .collect();
                let vi: Vec<i32> = vals.iter().map(|&v| i32::from(v)).collect();
                (vals, vi)
            };

            // Independent integer reference using decoded 0xFF44 parameters
            let prm_blob = n40.bundles[0]
                .blobs
                .iter()
                .find(|b| b.kind == BlobKind::Params)
                .expect("params blob");
            let params = decode_post_mac_params(&prm_blob.data, n);
            let mut exp_vals = vec![0i32; n];
            for o in 0..n {
                let mut dot = 0i64;
                for (i, &xv) in x_vals.iter().enumerate() {
                    let prod = i64::from(xv) * i64::from(w_q[o * k + i]);
                    dot = if in_b == 16 {
                        (dot + prod).clamp(NPU40_ACC_I30_MIN, NPU40_ACC_I30_MAX)
                    } else {
                        dot + prod
                    };
                }
                let p = params[o];
                let acc = dot + i64::from(p.bias_i24);
                let mult = if acc < 0 { p.mult_neg } else { p.mult_pos };
                let nib = if acc < 0 { p.shift_hi } else { p.shift_lo };
                let eff_shift = if out_b == 16 {
                    i32::from(p.base_shift_hw) + i32::from(nib)
                        - (NPU40_POST_MAC_HW_Q7_OFFSET + NPU40_O16_SHIFT_DELTA)
                } else {
                    16 + (i32::from(p.base_shift_hw) - NPU40_POST_MAC_SHIFT_OFFSET) + i32::from(nib)
                };
                let num = i128::from(acc) * i128::from(mult);
                let q = if eff_shift > 0 {
                    let den = 1i128 << eff_shift;
                    let mag = (num.abs() + den / 2) / den;
                    num.signum() * mag
                } else {
                    // Right-shift only: exponents below 0 apply no scale.
                    num
                };
                exp_vals[o] = if out_b == 16 {
                    q.clamp(i128::from(NPU40_A16_MIN), i128::from(NPU40_A16_MAX)) as i32
                } else {
                    q.clamp(-128, 127) as i32
                };
            }
            let exp_bytes_i8: Vec<i8> = if out_b == 16 {
                encode_a16_s8s8_vec(&exp_vals)
                    .into_iter()
                    .map(|b| b as i8)
                    .collect()
            } else {
                exp_vals.iter().map(|&v| v as i8).collect()
            };

            let mut vm_case = Npu40Vm::new(VmConfig::default()).unwrap();
            let mut prog = vm_case
                .load_n40(&n40)
                .unwrap_or_else(|e| panic!("{label} A{in_b}O{out_b} load failed: {e}"));
            let cold = vm_case
                .execute_captured(&mut prog, &[&in_raw_i8])
                .unwrap_or_else(|e| panic!("{label} A{in_b}O{out_b} cold failed: {e}"));
            let warm = vm_case
                .execute_captured(&mut prog, &[&in_raw_i8])
                .unwrap_or_else(|e| panic!("{label} A{in_b}O{out_b} warm failed: {e}"));
            assert_eq!(
                cold.outputs[0].data_i8, exp_bytes_i8,
                "{label} A{in_b}O{out_b} cold VM mismatch"
            );
            assert_eq!(
                warm.outputs[0].data_i8, exp_bytes_i8,
                "{label} A{in_b}O{out_b} warm VM mismatch"
            );
        }
    }
}

#[test]
fn global8_and_global4_four_bank_striped_gemm_reads_all_four_banks_and_matches_single_bit_exact() {
    use n40c_quant::encode_a16_s8s8_vec;
    use n40c_target::{CoreMode, Npu40GemmIsaKnobs, Npu40GemmSpec, compile_npu40_gemm};

    let (k, n) = (128usize, 512usize);
    let w_scales: Vec<f32> = (0..n).map(|o| 0.015 + ((o % 7) as f32) * 0.002).collect();
    let out_scales_a8: Vec<f32> = (0..n).map(|o| 0.2 + ((o % 5) as f32) * 0.03).collect();

    for &(bits, in_b, out_b) in &[(8u8, 8u8, 8u8), (8, 16, 16), (4, 16, 16)] {
        let max_w = if bits == 4 { 7i32 } else { 40i32 };
        let span = 2 * max_w + 1;
        let w_q: Vec<i8> = (0..n * k)
            .map(|i| (((i as i32 * 37 + 13) % span) - max_w) as i8)
            .collect();
        let in_scale = if in_b == 16 {
            1.0 / 32_639.0
        } else {
            1.0 / 127.0
        };
        let out_scales: Vec<f32> = if out_b == 16 {
            out_scales_a8
                .iter()
                .map(|&s| s * (127.0 / 32_639.0))
                .collect()
        } else {
            out_scales_a8.clone()
        };
        let in_raw_i8: Vec<i8> = if in_b == 16 {
            let vals: Vec<i32> = (0..k)
                .map(|i| ((i as i32 * 733 + 97) % 18_001) - 9_000)
                .collect();
            encode_a16_s8s8_vec(&vals)
                .into_iter()
                .map(|b| b as i8)
                .collect()
        } else {
            (0..k)
                .map(|i| (((i as i32 * 19 + 3) % 61) - 30) as i8)
                .collect()
        };

        let knobs = Npu40GemmIsaKnobs::default().with_act_bits(in_b, out_b);
        let single_n40 = compile_npu40_gemm(&Npu40GemmSpec {
            name: "ref_single",
            m: 1,
            k,
            n,
            bits,
            w_q: &w_q,
            w_scales: &w_scales,
            bias: None,
            in_scale,
            out_scale: out_scales[0],
            out_scales: Some(&out_scales),
            n40_version: 7,
            core_mode: CoreMode::Single,
            knobs,
        })
        .expect("compile single");
        let mut vm_single = Npu40Vm::new_for_numerics_test(VmConfig::default()).unwrap();
        let single_out = vm_single.run_captured(&single_n40, &[&in_raw_i8]).unwrap();

        for mode in [CoreMode::Global4, CoreMode::Global8] {
            let g_n40 = compile_npu40_gemm(&Npu40GemmSpec {
                name: "test_global",
                m: 1,
                k,
                n,
                bits,
                w_q: &w_q,
                w_scales: &w_scales,
                bias: None,
                in_scale,
                out_scale: out_scales[0],
                out_scales: Some(&out_scales),
                n40_version: 7,
                core_mode: mode,
                knobs,
            })
            .expect("compile global");

            // Execute both at default compiled addresses and intra-bank relocated (+1 MiB).
            for reloc in [None, Some(NPU40_DRAM_BASE_ADDR + 0x0010_0000)] {
                let mut vm = Npu40Vm::new_for_numerics_test(VmConfig {
                    relocate_ddr_base: reloc,
                    ..VmConfig::default()
                })
                .unwrap();
                let mut prog = vm.load_n40(&g_n40).unwrap();
                let cold = vm.execute_captured(&mut prog, &[&in_raw_i8]).unwrap();
                assert_eq!(
                    cold.outputs[0].data_i8, single_out.outputs[0].data_i8,
                    "W{bits}A{in_b}O{out_b} {mode:?} reloc={reloc:?} cold mismatch vs Single"
                );
                for b in 0..4 {
                    assert!(
                        vm.ddr.bank_stats()[b].read_bytes > 0,
                        "W{bits}A{in_b}O{out_b} {mode:?} reloc={reloc:?} did not read DDR bank {b}"
                    );
                }
                vm.ddr.reset_stats();
                let warm = vm.execute_captured(&mut prog, &[&in_raw_i8]).unwrap();
                assert_eq!(
                    warm.outputs[0].data_i8, single_out.outputs[0].data_i8,
                    "W{bits}A{in_b}O{out_b} {mode:?} reloc={reloc:?} warm mismatch vs Single"
                );
                for b in 0..4 {
                    assert!(
                        vm.ddr.bank_stats()[b].read_bytes > 0,
                        "W{bits}A{in_b}O{out_b} {mode:?} reloc={reloc:?} warm did not read DDR bank {b}"
                    );
                }
            }
        }
    }
}
