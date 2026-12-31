// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: LicenseRef-Xylolabs-Proprietary-1.0

use n40c_container::{
    NPU40_IMEM_C0_GLOBAL, NPU40_IMEM_C1_GLOBAL, BinBlob, BlobKind, N40File, RlcGroup, RlcPatch,
    RlcTargetBlob, TailSection,
};
use n40c_isa::{
    DEP_DMA_ACT_LOAD, DEP_DMA_STORE, DEP_DMA_SYS_LOAD, DEP_SRAM_REGION, Instruction, SRAM_ACT_0A,
    SRAM_ACT_0B, SRAM_ACT_1A, SRAM_ACT_1B, SRAM_ACT_2A, SRAM_ACT_2B, SRAM_BCAST_SCRATCH,
    SRAM_DUMMY_SCRATCH, SRAM_GLOBAL_SCRATCH, SRAM_PARAM_BASE, SRAM_WEIGHT_B0, encode_stream,
    program_loader,
};
use n40c_quant::align_up;
use serde_json::json;

use super::{CHAR_LOOPS, CharCase, CharFamily, CharMode, begin_loop, end_loop, mac, vec_probe};
use crate::gemm::{
    StartUp, emit_global_controller_stream, emit_global_local_epilogue, emit_global_local_prologue,
    global_cluster_core_cfgs, global_core_loc,
};
use crate::probes::{
    PatchBuilder, ProbeArena, build_probe_n40, emit_probe_epilogue, identity_sim_plan, single_loc,
};
use crate::probes_g2::build_sram_capacity_probe;
use crate::probes_p2::emit_probe_prologue_with_lut;

pub(super) const HOST_LIMIT: usize = 4096;
const SLOT_BYTES: usize = 128 * 1024;
const IO_ALIGN: usize = 4096;
pub(super) type Carrier = Result<(N40File, Vec<u8>), String>;

pub(super) fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i.wrapping_mul(171) ^ (i >> 3) ^ (i >> 8)) as u8)
        .collect()
}

fn raw_shape(bytes: usize) -> [u32; 3] {
    debug_assert_eq!(bytes % 64, 0);
    [1, (bytes / 64) as u32, 64]
}

/// Single-mode container with standard probe entry and exit. Device-only buffers use the same
/// relocated DDR arena as the host tensors, so the runner can transfer a small raw prefix.
pub(super) struct SingleProgram {
    pub arena: ProbeArena,
    pub insts: Vec<Instruction>,
    pub patches: PatchBuilder,
    pub blobs: Vec<BinBlob>,
    pub input_addr: u64,
    pub output_addr: u64,
    input: Vec<u8>,
    output_bytes: usize,
}

impl SingleProgram {
    pub fn new(
        input: Vec<u8>,
        output_span: usize,
        host_output_bytes: usize,
        engine_init: bool,
        lut: Option<Vec<u8>>,
    ) -> Self {
        let mut arena = ProbeArena::new();
        let input_addr = arena.alloc(input.len(), IO_ALIGN, 1);
        let output_addr = arena.alloc(output_span, IO_ALIGN, 2);
        let mut blobs = Vec::new();
        let lut = lut.map(|mut bytes| {
            bytes.resize(align_up(bytes.len(), 64), 0);
            let addr = arena.alloc(bytes.len(), IO_ALIGN, 6);
            let len = bytes.len();
            blobs.push(BinBlob::new(BlobKind::Lut, vec![single_loc(addr)], bytes));
            (addr, len)
        });
        let mut insts = Vec::new();
        let mut patches = PatchBuilder::default();
        emit_probe_prologue_with_lut(&mut insts, &mut patches, None, lut, engine_init);
        Self {
            arena,
            insts,
            patches,
            blobs,
            input_addr,
            output_addr,
            input,
            output_bytes: host_output_bytes,
        }
    }

    pub fn finish(mut self, id: &str) -> (N40File, Vec<u8>) {
        emit_probe_epilogue(&mut self.insts);
        let n40 = build_probe_n40(
            id,
            raw_shape(self.input.len()),
            raw_shape(self.output_bytes),
            &mut self.arena,
            self.input_addr,
            self.output_addr,
            self.blobs,
            &self.insts,
            self.patches.finish(),
            identity_sim_plan(self.output_bytes),
        );
        (n40, self.input)
    }
}

#[derive(Clone, Copy)]
pub(super) struct DmaShape {
    pub line: usize,
    pub lines: usize,
    pub src_stride: usize,
    pub dst_stride: usize,
}

impl DmaShape {
    pub fn contiguous(line: usize, lines: usize) -> Self {
        Self {
            line,
            lines,
            src_stride: line,
            dst_stride: line,
        }
    }

    pub fn src_span(self) -> usize {
        self.line + (self.lines - 1) * self.src_stride
    }

    pub fn dst_span(self) -> usize {
        self.line + (self.lines - 1) * self.dst_stride
    }

    pub fn bytes(self) -> usize {
        self.line * self.lines
    }
}

#[derive(Clone, Copy)]
enum DmaKind {
    Act,
    Weight,
    Param,
    Store,
}

impl DmaKind {
    fn label(self) -> &'static str {
        match self {
            Self::Act => "act_load",
            Self::Weight => "weight_load",
            Self::Param => "param_load",
            Self::Store => "act_store",
        }
    }

    fn unit(self) -> u8 {
        match self {
            Self::Act => 0,
            Self::Weight | Self::Param => 1,
            Self::Store => 5,
        }
    }

    fn mask(self) -> u16 {
        match self {
            Self::Act => DEP_DMA_ACT_LOAD,
            Self::Weight | Self::Param => DEP_DMA_SYS_LOAD,
            Self::Store => DEP_DMA_STORE,
        }
    }

    fn sram(self) -> u32 {
        match self {
            Self::Act | Self::Store => SRAM_ACT_1A,
            Self::Weight => SRAM_WEIGHT_B0,
            Self::Param => SRAM_PARAM_BASE,
        }
    }
}

fn dma_registers(insts: &mut Vec<Instruction>, shape: DmaShape, src: u32, dst: u32) {
    insts.extend([
        Instruction::movi(12, src),
        Instruction::movi(13, dst),
        Instruction::movi(14, shape.line as u32),
        Instruction::movi(15, shape.lines as u32),
        Instruction::movi(16, shape.src_stride as u32),
        Instruction::movi(17, shape.dst_stride as u32),
    ]);
}

fn ddr_offset(addr: u64) -> u32 {
    addr as u32
}

fn dma_word(kind: DmaKind, bank: u8) -> Instruction {
    let (src, dst) = if matches!(kind, DmaKind::Store) {
        (0, bank)
    } else {
        (bank, 0)
    };
    Instruction::dma_2d(kind.unit(), 12, 16, 14, 15, 13, 17, src, dst)
}

fn dma_issue(
    insts: &mut Vec<Instruction>,
    patches: &mut PatchBuilder,
    kind: DmaKind,
    addr: u64,
    sig: u16,
    wait: u16,
) {
    insts.push(Instruction::dep_first(0, 0, sig, wait));
    let site = insts.len();
    insts.push(dma_word(kind, ((addr >> 32) & 0xf) as u8));
    if matches!(kind, DmaKind::Store) {
        patches.dma_store(addr, site);
    } else {
        patches.dma_load(addr, site);
    }
}

fn dma_span_shape(bytes: usize) -> DmaShape {
    let line = 1 << bytes.trailing_zeros().min(12);
    DmaShape::contiguous(line, bytes / line)
}

fn act_load_region(insts: &mut Vec<Instruction>, addr: u32, span: usize) {
    insts.extend([
        Instruction::movi(35, u32::from(DEP_DMA_ACT_LOAD)),
        Instruction::movi(43, addr),
        Instruction::movi(38, span as u32),
        Instruction::sram_region(0x9, 0, 35, 0, 43, 38),
        Instruction::movi(54, addr),
        Instruction::movi(56, span as u32),
        Instruction::movi(62, 0),
    ]);
}

fn act_store_region(insts: &mut Vec<Instruction>, addr: u32, span: usize) {
    insts.extend([
        Instruction::movi(39, u32::from(DEP_DMA_STORE)),
        Instruction::movi(43, addr),
        Instruction::movi(38, span as u32),
        Instruction::sram_region(0xe, 0, 39, 0, 43, 38),
        Instruction::movi(54, addr),
        Instruction::movi(56, span as u32),
        Instruction::movi(62, 0),
    ]);
}

fn dma_probe(id: &str, kind: DmaKind, shape: DmaShape, offset: usize, count: usize) -> Carrier {
    let is_load = matches!(kind, DmaKind::Act);
    let is_store = matches!(kind, DmaKind::Store);
    let mut p = SingleProgram::new(
        pattern(if is_store {
            shape.src_span().max(shape.dst_span())
        } else {
            shape.src_span() + offset
        }),
        if is_load {
            shape.bytes()
        } else if is_store {
            shape.dst_span()
        } else {
            64
        },
        if is_load {
            shape.bytes()
        } else if is_store {
            shape.dst_span()
        } else {
            64
        },
        false,
        None,
    );
    let (insts, patches) = (&mut p.insts, &mut p.patches);
    let sram = kind.sram();
    if is_store {
        // P2-06 / g2_17: preload the exact store source, then hand it to u=5.
        let preload = dma_span_shape(shape.src_span().max(shape.dst_span()));
        act_load_region(insts, sram, preload.bytes());
        patches.movi(p.input_addr, insts.len());
        dma_registers(
            insts,
            preload,
            ddr_offset(p.input_addr) + offset as u32,
            sram,
        );
        dma_issue(
            insts,
            patches,
            DmaKind::Act,
            p.input_addr,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_SRAM_REGION | DEP_DMA_ACT_LOAD,
        );
        act_store_region(insts, sram, preload.bytes());
        // Initialize the DDR holes when the timed store has a larger destination stride.
        if shape.dst_stride > shape.line {
            patches.movi(p.output_addr, insts.len() + 1);
            dma_registers(
                insts,
                dma_span_shape(shape.dst_span()),
                sram,
                ddr_offset(p.output_addr),
            );
            dma_issue(
                insts,
                patches,
                DmaKind::Store,
                p.output_addr,
                DEP_DMA_STORE,
                DEP_SRAM_REGION | DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            );
        }
    }
    if is_load {
        act_load_region(insts, sram, shape.dst_span());
    }
    if !is_load && !is_store {
        insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
    }
    let ddr = if is_store {
        p.output_addr
    } else {
        p.input_addr
    };
    let offset = if is_store { 0 } else { offset as u32 };
    let (src, dst) = if is_store {
        (sram, ddr_offset(ddr))
    } else {
        (ddr_offset(ddr) + offset, sram)
    };
    patches.movi(ddr, insts.len() + usize::from(is_store));
    dma_registers(insts, shape, src, dst);
    let first_wait = if is_load {
        DEP_SRAM_REGION | DEP_DMA_ACT_LOAD
    } else if is_store && shape.dst_stride == shape.line {
        DEP_SRAM_REGION | DEP_DMA_STORE | DEP_DMA_ACT_LOAD
    } else {
        kind.mask()
    };
    dma_issue(insts, patches, kind, ddr, kind.mask(), first_wait);
    let skip = begin_loop(insts, count);
    dma_issue(insts, patches, kind, ddr, kind.mask(), kind.mask());
    end_loop(insts, skip);

    if is_load {
        // The final load uses the g2_17 last-marker handoff to u=5.
        dma_issue(
            insts,
            patches,
            kind,
            ddr,
            DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
            DEP_DMA_ACT_LOAD,
        );
        act_store_region(insts, sram, shape.dst_span());
        patches.movi(p.output_addr, insts.len() + 1);
        let readback = DmaShape {
            src_stride: shape.dst_stride,
            dst_stride: shape.line,
            ..shape
        };
        dma_registers(insts, readback, sram, ddr_offset(p.output_addr));
        dma_issue(
            insts,
            patches,
            DmaKind::Store,
            p.output_addr,
            DEP_DMA_STORE,
            DEP_SRAM_REGION | DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
        );
    } else if !is_store {
        insts.extend([
            Instruction::dep_first(0, 0, DEP_DMA_SYS_LOAD, DEP_DMA_SYS_LOAD),
            Instruction::dma_sync(1),
        ]);
    }
    Ok(p.finish(id))
}

fn add_dma_cases(cases: &mut Vec<CharCase>) {
    // Cover every legal line length and row count, then vary the two strides and DDR alignment
    // independently on a representative subset. The 128 KiB slot bound includes stride holes.
    let mut grid = Vec::new();
    for line in [64, 128, 256, 512, 1024, 2048, 4096] {
        grid.push((line, 1, 1, 1, 0));
    }
    grid.extend([
        (64, 4, 1, 2, 0),
        (64, 16, 1, 2, 64),
        (64, 64, 2, 2, 128),
        (256, 4, 2, 1, 1024),
        (256, 16, 2, 1, 0),
        (256, 64, 1, 1, 0),
        (4096, 4, 1, 1, 0),
    ]);
    for kind in [
        DmaKind::Act,
        DmaKind::Weight,
        DmaKind::Param,
        DmaKind::Store,
    ] {
        let geometries = if matches!(kind, DmaKind::Param) {
            &[(4096, 1, 1, 1, 0), (4096, 4, 1, 1, 0), (4096, 16, 1, 1, 0)][..]
        } else {
            &grid
        };
        for &(line, lines, src_mul, dst_mul, offset) in geometries {
            let shape = DmaShape {
                line,
                lines,
                src_stride: line * src_mul,
                dst_stride: line * dst_mul,
            };
            // For stores, DDR is the destination. The source-offset sweep describes DDR loads.
            if matches!(kind, DmaKind::Store) && offset != 0 {
                continue;
            }
            let sram_span = if matches!(kind, DmaKind::Store) {
                shape.src_span().max(shape.dst_span())
            } else {
                shape.dst_span()
            };
            if sram_span > SLOT_BYTES {
                continue;
            }
            let fixed = match kind {
                DmaKind::Act => 3 * shape.bytes(),
                DmaKind::Store => {
                    sram_span
                        + shape.bytes()
                        + if shape.dst_stride > shape.line {
                            shape.dst_span()
                        } else {
                            0
                        }
                }
                _ => shape.bytes(),
            };
            let case = CharCase::new(
                CharFamily::C4,
                format!(
                    "{}_b{line}_l{lines}_s{src_mul}d{dst_mul}_off{offset}",
                    kind.label()
                ),
                CharMode::Single,
                CHAR_LOOPS,
                json!({
                    "operation": kind.label(), "unit": kind.unit(), "line_bytes": line,
                    "lines": lines, "src_stride": shape.src_stride, "dst_stride": shape.dst_stride,
                    "ddr_alignment": IO_ALIGN, "ddr_source_offset": offset,
                    "sram_addr": kind.sram(), "fixed_stream_bytes": fixed,
                }),
                move |id, count| dma_probe(id, kind, shape, offset, count),
            )
            .stream(shape.bytes(), fixed);
            cases.push(if matches!(kind, DmaKind::Weight | DmaKind::Param) {
                case.without_output()
            } else {
                case
            });
        }
    }
    cases.push(
        CharCase::new(
            CharFamily::C4,
            "global4_scratch_broadcast",
            CharMode::Global4,
            CHAR_LOOPS,
            json!({"operation": "scratch_broadcast", "unit": 0, "line_bytes": 4096, "lines": 1,
               "src_stride": 4096, "dst_stride": 4096, "src_sram": SRAM_GLOBAL_SCRATCH,
               "dst_sram": SRAM_BCAST_SCRATCH, "src_bank": 1, "dst_bank": 1,
               "fixed_stream_bytes": 4096}),
            move |id, count| dispatch(id, CharMode::Global4, false, Some(count)),
        )
        .stream(4096, 4096)
        .without_output(),
    );
}

type LocalStream = (Vec<Instruction>, Vec<RlcPatch>);
/// global-core broadcast copy loop count and an optional (source, destination, length) retarget.
type ScratchLoop = (usize, Option<(u32, u32, u32)>);

/// Mirrors the G2 Global8 DMA carrier's page-sized local IMEMs, controller placement and RLC slots.
#[allow(clippy::too_many_arguments)]
fn global_carrier(
    id: &str,
    mode: CharMode,
    input: Vec<u8>,
    arena: &mut ProbeArena,
    (in_addr, out_addr): (u64, u64),
    locals: Vec<LocalStream>,
    scratch: Option<ScratchLoop>,
    output_bytes: usize,
) -> Carrier {
    let nib = if mode == CharMode::Global8 { 4 } else { 3 };
    let common_len = align_up(
        locals.iter().map(|l| l.0.len() * 8).max().unwrap_or(0),
        4096,
    );
    // Reuse the probe tensor descriptors and metadata without keeping its Single-mode entry.
    let mut n40 = build_probe_n40(
        id,
        raw_shape(input.len()),
        raw_shape(output_bytes),
        &mut ProbeArena::new(),
        in_addr,
        out_addr,
        Vec::new(),
        &[Instruction::halt()],
        Vec::new(),
        identity_sim_plan(output_bytes),
    );
    let bundle = &mut n40.bundles[0];
    bundle.inputs[0].locs = vec![global_core_loc(1, nib, in_addr)];
    bundle.outputs[0].locs = vec![global_core_loc(1, nib, out_addr)];
    bundle.cores.clear();
    bundle.blobs.clear();
    let mut groups = Vec::new();
    let mut locals = locals.into_iter();
    for cluster in 0..mode.cores() / 4 {
        bundle
            .cores
            .extend(global_cluster_core_cfgs(cluster as u16 + 1, nib));
        let mut local_addrs = [0; 4];
        for addr in &mut local_addrs {
            let (mut insts, patches) = locals.next().ok_or("missing global local stream")?;
            insts.resize(common_len / 8, Instruction::zero_pad());
            *addr = arena.alloc(common_len, IO_ALIGN, 6);
            bundle.blobs.push(BinBlob::new(
                BlobKind::Instructions,
                vec![global_core_loc(1, nib, *addr)],
                encode_stream(&insts),
            ));
            groups.push((*addr, nib, patches));
        }
        let (mut controller, patches) = emit_global_controller_stream(
            &local_addrs,
            common_len,
            mode == CharMode::Global8,
            cluster,
        );
        if let Some((count, regs)) = scratch {
            insert_broadcast_loop(&mut controller, count, regs)?;
        }
        let bytes = encode_stream(&controller);
        let addr = arena.alloc(align_up(bytes.len(), IO_ALIGN), IO_ALIGN, 6);
        let boot = if cluster == 0 {
            NPU40_IMEM_C0_GLOBAL
        } else {
            NPU40_IMEM_C1_GLOBAL
        };
        let bootstrap = program_loader(ddr_offset(addr), bytes.len(), true).to_vec();
        bundle.blobs.extend([
            BinBlob::new(
                BlobKind::Instructions,
                vec![global_core_loc(1, nib, addr)],
                bytes,
            ),
            BinBlob::new(
                BlobKind::Bootstrap,
                vec![global_core_loc(1, nib, boot)],
                bootstrap,
            ),
        ]);
        groups.push((addr, nib, patches));
        groups.push((
            boot,
            0x10 | nib,
            vec![RlcPatch {
                base_addr: addr,
                movi_sites: vec![1],
                dma_load_sites: vec![6],
                dma_store_sites: vec![],
            }],
        ));
    }
    bundle.tail = TailSection::V7Rlc(
        groups
            .into_iter()
            .map(|(blob_addr, blob_slot, patches)| RlcGroup {
                regions: arena.regions.clone(),
                patches,
                target_blobs: vec![RlcTargetBlob {
                    blob_addr,
                    blob_slot,
                }],
            })
            .collect(),
    );
    n40.recompute_checksums();
    Ok((n40, input))
}

fn insert_broadcast_loop(
    insts: &mut Vec<Instruction>,
    count: usize,
    regs: Option<(u32, u32, u32)>,
) -> Result<(), String> {
    let copy = Instruction::dma_2d(0, 2, 4, 4, 1, 3, 4, 1, 1);
    let dep = Instruction::dep_first(0, 0, 0x0001, 0x0001);
    // The copies go in front of the sync that the first core start waits for.
    let index = insts
        .iter()
        .position(|w| *w == Instruction::dep_first(0, 0, 0x0009, 0x0001))
        .ok_or("missing GCTRL sync before the core starts")?;
    // Source r2, destination r3, length and stride r4.
    let (src, dst, len) = regs.unwrap_or((SRAM_GLOBAL_SCRATCH, SRAM_BCAST_SCRATCH, 0x1000));
    // The controller's relocations and cold/warm branch targets are all before this point.
    let suffix = insts.split_off(index);
    insts.extend([
        Instruction::movi(2, src),
        Instruction::movi(3, dst),
        Instruction::movi(4, len),
        dep,
        copy,
    ]);
    let skip = begin_loop(insts, count);
    insts.extend([dep, copy]);
    end_loop(insts, skip);
    insts.extend(suffix);
    insts.resize(align_up(insts.len() * 8, 64) / 8, Instruction::zero_pad());
    Ok(())
}

fn dispatch(id: &str, mode: CharMode, init: bool, scratch_copies: Option<usize>) -> Carrier {
    if mode == CharMode::Single {
        return Ok(SingleProgram::new(pattern(64), 64, 64, init, None).finish(id));
    }
    let mut arena = ProbeArena::new();
    let in_addr = arena.alloc(64, IO_ALIGN, 1);
    let out_addr = arena.alloc(64, IO_ALIGN, 2);
    let locals = (0..mode.cores())
        .map(|_| {
            let mut insts = Vec::new();
            emit_global_local_prologue(&mut insts, if init { StartUp::All } else { StartUp::None });
            emit_global_local_epilogue(&mut insts, false);
            (insts, vec![])
        })
        .collect();
    global_carrier(
        id,
        mode,
        pattern(64),
        &mut arena,
        (in_addr, out_addr),
        locals,
        scratch_copies.map(|count| (count, None)),
        64,
    )
}

fn global_read(id: &str, mode: CharMode, shape: DmaShape, count: usize) -> Carrier {
    let bytes = shape.src_span() * mode.cores();
    let mut arena = ProbeArena::new();
    let in_addr = arena.alloc(bytes, IO_ALIGN, 1);
    let out_addr = arena.alloc(64, IO_ALIGN, 2);
    let locals = (0..mode.cores())
        .map(|core| {
            let mut insts = Vec::new();
            let mut patches = PatchBuilder::default();
            emit_global_local_prologue(&mut insts, StartUp::None);
            insts.push(Instruction::movi(54, SRAM_DUMMY_SCRATCH));
            patches.movi(in_addr, insts.len());
            dma_registers(
                &mut insts,
                shape,
                ddr_offset(in_addr) + (shape.src_span() * core) as u32,
                SRAM_WEIGHT_B0,
            );
            let skip = begin_loop(&mut insts, count);
            dma_issue(
                &mut insts,
                &mut patches,
                DmaKind::Weight,
                in_addr,
                0x0840,
                0x0040,
            );
            insts.extend([
                Instruction::global_barrier(0, 0x0840, 0x0840),
                Instruction::dep_first(0, 0, 0x0040, 0x0840),
                Instruction::dma_sync(1),
            ]);
            end_loop(&mut insts, skip);
            emit_global_local_epilogue(&mut insts, false);
            (insts, patches.finish())
        })
        .collect();
    global_carrier(
        id,
        mode,
        pattern(bytes),
        &mut arena,
        (in_addr, out_addr),
        locals,
        None,
        64,
    )
}

/// Global4 global-core copy loop with the warm-path copy retargeted (see `insert_broadcast_loop`).
fn spm_copy(id: &str, count: usize, regs: (u32, u32, u32)) -> Carrier {
    let mode = CharMode::Global4;
    let mut arena = ProbeArena::new();
    let in_addr = arena.alloc(64, IO_ALIGN, 1);
    let out_addr = arena.alloc(64, IO_ALIGN, 2);
    let locals = (0..mode.cores())
        .map(|_| {
            let mut insts = Vec::new();
            emit_global_local_prologue(&mut insts, StartUp::None);
            emit_global_local_epilogue(&mut insts, false);
            (insts, vec![])
        })
        .collect();
    global_carrier(
        id,
        mode,
        pattern(64),
        &mut arena,
        (in_addr, out_addr),
        locals,
        Some((count, Some(regs))),
        64,
    )
}

/// Arch-spm grid: the Global4 global-core scratch-to-broadcast copy, then the
/// same copy reading or writing the cluster L2 window (0x0900_0000..0x0A00_0000) at four offsets,
/// and an L2-to-L2 copy across 4 MiB, all 4 KiB (the cluster contract requires the 4 KiB sync).
/// Only the source and destination MOVI immediates differ from the base program. Timing only; the
/// runner does not check outputs.
pub(super) fn add_arch_spm_cases(cases: &mut Vec<CharCase>) {
    const L2: u32 = 0x0900_0000;
    let grid: [(&str, u32, u32, u32); 8] = [
        ("gs_bc_4k", SRAM_GLOBAL_SCRATCH, SRAM_BCAST_SCRATCH, 0x1000),
        ("l2o0_bc_4k", L2, SRAM_BCAST_SCRATCH, 0x1000),
        ("gs_l2o0_4k", SRAM_GLOBAL_SCRATCH, L2, 0x1000),
        ("l2o0_l2o4m_4k", L2, L2 + 0x40_0000, 0x1000),
        ("l2o4m_bc_4k", L2 + 0x40_0000, SRAM_BCAST_SCRATCH, 0x1000),
        ("l2o8m_bc_4k", L2 + 0x80_0000, SRAM_BCAST_SCRATCH, 0x1000),
        ("l2o12m_bc_4k", L2 + 0xC0_0000, SRAM_BCAST_SCRATCH, 0x1000),
        ("l2top_bc_4k", L2 + 0xFF_F000, SRAM_BCAST_SCRATCH, 0x1000),
    ];
    for (tag, src, dst, len) in grid {
        cases.push(
            CharCase::new(
                CharFamily::C4,
                format!("arch_spm_{tag}"),
                CharMode::Global4,
                super::ARCH_LOOPS,
                json!({"operation": "scratch_copy", "suite": "arch-spm", "unit": 0,
                   "line_bytes": len, "lines": 1, "src_sram": src, "dst_sram": dst,
                   "src_bank": 1, "dst_bank": 1, "fixed_stream_bytes": len}),
                move |id, count| spm_copy(id, count, (src, dst, len)),
            )
            .stream(len as usize, len as usize)
            .without_output(),
        );
    }
}

fn scalar(id: &str, count: usize, adds: usize, op: Option<Instruction>) -> Carrier {
    let mut p = SingleProgram::new(pattern(64), 64, 64, false, None);
    p.insts.push(Instruction::movi(12, 0));
    let skip = begin_loop(&mut p.insts, count);
    if let Some(word) = op {
        p.insts.push(word);
    } else {
        p.insts
            .extend((1..adds).map(|_| Instruction::alu_add_imm(12, 12, 1)));
    }
    end_loop(&mut p.insts, skip);
    Ok(p.finish(id))
}

fn overlap_dma(id: &str, count: usize, fence: bool) -> Carrier {
    overlap_dma_sized(id, count, fence, 64, SRAM_ACT_2A)
}

/// The C6 u0/u5 carrier with the line length and the loop load's SRAM destination as parameters.
/// `(64, SRAM_ACT_2A)` is the base C6 program; other values change only MOVI immediates.
fn overlap_dma_sized(id: &str, count: usize, fence: bool, line: usize, load_dst: u32) -> Carrier {
    let mut p = SingleProgram::new(pattern(2 * line), line, line, false, None);
    let (insts, patches) = (&mut p.insts, &mut p.patches);
    insts.extend([
        Instruction::movi(14, line as u32),
        Instruction::movi(18, SRAM_ACT_1A),
        Instruction::movi(19, load_dst),
    ]);
    patches.movi(p.input_addr, insts.len());
    insts.push(Instruction::movi(12, p.input_addr as u32));
    patches.movi(p.input_addr, insts.len());
    insts.push(Instruction::movi(13, p.input_addr as u32 + line as u32));
    patches.movi(p.output_addr, insts.len());
    insts.push(Instruction::movi(17, p.output_addr as u32));
    insts.push(Instruction::dep_first(
        0,
        0,
        DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
        DEP_DMA_ACT_LOAD,
    ));
    patches.dma_load(p.input_addr, insts.len());
    insts.push(Instruction::dma_load_1d_contig(0, 12, 14, 18));
    insts.push(Instruction::dep_first(
        0,
        0,
        DEP_DMA_STORE,
        DEP_DMA_STORE | DEP_DMA_ACT_LOAD,
    ));
    patches.dma_store(p.output_addr, insts.len());
    insts.push(Instruction::dma_store_1d_contig(18, 14, 17));
    let skip = begin_loop(insts, count);
    insts.push(Instruction::dep_first(
        0,
        0,
        DEP_DMA_ACT_LOAD,
        DEP_DMA_ACT_LOAD,
    ));
    patches.dma_load(p.input_addr, insts.len());
    insts.push(Instruction::dma_load_1d_contig(0, 13, 14, 19));
    if fence {
        insts.push(Instruction::fence());
    }
    insts.push(Instruction::dep_first(0, 0, DEP_DMA_STORE, DEP_DMA_STORE));
    patches.dma_store(p.output_addr, insts.len());
    insts.push(Instruction::dma_store_1d_contig(18, 14, 17));
    end_loop(insts, skip);
    insts.extend([
        Instruction::dep_first(0, 0, DEP_DMA_ACT_LOAD, DEP_DMA_ACT_LOAD),
        Instruction::dma_sync(0),
    ]);
    Ok(p.finish(id))
}

fn add_overlap_cases(cases: &mut Vec<CharCase>) {
    for fence in [false, true] {
        if fence && !super::ALLOW_LOOP_FENCE {
            continue;
        }
        let dependency = if fence { "fenced" } else { "independent" };
        cases.push(
            CharCase::new(
                CharFamily::C6,
                format!("u0_u5_{dependency}"),
                CharMode::Single,
                CHAR_LOOPS,
                json!({"pair": ["u0_act_load", "u5_act_store"], "dependency": dependency,
                   "line_bytes": 64, "lines": 1, "src_stride": 64, "dst_stride": 64}),
                move |id, count| overlap_dma(id, count, fence),
            )
            .stream(128, 128),
        );
    }
    mac::add_overlap_cases(cases);
}

/// Arch-dma grid: C6 u0 load + u5 store per iteration at 64..2048 B
/// with the load landing in another slot (2A, the default layout), in the paired bank-B slot (1B)
/// or in the store's own slot (1A + line). C4 single-unit baselines (u0, u1, u5) at the same sizes.
pub(super) fn add_arch_dma_cases(cases: &mut Vec<CharCase>) {
    for line in [64, 256, 1024, 2048] {
        for (tag, dst) in [
            ("slot2a", SRAM_ACT_2A),
            ("slot1b", SRAM_ACT_1B),
            ("same1a", SRAM_ACT_1A + line as u32),
        ] {
            cases.push(
                CharCase::new(
                    CharFamily::C6,
                    format!("arch_u0_u5_b{line}_{tag}"),
                    CharMode::Single,
                    super::ARCH_LOOPS,
                    json!({"pair": ["u0_act_load", "u5_act_store"], "suite": "arch-dma",
                       "dependency": "independent", "line_bytes": line, "lines": 1,
                       "src_stride": line, "dst_stride": line, "store_src": SRAM_ACT_1A,
                       "load_dst": dst, "placement": tag}),
                    move |id, count| overlap_dma_sized(id, count, false, line, dst),
                )
                .stream(2 * line, 2 * line),
            );
        }
    }
    for kind in [DmaKind::Act, DmaKind::Weight, DmaKind::Store] {
        for line in [256, 1024, 2048] {
            let shape = DmaShape::contiguous(line, 1);
            let case = CharCase::new(
                CharFamily::C4,
                format!("arch_{}_b{line}_l1", kind.label()),
                CharMode::Single,
                super::ARCH_LOOPS,
                json!({"operation": kind.label(), "suite": "arch-dma", "unit": kind.unit(),
                       "line_bytes": line, "lines": 1, "src_stride": line, "dst_stride": line,
                       "ddr_alignment": IO_ALIGN, "ddr_source_offset": 0, "sram_addr": kind.sram()}),
                move |id, count| dma_probe(id, kind, shape, 0, count),
            )
            .stream(line, line);
            cases.push(if matches!(kind, DmaKind::Weight) {
                case.without_output()
            } else {
                case
            });
        }
    }
}

/// Arch-gap DMA grid: the C6 u0 load + u5 store loop (load into slot 2A) at
/// 384, 512, 640 and 768 B, between the 256 B and 1 KiB baselines, with C4 u0 and u5 single-unit
/// baselines at the same sizes. Loop counts reach 256 for finer slopes. The arch-dma 256 B and
/// 1 KiB slot 2A programs come first as byte-identical anchors.
pub(super) fn add_arch_gap_dma_cases(cases: &mut Vec<CharCase>) {
    for line in [256, 1024] {
        cases.push(arch_pair_case(line, super::ARCH_LOOPS));
    }
    for line in [384, 512, 640, 768] {
        cases.push(arch_pair_case(line, super::ARCH_GAP_LOOPS));
    }
    for kind in [DmaKind::Act, DmaKind::Store] {
        for line in [384, 512, 640, 768] {
            let shape = DmaShape::contiguous(line, 1);
            cases.push(
                CharCase::new(
                    CharFamily::C4,
                    format!("arch_{}_b{line}_l1", kind.label()),
                    CharMode::Single,
                    super::ARCH_GAP_LOOPS,
                    json!({"operation": kind.label(), "suite": "arch-gap", "unit": kind.unit(),
                           "line_bytes": line, "lines": 1, "src_stride": line, "dst_stride": line,
                           "ddr_alignment": IO_ALIGN, "ddr_source_offset": 0,
                           "sram_addr": kind.sram()}),
                    move |id, count| dma_probe(id, kind, shape, 0, count),
                )
                .stream(line, line),
            );
        }
    }
}

/// See `ArchGap::Page`.
pub(super) fn add_arch_gap_page_cases(cases: &mut Vec<CharCase>) {
    for kind in [DmaKind::Act, DmaKind::Weight] {
        for lines in [16, 4, 12] {
            for offset in [0, 4032] {
                let shape = DmaShape::contiguous(256, lines);
                let case = CharCase::new(
                    CharFamily::C4,
                    format!("arch_{}_b256_l{lines}_off{offset}", kind.label()),
                    CharMode::Single,
                    super::ARCH_PAGE_LOOPS,
                    json!({"operation": kind.label(), "suite": "arch-gap", "unit": kind.unit(),
                           "line_bytes": 256, "lines": lines, "src_stride": 256, "dst_stride": 256,
                           "ddr_alignment": IO_ALIGN, "ddr_source_offset": offset,
                           "sram_addr": kind.sram()}),
                    move |id, count| dma_probe(id, kind, shape, offset, count),
                )
                .stream(shape.bytes(), shape.bytes());
                cases.push(if matches!(kind, DmaKind::Weight) {
                    case.without_output()
                } else {
                    case
                });
            }
        }
    }
}

/// Registers that neither the entry nor the exit of a program writes.
const KEPT_REGISTERS: [u8; 4] = [9, 30, 41, 52];
/// Six bits of a register pick one of the 64 lines of a table; six picks cover the register.
const KEPT_FIELDS: usize = 6;
const KEPT_BYTES: usize = KEPT_REGISTERS.len() * KEPT_FIELDS * 64;

/// A different value for every register.
fn kept_value(register: u8) -> u32 {
    0x9e37_79b1u32.wrapping_mul(u32::from(register) + 1)
}

/// Store the table lines that the registers pick, before the program writes these registers.
/// Whatever they hold, the masked bits only choose a line inside the table, so the program is safe
/// for every value. `set_first` writes the values before that; otherwise only the end of the
/// program writes them. All scalar words use standard scalar ALU/MOVI encodings.
fn register_test(
    insts: &mut Vec<Instruction>,
    patches: &mut PatchBuilder,
    (in_addr, out_addr): (u64, u64),
    out_offset: usize,
    set_first: bool,
) {
    let set = KEPT_REGISTERS.map(|r| Instruction::movi(r, kept_value(r)));
    if set_first {
        insts.extend(set);
    }
    patches.movi(in_addr, insts.len());
    insts.extend([
        Instruction::movi(12, in_addr as u32),
        Instruction::movi(13, SRAM_ACT_1A),
        Instruction::movi(14, 4096),
        Instruction::dep_first(0, 0, DEP_DMA_STORE | DEP_DMA_ACT_LOAD, DEP_DMA_ACT_LOAD),
    ]);
    patches.dma_load(in_addr, insts.len());
    insts.extend([
        Instruction::dma_load_1d_contig(0, 12, 14, 13),
        Instruction::movi(14, 64),
        Instruction::movi(19, SRAM_ACT_1A),
    ]);
    let picks = KEPT_REGISTERS
        .into_iter()
        .flat_map(|r| (0..KEPT_FIELDS).map(move |field| (r, field)));
    for (i, (register, field)) in picks.enumerate() {
        let mut from = register;
        if field > 0 {
            insts.push(Instruction::alu_shr_imm(18, register, 6 * field as u32));
            from = 18;
        }
        insts.extend([
            Instruction::alu_imm(0xa, 18, from, 63),
            Instruction::alu_shl_imm(18, 18, 6),
            Instruction::alu_reg_4c(0, 13, 19, 18),
        ]);
        patches.movi(out_addr, insts.len());
        let loaded = if i == 0 { DEP_DMA_ACT_LOAD } else { 0 };
        insts.extend([
            Instruction::movi(17, out_addr as u32 + (out_offset + 64 * i) as u32),
            Instruction::dep_first(0, 0, DEP_DMA_STORE, DEP_DMA_STORE | loaded),
        ]);
        patches.dma_store(out_addr, insts.len());
        insts.push(Instruction::dma_store_1d_contig(13, 14, 17));
    }
    insts.extend(set);
}

/// Line `i` of the table starts with `i`, and no two lines are equal.
fn register_table() -> Vec<u8> {
    (0..4096).map(|i| (i / 64 + 3 * (i % 64)) as u8).collect()
}

fn register_program(id: &str, mode: CharMode, set_first: bool) -> Carrier {
    let input = register_table();
    if mode == CharMode::Single {
        let mut p = SingleProgram::new(input, KEPT_BYTES, KEPT_BYTES, false, None);
        let io = (p.input_addr, p.output_addr);
        register_test(&mut p.insts, &mut p.patches, io, 0, set_first);
        return Ok(p.finish(id));
    }
    let output_bytes = KEPT_BYTES * mode.cores();
    let mut arena = ProbeArena::new();
    let in_addr = arena.alloc(input.len(), IO_ALIGN, 1);
    let out_addr = arena.alloc(output_bytes, IO_ALIGN, 2);
    let io = (in_addr, out_addr);
    let locals = (0..mode.cores())
        .map(|core| {
            let mut insts = Vec::new();
            let mut patches = PatchBuilder::default();
            emit_global_local_prologue(&mut insts, StartUp::None);
            let offset = core * KEPT_BYTES;
            register_test(&mut insts, &mut patches, io, offset, set_first);
            emit_global_local_epilogue(&mut insts, false);
            (insts, patches.finish())
        })
        .collect();
    global_carrier(id, mode, input, &mut arena, io, locals, None, output_bytes)
}

/// Do the registers of a core keep their values from one call to the next? The simulator starts
/// each call with zeros. The control writes the registers itself, which shows that the readout
/// works.
pub(super) fn add_arch_gap_register_cases(cases: &mut Vec<CharCase>) {
    for mode in [CharMode::Single, CharMode::Global8] {
        for set_first in [true, false] {
            let name = if set_first { "set" } else { "kept" };
            cases.push(CharCase::with_predictions(
                CharFamily::C2,
                format!("arch_registers_{}_{name}", mode.label()),
                mode,
                &[1],
                json!({"operation": "registers", "suite": "arch-gap", "registers": KEPT_REGISTERS,
                       "values": KEPT_REGISTERS.map(kept_value), "set_first": set_first,
                       "candidates": ["zero at each start", "kept from the last call"]}),
                move |id, _| {
                    let (n40, input) = register_program(id, mode, set_first)?;
                    let output = |own: bool| {
                        let lines = KEPT_REGISTERS.into_iter().flat_map(|r| {
                            let value = if own { kept_value(r) } else { 0 };
                            (0..KEPT_FIELDS).map(move |f| (value >> (6 * f) & 63) as usize)
                        });
                        let core: Vec<u8> = lines
                            .flat_map(|line| input[64 * line..][..64].to_vec())
                            .collect();
                        core.repeat(mode.cores())
                    };
                    let predictions = if set_first {
                        vec![output(true)]
                    } else {
                        vec![output(false), output(true)]
                    };
                    Ok((n40, input, predictions))
                },
            ));
        }
    }
}

/// The arch-dma C6 pair loop with the load in slot 2A. At `ARCH_LOOPS` the bytes equal the
/// arch-dma program of the same line size.
fn arch_pair_case(line: usize, loops: &'static [usize]) -> CharCase {
    let dst = SRAM_ACT_2A;
    let suite = if loops == super::ARCH_LOOPS {
        "arch-dma"
    } else {
        "arch-gap"
    };
    CharCase::new(
        CharFamily::C6,
        format!("arch_u0_u5_b{line}_slot2a"),
        CharMode::Single,
        loops,
        json!({"pair": ["u0_act_load", "u5_act_store"], "suite": suite,
           "dependency": "independent", "line_bytes": line, "lines": 1,
           "src_stride": line, "dst_stride": line, "store_src": SRAM_ACT_1A,
           "load_dst": dst, "placement": "slot2a"}),
        move |id, count| overlap_dma_sized(id, count, false, line, dst),
    )
    .stream(2 * line, 2 * line)
}

fn capacity_cross_slot(id: &str, offsets: &[u32]) -> Carrier {
    let slots = [
        SRAM_ACT_0A,
        SRAM_ACT_0B,
        SRAM_ACT_1A,
        SRAM_ACT_1B,
        SRAM_ACT_2A,
        SRAM_ACT_2B,
    ];
    let addresses: Vec<_> = slots
        .iter()
        .flat_map(|&base| offsets.iter().map(move |o| base + o))
        .collect();
    let len = addresses.len() * 64;
    let input = (0..len)
        .map(|i| 1 + ((i / 64) * 11 + (i % 64) * 7) as u8 % 251)
        .collect();
    let mut p = SingleProgram::new(input, len, len, false, None);
    let (insts, patches) = (&mut p.insts, &mut p.patches);
    insts.push(Instruction::movi(14, 64));
    // Serialized DMA without an SRAM_08 region. The last-marker handoff is placed after all six
    // slots have been written, so cross-slot aliases survive until readback without keeping six
    // region reservations open.
    for (i, &sram) in addresses.iter().enumerate() {
        patches.movi(p.input_addr, insts.len());
        insts.extend([
            Instruction::movi(12, p.input_addr as u32 + (i * 64) as u32),
            Instruction::movi(13, sram),
            Instruction::dep_first(
                0,
                0,
                if i + 1 == addresses.len() {
                    DEP_DMA_STORE | DEP_DMA_ACT_LOAD
                } else {
                    DEP_DMA_ACT_LOAD
                },
                DEP_DMA_ACT_LOAD,
            ),
        ]);
        patches.dma_load(p.input_addr, insts.len());
        insts.push(Instruction::dma_load_1d_contig(0, 12, 14, 13));
    }
    for (i, &sram) in addresses.iter().enumerate() {
        patches.movi(p.output_addr, insts.len());
        insts.extend([
            Instruction::movi(17, p.output_addr as u32 + (i * 64) as u32),
            Instruction::movi(13, sram),
            Instruction::dep_first(
                0,
                0,
                DEP_DMA_STORE,
                if i == 0 {
                    DEP_DMA_STORE | DEP_DMA_ACT_LOAD
                } else {
                    DEP_DMA_STORE
                },
            ),
        ]);
        patches.dma_store(p.output_addr, insts.len());
        insts.push(Instruction::dma_store_1d_contig(13, 14, 17));
    }
    Ok(p.finish(id))
}

pub(super) fn add_cases(family: CharFamily, cases: &mut Vec<CharCase>) {
    match family {
        CharFamily::C1 => {
            for mode in [CharMode::Single, CharMode::Global4, CharMode::Global8] {
                for init in [false, true] {
                    cases.push(
                        CharCase::new(
                            family,
                            format!("{}_init{}", mode.label(), u8::from(init)),
                            mode,
                            &[0],
                            json!({"engine_init": init, "local_cores": mode.cores()}),
                            move |id, _| dispatch(id, mode, init, None),
                        )
                        .without_output(),
                    );
                }
            }
        }
        CharFamily::C2 => {
            for (name, adds, op) in [
                ("alu1", 1, None),
                ("alu4", 4, None),
                ("alu16", 16, None),
                ("nop_stall", 1, Some(Instruction::nop_stall())),
                ("fence", 1, Some(Instruction::fence())),
            ]
            .into_iter()
            .filter(|(name, _, _)| *name != "fence" || super::ALLOW_LOOP_FENCE)
            {
                cases.push(CharCase::new(
                    family, name, CharMode::Single, CHAR_LOOPS,
                    json!({"operation": if op.is_none() { "alu_add" } else { name }, "alu_adds": adds}),
                    move |id, count| scalar(id, count, adds, op),
                ).without_output());
            }
        }
        CharFamily::C3 => mac::add_timing_cases(cases, CharMode::Single),
        CharFamily::C4 => add_dma_cases(cases),
        CharFamily::C5 => vec_probe::add_timing_cases(cases),
        CharFamily::C6 => add_overlap_cases(cases),
        CharFamily::C7 => {
            for mode in [CharMode::Global4, CharMode::Global8] {
                cases.push(
                    CharCase::new(
                        family,
                        format!("{}_barrier_round", mode.label()),
                        mode,
                        &[1],
                        json!({"operation": "dispatch_handshake", "local_cores": mode.cores(),
                           "inter_cluster": mode == CharMode::Global8}),
                        move |id, _| dispatch(id, mode, false, None),
                    )
                    .without_output(),
                );
                mac::add_timing_cases(cases, mode);
                for shape in [DmaShape::contiguous(64, 1), DmaShape::contiguous(4096, 4)] {
                    cases.push(CharCase::new(
                        family, format!("{}_weight_b{}_l{}", mode.label(), shape.line, shape.lines),
                        mode, CHAR_LOOPS,
                        json!({"operation": "weight_load", "unit": 1,
                               "clusters": if mode == CharMode::Global4 { &[0][..] } else { &[0, 1][..] },
                               "line_bytes": shape.line, "lines": shape.lines,
                               "src_stride": shape.src_stride, "dst_stride": shape.dst_stride,
                               "local_cores": mode.cores()}),
                        move |id, count| global_read(id, mode, shape, count),
                    ).stream(shape.bytes() * mode.cores(), 0).without_output());
                }
            }
        }
        CharFamily::C8 => {
            for tier in [64 * 1024u32, 128 * 1024] {
                let marker_slots = ["0A", "0B", "1A", "1B", "2A", "2B"];
                let mut offsets = vec![0];
                offsets.extend((14..tier.ilog2()).map(|bit| 1 << bit));
                offsets.push(tier - 64);
                let bytes = marker_slots.len() * offsets.len() * 64;
                cases.push(
                    CharCase::new(
                        family,
                        format!("act_{}k", tier / 1024),
                        CharMode::Single,
                        &[1],
                        json!({"tier_bytes": tier, "slots": marker_slots, "offsets": offsets,
                           "marker_bytes": 64}),
                        move |id, _| {
                            let p = build_sram_capacity_probe(id, 3, tier, false);
                            Ok((p.n40, p.raw_input))
                        },
                    )
                    .stream(0, 2 * bytes),
                );
            }
            let offsets = [0, 64, 4096, 16384, 32768, 65536, 131072 - 64];
            cases.push(CharCase::new(
                family, "act_cross_slot", CharMode::Single, &[1],
                json!({"tier_bytes": SLOT_BYTES, "slots": ["0A", "0B", "1A", "1B", "2A", "2B"],
                       "offsets": offsets, "marker_bytes": 64, "all_slots_written_before_read": true}),
                move |id, _| capacity_cross_slot(id, &offsets),
            ).stream(0, 2 * 6 * offsets.len() * 64));
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only the test itself writes the registers it asks about.
    #[test]
    fn entry_and_exit_leave_the_kept_registers_alone() {
        for mode in [CharMode::Single, CharMode::Global8] {
            for set_first in [true, false] {
                let (n40, _) = register_program("registers", mode, set_first).unwrap();
                let bundle = &n40.bundles[0];
                for blob in bundle
                    .blobs
                    .iter()
                    .filter(|b| b.kind == BlobKind::Instructions)
                {
                    let words = n40c_isa::decode_stream(&blob.data).unwrap();
                    let sets = words
                        .iter()
                        .filter(|w| {
                            let regs = [w.hi & 63, (w.hi >> 6) & 63];
                            let second = matches!(w.major_opcode(), 0x24 | 0x2c);
                            ((0x20..0x50).contains(&w.major_opcode()) || w.major_opcode() == 0x77)
                                .then(|| &regs[..1 + usize::from(second)])
                                .is_some_and(|r| {
                                    r.iter().any(|r| KEPT_REGISTERS.contains(&(*r as u8)))
                                })
                        })
                        .count();
                    let picks = words.iter().any(|w| w.hi >> 20 == 0x48a);
                    let times = if set_first { 2 } else { 1 };
                    let want = if picks {
                        times * KEPT_REGISTERS.len()
                    } else {
                        0
                    };
                    assert_eq!(sets, want, "{mode:?} {set_first}");
                }
            }
        }
    }

    /// The core starts read r10 to r14. A copy loop in front of them has to leave these alone.
    #[test]
    fn the_broadcast_loop_keeps_the_registers_of_the_core_starts() {
        let (before, _) =
            emit_global_controller_stream(&[crate::NPU40_DRAM_BASE_ADDR; 4], 4096, false, 0);
        let sets = |insts: &[Instruction]| -> Vec<Instruction> {
            insts
                .iter()
                .filter(|w| matches!(w.major_opcode(), 0x20 | 0x48))
                .filter(|w| (10..=14).contains(&(w.hi & 0x3f)))
                .copied()
                .collect()
        };
        assert!(!sets(&before).is_empty());
        for count in [0, 1, 16] {
            let mut after = before.clone();
            insert_broadcast_loop(&mut after, count, None).unwrap();
            assert!(after.len() > before.len());
            assert_eq!(sets(&after), sets(&before), "{count} copies");
        }
    }
}
